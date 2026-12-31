//! Port of `Khymics.Decompiler/Semantics/MixedWidthLaneInsertSplitting.cs`.
//!
//! NEON 按 lane 拼一颗向量时宽度可以混着来：`ldr s0` / `ld1 {v0.s}[1]` 各插一个 4 字节 lane，`mov v0.d[1], v1.d[0]`
//! 一次插 8 字节。降层的 `insert.compound_part(v, k, x)` 里 k 的单位是插入值 x 的宽度，后面的趟一律按 4 字节 lane 数下标：
//! 两种单位混在一条链里就错位。同一条插入链里既有 4 字节插入 / 4 字节底座、又有 8 字节插入时，把 8 字节那条
//! 拆成相邻两条 4 字节插入：下标 2k、2k+1，值取它的低半、高半（`load.compound_part(x, 0 / 1)`，4 字节一段）。整条链统一成 4 字节 lane。
//!
//! NOTE(port): C# returns F1's `AccessPathFoldingResult`; here `apply` returns
//! `(SemanticMethod, i32)`.

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, TypeConstraint,
};

use super::access_path_folding::AccessPathFolding;
use super::lane_inserts::LaneInserts;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;

const LANE_WRITE: &str = "insert.compound_part";
const LANE_READ: &str = "load.compound_part";

pub struct MixedWidthLaneInsertSplitting;

impl MixedWidthLaneInsertSplitting {
    pub fn apply(method: SemanticMethod) -> (SemanticMethod, i32) {
        let definitions = SemanticDefinitions::collect(&method);
        let mut wide_read: HashSet<i32> = HashSet::new();
        let mut narrow_read: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } = &expression.kind
                        && name.as_ref() == LANE_READ
                        && arguments.len() == 2
                        && let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
                    {
                        match LaneInserts::value_bytes(&expression) {
                            // C# `Width(part)`：part 是整条 load.compound_part 表达式。
                            _ => match LaneInserts::value_bytes(&expression) {
                                8 => {
                                    wide_read.insert(*id);
                                }
                                4 => {
                                    narrow_read.insert(*id);
                                }
                                _ => {}
                            },
                        }
                    }
                }
            }
        }

        let mut folded = 0i32;
        let mut blocks: Vec<SemanticBlock> = Vec::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            let mut changed = false;
            for index in 0..statements.len() {
                let (target_id, insert) = match &statements[index].kind {
                    SemanticStatementKind::Assign { target, value } => {
                        let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                            continue;
                        };
                        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &value.kind
                        else {
                            continue;
                        };
                        if name.as_ref() != LANE_WRITE {
                            continue;
                        }
                        (*id, value.clone())
                    }
                    _ => continue,
                };
                if wide_read.contains(&target_id) {
                    continue;
                }
                let Some(split) = Self::split(
                    &insert,
                    &definitions,
                    narrow_read.contains(&target_id),
                    &mut folded,
                ) else {
                    continue;
                };
                if Arc::ptr_eq(&split, &insert) {
                    continue;
                }
                if let SemanticStatementKind::Assign { target, .. } = &statements[index].kind {
                    let evidence = statements[index].evidence.clone();
                    statements[index] = SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: split,
                        },
                        evidence,
                    };
                    changed = true;
                }
            }
            blocks.push(if changed {
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(statements),
                    exception_successors: block.exception_successors.clone(),
                }
            } else {
                block.clone()
            });
        }

        if folded == 0 {
            (method, 0)
        } else {
            (AccessPathFolding::with_blocks(&method, blocks), folded)
        }
    }

    /// 链上（从这一条往底座走）有没有 4 字节的插入或 4 字节的底座。
    fn has_narrow_lane(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        depth: i32,
    ) -> bool {
        if depth > 8 {
            return false;
        }
        let current = SemanticDefinitions::deref(expression, definitions);
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && name.as_ref() == LANE_WRITE
            && arguments.len() == 3
        {
            return LaneInserts::unit_bytes(&current) == 4
                || Self::has_narrow_lane(&Arc::new(arguments[0].clone()), definitions, depth + 1);
        }
        LaneInserts::value_bytes(&current) == 4
    }

    /// `narrowlyRead`：拼出来的值被按 4 字节一条 lane 读：链上有没有 4 字节的插入都要拆。
    fn split(
        insert: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        narrowly_read: bool,
        folded: &mut i32,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &insert.kind else {
            return None;
        };
        if arguments.len() != 3 {
            return None;
        }
        let (host, lane, value) = (
            Arc::new(arguments[0].clone()),
            arguments[1].clone(),
            Arc::new(arguments[2].clone()),
        );
        let index = SemanticConstants::try_int64(&lane)?;
        if index < 0 {
            return None;
        }

        // 底座里更早的 8 字节插入一并拆（嵌套 insert 的情形；经局部接下来的那些由它们自己的赋值处理）。
        let split_host = if matches!(&host.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == LANE_WRITE)
        {
            Self::split(&host, definitions, narrowly_read, folded).unwrap_or_else(|| host.clone())
        } else {
            host.clone()
        };
        if LaneInserts::unit_bytes(insert) != 8
            || !(narrowly_read || Self::has_narrow_lane(&host, definitions, 0))
        {
            if Arc::ptr_eq(&split_host, &host) {
                return Some(insert.clone());
            }
            return Some(Self::with_arguments(
                insert,
                vec![(*split_host).clone(), lane, (*value).clone()],
                None,
            ));
        }

        // 拆出来的两次插入以 4 字节为单位（下标已换算）：宽度跟着改，不能沿用原来那次 8 字节插入的 AccessWidth。
        let evidence = insert.evidence.clone();
        let half = TypeConstraint::Float {
            width: 32,
            evidence: evidence.clone(),
        };
        let low = LaneInserts::part(&value, 8, 0, 4, &evidence);
        let high = LaneInserts::part(&value, 8, 1, 4, &evidence);
        let _ = half;
        let first = Self::with_arguments(
            insert,
            vec![
                (*split_host).clone(),
                Self::index(2 * index, &lane),
                (*low).clone(),
            ],
            Some(4),
        );
        *folded += 1;
        Some(Self::with_arguments(
            insert,
            vec![
                (*first).clone(),
                Self::index(2 * index + 1, &lane),
                (*high).clone(),
            ],
            Some(4),
        ))
    }

    fn index(value: i64, original: &SemanticExpression) -> SemanticExpression {
        SemanticExpression {
            kind: SemanticExpressionKind::Constant {
                value: khymics_core::ir::ConstValue::I64(value),
                written_to_register: false,
            },
            ty: original.ty.clone(),
            evidence: original.evidence.clone(),
        }
    }

    fn with_arguments(
        insert: &Arc<SemanticExpression>,
        arguments: Vec<SemanticExpression>,
        access_width: Option<i32>,
    ) -> Arc<SemanticExpression> {
        let mut kind = insert.kind.clone();
        if let SemanticExpressionKind::RuntimeIntrinsic {
            arguments: args,
            access_width: width,
            ..
        } = &mut kind
        {
            *args = Arc::from(arguments);
            if let Some(w) = access_width {
                *width = w;
            }
        }
        Arc::new(SemanticExpression {
            kind,
            ty: insert.ty.clone(),
            evidence: insert.evidence.clone(),
        })
    }
}
