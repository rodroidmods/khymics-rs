//! Port of `Khymics.Decompiler/Semantics/VectorPairLoadSplitting.cs`.
//!
//! `ldp d1, d2, [x0, #0x10]` 接着按 lane 算：每一路就是一次 `ldr d`，读的是相邻的两个 float，不是一颗 double。
//! 只拆有 lane 用法的那种；两路都只是整颗搬运或整颗当 double 用的不动。
//!
//! NOTE(port): `SemanticReachability.KeepReachable` 在 Wave 0 落地后应改引（本地镜像 `keep_reachable`）。

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticMethod,
    SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};

use super::semantic_constants::SemanticConstants;
use super::semantic_reachability::SemanticReachability;
use crate::analysis::origins::origin_scope::OriginScope;

const LANE_READ: &str = "load.compound_part";
const LANE_WRITE: &str = "insert.compound_part";

pub struct VectorPairLoadSplitting;

impl VectorPairLoadSplitting {
    pub fn apply(method: SemanticMethod) -> SemanticMethod {
        let mut mentions: IndexMap<i32, i32> = IndexMap::new();
        let mut lane_used: IndexSet<i32> = IndexSet::new();
        let mut copies: Vec<(i32, i32)> = Vec::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id: dst, .. } = &target.kind
                && let SemanticExpressionKind::Local { id: src, .. } = &value.kind
            {
                copies.push((*dst, *src));
            }
            for expression in khymics_core::ir::SemanticExpressionWalk::all_statement(statement) {
                match &expression.kind {
                    SemanticExpressionKind::Local { id, .. } => {
                        *mentions.entry(*id).or_insert(0) += 1;
                    }
                    SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } if (name.as_ref() == LANE_READ || name.as_ref() == LANE_WRITE)
                        && matches!(
                            arguments.first().map(|arg| &arg.kind),
                            Some(SemanticExpressionKind::Local { .. })
                        ) =>
                    {
                        if let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind {
                            lane_used.insert(*id);
                        }
                    }
                    _ => {}
                }
            }
        }

        // 局部经 φ 拷贝流到按 lane 读 / 写的后继局部时，源局部同样属于按 lane 使用的向量。
        let mut changed = true;
        while changed {
            changed = false;
            for (dst, src) in &copies {
                if lane_used.contains(dst) && lane_used.insert(*src) {
                    changed = true;
                }
            }
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            let mut index = statements.len() as i32 - 1;
            while index >= 0 {
                let idx = index as usize;
                let matched = Self::match_load(&statements[idx]);
                if let Some((token_id, load_evidence, addressing)) = matched {
                    let parts = Self::parts(&statements, idx + 1, token_id);
                    let address_of = Self::address(&addressing);
                    if !parts.is_empty()
                        && mentions.get(&token_id).copied().unwrap_or(0) == parts.len() as i32 + 1
                        && let Some((address, displacement)) = address_of
                        && parts.iter().any(|part| lane_used.contains(&part.1.id()))
                        && parts
                            .iter()
                            .all(|part| mentions.get(&part.1.id()).copied().unwrap_or(0) > 0)
                    {
                        for (at, target, lane, part) in &parts {
                            let offset = SemanticExpression::constant(
                                ConstValue::I64(displacement + lane * 8),
                                TypeConstraint::Integer {
                                    width: 64,
                                    signedness: Signedness::Signed,
                                    evidence: load_evidence.clone(),
                                    is_character: false,
                                    is_zero_literal: false,
                                },
                                load_evidence.clone(),
                            );
                            statements[*at] = SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: target.clone(),
                                    value: Arc::new(SemanticExpression {
                                        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                                            name: Arc::from("load.unknown"),
                                            arguments: Arc::from(vec![address.clone(), offset]),
                                            access: None,
                                            is_slot_address: false,
                                            access_width: 8,
                                            structure_return: None,
                                            calls_resolved_method: false,
                                            float_registers: Arc::from(Vec::new()),
                                            argument_registers: Arc::from(Vec::new()),
                                            usage_method: None,
                                            usage_field: None,
                                        },
                                        ty: part.ty.clone(),
                                        evidence: part.evidence.clone(),
                                    }),
                                },
                                evidence: part.evidence.clone(),
                            };
                        }
                        statements.remove(idx);
                        rewritten.insert(
                            block.id,
                            SemanticBlock {
                                id: block.id,
                                statements: Arc::from(statements.clone()),
                                exception_successors: block.exception_successors.clone(),
                            },
                        );
                    }
                }
                index -= 1;
            }
        }

        if rewritten.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }

    fn match_load(
        statement: &SemanticStatement,
    ) -> Option<(
        i32,
        khymics_core::evidence::EvidenceSet,
        Vec<SemanticExpression>,
    )> {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return None;
        };
        let SemanticExpressionKind::Local { id, .. } = &target.kind else {
            return None;
        };
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &value.kind
        else {
            return None;
        };
        if name.as_ref() != "load.compound" || *access_width != 16 {
            return None;
        }
        Some((*id, value.evidence.clone(), arguments.to_vec()))
    }

    /// 紧跟在令牌后面的各路： 一路 8 字节，读进 v 寄存器。
    fn parts(
        statements: &[SemanticStatement],
        start: usize,
        token: i32,
    ) -> Vec<(usize, Arc<SemanticExpression>, i64, SemanticExpression)> {
        let mut parts = Vec::new();
        for index in start..statements.len() {
            let SemanticStatementKind::Assign { target, value } = &statements[index].kind else {
                break;
            };
            let SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments,
                access_width,
                ..
            } = &value.kind
            else {
                break;
            };
            if name.as_ref() != LANE_READ
                || *access_width != 8
                || arguments.len() != 2
                || !matches!(&arguments[0].kind, SemanticExpressionKind::Local { id, .. } if *id == token)
                || !Self::is_vector_lane_part(target, &value.ty)
                || SemanticConstants::try_int64(&arguments[1]).is_none()
            {
                break;
            }
            let lane = SemanticConstants::try_int64(&arguments[1]).unwrap();
            parts.push((index, target.clone(), lane, (**value).clone()));
        }
        parts
    }

    /// 读进 FP/SIMD d 寄存器的 8 字节一路：标成浮点 / 未知，或被位置上的宿主结构体临时标成 ManagedValue 的 v 寄存器（绝不是通用寄存器 x/w）。
    fn is_vector_lane_part(target: &Arc<SemanticExpression>, part_type: &TypeConstraint) -> bool {
        matches!(
            part_type,
            TypeConstraint::Float { .. } | TypeConstraint::Unknown { .. }
        ) || matches!(part_type, TypeConstraint::ManagedValue { .. })
            && OriginScope::is_general_register_word(target) != Some(true)
            && matches!(&target.kind, SemanticExpressionKind::Local { preferred_name: Some(name), .. }
                    if name.len() >= 2
                        && name.as_bytes()[0] == b'v'
                        && name.as_bytes()[1..].iter().all(|b| b.is_ascii_digit()))
    }

    fn address(arguments: &[SemanticExpression]) -> Option<(SemanticExpression, i64)> {
        let is_base = |expr: &SemanticExpression| {
            matches!(
                expr.kind,
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
            )
        };
        match arguments {
            [first] if is_base(first) => Some((first.clone(), 0)),
            [first, offset] if is_base(first) => SemanticConstants::try_int64(offset)
                .map(|displacement| (first.clone(), displacement)),
            _ => None,
        }
    }
}

trait LocalId {
    fn id(&self) -> i32;
}

impl LocalId for Arc<SemanticExpression> {
    fn id(&self) -> i32 {
        match &self.kind {
            SemanticExpressionKind::Local { id, .. } => *id,
            _ => -1,
        }
    }
}
