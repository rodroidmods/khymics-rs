//! Port of `Khymics.Decompiler/Semantics/SoleLaneLoadNarrowing.cs`.
//!
//! 成对读（`ldp`，降成 `v = load.compound(B, d)` 加按 lane 取的 `load.compound_part(v, k)`）只用到其中一条 lane 时，
//! 就是一次 `B + d + k·w` 处的 w 字节读（w 是指令给出的 lane 宽）。另一路的读没有副作用，去掉它不改语义；
//! 只认赋值一次、每次使用都是同一条 lane 的那种。

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness,
    TypeConstraint,
};

use super::semantic_constants::SemanticConstants;

/// C# `record SoleLaneLoadNarrowingResult(SemanticMethod Method, int Narrowed)`.
#[derive(Debug)]
pub struct SoleLaneLoadNarrowingResult {
    pub method: SemanticMethod,
    pub narrowed: i32,
}

pub struct SoleLaneLoadNarrowing;

struct LaneInfo {
    index: i64,
    width: i32,
}

impl SoleLaneLoadNarrowing {
    pub fn apply(method: SemanticMethod) -> SoleLaneLoadNarrowingResult {
        let mut assignments: HashMap<i32, i32> = HashMap::new();
        let mut occurrences: HashMap<i32, i32> = HashMap::new();
        let mut lanes: HashMap<i32, Vec<Arc<SemanticExpression>>> = HashMap::new();
        let mut compounds: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let assign_target: Option<&Arc<SemanticExpression>> =
                    if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                        if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                            *assignments.entry(*id).or_insert(0) += 1;
                            if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.compound")
                            {
                                compounds.insert(*id, value.clone());
                            }
                        }
                        Some(target)
                    } else {
                        None
                    };
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                        && !assign_target.is_some_and(|target| Arc::ptr_eq(target, &expression))
                    {
                        *occurrences.entry(*id).or_insert(0) += 1;
                    }
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } = &expression.kind
                        && name.as_ref() == "load.compound_part"
                        && arguments.len() == 2
                        && let SemanticExpressionKind::Local { id: whole_id, .. } =
                            &arguments[0].kind
                    {
                        lanes.entry(*whole_id).or_default().push(expression.clone());
                    }
                }
            }
        }

        // 每颗候选：它那唯一的一条 lane（序号、宽度、类型）。
        let mut narrowed: HashMap<i32, (Arc<SemanticExpression>, TypeConstraint)> = HashMap::new();
        for (local, compound) in &compounds {
            let Some(used) = lanes.get(local) else {
                continue;
            };
            if assignments.get(local).copied().unwrap_or(0) != 1
                || used.len() as i32 != occurrences.get(local).copied().unwrap_or(0)
            {
                continue;
            }
            let Some(first) = Self::lane(&used[0]) else {
                continue;
            };
            if first.index <= 0 {
                continue;
            }
            if used.iter().any(|lane| {
                Self::lane(lane)
                    .is_none_or(|info| info.index != first.index || info.width != first.width)
            }) {
                continue;
            }
            if SemanticExpressionWalk::all(Some(compound)).iter().any(|item| {
                matches!(&item.kind, SemanticExpressionKind::Local { id, .. } if id == local)
            }) {
                continue;
            }
            let Some(read) = Self::narrow(compound, first.index, first.width, &used[0].ty) else {
                continue;
            };
            narrowed.insert(*local, (read, used[0].ty.clone()));
        }

        let count = Cell::new(0i32);
        let result = SemanticExpressionMap::map_method(&method, &|expression| {
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &expression.kind
                && name.as_ref() == "load.compound_part"
                && arguments.len() == 2
                && let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
                && let Some((_, replaced_type)) = narrowed.get(id)
            {
                count.set(count.get() + 1);
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Local {
                        id: *id,
                        preferred_name: match &arguments[0].kind {
                            SemanticExpressionKind::Local { preferred_name, .. } => {
                                preferred_name.clone()
                            }
                            _ => None,
                        },
                        ssa_identity: 0,
                    },
                    ty: replaced_type.clone(),
                    evidence: expression.evidence.clone(),
                });
            }
            expression
        });
        if count.get() == 0 {
            return SoleLaneLoadNarrowingResult {
                method,
                narrowed: 0,
            };
        }

        let mut rebuilt = SemanticMethod::new(
            method.method.clone(),
            method.is_static,
            method.return_type.clone(),
            method.parameters.clone(),
        );
        for block in &result.blocks {
            let statements: Vec<SemanticStatement> = block
                .statements
                .iter()
                .map(|statement| {
                    if let SemanticStatementKind::Assign { target, value: _ } = &statement.kind
                        && let SemanticExpressionKind::Local { id, .. } = &target.kind
                        && let Some((read, replaced_type)) = narrowed.get(id)
                    {
                        let mut new_target = (**target).clone();
                        new_target.ty = replaced_type.clone();
                        return SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: Arc::new(new_target),
                                value: read.clone(),
                            },
                            evidence: statement.evidence.clone(),
                        };
                    }
                    statement.clone()
                })
                .collect();
            rebuilt.add_block(SemanticBlock {
                id: block.id,
                statements: Arc::from(statements),
                exception_successors: block.exception_successors.clone(),
            });
        }
        rebuilt.entry_block_id = result.entry_block_id;
        rebuilt.copy_metadata_from(&result, true);
        SoleLaneLoadNarrowingResult {
            method: rebuilt,
            narrowed: count.get(),
        }
    }

    fn lane(expression: &Arc<SemanticExpression>) -> Option<LaneInfo> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            arguments,
            access_width,
            ..
        } = &expression.kind
        else {
            return None;
        };
        if arguments.len() != 2 || *access_width <= 0 {
            return None;
        }
        let index = SemanticConstants::try_int64(&arguments[1]).filter(|i| *i >= 0)?;
        Some(LaneInfo {
            index,
            width: *access_width,
        })
    }

    /// `load.compound(B[, d])` 的第 `index` 条 lane 换成 `load.unknown(B, d + index·width)`。
    fn narrow(
        compound: &Arc<SemanticExpression>,
        index: i64,
        width: i32,
        ty: &TypeConstraint,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            arguments,
            access_width,
            ..
        } = &compound.kind
        else {
            return None;
        };
        let evidence = &compound.evidence;
        if arguments.is_empty() || arguments.len() > 2 {
            return None;
        }
        if *access_width > 0 && (index + 1) * width as i64 > *access_width as i64 {
            return None;
        }
        let displacement = if arguments.len() == 2 {
            SemanticConstants::try_int64(&arguments[1])?
        } else {
            0
        };
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from("load.unknown"),
                arguments: Arc::from([
                    arguments[0].clone(),
                    SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::I64(displacement + index * width as i64),
                            written_to_register: false,
                        },
                        ty: TypeConstraint::Integer {
                            width: 64,
                            signedness: Signedness::Unknown,
                            evidence: evidence.clone(),
                            is_character: false,
                            is_zero_literal: false,
                        },
                        evidence: evidence.clone(),
                    },
                ]),
                access: None,
                is_slot_address: false,
                access_width: width,
                structure_return: None,
                calls_resolved_method: false,
                float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                usage_method: None,
                usage_field: None,
            },
            ty: ty.clone(),
            evidence: evidence.clone(),
        }))
    }
}
