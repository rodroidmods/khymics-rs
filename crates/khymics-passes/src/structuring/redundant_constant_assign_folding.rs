//! Port of `Khymics.Decompiler/Structuring/RedundantConstantAssignFolding.cs` (240 lines):
//! 局部此刻已经是这个常数，再赋一遍就去掉（前向数据流，异常边按抛出状态取交）。
//!
//! C# `internal static class RedundantConstantAssignFolding` 镜像为
//! `pub struct RedundantConstantAssignFolding` + `pub fn apply`。

use std::collections::HashMap;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap as CoreMap, SemanticExpressionWalk as CoreWalk, SemanticMethod,
    SemanticStatement, SemanticStatementKind,
};

use crate::semantics::semantic_constants::SemanticConstants;
use crate::semantics::semantic_flow::SemanticFlow;
use crate::semantics::semantic_reachability::SemanticReachability;

use super::flow_equivalence::StructuralEquality;
use super::structured_constant_condition_pass::evaluate;

/// C# `RedundantConstantAssignFolding`（internal static）。
pub struct RedundantConstantAssignFolding;

type Facts = HashMap<i32, Option<ValueKey>>;

/// C# `object?` 事实值的等价面：整数常数按数值（i64），其余按原 ConstValue；
/// `null` 常数记为 0（C# `Value` 对 null 返回 0L），未知（None）仍以 Option 外层区分。
#[derive(Clone, Debug, PartialEq)]
enum ValueKey {
    Null,
    Float32Bits(u32),
    Float64Bits(u64),
    Int(i64),
    Const(ConstValue),
}

fn facts_same(left: &Facts, right: &Facts) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .all(|(k, v)| right.get(k).is_some_and(|other| other == v))
}

impl RedundantConstantAssignFolding {
    /// C# `Apply(SemanticMethod)`。
    pub fn apply(method: SemanticMethod) -> SemanticMethod {
        let has_const_assign = method.blocks.iter().any(|block| {
            block.statements.iter().any(|statement| {
                matches!(&statement.kind, SemanticStatementKind::Assign { target, value } if matches!(target.kind, SemanticExpressionKind::Local { .. }) && matches!(value.kind, SemanticExpressionKind::Constant { .. }))
            })
        });
        if !has_const_assign {
            return method;
        }

        let blocks: HashMap<i32, &SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b)).collect();
        let predecessors = SemanticFlow::predecessors(&method, true, None);
        let order = SemanticFlow::reverse_post_order(&method, None);
        let mut entry: HashMap<i32, Facts> = HashMap::new();
        let mut exit: HashMap<i32, Facts> = HashMap::new();
        let mut thrown: HashMap<i32, Facts> = HashMap::new();
        let mut changed = true;
        let mut round = 0;
        while changed && round < 32 {
            changed = false;
            round += 1;
            for id in &order {
                let mut merged: Option<Facts> = if *id == method.entry_block_id {
                    Some(HashMap::new())
                } else {
                    None
                };
                if let Some(preds) = predecessors.get(id) {
                    for predecessor in preds {
                        let Some(pred_block) = blocks.get(predecessor) else {
                            continue;
                        };
                        let via_exception =
                            !SemanticReachability::statement_successors(pred_block).contains(id);
                        let facts_opt = if via_exception {
                            thrown.get(predecessor)
                        } else {
                            exit.get(predecessor)
                        };
                        let Some(facts) = facts_opt else {
                            continue;
                        };
                        merged = Some(match merged {
                            None => facts.clone(),
                            Some(current) => current
                                .into_iter()
                                .filter(|(k, v)| facts.get(k).is_some_and(|other| other == v))
                                .collect(),
                        });
                    }
                }
                let Some(merged) = merged else {
                    continue;
                };
                if !entry
                    .get(id)
                    .is_some_and(|before| facts_same(before, &merged))
                {
                    entry.insert(*id, merged.clone());
                    changed = true;
                }
                let mut state = merged.clone();
                let mut inner = merged;
                if let Some(block) = blocks.get(id) {
                    for statement in block.statements.iter() {
                        if !matches!(statement.kind, SemanticStatementKind::Branch { .. }) {
                            let stale: Vec<i32> = inner
                                .keys()
                                .copied()
                                .filter(|key| {
                                    !state.get(key).is_some_and(|v| Some(v) == inner.get(key))
                                })
                                .collect();
                            for key in stale {
                                inner.remove(&key);
                            }
                        }
                        transfer(statement, &mut state);
                    }
                }
                if !exit.get(id).is_some_and(|old| facts_same(old, &state)) {
                    exit.insert(*id, state);
                    changed = true;
                }
                if !thrown.get(id).is_some_and(|old| facts_same(old, &inner)) {
                    thrown.insert(*id, inner);
                    changed = true;
                }
            }
        }
        if changed {
            return method;
        }

        let mut result = SemanticMethod::new(
            method.method.clone(),
            method.is_static,
            method.return_type.clone(),
            method.parameters.clone(),
        );
        result.entry_block_id = method.entry_block_id;
        result.copy_metadata_from(&method, false);
        let mut removed = false;
        for block in &method.blocks {
            let Some(start) = entry.get(&block.id) else {
                result.add_block(block.clone());
                continue;
            };
            let mut state = start.clone();
            let mut kept: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            for statement in block.statements.iter() {
                let redundant = if let SemanticStatementKind::Assign { target, value } =
                    &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && matches!(value.kind, SemanticExpressionKind::Constant { .. })
                {
                    state
                        .get(id)
                        .is_some_and(|known| known.as_ref() == Some(&value_key_of(value)))
                } else {
                    false
                };
                if redundant {
                    removed = true;
                    continue;
                }
                if let SemanticStatementKind::ConditionalBranch {
                    condition,
                    true_block,
                    false_block,
                } = &statement.kind
                    && let Some(folded) = try_fold_branch_kind(
                        condition,
                        *true_block,
                        *false_block,
                        &state,
                        &statement.evidence,
                    )
                {
                    removed = true;
                    kept.push(folded);
                    continue;
                }
                transfer(statement, &mut state);
                kept.push(statement.clone());
            }
            if kept.len() == block.statements.len() {
                result.add_block(block.clone());
            } else {
                result.add_block(SemanticBlock::new(block.id, kept));
            }
        }
        if !removed {
            return method;
        }
        result.diagnostics.extend_from(&method.diagnostics);
        SemanticReachability::keep_reachable(&result, &IndexMap::<i32, SemanticBlock>::new())
    }
}

/// C# `TryFoldBranch` 的 kind 面（返回 Branch 语句或 None）。
fn try_fold_branch_kind(
    condition: &Arc<SemanticExpression>,
    true_block: i32,
    false_block: i32,
    state: &Facts,
    evidence: &khymics_core::evidence::EvidenceSet,
) -> Option<SemanticStatement> {
    if state.is_empty() {
        return None;
    }
    let simplified = simplify_with_known(condition, state);
    if Arc::ptr_eq(&simplified, condition) {
        return None;
    }
    evaluate(&simplified).map(|truth| SemanticStatement {
        kind: SemanticStatementKind::Branch {
            target_block: if truth { true_block } else { false_block },
        },
        evidence: evidence.clone(),
    })
}

/// C# `SimplifyWithKnown`。
fn simplify_with_known(
    expression: &Arc<SemanticExpression>,
    state: &Facts,
) -> Arc<SemanticExpression> {
    CoreMap::map_evaluated(
        expression.clone(),
        &|node: Arc<SemanticExpression>| match &node.kind {
            SemanticExpressionKind::Local { id, .. } => match state.get(id) {
                Some(Some(known)) => Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::Constant {
                        value: value_key_to_const(known),
                        written_to_register: false,
                    },
                    node.ty.clone(),
                    node.evidence.clone(),
                )),
                _ => node,
            },
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ssa.select" | "cselect") && arguments.len() == 3 => {
                if StructuralEquality::equal_expression(&arguments[1], &arguments[2]) {
                    Arc::new(arguments[1].clone())
                } else if let Some(truth) = evaluate(&arguments[0]) {
                    Arc::new(arguments[if truth { 1 } else { 2 }].clone())
                } else {
                    node
                }
            }
            _ => node,
        },
    )
}

fn transfer(statement: &SemanticStatement, state: &mut Facts) {
    for root in CoreWalk::roots(statement) {
        for id in SemanticFlow::by_ref_locals(&root) {
            state.remove(&id);
        }
    }
    match &statement.kind {
        SemanticStatementKind::Assign { target, value } => {
            let mut current: &SemanticExpression = target;
            while let SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } = &current.kind
            {
                current = receiver;
            }
            if let SemanticExpressionKind::Local { id, .. } = &current.kind {
                if matches!(target.kind, SemanticExpressionKind::Local { .. })
                    && matches!(value.kind, SemanticExpressionKind::Constant { .. })
                {
                    state.insert(*id, Some(value_key_of(value)));
                } else {
                    state.remove(id);
                }
            }
        }
        SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
            for argument in arguments.iter() {
                if let SemanticExpressionKind::Local { id, .. } = &argument.kind {
                    state.remove(id);
                }
            }
        }
        _ => {}
    }
}

/// C# `Value(SemanticExpression.Constant)`。
fn value_key_of(constant_expr: &SemanticExpression) -> ValueKey {
    if let SemanticExpressionKind::Constant { value, .. } = &constant_expr.kind {
        match value {
            ConstValue::Null => ValueKey::Null,
            ConstValue::F32(f) => ValueKey::Float32Bits(f.to_bits()),
            ConstValue::F64(d) => ValueKey::Float64Bits(d.to_bits()),
            ConstValue::Str(_) => ValueKey::Const(value.clone()),
            _ => match SemanticConstants::try_int64(constant_expr) {
                Some(integer) => ValueKey::Int(integer),
                None => ValueKey::Const(value.clone()),
            },
        }
    } else {
        ValueKey::Const(ConstValue::Undef)
    }
}

fn value_key_to_const(key: &ValueKey) -> ConstValue {
    match key {
        ValueKey::Null => ConstValue::Null,
        ValueKey::Float32Bits(bits) => ConstValue::F32(f32::from_bits(*bits)),
        ValueKey::Float64Bits(bits) => ConstValue::F64(f64::from_bits(*bits)),
        ValueKey::Int(v) => ConstValue::I64(*v),
        ValueKey::Const(c) => c.clone(),
    }
}
