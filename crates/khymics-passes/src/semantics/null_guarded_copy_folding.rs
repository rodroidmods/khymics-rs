//! Port of `Khymics.Decompiler/Semantics/NullGuardedCopyFolding.cs`.

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};

use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatementKind, TypeConstraint,
};

use super::semantic_constants::SemanticConstants;
use super::semantic_flow::SemanticFlow;
use super::semantic_reachability::SemanticReachability;

/// C# `{struct}Result`（`SemanticMethod Method, int Folded`）— 内部；公开 `apply` 保持既有签名。
pub struct NullGuardedCopyFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// `if (v == null) T = null; else T = v;` 就是 `T = v`。
pub struct NullGuardedCopyFolding;

impl NullGuardedCopyFolding {
    pub fn apply(method: SemanticMethod) -> SemanticMethod {
        apply_result(method).method
    }
}

pub fn apply_result(method: SemanticMethod) -> NullGuardedCopyFoldingResult {
    let blocks: IndexMap<i32, SemanticBlock> =
        method.blocks.iter().map(|b| (b.id, b.clone())).collect();
    let predecessors = SemanticFlow::predecessors(&method, true, None);
    let all_statements: Vec<_> = method
        .blocks
        .iter()
        .flat_map(|b| b.statements.iter())
        .collect();
    let reads = local_reads(
        &all_statements
            .iter()
            .map(|s| (*s).clone())
            .collect::<Vec<_>>(),
    );
    let mut writes: IndexMap<i32, i32> = IndexMap::new();
    for statement in &all_statements {
        if let SemanticStatementKind::Assign { target, .. } = &statement.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
        {
            *writes.entry(*id).or_insert(0) += 1;
        }
    }
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    for block in &method.blocks {
        if let Some(replacement) = try_fold(block, &blocks, &predecessors, &reads, &writes) {
            rewritten.insert(block.id, replacement);
        }
    }
    if rewritten.is_empty() {
        NullGuardedCopyFoldingResult { method, folded: 0 }
    } else {
        let folded = rewritten.len() as i32;
        NullGuardedCopyFoldingResult {
            method: SemanticReachability::keep_reachable(&method, &rewritten),
            folded,
        }
    }
}

fn try_fold(
    block: &SemanticBlock,
    blocks: &IndexMap<i32, SemanticBlock>,
    predecessors: &IndexMap<i32, Vec<i32>>,
    reads: &IndexMap<i32, i32>,
    writes: &IndexMap<i32, i32>,
) -> Option<SemanticBlock> {
    let last = block.statements.last()?;
    let SemanticStatementKind::ConditionalBranch {
        condition,
        true_block,
        false_block,
    } = &last.kind
    else {
        return None;
    };
    let (tested, true_when_null) = try_null_test(condition)?;
    let (null_arm, value_arm) = if true_when_null {
        (*true_block, *false_block)
    } else {
        (*false_block, *true_block)
    };
    let (null_assigns, null_join, _) = try_arm(blocks, predecessors, null_arm, false, None)?;
    let (value_assigns, value_join, value_exceptions) =
        try_arm(blocks, predecessors, value_arm, true, Some(&tested))?;
    if null_join != value_join || !paired(&null_assigns, &value_assigns, &tested, reads, writes) {
        return None;
    }
    // 值臂带异常边且与当前块不同：直接改成无条件跳进值臂（空臂不可达被删）。
    if !value_exceptions.is_empty()
        && !same_exceptions(&block.exception_successors, &value_exceptions)
    {
        let mut statements: Vec<_> = block.statements[..block.statements.len() - 1].to_vec();
        statements.push(branch_stmt(value_arm, &last.evidence));
        return Some(SemanticBlock::with_exception_successors(
            block.id,
            statements,
            block.exception_successors.clone(),
        ));
    }
    let mut statements: Vec<_> = block.statements[..block.statements.len() - 1].to_vec();
    statements.extend(value_assigns.iter().cloned());
    statements.push(branch_stmt(value_join, &last.evidence));
    Some(SemanticBlock::with_exception_successors(
        block.id,
        statements,
        block.exception_successors.clone(),
    ))
}

fn branch_stmt(
    target: i32,
    evidence: &khymics_core::evidence::EvidenceSet,
) -> khymics_core::ir::SemanticStatement {
    khymics_core::ir::SemanticStatement {
        kind: SemanticStatementKind::Branch {
            target_block: target,
        },
        evidence: evidence.clone(),
    }
}

fn same_exceptions(left: &[i32], right: &[i32]) -> bool {
    left == right
}

/// 一臂：沿单前驱链走（至多八块），收集赋值，停在第一个不止一个前驱的块（汇合点）。
/// 值臂（`tested` 有值）里还允许被测对象自己的判空抛 InvalidCastException 检查：
/// 值臂只在被测对象非空时到达，`if (v == 0) throw` 走不到、`if (v != 0) goto join` 恒真。
fn try_arm(
    blocks: &IndexMap<i32, SemanticBlock>,
    predecessors: &IndexMap<i32, Vec<i32>>,
    id: i32,
    allow_exceptions: bool,
    tested: Option<&Arc<SemanticExpression>>,
) -> Option<(Vec<khymics_core::ir::SemanticStatement>, i32, Vec<i32>)> {
    let mut assigns: Vec<khymics_core::ir::SemanticStatement> = Vec::new();
    let mut exceptions: Vec<i32> = Vec::new();
    let mut current = id;
    for _ in 0..8 {
        if predecessors.get(&current).map(|v| v.len()).unwrap_or(0) != 1 {
            return Some((assigns, current, exceptions));
        }
        let block = blocks.get(&current)?;
        if !allow_exceptions && !block.exception_successors.is_empty() {
            return None;
        }
        let last = block.statements.last()?;
        let next = match &last.kind {
            SemanticStatementKind::Branch { target_block } => *target_block,
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => {
                let tested = tested?;
                let (tested_value, true_when_null) = try_null_test(condition)?;
                if !same_value(&tested_value, tested) {
                    return None;
                }
                let (null_side, other) = if true_when_null {
                    (*true_block, *false_block)
                } else {
                    (*false_block, *true_block)
                };
                if throws_invalid_cast(null_side, blocks) {
                    other
                } else if throws_invalid_cast(other, blocks) {
                    null_side
                } else {
                    return None;
                }
            }
            _ => return None,
        };
        if block.statements[..block.statements.len() - 1]
            .iter()
            .any(|s| !matches!(s.kind, SemanticStatementKind::Assign { .. }))
        {
            return None;
        }
        if !block.exception_successors.is_empty() {
            if !exceptions.is_empty() && exceptions != block.exception_successors.as_ref() {
                return None;
            }
            exceptions = block.exception_successors.to_vec();
        }
        assigns.extend(
            block.statements[..block.statements.len() - 1]
                .iter()
                .cloned(),
        );
        current = next;
    }
    None
}

/// 块（可经无条件跳转）以抛 InvalidCastException 收尾。
fn throws_invalid_cast(block_id: i32, blocks: &IndexMap<i32, SemanticBlock>) -> bool {
    let mut current = block_id;
    for _ in 0..4 {
        let Some(block) = blocks.get(&current) else {
            return false;
        };
        let Some(last) = block.statements.last() else {
            return false;
        };
        match &last.kind {
            SemanticStatementKind::Throw { value, .. } => {
                return matches!(
                    &value.kind,
                    SemanticExpressionKind::NewObject { object_type, .. }
                        if object_type.namespace.as_ref() == "System"
                            && object_type.name.as_ref() == "InvalidCastException"
                );
            }
            SemanticStatementKind::Branch { target_block } => current = *target_block,
            _ => return false,
        }
    }
    false
}

fn paired(
    null_assigns: &[khymics_core::ir::SemanticStatement],
    value_assigns: &[khymics_core::ir::SemanticStatement],
    tested: &Arc<SemanticExpression>,
    reads: &IndexMap<i32, i32>,
    writes: &IndexMap<i32, i32>,
) -> bool {
    if null_assigns.is_empty() {
        return false;
    }
    for assign in null_assigns {
        let SemanticStatementKind::Assign { target, value } = &assign.kind else {
            return false;
        };
        if !is_null_constant(value) || !is_pure_storage(target) {
            return false;
        }
    }
    let arm_reads = local_reads(value_assigns);
    let mut temporaries: IndexSet<i32> = IndexSet::new();
    let mut stores: Vec<&khymics_core::ir::SemanticStatement> = Vec::new();
    for assign in value_assigns {
        let SemanticStatementKind::Assign { target, value } = &assign.kind else {
            return false;
        };
        let root = uncast_value(value);
        let root_is_temp = matches!(&root.kind, SemanticExpressionKind::Local { id, .. } if temporaries.contains(id));
        if same_value(target, tested) || !(same_value(&root, tested) || root_is_temp) {
            return false;
        }
        if let SemanticExpressionKind::Local { id, .. } = &target.kind
            && writes.get(id).copied().unwrap_or(0) == 1
            && reads.get(id).copied().unwrap_or(0) == arm_reads.get(id).copied().unwrap_or(0)
        {
            temporaries.insert(*id);
            continue;
        }
        stores.push(assign);
    }
    stores.len() == null_assigns.len()
        && stores
            .iter()
            .zip(null_assigns.iter())
            .all(|(value_stmt, null_stmt)| {
                let SemanticStatementKind::Assign { target: a, .. } = &value_stmt.kind else {
                    return false;
                };
                let SemanticStatementKind::Assign { target: b, .. } = &null_stmt.kind else {
                    return false;
                };
                same_storage(a, b)
            })
}

fn local_reads(statements: &[khymics_core::ir::SemanticStatement]) -> IndexMap<i32, i32> {
    let mut reads: IndexMap<i32, i32> = IndexMap::new();
    for statement in statements {
        let nodes: Vec<Arc<SemanticExpression>> = match &statement.kind {
            SemanticStatementKind::Assign { target, value }
                if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
            {
                SemanticExpressionWalk::all(Some(value))
            }
            _ => SemanticExpressionWalk::all_statement(statement),
        };
        for node in nodes {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                *reads.entry(*id).or_insert(0) += 1;
            }
        }
    }
    reads
}

fn try_null_test(condition: &Arc<SemanticExpression>) -> Option<(Arc<SemanticExpression>, bool)> {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &condition.kind
    else {
        return None;
    };
    if !matches!(operator.as_ref(), "==" | "!=") {
        return None;
    }
    let tested = if is_null_constant(right) {
        left.clone()
    } else if is_null_constant(left) {
        right.clone()
    } else {
        return None;
    };
    if !matches!(
        tested.kind,
        SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
    ) {
        return None;
    }
    Some((tested, operator.as_ref() == "=="))
}

fn is_null_constant(expression: &SemanticExpression) -> bool {
    matches!(
        &expression.kind,
        SemanticExpressionKind::Constant {
            value: ConstValue::Null,
            ..
        }
    ) || SemanticConstants::try_int64(expression) == Some(0)
}

fn uncast_value(expression: &SemanticExpression) -> Arc<SemanticExpression> {
    let mut current = Arc::new(expression.clone());
    while let SemanticExpressionKind::Unary { operator, operand } = &current.kind {
        if !matches!(operator.as_ref(), "cast" | "as")
            || matches!(current.ty, TypeConstraint::ManagedValue { .. })
        {
            break;
        }
        current = operand.clone();
    }
    current
}

fn same_value(left: &SemanticExpression, right: &SemanticExpression) -> bool {
    match (&left.kind, &right.kind) {
        (
            SemanticExpressionKind::Local { id: a, .. },
            SemanticExpressionKind::Local { id: b, .. },
        ) => a == b,
        (
            SemanticExpressionKind::Parameter { index: a, .. },
            SemanticExpressionKind::Parameter { index: b, .. },
        ) => a == b,
        _ => false,
    }
}

fn is_pure_storage(target: &SemanticExpression) -> bool {
    match &target.kind {
        SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. } => true,
        SemanticExpressionKind::Field { receiver: None, .. } => true,
        SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } => {
            is_pure_storage(receiver)
                || matches!(receiver.kind, SemanticExpressionKind::Parameter { .. })
        }
        _ => false,
    }
}

fn same_storage(left: &SemanticExpression, right: &SemanticExpression) -> bool {
    match (&left.kind, &right.kind) {
        (
            SemanticExpressionKind::Local { id: a, .. },
            SemanticExpressionKind::Local { id: b, .. },
        ) => a == b,
        (
            SemanticExpressionKind::Parameter { index: a, .. },
            SemanticExpressionKind::Parameter { index: b, .. },
        ) => a == b,
        (
            SemanticExpressionKind::Field {
                key: ka,
                receiver: ra,
                is_static: sa,
            },
            SemanticExpressionKind::Field {
                key: kb,
                receiver: rb,
                is_static: sb,
            },
        ) => {
            ka == kb
                && sa == sb
                && match (ra, rb) {
                    (None, None) => true,
                    (Some(a), Some(b)) => same_storage(a, b),
                    _ => false,
                }
        }
        _ => false,
    }
}
