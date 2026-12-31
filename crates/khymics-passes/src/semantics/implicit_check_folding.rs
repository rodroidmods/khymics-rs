//! Port of `Khymics.Decompiler/Semantics/ImplicitCheckFolding.cs`.
//! C# 是 `partial` 类：守卫访问在同目录的 GuardedAccess partial
//! （`implicit_check_folding_guarded_access.rs`，impl 块）。

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};

use khymics_core::ir::{
    ConstValue, ManagedArrayType, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    SyntheticNoreturn, TypeConstraint,
};

use super::async_state_machine_graph::AsyncStateMachineGraph;
use super::implicit_check_folding_guarded_access::guarded_access_entry;
use super::runtime_operations::RuntimeOperation;
use super::semantic_constants::SemanticConstants;
use super::semantic_reachability::SemanticReachability;

/// C# `{struct}Result` — 内部；公开 `apply` 保持既有签名。
pub struct ImplicitCheckFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// 删掉 il2cpp 内联出来的空引用检查与数组越界检查——这两件事 C# 的 `a.b` 与 `arr[i]` 本身就会做。
pub struct ImplicitCheckFolding;

#[derive(Default)]
pub(crate) struct Dereferences {
    pub locals: IndexSet<i32>,
    pub parameters: IndexSet<i32>,
}

impl Dereferences {
    pub(crate) fn contains(&self, value: &SemanticExpression) -> bool {
        match &value.kind {
            SemanticExpressionKind::Local { id, .. } => self.locals.contains(id),
            SemanticExpressionKind::Parameter { index, .. } => self.parameters.contains(index),
            _ => false,
        }
    }
}

impl ImplicitCheckFolding {
    pub fn apply(method: SemanticMethod) -> SemanticMethod {
        apply_result(method).method
    }

    /// 失败边抛 NullReference 的运行时抛出助手判定（供其它趟复用，C# internal）。
    pub fn fails_with_null_reference(block_id: i32, blocks: &IndexMap<i32, SemanticBlock>) -> bool {
        is_runtime_throw(block_id, blocks)
            || throws_runtime_exception(block_id, "NullReferenceException", blocks)
    }

    pub fn throws_null_reference(block_id: i32, blocks: &IndexMap<i32, SemanticBlock>) -> bool {
        throws_runtime_exception(block_id, "NullReferenceException", blocks)
    }
}

pub fn apply_result(method: SemanticMethod) -> ImplicitCheckFoldingResult {
    let blocks: IndexMap<i32, SemanticBlock> =
        method.blocks.iter().map(|b| (b.id, b.clone())).collect();
    let single_assignments = single_assignments(&method);
    let length_locals = length_locals(&method, &single_assignments);
    let dereferenced = Dereferences::collect(&method);
    let definitions = local_definitions(&method);
    let casts: Vec<(Arc<SemanticExpression>, Arc<SemanticExpression>)> = method
        .blocks
        .iter()
        .flat_map(|b| b.statements.iter())
        .filter_map(|s| match &s.kind {
            SemanticStatementKind::Assign { target, value }
                if matches!(&value.kind, SemanticExpressionKind::Unary { operator, .. } if matches!(operator.as_ref(), "cast" | "as")) =>
            {
                Some((target.clone(), value.clone()))
            }
            _ => None,
        })
        .collect();
    let mut folded = 0i32;
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    for block in &method.blocks {
        let Some(last) = block.statements.last() else {
            continue;
        };
        let SemanticStatementKind::ConditionalBranch {
            condition,
            true_block,
            false_block,
        } = &last.kind
        else {
            continue;
        };
        let kept = raised_bounds_check(condition, *true_block, *false_block, &blocks)
            .or_else(|| {
                safe_branch(
                    condition,
                    *true_block,
                    *false_block,
                    &blocks,
                    &single_assignments,
                    &length_locals,
                    &dereferenced,
                    &casts,
                )
            })
            .or_else(|| {
                guarded_access_entry(
                    condition,
                    *true_block,
                    *false_block,
                    &blocks,
                    &single_assignments,
                    &definitions,
                )
            });
        let Some(kept) = kept else {
            continue;
        };
        folded += 1;
        let mut statements: Vec<SemanticStatement> =
            block.statements[..block.statements.len() - 1].to_vec();
        statements.push(SemanticStatement {
            kind: SemanticStatementKind::Branch { target_block: kept },
            evidence: last.evidence.clone(),
        });
        rewritten.insert(
            block.id,
            SemanticBlock::with_exception_successors(
                block.id,
                statements,
                block.exception_successors.clone(),
            ),
        );
    }
    if folded == 0 {
        ImplicitCheckFoldingResult { method, folded: 0 }
    } else {
        ImplicitCheckFoldingResult {
            method: SemanticReachability::keep_reachable(&method, &rewritten),
            folded,
        }
    }
}

fn raised_bounds_check(
    condition: &Arc<SemanticExpression>,
    true_block: i32,
    false_block: i32,
    blocks: &IndexMap<i32, SemanticBlock>,
) -> Option<i32> {
    if !AsyncStateMachineGraph::is_side_effect_free(condition) {
        return None;
    }
    match (
        raises_bounds_exception(true_block, blocks),
        raises_bounds_exception(false_block, blocks),
    ) {
        (true, false) => Some(false_block),
        (false, true) => Some(true_block),
        _ => None,
    }
}

fn raises_bounds_exception(block_id: i32, blocks: &IndexMap<i32, SemanticBlock>) -> bool {
    let mut current = block_id;
    for _ in 0..4 {
        let Some(block) = blocks.get(&current) else {
            return false;
        };
        if block.statements.is_empty() {
            return false;
        }
        if block.statements[..block.statements.len() - 1]
            .iter()
            .any(|statement| {
                !matches!(&statement.kind, SemanticStatementKind::Assign { target, value }
                if matches!(target.kind, SemanticExpressionKind::Local { .. })
                    && AsyncStateMachineGraph::is_side_effect_free(value))
            })
        {
            return false;
        }
        match &block.statements.last().expect("last").kind {
            SemanticStatementKind::Throw {
                value,
                runtime_raised: true,
                ..
            } => {
                return matches!(&value.kind, SemanticExpressionKind::NewObject { object_type, arguments, .. }
                    if object_type.name.as_ref() == "IndexOutOfRangeException" && arguments.is_empty());
            }
            SemanticStatementKind::Branch { target_block } => {
                current = *target_block;
            }
            _ => return false,
        }
    }
    false
}

fn safe_branch(
    condition_input: &Arc<SemanticExpression>,
    true_block: i32,
    false_block: i32,
    blocks: &IndexMap<i32, SemanticBlock>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    length_locals: &IndexSet<i32>,
    dereferenced: &Dereferences,
    casts: &[(Arc<SemanticExpression>, Arc<SemanticExpression>)],
) -> Option<i32> {
    let (mut condition, mut negated) = unwrap(resolve(condition_input, assignments));
    while let SemanticExpressionKind::Unary {
        operator, operand, ..
    } = &condition.kind
    {
        if !matches!(operator.as_ref(), "!" | "not") {
            break;
        }
        negated = !negated;
        let next = resolve(operand, assignments);
        condition = next;
    }
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &condition.kind
    else {
        return None;
    };
    let (when_true, when_false) = if negated {
        (false_block, true_block)
    } else {
        (true_block, false_block)
    };
    if let Some(length_holds) = try_constant_length_compare(operator, left, right, assignments) {
        return Some(if length_holds { when_true } else { when_false });
    }
    let (failing, expected) = failing_branch(
        operator,
        left,
        right,
        assignments,
        length_locals,
        dereferenced,
    )?;
    let leftover = leftover_dispatch_throw(
        operator,
        left,
        right,
        assignments,
        when_true,
        when_false,
        blocks,
    )
    .or_else(|| {
        array_store_type_check(
            operator,
            left,
            right,
            assignments,
            when_true,
            when_false,
            blocks,
        )
    })
    .or_else(|| {
        leftover_sealed_cast_throw(
            operator,
            left,
            right,
            assignments,
            when_true,
            when_false,
            blocks,
        )
    })
    .or_else(|| {
        leftover_castclass_throw(
            operator,
            left,
            right,
            assignments,
            when_true,
            when_false,
            blocks,
            casts,
        )
    });
    if let Some(kept) = leftover {
        return Some(kept);
    }
    let _ = expected;
    match failing {
        true => {
            if (is_runtime_throw(when_true, blocks) && may_throw(when_true, &expected, blocks))
                || is_fallthrough_helper(when_true, when_false, blocks)
            {
                Some(when_false)
            } else {
                None
            }
        }
        false => {
            if (is_runtime_throw(when_false, blocks) && may_throw(when_false, &expected, blocks))
                || is_fallthrough_helper(when_false, when_true, blocks)
            {
                Some(when_true)
            } else {
                None
            }
        }
    }
}

fn may_throw(failing: i32, expected: &str, blocks: &IndexMap<i32, SemanticBlock>) -> bool {
    raised_exception_name(failing, blocks).is_none_or(|name| name == expected)
}

fn raised_exception_name(block_id: i32, blocks: &IndexMap<i32, SemanticBlock>) -> Option<String> {
    let mut current = block_id;
    for _ in 0..4 {
        let block = blocks.get(&current)?;
        if block.statements.is_empty() {
            return None;
        }
        if block.statements[..block.statements.len() - 1]
            .iter()
            .any(is_throw_helper_statement)
        {
            return None;
        }
        match &block.statements.last().expect("last").kind {
            SemanticStatementKind::Throw {
                value,
                runtime_raised: true,
                is_rethrow: _,
                ..
            } if matches!(
                &value.kind,
                SemanticExpressionKind::NewObject { object_type: _, .. }
            ) && !SyntheticNoreturn::is_terminator(&SemanticStatement {
                kind: SemanticStatementKind::Throw {
                    value: value.clone(),
                    runtime_raised: true,
                    is_rethrow: false,
                },
                evidence: block.statements.last().expect("last").evidence.clone(),
            }) =>
            {
                if let SemanticExpressionKind::NewObject { object_type, .. } = &value.kind {
                    return Some(object_type.name.to_string());
                }
                return None;
            }
            SemanticStatementKind::Branch { target_block } => {
                current = *target_block;
            }
            _ => return None,
        }
    }
    None
}

fn array_store_type_check(
    operator: &Arc<str>,
    left: &Arc<SemanticExpression>,
    right: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    when_true: i32,
    when_false: i32,
    blocks: &IndexMap<i32, SemanticBlock>,
) -> Option<i32> {
    if !matches!(operator.as_ref(), "==" | "!=") {
        return None;
    }
    let (value, other) = if is_null(right) {
        (left, right)
    } else {
        (right, left)
    };
    if !is_null(other) {
        return None;
    }
    let resolved = resolve(value, assignments);
    let is_isinst = matches!(&resolved.kind, SemanticExpressionKind::RuntimeIntrinsic { arguments, .. }
        if resolved.runtime_operation() == Some(RuntimeOperation::IsInst)
            && arguments.len() == 2);
    if !is_isinst {
        return None;
    }
    let (failing, kept) = if operator.as_ref() == "==" {
        (when_true, when_false)
    } else {
        (when_false, when_true)
    };
    throws_runtime_exception(failing, "ArrayTypeMismatchException", blocks).then_some(kept)
}

pub(crate) fn throws_runtime_exception(
    block_id: i32,
    exception_name: &str,
    blocks: &IndexMap<i32, SemanticBlock>,
) -> bool {
    thrown_exception_name(block_id, blocks).as_deref() == Some(exception_name)
}

fn thrown_exception_name(block_id: i32, blocks: &IndexMap<i32, SemanticBlock>) -> Option<String> {
    let mut constructed: IndexMap<i32, String> = IndexMap::new();
    let mut current = block_id;
    for _ in 0..4 {
        let block = blocks.get(&current)?;
        if block.statements.is_empty() {
            return None;
        }
        for statement in &block.statements[..block.statements.len() - 1] {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && let SemanticExpressionKind::NewObject { object_type, .. } = &value.kind
            {
                constructed.insert(*id, object_type.name.to_string());
            }
        }
        match &block.statements.last().expect("last").kind {
            SemanticStatementKind::Throw { value, .. } => {
                return match &value.kind {
                    SemanticExpressionKind::NewObject { object_type, .. } => {
                        Some(object_type.name.to_string())
                    }
                    SemanticExpressionKind::Local { id, .. } => constructed.get(id).cloned(),
                    _ => None,
                };
            }
            SemanticStatementKind::Branch { target_block } => {
                current = *target_block;
            }
            _ => return None,
        }
    }
    None
}

fn leftover_castclass_throw(
    operator: &Arc<str>,
    left: &Arc<SemanticExpression>,
    right: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    when_true: i32,
    when_false: i32,
    blocks: &IndexMap<i32, SemanticBlock>,
    casts: &[(Arc<SemanticExpression>, Arc<SemanticExpression>)],
) -> Option<i32> {
    if !matches!(operator.as_ref(), "==" | "!=") {
        return None;
    }
    let (tested, other) = if is_null_constant(right) {
        (left, right)
    } else {
        (right, left)
    };
    if !is_null_constant(other) {
        return None;
    }
    let resolved = resolve(tested, assignments);
    let SemanticExpressionKind::Unary {
        operator: cast_op,
        operand: _,
        ..
    } = &resolved.kind
    else {
        return None;
    };
    if !matches!(cast_op.as_ref(), "cast" | "as") {
        return None;
    }
    let check_local = match &tested.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    };
    let has_twin = casts.iter().any(|(target, cast)| {
        let target_is_check = matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if Some(*id) == check_local);
        if target_is_check {
            return false;
        }
        if let SemanticExpressionKind::Unary { operator: twin_op, operand: twin_operand, .. } = &cast.kind {
            // twin with Operator = cast.Operator 后与 cast 结构相等（类型除外，同 C#）。
            let mut twin_expr = (**cast).clone();
            if let SemanticExpressionKind::Unary { operator: o, .. } = &mut twin_expr.kind {
                *o = cast_op.clone();
            }
            let structurally = super::semantic_definitions::SemanticDefinitions::structurally_equal(
                &Arc::new(twin_expr),
                &resolved,
            );
            structurally
                && same_converted_type(&cast.ty, &resolved.ty)
                && matches!(twin_op.as_ref(), "cast" | "as")
                && { let _ = twin_operand; true }
        } else {
            false
        }
    });
    if !has_twin {
        return None;
    }
    let (failing, kept) = if operator.as_ref() == "==" {
        (when_true, when_false)
    } else {
        (when_false, when_true)
    };
    (is_runtime_throw(failing, blocks)
        || throws_runtime_exception(failing, "InvalidCastException", blocks))
    .then_some(kept)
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

fn same_converted_type(left: &TypeConstraint, right: &TypeConstraint) -> bool {
    let left_key = match left {
        TypeConstraint::ManagedReference { ty, .. } => ty,
        _ => return true,
    };
    let right_key = match right {
        TypeConstraint::ManagedReference { ty, .. } => ty,
        _ => return true,
    };
    match (left_key, right_key) {
        (Some(a), Some(b)) => TypeKey::same_definition(a, b),
        _ => true,
    }
}

use khymics_core::model::TypeKey;

fn leftover_sealed_cast_throw(
    operator: &Arc<str>,
    left: &Arc<SemanticExpression>,
    right: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    when_true: i32,
    when_false: i32,
    blocks: &IndexMap<i32, SemanticBlock>,
) -> Option<i32> {
    if !matches!(operator.as_ref(), "==" | "!=")
        || !is_klass_versus_typeof(left, right, assignments)
    {
        return None;
    }
    let (failing, kept) = if operator.as_ref() == "==" {
        (when_false, when_true)
    } else {
        (when_true, when_false)
    };
    (is_runtime_throw(failing, blocks)
        || throws_runtime_exception(failing, "InvalidCastException", blocks)
        || throws_runtime_exception(failing, "NullReferenceException", blocks))
    .then_some(kept)
}

fn is_klass_versus_typeof(
    left: &Arc<SemanticExpression>,
    right: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    let left_peeled = peel_conversions(&resolve(left, assignments));
    let right_peeled = peel_conversions(&resolve(right, assignments));
    (is_object_klass_load(&left_peeled) && is_typeof_usage(&right_peeled))
        || (is_object_klass_load(&right_peeled) && is_typeof_usage(&left_peeled))
}

fn peel_conversions(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
    let mut current = expression.clone();
    while let SemanticExpressionKind::Unary {
        operator, operand, ..
    } = &current.kind
    {
        if matches!(operator.as_ref(), "!" | "not") {
            break;
        }
        current = operand.clone();
    }
    current
}

fn is_object_klass_load(expression: &Arc<SemanticExpression>) -> bool {
    matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
        if matches!(name.as_ref(), "load.unknown" | "load.compound") && arguments.len() == 1)
}

fn is_typeof_usage(expression: &Arc<SemanticExpression>) -> bool {
    matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
        if name.as_ref().starts_with("metadata.type:") || name.as_ref().starts_with("typeof:"))
}

fn leftover_dispatch_throw(
    operator: &Arc<str>,
    left: &Arc<SemanticExpression>,
    right: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    when_true: i32,
    when_false: i32,
    blocks: &IndexMap<i32, SemanticBlock>,
) -> Option<i32> {
    if !matches!(operator.as_ref(), "==" | "!=")
        || !unassigned_compared_to_null(left, right, assignments)
    {
        return None;
    }
    let failing_is_true = operator.as_ref() == "==";
    let (failing, kept) = if failing_is_true {
        (when_true, when_false)
    } else {
        (when_false, when_true)
    };
    is_leftover_dispatch_throw(failing, blocks).then_some(kept)
}

fn unassigned_compared_to_null(
    left: &Arc<SemanticExpression>,
    right: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    let (value, other) = if is_null(right) {
        (left, right)
    } else {
        (right, left)
    };
    is_null(other)
        && matches!(&value.kind, SemanticExpressionKind::Local { id, .. } if !assignments.contains_key(id))
}

fn is_leftover_dispatch_throw(block_id: i32, blocks: &IndexMap<i32, SemanticBlock>) -> bool {
    let mut saw_indirect = false;
    let mut current = block_id;
    for _ in 0..4 {
        let Some(block) = blocks.get(&current) else {
            return false;
        };
        if block.statements.is_empty() {
            return false;
        }
        for statement in &block.statements[..block.statements.len() - 1] {
            for expression in expressions_of_statement(statement) {
                match &expression.kind {
                    SemanticExpressionKind::NewObject { .. } => return false,
                    SemanticExpressionKind::Call { .. } if is_unresolved_call(&expression) => {}
                    SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                        if name.as_ref().starts_with("metadata.") {
                            return false;
                        }
                        if name.as_ref() == "call.indirect" {
                            saw_indirect = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        match &block.statements.last().expect("last").kind {
            SemanticStatementKind::Throw { .. } => return saw_indirect,
            SemanticStatementKind::Expression { value } if is_throw_helper(value) => {
                return saw_indirect;
            }
            SemanticStatementKind::Assign { value, .. } if is_throw_helper(value) => {
                return saw_indirect;
            }
            SemanticStatementKind::Branch { target_block } => {
                current = *target_block;
            }
            _ => return false,
        }
    }
    false
}

fn failing_branch(
    operator: &Arc<str>,
    left: &Arc<SemanticExpression>,
    right: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    length_locals: &IndexSet<i32>,
    dereferenced: &Dereferences,
) -> Option<(bool, String)> {
    if matches!(operator.as_ref(), "==" | "!=")
        && null_checked(left, right, assignments, dereferenced)
    {
        return Some((
            operator.as_ref() == "==",
            "NullReferenceException".to_string(),
        ));
    }
    if matches!(operator.as_ref(), "==" | "!=")
        && masked_length_is_zero(left, right, assignments, length_locals)
    {
        return Some((
            operator.as_ref() == "==",
            "IndexOutOfRangeException".to_string(),
        ));
    }
    if matches!(operator.as_ref(), ">=" | "<")
        && is_array_length(&resolve(right, assignments), assignments, length_locals)
        && is_index(left, assignments, dereferenced)
    {
        return Some((
            operator.as_ref() == ">=",
            "IndexOutOfRangeException".to_string(),
        ));
    }
    if matches!(operator.as_ref(), "<=" | ">")
        && is_array_length(&resolve(left, assignments), assignments, length_locals)
        && is_index(right, assignments, dereferenced)
    {
        return Some((
            operator.as_ref() == "<=",
            "IndexOutOfRangeException".to_string(),
        ));
    }
    if matches!(operator.as_ref(), "==" | "!=")
        && ((is_array_length(&resolve(right, assignments), assignments, length_locals)
            && is_index(left, assignments, dereferenced))
            || (is_array_length(&resolve(left, assignments), assignments, length_locals)
                && is_index(right, assignments, dereferenced)))
    {
        return Some((
            operator.as_ref() == "==",
            "IndexOutOfRangeException".to_string(),
        ));
    }
    None
}

fn is_index(
    expression: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    dereferenced: &Dereferences,
) -> bool {
    let mut current = expression.clone();
    while let SemanticExpressionKind::Unary {
        operator, operand, ..
    } = &current.kind
    {
        if !matches!(
            operator.as_ref(),
            "truncate" | "sign_extend" | "zero_extend"
        ) {
            break;
        }
        current = operand.clone();
    }
    is_dereferenced_index(&current, assignments, dereferenced, &mut IndexSet::new(), 0)
        || is_index_like(&current)
}

fn null_checked(
    left: &Arc<SemanticExpression>,
    right: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    dereferenced: &Dereferences,
) -> bool {
    let (value, other) = if is_null(right) {
        (left, right)
    } else {
        (right, left)
    };
    is_null(other)
        && !is_null(value)
        && (dereferenced.contains(value)
            || matches!(
                resolve(value, assignments).kind,
                SemanticExpressionKind::Field { .. } | SemanticExpressionKind::ArrayElement { .. }
            )
            || matches!(
                &resolve(value, assignments).kind,
                SemanticExpressionKind::Call {
                    receiver: Some(_),
                    ..
                }
            ))
}

fn is_null(expression: &SemanticExpression) -> bool {
    matches!(
        &expression.kind,
        SemanticExpressionKind::Constant {
            value: ConstValue::Null,
            ..
        }
    ) || (matches!(&expression.kind, SemanticExpressionKind::Constant { .. })
        && SemanticConstants::try_int64(expression) == Some(0))
}

fn is_dereferenced_index(
    expression: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    indices: &Dereferences,
    visited: &mut IndexSet<i32>,
    depth: usize,
) -> bool {
    if depth >= 32 {
        return false;
    }
    if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
        if indices.locals.contains(id) {
            return true;
        }
        if !visited.insert(*id) {
            return false;
        }
        let Some(definition) = assignments.get(id) else {
            return false;
        };
        return is_dereferenced_index(definition, assignments, indices, visited, depth + 1);
    }
    if let SemanticExpressionKind::Binary { left, right, .. } = &expression.kind {
        return is_dereferenced_index(left, assignments, indices, visited, depth + 1)
            || is_dereferenced_index(right, assignments, indices, visited, depth + 1);
    }
    false
}

fn is_index_like(expression: &Arc<SemanticExpression>) -> bool {
    matches!(
        expression.kind,
        SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Constant { .. }
    )
}

fn try_constant_length_compare(
    operator: &Arc<str>,
    left: &Arc<SemanticExpression>,
    right: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Option<bool> {
    if !matches!(operator.as_ref(), "<" | "<=" | ">" | ">=" | "==" | "!=") {
        return None;
    }
    let (length, bound, comparison): (i64, i64, std::sync::Arc<str>) =
        if let (Some(length), Some(bound)) = (
            try_allocated_length(left, assignments),
            try_non_negative(right, assignments),
        ) {
            (length, bound, operator.clone())
        } else if let (Some(length), Some(bound)) = (
            try_allocated_length(right, assignments),
            try_non_negative(left, assignments),
        ) {
            let mirrored = match operator.as_ref() {
                "<" => ">",
                "<=" => ">=",
                ">" => "<",
                ">=" => "<=",
                other => other,
            };
            (length, bound, Arc::from(mirrored))
        } else {
            return None;
        };
    Some(match comparison.as_ref() {
        "<" => length < bound,
        "<=" => length <= bound,
        ">" => length > bound,
        ">=" => length >= bound,
        "==" => length == bound,
        "!=" => length != bound,
        _ => false,
    })
}

fn try_allocated_length(
    expression: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Option<i64> {
    let peeled = peel_width(expression, assignments);
    let SemanticExpressionKind::Field {
        key,
        receiver: Some(receiver),
        ..
    } = &peeled.kind
    else {
        return None;
    };
    if key.name.as_ref() != "Length" {
        return None;
    }
    let SemanticExpressionKind::Local { id, .. } = &receiver.kind else {
        return None;
    };
    let definition = assignments.get(id)?;
    let SemanticExpressionKind::NewArray {
        length,
        extra_lengths,
        ..
    } = &definition.kind
    else {
        return None;
    };
    if !extra_lengths.is_empty() {
        return None;
    }
    let resolved = resolve(length, assignments);
    let value = SemanticConstants::try_int64(&resolved)?;
    (value >= 0).then_some(value)
}

fn try_non_negative(
    expression: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Option<i64> {
    let value = SemanticConstants::try_int64(&peel_width(expression, assignments))?;
    (value >= 0).then_some(value)
}

fn peel_width(
    expression: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Arc<SemanticExpression> {
    let mut current = resolve(expression, assignments);
    while let SemanticExpressionKind::Unary {
        operator, operand, ..
    } = &current.kind
    {
        if !matches!(
            operator.as_ref(),
            "uint_convert" | "int_convert" | "truncate" | "zero_extend" | "sign_extend" | "cast"
        ) {
            break;
        }
        current = resolve(operand, assignments);
    }
    peel_zero_extend(&current, assignments)
}

fn is_array_length(
    expression: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    length_locals: &IndexSet<i32>,
) -> bool {
    if let SemanticExpressionKind::Local { id, .. } = &expression.kind
        && length_locals.contains(id)
    {
        return true;
    }
    let value = peel_zero_extend(&resolve(expression, assignments), assignments);
    (matches!(&value.kind, SemanticExpressionKind::Local { id, .. } if length_locals.contains(id)))
        || is_array_length_form(&value, assignments)
}

fn peel_zero_extend(
    expression: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Arc<SemanticExpression> {
    let mut current = resolve(expression, assignments);
    while let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &current.kind
    {
        if !matches!(operator.as_ref(), "&" | "and") {
            break;
        }
        if is_zero_extend_mask(right) {
            current = resolve(left, assignments);
            continue;
        }
        if is_zero_extend_mask(left) {
            current = resolve(right, assignments);
            continue;
        }
        break;
    }
    current
}

fn is_zero_extend_mask(expression: &SemanticExpression) -> bool {
    SemanticConstants::try_int64(expression)
        .is_some_and(|mask| matches!(mask as u64, 0xFF | 0xFFFF | 0xFFFF_FFFF))
}

fn is_array_length_form(
    expression: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    if let SemanticExpressionKind::Field {
        key,
        receiver: Some(receiver),
        ..
    } = &expression.kind
        && key.name.as_ref() == "Length"
        && is_array_value(receiver, assignments)
    {
        return true;
    }
    if let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
        && name.as_ref() == "load.unknown"
        && arguments.len() == 2
        && is_array_length_offset(&arguments[1])
        && is_array_value(&Arc::new(arguments[0].clone()), assignments)
    {
        return true;
    }
    if is_dimension_length_form(expression, assignments) || is_extent_call(expression, assignments)
    {
        return true;
    }
    // store_writeback(arr, k) 之后 load(wb, 24-k) 仍是 max_length。
    if let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
        && name.as_ref() == "load.unknown"
        && arguments.len() == 2
        && let Some(delta) = SemanticConstants::try_int64(&arguments[1])
        && let SemanticExpressionKind::RuntimeIntrinsic {
            name: wb_name,
            arguments: wb_args,
            ..
        } = &resolve(&Arc::new(arguments[0].clone()), assignments).kind
        && wb_name.as_ref() == "arm64.store_writeback"
        && wb_args.len() == 2
        && let Some(baked) = SemanticConstants::try_int64(&wb_args[1])
        && baked >= ManagedArrayType::VECTOR_OFFSET as i64
        && baked + delta == ManagedArrayType::LENGTH_OFFSET as i64
    {
        return is_array_value(&Arc::new(wb_args[0].clone()), assignments);
    }
    false
}

fn is_dimension_length_form(
    expression: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
    else {
        return false;
    };
    if name.as_ref() != "load.unknown" || arguments.is_empty() || arguments.len() > 2 {
        return false;
    }
    if arguments.len() == 2 {
        let Some(displacement) = SemanticConstants::try_int64(&arguments[1]) else {
            return false;
        };
        if displacement < 0 || displacement % ManagedArrayType::BOUNDS_STRIDE as i64 != 0 {
            return false;
        }
    }
    is_bounds_pointer(&Arc::new(arguments[0].clone()), assignments)
}

fn is_bounds_pointer(
    expression: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    let current = resolve(expression, assignments);
    matches!(&current.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
        if name.as_ref() == "load.unknown" && arguments.len() == 2)
        && SemanticConstants::try_int64(&match &current.kind {
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => arguments[1].clone(),
            _ => unreachable!(),
        }) == Some(ManagedArrayType::BOUNDS_OFFSET as i64)
        && is_multi_dimensional_array(
            &Arc::new(match &current.kind {
                SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => arguments[0].clone(),
                _ => unreachable!(),
            }),
            assignments,
        )
}

fn is_extent_call(
    expression: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    let current = resolve(expression, assignments);
    matches!(&current.kind, SemanticExpressionKind::Call { display_name, receiver: Some(receiver), .. }
        if matches!(display_name.as_ref(), "GetLength" | "GetUpperBound" | "GetLowerBound")
            && is_array_value(receiver, assignments))
}

fn is_multi_dimensional_array(
    expression: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    ManagedArrayType::rank_of(&expression.ty) >= 2
        || ManagedArrayType::rank_of(&resolve(expression, assignments).ty) >= 2
}

fn is_array_value(
    expression: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    if ManagedArrayType::is_array(&expression.ty) {
        return true;
    }
    let current = resolve(expression, assignments);
    if ManagedArrayType::is_array(&current.ty)
        || matches!(current.kind, SemanticExpressionKind::NewArray { .. })
    {
        return true;
    }
    matches!(&current.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
        if matches!(name.as_ref(), "call.unknown" | "call.indirect")
            && arguments.len() >= 2
            && is_type_info_operand_local(&Arc::new(arguments[0].clone()), assignments))
}

fn is_type_info_operand_local(
    expression: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    let current = resolve(expression, assignments);
    matches!(&current.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
        if name.as_ref().starts_with("metadata.type:") || name.as_ref().starts_with("metadata.candidate:"))
}

fn length_locals(
    method: &SemanticMethod,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
) -> IndexSet<i32> {
    let mut definitions: IndexMap<i32, Vec<Arc<SemanticExpression>>> = IndexMap::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                definitions.entry(*id).or_default().push(value.clone());
            }
        }
    }
    let mut length: IndexSet<i32> = IndexSet::new();
    let mut changed = true;
    while changed {
        changed = false;
        for (id, values) in &definitions {
            if values.is_empty() {
                continue;
            }
            if values
                .iter()
                .all(|value| is_length_value(value, assignments, &length))
            {
                if length.insert(*id) {
                    changed = true;
                }
            }
        }
    }
    length
}

fn is_length_value(
    expression: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    length_locals: &IndexSet<i32>,
) -> bool {
    if matches!(&expression.kind, SemanticExpressionKind::Local { id, .. } if length_locals.contains(id))
    {
        return true;
    }
    let value = peel_zero_extend(&resolve(expression, assignments), assignments);
    matches!(&value.kind, SemanticExpressionKind::Local { id, .. } if length_locals.contains(id))
        || is_array_length_form(&value, assignments)
}

fn is_array_length_offset(offset: &SemanticExpression) -> bool {
    SemanticConstants::try_int64(offset) == Some(ManagedArrayType::LENGTH_OFFSET as i64)
}

fn masked_length_is_zero(
    left: &Arc<SemanticExpression>,
    right: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    length_locals: &IndexSet<i32>,
) -> bool {
    let (value, other) = if is_null(right) {
        (left, right)
    } else {
        (right, left)
    };
    if !is_null(other) {
        return false;
    }
    let mut masked = resolve(value, assignments);
    while let SemanticExpressionKind::Unary { operand, .. } = &masked.kind {
        masked = resolve(operand, assignments);
    }
    if let SemanticExpressionKind::Binary {
        operator,
        left: l,
        right: r,
        ..
    } = &masked.kind
        && matches!(operator.as_ref(), "&" | "and")
    {
        return (is_array_length(&resolve(l, assignments), assignments, length_locals)
            && is_low_bit_clear_mask(r))
            || (is_array_length(&resolve(r, assignments), assignments, length_locals)
                && is_low_bit_clear_mask(l));
    }
    false
}

fn is_low_bit_clear_mask(expression: &SemanticExpression) -> bool {
    let Some(mask) = SemanticConstants::try_int64(expression) else {
        return false;
    };
    let bits = mask as u32;
    if bits == 0 || bits == u32::MAX {
        return false;
    }
    let cleared = !bits;
    cleared != 0 && (cleared & cleared.wrapping_add(1)) == 0
}

fn is_fallthrough_helper(
    fail_id: i32,
    success_id: i32,
    blocks: &IndexMap<i32, SemanticBlock>,
) -> bool {
    if fail_id == success_id {
        return false;
    }
    let Some(block) = blocks.get(&fail_id) else {
        return false;
    };
    if block.statements.is_empty() {
        return false;
    }
    let last = block.statements.last().expect("last");
    if !matches!(&last.kind, SemanticStatementKind::Branch { target_block } if *target_block == success_id)
    {
        return false;
    }
    let mut calls = 0i32;
    for statement in &block.statements[..block.statements.len() - 1] {
        for expression in expressions_of_statement(statement) {
            match &expression.kind {
                SemanticExpressionKind::NewObject { .. } => return false,
                SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if name.as_ref().starts_with("metadata.") =>
                {
                    return false;
                }
                SemanticExpressionKind::Call { .. } if !is_unresolved_call(&expression) => {
                    return false;
                }
                _ => {}
            }
        }
        if !is_throw_helper_statement(statement) {
            return false;
        }
        calls += 1;
    }
    (1..=2).contains(&calls)
}

pub(crate) fn is_runtime_throw(block_id: i32, blocks: &IndexMap<i32, SemanticBlock>) -> bool {
    let mut calls = 0i32;
    let mut current = block_id;
    for _ in 0..4 {
        let Some(block) = blocks.get(&current) else {
            return false;
        };
        if block.statements.is_empty() {
            return false;
        }
        for statement in &block.statements[..block.statements.len() - 1] {
            for expression in expressions_of_statement(statement) {
                match &expression.kind {
                    SemanticExpressionKind::NewObject { .. }
                        if !matches!(
                            statement.kind,
                            SemanticStatementKind::Throw {
                                runtime_raised: true,
                                ..
                            }
                        ) =>
                    {
                        return false;
                    }
                    SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                        if name.as_ref().starts_with("metadata.") =>
                    {
                        return false;
                    }
                    _ => {}
                }
            }
            if is_throw_helper_statement(statement) {
                calls += 1;
            }
        }
        match &block.statements.last().expect("last").kind {
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                ..
            } if SyntheticNoreturn::is_terminator(&block.statements.last().expect("last")) => {
                let _ = (value, runtime_raised);
                return calls <= 1 && !ends_with_managed_call(block);
            }
            SemanticStatementKind::Throw {
                value,
                runtime_raised: true,
                ..
            } if matches!(value.kind, SemanticExpressionKind::NewObject { .. }) => {
                return calls <= 1;
            }
            SemanticStatementKind::Throw { .. } => return calls == 1,
            SemanticStatementKind::Expression { value } if is_throw_helper(value) => {
                return calls == 0;
            }
            SemanticStatementKind::Assign { value, .. } if is_throw_helper(value) => {
                return calls == 0;
            }
            SemanticStatementKind::Branch { target_block } => {
                current = *target_block;
            }
            _ => return false,
        }
    }
    false
}

fn ends_with_managed_call(block: &SemanticBlock) -> bool {
    if block.statements.len() < 2 {
        return false;
    }
    let value = match &block.statements[block.statements.len() - 2].kind {
        SemanticStatementKind::Expression { value } => Some(value.clone()),
        SemanticStatementKind::Assign { value, .. } => Some(value.clone()),
        _ => None,
    };
    value.is_some_and(|v| {
        matches!(&v.kind, SemanticExpressionKind::Call { .. }) && !is_unresolved_call(&v)
    })
}

fn is_throw_helper_statement(statement: &SemanticStatement) -> bool {
    match &statement.kind {
        SemanticStatementKind::Expression { value } => is_throw_helper(value),
        SemanticStatementKind::Assign { value, .. } => is_throw_helper(value),
        _ => false,
    }
}

fn unwrap(condition: Arc<SemanticExpression>) -> (Arc<SemanticExpression>, bool) {
    let mut negated = false;
    let mut current = condition;
    while let SemanticExpressionKind::Unary {
        operator, operand, ..
    } = &current.kind
    {
        if !matches!(operator.as_ref(), "!" | "not") {
            break;
        }
        negated = !negated;
        current = operand.clone();
    }
    (current, negated)
}

fn resolve(
    expression: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Arc<SemanticExpression> {
    let mut current = expression.clone();
    let mut seen: HashSet<i32> = HashSet::new();
    while let SemanticExpressionKind::Local { id, .. } = &current.kind {
        if !seen.insert(*id) {
            break;
        }
        let Some(value) = assignments.get(id) else {
            break;
        };
        current = value.clone();
    }
    current
}

fn single_assignments(method: &SemanticMethod) -> IndexMap<i32, Arc<SemanticExpression>> {
    lexical_single_assignments(method)
}

fn lexical_single_assignments(method: &SemanticMethod) -> IndexMap<i32, Arc<SemanticExpression>> {
    let mut counts: IndexMap<i32, i32> = IndexMap::new();
    let mut values: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                *counts.entry(*id).or_insert(0) += 1;
                values.insert(*id, value.clone());
            }
        }
    }
    values.retain(|id, _| counts.get(id).copied().unwrap_or(0) == 1);
    values
}

impl Dereferences {
    pub(crate) fn collect(method: &SemanticMethod) -> Dereferences {
        let mut deref = Dereferences::default();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::StoreIntrinsic {
                    name, arguments, ..
                } = &statement.kind
                    && is_memory_access(name)
                {
                    for argument in arguments.iter() {
                        mark_expr(
                            &Arc::new(argument.clone()),
                            &mut deref.locals,
                            &mut deref.parameters,
                        );
                    }
                }
                for expression in expressions_of_statement(statement) {
                    match &expression.kind {
                        SemanticExpressionKind::Field {
                            receiver: Some(receiver),
                            ..
                        } => {
                            mark_expr(receiver, &mut deref.locals, &mut deref.parameters);
                        }
                        SemanticExpressionKind::Call {
                            receiver: Some(receiver),
                            ..
                        } => {
                            mark_expr(receiver, &mut deref.locals, &mut deref.parameters);
                        }
                        SemanticExpressionKind::ArrayElement {
                            array,
                            index,
                            second,
                            ..
                        } => {
                            mark_expr(array, &mut deref.locals, &mut deref.parameters);
                            mark_expr(index, &mut deref.locals, &mut deref.parameters);
                            if let Some(second) = second {
                                mark_expr(second, &mut deref.locals, &mut deref.parameters);
                            }
                        }
                        SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        } if is_memory_access(name) => {
                            for argument in arguments.iter() {
                                mark_expr(
                                    &Arc::new(argument.clone()),
                                    &mut deref.locals,
                                    &mut deref.parameters,
                                );
                            }
                        }
                        SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        } if is_call_name(name) && !arguments.is_empty() => {
                            mark_expr(
                                &Arc::new(arguments[0].clone()),
                                &mut deref.locals,
                                &mut deref.parameters,
                            );
                        }
                        _ => {}
                    }
                }
            }
        }
        // 抄过去的值被解引用，源也算；`y = (T)x` 同样。
        let copies: Vec<(i32, Arc<SemanticExpression>)> = method
            .blocks
            .iter()
            .flat_map(|b| b.statements.iter())
            .filter_map(|s| match &s.kind {
                SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. })
                        && (matches!(value.kind, SemanticExpressionKind::Local { .. })
                            || matches!(&value.kind, SemanticExpressionKind::Unary { operator, operand, .. }
                                if matches!(operator.as_ref(), "cast" | "as")
                                    && matches!(operand.kind, SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }))) =>
                {
                    let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                        unreachable!()
                    };
                    let source = if let SemanticExpressionKind::Unary { operand, .. } = &value.kind {
                        operand.clone()
                    } else {
                        value.clone()
                    };
                    Some((*id, source))
                }
                _ => None,
            })
            .collect();
        for _round in 0..8 {
            let mut changed = false;
            for (target_id, source) in &copies {
                if deref.locals.contains(target_id) {
                    match &source.kind {
                        SemanticExpressionKind::Local { id, .. } => {
                            if deref.locals.insert(*id) {
                                changed = true;
                            }
                        }
                        SemanticExpressionKind::Parameter { index, .. } => {
                            if deref.parameters.insert(*index) {
                                changed = true;
                            }
                        }
                        _ => {}
                    }
                }
            }
            if !changed {
                break;
            }
        }
        deref
    }
}

fn mark_expr(
    expression: &Arc<SemanticExpression>,
    locals: &mut IndexSet<i32>,
    parameters: &mut IndexSet<i32>,
) {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => {
            locals.insert(*id);
        }
        SemanticExpressionKind::Parameter { index, .. } => {
            parameters.insert(*index);
        }
        _ => {}
    }
}

fn is_throw_helper(expression: &SemanticExpression) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Call { .. } => is_unresolved_call(expression),
        SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.as_ref().starts_with("call."),
        _ => false,
    }
}

fn is_unresolved_call(expression: &SemanticExpression) -> bool {
    let SemanticExpressionKind::Call {
        method,
        display_name,
        ..
    } = &expression.kind
    else {
        return false;
    };
    method.is_none()
        || display_name.to_ascii_lowercase().contains("unknown")
        || display_name.as_ref().starts_with("call.")
}

fn is_call_name(name: &str) -> bool {
    name.starts_with("call.")
}

fn is_memory_access(name: &str) -> bool {
    name.starts_with("load.")
        || name.starts_with("store.")
        || name.starts_with("arm64.ld")
        || name.starts_with("arm64.st")
}

fn expressions_of_statement(statement: &SemanticStatement) -> Vec<Arc<SemanticExpression>> {
    SemanticExpressionWalk::all_statement(statement)
}

fn local_definitions(method: &SemanticMethod) -> IndexMap<i32, Vec<Arc<SemanticExpression>>> {
    let mut definitions: IndexMap<i32, Vec<Arc<SemanticExpression>>> = IndexMap::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                definitions.entry(*id).or_default().push(value.clone());
            }
        }
    }
    definitions
}
