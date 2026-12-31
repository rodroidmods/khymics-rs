//! Port of `Khymics.Decompiler/Structuring/StructuredHoistedBoundPass.cs` (242 lines):
//! 循环前提出来的上界局部折回 for 条件：`n = arr.Length; for (i = 0; i < n; i++)` →
//! `for (i = 0; i < arr.Length; i++)`，以及入口守卫拆解。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    InlinedAccessorKind, ManagedArrayType, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk as CoreWalk, SemanticStatement, SemanticStatementKind, Signedness,
    TypeConstraint,
};

use crate::semantics::semantic_constants::SemanticConstants;

use super::flow_equivalence::StructuralEquality;
use super::structured_ast::StructuredStatement;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_jump_scopes::{JumpScope, StructuredRewrite};
use super::structured_local_writes::StructuredLocalWrites;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredHoistedBoundPass : IStructuredResugaringPass`。
pub struct StructuredHoistedBoundPass;

impl Default for StructuredHoistedBoundPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredHoistedBoundPass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredHoistedBoundPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let counts = StructuredExpressionWalk::count_locals(&body);
        let counts_map: HashMap<i32, i32> = counts.into_iter().collect();
        Box::new(rewrite_block(&body, &counts_map))
    }
}

/// C# `RewriteBlock`。
fn rewrite_block(block: &StructuredStatement, counts: &HashMap<i32, i32>) -> StructuredStatement {
    let StructuredStatement::Block { statements, .. } = block else {
        return block.clone();
    };
    let mut stmts: Vec<StructuredStatement> = statements
        .iter()
        .map(|statement| {
            StructuredRewrite::map_children(statement, JumpScope::root(None), &|child, _scope| {
                rewrite_block(child, counts)
            })
        })
        .collect();
    let mut index = 1usize;
    while index < stmts.len() {
        let loop_parts = if let StructuredStatement::For {
            condition,
            initializer,
            ..
        } = &stmts[index]
        {
            if let SemanticExpressionKind::Binary { right, .. } = &condition.kind
                && let SemanticExpressionKind::Local { id, .. } = &right.kind
            {
                Some((*id, condition.clone(), initializer.clone()))
            } else {
                None
            }
        } else {
            None
        };
        if let Some((bound_id, _cond, initializer)) = loop_parts {
            let mut definition = index as i32 - 1;
            while definition >= 0 && is_register_assignment(&stmts[definition as usize], bound_id) {
                definition -= 1;
            }
            let def_index = definition;
            let proceed = def_index >= 0
                && {
                    let def_stmt = &stmts[def_index as usize];
                    if let StructuredStatement::Semantic { statement: sem, .. } = def_stmt
                        && let SemanticStatementKind::Assign { target, value } = &sem.kind
                        && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    {
                        let bound_local_id = *id;
                        counts.get(&bound_local_id).copied().unwrap_or(0) == 2
                        && !stmts[(def_index as usize + 1)..index].iter().any(|between| {
                            CoreWalk::all(Some(value))
                                .iter()
                                .any(|node| matches!(&node.kind, SemanticExpressionKind::Local { id: read, .. } if StructuredLocalWrites::writes(between, *read)))
                        })
                        && check_loop(&stmts[index], &initializer, bound_local_id, value)
                    } else {
                        false
                    }
                };
            if proceed {
                let def_stmt = stmts[def_index as usize].clone();
                let (value, _bound_id2) =
                    if let StructuredStatement::Semantic { statement: sem, .. } = &def_stmt
                        && let SemanticStatementKind::Assign { target, value } = &sem.kind
                        && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    {
                        (value.clone(), *id)
                    } else {
                        (
                            Arc::new(SemanticExpression::new(
                                SemanticExpressionKind::Constant {
                                    value: khymics_core::ir::ConstValue::I32(0),
                                    written_to_register: false,
                                },
                                TypeConstraint::Unknown {
                                    evidence: def_stmt.evidence().clone(),
                                },
                                def_stmt.evidence().clone(),
                            )),
                            0,
                        )
                    };
                if let StructuredStatement::For {
                    initializer: init2,
                    condition,
                    iterator,
                    body: loop_body,
                    evidence: loop_evidence,
                    extra_initializers,
                    extra_iterators,
                } = stmts[index].clone()
                {
                    let new_condition =
                        if let SemanticExpressionKind::Binary { operator, left, .. } =
                            &condition.kind
                        {
                            Arc::new(SemanticExpression::new(
                                SemanticExpressionKind::Binary {
                                    operator: operator.clone(),
                                    left: left.clone(),
                                    right: value.clone(),
                                },
                                condition.ty.clone(),
                                condition.evidence.clone(),
                            ))
                        } else {
                            condition.clone()
                        };
                    stmts[index] = StructuredStatement::For {
                        initializer: init2,
                        condition: new_condition,
                        iterator,
                        body: loop_body,
                        evidence: loop_evidence,
                        extra_initializers,
                        extra_iterators,
                    };
                }
                stmts.remove(def_index as usize);
                // index-- 后循环自增等价于留在原位
                index = index.saturating_sub(1);
                let _ = bound_id;
            }
        }
        index += 1;
    }
    let mut idx = 0usize;
    while idx < stmts.len() {
        let guard_replacement = if let StructuredStatement::If {
            condition,
            then,
            otherwise,
            ..
        } = &stmts[idx]
            && otherwise_is_empty(otherwise)
        {
            sole_for(then).and_then(|guarded| {
                if guard_is_first_test(condition, guarded) {
                    Some(guarded.clone())
                } else {
                    None
                }
            })
        } else {
            None
        };
        if let Some(guarded) = guard_replacement {
            stmts[idx] = guarded;
        }
        idx += 1;
    }
    // C# ReferenceEquals 全同则原样返回；值语义下以结构相等近似。
    let unchanged =
        stmts.len() == statements.len() && stmts.iter().zip(statements.iter()).all(|(a, b)| a == b);
    if unchanged {
        block.clone()
    } else {
        StructuredStatementFactory::block(stmts)
    }
}

fn otherwise_is_empty(otherwise: &Option<Box<StructuredStatement>>) -> bool {
    match otherwise {
        None => true,
        Some(inner) => matches!(
            &**inner,
            StructuredStatement::Block { statements, .. } if statements.is_empty()
        ),
    }
}

fn sole_for(block: &StructuredStatement) -> Option<&StructuredStatement> {
    let StructuredStatement::Block { statements, .. } = block else {
        return None;
    };
    if statements.len() == 1 && matches!(statements[0], StructuredStatement::For { .. }) {
        Some(&statements[0])
    } else {
        None
    }
}

fn check_loop(
    stmt: &StructuredStatement,
    initializer: &SemanticStatement,
    bound_id: i32,
    value: &Arc<SemanticExpression>,
) -> bool {
    let StructuredStatement::For { condition, .. } = stmt else {
        return false;
    };
    let SemanticStatementKind::Assign {
        target: iter_target,
        ..
    } = &initializer.kind
    else {
        return false;
    };
    let SemanticExpressionKind::Local {
        id: iterator_id, ..
    } = &iter_target.kind
    else {
        return false;
    };
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &condition.kind
    else {
        return false;
    };
    if !matches!(operator.as_ref(), "<" | "<=") {
        return false;
    }
    let SemanticExpressionKind::Local { id: counter, .. } = &left.kind else {
        return false;
    };
    let SemanticExpressionKind::Local { id: tested, .. } = &right.kind else {
        return false;
    };
    *counter == *iterator_id
        && *tested == bound_id
        && is_bound_read(value)
        && invariant(value, stmt)
}

/// C# `IsRegisterAssignment`。
fn is_register_assignment(statement: &StructuredStatement, bound_id: i32) -> bool {
    let StructuredStatement::Semantic { statement: sem, .. } = statement else {
        return false;
    };
    let SemanticStatementKind::Assign { target, value } = &sem.kind else {
        return false;
    };
    let SemanticExpressionKind::Local { id, .. } = &target.kind else {
        return false;
    };
    if *id == bound_id {
        return false;
    }
    let all_ok = CoreWalk::all(Some(value)).iter().all(|node| {
        matches!(node.kind, SemanticExpressionKind::Constant { .. } | SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. })
            || matches!(&node.kind, SemanticExpressionKind::Binary { operator, .. } if !matches!(operator.as_ref(), "/" | "%" | "/u" | "%u"))
            || matches!(&node.kind, SemanticExpressionKind::Unary { operator, .. } if !matches!(operator.as_ref(), "++" | "--" | "post++" | "post--" | "pre_inc" | "post_inc" | "pre_dec" | "post_dec" | "cast" | "unbox" | "box"))
    });
    all_ok
        && !CoreWalk::all(Some(value))
            .iter()
            .any(|node| matches!(&node.kind, SemanticExpressionKind::Local { id: seen, .. } if *seen == bound_id))
}

/// C# `GuardIsFirstTest`。
fn guard_is_first_test(guard: &Arc<SemanticExpression>, loop_stmt: &StructuredStatement) -> bool {
    let StructuredStatement::For {
        extra_initializers,
        initializer,
        condition,
        ..
    } = loop_stmt
    else {
        return false;
    };
    if !extra_initializers.is_empty() {
        return false;
    }
    let SemanticStatementKind::Assign {
        target: iter_target,
        value: start,
    } = &initializer.kind
    else {
        return false;
    };
    let SemanticExpressionKind::Local {
        id: iterator_id, ..
    } = &iter_target.kind
    else {
        return false;
    };
    let SemanticExpressionKind::Constant { .. } = &start.kind else {
        return false;
    };
    let Some(first) = SemanticConstants::try_int64(start) else {
        return false;
    };
    if first == i64::MAX {
        return false;
    }
    let SemanticExpressionKind::Binary {
        operator: cop,
        left: counter,
        right: bound,
    } = &condition.kind
    else {
        return false;
    };
    if cop.as_ref() != "<" {
        return false;
    }
    let SemanticExpressionKind::Local { id: counter_id, .. } = &counter.kind else {
        return false;
    };
    if *counter_id != *iterator_id || !is_side_effect_free(bound) {
        return false;
    }
    if CoreWalk::all(Some(bound))
        .iter()
        .any(|node| matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == *iterator_id))
    {
        return false;
    }
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &guard.kind
    else {
        return false;
    };
    if !matches!(operator.as_ref(), "<" | "<=" | ">" | ">=") || !is_signed_comparison(guard) {
        return false;
    }
    let value_of = |expr: &SemanticExpression| SemanticConstants::try_int64(expr);
    match operator.as_ref() {
        ">=" => {
            matches!(&right.kind, SemanticExpressionKind::Constant { .. })
                && StructuralEquality::equal_expression(left, bound)
                && value_of(right).is_some_and(|k| k == first + 1)
        }
        ">" => {
            matches!(&right.kind, SemanticExpressionKind::Constant { .. })
                && StructuralEquality::equal_expression(left, bound)
                && value_of(right).is_some_and(|k| k == first)
        }
        "<" => {
            matches!(&left.kind, SemanticExpressionKind::Constant { .. })
                && StructuralEquality::equal_expression(right, bound)
                && value_of(left).is_some_and(|k| k == first)
        }
        "<=" => {
            matches!(&left.kind, SemanticExpressionKind::Constant { .. })
                && StructuralEquality::equal_expression(right, bound)
                && value_of(left).is_some_and(|k| k == first + 1)
        }
        _ => false,
    }
}

fn is_signed_comparison(compare: &SemanticExpression) -> bool {
    let SemanticExpressionKind::Binary { left, right, .. } = &compare.kind else {
        return false;
    };
    let is_unsignedish = |ty: &TypeConstraint| {
        matches!(
            ty,
            TypeConstraint::Integer {
                signedness: Signedness::Unsigned,
                ..
            } | TypeConstraint::Float { .. }
                | TypeConstraint::ManagedValue { .. }
                | TypeConstraint::ManagedReference { .. }
        )
    };
    !is_unsignedish(&left.ty) && !is_unsignedish(&right.ty)
}

fn is_side_effect_free(expression: &SemanticExpression) -> bool {
    CoreWalk::all(Some(&Arc::new(expression.clone())))
        .iter()
        .all(|node| {
            matches!(
                node.kind,
                SemanticExpressionKind::Local { .. }
                    | SemanticExpressionKind::Parameter { .. }
                    | SemanticExpressionKind::Constant { .. }
                    | SemanticExpressionKind::Field { .. }
            ) || matches!(&node.kind, SemanticExpressionKind::Binary { operator, .. } if !matches!(operator.as_ref(), "/" | "%" | "/u" | "%u"))
                || matches!(&node.kind, SemanticExpressionKind::Unary { operator, .. } if !matches!(operator.as_ref(), "++" | "--" | "post++" | "post--" | "pre_inc" | "post_inc" | "pre_dec" | "post_dec" | "unbox" | "box"))
                || matches!(&node.kind, SemanticExpressionKind::Call { inlined_accessor: InlinedAccessorKind::Getter, .. })
        })
}

fn is_bound_read(value: &SemanticExpression) -> bool {
    match &value.kind {
        SemanticExpressionKind::Field {
            key,
            is_static: false,
            receiver: Some(receiver),
            ..
        } if matches!(key.name.as_ref(), "Length" | "Count") => is_path(receiver),
        SemanticExpressionKind::Call {
            display_name,
            arguments,
            receiver: Some(receiver),
            ..
        } if arguments.is_empty()
            && matches!(
                display_name.as_ref(),
                "get_Length" | "get_Count" | "Length" | "Count"
            ) =>
        {
            is_path(receiver)
        }
        _ => false,
    }
}

fn is_path(expression: &SemanticExpression) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. } => true,
        SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } => is_path(receiver),
        SemanticExpressionKind::Field {
            is_static: true, ..
        } => true,
        _ => false,
    }
}

/// C# `Invariant`（loop 为 For 语句）。
fn invariant(value: &SemanticExpression, loop_stmt: &StructuredStatement) -> bool {
    let StructuredStatement::For { body, iterator, .. } = loop_stmt else {
        return false;
    };
    let reads = CoreWalk::all(Some(&Arc::new(value.clone())));
    for node in &reads {
        if let SemanticExpressionKind::Local { id, .. } = &node.kind
            && StructuredLocalWrites::writes(loop_stmt, *id)
        {
            return false;
        }
        if let SemanticExpressionKind::Parameter { index, .. } = &node.kind {
            let param_index = *index;
            let same = |expr: &SemanticExpression| matches!(&expr.kind, SemanticExpressionKind::Parameter { index: seen, .. } if *seen == param_index);
            if StructuredLocalWrites::writes_same(loop_stmt, &same) {
                return false;
            }
        }
    }
    let mut fields: HashSet<khymics_core::model::FieldKey> = HashSet::new();
    for node in &reads {
        match &node.kind {
            SemanticExpressionKind::Field { key, .. } => {
                fields.insert(key.clone());
            }
            SemanticExpressionKind::Call {
                inlined_field: Some(field),
                ..
            } => {
                fields.insert(field.clone());
            }
            _ => {}
        }
    }
    let array_length = if let SemanticExpressionKind::Field {
        key,
        receiver: Some(receiver),
        ..
    } = &value.kind
    {
        key.name.as_ref() == "Length"
            && matches!(
                receiver.kind,
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
            )
            && ((key.declaring_type.namespace.as_ref() == "System"
                && key.declaring_type.name.as_ref() == "Array")
                || ManagedArrayType::rank_of_name(&key.declaring_type.name) >= 1)
    } else {
        false
    };
    if !array_length {
        let mut nodes: Vec<Arc<SemanticExpression>> = StructuredExpressionWalk::all(body);
        nodes.extend(CoreWalk::all_statement(iterator));
        if nodes.iter().any(|node| is_call(node)) {
            return false;
        }
    }
    let written = std::cell::Cell::new(false);
    visit_invariant(body, &fields, &written);
    !written.get()
}

fn visit_invariant(
    statement: &StructuredStatement,
    fields: &HashSet<khymics_core::model::FieldKey>,
    written: &std::cell::Cell<bool>,
) {
    if let StructuredStatement::Block { statements, .. } = statement {
        for item in statements.iter() {
            visit_invariant(item, fields, written);
        }
        return;
    }
    if let StructuredStatement::Semantic {
        statement: inner, ..
    } = statement
    {
        let hit = matches!(
            inner.kind,
            SemanticStatementKind::StoreIntrinsic { .. }
                | SemanticStatementKind::MemoryFence { .. }
        ) || matches!(&inner.kind, SemanticStatementKind::Assign { target, .. } if matches!(target.kind, SemanticExpressionKind::Dereference { .. }))
            || matches!(&inner.kind, SemanticStatementKind::Assign { target, .. } if matches!(&target.kind, SemanticExpressionKind::Field { key, .. } if fields.contains(key)));
        if hit {
            written.set(true);
        }
    }
    StructuredRewrite::map_children(statement, JumpScope::root(None), &|child, _scope| {
        visit_invariant(child, fields, written);
        child.clone()
    });
}

fn is_call(node: &SemanticExpression) -> bool {
    match &node.kind {
        SemanticExpressionKind::Call {
            inlined_accessor: InlinedAccessorKind::Getter,
            ..
        } => false,
        SemanticExpressionKind::Call { .. }
        | SemanticExpressionKind::NewObject { .. }
        | SemanticExpressionKind::Lambda { .. } => true,
        SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
            !name.starts_with("arm64.") && !name.starts_with("ssa.")
        }
        _ => false,
    }
}
