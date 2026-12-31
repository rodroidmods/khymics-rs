//! Port of `Khymics.Decompiler/Semantics/BooleanReturnFlagFolding.cs`.

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};

use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, TypeConstraint,
};

use super::semantic_constants::SemanticConstants;
use super::semantic_reachability::SemanticReachability;

/// C# `{struct}Result`（`SemanticMethod Method, int Folded`）。
pub struct BooleanReturnFlagFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// 把「只写 0/1、再当成方法返回值」的整数旗标收成 `bool`。
pub struct BooleanReturnFlagFolding;

impl BooleanReturnFlagFolding {
    pub fn apply(method: SemanticMethod) -> BooleanReturnFlagFoldingResult {
        let Some(boolean) = boolean_type(&method) else {
            return BooleanReturnFlagFoldingResult { method, folded: 0 };
        };
        let flags = collect_flags(&method);
        if flags.is_empty() {
            return BooleanReturnFlagFoldingResult { method, folded: 0 };
        }
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut folded = 0i32;
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                let next = rewrite(statement, &flags, &boolean, &mut folded);
                changed |= !std::ptr::eq(&next, statement);
                statements.push(next);
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        statements,
                        block.exception_successors.clone(),
                    ),
                );
            }
        }
        if rewritten.is_empty() {
            BooleanReturnFlagFoldingResult { method, folded: 0 }
        } else {
            BooleanReturnFlagFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded,
            }
        }
    }
}

fn collect_flags(method: &SemanticMethod) -> IndexSet<i32> {
    let mut assigned: IndexMap<i32, bool> = IndexMap::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                continue;
            };
            let previous = assigned.get(id).copied().unwrap_or(true);
            assigned.insert(
                *id,
                previous && is_flag_value(value) && !refers_to(value, *id),
            );
        }
    }
    let mut candidates: IndexSet<i32> = assigned
        .iter()
        .filter_map(|(id, ok)| ok.then_some(*id))
        .collect();
    if candidates.is_empty() {
        return candidates;
    }
    for block in &method.blocks {
        for statement in block.statements.iter() {
            for expr in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::Local { id, .. } = &expr.kind
                    && candidates.contains(id)
                    && !is_allowed_use(statement, *id)
                {
                    candidates.shift_remove(id);
                }
            }
        }
    }
    let mut returned: IndexSet<i32> = IndexSet::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Return { value: Some(value) } = &statement.kind {
                for id in &candidates {
                    if is_returned_flag(value, *id) {
                        returned.insert(*id);
                    }
                }
            }
        }
    }
    candidates.retain(|id| returned.contains(id));
    candidates
}

fn is_allowed_use(statement: &SemanticStatement, id: i32) -> bool {
    match &statement.kind {
        SemanticStatementKind::Assign { target, .. } => {
            matches!(&target.kind, SemanticExpressionKind::Local { id: t, .. } if *t == id)
        }
        SemanticStatementKind::Return { value: Some(value) } => is_returned_flag(value, id),
        _ => false,
    }
}

fn is_returned_flag(expression: &SemanticExpression, id: i32) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Local { id: local_id, .. } => *local_id == id,
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if name.as_ref() == "abi.return_cast" && arguments.len() == 1 => {
            is_returned_flag(&arguments[0], id)
        }
        _ => {
            if let Some(masked) = try_low_bit(expression) {
                return is_returned_flag(masked, id);
            }
            if let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &expression.kind
                && matches!(operator.as_ref(), "!=" | "==")
            {
                return (is_returned_flag(left, id) && is_zero_one(right))
                    || (is_returned_flag(right, id) && is_zero_one(left));
            }
            false
        }
    }
}

fn rewrite(
    statement: &SemanticStatement,
    flags: &IndexSet<i32>,
    boolean: &TypeConstraint,
    folded: &mut i32,
) -> SemanticStatement {
    let kind = match &statement.kind {
        SemanticStatementKind::Assign { target, value } => {
            let new_target = retype_local(target, flags, boolean);
            let flag_target = matches!(&new_target.kind, SemanticExpressionKind::Local { id, .. } if flags.contains(id));
            let new_value = if flag_target {
                rewrite_assigned(value, flags, boolean, folded)
            } else {
                retype_local(value, flags, boolean)
            };
            SemanticStatementKind::Assign {
                target: new_target,
                value: new_value,
            }
        }
        SemanticStatementKind::Return { value: Some(value) } => SemanticStatementKind::Return {
            value: Some(unwrap_returned(value, flags, boolean, folded)),
        },
        SemanticStatementKind::Expression { value } => SemanticStatementKind::Expression {
            value: retype_local(value, flags, boolean),
        },
        SemanticStatementKind::ConditionalBranch {
            condition,
            true_block,
            false_block,
        } => SemanticStatementKind::ConditionalBranch {
            condition: retype_local(condition, flags, boolean),
            true_block: *true_block,
            false_block: *false_block,
        },
        SemanticStatementKind::Throw {
            value,
            runtime_raised,
            is_rethrow,
        } => SemanticStatementKind::Throw {
            value: retype_local(value, flags, boolean),
            runtime_raised: *runtime_raised,
            is_rethrow: *is_rethrow,
        },
        SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            value_count,
            zero_from,
        } => SemanticStatementKind::StoreIntrinsic {
            name: name.clone(),
            arguments: Arc::from(
                arguments
                    .iter()
                    .map(|a| (*retype_local(&Arc::new(a.clone()), flags, boolean)).clone())
                    .collect::<Vec<_>>(),
            ),
            access_width: *access_width,
            value_count: *value_count,
            zero_from: *zero_from,
        },
        _ => return statement.clone(),
    };
    SemanticStatement {
        kind,
        evidence: statement.evidence.clone(),
    }
}

fn rewrite_assigned(
    value: &SemanticExpression,
    flags: &IndexSet<i32>,
    boolean: &TypeConstraint,
    folded: &mut i32,
) -> Arc<SemanticExpression> {
    let peeled = peel_low_bit(value);
    if is_zero_one(peeled) {
        *folded += 1;
        return boolean_constant(peeled, boolean);
    }
    if !is_flag_value(peeled) {
        return retype_local(value, flags, boolean);
    }
    *folded += 1;
    as_boolean(peeled, flags, boolean)
}

fn unwrap_returned(
    value: &SemanticExpression,
    flags: &IndexSet<i32>,
    boolean: &TypeConstraint,
    folded: &mut i32,
) -> Arc<SemanticExpression> {
    if let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &value.kind
        && name.as_ref() == "abi.return_cast"
        && arguments.len() == 1
    {
        *folded += 1;
        return unwrap_returned(&arguments[0], flags, boolean, folded);
    }
    if let Some(masked) = try_low_bit(value) {
        *folded += 1;
        return unwrap_returned(masked, flags, boolean, folded);
    }
    if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &value.kind
        && matches!(operator.as_ref(), "!=" | "==")
        && let Some((flag, zero_one)) = try_flag_and_zero_one(left, right, flags)
    {
        *folded += 1;
        let local = retype_local(flag, flags, boolean);
        let is_true_literal = !is_zero(zero_one);
        let keep = if operator.as_ref() == "==" {
            is_true_literal
        } else {
            !is_true_literal
        };
        return if keep {
            local
        } else {
            Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Unary {
                    operator: Arc::from("!"),
                    operand: local,
                },
                boolean.clone(),
                value.evidence.clone(),
            ))
        };
    }
    retype_local(value, flags, boolean)
}

fn try_flag_and_zero_one<'a>(
    left: &'a SemanticExpression,
    right: &'a SemanticExpression,
    flags: &IndexSet<i32>,
) -> Option<(&'a SemanticExpression, &'a SemanticExpression)> {
    if is_flag(left, flags) && is_zero_one(right) {
        Some((left, right))
    } else if is_flag(right, flags) && is_zero_one(left) {
        Some((right, left))
    } else {
        None
    }
}

fn is_flag(expression: &SemanticExpression, flags: &IndexSet<i32>) -> bool {
    matches!(&expression.kind, SemanticExpressionKind::Local { id, .. } if flags.contains(id))
}

fn retype_local(
    expression: &SemanticExpression,
    flags: &IndexSet<i32>,
    boolean: &TypeConstraint,
) -> Arc<SemanticExpression> {
    if is_flag(expression, flags) {
        Arc::new(SemanticExpression {
            kind: expression.kind.clone(),
            ty: boolean.clone(),
            evidence: expression.evidence.clone(),
        })
    } else {
        Arc::new(expression.clone())
    }
}

fn as_boolean(
    value: &SemanticExpression,
    flags: &IndexSet<i32>,
    boolean: &TypeConstraint,
) -> Arc<SemanticExpression> {
    let retyped = retype_local(value, flags, boolean);
    // `RetypeLocal(...) is Local ? local with bool : value with bool` — both
    // branches set the type to `boolean`; kind/evidence stay the value's.
    let _ = retyped;
    Arc::new(SemanticExpression {
        kind: value.kind.clone(),
        ty: boolean.clone(),
        evidence: value.evidence.clone(),
    })
}

fn peel_low_bit(expression: &SemanticExpression) -> &SemanticExpression {
    let mut current = expression;
    while let Some(inner) = try_low_bit(current) {
        current = inner;
    }
    current
}

fn try_low_bit(expression: &SemanticExpression) -> Option<&SemanticExpression> {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &expression.kind
    else {
        return None;
    };
    if operator.as_ref() != "&" {
        return None;
    }
    if is_integer_literal(left, 1) && !is_integer_literal(right, 1) {
        Some(right)
    } else if is_integer_literal(right, 1) && !is_integer_literal(left, 1) {
        Some(left)
    } else {
        None
    }
}

fn boolean_constant(
    value: &SemanticExpression,
    boolean: &TypeConstraint,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression::constant(
        ConstValue::Bool(!is_zero(value)),
        boolean.clone(),
        value.evidence.clone(),
    ))
}

fn boolean_type(method: &SemanticMethod) -> Option<TypeConstraint> {
    if is_boolean_like(&method.return_type) {
        return Some(method.return_type.clone());
    }
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Return { value: Some(value) } = &statement.kind
                && let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &value.kind
                && name.as_ref() == "abi.return_cast"
                && is_boolean_like(&value.ty)
            {
                return Some(value.ty.clone());
            }
        }
    }
    None
}

fn is_boolean_like(ty: &TypeConstraint) -> bool {
    match ty {
        TypeConstraint::Integer { width: 1, .. } => true,
        TypeConstraint::ManagedValue { ty, .. } | TypeConstraint::Enum { ty, .. } => {
            ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Boolean"
        }
        _ => false,
    }
}

fn refers_to(expression: &SemanticExpression, id: i32) -> bool {
    SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
        .iter()
        .any(|item| matches!(&item.kind, SemanticExpressionKind::Local { id: other, .. } if *other == id))
}

fn is_flag_value(expression: &SemanticExpression) -> bool {
    let peeled = peel_low_bit(expression);
    is_zero_one(peeled) || is_boolean_like(&peeled.ty)
}

fn is_zero_one(expression: &SemanticExpression) -> bool {
    let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
        return false;
    };
    if matches!(expression.ty, TypeConstraint::Float { .. }) {
        return false;
    }
    matches!(value, ConstValue::Bool(_))
        || SemanticConstants::try_int64(expression).is_some_and(|v| v == 0 || v == 1)
}

fn is_zero(expression: &SemanticExpression) -> bool {
    let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
        return false;
    };
    matches!(value, ConstValue::Bool(false)) || SemanticConstants::try_int64(expression) == Some(0)
}

fn is_integer_literal(expression: &SemanticExpression, expected: i64) -> bool {
    SemanticConstants::try_int64(expression) == Some(expected)
}
