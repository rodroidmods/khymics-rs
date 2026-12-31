//! Port of `Khymics.Decompiler/Structuring/StructuredImpliedComparisonPass.cs` (239 lines):
//! 同一个整数上的两个比较，一个蕴含另一个：`n == 0 || n < 1` 就是 `n < 1`。

use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, Signedness, TypeConstraint,
};

use crate::semantics::semantic_constants::SemanticConstants;

use super::flow_equivalence::StructuralEquality;
use super::structured_ast::StructuredStatement;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_remainder_pass::StructuredRemainderPass;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredImpliedComparisonPass : IStructuredResugaringPass`。
pub struct StructuredImpliedComparisonPass;

impl Default for StructuredImpliedComparisonPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredImpliedComparisonPass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredImpliedComparisonPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        if !StructuredExpressionWalk::all(&body).iter().any(|node| {
            simplified(node).is_some()
                || truth(node).is_some()
                || with_constant_operand(node).is_some()
        }) {
            return body;
        }
        Box::new(StructuredExpressionMap::map(
            &body,
            &|node: Arc<SemanticExpression>| {
                with_constant_operand(&node)
                    .or_else(|| simplified(&node))
                    .unwrap_or(node)
            },
            None::<&fn(&khymics_core::ir::SemanticStatement) -> khymics_core::ir::SemanticStatement>,
        ))
    }
}

/// C# `Truth`。
fn truth(node: &SemanticExpression) -> Option<bool> {
    match &node.kind {
        SemanticExpressionKind::Constant {
            value: ConstValue::Bool(flag),
            ..
        } => Some(*flag),
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "=="
            && matches!(left.kind, SemanticExpressionKind::Constant { .. })
            && matches!(right.kind, SemanticExpressionKind::Constant { .. })
            && same_signedness(&left.ty, &right.ty) =>
        {
            let l = SemanticConstants::try_int64(left)?;
            let r = SemanticConstants::try_int64(right)?;
            Some(l == r)
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "!="
            && matches!(left.kind, SemanticExpressionKind::Constant { .. })
            && matches!(right.kind, SemanticExpressionKind::Constant { .. })
            && same_signedness(&left.ty, &right.ty) =>
        {
            let l = SemanticConstants::try_int64(left)?;
            let r = SemanticConstants::try_int64(right)?;
            Some(l != r)
        }
        SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => {
            truth(operand).map(|inner| !inner)
        }
        _ => None,
    }
}

fn same_signedness(left: &TypeConstraint, right: &TypeConstraint) -> bool {
    matches!(
        left,
        TypeConstraint::Integer {
            signedness: Signedness::Unsigned,
            ..
        }
    ) == matches!(
        right,
        TypeConstraint::Integer {
            signedness: Signedness::Unsigned,
            ..
        }
    )
}

/// C# `WithConstantOperand`。
fn with_constant_operand(node: &SemanticExpression) -> Option<Arc<SemanticExpression>> {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &node.kind
    else {
        return match truth(node) {
            Some(value) if !matches!(node.kind, SemanticExpressionKind::Constant { .. }) => {
                Some(constant_bool(value, node))
            }
            _ => None,
        };
    };
    if !matches!(operator.as_ref(), "&&" | "||") {
        return match truth(node) {
            Some(value) if !matches!(node.kind, SemanticExpressionKind::Constant { .. }) => {
                Some(constant_bool(value, node))
            }
            _ => None,
        };
    }
    let absorbing = operator.as_ref() == "||";
    if let Some(first) = truth(left) {
        return Some(if first == absorbing {
            constant_bool(absorbing, node)
        } else {
            right.clone()
        });
    }
    if let Some(second) = truth(right)
        && (second != absorbing || StructuredRemainderPass::reads_only_non_throwing(left))
    {
        return Some(if second == absorbing {
            constant_bool(absorbing, node)
        } else {
            left.clone()
        });
    }
    None
}

fn constant_bool(value: bool, node: &SemanticExpression) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression::new(
        SemanticExpressionKind::Constant {
            value: ConstValue::Bool(value),
            written_to_register: false,
        },
        node.ty.clone(),
        node.evidence.clone(),
    ))
}

/// C# `Simplified`。
fn simplified(node: &SemanticExpression) -> Option<Arc<SemanticExpression>> {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &node.kind
    else {
        return None;
    };
    if !matches!(operator.as_ref(), "||" | "&&") {
        return None;
    }
    if let Some(merged) = same_pair(node) {
        return Some(merged);
    }
    // excluded 点面
    let excluded_left = excluded(left);
    let excluded_right = excluded(right);
    let excluded_found = excluded_left.clone().or_else(|| excluded_right.clone());
    if let Some(excl) = excluded_found {
        let other = if std::ptr::eq(excl.node.as_ref(), left.as_ref()) {
            right.clone()
        } else if std::ptr::eq(excl.node.as_ref(), right.as_ref()) {
            left.clone()
        } else if excluded_left.is_some() {
            right.clone()
        } else {
            left.clone()
        };
        let other_is_left = std::ptr::eq(excl.node.as_ref(), right.as_ref());
        if let Some((value, low, high)) = compare_interval(&other)
            && StructuralEquality::equal_expression(&excl.value, &value)
            && StructuredRemainderPass::reads_only(&value)
            && (excl.point < low || excl.point > high)
        {
            let _ = other_is_left;
            return Some(if operator.as_ref() == "&&" {
                other.clone()
            } else {
                excl.node.clone()
            });
        }
    }
    let (left_value, left_low, left_high) = compare_interval(left)?;
    let (right_value, right_low, right_high) = compare_interval(right)?;
    if !StructuralEquality::equal_expression(&left_value, &right_value)
        || !StructuredRemainderPass::reads_only(&left_value)
    {
        return None;
    }
    let left_in_right = right_low <= left_low && left_high <= right_high;
    let right_in_left = left_low <= right_low && right_high <= left_high;
    if operator.as_ref() == "||" {
        if left_in_right {
            Some(right.clone())
        } else if right_in_left {
            Some(left.clone())
        } else {
            None
        }
    } else if left_in_right {
        Some(left.clone())
    } else if right_in_left {
        Some(right.clone())
    } else {
        None
    }
}

/// C# `[Flags] Relation`（位面镜像）。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Relation(u8);

impl Relation {
    #[allow(dead_code)]
    const NONE: Relation = Relation(0);
    const LESS: Relation = Relation(1);
    const EQUAL: Relation = Relation(2);
    const GREATER: Relation = Relation(4);
    const UNORDERED: Relation = Relation(8);
    const ORDERED: Relation = Relation(1 | 2 | 4);
    const ANY: Relation = Relation(1 | 2 | 4 | 8);

    fn union(self, other: Relation) -> Relation {
        Relation(self.0 | other.0)
    }
    fn intersect(self, other: Relation) -> Relation {
        Relation(self.0 & other.0)
    }
    fn minus(self, other: Relation) -> Relation {
        Relation(self.0 & !other.0)
    }
    fn has(self, flag: Relation) -> bool {
        self.0 & flag.0 == flag.0 && flag.0 != 0
    }
}

/// C# `SamePair`。
fn same_pair(both: &SemanticExpression) -> Option<Arc<SemanticExpression>> {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &both.kind
    else {
        return None;
    };
    let (mut left_op, mut right_op, first, order) = related(left)?;
    let (other_left, other_right, mut second, other_order) = related(right)?;
    if order.is_some() && other_order.is_some() && order != other_order {
        return None;
    }
    if StructuralEquality::equal_expression(&other_left, &right_op)
        && StructuralEquality::equal_expression(&other_right, &left_op)
    {
        second = mirrored(second);
    } else if !StructuralEquality::equal_expression(&other_left, &left_op)
        || !StructuralEquality::equal_expression(&other_right, &right_op)
    {
        return None;
    }
    let _ = (&mut left_op, &mut right_op);
    // left/right 为被比较的两数（first 的 Left/Right）。
    let left_val = left_op.clone();
    let right_val = right_op.clone();
    if !StructuredRemainderPass::reads_only(&left_val)
        || !StructuredRemainderPass::reads_only(&right_val)
        || matches!(
            left_val.ty,
            TypeConstraint::ManagedValue { .. }
                | TypeConstraint::ManagedReference { .. }
                | TypeConstraint::Unknown { .. }
        )
        || matches!(
            right_val.ty,
            TypeConstraint::ManagedValue { .. }
                | TypeConstraint::ManagedReference { .. }
                | TypeConstraint::Unknown { .. }
        )
    {
        return None;
    }
    let possible = if matches!(left_val.ty, TypeConstraint::Integer { .. })
        && matches!(right_val.ty, TypeConstraint::Integer { .. })
    {
        Relation::ORDERED
    } else {
        Relation::ANY
    };
    let joined = if operator.as_ref() == "||" {
        first.union(second)
    } else {
        first.intersect(second)
    }
    .intersect(possible);
    let suffix = order.or(other_order).unwrap_or("");
    let written = |compare: &str| -> Arc<SemanticExpression> {
        let op = if matches!(compare, "==" | "!=") {
            compare.to_string()
        } else {
            format!("{compare}{suffix}")
        };
        Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Binary {
                operator: Arc::from(op),
                left: left_val.clone(),
                right: right_val.clone(),
            },
            both.ty.clone(),
            both.evidence.clone(),
        ))
    };
    if let Some(direct) = spelled(joined, possible) {
        return Some(written(direct));
    }
    spelled(possible.minus(joined), possible).map(|negated| {
        Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Unary {
                operator: Arc::from("!"),
                operand: written(negated),
            },
            both.ty.clone(),
            both.evidence.clone(),
        ))
    })
}

/// C# `Related`：(Left, Right, Holds, Order)。
fn related(
    expression: &Arc<SemanticExpression>,
) -> Option<(
    Arc<SemanticExpression>,
    Arc<SemanticExpression>,
    Relation,
    Option<&'static str>,
)> {
    if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind
        && operator.as_ref() == "!"
    {
        let (l, r, holds, order) = related(operand)?;
        return Some((l, r, Relation::ANY.minus(holds), order));
    }
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &expression.kind
    else {
        return None;
    };
    let unsigned = operator.as_ref().ends_with('u');
    let core: &str = if unsigned {
        &operator.as_ref()[..operator.len() - 1]
    } else {
        operator.as_ref()
    };
    let relation = match core {
        "<" => Relation::LESS,
        "<=" => Relation::LESS.union(Relation::EQUAL),
        ">" => Relation::GREATER,
        ">=" => Relation::GREATER.union(Relation::EQUAL),
        "==" if !unsigned => Relation::EQUAL,
        "!=" if !unsigned => Relation::ANY.minus(Relation::EQUAL),
        _ => return None,
    };
    let order = if matches!(core, "==" | "!=") {
        None
    } else if unsigned {
        Some("u")
    } else {
        Some("")
    };
    Some((left.clone(), right.clone(), relation, order))
}

fn mirrored(relation: Relation) -> Relation {
    let mut result = relation.intersect(Relation::EQUAL.union(Relation::UNORDERED));
    if relation.has(Relation::LESS) {
        result = result.union(Relation::GREATER);
    }
    if relation.has(Relation::GREATER) {
        result = result.union(Relation::LESS);
    }
    result
}

fn spelled(relation: Relation, possible: Relation) -> Option<&'static str> {
    if relation == Relation::LESS {
        Some("<")
    } else if relation == Relation::LESS.union(Relation::EQUAL) {
        Some("<=")
    } else if relation == Relation::GREATER {
        Some(">")
    } else if relation == Relation::GREATER.union(Relation::EQUAL) {
        Some(">=")
    } else if relation == Relation::EQUAL {
        Some("==")
    } else if relation == possible.minus(Relation::EQUAL) {
        Some("!=")
    } else {
        None
    }
}

#[derive(Clone)]
struct Excluded {
    node: Arc<SemanticExpression>,
    value: Arc<SemanticExpression>,
    point: i64,
}

/// C# `Excluded`。
fn excluded(expression: &Arc<SemanticExpression>) -> Option<Excluded> {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &expression.kind
    else {
        return None;
    };
    if operator.as_ref() != "!=" {
        return None;
    }
    if !matches!(&left.ty, TypeConstraint::Integer { signedness: s, .. } if *s != Signedness::Unsigned)
    {
        return None;
    }
    let point = SemanticConstants::try_int64(right)?;
    Some(Excluded {
        node: expression.clone(),
        value: left.clone(),
        point,
    })
}

/// C# `Compare`：(Value, Low, High)。
fn compare_interval(
    expression: &Arc<SemanticExpression>,
) -> Option<(Arc<SemanticExpression>, i64, i64)> {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &expression.kind
    else {
        return None;
    };
    if !matches!(operator.as_ref(), "==" | "<" | "<=" | ">" | ">=") {
        return None;
    }
    if !matches!(&left.ty, TypeConstraint::Integer { signedness: s, .. } if *s != Signedness::Unsigned)
    {
        return None;
    }
    let bound = SemanticConstants::try_int64(right)?;
    if bound == i64::MIN || bound == i64::MAX {
        return None;
    }
    Some(match operator.as_ref() {
        "==" => (left.clone(), bound, bound),
        "<" => (left.clone(), i64::MIN, bound - 1),
        "<=" => (left.clone(), i64::MIN, bound),
        ">" => (left.clone(), bound + 1, i64::MAX),
        _ => (left.clone(), bound, i64::MAX),
    })
}
