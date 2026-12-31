//! Port of `Khymics.Decompiler/Structuring/StructuredRangeTestPass.cs` (252 lines):
//! InstCombine 把范围判断并成一次无符号比较 `(uint)(x - 1) < 3`，按 x 的取值区间写回去。

use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, Signedness, TypeConstraint,
};

use crate::semantics::semantic_constants::SemanticConstants;
use crate::semantics::semantic_resolvers::IInstanceFieldLookup;

use super::structured_ast::StructuredStatement;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_remainder_pass::StructuredRemainderPass;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

const MAXIMUM_ENUM_CHAIN: i128 = 3;

/// C# `StructuredRangeTestPass : IStructuredResugaringPass`。
pub struct StructuredRangeTestPass;

impl Default for StructuredRangeTestPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredRangeTestPass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredRangeTestPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let lookup = context.field_lookup.as_deref();
        if StructuredExpressionWalk::all(&body)
            .iter()
            .any(|node| range(node, lookup).is_some())
        {
            Box::new(StructuredExpressionMap::map(
                &body,
                &|node: Arc<SemanticExpression>| range(&node, lookup).unwrap_or(node),
                None::<
                    &fn(
                        &khymics_core::ir::SemanticStatement,
                    ) -> khymics_core::ir::SemanticStatement,
                >,
            ))
        } else {
            body
        }
    }
}

fn range(
    node: &SemanticExpression,
    lookup: Option<&dyn IInstanceFieldLookup>,
) -> Option<Arc<SemanticExpression>> {
    let SemanticExpressionKind::Binary {
        operator,
        left: raw_left,
        right: limit,
    } = &node.kind
    else {
        return None;
    };
    if !matches!(
        operator.as_ref(),
        "<" | "<=" | ">" | ">=" | "<u" | "<=u" | ">u" | ">=u"
    ) {
        return None;
    }
    let mut cast_unsigned = false;
    let mut left_expr: &SemanticExpression = raw_left;
    let mut cast_width: Option<i32> = None;
    if let SemanticExpressionKind::Unary {
        operator: uop,
        operand: unwrapped,
    } = &raw_left.kind
        && uop.as_ref() == "cast"
        && let TypeConstraint::Integer {
            width: cw,
            signedness: Signedness::Unsigned,
            ..
        } = &raw_left.ty
        && matches!(cw, 32 | 64)
    {
        cast_unsigned = true;
        cast_width = Some(*cw);
        left_expr = unwrapped;
    }
    let SemanticExpressionKind::Binary {
        operator: moved_op,
        left: raw_value,
        right: shift,
    } = &left_expr.kind
    else {
        return None;
    };
    if !matches!(moved_op.as_ref(), "-" | "+") {
        return None;
    }
    let amount = SemanticConstants::try_int64(shift)?;
    let bound = SemanticConstants::try_int64(limit)?;
    let width = cast_width.unwrap_or_else(|| match &left_expr.ty {
        TypeConstraint::Integer { width, .. } => *width,
        _ => 0,
    });
    if !matches!(width, 32 | 64) {
        return None;
    }
    if !cast_unsigned && !is_unsigned_compare(node, left_expr) {
        return None;
    }
    let mut value: Arc<SemanticExpression> = raw_value.clone();
    if let SemanticExpressionKind::Unary {
        operator: uop,
        operand: inner,
    } = &value.kind
        && uop.as_ref() == "cast"
        && is_enum(inner, lookup)
    {
        value = inner.clone();
    }
    let domain = domain_of(&value, width, lookup)?;
    if !StructuredRemainderPass::reads_only(&value) {
        return None;
    }
    let mask: u64 = if width == 64 {
        u64::MAX
    } else {
        u32::MAX as u64
    };
    let unsigned_bound = (bound as u64) & mask;
    let strict = matches!(operator.as_ref(), "<" | "<u" | ">" | ">u");
    let below = operator.as_ref().starts_with('<');
    let (low, high): (u64, u64) = if below {
        if (strict && unsigned_bound == 0) || (!strict && unsigned_bound == mask) {
            return None;
        }
        (
            0,
            if strict {
                unsigned_bound - 1
            } else {
                unsigned_bound
            },
        )
    } else {
        if (strict && unsigned_bound == mask) || (!strict && unsigned_bound == 0) {
            return None;
        }
        (
            if strict {
                unsigned_bound + 1
            } else {
                unsigned_bound
            },
            mask,
        )
    };
    let offset = if moved_op.as_ref() == "-" {
        amount as u64
    } else {
        (amount as u64).wrapping_neg()
    };
    let first = domain.read(offset.wrapping_add(low) & mask);
    let last = domain.read(offset.wrapping_add(high) & mask);
    let is_enum = is_enum(&value, lookup);
    if first <= last {
        return Some(within(&value, first, last, node, is_enum, &domain));
    }
    if domain.contains(first) || domain.contains(last) || domain.contains(last + 1) {
        return Some(outside(&value, last + 1, first - 1, node, is_enum, &domain));
    }
    None
}

/// C# `ValueDomain` 记录（Int128 以 i128 镜像）。
struct ValueDomain {
    minimum: i128,
    maximum: i128,
    width: i32,
    signed: bool,
}

impl ValueDomain {
    fn read(&self, bits: u64) -> i128 {
        if self.signed {
            if self.width == 64 {
                bits as i64 as i128
            } else {
                bits as u32 as i32 as i128
            }
        } else {
            bits as i128
        }
    }
    fn contains(&self, value: i128) -> bool {
        value >= self.minimum && value <= self.maximum
    }
}

fn domain_of(
    value: &SemanticExpression,
    width: i32,
    lookup: Option<&dyn IInstanceFieldLookup>,
) -> Option<ValueDomain> {
    if is_enum(value, lookup) {
        let underlying: Option<TypeConstraint> = match &value.ty {
            TypeConstraint::Enum { underlying: u, .. } => Some((**u).clone()),
            TypeConstraint::ManagedValue { ty, .. } => lookup
                .and_then(|l| l.find_instance_field_by_name(ty, "value__", None))
                .and_then(|b| match b.ty {
                    TypeConstraint::Integer { .. } => Some(b.ty.clone()),
                    _ => Some(b.ty.clone()),
                }),
            _ => None,
        };
        // C# switch on underlying shape; non-integer underlying falls through to null arm.
        #[rustfmt::skip]
        return match underlying.as_ref() {
            Some(TypeConstraint::Integer { width: 8, signedness: Signedness::Unsigned, .. }) if width == 32 => Some(ValueDomain { minimum: 0, maximum: u8::MAX as i128, width: 32, signed: false }),
            Some(TypeConstraint::Integer { width: 8, signedness: Signedness::Signed, .. }) if width == 32 => Some(ValueDomain { minimum: i8::MIN as i128, maximum: i8::MAX as i128, width: 32, signed: true }),
            Some(TypeConstraint::Integer { width: 16, signedness: Signedness::Unsigned, .. }) if width == 32 => Some(ValueDomain { minimum: 0, maximum: u16::MAX as i128, width: 32, signed: false }),
            Some(TypeConstraint::Integer { width: 16, signedness: Signedness::Signed, .. }) if width == 32 => Some(ValueDomain { minimum: i16::MIN as i128, maximum: i16::MAX as i128, width: 32, signed: true }),
            Some(TypeConstraint::Integer { width: 32, signedness: Signedness::Unsigned, .. }) if width == 32 => Some(ValueDomain { minimum: 0, maximum: u32::MAX as i128, width: 32, signed: false }),
            Some(TypeConstraint::Integer { width: 32, .. }) if width == 32 => Some(ValueDomain { minimum: i32::MIN as i128, maximum: i32::MAX as i128, width: 32, signed: true }),
            Some(TypeConstraint::Integer { width: 64, signedness: Signedness::Unsigned, .. }) if width == 64 => Some(ValueDomain { minimum: 0, maximum: u64::MAX as i128, width: 64, signed: false }),
            Some(TypeConstraint::Integer { width: 64, .. }) if width == 64 => Some(ValueDomain { minimum: i64::MIN as i128, maximum: i64::MAX as i128, width: 64, signed: true }),
            None if width == 32 => Some(ValueDomain { minimum: i32::MIN as i128, maximum: i32::MAX as i128, width: 32, signed: true }),
            _ => None,
        };
    }
    match &value.ty {
        TypeConstraint::ManagedValue { ty, .. }
            if ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Int32" && width == 32 =>
        {
            Some(ValueDomain {
                minimum: i32::MIN as i128,
                maximum: i32::MAX as i128,
                width,
                signed: true,
            })
        }
        TypeConstraint::ManagedValue { ty, .. }
            if ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Char" && width == 32 =>
        {
            Some(ValueDomain {
                minimum: 0,
                maximum: char::MAX as i128,
                width,
                signed: false,
            })
        }
        TypeConstraint::Integer {
            is_character: true, ..
        } if width == 32 => Some(ValueDomain {
            minimum: 0,
            maximum: char::MAX as i128,
            width,
            signed: false,
        }),
        TypeConstraint::Integer {
            width: 32,
            signedness: s,
            ..
        } if width == 32 && *s != Signedness::Unsigned => Some(ValueDomain {
            minimum: i32::MIN as i128,
            maximum: i32::MAX as i128,
            width,
            signed: true,
        }),
        TypeConstraint::Integer {
            width: 64,
            signedness: s,
            ..
        } if width == 64 && *s != Signedness::Unsigned => Some(ValueDomain {
            minimum: i64::MIN as i128,
            maximum: i64::MAX as i128,
            width,
            signed: true,
        }),
        TypeConstraint::Integer {
            width: narrow,
            signedness: Signedness::Unsigned,
            ..
        } if width == 32 && matches!(*narrow, 8 | 16) => Some(ValueDomain {
            minimum: 0,
            maximum: ((1i128 << narrow) - 1),
            width,
            signed: false,
        }),
        _ => None,
    }
}

fn is_unsigned_compare(compare: &SemanticExpression, moved: &SemanticExpression) -> bool {
    let SemanticExpressionKind::Binary {
        operator, right, ..
    } = &compare.kind
    else {
        return false;
    };
    if operator.as_ref().ends_with('u') {
        return true;
    }
    if matches!(
        &moved.ty,
        TypeConstraint::Integer {
            signedness: Signedness::Unsigned,
            ..
        }
    ) {
        return true;
    }
    matches!(
        &right.ty,
        TypeConstraint::Integer {
            width: 32 | 64,
            signedness: Signedness::Unsigned,
            ..
        }
    ) && !matches!(
        &moved.ty,
        TypeConstraint::Integer {
            signedness: Signedness::Signed,
            ..
        }
    )
}

fn is_enum(value: &SemanticExpression, lookup: Option<&dyn IInstanceFieldLookup>) -> bool {
    if matches!(value.ty, TypeConstraint::Enum { .. }) {
        return true;
    }
    if let TypeConstraint::ManagedValue { ty, .. } = &value.ty {
        return lookup
            .and_then(|l| l.find_instance_field_by_name(ty, "value__", None))
            .is_some();
    }
    false
}

fn within(
    value: &Arc<SemanticExpression>,
    first: i128,
    last: i128,
    compare: &SemanticExpression,
    is_enum: bool,
    domain: &ValueDomain,
) -> Arc<SemanticExpression> {
    let has_lower = first > domain.minimum;
    let has_upper = last < domain.maximum;
    if !has_lower && !has_upper {
        return Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Constant {
                value: ConstValue::Bool(true),
                written_to_register: false,
            },
            compare.ty.clone(),
            compare.evidence.clone(),
        ));
    }
    if first == last {
        return compare_expr("==", value, first, compare);
    }
    if is_enum && last - first < MAXIMUM_ENUM_CHAIN {
        return chain("||", "==", value, first, last, compare);
    }
    if !has_upper {
        return compare_expr(">=", value, first, compare);
    }
    if !has_lower {
        return compare_expr("<=", value, last, compare);
    }
    let lower = if first == domain.minimum + 1 {
        compare_expr(">", value, domain.minimum, compare)
    } else {
        compare_expr(">=", value, first, compare)
    };
    let upper = if last == domain.maximum - 1 {
        compare_expr("<", value, domain.maximum, compare)
    } else {
        compare_expr("<=", value, last, compare)
    };
    join("&&", lower, upper, compare)
}

fn outside(
    value: &Arc<SemanticExpression>,
    first: i128,
    last: i128,
    compare: &SemanticExpression,
    is_enum: bool,
    domain: &ValueDomain,
) -> Arc<SemanticExpression> {
    if first == last {
        return compare_expr("!=", value, first, compare);
    }
    if is_enum && last - first < MAXIMUM_ENUM_CHAIN {
        return chain("&&", "!=", value, first, last, compare);
    }
    if first <= domain.minimum {
        return compare_expr(">", value, last, compare);
    }
    if last >= domain.maximum {
        return compare_expr("<", value, first, compare);
    }
    join(
        "||",
        compare_expr("<", value, first, compare),
        compare_expr(">", value, last, compare),
        compare,
    )
}

fn chain(
    join_op: &str,
    test: &str,
    value: &Arc<SemanticExpression>,
    first: i128,
    last: i128,
    compare: &SemanticExpression,
) -> Arc<SemanticExpression> {
    let mut chain_expr = compare_expr(test, value, first, compare);
    let mut item = first + 1;
    while item <= last {
        chain_expr = join(
            join_op,
            chain_expr,
            compare_expr(test, value, item, compare),
            compare,
        );
        item += 1;
    }
    chain_expr
}

fn join(
    join_op: &str,
    left: Arc<SemanticExpression>,
    right: Arc<SemanticExpression>,
    compare: &SemanticExpression,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression::new(
        SemanticExpressionKind::Binary {
            operator: Arc::from(join_op),
            left,
            right,
        },
        compare.ty.clone(),
        compare.evidence.clone(),
    ))
}

fn compare_expr(
    test: &str,
    value: &Arc<SemanticExpression>,
    constant: i128,
    compare: &SemanticExpression,
) -> Arc<SemanticExpression> {
    let const_value = if constant >= i32::MIN as i128 && constant <= i32::MAX as i128 {
        ConstValue::I32(constant as i32)
    } else {
        ConstValue::I64(constant as i64)
    };
    Arc::new(SemanticExpression::new(
        SemanticExpressionKind::Binary {
            operator: Arc::from(test),
            left: value.clone(),
            right: Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Constant {
                    value: const_value,
                    written_to_register: false,
                },
                value.ty.clone(),
                compare.evidence.clone(),
            )),
        },
        compare.ty.clone(),
        compare.evidence.clone(),
    ))
}
