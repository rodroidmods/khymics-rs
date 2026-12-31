//! Port of `Khymics.Decompiler/Semantics/DivisibilityTestFolding.cs`.

use std::cell::Cell;
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap, SemanticMethod,
    Signedness, TypeConstraint,
};

use super::semantic_constants::SemanticConstants;

/// C# `{struct}Result`（`SemanticMethod Method, int Folded`）。
pub struct DivisibilityTestFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// 编译器把「能否被常数 d 整除」降成乘逆元再循环右移的一次无符号比较（Granlund–Montgomery）。
pub struct DivisibilityTestFolding;

impl DivisibilityTestFolding {
    pub fn apply(method: SemanticMethod) -> DivisibilityTestFoldingResult {
        let folded = Cell::new(0i32);
        let result =
            SemanticExpressionMap::map_method(&method, &|expression: Arc<SemanticExpression>| {
                match try_fold(&expression) {
                    Some(replaced) => {
                        folded.set(folded.get() + 1);
                        replaced
                    }
                    None => expression,
                }
            });
        let count = folded.get();
        DivisibilityTestFoldingResult {
            method: if count == 0 { method } else { result },
            folded: count,
        }
    }
}

fn try_fold(expression: &SemanticExpression) -> Option<Arc<SemanticExpression>> {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &expression.kind
    else {
        return None;
    };
    if !matches!(operator.as_ref(), "<" | "<=" | ">" | ">=") {
        return None;
    }
    // 统一成 ror(…) 在左、常数在右。
    let (rotated, bound, op): (Option<Arc<SemanticExpression>>, i64, std::sync::Arc<str>) =
        if let Some(right_value) = SemanticConstants::try_int64(right) {
            (Some(left.clone()), right_value, operator.clone())
        } else if let Some(left_value) = SemanticConstants::try_int64(left) {
            (Some(right.clone()), left_value, Arc::from(mirror(operator)))
        } else {
            (None, 0, operator.clone())
        };
    let (product, unsigned_width, rotation): (Arc<SemanticExpression>, i32, i64) =
        if let Some(rotated) = &rotated
            && let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &same_width(rotated).kind
            && name.as_ref() == "arm64.ror"
            && arguments.len() == 2
        {
            let _ = rotated;
            let (_rotated_value, rotated_width) = unsigned_operand(rotated, left, right)?;
            let rotation = SemanticConstants::try_int64(&arguments[1])?;
            if rotation <= 0 {
                return None;
            }
            (Arc::new(arguments[0].clone()), rotated_width, rotation)
        } else if let Some(rotated) = &rotated {
            let (value, width) = unsigned_operand(rotated, left, right)?;
            (value, width, 0)
        } else {
            return None;
        };

    let width = unsigned_width;
    if !(32..=64).contains(&width) || width % 8 != 0 && width != 32 && width != 64 {
        // C# only proceeds with the unsigned Integer width (32 or 64 by UnsignedOperand).
    }
    let modulus: u128 = 1u128 << width;
    let mask = modulus - 1;
    let mut limit = (bound as u64 as u128) & mask;
    // ≤ L 是「能整除」；< L 等于 ≤ L−1；> L / ≥ L 是它的否定。
    let divisible = match op.as_ref() {
        "<=" => true,
        "<" => {
            if limit == 0 {
                return None;
            }
            limit -= 1;
            true
        }
        ">" => false,
        _ => {
            if limit == 0 {
                return None;
            }
            limit -= 1;
            false
        }
    };
    if rotation >= width as i64 {
        return None;
    }
    let (operand, inverse, addend) = try_product(&product)?;
    let inv = (inverse as u64 as u128) & mask;
    let c = (addend as u64 as u128) & mask;
    if inv & 1 == 0 {
        return None;
    }
    let odd = inverse_odd(inv, width)?;
    if odd == 1 {
        return None;
    }
    let d = odd << (rotation as u32);
    if d >= modulus || limit * d >= modulus {
        return None;
    }
    let a = c * odd & mask;
    let half = modulus >> 1;
    let canonical = half / d * d;
    let unsigned_bound = limit == (modulus - 1) / d;
    let signed_bound = limit * d == canonical + (half - 1) / d * d;
    let (signed, shift): (bool, u128) = if unsigned_bound && a == 0 {
        (false, 0)
    } else if signed_bound {
        (true, (a + modulus - canonical) & mask)
    } else {
        return None;
    };

    let evidence = expression.evidence.clone();
    let ty = TypeConstraint::Integer {
        width,
        signedness: if signed {
            Signedness::Signed
        } else {
            Signedness::Unsigned
        },
        evidence: evidence.clone(),
        is_character: false,
        is_zero_literal: false,
    };
    // 无符号取模绝不能只改写操作数出现点 .Type（发射层查声明类型会擦除它）。
    let typed: Arc<SemanticExpression> = match &operand.ty {
        TypeConstraint::Integer {
            width: w,
            signedness,
            ..
        } if *w == width
            && *signedness
                == if signed {
                    Signedness::Signed
                } else {
                    Signedness::Unsigned
                } =>
        {
            operand.clone()
        }
        _ => {
            if matches!(operand.kind, SemanticExpressionKind::Constant { .. }) {
                Arc::new(SemanticExpression {
                    kind: operand.kind.clone(),
                    ty: ty.clone(),
                    evidence: operand.evidence.clone(),
                })
            } else {
                Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::Unary {
                        operator: Arc::from("cast"),
                        operand: operand.clone(),
                    },
                    ty.clone(),
                    evidence.clone(),
                ))
            }
        }
    };
    let typed = if shift != 0 {
        let negative = shift >= half;
        let magnitude = if negative { modulus - shift } else { shift };
        let shift_literal = int_literal(signed, width, magnitude);
        Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Binary {
                operator: Arc::from(if negative { "-" } else { "+" }),
                left: typed,
                right: Arc::new(SemanticExpression::constant(
                    shift_literal,
                    ty.clone(),
                    evidence.clone(),
                )),
            },
            ty.clone(),
            evidence.clone(),
        ))
    } else {
        typed
    };
    let remainder = Arc::new(SemanticExpression::new(
        SemanticExpressionKind::Binary {
            operator: Arc::from("%"),
            left: typed,
            right: Arc::new(SemanticExpression::constant(
                int_literal(signed, width, d),
                ty.clone(),
                evidence.clone(),
            )),
        },
        ty.clone(),
        evidence.clone(),
    ));
    Some(Arc::new(SemanticExpression::new(
        SemanticExpressionKind::Binary {
            operator: Arc::from(if divisible { "==" } else { "!=" }),
            left: remainder,
            right: Arc::new(SemanticExpression::constant(
                int_literal(signed, width, 0),
                ty.clone(),
                evidence.clone(),
            )),
        },
        expression.ty.clone(),
        evidence,
    )))
}

fn int_literal(signed: bool, width: i32, magnitude: u128) -> ConstValue {
    match (signed, width) {
        (true, 32) => ConstValue::I32(magnitude as u32 as i32),
        (true, _) => ConstValue::I64(magnitude as u64 as i64),
        (false, 32) => ConstValue::U32(magnitude as u32),
        _ => ConstValue::U64(magnitude as u64),
    }
}

/// 无符号比较才收：比较对象或常数界标成无符号整数（32/64），或外层同宽无符号转换。
/// 返回 `(peeled value, width)`；C# 的 `ReferenceEquals(value, compare.Left)` 以指针比较两端，
/// 这里用传入的 left/right Arc 指针同一性判断哪侧是 bound。
fn unsigned_operand(
    value: &Arc<SemanticExpression>,
    left: &Arc<SemanticExpression>,
    right: &Arc<SemanticExpression>,
) -> Option<(Arc<SemanticExpression>, i32)> {
    let bound: &SemanticExpression = if std::ptr::eq(value.as_ref(), left.as_ref()) {
        right
    } else {
        left
    };
    let peeled = same_width(value);
    if let TypeConstraint::Integer {
        width,
        signedness: Signedness::Unsigned,
        ..
    } = &value.ty
        && matches!(width, 32 | 64)
    {
        return Some((peeled, *width));
    }
    if let TypeConstraint::Integer {
        width: other_width,
        signedness: Signedness::Unsigned,
        ..
    } = &bound.ty
        && matches!(other_width, 32 | 64)
        && let TypeConstraint::Integer { width, .. } = &peeled.ty
        && width == other_width
    {
        return Some((peeled, *other_width));
    }
    None
}

/// 剥掉不改宽度的转换（`(uint)(n * inv)`）。
fn same_width(value: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
    let mut current = value.clone();
    loop {
        let SemanticExpressionKind::Unary { operator, operand } = &current.kind else {
            break;
        };
        if !matches!(
            operator.as_ref(),
            "cast" | "zero_extend" | "sign_extend" | "truncate" | "int_convert" | "uint_convert"
        ) {
            break;
        }
        let (
            TypeConstraint::Integer { width: from, .. },
            TypeConstraint::Integer { width: to, .. },
        ) = (&operand.ty, &current.ty)
        else {
            break;
        };
        if from != to {
            break;
        }
        current = operand.clone();
    }
    current
}

/// `n·inv + c`（加 0 时没有加法；乘、加两侧顺序不限；同宽转换透明）。
fn try_product(value: &Arc<SemanticExpression>) -> Option<(Arc<SemanticExpression>, i64, i64)> {
    let value = same_width(value);
    let mut product = value.clone();
    let mut addend = 0i64;
    if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &value.kind
        && operator.as_ref() == "+"
    {
        if let Some(v) = SemanticConstants::try_int64(right) {
            addend = v;
            product = left.clone();
        } else if let Some(v) = SemanticConstants::try_int64(left) {
            addend = v;
            product = right.clone();
        } else {
            return None;
        }
    }
    let product = same_width(&product);
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &product.kind
    else {
        return None;
    };
    if operator.as_ref() != "*" {
        return None;
    }
    if let Some(inverse) = SemanticConstants::try_int64(right) {
        Some((left.clone(), inverse, addend))
    } else if let Some(inverse) = SemanticConstants::try_int64(left) {
        Some((right.clone(), inverse, addend))
    } else {
        None
    }
}

/// 奇数在模 2^width 下的逆元（牛顿迭代，每步正确位数翻倍）。
fn inverse_odd(value: u128, width: i32) -> Option<u128> {
    let _mask = ((1u128 << width) - 1) as i128 as u128;
    let mask = (1u128 << width) - 1;
    let _ = mask;
    let modulus_mask: u128 = if width >= 128 {
        u128::MAX
    } else {
        (1u128 << width) - 1
    };
    let mut x = value;
    for _ in 0..7 {
        x = x.wrapping_mul(2u128.wrapping_sub(value.wrapping_mul(x))) & modulus_mask;
    }
    if value.wrapping_mul(x) & modulus_mask == 1 {
        Some(x)
    } else {
        None
    }
}

fn mirror(op: &str) -> &'static str {
    match op {
        "<" => ">",
        "<=" => ">=",
        ">" => "<",
        _ => "<=",
    }
}

#[allow(dead_code)]
fn _evidence_marker(_: &EvidenceSet) {}
