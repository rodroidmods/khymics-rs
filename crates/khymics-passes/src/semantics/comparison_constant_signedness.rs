//! Port of `Khymics.Decompiler/Semantics/ComparisonConstantSignedness.cs`.

use std::cell::Cell;
use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap, SemanticMethod,
    Signedness, TypeConstraint,
};

use super::object_header_load::try_i64;

/// 比较里的 32 位整数常量按另一侧的类型读：另一侧是 32 位带符号整数（或底层带符号的枚举）时，位型 ≥ 2^31 的常量是负数；
/// 另一侧是 32 位无符号整数时，负常量是它的无符号读法。降层把 `mov w9, #imm` 的位型一律按无符号读（`4022033640`），
/// 判等时条件码说不出有无符号，要等选择子定了型才知道。不改的话 `int == 3303439849` 在 C# 里恒假（提升成 long 比）；
/// 结构化按值域求判定树时，这个 case 与按带符号读的大小比较（条件码折叠已按 lt / le / gt / ge 改成负数）对不上，被当不可达整段删掉
/// （TextCore TextGenerator.ValidateHtmlTag：AddSpriteAsset、SearchForSpriteByHashCode 等几支从输出里消失）。
/// 只看两侧类型与常量的位型，与具体方法无关。
pub struct ComparisonConstantSignedness;

impl ComparisonConstantSignedness {
    pub fn apply(method: SemanticMethod) -> SemanticMethod {
        let changed = Cell::new(false);
        let result =
            SemanticExpressionMap::map_method(&method, &|expression: Arc<SemanticExpression>| {
                let SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } = &expression.kind
                else {
                    return expression;
                };
                if !matches!(operator.as_ref(), "==" | "!=" | "<" | "<=" | ">" | ">=") {
                    return expression;
                }
                let new_left = reread(left, right);
                let new_right = reread(right, left);
                if Arc::ptr_eq(&new_left, left) && Arc::ptr_eq(&new_right, right) {
                    return expression;
                }
                changed.set(true);
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: operator.clone(),
                        left: new_left,
                        right: new_right,
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            });
        if changed.get() { result } else { method }
    }
}

fn reread(
    expression: &Arc<SemanticExpression>,
    other: &SemanticExpression,
) -> Arc<SemanticExpression> {
    let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
        return expression.clone();
    };
    if matches!(value, ConstValue::Null | ConstValue::Undef) {
        return expression.clone();
    }
    if !matches!(
        expression.ty,
        TypeConstraint::Integer { .. } | TypeConstraint::Unknown { .. }
    ) {
        return expression.clone();
    }
    let Some(raw) = try_i64(expression) else {
        return expression.clone();
    };
    if !matches!(width(&expression.ty), 32 | 0) {
        return expression.clone();
    }
    let evidence = expression.evidence.clone();
    let signed_ty = |signedness| TypeConstraint::Integer {
        width: 32,
        signedness,
        evidence: evidence.clone(),
        is_character: false,
        is_zero_literal: false,
    };
    let other_signedness = match &other.ty {
        TypeConstraint::Integer {
            width: 32,
            signedness,
            ..
        } => Some(*signedness),
        TypeConstraint::Enum { underlying, .. } => match &**underlying {
            TypeConstraint::Integer {
                width: 32,
                signedness,
                ..
            } => Some(*signedness),
            _ => None,
        },
        _ => None,
    };
    match other_signedness {
        Some(Signedness::Signed) if (0x8000_0000_i64..=0xFFFF_FFFF_i64).contains(&raw) => {
            Arc::new(SemanticExpression::constant(
                ConstValue::I64(raw as i32 as i64),
                signed_ty(Signedness::Signed),
                evidence,
            ))
        }
        Some(Signedness::Unsigned) if raw < 0 && raw >= i32::MIN as i64 => {
            Arc::new(SemanticExpression::constant(
                ConstValue::I64((raw as i32) as u32 as i64),
                signed_ty(Signedness::Unsigned),
                evidence,
            ))
        }
        _ => expression.clone(),
    }
}

fn width(ty: &TypeConstraint) -> i32 {
    match ty {
        TypeConstraint::Integer { width, .. } => *width,
        _ => 0,
    }
}
