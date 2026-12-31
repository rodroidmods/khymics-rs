//! Port of `Khymics.Decompiler/Semantics/SemanticConstants.cs`.
//!
//! 语义层立即数。ARM 负位移常被装箱成 `ulong`（`sp-16` 变成
//! `18446744073709551600`），`Convert.ToInt64` 会溢出；按补码读回才是位移。

use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, Signedness, TypeConstraint,
};

pub struct SemanticConstants;

impl SemanticConstants {
    pub fn try_int64(expression: &SemanticExpression) -> Option<i64> {
        let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
            return None;
        };
        Self::try_int64_value(value)
    }

    /// 纯编译期常量整数表达式求值。不改写 IR，只给访存位移解析与重定位使用。
    pub fn try_constant_int64(expression: &SemanticExpression) -> Option<i64> {
        Self::try_constant_int64_depth(expression, 0)
    }

    fn try_constant_int64_depth(expression: &SemanticExpression, depth: i32) -> Option<i64> {
        if depth > 6 {
            return None;
        }
        if let Some(value) = Self::try_int64(expression) {
            return Some(value);
        }
        match &expression.kind {
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(
                    operator.as_ref(),
                    "cast" | "zero_extend" | "sign_extend" | "truncate"
                ) && !matches!(expression.ty, TypeConstraint::Float { .. })
                    && !matches!(operand.ty, TypeConstraint::Float { .. }) =>
            {
                let inner = Self::try_constant_int64_depth(operand, depth + 1)?;
                if let TypeConstraint::Integer {
                    width, signedness, ..
                } = &expression.ty
                    && *width > 0
                    && *width < 64
                {
                    let sign_extend = operator.as_ref() == "sign_extend"
                        || (operator.as_ref() == "cast" && *signedness == Signedness::Signed);
                    Some(Self::low_bits(inner, *width, sign_extend))
                } else {
                    Some(inner)
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                let left_value = Self::try_constant_int64_depth(left, depth + 1)?;
                let right_value = Self::try_constant_int64_depth(right, depth + 1)?;
                match operator.as_ref() {
                    "+" | "add" => Some(left_value.wrapping_add(right_value)),
                    "-" | "sub" => Some(left_value.wrapping_sub(right_value)),
                    "*" | "mul" => Some(left_value.wrapping_mul(right_value)),
                    "<<" | "shl" if (0..64).contains(&right_value) => {
                        Some(left_value.wrapping_shl(right_value as u32))
                    }
                    ">>" | "asr" if (0..64).contains(&right_value) => {
                        Some(left_value >> (right_value as u32))
                    }
                    ">>u" | "lsr" if (0..64).contains(&right_value) => {
                        Some(((left_value as u64) >> (right_value as u32)) as i64)
                    }
                    "&" | "and" => Some(left_value & right_value),
                    "|" | "or" => Some(left_value | right_value),
                    "^" | "xor" => Some(left_value ^ right_value),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// NOTE(port): C# 的 `object` 分支收成 `ConstValue`（core 的封闭替代）。
    pub fn try_int64_value(raw: &ConstValue) -> Option<i64> {
        match raw {
            ConstValue::I64(v) => Some(*v),
            ConstValue::U64(v) => Some(*v as i64),
            ConstValue::I32(v) => Some(*v as i64),
            ConstValue::U32(v) => Some(*v as i64),
            ConstValue::I16(v) => Some(*v as i64),
            ConstValue::U16(v) => Some(*v as i64),
            ConstValue::I8(v) => Some(*v as i64),
            ConstValue::U8(v) => Some(*v as i64),
            ConstValue::Char(v) => Some(*v as i64),
            // 指针被误定成 float 时，位移会落成 32f。整数值才当立即数。
            ConstValue::F32(v)
                if v.is_finite()
                    && v.fract() == 0.0
                    && *v >= i64::MIN as f32
                    && *v <= i64::MAX as f32 =>
            {
                Some(*v as i64)
            }
            ConstValue::F64(v)
                if v.is_finite()
                    && v.fract() == 0.0
                    && *v >= i64::MIN as f64
                    && *v <= i64::MAX as f64 =>
            {
                Some(*v as i64)
            }
            _ => None,
        }
    }

    /// 取低 `width` 位。宽度 64 就是原值。
    pub fn low_bits(raw: i64, width: i32, sign_extend: bool) -> i64 {
        if width >= 64 {
            return raw;
        }
        if width <= 0 {
            return 0;
        }
        let mask = (1u64 << width) - 1;
        let bits = (raw as u64) & mask;
        if sign_extend && (bits & (1u64 << (width - 1))) != 0 {
            return (bits | !mask) as i64;
        }
        bits as i64
    }
}
