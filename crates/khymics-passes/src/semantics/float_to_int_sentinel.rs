//! Port of `Khymics.Decompiler/Semantics/FloatToIntSentinel.cs`.
//!
//! ARM 把 double/float 转 int32 时，特殊值写成
//! `bits == Inf/NaN ? INT_MIN : (int)x`。C# 里就是 `(int)x`。
//!
//! 比较常数是 IEEE 754 的位型，不是十进制字面量：实测常见
//! `+Inf = 0x7FF0000000000000`（9218868437227405312），也可能是 qNaN
//! 或 float32 的对应编码。INT_MIN 同样会以有符号 / 无符号、32 / 64 位装箱出现。
//!
//! NOTE(port): `out SemanticExpression value` maps to the returned
//! `Option<Arc<SemanticExpression>>` (`Some` = C# `true` + value).

use std::sync::Arc;

use khymics_core::ir::{ConstValue, SemanticExpression, SemanticExpressionKind};

pub struct FloatToIntSentinel;

impl FloatToIntSentinel {
    pub const PLUS_INFINITY_BITS: u64 = 0x7FF0_0000_0000_0000;
    pub const QUIET_NAN_BITS: u64 = 0x7FF8_0000_0000_0000;
    pub const UNSIGNED_INT_MIN: u64 = 2_147_483_648;

    pub fn try_unwrap(
        condition: &SemanticExpression,
        when_true: &Arc<SemanticExpression>,
        when_false: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "==" | "eq" | "ceq") {
            return None;
        }

        let compared = if Self::is_ieee754_special(right) {
            left.clone()
        } else if Self::is_ieee754_special(left) {
            right.clone()
        } else {
            return None;
        };

        if !Self::is_int_min_sentinel(when_true) {
            return None;
        }

        let converted = Self::peel_conversion(when_false);
        if Self::same_value(&compared, &converted) || Self::same_value(&compared, when_false) {
            return Some(compared);
        }

        // clang 把 `(int)Math.Floor(x)` 的 floor + 转换合成一条 fcvtms(x)，哨兵比较的却是 Math.Floor(x)：
        // 假臂 fcvtms(x) 与被比较的 Floor(x) / frintm(x) 是同一个值。结果仍按被比较的那个值写 `(int)Math.Floor(x)`。
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &converted.kind
        else {
            return None;
        };
        if arguments.len() != 1 {
            return None;
        }
        let kind = Self::rounding_of(name)?;
        let operand = Self::is_rounding(&compared, kind)?;
        if Self::same_value(&operand, &arguments[0]) {
            Some(compared)
        } else {
            None
        }
    }

    fn rounding_of(intrinsic: &str) -> Option<&'static str> {
        match intrinsic {
            "arm64.fcvtms" => Some("Floor"),
            "arm64.fcvtps" => Some("Ceiling"),
            "arm64.fcvtns" | "arm64.fcvtas" => Some("Round"),
            _ => None,
        }
    }

    /// `Math.Floor(x)`（调用形）或 `arm64.frintm(x)`（指令形）。
    fn is_rounding(
        expression: &Arc<SemanticExpression>,
        kind: &str,
    ) -> Option<Arc<SemanticExpression>> {
        match &expression.kind {
            SemanticExpressionKind::Call {
                method,
                display_name,
                receiver,
                arguments,
                ..
            } if receiver.is_none() && arguments.len() == 1 => {
                let name = method
                    .as_ref()
                    .map(|m| m.name.as_ref())
                    .unwrap_or(display_name.as_ref());
                if name == kind {
                    Some(Arc::new(arguments[0].clone()))
                } else {
                    None
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if arguments.len() == 1 => {
                let matches = match kind {
                    "Floor" => name.as_ref() == "arm64.frintm",
                    "Ceiling" => name.as_ref() == "arm64.frintp",
                    _ => matches!(name.as_ref(), "arm64.frintn" | "arm64.frinta"),
                };
                if matches {
                    Some(Arc::new(arguments[0].clone()))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// fcvtzs 的假臂可能是 `float_convert` / `int_convert` / 隐式转换，内核都是被比较的那个值。
    fn peel_conversion(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        match &expression.kind {
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(
                    operator.as_ref(),
                    "float_convert"
                        | "int_convert"
                        | "uint_convert"
                        | "truncate"
                        | "sign_extend"
                        | "zero_extend"
                        | "cast"
                ) =>
            {
                Self::peel_conversion(operand)
            }
            SemanticExpressionKind::Call {
                display_name,
                arguments,
                ..
            } if matches!(display_name.as_ref(), "op_Implicit" | "op_Explicit")
                && arguments.len() == 1 =>
            {
                Self::peel_conversion(&Arc::new(arguments[0].clone()))
            }
            _ => expression.clone(),
        }
    }

    pub fn is_select(expression: &SemanticExpression) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() != "ssa.select" || arguments.len() != 3 {
            return None;
        }
        // Rust IR stores intrinsic arguments by value; `try_unwrap` takes the
        // two arms as `Arc` (C# references), so wrap clones for the call.
        Self::try_unwrap(
            &arguments[0],
            &Arc::new(arguments[1].clone()),
            &Arc::new(arguments[2].clone()),
        )
    }

    pub fn is_ieee754_special(expression: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Constant { value: raw, .. } = &expression.kind else {
            return false;
        };
        // 物化后的 +Inf / NaN 经常已经是 float/double，不再是整数位型。
        match raw {
            ConstValue::F64(real) if real.is_infinite() || real.is_nan() => return true,
            ConstValue::F32(single) if single.is_infinite() || single.is_nan() => return true,
            _ => {}
        }
        Self::try_unsigned_bits(raw).is_some_and(|bits| Self::is_ieee754_special_bits(bits))
    }

    pub fn is_integer_bits(expression: &SemanticExpression, bits: u64) -> bool {
        let SemanticExpressionKind::Constant { value: raw, .. } = &expression.kind else {
            return false;
        };
        Self::try_unsigned_bits(raw) == Some(bits)
    }

    pub fn is_int_min_sentinel(expression: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Constant { value: raw, .. } = &expression.kind else {
            return false;
        };
        // fcsel 有时把 INT_MIN 物化成 float/double，不是整数补码。
        match raw {
            ConstValue::F64(real) if *real == -2_147_483_648.0 => return true,
            ConstValue::F32(single) if *single == -2_147_483_648.0f32 => return true,
            _ => {}
        }
        Self::try_unsigned_bits(raw).is_some_and(Self::is_int_min_bits)
    }

    /// IEEE 754 特殊值：指数位全 1（Inf / NaN）。64 位按 double 判；
    /// 高 32 位为 0 时再按 float32 判——fcvtzs 的哨兵两种宽度都会出现。
    pub fn is_ieee754_special_bits(bits: u64) -> bool {
        (bits & 0x7FF0_0000_0000_0000) == 0x7FF0_0000_0000_0000
            || (bits >> 32) == 0 && (bits & 0x7F80_0000) == 0x7F80_0000
    }

    pub fn is_int_min_bits(bits: u64) -> bool {
        // int.MinValue 的符号扩展，以及 fcvtzs 到 64 位时的 long.MinValue。
        bits == 0x8000_0000_0000_0000
            || ((bits as u32) == 0x8000_0000 && matches!(bits >> 32, 0 | 0xFFFF_FFFF))
    }

    fn try_unsigned_bits(raw: &ConstValue) -> Option<u64> {
        match raw {
            ConstValue::U64(v) => Some(*v),
            ConstValue::I64(v) => Some(*v as u64),
            ConstValue::U32(v) => Some(*v as u64),
            ConstValue::I32(v) => Some((*v as u32) as u64),
            ConstValue::U16(v) => Some(*v as u64),
            ConstValue::I16(v) => Some((*v as u16) as u64),
            ConstValue::U8(v) => Some(*v as u64),
            ConstValue::I8(v) => Some((*v as u8) as u64),
            _ => None,
        }
    }

    pub fn same_value(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        if left == right {
            return true;
        }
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
                    key: ak,
                    receiver: ar,
                    is_static: as_,
                },
                SemanticExpressionKind::Field {
                    key: bk,
                    receiver: br,
                    is_static: bs,
                },
            ) => {
                // 同一字段在 compare 和 convert 上各出现一次时 Evidence 不同，
                // 按声明和接收者认，不按整条记录。
                ak == bk && as_ == bs && Self::same_receiver(ar.as_deref(), br.as_deref())
            }
            _ => false,
        }
    }

    fn same_receiver(
        left: Option<&SemanticExpression>,
        right: Option<&SemanticExpression>,
    ) -> bool {
        match (left, right) {
            (None, None) => true,
            (Some(a), Some(b)) => Self::same_value(a, b),
            _ => false,
        }
    }
}
