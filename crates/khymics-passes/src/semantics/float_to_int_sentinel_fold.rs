//! Port of `Khymics.Decompiler/Semantics/FloatToIntSentinelFold.cs`.
//!
//! il2cpp 浮点 → 整数转换在 ARM 上的 +Inf 哨兵，一般形。
//! `il2cpp_codegen_cast_double_to_int<T>` 内联之后，clang 常把用到转换结果的纯运算 F 提进两臂，并在常数那一臂上算掉：
//! `x == +Inf ? F(INT_MIN) : F((int)x)`。整个选择就是 F((int)x) 那一臂。
//! 判据：条件是 `x == 特殊值` / `x != 特殊值`；转换臂里至少一处是对 x 的浮点 → 整数转换，转换的操作数与 x 只差取整 / 浮点加宽；
//! 把每一处换成该宽度的最小值后，转换臂按 IEEE / C# 的运算语义算得出常数，并与常数臂逐位相同。算不出就不收。
//! 返回转换臂本身，不做替换。
//!
//! FLOAT ORDER: every f32/f64 op below mirrors C# operand order and width conversions.

use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk, Signedness,
    TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::float_to_int_sentinel::FloatToIntSentinel;
use super::semantic_constants::SemanticConstants;

type Resolve<'a> = &'a dyn Fn(&Arc<SemanticExpression>) -> Arc<SemanticExpression>;

pub struct FloatToIntSentinelFold;

struct Scan<'a> {
    compared: Option<Arc<SemanticExpression>>,
    resolve: Resolve<'a>,
    occurrences: i32,
}

/// 算出来的位：整数取低 `Width` 位；浮点是 `Width` 位的 IEEE 位型。
#[derive(Clone, Copy)]
struct Bits {
    raw: u64,
    width: i32,
    real: bool,
}

impl Bits {
    fn integer_u(raw: u64, width: i32) -> Self {
        Self {
            raw: low(raw, width),
            width,
            real: false,
        }
    }

    fn integer(raw: i64, width: i32) -> Self {
        Self::integer_u(raw as u64, width)
    }

    fn floating(value: f64, width: i32) -> Self {
        if width == 32 {
            Self {
                raw: (value as f32).to_bits() as u64,
                width: 32,
                real: true,
            }
        } else {
            Self {
                raw: value.to_bits(),
                width: 64,
                real: true,
            }
        }
    }

    fn number(&self) -> f64 {
        if self.width == 32 {
            f32::from_bits(self.raw as u32) as f64
        } else {
            f64::from_bits(self.raw)
        }
    }

    fn signed(&self) -> i64 {
        signed_at(self.raw, self.width)
    }
}

fn low(raw: u64, width: i32) -> u64 {
    if width >= 64 {
        raw
    } else if width <= 0 {
        0
    } else {
        raw & ((1u64 << width) - 1)
    }
}

fn signed_at(raw: u64, width: i32) -> i64 {
    if width >= 64 {
        raw as i64
    } else {
        ((raw << (64 - width)) as i64) >> (64 - width)
    }
}

impl FloatToIntSentinelFold {
    /// `ssa.select` / `cselect` 形的入口；`resolve` 把局部换成它的定义（缺省不换）。
    pub fn try_fold_select(
        expression: &SemanticExpression,
        resolve: Option<Resolve<'_>>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "ssa.select" | "cselect") || arguments.len() != 3 {
            return None;
        }
        Self::try_fold(
            &Arc::new(arguments[0].clone()),
            &Arc::new(arguments[1].clone()),
            &Arc::new(arguments[2].clone()),
            resolve,
        )
    }

    pub fn try_fold(
        condition: &Arc<SemanticExpression>,
        when_true: &Arc<SemanticExpression>,
        when_false: &Arc<SemanticExpression>,
        resolve: Option<Resolve<'_>>,
    ) -> Option<Arc<SemanticExpression>> {
        let identity = |e: &Arc<SemanticExpression>| e.clone();
        let resolve: Resolve<'_> = resolve.unwrap_or(&identity);
        let (compared, equal) = Self::try_special_compare(condition, resolve)?;

        let (constant, converted) = if equal {
            (when_true, when_false)
        } else {
            (when_false, when_true)
        };
        let expected = Self::evaluate(
            constant,
            &mut Scan {
                compared: None,
                resolve,
                occurrences: 0,
            },
            0,
        )?;

        let core_compared = Self::core(&compared, resolve);
        let mut scan = Scan {
            compared: Some(core_compared.clone()),
            resolve,
            occurrences: 0,
        };
        if let Some(actual) = Self::evaluate(converted, &mut scan, 0)
            && scan.occurrences > 0
            && Self::same_bits(&actual, &expected)
        {
            return Some(converted.clone());
        }

        // LLVM 可以把 i32 的 fptosi 放宽成 64 位的转换（越界的结果本就是 poison），哨兵臂仍是 32 位的 INT_MIN：
        // 转换臂就是那次转换本身、它的 64 位只来自寄存器（符号未定）时，按 32 位的哨兵比。
        if Self::conversion_width(converted, &core_compared, resolve) == Some(64)
            && matches!(
                &resolve(converted).ty,
                TypeConstraint::Integer {
                    signedness: Signedness::Unknown,
                    ..
                }
            )
            && Self::same_bits(&Bits::integer(i32::MIN as i64, 32), &expected)
        {
            Some(converted.clone())
        } else {
            None
        }
    }

    /// `x == S` / `x != S` / `!(…)`，或 NZCV 上的 `eq` / `ne`（标志来自浮点比较）；S 是 IEEE 特殊值。
    /// `equal` 为 true 时条件成立那一臂是常数臂。
    fn try_special_compare(
        condition: &Arc<SemanticExpression>,
        resolve: Resolve<'_>,
    ) -> Option<(Arc<SemanticExpression>, bool)> {
        let mut equal = true;
        let mut current = resolve(condition);
        while matches!(&current.kind, SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "!")
        {
            equal = !equal;
            let negated = match &current.kind {
                SemanticExpressionKind::Unary { operand, .. } => operand.clone(),
                _ => unreachable!(),
            };
            current = resolve(&negated);
        }

        let (left, right) = match &current.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "==" | "eq" | "ceq" | "!=" | "ne") => {
                equal ^= matches!(operator.as_ref(), "!=" | "ne");
                (left.clone(), right.clone())
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "arm64.condition.eq" | "arm64.condition.ne")
                && arguments.len() == 1 =>
            {
                let (operands_left, operands_right) =
                    Self::float_compare(&resolve(&Arc::new(arguments[0].clone())))?;
                equal ^= name.as_ref() == "arm64.condition.ne";
                (operands_left, operands_right)
            }
            _ => return None,
        };

        if FloatToIntSentinel::is_ieee754_special(&resolve(&right)) {
            Some((left, equal))
        } else if FloatToIntSentinel::is_ieee754_special(&resolve(&left)) {
            Some((right, equal))
        } else {
            None
        }
    }

    fn float_compare(
        flags: &Arc<SemanticExpression>,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        match &flags.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(
                operator.as_ref(),
                "compare.f" | "arm64.fcmp" | "ssa.floatcompare"
            ) =>
            {
                Some((left.clone(), right.clone()))
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "compare.f" | "arm64.fcmp" | "ssa.floatcompare"
            ) && arguments.len() == 2 =>
            {
                Some((
                    Arc::new(arguments[0].clone()),
                    Arc::new(arguments[1].clone()),
                ))
            }
            _ => None,
        }
    }

    fn evaluate(
        expression: &Arc<SemanticExpression>,
        scan: &mut Scan<'_>,
        depth: i32,
    ) -> Option<Bits> {
        if depth > 24 {
            return None;
        }
        if let Some(compared) = &scan.compared
            && let Some(width) = Self::conversion_width(expression, compared, scan.resolve)
        {
            scan.occurrences += 1;
            return Some(Bits::integer(
                if width >= 64 {
                    i64::MIN
                } else {
                    i32::MIN as i64
                },
                width,
            ));
        }

        match &expression.kind {
            SemanticExpressionKind::Constant { .. } => Self::constant(expression),
            SemanticExpressionKind::Unary { .. } => Self::unary(expression, scan, depth),
            SemanticExpressionKind::Binary { .. } => Self::binary(expression, scan, depth),
            SemanticExpressionKind::Call { .. } => Self::min_max(expression, scan, depth),
            // 标量读广播立即数（movi / dup）读到的就是那个立即数；宽度对不上时 SameBits 不认。
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "arm64.lane_splat" | "arm64.dup")
                && arguments.len() == 1 =>
            {
                Self::evaluate(&Arc::new(arguments[0].clone()), scan, depth + 1)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ssa.select" | "cselect") && arguments.len() == 3 => {
                let truth = Self::evaluate(&Arc::new(arguments[0].clone()), scan, depth + 1)?;
                if truth.real {
                    return None;
                }
                let arm = if truth.raw != 0 {
                    &arguments[1]
                } else {
                    &arguments[2]
                };
                Self::evaluate(&Arc::new(arm.clone()), scan, depth + 1)
            }
            _ => {
                let resolved = (scan.resolve)(expression);
                if Arc::ptr_eq(&resolved, expression) {
                    None
                } else {
                    Self::evaluate(&resolved, scan, depth + 1)
                }
            }
        }
    }

    fn constant(expression: &Arc<SemanticExpression>) -> Option<Bits> {
        let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
            return None;
        };
        let real_width = Self::float_width(&expression.ty);
        match value {
            ConstValue::F32(single) => {
                Some(Bits::floating(*single as f64, real_width.unwrap_or(32)))
            }
            ConstValue::F64(number) => Some(Bits::floating(*number, real_width.unwrap_or(64))),
            ConstValue::Bool(flag) => Some(Bits {
                raw: if *flag { 1 } else { 0 },
                width: 1,
                real: false,
            }),
            ConstValue::Char(_) => None,
            _ => {
                let numeric = SemanticConstants::try_int64_value(value)?;
                match real_width {
                    // 浮点类型上的整数立即数是 fmov 搬进来的位型。
                    Some(width) => Some(Bits {
                        raw: low(numeric as u64, width),
                        width,
                        real: true,
                    }),
                    None => Some(Bits::integer(
                        numeric,
                        Self::integer_width(&expression.ty)
                            .unwrap_or_else(|| Self::raw_width(value)),
                    )),
                }
            }
        }
    }

    fn raw_width(value: &ConstValue) -> i32 {
        match value {
            ConstValue::I64(_) | ConstValue::U64(_) => 64,
            ConstValue::I32(_) | ConstValue::U32(_) => 32,
            ConstValue::I16(_) | ConstValue::U16(_) => 16,
            _ => 8,
        }
    }

    fn unary(
        expression: &Arc<SemanticExpression>,
        scan: &mut Scan<'_>,
        depth: i32,
    ) -> Option<Bits> {
        let SemanticExpressionKind::Unary { operator, operand } = &expression.kind else {
            return None;
        };
        let operand_value = Self::evaluate(operand, scan, depth + 1)?;
        let to_real = Self::float_width(&expression.ty);
        let to_integer = Self::integer_width(&expression.ty);
        let typed_from =
            Self::integer_width(&operand.ty).filter(|typed| *typed <= operand_value.width);
        let from = typed_from.unwrap_or(operand_value.width);
        match operator.as_ref() {
            "float_convert" | "int_convert" | "uint_convert" | "cast" => Self::convert(
                &operand_value,
                &operand.ty,
                to_real,
                to_integer,
                operator.as_ref() == "uint_convert",
            ),
            "sign_extend" if !operand_value.real => {
                let wide = to_integer?;
                Some(Bits::integer(signed_at(operand_value.raw, from), wide))
            }
            "zero_extend" if !operand_value.real => {
                let wide = to_integer?;
                Some(Bits::integer_u(low(operand_value.raw, from), wide))
            }
            "truncate" if !operand_value.real => {
                let narrow = to_integer?;
                Some(Bits::integer_u(operand_value.raw, narrow))
            }
            "-" if operand_value.real => {
                Some(Bits::floating(-operand_value.number(), operand_value.width))
            }
            "-" => Some(Bits::integer_u(
                0u64.wrapping_sub(operand_value.raw),
                to_integer.unwrap_or(operand_value.width),
            )),
            "~" if !operand_value.real => Some(Bits::integer_u(
                !operand_value.raw,
                to_integer.unwrap_or(operand_value.width),
            )),
            _ => None,
        }
    }

    fn convert(
        operand: &Bits,
        from: &TypeConstraint,
        to_real: Option<i32>,
        to_integer: Option<i32>,
        unsigned_source: bool,
    ) -> Option<Bits> {
        if let Some(real) = to_real {
            if operand.real {
                return Some(Bits::floating(operand.number(), real));
            }
            // 整数 → 浮点直接舍入到目标宽度（long → float 不经 double，免得二次舍入）。
            let unsigned = unsigned_source || Self::is_unsigned(from);
            let bits = if real == 32 {
                let f = if unsigned {
                    operand.raw as f32
                } else {
                    operand.signed() as f32
                };
                Bits {
                    raw: f.to_bits() as u64,
                    width: 32,
                    real: true,
                }
            } else {
                let d = if unsigned {
                    operand.raw as f64
                } else {
                    operand.signed() as f64
                };
                Bits {
                    raw: d.to_bits(),
                    width: 64,
                    real: true,
                }
            };
            return Some(bits);
        }

        let integer = to_integer?;
        if !operand.real {
            return Some(Bits::integer_u(
                if Self::is_unsigned(from) {
                    operand.raw
                } else {
                    operand.signed() as u64
                },
                integer,
            ));
        }

        // 常数浮点转整数（不是被比较的那个值）：只认有限、落在目标范围里的值，越界的结果各平台不一。
        let whole = operand.number().trunc();
        let bound = (1i64 << (integer - 1).min(62)) as f64;
        if !whole.is_finite() || whole < -bound || whole >= bound {
            return None;
        }
        Some(Bits::integer(whole as i64, integer))
    }

    fn binary(
        expression: &Arc<SemanticExpression>,
        scan: &mut Scan<'_>,
        depth: i32,
    ) -> Option<Bits> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        let left_value = Self::evaluate(left, scan, depth + 1)?;
        let right_value = Self::evaluate(right, scan, depth + 1)?;

        if matches!(operator.as_ref(), "+f" | "-f" | "*f" | "/f") {
            return (left_value.real && right_value.real).then(|| {
                Self::floating_op(
                    operator,
                    &left_value,
                    &right_value,
                    Self::float_width(&expression.ty)
                        .unwrap_or_else(|| left_value.width.max(right_value.width)),
                )
            });
        }

        if left_value.real || right_value.real {
            return None;
        }

        if matches!(operator.as_ref(), "==" | "!=" | "<" | "<=" | ">" | ">=") {
            let order = Self::order(&left_value, &left.ty, &right_value, &right.ty)?;
            let result = match operator.as_ref() {
                "==" => order == 0,
                "!=" => order != 0,
                "<" => order < 0,
                "<=" => order <= 0,
                ">" => order > 0,
                _ => order >= 0,
            };
            return Some(Bits {
                raw: if result { 1 } else { 0 },
                width: 1,
                real: false,
            });
        }

        let width = Self::integer_width(&expression.ty)
            .filter(|typed| *typed > 1)
            .unwrap_or_else(|| left_value.width.max(right_value.width));
        let shift = (right_value.raw & if width <= 32 { 31 } else { 63 }) as u32;
        match operator.as_ref() {
            "+" => Some(Bits::integer_u(
                left_value.raw.wrapping_add(right_value.raw),
                width,
            )),
            "-" => Some(Bits::integer_u(
                left_value.raw.wrapping_sub(right_value.raw),
                width,
            )),
            "*" => Some(Bits::integer_u(
                left_value.raw.wrapping_mul(right_value.raw),
                width,
            )),
            "&" => Some(Bits::integer_u(left_value.raw & right_value.raw, width)),
            "|" => Some(Bits::integer_u(left_value.raw | right_value.raw, width)),
            "^" => Some(Bits::integer_u(left_value.raw ^ right_value.raw, width)),
            "<<" => Some(Bits::integer_u(left_value.raw << shift, width)),
            ">>" => Some(Bits::integer_u(
                (signed_at(left_value.raw, width) >> shift) as u64,
                width,
            )),
            ">>u" => Some(Bits::integer_u(low(left_value.raw, width) >> shift, width)),
            "/" | "%" => {
                let dividend = signed_at(left_value.raw, width);
                let divisor = signed_at(right_value.raw, width);
                // 除零、MinValue / -1 在 C# 里抛异常，机器上不抛：两边不是同一个值。
                if divisor == 0
                    || (divisor == -1 && dividend == signed_at(1u64 << (width - 1), width))
                {
                    return None;
                }
                Some(Bits::integer(
                    if operator.as_ref() == "/" {
                        dividend / divisor
                    } else {
                        dividend % divisor
                    },
                    width,
                ))
            }
            "/u" | "%u" => {
                let dividend = low(left_value.raw, width);
                let divisor = low(right_value.raw, width);
                if divisor == 0 {
                    return None;
                }
                Some(Bits::integer_u(
                    if operator.as_ref() == "/u" {
                        dividend / divisor
                    } else {
                        dividend % divisor
                    },
                    width,
                ))
            }
            _ => None,
        }
    }

    fn floating_op(operator: &str, left: &Bits, right: &Bits, width: i32) -> Bits {
        if width == 32 {
            let a = left.number() as f32;
            let b = right.number() as f32;
            let single = match operator {
                "+f" => a + b,
                "-f" => a - b,
                "*f" => a * b,
                _ => a / b,
            };
            Bits {
                raw: single.to_bits() as u64,
                width: 32,
                real: true,
            }
        } else {
            let (x, y) = (left.number(), right.number());
            let number = match operator {
                "+f" => x + y,
                "-f" => x - y,
                "*f" => x * y,
                _ => x / y,
            };
            Bits {
                raw: number.to_bits(),
                width: 64,
                real: true,
            }
        }
    }

    /// `Math` / `MathF` / `Mathf` 的 `Max` / `Min`；别的调用语义未知，不算。
    fn min_max(
        expression: &Arc<SemanticExpression>,
        scan: &mut Scan<'_>,
        depth: i32,
    ) -> Option<Bits> {
        let SemanticExpressionKind::Call {
            receiver,
            arguments,
            method,
            ..
        } = &expression.kind
        else {
            return None;
        };
        let method = method.as_ref()?;
        if receiver.is_some() || arguments.len() != 2 {
            return None;
        }
        if !matches!(method.name.as_ref(), "Max" | "Min")
            || !Self::is_math_owner(&method.declaring_type)
        {
            return None;
        }
        let a = Self::evaluate(&Arc::new(arguments[0].clone()), scan, depth + 1)?;
        let b = Self::evaluate(&Arc::new(arguments[1].clone()), scan, depth + 1)?;
        let is_max = method.name.as_ref() == "Max";

        if a.real && b.real {
            if a.number().is_nan() || b.number().is_nan() {
                return None;
            }
            let value = if is_max {
                a.number().max(b.number())
            } else {
                a.number().min(b.number())
            };
            return Some(Bits::floating(
                value,
                Self::float_width(&expression.ty).unwrap_or_else(|| a.width.max(b.width)),
            ));
        }

        if a.real || b.real {
            return None;
        }
        let order = Self::order(&a, &arguments[0].ty, &b, &arguments[1].ty)?;
        let width = Self::integer_width(&expression.ty).unwrap_or_else(|| a.width.max(b.width));
        let (picked, picked_type) = if (is_max && order >= 0) || (!is_max && order <= 0) {
            (a, &arguments[0].ty)
        } else {
            (b, &arguments[1].ty)
        };
        Some(Bits::integer_u(
            if Self::is_unsigned(picked_type) {
                picked.raw
            } else {
                picked.signed() as u64
            },
            width,
        ))
    }

    /// 整数比较的次序：符号性取自操作数类型；两边都没标、而有符号 / 无符号比出来不一样时不认。
    fn order(
        left: &Bits,
        left_type: &TypeConstraint,
        right: &Bits,
        right_type: &TypeConstraint,
    ) -> Option<i32> {
        let signed = left.signed().cmp(&right.signed());
        let unsigned = left.raw.cmp(&right.raw);
        let mut kinds: Vec<Signedness> = Vec::new();
        for kind in [Self::sign(left_type), Self::sign(right_type)] {
            if kind != Signedness::Unknown && !kinds.contains(&kind) {
                kinds.push(kind);
            }
        }
        let to_i32 = |ordering: std::cmp::Ordering| match ordering {
            std::cmp::Ordering::Less => -1,
            std::cmp::Ordering::Equal => 0,
            std::cmp::Ordering::Greater => 1,
        };
        match kinds.as_slice() {
            [Signedness::Signed] => Some(to_i32(signed)),
            [Signedness::Unsigned] => Some(to_i32(unsigned)),
            _ if signed == unsigned => Some(to_i32(signed)),
            _ => None,
        }
    }

    fn sign(ty: &TypeConstraint) -> Signedness {
        match ty {
            TypeConstraint::Integer { signedness, .. } => *signedness,
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { signedness, .. } => *signedness,
                _ => Signedness::Unknown,
            },
            _ => Signedness::Unknown,
        }
    }

    /// 这里是不是一次对被比较值的浮点 → 整数转换：`fcvtzs` 形的 `float_convert` / `cast`，
    /// 或带取整的 `fcvtms / fcvtps / fcvtns / fcvtas`。返回结果的整数宽度。
    fn conversion_width(
        expression: &Arc<SemanticExpression>,
        compared: &Arc<SemanticExpression>,
        resolve: Resolve<'_>,
    ) -> Option<i32> {
        let current = resolve(expression);
        let width = Self::integer_width(&current.ty)?;
        if width < 8 {
            return None;
        }
        match &current.kind {
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(operator.as_ref(), "float_convert" | "int_convert" | "cast")
                    && (Self::float_width(&operand.ty).is_some()
                        || Self::float_width(&resolve(operand).ty).is_some()) =>
            {
                Self::same_core(operand, compared, resolve).then_some(width)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "arm64.fcvtzs" | "arm64.fcvtms" | "arm64.fcvtps" | "arm64.fcvtns" | "arm64.fcvtas"
            ) && arguments.len() == 1 =>
            {
                Self::same_core(&Arc::new(arguments[0].clone()), compared, resolve).then_some(width)
            }
            _ => None,
        }
    }

    fn same_core(
        operand: &Arc<SemanticExpression>,
        compared: &Arc<SemanticExpression>,
        resolve: Resolve<'_>,
    ) -> bool {
        let core = Self::core(operand, resolve);
        Self::same(&core, compared) || Self::same(&resolve(&core), &resolve(compared))
    }

    /// 同一个值：只认没有调用 / 分配的纯表达式。比较的值常是一整棵算式，比较那一份和转换那一份证据不同，按树比。
    fn same(left: &Arc<SemanticExpression>, right: &Arc<SemanticExpression>) -> bool {
        (FloatToIntSentinel::same_value(left, right) || Self::same_tree(left, right))
            && SemanticExpressionWalk::all(Some(left))
                .iter()
                .all(|node| match &node.kind {
                    SemanticExpressionKind::Constant { .. }
                    | SemanticExpressionKind::Local { .. }
                    | SemanticExpressionKind::Parameter { .. }
                    | SemanticExpressionKind::Field { .. }
                    | SemanticExpressionKind::ArrayElement { .. }
                    | SemanticExpressionKind::Unary { .. }
                    | SemanticExpressionKind::Binary { .. } => true,
                    SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                        name.starts_with("arm64.")
                    }
                    _ => false,
                })
    }

    fn same_tree(left: &Arc<SemanticExpression>, right: &Arc<SemanticExpression>) -> bool {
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
                SemanticExpressionKind::Constant { value: a, .. },
                SemanticExpressionKind::Constant { value: b, .. },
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
                        (Some(a), Some(b)) => Self::same_tree(a, b),
                        _ => false,
                    }
            }
            (
                SemanticExpressionKind::Binary {
                    operator: oa,
                    left: la,
                    right: ra,
                },
                SemanticExpressionKind::Binary {
                    operator: ob,
                    left: lb,
                    right: rb,
                },
            ) => oa == ob && Self::same_tree(la, lb) && Self::same_tree(ra, rb),
            (
                SemanticExpressionKind::Unary {
                    operator: oa,
                    operand: pa,
                },
                SemanticExpressionKind::Unary {
                    operator: ob,
                    operand: pb,
                },
            ) => {
                oa == ob
                    && Self::float_width(&left.ty) == Self::float_width(&right.ty)
                    && Self::integer_width(&left.ty) == Self::integer_width(&right.ty)
                    && Self::same_tree(pa, pb)
            }
            (
                SemanticExpressionKind::ArrayElement {
                    array: aa,
                    index: ia,
                    second: sa,
                    ..
                },
                SemanticExpressionKind::ArrayElement {
                    array: ab,
                    index: ib,
                    second: sb,
                    ..
                },
            ) => {
                Self::same_tree(aa, ab)
                    && Self::same_tree(ia, ib)
                    && match (sa, sb) {
                        (None, None) => true,
                        (Some(a), Some(b)) => Self::same_tree(a, b),
                        _ => false,
                    }
            }
            (
                SemanticExpressionKind::RuntimeIntrinsic {
                    name: na,
                    arguments: aa,
                    ..
                },
                SemanticExpressionKind::RuntimeIntrinsic {
                    name: nb,
                    arguments: ab,
                    ..
                },
            ) => {
                na == nb
                    && aa.len() == ab.len()
                    && aa
                        .iter()
                        .zip(ab.iter())
                        .all(|(a, b)| Self::same_tree(&Arc::new(a.clone()), &Arc::new(b.clone())))
            }
            _ => false,
        }
    }

    /// 剥掉取整（`frint*` / `Math.Floor` 一类）与浮点加宽：它们都不改变「是不是 ±Inf」。
    fn core(expression: &Arc<SemanticExpression>, resolve: Resolve<'_>) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        for _guard in 0..8 {
            let resolved = resolve(&current);
            let inner: Option<Arc<SemanticExpression>> = match &resolved.kind {
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(
                    name.as_ref(),
                    "arm64.frintm"
                        | "arm64.frintp"
                        | "arm64.frintn"
                        | "arm64.frinta"
                        | "arm64.frintz"
                        | "arm64.frintx"
                        | "arm64.frinti"
                ) && arguments.len() == 1 =>
                {
                    Some(Arc::new(arguments[0].clone()))
                }
                SemanticExpressionKind::Call {
                    receiver: None,
                    arguments,
                    method: Some(method),
                    ..
                } if arguments.len() == 1
                    && matches!(
                        method.name.as_ref(),
                        "Floor" | "Ceiling" | "Ceil" | "Round" | "Truncate"
                    )
                    && Self::is_math_owner(&method.declaring_type) =>
                {
                    Some(Arc::new(arguments[0].clone()))
                }
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(operator.as_ref(), "float_convert" | "cast") =>
                {
                    let to = Self::float_width(&resolved.ty);
                    let source = Self::float_width(&operand.ty)
                        .or_else(|| Self::float_width(&resolve(operand).ty));
                    match (to, source) {
                        (Some(to_width), Some(source_width)) if to_width >= source_width => {
                            Some(operand.clone())
                        }
                        _ => None,
                    }
                }
                _ => None,
            };
            let Some(inner) = inner else {
                return current;
            };
            current = inner;
        }
        current
    }

    fn is_math_owner(owner: &TypeKey) -> bool {
        (owner.namespace.as_ref() == "System" && matches!(owner.name.as_ref(), "Math" | "MathF"))
            || (owner.namespace.as_ref() == "UnityEngine" && owner.name.as_ref() == "Mathf")
    }

    fn same_bits(actual: &Bits, expected: &Bits) -> bool {
        if actual.real && expected.real {
            return if actual.width == expected.width {
                actual.raw == expected.raw
            } else {
                Bits::floating(expected.number(), actual.width).raw == actual.raw
                    && Bits::floating(actual.number(), expected.width).raw == expected.raw
            };
        }

        // 整数常数对浮点臂比位型；对整数臂比低位。高出转换臂宽度的位只许是零扩展或符号扩展。
        !expected.real
            && Self::fits(expected, actual.width)
            && low(expected.raw, actual.width) == low(actual.raw, actual.width)
    }

    fn fits(value: &Bits, width: i32) -> bool {
        if value.width <= width {
            return true;
        }
        let high = value.raw >> width;
        let ones = if value.width >= 64 {
            u64::MAX >> width
        } else {
            (1u64 << (value.width - width)) - 1
        };
        high == 0 || (high == ones && ((value.raw >> (width - 1)) & 1) == 1)
    }

    fn integer_width(ty: &TypeConstraint) -> Option<i32> {
        match ty {
            TypeConstraint::Integer { width, .. } if *width > 0 && *width <= 64 => Some(*width),
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } => Some(*width),
                _ => None,
            },
            TypeConstraint::ManagedValue { ty, .. } if ty.namespace.as_ref() == "System" => {
                match ty.name.as_ref() {
                    "SByte" | "Byte" => Some(8),
                    "Int16" | "UInt16" => Some(16),
                    "Int32" | "UInt32" => Some(32),
                    "Int64" | "UInt64" => Some(64),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn float_width(ty: &TypeConstraint) -> Option<i32> {
        match ty {
            TypeConstraint::Float { width: 32 | 64, .. } => match ty {
                TypeConstraint::Float { width, .. } => Some(*width),
                _ => unreachable!(),
            },
            TypeConstraint::ManagedValue { ty, .. } if ty.namespace.as_ref() == "System" => {
                match ty.name.as_ref() {
                    "Single" => Some(32),
                    "Double" => Some(64),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn is_unsigned(ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::Integer {
                signedness: Signedness::Unsigned,
                ..
            } => true,
            TypeConstraint::Enum { underlying, .. } => {
                matches!(
                    underlying.as_ref(),
                    TypeConstraint::Integer {
                        signedness: Signedness::Unsigned,
                        ..
                    }
                )
            }
            TypeConstraint::ManagedValue { ty, .. } => {
                ty.namespace.as_ref() == "System"
                    && matches!(ty.name.as_ref(), "Byte" | "UInt16" | "UInt32" | "UInt64")
            }
            _ => false,
        }
    }
}
