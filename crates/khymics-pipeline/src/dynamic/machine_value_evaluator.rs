//! Port of `Khymics.Decompiler/Dynamic/MachineValueEvaluator.cs` (741 lines).
//!
//! 纯整数/位级求值器：条件码判定、算术与逻辑运算、移位与扩展、
//! `Piece`/`Subpiece` 拼接、`Compare`/`Select`，以及 NZCV 标志计算。
//! 输入修饰符（`OperandModifier` 的移位/符号扩展）在此统一应用到第二个
//! 输入，未建模的文本修饰符（操作数文本中的 `, lsl ` 等）直接拒绝，
//! 与 C# 的 `HasUnmodeledModifier` 一致。
//!
//! C# 的 `Try*` + `out` 参数形态在 Rust 侧映射为 `Option<T>` 返回值：
//! `TryConditionCode` → [`MachineValueEvaluator::try_condition_code`] 返回
//! `Option<bool>`（`None` 对应 C# 返回 `false` 且 `taken` 未定义），
//! `TryEvaluate` → [`MachineValueEvaluator::try_evaluate`]、
//! `TryEvaluateFlags` → [`MachineValueEvaluator::try_evaluate_flags`] 均返回
//! `Option<EvaluatedValue>`。`EvaluatedValue.Create` 的掩码语义（宽度非法
//! 时 C# 抛 `ArgumentOutOfRangeException`）映射为 `panic!`。
//!
//! NOTE(port): 本文件不直接调用 Unicorn 等原生执行引擎——它只是纯求值
//! 函数，C# 侧同样如此；执行引擎接缝在兄弟文件
//! `differential_probe_runner` / `cached_probe_runner`（探针执行后端），
//! 其签名由那些文件定义，本文件无外部接缝。

use khymics_core::ir::{MachineOpcode, MachineOperation, OperandModifier, OperandShiftKind};

/// C# `internal readonly record struct EvaluatedValue(ulong Bits, int Width,
/// string Expression)`。
///
/// 位置构造 [`EvaluatedValue::new`] 与 C# 记录结构体一致（不掩码）；
/// [`EvaluatedValue::create`] 对应 C# `Create`（先掩码再构造）。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EvaluatedValue {
    pub bits: u64,
    pub width: i32,
    pub expression: String,
}

impl EvaluatedValue {
    /// C# 位置参数构造（不做掩码，与记录结构体默认构造一致）。
    pub fn new(bits: u64, width: i32, expression: impl Into<String>) -> Self {
        Self {
            bits,
            width,
            expression: expression.into(),
        }
    }

    /// C# `IsSupportedWidth`：`width is > 0 and <= 64`。
    pub fn is_supported_width(width: i32) -> bool {
        width > 0 && width <= 64
    }

    /// C# `Create(bits, width, expression)`：`new(bits & Mask(width), width, expression)`。
    /// 宽度非法时与 C# 一样经 [`EvaluatedValue::mask`] 抛错（Rust 侧为 `panic!`）。
    pub fn create(bits: u64, width: i32, expression: impl Into<String>) -> Self {
        Self {
            bits: bits & Self::mask(width),
            width,
            expression: expression.into(),
        }
    }

    /// C# `Mask(width)`：64 位返回全位掩码，其余返回 `(1UL << width) - 1`；
    /// 非法宽度抛 `ArgumentOutOfRangeException(nameof(width))`。
    pub fn mask(width: i32) -> u64 {
        match width {
            64 => u64::MAX,
            1..=63 => (1u64 << width) - 1,
            _ => panic!("ArgumentOutOfRangeException: width = {width}"),
        }
    }

    /// C# `SignedValue` 属性：按自身宽度做符号扩展后还原为 `long`。
    pub fn signed_value(&self) -> i64 {
        if self.width == 64 {
            return self.bits as i64;
        }

        let sign = 1u64 << (self.width - 1);
        (self.bits ^ sign).wrapping_sub(sign) as i64
    }
}

/// C# `internal static class MachineValueEvaluator`。
pub struct MachineValueEvaluator;

fn attribute<'a>(operation: &'a MachineOperation, key: &str) -> Option<&'a str> {
    operation.attributes.get(key).map(|value| value.as_ref())
}

fn attribute_or<'a>(operation: &'a MachineOperation, key: &str, fallback: &'a str) -> &'a str {
    attribute(operation, key).unwrap_or(fallback)
}

/// C# `int.TryParse`（默认 `NumberStyles.Integer`）：允许首尾空白与前导符号。
fn parse_i32(text: &str) -> Option<i32> {
    text.trim().parse::<i32>().ok()
}

/// C# `ulong.TryParse`（`NumberStyles.Integer`）。
fn parse_u64(text: &str) -> Option<u64> {
    text.trim().parse::<u64>().ok()
}

/// C# `MachineOpcode` 的 `ToString()` 拼写（PascalCase）。
pub(crate) fn machine_opcode_name(opcode: MachineOpcode) -> &'static str {
    match opcode {
        MachineOpcode::Nop => "Nop",
        MachineOpcode::Copy => "Copy",
        MachineOpcode::Add => "Add",
        MachineOpcode::Subtract => "Subtract",
        MachineOpcode::Multiply => "Multiply",
        MachineOpcode::SignedDivide => "SignedDivide",
        MachineOpcode::UnsignedDivide => "UnsignedDivide",
        MachineOpcode::And => "And",
        MachineOpcode::Or => "Or",
        MachineOpcode::Xor => "Xor",
        MachineOpcode::ShiftLeft => "ShiftLeft",
        MachineOpcode::LogicalShiftRight => "LogicalShiftRight",
        MachineOpcode::ArithmeticShiftRight => "ArithmeticShiftRight",
        MachineOpcode::SignExtend => "SignExtend",
        MachineOpcode::ZeroExtend => "ZeroExtend",
        MachineOpcode::Truncate => "Truncate",
        MachineOpcode::BitCast => "BitCast",
        MachineOpcode::Piece => "Piece",
        MachineOpcode::Subpiece => "Subpiece",
        MachineOpcode::FloatAdd => "FloatAdd",
        MachineOpcode::FloatSubtract => "FloatSubtract",
        MachineOpcode::FloatNegate => "FloatNegate",
        MachineOpcode::FloatMultiply => "FloatMultiply",
        MachineOpcode::FloatDivide => "FloatDivide",
        MachineOpcode::FloatCompare => "FloatCompare",
        MachineOpcode::FloatConvert => "FloatConvert",
        MachineOpcode::Compare => "Compare",
        MachineOpcode::Select => "Select",
        MachineOpcode::Address => "Address",
        MachineOpcode::Load => "Load",
        MachineOpcode::Store => "Store",
        MachineOpcode::Call => "Call",
        MachineOpcode::TailCall => "TailCall",
        MachineOpcode::Return => "Return",
        MachineOpcode::Branch => "Branch",
        MachineOpcode::ConditionalBranch => "ConditionalBranch",
        MachineOpcode::IndirectBranch => "IndirectBranch",
        MachineOpcode::Phi => "Phi",
        MachineOpcode::Opaque => "Opaque",
    }
}

impl MachineValueEvaluator {
    /// C# `TryConditionCode(condition, nzcv, out taken)`。
    /// 返回 `None` 对应 C# 返回 `false`（未知条件码）；`Some(taken)` 对应成功。
    pub fn try_condition_code(condition: &str, nzcv: u64) -> Option<bool> {
        let negative = (nzcv & 8) != 0;
        let zero = (nzcv & 4) != 0;
        let carry = (nzcv & 2) != 0;
        let overflow = (nzcv & 1) != 0;
        let normalized = condition.to_lowercase();
        let taken = match normalized.as_str() {
            "eq" => zero,
            "ne" => !zero,
            "cs" | "hs" => carry,
            "cc" | "lo" => !carry,
            "mi" => negative,
            "pl" => !negative,
            "vs" => overflow,
            "vc" => !overflow,
            "hi" => carry && !zero,
            "ls" => !carry || zero,
            "ge" => negative == overflow,
            "lt" => negative != overflow,
            "gt" => !zero && negative == overflow,
            "le" => zero || negative != overflow,
            "al" => true,
            "nv" => false,
            _ => return None,
        };
        Some(taken)
    }

    /// C# `TryEvaluate(operation, inputs, outputWidth, out result)`。
    pub fn try_evaluate(
        operation: &MachineOperation,
        inputs: &[EvaluatedValue],
        output_width: i32,
    ) -> Option<EvaluatedValue> {
        if !EvaluatedValue::is_supported_width(output_width)
            || inputs
                .iter()
                .any(|input| !EvaluatedValue::is_supported_width(input.width))
        {
            return None;
        }

        let inputs = Self::try_apply_input_modifiers(operation, inputs)?;
        let mnemonic = attribute_or(operation, "mnemonic", "");

        if operation.opcode == MachineOpcode::Copy && !inputs.is_empty() {
            return Some(EvaluatedValue::create(
                inputs[0].bits,
                output_width,
                inputs[0].expression.clone(),
            ));
        }

        if matches!(
            operation.opcode,
            MachineOpcode::Add | MachineOpcode::Address
        ) {
            return Self::binary(&inputs, output_width, "+", |left, right| {
                left.wrapping_add(right)
            });
        }

        if operation.opcode == MachineOpcode::Subtract {
            if matches!(mnemonic, "msub" | "smsubl" | "umsubl") {
                if inputs.len() < 3 {
                    return None;
                }

                let product = match mnemonic {
                    "smsubl" => inputs[0]
                        .signed_value()
                        .wrapping_mul(inputs[1].signed_value())
                        as u64,
                    "umsubl" => (inputs[0].bits & 0xFFFF_FFFF) * (inputs[1].bits & 0xFFFF_FFFF),
                    _ => inputs[0].bits.wrapping_mul(inputs[1].bits),
                };
                return Some(EvaluatedValue::create(
                    inputs[2].bits.wrapping_sub(product),
                    output_width,
                    format!(
                        "({}-({}*{}))",
                        inputs[2].expression, inputs[0].expression, inputs[1].expression
                    ),
                ));
            }

            if matches!(mnemonic, "mneg" | "smnegl" | "umnegl") {
                if inputs.len() < 2 {
                    return None;
                }

                let product = match mnemonic {
                    "smnegl" => inputs[0]
                        .signed_value()
                        .wrapping_mul(inputs[1].signed_value())
                        as u64,
                    "umnegl" => (inputs[0].bits & 0xFFFF_FFFF) * (inputs[1].bits & 0xFFFF_FFFF),
                    _ => inputs[0].bits.wrapping_mul(inputs[1].bits),
                };
                return Some(EvaluatedValue::create(
                    0u64.wrapping_sub(product),
                    output_width,
                    format!("(-({}*{}))", inputs[0].expression, inputs[1].expression),
                ));
            }

            return Self::binary(&inputs, output_width, "-", |left, right| {
                left.wrapping_sub(right)
            });
        }

        if operation.opcode == MachineOpcode::Multiply {
            if matches!(mnemonic, "madd" | "smaddl" | "umaddl") {
                if inputs.len() < 3 {
                    return None;
                }

                let product = match mnemonic {
                    "smaddl" => inputs[0]
                        .signed_value()
                        .wrapping_mul(inputs[1].signed_value())
                        as u64,
                    "umaddl" => (inputs[0].bits & 0xFFFF_FFFF) * (inputs[1].bits & 0xFFFF_FFFF),
                    _ => inputs[0].bits.wrapping_mul(inputs[1].bits),
                };
                return Some(EvaluatedValue::create(
                    inputs[2].bits.wrapping_add(product),
                    output_width,
                    format!(
                        "({}+({}*{}))",
                        inputs[2].expression, inputs[0].expression, inputs[1].expression
                    ),
                ));
            }

            if matches!(mnemonic, "smull" | "umull") {
                if inputs.len() < 2 {
                    return None;
                }

                let product = if mnemonic == "smull" {
                    inputs[0]
                        .signed_value()
                        .wrapping_mul(inputs[1].signed_value()) as u64
                } else {
                    (inputs[0].bits & 0xFFFF_FFFF) * (inputs[1].bits & 0xFFFF_FFFF)
                };
                return Some(EvaluatedValue::create(
                    product,
                    output_width,
                    format!("({}*{})", inputs[0].expression, inputs[1].expression),
                ));
            }

            return Self::binary(&inputs, output_width, "*", |left, right| {
                left.wrapping_mul(right)
            });
        }

        if operation.opcode == MachineOpcode::FloatNegate {
            if inputs.is_empty() || !matches!(output_width, 16 | 32 | 64) {
                return None;
            }

            let sign_bit = 1u64 << (output_width - 1);
            return Some(EvaluatedValue::create(
                inputs[0].bits ^ sign_bit,
                output_width,
                format!("fneg({})", inputs[0].expression),
            ));
        }

        if operation.opcode == MachineOpcode::And {
            return Self::logical(operation, &inputs, output_width, "&", |left, right| {
                left & right
            });
        }

        if operation.opcode == MachineOpcode::Or {
            return Self::logical(operation, &inputs, output_width, "|", |left, right| {
                left | right
            });
        }

        if operation.opcode == MachineOpcode::Xor {
            return Self::logical(operation, &inputs, output_width, "^", |left, right| {
                left ^ right
            });
        }

        if matches!(
            operation.opcode,
            MachineOpcode::SignedDivide | MachineOpcode::UnsignedDivide
        ) {
            if inputs.len() < 2 {
                return None;
            }

            let signed_left = inputs[0].signed_value();
            let signed_right = inputs[1].signed_value();
            let value = if operation.opcode == MachineOpcode::SignedDivide {
                if signed_right == 0 {
                    0
                } else if signed_left == i64::MIN && signed_right == -1 {
                    i64::MIN as u64
                } else {
                    (signed_left / signed_right) as u64
                }
            } else if inputs[1].bits == 0 {
                0
            } else {
                inputs[0].bits / inputs[1].bits
            };
            return Some(EvaluatedValue::create(
                value,
                output_width,
                format!("({}/{})", inputs[0].expression, inputs[1].expression),
            ));
        }

        if matches!(
            operation.opcode,
            MachineOpcode::ShiftLeft
                | MachineOpcode::LogicalShiftRight
                | MachineOpcode::ArithmeticShiftRight
        ) {
            return Self::shift(operation.opcode, &inputs, output_width);
        }

        if matches!(
            operation.opcode,
            MachineOpcode::SignExtend
                | MachineOpcode::ZeroExtend
                | MachineOpcode::Truncate
                | MachineOpcode::BitCast
        ) {
            if inputs.is_empty() {
                return None;
            }

            let source_width = match mnemonic {
                "sxtb" | "uxtb" => 8,
                "sxth" | "uxth" => 16,
                "sxtw" | "uxtw" => 32,
                _ => inputs[0].width,
            };
            let bits = if operation.opcode == MachineOpcode::SignExtend {
                let source_mask = EvaluatedValue::mask(source_width);
                let raw = inputs[0].bits & source_mask;
                if source_width == 64 {
                    raw
                } else {
                    let sign = 1u64 << (source_width - 1);
                    (raw ^ sign).wrapping_sub(sign) as u64
                }
            } else if operation.opcode == MachineOpcode::ZeroExtend {
                inputs[0].bits & EvaluatedValue::mask(source_width)
            } else {
                inputs[0].bits
            };

            let name = machine_opcode_name(operation.opcode).to_lowercase();
            return Some(EvaluatedValue::create(
                bits,
                output_width,
                format!("{name}{output_width}({})", inputs[0].expression),
            ));
        }

        if operation.opcode == MachineOpcode::Piece && inputs.len() >= 2 {
            if attribute_or(operation, "vector-insert", "").eq_ignore_ascii_case("true") {
                return None;
            }

            if attribute_or(operation, "preserve-other-bits", "").eq_ignore_ascii_case("true")
                && let Some(offset) = attribute(operation, "insert-offset").and_then(parse_i32)
                && offset >= 0
            {
                let insert_width = attribute(operation, "insert-width")
                    .and_then(parse_i32)
                    .unwrap_or(16);
                if insert_width <= 0
                    || insert_width > 64
                    || (offset as i64) + (insert_width as i64) > 64
                {
                    return None;
                }

                let mask = if insert_width >= 64 {
                    u64::MAX
                } else {
                    ((1u64 << insert_width) - 1) << offset
                };
                return Some(EvaluatedValue::create(
                    (inputs[0].bits & !mask) | (inputs[1].bits & mask),
                    output_width,
                    format!("movk({},{})", inputs[0].expression, inputs[1].expression),
                ));
            }

            if inputs[1].width >= 64 || inputs[0].width + inputs[1].width > 64 {
                return None;
            }

            return Some(EvaluatedValue::create(
                (inputs[0].bits << inputs[1].width) | inputs[1].bits,
                output_width,
                format!("piece({},{})", inputs[0].expression, inputs[1].expression),
            ));
        }

        if operation.opcode == MachineOpcode::Subpiece && inputs.len() >= 2 {
            if inputs[1].bits >= 8 {
                return None;
            }

            let shift = (inputs[1].bits as i32) * 8;
            return Some(EvaluatedValue::create(
                inputs[0].bits >> shift,
                output_width,
                format!("subpiece({},{})", inputs[0].expression, inputs[1].bits),
            ));
        }

        if operation.opcode == MachineOpcode::Compare {
            return Self::compare(operation, &inputs);
        }

        if operation.opcode == MachineOpcode::Select && inputs.len() >= 3 {
            let holds;
            if let Some(condition) = attribute(operation, "condition")
                && !condition.trim().is_empty()
            {
                holds = Self::try_condition_code(condition, inputs[0].bits)?;
            } else {
                holds = inputs[0].bits != 0;
            }

            let selected = if holds { &inputs[1] } else { &inputs[2] };
            let mut bits = selected.bits;
            let transform_key = if holds {
                "true-transform"
            } else {
                "false-transform"
            };
            if let Some(transform) = attribute(operation, transform_key) {
                bits = match transform {
                    "inc" | "increment" => bits.wrapping_add(1),
                    "inv" | "invert" => !bits,
                    "neg" | "negate" => 0u64.wrapping_sub(bits),
                    _ => bits,
                };
            }

            return Some(EvaluatedValue::create(
                bits,
                output_width,
                format!(
                    "select({},{},{})",
                    inputs[0].expression, inputs[1].expression, inputs[2].expression
                ),
            ));
        }

        None
    }

    /// C# `TryEvaluateFlags(operation, inputs, out result)`。
    pub fn try_evaluate_flags(
        operation: &MachineOperation,
        inputs: &[EvaluatedValue],
    ) -> Option<EvaluatedValue> {
        if inputs
            .iter()
            .any(|input| !EvaluatedValue::is_supported_width(input.width))
        {
            return None;
        }

        let inputs = Self::try_apply_input_modifiers(operation, inputs)?;
        let comparison = match operation.opcode {
            MachineOpcode::Add => "add",
            MachineOpcode::Subtract => "subtract",
            MachineOpcode::And => "and",
            _ => attribute_or(operation, "comparison-operation", "subtract"),
        };
        if attribute_or(operation, "invert-rhs", "false") == "true" && inputs.len() >= 2 {
            let mut adjusted = inputs.clone();
            adjusted[1] = EvaluatedValue::create(
                !inputs[1].bits,
                inputs[1].width,
                format!("~{}", inputs[1].expression),
            );
            return Self::compute_flags(&adjusted, comparison);
        }

        Self::compute_flags(&inputs, comparison)
    }

    fn binary(
        inputs: &[EvaluatedValue],
        width: i32,
        symbol: &str,
        operation: impl Fn(u64, u64) -> u64,
    ) -> Option<EvaluatedValue> {
        if inputs.len() < 2 {
            return None;
        }

        Some(EvaluatedValue::create(
            operation(inputs[0].bits, inputs[1].bits),
            width,
            format!(
                "({}{}{})",
                inputs[0].expression, symbol, inputs[1].expression
            ),
        ))
    }

    fn logical(
        machine: &MachineOperation,
        inputs: &[EvaluatedValue],
        width: i32,
        symbol: &str,
        operation: impl Fn(u64, u64) -> u64,
    ) -> Option<EvaluatedValue> {
        if inputs.len() < 2 {
            return None;
        }

        let invert = attribute_or(machine, "invert-rhs", "false") == "true";
        let right = if invert {
            (!inputs[1].bits) & EvaluatedValue::mask(inputs[1].width)
        } else {
            inputs[1].bits
        };
        let right_expression = if invert {
            format!("~{}", inputs[1].expression)
        } else {
            inputs[1].expression.clone()
        };
        Some(EvaluatedValue::create(
            operation(inputs[0].bits, right),
            width,
            format!("({}{}{})", inputs[0].expression, symbol, right_expression),
        ))
    }

    fn shift(
        opcode: MachineOpcode,
        inputs: &[EvaluatedValue],
        width: i32,
    ) -> Option<EvaluatedValue> {
        if inputs.len() < 2 {
            return None;
        }

        let amount = (inputs[1].bits % (inputs[0].width as u64)) as i32;
        let value = match opcode {
            MachineOpcode::ShiftLeft => inputs[0].bits << amount,
            MachineOpcode::LogicalShiftRight => inputs[0].bits >> amount,
            _ => (inputs[0].signed_value() >> amount) as u64,
        };
        let symbol = if opcode == MachineOpcode::ShiftLeft {
            "<<"
        } else {
            ">>"
        };
        Some(EvaluatedValue::create(
            value,
            width,
            format!(
                "({}{}{})",
                inputs[0].expression, symbol, inputs[1].expression
            ),
        ))
    }

    fn compare(operation: &MachineOperation, inputs: &[EvaluatedValue]) -> Option<EvaluatedValue> {
        let comparison = attribute_or(operation, "comparison-operation", "subtract");
        if let Some(nzcv_immediate) = attribute(operation, "nzcv-immediate").and_then(parse_u64) {
            if inputs.len() < 3 {
                return None;
            }
            let condition = attribute(operation, "condition")?;
            if !Self::try_condition_code(condition, inputs[0].bits)? {
                return Some(EvaluatedValue::create(
                    nzcv_immediate & 0xF,
                    4,
                    format!("ccmp_imm({condition},0x{:x})", nzcv_immediate & 0xF),
                ));
            }

            return Self::compute_flags(&[inputs[1].clone(), inputs[2].clone()], comparison);
        }

        Self::compute_flags(inputs, comparison)
    }

    fn compute_flags(inputs: &[EvaluatedValue], comparison: &str) -> Option<EvaluatedValue> {
        if inputs.len() < 2 {
            return None;
        }

        let width = inputs[0].width;
        let mask = EvaluatedValue::mask(width);
        let left = inputs[0].bits & mask;
        let right = inputs[1].bits & mask;
        let (arithmetic, carry, overflow);
        if comparison == "add" {
            arithmetic = left.wrapping_add(right) & mask;
            carry = if width == 64 {
                arithmetic < left
            } else {
                left.wrapping_add(right) > mask
            };
            let sign = 1u64 << (width - 1);
            overflow = (!(left ^ right) & (left ^ arithmetic) & sign) != 0;
        } else if comparison == "and" {
            arithmetic = left & right;
            carry = false;
            overflow = false;
        } else {
            arithmetic = left.wrapping_sub(right) & mask;
            carry = left >= right;
            let sign = 1u64 << (width - 1);
            overflow = ((left ^ right) & (left ^ arithmetic) & sign) != 0;
        }

        let negative = (arithmetic & (1u64 << (width - 1))) != 0;
        let zero = arithmetic == 0;
        let nzcv = (if negative { 8 } else { 0 })
            | (if zero { 4 } else { 0 })
            | (if carry { 2 } else { 0 })
            | (if overflow { 1 } else { 0 });
        Some(EvaluatedValue::create(
            nzcv,
            4,
            format!(
                "nzcv({comparison},{},{})",
                inputs[0].expression, inputs[1].expression
            ),
        ))
    }

    fn try_apply_input_modifiers(
        operation: &MachineOperation,
        inputs: &[EvaluatedValue],
    ) -> Option<Vec<EvaluatedValue>> {
        let modifier = operation.input_modifier;
        if !modifier.is_none() {
            if inputs.len() < 2 {
                return None;
            }
            let modified_second = Self::try_apply_modifier(&inputs[1], modifier)?;
            let mut adjusted = inputs.to_vec();
            adjusted[1] = modified_second;
            return Some(adjusted);
        }

        if Self::has_unmodeled_modifier(operation) {
            None
        } else {
            Some(inputs.to_vec())
        }
    }

    fn try_apply_modifier(
        input: &EvaluatedValue,
        modifier: OperandModifier,
    ) -> Option<EvaluatedValue> {
        let amount = modifier.amount;
        if amount < 0 || amount >= 64 {
            return None;
        }

        let width = input.width;
        let bits = match modifier.kind {
            OperandShiftKind::None => return Some(input.clone()),
            OperandShiftKind::Lsl => input.bits << amount,
            OperandShiftKind::Lsr => input.bits >> amount,
            OperandShiftKind::Asr => (input.signed_value() >> amount) as u64,
            OperandShiftKind::Ror => {
                let rot = amount % width;
                if rot == 0 {
                    input.bits
                } else {
                    (input.bits >> rot) | (input.bits << (width - rot))
                }
            }
            OperandShiftKind::Uxtb => (input.bits & 0xFF) << amount,
            OperandShiftKind::Uxth => (input.bits & 0xFFFF) << amount,
            OperandShiftKind::Uxtw => (input.bits & 0xFFFF_FFFF) << amount,
            OperandShiftKind::Uxtx => input.bits << amount,
            OperandShiftKind::Sxtb => ((input.bits as u8 as i8) as i64 as u64) << amount,
            OperandShiftKind::Sxth => ((input.bits as u16 as i16) as i64 as u64) << amount,
            OperandShiftKind::Sxtw => ((input.bits as u32 as i32) as i64 as u64) << amount,
            OperandShiftKind::Sxtx => (input.signed_value() as u64) << amount,
        };

        let target_width = if matches!(
            modifier.kind,
            OperandShiftKind::Uxtb
                | OperandShiftKind::Uxth
                | OperandShiftKind::Uxtw
                | OperandShiftKind::Uxtx
                | OperandShiftKind::Sxtb
                | OperandShiftKind::Sxth
                | OperandShiftKind::Sxtw
                | OperandShiftKind::Sxtx
        ) {
            width.max(64)
        } else {
            width
        };
        Some(EvaluatedValue::create(
            bits,
            target_width,
            format!(
                "{}({},{})",
                shift_kind_name(modifier.kind),
                input.expression,
                amount
            ),
        ))
    }

    fn has_unmodeled_modifier(operation: &MachineOperation) -> bool {
        let Some(text) = attribute(operation, "operand-text") else {
            return false;
        };
        if matches!(operation.opcode, MachineOpcode::Load | MachineOpcode::Store)
            || attribute_or(operation, "family", "") == "move-wide"
        {
            return false;
        }

        let lowered = text.to_lowercase();
        lowered.contains(", lsl ")
            || lowered.contains(", lsr ")
            || lowered.contains(", asr ")
            || lowered.contains(", ror ")
            || lowered.contains(", uxt")
            || lowered.contains(", sxt")
    }
}

/// C# `OperandShiftKind.ToString().ToLowerInvariant()` 的拼写。
fn shift_kind_name(kind: OperandShiftKind) -> &'static str {
    match kind {
        OperandShiftKind::None => "none",
        OperandShiftKind::Lsl => "lsl",
        OperandShiftKind::Lsr => "lsr",
        OperandShiftKind::Asr => "asr",
        OperandShiftKind::Ror => "ror",
        OperandShiftKind::Sxtb => "sxtb",
        OperandShiftKind::Sxth => "sxth",
        OperandShiftKind::Sxtw => "sxtw",
        OperandShiftKind::Sxtx => "sxtx",
        OperandShiftKind::Uxtb => "uxtb",
        OperandShiftKind::Uxth => "uxth",
        OperandShiftKind::Uxtw => "uxtw",
        OperandShiftKind::Uxtx => "uxtx",
    }
}
