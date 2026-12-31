//! Port of `Khymics.Decompiler/Analysis/RegisterOperandModifier.cs`.
//!
//! ARM64 数据处理指令最后一个寄存器操作数上的修饰（ARM ARM C6，shifted / extended register 形式）：
//! `add xd, xn, xm, lsl #3` 是 `xn + (xm << 3)`，`add xd, xn, wm, sxtw #2` 是 `xn + (sext32(wm) << 2)`。
//! 提升层把修饰留在 operand-text 里，SSA 的 Inputs 只有两个裸寄存器；按 Inputs 直接算的趟（常量折叠、代数化简）
//! 必须先认出它，否则 `xm` 被当成没移位的值。立即数上的 `lsl #12` 已在提升时并进常数，不算。

use khymics_core::ir::{MachineOperation, OperandModifier, OperandShiftKind, SsaOperation};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum RegisterOperandModifierKind {
    ShiftLeft,
    ShiftRightLogical,
    ShiftRightArithmetic,
    RotateRight,
    SignExtend,
    ZeroExtend,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct RegisterOperandModifierValue {
    pub(crate) kind: RegisterOperandModifierKind,
    pub(crate) amount: i32,
    pub(crate) source_bits: i32,
}

impl Default for RegisterOperandModifierKind {
    fn default() -> Self {
        Self::ShiftLeft
    }
}

pub struct RegisterOperandModifier;

impl RegisterOperandModifier {
    /// 这条操作的第二源是不是带修饰的寄存器；`lsl #0` 不算修饰。优先读结构化 `SsaOperation.InputModifier`，旧测试数据兜底读文本。
    pub(crate) fn has_ssa(operation: &SsaOperation) -> bool {
        if !operation.input_modifier.is_none() {
            return true;
        }

        let Some(text) = Self::text(operation) else {
            return false;
        };

        match Self::find(&text) {
            Some(parsed) => {
                !(parsed.kind == RegisterOperandModifierKind::ShiftLeft && parsed.amount == 0)
            }
            None => Self::has_unparsed_modifier(&text),
        }
    }

    /// 解析修饰；优先从结构化 `SsaOperation.InputModifier` 转换，无修饰时返回 false。
    pub(crate) fn try_parse_ssa(operation: &SsaOperation) -> Option<RegisterOperandModifierValue> {
        if !operation.input_modifier.is_none()
            && let Some(modifier) = Self::try_from_structured(operation.input_modifier)
        {
            return Some(modifier);
        }

        Self::text(operation).and_then(|text| Self::find(&text))
    }

    pub(crate) fn has_machine(operation: &MachineOperation) -> bool {
        if !operation.input_modifier.is_none() {
            return true;
        }

        let Some(text) = operation.attributes.get("operand-text") else {
            return false;
        };

        match Self::find(text) {
            Some(parsed) => {
                !(parsed.kind == RegisterOperandModifierKind::ShiftLeft && parsed.amount == 0)
            }
            None => Self::has_unparsed_modifier(text),
        }
    }

    pub(crate) fn try_parse_machine(
        operation: &MachineOperation,
    ) -> Option<RegisterOperandModifierValue> {
        if !operation.input_modifier.is_none()
            && let Some(modifier) = Self::try_from_structured(operation.input_modifier)
        {
            return Some(modifier);
        }

        operation
            .attributes
            .get("operand-text")
            .and_then(|text| Self::find(text))
    }

    fn try_from_structured(structured: OperandModifier) -> Option<RegisterOperandModifierValue> {
        let (kind, bits) = match structured.kind {
            OperandShiftKind::Lsl => (RegisterOperandModifierKind::ShiftLeft, 64),
            OperandShiftKind::Lsr => (RegisterOperandModifierKind::ShiftRightLogical, 64),
            OperandShiftKind::Asr => (RegisterOperandModifierKind::ShiftRightArithmetic, 64),
            OperandShiftKind::Ror => (RegisterOperandModifierKind::RotateRight, 64),
            OperandShiftKind::Sxtb => (RegisterOperandModifierKind::SignExtend, 8),
            OperandShiftKind::Sxth => (RegisterOperandModifierKind::SignExtend, 16),
            OperandShiftKind::Sxtw => (RegisterOperandModifierKind::SignExtend, 32),
            OperandShiftKind::Sxtx => (RegisterOperandModifierKind::SignExtend, 64),
            OperandShiftKind::Uxtb => (RegisterOperandModifierKind::ZeroExtend, 8),
            OperandShiftKind::Uxth => (RegisterOperandModifierKind::ZeroExtend, 16),
            OperandShiftKind::Uxtw => (RegisterOperandModifierKind::ZeroExtend, 32),
            OperandShiftKind::Uxtx => (RegisterOperandModifierKind::ZeroExtend, 64),
            OperandShiftKind::None => return None,
        };
        if !(0..=63).contains(&structured.amount) {
            return None;
        }

        Some(RegisterOperandModifierValue {
            kind,
            amount: structured.amount,
            source_bits: bits,
        })
    }

    /// 按修饰把寄存器值变成参与运算的那个值（宽度 `width` 内）。
    pub(crate) fn apply(value: u64, modifier: RegisterOperandModifierValue, width: i32) -> u64 {
        let bits = if width > 0 && width < 64 { width } else { 64 };
        let mask: u64 = if bits == 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        let value = value & mask;
        let amount = modifier.amount as u32;
        match modifier.kind {
            RegisterOperandModifierKind::ShiftLeft => value.wrapping_shl(amount) & mask,
            RegisterOperandModifierKind::ShiftRightLogical => value.wrapping_shr(amount),
            RegisterOperandModifierKind::ShiftRightArithmetic => {
                let signed = Self::sign_extend(value, bits);
                (signed.wrapping_shr(amount) as u64) & mask
            }
            RegisterOperandModifierKind::RotateRight => {
                let amount = (modifier.amount % bits) as u32;
                if amount == 0 {
                    value
                } else {
                    ((value >> amount) | value.wrapping_shl(bits as u32 - amount)) & mask
                }
            }
            RegisterOperandModifierKind::SignExtend => {
                let extended = Self::sign_extend(value, modifier.source_bits) as u64;
                extended.wrapping_shl(amount) & mask
            }
            RegisterOperandModifierKind::ZeroExtend => {
                let source = if modifier.source_bits >= 64 {
                    value
                } else {
                    value & ((1u64 << modifier.source_bits) - 1)
                };
                source.wrapping_shl(amount) & mask
            }
        }
    }

    fn sign_extend(value: u64, bits: i32) -> i64 {
        if bits <= 0 || bits >= 64 {
            return value as i64;
        }

        let sign = 1u64 << (bits - 1);
        let masked = value & ((1u64 << bits) - 1);
        (masked ^ sign).wrapping_sub(sign) as i64
    }

    fn text(operation: &SsaOperation) -> Option<String> {
        let text = operation
            .attributes
            .as_ref()
            .and_then(|attributes| attributes.get("operand-text"))?;
        if !text.is_empty() && !text.contains('[') {
            Some(text.to_string())
        } else {
            None
        }
    }

    /// 最后一个逗号分隔段是修饰、前一段是寄存器（不是立即数）时才是寄存器操作数修饰。
    fn find(text: &str) -> Option<RegisterOperandModifierValue> {
        let parts: Vec<&str> = text.split(',').collect();
        if parts.len() < 3 {
            return None;
        }

        let last = parts[parts.len() - 1].trim().to_lowercase();
        if !Self::is_general_register(parts[parts.len() - 2].trim()) {
            return None;
        }

        let (name, amount) = match last.find(' ') {
            None => (last.as_str(), 0),
            Some(space) => {
                let rest = last[space + 1..].trim();
                if !rest.starts_with('#') {
                    return None;
                }
                let amount = Self::try_number(&rest[1..])?;
                (&last[..space], amount)
            }
        };

        let (kind, bits) = match name {
            "lsl" => (RegisterOperandModifierKind::ShiftLeft, 64),
            "lsr" => (RegisterOperandModifierKind::ShiftRightLogical, 64),
            "asr" => (RegisterOperandModifierKind::ShiftRightArithmetic, 64),
            "ror" => (RegisterOperandModifierKind::RotateRight, 64),
            "sxtb" => (RegisterOperandModifierKind::SignExtend, 8),
            "sxth" => (RegisterOperandModifierKind::SignExtend, 16),
            "sxtw" => (RegisterOperandModifierKind::SignExtend, 32),
            "sxtx" => (RegisterOperandModifierKind::SignExtend, 64),
            "uxtb" => (RegisterOperandModifierKind::ZeroExtend, 8),
            "uxth" => (RegisterOperandModifierKind::ZeroExtend, 16),
            "uxtw" => (RegisterOperandModifierKind::ZeroExtend, 32),
            "uxtx" => (RegisterOperandModifierKind::ZeroExtend, 64),
            _ => return None,
        };
        if !(0..=63).contains(&amount) {
            return None;
        }

        Some(RegisterOperandModifierValue {
            kind,
            amount,
            source_bits: bits,
        })
    }

    /// 最后一段看着像修饰（lsl/lsr/asr/ror/sxt*/uxt*），却解析不了：照样当作有修饰，调用方不按裸寄存器算。
    fn has_unparsed_modifier(text: &str) -> bool {
        let parts: Vec<&str> = text.split(',').collect();
        if parts.len() < 3 {
            return false;
        }

        let last = parts[parts.len() - 1].trim().to_lowercase();
        Self::is_general_register(parts[parts.len() - 2].trim())
            && (last.starts_with("lsl")
                || last.starts_with("lsr")
                || last.starts_with("asr")
                || last.starts_with("ror")
                || last.starts_with("sxt")
                || last.starts_with("uxt"))
            && Self::find(text).is_none()
    }

    /// `x0..x30` / `w0..w30` / `xzr` / `wzr`；立即数（`#…`）不是。
    fn is_general_register(operand: &str) -> bool {
        operand.len() >= 2
            && matches!(operand.as_bytes()[0], b'x' | b'w' | b'X' | b'W')
            && (operand.as_bytes()[1].is_ascii_digit() || operand[1..].eq_ignore_ascii_case("zr"))
    }

    fn try_number(text: &str) -> Option<i32> {
        let text = text.trim();
        if text.len() >= 2 && text[..2].eq_ignore_ascii_case("0x") {
            i32::from_str_radix(&text[2..], 16).ok()
        } else {
            text.parse::<i32>().ok()
        }
    }
}
