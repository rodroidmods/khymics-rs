//! Port of `Khymics.Decompiler/Analysis/ConstantAndCopyPasses.cs` and
//! `Khymics.Decompiler/Analysis/ConstantFoldingHelpers.cs`
//! (the `ConstantFoldingPass` partial class).

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{MachineOpcode, MachineOperation, OperationId, SsaOperation, SsaValueId};

use super::register_operand_modifier::RegisterOperandModifier;
use super::ssa_pass_infrastructure::{SsaPass, SsaPassContext};

pub struct ConstantFoldingPass;

impl SsaPass for ConstantFoldingPass {
    fn name(&self) -> &str {
        "constant-fold"
    }

    fn run(&self, context: &mut SsaPassContext) -> bool {
        let mut folded: OperationConstantMap = IndexMap::new();
        for operation in context
            .method()
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
        {
            if operation.outputs.len() != 1
                || context.constants().contains_key(&operation.outputs[0])
            {
                continue;
            }
            let Some(mut value) = Self::try_evaluate(context, operation, context.constants())
            else {
                continue;
            };

            let width = context.method().values[&operation.outputs[0]].width;
            value = Self::mask(value, width);
            folded.insert(operation.source_operation, value);
        }

        if folded.is_empty() {
            return false;
        }

        let mut by_value: IndexMap<SsaValueId, u64> = IndexMap::new();
        for operation in context
            .method()
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
        {
            if operation.outputs.len() == 1
                && let Some(folded_value) = folded.get(&operation.source_operation)
            {
                by_value.insert(operation.outputs[0], *folded_value);
            }
        }
        context.update_constants(&by_value);
        context.rewrite_operations(&|_, operation| {
            if folded.contains_key(&operation.source_operation) {
                SsaPassContext::folded_constant(operation)
            } else {
                operation.clone()
            }
        });
        true
    }
}

impl ConstantFoldingPass {
    pub(crate) fn is_foldable(opcode: MachineOpcode) -> bool {
        matches!(
            opcode,
            MachineOpcode::Copy
                | MachineOpcode::Add
                | MachineOpcode::Subtract
                | MachineOpcode::Multiply
                | MachineOpcode::SignedDivide
                | MachineOpcode::UnsignedDivide
                | MachineOpcode::And
                | MachineOpcode::Or
                | MachineOpcode::Xor
                | MachineOpcode::ShiftLeft
                | MachineOpcode::LogicalShiftRight
                | MachineOpcode::ArithmeticShiftRight
                | MachineOpcode::SignExtend
                | MachineOpcode::ZeroExtend
                | MachineOpcode::Truncate
                | MachineOpcode::BitCast
                | MachineOpcode::Piece
                | MachineOpcode::Subpiece
                | MachineOpcode::Compare
                | MachineOpcode::Select
                | MachineOpcode::Address
        )
    }

    fn has_required_arity(opcode: MachineOpcode, count: usize) -> bool {
        match opcode {
            MachineOpcode::Copy
            | MachineOpcode::BitCast
            | MachineOpcode::SignExtend
            | MachineOpcode::ZeroExtend
            | MachineOpcode::Truncate
            | MachineOpcode::Subpiece
            | MachineOpcode::Address => count >= 1,
            MachineOpcode::Select => count >= 3,
            MachineOpcode::Piece => count >= 1,
            _ => count >= 2,
        }
    }

    /// 按给定的常量表求一条单输出运算的值（输入都得在表里），结果按输出宽度截断。供乐观 φ 常量传播在格上求值。
    pub(crate) fn try_evaluate_with(
        context: &SsaPassContext,
        operation: &SsaOperation,
        constants: &IndexMap<SsaValueId, u64>,
    ) -> Option<u64> {
        if operation.outputs.len() != 1 {
            return None;
        }
        let value = Self::try_evaluate(context, operation, constants)?;
        let width = context.method().values[&operation.outputs[0]].width;
        Some(Self::mask(value, width))
    }

    fn try_evaluate(
        context: &SsaPassContext,
        operation: &SsaOperation,
        constants: &IndexMap<SsaValueId, u64>,
    ) -> Option<u64> {
        if matches!(
            operation.opcode,
            MachineOpcode::Copy | MachineOpcode::Subpiece
        ) && ssa_attribute(operation, "vector-splat") == Some("true")
        {
            return None;
        }

        if !Self::is_foldable(operation.opcode)
            || operation
                .inputs
                .iter()
                .any(|input| !constants.contains_key(input))
        {
            return None;
        }

        let mut inputs: Vec<u64> = operation
            .inputs
            .iter()
            .map(|input| constants[input])
            .collect();
        if !Self::has_required_arity(operation.opcode, inputs.len()) {
            return None;
        }

        let output_width = context.method().values[&operation.outputs[0]].width;
        // 第二源带移位 / 扩展修饰时参与运算的是修饰后的值；bic/orn/eon 再取反。解析不了的修饰不折。
        if matches!(
            operation.opcode,
            MachineOpcode::Add
                | MachineOpcode::Subtract
                | MachineOpcode::And
                | MachineOpcode::Or
                | MachineOpcode::Xor
        ) && inputs.len() == 2
        {
            if let Some(modifier) = RegisterOperandModifier::try_parse_ssa(operation) {
                inputs[1] = RegisterOperandModifier::apply(inputs[1], modifier, output_width);
            } else if RegisterOperandModifier::has_ssa(operation) {
                return None;
            }

            if ssa_attribute(operation, "invert-rhs") == Some("true") {
                inputs[1] = Self::mask(!inputs[1], output_width);
            }
        }

        match operation.opcode {
            MachineOpcode::Copy
            | MachineOpcode::BitCast
            | MachineOpcode::Truncate
            // `adr/adrp` 的操作数已经是算好的绝对地址，取值就是它。
            | MachineOpcode::Address => Some(inputs[0]),
            MachineOpcode::ZeroExtend => {
                let input_width = Self::extend_source_width(
                    operation,
                    context.source_of(operation),
                    context.method().values[&operation.inputs[0]].width,
                );
                Some(Self::mask(inputs[0], input_width))
            }
            MachineOpcode::SignExtend => {
                let input_width = Self::extend_source_width(
                    operation,
                    context.source_of(operation),
                    context.method().values[&operation.inputs[0]].width,
                );
                Some(Self::sign(inputs[0], input_width) as u64)
            }
            MachineOpcode::Add if inputs.len() == 2 => Some(inputs[0].wrapping_add(inputs[1])),
            // mneg xd, xn, xm = -(xn * xm)：必须在普通双操作数 Subtract 之前拦截。
            MachineOpcode::Subtract
                if inputs.len() == 2 && ssa_attribute(operation, "mnemonic") == Some("mneg") =>
            {
                Some(0u64.wrapping_sub(inputs[0].wrapping_mul(inputs[1])))
            }
            MachineOpcode::Subtract if inputs.len() == 2 => {
                Some(inputs[0].wrapping_sub(inputs[1]))
            }
            // msub xd, xn, xm, xa = xa − xn·xm。
            MachineOpcode::Subtract
                if inputs.len() == 3 && ssa_attribute(operation, "mnemonic") == Some("msub") =>
            {
                Some(inputs[2].wrapping_sub(inputs[0].wrapping_mul(inputs[1])))
            }
            MachineOpcode::Multiply => Self::try_multiply(operation, &inputs),
            MachineOpcode::UnsignedDivide => {
                let div_width = if output_width > 0 {
                    output_width
                } else {
                    context.method().values[&operation.inputs[0]].width
                };
                let divisor = Self::mask(inputs[1], div_width);
                if divisor == 0 {
                    return None;
                }
                Some(Self::mask(inputs[0], div_width) / divisor)
            }
            MachineOpcode::SignedDivide => {
                let div_width = if output_width > 0 {
                    output_width
                } else {
                    context.method().values[&operation.inputs[0]].width
                };
                let right_signed = Self::sign(inputs[1], div_width);
                if right_signed == 0 {
                    return None;
                }
                Self::sign(inputs[0], div_width)
                    .checked_div(right_signed)
                    .map(|value| value as u64)
            }
            MachineOpcode::And => Some(inputs[0] & inputs[1]),
            MachineOpcode::Or => Some(inputs[0] | inputs[1]),
            MachineOpcode::Xor => Some(inputs[0] ^ inputs[1]),
            MachineOpcode::ShiftLeft => Some(
                Self::mask(inputs[0], output_width)
                    .wrapping_shl(Self::shift_amount(inputs[1], output_width) as u32),
            ),
            MachineOpcode::LogicalShiftRight => Some(
                Self::mask(inputs[0], output_width)
                    >> Self::shift_amount(inputs[1], output_width),
            ),
            MachineOpcode::ArithmeticShiftRight => {
                let width = if output_width > 0 {
                    output_width
                } else {
                    context.method().values[&operation.inputs[0]].width
                };
                Some(
                    Self::sign(inputs[0], width)
                        .wrapping_shr(Self::shift_amount(inputs[1], width) as u32)
                        as u64,
                )
            }
            MachineOpcode::Select if inputs.len() >= 3 => {
                Some(if inputs[0] != 0 { inputs[1] } else { inputs[2] })
            }
            MachineOpcode::Piece => Self::try_piece(context, operation, &inputs),
            MachineOpcode::Subpiece => Self::try_subpiece(context, operation, &inputs),
            MachineOpcode::Compare => Self::try_compare(context, operation, &inputs),
            _ => None,
        }
    }

    fn try_piece(
        context: &SsaPassContext,
        operation: &SsaOperation,
        inputs: &[u64],
    ) -> Option<u64> {
        let source = context.source_of(operation);
        if attribute_machine(source, &["vector-insert"])
            .is_some_and(|value| value.eq_ignore_ascii_case("true"))
        {
            return None;
        }

        if inputs.len() >= 2
            && attribute_machine(source, &["preserve-other-bits"])
                .is_some_and(|value| value.eq_ignore_ascii_case("true"))
        {
            let offset = attribute_int_machine(source, &["insert-offset"]);
            let mut insert_width = attribute_int_machine(source, &["insert-width"]);
            if insert_width <= 0 {
                insert_width = 16;
            }

            if offset < 0 || insert_width > 64 || offset + insert_width > 64 {
                return None;
            }

            let mask: u64 = if insert_width >= 64 {
                u64::MAX
            } else {
                ((1u64 << insert_width) - 1) << offset
            };
            // movk 的立即数在抬升时已经按 insert-offset 移位，这里按位插入，不能按输入宽度拼接。
            let mut value = (inputs[0] & !mask) | (inputs[1] & mask);
            value = mask_value(value, 64);
            return Some(value);
        }

        let mut value: u64 = 0;
        let mut used: i32 = 0;
        for index in (0..inputs.len()).rev() {
            let width = context.method().values[&operation.inputs[index]].width;
            if width <= 0 || width > 64 || used + width > 64 {
                return None;
            }

            value |= Self::mask(inputs[index], width) << used;
            used += width;
        }

        Some(value)
    }

    fn try_subpiece(
        context: &SsaPassContext,
        operation: &SsaOperation,
        inputs: &[u64],
    ) -> Option<u64> {
        let source = context.source_of(operation);
        let offset: i32 = if inputs.len() > 1 {
            if inputs[1] >= 8 {
                return None;
            }
            inputs[1] as i32
        } else {
            let offset = attribute_int(operation, source, &["offset", "subpiece.offset"]);
            if offset < 0 || offset >= 8 {
                return None;
            }
            offset
        };

        let raw = inputs[0] >> (offset * 8);
        let element_width = attribute_int(operation, source, &["element-width"]);
        let sign_extend = attribute(operation, source, &["sign-extend"])
            .is_some_and(|value| value.eq_ignore_ascii_case("true"));
        if element_width > 0 && element_width < 64 {
            return Some(if sign_extend {
                Self::sign(raw, element_width) as u64
            } else {
                Self::mask(raw, element_width)
            });
        }

        if sign_extend {
            let out_width = context.method().values[&operation.outputs[0]].width;
            return Some(Self::sign(raw, out_width) as u64);
        }

        Some(raw)
    }

    fn try_compare(
        context: &SsaPassContext,
        operation: &SsaOperation,
        inputs: &[u64],
    ) -> Option<u64> {
        let source = context.source_of(operation);
        let predicate = attribute(operation, source, &["predicate", "condition", "compare"]);
        let width = Self::compare_width(context, operation, source);
        let mut right_raw = inputs[1];
        if let Some(modifier) = RegisterOperandModifier::try_parse_ssa(operation) {
            right_raw = RegisterOperandModifier::apply(right_raw, modifier, width);
        } else if RegisterOperandModifier::has_ssa(operation) {
            return None;
        }

        let left = Self::mask(inputs[0], width);
        let right = Self::mask(right_raw, width);
        let compare_op = attribute(operation, source, &["comparison-operation"])
            .map(|value| value.to_lowercase());
        let result: bool;
        if compare_op.as_deref() == Some("add") {
            // cmn（ADDS）：按 ARM64 加法标志 (N, Z, C, V) 严格求值。
            let sum = Self::mask(left.wrapping_add(right), width);
            let n = width > 0 && ((sum >> (width - 1)) & 1) != 0;
            let z = sum == 0;
            let c = if width <= 0 || width >= 64 {
                left > u64::MAX - right
            } else {
                left.wrapping_add(right) >= (1u64 << width) || left > u64::MAX - right
            };
            let s_left = Self::sign(left, width);
            let s_right = Self::sign(right, width);
            let s_sum = Self::sign(sum, width);
            let v = (s_left >= 0 && s_right >= 0 && s_sum < 0)
                || (s_left < 0 && s_right < 0 && s_sum >= 0);
            result = Self::evaluate_nzcv(predicate.as_deref(), n, z, c, v)?;
        } else if compare_op.as_deref() == Some("and") {
            // tst（ANDS）：N/Z 由 left & right 决定，C=0、V=0。
            let bits = left & right;
            let n = width > 0 && ((bits >> (width - 1)) & 1) != 0;
            let z = bits == 0;
            result = Self::evaluate_nzcv(predicate.as_deref(), n, z, false, false)?;
        } else if compare_op.is_none()
            || compare_op.as_deref() == Some("sub")
            || compare_op.as_deref() == Some("subtract")
        {
            result = match predicate.as_deref().map(|p| p.to_lowercase()).as_deref() {
                Some("eq" | "equal") => left == right,
                Some("ne" | "notequal") => left != right,
                Some("ult" | "lo" | "cc") => left < right,
                Some("ule" | "ls") => left <= right,
                Some("ugt" | "hi") => left > right,
                Some("uge" | "hs" | "cs") => left >= right,
                Some("slt" | "lt") => Self::sign(left, width) < Self::sign(right, width),
                Some("sle" | "le") => Self::sign(left, width) <= Self::sign(right, width),
                Some("sgt" | "gt") => Self::sign(left, width) > Self::sign(right, width),
                Some("sge" | "ge") => Self::sign(left, width) >= Self::sign(right, width),
                _ => return None,
            };
        } else {
            return None;
        }

        Some(if result { 1 } else { 0 })
    }

    fn evaluate_nzcv(predicate: Option<&str>, n: bool, z: bool, c: bool, v: bool) -> Option<bool> {
        match predicate.map(|p| p.to_lowercase()).as_deref() {
            Some("eq" | "equal") => Some(z),
            Some("ne" | "notequal") => Some(!z),
            Some("ult" | "lo" | "cc") => Some(!c),
            Some("uge" | "hs" | "cs") => Some(c),
            Some("ugt" | "hi") => Some(c && !z),
            Some("ule" | "ls") => Some(!c || z),
            Some("slt" | "lt") => Some(n != v),
            Some("sge" | "ge") => Some(n == v),
            Some("sgt" | "gt") => Some(!z && n == v),
            Some("sle" | "le") => Some(z || n != v),
            Some("mi") => Some(n),
            Some("pl") => Some(!n),
            Some("vs") => Some(v),
            Some("vc") => Some(!v),
            _ => None,
        }
    }

    fn extend_source_width(
        operation: &SsaOperation,
        source: Option<&MachineOperation>,
        fallback_width: i32,
    ) -> i32 {
        let mnemonic = attribute(operation, source, &["mnemonic"])
            .or_else(|| source.map(|source| source.mnemonic.to_string()));
        match mnemonic
            .as_deref()
            .map(|value| value.to_lowercase())
            .as_deref()
        {
            Some("sxtb" | "uxtb") => 8,
            Some("sxth" | "uxth") => 16,
            Some("sxtw" | "uxtw") => 32,
            _ => fallback_width,
        }
    }

    fn compare_width(
        context: &SsaPassContext,
        operation: &SsaOperation,
        source: Option<&MachineOperation>,
    ) -> i32 {
        if let Some(operand_text) = attribute(operation, source, &["operand-text"]) {
            let text = operand_text.trim_start();
            if !text.is_empty() {
                let first = text.as_bytes()[0];
                if first == b'w' || first == b'W' {
                    return 32;
                }
                if first == b'x'
                    || first == b'X'
                    || text[..2.min(text.len())].eq_ignore_ascii_case("sp")
                {
                    return 64;
                }
            }
        }

        context.method().values[&operation.inputs[0]].width
    }

    /// 乘法族（ARM ARM C6.2）：认不出的三输入形态不折。
    fn try_multiply(operation: &SsaOperation, inputs: &[u64]) -> Option<u64> {
        fn signed32(bits: u64) -> u64 {
            (bits as u32) as i32 as i64 as u64
        }
        fn unsigned32(bits: u64) -> u64 {
            bits & 0xFFFF_FFFF
        }
        let mnemonic = ssa_attribute(operation, "mnemonic");
        match (mnemonic, inputs.len()) {
            (Some("smull"), 2) => Some(signed32(inputs[0]).wrapping_mul(signed32(inputs[1]))),
            (Some("umull"), 2) => Some(unsigned32(inputs[0]).wrapping_mul(unsigned32(inputs[1]))),
            (Some("smaddl"), 3) => {
                Some(inputs[2].wrapping_add(signed32(inputs[0]).wrapping_mul(signed32(inputs[1]))))
            }
            (Some("umaddl"), 3) => Some(
                inputs[2].wrapping_add(unsigned32(inputs[0]).wrapping_mul(unsigned32(inputs[1]))),
            ),
            (Some("madd"), 3) => Some(inputs[2].wrapping_add(inputs[0].wrapping_mul(inputs[1]))),
            (_, 2) if mnemonic.is_none() || mnemonic == Some("mul") => {
                Some(inputs[0].wrapping_mul(inputs[1]))
            }
            _ => None,
        }
    }

    pub(crate) fn sign(value: u64, width: i32) -> i64 {
        if width <= 0 || width >= 64 {
            return value as i64;
        }

        let masked = Self::mask(value, width);
        let sign = 1u64 << (width - 1);
        (masked ^ sign).wrapping_sub(sign) as i64
    }

    pub(crate) fn mask(value: u64, width: i32) -> u64 {
        if width > 0 && width < 64 {
            value & ((1u64 << width) - 1)
        } else {
            value
        }
    }

    pub(crate) fn shift_amount(value: u64, width: i32) -> i32 {
        let effective_width = if width > 0 && width <= 64 { width } else { 64 };
        (value & ((effective_width as u64) - 1)) as i32
    }
}

fn mask_value(value: u64, width: i32) -> u64 {
    ConstantFoldingPass::mask(value, width)
}

pub(crate) fn ssa_attribute<'a>(operation: &'a SsaOperation, key: &str) -> Option<&'a str> {
    operation
        .attributes
        .as_ref()
        .and_then(|attributes| attributes.get(key))
        .map(|value| value.as_ref())
}

pub(crate) fn attribute(
    operation: &SsaOperation,
    source: Option<&MachineOperation>,
    keys: &[&str],
) -> Option<String> {
    if let Some(attributes) = operation.attributes.as_ref() {
        for key in keys {
            for (existing, value) in attributes.iter() {
                if existing.eq_ignore_ascii_case(key) {
                    return Some(value.to_string());
                }
            }
        }
    }

    attribute_machine(source, keys)
}

pub(crate) fn attribute_machine(
    operation: Option<&MachineOperation>,
    keys: &[&str],
) -> Option<String> {
    let operation = operation?;
    for key in keys {
        for (existing, value) in operation.attributes.iter() {
            if existing.eq_ignore_ascii_case(key) {
                return Some(value.to_string());
            }
        }
    }
    None
}

pub(crate) fn attribute_int(
    operation: &SsaOperation,
    source: Option<&MachineOperation>,
    keys: &[&str],
) -> i32 {
    attribute(operation, source, keys)
        .and_then(|text| text.trim().parse::<i32>().ok())
        .unwrap_or(-1)
}

pub(crate) fn attribute_int_machine(operation: Option<&MachineOperation>, keys: &[&str]) -> i32 {
    attribute_machine(operation, keys)
        .and_then(|text| text.trim().parse::<i32>().ok())
        .unwrap_or(-1)
}

// IndexSet import retained for parity with the C# helpers used by callers.
#[allow(dead_code)]
fn _indexset_marker(_: &IndexSet<SsaValueId>) {}

pub(crate) type OperationConstantMap = IndexMap<OperationId, u64>;
pub(crate) fn _arc_marker(_: &Arc<str>) {}
