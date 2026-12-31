//! Port of `Khymics.Decompiler/Semantics/SemanticLoweringSession.LoadExtension.cs`.
//!
//! Core helpers are called by their C# names (`access_size`,
//! `try_attribute_int`, `constant_of`, `definition`, `value`, `consumers_of`);
//! `return_input_indices`/`is_void_type` are the core module's free fns.

use std::sync::Arc;

use indexmap::IndexSet;
use khymics_core::ir::{
    MachineOpcode, SemanticExpression, SemanticExpressionKind, Signedness, SsaOperation,
    SsaValueId, TypeConstraint,
};

use crate::analysis::register_operand_modifier::{
    RegisterOperandModifier, RegisterOperandModifierKind,
};

use super::semantic_lowering_session::SemanticLoweringSession;

impl<'a> SemanticLoweringSession<'a> {
    /// 窄读放进寄存器的是扩展后的整颗值：只要有一处使用读到窄宽以上的位，
    /// 就按扩展方式把类型改过来；只用低位的读照字段类型写原值。
    pub(crate) fn with_load_extension(
        &self,
        operation: &SsaOperation,
        loaded: Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        let access = self.access_size(operation);
        let TypeConstraint::Integer {
            width, signedness, ..
        } = &loaded.ty
        else {
            return loaded;
        };
        let width = *width;
        let signedness = *signedness;
        if !matches!(access, 1 | 2)
            || operation.outputs.len() != 1
            || !matches!(signedness, Signedness::Signed | Signedness::Unsigned)
            || width != access * 8
        {
            return loaded;
        }
        let Some(mnemonic) = Self::mnemonic(operation) else {
            return loaded;
        };
        let sign_extending = mnemonic.starts_with("ldrs") || mnemonic.starts_with("ldurs");
        if sign_extending == (signedness == Signedness::Signed)
            || !self.high_bits_observed(operation.outputs[0], width, &mut IndexSet::new())
        {
            return loaded;
        }
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Unary {
                operator: Arc::from("cast"),
                operand: loaded.clone(),
            },
            ty: TypeConstraint::Integer {
                width,
                signedness: if sign_extending {
                    Signedness::Signed
                } else {
                    Signedness::Unsigned
                },
                evidence: loaded.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
            evidence: loaded.evidence.clone(),
        })
    }

    /// `and rd, rn, #0xff / #0xffff` 掩的是一颗窄整数寄存器里窄宽以上的位：
    /// 没有哪处使用读到窄宽以上的位时，它就是那次调用的窄结果本身。
    pub(crate) fn redundant_narrow_mask(
        &self,
        operation: &SsaOperation,
    ) -> Option<Arc<SemanticExpression>> {
        if operation.inputs.len() != 2
            || operation.outputs.len() != 1
            || Self::attribute(operation, "invert-rhs") == Some("true")
        {
            return None;
        }
        for side in 0..2 {
            let Some(mask) = self.constant_of(operation.inputs[1 - side]) else {
                continue;
            };
            if !matches!(mask, 0xFF | 0xFFFF) {
                continue;
            }
            let width = if mask == 0xFF { 8 } else { 16 };
            return match self.narrow_call_result(operation.inputs[side], width) {
                Some(result)
                    if !self.high_bits_observed(
                        operation.outputs[0],
                        width,
                        &mut IndexSet::new(),
                    ) =>
                {
                    Some(self.value(result))
                }
                _ => None,
            };
        }
        None
    }

    /// 沿拷贝、保住低 `width` 位的掩码与扩展往上找：源头是返回这么宽的窄整数的调用时返回它。
    fn narrow_call_result(&self, mut id: SsaValueId, width: i32) -> Option<SsaValueId> {
        let low: u64 = if width >= 64 {
            u64::MAX
        } else {
            (1u64 << width) - 1
        };
        for _step in 0..8 {
            let definition = self.definition(id)?;
            match definition.opcode {
                MachineOpcode::Call => {
                    let returned_ok =
                        definition.outputs.first() == Some(&id)
                            && self.source.values.get(&id).is_some_and(|result| {
                                matches!(result.variable.as_ref(), "x0" | "w0")
                            })
                            && self.resolved_call(definition)
                                .is_some_and(|fact| {
                                    fact.can_rewrite()
                                        && fact.value.return_type.as_ref().is_some_and(|returned| {
                                            Self::narrow_integer_width(returned) == Some(width)
                                        })
                                });
                    return if returned_ok { Some(id) } else { None };
                }
                MachineOpcode::Copy if definition.inputs.len() == 1 => {
                    id = definition.inputs[0];
                }
                MachineOpcode::And if definition.inputs.len() == 2 => {
                    if Self::attribute(definition, "invert-rhs") == Some("true") {
                        return None;
                    }
                    let (left, right) = (definition.inputs[0], definition.inputs[1]);
                    let mask = self.constant_of(right).or_else(|| self.constant_of(left));
                    let Some(mask) = mask else {
                        return None;
                    };
                    if mask & low != low {
                        return None;
                    }
                    id = if self.constant_of(right).is_some() {
                        left
                    } else {
                        right
                    };
                }
                MachineOpcode::ZeroExtend | MachineOpcode::SignExtend
                    if definition.inputs.len() == 1 =>
                {
                    let bits = Self::extended_source_bits(Self::mnemonic(definition).as_deref());
                    if bits.is_none_or(|bits| bits < width) {
                        return None;
                    }
                    id = definition.inputs[0];
                }
                _ => return None,
            }
        }
        None
    }

    /// 这颗寄存器值有没有哪处使用读到低 `width` 位以上（demanded bits）。
    fn high_bits_observed(
        &self,
        id: SsaValueId,
        width: i32,
        seen: &mut IndexSet<SsaValueId>,
    ) -> bool {
        if !seen.insert(id) {
            return false;
        }
        if seen.len() > 64 {
            return true;
        }
        let consumers = self.consumers_of(id).unwrap_or_default();
        for consumer in &consumers {
            if consumer.opcode == MachineOpcode::Phi {
                if consumer
                    .outputs
                    .iter()
                    .any(|output| self.high_bits_observed(*output, width, seen))
                {
                    return true;
                }
                continue;
            }
            for (index, input) in consumer.inputs.iter().enumerate() {
                if *input == id && self.reads_high_bits(consumer, index, width, seen) {
                    return true;
                }
            }
        }
        false
    }

    fn reads_high_bits(
        &self,
        consumer: &SsaOperation,
        index: usize,
        width: i32,
        seen: &mut IndexSet<SsaValueId>,
    ) -> bool {
        // 修饰只作用在最后一个寄存器源上（ARM ARM C6 shifted / extended register）。
        let modifier = if index > 0 && index + 1 == consumer.inputs.len() {
            RegisterOperandModifier::try_parse_ssa(consumer)
        } else {
            None
        };
        let mnemonic = Self::mnemonic(consumer);
        match consumer.opcode {
            MachineOpcode::Store => {
                // 单寄存器的窄存储只写低位；当地址 / 下标用、成对存储、比窄宽宽的存储都读到了高位。
                !(index == 0
                    && self.try_attribute_int(consumer, "addressInput") == Some(1)
                    && self.access_size(consumer) * 8 <= width)
            }
            MachineOpcode::SignExtend | MachineOpcode::ZeroExtend => {
                Self::extended_source_bits(mnemonic.as_deref()).is_none_or(|bits| bits > width)
            }
            MachineOpcode::Copy => consumer
                .outputs
                .iter()
                .any(|output| self.high_bits_observed(*output, width, seen)),
            MachineOpcode::Select => {
                // Select 的 Inputs[0] 是条件操作数，Inputs[1]/[2] 是两路结果值。
                index == 0
                    || consumer
                        .outputs
                        .iter()
                        .any(|output| self.high_bits_observed(*output, width, seen))
            }
            MachineOpcode::And
                if Self::attribute(consumer, "invert-rhs") != Some("true")
                    && self
                        .other_constant(consumer, index)
                        .is_some_and(|mask| mask < (1u64 << width.min(63))) =>
            {
                false
            }
            MachineOpcode::Add
            | MachineOpcode::Subtract
            | MachineOpcode::And
            | MachineOpcode::Or
            | MachineOpcode::Xor => self.reads_high_bits_arith(consumer, width, seen, &modifier),
            MachineOpcode::Multiply if !matches!(mnemonic.as_deref(), Some("umulh" | "smulh")) => {
                self.reads_high_bits_arith(consumer, width, seen, &modifier)
            }
            MachineOpcode::ShiftLeft => {
                index == 0
                    && consumer
                        .outputs
                        .iter()
                        .any(|output| self.high_bits_observed(*output, width, seen))
            }
            MachineOpcode::LogicalShiftRight | MachineOpcode::ArithmeticShiftRight => index == 0,
            MachineOpcode::Compare => match &modifier {
                Some(modifier)
                    if matches!(
                        modifier.kind,
                        RegisterOperandModifierKind::SignExtend
                            | RegisterOperandModifierKind::ZeroExtend
                    ) =>
                {
                    modifier.source_bits > width
                }
                _ => true,
            },
            MachineOpcode::ConditionalBranch => match mnemonic.as_deref() {
                // cbz / cbnz 只问是不是零；tbz / tbnz 测第 k 位。
                Some("cbz" | "cbnz") => false,
                Some("tbz" | "tbnz") => {
                    index != 0
                        || consumer.inputs.len() < 2
                        || self
                            .constant_of(consumer.inputs[1])
                            .is_none_or(|bit| (bit as i32) >= width)
                }
                _ => true,
            },
            MachineOpcode::Return => {
                // ret 按 ABI 抄下整排寄存器；只有放返回值的那一格是读。
                if super::semantic_lowering_session::is_void_type(&self.method_model.return_type)
                    || self.method_model.returns_through_shared_buffer()
                    || !super::semantic_lowering_session::return_input_indices_with_lanes(
                        &self.method_model.return_type,
                        None,
                        self.resolvers.abi.as_deref(),
                        self.native_return_float_lanes_value(),
                    )
                    .contains(&(index as i32))
                {
                    return false;
                }
                Self::narrow_integer_width(&self.method_model.return_type)
                    .is_none_or(|returned| returned > width)
            }
            MachineOpcode::Call | MachineOpcode::TailCall => {
                self.call_argument_reads_high_bits(consumer, index, width)
            }
            MachineOpcode::Opaque => {
                self.bitfield_reads_high_bits(consumer, mnemonic.as_deref(), index, width, seen)
            }
            _ => true,
        }
    }

    fn reads_high_bits_arith(
        &self,
        consumer: &SsaOperation,
        width: i32,
        seen: &mut IndexSet<SsaValueId>,
        modifier: &Option<crate::analysis::register_operand_modifier::RegisterOperandModifierValue>,
    ) -> bool {
        match modifier {
            None => consumer
                .outputs
                .iter()
                .any(|output| self.high_bits_observed(*output, width, seen)),
            Some(modifier) if modifier.kind == RegisterOperandModifierKind::ShiftLeft => consumer
                .outputs
                .iter()
                .any(|output| self.high_bits_observed(*output, width, seen)),
            Some(modifier)
                if matches!(
                    modifier.kind,
                    RegisterOperandModifierKind::SignExtend
                        | RegisterOperandModifierKind::ZeroExtend
                ) =>
            {
                modifier.source_bits > width
            }
            Some(_) => true,
        }
    }

    /// 位域指令读源的哪一段（ARM ARM，实参次序同提升）。
    fn bitfield_reads_high_bits(
        &self,
        consumer: &SsaOperation,
        mnemonic: Option<&str>,
        index: usize,
        width: i32,
        seen: &mut IndexSet<SsaValueId>,
    ) -> bool {
        let inserts = matches!(mnemonic, Some("bfi" | "bfxil"));
        if !matches!(
            mnemonic,
            Some("ubfx" | "sbfx" | "ubfiz" | "sbfiz" | "bfi" | "bfxil")
        ) || consumer.inputs.len() != if inserts { 4 } else { 3 }
        {
            return true;
        }
        let Some(lsb) = self.constant_of(consumer.inputs[consumer.inputs.len() - 2]) else {
            return true;
        };
        let Some(bits) = self.constant_of(consumer.inputs[consumer.inputs.len() - 1]) else {
            return true;
        };
        if inserts && index == 0 {
            return consumer
                .outputs
                .iter()
                .any(|output| self.high_bits_observed(*output, width, seen));
        }
        if index != if inserts { 1 } else { 0 } {
            return false;
        }
        let highest = if matches!(mnemonic, Some("ubfx" | "sbfx" | "bfxil")) {
            lsb + bits
        } else {
            bits
        };
        highest > width as u64
    }

    /// 实参位上的读：按被调方声明的形参宽度；解析不出时 GPR 槽位保守视为读到高位。
    fn call_argument_reads_high_bits(&self, call: &SsaOperation, index: usize, width: i32) -> bool {
        let Some(target) = self.resolved_call(call)
            .filter(|fact| fact.can_rewrite())
            .map(|fact| fact.value)
        else {
            if index < call.inputs.len()
                && let Some(arg_val) = self.source.values.get(&call.inputs[index])
            {
                let variable = &arg_val.variable;
                let bytes = variable.as_bytes();
                if variable.len() >= 2
                    && matches!(bytes[0], b'x' | b'w')
                    && variable[1..]
                        .parse::<i32>()
                        .is_ok_and(|reg| (0..=7).contains(&reg))
                {
                    return true;
                }
            }
            return false;
        };
        if target.receiver_input_index == Some(index as i32) {
            return true;
        }
        let Some(position) = target
            .argument_input_indices
            .iter()
            .position(|arg_index| *arg_index == index as i32)
        else {
            return false;
        };
        target.parameter_types.is_empty()
            || position >= target.parameter_types.len()
            || Self::narrow_integer_width(&target.parameter_types[position])
                .is_none_or(|parameter| parameter > width)
    }

    fn other_constant(&self, operation: &SsaOperation, index: usize) -> Option<u64> {
        if operation.inputs.len() == 2 {
            self.constant_of(operation.inputs[1 - index])
        } else {
            None
        }
    }

    fn extended_source_bits(mnemonic: Option<&str>) -> Option<i32> {
        match mnemonic {
            Some("sxtb" | "uxtb") => Some(8),
            Some("sxth" | "uxth") => Some(16),
            Some("sxtw" | "uxtw") => Some(32),
            _ => None,
        }
    }

    /// 窄整数（bool、byte、short、char 及以它们为底的枚举）在寄存器里实际用到的位数。
    fn narrow_integer_width(ty: &TypeConstraint) -> Option<i32> {
        match ty {
            TypeConstraint::Integer { width: 1, .. } => Some(8),
            TypeConstraint::Integer { width, .. } if matches!(width, 8 | 16) => Some(*width),
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } if matches!(width, 8 | 16) => Some(*width),
                _ => None,
            },
            _ => None,
        }
    }

    fn attribute<'b>(operation: &'b SsaOperation, key: &str) -> Option<&'b str> {
        operation
            .attributes
            .as_ref()
            .and_then(|attributes| attributes.get(key))
            .map(|value| value.as_ref())
    }

    fn mnemonic(operation: &SsaOperation) -> Option<String> {
        Self::attribute(operation, "mnemonic").map(str::to_string)
    }
}
