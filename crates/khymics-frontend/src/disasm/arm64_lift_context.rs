//! Port of `Khymics.Decompiler/Disassembly/Arm64LiftContext.cs`.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::evidence::{EvidenceRef, EvidenceSet};
use khymics_core::ir::{
    MachineMethod, MachineValue, MachineValueKind, MemoryId, MemoryRegion, OperandModifier,
    OperandShiftKind, OperationId, ValueId,
};

use super::arm64_lift_semantics::Arm64LiftSemantics;
use super::instruction_model::{
    ConditionCode, DecodedInstruction, MemoryOperand, Operand, OperandKind, Register, RegisterClass,
};

/// Classification of a callee that is only a single `ret`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmptyRetCallKind {
    Void,
    IdentityGp,
    IdentityFp,
}

/// `internal sealed class Arm64LiftContext`.
pub struct Arm64LiftContext {
    pub method: MachineMethod,
    pub read_instruction: Option<Arc<dyn Fn(u64) -> Option<u32> + Send + Sync>>,
    pub classify_empty_ret: Option<Arc<dyn Fn(u64) -> EmptyRetCallKind + Send + Sync>>,
    /// Reads a word from read-only image data (literal pools), used by the
    /// AArch32 lifter to fold `ldr rX, [pc, #imm]` into a constant.
    pub read_constant: Option<Arc<dyn Fn(u64) -> Option<u32> + Send + Sync>>,
    registers: HashMap<String, ValueId>,
    defined_registers: HashSet<String>,
    known_constants: HashMap<String, u64>,
    next_operation: i32,
    next_value: i32,
    next_memory: i32,
    memory: MemoryId,
}

impl Arm64LiftContext {
    pub fn new(
        method: MachineMethod,
        read_instruction: Option<Arc<dyn Fn(u64) -> Option<u32> + Send + Sync>>,
        classify_empty_ret: Option<Arc<dyn Fn(u64) -> EmptyRetCallKind + Send + Sync>>,
    ) -> Self {
        Self {
            method,
            read_instruction,
            classify_empty_ret,
            read_constant: None,
            registers: HashMap::new(),
            defined_registers: HashSet::new(),
            known_constants: HashMap::new(),
            next_operation: 0,
            next_value: 0,
            next_memory: 0,
            memory: MemoryId(0),
        }
    }

    pub fn into_method(self) -> MachineMethod {
        self.method
    }

    pub fn begin_block(&mut self) {
        self.registers.clear();
        self.known_constants.clear();
        self.memory = MemoryId(self.next_memory);
        self.next_memory += 1;
    }

    pub fn next_operation(&mut self) -> OperationId {
        let id = OperationId(self.next_operation);
        self.next_operation += 1;
        id
    }

    pub fn advance_memory(&mut self) -> MemoryId {
        self.memory = MemoryId(self.next_memory);
        self.next_memory += 1;
        self.memory
    }

    pub fn memory(&self) -> MemoryId {
        self.memory
    }

    pub fn read_operands(&mut self, operands: &[Operand], evidence: &EvidenceSet) -> Vec<ValueId> {
        let mut values: Vec<ValueId> = Vec::new();
        let mut index = 0usize;
        while index < operands.len() {
            let operand = &operands[index];
            match operand.kind {
                OperandKind::Register => {
                    if let Some(register) = operand.register.as_ref() {
                        values.push(self.read_register(register, evidence));
                    }
                }
                OperandKind::Immediate => {
                    if let Some(value) = operand.immediate {
                        let mut immediate = value as u64;
                        if index + 1 < operands.len() {
                            if let Some(shift) = try_immediate_shift(&operands[index + 1]) {
                                immediate <<= shift;
                                index += 1;
                            }
                        }
                        values.push(self.constant(immediate, 64, evidence));
                    }
                }
                OperandKind::Memory => {
                    if let Some(memory) = operand.memory.as_ref() {
                        self.read_memory_operand(memory, evidence, &mut values);
                    }
                }
                OperandKind::Condition => {
                    values.push(self.read_flags(evidence));
                }
                OperandKind::Other => {
                    if let Some(text) = operand.text.as_ref() {
                        if !text.trim().is_empty() {
                            let trimmed = text.trim();
                            if trimmed.contains('{') && trimmed.contains('}') {
                                for listed in
                                    Arm64LiftSemantics::parse_vector_register_list_from_text(
                                        trimmed,
                                    )
                                {
                                    values.push(self.read_register(&listed, evidence));
                                }
                            } else if trimmed == "#0.0" || trimmed == "#-0.0" || trimmed == "0.0" {
                                let float_width = infer_float_immediate_width(operands, index);
                                let bits = if trimmed == "#-0.0" {
                                    match float_width {
                                        16 => 0x8000u64,
                                        32 => 0x8000_0000u64,
                                        _ => 0x8000_0000_0000_0000u64,
                                    }
                                } else {
                                    0u64
                                };
                                values.push(self.constant(bits, float_width, evidence));
                            }
                        }
                    }
                }
                OperandKind::RegisterList => {}
            }
            index += 1;
        }
        values
    }

    /// C# `HasImmediateShift`.
    pub fn has_immediate_shift(operands: &[Operand]) -> bool {
        let mut previous: Option<&Operand> = None;
        for operand in operands {
            if previous.is_some_and(|prev| prev.kind == OperandKind::Immediate)
                && try_immediate_shift(operand).is_some()
            {
                return true;
            }
            previous = Some(operand);
        }
        false
    }

    /// C# `ExtractRegisterModifier`.
    pub fn extract_register_modifier(operands: &[Operand]) -> OperandModifier {
        if operands.len() < 3 {
            return OperandModifier::none();
        }

        let last = &operands[operands.len() - 1];
        let previous = &operands[operands.len() - 2];
        if last.kind != OperandKind::Other
            || last
                .text
                .as_deref()
                .map_or(true, |text| text.trim().is_empty())
            || previous.kind != OperandKind::Register
            || !previous.register.as_ref().is_some_and(|reg| {
                reg.class == RegisterClass::GeneralPurpose || reg.class == RegisterClass::Zero
            })
        {
            return OperandModifier::none();
        }

        let trimmed = last.text.as_deref().unwrap_or("").trim().to_lowercase();
        let space = trimmed.find(' ');
        let name = match space {
            Some(pos) => &trimmed[..pos],
            None => &trimmed[..],
        };
        let kind = match name {
            "lsl" => OperandShiftKind::Lsl,
            "lsr" => OperandShiftKind::Lsr,
            "asr" => OperandShiftKind::Asr,
            "ror" => OperandShiftKind::Ror,
            "sxtb" => OperandShiftKind::Sxtb,
            "sxth" => OperandShiftKind::Sxth,
            "sxtw" => OperandShiftKind::Sxtw,
            "sxtx" => OperandShiftKind::Sxtx,
            "uxtb" => OperandShiftKind::Uxtb,
            "uxth" => OperandShiftKind::Uxth,
            "uxtw" => OperandShiftKind::Uxtw,
            "uxtx" => OperandShiftKind::Uxtx,
            _ => OperandShiftKind::None,
        };
        if kind == OperandShiftKind::None {
            return OperandModifier::none();
        }

        let mut amount = 0i32;
        if let Some(space) = space {
            let rest = trimmed[space + 1..].trim();
            if !rest.starts_with('#') {
                return OperandModifier::none();
            }

            let number = rest[1..].trim();
            let parsed = if number.len() >= 2 && number[..2].eq_ignore_ascii_case("0x") {
                i32::from_str_radix(&number[2..], 16)
            } else {
                number.parse::<i32>()
            };
            match parsed {
                Ok(value) => amount = value,
                Err(_) => return OperandModifier::none(),
            }
            if !(0..=63).contains(&amount) {
                return OperandModifier::none();
            }
        }

        if kind == OperandShiftKind::Lsl && amount == 0 {
            OperandModifier::none()
        } else {
            OperandModifier { kind, amount }
        }
    }

    pub fn read_register(&mut self, register: &Register, evidence: &EvidenceSet) -> ValueId {
        if register.is_zero() {
            return self.constant(0, register.width, evidence);
        }

        let key = register.canonical_name();
        if let Some(value) = self.registers.get(&key).copied() {
            self.method
                .widen_register_input(value, register.width.max(1));
            return value;
        }

        let value = self.new_value(
            register.width.max(1),
            MachineValueKind::RegisterInput,
            None,
            Some(key.clone()),
            None,
            None,
            Some(evidence.clone()),
        );
        self.registers.insert(key, value);
        value
    }

    pub fn read_flags(&mut self, evidence: &EvidenceSet) -> ValueId {
        let flags = Register::new("nzcv", 4, RegisterClass::Flags);
        self.read_register(&flags, evidence)
    }

    pub fn constant(&mut self, value: u64, width: i32, evidence: &EvidenceSet) -> ValueId {
        self.new_value(
            width,
            MachineValueKind::Constant,
            Some(value),
            None,
            None,
            None,
            Some(evidence.clone()),
        )
    }

    pub fn write_registers(
        &mut self,
        registers: &[Register],
        definition: OperationId,
        evidence: &EvidenceSet,
    ) -> Vec<ValueId> {
        let mut outputs: Vec<ValueId> = Vec::new();
        for register in registers {
            if register.is_zero() {
                continue;
            }

            let key = register.canonical_name();
            self.known_constants.remove(&key);
            let value = self.new_value(
                register.width.max(1),
                MachineValueKind::OperationResult,
                None,
                Some(key.clone()),
                Some(definition),
                None,
                Some(evidence.clone()),
            );
            self.defined_registers.insert(key.clone());
            self.registers.insert(key, value);
            outputs.push(value);
        }
        outputs
    }

    pub fn register_snapshot(&self) -> HashMap<String, ValueId> {
        self.registers.clone()
    }

    pub fn defined_register_snapshot(&self) -> HashSet<String> {
        self.defined_registers.clone()
    }

    pub fn known_constant(&self, key: &str) -> Option<u64> {
        self.known_constants.get(key).copied()
    }

    pub fn register_width(&self, key: &str) -> Option<i32> {
        let value = self.registers.get(key)?;
        self.method.values.get(value).map(|value| value.width)
    }

    pub fn set_known_constant(&mut self, key: &str, value: u64) {
        self.known_constants.insert(key.to_string(), value);
    }

    /// Reads the value a register held before the current operation wrote it.
    pub fn read_previous_register(
        &mut self,
        key: &str,
        width: i32,
        evidence: &EvidenceSet,
    ) -> ValueId {
        let current = self.registers.remove(key);
        let register = register_for_key(key, width);
        let value = self.read_register(&register, evidence);
        if let Some(current) = current {
            self.registers.insert(key.to_string(), current);
        }
        value
    }

    /// 无寄存器的临时 SSA 结果（谓词存储合成的旧值读取等）。
    pub fn temporary_value(
        &mut self,
        width: i32,
        kind: MachineValueKind,
        definition: OperationId,
        evidence: &EvidenceSet,
    ) -> ValueId {
        self.new_value(
            width.max(1),
            kind,
            None,
            None,
            Some(definition),
            None,
            Some(evidence.clone()),
        )
    }

    pub fn redefine_register(
        &mut self,
        key: &str,
        width: i32,
        definition: OperationId,
        evidence: &EvidenceSet,
    ) -> ValueId {
        self.known_constants.remove(key);
        let value = self.new_value(
            width.max(1),
            MachineValueKind::OperationResult,
            None,
            Some(key.to_string()),
            Some(definition),
            None,
            Some(evidence.clone()),
        );
        self.defined_registers.insert(key.to_string());
        self.registers.insert(key.to_string(), value);
        value
    }

    pub fn write_flags(&mut self, definition: OperationId, evidence: &EvidenceSet) -> ValueId {
        let outputs = self.write_registers(
            &[Register::new("nzcv", 4, RegisterClass::Flags)],
            definition,
            evidence,
        );
        outputs[0]
    }

    /// AAPCS64 caller-saved: x0–x18, x30, v0–v7, v16–v31, NZCV.
    pub fn caller_saved_registers() -> Vec<Register> {
        let mut registers: Vec<Register> = Vec::new();
        for index in 0..19 {
            registers.push(Register::full(
                format!("x{index}"),
                64,
                RegisterClass::GeneralPurpose,
                index,
                None,
                0,
                0,
            ));
        }
        registers.push(Register::full(
            "x30",
            64,
            RegisterClass::GeneralPurpose,
            30,
            None,
            0,
            0,
        ));
        for index in 0..8 {
            registers.push(Register::full(
                format!("v{index}"),
                128,
                RegisterClass::Vector,
                index,
                None,
                0,
                0,
            ));
        }
        for index in 16..32 {
            registers.push(Register::full(
                format!("v{index}"),
                128,
                RegisterClass::Vector,
                index,
                None,
                0,
                0,
            ));
        }
        registers.push(Register::new("nzcv", 4, RegisterClass::Flags));
        registers
    }

    /// AAPCS64 §6.1.2: v8–v15 low 64 bits (`d8–d15`) are callee-saved.
    pub fn callee_saved_low64_vector_registers() -> Vec<Register> {
        (8..16)
            .map(|index| {
                Register::full(
                    format!("v{index}"),
                    64,
                    RegisterClass::Vector,
                    index,
                    None,
                    0,
                    0,
                )
            })
            .collect()
    }

    pub fn clobber_caller_saved(
        &mut self,
        definition: OperationId,
        evidence: &EvidenceSet,
    ) -> Vec<ValueId> {
        self.write_registers(&Self::caller_saved_registers(), definition, evidence)
    }

    pub fn read_call_arguments(&mut self, evidence: &EvidenceSet) -> Vec<ValueId> {
        let mut registers: Vec<Register> = Vec::new();
        for index in 0..8 {
            registers.push(Register::full(
                format!("x{index}"),
                64,
                RegisterClass::GeneralPurpose,
                index,
                None,
                0,
                0,
            ));
        }
        for index in 0..8 {
            registers.push(Register::full(
                format!("v{index}"),
                128,
                RegisterClass::Vector,
                index,
                None,
                0,
                0,
            ));
        }
        registers.push(Register::full(
            "x8",
            64,
            RegisterClass::GeneralPurpose,
            8,
            None,
            0,
            0,
        ));
        registers
            .iter()
            .map(|register| self.read_register(register, evidence))
            .collect()
    }

    pub fn clobber_all(&mut self, definition: OperationId, evidence: &EvidenceSet) -> Vec<ValueId> {
        let mut registers: Vec<Register> = Vec::new();
        for index in 0..31 {
            registers.push(Register::full(
                format!("x{index}"),
                64,
                RegisterClass::GeneralPurpose,
                index,
                None,
                0,
                0,
            ));
        }
        registers.push(Register::full(
            "sp",
            64,
            RegisterClass::StackPointer,
            31,
            None,
            0,
            0,
        ));
        for index in 0..32 {
            registers.push(Register::full(
                format!("v{index}"),
                128,
                RegisterClass::Vector,
                index,
                None,
                0,
                0,
            ));
        }
        registers.push(Register::new("nzcv", 4, RegisterClass::Flags));
        self.write_registers(&registers, definition, evidence)
    }

    pub fn evidence_for(instruction: &DecodedInstruction, family: &str) -> EvidenceSet {
        EvidenceSet::new([EvidenceRef::instruction(
            instruction.address,
            instruction.size,
            format!("arm64.lift.{family}"),
            format!("{} 逐指令提升", instruction.mnemonic),
        )])
    }

    pub fn get_memory_region(instruction: &DecodedInstruction) -> MemoryRegion {
        let memory = instruction
            .operands
            .iter()
            .find(|operand| operand.kind == OperandKind::Memory)
            .and_then(|operand| operand.memory.as_ref());
        if memory
            .and_then(|mem| mem.base.as_ref())
            .is_some_and(|base| base.class == RegisterClass::StackPointer)
        {
            return MemoryRegion::Stack;
        }

        match memory.and_then(|mem| mem.base.as_ref()) {
            None => MemoryRegion::Global,
            Some(_) => MemoryRegion::UnknownHeap,
        }
    }

    fn read_memory_operand(
        &mut self,
        memory: &MemoryOperand,
        evidence: &EvidenceSet,
        values: &mut Vec<ValueId>,
    ) {
        if let Some(base) = memory.base.as_ref() {
            values.push(self.read_register(base, evidence));
        }
        if let Some(index) = memory.index.as_ref() {
            values.push(self.read_register(index, evidence));
        }
        if memory.displacement != 0 {
            values.push(self.constant(memory.displacement as u64, 64, evidence));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn new_value(
        &mut self,
        width: i32,
        kind: MachineValueKind,
        constant: Option<u64>,
        register: Option<String>,
        definition: Option<OperationId>,
        reason: Option<String>,
        evidence: Option<EvidenceSet>,
    ) -> ValueId {
        let id = ValueId(self.next_value);
        self.next_value += 1;
        let mut value = MachineValue::new(id, width, kind);
        value.constant = constant;
        value.register = register.map(Arc::from);
        value.definition = definition;
        value.reason = reason.map(Arc::from);
        value.evidence = evidence;
        self.method.add_value(value);
        id
    }
}

fn register_for_key(key: &str, width: i32) -> Register {
    if key == "sp" {
        return Register::full("sp", width, RegisterClass::StackPointer, 13, None, 0, 0);
    }
    if let Some(rest) = key.strip_prefix('x')
        && let Ok(index) = rest.parse::<i32>()
    {
        return Register::full(key.to_string(), width, RegisterClass::GeneralPurpose, index, None, 0, 0);
    }
    if let Some(rest) = key.strip_prefix('v')
        && let Ok(index) = rest.parse::<i32>()
    {
        return Register::full(key.to_string(), width, RegisterClass::Vector, index, None, 0, 0);
    }
    Register::full(key.to_string(), width, RegisterClass::GeneralPurpose, -1, None, 0, 0)
}

fn infer_float_immediate_width(operands: &[Operand], current_index: usize) -> i32 {
    let mut i = current_index as i64 - 1;
    while i >= 0 {
        if let Some(vector) = operands[i as usize].register.as_ref() {
            if vector.class == RegisterClass::Vector {
                if matches!(vector.element_width, 16 | 32 | 64) {
                    return vector.element_width;
                }
                if matches!(vector.width, 16 | 32 | 64) {
                    return vector.width;
                }
            }
        }
        i -= 1;
    }
    32
}

fn try_immediate_shift(operand: &Operand) -> Option<i32> {
    if operand.kind != OperandKind::Other {
        return None;
    }
    let text = operand.text.as_deref()?.trim();
    if text.is_empty() {
        return None;
    }
    if !text.to_lowercase().starts_with("lsl") {
        return None;
    }

    let marker = text.find('#')?;
    let number = text[marker + 1..].trim();
    let shift = if number.len() >= 2 && number[..2].eq_ignore_ascii_case("0x") {
        i32::from_str_radix(&number[2..], 16).ok()?
    } else {
        number.parse::<i32>().ok()?
    };
    if (1..64).contains(&shift) {
        Some(shift)
    } else {
        None
    }
}

// Keep the `ConditionCode` import used even if the compiler cannot see it via
// the operand path above.
#[allow(dead_code)]
fn _uses_condition(_: ConditionCode) {}
