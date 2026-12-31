//! AArch32 lift semantics: `DecodedInstruction` → `MachineOperation`.
//!
//! Mirrors the arm64 lift semantics (`arm64_lift_semantics.rs`) attribute
//! conventions (`family`, `addressInput`, `valueInput`, `base-register`,
//! `size`, `displacement`, `writeback`, `writeback-offset`, `condition`,
//! `target`, `argument-registers`, `result-registers`, `clobbers`, …) so the
//! SSA and semantic stages read arm32 machine ops the same way.

use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    MachineOpcode, MachineOperation, MachineValueKind, MemoryRegion, OperandModifier,
    OperandShiftKind, OperationId, ValueId,
};

use super::super::arm64_instruction_classifier::Arm64FlowInstructionKind;
use super::super::arm64_lift_context::{Arm64LiftContext, EmptyRetCallKind};
use super::super::arm64_lift_semantics::{Arm64ControlFlowEdge, Arm64ControlFlowEdgeKind};
use super::super::instruction_model::{
    ConditionCode, DecodedInstruction, Operand, OperandKind, Register, RegisterClass,
};
use super::classifier::Aarch32InstructionClassifier;
use super::operands::register_from_name;

pub struct Aarch32LiftSemantics;

#[derive(Clone, Copy, Debug, Default)]
struct DataFlags {
    writes_flags: bool,
    reads_flags: bool,
    read_destination: bool,
    implicit_zero: bool,
    invert_right: bool,
}

fn reg(name: &str, width: i32, class: RegisterClass, index: i32) -> Register {
    Register::full(name, width, class, index, None, 0, 0)
}

fn core_reg(number: i32) -> Register {
    match number {
        13 => reg("sp", 32, RegisterClass::StackPointer, 13),
        14 => reg("lr", 32, RegisterClass::GeneralPurpose, 30),
        15 => reg("pc", 32, RegisterClass::System, 15),
        other => reg(&format!("r{other}"), 32, RegisterClass::GeneralPurpose, other),
    }
}

fn vector_reg(index: i32, width: i32) -> Register {
    let name = match width {
        32 => format!("s{}", index * 2),
        128 => format!("q{index}"),
        _ => format!("d{index}"),
    };
    Register::full(name, width, RegisterClass::Vector, index, None, 0, 0)
}

/// AAPCS32 caller-saved: r0–r3, r12 (ip), lr (x30), NZCV, d0–d7 / d16–d31.
fn arm32_caller_saved() -> Vec<Register> {
    let mut registers: Vec<Register> = Vec::new();
    for index in 0..4 {
        registers.push(core_reg(index));
    }
    registers.push(core_reg(12));
    registers.push(core_reg(14));
    for index in 0..8 {
        registers.push(vector_reg(index, 64));
    }
    for index in 16..32 {
        registers.push(vector_reg(index, 64));
    }
    registers.push(Register::new("nzcv", 4, RegisterClass::Flags));
    registers
}

/// The argument registers a call reads: r0–r3 then v0–v7 (s0–s15 / d0–d7).
fn arm32_call_argument_registers() -> Vec<Register> {
    let mut registers: Vec<Register> = Vec::new();
    for index in 0..4 {
        registers.push(core_reg(index));
    }
    for index in 0..8 {
        registers.push(vector_reg(index, 64));
    }
    registers
}

fn read_call_arguments(context: &mut Arm64LiftContext, evidence: &EvidenceSet) -> Vec<ValueId> {
    arm32_call_argument_registers()
        .iter()
        .map(|register| context.read_register(register, evidence))
        .collect()
}

fn attributes(instruction: &DecodedInstruction, family: &str) -> IndexMap<String, String> {
    let mut attributes: IndexMap<String, String> = IndexMap::new();
    attributes.insert("family".to_string(), family.to_string());
    attributes.insert("mnemonic".to_string(), instruction.normalized_mnemonic());
    if instruction.condition != ConditionCode::None {
        attributes.insert(
            "condition".to_string(),
            instruction.condition.as_str().to_string(),
        );
    }
    if let Some(target) = instruction.branch_target {
        attributes.insert("target".to_string(), format!("0x{target:X}"));
    }
    if let Some(operand_text) = instruction.operand_text.as_ref()
        && !operand_text.trim().is_empty()
    {
        attributes.insert("operand-text".to_string(), operand_text.clone());
    }
    if let Some(word) = instruction.raw_word {
        attributes.insert("raw-word".to_string(), format!("0x{word:08X}"));
    }
    if instruction.unpredictable {
        attributes.insert("unpredictable".to_string(), "true".to_string());
    }
    attributes
}

#[allow(clippy::too_many_arguments)]
fn emit(
    id: OperationId,
    instruction: &DecodedInstruction,
    opcode: MachineOpcode,
    inputs: Vec<ValueId>,
    outputs: Vec<ValueId>,
    memory_input: Option<khymics_core::ir::MemoryId>,
    memory_output: Option<khymics_core::ir::MemoryId>,
    memory_region: Option<MemoryRegion>,
    attributes: IndexMap<String, String>,
    evidence: EvidenceSet,
    input_modifier: OperandModifier,
) -> MachineOperation {
    MachineOperation::create(
        id,
        instruction.address,
        instruction.size,
        instruction.mnemonic.clone(),
        opcode,
        Some(inputs),
        Some(outputs),
        memory_input,
        memory_output,
        memory_region,
        Some(
            attributes
                .into_iter()
                .map(|(key, value)| (Arc::from(key), Arc::from(value)))
                .collect::<Vec<(Arc<str>, Arc<str>)>>(),
        ),
        Some(evidence),
        input_modifier,
    )
}

/// AArch32 `pc` reads are compile-time constants: `address + 8` in A32 and
/// `(address + 4) & ~3` in T32. Reading the `pc` register as an SSA live-in
/// instead leaves `add rX, pc, rY` / `ldr rX, [pc, ...]` unresolved.
fn pc_value(instruction: &DecodedInstruction) -> u64 {
    if instruction.thumb {
        (instruction.address + 4) & !3
    } else {
        instruction.address + 8
    }
}

fn read_arm32_register(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
    register: &Register,
    evidence: &EvidenceSet,
) -> ValueId {
    if register.name.eq_ignore_ascii_case("pc") {
        return context.constant(pc_value(instruction), 32, evidence);
    }
    context.read_register(register, evidence)
}

/// `Arm64LiftContext::read_operands` with AArch32 `pc` substituted by its
/// constant value.
fn read_operands_arm32(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
    operands: &[Operand],
    evidence: &EvidenceSet,
) -> Vec<ValueId> {
    let mut values: Vec<ValueId> = Vec::new();
    let mut index = 0usize;
    while index < operands.len() {
        let operand = &operands[index];
        match operand.kind {
            OperandKind::Register => {
                if let Some(register) = operand.register.as_ref() {
                    values.push(read_arm32_register(context, instruction, register, evidence));
                }
            }
            OperandKind::Immediate => {
                if let Some(value) = operand.immediate {
                    let mut immediate = value as u64;
                    if index + 1 < operands.len()
                        && let Some(shift) = immediate_shift_amount(&operands[index + 1])
                    {
                        immediate = immediate.wrapping_shl(shift as u32);
                        index += 1;
                    }
                    values.push(context.constant(immediate, 64, evidence));
                }
            }
            OperandKind::Memory => {
                if let Some(memory) = operand.memory.as_ref() {
                    if let Some(base) = memory.base.as_ref() {
                        values.push(read_arm32_register(context, instruction, base, evidence));
                    }
                    if let Some(index_register) = memory.index.as_ref() {
                        values.push(read_arm32_register(
                            context,
                            instruction,
                            index_register,
                            evidence,
                        ));
                    }
                    if memory.displacement != 0 {
                        values.push(context.constant(memory.displacement as u64, 64, evidence));
                    }
                }
            }
            OperandKind::Condition => values.push(context.read_flags(evidence)),
            OperandKind::Other => {
                if let Some(text) = operand.text.as_ref()
                    && let Some(register) = register_from_name(text.trim())
                {
                    values.push(read_arm32_register(context, instruction, &register, evidence));
                }
            }
            OperandKind::RegisterList => {}
        }
        index += 1;
    }
    values
}


fn operation_attribute<'a>(operation: &'a MachineOperation, key: &str) -> Option<&'a str> {
    operation
        .attributes
        .iter()
        .find(|(name, _)| name.as_ref() == key)
        .map(|(_, value)| value.as_ref())
}

fn operation_attribute_int(operation: &MachineOperation, key: &str) -> Option<i32> {
    operation_attribute(operation, key)?.parse::<i32>().ok()
}

fn attributes_as_strings(
    attributes: &IndexMap<Arc<str>, Arc<str>>,
) -> IndexMap<String, String> {
    attributes
        .iter()
        .map(|(key, value)| (key.to_string(), value.to_string()))
        .collect()
}

/// 谓词存储 `str{cond}`：读回目标旧值，写入值改成 `select(flags, new, old)`，
/// 再由同一地址的存储写回；下游 ConditionalAssignPass 会收成 `if (cond) field = …`。
fn lift_predicated_store(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
    base: MachineOperation,
    flags: ValueId,
    _snapshot: &std::collections::HashMap<String, ValueId>,
) -> Vec<MachineOperation> {
    let writeback = operation_attribute(&base, "writeback") == Some("true");
    let address_input = operation_attribute_int(&base, "addressInput").unwrap_or(1).max(1) as usize;
    let size = operation_attribute_int(&base, "size").unwrap_or(4);
    if writeback || base.inputs.len() <= address_input {
        return vec![base];
    }
    let word_size = if address_input == 1 {
        size
    } else if size == (address_input as i32) * 4 {
        4
    } else {
        return vec![base];
    };
    if !matches!(word_size, 1 | 2 | 4 | 8) {
        return vec![base];
    }
    let old_displacement = operation_attribute_int(&base, "displacement").unwrap_or(0);
    let base_inputs = base.inputs[address_input..].to_vec();
    let evidence = base.evidence.clone();
    let condition = instruction.condition.as_str().to_string();
    let mnemonic = instruction.normalized_mnemonic();
    let original_attributes = base.attributes.clone();
    let mut operations: Vec<MachineOperation> = Vec::new();
    let mut selected_values: Vec<ValueId> = Vec::new();
    for (index, value_input) in base.inputs[..address_input].iter().copied().enumerate() {
        let offset = index as i32 * word_size;
        let load_id = context.next_operation();
        let value_width = context
            .method
            .values
            .get(&value_input)
            .map(|value| value.width)
            .unwrap_or(word_size * 8)
            .max(word_size * 8);
        let old_value = context.temporary_value(
            value_width,
            MachineValueKind::OperationResult,
            load_id,
            &evidence,
        );
        let mut load_inputs = base_inputs.clone();
        if offset != 0 {
            if old_displacement != 0 {
                if let Some(last) = load_inputs.last_mut() {
                    *last = context.constant(
                        (old_displacement + offset) as u64,
                        64,
                        &evidence,
                    );
                }
            } else {
                load_inputs.push(context.constant(offset as u64, 64, &evidence));
            }
        }
        let mut load_attributes = attributes_as_strings(&original_attributes);
        load_attributes.remove("compound");
        load_attributes.remove("writeback");
        load_attributes.remove("writeback-offset");
        load_attributes.remove("post-index-reg-input");
        load_attributes.remove("valueInput");
        load_attributes.insert("addressInput".to_string(), "0".to_string());
        load_attributes.insert("size".to_string(), word_size.to_string());
        load_attributes.insert(
            "displacement".to_string(),
            (old_displacement + offset).to_string(),
        );
        if let Some(index_input) = load_attributes
            .get("indexInput")
            .and_then(|value| value.parse::<i32>().ok())
        {
            load_attributes.insert(
                "indexInput".to_string(),
                (index_input - address_input as i32).max(0).to_string(),
            );
        }
        let load = emit(
            load_id,
            instruction,
            MachineOpcode::Load,
            load_inputs,
            vec![old_value],
            base.memory_input,
            None,
            base.memory_region.clone(),
            load_attributes,
            evidence.clone(),
            OperandModifier::none(),
        );
        let select_id = context.next_operation();
        let selected = context.temporary_value(
            value_width,
            MachineValueKind::OperationResult,
            select_id,
            &evidence,
        );
        let mut select_attributes: IndexMap<String, String> = IndexMap::new();
        select_attributes.insert("family".to_string(), "predicated".to_string());
        select_attributes.insert("mnemonic".to_string(), mnemonic.clone());
        select_attributes.insert("condition".to_string(), condition.clone());
        let select = emit(
            select_id,
            instruction,
            MachineOpcode::Select,
            vec![flags, value_input, old_value],
            vec![selected],
            None,
            None,
            None,
            select_attributes,
            evidence.clone(),
            OperandModifier::none(),
        );
        operations.push(load);
        operations.push(select);
        selected_values.push(selected);
    }
    let store_id = context.next_operation();
    let mut store = base;
    store.id = store_id;
    let mut store_inputs = selected_values;
    store_inputs.extend(base_inputs);
    store.inputs = Arc::from(store_inputs);
    operations.push(store);
    operations
}

/// `lsl #N` / `lsr #N` / `asr #N` / `ror #N` modifier text → shift amount.
fn immediate_shift_amount(operand: &Operand) -> Option<i32> {
    if operand.kind != OperandKind::Other {
        return None;
    }
    let text = operand.text.as_deref()?.trim().to_ascii_lowercase();
    let rest = text.strip_prefix("lsl")?.trim();
    let digits = rest.strip_prefix('#')?.trim();
    let amount = if let Some(hex) = digits
        .strip_prefix("0x")
        .or_else(|| digits.strip_prefix("0X"))
    {
        i32::from_str_radix(hex, 16).ok()?
    } else {
        digits.parse::<i32>().ok()?
    };
    Some(amount).filter(|amount| (0..=31).contains(amount))
}

fn operand_register(operand: &Operand) -> Option<Register> {
    operand.register.clone()
}

fn register_operands(instruction: &DecodedInstruction) -> Vec<Register> {
    instruction
        .operands
        .iter()
        .filter(|operand| operand.kind == OperandKind::Register)
        .filter_map(operand_register)
        .collect()
}

fn memory_operand_index(instruction: &DecodedInstruction) -> Option<usize> {
    instruction
        .operands
        .iter()
        .position(|operand| operand.kind == OperandKind::Memory)
}

fn list_registers(instruction: &DecodedInstruction) -> Vec<Register> {
    Aarch32InstructionClassifier::register_list(instruction)
        .iter()
        .filter_map(|name| register_from_name(name))
        .collect()
}

/// Whether the instruction's operands are `(register list)` rather than
/// individual registers (push/pop/ldm/stm/vpush/vpop).
fn has_register_list(instruction: &DecodedInstruction) -> bool {
    instruction
        .operands
        .iter()
        .any(|operand| operand.kind == OperandKind::RegisterList)
}

impl Aarch32LiftSemantics {
    /// Predicated A32 instructions and T32 `IT` blocks execute conditionally:
    /// the value-producing operation is lifted normally and each destination
    /// register is then redefined as `Select(flags, new, old)`.
    pub fn lift_all(
        context: &mut Arm64LiftContext,
        instruction: &DecodedInstruction,
        outgoing: &[Arm64ControlFlowEdge],
    ) -> Vec<MachineOperation> {
        let kind = Aarch32InstructionClassifier::classify(instruction);
        let predicated = instruction.condition != ConditionCode::None
            && kind == Arm64FlowInstructionKind::Normal;
        if !predicated {
            return vec![Self::lift(context, instruction, outgoing)];
        }
        // 条件码读的是本指令执行前的 NZCV：带预测的 flag 写指令不能在 lift 之后才读。
        let condition_evidence = Arm64LiftContext::evidence_for(instruction, "predicate");
        let flags_before = context.read_flags(&condition_evidence);
        let snapshot = context.register_snapshot();
        let defined_before = context.defined_register_snapshot();
        let base = Self::lift(context, instruction, outgoing);
        if matches!(base.opcode, MachineOpcode::Nop) {
            return vec![base];
        }
        if base.opcode == MachineOpcode::Store {
            return lift_predicated_store(context, instruction, base, flags_before, &snapshot);
        }
        if base.opcode == MachineOpcode::Copy
            && operation_attribute(&base, "flags-copy") == Some("true")
            && !base.outputs.is_empty()
            && base.outputs.iter().all(|output| {
                context
                    .method
                    .values
                    .get(output)
                    .and_then(|value| value.register.as_deref())
                    == Some("nzcv")
            })
        {
            // `vmrs APSR_nzcv, FPSCR` 只是把已建模的 NZCV 拷回自己；条件执行仍是恒等。
            return vec![base];
        }
        let mut destinations: Vec<(String, i32, ValueId, bool)> = Vec::new();
        for output in base.outputs.iter().copied() {
            let Some(value) = context.method.values.get(&output) else {
                continue;
            };
            let Some(key) = value.register.as_ref().map(|key| key.to_string()) else {
                continue;
            };
            let had_previous = snapshot.contains_key(&key) || defined_before.contains(&key);
            let argument_register = matches!(key.as_str(), "x0" | "x1" | "x2" | "x3" | "sp");
            if !had_previous && key != "nzcv" && !argument_register {
                // 函数里从未定义过的暂存寄存器：条件不成立时旧值不可达（参数寄存器除外）。
                // 保留原写，不再造一条 `select(c, new, Unknown)` 把旧寄存器活进来。
                destinations.push((key, value.width.max(1), output, false));
                continue;
            }
            destinations.push((key, value.width.max(1), output, true));
        }
        if !destinations.iter().any(|(_, _, _, wrapped)| *wrapped) {
            return vec![base];
        }
        // 被预测指令本身写的是临时值；Select 再写回原寄存器。否则 SSA 构造
        // 按变量版本栈解析两个输入时，旧值会被解析成刚写的新值。
        for (key, _, output, wrapped) in destinations.iter() {
            if *wrapped
                && let Some(value) = context.method.values.get_mut(output)
            {
                value.register = Some(Arc::from(format!("pred:{key}")));
            }
        }
        let evidence = base.evidence.clone();
        let condition = instruction.condition.as_str().to_string();
        let mnemonic = instruction.normalized_mnemonic();
        let mut operations = vec![base];
        for (key, width, new_value, wrapped) in destinations {
            if !wrapped {
                continue;
            }
            let old_value = match snapshot.get(&key).copied() {
                Some(value) => value,
                None => context.read_previous_register(&key, width, &evidence),
            };
            let operation_id = context.next_operation();
            let output = context.redefine_register(&key, width, operation_id, &evidence);
            let mut select_attributes: IndexMap<String, String> = IndexMap::new();
            select_attributes.insert("family".to_string(), "predicated".to_string());
            select_attributes.insert("mnemonic".to_string(), mnemonic.clone());
            select_attributes.insert("condition".to_string(), condition.clone());
            operations.push(emit(
                operation_id,
                instruction,
                MachineOpcode::Select,
                vec![flags_before, new_value, old_value],
                vec![output],
                None,
                None,
                None,
                select_attributes,
                evidence.clone(),
                OperandModifier::none(),
            ));
        }
        operations
    }

    pub fn lift(
        context: &mut Arm64LiftContext,
        instruction: &DecodedInstruction,
        outgoing: &[Arm64ControlFlowEdge],
    ) -> MachineOperation {
        let mnemonic = instruction.normalized_mnemonic();
        let (base, suffix) = match mnemonic.split_once('.') {
            Some((base, suffix)) => (base, Some(suffix)),
            None => (mnemonic.as_str(), None),
        };

        let kind = Aarch32InstructionClassifier::classify(instruction);
        if kind != Arm64FlowInstructionKind::Normal {
            return lift_control_flow(context, instruction, outgoing, kind);
        }

        if let Some(operation) = lift_vfp_memory(context, instruction, base) {
            return operation;
        }
        if let Some(operation) = lift_neon_memory(context, instruction, base) {
            return operation;
        }
        if let Some(operation) = lift_block_memory(context, instruction, base) {
            return operation;
        }
        if let Some(operation) = lift_memory(context, instruction, base) {
            return operation;
        }
        if let Some(operation) = lift_vfp_data(context, instruction, base, suffix) {
            return operation;
        }

        match base {
            "nop" | "yield" | "wfe" | "wfi" | "sev" | "it" => {
                create_simple(context, instruction, MachineOpcode::Nop, "nop")
            }
            "mov" | "movs" => create_data(
                context,
                instruction,
                MachineOpcode::Copy,
                "move",
                DataFlags {
                    writes_flags: base == "movs",
                    ..DataFlags::default()
                },
            ),
            "movw" => create_data(
                context,
                instruction,
                MachineOpcode::Copy,
                "move-wide",
                DataFlags::default(),
            ),
            "movt" => create_data(
                context,
                instruction,
                MachineOpcode::Or,
                "move-top",
                DataFlags {
                    read_destination: true,
                    ..DataFlags::default()
                },
            ),
            "mvn" | "mvns" => create_data(
                context,
                instruction,
                MachineOpcode::Or,
                "not",
                DataFlags {
                    writes_flags: base == "mvns",
                    implicit_zero: true,
                    invert_right: true,
                    ..DataFlags::default()
                },
            ),
            "add" | "adds" | "addw" => create_data(
                context,
                instruction,
                MachineOpcode::Add,
                "add",
                DataFlags {
                    writes_flags: base == "adds",
                    ..DataFlags::default()
                },
            ),
            "adc" | "adcs" => create_pure_opaque(
                context,
                instruction,
                "carry-add",
                DataFlags {
                    writes_flags: base == "adcs",
                    reads_flags: true,
                    ..DataFlags::default()
                },
            ),
            "sub" | "subs" | "subw" => create_data(
                context,
                instruction,
                MachineOpcode::Subtract,
                "subtract",
                DataFlags {
                    writes_flags: base == "subs",
                    ..DataFlags::default()
                },
            ),
            "sbc" | "sbcs" => create_pure_opaque(
                context,
                instruction,
                "carry-subtract",
                DataFlags {
                    writes_flags: base == "sbcs",
                    reads_flags: true,
                    ..DataFlags::default()
                },
            ),
            "rsb" | "rsbs" | "rsc" | "rscs" => create_pure_opaque(
                context,
                instruction,
                "reverse-subtract",
                DataFlags {
                    writes_flags: base.ends_with('s'),
                    reads_flags: base.starts_with("rsc"),
                    ..DataFlags::default()
                },
            ),
            "neg" | "negs" => create_data(
                context,
                instruction,
                MachineOpcode::Subtract,
                "negate",
                DataFlags {
                    writes_flags: base == "negs",
                    implicit_zero: true,
                    ..DataFlags::default()
                },
            ),
            "and" | "ands" => create_data(
                context,
                instruction,
                MachineOpcode::And,
                "and",
                DataFlags {
                    writes_flags: base == "ands",
                    ..DataFlags::default()
                },
            ),
            "orr" | "orrs" => create_data(
                context,
                instruction,
                MachineOpcode::Or,
                "or",
                DataFlags {
                    writes_flags: base == "orrs",
                    ..DataFlags::default()
                },
            ),
            "orn" | "orns" => create_data(
                context,
                instruction,
                MachineOpcode::Or,
                "or-not",
                DataFlags {
                    writes_flags: base == "orns",
                    invert_right: true,
                    ..DataFlags::default()
                },
            ),
            "eor" | "eors" => create_data(
                context,
                instruction,
                MachineOpcode::Xor,
                "xor",
                DataFlags {
                    writes_flags: base == "eors",
                    ..DataFlags::default()
                },
            ),
            "bic" | "bics" => create_data(
                context,
                instruction,
                MachineOpcode::And,
                "bit-clear",
                DataFlags {
                    writes_flags: base == "bics",
                    invert_right: true,
                    ..DataFlags::default()
                },
            ),
            "cmp" | "cmn" | "tst" | "teq" => create_compare(context, instruction, base),
            "lsl" | "lsls" => create_shift(
                context,
                instruction,
                MachineOpcode::ShiftLeft,
                "shift-left",
                base == "lsls",
            ),
            "lsr" | "lsrs" => create_shift(
                context,
                instruction,
                MachineOpcode::LogicalShiftRight,
                "shift-right",
                base == "lsrs",
            ),
            "asr" | "asrs" => create_shift(
                context,
                instruction,
                MachineOpcode::ArithmeticShiftRight,
                "arithmetic-shift-right",
                base == "asrs",
            ),
            "ror" | "rors" | "rrx" | "rrxs" => create_pure_opaque(
                context,
                instruction,
                "rotate",
                DataFlags {
                    writes_flags: base.ends_with('s'),
                    reads_flags: base.starts_with("rrx"),
                    read_destination: instruction.operands.len() <= 2,
                    ..DataFlags::default()
                },
            ),
            "mul" | "muls" => create_data(
                context,
                instruction,
                MachineOpcode::Multiply,
                "multiply",
                DataFlags {
                    writes_flags: base == "muls",
                    ..DataFlags::default()
                },
            ),
            "mla" | "mlas" => create_data(
                context,
                instruction,
                MachineOpcode::Multiply,
                "madd",
                DataFlags {
                    writes_flags: base == "mlas",
                    ..DataFlags::default()
                },
            ),
            "mls" => create_data(
                context,
                instruction,
                MachineOpcode::Subtract,
                "msub",
                DataFlags::default(),
            ),
            "umull" | "smull" | "umlal" | "smlal" | "umaal" | "smlalbb" | "smlabb" | "smlatb"
            | "smlatt" | "smulbb" | "smulbt" | "smultb" | "smultt" | "smlawb" | "smlawt"
            | "smulwb" | "smulwt" | "usad8" | "usada8" | "smmla" | "smmls" | "smmul" => {
                create_long_multiply(context, instruction, base)
            }
            "sdiv" => create_data(
                context,
                instruction,
                MachineOpcode::SignedDivide,
                "signed-divide",
                DataFlags::default(),
            ),
            "udiv" => create_data(
                context,
                instruction,
                MachineOpcode::UnsignedDivide,
                "unsigned-divide",
                DataFlags::default(),
            ),
            "sxtb" | "sxth" | "sxtb16" => create_data(
                context,
                instruction,
                MachineOpcode::SignExtend,
                "sign-extend",
                DataFlags::default(),
            ),
            "uxtb" | "uxth" | "uxtb16" => create_data(
                context,
                instruction,
                MachineOpcode::ZeroExtend,
                "zero-extend",
                DataFlags::default(),
            ),
            "sxtab" | "sxtah" | "uxtab" | "uxtah" | "sxtab16" | "uxtab16" => {
                create_pure_opaque(context, instruction, "extend-add", DataFlags::default())
            }
            "rev" | "rev16" | "revsh" | "rbit" | "clz" | "cls" => {
                create_pure_opaque(context, instruction, "bitfield", DataFlags::default())
            }
            "bfi" | "bfc" => create_pure_opaque(
                context,
                instruction,
                "bitfield-insert",
                DataFlags {
                    read_destination: true,
                    ..DataFlags::default()
                },
            ),
            "ubfx" | "sbfx" | "ubfiz" | "sbfiz" => {
                create_pure_opaque(context, instruction, "bitfield-extract", DataFlags::default())
            }
            "adr" => create_data(
                context,
                instruction,
                MachineOpcode::Address,
                "address",
                DataFlags::default(),
            ),
            "dmb" | "dsb" | "isb" | "clrex" => create_memory_fence(context, instruction, base),
            "svc" | "bkpt" | "udf" | "hvc" | "smc" => create_opaque(context, instruction, "trap"),
            "mrs" | "msr" | "cpsid" | "cpsie" | "setend" => {
                create_pure_opaque(context, instruction, "system-register", DataFlags::default())
            }
            "sel" | "pkhbt" | "pkhtb" | "ssat" | "usat" | "qadd" | "qsub" | "qdadd" | "qdsub"
            | "ssat16" | "usat16" | "smlad" | "smlsd" | "smusd" | "usub8" | "ssub8" | "uadd8"
            | "sadd8" | "usub16" | "ssub16" | "uadd16" | "sadd16" | "uhadd8" | "shadd8"
            | "uhsub8" | "shsub8" | "usubaddx" | "saddsubx" | "usubadd16" | "saddsub16" => {
                create_pure_opaque(context, instruction, "parallel-arith", DataFlags::default())
            }
            _ => create_opaque(context, instruction, "未实现的 ARM32 指令族"),
        }
    }
}

// ---------------------------------------------------------------- helpers

fn create_simple(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
    opcode: MachineOpcode,
    family: &str,
) -> MachineOperation {
    let evidence = Arm64LiftContext::evidence_for(instruction, family);
    let attributes = attributes(instruction, family);
    emit(
        context.next_operation(),
        instruction,
        opcode,
        Vec::new(),
        Vec::new(),
        None,
        None,
        None,
        attributes,
        evidence,
        OperandModifier::none(),
    )
}

fn create_data(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
    opcode: MachineOpcode,
    family: &str,
    flags: DataFlags,
) -> MachineOperation {
    let evidence = Arm64LiftContext::evidence_for(instruction, family);
    let operation = context.next_operation();
    let destination_index = instruction
        .operands
        .iter()
        .position(|operand| operand.kind == OperandKind::Register);
    let destination: Vec<Register> = destination_index
        .and_then(|index| operand_register(&instruction.operands[index]))
        .into_iter()
        .collect();
    if opcode == MachineOpcode::Add
        && family == "add"
        && let Some(folded) = fold_pc_relative_add(context, instruction)
    {
        return folded;
    }
    let mut inputs: Vec<ValueId> = Vec::new();
    if flags.implicit_zero {
        let width = destination.first().map(|register| register.width).unwrap_or(32);
        inputs.push(context.constant(0, width, &evidence));
    }
    if flags.read_destination
        && let Some(target) = destination.first()
    {
        inputs.push(read_arm32_register(context, instruction, target, &evidence));
    }
    let rest: Vec<Operand> = instruction
        .operands
        .iter()
        .enumerate()
        .filter(|(index, _)| Some(*index) != destination_index)
        .map(|(_, operand)| operand.clone())
        .collect();
    inputs.extend(read_operands_arm32(context, instruction, &rest, &evidence));
    // Exarmo's FlagEffect gives the exact NZCV reads/writes from Arm's
    // pseudocode; the mnemonic heuristic is only the fallback for synthetic
    // instructions without decoder metadata.
    let (writes_flags, reads_flags) = if instruction.has_exarmo_metadata() {
        let condition_flags: u8 = if instruction.condition == ConditionCode::None {
            0
        } else {
            0b1111
        };
        let reads = instruction.flags_reads & !condition_flags;
        // Exarmo groups the shifted-register encodings: MovRA1/AddRA1/... all
        // report the carry read of the RRX form even when no shift is encoded.
        // Carry is only really read by adc/sbc/rsc and an rrx shift.
        let carry_only = reads == 0b0010;
        let reads_carry = carry_only && reads_carry_flag(instruction);
        (
            instruction.flags_writes != 0,
            if carry_only { reads_carry } else { reads != 0 },
        )
    } else {
        (flags.writes_flags, flags.reads_flags)
    };
    if reads_flags {
        inputs.push(context.read_flags(&evidence));
    }

    let mut outputs: Vec<ValueId> = Vec::new();
    outputs.extend(context.write_registers(&destination, operation, &evidence));
    if writes_flags {
        outputs.push(context.write_flags(operation, &evidence));
    }

    let mut attributes = attributes(instruction, family);
    if flags.invert_right {
        attributes.insert("invert-rhs".to_string(), "true".to_string());
    }
    if writes_flags {
        attributes.insert("writes-flags".to_string(), "true".to_string());
    }
    if Arm64LiftContext::has_immediate_shift(&instruction.operands) {
        attributes.insert("immediate-shift".to_string(), "true".to_string());
    }
    emit(
        operation,
        instruction,
        opcode,
        inputs,
        outputs,
        None,
        None,
        None,
        attributes,
        evidence,
        Arm64LiftContext::extract_register_modifier(&instruction.operands),
    )
}

/// Whether the instruction truly reads the carry flag: `adc`/`sbc`/`rsc`
/// (and their flag-setting forms) or any `rrx` shift.
fn reads_carry_flag(instruction: &DecodedInstruction) -> bool {
    let mnemonic = instruction.normalized_mnemonic();
    let base = mnemonic.split('.').next().unwrap_or(mnemonic.as_str());
    if matches!(
        base,
        "adc" | "adcs" | "sbc" | "sbcs" | "rsc" | "rscs" | "rrx" | "rrxs"
    ) {
        return true;
    }
    instruction
        .operand_text
        .as_deref()
        .is_some_and(|text| text.to_ascii_lowercase().contains("rrx"))
}

fn create_pure_opaque(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
    family: &str,
    flags: DataFlags,
) -> MachineOperation {
    let mut operation = create_data(
        context,
        instruction,
        MachineOpcode::Opaque,
        family,
        DataFlags {
            writes_flags: flags.writes_flags,
            reads_flags: flags.reads_flags,
            read_destination: flags.read_destination,
            implicit_zero: flags.implicit_zero,
            invert_right: false,
        },
    );
    Arc::make_mut(&mut operation.attributes)
        .insert(Arc::from("memory.effects"), Arc::from("none"));
    operation
}

fn create_compare(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
    base: &str,
) -> MachineOperation {
    let family = match base {
        "cmn" => "integer-compare-add",
        "tst" => "bit-test",
        "teq" => "bit-test-xor",
        _ => "integer-compare",
    };
    let evidence = Arm64LiftContext::evidence_for(instruction, family);
    let operation = context.next_operation();
    let mut attributes = attributes(instruction, family);
    match base {
        "cmn" => attributes.insert("comparison-operation".to_string(), "add".to_string()),
        "tst" => attributes.insert("comparison-operation".to_string(), "and".to_string()),
        "teq" => attributes.insert("comparison-operation".to_string(), "xor".to_string()),
        _ => None,
    };
    if Arm64LiftContext::has_immediate_shift(&instruction.operands) {
        attributes.insert("immediate-shift".to_string(), "true".to_string());
    }
    let compare_operands: Vec<Operand> = instruction.operands.clone();
    emit(
        operation,
        instruction,
        MachineOpcode::Compare,
        read_operands_arm32(context, instruction, &compare_operands, &evidence),
        vec![context.write_flags(operation, &evidence)],
        None,
        None,
        None,
        attributes,
        evidence,
        Arm64LiftContext::extract_register_modifier(&instruction.operands),
    )
}

fn create_shift(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
    opcode: MachineOpcode,
    family: &str,
    writes_flags: bool,
) -> MachineOperation {
    let two_operand = instruction
        .operands
        .iter()
        .filter(|operand| matches!(operand.kind, OperandKind::Register | OperandKind::Immediate))
        .count()
        <= 2
        && instruction
            .operands
            .iter()
            .filter(|operand| operand.kind == OperandKind::Register)
            .count()
            == 1;
    create_data(
        context,
        instruction,
        opcode,
        family,
        DataFlags {
            writes_flags,
            read_destination: two_operand,
            ..DataFlags::default()
        },
    )
}

fn create_long_multiply(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
    base: &str,
) -> MachineOperation {
    let family = match base {
        "umull" | "smull" => base,
        "umlal" | "smlal" => "multiply-accumulate-long",
        _ => "multiply",
    };
    let evidence = Arm64LiftContext::evidence_for(instruction, family);
    let operation = context.next_operation();
    let registers = register_operands(instruction);
    let destinations: Vec<Register> = registers.iter().take(2).cloned().collect();
    let sources: Vec<Operand> = instruction
        .operands
        .iter()
        .skip(if destinations.len() == 2 { 2 } else { 1 })
        .cloned()
        .collect();
    let mut inputs = context.read_operands(&sources, &evidence);
    if destinations.len() == 2 && matches!(base, "umlal" | "smlal" | "umaal") {
        for register in &destinations {
            inputs.push(context.read_register(register, &evidence));
        }
    }
    let outputs = context.write_registers(&destinations, operation, &evidence);
    let mut attributes = attributes(instruction, family);
    if base.ends_with('l') || base == "umaal" {
        attributes.insert("accumulate".to_string(), "true".to_string());
    }
    if base.starts_with('s') {
        attributes.insert("signed".to_string(), "true".to_string());
    }
    emit(
        operation,
        instruction,
        MachineOpcode::Multiply,
        inputs,
        outputs,
        None,
        None,
        None,
        attributes,
        evidence,
        OperandModifier::none(),
    )
}

fn create_memory_fence(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
    base: &str,
) -> MachineOperation {
    let evidence = Arm64LiftContext::evidence_for(instruction, "memory-fence");
    let mut attributes = attributes(instruction, "memory-fence");
    attributes.insert("fence".to_string(), base.to_string());
    let memory_input = context.memory();
    let memory_output = context.advance_memory();
    emit(
        context.next_operation(),
        instruction,
        MachineOpcode::Opaque,
        Vec::new(),
        Vec::new(),
        Some(memory_input),
        Some(memory_output),
        Some(MemoryRegion::UnknownHeap),
        attributes,
        evidence,
        OperandModifier::none(),
    )
}

fn create_opaque(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
    reason: &str,
) -> MachineOperation {
    let evidence = Arm64LiftContext::evidence_for(instruction, "opaque");
    let operation = context.next_operation();
    let mnemonic = instruction.normalized_mnemonic();
    let base = mnemonic.split('.').next().unwrap_or(mnemonic.as_str());
    let touches_memory = instruction
        .operands
        .iter()
        .any(|operand| operand.kind == OperandKind::Memory);
    let is_store_like = matches!(
        base,
        "str" | "strb" | "strh" | "strd" | "stm" | "stmia" | "stmea" | "stmib" | "stmda"
            | "stmdb" | "stmfd" | "push" | "vpush" | "vstm" | "vstmia" | "vstmdb" | "vst1"
            | "vst2" | "vst3" | "vst4"
    );
    // Only the instruction's real destination registers may be written: writing
    // every register turns one unknown NEON/VFP op into a full SSA wipe.
    let primary_destinations: Vec<Register> = if is_store_like {
        Vec::new()
    } else {
        register_operands(instruction).into_iter().take(1).collect()
    };
    let mut destination: Vec<Register> = primary_destinations.clone();
    let write_back = instruction.operands.iter().any(|operand| {
        operand
            .memory
            .as_ref()
            .is_some_and(|memory| memory.write_back)
    }) || instruction
        .operand_text
        .as_deref()
        .is_some_and(|text| text.contains('!'));
    if write_back && let Some(base_register) = memory_base_register(instruction) {
        if !destination
            .iter()
            .any(|register| register.name == base_register.name)
        {
            destination.push(base_register);
        }
    }
    let mut attributes = attributes(instruction, "opaque");
    attributes.insert("opaque-reason".to_string(), reason.to_string());
    if write_back {
        attributes.insert("writeback".to_string(), "true".to_string());
    }
    attributes.insert(
        "clobbers".to_string(),
        if destination.is_empty() {
            "none".to_string()
        } else {
            destination
                .iter()
                .map(|register| register.canonical_name())
                .collect::<Vec<_>>()
                .join(",")
        },
    );
    let memory_input = if touches_memory {
        Some(context.memory())
    } else {
        None
    };
    let memory_output = if touches_memory && is_store_like {
        Some(context.advance_memory())
    } else {
        None
    };
    let region = if touches_memory {
        Some(Arm64LiftContext::get_memory_region(instruction))
    } else {
        None
    };
    let read_all_operands = primary_destinations.is_empty()
        || (primary_destinations.len() == 1 && instruction.operands.len() == 1);
    let input_operands: Vec<Operand> = if read_all_operands {
        instruction.operands.clone()
    } else {
        instruction
            .operands
            .iter()
            .skip(primary_destinations.len())
            .cloned()
            .collect()
    };
    let inputs = read_operands_arm32(context, instruction, &input_operands, &evidence);
    emit(
        operation,
        instruction,
        MachineOpcode::Opaque,
        inputs,
        context.write_registers(&destination, operation, &evidence),
        memory_input,
        memory_output,
        region,
        attributes,
        evidence,
        OperandModifier::none(),
    )
}

fn memory_base_register(instruction: &DecodedInstruction) -> Option<Register> {
    if let Some(memory) = instruction
        .operands
        .iter()
        .find_map(|operand| operand.memory.as_ref())
    {
        return memory.base.clone();
    }
    register_operands(instruction).into_iter().next()
}

// ---------------------------------------------------------- control flow

fn set_flow_attributes(
    attributes: &mut IndexMap<String, String>,
    outgoing: &[Arm64ControlFlowEdge],
) {
    let mut targets: Vec<String> = Vec::new();
    for edge in outgoing {
        if let Some(target) = edge.native_target {
            targets.push(format!("0x{target:X}"));
        }
    }
    if !targets.is_empty() {
        attributes.insert("flow-targets".to_string(), targets.join(","));
    }
}

fn lift_control_flow(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
    outgoing: &[Arm64ControlFlowEdge],
    kind: Arm64FlowInstructionKind,
) -> MachineOperation {
    match kind {
        Arm64FlowInstructionKind::Conditional => {
            create_conditional_branch(context, instruction, outgoing)
        }
        Arm64FlowInstructionKind::DirectBranch => {
            create_branch(context, instruction, outgoing, false)
        }
        Arm64FlowInstructionKind::IndirectBranch => {
            create_branch(context, instruction, outgoing, true)
        }
        Arm64FlowInstructionKind::DirectCall => create_call(context, instruction, outgoing, false),
        Arm64FlowInstructionKind::IndirectCall => create_call(context, instruction, outgoing, true),
        Arm64FlowInstructionKind::Return => create_return(context, instruction),
        Arm64FlowInstructionKind::Normal => create_opaque(context, instruction, "无法分类的控制流"),
    }
}

fn create_conditional_branch(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
    outgoing: &[Arm64ControlFlowEdge],
) -> MachineOperation {
    let evidence = Arm64LiftContext::evidence_for(instruction, "conditional-branch");
    let mnemonic = instruction.normalized_mnemonic();
    let mut inputs: Vec<ValueId> = Vec::new();
    if mnemonic == "cbz" || mnemonic == "cbnz" {
        let operands: Vec<Operand> = instruction.operands.iter().take(1).cloned().collect();
        inputs.extend(read_operands_arm32(context, instruction, &operands, &evidence));
    } else {
        inputs.push(context.read_flags(&evidence));
    }
    let mut attributes = attributes(instruction, "conditional-branch");
    set_flow_attributes(&mut attributes, outgoing);
    attributes.insert("true-edge".to_string(), "branch-target".to_string());
    attributes.insert("false-edge".to_string(), "fallthrough".to_string());
    emit(
        context.next_operation(),
        instruction,
        MachineOpcode::ConditionalBranch,
        inputs,
        Vec::new(),
        None,
        None,
        None,
        attributes,
        evidence,
        OperandModifier::none(),
    )
}

fn create_branch(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
    outgoing: &[Arm64ControlFlowEdge],
    indirect: bool,
) -> MachineOperation {
    let tail_call = outgoing
        .iter()
        .any(|edge| edge.kind == Arm64ControlFlowEdgeKind::TailCall);
    let family = if tail_call {
        "tail-call"
    } else if indirect {
        "indirect-branch"
    } else {
        "branch"
    };
    let evidence = Arm64LiftContext::evidence_for(instruction, family);
    let mut attributes = attributes(instruction, family);
    attributes.insert(
        "indirect".to_string(),
        if indirect { "true" } else { "false" }.to_string(),
    );
    set_flow_attributes(&mut attributes, outgoing);
    let mut inputs: Vec<ValueId> = Vec::new();
    if tail_call {
        attributes.insert("abi".to_string(), "AAPCS32".to_string());
        attributes.insert(
            "argument-registers".to_string(),
            "x0-x3,v0-v7".to_string(),
        );
        inputs.extend(read_call_arguments(context, &evidence));
    }
    if indirect {
        attributes.insert("target-input-index".to_string(), inputs.len().to_string());
        let operands: Vec<Operand> = instruction
            .operands
            .iter()
            .filter(|operand| operand.kind == OperandKind::Register)
            .cloned()
            .collect();
        inputs.extend(read_operands_arm32(context, instruction, &operands, &evidence));
    }
    emit(
        context.next_operation(),
        instruction,
        if tail_call {
            MachineOpcode::TailCall
        } else if indirect {
            MachineOpcode::IndirectBranch
        } else {
            MachineOpcode::Branch
        },
        inputs,
        Vec::new(),
        if tail_call {
            Some(context.memory())
        } else {
            None
        },
        None,
        if tail_call {
            Some(MemoryRegion::UnknownHeap)
        } else {
            None
        },
        attributes,
        evidence,
        OperandModifier::none(),
    )
}

fn create_call(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
    outgoing: &[Arm64ControlFlowEdge],
    indirect: bool,
) -> MachineOperation {
    let evidence = Arm64LiftContext::evidence_for(instruction, "call");
    let operation = context.next_operation();
    let mut attributes = attributes(instruction, "call");
    attributes.insert(
        "indirect".to_string(),
        if indirect { "true" } else { "false" }.to_string(),
    );
    attributes.insert("abi".to_string(), "AAPCS32".to_string());
    set_flow_attributes(&mut attributes, outgoing);

    if !indirect
        && let Some(empty_kind) = empty_ret_callee(context, instruction)
        && empty_kind == EmptyRetCallKind::Void
    {
        attributes.insert("clobbers".to_string(), "x30".to_string());
        attributes.insert("result-registers".to_string(), "none".to_string());
        attributes.insert("empty-ret".to_string(), "true".to_string());
        attributes.insert("memory.effects".to_string(), "none".to_string());
        return emit(
            operation,
            instruction,
            MachineOpcode::Call,
            Vec::new(),
            context.write_registers(&[core_reg(14)], operation, &evidence),
            None,
            None,
            None,
            attributes,
            evidence,
            OperandModifier::none(),
        );
    }

    let memory_input = context.memory();
    let memory_output = context.advance_memory();
    attributes.insert(
        "clobbers".to_string(),
        "x0-x3,x12,x30,v0-v7,v16-v31,nzcv,memory".to_string(),
    );
    attributes.insert("argument-registers".to_string(), "x0-x3,v0-v7".to_string());
    attributes.insert("result-registers".to_string(), "x0,x1,v0".to_string());
    let mut inputs = read_call_arguments(context, &evidence);
    if indirect {
        attributes.insert("target-input-index".to_string(), inputs.len().to_string());
        let operands: Vec<Operand> = instruction
            .operands
            .iter()
            .filter(|operand| operand.kind == OperandKind::Register)
            .cloned()
            .collect();
        inputs.extend(read_operands_arm32(context, instruction, &operands, &evidence));
    }
    emit(
        operation,
        instruction,
        MachineOpcode::Call,
        inputs,
        context.write_registers(&arm32_caller_saved(), operation, &evidence),
        Some(memory_input),
        Some(memory_output),
        Some(MemoryRegion::UnknownHeap),
        attributes,
        evidence,
        OperandModifier::none(),
    )
}

/// Whether the callee is an empty `bx lr` stub (a merged-away empty method).
fn empty_ret_callee(
    context: &Arm64LiftContext,
    instruction: &DecodedInstruction,
) -> Option<EmptyRetCallKind> {
    let target = instruction.branch_target?;
    let read = context.read_instruction.as_ref()?;
    let read: &(dyn Fn(u64) -> Option<u32> + Send + Sync) = &**read;
    // Only a `bx lr` (A32 0xE12FFF1E, T32 0x4770) or `mov pc, lr` stub is an
    // empty method: without checking the target's own instruction every direct
    // call would look empty.
    let first = read(target & !1)?;
    let is_empty_stub =
        first == 0xE12F_FF1E || first == 0xE1A0_F00E || (first & 0xFFFF) == 0x4770;
    if !is_empty_stub {
        return None;
    }
    let kind = match context.classify_empty_ret.as_ref() {
        Some(classify) => {
            let classify: &(dyn Fn(u64) -> EmptyRetCallKind + Send + Sync) = &**classify;
            classify(target)
        }
        None => EmptyRetCallKind::Void,
    };
    if kind == EmptyRetCallKind::Void {
        Some(kind)
    } else {
        None
    }
}

fn create_return(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
) -> MachineOperation {
    let evidence = Arm64LiftContext::evidence_for(instruction, "return");
    let mut attributes = attributes(instruction, "return");
    attributes.insert("return-address-register".to_string(), "x30".to_string());
    // AAPCS32 softfp returns r0 (scalars, sret), r0:r1 (64-bit / 9-16 byte
    // aggregates) and HFA lanes in r0-r3, so the candidates are the first four
    // core argument registers; the indices match the lowering's return layout.
    attributes.insert(
        "return-register-candidates".to_string(),
        "x0,x1,x2,x3".to_string(),
    );
    let inputs = vec![
        context.read_register(&core_reg(0), &evidence),
        context.read_register(&core_reg(1), &evidence),
        context.read_register(&core_reg(2), &evidence),
        context.read_register(&core_reg(3), &evidence),
    ];
    emit(
        context.next_operation(),
        instruction,
        MachineOpcode::Return,
        inputs,
        Vec::new(),
        None,
        None,
        None,
        attributes,
        evidence,
        OperandModifier::none(),
    )
}

// --------------------------------------------------------------- memory

fn access_size(base: &str) -> i32 {
    match base {
        "ldrb" | "strb" | "ldrsb" | "ldrexb" | "strexb" => 1,
        "ldrh" | "strh" | "ldrsh" | "ldrexh" | "strexh" => 2,
        "ldrd" | "strd" | "ldrexd" | "strexd" => 8,
        _ => 4,
    }
}

fn is_load_mnemonic(base: &str) -> bool {
    base.starts_with("ldr") || base == "pop" || base.starts_with("ldm") || base.starts_with("vld")
}

/// `ldr rX, <literal>` / `ldrd rX, rY, <literal>`: exarmo resolves the
/// pc-relative literal pool address into the immediate operand, so the load is
/// an absolute address with no memory operand.
fn lift_literal_load(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
    base: &str,
) -> Option<MachineOperation> {
    if !is_load_mnemonic(base)
        || base == "push"
        || base == "pop"
        || base.starts_with("ldm")
        || base.starts_with("stm")
        || memory_operand_index(instruction).is_some()
    {
        return None;
    }
    let address = instruction
        .operands
        .iter()
        .find(|operand| operand.kind == OperandKind::Immediate)
        .and_then(|operand| operand.immediate)?;
    if address < 0 {
        return None;
    }
    let size = access_size(base);
    let evidence = Arm64LiftContext::evidence_for(instruction, "load");
    let operation = context.next_operation();
    let destination_count = if size == 8 { 2 } else { 1 };
    let destinations: Vec<Register> = register_operands(instruction)
        .into_iter()
        .take(destination_count)
        .collect();
    if destinations.is_empty() {
        return None;
    }
    if size == 4
        && destinations.len() == 1
        && let Some(read) = context.read_constant.clone()
        && let Some(word) = read(address as u64)
    {
        let inputs = vec![context.constant(word as u64, 32, &evidence)];
        let outputs = context.write_registers(&destinations, operation, &evidence);
        context.set_known_constant(&destinations[0].canonical_name(), word as u64);
        let mut attributes = attributes(instruction, "move");
        attributes.insert("literal-pool".to_string(), "true".to_string());
        attributes.insert("literal-value".to_string(), format!("0x{word:08X}"));
        return Some(emit(
            operation,
            instruction,
            MachineOpcode::Copy,
            inputs,
            outputs,
            None,
            None,
            None,
            attributes,
            evidence,
            OperandModifier::none(),
        ));
    }
    let inputs = vec![context.constant(address as u64, 32, &evidence)];
    let outputs = context.write_registers(&destinations, operation, &evidence);
    let memory_input = context.memory();
    let mut attributes = attributes(instruction, "load");
    attributes.insert("addressInput".to_string(), "0".to_string());
    attributes.insert("size".to_string(), size.to_string());
    attributes.insert("displacement".to_string(), "0".to_string());
    attributes.insert("literal-pool".to_string(), "true".to_string());
    if size == 8 {
        attributes.insert("compound".to_string(), "true".to_string());
    }
    Some(emit(
        operation,
        instruction,
        MachineOpcode::Load,
        inputs,
        outputs,
        Some(memory_input),
        None,
        Some(MemoryRegion::Global),
        attributes,
        evidence,
        OperandModifier::none(),
    ))
}

fn lift_memory(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
    base: &str,
) -> Option<MachineOperation> {
    let load = is_load_mnemonic(base);
    let store = base.starts_with("str") || base == "push" || base.starts_with("stm");
    if !load && !store {
        return None;
    }
    if base == "push" || base == "pop" || base.starts_with("ldm") || base.starts_with("stm") {
        return None;
    }
    if let Some(literal) = lift_literal_load(context, instruction, base) {
        return Some(literal);
    }
    let family = if load { "load" } else { "store" };
    let evidence = Arm64LiftContext::evidence_for(instruction, family);
    let operation = context.next_operation();
    let mem_index = memory_operand_index(instruction)?;
    let memory = instruction.operands[mem_index].memory.as_ref()?;
    let size = access_size(base);

    let destination_count = if load {
        if size == 8 { 2 } else { 1 }
    } else {
        0
    };
    let mut destinations: Vec<Register> = register_operands(instruction)
        .into_iter()
        .take(destination_count)
        .collect();
    let write_back = memory.write_back;
    if write_back {
        if let Some(base_register) = memory.base.as_ref() {
            destinations.push(base_register.clone());
        }
    }

    // Address operands: the memory operand and the base/index registers it
    // reads. Value operands (stores) come first in the input list, matching
    // the arm64 `addressInput`/`valueInput` convention.
    let mut inputs: Vec<ValueId> = Vec::new();
    let value_registers: Vec<Register> = if store {
        register_operands(instruction)
    } else {
        Vec::new()
    };
    let address_input = value_registers.len() as i32;
    for register in &value_registers {
        inputs.push(context.read_register(register, &evidence));
    }
    let base_register = memory.base.clone();
    let base_is_pc = base_register
        .as_ref()
        .is_some_and(|register| register.name.eq_ignore_ascii_case("pc"));
    let mut displacement = memory.displacement;
    let mut folded_index = false;
    if base_is_pc {
        // `[pc, #imm]` is an absolute address: fold pc + displacement into a constant.
        // `[pc, rX]` with a literal-pool offset in `rX` is the same form: fold
        // the register offset too so the resulting address reaches the
        // metadata-usage resolver as one constant.
        let mut address = pc_value(instruction)
            .wrapping_add(memory.displacement as u64)
            & 0xFFFF_FFFF;
        if memory.shift == 0
            && !memory.subtract_index
            && let Some(index_register) = memory.index.as_ref()
            && let Some(offset) = context.known_constant(&index_register.canonical_name())
        {
            address = address.wrapping_add(offset) & 0xFFFF_FFFF;
            folded_index = true;
        }
        inputs.push(context.constant(address, 32, &evidence));
        displacement = 0;
    } else if let Some(base_register) = base_register.as_ref() {
        inputs.push(read_arm32_register(context, instruction, base_register, &evidence));
    }
    let mut index_input = None;
    let mut post_index_register_input = None;
    if let Some(index_register) = memory.index.as_ref() {
        if memory.post_indexed {
            post_index_register_input = Some(inputs.len() as i32);
            inputs.push(read_arm32_register(context, instruction, index_register, &evidence));
        } else if !folded_index {
            index_input = Some(inputs.len() as i32);
            inputs.push(read_arm32_register(context, instruction, index_register, &evidence));
        }
    }
    if memory.post_indexed {
        displacement = 0;
    }
    if displacement != 0 {
        inputs.push(context.constant(displacement as u64, 64, &evidence));
    }

    let outputs = context.write_registers(&destinations, operation, &evidence);

    let memory_input = context.memory();
    let memory_output = if load {
        None
    } else {
        Some(context.advance_memory())
    };
    let mut attributes = attributes(instruction, family);
    attributes.insert("addressInput".to_string(), address_input.to_string());
    if let Some(base_register) = base_register.as_ref()
        && !base_is_pc
    {
        attributes.insert(
            "base-register".to_string(),
            base_register.canonical_name(),
        );
    }
    if let Some(index_input) = index_input {
        attributes.insert("indexInput".to_string(), index_input.to_string());
        attributes.insert("index-shift".to_string(), memory.shift.to_string());
        if memory.extend_kind != OperandShiftKind::None {
            attributes.insert(
                "index-extend".to_string(),
                shift_kind_str(memory.extend_kind).to_string(),
            );
        }
        if memory.subtract_index {
            attributes.insert("index-subtract".to_string(), "true".to_string());
        }
    }
    if !load {
        attributes.insert("valueInput".to_string(), "0".to_string());
    }
    if base.starts_with("ldrex") || base.starts_with("strex") {
        attributes.insert("atomic".to_string(), "exclusive".to_string());
    }
    attributes.insert("size".to_string(), size.to_string());
    if size == 8 {
        attributes.insert("compound".to_string(), "true".to_string());
    }
    if write_back {
        attributes.insert("writeback".to_string(), "true".to_string());
        attributes.insert("writeback-offset".to_string(), memory.displacement.to_string());
        if let Some(post_index_register_input) = post_index_register_input {
            attributes.insert(
                "post-index-reg-input".to_string(),
                post_index_register_input.to_string(),
            );
        }
    }
    attributes.insert("displacement".to_string(), displacement.to_string());

    Some(emit(
        operation,
        instruction,
        if load {
            MachineOpcode::Load
        } else {
            MachineOpcode::Store
        },
        inputs,
        outputs,
        Some(memory_input),
        memory_output,
        Some(Arm64LiftContext::get_memory_region(instruction)),
        attributes,
        evidence,
        OperandModifier::none(),
    ))
}

/// `add rD, pc, rM` where `rM` holds a folded literal-pool offset, or
/// `add rD, pc, #imm`: the address is a compile-time constant.
fn fold_pc_relative_add(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
) -> Option<MachineOperation> {
    let operands = &instruction.operands;
    let destination = operands
        .first()
        .filter(|operand| operand.kind == OperandKind::Register)
        .and_then(operand_register)?;
    let sources: Vec<&Operand> = operands.iter().skip(1).collect();
    if sources.len() != 2 {
        return None;
    }
    let is_pc = |operand: &&Operand| {
        operand.kind == OperandKind::Register
            && operand
                .register
                .as_ref()
                .is_some_and(|register| register.name.eq_ignore_ascii_case("pc"))
    };
    let pc_index = if is_pc(&sources[0]) {
        0
    } else if is_pc(&sources[1]) {
        1
    } else {
        return None;
    };
    let other = sources[1 - pc_index];
    let offset = match other.kind {
        OperandKind::Immediate => other.immediate? as u64,
        OperandKind::Register => {
            let register = other.register.as_ref()?;
            context.known_constant(&register.canonical_name())?
        }
        _ => return None,
    };
    let address = pc_value(instruction).wrapping_add(offset) & 0xFFFF_FFFF;
    let evidence = Arm64LiftContext::evidence_for(instruction, "address");
    let operation = context.next_operation();
    let inputs = vec![context.constant(address, 32, &evidence)];
    let outputs = context.write_registers(&[destination.clone()], operation, &evidence);
    context.set_known_constant(&destination.canonical_name(), address);
    let mut attributes = attributes(instruction, "address");
    attributes.insert("literal-address".to_string(), format!("0x{address:X}"));
    Some(emit(
        operation,
        instruction,
        MachineOpcode::Copy,
        inputs,
        outputs,
        None,
        None,
        None,
        attributes,
        evidence,
        OperandModifier::none(),
    ))
}

fn shift_kind_str(kind: OperandShiftKind) -> &'static str {
    match kind {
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
        OperandShiftKind::None => "none",
    }
}

/// `{dN, dN+1}` with even `N` is the single 128-bit register `q(N/2)`.
fn neon_register_pair(registers: &[Register]) -> Option<Register> {
    if registers.len() != 2 {
        return None;
    }
    let first = &registers[0];
    let second = &registers[1];
    if first.class != RegisterClass::Vector
        || second.class != RegisterClass::Vector
        || first.width != 64
        || second.width != 64
    {
        return None;
    }
    let first_number = first.name.strip_prefix('d')?.parse::<i32>().ok()?;
    let second_number = second.name.strip_prefix('d')?.parse::<i32>().ok()?;
    if first_number % 2 != 0 || second_number != first_number + 1 {
        return None;
    }
    Some(Register::full(
        format!("q{}", first_number / 2),
        128,
        RegisterClass::Vector,
        first_number,
        None,
        0,
        0,
    ))
}

/// NEON element/block loads and stores (`vld1.8 {d16, d17}, [r0]`,
/// `vst1.32 {d0, d1}, [r1]!`): one memory access of the listed registers.
fn lift_neon_memory(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
    base: &str,
) -> Option<MachineOperation> {
    let load = matches!(base, "vld1" | "vld2" | "vld3" | "vld4");
    let store = matches!(base, "vst1" | "vst2" | "vst3" | "vst4");
    if !load && !store {
        return None;
    }
    let registers = list_registers(instruction);
    if registers.is_empty() {
        return None;
    }
    let size: i32 = registers
        .iter()
        .map(|register| (register.width / 8).max(1))
        .sum();
    let memory = instruction
        .operands
        .iter()
        .find_map(|operand| operand.memory.as_ref())?;
    let base_register = memory.base.clone()?;
    let family = if load { "load-block" } else { "store-block" };
    let evidence = Arm64LiftContext::evidence_for(instruction, family);
    let operation = context.next_operation();
    let pair_register = neon_register_pair(&registers);
    let mut inputs: Vec<ValueId> = Vec::new();
    if store {
        let paired = pair_register.as_ref().filter(|register| {
            context.register_width(&register.canonical_name()) == Some(register.width)
        });
        if let Some(register) = paired {
            inputs.push(context.read_register(register, &evidence));
        } else {
            for register in &registers {
                inputs.push(context.read_register(register, &evidence));
            }
        }
    }
    let address_input = inputs.len() as i32;
    inputs.push(read_arm32_register(
        context,
        instruction,
        &base_register,
        &evidence,
    ));
    let mut post_index_register_input = None;
    if memory.post_indexed
        && let Some(index_register) = memory.index.as_ref()
    {
        post_index_register_input = Some(inputs.len() as i32);
        inputs.push(read_arm32_register(
            context,
            instruction,
            index_register,
            &evidence,
        ));
    }
    let address_displacement = if memory.post_indexed {
        0
    } else {
        memory.displacement
    };
    if address_displacement != 0 {
        inputs.push(context.constant(address_displacement as u64, 64, &evidence));
    }
    let mut destinations: Vec<Register> = if load {
        match pair_register.as_ref() {
            Some(register) => vec![register.clone()],
            None => registers.clone(),
        }
    } else {
        Vec::new()
    };
    if memory.write_back {
        destinations.push(base_register.clone());
    }
    let outputs = context.write_registers(&destinations, operation, &evidence);
    let memory_input = context.memory();
    let memory_output = if load {
        None
    } else {
        Some(context.advance_memory())
    };
    let mut attributes = attributes(instruction, family);
    attributes.insert("addressInput".to_string(), address_input.to_string());
    attributes.insert(
        "base-register".to_string(),
        base_register.canonical_name(),
    );
    if !load {
        attributes.insert("valueInput".to_string(), "0".to_string());
    }
    attributes.insert("size".to_string(), size.to_string());
    attributes.insert("displacement".to_string(), address_displacement.to_string());
    if size > 4 {
        attributes.insert("compound".to_string(), "true".to_string());
    }
    if memory.write_back {
        attributes.insert("writeback".to_string(), "true".to_string());
        let update = if !memory.post_indexed && memory.displacement == 0 {
            size as i64
        } else {
            memory.displacement
        };
        attributes.insert("writeback-offset".to_string(), update.to_string());
        if let Some(post_index_register_input) = post_index_register_input {
            attributes.insert(
                "post-index-reg-input".to_string(),
                post_index_register_input.to_string(),
            );
        }
    }
    Some(emit(
        operation,
        instruction,
        if load {
            MachineOpcode::Load
        } else {
            MachineOpcode::Store
        },
        inputs,
        outputs,
        Some(memory_input),
        memory_output,
        Some(Arm64LiftContext::get_memory_region(instruction)),
        attributes,
        evidence,
        OperandModifier::none(),
    ))
}

/// `push` / `pop` / `ldm*` / `stm*` / `vpush` / `vpop` / `vldm` / `vstm`.
fn lift_block_memory(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
    base: &str,
) -> Option<MachineOperation> {
    let load = matches!(base, "pop" | "ldm" | "ldmia" | "ldmfd" | "ldmdb" | "ldmea" | "ldmib" | "ldmda" | "vpop" | "vldm" | "vldmia" | "vldmdb");
    let store = matches!(base, "push" | "stm" | "stmia" | "stmea" | "stmdb" | "stmfd" | "stmib" | "stmda" | "vpush" | "vstm" | "vstmia" | "vstmdb");
    if !load && !store {
        return None;
    }
    let registers = list_registers(instruction);
    if registers.is_empty() {
        return None;
    }
    let element_size = registers
        .first()
        .map(|register| (register.width / 8).max(1))
        .unwrap_or(4);
    let size = element_size * registers.len() as i32;

    let (base_register, displacement, writeback, post_indexed) = match base {
        "push" | "vpush" => (core_reg(13), -size, true, false),
        "pop" | "vpop" => (core_reg(13), 0, true, true),
        _ => {
            let registers_operands = register_operands(instruction);
            let base_register = registers_operands.first().cloned()?;
            let writeback = instruction.operands.first().is_some_and(|operand| {
                operand.register.is_some()
                    && instruction
                        .operand_text
                        .as_deref()
                        .is_some_and(|text| text.contains('!'))
            });
            let decrement = matches!(base, "ldmdb" | "stmdb" | "vldmdb" | "vstmdb");
            let displacement = if decrement { -size } else { 0 };
            (base_register, displacement, writeback, false)
        }
    };

    let family = if load { "load-block" } else { "store-block" };
    let evidence = Arm64LiftContext::evidence_for(instruction, family);
    let operation = context.next_operation();
    let mut inputs: Vec<ValueId> = Vec::new();
    let address_input = if store {
        for register in &registers {
            inputs.push(context.read_register(register, &evidence));
        }
        registers.len() as i32
    } else {
        0
    };
    inputs.push(context.read_register(&base_register, &evidence));
    if displacement != 0 {
        inputs.push(context.constant(displacement as u64, 64, &evidence));
    }

    let mut destinations: Vec<Register> = if load { registers.clone() } else { Vec::new() };
    if writeback {
        destinations.push(base_register.clone());
    }
    let outputs = context.write_registers(&destinations, operation, &evidence);

    let memory_input = context.memory();
    let memory_output = if load {
        None
    } else {
        Some(context.advance_memory())
    };
    let mut attributes = attributes(instruction, family);
    attributes.insert("addressInput".to_string(), address_input.to_string());
    attributes.insert(
        "base-register".to_string(),
        base_register.canonical_name(),
    );
    if !load {
        attributes.insert("valueInput".to_string(), "0".to_string());
    }
    attributes.insert("size".to_string(), size.to_string());
    attributes.insert("displacement".to_string(), displacement.to_string());
    if size > 4 {
        attributes.insert("compound".to_string(), "true".to_string());
    }
    if writeback {
        attributes.insert("writeback".to_string(), "true".to_string());
        attributes.insert(
            "writeback-offset".to_string(),
            (if post_indexed { size } else { displacement }).to_string(),
        );
    }
    if post_indexed {
        attributes.insert("post-indexed".to_string(), "true".to_string());
    }
    Some(emit(
        operation,
        instruction,
        if load {
            MachineOpcode::Load
        } else {
            MachineOpcode::Store
        },
        inputs,
        outputs,
        Some(memory_input),
        memory_output,
        Some(MemoryRegion::Stack),
        attributes,
        evidence,
        OperandModifier::none(),
    ))
}

// ------------------------------------------------------------------ VFP

fn vfp_width(suffix: Option<&str>) -> i32 {
    match suffix.and_then(|value| value.split('.').next()) {
        Some("f64") | Some("s64") | Some("u64") => 64,
        _ => 32,
    }
}

fn lift_vfp_memory(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
    base: &str,
) -> Option<MachineOperation> {
    if !matches!(base, "vldr" | "vstr" | "vldm" | "vstm" | "vpush" | "vpop" | "vldmia" | "vldmdb" | "vstmia" | "vstmdb") {
        return None;
    }
    if matches!(base, "vpush" | "vpop" | "vldm" | "vstm" | "vldmia" | "vldmdb" | "vstmia" | "vstmdb") {
        return None;
    }
    let load = base == "vldr";
    let family = if load { "float-load" } else { "float-store" };
    let evidence = Arm64LiftContext::evidence_for(instruction, family);
    let operation = context.next_operation();
    let mem_index = memory_operand_index(instruction)?;
    let memory = instruction.operands[mem_index].memory.as_ref()?;
    let destination = instruction
        .operands
        .first()
        .filter(|operand| operand.kind == OperandKind::Register)
        .and_then(operand_register)?;
    let size = (destination.width / 8).max(4);

    let mut inputs: Vec<ValueId> = Vec::new();
    if !load {
        inputs.push(context.read_register(&destination, &evidence));
    }
    let base_is_pc = memory
        .base
        .as_ref()
        .is_some_and(|register| register.name.eq_ignore_ascii_case("pc"));
    let address_displacement = if memory.post_indexed {
        0
    } else {
        memory.displacement
    };
    let mut literal_pool = false;
    if base_is_pc {
        let address = pc_value(instruction)
            .wrapping_add(memory.displacement as u64)
            & 0xFFFF_FFFF;
        inputs.push(context.constant(address, 32, &evidence));
        literal_pool = true;
    } else if let Some(base_register) = memory.base.as_ref() {
        inputs.push(read_arm32_register(context, instruction, base_register, &evidence));
        if address_displacement != 0 {
            inputs.push(context.constant(address_displacement as u64, 64, &evidence));
        }
    }
    let mut destinations: Vec<Register> = Vec::new();
    if load {
        destinations.push(destination.clone());
    }
    if memory.write_back
        && let Some(base_register) = memory.base.as_ref()
    {
        destinations.push(base_register.clone());
    }
    let outputs = context.write_registers(&destinations, operation, &evidence);
    let memory_input = context.memory();
    let memory_output = if load {
        None
    } else {
        Some(context.advance_memory())
    };
    let mut attributes = attributes(instruction, family);
    attributes.insert("addressInput".to_string(), if load { "0" } else { "1" }.to_string());
    if let Some(base_register) = memory.base.as_ref() {
        attributes.insert("base-register".to_string(), base_register.canonical_name());
    }
    if !load {
        attributes.insert("valueInput".to_string(), "0".to_string());
    }
    attributes.insert("size".to_string(), size.to_string());
    attributes.insert(
        "displacement".to_string(),
        if literal_pool { 0 } else { address_displacement }.to_string(),
    );
    if literal_pool {
        attributes.insert("literal-pool".to_string(), "true".to_string());
    }
    if memory.write_back {
        attributes.insert("writeback".to_string(), "true".to_string());
        attributes.insert("writeback-offset".to_string(), memory.displacement.to_string());
    }
    Some(emit(
        operation,
        instruction,
        if load {
            MachineOpcode::Load
        } else {
            MachineOpcode::Store
        },
        inputs,
        outputs,
        Some(memory_input),
        memory_output,
        Some(Arm64LiftContext::get_memory_region(instruction)),
        attributes,
        evidence,
        OperandModifier::none(),
    ))
}

fn lift_vfp_data(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
    base: &str,
    suffix: Option<&str>,
) -> Option<MachineOperation> {
    let width = vfp_width(suffix);
    match base {
        "vmla" | "vmls" | "vfma" | "vfms" => {
            // 标量乘加/乘减：vmla.f32 s0, s20, s22 是 s0 + s20*s22。与 arm64 的
            // fmadd/fmsub 同形（输入 [Sn, Sm, Sa]），语义层直接折成算术。
            let evidence = Arm64LiftContext::evidence_for(instruction, "float-fma");
            let operation = context.next_operation();
            let registers = register_operands(instruction);
            let Some(destination) = registers.first().cloned() else {
                return None;
            };
            if destination.width > 64 {
                return None;
            }
            let accumulator = read_arm32_register(context, instruction, &destination, &evidence);
            let mut sources: Vec<ValueId> = Vec::new();
            for operand in instruction.operands.iter().skip(1) {
                match operand.kind {
                    OperandKind::Register => {
                        if let Some(register) = operand.register.as_ref() {
                            sources.push(read_arm32_register(context, instruction, register, &evidence));
                        }
                    }
                    OperandKind::Other => {
                        if let Some(bits) = operand.immediate {
                            let mask: u64 = if width >= 64 {
                                u64::MAX
                            } else {
                                (1u64 << width) - 1
                            };
                            sources.push(context.constant(bits as u64 & mask, width, &evidence));
                        }
                    }
                    _ => {}
                }
            }
            if sources.len() != 2 {
                return None;
            }
            let inputs = vec![sources[0], sources[1], accumulator];
            let outputs = context.write_registers(&[destination], operation, &evidence);
            let mut attributes = attributes(instruction, "float-fma");
            attributes.insert(
                "mnemonic".to_string(),
                if matches!(base, "vmla" | "vfma") { "fmadd" } else { "fmsub" }.to_string(),
            );
            attributes.insert("float-width".to_string(), width.to_string());
            attributes.insert("fp-source-width".to_string(), width.to_string());
            attributes.insert("float-src-width".to_string(), width.to_string());
            attributes.insert("memory.effects".to_string(), "none".to_string());
            Some(emit(
                operation,
                instruction,
                MachineOpcode::Opaque,
                inputs,
                outputs,
                None,
                None,
                None,
                attributes,
                evidence,
                OperandModifier::none(),
            ))
        }
        "vadd" | "vsub" | "vmul" | "vdiv" | "vneg" | "vabs" | "vsqrt" | "vmla" | "vmls" | "vfma"
        | "vfms" | "vmax" | "vmin" | "vsel" | "vcvt" | "vcvtb" | "vcvtt" => {
            let opcode = match base {
                "vadd" => MachineOpcode::FloatAdd,
                "vsub" => MachineOpcode::FloatSubtract,
                "vmul" => MachineOpcode::FloatMultiply,
                "vdiv" => MachineOpcode::FloatDivide,
                "vneg" => MachineOpcode::FloatNegate,
                "vcvt" | "vcvtb" | "vcvtt" => MachineOpcode::FloatConvert,
                _ => MachineOpcode::Opaque,
            };
            let family = match base {
                "vadd" => "float-add",
                "vsub" => "float-subtract",
                "vmul" => "float-multiply",
                "vdiv" => "float-divide",
                "vneg" => "float-negate",
                "vcvt" | "vcvtb" | "vcvtt" => "float-convert",
                _ => "float-op",
            };
            let mut operation = create_data(
                context,
                instruction,
                opcode,
                family,
                DataFlags {
                    read_destination: matches!(base, "vmla" | "vmls" | "vfma" | "vfms"),
                    ..DataFlags::default()
                },
            );
            let attributes = Arc::make_mut(&mut operation.attributes);
            attributes.insert(Arc::from("float-width"), Arc::from(width.to_string()));
            if opcode == MachineOpcode::Opaque {
                attributes.insert(Arc::from("memory.effects"), Arc::from("none"));
            }
            let mapped_mnemonic = match base {
                "vabs" => Some("fabs"),
                "vsqrt" => Some("fsqrt"),
                "vmax" => Some("fmax"),
                "vmin" => Some("fmin"),
                "vneg" => Some("fneg"),
                _ => None,
            };
            if let Some(mapped) = mapped_mnemonic {
                attributes.insert(Arc::from("mnemonic"), Arc::from(mapped));
            }
            if matches!(base, "vcvt" | "vcvtb" | "vcvtt") {
                let parts: Vec<&str> = suffix
                    .unwrap_or("")
                    .split('.')
                    .filter(|part| !part.is_empty())
                    .collect();
                let dest_part = parts.first().copied().unwrap_or("");
                let source_part = parts.get(1).copied().unwrap_or(dest_part);
                let part_width = |part: &str| -> i32 {
                    if part.ends_with("64") {
                        64
                    } else if part.ends_with("32") {
                        32
                    } else {
                        0
                    }
                };
                let dest_float = dest_part.starts_with('f');
                let source_float = source_part.starts_with('f');
                let dest_width = part_width(dest_part);
                let source_width = part_width(source_part);
                let mapped = if dest_float && source_float {
                    Some("fcvt")
                } else if dest_float {
                    match source_part.chars().next() {
                        Some('u') => Some("ucvtf"),
                        Some('s') => Some("scvtf"),
                        _ => None,
                    }
                } else if source_float {
                    match dest_part.chars().next() {
                        Some('u') => Some("fcvtzu"),
                        Some('s') => Some("fcvtzs"),
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some(mapped) = mapped {
                    attributes.insert(Arc::from("mnemonic"), Arc::from(mapped));
                }
                if dest_float && dest_width > 0 {
                    attributes.insert(Arc::from("float-width"), Arc::from(dest_width.to_string()));
                }
                if source_float && source_width > 0 {
                    attributes.insert(
                        Arc::from("fp-source-width"),
                        Arc::from(source_width.to_string()),
                    );
                    attributes.insert(
                        Arc::from("float-src-width"),
                        Arc::from(source_width.to_string()),
                    );
                }
            }
            Some(operation)
        }
        "vcmp" | "vcmpe" => {
            let evidence = Arm64LiftContext::evidence_for(instruction, "float-compare");
            let operation = context.next_operation();
            let operands: Vec<Operand> = instruction.operands.iter().cloned().collect();
            let mut inputs = read_operands_arm32(context, instruction, &operands, &evidence);
            let mut attributes = attributes(instruction, "float-compare");
            attributes.insert("float-width".to_string(), width.to_string());
            if base == "vcmpe" {
                attributes.insert("signal-nans".to_string(), "true".to_string());
            }
            if instruction.flags_float_compare {
                attributes.insert("float-compare".to_string(), "true".to_string());
            }
            let _ = &mut inputs;
            Some(emit(
                operation,
                instruction,
                MachineOpcode::FloatCompare,
                inputs,
                vec![context.write_flags(operation, &evidence)],
                None,
                None,
                None,
                attributes,
                evidence,
                OperandModifier::none(),
            ))
        }
        "vmov" => {
            // `vmov r0, s0` / `vmov s0, r0` / `vmov s0, s1` / `vmov d0, r0, r1` /
            // `vmov.f32 s0, #0.5`.
            let registers = register_operands(instruction);
            let core_destination = registers
                .first()
                .is_some_and(|register| register.class != RegisterClass::Vector);
            let vector_destination = registers
                .first()
                .is_some_and(|register| register.class == RegisterClass::Vector);
            let family = "float-move";
            let evidence = Arm64LiftContext::evidence_for(instruction, family);
            let operation = context.next_operation();
            if registers.len() == 3
                && registers[0].class == RegisterClass::Vector
                && registers[0].width == 64
                && registers[1].class != RegisterClass::Vector
                && registers[2].class != RegisterClass::Vector
            {
                let inputs = vec![
                    read_arm32_register(context, instruction, &registers[1], &evidence),
                    read_arm32_register(context, instruction, &registers[2], &evidence),
                ];
                let outputs = context.write_registers(&[registers[0].clone()], operation, &evidence);
                let mut attributes = attributes(instruction, family);
                attributes.insert("arm32-vmov-pack".to_string(), "true".to_string());
                attributes.insert("float-width".to_string(), "64".to_string());
                return Some(emit(
                    operation,
                    instruction,
                    MachineOpcode::Piece,
                    inputs,
                    outputs,
                    None,
                    None,
                    None,
                    attributes,
                    evidence,
                    OperandModifier::none(),
                ));
            }
            if registers.len() == 3
                && registers[0].class != RegisterClass::Vector
                && registers[1].class != RegisterClass::Vector
                && registers[2].class == RegisterClass::Vector
                && registers[2].width == 64
            {
                let inputs = vec![read_arm32_register(
                    context,
                    instruction,
                    &registers[2],
                    &evidence,
                )];
                let outputs = context.write_registers(
                    &[registers[0].clone(), registers[1].clone()],
                    operation,
                    &evidence,
                );
                let mut attributes = attributes(instruction, family);
                attributes.insert("arm32-vmov-unpack".to_string(), "true".to_string());
                attributes.insert("float-width".to_string(), "64".to_string());
                return Some(emit(
                    operation,
                    instruction,
                    MachineOpcode::Piece,
                    inputs,
                    outputs,
                    None,
                    None,
                    None,
                    attributes,
                    evidence,
                    OperandModifier::none(),
                ));
            }
            let destination: Vec<Register> = registers.iter().take(1).cloned().collect();
            let sources: Vec<Operand> = instruction.operands.iter().skip(1).cloned().collect();
            let mut float_immediate = false;
            let mut inputs: Vec<ValueId> = Vec::new();
            for operand in &sources {
                match operand.kind {
                    OperandKind::Other => {
                        if let Some(bits) = operand.immediate {
                            let mask: u64 = if width >= 64 {
                                u64::MAX
                            } else {
                                (1u64 << width) - 1
                            };
                            inputs.push(context.constant(bits as u64 & mask, width, &evidence));
                            float_immediate = true;
                        } else if let Some(text) = operand.text.as_ref()
                            && let Some(register) = register_from_name(text.trim())
                        {
                            inputs.push(read_arm32_register(context, instruction, &register, &evidence));
                        }
                    }
                    OperandKind::Immediate => {
                        if let Some(value) = operand.immediate {
                            let mask: u64 = if width >= 64 {
                                u64::MAX
                            } else {
                                (1u64 << width) - 1
                            };
                            inputs.push(context.constant(value as u64 & mask, width, &evidence));
                            float_immediate = true;
                        }
                    }
                    _ => {
                        if let Some(register) = operand.register.as_ref() {
                            inputs.push(read_arm32_register(
                                context,
                                instruction,
                                register,
                                &evidence,
                            ));
                        }
                    }
                }
            }
            let float_mnemonic = suffix.is_some_and(|value| value.starts_with('f'));
            if !float_mnemonic {
                float_immediate = false;
            }
            if float_mnemonic && vector_destination && !sources.is_empty() {
                float_immediate = true;
            }
            let outputs = context.write_registers(&destination, operation, &evidence);
            let mut attributes = attributes(instruction, family);
            attributes.insert("float-width".to_string(), width.to_string());
            if float_immediate {
                attributes.insert("float-immediate".to_string(), width.to_string());
            }
            if core_destination {
                attributes.insert("core-destination".to_string(), "true".to_string());
            }
            Some(emit(
                operation,
                instruction,
                MachineOpcode::Copy,
                inputs,
                outputs,
                None,
                None,
                None,
                attributes,
                evidence,
                OperandModifier::none(),
            ))
        }
        "vmrs" => {
            // `vmrs APSR_nzcv, FPSCR` copies the VFP comparison flags into NZCV;
            // `vmrs rX, FPSCR` reads the status word into a core register.
            let evidence = Arm64LiftContext::evidence_for(instruction, "float-compare");
            let operation = context.next_operation();
            let mut attributes = attributes(instruction, "float-compare");
            attributes.insert("float-width".to_string(), width.to_string());
            let destination = instruction
                .operands
                .first()
                .filter(|operand| operand.kind == OperandKind::Register)
                .and_then(operand_register);
            let flags_destination = destination.as_ref().is_none_or(|register| {
                register.name.eq_ignore_ascii_case("pc")
                    || register.name.eq_ignore_ascii_case("apsr_nzcv")
            });
            let inputs = vec![context.read_flags(&evidence)];
            if flags_destination {
                attributes.insert("flags-copy".to_string(), "true".to_string());
                let outputs = vec![context.write_flags(operation, &evidence)];
                return Some(emit(
                    operation,
                    instruction,
                    MachineOpcode::Copy,
                    inputs,
                    outputs,
                    None,
                    None,
                    None,
                    attributes,
                    evidence,
                    OperandModifier::none(),
                ));
            }
            let outputs = context.write_registers(&[destination.expect("checked above")], operation, &evidence);
            return Some(emit(
                operation,
                instruction,
                MachineOpcode::Copy,
                inputs,
                outputs,
                None,
                None,
                None,
                attributes,
                evidence,
                OperandModifier::none(),
            ));
        }
        "vmsr" => {
            // `vmsr FPSCR, rX` writes the VFP status word: pure side effect on the
            // FPSCR, no core register or memory is written.
            let evidence = Arm64LiftContext::evidence_for(instruction, "float-compare");
            let operation = context.next_operation();
            let operands: Vec<Operand> = instruction.operands.clone();
            let inputs = read_operands_arm32(context, instruction, &operands, &evidence);
            let mut attributes = attributes(instruction, "float-compare");
            attributes.insert("float-width".to_string(), width.to_string());
            attributes.insert("memory.effects".to_string(), "none".to_string());
            return Some(emit(
                operation,
                instruction,
                MachineOpcode::Opaque,
                inputs,
                Vec::new(),
                None,
                None,
                None,
                attributes,
                evidence,
                OperandModifier::none(),
            ));
        }
        _ => None,
    }
}

#[allow(dead_code)]
fn _uses_condition(_: ConditionCode) {}
