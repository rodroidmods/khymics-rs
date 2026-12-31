//! Port of `Khymics.Decompiler/Disassembly/X64/X64LiftContext.cs`.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::{EvidenceRef, EvidenceSet};
use khymics_core::ir::{
    MachineMethod, MachineOpcode, MachineOperation, MachineValue, MachineValueKind, MemoryId,
    MemoryRegion, OperandModifier, OperationId, ValueId,
};

use super::abi::X64Abi;
use super::register_model::{canonical_name, rflags};
use super::super::instruction_model::{
    DecodedInstruction, MemoryOperand, Register, RegisterClass,
};

pub struct X64LiftContext {
    pub method: MachineMethod,
    pub returns_void: bool,
    registers: HashMap<String, ValueId>,
    clobber_values: HashSet<ValueId>,
    zero_extensions: HashMap<(ValueId, i32), ValueId>,
    pending_pre_operations: Vec<MachineOperation>,
    pending_post_operations: Vec<MachineOperation>,
    incoming_defined_widths: [i32; 16],
    incoming_max_widths: [i32; 16],
    initial_live_in_read_widths: [i32; 16],
    pending_future_read_widths: [i32; 16],
    method_seed_widths: [i32; 16],
    next_operation: i32,
    next_value: i32,
    next_memory: i32,
    memory: MemoryId,
    pub current_address: u64,
}

impl X64LiftContext {
    pub fn new(method: MachineMethod, returns_void: bool) -> Self {
        Self {
            method,
            returns_void,
            registers: HashMap::new(),
            clobber_values: HashSet::new(),
            zero_extensions: HashMap::new(),
            pending_pre_operations: Vec::new(),
            pending_post_operations: Vec::new(),
            incoming_defined_widths: [0; 16],
            incoming_max_widths: [0; 16],
            initial_live_in_read_widths: [0; 16],
            pending_future_read_widths: [0; 16],
            method_seed_widths: [0; 16],
            next_operation: 0,
            next_value: 0,
            next_memory: 0,
            memory: MemoryId(0),
            current_address: 0,
        }
    }

    pub fn into_method(self) -> MachineMethod {
        self.method
    }

    pub fn is_win64(&self) -> bool {
        self.method.abi.architecture == khymics_core::model::TargetArchitecture::X64
            && self.method.abi.calling_convention.eq_ignore_ascii_case("Win64")
    }

    pub fn memory(&self) -> MemoryId {
        self.memory
    }

    pub fn set_method_seed_widths(&mut self, method_seed_widths: Option<&[i32]>) {
        match method_seed_widths {
            Some(widths) => {
                self.method_seed_widths = [0; 16];
                let count = widths.len().min(16);
                self.method_seed_widths[..count].copy_from_slice(&widths[..count]);
            }
            None => self.method_seed_widths = [0; 16],
        }
    }

    pub fn begin_block(
        &mut self,
        incoming_defined_widths: Option<&[i32]>,
        incoming_max_widths: Option<&[i32]>,
        initial_live_in_read_widths: Option<&[i32]>,
    ) {
        self.registers.clear();
        self.clobber_values.clear();
        self.zero_extensions.clear();
        self.pending_pre_operations.clear();
        self.pending_post_operations.clear();
        self.pending_future_read_widths = [0; 16];
        self.incoming_defined_widths = copy_widths(incoming_defined_widths);
        self.incoming_max_widths = copy_widths(incoming_max_widths);
        self.initial_live_in_read_widths = copy_widths(initial_live_in_read_widths);
        self.memory = MemoryId(self.next_memory);
        self.next_memory += 1;
    }

    pub fn set_pending_future_read_widths(&mut self, future_read_widths: Option<&[i32]>) {
        self.pending_future_read_widths = copy_widths(future_read_widths);
    }

    fn incoming_defined_width_for(&self, register: &Register) -> i32 {
        if register.class == RegisterClass::GeneralPurpose
            && (0..16).contains(&register.index)
            && register.index != 4
        {
            self.incoming_defined_widths[register.index as usize]
        } else {
            0
        }
    }

    fn incoming_max_width_for(&self, register: &Register) -> i32 {
        if register.class == RegisterClass::GeneralPurpose
            && (0..16).contains(&register.index)
            && register.index != 4
        {
            self.incoming_max_widths[register.index as usize]
        } else {
            0
        }
    }

    fn initial_live_in_read_width_for(&self, register: &Register) -> i32 {
        if register.class == RegisterClass::GeneralPurpose
            && (0..16).contains(&register.index)
            && register.index != 4
        {
            self.initial_live_in_read_widths[register.index as usize]
        } else {
            0
        }
    }

    fn method_seed_width_for(&self, register: &Register) -> i32 {
        if register.class == RegisterClass::GeneralPurpose
            && (0..16).contains(&register.index)
            && register.index != 4
        {
            self.method_seed_widths[register.index as usize]
        } else {
            0
        }
    }

    fn future_read_width_for(&self, register: &Register) -> i32 {
        if register.class == RegisterClass::GeneralPurpose
            && (0..16).contains(&register.index)
            && register.index != 4
        {
            self.pending_future_read_widths[register.index as usize]
        } else {
            0
        }
    }

    pub fn emit_pre_operation(&mut self, operation: MachineOperation) {
        self.pending_pre_operations.push(operation);
    }

    pub fn emit_post_operation(&mut self, operation: MachineOperation) {
        self.pending_post_operations.push(operation);
    }

    pub fn drain_pre_operations(&mut self) -> Vec<MachineOperation> {
        std::mem::take(&mut self.pending_pre_operations)
    }

    pub fn drain_post_operations(&mut self) -> Vec<MachineOperation> {
        std::mem::take(&mut self.pending_post_operations)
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

    pub fn read_register(&mut self, register: &Register, evidence: &EvidenceSet) -> ValueId {
        let key = canonical_name(register);
        let is_high_byte = register.class == RegisterClass::GeneralPurpose
            && register.element_index == Some(1)
            && register.element_width == 8;

        if is_high_byte {
            let incoming_high_def_w = self.incoming_defined_width_for(register);
            let incoming_high_max_w = self.incoming_max_width_for(register);
            let wide_val: ValueId;
            let existing_cur = self
                .registers
                .get(&key)
                .copied()
                .map(|cur| {
                    let width = self
                        .method
                        .values
                        .get(&cur)
                        .map(|value| value.width)
                        .unwrap_or(0);
                    (cur, width)
                });

            if let Some((cur, cur_width)) = existing_cur {
                if cur_width >= 16 {
                    wide_val = cur;
                } else {
                    wide_val = self.get_or_emit_zero_extend(cur, 16, evidence);
                }
            } else if incoming_high_def_w > 0 && incoming_high_def_w < 16 {
                let in_val = self.new_value(
                    incoming_high_def_w,
                    MachineValueKind::RegisterInput,
                    None,
                    Some(key.clone()),
                    None,
                    None,
                    Some(evidence.clone()),
                );
                self.registers.insert(key.clone(), in_val);
                wide_val = self.get_or_emit_zero_extend(in_val, 16, evidence);
            } else if incoming_high_def_w >= 16 {
                wide_val = self.new_value(
                    incoming_high_def_w,
                    MachineValueKind::RegisterInput,
                    None,
                    Some(key.clone()),
                    None,
                    None,
                    Some(evidence.clone()),
                );
                self.registers.insert(key.clone(), wide_val);
            } else {
                let wide_w = 16.max(
                    incoming_high_max_w.max(
                        self.initial_live_in_read_width_for(register)
                            .max(self.method_seed_width_for(register)),
                    ),
                );
                wide_val = self.new_value(
                    wide_w,
                    MachineValueKind::RegisterInput,
                    None,
                    Some(key.clone()),
                    None,
                    None,
                    Some(evidence.clone()),
                );
                self.registers.insert(key.clone(), wide_val);
            }

            let sub_id = self.next_operation();
            let high_byte_temp = self.new_value(
                8,
                MachineValueKind::OperationResult,
                None,
                None,
                Some(sub_id),
                Some("gpr.high8.read"),
                Some(evidence.clone()),
            );
            let mut attributes: IndexMap<String, String> = IndexMap::new();
            attributes.insert("offset".to_string(), "1".to_string());
            attributes.insert("synthetic-micro-op".to_string(), "true".to_string());
            let one = self.constant(1, 32, evidence);
            let operation = Self::operation(
                sub_id,
                self.current_address,
                0,
                "x64.subpiece",
                MachineOpcode::Subpiece,
                vec![wide_val, one],
                vec![high_byte_temp],
                None,
                None,
                None,
                attributes,
                evidence,
            );
            self.emit_pre_operation(operation);
            return high_byte_temp;
        }

        if let Some(value) = self.registers.get(&key).copied() {
            if register.class == RegisterClass::GeneralPurpose {
                let existing = self
                    .method
                    .values
                    .get(&value)
                    .map(|value| (value.width, value.kind));
                if let Some((existing_width, existing_kind)) = existing {
                    if existing_width < register.width {
                        if existing_kind == MachineValueKind::OperationResult {
                            if existing_width == 32 && register.width == 64 {
                                return self.get_or_emit_zero_extend(value, 64, evidence);
                            }

                            if existing_width < 32 {
                                return self.get_or_emit_zero_extend(
                                    value,
                                    register.width,
                                    evidence,
                                );
                            }
                        } else {
                            return self.get_or_emit_zero_extend(value, register.width, evidence);
                        }
                    }
                }

                if register.width < 64 {
                    let cur_width = self
                        .method
                        .values
                        .get(&value)
                        .map(|value| value.width)
                        .unwrap_or(0);
                    if cur_width > register.width {
                        return self.emit_partial_truncate(value, register.width, evidence);
                    }
                }
            } else {
                self.method
                    .widen_register_input(value, register.width.max(1));
            }

            return value;
        }

        let incoming_def_w = self.incoming_defined_width_for(register);
        if register.class == RegisterClass::GeneralPurpose
            && register.element_index.is_none()
            && (0..16).contains(&register.index)
            && register.index != 4
        {
            if incoming_def_w > 0 {
                if incoming_def_w < register.width {
                    let in_val = self.new_value(
                        incoming_def_w,
                        MachineValueKind::RegisterInput,
                        None,
                        Some(key.clone()),
                        None,
                        None,
                        Some(evidence.clone()),
                    );
                    self.registers.insert(key.clone(), in_val);
                    return self.get_or_emit_zero_extend(in_val, register.width, evidence);
                }

                if register.width < 64 && incoming_def_w > register.width {
                    let in_val = self.new_value(
                        incoming_def_w,
                        MachineValueKind::RegisterInput,
                        None,
                        Some(key.clone()),
                        None,
                        None,
                        Some(evidence.clone()),
                    );
                    self.registers.insert(key.clone(), in_val);
                    return self.emit_partial_truncate(in_val, register.width, evidence);
                }
            } else {
                let seed_w = register.width.max(
                    self.incoming_max_width_for(register).max(
                        self.initial_live_in_read_width_for(register)
                            .max(self.method_seed_width_for(register)),
                    ),
                );
                if seed_w > register.width {
                    let in_val = self.new_value(
                        seed_w,
                        MachineValueKind::RegisterInput,
                        None,
                        Some(key.clone()),
                        None,
                        None,
                        Some(evidence.clone()),
                    );
                    self.registers.insert(key.clone(), in_val);
                    return self.emit_partial_truncate(in_val, register.width, evidence);
                }
            }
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

    fn emit_partial_truncate(
        &mut self,
        source: ValueId,
        target_width: i32,
        evidence: &EvidenceSet,
    ) -> ValueId {
        let trunc_id = self.next_operation();
        let trunc_temp = self.new_value(
            target_width,
            MachineValueKind::OperationResult,
            None,
            None,
            Some(trunc_id),
            Some("gpr.partial.read"),
            Some(evidence.clone()),
        );
        let mut attributes: IndexMap<String, String> = IndexMap::new();
        attributes.insert("synthetic-micro-op".to_string(), "true".to_string());
        let operation = Self::operation(
            trunc_id,
            self.current_address,
            0,
            "x64.trunc",
            MachineOpcode::Truncate,
            vec![source],
            vec![trunc_temp],
            None,
            None,
            None,
            attributes,
            evidence,
        );
        self.emit_pre_operation(operation);
        trunc_temp
    }

    pub fn read_speculative_register(
        &mut self,
        register: &Register,
        evidence: &EvidenceSet,
    ) -> (ValueId, bool) {
        let key = canonical_name(register);
        if let Some(existing) = self.registers.get(&key).copied() {
            let is_speculative = self.clobber_values.contains(&existing);
            return (existing, is_speculative);
        }

        let value = self.new_value(
            register.width.max(1),
            MachineValueKind::RegisterInput,
            None,
            Some(key),
            None,
            Some("abi.may-use"),
            Some(evidence.clone()),
        );
        (value, true)
    }

    fn get_or_emit_zero_extend(
        &mut self,
        source: ValueId,
        target_width: i32,
        evidence: &EvidenceSet,
    ) -> ValueId {
        if let Some(cached) = self.zero_extensions.get(&(source, target_width)).copied() {
            return cached;
        }

        let op_id = self.next_operation();
        let extended = self.new_value(
            target_width,
            MachineValueKind::OperationResult,
            None,
            None,
            Some(op_id),
            Some("r32-to-r64.zero-extend"),
            Some(evidence.clone()),
        );
        let mut attributes: IndexMap<String, String> = IndexMap::new();
        attributes.insert("family".to_string(), "zero-extend".to_string());
        attributes.insert("mnemonic".to_string(), "mov".to_string());
        attributes.insert("defines".to_string(), format!("value:{}", extended.0));
        attributes.insert("synthetic-micro-op".to_string(), "true".to_string());
        let operation = Self::operation(
            op_id,
            self.current_address,
            0,
            "movzext",
            MachineOpcode::ZeroExtend,
            vec![source],
            vec![extended],
            None,
            None,
            None,
            attributes,
            evidence,
        );
        self.emit_pre_operation(operation);
        self.zero_extensions
            .insert((source, target_width), extended);
        extended
    }

    pub fn read_flags(&mut self, evidence: &EvidenceSet) -> ValueId {
        self.read_register(&rflags(), evidence)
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

    pub fn allocate_temp(
        &mut self,
        width: i32,
        definition: OperationId,
        evidence: &EvidenceSet,
        reason: &str,
    ) -> ValueId {
        self.new_value(
            width,
            MachineValueKind::OperationResult,
            None,
            None,
            Some(definition),
            Some(reason),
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
            let key = canonical_name(register);
            let is_high_byte = register.class == RegisterClass::GeneralPurpose
                && register.element_index == Some(1)
                && register.element_width == 8;
            let is_low_partial = !is_high_byte
                && register.class == RegisterClass::GeneralPurpose
                && register.width < 32
                && register.element_index.is_none()
                && (0..16).contains(&register.index)
                && register.index != 4;

            if is_high_byte || is_low_partial {
                let cur_live_width = self
                    .registers
                    .get(&key)
                    .and_then(|prev_id| self.method.values.get(prev_id))
                    .map(|prev_val| prev_val.width)
                    .unwrap_or(0);
                let in_def_width = self.incoming_defined_width_for(register);
                let in_max_width = self.incoming_max_width_for(register);
                let fut_width = self.future_read_width_for(register);
                let seed_width = if cur_live_width == 0 && in_def_width == 0 {
                    self.method_seed_width_for(register)
                } else {
                    0
                };
                let base_width = if cur_live_width > 0 {
                    cur_live_width
                } else {
                    in_def_width.max(in_max_width.max(seed_width))
                };
                let capped_fut_width = if (cur_live_width == 32
                    || (cur_live_width == 0 && in_def_width == 32))
                    && fut_width > 32
                {
                    32
                } else {
                    fut_width
                };
                let wide_width = if is_high_byte {
                    16.max(base_width.max(capped_fut_width))
                } else {
                    base_width.max(capped_fut_width)
                };

                if is_high_byte || wide_width > register.width {
                    let bit_offset = if is_high_byte { 8 } else { 0 };
                    let tmp_val = self.new_value(
                        register.width,
                        MachineValueKind::OperationResult,
                        None,
                        None,
                        Some(definition),
                        Some(if is_high_byte {
                            "gpr.high8.tmp"
                        } else {
                            "gpr.partial.tmp"
                        }),
                        Some(evidence.clone()),
                    );
                    outputs.push(tmp_val);

                    let old_wide: ValueId;
                    let existing = self.registers.get(&key).copied().and_then(|existing_id| {
                        self.method
                            .values
                            .get(&existing_id)
                            .map(|value| (existing_id, value.width))
                    });
                    if let Some((existing_id, existing_width)) = existing {
                        if existing_width == wide_width {
                            old_wide = existing_id;
                        } else {
                            let ext_old_id = self.next_operation();
                            old_wide = self.allocate_temp(
                                wide_width,
                                ext_old_id,
                                evidence,
                                "gpr.partial.widen-old",
                            );
                            let attributes = synthetic_attrs();
                            let operation = Self::operation(
                                ext_old_id,
                                self.current_address,
                                0,
                                "movzext",
                                MachineOpcode::ZeroExtend,
                                vec![existing_id],
                                vec![old_wide],
                                None,
                                None,
                                None,
                                attributes,
                                evidence,
                            );
                            self.emit_post_operation(operation);
                        }
                    } else if in_def_width > 0 && in_def_width < wide_width {
                        let old_narrow = self.new_value(
                            in_def_width,
                            MachineValueKind::RegisterInput,
                            None,
                            Some(key.clone()),
                            None,
                            None,
                            Some(evidence.clone()),
                        );
                        let ext_old_id = self.next_operation();
                        old_wide = self.allocate_temp(
                            wide_width,
                            ext_old_id,
                            evidence,
                            "gpr.partial.widen-old",
                        );
                        let attributes = synthetic_attrs();
                        let operation = Self::operation(
                            ext_old_id,
                            self.current_address,
                            0,
                            "movzext",
                            MachineOpcode::ZeroExtend,
                            vec![old_narrow],
                            vec![old_wide],
                            None,
                            None,
                            None,
                            attributes,
                            evidence,
                        );
                        self.emit_post_operation(operation);
                    } else {
                        old_wide = self.new_value(
                            wide_width,
                            MachineValueKind::RegisterInput,
                            None,
                            Some(key.clone()),
                            None,
                            None,
                            Some(evidence.clone()),
                        );
                    }

                    let width_mask = if wide_width == 64 {
                        u64::MAX
                    } else {
                        (1u64 << wide_width) - 1
                    };
                    let field_mask = ((1u64 << register.width) - 1) << bit_offset;
                    let clear_mask = (!field_mask) & width_mask;

                    let and_id = self.next_operation();
                    let cleared =
                        self.allocate_temp(wide_width, and_id, evidence, "gpr.partial.clear");
                    let clear_constant = self.constant(clear_mask, wide_width, evidence);
                    let attributes = synthetic_attrs();
                    let operation = Self::operation(
                        and_id,
                        self.current_address,
                        0,
                        "and",
                        MachineOpcode::And,
                        vec![old_wide, clear_constant],
                        vec![cleared],
                        None,
                        None,
                        None,
                        attributes,
                        evidence,
                    );
                    self.emit_post_operation(operation);

                    let zext_id = self.next_operation();
                    let ext_tmp =
                        self.allocate_temp(wide_width, zext_id, evidence, "gpr.partial.zext");
                    let attributes = synthetic_attrs();
                    let operation = Self::operation(
                        zext_id,
                        self.current_address,
                        0,
                        "movzext",
                        MachineOpcode::ZeroExtend,
                        vec![tmp_val],
                        vec![ext_tmp],
                        None,
                        None,
                        None,
                        attributes,
                        evidence,
                    );
                    self.emit_post_operation(operation);

                    let mut inserted = ext_tmp;
                    if bit_offset > 0 {
                        let shl_id = self.next_operation();
                        inserted =
                            self.allocate_temp(wide_width, shl_id, evidence, "gpr.partial.shift");
                        let shift_constant =
                            self.constant(bit_offset as u64, wide_width, evidence);
                        let attributes = synthetic_attrs();
                        let operation = Self::operation(
                            shl_id,
                            self.current_address,
                            0,
                            "shl",
                            MachineOpcode::ShiftLeft,
                            vec![ext_tmp, shift_constant],
                            vec![inserted],
                            None,
                            None,
                            None,
                            attributes,
                            evidence,
                        );
                        self.emit_post_operation(operation);
                    }

                    let or_id = self.next_operation();
                    let merged_out = self.new_value(
                        wide_width,
                        MachineValueKind::OperationResult,
                        None,
                        Some(key.clone()),
                        Some(or_id),
                        Some("gpr.partial.merge"),
                        Some(evidence.clone()),
                    );
                    let attributes = synthetic_attrs();
                    let operation = Self::operation(
                        or_id,
                        self.current_address,
                        0,
                        "or",
                        MachineOpcode::Or,
                        vec![cleared, inserted],
                        vec![merged_out],
                        None,
                        None,
                        None,
                        attributes,
                        evidence,
                    );
                    self.emit_post_operation(operation);
                    self.registers.insert(key, merged_out);
                    continue;
                }
            }

            let value = self.new_value(
                register.width.max(1),
                MachineValueKind::OperationResult,
                None,
                Some(key.clone()),
                Some(definition),
                None,
                Some(evidence.clone()),
            );
            self.registers.insert(key, value);
            outputs.push(value);
        }
        outputs
    }

    pub fn write_flags(&mut self, definition: OperationId, evidence: &EvidenceSet) -> ValueId {
        let outputs = self.write_registers(&[rflags()], definition, evidence);
        outputs[0]
    }

    pub fn clobber_caller_saved(
        &mut self,
        definition: OperationId,
        evidence: &EvidenceSet,
    ) -> Vec<ValueId> {
        let abi = X64Abi::for_abi(&self.method.abi);
        let caller_saved = abi.caller_saved_registers();
        let values = self.write_registers(&caller_saved, definition, evidence);
        let is_win64 = self.is_win64();
        for (index, register) in caller_saved.iter().enumerate() {
            if index >= values.len() {
                break;
            }
            let name = canonical_name(register);
            let keep = if is_win64 {
                matches!(name.as_str(), "rax" | "xmm0")
            } else {
                matches!(name.as_str(), "rax" | "rdx" | "xmm0" | "xmm1")
            };
            if !keep {
                self.clobber_values.insert(values[index]);
            }
        }
        values
    }

    pub fn read_call_arguments(&mut self, evidence: &EvidenceSet) -> (Vec<ValueId>, u32) {
        let mut speculative_mask = 0u32;
        let abi = X64Abi::for_abi(&self.method.abi);
        let arg_regs = abi.call_argument_registers();
        let mut values = Vec::with_capacity(arg_regs.len());
        for (index, register) in arg_regs.iter().enumerate() {
            let (value, is_speculative) = self.read_speculative_register(register, evidence);
            if is_speculative && index < 32 {
                speculative_mask |= 1u32 << index;
            }
            values.push(value);
        }
        (values, speculative_mask)
    }

    pub fn evidence_for(instruction: &DecodedInstruction, family: &str) -> EvidenceSet {
        EvidenceSet::new([EvidenceRef::instruction(
            instruction.address,
            instruction.size,
            format!("x64.lift.{family}"),
            format!("{} 逐指令提升", instruction.mnemonic),
        )])
    }

    pub fn get_memory_region(memory: Option<&MemoryOperand>) -> MemoryRegion {
        let Some(memory) = memory else {
            return MemoryRegion::Global;
        };
        if memory
            .base
            .as_ref()
            .is_some_and(|base| base.class == RegisterClass::StackPointer)
        {
            return MemoryRegion::Stack;
        }
        if memory
            .base
            .as_ref()
            .map_or(true, |base| canonical_name(base) == "rip")
        {
            return MemoryRegion::Global;
        }
        MemoryRegion::UnknownHeap
    }

    #[allow(clippy::too_many_arguments)]
    fn new_value(
        &mut self,
        width: i32,
        kind: MachineValueKind,
        constant: Option<u64>,
        register: Option<String>,
        definition: Option<OperationId>,
        reason: Option<&str>,
        evidence: Option<EvidenceSet>,
    ) -> ValueId {
        let id = ValueId(self.next_value);
        self.next_value += 1;
        let value = MachineValue {
            id,
            width,
            kind,
            constant,
            register: register.map(|value| Arc::<str>::from(value)),
            definition,
            reason: reason.map(|value| Arc::<str>::from(value)),
            evidence,
        };
        self.method.add_value(value);
        id
    }

    #[allow(clippy::too_many_arguments)]
    fn operation(
        id: OperationId,
        address: u64,
        size: i32,
        mnemonic: &str,
        opcode: MachineOpcode,
        inputs: Vec<ValueId>,
        outputs: Vec<ValueId>,
        memory_input: Option<MemoryId>,
        memory_output: Option<MemoryId>,
        memory_region: Option<MemoryRegion>,
        attributes: IndexMap<String, String>,
        evidence: &EvidenceSet,
    ) -> MachineOperation {
        let attributes: Vec<(Arc<str>, Arc<str>)> = attributes
            .into_iter()
            .map(|(key, value)| (Arc::from(key), Arc::from(value)))
            .collect();
        MachineOperation::create(
            id,
            address,
            size,
            mnemonic.to_string(),
            opcode,
            Some(inputs),
            Some(outputs),
            memory_input,
            memory_output,
            memory_region,
            Some(attributes),
            Some(evidence.clone()),
            OperandModifier::none(),
        )
    }
}

fn copy_widths(widths: Option<&[i32]>) -> [i32; 16] {
    let mut result = [0; 16];
    if let Some(widths) = widths {
        let count = widths.len().min(16);
        result[..count].copy_from_slice(&widths[..count]);
    }
    result
}

fn synthetic_attrs() -> IndexMap<String, String> {
    let mut attributes: IndexMap<String, String> = IndexMap::new();
    attributes.insert("synthetic-micro-op".to_string(), "true".to_string());
    attributes
}
