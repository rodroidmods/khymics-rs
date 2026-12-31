//! Port of `Khymics.Decompiler/Disassembly/X64/X64JumpTableResolver.cs`.
//!
//! Resolves the two x86-64 switch shapes:
//! - PIC 32-bit offset tables
//!   (`lea rbase, [rip+disp]; movsxd/mov rOff, [rbase+idx*4]; add rOff, rbase; jmp rOff`);
//! - 64-bit absolute pointer tables
//!   (`jmp [rbase+idx*8 (+disp)]` / `mov rT, [rbase+idx*8 (+disp)]; jmp rT`).

use std::collections::HashSet;
use std::sync::Arc;

use super::super::arm64_jump_table_resolver::{DecodedJumpTable, IJumpTableResolver};
use super::super::instruction_model::{DecodedInstruction, MemoryOperand, OperandKind};
use super::super::method_boundaries::MethodBoundary;
use super::flow::{X64FlowKind, X64InstructionFlowClassifier};
use super::register_model::canonical_name;
use crate::binary::elf_image::ElfImage;
use crate::binary::elf_models::ElfSectionType;

pub const DEFAULT_MAX_JUMP_TABLE_ENTRIES: i32 = 65536;

pub struct X64JumpTableResolver {
    image: Arc<ElfImage>,
}

impl X64JumpTableResolver {
    pub fn new(image: impl Into<Arc<ElfImage>>) -> Self {
        Self {
            image: image.into(),
        }
    }

    /// C# `TryResolve(blockInstructions, method, methodInstructions)`.
    pub fn try_resolve(
        &self,
        block_instructions: &[DecodedInstruction],
        method: &MethodBoundary,
        method_instructions: Option<&[DecodedInstruction]>,
    ) -> Option<DecodedJumpTable> {
        Self::try_resolve_image(
            &self.image,
            block_instructions,
            method,
            method_instructions,
            DEFAULT_MAX_JUMP_TABLE_ENTRIES,
        )
    }

    pub fn try_resolve_with_limit(
        &self,
        block_instructions: &[DecodedInstruction],
        method: &MethodBoundary,
        method_instructions: Option<&[DecodedInstruction]>,
        max_entries: i32,
    ) -> Option<DecodedJumpTable> {
        Self::try_resolve_image(
            &self.image,
            block_instructions,
            method,
            method_instructions,
            max_entries,
        )
    }

    /// C# static `TryResolve(IBinaryImage, ...)`.
    pub fn try_resolve_image(
        image: &ElfImage,
        block_instructions: &[DecodedInstruction],
        method: &MethodBoundary,
        method_instructions: Option<&[DecodedInstruction]>,
        max_entries: i32,
    ) -> Option<DecodedJumpTable> {
        if max_entries <= 0 || block_instructions.is_empty() {
            return None;
        }

        let last = block_instructions.last()?;
        if last.normalized_mnemonic() != "jmp" || last.branch_target.is_some() {
            return None;
        }

        let shape = try_match_table(image, block_instructions, method_instructions, max_entries)?;
        if shape.entry_count <= 0 || shape.entry_count > max_entries {
            return None;
        }
        if !try_validate_table_range(
            image,
            shape.table_address,
            shape.entry_count,
            shape.entry_width,
        ) {
            return None;
        }

        let valid_ins_addrs: Option<HashSet<u64>> = method_instructions
            .filter(|instructions| !instructions.is_empty())
            .map(|instructions| instructions.iter().map(|item| item.address).collect());

        let mut cases: Vec<(i64, u64)> = Vec::with_capacity(shape.entry_count as usize);
        if shape.is_pointer_table {
            for index in 0..shape.entry_count {
                let slot_addr = shape.table_address.checked_add((index as u64) * 8)?;
                let target = image.try_read_relocated_pointer(slot_addr)?;
                if target < method.start_address || target >= method.end_address {
                    return None;
                }
                if let Some(valid) = &valid_ins_addrs {
                    if !valid.contains(&target) {
                        return None;
                    }
                }
                cases.push((index as i64 + shape.case_bias, target));
            }
        } else {
            let byte_count = shape.entry_count.checked_mul(4)?;
            let entries = image.read_bytes(shape.table_address, byte_count).ok()?;
            if entries.len() < byte_count as usize {
                return None;
            }

            for index in 0..shape.entry_count {
                let offset = (index * 4) as usize;
                let raw = [
                    entries[offset],
                    entries[offset + 1],
                    entries[offset + 2],
                    entries[offset + 3],
                ];
                let entry: i64 = if shape.signed_entries {
                    i32::from_le_bytes(raw) as i64
                } else {
                    u32::from_le_bytes(raw) as i64
                };
                let computed: i128 = shape.jump_base as i128 + entry as i128;
                if computed < 0 || computed > u64::MAX as i128 {
                    return None;
                }
                let target = computed as u64;
                if target < method.start_address || target >= method.end_address {
                    return None;
                }
                if let Some(valid) = &valid_ins_addrs {
                    if !valid.contains(&target) {
                        return None;
                    }
                }
                cases.push((index as i64 + shape.case_bias, target));
            }
        }

        if cases.is_empty() {
            None
        } else {
            Some(DecodedJumpTable::new(
                last.address,
                shape.table_address,
                cases,
            ))
        }
    }

    /// Reads absolute 64-bit jump targets from a table.
    pub fn read_absolute_targets(&self, address: u64, count: usize) -> Vec<u64> {
        let mut targets = Vec::with_capacity(count);
        for index in 0..count {
            let Some(slot) = address.checked_add((index as u64) * 8) else {
                break;
            };
            let Some(target) = self.image.try_read_uint64(slot) else {
                break;
            };
            if target == 0 {
                break;
            }
            targets.push(target);
        }
        targets
    }

    /// Reads 32-bit signed offsets relative to `base`.
    pub fn read_relative_targets(&self, address: u64, base: u64, count: usize) -> Vec<u64> {
        let mut targets = Vec::with_capacity(count);
        for index in 0..count {
            let Some(slot) = address.checked_add((index as u64) * 4) else {
                break;
            };
            let Some(raw) = self.image.try_read_uint32(slot) else {
                break;
            };
            let target = base.wrapping_add(raw as i32 as i64 as u64);
            if target == 0 {
                break;
            }
            targets.push(target);
        }
        targets
    }
}

impl IJumpTableResolver for X64JumpTableResolver {
    fn try_resolve(
        &self,
        block_instructions: &[DecodedInstruction],
        method: &MethodBoundary,
        method_instructions: Option<&[DecodedInstruction]>,
    ) -> Option<DecodedJumpTable> {
        X64JumpTableResolver::try_resolve(self, block_instructions, method, method_instructions)
    }
}

#[derive(Clone, Copy, Debug)]
struct X64TableShape {
    table_address: u64,
    jump_base: u64,
    entry_count: i32,
    case_bias: i64,
    entry_width: i32,
    signed_entries: bool,
    is_pointer_table: bool,
}

fn try_match_table(
    image: &ElfImage,
    block: &[DecodedInstruction],
    method_instructions: Option<&[DecodedInstruction]>,
    max_entries: i32,
) -> Option<X64TableShape> {
    let jmp_idx = block.len().checked_sub(1)?;
    let jmp = &block[jmp_idx];
    let jmp_operand = jmp.operands.first()?;

    let (entry_count, bias, idx_canon) = try_find_bound_and_bias(
        block,
        jmp_idx,
        method_instructions,
        jmp.address,
        max_entries,
    )?;

    // Case 1: direct memory jump `jmp qword ptr [rbase + idx*8 + disp]`
    // or `jmp qword ptr [idx*8 + disp32]`.
    if jmp_operand.kind == OperandKind::Memory {
        let Some(jmp_mem) = jmp_operand.memory.as_ref() else {
            return None;
        };
        let Some(jmp_index_reg) = jmp_mem.index.as_ref() else {
            return None;
        };
        if jmp_mem.shift != 3 {
            return None;
        }
        if let Some(expected) = idx_canon.as_deref() {
            if !canonical_name(jmp_index_reg).eq_ignore_ascii_case(expected) {
                return None;
            }
        }

        let resolved_table =
            resolve_memory_table_base(image, block, jmp_idx, jmp_mem, method_instructions)?;
        return Some(X64TableShape {
            table_address: resolved_table,
            jump_base: resolved_table,
            entry_count,
            case_bias: bias,
            entry_width: 8,
            signed_entries: false,
            is_pointer_table: true,
        });
    }

    if jmp_operand.kind != OperandKind::Register {
        return None;
    }
    let target_reg = jmp_operand.register.as_ref()?;
    let target_canon = canonical_name(target_reg);

    // Case 2a: `mov rT, [rbase + idx*8 + disp]; jmp rT`
    // Case 2b: `lea rbase, [rip+disp]; movsxd/mov rT, [rbase + idx*4]; add rT, rbase; jmp rT`
    for i in (0..jmp_idx).rev() {
        let ins = &block[i];
        if ins.operands.len() < 2 {
            continue;
        }
        let dst_matches = ins.operands[0]
            .register
            .as_ref()
            .is_some_and(|register| canonical_name(register).eq_ignore_ascii_case(&target_canon));
        if !dst_matches {
            continue;
        }

        let mnem = ins.normalized_mnemonic();
        if mnem == "mov" {
            if let Some(mov_mem) = ins.operands[1].memory.as_ref() {
                if let Some(mov_idx) = mov_mem.index.as_ref() {
                    if mov_mem.shift == 3 {
                        if let Some(expected) = idx_canon.as_deref() {
                            if !canonical_name(mov_idx).eq_ignore_ascii_case(expected) {
                                return None;
                            }
                        }

                        let resolved_table = resolve_memory_table_base(
                            image,
                            block,
                            i,
                            mov_mem,
                            method_instructions,
                        )?;
                        return Some(X64TableShape {
                            table_address: resolved_table,
                            jump_base: resolved_table,
                            entry_count,
                            case_bias: bias,
                            entry_width: 8,
                            signed_entries: false,
                            is_pointer_table: true,
                        });
                    }
                }
            }
        }

        if mnem == "add" {
            if let Some(add_src) = ins.operands[1].register.as_ref() {
                let add_src_canon = canonical_name(add_src);

                // Look back for `movsxd/mov targetCanon, dword ptr [rbase + idx*4]`
                // (or targetCanon/addSrc swapped).
                for j in (0..i).rev() {
                    let ld = &block[j];
                    let ld_mnem = ld.normalized_mnemonic();
                    if ld_mnem != "movsxd" && ld_mnem != "mov" {
                        continue;
                    }
                    if ld.operands.len() < 2 {
                        continue;
                    }

                    let Some(ld_dst) = ld.operands[0].register.as_ref().map(canonical_name) else {
                        continue;
                    };
                    let Some(ld_mem) = ld.operands[1].memory.as_ref() else {
                        continue;
                    };
                    let Some(ld_idx) = ld_mem.index.as_ref() else {
                        continue;
                    };
                    if ld_mem.shift != 2 {
                        continue;
                    }

                    let base_reg_canon = if ld_dst.eq_ignore_ascii_case(&target_canon) {
                        Some(add_src_canon.clone())
                    } else if ld_dst.eq_ignore_ascii_case(&add_src_canon) {
                        Some(target_canon.clone())
                    } else {
                        None
                    };
                    let Some(base_reg_canon) = base_reg_canon else {
                        continue;
                    };

                    if let Some(expected) = idx_canon.as_deref() {
                        if !canonical_name(ld_idx).eq_ignore_ascii_case(expected) {
                            return None;
                        }
                    }

                    let jump_base = resolve_address_register(
                        image,
                        block,
                        i,
                        &base_reg_canon,
                        method_instructions,
                    );
                    let table_address = if ld_mem.base.is_none() {
                        Some(ld_mem.displacement as u64)
                    } else {
                        let base_is_jump_base = ld_mem
                            .base
                            .as_ref()
                            .is_some_and(|base| {
                                canonical_name(base).eq_ignore_ascii_case(&base_reg_canon)
                            });
                        if base_is_jump_base && jump_base.is_some() {
                            let resolved = jump_base.unwrap();
                            Some(
                                (resolved as i64)
                                    .wrapping_add(ld_mem.displacement)
                                    as u64,
                            )
                        } else {
                            resolve_memory_table_base(
                                image,
                                block,
                                j,
                                ld_mem,
                                method_instructions,
                            )
                        }
                    };

                    let (Some(resolved_tbl), Some(resolved_jump_base)) =
                        (table_address, jump_base)
                    else {
                        return None;
                    };

                    return Some(X64TableShape {
                        table_address: resolved_tbl,
                        jump_base: resolved_jump_base,
                        entry_count,
                        case_bias: bias,
                        entry_width: 4,
                        signed_entries: ld_mnem == "movsxd",
                        is_pointer_table: false,
                    });
                }

                return None;
            }
        }

        return None;
    }

    None
}

fn resolve_memory_table_base(
    image: &ElfImage,
    block: &[DecodedInstruction],
    before_index: usize,
    mem: &MemoryOperand,
    method_instructions: Option<&[DecodedInstruction]>,
) -> Option<u64> {
    let Some(base) = mem.base.as_ref() else {
        return Some((mem.displacement as u32) as u64);
    };

    let base_val = resolve_address_register(
        image,
        block,
        before_index,
        &canonical_name(base),
        method_instructions,
    )?;
    Some((base_val as i64).wrapping_add(mem.displacement) as u64)
}

fn resolve_address_register(
    image: &ElfImage,
    block: &[DecodedInstruction],
    before_index: usize,
    reg_canon: &str,
    method_instructions: Option<&[DecodedInstruction]>,
) -> Option<u64> {
    if let Some(local) = resolve_address_in_list(image, block, before_index, reg_canon) {
        return Some(local);
    }

    if let Some(method_instructions) = method_instructions {
        let addr = block[before_index].address;
        for i in 0..method_instructions.len() {
            if method_instructions[i].address == addr {
                return resolve_address_in_list(image, method_instructions, i, reg_canon);
            }
        }
    }

    None
}

fn resolve_address_in_list(
    image: &ElfImage,
    insns: &[DecodedInstruction],
    before_index: usize,
    reg_canon: &str,
) -> Option<u64> {
    let mut reg_canon = reg_canon.to_string();
    for i in (0..before_index).rev() {
        let ins = &insns[i];
        if ins.operands.len() < 2 {
            continue;
        }
        let dst_matches = ins.operands[0]
            .register
            .as_ref()
            .is_some_and(|register| canonical_name(register).eq_ignore_ascii_case(&reg_canon));
        if !dst_matches {
            continue;
        }

        let mnem = ins.normalized_mnemonic();
        if mnem == "lea" {
            if let Some(rip_mem) = ins.operands[1].memory.as_ref() {
                let base_is_rip = rip_mem
                    .base
                    .as_ref()
                    .is_some_and(|base| canonical_name(base) == "rip");
                if base_is_rip && rip_mem.index.is_none() {
                    return Some(
                        (ins.next_address() as i64).wrapping_add(rip_mem.displacement) as u64,
                    );
                }
            }
        }

        if (mnem == "movabs" || mnem == "mov") && ins.operands[1].kind == OperandKind::Immediate {
            if let Some(immediate) = ins.operands[1].immediate {
                return Some(immediate as u64);
            }
        }

        if mnem == "mov" {
            if let Some(got_mem) = ins.operands[1].memory.as_ref() {
                let base_is_rip = got_mem
                    .base
                    .as_ref()
                    .is_some_and(|base| canonical_name(base) == "rip");
                if base_is_rip && got_mem.index.is_none() {
                    let slot =
                        (ins.next_address() as i64).wrapping_add(got_mem.displacement) as u64;
                    if let Some(pointer) = image.try_read_relocated_pointer(slot) {
                        return Some(pointer);
                    }
                }
            }
        }

        if mnem == "mov" && ins.operands[1].kind == OperandKind::Register {
            if let Some(src_reg) = ins.operands[1].register.as_ref() {
                reg_canon = canonical_name(src_reg);
                continue;
            }
        }

        return None;
    }

    None
}

fn try_find_bound_and_bias(
    block: &[DecodedInstruction],
    jmp_idx: usize,
    method_instructions: Option<&[DecodedInstruction]>,
    branch_address: u64,
    max_entries: i32,
) -> Option<(i32, i64, Option<String>)> {
    // 1) Look inside current block for `cmp rIdx, imm`.
    for i in (0..jmp_idx).rev() {
        let ins = &block[i];
        if ins.normalized_mnemonic() == "cmp" && ins.operands.len() >= 2 {
            if let (Some(cmp_reg), Some(bound)) = (
                ins.operands[0].register.as_ref(),
                ins.operands[1].immediate,
            ) {
                // If no jcc inside block, assume inclusive/exclusive from following
                // jcc in methodInstructions or default +1.
                let jcc = if i + 1 < jmp_idx
                    && block[i + 1].normalized_mnemonic().starts_with('j')
                {
                    block[i + 1].normalized_mnemonic()
                } else {
                    "ja".to_string()
                };
                if let Some(entry_count) = try_bound_to_count(bound, &jcc, false, max_entries) {
                    let idx_canon = canonical_name(cmp_reg);
                    let bias = compute_bias(block, i, &idx_canon);
                    return Some((entry_count, bias, Some(idx_canon)));
                }
            }
        }
    }

    // 2) Predecessor block in methodInstructions: `cmp rIdx, imm; jcc target`.
    if let Some(method_instructions) = method_instructions {
        if !block.is_empty() {
            let block_start = block[0].address;
            for i in 1..method_instructions.len() {
                let jcc = &method_instructions[i];
                let j_mnem = jcc.normalized_mnemonic();
                if !j_mnem.starts_with('j') || j_mnem == "jmp" {
                    continue;
                }

                let taken_to_switch = jcc.branch_target == Some(branch_address)
                    || jcc
                        .branch_target
                        .is_some_and(|bt| bt >= block_start && bt <= branch_address);
                let next_address = jcc.next_address();
                let fall_to_switch =
                    next_address >= block_start && next_address <= branch_address;
                if !taken_to_switch && !fall_to_switch {
                    continue;
                }

                let cmp = &method_instructions[i - 1];
                if cmp.normalized_mnemonic() == "cmp" && cmp.operands.len() >= 2 {
                    if let (Some(cmp_reg), Some(bound)) = (
                        cmp.operands[0].register.as_ref(),
                        cmp.operands[1].immediate,
                    ) {
                        if let Some(entry_count) =
                            try_bound_to_count(bound, &j_mnem, taken_to_switch, max_entries)
                        {
                            let idx_canon = canonical_name(cmp_reg);
                            let bias = compute_bias(method_instructions, i - 1, &idx_canon);
                            return Some((entry_count, bias, Some(idx_canon)));
                        }
                    }
                }
            }
        }
    }

    None
}

fn try_bound_to_count(
    bound: i64,
    jcc_mnemonic: &str,
    taken_to_switch: bool,
    max_entries: i32,
) -> Option<i32> {
    if bound < 0 {
        return None;
    }

    let count: i64 = match (jcc_mnemonic, taken_to_switch) {
        ("ja" | "jnbe" | "jg" | "jnle", false) => bound + 1,
        ("jae" | "jnb" | "jnc" | "jge" | "jnl", false) => bound,
        ("jbe" | "jna" | "jle" | "jng", true) => bound + 1,
        ("jb" | "jnae" | "jc" | "jl" | "jnge", true) => bound,
        _ => -1,
    };
    if count <= 0 || count > max_entries as i64 {
        return None;
    }

    Some(count as i32)
}

fn compute_bias(insns: &[DecodedInstruction], compare_idx: usize, reg_canon: &str) -> i64 {
    let classifier = X64InstructionFlowClassifier::new();
    let mut current = reg_canon.to_string();
    for i in (0..compare_idx).rev() {
        let ins = &insns[i];
        if classifier.classify(ins) != X64FlowKind::Normal {
            return 0;
        }

        if ins.operands.len() < 2 {
            continue;
        }
        let dst_matches = ins.operands[0]
            .register
            .as_ref()
            .is_some_and(|register| canonical_name(register).eq_ignore_ascii_case(&current));
        if !dst_matches {
            continue;
        }

        let mnem = ins.normalized_mnemonic();
        if mnem == "sub" {
            if let Some(sub_imm) = ins.operands[1].immediate {
                return sub_imm;
            }
        }

        if mnem == "add" {
            if let Some(add_imm) = ins.operands[1].immediate {
                return -add_imm;
            }
        }

        if mnem == "lea" {
            if let Some(lea_mem) = ins.operands[1].memory.as_ref() {
                if lea_mem.index.is_none() {
                    if let Some(lea_base) = lea_mem.base.as_ref() {
                        // `lea eax, [rdi - min]`
                        if lea_mem.displacement != 0 {
                            return -lea_mem.displacement;
                        }

                        current = canonical_name(lea_base);
                        continue;
                    }
                }
            }
        }

        if matches!(mnem.as_str(), "mov" | "movsxd" | "movzx") {
            if let Some(src) = ins.operands[1].register.as_ref() {
                current = canonical_name(src);
                continue;
            }
        }

        return 0;
    }

    0
}

fn try_validate_table_range(
    image: &ElfImage,
    table_address: u64,
    entry_count: i32,
    entry_width: i32,
) -> bool {
    if entry_count <= 0 || entry_width <= 0 {
        return false;
    }

    let mut remaining: Option<u64> = None;
    for section in &image.sections {
        if section.address != 0
            && section.size > 0
            && section.section_type != ElfSectionType::NO_BITS
            && table_address >= section.address
            && table_address - section.address < section.size
        {
            remaining = Some(section.size - (table_address - section.address));
            break;
        }
    }

    if remaining.is_none() {
        for segment in &image.load_segments {
            if segment.is_readable() && segment.contains_file_address(table_address) {
                remaining = Some(segment.file_size - (table_address - segment.virtual_address));
                break;
            }
        }
    }

    remaining.is_some_and(|available| {
        entry_count as u64 <= available / entry_width as u64
    })
}
