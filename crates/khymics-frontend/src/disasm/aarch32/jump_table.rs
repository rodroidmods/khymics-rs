//! AArch32 jump table resolution.
//!
//! Two shapes clang emits on ARM32:
//!
//! 1. `tbb [pc, rM]` / `tbh [pc, rM, lsl #1]` (or with a table base register
//!    loaded by `add rT, pc, #imm`, `adr rT, label` or a literal pool load):
//!    the table holds byte (tbb) or halfword (tbh) offsets from the table
//!    base, each entry naming the address of a `b` instruction that jumps to
//!    the case body;
//! 2. A32 `add<cc> pc, pc, rM, lsl #2`: the table right after the instruction
//!    is a list of `b` instructions, one per case.
//!
//! The case count comes from the `cmp rM, #N` that guards the branch (the
//! same window the arm64 resolver reads). Every target must land inside the
//! method, otherwise the whole table is rejected.

use exarmo_aarch32::{BranchKind, ItState, a32, t32};

use super::super::arm64_jump_table_resolver::DecodedJumpTable;
use super::super::instruction_model::{
    ConditionCode, DecodedInstruction, MemoryOperand, OperandKind,
};
use super::super::method_boundaries::MethodBoundary;
use crate::binary::elf_image::ElfImage;

/// How many instructions back the guard `cmp` is looked for.
const GUARD_LOOKBACK: usize = 32;
/// Upper bound on a table's case count (a bogus `cmp` must not read megabytes).
const MAXIMUM_CASES: i64 = 4096;

pub struct Aarch32JumpTableResolver;

impl Aarch32JumpTableResolver {
    pub fn try_resolve(
        image: &ElfImage,
        block_instructions: &[DecodedInstruction],
        method: &MethodBoundary,
        method_instructions: Option<&[DecodedInstruction]>,
    ) -> Option<DecodedJumpTable> {
        let branch = block_instructions.last()?;
        let mnemonic = branch.normalized_mnemonic();
        let base = mnemonic.split('.').next().unwrap_or(mnemonic.as_str());
        match base {
            "tbb" | "tbh" => Self::resolve_table_branch(
                image,
                block_instructions,
                method,
                method_instructions,
                base == "tbh",
            ),
            "add" | "adds" => {
                Self::resolve_pc_add_table(image, block_instructions, method, method_instructions)
            }
            _ => None,
        }
    }

    fn resolve_table_branch(
        image: &ElfImage,
        block_instructions: &[DecodedInstruction],
        method: &MethodBoundary,
        method_instructions: Option<&[DecodedInstruction]>,
        halfword: bool,
    ) -> Option<DecodedJumpTable> {
        let branch = block_instructions.last()?;
        let memory = memory_of(branch)?;
        let index_register = memory.index.as_ref()?.name.clone();
        let base_register = memory.base.as_ref()?.name.clone();
        let thumb = method.thumb;

        let (bias, count) =
            selector_bound(block_instructions, &index_register, method_instructions, branch.address)?;
        let table_base = if base_register == "pc" {
            branch.address + if thumb { 4 } else { 8 }
        } else {
            table_definition(image, method_instructions?, &base_register, branch.address, thumb)?
        };

        let width = if halfword { 2 } else { 1 };
        let size = count.checked_mul(width)?;
        if size <= 0 || size > 8192 {
            return None;
        }
        let entries = image.read_bytes(table_base, size as i32).ok()?;
        if entries.len() < size as usize {
            return None;
        }

        let mut cases: Vec<(i64, u64)> = Vec::with_capacity(count as usize);
        for index in 0..count {
            let offset = (index * width) as usize;
            let entry = if halfword {
                i64::from(u16::from_le_bytes([entries[offset], entries[offset + 1]]))
            } else {
                i64::from(entries[offset])
            };
            let computed = i64::try_from(table_base).ok()?.checked_add(entry * 2)?;
            if computed < 0 {
                return None;
            }
            let target = computed as u64;
            if target < method.start_address || target >= method.end_address {
                return None;
            }
            let target = follow_direct_branch(image, target, method, thumb).unwrap_or(target);
            if target < method.start_address || target >= method.end_address {
                return None;
            }
            cases.push((bias + index, target));
        }

        if cases.is_empty() {
            None
        } else {
            Some(DecodedJumpTable::new(
                branch.address,
                table_base,
                cases,
            ))
        }
    }

    fn resolve_pc_add_table(
        image: &ElfImage,
        block_instructions: &[DecodedInstruction],
        method: &MethodBoundary,
        method_instructions: Option<&[DecodedInstruction]>,
    ) -> Option<DecodedJumpTable> {
        let branch = block_instructions.last()?;
        if !is_pc_add_table_branch(branch) {
            return None;
        }
        // `add pc, pc, rM, lsl #2` is A32 only; its table starts at pc + 8.
        let index_register = index_register_of(branch)?;
        let (bias, count) =
            selector_bound(block_instructions, &index_register, method_instructions, branch.address)?;
        let table_base = branch.address + 8;
        let size = count.checked_mul(4)?;
        if size <= 0 || size > 8192 {
            return None;
        }

        let mut cases: Vec<(i64, u64)> = Vec::with_capacity(count as usize);
        for index in 0..count {
            let slot = table_base.checked_add((index as u64) * 4)?;
            let target = decode_direct_branch_target(image, slot, false)?;
            if target < method.start_address || target >= method.end_address {
                return None;
            }
            cases.push((bias + index, target));
        }
        if cases.is_empty() {
            None
        } else {
            Some(DecodedJumpTable::new(
                branch.address,
                table_base,
                cases,
            ))
        }
    }
}

fn memory_of(instruction: &DecodedInstruction) -> Option<&MemoryOperand> {
    instruction
        .operands
        .iter()
        .find(|operand| operand.kind == OperandKind::Memory)
        .and_then(|operand| operand.memory.as_ref())
}

/// `add<cc> pc, pc, rM, lsl #2` (A32 switch jump).
fn is_pc_add_table_branch(instruction: &DecodedInstruction) -> bool {
    let mnemonic = instruction.normalized_mnemonic();
    let base = mnemonic.split('.').next().unwrap_or(mnemonic.as_str());
    if !matches!(base, "add" | "adds") {
        return false;
    }
    let registers: Vec<&str> = instruction
        .operands
        .iter()
        .filter(|operand| operand.kind == OperandKind::Register)
        .filter_map(|operand| operand.register.as_ref().map(|r| r.name.as_str()))
        .collect();
    // Destination is pc and the PC is the base of the sum.
    if registers.len() < 2 || registers[0] != "pc" || registers[1] != "pc" {
        return false;
    }
    instruction.condition != ConditionCode::None || registers.len() == 3
}

fn index_register_of(instruction: &DecodedInstruction) -> Option<String> {
    instruction
        .operands
        .iter()
        .filter(|operand| operand.kind == OperandKind::Register)
        .filter_map(|operand| operand.register.as_ref().map(|r| r.name.clone()))
        .nth(2)
}

/// `(bias, count)`: the case values are `bias + 0 .. bias + count - 1`.
///
/// Reads the guard `cmp rM, #N` (count = N + 1) and an optional preceding
/// `sub rM, rM, #bias` that shifts the selector.
fn selector_bound(
    block_instructions: &[DecodedInstruction],
    index_register: &str,
    method_instructions: Option<&[DecodedInstruction]>,
    branch_address: u64,
) -> Option<(i64, i64)> {
    let window: Vec<&DecodedInstruction> = match method_instructions {
        Some(instructions) => {
            let end = instructions
                .iter()
                .position(|instruction| instruction.address == branch_address)
                .unwrap_or(instructions.len());
            let start = end.saturating_sub(GUARD_LOOKBACK);
            instructions[start..end].iter().collect()
        }
        None => block_instructions
            .iter()
            .take(block_instructions.len().saturating_sub(1))
            .collect(),
    };

    let mut bias: i64 = 0;
    for instruction in window.iter().rev() {
        let mnemonic = instruction.normalized_mnemonic();
        let base = mnemonic.split('.').next().unwrap_or(mnemonic.as_str());
        if matches!(base, "cmp" | "cmn") {
            let registers: Vec<&str> = instruction
                .operands
                .iter()
                .filter(|operand| operand.kind == OperandKind::Register)
                .filter_map(|operand| operand.register.as_ref().map(|r| r.name.as_str()))
                .collect();
            if registers.first() != Some(&index_register) {
                continue;
            }
            let immediate = instruction
                .operands
                .iter()
                .find(|operand| operand.kind == OperandKind::Immediate)
                .and_then(|operand| operand.immediate)?;
            if immediate < 0 || immediate >= MAXIMUM_CASES {
                return None;
            }
            return Some((bias, immediate + 1));
        }
        if matches!(base, "sub" | "subs" | "add" | "adds")
            && instruction.condition == ConditionCode::None
            && instruction.branch_target.is_none()
        {
            let registers: Vec<&str> = instruction
                .operands
                .iter()
                .filter(|operand| operand.kind == OperandKind::Register)
                .filter_map(|operand| operand.register.as_ref().map(|r| r.name.as_str()))
                .collect();
            if registers.len() == 2
                && registers[0] == index_register
                && registers[1] == index_register
                && let Some(immediate) = instruction
                    .operands
                    .iter()
                    .find(|operand| operand.kind == OperandKind::Immediate)
                    .and_then(|operand| operand.immediate)
            {
                if matches!(base, "sub" | "subs") {
                    bias += immediate;
                } else {
                    bias -= immediate;
                }
            }
        }
    }
    None
}

/// The table base register's value: the last write to `register` before the
/// branch (`add rT, pc, #imm`, `adr rT, label`, or a literal pool `ldr`).
fn table_definition(
    image: &ElfImage,
    instructions: &[DecodedInstruction],
    register: &str,
    branch_address: u64,
    thumb: bool,
) -> Option<u64> {
    let end = instructions
        .iter()
        .position(|instruction| instruction.address == branch_address)
        .unwrap_or(instructions.len());
    let start = end.saturating_sub(GUARD_LOOKBACK);
    for instruction in instructions[start..end].iter().rev() {
        let destination = instruction
            .operands
            .first()
            .filter(|operand| operand.kind == OperandKind::Register)
            .and_then(|operand| operand.register.as_ref())?;
        if destination.name != register {
            continue;
        }
        let mnemonic = instruction.normalized_mnemonic();
        let base = mnemonic.split('.').next().unwrap_or(mnemonic.as_str());
        let pc_value = if thumb {
            (instruction.address + 4) & !3
        } else {
            instruction.address + 8
        };
        match base {
            "adr" => {
                let immediate = instruction
                    .operands
                    .iter()
                    .find(|operand| operand.kind == OperandKind::Immediate)
                    .and_then(|operand| operand.immediate)?;
                return Some(immediate as u64);
            }
            "add" | "adds" => {
                let registers: Vec<&str> = instruction
                    .operands
                    .iter()
                    .filter(|operand| operand.kind == OperandKind::Register)
                    .filter_map(|operand| operand.register.as_ref().map(|r| r.name.as_str()))
                    .collect();
                if registers.get(1) == Some(&"pc")
                    && let Some(immediate) = instruction
                        .operands
                        .iter()
                        .find(|operand| operand.kind == OperandKind::Immediate)
                        .and_then(|operand| operand.immediate)
                {
                    return Some(pc_value.wrapping_add(immediate as u64));
                }
                return None;
            }
            "ldr" => {
                // `ldr rT, [pc, #imm]`: exarmo resolves the literal-pool address
                // into the immediate operand (no memory operand); the literal
                // holds the table pointer and is usually R_ARM_RELATIVE relocated.
                if let Some(memory) = memory_of(instruction) {
                    let base_register = memory.base.as_ref()?;
                    if base_register.name != "pc" || memory.index.is_some() {
                        return None;
                    }
                    let address = pc_value.wrapping_add(memory.displacement as u64);
                    let value = image
                        .try_read_relocated_pointer(address)
                        .or_else(|| image.try_read_uint32(address).map(u64::from))?;
                    return Some(value);
                }
                let literal = instruction
                    .operands
                    .iter()
                    .find(|operand| operand.kind == OperandKind::Immediate)
                    .and_then(|operand| operand.immediate)?;
                if literal < 0 {
                    return None;
                }
                let address = literal as u64;
                let value = image
                    .try_read_relocated_pointer(address)
                    .or_else(|| image.try_read_uint32(address).map(u64::from))?;
                return Some(value);
            }
            _ => return None,
        }
    }
    None
}

fn decode_instruction(image: &ElfImage, address: u64, thumb: bool) -> Option<exarmo_aarch32::Instruction> {
    if thumb {
        let first_bytes = image.read_bytes(address, 2).ok()?;
        if first_bytes.len() < 2 {
            return None;
        }
        let first = u16::from_le_bytes([first_bytes[0], first_bytes[1]]);
        let size = t32::length(first) as usize;
        let bytes = image.read_bytes(address, size as i32).ok()?;
        if bytes.len() < size {
            return None;
        }
        t32::decode_bytes(&bytes[..size], ItState::Outside).ok()
    } else {
        let word = image.try_read_uint32(address)?;
        a32::decode_word(word).ok()
    }
}

/// The target of a direct unconditional `b` at `address`, if there is one.
fn decode_direct_branch_target(image: &ElfImage, address: u64, thumb: bool) -> Option<u64> {
    let instruction = decode_instruction(image, address, thumb)?;
    let branch = instruction.at(address).branch();
    if branch.kind == BranchKind::Direct && !branch.conditional {
        branch.target
    } else {
        None
    }
}

/// `tbb`/`tbh` table entries point at `b` instructions; follow one hop to the
/// case body when the slot is an unconditional direct branch.
fn follow_direct_branch(
    image: &ElfImage,
    address: u64,
    method: &MethodBoundary,
    thumb: bool,
) -> Option<u64> {
    let target = decode_direct_branch_target(image, address, thumb)?;
    if target >= method.start_address && target < method.end_address {
        Some(target)
    } else {
        None
    }
}
