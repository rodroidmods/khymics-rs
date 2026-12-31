//! Port of `Khymics.Decompiler/Disassembly/CallCloneResolver.cs`.
//!
//! il2cpp 给跨编译单元内联准备的 `_inline` 小方法，clang 没内联时留在调用方单元里的本地副本：不在方法指针表里，
//! 按值的结构体摊成标量和栈实参传（`Matrix4x4.TRS` 的副本收 s0..s7 加栈上两格）。调用点没有签名可依，实参排不回去。
//! 这种副本是直线代码（开帧、几条搬运、一次转调、收尾），按机器码并进调用方：`bl` 换成跳到副本，`ret` 换成跳回下一条。

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use super::arm64_control_flow_graph::ICallCloneResolver;
use super::arm64_instruction_classifier::{Arm64FlowInstructionKind, Arm64InstructionClassifier};
use super::instruction_model::{
    DecodedInstruction, IInstructionDecoder, MemoryOperand, Operand, OperandKind, RegisterClass,
};
use super::method_boundaries::IMethodBoundaryProvider;
use crate::binary::eh_frame_reader::EhFrameReader;
use crate::binary::elf_image::ElfImage;

const MAXIMUM_BYTES: u64 = 256;
// 与 InstructionSubstitutions.IslandBase (1<<44) 和 TailUnmerging (1<<48) 完全隔离的独立合成地址带：[1<<45, 1<<48)。
const CLONE_BASE: u64 = 1 << 45;
const COPY_STRIDE: u64 = 1 << 40;
const MAXIMUM_COPIES: i32 = 224;

struct CallCloneState {
    clones: HashMap<u64, Vec<DecodedInstruction>>,
    functions: Option<HashMap<u64, u64>>,
}

/// `sealed class ImageCallCloneResolver`.
pub struct ImageCallCloneResolver {
    image: Arc<ElfImage>,
    decoder: Arc<dyn IInstructionDecoder + Send + Sync>,
    methods: Arc<dyn IMethodBoundaryProvider + Send + Sync>,
    is_bound: Arc<dyn Fn(u64) -> bool + Send + Sync>,
    no_return: HashSet<u64>,
    state: Mutex<CallCloneState>,
}

impl ImageCallCloneResolver {
    pub fn new(
        image: Arc<ElfImage>,
        decoder: Arc<dyn IInstructionDecoder + Send + Sync>,
        methods: Arc<dyn IMethodBoundaryProvider + Send + Sync>,
        is_bound: Arc<dyn Fn(u64) -> bool + Send + Sync>,
        no_return: HashSet<u64>,
    ) -> Self {
        Self {
            image,
            decoder,
            methods,
            is_bound,
            no_return,
            state: Mutex::new(CallCloneState {
                clones: HashMap::new(),
                functions: None,
            }),
        }
    }

    fn as_branch(instruction: &DecodedInstruction, target: u64) -> DecodedInstruction {
        DecodedInstruction {
            mnemonic: "b".to_string(),
            operands: vec![Operand::immediate_value(target as i64, None)],
            operand_text: Some(format!("#0x{target:x}")),
            branch_target: Some(target),
            raw_word: None,
            ..instruction.clone()
        }
    }

    fn decode(&self, target: u64, state: &mut CallCloneState) -> Vec<DecodedInstruction> {
        if self.no_return.contains(&target) || (self.is_bound)(target) {
            return Vec::new();
        }

        if let Some(boundary) = self.methods.try_get_method(target) {
            if boundary.start_address == target {
                return Vec::new();
            }
        }

        if state.functions.is_none() {
            state.functions = Some(self.build_functions());
        }

        let end = match state.functions.as_ref().and_then(|map| map.get(&target)) {
            Some(&end) => end,
            None => return Vec::new(),
        };
        if end <= target || end - target > MAXIMUM_BYTES {
            return Vec::new();
        }

        let size = match i32::try_from(end - target) {
            Ok(size) => size,
            Err(_) => return Vec::new(),
        };
        let bytes = match self.image.read_bytes(target, size) {
            Ok(bytes) => bytes.to_vec(),
            Err(_) => return Vec::new(),
        };

        let decoded = self.decoder.decode(&bytes, target, 0).instructions;
        let mut managed_calls = 0i32;
        for (index, instruction) in decoded.iter().enumerate() {
            match Arm64InstructionClassifier::classify(instruction) {
                Arm64FlowInstructionKind::Normal => {}
                Arm64FlowInstructionKind::DirectCall => {
                    if let Some(callee) = Arm64InstructionClassifier::get_target(instruction) {
                        if let Some(called) = self.methods.try_get_method(callee) {
                            if called.start_address == callee {
                                managed_calls += 1;
                            }
                        }
                    }
                }
                Arm64FlowInstructionKind::Return if index == decoded.len() - 1 => {}
                _ => return Vec::new(),
            }
        }

        // 转调到表里的方法才说明这是托管代码的副本；运行时自己的 C++ 小函数不碰。
        let last_is_return = decoded.last().map_or(false, |instruction| {
            Arm64InstructionClassifier::classify(instruction) == Arm64FlowInstructionKind::Return
        });
        if managed_calls > 0 && !decoded.is_empty() && last_is_return {
            Self::without_own_frame(&decoded)
        } else {
            Vec::new()
        }
    }

    fn build_functions(&self) -> HashMap<u64, u64> {
        let fdes = EhFrameReader::parse(&self.image)
            .map(|result| result.fdes)
            .unwrap_or_default();
        let mut grouped: HashMap<u64, u64> = HashMap::new();
        for fde in &fdes {
            let end = fde.start_address.saturating_add(fde.address_range);
            match grouped.get_mut(&fde.start_address) {
                Some(existing) => {
                    if end < *existing {
                        *existing = end;
                    }
                }
                None => {
                    grouped.insert(fde.start_address, end);
                }
            }
        }
        grouped
    }

    /// 副本自己开的帧摊到调用方的 sp 下面：sp 在调用方里全程不变，帧变量恢复才认得出同一个帧。
    fn without_own_frame(decoded: &[DecodedInstruction]) -> Vec<DecodedInstruction> {
        let mut opening_index = 0usize;
        while opening_index < decoded.len() && is_prologue_hint(&decoded[opening_index]) {
            opening_index += 1;
        }

        if opening_index >= decoded.len() {
            return Vec::new();
        }

        let frame = frame_opening(&decoded[opening_index]);
        if frame > 0 && has_outgoing_stack_arguments(decoded, opening_index, frame) {
            return Vec::new();
        }

        let mut closed = frame == 0;
        let mut body: Vec<DecodedInstruction> = Vec::with_capacity(decoded.len());
        for index in 0..decoded.len() {
            let instruction = &decoded[index];
            if is_prologue_or_epilogue_hint(instruction) {
                body.push(nop_instruction(instruction));
                continue;
            }

            if (index == opening_index && frame != 0 && is_stack_adjust(instruction, "sub", frame))
                || (frame != 0
                    && !closed
                    && index > opening_index
                    && is_stack_adjust(instruction, "add", frame))
            {
                closed |= index > opening_index;
                body.push(nop_instruction(instruction));
                continue;
            }

            if !instruction.operands.iter().any(mentions_stack_pointer) {
                body.push(instruction.clone());
                continue;
            }

            if frame != 0 && closed {
                return Vec::new();
            }

            match rebased(instruction, frame, &mut closed) {
                Some(rebased) => body.push(rebased),
                None => return Vec::new(),
            }
        }

        if closed { body } else { Vec::new() }
    }
}

impl ICallCloneResolver for ImageCallCloneResolver {
    fn try_resolve(
        &self,
        call: &DecodedInstruction,
        copy: i32,
    ) -> Option<(DecodedInstruction, Vec<DecodedInstruction>)> {
        let target = Arm64InstructionClassifier::get_target(call)?;

        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let existing = state.clones.get(&target).cloned();
        let clone = match existing {
            Some(clone) => clone,
            None => {
                let clone = self.decode(target, &mut state);
                state.clones.insert(target, clone.clone());
                clone
            }
        };
        drop(state);

        if clone.is_empty() || copy < 0 || copy >= MAXIMUM_COPIES {
            return None;
        }

        let shift = CLONE_BASE + (copy as u64) * COPY_STRIDE;
        let back = call.next_address();
        let body: Vec<DecodedInstruction> = clone
            .iter()
            .map(|instruction| {
                let base = if Arm64InstructionClassifier::classify(instruction)
                    == Arm64FlowInstructionKind::Return
                {
                    Self::as_branch(instruction, back)
                } else {
                    instruction.clone()
                };
                DecodedInstruction {
                    address: instruction.address.wrapping_add(shift),
                    ..base
                }
            })
            .collect();
        let branch = Self::as_branch(call, target.wrapping_add(shift));
        Some((branch, body))
    }
}

fn nop_instruction(instruction: &DecodedInstruction) -> DecodedInstruction {
    DecodedInstruction {
        mnemonic: "nop".to_string(),
        operands: Vec::new(),
        operand_text: None,
        raw_word: None,
        ..instruction.clone()
    }
}

fn is_prologue_hint(instruction: &DecodedInstruction) -> bool {
    matches!(
        instruction.normalized_mnemonic().as_str(),
        "bti" | "paciasp" | "pacibsp" | "nop"
    )
}

fn is_prologue_or_epilogue_hint(instruction: &DecodedInstruction) -> bool {
    matches!(
        instruction.normalized_mnemonic().as_str(),
        "bti" | "paciasp" | "pacibsp" | "autiasp" | "autibsp" | "xpaclri"
    )
}

fn has_outgoing_stack_arguments(
    decoded: &[DecodedInstruction],
    opening_index: usize,
    frame: i64,
) -> bool {
    let mut first_call: i64 = -1;
    for index in opening_index..decoded.len() {
        if Arm64InstructionClassifier::classify(&decoded[index])
            == Arm64FlowInstructionKind::DirectCall
        {
            first_call = index as i64;
            break;
        }
    }

    if first_call < 0 {
        return false;
    }
    let first_call = first_call as usize;

    let mut address_taken: Vec<i64> = Vec::new();
    let mut reloaded_after_call: HashSet<i64> = HashSet::new();
    for index in opening_index..decoded.len() {
        let instruction = &decoded[index];
        let mnemonic = instruction.normalized_mnemonic();
        if index < first_call {
            if mnemonic == "add" {
                let ops = &instruction.operands;
                if let [dst_op, src_op, off_op] = ops.as_slice() {
                    if let (Some(dst), Some(src), Some(offset)) = (
                        dst_op.register.as_ref(),
                        src_op.register.as_ref(),
                        off_op.immediate,
                    ) {
                        if dst.class == RegisterClass::GeneralPurpose
                            && dst.index != 29
                            && src.class == RegisterClass::StackPointer
                            && offset >= 0
                            && offset < frame
                        {
                            address_taken.push(offset);
                        }
                    }
                }
            } else if mnemonic == "mov" {
                let ops = &instruction.operands;
                if let [dst_op, src_op] = ops.as_slice() {
                    if let (Some(dst), Some(src)) =
                        (dst_op.register.as_ref(), src_op.register.as_ref())
                    {
                        if dst.class == RegisterClass::GeneralPurpose
                            && dst.index != 29
                            && src.class == RegisterClass::StackPointer
                        {
                            address_taken.push(0);
                        }
                    }
                }
            }
        } else if index > first_call && is_stack_load(&mnemonic) {
            if let Some(offsets) = try_get_frame_slot_offsets(instruction, frame) {
                reloaded_after_call.extend(offsets);
            }
        }
    }

    for index in opening_index..first_call {
        let instruction = &decoded[index];
        let mnemonic = instruction.normalized_mnemonic();
        if !is_stack_store(&mnemonic) {
            continue;
        }
        let offsets = match try_get_frame_slot_offsets(instruction, frame) {
            Some(offsets) => offsets,
            None => continue,
        };

        for offset in offsets {
            if offset < 0 || offset >= frame {
                continue;
            }
            if reloaded_after_call.contains(&offset) {
                continue;
            }
            if address_taken.iter().any(|taken| *taken <= offset) {
                continue;
            }
            return true;
        }
    }

    false
}

fn is_stack_store(mnemonic: &str) -> bool {
    matches!(
        mnemonic,
        "str"
            | "stp"
            | "stur"
            | "strb"
            | "strh"
            | "sturb"
            | "sturh"
            | "stnp"
            | "stlr"
            | "stlrb"
            | "stlrh"
            | "stlur"
    )
}

fn is_stack_load(mnemonic: &str) -> bool {
    matches!(
        mnemonic,
        "ldr"
            | "ldp"
            | "ldur"
            | "ldrb"
            | "ldrh"
            | "ldurb"
            | "ldurh"
            | "ldrsb"
            | "ldrsh"
            | "ldrsw"
            | "ldursb"
            | "ldursh"
            | "ldursw"
            | "ldnp"
            | "ldpsw"
    )
}

fn try_get_frame_slot_offsets(instruction: &DecodedInstruction, frame: i64) -> Option<Vec<i64>> {
    let mut mem_index: i64 = -1;
    for (index, operand) in instruction.operands.iter().enumerate() {
        if let Some(memory) = operand.memory.as_ref() {
            if memory
                .base
                .as_ref()
                .map_or(false, |base| base.class == RegisterClass::StackPointer)
                && memory.index.is_none()
            {
                mem_index = index as i64;
                break;
            }
        }
    }

    if mem_index < 1 {
        return None;
    }
    let mem_index = mem_index as usize;
    let memory = instruction.operands[mem_index].memory.as_ref()?;

    let base_offset: i64;
    if memory.write_back && !memory.post_indexed && memory.displacement == -frame {
        base_offset = 0;
    } else if memory.post_indexed {
        base_offset = 0;
    } else if !memory.write_back && !memory.post_indexed {
        base_offset = memory.displacement;
    } else {
        return None;
    }

    let reg_width: i64 = match instruction
        .operands
        .first()
        .and_then(|operand| operand.register.as_ref())
        .map(|register| register.width)
    {
        Some(width) if width > 0 => (width / 8) as i64,
        _ => 8,
    };

    let mut offsets = Vec::with_capacity(mem_index);
    for lane in 0..mem_index {
        offsets.push(base_offset + (lane as i64) * reg_width);
    }
    Some(offsets)
}

fn frame_opening(first: &DecodedInstruction) -> i64 {
    if first.normalized_mnemonic() == "sub" {
        let ops = &first.operands;
        if let [dst_op, src_op, imm_op] = ops.as_slice() {
            if dst_op.register.as_ref().map_or(false, |register| {
                register.class == RegisterClass::StackPointer
            }) && src_op.register.as_ref().map_or(false, |register| {
                register.class == RegisterClass::StackPointer
            }) {
                if let Some(size) = imm_op.immediate {
                    return size;
                }
            }
        }
    }

    for operand in &first.operands {
        if let Some(memory) = operand.memory.as_ref() {
            if memory.write_back
                && !memory.post_indexed
                && memory.base.as_ref().map_or(false, |register| {
                    register.class == RegisterClass::StackPointer
                })
                && memory.displacement < 0
            {
                return -memory.displacement;
            }
        }
    }

    0
}

fn is_stack_adjust(instruction: &DecodedInstruction, mnemonic: &str, frame: i64) -> bool {
    if instruction.normalized_mnemonic() != mnemonic {
        return false;
    }
    let ops = &instruction.operands;
    if let [dst_op, src_op, imm_op] = ops.as_slice() {
        dst_op.register.as_ref().map_or(false, |register| {
            register.class == RegisterClass::StackPointer
        }) && src_op.register.as_ref().map_or(false, |register| {
            register.class == RegisterClass::StackPointer
        }) && imm_op.immediate == Some(frame)
    } else {
        false
    }
}

fn mentions_stack_pointer(operand: &Operand) -> bool {
    operand.register.as_ref().map_or(false, |register| {
        register.class == RegisterClass::StackPointer
    }) || operand
        .memory
        .as_ref()
        .and_then(|memory| memory.base.as_ref())
        .map_or(false, |register| {
            register.class == RegisterClass::StackPointer
        })
        || operand
            .memory
            .as_ref()
            .and_then(|memory| memory.index.as_ref())
            .map_or(false, |register| {
                register.class == RegisterClass::StackPointer
            })
}

fn rebased(
    instruction: &DecodedInstruction,
    frame: i64,
    closed: &mut bool,
) -> Option<DecodedInstruction> {
    let mnemonic = instruction.normalized_mnemonic();

    // `add x0, sp, #k` 取帧上一格的地址。
    if mnemonic == "add" {
        if let [target_op, stack_op, amount_op] = instruction.operands.as_slice() {
            if let (Some(target), Some(stack), Some(offset)) = (
                target_op.register.as_ref(),
                stack_op.register.as_ref(),
                amount_op.immediate,
            ) {
                if target.class != RegisterClass::StackPointer
                    && stack.class == RegisterClass::StackPointer
                {
                    return Some(DecodedInstruction {
                        mnemonic: if offset >= frame { "add" } else { "sub" }.to_string(),
                        operands: vec![
                            target_op.clone(),
                            stack_op.clone(),
                            Operand::immediate_value(
                                offset.wrapping_sub(frame).wrapping_abs(),
                                None,
                            ),
                        ],
                        operand_text: None,
                        raw_word: None,
                        ..instruction.clone()
                    });
                }
            }
        }
    }

    if mnemonic == "mov" {
        if let [copy_op, source_op] = instruction.operands.as_slice() {
            if let (Some(copy), Some(source)) =
                (copy_op.register.as_ref(), source_op.register.as_ref())
            {
                if copy.class != RegisterClass::StackPointer
                    && source.class == RegisterClass::StackPointer
                {
                    return Some(DecodedInstruction {
                        mnemonic: "sub".to_string(),
                        operands: vec![
                            copy_op.clone(),
                            source_op.clone(),
                            Operand::immediate_value(frame, None),
                        ],
                        operand_text: None,
                        raw_word: None,
                        ..instruction.clone()
                    });
                }
            }
        }
    }

    let mut operands: Vec<Operand> = Vec::with_capacity(instruction.operands.len());
    let mut index = 0usize;
    while index < instruction.operands.len() {
        let operand = &instruction.operands[index];
        if operand.register.as_ref().map_or(false, |register| {
            register.class == RegisterClass::StackPointer
        }) {
            return None;
        }

        let memory = match operand.memory.as_ref() {
            Some(memory)
                if memory.base.as_ref().map_or(false, |register| {
                    register.class == RegisterClass::StackPointer
                }) && memory.index.is_none() =>
            {
                memory
            }
            _ => {
                operands.push(operand.clone());
                index += 1;
                continue;
            }
        };

        // ARM64 post-index `[sp], #N` 的 `#N` 既可能折在 memory.Displacement，也可能作为紧随其后的独立 Immediate 操作数。
        let mut post_delta = memory.displacement;
        let mut consume_next_immediate = false;
        if memory.post_indexed && post_delta == 0 && index + 1 < instruction.operands.len() {
            let next = &instruction.operands[index + 1];
            if next.kind == OperandKind::Immediate {
                if let Some(trailing) = next.immediate {
                    post_delta = trailing;
                    consume_next_immediate = true;
                }
            }
        }

        // `[sp, #-N]!` 开帧，`[sp], #N` 收帧：这两种写法的位置都是帧底（调用方 sp - N）。
        let displacement: Option<i64> =
            if memory.write_back && !memory.post_indexed && memory.displacement == -frame {
                Some(-frame)
            } else if memory.post_indexed && post_delta == frame {
                Some(-frame)
            } else if !memory.write_back && !memory.post_indexed {
                Some(memory.displacement - frame)
            } else {
                None
            };
        let moved = displacement?;

        *closed |= memory.post_indexed;
        let moved_memory = MemoryOperand {
            displacement: moved,
            write_back: false,
            post_indexed: false,
            ..memory.clone()
        };
        operands.push(Operand {
            memory: Some(moved_memory),
            ..operand.clone()
        });
        if consume_next_immediate {
            index += 1;
        }
        index += 1;
    }

    Some(DecodedInstruction {
        operands,
        operand_text: None,
        raw_word: None,
        ..instruction.clone()
    })
}
