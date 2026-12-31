//! Port of `Khymics.Decompiler/Disassembly/OutlinedThunkResolver.cs`.
//!
//! 解析"外联指令岛"：链接器把方法里放不下的一两条指令挪到远处，用一条 `b` 跳过去、
//! 再跳回原处的下一条。目标不在方法范围内，但控制流一定会回来，所以它不是尾调用。

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use super::arm64_control_flow_graph::IOutlinedThunkResolver;
use super::arm64_instruction_classifier::{Arm64FlowInstructionKind, Arm64InstructionClassifier};
use super::instruction_model::{ConditionCode, DecodedInstruction, IInstructionDecoder, Operand};
use crate::binary::elf_image::ElfImage;

/// `sealed class ImageOutlinedThunkResolver`.
pub struct ImageOutlinedThunkResolver {
    image: Arc<ElfImage>,
    decoder: Arc<dyn IInstructionDecoder + Send + Sync>,
    maximum_instructions: i32,
    cache: Mutex<HashMap<(u64, u64), Vec<DecodedInstruction>>>,
}

impl ImageOutlinedThunkResolver {
    pub fn new(
        image: Arc<ElfImage>,
        decoder: Arc<dyn IInstructionDecoder + Send + Sync>,
        maximum_instructions: i32,
    ) -> Self {
        Self {
            image,
            decoder,
            maximum_instructions,
            cache: Mutex::new(HashMap::new()),
        }
    }

    fn resolve(
        &self,
        branch_target: u64,
        method_start: u64,
        method_end: u64,
    ) -> Vec<DecodedInstruction> {
        let bytes = match self
            .image
            .read_bytes(branch_target, self.maximum_instructions * 4)
        {
            Ok(bytes) => bytes.to_vec(),
            Err(_) => return Vec::new(),
        };

        let decoded = self.decoder.decode(&bytes, branch_target, 0).instructions;
        let mut body: Vec<DecodedInstruction> = Vec::new();
        for instruction in &decoded {
            let kind = Arm64InstructionClassifier::classify(instruction);
            if kind == Arm64FlowInstructionKind::Normal {
                // 岛里只允许纯直线指令；一旦出现调用或条件分支就不是简单的绕行。
                body.push(instruction.clone());
                continue;
            }

            if kind == Arm64FlowInstructionKind::IndirectBranch {
                if let Some(veneer_target) =
                    Self::try_resolve_linker_veneer_target(&body, instruction)
                {
                    if veneer_target >= method_start && veneer_target < method_end {
                        // AArch64 >128MB .text 链接器长跳转 veneer（adrp x16; add x16, x16, #off; br x16）：还原回直接跳转到目标地址。
                        body.push(DecodedInstruction::create(
                            instruction.address,
                            instruction.size,
                            "b",
                            Some(vec![Operand::immediate_value(
                                veneer_target as i64,
                                Some(format!("0x{veneer_target:X}")),
                            )]),
                            None,
                            ConditionCode::None,
                            Some(veneer_target),
                            None,
                            0,
                            None,
                        ));
                        return body;
                    }
                }
            }

            if kind != Arm64FlowInstructionKind::DirectBranch {
                return Vec::new();
            }

            // 必须跳回本方法内部才算绕行；跳去别处就是普通尾调用，交回原逻辑处理。
            match Arm64InstructionClassifier::get_target(instruction) {
                Some(back) if back >= method_start && back < method_end => {}
                _ => return Vec::new(),
            }

            body.push(instruction.clone());
            return body;
        }

        Vec::new()
    }

    fn try_resolve_linker_veneer_target(
        prelude: &[DecodedInstruction],
        branch: &DecodedInstruction,
    ) -> Option<u64> {
        let reg_index = branch.operands.first()?.register.as_ref()?.index;
        if reg_index != 16 && reg_index != 17 {
            return None;
        }

        let mut page: Option<u64> = None;
        let mut addend: i64 = 0;
        for ins in prelude {
            let m = ins.normalized_mnemonic();
            if m == "adrp" {
                if let [dst_op, imm_op] = ins.operands.as_slice() {
                    if let (Some(dst), Some(imm)) = (dst_op.register.as_ref(), imm_op.immediate) {
                        if dst.index == reg_index {
                            page = Some(imm as u64);
                        }
                    }
                }
            } else if m == "add" {
                if let [dst_op, src_op, off_op] = ins.operands.as_slice() {
                    if let (Some(dst), Some(src), Some(off)) = (
                        dst_op.register.as_ref(),
                        src_op.register.as_ref(),
                        off_op.immediate,
                    ) {
                        if dst.index == reg_index && src.index == reg_index {
                            addend += off;
                        }
                    }
                }
            }
        }

        let page = page?;
        Some((page as i64).wrapping_add(addend) as u64)
    }
}

impl IOutlinedThunkResolver for ImageOutlinedThunkResolver {
    fn try_resolve(
        &self,
        branch_target: u64,
        method_start: u64,
        method_end: u64,
    ) -> Option<Vec<DecodedInstruction>> {
        let mut cache = self
            .cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let key = (branch_target, method_start);
        let cached = match cache.get(&key).cloned() {
            Some(cached) => cached,
            None => {
                let resolved = self.resolve(branch_target, method_start, method_end);
                cache.insert(key, resolved.clone());
                resolved
            }
        };

        if cached.is_empty() {
            None
        } else {
            Some(cached)
        }
    }
}
