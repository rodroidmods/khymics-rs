//! `ExarmoArm32Decoder`: decodes A32 / T32 code with `exarmo-aarch32` into
//! the shared `DecodedInstruction` model.
//!
//! The instruction set is chosen from the entry address: IL2CPP arm32 method
//! pointers carry the Thumb bit (bit 0 set) for T32 methods, so an odd
//! `start_address` selects T32 and an even one A32. `force_thumb` overrides
//! that for callers that already know the mode.

use exarmo_aarch32::{Instruction, ItState, a32, t32};

use super::super::instruction_model::{
    DecodedInstruction, DecoderDiagnostic, DecoderDiagnosticSeverity, IInstructionDecoder,
    InstructionDecodeResult,
};
use super::operands;

pub struct ExarmoArm32Decoder {
    force_thumb: bool,
}

impl ExarmoArm32Decoder {
    /// Decodes A32 for even entry addresses and T32 for odd ones (the Thumb
    /// bit of an arm32 function pointer).
    pub fn new() -> Self {
        Self { force_thumb: false }
    }

    /// Always decodes T32, whatever the entry address.
    pub fn thumb() -> Self {
        Self { force_thumb: true }
    }

    /// Always decodes A32, whatever the entry address.
    pub fn arm() -> Self {
        Self { force_thumb: false }
    }

    fn decode_one(
        &self,
        code: &[u8],
        start_address: u64,
        limit: usize,
    ) -> (Vec<DecodedInstruction>, Vec<DecoderDiagnostic>) {
        let thumb = self.force_thumb || (start_address & 1) != 0;
        let base = start_address & !1;
        let mut result: Vec<DecodedInstruction> = Vec::new();
        let mut diagnostics: Vec<DecoderDiagnostic> = Vec::new();
        let mut decode_error: Option<String> = None;
        let mut skipped_words: usize = 0;

        if thumb {
            let mut state = ItState::Outside;
            let mut rest = code;
            let mut address = base;
            while !rest.is_empty() && result.len() < limit {
                let first = u16::from_le_bytes([rest[0], rest.get(1).copied().unwrap_or(0)]);
                let size = t32::length(first) as usize;
                if rest.len() < size {
                    decode_error = Some(format!("truncated T32 instruction at {address:#x}"));
                    break;
                }
                match t32::decode_bytes(&rest[..size], state) {
                    Ok(instruction) => {
                        let raw_word = if size == 4 {
                            let second = u16::from_le_bytes([rest[2], rest[3]]);
                            Some((u32::from(first) << 16) | u32::from(second))
                        } else {
                            Some(u32::from(first))
                        };
                        result.push(build(
                            &instruction,
                            address,
                            size as i32,
                            &rest[..size],
                            raw_word,
                            true,
                        ));
                        state = state.after(&instruction);
                    }
                    Err(error) => {
                        // 内嵌数据 / 字面量池：跳过这两个字节继续解，别让方法后半段丢掉。
                        skipped_words += 1;
                        if decode_error.is_none() {
                            decode_error = Some(format!("{error:?} at {address:#x}"));
                        }
                        state = ItState::Outside;
                        rest = &rest[2.min(rest.len())..];
                        address += 2;
                        continue;
                    }
                }
                rest = &rest[size..];
                address += size as u64;
            }
        } else {
            for (index, chunk) in code.chunks_exact(4).enumerate() {
                if result.len() >= limit {
                    break;
                }
                let address = base + (index as u64) * 4;
                let word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                match a32::decode_word(word) {
                    Ok(instruction) => {
                        result.push(build(
                            &instruction,
                            address,
                            4,
                            chunk,
                            Some(word),
                            false,
                        ));
                    }
                    Err(error) => {
                        // 方法中间的字面量池 / 内嵌数据：跳过这一个字继续解，别让池后面的
                        // 分支目标块整段消失（结构化成“缺少目标块”）。
                        skipped_words += 1;
                        if decode_error.is_none() {
                            decode_error = Some(format!("{error:?} at {address:#x}"));
                        }
                    }
                }
            }
        }

        if result.is_empty() {
            diagnostics.push(DecoderDiagnostic::new(
                "CAPSTONE004",
                DecoderDiagnosticSeverity::Error,
                format!(
                    "arm32 解码器未解码任何指令：{}。",
                    decode_error.as_deref().unwrap_or("OK")
                ),
            ));
        } else if let Some(error) = decode_error {
            diagnostics.push(
                DecoderDiagnostic::new(
                    "CAPSTONE005",
                    DecoderDiagnosticSeverity::Warning,
                    format!("arm32 解码器跳过 {skipped_words} 个无法解码的字/半字：{error}。"),
                )
                .with_address(base),
            );
        }

        (result, diagnostics)
    }
}


/// The instruction's mnemonic as the lifter switches on: the base mnemonic,
/// with any datatype suffix (`vadd.f32`), without the condition suffix
/// (`addeq` → `add`) and without the T32 `.w`/`.n` width suffix.
fn mnemonic_text(
    text: &str,
    instruction: &Instruction,
    condition: crate::disasm::instruction_model::ConditionCode,
) -> String {
    let base = instruction.mnemonic().name().to_lowercase();
    if base == "it" {
        return base;
    }
    let full = text
        .split(|c: char| c.is_whitespace())
        .next()
        .unwrap_or("")
        .to_lowercase();
    let cond = match condition {
        crate::disasm::instruction_model::ConditionCode::None => "",
        other => other.as_str(),
    };
    let strip = |token: &str| -> String {
        if !cond.is_empty() && token == format!("{base}{cond}") {
            base.clone()
        } else if token == base {
            base.clone()
        } else if !cond.is_empty() && token.ends_with(cond) {
            token[..token.len() - cond.len()].to_string()
        } else {
            token.to_string()
        }
    };
    match full.split_once('.') {
        Some((head, tail)) => {
            let head = strip(head);
            if tail == "w" || tail == "n" {
                head
            } else {
                format!("{head}.{tail}")
            }
        }
        None => strip(&full),
    }
}

impl Default for ExarmoArm32Decoder {
    fn default() -> Self {
        Self::new()
    }
}

fn build(
    instruction: &Instruction,
    address: u64,
    size: i32,
    bytes: &[u8],
    raw_word: Option<u32>,
    thumb: bool,
) -> DecodedInstruction {
    let at = instruction.at(address);
    let text = at.to_string();
    let operand_text = match text.find(|c: char| c.is_whitespace()) {
        Some(split) => text[split..].trim_start().to_string(),
        None => String::new(),
    };
    let condition = operands::condition_of(instruction);
    let mnemonic = mnemonic_text(&text, instruction, condition);
    let branch_target = at.branch().target;
    let operands = operands::map_operands(instruction, address);
    // Exarmo's pseudocode metadata: exact NZCV effects, UNPREDICTABLE flag and
    // the exact encoding variant, so the lifter does not have to guess flag
    // effects from the mnemonic text.
    let flag_effect = instruction.flags();
    let mut decoded = DecodedInstruction::create(
        address,
        size,
        mnemonic,
        Some(operands),
        None,
        condition,
        branch_target,
        raw_word,
        0,
        Some(operand_text),
    )
    .with_flag_effect(
        flag_effect.writes.0,
        flag_effect.reads.0,
        flag_effect.float_compare,
    )
    .with_unpredictable(instruction.unpredictable())
    .with_encoding(instruction.encoding().name())
    .with_thumb(thumb);
    decoded.bytes = smallvec::SmallVec::from_slice(bytes);
    decoded
}

impl IInstructionDecoder for ExarmoArm32Decoder {
    fn decode(
        &self,
        code: &[u8],
        start_address: u64,
        max_instructions: i32,
    ) -> InstructionDecodeResult {
        assert!(
            max_instructions >= 0,
            "maxInstructions must be non-negative"
        );
        if code.is_empty() {
            return InstructionDecodeResult::empty();
        }
        let limit = if max_instructions == 0 {
            usize::MAX
        } else {
            usize::try_from(max_instructions).expect("maxInstructions overflow")
        };
        let (instructions, diagnostics) = self.decode_one(code, start_address, limit);
        InstructionDecodeResult::new(instructions, diagnostics)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_t32_from_odd_entry() {
        let decoder = ExarmoArm32Decoder::new();
        // push {r4, lr}; movs r0, #1; pop {r4, pc}
        let code = [0x10, 0xb5, 0x01, 0x20, 0x10, 0xbd];
        let result = decoder.decode(&code, 0x1001, 0);
        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        assert_eq!(result.instructions.len(), 3);
        assert_eq!(result.instructions[0].address, 0x1000);
        assert_eq!(result.instructions[0].mnemonic, "push");
        assert_eq!(result.instructions[1].mnemonic, "movs");
        assert_eq!(result.instructions[2].mnemonic, "pop");
        assert_eq!(result.instructions[2].address, 0x1004);
    }

    #[test]
    fn decodes_a32_from_even_entry() {
        let decoder = ExarmoArm32Decoder::new();
        // push {r4, lr}; bx lr
        let code = [0x10, 0x40, 0x2d, 0xe9, 0x1e, 0xff, 0x2f, 0xe1];
        let result = decoder.decode(&code, 0x1000, 0);
        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        assert_eq!(result.instructions.len(), 2);
        assert_eq!(result.instructions[0].mnemonic, "push");
        assert_eq!(result.instructions[1].mnemonic, "bx");
    }

    #[test]
    fn conditional_instruction_carries_condition() {
        let decoder = ExarmoArm32Decoder::thumb();
        // ite eq; moveq r0, #1; movne r0, #0
        let code = [0x0c, 0xbf, 0x01, 0x20, 0x00, 0x20];
        let result = decoder.decode(&code, 0x2000, 0);
        assert_eq!(result.instructions.len(), 3);
        assert_eq!(result.instructions[0].mnemonic, "it");
        assert_eq!(result.instructions[1].mnemonic, "mov");
        assert_eq!(
            result.instructions[1].condition,
            crate::disasm::instruction_model::ConditionCode::Eq
        );
        assert_eq!(
            result.instructions[2].condition,
            crate::disasm::instruction_model::ConditionCode::Ne
        );
    }

    #[test]
    fn direct_call_carries_branch_target() {
        let decoder = ExarmoArm32Decoder::thumb();
        // bl #0 at 0x2000 -> 0x2004 + 0 = 0x2004
        let code = [0x00, 0xf0, 0x00, 0xf8];
        let result = decoder.decode(&code, 0x2000, 0);
        assert_eq!(result.instructions.len(), 1);
        assert_eq!(result.instructions[0].mnemonic, "bl");
        assert_eq!(result.instructions[0].branch_target, Some(0x2004));
    }
}

