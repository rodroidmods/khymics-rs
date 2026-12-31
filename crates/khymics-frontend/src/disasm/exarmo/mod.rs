//! Port of `Khymics.Decompiler/Disassembly/ExarmoArm64Decoder.cs`.
//!
//! NOTE(port): the C# decoder dynamically loads libcapstone and binds its C
//! API (with `CS_OPT_SKIPDATA` on and `cs_insn`-layout switching). The Rust
//! port instead uses the `exarmo-aarch64` crate (pure-Rust AArch64
//! disassembler generated from Arm's machine-readable ISA specification;
//! user ruling 2026-12-14) — no system library, no FFI, no C build. The
//! public surface (`ExarmoArm64Decoder`, `IInstructionDecoder::decode`,
//! CAPSTONE002/004/005/006 diagnostics) is preserved; differences:
//! - no skipdata mode: decoding stops at the first undecodable word
//!   (CAPSTONE004 if nothing decoded, CAPSTONE005 if a prefix decoded);
//! - instruction `id` is 0 (the `RawArm64Decoder` precedent — nothing
//!   downstream reads decoder ids; `instruction_substitution` only copies
//!   the field through);
//! - mnemonic/operand text comes from exarmo's formatter, whose alias and
//!   formatting choices may differ from libcapstone's in edge cases.

use std::sync::Mutex;

use super::arm64_operand_parser::Arm64OperandParser;
use super::instruction_model::{
    DecodedInstruction, DecoderDiagnostic, DecoderDiagnosticSeverity, IInstructionDecoder,
    InstructionDecodeResult,
};

struct ExarmoState {
    ready: bool,
    disposed: bool,
}

/// `ExarmoArm64Decoder` (backed by `exarmo-aarch64`; see module NOTE).
pub struct ExarmoArm64Decoder {
    state: Mutex<ExarmoState>,
}

impl ExarmoArm64Decoder {
    pub fn new() -> Self {
        Self {
            state: Mutex::new(ExarmoState {
                ready: false,
                disposed: false,
            }),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, ExarmoState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn try_ensure_handle(
        &self,
        state: &mut ExarmoState,
        diagnostics: &mut Vec<DecoderDiagnostic>,
    ) -> bool {
        if state.disposed {
            diagnostics.push(DecoderDiagnostic::new(
                "CAPSTONE006",
                DecoderDiagnosticSeverity::Error,
                "ExarmoArm64Decoder 已释放，不能继续解码。",
            ));
            return false;
        }
        // exarmo needs no open step; the ready flag keeps the C# lifecycle
        // shape (CAPSTONE002 reserved for handle-acquisition failure, which
        // cannot occur with the in-process decoder).
        state.ready = true;
        true
    }
}

impl Default for ExarmoArm64Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for ExarmoArm64Decoder {
    fn drop(&mut self) {
        let mut state = self.lock();
        state.ready = false;
        state.disposed = true;
    }
}

impl IInstructionDecoder for ExarmoArm64Decoder {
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

        let mut state = self.lock();
        let mut diagnostics: Vec<DecoderDiagnostic> = Vec::new();
        if !self.try_ensure_handle(&mut state, &mut diagnostics) {
            return InstructionDecodeResult::new(Vec::new(), diagnostics);
        }

        let limit = if max_instructions == 0 {
            usize::MAX
        } else {
            usize::try_from(max_instructions).expect("maxInstructions overflow")
        };

        let mut result: Vec<DecodedInstruction> = Vec::new();
        let mut decode_error: Option<String> = None;
        for (address, decoded) in exarmo_aarch64::disassemble(code, start_address) {
            if result.len() >= limit {
                break;
            }
            let insn = match decoded {
                Ok(insn) => insn,
                Err(error) => {
                    decode_error = Some(format!("{error:?}"));
                    break;
                }
            };
            let text = insn.at(address).to_string();
            let (mnemonic_raw, operand_text) = match text.find(|c: char| c.is_whitespace()) {
                Some(split) => (&text[..split], text[split..].trim_start().to_string()),
                None => (text.as_str(), String::new()),
            };
            let operand_text = normalize_shift_amounts(&operand_text);
            let mnemonic = mnemonic_raw.trim().to_lowercase();
            let operands = Arm64OperandParser::parse(&operand_text);
            let condition = Arm64OperandParser::parse_condition(&mnemonic);
            let branch_target = Arm64OperandParser::find_branch_target(&mnemonic, &operands);
            let offset = (address - start_address) as usize;
            let bytes: Vec<u8> = code
                .get(offset..offset + 4)
                .map(<[u8]>::to_vec)
                .unwrap_or_default();
            let raw_word = if bytes.len() == 4 {
                Some(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
            } else {
                None
            };
            // Exarmo's pseudocode metadata: exact NZCV effects, UNPREDICTABLE
            // flag and the exact encoding variant.
            let flag_effect = insn.flags();
            result.push(
                DecodedInstruction::create(
                    address,
                    bytes.len() as i32,
                    mnemonic,
                    Some(operands),
                    Some(bytes),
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
                .with_unpredictable(insn.unpredictable())
                .with_encoding(insn.encoding().name()),
            );
        }

        if result.is_empty() {
            diagnostics.push(DecoderDiagnostic::new(
                "CAPSTONE004",
                DecoderDiagnosticSeverity::Error,
                format!(
                    "libcapstone 未解码任何指令：{}。",
                    decode_error.as_deref().unwrap_or("OK")
                ),
            ));
            return InstructionDecodeResult::new(Vec::new(), diagnostics);
        }

        let consumed: i32 = result.iter().map(|item| item.size).sum();
        let stopped_before_limit =
            max_instructions == 0 || (result.len() as i32) < max_instructions;
        if stopped_before_limit && (consumed as usize) < code.len() {
            let consumed_u = u64::try_from(consumed).expect("consumed non-negative");
            diagnostics.push(
                DecoderDiagnostic::new(
                    "CAPSTONE005",
                    DecoderDiagnosticSeverity::Warning,
                    format!(
                        "libcapstone 在偏移 0x{consumed:X} 停止，剩余 {} 字节未解码。",
                        code.len() - consumed as usize
                    ),
                )
                .with_address(
                    start_address
                        .checked_add(consumed_u)
                        .expect("address overflow"),
                ),
            );
        }

        InstructionDecodeResult::new(result, diagnostics)
    }
}

/// exarmo 按十六进制渲染移位/扩展量（如 `lsl #0x3`、`sxtw #0x2`），而所有
/// operand-text 的消费者都是按 capstone 的十进制写法（`lsl #3`）解析的：
/// 在 `#` 后只取十进制数字会把 `#0x3` 读成 0，移位被静默丢掉（继承层级
/// 槽的 `depth << 3` 因此变成 `depth`，类检查折叠永远匹配不上）。
/// 这里在解码边界把移位/扩展量归一成十进制，恢复 capstone 文本口径。
fn normalize_shift_amounts(text: &str) -> String {
    const MARKERS: [&str; 10] = [
        "lsl #0x", "lsr #0x", "asr #0x", "ror #0x", "sxtw #0x", "uxtw #0x", "sxth #0x", "uxth #0x",
        "sxtb #0x", "uxtb #0x",
    ];
    let lower = text.to_ascii_lowercase();
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0usize;
    let bytes = lower.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let mut matched: Option<(&str, usize, usize)> = None;
        for marker in MARKERS {
            if lower[i..].starts_with(marker) {
                let digits_start = i + marker.len();
                let digits_end = lower[digits_start..]
                    .find(|c: char| !c.is_ascii_hexdigit())
                    .map(|end| digits_start + end)
                    .unwrap_or(lower.len());
                if digits_end > digits_start {
                    matched = Some((marker, digits_start, digits_end));
                }
                break;
            }
        }
        match matched {
            Some((_marker, digits_start, digits_end)) => {
                out.push_str(&text[cursor..i]);
                out.push_str(&text[i..digits_start - 2]);
                if let Ok(value) = u32::from_str_radix(&lower[digits_start..digits_end], 16) {
                    out.push_str(&value.to_string());
                } else {
                    out.push_str(&text[digits_start..digits_end]);
                }
                cursor = digits_end;
                i = digits_end;
            }
            None => {
                i += 1;
            }
        }
    }
    out.push_str(&text[cursor..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_ret_and_movz() {
        let decoder = ExarmoArm64Decoder::new();
        // `movz x0, #1` + `ret`
        let code = [0x20u8, 0x00, 0x80, 0xD2, 0xC0, 0x03, 0x5F, 0xD6];
        let result = decoder.decode(&code, 0x1000, 0);
        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        assert_eq!(result.instructions.len(), 2);
        assert!(
            result.instructions[0].mnemonic.starts_with("mov"),
            "{}",
            result.instructions[0].mnemonic
        );
        assert_eq!(result.instructions[0].size, 4);
        assert_eq!(result.instructions[0].address, 0x1000);
        assert_eq!(result.instructions[1].mnemonic, "ret");
        assert_eq!(result.instructions[1].address, 0x1004);
        assert_eq!(
            result.instructions[1].raw_word,
            Some(u32::from_le_bytes([0xC0, 0x03, 0x5F, 0xD6]))
        );
    }

    #[test]
    fn empty_code_decodes_empty() {
        let decoder = ExarmoArm64Decoder::new();
        let result = decoder.decode(&[], 0x1000, 0);
        assert!(result.instructions.is_empty());
        assert!(result.diagnostics.is_empty());
    }

    #[test]
    fn shifted_add_operand_text_uses_decimal_shift() {
        let decoder = ExarmoArm64Decoder::new();
        // `add x8, x8, x9, lsl #3`
        let code = [0x08u8, 0x0D, 0x09, 0x8B];
        let result = decoder.decode(&code, 0x1000, 0);
        assert_eq!(result.instructions.len(), 1, "{:?}", result.diagnostics);
        let text = result.instructions[0]
            .operand_text
            .as_deref()
            .expect("operand text present");
        assert!(text.contains("lsl #3"), "operand_text={text}");
        assert!(!text.contains("#0x"), "operand_text={text}");
    }

    #[test]
    fn undecodable_word_reports_capstone004() {
        let decoder = ExarmoArm64Decoder::new();
        // 0xD478DA60: no row of the exception generation class allocates this word.
        let code = u32::to_le_bytes(0xD478_DA60);
        let result = decoder.decode(&code, 0x1000, 0);
        assert!(result.instructions.is_empty());
        assert_eq!(result.diagnostics.len(), 1);
        assert_eq!(result.diagnostics[0].code, "CAPSTONE004");
    }
}
