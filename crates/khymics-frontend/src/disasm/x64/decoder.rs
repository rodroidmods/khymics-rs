//! `X64InstructionDecoder`: decodes x86-64 code with `iced-x86` into the
//! shared `DecodedInstruction` model.
//!
//! Mirrors `Khymics.Decompiler/Disassembly/X64/X64InstructionDecoder.cs`:
//! 15-byte instruction length limit, legacy/REX/VEX prefixes, full ModR/M +
//! SIB + RIP-relative addressing, operand text, and the `.byte` / `X64DEC001`
//! degradation for undecodable bytes.

use iced_x86::{
    ConditionCode as IcedConditionCode, Decoder, DecoderOptions, FlowControl, Instruction, OpKind,
    Register as IcedRegister,
};

use indexmap::IndexMap;
use khymics_core::ir::OperandShiftKind;

use super::super::instruction_model::{
    ConditionCode, DecodedInstruction, DecoderDiagnostic, DecoderDiagnosticSeverity,
    IInstructionDecoder, InstructionDecodeResult, MemoryOperand, Operand,
};
use super::register_model::from_iced;

const DECODED_INSTRUCTION_ID: u32 = 0x583634;

pub struct X64InstructionDecoder {
    bitness: u32,
}

impl X64InstructionDecoder {
    pub fn new() -> Self {
        Self { bitness: 64 }
    }

    pub fn bitness(bitness: u32) -> Self {
        Self { bitness }
    }
}

impl Default for X64InstructionDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl IInstructionDecoder for X64InstructionDecoder {
    fn decode(
        &self,
        code: &[u8],
        start_address: u64,
        max_instructions: i32,
    ) -> InstructionDecodeResult {
        if code.is_empty() {
            return InstructionDecodeResult::empty();
        }

        let limit = if max_instructions <= 0 {
            usize::MAX
        } else {
            max_instructions as usize
        };
        let mut decoder = Decoder::with_ip(self.bitness, code, start_address, DecoderOptions::NONE);
        let mut instruction = Instruction::default();
        let mut instructions = Vec::new();
        let mut diagnostics = Vec::new();

        while decoder.can_decode() && instructions.len() < limit {
            let position_before = decoder.position();
            decoder.decode_out(&mut instruction);
            let address = instruction.ip();
            let size = instruction.len();

            if instruction.is_invalid() || size == 0 {
                if position_before >= code.len() {
                    break;
                }
                let raw_byte = code[position_before];
                let byte_address = start_address.wrapping_add(position_before as u64);
                diagnostics.push(
                    DecoderDiagnostic::new(
                        "X64DEC001",
                        DecoderDiagnosticSeverity::Warning,
                        format!(
                            "无法解码 0x{byte_address:X} 处的 x64 指令（首字节 0x{raw_byte:02X}），按 .byte 跳过。"
                        ),
                    )
                    .with_address(byte_address),
                );
                let text = format!("0x{raw_byte:02x}");
                let operand = Operand::immediate_value(raw_byte as i64, Some(text.clone()));
                let mut decoded = DecodedInstruction::create(
                    byte_address,
                    1,
                    ".byte",
                    Some(vec![operand]),
                    Some(vec![raw_byte]),
                    ConditionCode::None,
                    None,
                    None,
                    DECODED_INSTRUCTION_ID,
                    Some(text),
                );
                decoded.encoding = Some("x64");
                instructions.push(decoded);
                let _ = decoder.set_position(position_before + 1);
                decoder.set_ip(byte_address.wrapping_add(1));
                continue;
            }

            let offset = address.wrapping_sub(start_address) as usize;
            let bytes = if offset < code.len() {
                let end = usize::min(offset + size, code.len());
                Some(code[offset..end].to_vec())
            } else {
                None
            };
            let raw_word = bytes.as_ref().and_then(|bytes| {
                if bytes.len() >= 4 {
                    Some(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
                } else {
                    None
                }
            });

            let raw_mnemonic = format!("{:?}", instruction.mnemonic()).to_ascii_lowercase();
            let base_mnemonic = if raw_mnemonic == "sal" {
                "shl".to_string()
            } else {
                raw_mnemonic
            };
            let mnemonic = if instruction.has_lock_prefix() && !base_mnemonic.starts_with("lock ") {
                format!("lock {base_mnemonic}")
            } else {
                base_mnemonic.clone()
            };

            let condition_code = instruction.condition_code();
            let condition = convert_condition(condition_code);
            let condition_attr = condition_attribute(condition_code);
            let first_op_kind = if instruction.op_count() > 0 {
                instruction.op_kind(0)
            } else {
                OpKind::Register
            };
            let branch_target = match instruction.flow_control() {
                FlowControl::UnconditionalBranch
                | FlowControl::ConditionalBranch
                | FlowControl::Call
                    if matches!(
                        first_op_kind,
                        OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64
                    ) =>
                {
                    Some(instruction.near_branch_target())
                }
                _ => None,
            };

            let mut facts: IndexMap<String, String> = IndexMap::new();
            let operands = convert_operands(&instruction, &mut facts);

            let has_memory = (0..instruction.op_count())
                .any(|index| instruction.op_kind(index) == OpKind::Memory);
            let mem_size = instruction.memory_size().size();
            if has_memory && base_mnemonic != "lea" && mem_size > 0 {
                facts.insert("mem-size".to_string(), mem_size.to_string());
            } else if base_mnemonic == "push" || base_mnemonic == "pop" {
                let increment = instruction.stack_pointer_increment();
                if increment != 0 {
                    facts.insert(
                        "mem-size".to_string(),
                        increment.unsigned_abs().to_string(),
                    );
                }
            }

            let segment = instruction.segment_prefix();
            if segment != IcedRegister::None {
                facts.insert(
                    "segment".to_string(),
                    format!("{segment:?}").to_ascii_lowercase(),
                );
            }

            if let Some(attribute) = condition_attr {
                facts.insert("condition".to_string(), attribute.to_string());
            }

            let operand_text = operands
                .iter()
                .filter_map(|operand| operand.text.as_deref())
                .filter(|text| !text.is_empty())
                .collect::<smallvec::SmallVec<[&str; 8]>>()
                .join(", ");

            let mut decoded = DecodedInstruction::create(
                address,
                size as i32,
                mnemonic,
                Some(operands),
                bytes,
                condition,
                branch_target,
                raw_word,
                DECODED_INSTRUCTION_ID,
                Some(operand_text),
            );
            decoded.facts = if facts.is_empty() { None } else { Some(facts) };
            decoded.encoding = Some("x64");
            instructions.push(decoded);
        }

        InstructionDecodeResult::new(instructions, diagnostics)
    }
}

fn convert_operands(
    instruction: &Instruction,
    facts: &mut IndexMap<String, String>,
) -> Vec<Operand> {
    let mut operands = Vec::new();
    for index in 0..instruction.op_count() {
        let kind = instruction.op_kind(index);
        match kind {
            OpKind::Register => {
                let register = instruction.op_register(index);
                if let Some(register) = from_iced(register) {
                    operands.push(Operand::register_value(register));
                } else {
                    operands.push(Operand::other(format!("{register:?}")));
                }
            }
            OpKind::Memory => {
                let base = from_iced(instruction.memory_base());
                let index_reg = from_iced(instruction.memory_index());
                let next_ip = instruction.next_ip();
                let is_ip_rel = instruction.is_ip_rel_memory_operand();
                let raw_displacement = instruction.memory_displacement64();
                let displacement = if is_ip_rel {
                    let target = raw_displacement;
                    facts.insert("rip-target".to_string(), format!("0x{target:X}"));
                    (target as i64).wrapping_sub(next_ip as i64)
                } else {
                    let address_is_32 = base.as_ref().is_some_and(|register| register.width == 32)
                        || index_reg
                            .as_ref()
                            .is_some_and(|register| register.width == 32);
                    if address_is_32 {
                        (raw_displacement as u32 as i32) as i64
                    } else {
                        raw_displacement as i64
                    }
                };
                let mut memory = MemoryOperand::new(base);
                memory.index = index_reg;
                memory.displacement = displacement;
                memory.shift = match instruction.memory_index_scale() {
                    2 => 1,
                    4 => 2,
                    8 => 3,
                    _ => 0,
                };
                memory.extend_kind = OperandShiftKind::None;
                let text = format_memory_operand(instruction, &memory);
                operands.push(Operand::memory_value(memory, Some(text)));
            }
            OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64 => {
                let target = instruction.near_branch_target();
                operands.push(Operand::immediate_value(
                    target as i64,
                    Some(format!("0x{target:x}")),
                ));
            }
            OpKind::Immediate8
            | OpKind::Immediate8_2nd
            | OpKind::Immediate16
            | OpKind::Immediate32
            | OpKind::Immediate64
            | OpKind::Immediate8to16
            | OpKind::Immediate8to32
            | OpKind::Immediate8to64
            | OpKind::Immediate32to64 => {
                let value = if kind == OpKind::Immediate8_2nd {
                    instruction.immediate8_2nd() as i64
                } else {
                    instruction.immediate(index) as i64
                };
                operands.push(Operand::immediate_value(value, Some(format_imm(value))));
            }
            _ => operands.push(Operand::other(format!("{kind:?}"))),
        }
    }
    operands
}

fn format_imm(value: i64) -> String {
    if (-9..=9).contains(&value) {
        value.to_string()
    } else {
        format!("0x{:x}", value as u64)
    }
}

fn format_memory_operand(instruction: &Instruction, memory: &MemoryOperand) -> String {
    let size = instruction.memory_size().size();
    let ptr_prefix = match size {
        1 => "byte ptr",
        2 => "word ptr",
        4 => "dword ptr",
        8 => "qword ptr",
        16 => "xmmword ptr",
        32 => "ymmword ptr",
        64 => "zmmword ptr",
        _ => "qword ptr",
    };

    let mut text = String::from(ptr_prefix);
    text.push(' ');

    let segment = instruction.segment_prefix();
    if segment != IcedRegister::None {
        text.push_str(&format!("{segment:?}").to_ascii_lowercase());
        text.push(':');
    }

    text.push('[');
    let mut has_term = false;
    if let Some(base) = &memory.base {
        text.push_str(&base.name);
        has_term = true;
    }
    if let Some(index) = &memory.index {
        if has_term {
            text.push('+');
        }
        text.push_str(&index.name);
        if memory.shift > 0 {
            text.push('*');
            text.push_str(&(1 << memory.shift).to_string());
        }
        has_term = true;
    }
    if memory.displacement != 0 || !has_term {
        if has_term {
            text.push(if memory.displacement >= 0 { '+' } else { '-' });
            let abs = if memory.displacement >= 0 {
                memory.displacement as u64
            } else {
                memory.displacement.unsigned_abs()
            };
            if abs <= 9 {
                text.push_str(&abs.to_string());
            } else {
                text.push_str(&format!("0x{abs:x}"));
            }
        } else {
            text.push_str(&format!("0x{:x}", memory.displacement as u64));
        }
    }
    text.push(']');
    if instruction.is_ip_rel_memory_operand() {
        text.push_str(&format!(" /* 0x{:x} */", instruction.ip_rel_memory_address()));
    }
    text
}

fn convert_condition(condition: IcedConditionCode) -> ConditionCode {
    match condition {
        IcedConditionCode::None => ConditionCode::None,
        IcedConditionCode::o => ConditionCode::Vs,
        IcedConditionCode::no => ConditionCode::Vc,
        IcedConditionCode::b => ConditionCode::Cc,
        IcedConditionCode::ae => ConditionCode::Cs,
        IcedConditionCode::e => ConditionCode::Eq,
        IcedConditionCode::ne => ConditionCode::Ne,
        IcedConditionCode::be => ConditionCode::Ls,
        IcedConditionCode::a => ConditionCode::Hi,
        IcedConditionCode::s => ConditionCode::Mi,
        IcedConditionCode::ns => ConditionCode::Pl,
        IcedConditionCode::p | IcedConditionCode::np => ConditionCode::None,
        IcedConditionCode::l => ConditionCode::Lt,
        IcedConditionCode::ge => ConditionCode::Ge,
        IcedConditionCode::le => ConditionCode::Le,
        IcedConditionCode::g => ConditionCode::Gt,
    }
}

fn condition_attribute(condition: IcedConditionCode) -> Option<&'static str> {
    match condition {
        IcedConditionCode::None => None,
        IcedConditionCode::o => Some("vs"),
        IcedConditionCode::no => Some("vc"),
        IcedConditionCode::b => Some("b"),
        IcedConditionCode::ae => Some("ae"),
        IcedConditionCode::e => Some("eq"),
        IcedConditionCode::ne => Some("ne"),
        IcedConditionCode::be => Some("be"),
        IcedConditionCode::a => Some("a"),
        IcedConditionCode::s => Some("mi"),
        IcedConditionCode::ns => Some("pl"),
        IcedConditionCode::p => Some("p"),
        IcedConditionCode::np => Some("np"),
        IcedConditionCode::l => Some("l"),
        IcedConditionCode::ge => Some("ge"),
        IcedConditionCode::le => Some("le"),
        IcedConditionCode::g => Some("gt"),
    }
}
