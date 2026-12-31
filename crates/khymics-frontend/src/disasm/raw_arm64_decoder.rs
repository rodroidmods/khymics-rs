//! Port of `Khymics.Decompiler/Disassembly/RawArm64Decoder.cs`.

use super::instruction_model::{
    ConditionCode, DecodedInstruction, DecoderDiagnostic, DecoderDiagnosticSeverity,
    IInstructionDecoder, InstructionDecodeResult, Operand, Register, RegisterClass,
};

/// `enum RawControlFlow` — result of [`RawArm64Decoder::classify_control_flow`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RawControlFlow {
    None,
    Return,
    IndirectBranch,
    IndirectCall,
    Call,
    Branch,
    ConditionalBranch,
}

/// `RawArm64Decoder`.
pub struct RawArm64Decoder;

impl RawArm64Decoder {
    pub fn new() -> Self {
        Self
    }

    pub fn decode_word(word: u32, address: u64) -> DecodedInstruction {
        let bytes = word.to_le_bytes().to_vec();

        if word == 0xD503201F {
            return create(word, bytes, address, "nop", None);
        }

        if (word & 0xFC000000) == 0x14000000 || (word & 0xFC000000) == 0x94000000 {
            let is_call = (word & 0x80000000) != 0;
            let target = add_signed(
                address,
                sign_extend(u64::from((word & 0x03FF_FFFF) << 2), 28),
            );
            return create_branch(
                word,
                bytes,
                address,
                if is_call { "bl" } else { "b" },
                target,
                ConditionCode::None,
                None,
            );
        }

        if (word & 0xFF000000) == 0x54000000 {
            let target = add_signed(
                address,
                sign_extend(u64::from(((word >> 5) & 0x7FFFF) << 2), 21),
            );
            let condition = condition_from_bits((word & 0xF) as i32);
            let prefix = if (word & 0x10) != 0 { "bc" } else { "b" };
            let mnemonic = format!("{}.{}", prefix, condition.as_str());
            return create_branch(word, bytes, address, mnemonic, target, condition, None);
        }

        if (word & 0x7E000000) == 0x34000000 {
            let non_zero = (word & 0x01000000) != 0;
            let width = if (word & 0x80000000) != 0 { 64 } else { 32 };
            let register = general_register((word & 0x1F) as i32, width);
            let target = add_signed(
                address,
                sign_extend(u64::from(((word >> 5) & 0x7FFFF) << 2), 21),
            );
            return create_branch(
                word,
                bytes,
                address,
                if non_zero { "cbnz" } else { "cbz" },
                target,
                ConditionCode::None,
                Some(vec![Operand::register_value(register)]),
            );
        }

        if (word & 0x7E000000) == 0x36000000 {
            let non_zero = (word & 0x01000000) != 0;
            let bit = (((word >> 19) & 0x1F) | ((word >> 26) & 0x20)) as i32;
            let register = general_register((word & 0x1F) as i32, if bit >= 32 { 64 } else { 32 });
            let target = add_signed(
                address,
                sign_extend(u64::from(((word >> 5) & 0x3FFF) << 2), 16),
            );
            return create_branch(
                word,
                bytes,
                address,
                if non_zero { "tbnz" } else { "tbz" },
                target,
                ConditionCode::None,
                Some(vec![
                    Operand::register_value(register),
                    Operand::immediate_value(i64::from(bit), None),
                ]),
            );
        }

        const REGISTER_BRANCH_MASK: u32 = 0xFFFFFC1F;
        let register_number = ((word >> 5) & 0x1F) as i32;
        if (word & REGISTER_BRANCH_MASK) == 0xD65F0000 {
            return create(
                word,
                bytes,
                address,
                "ret",
                Some(vec![Operand::register_value(general_register(
                    register_number,
                    64,
                ))]),
            );
        }

        // ARMv8.3 PAC authenticated returns: retaa (0xD65F0BFF), retab (0xD65F0FFF)
        if word == 0xD65F0BFF || word == 0xD65F0FFF {
            return create(
                word,
                bytes,
                address,
                if word == 0xD65F0BFF { "retaa" } else { "retab" },
                Some(vec![]),
            );
        }

        if (word & REGISTER_BRANCH_MASK) == 0xD61F0000 {
            return create(
                word,
                bytes,
                address,
                "br",
                Some(vec![Operand::register_value(general_register(
                    register_number,
                    64,
                ))]),
            );
        }

        // ARMv8.3 PAC authenticated indirect branches: braaz/brabz/braa/brab
        if matches!(word & 0xFFFFFC1F, 0xD61F081F | 0xD61F0C1F)
            || matches!(word & 0xFFFFFC00, 0xD71F0800 | 0xD71F0C00)
        {
            let has_modifier = (word & 0x01000000) != 0;
            let pac_mnemonic = if !has_modifier {
                if (word & 0x400) == 0 {
                    "braaz"
                } else {
                    "brabz"
                }
            } else if (word & 0x400) == 0 {
                "braa"
            } else {
                "brab"
            };
            let pac_operands = if has_modifier {
                vec![
                    Operand::register_value(general_register(register_number, 64)),
                    Operand::register_value(modifier_register((word & 0x1F) as i32)),
                ]
            } else {
                vec![Operand::register_value(general_register(
                    register_number,
                    64,
                ))]
            };
            return create(word, bytes, address, pac_mnemonic, Some(pac_operands));
        }

        if (word & REGISTER_BRANCH_MASK) == 0xD63F0000 {
            return create(
                word,
                bytes,
                address,
                "blr",
                Some(vec![Operand::register_value(general_register(
                    register_number,
                    64,
                ))]),
            );
        }

        // ARMv8.3 PAC authenticated indirect calls: blraaz/blrabz/blraa/blrab
        if matches!(word & 0xFFFFFC1F, 0xD63F081F | 0xD63F0C1F)
            || matches!(word & 0xFFFFFC00, 0xD73F0800 | 0xD73F0C00)
        {
            let has_modifier = (word & 0x01000000) != 0;
            let pac_mnemonic = if !has_modifier {
                if (word & 0x400) == 0 {
                    "blraaz"
                } else {
                    "blrabz"
                }
            } else if (word & 0x400) == 0 {
                "blraa"
            } else {
                "blrab"
            };
            let pac_operands = if has_modifier {
                vec![
                    Operand::register_value(general_register(register_number, 64)),
                    Operand::register_value(modifier_register((word & 0x1F) as i32)),
                ]
            } else {
                vec![Operand::register_value(general_register(
                    register_number,
                    64,
                ))]
            };
            return create(word, bytes, address, pac_mnemonic, Some(pac_operands));
        }

        // Trap instructions: brk #imm16 (0xD4200000) / udf #imm16 (0x00000000..0x0000FFFF)
        if (word & 0xFFE0001F) == 0xD4200000 {
            return create(
                word,
                bytes,
                address,
                "brk",
                Some(vec![Operand::immediate_value(
                    i64::from((word >> 5) & 0xFFFF),
                    None,
                )]),
            );
        }

        if (word & 0xFFFF0000) == 0x00000000 && word != 0 {
            return create(
                word,
                bytes,
                address,
                "udf",
                Some(vec![Operand::immediate_value(
                    i64::from(word & 0xFFFF),
                    None,
                )]),
            );
        }

        create(
            word,
            bytes,
            address,
            ".word",
            Some(vec![Operand::immediate_value(
                word as i64,
                Some(format!("0x{word:08X}")),
            )]),
        )
    }

    /// `ClassifyControlFlow` — control-flow class only, no `DecodedInstruction`.
    pub(crate) fn classify_control_flow(word: u32, address: u64) -> (RawControlFlow, u64) {
        let mut target = 0u64;
        if (word & 0xFC000000) == 0x14000000 || (word & 0xFC000000) == 0x94000000 {
            target = add_signed(
                address,
                sign_extend(u64::from((word & 0x03FF_FFFF) << 2), 28),
            );
            return (
                if (word & 0x80000000) != 0 {
                    RawControlFlow::Call
                } else {
                    RawControlFlow::Branch
                },
                target,
            );
        }

        if (word & 0xFF000000) == 0x54000000 || (word & 0x7E000000) == 0x34000000 {
            target = add_signed(
                address,
                sign_extend(u64::from(((word >> 5) & 0x7FFFF) << 2), 21),
            );
            return (RawControlFlow::ConditionalBranch, target);
        }

        if (word & 0x7E000000) == 0x36000000 {
            target = add_signed(
                address,
                sign_extend(u64::from(((word >> 5) & 0x3FFF) << 2), 16),
            );
            return (RawControlFlow::ConditionalBranch, target);
        }

        if word == 0xD65F0BFF || word == 0xD65F0FFF {
            return (RawControlFlow::Return, target);
        }

        if matches!(word & 0xFFFFFC1F, 0xD61F081F | 0xD61F0C1F)
            || matches!(word & 0xFFFFFC00, 0xD71F0800 | 0xD71F0C00)
        {
            return (RawControlFlow::IndirectBranch, target);
        }

        if matches!(word & 0xFFFFFC1F, 0xD63F081F | 0xD63F0C1F)
            || matches!(word & 0xFFFFFC00, 0xD73F0800 | 0xD73F0C00)
        {
            return (RawControlFlow::IndirectCall, target);
        }

        let flow = match word & 0xFFFFFC1F {
            0xD65F0000 => RawControlFlow::Return,
            0xD61F0000 => RawControlFlow::IndirectBranch,
            0xD63F0000 => RawControlFlow::IndirectCall,
            _ => RawControlFlow::None,
        };
        (flow, target)
    }
}

impl Default for RawArm64Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl IInstructionDecoder for RawArm64Decoder {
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

        let mut instructions: Vec<DecodedInstruction> = Vec::new();
        let mut diagnostics: Vec<DecoderDiagnostic> = Vec::new();
        let word_count = code.len() / 4;
        let decode_count = if max_instructions == 0 {
            word_count
        } else {
            word_count.min(max_instructions as usize)
        };

        for index in 0..decode_count {
            let offset = index * 4;
            let word = u32::from_le_bytes([
                code[offset],
                code[offset + 1],
                code[offset + 2],
                code[offset + 3],
            ]);
            let address = start_address
                .checked_add(offset as u64)
                .expect("address overflow");
            let instruction = RawArm64Decoder::decode_word(word, address);
            if instruction.mnemonic == ".word" {
                diagnostics.push(
                    DecoderDiagnostic::new(
                        "ARM64RAW001",
                        DecoderDiagnosticSeverity::Warning,
                        format!("无法识别 ARM64 指令字 0x{word:08X}，已保留为 .word。"),
                    )
                    .with_address(address),
                );
            }
            instructions.push(instruction);
        }

        if decode_count == word_count && code.len() % 4 != 0 {
            let remainder = code.len() % 4;
            diagnostics.push(
                DecoderDiagnostic::new(
                    "ARM64RAW002",
                    DecoderDiagnosticSeverity::Warning,
                    format!("末尾 {remainder} 字节不足一条 ARM64 指令。"),
                )
                .with_address(
                    start_address
                        .checked_add((word_count * 4) as u64)
                        .expect("address overflow"),
                ),
            );
        }

        InstructionDecodeResult::new(instructions, diagnostics)
    }
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn create_branch(
    word: u32,
    bytes: Vec<u8>,
    address: u64,
    mnemonic: impl Into<String>,
    target: u64,
    condition: ConditionCode,
    operands: Option<Vec<Operand>>,
) -> DecodedInstruction {
    let mut all_operands = operands.unwrap_or_default();
    all_operands.push(Operand::immediate_value(
        target as i64,
        Some(format!("0x{target:X}")),
    ));
    DecodedInstruction::create(
        address,
        4,
        mnemonic,
        Some(all_operands),
        Some(bytes),
        condition,
        Some(target),
        Some(word),
        0,
        None,
    )
}

fn create(
    word: u32,
    bytes: Vec<u8>,
    address: u64,
    mnemonic: impl Into<String>,
    operands: Option<Vec<Operand>>,
) -> DecodedInstruction {
    DecodedInstruction::create(
        address,
        4,
        mnemonic,
        operands,
        Some(bytes),
        ConditionCode::None,
        None,
        Some(word),
        0,
        None,
    )
}

fn modifier_register(index: i32) -> Register {
    if index == 31 {
        Register::full("sp", 64, RegisterClass::StackPointer, 31, None, 0, 0)
    } else {
        general_register(index, 64)
    }
}

fn general_register(index: i32, width: i32) -> Register {
    if index == 31 {
        return Register::full(
            if width == 64 { "xzr" } else { "wzr" },
            width,
            RegisterClass::Zero,
            index,
            None,
            0,
            0,
        );
    }
    Register::full(
        format!("{}{}", if width == 64 { "x" } else { "w" }, index),
        width,
        RegisterClass::GeneralPurpose,
        index,
        None,
        0,
        0,
    )
}

fn add_signed(address: u64, offset: i64) -> u64 {
    address.wrapping_add(offset as u64)
}

fn sign_extend(value: u64, bits: i32) -> i64 {
    ((value << (64 - bits)) as i64) >> (64 - bits)
}

fn condition_from_bits(bits: i32) -> ConditionCode {
    match bits {
        0 => ConditionCode::Eq,
        1 => ConditionCode::Ne,
        2 => ConditionCode::Cs,
        3 => ConditionCode::Cc,
        4 => ConditionCode::Mi,
        5 => ConditionCode::Pl,
        6 => ConditionCode::Vs,
        7 => ConditionCode::Vc,
        8 => ConditionCode::Hi,
        9 => ConditionCode::Ls,
        10 => ConditionCode::Ge,
        11 => ConditionCode::Lt,
        12 => ConditionCode::Gt,
        13 => ConditionCode::Le,
        14 => ConditionCode::Al,
        15 => ConditionCode::Nv,
        _ => ConditionCode::None,
    }
}
