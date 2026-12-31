//! Port of `Khymics.Decompiler/Disassembly/Arm64InstructionClassifier.cs`.

use super::instruction_model::{DecodedInstruction, OperandKind};

/// `enum Arm64FlowInstructionKind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Arm64FlowInstructionKind {
    Normal,
    Conditional,
    DirectBranch,
    IndirectBranch,
    DirectCall,
    IndirectCall,
    Return,
}

pub(crate) struct Arm64InstructionClassifier;

impl Arm64InstructionClassifier {
    pub fn classify(instruction: &DecodedInstruction) -> Arm64FlowInstructionKind {
        let mnemonic = instruction.normalized_mnemonic();
        if matches!(mnemonic.as_str(), "cbz" | "cbnz" | "tbz" | "tbnz")
            || mnemonic.starts_with("b.")
            || mnemonic.starts_with("bc.")
        {
            return Arm64FlowInstructionKind::Conditional;
        }

        match mnemonic.as_str() {
            "b" => Arm64FlowInstructionKind::DirectBranch,
            "br" | "braa" | "brab" | "braaz" | "brabz" => Arm64FlowInstructionKind::IndirectBranch,
            "bl" => Arm64FlowInstructionKind::DirectCall,
            "blr" | "blraa" | "blrab" | "blraaz" | "blrabz" => {
                Arm64FlowInstructionKind::IndirectCall
            }
            "ret" | "retaa" | "retab" => Arm64FlowInstructionKind::Return,
            _ => Arm64FlowInstructionKind::Normal,
        }
    }

    pub fn get_target(instruction: &DecodedInstruction) -> Option<u64> {
        if let Some(target) = instruction.branch_target {
            return Some(target);
        }

        let immediate = instruction
            .operands
            .iter()
            .rev()
            .find(|operand| operand.kind == OperandKind::Immediate)
            .and_then(|operand| operand.immediate);
        immediate.map(|value| value as u64)
    }
}
