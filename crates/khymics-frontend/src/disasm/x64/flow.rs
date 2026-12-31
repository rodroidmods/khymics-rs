//! Port of `Khymics.Decompiler/Disassembly/X64/X64InstructionFlowClassifier.cs`.

use super::super::instruction_model::{DecodedInstruction, OperandKind};
use super::register_model::canonical_name;

/// `enum MachineFlowKind` subset used by the x64 classifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X64FlowKind {
    Normal,
    Conditional,
    DirectBranch,
    IndirectBranch,
    DirectCall,
    IndirectCall,
    Return,
    Trap,
}

impl X64FlowKind {
    /// C# `MachineFlowKind.ToString()`.
    pub fn as_str(self) -> &'static str {
        match self {
            X64FlowKind::Normal => "Normal",
            X64FlowKind::Conditional => "Conditional",
            X64FlowKind::DirectBranch => "DirectBranch",
            X64FlowKind::IndirectBranch => "IndirectBranch",
            X64FlowKind::DirectCall => "DirectCall",
            X64FlowKind::IndirectCall => "IndirectCall",
            X64FlowKind::Return => "Return",
            X64FlowKind::Trap => "Trap",
        }
    }
}

/// `X64InstructionFlowClassifier`.
pub struct X64InstructionFlowClassifier;

impl X64InstructionFlowClassifier {
    pub fn new() -> Self {
        Self
    }

    pub fn classify(&self, instruction: &DecodedInstruction) -> X64FlowKind {
        Self::classify_instruction(instruction)
    }

    pub fn classify_instruction(instruction: &DecodedInstruction) -> X64FlowKind {
        let mnem = instruction.normalized_mnemonic();
        if matches!(mnem.as_str(), "ud2" | "int3" | "hlt" | "int") {
            return X64FlowKind::Trap;
        }

        if matches!(
            mnem.as_str(),
            "ret" | "retf" | "iret" | "iretq" | "iretd"
        ) {
            return X64FlowKind::Return;
        }

        if mnem == "call" {
            return if instruction.branch_target.is_some() {
                X64FlowKind::DirectCall
            } else {
                X64FlowKind::IndirectCall
            };
        }

        if mnem == "jmp" {
            return if instruction.branch_target.is_some() {
                X64FlowKind::DirectBranch
            } else {
                X64FlowKind::IndirectBranch
            };
        }

        if mnem.starts_with('j') || mnem.starts_with("loop") {
            return X64FlowKind::Conditional;
        }

        X64FlowKind::Normal
    }

    /// C# `GetTarget(DecodedInstruction)`.
    pub fn get_target(&self, instruction: &DecodedInstruction) -> Option<u64> {
        if let Some(target) = instruction.branch_target {
            return Some(target);
        }

        let kind = self.classify(instruction);
        if matches!(
            kind,
            X64FlowKind::DirectBranch | X64FlowKind::DirectCall | X64FlowKind::Conditional
        ) {
            let first = instruction.operands.first()?;
            if first.kind == OperandKind::Immediate {
                if let Some(immediate) = first.immediate {
                    return Some(immediate as u64);
                }
            }
        }

        None
    }

    /// C# `IsIndirectTailCall(IReadOnlyList<DecodedInstruction>)`.
    pub fn is_indirect_tail_call(&self, block_instructions: &[DecodedInstruction]) -> bool {
        let Some(last) = block_instructions.last() else {
            return false;
        };
        if last.normalized_mnemonic() != "jmp" || last.branch_target.is_some() {
            return false;
        }

        let memory = last
            .operands
            .iter()
            .find(|operand| operand.kind == OperandKind::Memory)
            .and_then(|operand| operand.memory.as_ref());

        // IAT/PLT thunk: jmp qword ptr [rip + disp32]
        if let Some(mem) = memory {
            if let Some(base) = mem.base.as_ref() {
                if canonical_name(base) == "rip" && mem.index.is_none() {
                    return true;
                }
            }
            // Indexed indirect jump (jmp [rbase + idx*8]) is a jump table, never a tail call.
            if mem.index.is_some() {
                return false;
            }
        }

        let mut has_epilogue = false;
        let mut has_non_indexed_load = false;
        let target_reg = last
            .operands
            .iter()
            .find(|operand| operand.kind == OperandKind::Register)
            .and_then(|operand| operand.register.as_ref())
            .map(canonical_name);

        if block_instructions.len() >= 2 {
            for i in (0..block_instructions.len() - 1).rev() {
                let instruction = &block_instructions[i];
                let mnem = instruction.normalized_mnemonic();

                // PIC jump table base or indexed table load in the block -> jump table.
                if mnem == "lea"
                    && instruction.operands.iter().any(|operand| {
                        operand.memory.as_ref().is_some_and(|mem| {
                            mem.base
                                .as_ref()
                                .is_some_and(|base| canonical_name(base) == "rip")
                        })
                    })
                {
                    return false;
                }

                if instruction.operands.iter().any(|operand| {
                    operand
                        .memory
                        .as_ref()
                        .is_some_and(|mem| mem.index.is_some())
                }) {
                    return false;
                }

                if mnem == "pop"
                    || mnem == "leave"
                    || (matches!(mnem.as_str(), "add" | "lea")
                        && instruction
                            .operands
                            .first()
                            .and_then(|operand| operand.register.as_ref())
                            .is_some_and(|register| canonical_name(register) == "rsp"))
                {
                    has_epilogue = true;
                }

                if mnem == "mov" {
                    if let Some(target) = target_reg.as_deref() {
                        let dst_matches = instruction
                            .operands
                            .first()
                            .and_then(|operand| operand.register.as_ref())
                            .is_some_and(|register| {
                                canonical_name(register).eq_ignore_ascii_case(target)
                            });
                        let src_non_indexed = instruction
                            .operands
                            .iter()
                            .skip(1)
                            .next()
                            .and_then(|operand| operand.memory.as_ref())
                            .is_some_and(|mem| mem.index.is_none());
                        if dst_matches && src_non_indexed {
                            has_non_indexed_load = true;
                        }
                    }
                }
            }
        }

        has_epilogue || has_non_indexed_load || memory.is_some_and(|mem| mem.index.is_none())
    }
}

impl Default for X64InstructionFlowClassifier {
    fn default() -> Self {
        Self::new()
    }
}

pub fn is_conditional_branch(mnemonic: &str) -> bool {
    if mnemonic.starts_with('j') && mnemonic != "jmp" {
        return true;
    }
    matches!(
        mnemonic,
        "loop" | "loope" | "loopne" | "loopz" | "loopnz" | "jrcxz" | "jecxz" | "jcxz"
    )
}
