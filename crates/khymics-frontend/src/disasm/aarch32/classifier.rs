//! Flow classification for A32 / T32 instructions, in the shape the arm64
//! control-flow graph builder consumes (`Arm64FlowInstructionKind`).

use super::super::arm64_instruction_classifier::Arm64FlowInstructionKind;
use super::super::instruction_model::{ConditionCode, DecodedInstruction, OperandKind};

pub(crate) struct Aarch32InstructionClassifier;

impl Aarch32InstructionClassifier {
    pub fn classify(instruction: &DecodedInstruction) -> Arm64FlowInstructionKind {
        let mnemonic = instruction.normalized_mnemonic();
        let base = mnemonic.split('.').next().unwrap_or(mnemonic.as_str());
        let conditional = instruction.condition != ConditionCode::None;

        match base {
            "cbz" | "cbnz" => return Arm64FlowInstructionKind::Conditional,
            "b" => {
                return if conditional {
                    Arm64FlowInstructionKind::Conditional
                } else {
                    Arm64FlowInstructionKind::DirectBranch
                };
            }
            "bl" => return Arm64FlowInstructionKind::DirectCall,
            "blx" => {
                return if instruction.branch_target.is_some() {
                    Arm64FlowInstructionKind::DirectCall
                } else {
                    Arm64FlowInstructionKind::IndirectCall
                };
            }
            "bx" | "bxj" => {
                return if Self::branches_to_link(instruction) {
                    Arm64FlowInstructionKind::Return
                } else {
                    Arm64FlowInstructionKind::IndirectBranch
                };
            }
            "tbb" | "tbh" => return Arm64FlowInstructionKind::IndirectBranch,
            _ => {}
        }

        // Stores never change control flow, even when `pc` is the stored value
        // (`str pc, [sp, #-4]!` in a PLT0 stub).
        if Self::is_store_mnemonic(base) {
            return Arm64FlowInstructionKind::Normal;
        }

        // `pop {r4, pc}` / `ldm sp!, {r4, pc}`: the register list carries pc.
        if Self::writes_pc_list(instruction) {
            return Arm64FlowInstructionKind::Return;
        }

        if Self::writes_pc(instruction) {
            if Self::branches_to_link(instruction) {
                return Arm64FlowInstructionKind::Return;
            }
            // `ldr pc, [sp], #4`: the epilogue that pops the return address off
            // the stack is a return, not an unresolved indirect jump.
            if Self::loads_pc_from_stack(instruction) {
                return Arm64FlowInstructionKind::Return;
            }
            return Arm64FlowInstructionKind::IndirectBranch;
        }

        Arm64FlowInstructionKind::Normal
    }

    fn is_store_mnemonic(base: &str) -> bool {
        matches!(
            base,
            "str"
                | "strb"
                | "strh"
                | "strd"
                | "stm"
                | "stmia"
                | "stmea"
                | "stmib"
                | "stmda"
                | "stmdb"
                | "stmfd"
                | "stmed"
                | "push"
                | "stlex"
                | "stlexb"
                | "stlexh"
                | "stlexd"
                | "strex"
                | "strexb"
                | "strexh"
                | "strexd"
        )
    }

    /// Whether the instruction writes the program counter as a destination.
    pub fn writes_pc(instruction: &DecodedInstruction) -> bool {
        instruction.operands.first().is_some_and(|operand| {
            operand.kind == OperandKind::Register
                && operand
                    .register
                    .as_ref()
                    .is_some_and(|register| register.name == "pc")
        })
    }

    /// Whether a register list operand (`{r4, pc}`) contains the program counter.
    pub fn writes_pc_list(instruction: &DecodedInstruction) -> bool {
        instruction.operands.iter().any(|operand| {
            operand.kind == OperandKind::RegisterList
                && operand.text.as_ref().is_some_and(|text| {
                    text.split(|c: char| !c.is_ascii_alphanumeric())
                        .any(|part| part.eq_ignore_ascii_case("pc"))
                })
        })
    }

    /// Whether the instruction loads the program counter from the stack
    /// (`ldr pc, [sp], #4`), i.e. an epilogue return.
    pub fn loads_pc_from_stack(instruction: &DecodedInstruction) -> bool {
        instruction.operands.iter().any(|operand| {
            operand.memory.as_ref().is_some_and(|memory| {
                memory
                    .base
                    .as_ref()
                    .is_some_and(|base| base.name.eq_ignore_ascii_case("sp"))
            })
        })
    }

    /// `bx lr` / `mov pc, lr`: a return through the link register.
    pub fn branches_to_link(instruction: &DecodedInstruction) -> bool {
        let registers: Vec<&str> = instruction
            .operands
            .iter()
            .filter(|operand| operand.kind == OperandKind::Register)
            .filter_map(|operand| operand.register.as_ref().map(|register| register.name.as_str()))
            .collect();
        registers.iter().any(|name| *name == "lr")
            && !registers.iter().any(|name| *name == "pc" && instruction.operands.len() > 1)
    }

    /// The register list of a `pop` / `ldm` / `push` / `stm` instruction.
    pub fn register_list(instruction: &DecodedInstruction) -> Vec<String> {
        instruction
            .operands
            .iter()
            .find(|operand| operand.kind == OperandKind::RegisterList)
            .and_then(|operand| operand.text.as_ref())
            .map(|text| {
                text.trim_matches(|c| c == '{' || c == '}')
                    .split(',')
                    .map(|item| item.trim().to_string())
                    .filter(|item| !item.is_empty())
                    .collect()
            })
            .unwrap_or_default()
    }

    pub fn get_target(instruction: &DecodedInstruction) -> Option<u64> {
        if let Some(target) = instruction.branch_target {
            return Some(target);
        }
        instruction
            .operands
            .iter()
            .rev()
            .find(|operand| operand.kind == OperandKind::Immediate)
            .and_then(|operand| operand.immediate)
            .map(|value| value as u64)
    }
}
