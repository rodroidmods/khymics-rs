//! Port of `Khymics.Decompiler/Analysis/CseAndDeadCodePasses.cs`.

use std::collections::VecDeque;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    BlockId, MachineOpcode, OperandShiftKind, OperationId, SsaOperation, SsaValueId,
};

use super::constant_folding::ssa_attribute;
use super::register_operand_modifier::RegisterOperandModifier;
use super::ssa_pass_infrastructure::{SsaPass, SsaPassContext};

#[derive(Clone, Debug)]
struct Candidate {
    block: BlockId,
    operation: OperationId,
    outputs: Arc<[SsaValueId]>,
    evidence: EvidenceSet,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ExpressionKey {
    opcode: MachineOpcode,
    inputs: String,
    widths: String,
    attributes: String,
}

pub struct CommonSubexpressionEliminationPass;

impl SsaPass for CommonSubexpressionEliminationPass {
    fn name(&self) -> &str {
        "cse"
    }

    fn run(&self, context: &mut SsaPassContext) -> bool {
        let mut candidates: IndexMap<ExpressionKey, Vec<Candidate>> = IndexMap::new();
        let mut replacements: IndexMap<SsaValueId, SsaValueId> = IndexMap::new();
        let mut removed: IndexSet<OperationId> = IndexSet::new();
        let mut evidence: IndexMap<OperationId, EvidenceSet> = IndexMap::new();
        let block_order: Vec<BlockId> = context
            .control_flow()
            .reverse_post_order()
            .iter()
            .copied()
            .chain(
                context
                    .control_flow()
                    .blocks()
                    .iter()
                    .copied()
                    .filter(|block| !context.control_flow().reachable().contains(block)),
            )
            .collect();
        for block_id in block_order {
            for operation in context.method().blocks[&block_id].operations.iter() {
                if !Self::is_pure(operation) || operation.outputs.is_empty() {
                    continue;
                }

                let key = Self::make_key(context, operation);
                let dominating = candidates.get(&key).and_then(|previous| {
                    previous
                        .iter()
                        .rev()
                        .find(|candidate| context.dominance().dominates(candidate.block, block_id))
                        .cloned()
                });
                if let Some(dominating) = dominating
                    && dominating.outputs.len() == operation.outputs.len()
                {
                    for index in 0..operation.outputs.len() {
                        replacements.insert(operation.outputs[index], dominating.outputs[index]);
                    }

                    removed.insert(operation.source_operation);
                    let merged = evidence
                        .get(&dominating.operation)
                        .cloned()
                        .unwrap_or_else(|| dominating.evidence.clone())
                        .union(&operation.evidence);
                    evidence.insert(dominating.operation, merged);
                    continue;
                }

                candidates.entry(key).or_default().push(Candidate {
                    block: block_id,
                    operation: operation.source_operation,
                    outputs: operation.outputs.clone(),
                    evidence: operation.evidence.clone(),
                });
            }
        }

        if replacements.is_empty() {
            return false;
        }

        context.replace_uses(&replacements);
        let transformed: Vec<SsaOperation> = context
            .method()
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
            .map(|operation| {
                if removed.contains(&operation.source_operation) {
                    context.retire(operation)
                } else if let Some(merged) = evidence.get(&operation.source_operation) {
                    let mut updated = operation.clone();
                    updated.evidence = merged.clone();
                    updated
                } else {
                    operation.clone()
                }
            })
            .collect();
        context.rewrite_operations_in_order(transformed);
        true
    }
}

impl CommonSubexpressionEliminationPass {
    fn make_key(context: &SsaPassContext, operation: &SsaOperation) -> ExpressionKey {
        let mut inputs: Vec<i32> = operation.inputs.iter().map(|input| input.0).collect();
        // 带右侧移位/扩展修饰的操作绝不可交换；三输入乘加也绝不能把 3 个输入一起排序！
        if Self::is_commutative(operation.opcode)
            && inputs.len() == 2
            && !Self::inverts_right_hand_side(context, operation)
            && !Self::is_replicated_vector_mask(context, operation)
            && !RegisterOperandModifier::has_ssa(operation)
        {
            inputs.sort_unstable();
        }

        let widths: Vec<String> = operation
            .outputs
            .iter()
            .map(|output| context.method().values[output].width.to_string())
            .collect();
        let mnemonic = context
            .source_of(operation)
            .map(|source| source.mnemonic.to_string())
            .unwrap_or_default();
        // 排除物理编码与寄存器列表噪声（raw-word / defines / uses），对 operand-text 仅规范化物理寄存器编号。
        let raw_attributes: Option<IndexMap<Arc<str>, Arc<str>>> =
            operation.attributes.as_deref().cloned().or_else(|| {
                context
                    .source_of(operation)
                    .map(|source| source.attributes.as_ref().clone())
            });
        let mut attributes: Vec<(Arc<str>, Arc<str>)> = raw_attributes
            .unwrap_or_default()
            .into_iter()
            .filter(|(key, _)| !matches!(key.as_ref(), "raw-word" | "defines" | "uses"))
            .collect();
        attributes.sort_by(|left, right| left.0.cmp(&right.0));
        let attribute_texts: Vec<String> = attributes
            .into_iter()
            .map(|(key, value)| {
                if key.as_ref() == "operand-text" {
                    format!("operand-shape={}", Self::normalize_operand_shape(&value))
                } else {
                    format!("{}={}", key, value)
                }
            })
            .collect();
        let modifier_key = if operation.input_modifier.is_none() {
            String::new()
        } else {
            format!(
                "|mod:{:?}:{}",
                operation.input_modifier.kind, operation.input_modifier.amount
            )
        };
        let _ = OperandShiftKind::None;
        ExpressionKey {
            opcode: operation.opcode,
            inputs: inputs
                .iter()
                .map(|input| input.to_string())
                .collect::<Vec<_>>()
                .join(","),
            widths: widths.join(","),
            attributes: format!("{}|{}{}", mnemonic, attribute_texts.join(";"), modifier_key),
        }
    }

    /// 仅剥离物理寄存器编号（x8/x10 -> x、w2/w5 -> w、v0.4s/v3.4s -> v.4s、v2.s[1] -> v.s[1]），
    /// 完整保留寄存器族/位宽前缀、SIMD 排列、lane 下标、条件码、移位修饰与立即数。
    fn normalize_operand_shape(operand_text: &str) -> String {
        if operand_text.is_empty() {
            return String::new();
        }

        let chars: Vec<char> = operand_text.chars().collect();
        let mut result = String::with_capacity(operand_text.len());
        let mut i = 0usize;
        while i < chars.len() {
            let c = chars[i];
            let at_boundary = i == 0 || matches!(chars[i - 1], ' ' | ',' | '[' | '{' | '\t');
            if at_boundary
                && matches!(
                    c,
                    'x' | 'X'
                        | 'w'
                        | 'W'
                        | 'v'
                        | 'V'
                        | 'q'
                        | 'Q'
                        | 'd'
                        | 'D'
                        | 's'
                        | 'S'
                        | 'h'
                        | 'H'
                        | 'b'
                        | 'B'
                )
                && i + 1 < chars.len()
                && chars[i + 1].is_ascii_digit()
            {
                let mut j = i + 1;
                while j < chars.len() && chars[j].is_ascii_digit() {
                    j += 1;
                }

                // 物理寄存器后只能跟结尾或分隔符（空格、逗号、点、右括号），排除意外拼接词。
                if j == chars.len() || matches!(chars[j], ' ' | ',' | '.' | ']' | '}' | '\t') {
                    result.push(c.to_lowercase().next().unwrap_or(c));
                    i = j;
                    continue;
                }
            }

            result.push(c);
            i += 1;
        }

        result
    }

    fn is_pure(operation: &SsaOperation) -> bool {
        operation.memory_input.is_none()
            && operation.memory_output.is_none()
            && !matches!(
                operation.opcode,
                MachineOpcode::Nop
                    | MachineOpcode::Copy
                    | MachineOpcode::Phi
                    | MachineOpcode::Load
                    | MachineOpcode::Store
                    | MachineOpcode::Call
                    | MachineOpcode::TailCall
                    | MachineOpcode::Return
                    | MachineOpcode::Branch
                    | MachineOpcode::ConditionalBranch
                    | MachineOpcode::IndirectBranch
                    | MachineOpcode::Opaque
            )
    }

    fn is_commutative(opcode: MachineOpcode) -> bool {
        matches!(
            opcode,
            MachineOpcode::Add
                | MachineOpcode::Multiply
                | MachineOpcode::And
                | MachineOpcode::Or
                | MachineOpcode::Xor
        )
    }

    fn inverts_right_hand_side(context: &SsaPassContext, operation: &SsaOperation) -> bool {
        ssa_attribute(operation, "invert-rhs") == Some("true")
            || context.source_of(operation).is_some_and(|source| {
                source
                    .attributes
                    .get("invert-rhs")
                    .is_some_and(|value| value.as_ref() == "true")
            })
    }

    fn is_replicated_vector_mask(context: &SsaPassContext, operation: &SsaOperation) -> bool {
        ssa_attribute(operation, "vector-mask-replicated") == Some("true")
            || context.source_of(operation).is_some_and(|source| {
                source
                    .attributes
                    .get("vector-mask-replicated")
                    .is_some_and(|value| value.as_ref() == "true")
            })
    }
}

pub struct DeadCodeEliminationPass;

impl SsaPass for DeadCodeEliminationPass {
    fn name(&self) -> &str {
        "dead-code"
    }

    fn run(&self, context: &mut SsaPassContext) -> bool {
        let operations: Vec<(BlockId, SsaOperation)> = context
            .method()
            .blocks
            .values()
            .flat_map(|block| {
                block
                    .operations
                    .iter()
                    .map(move |operation| (block.id, operation.clone()))
            })
            .collect();
        let mut producers: IndexMap<SsaValueId, usize> = IndexMap::new();
        for (index, (_, operation)) in operations.iter().enumerate() {
            for output in operation.outputs.iter() {
                producers.insert(*output, index);
            }
        }

        let mut live: IndexSet<usize> = IndexSet::new();
        let mut work: VecDeque<usize> = operations
            .iter()
            .enumerate()
            .filter(|(_, (_, operation))| Self::has_observable_effect(operation))
            .map(|(index, _)| index)
            .collect();
        while let Some(index) = work.pop_front() {
            if !live.insert(index) {
                continue;
            }

            let operation = &operations[index].1;
            for input in operation
                .inputs
                .iter()
                .copied()
                .chain(operation.phi_inputs.iter().map(|phi| phi.value))
            {
                if let Some(producer) = producers.get(&input) {
                    work.push_back(*producer);
                }
            }
        }

        let dead: IndexSet<(BlockId, OperationId)> = operations
            .iter()
            .enumerate()
            .filter(|(index, (_, operation))| {
                !live.contains(index) && operation.opcode != MachineOpcode::Nop
            })
            .map(|(_, (block, operation))| (*block, operation.source_operation))
            .collect();
        if dead.is_empty() {
            return false;
        }

        let transformed: Vec<SsaOperation> = operations
            .iter()
            .map(|(block, operation)| {
                if dead.contains(&(*block, operation.source_operation)) {
                    context.retire(operation)
                } else {
                    operation.clone()
                }
            })
            .collect();
        context.rewrite_operations_in_order(transformed);
        true
    }
}

impl DeadCodeEliminationPass {
    fn has_observable_effect(operation: &SsaOperation) -> bool {
        operation.memory_input.is_some()
            || operation.memory_output.is_some()
            || matches!(
                operation.opcode,
                MachineOpcode::Nop
                    | MachineOpcode::Load
                    | MachineOpcode::Store
                    | MachineOpcode::Call
                    | MachineOpcode::TailCall
                    | MachineOpcode::Return
                    | MachineOpcode::Branch
                    | MachineOpcode::ConditionalBranch
                    | MachineOpcode::IndirectBranch
                    | MachineOpcode::Opaque
            )
    }
}
