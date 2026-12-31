//! Port of `Khymics.Decompiler/Analysis/EdgeZeroPhiInputPass.cs`.
//!
//! 条件分支的一条出边上被测的值必为常量：`cbz xN` 的跳转边、`cbnz xN` 的顺序边、`cmp xN, #C`
//! 之后 `b.eq` 的跳转边（ISA 语义）。φ 在这条边上的实参换成同宽的常量。

use indexmap::{IndexMap, IndexSet};
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    BlockId, ControlFlowEdgeKind, MachineOpcode, SsaBlock, SsaMethod, SsaOperation, SsaValueId,
};

use super::constant_folding::ssa_attribute;
use super::register_operand_modifier::RegisterOperandModifier;
use super::ssa_pass_infrastructure::{SsaPass, SsaPassContext};

/// 沿单前驱链往上找测试的最大步数。
const MAX_CHAIN: usize = 8;

pub struct EdgeZeroPhiInputPass;

type TestedEdge = (SsaValueId, i32, u64);

impl SsaPass for EdgeZeroPhiInputPass {
    fn name(&self) -> &str {
        "edge-zero-phi-input"
    }

    fn run(&self, context: &mut SsaPassContext) -> bool {
        let method = context.method().clone_snapshot();
        let produced: IndexSet<SsaValueId> = method
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
            .flat_map(|operation| operation.outputs.iter().copied())
            .collect();
        let mut definitions: IndexMap<SsaValueId, SsaOperation> = IndexMap::new();
        for operation in method
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
        {
            for output in operation.outputs.iter() {
                definitions.insert(*output, operation.clone());
            }
        }

        let mut edge_cache: IndexMap<(BlockId, BlockId), Option<TestedEdge>> = IndexMap::new();
        let mut replacements_list: Vec<(BlockId, usize, usize, u64, i32, EvidenceSet)> = Vec::new();
        for block in method.blocks.values() {
            for (index, phi) in block.operations.iter().enumerate() {
                if phi.opcode != MachineOpcode::Phi
                    || phi.outputs.len() != 1
                    || phi.phi_inputs.len() < 2
                {
                    continue;
                }
                let Some(output) = method.values.get(&phi.outputs[0]) else {
                    continue;
                };
                let output = output.clone();

                for (input_index, phi_input) in phi.phi_inputs.iter().enumerate() {
                    let (predecessor, value) = (phi_input.predecessor, phi_input.value);
                    // 实参都是同一个值的 φ 本来就是那个值：换掉一边反而凭空造出一次汇合。
                    if context.constants().contains_key(&value)
                        || phi.phi_inputs.iter().all(|other| other.value == value)
                    {
                        continue;
                    }
                    let Some(incoming) = method.values.get(&value) else {
                        continue;
                    };

                    let relevant = std::cmp::min(
                        output.width,
                        if produced.contains(&value) {
                            incoming.width
                        } else {
                            64
                        },
                    );
                    if let Some(constant) = Self::constant_on_entry(
                        &method,
                        &definitions,
                        context.constants(),
                        &mut edge_cache,
                        predecessor,
                        block.id,
                        value,
                        relevant,
                    ) {
                        replacements_list.push((
                            block.id,
                            index,
                            input_index,
                            constant,
                            output.width,
                            phi.evidence.clone(),
                        ));
                    }
                }
            }
        }

        if replacements_list.is_empty() {
            return false;
        }

        let constants_to_add: Vec<(u64, i32, EvidenceSet)> = replacements_list
            .iter()
            .map(|item| (item.3, item.4, item.5.clone()))
            .collect();
        let added = context.add_constants(&constants_to_add);
        let mut by_operation: IndexMap<(BlockId, usize), IndexMap<usize, SsaValueId>> =
            IndexMap::new();
        for (order, item) in replacements_list.iter().enumerate() {
            by_operation
                .entry((item.0, item.1))
                .or_default()
                .insert(item.2, added[order]);
        }

        // Snapshot the phi operations after AddConstants (Rebuild reorders blocks).
        let transformed: Vec<SsaOperation> = context
            .method()
            .blocks
            .values()
            .flat_map(|block| {
                block
                    .operations
                    .iter()
                    .enumerate()
                    .map(move |(index, operation)| (block.id, index, operation.clone()))
            })
            .map(|(block_id, index, operation)| {
                if operation.opcode != MachineOpcode::Phi {
                    return operation;
                }
                let Some(inputs) = by_operation.get(&(block_id, index)) else {
                    return operation;
                };
                let mut updated = operation.clone();
                updated.phi_inputs = std::sync::Arc::from(
                    operation
                        .phi_inputs
                        .iter()
                        .enumerate()
                        .map(|(position, input)| {
                            let mut updated_input = input.clone();
                            if let Some(constant) = inputs.get(&position) {
                                updated_input.value = *constant;
                            }
                            updated_input
                        })
                        .collect::<Vec<_>>(),
                );
                updated
            })
            .collect();
        context.rewrite_operations_in_order(transformed);
        true
    }
}

trait CloneSnapshot {
    fn clone_snapshot(&self) -> SsaMethod;
}

impl CloneSnapshot for SsaMethod {
    fn clone_snapshot(&self) -> SsaMethod {
        let mut cloned = SsaMethod::new(self.method.clone(), self.entry_block, self.entry_address);
        for value in self.values.values() {
            cloned.add_value(value.clone());
        }
        for block in self.blocks.values() {
            cloned.add_block(block.clone());
        }
        cloned
    }
}

impl EdgeZeroPhiInputPass {
    /// 从 `predecessor` 进 `target` 的那条边上 `value` 的低 `bits` 位必等于某个常量（返回它）。
    fn constant_on_entry(
        method: &SsaMethod,
        definitions: &IndexMap<SsaValueId, SsaOperation>,
        constants: &IndexMap<SsaValueId, u64>,
        edge_cache: &mut IndexMap<(BlockId, BlockId), Option<TestedEdge>>,
        mut predecessor: BlockId,
        mut target: BlockId,
        value: SsaValueId,
        bits: i32,
    ) -> Option<u64> {
        for _step in 0..MAX_CHAIN {
            let source = method.blocks.get(&predecessor)?;
            let key = (predecessor, target);
            let tested = match edge_cache.get(&key) {
                Some(cached) => *cached,
                None => {
                    let computed = Self::constant_edge(source, definitions, constants, target);
                    edge_cache.insert(key, computed);
                    computed
                }
            };

            if let Some((tested_value, width, constant)) = tested
                && tested_value == value
                && width >= bits
            {
                return Some(if width < 64 {
                    constant & ((1u64 << width) - 1)
                } else {
                    constant
                });
            }

            if source.predecessors.len() != 1 || source.id == method.entry_block {
                return None;
            }

            target = source.id;
            predecessor = source.predecessors[0];
        }

        None
    }

    /// `block` 以相等测试结尾、`target` 是它「相等」的那条出边时，返回被测的值、位宽与常量。
    fn constant_edge(
        block: &SsaBlock,
        definitions: &IndexMap<SsaValueId, SsaOperation>,
        constants: &IndexMap<SsaValueId, u64>,
        target: BlockId,
    ) -> Option<TestedEdge> {
        let branch = block.operations.iter().rev().find(|operation| {
            !matches!(operation.opcode, MachineOpcode::Nop | MachineOpcode::Phi)
        })?;
        if branch.opcode != MachineOpcode::ConditionalBranch || branch.inputs.len() < 1 {
            return None;
        }
        if block.edges.is_empty() {
            return None;
        }

        // 若同一对 (block, target) 同时存在正常边和异常边，则经异常边进入 target 时分支尚未执行。
        if block
            .edges
            .iter()
            .any(|edge| edge.kind == ControlFlowEdgeKind::Exception && edge.target == Some(target))
        {
            return None;
        }

        let taken: Vec<Option<BlockId>> = block
            .edges
            .iter()
            .filter(|edge| edge.kind == ControlFlowEdgeKind::True)
            .map(|edge| edge.target)
            .collect();
        let fallthrough: Vec<Option<BlockId>> = block
            .edges
            .iter()
            .filter(|edge| edge.kind == ControlFlowEdgeKind::False)
            .map(|edge| edge.target)
            .collect();
        let (when_true, when_false) = match (taken.as_slice(), fallthrough.as_slice()) {
            ([Some(when_true)], [Some(when_false)]) => (*when_true, *when_false),
            _ => return None,
        };
        if when_true == when_false {
            return None;
        }

        let mnemonic = ssa_attribute(branch, "mnemonic");
        let (equal_when_taken, tested, constant, width_source): (
            bool,
            SsaValueId,
            u64,
            SsaOperation,
        ) = match mnemonic {
            Some("cbz") => (true, branch.inputs[0], 0, branch.clone()),
            Some("cbnz") => (false, branch.inputs[0], 0, branch.clone()),
            Some("b.eq") | Some("b.ne")
                if definitions
                    .get(&branch.inputs[0])
                    .and_then(|compare| {
                        Self::equality_compare(compare, constants)
                            .map(|compared| (compare.clone(), compared))
                    })
                    .is_some() =>
            {
                let compare = definitions[&branch.inputs[0]].clone();
                let compared = Self::equality_compare(&compare, constants).unwrap();
                (mnemonic == Some("b.eq"), compared.0, compared.1, compare)
            }
            _ => return None,
        };

        let equal_target = if equal_when_taken {
            when_true
        } else {
            when_false
        };
        if equal_target != target {
            return None;
        }
        let width = Self::first_register_width(&width_source)?;
        Some((tested, width, constant))
    }

    /// `cmp xN, #C`（或与存着常量的寄存器比）/ `tst xN, xN`：Z 置位当且仅当 xN 等于 C / 0。
    fn equality_compare(
        compare: &SsaOperation,
        constants: &IndexMap<SsaValueId, u64>,
    ) -> Option<(SsaValueId, u64)> {
        if compare.opcode != MachineOpcode::Compare || compare.inputs.len() != 2 {
            return None;
        }

        let operation = ssa_attribute(compare, "comparison-operation");
        match ssa_attribute(compare, "mnemonic") {
            Some("cmp") if operation.is_none() && !RegisterOperandModifier::has_ssa(compare) => {
                if let Some(right) = constants.get(&compare.inputs[1]) {
                    Some((compare.inputs[0], *right))
                } else if let Some(left) = constants.get(&compare.inputs[0]) {
                    Some((compare.inputs[1], *left))
                } else {
                    None
                }
            }
            Some("tst") if operation == Some("and") && compare.inputs[0] == compare.inputs[1] => {
                Some((compare.inputs[0], 0))
            }
            _ => None,
        }
    }

    /// 操作数文本里第一个通用寄存器的视图宽度：`x` 是 64 位，`w` 是 32 位。
    fn first_register_width(operation: &SsaOperation) -> Option<i32> {
        let text = ssa_attribute(operation, "operand-text")?;
        if text.trim().is_empty() {
            return None;
        }

        let first = text.split(',').next().unwrap_or("").trim();
        let bytes = first.as_bytes();
        if bytes.len() >= 2 && bytes[1].is_ascii_digit() {
            match bytes[0] {
                b'x' | b'X' => Some(64),
                b'w' | b'W' => Some(32),
                _ => None,
            }
        } else {
            None
        }
    }
}
