//! Port of `Khymics.Decompiler/Analysis/CfgAndMemoryVerifier.cs`
//! (the other partial half of `InvariantVerifier`).

use std::collections::HashSet;
use std::sync::Arc;

use khymics_core::ir::{BlockId, MachineMethod, MemoryId, MemoryRegion, OperationId, SsaValueId};

use super::control_flow_graph::ControlFlowGraph;
use super::invariant_verifier::{InvariantVerifier, InvariantViolation, VerificationResult};
use super::memory_ssa_models::MemorySsaResult;

impl InvariantVerifier {
    pub fn verify_context(
        context: &super::ssa_pass_infrastructure::SsaPassContext,
    ) -> VerificationResult {
        let extra_roots: indexmap::IndexSet<SsaValueId> =
            context.constants().keys().copied().collect();
        Self::verify_ssa(context.method(), &extra_roots)
    }

    pub fn verify_machine(method: &MachineMethod) -> VerificationResult {
        let mut errors: Vec<InvariantViolation> = Vec::new();
        if !method.blocks.contains_key(&method.entry_block) {
            errors.push(InvariantViolation::new(
                "CFG001",
                "入口块不存在。",
                Some(method.entry_block),
                None,
            ));
        }

        for (key, block) in &method.blocks {
            if key != &block.id {
                errors.push(InvariantViolation::new(
                    "CFG002",
                    "块字典键与块 Id 不一致。",
                    Some(*key),
                    None,
                ));
            }

            let mut targets: HashSet<BlockId> = HashSet::new();
            for edge in &block.successors {
                if edge.source != block.id {
                    errors.push(InvariantViolation::new(
                        "CFG003",
                        "控制流边源块不一致。",
                        Some(block.id),
                        None,
                    ));
                }

                let Some(target) = edge.target else {
                    continue;
                };

                if !method.blocks.contains_key(&target) {
                    errors.push(InvariantViolation::new(
                        "CFG004",
                        "控制流边目标块不存在。",
                        Some(block.id),
                        None,
                    ));
                }

                if !targets.insert(target) {
                    errors.push(InvariantViolation::new(
                        "CFG005",
                        "同一目标存在重复控制流边。",
                        Some(block.id),
                        None,
                    ));
                }
            }
        }

        VerificationResult::new(errors)
    }

    pub fn verify_memory(memory: &MemorySsaResult, graph: &ControlFlowGraph) -> VerificationResult {
        let mut errors: Vec<InvariantViolation> = Vec::new();
        for block in graph.blocks() {
            if let Some(phis) = memory.phis.get(block) {
                for phi in phis.iter() {
                    let expected = graph.predecessors_of(*block);
                    let actual: Vec<BlockId> =
                        phi.inputs.iter().map(|input| input.predecessor).collect();
                    if actual.as_slice() != expected {
                        errors.push(InvariantViolation::new(
                            "MSSA002",
                            Arc::from(format!(
                                "{} memory phi 的 incoming 与 predecessor 未对齐。",
                                phi.region.as_str()
                            )),
                            Some(*block),
                            None,
                        ));
                    }

                    Self::check_memory_value(
                        memory,
                        phi.output,
                        phi.region,
                        &mut errors,
                        *block,
                        None,
                    );
                    for input in phi.inputs.iter() {
                        Self::check_memory_value(
                            memory,
                            input.value,
                            phi.region,
                            &mut errors,
                            *block,
                            None,
                        );
                    }
                }
            }

            if let Some(accesses) = memory.accesses.get(block) {
                for access in accesses.iter() {
                    Self::check_memory_value(
                        memory,
                        access.input,
                        access.region,
                        &mut errors,
                        *block,
                        Some(access.operation),
                    );
                    if let Some(output) = access.output {
                        Self::check_memory_value(
                            memory,
                            output,
                            access.region,
                            &mut errors,
                            *block,
                            Some(access.operation),
                        );
                    }
                }
            }
        }

        VerificationResult::new(errors)
    }

    fn check_memory_value(
        memory: &MemorySsaResult,
        value: MemoryId,
        expected_region: MemoryRegion,
        errors: &mut Vec<InvariantViolation>,
        block: BlockId,
        operation: Option<OperationId>,
    ) {
        match memory.values.get(&value) {
            None => {
                errors.push(InvariantViolation::new(
                    "MSSA003",
                    Arc::from(format!("Memory value {} 没有定义。", value)),
                    Some(block),
                    operation,
                ));
            }
            Some(definition) if definition.region != expected_region => {
                errors.push(InvariantViolation::new(
                    "MSSA004",
                    Arc::from(format!(
                        "{} 属于 {}，却用于 {}。",
                        value,
                        definition.region.as_str(),
                        expected_region.as_str()
                    )),
                    Some(block),
                    operation,
                ));
            }
            Some(_) => {}
        }
    }
}
