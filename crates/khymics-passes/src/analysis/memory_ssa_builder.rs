//! Port of `Khymics.Decompiler/Analysis/MemorySsaBuilder.cs`.

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{BlockId, MachineMethod, MachineOperation, MemoryRegion};

use super::control_flow_graph::ControlFlowGraph;
use super::dominance_analysis::DominanceAnalysis;
use super::memory_effect_classifier::MemoryEffectClassifier;
use super::memory_ssa_models::{CallMemoryEffect, ClassifiedMemoryOperation, MemorySsaResult};
use super::memory_ssa_renamer::MemorySsaRenamer;
use super::ssa_analysis_models::SsaBuildResult;
use super::ssa_builder::SsaBuilder;
use super::stack_slot_analysis::Mem2RegResult;

const ALL_REGIONS: [MemoryRegion; 5] = [
    MemoryRegion::Stack,
    MemoryRegion::ObjectField,
    MemoryRegion::StaticField,
    MemoryRegion::Global,
    MemoryRegion::UnknownHeap,
];

pub struct MemorySsaBuilder;

impl MemorySsaBuilder {
    pub fn build(
        method: &MachineMethod,
        scalar_ssa: Option<&SsaBuildResult>,
        call_effects: Option<&dyn Fn(&MachineOperation) -> Option<CallMemoryEffect>>,
    ) -> MemorySsaResult {
        let graph = scalar_ssa
            .map(|ssa| ssa.control_flow.clone())
            .unwrap_or_else(|| ControlFlowGraph::from_machine(method));
        let dominance = scalar_ssa
            .map(|ssa| ssa.dominance.clone())
            .unwrap_or_else(|| DominanceAnalysis::compute(graph.clone()));
        let promoted = scalar_ssa.map(|ssa| &ssa.mem2_reg);
        let effects = Self::classify_operations(method, promoted, call_effects);
        let definitions = Self::collect_definition_blocks(&effects, graph.reachable());
        let named_definitions: IndexMap<Arc<str>, IndexSet<BlockId>> = definitions
            .iter()
            .map(|(region, blocks)| (Arc::from(region.as_str()), blocks.clone()))
            .collect();
        let named_phis =
            SsaBuilder::place_phis(&named_definitions, dominance.dominance_frontiers());
        let phi_placement: IndexMap<MemoryRegion, IndexSet<BlockId>> = named_phis
            .into_iter()
            .map(|(key, value)| {
                (
                    ALL_REGIONS
                        .into_iter()
                        .find(|region| region.as_str() == key.as_ref())
                        .unwrap(),
                    value,
                )
            })
            .collect();
        MemorySsaRenamer::new(method, graph, dominance, &effects, &phi_placement).run()
    }

    fn classify_operations(
        method: &MachineMethod,
        promoted: Option<&Mem2RegResult>,
        call_effects: Option<&dyn Fn(&MachineOperation) -> Option<CallMemoryEffect>>,
    ) -> IndexMap<BlockId, Arc<[ClassifiedMemoryOperation]>> {
        method
            .blocks
            .values()
            .map(|block| {
                let operations: Vec<ClassifiedMemoryOperation> = block
                    .operations
                    .iter()
                    .filter(|operation| {
                        promoted.is_none_or(|promoted| !promoted.is_promoted(operation.id))
                    })
                    .map(|operation| ClassifiedMemoryOperation {
                        operation: operation.clone(),
                        effect: MemoryEffectClassifier::classify(operation, call_effects),
                    })
                    .collect();
                (block.id, Arc::from(operations))
            })
            .collect()
    }

    fn collect_definition_blocks(
        operations: &IndexMap<BlockId, Arc<[ClassifiedMemoryOperation]>>,
        reachable: &IndexSet<BlockId>,
    ) -> IndexMap<MemoryRegion, IndexSet<BlockId>> {
        let mut result: IndexMap<MemoryRegion, IndexSet<BlockId>> = ALL_REGIONS
            .into_iter()
            .map(|region| (region, IndexSet::new()))
            .collect();
        for (block, block_operations) in operations {
            if !reachable.contains(block) {
                continue;
            }

            for operation in block_operations.iter() {
                for region in &operation.effect.writes {
                    result.get_mut(region).unwrap().insert(*block);
                }
            }
        }

        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use khymics_core::evidence::EvidenceSet;
    use khymics_core::ir::{
        MachineBasicBlock, MachineOpcode, MachineValue, MachineValueKind, OperationId, ValueId,
    };
    use khymics_core::model::{MethodKey, TargetAbi, TypeKey};

    #[test]
    fn build_classifies_stack_store_and_load() {
        let mut method = MachineMethod::new(
            MethodKey::new(TypeKey::new("Asm", "Ns", "T"), "M"),
            0x1000,
            TargetAbi::aapcs64(),
        );
        let mut sp = MachineValue::new(ValueId(0), 64, MachineValueKind::RegisterInput);
        sp.register = Some(Arc::from("sp"));
        method.add_value(sp);
        let mut result_value = MachineValue::new(ValueId(2), 64, MachineValueKind::OperationResult);
        result_value.register = Some(Arc::from("x0"));
        method.add_value(result_value);
        method.add_value(MachineValue::new(
            ValueId(1),
            64,
            MachineValueKind::RegisterInput,
        ));

        let attrs = |pairs: &[(&str, &str)]| -> IndexMap<Arc<str>, Arc<str>> {
            pairs
                .iter()
                .map(|(key, value)| (Arc::from(*key), Arc::from(*value)))
                .collect()
        };
        let mut block = MachineBasicBlock::new(BlockId(0), 0x1000);
        block.add(MachineOperation::new(
            OperationId(10),
            0x1000,
            4,
            "str",
            MachineOpcode::Store,
            vec![ValueId(1), ValueId(0)],
            Vec::<ValueId>::new(),
            None,
            None,
            Some(MemoryRegion::Stack),
            attrs(&[
                ("addressInput", "1"),
                ("valueInput", "0"),
                ("displacement", "0"),
                ("size", "8"),
            ]),
            EvidenceSet::empty(),
        ));
        block.add(MachineOperation::new(
            OperationId(11),
            0x1004,
            4,
            "ldr",
            MachineOpcode::Load,
            vec![ValueId(0)],
            vec![ValueId(2)],
            None,
            None,
            Some(MemoryRegion::Stack),
            attrs(&[("addressInput", "0"), ("displacement", "0"), ("size", "8")]),
            EvidenceSet::empty(),
        ));
        method.add_block(block);

        let result = MemorySsaBuilder::build(&method, None, None);
        // 5 regions x 1 initial version, plus the store's Stack write version.
        assert_eq!(result.values.len(), 6);
        let accesses = &result.accesses[&BlockId(0)];
        assert_eq!(accesses.len(), 2);
        assert_eq!(
            accesses[0].kind,
            super::super::memory_ssa_models::MemoryAccessKind::ReadWrite
        );
        assert_eq!(
            accesses[1].kind,
            super::super::memory_ssa_models::MemoryAccessKind::Read
        );
        assert!(result.phis[&BlockId(0)].is_empty());
    }
}
