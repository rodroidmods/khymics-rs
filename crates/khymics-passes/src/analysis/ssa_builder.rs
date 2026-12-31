//! Port of `Khymics.Decompiler/Analysis/SsaBuilder.cs`.

use std::collections::VecDeque;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{BlockId, ControlFlowEdgeKind, MachineMethod, MachineOpcode};

use super::control_flow_graph::ControlFlowGraph;
use super::dominance_analysis::DominanceAnalysis;
use super::ssa_analysis_models::{PlannedOperation, SsaBuildResult};
use super::ssa_construction_planner::SsaConstructionPlanner;
use super::ssa_renamer::SsaRenamer;
use super::stack_slot_analysis::{Mem2RegPromoter, StackSlotAnalysisResult, StackSlotAnalyzer};

pub struct SsaBuilder;

impl SsaBuilder {
    pub fn build(method: &MachineMethod) -> SsaBuildResult {
        Self::build_with(method, StackSlotAnalyzer::analyze(method))
    }

    pub fn build_with(
        method: &MachineMethod,
        stack_analysis: StackSlotAnalysisResult,
    ) -> SsaBuildResult {
        let graph = ControlFlowGraph::from_machine(method);
        let dominance = DominanceAnalysis::compute(graph.clone());
        let mem2_reg = Mem2RegPromoter::plan(&stack_analysis);
        let plan = SsaConstructionPlanner::build(method, &mem2_reg);
        let definitions = Self::collect_definition_blocks(method, &plan, graph.reachable());
        let phi_placement = Self::place_phis(&definitions, dominance.dominance_frontiers());
        let tracked_variables: IndexSet<Arc<str>> = definitions.keys().cloned().collect();
        SsaRenamer::new(
            method,
            graph,
            dominance,
            mem2_reg,
            plan,
            &phi_placement,
            Some(tracked_variables),
        )
        .run()
    }

    fn collect_definition_blocks(
        method: &MachineMethod,
        plan: &IndexMap<BlockId, Arc<[PlannedOperation]>>,
        reachable: &IndexSet<BlockId>,
    ) -> IndexMap<Arc<str>, IndexSet<BlockId>> {
        // 只被 kill（调用破坏 caller-saved）、从未被真正写过的寄存器，每个版本都是未定义，
        // 为它建 φ 只会在汇合点生成成片的 `局部 = Unknown(...)`，不带任何信息。
        // 有过真实写入的变量则照常——它的 kill 也算一次改值，必须参与 φ 放置。
        let placed_operations: Vec<&PlannedOperation> = plan
            .iter()
            .filter(|(block, _)| reachable.contains(*block))
            .flat_map(|(_, operations)| operations.iter())
            .collect();
        let mut written: IndexSet<Arc<str>> = placed_operations
            .iter()
            .flat_map(|operation| operation.definitions.iter())
            .filter(|definition| !definition.is_kill)
            .map(|definition| definition.variable.clone())
            .collect();
        // 例外：调用之后真有指令读它（不是下一次调用 / ret 按 ABI 抄下的整排寄存器快照）。
        // 不给它立 φ，clang 尾合并出的汇合块读到的就是支配路径上过期的版本。
        let killed: IndexSet<Arc<str>> = placed_operations
            .iter()
            .flat_map(|operation| operation.definitions.iter())
            .filter(|definition| definition.is_kill && !written.contains(&definition.variable))
            .map(|definition| definition.variable.clone())
            .collect();
        for use_variable in placed_operations
            .iter()
            .filter(|operation| {
                !matches!(
                    operation.opcode,
                    MachineOpcode::Call
                        | MachineOpcode::TailCall
                        | MachineOpcode::Return
                        | MachineOpcode::IndirectBranch
                )
            })
            .flat_map(|operation| operation.uses.iter())
            .map(|use_item| use_item.variable.clone())
            .filter(|variable| killed.contains(variable))
        {
            written.insert(use_variable);
        }

        let mut result: IndexMap<Arc<str>, IndexSet<BlockId>> = IndexMap::new();
        for (block, operations) in plan {
            if !reachable.contains(block) {
                continue;
            }

            for definition in operations
                .iter()
                .flat_map(|operation| operation.definitions.iter())
            {
                if !written.contains(&definition.variable) {
                    continue;
                }

                result
                    .entry(definition.variable.clone())
                    .or_default()
                    .insert(*block);
            }
        }

        // Itanium ABI 着陆点在 SsaRenameTraversal 入口重定义 x0/x1（异常指针与选择子）及 caller-saved 寄存器：
        // 必须同步登记进 Cytron 支配边界定义块集合，否则着陆点之后与正常路径汇合处会漏放 φ！
        if crate::cached_env!("IL2CPP_DISABLE_LANDING_PAD_REGS") != Some("1")
        {
            let landing_pads: IndexSet<BlockId> = method
                .blocks
                .values()
                .flat_map(|block| block.successors.iter())
                .filter(|edge| edge.kind == ControlFlowEdgeKind::Exception)
                .filter_map(|edge| edge.target)
                .filter(|target| reachable.contains(target))
                .collect();
            if !landing_pads.is_empty() {
                let personality: IndexSet<Arc<str>> =
                    IndexSet::from([Arc::from("x0"), Arc::from("x1")]);
                // NOTE(port): Arm64LiftContext::caller_saved_registers() in
                // khymics-frontend, inlined (see type_constraint_propagation).
                for pad in landing_pads {
                    for variable in caller_saved_registers() {
                        if !personality.contains(&variable) && !written.contains(&variable) {
                            continue;
                        }

                        result.entry(variable).or_default().insert(pad);
                    }
                }
            }
        }

        result
    }

    /// Cytron 迭代支配边界放置；phi 自身会继续作为定义向外传播。
    pub fn place_phis(
        definitions: &IndexMap<Arc<str>, IndexSet<BlockId>>,
        frontiers: &IndexMap<BlockId, IndexSet<BlockId>>,
    ) -> IndexMap<Arc<str>, IndexSet<BlockId>> {
        let mut result: IndexMap<Arc<str>, IndexSet<BlockId>> = IndexMap::new();
        for (variable, blocks) in definitions {
            let mut placed: IndexSet<BlockId> = IndexSet::new();
            let mut initial: Vec<BlockId> = blocks.iter().copied().collect();
            initial.sort_by_key(|block| block.0);
            let mut work: VecDeque<BlockId> = initial.into_iter().collect();
            while let Some(block) = work.pop_front() {
                let Some(boundaries) = frontiers.get(&block) else {
                    continue;
                };

                let mut ordered: Vec<BlockId> = boundaries.iter().copied().collect();
                ordered.sort_by_key(|id| id.0);
                for boundary in ordered {
                    if !placed.insert(boundary) {
                        continue;
                    }

                    if !blocks.contains(&boundary) {
                        work.push_back(boundary);
                    }
                }
            }

            if !placed.is_empty() {
                result.insert(variable.clone(), placed);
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
        MachineBasicBlock, MachineOpcode, MachineOperation, MachineValue, MachineValueKind,
        MemoryRegion, OperationId, ValueId,
    };
    use khymics_core::model::{MethodKey, TargetAbi, TypeKey};

    #[test]
    fn build_promotes_store_load_pair() {
        let mut method = MachineMethod::new(
            MethodKey::new(TypeKey::new("Asm", "Ns", "T"), "M"),
            0x1000,
            TargetAbi::aapcs64(),
        );
        let mut sp = MachineValue::new(ValueId(0), 64, MachineValueKind::RegisterInput);
        sp.register = Some(Arc::from("sp"));
        method.add_value(sp);
        method.add_value(MachineValue::new(
            ValueId(1),
            64,
            MachineValueKind::RegisterInput,
        ));
        let mut loaded = MachineValue::new(ValueId(2), 64, MachineValueKind::OperationResult);
        loaded.register = Some(Arc::from("x0"));
        method.add_value(loaded);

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

        let built = SsaBuilder::build(&method);
        assert!(built.mem2_reg.is_promoted(OperationId(10)));
        assert!(built.mem2_reg.is_promoted(OperationId(11)));
        let ssa_block = &built.method.blocks[&BlockId(0)];
        assert_eq!(ssa_block.operations.len(), 2);
        assert_eq!(ssa_block.operations[0].opcode, MachineOpcode::Copy);
        assert_eq!(ssa_block.operations[1].opcode, MachineOpcode::Copy);
        // Store defines stack:sp:0:8#1, load uses it.
        let stored = ssa_block.operations[0].outputs[0];
        assert_eq!(ssa_block.operations[1].inputs[0], stored);
        assert!(
            built
                .method
                .values
                .values()
                .any(|value| value.variable.as_ref() == "stack:sp:0:8" && value.version == 1)
        );
        assert!(built.machine_values.contains_key(&ValueId(2)));
    }
}

/// AAPCS64 caller-saved canonical names: x0–x18, x30, v0–v7, v16–v31, NZCV.
/// Mirrors `Arm64LiftContext.caller_saved_registers()` (khymics-frontend).
pub(crate) fn caller_saved_registers() -> Vec<Arc<str>> {
    let mut registers: Vec<Arc<str>> = Vec::new();
    for index in 0..19 {
        registers.push(Arc::from(format!("x{}", index).as_str()));
    }
    registers.push(Arc::from("x30"));
    for index in 0..8 {
        registers.push(Arc::from(format!("v{}", index).as_str()));
    }
    for index in 16..32 {
        registers.push(Arc::from(format!("v{}", index).as_str()));
    }
    registers.push(Arc::from("nzcv"));
    registers
}
