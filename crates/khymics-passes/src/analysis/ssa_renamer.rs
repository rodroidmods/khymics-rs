//! Port of `Khymics.Decompiler/Analysis/SsaRenamer.cs`
//! (main partial: construction, seeding, phi-width narrowing).

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    BlockId, ControlFlowEdgeKind, MachineMethod, MachineOpcode, MachineValueKind, OperationId,
    Signedness, SsaValue, SsaValueId, TypeConstraint, ValueId,
};

use super::constant_folding::ConstantFoldingPass;
use super::control_flow_graph::ControlFlowGraph;
use super::dominance_analysis::DominanceInfo;
use super::ssa_analysis_models::{
    MutableSsaOperation, PlannedOperation, SsaBuildResult, SsaDefinition, SsaDefinitionKind,
};
use super::ssa_construction_planner::SsaConstructionPlanner;
use super::stack_slot_analysis::Mem2RegResult;

pub(crate) const PERSONALITY_REGISTERS: [&str; 2] = ["x0", "x1"];

#[derive(Clone)]
pub(crate) enum OperationRef {
    Phi(Arc<str>),
    Operation(MutableSsaOperation),
}

pub(crate) struct SsaRenamer<'a> {
    pub(crate) machine: &'a MachineMethod,
    pub(crate) graph: ControlFlowGraph,
    pub(crate) dominance: DominanceInfo,
    pub(crate) mem2_reg: Mem2RegResult,
    pub(crate) plan: IndexMap<BlockId, Arc<[PlannedOperation]>>,
    pub(crate) phis: IndexMap<BlockId, IndexMap<Arc<str>, MutableSsaOperation>>,
    pub(crate) tracked_variables: IndexSet<Arc<str>>,
    pub(crate) operations: IndexMap<BlockId, Vec<OperationRef>>,
    pub(crate) stacks: IndexMap<Arc<str>, Vec<SsaValueId>>,
    pub(crate) versions: IndexMap<Arc<str>, i32>,
    pub(crate) values: khymics_core::FxIndexMap<SsaValueId, SsaValue>,
    pub(crate) definitions: IndexMap<SsaValueId, SsaDefinition>,
    pub(crate) constants: IndexMap<SsaValueId, u64>,
    pub(crate) machine_values: khymics_core::FxIndexMap<ValueId, SsaValueId>,
    pub(crate) visited: IndexSet<BlockId>,
    pub(crate) float_encoded: Option<IndexSet<ValueId>>,
    pub(crate) landing_pads_cache: Option<IndexSet<BlockId>>,
    pub(crate) next_value: i32,
    pub(crate) defined_widths_cache: Option<IndexMap<Arc<str>, i32>>,
}

impl<'a> SsaRenamer<'a> {
    pub(crate) fn new(
        machine: &'a MachineMethod,
        graph: ControlFlowGraph,
        dominance: DominanceInfo,
        mem2_reg: Mem2RegResult,
        plan: IndexMap<BlockId, Arc<[PlannedOperation]>>,
        phi_placement: &IndexMap<Arc<str>, IndexSet<BlockId>>,
        tracked_variables: Option<IndexSet<Arc<str>>>,
    ) -> Self {
        let tracked_variables = tracked_variables.unwrap_or_default();
        let mut phis: IndexMap<BlockId, IndexMap<Arc<str>, MutableSsaOperation>> = graph
            .blocks()
            .iter()
            .map(|block| (*block, IndexMap::new()))
            .collect();
        let minimum_operation = plan
            .values()
            .flat_map(|operations| operations.iter())
            .map(|operation| operation.source.id.0)
            .min()
            .unwrap_or(0);
        let mut next_phi_operation = if minimum_operation <= 0 {
            minimum_operation - 1
        } else {
            -1
        };
        for (variable, blocks) in phi_placement {
            for block in blocks {
                let phi = MutableSsaOperation::new(
                    OperationId(next_phi_operation),
                    MachineOpcode::Phi,
                    EvidenceSet::empty(),
                    None,
                );
                next_phi_operation -= 1;
                phis.entry(*block)
                    .or_default()
                    .insert(variable.clone(), phi);
            }
        }
        Self {
            machine,
            graph,
            dominance,
            mem2_reg,
            plan,
            phis,
            tracked_variables,
            operations: IndexMap::new(),
            stacks: IndexMap::new(),
            versions: IndexMap::new(),
            values: khymics_core::FxIndexMap::default(),
            definitions: IndexMap::new(),
            constants: IndexMap::new(),
            machine_values: khymics_core::FxIndexMap::default(),
            visited: IndexSet::new(),
            float_encoded: None,
            landing_pads_cache: None,
            next_value: 0,
            defined_widths_cache: None,
        }
    }

    pub(crate) fn run(mut self) -> SsaBuildResult {
        self.initialize_seeds();
        if self.graph.reachable().contains(&self.graph.entry()) {
            let entry = self.graph.entry();
            self.visit(entry, true);
        }

        for block in self
            .graph
            .blocks()
            .iter()
            .copied()
            .filter(|block| !self.visited.contains(block))
            .collect::<Vec<_>>()
        {
            self.machine.diagnostics.warn(
                "SSA004",
                Arc::from(format!(
                    "不可达块 {} 采用局部保守 rename，不参与支配边界计算。",
                    block
                )),
                None,
            );
            self.visit(block, false);
        }

        self.complete_missing_phi_inputs();
        self.narrow_phi_widths();
        let source_operations = self.build_source_operation_map();
        let method = self.materialize_method();
        let uses = Self::build_uses(&method);
        SsaBuildResult::new(
            method,
            self.graph.clone(),
            self.dominance.clone(),
            self.mem2_reg.clone(),
            std::mem::take(&mut self.definitions),
            uses,
            std::mem::take(&mut self.constants),
            source_operations,
            std::mem::take(&mut self.machine_values),
        )
    }

    /// φ 的位宽取汇进它的那些定义里最宽的一个。φ 套 φ 按不动点从 0 往上收，只会变窄、不会比原宽更宽。
    fn narrow_phi_widths(&mut self) {
        let mut phis: IndexMap<SsaValueId, (BlockId, Arc<str>)> = IndexMap::new();
        for (block, block_phis) in &self.phis {
            for (variable, phi) in block_phis {
                if phi.outputs.len() == 1 {
                    phis.insert(phi.outputs[0], (*block, variable.clone()));
                }
            }
        }
        let mut widths: IndexMap<SsaValueId, i32> = phis.keys().map(|id| (*id, 0)).collect();
        let mut changed = true;
        while changed {
            changed = false;
            for (output, (block, variable)) in phis.clone() {
                let mut width = widths[&output];
                let phi_inputs: Vec<SsaValueId> = self.phis[&block][&variable]
                    .phi_inputs
                    .values()
                    .copied()
                    .collect();
                for input in phi_inputs {
                    let incoming = if let Some(nested) = widths.get(&input) {
                        *nested
                    } else if self
                        .definitions
                        .get(&input)
                        .is_some_and(|definition| definition.kind == SsaDefinitionKind::Undef)
                    {
                        0
                    } else {
                        self.values[&input].width
                    };
                    width = std::cmp::max(width, incoming);
                }

                if width != widths[&output] {
                    widths.insert(output, width);
                    changed = true;
                }
            }
        }

        for (output, width) in widths {
            if width > 0 && width < self.values[&output].width {
                self.values.get_mut(&output).unwrap().width = width;
            }
        }
    }

    #[allow(dead_code)]
    pub(crate) fn is_float_encoded(&mut self, value_id: ValueId) -> bool {
        if self.float_encoded.is_none() {
            let mut encoded: IndexSet<ValueId> = IndexSet::new();
            for operation in self
                .machine
                .blocks
                .values()
                .flat_map(|block| block.operations.iter())
            {
                if operation.attributes.contains_key("float-immediate") {
                    encoded.extend(operation.inputs.iter().copied());
                }
            }
            self.float_encoded = Some(encoded);
        }
        self.float_encoded.as_ref().unwrap().contains(&value_id)
    }

    /// LSDA 异常边指向的块：入口寄存器状态由 unwinder 决定。
    pub(crate) fn landing_pads(&mut self) -> &IndexSet<BlockId> {
        if self.landing_pads_cache.is_none() {
            let pads: IndexSet<BlockId> = self
                .machine
                .blocks
                .values()
                .flat_map(|block| block.successors.iter())
                .filter(|edge| edge.kind == ControlFlowEdgeKind::Exception)
                .filter_map(|edge| edge.target)
                .collect();
            self.landing_pads_cache = Some(pads);
        }
        self.landing_pads_cache.as_ref().unwrap()
    }

    fn initialize_seeds(&mut self) {
        let mut variables: IndexSet<Arc<str>> = IndexSet::new();
        for operation in self.plan.values().flat_map(|operations| operations.iter()) {
            for use_item in operation.uses.iter() {
                variables.insert(use_item.variable.clone());
            }
            for definition in operation.definitions.iter() {
                variables.insert(definition.variable.clone());
            }
        }
        // 按变量名分好组再种。每个常量立即数都是自己的变量，逐变量再扫一遍全部机器值是二次方。
        let mut seeds_by_variable: IndexMap<Arc<str>, Vec<khymics_core::ir::MachineValue>> =
            IndexMap::new();
        for value in self
            .machine
            .values
            .values()
            .filter(|value| value.kind != MachineValueKind::OperationResult)
        {
            let variable = SsaConstructionPlanner::variable_for_value(self.machine, value.id);
            seeds_by_variable
                .entry(variable)
                .or_default()
                .push(value.clone());
        }
        for group_key in seeds_by_variable.keys() {
            variables.insert(group_key.clone());
        }

        let mut ordered_variables: Vec<Arc<str>> = variables.into_iter().collect();
        ordered_variables.sort();
        // Seed data gathered first (float-encoding needs &mut self only for the cache).
        let float_encoded_ids: IndexSet<ValueId> = {
            let mut encoded: IndexSet<ValueId> = IndexSet::new();
            for operation in self
                .machine
                .blocks
                .values()
                .flat_map(|block| block.operations.iter())
            {
                if operation.attributes.contains_key("float-immediate") {
                    encoded.extend(operation.inputs.iter().copied());
                }
            }
            encoded
        };
        self.float_encoded = Some(float_encoded_ids.clone());
        for variable in ordered_variables {
            let mut seeds = seeds_by_variable
                .get(&variable)
                .cloned()
                .unwrap_or_default();
            seeds.sort_by_key(|value| value.id.0);
            let seed = seeds.first();
            let width = seed
                .map(|seed| seed.width)
                .unwrap_or_else(|| self.infer_width(&variable));
            let kind = match seed.map(|seed| seed.kind) {
                Some(MachineValueKind::Constant) => SsaDefinitionKind::Constant,
                Some(MachineValueKind::RegisterInput) => SsaDefinitionKind::Input,
                _ => SsaDefinitionKind::Undef,
            };
            let evidence = seed
                .and_then(|seed| seed.evidence.clone())
                .unwrap_or_else(EvidenceSet::empty);
            // `fmov s0, #2.5` 的立即数在寄存器里是浮点编码。当成整数种下去类型会撞成 Conflict。
            let constant = seed
                .and_then(|seed| seed.constant)
                .map(|bits| ConstantFoldingPass::mask(bits, width));
            let ty = match seed.map(|seed| seed.kind) {
                Some(MachineValueKind::Constant)
                    if seeds
                        .iter()
                        .any(|seed| float_encoded_ids.contains(&seed.id)) =>
                {
                    TypeConstraint::Float {
                        width: if width <= 32 { 32 } else { 64 },
                        evidence: evidence.clone(),
                    }
                }
                Some(MachineValueKind::Constant) => TypeConstraint::Integer {
                    width,
                    signedness: Signedness::Unknown,
                    evidence: evidence.clone(),
                    is_character: false,
                    is_zero_literal: constant == Some(0),
                },
                _ => TypeConstraint::Unknown {
                    evidence: evidence.clone(),
                },
            };
            let id = SsaValueId(self.next_value);
            self.next_value += 1;
            let mut value = SsaValue::new(id, width, ty, variable.clone(), 0, evidence);
            value.constant = constant;
            self.values.insert(id, value);
            self.versions.insert(variable.clone(), 0);
            self.stacks.insert(variable.clone(), vec![id]);
            self.definitions.insert(
                id,
                SsaDefinition {
                    value: id,
                    kind,
                    block: self.graph.entry(),
                    operation: None,
                    variable: variable.clone(),
                },
            );
            for machine_seed in seeds {
                self.machine_values.insert(machine_seed.id, id);
                if let Some(machine_bits) = machine_seed.constant {
                    self.constants.insert(
                        id,
                        ConstantFoldingPass::mask(machine_bits, machine_seed.width),
                    );
                }
            }
        }
    }
}
