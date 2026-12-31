//! Port of `Khymics.Decompiler/Analysis/SsaPassInfrastructure.cs`.
//!
//! `SsaPassManager::standard()` (the default pass list) is added in
//! `ssa_passes.rs` once the pass types exist.

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    BlockId, MachineOpcode, MachineOperation, PhiInput, Signedness, SsaBlock, SsaMethod,
    SsaOperation, SsaValue, SsaValueId, TypeConstraint, TypeConstraintShape,
};

use super::control_flow_graph::ControlFlowGraph;
use super::dominance_analysis::{DominanceAnalysis, DominanceInfo};
use super::ssa_analysis_models::SsaBuildResult;

pub trait SsaPass {
    fn name(&self) -> &str;
    fn run(&self, context: &mut SsaPassContext) -> bool;
}

#[derive(Clone, Debug)]
pub struct SsaPassRunReport {
    pub iterations: i32,
    pub converged: bool,
    pub changed_passes: Arc<[Arc<str>]>,
}

pub struct SsaPassContext {
    method: SsaMethod,
    constants: IndexMap<SsaValueId, u64>,
    source_operations: IndexMap<OperationId, MachineOperation>,
    control_flow: ControlFlowGraph,
    dominance: DominanceInfo,
}

use khymics_core::ir::OperationId;

impl SsaPassContext {
    pub fn new(
        method: SsaMethod,
        constants: Option<&IndexMap<SsaValueId, u64>>,
        source_operations: Option<&IndexMap<OperationId, MachineOperation>>,
    ) -> Self {
        let mut constants_map: IndexMap<SsaValueId, u64> = method
            .values
            .values()
            .filter_map(|value| value.constant.map(|constant| (value.id, constant)))
            .collect();
        if let Some(constants) = constants {
            for (key, value) in constants {
                constants_map.insert(*key, *value);
            }
        }
        let source_operations = source_operations.cloned().unwrap_or_default();
        let (control_flow, dominance) = {
            let control_flow = ControlFlowGraph::from_ssa(&method);
            let dominance = DominanceAnalysis::compute(control_flow.clone());
            (control_flow, dominance)
        };
        Self {
            method,
            constants: constants_map,
            source_operations,
            control_flow,
            dominance,
        }
    }

    pub fn method(&self) -> &SsaMethod {
        &self.method
    }

    pub fn constants(&self) -> &IndexMap<SsaValueId, u64> {
        &self.constants
    }

    pub fn constants_mut(&mut self) -> &mut IndexMap<SsaValueId, u64> {
        &mut self.constants
    }

    pub fn source_operations(&self) -> &IndexMap<OperationId, MachineOperation> {
        &self.source_operations
    }

    pub fn control_flow(&self) -> &ControlFlowGraph {
        &self.control_flow
    }

    pub fn dominance(&self) -> &DominanceInfo {
        &self.dominance
    }

    pub fn from_build(build: SsaBuildResult) -> Self {
        let constants = build.constants;
        let source_operations = build.source_operations;
        let method = build.method;
        let (control_flow, dominance) = {
            let control_flow = ControlFlowGraph::from_ssa(&method);
            let dominance = DominanceAnalysis::compute(control_flow.clone());
            (control_flow, dominance)
        };
        Self {
            method,
            constants,
            source_operations,
            control_flow,
            dominance,
        }
    }

    pub fn replace_uses(&mut self, replacements: &IndexMap<SsaValueId, SsaValueId>) -> bool {
        if replacements.is_empty() {
            return false;
        }

        fn resolve(
            mut value: SsaValueId,
            replacements: &IndexMap<SsaValueId, SsaValueId>,
        ) -> SsaValueId {
            let mut seen: HashSet<SsaValueId> = HashSet::new();
            while let Some(next) = replacements.get(&value).copied() {
                if !seen.insert(value) {
                    break;
                }
                value = next;
            }
            value
        }

        let changed = std::cell::Cell::new(false);
        self.rewrite_operations(&|_, operation| {
            // 墓碑上记的输入值号（写 sp 的死指令，见 Retire）跟着一起换，否则记录指向已被替换掉的值。
            if operation.opcode == MachineOpcode::Nop
                && let Some(retired) = operation.attributes.as_deref()
                && let Some(recorded) = retired
                    .get(Self::RETIRED_INPUTS)
                    .filter(|recorded| !recorded.is_empty())
            {
                let resolved = recorded
                    .split(',')
                    .map(|text| match text.trim().parse::<i32>() {
                        Ok(id) => resolve(SsaValueId(id), replacements).0.to_string(),
                        Err(_) => text.to_string(),
                    })
                    .collect::<Vec<_>>()
                    .join(",");
                if resolved == recorded.as_ref() {
                    operation.clone()
                } else {
                    let mut updated = operation.clone();
                    let mut attributes = updated.attributes.as_deref().cloned().unwrap_or_default();
                    attributes.insert(
                        Arc::from(Self::RETIRED_INPUTS),
                        Arc::from(resolved.as_str()),
                    );
                    updated.attributes = Some(Arc::new(attributes));
                    updated
                }
            } else {
                let inputs: Vec<SsaValueId> = operation
                    .inputs
                    .iter()
                    .map(|input| resolve(*input, replacements))
                    .collect();
                let phi_inputs: Vec<PhiInput> = operation
                    .phi_inputs
                    .iter()
                    .map(|input| PhiInput {
                        predecessor: input.predecessor,
                        value: resolve(input.value, replacements),
                    })
                    .collect();
                if inputs.as_slice() == operation.inputs.as_ref()
                    && phi_inputs.as_slice() == operation.phi_inputs.as_ref()
                {
                    operation.clone()
                } else {
                    changed.set(true);
                    let has_phi_change = phi_inputs.as_slice() != operation.phi_inputs.as_ref();
                    let _ = has_phi_change;
                    let mut updated = operation.clone();
                    updated.inputs = Arc::from(inputs);
                    updated.phi_inputs = Arc::from(phi_inputs);
                    updated
                }
            }
        });
        changed.get()
    }

    pub fn rewrite_operations(
        &mut self,
        transform: &dyn Fn(BlockId, &SsaOperation) -> SsaOperation,
    ) {
        let blocks: khymics_core::FxIndexMap<BlockId, SsaBlock> = self
            .method
            .blocks
            .values()
            .map(|block| {
                let operations: Vec<SsaOperation> = block
                    .operations
                    .iter()
                    .map(|operation| transform(block.id, operation))
                    .collect();
                let mut updated = block.clone();
                updated.operations = Arc::from(operations);
                (block.id, updated)
            })
            .collect();
        let values = std::mem::take(&mut self.method.values);
        self.rebuild(blocks, values);
    }

    /// Rewrite with precomputed replacements aligned with `blocks.values()`
    /// operation order. Snapshot semantics match C#: `RewriteOperations`
    /// enumerates the pre-rebuild method, so transforms must be computed
    /// against the snapshot before the `&mut self` rewrite.
    pub fn rewrite_operations_in_order(&mut self, transformed: Vec<SsaOperation>) {
        let index = std::cell::Cell::new(0usize);
        self.rewrite_operations(&|_, operation| {
            let i = index.get();
            index.set(i + 1);
            transformed
                .get(i)
                .filter(|candidate| candidate.source_operation == operation.source_operation)
                .cloned()
                .unwrap_or_else(|| operation.clone())
        });
    }

    pub fn update_types(&mut self, types: &IndexMap<SsaValueId, TypeConstraint>) -> bool {
        let mut changed = false;
        let mut values = std::mem::take(&mut self.method.values);
        for (id, ty) in types {
            if let Some(value) = values.get_mut(id)
                && !TypeConstraintShape::same(Some(&value.ty), Some(ty))
            {
                value.ty = ty.clone();
                changed = true;
            }
        }

        if changed {
            let blocks = std::mem::take(&mut self.method.blocks);
            self.rebuild(blocks, values);
        } else {
            self.method.values = values;
        }

        changed
    }

    pub fn update_constants(&mut self, constants: &IndexMap<SsaValueId, u64>) -> bool {
        let mut changed = false;
        let mut values = std::mem::take(&mut self.method.values);
        for (id, constant) in constants {
            let Some(value) = values.get_mut(id) else {
                continue;
            };

            let masked = if value.width > 0 && value.width < 64 {
                constant & ((1u64 << value.width) - 1)
            } else {
                *constant
            };
            if self.constants.get(id) == Some(&masked) && value.constant == Some(masked) {
                continue;
            }

            self.constants.insert(*id, masked);
            value.constant = Some(masked);
            changed = true;
        }

        if changed {
            let blocks = std::mem::take(&mut self.method.blocks);
            self.rebuild(blocks, values);
        } else {
            self.method.values = values;
        }

        changed
    }

    /// 添几个常量值，和重命名时种下的常量同形：版本 0（入口处定义）、整数型、带 `SsaValue.Constant`。一次重建。
    pub fn add_constants(&mut self, constants: &[(u64, i32, EvidenceSet)]) -> Arc<[SsaValueId]> {
        let mut values = std::mem::take(&mut self.method.values);
        let mut next = values
            .keys()
            .map(|id| id.0)
            .max()
            .map(|max| max + 1)
            .unwrap_or(0);
        let mut ids: Vec<SsaValueId> = Vec::new();
        for (constant, width, evidence) in constants {
            let id = SsaValueId(next);
            next += 1;
            let masked = if *width > 0 && *width < 64 {
                constant & ((1u64 << width) - 1)
            } else {
                *constant
            };
            values.insert(
                id,
                SsaValue {
                    id,
                    width: *width,
                    ty: TypeConstraint::Integer {
                        width: *width,
                        signedness: Signedness::Unknown,
                        evidence: evidence.clone(),
                        is_character: false,
                        is_zero_literal: masked == 0,
                    },
                    variable: Arc::from(format!("const:{}", id.0)),
                    version: 0,
                    evidence: evidence.clone(),
                    constant: Some(masked),
                    landing_pad_block: None,
                },
            );
            self.constants.insert(id, masked);
            ids.push(id);
        }

        if !ids.is_empty() {
            let blocks = std::mem::take(&mut self.method.blocks);
            self.rebuild(blocks, values);
        } else {
            self.method.values = values;
        }

        Arc::from(ids)
    }

    pub fn definition_blocks(&self) -> IndexMap<SsaValueId, BlockId> {
        let mut result: IndexMap<SsaValueId, BlockId> = self
            .method
            .values
            .values()
            .filter(|value| value.version == 0 || self.constants.contains_key(&value.id))
            .map(|value| (value.id, self.method.entry_block))
            .collect();
        for value in self.method.values.values() {
            if let Some(lp_block) = value.landing_pad_block {
                result.insert(value.id, lp_block);
            }
        }

        for block in self.method.blocks.values() {
            for operation in block.operations.iter() {
                for output in operation.outputs.iter() {
                    result.insert(*output, block.id);
                }
                for kill in operation.kills.iter() {
                    result.insert(*kill, block.id);
                }
            }
        }

        result
    }

    pub fn source_of(&self, operation: &SsaOperation) -> Option<&MachineOperation> {
        self.source_operations.get(&operation.source_operation)
    }

    pub fn tombstone(operation: &SsaOperation) -> SsaOperation {
        let mut tombstoned = operation.clone();
        tombstoned.opcode = MachineOpcode::Nop;
        tombstoned.inputs = Arc::from(Vec::<SsaValueId>::new());
        tombstoned.outputs = Arc::from(Vec::<SsaValueId>::new());
        tombstoned.kills = Arc::from(Vec::<SsaValueId>::new());
        tombstoned.phi_inputs = Arc::from(Vec::<PhiInput>::new());
        tombstoned.memory_input = None;
        tombstoned.memory_output = None;
        tombstoned
    }

    pub fn folded_constant(operation: &SsaOperation) -> SsaOperation {
        let mut folded = Self::tombstone(operation);
        folded.outputs = operation.outputs.clone();
        folded
    }

    /// 墓碑上留下的记录：这条被删掉的指令原来的运算、输入值号、输出值号（见 `Retire`）。
    pub const RETIRED_OPCODE: &str = "retired.opcode";
    pub const RETIRED_INPUTS: &str = "retired.inputs";
    pub const RETIRED_OUTPUT: &str = "retired.output";

    /// 删掉一条指令。写 sp 的指令在数据流上常常是死的，但「栈指针从这里起是这颗值」是机器事实：
    /// 墓碑上留一条记录（原运算、输入、输出的值号），其余指令照旧只留空墓碑。
    pub fn retire(&self, operation: &SsaOperation) -> SsaOperation {
        let dead = Self::tombstone(operation);
        if matches!(operation.opcode, MachineOpcode::Nop | MachineOpcode::Phi)
            || operation.outputs.len() != 1
            || self
                .method
                .values
                .get(&operation.outputs[0])
                .is_none_or(|output| output.variable.as_ref() != "sp")
        {
            return dead;
        }

        let mut retired = dead;
        let mut attributes = operation.attributes.as_deref().cloned().unwrap_or_default();
        attributes.insert(
            Arc::from(Self::RETIRED_OPCODE),
            Arc::from(format!("{:?}", operation.opcode)),
        );
        attributes.insert(
            Arc::from(Self::RETIRED_INPUTS),
            Arc::from(
                operation
                    .inputs
                    .iter()
                    .map(|input| input.0.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
                    .as_str(),
            ),
        );
        attributes.insert(
            Arc::from(Self::RETIRED_OUTPUT),
            Arc::from(operation.outputs[0].0.to_string().as_str()),
        );
        retired.attributes = Some(Arc::new(attributes));
        retired
    }

    fn rebuild(
        &mut self,
        mut blocks: khymics_core::FxIndexMap<BlockId, SsaBlock>,
        mut values: khymics_core::FxIndexMap<SsaValueId, SsaValue>,
    ) {
        values.sort_by_key(|_, value| value.id.0);
        blocks.sort_by_key(|_, block| block.id.0);
        self.method.values = values;
        self.method.blocks = blocks;
    }
}

pub struct SsaPassManager {
    passes: Vec<Box<dyn SsaPass>>,
}

impl SsaPassManager {
    pub fn with_passes(passes: Vec<Box<dyn SsaPass>>) -> Self {
        Self { passes }
    }

    pub fn passes(&self) -> &[Box<dyn SsaPass>] {
        &self.passes
    }

    pub fn standard() -> Self {
        Self::with_passes(vec![
            Box::new(super::piece_and_type_passes::PieceSubpieceSimplificationPass),
            Box::new(super::algebraic_simplification::AlgebraicSimplificationPass),
            Box::new(super::constant_folding::ConstantFoldingPass),
            Box::new(super::optimistic_phi_constant::OptimisticPhiConstantPass),
            Box::new(super::copy_propagation::CopyPropagationPass),
            Box::new(super::edge_zero_phi_input::EdgeZeroPhiInputPass),
            Box::new(super::cse_and_dead_code_passes::CommonSubexpressionEliminationPass),
            Box::new(super::cse_and_dead_code_passes::DeadCodeEliminationPass),
            Box::new(super::type_constraint_propagation::TypeConstraintPropagationPass),
        ])
    }

    pub fn run_to_fixed_point(
        &self,
        context: &mut SsaPassContext,
        max_iterations: i32,
    ) -> SsaPassRunReport {
        if max_iterations <= 0 {
            panic!("maxIterations must be positive");
        }

        let mut changed_passes: Vec<Arc<str>> = Vec::new();
        for iteration in 1..=max_iterations {
            let mut changed = false;
            for pass in &self.passes {
                if !pass.run(context) {
                    continue;
                }

                changed = true;
                changed_passes.push(Arc::from(pass.name()));
            }

            if !changed {
                return SsaPassRunReport {
                    iterations: iteration,
                    converged: true,
                    changed_passes: Arc::from(changed_passes),
                };
            }
        }

        context.method().diagnostics.warn(
            "PASS001",
            Arc::from(format!(
                "SSA pass 在 {} 轮后仍未达到固定点。",
                max_iterations
            )),
            None,
        );
        SsaPassRunReport {
            iterations: max_iterations,
            converged: false,
            changed_passes: Arc::from(changed_passes),
        }
    }
}

// The default manager (C# ctor with no args) is `SsaPassManager::standard()`,
// implemented in ssa_passes.rs where the pass types live.
#[allow(dead_code)]
fn _indexset_marker(_: &IndexSet<SsaValueId>) {}
