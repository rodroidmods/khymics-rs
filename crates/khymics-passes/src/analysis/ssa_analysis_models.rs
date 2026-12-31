//! Port of `Khymics.Decompiler/Analysis/SsaAnalysisModels.cs`.

use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    BlockId, MachineOpcode, MachineOperation, MemoryId, MemoryRegion, OperandModifier, OperationId,
    SsaMethod, SsaValueId, ValueId,
};

use super::control_flow_graph::ControlFlowGraph;
use super::dominance_analysis::DominanceInfo;
use super::stack_slot_analysis::Mem2RegResult;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SsaDefinitionKind {
    Input,
    Constant,
    Undef,
    Operation,
    Phi,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SsaDefinition {
    pub value: SsaValueId,
    pub kind: SsaDefinitionKind,
    pub block: BlockId,
    pub operation: Option<OperationId>,
    pub variable: Arc<str>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SsaUse {
    pub value: SsaValueId,
    pub block: BlockId,
    pub operation: OperationId,
    pub input_index: i32,
    pub is_phi: bool,
    pub phi_predecessor: Option<BlockId>,
}

#[derive(Debug)]
pub struct SsaBuildResult {
    pub method: SsaMethod,
    pub control_flow: ControlFlowGraph,
    pub dominance: DominanceInfo,
    pub mem2_reg: Mem2RegResult,
    pub definitions: IndexMap<SsaValueId, SsaDefinition>,
    pub uses: IndexMap<SsaValueId, Arc<[SsaUse]>>,
    pub constants: IndexMap<SsaValueId, u64>,
    pub source_operations: IndexMap<OperationId, MachineOperation>,
    pub machine_values: khymics_core::FxIndexMap<ValueId, SsaValueId>,
}

impl SsaBuildResult {
    pub(crate) fn new(
        method: SsaMethod,
        control_flow: ControlFlowGraph,
        dominance: DominanceInfo,
        mem2_reg: Mem2RegResult,
        definitions: IndexMap<SsaValueId, SsaDefinition>,
        uses: IndexMap<SsaValueId, Arc<[SsaUse]>>,
        constants: IndexMap<SsaValueId, u64>,
        source_operations: IndexMap<OperationId, MachineOperation>,
        machine_values: khymics_core::FxIndexMap<ValueId, SsaValueId>,
    ) -> Self {
        Self {
            method,
            control_flow,
            dominance,
            mem2_reg,
            definitions,
            uses,
            constants,
            source_operations,
            machine_values,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PlannedUse {
    pub(crate) variable: Arc<str>,
    pub(crate) direct_value: Option<ValueId>,
}

/// `IsKill`：这条“定义”只是把寄存器打成未定义（调用破坏 caller-saved），
/// 不承载结果，因此进 `SsaOperation.Kills` 而不是 Outputs。
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PlannedDefinition {
    pub(crate) variable: Arc<str>,
    pub(crate) machine_value: Option<ValueId>,
    pub(crate) is_kill: bool,
}

impl PlannedDefinition {
    #[allow(dead_code)]
    pub(crate) fn new(variable: impl Into<Arc<str>>, machine_value: Option<ValueId>) -> Self {
        Self {
            variable: variable.into(),
            machine_value,
            is_kill: false,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct PlannedOperation {
    #[allow(dead_code)]
    pub(crate) block: BlockId,
    pub(crate) source: MachineOperation,
    pub(crate) opcode: MachineOpcode,
    pub(crate) uses: Arc<[PlannedUse]>,
    pub(crate) definitions: Arc<[PlannedDefinition]>,
}

#[derive(Clone)]
pub(crate) struct MutableSsaOperation {
    pub(crate) source_operation: OperationId,
    pub(crate) opcode: MachineOpcode,
    pub(crate) inputs: Vec<SsaValueId>,
    pub(crate) outputs: Vec<SsaValueId>,
    pub(crate) kills: Vec<SsaValueId>,
    pub(crate) phi_inputs: IndexMap<BlockId, SsaValueId>,
    pub(crate) memory_input: Option<MemoryId>,
    pub(crate) memory_output: Option<MemoryId>,
    pub(crate) address: u64,
    pub(crate) memory_region: Option<MemoryRegion>,
    pub(crate) input_modifier: OperandModifier,
    pub(crate) evidence: EvidenceSet,
    pub(crate) attributes: IndexMap<Arc<str>, Arc<str>>,
}

impl MutableSsaOperation {
    pub(crate) fn new(
        source_operation: OperationId,
        opcode: MachineOpcode,
        evidence: EvidenceSet,
        attributes: Option<IndexMap<Arc<str>, Arc<str>>>,
    ) -> Self {
        Self {
            source_operation,
            opcode,
            inputs: Vec::new(),
            outputs: Vec::new(),
            kills: Vec::new(),
            phi_inputs: IndexMap::new(),
            memory_input: None,
            memory_output: None,
            address: 0,
            memory_region: None,
            input_modifier: OperandModifier::none(),
            evidence,
            attributes: attributes.unwrap_or_default(),
        }
    }
}
