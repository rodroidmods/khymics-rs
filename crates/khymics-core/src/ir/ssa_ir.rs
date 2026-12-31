//! Port of `Khymics.Decompiler/Ir/SsaIr.cs`.

use std::fmt;
use std::sync::Arc;

use indexmap::IndexMap;

use crate::FxIndexMap;

use crate::evidence::EvidenceSet;
use crate::model::{DiagnosticBag, MethodKey};

use super::machine_ir::{
    BlockId, ControlFlowEdge, MachineOpcode, MemoryId, MemoryRegion, OperandModifier, OperationId,
};
use super::type_constraints::TypeConstraint;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SsaValueId(pub i32);

impl fmt::Display for SsaValueId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "s{}", self.0)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PhiInput {
    pub predecessor: BlockId,
    pub value: SsaValueId,
}

impl PhiInput {
    pub fn new(predecessor: BlockId, value: SsaValueId) -> Self {
        Self { predecessor, value }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SsaValue {
    pub id: SsaValueId,
    pub width: i32,
    pub ty: TypeConstraint,
    pub variable: Arc<str>,
    pub version: i32,
    pub evidence: EvidenceSet,
    pub constant: Option<u64>,
    pub landing_pad_block: Option<BlockId>,
}

impl SsaValue {
    pub fn new(
        id: SsaValueId,
        width: i32,
        ty: TypeConstraint,
        variable: impl Into<Arc<str>>,
        version: i32,
        evidence: EvidenceSet,
    ) -> Self {
        Self {
            id,
            width,
            ty,
            variable: variable.into(),
            version,
            evidence,
            constant: None,
            landing_pad_block: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SsaOperation {
    pub source_operation: OperationId,
    pub opcode: MachineOpcode,
    pub inputs: Arc<[SsaValueId]>,
    pub outputs: Arc<[SsaValueId]>,
    pub phi_inputs: Arc<[PhiInput]>,
    pub memory_input: Option<MemoryId>,
    pub memory_output: Option<MemoryId>,
    pub evidence: EvidenceSet,
    pub attributes: Option<Arc<IndexMap<Arc<str>, Arc<str>>>>,
    /// Registers clobbered by this operation without producing a result. A call
    /// kills every caller-saved register but only the ABI return register
    /// carries a value; putting both in `outputs` would let stale post-call
    /// values propagate as "computed by this method". Kills participate in the
    /// SSA version stack but produce no assignment statement.
    pub kills: Arc<[SsaValueId]>,
    /// Virtual address of the source instruction (0 for Phi / synthetic ops).
    pub address: u64,
    /// Memory-region classification preserved from `MachineOperation`.
    pub memory_region: Option<MemoryRegion>,
    /// Structured shift / extension modifier preserved from `MachineOperation`.
    pub input_modifier: OperandModifier,
}

impl SsaOperation {
    pub fn new(
        source_operation: OperationId,
        opcode: MachineOpcode,
        inputs: impl Into<Arc<[SsaValueId]>>,
        outputs: impl Into<Arc<[SsaValueId]>>,
        phi_inputs: impl Into<Arc<[PhiInput]>>,
        memory_input: Option<MemoryId>,
        memory_output: Option<MemoryId>,
        evidence: EvidenceSet,
    ) -> Self {
        Self {
            source_operation,
            opcode,
            inputs: inputs.into(),
            outputs: outputs.into(),
            phi_inputs: phi_inputs.into(),
            memory_input,
            memory_output,
            evidence,
            attributes: None,
            kills: Arc::from(Vec::<SsaValueId>::new()),
            address: 0,
            memory_region: None,
            input_modifier: OperandModifier::none(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct SsaBlock {
    pub id: BlockId,
    pub operations: Arc<[SsaOperation]>,
    pub predecessors: Arc<[BlockId]>,
    pub successors: Arc<[BlockId]>,
    pub edges: Arc<[ControlFlowEdge]>,
}

impl SsaBlock {
    pub fn new(
        id: BlockId,
        operations: impl Into<Arc<[SsaOperation]>>,
        predecessors: impl Into<Arc<[BlockId]>>,
        successors: impl Into<Arc<[BlockId]>>,
    ) -> Self {
        Self {
            id,
            operations: operations.into(),
            predecessors: predecessors.into(),
            successors: successors.into(),
            edges: Arc::from(Vec::<ControlFlowEdge>::new()),
        }
    }
}

#[derive(Clone, Debug)]
pub struct SsaMethod {
    pub method: MethodKey,
    pub entry_block: BlockId,
    pub entry_address: Option<u64>,
    pub blocks: FxIndexMap<BlockId, SsaBlock>,
    pub values: FxIndexMap<SsaValueId, SsaValue>,
    pub diagnostics: DiagnosticBag,
    // TODO(port): `Analysis.BytePartitionedMemorySsa? PartitionedMemory` lives in
    // the Analysis layer and is attached by the pipeline stage; not part of Ir.
}

impl SsaMethod {
    pub fn new(method: MethodKey, entry_block: BlockId, entry_address: Option<u64>) -> Self {
        Self {
            method,
            entry_block,
            entry_address,
            blocks: FxIndexMap::default(),
            values: FxIndexMap::default(),
            diagnostics: DiagnosticBag::new(),
        }
    }

    pub fn add_block(&mut self, block: SsaBlock) {
        if self.blocks.insert(block.id, block).is_some() {
            panic!("duplicate SSA block id");
        }
    }

    pub fn add_value(&mut self, value: SsaValue) {
        if self.values.insert(value.id, value).is_some() {
            panic!("duplicate SSA value id");
        }
    }
}
