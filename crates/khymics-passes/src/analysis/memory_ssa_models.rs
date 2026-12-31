//! Port of `Khymics.Decompiler/Analysis/MemorySsaModels.cs`.

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{BlockId, MachineOperation, MemoryId, MemoryRegion, OperationId};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemorySsaDefinitionKind {
    Initial,
    Phi,
    Write,
    Clobber,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MemorySsaValue {
    pub id: MemoryId,
    pub region: MemoryRegion,
    pub version: i32,
    pub definition_kind: MemorySsaDefinitionKind,
    pub definition_block: BlockId,
    pub definition_operation: Option<OperationId>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MemoryPhiInput {
    pub predecessor: BlockId,
    pub value: MemoryId,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryPhi {
    pub block: BlockId,
    pub region: MemoryRegion,
    pub output: MemoryId,
    pub inputs: Arc<[MemoryPhiInput]>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemoryAccessKind {
    Read,
    Write,
    ReadWrite,
    Clobber,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MemoryAccess {
    pub block: BlockId,
    pub operation: OperationId,
    pub region: MemoryRegion,
    pub kind: MemoryAccessKind,
    pub input: MemoryId,
    pub output: Option<MemoryId>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CallMemoryEffect {
    pub reads: IndexSet<MemoryRegion>,
    pub writes: IndexSet<MemoryRegion>,
    pub is_known: bool,
}

impl CallMemoryEffect {
    pub fn pure() -> Self {
        Self {
            reads: IndexSet::new(),
            writes: IndexSet::new(),
            is_known: true,
        }
    }

    pub fn unknown() -> Self {
        Self {
            reads: Self::all_regions(),
            writes: Self::all_regions(),
            is_known: false,
        }
    }

    fn all_regions() -> IndexSet<MemoryRegion> {
        [
            MemoryRegion::Stack,
            MemoryRegion::ObjectField,
            MemoryRegion::StaticField,
            MemoryRegion::Global,
            MemoryRegion::UnknownHeap,
        ]
        .into_iter()
        .collect()
    }
}

#[derive(Clone, Debug)]
pub struct MemorySsaResult {
    pub values: khymics_core::FxIndexMap<MemoryId, MemorySsaValue>,
    pub phis: IndexMap<BlockId, Arc<[MemoryPhi]>>,
    pub accesses: IndexMap<BlockId, Arc<[MemoryAccess]>>,
}

impl MemorySsaResult {
    pub(crate) fn new(
        values: khymics_core::FxIndexMap<MemoryId, MemorySsaValue>,
        phis: IndexMap<BlockId, Arc<[MemoryPhi]>>,
        accesses: IndexMap<BlockId, Arc<[MemoryAccess]>>,
    ) -> Self {
        Self {
            values,
            phis,
            accesses,
        }
    }
}

pub(crate) struct MutableMemoryPhi {
    pub(crate) region: MemoryRegion,
    pub(crate) output: MemoryId,
    pub(crate) inputs: IndexMap<BlockId, MemoryId>,
}

impl MutableMemoryPhi {
    pub(crate) fn new(region: MemoryRegion) -> Self {
        Self {
            region,
            output: MemoryId(0),
            inputs: IndexMap::new(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OperationMemoryEffect {
    pub reads: IndexSet<MemoryRegion>,
    pub writes: IndexSet<MemoryRegion>,
    pub is_clobber: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct ClassifiedMemoryOperation {
    pub(crate) operation: MachineOperation,
    pub(crate) effect: OperationMemoryEffect,
}
