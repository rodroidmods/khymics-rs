//! Port of `Khymics.Decompiler/Ir/MachineIr.cs`.

use std::fmt;
use std::sync::Arc;

use indexmap::IndexMap;

use crate::FxIndexMap;

use crate::evidence::EvidenceSet;
use crate::model::{DiagnosticBag, MethodKey, TargetAbi};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ValueId(pub i32);

impl fmt::Display for ValueId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "v{}", self.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OperationId(pub i32);

impl fmt::Display for OperationId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "op{}", self.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BlockId(pub i32);

impl fmt::Display for BlockId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "b{}", self.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MemoryId(pub i32);

impl fmt::Display for MemoryId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "m{}", self.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MachineValueKind {
    Constant,
    RegisterInput,
    OperationResult,
    Undef,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MachineValue {
    pub id: ValueId,
    pub width: i32,
    pub kind: MachineValueKind,
    pub constant: Option<u64>,
    pub register: Option<Arc<str>>,
    pub definition: Option<OperationId>,
    pub reason: Option<Arc<str>>,
    pub evidence: Option<EvidenceSet>,
}

impl MachineValue {
    pub fn new(id: ValueId, width: i32, kind: MachineValueKind) -> Self {
        Self {
            id,
            width,
            kind,
            constant: None,
            register: None,
            definition: None,
            reason: None,
            evidence: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MachineOpcode {
    Nop,
    Copy,
    Add,
    Subtract,
    Multiply,
    SignedDivide,
    UnsignedDivide,
    And,
    Or,
    Xor,
    ShiftLeft,
    LogicalShiftRight,
    ArithmeticShiftRight,
    SignExtend,
    ZeroExtend,
    Truncate,
    BitCast,
    Piece,
    Subpiece,
    FloatAdd,
    FloatSubtract,
    FloatNegate,
    FloatMultiply,
    FloatDivide,
    FloatCompare,
    FloatConvert,
    Compare,
    Select,
    Address,
    Load,
    Store,
    Call,
    TailCall,
    Return,
    Branch,
    ConditionalBranch,
    IndirectBranch,
    Phi,
    Opaque,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OperandShiftKind {
    #[default]
    None = 0,
    Lsl,
    Lsr,
    Asr,
    Ror,
    Sxtb,
    Sxth,
    Sxtw,
    Sxtx,
    Uxtb,
    Uxth,
    Uxtw,
    Uxtx,
}

/// Structured source-register shift / sign-extension modifier (`lsl #3`,
/// `sxtw #2`). Attached to `MachineOperation` and `SsaOperation` so downstream
/// passes do not have to parse raw assembly `operand-text`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct OperandModifier {
    pub kind: OperandShiftKind,
    pub amount: i32,
}

impl OperandModifier {
    pub fn none() -> Self {
        Self {
            kind: OperandShiftKind::None,
            amount: 0,
        }
    }

    pub fn is_none(&self) -> bool {
        self.kind == OperandShiftKind::None
            || (self.kind == OperandShiftKind::Lsl && self.amount == 0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MemoryRegion {
    Stack,
    ObjectField,
    StaticField,
    Global,
    UnknownHeap,
}

impl MemoryRegion {
    /// C# enum `ToString()` spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            MemoryRegion::Stack => "Stack",
            MemoryRegion::ObjectField => "ObjectField",
            MemoryRegion::StaticField => "StaticField",
            MemoryRegion::Global => "Global",
            MemoryRegion::UnknownHeap => "UnknownHeap",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MachineOperation {
    pub id: OperationId,
    pub address: u64,
    pub instruction_size: i32,
    pub mnemonic: Arc<str>,
    pub opcode: MachineOpcode,
    pub inputs: Arc<[ValueId]>,
    pub outputs: Arc<[ValueId]>,
    pub memory_input: Option<MemoryId>,
    pub memory_output: Option<MemoryId>,
    pub memory_region: Option<MemoryRegion>,
    pub attributes: Arc<IndexMap<Arc<str>, Arc<str>>>,
    pub evidence: EvidenceSet,
    /// Structured shift / extension modifier on the second source register.
    pub input_modifier: OperandModifier,
}

impl MachineOperation {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        id: OperationId,
        address: u64,
        instruction_size: i32,
        mnemonic: impl Into<Arc<str>>,
        opcode: MachineOpcode,
        inputs: impl Into<Arc<[ValueId]>>,
        outputs: impl Into<Arc<[ValueId]>>,
        memory_input: Option<MemoryId>,
        memory_output: Option<MemoryId>,
        memory_region: Option<MemoryRegion>,
        attributes: impl Into<Arc<IndexMap<Arc<str>, Arc<str>>>>,
        evidence: EvidenceSet,
    ) -> Self {
        Self {
            id,
            address,
            instruction_size,
            mnemonic: mnemonic.into(),
            opcode,
            inputs: inputs.into(),
            outputs: outputs.into(),
            memory_input,
            memory_output,
            memory_region,
            attributes: attributes.into(),
            evidence,
            input_modifier: OperandModifier::none(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn create(
        id: OperationId,
        address: u64,
        instruction_size: i32,
        mnemonic: impl Into<Arc<str>>,
        opcode: MachineOpcode,
        inputs: Option<Vec<ValueId>>,
        outputs: Option<Vec<ValueId>>,
        memory_input: Option<MemoryId>,
        memory_output: Option<MemoryId>,
        memory_region: Option<MemoryRegion>,
        attributes: Option<Vec<(Arc<str>, Arc<str>)>>,
        evidence: Option<EvidenceSet>,
        input_modifier: OperandModifier,
    ) -> Self {
        let mut operation = Self::new(
            id,
            address,
            instruction_size,
            mnemonic,
            opcode,
            inputs.unwrap_or_default(),
            outputs.unwrap_or_default(),
            memory_input,
            memory_output,
            memory_region,
            Arc::new(
                attributes
                    .map(|items| items.into_iter().collect::<IndexMap<Arc<str>, Arc<str>>>())
                    .unwrap_or_default(),
            ),
            evidence.unwrap_or_else(EvidenceSet::empty),
        );
        operation.input_modifier = input_modifier;
        operation
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ControlFlowEdgeKind {
    FallThrough,
    True,
    False,
    Direct,
    Indirect,
    Exception,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ControlFlowEdge {
    pub source: BlockId,
    pub target: Option<BlockId>,
    pub kind: ControlFlowEdgeKind,
    pub native_target: Option<u64>,
    pub is_cleanup_only: Option<bool>,
    pub exception_action_offset: Option<u64>,
}

impl ControlFlowEdge {
    pub fn new(source: BlockId, target: Option<BlockId>, kind: ControlFlowEdgeKind) -> Self {
        Self {
            source,
            target,
            kind,
            native_target: None,
            is_cleanup_only: None,
            exception_action_offset: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct MachineBasicBlock {
    pub id: BlockId,
    pub start_address: u64,
    pub operations: Vec<MachineOperation>,
    pub successors: Vec<ControlFlowEdge>,
}

impl MachineBasicBlock {
    pub fn new(id: BlockId, start_address: u64) -> Self {
        Self {
            id,
            start_address,
            operations: Vec::new(),
            successors: Vec::new(),
        }
    }

    pub fn add(&mut self, operation: MachineOperation) {
        self.operations.push(operation);
    }

    pub fn add_edge(&mut self, edge: ControlFlowEdge) {
        if edge.source != self.id {
            panic!("控制流边的源块不匹配。");
        }

        self.successors.push(edge);
    }
}

#[derive(Debug)]
pub struct MachineMethod {
    pub method: MethodKey,
    pub entry_address: u64,
    pub abi: TargetAbi,
    pub entry_block: BlockId,
    pub blocks: FxIndexMap<BlockId, MachineBasicBlock>,
    pub values: FxIndexMap<ValueId, MachineValue>,
    pub diagnostics: DiagnosticBag,
    pub decoded_instruction_count: i32,
    /// Frame-slot promotions the replacement plan could not perform (instruction
    /// identities): these accesses have to stay in memory.
    pub unpromotable_sites: Vec<u64>,
    /// Every frame-slot promotion that did not take effect (the impossible ones
    /// and their group): the machine code still performs those accesses.
    pub unapplied_promotion_sites: Vec<u64>,
}

impl MachineMethod {
    pub fn new(method: MethodKey, entry_address: u64, abi: TargetAbi) -> Self {
        Self {
            method,
            entry_address,
            abi,
            entry_block: BlockId(0),
            blocks: FxIndexMap::default(),
            values: FxIndexMap::default(),
            diagnostics: DiagnosticBag::new(),
            decoded_instruction_count: 0,
            unpromotable_sites: Vec::new(),
            unapplied_promotion_sites: Vec::new(),
        }
    }

    pub fn accounted_instruction_count(&self) -> i32 {
        self.blocks
            .values()
            .map(|block| block.operations.len() as i32)
            .sum()
    }

    pub fn has_silent_instruction_loss(&self) -> bool {
        self.decoded_instruction_count != self.accounted_instruction_count()
    }

    pub fn add_block(&mut self, block: MachineBasicBlock) {
        if self.blocks.insert(block.id, block).is_some() {
            panic!("duplicate block id");
        }
    }

    pub fn add_value(&mut self, value: MachineValue) {
        if self.values.insert(value.id, value).is_some() {
            panic!("duplicate value id");
        }
    }

    /// When the same live-in register is read first with a narrow view
    /// (`cbz w0` / `str s0`) and later with a wide view (`ldr x1, [x0, #16]` /
    /// `str q0`) in one basic block, widen the `RegisterInput` value to the
    /// widest in-block read.
    pub fn widen_register_input(&mut self, id: ValueId, width: i32) {
        if let Some(existing) = self.values.get_mut(&id) {
            if existing.kind == MachineValueKind::RegisterInput && width > existing.width {
                existing.width = width;
            }
        }
    }
}
