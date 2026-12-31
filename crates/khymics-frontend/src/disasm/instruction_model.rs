//! Port of `Khymics.Decompiler/Disassembly/InstructionModel.cs`.
//!
//! `IInstructionDecoder` and the value types the whole disassembly layer passes
//! around. C# `record`s become plain `#[derive(Clone)]` structs; `with { ... }`
//! becomes Rust struct-update syntax at the call sites.

use indexmap::IndexMap;
use khymics_core::ir::OperandShiftKind;

/// `IInstructionDecoder`.
pub trait IInstructionDecoder {
    fn decode(
        &self,
        code: &[u8],
        start_address: u64,
        max_instructions: i32,
    ) -> InstructionDecodeResult;
}

/// `enum DecoderDiagnosticSeverity`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DecoderDiagnosticSeverity {
    Info,
    Warning,
    Error,
}

/// `sealed record DecoderDiagnostic`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecoderDiagnostic {
    pub code: String,
    pub severity: DecoderDiagnosticSeverity,
    pub message: String,
    pub address: Option<u64>,
}

impl DecoderDiagnostic {
    pub fn new(
        code: impl Into<String>,
        severity: DecoderDiagnosticSeverity,
        message: impl Into<String>,
    ) -> Self {
        Self {
            code: code.into(),
            severity,
            message: message.into(),
            address: None,
        }
    }

    pub fn with_address(mut self, address: u64) -> Self {
        self.address = Some(address);
        self
    }
}

/// `sealed record InstructionDecodeResult`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstructionDecodeResult {
    pub instructions: Vec<DecodedInstruction>,
    pub diagnostics: Vec<DecoderDiagnostic>,
}

impl InstructionDecodeResult {
    pub fn new(instructions: Vec<DecodedInstruction>, diagnostics: Vec<DecoderDiagnostic>) -> Self {
        Self {
            instructions,
            diagnostics,
        }
    }

    /// C# `Success => Diagnostics.All(item => item.Severity != Error)`.
    pub fn success(&self) -> bool {
        self.diagnostics
            .iter()
            .all(|item| item.severity != DecoderDiagnosticSeverity::Error)
    }

    /// C# `InstructionDecodeResult.Empty`.
    pub fn empty() -> Self {
        Self::new(Vec::new(), Vec::new())
    }
}

impl Default for InstructionDecodeResult {
    fn default() -> Self {
        Self::empty()
    }
}

/// `enum RegisterClass`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RegisterClass {
    GeneralPurpose,
    StackPointer,
    Zero,
    Vector,
    Flags,
    System,
    Unknown,
}

/// `sealed record Register`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Register {
    pub name: String,
    pub width: i32,
    pub class: RegisterClass,
    pub index: i32,
    pub element_index: Option<i32>,
    pub element_width: i32,
    pub element_count: i32,
}

impl Register {
    /// C# primary constructor: `Index = -1, ElementIndex = null, ElementWidth = 0, ElementCount = 0`.
    pub fn new(name: impl Into<String>, width: i32, class: RegisterClass) -> Self {
        Self {
            name: name.into(),
            width,
            class,
            index: -1,
            element_index: None,
            element_width: 0,
            element_count: 0,
        }
    }

    /// Full constructor.
    #[allow(clippy::too_many_arguments)]
    pub fn full(
        name: impl Into<String>,
        width: i32,
        class: RegisterClass,
        index: i32,
        element_index: Option<i32>,
        element_width: i32,
        element_count: i32,
    ) -> Self {
        Self {
            name: name.into(),
            width,
            class,
            index,
            element_index,
            element_width,
            element_count,
        }
    }

    /// C# `CanonicalName`.
    pub fn canonical_name(&self) -> String {
        match self.class {
            RegisterClass::GeneralPurpose if self.index >= 0 => format!("x{}", self.index),
            RegisterClass::Vector if self.index >= 0 => format!("v{}", self.index),
            RegisterClass::StackPointer => "sp".to_string(),
            RegisterClass::Zero => "xzr".to_string(),
            _ => self.name.to_lowercase(),
        }
    }

    /// C# `IsZero`.
    pub fn is_zero(&self) -> bool {
        self.class == RegisterClass::Zero
    }
}

/// `enum ConditionCode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ConditionCode {
    None,
    Eq,
    Ne,
    Cs,
    Cc,
    Mi,
    Pl,
    Vs,
    Vc,
    Hi,
    Ls,
    Ge,
    Lt,
    Gt,
    Le,
    Al,
    Nv,
}

impl ConditionCode {
    /// C# `condition.ToString().ToLowerInvariant()`.
    pub fn as_str(self) -> &'static str {
        match self {
            ConditionCode::None => "none",
            ConditionCode::Eq => "eq",
            ConditionCode::Ne => "ne",
            ConditionCode::Cs => "cs",
            ConditionCode::Cc => "cc",
            ConditionCode::Mi => "mi",
            ConditionCode::Pl => "pl",
            ConditionCode::Vs => "vs",
            ConditionCode::Vc => "vc",
            ConditionCode::Hi => "hi",
            ConditionCode::Ls => "ls",
            ConditionCode::Ge => "ge",
            ConditionCode::Lt => "lt",
            ConditionCode::Gt => "gt",
            ConditionCode::Le => "le",
            ConditionCode::Al => "al",
            ConditionCode::Nv => "nv",
        }
    }
}

/// `enum OperandKind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OperandKind {
    Register,
    Immediate,
    Memory,
    Condition,
    RegisterList,
    Other,
}

/// `sealed record MemoryOperand`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MemoryOperand {
    pub base: Option<Register>,
    pub index: Option<Register>,
    pub displacement: i64,
    pub shift: i32,
    pub write_back: bool,
    pub post_indexed: bool,
    pub extend_kind: OperandShiftKind,
    /// AArch32 `[rn, -rm]`: the index register is subtracted from the base.
    pub subtract_index: bool,
}

impl MemoryOperand {
    /// C# primary constructor with defaults.
    pub fn new(base: Option<Register>) -> Self {
        Self {
            base,
            index: None,
            displacement: 0,
            shift: 0,
            write_back: false,
            post_indexed: false,
            extend_kind: OperandShiftKind::None,
            subtract_index: false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn full(
        base: Option<Register>,
        index: Option<Register>,
        displacement: i64,
        shift: i32,
        write_back: bool,
        post_indexed: bool,
        extend_kind: OperandShiftKind,
    ) -> Self {
        Self {
            base,
            index,
            displacement,
            shift,
            write_back,
            post_indexed,
            extend_kind,
            subtract_index: false,
        }
    }
}

/// `sealed record Operand`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Operand {
    pub kind: OperandKind,
    pub register: Option<Register>,
    pub immediate: Option<i64>,
    pub memory: Option<MemoryOperand>,
    pub condition: ConditionCode,
    pub text: Option<String>,
}

impl Operand {
    /// C# primary constructor with defaults.
    pub fn new(kind: OperandKind) -> Self {
        Self {
            kind,
            register: None,
            immediate: None,
            memory: None,
            condition: ConditionCode::None,
            text: None,
        }
    }

    /// `Operand.RegisterValue`.
    pub fn register_value(register: Register) -> Self {
        Self {
            kind: OperandKind::Register,
            register: Some(register.clone()),
            immediate: None,
            memory: None,
            condition: ConditionCode::None,
            text: Some(register.name),
        }
    }

    /// `Operand.ImmediateValue`.
    pub fn immediate_value(value: i64, text: Option<String>) -> Self {
        Self {
            kind: OperandKind::Immediate,
            register: None,
            immediate: Some(value),
            memory: None,
            condition: ConditionCode::None,
            text,
        }
    }

    /// `Operand.MemoryValue`.
    pub fn memory_value(memory: MemoryOperand, text: Option<String>) -> Self {
        Self {
            kind: OperandKind::Memory,
            register: None,
            immediate: None,
            memory: Some(memory),
            condition: ConditionCode::None,
            text,
        }
    }

    /// `Operand.ConditionValue`.
    pub fn condition_value(condition: ConditionCode) -> Self {
        Self {
            kind: OperandKind::Condition,
            register: None,
            immediate: None,
            memory: None,
            condition,
            text: Some(condition.as_str().to_string()),
        }
    }

    /// `Operand.Other`.
    pub fn other(text: impl Into<String>) -> Self {
        Self {
            kind: OperandKind::Other,
            register: None,
            immediate: None,
            memory: None,
            condition: ConditionCode::None,
            text: Some(text.into()),
        }
    }
}

/// `sealed record DecodedInstruction`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedInstruction {
    pub id: u32,
    pub address: u64,
    pub size: i32,
    pub bytes: smallvec::SmallVec<[u8; 4]>,
    pub mnemonic: String,
    pub operands: Vec<Operand>,
    pub condition: ConditionCode,
    pub branch_target: Option<u64>,
    pub raw_word: Option<u32>,
    pub operand_text: Option<String>,
    /// Instructions run at the same address before this one (substitution preludes).
    pub prelude: Vec<DecodedInstruction>,
    /// Identity inside the replacement plan (0 for decoded instructions).
    pub site: u64,
    /// Facts carried onto the operation attributes (`managed-call`, `return-buffer`…).
    pub facts: Option<IndexMap<String, String>>,
    /// Exarmo `FlagEffect.writes`: the NZCV flags the instruction writes
    /// (bit mask N=8, Z=4, C=2, V=1; 0 when none or unknown).
    pub flags_writes: u8,
    /// Exarmo `FlagEffect.reads`: the NZCV flags the instruction reads,
    /// including the flags read by a conditional encoding.
    pub flags_reads: u8,
    /// Exarmo `FlagEffect.float_compare`: the written flags come from a
    /// floating-point comparison.
    pub flags_float_compare: bool,
    /// Exarmo `Instruction::unpredictable()`: the encoding is UNPREDICTABLE.
    pub unpredictable: bool,
    /// Exarmo `Encoding::name()`: the exact encoding variant when decoded by
    /// an exarmo decoder (`None` for synthetic/raw instructions).
    pub encoding: Option<&'static str>,
    /// AArch32: decoded in T32 (Thumb) mode. PC-relative addressing uses
    /// `(address + 4) & ~3` instead of A32's `address + 8`.
    pub thumb: bool,
}

impl DecodedInstruction {
    /// C# `Create(...)`.
    #[allow(clippy::too_many_arguments)]
    pub fn create(
        address: u64,
        size: i32,
        mnemonic: impl Into<String>,
        operands: Option<Vec<Operand>>,
        bytes: Option<Vec<u8>>,
        condition: ConditionCode,
        branch_target: Option<u64>,
        raw_word: Option<u32>,
        id: u32,
        operand_text: Option<String>,
    ) -> Self {
        Self {
            id,
            address,
            size,
            bytes: bytes.map(smallvec::SmallVec::from_vec).unwrap_or_default(),
            mnemonic: mnemonic.into(),
            operands: operands.unwrap_or_default(),
            condition,
            branch_target,
            raw_word,
            operand_text,
            prelude: Vec::new(),
            site: 0,
            facts: None,
            flags_writes: 0,
            flags_reads: 0,
            flags_float_compare: false,
            unpredictable: false,
            encoding: None,
            thumb: false,
        }
    }

    /// Whether the instruction carries exarmo's pseudocode metadata
    /// (`flags()` / `unpredictable()` / `encoding()`).
    pub fn has_exarmo_metadata(&self) -> bool {
        self.encoding.is_some()
    }

    /// Attaches exarmo's `FlagEffect`.
    pub fn with_flag_effect(mut self, writes: u8, reads: u8, float_compare: bool) -> Self {
        self.flags_writes = writes;
        self.flags_reads = reads;
        self.flags_float_compare = float_compare;
        self
    }

    /// Attaches exarmo's `Instruction::unpredictable()`.
    pub fn with_unpredictable(mut self, unpredictable: bool) -> Self {
        self.unpredictable = unpredictable;
        self
    }

    /// Attaches exarmo's `Encoding::name()`.
    pub fn with_encoding(mut self, encoding: &'static str) -> Self {
        self.encoding = Some(encoding);
        self
    }

    /// Marks the instruction as decoded in T32 (Thumb) mode.
    pub fn with_thumb(mut self, thumb: bool) -> Self {
        self.thumb = thumb;
        self
    }

    /// C# `NextAddress => checked(Address + (ulong)Size)`.
    pub fn next_address(&self) -> u64 {
        let size = u64::try_from(self.size).expect("instruction size must be non-negative");
        self.address
            .checked_add(size)
            .expect("instruction address overflow")
    }

    /// C# `NormalizedMnemonic`.
    pub fn normalized_mnemonic(&self) -> String {
        self.mnemonic.trim().to_lowercase()
    }
}
