//! Port of `Khymics.Decompiler/Ir/SemanticIntrinsicKind.cs`.

/// Strongly typed classification of semantic-layer intrinsics: replaces exact
/// string matching scattered over 150 files while keeping a one-to-one mapping
/// with `SemanticExpression.RuntimeIntrinsic.Name`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SemanticIntrinsicKind {
    #[default]
    Unknown = 0,
    LoadUnknown,
    LoadCompound,
    LoadCompoundPart,
    LoadRegisterLane,
    InsertRegisterLane,
    StoreUnknown,
    StoreCompound,
    CallUnknown,
    CallIndirect,
    CallMemcpy,
    CallMemmove,
    CallMemset,
    MetadataType,
    MetadataMethod,
    MetadataString,
    MetadataFieldRva,
    MetadataFieldOffset,
    SsaSelect,
    CSelect,
    PtrAdd,
    PtrSubtract,
    AddressOf,
    SizeOf,
    FloatConvert,
    BitCast,
    Arm64StoreWriteback,
    Arm64Adds,
    Arm64Subs,
    Arm64LaneSplat,
    Arm64Dup,
    Arm64Other,
    RuntimeSharedReturn,
    RuntimeCaughtException,
    YieldReturn,
    YieldBreak,
    LocalFunction,
    DefaultValue,
    Uninitialized,
    StackAlloc,
    MemoryBarrier,
    AtomicOperation,
    ConstrainedCall,
    ConstrainedCallData,
    StaticConstrainedCallData,
    DelegateInvoke,
    Box,
    Unbox,
    IsInst,
    CastClass,
    NewObj,
    InitArray,
    WriteBarrier,
    TypeOf,
}

pub struct SemanticIntrinsicClassifier;

impl SemanticIntrinsicClassifier {
    pub fn classify(name: &str) -> SemanticIntrinsicKind {
        if name.is_empty() {
            return SemanticIntrinsicKind::Unknown;
        }

        match name {
            "load.unknown" => SemanticIntrinsicKind::LoadUnknown,
            "load.compound" => SemanticIntrinsicKind::LoadCompound,
            "load.compound_part" => SemanticIntrinsicKind::LoadCompoundPart,
            "load.register_lane" => SemanticIntrinsicKind::LoadRegisterLane,
            "insert.register_lane" => SemanticIntrinsicKind::InsertRegisterLane,
            "store.unknown" => SemanticIntrinsicKind::StoreUnknown,
            "store.compound" => SemanticIntrinsicKind::StoreCompound,
            "call.unknown" => SemanticIntrinsicKind::CallUnknown,
            "call.indirect" => SemanticIntrinsicKind::CallIndirect,
            "call.memcpy" => SemanticIntrinsicKind::CallMemcpy,
            "call.memmove" => SemanticIntrinsicKind::CallMemmove,
            "call.memset" => SemanticIntrinsicKind::CallMemset,
            "ssa.select" => SemanticIntrinsicKind::SsaSelect,
            "cselect" => SemanticIntrinsicKind::CSelect,
            "ptr.add" => SemanticIntrinsicKind::PtrAdd,
            "ptr.subtract" => SemanticIntrinsicKind::PtrSubtract,
            "address_of" => SemanticIntrinsicKind::AddressOf,
            "sizeof" => SemanticIntrinsicKind::SizeOf,
            "float_convert" => SemanticIntrinsicKind::FloatConvert,
            "bit_cast" => SemanticIntrinsicKind::BitCast,
            "arm64.store_writeback" => SemanticIntrinsicKind::Arm64StoreWriteback,
            "arm64.adds" => SemanticIntrinsicKind::Arm64Adds,
            "arm64.subs" => SemanticIntrinsicKind::Arm64Subs,
            "arm64.lane_splat" => SemanticIntrinsicKind::Arm64LaneSplat,
            "arm64.dup" => SemanticIntrinsicKind::Arm64Dup,
            "runtime.shared_return" => SemanticIntrinsicKind::RuntimeSharedReturn,
            "caught.exception" => SemanticIntrinsicKind::RuntimeCaughtException,
            "yield.return" => SemanticIntrinsicKind::YieldReturn,
            "yield.break" => SemanticIntrinsicKind::YieldBreak,
            "default" | "Default" => SemanticIntrinsicKind::DefaultValue,
            "Uninitialized" => SemanticIntrinsicKind::Uninitialized,
            "stackalloc" => SemanticIntrinsicKind::StackAlloc,
            "memory.barrier" => SemanticIntrinsicKind::MemoryBarrier,
            "il2cpp.constrained_call" => SemanticIntrinsicKind::ConstrainedCall,
            "il2cpp.constrained_call_data" => SemanticIntrinsicKind::ConstrainedCallData,
            "il2cpp.static_constrained_call_data" => {
                SemanticIntrinsicKind::StaticConstrainedCallData
            }
            "il2cpp.delegate_invoke" => SemanticIntrinsicKind::DelegateInvoke,
            "il2cpp.box" => SemanticIntrinsicKind::Box,
            "il2cpp.unbox" => SemanticIntrinsicKind::Unbox,
            "il2cpp.isinst" => SemanticIntrinsicKind::IsInst,
            "il2cpp.castclass" => SemanticIntrinsicKind::CastClass,
            "il2cpp.newobj" => SemanticIntrinsicKind::NewObj,
            "il2cpp.init_array" => SemanticIntrinsicKind::InitArray,
            "il2cpp.write_barrier" => SemanticIntrinsicKind::WriteBarrier,
            "typeof" => SemanticIntrinsicKind::TypeOf,
            _ if name.starts_with("metadata.type:") => SemanticIntrinsicKind::MetadataType,
            _ if name.starts_with("metadata.method:") => SemanticIntrinsicKind::MetadataMethod,
            _ if name.starts_with("metadata.string:") => SemanticIntrinsicKind::MetadataString,
            _ if name.starts_with("metadata.field_rva:") => SemanticIntrinsicKind::MetadataFieldRva,
            _ if name.starts_with("metadata.field_offset:") => {
                SemanticIntrinsicKind::MetadataFieldOffset
            }
            _ if name.starts_with("local.function:") => SemanticIntrinsicKind::LocalFunction,
            _ if name.starts_with("arm64.") => SemanticIntrinsicKind::Arm64Other,
            _ if name.starts_with("atomic.") => SemanticIntrinsicKind::AtomicOperation,
            _ => SemanticIntrinsicKind::Unknown,
        }
    }

    pub fn is_unresolved_load(kind: SemanticIntrinsicKind) -> bool {
        matches!(
            kind,
            SemanticIntrinsicKind::LoadUnknown
                | SemanticIntrinsicKind::LoadCompound
                | SemanticIntrinsicKind::LoadCompoundPart
                | SemanticIntrinsicKind::LoadRegisterLane
                | SemanticIntrinsicKind::PtrAdd
                | SemanticIntrinsicKind::PtrSubtract
                | SemanticIntrinsicKind::Arm64StoreWriteback
        )
    }

    pub fn is_unresolved_store(kind: SemanticIntrinsicKind) -> bool {
        matches!(
            kind,
            SemanticIntrinsicKind::StoreUnknown | SemanticIntrinsicKind::StoreCompound
        )
    }

    pub fn is_residue(kind: SemanticIntrinsicKind) -> bool {
        matches!(
            kind,
            SemanticIntrinsicKind::LoadUnknown
                | SemanticIntrinsicKind::LoadCompound
                | SemanticIntrinsicKind::LoadCompoundPart
                | SemanticIntrinsicKind::LoadRegisterLane
                | SemanticIntrinsicKind::InsertRegisterLane
                | SemanticIntrinsicKind::StoreUnknown
                | SemanticIntrinsicKind::StoreCompound
                | SemanticIntrinsicKind::CallUnknown
                | SemanticIntrinsicKind::CallIndirect
                | SemanticIntrinsicKind::PtrAdd
                | SemanticIntrinsicKind::PtrSubtract
                | SemanticIntrinsicKind::Arm64StoreWriteback
                | SemanticIntrinsicKind::Arm64Adds
                | SemanticIntrinsicKind::Arm64Subs
                | SemanticIntrinsicKind::Arm64LaneSplat
                | SemanticIntrinsicKind::Arm64Dup
                | SemanticIntrinsicKind::Arm64Other
                | SemanticIntrinsicKind::RuntimeSharedReturn
        )
    }
}

/// Binary / unary operator normalization helpers.
pub struct SemanticOperators;

impl SemanticOperators {
    pub fn normalize_binary(op: &str) -> &str {
        match op {
            "eq" => "==",
            "ne" => "!=",
            "lt" => "<",
            "le" => "<=",
            "gt" => ">",
            "ge" => ">=",
            _ => op,
        }
    }

    pub fn is_equality(op: &str) -> bool {
        matches!(op, "==" | "eq" | "!=" | "ne")
    }
}
