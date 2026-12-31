//! Port of `Khymics.Decompiler/Ir/SemanticIr.cs`.

use std::hash::{Hash, Hasher};
use std::sync::{Arc, OnceLock};

use indexmap::IndexMap;

use crate::evidence::EvidenceSet;
use crate::model::{DiagnosticBag, FieldKey, MethodKey, TypeKey};

use super::inlined_accessor_kind::InlinedAccessorKind;
use super::semantic_expression_map::SemanticLocalRenumbering;
use super::semantic_expression_walk::SemanticExpressionWalk;
use super::semantic_intrinsic_kind::{SemanticIntrinsicClassifier, SemanticIntrinsicKind};
use super::type_constraints::TypeConstraint;

/// Closed replacement for C# `object? Value` on `SemanticExpression.Constant`.
///
/// The variants are grounded in the actual constant values used by the
/// decompiler. `Other` is an escape hatch for a payload this port has not seen.
#[derive(Clone, Debug)]
pub enum ConstValue {
    Null,
    Bool(bool),
    Char(char),
    I8(i8),
    I16(i16),
    I32(i32),
    I64(i64),
    U8(u8),
    U16(u16),
    U32(u32),
    U64(u64),
    F32(f32),
    F64(f64),
    Str(Arc<str>),
    Type(TypeKey),
    Undef,
    Other(String),
}

impl ConstValue {
    pub fn is_zero(&self) -> bool {
        match self {
            ConstValue::I8(v) => *v == 0,
            ConstValue::I16(v) => *v == 0,
            ConstValue::I32(v) => *v == 0,
            ConstValue::I64(v) => *v == 0,
            ConstValue::U8(v) => *v == 0,
            ConstValue::U16(v) => *v == 0,
            ConstValue::U32(v) => *v == 0,
            ConstValue::U64(v) => *v == 0,
            ConstValue::F32(v) => *v == 0.0,
            ConstValue::F64(v) => *v == 0.0,
            _ => false,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            ConstValue::I8(v) => Some(*v as i64),
            ConstValue::I16(v) => Some(*v as i64),
            ConstValue::I32(v) => Some(*v as i64),
            ConstValue::I64(v) => Some(*v),
            ConstValue::U8(v) => Some(*v as i64),
            ConstValue::U16(v) => Some(*v as i64),
            ConstValue::U32(v) => Some(*v as i64),
            ConstValue::U64(v) => i64::try_from(*v).ok(),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            ConstValue::U8(v) => Some(*v as u64),
            ConstValue::U16(v) => Some(*v as u64),
            ConstValue::U32(v) => Some(*v as u64),
            ConstValue::U64(v) => Some(*v),
            ConstValue::I8(v) if *v >= 0 => Some(*v as u64),
            ConstValue::I16(v) if *v >= 0 => Some(*v as u64),
            ConstValue::I32(v) if *v >= 0 => Some(*v as u64),
            ConstValue::I64(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }
}

fn f32_eq(a: f32, b: f32) -> bool {
    // C# `float.Equals`: `m_value == obj.m_value || (IsNaN(a) && IsNaN(b))`.
    a == b || (a.is_nan() && b.is_nan())
}

fn f64_eq(a: f64, b: f64) -> bool {
    a == b || (a.is_nan() && b.is_nan())
}

fn hash_f32<H: Hasher>(value: f32, state: &mut H) {
    // C# `Single.GetHashCode` normalizes NaN and ±0; mirror that so equal
    // values always hash the same.
    let bits = if value == 0.0 {
        0u32
    } else if value.is_nan() {
        0x7F80_0000u32
    } else {
        value.to_bits()
    };
    bits.hash(state);
}

fn hash_f64<H: Hasher>(value: f64, state: &mut H) {
    let bits = if value == 0.0 {
        0u64
    } else if value.is_nan() {
        0x7FF0_0000_0000_0000u64
    } else {
        value.to_bits()
    };
    bits.hash(state);
}

impl PartialEq for ConstValue {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (ConstValue::Null, ConstValue::Null) => true,
            (ConstValue::Bool(a), ConstValue::Bool(b)) => a == b,
            (ConstValue::Char(a), ConstValue::Char(b)) => a == b,
            (ConstValue::I8(a), ConstValue::I8(b)) => a == b,
            (ConstValue::I16(a), ConstValue::I16(b)) => a == b,
            (ConstValue::I32(a), ConstValue::I32(b)) => a == b,
            (ConstValue::I64(a), ConstValue::I64(b)) => a == b,
            (ConstValue::U8(a), ConstValue::U8(b)) => a == b,
            (ConstValue::U16(a), ConstValue::U16(b)) => a == b,
            (ConstValue::U32(a), ConstValue::U32(b)) => a == b,
            (ConstValue::U64(a), ConstValue::U64(b)) => a == b,
            (ConstValue::F32(a), ConstValue::F32(b)) => f32_eq(*a, *b),
            (ConstValue::F64(a), ConstValue::F64(b)) => f64_eq(*a, *b),
            (ConstValue::Str(a), ConstValue::Str(b)) => a == b,
            (ConstValue::Type(a), ConstValue::Type(b)) => a == b,
            (ConstValue::Undef, ConstValue::Undef) => true,
            (ConstValue::Other(a), ConstValue::Other(b)) => a == b,
            _ => false,
        }
    }
}

impl Eq for ConstValue {}

impl Hash for ConstValue {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match self {
            ConstValue::Null => 0u8.hash(state),
            ConstValue::Bool(v) => {
                1u8.hash(state);
                v.hash(state);
            }
            ConstValue::Char(v) => {
                2u8.hash(state);
                v.hash(state);
            }
            ConstValue::I8(v) => {
                3u8.hash(state);
                v.hash(state);
            }
            ConstValue::I16(v) => {
                4u8.hash(state);
                v.hash(state);
            }
            ConstValue::I32(v) => {
                5u8.hash(state);
                v.hash(state);
            }
            ConstValue::I64(v) => {
                6u8.hash(state);
                v.hash(state);
            }
            ConstValue::U8(v) => {
                7u8.hash(state);
                v.hash(state);
            }
            ConstValue::U16(v) => {
                8u8.hash(state);
                v.hash(state);
            }
            ConstValue::U32(v) => {
                9u8.hash(state);
                v.hash(state);
            }
            ConstValue::U64(v) => {
                10u8.hash(state);
                v.hash(state);
            }
            ConstValue::F32(v) => {
                11u8.hash(state);
                hash_f32(*v, state);
            }
            ConstValue::F64(v) => {
                12u8.hash(state);
                hash_f64(*v, state);
            }
            ConstValue::Str(v) => {
                13u8.hash(state);
                v.hash(state);
            }
            ConstValue::Type(v) => {
                14u8.hash(state);
                v.hash(state);
            }
            ConstValue::Undef => 15u8.hash(state),
            ConstValue::Other(v) => {
                16u8.hash(state);
                v.hash(state);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CallDispatch {
    Direct,
    Virtual,
    Interface,
    Delegate,
    Recovered,
    /// Non-virtual base call: C# `base.M()`. Async's `n__N` wrappers use this.
    Base,
    /// Local function call `Name(args)` folded back from
    /// `display.<M>g__Name|k_0(args)`: `Method` is empty, the name is in
    /// `DisplayName`, and the declaration comes from the `local.function:Name`
    /// statement at the top of the same method body.
    LocalFunction,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MemoryFenceKind {
    Full,
    Acquire,
    Release,
}

/// One item of a collection initializer (`NewObject.CollectionItems`): the Add
/// method and its arity; the arguments themselves live in `NewObject.Arguments`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CollectionInitializerItem {
    pub method: Option<MethodKey>,
    pub arity: i32,
}

impl CollectionInitializerItem {
    pub fn new(method: Option<MethodKey>, arity: i32) -> Self {
        Self { method, arity }
    }
}

/// Wide-access (compound) resolved semantics. `field_width` comes from the
/// metadata layout; when it equals `access_width` this access is a whole-field
/// read / write.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ResolvedAccess {
    pub field: FieldKey,
    pub field_width: i32,
    pub access_width: i32,
}

impl ResolvedAccess {
    pub fn new(field: FieldKey, field_width: i32, access_width: i32) -> Self {
        Self {
            field,
            field_width,
            access_width,
        }
    }
}

/// The data of one `SemanticExpression` variant.
///
/// Children are `Arc<SemanticExpression>`: C# records compare structurally and
/// use reference identity for change detection.
#[derive(Clone, Debug)]
pub enum SemanticExpressionKind {
    Constant {
        value: ConstValue,
        /// A constant actually written into an argument register before the call
        /// (`movi d3, #0`), as opposed to a placeholder 0 filling an empty lane.
        written_to_register: bool,
    },
    Parameter {
        index: i32,
        name: Arc<str>,
    },
    Local {
        id: i32,
        preferred_name: Option<Arc<str>>,
        /// SSA identity: set when lowering a single SSA value; 0 otherwise.
        /// Deliberately excluded from equality.
        ssa_identity: i64,
    },
    Binary {
        operator: Arc<str>,
        left: Arc<SemanticExpression>,
        right: Arc<SemanticExpression>,
    },
    Unary {
        operator: Arc<str>,
        operand: Arc<SemanticExpression>,
    },
    Call {
        method: Option<MethodKey>,
        display_name: Arc<str>,
        receiver: Option<Arc<SemanticExpression>>,
        arguments: Arc<[SemanticExpression]>,
        dispatch: CallDispatch,
        /// Declared parameter types, positionally matching `arguments`; empty
        /// when the signature could not be recovered.
        parameter_types: Arc<[TypeConstraint]>,
        /// sret destination for aggregates larger than 16 bytes.
        structure_return: Option<Arc<SemanticExpression>>,
        inlined_accessor: InlinedAccessorKind,
        inlined_field: Option<FieldKey>,
        hidden_method_info: Option<Arc<SemanticExpression>>,
        runtime_method_stack_offset: Option<i64>,
        generic_arguments_proven: bool,
        instance_value_return: Option<TypeKey>,
        usage_instance: Option<MethodKey>,
        /// Whether the callee's machine code reads the receiver register:
        /// `None` is unknown.
        receiver_read: Option<bool>,
        /// For Min/Max folded from compare+select: the argument index of the
        /// limited value (not the bound).
        limited_argument: Option<i32>,
        is_fully_shared_callee: bool,
        shared_generic_pointer_param_mask: u64,
    },
    Field {
        key: FieldKey,
        receiver: Option<Arc<SemanticExpression>>,
        is_static: bool,
    },
    ArrayElement {
        array: Arc<SemanticExpression>,
        index: Arc<SemanticExpression>,
        second: Option<Arc<SemanticExpression>>,
        /// Dimension 3+ indices; empty for 1D/2D.
        extra_indices: Arc<[SemanticExpression]>,
    },
    /// First-class `stackalloc T[count]`.
    StackAlloc {
        element_type: TypeConstraint,
        count: Arc<SemanticExpression>,
    },
    /// First-class unmanaged pointer dereference `*ptr`.
    Dereference {
        pointer: Arc<SemanticExpression>,
    },
    /// First-class address-of `&target`.
    AddressOf {
        target: Arc<SemanticExpression>,
    },
    NewObject {
        object_type: TypeKey,
        arguments: Arc<[SemanticExpression]>,
        parameter_types: Arc<[TypeConstraint]>,
        /// Non-empty for an object initializer `new T { Members[i] = Arguments[i] }`.
        members: Arc<[FieldKey]>,
        /// Non-empty for a collection initializer `new T(…) { a, { b, c }, … }`.
        collection_items: Arc<[CollectionInitializerItem]>,
    },
    NewArray {
        element_type: TypeKey,
        length: Arc<SemanticExpression>,
        /// Dimension 2+ lengths; `length` is always dimension 1.
        extra_lengths: Arc<[SemanticExpression]>,
        /// Array initializer elements, in index order.
        elements: Arc<[SemanticExpression]>,
        /// Compact raw bytes for very large 1D `byte[]` initializers.
        raw_byte_elements: Arc<[u8]>,
    },
    /// A lambda folded back from a closure display class. Parameters are the
    /// delegate's user parameters (no `this` / display class); the body already
    /// replaced `this.field` with captured expressions.
    Lambda {
        delegate_type: Option<TypeKey>,
        parameters: Arc<[SemanticExpression]>,
        body: Arc<[SemanticStatement]>,
        /// CFG form when the body is not straight-line.
        graph: Option<Arc<SemanticMethod>>,
        /// 由 `Graph` 结构化出来的体（C# `StructuredBody`，
        /// `Structuring.StructuredStatement.Block?`）：结构化阶段对带块图的
        /// lambda 递归结构化后写进这里，发射按结构化体发；尚未结构化时为 `None`。
        structured_body: Option<Box<super::structured_ast::StructuredStatement>>,
        /// Generic local-function type parameter names.
        type_parameters: Arc<[Arc<str>]>,
    },
    /// `await expr` folded back from an async state machine.
    Await {
        expression: Arc<SemanticExpression>,
    },
    RuntimeIntrinsic {
        name: Arc<str>,
        arguments: Arc<[SemanticExpression]>,
        /// Runtime operation bound by whole-program helper identification
        /// (`HelperWrapperBinder`); `None` when the call is not a bound helper.
        operation: Option<super::runtime_operations::RuntimeOperation>,
        /// Resolved semantics of this compound access.
        access: Option<ResolvedAccess>,
        /// metadata usage slot address (`adrp + add`), not the value in the slot.
        is_slot_address: bool,
        /// Byte width of the access instruction; 0 is unknown.
        access_width: i32,
        /// sret destination of an unresolved call.
        structure_return: Option<Arc<SemanticExpression>>,
        calls_resolved_method: bool,
        /// v0, v1… leftovers of the previous call for an unresolved indirect call.
        float_registers: Arc<[SemanticExpression]>,
        /// Source register names for each argument (`x0`…, `v0`…, `target`).
        argument_registers: Arc<[Arc<str>]>,
        /// Method instance named by `metadata.method:M`.
        usage_method: Option<MethodKey>,
        /// Static field key for a field-RVA usage.
        usage_field: Option<FieldKey>,
    },
    Unknown {
        reason: Arc<str>,
        address: Option<u64>,
    },
}

fn option_arc_eq<T: PartialEq>(a: &Option<Arc<T>>, b: &Option<Arc<T>>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => Arc::ptr_eq(x, y) || x == y,
        _ => false,
    }
}

impl PartialEq for SemanticExpressionKind {
    fn eq(&self, other: &Self) -> bool {
        if std::ptr::eq(self, other) {
            return true;
        }
        match (self, other) {
            (
                SemanticExpressionKind::Constant {
                    value: av,
                    written_to_register: aw,
                },
                SemanticExpressionKind::Constant {
                    value: bv,
                    written_to_register: bw,
                },
            ) => av == bv && aw == bw,
            (
                SemanticExpressionKind::Parameter {
                    index: ai,
                    name: an,
                },
                SemanticExpressionKind::Parameter {
                    index: bi,
                    name: bn,
                },
            ) => ai == bi && an == bn,
            (
                SemanticExpressionKind::Local {
                    id: ai,
                    preferred_name: an,
                    ..
                },
                SemanticExpressionKind::Local {
                    id: bi,
                    preferred_name: bn,
                    ..
                },
            ) => ai == bi && an == bn,
            (
                SemanticExpressionKind::Binary {
                    operator: ao,
                    left: al,
                    right: ar,
                },
                SemanticExpressionKind::Binary {
                    operator: bo,
                    left: bl,
                    right: br,
                },
            ) => ao == bo && al == bl && ar == br,
            (
                SemanticExpressionKind::Unary {
                    operator: ao,
                    operand: av,
                },
                SemanticExpressionKind::Unary {
                    operator: bo,
                    operand: bv,
                },
            ) => ao == bo && av == bv,
            (
                SemanticExpressionKind::Call {
                    method: am,
                    display_name: ad,
                    receiver: ar,
                    arguments: aa,
                    dispatch: adi,
                    parameter_types: apt,
                    structure_return: asr,
                    inlined_accessor: aia,
                    inlined_field: aif,
                    hidden_method_info: ahm,
                    runtime_method_stack_offset: arm,
                    generic_arguments_proven: aga,
                    instance_value_return: aiv,
                    usage_instance: aui,
                    receiver_read: arr,
                    limited_argument: ala,
                    is_fully_shared_callee: afs,
                    shared_generic_pointer_param_mask: asm,
                },
                SemanticExpressionKind::Call {
                    method: bm,
                    display_name: bd,
                    receiver: br,
                    arguments: ba,
                    dispatch: bdi,
                    parameter_types: bpt,
                    structure_return: bsr,
                    inlined_accessor: bia,
                    inlined_field: bif,
                    hidden_method_info: bhm,
                    runtime_method_stack_offset: brm,
                    generic_arguments_proven: bga,
                    instance_value_return: biv,
                    usage_instance: bui,
                    receiver_read: brr,
                    limited_argument: bla,
                    is_fully_shared_callee: bfs,
                    shared_generic_pointer_param_mask: bsm,
                },
            ) => {
                am == bm
                    && ad == bd
                    && option_arc_eq(ar, br)
                    && aa[..] == ba[..]
                    && adi == bdi
                    && apt[..] == bpt[..]
                    && option_arc_eq(asr, bsr)
                    && aia == bia
                    && aif == bif
                    && option_arc_eq(ahm, bhm)
                    && arm == brm
                    && aga == bga
                    && aiv == biv
                    && aui == bui
                    && arr == brr
                    && ala == bla
                    && afs == bfs
                    && asm == bsm
            }
            (
                SemanticExpressionKind::Field {
                    key: ak,
                    receiver: ar,
                    is_static: as_,
                },
                SemanticExpressionKind::Field {
                    key: bk,
                    receiver: br,
                    is_static: bs,
                },
            ) => ak == bk && option_arc_eq(ar, br) && as_ == bs,
            (
                SemanticExpressionKind::ArrayElement {
                    array: aa,
                    index: ai,
                    second: ase,
                    extra_indices: aex,
                },
                SemanticExpressionKind::ArrayElement {
                    array: ba,
                    index: bi,
                    second: bse,
                    extra_indices: bex,
                },
            ) => aa == ba && ai == bi && option_arc_eq(ase, bse) && aex[..] == bex[..],
            (
                SemanticExpressionKind::StackAlloc {
                    element_type: ae,
                    count: ac,
                },
                SemanticExpressionKind::StackAlloc {
                    element_type: be,
                    count: bc,
                },
            ) => ae == be && ac == bc,
            (
                SemanticExpressionKind::Dereference { pointer: ap },
                SemanticExpressionKind::Dereference { pointer: bp },
            ) => ap == bp,
            (
                SemanticExpressionKind::AddressOf { target: at },
                SemanticExpressionKind::AddressOf { target: bt },
            ) => at == bt,
            (
                SemanticExpressionKind::NewObject {
                    object_type: at,
                    arguments: aa,
                    parameter_types: apt,
                    members: am,
                    collection_items: aci,
                },
                SemanticExpressionKind::NewObject {
                    object_type: bt,
                    arguments: ba,
                    parameter_types: bpt,
                    members: bm,
                    collection_items: bci,
                },
            ) => {
                at == bt
                    && aa[..] == ba[..]
                    && apt[..] == bpt[..]
                    && am[..] == bm[..]
                    && aci[..] == bci[..]
            }
            (
                SemanticExpressionKind::NewArray {
                    element_type: at,
                    length: al,
                    extra_lengths: ael,
                    elements: ae,
                    raw_byte_elements: arb,
                },
                SemanticExpressionKind::NewArray {
                    element_type: bt,
                    length: bl,
                    extra_lengths: bel,
                    elements: be,
                    raw_byte_elements: brb,
                },
            ) => {
                at == bt && al == bl && ael[..] == bel[..] && ae[..] == be[..] && arb[..] == brb[..]
            }
            (
                SemanticExpressionKind::Lambda {
                    delegate_type: ad,
                    parameters: ap,
                    body: ab,
                    graph: ag,
                    structured_body: asb,
                    type_parameters: atp,
                },
                SemanticExpressionKind::Lambda {
                    delegate_type: bd,
                    parameters: bp,
                    body: bb,
                    graph: bg,
                    structured_body: bsb,
                    type_parameters: btp,
                },
            ) => {
                ad == bd
                    && ap[..] == bp[..]
                    && ab[..] == bb[..]
                    // C# compares the SemanticMethod class by reference.
                    && match (ag, bg) {
                        (None, None) => true,
                        (Some(x), Some(y)) => Arc::ptr_eq(x, y),
                        _ => false,
                    }
                    && asb == bsb
                    && atp[..] == btp[..]
            }
            (
                SemanticExpressionKind::Await { expression: ae },
                SemanticExpressionKind::Await { expression: be },
            ) => ae == be,
            (
                SemanticExpressionKind::RuntimeIntrinsic {
                    name: an,
                    arguments: aa,
                    operation: aop,
                    access: aac,
                    is_slot_address: asa,
                    access_width: aaw,
                    structure_return: asr,
                    calls_resolved_method: acr,
                    float_registers: afr,
                    argument_registers: aar,
                    usage_method: aum,
                    usage_field: auf,
                },
                SemanticExpressionKind::RuntimeIntrinsic {
                    name: bn,
                    arguments: ba,
                    operation: bop,
                    access: bac,
                    is_slot_address: bsa,
                    access_width: baw,
                    structure_return: bsr,
                    calls_resolved_method: bcr,
                    float_registers: bfr,
                    argument_registers: bar,
                    usage_method: bum,
                    usage_field: buf,
                },
            ) => {
                an == bn
                    && aa[..] == ba[..]
                    && aop == bop
                    && aac == bac
                    && asa == bsa
                    && aaw == baw
                    && option_arc_eq(asr, bsr)
                    && acr == bcr
                    && afr[..] == bfr[..]
                    && aar[..] == bar[..]
                    && aum == bum
                    && auf == buf
            }
            (
                SemanticExpressionKind::Unknown {
                    reason: ar,
                    address: aa,
                },
                SemanticExpressionKind::Unknown {
                    reason: br,
                    address: ba,
                },
            ) => ar == br && aa == ba,
            _ => false,
        }
    }
}

impl Hash for SemanticExpressionKind {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match self {
            SemanticExpressionKind::Constant {
                value,
                written_to_register,
            } => {
                0u8.hash(state);
                value.hash(state);
                written_to_register.hash(state);
            }
            SemanticExpressionKind::Parameter { index, name } => {
                1u8.hash(state);
                index.hash(state);
                name.hash(state);
            }
            SemanticExpressionKind::Local {
                id, preferred_name, ..
            } => {
                2u8.hash(state);
                id.hash(state);
                preferred_name.hash(state);
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                3u8.hash(state);
                operator.hash(state);
                left.hash(state);
                right.hash(state);
            }
            SemanticExpressionKind::Unary { operator, operand } => {
                4u8.hash(state);
                operator.hash(state);
                operand.hash(state);
            }
            SemanticExpressionKind::Call {
                method,
                display_name,
                receiver,
                arguments,
                dispatch,
                parameter_types,
                structure_return,
                inlined_accessor,
                inlined_field,
                hidden_method_info,
                runtime_method_stack_offset,
                generic_arguments_proven,
                instance_value_return,
                usage_instance,
                receiver_read,
                limited_argument,
                is_fully_shared_callee,
                shared_generic_pointer_param_mask,
            } => {
                5u8.hash(state);
                method.hash(state);
                display_name.hash(state);
                receiver.hash(state);
                arguments.hash(state);
                dispatch.hash(state);
                parameter_types.hash(state);
                structure_return.hash(state);
                inlined_accessor.hash(state);
                inlined_field.hash(state);
                hidden_method_info.hash(state);
                runtime_method_stack_offset.hash(state);
                generic_arguments_proven.hash(state);
                instance_value_return.hash(state);
                usage_instance.hash(state);
                receiver_read.hash(state);
                limited_argument.hash(state);
                is_fully_shared_callee.hash(state);
                shared_generic_pointer_param_mask.hash(state);
            }
            SemanticExpressionKind::Field {
                key,
                receiver,
                is_static,
            } => {
                6u8.hash(state);
                key.hash(state);
                receiver.hash(state);
                is_static.hash(state);
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => {
                7u8.hash(state);
                array.hash(state);
                index.hash(state);
                second.hash(state);
                extra_indices.hash(state);
            }
            SemanticExpressionKind::StackAlloc {
                element_type,
                count,
            } => {
                8u8.hash(state);
                element_type.hash(state);
                count.hash(state);
            }
            SemanticExpressionKind::Dereference { pointer } => {
                9u8.hash(state);
                pointer.hash(state);
            }
            SemanticExpressionKind::AddressOf { target } => {
                10u8.hash(state);
                target.hash(state);
            }
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                parameter_types,
                members,
                collection_items,
            } => {
                11u8.hash(state);
                object_type.hash(state);
                arguments.hash(state);
                parameter_types.hash(state);
                members.hash(state);
                collection_items.hash(state);
            }
            SemanticExpressionKind::NewArray {
                element_type,
                length,
                extra_lengths,
                elements,
                raw_byte_elements,
            } => {
                12u8.hash(state);
                element_type.hash(state);
                length.hash(state);
                extra_lengths.hash(state);
                elements.hash(state);
                raw_byte_elements.hash(state);
            }
            SemanticExpressionKind::Lambda {
                delegate_type,
                parameters,
                body,
                graph,
                structured_body,
                type_parameters,
            } => {
                13u8.hash(state);
                delegate_type.hash(state);
                parameters.hash(state);
                body.hash(state);
                graph.as_ref().map(|g| Arc::as_ptr(g) as usize).hash(state);
                structured_body.hash(state);
                type_parameters.hash(state);
            }
            SemanticExpressionKind::Await { expression } => {
                14u8.hash(state);
                expression.hash(state);
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments,
                operation,
                access,
                is_slot_address,
                access_width,
                structure_return,
                calls_resolved_method,
                float_registers,
                argument_registers,
                usage_method,
                usage_field,
            } => {
                15u8.hash(state);
                name.hash(state);
                arguments.hash(state);
                operation.hash(state);
                access.hash(state);
                is_slot_address.hash(state);
                access_width.hash(state);
                structure_return.hash(state);
                calls_resolved_method.hash(state);
                float_registers.hash(state);
                argument_registers.hash(state);
                usage_method.hash(state);
                usage_field.hash(state);
            }
            SemanticExpressionKind::Unknown { reason, address } => {
                16u8.hash(state);
                reason.hash(state);
                address.hash(state);
            }
        }
    }
}

/// Abstract semantic expression: a `(kind, Type, Evidence)` triple.
#[derive(Clone, Debug)]
pub struct SemanticExpression {
    pub kind: SemanticExpressionKind,
    pub ty: TypeConstraint,
    pub evidence: EvidenceSet,
}

impl SemanticExpression {
    pub fn new(kind: SemanticExpressionKind, ty: TypeConstraint, evidence: EvidenceSet) -> Self {
        Self { kind, ty, evidence }
    }

    pub fn constant(value: ConstValue, ty: TypeConstraint, evidence: EvidenceSet) -> Self {
        Self::new(
            SemanticExpressionKind::Constant {
                value,
                written_to_register: false,
            },
            ty,
            evidence,
        )
    }

    pub fn local(
        id: i32,
        preferred_name: Option<Arc<str>>,
        ty: TypeConstraint,
        evidence: EvidenceSet,
    ) -> Self {
        Self::new(
            SemanticExpressionKind::Local {
                id,
                preferred_name,
                ssa_identity: 0,
            },
            ty,
            evidence,
        )
    }

    pub fn parameter(
        index: i32,
        name: impl Into<Arc<str>>,
        ty: TypeConstraint,
        evidence: EvidenceSet,
    ) -> Self {
        Self::new(
            SemanticExpressionKind::Parameter {
                index,
                name: name.into(),
            },
            ty,
            evidence,
        )
    }

    /// `Call.DeclaringInstance`: the declaring type of this call, per the
    /// call-site instance.
    pub fn declaring_instance(&self) -> Option<TypeKey> {
        let SemanticExpressionKind::Call {
            method,
            usage_instance,
            ..
        } = &self.kind
        else {
            return None;
        };

        let method = method.as_ref()?;
        let declaring = &method.declaring_type;
        match usage_instance {
            Some(instance)
                if instance.declaring_type.is_constructed()
                    && TypeKey::same_definition(&instance.declaring_type, declaring) =>
            {
                Some(instance.declaring_type.clone())
            }
            _ => Some(declaring.clone()),
        }
    }

    pub fn array_element_rank(&self) -> i32 {
        match &self.kind {
            SemanticExpressionKind::ArrayElement {
                second,
                extra_indices,
                ..
            } => 1 + i32::from(second.is_some()) + extra_indices.len() as i32,
            _ => 0,
        }
    }

    pub fn array_element_indices(&self) -> Vec<Arc<SemanticExpression>> {
        let SemanticExpressionKind::ArrayElement {
            index,
            second,
            extra_indices,
            ..
        } = &self.kind
        else {
            return Vec::new();
        };

        let mut result = vec![index.clone()];
        if let Some(second) = second {
            result.push(second.clone());
        }
        result.extend(Self::wrap_all(extra_indices));
        result
    }

    pub fn same_initializer_form(&self, other: &SemanticExpression) -> bool {
        let (
            SemanticExpressionKind::NewObject {
                members: am,
                collection_items: aci,
                ..
            },
            SemanticExpressionKind::NewObject {
                members: bm,
                collection_items: bci,
                ..
            },
        ) = (&self.kind, &other.kind)
        else {
            return false;
        };

        Self::same_items(am, bm) && Self::same_items(aci, bci)
    }

    fn same_items<T: PartialEq>(left: &[T], right: &[T]) -> bool {
        if left.is_empty() {
            right.is_empty()
        } else {
            !right.is_empty() && left == right
        }
    }

    fn wrap_all(items: &[SemanticExpression]) -> Vec<Arc<SemanticExpression>> {
        items.iter().map(|item| Arc::new(item.clone())).collect()
    }

    pub fn has_initializer(&self) -> bool {
        match &self.kind {
            SemanticExpressionKind::NewArray {
                elements,
                raw_byte_elements,
                ..
            } => !elements.is_empty() || !raw_byte_elements.is_empty(),
            _ => false,
        }
    }

    pub fn lengths(&self) -> Vec<Arc<SemanticExpression>> {
        let SemanticExpressionKind::NewArray {
            length,
            extra_lengths,
            ..
        } = &self.kind
        else {
            return Vec::new();
        };

        let mut result = vec![length.clone()];
        result.extend(Self::wrap_all(extra_lengths));
        result
    }

    pub fn new_array_rank(&self) -> i32 {
        match &self.kind {
            SemanticExpressionKind::NewArray { extra_lengths, .. } => {
                1 + extra_lengths.len() as i32
            }
            _ => 0,
        }
    }

    pub fn operands(&self) -> Vec<Arc<SemanticExpression>> {
        let SemanticExpressionKind::NewArray { elements, .. } = &self.kind else {
            return Vec::new();
        };

        let mut result = self.lengths();
        result.extend(Self::wrap_all(elements));
        result
    }

    /// All dimensions' lengths then initializer elements, each mapped once; if
    /// nothing changed returns the original reference.
    pub fn map_operands<F>(this: &Arc<SemanticExpression>, map: &F) -> Arc<SemanticExpression>
    where
        F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    {
        let SemanticExpressionKind::NewArray {
            element_type,
            length,
            extra_lengths,
            elements,
            raw_byte_elements,
        } = &this.kind
        else {
            return this.clone();
        };

        let new_length = map(length.clone());
        let new_extra = Self::map_all_operands(extra_lengths, map);
        let new_elements = Self::map_all_operands(elements, map);
        if Arc::ptr_eq(&new_length, length)
            && Arc::ptr_eq(&new_extra, extra_lengths)
            && Arc::ptr_eq(&new_elements, elements)
        {
            return this.clone();
        }

        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::NewArray {
                element_type: element_type.clone(),
                length: new_length,
                extra_lengths: new_extra,
                elements: new_elements,
                raw_byte_elements: raw_byte_elements.clone(),
            },
            ty: this.ty.clone(),
            evidence: this.evidence.clone(),
        })
    }

    fn map_all_operands<F>(items: &Arc<[SemanticExpression]>, map: &F) -> Arc<[SemanticExpression]>
    where
        F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    {
        if items.is_empty() {
            return items.clone();
        }

        let mut builder: Option<Vec<SemanticExpression>> = None;
        for (index, item) in items.iter().enumerate() {
            let item = Arc::new(item.clone());
            let mapped = map(item.clone());
            if !Arc::ptr_eq(&mapped, &item) {
                let builder = builder.get_or_insert_with(|| items.to_vec());
                builder[index] = (*mapped).clone();
            }
        }

        builder.map(Arc::from).unwrap_or_else(|| items.clone())
    }

    /// Statements of a lambda's body: the straight-line body, or every graph
    /// block's statements.
    pub fn body_statements(&self) -> Vec<&SemanticStatement> {
        let SemanticExpressionKind::Lambda { body, graph, .. } = &self.kind else {
            return Vec::new();
        };

        if let Some(graph) = graph {
            graph
                .blocks
                .iter()
                .flat_map(|block| block.statements.iter())
                .collect()
        } else {
            body.iter().collect()
        }
    }

    pub fn intrinsic_kind(&self) -> Option<SemanticIntrinsicKind> {
        match &self.kind {
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                Some(SemanticIntrinsicClassifier::classify(name))
            }
            _ => None,
        }
    }

    pub fn runtime_operation(&self) -> Option<super::runtime_operations::RuntimeOperation> {
        match &self.kind {
            SemanticExpressionKind::RuntimeIntrinsic { name, operation, .. } => {
                operation.or_else(|| super::runtime_operations::RuntimeOperation::try_parse_intrinsic(name))
            }
            _ => None,
        }
    }

    pub fn float_register_hole() -> &'static Arc<SemanticExpression> {
        static HOLE: OnceLock<Arc<SemanticExpression>> = OnceLock::new();
        HOLE.get_or_init(|| {
            Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Unknown {
                    reason: Arc::from("浮点寄存器空位"),
                    address: None,
                },
                TypeConstraint::unknown(EvidenceSet::empty()),
                EvidenceSet::empty(),
            ))
        })
    }

    pub fn is_float_register_hole(expression: &Arc<SemanticExpression>) -> bool {
        Arc::ptr_eq(expression, Self::float_register_hole())
    }
}

impl PartialEq for SemanticExpression {
    fn eq(&self, other: &Self) -> bool {
        // 共享子树的指针相等即结构相等（表达式不可变），避免反复深比较。
        if std::ptr::eq(self, other) {
            return true;
        }
        self.kind == other.kind && self.ty == other.ty && self.evidence == other.evidence
    }
}

impl Eq for SemanticExpression {}

impl Hash for SemanticExpression {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.kind.hash(state);
        self.ty.hash(state);
        self.evidence.hash(state);
    }
}

/// The data of one `SemanticStatement` variant.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum SemanticStatementKind {
    /// First-class memory fence (`Thread.MemoryBarrier()` / ARM64 `dmb`/`dsb`),
    /// never silently deleted.
    MemoryFence {
        kind: MemoryFenceKind,
    },
    Assign {
        target: Arc<SemanticExpression>,
        value: Arc<SemanticExpression>,
    },
    Expression {
        value: Arc<SemanticExpression>,
    },
    Return {
        value: Option<Arc<SemanticExpression>>,
    },
    Throw {
        value: Arc<SemanticExpression>,
        /// Raised by a runtime helper, not a source `throw`.
        runtime_raised: bool,
        /// C# bare rethrow `throw;`.
        is_rethrow: bool,
    },
    StoreIntrinsic {
        name: Arc<str>,
        arguments: Arc<[SemanticExpression]>,
        /// Byte width of the store instruction; 0 is unknown.
        access_width: i32,
        /// How many leading arguments are stored values.
        value_count: i32,
        /// First byte (up to `access_width`) known to be zero; 0 is unknown.
        zero_from: i32,
    },
    Branch {
        target_block: i32,
    },
    ConditionalBranch {
        condition: Arc<SemanticExpression>,
        true_block: i32,
        false_block: i32,
    },
    IndirectBranch {
        target: Arc<SemanticExpression>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SemanticStatement {
    pub kind: SemanticStatementKind,
    pub evidence: EvidenceSet,
}

impl SemanticStatement {
    pub fn new(kind: SemanticStatementKind, evidence: EvidenceSet) -> Self {
        Self { kind, evidence }
    }

    /// 指针相等的浅比较：表达式是 Arc，未改写时指针不变。用来代替深比较判断
    /// 「这一趟有没有改到这句」——深比较要逐棵表达式树比，大方法上很贵。
    /// 指针不同但内容相同的会返回 false（当作改过，重建后内容一样，结果不变）。
    pub fn ptr_eq(&self, other: &Self) -> bool {
        if !self.evidence.ptr_eq(&other.evidence) {
            return false;
        }
        match (&self.kind, &other.kind) {
            (
                SemanticStatementKind::Assign {
                    target: a,
                    value: b,
                },
                SemanticStatementKind::Assign {
                    target: c,
                    value: d,
                },
            ) => Arc::ptr_eq(a, c) && Arc::ptr_eq(b, d),
            (
                SemanticStatementKind::Expression { value: a },
                SemanticStatementKind::Expression { value: b },
            ) => Arc::ptr_eq(a, b),
            (
                SemanticStatementKind::Return { value: a },
                SemanticStatementKind::Return { value: b },
            ) => match (a, b) {
                (None, None) => true,
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                _ => false,
            },
            (
                SemanticStatementKind::Throw {
                    value: a,
                    runtime_raised: ra,
                    is_rethrow: ia,
                },
                SemanticStatementKind::Throw {
                    value: b,
                    runtime_raised: rb,
                    is_rethrow: ib,
                },
            ) => Arc::ptr_eq(a, b) && ra == rb && ia == ib,
            (
                SemanticStatementKind::StoreIntrinsic {
                    name: a,
                    arguments: b,
                    access_width: c,
                    value_count: d,
                    zero_from: e,
                },
                SemanticStatementKind::StoreIntrinsic {
                    name: f,
                    arguments: g,
                    access_width: h,
                    value_count: i,
                    zero_from: j,
                },
            ) => {
                a == f
                    && c == h
                    && d == i
                    && e == j
                    && b.len() == g.len()
                    && b.iter().zip(g.iter()).all(|(x, y)| std::ptr::eq(x, y))
            }
            (
                SemanticStatementKind::Branch { target_block: a },
                SemanticStatementKind::Branch { target_block: b },
            ) => a == b,
            (
                SemanticStatementKind::ConditionalBranch {
                    condition: a,
                    true_block: b,
                    false_block: c,
                },
                SemanticStatementKind::ConditionalBranch {
                    condition: d,
                    true_block: e,
                    false_block: f,
                },
            ) => Arc::ptr_eq(a, d) && b == e && c == f,
            (
                SemanticStatementKind::IndirectBranch { target: a },
                SemanticStatementKind::IndirectBranch { target: b },
            ) => Arc::ptr_eq(a, b),
            (
                SemanticStatementKind::MemoryFence { kind: a },
                SemanticStatementKind::MemoryFence { kind: b },
            ) => a == b,
            _ => false,
        }
    }

    /// 整段语句的指针相等比较（见 [`Self::ptr_eq`]）。
    pub fn slice_ptr_eq(left: &[SemanticStatement], right: &[SemanticStatement]) -> bool {
        left.len() == right.len()
            && left
                .iter()
                .zip(right.iter())
                .all(|(a, b)| a.ptr_eq(b))
    }

    pub fn bare_rethrow(evidence: EvidenceSet) -> Self {
        let value = Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Constant {
                value: ConstValue::Null,
                written_to_register: false,
            },
            TypeConstraint::unknown(evidence.clone()),
            evidence.clone(),
        ));
        Self {
            kind: SemanticStatementKind::Throw {
                value,
                runtime_raised: false,
                is_rethrow: true,
            },
            evidence,
        }
    }

    pub fn store_intrinsic_kind(&self) -> Option<SemanticIntrinsicKind> {
        match &self.kind {
            SemanticStatementKind::StoreIntrinsic { name, .. } => {
                Some(SemanticIntrinsicClassifier::classify(name))
            }
            _ => None,
        }
    }

    pub fn known_address_start(&self) -> Option<i32> {
        match &self.kind {
            SemanticStatementKind::StoreIntrinsic {
                arguments,
                value_count,
                ..
            } => {
                if *value_count > 0 && (*value_count as usize) < arguments.len() {
                    Some(*value_count)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    pub fn known_values(&self) -> &[SemanticExpression] {
        match &self.kind {
            SemanticStatementKind::StoreIntrinsic {
                arguments,
                value_count,
                ..
            } => {
                if *value_count > 0 && (*value_count as usize) < arguments.len() {
                    &arguments[0..*value_count as usize]
                } else {
                    &[]
                }
            }
            _ => &[],
        }
    }

    pub fn known_address_parts(&self) -> &[SemanticExpression] {
        match &self.kind {
            SemanticStatementKind::StoreIntrinsic {
                arguments,
                value_count,
                ..
            } => {
                if *value_count > 0 && (*value_count as usize) < arguments.len() {
                    &arguments[*value_count as usize..]
                } else {
                    &[]
                }
            }
            _ => &[],
        }
    }
}

/// A basic block of semantic statements.
#[derive(Clone, Debug, Eq, Hash)]
pub struct SemanticBlock {
    pub id: i32,
    pub statements: Arc<[SemanticStatement]>,
    /// Landing-pad blocks reachable when this block throws; sourced from the
    /// LSDA call-site table, not from the terminator.
    pub exception_successors: Arc<[i32]>,
}

impl PartialEq for SemanticBlock {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
            && (Arc::ptr_eq(&self.statements, &other.statements)
                || self.statements == other.statements)
            && (Arc::ptr_eq(&self.exception_successors, &other.exception_successors)
                || self.exception_successors == other.exception_successors)
    }
}

impl SemanticBlock {
    pub fn new(id: i32, statements: impl Into<Arc<[SemanticStatement]>>) -> Self {
        Self {
            id,
            statements: statements.into(),
            exception_successors: Arc::from(Vec::<i32>::new()),
        }
    }

    pub fn with_exception_successors(
        id: i32,
        statements: impl Into<Arc<[SemanticStatement]>>,
        exception_successors: impl Into<Arc<[i32]>>,
    ) -> Self {
        Self {
            id,
            statements: statements.into(),
            exception_successors: exception_successors.into(),
        }
    }
}

/// LSDA call-site action metadata for a landing-pad block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LandingPadMetadata {
    pub is_cleanup_only: bool,
    pub action_offset: u64,
}

impl LandingPadMetadata {
    pub fn new(is_cleanup_only: bool, action_offset: u64) -> Self {
        Self {
            is_cleanup_only,
            action_offset,
        }
    }
}

/// Mutable semantic method owned by the pipeline.
#[derive(Debug)]
pub struct SemanticMethod {
    pub method: MethodKey,
    pub is_static: bool,
    pub return_type: TypeConstraint,
    pub parameters: Arc<[SemanticExpression]>,
    pub blocks: Vec<SemanticBlock>,
    pub entry_block_id: i32,
    /// Method-level local symbol table.
    pub locals: super::semantic_local_table::SemanticLocalTable,
    /// Landing-pad metadata forwarded from the LSDA.
    pub landing_pads: IndexMap<i32, LandingPadMetadata>,
    pub diagnostics: DiagnosticBag,
    pub next_lambda_bucket: i32,
}

impl SemanticMethod {
    pub fn new(
        method: MethodKey,
        is_static: bool,
        return_type: TypeConstraint,
        parameters: impl Into<Arc<[SemanticExpression]>>,
    ) -> Self {
        Self {
            method,
            is_static,
            return_type,
            parameters: parameters.into(),
            blocks: Vec::new(),
            entry_block_id: 0,
            locals: super::semantic_local_table::SemanticLocalTable::new(),
            landing_pads: IndexMap::new(),
            diagnostics: DiagnosticBag::new(),
            next_lambda_bucket: 0,
        }
    }

    pub fn add_block(&mut self, block: SemanticBlock) {
        self.blocks.push(block);
    }

    /// Deterministically allocate the next non-overlapping nested-lambda local
    /// base inside this method.
    pub fn allocate_lambda_bucket_base(&mut self) -> i32 {
        let nested_base = SemanticLocalRenumbering::NESTED_BASE;
        let range_size = SemanticLocalRenumbering::RANGE_SIZE;
        let min_bucket = nested_base / range_size;
        let mut max_existing = self.next_lambda_bucket.max(min_bucket - 1);
        for block in &self.blocks {
            for statement in block.statements.iter() {
                SemanticExpressionWalk::for_each_statement(statement, &mut |expr| {
                    if let SemanticExpressionKind::Local { id, .. } = &expr.kind {
                        if *id >= nested_base {
                            let bucket = SemanticLocalRenumbering::bucket(*id);
                            if bucket > max_existing {
                                max_existing = bucket;
                            }
                        }
                    }
                });
            }
        }

        let max_bucket = (i32::MAX / range_size) - 1;
        self.next_lambda_bucket = if max_existing >= max_bucket {
            min_bucket
        } else {
            max_existing + 1
        };
        self.next_lambda_bucket * range_size
    }

    /// Copy the local symbol table, diagnostics and nested-lambda bucket state
    /// from an older method.
    pub fn copy_metadata_from(&mut self, source: &SemanticMethod, copy_diagnostics: bool) {
        self.locals.copy_from(&source.locals);
        for (pad_id, metadata) in &source.landing_pads {
            self.landing_pads.entry(*pad_id).or_insert(*metadata);
        }

        if source.next_lambda_bucket > self.next_lambda_bucket {
            self.next_lambda_bucket = source.next_lambda_bucket;
        }

        if copy_diagnostics {
            self.diagnostics.extend_from(&source.diagnostics);
        }
    }

    /// Predecessor sets from the current block graph, including normal and
    /// exception edges.
    pub fn compute_predecessors(&self) -> IndexMap<i32, Vec<i32>> {
        let mut map: IndexMap<i32, Vec<i32>> = self
            .blocks
            .iter()
            .map(|block| (block.id, Vec::new()))
            .collect();

        for block in &self.blocks {
            for ex in block.exception_successors.iter() {
                link_predecessor(&mut map, block.id, *ex);
            }

            let Some(last) = block.statements.last() else {
                continue;
            };

            match &last.kind {
                SemanticStatementKind::Branch { target_block } => {
                    link_predecessor(&mut map, block.id, *target_block);
                }
                SemanticStatementKind::ConditionalBranch {
                    true_block,
                    false_block,
                    ..
                } => {
                    link_predecessor(&mut map, block.id, *true_block);
                    link_predecessor(&mut map, block.id, *false_block);
                }
                _ => {}
            }
        }

        map
    }
}

fn link_predecessor(map: &mut IndexMap<i32, Vec<i32>>, from: i32, to: i32) {
    if let Some(preds) = map.get_mut(&to) {
        if !preds.contains(&from) {
            preds.push(from);
        }
    }
}

impl Clone for SemanticMethod {
    fn clone(&self) -> Self {
        let diagnostics = self.diagnostics.clone();

        Self {
            method: self.method.clone(),
            is_static: self.is_static,
            return_type: self.return_type.clone(),
            parameters: self.parameters.clone(),
            blocks: self.blocks.clone(),
            entry_block_id: self.entry_block_id,
            locals: self.locals.clone(),
            landing_pads: self.landing_pads.clone(),
            diagnostics,
            next_lambda_bucket: self.next_lambda_bucket,
        }
    }
}
