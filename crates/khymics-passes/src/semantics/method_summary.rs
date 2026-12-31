//! Port of `Khymics.Decompiler/Semantics/MethodSummary.cs`.

use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{CallDispatch, ConstValue, TypeConstraint};
use khymics_core::model::{FieldKey, MethodKey, TypeKey};

/// Base64 编码的类型化字面量（`"{TypeName}|{text}"` 的 UTF-8）。
fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[(n >> 18) as usize & 63] as char);
        out.push(TABLE[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            TABLE[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[n as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

pub struct SummaryCanonical;

impl SummaryCanonical {
    /// NOTE(port): C# `object?` 的 `GetType().FullName` 收成 `ConstValue` 的类名近似；
    /// 字符串载荷的文本拼法与 C# `IFormattable`（不变文化）逐类对齐。
    pub fn literal(value: &ConstValue) -> String {
        let (type_name, text): (&str, String) = match value {
            ConstValue::Null => return "null".to_string(),
            ConstValue::Bool(v) => (
                "System.Boolean",
                if *v { "True" } else { "False" }.to_string(),
            ),
            ConstValue::Char(v) => ("System.Char", v.to_string()),
            ConstValue::I8(v) => ("System.SByte", v.to_string()),
            ConstValue::I16(v) => ("System.Int16", v.to_string()),
            ConstValue::I32(v) => ("System.Int32", v.to_string()),
            ConstValue::I64(v) => ("System.Int64", v.to_string()),
            ConstValue::U8(v) => ("System.Byte", v.to_string()),
            ConstValue::U16(v) => ("System.UInt16", v.to_string()),
            ConstValue::U32(v) => ("System.UInt32", v.to_string()),
            ConstValue::U64(v) => ("System.UInt64", v.to_string()),
            ConstValue::F32(v) => ("System.Single", format_float32(*v)),
            ConstValue::F64(v) => ("System.Double", format_float64(*v)),
            ConstValue::Str(v) => ("System.String", v.to_string()),
            ConstValue::Type(v) => ("Khymics.Decompiler.Model.TypeKey", v.to_string()),
            ConstValue::Undef => ("System.Object", String::new()),
            ConstValue::Other(v) => ("System.Object", v.clone()),
        };
        let typed = format!("{type_name}|{text}");
        base64_encode(typed.as_bytes())
    }

    pub fn literal_str(value: &str) -> String {
        // C# 里 operator 字符串走 `SummaryCanonical.Literal(string)`：类型名 System.String。
        let typed = format!("System.String|{value}");
        base64_encode(typed.as_bytes())
    }

    pub fn type_name(ty: &TypeConstraint) -> String {
        match ty {
            TypeConstraint::Unknown { .. } => "unknown".to_string(),
            TypeConstraint::Integer {
                width, signedness, ..
            } => format!("int:{width}:{}", signedness_name(*signedness)),
            TypeConstraint::Float { width, .. } => format!("float:{width}"),
            TypeConstraint::NativePointer {
                pointee,
                address_space,
                ..
            } => {
                let inner = match pointee {
                    Some(inner) => Self::type_name(inner),
                    None => "-".to_string(),
                };
                format!("ptr:{}:{}", address_space_name(address_space), inner)
            }
            TypeConstraint::ManagedReference { ty, .. } => {
                format!(
                    "ref:{}",
                    ty.as_ref()
                        .map(|key| key.to_string())
                        .unwrap_or_else(|| "-".to_string())
                )
            }
            TypeConstraint::ManagedByRef { ty, .. } => {
                format!(
                    "byref:{}",
                    ty.as_ref()
                        .map(|key| key.to_string())
                        .unwrap_or_else(|| "-".to_string())
                )
            }
            TypeConstraint::ManagedValue { ty, .. } => format!("value:{ty}"),
            TypeConstraint::Enum { ty, underlying, .. } => match &**underlying {
                TypeConstraint::Integer {
                    width, signedness, ..
                } => format!("enum:{ty}:{width}:{}", signedness_name(*signedness)),
                other => format!("enum:{ty}:{}", Self::type_name(other)),
            },
            TypeConstraint::Conflict { left, right, .. } => {
                format!(
                    "conflict:{}:{}",
                    Self::type_name(left),
                    Self::type_name(right)
                )
            }
            TypeConstraint::FunctionPointer { .. } => "FunctionPointer".to_string(),
        }
    }
}

fn signedness_name(signedness: khymics_core::ir::Signedness) -> &'static str {
    match signedness {
        khymics_core::ir::Signedness::Unknown => "Unknown",
        khymics_core::ir::Signedness::Signed => "Signed",
        khymics_core::ir::Signedness::Unsigned => "Unsigned",
    }
}

fn address_space_name(space: &khymics_core::ir::MemoryRegion) -> String {
    format!("{space:?}")
}

fn format_float32(value: f32) -> String {
    // C# `float.ToString(null, InvariantCulture)`：最短往返拼法；Rust `{}` 对有限值一致，
    // NaN/无穷大拼法不同（C# 为 "NaN"/"Infinity"），此处对齐。
    if value.is_nan() {
        "NaN".to_string()
    } else if value.is_infinite() {
        if value > 0.0 {
            "Infinity".to_string()
        } else {
            "-Infinity".to_string()
        }
    } else {
        format!("{value}")
    }
}

fn format_float64(value: f64) -> String {
    if value.is_nan() {
        "NaN".to_string()
    } else if value.is_infinite() {
        if value > 0.0 {
            "Infinity".to_string()
        } else {
            "-Infinity".to_string()
        }
    } else {
        format!("{value}")
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SummaryParameterUse(pub u32);

impl SummaryParameterUse {
    pub const NONE: SummaryParameterUse = SummaryParameterUse(0);
    pub const READ: SummaryParameterUse = SummaryParameterUse(1 << 0);
    pub const WRITTEN: SummaryParameterUse = SummaryParameterUse(1 << 1);
    pub const RETURNED: SummaryParameterUse = SummaryParameterUse(1 << 2);
    pub const PASSED_TO_CALL: SummaryParameterUse = SummaryParameterUse(1 << 3);
    pub const ESCAPES: SummaryParameterUse = SummaryParameterUse(1 << 4);

    pub fn union(self, other: SummaryParameterUse) -> SummaryParameterUse {
        SummaryParameterUse(self.0 | other.0)
    }

    pub fn contains(self, other: SummaryParameterUse) -> bool {
        self.0 & other.0 == other.0
    }
}

impl std::ops::BitOr for SummaryParameterUse {
    type Output = SummaryParameterUse;

    fn bitor(self, rhs: SummaryParameterUse) -> SummaryParameterUse {
        self.union(rhs)
    }
}

impl std::ops::BitOrAssign for SummaryParameterUse {
    fn bitor_assign(&mut self, rhs: SummaryParameterUse) {
        self.0 |= rhs.0;
    }
}

#[derive(Clone, Debug)]
pub struct SummaryParameter {
    pub index: i32,
    pub name: Arc<str>,
    pub ty: TypeConstraint,
    pub uses: SummaryParameterUse,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SummaryLocationKind {
    Parameter,
    InstanceField,
    StaticField,
    ArrayElement,
    UnknownHeap,
}

impl std::fmt::Display for SummaryLocationKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = match self {
            SummaryLocationKind::Parameter => "Parameter",
            SummaryLocationKind::InstanceField => "InstanceField",
            SummaryLocationKind::StaticField => "StaticField",
            SummaryLocationKind::ArrayElement => "ArrayElement",
            SummaryLocationKind::UnknownHeap => "UnknownHeap",
        };
        write!(f, "{name}")
    }
}

/// RootParameter 使用 -1 表示 this，非负值表示普通参数。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SummaryLocation {
    pub kind: SummaryLocationKind,
    pub root_parameter: Option<i32>,
    pub field: Option<FieldKey>,
    pub identity: Option<Arc<str>>,
}

impl SummaryLocation {
    pub fn new(kind: SummaryLocationKind) -> Self {
        Self {
            kind,
            root_parameter: None,
            field: None,
            identity: None,
        }
    }

    pub fn with_field(kind: SummaryLocationKind, field: FieldKey) -> Self {
        Self {
            kind,
            root_parameter: None,
            field: Some(field),
            identity: None,
        }
    }

    pub fn with_identity(kind: SummaryLocationKind, identity: impl Into<Arc<str>>) -> Self {
        Self {
            kind,
            root_parameter: None,
            field: None,
            identity: Some(identity.into()),
        }
    }

    pub fn canonical_key(&self) -> String {
        format!(
            "{}|{}|{}|{}",
            self.kind,
            self.root_parameter
                .map(|value| value.to_string())
                .unwrap_or_else(|| "-".to_string()),
            self.field
                .as_ref()
                .map(|field| field.to_string())
                .unwrap_or_else(|| "-".to_string()),
            self.identity
                .as_ref()
                .map(|identity| identity.to_string())
                .unwrap_or_else(|| "-".to_string())
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SummaryValueKind {
    Unknown,
    Parameter,
    Constant,
    Location,
    Allocated,
    CallResult,
    Computed,
}

impl std::fmt::Display for SummaryValueKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = match self {
            SummaryValueKind::Unknown => "Unknown",
            SummaryValueKind::Parameter => "Parameter",
            SummaryValueKind::Constant => "Constant",
            SummaryValueKind::Location => "Location",
            SummaryValueKind::Allocated => "Allocated",
            SummaryValueKind::CallResult => "CallResult",
            SummaryValueKind::Computed => "Computed",
        };
        write!(f, "{name}")
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SummaryValue {
    pub kind: SummaryValueKind,
    pub parameter_index: Option<i32>,
    pub location: Option<SummaryLocation>,
    pub ty: Option<TypeKey>,
    pub literal: Option<Arc<str>>,
}

impl SummaryValue {
    pub fn new(kind: SummaryValueKind) -> Self {
        Self {
            kind,
            parameter_index: None,
            location: None,
            ty: None,
            literal: None,
        }
    }

    pub fn parameter(index: i32) -> Self {
        Self {
            kind: SummaryValueKind::Parameter,
            parameter_index: Some(index),
            location: None,
            ty: None,
            literal: None,
        }
    }

    pub fn canonical_key(&self) -> String {
        format!(
            "{}|{}|{}|{}|{}",
            self.kind,
            self.parameter_index
                .map(|value| value.to_string())
                .unwrap_or_else(|| "-".to_string()),
            self.location
                .as_ref()
                .map(|location| location.canonical_key())
                .unwrap_or_else(|| "-".to_string()),
            self.ty
                .as_ref()
                .map(|ty| ty.to_string())
                .unwrap_or_else(|| "-".to_string()),
            self.literal
                .as_ref()
                .map(|literal| literal.to_string())
                .unwrap_or_else(|| "-".to_string())
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SummaryMemoryEffect {
    pub location: SummaryLocation,
    pub value: Option<SummaryValue>,
}

impl SummaryMemoryEffect {
    pub fn new(location: SummaryLocation) -> Self {
        Self {
            location,
            value: None,
        }
    }

    pub fn with_value(location: SummaryLocation, value: SummaryValue) -> Self {
        Self {
            location,
            value: Some(value),
        }
    }

    pub fn canonical_key(&self) -> String {
        format!(
            "{}|{}",
            self.location.canonical_key(),
            self.value
                .as_ref()
                .map(|value| value.canonical_key())
                .unwrap_or_else(|| "-".to_string())
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SummaryAllocationEffect {
    pub ty: Option<TypeKey>,
    pub display_name: Arc<str>,
    pub inputs: Arc<[SummaryValue]>,
}

impl SummaryAllocationEffect {
    pub fn canonical_key(&self) -> String {
        format!(
            "{}|{}|{}",
            self.ty
                .as_ref()
                .map(|ty| ty.to_string())
                .unwrap_or_else(|| "-".to_string()),
            self.display_name,
            values_key(&self.inputs)
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SummaryThrowEffect {
    pub ty: Option<TypeKey>,
    pub display_name: Arc<str>,
    pub value: Option<SummaryValue>,
}

impl SummaryThrowEffect {
    pub fn canonical_key(&self) -> String {
        format!(
            "{}|{}|{}",
            self.ty
                .as_ref()
                .map(|ty| ty.to_string())
                .unwrap_or_else(|| "-".to_string()),
            self.display_name,
            self.value
                .as_ref()
                .map(|value| value.canonical_key())
                .unwrap_or_else(|| "-".to_string())
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SummaryCallEffect {
    pub target: Option<MethodKey>,
    pub display_name: Arc<str>,
    pub dispatch: CallDispatch,
    pub may_throw: bool,
    pub receiver: Option<SummaryValue>,
    pub arguments: Arc<[SummaryValue]>,
}

impl SummaryCallEffect {
    pub fn canonical_key(&self) -> String {
        format!(
            "{}|{}|{}|{}|{}|{}",
            self.target
                .as_ref()
                .map(|target| target.to_string())
                .unwrap_or_else(|| "-".to_string()),
            self.display_name,
            dispatch_name(self.dispatch),
            bool_name(self.may_throw),
            self.receiver
                .as_ref()
                .map(|value| value.canonical_key())
                .unwrap_or_else(|| "-".to_string()),
            values_key(&self.arguments)
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MethodEffectKind {
    Read,
    Write,
    Allocate,
    Throw,
    Call,
    Unknown,
}

impl std::fmt::Display for MethodEffectKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = match self {
            MethodEffectKind::Read => "Read",
            MethodEffectKind::Write => "Write",
            MethodEffectKind::Allocate => "Allocate",
            MethodEffectKind::Throw => "Throw",
            MethodEffectKind::Call => "Call",
            MethodEffectKind::Unknown => "Unknown",
        };
        write!(f, "{name}")
    }
}

/// 规范化集合用于比较“有哪些 effect”，本序列单独保留异常和副作用顺序。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OrderedMethodEffect {
    pub order: i32,
    pub kind: MethodEffectKind,
    pub location: Option<SummaryLocation>,
    pub value: Option<SummaryValue>,
    pub ty: Option<TypeKey>,
    pub call_target: Option<MethodKey>,
    pub display_name: Option<Arc<str>>,
    pub dispatch: Option<CallDispatch>,
    pub may_throw: bool,
    pub receiver: Option<SummaryValue>,
    pub inputs: Arc<[SummaryValue]>,
}

impl OrderedMethodEffect {
    pub fn new(order: i32, kind: MethodEffectKind) -> Self {
        Self {
            order,
            kind,
            location: None,
            value: None,
            ty: None,
            call_target: None,
            display_name: None,
            dispatch: None,
            may_throw: false,
            receiver: None,
            inputs: Arc::from(Vec::<SummaryValue>::new()),
        }
    }

    pub fn canonical_subject(&self) -> String {
        format!(
            "{}|{}|{}|{}|{}|{}|{}|{}|{}",
            self.kind,
            self.location
                .as_ref()
                .map(|location| location.canonical_key())
                .unwrap_or_else(|| "-".to_string()),
            self.value
                .as_ref()
                .map(|value| value.canonical_key())
                .unwrap_or_else(|| "-".to_string()),
            self.ty
                .as_ref()
                .map(|ty| ty.to_string())
                .unwrap_or_else(|| "-".to_string()),
            self.call_target
                .as_ref()
                .map(|target| target.to_string())
                .unwrap_or_else(|| "-".to_string()),
            self.display_name
                .as_ref()
                .map(|name| name.to_string())
                .unwrap_or_else(|| "-".to_string()),
            self.dispatch
                .map(|dispatch| dispatch_name(dispatch).to_string())
                .unwrap_or_else(|| "-".to_string()),
            self.receiver
                .as_ref()
                .map(|value| value.canonical_key())
                .unwrap_or_else(|| "-".to_string()),
            values_key(&self.inputs)
        )
    }
}

fn values_key(values: &[SummaryValue]) -> String {
    if values.is_empty() {
        "-".to_string()
    } else {
        values
            .iter()
            .map(|value| value.canonical_key())
            .collect::<Vec<_>>()
            .join(",")
    }
}

fn dispatch_name(dispatch: CallDispatch) -> &'static str {
    match dispatch {
        CallDispatch::Direct => "Direct",
        CallDispatch::Virtual => "Virtual",
        CallDispatch::Interface => "Interface",
        CallDispatch::Delegate => "Delegate",
        CallDispatch::Recovered => "Recovered",
        CallDispatch::Base => "Base",
        CallDispatch::LocalFunction => "LocalFunction",
    }
}

fn bool_name(value: bool) -> &'static str {
    if value { "True" } else { "False" }
}

/// 构造时完成去重和稳定排序，避免规则依赖遍历或字典顺序。
pub struct MethodSummary {
    pub method: MethodKey,
    pub parameters: Arc<[SummaryParameter]>,
    pub returns: Arc<[SummaryValue]>,
    pub reads: Arc<[SummaryMemoryEffect]>,
    pub writes: Arc<[SummaryMemoryEffect]>,
    pub allocations: Arc<[SummaryAllocationEffect]>,
    pub throws: Arc<[SummaryThrowEffect]>,
    pub calls: Arc<[SummaryCallEffect]>,
    pub ordered_effects: Arc<[OrderedMethodEffect]>,
    pub is_exact: bool,
    pub evidence: EvidenceSet,
    pub is_static: Option<bool>,
    pub return_type: Option<TypeConstraint>,
}

impl MethodSummary {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        method: MethodKey,
        parameters: Vec<SummaryParameter>,
        returns: Vec<SummaryValue>,
        reads: Vec<SummaryMemoryEffect>,
        writes: Vec<SummaryMemoryEffect>,
        allocations: Vec<SummaryAllocationEffect>,
        throws: Vec<SummaryThrowEffect>,
        calls: Vec<SummaryCallEffect>,
        ordered_effects: Vec<OrderedMethodEffect>,
        is_exact: bool,
        evidence: EvidenceSet,
        is_static: Option<bool>,
        return_type: Option<TypeConstraint>,
    ) -> Self {
        // 参数按 Index 分组：第一项为底，Uses 按位或合并；再按 Index 排序。
        let mut grouped: Vec<SummaryParameter> = Vec::new();
        for parameter in &parameters {
            if let Some(existing) = grouped
                .iter_mut()
                .find(|item| item.index == parameter.index)
            {
                existing.uses |= parameter.uses;
            } else {
                grouped.push(parameter.clone());
            }
        }
        grouped.sort_by_key(|parameter| parameter.index);

        // 排序键只算一次（原先每次比较都要把两边的 canonical_subject 重新格式化）。
        let mut keyed_effects: Vec<(i32, String, OrderedMethodEffect)> = ordered_effects
            .into_iter()
            .map(|effect| (effect.order, effect.canonical_subject(), effect))
            .collect();
        keyed_effects.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let ordered_effects: Vec<OrderedMethodEffect> = keyed_effects
            .into_iter()
            .map(|(_, _, effect)| effect)
            .collect();

        Self {
            method,
            parameters: Arc::from(grouped),
            returns: Arc::from(normalize(returns, |value| value.canonical_key())),
            reads: Arc::from(normalize(reads, |effect| effect.canonical_key())),
            writes: Arc::from(normalize(writes, |effect| effect.canonical_key())),
            allocations: Arc::from(normalize(allocations, |effect| effect.canonical_key())),
            throws: Arc::from(normalize(throws, |effect| effect.canonical_key())),
            calls: Arc::from(normalize(calls, |effect| effect.canonical_key())),
            ordered_effects: Arc::from(ordered_effects),
            is_exact,
            evidence,
            is_static,
            return_type,
        }
    }
}

fn normalize<T>(values: Vec<T>, key_selector: impl Fn(&T) -> String) -> Vec<T> {
    let mut keyed: Vec<(String, T)> = values
        .into_iter()
        .map(|value| (key_selector(&value), value))
        .collect();
    keyed.sort_by(|a, b| a.0.cmp(&b.0));
    let mut result: Vec<T> = Vec::new();
    let mut last_key: Option<String> = None;
    for (key, value) in keyed {
        if last_key.as_deref() == Some(key.as_str()) {
            continue;
        }
        last_key = Some(key);
        result.push(value);
    }
    result
}
