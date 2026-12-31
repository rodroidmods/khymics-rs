//! Port of `Khymics.Decompiler/Benchmarking/ScriptSignatureTypeModel.cs` (1,305 lines).
//!
//! Temporary parity signature provider: only enabled once the complete
//! CodeGenModule method-pointer array exactly matches script file order and
//! token/name/type identity independently matches the metadata facts.
//!
//! The C# parses il2cpp's dumped C++ signatures (`ReturnType name(Type __this,
//! T_o value, const MethodInfo* method)`) into [`ScriptParsedSignature`]s,
//! refines the loosely-typed results (`Il2CppObject*`, `_o`, `_array*`) against
//! the metadata type table, and — when the parameter count agrees with the
//! metadata model — reuses the metadata ABI register allocation with the
//! script types preferred where they are more precise (see
//! [`ScriptSignatureTypeModel::preferred`]).
//!
//! `ScriptMethodRecord` is the canonical
//! `crate::benchmarking::script_method_catalog::ScriptMethodRecord` (sibling port); it is
//! intentionally not mirrored here.
//!
//! NOTE(port) — `FactDbSemanticAdapters` faces that are not yet public in
//! `khymics-passes` (all are C# `internal`/`public` members of that class).
//! The local helpers at the bottom of this file bridge them with the public
//! faces that do exist; the canonical replacements the lead should expose in
//! `khymics_passes::semantics::fact_db_semantic_adapters` are:
//! - `pub fn is_enum_value(&self, ty: &TypeConstraint) -> bool`
//!   (C# `IsEnumValue`/`IsEnumTypedField`; bridged via
//!   `match_unique_type` + `is_enum_type_definition`, missing the host
//!   `EnumFlags` callback branch),
//! - `pub fn managed_type_at(&self, type_index: i32) -> Option<TypeKey>`
//!   (C# `ManagedTypeAt` = `ManagedTypeOf(ResolveType(i))`; bridged via
//!   `resolve_instantiated_type(i, &[], &, EvidenceSet::empty())` + a local
//!   `ManagedTypeOf` mirror — note `resolve_instantiated_type` with empty
//!   argument lists yields `Unknown` for bare VAR/MVAR indices where C#'s
//!   `ResolveType` yields the bare parameter key),
//! - `pub fn returns_through_shared_buffer(&self, method: &MethodKey,
//!   return_type_index: i32, evidence: &EvidenceSet,
//!   entry_address: Option<u64>) -> bool` and
//!   `pub fn returns_through_shared_buffer_at(&self, method: &MethodKey,
//!   entry_address: Option<u64>) -> bool`
//!   (C# `ReturnsThroughSharedBuffer` overloads; the Rust
//!   `returns_through_shared_buffer_model` exists but is `pub(crate)`, and
//!   its index branch — `LayoutDependsOnGenericParameter` — is private;
//!   bridged locally, see `returns_through_shared_buffer_local`),
//! - `pub fn call_site_method_usages(&self, method: &SsaMethod,
//!   operation: &SsaOperation) -> Arc<[MethodKey]>`
//!   (C# `CallSiteMethodUsages` with `PhiWeb.TryAgree` phi-agreement and
//!   `PassedFirstArgument`; bridged locally without phi agreement, see
//!   `call_site_method_usages_local`).

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use khymics_core::evidence::{EvidenceConfidence, EvidenceRef, EvidenceSet, ProvenFact};
use khymics_core::ir::{
    ByRefDirection, ManagedArrayType, MemoryRegion, Signedness, SsaMethod, SsaOperation, SsaValue,
    SsaValueId, TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};
use khymics_frontend::metadata::fact_db::FactDb;
use khymics_frontend::metadata::fact_models::{MethodDefinition, TypeDefinition};
use khymics_passes::semantics::fact_db_semantic_adapters::FactDbSemanticAdapters;
use khymics_passes::semantics::fully_shared_generic_abi::{ANY_TYPE_NAME, FullySharedGenericAbi};
use khymics_passes::semantics::printed_generic_type_keys::PrintedGenericTypeKeys;
use khymics_passes::semantics::semantic_resolvers::{
    AbiLayoutClassifier, IInstanceFieldLookup, IMetadataUsageResolver, ISemanticTypeModel,
    MetadataUsageKind, SemanticConstant, SemanticMethodModel, SemanticParameterModel,
};

use crate::benchmarking::script_method_catalog::ScriptMethodRecord;

/// C# `internal sealed record ScriptParsedParameter(string Name, string
/// TypeText, TypeConstraint Type)` — one parsed C++ parameter.
#[derive(Clone, Debug, PartialEq)]
pub struct ScriptParsedParameter {
    pub name: String,
    pub type_text: String,
    pub ty: TypeConstraint,
}

impl ScriptParsedParameter {
    pub fn new(name: impl Into<String>, type_text: impl Into<String>, ty: TypeConstraint) -> Self {
        Self {
            name: name.into(),
            type_text: type_text.into(),
            ty,
        }
    }
}

/// C# `internal sealed record ScriptParsedSignature(bool IsStatic,
/// TypeConstraint ReturnType, string ReturnTypeText,
/// ImmutableArray<ScriptParsedParameter> Parameters)`.
/// `ImmutableArray` maps to `Arc<[ScriptParsedParameter]>` (house style, cf.
/// `SemanticMethodModel.parameters`).
#[derive(Clone, Debug, PartialEq)]
pub struct ScriptParsedSignature {
    pub is_static: bool,
    pub return_type: TypeConstraint,
    pub return_type_text: String,
    pub parameters: Arc<[ScriptParsedParameter]>,
}

impl ScriptParsedSignature {
    pub fn new(
        is_static: bool,
        return_type: TypeConstraint,
        return_type_text: impl Into<String>,
        parameters: impl Into<Arc<[ScriptParsedParameter]>>,
    ) -> Self {
        Self {
            is_static,
            return_type,
            return_type_text: return_type_text.into(),
            parameters: parameters.into(),
        }
    }
}

/// C# `private sealed record ParsedRawParameter(string Name, string
/// TypeText, TypeConstraint Type)`.
#[derive(Clone, Debug)]
struct ParsedRawParameter {
    name: String,
    type_text: String,
    ty: TypeConstraint,
}

/// C# `private sealed record CppTypeNameSnapshot(int Version,
/// Dictionary<string, ProvenFact<TypeDefinition>[]> Index)`.
struct CppTypeNameSnapshot {
    version: usize,
    index: HashMap<String, Arc<[ProvenFact<TypeDefinition>]>>,
}

/// C# `public sealed partial class ScriptSignatureTypeModel(FactDb facts,
/// FactDbSemanticAdapters fallback, IEnumerable<ScriptMethodRecord> records)
/// : ISemanticTypeModel`.
///
/// The C# primary-constructor arguments are reference types shared with the
/// rest of the pipeline; here they are `Arc`s (house style in this workspace:
/// `FactDbSemanticAdapters` itself holds an `Arc<FactDb>`).
#[allow(dead_code)]
pub struct ScriptSignatureTypeModel {
    facts: Arc<FactDb>,
    fallback: Arc<FactDbSemanticAdapters>,
    records: Vec<ScriptMethodRecord>,
    /// 入口地址 → `records` 里的下标：`describe_method` 每次按地址筛全部记录是 O(记录数)，
    /// 每个方法要问好几次，整份导出是几千万次比较。
    records_by_address: HashMap<u64, Vec<usize>>,
    // C# `_cppTypeNameSnapshot` published with Volatile.Write; a Mutex-guarded
    // Arc is the Rust equivalent (immutable snapshot, atomic publish).
    cpp_type_name_snapshot: Mutex<Option<Arc<CppTypeNameSnapshot>>>,
    /// `try_get_call_signature` 的记忆缓存：同一被调方记录在每轮分析、每个调用点
    /// 都会被重新解析签名（`try_metadata_proof` + `try_parse` + `refine_managed_types`）。
    call_signatures: Mutex<HashMap<CallSignatureKey, Option<(ScriptParsedSignature, EvidenceSet)>>>,
}

/// 签名缓存的键：记录的全部身份字段（地址、名字、C++ 签名、token、合成泛型信息）。
type CallSignatureKey = (
    u64,
    Option<u32>,
    Option<i32>,
    String,
    String,
    String,
    Vec<i32>,
    Vec<i32>,
);

fn call_signature_key(record: &ScriptMethodRecord) -> CallSignatureKey {
    (
        record.address,
        record.token,
        record.method_definition_index,
        record.name.clone(),
        record.signature.clone(),
        record.type_signature.clone(),
        record.class_arguments.clone(),
        record.method_arguments.clone(),
    )
}

pub(crate) static C_DESCRIBE_INDEX: khymics_core::prof::Counter =
    khymics_core::prof::Counter::new("describe.index");
pub(crate) static C_DESCRIBE_SIGNATURE: khymics_core::prof::Counter =
    khymics_core::prof::Counter::new("describe.signature");
pub(crate) static C_DESCRIBE_METADATA: khymics_core::prof::Counter =
    khymics_core::prof::Counter::new("describe.metadata");
pub(crate) static C_DESCRIBE_REST: khymics_core::prof::Counter =
    khymics_core::prof::Counter::new("describe.rest");
pub(crate) static C_DESCRIBE_NONE: khymics_core::prof::Counter =
    khymics_core::prof::Counter::new("describe.no_entry_address");

impl ScriptSignatureTypeModel {
    pub fn new(
        facts: Arc<FactDb>,
        fallback: Arc<FactDbSemanticAdapters>,
        records: impl IntoIterator<Item = ScriptMethodRecord>,
    ) -> Self {
        let records: Vec<ScriptMethodRecord> = records.into_iter().collect();
        let mut records_by_address: HashMap<u64, Vec<usize>> = HashMap::new();
        for (index, record) in records.iter().enumerate() {
            if record.address != 0 {
                records_by_address
                    .entry(record.address)
                    .or_default()
                    .push(index);
            }
        }
        Self {
            facts,
            fallback,
            records,
            records_by_address,
            cpp_type_name_snapshot: Mutex::new(None),
            call_signatures: Mutex::new(HashMap::new()),
        }
    }

    /// C# `public IAbiLayoutClassifier Abi => _fallback;` — 调用实参的寄存器下标必须用同一套 ABI
    /// 分类器。生产路径里 `ScriptCallTargetResolver` 的 fallback 是 PLT 包装，本身不是分类器。
    pub fn abi(&self) -> &dyn AbiLayoutClassifier {
        &*self.fallback as &dyn AbiLayoutClassifier
    }

    pub fn facts(&self) -> &Arc<FactDb> {
        &self.facts
    }

    pub fn fallback(&self) -> &Arc<FactDbSemanticAdapters> {
        &self.fallback
    }

    pub fn records(&self) -> &[ScriptMethodRecord] {
        &self.records
    }

    /// C# `DescribeMethod(SsaMethod method)` (the `ISemanticTypeModel` member;
    /// see the trait impl below).
    fn describe_method_inner(&self, method: &SsaMethod) -> SemanticMethodModel {
        C_DESCRIBE_REST.time(|| self.describe_method_inner_inner(method))
    }

    fn describe_method_inner_inner(&self, method: &SsaMethod) -> SemanticMethodModel {
        let record: Vec<&ScriptMethodRecord> = C_DESCRIBE_INDEX.time(|| match method.entry_address {
            Some(address) => self
                .records_by_address
                .get(&address)
                .map(|indices| {
                    indices
                        .iter()
                        .map(|index| &self.records[*index])
                        .filter(|item| item.token == method.method.token)
                        .filter(|item| item.method().declaring_type == method.method.declaring_type)
                        .filter(|item| item.method().name == method.method.name)
                        .filter(|item| item.address != 0)
                        .collect()
                })
                .unwrap_or_default(),
            None => self
                .records
                .iter()
                .filter(|item| item.token == method.method.token)
                .filter(|item| item.method().declaring_type == method.method.declaring_type)
                .filter(|item| item.method().name == method.method.name)
                .filter(|item| item.address != 0)
                .collect(),
        });
        if method.entry_address.is_none() {
            C_DESCRIBE_NONE.count();
        }
        if record.len() != 1 {
            method.diagnostics.warn(
                "SIG001",
                format!(
                    "入口 0x{:X} 的 script 签名候选数为 {}；保持 metadata 类型模型。",
                    method.entry_address.unwrap_or(0),
                    record.len()
                ),
                method.entry_address,
            );
            return self.fallback.describe_method(method);
        }

        // 正在反编译的这一份入口地址在 script.json 里是唯一的。共享泛型的
        // MethodDefinition 对不上 NativeAddress（object / FullySharedGeneric /
        // 值类型闭包共用一条定义），不能因此丢掉 C++ 签名里的用户形参，否则
        // 第一个实参会被标成隐藏的 MethodInfo*。
        let Some((signature, _)) = C_DESCRIBE_SIGNATURE.time(|| self.try_get_call_signature(record[0])) else {
            method.diagnostics.warn(
                "SIG002",
                format!(
                    "入口 0x{:X} 的 C++ 签名无法解析；保持 metadata 类型模型。",
                    record[0].address
                ),
                Some(record[0].address),
            );
            return self.fallback.describe_method(method);
        };

        let metadata = C_DESCRIBE_METADATA.time(|| self.fallback.describe_method_instantiated(
            method,
            &record[0].class_arguments,
            &record[0].method_arguments,
        ));
        let mut general: i32 = if signature.is_static { 0 } else { 1 };
        let mut vector: i32 = 0;
        // 形参个数与 metadata 对得上时，寄存器分配（含 struct/HFA 的多寄存器摊分）直接沿用
        // metadata 模型——它已按 Aapcs64Abi + 值类型布局把 Color 这类摊到 v0-v3。这里只把类型
        // 覆盖成 script 更精确的那个；自己按 Float→v/其它→x 重算会把 struct 参数压回单寄存器。
        let reuse_abi = signature.parameters.len() == metadata.parameters.len();
        // 自己排寄存器时，排到栈上的实参按 AAPCS64 各占一个 8 字节槽（整数、指针、标量浮点）；按值的结构体槽宽说不清，之后的栈位移就不给。
        let mut stack: Option<i64> = Some(0);
        let mut parameters: Vec<SemanticParameterModel> = Vec::new();
        for (index, parameter) in signature.parameters.iter().enumerate() {
            let ty = Self::preferred(
                parameter.ty.clone(),
                Self::metadata_type(&metadata, &signature, index),
            );
            if reuse_abi {
                let abi = &metadata.parameters[index];
                parameters.push(SemanticParameterModel {
                    index: index as i32,
                    name: Arc::from(parameter.name.as_str()),
                    ty,
                    source_value: abi.source_value,
                    component_values: abi.component_values.clone(),
                });
                continue;
            }

            let register: Option<String> = if matches!(ty, TypeConstraint::Float { .. }) {
                if vector < 8 {
                    let name = format!("v{vector}");
                    vector += 1;
                    Some(name)
                } else {
                    None
                }
            } else if general < 8 {
                let name = format!("x{general}");
                general += 1;
                Some(name)
            } else {
                None
            };
            if register.is_none() {
                stack = match &ty {
                    TypeConstraint::ManagedValue { .. } | TypeConstraint::Unknown { .. } => None,
                    _ => stack.map(|offset| offset + 8),
                };
            }

            parameters.push(SemanticParameterModel::new(
                index as i32,
                Arc::from(parameter.name.as_str()),
                ty,
                register
                    .as_deref()
                    .and_then(|name| find_input(method, name)),
            ));
        }
        if khymics_frontend::disasm::call_abi::is_arm32() {
            parameters = metadata.parameters.to_vec();
        }

        let runtime_method_value: Option<SsaValueId>;
        let mut shared_generic_return_value = metadata.shared_generic_return_value;
        // 隐藏实参排到入口栈上时（前面的实参把 x0–x7 占满）相对入口 sp 的位移。形参个数对得上时元数据模型按同一套 ABI 算过，原样带上；
        // 以前这里重建模型时把它丢了，MethodInfo* 落在栈上的共享泛型方法（LightLambda.Run6…Run15、UniTask WhenAll 的多元重载）方法级 RGCTX 全没有根。
        let runtime_method_stack_offset: Option<i64>;
        let mut shared_generic_return_stack_offset: Option<i64> = None;
        if reuse_abi || khymics_frontend::disasm::call_abi::is_arm32() {
            runtime_method_value = metadata.runtime_method_value;
            runtime_method_stack_offset = metadata.runtime_method_stack_offset;
            shared_generic_return_value = metadata.shared_generic_return_value;
            shared_generic_return_stack_offset = metadata.shared_generic_return_stack_offset;
        } else {
            // script 形参个数对不上时仍要给完整共享返回留一格，否则 MethodInfo*
            // 会落到 ret 指针上。
            if shared_generic_return_value.is_some()
                || metadata.shared_generic_return_stack_offset.is_some()
                || FullySharedGenericAbi::returns_by_hidden_buffer(
                    &method.method,
                    &metadata.return_type,
                )
            {
                if general < 8 {
                    shared_generic_return_value = find_input(method, &format!("x{general}"));
                    general += 1;
                } else {
                    shared_generic_return_value = None;
                    shared_generic_return_stack_offset = stack;
                    stack = stack.map(|offset| offset + 8);
                }
            }

            runtime_method_value = if general < 8 {
                find_input(method, &format!("x{general}"))
            } else {
                None
            };
            runtime_method_stack_offset = if general < 8 { None } else { stack };
        }

        SemanticMethodModel {
            is_static: signature.is_static,
            // 返回类型同样以 metadata 为准：script 的 C++ 签名把托管返回值一律写成
            // `Il2CppObject*`，而返回值类型决定了接收者能不能继续解字段、认数组下标。
            return_type: Self::preferred(
                signature.return_type.clone(),
                Some(metadata.return_type.clone()),
            ),
            parameters: Arc::from(parameters),
            receiver_value: if signature.is_static {
                None
            } else if khymics_frontend::disasm::call_abi::is_arm32() {
                metadata.receiver_value.or_else(|| find_input(method, "x0"))
            } else {
                find_input(method, "x0")
            },
            runtime_method_value,
            shared_generic_return_value,
            structure_return_value: metadata.structure_return_value,
            runtime_method_stack_offset,
            shared_generic_return_stack_offset,
        }
    }

    /// script 的 C++ 签名把枚举、结构体一律写成 `Il2CppObject*`，形参就都成了
    /// `object`；metadata 的形参类型索引指到真正的类型。两边形参个数对得上时，
    /// 以 metadata 为准。
    /// (C# `private static TypeConstraint? MetadataType(...)`.)
    fn metadata_type(
        metadata: &SemanticMethodModel,
        signature: &ScriptParsedSignature,
        index: usize,
    ) -> Option<TypeConstraint> {
        if metadata.parameters.len() == signature.parameters.len()
            && index < metadata.parameters.len()
        {
            Some(metadata.parameters[index].ty.clone())
        } else {
            None
        }
    }
}

impl ISemanticTypeModel for ScriptSignatureTypeModel {
    fn describe_method(&self, method: &SsaMethod) -> SemanticMethodModel {
        self.describe_method_inner(method)
    }

    fn resolve_constant(
        &self,
        method: &SsaMethod,
        value: &SsaValue,
    ) -> Option<ProvenFact<SemanticConstant>> {
        self.fallback.resolve_constant(method, value)
    }
}

fn derived_evidence(rule_id: &str, note: &str, address: u64) -> EvidenceRef {
    EvidenceRef {
        source_kind: khymics_core::evidence::EvidenceSourceKind::Derived,
        confidence: EvidenceConfidence::Fact,
        rule_id: Arc::from(rule_id),
        note: Arc::from(note),
        address_start: Some(address),
        address_end: Some(address),
        metadata_token: None,
        image_hash: None,
        unity_profile: None,
    }
}

fn with_name(key: &TypeKey, name: String) -> TypeKey {
    TypeKey {
        assembly: key.assembly.clone(),
        namespace: key.namespace.clone(),
        name: Arc::from(name),
        generic_arguments: key.generic_arguments.clone(),
    }
}

impl ScriptSignatureTypeModel {
    /// script 把枚举写成 `Il2CppObject*`（`ManagedReference(null)`），metadata 的形参类型索引才是
    /// `SoundType`／`ForceMode`。调用点必须用这边，`PlaySoundAtPosition(80)` 才能收成成员名。
    /// (C# `internal static TypeConstraint Preferred(TypeConstraint script,
    /// TypeConstraint? metadata)`.)
    pub fn preferred(script: TypeConstraint, metadata: Option<TypeConstraint>) -> TypeConstraint {
        let Some(metadata) = metadata else {
            return script;
        };
        if matches!(metadata, TypeConstraint::Unknown { .. }) {
            return script;
        }

        // metadata 的 byref 是形参方向的事实；script 的 C++ 签名常把 `out Hit` 写成
        // `Hit_o*`，会盖成普通引用，调用点就收不成 out 槽。
        if matches!(metadata, TypeConstraint::ManagedByRef { .. }) {
            return metadata;
        }

        // ECMA-335 ELEMENT_TYPE_PTR（T* / void*）：metadata 才是指针类型的权威事实。
        // script.json 把值类型指针印成 `SimulationMessage_o*`（解析成 ManagedReference）、把 `char*` 印成 `uint16_t*`（NativePointer(null)），
        // 都丢掉了非托管指针的身份或元素类型。
        let metadata_pointer_with_pointee = matches!(
            &metadata,
            TypeConstraint::NativePointer {
                pointee: Some(_),
                ..
            }
        );
        let script_pointer_without_pointee = !matches!(
            &script,
            TypeConstraint::NativePointer {
                pointee: Some(_),
                ..
            }
        );
        if metadata_pointer_with_pointee
            || (matches!(metadata, TypeConstraint::NativePointer { .. })
                && script_pointer_without_pointee)
        {
            return metadata;
        }

        // 完全共享实例的 C++ 签名把开放的 T 写成占位（Il2CppFullySharedGenericAny），分不出是第几个类型形参；metadata 的形参类型
        // （VAR / MVAR）说得出。占着占位的形参到了调用点就和被调方按位置的 T1 对不上，发射成 `(T2)((object)endValue)`。
        // 按指针传的排法由 ABI 那边按实例算，不受影响；struct 约束的占位留着——值模型靠它认「这个形参就是数据指针」。
        let script_is_shared_placeholder = match &script {
            TypeConstraint::ManagedValue { ty, .. }
            | TypeConstraint::ManagedReference { ty: Some(ty), .. } => {
                !ty.is_constructed() && &*ty.name == ANY_TYPE_NAME
            }
            _ => false,
        };
        if script_is_shared_placeholder
            && matches!(
                &metadata,
                TypeConstraint::ManagedReference { ty: Some(_), .. }
            )
            && let TypeConstraint::ManagedReference { ty: Some(open), .. } = &metadata
            && FactDbSemanticAdapters::is_bare_type_parameter(open)
        {
            return metadata;
        }

        // C++ 签名把枚举写成 `int32_t`，托管身份就丢在那儿了；metadata 的形参类型索引才是
        // 托管签名的事实。按值传的 struct 在 C++ 里写成 `T_o` / `T_t` 而不是 `int32_t`，基元
        // 的 metadata 类型也仍是整数——所以「script 是整数、metadata 是值类型」这个组合基本
        // 只出现在枚举上。
        //
        // 但不能直接换成 metadata 的值类型：枚举在寄存器上就是它的底层整数，当成结构体的话
        // ABI 会按多寄存器或按引用去映射实参，整个调用就绑不上了。所以两样都留——身份取
        // metadata 的类型键，宽度取 script 那个整数。
        if matches!(script, TypeConstraint::Integer { .. })
            && let TypeConstraint::ManagedValue { ty, .. } = &metadata
        {
            return TypeConstraint::Enum {
                ty: ty.clone(),
                underlying: Box::new(script),
                evidence: metadata.evidence().clone(),
            };
        }

        if matches!(script, TypeConstraint::Integer { .. })
            && matches!(metadata, TypeConstraint::Enum { .. })
        {
            return metadata;
        }

        // il2cpp 2020–6000 的 Il2CppChar 在 api-types.h 里是 wchar_t / char16_t / uint16_t，
        // dump 出来的 C++ 签名因此写成 uint16_t。托管形参仍是 ELEMENT_TYPE_CHAR（0x03）。
        // 宽度两边都是 16，但 script 丢掉了「这是字符」；留着 uint16，字面量就只能写成 46，
        // 写不成 '.'。ABI 映射用的是 script 原类型，这里只改调用点的托管定型。
        if matches!(
            &metadata,
            TypeConstraint::Integer {
                is_character: true,
                ..
            }
        ) && matches!(script, TypeConstraint::Integer { .. })
        {
            return metadata;
        }

        // script 把枚举写成类型名（ManagedValue），metadata 已经标成 Enum。
        // 身份用 metadata，否则 GetTemporaryRT 的 format 会走 FromPointer。
        if let TypeConstraint::Enum {
            ty: enumeration_ty, ..
        } = &metadata
            && let TypeConstraint::ManagedValue { ty: named, .. } = &script
            && TypeKey::same_definition(named, enumeration_ty)
        {
            return metadata;
        }

        // C++ 名字里的泛型实例（`System_Nullable_float__o`）解不全时只剩开放的定义 `Nullable`1`；metadata 的 GENERICINST
        // 带着类型实参（ECMA-335 II.23.2.12），是同一个类型更完整的写法。值类型的体积、x0 / x0:x1 的返回方式都随实参变
        //（Nullable<float> 8 字节、Nullable<double> 16 字节），只按开放定义算会算错。
        // 解得全也一样：C++ 名字里的实参只剩简单名（`System_Nullable_DateTime__o`），按名字能挑到别的同名类型
        //（System.Net.Http.Headers.Parser.DateTime），实参以 metadata 为准。
        if std::mem::discriminant(&script) == std::mem::discriminant(&metadata)
            && managed_key(&script).is_some()
            && let Some(closed) = managed_key(&metadata)
            && !closed.generic_arguments.is_empty()
            && TypeKey::same_definition(&managed_key(&script).unwrap(), &closed)
        {
            return metadata;
        }

        // C++ 名字（`System_Single_array*`）分不出维数，都按一维解；metadata 的 ARRAY（ECMA-335 II.23.2.13）带着维数。
        if let TypeConstraint::ManagedReference {
            ty: Some(one_dimensional),
            ..
        } = &script
            && let TypeConstraint::ManagedReference {
                ty: Some(ranked), ..
            } = &metadata
            && ManagedArrayType::rank_of_name(&one_dimensional.name) == 1
            && ManagedArrayType::rank_of_name(&ranked.name) >= 2
        {
            return metadata;
        }

        // script 只说得出"是个托管引用"的地方，metadata 说得出是哪一个类型。
        if matches!(script, TypeConstraint::Unknown { .. })
            || matches!(script, TypeConstraint::ManagedReference { ty: None, .. })
        {
            metadata
        } else {
            script
        }
    }

    /// C# `internal static bool TryParse(ScriptMethodRecord record,
    /// EvidenceSet evidence, out ScriptParsedSignature result)`.
    pub fn try_parse(
        record: &ScriptMethodRecord,
        evidence: &EvidenceSet,
    ) -> Option<ScriptParsedSignature> {
        let signature = record.signature.as_str();
        let open = signature.find('(')?;
        let close = signature.rfind(')')?;
        if open == 0 || close < open {
            return None;
        }

        let prefix = signature[..open].trim();
        let separator = prefix.rfind(' ')?;
        if separator == 0 {
            return None;
        }

        let return_type = parse_type(&prefix[..separator], evidence);
        let raw_parameters: Vec<String> = split_parameters(&signature[open + 1..close])
            .into_iter()
            .filter(|parameter| !parameter.trim().is_empty() && parameter.trim() != "void")
            .collect();
        let mut parsed: Vec<ParsedRawParameter> = Vec::new();
        for parameter in &raw_parameters {
            parsed.push(parse_parameter(parameter, evidence)?);
        }

        let is_static = parsed.is_empty() || parsed[0].name != "__this";
        if !is_static {
            parsed.remove(0);
        }

        if !parsed.is_empty()
            && (parsed[parsed.len() - 1].type_text.contains("MethodInfo")
                || parsed[parsed.len() - 1].type_text.contains("RuntimeMethod"))
            && parsed[parsed.len() - 1].name == "method"
        {
            parsed.pop();
        }

        Some(ScriptParsedSignature {
            is_static,
            return_type,
            return_type_text: prefix[..separator].trim().to_string(),
            parameters: Arc::from(
                parsed
                    .into_iter()
                    .map(|parameter| ScriptParsedParameter {
                        name: parameter.name,
                        type_text: parameter.type_text,
                        ty: parameter.ty,
                    })
                    .collect::<Vec<_>>(),
            ),
        })
    }
}

/// C# local function `ManagedKey` inside `Preferred`.
fn managed_key(ty: &TypeConstraint) -> Option<TypeKey> {
    match ty {
        TypeConstraint::ManagedValue { ty: key, .. } => Some(key.clone()),
        TypeConstraint::ManagedReference { ty: key, .. } => key.clone(),
        _ => None,
    }
}

/// C# `private static ParsedRawParameter? ParseParameter(string parameter,
/// EvidenceSet evidence)` with
/// `[GeneratedRegex(@"(?<name>[A-Za-z_]\w*)\s*$", RegexOptions.CultureInvariant)]`.
/// The tail identifier is scanned manually (no regex dependency in this
/// crate); C++ dump names are ASCII, so this is the same match.
fn parse_parameter(parameter: &str, evidence: &EvidenceSet) -> Option<ParsedRawParameter> {
    let value = parameter.trim();
    if value.is_empty() || value == "void" {
        return None;
    }

    let (name, name_start) = trailing_identifier(value)?;
    let type_text = value[..name_start].trim().to_string();
    Some(ParsedRawParameter {
        name: name.to_string(),
        ty: parse_type(&type_text, evidence),
        type_text,
    })
}

/// The `(?<name>[A-Za-z_]\w*)\s*$` match: returns (name, byte index of its
/// first character in `value`).
fn trailing_identifier(value: &str) -> Option<(&str, usize)> {
    let end = value.trim_end().len();
    let bytes = value.as_bytes();
    let mut start = end;
    while start > 0 {
        let byte = bytes[start - 1];
        if byte.is_ascii_alphanumeric() || byte == b'_' {
            start -= 1;
        } else {
            break;
        }
    }
    if start == end {
        return None;
    }
    let first = bytes[start];
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return None;
    }
    Some((&value[start..end], start))
}

/// C# `private static TypeConstraint ParseType(string type, EvidenceSet
/// evidence)`.
fn parse_type(type_text: &str, evidence: &EvidenceSet) -> TypeConstraint {
    let normalized = type_text.replace("const", "").trim().to_string();
    if normalized == "void" {
        return TypeConstraint::ManagedValue {
            ty: TypeKey::new("System.Private.CoreLib", "System", "Void"),
            evidence: evidence.clone(),
        };
    }

    if normalized == "float" {
        return TypeConstraint::Float {
            width: 32,
            evidence: evidence.clone(),
        };
    }

    // 引用类型的 ref / out 形参在 il2cpp 的 C++ 里多一层指针（`Il2CppObject** item1`、`Foo_o** value`）：那是对一枚
    // 托管引用的 byref——按值当引用读会把槽地址当成对象，当裸指针又认不出是哪个托管类型的槽。共享泛型（同一入口
    // 多条 metadata、只能靠这份签名）的 `out T` 就是 `Il2CppObject**`。去掉一层 `*` 仍是托管引用时整体是对它的 byref；
    // 方向（ref / out）C++ 里看不出，按 ref。
    // `Il2CppObject` 只说明「某个引用类型」（共享实参擦成的那一份），不是 object：元素留空，由隐藏 MethodInfo* 的实例或用法定。
    let compact = normalized.replace(' ', "");
    if compact.ends_with("**")
        && let TypeConstraint::ManagedReference { ty, .. } =
            parse_type(&compact[..compact.len() - 1], evidence)
    {
        let erased_reference = ty.is_none();
        return TypeConstraint::ManagedByRef {
            ty,
            evidence: evidence.clone(),
            direction: ByRefDirection::Ref,
            erased_reference,
        };
    }

    if normalized == "double" {
        return TypeConstraint::Float {
            width: 64,
            evidence: evidence.clone(),
        };
    }

    if normalized.contains("Il2CppString") {
        return TypeConstraint::ManagedReference {
            ty: Some(TypeKey::new("System.Private.CoreLib", "System", "String")),
            evidence: evidence.clone(),
        };
    }

    if normalized.contains("Il2CppObject")
        || normalized.ends_with("_o*")
        || normalized.ends_with("_array*")
    {
        return TypeConstraint::ManagedReference {
            ty: None,
            evidence: evidence.clone(),
        };
    }

    if normalized.contains('*') {
        return TypeConstraint::NativePointer {
            pointee: None,
            address_space: MemoryRegion::UnknownHeap,
            evidence: evidence.clone(),
        };
    }

    // 基元按 C++ 的确切拼写认。按子串认的话，按值结构体的名字里带 bool / 数字就成了整数：
    // `CodeStage_AntiCheat_ObscuredTypes_ObscuredBool_o`（12 字节，x0 + x1 返回）当成 bool，再和 metadata 的值类型拼成「枚举」，
    // 第二个返回寄存器就再也接不上；`UnityEngine_Color32_o`、`ACTkByte8_o`、`Unity_Mathematics_bool4_o`、`Hash128_o` 同理。
    if normalized == "bool" {
        return TypeConstraint::Integer {
            width: 1,
            signedness: Signedness::Unsigned,
            evidence: evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        };
    }

    if let Some(integer) = try_integer(&normalized, evidence) {
        return integer;
    }

    TypeConstraint::Unknown {
        evidence: evidence.clone(),
    }
}

/// il2cpp 生成的 C++ 签名里的整数基元（stdint 的那几个，外加 int / char）。
const INTEGER_SPELLINGS: &[&str] = &[
    "int8_t",
    "uint8_t",
    "int16_t",
    "uint16_t",
    "int32_t",
    "uint32_t",
    "int64_t",
    "uint64_t",
    "int",
    "char",
    "unsigned char",
];

/// C# `private static bool TryInteger(string type, EvidenceSet evidence,
/// out TypeConstraint.Integer result)`.
fn try_integer(type_text: &str, evidence: &EvidenceSet) -> Option<TypeConstraint> {
    if !INTEGER_SPELLINGS.contains(&type_text) {
        return None;
    }

    let lower = type_text.to_ascii_lowercase();
    let signedness = if lower.contains("uint") || lower.contains("unsigned") {
        Signedness::Unsigned
    } else {
        Signedness::Signed
    };
    let width = if type_text.contains("64") {
        64
    } else if type_text.contains("32") || type_text == "int" {
        32
    } else if type_text.contains("16") {
        16
    } else if type_text.contains('8') || type_text == "char" || type_text == "unsigned char" {
        8
    } else {
        0
    };
    if width == 0 {
        return None;
    }

    Some(TypeConstraint::Integer {
        width,
        signedness,
        evidence: evidence.clone(),
        is_character: false,
        is_zero_literal: false,
    })
}

/// C# `private static IEnumerable<string> SplitParameters(string value)`:
/// split on top-level commas (depth over `<([` / `>) ]`).
fn split_parameters(value: &str) -> Vec<String> {
    let mut result: Vec<String> = Vec::new();
    let mut start = 0;
    let mut depth: i32 = 0;
    for (index, character) in value.char_indices() {
        depth += match character {
            '<' | '(' | '[' => 1,
            '>' | ')' | ']' => -1,
            _ => 0,
        };
        if character == ',' && depth == 0 {
            result.push(value[start..index].to_string());
            start = index + 1;
        }
    }
    result.push(value[start..].to_string());
    result
}

/// C# `private static SsaValueId? FindInput(SsaMethod method, string
/// register)`.
fn find_input(method: &SsaMethod, register: &str) -> Option<SsaValueId> {
    let mut found: Option<SsaValueId> = None;
    for value in method.values.values() {
        if value.version == 0 && &*value.variable == register {
            if found.is_some() {
                return None;
            }
            found = Some(value.id);
        }
    }
    found
}

impl ScriptSignatureTypeModel {
    /// C# `internal bool TryGetVerifiedSignature(ScriptMethodRecord record,
    /// out ScriptParsedSignature signature, out EvidenceSet evidence)`.
    pub fn try_get_verified_signature(
        &self,
        record: &ScriptMethodRecord,
    ) -> Option<(ScriptParsedSignature, EvidenceSet)> {
        let evidence = self.try_metadata_proof(record)?;
        let signature = Self::try_parse(record, &evidence)?;
        let signature = self.refine_managed_types(&signature, &evidence, record);
        Some((signature, evidence))
    }

    /// 调用点和正在反编译的入口都按地址查 script.json。地址在 dump 里唯一时，
    /// 方法名与 C++ 签名就是这条边的事实——不必再等 CodeGenModule 指针表给
    /// 被调方绑上 `NativeAddress`。共享泛型、mscorlib / UnityEngine 经常
    /// 整模块对不上指针表，但入口地址仍然是唯一的。
    /// (C# `internal bool TryGetCallSignature(...)`.)
    pub fn try_get_call_signature(
        &self,
        record: &ScriptMethodRecord,
    ) -> Option<(ScriptParsedSignature, EvidenceSet)> {
        let key = call_signature_key(record);
        if let Some(cached) = self
            .call_signatures
            .lock()
            .expect("call signature cache poisoned")
            .get(&key)
        {
            return cached.clone();
        }
        let computed = self.compute_call_signature(record);
        // 只记下确定的结论：事实库在分析期间会长出新类型/方法，早先算不出的
        // 结果以后可能算得出，不缓存 None 才不会把「暂时没有」固化成「永远没有」。
        if computed.is_some() {
            self.call_signatures
                .lock()
                .expect("call signature cache poisoned")
                .insert(key, computed.clone());
        }
        computed
    }

    fn compute_call_signature(
        &self,
        record: &ScriptMethodRecord,
    ) -> Option<(ScriptParsedSignature, EvidenceSet)> {
        if let Some(verified) = self.try_get_verified_signature(record) {
            return Some(verified);
        }

        let evidence = EvidenceSet::new([derived_evidence(
            "parity.script-call",
            "script.json 地址唯一对应方法名与 C++ 签名",
            record.address,
        )]);
        let Some(signature) = Self::try_parse(record, &evidence) else {
            if record.signature.trim().is_empty() {
                return self.try_metadata_signature(record);
            }
            return None;
        };

        let signature = self.refine_managed_types(&signature, &evidence, record);
        Some((signature, evidence))
    }

    /// 这条记录的方法是否经隐藏的 `il2cppRetVal` 交回返回值。转储的 C++ 签名里没有这一格（隐藏形参只写了末尾的 `const MethodInfo* method`），
    /// 调用一侧要知道隐藏的 `MethodInfo*` 与 `il2cppRetVal` 排在哪，得把它算上：答案与这个入口自己被反编译时排入参用的是同一个。
    /// 合成记录已有确切的 `ScriptMethodRecord.MethodDefinitionIndex`，直接取它的声明返回类型下标，避免按带打印实参的名字查偏。
    /// (C# `internal bool ReturnsThroughSharedBuffer(ScriptMethodRecord record)`.)
    pub fn returns_through_shared_buffer(&self, record: &ScriptMethodRecord) -> bool {
        let method = record.method();
        if let Some(definition) = self.metadata_definition(record)
            && let Some(return_index) = definition.value.return_type_index
        {
            return returns_through_shared_buffer_local(
                &self.fallback,
                &method,
                &self.fallback.resolve_instantiated_type(
                    return_index,
                    &record.class_arguments,
                    &record.method_arguments,
                    &definition.evidence,
                ),
                Some(return_index),
                record,
                &definition.evidence,
            );
        }

        returns_through_shared_buffer_local(
            &self.fallback,
            &method,
            &TypeConstraint::Unknown {
                evidence: EvidenceSet::empty(),
            },
            None,
            record,
            &EvidenceSet::empty(),
        )
    }

    /// C# `internal ImmutableArray<MethodKey> CallSiteMethodUsages(SsaMethod
    /// method, SsaOperation operation)` — delegates to the fallback.
    pub fn call_site_method_usages(
        &self,
        method: &SsaMethod,
        operation: &SsaOperation,
    ) -> Arc<[MethodKey]> {
        call_site_method_usages_local(&self.fallback, method, operation)
    }

    /// C# `internal bool IsFullySharedRecord(ScriptMethodRecord record)`.
    pub fn is_fully_shared_record(&self, record: &ScriptMethodRecord) -> bool {
        FullySharedGenericAbi::is_fully_shared_generic_method(&record.method())
            || record
                .class_arguments
                .iter()
                .chain(record.method_arguments.iter())
                .any(|argument| {
                    fallback_managed_type_at(&self.fallback, *argument).is_some_and(|key| {
                        FullySharedGenericAbi::is_fully_shared_generic_type(&key)
                    })
                })
    }

    /// C# `internal bool IsReferenceSharedCanonical(ScriptMethodRecord record)`.
    pub fn is_reference_shared_canonical(&self, record: &ScriptMethodRecord) -> bool {
        let args: Vec<i32> = record
            .class_arguments
            .iter()
            .copied()
            .chain(record.method_arguments.iter().copied())
            .collect();
        if args.is_empty() {
            return false;
        }

        let mut saw_object = false;
        for argument in &args {
            let Some(key) = fallback_managed_type_at(&self.fallback, *argument) else {
                return false;
            };

            if &*key.namespace == "System"
                && &*key.name == "Object"
                && key.generic_arguments.is_empty()
            {
                saw_object = true;
                continue;
            }

            // 混合共享（如 Dictionary<object, float>）：值类型实参保持具体值类型，引用实参应为 object。
            if fallback_is_value_type(&self.fallback, &key) != Some(true) {
                return false;
            }
        }

        saw_object
    }

    /// 转储里只有方法名、没有 C++ 签名（只有方法表的 script.json；按 registration 合成的泛型实例）：签名就是 metadata 里
    /// 那个方法定义的——是否静态、各形参与返回值的类型；泛型实例把 VAR / MVAR 代成它的类 / 方法实参。
    /// 方法定义按合成时记下的下标，或按 token + 名字 + 所有者 + 镜像唯一认出。
    /// 完全共享（`__Il2CppFullySharedGenericType` / `__Il2CppFullySharedGenericStructType`）的实例也按同一套
    /// metadata 签名推导出形参与返回值类型：开放的 `T` 与布局随 `T` 变的值类型经 `IAbiLayoutClassifier.ClassifyParameter`
    /// 自动归为单指针（1 GPR），具体实参按正常 AAPCS64 分配，返回值若走 `il2cppRetVal` 则由 `ReturnsThroughSharedBuffer` 绑定隐藏返回槽。
    /// (C# `private bool TryMetadataSignature(...)`.)
    fn try_metadata_signature(
        &self,
        record: &ScriptMethodRecord,
    ) -> Option<(ScriptParsedSignature, EvidenceSet)> {
        let definition = self.metadata_definition(record)?;
        let is_static = definition.value.is_static?;
        // 没有形参的方法（GetComponent<T>()、FindObjectOfType<T>()）metadata 里不建形参类型表，是空表不是「不知道」。
        // C# compares `(ParameterTypeIndices.IsDefault ? 0 : Length)` with
        // `Math.Max(0, Parameters.Count)`; the Rust `Vec` has no default
        // state, so an empty table reads as length 0, exactly the
        // `IsDefault` arm.
        if definition.value.parameter_type_indices.len()
            != definition.value.parameters.count.max(0) as usize
        {
            return None;
        }

        let evidence = definition.evidence.add(derived_evidence(
            "parity.metadata-signature",
            "转储没有 C++ 签名：按 metadata 方法定义（含泛型实参代换）得出调用签名",
            record.address,
        ));
        let proof = evidence.clone();
        let names = &definition.value.parameter_names;
        let parameters: Vec<ScriptParsedParameter> = definition
            .value
            .parameter_type_indices
            .iter()
            .enumerate()
            .map(|(index, type_index)| ScriptParsedParameter {
                name: names
                    .get(index)
                    .cloned()
                    .unwrap_or_else(|| format!("p{index}")),
                type_text: String::new(),
                ty: self.fallback.resolve_instantiated_type(
                    *type_index,
                    &record.class_arguments,
                    &record.method_arguments,
                    &proof,
                ),
            })
            .collect();
        if parameters
            .iter()
            .any(|parameter| matches!(parameter.ty, TypeConstraint::Unknown { .. }))
        {
            return None;
        }

        let return_type = match definition.value.return_type_index {
            Some(return_index) => self.fallback.resolve_instantiated_type(
                return_index,
                &record.class_arguments,
                &record.method_arguments,
                &proof,
            ),
            None => TypeConstraint::Unknown {
                evidence: proof.clone(),
            },
        };
        Some((
            ScriptParsedSignature {
                is_static,
                return_type,
                return_type_text: String::new(),
                parameters: Arc::from(parameters),
            },
            evidence,
        ))
    }

    /// 共享泛型实例（`SetEase<object>`）的入口按地址在 metadata 里找不到方法定义，调用点只有 C++ 签名：枚举形参成了
    /// `int32_t`，`SetEase(tween, 27)` 编不过（CS1503）。按 token / 名字 / 所属类型认出 metadata 方法定义，取它声明的枚举形参
    /// （与 C++ 签名的合并照 `Preferred`）；别的位置是 Unknown（照旧用 C++ 签名）——不取类型形参，就不会把 T 带进调用点。
    /// 认不出定义、形参个数对不上时是空表。
    /// (C# `internal ImmutableArray<TypeConstraint> DeclaredEnumParameters(...)`.)
    pub fn declared_enum_parameters(
        &self,
        record: &ScriptMethodRecord,
        signature: &ScriptParsedSignature,
    ) -> Arc<[TypeConstraint]> {
        let Some(definition) = self.metadata_definition(record) else {
            return Arc::from(Vec::<TypeConstraint>::new());
        };
        if definition.value.parameter_type_indices.is_empty()
            || definition.value.parameter_type_indices.len() != signature.parameters.len()
        {
            return Arc::from(Vec::<TypeConstraint>::new());
        }

        Arc::from(
            definition
                .value
                .parameter_type_indices
                .iter()
                .map(|type_index| {
                    let declared = self.fallback.resolve_instantiated_type(
                        *type_index,
                        &record.class_arguments,
                        &record.method_arguments,
                        &definition.evidence,
                    );
                    if matches!(declared, TypeConstraint::ManagedValue { .. })
                        && fallback_is_enum_value(&self.fallback, &declared)
                    {
                        declared
                    } else {
                        TypeConstraint::Unknown {
                            evidence: definition.evidence.clone(),
                        }
                    }
                })
                .collect::<Vec<_>>(),
        )
    }

    /// 返回位上的同一件事（见 `declared_enum_parameters`）：共享泛型实例的入口按地址在 metadata 里找不到方法定义，调用点只有 C++ 签名，
    /// 枚举返回值成了 `int32_t`（`AsyncOperationHandle<T>.Status` 读出来是 int，`handle.Status != 1` 编不过，CS0019）。
    /// 记录认得出的方法定义在返回位上写的就是一个枚举定义（ELEMENT_TYPE_VALUETYPE，不是类型形参代出来的——那是共享实例的占位）时给出它；
    /// 与 C++ 签名的合并照 `Preferred`：身份取枚举，宽度取 C++ 的整数，寄存器上本来就是底层整数，ABI 不变。
    /// (C# `internal TypeConstraint? DeclaredEnumReturn(ScriptMethodRecord record)`.)
    pub fn declared_enum_return(&self, record: &ScriptMethodRecord) -> Option<TypeConstraint> {
        let definition = self.metadata_definition(record)?;
        let index = definition.value.return_type_index?;
        let model = self.facts.type_models().get(&index)?;
        if model.value.kind != 0x11 {
            return None;
        }
        let declared = self.fallback.resolve_instantiated_type(
            index,
            &record.class_arguments,
            &record.method_arguments,
            &definition.evidence,
        );
        if matches!(declared, TypeConstraint::ManagedValue { .. })
            && fallback_is_enum_value(&self.fallback, &declared)
        {
            Some(declared)
        } else {
            None
        }
    }

    /// 按记录认出的 metadata 方法定义的各形参类型（泛型实例按记录的类 / 方法实参代换）。认不出定义、形参个数对不上时是空表。
    /// (C# `internal ImmutableArray<TypeConstraint> DeclaredParameters(...)`.)
    pub fn declared_parameters(
        &self,
        record: &ScriptMethodRecord,
        signature: &ScriptParsedSignature,
    ) -> Arc<[TypeConstraint]> {
        let Some(definition) = self.metadata_definition(record) else {
            return Arc::from(Vec::<TypeConstraint>::new());
        };
        if definition.value.parameter_type_indices.is_empty()
            || definition.value.parameter_type_indices.len() != signature.parameters.len()
        {
            return Arc::from(Vec::<TypeConstraint>::new());
        }

        Arc::from(
            definition
                .value
                .parameter_type_indices
                .iter()
                .map(|type_index| {
                    self.fallback.resolve_instantiated_type(
                        *type_index,
                        &record.class_arguments,
                        &record.method_arguments,
                        &definition.evidence,
                    )
                })
                .collect::<Vec<_>>(),
        )
    }

    /// C# `private ProvenFact<MethodDefinition>? MetadataDefinition(ScriptMethodRecord record)`.
    fn metadata_definition(
        &self,
        record: &ScriptMethodRecord,
    ) -> Option<ProvenFact<MethodDefinition>> {
        if let Some(index) = record.method_definition_index {
            return self.facts.methods().get(&index).cloned();
        }

        let method = record.method();
        let mut name: &str = &method.name;
        if let Some(generic) = name.find('<')
            && generic > 0
        {
            name = &name[..generic];
        }

        let candidates: Vec<ProvenFact<MethodDefinition>> = self
            .facts
            .find_methods(record.token, name)
            .into_iter()
            .filter(|candidate| {
                if !candidate.can_rewrite() {
                    return false;
                }
                let Some(owner) = self
                    .facts
                    .types()
                    .get(&candidate.value.declaring_type_index)
                else {
                    return false;
                };
                if !owner.can_rewrite() || owner.value.assembly_name != record.image_name {
                    return false;
                }
                let mut expected_owner = owner.value.clone();
                expected_owner.name = without_arity(&owner.value.name).to_string();
                owner_matches(
                    &strip_printed_arguments(&method.declaring_type),
                    &expected_owner,
                )
            })
            .collect();
        if candidates.len() == 1 {
            candidates.into_iter().next()
        } else {
            None
        }
    }

    /// C# `private bool TryMetadataProof(ScriptMethodRecord record, out EvidenceSet evidence)`.
    fn try_metadata_proof(&self, record: &ScriptMethodRecord) -> Option<EvidenceSet> {
        let method = record.method();
        let identity_candidates: Vec<ProvenFact<MethodDefinition>> = self
            .facts
            .find_methods(record.token, &method.name)
            .into_iter()
            .filter(|candidate| {
                candidate.can_rewrite() && candidate.value.native_address == Some(record.address)
            })
            .collect();
        let owner_candidates: Vec<ProvenFact<MethodDefinition>> = identity_candidates
            .iter()
            .filter(|candidate| {
                self.facts
                    .types()
                    .get(&candidate.value.declaring_type_index)
                    .is_some_and(|owner| {
                        owner.can_rewrite() && owner_matches(&method.declaring_type, &owner.value)
                    })
            })
            .cloned()
            .collect();
        let candidates: Vec<ProvenFact<MethodDefinition>> = if !owner_candidates.is_empty() {
            owner_candidates
        } else if identity_candidates.len() == 1 {
            identity_candidates
        } else {
            Vec::new()
        };
        if candidates.len() != 1 {
            return None;
        }

        Some(candidates[0].evidence.add(derived_evidence(
            "parity.script-signature",
            "token/name/type/native address 已由 metadata 与完整 module 指针序交叉验证",
            record.address,
        )))
    }
}

/// metadata 的定义名带 arity（`List`1`），去掉末尾实参的转储名不带。
/// (C# `private static string WithoutArity(string name)`.)
fn without_arity(name: &str) -> &str {
    match name.find('`') {
        Some(tick) if tick > 0 => &name[..tick],
        _ => name,
    }
}

/// 转储写的泛型实例所有者 `List<int>` 对的是定义 `List`1`：比名字前去掉末尾那组实参。
/// (C# `private static TypeKey StripPrintedArguments(TypeKey type)`.)
fn strip_printed_arguments(ty: &TypeKey) -> TypeKey {
    match PrintedGenericTypeKeys::try_parse(ty) {
        Some(constructed) => constructed.definition(),
        None => ty.clone(),
    }
}

/// C# `private static bool OwnerMatches(TypeKey scriptType, TypeDefinition metadataType)`.
fn owner_matches(script_type: &TypeKey, metadata_type: &TypeDefinition) -> bool {
    if metadata_type.namespace.as_str() == &*script_type.namespace
        && metadata_type.name.as_str() == &*script_type.name
    {
        return true;
    }

    let script_name = if script_type.namespace.trim().is_empty() {
        script_type.name.to_string()
    } else {
        format!("{}.{}", script_type.namespace, script_type.name)
    };
    let metadata_name = if metadata_type.namespace.trim().is_empty() {
        metadata_type.name.clone()
    } else {
        format!("{}.{}", metadata_type.namespace, metadata_type.name)
    };
    script_name.ends_with(&format!(".{metadata_name}"))
}

impl ScriptSignatureTypeModel {
    /// C# `private ScriptParsedSignature RefineManagedTypes(...)`.
    fn refine_managed_types(
        &self,
        signature: &ScriptParsedSignature,
        evidence: &EvidenceSet,
        record: &ScriptMethodRecord,
    ) -> ScriptParsedSignature {
        ScriptParsedSignature {
            is_static: signature.is_static,
            // 返回类型位置用带外层链的嵌套键。实测：光杆键会让 9–16 字节的嵌套结构体返回被
            // 判成 sret（>16 字节的间接返回），一整族 runtime.structure_return 就是这么来的
            // （game_1：14 处 → 0，7 个 getter 恢复成 `return this.m_Settings`）。
            return_type: self.returned_address(
                &self.refine_managed_type(
                    &signature.return_type,
                    &signature.return_type_text,
                    evidence,
                    true,
                ),
                &signature.return_type_text,
                record,
            ),
            return_type_text: signature.return_type_text.clone(),
            // 形参位置同样用带外层链的嵌套键：光杆键（"Entry"）会撞上别处同名的嵌套结构体，字段按错的布局解
            // （game_2 StaticShadowMapCache::Store 曾写出 `entry.key`），帧槽的类型也和调用侧对不上
            // （TerrainGLBExporter.CollectMeshEntries 的 List.Add 因此折不回去）。量出真实布局之后，按值拷贝的
            // 那几段（`ldp q0, q1` 每路 16 字节）由推类型、StackByRefFolding、PiecewiseCopyFolding、UnknownStoreFolding
            // 按访存宽度处理，不会再被拆成单字段。
            parameters: Arc::from(
                signature
                    .parameters
                    .iter()
                    .map(|parameter| ScriptParsedParameter {
                        name: parameter.name.clone(),
                        type_text: parameter.type_text.clone(),
                        ty: self.refine_managed_type(
                            &parameter.ty,
                            &parameter.type_text,
                            evidence,
                            true,
                        ),
                    })
                    .collect::<Vec<_>>(),
            ),
        }
    }

    /// 返回位上指向值类型的指针（C++ 的 `T_o*`，T 是值类型）交回来的是一处 T 的地址，不是对象引用：值类型的对象引用只有装箱一种，
    /// 那在 C++ 里是 `Il2CppObject*`。与 `Foo_o**`（对一枚引用的 byref，见 `parse_type`）是同一件事——
    /// C++ 的指针层数减去类型自己占的那一层（引用类型一层、值类型零层），剩下的才是托管签名里的间接层。
    /// 按引用类型定型的话，接结果的局部到后面会按类型键改成「一颗 T」，经它的写（`M().Value = v`）就成了对局部的赋值，写丢了
    /// （`SharedStatic<TypeIndex>.Data` 这类共享泛型实例按入口地址找不到方法定义，调用点只有这份 C++ 签名）。
    /// 是 byref 还是非托管指针（`T*`）C++ 里分不出：按记录认得出的 metadata 方法定义说返回的是指针（ELEMENT_TYPE_PTR）时不动，
    /// 其余按 byref（方向 C++ 里看不出，按 ref，与 `Foo_o**` 同一口径）。
    /// (C# `private TypeConstraint ReturnedAddress(...)`.)
    fn returned_address(
        &self,
        refined: &TypeConstraint,
        cpp_type: &str,
        record: &ScriptMethodRecord,
    ) -> TypeConstraint {
        let TypeConstraint::ManagedReference {
            ty: Some(returned),
            evidence: reference_evidence,
            ..
        } = refined
        else {
            return refined.clone();
        };
        if ManagedArrayType::rank_of_name(&returned.name) > 0
            || cpp_type.matches('*').count() != 1
            || fallback_is_value_type(&self.fallback, returned) != Some(true)
        {
            return refined.clone();
        }

        if let Some(definition) = self.metadata_definition(record)
            && let Some(declared) = definition.value.return_type_index
            && let Some(model) = self.facts.type_models().get(&declared)
            && model.value.kind == 0x0F
        {
            return refined.clone();
        }

        TypeConstraint::ManagedByRef {
            ty: Some(returned.clone()),
            evidence: reference_evidence.clone(),
            direction: ByRefDirection::Ref,
            erased_reference: false,
        }
    }

    /// C# `private TypeConstraint RefineManagedType(TypeConstraint type,
    /// string cppType, EvidenceSet evidence, bool nestedKeys)`.
    fn refine_managed_type(
        &self,
        ty: &TypeConstraint,
        cpp_type: &str,
        evidence: &EvidenceSet,
        nested_keys: bool,
    ) -> TypeConstraint {
        let stripped = cpp_type.replace("const", "").trim().to_string();
        let by_value_struct = !stripped.contains('*') && stripped.ends_with("_o");
        if matches!(ty, TypeConstraint::Unknown { .. }) && !by_value_struct {
            return ty.clone();
        }

        // 对托管引用的 byref（`Foo_o**`）：元素按去掉一层 `*` 的那个名字细化。
        if let TypeConstraint::ManagedByRef {
            ty: None,
            evidence: byref_evidence,
            direction,
            erased_reference,
        } = ty
        {
            let compact = stripped.replace(' ', "");
            if compact.ends_with("**") {
                let element_type = &compact[..compact.len() - 1];
                return match self.refine_managed_type(
                    &TypeConstraint::ManagedReference {
                        ty: None,
                        evidence: evidence.clone(),
                    },
                    element_type,
                    evidence,
                    nested_keys,
                ) {
                    TypeConstraint::ManagedReference {
                        ty: Some(element), ..
                    } => TypeConstraint::ManagedByRef {
                        ty: Some(element),
                        evidence: byref_evidence.clone(),
                        direction: *direction,
                        erased_reference: *erased_reference,
                    },
                    _ => ty.clone(),
                };
            }
        }

        if !matches!(
            ty,
            TypeConstraint::ManagedReference { ty: None, .. } | TypeConstraint::Unknown { .. }
        ) {
            return ty.clone();
        }

        let mut normalized = cpp_type
            .replace("const", "")
            .replace('*', "")
            .trim()
            .to_string();
        let mut is_array = false;
        if normalized.ends_with("_o") {
            normalized.truncate(normalized.len() - 2);
        } else if normalized.ends_with("_array") {
            // `Char_array*` 说的是 `char[]`，名字部分是元素类型。丢掉数组这一层，
            // 后面 `arr.Length`、`arr[i]` 就都认不出来了——那两处都要求类型是数组。
            normalized.truncate(normalized.len() - 6);
            is_array = true;
        }

        let mut matches = self.match_cpp_type_name(&normalized);
        if matches.len() != 1 {
            let shared = normalized.trim_end_matches('_');
            if shared.ends_with("_T") {
                matches = self.match_cpp_type_name(&format!("{}`1", &shared[..shared.len() - 2]));
            }
        }

        // Il2CppDumper 把按值返回的泛型结构写成
        // `Outer_Inner_arg1__arg2__o`（没有 `*`）。共享方法的 metadata 返回类型
        // 仍是形参 T、被收成引用，AAPCS64 却用 x0+x1 交回 9–16 字节的值。
        // 对上定义才换成构造后的值类型；对不上保持原来的类型。
        if matches.len() != 1
            && by_value_struct
            && let Some(generic_value) = self.try_cpp_generic_value_type(&normalized, evidence)
        {
            return generic_value;
        }

        if matches.len() != 1 {
            return ty.clone();
        }

        // 键带不带外层链由调用位置决定（见 RefineManagedTypes）。带链时走 DeclaringKey：
        // metadata 里嵌套类型的 namespace 位是空的，拿 Name/Namespace 拼出来是「Settings」
        // 这种光杆键，会和同名嵌套结构体（一个游戏里二十来个 Settings/Enumerator）撞车，
        // 解析器只能按名字挑一个，ABI 体积、字段偏移、HFA 判定全跟着错。
        let resolved = if nested_keys {
            self.declaring_key(&matches[0].value)
        } else {
            TypeKey::new(
                matches[0].value.assembly_name.clone(),
                matches[0].value.namespace.clone(),
                matches[0].value.name.clone(),
            )
        };
        if by_value_struct {
            return TypeConstraint::ManagedValue {
                ty: resolved,
                evidence: evidence.union(&matches[0].evidence),
            };
        }

        TypeConstraint::ManagedReference {
            ty: Some(if is_array {
                with_name(&resolved, format!("{}[]", resolved.name))
            } else {
                resolved
            }),
            evidence: evidence.union(&matches[0].evidence),
        }
    }

    /// C++ 签名里的类型名（`Namespace_Type_o`）→ metadata 类型。每次调用都扫一遍全部类型、
    /// 逐个拼名字是 O(类型数)，一个方法里几百个调用点、每个几个形参就是几分钟；按规范化全名建
    /// 一次索引，类型表条数变了再重建。采用不可变快照原子发布，消除 ARM64 弱内存序可见性竞态。
    /// (C# `private ProvenFact<TypeDefinition>[] MatchCppTypeName(string normalized)`.)
    fn match_cpp_type_name(&self, normalized: &str) -> Arc<[ProvenFact<TypeDefinition>]> {
        let count = self.facts.types().len();
        let snapshot = {
            let guard = self
                .cpp_type_name_snapshot
                .lock()
                .expect("cpp type name snapshot poisoned");
            guard
                .as_ref()
                .filter(|snapshot| snapshot.version == count)
                .cloned()
        };
        let snapshot = match snapshot {
            Some(snapshot) => snapshot,
            None => {
                let mut index: HashMap<String, Vec<ProvenFact<TypeDefinition>>> = HashMap::new();
                for candidate in self.facts.types().values() {
                    if !candidate.can_rewrite() {
                        continue;
                    }
                    let full_name = if candidate.value.namespace.trim().is_empty() {
                        candidate.value.name.clone()
                    } else {
                        format!("{}.{}", candidate.value.namespace, candidate.value.name)
                    };
                    let key = full_name
                        .replace('.', "_")
                        .replace('/', "_")
                        .replace('+', "_");
                    add_cpp_name(&mut index, key.clone(), candidate.clone());
                    let nested = self.cpp_identifier(&candidate.value);
                    if nested != key {
                        add_cpp_name(&mut index, nested, candidate.clone());
                    }
                }
                let built = Arc::new(CppTypeNameSnapshot {
                    version: count,
                    index: index
                        .into_iter()
                        .map(|(key, value)| (key, Arc::from(value)))
                        .collect(),
                });
                let mut guard = self
                    .cpp_type_name_snapshot
                    .lock()
                    .expect("cpp type name snapshot poisoned");
                *guard = Some(built.clone());
                built
            }
        };

        snapshot
            .index
            .get(normalized)
            .cloned()
            .unwrap_or_else(|| Arc::from(Vec::<ProvenFact<TypeDefinition>>::new()))
    }

    /// 嵌套类型的 metadata 命名空间是空的，C++ 名却把外层拼在前面：
    /// `GameSerializationData_Data`2`。最外层的命名空间仍用下划线展开。
    /// (C# `private string CppIdentifier(TypeDefinition definition)`.)
    fn cpp_identifier(&self, definition: &TypeDefinition) -> String {
        let (mut names, outermost) = self.declaring_chain(definition);
        names.reverse();
        let mut joined = names.join("_");
        if !outermost.namespace.is_empty() {
            joined = format!(
                "{}_{joined}",
                outermost
                    .namespace
                    .replace('.', "_")
                    .replace('/', "_")
                    .replace('+', "_")
            );
        }
        joined
    }

    /// `Outer_Name_arg1__arg2__o` 去掉 `_o` 之后还留着 `>` 变成的尾下划线。
    /// 实参之间是 `__`，第一个实参和类型名之间是单个 `_`。从右往左切，
    /// 直到前缀对上 arity 相符的值类型定义。
    /// (C# `private bool TryCppGenericValueType(...)`.)
    fn try_cpp_generic_value_type(
        &self,
        without_object_suffix: &str,
        evidence: &EvidenceSet,
    ) -> Option<TypeConstraint> {
        if !without_object_suffix.ends_with('_') {
            return None;
        }

        let body = &without_object_suffix[..without_object_suffix.len() - 1];
        if body.is_empty() || body.contains("___") {
            return None;
        }

        let parts: Vec<&str> = body.split("__").collect();
        if parts.iter().any(|part| part.is_empty()) {
            return None;
        }

        let head = parts[0];
        let mut cut = head.rfind('_').filter(|position| *position > 0);
        while let Some(cut_position) = cut {
            let prefix = &head[..cut_position];
            let first = &head[cut_position + 1..];
            let matches = self.match_cpp_type_name(&format!("{}`{}", prefix, parts.len()));
            if matches.len() == 1 && self.is_value_type_definition(&matches[0].value) {
                let mut arguments: Vec<TypeKey> = Vec::with_capacity(parts.len());
                let mut matched = true;
                match self.try_cpp_type_token(first) {
                    Some(key) => arguments.push(key),
                    None => matched = false,
                }
                if matched {
                    for part in &parts[1..] {
                        match self.try_cpp_type_token(part) {
                            Some(key) => arguments.push(key),
                            None => {
                                matched = false;
                                break;
                            }
                        }
                    }
                }

                if matched {
                    let mut key = self.declaring_key(&matches[0].value);
                    key.generic_arguments = Arc::from(arguments);
                    return Some(TypeConstraint::ManagedValue {
                        ty: key,
                        evidence: evidence.union(&matches[0].evidence),
                    });
                }
            }

            cut = head[..cut_position]
                .rfind('_')
                .filter(|position| *position > 0);
        }

        None
    }

    /// C# `private bool IsValueTypeDefinition(TypeDefinition definition)`.
    fn is_value_type_definition(&self, definition: &TypeDefinition) -> bool {
        if let Some(flag) = definition.is_value_type_flag {
            return flag;
        }

        fallback_is_value_type(&self.fallback, &self.declaring_key(definition)) == Some(true)
    }

    /// 类型键带上外层链（嵌套类型的 namespace 位里放外层全名拼出的前缀）。
    /// (C# `private TypeKey DeclaringKey(TypeDefinition definition)`.)
    fn declaring_key(&self, definition: &TypeDefinition) -> TypeKey {
        let (mut names, outermost) = self.declaring_chain(definition);
        names.reverse();
        let mut ns = outermost.namespace.clone();
        if names.len() > 1 {
            let parent_name = names[..names.len() - 1].join(".");
            ns = if ns.is_empty() {
                parent_name
            } else {
                format!("{ns}.{parent_name}")
            };
        }

        TypeKey::new(
            outermost.assembly_name.clone(),
            ns,
            names[names.len() - 1].clone(),
        )
    }

    /// 从定义出发沿 `DeclaringTypeIndex` 往外走（至多 8 层，C# 的 guard），
    /// 返回由内向外的名字链与最外层定义。
    fn declaring_chain(&self, definition: &TypeDefinition) -> (Vec<String>, TypeDefinition) {
        let mut names: Vec<String> = Vec::new();
        let mut current = definition.clone();
        for _ in 0..8 {
            names.push(current.name.clone());
            let Some(outer) = current.declaring_type_index else {
                break;
            };
            if outer == current.index {
                break;
            }
            let Some(parent) = self.facts.types().get(&outer) else {
                break;
            };
            if !parent.can_rewrite() {
                break;
            }
            current = parent.value.clone();
        }
        (names, current)
    }

    /// C++ 实参里的基元用 C# 关键字（`int`、`object`）。其余名字先按全名对，
    /// 再按唯一的后缀对（`Vector2` → `UnityEngine_Vector2`）。不止一个就不猜。
    /// (C# `private bool TryCppTypeToken(string token, out TypeKey key)`.)
    fn try_cpp_type_token(&self, token: &str) -> Option<TypeKey> {
        if token.is_empty() || token == "T" {
            return None;
        }

        let keyword = match token {
            "object" | "Object" => "Object",
            "string" | "String" => "String",
            "bool" | "Boolean" => "Boolean",
            "byte" | "Byte" => "Byte",
            "sbyte" | "SByte" => "SByte",
            "char" | "Char" => "Char",
            "short" | "Int16" => "Int16",
            "ushort" | "UInt16" => "UInt16",
            "int" | "Int32" => "Int32",
            "uint" | "UInt32" => "UInt32",
            "long" | "Int64" => "Int64",
            "ulong" | "UInt64" => "UInt64",
            "float" | "Single" => "Single",
            "double" | "Double" => "Double",
            _ => "",
        };
        if !keyword.is_empty() {
            return Some(TypeKey::new("System.Private.CoreLib", "System", keyword));
        }

        let matches = self.match_cpp_type_name(token);
        if matches.len() == 1 {
            return Some(self.declaring_key(&matches[0].value));
        }

        let mut found: Option<TypeDefinition> = None;
        let suffix = format!("_{token}");
        for candidate in self.facts.types().values() {
            if !candidate.can_rewrite() {
                continue;
            }

            let identifier = self.cpp_identifier(&candidate.value);
            if identifier != token && !identifier.ends_with(&suffix) {
                continue;
            }

            if found.is_some() {
                return None;
            }

            found = Some(candidate.value.clone());
        }

        found
            .as_ref()
            .map(|definition| self.declaring_key(definition))
    }
}

/// C# `private static void AddCppName(...)`.
fn add_cpp_name(
    index: &mut HashMap<String, Vec<ProvenFact<TypeDefinition>>>,
    key: String,
    candidate: ProvenFact<TypeDefinition>,
) {
    let list = index.entry(key).or_default();
    if list
        .iter()
        .any(|item| item.value.index == candidate.value.index)
    {
        return;
    }
    list.push(candidate);
}

// ---------- Fallback bridges (NOTE(port), see module header) ----------

/// C# `FactDbSemanticAdapters.IsValueType(TypeKey owner, TypeKey? context = null)`;
/// the Rust face is the `IInstanceFieldLookup` trait method.
fn fallback_is_value_type(fallback: &FactDbSemanticAdapters, key: &TypeKey) -> Option<bool> {
    IInstanceFieldLookup::is_value_type(fallback, key, None)
}

/// C# `FactDbSemanticAdapters.IsEnumValue(TypeConstraint)` =
/// `IsEnumTypedField`: an `Enum` constraint, or a `ManagedValue` whose unique
/// metadata definition's parent is `System.Enum`.
/// NOTE(port): canonical face to expose in `khymics-passes` is
/// `pub fn is_enum_value(&self, ty: &TypeConstraint) -> bool` on
/// `FactDbSemanticAdapters` (it also consults the host `EnumFlags` callback,
/// which has no Rust slot yet).
fn fallback_is_enum_value(fallback: &FactDbSemanticAdapters, ty: &TypeConstraint) -> bool {
    match ty {
        TypeConstraint::Enum { .. } => true,
        TypeConstraint::ManagedValue { ty: key, .. } => fallback
            .match_unique_type(key)
            .is_some_and(|definition| fallback.is_enum_type_definition(&definition.value)),
        _ => false,
    }
}

/// C# `FactDbSemanticAdapters.ManagedTypeAt(int)` =
/// `ManagedTypeOf(ResolveType(index))`, where `ManagedTypeOf` keeps only
/// `ManagedReference`/`ManagedByRef` (their `Type`, possibly null) and
/// `ManagedValue` (its `Type`).
/// NOTE(port): canonical face to expose in `khymics-passes` is
/// `pub fn managed_type_at(&self, type_index: i32) -> Option<TypeKey>`;
/// `resolve_instantiated_type` with empty argument lists loses the bare
/// VAR/MVAR key that C#'s `ResolveType` returns.
fn fallback_managed_type_at(fallback: &FactDbSemanticAdapters, type_index: i32) -> Option<TypeKey> {
    // C# `_fallback.ManagedTypeAt(argument)` — canonical `FactDbSemanticAdapters::managed_type_at`
    // (`ManagedTypeOf(ResolveType(index))`; `resolve_instantiated_type` with empty
    // argument lists would lose the bare VAR/MVAR key that C# `ResolveType` returns).
    fallback.managed_type_at(type_index)
}

/// Mirror of the private `FullySharedGenericAbi.IsOpenSharedReturn` (the Rust
/// port keeps it private there; `returns_by_hidden_buffer` is its public
/// wrapper but additionally requires a fully-shared *method key*).
fn is_open_shared_return_local(ty: &TypeConstraint) -> bool {
    match ty {
        TypeConstraint::ManagedReference { ty: Some(key), .. } => {
            khymics_passes::semantics::fully_shared_generic_abi::is_type_parameter(key)
                || (!ManagedArrayType::is_array_key(key)
                    && (FullySharedGenericAbi::contains_marker(Some(&key.name))
                        || FullySharedGenericAbi::contains_marker(Some(&key.namespace))))
        }
        TypeConstraint::ManagedValue { ty: key, .. } => {
            khymics_passes::semantics::fully_shared_generic_abi::is_type_parameter(key)
                || FullySharedGenericAbi::layout_varies_with_shared(key)
        }
        _ => false,
    }
}

/// Bridges the two C# `ReturnsThroughSharedBuffer` overloads.
/// NOTE(port): canonical faces to expose in `khymics-passes` are
/// `pub fn returns_through_shared_buffer(&self, method: &MethodKey,
/// return_type: &TypeConstraint, return_type_index: Option<i32>,
/// entry_address: Option<u64>) -> bool` (widening the existing
/// `pub(crate) returns_through_shared_buffer_model` to `pub`) plus the two
/// C# overload shapes. The index branch here approximates
/// `LayoutDependsOnGenericParameter` (private in the adapters): the already
/// instantiated return type is checked with `IsOpenSharedReturn`, and when
/// instantiation could not resolve it (`Unknown`) the index's own key is
/// probed for a bare parameter / shared placeholder / varying layout. The
/// no-index branch skips C#'s `IsReferenceConstrainedInMethod` exclusion
/// (also `pub(crate)` there: `is_reference_constrained_in_method`), so a
/// reference-constrained bare `T` return is reported as buffered here where
/// C# reports register return.
fn returns_through_shared_buffer_local(
    fallback: &FactDbSemanticAdapters,
    method: &MethodKey,
    return_type: &TypeConstraint,
    return_type_index: Option<i32>,
    record: &ScriptMethodRecord,
    _evidence: &EvidenceSet,
) -> bool {
    if matches!(&*method.name, ".ctor" | ".cctor")
        || matches!(return_type, TypeConstraint::ManagedByRef { .. })
    {
        return false;
    }

    // C# `IsFullySharedEntry` over the entry's registered instance arguments;
    // this port's only source for those arguments is the record itself.
    let fully_shared_entry = record
        .class_arguments
        .iter()
        .chain(record.method_arguments.iter())
        .any(|argument| {
            fallback_managed_type_at(fallback, *argument)
                .is_some_and(|key| FullySharedGenericAbi::is_fully_shared_generic_type(&key))
        });
    if !FullySharedGenericAbi::is_fully_shared_generic_method(method) && !fully_shared_entry {
        return false;
    }

    if let Some(index) = return_type_index {
        if is_open_shared_return_local(return_type) {
            return true;
        }
        if matches!(return_type, TypeConstraint::Unknown { .. })
            && let Some(key) = fallback.type_key_for_type_index(index)
        {
            return khymics_passes::semantics::fully_shared_generic_abi::is_type_parameter(&key)
                || FullySharedGenericAbi::is_fully_shared_generic_type(&key)
                || FullySharedGenericAbi::layout_varies_with_shared(&key);
        }
        return false;
    }

    is_open_shared_return_local(return_type)
}

/// Bridges C# `FactDbSemanticAdapters.CallSiteMethodUsages`: collect, for
/// the first eight direct-call register inputs (x0–x7), the method keys that
/// a `MetadataUsage` producer proves for `MethodInfo*` slots, so a shared
/// entry (LLD ICF merges, several generic instantiations on one pointer) can
/// be disambiguated by the call site's actual argument.
/// NOTE(port): canonical face to expose in `khymics-passes` is
/// `pub fn call_site_method_usages(&self, method: &SsaMethod,
/// operation: &SsaOperation) -> Arc<[MethodKey]>`. This bridge follows
/// single-input producer chains only; it omits C#'s `PhiWeb.TryAgree`
/// agreement across phi webs (a phi input stops the walk) and the
/// `PassedFirstArgument` call passthrough branch.
fn call_site_method_usages_local(
    fallback: &FactDbSemanticAdapters,
    method: &SsaMethod,
    call: &SsaOperation,
) -> Arc<[MethodKey]> {
    if call.inputs.is_empty() {
        return Arc::from(Vec::<MethodKey>::new());
    }

    let mut builder: Vec<MethodKey> = Vec::new();
    let limit = call.inputs.len().min(8);
    for input in &call.inputs[..limit] {
        let mut current = *input;
        let mut visited: Vec<SsaValueId> = Vec::new();
        let found = loop {
            if visited.contains(&current) {
                break None;
            }
            visited.push(current);
            let Some(producer) = find_producer(method, current) else {
                break None;
            };
            if let Some(usage) = IMetadataUsageResolver::resolve_usage(fallback, method, producer)
                && usage.can_rewrite()
                && usage.value.kind == MetadataUsageKind::Method
                && !usage.value.is_slot_address
                && let Some(found_method) = &usage.value.method
            {
                break Some(found_method.clone());
            }
            if producer.inputs.len() == 1 {
                current = producer.inputs[0];
                continue;
            }
            break None;
        };
        if let Some(found) = found
            && !builder.contains(&found)
        {
            builder.push(found);
        }
    }

    Arc::from(builder)
}

/// The (unique) operation producing `id`, if any.
fn find_producer(method: &SsaMethod, id: SsaValueId) -> Option<&SsaOperation> {
    method
        .blocks
        .values()
        .flat_map(|block| block.operations.iter())
        .find(|operation| operation.outputs.contains(&id))
}
