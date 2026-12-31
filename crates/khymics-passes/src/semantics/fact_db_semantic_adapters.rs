//! Port of `Khymics.Decompiler/Semantics/FactDbSemanticAdapters.cs`
//! (9293 lines in C#; this file is the struct + the trait-impl skeleton).
//! Sibling partials live in `fact_db_semantic_adapters_<suffix>.rs`, one per
//! C# partial file, as additional `impl` blocks on this type.
//!
//! NOTE(port): the per-method caches (`PerMethodCache<...>`) and
//! `SemanticDefinitions`/`SemanticCfg` foundation helpers are Wave-0
//! lead-owned and not yet ported; the memoisation fields below keep the C#
//! cache *shapes* (keyed by method) but the heavy resolution routines
//! (field-address decomposition, type-index resolution, HFA classification)
//! are deferred behind `NOTE(port)` at each site. Trait methods the C#
//! class overrides are listed in the F8 report as implemented vs defaulted.

use std::sync::{Arc, Mutex, OnceLock, Weak};

thread_local! {
    /// C# `_valueTypeHints`（`AsyncLocal`）：单线程下是适配器实例上的单槽，每颗方法降层
    /// 装自己的提示、嵌套降层按栈保存恢复。并行 worker 共用一个适配器，共享单槽会被别的
    /// worker 的降层覆盖（本方法此后取不到提示、退回机器类型，输出随调度变），按线程记。
    static VALUE_TYPE_HINTS: std::cell::RefCell<
        Option<(MethodKey, IndexMap<SsaValueId, TypeConstraint>)>,
    > = const { std::cell::RefCell::new(None) };
    /// C# `_usageRgctxDepth`：`usage_rgctx_instance` 的防递归深度。共享计数会被别的
    /// worker 的递归占满（上限 4，正好等于并行 worker 数），于是这边拿不到 rgctx 宿主、
    /// 调用解不出目标，输出随调度变。递归深度只对同一条调用链成立，按线程记。
    static USAGE_RGCTX_DEPTH: std::cell::Cell<i32> = const { std::cell::Cell::new(0) };
}

use indexmap::IndexMap;

use khymics_core::evidence::{EvidenceConfidence, EvidenceSet, ProvenFact};
use khymics_core::ir::{
    ByRefDirection, MachineOpcode, ManagedArrayType, MemoryRegion, PhiWeb, PhiWebStep,
    SemanticMethod, Signedness, SsaMethod, SsaOperation, SsaValue, SsaValueId, TypeConstraint,
    TypeConstraintShape,
};
use khymics_core::model::{FieldKey, MethodKey, TypeKey};
use khymics_frontend::disasm::aapcs64_models::{Aapcs64Type, Aapcs64TypeKind};
use khymics_frontend::metadata::custom_attribute_reader::CustomAttributeCatalog;
use khymics_frontend::metadata::fact_db::FactDb;
use khymics_frontend::metadata::fact_models::{
    FieldDefinition, MethodDefinition, TypeDefinition, TypeModel,
};
use khymics_frontend::profiles::Il2CppRuntimeLayout;

use super::fact_db_semantic_adapters_generic_layout::{
    GenericLayoutField, GenericValueLayoutInfo,
};
use crate::analysis::origins::{AddressKind, CallResultRoles, OriginScope};
use super::printed_generic_type_keys::PrintedGenericTypeKeys;
use super::semantic_resolvers::{
    AbiLayoutClassifier, CallTargetBinding, FieldOffsetBinding, GotBinding, ICallTargetResolver,
    IDeclaredFieldAccessibility, IFieldInitializerData, IFieldOffsetResolver, IGotResolver,
    IInitOnlyFieldLookup, IInlinedGetterLookup, IInstanceFieldLookup, IMetadataUsageResolver,
    IOperationAddressResolver, ISemanticTypeModel, IStaticFieldLookup, IUsageAddressLookup,
    IValueTypePartLookup, InstanceFieldBinding, MetadataUsageBinding, MetadataUsageKind,
    SemanticConstant, SemanticConstantValue, SemanticMethodModel, SemanticParameterModel,
    SemanticResolverSet, ValueTypeField, ValueTypeHintsAdapter,
};

/// `<c>FIELD_ATTRIBUTE_STATIC</c>`（il2cpp 源码 `<c>il2cpp-tabledefs.h</c>`）。字段的
/// static 修饰符存在它自己类型的 `<c>attrs</c>` 里，运行时也是这么判的。
pub const FIELD_ATTRIBUTE_STATIC: i32 = 0x0010;
/// `<c>FIELD_ATTRIBUTE_PUBLIC</c>`。
pub const FIELD_ATTRIBUTE_PUBLIC: i32 = 0x0006;
/// `<c>FIELD_ATTRIBUTE_FIELD_ACCESS_MASK</c>`。
pub const FIELD_ATTRIBUTE_FIELD_ACCESS_MASK: i32 = 0x0007;
/// `<c>FIELD_ATTRIBUTE_INIT_ONLY</c>`：C# 的 `<c>readonly</c>`。
pub const FIELD_ATTRIBUTE_INIT_ONLY: i32 = 0x0020;
/// `<c>FIELD_ATTRIBUTE_LITERAL</c>`。const 字段也标 static，偏移表里经常和真正的
/// 静态存储挤在 0，但它们不占 `<c>static_fields</c>`（值在 metadata 默认值里）。
pub const FIELD_ATTRIBUTE_LITERAL: i32 = 0x0040;
/// 沿字段链往回追的跳数上限。链在 SSA 里无环，这只是防病态输入。
pub const FIELD_CHAIN_LIMIT: i32 = 4;

type StringLiteralsFn = dyn Fn(u32) -> Option<ProvenFact<Arc<str>>> + Send + Sync;
type GotTargetsFn = dyn Fn(u64) -> Option<u64> + Send + Sync;
type ReadCodeFn = dyn Fn(u64) -> Option<u32> + Send + Sync;
type FunctionEndFn = dyn Fn(u64) -> Option<u64> + Send + Sync;
type ScriptTargetsFn = dyn Fn(u64) -> Option<Arc<[(Arc<str>, u32)]>> + Send + Sync;
type InstanceArgumentsFn = dyn Fn(u64) -> Option<(Arc<[i32]>, Arc<[i32]>)> + Send + Sync;

/// 类型名别名索引（`TypesMatchingUncached` / `TypesNamedLike` 的 `MatchesOwner` 全表扫描加速）：
/// 每个类型定义按名字的规范形、嵌套短名、泛型定义名、去元数名登记位置；查询时按 owner
/// 的别名取出候选，再交回 `MatchesOwner` 精确过滤，结果顺序按类型表原序保持。
pub(crate) struct TypeNameAliasIndex {
    version: i32,
    by_alias: rustc_hash::FxHashMap<String, Vec<usize>>,
    order: Vec<i32>,
}

/// SSA 定义索引的缓存键：C# `Definition` 用 `PerMethodCache<SsaMethod, ...>`。
/// Rust 借用的 SsaMethod 不能长期持有，用指针 + 结构摘要防地址复用。
pub(crate) static C_RF_STATIC: crate::prof::Counter = crate::prof::Counter::new("rf.static");
pub(crate) static C_RF_KLASS: crate::prof::Counter = crate::prof::Counter::new("rf.klass_ptr");
pub(crate) static C_RF_META: crate::prof::Counter = crate::prof::Counter::new("rf.meta_ptr");
pub(crate) static C_RF_REGISTER: crate::prof::Counter = crate::prof::Counter::new("rf.register_value");
pub(crate) static C_RF_DECOMPOSE: crate::prof::Counter = crate::prof::Counter::new("rf.decompose");
pub(crate) static C_RF_INTERIOR: crate::prof::Counter = crate::prof::Counter::new("rf.interior");
pub(crate) static C_RF_STACK: crate::prof::Counter = crate::prof::Counter::new("rf.stack");
pub(crate) static C_RF_IMAGE: crate::prof::Counter = crate::prof::Counter::new("rf.image");
pub(crate) static C_RF_HEADER: crate::prof::Counter = crate::prof::Counter::new("rf.header");
pub(crate) static C_RF_DECLARING: crate::prof::Counter = crate::prof::Counter::new("rf.declaring");
pub(crate) static C_RF_ARGDEP: crate::prof::Counter = crate::prof::Counter::new("rf.argdep");
pub(crate) static C_RF_FIND_FIELD: crate::prof::Counter = crate::prof::Counter::new("rf.find_field");
pub(crate) static C_RF_DESCENDANT: crate::prof::Counter = crate::prof::Counter::new("rf.descendant");
pub(crate) static C_RF_CANDIDATES: crate::prof::Counter = crate::prof::Counter::new("rf.candidates");
pub(crate) static C_RF_CLOSED_ARGS: crate::prof::Counter = crate::prof::Counter::new("rf.closed_args");
pub(crate) static C_RF_TYPEDEF: crate::prof::Counter = crate::prof::Counter::new("rf.typedef");
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct DefinitionIndexKey {
    method_ptr: usize,
    entry_address: Option<u64>,
    token: Option<u32>,
    blocks: usize,
    values: usize,
    first_block: Option<i32>,
    last_block: Option<i32>,
    first_op: Option<i32>,
    last_op: Option<i32>,
}

/// `FactDbSemanticAdapters` — C# 里一个同时实现全部 resolver trait 的类。
/// 通过 `Arc<FactDbSemanticAdapters>` 装进 `SemanticResolverSet`（`resolver_set`）。
/// 个别 C# 字段槽（如 `custom_attributes`）宿主尚未接线，见字段处 NOTE(port)。
#[allow(dead_code)]
pub struct FactDbSemanticAdapters {
    facts: Arc<FactDb>,
    default_is_static: bool,
    string_literals: Option<Arc<StringLiteralsFn>>,
    got_targets: Option<Arc<GotTargetsFn>>,
    runtime_layout: Option<Arc<Il2CppRuntimeLayout>>,
    read_code: Option<Arc<ReadCodeFn>>,
    function_end: Option<Arc<FunctionEndFn>>,
    script_targets: Option<Arc<ScriptTargetsFn>>,
    instance_arguments: Option<Arc<InstanceArgumentsFn>>,
    /// NOTE(port): C# `FieldRvaTable?` has no Rust frontend type yet; the
    /// agreed shape is `IFieldInitializerData` (`try_get(index, bytes)`).
    field_rva: Option<Arc<dyn IFieldInitializerData>>,
    /// C# `CustomAttributeCatalog?`：前端 `CustomAttributeCatalog::read`
    /// （无 graph 的缓存版，与会话侧同一份指针缓存）落盘后，会话经
    /// [`Self::set_custom_attributes`] 装入；槽由原先的不透明 `Arc<()>`
    /// 换型为真实 catalog（此前无人读写该槽，换型无破坏面）。
    custom_attributes: Mutex<Option<Arc<CustomAttributeCatalog<'static>>>>,
    /// C# `EnumFlags`（晚绑）：typedef 下标 → 是不是枚举（见
    /// [`Self::is_enum_type_definition`] 的回退支）。
    enum_flags: Mutex<Option<Arc<dyn Fn(i32) -> Option<bool> + Send + Sync>>>,
    /// C# `ByRefLikeFlags`（晚绑）：typedef 下标 → 是否为 `ref struct`
    /// （见 trait 实现 `is_by_ref_like`）。
    by_ref_like_flags: Mutex<Option<Arc<dyn Fn(i32) -> Option<bool> + Send + Sync>>>,
    /// `call_resolver` 是晚绑的（C# 属性 `CallResolver`）：宿主通常会装一个知道
    /// script.json 的实现（本类自己只认事实库里带地址的方法），而那个实现又要拿
    /// 本类当类型模型，构造上成环，只能事后装。
    call_resolver: Mutex<Option<Arc<dyn ICallTargetResolver>>>,
    // NOTE(port): C# `_valueTypeHints` 是单线程适配器的实例字段（`AsyncLocal` 语义）；
    // 并行 worker 共用一个适配器，按线程记，见 `VALUE_TYPE_HINTS`。
    type_chains: Mutex<IndexMap<TypeKey, Arc<[TypeKey]>>>,
    /// C# `_typeChainIndices`（FactDbSemanticAdapters.cs 5737–5758 的下标链缓存）。
    type_chain_indices: Arc<Mutex<IndexMap<i32, Arc<[i32]>>>>,
    type_definitions_by_name: Mutex<Option<IndexMap<String, i32>>>,
    /// C# `_ambiguousTypeNames`。与 `type_definitions_by_name` 一起建；
    /// 此前 `type_definition_by_name` 每次线性扫全类型表并 `format!`，是热路径。
    ambiguous_type_names: Mutex<rustc_hash::FxHashSet<String>>,
    methods_by_address_cache: Mutex<Option<IndexMap<u64, ProvenFact<MethodDefinition>>>>,
    /// C# `_methodsByAddressMulti`：同址多方法（泛型实例化共享代码）。
    methods_by_address_multi_cache:
        Mutex<Option<IndexMap<u64, Vec<ProvenFact<MethodDefinition>>>>>,
    /// C# `_methodsByTokenAndImage`：(程序集, token) → 唯一方法定义。
    methods_by_token_and_image_cache: Mutex<Option<Arc<IndexMap<(String, u32), ProvenFact<MethodDefinition>>>>>,
    /// C# `_methodIdentity`：token / 方法名 → 方法下标（按 FactDb 方法数失效）。
    method_identity_cache: Mutex<
        Option<(
            Arc<rustc_hash::FxHashMap<u32, Vec<i32>>>,
            Arc<rustc_hash::FxHashMap<String, Vec<i32>>>,
            usize,
        )>,
    >,
    /// C# `_genericHfaCache`：闭合泛型结构体的 HFA 分类缓存。
    generic_hfa_cache: Mutex<IndexMap<TypeKey, Option<Aapcs64Type>>>,
    inlined_getters: Mutex<Option<IndexMap<i32, IndexMap<String, MethodKey>>>>,
    inlined_setters: Mutex<Option<IndexMap<i32, IndexMap<String, MethodKey>>>>,
    wrapping_getters: Mutex<IndexMap<(TypeKey, TypeKey), Option<MethodKey>>>,
    method_return_types: Mutex<IndexMap<(MethodKey, bool), Option<TypeConstraint>>>,
    method_parameter_types: Mutex<IndexMap<(MethodKey, bool), Option<Arc<[TypeConstraint]>>>>,
    // NOTE(port): `ReturningNative` 作用域登记（原生地址 → 声明返回类型）是单线程下的
    // 作用域状态；并行 worker 共用一个适配器，按线程记，见 native_returns 分文件。
    /// C# `DefaultsAddress`（会话装上）。
    defaults_address: Mutex<Option<u64>>,
    /// C# `ReturnsFirstArgument`（会话装上，见 Binary.FirstArgumentReturn）。
    returns_first_argument: Mutex<Option<Arc<dyn Fn(u64) -> bool + Send + Sync>>>,
    /// C# `InternalCallNames`（会话装上，见 Semantics.InternalCallNames）。
    internal_call_names: Mutex<
        Option<
            Arc<dyn Fn(u64) -> Option<super::semantic_resolvers::DispatchMethodInfo> + Send + Sync>,
        >,
    >,
    // ---- GenericLayout 缓存（C# GenericLayout.cs 34–46 的字段声明，1:1 换型；
    // 计算在 `fact_db_semantic_adapters_generic_layout`）。----
    generic_layouts: Arc<Mutex<IndexMap<TypeKey, Option<Arc<GenericValueLayoutInfo>>>>>,
    generic_class_layouts: Arc<Mutex<IndexMap<TypeKey, Option<Arc<GenericValueLayoutInfo>>>>>,
    class_instance_layouts:
        Arc<Mutex<IndexMap<(i32, TypeKey), Option<Arc<GenericValueLayoutInfo>>>>>,
    generic_static_layouts:
        Arc<Mutex<IndexMap<(i32, TypeKey), Option<Arc<GenericValueLayoutInfo>>>>>,
    actual_instance_sizes: Arc<Mutex<IndexMap<i32, Option<i64>>>>,
    generic_parameter_counts: Arc<Mutex<IndexMap<i32, i32>>>,
    reference_instance_offsets: Arc<Mutex<IndexMap<i32, Option<IndexMap<i32, i64>>>>>,
    argument_dependent_ancestors:
        Arc<Mutex<IndexMap<(i32, TypeKey), Arc<[GenericValueLayoutInfo]>>>>,
    // NOTE(port): C# `_activeGenericValueLayouts` / `_activeGenericClassLayouts` /
    // `_layoutDepthOrCycleHit` 是单线程适配器的实例字段；并行 worker 共用一个适配器，
    // 按线程记，见 `fact_db_semantic_adapters_generic_layout.rs`。
    /// C# `_instanceViewLayouts`（BodyInstance.cs 26）。
    instance_view_layouts:
        Arc<Mutex<IndexMap<(TypeKey, TypeKey, bool), Option<Arc<GenericValueLayoutInfo>>>>>,
    // NOTE(port): `_layoutDepthOrCycleHit`（GenericLayout.cs 46）按线程记，见 generic_layout。
    /// C# `_instantiations`：泛型定义下标 → 该定义在各 TypeModel 里出现过的实参下标表。
    instantiations: Arc<Mutex<Option<Arc<IndexMap<i32, Vec<Vec<i32>>>>>>>,
    // ---- DescribeMethod / 代码同一性 / 初始化同一性缓存（C# 同名字段）。----
    described_methods: Arc<Mutex<khymics_core::FxIndexMap<(MethodKey, Option<u64>, u64), SemanticMethodModel>>>,
    identical_code: Arc<Mutex<IndexMap<u64, Vec<ProvenFact<MethodDefinition>>>>>,
    methods_by_first_word: Arc<Mutex<Option<IndexMap<u32, Vec<u64>>>>>,
    same_initialization: Arc<Mutex<IndexMap<u64, Vec<ProvenFact<MethodDefinition>>>>>,
    methods_by_initialization: Arc<
        Mutex<
            Option<
                IndexMap<
                    super::fact_db_semantic_adapters_initialization_identity::MethodInitialization,
                    Vec<u64>,
                >,
            >,
        >,
    >,
    // ---- EmptyMethods / ValueFields 缓存（C# 同名字段）。----
    /// C# `InstructionReader`（会话接上 ELF 读取器后装；`read_code` 已是同一形状，保留别名面）。
    empty_method_read_code: Mutex<Option<Arc<ReadCodeFn>>>,
    /// C# `InstantiationAddresses`：(镜像名去 .dll, 方法 token) → 已编译实例化入口地址表。
    instantiation_addresses: Mutex<Option<Arc<IndexMap<(String, u32), Arc<[u64]>>>>>,
    /// C# `_nestedByFlattenedName`（惰性建，见 `fact_db_semantic_adapters_empty_methods`）。
    nested_by_flattened_name:
        Mutex<Option<Arc<IndexMap<(String, String), Arc<[ProvenFact<TypeDefinition>]>>>>>,
    /// C# `_readableTypesCache`（`ReadableTypesNamedLike` 的 memo）。
    readable_types_cache: Mutex<IndexMap<TypeKey, Arc<[ProvenFact<TypeDefinition>]>>>,
    /// C# `_trivialConstructors` / `_verifyingConstructors`（`TrivialConstructorFields` 防重入）。
    trivial_constructors: Mutex<IndexMap<(TypeKey, i32), Option<Arc<[FieldKey]>>>>,
    // NOTE(port): C# `_verifyingConstructors` 是单线程适配器的防重入集；并行 worker 共用一个
    // 适配器，按线程记，见 `fact_db_semantic_adapters_value_fields.rs`。
    /// C# `_ownArityChains`（`OwnArityChain` memo）。
    own_arity_chains: Mutex<IndexMap<(String, String, i32), Option<Arc<[i32]>>>>,
    /// C# `AccessorBodyLifter`：按方法键提升语义方法体（会话装上；`TrivialConstructorFields` 用）。
    accessor_body_lifter:
        Mutex<Option<Arc<dyn Fn(&MethodKey) -> Option<SemanticMethod> + Send + Sync>>>,
    /// C# `StructuredAccessorBodyLifter`：按方法键提升结构化方法体（会话装上）。
    structured_accessor_body_lifter: Mutex<
        Option<
            Arc<
                dyn Fn(&MethodKey) -> Option<crate::structuring::structured_ast::StructuredMethod>
                    + Send
                    + Sync,
            >,
        >,
    >,
    /// C# `_usageRgctxDepth`（`UsageRgctxInstance` 防递归深度，见 `usage_owned_rgctx_method`）：
    /// 递归深度只对同一条调用链成立，按线程记（见 [`USAGE_RGCTX_DEPTH`]）。
    // ---- PrintedArguments 缓存（C# `_printedArguments` / `_canonical`）。----
    /// 全程序泛型实例实参表（惰性建，见 `fact_db_semantic_adapters_printed_arguments`）。
    printed_arguments: Mutex<Option<Arc<IndexMap<String, Vec<TypeKey>>>>>,
    /// `Canonical` 的结果（体外口径；体内口径在 sibling 的 thread-local）。
    canonical_cache: Mutex<IndexMap<TypeKey, TypeKey>>,
    // ---- Hierarchy / TypesMatching 缓存（C# `_supertypes`、`_typesMatchingCache` /
    // `_typesNamedLikeCache` + `_typesMatchingVersion`；计算在 hierarchy / 本文件）。----
    /// C# `_supertypes`：超类型闭包缓存；`None` 既是「求不出」也是递归占位（防环）。
    supertypes_cache: Mutex<IndexMap<TypeKey, Option<Arc<[TypeKey]>>>>,
    /// C# `DeclaredInterfaces`（晚绑回调）：typedef 下标 → 它自己声明的接口（Il2CppType 下标）。
    /// 宿主按 metadata 成员表装上；未装上时接口扩展为空（类链照常）。
    declared_interfaces: Mutex<Option<Arc<dyn Fn(i32) -> Arc<[i32]> + Send + Sync>>>,
    /// C# `_typesMatchingCache`：(owner, context) → 候选定义（类型表条数变化时整体作废）。
    types_matching_cache:
        Mutex<IndexMap<(TypeKey, Option<TypeKey>), Arc<[ProvenFact<TypeDefinition>]>>>,
    /// C# `_typesNamedLikeCache`：忽略程序集后的名字键 → 候选定义。
    types_named_like_cache: Mutex<IndexMap<TypeKey, Arc<[ProvenFact<TypeDefinition>]>>>,
    /// `match_unique_type` 从类型表定下的唯一命中的记忆表（只记肯定结果；
    /// 退回 `owner_of_current_method` 的结果与当前方法有关，不记）。
    match_unique_type_cache: Mutex<IndexMap<TypeKey, ProvenFact<TypeDefinition>>>,
    /// C# `_typesMatchingVersion`（=-1 起）：上次建缓存时的类型条数。
    types_matching_version: Mutex<i32>,
    /// `unboxed_instance_size_in` / `is_value_type_in` 的结果缓存（短名打印形不进缓存）。
    unboxed_size_cache: Mutex<IndexMap<(TypeKey, Option<TypeKey>), Option<i32>>>,
    value_type_cache: Mutex<IndexMap<(TypeKey, Option<TypeKey>), Option<bool>>>,
    /// C# `_instanceFields`：实例偏移 → 该偏移上的全部非静态字段（按元数据下标排序后分组）。
    /// 以前每次 ResolveField 都重扫、重排全部字段。
    instance_fields_by_offset: Mutex<Option<(usize, Arc<IndexMap<i64, Vec<ProvenFact<FieldDefinition>>>>)>>,
    /// C# `_fieldsByTokenAndImage`（Outlining.cs）：(程序集, token) → 唯一字段定义。
    /// 以前 `FieldDefinitionByToken` 每次都全表扫字段（热路径上被采样为最热函数）。
    fields_by_token_and_image: Mutex<Option<(usize, Arc<rustc_hash::FxHashMap<String, rustc_hash::FxHashMap<u32, FieldDefinition>>>)>>,
    /// 类型名别名索引（见 [`TypeNameAliasIndex`]）。
    type_name_alias_index: Mutex<Option<Arc<TypeNameAliasIndex>>>,
    /// C# `_typeKeyForCache`：类型定义下标 → 不带实参的 `TypeKey`（`TypeKeyFor`）。
    type_key_for_cache: Mutex<Option<(usize, rustc_hash::FxHashMap<i32, Option<TypeKey>>)>>,
    /// SSA 值 → 定义操作的 (块序, 操作序) 索引（最近少量方法；见 [`DefinitionIndexKey`]）。
    definition_index_cache:
        Mutex<IndexMap<DefinitionIndexKey, Arc<rustc_hash::FxHashMap<SsaValueId, (usize, usize)>>>>,
    /// C# `_catalogNames`：目录别名（短名 / 命名空间.短名 / 外层.短名）→ 类型下标表。
    catalog_names_cache: Mutex<Option<Arc<IndexMap<String, Vec<i32>>>>>,
    /// C# `_containerElements`：容器字段 →（一致的元素类型，观察次数）。
    container_elements: Mutex<IndexMap<FieldKey, (Option<TypeConstraint>, i32)>>,
    /// 自身弱引用（管线在 `Arc::new` 之后经 [`Self::bind_self`] 装入）：
    /// `IInstanceFieldLookup` 的 `*_shared` 访问器据此把同一适配器的各 trait 面
    /// 交给 `AccessPathResolver` 的注入槽（等价 C# `lookup as IValueTypePartLookup` 等）。
    self_weak: OnceLock<Weak<FactDbSemanticAdapters>>,
}

#[allow(clippy::too_many_arguments)]
impl FactDbSemanticAdapters {
    pub fn new(
        facts: Arc<FactDb>,
        default_is_static: bool,
        string_literals: Option<Arc<StringLiteralsFn>>,
        got_targets: Option<Arc<GotTargetsFn>>,
        runtime_layout: Option<Il2CppRuntimeLayout>,
        read_code: Option<Arc<ReadCodeFn>>,
        field_rva: Option<Arc<dyn IFieldInitializerData>>,
        script_targets: Option<Arc<ScriptTargetsFn>>,
        function_end: Option<Arc<FunctionEndFn>>,
        instance_arguments: Option<Arc<InstanceArgumentsFn>>,
    ) -> Self {
        Self {
            facts,
            default_is_static,
            string_literals,
            got_targets,
            runtime_layout: runtime_layout.map(Arc::new),
            read_code,
            function_end,
            script_targets,
            instance_arguments,
            field_rva,
            custom_attributes: Mutex::new(None),
            enum_flags: Mutex::new(None),
            by_ref_like_flags: Mutex::new(None),
            call_resolver: Mutex::new(None),
            type_chains: Mutex::new(IndexMap::new()),
            type_chain_indices: Arc::new(Mutex::new(IndexMap::new())),
            type_definitions_by_name: Mutex::new(None),
            ambiguous_type_names: Mutex::new(rustc_hash::FxHashSet::default()),
            methods_by_address_cache: Mutex::new(None),
            methods_by_address_multi_cache: Mutex::new(None),
            methods_by_token_and_image_cache: Mutex::new(None),
            method_identity_cache: Mutex::new(None),
            generic_hfa_cache: Mutex::new(IndexMap::new()),
            inlined_getters: Mutex::new(None),
            inlined_setters: Mutex::new(None),
            wrapping_getters: Mutex::new(IndexMap::new()),
            method_return_types: Mutex::new(IndexMap::new()),
            method_parameter_types: Mutex::new(IndexMap::new()),
            defaults_address: Mutex::new(None),
            returns_first_argument: Mutex::new(None),
            internal_call_names: Mutex::new(None),
            generic_layouts: Arc::new(Mutex::new(IndexMap::new())),
            generic_class_layouts: Arc::new(Mutex::new(IndexMap::new())),
            class_instance_layouts: Arc::new(Mutex::new(IndexMap::new())),
            generic_static_layouts: Arc::new(Mutex::new(IndexMap::new())),
            actual_instance_sizes: Arc::new(Mutex::new(IndexMap::new())),
            generic_parameter_counts: Arc::new(Mutex::new(IndexMap::new())),
            reference_instance_offsets: Arc::new(Mutex::new(IndexMap::new())),
            argument_dependent_ancestors: Arc::new(Mutex::new(IndexMap::new())),
            instance_view_layouts: Arc::new(Mutex::new(IndexMap::new())),
            instantiations: Arc::new(Mutex::new(None)),
            described_methods: Arc::new(Mutex::new(khymics_core::FxIndexMap::default())),
            identical_code: Arc::new(Mutex::new(IndexMap::new())),
            methods_by_first_word: Arc::new(Mutex::new(None)),
            same_initialization: Arc::new(Mutex::new(IndexMap::new())),
            methods_by_initialization: Arc::new(Mutex::new(None)),
            empty_method_read_code: Mutex::new(None),
            instantiation_addresses: Mutex::new(None),
            nested_by_flattened_name: Mutex::new(None),
            readable_types_cache: Mutex::new(IndexMap::new()),
            trivial_constructors: Mutex::new(IndexMap::new()),
            own_arity_chains: Mutex::new(IndexMap::new()),
            accessor_body_lifter: Mutex::new(None),
            structured_accessor_body_lifter: Mutex::new(None),
            printed_arguments: Mutex::new(None),
            canonical_cache: Mutex::new(IndexMap::new()),
            supertypes_cache: Mutex::new(IndexMap::new()),
            declared_interfaces: Mutex::new(None),
            types_matching_cache: Mutex::new(IndexMap::new()),
            types_named_like_cache: Mutex::new(IndexMap::new()),
            match_unique_type_cache: Mutex::new(IndexMap::new()),
            types_matching_version: Mutex::new(-1),
            unboxed_size_cache: Mutex::new(IndexMap::new()),
            value_type_cache: Mutex::new(IndexMap::new()),
            instance_fields_by_offset: Mutex::new(None),
            fields_by_token_and_image: Mutex::new(None),
            type_name_alias_index: Mutex::new(None),
            type_key_for_cache: Mutex::new(None),
            definition_index_cache: Mutex::new(IndexMap::new()),
            catalog_names_cache: Mutex::new(None),
            container_elements: Mutex::new(IndexMap::new()),
            self_weak: OnceLock::new(),
        }
    }

    /// 记录自身弱引用（`Arc::new` 之后调用一次，幂等）。
    pub fn bind_self(self: &Arc<Self>) {
        let _ = self.self_weak.set(Arc::downgrade(self));
    }

    /// 升级自身弱引用；未 `bind_self` 时为 `None`。
    fn shared_adapters(&self) -> Option<Arc<FactDbSemanticAdapters>> {
        self.self_weak.get().and_then(|weak| weak.upgrade())
    }

    /// 只带事实库的便捷构造（其余回调为 `None`，对齐 C# 默认参数）。
    pub fn from_facts(facts: Arc<FactDb>) -> Self {
        Self::new(facts, false, None, None, None, None, None, None, None, None)
    }

    pub fn facts(&self) -> &FactDb {
        &self.facts
    }

    pub fn set_defaults_address(&self, address: Option<u64>) {
        *self
            .defaults_address
            .lock()
            .expect("defaults_address poisoned") = address;
    }

    pub fn defaults_address_value(&self) -> Option<u64> {
        *self
            .defaults_address
            .lock()
            .expect("defaults_address poisoned")
    }

    pub fn set_returns_first_argument(
        &self,
        callback: Option<Arc<dyn Fn(u64) -> bool + Send + Sync>>,
    ) {
        *self
            .returns_first_argument
            .lock()
            .expect("returns_first_argument poisoned") = callback;
    }

    pub fn returns_first_argument_callback(
        &self,
    ) -> Option<Arc<dyn Fn(u64) -> bool + Send + Sync>> {
        self.returns_first_argument
            .lock()
            .expect("returns_first_argument poisoned")
            .clone()
    }

    pub fn set_internal_call_names(
        &self,
        callback: Option<
            Arc<dyn Fn(u64) -> Option<super::semantic_resolvers::DispatchMethodInfo> + Send + Sync>,
        >,
    ) {
        *self
            .internal_call_names
            .lock()
            .expect("internal_call_names poisoned") = callback;
    }

    pub fn internal_call_names_callback(
        &self,
    ) -> Option<
        Arc<dyn Fn(u64) -> Option<super::semantic_resolvers::DispatchMethodInfo> + Send + Sync>,
    > {
        self.internal_call_names
            .lock()
            .expect("internal_call_names poisoned")
            .clone()
    }

    pub(crate) fn generic_layouts_cache(
        &self,
    ) -> Arc<Mutex<IndexMap<TypeKey, Option<Arc<GenericValueLayoutInfo>>>>> {
        self.generic_layouts.clone()
    }

    pub(crate) fn generic_class_layouts_cache(
        &self,
    ) -> Arc<Mutex<IndexMap<TypeKey, Option<Arc<GenericValueLayoutInfo>>>>> {
        self.generic_class_layouts.clone()
    }

    pub(crate) fn class_instance_layouts_cache(
        &self,
    ) -> Arc<Mutex<IndexMap<(i32, TypeKey), Option<Arc<GenericValueLayoutInfo>>>>> {
        self.class_instance_layouts.clone()
    }

    pub(crate) fn generic_static_layouts_cache(
        &self,
    ) -> Arc<Mutex<IndexMap<(i32, TypeKey), Option<Arc<GenericValueLayoutInfo>>>>> {
        self.generic_static_layouts.clone()
    }

    pub(crate) fn instance_view_layouts_cache(
        &self,
    ) -> Arc<Mutex<IndexMap<(TypeKey, TypeKey, bool), Option<Arc<GenericValueLayoutInfo>>>>> {
        self.instance_view_layouts.clone()
    }

    pub(crate) fn type_chain_indices_cache(&self) -> Arc<Mutex<IndexMap<i32, Arc<[i32]>>>> {
        self.type_chain_indices.clone()
    }

    pub(crate) fn catalog_names_cache_slot(
        &self,
    ) -> &Mutex<Option<Arc<IndexMap<String, Vec<i32>>>>> {
        &self.catalog_names_cache
    }

    pub(crate) fn runtime_layout_object_header_size(&self) -> Option<i64> {
        self.runtime_layout
            .as_ref()
            .and_then(|layout| layout.object_header_size)
    }

    pub(crate) fn actual_instance_sizes_cache(&self) -> Arc<Mutex<IndexMap<i32, Option<i64>>>> {
        self.actual_instance_sizes.clone()
    }

    pub(crate) fn generic_parameter_counts_cache(&self) -> Arc<Mutex<IndexMap<i32, i32>>> {
        self.generic_parameter_counts.clone()
    }

    pub(crate) fn reference_instance_offsets_cache(
        &self,
    ) -> Arc<Mutex<IndexMap<i32, Option<IndexMap<i32, i64>>>>> {
        self.reference_instance_offsets.clone()
    }

    pub(crate) fn argument_dependent_ancestors_cache(
        &self,
    ) -> Arc<Mutex<IndexMap<(i32, TypeKey), Arc<[GenericValueLayoutInfo]>>>> {
        self.argument_dependent_ancestors.clone()
    }

    #[allow(dead_code)]
    pub(crate) fn instantiations_slot(&self) -> Arc<Mutex<Option<Arc<IndexMap<i32, Vec<Vec<i32>>>>>>> {
        self.instantiations.clone()
    }

    pub(crate) fn described_methods_cache(
        &self,
    ) -> Arc<Mutex<khymics_core::FxIndexMap<(MethodKey, Option<u64>, u64), SemanticMethodModel>>> {
        self.described_methods.clone()
    }

    pub fn cache_stats(&self) -> (usize, usize, usize) {
        (
            self.described_methods
                .lock()
                .map(|map| map.len())
                .unwrap_or(0),
            self.identical_code.lock().map(|map| map.len()).unwrap_or(0),
            self.same_initialization
                .lock()
                .map(|map| map.len())
                .unwrap_or(0),
        )
    }

    /// 诊断：全部缓存的条目数（`IL2CPP_TRACE_CACHES=1`）。
    pub fn cache_sizes(&self) -> String {
        macro_rules! len {
            ($name:literal, $field:ident) => {
                format!(
                    "{}={} ",
                    $name,
                    self.$field.lock().map(|m| m.len()).unwrap_or(0)
                )
            };
        }
        macro_rules! opt_len {
            ($name:literal, $field:ident) => {
                format!(
                    "{}={} ",
                    $name,
                    self.$field
                        .lock()
                        .map(|m| m.as_ref().map(|v| v.len()).unwrap_or(0))
                        .unwrap_or(0)
                )
            };
        }
        let mut out = String::new();
        out.push_str(&len!("type_chains", type_chains));
        out.push_str(&len!("type_chain_indices", type_chain_indices));
        out.push_str(&len!("generic_hfa", generic_hfa_cache));
        out.push_str(&len!("generic_layouts", generic_layouts));
        out.push_str(&len!("generic_class_layouts", generic_class_layouts));
        out.push_str(&len!("class_instance_layouts", class_instance_layouts));
        out.push_str(&len!("generic_static_layouts", generic_static_layouts));
        out.push_str(&len!("actual_instance_sizes", actual_instance_sizes));
        out.push_str(&len!("generic_parameter_counts", generic_parameter_counts));
        out.push_str(&len!("reference_instance_offsets", reference_instance_offsets));
        out.push_str(&len!("argument_dependent_ancestors", argument_dependent_ancestors));
        out.push_str(&len!("instance_view_layouts", instance_view_layouts));
        out.push_str(&len!("described_methods", described_methods));
        out.push_str(&len!("identical_code", identical_code));
        out.push_str(&len!("same_initialization", same_initialization));
        out.push_str(&len!("readable_types", readable_types_cache));
        out.push_str(&len!("trivial_constructors", trivial_constructors));
        out.push_str(&len!("own_arity_chains", own_arity_chains));
        out.push_str(&len!("canonical", canonical_cache));
        out.push_str(&len!("supertypes", supertypes_cache));
        out.push_str(&len!("types_matching", types_matching_cache));
        out.push_str(&len!("types_named_like", types_named_like_cache));
        out.push_str(&len!("match_unique_type", match_unique_type_cache));
        out.push_str(&len!("definition_index", definition_index_cache));
        out.push_str(&len!("container_elements", container_elements));
        out.push_str(&opt_len!("inlined_getters", inlined_getters));
        out.push_str(&opt_len!("inlined_setters", inlined_setters));
        out.push_str(&opt_len!("methods_by_first_word", methods_by_first_word));
        out.push_str(&opt_len!("methods_by_initialization", methods_by_initialization));
        out.push_str(&opt_len!("instantiations", instantiations));
        out.push_str(&opt_len!("printed_arguments", printed_arguments));
        out.push_str(&opt_len!("methods_by_address", methods_by_address_cache));
        out.push_str(&opt_len!("methods_by_address_multi", methods_by_address_multi_cache));
        out.push_str(&opt_len!("methods_by_token_and_image", methods_by_token_and_image_cache));
        out.push_str(&opt_len!("type_definitions_by_name", type_definitions_by_name));
        out.push_str(&len!("ambiguous_type_names", ambiguous_type_names));
        out.push_str(&opt_len!("nested_by_flattened_name", nested_by_flattened_name));
        out.push_str(&format!("type_name_alias_index={} ", self.type_name_alias_index.lock().map(|m| m.as_ref().map(|v| v.by_alias.len()).unwrap_or(0)).unwrap_or(0)));
        out.push_str(&opt_len!("catalog_names", catalog_names_cache));
        out.push_str(&format!("type_key_for={} ", self.type_key_for_cache.lock().map(|m| m.as_ref().map(|v| v.1.len()).unwrap_or(0)).unwrap_or(0)));
        out.push_str(&format!("instance_fields_by_offset={} ", self.instance_fields_by_offset.lock().map(|m| m.as_ref().map(|v| v.1.len()).unwrap_or(0)).unwrap_or(0)));
        out.push_str(&format!("fields_by_token_and_image={} ", self.fields_by_token_and_image.lock().map(|m| m.as_ref().map(|v| v.1.len()).unwrap_or(0)).unwrap_or(0)));
        out.push_str(&format!("method_identity={} ", self.method_identity_cache.lock().map(|m| m.as_ref().map(|v| v.0.len()).unwrap_or(0)).unwrap_or(0)));
        out
    }

    pub(crate) fn identical_code_cache(
        &self,
    ) -> Arc<Mutex<IndexMap<u64, Vec<ProvenFact<MethodDefinition>>>>> {
        self.identical_code.clone()
    }

    pub(crate) fn methods_by_first_word_slot(&self) -> Arc<Mutex<Option<IndexMap<u32, Vec<u64>>>>> {
        self.methods_by_first_word.clone()
    }

    pub(crate) fn same_initialization_cache(
        &self,
    ) -> Arc<Mutex<IndexMap<u64, Vec<ProvenFact<MethodDefinition>>>>> {
        self.same_initialization.clone()
    }

    pub(crate) fn methods_by_initialization_slot(
        &self,
    ) -> Arc<
        Mutex<
            Option<
                IndexMap<
                    super::fact_db_semantic_adapters_initialization_identity::MethodInitialization,
                    Vec<u64>,
                >,
            >,
        >,
    > {
        self.methods_by_initialization.clone()
    }

    pub fn default_is_static(&self) -> bool {
        self.default_is_static
    }

    pub fn runtime_layout(&self) -> Option<&Il2CppRuntimeLayout> {
        self.runtime_layout.as_deref()
    }

    pub(crate) fn runtime_layout_shared(&self) -> Option<Arc<Il2CppRuntimeLayout>> {
        self.runtime_layout.clone()
    }

    pub fn set_call_resolver(&self, resolver: Option<Arc<dyn ICallTargetResolver>>) {
        *self.call_resolver.lock().expect("call_resolver poisoned") = resolver;
    }

    pub fn call_resolver(&self) -> Option<Arc<dyn ICallTargetResolver>> {
        self.call_resolver
            .lock()
            .expect("call_resolver poisoned")
            .clone()
    }

    /// 装上 C# `CustomAttributes`（会话的 canonical catalog，通常是无 graph
    /// 缓存版 `CustomAttributeCatalog::read(metadata, model, None)`）。
    pub fn set_custom_attributes(&self, catalog: Option<Arc<CustomAttributeCatalog<'static>>>) {
        *self
            .custom_attributes
            .lock()
            .expect("custom_attributes poisoned") = catalog;
    }

    /// C# `CustomAttributes` 读取面。
    pub fn custom_attributes(&self) -> Option<Arc<CustomAttributeCatalog<'static>>> {
        self.custom_attributes
            .lock()
            .expect("custom_attributes poisoned")
            .clone()
    }

    /// [`Self::custom_attributes`] 的别名（会话接线口径）。
    pub fn custom_attributes_catalog(&self) -> Option<Arc<CustomAttributeCatalog<'static>>> {
        self.custom_attributes()
    }

    /// 装上 C# `EnumFlags` 回调（typedef 下标 → 是不是枚举）。
    pub fn set_enum_flags(&self, callback: Option<Arc<dyn Fn(i32) -> Option<bool> + Send + Sync>>) {
        *self.enum_flags.lock().expect("enum_flags poisoned") = callback;
    }

    pub(crate) fn enum_flags_callback(
        &self,
    ) -> Option<Arc<dyn Fn(i32) -> Option<bool> + Send + Sync>> {
        self.enum_flags.lock().expect("enum_flags poisoned").clone()
    }

    /// 装上 C# `ByRefLikeFlags` 回调（typedef 下标 → 是否为 `ref struct`）。
    pub fn set_by_ref_like_flags(
        &self,
        callback: Option<Arc<dyn Fn(i32) -> Option<bool> + Send + Sync>>,
    ) {
        *self
            .by_ref_like_flags
            .lock()
            .expect("by_ref_like_flags poisoned") = callback;
    }

    pub(crate) fn by_ref_like_flags_callback(
        &self,
    ) -> Option<Arc<dyn Fn(i32) -> Option<bool> + Send + Sync>> {
        self.by_ref_like_flags
            .lock()
            .expect("by_ref_like_flags poisoned")
            .clone()
    }

    /// 装上 `method` 的类型提示（C# `InstallValueTypeHints`）。会话推类型时已经
    /// 按"没有提示"把本方法的字段问过一遍；字段缓存的作废随 foundation 落地（NOTE(port)）。
    pub fn install_value_type_hints(
        &self,
        method: &MethodKey,
        hints: IndexMap<SsaValueId, TypeConstraint>,
    ) {
        VALUE_TYPE_HINTS.with(|slot| *slot.borrow_mut() = Some((method.clone(), hints)));
    }

    /// 记录当前激活的类型提示快照，供嵌套降层按栈保存与恢复。
    pub fn snapshot_value_type_hints(
        &self,
    ) -> Option<(MethodKey, IndexMap<SsaValueId, TypeConstraint>)> {
        VALUE_TYPE_HINTS.with(|slot| slot.borrow().clone())
    }

    /// 恢复先前保存的类型提示快照（仅当仍是同一方法时，C# `RestoreValueTypeHints`）。
    pub fn restore_value_type_hints(
        &self,
        method: &MethodKey,
        previous: Option<(MethodKey, IndexMap<SsaValueId, TypeConstraint>)>,
    ) {
        VALUE_TYPE_HINTS.with(|cell| {
            let mut slot = cell.borrow_mut();
            let is_current = slot.as_ref().is_some_and(|(owner, _)| owner == method);
            if is_current {
                *slot = previous;
            }
        });
    }

    /// 降层结束时释放本方法的类型提示，避免钉留最后一颗方法及其字典。
    pub fn clear_value_type_hints(&self, method: &MethodKey) {
        VALUE_TYPE_HINTS.with(|cell| {
            let mut slot = cell.borrow_mut();
            if slot.as_ref().is_some_and(|(owner, _)| owner == method) {
                *slot = None;
            }
        });
    }

    /// SSA 值目前已知的类型：优先用 session 推出来的托管类型，没有才退回 SSA 自带的机器类型。
    pub fn known_type(&self, method: &SsaMethod, value: SsaValueId) -> Option<TypeConstraint> {
        let hinted = VALUE_TYPE_HINTS.with(|cell| {
            let slot = cell.borrow();
            if let Some((owner, hints)) = &*slot
                && owner == &method.method
                && let Some(hinted) = hints.get(&value)
            {
                return Some(hinted.clone());
            }
            None
        });
        if hinted.is_some() {
            return hinted;
        }
        method.values.get(&value).map(|item| item.ty.clone())
    }

    pub fn read_code_word(&self, address: u64) -> Option<u32> {
        self.read_code.as_ref().and_then(|read| read(address))
    }

    /// C# `InstructionReader` 是否已装（空方法判定只认「装没装」，不探读）。
    pub(crate) fn has_instruction_reader(&self) -> bool {
        self.read_code.is_some()
            || self
                .empty_method_read_code
                .lock()
                .expect("empty_method_read_code poisoned")
                .is_some()
    }

    pub(crate) fn empty_method_read_code_slot(
        &self,
    ) -> &Mutex<Option<Arc<dyn Fn(u64) -> Option<u32> + Send + Sync>>> {
        &self.empty_method_read_code
    }

    /// 装上空方法专用指令读取器（会话在 `read_code` 之外另装时用）。
    pub fn set_empty_method_instruction_reader(
        &self,
        reader: Option<Arc<dyn Fn(u64) -> Option<u32> + Send + Sync>>,
    ) {
        *self
            .empty_method_read_code
            .lock()
            .expect("empty_method_read_code poisoned") = reader;
    }

    pub fn function_end_address(&self, address: u64) -> Option<u64> {
        self.function_end.as_ref().and_then(|end| end(address))
    }

    pub fn string_literal(&self, token: u32) -> Option<ProvenFact<Arc<str>>> {
        self.string_literals.as_ref().and_then(|read| read(token))
    }

    pub fn got_target(&self, slot: u64) -> Option<u64> {
        self.got_targets.as_ref().and_then(|read| read(slot))
    }

    pub fn script_targets_at(&self, address: u64) -> Option<Arc<[(Arc<str>, u32)]>> {
        self.script_targets.as_ref().and_then(|read| read(address))
    }

    pub fn instance_arguments_at(&self, address: u64) -> Option<(Arc<[i32]>, Arc<[i32]>)> {
        self.instance_arguments
            .as_ref()
            .and_then(|read| read(address))
    }

    pub fn field_rva(&self) -> Option<&Arc<dyn IFieldInitializerData>> {
        self.field_rva.as_ref()
    }

    /// `ResolverSet`：把本实例装进 resolver 集（C# 的同名属性）。
    /// 末尾五个降级槽是 C# 对 `Fields` 对象做 `is` 下行转型的 Rust 等价物
    /// （值类型提示 / `IInstanceFieldLookup` / `IStaticFieldLookup` /
    /// `IMethodReturnTypeLookup` / `IRuntimeStructureFacts`）：trait 对象不能向下转型，
    /// 故填入本实例的同一 Arc（同一分配、不同 trait 对象面）。
    pub fn resolver_set(self: Arc<Self>) -> SemanticResolverSet {
        self.bind_self();
        SemanticResolverSet {
            addresses: Some(self.clone()),
            metadata_usages: Some(self.clone()),
            got: Some(self.clone()),
            fields: Some(self.clone()),
            calls: Some(self.clone()),
            abi: Some(self.clone()),
            value_type_hints: Some(self.clone()),
            instance_fields: Some(self.clone()),
            static_fields: Some(self.clone()),
            method_returns: Some(self.clone()),
            runtime_structure_facts: Some(self.clone()),
            fact_db_adapters: Some(self.clone()),
            ..SemanticResolverSet::default()
        }
    }

    // ---- fact lookups shared by all partial impl blocks ----

    pub fn type_definition(&self, index: i32) -> Option<ProvenFact<TypeDefinition>> {
        self.facts.types().get(&index).cloned()
    }

    pub fn type_model(&self, index: i32) -> Option<ProvenFact<TypeModel>> {
        self.facts.type_models().get(&index).cloned()
    }

    pub fn type_model_ref(&self, index: i32) -> Option<&ProvenFact<TypeModel>> {
        self.facts.type_models().get(&index)
    }

    pub fn method_definition(&self, index: i32) -> Option<ProvenFact<MethodDefinition>> {
        self.facts.methods().get(&index).cloned()
    }

    pub fn field_definition(&self, index: i32) -> Option<ProvenFact<FieldDefinition>> {
        self.facts.fields().get(&index).cloned()
    }

    /// 按 metadata 类型下标给出键（`TypeKeyFor`）。
    pub fn type_key_for(&self, type_index: i32) -> Option<TypeKey> {
        self.type_key_for_depth(type_index, 0)
    }

    fn type_key_for_depth(&self, type_index: i32, depth: usize) -> Option<TypeKey> {
        if depth >= 8 {
            return None;
        }
        let count = self.facts.types().len();
        {
            let guard = self
                .type_key_for_cache
                .lock()
                .expect("type_key_for_cache poisoned");
            if let Some((version, map)) = guard.as_ref()
                && *version == count
                && let Some(cached) = map.get(&type_index)
            {
                return cached.clone();
            }
        }
        let definition = self.type_definition(type_index)?;
        // C# `TypeKeyFor`：嵌套类型的键把外层全名放进命名空间位
        // （`TypeKeyFor(outer).FullName`），而非定义自己的空/.Namespace。
        let namespace = match definition.value.declaring_type_index {
            Some(outer) if outer != type_index => self
                .type_key_for_depth(outer, depth + 1)
                .map(|parent| parent.full_name())
                .unwrap_or_else(|| definition.value.namespace.clone()),
            _ => definition.value.namespace.clone(),
        };
        let computed = Some(TypeKey::new(
            definition.value.assembly_name.clone(),
            namespace,
            definition.value.name.clone(),
        ));
        let mut guard = self
            .type_key_for_cache
            .lock()
            .expect("type_key_for_cache poisoned");
        match guard.as_mut() {
            Some((version, map)) if *version == count => {
                map.insert(type_index, computed.clone());
            }
            _ => {
                let mut map: rustc_hash::FxHashMap<i32, Option<TypeKey>> =
                    rustc_hash::FxHashMap::default();
                map.insert(type_index, computed.clone());
                *guard = Some((count, map));
            }
        }
        computed
    }

    /// 按 `Il2CppType` 下标给出键（`TypeKeyForTypeIndex`）：
    /// `InstantiatedTypeKey`——VAR/MVAR 落裸形参键，GENERICINST 带上按
    /// `Il2CppType` 下标解出的实参键，解不齐退回裸定义。
    pub fn type_key_for_type_index(&self, type_index: i32) -> Option<TypeKey> {
        let model = self.type_model(type_index)?;
        self.instantiated_type_key(&model.value, &model.evidence, 0)
    }

    pub fn assembly_name_of(&self, type_index: i32) -> String {
        self.type_definition(type_index)
            .map(|definition| definition.value.assembly_name)
            .unwrap_or_default()
    }

    /// 找唯一命名的类型定义（C# `MatchUniqueType`，7146–7175 行）：先按
    /// `TypesMatching(owner, ScriptEnclosingType(owner))`（程序集为空时再退回空程序集重试），
    /// 不唯一时按写出的元数筛 `TypesNamedLike`，再按外层全名精确钉定，最后退回
    /// `OwnerOfCurrentMethod`（Runtime partial，正在分析的方法就在这个类型上时）。
    pub fn match_unique_type(&self, key: &TypeKey) -> Option<ProvenFact<TypeDefinition>> {
        use super::compiler_generated_names::CompilerGeneratedNames;
        self.refresh_types_matching_caches();
        if let Some(cached) = self
            .match_unique_type_cache
            .lock()
            .expect("match_unique_type_cache poisoned")
            .get(key)
            .cloned()
        {
            return Some(cached);
        }
        let (resolved, cacheable) =
            self.match_unique_type_uncached(key, CompilerGeneratedNames::script_enclosing_type(key).as_ref());
        if cacheable && let Some(fact) = resolved.as_ref() {
            self.match_unique_type_cache
                .lock()
                .expect("match_unique_type_cache poisoned")
                .insert(key.clone(), fact.clone());
        }
        resolved
    }

    /// 返回 `(结果, 能否记忆)`：只有从类型表定下的命中才与当前分析的方法无关。
    fn match_unique_type_uncached(
        &self,
        key: &TypeKey,
        enclosing: Option<&TypeKey>,
    ) -> (Option<ProvenFact<TypeDefinition>>, bool) {
        let mut types = self.types_matching_shared(key, enclosing);
        if types.is_empty() && !key.assembly.is_empty() {
            let mut bare = key.clone();
            bare.assembly = Arc::from("");
            types = self.types_matching_shared(&bare, enclosing);
        }
        if types.len() == 1 {
            return (Some(types[0].clone()), true);
        }
        // 同名的泛型/非泛型外层各有一个同名嵌套类型时，键里带着外层全名，
        // 精确相等的才是它；外层名丢了元数时先按键上写的实参个数筛。
        let named = self.of_written_arity(self.types_named_like(key), key);
        if named.len() == 1 {
            return (named.into_iter().next(), true);
        }
        let exact: Vec<ProvenFact<TypeDefinition>> = named
            .into_iter()
            .filter(|fact| {
                fact.value.declaring_type_index.is_some_and(|outer| {
                    !key.namespace.is_empty()
                        && self
                            .type_key_for(outer)
                            .is_some_and(|parent| parent.full_name() == key.namespace.as_ref())
                })
            })
            .collect();
        if exact.len() == 1 {
            return (exact.into_iter().next(), true);
        }
        // 退回「正在分析的方法就在这个类型上」：与当前方法有关，调用方不缓存这次结果。
        (self.owner_of_current_method(key), false)
    }

    /// C# `FindMethod`（8319–8357）：先按 token + 唯一性挑选（同 token 跨程序集撞号时
    /// 再按程序集 / 类型名 / 外层类型收窄），再按方法名找唯一候选。
    pub fn find_method(&self, key: &MethodKey) -> Option<ProvenFact<MethodDefinition>> {
        let (by_token, by_name) = self.method_identity_index();
        if let Some(token) = key.token {
            let by_token_candidates: Vec<ProvenFact<MethodDefinition>> = by_token
                .get(&token)
                .map(|indexes| {
                    indexes
                        .iter()
                        .filter_map(|index| self.facts.methods().get(index))
                        .filter(|method| method.can_rewrite())
                        .cloned()
                        .collect()
                })
                .unwrap_or_default();
            if let Some(matched) = self.try_pick_unique_method(&by_token_candidates, key) {
                return Some(matched);
            }
        }
        // 方法定义挂在泛型定义上：按实例化来问时先剥掉类型实参再比。
        // 同名候选先按引用过滤再（至多一次）克隆：以前先把整列 `ProvenFact<MethodDefinition>`
        // 全克隆一遍再筛，常见方法名（get_Item / Dispose / .ctor）每次调用都白克隆上百条。
        let mut matched: Option<&ProvenFact<MethodDefinition>> = None;
        if let Some(indexes) = by_name.get(key.name.as_ref()) {
            let methods = self.facts.methods();
            for index in indexes.iter() {
                let Some(method) = methods.get(index) else {
                    continue;
                };
                if !method.can_rewrite() {
                    continue;
                }
                let Some(owner) = self.type_key_for(method.value.declaring_type_index) else {
                    continue;
                };
                let is_match = owner == key.declaring_type
                    || owner == key.declaring_type.definition()
                    || Self::same_type_loosely(&owner, &key.declaring_type)
                    || super::compiler_generated_names::CompilerGeneratedNames::script_mentions_type_shared(
                        &key.declaring_type.name,
                        &owner.name,
                    );
                if !is_match {
                    continue;
                }
                if matched.is_some() {
                    return None;
                }
                matched = Some(method);
            }
        }
        matched.cloned()
    }

    /// 按 metadata 类型下标给出约束（`TypeFromIndex` / `ResolveType`）。
    /// VAR/MVAR 占位、GENERICINST 实参、数组与 byref 包裹都在
    /// `resolve_type` 内按模型 kind 分派（见下）；实参代换走
    /// `resolve_instantiated_type`。
    pub fn type_from_index(&self, type_index: i32, evidence: EvidenceSet) -> TypeConstraint {
        self.resolve_type(type_index, &evidence, 0)
    }

    /// C# `ResolveType`（完整 kind 分派）：VAR/MVAR 占位、GENERICINST 实参、数组、byref。
    pub(crate) fn resolve_type(
        &self,
        type_index: i32,
        proof: &EvidenceSet,
        depth: usize,
    ) -> TypeConstraint {
        if depth >= 64 {
            return TypeConstraint::unknown(proof.clone());
        }
        let Some(model) = self.type_model_ref(type_index).filter(|m| m.can_rewrite()) else {
            return TypeConstraint::unknown(proof.clone());
        };
        let model = &model.value;
        let int_ty =
            |width: i32, signedness: Signedness, is_character: bool| TypeConstraint::Integer {
                width,
                signedness,
                evidence: proof.clone(),
                is_character,
                is_zero_literal: false,
            };
        let resolved = match model.kind {
            0x01 => TypeConstraint::ManagedValue {
                ty: TypeKey::new("System.Private.CoreLib", "System", "Void"),
                evidence: proof.clone(),
            },
            0x02 => int_ty(1, Signedness::Unsigned, false),
            0x03 => int_ty(16, Signedness::Unsigned, true),
            0x04 => int_ty(8, Signedness::Signed, false),
            0x05 => int_ty(8, Signedness::Unsigned, false),
            0x06 => int_ty(16, Signedness::Signed, false),
            0x07 => int_ty(16, Signedness::Unsigned, false),
            0x08 => int_ty(32, Signedness::Signed, false),
            0x09 => int_ty(32, Signedness::Unsigned, false),
            0x0A => int_ty(64, Signedness::Signed, false),
            0x0B => int_ty(64, Signedness::Unsigned, false),
            0x0C => TypeConstraint::Float {
                width: 32,
                evidence: proof.clone(),
            },
            0x0D => TypeConstraint::Float {
                width: 64,
                evidence: proof.clone(),
            },
            0x0E => TypeConstraint::ManagedReference {
                ty: Some(TypeKey::new("System.Private.CoreLib", "System", "String")),
                evidence: proof.clone(),
            },
            0x0F => TypeConstraint::NativePointer {
                pointee: model
                    .element_type_index
                    .map(|p| Box::new(self.resolve_type(p, proof, depth + 1))),
                address_space: MemoryRegion::UnknownHeap,
                evidence: proof.clone(),
            },
            0x10 => match model.element_type_index {
                Some(element) => wrap_by_ref(
                    self.resolve_type(element, proof, depth + 1),
                    model.attributes,
                    proof,
                ),
                None => TypeConstraint::ManagedByRef {
                    ty: model
                        .type_definition_index
                        .and_then(|i| self.type_key_for(i)),
                    evidence: proof.clone(),
                    direction: direction_from(model.attributes),
                    erased_reference: false,
                },
            },
            0x11 => self.value_type_from_index(model.type_definition_index, proof),
            0x12 => TypeConstraint::ManagedReference {
                ty: model
                    .type_definition_index
                    .and_then(|i| self.type_key_for(i)),
                evidence: proof.clone(),
            },
            0x13 | 0x1E => TypeConstraint::ManagedReference {
                ty: Some(self.type_parameter_key(model)),
                evidence: proof.clone(),
            },
            0x15 => self.generic_instance_type(model, proof, depth),
            0x16 => TypeConstraint::ManagedValue {
                ty: TypeKey::new("System.Private.CoreLib", "System", "TypedReference"),
                evidence: proof.clone(),
            },
            0x18 => int_ty(64, Signedness::Signed, false),
            0x19 => int_ty(64, Signedness::Unsigned, false),
            0x1B => TypeConstraint::NativePointer {
                pointee: None,
                address_space: MemoryRegion::UnknownHeap,
                evidence: proof.clone(),
            },
            0x1C => TypeConstraint::ManagedReference {
                ty: Some(TypeKey::new("System.Private.CoreLib", "System", "Object")),
                evidence: proof.clone(),
            },
            0x1D => self.array_type(model.element_type_index, 1, proof, depth),
            0x14 => self.array_type(
                model.element_type_index,
                model.array_rank.max(2),
                proof,
                depth,
            ),
            0x1F | 0x20 => match model.element_type_index {
                Some(modified) => self.resolve_type(modified, proof, depth + 1),
                None => TypeConstraint::unknown(proof.clone()),
            },
            _ => TypeConstraint::unknown(proof.clone()),
        };
        if model.kind != 0x10 && model.by_ref {
            wrap_by_ref(resolved, model.attributes, proof)
        } else {
            resolved
        }
    }

    fn array_type(
        &self,
        element_type_index: Option<i32>,
        rank: i32,
        proof: &EvidenceSet,
        depth: usize,
    ) -> TypeConstraint {
        let Some(index) = element_type_index else {
            return TypeConstraint::ManagedReference {
                ty: None,
                evidence: proof.clone(),
            };
        };
        let element = self.resolve_type(index, proof, depth + 1);
        match ManagedArrayType::try_create_rank(&element, rank) {
            Some(array) => TypeConstraint::ManagedReference {
                ty: Some(array),
                evidence: proof.clone(),
            },
            None => TypeConstraint::ManagedReference {
                ty: None,
                evidence: proof.clone(),
            },
        }
    }

    fn value_type_from_index(
        &self,
        definition_index: Option<i32>,
        proof: &EvidenceSet,
    ) -> TypeConstraint {
        match definition_index.and_then(|i| self.type_key_for(i)) {
            Some(key) => TypeConstraint::ManagedValue {
                ty: key,
                evidence: proof.clone(),
            },
            None => TypeConstraint::unknown(proof.clone()),
        }
    }

    fn generic_instance_type(
        &self,
        model: &TypeModel,
        proof: &EvidenceSet,
        depth: usize,
    ) -> TypeConstraint {
        let key = self.instantiated_type_key(model, proof, depth);
        let definition = model
            .generic_definition_index
            .or(model.type_definition_index);
        let is_value = definition
            .and_then(|i| self.type_definition(i))
            .is_some_and(|d| self.is_value_type_definition(&d.value));
        match (key, is_value) {
            (Some(k), true) => TypeConstraint::ManagedValue {
                ty: k,
                evidence: proof.clone(),
            },
            (k, _) => TypeConstraint::ManagedReference {
                ty: k,
                evidence: proof.clone(),
            },
        }
    }

    /// C# `InstantiatedTypeKey`：GENERICINST 的键带上按 Il2CppType 下标解出的实参键。
    pub(crate) fn instantiated_type_key(
        &self,
        model: &TypeModel,
        proof: &EvidenceSet,
        depth: usize,
    ) -> Option<TypeKey> {
        if matches!(model.kind, 0x13 | 0x1E) {
            return Some(self.type_parameter_key(model));
        }
        let definition_index = model
            .type_definition_index
            .or(model.generic_definition_index);
        let definition = definition_index.and_then(|i| self.type_key_for(i));
        if model.kind != 0x15 || model.generic_argument_type_indices.is_empty() || depth >= 8 {
            return definition;
        }
        let definition = definition?;
        let mut arguments: Vec<TypeKey> = Vec::new();
        for arg_index in &model.generic_argument_type_indices {
            let resolved = self.resolve_type(*arg_index, proof, depth + 1);
            let key = managed_type_of(&resolved).or_else(|| ManagedArrayType::key_of(&resolved))?;
            arguments.push(key);
        }
        let mut closed = definition;
        closed.generic_arguments = Arc::from(arguments);
        Some(closed)
    }

    pub(crate) fn type_parameter_position(&self, model: &TypeModel) -> Option<i32> {
        let Some(global) = model.generic_parameter_index else {
            return Some(0);
        };
        if let Some(position) = self.facts.generic_parameter_positions().get(&global) {
            return Some(*position);
        }
        (global < 16).then_some(global)
    }

    fn type_parameter_key(&self, model: &TypeModel) -> TypeKey {
        // C# `TypeParameterKey`：只有双重泛型（类带形参的方法上的 MVAR）才用
        // `TM` 前缀，单层 MVAR 与 VAR 一样写 `T`（见 `is_double_generic_method_parameter`）。
        let prefix = if model.kind == 0x1E && self.is_double_generic_method_parameter(model) {
            "TM"
        } else {
            "T"
        };
        match self.type_parameter_position(model) {
            Some(0) => TypeKey::new("", "", prefix),
            Some(position) => TypeKey::new("", "", format!("{prefix}{position}")),
            None => TypeKey::new(
                "",
                "",
                format!("{prefix}{}", model.generic_parameter_index.unwrap_or(0)),
            ),
        }
    }

    /// C# `IsDoubleGenericMethodParameter` 的元数据支（逐行对应 10165–10173 行）：
    /// 知道 `GenericParameterIndex` 且该形参是方法形参、宿主方法声明类型带形参时为真。
    /// NOTE(port): C# 还有 `SemanticMethodContext.Current` 的回退支（10175–10189 行）；
    /// Rust 的 `SemanticMethodContext` 只存 `MethodKey`，其 `declaring_type.arity() > 0`
    /// 或已构造即命中，但 `find_method` 未就绪时无从落到形参表。归一到原 NOTE。
    fn is_double_generic_method_parameter(&self, model: &TypeModel) -> bool {
        let Some(global) = model.generic_parameter_index else {
            return false;
        };
        match self.facts.generic_parameters().get(&global) {
            Some(info) if info.is_method => {
                self.method_definition(info.owner_index)
                    .is_some_and(|owner| {
                        self.type_has_generic_parameters(owner.value.declaring_type_index)
                    })
            }
            _ => false,
        }
    }

    /// C# `TypeHasGenericParameters`：类型或任一外层带泛型形参。
    fn type_has_generic_parameters(&self, type_index: i32) -> bool {
        if self.facts.has_type_generic_parameters(type_index) {
            return true;
        }
        let mut current = Some(type_index);
        for _ in 0..8 {
            let Some(index) = current else { break };
            if self.facts.has_type_generic_parameters(index) {
                return true;
            }
            let Some(fact) = self.type_definition(index) else {
                break;
            };
            if fact.value.name.contains('`') {
                return true;
            }
            current = fact.value.declaring_type_index;
        }
        false
    }

    /// C# `ResolveInstantiatedType`：顶层 VAR→类实参、MVAR→方法实参，嵌套按模型代换。
    pub fn resolve_instantiated_type(
        &self,
        type_index: i32,
        class_arguments: &[i32],
        method_arguments: &[i32],
        evidence: &EvidenceSet,
    ) -> TypeConstraint {
        let Some(model) = self.type_model_ref(type_index).filter(|m| m.can_rewrite()) else {
            return TypeConstraint::unknown(evidence.clone());
        };
        let model = &model.value;
        let arguments: &[i32] = match model.kind {
            0x13 => class_arguments,
            0x1E => method_arguments,
            _ => &[],
        };
        if matches!(model.kind, 0x13 | 0x1E) {
            let Some(slot) = self.type_parameter_position(model) else {
                return TypeConstraint::unknown(evidence.clone());
            };
            if slot < 0 || slot as usize >= arguments.len() {
                return TypeConstraint::unknown(evidence.clone());
            }
            let mut closed = self.resolve_type(arguments[slot as usize], evidence, 0);
            if matches!(&closed, TypeConstraint::ManagedReference { ty: Some(k), .. }
                if k.namespace.as_ref() == "System" && k.name.as_ref() == "Object")
            {
                closed = TypeConstraint::ManagedReference {
                    ty: None,
                    evidence: evidence.clone(),
                };
            }
            return if model.by_ref {
                wrap_by_ref(closed, model.attributes, evidence)
            } else {
                closed
            };
        }
        if let Some(instantiated) =
            self.instantiated_model_type(type_index, class_arguments, method_arguments, evidence, 0)
        {
            return instantiated;
        }
        let resolved = self.resolve_type(type_index, evidence, 0);
        if class_arguments.is_empty() {
            return resolved;
        }
        let keys: Option<Vec<TypeKey>> = class_arguments
            .iter()
            .map(|arg| {
                let r = self.resolve_type(*arg, evidence, 0);
                managed_type_of(&r).or_else(|| ManagedArrayType::key_of(&r))
            })
            .collect();
        match keys {
            Some(keys) => substitute_type_parameters(&resolved, &keys),
            None => resolved,
        }
    }

    fn instantiated_model_type(
        &self,
        type_index: i32,
        class_arguments: &[i32],
        method_arguments: &[i32],
        evidence: &EvidenceSet,
        depth: usize,
    ) -> Option<TypeConstraint> {
        if depth >= 8 || (class_arguments.is_empty() && method_arguments.is_empty()) {
            return None;
        }
        let model = self
            .type_model(type_index)
            .filter(|m| m.can_rewrite())?
            .value
            .clone();
        if !self.mentions_type_parameter(&model, 0) {
            return None;
        }
        let part = |index: i32, shared_form: bool, this: &Self| -> Option<TypeConstraint> {
            let part_model = this
                .type_model(index)
                .filter(|m| m.can_rewrite())?
                .value
                .clone();
            if matches!(part_model.kind, 0x13 | 0x1E) {
                let arguments = if part_model.kind == 0x13 {
                    class_arguments
                } else {
                    method_arguments
                };
                let closed = this
                    .type_parameter_position(&part_model)
                    .filter(|slot| *slot >= 0 && (*slot as usize) < arguments.len())
                    .map(|slot| this.resolve_type(arguments[slot as usize], evidence, 0));
                return match closed {
                    Some(c)
                        if shared_form
                            || !matches!(&c, TypeConstraint::ManagedReference { ty: Some(k), .. }
                                if k.namespace.as_ref() == "System" && k.name.as_ref() == "Object") =>
                    {
                        Some(c)
                    }
                    _ => Some(this.resolve_type(index, evidence, 0)),
                };
            }
            this.instantiated_model_type(
                index,
                class_arguments,
                method_arguments,
                evidence,
                depth + 1,
            )
            .or_else(|| Some(this.resolve_type(index, evidence, 0)))
        };
        let mut resolved: Option<TypeConstraint> = match model.kind {
            0x15 => {
                let definition_index = model
                    .generic_definition_index
                    .or(model.type_definition_index);
                let definition = definition_index.and_then(|i| self.type_key_for(i))?;
                if model.generic_argument_type_indices.is_empty() {
                    return None;
                }
                let is_value = definition_index
                    .and_then(|i| self.type_definition(i))
                    .is_some_and(|d| self.is_value_type_definition(&d.value));
                let layout_bound = is_value && self.layout_depends_on_generic_parameter(type_index);
                let mut arguments: Vec<TypeKey> = Vec::new();
                for arg_index in &model.generic_argument_type_indices {
                    let part_ty = part(*arg_index, layout_bound, self)?;
                    let key =
                        managed_type_of(&part_ty).or_else(|| ManagedArrayType::key_of(&part_ty))?;
                    arguments.push(key);
                }
                let mut closed = definition;
                closed.generic_arguments = Arc::from(arguments);
                Some(if is_value {
                    TypeConstraint::ManagedValue {
                        ty: closed,
                        evidence: evidence.clone(),
                    }
                } else {
                    TypeConstraint::ManagedReference {
                        ty: Some(closed),
                        evidence: evidence.clone(),
                    }
                })
            }
            0x1D | 0x14 => {
                let element = model.element_type_index?;
                let element_type = part(element, false, self)?;
                let rank = if model.kind == 0x1D {
                    1
                } else {
                    model.array_rank.max(2)
                };
                ManagedArrayType::try_create_rank(&element_type, rank).map(|array| {
                    TypeConstraint::ManagedReference {
                        ty: Some(array),
                        evidence: evidence.clone(),
                    }
                })
            }
            0x10 => {
                let referent = model.element_type_index?;
                let pointee = part(referent, false, self)?;
                Some(wrap_by_ref(pointee, model.attributes, evidence))
            }
            _ => None,
        };
        if model.by_ref
            && let Some(r) = resolved.take()
        {
            resolved = Some(wrap_by_ref(r, model.attributes, evidence));
        }
        resolved
    }

    fn mentions_type_parameter(&self, model: &TypeModel, depth: usize) -> bool {
        if matches!(model.kind, 0x13 | 0x1E) {
            return true;
        }
        if depth >= 8 {
            return false;
        }
        let mut indices: Vec<i32> = model.generic_argument_type_indices.clone();
        if let Some(element) = model.element_type_index {
            indices.push(element);
        }
        indices.iter().any(|index| {
            self.type_model(*index)
                .is_some_and(|part| self.mentions_type_parameter(&part.value, depth + 1))
        })
    }

    /// C# `MentionsGenericOrFgsPlaceholder`（FactDbSemanticAdapters.cs:9544–9556）。
    fn mentions_generic_or_fgs_placeholder(&self, type_index: i32, depth: usize) -> bool {
        if depth > 8 {
            return false;
        }
        let Some(model) = self.type_model(type_index) else {
            return false;
        };
        let model = &model.value;
        matches!(model.kind, 0x13 | 0x1E)
            || self.is_fgs_placeholder_type_index(type_index)
            || model
                .element_type_index
                .is_some_and(|element| self.mentions_generic_or_fgs_placeholder(element, depth + 1))
            || model
                .generic_argument_type_indices
                .iter()
                .any(|argument| self.mentions_generic_or_fgs_placeholder(*argument, depth + 1))
    }

    /// C# `IsFgsPlaceholderTypeIndex`（FactDbSemanticAdapters.cs:9451–9455）。
    fn is_fgs_placeholder_type_index(&self, type_index: i32) -> bool {
        let Some(model) = self.type_model(type_index) else {
            return false;
        };
        let Some(definition) = model
            .value
            .generic_definition_index
            .or(model.value.type_definition_index)
        else {
            return false;
        };
        self.type_definition(definition).is_some_and(|definition| {
            super::fully_shared_generic_abi::FullySharedGenericAbi::contains_marker(Some(
                &definition.value.name,
            ))
        })
    }

    fn layout_depends_on_generic_parameter(&self, type_index: i32) -> bool {
        self.layout_depends_on_generic_parameter_with(type_index, 0, &[], &[], None)
    }

    /// C# `Bound`（FactDbSemanticAdapters.cs:9391–9407）：实参表里的 VAR / MVAR 换成
    /// 外层实例的实参；外层没给时原样。
    fn bound_argument(&self, argument: i32, bound: &[i32], method_bound: &[i32]) -> i32 {
        let Some(model_fact) = self.type_model(argument) else {
            return argument;
        };
        let model = &model_fact.value;
        let Some(position) = self.type_parameter_position(model) else {
            return argument;
        };
        if position < 0 {
            return argument;
        }
        let position = position as usize;
        if model.kind == 0x13 && position < bound.len() {
            return bound[position];
        }
        if model.kind == 0x1E && position < method_bound.len() {
            return method_bound[position];
        }
        argument
    }

    /// C# `LayoutDependsOnGenericParameter`（FactDbSemanticAdapters.cs:9193–9316）完整移植。
    fn layout_depends_on_generic_parameter_with(
        &self,
        type_model_index: i32,
        depth: usize,
        bound: &[i32],
        method_bound: &[i32],
        method_fallback: Option<&MethodKey>,
    ) -> bool {
        if !self.mentions_generic_or_fgs_placeholder(type_model_index, 0) {
            return false;
        }
        if depth > 6 {
            return true;
        }
        let Some(model_fact) = self.type_model(type_model_index) else {
            return true;
        };
        let model = model_fact.value.clone();
        // byref（ref T）与指针（T*）永远占 8 字节，不随 T 变布局；CMOD_REQD/CMOD_OPT 透传底层元素。
        if model.by_ref || matches!(model.kind, 0x0F | 0x10) {
            return false;
        }
        if matches!(model.kind, 0x1F | 0x20)
            && let Some(unwrapped) = model.element_type_index
        {
            return self.layout_depends_on_generic_parameter_with(
                unwrapped,
                depth + 1,
                bound,
                method_bound,
                method_fallback,
            );
        }
        // 完全共享占位本身体积未知。
        if self.is_fgs_placeholder_type_index(type_model_index) {
            return true;
        }
        // VAR / MVAR：优先看元数据引用约束，再看实例化实参表。
        if matches!(model.kind, 0x13 | 0x1E) {
            return self.type_parameter_layout_depends(
                type_model_index,
                &model,
                depth,
                bound,
                method_bound,
                method_fallback,
            );
        }
        // string / 非占位 class / array / object / szarray 恒为 8 字节托管引用指针；基元与 Void 体积固定。
        if matches!(model.kind, 0x0E | 0x12 | 0x14 | 0x1C | 0x1D | 0x18 | 0x19)
            || (0x01..=0x0D).contains(&model.kind)
        {
            return false;
        }
        let Some(definition_index) = model
            .generic_definition_index
            .or(model.type_definition_index)
        else {
            return true;
        };
        let Some(type_fact) = self.type_definition(definition_index) else {
            return true;
        };
        let definition = type_fact.value;
        // 泛型类（如 Dictionary<TKey, TValue>、ObservablePref<TValue>）恒为 8 字节堆引用指针。
        if !self.is_value_type_in_index(definition.index) {
            return false;
        }
        // 这一层实例的实参：里面提到外层的 VAR / MVAR 时先换成外层的实参。
        let arguments: Vec<i32> = if model.generic_argument_type_indices.is_empty() {
            bound.to_vec()
        } else {
            model
                .generic_argument_type_indices
                .iter()
                .map(|argument| self.bound_argument(*argument, bound, method_bound))
                .collect()
        };
        // 嵌套值类型（未自带 GenericArgumentTypeIndices）的 VAR 仍沿用外层类的实参表与方法回退。
        let field_method_fallback: Option<&MethodKey> = if model.generic_argument_type_indices.is_empty() {
            method_fallback
        } else {
            None
        };
        let end = definition.fields.start + definition.fields.count;
        for index in definition.fields.start..end {
            let Some(field_fact) = self.field_definition(index) else {
                return true;
            };
            let Some(field_type) = field_fact.value.type_index else {
                return true;
            };
            let Some(field_model_fact) = self.type_model(field_type) else {
                return true;
            };
            if self.is_static_field(&field_fact.value) {
                continue;
            }
            // 解包 volatile 等 CMOD_REQD/CMOD_OPT 修饰，再优先排除 ref 字段与 T* 指针字段。
            let mut effective_field_type = field_type;
            let mut effective_field_model = field_model_fact.value.clone();
            for _ in 0..4 {
                if !matches!(effective_field_model.kind, 0x1F | 0x20) {
                    break;
                }
                let Some(next_elem) = effective_field_model.element_type_index else {
                    break;
                };
                let Some(next_model) = self.type_model(next_elem) else {
                    break;
                };
                effective_field_type = next_elem;
                effective_field_model = next_model.value;
            }
            if effective_field_model.by_ref || matches!(effective_field_model.kind, 0x0F | 0x10) {
                continue;
            }
            if matches!(effective_field_model.kind, 0x13 | 0x1E) {
                if self.type_parameter_layout_depends(
                    effective_field_type,
                    &effective_field_model,
                    depth + 1,
                    &arguments,
                    method_bound,
                    field_method_fallback,
                ) {
                    return true;
                }
                continue;
            }
            if self.is_fgs_placeholder_type_index(effective_field_type) {
                return true;
            }
            if let Some(field_definition) = effective_field_model
                .generic_definition_index
                .or(effective_field_model.type_definition_index)
                && self.is_value_type_in_index(field_definition)
                && self.layout_depends_on_generic_parameter_with(
                    effective_field_type,
                    depth + 1,
                    &arguments,
                    method_bound,
                    field_method_fallback,
                )
            {
                return true;
            }
        }
        false
    }


    /// C# `SubstitutedType`（GenericLayout.cs 1787–1870）：签名里的类型形参按
    /// `method` 代换——VAR 换声明类型实参、MVAR 换方法实参、GENERICINST 里先代换，
    /// 其余照原样解析；实参不够代换时为 `None`。`parameters_in_scope` 的语义同 C#：
    /// 实参里带本作用域形参的结果照收（见 `in_scope_parameter`/`in_scope_instance`）。
    pub(crate) fn substituted_type(
        &self,
        type_index: i32,
        model: &TypeModel,
        method: &MethodKey,
        evidence: &EvidenceSet,
        parameters_in_scope: bool,
    ) -> Option<TypeConstraint> {
        self.substituted_type_depth(type_index, model, method, evidence, parameters_in_scope, 0)
    }

    fn substituted_type_depth(
        &self,
        type_index: i32,
        model: &TypeModel,
        method: &MethodKey,
        evidence: &EvidenceSet,
        parameters_in_scope: bool,
        depth: i32,
    ) -> Option<TypeConstraint> {
        if depth >= 32 {
            return Some(self.resolve_type(type_index, evidence, 0));
        }
        let arguments = method.declaring_type.arguments();
        match model.kind {
            0x13 => {
                let parameter = model.generic_parameter_index?;
                let position = *self.facts.generic_parameter_positions().get(&parameter)?;
                if arguments.is_empty() || position < 0 || position as usize >= arguments.len() {
                    return None;
                }
                let argument = arguments[position as usize].clone();
                self.size_align_of_key(&argument, evidence, 0, false)
                    .map(|(_, _, ty)| ty)
                    .or_else(|| self.in_scope_parameter(&argument, parameters_in_scope, evidence))
                    .or_else(|| self.in_scope_instance(&argument, parameters_in_scope, evidence))
            }
            0x1E => {
                let method_arguments = method.arguments();
                let parameter = model.generic_parameter_index?;
                let position = *self.facts.generic_parameter_positions().get(&parameter)?;
                if method_arguments.is_empty()
                    || position < 0
                    || position as usize >= method_arguments.len()
                {
                    return None;
                }
                let argument = method_arguments[position as usize].clone();
                self.size_align_of_key(&argument, evidence, 0, false)
                    .map(|(_, _, ty)| ty)
                    .or_else(|| self.in_scope_parameter(&argument, parameters_in_scope, evidence))
                    .or_else(|| self.in_scope_instance(&argument, parameters_in_scope, evidence))
            }
            0x15 => {
                let key = self.instantiated_type_key_with_substitution(
                    model,
                    arguments,
                    evidence,
                    0,
                    method.arguments(),
                )?;
                if !parameters_in_scope
                    && key
                        .arguments()
                        .iter()
                        .any(|argument| self.is_unbound_type_parameter_key(argument, 0))
                {
                    return None;
                }
                let definition = model
                    .generic_definition_index
                    .or(model.type_definition_index);
                let is_value = definition
                    .and_then(|index| self.type_definition(index))
                    .is_some_and(|found| self.is_value_type_definition(&found.value));
                Some(if is_value {
                    TypeConstraint::ManagedValue {
                        ty: key,
                        evidence: evidence.clone(),
                    }
                } else {
                    TypeConstraint::ManagedReference {
                        ty: Some(key),
                        evidence: evidence.clone(),
                    }
                })
            }
            0x14 | 0x1D => {
                let Some(array) =
                    self.substituted_key(type_index, arguments, evidence, 0, method.arguments())
                else {
                    return Some(self.resolve_type(type_index, evidence, 0));
                };
                if parameters_in_scope || !Self::contains_type_parameter(&array, 0) {
                    Some(TypeConstraint::ManagedReference {
                        ty: Some(array),
                        evidence: evidence.clone(),
                    })
                } else {
                    None
                }
            }
            0x0F => Some(
                self.substituted_pointer_type(model, arguments, evidence, 0, method.arguments())
                    .unwrap_or_else(|| self.resolve_type(type_index, evidence, 0)),
            ),
            0x1F | 0x20 => match model.element_type_index {
                Some(element) if element != type_index => match self.type_model(element) {
                    Some(element_fact) => self.substituted_type_depth(
                        element,
                        &element_fact.value,
                        method,
                        evidence,
                        parameters_in_scope,
                        depth + 1,
                    ),
                    None => Some(self.resolve_type(type_index, evidence, 0)),
                },
                _ => Some(self.resolve_type(type_index, evidence, 0)),
            },
            _ => Some(self.resolve_type(type_index, evidence, 0)),
        }
    }

    /// C# `InScopeParameter`（GenericLayout.cs 1916–1919）：作用域内的类型形参代换成它自己。
    fn in_scope_parameter(
        &self,
        argument: &TypeKey,
        parameters_in_scope: bool,
        evidence: &EvidenceSet,
    ) -> Option<TypeConstraint> {
        (parameters_in_scope && self.substituted_type_parameter_slot(argument).is_some()).then(
            || TypeConstraint::ManagedReference {
                ty: Some(argument.clone()),
                evidence: evidence.clone(),
            },
        )
    }

    /// C# `InScopeInstance`（1922–1930）：实参是含调用方形参的泛型实例时按定义定值/引用。
    /// NOTE(port): C# 的 `TypeDefinitionFor(argument)` 精确拼法在 Rust 无对应，
    /// 以中心 `type_key_definition_index_for`（`match_unique_type`）承担。
    fn in_scope_instance(
        &self,
        argument: &TypeKey,
        parameters_in_scope: bool,
        evidence: &EvidenceSet,
    ) -> Option<TypeConstraint> {
        if !parameters_in_scope || !argument.is_constructed() {
            return None;
        }
        let index = self.type_key_definition_index_for(argument)?;
        let definition = self.type_definition(index)?;
        Some(if self.is_value_type_definition(&definition.value) {
            TypeConstraint::ManagedValue {
                ty: argument.clone(),
                evidence: evidence.clone(),
            }
        } else {
            TypeConstraint::ManagedReference {
                ty: Some(argument.clone()),
                evidence: evidence.clone(),
            }
        })
    }

    /// C# `IsUnboundTypeParameterKey`（1932–1965）。
    fn is_unbound_type_parameter_key(&self, key: &TypeKey, depth: i32) -> bool {
        if depth > 16 {
            return false;
        }
        if self.substituted_type_parameter_slot(key).is_some() {
            return true;
        }
        let rank = ManagedArrayType::rank_of_name(&key.name);
        if rank >= 1 {
            let suffix = ManagedArrayType::rank_suffix(rank);
            if let Some(stripped_name) = key.name.strip_suffix(&suffix) {
                let mut stripped = key.clone();
                stripped.name = Arc::from(stripped_name);
                if self.is_unbound_type_parameter_key(&stripped, depth + 1) {
                    return true;
                }
            }
        }
        key.is_constructed()
            && key
                .arguments()
                .iter()
                .any(|argument| self.is_unbound_type_parameter_key(argument, depth + 1))
    }

    /// C# `TypeParameterSlot`（FactDbSemanticAdapters.cs 1203–1234）的本地镜像：
    /// 类级 `T`/`T1`/… 与方法级 `TM`/`TM1`/… 的位置；大下标才回查全局位置表。
    /// （同名逻辑在 generic-constraints partial 另有一份私有实现，签名相同无法同名共存。）
    fn substituted_type_parameter_slot(&self, key: &TypeKey) -> Option<i32> {
        if !key.assembly.is_empty() || !key.namespace.is_empty() || key.is_constructed() {
            return None;
        }
        if let Some(method_slot) = Self::positional_method_type_parameter(key) {
            return Some(method_slot);
        }
        if key.name.as_ref() == "T" {
            return Some(0);
        }
        if !key.name.starts_with('T') {
            return None;
        }
        let index: i32 = key.name[1..].parse().ok()?;
        if index < 16 {
            return Some(index);
        }
        self.facts
            .generic_parameter_positions()
            .get(&index)
            .copied()
    }

    pub(crate) fn type_key_definition_index_for(&self, key: &TypeKey) -> Option<i32> {
        self.match_unique_type(key)
            .map(|definition| definition.value.index)
    }

    // ---- TypesMatching / MatchesOwner（C# 7228–7463 行的可用支）----

    pub(crate) fn readable_types_cache(
        &self,
    ) -> &Mutex<IndexMap<TypeKey, Arc<[ProvenFact<TypeDefinition>]>>> {
        &self.readable_types_cache
    }

    pub(crate) fn nested_by_flattened_name(
        &self,
    ) -> &Mutex<Option<Arc<IndexMap<(String, String), Arc<[ProvenFact<TypeDefinition>]>>>>> {
        &self.nested_by_flattened_name
    }

    pub(crate) fn instantiation_addresses_slot(
        &self,
    ) -> &Mutex<Option<Arc<IndexMap<(String, u32), Arc<[u64]>>>>> {
        &self.instantiation_addresses
    }

    pub(crate) fn trivial_constructors_slot(
        &self,
    ) -> &Mutex<IndexMap<(TypeKey, i32), Option<Arc<[FieldKey]>>>> {
        &self.trivial_constructors
    }

    pub(crate) fn own_arity_chains_slot(
        &self,
    ) -> &Mutex<IndexMap<(String, String, i32), Option<Arc<[i32]>>>> {
        &self.own_arity_chains
    }

    pub(crate) fn accessor_body_lifter_slot(
        &self,
    ) -> &Mutex<Option<Arc<dyn Fn(&MethodKey) -> Option<SemanticMethod> + Send + Sync>>> {
        &self.accessor_body_lifter
    }

    pub(crate) fn structured_accessor_body_lifter_slot(
        &self,
    ) -> &Mutex<
        Option<
            Arc<
                dyn Fn(&MethodKey) -> Option<crate::structuring::structured_ast::StructuredMethod>
                    + Send
                    + Sync,
            >,
        >,
    > {
        &self.structured_accessor_body_lifter
    }

    pub(crate) fn printed_arguments_slot(
        &self,
    ) -> &Mutex<Option<Arc<IndexMap<String, Vec<TypeKey>>>>> {
        &self.printed_arguments
    }

    pub(crate) fn canonical_cache_slot(&self) -> &Mutex<IndexMap<TypeKey, TypeKey>> {
        &self.canonical_cache
    }

    pub(crate) fn supertypes_cache_slot(
        &self,
    ) -> &Mutex<IndexMap<TypeKey, Option<Arc<[TypeKey]>>>> {
        &self.supertypes_cache
    }

    /// 装上 C# `DeclaredInterfaces` 回调（typedef 下标 → 本类声明的接口下标）。
    pub fn set_declared_interfaces(
        &self,
        callback: Option<Arc<dyn Fn(i32) -> Arc<[i32]> + Send + Sync>>,
    ) {
        *self
            .declared_interfaces
            .lock()
            .expect("declared_interfaces poisoned") = callback;
    }

    pub(crate) fn declared_interfaces_callback(
        &self,
    ) -> Option<Arc<dyn Fn(i32) -> Arc<[i32]> + Send + Sync>> {
        self.declared_interfaces
            .lock()
            .expect("declared_interfaces poisoned")
            .clone()
    }

    pub(crate) fn instantiation_addresses_value(
        &self,
    ) -> Option<Arc<IndexMap<(String, u32), Arc<[u64]>>>> {
        self.instantiation_addresses
            .lock()
            .expect("instantiation_addresses poisoned")
            .clone()
    }

    /// C# `MatchesOwner`（7421–7463 行）：程序集兼容 + 嵌套点拼名支（`MatchesNestedPath`）
    /// + 名字（`NamesMatch`）+ 命名空间（含嵌套外层全名支）。
    pub(crate) fn matches_owner(&self, fact: &TypeDefinition, owner: &TypeKey) -> bool {
        let full_name = owner.full_name();
        self.matches_owner_with_full_name(fact, owner, &full_name)
    }

    fn matches_owner_with_full_name(
        &self,
        fact: &TypeDefinition,
        owner: &TypeKey,
        full_name: &str,
    ) -> bool {
        use super::compiler_generated_names::CompilerGeneratedNames;
        if !owner.assembly.is_empty()
            && !fact.assembly_name.is_empty()
            && fact.assembly_name.as_str() != &*owner.assembly
        {
            return false;
        }
        if owner.name.contains('.') && self.matches_nested_path(fact, owner) {
            return true;
        }
        let name_matched = Self::names_match(&fact.name, &owner.name)
            || Self::names_match(&fact.name, full_name)
            || (owner.is_constructed()
                && self.generic_parameter_count(fact.index) == owner.arguments().len() as i32
                && (CompilerGeneratedNames::same_type_name_allowing_stripped_arity(
                    &fact.name,
                    &owner.name,
                ) || CompilerGeneratedNames::same_type_name_allowing_stripped_arity(
                    &fact.name,
                    full_name,
                )));
        if !name_matched {
            return false;
        }
        if owner.namespace.is_empty() || fact.namespace.as_str() == &*owner.namespace {
            return true;
        }
        let Some(outer) = fact.declaring_type_index else {
            return false;
        };
        let Some(parent) = self.type_key_for(outer) else {
            return false;
        };
        CompilerGeneratedNames::same_type_name(&parent.name, &owner.namespace)
            || CompilerGeneratedNames::same_type_name_allowing_stripped_arity(
                &parent.name,
                &owner.namespace,
            )
            || CompilerGeneratedNames::same_type_name_allowing_stripped_arity(
                &parent.full_name(),
                &owner.namespace,
            )
            || parent.full_name() == owner.namespace.as_ref()
    }

    fn names_match(fact_name: &str, owner_name: &str) -> bool {
        use super::compiler_generated_names::CompilerGeneratedNames;
        CompilerGeneratedNames::same_type_name(fact_name, owner_name)
            || (CompilerGeneratedNames::looks_like_compiler_generated_type(owner_name)
                && CompilerGeneratedNames::same_type_name_allowing_stripped_arity(
                    fact_name, owner_name,
                ))
    }

    fn strip_arity_alias(name: &str) -> String {
        match name.rfind('`') {
            Some(tick)
                if tick > 0
                    && tick < name.len() - 1
                    && name[tick + 1..].bytes().all(|b| b.is_ascii_digit()) =>
            {
                name[..tick].to_string()
            }
            _ => name.to_string(),
        }
    }

    fn type_name_aliases(name: &str) -> Vec<String> {
        use super::compiler_generated_names::CompilerGeneratedNames;
        let simple = CompilerGeneratedNames::nested_simple_name(name);
        let normalized = CompilerGeneratedNames::normalize(name);
        let simple_norm = CompilerGeneratedNames::normalize(&simple);
        let definition = CompilerGeneratedNames::generic_definition_name(&simple);
        let definition_norm = CompilerGeneratedNames::normalize(&definition);
        let stem = Self::strip_arity_alias(&definition_norm);
        let mut aliases = vec![normalized, simple_norm, definition_norm.clone(), stem];
        aliases.sort_unstable();
        aliases.dedup();
        aliases
    }

    fn type_name_alias_index(&self) -> Arc<TypeNameAliasIndex> {
        use super::compiler_generated_names::CompilerGeneratedNames;
        let count = self.facts().types().len() as i32;
        {
            let guard = self
                .type_name_alias_index
                .lock()
                .expect("type_name_alias_index poisoned");
            if let Some(index) = guard.as_ref()
                && index.version == count
            {
                return index.clone();
            }
        }
        let mut by_alias: rustc_hash::FxHashMap<String, Vec<usize>> =
            rustc_hash::FxHashMap::default();
        let mut order: Vec<i32> = Vec::with_capacity(count as usize);
        for (position, (type_index, fact)) in self.facts().types().iter().enumerate() {
            order.push(*type_index);
            let name = &fact.value.name;
            let simple = CompilerGeneratedNames::nested_simple_name(name);
            let normalized = CompilerGeneratedNames::normalize(name);
            let simple_norm = CompilerGeneratedNames::normalize(&simple);
            let definition = CompilerGeneratedNames::generic_definition_name(&simple);
            let definition_norm = CompilerGeneratedNames::normalize(&definition);
            let stem = Self::strip_arity_alias(&definition_norm);
            for alias in [normalized, simple_norm, definition_norm, stem] {
                let list = by_alias.entry(alias).or_default();
                if list.last() != Some(&position) {
                    list.push(position);
                }
            }
        }
        let built = Arc::new(TypeNameAliasIndex {
            version: count,
            by_alias,
            order,
        });
        *self
            .type_name_alias_index
            .lock()
            .expect("type_name_alias_index poisoned") = Some(built.clone());
        built
    }

    /// `MatchesOwner` 的候选超集（按类型表原序）。调用方仍需用 `matches_owner_with_full_name` 过一遍。
    fn type_matching_candidates(&self, owner: &TypeKey, full_name: &str) -> Vec<ProvenFact<TypeDefinition>> {
        let index = self.type_name_alias_index();
        let mut positions: Vec<usize> = Vec::new();
        let mut owner_aliases = Self::type_name_aliases(&owner.name);
        if full_name != &*owner.name {
            owner_aliases.extend(Self::type_name_aliases(full_name));
        }
        owner_aliases.sort_unstable();
        owner_aliases.dedup();
        for alias in &owner_aliases {
            if let Some(list) = index.by_alias.get(alias) {
                positions.extend_from_slice(list);
            }
        }
        positions.sort_unstable();
        positions.dedup();
        let types = self.facts().types();
        positions
            .into_iter()
            .filter_map(|position| {
                index
                    .order
                    .get(position)
                    .and_then(|type_index| types.get(type_index))
                    .cloned()
            })
            .collect()
    }

    /// C# `TypesMatching`（7228–7263 行）：memo 化（类型表条数变了整体作废）后调
    /// `TypesMatchingUncached`。裸泛型诊断（`IL2CPP_TRACE_BAREGENERIC`）无 Rust 对应面，不移植。
    pub(crate) fn types_matching(
        &self,
        owner: &TypeKey,
        context_declaring_type: Option<&TypeKey>,
    ) -> Vec<ProvenFact<TypeDefinition>> {
        self.types_matching_shared(owner, context_declaring_type).to_vec()
    }

    /// 与 [`Self::types_matching`] 同义，但命中缓存时只克隆 `Arc`，不把整列
    /// `ProvenFact<TypeDefinition>` 深拷一遍（只读单个候选的调用方走这条）。
    pub(crate) fn types_matching_shared(
        &self,
        owner: &TypeKey,
        context_declaring_type: Option<&TypeKey>,
    ) -> Arc<[ProvenFact<TypeDefinition>]> {
        self.refresh_types_matching_caches();
        let cache_key = (owner.clone(), context_declaring_type.cloned());
        if let Some(cached) = self
            .types_matching_cache
            .lock()
            .expect("types_matching_cache poisoned")
            .get(&cache_key)
            .cloned()
        {
            return cached;
        }
        let started = std::time::Instant::now();
        let computed = self.types_matching_uncached(owner, context_declaring_type);
        if crate::cached_env!("IL2CPP_TRACE_PERF") == Some("1") {
            eprintln!(
                "[types-matching] {}{} ctx={} -> {} ({}ms)",
                owner.namespace,
                owner.name,
                context_declaring_type.map(|c| format!("{}.{}", c.namespace, c.name)).unwrap_or_default(),
                computed.len(),
                started.elapsed().as_millis()
            );
        }
        let shared: Arc<[ProvenFact<TypeDefinition>]> = Arc::from(computed);
        self.types_matching_cache
            .lock()
            .expect("types_matching_cache poisoned")
            .insert(cache_key, shared.clone());
        shared
    }

    /// 缓存版本对齐（C# `_typesMatchingVersion`）：类型表条数变了就清两张缓存。
    fn refresh_types_matching_caches(&self) {
        let count = self.facts.types().len() as i32;
        let mut version = self
            .types_matching_version
            .lock()
            .expect("types_matching_version poisoned");
        if *version != count {
            *version = count;
            self.types_matching_cache
                .lock()
                .expect("types_matching_cache poisoned")
                .clear();
            self.types_named_like_cache
                .lock()
                .expect("types_named_like_cache poisoned")
                .clear();
            self.match_unique_type_cache
                .lock()
                .expect("match_unique_type_cache poisoned")
                .clear();
            self.unboxed_size_cache
                .lock()
                .expect("unboxed_size_cache poisoned")
                .clear();
            self.value_type_cache
                .lock()
                .expect("value_type_cache poisoned")
                .clear();
        }
    }

    /// C# `TypesMatchingUncached`（7267–7392 行）：打印形构造键先补元数名，只取可重写
    /// 事实；多候选时依次按写出元数（`OfWrittenArity`）、外层全名一字不差（`enclosed`）、
    /// 完整嵌套名（`exact`）、空命名空间收敛（顶层优先）、上下文钉定（嵌套于宿主 / 宿主自身 /
    /// 同程序集）消歧；仍不唯一返回空（调用方以「恰好一个」为准）。
    fn types_matching_uncached(
        &self,
        owner: &TypeKey,
        context_declaring_type: Option<&TypeKey>,
    ) -> Vec<ProvenFact<TypeDefinition>> {
        use super::compiler_generated_names::CompilerGeneratedNames;
        // 打印形的构造键说的是那个元数的泛型定义，不是同名的非泛型类型；
        // 有带这个元数的定义时只认它们（嵌套在泛型外层里的类型照旧）。
        let mut effective = owner.clone();
        if owner.is_constructed() && !owner.name.is_empty() && !owner.name.contains('`') {
            let definition = TypeKey::new(
                owner.assembly.clone(),
                owner.namespace.clone(),
                format!("{}`{}", owner.name, owner.arguments().len()),
            );
            let definition_full_name = definition.full_name();
            if self
                .type_matching_candidates(&definition, &definition_full_name)
                .iter()
                .any(|fact| {
                    fact.can_rewrite()
                        && self.matches_owner_with_full_name(
                            &fact.value,
                            &definition,
                            &definition_full_name,
                        )
                })
            {
                effective = definition;
            }
        }

        let effective_full_name = effective.full_name();
        let mut types: Vec<ProvenFact<TypeDefinition>> = self
            .type_matching_candidates(&effective, &effective_full_name)
            .into_iter()
            .filter(|fact| {
                fact.can_rewrite()
                    && self.matches_owner_with_full_name(
                        &fact.value,
                        &effective,
                        &effective_full_name,
                    )
            })
            .collect();
        if types.len() <= 1 {
            return types;
        }

        // 键带着 N 个实参：定义连同外层一共 N 个类型形参的才是它。
        types = self.of_written_arity(types, &effective);
        if types.len() == 1 {
            return types;
        }

        // 命名空间位写着外层全名（连元数都带着）：外层全名一字不差的那个就是它。
        let enclosed: Vec<ProvenFact<TypeDefinition>> = types
            .iter()
            .filter(|fact| {
                fact.value.declaring_type_index.is_some_and(|outer| {
                    self.type_key_for(outer)
                        .is_some_and(|parent| parent.full_name() == effective.namespace.as_ref())
                })
            })
            .cloned()
            .collect();
        if enclosed.len() == 1 {
            return enclosed;
        }

        // 按完整嵌套名钉住（`NestedSimpleName` 把所有 `Outer+<>c` 收成同一个 `<>c`）。
        let full_name = effective.full_name();
        let exact: Vec<ProvenFact<TypeDefinition>> = types
            .iter()
            .filter(|fact| {
                CompilerGeneratedNames::same(&fact.value.name, &effective.name)
                    || CompilerGeneratedNames::same(&fact.value.name, &full_name)
            })
            .cloned()
            .collect();
        if exact.len() == 1 {
            return exact;
        }
        if exact.len() > 1 {
            types = exact;
        }

        // 无命名空间的根类型：先收全局那份；嵌套同名时顶层优先（除非宿主里嵌着同名在作用域内）。
        if effective.namespace.is_empty() {
            let global: Vec<ProvenFact<TypeDefinition>> = types
                .iter()
                .filter(|fact| fact.value.namespace.is_empty())
                .cloned()
                .collect();
            if global.len() == 1 {
                return global;
            }
            if global.len() > 1 {
                let top_level: Vec<ProvenFact<TypeDefinition>> = global
                    .iter()
                    .filter(|fact| fact.value.declaring_type_index.is_none())
                    .cloned()
                    .collect();
                if top_level.len() == 1
                    && !self.nested_name_in_scope(&global, &effective, context_declaring_type)
                {
                    return top_level;
                }
                types = global;
            }
        }

        if let Some(context) = context_declaring_type {
            let nested: Vec<ProvenFact<TypeDefinition>> = types
                .iter()
                .filter(|fact| {
                    fact.value.declaring_type_index.is_some_and(|outer| {
                        Self::same_declaring_type(self.type_key_for(outer).as_ref(), context)
                    })
                })
                .cloned()
                .collect();
            if nested.len() == 1 {
                return nested;
            }
            let itself: Vec<ProvenFact<TypeDefinition>> = types
                .iter()
                .filter(|fact| self.matches_owner(&fact.value, context))
                .cloned()
                .collect();
            if itself.len() == 1 {
                return itself;
            }
            // 同名撞名时先认宿主方法所在程序集的那一个（空程序集的事实侧不算冲突）。
            if !context.assembly.is_empty() {
                let same_assembly: Vec<ProvenFact<TypeDefinition>> = types
                    .iter()
                    .filter(|fact| {
                        Self::assembly_compatible(&fact.value.assembly_name, &context.assembly)
                    })
                    .cloned()
                    .collect();
                if !same_assembly.is_empty() {
                    return same_assembly;
                }
            }
        }

        Vec::new()
    }

    /// C# `TypesNamedLike`（7200–7221 行）：忽略程序集、只取可重写且 `MatchesOwner` 的全部定义（memo 化）。
    pub(crate) fn types_named_like(&self, owner: &TypeKey) -> Vec<ProvenFact<TypeDefinition>> {
        self.refresh_types_matching_caches();
        let mut key = owner.clone();
        key.assembly = Arc::from("");
        if let Some(cached) = self
            .types_named_like_cache
            .lock()
            .expect("types_named_like_cache poisoned")
            .get(&key)
            .cloned()
        {
            return cached.to_vec();
        }
        let started = std::time::Instant::now();
        let key_full_name = key.full_name();
        let computed: Vec<ProvenFact<TypeDefinition>> = self
            .type_matching_candidates(&key, &key_full_name)
            .into_iter()
            .filter(|fact| {
                fact.can_rewrite()
                    && self.matches_owner_with_full_name(&fact.value, &key, &key_full_name)
            })
            .collect();
        if crate::cached_env!("IL2CPP_TRACE_PERF") == Some("1") {
            eprintln!(
                "[types-named-like] {}.{} -> {} ({}ms)",
                key.namespace,
                key.name,
                computed.len(),
                started.elapsed().as_millis()
            );
        }
        self.types_named_like_cache
            .lock()
            .expect("types_named_like_cache poisoned")
            .insert(key, Arc::from(computed.clone()));
        computed
    }

    /// C# `OfWrittenArity`（7181–7193 行）：键上写着 N 个实参时只留「定义连同外层一共
    /// N 个类型形参」的候选；一个都没有就原样；候选不唯一或键没写实参时原样。
    fn of_written_arity(
        &self,
        candidates: Vec<ProvenFact<TypeDefinition>>,
        owner: &TypeKey,
    ) -> Vec<ProvenFact<TypeDefinition>> {
        let written = if owner.is_constructed() {
            owner.arguments().len()
        } else {
            super::printed_generic_type_keys::PrintedGenericTypeKeys::try_parse(owner)
                .map_or(0, |printed| printed.arguments().len())
        };
        if written == 0 || candidates.len() <= 1 {
            return candidates;
        }
        let sized: Vec<ProvenFact<TypeDefinition>> = candidates
            .iter()
            .filter(|fact| self.generic_parameter_count(fact.value.index) == written as i32)
            .cloned()
            .collect();
        if sized.is_empty() { candidates } else { sized }
    }

    /// C# `NestedNameInScope`（7397–7401 行）：宿主里嵌着同名类型，或宿主自己就是同名嵌套类型。
    fn nested_name_in_scope(
        &self,
        candidates: &[ProvenFact<TypeDefinition>],
        owner: &TypeKey,
        context: Option<&TypeKey>,
    ) -> bool {
        use super::compiler_generated_names::CompilerGeneratedNames;
        let Some(host) = context else {
            return false;
        };
        candidates.iter().any(|fact| {
            fact.value.declaring_type_index.is_some_and(|outer| {
                Self::same_declaring_type(self.type_key_for(outer).as_ref(), host)
                    || (!host.namespace.is_empty()
                        && CompilerGeneratedNames::same_type_name(&host.name, &owner.name))
            })
        })
    }

    /// C# `MatchesNestedPath`（7471–7516 行）：嵌套泛型构造键把外层与内层点拼在名字里，
    /// 按 ECMA-335 嵌套链自内向外逐段对齐；构造键（或编译器生成名）在末步允许剥元数，
    /// 第 0 段还要对上命名空间位（或外层全名）。
    fn matches_nested_path(&self, fact: &TypeDefinition, owner: &TypeKey) -> bool {
        use super::compiler_generated_names::CompilerGeneratedNames;
        let segments: Vec<&str> = owner
            .name
            .split('.')
            .filter(|segment| !segment.is_empty())
            .collect();
        if segments.len() < 2 {
            return false;
        }
        let allow_stripped_arity = owner.is_constructed()
            || CompilerGeneratedNames::looks_like_compiler_generated_type(&owner.name);
        let mut current = fact.clone();
        for index in (0..segments.len()).rev() {
            let expected = segments[index];
            let matched = CompilerGeneratedNames::same_type_name(&current.name, expected)
                || (allow_stripped_arity
                    && CompilerGeneratedNames::same_type_name_allowing_stripped_arity(
                        &current.name,
                        expected,
                    ));
            if !matched {
                return false;
            }
            if index == 0 {
                if owner.namespace.is_empty() || current.namespace.as_str() == &*owner.namespace {
                    return true;
                }
                return current.declaring_type_index.is_some_and(|outer| {
                    self.type_key_for(outer).is_some_and(|outer_key| {
                        outer_key.full_name() == owner.namespace.as_ref()
                            || CompilerGeneratedNames::same_type_name_allowing_stripped_arity(
                                &outer_key.full_name(),
                                &owner.namespace,
                            )
                    })
                });
            }
            let Some(parent_index) = current.declaring_type_index else {
                return false;
            };
            let Some(parent_fact) = self.type_definition(parent_index) else {
                return false;
            };
            if !parent_fact.can_rewrite() {
                return false;
            }
            current = parent_fact.value.clone();
        }
        false
    }

    /// C# `SameDeclaringType`（7518–7531 行）。
    fn same_declaring_type(candidate: Option<&TypeKey>, expected: &TypeKey) -> bool {
        use super::compiler_generated_names::CompilerGeneratedNames;
        let Some(key) = candidate else {
            return false;
        };
        (key.namespace.is_empty()
            || expected.namespace.is_empty()
            || key.namespace == expected.namespace
            || CompilerGeneratedNames::same_type_name(&key.name, &expected.namespace)
            || CompilerGeneratedNames::same_type_name_allowing_stripped_arity(
                &key.name,
                &expected.namespace,
            ))
            && (CompilerGeneratedNames::same_type_name(&key.name, &expected.name)
                || CompilerGeneratedNames::same_type_name_allowing_stripped_arity(
                    &key.name,
                    &expected.name,
                ))
            && (key.assembly.is_empty()
                || expected.assembly.is_empty()
                || key.assembly == expected.assembly)
    }

    /// C# `AssemblyCompatible`（7417–7419 行）：事实侧程序集尚未绑定时不算冲突。
    fn assembly_compatible(fact_assembly: &str, expected: &str) -> bool {
        fact_assembly.is_empty() || fact_assembly == expected
    }

    /// C# `TryParsePrintedGenericDefinition`（GenericLayout.cs 982–1045 行）：
    /// 打印形拆实参后按 `TypesMatching` + 元数钉定唯一定义；嵌套写法
    /// （`List.Enumerator<object>`）取内层那个嵌套定义（1005–1033 行）。
    pub(crate) fn try_parse_printed_generic_definition(
        &self,
        key: &TypeKey,
    ) -> Option<ProvenFact<TypeDefinition>> {
        let constructed = if key.is_constructed() {
            key.clone()
        } else {
            super::printed_generic_type_keys::PrintedGenericTypeKeys::try_parse(key)?
        };
        let sized = self.types_matching(&constructed, None);
        if sized.len() == 1
            && self.generic_parameter_count(sized[0].value.index)
                == constructed.arguments().len() as i32
        {
            return Some(sized[0].clone());
        }
        let definition_key = constructed.definition();
        let mut types = self.types_matching(&definition_key, None);
        if types.is_empty() && !definition_key.assembly.is_empty() {
            let mut bare = definition_key.clone();
            bare.assembly = Arc::from("");
            types = self.types_matching(&bare, None);
        }
        // 嵌套写法 `List.Enumerator<object>`：要的是外层里那个叫 Enumerator 的嵌套类型，
        // 不是外层本身（按 arity 过滤会把外层挑出来）。
        let nested: Vec<&str> = definition_key
            .name
            .split('.')
            .filter(|segment| !segment.is_empty())
            .collect();
        if nested.len() >= 2 {
            use super::printed_generic_type_keys::PrintedGenericTypeKeys;
            let inner = PrintedGenericTypeKeys::strip_arity(nested[nested.len() - 1]);
            let outer = PrintedGenericTypeKeys::strip_arity(nested[nested.len() - 2]);
            let inner_matches: Vec<&ProvenFact<TypeDefinition>> = types
                .iter()
                .filter(|fact| {
                    PrintedGenericTypeKeys::strip_arity(&fact.value.name) == inner
                        && fact
                            .value
                            .declaring_type_index
                            .is_some_and(|declaring_index| {
                                self.type_key_for(declaring_index).is_some_and(|declaring| {
                                    PrintedGenericTypeKeys::strip_arity(&declaring.name) == outer
                                })
                            })
                })
                .collect();
            if inner_matches.len() == 1 {
                return Some(inner_matches[0].clone());
            }
            let sized_inner: Vec<&&ProvenFact<TypeDefinition>> = inner_matches
                .iter()
                .filter(|fact| {
                    self.generic_parameter_count(fact.value.index)
                        == constructed.arguments().len() as i32
                })
                .collect();
            if sized_inner.len() == 1 {
                return Some((*sized_inner[0]).clone());
            }
        }
        let by_arity: Vec<_> = types
            .iter()
            .filter(|fact| {
                Self::generic_arity_of_name(&fact.value.name)
                    == constructed.arguments().len() as i32
                    || self.generic_parameter_count(fact.value.index)
                        == constructed.arguments().len() as i32
            })
            .collect();
        if by_arity.len() == 1 {
            return Some(by_arity[0].clone());
        }
        (types.len() == 1).then(|| types.into_iter().next().expect("len == 1"))
    }

    fn generic_arity_of_name(name: &str) -> i32 {
        match name.rfind('`') {
            Some(tick) => name[tick + 1..].parse::<i32>().unwrap_or(0),
            None => 0,
        }
    }

    /// 值类型？（`IsValueType(TypeDefinition)`：bitfield 位优先，退回基类链。）
    pub fn is_value_type_definition(&self, definition: &TypeDefinition) -> bool {
        if let Some(flag) = definition.is_value_type_flag {
            return flag;
        }
        // C# `IsValueType(TypeDefinition)` 的回退支：直接父类是 `System.ValueType`
        // 或 `System.Enum` 即值类型（只看一层父类，不走整条链）。
        definition
            .parent_type_index
            .and_then(|parent| self.type_definition(parent))
            .is_some_and(|parent| {
                parent.value.namespace == "System"
                    && (parent.value.name == "ValueType" || parent.value.name == "Enum")
            })
    }

    /// 这个值类型是不是枚举（C# `IsEnumValue`/`IsEnumTypedField`，
    /// FactDbSemanticAdapters.cs:575–592）。
    pub fn is_enum_value(&self, ty: &TypeConstraint) -> Option<bool> {
        Some(self.is_enum_typed_field(ty))
    }

    pub fn is_enum_type_definition(&self, definition: &TypeDefinition) -> bool {
        // C# `IsEnumType`：`EnumFlags?.Invoke(type.Index) ?? (父类是 System.Enum)`。
        if let Some(flag) = self
            .enum_flags_callback()
            .and_then(|callback| callback(definition.index))
        {
            return flag;
        }
        definition
            .parent_type_index
            .and_then(|parent| self.type_definition(parent))
            .is_some_and(|parent| parent.value.namespace == "System" && parent.value.name == "Enum")
    }

    /// 在宿主定义上按存储偏移找唯一实例字段（`InstanceFieldsAtOffset` 单元素支）。
    pub fn find_instance_field_in_definition(
        &self,
        definition: &TypeDefinition,
        offset: i64,
    ) -> Option<InstanceFieldBinding> {
        self.bind_instance_field(definition, offset)
    }

    /// C# `LayoutOwner`（FactDbSemanticAdapters.cs 444–445）：带类约束的类型形参 T
    /// 按约束类的布局查（共享实现里对 T 的字段访问按约束类的布局编）。
    fn layout_owner(&self, owner: &TypeKey) -> TypeKey {
        if Self::is_bare_type_parameter(owner)
            && let Some(constraint) = self.constraint_class_of(owner)
        {
            return constraint;
        }
        owner.clone()
    }

    /// C# `FindInstanceFieldCore`（FactDbSemanticAdapters.cs 374–417）。
    pub fn find_instance_field_core(
        &self,
        owner: &TypeKey,
        offset: i64,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<InstanceFieldBinding> {
        // 基元类型的「字段」是运行时内部实现（Int32.m_value），源码写不出，按偏移查回来
        // 只会造出编译不过的成员访问。
        if Self::is_primitive_value_type_key(owner) {
            return None;
        }

        // 类型形参 T 上的字段：共享实现按 T 的类约束布局编出来，先按约束解析。
        let constraint = self.layout_owner(owner);
        if constraint != *owner {
            return self.find_instance_field_core(&constraint, offset, context_declaring_type);
        }

        // 泛型值类型 / 闭泛型类实例：定义表偏移按 T = 指针宽度排，按实参重新布局。
        if super::printed_generic_type_keys::PrintedGenericTypeKeys::looks_generic(owner) {
            let value_layout = self.generic_value_layout(owner, 0, true).is_some();
            let class_layout = !value_layout && self.generic_class_layout(owner, 0, true).is_some();
            if value_layout || class_layout {
                let bound = self.bind_generic_instance_field(owner, offset);
                return bound;
            }
        }

        let mut types = self.types_matching_shared(owner, context_declaring_type);
        if types.is_empty() && !owner.assembly.is_empty() {
            let mut bare = owner.clone();
            bare.assembly = Arc::from("");
            types = self.types_matching_shared(&bare, context_declaring_type);
        }

        if types.len() == 1 {
            return self.close_own_or_inherited(&types[0].value, offset, owner);
        }

        if types.is_empty() {
            let mut named = self.types_named_like(owner);
            if let Some(context) = context_declaring_type
                && !context.assembly.is_empty()
            {
                let same_assembly: Vec<ProvenFact<TypeDefinition>> = named
                    .iter()
                    .filter(|fact| {
                        Self::assembly_compatible(&fact.value.assembly_name, &context.assembly)
                    })
                    .cloned()
                    .collect();
                if same_assembly.len() == 1 {
                    return self.close_own_or_inherited(&same_assembly[0].value, offset, owner);
                }
                if same_assembly.len() > 1 {
                    named = same_assembly;
                }
            }
            let definitions: Vec<TypeDefinition> =
                named.into_iter().map(|fact| fact.value).collect();
            return self.unique_instance_field_at_offset(&definitions, offset, owner);
        }

        let definitions: Vec<TypeDefinition> =
            types.iter().map(|fact| fact.value.clone()).collect();
        self.unique_instance_field_at_offset(&definitions, offset, owner)
    }

    /// C# `BindInstanceFieldWithHeader`（472–495）：值类型字段表若按装箱布局记，
    /// 先加上对象头再查；表里出现小于头的偏移才按未装箱表查。
    fn bind_instance_field_with_header(
        &self,
        declaring: &TypeDefinition,
        offset: i64,
    ) -> Option<InstanceFieldBinding> {
        if !self.is_value_type_definition(declaring) {
            return self.bind_instance_field(declaring, offset);
        }
        let Some(header) = self.object_header_size_value() else {
            return self.bind_instance_field(declaring, offset);
        };
        let header = header as i64;
        if self.type_offsets_are_boxed(declaring.index, header) {
            self.bind_instance_field(declaring, offset + header)
        } else {
            self.bind_instance_field(declaring, offset)
        }
    }

    /// C# `BindInheritedInstanceField`（497–531）：派生类对象里基类字段仍在原偏移，
    /// 沿父类链往上找；泛型基类走 `NextParentTypeIndex`（`type_chain_indices_layout`）。
    fn bind_inherited_instance_field(
        &self,
        declaring: &TypeDefinition,
        offset: i64,
        owner: &TypeKey,
    ) -> Option<InstanceFieldBinding> {
        if self.is_value_type_definition(declaring) {
            return None;
        }

        // 祖先是布局随实参变的泛型实例时，那一层的字段按它的实例布局认。
        let (placed, ancestor) = self.argument_dependent_ancestor_field(declaring, owner, offset);
        if let Some(ancestor) = ancestor {
            let field = placed?;
            let mut key = FieldKey::new(
                self.layout_declaring_type_key(&ancestor.definition),
                field.field.name.clone(),
            );
            if let Some(token) = field.field.token {
                key = key.with_token(token);
            }
            return Some(InstanceFieldBinding { key, ty: field.ty });
        }

        for link in self.type_chain_indices_layout(declaring.index).into_iter().skip(1) {
            if let Some(parent) = self.type_definition(link)
                && let Some(inherited) = self.bind_instance_field(&parent.value, offset)
            {
                return Some(self.close_generic_field(
                    inherited,
                    declaring,
                    &parent.value,
                    owner,
                ));
            }
        }

        None
    }

    /// C# `CloseOwnOrInherited`（534–541）：先查本类再沿父类。
    fn close_own_or_inherited(
        &self,
        declaring: &TypeDefinition,
        offset: i64,
        owner: &TypeKey,
    ) -> Option<InstanceFieldBinding> {
        if let Some(own) = self.bind_instance_field_with_header(declaring, offset) {
            return Some(self.close_generic_field(own, declaring, declaring, owner));
        }
        self.bind_inherited_instance_field(declaring, offset, owner)
    }

    /// C# `UniqueInstanceFieldAtOffset`（822–853）：多个候选定义各自按偏移查；
    /// 命中同名字段才认，撞出不同字段名就是不唯一（返回 None）。
    fn unique_instance_field_at_offset(
        &self,
        types: &[TypeDefinition],
        offset: i64,
        owner: &TypeKey,
    ) -> Option<InstanceFieldBinding> {
        let mut found: Option<InstanceFieldBinding> = None;
        for ty in types {
            let Some(mut binding) = self.bind_instance_field_with_header(ty, offset) else {
                continue;
            };
            binding = self.close_generic_field(binding, ty, ty, owner);
            if let Some(existing) = &found {
                if existing.key.name != binding.key.name {
                    return None;
                }
                continue;
            }
            found = Some(binding);
        }
        found
    }

    /// C# `BindInstanceField`（855–856）：偏移上恰好一个字段才算绑定。
    fn bind_instance_field(
        &self,
        declaring: &TypeDefinition,
        offset: i64,
    ) -> Option<InstanceFieldBinding> {
        let found = self.instance_fields_at_offset(declaring, offset);
        if found.len() == 1 {
            found.into_iter().next()
        } else {
            None
        }
    }

    /// C# `InstanceFieldsAtOffset`（858–882）。
    fn instance_fields_at_offset(
        &self,
        declaring: &TypeDefinition,
        offset: i64,
    ) -> Vec<InstanceFieldBinding> {
        let mut found: Vec<InstanceFieldBinding> = Vec::new();
        let mut index = declaring.fields.start;
        let end = declaring.fields.start + declaring.fields.count;
        while index < end {
            if let Some(field_fact) = self.field_definition(index) {
                let field = &field_fact.value;
                if field.offset.is_none()
                    || self.effective_instance_offset(declaring, field) != offset
                    || self.is_static_field(field)
                {
                    index += 1;
                    continue;
                }
                let mut key = FieldKey::new(
                    self.layout_declaring_type_key(declaring),
                    field.name.clone(),
                );
                if let Some(token) = field.token {
                    key = key.with_token(token);
                }
                let ty = field
                    .type_index
                    .map(|type_index| self.type_from_index(type_index, EvidenceSet::empty()))
                    .unwrap_or_else(|| TypeConstraint::unknown(EvidenceSet::empty()));
                found.push(InstanceFieldBinding { key, ty });
            }
            index += 1;
        }
        found
    }

    /// C# `CloseGenericField`（922–937）：命中泛型定义上的 `T` 字段时，用查询类型
    /// 的实参（或父类 spec 上的 GENERICINST 实参）收成闭类型。
    fn close_generic_field(
        &self,
        binding: InstanceFieldBinding,
        queried: &TypeDefinition,
        field_owner: &TypeDefinition,
        owner: &TypeKey,
    ) -> InstanceFieldBinding {
        let Some(arguments) = self.closed_generic_arguments_layout(queried, field_owner, owner)
        else {
            return binding;
        };
        if arguments.is_empty() {
            return binding;
        }
        let closed = substitute_type_parameters(&binding.ty, &arguments);
        InstanceFieldBinding {
            key: binding.key,
            ty: closed,
        }
    }

    /// C# `DeclaringTypeKey`（518–519）：嵌套类型带外层全名作命名空间。
    pub(crate) fn declaring_type_key_of(&self, declaring: &TypeDefinition) -> TypeKey {
        self.type_key_for(declaring.index).unwrap_or_else(|| {
            TypeKey::new(
                declaring.assembly_name.clone(),
                declaring.namespace.clone(),
                declaring.name.clone(),
            )
        })
    }

    /// C# `BindClassInstanceField`（1344–1360）：按字段表声明序号绑定（`wantStatic` 选静态/实例）。
    fn bind_class_instance_field(
        &self,
        declaring: &TypeDefinition,
        index: i32,
        want_static: bool,
    ) -> Option<InstanceFieldBinding> {
        if index < 0 {
            return None;
        }
        let start = declaring.fields.start;
        let end = start + declaring.fields.count;
        let slot = start.checked_add(index)?;
        if slot < start || slot >= end {
            return None;
        }
        let fact = self.field_definition(slot)?;
        let field = &fact.value;
        if self.is_static_field(field) != want_static || self.is_literal_field(field) {
            return None;
        }
        let mut key = FieldKey::new(self.declaring_type_key_of(declaring), field.name.clone());
        if let Some(token) = field.token {
            key = key.with_token(token);
        }
        let ty = field
            .type_index
            .map(|type_index| self.resolve_type(type_index, &fact.evidence, 0))
            .unwrap_or_else(|| TypeConstraint::unknown(EvidenceSet::empty()));
        Some(InstanceFieldBinding { key, ty })
    }

    /// C# `BindInstanceFieldByName`（1789–1817）：本类字段表里按名字（编译器生成名归一）唯一命中。
    fn bind_instance_field_by_name(
        &self,
        declaring: &TypeDefinition,
        field_name: &str,
    ) -> Option<InstanceFieldBinding> {
        use super::compiler_generated_names::CompilerGeneratedNames;
        let mut found: Option<InstanceFieldBinding> = None;
        let start = declaring.fields.start;
        let end = start + declaring.fields.count;
        for index in start..end {
            let Some(fact) = self.field_definition(index) else {
                continue;
            };
            let field = &fact.value;
            if self.is_static_field(field)
                || !CompilerGeneratedNames::same_field(&field.name, field_name)
            {
                continue;
            }
            if found.is_some() {
                return None;
            }
            let mut key =
                FieldKey::new(self.declaring_type_key_of(declaring), field.name.clone());
            if let Some(token) = field.token {
                key = key.with_token(token);
            }
            let ty = field
                .type_index
                .map(|type_index| self.resolve_type(type_index, &fact.evidence, 0))
                .unwrap_or_else(|| TypeConstraint::unknown(EvidenceSet::empty()));
            found = Some(InstanceFieldBinding { key, ty });
        }
        found
    }

    /// C# `BindInheritedInstanceFieldByName`（1824–1841）：沿父类链按名字找。
    fn bind_inherited_instance_field_by_name(
        &self,
        declaring: &TypeDefinition,
        field_name: &str,
        owner: &TypeKey,
    ) -> Option<InstanceFieldBinding> {
        if self.is_value_type_definition(declaring) {
            return None;
        }
        for link in self.type_chain_indices_layout(declaring.index).into_iter().skip(1) {
            if let Some(parent) = self.type_definition(link)
                && let Some(inherited) = self.bind_instance_field_by_name(&parent.value, field_name)
            {
                return Some(self.close_generic_field(
                    inherited,
                    declaring,
                    &parent.value,
                    owner,
                ));
            }
        }
        None
    }

    /// C# `OwnerTypes`（1878–1913）：按宿主类型找出全部候选定义。
    fn owner_types(
        &self,
        owner: &TypeKey,
        context_declaring_type: Option<&TypeKey>,
    ) -> Vec<TypeDefinition> {
        let mut types: Vec<TypeDefinition> = self
            .types_matching(owner, context_declaring_type)
            .into_iter()
            .map(|fact| fact.value)
            .collect();
        if types.is_empty() && !owner.assembly.is_empty() {
            let mut bare = owner.clone();
            bare.assembly = Arc::from("");
            types = self
                .types_matching(&bare, context_declaring_type)
                .into_iter()
                .map(|fact| fact.value)
                .collect();
        }
        if !types.is_empty() {
            return types;
        }
        let mut bare = owner.clone();
        bare.assembly = Arc::from("");
        let named: Vec<ProvenFact<TypeDefinition>> = self.types_named_like(&bare);
        if let Some(context) = context_declaring_type
            && !context.assembly.is_empty()
        {
            let same: Vec<ProvenFact<TypeDefinition>> = named
                .iter()
                .filter(|fact| {
                    Self::assembly_compatible(&fact.value.assembly_name, &context.assembly)
                })
                .cloned()
                .collect();
            if !same.is_empty() {
                return same.into_iter().map(|fact| fact.value).collect();
            }
        }
        named.into_iter().map(|fact| fact.value).collect()
    }

    /// C# `BindProtocolField`（1915–1946）：状态机 / 显示类上的协议字段（名字归一后含 marker）。
    fn bind_protocol_field(
        &self,
        declaring: &TypeDefinition,
        marker: &str,
    ) -> Option<InstanceFieldBinding> {
        use super::compiler_generated_names::CompilerGeneratedNames;
        let mut found: Option<InstanceFieldBinding> = None;
        let start = declaring.fields.start;
        let end = start + declaring.fields.count;
        for index in start..end {
            let Some(fact) = self.field_definition(index) else {
                continue;
            };
            let field = &fact.value;
            if self.is_static_field(field)
                || !CompilerGeneratedNames::contains_normalized(&field.name, marker)
            {
                continue;
            }
            if found.is_some() {
                return None;
            }
            let mut key =
                FieldKey::new(self.declaring_type_key_of(declaring), field.name.clone());
            if let Some(token) = field.token {
                key = key.with_token(token);
            }
            let ty = field
                .type_index
                .map(|type_index| self.resolve_type(type_index, &fact.evidence, 0))
                .unwrap_or_else(|| TypeConstraint::unknown(EvidenceSet::empty()));
            found = Some(InstanceFieldBinding { key, ty });
        }
        found
    }

    /// C# `BindThisCaptureField`（1948–1985）：显示类 / 状态机上的 `<>4__this`，可按捕获类型过滤。
    fn bind_this_capture_field(
        &self,
        declaring: &TypeDefinition,
        captured_type: Option<&TypeKey>,
    ) -> Option<InstanceFieldBinding> {
        use super::compiler_generated_names::CompilerGeneratedNames;
        let mut found: Option<InstanceFieldBinding> = None;
        let start = declaring.fields.start;
        let end = start + declaring.fields.count;
        for index in start..end {
            let Some(fact) = self.field_definition(index) else {
                continue;
            };
            let field = &fact.value;
            if self.is_static_field(field)
                || !CompilerGeneratedNames::contains_normalized(&field.name, "4__this")
            {
                continue;
            }
            let mut key =
                FieldKey::new(self.declaring_type_key_of(declaring), field.name.clone());
            if let Some(token) = field.token {
                key = key.with_token(token);
            }
            let ty = field
                .type_index
                .map(|type_index| self.resolve_type(type_index, &fact.evidence, 0))
                .unwrap_or_else(|| TypeConstraint::unknown(EvidenceSet::empty()));
            if let Some(expected) = captured_type
                && let Some(field_type) = managed_type_of(&ty)
                && !TypeKey::same_definition(&field_type, expected)
                && !CompilerGeneratedNames::same_type_name(&field_type.name, &expected.name)
                && !CompilerGeneratedNames::same_type_name(
                    &field_type.full_name(),
                    &expected.full_name(),
                )
            {
                continue;
            }
            if found.is_some() {
                return None;
            }
            found = Some(InstanceFieldBinding { key, ty });
        }
        found
    }

    /// C# `FindClassFieldByIndex`（1275–1318）。
    fn find_class_field_by_index_impl(
        &self,
        owner: &TypeKey,
        index: i32,
        context_declaring_type: Option<&TypeKey>,
        want_static: bool,
    ) -> Option<InstanceFieldBinding> {
        use super::printed_generic_type_keys::PrintedGenericTypeKeys;
        if index < 0 {
            return None;
        }
        let mut types: Vec<TypeDefinition> = self
            .types_matching(owner, context_declaring_type)
            .into_iter()
            .map(|fact| fact.value)
            .collect();
        if types.is_empty() && !owner.assembly.is_empty() {
            let mut bare = owner.clone();
            bare.assembly = Arc::from("");
            types = self
                .types_matching(&bare, context_declaring_type)
                .into_iter()
                .map(|fact| fact.value)
                .collect();
        }
        if types.len() != 1
            && PrintedGenericTypeKeys::looks_generic(owner)
            && let Some(definition) = self.try_parse_printed_generic_definition(owner)
        {
            types = vec![definition.value];
        }
        if want_static {
            let declaring = types.into_iter().next()?;
            let binding = self.bind_class_instance_field(&declaring, index, true)?;
            return Some(self.close_generic_field(binding, &declaring, &declaring, owner));
        }
        let mut found: Option<InstanceFieldBinding> = None;
        for declaring in types {
            let Some(binding) = self.bind_class_instance_field(&declaring, index, false) else {
                continue;
            };
            let binding = self.close_generic_field(binding, &declaring, &declaring, owner);
            if found.is_some() {
                return None;
            }
            found = Some(binding);
        }
        found
    }

    /// C# `FindInstanceFieldByName`（1363–1412）。
    fn find_instance_field_by_name_impl(
        &self,
        owner: &TypeKey,
        field_name: &str,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<InstanceFieldBinding> {
        use super::compiler_generated_names::CompilerGeneratedNames;
        use super::printed_generic_type_keys::PrintedGenericTypeKeys;
        if field_name.is_empty() {
            return None;
        }
        let owner = self.layout_owner(owner);
        let mut types: Vec<TypeDefinition> = self
            .types_matching(&owner, context_declaring_type)
            .into_iter()
            .map(|fact| fact.value)
            .collect();
        if types.is_empty() && !owner.assembly.is_empty() {
            let mut bare = owner.clone();
            bare.assembly = Arc::from("");
            types = self
                .types_matching(&bare, context_declaring_type)
                .into_iter()
                .map(|fact| fact.value)
                .collect();
        }
        if types.len() != 1
            && (PrintedGenericTypeKeys::looks_generic(&owner)
                || CompilerGeneratedNames::looks_like_compiler_generated_type(&owner.name))
            && let Some(definition) = self.try_parse_printed_generic_definition(&owner)
        {
            types = vec![definition.value];
        }
        if types.len() == 1 {
            let declaring = &types[0];
            return match self.bind_instance_field_by_name(declaring, field_name) {
                Some(own) => Some(self.close_generic_field(own, declaring, declaring, &owner)),
                None => self.bind_inherited_instance_field_by_name(declaring, field_name, &owner),
            };
        }
        let mut found: Option<InstanceFieldBinding> = None;
        for declaring in &types {
            let Some(binding) = self.bind_instance_field_by_name(declaring, field_name) else {
                continue;
            };
            let binding = self.close_generic_field(binding, declaring, declaring, &owner);
            if found.is_some() {
                return None;
            }
            found = Some(binding);
        }
        found
    }

    /// C# `FindStateField`（1844–1865）。
    fn find_state_field_impl(
        &self,
        owner: &TypeKey,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<InstanceFieldBinding> {
        let mut found: Option<InstanceFieldBinding> = None;
        for declaring in self.owner_types(owner, context_declaring_type) {
            let Some(binding) = self.bind_protocol_field(&declaring, "1__state") else {
                continue;
            };
            if found.is_some() {
                return None;
            }
            found = Some(binding);
        }
        found
    }

    /// C# `FindThisCaptureField`（1867–1884）。
    fn find_this_capture_field_impl(
        &self,
        owner: &TypeKey,
        captured_type: Option<&TypeKey>,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<InstanceFieldBinding> {
        let mut found: Option<InstanceFieldBinding> = None;
        for declaring in self.owner_types(owner, context_declaring_type) {
            let Some(binding) = self.bind_this_capture_field(&declaring, captured_type) else {
                continue;
            };
            if found.is_some() {
                return None;
            }
            found = Some(binding);
        }
        found
    }

    /// C# `EffectiveInstanceOffset`（6538–6546）：实例布局算得出偏移时用布局放置，
    /// 否则用存储偏移经粗排修正。
    pub(crate) fn effective_instance_offset(
        &self,
        declaring: &TypeDefinition,
        field: &FieldDefinition,
    ) -> i64 {
        if let Some(placed) = self.reference_instance_offsets(declaring.index)
            && let Some(offset) = placed.get(&field.index)
        {
            return *offset;
        }
        self.coarse_definition_offset(declaring, field.offset.unwrap_or(0) as i64)
    }

    /// C# `CoarseDefinitionOffset`（6552–6574）：布局算不出来的泛型类定义，粗排位移
    /// 按「父类是 Object」排，父类体积比该位移大时补上差额。
    fn coarse_definition_offset(&self, declaring: &TypeDefinition, stored: i64) -> i64 {
        if stored < 0
            || self.is_value_type_definition(declaring)
            || !declaring.name.contains('`')
        {
            return stored;
        }
        let Some(parent_index) = self.next_parent_type_index_layout(declaring) else {
            return stored;
        };
        let Some(parent) = self.type_definition(parent_index) else {
            return stored;
        };
        let Some(parent_size) = self.instance_size_of(&parent.value) else {
            return stored;
        };
        if stored >= parent_size {
            return stored;
        }
        let header = self.object_header_bytes();
        if parent_size <= header {
            stored
        } else {
            stored + parent_size - header
        }
    }

    /// C# `InstanceSizeOf`（6576–6612）。
    fn instance_size_of(&self, ty: &TypeDefinition) -> Option<i64> {
        if let Some(sized) = ty.instance_size
            && sized > 0
        {
            return Some(sized as i64);
        }
        let header = self.object_header_bytes();
        let mut max = header;
        let mut index = ty.fields.start;
        let end = ty.fields.start + ty.fields.count;
        while index < end {
            if let Some(field_fact) = self.field_definition(index) {
                let field = &field_fact.value;
                if !self.is_static_field(field)
                    && let Some(stored) = field.offset
                    && stored >= 0
                {
                    let field_end = stored as i64 + 8;
                    if field_end > max {
                        max = field_end;
                    }
                }
            }
            index += 1;
        }
        if let Some(parent_index) = self.next_parent_type_index_layout(ty)
            && let Some(parent) = self.type_definition(parent_index)
            && let Some(parent_size) = self.instance_size_of(&parent.value)
            && parent_size > max
        {
            max = parent_size;
        }
        Some(max)
    }

    /// C# `BindGenericInstanceField`（GenericLayout.cs 1968–1990）：实例化布局里
    /// 落在该偏移起点的字段；不在任何字段起点上时，本类字段区间之前的是父类字段。
    fn bind_generic_instance_field(
        &self,
        constructed: &TypeKey,
        offset: i64,
    ) -> Option<InstanceFieldBinding> {
        let layout = self
            .generic_value_layout(constructed, 0, true)
            .or_else(|| self.generic_class_layout(constructed, 0, true))?;
        for field in layout.fields.iter() {
            if field.offset == offset {
                let normalized =
                    super::printed_generic_type_keys::PrintedGenericTypeKeys::normalize(
                        constructed.clone(),
                    );
                let declaring = if self.are_reference_arguments(normalized.arguments()) {
                    self.layout_declaring_type_key(&layout.definition)
                } else {
                    constructed.clone()
                };
                let mut key = FieldKey::new(declaring, field.field.name.clone());
                if let Some(token) = field.field.token {
                    key = key.with_token(token);
                }
                return Some(InstanceFieldBinding {
                    key,
                    ty: field.ty.clone(),
                });
            }
        }
        let first_offset = layout.fields.first().map(|field| field.offset);
        if !self.is_value_type_definition(&layout.definition)
            && first_offset.is_some_and(|first| offset < first)
        {
            let normalized =
                super::printed_generic_type_keys::PrintedGenericTypeKeys::normalize(
                    constructed.clone(),
                );
            return self.bind_inherited_instance_field(&layout.definition, offset, &normalized);
        }
        None
    }

    /// 值类型未装箱体积（已把对象头减掉；`UnboxedInstanceSize` 的非上下文入口）。
    pub fn unboxed_instance_size_of(&self, owner: &TypeKey) -> Option<i32> {
        self.unboxed_instance_size_in(owner, None)
    }

    /// C# `UnboxedInstanceSize(owner, contextDeclaringType)`（1427–1487）。
    pub fn unboxed_instance_size_in(
        &self,
        owner: &TypeKey,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<i32> {
        if owner.assembly.is_empty() && !owner.is_constructed() {
            return self.unboxed_instance_size_in_uncached(owner, context_declaring_type);
        }
        let key = (owner.clone(), context_declaring_type.cloned());
        if let Some(cached) = self
            .unboxed_size_cache
            .lock()
            .expect("unboxed_size_cache poisoned")
            .get(&key)
            .copied()
        {
            return cached;
        }
        let computed = self.unboxed_instance_size_in_uncached(owner, context_declaring_type);
        self.unboxed_size_cache
            .lock()
            .expect("unboxed_size_cache poisoned")
            .insert(key, computed);
        computed
    }

    fn unboxed_instance_size_in_uncached(
        &self,
        owner: &TypeKey,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<i32> {
        // 不带程序集的短名正是这份实例体的一个实参（打印形）：按那个类型量。
        let mut owner = owner.clone();
        if owner.assembly.is_empty()
            && !owner.is_constructed()
            && let Some(printed) = self.resolve_printed_argument(&owner, true)
        {
            owner = printed;
        }

        if PrintedGenericTypeKeys::looks_generic(&owner) {
            if let Some(layout) = self.generic_value_layout(&owner, 0, true) {
                return i32::try_from(layout.size).ok();
            }
            if self.should_reject_open_generic_value_fallback(&owner) {
                return None;
            }
        }

        let mut types = self.types_matching_shared(&owner, context_declaring_type);
        if types.is_empty() && !owner.assembly.is_empty() {
            let mut bare = owner.clone();
            bare.assembly = Arc::from("");
            types = self.types_matching_shared(&bare, context_declaring_type);
        }

        if types.len() != 1
            || types[0].value.instance_size.is_none()
            || types[0].value.instance_size.unwrap_or(0) <= 0
        {
            let index = self.type_definition_for(&owner)?;
            let found = self.type_definition(index)?;
            let fallback = found.value.instance_size?;
            if fallback <= 0 || !self.is_value_type_definition(&found.value) {
                return None;
            }
            let nested_header = self
                .runtime_layout
                .as_ref()
                .and_then(|layout| layout.object_header_size)
                .unwrap_or(0);
            return Some(if nested_header > 0 && fallback as i64 > nested_header {
                (fallback as i64 - nested_header) as i32
            } else {
                fallback
            });
        }

        let boxed = types[0].value.instance_size.unwrap();
        if !self.is_value_type_definition(&types[0].value) {
            return Some(boxed);
        }
        let header = self
            .runtime_layout
            .as_ref()
            .and_then(|layout| layout.object_header_size)
            .unwrap_or(0);
        Some(if header > 0 && boxed as i64 > header {
            (boxed as i64 - header) as i32
        } else {
            boxed
        })
    }

    /// C# `IsValueType(TypeKey, contextDeclaringType)`（1572–1615）。
    pub fn is_value_type_in(
        &self,
        owner: &TypeKey,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<bool> {
        if owner.assembly.is_empty() && !owner.is_constructed() {
            return self.is_value_type_in_uncached(owner, context_declaring_type);
        }
        let key = (owner.clone(), context_declaring_type.cloned());
        if let Some(cached) = self
            .value_type_cache
            .lock()
            .expect("value_type_cache poisoned")
            .get(&key)
            .copied()
        {
            return cached;
        }
        let computed = self.is_value_type_in_uncached(owner, context_declaring_type);
        self.value_type_cache
            .lock()
            .expect("value_type_cache poisoned")
            .insert(key, computed);
        computed
    }

    fn is_value_type_in_uncached(
        &self,
        owner: &TypeKey,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<bool> {
        if ManagedArrayType::is_array_key(owner) {
            return Some(false);
        }
        let mut owner = owner.clone();
        if owner.assembly.is_empty()
            && !owner.is_constructed()
            && let Some(printed) = self.resolve_printed_argument(&owner, true)
        {
            owner = printed;
        }
        if PrintedGenericTypeKeys::looks_generic(&owner)
            && self.generic_value_layout(&owner, 0, false).is_some()
        {
            return Some(true);
        }
        let mut types = self.types_matching_shared(&owner, context_declaring_type);
        if types.is_empty() && !owner.assembly.is_empty() {
            let mut bare = owner.clone();
            bare.assembly = Arc::from("");
            types = self.types_matching_shared(&bare, context_declaring_type);
        }
        if types.len() != 1
            && PrintedGenericTypeKeys::looks_generic(&owner)
            && let Some(definition) = self.try_parse_printed_generic_definition(&owner)
        {
            return Some(self.is_value_type_definition(&definition.value));
        }
        if types.len() == 1 {
            Some(self.is_value_type_definition(&types[0].value))
        } else {
            None
        }
    }

    /// C# `CompleteUnboxedInstanceFields`（1494–1556）。
    pub fn complete_unboxed_instance_fields_in(
        &self,
        owner: &TypeKey,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<Vec<(i64, InstanceFieldBinding)>> {
        let mut owner = owner.clone();
        if owner.assembly.is_empty()
            && !owner.is_constructed()
            && let Some(printed) = self.resolve_printed_argument(&owner, true)
        {
            owner = printed;
        }

        if PrintedGenericTypeKeys::looks_generic(&owner) {
            if let Some(layout) = self.generic_value_layout(&owner, 0, true) {
                let declaring = self.declaring_type_key_of(&layout.definition);
                return Some(
                    layout
                        .fields
                        .iter()
                        .map(|field| {
                            let mut key =
                                FieldKey::new(declaring.clone(), field.field.name.clone());
                            if let Some(token) = field.field.token {
                                key = key.with_token(token);
                            }
                            (
                                field.offset,
                                InstanceFieldBinding {
                                    key,
                                    ty: field.ty.clone(),
                                },
                            )
                        })
                        .collect(),
                );
            }
            if self.should_reject_open_generic_value_fallback(&owner) {
                return None;
            }
        }

        let types = self.types_matching_shared(&owner, context_declaring_type);
        let declaring = if types.len() == 1 {
            Some(types[0].value.clone())
        } else {
            self.type_definition_for(&owner)
                .and_then(|index| self.type_definition(index))
                .map(|fact| fact.value)
        };
        let declaring = declaring?;
        if !self.is_value_type_definition(&declaring) {
            return None;
        }
        let header = self
            .runtime_layout
            .as_ref()
            .and_then(|layout| layout.object_header_size)?;
        let boxed = self.type_offsets_are_boxed(declaring.index, header);
        let mut fields: Vec<(i64, InstanceFieldBinding)> = Vec::new();
        let end = declaring.fields.start + declaring.fields.count;
        for field_index in declaring.fields.start..end {
            let fact = self.field_definition(field_index)?;
            if !fact.can_rewrite() {
                return None;
            }
            if self.is_static_field(&fact.value) {
                continue;
            }
            let (Some(offset), Some(type_index)) = (fact.value.offset, fact.value.type_index)
            else {
                return None;
            };
            let mut key =
                FieldKey::new(self.declaring_type_key_of(&declaring), fact.value.name.clone());
            if let Some(token) = fact.value.token {
                key = key.with_token(token);
            }
            let ty = self.resolve_type(type_index, &fact.evidence, 0);
            fields.push((
                if boxed {
                    offset as i64 - header
                } else {
                    offset as i64
                },
                InstanceFieldBinding { key, ty },
            ));
        }
        Some(fields)
    }

    /// C# `IsEmptyValueType`（1558–1570）。
    pub fn is_empty_value_type_in(
        &self,
        owner: &TypeKey,
        context_declaring_type: Option<&TypeKey>,
    ) -> bool {
        let mut resolved = self.body_instance_of(owner).unwrap_or_else(|| owner.clone());
        if resolved.assembly.is_empty()
            && !resolved.is_constructed()
            && let Some(printed) = self.resolve_printed_argument(&resolved, true)
        {
            resolved = printed;
        }
        self.is_value_type_in(&resolved, context_declaring_type) == Some(true)
            && self
                .complete_unboxed_instance_fields_in(&resolved, context_declaring_type)
                .is_some_and(|fields| fields.is_empty())
    }

    /// C# `LayoutInstanceFields`（2157–2226）：按偏移排序的实例字段布局。
    pub fn layout_instance_fields(
        &self,
        owner: &TypeKey,
        context_declaring_type: Option<&TypeKey>,
    ) -> Vec<(i32, InstanceFieldBinding)> {
        if PrintedGenericTypeKeys::looks_generic(owner) {
            if let Some(layout) = self
                .generic_value_layout(owner, 0, true)
                .or_else(|| self.generic_class_layout(owner, 0, true))
            {
                let declaring = self.declaring_type_key_of(&layout.definition);
                return layout
                    .fields
                    .iter()
                    .map(|field| {
                        let mut key = FieldKey::new(declaring.clone(), field.field.name.clone());
                        if let Some(token) = field.field.token {
                            key = key.with_token(token);
                        }
                        (
                            field.offset as i32,
                            InstanceFieldBinding {
                                key,
                                ty: field.ty.clone(),
                            },
                        )
                    })
                    .collect();
            }
            if self.should_reject_open_generic_value_fallback(owner) {
                return Vec::new();
            }
        }

        let mut types = self.types_matching(owner, context_declaring_type);
        if types.is_empty() && !owner.assembly.is_empty() {
            let mut bare = owner.clone();
            bare.assembly = Arc::from("");
            types = self.types_matching(&bare, context_declaring_type);
        }
        if types.len() != 1
            && let Some(nested) = self.type_definition_for(owner)
            && let Some(nested_fact) = self.type_definition(nested)
            && self.is_value_type_definition(&nested_fact.value)
        {
            types = vec![nested_fact];
        }
        if types.len() != 1 {
            return Vec::new();
        }

        let declaring = types[0].value.clone();
        let mut fields: Vec<(i32, InstanceFieldBinding)> = Vec::new();
        let end = declaring.fields.start + declaring.fields.count;
        for slot in declaring.fields.start..end {
            let Some(fact) = self.field_definition(slot) else {
                continue;
            };
            if self.is_static_field(&fact.value) {
                continue;
            }
            let Some(offset) = fact.value.offset else {
                continue;
            };
            let mut key =
                FieldKey::new(self.declaring_type_key_of(&declaring), fact.value.name.clone());
            if let Some(token) = fact.value.token {
                key = key.with_token(token);
            }
            let ty = fact
                .value
                .type_index
                .map(|type_index| self.resolve_type(type_index, &fact.evidence, 0))
                .unwrap_or_else(|| TypeConstraint::unknown(fact.evidence.clone()));
            fields.push((offset, InstanceFieldBinding { key, ty }));
        }
        fields.sort_by_key(|(offset, _)| *offset);
        fields
    }

    /// C# `FindDeclaredInstanceFieldByIndex`（2020–2075）：开放泛型定义按声明顺序。
    pub fn find_declared_instance_field_by_index(
        &self,
        owner: &TypeKey,
        index: i32,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<InstanceFieldBinding> {
        let mut types = self.types_matching(owner, context_declaring_type);
        if types.is_empty() && !owner.assembly.is_empty() {
            let mut bare = owner.clone();
            bare.assembly = Arc::from("");
            types = self.types_matching(&bare, context_declaring_type);
        }
        if types.len() != 1
            && let Some(nested) = self.type_definition_for(owner)
            && let Some(nested_fact) = self.type_definition(nested)
            && self.is_value_type_definition(&nested_fact.value)
        {
            types = vec![nested_fact];
        }
        if types.len() != 1 {
            return None;
        }
        let declaring = types[0].value.clone();
        if self.generic_parameter_count(declaring.index) <= 0 {
            return None;
        }
        let mut current = 0i32;
        let end = declaring.fields.start + declaring.fields.count;
        for slot in declaring.fields.start..end {
            let Some(fact) = self.field_definition(slot) else {
                continue;
            };
            if self.is_static_field(&fact.value) {
                continue;
            }
            if current == index {
                let mut key =
                    FieldKey::new(self.declaring_type_key_of(&declaring), fact.value.name.clone());
                if let Some(token) = fact.value.token {
                    key = key.with_token(token);
                }
                let ty = fact
                    .value
                    .type_index
                    .map(|type_index| self.resolve_type(type_index, &fact.evidence, 0))
                    .unwrap_or_else(|| TypeConstraint::unknown(fact.evidence.clone()));
                return Some(InstanceFieldBinding { key, ty });
            }
            current += 1;
        }
        None
    }

    /// C# `PackedLaneBytes`（2134–2155）：宽读 / SIMD lane 的槽宽（字节）。
    pub fn packed_lane_bytes(&self, ty: &TypeConstraint) -> Option<i32> {
        let bits = match ty {
            TypeConstraint::Integer { width, .. } if *width > 0 => *width,
            TypeConstraint::Float { width: 32, .. } => 32,
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } if *width > 0 => *width,
                _ => 32,
            },
            _ => 0,
        };
        if bits > 0 {
            return Some(
                super::instance_offset_fields::InstanceOffsetFields::integer_byte_stride(bits),
            );
        }
        if let TypeConstraint::ManagedValue { ty: key, .. } = ty
            && self.is_value_type_in(key, None) == Some(true)
            && let Some(size) = self.unboxed_instance_size_in(key, None)
            && matches!(size, 1 | 2 | 4 | 8)
        {
            return Some(size);
        }
        None
    }

    /// C# `FindAdjacentInstanceField`（2077–2128）。
    pub fn find_adjacent_instance_field_impl(
        &self,
        owner: &TypeKey,
        field_name: &str,
        delta: i32,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<InstanceFieldBinding> {
        use super::compiler_generated_names::CompilerGeneratedNames;
        if delta == 0 || field_name.is_empty() {
            return None;
        }
        let layout_owner = self.layout_owner(owner);
        let fields = self.layout_instance_fields(&layout_owner, context_declaring_type);
        let index = fields.iter().position(|(_, binding)| {
            CompilerGeneratedNames::same(binding.key.name.as_ref(), field_name)
        })?;
        let next = index as i64 + delta as i64;
        if next < 0 || next >= fields.len() as i64 {
            return None;
        }
        let current = &fields[index];
        let adjacent = &fields[next as usize];
        if matches!(current.1.ty, TypeConstraint::Float { .. })
            && (!matches!(adjacent.1.ty, TypeConstraint::Float { .. })
                || adjacent.0 as i64
                    != current.0 as i64
                        + delta as i64
                            * super::instance_offset_fields::InstanceOffsetFields::FLOAT32_STRIDE
                                as i64)
        {
            return None;
        }
        if let Some(stride) = self.packed_lane_bytes(&current.1.ty)
            && (self.packed_lane_bytes(&adjacent.1.ty) != Some(stride)
                || adjacent.0 as i64 != current.0 as i64 + delta as i64 * stride as i64)
        {
            return None;
        }
        Some(adjacent.1.clone())
    }

    /// C# `TryEnclosingOnType`（1716–1782）。
    fn try_enclosing_on_type(
        &self,
        declaring: &TypeDefinition,
        owner: &TypeKey,
        offset: i64,
        _context_declaring_type: Option<&TypeKey>,
    ) -> Option<(InstanceFieldBinding, i64)> {
        let adjust = if self.is_value_type_definition(declaring)
            && let Some(header) = self
                .runtime_layout
                .as_ref()
                .and_then(|layout| layout.object_header_size)
            && self.type_offsets_are_boxed(declaring.index, header)
        {
            header
        } else {
            0
        };
        let target = offset + adjust;
        let mut best: Option<InstanceFieldBinding> = None;
        let mut best_start: i64 = -1;
        let end = declaring.fields.start + declaring.fields.count;
        for index in declaring.fields.start..end {
            let Some(fact) = self.field_definition(index) else {
                continue;
            };
            let field = &fact.value;
            if self.is_static_field(field) || field.offset.is_none() {
                continue;
            }
            let Some(type_index) = field.type_index else {
                continue;
            };
            let start = self.effective_instance_offset(declaring, field);
            if start >= target || start <= best_start {
                continue;
            }
            let ty = self.resolve_type(type_index, &EvidenceSet::empty(), 0);
            if !matches!(ty, TypeConstraint::ManagedValue { .. }) {
                continue;
            }
            let mut key =
                FieldKey::new(self.declaring_type_key_of(declaring), field.name.clone());
            if let Some(token) = field.token {
                key = key.with_token(token);
            }
            let closed =
                self.close_generic_field(InstanceFieldBinding { key, ty }, declaring, declaring, owner);
            let TypeConstraint::ManagedValue {
                ty: field_type, ..
            } = &closed.ty
            else {
                continue;
            };
            if Self::is_primitive_value_type_key(field_type) {
                continue;
            }
            let Some(size) = self.unboxed_instance_size_in(field_type, Some(owner)) else {
                continue;
            };
            if target >= start + size as i64 {
                continue;
            }
            best = Some(closed);
            best_start = start;
        }
        best.map(|binding| (binding, best_start - adjust))
    }

    /// C# `FindEnclosingValueField`（1617–1714）。
    pub fn find_enclosing_value_field_impl(
        &self,
        owner: &TypeKey,
        offset: i64,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<(InstanceFieldBinding, i64)> {
        let owner = self.layout_owner(owner);
        if PrintedGenericTypeKeys::looks_generic(&owner)
            && let Some(layout) = self
                .generic_value_layout(&owner, 0, true)
                .or_else(|| self.generic_class_layout(&owner, 0, true))
        {
            for field in layout.fields.iter() {
                if let TypeConstraint::ManagedValue {
                    ty: nested_type, ..
                } = &field.ty
                    && !Self::is_primitive_value_type_key(nested_type)
                    && field.offset < offset
                    && offset < field.offset + field.size
                {
                    let mut key = FieldKey::new(
                        self.declaring_type_key_of(&layout.definition),
                        field.field.name.clone(),
                    );
                    if let Some(token) = field.field.token {
                        key = key.with_token(token);
                    }
                    return Some((
                        InstanceFieldBinding {
                            key,
                            ty: field.ty.clone(),
                        },
                        field.offset,
                    ));
                }
            }
            // 本类字段区间之前的是父类实例的字段（值类型没有继承）。
            if self.is_value_type_definition(&layout.definition)
                || layout.fields.first().is_some_and(|first| offset >= first.offset)
            {
                return None;
            }
            for link in self
                .type_chain_indices_layout(layout.definition.index)
                .into_iter()
                .skip(1)
            {
                if let Some(parent) = self.type_definition(link)
                    && let Some(found) = self.try_enclosing_on_type(
                        &parent.value,
                        &owner,
                        offset,
                        context_declaring_type,
                    )
                {
                    return Some(found);
                }
            }
            return None;
        }

        let mut types = self.types_matching(&owner, context_declaring_type);
        if types.is_empty() && !owner.assembly.is_empty() {
            let mut bare = owner.clone();
            bare.assembly = Arc::from("");
            types = self.types_matching(&bare, context_declaring_type);
        }
        let declaring = if types.len() == 1 {
            types[0].value.clone()
        } else if PrintedGenericTypeKeys::looks_generic(&owner)
            && let Some(definition) = self.try_parse_printed_generic_definition(&owner)
        {
            definition.value
        } else {
            return None;
        };

        if let Some(found) =
            self.try_enclosing_on_type(&declaring, &owner, offset, context_declaring_type)
        {
            return Some(found);
        }
        if self.is_value_type_definition(&declaring) {
            return None;
        }
        for link in self
            .type_chain_indices_layout(declaring.index)
            .into_iter()
            .skip(1)
        {
            if let Some(parent) = self.type_definition(link)
                && let Some(found) =
                    self.try_enclosing_on_type(&parent.value, &owner, offset, context_declaring_type)
            {
                return Some(found);
            }
        }
        None
    }

    pub fn object_header_size_value(&self) -> Option<i32> {
        self.runtime_layout
            .as_ref()
            .and_then(|layout| layout.object_header_size)
            .and_then(|size| i32::try_from(size).ok())
    }

    /// 静态字段按存储偏移找唯一字段（`FindStaticField` 的无上下文入口）。
    pub fn find_static_field_at_offset(
        &self,
        owner: &TypeKey,
        offset: i64,
    ) -> Option<InstanceFieldBinding> {
        self.find_static_field_full(owner, offset, None)
    }

    /// 字段是否静态（C# `IsStaticField`，FactDbSemanticAdapters.cs:6737–6740：
    /// 字段类型的 `TypeModel.Attributes` 带 `FIELD_ATTRIBUTE_STATIC`）。
    /// NOTE(port): 前端 `TypeModel::new` 暂把 `attributes` 置 0（字段 attrs 落库后
    /// 自动生效），与 C# 同一表达式——缺口在填充侧，不在本判定。
    pub(crate) fn is_static_field(&self, field: &FieldDefinition) -> bool {
        field
            .type_index
            .and_then(|index| self.type_model(index))
            .is_some_and(|model| model.value.attributes & FIELD_ATTRIBUTE_STATIC != 0)
    }

    pub fn bind_field(
        &self,
        field: &FieldDefinition,
        declaring: &TypeDefinition,
    ) -> InstanceFieldBinding {
        let mut key = FieldKey::new(
            TypeKey::new(
                declaring.assembly_name.clone(),
                declaring.namespace.clone(),
                declaring.name.clone(),
            ),
            field.name.clone(),
        );
        if let Some(token) = field.token {
            key = key.with_token(token);
        }
        let ty = field
            .type_index
            .map(|type_index| self.type_from_index(type_index, EvidenceSet::empty()))
            .unwrap_or_else(|| TypeConstraint::unknown(EvidenceSet::empty()));
        InstanceFieldBinding { key, ty }
    }
}

/// 字段是否静态候选（C# `IsStaticField`：字段类型的 `TypeModel.Attributes`
/// 带 `FIELD_ATTRIBUTE_STATIC`，见 [`FactDbSemanticAdapters::is_static_field`]）。
pub(crate) fn field_is_static_candidate(
    adapters: &FactDbSemanticAdapters,
    field: &FieldDefinition,
) -> bool {
    adapters.is_static_field(field)
}

fn candidates_is_static(adapters: &FactDbSemanticAdapters, field: &FieldDefinition) -> bool {
    adapters.is_static_field(field)
}

// ---------- trait impls (C# class interfaces) ----------

impl ISemanticTypeModel for FactDbSemanticAdapters {
    fn describe_method(&self, method: &SsaMethod) -> SemanticMethodModel {
        // SSA 值编号随 pass/构造阶段可能变化；缓存键必须带上当前 SSA 的形状，
        // 否则 receiver/形参的 SsaValueId 会落到另一份 SSA 上，绑错寄存器。
        let cache_key = (
            method.method.clone(),
            method.entry_address,
            ssa_fingerprint(method),
        );
        if let Some(cached) = self
            .described_methods_cache()
            .lock()
            .expect("described_methods poisoned")
            .get(&cache_key)
            .cloned()
        {
            return cached;
        }
        let described = self.describe_method_instantiated(method, &[], &[]);
        self.described_methods_cache()
            .lock()
            .expect("described_methods poisoned")
            .insert(cache_key, described.clone());
        described
    }

    fn resolve_constant(
        &self,
        _method: &SsaMethod,
        value: &SsaValue,
    ) -> Option<ProvenFact<SemanticConstant>> {
        // Rust `SsaValue.constant` 是 u64 位型（C# 是 SemanticConstantValue）：
        // 按值类型的形状还原成带类型的常量值。
        let bits = value.constant?;
        let constant = match &value.ty {
            TypeConstraint::Integer {
                signedness: Signedness::Signed,
                ..
            } => SemanticConstantValue::Int64(bits as i64),
            TypeConstraint::Integer { .. } => SemanticConstantValue::UInt64(bits),
            TypeConstraint::Float { width: 32, .. } => {
                SemanticConstantValue::Float32(f32::from_bits(bits as u32))
            }
            TypeConstraint::Float { .. } => SemanticConstantValue::Float64(f64::from_bits(bits)),
            _ => SemanticConstantValue::Int64(bits as i64),
        };
        Some(ProvenFact::new(
            SemanticConstant {
                value: constant,
                ty: value.ty.clone(),
            },
            value.evidence.confidence(),
            value.evidence.clone(),
        ))
    }
}

impl IOperationAddressResolver for FactDbSemanticAdapters {
    fn resolve_address(
        &self,
        method: &SsaMethod,
        operation: &SsaOperation,
    ) -> Option<ProvenFact<u64>> {
        if let Some(target) = try_attribute_address(operation) {
            return Some(ProvenFact::new(
                target,
                EvidenceConfidence::Fact,
                operation.evidence.clone(),
            ));
        }
        // 间接调用：只有 lifter 标记为 target-input-index 的那个操作数是函数指针。
        let attrs = operation.attributes.as_ref()?;
        if attrs.get("indirect").map(|v| v.as_ref()) == Some("true")
            && let Some(text) = attrs.get("target-input-index")
            && let Ok(index) = text.parse::<usize>()
            && let Some(input) = operation.inputs.get(index)
            && let Some(value) = method.values.get(input)
            && let Some(target) = value.constant
            && target != 0
        {
            return Some(ProvenFact::new(
                target,
                EvidenceConfidence::Fact,
                operation.evidence.clone(),
            ));
        }
        None
    }
}

impl IMetadataUsageResolver for FactDbSemanticAdapters {
    fn resolve_usage(
        &self,
        method: &SsaMethod,
        operation: &SsaOperation,
    ) -> Option<ProvenFact<MetadataUsageBinding>> {
        let mut evidence = operation.evidence.clone();
        let mut found_usage: Option<
            ProvenFact<super::fact_db_semantic_adapters_runtime::UsageFact>,
        > = None;
        let mut via_got = false;
        for slot in candidate_slots(method, operation) {
            if let Some((found, got)) = self.try_resolve_usage_at(slot, &mut evidence) {
                found_usage = Some(found);
                via_got = got;
                break;
            }
        }
        if found_usage.is_none() {
            found_usage = self.slot_behind_address(method, operation, &mut evidence);
        }
        let Some(usage) = found_usage else {
            return self.try_resolve_rgctx_usage(method, operation);
        };
        let slot_address = via_got && operation.opcode == MachineOpcode::Load;
        let mut binding =
            super::fact_db_semantic_adapters_runtime::create_usage_binding(self, &usage.value);
        let mut confidence = usage.confidence;
        evidence = evidence.union(&usage.evidence);
        if usage.value.kind == super::fact_db_semantic_adapters_runtime::NATIVE_USAGE_STRING {
            match self.string_literal(usage.value.index) {
                Some(literal) if literal.can_rewrite() => {
                    binding.display_name = literal.value.clone();
                    binding.constant = SemanticConstantValue::Text(literal.value.clone());
                    evidence = evidence.union(&literal.evidence);
                    if literal.confidence == EvidenceConfidence::Candidate {
                        confidence = EvidenceConfidence::Candidate;
                    }
                }
                _ => confidence = EvidenceConfidence::Candidate,
            }
        } else if binding.ty.is_none() && binding.method.is_none() && binding.field.is_none() {
            confidence = EvidenceConfidence::Candidate;
        }
        if slot_address {
            binding.is_slot_address = true;
        }
        Some(ProvenFact::new(binding, confidence, evidence))
    }
}

impl IGotResolver for FactDbSemanticAdapters {
    fn resolve_got(
        &self,
        _method: &SsaMethod,
        operation: &SsaOperation,
    ) -> Option<ProvenFact<GotBinding>> {
        let target = self.got_target(operation.address)?;
        Some(ProvenFact::new(
            GotBinding {
                slot_address: operation.address,
                target_address: Some(target),
                display_name: Arc::from(""),
            },
            EvidenceConfidence::Fact,
            operation.evidence.clone(),
        ))
    }
}

impl IFieldOffsetResolver for FactDbSemanticAdapters {
    fn resolve_field(
        &self,
        method: &SsaMethod,
        operation: &SsaOperation,
    ) -> Option<ProvenFact<FieldOffsetBinding>> {
        self.resolve_field_at(method, operation, 0)
    }

    fn find_instance_field(
        &self,
        owner: &TypeKey,
        offset: i64,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<InstanceFieldBinding> {
        self.find_instance_field_core(owner, offset, context_declaring_type)
    }

    /// C# `IsRuntimeClassPointer`（FactDbSemanticAdapters.cs 4700–4701 行）：
    /// 顺着类指针来路（TypeInfo 槽 / φ 与类初始化助手转手 / MethodInfo->klass /
    /// klass->rgctx_data[i]）认出 `Il2CppClass*`。不穿过普通调用
    /// （`object_new(klass)` 返回的是新对象，不是 klass）。
    fn is_runtime_class_pointer(&self, method: &SsaMethod, value: SsaValueId) -> bool {
        self.klass_owner(method, value, 0, false).is_some()
    }

    /// C# `IsRuntimeMetadataPointer`（4704–4707 行）：这条 Load 落在 usage 槽（或
    /// RGCTX 表项）上，且不是字符串字面量/未知 usage。
    fn is_runtime_metadata_pointer(&self, method: &SsaMethod, value: SsaValueId) -> bool {
        let Some(load) = self.producer_op(method, value) else {
            return false;
        };
        if load.opcode != MachineOpcode::Load {
            return false;
        }
        let Some(binding) = <Self as IMetadataUsageResolver>::resolve_usage(self, method, load)
        else {
            return false;
        };
        binding.value.is_slot_address
            || !matches!(
                binding.value.kind,
                MetadataUsageKind::StringLiteral | MetadataUsageKind::Unknown
            )
    }

    /// C# `TryDecomposeAddress`（FactDbSemanticAdapters.cs 6305–6339 行）。
    fn try_decompose_address(
        &self,
        method: &SsaMethod,
        address: SsaValueId,
        offset: i32,
    ) -> Option<(SsaValueId, i32, Option<TypeKey>)> {
        if let Some((host, total, owner)) =
            self.decompose_struct_address_owned(method, address, offset as i64, 0)
        {
            return Some((host, total as i32, Some(owner)));
        }
        if let Some(origin_facts) = OriginScope::current()
            && origin_facts.is_method(method)
            && let Some((origin_root, origin_delta)) =
                origin_facts.form_of(address).try_single_root()
            && origin_delta != 0
            && origin_delta >= i32::MIN as i64
            && origin_delta <= i32::MAX as i64
            && origin_root.value != address
            && let Some(origin_host) = self.declared_type_of_host(method, origin_root.value, 0)
            && let Some(combined) = (offset as i64).checked_add(origin_delta)
            && combined >= i32::MIN as i64
            && combined <= i32::MAX as i64
        {
            return Some((origin_root.value, combined as i32, Some(origin_host)));
        }
        None
    }

    /// C# `IsInteriorAddress`（FactDbSemanticAdapters.cs 6342–6348 行）。
    fn is_interior_address(&self, method: &SsaMethod, value: SsaValueId) -> bool {
        self.is_non_zero_interior_address(method, value)
            || OriginScope::current().is_some_and(|origin_facts| {
                origin_facts.is_method(method)
                    && origin_facts.form_of(value).try_single_root().is_some_and(
                        |(origin_root, origin_delta)| {
                            origin_delta != 0 && origin_root.value != value
                        },
                    )
            })
    }
}

impl ICallTargetResolver for FactDbSemanticAdapters {
    /// C# `ResolveCall`（7869–8112）：地址/代码同一性/初始化指纹/隐藏 MethodInfo*
    /// 选候选 → 同一身份去重 → 打分消歧 → ABI 排实参并补隐藏参数槽位。
    fn resolve_call(
        &self,
        method: &SsaMethod,
        operation: &SsaOperation,
    ) -> Option<ProvenFact<CallTargetBinding>> {
        let target = try_attribute_address(operation)?;
        let mut candidates = self.methods_at_address(target);
        let registered = !candidates.is_empty();
        if !registered {
            candidates = self.methods_with_identical_code(target);
            if candidates.is_empty() {
                candidates = self.methods_with_same_initialization(target);
                if candidates.is_empty()
                    && let Some(records) = self.script_targets_at(target)
                {
                    // script.json 通路：(image, token) 记录对回方法定义（走缓存目录，别全表扫方法）。
                    let token_index = self.methods_by_token_and_image();
                    candidates = records
                        .iter()
                        .filter_map(|(image, token)| {
                            token_index
                                .get(&(image.to_string(), *token))
                                .cloned()
                        })
                        .collect();
                }
                let (hidden, hidden_input, hidden_merged, single_instance) =
                    self.hidden_method_info_candidates(method, operation);
                if !hidden.is_empty() {
                    if !hidden_merged
                        && let Some(only) = single_instance.as_ref()
                        && self.is_single_non_primitive_value_instance(only)
                    {
                        candidates.clear();
                    } else if !candidates.is_empty()
                        || (hidden_merged
                            && hidden.iter().any(|candidate| {
                                self.passes_runtime_method_at(candidate, hidden_input)
                            }))
                    {
                        candidates = hidden;
                    }
                }
            }
        }

        // 同一身份（声明类型/名字/token/元数）的重复行折叠后再消歧。
        let mut equivalent: Vec<Vec<ProvenFact<MethodDefinition>>> = Vec::new();
        for candidate in &candidates {
            let definition = &candidate.value;
            let found = equivalent.iter_mut().find(|group| {
                let first = &group[0].value;
                first.declaring_type_index == definition.declaring_type_index
                    && first.name == definition.name
                    && first.token == definition.token
                    && first.generic_arity == definition.generic_arity
            });
            match found {
                Some(group) => group.push(candidate.clone()),
                None => equivalent.push(vec![candidate.clone()]),
            }
        }
        let selected = if equivalent.len() == 1 && !equivalent[0].is_empty() {
            Some(equivalent[0][0].clone())
        } else if candidates.len() == 1 {
            Some(candidates[0].clone())
        } else {
            self.select_call_candidate(method, operation, &candidates)
        };
        let candidate = selected?;
        let owner = self.type_key_for(candidate.value.declaring_type_index)?;

        // codegen 给 Class::Init 一类运行时入口留的是 `b helper` 跳板。
        if !registered
            && let Some(read_code) = self.read_code.as_ref()
            && let Some(first) = read_code(target)
            && (first >> 26) == 0b000101
        {
            return None;
        }

        let is_static = candidate.value.is_static.unwrap_or(self.default_is_static);
        let parameter_types: Vec<i32> = candidate.value.parameter_type_indices.to_vec();
        let mut exact_signature = candidate.value.is_static.is_some()
            && parameter_types.len() == candidate.value.parameters.count.max(0) as usize;
        let mut declared_types: Vec<TypeConstraint> = parameter_types
            .iter()
            .map(|type_index| self.resolve_type(*type_index, &candidate.evidence, 0))
            .collect();
        let mut abi_types: Vec<Aapcs64Type> = parameter_types
            .iter()
            .zip(declared_types.iter())
            .map(|(type_index, declared)| {
                self.abi_type_for_model(*type_index, declared, false, &[], &[], None)
            })
            .collect();
        // 登记过的入口是某个泛型实例的代码：形参里直接写着的 T 按实例实参代换后分类。
        if registered
            && let Some(instance) =
                self.instance_signature(target, &parameter_types, &candidate.evidence)
        {
            for (index, entry) in instance.into_iter().enumerate() {
                if let Some((closed_type, closed_abi)) = entry
                    && index < declared_types.len()
                {
                    declared_types[index] = closed_type;
                    abi_types[index] = closed_abi;
                }
            }
        }
        let return_type = match candidate.value.return_type_index {
            Some(return_index) => self.resolve_type(return_index, &candidate.evidence, 0),
            None => TypeConstraint::unknown(candidate.evidence.clone()),
        };
        let abi_return = if khymics_frontend::disasm::call_abi::is_arm32() {
            self.try_classify_value_type_return(&return_type)
                .unwrap_or_else(Aapcs64Type::pointer)
        } else {
            Aapcs64Type::pointer()
        };
        let mut mapped_by_abi = false;
        let mut arguments: Vec<i32> = Vec::new();
        let mut declared: Vec<TypeConstraint> = Vec::new();
        let (ok, mapped) =
            khymics_frontend::disasm::call_abi::try_map_user_arguments_for_return(
                is_static,
                &abi_types,
                &abi_return,
            );
        if ok {
            arguments = mapped;
            declared = declared_types.clone();
            mapped_by_abi = true;
        } else {
            let (ok_with_stack, mapped_with_stack) =
                khymics_frontend::disasm::call_abi::try_map_user_arguments_with_stack_for_return(
                    is_static,
                    &abi_types,
                    &abi_return,
                );
            if ok_with_stack {
                arguments = mapped_with_stack;
                declared = declared_types.clone();
                mapped_by_abi = true;
            }
        }
        if !mapped_by_abi {
            exact_signature = false;
            let mut general_register: i32 = if is_static { 0 } else { 1 };
            let mut vector_register: i32 = 8;
            for ty in declared_types.iter() {
                let input_index = if matches!(ty, TypeConstraint::Float { .. }) {
                    let current = vector_register;
                    vector_register += 1;
                    current
                } else {
                    let current = general_register;
                    general_register += 1;
                    current
                };
                if input_index >= 16 {
                    break;
                }
                arguments.push(input_index);
                declared.push(ty.clone());
            }
        }

        let callee = MethodKey::new(owner, candidate.value.name.clone());
        let mut runtime_method_stack: Option<i64> = None;
        let mut shared_generic_return_input: Option<i32> = None;
        let mut shared_generic_return_stack: Option<i64> = None;
        let is_fully_shared_callee =
            super::fully_shared_generic_abi::FullySharedGenericAbi::is_fully_shared_generic_method(
                &callee,
            ) || self.is_fully_shared_entry(target);
        let mut shared_generic_pointer_param_mask: u64 = 0;
        if is_fully_shared_callee && !parameter_types.is_empty() {
            let (callee_class_args, callee_method_args) = self
                .instance_arguments_at(target)
                .unwrap_or_else(|| (Arc::from(Vec::<i32>::new()), Arc::from(Vec::<i32>::new())));
            let mask_count = parameter_types.len().min(64);
            for p_idx in 0..mask_count {
                if self.is_fully_shared_pointer_parameter_model(
                    parameter_types[p_idx],
                    &callee_class_args,
                    &callee_method_args,
                    Some(&callee),
                ) {
                    shared_generic_pointer_param_mask |= 1u64 << p_idx;
                }
            }
        }
        if exact_signature && mapped_by_abi {
            let returns_through_shared = self.returns_through_shared_buffer_model(
                &callee,
                &return_type,
                candidate.value.return_type_index,
                Some(target),
            );
            runtime_method_stack =
                khymics_frontend::disasm::call_abi::runtime_method_stack_offset_for_return(
                    is_static,
                    &abi_types,
                    returns_through_shared,
                    &abi_return,
                );
            if returns_through_shared {
                shared_generic_return_input =
                    khymics_frontend::disasm::call_abi::shared_generic_return_input_index_for_return(
                        is_static,
                        &abi_types,
                        &abi_return,
                    );
                shared_generic_return_stack =
                    khymics_frontend::disasm::call_abi::shared_generic_return_stack_offset_for_return(
                        is_static,
                        &abi_types,
                        &abi_return,
                    );
            }
        }
        let receiver_input_index =
            khymics_frontend::disasm::call_abi::receiver_input_index_for_return(
                is_static,
                &abi_types,
                &abi_return,
            );
        Some(ProvenFact::new(
            CallTargetBinding {
                method: Some(callee),
                display_name: Arc::from(candidate.value.name.as_str()),
                dispatch: khymics_core::ir::CallDispatch::Direct,
                receiver_input_index,
                argument_input_indices: Arc::from(arguments),
                return_type: Some(return_type),
                parameter_types: Arc::from(declared),
                runtime_method_stack_offset: runtime_method_stack,
                shared_generic_return_input_index: shared_generic_return_input,
                shared_generic_return_stack_offset: shared_generic_return_stack,
                is_fully_shared_callee,
                shared_generic_pointer_param_mask,
            },
            if exact_signature {
                candidate.confidence
            } else {
                EvidenceConfidence::Candidate
            },
            candidate.evidence.union(&operation.evidence),
        ))
    }
}

impl AbiLayoutClassifier for FactDbSemanticAdapters {
    /// C# `Classify`（8856–8866）：HFA 优先，其余走 `AbiType`。
    fn classify(&self, ty: &TypeConstraint) -> Aapcs64Type {
        if let TypeConstraint::ManagedValue { ty: key, .. } = ty
            && let Some(aggregate) = self.classify_homogeneous_float_aggregate(key)
        {
            return aggregate;
        }
        abi_type_of(ty)
    }

    /// C# `TryClassifyValueTypeReturn`（9011–9052）。
    fn try_classify_value_type_return(&self, ty: &TypeConstraint) -> Option<Aapcs64Type> {
        if let TypeConstraint::Enum { ty: enum_type, .. } = ty {
            return self.try_classify_value_type_return(&TypeConstraint::ManagedValue {
                ty: enum_type.clone(),
                evidence: EvidenceSet::empty(),
            });
        }
        let TypeConstraint::ManagedValue { ty: key, .. } = ty else {
            return None;
        };
        if key.namespace.as_ref() == "System" && key.name.as_ref() == "Void" {
            return None;
        }
        let classified = self.classify(ty);
        if classified.is_homogeneous_aggregate() {
            return Some(classified);
        }
        if key.namespace.as_ref() == "System"
            && matches!(
                key.name.as_ref(),
                "Boolean"
                    | "SByte"
                    | "Byte"
                    | "Int16"
                    | "UInt16"
                    | "Int32"
                    | "UInt32"
                    | "Int64"
                    | "UInt64"
                    | "IntPtr"
                    | "UIntPtr"
                    | "Single"
                    | "Double"
                    | "Char"
            )
        {
            return Some(abi_type_of(ty));
        }
        // 泛型实例必须先按实参重算体积与对齐。
        if PrintedGenericTypeKeys::looks_generic(key)
            && let Some(layout) = self.generic_value_layout(key, 0, true)
            && layout.size > 0
        {
            return khymics_frontend::metadata::value_type_abi_layout::from_unboxed_size(
                layout.size as i32,
                Some(layout.alignment as i32),
            );
        }
        if let Some(definition) = self.type_definition_for(key)
            && let Some(classified) =
                khymics_frontend::metadata::value_type_abi_layout::try_classify_managed_value_return(
                    self.facts(),
                    definition,
                )
        {
            return Some(classified);
        }
        self.unboxed_instance_size(key, None)
            .and_then(|size| {
                khymics_frontend::metadata::value_type_abi_layout::from_unboxed_size(size, None)
            })
    }

    /// C# `ClassifyParameter`（8987–8998）。
    fn classify_parameter(&self, ty: &TypeConstraint) -> Aapcs64Type {
        if let TypeConstraint::ManagedValue { ty: key, .. } = ty
            && (super::semantic_resolvers::AbiTypeKeys::is_fully_bound(key)
                || self.is_layout_bound(key))
            && let Some(by_value) = self.try_classify_value_type_return(ty)
            && (khymics_frontend::metadata::value_type_abi_layout::is_two_register_aggregate(Some(
                &by_value,
            )) || khymics_frontend::metadata::value_type_abi_layout::is_indirect_structure_return(
                Some(&by_value),
            ))
        {
            return by_value;
        }
        self.classify(ty)
    }
}

/// C# `AbiType`（9740–9768）：按语义类型给出标量/引用 ABI 形状。
fn abi_type_of(ty: &TypeConstraint) -> Aapcs64Type {
    match ty {
        TypeConstraint::Float { width: 32, .. } => Aapcs64Type::float32(),
        TypeConstraint::Float { .. } => Aapcs64Type::float64(),
        TypeConstraint::Integer { width, .. } if *width <= 32 => Aapcs64Type::int32(),
        TypeConstraint::Integer { .. } => Aapcs64Type::int64(),
        TypeConstraint::ManagedValue { ty: key, .. }
            if key.namespace.as_ref() == "System" && key.name.as_ref() == "Single" =>
        {
            Aapcs64Type::float32()
        }
        TypeConstraint::ManagedValue { ty: key, .. }
            if key.namespace.as_ref() == "System" && key.name.as_ref() == "Double" =>
        {
            Aapcs64Type::float64()
        }
        TypeConstraint::ManagedValue { ty: key, .. }
            if key.namespace.as_ref() == "System"
                && matches!(
                    key.name.as_ref(),
                    "Boolean"
                        | "Char"
                        | "SByte"
                        | "Byte"
                        | "Int16"
                        | "UInt16"
                        | "Int32"
                        | "UInt32"
                ) =>
        {
            Aapcs64Type::int32()
        }
        TypeConstraint::ManagedValue { ty: key, .. }
            if key.namespace.as_ref() == "System"
                && matches!(key.name.as_ref(), "Int64" | "UInt64" | "IntPtr" | "UIntPtr") =>
        {
            Aapcs64Type::int64()
        }
        _ => Aapcs64Type::pointer(),
    }
}

/// 值类型提示面（C# `FactDbSemanticAdapters` 的三个固有方法 `SnapshotValueTypeHints` /
/// `InstallValueTypeHints` / `RestoreValueTypeHints`，FactDbSemanticAdapters.cs 246–268；
/// 会话经 `_resolvers.Fields is FactDbSemanticAdapters` 下行转型取用，Rust 落为本 trait）。
/// C# `InstallValueTypeHints` 同时作废 `_resolvedFields` / `_loadedFieldTypes` 两个按方法
/// 缓存桶；Rust 适配器尚无对应缓存（见固有方法处 NOTE(port)），故此处仅委托固有面。
impl ValueTypeHintsAdapter for FactDbSemanticAdapters {
    fn snapshot(&self) -> Option<(MethodKey, IndexMap<SsaValueId, TypeConstraint>)> {
        self.snapshot_value_type_hints()
    }

    fn install(&self, method: &SsaMethod, hints: &IndexMap<SsaValueId, TypeConstraint>) {
        self.install_value_type_hints(&method.method, hints.clone());
    }

    fn restore(
        &self,
        method: &SsaMethod,
        previous: Option<&(MethodKey, IndexMap<SsaValueId, TypeConstraint>)>,
    ) {
        self.restore_value_type_hints(&method.method, previous.cloned());
    }
}

impl IInstanceFieldLookup for FactDbSemanticAdapters {
    /// C# `ContainerElementTypeOf`（LateReceiverTyping.cs 13–15）：读观察到的容器元素类型。
    fn container_element_type_of(&self, container: &FieldKey) -> Option<TypeConstraint> {
        let found = self.container_element_type_of_observed(container);
        found
    }

    fn observe_container_element(&self, container: &FieldKey, element: &TypeConstraint) {
        self.observe_container_element(container.clone(), element);
    }

    fn describe_key(&self, key: &TypeKey) -> String {
        FactDbSemanticAdapters::describe_key(self, key)
    }

    fn find_instance_field(
        &self,
        owner: &TypeKey,
        offset: i64,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<InstanceFieldBinding> {
        let found = <Self as IFieldOffsetResolver>::find_instance_field(
            self,
            owner,
            offset,
            context_declaring_type,
        );
        found
    }

    fn class_constraints_in_scope(&self, method: &MethodKey) -> Vec<TypeKey> {
        FactDbSemanticAdapters::class_constraints_in_scope(self, method)
    }

    fn instance_field_offset(&self, field: &FieldKey) -> Option<i64> {
        let found = (|| -> Option<i64> {
        // C# `InstanceFieldOffset(FieldKey)`（309–339）：unique non-static field by token/name.
        if PrintedGenericTypeKeys::looks_generic(&field.declaring_type) {
            return None;
        }
        let declaring = self.match_unique_type(&field.declaring_type)?;
        if self.is_value_type_definition(&declaring.value) {
            return None;
        }
        let mut found: Option<i64> = None;
        let mut index = declaring.value.fields.start;
        let end = declaring.value.fields.start + declaring.value.fields.count;
        while index < end {
            if let Some(candidate) = self.field_definition(index) {
                let stored = candidate.value.offset;
                let name_matches = match field.token {
                    Some(token) => candidate.value.token == Some(token),
                    None => candidate.value.name.as_str() == &*field.name,
                };
                if name_matches
                    && !candidates_is_static(self, &candidate.value)
                    && let Some(stored) = stored
                    && stored >= 0
                {
                    if found.is_some() {
                        return None;
                    }
                    found = Some(self.effective_instance_offset(&declaring.value, &candidate.value));
                }
            }
            index += 1;
        }
        found
        })();
        found
    }

    fn static_fields_lookup(&self) -> Option<&(dyn IStaticFieldLookup + Send + Sync)> {
        Some(self)
    }

    fn usage_address_lookup(&self) -> Option<&(dyn IUsageAddressLookup + Send + Sync)> {
        Some(self)
    }

    fn method_return_type_lookup(&self) -> Option<&(dyn super::semantic_resolvers::IMethodReturnTypeLookup + Send + Sync)> {
        Some(self)
    }

    fn runtime_delegate_lookup(
        &self,
    ) -> Option<&(dyn super::delegate_types::IRuntimeDelegateLookup + Send + Sync)> {
        Some(self)
    }

    fn operator_declarations_lookup(
        &self,
    ) -> Option<&(dyn super::operator_declarations::IOperatorDeclarationLookup + Send + Sync)>
    {
        Some(self)
    }

    fn trivial_constructor_lookup(
        &self,
    ) -> Option<&(dyn super::semantic_resolvers::ITrivialConstructorLookup + Send + Sync)> {
        Some(self)
    }

    fn runtime_structure_facts_lookup(
        &self,
    ) -> Option<&(dyn super::runtime_structure_facts::IRuntimeStructureFacts + Send + Sync)> {
        Some(self)
    }

    fn value_type_parts_lookup(&self) -> Option<&(dyn IValueTypePartLookup + Send + Sync)> {
        Some(self)
    }

    fn constructor_signatures_lookup(
        &self,
    ) -> Option<&(dyn super::semantic_resolvers::IConstructorSignatureLookup + Send + Sync)> {
        Some(self)
    }

    fn inlined_getters_lookup(&self) -> Option<&(dyn IInlinedGetterLookup + Send + Sync)> {
        Some(self)
    }

    fn static_fields_shared(&self) -> Option<Arc<dyn IStaticFieldLookup>> {
        self.shared_adapters()
            .map(|adapters| adapters as Arc<dyn IStaticFieldLookup>)
    }

    fn runtime_structure_facts_shared(
        &self,
    ) -> Option<Arc<dyn super::runtime_structure_facts::IRuntimeStructureFacts>> {
        self.shared_adapters()
            .map(|adapters| adapters as Arc<dyn super::runtime_structure_facts::IRuntimeStructureFacts>)
    }

    fn value_type_parts_shared(&self) -> Option<Arc<dyn IValueTypePartLookup>> {
        self.shared_adapters()
            .map(|adapters| adapters as Arc<dyn IValueTypePartLookup>)
    }

    fn constructor_signatures_shared(
        &self,
    ) -> Option<Arc<dyn super::semantic_resolvers::IConstructorSignatureLookup>> {
        self.shared_adapters()
            .map(|adapters| adapters as Arc<dyn super::semantic_resolvers::IConstructorSignatureLookup>)
    }

    fn inlined_getters_shared(&self) -> Option<Arc<dyn IInlinedGetterLookup>> {
        self.shared_adapters()
            .map(|adapters| adapters as Arc<dyn IInlinedGetterLookup>)
    }

    fn self_arc(&self) -> Option<Arc<dyn IInstanceFieldLookup>> {
        self.shared_adapters()
            .map(|adapters| adapters as Arc<dyn IInstanceFieldLookup>)
    }

    fn instance_fields_at(
        &self,
        owner: &TypeKey,
        offset: i64,
        context_declaring_type: Option<&TypeKey>,
    ) -> Vec<InstanceFieldBinding> {
        let found = (|| -> Vec<InstanceFieldBinding> {
        // C# `InstanceFieldsAt(owner, offset, contextDeclaringType)`（884–914）。
        let owner = self.layout_owner(owner);
        if Self::is_primitive_value_type_key(&owner) || PrintedGenericTypeKeys::looks_generic(&owner)
        {
            return Vec::new();
        }
        let mut types = self.types_matching(&owner, context_declaring_type);
        if types.is_empty() && !owner.assembly.is_empty() {
            let mut bare = owner.clone();
            bare.assembly = Arc::from("");
            types = self.types_matching(&bare, context_declaring_type);
        }
        if types.len() != 1 {
            return Vec::new();
        }
        let declaring = types[0].value.clone();
        // 偏移口径与 BindInstanceFieldWithHeader 相同：值类型的字段表若按装箱布局记，先加上对象头。
        let at = if self.is_value_type_definition(&declaring)
            && let Some(header) = self
                .runtime_layout
                .as_ref()
                .and_then(|layout| layout.object_header_size)
            && self.type_offsets_are_boxed(declaring.index, header)
        {
            offset + header
        } else {
            offset
        };
        self.instance_fields_at_offset(&declaring, at)
            .into_iter()
            .map(|binding| self.close_generic_field(binding, &declaring, &declaring, &owner))
            .collect()
        })();
        found
    }

    fn instance_field_offset_for(
        &self,
        owner: &TypeKey,
        field: &FieldKey,
        _context_declaring_type: Option<&TypeKey>,
    ) -> Option<i64> {
        let found = (|| -> Option<i64> {
        // C# `InstanceFieldOffset(owner, field, contextDeclaringType)`（341–372）。
        if PrintedGenericTypeKeys::looks_generic(owner) {
            let layout = self.generic_class_layout(owner, 0, true)?;
            let mut found: Option<i64> = None;
            for candidate in layout.fields.iter() {
                let matches = match field.token {
                    Some(token) => candidate.field.token == Some(token),
                    None => candidate.field.name.as_str() == &*field.name,
                };
                if !matches {
                    continue;
                }
                if found.is_some() {
                    return None;
                }
                found = Some(candidate.offset);
            }
            return found;
        }
        self.instance_field_offset(field)
        })();
        found
    }

    fn find_adjacent_instance_field(
        &self,
        owner: &TypeKey,
        field_name: &str,
        delta: i32,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<InstanceFieldBinding> {
        let found =
            self.find_adjacent_instance_field_impl(owner, field_name, delta, context_declaring_type);
        found
    }

    fn direct_base_type(&self, ty: &TypeKey) -> Option<TypeKey> {
        let definition = self.match_unique_type(ty)?;
        let parent_index = definition.value.parent_type_index?;
        self.type_key_for(parent_index)
    }

    fn is_value_type(
        &self,
        owner: &TypeKey,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<bool> {
        let found = self.is_value_type_in(owner, context_declaring_type);
        found
    }

    fn is_interface(
        &self,
        ty: &TypeKey,
        _context_declaring_type: Option<&TypeKey>,
    ) -> Option<bool> {
        let definition = self.match_unique_type(ty)?;
        definition.value.is_interface_flag
    }

    fn is_by_ref_like(&self, key: &TypeKey) -> Option<bool> {
        let definition = self.match_unique_type(key)?;
        // C# `IsByRefLike`（Hierarchy.cs:43–48）：`ByRefLikeFlags` 回调有结论时
        // 它优先；Span<T> 等具名回退与值类型回退不在本 trait 面（宿主另有口径）。
        if let Some(flag) = self
            .by_ref_like_flags_callback()
            .and_then(|callback| callback(definition.value.index))
        {
            return Some(flag);
        }
        definition.value.is_by_ref_like
    }

    fn unboxed_instance_size(
        &self,
        owner: &TypeKey,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<i32> {
        let found = self.unboxed_instance_size_in(owner, context_declaring_type);
        found
    }

    fn complete_unboxed_instance_fields(
        &self,
        owner: &TypeKey,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<Vec<(i64, InstanceFieldBinding)>> {
        let found = self.complete_unboxed_instance_fields_in(owner, context_declaring_type);
        found
    }

    fn is_empty_value_type(
        &self,
        owner: &TypeKey,
        context_declaring_type: Option<&TypeKey>,
    ) -> bool {
        let found = self.is_empty_value_type_in(owner, context_declaring_type);
        found
    }

    fn find_enclosing_value_field(
        &self,
        owner: &TypeKey,
        offset: i64,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<(InstanceFieldBinding, i64)> {
        let found = self.find_enclosing_value_field_impl(owner, offset, context_declaring_type);
        found
    }

    fn value_type_instance_fields(
        &self,
        owner: &TypeKey,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<Arc<[ValueTypeField]>> {
        // C# `ValueTypeInstanceFields` 的实现在 ValueFields partial
        // （`fact_db_semantic_adapters_value_fields::value_type_instance_fields_port`）。
        let found = self.value_type_instance_fields_port(owner, context_declaring_type);
        found
    }

    fn find_instance_field_used_as(
        &self,
        owner: &TypeKey,
        offset: i64,
        _used_as: &TypeKey,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<InstanceFieldBinding> {
        self.find_instance_field_core(owner, offset, context_declaring_type)
    }

    fn find_instance_field_by_name(
        &self,
        owner: &TypeKey,
        field_name: &str,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<InstanceFieldBinding> {
        let found = self.find_instance_field_by_name_impl(owner, field_name, context_declaring_type);
        found
    }

    fn find_class_field_by_index(
        &self,
        owner: &TypeKey,
        index: i32,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<InstanceFieldBinding> {
        self.find_class_field_by_index_impl(owner, index, context_declaring_type, false)
    }

    fn find_class_static_field_by_index(
        &self,
        owner: &TypeKey,
        index: i32,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<InstanceFieldBinding> {
        self.find_class_field_by_index_impl(owner, index, context_declaring_type, true)
    }

    fn find_this_capture_field(
        &self,
        owner: &TypeKey,
        captured_type: Option<&TypeKey>,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<InstanceFieldBinding> {
        self.find_this_capture_field_impl(owner, captured_type, context_declaring_type)
    }

    fn find_state_field(
        &self,
        owner: &TypeKey,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<InstanceFieldBinding> {
        self.find_state_field_impl(owner, context_declaring_type)
    }

    fn is_assignable_to(
        &self,
        ty: &TypeKey,
        target: &TypeKey,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<bool> {
        let found = self.is_assignable_to_full(ty, target, context_declaring_type);
        found
    }

    fn common_supertype(
        &self,
        types: &[TypeKey],
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<TypeKey> {
        self.common_supertype_of(types, context_declaring_type)
    }

    fn constraint_class_of(&self, parameter: &TypeKey) -> Option<TypeKey> {
        FactDbSemanticAdapters::constraint_class_of(self, parameter)
    }

    fn has_value_type_constraint(&self, parameter: &TypeKey) -> bool {
        FactDbSemanticAdapters::has_value_type_constraint(self, parameter)
    }

    fn layout_varies_with_generic_parameter(
        &self,
        ty: &TypeKey,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<bool> {
        FactDbSemanticAdapters::layout_varies_with_generic_parameter(self, ty, context_declaring_type)
    }
}

impl super::semantic_resolvers::ITrivialConstructorLookup for FactDbSemanticAdapters {
    fn trivial_constructor_fields(&self, owner: &TypeKey, arity: i32) -> Option<Arc<[FieldKey]>> {
        // 实现在 ValueFields partial（`fact_db_semantic_adapters_value_fields.rs`）。
        self.trivial_constructor_fields(owner, arity)
    }
}

impl IStaticFieldLookup for FactDbSemanticAdapters {
    fn method_return_type_lookup(&self) -> Option<&(dyn super::semantic_resolvers::IMethodReturnTypeLookup + Send + Sync)> {
        Some(self)
    }

    fn instance_fields_lookup(&self) -> Option<&(dyn IInstanceFieldLookup + Send + Sync)> {
        Some(self)
    }

    fn operator_declarations_lookup(
        &self,
    ) -> Option<&(dyn super::operator_declarations::IOperatorDeclarationLookup + Send + Sync)>
    {
        Some(self)
    }

    fn trivial_constructor_lookup(
        &self,
    ) -> Option<&(dyn super::semantic_resolvers::ITrivialConstructorLookup + Send + Sync)> {
        Some(self)
    }

    /// C# `FindRgctxSlot`（FactDbSemanticAdapters.cs 2399–2408）。
    fn find_rgctx_slot(&self, method: &MethodKey, slot_index: i32) -> Option<MetadataUsageBinding> {
        let token = method.token?;
        let module = self.resolve_method_module(method);
        let context =
            super::fact_db_semantic_adapters_runtime::resolve_method_rgctx_context(self, method);
        self.binding_from_rgctx(Some(&module), token, slot_index, context.as_ref())
    }

    /// C# `RgctxSlotCount`（2410–2413）。
    fn rgctx_slot_count(&self, method: &MethodKey) -> i32 {
        match method.token {
            Some(token) => self.facts().rgctx_slot_count(
                Some(&self.resolve_method_module(method)),
                token,
            ) as i32,
            None => 0,
        }
    }

    /// C# `FindClassRgctxSlot`（2470–2485）。
    fn find_class_rgctx_slot(
        &self,
        owner: &TypeKey,
        slot_index: i32,
    ) -> Option<MetadataUsageBinding> {
        let definition = self.match_unique_type(owner)?;
        let token = definition.value.token?;
        let module = if definition.value.assembly_name.trim().is_empty() {
            owner.assembly.to_string()
        } else {
            definition.value.assembly_name.clone()
        };
        self.binding_from_rgctx(Some(&module), token, slot_index, None)
    }

    /// C# `ClassRgctxSlotCount`（2487–2497）。
    fn class_rgctx_slot_count(&self, owner: &TypeKey) -> i32 {
        let Some(definition) = self.match_unique_type(owner) else {
            return 0;
        };
        let Some(token) = definition.value.token else {
            return 0;
        };
        let module = if definition.value.assembly_name.trim().is_empty() {
            owner.assembly.to_string()
        } else {
            definition.value.assembly_name.clone()
        };
        self.facts().rgctx_slot_count(Some(&module), token) as i32
    }

    /// C# `UniqueLiteralField`（2306–2343）。
    fn unique_literal_field(
        &self,
        owner: &TypeKey,
        value_type: &TypeKey,
    ) -> Option<InstanceFieldBinding> {
        self.unique_literal_field_full(owner, value_type)
    }

    fn static_fields_displacement(&self) -> Option<i64> {
        self.runtime_layout
            .as_ref()
            .map(|layout| layout.static_fields)
    }

    fn interface_offsets_count_displacement(&self) -> Option<i64> {
        self.runtime_layout
            .as_ref()
            .and_then(|layout| layout.interface_dispatch)
            .map(|d| d.interface_offsets_count)
    }

    fn interface_offsets_displacement(&self) -> Option<i64> {
        self.runtime_layout
            .as_ref()
            .and_then(|layout| layout.interface_dispatch)
            .map(|d| d.interface_offsets)
    }

    fn vtable_displacement(&self) -> Option<i64> {
        self.runtime_layout
            .as_ref()
            .and_then(|layout| layout.interface_dispatch)
            .map(|d| d.vtable)
    }

    fn class_stack_slot_size_displacement(&self) -> Option<i64> {
        self.runtime_layout
            .as_ref()
            .and_then(|layout| layout.stack_slot_size)
    }

    fn class_instance_size_displacement(&self) -> Option<i64> {
        self.runtime_layout
            .as_ref()
            .and_then(|layout| layout.instance_size)
    }

    fn class_fields_displacement(&self) -> Option<i64> {
        self.runtime_layout
            .as_ref()
            .and_then(|layout| layout.class_fields)
    }

    fn class_parent_displacement(&self) -> Option<i64> {
        self.runtime_layout
            .as_ref()
            .and_then(|layout| layout.class_parent)
    }

    fn class_name_displacement(&self) -> Option<i64> {
        self.runtime_layout
            .as_ref()
            .and_then(|layout| layout.class_name)
    }

    fn class_namespace_displacement(&self) -> Option<i64> {
        self.runtime_layout
            .as_ref()
            .and_then(|layout| layout.class_namespace)
    }

    fn class_element_class_displacement(&self) -> Option<i64> {
        self.runtime_layout
            .as_ref()
            .and_then(|layout| layout.class_element_class)
    }

    fn class_element_size_displacement(&self) -> Option<i64> {
        self.runtime_layout
            .as_ref()
            .and_then(|layout| layout.class_element_size)
    }

    fn type_hierarchy_displacement(&self) -> Option<i64> {
        self.runtime_layout
            .as_ref()
            .and_then(|layout| layout.type_hierarchy)
    }

    fn type_hierarchy_depth_displacement(&self) -> Option<i64> {
        self.runtime_layout
            .as_ref()
            .and_then(|layout| layout.type_hierarchy_depth)
    }

    fn pointer_size(&self) -> Option<i64> {
        self.runtime_layout
            .as_ref()
            .map(|layout| layout.pointer_size)
    }

    fn defaults_string_class_displacement(&self) -> Option<i64> {
        self.runtime_layout
            .as_ref()
            .and_then(|layout| layout.defaults_string_class)
    }

    fn defaults_class_at(&self, offset: i64) -> Option<TypeKey> {
        self.runtime_layout
            .as_ref()
            .and_then(|layout| layout.defaults_classes.as_ref())
            .and_then(|classes| classes.get(&offset).cloned())
    }

    fn cast_class_displacement(&self) -> Option<i64> {
        self.runtime_layout
            .as_ref()
            .and_then(|layout| layout.cast_class)
    }

    fn method_info_klass_displacement(&self) -> Option<i64> {
        self.runtime_layout
            .as_ref()
            .and_then(|layout| layout.method_info_klass)
    }

    fn class_rgctx_data_displacement(&self) -> Option<i64> {
        self.runtime_layout
            .as_ref()
            .and_then(|layout| layout.class_rgctx_data)
    }

    fn method_info_rgctx_data_displacement(&self) -> Option<i64> {
        self.runtime_layout
            .as_ref()
            .and_then(|layout| layout.method_info_rgctx_data)
    }

    fn method_info_method_pointer_displacement(&self) -> Option<i64> {
        self.runtime_layout
            .as_ref()
            .and_then(|layout| layout.method_info_invoke.as_ref())
            .map(|invoke| invoke.method_pointer)
    }

    fn method_info_invoker_method_displacement(&self) -> Option<i64> {
        self.runtime_layout
            .as_ref()
            .and_then(|layout| layout.method_info_invoke.as_ref())
            .map(|invoke| invoke.invoker_method)
    }

    fn method_info_virtual_method_pointer_displacement(&self) -> Option<i64> {
        self.runtime_layout
            .as_ref()
            .and_then(|layout| layout.method_info_invoke.as_ref())
            .and_then(|invoke| invoke.virtual_method_pointer)
    }

    fn method_info_invoker_has_return_pointer(&self) -> Option<bool> {
        self.runtime_layout
            .as_ref()
            .and_then(|layout| layout.method_info_invoke.as_ref())
            .map(|invoke| invoke.has_return_pointer())
    }

    fn field_info_size(&self) -> Option<i64> {
        self.runtime_layout
            .as_ref()
            .and_then(|layout| layout.field_info_size)
    }

    fn field_info_offset_displacement(&self) -> Option<i64> {
        self.runtime_layout
            .as_ref()
            .and_then(|layout| layout.field_info_offset)
    }

    fn field_info_parent_displacement(&self) -> Option<i64> {
        self.runtime_layout
            .as_ref()
            .and_then(|layout| layout.field_info_parent)
    }

    fn class_byval_arg_displacement(&self) -> Option<i64> {
        self.runtime_layout
            .as_ref()
            .and_then(|layout| layout.byval_arg)
    }

    fn type_valuetype_displacement(&self) -> Option<i64> {
        self.runtime_layout
            .as_ref()
            .and_then(|layout| layout.type_valuetype)
    }

    fn delegate_target_displacement(&self) -> Option<i64> {
        self.runtime_layout
            .as_ref()
            .and_then(|layout| layout.delegate_invoke.as_ref())
            .and_then(|invoke| invoke.target)
    }

    fn object_header_size(&self) -> Option<i64> {
        self.runtime_layout
            .as_ref()
            .and_then(|layout| layout.object_header_size)
    }

    fn find_static_field(&self, owner: &TypeKey, offset: i64) -> Option<InstanceFieldBinding> {
        self.find_static_field_full(owner, offset, None)
    }

    fn find_static_field_ctx(
        &self,
        owner: &TypeKey,
        offset: i64,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<InstanceFieldBinding> {
        self.find_static_field_full(owner, offset, context_declaring_type)
    }

    fn static_field_offset(&self, field: &FieldKey) -> Option<i64> {
        self.static_field_offset_full(field)
    }

    fn complete_static_fields(&self, owner: &TypeKey) -> Option<Arc<[ValueTypeField]>> {
        self.complete_static_fields_full(owner)
    }

    fn find_thread_static_field(
        &self,
        owner: &TypeKey,
        offset: i64,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<InstanceFieldBinding> {
        self.find_thread_static_field_full(owner, offset, context_declaring_type)
    }

    fn has_thread_static_fields(
        &self,
        owner: &TypeKey,
        context_declaring_type: Option<&TypeKey>,
    ) -> bool {
        self.has_thread_static_fields_full(owner, context_declaring_type)
    }

    fn find_adjacent_static_field(
        &self,
        owner: &TypeKey,
        field_name: &str,
        delta: i32,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<InstanceFieldBinding> {
        self.find_adjacent_static_field_impl(owner, field_name, delta, context_declaring_type)
    }
}

impl FactDbSemanticAdapters {
    /// C# `FindStaticField`（FactDbSemanticAdapters.cs 2567–2631）。
    fn find_static_field_full(
        &self,
        owner: &TypeKey,
        offset: i64,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<InstanceFieldBinding> {
        let mut types = self.types_matching(owner, context_declaring_type);
        if types.is_empty() && !owner.assembly.is_empty() {
            let mut bare = owner.clone();
            bare.assembly = Arc::from("");
            types = self.types_matching(&bare, context_declaring_type);
        }
        if types.len() != 1 && context_declaring_type.is_some() {
            let unconstrained = self.types_matching(owner, None);
            if !unconstrained.is_empty() {
                types = unconstrained;
            }
        }
        if types.len() == 1 {
            return self.on_instance(
                self.bind_static_field(
                    &types[0].value,
                    offset,
                    Some(owner),
                    context_declaring_type,
                ),
                owner,
            );
        }
        if types.is_empty() {
            let mut named = self.types_named_like(owner);
            if let Some(context) = context_declaring_type
                && !context.assembly.is_empty()
            {
                let same_assembly: Vec<ProvenFact<TypeDefinition>> = named
                    .iter()
                    .filter(|fact| {
                        Self::assembly_compatible(&fact.value.assembly_name, &context.assembly)
                    })
                    .cloned()
                    .collect();
                if same_assembly.len() == 1 {
                    return self.bind_static_field(
                        &same_assembly[0].value,
                        offset,
                        None,
                        context_declaring_type,
                    );
                }
                if same_assembly.len() > 1 {
                    named = same_assembly;
                }
            }
            let definitions: Vec<TypeDefinition> =
                named.into_iter().map(|fact| fact.value).collect();
            return self.unique_static_field_at_offset(&definitions, offset);
        }
        let definitions: Vec<TypeDefinition> =
            types.into_iter().map(|fact| fact.value).collect();
        self.unique_static_field_at_offset(&definitions, offset)
    }

    /// C# `OnInstance`（2640–2653）。
    fn on_instance(
        &self,
        binding: Option<InstanceFieldBinding>,
        owner: &TypeKey,
    ) -> Option<InstanceFieldBinding> {
        let binding = binding?;
        if !owner.is_constructed()
            || binding.key.declaring_type.is_constructed()
            || !Self::are_closed_layout(owner.arguments())
        {
            return Some(binding);
        }
        Some(InstanceFieldBinding {
            key: FieldKey {
                declaring_type: owner.clone(),
                name: binding.key.name,
                token: binding.key.token,
            },
            ty: substitute_type_parameters(&binding.ty, owner.arguments()),
        })
    }

    /// C# `BindStaticField`（2796–2862）。
    fn bind_static_field(
        &self,
        declaring: &TypeDefinition,
        offset: i64,
        owner: Option<&TypeKey>,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<InstanceFieldBinding> {
        let key = self.declaring_type_key_of(declaring);
        if let Some(owner_key) = owner
            && let Some(layout) =
                self.generic_static_layout(declaring, owner_key, context_declaring_type)
        {
            let mut matched: Option<&GenericLayoutField> = None;
            for field in layout.fields.iter() {
                if field.offset != offset {
                    continue;
                }
                if matched.is_some() {
                    return None;
                }
                matched = Some(field);
            }
            let matched = matched?;
            let declared_type = matched
                .field
                .type_index
                .map(|type_index| self.resolve_type(type_index, &EvidenceSet::empty(), 0))
                .unwrap_or_else(|| matched.ty.clone());
            return Some(InstanceFieldBinding {
                key: FieldKey {
                    declaring_type: key.clone(),
                    name: Arc::from(Self::static_access_name(&matched.field.name, &key)),
                    token: matched.field.token,
                },
                ty: declared_type,
            });
        }
        let mut found: Option<InstanceFieldBinding> = None;
        let end = declaring.fields.start + declaring.fields.count;
        for index in declaring.fields.start..end {
            let Some(fact) = self.field_definition(index) else {
                continue;
            };
            let field = &fact.value;
            let Some(stored) = field.offset else {
                continue;
            };
            if Self::is_thread_local_static_offset(stored)
                || stored as i64 != offset
                || !self.occupies_static_storage(field)
            {
                continue;
            }
            if found.is_some() {
                return None;
            }
            let ty = field
                .type_index
                .map(|type_index| self.resolve_type(type_index, &fact.evidence, 0))
                .unwrap_or_else(|| TypeConstraint::unknown(fact.evidence.clone()));
            found = Some(InstanceFieldBinding {
                key: FieldKey {
                    declaring_type: key.clone(),
                    name: Arc::from(Self::static_access_name(&field.name, &key)),
                    token: field.token,
                },
                ty,
            });
        }
        found
    }

    /// C# `UniqueStaticFieldAtOffset`（2660–2686）。
    fn unique_static_field_at_offset(
        &self,
        types: &[TypeDefinition],
        offset: i64,
    ) -> Option<InstanceFieldBinding> {
        let mut found: Option<InstanceFieldBinding> = None;
        for type_definition in types {
            let Some(binding) = self.bind_static_field(type_definition, offset, None, None) else {
                continue;
            };
            if let Some(existing) = &found {
                if existing.key.name != binding.key.name {
                    return None;
                }
                continue;
            }
            found = Some(binding);
        }
        found
    }

    /// C# `CompleteStaticFields`（2688–2743）。
    fn complete_static_fields_full(&self, owner: &TypeKey) -> Option<Arc<[ValueTypeField]>> {
        let declaring = self.match_unique_type(owner)?;
        let key = self.declaring_type_key_of(&declaring.value);
        if let Some(layout) = self.generic_static_layout(&declaring.value, owner, None) {
            let fields: Vec<ValueTypeField> = layout
                .fields
                .iter()
                .map(|field| {
                    let declared_type = field
                        .field
                        .type_index
                        .map(|type_index| self.resolve_type(type_index, &EvidenceSet::empty(), 0))
                        .unwrap_or_else(|| field.ty.clone());
                    ValueTypeField {
                        key: FieldKey {
                            declaring_type: key.clone(),
                            name: Arc::from(Self::static_access_name(&field.field.name, &key)),
                            token: field.field.token,
                        },
                        offset: field.offset as i32,
                        ty: declared_type,
                    }
                })
                .collect();
            return Some(Arc::from(fields));
        }
        let mut fields: Vec<ValueTypeField> = Vec::new();
        let end = declaring.value.fields.start + declaring.value.fields.count;
        for index in declaring.value.fields.start..end {
            let fact = self.field_definition(index)?;
            let field = &fact.value;
            if !self.occupies_static_storage(field) {
                continue;
            }
            let (Some(stored), Some(type_index)) = (field.offset, field.type_index) else {
                return None;
            };
            if Self::is_thread_local_static_offset(stored) {
                continue;
            }
            fields.push(ValueTypeField {
                key: FieldKey {
                    declaring_type: key.clone(),
                    name: Arc::from(Self::static_access_name(&field.name, &key)),
                    token: field.token,
                },
                offset: stored,
                ty: self.resolve_type(type_index, &fact.evidence, 0),
            });
        }
        Some(Arc::from(fields))
    }

    /// C# `StaticFieldOffset`（2745–2794）。
    fn static_field_offset_full(&self, field: &FieldKey) -> Option<i64> {
        let declaring = self.match_unique_type(&field.declaring_type)?;
        if let Some(layout) =
            self.generic_static_layout(&declaring.value, &field.declaring_type, None)
        {
            let mut found: Option<i64> = None;
            for candidate in layout.fields.iter() {
                let matches = match field.token {
                    Some(token) => candidate.field.token == Some(token),
                    None => candidate.field.name.as_str() == &*field.name,
                };
                if !matches {
                    continue;
                }
                if found.is_some() {
                    return None;
                }
                found = Some(candidate.offset);
            }
            return found;
        }
        let mut found: Option<i64> = None;
        let end = declaring.value.fields.start + declaring.value.fields.count;
        for index in declaring.value.fields.start..end {
            let Some(fact) = self.field_definition(index) else {
                continue;
            };
            let candidate = &fact.value;
            let Some(stored) = candidate.offset else {
                continue;
            };
            if Self::is_thread_local_static_offset(stored)
                || !self.occupies_static_storage(candidate)
            {
                continue;
            }
            let matches = match field.token {
                Some(token) => candidate.token == Some(token),
                None => candidate.name.as_str() == &*field.name,
            };
            if !matches {
                continue;
            }
            if found.is_some() {
                return None;
            }
            found = Some(stored as i64);
        }
        found
    }

    /// C# `FindThreadStaticField`（2864–2953）。
    fn find_thread_static_field_full(
        &self,
        owner: &TypeKey,
        offset: i64,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<InstanceFieldBinding> {
        let mut types = self.types_matching(owner, context_declaring_type);
        if types.is_empty() && !owner.assembly.is_empty() {
            let mut bare = owner.clone();
            bare.assembly = Arc::from("");
            types = self.types_matching(&bare, context_declaring_type);
        }
        if types.len() != 1 && context_declaring_type.is_some() {
            types = self.types_matching(owner, None);
        }
        if types.len() != 1 {
            return None;
        }
        let declaring = types[0].value.clone();
        let key = self.declaring_type_key_of(&declaring);
        let mut found: Option<InstanceFieldBinding> = None;
        let end = declaring.fields.start + declaring.fields.count;
        for index in declaring.fields.start..end {
            let Some(fact) = self.field_definition(index) else {
                continue;
            };
            let field = &fact.value;
            if !self.occupies_static_storage(field) {
                continue;
            }
            let Some(stored) = field.offset else {
                continue;
            };
            if !Self::is_thread_local_static_offset(stored)
                || khymics_frontend::metadata::il2cpp_field_offsets::thread_local_storage_offset(
                    stored,
                ) as i64
                    != offset
            {
                continue;
            }
            if found.is_some() {
                return None;
            }
            let ty = field
                .type_index
                .map(|type_index| self.resolve_type(type_index, &fact.evidence, 0))
                .unwrap_or_else(|| TypeConstraint::unknown(fact.evidence.clone()));
            found = Some(InstanceFieldBinding {
                key: FieldKey {
                    declaring_type: key.clone(),
                    name: Arc::from(Self::static_access_name(&field.name, &key)),
                    token: field.token,
                },
                ty,
            });
        }
        if found.is_some() {
            return found;
        }
        // 泛型定义不写入 fieldOffsets 的 THREAD_LOCAL_STATIC_MASK，按 [ThreadStatic]
        // 特性与自然对齐从 0 起顺序推算偏移。
        if let Some(attributes) = self.custom_attributes() {
            let mut cursor: i64 = 0;
            let args = owner.arguments();
            for index in declaring.fields.start..end {
                let Some(fact) = self.field_definition(index) else {
                    continue;
                };
                let field = &fact.value;
                if !self.occupies_static_storage(field) {
                    continue;
                }
                let Some(token) = field.token else {
                    continue;
                };
                if !attributes.is_thread_static(declaring.index, token) {
                    continue;
                }
                let size_align = field
                    .type_index
                    .and_then(|type_index| self.size_align_of_type(type_index, args, 0, true));
                let size = size_align.as_ref().map(|(size, _, _)| *size).unwrap_or(8);
                let align = size_align
                    .as_ref()
                    .map(|(_, align, _)| *align)
                    .unwrap_or(8)
                    .max(1);
                cursor = (cursor + align - 1) / align * align;
                if cursor == offset {
                    let ty = field
                        .type_index
                        .map(|type_index| self.resolve_type(type_index, &fact.evidence, 0))
                        .unwrap_or_else(|| TypeConstraint::unknown(fact.evidence.clone()));
                    return Some(InstanceFieldBinding {
                        key: FieldKey {
                            declaring_type: key.clone(),
                            name: Arc::from(Self::static_access_name(&field.name, &key)),
                            token: field.token,
                        },
                        ty,
                    });
                }
                cursor += size;
            }
        }
        None
    }

    /// C# `HasThreadStaticFields`（2955–2986）。
    fn has_thread_static_fields_full(
        &self,
        owner: &TypeKey,
        context_declaring_type: Option<&TypeKey>,
    ) -> bool {
        let mut types = self.types_matching(owner, context_declaring_type);
        if types.is_empty() && !owner.assembly.is_empty() {
            let mut bare = owner.clone();
            bare.assembly = Arc::from("");
            types = self.types_matching(&bare, context_declaring_type);
        }
        if types.len() != 1 && context_declaring_type.is_some() {
            types = self.types_matching(owner, None);
        }
        if types.len() != 1 {
            return false;
        }
        let declaring = &types[0].value;
        let attributes = self.custom_attributes();
        let end = declaring.fields.start + declaring.fields.count;
        for index in declaring.fields.start..end {
            let Some(fact) = self.field_definition(index) else {
                continue;
            };
            let field = &fact.value;
            if !self.occupies_static_storage(field) {
                continue;
            }
            if field.offset.is_some_and(|stored| {
                Self::is_thread_local_static_offset(stored)
            }) {
                return true;
            }
            if let Some(token) = field.token
                && attributes
                    .as_ref()
                    .is_some_and(|catalog| catalog.is_thread_static(declaring.index, token))
            {
                return true;
            }
        }
        false
    }

    /// C# `LayoutStaticFields`（3048–3103）。
    fn layout_static_fields(
        &self,
        owner: &TypeKey,
        context_declaring_type: Option<&TypeKey>,
    ) -> Vec<(i32, InstanceFieldBinding)> {
        let mut types = self.types_matching(owner, context_declaring_type);
        if types.is_empty() && !owner.assembly.is_empty() {
            let mut bare = owner.clone();
            bare.assembly = Arc::from("");
            types = self.types_matching(&bare, context_declaring_type);
        }
        if types.len() != 1 && context_declaring_type.is_some() {
            types = self.types_matching(owner, None);
        }
        if types.len() != 1 {
            return Vec::new();
        }
        let declaring = types[0].value.clone();
        let key = self.declaring_type_key_of(&declaring);
        if let Some(layout) = self.generic_static_layout(&declaring, owner, context_declaring_type)
        {
            let mut fields: Vec<(i32, InstanceFieldBinding)> = layout
                .fields
                .iter()
                .map(|field| {
                    (
                        field.offset as i32,
                        InstanceFieldBinding {
                            key: FieldKey {
                                declaring_type: key.clone(),
                                name: Arc::from(Self::static_access_name(&field.field.name, &key)),
                                token: field.field.token,
                            },
                            ty: field.ty.clone(),
                        },
                    )
                })
                .collect();
            fields.sort_by_key(|(offset, _)| *offset);
            return fields;
        }
        let mut fields: Vec<(i32, InstanceFieldBinding)> = Vec::new();
        let end = declaring.fields.start + declaring.fields.count;
        for slot in declaring.fields.start..end {
            let Some(fact) = self.field_definition(slot) else {
                continue;
            };
            let field = &fact.value;
            if !self.occupies_static_storage(field) {
                continue;
            }
            let Some(offset) = field.offset else {
                continue;
            };
            if offset < 0 {
                continue;
            }
            let ty = field
                .type_index
                .map(|type_index| self.resolve_type(type_index, &fact.evidence, 0))
                .unwrap_or_else(|| TypeConstraint::unknown(fact.evidence.clone()));
            fields.push((
                offset,
                InstanceFieldBinding {
                    key: FieldKey {
                        declaring_type: key.clone(),
                        name: Arc::from(Self::static_access_name(&field.name, &key)),
                        token: field.token,
                    },
                    ty,
                },
            ));
        }
        fields.sort_by_key(|(offset, _)| *offset);
        fields
    }

    /// C# `FindAdjacentStaticField`（2988–3046）。
    pub fn find_adjacent_static_field_impl(
        &self,
        owner: &TypeKey,
        field_name: &str,
        delta: i32,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<InstanceFieldBinding> {
        use super::compiler_generated_names::CompilerGeneratedNames;
        use super::instance_offset_fields::InstanceOffsetFields;
        if delta == 0 || field_name.is_empty() {
            return None;
        }
        let fields = self.layout_static_fields(owner, context_declaring_type);
        let index = fields
            .iter()
            .position(|(_, binding)| CompilerGeneratedNames::same(binding.key.name.as_ref(), field_name))?;
        let next = index as i64 + delta as i64;
        if next < 0 || next >= fields.len() as i64 {
            return None;
        }
        let current = &fields[index];
        let adjacent = &fields[next as usize];
        if matches!(current.1.ty, TypeConstraint::Float { width: 32, .. }) {
            return (matches!(adjacent.1.ty, TypeConstraint::Float { width: 32, .. })
                && adjacent.0 as i64
                    == current.0 as i64 + delta as i64 * InstanceOffsetFields::FLOAT32_STRIDE as i64)
                .then(|| adjacent.1.clone());
        }
        if let TypeConstraint::Integer { width: bits, .. } = &current.1.ty {
            let stride = InstanceOffsetFields::integer_byte_stride(*bits);
            return (matches!(
                &adjacent.1.ty,
                TypeConstraint::Integer { width: adjacent_bits, .. } if adjacent_bits == bits
            ) && adjacent.0 as i64 == current.0 as i64 + delta as i64 * stride as i64)
                .then(|| adjacent.1.clone());
        }
        let stride = self.pointer_size();
        if stride <= 0
            || adjacent.0 as i64 != current.0 as i64 + delta as i64 * stride
            || !Self::is_pointer_sized_storage(&current.1.ty)
            || !Self::is_pointer_sized_storage(&adjacent.1.ty)
        {
            return None;
        }
        Some(adjacent.1.clone())
    }

    fn is_pointer_sized_storage(ty: &TypeConstraint) -> bool {
        matches!(
            ty,
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. }
        )
    }
}

impl IUsageAddressLookup for FactDbSemanticAdapters {
    fn find_usage_at(&self, address: u64) -> Option<MetadataUsageBinding> {
        let mut evidence = EvidenceSet::empty();
        let (usage, _) = self.try_resolve_usage_at(address, &mut evidence)?;
        if usage.value.kind == super::fact_db_semantic_adapters_runtime::NATIVE_USAGE_STRING {
            let literal = self.string_literal(usage.value.index)?;
            if !literal.can_rewrite() {
                return None;
            }
            return Some(MetadataUsageBinding::new(
                MetadataUsageKind::StringLiteral,
                literal.value.clone(),
                None,
                None,
                None,
                SemanticConstantValue::Text(literal.value.clone()),
            ));
        }
        let binding =
            super::fact_db_semantic_adapters_runtime::create_usage_binding(self, &usage.value);
        match binding.kind {
            MetadataUsageKind::Type if binding.ty.is_some() => Some(binding),
            MetadataUsageKind::Method if binding.method.is_some() => Some(binding),
            _ => None,
        }
    }
}

impl IValueTypePartLookup for FactDbSemanticAdapters {
    fn find_instance_field_by_layout_index(
        &self,
        owner: &TypeKey,
        index: i32,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<InstanceFieldBinding> {
        // C# `FindInstanceFieldByLayoutIndex`（1994–2018）。
        if index < 0 {
            return None;
        }
        let fields = self.layout_instance_fields(owner, context_declaring_type);
        if (index as usize) < fields.len() {
            return Some(fields[index as usize].1.clone());
        }
        if fields.is_empty() {
            return self.find_declared_instance_field_by_index(
                owner,
                index,
                context_declaring_type,
            );
        }
        None
    }

    fn instance_fields_lookup(&self) -> Option<&(dyn IInstanceFieldLookup + Send + Sync)> {
        Some(self)
    }

    fn operator_declarations_lookup(
        &self,
    ) -> Option<&(dyn super::operator_declarations::IOperatorDeclarationLookup + Send + Sync)>
    {
        Some(self)
    }

    fn method_return_type_lookup(&self) -> Option<&(dyn super::semantic_resolvers::IMethodReturnTypeLookup + Send + Sync)> {
        Some(self)
    }

    fn trivial_constructor_lookup(
        &self,
    ) -> Option<&(dyn super::semantic_resolvers::ITrivialConstructorLookup + Send + Sync)> {
        Some(self)
    }
}

    fn find_wrapping_getter_uncached(
    adapters: &FactDbSemanticAdapters,
    owner: &TypeKey,
    wrapper: &TypeKey,
) -> Option<MethodKey> {
        let fields = adapters.value_type_instance_fields_port(wrapper, None)?;
        if fields.len() != 1 {
            return None;
        }
        let TypeConstraint::ManagedReference { ty: Some(held), .. } = &fields[0].ty else {
            return None;
        };
        if adapters.is_assignable_to(owner, held, None) != Some(true) {
            return None;
        }
        let mut current = adapters.match_unique_type(owner)?;
        let mut seen: rustc_hash::FxHashSet<i32> = rustc_hash::FxHashSet::default();
        while seen.insert(current.value.index) {
            let mut found: Option<MethodKey> = None;
            let start = current.value.methods.start;
            let end = start + current.value.methods.count;
            for index in start..end {
                let Some(method) = adapters.method_definition(index) else {
                    continue;
                };
                let value = &method.value;
                if value.is_static == Some(true)
                    || FactDbSemanticAdapters::method_parameter_count(value) != 0
                    || !value.name.starts_with("get_")
                {
                    continue;
                }
                let Some(return_index) = value.return_type_index else {
                    continue;
                };
                let TypeConstraint::ManagedValue { ty: returned, .. } =
                    adapters.resolve_type(return_index, &method.evidence, 0)
                else {
                    continue;
                };
                if !TypeKey::same_definition(&returned, wrapper) {
                    continue;
                }
                let mut key =
                    MethodKey::new(adapters.declaring_type_key_of(&current.value), value.name.clone());
                if let Some(token) = value.token {
                    key = key.with_token(token);
                }
                if found.as_ref().is_some_and(|existing| *existing != key) {
                    return None;
                }
                found = Some(key);
            }
            if let Some(found) = found {
                return Some(found);
            }
            let Some(parent) = current.value.parent_type_index else {
                return None;
            };
            let Some(fact) = adapters.type_definition(parent) else {
                return None;
            };
            current = fact;
        }
        None
    }

impl IInlinedGetterLookup for FactDbSemanticAdapters {
    fn find_getter(&self, owner: &TypeKey, field_name: &str) -> Option<MethodKey> {
        // C# `FindGetter`（FactDbSemanticAdapters.cs 3108–3143）。
        if field_name.is_empty() || field_name.contains("k__BackingField") {
            return None;
        }
        if self
            .inlined_getters
            .lock()
            .expect("getters poisoned")
            .is_none()
        {
            // 不持锁构建：构建过程可能回头查同一缓存，重入 `std::sync::Mutex` 会死锁。
            let built = self.build_inlined_getters();
            let mut cache = self.inlined_getters.lock().expect("getters poisoned");
            if cache.is_none() {
                *cache = Some(built);
            }
        }
        let cache = self.inlined_getters.lock().expect("getters poisoned");
        let map = cache.as_ref()?;
        // 泛型实例（List<T>.Enumerator<ItemTileSlot>）的 getter 在泛型定义上：按定义找。
        let matched = self.match_unique_type(owner).or_else(|| {
            if PrintedGenericTypeKeys::looks_generic(owner) {
                self.try_parse_printed_generic_definition(owner)
            } else {
                None
            }
        });
        if let Some(definition) = matched {
            return map
                .get(&definition.value.index)
                .and_then(|by_name| by_name.get(field_name))
                .cloned();
        }
        // 嵌套类型的短名（Enumerator）不唯一：在同名类型里找"有这个字段且有配对 getter"的那一个，唯一才认。
        let mut found: Option<MethodKey> = None;
        for candidate in self.types_named_like(owner) {
            let Some(getter) = map
                .get(&candidate.value.index)
                .and_then(|by_name| by_name.get(field_name))
            else {
                continue;
            };
            if found.as_ref().is_some_and(|existing| existing != getter) {
                return None;
            }
            found = Some(getter.clone());
        }
        found
    }

    fn find_setter(&self, owner: &TypeKey, field_name: &str) -> Option<MethodKey> {
        // C# `FindSetter`（3201–3218）。
        if field_name.is_empty() || field_name.contains("k__BackingField") {
            return None;
        }
        if self
            .inlined_setters
            .lock()
            .expect("setters poisoned")
            .is_none()
        {
            // 不持锁构建：同 `find_getter`。
            let built = self.build_inlined_setters();
            let mut cache = self.inlined_setters.lock().expect("setters poisoned");
            if cache.is_none() {
                *cache = Some(built);
            }
        }
        let cache = self.inlined_setters.lock().expect("setters poisoned");
        let map = cache.as_ref()?;
        let definition = self.match_unique_type(owner)?;
        map.get(&definition.value.index)
            .and_then(|by_name| by_name.get(field_name))
            .cloned()
    }

    fn find_wrapping_getter(&self, owner: &TypeKey, wrapper: &TypeKey) -> Option<MethodKey> {
        // C# `FindWrappingGetter`（3146–3199）。
        let cache_key = (owner.clone(), wrapper.clone());
        if let Some(known) = self
            .wrapping_getters
            .lock()
            .expect("wrapping_getters poisoned")
            .get(&cache_key)
            .cloned()
        {
            return known;
        }
        let computed = find_wrapping_getter_uncached(self, owner, wrapper);
        self.wrapping_getters
            .lock()
            .expect("wrapping_getters poisoned")
            .insert(cache_key, computed.clone());
        computed
    }


}

impl IDeclaredFieldAccessibility for FactDbSemanticAdapters {
    fn field_access_mask(&self, owner: &TypeKey, field_name: &str) -> Option<i32> {
        // C# `FieldAccessMask`（3220–3239）。
        if field_name.is_empty() {
            return None;
        }
        let definition = self.match_unique_type(owner)?;
        let end = definition.value.fields.start + definition.value.fields.count;
        for index in definition.value.fields.start..end {
            if let Some(candidate) = self.field_definition(index)
                && candidate.value.name == field_name
            {
                return self.field_access(&candidate.value);
            }
        }
        None
    }
}

impl IInitOnlyFieldLookup for FactDbSemanticAdapters {
    fn is_init_only(&self, field: &FieldKey) -> Option<bool> {
        let definition = match field.token {
            Some(token) => self.field_definition_by_token(&field.declaring_type.assembly, token),
            None => None,
        }
        .or_else(|| {
            let owner = self.match_unique_type(&field.declaring_type)?;
            let mut found = None;
            let mut index = owner.value.fields.start;
            let end = owner.value.fields.start + owner.value.fields.count;
            while index < end {
                if let Some(candidate) = self.field_definition(index)
                    && candidate.value.name == field.name.as_ref()
                {
                    found = Some(candidate.value);
                    break;
                }
                index += 1;
            }
            found
        })?;
        let type_index = definition.type_index?;
        if definition.name != field.name.as_ref() {
            return None;
        }
        let model = self.type_model(type_index)?;
        Some(model.value.attributes & FIELD_ATTRIBUTE_INIT_ONLY != 0)
    }

    /// C# `IsInitOnlyRange`（FactDbSemanticAdapters.cs 3282–3331 行）。
    fn is_init_only_range(&self, owner: &TypeKey, offset: i64, width: i32) -> Option<bool> {
        if width <= 0
            || !owner.generic_arguments.is_empty()
            || self.is_value_type(owner, None) == Some(true)
        {
            return None;
        }
        let type_def = self.match_unique_type(owner)?;
        if type_def.value.name.contains('`') {
            return None;
        }
        let mut overlaps = 0;
        for link in self.type_chain_indices_layout(type_def.value.index) {
            let Some(declaring) = self.type_definition(link) else {
                continue;
            };
            let start = declaring.value.fields.start;
            let end = start + declaring.value.fields.count;
            for index in start..end {
                let Some(field) = self.field_definition(index) else {
                    continue;
                };
                if self.is_static_field(&field.value) {
                    continue;
                }
                let Some(stored) = field.value.offset else {
                    continue;
                };
                if stored < 0 {
                    continue;
                }
                let Some(size) = self.field_stored_width(&field.value) else {
                    continue;
                };
                if size <= 0 {
                    continue;
                }
                let start_offset = self.effective_instance_offset(&declaring.value, &field.value);
                if start_offset >= offset + width as i64 || start_offset + size as i64 <= offset {
                    continue;
                }
                let Some(type_index) = field.value.type_index else {
                    return Some(false);
                };
                let Some(model) = self.type_model(type_index) else {
                    return Some(false);
                };
                if model.value.attributes & FIELD_ATTRIBUTE_INIT_ONLY == 0 {
                    return Some(false);
                }
                overlaps += 1;
            }
        }
        (overlaps > 0).then_some(true)
    }
}

impl super::semantic_resolvers::IMethodReturnTypeLookup for FactDbSemanticAdapters {
    fn method_is_static(&self, method: &MethodKey) -> Option<bool> {
        self.find_method(method)
            .filter(|found| found.can_rewrite())
            .and_then(|found| found.value.is_static)
    }

    fn method_return_type(&self, method: &MethodKey) -> Option<TypeConstraint> {
        let found = self.method_return_type_impl(method, false);
        found
    }

    fn method_return_type_in_scope(&self, method: &MethodKey) -> Option<TypeConstraint> {
        let found = self.method_return_type_impl(method, true);
        found
    }

    fn closed_supertype(&self, ty: &TypeKey, definition: &TypeKey) -> Option<TypeKey> {
        let closed = PrintedGenericTypeKeys::normalize(ty.clone());
        let supertypes = self.supertypes_of_key(&closed)?;
        let mut found: Option<TypeKey> = None;
        for super_type in supertypes {
            if !super_type.is_constructed() || !TypeKey::same_definition(&super_type, definition) {
                continue;
            }
            if let Some(seen) = &found
                && *seen != super_type
            {
                return None;
            }
            found = Some(super_type);
        }
        found
    }

    fn method_return_type_definition(&self, method: &MethodKey) -> Option<TypeKey> {
        let found = self
            .find_method(method)
            .filter(|found| found.can_rewrite())?;
        let return_index = found.value.return_type_index?;
        let model = self.type_model(return_index)?;
        let definition = if model.value.kind == 0x15 {
            model
                .value
                .generic_definition_index
                .or(model.value.type_definition_index)
        } else {
            model.value.type_definition_index
        }?;
        self.type_key_for(definition)
    }

    fn return_type_varies_with_instance(&self, method: &MethodKey) -> bool {
        self.find_method(method)
            .filter(|found| found.can_rewrite())
            .and_then(|found| found.value.return_type_index)
            .is_some_and(|return_index| self.mentions_type_parameter_at(return_index))
    }

    fn fixed_return_type(&self, method: &MethodKey) -> Option<TypeConstraint> {
        let found = self
            .find_method(method)
            .filter(|found| found.can_rewrite())?;
        let return_index = found.value.return_type_index?;
        let model = self.type_model(return_index)?;
        if self.mentions_type_parameter_at(return_index) {
            return None;
        }
        Some(self.resolve_type(return_index, &model.evidence.union(&found.evidence), 0))
    }

    fn method_parameter_types(&self, method: &MethodKey) -> Option<Arc<[TypeConstraint]>> {
        let found = self.method_parameter_types_impl(method, false);
        found
    }

    fn method_parameter_types_in_scope(
        &self,
        method: &MethodKey,
    ) -> Option<Arc<[TypeConstraint]>> {
        let found = self.method_parameter_types_impl(method, true);
        found
    }
}

/// C# `InSignaturePosition`（GenericLayout.cs 1698–1701）：签名位上的 BYREF
/// （非 BYREF 类型模型本身）把被引用类型包成地址。
fn in_signature_position(ty: TypeConstraint, position: &TypeModel) -> TypeConstraint {
    if position.kind != 0x10 && position.by_ref {
        let evidence = ty.evidence().clone();
        wrap_by_ref(ty, position.attributes, &evidence)
    } else {
        ty
    }
}

impl FactDbSemanticAdapters {
    /// C# `MethodReturnType` / `MethodReturnTypeInScope`（GenericLayout.cs 1681–1709）。
    fn method_return_type_impl(
        &self,
        method: &MethodKey,
        parameters_in_scope: bool,
    ) -> Option<TypeConstraint> {
        let cache_key = (method.clone(), parameters_in_scope);
        if let Some(known) = self
            .method_return_types
            .lock()
            .expect("method_return_types poisoned")
            .get(&cache_key)
            .cloned()
        {
            return known;
        }
        let computed = self.method_return_type_uncached(method, parameters_in_scope);
        self.method_return_types
            .lock()
            .expect("method_return_types poisoned")
            .insert(cache_key, computed.clone());
        computed
    }

    fn method_return_type_uncached(
        &self,
        method: &MethodKey,
        parameters_in_scope: bool,
    ) -> Option<TypeConstraint> {
        let found = self
            .find_method(method)
            .filter(|found| found.can_rewrite())?;
        let return_index = found.value.return_type_index?;
        let model = self.type_model(return_index)?;
        let evidence = model.evidence.union(&found.evidence);
        let substituted = self.substituted_type(
            return_index,
            &model.value,
            method,
            &evidence,
            parameters_in_scope,
        )?;
        Some(in_signature_position(substituted, &model.value))
    }

    /// C# `ParameterTypes`（GenericLayout.cs 1749–1777）。
    fn method_parameter_types_impl(
        &self,
        method: &MethodKey,
        parameters_in_scope: bool,
    ) -> Option<Arc<[TypeConstraint]>> {
        let cache_key = (method.clone(), parameters_in_scope);
        if let Some(known) = self
            .method_parameter_types
            .lock()
            .expect("method_parameter_types poisoned")
            .get(&cache_key)
            .cloned()
        {
            return known;
        }
        let computed = self.method_parameter_types_uncached(method, parameters_in_scope);
        self.method_parameter_types
            .lock()
            .expect("method_parameter_types poisoned")
            .insert(cache_key, computed.clone());
        computed
    }

    fn method_parameter_types_uncached(
        &self,
        method: &MethodKey,
        parameters_in_scope: bool,
    ) -> Option<Arc<[TypeConstraint]>> {
        let found = self
            .find_method(method)
            .filter(|found| found.can_rewrite())?;
        if found.value.parameter_type_indices.is_empty() && found.value.parameters.count > 0 {
            return None;
        }
        let mut parameters: Vec<TypeConstraint> =
            Vec::with_capacity(found.value.parameter_type_indices.len());
        for index in found.value.parameter_type_indices.iter() {
            let model = self.type_model(*index)?;
            let evidence = model.evidence.union(&found.evidence);
            let substituted = self.substituted_type(
                *index,
                &model.value,
                method,
                &evidence,
                parameters_in_scope,
            )?;
            parameters.push(in_signature_position(substituted, &model.value));
        }
        Some(Arc::from(parameters))
    }
}

impl super::semantic_resolvers::IConstructorSignatureLookup for FactDbSemanticAdapters {
    /// C# `ConstructorParameterTypes`（FactDbSemanticAdapters.cs 3335–3365）。
    fn constructor_parameter_types(
        &self,
        owner: &TypeKey,
        argument_count: i32,
    ) -> Option<Arc<[TypeConstraint]>> {
        if argument_count < 0 {
            return None;
        }
        let mut types = self.types_matching(owner, None);
        if types.is_empty() && !owner.assembly.is_empty() {
            let mut bare = owner.clone();
            bare.assembly = Arc::from("");
            types = self.types_matching(&bare, None);
        }
        let mut found: Option<Arc<[TypeConstraint]>> = None;
        for type_fact in types {
            let Some(bound) = self.bind_constructor_parameters(&type_fact.value, argument_count)
            else {
                continue;
            };
            if found.is_some() {
                return None;
            }
            found = Some(bound);
        }
        found
    }

    /// C# `HasInstanceConstructor`（3369–3398）。
    fn has_instance_constructor(&self, owner: &TypeKey, argument_count: i32) -> Option<bool> {
        let mut types = self.types_matching(owner, None);
        if types.is_empty() && !owner.assembly.is_empty() {
            let mut bare = owner.clone();
            bare.assembly = Arc::from("");
            types = self.types_matching(&bare, None);
        }
        if types.len() != 1 {
            return None;
        }
        let declaring = &types[0].value;
        let mut index = declaring.methods.start;
        let end = declaring.methods.start + declaring.methods.count;
        while index < end {
            if let Some(method) = self.method_definition(index)
                && method.value.name == ".ctor"
                && method.value.is_static != Some(true)
            {
                let indices = &method.value.parameter_type_indices;
                let count = if !indices.is_empty() {
                    indices.len() as i32
                } else {
                    method.value.parameters.count.max(0)
                };
                if count == argument_count {
                    return Some(true);
                }
            }
            index += 1;
        }
        Some(false)
    }
}

impl IFieldInitializerData for FactDbSemanticAdapters {
    fn try_get(&self, field_ref_index: i32, byte_count: i32) -> Option<Vec<u8>> {
        self.field_rva
            .as_ref()
            .and_then(|table| table.try_get(field_ref_index, byte_count))
    }

    fn try_ref(&self, field_ref_index: i32) -> Option<(i32, i32)> {
        self.field_rva
            .as_ref()
            .and_then(|table| table.try_ref(field_ref_index))
    }
}

/// C# `IGenericConstraintLookup` / `IEmptyMethodLookup` / `IDelegateTypeLookup`
/// 有无 Rust trait 由 lead 在 `semantic_resolvers.rs` 定版后补齐；
/// 本类的对应实现先以固有方法形式放在各 sibling 文件（见报告）。
pub fn unused_marker(_method: &SemanticMethod) {}

/// C# `ManagedTypeOf`：约束里直接就是的托管类型键。
pub(crate) fn managed_type_of(ty: &TypeConstraint) -> Option<TypeKey> {
    match ty {
        TypeConstraint::ManagedReference { ty, .. } => ty.clone(),
        TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
        TypeConstraint::ManagedByRef { ty, .. } => ty.clone(),
        TypeConstraint::Enum { ty, .. } => Some(ty.clone()),
        _ => None,
    }
}

fn direction_from(attributes: i32) -> ByRefDirection {
    let incoming = attributes & 0x0001 != 0;
    let outgoing = attributes & 0x0002 != 0;
    if outgoing && !incoming {
        ByRefDirection::Out
    } else if incoming && !outgoing {
        ByRefDirection::In
    } else {
        ByRefDirection::Ref
    }
}

/// C# `WrapByRef`。
pub(crate) fn wrap_by_ref(
    inner: TypeConstraint,
    attributes: i32,
    proof: &EvidenceSet,
) -> TypeConstraint {
    if matches!(inner, TypeConstraint::ManagedByRef { .. }) {
        return inner;
    }
    let erased = matches!(&inner, TypeConstraint::ManagedReference { ty: None, .. });
    TypeConstraint::ManagedByRef {
        ty: managed_type_of(&inner).or_else(|| ManagedArrayType::key_of(&inner)),
        evidence: proof.clone(),
        direction: direction_from(attributes),
        erased_reference: erased,
    }
}

fn positional_parameter_index(key: &TypeKey) -> Option<i32> {
    if !key.assembly.is_empty() || !key.namespace.is_empty() {
        return None;
    }
    let name = &key.name;
    if name.as_ref() == "T" || name.as_ref() == "TM" {
        return Some(0);
    }
    let rest = name.strip_prefix('T')?;
    let rest = rest.strip_prefix('M').unwrap_or(rest);
    rest.parse::<i32>()
        .ok()
        .map(|n| n + 1)
        .filter(|_| !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()))
}

fn substitute_key(key: &TypeKey, arguments: &[TypeKey]) -> TypeKey {
    if let Some(slot) = positional_parameter_index(key)
        && arguments.get(slot as usize).is_some()
    {
        return arguments[slot as usize].clone();
    }
    let mut out = key.clone();
    if !key.generic_arguments.is_empty() {
        out.generic_arguments = Arc::from(
            key.generic_arguments
                .iter()
                .map(|a| substitute_key(a, arguments))
                .collect::<Vec<_>>(),
        );
    }
    out
}

/// C# `SubstituteTypeParameters`（键层）：裸形参键按位置换成实参键，泛型实参递归。
pub(crate) fn substitute_type_parameters(
    ty: &TypeConstraint,
    arguments: &[TypeKey],
) -> TypeConstraint {
    match ty {
        TypeConstraint::ManagedReference {
            ty: Some(k),
            evidence,
        } => TypeConstraint::ManagedReference {
            ty: Some(substitute_key(k, arguments)),
            evidence: evidence.clone(),
        },
        TypeConstraint::ManagedValue { ty: k, evidence } => TypeConstraint::ManagedValue {
            ty: substitute_key(k, arguments),
            evidence: evidence.clone(),
        },
        TypeConstraint::ManagedByRef {
            ty,
            evidence,
            direction,
            erased_reference,
        } => TypeConstraint::ManagedByRef {
            ty: ty.as_ref().map(|k| substitute_key(k, arguments)),
            evidence: evidence.clone(),
            direction: *direction,
            erased_reference: *erased_reference,
        },
        TypeConstraint::Enum {
            ty: k,
            underlying,
            evidence,
        } => TypeConstraint::Enum {
            ty: substitute_key(k, arguments),
            underlying: Box::new(substitute_type_parameters(underlying, arguments)),
            evidence: evidence.clone(),
        },
        _ => ty.clone(),
    }
}

// ---- trait-body helpers (C# TryAttribute* / CandidateSlots / getters cache) ----

pub(crate) fn attribute_int(operation: &SsaOperation, key: &str) -> Option<i64> {
    let text = operation.attributes.as_ref()?.get(key)?;
    parse_address_text(text)
}

/// C# `AddressInput`：取 `addressInput` 属性下标指向的输入值（缺省 0）。
pub(crate) fn address_input_of(operation: &SsaOperation) -> Option<SsaValueId> {
    let index = attribute_int(operation, "addressInput").unwrap_or(0);
    usize::try_from(index)
        .ok()
        .and_then(|i| operation.inputs.get(i).copied())
}

pub(crate) fn try_attribute_address(operation: &SsaOperation) -> Option<u64> {
    let text = operation.attributes.as_ref()?.get("target")?;
    parse_address_text(text)
        .filter(|v| *v >= 0)
        .map(|v| v as u64)
}

fn parse_address_text(text: &str) -> Option<i64> {
    let text = text.trim();
    if let Some(hex) = text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")) {
        i64::from_str_radix(hex, 16).ok()
    } else {
        text.parse::<i64>().ok()
    }
}

pub(crate) fn candidate_slots(method: &SsaMethod, operation: &SsaOperation) -> Vec<u64> {
    let displacement = attribute_int(operation, "displacement").unwrap_or(0);
    let mut slots: Vec<u64> = Vec::new();
    for input in operation.inputs.iter() {
        let Some(value) = method.values.get(input) else {
            continue;
        };
        let Some(constant) = value.constant else {
            continue;
        };
        if displacement != 0 {
            slots.push((constant as i64 + displacement) as u64);
        } else if constant != 0 {
            slots.push(constant);
        }
    }
    slots
}

fn stored_width_of(ty: &TypeConstraint, adapters: &FactDbSemanticAdapters) -> i32 {
    match ty {
        TypeConstraint::Integer { width, .. } => (*width / 8).max(0),
        TypeConstraint::Float { width, .. } => (*width / 8).max(0),
        TypeConstraint::ManagedReference { .. }
        | TypeConstraint::ManagedByRef { .. }
        | TypeConstraint::NativePointer { .. }
        | TypeConstraint::FunctionPointer { .. } => 8,
        TypeConstraint::ManagedValue { ty: key, .. } => {
            adapters.unboxed_instance_size_of(key).unwrap_or(0)
        }
        TypeConstraint::Enum { underlying, .. } => stored_width_of(underlying, adapters),
        _ => 0,
    }
}

impl FactDbSemanticAdapters {
    pub(crate) fn try_resolve_usage_at(
        &self,
        slot: u64,
        evidence: &mut EvidenceSet,
    ) -> Option<(
        ProvenFact<super::fact_db_semantic_adapters_runtime::UsageFact>,
        bool,
    )> {
        if let Some(found) = self.facts.metadata_usages().get(&slot).cloned() {
            return Some((found, false));
        }
        let target = self.got_target(slot)?;
        let found = self.facts.metadata_usages().get(&target).cloned()?;
        let _ = evidence;
        Some((found, true))
    }

    pub(crate) fn slot_behind_address(
        &self,
        method: &SsaMethod,
        operation: &SsaOperation,
        evidence: &mut EvidenceSet,
    ) -> Option<ProvenFact<super::fact_db_semantic_adapters_runtime::UsageFact>> {
        if operation.opcode != MachineOpcode::Load
            || attribute_int(operation, "displacement") != Some(0)
        {
            return None;
        }
        let address_index = attribute_int(operation, "addressInput").unwrap_or(0);
        let address = usize::try_from(address_index)
            .ok()
            .and_then(|i| operation.inputs.get(i).copied())?;
        self.usage_produced_by(
            method,
            address,
            evidence,
            &mut rustc_hash::FxHashSet::default(),
        )
    }

    /// C# `MethodsAtAddress`（7669–7695）：同址全部方法定义（含泛型共享实例组）。
    pub(crate) fn methods_at_address(&self, target: u64) -> Vec<ProvenFact<MethodDefinition>> {
        self.ensure_methods_by_address_caches();
        if let Some(found) = self
            .methods_by_address_cache
            .lock()
            .expect("methods cache poisoned")
            .as_ref()
            .and_then(|map| map.get(&target).cloned())
        {
            return vec![found];
        }
        self.methods_by_address_multi_cache
            .lock()
            .expect("methods cache poisoned")
            .as_ref()
            .and_then(|map| map.get(&target).cloned())
            .unwrap_or_default()
    }

    pub fn field_definition_by_token(&self, assembly: &str, token: u32) -> Option<FieldDefinition> {
        if assembly.is_empty() || token == 0 {
            return None;
        }
        let count = self.facts.fields().len();
        {
            let guard = self
                .fields_by_token_and_image
                .lock()
                .expect("fields_by_token_and_image poisoned");
            if let Some((version, map)) = guard.as_ref()
                && *version == count
            {
                return map
                    .get(assembly)
                    .and_then(|by_token| by_token.get(&token))
                    .cloned();
            }
        }
        // C# `_fieldsByTokenAndImage`：按 (程序集, token) 分组，只收组内唯一的字段。
        let mut counts: rustc_hash::FxHashMap<(String, u32), usize> =
            rustc_hash::FxHashMap::default();
        let mut entries: rustc_hash::FxHashMap<(String, u32), FieldDefinition> =
            rustc_hash::FxHashMap::default();
        for candidate in self.facts.fields().values() {
            let Some(own_token) = candidate.value.token else {
                continue;
            };
            if own_token == 0 {
                continue;
            }
            let owner_assembly = self
                .type_key_for(candidate.value.declaring_type_index)
                .map(|k| k.assembly.to_string())
                .unwrap_or_default();
            let key = (owner_assembly, own_token);
            *counts.entry(key.clone()).or_default() += 1;
            entries.entry(key).or_insert_with(|| candidate.value.clone());
        }
        let mut unique: rustc_hash::FxHashMap<String, rustc_hash::FxHashMap<u32, FieldDefinition>> =
            rustc_hash::FxHashMap::default();
        for (key, field) in entries {
            if counts.get(&key) == Some(&1) {
                unique.entry(key.0).or_default().insert(key.1, field);
            }
        }
        let result = unique
            .get(assembly)
            .and_then(|by_token| by_token.get(&token))
            .cloned();
        *self
            .fields_by_token_and_image
            .lock()
            .expect("fields_by_token_and_image poisoned") = Some((count, Arc::new(unique)));
        result
    }

    /// C# `FieldMetadataTypeKind`（FactDbSemanticAdapters.cs:3245–3266）：字段的
    /// `Il2CppType.Kind` 原值（如 `0x0A`=I8/`long`、`0x18`=I/`nint`），用来区分
    /// 在 IR 中同降为 64 位整数的 `long` 与 `IntPtr`。
    pub fn field_metadata_type_kind(&self, owner: &TypeKey, field_name: &str) -> Option<u8> {
        if field_name.is_empty() {
            return None;
        }
        let definition = self.match_unique_type(owner)?;
        let definition = &definition.value;
        let start = definition.fields.start.max(0);
        let end = definition
            .fields
            .start
            .saturating_add(definition.fields.count)
            .min(self.facts.fields().len() as i32);
        let mut index = start;
        while index < end {
            if let Some(field) = self.facts.fields().get(&index)
                && field.value.name == field_name
                && let Some(type_index) = field.value.type_index
                && let Some(model) = self.facts.type_models().get(&type_index)
            {
                return Some(model.value.kind);
            }
            index += 1;
        }
        None
    }

    /// 按名字取字段的声明类型（实例与静态都算）：`CSharpCoercion.FieldType` 的静态字段面
    /// （`find_instance_field_by_name` 跳过静态字段，自动属性的静态后备字段查不到）。
    pub fn field_type_by_name(&self, owner: &TypeKey, field_name: &str) -> Option<TypeConstraint> {
        if field_name.is_empty() {
            return None;
        }
        let queried = self.match_unique_type(owner)?;
        let definition = &queried.value;
        let start = definition.fields.start.max(0);
        let end = definition
            .fields
            .start
            .saturating_add(definition.fields.count)
            .min(self.facts.fields().len() as i32);
        let mut found: Option<TypeConstraint> = None;
        let mut index = start;
        while index < end {
            if let Some(field) = self.facts.fields().get(&index)
                && field.value.name == field_name
                && let Some(type_index) = field.value.type_index
            {
                if found.is_some() {
                    return None;
                }
                found = Some(self.resolve_type(type_index, &field.evidence, 0));
            }
            index += 1;
        }
        let ty = found?;
        // Generic definition field (KeyValuePair<TKey, TValue>.Key): close the
        // field type with the queried type's arguments so `TKey` becomes `string`.
        let binding = InstanceFieldBinding {
            key: FieldKey {
                declaring_type: owner.clone(),
                name: Arc::from(field_name),
                token: None,
            },
            ty,
        };
        Some(self.close_generic_field(binding, definition, definition, owner).ty)
    }

    /// C# `HasAnyUserConversionOperator`（FactDbSemanticAdapters.cs:3428–3443）：
    /// 声明类型（`TypesMatching(owner, null)` 的每一份定义）上声明了
    /// `op_Implicit` / `op_Explicit` / `op_CheckedExplicit` 任一即真。
    pub fn has_any_user_conversion_operator(&self, owner: &TypeKey) -> bool {
        for definition_fact in self.types_matching(owner, None) {
            let definition = &definition_fact.value;
            let start = definition.methods.start.max(0);
            let end = definition
                .methods
                .start
                .saturating_add(definition.methods.count)
                .min(self.facts.methods().len() as i32);
            let mut index = start;
            while index < end {
                if let Some(method) = self.facts.methods().get(&index)
                    && matches!(
                        method.value.name.as_str(),
                        "op_Implicit" | "op_Explicit" | "op_CheckedExplicit"
                    )
                {
                    return true;
                }
                index += 1;
            }
        }
        false
    }

    /// C# `DescribeUsageSlot`（FactDbSemanticAdapters.cs:2431–2444）：这个地址
    /// 是不是 metadata usage 槽（或指向槽的 GOT 项）以及槽的种类。
    pub fn describe_usage_slot(
        &self,
        address: u64,
    ) -> Option<super::helper_wrapper_binder::UsageSlotDescription> {
        use super::helper_wrapper_binder::UsageSlotDescription;
        use khymics_frontend::metadata::metadata_usage::MetadataUsageKind as FrontendKind;
        fn convert(kind: FrontendKind) -> MetadataUsageKind {
            match kind {
                FrontendKind::TypeInfo | FrontendKind::Type => MetadataUsageKind::Type,
                FrontendKind::Method | FrontendKind::GenericMethod => MetadataUsageKind::Method,
                FrontendKind::Field | FrontendKind::FieldData => MetadataUsageKind::Field,
                FrontendKind::String => MetadataUsageKind::StringLiteral,
                FrontendKind::Invalid => MetadataUsageKind::Unknown,
            }
        }
        if let Some(direct) = self.facts.metadata_usages().get(&address) {
            return Some(UsageSlotDescription {
                via_got: false,
                kind: convert(direct.value.kind),
            });
        }
        if let Some(target) = self.got_target(address)
            && let Some(relocated) = self.facts.metadata_usages().get(&target)
        {
            return Some(UsageSlotDescription {
                via_got: true,
                kind: convert(relocated.value.kind),
            });
        }
        None
    }

    /// C# `EnclosingTypeOfMethodAt`（FactDbSemanticAdapters.cs:6659–6664）：
    /// 入口地址上那个方法定义的声明类型嵌在哪个类型里；地址对不上唯一定义、
    /// 或该定义不是嵌套类型时为 `None`（`MethodsByAddress` 只收地址唯一者，
    /// `FindMethodAt` 再要求 `CanRewrite`）。
    pub fn enclosing_type_of_method_at(&self, address: u64) -> Option<TypeKey> {
        if address == 0 {
            return None;
        }
        // C# `EnclosingTypeOfMethodAt` 走 `FindMethodAt` → `MethodsByAddress()` 缓存；
        // 线性扫全部方法在每次闭包解析时都是 O(方法数)。
        let method_fact = self.find_method_at(Some(address))?;
        let method = &method_fact.value;
        let declaring = self.facts.types().get(&method.declaring_type_index)?;
        let outer = declaring.value.declaring_type_index?;
        self.type_key_for(outer)
    }

    fn build_inlined_getters(&self) -> IndexMap<i32, IndexMap<String, MethodKey>> {
        self.build_inlined_accessors(false)
    }

    fn build_inlined_setters(&self) -> IndexMap<i32, IndexMap<String, MethodKey>> {
        self.build_inlined_accessors(true)
    }

    /// C# `BuildInlinedGetters`（10244–10317）/ `BuildInlinedSetters`（10319–10393）。
    fn build_inlined_accessors(&self, setters: bool) -> IndexMap<i32, IndexMap<String, MethodKey>> {
        let mut map: IndexMap<i32, IndexMap<String, MethodKey>> = IndexMap::new();
        for definition in self.facts.types().values() {
            if !definition.can_rewrite() {
                continue;
            }
            let type_value = &definition.value;
            let mut fields: Vec<FieldDefinition> = Vec::new();
            let mut index = type_value.fields.start;
            let end = type_value.fields.start + type_value.fields.count;
            while index < end {
                if let Some(field) = self.field_definition(index)
                    && !self.is_static_field(&field.value)
                    && !field.value.name.contains("k__BackingField")
                {
                    fields.push(field.value);
                }
                index += 1;
            }
            if fields.is_empty() {
                continue;
            }
            let mut claimed: IndexMap<String, MethodKey> = IndexMap::new();
            let mut ambiguous: rustc_hash::FxHashSet<String> = rustc_hash::FxHashSet::default();
            let mut m_index = type_value.methods.start;
            let m_end = type_value.methods.start + type_value.methods.count;
            while m_index < m_end {
                if let Some(method) = self.method_definition(m_index) {
                    let value = &method.value;
                    let stem = if setters {
                        Self::setter_stem(&value.name)
                    } else {
                        Self::getter_stem(&value.name)
                    };
                    let expected_params = if setters { 1 } else { 0 };
                    if value.is_static != Some(true)
                        && Self::method_parameter_count(value) == expected_params
                        && (!setters || self.is_void_method(value))
                        && let Some(stem) = stem
                    {
                        let typed: Vec<&FieldDefinition> = fields
                            .iter()
                            .filter(|field| {
                                if setters {
                                    self.same_field_parameter_type(field, value)
                                } else {
                                    self.same_field_return_type(field, value)
                                }
                            })
                            .collect();
                        let named: Vec<&FieldDefinition> = typed
                            .iter()
                            .copied()
                            .filter(|field| Self::getter_name_matches(&stem, &field.name))
                            .collect();
                        let chosen: Option<&FieldDefinition> = if named.len() == 1 {
                            Some(named[0])
                        } else if typed.len() == 1 {
                            Some(typed[0])
                        } else {
                            None
                        };
                        if let Some(chosen) = chosen
                            && !self.is_public_field(chosen)
                        {
                            let mut key = MethodKey::new(
                                self.declaring_type_key_of(type_value),
                                value.name.clone(),
                            );
                            if let Some(token) = value.token {
                                key = key.with_token(token);
                            }
                            if let Some(existing) = claimed.get(&chosen.name)
                                && *existing != key
                            {
                                ambiguous.insert(chosen.name.clone());
                            } else {
                                claimed.insert(chosen.name.clone(), key);
                            }
                        }
                    }
                }
                m_index += 1;
            }
            for (field, accessor) in claimed {
                if !ambiguous.contains(&field) {
                    map.entry(type_value.index)
                        .or_default()
                        .insert(field, accessor);
                }
            }
        }
        map
    }

    fn method_parameter_count(method: &MethodDefinition) -> usize {
        if !method.parameter_type_indices.is_empty() {
            method.parameter_type_indices.len()
        } else {
            method.parameters.count.max(0) as usize
        }
    }

    fn is_void_method(&self, method: &MethodDefinition) -> bool {
        let Some(index) = method.return_type_index else {
            return false;
        };
        matches!(
            self.resolve_type(index, &EvidenceSet::empty(), 0),
            TypeConstraint::ManagedValue { ty, .. } if ty.name.as_ref() == "Void"
        )
    }

    fn field_access(&self, field: &FieldDefinition) -> Option<i32> {
        let index = field.type_index?;
        let model = self.type_model(index)?;
        Some(model.value.attributes & FIELD_ATTRIBUTE_FIELD_ACCESS_MASK)
    }

    fn is_public_field(&self, field: &FieldDefinition) -> bool {
        self.field_access(field) == Some(FIELD_ATTRIBUTE_PUBLIC)
    }

    fn same_field_return_type(&self, field: &FieldDefinition, method: &MethodDefinition) -> bool {
        self.same_type_index(field.type_index, method.return_type_index)
    }

    fn same_field_parameter_type(
        &self,
        field: &FieldDefinition,
        method: &MethodDefinition,
    ) -> bool {
        method.parameter_type_indices.len() == 1
            && self.same_type_index(field.type_index, Some(method.parameter_type_indices[0]))
    }

    fn same_type_index(&self, left: Option<i32>, right: Option<i32>) -> bool {
        if let (Some(a), Some(b)) = (left, right)
            && a == b
        {
            return true;
        }
        let (Some(a), Some(b)) = (left, right) else {
            return false;
        };
        let left_type = self.resolve_type(a, &EvidenceSet::empty(), 0);
        let right_type = self.resolve_type(b, &EvidenceSet::empty(), 0);
        if TypeConstraintShape::same(Some(&left_type), Some(&right_type))
            && !matches!(left_type, TypeConstraint::Unknown { .. })
        {
            return true;
        }
        Self::is_boolean_like(&left_type) && Self::is_boolean_like(&right_type)
    }

    fn is_boolean_like(ty: &TypeConstraint) -> bool {
        matches!(ty, TypeConstraint::Integer { width: 1, .. })
            || matches!(
                ty,
                TypeConstraint::ManagedValue { ty, .. }
                    if ty.name.as_ref() == "Boolean" && ty.namespace.as_ref() == "System"
            )
            || matches!(
                ty,
                TypeConstraint::Enum { ty, .. }
                    if ty.name.as_ref() == "Boolean" && ty.namespace.as_ref() == "System"
            )
    }

    fn getter_stem(name: &str) -> Option<String> {
        if let Some(stem) = name.strip_prefix("get_")
            && !stem.is_empty()
        {
            return Some(stem.to_string());
        }
        if name.len() > 3
            && let Some(stem) = name.strip_prefix("Get")
            && stem.chars().next().is_some_and(|c| c.is_uppercase())
        {
            return Some(stem.to_string());
        }
        if name.len() > 2
            && let Some(stem) = name.strip_prefix("Is")
            && stem.chars().next().is_some_and(|c| c.is_uppercase())
        {
            return Some(name.to_string());
        }
        None
    }

    fn setter_stem(name: &str) -> Option<String> {
        if let Some(stem) = name.strip_prefix("set_")
            && !stem.is_empty()
        {
            return Some(stem.to_string());
        }
        if name.len() > 3
            && let Some(stem) = name.strip_prefix("Set")
            && stem.chars().next().is_some_and(|c| c.is_uppercase())
        {
            return Some(stem.to_string());
        }
        None
    }

    fn getter_name_matches(stem: &str, field: &str) -> bool {
        if field.eq_ignore_ascii_case(stem) || field.eq_ignore_ascii_case(&format!("_{stem}")) {
            return true;
        }
        if stem == "Count" && (field == "_size" || field == "_count") {
            return true;
        }
        if field.len() > stem.len()
            && field
                .to_ascii_lowercase()
                .ends_with(&stem.to_ascii_lowercase())
        {
            return true;
        }
        let mut chars = stem.chars();
        let camel = match chars.next() {
            Some(first) => format!("{}{}", first.to_ascii_lowercase(), chars.as_str()),
            None => return false,
        };
        field == format!("_{camel}") || field.ends_with(&camel)
    }
}

impl FactDbSemanticAdapters {
    /// C# `DescribeMethod(method, classArguments, methodArguments)`：
    /// 入口寄存器的 SSA 值按 AAPCS64 布局从 SsaMethod 的入口值里找（FindInput）。
    pub fn describe_method_instantiated(
        &self,
        method: &SsaMethod,
        class_arguments: &[i32],
        method_arguments: &[i32],
    ) -> SemanticMethodModel {
        use khymics_frontend::disasm::call_abi;
        use khymics_frontend::disasm::aapcs64_models::{
            Aapcs64HiddenArgumentKind, Aapcs64LocationKind, Aapcs64MethodSignature,
            Aapcs64Parameter, Aapcs64Type,
        };

        let definition = self
            .find_method_at(method.entry_address)
            .or_else(|| self.find_method(&method.method));
        let proven = definition.as_ref().filter(|d| d.can_rewrite());
        let is_constructor = matches!(method.method.name.as_ref(), ".ctor" | ".cctor");
        let is_static = method.method.name.as_ref() == ".cctor"
            || (method.method.name.as_ref() != ".ctor"
                && proven
                    .and_then(|d| d.value.is_static)
                    .unwrap_or(self.default_is_static));
        let parameter_type_indices: Arc<[i32]> = proven
            .map(|d| d.value.parameter_type_indices.clone())
            .unwrap_or_default();
        let parameter_count = if !parameter_type_indices.is_empty() {
            parameter_type_indices.len()
        } else {
            proven
                .map(|d| (d.value.parameters.count.max(0)) as usize)
                .unwrap_or(0)
        };
        let names: Arc<[String]> = proven
            .map(|d| d.value.parameter_names.clone())
            .unwrap_or_default();
        let evidence = proven
            .map(|d| d.evidence.clone())
            .unwrap_or_else(EvidenceSet::empty);
        let resolved_parameter_types: Vec<TypeConstraint> = (0..parameter_count)
            .map(|index| {
                if index < parameter_type_indices.len() {
                    self.resolve_type(parameter_type_indices[index], &evidence, 0)
                } else {
                    TypeConstraint::unknown(evidence.clone())
                }
            })
            .collect();
        let return_type = if is_constructor {
            TypeConstraint::ManagedValue {
                ty: TypeKey::new("System.Private.CoreLib", "System", "Void"),
                evidence: EvidenceSet::empty(),
            }
        } else if let Some(return_index) = proven.and_then(|d| d.value.return_type_index) {
            self.resolve_type(return_index, &evidence, 0)
        } else if proven.is_none()
            && let Some(native) = self.native_return(method.entry_address)
        {
            native
        } else {
            TypeConstraint::unknown(evidence.clone())
        };
        let shared_generic_return = self.returns_through_shared_buffer_model(
            &method.method,
            &return_type,
            proven.and_then(|d| d.value.return_type_index),
            method.entry_address,
        );
        let instantiated = !class_arguments.is_empty() || !method_arguments.is_empty();
        let value_of_instance =
            |type_index: i32, declared: &TypeConstraint| -> Option<TypeConstraint> {
                if !instantiated {
                    return None;
                }
                let closed = self.resolve_instantiated_type(
                    type_index,
                    class_arguments,
                    method_arguments,
                    &evidence,
                );
                let value_shaped = matches!(
                    closed,
                    TypeConstraint::ManagedValue { .. }
                        | TypeConstraint::Enum { .. }
                        | TypeConstraint::Integer { .. }
                        | TypeConstraint::Float { .. }
                );
                (value_shaped && closed != *declared).then_some(closed)
            };
        let is_synthetic_native = proven.is_none()
            && method.method.declaring_type.assembly.is_empty()
            && method.method.declaring_type.name.as_ref() == "<native>";
        // C# `isFullyShared`（3623–3624 行）：方法键带完全共享标记，或入口的
        // script.json 实例实参里有完全共享占位。决定 `AbiTypeForModel` 的
        // `genericParametersAreReferences`（`!isFullyShared`）。
        let is_fully_shared = is_fully_shared_method_key(&method.method)
            || method
                .entry_address
                .is_some_and(|addr| self.is_fully_shared_entry(addr));
        let abi_return_type = if shared_generic_return {
            Aapcs64Type::void()
        } else {
            self.try_classify_value_type_return(&return_type)
                .unwrap_or_else(Aapcs64Type::pointer)
        };
        let abi_parameters: Vec<Aapcs64Parameter> = (0..parameter_count)
            .map(|index| {
                let name = names
                    .get(index)
                    .filter(|n| !n.is_empty())
                    .cloned()
                    .unwrap_or_else(|| format!("arg{index}"));
                let abi_type = if index < parameter_type_indices.len() {
                    match value_of_instance(
                        parameter_type_indices[index],
                        &resolved_parameter_types[index],
                    ) {
                        Some(closed) => self.classify_parameter(&closed),
                        None => self.abi_type_for_model(
                            parameter_type_indices[index],
                            &resolved_parameter_types[index],
                            !is_fully_shared,
                            class_arguments,
                            method_arguments,
                            Some(&method.method),
                        ),
                    }
                } else {
                    abi_type_of(&resolved_parameter_types[index])
                };
                Aapcs64Parameter::new(name, abi_type)
            })
            .collect();
        if crate::cached_env!("IL2CPP_DEBUG_BIND").is_some() {
            eprintln!(
                "[bind-abi] method={} return_type={:?} abi_return={:?}",
                method.method, return_type, abi_return_type
            );
        }
        let signature = Aapcs64MethodSignature::full(
            abi_return_type,
            abi_parameters,
            !is_static,
            !is_synthetic_native,
            shared_generic_return,
        );
        let layout = call_abi::classify(&signature);
        let receiver = (!is_static)
            .then(|| {
                layout
                    .parameters
                    .iter()
                    .find(|parameter| {
                        parameter.parameter.hidden_kind == Aapcs64HiddenArgumentKind::This
                    })
                    .and_then(|parameter| parameter.location.registers.first())
                    .and_then(|register| find_input(method, register))
            })
            .flatten();
        if crate::cached_env!("IL2CPP_DEBUG_BIND").is_some() {
            eprintln!(
                "[bind-abi] method={} receiver={:?} sret={}",
                method.method, receiver, layout.structure_return.is_some()
            );
        }
        let argument_layouts: Vec<_> = layout
            .parameters
            .iter()
            .filter(|l| l.parameter.hidden_kind == Aapcs64HiddenArgumentKind::None)
            .collect();
        let parameters: Vec<SemanticParameterModel> = (0..parameter_count)
            .map(|index| {
                let components: Vec<SsaValueId> = argument_layouts
                    .get(index)
                    .map(|l| {
                        l.location
                            .registers
                            .iter()
                            .filter_map(|r| find_input(method, r))
                            .collect()
                    })
                    .unwrap_or_default();
                SemanticParameterModel {
                    index: index as i32,
                    // C# 形参模型名：空白名不算名（`!IsNullOrWhiteSpace`）。
                    name: Arc::from(
                        names
                            .get(index)
                            .filter(|n| !n.trim().is_empty())
                            .cloned()
                            .unwrap_or_else(|| format!("arg{index}")),
                    ),
                    ty: resolved_parameter_types[index].clone(),
                    source_value: components.first().copied(),
                    component_values: Arc::from(components),
                }
            })
            .collect();
        if crate::cached_env!("IL2CPP_DEBUG_BIND").is_some() {
            eprintln!(
                "[bind-debug] proven={} count={} layouts={:?} params={:?}",
                proven.is_some(),
                parameter_count,
                argument_layouts
                    .iter()
                    .map(|l| l.location.registers.clone())
                    .collect::<Vec<_>>(),
                parameters
                    .iter()
                    .map(|p| (p.index, p.name.to_string(), p.source_value))
                    .collect::<Vec<_>>(),
            );
        }
        let hidden_value = |kind: Aapcs64HiddenArgumentKind| -> Option<SsaValueId> {
            let param = layout
                .parameters
                .iter()
                .find(|l| l.parameter.hidden_kind == kind)?;
            param
                .location
                .registers
                .first()
                .and_then(|r| find_input(method, r))
        };
        let hidden_stack_offset = |kind: Aapcs64HiddenArgumentKind| -> Option<i64> {
            let param = layout
                .parameters
                .iter()
                .find(|l| l.parameter.hidden_kind == kind)?;
            (param.location.kind == Aapcs64LocationKind::Stack)
                .then(|| param.location.stack_offset.map(|o| o as i64))
                .flatten()
        };
        let runtime_method_value = hidden_value(Aapcs64HiddenArgumentKind::RuntimeMethod);
        let shared_generic_return_value =
            hidden_value(Aapcs64HiddenArgumentKind::SharedGenericReturn);
        let returned_value = if !is_constructor
            && let Some(return_index) = proven.and_then(|d| d.value.return_type_index)
        {
            value_of_instance(return_index, &return_type).unwrap_or_else(|| return_type.clone())
        } else {
            return_type.clone()
        };
        let arm32 = khymics_frontend::disasm::call_abi::is_arm32();
        let structure_return_value = if !shared_generic_return
            && self
                .try_classify_value_type_return(&returned_value)
                .is_some_and(|t| {
                    t.kind == khymics_frontend::disasm::aapcs64_models::Aapcs64TypeKind::Aggregate
                        && if arm32 {
                            t.size > 4
                        } else {
                            t.size > 16 && !t.is_homogeneous_aggregate()
                        }
                }) {
            if khymics_frontend::disasm::call_abi::is_x64() {
                layout
                    .structure_return
                    .as_ref()
                    .and_then(|p| p.location.registers.first())
                    .and_then(|r| find_input(method, r))
            } else {
                find_input(method, if arm32 { "x0" } else { "x8" })
            }
        } else {
            None
        };
        SemanticMethodModel {
            is_static,
            return_type,
            parameters: Arc::from(parameters),
            receiver_value: receiver,
            runtime_method_value,
            shared_generic_return_value,
            structure_return_value,
            runtime_method_stack_offset: hidden_stack_offset(
                Aapcs64HiddenArgumentKind::RuntimeMethod,
            ),
            shared_generic_return_stack_offset: hidden_stack_offset(
                Aapcs64HiddenArgumentKind::SharedGenericReturn,
            ),
        }
    }

    /// C# `ReturnsThroughSharedBuffer` 基干：完全共享入口 + 返回布局随形参变。
    pub(crate) fn returns_through_shared_buffer_model(
        &self,
        method: &MethodKey,
        return_type: &TypeConstraint,
        return_type_index: Option<i32>,
        entry_address: Option<u64>,
    ) -> bool {
        if matches!(method.name.as_ref(), ".ctor" | ".cctor")
            || matches!(return_type, TypeConstraint::ManagedByRef { .. })
        {
            return false;
        }
        let fully_shared = is_fully_shared_method_key(method)
            || entry_address.is_some_and(|addr| self.is_fully_shared_entry(addr));
        if !fully_shared {
            return false;
        }
        if let Some(index) = return_type_index {
            return self.mentions_type_parameter_at(index);
        }
        // C#（3521–3528 行）：裸形参返回在「引用约束」时恒是指针、不走缓冲；
        // 否则按 `IsOpenSharedReturn` 的裸形参支走缓冲（布局随 T 变的完整判定走 F5，见 NOTE）。
        if let TypeConstraint::ManagedReference { ty: Some(k), .. } = return_type
            && is_bare_parameter_key(k)
        {
            return !self.is_reference_constrained_in_method(method, &k.name);
        }
        matches!(
            return_type,
            TypeConstraint::ManagedReference { ty: Some(k), .. } if is_bare_parameter_key(k)
        ) || matches!(
            return_type,
            TypeConstraint::ManagedValue { ty: k, .. } if is_bare_parameter_key(k)
        )
    }

    /// C# `IsReferenceConstrainedInMethod`（9532–9541 行）：形参带引用约束（`class`），
    /// 或类约束不是 System.Object/ValueType/Enum。
    pub(crate) fn is_reference_constrained_in_method(
        &self,
        method: &MethodKey,
        parameter_name: &str,
    ) -> bool {
        let probe = TypeKey::new("", "", parameter_name);
        if self
            .resolve_scoped_parameter(&probe, Some(method))
            .is_some_and(|param| param.has_reference_type_constraint())
        {
            return true;
        }
        self.constraint_class_uncached(method, parameter_name)
            .is_some_and(|constraint| {
                !(constraint.namespace.as_ref() == "System"
                    && matches!(constraint.name.as_ref(), "Object" | "ValueType" | "Enum")
                    && !constraint.is_constructed())
            })
    }

    /// C# `AbiTypeForModel`（9114–9181 行）：byref/指针恒为指针；HFA 走 v 寄存器；
    /// 值类型按 `LayoutDependsOnGenericParameter` 与未装箱体积走 AAPCS64 规则。
    pub(crate) fn abi_type_for_model(
        &self,
        type_model_index: i32,
        fallback: &TypeConstraint,
        generic_parameters_are_references: bool,
        class_arguments: &[i32],
        method_arguments: &[i32],
        method_fallback: Option<&MethodKey>,
    ) -> Aapcs64Type {
        if let Some(model_fact) = self.type_model(type_model_index).filter(|m| m.can_rewrite()) {
            let model = model_fact.value.clone();
            // byref / IL2CPP_TYPE_BYREF 在 ABI 上就是一枚指针。不能再按底层值类型去认 HFA。
            if model.by_ref || model.kind == 0x10 {
                return Aapcs64Type::pointer();
            }
            if model.kind == 0x11
                && let Some(type_definition) = model.type_definition_index
                && let Some(aggregate) =
                    khymics_frontend::metadata::value_type_abi_layout::classify_homogeneous_float_aggregate(
                        self.facts(),
                        type_definition,
                        &[],
                    )
            {
                return aggregate;
            }
            // 非 HFA 值类型（含泛型实例）：按体积走 AAPCS64 B.3/C.10。
            if matches!(model.kind, 0x11 | 0x15)
                && matches!(fallback, TypeConstraint::ManagedValue { .. })
            {
                if !self.layout_depends_on_generic_parameter_with(
                    type_model_index,
                    0,
                    class_arguments,
                    method_arguments,
                    method_fallback,
                ) {
                    if let Some(measured) = self.try_classify_value_type_return(fallback) {
                        return measured;
                    }
                    if let Some(fixed_owner) = model
                        .generic_definition_index
                        .or(model.type_definition_index)
                        && let Some(fixed_shared) =
                            khymics_frontend::metadata::value_type_abi_layout::try_classify_reference_shared_value(
                                self.facts(),
                                fixed_owner,
                                &model.generic_argument_type_indices,
                            )
                    {
                        return fixed_shared;
                    }
                } else if generic_parameters_are_references
                    && let Some(generic_owner) = model
                        .generic_definition_index
                        .or(model.type_definition_index)
                    && let Some(shared_measured) =
                        khymics_frontend::metadata::value_type_abi_layout::try_classify_reference_shared_value(
                            self.facts(),
                            generic_owner,
                            &model.generic_argument_type_indices,
                        )
                {
                    return shared_measured;
                }
            }
        }
        // AAPCS64：不是 HFA 的值类型 ≤16 字节按值占 ceil(体积/8) 个通用寄存器，>16 字节才传地址。
        if let TypeConstraint::ManagedValue { ty: value_type, .. } = fallback
            && !self.layout_depends_on_generic_parameter_with(
                type_model_index,
                0,
                class_arguments,
                method_arguments,
                method_fallback,
            )
            && let Some(size) = self.unboxed_instance_size(value_type, None)
            && (9..=16).contains(&size)
        {
            return Aapcs64Type::aggregate(size, 8);
        }
        abi_type_of(fallback)
    }

    fn is_fully_shared_entry(&self, entry: u64) -> bool {
        let Some((class_arguments, method_arguments)) = self.instance_arguments_at(entry) else {
            return false;
        };
        class_arguments
            .iter()
            .chain(method_arguments.iter())
            .any(|arg| {
                self.type_key_for_type_index(*arg)
                    .is_some_and(|k| k.name.as_ref().starts_with("__Il2CppFullyShared"))
            })
    }

    fn mentions_type_parameter_at(&self, type_index: i32) -> bool {
        let Some(model) = self.type_model(type_index) else {
            return false;
        };
        self.mentions_type_parameter(&model.value, 0)
    }
}

/// C# `FindInput`（9856–9877 行）：只认入口段（`Version == 0`）里那个变量的 SSA 值；
/// 同一变量在入口段出现多次（多值定义）时不认（C# 缓存为 null）。以前任取任一版本的第一颗，
/// 会把后来改写的寄存器值当成入口形参（HFA/结构体参数排位全错）。
fn ssa_fingerprint(method: &SsaMethod) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    method.values.len().hash(&mut hasher);
    method.blocks.len().hash(&mut hasher);
    for (id, value) in method.values.iter() {
        id.0.hash(&mut hasher);
        value.variable.hash(&mut hasher);
        value.version.hash(&mut hasher);
        value.width.hash(&mut hasher);
    }
    hasher.finish()
}

fn find_input(method: &SsaMethod, register: &str) -> Option<SsaValueId> {
    let mut found: Option<SsaValueId> = None;
    for value in method.values.values() {
        if value.version != 0 || value.variable.as_ref() != register {
            continue;
        }
        if found.is_some() {
            return None;
        }
        found = Some(value.id);
    }
    found
}

fn is_fully_shared_method_key(method: &MethodKey) -> bool {
    // 声明类型或方法实参里带完全共享占位。
    let marked = |k: &TypeKey| k.name.as_ref().starts_with("__Il2CppFullyShared");
    marked(&method.declaring_type)
        || method.declaring_type.generic_arguments.iter().any(marked)
        || method.generic_arguments.iter().any(marked)
}

fn is_bare_parameter_key(key: &TypeKey) -> bool {
    key.assembly.is_empty()
        && key.namespace.is_empty()
        && !key.is_constructed()
        && (key.name.as_ref() == "T"
            || key.name.as_ref() == "TM"
            || (key.name.as_ref().starts_with('T')
                && key.name[1..].chars().all(|c| c.is_ascii_digit())))
}

impl FactDbSemanticAdapters {
    /// C# `ResolveField(method, operation, depth)` 的主干（分解后剩余部分见尾注）：
    /// 门卫（位移/寄存器下标/klass 指针/元数据指针/寄存器持有值/帧/镜像常量/数组接收者/对象头）
    /// → 值类型宿主预计算地址与 φ 汇合地址分解 → 声明类型链
    /// （KnownType → this → 形参声明 → 调用结果 → LoadedFieldType）→ 静态字段 → 实例候选唯一性。
    pub(crate) fn resolve_field_at(
        &self,
        method: &SsaMethod,
        operation: &SsaOperation,
        depth: i32,
    ) -> Option<ProvenFact<FieldOffsetBinding>> {
        self.resolve_field_core(method, operation, depth)
    }

    /// C# `ResolveFieldCore`（FactDbSemanticAdapters.cs:4010–4385）。
    pub(crate) fn resolve_field_core(
        &self,
        method: &SsaMethod,
        operation: &SsaOperation,
        depth: i32,
    ) -> Option<ProvenFact<FieldOffsetBinding>> {
        if depth > 12 {
            return None;
        }
        let Some(mut offset) = attribute_int(operation, "displacement") else {
            Self::census_bump("no-displacement");
            return None;
        };
        // 寄存器偏移 `[xn, xm{, lsl #k}]`：地址是 xn + displacement + (xm << k)。下标不是常量就
        // 不是某一个固定字段，不能按位移 0 认。
        if let Some(index_input) = attribute_int(operation, "indexInput") {
            let index = usize::try_from(index_input).ok()?;
            let index_const = operation
                .inputs
                .get(index)
                .and_then(|id| method.values.get(id))
                .and_then(|v| v.constant)?;
            if index_const > i32::MAX as u64 {
                return None;
            }
            let shift = attribute_int(operation, "index-shift").unwrap_or(0);
            if !(0..=4).contains(&shift) || index_const > ((i32::MAX as u64) >> shift) {
                return None;
            }
            offset = offset.checked_add((index_const << shift) as i64)?;
        }
        let receiver_index = attribute_int(operation, "addressInput").unwrap_or(0);
        let value_index =
            attribute_int(operation, "valueInput").and_then(|v| i32::try_from(v).ok());
        if let Some(static_field) = C_RF_STATIC.time(|| {
            self.resolve_static_field(method, operation, offset, receiver_index, value_index)
        }) {
            return Some(static_field);
        }
        let mut receiver_id = usize::try_from(receiver_index)
            .ok()
            .and_then(|i| operation.inputs.get(i).copied());

        // 接收者是 Il2CppClass*（TypeInfo 槽、类初始化守卫汇合、method->klass）：读写的是运行时
        // 类结构，不是托管对象的实例字段。
        if let Some(klass_pointer) = receiver_id
            && C_RF_KLASS.time(|| {
                <Self as IFieldOffsetResolver>::is_runtime_class_pointer(self, method, klass_pointer)
            })
        {
            Self::census_bump("gate-klass-pointer");
            return None;
        }
        // 同理，接收者是 usage 槽里读出来的 MethodInfo* 等运行时结构。
        if let Some(metadata_pointer) = receiver_id
            && C_RF_META.time(|| {
                <Self as IFieldOffsetResolver>::is_runtime_metadata_pointer(
                    self,
                    method,
                    metadata_pointer,
                )
            })
        {
            Self::census_bump("gate-metadata-pointer");
            return None;
        }

        // 接收者是装在通用寄存器里的 ≤16 字节值类型（非 ValuePointer，如 x0:x1 返回的
        // CustomBlendable / ArraySegment<T>）：寄存器里装的是第 0 个字的值而不是这块值的存储地址，
        // 对它做无位移 ldr 读的是首字对象的 ->klass，不是结构体的 0 号字段。
        if let Some(register_held) = receiver_id
            && let Some(origin_facts) = OriginScope::current()
            && origin_facts.is_method(method)
            && let Some(origin_types) = OriginScope::current_types()
            && let Some(register_value) = method.values.get(&register_held)
            && register_value.width == 64
            && matches!(
                CallResultRoles::register(&register_value.variable),
                Some((false, _))
            )
        {
            let address = C_RF_REGISTER.time(|| {
                origin_facts.classify(&origin_types.through(&origin_facts.form_of(register_held)))
            });
            if address.kind == AddressKind::Rooted
                && address.offset == 0
            {
                let root_kind = origin_types.type_of(address.base);
                if root_kind.runtime.is_none()
                    && let Some(TypeConstraint::ManagedValue { ty: held_value, .. }) = &root_kind.ty
                    && self
                        .unboxed_instance_size(held_value, Some(&method.method.declaring_type))
                        .is_some_and(|size| size > 0 && size <= 16)
                {
                    Self::census_bump("gate-register-value");
                    return None;
                }
            }
        }

        // 值类型宿主被提前算成地址：`add x, localStruct, #72` 之后再读；地址经 φ 汇合的也认。
        let mut decomposed_declaring: Option<TypeKey> = None;
        let mut decomposed_base: Option<SsaValueId> = None;
        if let Some(struct_address) = receiver_id {
            if let Some((decomposed_receiver, decomposed_offset, owner)) = C_RF_DECOMPOSE.time(|| {
                self.decompose_struct_address_owned(method, struct_address, offset, depth)
            }) {
                receiver_id = Some(decomposed_receiver);
                offset = decomposed_offset;
                decomposed_declaring = Some(owner);
                decomposed_base =
                    (decomposed_receiver != struct_address).then_some(decomposed_receiver);
            } else if C_RF_INTERIOR.time(|| self.is_non_zero_interior_address(method, struct_address)) {
                // 已证为 `root + delta`（非零内部指针）却回不到单一宿主：不可按它自带的基类型从
                // 偏移 0 错解字段。
                Self::census_bump("gate-interior-pointer");
                return None;
            }
        }

        // 基址是栈指针（或由它加减常数得到的帧地址）时访问的是本方法的栈槽。
        if let Some(frame) = receiver_id
            && C_RF_STACK.time(|| self.is_stack_pointer_derived(method, frame))
        {
            Self::census_bump("gate-frame");
            return None;
        }
        // 基址是镜像里的编译期常量（adrp 页、usage 槽、rodata）时读的不是 GC 对象。
        if let Some(image) = receiver_id
            && C_RF_IMAGE.time(|| self.is_image_address_derived(method, image))
        {
            Self::census_bump("gate-image");
            return None;
        }
        // 接收者是托管数组时访问的是数组元素本体。
        if let Some(array_receiver) = receiver_id
            && method
                .values
                .get(&array_receiver)
                .is_some_and(|v| ManagedArrayType::is_array(&v.ty))
        {
            Self::census_bump("gate-array");
            return None;
        }
        // 基址是对象头的第一个字（Il2CppObject::klass）时读的是运行时类结构。
        if let Some(klass_value) = receiver_id
            && C_RF_HEADER.time(|| self.is_object_header_read(method, klass_value))
        {
            Self::census_bump("gate-klass");
            return None;
        }

        // 接收者是本方法的 this 时，宿主类型是已知事实。
        let is_self = receiver_id.is_some_and(|id| self.receiver_declaring_type(method, id).is_some());
        let declaring_type = C_RF_DECLARING.time(|| {
            decomposed_declaring
                .clone()
                .or_else(|| {
                    receiver_id
                        .and_then(|id| self.known_type(method, id))
                        .and_then(|ty| managed_type_of(&ty))
                })
                .or_else(|| receiver_id.and_then(|id| self.receiver_declaring_type(method, id)))
                .or_else(|| receiver_id.and_then(|id| self.parameter_declaring_type(method, id)))
                .or_else(|| receiver_id.and_then(|id| self.call_result_type(method, id)))
                .or_else(|| receiver_id.and_then(|id| self.loaded_field_type(method, id, depth)))
        });

        // Il2CppClass 画像位移不是 C# 实例字段（只对类型未知的接收者成立）。
        if declaring_type.is_none() && self.is_il2cpp_class_layout_offset(offset) {
            Self::census_bump("gate-klass-layout");
            return None;
        }
        // 接收者既不是本方法的 this、类型也说不清时，位移本身不是证据。
        if declaring_type.is_none() && !is_self {
            Self::census_bump("unresolved-unknown-receiver");
            return None;
        }
        let declaring_type = declaring_type?;

        // 闭泛型类型（类或值类型）的实例字段位移随实参变：本类字段区间只按实例布局认。
        if let Some(instance_layout) = C_RF_ARGDEP.time(|| self.argument_dependent_layout(&declaring_type))
            && instance_layout
                .fields
                .first()
                .is_some_and(|first| offset >= first.offset)
            && let Some(found) = self.generic_instance_field(
                operation,
                &instance_layout,
                offset,
                receiver_index as i32,
                value_index,
                decomposed_base,
                Some(&declaring_type),
            )
        {
            return Some(found);
        }

        // 祖先里有布局随实参变的泛型实例：位移落在那一层的字段区间里时按它的实例布局认。
        let chain_index = if is_self {
            self.self_declaring_type(method)
        } else {
            self.type_definition_for(&declaring_type)
        };
        if let Some(chain_index) = chain_index
            && let Some(chain_definition) = self.type_definition(chain_index)
            && !self.is_value_type_definition(&chain_definition.value)
        {
            let (_, ancestor_layout) = C_RF_ARGDEP.time(|| {
                self.argument_dependent_ancestor_field(&chain_definition.value, &declaring_type, offset)
            });
            if let Some(ancestor_layout) = ancestor_layout
                && let Some(found) = self.generic_instance_field(
                    operation,
                    &ancestor_layout,
                    offset,
                    receiver_index as i32,
                    value_index,
                    decomposed_base,
                    None,
                )
            {
                return Some(found);
            }
        }

        // C# `ResolveFieldCore` 的 `ClosedGenericArguments` 对打印形键（`BetterList<object>`，非 constructed）
        // 返回 null：字段类型按定义里的 `T[]` 写，不做实参代换。查字段时用带元数的定义键，
        // 免得 `FindInstanceFieldCore` 把打印形解析成 constructed 再按 `object` 代换。
        let lookup_type = if declaring_type.is_constructed() {
            declaring_type.clone()
        } else if let Some(parsed) =
            super::printed_generic_type_keys::PrintedGenericTypeKeys::try_parse(&declaring_type)
        {
            let name = if parsed.name.contains('`') {
                parsed.name.to_string()
            } else {
                format!("{}`{}", parsed.name, parsed.arguments().len())
            };
            TypeKey::new(
                declaring_type.assembly.clone(),
                declaring_type.namespace.clone(),
                name,
            )
        } else {
            declaring_type.clone()
        };
        let mut binding = C_RF_FIND_FIELD
            .time(|| {
                self.find_instance_field_core(
                    &lookup_type,
                    offset,
                    Some(&method.method.declaring_type),
                )
            })
            .or_else(|| {
                C_RF_DESCENDANT.time(|| self.unique_descendant_field_at(&declaring_type, offset))
            })
            .or_else(|| {
                C_RF_CANDIDATES.time(|| {
                    self.resolve_field_by_candidates(method, operation, &declaring_type, offset, depth)
                })
            })?;

        // 字段声明在泛型基类上（T target）：接收者静态类型沿基类链把 T 收成实参。
        if let Some(queried_index) = self.type_definition_for(&declaring_type)
            && let Some(queried) = self.type_definition(queried_index)
            && let Some(field_owner_index) = self.type_definition_for(&binding.key.declaring_type)
            && let Some(field_owner) = self.type_definition(field_owner_index)
            && let Some(closed_arguments) = C_RF_CLOSED_ARGS.time(|| {
                self.closed_generic_arguments_layout(
                    &queried.value,
                    &field_owner.value,
                    &declaring_type,
                )
            })
            && !closed_arguments.is_empty()
        {
            binding.ty = substitute_type_parameters(&binding.ty, &closed_arguments);
        }

        Self::trace_field_type(&binding.key, &binding.ty);
        Self::census_bump("resolved-ok");
        let receiver_final = decomposed_base.or(receiver_id)?;
        Some(ProvenFact::new(
            FieldOffsetBinding {
                field: binding.key.clone(),
                offset,
                is_static: false,
                receiver_input_index: Some(receiver_index as i32),
                value_input_index: value_index,
                field_type: Some(binding.ty.clone()),
                base_receiver: Some(receiver_final),
                stored_width: stored_width_of(&binding.ty, self),
            },
            EvidenceConfidence::Fact,
            operation.evidence.clone(),
        ))
    }

    /// C# `OriginValue`（7597–7610）：穿过纯改名的 `Copy`，回到最初那个 SSA 值。
    fn origin_value(&self, method: &SsaMethod, value: SsaValueId) -> SsaValueId {
        let mut current = value;
        for _ in 0..16 {
            let Some(definition) = self.definition_op(method, current) else {
                return current;
            };
            if definition.opcode != MachineOpcode::Copy || definition.inputs.len() != 1 {
                return current;
            }
            current = definition.inputs[0];
        }
        current
    }

    /// C# `Producer`（FactDbSemanticAdapters.cs 6837–6851 行）：定义这个值的操作，
    /// 穿过纯改名的 `MachineOpcode::Copy` 链（最多 16 跳）。
    pub(crate) fn producer_op<'a>(
        &self,
        method: &'a SsaMethod,
        value: SsaValueId,
    ) -> Option<&'a SsaOperation> {
        let mut definition = self.definition_op(method, value);
        for _ in 0..16 {
            let Some(op) = definition else {
                break;
            };
            if op.opcode != MachineOpcode::Copy || op.inputs.len() != 1 {
                break;
            }
            definition = self.definition_op(method, op.inputs[0]);
        }
        definition
    }

    /// C# `Definition`（FactDbSemanticAdapters.cs 6968–6989）：按方法缓存 `SsaValueId → 定义操作`。
    /// 以前每次线性扫全部块的操作，大方法里 `ResolveCall` 一类的路径退化成 O(n²)。
    pub(crate) fn definition_op<'a>(
        &self,
        method: &'a SsaMethod,
        value: SsaValueId,
    ) -> Option<&'a SsaOperation> {
        let Some((first_block, first_block_ops)) = method.blocks.iter().next() else {
            return None;
        };
        let (last_block, last_block_ops) = method.blocks.iter().next_back().unwrap_or((first_block, first_block_ops));
        let key = DefinitionIndexKey {
            method_ptr: method as *const SsaMethod as usize,
            entry_address: method.entry_address,
            token: method.method.token,
            blocks: method.blocks.len(),
            values: method.values.len(),
            first_block: Some(first_block.0),
            last_block: Some(last_block.0),
            first_op: first_block_ops.operations.first().map(|op| op.source_operation.0),
            last_op: last_block_ops.operations.last().map(|op| op.source_operation.0),
        };
        let index = {
            let mut cache = self
                .definition_index_cache
                .lock()
                .expect("definition_index_cache poisoned");
            if let Some(map) = cache.get(&key) {
                map.clone()
            } else {
                let mut map: rustc_hash::FxHashMap<SsaValueId, (usize, usize)> =
                    rustc_hash::FxHashMap::default();
                for (block_position, (_, block)) in method.blocks.iter().enumerate() {
                    for (op_position, operation) in block.operations.iter().enumerate() {
                        for output in operation.outputs.iter() {
                            map.insert(*output, (block_position, op_position));
                        }
                    }
                }
                let map = Arc::new(map);
                if cache.len() >= 64 {
                    cache.shift_remove_index(0);
                }
                cache.insert(key, map.clone());
                map
            }
        };
        let &(block_position, op_position) = index.get(&value)?;
        let (_, block) = method.blocks.get_index(block_position)?;
        block.operations.get(op_position)
    }

    /// C# `ReceiverDeclaringType`（7533–7548）：接收者值经纯改名后等于入口 this 时
    /// 宿主就是当前声明类型。
    fn receiver_declaring_type(&self, method: &SsaMethod, id: SsaValueId) -> Option<TypeKey> {
        let described = <Self as ISemanticTypeModel>::describe_method(self, method);
        let receiver = described.receiver_value?;
        if self.origin_value(method, id) == self.origin_value(method, receiver) {
            Some(method.method.declaring_type.clone())
        } else {
            None
        }
    }

    /// C# `ParameterValues`（7612–7655）：形参入口寄存器承载的类型。AAPCS64 按值放进
    /// 寄存器的值类型（≤16 字节或 HFA）第 k 个寄存器是 [8k, 8k+8) 那段，不是地址；
    /// 超过 16 字节的非 HFA 按地址传，寄存器里是副本的地址，宿主就是值类型。
    fn parameter_values(&self, method: &SsaMethod) -> IndexMap<SsaValueId, TypeConstraint> {
        let described = <Self as ISemanticTypeModel>::describe_method(self, method);
        let mut builder: IndexMap<SsaValueId, TypeConstraint> = IndexMap::new();
        for parameter in described.parameters.iter() {
            if parameter.component_values.is_empty() {
                continue;
            }
            if let TypeConstraint::ManagedValue { ty: value_type, .. } = &parameter.ty {
                let abi = AbiLayoutClassifier::classify(self, &parameter.ty);
                if abi.is_homogeneous_aggregate() || abi.size <= 16 {
                    for (word, component) in parameter.component_values.iter().enumerate() {
                        if let Some(reference) =
                            self.reference_word_of(value_type, (word as i64) * 8)
                        {
                            builder.insert(*component, reference);
                        }
                    }
                    continue;
                }
            }
            for component in parameter.component_values.iter() {
                builder.insert(*component, parameter.ty.clone());
            }
        }
        builder
    }

    /// C# `ReferenceWordOf`（7657–7660）：值类型的 [offset, offset+8) 恰好是一颗引用字段时
    /// 返回那个引用约束。
    fn reference_word_of(&self, value_type: &TypeKey, offset: i64) -> Option<TypeConstraint> {
        let binding = self.find_instance_field_core(value_type, offset, None)?;
        match &binding.ty {
            TypeConstraint::ManagedReference { ty: Some(_), .. } => Some(binding.ty.clone()),
            _ => None,
        }
    }

    /// C# `ParameterDeclaringType`（7604–7610）：形参接收者的托管类型。
    fn parameter_declaring_type(&self, method: &SsaMethod, value: SsaValueId) -> Option<TypeKey> {
        let origin = self.origin_value(method, value);
        let values = self.parameter_values(method);
        values.get(&origin).and_then(|ty| managed_type_of(ty))
    }

    /// C# `CallResultType`（6631–6655）：值是某次调用的结果时，宿主类型就是被调方法的
    /// 返回类型（先走调用解析器，再退回按目标地址找定义）。
    fn call_result_type(&self, method: &SsaMethod, value: SsaValueId) -> Option<TypeKey> {
        let call = self.producer_op(method, value)?;
        if call.opcode != MachineOpcode::Call {
            return None;
        }
        let resolved = match self.call_resolver() {
            Some(resolver) => resolver.resolve_call(method, call),
            None => <Self as ICallTargetResolver>::resolve_call(self, method, call),
        };
        if let Some(fact) = resolved
            && fact.can_rewrite()
            && let Some(declared) = fact.value.return_type.as_ref()
            && let Some(named) = managed_type_of(declared)
        {
            return Some(named);
        }
        let target = try_attribute_address(call)?;
        let callee = self.find_method_at(Some(target))?;
        let return_type = callee.value.return_type_index?;
        managed_type_of(&self.resolve_type(return_type, &callee.evidence, 0))
    }

    /// 建 `_typeDefinitions` 字典（C# `TypeDefinitionByName` 的 7076–7118 惰性建表）：
    /// `namespace.name`、嵌套类型的「外层全名.短名」、泛型定义名三条键，重名记进
    /// `_ambiguousTypeNames`。此前这里每次调用都线性扫整张类型表。
    fn ensure_type_definitions_index(&self) {
        use super::compiler_generated_names::CompilerGeneratedNames;
        let mut guard = self
            .type_definitions_by_name
            .lock()
            .expect("type_definitions_by_name poisoned");
        if guard.is_some() {
            return;
        }
        let mut definitions: IndexMap<String, i32> = IndexMap::new();
        let mut ambiguous: rustc_hash::FxHashSet<String> = rustc_hash::FxHashSet::default();
        for fact in self.facts().types().values() {
            let definition = &fact.value;
            let name = format!("{}.{}", definition.namespace, definition.name);
            if let Some(&existing) = definitions.get(&name) {
                ambiguous.insert(name.clone());
                let own = definition.declaring_type_index;
                if own.is_none() || own == Some(definition.index) {
                    // 嵌套类型在 metadata 里命名空间也是空的，短名键会被它先占住；
                    // 带空命名空间来的顶层类型让给/抢回顶层那个。
                    let holder_is_nested = self
                        .facts()
                        .types()
                        .get(&existing)
                        .and_then(|holder| holder.value.declaring_type_index)
                        .is_some_and(|holder_outer| holder_outer != existing);
                    if holder_is_nested {
                        definitions.insert(name, definition.index);
                    }
                }
            } else {
                definitions.insert(name, definition.index);
            }
            // 嵌套类型另按「外层全名.短名」登记一份（TypeKeyFor 给的就是这种键）。
            if let Some(outer) = definition.declaring_type_index
                && outer != definition.index
                && let Some(key) = self.type_key_for(definition.index)
            {
                let nested = format!("{}.{}", key.namespace, key.name);
                definitions.entry(nested).or_insert(definition.index);
            }
            let generic = CompilerGeneratedNames::generic_definition_name(&definition.name);
            if generic != definition.name {
                definitions
                    .entry(format!("{}.{}", definition.namespace, generic))
                    .or_insert(definition.index);
            }
        }
        *self
            .ambiguous_type_names
            .lock()
            .expect("ambiguous_type_names poisoned") = ambiguous;
        *guard = Some(definitions);
    }

    /// C# `TypeDefinitionByName`（7074–7134）：`namespace.name` 精确查（顶层优先于嵌套），
    /// 再查泛型定义名，最后退回 `MatchUniqueType`。
    fn type_definition_by_name(&self, ty: &TypeKey) -> Option<i32> {
        use super::compiler_generated_names::CompilerGeneratedNames;
        self.ensure_type_definitions_index();
        let exact = format!("{}.{}", ty.namespace, ty.name);
        {
            let guard = self
                .type_definitions_by_name
                .lock()
                .expect("type_definitions_by_name poisoned");
            let definitions = guard.as_ref()?;
            if let Some(index) = definitions.get(&exact) {
                return Some(*index);
            }
            let canonical_name = CompilerGeneratedNames::generic_definition_name(&ty.name);
            if canonical_name.as_str() != ty.name.as_ref() {
                let canonical = format!("{}.{}", ty.namespace, canonical_name);
                if let Some(index) = definitions.get(&canonical) {
                    return Some(*index);
                }
            }
        }
        self.match_unique_type(ty).map(|fact| fact.value.index)
    }

    /// C# `DefinitionOfArity`（7051–7072）：键上写着 arity 个实参时，按名字找到的候选
    /// 个数对不上就换成叫这个名字、类型形参数等于 arity 的那一个。
    fn definition_of_arity(
        &self,
        found: Option<i32>,
        definition_key: &TypeKey,
        arity: i32,
    ) -> Option<i32> {
        if arity <= 0 {
            return found;
        }
        if let Some(index) = found
            && let Some(fact) = self.type_definition(index)
            && self.generic_parameter_count(fact.value.index) == arity
        {
            return found;
        }
        let mut sized: Vec<ProvenFact<TypeDefinition>> = self
            .types_named_like(definition_key)
            .into_iter()
            .filter(|ty| self.generic_parameter_count(ty.value.index) == arity)
            .collect();
        if sized.len() > 1 && !definition_key.assembly.is_empty() {
            let local: Vec<ProvenFact<TypeDefinition>> = sized
                .iter()
                .filter(|ty| {
                    Self::assembly_compatible(&ty.value.assembly_name, &definition_key.assembly)
                })
                .cloned()
                .collect();
            if !local.is_empty() {
                sized = local;
            }
        }
        match sized.len() {
            0 => found,
            1 => Some(sized[0].value.index),
            _ => None,
        }
    }

    /// C# `TypeDefinitionFor`（7037–7041）。
    pub(crate) fn type_definition_for(&self, ty: &TypeKey) -> Option<i32> {
        let named = self.type_definition_by_name(ty);
        if ty.is_constructed() {
            self.definition_of_arity(named, &ty.definition(), ty.arguments().len() as i32)
        } else {
            named
        }
    }

    /// C# `TypeIsOrDerivesFrom`（6084–6093）：引用按类型链比。
    fn type_is_or_derives_from(&self, field_type: &TypeKey, expected: &TypeKey) -> bool {
        if field_type == expected {
            return true;
        }
        if let (Some(index), Some(expected_index)) =
            (self.type_definition_for(field_type), self.type_definition_for(expected))
        {
            return self
                .type_chain_indices_layout(index)
                .contains(&expected_index);
        }
        false
    }

    /// C# `FieldMatchesExpected`（5920–5945）。
    fn field_matches_expected(&self, field: &FieldDefinition, expected: &TypeConstraint) -> bool {
        let Some(index) = field.type_index else {
            return false;
        };
        let field_type = self.resolve_type(index, &EvidenceSet::empty(), 0);
        match expected {
            TypeConstraint::ManagedReference {
                ty: Some(expected_reference),
                ..
            } => managed_type_of(&field_type)
                .is_some_and(|field_key| self.type_is_or_derives_from(&field_key, expected_reference)),
            TypeConstraint::Integer { width, .. } => {
                matches!(&field_type, TypeConstraint::Integer { width: candidate, .. } if *candidate == *width)
            }
            TypeConstraint::Float { width, .. } => {
                matches!(&field_type, TypeConstraint::Float { width: candidate, .. } if *candidate == *width)
            }
            TypeConstraint::Enum { .. } => {
                matches!(&field_type, TypeConstraint::Enum { .. } | TypeConstraint::Integer { .. })
            }
            _ => false,
        }
    }

    /// C# `ExpectedTypeOfUse`（5948–6082）：从载入值的用法反推期望类型。
    fn expected_type_of_use(
        &self,
        method: &SsaMethod,
        use_op: &SsaOperation,
        value: SsaValueId,
        depth: i32,
    ) -> Option<TypeConstraint> {
        match use_op.opcode {
            MachineOpcode::Return => {
                let found = self.find_method_at(method.entry_address)?;
                let return_type = found.value.return_type_index?;
                Some(self.resolve_type(return_type, &use_op.evidence, 0))
            }
            MachineOpcode::Store => {
                let value_index = attribute_int(use_op, "valueInput")?;
                let index = usize::try_from(value_index).ok()?;
                if use_op.inputs.get(index).copied() != Some(value) {
                    return None;
                }
                let binding = self.resolve_field_at(method, use_op, depth + 1)?;
                binding.value.field_type.clone()
            }
            MachineOpcode::Call => {
                let resolved = match self.call_resolver() {
                    Some(resolver) => resolver.resolve_call(method, use_op),
                    None => <Self as ICallTargetResolver>::resolve_call(self, method, use_op),
                };
                let Some(resolved) = resolved else {
                    // 直调解析不出：退回按调用目标地址找方法定义，拿声明类型当期望类型。
                    let target = try_attribute_address(use_op)?;
                    if let Some(callee) = self.find_method_at(Some(target)) {
                        return Some(self.resolve_type(
                            callee.value.declaring_type_index,
                            &callee.evidence,
                            0,
                        ));
                    }
                    // 与流水线同一张目录表：script.json 的全镜像地址记录 → 方法定义。
                    if let Some(records) = self.script_targets_at(target) {
                        let token_index = self.methods_by_token_and_image();
                        for (record_image, record_token) in records.iter() {
                            if let Some(scripted) =
                                token_index.get(&(record_image.to_string(), *record_token))
                            {
                                return Some(self.resolve_type(
                                    scripted.value.declaring_type_index,
                                    &scripted.evidence,
                                    0,
                                ));
                            }
                        }
                    }
                    let _ = self.methods_by_address_multi();
                    return None;
                };
                // 载入值用作接收者：不给约束（留给槽位约束）。
                if resolved.value.method.is_some()
                    && let Some(receiver_index) = attribute_int(use_op, "addressInput")
                    && receiver_index >= 0
                    && (receiver_index as usize) < use_op.inputs.len()
                    && use_op.inputs[receiver_index as usize] == value
                {
                    return None;
                }
                let mut parameter_index = 0usize;
                for input_index in resolved.value.argument_input_indices.iter() {
                    if *input_index >= 0
                        && (*input_index as usize) < use_op.inputs.len()
                        && use_op.inputs[*input_index as usize] == value
                    {
                        return resolved
                            .value
                            .parameter_types
                            .get(parameter_index)
                            .cloned();
                    }
                    parameter_index += 1;
                }
                None
            }
            _ => None,
        }
    }

    /// C# `TryDisambiguateByUses`（5869–5910）：多候选字段按载入值的用法反推期望类型
    /// （返回值 / 被写字段 / 调用实参），只留下类型与用法相容的那个。
    fn try_disambiguate_by_uses(
        &self,
        method: &SsaMethod,
        operation: &SsaOperation,
        depth: i32,
        candidates: Vec<ProvenFact<FieldDefinition>>,
    ) -> Option<Vec<ProvenFact<FieldDefinition>>> {
        if operation.opcode != MachineOpcode::Load || operation.outputs.is_empty() {
            return None;
        }
        let loaded = operation.outputs[0];
        let mut uses: Vec<&SsaOperation> = Vec::new();
        for block in method.blocks.values() {
            for op in block.operations.iter() {
                if op.inputs.iter().any(|input| *input == loaded) {
                    uses.push(op);
                }
            }
        }
        if uses.is_empty() {
            return None;
        }
        let mut surviving = candidates;
        for use_op in uses {
            if surviving.len() <= 1 {
                break;
            }
            let Some(expected) = self.expected_type_of_use(method, use_op, loaded, depth) else {
                continue;
            };
            let narrowed: Vec<ProvenFact<FieldDefinition>> = surviving
                .iter()
                .filter(|candidate| self.field_matches_expected(&candidate.value, &expected))
                .cloned()
                .collect();
            if !narrowed.is_empty() {
                surviving = narrowed;
            }
        }
        if surviving.len() == 1 {
            Some(surviving)
        } else {
            None
        }
    }

    /// 多候选字段消歧：收集位移 `offset` 上声明在 `declaring` 自身、祖先或后代上的实例字段，
    /// 先按访问宽度筛，再用 [`Self::try_disambiguate_by_uses`] 按用法收窄，唯一命中才认。
    fn resolve_field_by_candidates(
        &self,
        method: &SsaMethod,
        operation: &SsaOperation,
        declaring: &TypeKey,
        offset: i64,
        depth: i32,
    ) -> Option<InstanceFieldBinding> {
        let declaring_index = self.type_definition_for(declaring)?;
        let matched = self.instance_fields_at_core(offset);
        let mut candidates = self.candidates_for(&matched, Some(declaring), false);
        let _ = declaring_index;
        if candidates.is_empty() {
            return None;
        }
        if candidates.len() > 1
            && let Some(access_size) = attribute_int(operation, "size")
            && access_size > 0
        {
            let narrowed: Vec<ProvenFact<FieldDefinition>> = candidates
                .iter()
                .filter(|candidate| {
                    let width = candidate
                        .value
                        .type_index
                        .map(|index| {
                            stored_width_of(
                                &self.resolve_type(index, &candidate.evidence, 0),
                                self,
                            )
                        })
                        .unwrap_or(0);
                    width as i64 == access_size
                })
                .cloned()
                .collect();
            if !narrowed.is_empty() {
                candidates = narrowed;
            }
        }
        if candidates.len() > 1
            && let Some(narrowed) =
                self.try_disambiguate_by_uses(method, operation, depth, candidates.clone())
        {
            candidates = narrowed;
        }
        if candidates.len() != 1 {
            return None;
        }
        let chosen = candidates.into_iter().next()?;
        let owner_key = self.type_key_for(chosen.value.declaring_type_index)?;
        let mut key = FieldKey::new(owner_key, chosen.value.name.clone());
        if let Some(token) = chosen.value.token {
            key = key.with_token(token);
        }
        let ty = chosen
            .value
            .type_index
            .map(|index| self.resolve_type(index, &chosen.evidence, 0))
            .unwrap_or_else(|| TypeConstraint::unknown(EvidenceSet::empty()));
        Some(InstanceFieldBinding { key, ty })
    }

    /// C# `IsIl2CppClassLayoutOffset`（5793–5810）。
    fn is_il2cpp_class_layout_offset(&self, offset: i64) -> bool {
        let Some(layout) = self.runtime_layout() else {
            return false;
        };
        offset == layout.static_fields
            || layout.class_rgctx_data == Some(offset)
            || layout.cast_class == Some(offset)
            || layout.type_hierarchy == Some(offset)
            || layout.type_hierarchy_depth == Some(offset)
            || layout.stack_slot_size == Some(offset)
            || layout.interface_dispatch.as_ref().is_some_and(|dispatch| {
                offset == dispatch.interface_offsets_count
                    || offset == dispatch.interface_offsets
                    || offset == dispatch.vtable
            })
    }

    /// C# `IsImageAddressDerived`（6857–6905）：值是镜像里的编译期常量（adrp 页、usage 槽、
    /// rodata）或由它加减常量得到的地址。
    fn is_image_address_derived(&self, method: &SsaMethod, value: SsaValueId) -> bool {
        let mut current = value;
        for _ in 0..6 {
            if method
                .values
                .get(&current)
                .is_some_and(|v| v.constant.is_some())
            {
                return true;
            }
            let Some(produced) = self.definition_op(method, current) else {
                return false;
            };
            if produced.opcode == MachineOpcode::Address && try_attribute_address(produced).is_some()
            {
                return true;
            }
            if produced.opcode == MachineOpcode::Copy && produced.inputs.len() == 1 {
                current = produced.inputs[0];
                continue;
            }
            if !matches!(produced.opcode, MachineOpcode::Add | MachineOpcode::Subtract)
                || produced.inputs.len() != 2
            {
                return false;
            }
            let mut next: Option<SsaValueId> = None;
            let mut constants = 0;
            for input in produced.inputs.iter() {
                if method
                    .values
                    .get(input)
                    .is_some_and(|v| v.constant.is_some())
                {
                    constants += 1;
                    continue;
                }
                if next.is_some() {
                    return false;
                }
                next = Some(*input);
            }
            match next {
                Some(operand) => current = operand,
                None => return constants == 2,
            }
        }
        false
    }

    fn is_stack_pointer_derived(&self, method: &SsaMethod, value: SsaValueId) -> bool {
        let mut current = value;
        for _ in 0..4 {
            let Some(val) = method.values.get(&current) else {
                return false;
            };
            if matches!(val.variable.as_ref(), "sp" | "wsp" | "x29") {
                return true;
            }
            let Some(producer) = self.definition_op(method, current) else {
                return false;
            };
            if !matches!(
                producer.opcode,
                MachineOpcode::Add | MachineOpcode::Subtract
            ) || producer.inputs.len() != 2
            {
                return false;
            }
            let mut next: Option<SsaValueId> = None;
            for input in producer.inputs.iter() {
                if method.values.get(input).and_then(|v| v.constant).is_none() {
                    if next.is_some() {
                        return false;
                    }
                    next = Some(*input);
                }
            }
            match next {
                Some(id) => current = id,
                None => return false,
            }
        }
        false
    }

    fn is_object_header_read(&self, method: &SsaMethod, value: SsaValueId) -> bool {
        let Some(producer) = self.producer_op(method, value) else {
            return false;
        };
        producer.opcode == MachineOpcode::Load && attribute_int(producer, "displacement") == Some(0)
    }

    /// C# `IsNonZeroInteriorAddress`（6355–6389）。
    fn is_non_zero_interior_address(&self, method: &SsaMethod, value: SsaValueId) -> bool {
        let origin = self.origin_value(method, value);
        let Some(definition) = self.definition_op(method, origin) else {
            return false;
        };
        match definition.opcode {
            MachineOpcode::Add if definition.inputs.len() == 2 => {
                Self::constant_long(method, definition.inputs[1]).is_some_and(|delta| delta != 0)
                    || Self::constant_long(method, definition.inputs[0])
                        .is_some_and(|delta| delta != 0)
            }
            MachineOpcode::Subtract if definition.inputs.len() == 2 => {
                Self::constant_long(method, definition.inputs[1]).is_some_and(|delta| delta != 0)
            }
            MachineOpcode::Load | MachineOpcode::Store => {
                definition.outputs.last().copied() == Some(origin)
                    && attribute_int(definition, "writeback-offset").is_some_and(|delta| delta != 0)
            }
            MachineOpcode::Phi if !definition.phi_inputs.is_empty() => definition
                .phi_inputs
                .iter()
                .all(|arm| {
                    self.arm_constant_offset(method, arm.value)
                        .is_some_and(|(delta, _)| delta != 0)
                }),
            _ => false,
        }
    }

    /// C# `ConstantLong`（6468–6471）。
    fn constant_long(method: &SsaMethod, id: SsaValueId) -> Option<i64> {
        method.values.get(&id).and_then(|v| v.constant).map(|bits| bits as i64)
    }

    /// C# `ArmConstantOffset`（6405–6466）：φ 臂上的「宿主 + 常量步进」形态。
    fn arm_constant_offset(
        &self,
        method: &SsaMethod,
        arm: SsaValueId,
    ) -> Option<(i64, SsaValueId)> {
        let mut current = arm;
        let mut delta: i64 = 0;
        for _ in 0..8 {
            let Some(definition) = self.definition_op(method, current) else {
                break;
            };
            if definition.opcode == MachineOpcode::Copy && definition.inputs.len() == 1 {
                current = definition.inputs[0];
                continue;
            }
            if matches!(definition.opcode, MachineOpcode::Load | MachineOpcode::Store)
                && definition.outputs.last().copied() == Some(current)
                && let Some(writeback_delta) = attribute_int(definition, "writeback-offset")
                && writeback_delta != 0
                && let Some(base) = attribute_int(definition, "addressInput")
                && base >= 0
                && (base as usize) < definition.inputs.len()
            {
                delta += writeback_delta;
                current = definition.inputs[base as usize];
                continue;
            }
            if definition.opcode == MachineOpcode::Subtract
                && definition.inputs.len() == 2
                && let Some(sub_right) = Self::constant_long(method, definition.inputs[1])
            {
                delta -= sub_right;
                current = definition.inputs[0];
                continue;
            }
            if definition.opcode != MachineOpcode::Add || definition.inputs.len() != 2 {
                break;
            }
            let (next, step) = if let Some(right) = Self::constant_long(method, definition.inputs[1])
            {
                (definition.inputs[0], right)
            } else if let Some(left) = Self::constant_long(method, definition.inputs[0]) {
                (definition.inputs[1], left)
            } else {
                break;
            };
            delta += step;
            current = next;
        }
        (delta > 0).then_some((delta, current))
    }

    /// C# `DeclaredTypeOfHost`（6391–6403）：地址链宿主的声明类型。
    fn declared_type_of_host(
        &self,
        method: &SsaMethod,
        host: SsaValueId,
        depth: i32,
    ) -> Option<TypeKey> {
        if let Some(ty) = self.known_type(method, host)
            && matches!(
                ty,
                TypeConstraint::ManagedValue { .. } | TypeConstraint::ManagedReference { .. }
            )
        {
            return managed_type_of(&ty);
        }
        self.parameter_declaring_type(method, host)
            .or_else(|| self.receiver_declaring_type(method, host))
            .or_else(|| self.loaded_field_type(method, host, depth + 1))
    }

    /// C# `DecomposeStructAddress`（6150–6290）：值类型 / 结构体引用宿主被提前算成地址的
    /// 还原（Add/Sub 常量、回写输出、φ 各臂同宿主同位移）。返回 (宿主, 总位移, 宿主类型)。
    fn decompose_struct_address_owned(
        &self,
        method: &SsaMethod,
        address: SsaValueId,
        offset: i64,
        depth: i32,
    ) -> Option<(SsaValueId, i64, TypeKey)> {
        let mut current = address;
        let mut delta: i64 = 0;
        for _ in 0..8 {
            let Some(definition) = self.definition_op(method, current) else {
                break;
            };
            if definition.opcode == MachineOpcode::Copy && definition.inputs.len() == 1 {
                current = definition.inputs[0];
                continue;
            }
            // 预/后索引回写：`ldr x0, [x3, #72]!` 里 x3 的新值就是「旧值 + 72」。
            if matches!(definition.opcode, MachineOpcode::Load | MachineOpcode::Store)
                && definition.outputs.last().copied() == Some(current)
                && let Some(writeback_delta) = attribute_int(definition, "writeback-offset")
                && writeback_delta != 0
                && let Some(base) = attribute_int(definition, "addressInput")
                && base >= 0
                && (base as usize) < definition.inputs.len()
            {
                delta += writeback_delta;
                current = definition.inputs[base as usize];
                continue;
            }
            if definition.opcode == MachineOpcode::Phi {
                let mut merged: Option<i64> = None;
                let mut arm_host: Option<TypeKey> = None;
                let mut shared_base: Option<SsaValueId> = None;
                let mut same_base = true;
                for arm in definition.phi_inputs.iter() {
                    let (arm_delta, arm_base) = self.arm_constant_offset(method, arm.value)?;
                    let host_key = self.declared_type_of_host(method, arm_base, depth)?;
                    if let Some(seen) = merged
                        && seen != arm_delta
                    {
                        return None;
                    }
                    if let Some(existing) = &arm_host
                        && *existing != host_key
                    {
                        return None;
                    }
                    let canonical_base = self.origin_value(method, arm_base);
                    same_base &= shared_base.is_none() || shared_base == Some(canonical_base);
                    shared_base = Some(canonical_base);
                    merged = Some(arm_delta);
                    arm_host = Some(host_key);
                }
                let merged_delta = merged?;
                let host_key = arm_host?;
                if !same_base {
                    return None;
                }
                let host = shared_base?;
                return Some((host, offset + merged_delta, host_key));
            }
            if definition.opcode == MachineOpcode::Subtract
                && definition.inputs.len() == 2
                && let Some(sub_right) = Self::constant_long(method, definition.inputs[1])
            {
                delta -= sub_right;
                current = definition.inputs[0];
                continue;
            }
            if definition.opcode != MachineOpcode::Add || definition.inputs.len() != 2 {
                break;
            }
            let (next, step) = if let Some(right) = Self::constant_long(method, definition.inputs[1])
            {
                (definition.inputs[0], right)
            } else if let Some(left) = Self::constant_long(method, definition.inputs[0]) {
                (definition.inputs[1], left)
            } else {
                break;
            };
            delta += step;
            current = next;
        }
        if delta == 0 {
            return None;
        }
        let declared_host = self.declared_type_of_host(method, current, depth)?;
        Some((current, offset + delta, declared_host))
    }

    /// C# `LoadedFieldType`（5550–5571）：接收者本身是一次认得出的字段读时，宿主类型
    /// 就是那个字段的类型（`a.b.c` 链上逐跳靠前一跳的结果）。
    fn loaded_field_type(&self, method: &SsaMethod, value: SsaValueId, depth: i32) -> Option<TypeKey> {
        self.loaded_field_type_core(method, value, depth)
    }

    /// C# `LoadedWordType`（5573–5589）：读出来的是字段的字节，不是字段的地址。
    fn loaded_word_type(
        &self,
        load: &SsaOperation,
        value: SsaValueId,
        binding: &FieldOffsetBinding,
    ) -> Option<TypeKey> {
        let lane = load
            .outputs
            .iter()
            .position(|output| *output == value)
            .map(|index| index as i32)
            .unwrap_or(-1);
        if let Some(TypeConstraint::ManagedValue { ty: value_type, .. }) = &binding.field_type {
            let size = attribute_int(load, "size").unwrap_or(0);
            let is_pair = load
                .attributes
                .as_ref()
                .is_some_and(|attributes| attributes.keys().any(|key| key.as_ref() == "pair"));
            let lane_width = if is_pair { size / 2 } else { size };
            if lane >= 0 && lane_width == 8 {
                return match self.reference_word_of(value_type, (lane as i64) * 8) {
                    Some(TypeConstraint::ManagedReference { ty: Some(pointee), .. }) => Some(pointee),
                    _ => None,
                };
            }
            return None;
        }
        let field_type = binding.field_type.as_ref()?;
        if lane <= 0 {
            return managed_type_of(field_type);
        }
        self.find_instance_field_core(
            &binding.field.declaring_type,
            binding.offset + (lane as i64) * 8,
            None,
        )
        .and_then(|next| managed_type_of(&next.ty))
    }

    /// C# `LoadedFieldTypeCore`（5591–5672）。
    fn loaded_field_type_core(
        &self,
        method: &SsaMethod,
        value: SsaValueId,
        depth: i32,
    ) -> Option<TypeKey> {
        if depth >= FIELD_CHAIN_LIMIT {
            return None;
        }
        let producer = self.producer_op(method, value)?;
        if producer.opcode == MachineOpcode::Load {
            // 回写输出是地址，不是读出来的值。
            if producer.outputs.last().copied() == Some(value)
                && producer
                    .attributes
                    .as_ref()
                    .is_some_and(|attributes| {
                        attributes
                            .keys()
                            .any(|key| key.as_ref() == "writeback-offset")
                    })
            {
                return None;
            }
            let binding = self.resolve_field_at(method, producer, depth + 1)?;
            if !binding.can_rewrite() {
                return None;
            }
            return self.loaded_word_type(producer, value, &binding.value);
        }
        // 地址经 φ 汇合：各臂都是从【同一个字段】加载出来的指针（两条路各读一遍、
        // 汇合后一起用）。按相等网（`PhiWeb`）各来源传出来的类型一致就取它；不一致
        // 说明信息不足，宁可不认。
        if producer.opcode == MachineOpcode::Phi {
            return PhiWeb::try_agree::<
                TypeKey,
                _,
                _,
                fn(&TypeKey, &TypeKey) -> bool,
                fn(&TypeKey, &TypeKey) -> TypeKey,
            >(
                value,
                |id| self.producer_op(method, id).cloned(),
                |source, _| match self.loaded_field_type(method, source, depth + 1) {
                    Some(found) => PhiWebStep::known(found),
                    None => PhiWebStep::unknown(),
                },
                |left, right| left == right,
                None,
            );
        }
        None
    }

    /// C# `GenericInstanceField`（4387–4419）：闭泛型实例布局上起点正好在 offset 的字段。
    fn generic_instance_field(
        &self,
        operation: &SsaOperation,
        layout: &GenericValueLayoutInfo,
        offset: i64,
        receiver_index: i32,
        value_index: Option<i32>,
        decomposed_base: Option<SsaValueId>,
        instance: Option<&TypeKey>,
    ) -> Option<ProvenFact<FieldOffsetBinding>> {
        let placed = layout.fields.iter().find(|field| field.offset == offset)?;
        let owner = instance
            .cloned()
            .or_else(|| self.type_key_for(layout.definition.index))
            .unwrap_or_else(|| self.layout_declaring_type_key(&layout.definition));
        let mut key = FieldKey::new(owner, placed.field.name.clone());
        if let Some(token) = placed.field.token {
            key = key.with_token(token);
        }
        Some(ProvenFact::new(
            FieldOffsetBinding {
                field: key,
                offset,
                is_static: false,
                receiver_input_index: Some(receiver_index),
                value_input_index: value_index,
                field_type: Some(placed.ty.clone()),
                base_receiver: decomposed_base,
                stored_width: placed.size as i32,
            },
            EvidenceConfidence::Fact,
            operation.evidence.clone(),
        ))
    }

    fn unique_descendant_field_at(
        &self,
        declaring: &TypeKey,
        offset: i64,
    ) -> Option<InstanceFieldBinding> {
        // 以前对每个类型重建 TypeKey 走 SupertypesOfKey（→ MatchUniqueType → 全表 TypesMatching
        // 扫描），10k 类型 × 20ms = 200s+。声明类型解析一次下标，候选用类型链下标判断。
        let declaring_index = self.type_definition_for(declaring)?;
        // 候选类型只可能是「在 offset 上有实例字段」的那些：直接查按偏移分组的字段表，
        // 不再对整张类型表逐个扫字段（每个类型 × 每个字段都要锁一次 reference_instance_offsets）。
        let matched = self.fields_at_stored_offset(offset);
        let mut seen: rustc_hash::FxHashSet<i32> = rustc_hash::FxHashSet::default();
        let mut found: Option<InstanceFieldBinding> = None;
        for field in &matched {
            let type_index = field.value.declaring_type_index;
            if type_index == declaring_index || !seen.insert(type_index) {
                continue;
            }
            if !self.type_chain_indices_layout(type_index).contains(&declaring_index) {
                continue;
            }
            let Some(definition) = self.type_definition(type_index) else {
                continue;
            };
            let Some(binding) = self.find_instance_field_in_definition(&definition.value, offset)
            else {
                continue;
            };
            if found.is_some() {
                return None;
            }
            found = Some(binding);
        }
        found
    }
}

fn _resolve_field_note() {
    // NOTE(port): 泛型实例布局分支（GenericInstanceField / ArgumentDependentLayout，
    // F5）与 CensusBump 计数未移植；phi 分解只认各臂同根同偏移
    // （`loaded_field_type_core` 已按 `PhiWeb::try_agree` 走全等网）。
}

impl FactDbSemanticAdapters {
    /// C# `UsageProducedBy`：φ 按相等网看各来源，全落在同一个 usage 槽才算。
    pub(crate) fn usage_produced_by(
        &self,
        method: &SsaMethod,
        value: SsaValueId,
        evidence: &mut EvidenceSet,
        visited: &mut rustc_hash::FxHashSet<SsaValueId>,
    ) -> Option<ProvenFact<super::fact_db_semantic_adapters_runtime::UsageFact>> {
        if !visited.insert(value) {
            return None;
        }
        let producer = self.producer_op(method, value)?;
        if producer.opcode == MachineOpcode::Phi && !producer.phi_inputs.is_empty() {
            let mut agreed: Option<
                ProvenFact<super::fact_db_semantic_adapters_runtime::UsageFact>,
            > = None;
            for input in producer.phi_inputs.iter() {
                let found = self.usage_produced_by(method, input.value, evidence, visited)?;
                match &agreed {
                    None => agreed = Some(found),
                    Some(existing)
                        if existing.value.kind == found.value.kind
                            && existing.value.index == found.value.index => {}
                    Some(_) => return None,
                }
            }
            return agreed;
        }
        for slot in candidate_slots(method, producer) {
            if let Some((found, _)) = self.try_resolve_usage_at(slot, evidence) {
                return Some(found);
            }
        }
        None
    }

    /// C# `TryResolveRgctxUsage`：当前方法的 method rgctx_data[i] 读。
    /// Constrained 槽的 `DataIndex` 经 `RgctxBinder::decoded_constrained_method` 解包成
    /// `(usage, called)`；非当前方法的表走 `usage_owned_rgctx_method`。
    fn try_resolve_rgctx_usage(
        &self,
        method: &SsaMethod,
        operation: &SsaOperation,
    ) -> Option<ProvenFact<MetadataUsageBinding>> {
        if operation.opcode != MachineOpcode::Load || operation.outputs.len() != 1 {
            return None;
        }
        let layout = self.runtime_layout()?;
        let pointer = layout.pointer_size;
        if pointer <= 0 {
            return None;
        }
        let address_index = attribute_int(operation, "addressInput").unwrap_or(0);
        let address_id = usize::try_from(address_index)
            .ok()
            .and_then(|i| operation.inputs.get(i).copied())?;
        let slot_offset = self.rgctx_slot_offset(method, address_id)?;
        let slot_index = i32::try_from(slot_offset / pointer).ok()?;
        // C# `TryRgctxSlotLoad` 分流：rgctx 不是当前方法自己的 MethodInfo* 的表时，
        // 走调用方 MethodInfo* 那条（`UsageOwnedRgctxMethod`）。
        if !self.is_current_method_rgctx(method, address_id)
            && let Some(owned) =
                self.usage_owned_rgctx_method(method, operation, address_id, slot_index)
        {
            return Some(owned);
        }
        let token = method.method.token?;
        let module = self.method_rgctx_module(method);
        let entry = self
            .facts()
            .try_get_rgctx(Some(&module), token, slot_index)?;
        if !entry.can_rewrite() {
            return None;
        }
        let slot = &entry.value;
        let context = super::fact_db_semantic_adapters_runtime::resolve_method_rgctx_context(
            self,
            &method.method,
        );
        let binding = match slot.kind {
            khymics_frontend::metadata::fact_models::il2cpp_rgctx_data_type::METHOD => {
                super::fact_db_semantic_adapters_runtime::generic_method_usage_binding(
                    self,
                    slot.data_index,
                    context.as_ref(),
                )
            }
            khymics_frontend::metadata::fact_models::il2cpp_rgctx_data_type::CONSTRAINED => {
                use khymics_frontend::metadata::metadata_usage::{
                    MetadataUsage, MetadataUsageKind as NativeKind,
                };
                let (usage, called) =
                    khymics_frontend::metadata::rgctx_binder::decoded_constrained_method(
                        slot.data_index,
                        self.facts().metadata_version(),
                    )?;
                let index = u32::try_from(called).ok()?;
                let binding = if usage == NativeKind::GenericMethod {
                    match context.as_ref() {
                        Some(scope) => self.generic_method_usage(index, Some(scope)),
                        None => {
                            super::fact_db_semantic_adapters_runtime::create_usage_binding(
                                self,
                                &MetadataUsage::new(usage, index, 0),
                            )
                        }
                    }
                } else {
                    super::fact_db_semantic_adapters_runtime::create_usage_binding(
                        self,
                        &MetadataUsage::new(usage, index, 0),
                    )
                };
                let mut binding = Self::with_method_token(binding);
                binding.constrained_call = true;
                Some(binding)
            }
            khymics_frontend::metadata::fact_models::il2cpp_rgctx_data_type::FIELD_OFFSET => {
                super::fact_db_semantic_adapters_runtime::field_offset_rgctx_binding_pub(
                    self,
                    slot,
                    context.as_ref(),
                )
            }
            _ => None,
        }?;
        if binding.ty.is_none() && binding.method.is_none() && binding.field.is_none() {
            return None;
        }
        let evidence = operation.evidence.union(&entry.evidence);
        // C# `if (binding.ConstrainedCall) evidence = RgctxTypeFolding.ConstrainedEvidence(evidence);`
        let evidence = if binding.constrained_call {
            super::rgctx_type_folding::RgctxTypeFolding::constrained_evidence(&evidence)
        } else {
            evidence
        };
        Some(ProvenFact::new(binding, entry.confidence, evidence))
    }

    /// C# `UsageOwnedRgctxMethod`（5235–5254 行）+ `UsageRgctxInstance`（5260 行起）
    /// + `IsCurrentMethodRgctx`：内联体里 `rgctx` 来自调用方已构造的 `MethodInfo*`
    /// 时，用那个方法键去 `MethodRgctxEntry` 取表。`_usageRgctxDepth >= 4` 防递归。
    /// NOTE(port): C# 经 `PhiWeb.TryAgree` 穿 φ/同值链；此处以 `producer_op` 的
    /// 直达定义近似（Load + `method_info_rgctx_data` 位移 + 地址输入非当前方法），
    /// φ 汇合的 rgctx 值认不出（漏判面比 C# 小一圈，证据不伪造）。
    fn usage_owned_rgctx_method(
        &self,
        method: &SsaMethod,
        operation: &SsaOperation,
        rgctx: SsaValueId,
        index: i32,
    ) -> Option<ProvenFact<MetadataUsageBinding>> {
        let owned = self.usage_rgctx_instance(method, rgctx)?;
        let entry = self.method_rgctx_entry_object(&owned, index)?;
        if entry.kind != super::runtime_structure_facts::RuntimeObjectKind::Method {
            return None;
        }
        let evidence = operation
            .evidence
            .add(khymics_core::evidence::EvidenceRef::new(
                khymics_core::evidence::EvidenceSourceKind::Registration,
                khymics_core::evidence::EvidenceConfidence::Fact,
                "codegen.rgctx-slot",
                format!("{owned} RGCTX[{index}](调用方 MethodInfo)"),
            ));
        Some(ProvenFact::new(
            entry.binding,
            khymics_core::evidence::EvidenceConfidence::Fact,
            evidence,
        ))
    }

    /// C# `IsCurrentMethodRgctx`：rgctx 是否当前方法的 MethodInfo* 的 rgctx_data。
    pub(crate) fn is_current_method_rgctx(&self, method: &SsaMethod, rgctx: SsaValueId) -> bool {
        let Some(offset) = self.runtime_layout().and_then(|l| l.method_info_rgctx_data) else {
            return false;
        };
        let Some(producer) = self.producer_op(method, rgctx) else {
            return false;
        };
        if producer.opcode != MachineOpcode::Load
            || attribute_int(producer, "displacement") != Some(offset)
        {
            return false;
        }
        let Some(method_info) = address_input_of(producer) else {
            return false;
        };
        self.is_current_method_info(method, method_info)
    }

    /// C# `UsageRgctxInstance`：穿过 `rgctx_data` 那次 Load 找到 MethodInfo* 的
    /// 宿主方法键（已构造的）。
    pub(crate) fn usage_rgctx_instance(
        &self,
        method: &SsaMethod,
        rgctx: SsaValueId,
    ) -> Option<MethodKey> {
        let offset = self
            .runtime_layout()
            .and_then(|l| l.method_info_rgctx_data)?;
        if !USAGE_RGCTX_DEPTH.with(|depth| {
            let current = depth.get();
            if current >= 4 {
                return false;
            }
            depth.set(current + 1);
            true
        }) {
            return None;
        }
        let result = (|| {
            let producer = self.producer_op(method, rgctx)?;
            if producer.opcode != MachineOpcode::Load
                || attribute_int(producer, "displacement") != Some(offset)
            {
                return None;
            }
            let method_info = address_input_of(producer)?;
            if self.is_current_method_info(method, method_info) {
                return None;
            }
            let owner_producer = self.producer_op(method, method_info)?;
            let binding = self.resolve_usage(method, owner_producer)?;
            if binding.value.is_slot_address {
                return None;
            }
            let owner = binding.value.method?;
            owner.token?;
            (owner.is_constructed() || owner.declaring_type.is_constructed()).then_some(owner)
        })();
        USAGE_RGCTX_DEPTH.with(|depth| depth.set(depth.get() - 1));
        result
    }

    /// C# `IsCurrentMethodInfo` + `OriginThroughInit` + `RuntimeMethodValueOf`：
    /// 值穿过 `InitRgctxFromCodegenSlow` 调用仍认回当前方法的运行时方法值。
    pub(crate) fn is_current_method_info(&self, method: &SsaMethod, value: SsaValueId) -> bool {
        let Some(runtime_method) = self.runtime_method_value_of(method) else {
            return false;
        };
        self.origin_through_init(method, runtime_method) == self.origin_through_init(method, value)
    }

    fn runtime_method_value_of(&self, method: &SsaMethod) -> Option<SsaValueId> {
        self.describe_method(method).runtime_method_value
    }

    fn origin_through_init(&self, method: &SsaMethod, mut value: SsaValueId) -> SsaValueId {
        for _ in 0..16 {
            let Some(definition) = self.producer_op(method, value) else {
                return value;
            };
            if definition.opcode == MachineOpcode::Copy && definition.inputs.len() == 1 {
                value = definition.inputs[0];
                continue;
            }
            if definition.opcode == MachineOpcode::Call
                && let Some(passed) = self.passed_first_argument(method, definition)
            {
                value = passed;
                continue;
            }
            return value;
        }
        value
    }

    /// C# `PassedFirstArgument`：调用点证据地址证明被调方原样返回 x0 时，交进去的 x0 值。
    pub(crate) fn passed_first_argument(
        &self,
        method: &SsaMethod,
        call: &SsaOperation,
    ) -> Option<SsaValueId> {
        if call.opcode != MachineOpcode::Call {
            return None;
        }
        let site = call
            .evidence
            .items()
            .iter()
            .find_map(|item| item.address_start)?;
        if !self.call_returns_first_argument_value(site) {
            return None;
        }
        call.inputs.iter().copied().find(|input| {
            method
                .values
                .get(input)
                .is_some_and(|v| v.variable.as_ref() == "x0")
        })
    }

    /// NOTE(port): C# 的 `AddressInput` 助手在本文件以自由函数 `address_input_of`
    /// 落地（见文件尾部 trait-body helpers 段）。

    fn method_rgctx_module(&self, method: &SsaMethod) -> String {
        let assembly = &method.method.declaring_type.assembly;
        if !assembly.trim().is_empty() {
            return assembly.to_string();
        }
        self.match_unique_type(&method.method.declaring_type)
            .map(|d| d.value.assembly_name.to_string())
            .unwrap_or_default()
    }

    /// 顺地址链累计位移，找到 rgctx_data 基址那次 Load 的总位移（字节）。
    fn rgctx_slot_offset(&self, method: &SsaMethod, address: SsaValueId) -> Option<i64> {
        let layout = self.runtime_layout()?;
        let rgctx_displacements = [layout.method_info_rgctx_data, layout.class_rgctx_data];
        let mut current = address;
        let mut accumulated: i64 = 0;
        for _ in 0..16 {
            let producer = self.producer_op(method, current)?;
            match producer.opcode {
                MachineOpcode::Add | MachineOpcode::Subtract => {
                    let sign = if producer.opcode == MachineOpcode::Add {
                        1
                    } else {
                        -1
                    };
                    let mut advanced = false;
                    for (base_pos, const_pos) in [(0usize, 1usize), (1usize, 0usize)] {
                        let (Some(base_id), Some(const_id)) = (
                            producer.inputs.get(base_pos),
                            producer.inputs.get(const_pos),
                        ) else {
                            continue;
                        };
                        let Some(constant) = method.values.get(const_id).and_then(|v| v.constant)
                        else {
                            continue;
                        };
                        accumulated += sign * constant as i64;
                        current = *base_id;
                        advanced = true;
                        break;
                    }
                    if !advanced {
                        return None;
                    }
                }
                MachineOpcode::Load => {
                    let displacement = attribute_int(producer, "displacement").unwrap_or(0);
                    let total = accumulated + displacement;
                    return rgctx_displacements
                        .into_iter()
                        .flatten()
                        .find_map(|base| (total >= base).then_some(total - base));
                }
                _ => return None,
            }
        }
        None
    }
}

/// C# `FactDbSemanticAdapters.cs` 小工具批（1276–9918 段）。
impl FactDbSemanticAdapters {
    /// C# `TypeDefinitionOf`（1276–1280）。
    pub(crate) fn type_definition_of(&self, key: &TypeKey) -> Option<ProvenFact<TypeDefinition>> {
        let types = self.types_matching(key, None);
        if types.len() == 1 {
            types.into_iter().next()
        } else {
            None
        }
    }

    /// C# `IsEnumTypedField`（578–592）。
    pub(crate) fn is_enum_typed_field(&self, ty: &TypeConstraint) -> bool {
        self.is_enum_value(ty).unwrap_or(false)
    }

    /// C# `AreDistinctMetadataTypes`（779–784）。
    pub(crate) fn are_distinct_metadata_types(&self, left: &TypeKey, right: &TypeKey) -> bool {
        match (self.match_unique_type(left), self.match_unique_type(right)) {
            (Some(left_def), Some(right_def)) => left_def.value.index != right_def.value.index,
            _ => false,
        }
    }

    /// C# `NotInClosure`（788–812）。
    pub(crate) fn not_in_closure(&self, ty: &TypeKey, target: &TypeKey) -> Option<bool> {
        use super::compiler_generated_names::CompilerGeneratedNames;
        let closure = self.supertypes_of_key(ty)?;
        if !closure.iter().any(|super_type| {
            super_type.namespace.as_ref() == "System"
                && super_type.name.as_ref() == "Object"
                && super_type.arguments().is_empty()
        }) {
            return None;
        }
        let same_def: Vec<&TypeKey> = closure
            .iter()
            .filter(|super_type| {
                TypeKey::same_definition(super_type, target)
                    || (!self.are_distinct_metadata_types(super_type, target)
                        && CompilerGeneratedNames::same_type_name_allowing_stripped_arity(
                            &super_type.full_name(),
                            &target.full_name(),
                        ))
            })
            .collect();
        if same_def.is_empty() {
            return Some(false);
        }
        if target.is_constructed()
            && same_def.iter().all(|super_type| {
                super_type.is_constructed() && !self.same_or_variant_instantiation(super_type, target)
            })
        {
            return Some(false);
        }
        None
    }

    /// C# `LiteralTypeMatches`（2345–2383）。
    pub(crate) fn literal_type_matches(field_type: &TypeConstraint, value_type: &TypeKey) -> bool {
        let name = value_type.name.as_ref();
        if name == "Int32" || name == "int" {
            return matches!(field_type, TypeConstraint::Integer { width: 32, .. })
                || matches!(
                    field_type,
                    TypeConstraint::ManagedValue { ty, .. }
                        if ty.name.as_ref() == "Int32" || ty.name.as_ref() == "int"
                );
        }
        if name == "Int64" || name == "long" {
            return matches!(field_type, TypeConstraint::Integer { width: 64, .. })
                || matches!(
                    field_type,
                    TypeConstraint::ManagedValue { ty, .. }
                        if ty.name.as_ref() == "Int64" || ty.name.as_ref() == "long"
                );
        }
        if name == "Boolean" || name == "bool" {
            return matches!(field_type, TypeConstraint::Integer { width: 1, .. })
                || matches!(
                    field_type,
                    TypeConstraint::ManagedValue { ty, .. }
                        if ty.name.as_ref() == "Boolean" || ty.name.as_ref() == "bool"
                );
        }
        match field_type {
            TypeConstraint::ManagedValue { ty, .. } => TypeKey::same_definition(ty, value_type),
            TypeConstraint::ManagedReference { ty: Some(ty), .. } => {
                TypeKey::same_definition(ty, value_type)
            }
            TypeConstraint::Enum { ty, .. } => TypeKey::same_definition(ty, value_type),
            TypeConstraint::Float { width: 32, .. } => name == "Single" || name == "float",
            TypeConstraint::Float { .. } => name == "Double" || name == "double",
            _ => false,
        }
    }

    /// C# `ResolveMethodModule`（2415–2424）。
    pub(crate) fn resolve_method_module(&self, method: &MethodKey) -> String {
        if !method.declaring_type.assembly.trim().is_empty() {
            return method.declaring_type.assembly.to_string();
        }
        let matched = self.match_unique_type(&method.declaring_type).or_else(|| {
            PrintedGenericTypeKeys::try_parse(&method.declaring_type)
                .and_then(|parsed| self.match_unique_type(&parsed))
        });
        matched
            .map(|fact| fact.value.assembly_name)
            .unwrap_or_default()
    }

    /// C# `WithMethodToken`（2509–2512）：显示名补方法 token。
    pub(crate) fn with_method_token(mut binding: MetadataUsageBinding) -> MetadataUsageBinding {
        if let Some(method) = &binding.method
            && let Some(token) = method.token
            && !binding.display_name.ends_with(']')
        {
            binding.display_name =
                Arc::from(format!("{}[0x{:08X}]", binding.display_name, token));
        }
        binding
    }

    /// C# `GenericMethodUsage`（10006–10063）。
    pub(crate) fn generic_method_usage(
        &self,
        index: u32,
        context: Option<&MethodKey>,
    ) -> MetadataUsageBinding {
        super::fact_db_semantic_adapters_runtime::generic_method_usage(self, index, context)
    }

    /// C# `TryInstArguments`（5447–5472）。
    pub(crate) fn try_inst_arguments(
        &self,
        inst: &khymics_frontend::metadata::fact_models::GenericInst,
        evidence: &EvidenceSet,
        context: Option<&MethodKey>,
    ) -> Option<Vec<TypeKey>> {
        let Some(scope) = context else {
            return self.try_class_inst_arguments(inst, evidence);
        };
        let class_arguments: Vec<TypeKey> = scope.declaring_type.arguments().to_vec();
        let method_arguments: Vec<TypeKey> = scope.arguments().to_vec();
        let mut arguments = Vec::with_capacity(inst.type_indices.len());
        for index in &inst.type_indices {
            let argument =
                self.substituted_key(*index, &class_arguments, evidence, 0, &method_arguments)?;
            arguments.push(argument);
        }
        Some(arguments)
    }

    /// C# `TryClassInstArguments`（5474–5491）。
    pub(crate) fn try_class_inst_arguments(
        &self,
        inst: &khymics_frontend::metadata::fact_models::GenericInst,
        evidence: &EvidenceSet,
    ) -> Option<Vec<TypeKey>> {
        let mut arguments = Vec::with_capacity(inst.type_indices.len());
        for index in &inst.type_indices {
            let resolved = self.resolve_type(*index, evidence, 0);
            arguments.push(ManagedArrayType::key_of(&resolved)?);
        }
        Some(arguments)
    }

    /// C# `BindingFromRgctx`（2514–2563）。
    pub(crate) fn binding_from_rgctx(
        &self,
        module: Option<&str>,
        token: u32,
        slot_index: i32,
        context: Option<&MethodKey>,
    ) -> Option<MetadataUsageBinding> {
        use khymics_frontend::metadata::fact_models::il2cpp_rgctx_data_type;
        use khymics_frontend::metadata::metadata_usage::{
            MetadataUsage, MetadataUsageKind as NativeKind,
        };
        let module = module.filter(|value| !value.trim().is_empty())?;
        if slot_index < 0 {
            return None;
        }
        let Some(entry) = self
            .facts()
            .try_get_rgctx(Some(module), token, slot_index)
        else {
            Self::trace_rgctx_miss(&format!("{module}:0x{token:08X}"), slot_index, "table");
            return None;
        };
        let slot = &entry.value;
        if matches!(
            slot.kind,
            il2cpp_rgctx_data_type::TYPE | il2cpp_rgctx_data_type::CLASS
        ) && let Some(inflated) = context
            && let Some(model) = self.type_model(slot.data_index)
            && let Some(substituted) = self.substituted_type(
                slot.data_index,
                &model.value,
                inflated,
                &model.evidence,
                true,
            )
            && let Some(closed) = ManagedArrayType::key_of(&substituted)
        {
            return Some(MetadataUsageBinding::new(
                MetadataUsageKind::Type,
                closed.full_name(),
                Some(closed),
                None,
                None,
                SemanticConstantValue::None,
            ));
        }
        let create = |kind: NativeKind, index: i32| -> Option<MetadataUsageBinding> {
            let index = u32::try_from(index).ok()?;
            Some(super::fact_db_semantic_adapters_runtime::create_usage_binding(
                self,
                &MetadataUsage::new(kind, index, 0),
            ))
        };
        let binding = match slot.kind {
            il2cpp_rgctx_data_type::TYPE | il2cpp_rgctx_data_type::ARRAY => {
                create(NativeKind::Type, slot.data_index)?
            }
            il2cpp_rgctx_data_type::CLASS => create(NativeKind::TypeInfo, slot.data_index)?,
            il2cpp_rgctx_data_type::METHOD => {
                let binding = match context {
                    Some(scope) => {
                        let index = u32::try_from(slot.data_index).ok()?;
                        self.generic_method_usage(index, Some(scope))
                    }
                    None => create(NativeKind::GenericMethod, slot.data_index)?,
                };
                Self::with_method_token(binding)
            }
            il2cpp_rgctx_data_type::CONSTRAINED => {
                let (usage, index) =
                    khymics_frontend::metadata::rgctx_binder::decoded_constrained_method(
                        slot.data_index,
                        self.facts().metadata_version(),
                    )?;
                let binding = if usage == NativeKind::GenericMethod {
                    match context {
                        Some(scope) => {
                            let index = u32::try_from(index).ok()?;
                            self.generic_method_usage(index, Some(scope))
                        }
                        None => create(usage, index)?,
                    }
                } else {
                    create(usage, index)?
                };
                let mut binding = Self::with_method_token(binding);
                binding.constrained_call = true;
                binding
            }
            il2cpp_rgctx_data_type::FIELD_OFFSET => {
                super::fact_db_semantic_adapters_runtime::field_offset_rgctx_binding_pub(
                    self, slot, context,
                )?
            }
            _ => return None,
        };
        Some(binding)
    }

    /// C# `BindConstructorParameters`（3445–3480）。
    pub(crate) fn bind_constructor_parameters(
        &self,
        declaring: &TypeDefinition,
        argument_count: i32,
    ) -> Option<Arc<[TypeConstraint]>> {
        let mut found: Option<Arc<[TypeConstraint]>> = None;
        let mut index = declaring.methods.start;
        let end = declaring.methods.start + declaring.methods.count;
        while index < end {
            let Some(method) = self.method_definition(index) else {
                index += 1;
                continue;
            };
            if method.value.name != ".ctor" || method.value.is_static == Some(true) {
                index += 1;
                continue;
            }
            let indices = &method.value.parameter_type_indices;
            let count = if !indices.is_empty() {
                indices.len() as i32
            } else {
                method.value.parameters.count.max(0)
            };
            if count != argument_count
                || indices.is_empty()
                || indices.len() as i32 != argument_count
            {
                index += 1;
                continue;
            }
            let bound: Vec<TypeConstraint> = indices
                .iter()
                .map(|type_index| self.resolve_type(*type_index, &method.evidence, 0))
                .collect();
            if found.is_some() {
                return None;
            }
            found = Some(Arc::from(bound));
            index += 1;
        }
        found
    }

    /// C# `IsThreadLocalStaticOffset`（6762–6763）。
    pub(crate) fn is_thread_local_static_offset(offset: i32) -> bool {
        khymics_frontend::metadata::il2cpp_field_offsets::is_thread_local_static(offset)
    }

    /// C# `ObserveContainerElement`（6480–6499）。
    pub(crate) fn observe_container_element(&self, container: FieldKey, element: &TypeConstraint) {
        if !matches!(element, TypeConstraint::ManagedReference { ty: Some(_), .. }) {
            return;
        }
        let mut map = self
            .container_elements
            .lock()
            .expect("container_elements poisoned");
        if let Some((agreed, count)) = map.get(&container).cloned() {
            let next = match agreed {
                Some(previous)
                    if TypeConstraintShape::same(Some(&previous), Some(element)) =>
                {
                    Some(previous)
                }
                _ => None,
            };
            map.insert(container, (next, count + 1));
            return;
        }
        map.insert(container, (Some(element.clone()), 1));
    }

    /// C# `ContainerElementTypeOf`。
    pub(crate) fn container_element_type_of_observed(
        &self,
        container: &FieldKey,
    ) -> Option<TypeConstraint> {
        self.container_elements
            .lock()
            .expect("container_elements poisoned")
            .get(container)
            .and_then(|(agreed, _)| agreed.clone())
    }

    /// C# `TypeOffsetsAreBoxed`（5847–5849）。
    pub(crate) fn type_offsets_are_boxed(&self, declaring_type_index: i32, header: i64) -> bool {
        self.type_definition(declaring_type_index)
            .is_some_and(|fact| self.value_type_offsets_are_boxed(&fact.value, header))
    }

    /// C# `FieldsAtStoredOffset`（5851–5864）：按元数据字段下标排序后按实例偏移分组（惰性建表一次）。
    pub(crate) fn fields_at_stored_offset(&self, offset: i64) -> Vec<ProvenFact<FieldDefinition>> {
        let count = self.facts().fields().len();
        {
            let guard = self
                .instance_fields_by_offset
                .lock()
                .expect("instance_fields_by_offset poisoned");
            if let Some((version, map)) = guard.as_ref()
                && *version == count
            {
                return map.get(&offset).cloned().unwrap_or_default();
            }
        }
        let mut entries: Vec<&ProvenFact<FieldDefinition>> = self
            .facts()
            .fields()
            .values()
            .filter(|fact| {
                fact.value.offset.is_some() && !self.is_static_field(&fact.value)
            })
            .collect();
        entries.sort_by_key(|fact| fact.value.index);
        let mut map: IndexMap<i64, Vec<ProvenFact<FieldDefinition>>> = IndexMap::new();
        for fact in entries {
            let declaring_index = fact.value.declaring_type_index;
            let Some(declaring) = self.type_definition(declaring_index) else {
                continue;
            };
            let effective = self.effective_instance_offset(&declaring.value, &fact.value);
            map.entry(effective).or_default().push((*fact).clone());
        }
        let result = map.get(&offset).cloned().unwrap_or_default();
        *self
            .instance_fields_by_offset
            .lock()
            .expect("instance_fields_by_offset poisoned") = Some((count, Arc::new(map)));
        result
    }

    /// C# `InstanceFieldsAtCore`（5824–5845）：精确偏移 + 盒装值类型（偏移含对象头）。
    pub(crate) fn instance_fields_at_core(&self, offset: i64) -> Vec<ProvenFact<FieldDefinition>> {
        let exact = self.fields_at_stored_offset(offset);
        let Some(header) = self
            .runtime_layout()
            .and_then(|layout| layout.object_header_size)
        else {
            return exact;
        };
        if header <= 0 {
            return exact;
        }
        let boxed: Vec<ProvenFact<FieldDefinition>> = self
            .fields_at_stored_offset(offset + header)
            .into_iter()
            .filter(|field| self.is_value_type_in_index(field.value.declaring_type_index))
            .collect();
        let unboxed_stored: Vec<ProvenFact<FieldDefinition>> = exact
            .into_iter()
            .filter(|field| {
                !self.is_value_type_in_index(field.value.declaring_type_index)
                    || !self.type_offsets_are_boxed(field.value.declaring_type_index, header)
            })
            .collect();
        if boxed.is_empty() {
            unboxed_stored
        } else if unboxed_stored.is_empty() {
            boxed
        } else {
            let mut merged = unboxed_stored;
            merged.extend(boxed);
            merged
        }
    }

    /// 值类型判定（按类型定义下标；`IsValueType(int)` 的局部等价）。
    fn is_value_type_in_index(&self, type_index: i32) -> bool {
        self.type_definition(type_index)
            .is_some_and(|definition| self.is_value_type_definition(&definition.value))
    }

    /// C# `TypeInfoSlot`（5516–5529）：这条访存落在哪个 TypeInfo usage 槽上。
    pub(crate) fn type_info_slot(
        &self,
        method: &SsaMethod,
        operation: &SsaOperation,
    ) -> Option<ProvenFact<super::fact_db_semantic_adapters_runtime::UsageFact>> {
        use khymics_frontend::metadata::metadata_usage::MetadataUsageKind as NativeKind;
        let mut evidence = operation.evidence.clone();
        for slot in candidate_slots(method, operation) {
            if let Some((found, _)) = self.try_resolve_usage_at(slot, &mut evidence)
                && found.value.kind == NativeKind::TypeInfo
            {
                return Some(found);
            }
        }
        None
    }

    /// C# `IsAmbiguousTypeName`（7027–7031）。
    pub(crate) fn is_ambiguous_type_name(&self, ty: &TypeKey) -> bool {
        let _ = self.type_definition_by_name(ty);
        let full = format!("{}.{}", ty.namespace, ty.name);
        self.ambiguous_type_names
            .lock()
            .expect("ambiguous_type_names poisoned")
            .contains(&full)
    }

    /// C# `FieldKeyFor`（9903–9916）。
    pub(crate) fn field_key_for(&self, field_ref_index: i32) -> Option<FieldKey> {
        let table = self.field_rva.as_ref()?;
        let (type_index, field_index) = table.try_ref(field_ref_index)?;
        let global = self.global_field_index(type_index, field_index)?;
        let field = self.field_definition(global)?;
        if !field.can_rewrite() {
            return None;
        }
        let owner = self.type_key_for(field.value.declaring_type_index)?;
        let mut key = FieldKey::new(owner, field.value.name.clone());
        if let Some(token) = field.value.token {
            key = key.with_token(token);
        }
        Some(key)
    }

    /// C# `GlobalFieldIndex`（9918–9939）。
    pub(crate) fn global_field_index(&self, type_index: i32, field_index: i32) -> Option<i32> {
        let model = self.type_model(type_index)?;
        if !model.can_rewrite() {
            return None;
        }
        let definition = model
            .value
            .type_definition_index
            .or(model.value.generic_definition_index)?;
        let type_fact = self.type_definition(definition)?;
        if !type_fact.can_rewrite()
            || field_index < 0
            || field_index >= type_fact.value.fields.count
        {
            return None;
        }
        Some(type_fact.value.fields.start + field_index)
    }

    /// C# `ManagedTypeAt`（8690）。
    pub fn managed_type_at(&self, type_index: i32) -> Option<TypeKey> {
        managed_type_of(&self.resolve_type(type_index, &EvidenceSet::empty(), 0))
    }

    /// C# `SameTypeDefinition`（814–821）。
    pub(crate) fn same_type_definition(&self, definition: &TypeDefinition, target: &TypeKey) -> bool {
        use super::compiler_generated_names::CompilerGeneratedNames;
        if definition.name == *target.name && definition.namespace == *target.namespace {
            return true;
        }
        let full = if definition.namespace.is_empty() {
            definition.name.clone()
        } else {
            format!("{}.{}", definition.namespace, definition.name)
        };
        self.match_unique_type(target)
            .is_none_or(|target_def| target_def.value.index == definition.index)
            && CompilerGeneratedNames::same_type_name_allowing_stripped_arity(
                &full,
                &target.full_name(),
            )
    }

    /// C# `IsAssignableTo`（656–748）。
    pub(crate) fn is_assignable_to_full(
        &self,
        ty: &TypeKey,
        target: &TypeKey,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<bool> {
        use super::compiler_generated_names::CompilerGeneratedNames;
        let same_name_allowing = |left: &str, right: &str| {
            CompilerGeneratedNames::same_type_name_allowing_stripped_arity(left, right)
        };
        if TypeKey::same_definition(ty, target)
            || (!self.are_distinct_metadata_types(ty, target)
                && same_name_allowing(&ty.full_name(), &target.full_name()))
        {
            if ty.is_constructed() && target.is_constructed() {
                return Some(self.same_or_variant_instantiation(ty, target));
            }
            return Some(true);
        }
        if Self::is_bare_type_parameter(ty)
            && self.constraint_types_of(ty).into_iter().any(|constraint| {
                !TypeKey::same_definition(&constraint, ty)
                    && if Self::is_bare_type_parameter(&constraint) {
                        TypeKey::same_definition(&constraint, target)
                    } else {
                        self.is_assignable_to_full(&constraint, target, context_declaring_type)
                            == Some(true)
                    }
            })
        {
            return Some(true);
        }
        if self.assignable_by_hierarchy(ty, target) == Some(true) {
            return Some(true);
        }
        let mut current = self.match_unique_type(ty)?;
        if current.value.is_interface_flag == Some(true) {
            if target.namespace.as_ref() == "System"
                && target.name.as_ref() == "Object"
                && target.arguments().is_empty()
            {
                return Some(true);
            }
            if let Some(target_def) = self.match_unique_type(target)
                && let Some(iface_closure) = self.supertypes_of_key(ty)
            {
                if iface_closure
                    .iter()
                    .any(|super_type| self.same_or_variant_instantiation(super_type, target))
                {
                    return Some(true);
                }
                if target_def.value.is_interface_flag == Some(true) {
                    return Some(false);
                }
            }
        }
        let mut seen = rustc_hash::FxHashSet::default();
        while seen.insert(current.value.index) {
            if self.same_type_definition(&current.value, target) {
                if !target.is_constructed() {
                    return Some(true);
                }
                return self.not_in_closure(ty, target);
            }
            let Some(parent) = current.value.parent_type_index else {
                return if current.value.namespace == "System"
                    && current.value.name == "Object"
                {
                    Some(false)
                } else {
                    self.not_in_closure(ty, target)
                };
            };
            if let Some(fact) = self.type_definition(parent) {
                current = fact;
                continue;
            }
            let parent_spec_index = current.value.parent_type_spec_index.or_else(|| {
                if self.type_definition(parent).is_none() {
                    Some(parent)
                } else {
                    None
                }
            });
            if let Some(parent_spec) = parent_spec_index
                && let Some(instantiated) = self.type_key_for_type_index(parent_spec)
            {
                if !self.are_distinct_metadata_types(&instantiated, target)
                    && same_name_allowing(&instantiated.full_name(), &target.full_name())
                    && (!target.is_constructed()
                        || self.same_or_variant_instantiation(&instantiated, target))
                {
                    return Some(true);
                }
                if let Some(definition) = self.try_parse_printed_generic_definition(&instantiated)
                {
                    current = definition;
                    continue;
                }
            }
            return self.not_in_closure(ty, target);
        }
        None
    }

    /// C# `TypeChain`（6994–7022）：类型自身与各级基类键，从近到远。
    pub(crate) fn type_chain(&self, ty: &TypeKey) -> Arc<[TypeKey]> {
        if let Some(cached) = self
            .type_chains
            .lock()
            .expect("type_chains poisoned")
            .get(ty)
            .cloned()
        {
            return cached;
        }
        let mut chain: Vec<TypeKey> = vec![ty.clone()];
        let mut current = self.type_definition_for(ty);
        let mut seen = rustc_hash::FxHashSet::default();
        while let Some(index) = current
            && seen.insert(index)
            && let Some(definition) = self.type_definition(index)
            && let Some(parent) = self.next_parent_type_index_layout(&definition.value)
        {
            let Some(key) = self.type_key_for(parent) else {
                break;
            };
            chain.push(key);
            current = Some(parent);
        }
        let result: Arc<[TypeKey]> = Arc::from(chain);
        self.type_chains
            .lock()
            .expect("type_chains poisoned")
            .insert(ty.clone(), result.clone());
        result
    }

    /// C# `Candidates`（5674–5728）：按声明类型链取最近一层在该偏移上有字段的定义。
    fn candidates_for(
        &self,
        matched: &[ProvenFact<FieldDefinition>],
        declaring_type: Option<&TypeKey>,
        is_self: bool,
    ) -> Vec<ProvenFact<FieldDefinition>> {
        let index = if is_self {
            self.self_declaring_type_of_current()
        } else {
            declaring_type.and_then(|key| self.type_definition_for(key))
        };
        if let Some(definition) = index {
            for link in self.type_chain_indices_layout(definition) {
                let group: Vec<ProvenFact<FieldDefinition>> = matched
                    .iter()
                    .filter(|field| field.value.declaring_type_index == link)
                    .cloned()
                    .collect();
                if !group.is_empty() {
                    return group;
                }
            }
            return Vec::new();
        }
        let Some(expected) = declaring_type else {
            return Vec::new();
        };
        for link in self.type_chain(expected).iter() {
            let group: Vec<ProvenFact<FieldDefinition>> = matched
                .iter()
                .filter(|field| {
                    Self::same_declaring_type(
                        self.type_key_for(field.value.declaring_type_index).as_ref(),
                        link,
                    )
                })
                .cloned()
                .collect();
            if !group.is_empty() {
                return group;
            }
        }
        Vec::new()
    }

    /// `is_self` 时的声明类型下标（`SelfDeclaringType`，从当前上下文方法取）。
    fn self_declaring_type_of_current(&self) -> Option<i32> {
        let current = super::fact_db_semantic_adapters_generic_constraints::SemanticMethodContext::current()?;
        self.type_definition_for(&current.declaring_type)
    }

    /// C# `UniqueLiteralField`（2306–2343）。
    pub(crate) fn unique_literal_field_full(
        &self,
        owner: &TypeKey,
        value_type: &TypeKey,
    ) -> Option<InstanceFieldBinding> {
        let types = self.types_matching(owner, None);
        if types.len() != 1 {
            return None;
        }
        let declaring = &types[0].value;
        let mut found: Option<InstanceFieldBinding> = None;
        let end = declaring.fields.start + declaring.fields.count;
        for index in declaring.fields.start..end {
            let Some(field_fact) = self.field_definition(index) else {
                continue;
            };
            let field = &field_fact.value;
            if !self.is_literal_field(field) {
                continue;
            }
            let Some(type_index) = field.type_index else {
                continue;
            };
            let field_type = self.resolve_type(type_index, &field_fact.evidence, 0);
            if !Self::literal_type_matches(&field_type, value_type) {
                continue;
            }
            if found.is_some() {
                return None;
            }
            let key = self.declaring_type_key_of(declaring);
            found = Some(InstanceFieldBinding {
                key: FieldKey {
                    declaring_type: key,
                    name: Arc::from(field.name.as_str()),
                    token: field.token,
                },
                ty: field_type,
            });
        }
        found
    }
}

// ---- FactDbSemanticAdapters.cs batch-2 ports (HFA / generic layout / call candidates / method identity) ----

impl FactDbSemanticAdapters {
    /// C# `ClassifyHomogeneousFloatAggregate`（FactDbSemanticAdapters.cs:8871–8904）。
    pub(crate) fn classify_homogeneous_float_aggregate(&self, key: &TypeKey) -> Option<Aapcs64Type> {
        if !PrintedGenericTypeKeys::looks_generic(key) {
            return self.type_definition_for(key).and_then(|definition| {
                khymics_frontend::metadata::value_type_abi_layout::classify_homogeneous_float_aggregate(
                    self.facts(),
                    definition,
                    &[],
                )
            });
        }
        let cacheable = !Self::contains_type_parameter(key, 0);
        if cacheable
            && let Some(cached) = self
                .generic_hfa_cache
                .lock()
                .expect("generic_hfa_cache poisoned")
                .get(key)
                .cloned()
        {
            return cached;
        }
        let mut components: Vec<i32> = Vec::with_capacity(4);
        let mut total_size: i64 = 0;
        let mut computed: Option<Aapcs64Type> = None;
        if self.collect_generic_float_components(key, &mut components, 0, &mut total_size)
            && (1..=4).contains(&components.len())
        {
            let element_bits = components[0];
            if components.iter().all(|bits| *bits == element_bits)
                && total_size == components.len() as i64 * (element_bits as i64 / 8)
            {
                computed = Some(Aapcs64Type::hfa(
                    if element_bits == 64 {
                        Aapcs64TypeKind::Float64
                    } else {
                        Aapcs64TypeKind::Float32
                    },
                    components.len() as i32,
                ));
            }
        }
        if cacheable {
            self.generic_hfa_cache
                .lock()
                .expect("generic_hfa_cache poisoned")
                .insert(key.clone(), computed.clone());
        }
        computed
    }

    /// C# `CollectGenericFloatComponents`（8906–8975）。
    pub(crate) fn collect_generic_float_components(
        &self,
        key: &TypeKey,
        components: &mut Vec<i32>,
        depth: usize,
        total_size: &mut i64,
    ) -> bool {
        *total_size = 0;
        if depth > 8 || components.len() > 4 {
            return false;
        }
        if !PrintedGenericTypeKeys::looks_generic(key) {
            let Some(definition) = self.type_definition_for(key) else {
                return false;
            };
            let Some(hfa) =
                khymics_frontend::metadata::value_type_abi_layout::classify_homogeneous_float_aggregate(
                    self.facts(),
                    definition,
                    &[],
                )
            else {
                return false;
            };
            let bits = if hfa.homogeneous_element_kind == Some(Aapcs64TypeKind::Float64) {
                64
            } else {
                32
            };
            for _ in 0..hfa.homogeneous_element_count.max(0) {
                components.push(bits);
            }
            *total_size = hfa.size as i64;
            return components.len() <= 4;
        }
        let Some(layout) = self.generic_value_layout(key, 0, false) else {
            return false;
        };
        if layout.fields.is_empty() {
            return false;
        }
        let mut expected_offset: i64 = 0;
        for field in layout.fields.iter() {
            if field.offset != expected_offset || field.size <= 0 {
                return false;
            }
            match &field.ty {
                TypeConstraint::Float { width, .. }
                    if matches!(*width, 32 | 64) && field.size == (*width as i64) / 8 =>
                {
                    components.push(*width);
                }
                TypeConstraint::ManagedValue { ty, .. }
                    if ty.namespace.as_ref() == "System"
                        && ty.name.as_ref() == "Single"
                        && field.size == 4 =>
                {
                    components.push(32);
                }
                TypeConstraint::ManagedValue { ty, .. }
                    if ty.namespace.as_ref() == "System"
                        && ty.name.as_ref() == "Double"
                        && field.size == 8 =>
                {
                    components.push(64);
                }
                TypeConstraint::ManagedValue { ty, .. } => {
                    let mut nested_size: i64 = 0;
                    if !self.collect_generic_float_components(
                        ty,
                        components,
                        depth + 1,
                        &mut nested_size,
                    ) || nested_size != field.size
                    {
                        return false;
                    }
                }
                _ => return false,
            }
            if components.len() > 4 {
                return false;
            }
            expected_offset += field.size;
        }
        *total_size = layout.size;
        expected_offset == layout.size
    }

    /// C# `IsLayoutBound`（9005–9009）。
    pub(crate) fn is_layout_bound(&self, key: &TypeKey) -> bool {
        key.is_constructed()
            && key.arguments().iter().all(|argument| {
                Self::is_bare_type_parameter(argument)
                    || super::semantic_resolvers::AbiTypeKeys::is_fully_bound(argument)
            })
            && self.generic_value_layout(key, 0, false).is_some()
    }

    /// C# `InstanceSignature`（9073–9112）：入口对应泛型实例里直接写成类型形参的
    /// 那几位形参的闭合类型与寄存器分类。
    pub(crate) fn instance_signature(
        &self,
        target: u64,
        parameter_types: &[i32],
        evidence: &EvidenceSet,
    ) -> Option<Vec<Option<(TypeConstraint, Aapcs64Type)>>> {
        let (class_arguments, method_arguments) = self.instance_arguments_at(target)?;
        if class_arguments
            .iter()
            .chain(method_arguments.iter())
            .any(|argument| {
                self.type_key_for_type_index(*argument).is_some_and(|key| {
                    super::fully_shared_generic_abi::FullySharedGenericAbi::is_fully_shared_generic_type(
                        &key,
                    )
                })
            })
        {
            return None;
        }
        let mut result: Vec<Option<(TypeConstraint, Aapcs64Type)>> =
            vec![None; parameter_types.len()];
        let mut any = false;
        for (index, parameter_type) in parameter_types.iter().enumerate() {
            let Some(model_fact) = self.type_model(*parameter_type).filter(|m| m.can_rewrite())
            else {
                continue;
            };
            let model = &model_fact.value;
            if model.by_ref || !matches!(model.kind, 0x13 | 0x1E) {
                continue;
            }
            let Some(position) = self.type_parameter_position(model) else {
                continue;
            };
            if position < 0 {
                continue;
            }
            let position = position as usize;
            let bound: &[i32] = if model.kind == 0x13 {
                &class_arguments
            } else {
                &method_arguments
            };
            if position >= bound.len() {
                continue;
            }
            let closed = self.resolve_type(bound[position], evidence, 0);
            if !matches!(
                closed,
                TypeConstraint::ManagedValue { .. }
                    | TypeConstraint::Enum { .. }
                    | TypeConstraint::Integer { .. }
                    | TypeConstraint::Float { .. }
            ) {
                continue;
            }
            let abi = self.abi_type_for_model(
                bound[position],
                &closed,
                false,
                &class_arguments,
                &method_arguments,
                None,
            );
            result[index] = Some((closed, abi));
            any = true;
        }
        any.then_some(result)
    }

    /// C# `TypeParameterLayoutDepends`（9318–9366）。
    fn type_parameter_layout_depends(
        &self,
        type_model_index: i32,
        model: &TypeModel,
        depth: usize,
        class_bound: &[i32],
        method_bound: &[i32],
        method_fallback: Option<&MethodKey>,
    ) -> bool {
        if self.is_reference_constrained_type_parameter(model, &mut rustc_hash::FxHashSet::default())
        {
            return false;
        }
        if let Some(position) = self.type_parameter_position(model)
            && position >= 0
        {
            let position = position as usize;
            if model.kind == 0x13 {
                if position < class_bound.len() {
                    let bound_arg = class_bound[position];
                    return bound_arg == type_model_index
                        || self.argument_layout_depends(
                            bound_arg,
                            depth + 1,
                            class_bound,
                            method_bound,
                        );
                }
                if let Some(fallback) = method_fallback
                    && !fallback.declaring_type.arguments().is_empty()
                    && position < fallback.declaring_type.arguments().len()
                {
                    return self.type_key_argument_layout_depends(
                        &fallback.declaring_type.arguments()[position],
                    );
                }
            } else if model.kind == 0x1E {
                if position < method_bound.len() {
                    let bound_arg = method_bound[position];
                    return bound_arg == type_model_index
                        || self.argument_layout_depends(
                            bound_arg,
                            depth + 1,
                            class_bound,
                            method_bound,
                        );
                }
                if let Some(fallback) = method_fallback
                    && !fallback.arguments().is_empty()
                    && position < fallback.arguments().len()
                {
                    return self.type_key_argument_layout_depends(&fallback.arguments()[position]);
                }
            }
        }
        true
    }

    /// C# `TypeKeyArgumentLayoutDepends`（9368–9389）。
    fn type_key_argument_layout_depends(&self, argument: &TypeKey) -> bool {
        if khymics_core::ir::ManagedArrayType::is_array_key(argument) {
            return false;
        }
        if super::fully_shared_generic_abi::FullySharedGenericAbi::contains_marker(Some(
            argument.name.as_ref(),
        )) || super::fully_shared_generic_abi::FullySharedGenericAbi::contains_marker(Some(
            argument.namespace.as_ref(),
        )) || Self::is_bare_type_parameter(argument)
        {
            return true;
        }
        if argument.arguments().is_empty() {
            return false;
        }
        self.layout_varies_with_generic_parameter(argument, None)
            .unwrap_or_else(|| {
                super::fully_shared_generic_abi::FullySharedGenericAbi::layout_varies_with_shared(
                    argument,
                )
            })
    }

    /// C# `ArgumentLayoutDepends`（9414–9449）。
    fn argument_layout_depends(
        &self,
        argument: i32,
        depth: usize,
        class_bound: &[i32],
        method_bound: &[i32],
    ) -> bool {
        if depth > 6 {
            return true;
        }
        let Some(model_fact) = self.type_model(argument) else {
            return true;
        };
        let model = model_fact.value.clone();
        if model.by_ref || matches!(model.kind, 0x0F | 0x10) {
            return false;
        }
        if matches!(model.kind, 0x1F | 0x20)
            && let Some(mod_elem) = model.element_type_index
        {
            return self.argument_layout_depends(mod_elem, depth + 1, class_bound, method_bound);
        }
        if self.is_fgs_placeholder_type_index(argument) {
            return true;
        }
        match model.kind {
            0x13 | 0x1E => {
                !self.is_reference_constrained_type_parameter(&model, &mut rustc_hash::FxHashSet::default())
            }
            0x0E | 0x12 | 0x14 | 0x1C | 0x1D => false,
            0x11 | 0x15 => match model.generic_definition_index.or(model.type_definition_index) {
                Some(definition) if self.is_value_type_in_index(definition) => self
                    .layout_depends_on_generic_parameter_with(
                        argument,
                        depth + 1,
                        class_bound,
                        method_bound,
                        None,
                    ),
                _ => false,
            },
            _ => false,
        }
    }

    /// C# `IsReferenceConstrainedTypeParameter`（9461–9510）。
    fn is_reference_constrained_type_parameter(
        &self,
        model: &TypeModel,
        visited: &mut rustc_hash::FxHashSet<i32>,
    ) -> bool {
        if !matches!(model.kind, 0x13 | 0x1E) {
            return false;
        }
        let Some(gp_index) = model.generic_parameter_index else {
            return false;
        };
        let Some(gp_info) = self.facts().generic_parameters().get(&gp_index).cloned() else {
            return false;
        };
        if !visited.insert(gp_index) {
            return false;
        }
        if self
            .facts()
            .try_get_generic_parameter_flags(gp_info.is_method, gp_info.owner_index, gp_info.position)
            .is_some_and(|flags| (flags & 0x0004) != 0)
        {
            return true;
        }
        let Some(owner_constraints) = self
            .facts()
            .generic_constraints(gp_info.is_method, gp_info.owner_index)
        else {
            return false;
        };
        let positional =
            khymics_frontend::metadata::fact_db::FactDb::positional_parameter_key(gp_info.position);
        let Some(constraint_indices) = owner_constraints
            .get(&positional)
            .or_else(|| owner_constraints.get(&gp_info.name))
        else {
            return false;
        };
        for constraint_index in constraint_indices {
            let Some(c_model_fact) = self.type_model(*constraint_index) else {
                continue;
            };
            let mut current = c_model_fact.value;
            for _ in 0..4 {
                if !matches!(current.kind, 0x1F | 0x20) {
                    break;
                }
                let Some(next) = current.element_type_index else {
                    break;
                };
                let Some(next_model) = self.type_model(next) else {
                    break;
                };
                current = next_model.value;
            }
            if matches!(current.kind, 0x13 | 0x1E)
                && self.is_reference_constrained_type_parameter(&current, visited)
            {
                return true;
            }
            if matches!(current.kind, 0x12 | 0x15)
                && let Some(def_idx) = current
                    .generic_definition_index
                    .or(current.type_definition_index)
                && let Some(def_fact) = self.type_definition(def_idx)
                && def_fact.value.is_interface_flag != Some(true)
                && !self.is_value_type_in_index(def_idx)
                && !(def_fact.value.namespace == "System"
                    && matches!(def_fact.value.name.as_str(), "Object" | "ValueType" | "Enum"))
            {
                return true;
            }
        }
        false
    }

    /// C# `LayoutVariesWithGenericParameterCore`（9562–9702）。
    pub(crate) fn layout_varies_with_generic_parameter_core(
        &self,
        ty: &TypeKey,
        context_declaring_type: Option<&TypeKey>,
        depth: usize,
    ) -> Option<bool> {
        if depth > 6 {
            return Some(true);
        }
        if khymics_core::ir::ManagedArrayType::is_array_key(ty) {
            return Some(false);
        }
        if super::fully_shared_generic_abi::FullySharedGenericAbi::contains_marker(Some(
            ty.name.as_ref(),
        )) || super::fully_shared_generic_abi::FullySharedGenericAbi::contains_marker(Some(
            ty.namespace.as_ref(),
        )) {
            return Some(true);
        }
        if Self::is_bare_type_parameter(ty) {
            return Some(
                match super::fact_db_semantic_adapters_generic_constraints::SemanticMethodContext::current()
                {
                    Some(current_method) => {
                        !self.is_reference_constrained_in_method(&current_method, &ty.name)
                    }
                    None => true,
                },
            );
        }
        let definition = match self.match_unique_type(ty) {
            Some(found) => Some(found.value),
            None => self
                .type_definition_for(ty)
                .and_then(|def_idx| self.type_definition(def_idx))
                .map(|fact| fact.value),
        };
        let Some(definition) = definition else {
            return None;
        };
        if !self.is_value_type_in_index(definition.index) {
            return Some(false);
        }
        // 若结构体所有类型实参均为非开放具体类型，且自身不是嵌套在泛型外层内的开放类型，则布局确定。
        let has_open_arg = !ty.arguments().is_empty()
            && ty.arguments().iter().any(|arg| {
                Self::is_bare_type_parameter(arg)
                    || super::fully_shared_generic_abi::FullySharedGenericAbi::is_fully_shared_generic_type(arg)
                    || !arg.arguments().is_empty()
            });
        if !has_open_arg
            && !self.type_has_generic_parameters(definition.index)
            && definition.declaring_type_index.is_none()
        {
            return Some(false);
        }
        let end = definition.fields.start + definition.fields.count;
        for index in definition.fields.start..end {
            let Some(field_fact) = self.field_definition(index) else {
                return None;
            };
            let Some(field_type) = field_fact.value.type_index else {
                return None;
            };
            let Some(field_model_fact) = self.type_model(field_type) else {
                return None;
            };
            if self.is_static_field(&field_fact.value) {
                continue;
            }
            let mut effective_field_type = field_type;
            let mut effective_field_model = field_model_fact.value;
            for _ in 0..4 {
                if !matches!(effective_field_model.kind, 0x1F | 0x20) {
                    break;
                }
                let Some(next_elem) = effective_field_model.element_type_index else {
                    break;
                };
                let Some(next_model) = self.type_model(next_elem) else {
                    break;
                };
                effective_field_type = next_elem;
                effective_field_model = next_model.value;
            }
            if effective_field_model.by_ref || matches!(effective_field_model.kind, 0x0F | 0x10) {
                continue;
            }
            if matches!(effective_field_model.kind, 0x13 | 0x1E) {
                if self.is_reference_constrained_type_parameter(
                    &effective_field_model,
                    &mut rustc_hash::FxHashSet::default(),
                ) {
                    continue;
                }
                if effective_field_model.kind == 0x13
                    && !ty.arguments().is_empty()
                    && let Some(pos) = self.type_parameter_position(&effective_field_model)
                    && pos >= 0
                    && (pos as usize) < ty.arguments().len()
                {
                    let arg = &ty.arguments()[pos as usize];
                    let arg_varies = self
                        .layout_varies_with_generic_parameter_core(
                            arg,
                            context_declaring_type,
                            depth + 1,
                        )
                        .unwrap_or_else(|| {
                            super::fully_shared_generic_abi::FullySharedGenericAbi::layout_varies_with_shared(arg)
                        });
                    if arg_varies {
                        return Some(true);
                    }
                    continue;
                }
                return Some(true);
            }
            if self.is_fgs_placeholder_type_index(effective_field_type) {
                return Some(true);
            }
            if let Some(field_def_idx) = effective_field_model
                .generic_definition_index
                .or(effective_field_model.type_definition_index)
                && self.is_value_type_in_index(field_def_idx)
            {
                if let TypeConstraint::ManagedValue { ty: nested_val, .. } =
                    self.resolve_type(effective_field_type, &EvidenceSet::empty(), 0)
                {
                    let substituted =
                        self.substitute_type_key_arguments(&nested_val, ty.arguments());
                    let nested_varies = self
                        .layout_varies_with_generic_parameter_core(
                            &substituted,
                            context_declaring_type,
                            depth + 1,
                        )
                        .unwrap_or_else(|| {
                            self.layout_depends_on_generic_parameter(effective_field_type)
                        });
                    if nested_varies {
                        return Some(true);
                    }
                } else if self.layout_depends_on_generic_parameter(effective_field_type) {
                    return Some(true);
                }
            }
        }
        Some(false)
    }

    /// C# `SubstituteTypeKeyArguments`（9704–9736）。
    fn substitute_type_key_arguments(
        &self,
        target: &TypeKey,
        outer_arguments: &[TypeKey],
    ) -> TypeKey {
        if outer_arguments.is_empty() {
            return target.clone();
        }
        if Self::is_bare_type_parameter(target)
            && let Some(slot) = self.type_parameter_slot(target)
            && slot >= 0
            && (slot as usize) < outer_arguments.len()
        {
            return outer_arguments[slot as usize].clone();
        }
        if target.arguments().is_empty() {
            return target.clone();
        }
        let mut changed = false;
        let mut args: Vec<TypeKey> = Vec::with_capacity(target.arguments().len());
        for arg in target.arguments() {
            let next = self.substitute_type_key_arguments(arg, outer_arguments);
            if next != *arg {
                changed = true;
            }
            args.push(next);
        }
        if changed {
            TypeKey::with_generic_arguments(
                target.assembly.clone(),
                target.namespace.clone(),
                target.name.clone(),
                args,
            )
        } else {
            target.clone()
        }
    }

    /// C# `IsFullySharedPointerParameterModel`（8076–8100）。
    fn is_fully_shared_pointer_parameter_model(
        &self,
        type_model_index: i32,
        class_arguments: &[i32],
        method_arguments: &[i32],
        callee_fallback: Option<&MethodKey>,
    ) -> bool {
        let Some(model_fact) = self.type_model(type_model_index) else {
            return false;
        };
        let mut current = model_fact.value;
        for _ in 0..4 {
            if !matches!(current.kind, 0x1F | 0x20) {
                break;
            }
            let Some(next_elem) = current.element_type_index else {
                break;
            };
            let Some(next_model) = self.type_model(next_elem) else {
                break;
            };
            current = next_model.value;
        }
        if current.by_ref || matches!(current.kind, 0x0F | 0x10) {
            return false;
        }
        self.layout_depends_on_generic_parameter_with(
            type_model_index,
            0,
            class_arguments,
            method_arguments,
            callee_fallback,
        )
    }

    /// C# `PassesRuntimeMethodAt`（7762–7782）。
    fn passes_runtime_method_at(
        &self,
        candidate: &ProvenFact<MethodDefinition>,
        input: i32,
    ) -> bool {
        let definition = &candidate.value;
        let Some(is_static) = definition.is_static else {
            return false;
        };
        if definition.parameter_type_indices.is_empty() && definition.parameters.count > 0 {
            return false;
        }
        if definition.parameter_type_indices.len() != definition.parameters.count.max(0) as usize {
            return false;
        }
        let abi_types: Vec<Aapcs64Type> = definition
            .parameter_type_indices
            .iter()
            .map(|type_index| {
                self.abi_type_for_model(
                    *type_index,
                    &self.resolve_type(*type_index, &candidate.evidence, 0),
                    false,
                    &[],
                    &[],
                    None,
                )
            })
            .collect();
        let return_type = match definition.return_type_index {
            Some(index) => self.resolve_type(index, &candidate.evidence, 0),
            None => TypeConstraint::unknown(candidate.evidence.clone()),
        };
        let abi_return = if khymics_frontend::disasm::call_abi::is_arm32() {
            self.try_classify_value_type_return(&return_type)
                .unwrap_or_else(Aapcs64Type::pointer)
        } else {
            Aapcs64Type::pointer()
        };
        khymics_frontend::disasm::call_abi::runtime_method_input_index_for_return(
            is_static,
            &abi_types,
            false,
            &abi_return,
        ) == Some(input)
            || khymics_frontend::disasm::call_abi::runtime_method_input_index_for_return(
                is_static,
                &abi_types,
                true,
                &abi_return,
            ) == Some(input)
    }

    /// C# `GenericMethodUsagesProducing`（7784–7828）。
    fn generic_method_usages_producing(
        &self,
        method: &SsaMethod,
        value: SsaValueId,
        definitions: &mut rustc_hash::FxHashSet<(u32, String)>,
        instances: &mut rustc_hash::FxHashSet<MethodKey>,
        visited: &mut rustc_hash::FxHashSet<SsaValueId>,
    ) -> bool {
        if !visited.insert(value) {
            return true;
        }
        let Some(producer) = self.producer_op(method, value) else {
            return false;
        };
        if producer.opcode == MachineOpcode::Phi {
            return !producer.phi_inputs.is_empty()
                && producer.phi_inputs.iter().all(|input| {
                    self.generic_method_usages_producing(
                        method,
                        input.value,
                        definitions,
                        instances,
                        visited,
                    )
                });
        }
        if producer.opcode == MachineOpcode::Load
            && attribute_int(producer, "displacement").is_none_or(|displacement| displacement == 0)
            && let Some(address) = address_input_of(producer)
            && let Some(slots) = self.producer_op(method, address)
            && slots.opcode == MachineOpcode::Phi
        {
            return !slots.phi_inputs.is_empty()
                && slots.phi_inputs.iter().all(|input| {
                    self.generic_method_usage_slots(
                        method,
                        input.value,
                        definitions,
                        instances,
                        visited,
                    )
                });
        }
        let Some(resolved) = self
            .resolve_usage(method, producer)
            .filter(|resolved| resolved.can_rewrite())
        else {
            return false;
        };
        let binding = &resolved.value;
        if binding.is_slot_address || binding.kind != MetadataUsageKind::Method {
            return false;
        }
        let Some(generic) = binding.method.as_ref() else {
            return false;
        };
        let Some(token) = generic.token else {
            return false;
        };
        if !generic.is_constructed() {
            return false;
        }
        definitions.insert((
            token,
            super::shared_generic_use_folding::SharedGenericUseFolding::method_definition_name(
                &generic.name,
            ),
        ));
        instances.insert(generic.clone());
        true
    }

    /// C# `GenericMethodUsageSlots`（7830–7859）。
    fn generic_method_usage_slots(
        &self,
        method: &SsaMethod,
        value: SsaValueId,
        definitions: &mut rustc_hash::FxHashSet<(u32, String)>,
        instances: &mut rustc_hash::FxHashSet<MethodKey>,
        visited: &mut rustc_hash::FxHashSet<SsaValueId>,
    ) -> bool {
        if !visited.insert(value) {
            return true;
        }
        let Some(producer) = self.producer_op(method, value) else {
            return false;
        };
        if producer.opcode == MachineOpcode::Phi {
            return !producer.phi_inputs.is_empty()
                && producer.phi_inputs.iter().all(|input| {
                    self.generic_method_usage_slots(
                        method,
                        input.value,
                        definitions,
                        instances,
                        visited,
                    )
                });
        }
        let Some(resolved) = self
            .resolve_usage(method, producer)
            .filter(|resolved| resolved.can_rewrite())
        else {
            return false;
        };
        let binding = &resolved.value;
        if !binding.is_slot_address || binding.kind != MetadataUsageKind::Method {
            return false;
        }
        let Some(generic) = binding.method.as_ref() else {
            return false;
        };
        let Some(token) = generic.token else {
            return false;
        };
        if !generic.is_constructed() {
            return false;
        }
        definitions.insert((
            token,
            super::shared_generic_use_folding::SharedGenericUseFolding::method_definition_name(
                &generic.name,
            ),
        ));
        instances.insert(generic.clone());
        true
    }

    /// C# `HiddenMethodInfoCandidates`（7707–7740）：返回 (候选, 输入下标, 是否汇合, 单实例)。
    pub(crate) fn hidden_method_info_candidates(
        &self,
        method: &SsaMethod,
        operation: &SsaOperation,
    ) -> (Vec<ProvenFact<MethodDefinition>>, i32, bool, Option<MethodKey>) {
        let mut merged = false;
        let mut single_instance: Option<MethodKey> = None;
        for input in 0..operation.inputs.len() {
            let mut definitions: rustc_hash::FxHashSet<(u32, String)> =
                rustc_hash::FxHashSet::default();
            let mut instances: rustc_hash::FxHashSet<MethodKey> =
                rustc_hash::FxHashSet::default();
            let mut visited: rustc_hash::FxHashSet<SsaValueId> =
                rustc_hash::FxHashSet::default();
            if !self.generic_method_usages_producing(
                method,
                operation.inputs[input],
                &mut definitions,
                &mut instances,
                &mut visited,
            ) || definitions.len() != 1
            {
                continue;
            }
            merged = instances.len() >= 2;
            single_instance = if instances.len() == 1 {
                instances.into_iter().next()
            } else {
                None
            };
            let (token, name) = definitions.into_iter().next().expect("checked len == 1");
            let found: Vec<ProvenFact<MethodDefinition>> = self
                .facts()
                .find_methods(Some(token), &name)
                .into_iter()
                .filter(|fact| fact.value.generic_arity > 0)
                .collect();
            if !found.is_empty() {
                return (found, input as i32, merged, single_instance);
            }
        }
        (Vec::new(), -1, merged, single_instance)
    }

    /// C# `IsSingleNonPrimitiveValueInstance`（7742–7760）。
    fn is_single_non_primitive_value_instance(&self, instance: &MethodKey) -> bool {
        for arg in instance
            .declaring_type
            .arguments()
            .iter()
            .chain(instance.arguments().iter())
        {
            if !super::fully_shared_generic_abi::FullySharedGenericAbi::is_fully_shared_generic_type(
                arg,
            ) && self.is_value_type_in(arg, None) == Some(true)
                && !Self::is_primitive_value_type_key(arg)
            {
                return true;
            }
        }
        false
    }

    /// C# `SelectCallCandidate`（8178–8357）：按调用点 SSA 已知类型给候选打分，
    /// 唯一最高分且 > 0 时胜出。
    pub(crate) fn select_call_candidate(
        &self,
        method: &SsaMethod,
        operation: &SsaOperation,
        candidates: &[ProvenFact<MethodDefinition>],
    ) -> Option<ProvenFact<MethodDefinition>> {
        let mut inputs_by_register: IndexMap<&str, &SsaValue> = IndexMap::new();
        let mut positional_inputs: Vec<&SsaValue> = Vec::new();
        for id in operation.inputs.iter() {
            let Some(value) = method.values.get(id) else {
                continue;
            };
            positional_inputs.push(value);
            if !value.variable.is_empty() {
                inputs_by_register
                    .entry(value.variable.as_ref())
                    .or_insert(value);
            }
        }
        let has_register_names = !inputs_by_register.is_empty();
        let output = operation
            .outputs
            .first()
            .and_then(|id| method.values.get(id));
        let mut scored: Vec<(&ProvenFact<MethodDefinition>, i32)> = Vec::new();
        for candidate in candidates {
            let definition = &candidate.value;
            let parameter_count = definition.parameters.count.max(0) as usize;
            let mut score: i32 = 0;
            let mut mismatch = false;
            let is_static = definition.is_static.unwrap_or(self.default_is_static);

            // 1) 实例方法优先校验 x0（this）与声明类型的一致性。
            if !is_static
                && let Some(owner_fact) = self.type_definition(definition.declaring_type_index)
            {
                let this_val = if has_register_names {
                    inputs_by_register.get("x0").copied()
                } else {
                    positional_inputs.first().copied()
                };
                if let Some(this_val) = this_val
                    && !this_val.ty.is_unknown()
                {
                    let owner = &owner_fact.value;
                    let owner_key = self.declaring_type_key_of(owner);
                    let owner_constraint = if self.is_value_type_in_index(owner.index) {
                        TypeConstraint::ManagedByRef {
                            ty: Some(owner_key.clone()),
                            evidence: candidate.evidence.clone(),
                            direction: ByRefDirection::Ref,
                            erased_reference: false,
                        }
                    } else {
                        TypeConstraint::ManagedReference {
                            ty: Some(owner_key.clone()),
                            evidence: candidate.evidence.clone(),
                        }
                    };
                    let name_matches = match &this_val.ty {
                        TypeConstraint::ManagedReference {
                            ty: Some(actual_ref), ..
                        } => {
                            actual_ref.name == owner_key.name
                                && actual_ref.namespace == owner_key.namespace
                        }
                        _ => false,
                    };
                    if TypeConstraintShape::same(Some(&owner_constraint), Some(&this_val.ty))
                        || name_matches
                    {
                        score += 16;
                    } else if let TypeConstraint::ManagedReference {
                        ty: Some(actual_ref),
                        ..
                    } = &this_val.ty
                        && !(actual_ref.namespace.as_ref() == "System"
                            && actual_ref.name.as_ref() == "Object")
                    {
                        score -= 12;
                        mismatch = true;
                    }
                }
            }

            // 2) 返回值类型一致性校验。
            if let Some(output) = output
                && let Some(return_index) = definition.return_type_index
            {
                let return_type = self.resolve_type(return_index, &candidate.evidence, 0);
                if !output.ty.is_unknown() {
                    if TypeConstraintShape::same(Some(&return_type), Some(&output.ty)) {
                        score += 8;
                    } else if let TypeConstraint::ManagedValue { ty, .. } = &return_type
                        && ty.namespace.as_ref() == "System"
                        && ty.name.as_ref() == "Void"
                        && matches!(
                            output.ty,
                            TypeConstraint::Integer { .. }
                                | TypeConstraint::Float { .. }
                                | TypeConstraint::ManagedReference { .. }
                        )
                    {
                        score -= 4;
                    }
                }
            }

            // 3) 按 AAPCS64 寄存器映射逐形参核对已知类型。
            if !definition.parameter_type_indices.is_empty()
                && definition.parameter_type_indices.len() == parameter_count
            {
                let mut gpr: i32 = if is_static { 0 } else { 1 };
                let mut simd: i32 = 0;
                for index in 0..parameter_count {
                    let declared = self.resolve_type(
                        definition.parameter_type_indices[index],
                        &candidate.evidence,
                        0,
                    );
                    let actual_val: Option<&SsaValue> = if has_register_names {
                        if matches!(declared, TypeConstraint::Float { .. }) {
                            if simd < 8 {
                                let key_v = format!("v{simd}");
                                let key_s = format!("s{simd}");
                                let key_d = format!("d{simd}");
                                let val = inputs_by_register
                                    .get(key_v.as_str())
                                    .or_else(|| inputs_by_register.get(key_s.as_str()))
                                    .or_else(|| inputs_by_register.get(key_d.as_str()))
                                    .copied();
                                simd += 1;
                                val
                            } else {
                                None
                            }
                        } else if gpr < 8 {
                            let key_x = format!("x{gpr}");
                            let key_w = format!("w{gpr}");
                            let val = inputs_by_register
                                .get(key_x.as_str())
                                .or_else(|| inputs_by_register.get(key_w.as_str()))
                                .copied();
                            gpr += 1;
                            val
                        } else {
                            None
                        }
                    } else {
                        let offset = if !is_static
                            && positional_inputs.len() == parameter_count + 1
                        {
                            1
                        } else {
                            0
                        };
                        if index + offset < positional_inputs.len() {
                            Some(positional_inputs[index + offset])
                        } else {
                            None
                        }
                    };
                    if let Some(actual_val) = actual_val
                        && !actual_val.ty.is_unknown()
                        && TypeConstraintShape::same(Some(&declared), Some(&actual_val.ty))
                    {
                        score += 4;
                    }
                }
            }

            if !mismatch || score > 0 {
                scored.push((candidate, score));
            }
        }
        if scored.is_empty() {
            return None;
        }
        let best = scored.iter().map(|(_, score)| *score).max().unwrap_or(0);
        let winners: Vec<&ProvenFact<MethodDefinition>> = scored
            .iter()
            .filter(|(_, score)| *score == best)
            .map(|(candidate, _)| *candidate)
            .collect();
        (best > 0 && winners.len() == 1).then(|| winners[0].clone())
    }

    /// C# `MethodIdentityIndex`（8359–8396）：token / 方法名 → 方法下标（按方法数失效）。
    pub(crate) fn method_identity_index(
        &self,
    ) -> (
        Arc<rustc_hash::FxHashMap<u32, Vec<i32>>>,
        Arc<rustc_hash::FxHashMap<String, Vec<i32>>>,
    ) {
        {
            let guard = self
                .method_identity_cache
                .lock()
                .expect("method identity cache poisoned");
            if let Some((by_token, by_name, count)) = guard.as_ref()
                && *count == self.facts().methods().len()
            {
                return (by_token.clone(), by_name.clone());
            }
        }
        let mut by_token: rustc_hash::FxHashMap<u32, Vec<i32>> =
            rustc_hash::FxHashMap::default();
        let mut by_name: rustc_hash::FxHashMap<String, Vec<i32>> =
            rustc_hash::FxHashMap::default();
        for (index, method) in self.facts().methods() {
            if let Some(token) = method.value.token {
                by_token.entry(token).or_default().push(*index);
            }
            by_name
                .entry(method.value.name.clone())
                .or_default()
                .push(*index);
        }
        let by_token = Arc::new(by_token);
        let by_name = Arc::new(by_name);
        *self
            .method_identity_cache
            .lock()
            .expect("method identity cache poisoned") = Some((
            by_token.clone(),
            by_name.clone(),
            self.facts().methods().len(),
        ));
        (by_token, by_name)
    }

    /// C# `SameTypeLoosely`（8398–8418）。
    fn same_type_loosely(owner: &TypeKey, requested: &TypeKey) -> bool {
        if owner.name != requested.name {
            return false;
        }
        if requested.namespace.is_empty() || owner.namespace.is_empty() {
            return true;
        }
        let requested_suffix = format!(".{}", requested.namespace);
        let owner_suffix = format!(".{}", owner.namespace);
        owner.namespace.ends_with(&requested_suffix)
            || requested.namespace.ends_with(&owner_suffix)
    }

    /// C# `EnclosingTypeMatches`（8469–8483）。
    fn enclosing_type_matches(&self, script_type: &TypeKey, declaring_type_index: i32) -> bool {
        let script_outer = super::compiler_generated_names::CompilerGeneratedNames::nested_simple_name(
            &script_type.namespace,
        );
        if script_outer.is_empty() {
            return false;
        }
        let Some(nested_fact) = self.type_definition(declaring_type_index) else {
            return false;
        };
        let Some(outer_index) = nested_fact.value.declaring_type_index else {
            return false;
        };
        let Some(outer) = self.type_key_for(outer_index) else {
            return false;
        };
        super::compiler_generated_names::CompilerGeneratedNames::same_type_name(
            &script_outer,
            &outer.name,
        ) || super::compiler_generated_names::CompilerGeneratedNames::script_mentions_enclosing(
            &format!("{}.{}", script_type.namespace, script_type.name),
            &outer.name,
        )
    }

    /// C# `TryPickUniqueMethod`（8420–8467）。
    fn try_pick_unique_method(
        &self,
        by_token: &[ProvenFact<MethodDefinition>],
        key: &MethodKey,
    ) -> Option<ProvenFact<MethodDefinition>> {
        if by_token.len() == 1 {
            return Some(by_token[0].clone());
        }
        if by_token.is_empty() {
            return None;
        }
        fn trim_dll(name: &str) -> &str {
            if name.len() >= 4
                && name
                    .get(name.len() - 4..)
                    .is_some_and(|suffix| suffix.eq_ignore_ascii_case(".dll"))
            {
                &name[..name.len() - 4]
            } else {
                name
            }
        }
        let same_assembly = |left: &str, right: &str| -> bool {
            if left.is_empty() || right.is_empty() {
                return false;
            }
            left == right || trim_dll(left).eq_ignore_ascii_case(trim_dll(right))
        };
        let by_assembly: Vec<&ProvenFact<MethodDefinition>> = by_token
            .iter()
            .filter(|method| {
                same_assembly(
                    &self.assembly_name_of(method.value.declaring_type_index),
                    &key.declaring_type.assembly,
                )
            })
            .collect();
        if by_assembly.len() == 1 {
            return Some(by_assembly[0].clone());
        }
        let pool: Vec<&ProvenFact<MethodDefinition>> = if !by_assembly.is_empty() {
            by_assembly
        } else {
            by_token.iter().collect()
        };
        let by_type: Vec<&ProvenFact<MethodDefinition>> = pool
            .iter()
            .filter(|method| {
                self.type_key_for(method.value.declaring_type_index)
                    .is_some_and(|owner| {
                        super::compiler_generated_names::CompilerGeneratedNames::same_type_name(
                            &owner.name,
                            &key.declaring_type.name,
                        ) || super::compiler_generated_names::CompilerGeneratedNames::script_mentions_type_shared(
                            &key.declaring_type.name,
                            &owner.name,
                        )
                    })
            })
            .copied()
            .collect();
        if by_type.len() == 1 {
            return Some(by_type[0].clone());
        }
        let by_enclosing: Vec<&ProvenFact<MethodDefinition>> = if !by_type.is_empty() {
            by_type
        } else {
            pool
        }
        .into_iter()
        .filter(|method| {
            self.enclosing_type_matches(&key.declaring_type, method.value.declaring_type_index)
        })
        .collect();
        (by_enclosing.len() == 1).then(|| by_enclosing[0].clone())
    }

    /// C# `Describe`（9842–9846）。
    fn describe_type_definition(definition: &TypeDefinition) -> String {
        format!(
            " | idx={} ns='{}' name='{}' outer={} inst={} fields={}..{}",
            definition.index,
            definition.namespace,
            definition.name,
            definition
                .declaring_type_index
                .map(|v| v.to_string())
                .unwrap_or_else(|| "-".to_string()),
            definition
                .instance_size
                .map(|v| v.to_string())
                .unwrap_or_else(|| "-".to_string()),
            definition.fields.start,
            definition.fields.start + definition.fields.count
        )
    }

    /// C# `DescribeKey`（9822–9840）。
    pub(crate) fn describe_key(&self, key: &TypeKey) -> String {
        let types = self.types_matching(key, None);
        let mut builder = String::new();
        builder.push_str(&format!(
            "key={} matches={} def={}",
            key,
            types.len(),
            self.type_definition_for(key)
                .map(|value| value.to_string())
                .unwrap_or_else(|| "-".to_string())
        ));
        for type_fact in types.iter().take(4) {
            builder.push_str(&Self::describe_type_definition(&type_fact.value));
        }
        let named = self.types_named_like(key);
        builder.push_str(&format!(" named={}", named.len()));
        for type_fact in named.iter().take(6) {
            builder.push_str(&Self::describe_type_definition(&type_fact.value));
        }
        builder
    }

    /// C# `MethodsByAddress()`（6684–6691）：唯一地址表（同址多个不收录）。
    fn ensure_methods_by_address_caches(&self) {
        if self
            .methods_by_address_cache
            .lock()
            .expect("methods cache poisoned")
            .is_some()
        {
            return;
        }
        let mut grouped: IndexMap<u64, Vec<ProvenFact<MethodDefinition>>> = IndexMap::new();
        for method in self.facts().methods().values() {
            if let Some(address) = method.value.native_address
                && address > 0
            {
                grouped.entry(address).or_default().push(method.clone());
            }
        }
        let mut unique: IndexMap<u64, ProvenFact<MethodDefinition>> = IndexMap::new();
        let mut multi: IndexMap<u64, Vec<ProvenFact<MethodDefinition>>> = IndexMap::new();
        for (address, mut group) in grouped {
            if group.len() == 1 {
                unique.insert(address, group.remove(0));
            } else if group.len() > 1 {
                multi.insert(address, group);
            }
        }
        *self
            .methods_by_address_cache
            .lock()
            .expect("methods cache poisoned") = Some(unique);
        *self
            .methods_by_address_multi_cache
            .lock()
            .expect("methods cache poisoned") = Some(multi);
    }

    /// C# `FindMethodAt`（6666–6670）。
    pub(crate) fn find_method_at(&self, address: Option<u64>) -> Option<ProvenFact<MethodDefinition>> {
        let entry = address?;
        self.ensure_methods_by_address_caches();
        let found = self
            .methods_by_address_cache
            .lock()
            .expect("methods cache poisoned")
            .as_ref()
            .and_then(|map| map.get(&entry).cloned())?;
        found.can_rewrite().then_some(found)
    }

    /// C# `MethodsByTokenAndImage()`（6695–6704）：(程序集, token) → 唯一方法定义。
    pub(crate) fn methods_by_token_and_image(
        &self,
    ) -> Arc<IndexMap<(String, u32), ProvenFact<MethodDefinition>>> {
        {
            let guard = self
                .methods_by_token_and_image_cache
                .lock()
                .expect("token and image cache poisoned");
            if let Some(cached) = guard.as_ref() {
                return cached.clone();
            }
        }
        let mut grouped: IndexMap<(String, u32), Vec<ProvenFact<MethodDefinition>>> =
            IndexMap::new();
        for fact in self.facts().methods().values() {
            let Some(token) = fact.value.token else {
                continue;
            };
            if token == 0 {
                continue;
            }
            let assembly = self
                .type_key_for(fact.value.declaring_type_index)
                .map(|key| key.assembly.to_string())
                .unwrap_or_default();
            grouped
                .entry((assembly, token))
                .or_default()
                .push(fact.clone());
        }
        let map: IndexMap<(String, u32), ProvenFact<MethodDefinition>> = grouped
            .into_iter()
            .filter(|(_, group)| group.len() == 1)
            .map(|(key, mut group)| (key, group.remove(0)))
            .collect();
        let map = Arc::new(map);
        *self
            .methods_by_token_and_image_cache
            .lock()
            .expect("token and image cache poisoned") = Some(map.clone());
        map
    }

    /// C# `MethodsByAddressMulti()`（6709–6715）：同址多方法组。
    pub(crate) fn methods_by_address_multi(
        &self,
    ) -> IndexMap<u64, Vec<ProvenFact<MethodDefinition>>> {
        self.ensure_methods_by_address_caches();
        self.methods_by_address_multi_cache
            .lock()
            .expect("methods cache poisoned")
            .as_ref()
            .cloned()
            .unwrap_or_default()
    }
}

impl FactDbSemanticAdapters {
    /// C# `CensusBump`（FactDbSemanticAdapters.cs:142–167）：`IL2CPP_RESOLUTION_CENSUS=1`
    /// 时累计各原因计数，每 5000 次打印一次。
    pub(crate) fn census_bump(cause: &str) {
        static CENSUS: std::sync::OnceLock<std::sync::Mutex<(IndexMap<String, u64>, u64)>> =
            std::sync::OnceLock::new();
        if crate::cached_env!("IL2CPP_RESOLUTION_CENSUS") != Some("1") {
            return;
        }
        let census = CENSUS.get_or_init(|| std::sync::Mutex::new((IndexMap::new(), 0)));
        let mut guard = census.lock().expect("resolution census poisoned");
        *guard.0.entry(cause.to_string()).or_insert(0) += 1;
        guard.1 += 1;
        if guard.1 % 5000 == 0 {
            let mut pairs: Vec<(&String, &u64)> = guard.0.iter().collect();
            pairs.sort_by(|left, right| right.1.cmp(left.1));
            let text = pairs
                .iter()
                .map(|(key, value)| format!("{key}={value}"))
                .collect::<Vec<_>>()
                .join("  ");
            eprintln!("[census] {text}");
        }
    }

    /// C# `TraceRgctxMiss`（Runtime.cs:425–431）。
    pub(crate) fn trace_rgctx_miss(owner: &str, index: i32, stage: &str) {
        static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *TRACE.get_or_init(|| {
            crate::cached_env!("IL2CPP_TRACE_RGCTX") == Some("1")
        }) {
            eprintln!("[runtime] rgctx miss {stage}\t{owner}\t[{index}]");
        }
    }

    /// C# `TraceFieldType`（FactDbSemanticAdapters.cs:5535–5550）。
    pub(crate) fn trace_field_type(field: &FieldKey, field_type: &TypeConstraint) {
        static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*TRACE.get_or_init(|| {
            crate::cached_env!("IL2CPP_TRACE_TYPEKEY") == Some("1")
        }) {
            return;
        }
        let resolved = match field_type {
            TypeConstraint::ManagedValue { ty, .. } => ty.to_string(),
            other => other.variant_name().to_string(),
        };
        eprintln!("[fieldtype] {} -> {}", field.name, resolved);
    }

    /// C# `CatalogTypeIndex`（Catalog.cs:110–124）。
    pub(crate) fn catalog_type_index(&self, owner: &TypeKey, context: &TypeKey) -> Option<i32> {
        if let Some(exact) = self.type_definition_for(owner)
            && !self.is_ambiguous_type_name(owner)
        {
            return Some(exact);
        }
        let mut types = self.types_matching(owner, Some(context));
        if types.is_empty() && !owner.assembly.is_empty() {
            let mut stripped = owner.clone();
            stripped.assembly = Arc::from("");
            types = self.types_matching(&stripped, Some(context));
        }
        (types.len() == 1).then(|| types[0].value.index)
    }

    /// C# `StorageWidth`（Catalog.cs:271–282）。
    pub(crate) fn storage_width(
        &self,
        ty: &TypeConstraint,
        context: Option<&TypeKey>,
    ) -> i32 {
        match ty {
            TypeConstraint::Integer { width: 1, .. } => 1,
            TypeConstraint::Integer { width, .. } => (*width / 8).max(1),
            TypeConstraint::Float { width, .. } => *width / 8,
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } => (*width / 8).max(1),
                _ => 0,
            },
            TypeConstraint::ManagedReference { .. }
            | TypeConstraint::NativePointer { .. }
            | TypeConstraint::ManagedByRef { .. } => 8,
            TypeConstraint::ManagedValue { ty: key, .. } => {
                self.unboxed_instance_size(key, context).unwrap_or(0)
            }
            _ => 0,
        }
    }
}
