//! Port of `Khymics.Decompiler/Pipeline/NativeDecompilerSession.cs` (2,529 lines):
//! 拥有单个 IL2CPP 镜像的不可变事实与原生解码器，按根类型驱动管线分析方法；
//! 并行工作会话共享不可变事实（ELF、metadata、FactDb、边界、helper 绑定）但
//! 拥有独立解码器与管线（C# `SharedExportBundle`）。
//!
//! NOTE(port) — 集中缝面（其余均为 1:1 直译）：
//! - 解码器：C# 用 `CapstoneArm64Decoder`，Rust 侧尚无 Capstone 前端面
//!   （`Arm64MachineAnalysisStage::with_exarmo_decoder` 已立此先例）。精确缝：
//!   `khymics_frontend::disasm::capstone_arm64_decoder::CapstoneArm64Decoder`
//!   实现 `IInstructionDecoder` + `dispose(&self)`，落盘后把
//!   `make_decoder()` 换成它即可。本文件以 `ExarmoArm64Decoder` 代之并在
//!   `dispose` 处标注对应点。
//! - `LoadRuntimeHelperBindings`：落盘的 `layered_benchmark_runner` 只暴露
//!   `BenchmarkPreparationSeam` trait（无具体实现）。精确缝：
//!   `fn load_runtime_helper_bindings(configuration: &BenchmarkGameConfiguration,
//!   profile: &SourceProfileBundle, image: &ElfImage)
//!   -> Result<HelperAddressBindingTable, BenchmarkError>`。
//!   会话多一个入口构造面 [`NativeDecompilerSession::with_runtime_helper_loader`]
//!   接受该签名（`Arc<dyn Fn(&BenchmarkGameConfiguration, &SourceProfileBundle,
//!   &ElfImage) -> Result<HelperAddressBindingTable, String> + Send + Sync>`）；
//!   主构造面不带缝时、`runtimeFactEvidencePath` 非空也只能回退到符号绑定表，
//!   并在调用点以 `HELPER_RUNTIME_FACTS` 诊断明示（不静默吞）。
//! - 适配器缺面（`FactDbSemanticAdapters` 落盘版没有对应 setter/方法）：
//!   `CustomAttributes`（不透明 `Arc<()>` 槽无 setter）、`EnumFlags`/`ByRefLikeFlags`
//!   回调、`FieldMetadataTypeKind`、`HasAnyUserConversionOperator`、`DescribeUsageSlot`、
//!   `EnclosingTypeOfMethodAt`、`StructuredAccessorBodyLifter`。精确缝签名：
//!   `set_custom_attributes(&self, Option<Arc<CustomAttributeCatalog>>)`（或把槽
//!   换型为 `Arc<CustomAttributeCatalog<'static>>`）、
//!   `set_enum_flags(&self, Option<Arc<dyn Fn(i32) -> Option<bool> + Send + Sync>>)`、
//!   `set_by_ref_like_flags(&self, Option<Arc<dyn Fn(i32) -> Option<bool> + Send + Sync>>)`、
//!   `field_metadata_type_kind(&self, owner: &TypeKey, field_name: &str) -> Option<u8>`、
//!   `has_any_user_conversion_operator(&self, owner: &TypeKey) -> bool`、
//!   `describe_usage_slot(&self, address: u64) -> Option<UsageSlotDescription>`、
//!   `enclosing_type_of_method_at(&self, address: u64) -> Option<TypeKey>`、
//!   `set_structured_accessor_body_lifter(&self, Option<Arc<dyn Fn(&MethodKey)
//!   -> Option<StructuredMethod> + Send + Sync>>)`. 在缝落盘前，本文件按 C#
//!   原文算法用适配器公开面（facts 读面 + `match_unique_type`/`type_from_index` 等）
//!   在 [`SessionAdapterHelpers`] 一处复刻，行为逐行对应；`CustomAttributes` 则按
//!   任务书口径由本会话直接持有 canonical catalog，凡 C# 读
//!   `adapters.CustomAttributes` 处（友元程序集、`IsByRefLike`、绑定期
//!   `InstanceFieldLayoutBinder`）改读会话持有的 catalog，并把
//!   `get_internals_visible_to()` 的结果以 `HashMap<i32, Vec<String>>` 喂给
//!   `CalleeTemplateResolver::new` 的 `internals_visible_to` 缝。
//! - `CustomAttributeCatalog` 的 graph 面：C# `TryCreateMetadataTables` 在
//!   registration 类型表非空时带 `Il2CppTypeGraph` 建表；Rust 的 graph 借用镜像
//!   生命周期，catalog 无法自引用长存。精确缝：
//!   `CustomAttributeCatalog::read(metadata, model, Some(&graph))` 在
//!   `graph: Arc<Il2CppTypeGraph<'static>>`（镜像本身 `Arc` 化后以自引用结构持有）
//!   落盘。本文件以无 graph 的缓存版 `CustomAttributeCatalog::read(..., None)`
//!   代之（按 metadata 指针缓存的那份），graph 只在构造期以局部值服务
//!   `MetadataTypeNaming` 的捕获式消费方（`EnumMemberNamer`/`ParameterDefaultLookup`/
//!   `CSharpShellUsings` 均在构造时捕获答案，与 C# 持有引用等价）。
//! - 派发解析器：前端的 `FactDbVirtualDispatchResolver` 只有固有方法面、返回前端
//!   镜像的 `DispatchMethodInfo`/`InterfaceDispatchFacts`/`DelegateInvokeFacts`；
//!   passes 侧 trait 无人实现。本文件的 [`DispatchResolverAdapter`] 按字段逐字
//!   平移实现 `IVirtualDispatchResolver` + `INamedMethodResolver`。精确缝：把
//!   trait 实现搬到 `khymics-passes` 并删除本适配器。
//! - 视图面（`_fieldLookup as X`）：适配器已实现 `IMethodReturnTypeLookup`/
//!   `IConstructorSignatureLookup`/`IDelegateTypeLookup` 等 trait 的直接装入
//!   （`delegate_facts` 直装适配器面）；float/magnitude/operator 声明视图、
//!   `IEmptyMethodLookup` 与若干结构化槽位在适配器上只有固有方法面，装配时由
//!   本文件薄转接层逐字委托到固有面。精确缝：适配器补齐 trait `impl` 后可删
//!   转接层、直装 `adapters.clone()`。
//! - `EhFrameReader::parse` 失败：C# 抛 `InvalidDataException`；Rust 落盘面
//!   返回 `Result`。`ClampToEhFrame`/`fdeEnds` 处按同批
//!   `script_method_clones.rs`/`EhFrameExceptionRegionProvider::create` 先例
//!   退化为空 FDE 表（无 FDE 时本就只套体积上限），不编造边界。
//! - `ObjectDisposedException`/`KeyNotFoundException`/`InvalidDataException`/
//!   `ArgumentException`：统一收口 [`PipelineError::failed`]，类型名逐字保留
//!   （`DecompilerPipeline` 的取消/回退分支只认取消面，其余类型名只进诊断文本）。
//! - `_activeCancellation`（C# `AsyncLocal<CancellationToken>`）：Rust 以
//!   线程局部栈按会话身份（`Arc` 指针）建模 [`thread_local`] 的
//!   `ACTIVE_CANCELLATION`；同步分析代码下与 AsyncLocal 逐行等价。
//! - 构造返回值：C# 构造抛异常；Rust 落盘面为
//!   `PipelineResult<Arc<Self>>`（会话须以 `Arc` 持有，才能回填
//!   `ClosureMethodResolver::attach`/`CalleeTemplateResolver::attach` 的
//!   `Arc<dyn …Seam>` 与钩子弱引用槽）。

use std::any::Any;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};

use indexmap::{IndexMap, IndexSet};
use khymics_core::evidence::{EvidenceConfidence, EvidenceSet, ProvenFact};
use khymics_core::ir::{CallDispatch, SemanticMethod, TypeConstraint};
use khymics_core::model::{CancellationToken, FieldKey, MethodKey, TargetAbi, TypeKey};
use khymics_emit::csharp_coercion::{CSharpCoercion, CSharpCoercionHooks, CoercionScopeRestore};
use khymics_emit::csharp_emitter::CSharpEmitter;
use khymics_emit::csharp_names;
use khymics_emit::csharp_shell_usings::CSharpShellUsings;
use khymics_emit::csharp_type_renderer::CSharpTypeRenderer;
use khymics_emit::enum_member_namer::EnumMemberNamer;
use khymics_emit::parameter_default_lookup::{
    IParameterAttributeCatalog, IParameterDefaultLookup, ParameterDefaultLookup,
};
use khymics_frontend::binary::eh_frame_reader::EhFrameReader;
use khymics_frontend::binary::elf_image::ElfImage;
use khymics_frontend::binary::elf_models::ElfMachine;
use khymics_frontend::binary::elf_plt_symbols::ElfPltSymbols;
use khymics_frontend::binary::error::BinaryImageError;
use khymics_frontend::binary::first_argument_return::FirstArgumentReturn;
use khymics_frontend::binary::il2cpp_defaults_locator::Il2CppDefaultsLocator;
use khymics_frontend::disasm::arm64_control_flow_graph::ControlFlowGraphOptions;
use khymics_frontend::disasm::arm64_jump_table_resolver::{
    ImageJumpTableResolver, JumpTableRegistry, ResolvedJumpTable,
};
use khymics_frontend::disasm::arm64_lift_context::EmptyRetCallKind;
use khymics_frontend::disasm::call_clone_resolver::ImageCallCloneResolver;
use khymics_frontend::disasm::exarmo::ExarmoArm64Decoder;
use khymics_frontend::disasm::aarch32::eh_region_provider::EhabiExceptionRegionProvider;
use khymics_frontend::disasm::exception_region_provider::{
    EhFrameExceptionRegionProvider, IExceptionRegionProvider,
};
use khymics_frontend::disasm::instruction_model::{IInstructionDecoder, RegisterClass};
use khymics_frontend::disasm::method_boundaries::{
    IMethodBoundaryProvider, MethodBoundary, MethodBoundaryMap,
};
use khymics_frontend::disasm::native_body_resolver::ImageNativeBodyResolver;
use khymics_frontend::disasm::no_return_analysis::{NoReturnAnalysis, NoReturnAnalysisResult};
use khymics_frontend::disasm::outlined_thunk_resolver::ImageOutlinedThunkResolver;
use khymics_frontend::disasm::tail_unmerging::TailUnmerging;
use khymics_frontend::metadata::custom_attribute_reader::CustomAttributeCatalog;
use khymics_frontend::metadata::fact_db::FactDb;
use khymics_frontend::metadata::fact_db_virtual_dispatch_resolver::{
    DelegateInvokeFacts as FrontendDelegateInvokeFacts,
    DispatchMethodInfo as FrontendDispatchMethodInfo, FactDbVirtualDispatchResolver,
    FactDbVirtualDispatchResolverOptions, InterfaceDispatchFacts as FrontendInterfaceDispatchFacts,
};
use khymics_frontend::metadata::fact_models::MethodDefinition;
use khymics_frontend::metadata::field_rva_table::FieldRvaTable;
use khymics_frontend::metadata::generic_inst_binder::GenericInstBinder;
use khymics_frontend::metadata::global_metadata::GlobalMetadata;
use khymics_frontend::metadata::il2cpp_type_graph::Il2CppTypeGraph;
use khymics_frontend::metadata::instance_field_layout_binder::InstanceFieldLayoutBinder;
use khymics_frontend::metadata::metadata_codec::IMetadataCodec;
use khymics_frontend::metadata::metadata_fact_providers::MetadataFactProviders;
use khymics_frontend::metadata::metadata_member_reader;
use khymics_frontend::metadata::metadata_members::MetadataMemberModel;
use khymics_frontend::metadata::metadata_type_naming::MetadataTypeNaming;
use khymics_frontend::metadata::metadata_usage_slot_scanner::MetadataUsageSlotScanner;
use khymics_frontend::metadata::method_spec_binder::MethodSpecBinder;
use khymics_frontend::metadata::registration_discovery::RegistrationDiscovery;
use khymics_frontend::metadata::registration_metadata_usage_binder::RegistrationMetadataUsageBinder;
use khymics_frontend::metadata::registration_reader::RegistrationReader;
use khymics_frontend::metadata::rgctx_binder::RgctxBinder;
use khymics_frontend::metadata::type_model_binder::TypeModelBinder;
use khymics_frontend::profiles::compiled_layout_lookup::CompiledLayoutLookup;
use khymics_frontend::profiles::il2cpp_runtime_layout::Il2CppRuntimeLayout;
use khymics_frontend::profiles::portable_registration_layout::PortableRegistrationLayout;
use khymics_frontend::profiles::profile_fingerprint::ProfileFingerprint;
use khymics_frontend::profiles::source_profile_catalog::SourceProfileCatalog;
use khymics_frontend::profiles::source_profile_json::SourceProfileJson;
use khymics_frontend::profiles::source_profile_models::{SourceProfileBundle, schemas};
use khymics_frontend::profiles::target_registration_acceptance::TargetRegistrationAcceptance;
use khymics_passes::analysis::pointer_extent::PointerExtent;
use khymics_passes::semantics::empty_method_lookup::IEmptyMethodLookup;
use khymics_passes::semantics::fact_db_semantic_adapters::FactDbSemanticAdapters;
use khymics_passes::semantics::fact_db_semantic_adapters_inlined_accessors::FactDbSemanticAdaptersInlinedAccessors;
use khymics_passes::semantics::fact_db_semantic_adapters_invoked_calls::FactDbSemanticAdaptersInvokedCalls;
use khymics_passes::semantics::float_bit_pattern_folding::IMethodDeclarationLookup as FloatMethodDeclarationLookup;
use khymics_passes::semantics::fully_shared_generic_abi;
use khymics_passes::semantics::helper_symbol_binder::HelperSymbolBinder;
use khymics_passes::semantics::helper_wrapper_binder::{
    HelperWrapperBinder, HelperWrapperBinderOptions,
};
use khymics_passes::semantics::inlined_accessors::{
    IInlinedAccessorPolicy, InlinedForwarder, InlinedTransformingSetter,
};
use khymics_passes::semantics::internal_call_names::InternalCallNames;
use khymics_passes::semantics::operator_declarations::{
    IMethodDeclarationLookup as OperatorMethodDeclarationLookup, IOperatorDeclarationLookup,
};
use khymics_passes::semantics::runtime_operations::{
    HelperAddressBindingTable, HelperEffect,
};
use khymics_passes::semantics::semantic_dump;
use khymics_passes::semantics::semantic_resolvers::{
    DelegateInvokeFacts as PassesDelegateInvokeFacts,
    DispatchMethodInfo as PassesDispatchMethodInfo, ICallTargetResolver,
    IDeclaredFieldAccessibility, IEntryRegisterUse, IFieldInitializerData, IInitOnlyFieldLookup,
    IInstanceFieldLookup, IMethodReturnTypeLookup, INamedMethodResolver, IStaticFieldLookup,
    ITrivialConstructorLookup, IUsageAddressLookup, IVirtualDispatchResolver, InstanceFieldBinding,
    InterfaceDispatchFacts as PassesInterfaceDispatchFacts, MetadataUsageBinding,
    is_primitive_value_type,
};
use khymics_passes::semantics::vector3_magnitude_folding::IMethodDeclarationLookup as MagnitudeMethodDeclarationLookup;
use khymics_passes::structuring::jump_table_switch_provider::JumpTableSwitchProvider;
use khymics_passes::structuring::structured_ast::{StructuredMethod, StructuredStatement};
use khymics_passes::structuring::structuring_options::{IEnumMemberNamer, StructuringOptions};
use khymics_passes::structuring::value_function_templates::{
    SharedValueFunctionTemplates, ValueFunctionTemplates,
};

use crate::benchmarking::elf_plt_math_call_resolver::ElfPltMathCallResolver;
use crate::benchmarking::generic_method_pointer_catalog::GenericMethodPointerCatalog;
use crate::benchmarking::layered_benchmark_runner::BenchmarkGameConfiguration;
use crate::benchmarking::libm_math_bindings::LibmMathBindings;
use crate::benchmarking::native_method_catalog::NativeMethodCatalog;
use crate::benchmarking::registration_method_binder::RegistrationMethodBinder;
use crate::benchmarking::script_branch_thunks::ScriptBranchThunks;
use crate::benchmarking::script_call_target_resolver::ScriptCallTargetResolver;
use crate::benchmarking::script_method_catalog::{
    ScriptMethodCatalog, ScriptMethodRecord, ScriptStringRecord,
};
use crate::benchmarking::script_method_clones::{MethodShape, ScriptMethodClones};
use crate::benchmarking::script_signature_type_model::ScriptSignatureTypeModel;

use super::arm64_machine_analysis_stage::{Arm64AnalysisContext, Arm64MachineAnalysisStage};
use super::callee_template_resolver::{
    CalleeBodyCache, CalleeBodyCacheInner, CalleeJumpTableCache, CalleeStructuredBodyCache,
    CalleeStructuredBodyCacheInner, CalleeTemplateResolver, CalleeTemplateSession,
};
use super::closure_method_resolver::{ClosureMethodResolver, NativeDecompilerSessionSeam};
use super::declared_argument_objects::DeclaredArgumentObjects;
use super::decompiler_pipeline::{DecompilerPipeline, SpecializationWithdrawalQueue};
use super::default_semantic_analysis_stage::{
    DefaultSemanticAnalysisStage, SemanticFieldLookupViews,
};
use super::default_ssa_analysis_stage::DefaultSsaAnalysisStage;
use super::default_structuring_stage::DefaultStructuringStage;
use super::elf_constant_memory_reader::ElfConstantMemoryReader;
use super::elf_entry_register_use::ElfEntryRegisterUse;
use super::elf_entry_stack_argument_use::ElfEntryStackArgumentUse;
use super::elf_pointer_extent::ElfPointerExtent;
use super::managed_entry_register_bound::ManagedEntryRegisterBound;
use super::pipeline_contracts::{
    MethodAnalysisRequest, MethodAnalysisResult, PipelineError, PipelineResult, throw_if_cancelled,
};
use super::plt_imported_symbol_resolver::PltImportedSymbolResolver;
use super::script_delegate_signatures::ScriptDelegateSignatures;
use super::script_method_names::ScriptMethodNames;

/// C# `private const int MaxAccessorBytes`（缺省构造上限保留见 `new` 签名默认值）。
const DEFAULT_MAXIMUM_METHOD_BYTES: i32 = 64 * 1024;
const MAX_ACCESSOR_BYTES: u64 = 2048;
const MAX_SHARED_ACCESSOR_BODIES: usize = 4096;
const MAX_NESTED_LIFT_DEPTH: i32 = 2;
/// 原生函数内联的体积上限：128 条指令（覆盖描出的清理桩及 Vector3.Angle / Quaternion
/// 乘法等 `_inline` 本地副本）。C# `private const ulong MaximumNativeFunctionBytes = 512`。
const MAXIMUM_NATIVE_FUNCTION_BYTES: u64 = 512;

fn env_is(name: &str, value: &str) -> bool {
    std::env::var(name).ok().as_deref() == Some(value)
}

/// Set `KHYMICS_TIMING=1` to print per-phase wall-clock timings of session
/// construction (diagnostic only; zero cost when the variable is unset).
struct PhaseTimer {
    enabled: bool,
    total: std::time::Instant,
    last: std::time::Instant,
}

impl PhaseTimer {
    fn new() -> Self {
        let now = std::time::Instant::now();
        Self {
            enabled: std::env::var_os("KHYMICS_TIMING").is_some(),
            total: now,
            last: now,
        }
    }

    fn mark(&mut self, label: &str) {
        if !self.enabled {
            return;
        }
        let now = std::time::Instant::now();
        eprintln!(
            "[timing] {label:<40} {:>9.1} ms  (total {:>9.1} ms)",
            (now - self.last).as_secs_f64() * 1000.0,
            (now - self.total).as_secs_f64() * 1000.0
        );
        self.last = now;
    }
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// `StripDll`（C# 私有静态 helper，逐行对应）。
fn strip_dll(name: &str) -> String {
    if name.len() >= 4 && name[name.len() - 4..].eq_ignore_ascii_case(".dll") {
        name[..name.len() - 4].to_string()
    } else {
        name.to_string()
    }
}

/// C# `ArgumentException.ThrowIfNullOrWhiteSpace` 的收口面。
fn throw_if_blank(value: Option<&str>, parameter: &str) -> PipelineResult<()> {
    match value {
        Some(text) if !text.trim().is_empty() => Ok(()),
        _ => Err(PipelineError::failed(
            "ArgumentException",
            format!("The value cannot be an empty string. (Parameter '{parameter}')"),
        )),
    }
}

fn invalid_data(message: impl Into<String>) -> PipelineError {
    PipelineError::failed("InvalidDataException", message)
}

fn binary_error(error: BinaryImageError) -> PipelineError {
    PipelineError::failed("InvalidDataException", error.to_string())
}

thread_local! {
    /// C# `AsyncLocal<CancellationToken>`（按会话身份分栈，见文件头 NOTE）。
    static ACTIVE_CANCELLATION: RefCell<HashMap<usize, Vec<CancellationToken>>> =
        RefCell::new(HashMap::new());
    /// C# `AsyncLocal<WeakReference<NativeDecompilerSession>?> s_emitHooksOwner`。
    static EMIT_HOOKS_OWNER: RefCell<Option<Weak<NativeDecompilerSession>>> =
        RefCell::new(None);
    /// C# `_liftingAccessors`（`HashSet<ulong>` 防重入 + 嵌套深度计数）。并行 worker 共用
    /// 一个会话，共享一张集会把别的 worker 正在提升的同一个访问器当成重入（返回 None），
    /// 也会把它的嵌套深度算到本线程头上，按线程记（同 `callee_template_resolver::LIFTING`）。
    static LIFTING_ACCESSORS: RefCell<HashSet<u64>> = RefCell::new(HashSet::new());
}

fn accessor_lifting_contains(address: u64) -> bool {
    LIFTING_ACCESSORS.with(|set| set.borrow().contains(&address))
}

fn accessor_lifting_insert(address: u64) {
    LIFTING_ACCESSORS.with(|set| {
        set.borrow_mut().insert(address);
    });
}

fn accessor_lifting_remove(address: u64) {
    LIFTING_ACCESSORS.with(|set| {
        set.borrow_mut().remove(&address);
    });
}

fn accessor_lifting_len() -> i32 {
    LIFTING_ACCESSORS.with(|set| set.borrow().len() as i32)
}

fn session_id(session: &NativeDecompilerSession) -> usize {
    session as *const NativeDecompilerSession as usize
}

fn active_token_for(id: usize) -> CancellationToken {
    ACTIVE_CANCELLATION.with(|stacks| {
        stacks
            .borrow()
            .get(&id)
            .and_then(|stack| stack.last().cloned())
            .unwrap_or_default()
    })
}

fn push_active_token(id: usize, token: CancellationToken) {
    ACTIVE_CANCELLATION.with(|stacks| {
        stacks.borrow_mut().entry(id).or_default().push(token);
    });
}

fn pop_active_token(id: usize) {
    ACTIVE_CANCELLATION.with(|stacks| {
        let mut stacks = stacks.borrow_mut();
        if let Some(stack) = stacks.get_mut(&id) {
            stack.pop();
            if stack.is_empty() {
                stacks.remove(&id);
            }
        }
    });
}

/// 离开作用域还原上一层取消令牌（C# `previousCancellation` 的 RAII 面）。
struct ActiveCancellationScope {
    id: usize,
}

impl ActiveCancellationScope {
    fn enter(session: &NativeDecompilerSession, token: &CancellationToken) -> Self {
        let id = session_id(session);
        push_active_token(id, token.clone());
        Self { id }
    }
}

impl Drop for ActiveCancellationScope {
    fn drop(&mut self) {
        pop_active_token(self.id);
    }
}

/// C# `BuildCoercionHooks` 的弱引用面：钩子闭包捕获本面而不是会话本身；
/// `Live()` = 弱引用升级成功且未 Dispose。构造期（弱引用槽尚空）退回直接
/// 持有的适配器面，保证构造期装上的钩子缓存与 C# 「构造当下即可用同一份
/// `_adapters`」逐行等价；会话图本体（管线/闭包/被调方缓存）不被钩子钉留。
struct CoercionLive {
    weak: Arc<Mutex<Option<Weak<NativeDecompilerSession>>>>,
    adapters: Arc<FactDbSemanticAdapters>,
    enum_slot: Arc<Mutex<Option<Arc<dyn IEnumMemberNamer>>>>,
    disposed: Arc<AtomicBool>,
}

impl CoercionLive {
    fn new(
        adapters: Arc<FactDbSemanticAdapters>,
        enum_slot: Arc<Mutex<Option<Arc<dyn IEnumMemberNamer>>>>,
        disposed: Arc<AtomicBool>,
    ) -> Self {
        Self {
            weak: Arc::new(Mutex::new(None)),
            adapters,
            enum_slot,
            disposed,
        }
    }

    /// C# `Live()?._adapters`。
    fn adapters(&self) -> Option<Arc<FactDbSemanticAdapters>> {
        if self.disposed.load(Ordering::SeqCst) {
            return None;
        }
        let weak = lock(&self.weak).clone();
        match weak {
            Some(weak) => weak.upgrade().map(|session| session.adapters.clone()),
            None => Some(self.adapters.clone()),
        }
    }

    /// C# `Live()?._enumMembers`（动态委托，见 `BuildCoercionHooks` 注释）。
    fn enum_members(&self) -> Option<Arc<dyn IEnumMemberNamer>> {
        if self.disposed.load(Ordering::SeqCst) {
            return None;
        }
        let weak = lock(&self.weak).clone();
        match weak {
            Some(weak) => weak
                .upgrade()
                .and_then(|session| lock(&session.enum_members_slot).clone()),
            None => lock(&self.enum_slot).clone(),
        }
    }

    fn bind_weak(&self, weak: Weak<NativeDecompilerSession>) {
        *lock(&self.weak) = Some(weak);
    }
}

/// `IParameterDefaultLookup` 需要的目录面（见文件头 NOTE）：直接转调 canonical
/// `CustomAttributeCatalog` 的两个公开查询。
struct ParameterAttributeCatalogAdapter {
    catalog: Arc<CustomAttributeCatalog<'static>>,
}

impl IParameterAttributeCatalog for ParameterAttributeCatalogAdapter {
    fn get_parameter_decimal_constant(
        &self,
        declaring_type_index: i32,
        parameter_token: u32,
    ) -> Option<String> {
        self.catalog
            .get_parameter_decimal_constant(declaring_type_index, parameter_token)
    }

    fn get_parameter_date_time_constant_ticks(
        &self,
        declaring_type_index: i32,
        parameter_token: u32,
    ) -> Option<i64> {
        self.catalog
            .get_parameter_datetime_constant_ticks(declaring_type_index, parameter_token)
    }
}

/// `FieldRvaTable` 到 passes 侧 `IFieldInitializerData` 的会话层适配
/// （前端类型不能反向实现 passes trait）。全局字段下标按 facts 现查：
/// 声明类型 = 字段下标记在表里那一条的 `declaring_type_index`，局部下标
/// 在该类型字段段内的位置。
struct FieldRvaAdapter {
    table: Arc<FieldRvaTable>,
    facts: Arc<FactDb>,
}

impl IFieldInitializerData for FieldRvaAdapter {
    fn try_ref(&self, field_ref_index: i32) -> Option<(i32, i32)> {
        self.table.try_ref(field_ref_index)
    }

    fn try_get(&self, field_ref_index: i32, byte_count: i32) -> Option<Vec<u8>> {
        self.table
            .try_get(field_ref_index, byte_count, |type_index, field_index| {
                let model = self.facts.type_models().get(&type_index)?;
                if !model.can_rewrite() {
                    return None;
                }
                let definition = model
                    .value
                    .type_definition_index
                    .or(model.value.generic_definition_index)?;
                let owner = self.facts.types().get(&definition)?;
                if !owner.can_rewrite() {
                    return None;
                }
                let start = owner.value.fields.start;
                let count = owner.value.fields.count;
                if field_index < 0 || field_index >= count {
                    return None;
                }
                start.checked_add(field_index)
            })
    }
}

/// 平凡构造字段视图的会话层转接（适配器固有面同名同形，见文件头 NOTE）。
struct TrivialConstructorShim {
    adapters: Arc<FactDbSemanticAdapters>,
}

impl ITrivialConstructorLookup for TrivialConstructorShim {
    fn trivial_constructor_fields(&self, owner: &TypeKey, arity: i32) -> Option<Arc<[FieldKey]>> {
        self.adapters.trivial_constructor_fields(owner, arity)
    }
}

// SAFETY: 下列薄转接层只持有适配器 `Arc` 并以 `&self` 委托固有面/ trait 面；
// 适配器内部状态全是锁保护的缓存与只读事实（会话本身的 `unsafe impl Send/Sync`
// 同口径，见 `NativeDecompilerSession` 上方注释），转接层不引入新共享可变状态。
unsafe impl Send for TrivialConstructorShim {}
unsafe impl Sync for TrivialConstructorShim {}

/// float 位型/向量声明视图（C# 单一 `IMethodDeclarationLookup` 面在 Rust 侧三分）：
/// 三层同形同体，都委托适配器固有 `declares_method`。
struct FloatMethodDeclarationsShim {
    adapters: Arc<FactDbSemanticAdapters>,
}

impl FloatMethodDeclarationLookup for FloatMethodDeclarationsShim {
    fn declares_method(
        &self,
        owner: &TypeKey,
        name: &str,
        is_static: bool,
        parameters: &[Option<TypeConstraint>],
    ) -> bool {
        self.adapters
            .declares_method(owner, name, is_static, parameters)
    }
}

unsafe impl Send for FloatMethodDeclarationsShim {}
unsafe impl Sync for FloatMethodDeclarationsShim {}

struct MagnitudeMethodDeclarationsShim {
    adapters: Arc<FactDbSemanticAdapters>,
}

impl MagnitudeMethodDeclarationLookup for MagnitudeMethodDeclarationsShim {
    fn declares_method(
        &self,
        owner: &TypeKey,
        name: &str,
        is_static: bool,
        parameters: &[Option<TypeConstraint>],
    ) -> bool {
        self.adapters
            .declares_method(owner, name, is_static, parameters)
    }
}

unsafe impl Send for MagnitudeMethodDeclarationsShim {}
unsafe impl Sync for MagnitudeMethodDeclarationsShim {}

struct OperatorMethodDeclarationsShim {
    adapters: Arc<FactDbSemanticAdapters>,
}

impl OperatorMethodDeclarationLookup for OperatorMethodDeclarationsShim {
    fn declares_method(
        &self,
        owner: &TypeKey,
        name: &str,
        is_static: bool,
        parameters: &[Option<TypeConstraint>],
    ) -> bool {
        self.adapters
            .declares_method(owner, name, is_static, parameters)
    }
}

unsafe impl Send for OperatorMethodDeclarationsShim {}
unsafe impl Sync for OperatorMethodDeclarationsShim {}

/// `IOperatorDeclarationLookup` 面（C# `context.FieldLookup as IOperatorDeclarationLookup`）。
struct OperatorDeclarationsShim {
    adapters: Arc<FactDbSemanticAdapters>,
}

impl IOperatorDeclarationLookup for OperatorDeclarationsShim {
    fn declares_operator(
        &self,
        owner: &TypeKey,
        name: &str,
        operands: &[Option<TypeConstraint>],
    ) -> bool {
        self.adapters.declares_operator(owner, name, operands)
    }
}

unsafe impl Send for OperatorDeclarationsShim {}
unsafe impl Sync for OperatorDeclarationsShim {}

/// `IEmptyMethodLookup` 面（适配器固有 `is_empty_instance_method`）。
struct EmptyMethodsShim {
    adapters: Arc<FactDbSemanticAdapters>,
}

impl IEmptyMethodLookup for EmptyMethodsShim {
    fn is_empty_instance_method(&self, owner: &TypeKey, name: &str) -> bool {
        self.adapters.is_empty_instance_method(owner, name)
    }
}

unsafe impl Send for EmptyMethodsShim {}
unsafe impl Sync for EmptyMethodsShim {}

/// 静态字段面（结构化槽位需要 `+ Send + Sync` 的 trait 对象；逐项委托适配器实现）。
struct StaticsShim {
    adapters: Arc<FactDbSemanticAdapters>,
}

impl IStaticFieldLookup for StaticsShim {
    fn static_fields_displacement(&self) -> Option<i64> {
        <FactDbSemanticAdapters as IStaticFieldLookup>::static_fields_displacement(&self.adapters)
    }
    fn class_stack_slot_size_displacement(&self) -> Option<i64> {
        <FactDbSemanticAdapters as IStaticFieldLookup>::class_stack_slot_size_displacement(
            &self.adapters,
        )
    }
    fn class_instance_size_displacement(&self) -> Option<i64> {
        <FactDbSemanticAdapters as IStaticFieldLookup>::class_instance_size_displacement(
            &self.adapters,
        )
    }
    fn class_fields_displacement(&self) -> Option<i64> {
        <FactDbSemanticAdapters as IStaticFieldLookup>::class_fields_displacement(&self.adapters)
    }
    fn class_parent_displacement(&self) -> Option<i64> {
        <FactDbSemanticAdapters as IStaticFieldLookup>::class_parent_displacement(&self.adapters)
    }
    fn class_name_displacement(&self) -> Option<i64> {
        <FactDbSemanticAdapters as IStaticFieldLookup>::class_name_displacement(&self.adapters)
    }
    fn class_namespace_displacement(&self) -> Option<i64> {
        <FactDbSemanticAdapters as IStaticFieldLookup>::class_namespace_displacement(&self.adapters)
    }
    fn class_element_class_displacement(&self) -> Option<i64> {
        <FactDbSemanticAdapters as IStaticFieldLookup>::class_element_class_displacement(
            &self.adapters,
        )
    }
    fn class_element_size_displacement(&self) -> Option<i64> {
        <FactDbSemanticAdapters as IStaticFieldLookup>::class_element_size_displacement(
            &self.adapters,
        )
    }
    fn type_hierarchy_displacement(&self) -> Option<i64> {
        <FactDbSemanticAdapters as IStaticFieldLookup>::type_hierarchy_displacement(&self.adapters)
    }
    fn type_hierarchy_depth_displacement(&self) -> Option<i64> {
        <FactDbSemanticAdapters as IStaticFieldLookup>::type_hierarchy_depth_displacement(
            &self.adapters,
        )
    }
    fn object_header_size(&self) -> Option<i64> {
        <FactDbSemanticAdapters as IStaticFieldLookup>::object_header_size(&self.adapters)
    }
    fn find_static_field(&self, owner: &TypeKey, offset: i64) -> Option<InstanceFieldBinding> {
        <FactDbSemanticAdapters as IStaticFieldLookup>::find_static_field(
            &self.adapters,
            owner,
            offset,
        )
    }
    fn find_static_field_ctx(
        &self,
        owner: &TypeKey,
        offset: i64,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<InstanceFieldBinding> {
        <FactDbSemanticAdapters as IStaticFieldLookup>::find_static_field_ctx(
            &self.adapters,
            owner,
            offset,
            context_declaring_type,
        )
    }
}

unsafe impl Send for StaticsShim {}
unsafe impl Sync for StaticsShim {}

/// 方法返回类型面（结构化槽位的 `+ Send + Sync` 转接；其余方法取 trait 默认，
/// 与适配器只实现 `method_return_type` 的口径一致）。
struct ReturnTypesShim {
    adapters: Arc<FactDbSemanticAdapters>,
}

impl IMethodReturnTypeLookup for ReturnTypesShim {
    fn method_return_type(&self, method: &MethodKey) -> Option<TypeConstraint> {
        <FactDbSemanticAdapters as IMethodReturnTypeLookup>::method_return_type(
            &self.adapters,
            method,
        )
    }
}

unsafe impl Send for ReturnTypesShim {}
unsafe impl Sync for ReturnTypesShim {}

/// 声明字段可达性面（结构化槽位转接）。
struct DeclaredAccessShim {
    adapters: Arc<FactDbSemanticAdapters>,
}

impl IDeclaredFieldAccessibility for DeclaredAccessShim {
    fn field_access_mask(&self, owner: &TypeKey, field_name: &str) -> Option<i32> {
        <FactDbSemanticAdapters as IDeclaredFieldAccessibility>::field_access_mask(
            &self.adapters,
            owner,
            field_name,
        )
    }
}

unsafe impl Send for DeclaredAccessShim {}
unsafe impl Sync for DeclaredAccessShim {}

/// usage 地址面（结构化槽位转接）。
struct UsagesShim {
    adapters: Arc<FactDbSemanticAdapters>,
}

impl IUsageAddressLookup for UsagesShim {
    fn find_usage_at(&self, address: u64) -> Option<MetadataUsageBinding> {
        <FactDbSemanticAdapters as IUsageAddressLookup>::find_usage_at(&self.adapters, address)
    }
}

unsafe impl Send for UsagesShim {}
unsafe impl Sync for UsagesShim {}

/// 内联访问器策略面（结构化槽位转接；包装器只重写八个方法，其余取 trait 默认）。
static ACCESSOR_POLICIES: std::sync::OnceLock<
    Mutex<Vec<Arc<FactDbSemanticAdaptersInlinedAccessors>>>,
> = std::sync::OnceLock::new();

fn accessor_cache_sizes() -> String {
    let mut out = String::new();
    if let Some(policies) = ACCESSOR_POLICIES.get() {
        let guard = policies.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        for (index, policy) in guard.iter().enumerate() {
            out.push_str(&format!("[{}] {}", index, policy.cache_sizes()));
        }
    }
    out
}

struct AccessorPolicyShim {
    inner: Arc<FactDbSemanticAdaptersInlinedAccessors>,
}

impl IInlinedAccessorPolicy for AccessorPolicyShim {
    fn can_access_field_directly(
        &self,
        field: &FieldKey,
        context: &TypeKey,
        receiver_type: Option<&TypeConstraint>,
    ) -> bool {
        <FactDbSemanticAdaptersInlinedAccessors as IInlinedAccessorPolicy>::can_access_field_directly(
            &self.inner,
            field,
            context,
            receiver_type,
        )
    }

    fn is_trivial_accessor(&self, accessor: &MethodKey, field: &FieldKey, setter: bool) -> bool {
        <FactDbSemanticAdaptersInlinedAccessors as IInlinedAccessorPolicy>::is_trivial_accessor(
            &self.inner,
            accessor,
            field,
            setter,
        )
    }

    fn find_trivial_accessor(
        &self,
        field: &FieldKey,
        is_static: bool,
        setter: bool,
    ) -> Option<MethodKey> {
        <FactDbSemanticAdaptersInlinedAccessors as IInlinedAccessorPolicy>::find_trivial_accessor(
            &self.inner,
            field,
            is_static,
            setter,
        )
    }

    fn find_parameter_getter(&self, field: &FieldKey) -> Option<MethodKey> {
        <FactDbSemanticAdaptersInlinedAccessors as IInlinedAccessorPolicy>::find_parameter_getter(
            &self.inner,
            field,
        )
    }

    fn find_wrapping_factory(&self, field: &FieldKey) -> Option<MethodKey> {
        <FactDbSemanticAdaptersInlinedAccessors as IInlinedAccessorPolicy>::find_wrapping_factory(
            &self.inner,
            field,
        )
    }

    fn can_call_directly(
        &self,
        callee: &MethodKey,
        context: &TypeKey,
        receiver_type: Option<&TypeConstraint>,
    ) -> bool {
        <FactDbSemanticAdaptersInlinedAccessors as IInlinedAccessorPolicy>::can_call_directly(
            &self.inner,
            callee,
            context,
            receiver_type,
        )
    }

    fn find_forwarder(
        &self,
        callee: &MethodKey,
        callee_is_static: bool,
        arguments: i32,
        return_type: &TypeConstraint,
        dispatch: CallDispatch,
        context: &TypeKey,
    ) -> Option<InlinedForwarder> {
        <FactDbSemanticAdaptersInlinedAccessors as IInlinedAccessorPolicy>::find_forwarder(
            &self.inner,
            callee,
            callee_is_static,
            arguments,
            return_type,
            dispatch,
            context,
        )
    }

    fn find_transforming_setters(
        &self,
        field: &FieldKey,
        is_static: bool,
        context: &TypeKey,
    ) -> Vec<InlinedTransformingSetter> {
        <FactDbSemanticAdaptersInlinedAccessors as IInlinedAccessorPolicy>::find_transforming_setters(
            &self.inner, field, is_static, context,
        )
    }
}

unsafe impl Send for AccessorPolicyShim {}
unsafe impl Sync for AccessorPolicyShim {}

fn convert_dispatch_info(info: FrontendDispatchMethodInfo) -> PassesDispatchMethodInfo {
    PassesDispatchMethodInfo {
        method: info.method,
        name: info.name,
        parameter_count: info.parameter_count,
        returns_void: info.returns_void,
        parameter_types: info.parameter_types,
        is_static: info.is_static,
        return_type: info.return_type,
    }
}

/// 前端派发解析器（固有面）到 passes trait 的平移适配（见文件头 NOTE）。
struct DispatchResolverAdapter {
    inner: Arc<FactDbVirtualDispatchResolver>,
    adapters: Arc<FactDbSemanticAdapters>,
}

impl DispatchResolverAdapter {
    fn convert_dispatch_layout(
        layout: FrontendInterfaceDispatchFacts,
    ) -> PassesInterfaceDispatchFacts {
        PassesInterfaceDispatchFacts {
            interface_offsets_count: layout.interface_offsets_count,
            interface_offsets: layout.interface_offsets,
            vtable: layout.vtable,
            interface_offset_pair_size: layout.interface_offset_pair_size,
        }
    }

    fn convert_delegate_layout(layout: FrontendDelegateInvokeFacts) -> PassesDelegateInvokeFacts {
        PassesDelegateInvokeFacts {
            invoke_impl: layout.invoke_impl,
            method: layout.method,
            invoke_impl_this: layout.invoke_impl_this,
            method_ptr: layout.method_ptr,
            target: layout.target,
        }
    }
}

impl IVirtualDispatchResolver for DispatchResolverAdapter {
    fn resolve_interface_method(
        &self,
        interface_full_name: &str,
        slot: i32,
    ) -> Option<PassesDispatchMethodInfo> {
        self.inner
            .resolve_interface_method(interface_full_name, slot)
            .map(convert_dispatch_info)
    }

    fn resolve_interface_method_typed(
        &self,
        interface_type: &TypeKey,
        slot: i32,
    ) -> Option<PassesDispatchMethodInfo> {
        self.inner
            .resolve_interface_method_typed(interface_type, slot)
            .map(convert_dispatch_info)
    }

    fn resolve_interface_method_ctx(
        &self,
        interface_full_name: &str,
        slot: i32,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<PassesDispatchMethodInfo> {
        self.inner
            .resolve_interface_method_ctx(interface_full_name, slot, context_declaring_type)
            .map(convert_dispatch_info)
    }

    fn resolve_interface_method_assembly(
        &self,
        interface_full_name: &str,
        slot: i32,
        context_declaring_type: Option<&TypeKey>,
        assembly: Option<&str>,
    ) -> Option<PassesDispatchMethodInfo> {
        self.inner
            .resolve_interface_method_assembly(
                interface_full_name,
                slot,
                context_declaring_type,
                assembly,
            )
            .map(convert_dispatch_info)
    }

    fn dispatch_layout(&self) -> Option<PassesInterfaceDispatchFacts> {
        self.inner
            .dispatch_layout()
            .map(Self::convert_dispatch_layout)
    }

    fn delegate_layout(&self) -> Option<PassesDelegateInvokeFacts> {
        self.inner
            .delegate_layout()
            .map(Self::convert_delegate_layout)
    }

    fn instance_fields(&self) -> Option<Arc<dyn IInstanceFieldLookup>> {
        Some(self.adapters.clone())
    }

    fn static_fields(&self) -> Option<&dyn IStaticFieldLookup> {
        Some(self.adapters.as_ref() as &dyn IStaticFieldLookup)
    }

    fn named_resolver(&self) -> Option<&dyn INamedMethodResolver> {
        Some(self)
    }

    fn resolve_virtual_method(
        &self,
        receiver_type: &TypeKey,
        vtable_slot: i32,
    ) -> Option<PassesDispatchMethodInfo> {
        self.inner
            .resolve_virtual_method(receiver_type, vtable_slot)
            .map(convert_dispatch_info)
    }

    fn resolve_virtual_method_along_chain(
        &self,
        receiver_type: &TypeKey,
        vtable_slot: i32,
    ) -> Option<PassesDispatchMethodInfo> {
        self.inner
            .resolve_virtual_method_along_chain(receiver_type, vtable_slot)
            .map(convert_dispatch_info)
    }

    fn resolve_virtual_method_on_own_chain(
        &self,
        receiver_type: &TypeKey,
        vtable_slot: i32,
    ) -> Option<PassesDispatchMethodInfo> {
        self.inner
            .resolve_virtual_method_on_own_chain(receiver_type, vtable_slot)
            .map(convert_dispatch_info)
    }
}

impl INamedMethodResolver for DispatchResolverAdapter {
    fn resolve_named_methods(&self, metadata_method_name: &str) -> Vec<PassesDispatchMethodInfo> {
        self.inner
            .resolve_named_methods(metadata_method_name)
            .into_iter()
            .map(convert_dispatch_info)
            .collect()
    }

    fn resolve_simple(&self, type_name: &str, method_name: &str) -> Vec<PassesDispatchMethodInfo> {
        self.inner
            .resolve_simple(type_name, method_name)
            .into_iter()
            .map(convert_dispatch_info)
            .collect()
    }

    fn method_at(&self, native_address: u64) -> Option<PassesDispatchMethodInfo> {
        self.inner
            .method_at(native_address)
            .map(convert_dispatch_info)
    }

    fn virtual_dispatch_resolver(&self) -> Option<Arc<dyn IVirtualDispatchResolver>> {
        Some(Arc::new(DispatchResolverAdapter {
            inner: self.inner.clone(),
            adapters: self.adapters.clone(),
        }))
    }
}

/// `TryCreateMetadataTables` 的五元组（C# 匿名元组：Enums/Defaults/Usings/Members/Attributes）。
struct MetadataTables {
    enums: Option<Arc<dyn IEnumMemberNamer>>,
    defaults: Option<Arc<dyn IParameterDefaultLookup>>,
    usings: Option<Arc<CSharpShellUsings>>,
    members: Option<Arc<MetadataMemberModel>>,
    attributes: Option<Arc<CustomAttributeCatalog<'static>>>,
}

impl MetadataTables {
    fn empty() -> Self {
        Self {
            enums: None,
            defaults: None,
            usings: None,
            members: None,
            attributes: None,
        }
    }
}

/// C# `SharedExportBundle` 记录：跨并行工作会话共享的不可变面 + 线程安全缓存。
struct SharedExportBundle {
    runtime_layout: Option<Il2CppRuntimeLayout>,
    helper_bindings: Arc<HelperAddressBindingTable>,
    script_methods: Vec<ScriptMethodRecord>,
    instance_arguments: HashMap<u64, (Arc<[i32]>, Arc<[i32]>)>,
    dispatch_layout: Option<PassesInterfaceDispatchFacts>,
    delegate_layout: Option<PassesDelegateInvokeFacts>,
    plt_symbols: BTreeMap<u64, String>,
    branch_thunks: HashMap<u64, ScriptMethodRecord>,
    // NOTE(port): carried into SharedExportBundle for C# parity; current
    // analysis paths consume these through locals (see bundle fields NOTE).
    #[allow(dead_code)]
    exception_regions: Arc<dyn IExceptionRegionProvider>,
    #[allow(dead_code)]
    no_return: NoReturnAnalysisResult,
    field_rva: Option<Arc<FieldRvaTable>>,
    defaults_address: Option<u64>,
    metadata_tables: MetadataTables,
    instantiation_addresses: Arc<IndexMap<(String, u32), Arc<[u64]>>>,
    native_functions: Arc<Mutex<HashMap<u64, u64>>>,
    method_clones: Arc<ScriptMethodClones>,
    // 并行 worker 共享的只读派生结果：这些在父会话里只算一次，worker 不再重跑
    // EhFrameReader::parse / ElfPointerExtent::for_image / 属性表扫描，
    // 也不各自持有一份 value-function 模板缓存。
    first_arg_fdes: Arc<Vec<khymics_frontend::binary::eh_frame_models::EhFrameFde>>,
    pointer_extent: Arc<ElfPointerExtent>,
    value_function_templates: SharedValueFunctionTemplates,
    internals_visible_to: Option<HashMap<i32, Vec<String>>>,
    // 被调方体缓存跨 worker 共享（C# 的 sharedBodies / sharedStructuredBodies）：
    // 锁只在查 / 插时持有，不在持锁时计算；共享后同一被调方只提升一次，
    // 内存也只有一份（按块数封顶）。
    callee_bodies: CalleeBodyCache,
    callee_structured_bodies: CalleeStructuredBodyCache,
    callee_jump_tables: CalleeJumpTableCache,
    specialization_withdrawals: SpecializationWithdrawalQueue,
}

/// `LoadHelperBindings` 的三出参（`runtimeLayout` / `activeProfile` / `activeProfilePath`）。
struct LoadHelperBindingsResult {
    bindings: HelperAddressBindingTable,
    runtime_layout: Option<Il2CppRuntimeLayout>,
    active_profile: Option<SourceProfileBundle>,
    active_profile_path: Option<String>,
}

/// `LoadRuntimeHelperBindings` 缝的会话侧形状（见文件头 NOTE）。
pub type RuntimeHelperBindingsLoader = Arc<
    dyn Fn(
            &BenchmarkGameConfiguration,
            &SourceProfileBundle,
            &ElfImage,
        ) -> Result<HelperAddressBindingTable, String>
        + Send
        + Sync,
>;

/// 会话构造参数（C# 主构造的逐参对应面；`new` 用默认值全形见
/// [`NativeDecompilerSession::new`] 与 [`NativeDecompilerSessionOptions::default`]）。
pub struct NativeDecompilerSessionOptions {
    pub elf_path: String,
    pub metadata_path: String,
    pub script_json_path: Option<String>,
    pub image_name: String,
    pub maximum_method_bytes: i32,
    pub source_profile_path: Option<String>,
    pub code_registration_address: Option<u64>,
    pub metadata_registration_address: Option<u64>,
    pub runtime_fact_evidence_path: Option<String>,
    pub allow_empty_image: bool,
    pub runtime_helper_loader: Option<RuntimeHelperBindingsLoader>,
}

impl NativeDecompilerSessionOptions {
    pub fn new(elf_path: impl Into<String>, metadata_path: impl Into<String>) -> Self {
        Self {
            elf_path: elf_path.into(),
            metadata_path: metadata_path.into(),
            script_json_path: None,
            image_name: "Assembly-CSharp.dll".to_string(),
            maximum_method_bytes: DEFAULT_MAXIMUM_METHOD_BYTES,
            source_profile_path: None,
            code_registration_address: None,
            metadata_registration_address: None,
            runtime_fact_evidence_path: None,
            allow_empty_image: false,
            runtime_helper_loader: None,
        }
    }

    pub fn with_script_json_path(mut self, path: impl Into<String>) -> Self {
        self.script_json_path = Some(path.into());
        self
    }

    pub fn with_image_name(mut self, image_name: impl Into<String>) -> Self {
        self.image_name = image_name.into();
        self
    }

    pub fn with_maximum_method_bytes(mut self, maximum_method_bytes: i32) -> Self {
        self.maximum_method_bytes = maximum_method_bytes;
        self
    }

    pub fn with_source_profile_path(mut self, path: impl Into<String>) -> Self {
        self.source_profile_path = Some(path.into());
        self
    }

    pub fn with_code_registration_address(mut self, address: u64) -> Self {
        self.code_registration_address = Some(address);
        self
    }

    pub fn with_metadata_registration_address(mut self, address: u64) -> Self {
        self.metadata_registration_address = Some(address);
        self
    }

    pub fn with_runtime_fact_evidence_path(mut self, path: impl Into<String>) -> Self {
        self.runtime_fact_evidence_path = Some(path.into());
        self
    }

    pub fn with_allow_empty_image(mut self, allow_empty_image: bool) -> Self {
        self.allow_empty_image = allow_empty_image;
        self
    }

    pub fn with_runtime_helper_loader(mut self, loader: RuntimeHelperBindingsLoader) -> Self {
        self.runtime_helper_loader = Some(loader);
        self
    }
}

impl Default for NativeDecompilerSessionOptions {
    fn default() -> Self {
        Self::new("", "")
    }
}

/// C# `NativeDecompilerSession`（`IDisposable`）：单个 IL2CPP 镜像的分析会话。
/// 构造走 [`NativeDecompilerSession::new`]（全参形，与 C# 主构造逐参对应）或
/// [`NativeDecompilerSession::from_options`]；
/// 并行工作会话走 [`NativeDecompilerSession::create_parallel_worker`]。
pub struct NativeDecompilerSession {
    image: Arc<ElfImage>,
    metadata: Arc<GlobalMetadata>,
    facts: Arc<FactDb>,
    boundaries: Arc<MethodBoundaryMap>,
    // 这些只读索引以 Arc 跨并行 worker 共享：此前每个 worker 都整表 clone
    // 一份（大镜像上每份都是数十 MB，8 worker 就是数百 MB）。
    all_methods: Arc<Vec<ScriptMethodRecord>>,
    synthesized_records: Arc<Vec<ScriptMethodRecord>>,
    valid_starts: Arc<HashSet<u64>>,
    methods_by_address: Arc<Mutex<HashMap<u64, ScriptMethodRecord>>>,
    /// Shared snapshot of `methods_by_address` for the closure resolver (rebuilt after `select_image`).
    methods_snapshot: Arc<Mutex<Option<Arc<[ScriptMethodRecord]>>>>,
    methods_by_token: Arc<Mutex<HashMap<u32, ScriptMethodRecord>>>,
    script_targets: Arc<HashMap<u64, Arc<[(Arc<str>, u32)]>>>,
    methods_by_image_token: Arc<HashMap<(String, u32), MethodDefinition>>,
    empty_ret_kinds: Arc<Mutex<HashMap<u64, EmptyRetCallKind>>>,
    decoder: Arc<dyn IInstructionDecoder + Send + Sync>,
    pipeline: DecompilerPipeline,
    graph_options: Arc<ControlFlowGraphOptions>,
    enum_members_slot: Arc<Mutex<Option<Arc<dyn IEnumMemberNamer>>>>,
    metadata_members_slot: Arc<Mutex<Option<Arc<MetadataMemberModel>>>>,
    friend_assemblies_slot: Arc<Mutex<Option<Arc<IndexMap<i32, IndexSet<String>>>>>>,
    metadata_method_by_token: Arc<HashMap<(String, u32), i32>>,
    parameter_defaults: Option<Arc<dyn IParameterDefaultLookup>>,
    closures: Arc<ClosureMethodResolver>,
    callees: Arc<CalleeTemplateResolver>,
    jump_tables: JumpTableRegistry,
    adapters: Arc<FactDbSemanticAdapters>,
    shared: Arc<SharedExportBundle>,
    disposed: Arc<AtomicBool>,
    live: Arc<CoercionLive>,
    self_weak: Arc<Mutex<Option<Weak<NativeDecompilerSession>>>>,
    coercion_hooks: Mutex<Option<Arc<CSharpCoercionHooks>>>,
    accessor_records: Arc<HashMap<(String, u32), ScriptMethodRecord>>,
}

// SAFETY: 会话以 `Arc<Self>` 跨并行 worker 共享（`create_parallel_worker` 与
// 两个 seam 的 `Arc<dyn …>` 注入），故须 `Send + Sync`，而自动推导被字段链
// `pipeline.emitter.field_access: Option<Arc<dyn IDeclaredFieldAccessibility>>`
// （khymics-emit）挡住：该 trait 及 emitter 的字段型都不在本文件、无法在此把
// 类型加宽为 `+ Send + Sync`，且擦成无界 dyn 对象后即便实参具体类型是
// `Send + Sync` 也整体不满足边界。唯一构造点 `assemble_pipeline` 存入的实参
// 恒为 `Arc<FactDbSemanticAdapters>`，其字段全是填充后只读的 `Arc<FactDb>`、
// `Arc<dyn Fn… + Send + Sync>` 与本身带界的 trait 对象、`Mutex`/`Arc<Mutex>`
// 缓存槽及平凡数据，passes 侧同名的 `thread_local!` 只是静态、不入字段，故该
// 具体类型自动 `Send + Sync`，其 `&self` 面只锁 Mutex 读事实。其余字段或为
// `Arc`/`Arc<Mutex>`/`Mutex`/`AtomicBool`，或为构造期填好后仅经 `&self` 读的
// 平凡 `Vec`/`HashSet`/`HashMap`（本文件无 `&mut self` 方法、亦无对这些字段的
// 写入点；`Weak<Self>` 槽与 `CoercionLive` 由本 impl 闭环）。并发经 `&self`
// 访问因此无数据竞争。
unsafe impl Send for NativeDecompilerSession {}
unsafe impl Sync for NativeDecompilerSession {}

impl NativeDecompilerSession {
    /// C# 主构造 `(elfPath, metadataPath, scriptJsonPath, imageName = …, …)` 的全参形。
    /// `script_json_path` 为 `None` 或 `"none"`（忽略大小写）即无转储模式。
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        elf_path: &str,
        metadata_path: &str,
        script_json_path: Option<&str>,
        image_name: &str,
        maximum_method_bytes: i32,
        source_profile_path: Option<&str>,
        code_registration_address: Option<u64>,
        metadata_registration_address: Option<u64>,
        runtime_fact_evidence_path: Option<&str>,
        allow_empty_image: bool,
    ) -> PipelineResult<Arc<Self>> {
        Self::construct(NativeDecompilerSessionOptions {
            elf_path: elf_path.to_string(),
            metadata_path: metadata_path.to_string(),
            script_json_path: script_json_path.map(str::to_string),
            image_name: image_name.to_string(),
            maximum_method_bytes,
            source_profile_path: source_profile_path.map(str::to_string),
            code_registration_address,
            metadata_registration_address,
            runtime_fact_evidence_path: runtime_fact_evidence_path.map(str::to_string),
            allow_empty_image,
            runtime_helper_loader: None,
        })
    }

    /// 选项面构造（带 `LoadRuntimeHelperBindings` 缝，见文件头 NOTE）。
    pub fn from_options(options: NativeDecompilerSessionOptions) -> PipelineResult<Arc<Self>> {
        Self::construct(options)
    }

    /// 便捷全参形：只给三个路径，其余取 C# 默认（`Assembly-CSharp.dll` / 64K）。
    pub fn new_with_paths(
        elf_path: &str,
        metadata_path: &str,
        script_json_path: Option<&str>,
    ) -> PipelineResult<Arc<Self>> {
        Self::new(
            elf_path,
            metadata_path,
            script_json_path,
            "Assembly-CSharp.dll",
            DEFAULT_MAXIMUM_METHOD_BYTES,
            None,
            None,
            None,
            None,
            false,
        )
    }

    fn construct(options: NativeDecompilerSessionOptions) -> PipelineResult<Arc<Self>> {
        let mut timer = PhaseTimer::new();
        throw_if_blank(Some(&options.elf_path), "elfPath")?;
        throw_if_blank(Some(&options.metadata_path), "metadataPath")?;
        throw_if_blank(Some(&options.image_name), "imageName")?;
        let elf_path = options.elf_path.as_str();
        let metadata_path = options.metadata_path.as_str();
        let image_name = options.image_name.as_str();
        let has_script_json = options
            .script_json_path
            .as_deref()
            .is_some_and(|path| !path.trim().is_empty() && !path.eq_ignore_ascii_case("none"));
        let script_json_path = if has_script_json {
            options.script_json_path.as_deref().unwrap_or("")
        } else {
            ""
        };

        let image = Arc::new(ElfImage::load(Path::new(elf_path)).map_err(binary_error)?);
        if !matches!(
            image.machine,
            ElfMachine::AArch64 | ElfMachine::Arm | ElfMachine::X64
        ) {
            return Err(PipelineError::not_supported(
                "原生反编译会话只接受 AArch64 / AArch32(ARM) / x86-64 ELF。",
            ));
        }
        timer.mark("elf load");
        let metadata =
            Arc::new(GlobalMetadata::load(Path::new(metadata_path)).map_err(binary_error)?);
        timer.mark("metadata load");
        let mut facts = FactDb::new();
        let codec =
            khymics_frontend::metadata::metadata_codec::create(&metadata).map_err(binary_error)?;
        codec.populate_fact_db(&mut facts);
        timer.mark("populate_fact_db");

        let mut script_methods: Vec<ScriptMethodRecord> = Vec::new();
        let mut script_strings: Vec<ScriptStringRecord> = Vec::new();
        if has_script_json {
            script_methods =
                ScriptMethodCatalog::read_in_file_order(script_json_path).map_err(invalid_data)?;
            // 只有方法表的转储里嵌套类型的记录名不带外层与命名空间：按 metadata 补成完整转储的写法（ScriptMethodNames）。
            if let Some(script_members) = metadata_member_reader::try_read(&metadata) {
                script_methods = ScriptMethodNames::qualify(&script_methods, &script_members);
            }
            script_strings = ScriptMethodCatalog::read_strings_in_file_order(script_json_path)
                .map_err(invalid_data)?;
            if image.machine == ElfMachine::Arm {
                for record in script_methods.iter_mut() {
                    record.thumb = record.address & 1 != 0;
                    record.address = image.normalize_code_address(record.address);
                }
            }
        }

        let auto_select_profile = options
            .source_profile_path
            .as_deref()
            .is_some_and(|path| path.eq_ignore_ascii_case("auto"))
            || (!has_script_json
                && options
                    .source_profile_path
                    .as_deref()
                    .is_none_or(|path| path.trim().is_empty())
                && options.code_registration_address.is_none()
                && options.metadata_registration_address.is_none());

        let loaded = load_helper_bindings(LoadHelperBindingsArgs {
            elf_path,
            metadata_path,
            script_json_path,
            source_profile_path: if auto_select_profile {
                Some("auto")
            } else {
                options.source_profile_path.as_deref()
            },
            code_registration_address: options.code_registration_address,
            metadata_registration_address: options.metadata_registration_address,
            runtime_fact_evidence_path: options.runtime_fact_evidence_path.as_deref(),
            image_name,
            image: &image,
            metadata: &metadata,
            facts: &mut facts,
            script_methods: &script_methods,
            script_strings: &script_strings,
            codec: codec.as_ref(),
            runtime_helper_loader: options.runtime_helper_loader.as_ref(),
        })?;
        timer.mark("load_helper_bindings");
        let mut helper_bindings = loaded.bindings;
        let mut runtime_layout = loaded.runtime_layout;
        let active_profile = loaded.active_profile;
        let mut active_profile_path = loaded.active_profile_path;

        // 无 script.json 时，直接由 ELF + global-metadata.dat + CodeRegistration.codeGenModules 独立发现全部托管方法与 adjustor thunk。
        let mut adjustor_thunks: HashMap<u64, ScriptMethodRecord>;
        if !has_script_json {
            let discovered = NativeMethodCatalog::synthesize(&image, &metadata, &facts);
            script_methods = discovered.methods;
            adjustor_thunks = discovered.adjustor_thunks;
        } else {
            adjustor_thunks =
                NativeMethodCatalog::read_adjustor_thunks(&image, &facts, &script_methods);
        }

        timer.mark("native method catalog");
        // 完整 4 维指纹核对（cctor / interface_offsets_count / typeHierarchyDepth / RGCTX 指针形态）：
        // 区分同 metadata 版本的相邻 Unity 版本（2020.3 vs 2021.1 同为 v27、2021.3 vs 2022.3 同为 v29、2022.3 vs 6000.0 同为 v31）。
        // 一旦改选画像，同步重建 FactDb 并重新绑定 registration / RGCTX / CodeGenModules，避免滞留旧版本的错位表项。
        if active_profile.is_some()
            && active_profile_path
                .as_deref()
                .is_some_and(|path| !path.is_empty())
            && !script_methods.is_empty()
            && !env_is("IL2CPP_KEEP_PROFILE", "1")
        {
            let mut method_addresses: Vec<u64> = script_methods
                .iter()
                .map(|record| record.address)
                .filter(|address| *address != 0)
                .collect();
            method_addresses.sort_unstable();
            method_addresses.dedup();
            let observed_cctor =
                ProfileFingerprint::observed_class_init_offset(&image, &method_addresses);
            let observed_iface_count =
                ProfileFingerprint::observed_interface_offsets_count(&image, &method_addresses);
            let observed_depth =
                ProfileFingerprint::observed_type_hierarchy_depth(&image, &method_addresses);
            let mut observed_rgctx_ptr: Option<bool> = None;
            if let Some(modules) = facts
                .code_registration()
                .and_then(|fact| fact.value.code_gen_modules)
                .filter(|table| table.count > 0)
            {
                let current = active_profile.as_ref().expect("checked above");
                let attached_for_probe = PortableRegistrationLayout::attach_with_pointer_size(
                    current,
                    image.pointer_size() as u64,
                );
                let probe_reader = RegistrationReader::new(
                    &image,
                    &attached_for_probe,
                    EvidenceConfidence::Candidate,
                );
                observed_rgctx_ptr = ProfileFingerprint::observed_rgctx_uses_data_pointer(
                    &image,
                    &probe_reader,
                    &modules,
                );
            }

            let current = active_profile.as_ref().expect("checked above").clone();
            let current_path = active_profile_path.as_deref().expect("checked above");
            let (reconciled_profile, reconciled_path, reconciled_note) =
                ProfileFingerprint::reconcile(
                    &current,
                    Path::new(current_path),
                    observed_cctor,
                    Some(metadata.version()),
                    observed_iface_count,
                    observed_depth,
                    observed_rgctx_ptr,
                    image.pointer_size() as u64,
                );
            if reconciled_profile != current {
                let attached = PortableRegistrationLayout::attach_with_pointer_size(
                    &reconciled_profile,
                    image.pointer_size() as u64,
                );
                active_profile_path = Some(reconciled_path.to_string_lossy().into_owned());
                if let Some(updated_layout) = Il2CppRuntimeLayout::from_profile(Some(&attached)) {
                    let mut updated = updated_layout;
                    updated.pointer_size = image.pointer_size() as i64;
                    runtime_layout = Some(updated);
                }

                // 使用新画像重建干净的 FactDb 并重新绑定 registration 与 RGCTX（不能在旧 FactDb 上覆盖以免留存错位冲突）。
                facts = FactDb::new();
                codec.populate_fact_db(&mut facts);
                if let Some(note) = &reconciled_note {
                    facts
                        .diagnostics()
                        .warn("PROFILE_FINGERPRINT", note.as_str(), None);
                    eprintln!("[profile] {note}");
                }

                match bind_registration_and_helpers(BindRegistrationArgs {
                    elf_path,
                    metadata_path,
                    script_json_path,
                    source_profile_path: active_profile_path.as_deref(),
                    code_registration_address: options.code_registration_address,
                    metadata_registration_address: options.metadata_registration_address,
                    runtime_fact_evidence_path: options.runtime_fact_evidence_path.as_deref(),
                    image_name,
                    image: &image,
                    metadata: &metadata,
                    facts: &mut facts,
                    script_methods: if has_script_json {
                        &script_methods
                    } else {
                        &[]
                    },
                    script_strings: &script_strings,
                    codec: codec.as_ref(),
                    profile: &attached,
                    exact_source: attached.metadata_version == metadata.version(),
                    runtime_helper_loader: options.runtime_helper_loader.as_ref(),
                }) {
                    Ok(bindings) => helper_bindings = bindings,
                    Err(error) => {
                        facts
                            .diagnostics()
                            .warn("REGISTRATION_BIND", error.to_string(), None);
                        helper_bindings = HelperSymbolBinder::bind(&image, &attached);
                    }
                }

                if !has_script_json {
                    let rediscovered = NativeMethodCatalog::synthesize(&image, &metadata, &facts);
                    script_methods = rediscovered.methods;
                    adjustor_thunks = rediscovered.adjustor_thunks;
                } else {
                    adjustor_thunks =
                        NativeMethodCatalog::read_adjustor_thunks(&image, &facts, &script_methods);
                }
            }
        }

        timer.mark("profile fingerprint");
        let mut all_methods: Vec<ScriptMethodRecord> = script_methods
            .iter()
            .filter(|record| record.address != 0)
            .cloned()
            .collect();
        all_methods.sort_by(|a, b| {
            a.address
                .cmp(&b.address)
                .then_with(|| a.image_name.cmp(&b.image_name))
                .then_with(|| a.name.cmp(&b.name))
                .then_with(|| a.token.cmp(&b.token))
        });
        let mut methods: Vec<ScriptMethodRecord> = all_methods
            .iter()
            .filter(|record| record.image_name == image_name)
            .cloned()
            .collect();
        methods.sort_by(|a, b| a.address.cmp(&b.address).then_with(|| a.name.cmp(&b.name)));
        if methods.is_empty() && has_script_json && !options.allow_empty_image {
            return Err(invalid_data(format!(
                "script.json 中没有 {image_name} 的非零方法地址。"
            )));
        }

        // 转储里已有的泛型实例只有名字：按 registration 的 genericMethodTable 补上它是哪个 MethodSpec（类 / 方法实参），
        // 形参里的 T 才代换得了（GenericMethodPointerCatalog.Annotate）。合成的实例本来就带着，完整转储不该反而少这份事实。
        // 同一份合成的实例表既供注解、又供下面补入口，只算一次。
        let mut synthesized_records: Vec<ScriptMethodRecord> = Vec::new();
        if !env_is("IL2CPP_DISABLE_GENERIC_POINTERS", "1")
            && let Some((annotated, synthesized_all)) =
                annotate_and_synthesize_generic_instances(&metadata, &facts, &image, &script_methods)
        {
            let mut by_site: HashMap<(u64, String, String), ScriptMethodRecord> = HashMap::new();
            for record in annotated
                .iter()
                .filter(|record| record.method_definition_index.is_some())
            {
                by_site
                    .entry((
                        record.address,
                        record.name.clone(),
                        record.image_name.clone(),
                    ))
                    .or_insert_with(|| record.clone());
            }
            let apply_annotated = |record: &ScriptMethodRecord| -> ScriptMethodRecord {
                if record.method_definition_index.is_none()
                    && let Some(known) = by_site.get(&(
                        record.address,
                        record.name.clone(),
                        record.image_name.clone(),
                    ))
                {
                    return known.clone();
                }
                record.clone()
            };
            script_methods = annotated;
            all_methods = all_methods.iter().map(apply_annotated).collect();
            methods = methods.iter().map(apply_annotated).collect();

            // 只有方法表的转储（没有 C++ 签名、没有泛型实例）也要能解析调进泛型实例的调用：按 registration 自己的
            // genericMethodTable 补上转储里没有的泛型实例入口（命名同 Il2CppDumper）。
            let synthesized =
                GenericMethodPointerCatalog::without_known_sites(synthesized_all, &all_methods);
            if !synthesized.is_empty() {
                synthesized_records = synthesized.clone();
                script_methods.extend(synthesized.iter().cloned());
                all_methods.extend(synthesized);
                all_methods.sort_by(|a, b| {
                    a.address
                        .cmp(&b.address)
                        .then_with(|| a.image_name.cmp(&b.image_name))
                        .then_with(|| a.name.cmp(&b.name))
                        .then_with(|| a.token.cmp(&b.token))
                });
            }
        }
        drop(methods);

        // 方法边界与按地址 / token 的索引在补上泛型实例之后再建：只有方法表的转储（trench、sanandreas）里泛型类型的方法、
        // 泛型方法只以实例存在，以前它们只进了调用目标表，导出时这些方法一律成了「本二进制里没有机器码」，
        // 切边界时它们的起点也不在，前一个方法的范围一直伸到下一个转储里有的方法。转地址与 token 照旧优先。
        // 先按"下一个方法起点"切、不设上限，再用 .eh_frame 的 FDE 收紧；只有 FDE 缺失的方法才套
        // maximumMethodBytes 的保险。以前上限先套在这里，超过 64 KB 的方法（几百个内联 List.Add 的
        // 初始化方法）后半截不在分析范围里，跳过去的条件分支全成了"缺少目标块"。
        let boundaries_vec = clamp_to_eh_frame(
            ScriptMethodCatalog::build_boundaries(&image, &all_methods, i32::MAX),
            &image,
            options.maximum_method_bytes,
        );
        timer.mark("generic instance annotation");
        let boundaries = Arc::new(MethodBoundaryMap::new(boundaries_vec.clone()));
        let valid_starts: HashSet<u64> = boundaries_vec
            .iter()
            .map(|boundary| boundary.start_address)
            .collect();
        let (methods_by_address_map, methods_by_token_map) = build_image_method_maps(
            &all_methods,
            &synthesized_records,
            &valid_starts,
            image_name,
        );
        if methods_by_address_map.is_empty() && !options.allow_empty_image {
            return Err(invalid_data(if has_script_json {
                format!("script.json 中没有 {image_name} 的有效方法边界。")
            } else {
                format!(
                    "未能在 {image_name} 中独立发现任何有效方法地址（请确认已提供匹配的 source profile 或 registration 地址）。"
                )
            }));
        }

        // 入口地址 → 那份代码是哪个值特化泛型实例：同址只有一种实参说法、无完全共享占位且至少含一个具体值类型实参时才记。
        // 只有 1 个引用类型实例化（如 List<MyClass>.Add）仍是引用共享体，绝不可强行具体化为 MyClass。
        let instance_arguments = build_instance_arguments(&facts, &all_methods);

        // 全镜像脚本地址表（Address ≠ 0）：一个地址可对应多个方法（thunk / 共享泛型）。
        // 与流水线自身的调用解析同源，供语义适配器解析调用目标用。
        let script_targets = build_script_targets(&all_methods);
        let methods_by_image_token = Arc::new(build_methods_by_image_token(&facts));

        let fde_ends = fde_ends_by_start(&image);
        let native_functions = Arc::new(Mutex::new(fde_ends.clone()));
        let field_rva = FieldRvaTable::try_load(&metadata).map(Arc::new);
        let facts = Arc::new(facts);
        let adapters = make_adapters(MakeAdaptersArgs {
            facts: facts.clone(),
            image: image.clone(),
            metadata: metadata.clone(),
            runtime_layout: runtime_layout.clone(),
            field_rva: field_rva.clone(),
            script_targets: script_targets.clone(),
            native_functions: native_functions.clone(),
            instance_arguments: Arc::new(instance_arguments.clone()),
        });
        timer.mark("boundaries + adapters");
        let dispatched = runtime_layout.as_ref();
        let dispatch_layout =
            dispatched
                .and_then(|layout| layout.interface_dispatch)
                .map(|dispatch| PassesInterfaceDispatchFacts {
                    interface_offsets_count: dispatch.interface_offsets_count,
                    interface_offsets: dispatch.interface_offsets,
                    vtable: dispatch.vtable,
                    interface_offset_pair_size: dispatch.interface_offset_pair_size,
                });
        let delegate_layout = dispatched
            .and_then(|layout| layout.delegate_invoke)
            .map(|invoke| PassesDelegateInvokeFacts {
                invoke_impl: invoke.invoke_impl,
                method: invoke.method,
                invoke_impl_this: invoke.invoke_impl_this,
                method_ptr: invoke.method_ptr,
                target: invoke.target,
            });

        let enum_members_slot: Arc<Mutex<Option<Arc<dyn IEnumMemberNamer>>>> =
            Arc::new(Mutex::new(None));
        let metadata_members_slot: Arc<Mutex<Option<Arc<MetadataMemberModel>>>> =
            Arc::new(Mutex::new(None));
        let friend_assemblies_slot: Arc<Mutex<Option<Arc<IndexMap<i32, IndexSet<String>>>>>> =
            Arc::new(Mutex::new(None));
        let disposed = Arc::new(AtomicBool::new(false));
        let live = Arc::new(CoercionLive::new(
            adapters.clone(),
            enum_members_slot.clone(),
            disposed.clone(),
        ));
        install_emit_hooks(&live);

        let type_model = Arc::new(ScriptSignatureTypeModel::new(
            facts.clone(),
            adapters.clone(),
            script_methods.clone(),
        ));
        let plt_symbols_index = ElfPltSymbols::from_image(&image);
        let plt_symbols: BTreeMap<u64, String> = plt_symbols_index
            .iter()
            .map(|(k, v)| (*k, v.clone()))
            .collect();
        // 全程序 helper 识别：导出 C API 的体锚定 VM 实现，托管代码调到的无符号 codegen 包装按体形状继承操作，
        // metadata 懒初始化按"调用点传 usage 槽地址"认。一个地址定一次名，整个镜像生效。
        if !env_is("IL2CPP_DISABLE_HELPER_BINDER", "1") {
            let adapters_for_extend = adapters.clone();
            let adapters_for_describe = adapters.clone();
            let extend_options = HelperWrapperBinderOptions {
                plt_symbols: Some(
                    plt_symbols
                        .iter()
                        .map(|(address, name)| (*address, Arc::from(name.as_str())))
                        .collect(),
                ),
                is_metadata_usage_slot: Some(Arc::new(move |slot| {
                    <FactDbSemanticAdapters as IUsageAddressLookup>::find_usage_at(
                        &adapters_for_extend,
                        slot,
                    )
                    .is_some()
                })),
                profile_hash: None,
                describe_usage_slot: Some(Arc::new(move |slot| {
                    adapters_for_describe.describe_usage_slot(slot)
                })),
            };
            helper_bindings = HelperWrapperBinder::extend(
                &image,
                helper_bindings,
                &boundaries,
                Some(&extend_options),
            );
        }
        timer.mark("helper wrapper binder");
        if env_is("IL2CPP_TRACE_HELPERS", "1") {
            let mut sorted_addresses: Vec<u64> = helper_bindings.addresses().collect();
            sorted_addresses.sort_unstable();
            for address in sorted_addresses {
                if let Some((identity, proof)) = helper_bindings.try_get_fact(address) {
                    let canonical = identity.operation.canonical_name();
                    let display = identity.display_name().to_string();
                    let map_text = identity
                        .argument_map
                        .iter()
                        .map(|value| value.to_string())
                        .collect::<Vec<_>>()
                        .join(",");
                    let managed_text = identity
                        .managed_type
                        .as_ref()
                        .map(|managed| format!(" type={}", managed.full_name()))
                        .unwrap_or_default();
                    let proof_text = proof
                        .items()
                        .iter()
                        .map(|item| item.note.as_ref())
                        .collect::<Vec<_>>()
                        .join(" | ");
                    eprintln!(
                        "[helper] 0x{address:X} {canonical} {display} map=[{map_text}]{managed_text} :: {proof_text}"
                    );
                }
            }
        }

        let mut branch_thunks = ScriptBranchThunks::from_image(&image, &script_methods);
        timer.mark("branch thunks");
        for (thunk_address, target_record) in adjustor_thunks {
            branch_thunks.entry(thunk_address).or_insert(target_record);
        }

        let helper_bindings_for_clones = helper_bindings.clone();
        let facts_for_describe = facts.clone();
        let method_clones = Arc::new(ScriptMethodClones::new(
            image.clone(),
            script_methods.clone(),
            Some(Arc::new(move |address| {
                helper_bindings_for_clones.try_get_fact(address).is_some()
            })),
            Some(Arc::new(move |record: &ScriptMethodRecord| {
                describe_method_signature_for_clone(record, &facts_for_describe).map(
                    |(return_type, param_count, has_pointer, is_static)| MethodShape {
                        return_type: Box::leak(return_type.into_boxed_str()),
                        param_count,
                        has_pointer_param: has_pointer,
                        is_static,
                    },
                )
            })),
            Some(fde_ends.clone()),
        ));

        timer.mark("method clones");
        let decoder_for_locator = if image.machine == ElfMachine::X64 {
            make_decoder_for(&image)
        } else {
            make_decoder()
        };
        // 不返回的 helper 会让 il2cpp 的隐式检查分支在机器 CFG 里留下一条假的 fallthrough
        // 边；假边会制造出第二个函数出口，后支配关系随之失效，整个方法就没法结构化。
        let defaults_address = runtime_layout
            .as_ref()
            .and_then(|layout| layout.defaults_corlib)
            .and_then(|corlib| {
                Il2CppDefaultsLocator::find(&image, decoder_for_locator.as_ref(), corlib)
            });
        // 注：`adapters.DefaultsAddress` 的装配在 `assemble_pipeline` 里、构造
        // `resolvers` 之后（C# 主构造同位）；此处只算出地址并经入参束传入，
        // 不提前写适配器（构造中途无人分析，写早写晚不可见，去重为一处）。
        if env_is("IL2CPP_TRACE_RUNTIME", "1") {
            eprintln!(
                "[runtime] il2cpp_defaults = {}",
                defaults_address
                    .map(|found| format!("0x{found:X}"))
                    .unwrap_or_else(|| "未找到".to_string())
            );
        }

        timer.mark("defaults locator");
        let metadata_tables = try_create_metadata_tables(&metadata, &facts, &image, &mut timer);
        *lock(&enum_members_slot) = metadata_tables.enums.clone();
        let mut metadata_method_by_token: HashMap<(String, u32), i32> = HashMap::new();
        if let Some(members) = &metadata_tables.members {
            *lock(&metadata_members_slot) = Some(members.clone());
            if let Some(attributes) = &metadata_tables.attributes {
                *lock(&friend_assemblies_slot) =
                    Some(Arc::new(attributes.get_internals_visible_to()));
            }
            for image_entry in &members.images {
                let mut type_idx = image_entry.type_start;
                while type_idx < image_entry.type_start + image_entry.type_count {
                    if let Some(type_member) = members.type_at(type_idx) {
                        let method_start = type_member.methods.start.max(0);
                        let method_end = type_member
                            .methods
                            .end()
                            .unwrap_or(type_member.methods.start)
                            .min(members.methods.len() as i32);
                        let mut m = method_start;
                        while m < method_end {
                            let method_member = &members.methods[m as usize];
                            if method_member.token != 0 {
                                metadata_method_by_token
                                    .entry((image_entry.name.clone(), method_member.token))
                                    .or_insert(method_member.index);
                            }
                            m += 1;
                        }
                    }
                    type_idx += 1;
                }
            }
            let members_for_interfaces = members.clone();
            adapters.set_declared_interfaces(Some(Arc::new(move |index| {
                Arc::from(declared_interface_types(&members_for_interfaces, index))
            })));
            // adapters.EnumFlags / ByRefLikeFlags 在 `assemble_pipeline` 装
            // （成员表在场才装，口径与 C# 同位，见该处）。
        }
        timer.mark("metadata tables + pipeline prep");
        let metadata_method_by_token = Arc::new(metadata_method_by_token);
        let is_accessible_clone = make_is_accessible_clone(
            metadata_members_slot.clone(),
            friend_assemblies_slot.clone(),
            metadata_method_by_token.clone(),
        );

        let callee_bodies: CalleeBodyCache = Arc::new(Mutex::new(CalleeBodyCacheInner::new()));
        let callee_structured_bodies: CalleeStructuredBodyCache =
            Arc::new(Mutex::new(CalleeStructuredBodyCacheInner {
                entries: rustc_hash::FxHashMap::default(),
                blocks: 0,
            }));
        let callee_jump_tables: CalleeJumpTableCache =
            Arc::new(Mutex::new(rustc_hash::FxHashMap::default()));
        let value_function_templates: SharedValueFunctionTemplates =
            Arc::new(Mutex::new(HashMap::new()));
        let withdrawals: SpecializationWithdrawalQueue = Arc::new(Mutex::new(VecDeque::new()));
        let instantiation_addresses = build_instantiation_addresses(&all_methods);
        let accessor_records = build_accessor_records(&all_methods);
        // 只算一次的只读派生结果（主会话与并行 worker 共享）。
        let first_arg_fdes: Arc<Vec<khymics_frontend::binary::eh_frame_models::EhFrameFde>> = {
            let mut fdes = EhFrameReader::parse(&image)
                .map(|parsed| parsed.fdes)
                .unwrap_or_default();
            fdes.sort_by_key(|fde| fde.start_address);
            Arc::new(fdes)
        };
        let pointer_extent = Arc::new(ElfPointerExtent::for_image(image.clone()));
        let internals_visible_to: Option<HashMap<i32, Vec<String>>> =
            metadata_tables.attributes.as_ref().map(|attributes| {
                attributes
                    .get_internals_visible_to()
                    .into_iter()
                    .map(|(index, friends)| (index, friends.into_iter().collect()))
                    .collect()
            });

        timer.mark("pre-assemble");
        let assembled = assemble_pipeline(AssembleArgs {
            facts: facts.clone(),
            image: image.clone(),
            metadata: metadata.clone(),
            boundaries: boundaries.clone(),
            adapters: adapters.clone(),
            type_model: type_model.clone(),
            script_methods: script_methods.clone(),
            all_methods: all_methods.clone(),
            helper_bindings: helper_bindings.clone(),
            plt_symbols: plt_symbols.clone(),
            branch_thunks: branch_thunks.clone(),
            method_clones: method_clones.clone(),
            dispatch_layout,
            delegate_layout,
            defaults_address,
            metadata_tables: &metadata_tables,
            callee_bodies: callee_bodies.clone(),
            callee_structured_bodies: callee_structured_bodies.clone(),
            callee_jump_tables: callee_jump_tables.clone(),
            value_function_templates: value_function_templates.clone(),
            withdrawals: withdrawals.clone(),
            instantiation_addresses: instantiation_addresses.clone(),
            is_accessible_clone,
            self_weak: live.weak.clone(),
            metadata_version: metadata.version(),
            exception_regions: None,
            no_return: None,
            first_arg_fdes: Some(first_arg_fdes.clone()),
            pointer_extent: Some(pointer_extent.clone()),
            internals_visible_to: internals_visible_to.clone(),
        });

        timer.mark("assemble_pipeline");
        let shared = Arc::new(SharedExportBundle {
            runtime_layout: runtime_layout.clone(),
            helper_bindings: Arc::new(helper_bindings),
            script_methods: script_methods.clone(),
            instance_arguments: instance_arguments.clone(),
            dispatch_layout,
            delegate_layout,
            plt_symbols,
            branch_thunks,
            exception_regions: assembled.exception_regions.clone(),
            no_return: assembled.no_return.clone(),
            field_rva,
            defaults_address,
            metadata_tables,
            instantiation_addresses,
            native_functions,
            method_clones,
            first_arg_fdes,
            pointer_extent,
            value_function_templates: value_function_templates.clone(),
            internals_visible_to,
            callee_bodies: callee_bodies.clone(),
            callee_structured_bodies: callee_structured_bodies.clone(),
            callee_jump_tables: callee_jump_tables.clone(),
            specialization_withdrawals: withdrawals,
        });

        let session = Arc::new(Self {
            image: image.clone(),
            metadata: metadata.clone(),
            facts: facts.clone(),
            boundaries: boundaries.clone(),
            all_methods: Arc::new(all_methods),
            synthesized_records: Arc::new(synthesized_records),
            valid_starts: Arc::new(valid_starts),
            methods_by_address: Arc::new(Mutex::new(methods_by_address_map)),
            methods_snapshot: Arc::new(Mutex::new(None)),
            methods_by_token: Arc::new(Mutex::new(methods_by_token_map)),
            script_targets,
            methods_by_image_token,
            empty_ret_kinds: Arc::new(Mutex::new(HashMap::new())),
            decoder: assembled.decoder.clone(),
            pipeline: assembled.pipeline,
            graph_options: assembled.graph_options.clone(),
            enum_members_slot: enum_members_slot.clone(),
            metadata_members_slot,
            friend_assemblies_slot,
            metadata_method_by_token: metadata_method_by_token.clone(),
            parameter_defaults: shared
                .metadata_tables
                .defaults
                .clone()
                .map(|defaults| defaults as Arc<dyn IParameterDefaultLookup>),
            closures: assembled.closures.clone(),
            callees: assembled.callees.clone(),
            jump_tables: assembled.jump_tables.clone(),
            adapters: adapters.clone(),
            shared,
            disposed: disposed.clone(),
            live: live.clone(),
            self_weak: live.weak.clone(),
            coercion_hooks: Mutex::new(None),
            accessor_records: Arc::new(accessor_records),
        });
        live.bind_weak(Arc::downgrade(&session));
        session.closures.attach(session.clone());
        session.callees.attach(session.clone());
        khymics_frontend::disasm::call_abi::set_current_target_abi(&session.target_abi());
        timer.mark("session finalize");
        Ok(session)
    }

    /// The target ABI of the loaded image: arm32 for `EM_ARM`, arm64 otherwise.
    pub fn target_abi(&self) -> TargetAbi {
        target_abi_for_machine(&self.image)
    }

    /// 本会话（含其并行 worker）的特化撤回队列，与其它并发会话彻底隔离。
    /// C# `SpecializationWithdrawals` 属性。
    pub fn specialization_withdrawals(&self) -> &SpecializationWithdrawalQueue {
        &self.shared.specialization_withdrawals
    }

    pub fn cache_stats(&self) -> String {
        let (bodies, structured, by_address, fields, candidates) = self.callees.cache_stats();
        let (closures, natives) = self.closures.cache_stats();
        let (described, identical, same_init) = self.adapters.cache_stats();
        let templates = self
            .shared
            .value_function_templates
            .lock()
            .map(|map| map.len())
            .unwrap_or(0);
        let empty_ret = self
            .empty_ret_kinds
            .lock()
            .map(|map| map.len())
            .unwrap_or(0);
        format!(
            "bodies={bodies} structured={structured} by_address={by_address} fields={fields} candidates={candidates} closures={closures} natives={natives} described={described} identical={identical} same_init={same_init} templates={templates} empty_ret={empty_ret}
[adapter-caches] {}
[accessor-caches] {}",
            self.adapters.cache_sizes(),
            accessor_cache_sizes()
        )
    }

    /// 在多线程并行导出启动前预热跨工作线程共享的只读克隆索引，避免工作线程在单方法时间预算内排队等待建索引。
    pub fn warmup_shared_indexes(&self) -> PipelineResult<()> {
        self.check_disposed()?;
        self.shared.method_clones.warmup();
        Ok(())
    }

    fn check_disposed(&self) -> PipelineResult<()> {
        if self.disposed.load(Ordering::SeqCst) {
            return Err(PipelineError::failed(
                "ObjectDisposedException",
                "Cannot access a disposed object.\nObject name: 'NativeDecompilerSession'.",
            ));
        }
        Ok(())
    }

    /// 当前会话正在进行的嵌套被调模板/访问器提升总深度（统一限制，防止深度 3–5 递归风暴）。
    /// C# `internal int NestedLiftDepth`。
    pub fn nested_lift_depth(&self) -> i32 {
        accessor_lifting_len() + self.callees.active_nesting_count()
    }

    /// 当前正在执行的分析调用链上的取消令牌，供递归被调模板/访问器分析继承时间预算。
    /// C# `internal CancellationToken ActiveCancellation`。
    pub fn active_cancellation(&self) -> CancellationToken {
        active_token_for(session_id(self))
    }

    fn enter_active_cancellation(
        &self,
        cancellation_token: &CancellationToken,
    ) -> ActiveCancellationScope {
        ActiveCancellationScope::enter(self, cancellation_token)
    }
}

fn target_abi_for_machine(image: &ElfImage) -> TargetAbi {
    match image.machine {
        ElfMachine::Arm => TargetAbi::aapcs32(),
        ElfMachine::X64 => {
            if std::env::var("KHYMICS_X64_WIN64").ok().as_deref() == Some("1") {
                TargetAbi::win64()
            } else {
                TargetAbi::sysv_x64()
            }
        }
        _ => TargetAbi::aapcs64(),
    }
}

/// 解码器装配点（见文件头 NOTE：Capstone 缝落盘后在此替换）。
fn make_decoder() -> Arc<dyn IInstructionDecoder + Send + Sync> {
    Arc::new(ExarmoArm64Decoder::new())
}

/// 按镜像机器类型选解码器：`EM_ARM` 用 exarmo 的 A32/T32 解码器，其余仍走 arm64。
fn make_decoder_for(image: &ElfImage) -> Arc<dyn IInstructionDecoder + Send + Sync> {
    match image.machine {
        ElfMachine::Arm => {
            Arc::new(khymics_frontend::disasm::aarch32::decoder::ExarmoArm32Decoder::new())
        }
        ElfMachine::X64 => Arc::new(khymics_frontend::disasm::x64::decoder::X64InstructionDecoder::new()),
        _ => make_decoder(),
    }
}

/// `make_adapters` 的入参束（主构造与并行工作会话共用，C# 两处
/// `new FactDbSemanticAdapters(...)` 的逐字对应面）。
struct MakeAdaptersArgs {
    facts: Arc<FactDb>,
    image: Arc<ElfImage>,
    metadata: Arc<GlobalMetadata>,
    runtime_layout: Option<Il2CppRuntimeLayout>,
    field_rva: Option<Arc<FieldRvaTable>>,
    script_targets: Arc<HashMap<u64, Arc<[(Arc<str>, u32)]>>>,
    native_functions: Arc<Mutex<HashMap<u64, u64>>>,
    instance_arguments: Arc<HashMap<u64, (Arc<[i32]>, Arc<[i32]>)>>,
}

fn make_adapters(args: MakeAdaptersArgs) -> Arc<FactDbSemanticAdapters> {
    let metadata_for_literals = args.metadata.clone();
    let string_literals: Arc<dyn Fn(u32) -> Option<ProvenFact<Arc<str>>> + Send + Sync> =
        Arc::new(move |index| {
            MetadataFactProviders::string_literal(&metadata_for_literals, index).map(|fact| {
                ProvenFact::new(
                    Arc::from(fact.value.as_str()),
                    fact.confidence,
                    fact.evidence,
                )
            })
        });
    let image_for_got = args.image.clone();
    let got_targets: Arc<dyn Fn(u64) -> Option<u64> + Send + Sync> =
        Arc::new(move |slot| image_for_got.try_get_relocation_target(slot));
    let image_for_read = args.image.clone();
    let read_code: Arc<dyn Fn(u64) -> Option<u32> + Send + Sync> = Arc::new(move |address| {
        image_for_read.try_read_uint32(TailUnmerging::original_address(address))
    });
    let field_rva_adapter = args.field_rva.as_ref().map(|table| {
        Arc::new(FieldRvaAdapter {
            table: table.clone(),
            facts: args.facts.clone(),
        }) as Arc<dyn IFieldInitializerData>
    });
    let script_targets = args.script_targets.clone();
    let script_targets_fn: Arc<dyn Fn(u64) -> Option<Arc<[(Arc<str>, u32)]>> + Send + Sync> =
        Arc::new(move |address| script_targets.get(&address).cloned());
    let native_functions = args.native_functions.clone();
    let image_for_end = args.image.clone();
    let function_end: Arc<dyn Fn(u64) -> Option<u64> + Send + Sync> =
        Arc::new(move |address| native_function_end_in(&native_functions, &image_for_end, address));
    let instance_arguments = args.instance_arguments.clone();
    let instance_arguments_fn: Arc<dyn Fn(u64) -> Option<(Arc<[i32]>, Arc<[i32]>)> + Send + Sync> =
        Arc::new(move |address| instance_arguments.get(&address).cloned());
    Arc::new(FactDbSemanticAdapters::new(
        args.facts.clone(),
        false,
        Some(string_literals),
        Some(got_targets),
        args.runtime_layout.clone(),
        Some(read_code),
        field_rva_adapter,
        Some(script_targets_fn),
        Some(function_end),
        Some(instance_arguments_fn),
    ))
}

/// 按 `.eh_frame` 的 FDE 取函数终点（`native_functions` 为空时惰性建，C# `_nativeFunctions ??=`）。
fn native_function_end_in(
    native_functions: &Arc<Mutex<HashMap<u64, u64>>>,
    image: &ElfImage,
    address: u64,
) -> Option<u64> {
    {
        let map = lock(native_functions);
        if let Some(&end) = map.get(&address) {
            return if end > address { Some(end) } else { None };
        }
        if !map.is_empty() {
            return None;
        }
    }
    let built = fde_ends_by_start(image);
    let mut map = lock(native_functions);
    if map.is_empty() {
        *map = built;
    }
    match map.get(&address) {
        Some(&end) if end > address => Some(end),
        _ => None,
    }
}

fn fde_ends_by_start(image: &ElfImage) -> HashMap<u64, u64> {
    let mut ends: HashMap<u64, u64> = HashMap::new();
    // NOTE(port)：C# `EhFrameReader.Parse` 失败抛异常；Rust 侧读不出退化为空表
    // （见文件头）。单条 FDE 的 `checked` 终点溢出在 C# 同样抛；此处跳过该条。
    if let Ok(parsed) = EhFrameReader::parse(image) {
        for fde in &parsed.fdes {
            if let Ok(end) = fde.end_address() {
                ends.entry(fde.start_address)
                    .and_modify(|current| *current = (*current).min(end))
                    .or_insert(end);
            }
        }
    }
    ends
}

/// `assemble_pipeline` 的返回束（主构造与并行工作会话共用装配，C# 两处
/// `new DecompilerPipeline(...)` 的对应面；差异只在入参来源）。
struct AssembledSession {
    pipeline: DecompilerPipeline,
    closures: Arc<ClosureMethodResolver>,
    callees: Arc<CalleeTemplateResolver>,
    jump_tables: JumpTableRegistry,
    graph_options: Arc<ControlFlowGraphOptions>,
    decoder: Arc<dyn IInstructionDecoder + Send + Sync>,
    exception_regions: Arc<dyn IExceptionRegionProvider>,
    no_return: NoReturnAnalysisResult,
}

struct AssembleArgs<'a> {
    facts: Arc<FactDb>,
    image: Arc<ElfImage>,
    #[allow(dead_code)]
    metadata: Arc<GlobalMetadata>,
    boundaries: Arc<MethodBoundaryMap>,
    adapters: Arc<FactDbSemanticAdapters>,
    type_model: Arc<ScriptSignatureTypeModel>,
    script_methods: Vec<ScriptMethodRecord>,
    all_methods: Vec<ScriptMethodRecord>,
    helper_bindings: HelperAddressBindingTable,
    plt_symbols: BTreeMap<u64, String>,
    branch_thunks: HashMap<u64, ScriptMethodRecord>,
    method_clones: Arc<ScriptMethodClones>,
    dispatch_layout: Option<PassesInterfaceDispatchFacts>,
    delegate_layout: Option<PassesDelegateInvokeFacts>,
    defaults_address: Option<u64>,
    metadata_tables: &'a MetadataTables,
    callee_bodies: CalleeBodyCache,
    callee_structured_bodies: CalleeStructuredBodyCache,
    callee_jump_tables: CalleeJumpTableCache,
    value_function_templates: SharedValueFunctionTemplates,
    withdrawals: SpecializationWithdrawalQueue,
    instantiation_addresses: Arc<IndexMap<(String, u32), Arc<[u64]>>>,
    is_accessible_clone: Arc<dyn Fn(&str, &ScriptMethodRecord) -> bool + Send + Sync>,
    self_weak: Arc<Mutex<Option<Weak<NativeDecompilerSession>>>>,
    metadata_version: i32,
    // 并行 worker 复用父会话已算好的只读结果（C# 私有构造直接用 `_shared.NoReturn` / `s.ExceptionRegions`，
    // 不再重跑 NoReturnAnalysis / EhFrameExceptionRegionProvider）。
    exception_regions: Option<Arc<dyn IExceptionRegionProvider>>,
    no_return: Option<NoReturnAnalysisResult>,
    first_arg_fdes: Option<Arc<Vec<khymics_frontend::binary::eh_frame_models::EhFrameFde>>>,
    pointer_extent: Option<Arc<ElfPointerExtent>>,
    internals_visible_to: Option<HashMap<i32, Vec<String>>>,
}

fn assemble_pipeline(args: AssembleArgs<'_>) -> AssembledSession {
    let adapters = args.adapters.clone();
    let type_model = args.type_model.clone();
    let image = args.image.clone();
    let script_methods = args.script_methods.clone();

    let plt_fallback: Arc<dyn ICallTargetResolver> = Arc::new(ElfPltMathCallResolver::new(
        args.plt_symbols.clone(),
        adapters.clone(),
        LibmMathBindings::unity_mathf_from(&script_methods),
    ));
    let call_resolver = Arc::new(ScriptCallTargetResolver::new(
        script_methods.clone(),
        type_model.clone(),
        plt_fallback,
        Some(args.branch_thunks.clone()),
        Some(args.method_clones.clone()),
        Some(args.is_accessible_clone.clone()),
        Some(image.clone()),
    ));
    let call_resolver_trait: Arc<dyn ICallTargetResolver> = call_resolver.clone();
    adapters.set_call_resolver(Some(call_resolver_trait.clone()));

    let decoder = make_decoder_for(&image);
    let perf_trace = khymics_passes::cached_env!("IL2CPP_TRACE_PERF") == Some("1");
    let t_assemble = std::time::Instant::now();
    let exception_regions: Arc<dyn IExceptionRegionProvider> = match args.exception_regions {
        Some(regions) => regions,
        None => {
            if image.machine == ElfMachine::Arm {
                Arc::new(EhabiExceptionRegionProvider::create(image.clone()))
            } else {
                Arc::new(EhFrameExceptionRegionProvider::create(image.clone()))
            }
        }
    };
    if perf_trace {
        eprintln!("[assemble] eh_frame_regions {}ms", t_assemble.elapsed().as_millis());
    }
    let t_assemble = std::time::Instant::now();
    let plt_hashmap: HashMap<u64, String> = args
        .plt_symbols
        .iter()
        .map(|(k, v)| (*k, v.clone()))
        .collect();
    let no_return = match args.no_return {
        Some(no_return) => no_return,
        None if image.machine == ElfMachine::Arm => {
            let mut helper_no_return: Vec<u64> = Vec::new();
            for address in args.helper_bindings.addresses() {
                if args
                    .helper_bindings
                    .get_bindings(address)
                    .iter()
                    .any(|binding| binding.identity.effects.contains(HelperEffect::NO_RETURN))
                {
                    helper_no_return.push(address);
                }
            }
            NoReturnAnalysis::from_arm32(
                &image,
                NoReturnAnalysis::DEFAULT_MAXIMUM_FUNCTION_BYTES,
                Some(&plt_hashmap),
                &helper_no_return,
            )
        }
        None => NoReturnAnalysis::from_eh_frame(
            &image,
            NoReturnAnalysis::DEFAULT_MAXIMUM_FUNCTION_BYTES,
            Some(&plt_hashmap),
        ),
    };
    if perf_trace {
        eprintln!("[assemble] no_return {}ms", t_assemble.elapsed().as_millis());
    }
    let no_return_addresses = no_return.addresses();

    let t_assemble = std::time::Instant::now();
    let adapters_for_delegate = adapters.clone();
    let delegate_signatures = Arc::new(ScriptDelegateSignatures::new(
        script_methods.clone(),
        Some(Arc::new(move |delegate_type: &TypeKey| {
            adapters_for_delegate.metadata_delegate_invoke(delegate_type)
        })),
    ));
    let managed_register_bound = Arc::new(ManagedEntryRegisterBound::new(
        script_methods.clone(),
        type_model.clone(),
        adapters.clone(),
        adapters.clone(),
        Some(Arc::new(args.helper_bindings.clone())),
        Some(image.clone()),
        Some(delegate_signatures.clone()),
        args.delegate_layout.map(|layout| layout.invoke_impl),
    ));

    let managed_for_bound = managed_register_bound.clone();
    let managed_for_delegate = managed_register_bound.clone();
    let entry_uses: Arc<dyn IEntryRegisterUse + Send + Sync> =
        Arc::new(ElfEntryRegisterUse::for_image(
            image.clone(),
            Some(decoder.clone()),
            Some(Arc::new(move |entry| managed_for_bound.try_bound(entry))),
            Some(Arc::new(move |entry, branch| {
                managed_for_delegate.try_delegate_indirect_bound(entry, branch)
            })),
        ));
    let managed_for_stack = managed_register_bound.clone();
    let no_return_functions: Arc<
        HashMap<u64, khymics_frontend::disasm::no_return_analysis::NoReturnProof>,
    > = Arc::new(
        no_return
            .functions
            .iter()
            .map(|(address, proof)| (*address, proof.clone()))
            .collect(),
    );
    let entry_stack_arguments = Arc::new(ElfEntryStackArgumentUse::new(
        image.clone(),
        decoder.clone(),
        Some(exception_regions.clone()),
        Some(no_return_functions),
        16384,
        Some(Arc::new(move |entry| {
            managed_for_stack.try_incoming_stack_size(entry)
        })),
    ));
    if perf_trace {
        eprintln!("[assemble] entry_use_and_stack {}ms", t_assemble.elapsed().as_millis());
    }

    let mut resolvers = adapters.clone().resolver_set();
    resolvers.calls = Some(call_resolver_trait);
    resolvers.constants = Some(Arc::new(ElfConstantMemoryReader::new(image.clone())));
    resolvers.imported_symbols = Some(Arc::new(PltImportedSymbolResolver::new(
        args.plt_symbols.clone(),
    )));
    resolvers.entry_uses = Some(entry_uses.clone());
    resolvers.entry_stack_arguments = Some(entry_stack_arguments);
    // value_type_hints / instance_fields / method_returns / static_fields /
    // runtime_structure_facts 由 resolver_set() 统一装配（同一适配器多面）。

    adapters.set_defaults_address(args.defaults_address);

    let t_assemble = std::time::Instant::now();
    let jump_tables = JumpTableRegistry::new();
    let native_bodies = Arc::new(ImageNativeBodyResolver::new(
        image.clone(),
        decoder.clone(),
        args.boundaries.clone(),
        no_return_addresses.clone(),
    ));
    let helper_bindings_for_graph = args.helper_bindings.clone();
    let graph_options = Arc::new(ControlFlowGraphOptions {
        no_return_targets: no_return_addresses.clone(),
        exception_regions: Some(exception_regions.clone()),
        outlined_thunks: Some(Arc::new(ImageOutlinedThunkResolver::new(
            image.clone(),
            decoder.clone(),
            8,
        ))),
        call_clones: Some(Arc::new(ImageCallCloneResolver::new(
            image.clone(),
            decoder.clone(),
            args.boundaries.clone(),
            Arc::new(move |address| helper_bindings_for_graph.try_get_fact(address).is_some()),
            no_return_addresses.clone(),
        ))),
        jump_tables: Some(if image.machine == ElfMachine::X64 {
            Arc::new(khymics_frontend::disasm::x64::jump_table::X64JumpTableResolver::new(
                image.clone(),
            )) as Arc<dyn khymics_frontend::disasm::arm64_jump_table_resolver::IJumpTableResolver>
        } else {
            Arc::new(ImageJumpTableResolver::new(image.clone()))
        }),
        jump_table_registry: Some(jump_tables.clone()),
        ..Default::default()
    });
    if perf_trace {
        eprintln!("[assemble] graph_options {}ms", t_assemble.elapsed().as_millis());
    }
    let t_assemble = std::time::Instant::now();

    // `FirstArgumentReturn.ForImage` 的自有所有权重建
    // （落盘的 `for_image` 借用镜像与解码器生命周期，会话须自有持有；
    // 解码/范围闭包逐行对应其文件头口径）。
    let first_arg_fdes: Arc<Vec<khymics_frontend::binary::eh_frame_models::EhFrameFde>> =
        match args.first_arg_fdes {
            Some(fdes) => fdes,
            None => {
                let mut fdes = EhFrameReader::parse(&image)
                    .map(|parsed| parsed.fdes)
                    .unwrap_or_default();
                fdes.sort_by_key(|fde| fde.start_address);
                Arc::new(fdes)
            }
        };
    let first_arg_image = image.clone();
    let first_arg_decoder = decoder.clone();
    let first_argument_return = FirstArgumentReturn::new(
        Box::new(move |address| {
            let bytes = first_arg_image.read_bytes(address, 4).ok()?;
            let decoded = first_arg_decoder.decode(bytes, address, 1);
            if decoded.success() && !decoded.instructions.is_empty() {
                Some(decoded.instructions[0].clone())
            } else {
                None
            }
        }),
        Box::new(move |address| {
            let fde = first_arg_fdes.iter().find(|fde| fde.contains(address))?;
            Some((fde.start_address, fde.end_address().ok()?))
        }),
        no_return_addresses.clone(),
    );
    adapters.set_returns_first_argument(Some(Arc::new(move |function| {
        first_argument_return.holds(function)
    })));
    if perf_trace {
        eprintln!("[assemble] first_arg_return {}ms", t_assemble.elapsed().as_millis());
    }

    let closures = Arc::new(ClosureMethodResolver::new());

    // 自定义特性目录装进适配器（C# 会话构造同位）。
    adapters.set_custom_attributes(args.metadata_tables.attributes.clone());

    // 每个类型自己声明的接口、枚举位与 IsByRefLike（ref struct）：子类型判定与运行时布局要用。
    // DeclaredInterfaces 在构造方装（成员表就绪的时机与 C# 同位）；EnumFlags/ByRefLikeFlags
    // 按 C# 原文装：只在成员表在场时装，EnumFlags 取成员表的 `IsEnum` 位（不是 [Flags] 集），
    // ByRefLikeFlags 先问目录的 `IsByRefLike`，目录不在场才回落到 v29+ 的成员位。
    if let Some(members) = &args.metadata_tables.members {
        let members_for_enum = members.clone();
        adapters.set_enum_flags(Some(Arc::new(move |index| {
            members_for_enum.type_at(index).map(|ty| ty.is_enum())
        })));
        let members_for_by_ref = members.clone();
        let attributes_for_by_ref = args.metadata_tables.attributes.clone();
        let metadata_version = args.metadata_version;
        adapters.set_by_ref_like_flags(Some(Arc::new(move |index| {
            if let Some(attributes) = &attributes_for_by_ref {
                return Some(attributes.is_by_ref_like(index));
            }
            members_for_by_ref
                .type_at(index)
                .filter(|_| metadata_version >= 29)
                .map(|td| td.is_by_ref_like_bit())
        })));
    }

    let internals_visible_to: Option<HashMap<i32, Vec<String>>> =
        match args.internals_visible_to {
            Some(map) => Some(map),
            None => args.metadata_tables.attributes.as_ref().map(|attributes| {
                attributes
                    .get_internals_visible_to()
                    .into_iter()
                    .map(|(index, friends)| (index, friends.into_iter().collect()))
                    .collect()
            }),
        };
    let t_assemble = std::time::Instant::now();
    let callees = Arc::new(CalleeTemplateResolver::new(
        adapters.clone(),
        args.metadata_tables.members.clone(),
        args.boundaries.clone(),
        args.all_methods.clone(),
        Some(args.callee_bodies.clone()),
        Some(args.callee_structured_bodies.clone()),
        Some(args.callee_jump_tables.clone()),
        internals_visible_to,
    ));
    if perf_trace {
        eprintln!("[assemble] callee_resolver {}ms", t_assemble.elapsed().as_millis());
    }

    let adapters_for_type = adapters.clone();
    let adapters_for_constraint = adapters.clone();
    let adapters_for_instantiated = adapters.clone();
    let dispatch_inner = Arc::new(FactDbVirtualDispatchResolver::with_options(
        args.facts.clone(),
        FactDbVirtualDispatchResolverOptions {
            dispatch_layout: args
                .dispatch_layout
                .map(|layout| FrontendInterfaceDispatchFacts {
                    interface_offsets_count: layout.interface_offsets_count,
                    interface_offsets: layout.interface_offsets,
                    vtable: layout.vtable,
                    interface_offset_pair_size: layout.interface_offset_pair_size,
                }),
            type_from_index: Some(Arc::new(move |type_index| {
                adapters_for_type.type_from_index(type_index, EvidenceSet::empty())
            })),
            delegate_layout: args
                .delegate_layout
                .map(|layout| FrontendDelegateInvokeFacts {
                    invoke_impl: layout.invoke_impl,
                    method: layout.method,
                    invoke_impl_this: layout.invoke_impl_this,
                    method_ptr: layout.method_ptr,
                    target: layout.target,
                }),
            constraint_class_of: Some(Arc::new(move |parameter: &TypeKey| {
                adapters_for_constraint.constraint_class_of(parameter)
            })),
            instantiated_type_from_index: Some(Arc::new(
                move |type_index, class_arguments, method_arguments| {
                    adapters_for_instantiated.resolve_instantiated_type(
                        type_index,
                        class_arguments,
                        method_arguments,
                        &EvidenceSet::empty(),
                    )
                },
            )),
        },
    ));
    let dispatch_adapter = Arc::new(DispatchResolverAdapter {
        inner: dispatch_inner,
        adapters: adapters.clone(),
    });
    let dispatch_resolver: Arc<dyn IVirtualDispatchResolver> = dispatch_adapter.clone();
    let named_resolver: Arc<dyn INamedMethodResolver + Send + Sync> = dispatch_adapter.clone();
    let internal_call_names = Arc::new(InternalCallNames::new(
        Arc::new(ElfConstantMemoryReader::new(image.clone())),
        named_resolver,
    ));
    adapters.set_internal_call_names(Some(Arc::new(move |address| {
        internal_call_names.at(address)
    })));

    // 交给直接调用的帧对象碰得到多远：被调方机器码的范围（ElfPointerExtent），不小于签名说的对象大小（DeclaredArgumentObjects）。
    let t_assemble = std::time::Instant::now();
    let machine_extents = match args.pointer_extent {
        Some(extent) => extent,
        None => Arc::new(ElfPointerExtent::for_image(image.clone())),
    };
    if perf_trace {
        eprintln!("[assemble] pointer_extent {}ms", t_assemble.elapsed().as_millis());
    }
    let t_assemble = std::time::Instant::now();
    let declared_objects = Arc::new(DeclaredArgumentObjects::new(
        script_methods.clone(),
        type_model.clone(),
        adapters.clone(),
        Some(adapters.clone()),
    ));
    if perf_trace {
        eprintln!("[assemble] declared_objects {}ms", t_assemble.elapsed().as_millis());
    }
    let argument_extent: Arc<dyn Fn(u64, &str) -> Option<PointerExtent> + Send + Sync> =
        Arc::new(move |target: u64, register: &str| {
            let found = machine_extents.extent(target, register)?;
            match declared_objects.bytes(target, register) {
                Some(floor) if floor > found.bytes => Some(PointerExtent {
                    bytes: floor,
                    in_x0: found.in_x0,
                    in_x1: found.in_x1,
                }),
                _ => Some(found),
            }
        });

    // 内联访问器折回前要核验访问器本体：按 (镜像, token) 找回脚本地址，只提升语义 IR。
    // 泛型访问器各实例化的 IL 相同，挑 ABI 最简单的那个提升（见 AccessorInstantiationRank）。
    let weak_for_lifter = args.self_weak.clone();
    let accessor_lifter: Arc<dyn Fn(&MethodKey) -> Option<SemanticMethod> + Send + Sync> =
        Arc::new(move |accessor: &MethodKey| {
            let weak = lock(&weak_for_lifter).clone();
            weak.and_then(|weak| weak.upgrade())
                .and_then(|session| session.analyze_accessor_semantic(accessor).ok())
                .flatten()
        });
    // 注：`adapters.AccessorBodyLifter` 等四槽的装配在管线建成之后（见管线构造后），
    // 与 C# 主构造 `new DecompilerPipeline(...)` 之后才赋值的顺序一致；此处先备好
    // 提升闭包供内联访问器策略面捕获。

    let mut accessor_policy =
        FactDbSemanticAdaptersInlinedAccessors::from_adapters(adapters.clone());
    accessor_policy.accessor_body_lifter = Some(accessor_lifter.clone());
    let accessor_policy = Arc::new(accessor_policy);
    ACCESSOR_POLICIES
        .get_or_init(|| Mutex::new(Vec::new()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .push(accessor_policy.clone());
    // SemanticFieldLookupViews：C# 里对 `_fieldLookup` 的各路 cast 视图。
    // 适配器已实现 trait 的直装，固有面缺口经薄转接层装入（见文件头 NOTE）。
    let views = SemanticFieldLookupViews {
        getters: Some(adapters.clone()),
        accessor_policy: Some(accessor_policy.clone()),
        delegate_facts: Some(adapters.clone()),
        init_only: Some(adapters.clone()),
        statics: Some(adapters.clone()),
        method_returns: Some(adapters.clone()),
        runtime_structure_facts: Some(adapters.clone()),
        method_declarations: Some(Arc::new(FloatMethodDeclarationsShim {
            adapters: adapters.clone(),
        })),
        magnitude_method_declarations: Some(Arc::new(MagnitudeMethodDeclarationsShim {
            adapters: adapters.clone(),
        })),
        value_type_parts: Some(adapters.clone()),
        constructor_signatures: Some(adapters.clone()),
        usage_addresses: Some(adapters.clone()),
        field_initializer_data: Some(adapters.clone()),
        trivial_constructors: Some(Arc::new(TrivialConstructorShim {
            adapters: adapters.clone(),
        })),
        invoked_planner: Some(Arc::new(FactDbSemanticAdaptersInvokedCalls::from_adapters(
            adapters.clone(),
        ))),
    };

    let t_assemble = std::time::Instant::now();
    let mut semantic = DefaultSemanticAnalysisStage::new(
        type_model.clone(),
        Some(resolvers),
        Some(args.helper_bindings.clone()),
        Some(dispatch_resolver.clone()),
        Some(adapters.clone()),
        Some(closures.clone()),
        Some(delegate_signatures.clone()),
        Some(jump_tables.clone()),
        Some(callees.clone()),
        views,
    );
    if perf_trace {
        eprintln!("[assemble] semantic_stage {}ms", t_assemble.elapsed().as_millis());
    }
    let native_bodies_for_body = native_bodies.clone();
    semantic.native_bodies = Some(Arc::new(move |target| {
        native_bodies_for_body.body_of(target)
    }));
    let native_bodies_for_flow = native_bodies.clone();
    semantic.native_flows = Some(Arc::new(move |target| {
        native_bodies_for_flow.flow_of(target)
    }));

    let value_templates = Arc::new(ValueFunctionTemplates::with_shared_templates(
        callees.clone(),
        adapters.clone(),
        Arc::new(TrivialConstructorShim {
            adapters: adapters.clone(),
        }),
        args.value_function_templates.clone(),
    ));
    let mut structuring_options = StructuringOptions::default();
    structuring_options.switch_provider =
        Some(Arc::new(JumpTableSwitchProvider::new(jump_tables.clone())));
    structuring_options.field_lookup = Some(adapters.clone());
    structuring_options.enums = args.metadata_tables.enums.clone();
    // Constructors = adapters（C# 两处构造同位）。
    structuring_options.constructors = Some(adapters.clone());
    // C# 各趟对 `FieldLookup` 的 cast 面经同一适配器装入（固有面缺口走薄转接层）。
    structuring_options.trivial_constructors = Some(Arc::new(TrivialConstructorShim {
        adapters: adapters.clone(),
    }));
    structuring_options.statics = Some(Arc::new(StaticsShim {
        adapters: adapters.clone(),
    }));
    structuring_options.method_declarations = Some(Arc::new(FloatMethodDeclarationsShim {
        adapters: adapters.clone(),
    }));
    structuring_options.operator_method_declarations =
        Some(Arc::new(OperatorMethodDeclarationsShim {
            adapters: adapters.clone(),
        }));
    structuring_options.operators = Some(Arc::new(OperatorDeclarationsShim {
        adapters: adapters.clone(),
    }));
    structuring_options.return_types = Some(Arc::new(ReturnTypesShim {
        adapters: adapters.clone(),
    }));
    structuring_options.accessor_policy = Some(Arc::new(AccessorPolicyShim {
        inner: accessor_policy.clone(),
    }));
    structuring_options.declared_access = Some(Arc::new(DeclaredAccessShim {
        adapters: adapters.clone(),
    }));
    structuring_options.empty_methods = Some(Arc::new(EmptyMethodsShim {
        adapters: adapters.clone(),
    }));
    structuring_options.usages = Some(Arc::new(UsagesShim {
        adapters: adapters.clone(),
    }));
    // C# `context.FieldLookup as IValueTypePartLookup` 面（结构化审计新槽；
    // 顺序拆分趟经 StructuredResugaringContext.value_type_parts 读同一适配器）。
    structuring_options.value_type_parts = Some(adapters.clone());
    structuring_options.dispatch_resolver = Some(dispatch_resolver.clone());
    structuring_options.functions = Some(value_templates);
    structuring_options.callees = Some(callees.clone());
    // 残留探针走真探针适配器（依赖倒置落点，见 pipeline/residue_probe.rs）。
    structuring_options.residue_probe_factory =
        Some(Arc::new(super::residue_probe::EmitResidueProbeFactory));

    let emitter = CSharpEmitter::new(
        args.metadata_tables.enums.clone(),
        args.metadata_tables.defaults.clone(),
        args.metadata_tables.usings.clone(),
        Some(adapters.clone()),
        None,
    );

    let target_abi = target_abi_for_machine(&image);
    let pipeline = DecompilerPipeline::with_withdrawals(
        Arc::new(super::arm32_machine_analysis_stage::ArchMachineAnalysisStage::new(
            Arc::new(Arm64MachineAnalysisStage::new(decoder.clone())),
            Arc::new(super::arm32_machine_analysis_stage::Arm32MachineAnalysisStage::new(
                decoder.clone(),
            )),
            Arc::new(
                super::x64_machine_analysis_stage::X64MachineAnalysisStage::with_abi(
                    decoder.clone(),
                    &target_abi,
                ),
            ),
        )),
        Arc::new(DefaultSsaAnalysisStage::new(
            None,
            None,
            None,
            Some(entry_uses.clone()),
            Some(argument_extent),
        )),
        Arc::new(semantic),
        Arc::new(DefaultStructuringStage::with_options(structuring_options)),
        emitter,
        args.withdrawals.clone(),
    );

    // C# 主/并行构造在 `new DecompilerPipeline(...)` 之后、共享束建成之前给适配器
    // 装访问器提升面与实例化地址表（`_closures.Attach` 在 Rust 侧须待会话 `Arc`
    // 建成后进行，见调用方；其余赋值位置与 C# 一致）。
    adapters.set_accessor_body_lifter(Some(accessor_lifter));
    // adapters.StructuredAccessorBodyLifter = AnalyzeAccessorStructured（C# 两处构造同位）。
    let weak_for_structured_lifter = args.self_weak.clone();
    adapters.set_structured_accessor_body_lifter(Some(Arc::new(move |accessor: &MethodKey| {
        let weak = lock(&weak_for_structured_lifter).clone();
        weak.and_then(|weak| weak.upgrade())
            .and_then(|session| session.analyze_accessor_structured(accessor).ok())
            .flatten()
    })));
    let image_for_reader = image.clone();
    adapters.set_empty_method_instruction_reader(Some(Arc::new(move |address| {
        image_for_reader.try_read_uint32(TailUnmerging::original_address(address))
    })));
    adapters.set_instantiation_addresses(Some(args.instantiation_addresses.clone()));

    AssembledSession {
        pipeline,
        closures,
        callees,
        jump_tables,
        graph_options,
        decoder,
        exception_regions,
        no_return,
    }
}

impl NativeDecompilerSession {
    /// 创建共享不可变事实（ELF、Metadata、FactDb、边界、辅助函数绑定）但拥有独立线程私有解码器与流水线的并行工作会话。
    /// 零磁盘 IO、零重复指纹/元数据解析，使多核按根类型并行导出完全无数据竞争。
    /// C# `CreateParallelWorker`（私有构造 `(parent)` 的对应面）。
    pub fn create_parallel_worker(self: &Arc<Self>) -> PipelineResult<Arc<Self>> {
        self.check_disposed()?;
        let shared = self.shared.clone();
        let adapters = make_adapters(MakeAdaptersArgs {
            facts: self.facts.clone(),
            image: self.image.clone(),
            metadata: self.metadata.clone(),
            runtime_layout: shared.runtime_layout.clone(),
            field_rva: shared.field_rva.clone(),
            script_targets: self.script_targets.clone(),
            native_functions: shared.native_functions.clone(),
            instance_arguments: Arc::new(shared.instance_arguments.clone()),
        });
        let disposed = Arc::new(AtomicBool::new(false));
        let live = Arc::new(CoercionLive::new(
            adapters.clone(),
            self.enum_members_slot.clone(),
            disposed.clone(),
        ));
        if let Some(members) = &shared.metadata_tables.members {
            let members_for_interfaces = members.clone();
            adapters.set_declared_interfaces(Some(Arc::new(move |index| {
                Arc::from(declared_interface_types(&members_for_interfaces, index))
            })));
        }
        let type_model = Arc::new(ScriptSignatureTypeModel::new(
            self.facts.clone(),
            adapters.clone(),
            shared.script_methods.clone(),
        ));
        let assembled = assemble_pipeline(AssembleArgs {
            facts: self.facts.clone(),
            image: self.image.clone(),
            metadata: self.metadata.clone(),
            boundaries: self.boundaries.clone(),
            adapters: adapters.clone(),
            type_model,
            script_methods: shared.script_methods.clone(),
            all_methods: (*self.all_methods).clone(),
            helper_bindings: (*shared.helper_bindings).clone(),
            plt_symbols: shared.plt_symbols.clone(),
            branch_thunks: shared.branch_thunks.clone(),
            method_clones: shared.method_clones.clone(),
            dispatch_layout: shared.dispatch_layout,
            delegate_layout: shared.delegate_layout,
            defaults_address: shared.defaults_address,
            metadata_tables: &shared.metadata_tables,
            // 被调方体缓存跨 worker 共享（C# 的 sharedBodies / sharedStructuredBodies）：
            // 同一被调方只提升一次，内存也只有一份。
            callee_bodies: shared.callee_bodies.clone(),
            callee_structured_bodies: shared.callee_structured_bodies.clone(),
            callee_jump_tables: shared.callee_jump_tables.clone(),
            value_function_templates: shared.value_function_templates.clone(),
            withdrawals: shared.specialization_withdrawals.clone(),
            instantiation_addresses: shared.instantiation_addresses.clone(),
            is_accessible_clone: make_is_accessible_clone(
                self.metadata_members_slot.clone(),
                self.friend_assemblies_slot.clone(),
                self.metadata_method_by_token.clone(),
            ),
            self_weak: live.weak.clone(),
            metadata_version: self.metadata.version(),
            exception_regions: Some(shared.exception_regions.clone()),
            no_return: Some(shared.no_return.clone()),
            first_arg_fdes: Some(shared.first_arg_fdes.clone()),
            pointer_extent: Some(shared.pointer_extent.clone()),
            internals_visible_to: shared.internals_visible_to.clone(),
        });
        let session = Arc::new(Self {
            image: self.image.clone(),
            metadata: self.metadata.clone(),
            facts: self.facts.clone(),
            boundaries: self.boundaries.clone(),
            all_methods: self.all_methods.clone(),
            synthesized_records: self.synthesized_records.clone(),
            valid_starts: self.valid_starts.clone(),
            methods_by_address: self.methods_by_address.clone(),
            methods_snapshot: self.methods_snapshot.clone(),
            methods_by_token: self.methods_by_token.clone(),
            script_targets: self.script_targets.clone(),
            methods_by_image_token: self.methods_by_image_token.clone(),
            empty_ret_kinds: self.empty_ret_kinds.clone(),
            decoder: assembled.decoder.clone(),
            pipeline: assembled.pipeline,
            graph_options: assembled.graph_options.clone(),
            enum_members_slot: self.enum_members_slot.clone(),
            metadata_members_slot: self.metadata_members_slot.clone(),
            friend_assemblies_slot: self.friend_assemblies_slot.clone(),
            metadata_method_by_token: self.metadata_method_by_token.clone(),
            parameter_defaults: self.parameter_defaults.clone(),
            closures: assembled.closures.clone(),
            callees: assembled.callees.clone(),
            jump_tables: assembled.jump_tables.clone(),
            adapters: adapters.clone(),
            shared: self.shared.clone(),
            disposed: disposed.clone(),
            live: live.clone(),
            self_weak: live.weak.clone(),
            coercion_hooks: Mutex::new(None),
            accessor_records: self.accessor_records.clone(),
        });
        live.bind_weak(Arc::downgrade(&session));
        session.closures.attach(session.clone());
        session.callees.attach(session.clone());
        khymics_frontend::disasm::call_abi::set_current_target_abi(&session.target_abi());
        Ok(session)
    }

    /// C# `Metadata`。
    pub fn metadata(&self) -> &Arc<GlobalMetadata> {
        &self.metadata
    }

    /// C# `MetadataMembers`。
    pub fn metadata_members(&self) -> Option<Arc<MetadataMemberModel>> {
        lock(&self.metadata_members_slot).clone()
    }

    /// C# `CustomAttributes`（`_adapters.CustomAttributes` 的会话持有面，见文件头 NOTE）。
    pub fn custom_attributes(&self) -> Option<Arc<CustomAttributeCatalog<'static>>> {
        self.shared.metadata_tables.attributes.clone()
    }

    /// C# `FriendAssemblyMap`。
    pub fn friend_assembly_map(&self) -> Option<Arc<IndexMap<i32, IndexSet<String>>>> {
        lock(&self.friend_assemblies_slot).clone()
    }

    /// C# `Facts`：本会话认下的全部事实。
    pub fn facts(&self) -> &Arc<FactDb> {
        &self.facts
    }

    /// C# `Adapters`：语义适配器（诊断命令用）。
    pub fn adapters(&self) -> &Arc<FactDbSemanticAdapters> {
        &self.adapters
    }

    /// C# `Image`：目标镜像。
    pub fn image(&self) -> &Arc<ElfImage> {
        &self.image
    }

    /// C# `EnumMembers`。
    pub fn enum_members(&self) -> Option<Arc<dyn IEnumMemberNamer>> {
        lock(&self.enum_members_slot).clone()
    }

    /// C# `ParameterDefaults`。
    pub fn parameter_defaults(&self) -> Option<Arc<dyn IParameterDefaultLookup>> {
        self.parameter_defaults.clone()
    }

    /// 在多程序集导出中复用同一份 ELF、metadata、FactDb 与 helper 绑定，按需毫秒级切换当前导出镜像的方法索引。
    /// C# `SelectImage`。
    pub fn select_image(&self, image_name: &str) -> PipelineResult<bool> {
        throw_if_blank(Some(image_name), "imageName")?;
        let (by_address, by_token) = build_image_method_maps(
            self.all_methods.as_slice(),
            self.synthesized_records.as_slice(),
            &self.valid_starts,
            image_name,
        );
        let non_empty = !by_address.is_empty();
        *lock(&self.methods_by_address) = by_address;
        *lock(&self.methods_by_token) = by_token;
        *lock(&self.methods_snapshot) = None;
        Ok(non_empty)
    }

    /// C# `Methods`（当前镜像的canonical记录序列）。
    pub fn methods(&self) -> Vec<ScriptMethodRecord> {
        lock(&self.methods_by_address).values().cloned().collect()
    }

    /// Shared snapshot of the current image's method records (built once per image).
    pub fn methods_shared(&self) -> Arc<[ScriptMethodRecord]> {
        let mut snapshot = lock(&self.methods_snapshot);
        if let Some(records) = snapshot.as_ref() {
            return records.clone();
        }
        let records: Arc<[ScriptMethodRecord]> = lock(&self.methods_by_address)
            .values()
            .cloned()
            .collect::<Vec<_>>()
            .into();
        *snapshot = Some(records.clone());
        records
    }

    /// 这个入口地址上的方法记录（诊断用：导出时看某个泛型定义取的是哪一份实例的机器码）。
    /// C# `RecordAt`。
    pub fn record_at(&self, address: u64) -> Option<ScriptMethodRecord> {
        lock(&self.methods_by_address).get(&address).cloned()
    }

    /// 导出时每个方法定义（metadata 下标）取哪份机器码当方法体。metadata 的方法下标是全程序唯一的，地址这一侧
    /// （script.json 与 registration 绑定）只覆盖目标镜像，按 token join 两边都不会错位。泛型定义有引用共享的实例时取它
    /// （`GenericMethodPointerCatalog::reference_shared_entries`）：按 token 先到的是地址最小的实例，常是值类型特化体，
    /// T 已经是具体的 bool / int。没有引用共享体的取完全共享体（`GenericMethodPointerCatalog::fully_shared_entries`）。
    /// C# `MethodBodyAddresses`。
    pub fn method_body_addresses(
        &self,
        model: &MetadataMemberModel,
        naming: &MetadataTypeNaming<'_, '_>,
    ) -> HashMap<i32, u64> {
        // 必须按 (镜像名, Token) 联合索引，杜绝跨程序集 ECMA-335 0x06xxxxxx Token 串绑。
        let mut by_image_token: HashMap<(String, u32), u64> = HashMap::new();
        for record in self.methods() {
            if let Some(token) = record.token {
                by_image_token
                    .entry((strip_dll(&record.image_name).to_uppercase(), token))
                    .or_insert(record.address);
            }
        }
        let reference_shared = GenericMethodPointerCatalog::reference_shared_entries(
            &self.image,
            &self.facts,
            naming,
            Some(&self.metadata),
        );
        let fully_shared = GenericMethodPointerCatalog::fully_shared_entries(
            &self.image,
            &self.facts,
            naming,
            Some(&self.metadata),
        );
        let partially_shared = GenericMethodPointerCatalog::partially_shared_entries(
            &self.image,
            &self.facts,
            naming,
            Some(&self.metadata),
        );
        let by_address = lock(&self.methods_by_address);
        let mut addresses: HashMap<i32, u64> = HashMap::with_capacity(model.methods.len());
        for method in &model.methods {
            let bound = self
                .facts
                .methods()
                .get(&method.index)
                .map(|fact| fact.value.native_address.unwrap_or(0))
                .unwrap_or(0);
            let declaring_assembly = self
                .facts
                .types()
                .get(&method.declaring_type_index)
                .map(|fact| strip_dll(&fact.value.assembly_name).to_uppercase())
                .unwrap_or_default();
            let fallback_by_token = if !declaring_assembly.is_empty() {
                by_image_token
                    .get(&(declaring_assembly, method.token))
                    .copied()
                    .unwrap_or(0)
            } else {
                0
            };
            // 泛型定义的方法体按「离开放定义多近」取：
            // 1) 纯引用共享体（T 全是不透明引用）；
            // 2) 纯完全共享体（T 的每处用法都经 RGCTX 明写）；
            // 3) 混合/部分共享体（如 Foo<object, __Il2CppFullySharedGenericStruct> 或 Dictionary<int, object>）；
            // 4) 同程序集绑定的原生入口 / 值特化体（经 AnalyzingInstance 还原为开放定义视图）。
            let chosen = match reference_shared.get(&method.index) {
                Some(&shared) if by_address.contains_key(&shared) => shared,
                _ => match fully_shared.get(&method.index) {
                    Some(&full) if by_address.contains_key(&full) => full,
                    _ => match partially_shared.get(&method.index) {
                        Some(&partial) if by_address.contains_key(&partial) => partial,
                        _ => {
                            if bound != 0 {
                                bound
                            } else {
                                fallback_by_token
                            }
                        }
                    },
                },
            };
            addresses.insert(method.index, chosen);
        }
        addresses
    }

    fn boundary_at(&self, address: u64) -> Option<MethodBoundary> {
        let boundary = self.boundaries.try_get_method(address)?;
        if boundary.start_address == address {
            Some(boundary)
        } else {
            None
        }
    }

    fn not_known_method(address: u64) -> PipelineError {
        PipelineError::failed(
            "KeyNotFoundException",
            format!("0x{address:X} 不是已知方法起始地址。"),
        )
    }

    /// C# `AnalyzeAddress`。
    pub fn analyze_address(
        &self,
        address: u64,
        cancellation_token: &CancellationToken,
    ) -> PipelineResult<MethodAnalysisResult> {
        self.check_disposed()?;
        let record = self
            .record_at(address)
            .filter(|_| self.boundary_at(address).is_some())
            .ok_or_else(|| Self::not_known_method(address))?;
        self.analyze_record(&record, cancellation_token, true)
    }

    /// C# `AnalyzeToken`。
    pub fn analyze_token(
        &self,
        token: u32,
        cancellation_token: &CancellationToken,
    ) -> PipelineResult<MethodAnalysisResult> {
        self.check_disposed()?;
        let record = lock(&self.methods_by_token)
            .get(&token)
            .cloned()
            .ok_or_else(|| {
                PipelineError::failed(
                    "KeyNotFoundException",
                    format!("0x{token:08X} 不是已知方法 token。"),
                )
            })?;
        self.analyze_record(&record, cancellation_token, true)
    }

    fn analyze_record(
        &self,
        record: &ScriptMethodRecord,
        cancellation_token: &CancellationToken,
        structure: bool,
    ) -> PipelineResult<MethodAnalysisResult> {
        self.attach_emit_hooks();
        let boundary = self
            .boundary_at(record.address)
            .ok_or_else(|| Self::not_known_method(record.address))?;
        let bytes = self
            .image
            .read_bytes(boundary.start_address, boundary.size() as i32)
            .map_err(binary_error)?
            .to_vec();
        // 闭包 / 状态机按宿主的泛型实例挑那一份（ClosureMethodResolver），分析期间宿主在栈顶。
        self.closures.enter_host(&record.name);
        // 值特化的实例体：布局按它的实参算（FactDbSemanticAdapters.AnalyzingInstance）。
        let instance_scope = self
            .adapters
            .analyzing_instance(&record.class_arguments, &record.method_arguments);
        let cancellation_scope = self.enter_active_cancellation(cancellation_token);
        let image_for_read = self.image.clone();
        let read_instruction: Arc<dyn Fn(u64) -> Option<u32> + Send + Sync> =
            Arc::new(move |address| {
                image_for_read.try_read_uint32(TailUnmerging::original_address(address))
            });
        let image_for_constant = self.image.clone();
        let read_constant: Arc<dyn Fn(u64) -> Option<u32> + Send + Sync> =
            Arc::new(move |address| {
                let read_only = image_for_constant.load_segments.iter().any(|segment| {
                    segment.contains_memory_address(address)
                        && !segment.is_writable()
                        && segment.is_readable()
                        && segment.file_size > 0
                });
                if !read_only {
                    return None;
                }
                image_for_constant.try_read_uint32(address)
            });
        let empty_ret_kinds = self.empty_ret_kinds.clone();
        let script_targets = self.script_targets.clone();
        let methods_by_image_token = self.methods_by_image_token.clone();
        let adapters_for_classify = self.adapters.clone();
        let classify_empty_ret: Arc<dyn Fn(u64) -> EmptyRetCallKind + Send + Sync> =
            Arc::new(move |address| {
                classify_empty_ret_callee_free(
                    &empty_ret_kinds,
                    &script_targets,
                    &methods_by_image_token,
                    &adapters_for_classify,
                    address,
                )
            });
        let context = Arm64AnalysisContext::new(
            Some(self.boundaries.clone()),
            Some(self.graph_options.clone()),
            Some(read_instruction),
            Some(classify_empty_ret),
        )
        .with_read_constant(Some(read_constant));
        let fact_context: Arc<dyn Any + Send + Sync> = Arc::new(context);
        let request = MethodAnalysisRequest {
            method: record.method(),
            entry_address: record.address,
            bytes: Arc::from(bytes),
            abi: self.target_abi(),
            fact_context: Some(fact_context),
            export: structure,
            origins: None,
        };
        let result = self
            .pipeline
            .analyze_with_structure_applied(&request, cancellation_token, structure);
        drop(instance_scope);
        drop(cancellation_scope);
        self.closures.exit_host();
        result.map(|(analysis, _)| analysis)
    }

    fn arm64_request(&self, key: MethodKey, address: u64, bytes: Vec<u8>) -> MethodAnalysisRequest {
        let image_for_read = self.image.clone();
        let read_instruction: Arc<dyn Fn(u64) -> Option<u32> + Send + Sync> =
            Arc::new(move |at| image_for_read.try_read_uint32(TailUnmerging::original_address(at)));
        let image_for_constant = self.image.clone();
        let read_constant: Arc<dyn Fn(u64) -> Option<u32> + Send + Sync> =
            Arc::new(move |address| {
                let read_only = image_for_constant.load_segments.iter().any(|segment| {
                    segment.contains_memory_address(address)
                        && !segment.is_writable()
                        && segment.is_readable()
                        && segment.file_size > 0
                });
                if !read_only {
                    return None;
                }
                image_for_constant.try_read_uint32(address)
            });
        let empty_ret_kinds = self.empty_ret_kinds.clone();
        let script_targets = self.script_targets.clone();
        let methods_by_image_token = self.methods_by_image_token.clone();
        let adapters_for_classify = self.adapters.clone();
        let classify_empty_ret: Arc<dyn Fn(u64) -> EmptyRetCallKind + Send + Sync> =
            Arc::new(move |address| {
                classify_empty_ret_callee_free(
                    &empty_ret_kinds,
                    &script_targets,
                    &methods_by_image_token,
                    &adapters_for_classify,
                    address,
                )
            });
        let context = Arm64AnalysisContext::new(
            Some(self.boundaries.clone()),
            Some(self.graph_options.clone()),
            Some(read_instruction),
            Some(classify_empty_ret),
        )
        .with_read_constant(Some(read_constant));
        let fact_context: Arc<dyn Any + Send + Sync> = Arc::new(context);
        MethodAnalysisRequest {
            method: key,
            entry_address: address,
            bytes: Arc::from(bytes),
            abi: self.target_abi(),
            fact_context: Some(fact_context),
            // C# 原生函数路不传 Export（记录默认 true，NativeDecompilerSession.cs:1213/1245）。
            export: true,
            origins: None,
        }
    }

    /// 不在 script.json 里的小原生函数（il2cpp 描出去的 `FinallyHelper` 析构之类）的语义 IR：边界取 `.eh_frame`
    /// 的 FDE，没有 metadata 签名，实参就是入口的 x0…x7 live-in。只给调用点内联用，体积大的、分析失败的都不给。
    /// C# `AnalyzeNativeFunction(address, token)` 无签名重载。
    pub fn analyze_native_function_plain(
        &self,
        address: u64,
        cancellation_token: &CancellationToken,
    ) -> PipelineResult<Option<SemanticMethod>> {
        self.analyze_native_function(address, None, cancellation_token)
    }

    /// 同上，`return_type` 给定时 `ret` 按该类型的 ABI 寄存器取值（C# 有参重载）。
    pub fn analyze_native_function(
        &self,
        address: u64,
        return_type: Option<&TypeConstraint>,
        cancellation_token: &CancellationToken,
    ) -> PipelineResult<Option<SemanticMethod>> {
        self.check_disposed()?;
        if lock(&self.methods_by_address).contains_key(&address) {
            return Ok(None);
        }
        let Some(end) = self.native_function_end(address)
        else {
            return Ok(None);
        };
        if end <= address || end - address > MAXIMUM_NATIVE_FUNCTION_BYTES {
            return Ok(None);
        }
        let bytes = self
            .image
            .read_bytes(address, (end - address) as i32)
            .map_err(binary_error)?
            .to_vec();
        let key = MethodKey::new(
            TypeKey::new("", "", "<native>"),
            match return_type {
                None => format!("sub_{address:X}"),
                Some(ty) => format!("sub_{address:X}_{}", semantic_dump::type_name(ty)),
            },
        );
        let _native_scope = self
            .adapters
            .returning_native(address, return_type.cloned());
        let request = self.arm64_request(key, address, bytes);
        let result = self
            .pipeline
            .analyze_with_structure(&request, cancellation_token, false)?;
        Ok(result.unit.semantic)
    }

    /// 原生函数的浮点多 lane 返回面（C# `AnalyzeNativeFloatLanes`）。
    pub fn analyze_native_float_lanes(
        &self,
        address: u64,
        lane_count: i32,
        cancellation_token: &CancellationToken,
    ) -> PipelineResult<Option<SemanticMethod>> {
        self.check_disposed()?;
        if !(2..=4).contains(&lane_count) || lock(&self.methods_by_address).contains_key(&address) {
            return Ok(None);
        }
        let Some(end) = self.native_function_end(address)
        else {
            return Ok(None);
        };
        if end <= address || end - address > MAXIMUM_NATIVE_FUNCTION_BYTES {
            return Ok(None);
        }
        let bytes = self
            .image
            .read_bytes(address, (end - address) as i32)
            .map_err(binary_error)?
            .to_vec();
        let key = MethodKey::new(
            TypeKey::new("", "", "<native>"),
            format!("sub_{address:X}_f{lane_count}"),
        );
        let _float_scope = self
            .adapters
            .returning_native_float_lanes(address, lane_count);
        let request = self.arm64_request(key, address, bytes);
        let result = self
            .pipeline
            .analyze_with_structure(&request, cancellation_token, false)?;
        Ok(result.unit.semantic)
    }

    /// 闭包 / 状态机的 MoveNext 只需要语义 IR。再跑一遍结构化会在 jump table
    /// 上穷举切边，把宿主方法的反编译拖死；折叠进宿主之后会再结构一次。
    /// C# `AnalyzeSemantic`。
    pub fn analyze_semantic(
        &self,
        address: u64,
        cancellation_token: &CancellationToken,
    ) -> PipelineResult<Option<SemanticMethod>> {
        self.check_disposed()?;
        let record = self
            .record_at(address)
            .filter(|_| self.boundary_at(address).is_some())
            .ok_or_else(|| Self::not_known_method(address))?;
        Ok(self
            .analyze_record(&record, cancellation_token, false)?
            .unit
            .semantic)
    }

    /// 叶子读取器：从入口到第一条 `ret` 只有读内存与寄存器运算——没有写内存、没有调用、
    /// 没有分支（按 AArch64 指令语义判，不看名字）。`receiverOnly`：所有读都以
    /// 入口的 x0（this）为基址、没有经过读出来的指针。
    /// C# `IsLeafReader(address, out receiverOnly, out reads)`；`None` 即「不是」。
    pub fn is_leaf_reader(&self, address: u64) -> Option<(bool, Vec<(i64, i32)>)> {
        if self.disposed.load(Ordering::SeqCst) {
            return None;
        }
        let boundary = self.boundary_at(address)?;
        let size = boundary.size().min(64) as i32;
        let bytes = self.image.read_bytes(address, size).ok()?;
        let decoded = self.decoder.decode(bytes, address, 0);
        let mut receiver: HashSet<i32> = HashSet::from([0]);
        let mut direct = true;
        let mut reads: Vec<(i64, i32)> = Vec::new();
        for instruction in &decoded.instructions {
            let mnemonic = instruction.normalized_mnemonic();
            if mnemonic == "ret" {
                return Some((direct, reads));
            }
            let is_load = LEAF_LOADS.contains(&mnemonic.as_str());
            if !is_load && !LEAF_ARITHMETIC.contains(&mnemonic.as_str()) {
                return None;
            }
            if is_load {
                for operand in &instruction.operands {
                    let Some(memory) = &operand.memory else {
                        continue;
                    };
                    if memory.write_back || memory.post_indexed {
                        return None;
                    }
                    let from_receiver = memory.base.as_ref().is_some_and(|base| {
                        base.class == RegisterClass::GeneralPurpose
                            && receiver.contains(&base.index)
                    }) && memory.index.is_none();
                    if from_receiver {
                        reads.push((
                            memory.displacement,
                            load_width(&mnemonic, &instruction.operands),
                        ));
                    } else {
                        direct = false;
                    }
                }
            }
            // 写进寄存器的值不再是入口的 this。
            let written = if is_load && mnemonic.starts_with("ldp") {
                2
            } else {
                1
            };
            for operand in instruction.operands.iter().take(written) {
                if let Some(target) = &operand.register
                    && target.class == RegisterClass::GeneralPurpose
                {
                    receiver.remove(&target.index);
                }
            }
        }
        None
    }

    /// C# `TryReadCode`：入口处一条指令字（读不出为 `None`）。
    pub fn try_read_code(&self, address: u64) -> Option<u32> {
        self.image.try_read_uint32(address)
    }

    /// 拆尾拷贝出来的指令占的是镜像之外的地址：指令字在它的原地址上。
    /// C# `ReadInstruction`。
    pub fn read_instruction(&self, address: u64) -> Option<u32> {
        self.image
            .try_read_uint32(TailUnmerging::original_address(address))
    }

    /// 按 `.eh_frame` 的 FDE 取函数终点：起点恰好是某条 FDE 的起点时有，不然为 `None`。
    /// C# `NativeFunctionEnd`。
    pub fn native_function_end(&self, address: u64) -> Option<u64> {
        native_function_end_in(&self.shared.native_functions, &self.image, address)
    }

    /// 任意镜像里一个方法（含泛型实例化）的结构化体（C# `AnalyzeStructuredRecord`）。
    pub fn analyze_structured_record(
        &self,
        record: &ScriptMethodRecord,
        cancellation_token: &CancellationToken,
    ) -> PipelineResult<Option<StructuredStatement>> {
        self.check_disposed()?;
        throw_if_cancelled(cancellation_token)?;
        Ok(self
            .analyze_record(record, cancellation_token, true)?
            .unit
            .structured
            .map(|structured| *structured.body))
    }

    /// 已有语义 IR 的结构化面（C# `StructureSemanticRecord`）。
    pub fn structure_semantic_record(
        &self,
        record: &ScriptMethodRecord,
        semantic_method: &SemanticMethod,
        cancellation_token: &CancellationToken,
    ) -> PipelineResult<StructuredStatement> {
        self.check_disposed()?;
        self.attach_emit_hooks();
        throw_if_cancelled(cancellation_token)?;
        self.closures.enter_host(&record.name);
        let instance_scope = self
            .adapters
            .analyzing_instance(&record.class_arguments, &record.method_arguments);
        let cancellation_scope = self.enter_active_cancellation(cancellation_token);
        let result = self
            .pipeline
            .structure_semantic(semantic_method, cancellation_token);
        drop(instance_scope);
        drop(cancellation_scope);
        self.closures.exit_host();
        let structured = *result?.body;
        if let Ok(only) = std::env::var("IL2CPP_TRACE_STRUCTURED_METHOD") {
            let label = format!("{}::{}", record.method().declaring_type.name, record.name);
            if only
                .split(',')
                .any(|part| !part.is_empty() && label.contains(part))
            {
                eprintln!(
                    "[structured-dump {label}]\n{}",
                    khymics_passes::structuring::structured_dump::StructuredDump::render(&structured)
                );
            }
        }
        Ok(structured)
    }

    /// 任意镜像里一个方法（含泛型实例化）的语义 IR：反内联拿被调方法自己的体当模板。
    /// 只要语义 IR，不结构化。C# `AnalyzeSemanticRecord`。
    pub fn analyze_semantic_record(
        &self,
        record: &ScriptMethodRecord,
        cancellation_token: &CancellationToken,
    ) -> PipelineResult<Option<SemanticMethod>> {
        self.check_disposed()?;
        throw_if_cancelled(cancellation_token)?;
        Ok(self
            .analyze_record(record, cancellation_token, false)?
            .unit
            .semantic)
    }

    /// 访问器（可能在 UnityEngine.CoreModule 这类别的镜像里）的语义 IR。只用于核验
    /// `return this.f` 形状；找不到地址或不是方法起点时返回 `None`。
    /// C# `AnalyzeAccessorSemantic`（取消上抛面保留为 `Err`，提升器闭包收成 `None`）。
    fn analyze_accessor_semantic(
        &self,
        accessor: &MethodKey,
    ) -> PipelineResult<Option<SemanticMethod>> {
        let Some(token) = accessor.token else {
            return Ok(None);
        };
        let Some(record) = self
            .accessor_records
            .get(&(strip_dll(&accessor.declaring_type.assembly), token))
            .cloned()
        else {
            return Ok(None);
        };
        let Some(boundary) = self.boundary_at(record.address) else {
            return Ok(None);
        };
        if boundary.size() > MAX_ACCESSOR_BYTES {
            return Ok(None);
        }
        let body_cache = self.callees.body_cache();
        {
            let cache = lock(&body_cache);
            if let Some(cached) = cache.entries.get(&record.address) {
                return Ok(cached.clone());
            }
        }
        if accessor_lifting_contains(record.address)
            || self.nested_lift_depth() >= MAX_NESTED_LIFT_DEPTH
        {
            return Ok(None);
        }
        // 别的 worker 正在提升同一个访问器：等它落进共享缓存，别重复提升。
        let claimed = match super::callee_template_resolver::claim_lift(record.address) {
            Ok(()) => true,
            Err(entry) => {
                super::callee_template_resolver::wait_lift(
                    &entry,
                    super::callee_template_resolver::LIFT_WAIT,
                );
                let cache = lock(&body_cache);
                if let Some(cached) = cache.entries.get(&record.address) {
                    return Ok(cached.clone());
                }
                false
            }
        };
        let token_to_use = self.active_cancellation();
        throw_if_cancelled(&token_to_use)?;
        accessor_lifting_insert(record.address);
        let lift_started = std::time::Instant::now();
        let result = self.analyze_record(&record, &token_to_use, false);
        if {
            static TRACE_PERF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *TRACE_PERF.get_or_init(|| khymics_passes::cached_env!("IL2CPP_TRACE_PERF") == Some("1"))
        } {
            eprintln!(
                "[accessor-lift] 0x{:X} {} ({}ms)",
                record.address,
                record.name,
                lift_started.elapsed().as_millis()
            );
        }
        accessor_lifting_remove(record.address);
        let body = match result {
            Ok(result) => result.unit.semantic,
            Err(error) => {
                if claimed {
                    super::callee_template_resolver::finish_lift(record.address);
                }
                return Err(error);
            }
        };
        if let Some(semantic) = &body {
            let blocks = semantic.blocks.len();
            let mut cache = lock(&body_cache);
            if cache.entries.len() < MAX_SHARED_ACCESSOR_BODIES
                && cache.blocks + blocks <= 60_000
            {
                cache.entries.insert(record.address, Some(semantic.clone()));
                cache.blocks += blocks;
            }
        }
        if claimed {
            super::callee_template_resolver::finish_lift(record.address);
        }
        Ok(body)
    }

    /// 访问器的结构化体（C# `AnalyzeAccessorStructured`，提升缝的本体，见文件头 NOTE）。
    fn analyze_accessor_structured(
        &self,
        accessor: &MethodKey,
    ) -> PipelineResult<Option<StructuredMethod>> {
        let Some(token) = accessor.token else {
            return Ok(None);
        };
        let Some(record) = self
            .accessor_records
            .get(&(strip_dll(&accessor.declaring_type.assembly), token))
            .cloned()
        else {
            return Ok(None);
        };
        let Some(boundary) = self.boundary_at(record.address) else {
            return Ok(None);
        };
        if boundary.size() > MAX_ACCESSOR_BYTES {
            return Ok(None);
        }
        let Some(semantic) = self.analyze_accessor_semantic(accessor)? else {
            return Ok(None);
        };
        if accessor_lifting_contains(record.address)
            || self.nested_lift_depth() >= MAX_NESTED_LIFT_DEPTH
        {
            return Ok(None);
        }
        let token_to_use = self.active_cancellation();
        throw_if_cancelled(&token_to_use)?;
        accessor_lifting_insert(record.address);
        self.closures.enter_host(&record.name);
        let instance_scope = self
            .adapters
            .analyzing_instance(&record.class_arguments, &record.method_arguments);
        self.attach_emit_hooks();
        let result = self.pipeline.structure_semantic(&semantic, &token_to_use);
        drop(instance_scope);
        self.closures.exit_host();
        accessor_lifting_remove(record.address);
        Ok(Some(result?))
    }

    /// 发射层的静态查询钩子（继承链）是线程局部的：在哪个线程上分析、随后也在哪个线程上发射，
    /// 每次分析前装一次，保证发射时能查到本镜像的 metadata。C# `AttachEmitHooks`。
    pub fn attach_emit_hooks(&self) {
        let hooks = self.build_coercion_hooks();
        install_coercion_hooks(&hooks);
        install_names_hooks(&self.live);
        EMIT_HOOKS_OWNER.with(|cell| {
            *cell.borrow_mut() = lock(&self.self_weak).clone();
        });
    }

    /// 为并行导出工作线程绑定独立的发射钩子作用域，离开时自动还原。
    /// C# `EnterEmitHooksScope`（`IDisposable` → [`EmitHooksScope`] RAII 面）。
    pub fn enter_emit_hooks_scope(self: &Arc<Self>) -> EmitHooksScope {
        let prev_owner = EMIT_HOOKS_OWNER.with(|cell| cell.borrow().clone());
        let prev_arity = csharp_names::own_generic_arity();
        let prev_chain = csharp_names::own_arity_chain();
        let prev_anon = csharp_names::anonymous_type_properties();
        let coercion_scope =
            CSharpCoercion::enter_scope(clone_coercion_hooks(&self.build_coercion_hooks()));
        install_names_hooks(&self.live);
        EMIT_HOOKS_OWNER.with(|cell| {
            *cell.borrow_mut() = Some(Arc::downgrade(self));
        });
        EmitHooksScope {
            coercion_scope: Some(coercion_scope),
            prev_owner,
            prev_arity,
            prev_chain,
            prev_anon,
        }
    }

    /// C# `BuildCoercionHooks`（11 个钩子，缓存于会话；weak + disposed + Live() 面见
    /// [`CoercionLive`]）。`IsEnumType` 动态委托枚举表的注释逐字保留在实现里。
    pub fn build_coercion_hooks(&self) -> Arc<CSharpCoercionHooks> {
        if let Some(cached) = lock(&self.coercion_hooks).clone() {
            return cached;
        }
        let hooks = build_coercion_hooks_live(&self.live);
        let mut cache = lock(&self.coercion_hooks);
        if let Some(cached) = cache.clone() {
            return cached;
        }
        *cache = Some(hooks.clone());
        hooks
    }

    /// 单寄存器恒等空调用边的分类（C# `ClassifyEmptyRetCallee`，走会话缓存）。
    pub fn classify_empty_ret_callee(&self, address: u64) -> EmptyRetCallKind {
        classify_empty_ret_callee_free(
            &self.empty_ret_kinds,
            &self.script_targets,
            &self.methods_by_image_token,
            &self.adapters,
            address,
        )
    }

    /// 释放会话（C# `Dispose`）：解码器释放缝见文件头 NOTE；当前线程上的发射钩子
    /// 若是本会话装的则卸下；置 disposed 后钩子立即返回空/默认。
    pub fn dispose(&self) {
        if self.disposed.swap(true, Ordering::SeqCst) {
            return;
        }
        let is_owner = EMIT_HOOKS_OWNER
            .try_with(|cell| {
                cell.borrow()
                    .as_ref()
                    .and_then(|weak| weak.upgrade())
                    .is_some_and(|owner| Arc::as_ptr(&owner) == self as *const Self)
            })
            .unwrap_or(false);
        if is_owner {
            detach_emit_hooks();
        }
    }
}

impl Drop for NativeDecompilerSession {
    fn drop(&mut self) {
        self.dispose();
    }
}

/// C# `EmitHooksScope` 的 RAII 面：Drop 时先还 coercion 作用域，再还三个名字钩子与所有者槽。
pub struct EmitHooksScope {
    coercion_scope: Option<CoercionScopeRestore>,
    prev_owner: Option<Weak<NativeDecompilerSession>>,
    prev_arity: Option<khymics_emit::csharp_names::OwnGenericArityHook>,
    prev_chain: Option<khymics_emit::csharp_names::OwnArityChainHook>,
    prev_anon: Option<khymics_emit::csharp_names::AnonymousTypePropertiesHook>,
}

impl Drop for EmitHooksScope {
    fn drop(&mut self) {
        if let Some(scope) = self.coercion_scope.take() {
            drop(scope);
        }
        csharp_names::set_own_generic_arity(self.prev_arity.take());
        csharp_names::set_own_arity_chain(self.prev_chain.take());
        csharp_names::set_anonymous_type_properties(self.prev_anon.take());
        EMIT_HOOKS_OWNER.with(|cell| {
            *cell.borrow_mut() = self.prev_owner.take();
        });
    }
}

fn clone_coercion_hooks(hooks: &CSharpCoercionHooks) -> CSharpCoercionHooks {
    CSharpCoercionHooks {
        type_hierarchy: hooks.type_hierarchy.clone(),
        common_supertype: hooks.common_supertype.clone(),
        is_enum_type: hooks.is_enum_type.clone(),
        is_value_type: hooks.is_value_type.clone(),
        field_type: hooks.field_type.clone(),
        sole_field: hooks.sole_field.clone(),
        is_sole_field_public: hooks.is_sole_field_public.clone(),
        is_sole_field_writable: hooks.is_sole_field_writable.clone(),
        has_user_numeric_conversion: hooks.has_user_numeric_conversion.clone(),
        matching_union_field: hooks.matching_union_field.clone(),
        return_type: hooks.return_type.clone(),
    }
}

/// C# `BuildCoercionHooks` 本体（11 钩子逐项对应；`Live()` 经 [`CoercionLive`]）。
fn build_coercion_hooks_live(live: &Arc<CoercionLive>) -> Arc<CSharpCoercionHooks> {
    let for_hierarchy = live.clone();
    let for_supertype = live.clone();
    let for_is_enum = live.clone();
    let for_is_value = live.clone();
    let for_sole = live.clone();
    let for_public = live.clone();
    let for_writable = live.clone();
    let for_conversion = live.clone();
    let for_union = live.clone();
    let for_field_type = live.clone();
    let for_return_type = live.clone();
    Arc::new(CSharpCoercionHooks {
        type_hierarchy: Some(Arc::new(move |from: &TypeKey, to: &TypeKey| {
            for_hierarchy
                .adapters()
                .and_then(|adapters| adapters.is_assignable_to(from, to, None))
        })),
        common_supertype: Some(Arc::new(move |types: &[TypeKey]| {
            for_supertype
                .adapters()
                .and_then(|adapters| adapters.common_supertype(types, None))
        })),
        // 注意：BuildCoercionHooks 在构造期早于 _enumMembers 初始化就会被首次调用并缓存，
        // 必须始终动态委托给 Live()?._enumMembers，绝不能在构造当下把 null 锁死进缓存。
        is_enum_type: Some(Arc::new(move |key: &TypeKey| {
            for_is_enum
                .enum_members()
                .is_some_and(|enums| enums.is_enum(key))
        })),
        is_value_type: Some(Arc::new(move |key: &TypeKey| {
            for_is_value
                .adapters()
                .and_then(|adapters| adapters.is_value_type(key, None))
        })),
        field_type: Some(Arc::new(move |key: &FieldKey| {
            for_field_type.adapters().and_then(|adapters| {
                adapters
                    .find_instance_field_by_name(&key.declaring_type, &key.name, None)
                    .map(|binding| binding.ty)
                    .or_else(|| adapters.field_type_by_name(&key.declaring_type, &key.name))
            })
        })),
        sole_field: Some(Arc::new(move |key: &TypeKey| {
            let adapters = for_sole.adapters()?;
            // 枚举（value__）和基元（m_value）不是这种结构体：它们接到数值上是强转，字段名不能写进 C#。
            if adapters.is_value_type(key, None) != Some(true) || is_primitive_value_type(key) {
                return None;
            }
            let fields = adapters.complete_unboxed_instance_fields(key, None)?;
            let [(_, sole)] = fields.as_slice() else {
                return None;
            };
            if sole.key.name.as_ref() == "value__" {
                return None;
            }
            Some((sole.key.name.to_string(), sole.ty.clone()))
        })),
        is_sole_field_public: Some(Arc::new(move |owner: &TypeKey, field_name: &str| {
            // 0x0006 = FieldAttributes.Public（ECMA-335 II.23.1.5）
            for_public
                .adapters()
                .and_then(|adapters| adapters.field_access_mask(owner, field_name))
                == Some(6)
        })),
        is_sole_field_writable: Some(Arc::new(move |owner: &TypeKey, field_name: &str| {
            for_writable.adapters().is_some_and(|adapters| {
                adapters.field_access_mask(owner, field_name) == Some(6)
                    && adapters.is_init_only(&FieldKey::new(owner.clone(), field_name))
                        != Some(true)
            })
        })),
        has_user_numeric_conversion: Some(Arc::new(move |owner: &TypeKey| {
            for_conversion
                .adapters()
                .is_some_and(|adapters| adapters.has_any_user_conversion_operator(owner))
        })),
        matching_union_field: Some(Arc::new(
            move |owner: &TypeKey, source_type: &TypeConstraint| {
                let adapters = for_union.adapters()?;
                if adapters.is_value_type(owner, None) != Some(true)
                    || is_primitive_value_type(owner)
                {
                    return None;
                }
                let fields = adapters.complete_unboxed_instance_fields(owner, None)?;
                if fields.len() < 2 || fields.iter().any(|(offset, _)| *offset != 0) {
                    return None;
                }
                let wanted = CSharpTypeRenderer::render_name(source_type);
                let mut matched: Option<(String, TypeConstraint)> = None;
                for (_, field) in &fields {
                    if adapters.field_access_mask(owner, &field.key.name) != Some(6) {
                        continue;
                    }
                    // metadata 的 ELEMENT_TYPE_I (0x18 = IntPtr/nint) 与 ELEMENT_TYPE_U (0x19 = UIntPtr/nuint)
                    // 在 IR 中暂降为 64 位整数，按真实 C# 类型名区分为 "nint"/"nuint"，避免与 long/ulong 字段撞车（如 jvalue.j vs jvalue.l）。
                    let field_type_name =
                        match adapters.field_metadata_type_kind(owner, &field.key.name) {
                            Some(0x18) => "nint".to_string(),
                            Some(0x19) => "nuint".to_string(),
                            _ => CSharpTypeRenderer::render_name(&field.ty),
                        };
                    if field_type_name != wanted {
                        continue;
                    }
                    if matched.is_some() {
                        return None;
                    }
                    matched = Some((field.key.name.to_string(), field.ty.clone()));
                }
                matched
            },
        )),
        return_type: Some(Arc::new(move |key: &MethodKey| {
            for_return_type
                .adapters()
                .and_then(|adapters| {
                    <FactDbSemanticAdapters as khymics_passes::semantics::semantic_resolvers::IMethodReturnTypeLookup>::method_return_type(&adapters, key)
                })
        })),
    })
}

fn install_coercion_hooks(hooks: &CSharpCoercionHooks) {
    CSharpCoercion::set_type_hierarchy(hooks.type_hierarchy.clone());
    CSharpCoercion::set_common_supertype(hooks.common_supertype.clone());
    CSharpCoercion::set_is_enum_type(hooks.is_enum_type.clone());
    CSharpCoercion::set_is_value_type(hooks.is_value_type.clone());
    CSharpCoercion::set_sole_field(hooks.sole_field.clone());
    CSharpCoercion::set_is_sole_field_public(hooks.is_sole_field_public.clone());
    CSharpCoercion::set_is_sole_field_writable(hooks.is_sole_field_writable.clone());
    CSharpCoercion::set_has_user_numeric_conversion(hooks.has_user_numeric_conversion.clone());
    CSharpCoercion::set_matching_union_field(hooks.matching_union_field.clone());
    CSharpCoercion::set_field_type(hooks.field_type.clone());
    CSharpCoercion::set_return_type(hooks.return_type.clone());
}

fn install_names_hooks(live: &Arc<CoercionLive>) {
    let for_arity = live.clone();
    csharp_names::set_own_generic_arity(Some(Arc::new(move |full_name: &str| {
        for_arity
            .adapters()
            .and_then(|adapters| adapters.own_generic_arity(full_name))
    })));
    let for_chain = live.clone();
    csharp_names::set_own_arity_chain(Some(Arc::new(
        move |namespace: &str, name: &str, arity: i32| {
            for_chain
                .adapters()
                .and_then(|adapters| adapters.own_arity_chain(namespace, name, arity))
                .map(|chain| chain.to_vec())
        },
    )));
    let for_anonymous = live.clone();
    csharp_names::set_anonymous_type_properties(Some(Arc::new(
        move |key: &TypeKey, arity: i32| {
            for_anonymous
                .adapters()
                .and_then(|adapters| adapters.anonymous_type_properties(key, arity))
        },
    )));
}

/// 构造期装钩子（会话 Arc 尚不存在时）：与 `attach_emit_hooks` 同一安装面，
/// 所有者槽留空，会话建成后由 `attach_emit_hooks` 回填。
fn install_emit_hooks(live: &Arc<CoercionLive>) {
    let hooks = build_coercion_hooks_live(live);
    install_coercion_hooks(&hooks);
    install_names_hooks(live);
}

/// C# `DetachEmitHooks`。
fn detach_emit_hooks() {
    CSharpCoercion::set_type_hierarchy(None);
    CSharpCoercion::set_common_supertype(None);
    CSharpCoercion::set_is_enum_type(None);
    CSharpCoercion::set_is_value_type(None);
    CSharpCoercion::set_sole_field(None);
    CSharpCoercion::set_is_sole_field_public(None);
    CSharpCoercion::set_is_sole_field_writable(None);
    CSharpCoercion::set_has_user_numeric_conversion(None);
    CSharpCoercion::set_matching_union_field(None);
    CSharpCoercion::set_field_type(None);
    CSharpCoercion::set_return_type(None);
    csharp_names::set_own_generic_arity(None);
    csharp_names::set_own_arity_chain(None);
    csharp_names::set_anonymous_type_properties(None);
    EMIT_HOOKS_OWNER.with(|cell| *cell.borrow_mut() = None);
}

const LEAF_LOADS: &[&str] = &[
    "ldr", "ldrb", "ldrh", "ldrsb", "ldrsh", "ldrsw", "ldur", "ldurb", "ldurh", "ldursb", "ldursh",
    "ldursw", "ldp", "ldpsw",
];

const LEAF_ARITHMETIC: &[&str] = &[
    "mov", "movz", "movn", "movk", "add", "sub", "and", "orr", "eor", "eon", "orn", "bic", "lsl",
    "lsr", "asr", "ror", "ubfx", "sbfx", "ubfiz", "sbfiz", "bfi", "bfxil", "sxtb", "sxth", "sxtw",
    "uxtb", "uxth", "cmp", "cmn", "tst", "cset", "csetm", "csel", "csinc", "csinv", "csneg",
    "cinc", "cneg", "neg", "mvn", "mul", "madd", "msub", "fmov", "fcvt", "fcvtzs", "fcvtzu",
    "scvtf", "ucvtf", "fadd", "fsub", "fmul", "fneg", "fabs", "fcmp", "fcsel", "nop",
];

/// 读指令访问的字节数（AArch64：b/h/sw 后缀定宽，其余按目标寄存器宽度；ldp 两倍）。
/// C# `LoadWidth`。
fn load_width(
    mnemonic: &str,
    operands: &[khymics_frontend::disasm::instruction_model::Operand],
) -> i32 {
    let register = operands
        .iter()
        .find_map(|operand| operand.register.as_ref());
    let register_bytes = register
        .filter(|reg| reg.width > 0)
        .map(|reg| reg.width / 8)
        .unwrap_or(8);
    match mnemonic {
        "ldrb" | "ldrsb" | "ldurb" | "ldursb" => 1,
        "ldrh" | "ldrsh" | "ldurh" | "ldursh" => 2,
        "ldrsw" | "ldursw" => 4,
        "ldpsw" => 8,
        "ldp" => 2 * register_bytes,
        _ => register_bytes,
    }
}

fn classify_empty_ret_callee_free(
    cache: &Arc<Mutex<HashMap<u64, EmptyRetCallKind>>>,
    script_targets: &HashMap<u64, Arc<[(Arc<str>, u32)]>>,
    methods_by_image_token: &HashMap<(String, u32), MethodDefinition>,
    adapters: &FactDbSemanticAdapters,
    address: u64,
) -> EmptyRetCallKind {
    if let Some(&known) = lock(cache).get(&address) {
        return known;
    }
    let kind =
        classify_empty_ret_uncached_free(script_targets, methods_by_image_token, adapters, address);
    lock(cache).insert(address, kind);
    kind
}

fn classify_empty_ret_uncached_free(
    script_targets: &HashMap<u64, Arc<[(Arc<str>, u32)]>>,
    methods_by_image_token: &HashMap<(String, u32), MethodDefinition>,
    adapters: &FactDbSemanticAdapters,
    address: u64,
) -> EmptyRetCallKind {
    // 仅当镜像中该单条 ret 地址唯一对应一个非 void 的静态值类型转换/工厂方法
    // （例如 SceneHandle.op_Implicit(SceneHandle) -> int、TimeSpan.FromTicks(long) -> TimeSpan），
    // 才保留单寄存器恒等调用边。排除实例方法（如 System.String.Clone()，链接器 ICF 常与 C++ 运行时 ret 桩同址）。
    let Some(targets) = script_targets.get(&address) else {
        return EmptyRetCallKind::Void;
    };
    if targets.len() != 1 {
        return EmptyRetCallKind::Void;
    }
    let Some(method) = methods_by_image_token.get(&(targets[0].0.to_string(), targets[0].1)) else {
        return EmptyRetCallKind::Void;
    };
    if method.generic_arity > 0
        || method.is_static != Some(true)
        || method.return_type_index.is_none()
        || method.parameter_type_indices.len() != 1
    {
        return EmptyRetCallKind::Void;
    }
    let return_index = method.return_type_index.expect("checked above");
    let return_type = adapters.type_from_index(return_index, EvidenceSet::empty());
    if is_void_or_unknown(&return_type) {
        return EmptyRetCallKind::Void;
    }
    let arg_type = adapters.type_from_index(method.parameter_type_indices[0], EvidenceSet::empty());
    let involves_custom_value = matches!(
        (&return_type, &arg_type),
        (TypeConstraint::ManagedValue { ty: ret_val, .. }, _)
            if !is_primitive_value_type(ret_val)
    ) || matches!(
        &arg_type,
        TypeConstraint::ManagedValue { ty: arg_val, .. }
        if !is_primitive_value_type(arg_val)
    );
    if !involves_custom_value {
        return EmptyRetCallKind::Void;
    }
    let ret_class = single_register_empty_ret_class_free(adapters, &return_type);
    let arg_class = single_register_empty_ret_class_free(adapters, &arg_type);
    if ret_class != EmptyRetCallKind::Void && ret_class == arg_class {
        ret_class
    } else {
        EmptyRetCallKind::Void
    }
}

fn is_void_or_unknown(ty: &TypeConstraint) -> bool {
    match ty {
        TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. } => true,
        TypeConstraint::ManagedValue { ty: key, .. } => {
            key.namespace.as_ref() == "System" && key.name.as_ref() == "Void"
        }
        _ => false,
    }
}

fn single_register_empty_ret_class_free(
    adapters: &FactDbSemanticAdapters,
    ty: &TypeConstraint,
) -> EmptyRetCallKind {
    match ty {
        TypeConstraint::Float { width, .. } if *width == 32 || *width == 64 => {
            EmptyRetCallKind::IdentityFp
        }
        TypeConstraint::Integer { width, .. } if *width <= 64 => EmptyRetCallKind::IdentityGp,
        TypeConstraint::Enum { .. }
        | TypeConstraint::ManagedReference { .. }
        | TypeConstraint::NativePointer { .. } => EmptyRetCallKind::IdentityGp,
        TypeConstraint::ManagedValue { ty: value_key, .. } => {
            match adapters.unboxed_instance_size(value_key, None) {
                Some(size) if (1..=8).contains(&size) => {}
                _ => return EmptyRetCallKind::Void,
            }
            if let Some(fields) = adapters.value_type_instance_fields(value_key, None)
                && !fields.is_empty()
                && fields
                    .iter()
                    .all(|field| matches!(field.ty, TypeConstraint::Float { .. }))
            {
                return if fields.len() == 1 {
                    EmptyRetCallKind::IdentityFp
                } else {
                    EmptyRetCallKind::Void
                };
            }
            EmptyRetCallKind::IdentityGp
        }
        _ => EmptyRetCallKind::Void,
    }
}

impl NativeDecompilerSessionSeam for NativeDecompilerSession {
    fn methods_shared(&self) -> Arc<[ScriptMethodRecord]> {
        self.methods_shared()
    }

    fn enclosing_type_of_method_at(&self, address: u64) -> Option<TypeKey> {
        if self.disposed.load(Ordering::SeqCst) {
            return None;
        }
        self.adapters.enclosing_type_of_method_at(address)
    }

    fn analyze_semantic(
        &self,
        address: u64,
        cancellation_token: &CancellationToken,
    ) -> PipelineResult<Option<SemanticMethod>> {
        self.analyze_semantic(address, cancellation_token)
    }

    fn analyze_native_function(
        &self,
        address: u64,
        return_type: Option<&TypeConstraint>,
        cancellation_token: &CancellationToken,
    ) -> PipelineResult<Option<SemanticMethod>> {
        self.analyze_native_function(address, return_type, cancellation_token)
    }

    fn analyze_native_float_lanes(
        &self,
        address: u64,
        lane_count: i32,
        cancellation_token: &CancellationToken,
    ) -> PipelineResult<Option<SemanticMethod>> {
        self.analyze_native_float_lanes(address, lane_count, cancellation_token)
    }

    fn active_cancellation(&self) -> CancellationToken {
        self.active_cancellation()
    }
}

impl CalleeTemplateSession for NativeDecompilerSession {
    fn is_arm64(&self) -> bool {
        self.image.machine == ElfMachine::AArch64
    }

    fn try_read_code(&self, address: u64) -> Option<u32> {
        self.try_read_code(address)
    }

    fn nested_lift_depth(&self) -> i32 {
        self.nested_lift_depth()
    }

    fn analyze_semantic_record(&self, record: &ScriptMethodRecord) -> Option<SemanticMethod> {
        if self.disposed.load(Ordering::SeqCst) {
            return None;
        }
        let token = self.active_cancellation();
        self.analyze_semantic_record(record, &token).ok().flatten()
    }

    fn structure_semantic_record(
        &self,
        record: &ScriptMethodRecord,
        semantic: &SemanticMethod,
    ) -> Option<StructuredStatement> {
        if self.disposed.load(Ordering::SeqCst) {
            return None;
        }
        let token = self.active_cancellation();
        self.structure_semantic_record(record, semantic, &token)
            .ok()
    }

    fn is_leaf_reader(&self, address: u64) -> Option<(bool, Vec<(i64, i32)>)> {
        self.is_leaf_reader(address)
    }

    fn snapshot_jump_tables(&self, addresses: &[u64]) -> Vec<ResolvedJumpTable> {
        addresses
            .iter()
            .filter_map(|address| self.jump_tables.try_get(*address))
            .collect()
    }

    fn register_jump_tables(&self, tables: &[ResolvedJumpTable]) {
        for table in tables {
            self.jump_tables.add(table.clone());
        }
    }
}

struct LoadHelperBindingsArgs<'a> {
    elf_path: &'a str,
    metadata_path: &'a str,
    script_json_path: &'a str,
    source_profile_path: Option<&'a str>,
    code_registration_address: Option<u64>,
    metadata_registration_address: Option<u64>,
    runtime_fact_evidence_path: Option<&'a str>,
    image_name: &'a str,
    image: &'a Arc<ElfImage>,
    metadata: &'a Arc<GlobalMetadata>,
    facts: &'a mut FactDb,
    script_methods: &'a [ScriptMethodRecord],
    script_strings: &'a [ScriptStringRecord],
    codec: &'a dyn IMetadataCodec,
    runtime_helper_loader: Option<&'a RuntimeHelperBindingsLoader>,
}

/// C# `LoadHelperBindings`（静态三出参收为 [`LoadHelperBindingsResult`]）。
fn load_helper_bindings(
    args: LoadHelperBindingsArgs<'_>,
) -> PipelineResult<LoadHelperBindingsResult> {
    khymics_frontend::disasm::call_abi::set_current_target_abi(&target_abi_for_machine(
        args.image,
    ));
    let explicit_auto = args
        .source_profile_path
        .is_some_and(|path| path.eq_ignore_ascii_case("auto"));
    let any_profile_input = args
        .source_profile_path
        .is_some_and(|path| !path.trim().is_empty())
        || args.code_registration_address.is_some()
        || args.metadata_registration_address.is_some()
        || args
            .runtime_fact_evidence_path
            .is_some_and(|path| !path.trim().is_empty());
    if !any_profile_input {
        return Ok(LoadHelperBindingsResult {
            bindings: HelperAddressBindingTable::default(),
            runtime_layout: None,
            active_profile: None,
            active_profile_path: None,
        });
    }
    if args.code_registration_address.is_some() != args.metadata_registration_address.is_some() {
        return Err(PipelineError::failed(
            "ArgumentException",
            "两个 registration 地址必须同时显式提供或同时省略。",
        ));
    }

    let (mut profile, mut profile_path) = if explicit_auto
        || args
            .source_profile_path
            .is_none_or(|path| path.trim().is_empty())
    {
        let starts: Vec<u64> = args
            .script_methods
            .iter()
            .map(|record| record.address)
            .collect();
        let auto = SourceProfileCatalog::select_best(
            args.image,
            args.metadata,
            args.facts.types().len() as i32,
            image_count(args.metadata),
            Some(&starts),
            None,
        );
        match auto {
            None => {
                if !explicit_auto {
                    return Err(PipelineError::failed(
                        "ArgumentException",
                        "必须提供 source profile 或在默认画像目录中放置 *.profile.json。",
                    ));
                }
                args.facts.diagnostics().info(
                    "PROFILE_AUTO",
                    "未找到默认 source profile 目录，将以无画像模式继续。",
                    None,
                );
                return Ok(LoadHelperBindingsResult {
                    bindings: HelperAddressBindingTable::default(),
                    runtime_layout: None,
                    active_profile: None,
                    active_profile_path: None,
                });
            }
            Some(selection) => {
                args.facts
                    .diagnostics()
                    .info("PROFILE_AUTO", selection.summary.as_str(), None);
                eprintln!("[profile] {}", selection.summary);
                (selection.profile, selection.path)
            }
        }
    } else {
        let source_path = args.source_profile_path.expect("checked above");
        let text = std::fs::read_to_string(source_path)
            .map_err(|error| invalid_data(error.to_string()))?;
        let bundle: SourceProfileBundle = SourceProfileJson::deserialize(&text)
            .map_err(|error| invalid_data(error.to_string()))?;
        if bundle.schema != schemas::BUNDLE
            || !SourceProfileJson::with_content_hash(&bundle)
                .content_hash
                .eq_ignore_ascii_case(&bundle.content_hash)
        {
            return Err(invalid_data("source profile schema 或内容哈希无效。"));
        }
        (bundle, std::path::PathBuf::from(source_path))
    };

    // 画像对不对，问目标自己：Il2CppClass 偏移（cctor / interface_offsets_count / typeHierarchyDepth）与画像不符时，
    // 改用同目录里同一 metadata 版本、偏移全部吻合的那份。
    if !args.script_methods.is_empty() && !env_is("IL2CPP_KEEP_PROFILE", "1") {
        let mut starts: Vec<u64> = args
            .script_methods
            .iter()
            .map(|record| record.address)
            .filter(|address| *address != 0)
            .collect();
        starts.sort_unstable();
        starts.dedup();
        let observed = ProfileFingerprint::observed_class_init_offset(args.image, &starts);
        let observed_iface =
            ProfileFingerprint::observed_interface_offsets_count(args.image, &starts);
        let observed_depth = ProfileFingerprint::observed_type_hierarchy_depth(args.image, &starts);
        let (reconciled_profile, reconciled_path, note) = ProfileFingerprint::reconcile(
            &profile,
            &profile_path,
            observed,
            Some(args.metadata.version()),
            observed_iface,
            observed_depth,
            None,
            args.image.pointer_size() as u64,
        );
        if let Some(note) = &note {
            args.facts
                .diagnostics()
                .warn("PROFILE_FINGERPRINT", note.as_str(), None);
            eprintln!("[profile] {note}");
        }
        profile = reconciled_profile;
        profile_path = reconciled_path;
    }

    let active_profile = profile.clone();
    let active_profile_path = profile_path.to_string_lossy().into_owned();
    let exact_source = profile.metadata_version == args.metadata.version();
    let profile = PortableRegistrationLayout::attach_with_pointer_size(
        &profile,
        args.image.pointer_size() as u64,
    );
    // 运行时结构（Il2CppClass / MethodInfo）跟的是源码画像，不是 metadata 文件版本。
    // metadata 29 与 31 可以共用同一份 2022.3 头文件布局。helper 由 catalog 授权
    // 的操作 + dynsym C API 绑定，不再要求 metadata 版本数字相等。
    let mut runtime_layout = Il2CppRuntimeLayout::from_profile(Some(&profile));
    if let Some(layout) = &mut runtime_layout {
        layout.pointer_size = args.image.pointer_size() as i64;
    }

    let bindings = match bind_registration_and_helpers(BindRegistrationArgs {
        elf_path: args.elf_path,
        metadata_path: args.metadata_path,
        script_json_path: args.script_json_path,
        source_profile_path: Some(&active_profile_path),
        code_registration_address: args.code_registration_address,
        metadata_registration_address: args.metadata_registration_address,
        runtime_fact_evidence_path: args.runtime_fact_evidence_path,
        image_name: args.image_name,
        image: args.image,
        metadata: args.metadata,
        facts: &mut *args.facts,
        script_methods: args.script_methods,
        script_strings: args.script_strings,
        codec: args.codec,
        profile: &profile,
        exact_source,
        runtime_helper_loader: args.runtime_helper_loader,
    }) {
        Ok(bindings) => bindings,
        Err(error) => {
            args.facts
                .diagnostics()
                .warn("REGISTRATION_BIND", error.to_string(), None);
            HelperSymbolBinder::bind(args.image, &profile)
        }
    };

    Ok(LoadHelperBindingsResult {
        bindings,
        runtime_layout,
        active_profile: Some(active_profile),
        active_profile_path: Some(active_profile_path),
    })
}

struct BindRegistrationArgs<'a> {
    elf_path: &'a str,
    metadata_path: &'a str,
    script_json_path: &'a str,
    source_profile_path: Option<&'a str>,
    code_registration_address: Option<u64>,
    metadata_registration_address: Option<u64>,
    runtime_fact_evidence_path: Option<&'a str>,
    image_name: &'a str,
    image: &'a Arc<ElfImage>,
    metadata: &'a Arc<GlobalMetadata>,
    facts: &'a mut FactDb,
    script_methods: &'a [ScriptMethodRecord],
    script_strings: &'a [ScriptStringRecord],
    codec: &'a dyn IMetadataCodec,
    profile: &'a SourceProfileBundle,
    exact_source: bool,
    runtime_helper_loader: Option<&'a RuntimeHelperBindingsLoader>,
}

/// C# `BindRegistrationAndHelpers`。
fn bind_registration_and_helpers(
    args: BindRegistrationArgs<'_>,
) -> Result<HelperAddressBindingTable, BinaryImageError> {
    let wanted_confidence = if args.exact_source {
        EvidenceConfidence::Fact
    } else {
        EvidenceConfidence::Candidate
    };
    let mut reader = RegistrationReader::new(args.image, args.profile, wanted_confidence);
    let (mut code, mut registration) = if let (Some(code_address), Some(metadata_address)) = (
        args.code_registration_address,
        args.metadata_registration_address,
    ) {
        (
            reader.read_code_registration(code_address)?,
            reader.read_metadata_registration(metadata_address)?,
        )
    } else {
        let discovered = RegistrationDiscovery::discover_with_confidence(
            args.image,
            args.profile,
            args.facts.types().len() as i32,
            wanted_confidence,
        )?;
        (discovered.code, discovered.metadata)
    };
    let mut failures: Vec<String> = Vec::new();
    let graph_valid =
        reader.validate_pointer_graph(&code.value, &registration.value, &mut failures);
    if !graph_valid {
        return Err(BinaryImageError::invalid_data(format!(
            "source profile 未通过目标 registration 验收：{}",
            failures.join("; ")
        )));
    }

    // 先验来自哪个 Unity 版本只决定“怎么找到候选”；能不能当事实用，由目标自身的
    // 不变量说了算。全部成立就换成纯目标侧证据升格，否则保持 Candidate。
    let acceptance = TargetRegistrationAcceptance::evaluate(
        args.metadata,
        &code.value,
        &registration.value,
        graph_valid,
        args.facts.types().len() as i32,
        image_count(args.metadata),
    );
    let prior = format!(
        "{}/md{}",
        args.profile.unity_version, args.profile.metadata_version
    );
    code = TargetRegistrationAcceptance::promote(&code, &acceptance, &prior);
    registration = TargetRegistrationAcceptance::promote(&registration, &acceptance, &prior);
    if code.confidence != wanted_confidence {
        reader = RegistrationReader::new(args.image, args.profile, code.confidence);
    }

    args.facts.set_code_registration(code.clone());
    args.facts.set_metadata_registration(registration.clone());
    let facts = args.facts;
    try_bind(facts, "REGISTRATION_METHODS", |facts| {
        let read_code_gen_module = |address: u64| reader.read_code_gen_module(address);
        let method_bindings = if !args.script_methods.is_empty() {
            RegistrationMethodBinder::bind(
                args.image,
                &read_code_gen_module,
                &code,
                facts,
                args.script_methods,
            )
        } else {
            RegistrationMethodBinder::bind_from_metadata(
                args.image,
                &read_code_gen_module,
                &code,
                facts,
            )
        };
        if method_bindings.modules_exactly_matched <= 0
            || method_bindings.methods_bound <= 0
            || !method_bindings.contains_module(args.image_name)
        {
            let kind = if !args.script_methods.is_empty() {
                " script "
            } else {
                " metadata "
            };
            let matched_diag = method_bindings
                .diagnostics
                .iter()
                .filter(|item| item.starts_with(args.image_name))
                .cloned()
                .collect::<Vec<_>>()
                .join(" ");
            facts.diagnostics().warn(
                "REGISTRATION_METHODS",
                format!(
                    "{} 的 CodeGenModule 与{kind}方法未完全对齐；已读 {} 个模块、绑定 {} 个指针。{}",
                    args.image_name,
                    method_bindings.modules_read,
                    method_bindings.methods_bound,
                    matched_diag,
                ),
                None,
            );
        }
        Ok(())
    });
    try_bind(facts, "REGISTRATION_FIELD_OFFSETS", |facts| {
        RegistrationMethodBinder::bind_field_offsets(args.image, &registration, facts).map(|_| ())
    });
    try_bind(facts, "REGISTRATION_TYPE_SIZES", |facts| {
        RegistrationMethodBinder::bind_type_definition_sizes(args.image, &registration, facts)
            .map(|_| ())
    });
    try_bind(facts, "REGISTRATION_USAGE", |facts| {
        RegistrationMetadataUsageBinder::bind(args.image, args.metadata, &registration, facts)
            .map(|_| ())
    });
    let string_records: Vec<(u64, String)> = args
        .script_strings
        .iter()
        .map(|item| (item.address, item.value.clone()))
        .collect();
    try_bind(facts, "REGISTRATION_STRINGS", |facts| {
        RegistrationMetadataUsageBinder::bind_string_literals(
            args.image,
            args.metadata,
            &registration,
            facts,
            &string_records,
        )
        .map(|_| ())
    });
    try_bind(facts, "METADATA_USAGE_SLOTS", |facts| {
        MetadataUsageSlotScanner::bind(
            args.image,
            args.metadata,
            &registration,
            facts,
            Some(args.codec),
            Some(
                CompiledLayoutLookup::size_of(Some(&args.profile.compiled_layouts), "Il2CppFieldRef")
                    .unwrap_or(
                        khymics_frontend::metadata::metadata_usage_slot_scanner::MetadataUsageSlotScanner::IL2CPP_FIELD_REF_ENTRY_SIZE,
                    ),
            ),
        )
        .map(|_| ())
    });
    try_bind(facts, "METHOD_SPEC", |facts| {
        MethodSpecBinder::bind(args.image, &registration, facts, Some(args.metadata));
        Ok(())
    });
    try_bind(facts, "TYPE_MODEL", |facts| {
        TypeModelBinder::bind(args.image, &registration, facts).map(|_| ())
    });
    try_bind(facts, "GENERIC_INST", |facts| {
        GenericInstBinder::bind(args.image, &registration, facts);
        Ok(())
    });
    try_bind(facts, "INSTANCE_FIELD_LAYOUT", |facts| {
        let attributes = metadata_member_reader::try_read(args.metadata)
            .map(|member_model| CustomAttributeCatalog::read(args.metadata, &member_model, None));
        InstanceFieldLayoutBinder::bind(
            facts,
            args.image.pointer_size(),
            args.image.pointer_size() * 2,
            attributes.as_deref(),
        );
        Ok(())
    });
    try_bind(facts, "RGCTX", |facts| {
        RgctxBinder::bind(args.image, facts, Some(args.profile), Some(args.metadata));
        Ok(())
    });
    let mut configuration = BenchmarkGameConfiguration::new(
        "native",
        args.elf_path,
        args.metadata_path,
        args.script_json_path,
        "",
    );
    configuration.source_profile_path = args.source_profile_path.map(str::to_string);
    configuration.code_registration_address = args.code_registration_address;
    configuration.metadata_registration_address = args.metadata_registration_address;
    configuration.runtime_fact_evidence_path = args.runtime_fact_evidence_path.map(str::to_string);
    let symbols = HelperSymbolBinder::bind(args.image, args.profile);
    let runtime_evidence_blank = args
        .runtime_fact_evidence_path
        .is_none_or(|path| path.trim().is_empty());
    if !args.exact_source && !runtime_evidence_blank {
        facts.diagnostics().warn(
            "HELPER_RUNTIME_FACTS",
            "目标派生 registration 已通过，但 metadata 版本不精确；忽略 runtime-facts 文件。",
            None,
        );
        return Ok(symbols);
    }
    if runtime_evidence_blank {
        return Ok(symbols);
    }
    match args.runtime_helper_loader {
        Some(loader) => {
            let loaded = loader(&configuration, args.profile, args.image)
                .map_err(BinaryImageError::invalid_data)?;
            Ok(merge_helper_bindings(&loaded, &symbols))
        }
        None => {
            // NOTE(port)：缝未注入（见文件头）。C# 此处为
            // `MergeHelperBindings(LoadRuntimeHelperBindings(...), symbols)`；
            // 无缝时显式诊断并回退符号表，不静默吞文件。
            facts.diagnostics().warn(
                "HELPER_RUNTIME_FACTS",
                "已提供 runtime-facts 文件，但 LoadRuntimeHelperBindings 缝未注入；仅保留符号绑定。",
                None,
            );
            Ok(symbols)
        }
    }
}

/// C# `TryBind`：绑定失败只记诊断（Rust 面收口为 `BinaryImageError`）。
fn try_bind<F>(facts: &mut FactDb, code: &str, action: F)
where
    F: FnOnce(&mut FactDb) -> Result<(), BinaryImageError>,
{
    let started = std::time::Instant::now();
    let result = action(facts);
    if khymics_passes::cached_env!("IL2CPP_TRACE_PERF") == Some("1") {
        eprintln!(
            "[helper.binder] {:<28} {}ms",
            code,
            started.elapsed().as_millis()
        );
    }
    if let Err(error) = result {
        facts.diagnostics().warn(code, error.to_string(), None);
    }
}

fn image_count(metadata: &GlobalMetadata) -> i32 {
    metadata_member_reader::try_read(metadata)
        .map(|members| members.images.len() as i32)
        .unwrap_or(0)
}

/// C# `MergeHelperBindings`（与 runner 同口径的本地面）。
fn merge_helper_bindings(
    left: &HelperAddressBindingTable,
    right: &HelperAddressBindingTable,
) -> HelperAddressBindingTable {
    let mut merged = Vec::new();
    let mut seen: HashSet<u64> = HashSet::new();
    for address in left.addresses().chain(right.addresses()) {
        if !seen.insert(address) {
            continue;
        }
        merged.extend(left.get_bindings(address).iter().cloned());
        merged.extend(right.get_bindings(address).iter().cloned());
    }
    HelperAddressBindingTable::new(merged)
}

/// typedef 下标 → 它在 `interfaces` 表里那一段（Il2CppType 下标）。C# `DeclaredInterfaceTypes`。
fn declared_interface_types(members: &MetadataMemberModel, type_definition_index: i32) -> Vec<i32> {
    let Some(ty) = members.type_at(type_definition_index) else {
        return Vec::new();
    };
    let range = ty.interfaces;
    let start = range.start.max(0);
    let end = range
        .end()
        .unwrap_or(range.start)
        .min(members.interface_type_indices.len() as i32);
    let mut result = Vec::new();
    let mut slot = start;
    while slot < end {
        result.push(members.interface_type_indices[slot as usize]);
        slot += 1;
    }
    result
}

/// The annotated dump records and the full synthesized instance catalog, from
/// one synthesis (annotation and new-entry discovery used to synthesize
/// separately).
fn annotate_and_synthesize_generic_instances(
    metadata: &Arc<GlobalMetadata>,
    facts: &FactDb,
    image: &ElfImage,
    records: &[ScriptMethodRecord],
) -> Option<(Vec<ScriptMethodRecord>, Vec<ScriptMethodRecord>)> {
    let types = facts
        .metadata_registration()
        .and_then(|registration| registration.value.types)
        .filter(|table| table.count > 0)?;
    let model = metadata_member_reader::try_read(metadata)?;
    let graph = Il2CppTypeGraph::new(image, types, model.types.len() as i32);
    let naming = MetadataTypeNaming::new(&model, Some(&graph));
    let synthesized = GenericMethodPointerCatalog::synthesize(
        image,
        facts,
        &naming,
        &HashSet::new(),
        Some(metadata),
    );
    let annotated =
        GenericMethodPointerCatalog::annotate_with_catalog(records.to_vec(), synthesized.clone());
    Some((annotated, synthesized))
}

/// C# `TryCreateMetadataTables`。
fn try_create_metadata_tables(
    metadata: &Arc<GlobalMetadata>,
    facts: &FactDb,
    image: &Arc<ElfImage>,
    timer: &mut PhaseTimer,
) -> MetadataTables {
    let Some(model) = metadata_member_reader::try_read(metadata) else {
        return MetadataTables::empty();
    };
    timer.mark("  metadata_member_reader");
    let graph = facts
        .metadata_registration()
        .and_then(|registration| registration.value.types)
        .filter(|table| table.count > 0)
        .map(|types| Il2CppTypeGraph::new(image, types, model.types.len() as i32));
    let naming = MetadataTypeNaming::new(&model, graph.as_ref());
    // NOTE(port)：graph 面存不住（见文件头），catalog 取无 graph 的缓存版；
    // naming 的捕获式消费方（enums/defaults/usings）全部在构造时物化答案。
    let attributes = CustomAttributeCatalog::read(metadata, &model, None);
    timer.mark("  custom_attribute_catalog");
    let flags: HashSet<i32> = attributes.get_flags_enums().into_iter().collect();
    let enums: Arc<dyn IEnumMemberNamer> = Arc::new(EnumMemberNamer::from_metadata(
        &model,
        &naming,
        Some(&flags),
    ));
    timer.mark("  enum_member_namer");
    let parameter_adapter = ParameterAttributeCatalogAdapter {
        catalog: attributes.clone(),
    };
    let defaults: Arc<dyn IParameterDefaultLookup> = Arc::new(
        ParameterDefaultLookup::from_metadata(&model, &naming, Some(&parameter_adapter)),
    );
    timer.mark("  parameter_default_lookup");
    let usings = Arc::new(CSharpShellUsings::new(model.clone(), Some(&naming)));
    timer.mark("  shell_usings");
    MetadataTables {
        enums: Some(enums),
        defaults: Some(defaults),
        usings: Some(usings),
        members: Some(Arc::new(model)),
        attributes: Some(attributes),
    }
}

fn build_instance_arguments(
    facts: &FactDb,
    all_methods: &[ScriptMethodRecord],
) -> HashMap<u64, (Arc<[i32]>, Arc<[i32]>)> {
    let mut by_address: IndexMap<u64, Vec<&ScriptMethodRecord>> = IndexMap::new();
    for record in all_methods
        .iter()
        .filter(|record| !record.class_arguments.is_empty() || !record.method_arguments.is_empty())
    {
        by_address.entry(record.address).or_default().push(record);
    }
    let mut result: HashMap<u64, (Arc<[i32]>, Arc<[i32]>)> = HashMap::new();
    for (address, group) in by_address {
        let mut distinct: HashSet<(String, String)> = HashSet::new();
        for record in &group {
            let class_key = record
                .class_arguments
                .iter()
                .map(|value| value.to_string())
                .collect::<Vec<_>>()
                .join(",");
            let method_key = record
                .method_arguments
                .iter()
                .map(|value| value.to_string())
                .collect::<Vec<_>>()
                .join(",");
            distinct.insert((class_key, method_key));
        }
        if distinct.len() != 1 {
            continue;
        }
        let first = group[0];
        if has_value_specialized_argument(facts, &first.class_arguments, &first.method_arguments) {
            result.insert(
                address,
                (
                    Arc::from(first.class_arguments.as_slice()),
                    Arc::from(first.method_arguments.as_slice()),
                ),
            );
        }
    }
    result
}

fn has_value_specialized_argument(
    facts: &FactDb,
    class_arguments: &[i32],
    method_arguments: &[i32],
) -> bool {
    let mut any_value = false;
    for &type_index in class_arguments.iter().chain(method_arguments.iter()) {
        let Some(model_fact) = facts.type_models().get(&type_index) else {
            return false;
        };
        if !model_fact.can_rewrite() {
            return false;
        }
        let model = &model_fact.value;
        if matches!(model.kind, 0x13 | 0x1E) {
            return false;
        }
        let def_index = if model.kind == 0x15 {
            model
                .generic_definition_index
                .or(model.type_definition_index)
        } else {
            model.type_definition_index
        };
        if let Some(def) = def_index
            && let Some(type_fact) = facts.types().get(&def)
        {
            let type_value = &type_fact.value;
            if matches!(
                type_value.name.as_str(),
                fully_shared_generic_abi::ANY_TYPE_NAME
                    | fully_shared_generic_abi::STRUCT_TYPE_NAME
                    | fully_shared_generic_abi::ANY_TYPEDEF_NAME
            ) {
                return false;
            }
            let parent_is_system_value_or_enum =
                type_value.parent_type_index.is_some_and(|parent| {
                    facts.types().get(&parent).is_some_and(|parent_fact| {
                        parent_fact.value.namespace == "System"
                            && matches!(parent_fact.value.name.as_str(), "ValueType" | "Enum")
                    })
                });
            if type_value.is_value_type_flag == Some(true) || parent_is_system_value_or_enum {
                any_value = true;
            }
        } else if matches!(model.kind, 0x02..=0x0D | 0x16 | 0x18 | 0x19) {
            any_value = true;
        }
    }
    any_value
}

fn build_script_targets(
    all_methods: &[ScriptMethodRecord],
) -> Arc<HashMap<u64, Arc<[(Arc<str>, u32)]>>> {
    let mut grouped: IndexMap<u64, Vec<(Arc<str>, u32)>> = IndexMap::new();
    for record in all_methods {
        let targets = grouped.entry(record.address).or_default();
        if let Some(token) = record.token
            && token != 0
        {
            targets.push((Arc::from(record.image_name.as_str()), token));
        }
    }
    Arc::new(
        grouped
            .into_iter()
            .map(|(address, targets)| (address, Arc::from(targets)))
            .collect(),
    )
}

fn build_methods_by_image_token(facts: &FactDb) -> HashMap<(String, u32), MethodDefinition> {
    let mut map: HashMap<(String, u32), MethodDefinition> = HashMap::new();
    for type_fact in facts.types().values() {
        let ty = &type_fact.value;
        let start = ty.methods.start.max(0);
        let end = ty
            .methods
            .end()
            .unwrap_or(ty.methods.start)
            .min(facts.methods().len() as i32);
        let mut index = start;
        while index < end {
            if let Some(method_fact) = facts.methods().get(&index)
                && let Some(token) = method_fact.value.token
                && token != 0
            {
                map.entry((ty.assembly_name.clone(), token))
                    .or_insert_with(|| method_fact.value.clone());
            }
            index += 1;
        }
    }
    map
}

fn build_image_method_maps(
    all_methods: &[ScriptMethodRecord],
    synthesized_records: &[ScriptMethodRecord],
    valid_starts: &HashSet<u64>,
    image_name: &str,
) -> (
    HashMap<u64, ScriptMethodRecord>,
    HashMap<u32, ScriptMethodRecord>,
) {
    let mut methods: Vec<&ScriptMethodRecord> = all_methods
        .iter()
        .filter(|record| {
            record.image_name.eq_ignore_ascii_case(image_name)
                && valid_starts.contains(&record.address)
        })
        .collect();
    methods.sort_by(|a, b| a.address.cmp(&b.address).then_with(|| a.name.cmp(&b.name)));
    // canonical：同址取排序后第一条（C# `GroupBy(Address).First()`）。
    let mut by_address: HashMap<u64, ScriptMethodRecord> = HashMap::new();
    for record in &methods {
        by_address
            .entry(record.address)
            .or_insert_with(|| (*record).clone());
    }
    let mut by_token: HashMap<u32, ScriptMethodRecord> = HashMap::new();
    for record in &methods {
        if let Some(token) = record.token
            && token != 0
        {
            by_token.entry(token).or_insert_with(|| (*record).clone());
        }
    }
    let mut synthesized: Vec<&ScriptMethodRecord> = synthesized_records
        .iter()
        .filter(|record| {
            record.image_name.eq_ignore_ascii_case(image_name)
                && valid_starts.contains(&record.address)
        })
        .collect();
    synthesized.sort_by(|a, b| a.address.cmp(&b.address).then_with(|| a.name.cmp(&b.name)));
    for record in synthesized {
        by_address
            .entry(record.address)
            .or_insert_with(|| record.clone());
        if let Some(token) = record.token
            && token != 0
        {
            by_token.entry(token).or_insert_with(|| record.clone());
        }
    }
    (by_address, by_token)
}

/// script.json 只给方法起点，终点是"下一个方法的起点"推出来的，遇到起点缺失就会
/// 一路延伸，把后面几个函数一起吞进分析范围——那些代码从本方法入口当然不可达，于是
/// 被误报成"逻辑不完整"。<c>.eh_frame</c> 的 FDE 是编译器写下的函数真实边界，用它
/// 收紧。只收紧、不放宽：FDE 缺失或反而更长时保持原样。C# `ClampToEhFrame`。
fn clamp_to_eh_frame(
    boundaries: Vec<MethodBoundary>,
    image: &ElfImage,
    maximum_method_bytes: i32,
) -> Vec<MethodBoundary> {
    let mut fde_ends = fde_ends_by_start(image);
    // PE .pdata runtime functions are carried as sized static symbols in the
    // synthetic image; they give the same exact function end as FDEs do on ELF.
    for symbol in &image.static_symbols {
        if symbol.size > 0 {
            fde_ends
                .entry(symbol.value)
                .or_insert_with(|| symbol.value.saturating_add(symbol.size));
        }
    }
    boundaries
        .into_iter()
        .map(|boundary| {
            if let Some(&end) = fde_ends.get(&boundary.start_address)
                && end > boundary.start_address
                && end < boundary.end_address
            {
                return MethodBoundary {
                    end_address: end,
                    ..boundary
                };
            }
            // 没有 FDE 可对账时才套体积上限：起点缺失会让"下一个方法起点"一路延伸。
            let capped = boundary
                .start_address
                .checked_add(maximum_method_bytes as u64)
                .expect("method boundary capped end overflow");
            if !fde_ends.contains_key(&boundary.start_address) && capped < boundary.end_address {
                MethodBoundary {
                    end_address: capped,
                    ..boundary
                }
            } else {
                boundary
            }
        })
        .collect()
}

fn build_instantiation_addresses(
    all_methods: &[ScriptMethodRecord],
) -> Arc<IndexMap<(String, u32), Arc<[u64]>>> {
    let mut grouped: IndexMap<(String, u32), Vec<u64>> = IndexMap::new();
    for record in all_methods
        .iter()
        .filter(|record| record.address != 0)
        .filter(|record| record.token.is_some_and(|token| token != 0))
    {
        let key = (
            strip_dll(&record.image_name),
            record.token.expect("checked above"),
        );
        let addresses = grouped.entry(key).or_default();
        if !addresses.contains(&record.address) {
            addresses.push(record.address);
        }
    }
    Arc::new(
        grouped
            .into_iter()
            .map(|(key, addresses)| (key, Arc::from(addresses)))
            .collect(),
    )
}

fn build_accessor_records(
    all_methods: &[ScriptMethodRecord],
) -> HashMap<(String, u32), ScriptMethodRecord> {
    let mut grouped: IndexMap<(String, u32), Vec<&ScriptMethodRecord>> = IndexMap::new();
    for record in all_methods
        .iter()
        .filter(|record| record.token.is_some_and(|token| token != 0))
    {
        grouped
            .entry((
                strip_dll(&record.image_name),
                record.token.expect("checked above"),
            ))
            .or_default()
            .push(record);
    }
    let mut result: HashMap<(String, u32), ScriptMethodRecord> = HashMap::new();
    for (key, group) in grouped {
        // C# `MinBy(AccessorInstantiationRank)`：同排名取首个最优者
        // （Rust `min_by_key` 同排名返回首个）。
        if let Some(best) = group
            .iter()
            .min_by_key(|record| accessor_instantiation_rank(record))
        {
            result.insert(key, (*best).clone());
        }
    }
    result
}

const SCALAR_TYPE_ARGUMENTS: &[&str] = &[
    "bool", "byte", "sbyte", "short", "ushort", "int", "uint", "long", "ulong", "float", "double",
    "char",
];

/// 实例化的类型实参全是标量（`Nullable<float>`）时排 0：结果就在一个 W / X / S 寄存器里，本体提升出来是一句
/// `return this.f`。全是标量或引用（`object` / `string`，共享实现常认不出字段名）排 1，其余排 2
/// （`Nullable<BigInteger>` 的结果拆在 x0:x1 两个寄存器里）。非泛型只有一条记录，排名无所谓。
/// C# `AccessorInstantiationRank`。
fn accessor_instantiation_rank(record: &ScriptMethodRecord) -> i32 {
    let owner = match record.name.rfind("$$") {
        Some(separator) => &record.name[..separator],
        None => record.name.as_str(),
    };
    let Some(open) = owner.find('<') else {
        return 0;
    };
    if !owner.ends_with('>') {
        return 0;
    }
    let arguments: Vec<&str> = owner[open + 1..owner.len() - 1]
        .split(',')
        .map(|part| part.trim())
        .collect();
    if arguments
        .iter()
        .all(|argument| SCALAR_TYPE_ARGUMENTS.contains(argument))
    {
        0
    } else if arguments.iter().all(|argument| {
        SCALAR_TYPE_ARGUMENTS.contains(argument) || *argument == "object" || *argument == "string"
    }) {
        1
    } else {
        2
    }
}

fn make_is_accessible_clone(
    metadata_members_slot: Arc<Mutex<Option<Arc<MetadataMemberModel>>>>,
    friend_assemblies_slot: Arc<Mutex<Option<Arc<IndexMap<i32, IndexSet<String>>>>>>,
    metadata_method_by_token: Arc<HashMap<(String, u32), i32>>,
) -> Arc<dyn Fn(&str, &ScriptMethodRecord) -> bool + Send + Sync> {
    Arc::new(
        move |caller_assembly: &str, candidate: &ScriptMethodRecord| {
            is_accessible_heuristic_clone(
                caller_assembly,
                candidate,
                lock(&metadata_members_slot).as_deref(),
                lock(&friend_assemblies_slot).as_deref(),
                &metadata_method_by_token,
            )
        },
    )
}

/// 启发式跨编译单元副本匹配（`ScriptMethodClones`）的 ECMA-335 跨程序集可见性守卫：
/// 另一程序集里非 public 且未通过 `[InternalsVisibleTo]` 授权给调用方程序集的类型/方法
/// （例如 `UnityEngine.UIElements.ComputedTransitionUtils.ConvertTransitionTime`）
/// 绝不可能被调用方直接调用，拒绝该误绑并交回内联/降层分析。C# `IsAccessibleHeuristicClone`。
fn is_accessible_heuristic_clone(
    caller_assembly: &str,
    candidate: &ScriptMethodRecord,
    model: Option<&MetadataMemberModel>,
    friend_assemblies: Option<&IndexMap<i32, IndexSet<String>>>,
    metadata_method_by_token: &HashMap<(String, u32), i32>,
) -> bool {
    if caller_assembly.is_empty()
        || candidate.image_name.is_empty()
        || caller_assembly.eq_ignore_ascii_case(&candidate.image_name)
    {
        return true;
    }
    let Some(model) = model else {
        return true;
    };
    let method_index = if let Some(def_index) = candidate.method_definition_index
        && def_index >= 0
        && (def_index as usize) < model.methods.len()
    {
        def_index
    } else if let Some(token) = candidate.token
        && token != 0
        && let Some(&looked_up) =
            metadata_method_by_token.get(&(candidate.image_name.clone(), token))
    {
        looked_up
    } else {
        return true;
    };
    let method = &model.methods[method_index as usize];
    let method_access = i32::from(method.flags) & 0x07;
    // 0x01=Private, 0x02=FamANDAssem, 0x03=Assembly(internal)
    if method_access == 0x01 {
        return false;
    }
    let mut is_internal = matches!(method_access, 0x02 | 0x03);
    let declaring_types = model.declaring_types();
    let mut current_type = method.declaring_type_index;
    for _depth in 0..16 {
        let Some(ty) = model.type_at(current_type) else {
            break;
        };
        let vis = ty.flags & 0x07;
        // 0x00=NotPublic(internal), 0x01=Public, 0x02=NestedPublic, 0x03=NestedPrivate,
        // 0x04=NestedFamily, 0x05=NestedAssembly(internal), 0x06=NestedFamANDAssem, 0x07=NestedFamORAssem
        if vis == 0x03 {
            return false;
        }
        if matches!(vis, 0x00 | 0x05 | 0x06) {
            is_internal = true;
        }
        let Some(&outer) = declaring_types.get(&current_type) else {
            break;
        };
        if outer == current_type {
            break;
        }
        current_type = outer;
    }
    if !is_internal {
        return true;
    }
    if let Some(friends_by_image) = friend_assemblies {
        let caller_stem = strip_dll(caller_assembly);
        for image_entry in &model.images {
            if image_entry.name.eq_ignore_ascii_case(&candidate.image_name) {
                return friends_by_image
                    .get(&image_entry.index)
                    .is_some_and(|friends| {
                        khymics_frontend::metadata::friend_assemblies::FriendAssemblies::grants(
                            friends,
                            &caller_stem,
                        )
                    });
            }
        }
    }
    false
}

/// 为无转储模式下的 `ScriptMethodClones` 提供来自 `global-metadata.dat` 的精确签名形状
/// （返回类型、包含隐藏 `this` 在内的 C++ 实参个数、是否含指针/引用形参、是否静态），
/// 避免无 `script.json` 时 `Signature == ""` 导致同构克隆消歧整体失效（如 Unity 6000
/// `Vector3.Normalize(in Vector3)` 与 `Vector3.get_normalized()`）。C# `DescribeMethodSignatureForClone`。
fn describe_method_signature_for_clone(
    record: &ScriptMethodRecord,
    facts: &FactDb,
) -> Option<(String, i32, bool, bool)> {
    let method_index = record.method_definition_index?;
    let method_fact = facts.methods().get(&method_index)?;
    let def = &method_fact.value;
    let is_static = def.is_static.unwrap_or(false);
    let return_type = def
        .return_type_index
        .map(|ret_idx| format_clone_type_from_facts(facts, ret_idx, 0))
        .unwrap_or_else(|| "void".to_string());
    let managed_params = def.parameter_type_indices.len() as i32;
    let param_count = if is_static {
        managed_params
    } else {
        managed_params + 1
    };
    let mut has_pointer = !is_static;
    if !has_pointer {
        for &param_idx in def.parameter_type_indices.iter() {
            if is_pointer_or_reference_in_facts(facts, param_idx, 0) {
                has_pointer = true;
                break;
            }
        }
    }
    Some((return_type, param_count, has_pointer, is_static))
}

fn is_pointer_or_reference_in_facts(db: &FactDb, type_index: i32, depth: i32) -> bool {
    if depth >= 8 {
        return false;
    }
    let Some(model_fact) = db.type_models().get(&type_index) else {
        return false;
    };
    let tm = &model_fact.value;
    if tm.by_ref {
        return true;
    }
    if matches!(tm.kind, 0x1F | 0x20)
        && let Some(mod_elem) = tm.element_type_index
        && mod_elem != type_index
    {
        return is_pointer_or_reference_in_facts(db, mod_elem, depth + 1);
    }
    match tm.kind {
        0x0E | 0x0F | 0x12 | 0x14 | 0x1C | 0x1D => true,
        0x15 => tm.generic_definition_index.is_some_and(|g_def| {
            db.types()
                .get(&g_def)
                .is_some_and(|g_type| !is_value_type_in_facts(db, &g_type.value))
        }),
        _ => false,
    }
}

fn is_value_type_in_facts(
    db: &FactDb,
    ty: &khymics_frontend::metadata::fact_models::TypeDefinition,
) -> bool {
    ty.parent_type_index.is_some_and(|parent_idx| {
        db.types().get(&parent_idx).is_some_and(|parent_fact| {
            parent_fact.value.namespace == "System"
                && matches!(parent_fact.value.name.as_str(), "ValueType" | "Enum")
        })
    })
}

fn type_def_full_name(db: &FactDb, def_idx: i32) -> String {
    match db.types().get(&def_idx) {
        Some(fact) => {
            if fact.value.namespace.is_empty() {
                fact.value.name.clone()
            } else {
                format!("{}.{}", fact.value.namespace, fact.value.name)
            }
        }
        None => format!("def#{def_idx}"),
    }
}

fn format_clone_type_from_facts(db: &FactDb, type_index: i32, depth: i32) -> String {
    if depth >= 8 {
        return format!("type#{type_index}");
    }
    let Some(model_fact) = db.type_models().get(&type_index) else {
        return format!("type#{type_index}");
    };
    let tm = &model_fact.value;
    if matches!(tm.kind, 0x1F | 0x20)
        && let Some(mod_elem) = tm.element_type_index
        && mod_elem != type_index
    {
        let inner = format_clone_type_from_facts(db, mod_elem, depth + 1);
        return if tm.by_ref {
            format!("{inner}*")
        } else {
            inner
        };
    }
    let core = match tm.kind {
        0x01 => "void".to_string(),
        0x02 => "i1:Unsigned".to_string(),
        0x03 => "i16:Unsigned".to_string(),
        0x04 => "i8:Signed".to_string(),
        0x05 => "i8:Unsigned".to_string(),
        0x06 => "i16:Signed".to_string(),
        0x07 => "i16:Unsigned".to_string(),
        0x08 => "i32:Signed".to_string(),
        0x09 => "i32:Unsigned".to_string(),
        0x0A => "i64:Signed".to_string(),
        0x0B => "i64:Unsigned".to_string(),
        0x0C => "f32".to_string(),
        0x0D => "f64".to_string(),
        0x0E => "System.String".to_string(),
        0x18 => "i64:Signed".to_string(),
        0x19 => "i64:Unsigned".to_string(),
        0x1C => "System.Object".to_string(),
        0x11 | 0x12 => tm
            .type_definition_index
            .map(|def_idx| type_def_full_name(db, def_idx))
            .unwrap_or_else(|| format!("type#{type_index}")),
        0x15 => match tm.generic_definition_index {
            Some(g_def) => {
                if tm.generic_argument_type_indices.is_empty() {
                    type_def_full_name(db, g_def)
                } else {
                    let args = tm
                        .generic_argument_type_indices
                        .iter()
                        .map(|arg| format_clone_type_from_facts(db, *arg, depth + 1))
                        .collect::<Vec<_>>()
                        .join(",");
                    format!("{}<{args}>", type_def_full_name(db, g_def))
                }
            }
            None => format!("type#{type_index}"),
        },
        0x1D | 0x14 => tm
            .element_type_index
            .filter(|elem_idx| *elem_idx != type_index)
            .map(|elem_idx| {
                format!(
                    "{}[]",
                    format_clone_type_from_facts(db, elem_idx, depth + 1)
                )
            })
            .unwrap_or_else(|| format!("type#{type_index}")),
        0x0F => tm
            .element_type_index
            .filter(|ptr_idx| *ptr_idx != type_index)
            .map(|ptr_idx| format!("{}*", format_clone_type_from_facts(db, ptr_idx, depth + 1)))
            .unwrap_or_else(|| format!("type#{type_index}")),
        _ => format!("type#{type_index}"),
    };
    if tm.by_ref { format!("{core}*") } else { core }
}
