//! Port of `Khymics.Decompiler/Benchmarking/LayeredBenchmarkRunner.cs` (1,238 lines).
//!
//! 编排逐行对齐 C#：`Run` 的多游戏聚合（SortedDictionary→`BTreeMap` 的 Ordinal 序、
//! 输入/语料路径与描述符的收集、`BenchmarkArtifacts::compute_input_fingerprint` 两路指纹、
//! `BenchmarkArtifacts::seal` 封印）、`RunGame` 的单游戏全流程（catalog 排序/边界/选中集、
//! 每方法 `MethodVerifier::verify` + 边覆盖修正 + 分支/调用/语义指标 + 语法与 Roslyn
//! 审计 + 二次发射确定性 + fullyRecovered 条件、单方法异常折算成错误指标行）、以及
//! `BranchMetrics`/`CallMetrics`/`SemanticMetrics`/`CountRepresentedMachineEdges`/
//! `IsRepresented`/`EdgeTargets`/`TryHex`/`InstructionAddresses`/`Expressions`/
//! `Descendants` 全部纯指标助手（对 `khymics-core` 的真实 IR 类型）。
//!
//! NOTE(port) — Pipeline 缝（本文件唯一虚构面，Pipeline 波次接线后删除）：
//! C# 在 `RunGame` 里直接构造具体管线（`new DecompilerPipeline(
//! new Arm64MachineAnalysisStage(decoder), new DefaultSsaAnalysisStage(),
//! new DefaultSemanticAnalysisStage(typeModel, resolvers, helperBindings),
//! new DefaultStructuringStage(), new CSharpEmitter())`，L255-263）。管线层
//! （`DecompilerPipeline` + 四个 stage + `MethodUnit`）尚未移植，本文件以最小本地缝
//! 表达其构造与单步分析契约，语义与 C# 一一对应：
//! - [`DecompilerPipelineFactory::build_pipeline`] 对应上面那一整行构造（连同
//!   `ExarmoArm64Decoder` 的创建——解码器由管线波次在工厂内自建）；
//!   [`PipelineBuildEnv`] 汇总 C# 传给 `DefaultSemanticAnalysisStage` 的三件套
//!   （typeModel / resolvers / helperBindings），外加解码所必需的事实上下文
//!   （边界图、不返回目标集合、读字回调打包进 [`Arm64AnalysisContextSeam`]，
//!   与 C# `Arm64AnalysisContext(boundaryMap, graphOptions, readWord)` 同形）。
//! - [`DecompilerPipelineSeam::analyze`] 对应 `DecompilerPipeline::Analyze`；
//!   [`MethodAnalysisOutcome`] 对应其返回的 `MethodAnalysisResult(Unit, Emission)`，
//!   其中 `Unit` 的五段（Machine/Ssa/Semantic/Structured/Diagnostics）在 C# 里是
//!   可空到「!」解引用的，此处按流水线成功不变量收为非可选（`structured` 仍为
//!   完整产物——C# 的 `analysis.Unit.Structured!` 处处非空）。
//! - 失败通道：C# 里 per-method 的 `catch (Exception)` 要求异常类型名拼进指标行
//!   （`[benchmark-error:{exception.GetType().Name}]`），故缝返回
//!   [`PipelineFailure { type_name, message }`]；取消（C#
//!   `OperationCanceledException` 不入该 catch、上抛到 `Run`）走
//!   `AtomicBool` 检查首行返回 [`BenchmarkError::Cancelled`]。
//!
//! NOTE(port) — 制备缝（Profiles 波次尚未落盘）：`EvaluateProfile`（profile 文件
//! 指纹与哈希校验、注册表发现、目标验收与全套 registration binder 回填）与
//! `LoadRuntimeHelperBindings`（运行时事实校验与 helper 绑定）依赖的
//! `RegistrationReader`/`RegistrationDiscovery`/`SourceProfileJson`/
//! `SourceProfileGenerator`/`RuntimeFactArtifacts`/`HelperSymbolBinder` 等皆在
//! `khymics-frontend::profiles` 波次中、尚未存在。本文件把这两步与 `HelperSymbolBinder.Bind`
//! 收进 [`BenchmarkPreparationSeam`] trait（签名全部以已落盘的真实类型表达：
//! `ElfImage`/`GlobalMetadata`/`FactDb`/`SourceProfileBundle`/
//! `HelperAddressBindingTable`），`RunGame` 的调用顺序、`ExactSource` 门控、
//! `MergeHelperBindings` 合并次序与 C# 逐字一致；`MergeHelperBindings` 本身是纯
//! 集合运算，已在本地实现。波次落盘后删 trait、把方法体搬回 `evaluate_profile`/
//! `load_runtime_helper_bindings` 私有函数即可，调用点不变。
//!
//! NOTE(port) — 规范缝的已落盘签名与 C# 的差异（接线时以落盘为准）：
//! - `BenchmarkArtifacts::seal(result, sha256)` 与
//!   `compute_input_fingerprint(paths: &[PathBuf], descriptors: Option<&[String]>,
//!   sha256)` 多带 `&dyn Sha256Provider`（复用 `cutover_gate` 的 trait），
//!   路径入参为 `&PathBuf` 切片；调用点保持 C# 的两次指纹（语料、输入）次序。
//! - `ScriptSignatureTypeModel::new(Arc<FactDb>, Arc<FactDbSemanticAdapters>,
//!   records)`、`ElfPltMathCallResolver::new(BTreeMap<u64,String>, fallback,
//!   unityMathf)`、`LibmMathBindings::unity_mathf_from(&records)`、
//!   `ScriptMethodClones::new(Arc<ElfImage>, records, Option<Arc<dyn Fn>>,
//!   Option<describe>, Option<bounds>)` 皆按落盘签名调用；C# 的
//!   `ElfPltSymbols.FromImage` 落盘返回 `IndexMap`，此处收成 `BTreeMap`。
//! - `ScriptMethodCatalog`（`read_in_file_order` / `read_strings_in_file_order` /
//!   `build_boundaries`）、`ScriptCallTargetResolver::new`、`ScriptBranchThunks:
//!   :from_image` 已落盘并按其签名调用（后者返回 `HashMap`、resolver 的
//!   `branch_thunks`/`method_clones`/`is_accessible_clone`/`image` 四个尾参在 C#
//!   五参构造点之外皆 `None`——`image` 自由参的 C# 等价面不存在，保持 `None`）；
//!   `ElfConstantMemoryReader::new` 尚未落盘，签名按 C# 构造点假设（见调用处
//!   NOTE(port)）。`script_method_clones.rs` 本地 `ScriptMethodRecord` 与规范
//!   catalog 记录的互转在 `to_clone_record` 一处收口（clones 波次应用规范记录
//!   替换其本地副本后删此函数）。
//! - `MethodVerifier::verify(&MachineMethod)` 已落盘，与 C# 单参 `Verify` 对应。
//!
//! NOTE(port) — 选择面上的建模决定（C# 具体、此处被迫变形，逐条列明）：
//! - `CancellationToken` → `&AtomicBool`（`run` 的 `cancelled` 参数）；C# 的
//!   `ThrowIfCancellationRequested()` 检查点位置不变（Run 主循环首行、每方法首行）。
//! - `FactDbSemanticAdapters` 的 C# 具名参数构造（facts + 三个闭包）在落盘版是
//!   十参 `new`：额外参数（read_code/field_rva/script_targets/function_end/
//!   instance_arguments）由落盘默认面给 `None`，`string_literals` 闭包由
//!   `GlobalMetadata::string_literal_at` 拼 `ProvenFact`（C#
//!   `MetadataFactProviders.StringLiteral` 的等价面），`got_targets` 由
//!   `ElfImage::try_get_relocation_target`；`default_is_static` 无落盘依据点取 `false`
//!   （C# 构造点未传该参，取其类默认值），接线时以 adapters 波次为准。
//! - `NoReturnAnalysis::from_eh_frame(image)`（C# 两参）落盘为三参，加
//!   `DEFAULT_MAXIMUM_FUNCTION_BYTES` 与 `None`（C# 调用点亦未传上限/桩表）。
//! - `dispatchers` 计数在 C# 中从未自增（switch 只有 Structured/Goto/
//!   DominatorTree 三支，`DispatcherMethods` 恒 0）——保持原样以免漂移。

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use khymics_core::evidence::{EvidenceConfidence, EvidenceSet, EvidenceSourceKind};
use khymics_core::ir::{
    CallDispatch, ConstValue, ControlFlowEdge, ControlFlowEdgeKind, MachineMethod, MachineOpcode,
    MemoryRegion, SemanticExpression, SemanticExpressionKind, SemanticMethod,
    SemanticStatementKind, SsaMethod, TypeConstraint,
};
use khymics_core::model::{DiagnosticBag, DiagnosticSeverity, MethodKey, TargetAbi};
use khymics_emit::csharp_compilation_audit::CSharpCompilationAudit;
use khymics_emit::csharp_emitter::{CSharpEmission, CSharpEmitter};
use khymics_emit::csharp_syntax_audit::CSharpSyntaxAudit;
use khymics_frontend::binary::elf_image::ElfImage;
use khymics_frontend::binary::elf_models::ElfMachine;
use khymics_frontend::binary::elf_plt_symbols::ElfPltSymbols;
use khymics_frontend::disasm::arm64_control_flow_graph::ControlFlowGraphOptions;
use khymics_frontend::disasm::method_boundaries::{MethodBoundary, MethodBoundaryMap};
use khymics_frontend::disasm::no_return_analysis::NoReturnAnalysis;
use khymics_frontend::metadata::fact_db::FactDb;
use khymics_frontend::metadata::global_metadata::GlobalMetadata;
use khymics_frontend::metadata::metadata_codec::IMetadataCodec;
use khymics_frontend::profiles::il2cpp_runtime_layout::Il2CppRuntimeLayout;
use khymics_frontend::profiles::source_profile_models::SourceProfileBundle;
use khymics_passes::semantics::fact_db_semantic_adapters::FactDbSemanticAdapters;
use khymics_passes::semantics::runtime_operations::HelperAddressBindingTable;
use khymics_passes::semantics::semantic_resolvers::{
    IMetadataUsageResolver, MetadataUsageKind, SemanticResolverSet,
};
use khymics_passes::structuring::control_flow_graph::{ControlFlowGraph, StructuredEdgeKind};
use khymics_passes::structuring::structured_ast::{StructuredMethod, StructuringFallback};
use khymics_passes::structuring::structured_statement_factory::StructuredStatementFactory;

use crate::benchmarking::elf_plt_math_call_resolver::ElfPltMathCallResolver;
use crate::benchmarking::libm_math_bindings::LibmMathBindings;
use crate::benchmarking::script_method_catalog::{
    ScriptMethodCatalog, ScriptMethodRecord, ScriptStringRecord,
};
use crate::benchmarking::script_signature_type_model::ScriptSignatureTypeModel;
use crate::benchmarking::source_recall_oracle::{EmittedMethodArtifact, SourceRecallOracle};
use crate::verification::benchmark_artifacts::BenchmarkArtifacts;
use crate::verification::cutover_gate::Sha256Provider;
use crate::verification::method_verifier::MethodVerifier;
use crate::verification::verification_models::{
    ArmRecoveryMetrics, CoverageMetrics, EmissionQualityMetrics, LayeredBenchmarkResult,
    MetadataRecoveryMetrics, MethodVerificationMetrics, SemanticRecoveryMetrics,
    SourceProfileAcceptanceMetrics,
};

/// C# `public sealed record BenchmarkGameConfiguration(string Game, string ElfPath,
/// string MetadataPath, string ScriptJsonPath, string ReferenceSourceRoot,
/// string ImageName = "Assembly-CSharp.dll", int? MethodLimit = null,
/// int MaximumMethodBytes = 64 * 1024, IReadOnlyList<string>? ProfileEvidencePaths = null,
/// string? SourceProfilePath = null, ulong? CodeRegistrationAddress = null,
/// ulong? MetadataRegistrationAddress = null, string? RuntimeFactEvidencePath = null,
/// string? SourceProfileRoot = null, string? SourceProfileUnityVersion = null)`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BenchmarkGameConfiguration {
    pub game: String,
    pub elf_path: String,
    pub metadata_path: String,
    pub script_json_path: String,
    pub reference_source_root: String,
    pub image_name: String,
    pub method_limit: Option<i32>,
    pub maximum_method_bytes: i32,
    pub profile_evidence_paths: Option<Vec<String>>,
    pub source_profile_path: Option<String>,
    pub code_registration_address: Option<u64>,
    pub metadata_registration_address: Option<u64>,
    pub runtime_fact_evidence_path: Option<String>,
    pub source_profile_root: Option<String>,
    pub source_profile_unity_version: Option<String>,
}

impl BenchmarkGameConfiguration {
    /// C# 五必填参构造点（其余走记录默认值）。
    pub fn new(
        game: impl Into<String>,
        elf_path: impl Into<String>,
        metadata_path: impl Into<String>,
        script_json_path: impl Into<String>,
        reference_source_root: impl Into<String>,
    ) -> Self {
        Self {
            game: game.into(),
            elf_path: elf_path.into(),
            metadata_path: metadata_path.into(),
            script_json_path: script_json_path.into(),
            reference_source_root: reference_source_root.into(),
            image_name: "Assembly-CSharp.dll".to_string(),
            method_limit: None,
            maximum_method_bytes: 64 * 1024,
            profile_evidence_paths: None,
            source_profile_path: None,
            code_registration_address: None,
            metadata_registration_address: None,
            runtime_fact_evidence_path: None,
            source_profile_root: None,
            source_profile_unity_version: None,
        }
    }

    pub fn with_image_name(mut self, image_name: impl Into<String>) -> Self {
        self.image_name = image_name.into();
        self
    }
    pub fn with_method_limit(mut self, method_limit: Option<i32>) -> Self {
        self.method_limit = method_limit;
        self
    }
    pub fn with_maximum_method_bytes(mut self, maximum_method_bytes: i32) -> Self {
        self.maximum_method_bytes = maximum_method_bytes;
        self
    }
    pub fn with_profile_evidence_paths(mut self, paths: Option<Vec<String>>) -> Self {
        self.profile_evidence_paths = paths;
        self
    }
    pub fn with_source_profile_path(mut self, path: Option<String>) -> Self {
        self.source_profile_path = path;
        self
    }
    pub fn with_code_registration_address(mut self, address: Option<u64>) -> Self {
        self.code_registration_address = address;
        self
    }
    pub fn with_metadata_registration_address(mut self, address: Option<u64>) -> Self {
        self.metadata_registration_address = address;
        self
    }
    pub fn with_runtime_fact_evidence_path(mut self, path: Option<String>) -> Self {
        self.runtime_fact_evidence_path = path;
        self
    }
    pub fn with_source_profile_root(mut self, root: Option<String>) -> Self {
        self.source_profile_root = root;
        self
    }
    pub fn with_source_profile_unity_version(mut self, version: Option<String>) -> Self {
        self.source_profile_unity_version = version;
        self
    }
}

/// C# 抛出的异常在 Rust 侧的等价面：`Cancelled` 对应
/// `OperationCanceledException`（不被 per-method 的 catch 吞掉），其余为携带
/// C# 异常消息文本的 `Message`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BenchmarkError {
    Cancelled,
    Message(String),
}

impl BenchmarkError {
    pub fn message(text: impl Into<String>) -> Self {
        BenchmarkError::Message(text.into())
    }
}

impl std::fmt::Display for BenchmarkError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BenchmarkError::Cancelled => write!(f, "OperationCanceledException"),
            BenchmarkError::Message(text) => write!(f, "{text}"),
        }
    }
}

impl std::error::Error for BenchmarkError {}

impl From<String> for BenchmarkError {
    fn from(text: String) -> Self {
        BenchmarkError::Message(text)
    }
}

fn throw_if_cancelled(cancelled: &AtomicBool) -> Result<(), BenchmarkError> {
    if cancelled.load(Ordering::Relaxed) {
        Err(BenchmarkError::Cancelled)
    } else {
        Ok(())
    }
}

/// C# `MethodAnalysisRequest` 的缝面（管线波次以
/// `crate::pipeline_contracts::MethodAnalysisRequest` 替换；`FactContext` 在 C#
/// 是 `object?`，此处同为 `Arc<dyn Any>`，正文塞 [`Arm64AnalysisContextSeam`]）。
pub struct MethodAnalysisRequest {
    pub method: MethodKey,
    pub entry_address: u64,
    pub bytes: Vec<u8>,
    pub abi: TargetAbi,
    pub fact_context: Option<Arc<dyn std::any::Any + Send + Sync>>,
}

/// C# `Arm64AnalysisContext(MethodBoundaryMap, ControlFlowGraphOptions,
/// Func<ulong, uint?>)` 的缝面打包（边界图 + 不返回目标 + 读字回调）。
pub struct Arm64AnalysisContextSeam {
    pub boundary_map: Arc<MethodBoundaryMap>,
    pub graph_options: ControlFlowGraphOptions,
    pub read_word: Arc<dyn Fn(u64) -> Option<u32> + Send + Sync>,
}

/// C# `MethodAnalysisResult.Unit` 在本缝的收口（见模块头 NOTE(port)）。
pub struct MethodAnalysisOutcome {
    pub machine: MachineMethod,
    pub ssa: SsaMethod,
    pub semantic: SemanticMethod,
    pub structured: StructuredMethod,
    pub diagnostics: DiagnosticBag,
    pub emission: CSharpEmission,
}

/// NOTE(port): Pipeline 缝的 per-method 失败面（见模块头）。`type_name` 是 C#
/// `exception.GetType().Name` 的等价物，直接拼进 benchmark-error 指标行。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipelineFailure {
    pub type_name: String,
    pub message: String,
}

impl PipelineFailure {
    pub fn new(type_name: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            type_name: type_name.into(),
            message: message.into(),
        }
    }
}

/// NOTE(port): `DecompilerPipeline` 本体的缝（见模块头）。Pipeline 波次以真实
/// `DecompilerPipeline::analyze(&self, &MethodAnalysisRequest) ->
/// MethodAnalysisResult` 实现本 trait 的等价面后，本 trait 与
/// [`MethodAnalysisOutcome`] 一并删除，`RunGame` 的分析调用点改直调。
pub trait DecompilerPipelineSeam {
    fn analyze(
        &self,
        request: &MethodAnalysisRequest,
    ) -> Result<MethodAnalysisOutcome, PipelineFailure>;
}

/// NOTE(port): C# `new DecompilerPipeline(...)` 一行构造的缝（见模块头）。
/// [`PipelineBuildEnv`] 即五个 stage 构造参中需要跨游戏携带的集合
/// （`DefaultSemanticAnalysisStage(typeModel, resolvers, helperBindings)` 的三参，
/// 外加同一适配器 `Arc`：Rust 侧 `SemanticFieldLookupViews` 中无
/// `SemanticResolverSet` 槽位的视图（value_type_parts 等）须由工厂从适配器面
/// 装入，C# 里是同一对象上的 cast 面；
/// decoder 与其余无参 stage 由工厂内部自建，与 C# 调用点字面一致）。
pub struct PipelineBuildEnv {
    pub type_model: Arc<ScriptSignatureTypeModel>,
    pub resolvers: SemanticResolverSet,
    pub helper_bindings: Arc<HelperAddressBindingTable>,
    pub adapters: Arc<FactDbSemanticAdapters>,
}

/// NOTE(port): 管线工厂缝（见模块头）。`build_pipeline` 每游戏构造一次。
pub trait DecompilerPipelineFactory {
    type Pipeline: DecompilerPipelineSeam;
    fn build_pipeline(&self, env: &PipelineBuildEnv) -> Self::Pipeline;
}

/// C# 私有 `record ProfileEvaluation(SourceProfileAcceptanceMetrics? Profile,
/// int RegistrationChecked, int RegistrationAccepted, SourceProfileBundle?
/// SourceProfile, bool ExactSource)` 的 Rust 形状。
#[derive(Clone, Debug)]
pub struct ProfileEvaluation {
    pub profile: Option<SourceProfileAcceptanceMetrics>,
    pub registration_checked: i32,
    pub registration_accepted: i32,
    pub source_profile: Option<SourceProfileBundle>,
    pub exact_source: bool,
}

impl ProfileEvaluation {
    pub fn new(
        profile: Option<SourceProfileAcceptanceMetrics>,
        registration_checked: i32,
        registration_accepted: i32,
        source_profile: Option<SourceProfileBundle>,
        exact_source: bool,
    ) -> Self {
        Self {
            profile,
            registration_checked,
            registration_accepted,
            source_profile,
            exact_source,
        }
    }
}

/// NOTE(port): Profiles 波次缝（见模块头）——`EvaluateProfile` /
/// `LoadRuntimeHelperBindings` / `HelperSymbolBinder.Bind` 的落点。
pub trait BenchmarkPreparationSeam: Send + Sync {
    /// C# `EvaluateProfile(configuration, image, globalMetadata, facts,
    /// scriptMethods, scriptStrings, codec?)`（`facts` 是 profile 专用 FactDb，
    /// 调用方按返回的 `SourceProfile` 是否非空决定是否替换主 facts）。
    fn evaluate_profile(
        &self,
        configuration: &BenchmarkGameConfiguration,
        image: &ElfImage,
        metadata: &GlobalMetadata,
        facts: &mut FactDb,
        script_methods: &[ScriptMethodRecord],
        script_strings: &[ScriptStringRecord],
        codec: Option<&dyn IMetadataCodec>,
    ) -> ProfileEvaluation;

    /// C# `LoadRuntimeHelperBindings(configuration, profile, image)`。
    fn load_runtime_helper_bindings(
        &self,
        configuration: &BenchmarkGameConfiguration,
        profile: Option<&SourceProfileBundle>,
        image: &ElfImage,
    ) -> Result<HelperAddressBindingTable, BenchmarkError>;

    /// C# `HelperSymbolBinder.Bind(image, profile)`。
    fn bind_helper_symbols(
        &self,
        image: &ElfImage,
        profile: &SourceProfileBundle,
    ) -> HelperAddressBindingTable;
}

/// C# `LayeredBenchmarkRunner`（无状态编排类；Rust 侧持有管线工厂、制备缝与
/// SHA-256 提供者——三者皆是 C# 里的静态/构造点）。
pub struct LayeredBenchmarkRunner<F: DecompilerPipelineFactory> {
    factory: F,
    preparation: Arc<dyn BenchmarkPreparationSeam>,
    sha256: Arc<dyn Sha256Provider + Send + Sync>,
}

impl<F: DecompilerPipelineFactory> LayeredBenchmarkRunner<F> {
    pub fn new(
        factory: F,
        preparation: Arc<dyn BenchmarkPreparationSeam>,
        sha256: Arc<dyn Sha256Provider + Send + Sync>,
    ) -> Self {
        Self {
            factory,
            preparation,
            sha256,
        }
    }

    /// C# `Run(configurations, cancellationToken)`。
    ///
    /// NOTE(port): `cancellationToken` 以 `&AtomicBool` 表达（见模块头建模决定）。
    pub fn run(
        &self,
        configurations: &[BenchmarkGameConfiguration],
        cancelled: &AtomicBool,
    ) -> Result<LayeredBenchmarkResult, BenchmarkError> {
        // items = configurations.OrderBy(item => item.Game, StringComparer.Ordinal).ToArray()
        let mut items: Vec<&BenchmarkGameConfiguration> = configurations.iter().collect();
        items.sort_by(|a, b| a.game.cmp(&b.game));
        if items.is_empty() {
            return Err(BenchmarkError::message("至少需要一组基准配置。"));
        }

        let mut coverage: BTreeMap<String, CoverageMetrics> = BTreeMap::new();
        let mut recall = BTreeMap::new();
        let mut profiles = BTreeMap::new();
        let mut metadata = BTreeMap::new();
        let mut arm = BTreeMap::new();
        let mut semantics = BTreeMap::new();
        let mut emission = BTreeMap::new();
        let mut methods: Vec<MethodVerificationMetrics> = Vec::new();
        let mut input_paths: Vec<PathBuf> = Vec::new();
        let mut corpus_paths: Vec<PathBuf> = Vec::new();
        let mut input_descriptors: Vec<String> = Vec::new();
        let mut corpus_descriptors: Vec<String> = Vec::new();

        for configuration in items {
            throw_if_cancelled(cancelled)?;
            let result = self.run_game(configuration, cancelled)?;
            // SortedDictionary.Add：同名配置在 C# 抛 ArgumentException。
            let game = &configuration.game;
            if coverage.contains_key(game) {
                return Err(BenchmarkError::message(format!(
                    "已添加键 '{game}' 的重复游戏配置。"
                )));
            }
            coverage.insert(game.clone(), result.coverage);
            recall.insert(game.clone(), result.recall);
            profiles.insert(game.clone(), result.profile);
            metadata.insert(game.clone(), result.metadata);
            arm.insert(game.clone(), result.arm);
            semantics.insert(game.clone(), result.semantics);
            emission.insert(game.clone(), result.emission);
            for metric in &result.methods {
                methods.push(MethodVerificationMetrics::new(
                    format!("{}:{}", configuration.game, metric.method),
                    metric.decoded_instructions,
                    metric.accounted_instructions,
                    metric.opaque_instructions,
                    metric.control_flow_edges,
                    metric.unknown_indirect_edges,
                    metric.diagnostics,
                    metric.has_silent_instruction_loss,
                    metric.covered_control_flow_edges,
                    metric.has_silent_edge_loss,
                ));
            }
            let fixed_inputs = [
                configuration.elf_path.clone(),
                configuration.metadata_path.clone(),
                configuration.script_json_path.clone(),
            ];
            for fixed in &fixed_inputs {
                input_paths.push(PathBuf::from(fixed));
                corpus_paths.push(PathBuf::from(fixed));
            }
            if let Some(paths) = &configuration.profile_evidence_paths {
                for path in paths {
                    input_paths.push(PathBuf::from(path));
                }
            }
            if is_non_blank(configuration.source_profile_path.as_deref()) {
                input_paths.push(PathBuf::from(
                    configuration.source_profile_path.clone().unwrap(),
                ));
            }
            if is_non_blank(configuration.runtime_fact_evidence_path.as_deref()) {
                input_paths.push(PathBuf::from(
                    configuration.runtime_fact_evidence_path.clone().unwrap(),
                ));
            }
            let method_limit_text = match configuration.method_limit {
                Some(limit) => limit.to_string(),
                None => "all".to_string(),
            };
            let corpus_descriptor = format!(
                "{}|{}|{}|{}|0x{:x}|0x{:x}",
                configuration.game,
                configuration.image_name,
                method_limit_text,
                configuration.maximum_method_bytes,
                configuration.code_registration_address.unwrap_or(0),
                configuration.metadata_registration_address.unwrap_or(0)
            );
            input_descriptors.push(corpus_descriptor.clone());
            corpus_descriptors.push(corpus_descriptor);
            input_descriptors.push(format!(
                "profile={}|evidence={}",
                result_profile_of(&profiles, game).selected_profile,
                result_profile_of(&profiles, game).evidence_fingerprint
            ));
            let reference_files =
                enumerate_cs_files(std::path::Path::new(&configuration.reference_source_root))?;
            input_paths.extend(reference_files.iter().cloned());
            corpus_paths.extend(reference_files);
        }

        let corpus_fingerprint = BenchmarkArtifacts::compute_input_fingerprint(
            &corpus_paths,
            Some(&corpus_descriptors),
            self.sha256.as_ref(),
        )
        .map_err(BenchmarkError::message)?;
        let input_fingerprint = BenchmarkArtifacts::compute_input_fingerprint(
            &input_paths,
            Some(&input_descriptors),
            self.sha256.as_ref(),
        )
        .map_err(BenchmarkError::message)?;

        let result = LayeredBenchmarkResult::new12(
            LayeredBenchmarkResult::CURRENT_SCHEMA,
            coverage,
            recall,
            profiles,
            metadata,
            arm,
            semantics,
            emission,
            methods,
            corpus_fingerprint,
            input_fingerprint,
            String::new(),
        );
        Ok(BenchmarkArtifacts::seal(&result, self.sha256.as_ref()))
    }

    fn run_game(
        &self,
        configuration: &BenchmarkGameConfiguration,
        cancelled: &AtomicBool,
    ) -> Result<GameBenchmarkResult, BenchmarkError> {
        if configuration.maximum_method_bytes < 4 {
            return Err(BenchmarkError::message(
                "MaximumMethodBytes 至少为 4。 (Parameter 'configuration')",
            ));
        }

        let image = Arc::new(
            ElfImage::load(std::path::Path::new(&configuration.elf_path))
                .map_err(|e| BenchmarkError::message(e.to_string()))?,
        );
        if image.machine != ElfMachine::AArch64 {
            return Err(BenchmarkError::message(format!(
                "{} 不是 AArch64 ELF。",
                configuration.game
            )));
        }

        let global_metadata = Arc::new(
            GlobalMetadata::load(std::path::Path::new(&configuration.metadata_path))
                .map_err(|e| BenchmarkError::message(e.to_string()))?,
        );
        let codec = khymics_frontend::metadata::metadata_codec::create(&global_metadata)
            .map_err(|e| BenchmarkError::message(e.to_string()))?;
        // C# 的 facts 是单实例可变对象；Rust 侧在 Arc 冻结前先原地填充。
        let mut facts_plain = FactDb::new();
        codec.populate_fact_db(&mut facts_plain);
        let facts = Arc::new(facts_plain);
        let mut profile_facts = FactDb::new();
        codec.populate_fact_db(&mut profile_facts);
        let script_methods =
            ScriptMethodCatalog::read_in_file_order(&configuration.script_json_path)
                .map_err(BenchmarkError::message)?;
        let script_strings =
            ScriptMethodCatalog::read_strings_in_file_order(&configuration.script_json_path)
                .map_err(BenchmarkError::message)?;
        let profile_evaluation = self.preparation.evaluate_profile(
            configuration,
            &image,
            &global_metadata,
            &mut profile_facts,
            &script_methods,
            &script_strings,
            Some(codec.as_ref()),
        );
        let facts: Arc<FactDb> = if profile_evaluation.source_profile.is_some() {
            Arc::new(profile_facts)
        } else {
            facts
        };
        let mut helper_bindings = self.preparation.load_runtime_helper_bindings(
            configuration,
            if profile_evaluation.exact_source {
                profile_evaluation.source_profile.as_ref()
            } else {
                None
            },
            &image,
        )?;
        if let Some(profile) = &profile_evaluation.source_profile {
            let bound = self.preparation.bind_helper_symbols(&image, profile);
            helper_bindings = merge_helper_bindings(&helper_bindings, &bound);
        }
        let helper_bindings = Arc::new(helper_bindings);

        let mut catalog = script_methods.clone();
        // catalog = scriptMethods.OrderBy(Address).ThenBy(ImageName).ThenBy(Name).ThenBy(Token)
        catalog.sort_by(|a, b| {
            a.address
                .cmp(&b.address)
                .then_with(|| a.image_name.cmp(&b.image_name))
                .then_with(|| a.name.cmp(&b.name))
                .then_with(|| a.token.cmp(&b.token))
        });
        let boundaries = ScriptMethodCatalog::build_boundaries(
            &image,
            &catalog,
            configuration.maximum_method_bytes,
        );
        let boundary_map = Arc::new(MethodBoundaryMap::new(boundaries.clone()));
        let boundary_by_start: HashMap<u64, MethodBoundary> = boundaries
            .into_iter()
            .map(|boundary| (boundary.start_address, boundary))
            .collect();
        // 不返回的 helper 会在机器 CFG 里留下假 fallthrough 边，制造出多余的函数出口，
        // 后支配关系随之失效；不喂这份事实，含隐式检查的方法一律结构化不了。
        let graph_options = ControlFlowGraphOptions {
            no_return_targets: NoReturnAnalysis::from_eh_frame(
                &image,
                NoReturnAnalysis::DEFAULT_MAXIMUM_FUNCTION_BYTES,
                None,
            )
            .addresses(),
            ..ControlFlowGraphOptions::default()
        };

        // selected：地址非零 + 镜像匹配 + 有边界；同地址组按 (Name, Token) 取首个；按地址排序；限量截取。
        let mut groups: BTreeMap<u64, Vec<&ScriptMethodRecord>> = BTreeMap::new();
        for record in catalog
            .iter()
            .filter(|record| record.address != 0)
            .filter(|record| record.image_name == configuration.image_name)
            .filter(|record| boundary_by_start.contains_key(&record.address))
        {
            groups.entry(record.address).or_default().push(record);
        }
        let mut selected: Vec<ScriptMethodRecord> = groups
            .into_values()
            .map(|mut group| {
                group.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.token.cmp(&b.token)));
                group.into_iter().next().expect("组非空").clone()
            })
            .collect();
        selected.sort_by_key(|record| record.address);
        if let Some(limit) = configuration.method_limit {
            // Enumerable.Take(负数) 在 C# 产出空序列，与 max(0) 截断一致。
            selected.truncate(limit.max(0) as usize);
        }

        let mut known_call_targets: HashSet<u64> = catalog
            .iter()
            .filter(|record| record.address != 0)
            .map(|record| record.address)
            .collect();
        known_call_targets.extend(helper_bindings.addresses());

        let mut runtime_layout =
            Il2CppRuntimeLayout::from_profile(profile_evaluation.source_profile.as_ref());
        if let Some(layout) = &mut runtime_layout {
            layout.pointer_size = image.pointer_size() as i64;
        }

        let image_for_clones = image.clone();
        let adapters: Arc<FactDbSemanticAdapters> = {
            let metadata_for_literals = global_metadata.clone();
            let image_for_got = image.clone();
            Arc::new(FactDbSemanticAdapters::new(
                facts.clone(),
                false,
                Some(Arc::new(move |index: u32| {
                    let text = metadata_for_literals.string_literal_at(index as i32)?;
                    Some(khymics_core::evidence::ProvenFact::new(
                        Arc::from(text.as_str()),
                        EvidenceConfidence::Fact,
                        EvidenceSet::empty(),
                    ))
                })),
                Some(Arc::new(move |slot: u64| {
                    image_for_got.try_get_relocation_target(slot)
                })),
                runtime_layout,
                None,
                None,
                None,
                None,
                None,
            ))
        };

        let type_model = Arc::new(ScriptSignatureTypeModel::new(
            facts.clone(),
            adapters.clone(),
            script_methods.iter().cloned(),
        ));

        let clones: Arc<crate::benchmarking::script_method_clones::ScriptMethodClones> = {
            let bindings_for_clones = helper_bindings.clone();
            Arc::new(
                crate::benchmarking::script_method_clones::ScriptMethodClones::new(
                    image_for_clones.clone(),
                    catalog.iter().map(to_clone_record),
                    Some(Arc::new(move |address: u64| {
                        bindings_for_clones.try_get_fact(address).is_some()
                    })),
                    None,
                    None,
                ),
            )
        };

        let plt_symbols: std::collections::BTreeMap<u64, String> =
            ElfPltSymbols::from_image(&image).into_iter().collect();
        let mut resolvers = adapters.clone().resolver_set();
        resolvers.calls = Some(Arc::new(
            crate::benchmarking::script_call_target_resolver::ScriptCallTargetResolver::new(
                script_methods.clone(),
                type_model.clone(),
                Arc::new(ElfPltMathCallResolver::new(
                    plt_symbols,
                    adapters.clone()
                        as Arc<
                            dyn khymics_passes::semantics::semantic_resolvers::ICallTargetResolver,
                        >,
                    LibmMathBindings::unity_mathf_from(&script_methods),
                )),
                Some(
                    crate::benchmarking::script_branch_thunks::ScriptBranchThunks::from_image(
                        &image,
                        &script_methods,
                    ),
                ),
                Some(clones),
                None,
                None,
            ),
        ));
        resolvers.constants = Some(Arc::new(
            crate::pipeline::elf_constant_memory_reader::ElfConstantMemoryReader::new(
                image.clone(),
            ),
        ));

        // NOTE(port): C# L255-263 的五参构造点（Arm64MachineAnalysisStage(decoder)、
        // DefaultSsaAnalysisStage()、DefaultSemanticAnalysisStage(typeModel, resolvers,
        // helperBindings)、DefaultStructuringStage()、CSharpEmitter()）由工厂缝承接。
        let pipeline = self.factory.build_pipeline(&PipelineBuildEnv {
            type_model: type_model.clone(),
            resolvers,
            helper_bindings: helper_bindings.clone(),
            adapters: adapters.clone(),
        });

        let image_for_words = image.clone();
        // C#: `address => image.TryReadUInt32(address, out var word) ? word : null`.
        let read_word: Arc<dyn Fn(u64) -> Option<u32> + Send + Sync> =
            Arc::new(move |address: u64| image_for_words.try_read_uint32(address));
        let fact_context: Arc<dyn std::any::Any + Send + Sync> =
            Arc::new(Arm64AnalysisContextSeam {
                boundary_map: boundary_map.clone(),
                graph_options,
                read_word,
            });

        let mut method_metrics: Vec<MethodVerificationMetrics> = Vec::with_capacity(selected.len());
        let mut artifacts: Vec<EmittedMethodArtifact> = Vec::with_capacity(selected.len());
        let mut recall_artifacts: Vec<EmittedMethodArtifact> =
            Vec::with_capacity(selected.len().min(400));
        let recall_addresses: HashSet<u64> = selected
            .iter()
            .take(400)
            .map(|record| record.address)
            .collect();

        let (mut decoded, mut accounted, mut opaque) = (0i32, 0i32, 0i32);
        let (mut edges, mut covered_edges) = (0i32, 0i32);
        let (mut conditional_branches, mut verified_polarities) = (0i32, 0i32);
        let (mut calls, mut resolved_calls) = (0i32, 0i32);
        let (mut field_references, mut resolved_fields) = (0i32, 0i32);
        let (mut string_references, mut resolved_strings) = (0i32, 0i32);
        let (mut typed_values, mut values) = (0i32, 0i32);
        let (mut helper_predictions, mut verified_helpers) = (0i32, 0i32);
        let (mut syntax_clean, mut roslyn_clean) = (0i32, 0i32);
        let (mut structured, mut gotos, dispatchers) = (0i32, 0i32, 0i32);
        let mut deterministic = 0i32;
        let mut fully_recovered = 0i32;

        for record in &selected {
            throw_if_cancelled(cancelled)?;
            let outcome = (|| -> Result<MethodAnalysisOutcome, PipelineFailure> {
                let Some(boundary) = boundary_by_start.get(&record.address) else {
                    return Err(PipelineFailure::new(
                        "KeyNotFoundException",
                        "selected 已按边界过滤，此处不可达。",
                    ));
                };
                // C#: `checked((int)boundary.Size)` — overflow surfaces as
                // OverflowException and lands in the per-method catch below.
                let size = match i32::try_from(boundary.size()) {
                    Ok(size) => size,
                    Err(_) => {
                        return Err(PipelineFailure::new(
                            "OverflowException",
                            "算术运算导致溢出。",
                        ));
                    }
                };
                let bytes = match image.read_bytes(boundary.start_address, size) {
                    Ok(bytes) => bytes.to_vec(),
                    Err(error) => {
                        return Err(PipelineFailure::new(
                            error_type_name(&error),
                            error.to_string(),
                        ));
                    }
                };
                let request = MethodAnalysisRequest {
                    method: record.method(),
                    entry_address: record.address,
                    bytes,
                    abi: TargetAbi::aapcs64(),
                    fact_context: Some(fact_context.clone()),
                };
                pipeline.analyze(&request)
            })();

            match outcome {
                Err(failure) if failure.type_name == "OperationCanceledException" => {
                    // C# `catch (Exception exception) when (exception is not
                    // OperationCanceledException)`: cancellation from inside
                    // `pipeline.Analyze(request, cancellationToken)` propagates
                    // and aborts the whole run instead of becoming a
                    // benchmark-error metric row.
                    return Err(BenchmarkError::Cancelled);
                }
                Err(failure) => {
                    // catch (Exception exception) when (exception is not OperationCanceledException)
                    method_metrics.push(MethodVerificationMetrics::new(
                        format!(
                            "{} [benchmark-error:{}]",
                            record.method(),
                            failure.type_name
                        ),
                        1,
                        0,
                        1,
                        0,
                        0,
                        1,
                        true,
                        0,
                        true,
                    ));
                    continue;
                }
                Ok(analysis) => {
                    let measured = MethodVerifier::verify(&analysis.machine);
                    let represented =
                        count_represented_machine_edges(&analysis.machine, &analysis.semantic);
                    let complete_edges = analysis
                        .structured
                        .edge_coverage
                        .as_ref()
                        .is_some_and(|report| report.is_complete())
                        && represented == measured.control_flow_edges;
                    let metric = MethodVerificationMetrics::new(
                        measured.method.clone(),
                        measured.decoded_instructions,
                        measured.accounted_instructions,
                        measured.opaque_instructions,
                        measured.control_flow_edges,
                        measured.unknown_indirect_edges,
                        measured.diagnostics,
                        measured.has_silent_instruction_loss,
                        if complete_edges {
                            represented
                        } else {
                            represented.min(measured.control_flow_edges)
                        },
                        !complete_edges && measured.control_flow_edges > 0,
                    );
                    method_metrics.push(metric.clone());
                    decoded += metric.decoded_instructions;
                    accounted += metric.accounted_instructions;
                    opaque += metric.opaque_instructions;
                    edges += metric.control_flow_edges;
                    covered_edges += if complete_edges {
                        metric.control_flow_edges
                    } else {
                        0
                    };
                    let branch = branch_metrics(&analysis.machine);
                    conditional_branches += branch.0;
                    verified_polarities += branch.1;
                    let call = call_metrics(&analysis.machine, &known_call_targets);
                    calls += call.0;
                    resolved_calls += call.1;
                    let semantic = semantic_metrics(
                        &analysis.machine,
                        &analysis.ssa,
                        &analysis.semantic,
                        &adapters,
                    );
                    field_references += semantic.field_references;
                    resolved_fields += semantic.resolved_fields;
                    string_references += semantic.string_references;
                    resolved_strings += semantic.resolved_strings;
                    typed_values += semantic.typed_values;
                    values += semantic.values;
                    helper_predictions += semantic.helper_predictions;
                    verified_helpers += semantic.verified_helpers;

                    let syntax_is_clean =
                        CSharpSyntaxAudit::analyze(&analysis.emission.source).is_empty();
                    let roslyn_is_clean = CSharpCompilationAudit::is_structurally_clean(
                        &analysis.emission.source,
                        &analysis.emission.intrinsic_support,
                    );
                    syntax_clean += syntax_is_clean as i32;
                    roslyn_clean += roslyn_is_clean as i32;
                    match analysis.structured.fallback {
                        StructuringFallback::Structured => structured += 1,
                        // 支配树结构化同属显式控制流回退：合流点仍是 goto。
                        StructuringFallback::Goto | StructuringFallback::DominatorTree => {
                            gotos += 1
                        }
                    }

                    let second =
                        CSharpEmitter::new(None, None, None, None, None).emit(&analysis.structured);
                    let is_deterministic = emission_equal(&analysis.emission, &second);
                    deterministic += is_deterministic as i32;
                    let has_errors = analysis
                        .diagnostics
                        .items()
                        .iter()
                        .any(|item| item.severity == DiagnosticSeverity::Error);
                    if !metric.has_silent_instruction_loss
                        && metric.opaque_instructions == 0
                        && metric.unknown_indirect_edges == 0
                        && complete_edges
                        && syntax_is_clean
                        && roslyn_is_clean
                        && is_deterministic
                        && !has_errors
                    {
                        fully_recovered += 1;
                    }

                    let artifact = EmittedMethodArtifact::new(
                        record.method(),
                        analysis.emission.source.clone(),
                    );
                    if recall_addresses.contains(&record.address) {
                        recall_artifacts.push(artifact.clone());
                    }
                    artifacts.push(artifact);
                }
            }
        }

        let source_recall = SourceRecallOracle::measure(
            &configuration.game,
            std::path::Path::new(&configuration.reference_source_root),
            &recall_artifacts,
        )
        .map_err(BenchmarkError::message)?;
        let profile = profile_evaluation.profile.clone().unwrap_or_else(|| {
            SourceProfileAcceptanceMetrics::new8(
                configuration.game.clone(),
                0,
                0,
                0,
                0,
                0,
                global_metadata.version(),
                String::new(),
            )
        });

        let metadata_metrics = MetadataRecoveryMetrics::new(
            configuration.game.clone(),
            global_metadata.tables().len() as i32,
            global_metadata.tables().len() as i32,
            facts.types().len() as i32,
            facts.methods().len() as i32,
            facts.fields().len() as i32,
            profile_evaluation.registration_checked,
            profile_evaluation.registration_accepted,
            facts.conflicts().len() as i32,
        );
        let runtime_fingerprint =
            if is_non_blank(configuration.runtime_fact_evidence_path.as_deref()) {
                BenchmarkArtifacts::compute_input_fingerprint(
                    &[PathBuf::from(
                        configuration.runtime_fact_evidence_path.clone().unwrap(),
                    )],
                    None,
                    self.sha256.as_ref(),
                )
                .map_err(BenchmarkError::message)?
            } else {
                String::new()
            };

        Ok(GameBenchmarkResult {
            coverage: CoverageMetrics::new(
                configuration.game.clone(),
                fully_recovered,
                selected.len() as i32,
            ),
            recall: source_recall,
            profile,
            metadata: metadata_metrics,
            arm: ArmRecoveryMetrics::new(
                configuration.game.clone(),
                selected.len() as i32,
                decoded,
                accounted,
                opaque,
                edges,
                covered_edges,
                conditional_branches,
                verified_polarities,
                calls,
                resolved_calls,
            ),
            semantics: SemanticRecoveryMetrics::new10(
                configuration.game.clone(),
                field_references,
                resolved_fields,
                string_references,
                resolved_strings,
                typed_values,
                values,
                helper_predictions,
                verified_helpers,
                (helper_predictions - verified_helpers).max(0),
            )
            .with_runtime_evidence_fingerprint(runtime_fingerprint),
            emission: EmissionQualityMetrics::new(
                configuration.game.clone(),
                artifacts.len() as i32,
                syntax_clean,
                roslyn_clean,
                structured,
                gotos,
                dispatchers,
                deterministic,
            ),
            methods: method_metrics,
        })
    }
}

/// C# 私有 `record GameBenchmarkResult(...)` 的 Rust 形状（七个指标记录 + 方法行）。
struct GameBenchmarkResult {
    coverage: CoverageMetrics,
    recall: crate::verification::verification_models::SourceRecallMetrics,
    profile: SourceProfileAcceptanceMetrics,
    metadata: MetadataRecoveryMetrics,
    arm: ArmRecoveryMetrics,
    semantics: SemanticRecoveryMetrics,
    emission: EmissionQualityMetrics,
    methods: Vec<MethodVerificationMetrics>,
}

/// `SemanticRecoveryMetrics` 的 C# 命名参数构造点（`RuntimeEvidenceFingerprint:`）
/// 在 Rust 落盘版是第十一字段——以 with-Setter 收口该瞬态构造。
trait WithRuntimeFingerprint {
    fn with_runtime_evidence_fingerprint(self, fingerprint: String) -> Self;
}

impl WithRuntimeFingerprint for SemanticRecoveryMetrics {
    fn with_runtime_evidence_fingerprint(mut self, fingerprint: String) -> Self {
        self.runtime_evidence_fingerprint = fingerprint;
        self
    }
}

fn is_non_blank(value: Option<&str>) -> bool {
    value.is_some_and(|text| !text.trim().is_empty())
}

fn result_profile_of<'a>(
    profiles: &'a BTreeMap<String, SourceProfileAcceptanceMetrics>,
    game: &str,
) -> &'a SourceProfileAcceptanceMetrics {
    profiles.get(game).expect("本轮已插入")
}

fn error_type_name(error: &khymics_frontend::binary::error::BinaryImageError) -> &'static str {
    // C# `exception.GetType().Name` for the `ElfImage.ReadBytes` failure
    // surface: its `InvalidDataException` / `ArgumentOutOfRangeException` /
    // `OverflowException` throws map 1:1 onto the `BinaryImageError`
    // variants (see that enum's doc comments).
    use khymics_frontend::binary::error::BinaryImageError;
    match error {
        BinaryImageError::InvalidData(_) => "InvalidDataException",
        BinaryImageError::Overflow => "OverflowException",
        BinaryImageError::ArgumentOutOfRange(_) => "ArgumentOutOfRangeException",
        BinaryImageError::Io(_) => "IOException",
    }
}

fn emission_equal(left: &CSharpEmission, right: &CSharpEmission) -> bool {
    // CSharpEmission 在 C# 是 record（值相等），落盘版未派生 PartialEq，
    // 按四字段逐一比较复刻 record 相等语义。
    left.source == right.source
        && left.intrinsic_support == right.intrinsic_support
        && left.facts_json == right.facts_json
        && left.diagnostics_json == right.diagnostics_json
}

/// C# `MergeHelperBindings(left, right)`：按 distinct 地址依次并左右两份绑定。
fn merge_helper_bindings(
    left: &HelperAddressBindingTable,
    right: &HelperAddressBindingTable,
) -> HelperAddressBindingTable {
    let mut seen: HashSet<u64> = HashSet::new();
    let mut merged: Vec<khymics_passes::semantics::runtime_operations::HelperAddressBinding> =
        Vec::new();
    for address in left.addresses().chain(right.addresses()) {
        if !seen.insert(address) {
            continue;
        }
        merged.extend(left.get_bindings(address).iter().cloned());
        merged.extend(right.get_bindings(address).iter().cloned());
    }
    HelperAddressBindingTable::new(merged)
}

/// NOTE(port): `script_method_clones` 当前仍用本地 `ScriptMethodRecord` 副本
/// （见其文件头）；catalog 记录逐字同名字段，故在此单点互转。catalog 波次以规范
/// 记录替换 clones 本地副本后，此转换函数应删除、调用点改直传。
fn to_clone_record(
    record: &ScriptMethodRecord,
) -> crate::benchmarking::script_method_clones::ScriptMethodRecord {
    let mut converted = crate::benchmarking::script_method_clones::ScriptMethodRecord::new(
        record.address,
        record.name.clone(),
        record.signature.clone(),
        record.token,
        record.image_name.clone(),
    );
    converted = converted.with_type_signature(record.type_signature.clone());
    converted = converted.with_method_definition_index(record.method_definition_index);
    converted = converted.with_class_arguments(record.class_arguments.clone());
    converted = converted.with_method_arguments(record.method_arguments.clone());
    converted
}

fn enumerate_cs_files(root: &std::path::Path) -> Result<Vec<PathBuf>, BenchmarkError> {
    let mut out = Vec::new();
    collect_cs_files(root, &mut out)?;
    Ok(out)
}

fn collect_cs_files(dir: &std::path::Path, out: &mut Vec<PathBuf>) -> Result<(), BenchmarkError> {
    let entries = std::fs::read_dir(dir)
        .map_err(|e| BenchmarkError::message(format!("枚举参考源码目录失败：{e}")))?;
    for entry in entries {
        let entry = entry.map_err(|e| BenchmarkError::message(e.to_string()))?;
        let path = entry.path();
        if path.is_dir() {
            collect_cs_files(&path, out)?;
        } else if path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("cs"))
        {
            // C# `Directory.EnumerateFiles(root, "*.cs", AllDirectories)`:
            // the Win32 file-name match is case-insensitive, so `.CS`
            // files count as reference inputs too.
            out.push(path);
        }
    }
    Ok(())
}

/// C# `BranchMetrics(MachineMethod)`：条件分支总数与极性已验证数。
fn branch_metrics(method: &MachineMethod) -> (i32, i32) {
    let mut total: i32 = 0;
    let mut verified: i32 = 0;
    for block in method.blocks.values() {
        for operation in &block.operations {
            if operation.opcode != MachineOpcode::ConditionalBranch {
                continue;
            }
            total += 1;
            let Some(mnemonic) = operation.attributes.get("mnemonic").map(|v| v.as_ref()) else {
                continue;
            };
            if !matches!(mnemonic, "cbz" | "cbnz" | "tbz" | "tbnz") && !mnemonic.starts_with("b.") {
                continue;
            }
            let Some(target_text) = operation.attributes.get("target").map(|v| v.as_ref()) else {
                continue;
            };
            let Some(expected_true) = try_hex(target_text) else {
                continue;
            };
            let expected_false = match operation
                .address
                .checked_add(operation.instruction_size as u64)
            {
                Some(value) => value,
                None => continue,
            };
            let true_edges: Vec<&ControlFlowEdge> = block
                .successors
                .iter()
                .filter(|edge| edge.kind == ControlFlowEdgeKind::True)
                .collect();
            let false_edges: Vec<&ControlFlowEdge> = block
                .successors
                .iter()
                .filter(|edge| edge.kind == ControlFlowEdgeKind::False)
                .collect();
            if true_edges.len() == 1
                && false_edges.len() == 1
                && edge_targets(method, true_edges[0], expected_true)
                && edge_targets(method, false_edges[0], expected_false)
            {
                verified += 1;
            }
        }
    }
    (total, verified)
}

fn edge_targets(method: &MachineMethod, edge: &ControlFlowEdge, expected: u64) -> bool {
    edge.native_target == Some(expected)
        || edge.target.is_some_and(|target| {
            method
                .blocks
                .get(&target)
                .is_some_and(|block| block.start_address == expected)
        })
}

/// C# `CallMetrics(MachineMethod, knownTargets, image)`（`image` 在 C# 里被
/// `_ = image;` 显式弃用，故不保留参数）。
fn call_metrics(method: &MachineMethod, known_targets: &HashSet<u64>) -> (i32, i32) {
    let mut total: i32 = 0;
    let mut resolved: i32 = 0;
    for block in method.blocks.values() {
        for operation in &block.operations {
            if !matches!(
                operation.opcode,
                MachineOpcode::Call | MachineOpcode::TailCall
            ) {
                continue;
            }
            total += 1;
            // 只统计真实命中已知托管方法或运行时 helper 绑定的调用目标，
            // 禁止把“落在任意可执行段内”的未解析地址伪装成已解析调用。
            let hit = operation
                .attributes
                .get("target")
                .and_then(|target| try_hex(target))
                .is_some_and(|address| known_targets.contains(&address));
            if hit {
                resolved += 1;
            }
        }
    }
    (total, resolved)
}

/// C# 私有 `record SemanticMetricValues(...)` 的 Rust 形状。
struct SemanticMetricValues {
    field_references: i32,
    resolved_fields: i32,
    string_references: i32,
    resolved_strings: i32,
    typed_values: i32,
    values: i32,
    helper_predictions: i32,
    verified_helpers: i32,
}

/// C# `SemanticMetrics(machine, ssa, semantic, adapters)`。
fn semantic_metrics(
    machine: &MachineMethod,
    ssa: &SsaMethod,
    semantic: &SemanticMethod,
    adapters: &FactDbSemanticAdapters,
) -> SemanticMetricValues {
    let memory_field_operations: Vec<&khymics_core::ir::MachineOperation> = machine
        .blocks
        .values()
        .flat_map(|block| block.operations.iter())
        .filter(|operation| {
            matches!(operation.opcode, MachineOpcode::Load | MachineOpcode::Store)
                && operation.memory_region == Some(MemoryRegion::UnknownHeap)
                && operation.attributes.contains_key("displacement")
        })
        .collect();
    let expressions: Vec<&SemanticExpression> = semantic
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .flat_map(|statement| statement_expressions(statement))
        .collect();
    let resolved_field_addresses: HashSet<u64> = expressions
        .iter()
        .filter(|expr| matches!(expr.kind, SemanticExpressionKind::Field { .. }))
        .flat_map(|expr| instruction_addresses(&expr.evidence))
        .collect();
    let resolved_fields = memory_field_operations
        .iter()
        .filter(|operation| {
            instruction_addresses(&operation.evidence)
                .iter()
                .any(|address| resolved_field_addresses.contains(address))
        })
        .count() as i32;

    let string_operations: Vec<&khymics_core::ir::SsaOperation> = ssa
        .blocks
        .values()
        .flat_map(|block| block.operations.iter())
        .filter(|operation| {
            adapters
                .resolve_usage(ssa, operation)
                .is_some_and(|usage| usage.value.kind == MetadataUsageKind::StringLiteral)
        })
        .collect();
    let resolved_string_addresses: HashSet<u64> = expressions
        .iter()
        .filter(|expr| {
            matches!(
                &expr.kind,
                SemanticExpressionKind::Constant {
                    value: ConstValue::Str(_),
                    ..
                }
            )
        })
        .flat_map(|expr| instruction_addresses(&expr.evidence))
        .collect();
    let resolved_strings = string_operations
        .iter()
        .filter(|operation| {
            instruction_addresses(&operation.evidence)
                .iter()
                .any(|address| resolved_string_addresses.contains(address))
        })
        .count() as i32;

    let helper_expressions: Vec<&SemanticExpression> = expressions
        .into_iter()
        .filter(|expr| match &expr.kind {
            SemanticExpressionKind::NewObject { .. } | SemanticExpressionKind::NewArray { .. } => {
                true
            }
            SemanticExpressionKind::Call { dispatch, .. } => *dispatch == CallDispatch::Recovered,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.starts_with("il2cpp."),
            _ => false,
        })
        .collect();
    let verified_helpers = helper_expressions
        .iter()
        .filter(|expr| {
            expr.evidence.items().iter().any(|item| {
                item.source_kind == EvidenceSourceKind::Dynamic
                    && item.confidence == EvidenceConfidence::Fact
            })
        })
        .count() as i32;

    SemanticMetricValues {
        field_references: memory_field_operations.len() as i32,
        resolved_fields,
        string_references: string_operations.len() as i32,
        resolved_strings,
        typed_values: ssa
            .values
            .values()
            .filter(|value| {
                !matches!(
                    value.ty,
                    TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
                )
            })
            .count() as i32,
        values: ssa.values.len() as i32,
        helper_predictions: helper_expressions.len() as i32,
        verified_helpers,
    }
}

/// C# `InstructionAddresses(EvidenceSet)`：Distinct 的指令证据起始地址。
fn instruction_addresses(evidence: &EvidenceSet) -> HashSet<u64> {
    evidence
        .items()
        .iter()
        .filter(|item| item.source_kind == EvidenceSourceKind::Instruction)
        .filter_map(|item| item.address_start)
        .collect()
}

/// C# `Expressions(SemanticStatement)`：仅下列语句形态贡献表达式（其余空）。
fn statement_expressions(
    statement: &khymics_core::ir::SemanticStatement,
) -> Vec<&SemanticExpression> {
    let mut out = Vec::new();
    match &statement.kind {
        SemanticStatementKind::Assign { target, value } => {
            push_descendants(target, &mut out);
            push_descendants(value, &mut out);
        }
        SemanticStatementKind::Expression { value } => push_descendants(value, &mut out),
        SemanticStatementKind::Return { value: Some(value) } => push_descendants(value, &mut out),
        SemanticStatementKind::Throw { value, .. } => push_descendants(value, &mut out),
        SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
            for argument in arguments.iter() {
                push_descendants(argument, &mut out);
            }
        }
        SemanticStatementKind::ConditionalBranch { condition, .. } => {
            push_descendants(condition, &mut out)
        }
        SemanticStatementKind::IndirectBranch { target } => push_descendants(target, &mut out),
        _ => {}
    }
    out
}

/// C# `Descendants(SemanticExpression)`：先产自身、再按 C# switch 的子表递归。
/// NewArray 的 C# `Operands` 在落盘版对应 `length + extra_lengths + elements`
/// （裸字节 `raw_byte_elements` 无表达式子项，不计）。
fn push_descendants<'a>(expression: &'a SemanticExpression, out: &mut Vec<&'a SemanticExpression>) {
    out.push(expression);
    match &expression.kind {
        SemanticExpressionKind::Binary { left, right, .. } => {
            push_descendants(left, out);
            push_descendants(right, out);
        }
        SemanticExpressionKind::Unary { operand, .. } => push_descendants(operand, out),
        SemanticExpressionKind::Call {
            arguments,
            receiver,
            ..
        } => {
            for argument in arguments.iter() {
                push_descendants(argument, out);
            }
            if let Some(receiver) = receiver {
                push_descendants(receiver, out);
            }
        }
        SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } => push_descendants(receiver, out),
        SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            ..
        } => {
            push_descendants(array, out);
            push_descendants(index, out);
            if let Some(second) = second {
                push_descendants(second, out);
            }
        }
        SemanticExpressionKind::NewObject { arguments, .. } => {
            for argument in arguments.iter() {
                push_descendants(argument, out);
            }
        }
        SemanticExpressionKind::NewArray {
            length,
            extra_lengths,
            elements,
            ..
        } => {
            push_descendants(length, out);
            for extra in extra_lengths.iter() {
                push_descendants(extra, out);
            }
            for element in elements.iter() {
                push_descendants(element, out);
            }
        }
        SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
            for argument in arguments.iter() {
                push_descendants(argument, out);
            }
        }
        _ => {}
    }
}

/// C# `CountRepresentedMachineEdges(MachineMethod, SemanticMethod)`。
fn count_represented_machine_edges(machine: &MachineMethod, semantic: &SemanticMethod) -> i32 {
    let graph = ControlFlowGraph::build(semantic, None);
    let machine_blocks: HashSet<i32> = machine.blocks.keys().map(|block| block.0).collect();
    let mut count: i32 = 0;
    for block in machine.blocks.values() {
        for edge in &block.successors {
            if is_represented(edge, &graph, &machine_blocks) {
                count += 1;
            }
        }
    }
    count
}

/// C# `IsRepresented(edge, graph, machineBlocks)`。
fn is_represented(
    edge: &ControlFlowEdge,
    graph: &ControlFlowGraph,
    machine_blocks: &HashSet<i32>,
) -> bool {
    let Some(target) = edge.target else {
        return edge.kind == ControlFlowEdgeKind::Indirect
            && graph.nodes().get(&edge.source.0).is_some_and(|source| {
                StructuredStatementFactory::terminator(&source.block).is_some_and(|statement| {
                    matches!(statement.kind, SemanticStatementKind::IndirectBranch { .. })
                })
            });
    };
    let expected_kind = match edge.kind {
        ControlFlowEdgeKind::True => Some(StructuredEdgeKind::True),
        ControlFlowEdgeKind::False => Some(StructuredEdgeKind::False),
        ControlFlowEdgeKind::FallThrough | ControlFlowEdgeKind::Direct => {
            Some(StructuredEdgeKind::Direct)
        }
        _ => None,
    };
    let Some(expected_kind) = expected_kind else {
        return false;
    };
    let Some(source_node) = graph.nodes().get(&edge.source.0) else {
        return false;
    };
    let candidates: Vec<i32> = source_node
        .successors()
        .iter()
        .filter(|candidate| candidate.kind == expected_kind)
        .map(|candidate| candidate.target)
        .collect();
    for candidate in candidates {
        let mut current = candidate;
        let mut visited: HashSet<i32> = HashSet::new();
        while visited.insert(current) {
            if current == target.0 {
                return true;
            }
            if machine_blocks.contains(&current) {
                break;
            }
            let Some(synthetic) = graph.nodes().get(&current) else {
                break;
            };
            let direct: Vec<i32> = synthetic
                .successors()
                .iter()
                .filter(|item| item.kind == StructuredEdgeKind::Direct)
                .map(|item| item.target)
                .collect();
            if direct.len() != 1 {
                break;
            }
            current = direct[0];
        }
    }
    false
}

/// C# `TryHex(string, out ulong)`：可选 `0x` 前缀 + `AllowHexSpecifier` 解析。
fn try_hex(value: &str) -> Option<u64> {
    let text = if value.len() >= 2 && value[..2].eq_ignore_ascii_case("0x") {
        &value[2..]
    } else {
        value
    };
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    u64::from_str_radix(text, 16).ok()
}
