//! Port of `Khymics.Decompiler/Pipeline/PipelineContracts.cs`（管线阶段契约）。
//!
//! NOTE(port): C# 接口直接抛异常（`OperationCanceledException` /
//! `NotSupportedException` 等）；Rust 侧统一收口为 [`PipelineError`]，
//! 取消与其它失败可区分（`DecompilerPipeline` 的特化回退逻辑依赖这一点）。
//! `FactContext` 在 C# 是 `object?`，此处为 `Arc<dyn Any + Send + Sync>`，
//! 正文由 `Arm64AnalysisContextSeam` 之外的真实
//! `Arm64AnalysisContext`（见 `arm64_machine_analysis_stage`）占据，
//! 经 [`MethodAnalysisRequest::arm64_context`] 向下转型。
//! 原创各阶段（`DefaultSemanticAnalysisStage` 等并行波次）以本文件
//! 的 trait 为准编码：方法名 snake_case、类型名与 C# 接口同名。

use std::any::Any;
use rustc_hash::FxHashSet as HashSet;
use std::fmt;
use std::sync::{Arc, Mutex};

use khymics_core::FxIndexMap as IndexMap;
use khymics_core::ir::{MachineMethod, SemanticMethod, SsaMethod, SsaOperation};
use khymics_core::model::{CancellationError, CancellationToken, MethodKey, MethodUnit, TargetAbi};
use khymics_emit::csharp_emitter::CSharpEmission;
use khymics_frontend::disasm::instruction_substitution::InstructionSubstitution;
use khymics_frontend::disasm::tail_unmerging::TailUnmergePlan;
use khymics_passes::analysis::byte_partitioned_memory_ssa::BytePartitionedMemorySsa;
use khymics_passes::analysis::invariant_verifier::VerificationResult;
use khymics_passes::analysis::memory_ssa_models::MemorySsaResult;
use khymics_passes::analysis::origins::MethodOriginState;
use khymics_passes::analysis::ssa_liveness_analysis::SsaLivenessResult;
use khymics_passes::analysis::ssa_pass_infrastructure::SsaPassRunReport;
use khymics_passes::semantics::delegate_types::IDelegateTypeLookup;
use khymics_passes::structuring::structured_ast::StructuredMethod;

use crate::pipeline::arm64_machine_analysis_stage::Arm64AnalysisContext;

/// 管线失败面（C# 异常的 Rust 收口）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PipelineError {
    /// `OperationCanceledException`（含可选取消原因）。
    Cancelled(Option<Arc<str>>),
    /// `NotSupportedException`。
    NotSupported(String),
    /// 其它异常：`type_name` 是 C# `exception.GetType().Name` 的等价物。
    Failed { type_name: String, message: String },
}

impl PipelineError {
    pub fn cancelled(reason: Option<Arc<str>>) -> Self {
        PipelineError::Cancelled(reason)
    }

    pub fn not_supported(message: impl Into<String>) -> Self {
        PipelineError::NotSupported(message.into())
    }

    pub fn failed(type_name: impl Into<String>, message: impl Into<String>) -> Self {
        PipelineError::Failed {
            type_name: type_name.into(),
            message: message.into(),
        }
    }

    /// C# `exception is OperationCanceledException`。
    pub fn is_cancelled(&self) -> bool {
        matches!(self, PipelineError::Cancelled(_))
    }

    /// 拼进诊断文本的 `"{TypeName}: {Message}"` 面（C# 特化回退诊断用）。
    pub fn type_and_message(&self) -> (String, String) {
        match self {
            PipelineError::Cancelled(_) => (
                "OperationCanceledException".to_string(),
                "The operation was canceled.".to_string(),
            ),
            PipelineError::NotSupported(message) => {
                ("NotSupportedException".to_string(), message.clone())
            }
            PipelineError::Failed { type_name, message } => (type_name.clone(), message.clone()),
        }
    }
}

impl fmt::Display for PipelineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (type_name, message) = self.type_and_message();
        write!(f, "{type_name}: {message}")
    }
}

impl std::error::Error for PipelineError {}

impl From<CancellationError> for PipelineError {
    fn from(error: CancellationError) -> Self {
        match error {
            CancellationError::Cancelled => PipelineError::Cancelled(None),
            CancellationError::CancelledWithReason(reason) => {
                PipelineError::Cancelled(Some(reason))
            }
        }
    }
}

pub type PipelineResult<T> = Result<T, PipelineError>;

/// `CancellationToken.ThrowIfCancellationRequested()` 的管线版便捷面。
pub fn throw_if_cancelled(token: &CancellationToken) -> PipelineResult<()> {
    token
        .throw_if_cancellation_requested()
        .map_err(PipelineError::from)
}

/// 一次方法分析的请求（C# `MethodAnalysisRequest` 记录，含 init 面 `Origins` 与 `Export`）。
///
/// `Export` 语义（记录注释逐字保留）：这次分析的结果会结构化并发射出来。
/// 为反内联模板、访问器、闭包等取被调方语义 IR 的分析为假：那些方法体不出现在
/// 导出里，残留不必交给本地模型。
#[derive(Clone)]
pub struct MethodAnalysisRequest {
    pub method: MethodKey,
    pub entry_address: u64,
    pub bytes: Arc<[u8]>,
    pub abi: TargetAbi,
    pub fact_context: Option<Arc<dyn Any + Send + Sync>>,
    pub export: bool,
    /// 这一次分析的来源事实与定性（管线在分析开始时建，各阶段共用同一份）。
    /// 没有（不经管线直接调某个阶段）时各阶段现算。
    pub origins: Option<Arc<Mutex<MethodOriginState>>>,
}

impl MethodAnalysisRequest {
    /// C# 记录主构造 `(Method, EntryAddress, Bytes, Abi, FactContext = null, Export = true)`。
    pub fn new(
        method: MethodKey,
        entry_address: u64,
        bytes: impl Into<Arc<[u8]>>,
        abi: TargetAbi,
    ) -> Self {
        Self {
            method,
            entry_address,
            bytes: bytes.into(),
            abi,
            fact_context: None,
            export: true,
            origins: None,
        }
    }

    /// C# `request with { FactContext = ... }` 的等价面。
    pub fn with_fact_context(mut self, fact_context: Option<Arc<dyn Any + Send + Sync>>) -> Self {
        self.fact_context = fact_context;
        self
    }

    /// C# `request with { Origins = ... }` 的等价面。
    pub fn with_origins(mut self, origins: Option<Arc<Mutex<MethodOriginState>>>) -> Self {
        self.origins = origins;
        self
    }

    pub fn set_fact_context(&mut self, fact_context: Option<Arc<dyn Any + Send + Sync>>) {
        self.fact_context = fact_context;
    }

    /// 取回 `Arm64AnalysisContext`（`FactContext as Arm64AnalysisContext` 的等价面）。
    pub fn arm64_context(&self) -> Option<Arc<Arm64AnalysisContext>> {
        let fact_context = self.fact_context.clone()?;
        fact_context.downcast::<Arm64AnalysisContext>().ok()
    }

    /// 锁住共享的来源状态（供阶段规划方以 `&mut MethodOriginState` 入参消费）。
    pub fn lock_origins(&self) -> Option<std::sync::MutexGuard<'_, MethodOriginState>> {
        self.origins.as_ref().map(|origins| {
            origins
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
        })
    }
}

/// C# `IMachineAnalysisStage`。
pub trait IMachineAnalysisStage: Send + Sync {
    fn analyze(
        &self,
        request: &MethodAnalysisRequest,
        cancellation_token: &CancellationToken,
    ) -> PipelineResult<MachineMethod>;
}

/// C# `SsaPipelineResult` 记录（详细 SSA 构建结果；`Memory` / `Liveness`
/// 在 C# 快路径以 `null!` 占位，Rust 侧收口为 `Option`）。
/// `partitioned_memory` 在 C# 挂在 `SsaMethod.PartitionedMemory` 上；Rust 的
/// `SsaMethod`（core IR）无此载体，故随详细结果传递、由管线喂给语义阶段的
/// 联合求解（见 `ISemanticAnalysisStage::lower` 的形参）。
pub struct SsaPipelineResult {
    pub method: SsaMethod,
    pub memory: Option<MemorySsaResult>,
    pub liveness: Option<SsaLivenessResult>,
    pub passes: SsaPassRunReport,
    pub scalar_verification: VerificationResult,
    pub memory_verification: VerificationResult,
    /// 7 分区字节精确 MemorySSA。
    pub partitioned_memory: BytePartitionedMemorySsa,
}

/// C# `ISsaAnalysisStage`。
pub trait ISsaAnalysisStage: Send + Sync {
    fn build(
        &self,
        method: &MachineMethod,
        cancellation_token: &CancellationToken,
    ) -> PipelineResult<SsaPipelineResult>;

    /// C# 的内部重载 `Build(machine, token, tombstoneForwarded)`：特化循环期间
    /// 以假值构造（仍转发读回使用、不置空栈读写）。非默认阶段忽略该标志、
    /// 等同于 [`ISsaAnalysisStage::build`]（与 C# 管线对非 `DefaultSsaAnalysisStage`
    /// 直接调 `Build` 的行为等价）；`DefaultSsaAnalysisStage` 覆写本方法。
    fn build_tombstone_forwarded(
        &self,
        method: &MachineMethod,
        cancellation_token: &CancellationToken,
        tombstone_forwarded: bool,
    ) -> PipelineResult<SsaPipelineResult> {
        let _ = tombstone_forwarded;
        self.build(method, cancellation_token)
    }
}

/// C# `ISemanticAnalysisStage`。
///
/// 规划面（`supports_specialization_planning` / `plan_specialization` /
/// `plan_unmerge` / `delegate_facts`）对应 C# 管线对
/// `DefaultSemanticAnalysisStage` 的向下转型调用：默认阶段三者皆不提供
/// （返回空 / `None`），`DefaultSemanticAnalysisStage` 覆写为真并实现规划。
pub trait ISemanticAnalysisStage: Send + Sync {
    fn lower(
        &self,
        method: &SsaMethod,
        request: &MethodAnalysisRequest,
        partitioned_memory: Option<&Arc<BytePartitionedMemorySsa>>,
        cancellation_token: &CancellationToken,
    ) -> PipelineResult<SemanticMethod>;

    /// 提升缓存里这个入口地址已经有的语义体（顶层分析复用，省掉整套语义阶段）。
    fn lifted_semantic(&self, _address: u64) -> Option<SemanticMethod> {
        None
    }

    /// C# `(semantic as DefaultSemanticAnalysisStage)?.DelegateFacts`：
    /// 「是不是委托、Invoke 几个形参」按元数据答的事实面。
    fn delegate_facts(&self) -> Option<Arc<dyn IDelegateTypeLookup>> {
        None
    }

    /// 是否具备运行时特化 / 拆尾规划能力（C# `semantic is DefaultSemanticAnalysisStage`）。
    fn supports_specialization_planning(&self) -> bool {
        false
    }

    /// C# `DefaultSemanticAnalysisStage.PlanSpecialization` 的 trait 面：
    /// 在刚建出的 SSA 上找可特化的指令，返回方案（键 = 指令身份）。
    /// `address_of` 与 C# 的 `Func<SsaOperation, ulong?>` 同义；
    /// `unsettled` 收集定不下来的并入点；`kept_in_memory` 是换不成寄存器搬运
    /// 的访存身份集合（只读）。
    #[allow(clippy::too_many_arguments)]
    fn plan_specialization(
        &self,
        _ssa: &SsaMethod,
        _address_of: &dyn Fn(&SsaOperation) -> Option<u64>,
        _specialized: bool,
        _state: Option<&mut MethodOriginState>,
        _cell_register: i32,
        _unsettled: &mut HashSet<u64>,
        _kept_in_memory: &HashSet<u64>,
    ) -> IndexMap<u64, InstructionSubstitution> {
        IndexMap::default()
    }

    /// C# `DefaultSemanticAnalysisStage.PlanUnmerge` 的 trait 面：
    /// 在刚建出的 SSA 上找被合并的尾巴，返回拆尾方案（没有则 `None`）。
    fn plan_unmerge(
        &self,
        _ssa: &SsaMethod,
        _instruction_budget: i32,
        _block_budget: i32,
        _state: Option<&mut MethodOriginState>,
    ) -> Option<TailUnmergePlan> {
        None
    }
}

/// C# `IStructuringStage`。
pub trait IStructuringStage: Send + Sync {
    fn structure(
        &self,
        method: &SemanticMethod,
        cancellation_token: &CancellationToken,
    ) -> PipelineResult<StructuredMethod>;
}

/// C# `MethodAnalysisResult(Unit, Emission)`；`Unit` 的结构化槽以
/// `MethodUnit<StructuredMethod>` 具现化（见 core 的 `MethodUnit` NOTE）。
pub struct MethodAnalysisResult {
    pub unit: MethodUnit<StructuredMethod>,
    pub emission: CSharpEmission,
}

impl MethodAnalysisResult {
    pub fn new(unit: MethodUnit<StructuredMethod>, emission: CSharpEmission) -> Self {
        Self { unit, emission }
    }
}
