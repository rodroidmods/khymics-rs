//! Port of `Khymics.Decompiler/Pipeline/Arm64MachineAnalysisStage.cs`。
//!
//! NOTE(port): C# 的 `decoder` 形参是 `IInstructionDecoder`、默认解码器在
//! 调用点装配（`LayeredBenchmarkRunner` 用 Capstone 版）。Rust 侧统一取
//! `Arc<dyn IInstructionDecoder + Send + Sync>`；无参构造用
//! `khymics_frontend::disasm::exarmo::ExarmoArm64Decoder`（纯 Rust 解码器，
//! 见前端的 exarmo 模块 NOTE），`RawArm64Decoder` 可作离线回退注入。

use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::MachineMethod;
use khymics_core::model::{CancellationToken, TargetArchitecture};
use khymics_frontend::disasm::arm64_control_flow_graph::ControlFlowGraphOptions;
use khymics_frontend::disasm::arm64_lift_context::EmptyRetCallKind;
use khymics_frontend::disasm::arm64_lifter::Arm64Lifter;
use khymics_frontend::disasm::exarmo::ExarmoArm64Decoder;
use khymics_frontend::disasm::instruction_model::IInstructionDecoder;
use khymics_frontend::disasm::instruction_substitution::{
    InstructionSubstitution, InstructionSubstitutions,
};
use khymics_frontend::disasm::method_boundaries::IMethodBoundaryProvider;
use khymics_frontend::disasm::tail_unmerging::TailUnmergePlan;

use super::pipeline_contracts::{
    IMachineAnalysisStage, MethodAnalysisRequest, PipelineError, PipelineResult, throw_if_cancelled,
};

/// C# `Arm64AnalysisContext` 记录（`FactContext` 的正文形态）。
#[derive(Clone)]
pub struct Arm64AnalysisContext {
    pub boundaries: Option<Arc<dyn IMethodBoundaryProvider + Send + Sync>>,
    pub graph_options: Option<Arc<ControlFlowGraphOptions>>,
    pub read_instruction: Option<Arc<dyn Fn(u64) -> Option<u32> + Send + Sync>>,
    pub classify_empty_ret: Option<Arc<dyn Fn(u64) -> EmptyRetCallKind + Send + Sync>>,
    /// Reads a word from read-only image data (literal pools).
    pub read_constant: Option<Arc<dyn Fn(u64) -> Option<u32> + Send + Sync>>,
    /// 建图之后依次施加的拆尾方案（`TailUnmergePlan`）：管线在建出 SSA 之后
    /// 发现被合并的尾巴，带着方案重新提升。建图是确定的，方案里的块号
    /// 在每次重建时指的是同一批块。
    pub unmerge: Arc<Vec<TailUnmergePlan>>,
    /// 按运行期事实特化的指令替换（`InstructionSubstitution`，键是指令地址）：
    /// 管线在建出 SSA 之后算出「这条读得到的是常数」「这个条件恒成立」
    /// 「这次 memcpy 是定长的」，带着方案重新提升。替换在解码之后、建图之前
    /// 施加，先于拆尾。
    pub substitutions: Arc<IndexMap<u64, InstructionSubstitution>>,
}

impl Arm64AnalysisContext {
    /// C# 记录主构造 `(Boundaries = null, GraphOptions = null, ReadInstruction = null, ClassifyEmptyRet = null)`。
    pub fn new(
        boundaries: Option<Arc<dyn IMethodBoundaryProvider + Send + Sync>>,
        graph_options: Option<Arc<ControlFlowGraphOptions>>,
        read_instruction: Option<Arc<dyn Fn(u64) -> Option<u32> + Send + Sync>>,
        classify_empty_ret: Option<Arc<dyn Fn(u64) -> EmptyRetCallKind + Send + Sync>>,
    ) -> Self {
        Self {
            boundaries,
            graph_options,
            read_instruction,
            classify_empty_ret,
            read_constant: None,
            unmerge: Arc::new(Vec::new()),
            substitutions: Arc::new(IndexMap::new()),
        }
    }

    pub fn with_read_constant(
        mut self,
        read_constant: Option<Arc<dyn Fn(u64) -> Option<u32> + Send + Sync>>,
    ) -> Self {
        self.read_constant = read_constant;
        self
    }

    /// C# `context with { Unmerge = context.Unmerge.Add(plan) }` 的等价面。
    pub fn with_unmerge_plan(mut self, plan: TailUnmergePlan) -> Self {
        Arc::make_mut(&mut self.unmerge).push(plan);
        self
    }

    /// C# `context with { Substitutions = merged }` 的等价面。
    pub fn with_substitutions(
        mut self,
        substitutions: IndexMap<u64, InstructionSubstitution>,
    ) -> Self {
        self.substitutions = Arc::new(substitutions);
        self
    }
}

impl Default for Arm64AnalysisContext {
    fn default() -> Self {
        Self::new(None, None, None, None)
    }
}

/// C# `Arm64MachineAnalysisStage(decoder, lifter = null)`。
pub struct Arm64MachineAnalysisStage {
    decoder: Arc<dyn IInstructionDecoder + Send + Sync>,
    lifter: Arm64Lifter,
}

impl Arm64MachineAnalysisStage {
    pub fn new(decoder: Arc<dyn IInstructionDecoder + Send + Sync>) -> Self {
        Self {
            decoder,
            lifter: Arm64Lifter::new(None),
        }
    }

    pub fn with_lifter(
        decoder: Arc<dyn IInstructionDecoder + Send + Sync>,
        lifter: Arm64Lifter,
    ) -> Self {
        Self { decoder, lifter }
    }

    /// 默认解码器版（`ExarmoArm64Decoder`），对应 C# 调用点的 Capstone 装配位。
    pub fn with_exarmo_decoder() -> Self {
        Self::new(Arc::new(ExarmoArm64Decoder::new()))
    }
}

impl IMachineAnalysisStage for Arm64MachineAnalysisStage {
    fn analyze(
        &self,
        request: &MethodAnalysisRequest,
        cancellation_token: &CancellationToken,
    ) -> PipelineResult<MachineMethod> {
        if request.abi.architecture != TargetArchitecture::Arm64 {
            return Err(PipelineError::not_supported(format!(
                "Arm64MachineAnalysisStage 不支持 {:?}。",
                request.abi.architecture
            )));
        }

        throw_if_cancelled(cancellation_token)?;
        let decoded = self
            .decoder
            .decode(&request.bytes, request.entry_address, 0);
        throw_if_cancelled(cancellation_token)?;
        let context = request.arm64_context();
        let mut unapplied = None;
        let decoded = if context
            .as_ref()
            .map(|context| !context.substitutions.is_empty())
            .unwrap_or(false)
        {
            let context = context.as_ref().unwrap();
            let (instructions, applied_unapplied) = InstructionSubstitutions::apply_with_unapplied(
                &decoded.instructions,
                &context.substitutions,
            );
            unapplied = applied_unapplied;
            let mut replaced = decoded.clone();
            replaced.instructions = instructions;
            replaced
        } else {
            decoded
        };

        let boundaries_ref: Option<&dyn IMethodBoundaryProvider> = context
            .as_ref()
            .and_then(|c| c.boundaries.as_ref())
            .map(|arc| &**arc as &dyn IMethodBoundaryProvider);
        let graph_options_ref: Option<&ControlFlowGraphOptions> =
            context.as_ref().and_then(|c| c.graph_options.as_deref());
        let empty_unmerge: Vec<TailUnmergePlan> = Vec::new();
        let mut lifted = self.lifter.lift_decoded(
            request.method.clone(),
            request.entry_address,
            &decoded,
            boundaries_ref,
            graph_options_ref,
            context.as_ref().and_then(|c| c.read_instruction.clone()),
            context
                .as_ref()
                .map(|c| c.unmerge.as_slice())
                .unwrap_or(&empty_unmerge),
            context.as_ref().and_then(|c| c.classify_empty_ret.clone()),
        );
        if let Some(unapplied) = unapplied {
            lifted.unpromotable_sites = unapplied.failed;
            lifted.unapplied_promotion_sites = unapplied.dropped;
        }

        Ok(lifted)
    }
}
