//! Port of `Khymics.Decompiler/Pipeline/DecompilerPipeline.cs`（517 行，5 阶段组合）。
//!
//! NOTE(port): C# 管线对 `DefaultSemanticAnalysisStage` / `DefaultSsaAnalysisStage`
//! 的向下转型调用（`is Default...` 门控与 `Build(..., tombstoneForwarded)`、
//! `PlanSpecialization`、`PlanUnmerge`、`DelegateFacts`）收口为
//! `pipeline_contracts` 的 trait 能力面：默认提供方法等价于「不是默认阶段」
//! 的行为（`build_tombstone_forwarded` 忽略标志、`plan_*` 返回空），
//! `DefaultSemanticAnalysisStage` / `DefaultSsaAnalysisStage` 覆写后即与
//! C# 的转型分支逐项等价。异常面统一为 `PipelineError`，取消不吞、
//! 其它异常走 C# 的特化回退（`SPEC_FAULT_FALLBACK` / 收回特化版）。
//!
//! 标准装配（`Benchmarking/LayeredBenchmarkRunner.cs:255-263`）为：
//! `DecompilerPipeline(Arm64MachineAnalysisStage(decoder),
//! DefaultSsaAnalysisStage(), DefaultSemanticAnalysisStage(typeModel,
//! resolvers, helperBindings), DefaultStructuringStage(), CSharpEmitter())`，
//! 经 [`DecompilerPipeline::new`] 以五个 stage 依序注入。

use std::any::Any;
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use khymics_core::FxIndexMap as IndexMap;
use khymics_core::ir::{
    MachineMethod, SemanticExpressionKind, SemanticExpressionWalk, SemanticMethod,
    SemanticStatementKind, SsaMethod,
};
use khymics_core::model::{CancellationToken, MethodKey, MethodUnit};
use khymics_emit::csharp_emitter::{CSharpEmission, CSharpEmitter};
use khymics_frontend::disasm::instruction_substitution::{
    Declined, InstructionSubstitution, InstructionSubstitutions,
};
use khymics_frontend::disasm::tail_unmerging::TailUnmerging;
use khymics_passes::analysis::origins::MethodOriginState;
use khymics_passes::analysis::specialization::frame_cell_promotion::FrameCellPromotion;
use khymics_passes::semantics::delegate_types::DelegateTypes;
use khymics_passes::semantics::fact_db_semantic_adapters_generic_constraints::SemanticMethodContext;
use khymics_passes::structuring::structured_ast::StructuredMethod;

use super::arm64_machine_analysis_stage::Arm64AnalysisContext;
use super::pipeline_contracts::{
    IMachineAnalysisStage, ISemanticAnalysisStage, ISsaAnalysisStage, IStructuringStage,
    MethodAnalysisRequest, MethodAnalysisResult, PipelineError, PipelineResult, throw_if_cancelled,
};

/// C# `ConcurrentQueue<(MethodKey, int Specialized, int Plain)>` 的 Rust 形状。
pub type SpecializationWithdrawalQueue = Arc<Mutex<VecDeque<(MethodKey, i32, i32)>>>;

/// 轮数只是兜底：每一轮必须真的多出块（否则停），总量由指令 / 块数预算管。
const MAXIMUM_UNMERGE_ROUNDS: i32 = 64;
/// 按运行时事实特化一轮轮到没有新的为止的轮数兜底（C# `MaximumSpecializeRounds`）。
const MAXIMUM_SPECIALIZE_ROUNDS: i32 = 24;
/// 收回并入之后从头再定，最多这么多次（C# `MaximumSpecializeRestarts`）。
const MAXIMUM_SPECIALIZE_RESTARTS: i32 = 8;
/// 特化收回日志条数上限（C# `MaxSpecializationWithdrawalLog`）。
const MAX_SPECIALIZATION_WITHDRAWAL_LOG: usize = 4096;

fn env_flag(name: &str) -> bool {
    std::env::var(name).ok().as_deref() == Some("1")
}

fn withdraw_disabled() -> bool {
    static VALUE: OnceLock<bool> = OnceLock::new();
    *VALUE.get_or_init(|| env_flag("IL2CPP_NO_SPECIALIZE_WITHDRAW"))
}

fn unmerge_disabled() -> bool {
    static VALUE: OnceLock<bool> = OnceLock::new();
    *VALUE.get_or_init(|| env_flag("IL2CPP_NO_UNMERGE"))
}

fn unmerge_traced() -> bool {
    static VALUE: OnceLock<bool> = OnceLock::new();
    *VALUE.get_or_init(|| {
        matches!(
            std::env::var("IL2CPP_TRACE_UNMERGE").ok().as_deref(),
            Some("1") | Some("2")
        )
    })
}

fn trace_phases() -> bool {
    static VALUE: OnceLock<bool> = OnceLock::new();
    *VALUE.get_or_init(|| env_flag("IL2CPP_TRACE_PHASES"))
}

fn dump_emit() -> bool {
    static VALUE: OnceLock<bool> = OnceLock::new();
    *VALUE.get_or_init(|| env_flag("IL2CPP_DUMP_EMIT"))
}

fn specialize_disabled() -> bool {
    static VALUE: OnceLock<bool> = OnceLock::new();
    *VALUE.get_or_init(|| env_flag("IL2CPP_NO_SPECIALIZE"))
}

fn specialize_traced() -> bool {
    static VALUE: OnceLock<bool> = OnceLock::new();
    *VALUE.get_or_init(|| env_flag("IL2CPP_TRACE_SPECIALIZE"))
}

/// C# `DecompilerPipeline`（5 阶段组合：机器 → SSA →（特化 / 拆尾）→ 语义 → 结构化 → 发射）。
pub struct DecompilerPipeline {
    machine: Arc<dyn IMachineAnalysisStage>,
    ssa: Arc<dyn ISsaAnalysisStage>,
    semantic: Arc<dyn ISemanticAnalysisStage>,
    structuring: Arc<dyn IStructuringStage>,
    emitter: CSharpEmitter,
    withdrawals: SpecializationWithdrawalQueue,
}

// SAFETY: the pipeline is immutable after construction (all fields set in
// `new`/`with_withdrawals`; every entry point takes `&self`), mirroring the
// `DefaultSemanticAnalysisStage` precedent. The four stage fields are
// `Arc<dyn …Stage>` over traits that are themselves `Send + Sync`, and
// `withdrawals` is an `Arc<Mutex<…>>`. The sole blocker for the auto traits
// is the `emitter` field: `CSharpEmitter` (emit crate) holds an
// `Arc<dyn IDeclaredFieldAccessibility>` without `+ Send + Sync`. The
// emitter's fields are set only in its `new` (it has no `&mut self`/`mut
// self` methods at all) and `emit(&self)` only reads them — its enum-name
// global swap is a thread-local stack (push/pop in `CSharpCoercion`), so
// concurrent analyses sharing one emitter stay on their own stacks, as in
// C# where one pipeline serves parallel session workers. (A custom
// `IDeclaredFieldAccessibility` impl injected into the emitter must
// likewise tolerate concurrent `emit` calls.)
unsafe impl Send for DecompilerPipeline {}
unsafe impl Sync for DecompilerPipeline {}

/// panic 载荷收口为管线失败（C# 按方法折叠异常的等价面；`type_name` 进指标行）。
fn panic_pipeline_error(payload: &(dyn std::any::Any + Send)) -> PipelineError {
    // 取消用 `panic_any(CancellationError)` 抛出（C# `OperationCanceledException`）：
    // 保住类型，外层才能认成「预算超时」而不是笼统的 panic。
    if let Some(cancel) = payload.downcast_ref::<khymics_core::model::CancellationError>() {
        return PipelineError::from(cancel.clone());
    }
    if let Some(s) = payload.downcast_ref::<&str>() {
        PipelineError::Failed {
            type_name: "InvalidOperationException".into(),
            message: s.to_string(),
        }
    } else if let Some(s) = payload.downcast_ref::<String>() {
        PipelineError::Failed {
            type_name: "InvalidOperationException".into(),
            message: s.clone(),
        }
    } else {
        PipelineError::Failed {
            type_name: "Panic".into(),
            message: "unknown panic payload".into(),
        }
    }
}

impl DecompilerPipeline {
    /// C# 主构造 `(machine, ssa, semantic, structuring, emitter, specializationWithdrawals = null)`。
    pub fn new(
        machine: Arc<dyn IMachineAnalysisStage>,
        ssa: Arc<dyn ISsaAnalysisStage>,
        semantic: Arc<dyn ISemanticAnalysisStage>,
        structuring: Arc<dyn IStructuringStage>,
        emitter: CSharpEmitter,
    ) -> Self {
        Self {
            machine,
            ssa,
            semantic,
            structuring,
            emitter,
            withdrawals: Arc::new(Mutex::new(VecDeque::new())),
        }
    }

    /// 带显式收回队列的构造面（C# 构造的最后一个可选参；会话侧注入共享队列）。
    pub fn with_withdrawals(
        machine: Arc<dyn IMachineAnalysisStage>,
        ssa: Arc<dyn ISsaAnalysisStage>,
        semantic: Arc<dyn ISemanticAnalysisStage>,
        structuring: Arc<dyn IStructuringStage>,
        emitter: CSharpEmitter,
        withdrawals: SpecializationWithdrawalQueue,
    ) -> Self {
        Self {
            machine,
            ssa,
            semantic,
            structuring,
            emitter,
            withdrawals,
        }
    }

    /// C# `Withdrawals`。
    pub fn withdrawals(&self) -> &SpecializationWithdrawalQueue {
        &self.withdrawals
    }

    /// C# 静态 `SpecializationWithdrawals`（进程级共享队列的存取面）。
    pub fn specialization_withdrawals() -> SpecializationWithdrawalQueue {
        static QUEUE: OnceLock<SpecializationWithdrawalQueue> = OnceLock::new();
        QUEUE
            .get_or_init(|| Arc::new(Mutex::new(VecDeque::new())))
            .clone()
    }

    /// C# `Analyze(request, cancellationToken = default, structure = true)`。
    pub fn analyze(
        &self,
        request: &MethodAnalysisRequest,
        cancellation_token: &CancellationToken,
    ) -> PipelineResult<MethodAnalysisResult> {
        self.analyze_with_structure(request, cancellation_token, true)
    }

    /// `structure` 可调面（语义直出场景传 `false`，对应 C# 的第三参）。
    pub fn analyze_with_structure(
        &self,
        request: &MethodAnalysisRequest,
        cancellation_token: &CancellationToken,
        structure: bool,
    ) -> PipelineResult<MethodAnalysisResult> {
        self.analyze_with_structure_applied(request, cancellation_token, structure)
            .map(|(analysis, _)| analysis)
    }

    /// 同 `analyze_with_structure`，另返回「特化是否真的动过方法体」（`applied`）。
    /// 没有替换时 `analyze_core` 无论 `structure` 真假都直接返回特化那一版的结果，
    /// 所以这种方法的语义体与提升路径算出来的是同一份。
    pub fn analyze_with_structure_applied(
        &self,
        request: &MethodAnalysisRequest,
        cancellation_token: &CancellationToken,
        structure: bool,
    ) -> PipelineResult<(MethodAnalysisResult, bool)> {
        // 目标 ABI（AAPCS64 / AAPCS32）：语义各趟经 `call_abi` 分派调用约定。
        let _target_abi = khymics_frontend::disasm::call_abi::TargetAbiScope::enter(&request.abi);
        // 类型形参的键只有名字：各趟按「当前方法」找它的声明与约束（嵌套分析被调方模板时各自进出）。
        let outer = SemanticMethodContext::enter(request.method.clone());
        let _cancellation =
            khymics_core::model::activity::enter_cancellation(cancellation_token.clone());
        // 「是不是委托、Invoke 几个形参」按元数据答（各趟里的静态辅助函数经线程上下文问）。
        let delegates = DelegateTypes::enter(self.semantic.delegate_facts());
        // NOTE(port): C# 按方法折叠异常（导出/基准逐方法 catch）；Rust 侧的
        // panic 等价面在此收口为 PipelineError，让单个坏方法不拖垮整次导出，
        // 且一次运行能数清所有触发点。上下文守卫在 catch 后照常退出。
        let mem_trace = crate::mem_trace::enabled();
        let live_before = if mem_trace { crate::mem_trace::live() } else { 0 };
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.analyze_core(request, cancellation_token, structure)
        }));
        DelegateTypes::leave(delegates);
        SemanticMethodContext::leave(outer);
        if mem_trace {
            let live_after = crate::mem_trace::live();
            let delta = live_after - live_before;
            if delta > 64 * 1024 {
                eprintln!(
                    "[mem-method] {} {:+}KB live={}KB",
                    request.method,
                    delta / 1024,
                    live_after / 1024
                );
            }
        }
        match result {
            Ok(result) => result,
            Err(payload) => Err(panic_pipeline_error(&*payload)),
        }
    }

    /// C# 内部 `StructureSemantic(semanticMethod, cancellationToken = default)`。
    pub fn structure_semantic(
        &self,
        semantic_method: &SemanticMethod,
        cancellation_token: &CancellationToken,
    ) -> PipelineResult<StructuredMethod> {
        let outer = SemanticMethodContext::enter(semantic_method.method.clone());
        let delegates = DelegateTypes::enter(self.semantic.delegate_facts());
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            throw_if_cancelled(cancellation_token)?;
            self.structuring
                .structure(semantic_method, cancellation_token)
        }));
        DelegateTypes::leave(delegates);
        SemanticMethodContext::leave(outer);
        match result {
            Ok(result) => result,
            Err(payload) => Err(panic_pipeline_error(&*payload)),
        }
    }

    /// 按运行时事实特化（机器层部分求值）还没覆盖全部运行时协议（约束调用、接口派发经 invoker……）：
    /// 特化过的代码里剩下的那些协议，后面按未特化形状认的旧层也认不出，残留反而比不特化时多。
    /// 特化版有残留时再按不特化做一遍，哪一版残留少出哪一版（一样多出特化版），
    /// 改出不特化版的方法记进收回队列。
    fn analyze_core(
        &self,
        request: &MethodAnalysisRequest,
        cancellation_token: &CancellationToken,
        structure: bool,
    ) -> PipelineResult<(MethodAnalysisResult, bool)> {
        let variant_traced = std::env::var("IL2CPP_TRACE_VARIANT")
            .ok()
            .is_some_and(|only| {
                only.split(',')
                    .any(|part| !part.is_empty() && request.method.name.as_ref().contains(part))
            });
        let (specialized, applied) =
            match self.analyze_variant(request, cancellation_token, structure, true) {
                Ok(pair) => pair,
                Err(error) if error.is_cancelled() => return Err(error),
                Err(error) => {
                    let (type_name, message) = error.type_and_message();
                    if variant_traced {
                        eprintln!(
                            "[variant] {} specialized-error {type_name}: {message}",
                            request.method.name
                        );
                    }
                    let (fallback, applied) =
                        self.analyze_variant(request, cancellation_token, structure, false)?;
                    fallback.unit.diagnostics.warn(
                    "SPEC_FAULT_FALLBACK",
                    format!(
                        "特化流水线异常（{type_name}: {message}），已回退未特化流水线完成反编译。"
                    ),
                    None,
                );
                    return Ok((fallback, applied));
                }
            };
        if variant_traced {
            let left = if structure {
                residue(&specialized)
            } else {
                semantic_residue(specialized.unit.semantic.as_ref())
            };
            eprintln!(
                "[variant] {} specialized applied={} residue={}",
                request.method.name, applied, left
            );
        }
        if !applied || withdraw_disabled() {
            return Ok((specialized, applied));
        }

        let left = if structure {
            residue(&specialized)
        } else {
            semantic_residue(specialized.unit.semantic.as_ref())
        };
        if left <= 0 {
            return Ok((specialized, applied));
        }

        let plain = match self.analyze_variant(request, cancellation_token, structure, false) {
            Ok((plain, _)) => plain,
            Err(error) if error.is_cancelled() => return Err(error),
            Err(_) => return Ok((specialized, applied)),
        };

        let unspecialized = if structure {
            residue(&plain)
        } else {
            semantic_residue(plain.unit.semantic.as_ref())
        };
        if variant_traced {
            eprintln!(
                "[variant] {} plain residue={} (specialized residue={})",
                request.method.name, unspecialized, left
            );
        }
        if unspecialized >= left {
            return Ok((specialized, applied));
        }

        {
            let mut withdrawals = self
                .withdrawals
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if withdrawals.len() < MAX_SPECIALIZATION_WITHDRAWAL_LOG {
                withdrawals.push_back((request.method.clone(), left, unspecialized));
            }
        }
        plain.unit.diagnostics.info(
            "SPEC_WITHDRAWN",
            format!("特化版残留 {left} 处，不特化 {unspecialized} 处：按不特化的出"),
            None,
        );
        Ok((plain, applied))
    }

    fn analyze_variant(
        &self,
        request: &MethodAnalysisRequest,
        cancellation_token: &CancellationToken,
        structure: bool,
        specialize: bool,
    ) -> PipelineResult<(MethodAnalysisResult, bool)> {
        let mut unit: MethodUnit<StructuredMethod> =
            MethodUnit::new(request.method.clone(), request.entry_address);
        // 这一次分析的来源事实归它自己带着（拆尾与语义阶段共用），分析完随请求一起弃掉。
        let mut request = request.clone();
        request.origins = Some(Arc::new(Mutex::new(MethodOriginState::new())));
        let trace = trace_phases();
        let mut clock = Instant::now();
        let mem_trace = crate::mem_trace::enabled();
        let mut last_live = if mem_trace { crate::mem_trace::live() } else { 0 };

        throw_if_cancelled(cancellation_token)?;
        khymics_core::model::activity::set_phase_at("machine", request.entry_address);
        let mut machine = self.machine.analyze(&request, cancellation_token)?;
        trace_phase(trace, request.entry_address, "machine", &mut clock);
        mem_phase(mem_trace, "machine", &mut last_live);

        throw_if_cancelled(cancellation_token)?;
        khymics_core::model::activity::set_phase_at("ssa", request.entry_address);
        let will_specialize = specialize
            && !specialize_disabled()
            && self.semantic.supports_specialization_planning()
            && request.arm64_context().is_some();
        let mut ssa_result = if will_specialize {
            self.ssa
                .build_tombstone_forwarded(&machine, cancellation_token, false)?
        } else {
            self.ssa.build(&machine, cancellation_token)?
        };
        let mut ssa = ssa_result.method;
        trace_phase(trace, request.entry_address, "ssa", &mut clock);
        mem_phase(mem_trace, "ssa", &mut last_live);
        if will_specialize {
            khymics_core::model::activity::set_phase_at("specialize", request.entry_address);
            request = self.specialize(&mut machine, &mut ssa, request, cancellation_token)?;
            trace_phase(trace, request.entry_address, "spec.plan", &mut clock);
            khymics_core::model::activity::set_phase_at("ssa", request.entry_address);
            // 特化收敛后再做最终 SSA 构造（允许置空已转发的死栈读写），避免特化期间提前删写误导 FrameCellPromotion。
            ssa_result = self
                .ssa
                .build_tombstone_forwarded(&machine, cancellation_token, true)?;
            trace_phase(trace, request.entry_address, "spec.rebuild", &mut clock);
            ssa = ssa_result.method;
        }

        let specialized_applied = request
            .arm64_context()
            .map(|context| !context.substitutions.is_empty())
            .unwrap_or(false);
        trace_phase(trace, request.entry_address, "specialize", &mut clock);
        mem_phase(mem_trace, "specialize", &mut last_live);
        khymics_core::model::activity::set_phase_at("unmerge", request.entry_address);
        request = self.unmerge(&mut machine, &mut ssa, request, cancellation_token)?;
        copy_diagnostics(&machine.diagnostics, &unit.diagnostics);
        copy_diagnostics(&ssa.diagnostics, &unit.diagnostics);
        trace_phase(trace, request.entry_address, "unmerge", &mut clock);
        mem_phase(mem_trace, "unmerge", &mut last_live);

        throw_if_cancelled(cancellation_token)?;
        khymics_core::model::activity::set_phase_at("semantic", request.entry_address);
        let partitioned_memory = Arc::new(ssa_result.partitioned_memory);
        let semantic = self.semantic.lower(
            &ssa,
            &request,
            Some(&partitioned_memory),
            cancellation_token,
        )?;
        copy_diagnostics(&semantic.diagnostics, &unit.diagnostics);
        unit.machine = Some(machine);
        unit.ssa = Some(ssa);
        unit.semantic = Some(semantic);
        trace_phase(trace, request.entry_address, "semantic", &mut clock);
        mem_phase(mem_trace, "semantic", &mut last_live);

        if !structure {
            return Ok((
                MethodAnalysisResult::new(
                    unit,
                    CSharpEmission {
                        source: String::new(),
                        intrinsic_support: String::new(),
                        facts_json: "{}".to_string(),
                        diagnostics_json: "[]".to_string(),
                    },
                ),
                specialized_applied,
            ));
        }

        throw_if_cancelled(cancellation_token)?;
        khymics_core::model::activity::set_phase_at("structure", request.entry_address);
        let structured = self
            .structuring
            .structure(unit.semantic.as_ref().unwrap(), cancellation_token)?;
        for diagnostic in structured.diagnostics.iter() {
            unit.diagnostics.add(diagnostic.clone());
        }
        unit.structured = Some(structured);

        trace_phase(trace, request.entry_address, "structure", &mut clock);
        mem_phase(mem_trace, "structure", &mut last_live);

        throw_if_cancelled(cancellation_token)?;
        khymics_core::model::activity::set_phase_at("emit", request.entry_address);
        let emission = self.emitter.emit(unit.structured.as_ref().unwrap());

        // 诊断（默认关，IL2CPP_DUMP_EMIT=1）：同一棵树、两个发射入口的文本对照。
        // 导出走 EmitBody，native-decompile 走 Emit(...).Source；两者若不同，差异点就是
        // 导出残差的成因（跨游戏生效）。
        if dump_emit() {
            let structured_method = unit.structured.as_ref().unwrap();
            eprintln!(
                "[emitbody {}]\n{}",
                unit.method,
                render_emit_body_dump(structured_method)
            );
            eprintln!("[emitsrc]\n{}", emission.source);
        }
        trace_phase(trace, request.entry_address, "emit", &mut clock);
        mem_phase(mem_trace, "emit", &mut last_live);
        Ok((
            MethodAnalysisResult::new(unit, emission),
            specialized_applied,
        ))
    }

    /// 按运行时事实特化（`RuntimeSpecializer`）：在刚建出的 SSA 上找「读到的是常数」
    /// 「条件有定论」「定长的块拷贝」的指令，带着替换重新提升、重建 SSA，
    /// 一轮一轮到没有新的为止（一轮的常数让下一轮的条件、长度变成已知）。
    /// 之后的所有阶段看到的就是特化过的代码。
    fn specialize(
        &self,
        machine: &mut MachineMethod,
        ssa: &mut SsaMethod,
        mut request: MethodAnalysisRequest,
        cancellation_token: &CancellationToken,
    ) -> PipelineResult<MethodAnalysisRequest> {
        if specialize_disabled()
            || !self.semantic.supports_specialization_planning()
            || request.arm64_context().is_none()
        {
            return Ok(request);
        }

        let mut context: Arc<Arm64AnalysisContext> = request.arm64_context().unwrap();
        let mut restarts: i32 = 0;
        // 换不成寄存器搬运的访存（替换时才知道）：规划方据此把它们所在的组留在内存里。
        // 这是指令本身的事，重来时也留着。
        let mut kept_in_memory: HashSet<u64> = HashSet::default();
        let mut round: i32 = 0;
        while round < MAXIMUM_SPECIALIZE_ROUNDS + 4 {
            throw_if_cancelled(cancellation_token)?;
            khymics_core::model::activity::update("specialize", &format!("round {}", round + 1));
            let mut addresses: HashMap<khymics_core::ir::OperationId, u64> = HashMap::default();
            for block in machine.blocks.values() {
                for operation in &block.operations {
                    // 方案的键是指令的身份：展开出来的指令用它在展开树上的身份，解码出来的用地址。
                    let site_identity = operation
                        .attributes
                        .get("site")
                        .filter(|site| {
                            !site.is_empty() && site.bytes().all(|byte| byte.is_ascii_digit())
                        })
                        .and_then(|site| site.parse::<u64>().ok());
                    if let Some(identity) = site_identity {
                        addresses.insert(operation.id, identity);
                    } else if InstructionSubstitutions::is_site_address(operation.address)
                        && operation.address % 4 == 0
                    {
                        addresses.insert(operation.id, operation.address);
                    }
                }
            }

            // 帧格提升用的伪寄存器接着已有方案用到的最大号往后排：不同轮提升的两组读写不共用一颗。
            let mut cell_register = FrameCellPromotion::FIRST_REGISTER;
            for substitution in context.substitutions.values() {
                if let InstructionSubstitution::PromotedAccess(promoted) = substitution {
                    for register in &promoted.registers {
                        cell_register = cell_register.max(register + 1);
                    }
                }
            }

            let mut unsettled: HashSet<u64> = HashSet::default();
            let mut origins_guard = request.lock_origins();
            let origins_ref: Option<&mut MethodOriginState> = origins_guard.as_deref_mut();
            let found = self.semantic.plan_specialization(
                ssa,
                &|operation| addresses.get(&operation.source_operation).copied(),
                !context.substitutions.is_empty(),
                origins_ref,
                cell_register,
                &mut unsettled,
                &kept_in_memory,
            );
            drop(origins_guard);
            let found = if round >= MAXIMUM_SPECIALIZE_ROUNDS {
                // 轮数用完了还没收敛：不再加新的，只把还没定下来的并入收回。
                IndexMap::default()
            } else {
                found
            };
            let converged = found
                .keys()
                .all(|address| context.substitutions.contains_key(address));
            let mut next_context: Option<Arm64AnalysisContext> = None;
            let merged_len: usize;
            if converged {
                // 收敛了。试着并进来的体里还有定不下来的分支 / 间接调用：那个函数的行为不只由运行时结构的内容决定，这次并入收回
                // （连同它下面的全部替换），调用点记下「试过了」，再来一轮。
                match without_unsettled_flows(&context.substitutions, &unsettled, &request.method.name)
                {
                    None => break,
                    Some(kept) => {
                        // 别处的结论（提升的帧格、判定的分支、读出的常量）可能正是靠并进来的体得出的：
                        // 体收回了，它们的依据也没了。全部作废，只留「这个调用点试过了」的记号，
                        // 从头再定一遍（轮数重新计，重来的次数有上限）。
                        let kept: indexmap::IndexMap<u64, InstructionSubstitution> = kept
                            .into_iter()
                            .filter(|(_, value)| {
                                matches!(value, InstructionSubstitution::Declined(_))
                            })
                            .collect();
                        merged_len = kept.len();
                        let mut cloned = (*context).clone();
                        cloned.substitutions = Arc::new(kept);
                        next_context = Some(cloned);
                        if restarts < MAXIMUM_SPECIALIZE_RESTARTS {
                            restarts += 1;
                            round = -1;
                        }
                    }
                }
            } else {
                let mut cloned = (*context).clone();
                let mut merged = std::mem::take(Arc::make_mut(&mut cloned.substitutions));
                for (address, substitution) in found {
                    merged.entry(address).or_insert(substitution);
                }
                merged_len = merged.len();
                cloned.substitutions = Arc::new(merged);
                next_context = Some(cloned);
            }

            if specialize_traced() {
                eprintln!(
                    "[specialize] {} 第 {} 轮：新增 {} 处，共 {} 处",
                    request.method.name,
                    round + 1,
                    merged_len as i64 - context.substitutions.len() as i64,
                    merged_len
                );
            }

            context = Arc::new(next_context.expect("context built above"));
            request.set_fact_context(Some(context.clone() as Arc<dyn Any + Send + Sync>));
            *machine = self.machine.analyze(&request, cancellation_token)?;
            if !machine.unapplied_promotion_sites.is_empty() {
                // 方案里有没生效的帧格提升（这份机器码里它们还是访存）：从方案里收回，方案说的就是机器码里有的；
                // 换不成的那几条记下来，下一轮规划时它们所在的组留在内存里，同组之外被连带的可以重新提。
                kept_in_memory.extend(machine.unpromotable_sites.iter().copied());
                let mut trimmed = (*context).clone();
                Arc::make_mut(&mut trimmed.substitutions)
                    .retain(|site, _| !machine.unapplied_promotion_sites.contains(site));
                context = Arc::new(trimmed);
                request.set_fact_context(Some(context.clone() as Arc<dyn Any + Send + Sync>));
            }

            *ssa = self
                .ssa
                .build_tombstone_forwarded(machine, cancellation_token, false)?
                .method;

            let _ = &context;
            round += 1;
        }

        Ok(request)
    }

    /// 被编译器合并掉的尾巴拆回各前驱（docs/ORIGIN_ENGINE.md §9）：在刚建出的 SSA 上找
    /// 「各路是不同的类 / 方法常量」的汇合，带着方案重新提升、重建 SSA，
    /// 一层一层拆到没有为止。之后的所有阶段看到的就是没合并过的代码。
    /// 新增的指令总量有上限（原方法的若干倍，另有绝对上限）；一轮什么都没拆动就停。
    fn unmerge(
        &self,
        machine: &mut MachineMethod,
        ssa: &mut SsaMethod,
        mut request: MethodAnalysisRequest,
        cancellation_token: &CancellationToken,
    ) -> PipelineResult<MethodAnalysisRequest> {
        if unmerge_disabled()
            || !self.semantic.supports_specialization_planning()
            || request.arm64_context().is_none()
        {
            return Ok(request);
        }

        let original = machine.accounted_instruction_count();
        let ceiling = (original.saturating_mul(8)).max(4096).min(400_000);
        for round in 0..MAXIMUM_UNMERGE_ROUNDS {
            throw_if_cancelled(cancellation_token)?;
            khymics_core::model::activity::update("unmerge", &format!("round {}", round + 1));
            let size = machine.accounted_instruction_count();
            let blocks = machine.blocks.len() as i32;
            let mut origins_guard = request.lock_origins();
            let origins_ref: Option<&mut MethodOriginState> = origins_guard.as_deref_mut();
            let plan = self.semantic.plan_unmerge(
                ssa,
                ceiling - size,
                TailUnmerging::MAXIMUM_ORDINAL - blocks,
                origins_ref,
            );
            drop(origins_guard);
            let Some(plan) = plan else {
                break;
            };
            let splits_len = plan.splits.len();

            let context = request.arm64_context().unwrap();
            let mut next_context = (*context).clone();
            Arc::make_mut(&mut next_context.unmerge).push(plan);
            let mut next_request = request.clone();
            next_request
                .set_fact_context(Some(Arc::new(next_context) as Arc<dyn Any + Send + Sync>));
            let lifted = self.machine.analyze(&next_request, cancellation_token)?;
            if unmerge_traced() {
                eprintln!(
                    "[unmerge] {} 第 {} 轮：{} 处，块 {} → {}，指令 {} → {}（上限 {}）",
                    request.method.name,
                    round + 1,
                    splits_len,
                    blocks,
                    lifted.blocks.len(),
                    size,
                    lifted.accounted_instruction_count(),
                    ceiling
                );
            }

            if lifted.blocks.len() as i32 == blocks {
                // 方案对不上图（一处都没拆动）：留着上一份。
                break;
            }

            request = next_request;
            *machine = lifted;
            *ssa = self.ssa.build(machine, cancellation_token)?.method;
        }

        Ok(request)
    }
}

/// 试着并进来的体里还有定不下来的分支 / 间接调用的并入收回：
/// 返回 `None` 表示无事可收（与 C# 返回原方案本身同义），`Some` 为收回后的新方案。
fn without_unsettled_flows(
    plan: &indexmap::IndexMap<u64, InstructionSubstitution>,
    unsettled: &HashSet<u64>,
    method: &str,
) -> Option<indexmap::IndexMap<u64, InstructionSubstitution>> {
    let mut withdrawn: HashSet<u64> = HashSet::default();
    for site in unsettled {
        let mut at = Some(*site);
        while let Some(current) = at {
            if matches!(
                plan.get(&current),
                Some(InstructionSubstitution::InlinedFlow(_))
            ) {
                withdrawn.insert(current);
                break;
            }
            at = InstructionSubstitutions::parent_site(current);
        }
    }

    // 并入带控制流的体后，体内部一条指令也没特化（一个元数据分支 / 常量读也没定出来）：并入没有收益，同样收回。
    for (site, holder) in plan {
        if matches!(holder, InstructionSubstitution::InlinedFlow(_))
            && !plan
                .keys()
                .any(|key| key != site && InstructionSubstitutions::is_within(*key, *site))
        {
            withdrawn.insert(*site);
        }
    }

    if withdrawn.is_empty() {
        return None;
    }

    let mut result = plan.clone();
    for site in &withdrawn {
        let Some(InstructionSubstitution::InlinedFlow(flow)) = plan.get(site) else {
            continue;
        };
        let target = flow.target;
        result.retain(|key, _| !InstructionSubstitutions::is_within(*key, *site));
        result.insert(
            *site,
            InstructionSubstitution::Declined(Declined::new(target)),
        );
        if specialize_traced() {
            eprintln!("[specialize] {method}: withdrew merge of 0x{site:X} into 0x{target:X}");
        }
    }

    Some(result)
}

fn semantic_residue(method: Option<&SemanticMethod>) -> i32 {
    let Some(method) = method else {
        return 0;
    };

    let mut count: i32 = 0;
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. }) {
                count += 1;
            }

            for expression in SemanticExpressionWalk::all_statement(statement) {
                match &expression.kind {
                    SemanticExpressionKind::Unknown { .. } => count += 1,
                    SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                        if matches!(
                            name.as_ref(),
                            "load.unknown"
                                | "load.compound"
                                | "load.compound_part"
                                | "call.unknown"
                                | "call.indirect"
                                | "sp#0"
                        ) || name.starts_with("arm64.")
                            || name.starts_with("ptr.")
                        {
                            count += 1;
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    count
}

fn residue(result: &MethodAnalysisResult) -> i32 {
    result.emission.source.matches("Il2CppIntrinsics.").count() as i32
}

static PHASE_TOTALS: std::sync::OnceLock<
    std::sync::Mutex<std::collections::HashMap<&'static str, (u64, u64)>>,
> = std::sync::OnceLock::new();

pub fn report_phase_totals() {
    let Some(totals) = PHASE_TOTALS.get() else {
        return;
    };
    let Ok(totals) = totals.lock() else {
        return;
    };
    let mut rows: Vec<(&str, u64, u64)> = totals
        .iter()
        .map(|(name, (nanos, calls))| (*name, *nanos, *calls))
        .collect();
    rows.sort_by_key(|(_, nanos, _)| std::cmp::Reverse(*nanos));
    let mut sum: u64 = 0;
    for (name, nanos, calls) in &rows {
        sum += *nanos;
    }
    eprintln!("[phase-total] ALL {} ms", sum / 1_000_000);
    for (name, nanos, calls) in rows {
        eprintln!(
            "[phase-total {:>12}] {:>9.1} ms {:>8} calls",
            name,
            nanos as f64 / 1e6,
            calls
        );
    }
}

fn trace_phase(enabled: bool, address: u64, phase: &str, clock: &mut Instant) {
    let elapsed = clock.elapsed();
    *clock = Instant::now();
    if let Some(totals) = PHASE_TOTALS.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new())).lock().ok().as_mut() {
        let key: &'static str = match phase {
            "machine" => "machine",
            "ssa" => "ssa",
            "specialize" => "specialize",
            "spec.plan" => "spec.plan",
            "spec.rebuild" => "spec.rebuild",
            "unmerge" => "unmerge",
            "semantic" => "semantic",
            "structure" => "structure",
            "emit" => "emit",
            _ => "other",
        };
        let entry = totals.entry(key).or_insert((0, 0));
        entry.0 += elapsed.as_nanos() as u64;
        entry.1 += 1;
    }
    if !enabled {
        return;
    }
    eprintln!(
        "[phase {phase} 0x{address:X}] {}ms",
        elapsed.as_millis()
    );
}

fn mem_phase(enabled: bool, phase: &str, last_live: &mut isize) {
    if !enabled {
        return;
    }
    let live = crate::mem_trace::live();
    let delta = live - *last_live;
    if delta.abs() > 16 * 1024 {
        eprintln!(
            "[mem-phase {phase}] {:+}KB live={}KB",
            delta / 1024,
            live / 1024
        );
    }
    *last_live = live;
}

fn copy_diagnostics(
    source: &khymics_core::model::DiagnosticBag,
    target: &khymics_core::model::DiagnosticBag,
) {
    for diagnostic in source.items() {
        target.add(diagnostic);
    }
}

/// emit-body 诊断的文本面。NOTE(port): 发射器的 emit_body 入口在 Rust 侧需要
/// 显式注入 enum/default/name 查找面（`CSharpEmitter` 的对应字段私有），
/// 本诊断面以无注入调用取得近似 body 文本——它只在 `IL2CPP_DUMP_EMIT=1`
/// 的人工对照时用，与 C# 直调静态面的差异仅限注入面参与的命名替换。
fn render_emit_body_dump(structured: &StructuredMethod) -> String {
    let body = khymics_emit::csharp_emitter::CSharpEmitter::emit_body(structured, None, None, None);
    let mut out = String::new();
    for token in &body.body.tokens {
        for trivia in &token.leading {
            out.push_str(&trivia.text);
        }
        out.push_str(&token.text);
        for trivia in &token.trailing {
            out.push_str(&trivia.text);
            if matches!(trivia.kind, khymics_cst::TriviaKind::SingleLineComment) {
                out.push('\n');
            }
        }
    }
    out
}
