//! Port of `Khymics.Decompiler/Pipeline/DefaultSsaAnalysisStage.cs`。
//!
//! NOTE(port): C# 的 `SsaMethod.PartitionedMemory` 在 core 的 IR 面上尚未落地
//! （见 `khymics_core::ir::SsaMethod` 的 TODO(port)），故无条件构造的 7 分区
//! 字节精确 MemorySSA 挂在本文件的 [`SsaPipelineResult::partitioned_memory`]
//! 上随详细结果返回；`build` 的快路径结果只取 `method`（与 C# 一致地计算
//! 后不另行暴露）。`SsaPassManager` 无参构造在 Rust 侧为 `standard()`。

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{MachineMethod, MachineOperation, SsaMethod, SsaValueId, TypeConstraint};
use khymics_core::model::CancellationToken;
use khymics_passes::analysis::byte_partitioned_memory_ssa::BytePartitionedMemorySsa;
use khymics_passes::analysis::invariant_verifier::{InvariantVerifier, VerificationResult};
use khymics_passes::analysis::memory_ssa_builder::MemorySsaBuilder;
use khymics_passes::analysis::memory_ssa_models::CallMemoryEffect;
use khymics_passes::analysis::metadata_type_constraints::MetadataTypeConstraints;
use khymics_passes::analysis::pointer_extent::PointerExtent;
use khymics_passes::analysis::ssa_builder::SsaBuilder;
use khymics_passes::analysis::ssa_liveness_analysis::SsaLivenessAnalysis;
use khymics_passes::analysis::ssa_pass_infrastructure::{SsaPassContext, SsaPassManager};
use khymics_passes::analysis::stack_reload_forwarding::StackReloadForwarding;
use khymics_passes::analysis::stack_slot_analysis::{
    StackSlot, StackSlotAnalysisResult, StackSlotAnalyzer,
};
use khymics_passes::analysis::stack_slot_analysis_indexed::IndexedStackExtents;
use khymics_passes::semantics::semantic_resolvers::IEntryRegisterUse;

use super::pipeline_contracts::{ISsaAnalysisStage, PipelineResult, throw_if_cancelled};

/// C# `SsaPipelineResult` 记录（定义在 `pipeline_contracts`，详细结果随
/// `ISsaAnalysisStage::build` 面传递到语义阶段；本文件 re-export 保持旧路径）。
pub use super::pipeline_contracts::SsaPipelineResult;

pub type CallEffectsFn = Arc<dyn Fn(&MachineOperation) -> Option<CallMemoryEffect> + Send + Sync>;
pub type MetadataConstraintsFn =
    Arc<dyn Fn(&SsaMethod) -> IndexMap<Arc<str>, TypeConstraint> + Send + Sync>;
pub type CalleeExtentFn = Arc<dyn Fn(u64, &str) -> Option<PointerExtent> + Send + Sync>;
pub type CalleeReadsFn = Arc<dyn Fn(u64, &str) -> bool + Send + Sync>;

/// C# `DefaultSsaAnalysisStage(...)` 五参构造。
pub struct DefaultSsaAnalysisStage {
    /// 直接调用的被调方经某个传参寄存器收到的指针碰得到多远；`None` 时一律算到下一个边界。
    callee_extent: Option<CalleeExtentFn>,
    /// 直接调用的被调方入口读不读某个传参寄存器；没有机器码事实时一律算读。
    callee_reads: Option<CalleeReadsFn>,
    pass_manager: SsaPassManager,
    call_effects: Option<CallEffectsFn>,
    metadata_constraints: Option<MetadataConstraintsFn>,
}

impl DefaultSsaAnalysisStage {
    pub fn new(
        pass_manager: Option<SsaPassManager>,
        call_effects: Option<CallEffectsFn>,
        metadata_constraints: Option<MetadataConstraintsFn>,
        entry_uses: Option<Arc<dyn IEntryRegisterUse + Send + Sync>>,
        pointer_extents: Option<CalleeExtentFn>,
    ) -> Self {
        let callee_extent = if khymics_passes::cached_env!("IL2CPP_NO_CALLEE_EXTENT") == Some("1")
        {
            None
        } else {
            pointer_extents
        };
        let callee_reads = if entry_uses.is_none()
            || khymics_passes::cached_env!("IL2CPP_NO_CALLEE_ENTRY_ESCAPE") == Some("1")
        {
            None
        } else {
            let entry_uses = entry_uses.clone().unwrap();
            Some(Arc::new(move |target: u64, register: &str| -> bool {
                entry_uses
                    .entry_use(target)
                    .map(|entry_use| entry_use.reads(register))
                    .unwrap_or(true)
            }) as CalleeReadsFn)
        };
        Self {
            callee_extent,
            callee_reads,
            pass_manager: pass_manager.unwrap_or_else(SsaPassManager::standard),
            call_effects,
            metadata_constraints,
        }
    }

    /// C# `Build(machine, token)`（`tombstoneForwarded: true`，
    /// 辅助分析按 `IL2CPP_VERIFY_MEMORY_SSA` 开关）。
    pub fn build_default(
        &self,
        machine: &MachineMethod,
        cancellation_token: &CancellationToken,
    ) -> PipelineResult<SsaPipelineResult> {
        self.build_detailed_impl(
            machine,
            cancellation_token,
            true,
            khymics_passes::cached_env!("IL2CPP_VERIFY_MEMORY_SSA") == Some("1"),
        )
    }

    /// C# 内部重载 `Build(machine, token, tombstoneForwarded)`。
    pub fn build_with_tombstone(
        &self,
        machine: &MachineMethod,
        cancellation_token: &CancellationToken,
        tombstone_forwarded: bool,
    ) -> PipelineResult<SsaPipelineResult> {
        self.build_detailed_impl(
            machine,
            cancellation_token,
            tombstone_forwarded,
            khymics_passes::cached_env!("IL2CPP_VERIFY_MEMORY_SSA") == Some("1"),
        )
    }

    /// C# `BuildDetailed(machine, token = default)`（`includeAuxiliaryAnalyses: true`）。
    pub fn build_detailed(
        &self,
        machine: &MachineMethod,
        cancellation_token: &CancellationToken,
    ) -> PipelineResult<SsaPipelineResult> {
        self.build_detailed_impl(machine, cancellation_token, true, true)
    }

    /// 特化循环期间构造 SSA 的详细面（C# `internal BuildDetailed(..., tombstoneForwarded, includeAuxiliaryAnalyses)`）。
    pub fn build_detailed_with_flags(
        &self,
        machine: &MachineMethod,
        cancellation_token: &CancellationToken,
        tombstone_forwarded: bool,
        include_auxiliary_analyses: bool,
    ) -> PipelineResult<SsaPipelineResult> {
        self.build_detailed_impl(
            machine,
            cancellation_token,
            tombstone_forwarded,
            include_auxiliary_analyses,
        )
    }

    fn build_detailed_impl(
        &self,
        machine: &MachineMethod,
        cancellation_token: &CancellationToken,
        tombstone_forwarded: bool,
        include_auxiliary_analyses: bool,
    ) -> PipelineResult<SsaPipelineResult> {
        throw_if_cancelled(cancellation_token)?;
        // 按寄存器下标访问的帧对象先假设只碰得到它自己被访问的那几格（乐观），建好 SSA 后用常量下标验证
        // （StackSlotAnalyzer.CheckIndexedExtents）；不成立就按验证出的落点重建一次，再不成立整组退回保守区间。
        // 作废的那几轮在机器方法上留下的诊断撤掉。
        let diagnostics = machine.diagnostics.count();
        let callee_reads_ref: Option<&dyn Fn(u64, &str) -> bool> = self
            .callee_reads
            .as_ref()
            .map(|f| &**f as &dyn Fn(u64, &str) -> bool);
        let callee_extent_ref: Option<&dyn Fn(u64, &str) -> Option<PointerExtent>> = self
            .callee_extent
            .as_ref()
            .map(|f| &**f as &dyn Fn(u64, &str) -> Option<PointerExtent>);
        let mut stack = StackSlotAnalyzer::analyze_with(
            machine,
            Some(IndexedStackExtents::optimistic()),
            callee_reads_ref,
            callee_extent_ref,
        );
        for round in 0.. {
            let (result, constants, forwarded_slots) = self.build_from(
                machine,
                &stack,
                cancellation_token,
                tombstone_forwarded,
                include_auxiliary_analyses,
            )?;
            if stack.indexed_extents.is_none() || stack.assumed_indexed_accesses.is_empty() {
                return Ok(result);
            }

            let forwarded: Vec<StackSlot> = forwarded_slots.iter().cloned().collect();
            let (holds, refined) = StackSlotAnalyzer::check_indexed_extents(
                &stack,
                &result.method,
                &constants,
                Some(&forwarded),
            );
            let trace_enabled = khymics_passes::cached_env!("IL2CPP_TRACE_STACKSLOT")
                .is_some_and(|trace| !trace.is_empty() && trace != "0");
            if trace_enabled {
                let refined_text = match &refined {
                    None => String::new(),
                    Some(refined) => {
                        let conservative: Vec<String> =
                            refined.conservative.iter().map(|v| v.to_string()).collect();
                        let mut proven_pairs: Vec<(&i64, &Arc<[(i64, i64)]>)> =
                            refined.proven.iter().collect();
                        proven_pairs.sort_by_key(|(key, _)| *key);
                        let proven: Vec<String> = proven_pairs
                            .into_iter()
                            .map(|(key, ranges)| {
                                let ranges: Vec<String> = ranges
                                    .iter()
                                    .map(|(start, end)| format!("{start}..{end}"))
                                    .collect();
                                format!("{}:{}", key, ranges.join("/"))
                            })
                            .collect();
                        format!(
                            "\tconservative=[{}]\tproven=[{}]",
                            conservative.join(","),
                            proven.join(" ")
                        )
                    }
                };
                eprintln!(
                    "[ssx] {}\tround={}\tholds={}{}",
                    machine.method, round, holds, refined_text
                );
            }

            if holds {
                return Ok(result);
            }

            machine.diagnostics.roll_back_to(diagnostics);
            stack = StackSlotAnalyzer::analyze_with(
                machine,
                if round == 0 { refined } else { None },
                callee_reads_ref,
                callee_extent_ref,
            );
        }
        unreachable!("SSA 区间重建循环必从 return/holds 出口终止")
    }

    #[allow(clippy::too_many_arguments)]
    fn build_from(
        &self,
        machine: &MachineMethod,
        stack: &StackSlotAnalysisResult,
        cancellation_token: &CancellationToken,
        tombstone_forwarded: bool,
        include_auxiliary_analyses: bool,
    ) -> PipelineResult<(
        SsaPipelineResult,
        IndexMap<SsaValueId, u64>,
        IndexSet<StackSlot>,
    )> {
        let scalar = SsaBuilder::build_with(machine, stack.clone());
        throw_if_cancelled(cancellation_token)?;
        let memory = if include_auxiliary_analyses {
            let call_effects_ref: Option<&dyn Fn(&MachineOperation) -> Option<CallMemoryEffect>> =
                self.call_effects
                    .as_ref()
                    .map(|f| &**f as &dyn Fn(&MachineOperation) -> Option<CallMemoryEffect>);
            Some(MemorySsaBuilder::build(
                machine,
                Some(&scalar),
                call_effects_ref,
            ))
        } else {
            None
        };
        let mut context = SsaPassContext::from_build(scalar);
        // 整格没提升（成对访问与邻格重叠、栈着色复用了同一格）的栈格上，到达的写都是同一个值的读回就是那个值。
        let forwarded_slots =
            StackReloadForwarding::apply(&mut context, stack, tombstone_forwarded).1;
        let constraints: Option<IndexMap<Arc<str>, TypeConstraint>> = self
            .metadata_constraints
            .as_ref()
            .map(|f| f(context.method()));
        if let Some(constraints) = &constraints {
            MetadataTypeConstraints::apply(&mut context, constraints);
        }

        let report = self.pass_manager.run_to_fixed_point(&mut context, 32);
        if let Some(constraints) = &constraints {
            MetadataTypeConstraints::apply(&mut context, constraints);
        }

        // 无条件构造实时 7 分区字节精确 MemorySSA（无 3M 格上限、无 alloca 整方法放弃）并挂到结果上（见文件头 NOTE）。
        let partitioned_memory = BytePartitionedMemorySsa::build(
            context.method(),
            context.control_flow(),
            context.dominance(),
        );

        throw_if_cancelled(cancellation_token)?;
        let scalar_verification = InvariantVerifier::verify_context(&context);
        let memory_verification = if include_auxiliary_analyses {
            match &memory {
                Some(memory) => InvariantVerifier::verify_memory(memory, context.control_flow()),
                None => VerificationResult::new(Vec::new()),
            }
        } else {
            VerificationResult::new(Vec::new())
        };
        let liveness = if include_auxiliary_analyses {
            Some(SsaLivenessAnalysis::compute(context.method()))
        } else {
            None
        };
        Self::report_violations(context.method(), &scalar_verification, "SSA");
        if include_auxiliary_analyses {
            Self::report_violations(context.method(), &memory_verification, "Memory SSA");
        }

        let constants = context.constants().clone();
        Ok((
            SsaPipelineResult {
                method: Self::take_method(&context),
                memory,
                liveness,
                passes: report,
                scalar_verification,
                memory_verification,
                partitioned_memory,
            },
            constants,
            forwarded_slots,
        ))
    }

    /// NOTE(port): `SsaPassContext` 无取所有权面（见 passes 的
    /// `ssa_pass_infrastructure`），按字段重组 `SsaMethod` 取出（块/值克隆、
    /// 诊断按序复制，与 C# 的引用语义等价）。
    fn take_method(context: &SsaPassContext) -> SsaMethod {
        let method = context.method();
        let mut taken = SsaMethod::new(
            method.method.clone(),
            method.entry_block,
            method.entry_address,
        );
        taken.blocks = method.blocks.clone();
        taken.values = method.values.clone();
        for diagnostic in method.diagnostics.items() {
            taken.diagnostics.add(diagnostic);
        }
        taken
    }

    fn report_violations(method: &SsaMethod, verification: &VerificationResult, layer: &str) {
        for violation in verification.violations.iter() {
            method.diagnostics.error(
                violation.code.clone(),
                format!("{layer} 不变量失败：{}", violation.message),
                None,
            );
        }
    }
}

impl Default for DefaultSsaAnalysisStage {
    fn default() -> Self {
        Self::new(None, None, None, None, None)
    }
}

// SAFETY: the stage is immutable after construction (all fields set in
// `new`/`default`, every entry point takes `&self`); mirroring the
// `DefaultSemanticAnalysisStage` precedent beside it. The other fields are
// `Option<Arc<dyn Fn… + Send + Sync>>` closures. The sole blocker for the
// auto traits is `SsaPassManager` (passes crate, not this file's to widen):
// its `Vec<Box<dyn SsaPass>>` carries no `+ Send + Sync`. The manager is
// only ever used through `&self` (`run_to_fixed_point`), each pass's
// `run(&self, &mut context)` works on the per-call context, and the
// `standard()` passes are stateless unit structs — no state survives a
// call, so concurrent builds cannot race through this type. (A custom
// pass injected via `SsaPassManager::with_passes` must likewise tolerate
// concurrent `run` calls, as in C# where the stage is shared across
// parallel session workers.)
unsafe impl Send for DefaultSsaAnalysisStage {}
unsafe impl Sync for DefaultSsaAnalysisStage {}

impl ISsaAnalysisStage for DefaultSsaAnalysisStage {
    fn build(
        &self,
        method: &MachineMethod,
        cancellation_token: &CancellationToken,
    ) -> PipelineResult<SsaPipelineResult> {
        self.build_default(method, cancellation_token)
    }

    fn build_tombstone_forwarded(
        &self,
        method: &MachineMethod,
        cancellation_token: &CancellationToken,
        tombstone_forwarded: bool,
    ) -> PipelineResult<SsaPipelineResult> {
        self.build_with_tombstone(method, cancellation_token, tombstone_forwarded)
    }
}
