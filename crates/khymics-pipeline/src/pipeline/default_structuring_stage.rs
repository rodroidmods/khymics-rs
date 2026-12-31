//! Port of `Khymics.Decompiler/Pipeline/DefaultStructuringStage.cs`。
//!
//! NOTE(port): C# 的 `_options with { CancellationToken = token }` 是浅拷贝
//! 改写；Rust 侧现在 `StructuringOptions` 实现了 `Clone`，每次调用在锁内
//! 克隆一份选项、换入本次令牌后立即放锁再结构化（与 C# 一致，可重入、
//! 不串行化并行 worker）。此前持锁跨结构化调用会让访问器/内联被调方的
//! 递归结构化在同一线程上自锁死。

use std::sync::Mutex;

use khymics_core::ir::SemanticMethod;
use khymics_core::model::CancellationToken;
use khymics_passes::structuring::control_flow_structurer::ControlFlowStructurer;
use khymics_passes::structuring::structured_ast::StructuredMethod;
use khymics_passes::structuring::structuring_options::StructuringOptions;

use super::pipeline_contracts::{IStructuringStage, PipelineResult, throw_if_cancelled};

/// C# `DefaultStructuringStage(options = null, structurer = null)`。
pub struct DefaultStructuringStage {
    options: Mutex<StructuringOptions>,
    structurer: ControlFlowStructurer,
}

impl DefaultStructuringStage {
    pub fn new() -> Self {
        Self {
            options: Mutex::new(StructuringOptions::default()),
            structurer: ControlFlowStructurer::new(),
        }
    }

    pub fn with_options(options: StructuringOptions) -> Self {
        Self {
            options: Mutex::new(options),
            structurer: ControlFlowStructurer::new(),
        }
    }

    pub fn with_parts(options: StructuringOptions, structurer: ControlFlowStructurer) -> Self {
        Self {
            options: Mutex::new(options),
            structurer,
        }
    }
}

impl Default for DefaultStructuringStage {
    fn default() -> Self {
        Self::new()
    }
}

// SAFETY: the stage is immutable after construction (both fields private,
// set only in the constructors); mirroring the `DefaultSemanticAnalysisStage`
// precedent. `options` is only ever accessed through its `Mutex`, and
// `structure` holds the lock guard for the whole call — the token swap and
// the `structurer.structure(&self, Some(&options))` invocation alike — so
// concurrent callers on a shared stage instance are serialized rather than
// racing. `ControlFlowStructurer` is a stateless unit struct. The auto
// traits fail only because `StructuringOptions` (passes crate) holds
// `Arc<dyn IInstanceFieldLookup>` / `Arc<dyn IConstructorSignatureLookup>` /
// `Arc<dyn IVirtualDispatchResolver>` without `+ Send + Sync`; widening
// those fields (in both `StructuringOptions` and
// `StructuredResugaringContext`) would cascade past this file into the
// session's assembly site and passes-side consumers that store context
// lookups into plain-bounded slots, so the local unsafe impl is the
// smaller-blast-radius fix.
unsafe impl Send for DefaultStructuringStage {}
unsafe impl Sync for DefaultStructuringStage {}

impl IStructuringStage for DefaultStructuringStage {
    fn structure(
        &self,
        semantic: &SemanticMethod,
        cancellation_token: &CancellationToken,
    ) -> PipelineResult<StructuredMethod> {
        throw_if_cancelled(cancellation_token)?;
        // C# `_options with { CancellationToken = cancellationToken }`（CanBeCanceled 时）：
        // 按调用克隆，锁只护住克隆本身，结构化期间不持锁。
        let mut options = self
            .options
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        options.cancellation_token = cancellation_token.clone();
        Ok(self.structurer.structure(semantic, Some(&options)))
    }
}
