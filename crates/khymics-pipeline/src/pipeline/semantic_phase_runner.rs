//! Port of `Khymics.Decompiler/Pipeline/SemanticPhaseRunner.cs`（内部静态类）。
//!
//! 语义阶段的收敛驱动与快速前置判定：
//! - 提供有界不动点执行（`run_fixpoint`），一轮无变化立即停止，替代手工展开的重复调用；
//! - 按变化门控死局部消除（`dce_if_changed`），避免无改动时反复全图扫描；
//! - 快速检查方法里是否仍存在未解析的访存原语（`has_unresolved_loads` /
//!   `has_unresolved_stores`），让主访问路径引擎（`AccessPathFolding`）先落位后
//!   直接跳过多余的遗留兜底趟。
//!
//! NOTE(port): C# 的 `ReferenceEquals(next, current)` 身份判定在 Rust 的
//! 值语义（`SemanticMethod` 按值进出）下以结构等价（方法壳 + 参数 + 块序 +
//! 落点元数据，诊断袋除外）近似：各趟无变化时回传同构体即视为收敛。
//! `RunVerified` 的回滚备份同理靠事前克隆实现。

use std::sync::OnceLock;

use khymics_core::ir::{
    SemanticExpressionKind, SemanticExpressionWalk, SemanticIntrinsicClassifier,
    SemanticIntrinsicKind, SemanticInvariantVerifier, SemanticMethod, SemanticStatementKind,
};
use khymics_core::model::{CancellationError, CancellationToken, DiagnosticSeverity};
use khymics_passes::semantics::dead_local_elimination::DeadLocalElimination;

use super::pipeline_contracts::{PipelineError, PipelineResult, throw_if_cancelled};

/// C# `private const int DefaultMaxExpressionDepth = 1024`。
pub const DEFAULT_MAX_EXPRESSION_DEPTH: i32 = 1024;

/// C# `SemanticPhaseRunner`（内部静态类；pipeline crate 内可见面）。
pub struct SemanticPhaseRunner;

pub(crate) static C_PIPE_EQ: khymics_core::prof::Counter = khymics_core::prof::Counter::new("pipe.structurally_equal");
pub(crate) static C_PIPE_FIXPOINT: khymics_core::prof::Counter = khymics_core::prof::Counter::new("pipe.run_fixpoint");
pub(crate) static C_PIPE_VERIFIED: khymics_core::prof::Counter = khymics_core::prof::Counter::new("pipe.run_verified");
pub(crate) static C_PIPE_SYNC: khymics_core::prof::Counter = khymics_core::prof::Counter::new("pipe.sync_and_audit");

fn structurally_equal(left: &SemanticMethod, right: &SemanticMethod) -> bool {
    C_PIPE_EQ.time(|| structurally_equal_inner(left, right))
}

fn structurally_equal_inner(left: &SemanticMethod, right: &SemanticMethod) -> bool {
    // Cheap discriminators (including container lengths) before the deep block comparison.
    left.method == right.method
        && left.is_static == right.is_static
        && left.return_type == right.return_type
        && left.entry_block_id == right.entry_block_id
        && left.next_lambda_bucket == right.next_lambda_bucket
        && left.parameters.len() == right.parameters.len()
        && left.blocks.len() == right.blocks.len()
        && left.landing_pads.len() == right.landing_pads.len()
        && left.parameters == right.parameters
        && left.blocks == right.blocks
        && left.landing_pads == right.landing_pads
}

impl SemanticPhaseRunner {
    /// 最多执行 `max_rounds` 轮；某轮未产生结构变化时立即收敛退出，
    /// 每轮校验取消令牌与表达式深度。
    pub fn run_fixpoint<F>(
        method: SemanticMethod,
        max_rounds: i32,
        mut round_body: F,
        dce_on_change: bool,
        cancellation_token: &CancellationToken,
        stage_name: Option<&str>,
        max_expression_depth: i32,
    ) -> PipelineResult<SemanticMethod>
    where
        F: FnMut(SemanticMethod) -> SemanticMethod,
    {
        C_PIPE_FIXPOINT.time(|| {
            Self::run_fixpoint_inner(
                method,
                max_rounds,
                &mut round_body,
                dce_on_change,
                cancellation_token,
                stage_name,
                max_expression_depth,
            )
        })
    }

    fn run_fixpoint_inner<F>(
        method: SemanticMethod,
        max_rounds: i32,
        round_body: &mut F,
        dce_on_change: bool,
        cancellation_token: &CancellationToken,
        stage_name: Option<&str>,
        max_expression_depth: i32,
    ) -> PipelineResult<SemanticMethod>
    where
        F: FnMut(SemanticMethod) -> SemanticMethod,
    {
        let original = method.clone();
        let mut current = method;
        for round in 0..max_rounds {
            throw_if_cancelled(cancellation_token)?;
            let next = round_body(current.clone());
            if structurally_equal(&next, &current) {
                break;
            }

            let candidate = if dce_on_change {
                DeadLocalElimination::apply(next)
            } else {
                next
            };
            if max_expression_depth > 0 {
                let depth = SemanticExpressionWalk::max_depth(&candidate);
                if depth > max_expression_depth {
                    current.diagnostics.warn(
                        "PHASE_DEPTH_STOP",
                        format!(
                            "表达式嵌套深度达到上限：{} 第 {} 轮后最深 {} 层（上限 {}），已回退至上一收敛轮次。",
                            stage_name.unwrap_or("fixpoint"),
                            round + 1,
                            depth,
                            max_expression_depth
                        ),
                        None,
                    );
                    break;
                }
            }

            current = candidate;
        }

        if !structurally_equal(&current, &original) {
            current.locals.sync_from_blocks(&current.blocks);
        }

        Ok(current)
    }

    /// 同步方法级局部符号表，默认校验全部结构性错误（SEM003/SEM005–SEM008）及局部类型矛盾（SEM002）。
    pub fn sync_and_audit(method: SemanticMethod) -> SemanticMethod {
        C_PIPE_SYNC.time(|| Self::sync_and_audit_inner(method))
    }

    fn sync_and_audit_inner(mut method: SemanticMethod) -> SemanticMethod {
        method.locals.sync_from_blocks(&method.blocks);
        // Cached: this ran a fresh `env::var` (libc lock + allocation) on every method.
        static VERIFY_MODE: OnceLock<Option<String>> = OnceLock::new();
        let mode = VERIFY_MODE
            .get_or_init(|| std::env::var("IL2CPP_VERIFY_SEMANTIC").ok())
            .as_deref();
        if mode == Some("0") {
            return method;
        }

        let report = SemanticInvariantVerifier::verify(&method, DEFAULT_MAX_EXPRESSION_DEPTH);
        let include_all_warnings = mode == Some("1");
        for issue in &report.issues {
            if issue.severity == DiagnosticSeverity::Error {
                method
                    .diagnostics
                    .error(issue.code.clone(), issue.message.clone(), None);
            } else if issue.severity == DiagnosticSeverity::Warning
                && (include_all_warnings || issue.code.as_ref() == "SEM002")
            {
                method
                    .diagnostics
                    .warn(issue.code.clone(), issue.message.clone(), None);
            }
        }

        method
    }

    /// 执行带结构不变量硬门禁的语义阶段：若改写产生无效控制流/重复块/超深表达式
    /// （`SemanticInvariantReport.IsValid == false`），自动回滚至改写前的合法方法
    /// 并记入诊断，防止坏 IR 向下游级联放大。
    pub fn run_verified<F>(method: SemanticMethod, phase_name: &str, transform: F) -> SemanticMethod
    where
        F: FnOnce(SemanticMethod) -> PipelineResult<SemanticMethod>,
    {
        Self::run_verified_with_depth(method, phase_name, transform, DEFAULT_MAX_EXPRESSION_DEPTH)
    }

    /// C# `RunVerified(..., maxExpressionDepth)` 的深度可调面。
    pub fn run_verified_with_depth<F>(
        method: SemanticMethod,
        phase_name: &str,
        transform: F,
        max_expression_depth: i32,
    ) -> SemanticMethod
    where
        F: FnOnce(SemanticMethod) -> PipelineResult<SemanticMethod>,
    {
        C_PIPE_VERIFIED.time(|| {
            Self::run_verified_with_depth_inner(method, phase_name, transform, max_expression_depth)
        })
    }

    fn run_verified_with_depth_inner<F>(
        method: SemanticMethod,
        phase_name: &str,
        transform: F,
        max_expression_depth: i32,
    ) -> SemanticMethod
    where
        F: FnOnce(SemanticMethod) -> PipelineResult<SemanticMethod>,
    {
        let backup = method.clone();
        let candidate = match transform(method) {
            Ok(candidate) => candidate,
            Err(error) if error.is_cancelled() => {
                // C# 不吞 OperationCanceledException：取消必须上抛到管线边界
                // （外层 `catch_unwind` 收成 `PipelineError::Cancelled`），
                // 否则 --method-budget 会被回滚吞掉、方法继续跑完。
                let reason = match error {
                    PipelineError::Cancelled(reason) => reason,
                    _ => None,
                };
                std::panic::panic_any(match reason {
                    Some(reason) => CancellationError::CancelledWithReason(reason),
                    None => CancellationError::Cancelled,
                });
            }
            Err(error) => {
                let fallback = backup;
                let (type_name, message) = error.type_and_message();
                fallback.diagnostics.warn(
                    "PHASE_FAULT_ROLLBACK",
                    format!(
                        "阶段 {phase_name} 抛出异常 {type_name}（{message}），已自动回滚保持等价 IR。"
                    ),
                    None,
                );
                return fallback;
            }
        };

        if structurally_equal(&candidate, &backup) {
            return candidate;
        }

        let report = SemanticInvariantVerifier::verify(&candidate, max_expression_depth);
        if !report.is_valid() {
            let first = report
                .issues
                .iter()
                .find(|issue| issue.severity == DiagnosticSeverity::Error)
                .expect("IsValid == false 必有 Error 级问题");
            let fallback = backup;
            fallback.diagnostics.warn(
                "PHASE_ROLLBACK",
                format!(
                    "阶段 {phase_name} 触发不变量违例 {}（{}），已自动回滚保持等价 IR。",
                    first.code, first.message
                ),
                None,
            );
            return fallback;
        }

        candidate
    }

    /// 仅当 `after` 与 `before` 结构不同时跑一次死局部消除。
    pub fn dce_if_changed(before: &SemanticMethod, after: SemanticMethod) -> SemanticMethod {
        if structurally_equal(before, &after) {
            after
        } else {
            DeadLocalElimination::apply(after)
        }
    }

    /// 方法里是否仍有可由 `AccessPathFolding` / `LocalTypeSolver` 解析的原始内存读写
    /// （与 `has_unresolved_loads` / `has_unresolved_stores` 口径对齐）。
    pub fn has_unresolved_memory_ops(
        method: &SemanticMethod,
        include_stores: bool,
        include_loads: bool,
    ) -> bool {
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if include_stores {
                    if let SemanticStatementKind::StoreIntrinsic { name, .. } = &statement.kind
                        && SemanticIntrinsicClassifier::is_unresolved_store(
                            SemanticIntrinsicClassifier::classify(name),
                        )
                    {
                        return true;
                    }

                    if let SemanticStatementKind::Expression { value } = &statement.kind
                        && let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &value.kind
                    {
                        let kind = SemanticIntrinsicClassifier::classify(name);
                        if kind == SemanticIntrinsicKind::CallUnknown
                            || kind == SemanticIntrinsicKind::CallIndirect
                        {
                            return true;
                        }
                    }
                }

                if include_loads {
                    let mut found = false;
                    SemanticExpressionWalk::for_each_statement(statement, &mut |expression| {
                        if !found
                            && let SemanticExpressionKind::RuntimeIntrinsic { name, .. } =
                                &expression.kind
                            && SemanticIntrinsicClassifier::is_unresolved_load(
                                SemanticIntrinsicClassifier::classify(name),
                            )
                        {
                            found = true;
                        }
                    });
                    if found {
                        return true;
                    }
                }
            }
        }

        false
    }

    /// 方法里是否仍有未解出的原始加载、lane 读取或可能折叠的地址算术。
    pub fn has_unresolved_loads(method: &SemanticMethod) -> bool {
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let mut found = false;
                SemanticExpressionWalk::for_each_statement(statement, &mut |expression| {
                    if !found
                        && let SemanticExpressionKind::RuntimeIntrinsic { name, .. } =
                            &expression.kind
                        && SemanticIntrinsicClassifier::is_unresolved_load(
                            SemanticIntrinsicClassifier::classify(name),
                        )
                    {
                        found = true;
                    }
                });
                if found {
                    return true;
                }
            }
        }

        false
    }

    /// 方法里是否仍有未解出的原始存储（`store.unknown` / `store.compound` / 语句级写屏障调用）。
    pub fn has_unresolved_stores(method: &SemanticMethod) -> bool {
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::StoreIntrinsic { name, .. } = &statement.kind
                    && SemanticIntrinsicClassifier::is_unresolved_store(
                        SemanticIntrinsicClassifier::classify(name),
                    )
                {
                    return true;
                }
                if let SemanticStatementKind::Expression { value } = &statement.kind
                    && let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &value.kind
                {
                    let kind = SemanticIntrinsicClassifier::classify(name);
                    if kind == SemanticIntrinsicKind::CallUnknown
                        || kind == SemanticIntrinsicKind::CallIndirect
                    {
                        return true;
                    }
                }
            }
        }

        false
    }
}
