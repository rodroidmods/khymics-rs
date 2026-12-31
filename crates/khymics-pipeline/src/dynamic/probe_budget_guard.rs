//! Port of `Khymics.Decompiler/Dynamic/ProbeBudgetGuard.cs` (151 lines):
//! 所有执行后端共用的硬预算计数器。
//!
//! NOTE(port) — `CancellationToken`：C# 构造参数 `CancellationToken
//! cancellationToken = default` 落为
//! `khymics_core::model::CancellationToken`（已落盘的 core 层端口，克隆
//! 共享同一原子标志，与 C# 句柄语义一致）；`IsCancellationRequested`
//! 对应 `is_cancellation_requested()`。无参默认形态另有
//! [`ProbeBudgetGuard::with_default_token`]（C# 的 `default` 令牌面）。
//!
//! NOTE(port) — 构造与参数校验：C# 构造时 `config.Validate()` 抛
//! `ArgumentOutOfRangeException`，`ConsumeTraceEntries` /
//! `ReserveMemory` / `ReleaseMemory` 的参数越界同样抛。此处
//! `ProbeBudgetGuard::new` 按原抛点 panic（携带 `Validate` 的消息），
//! 另有 `try_new(...) -> Result<Self, String>` 的不抛面；计数类方法的
//! 越界参数按同 crate 契约违反惯例 panic（见
//! `benchmarking::script_method_catalog` 的同类先例）。
//!
//! NOTE(port) — 时钟：C# `Stopwatch`（单调）对应 `std::time::Instant`；
//! `WallClockBudget` 为 `Duration`，`Elapsed <= WallClockBudget` 原样保留。
//!
//! NOTE(port) — `ConsumeInstruction(int traceEntries = 1)` 的默认参数面
//! 为 [`ProbeBudgetGuard::consume_single_instruction`]；全量面为
//! `consume_instruction(trace_entries)`。

use std::time::Instant;

use khymics_core::model::CancellationToken;

use super::probe_models::{ProbeConfig, StopReason};

/// C# `public sealed class ProbeBudgetGuard`。
pub struct ProbeBudgetGuard {
    config: ProbeConfig,
    cancellation_token: CancellationToken,
    started_at: Instant,
    call_depth: i32,
    call_count: i32,
    instruction_count: i32,
    trace_entries: i32,
    unmapped_pages: i32,
    mapped_bytes: i64,
    failure_reason: Option<StopReason>,
    peak_mapped_bytes: i64,
}

impl ProbeBudgetGuard {
    /// C# `public ProbeBudgetGuard(ProbeConfig config,
    /// CancellationToken cancellationToken = default)`：构造先
    /// `config.Validate()`。
    ///
    /// NOTE(port): C# 的校验抛错在此 panic（见模块头）；不抛面见
    /// [`ProbeBudgetGuard::try_new`]。
    pub fn new(config: ProbeConfig, cancellation_token: CancellationToken) -> Self {
        match Self::try_new(config, cancellation_token) {
            Ok(guard) => guard,
            Err(message) => panic!("{message}"),
        }
    }

    /// `ProbeBudgetGuard::new` 的不抛面：校验失败时返回 `Err(String)`。
    pub fn try_new(
        config: ProbeConfig,
        cancellation_token: CancellationToken,
    ) -> Result<Self, String> {
        config.validate()?;
        Ok(Self {
            config,
            cancellation_token,
            started_at: Instant::now(),
            call_depth: 0,
            call_count: 0,
            instruction_count: 0,
            trace_entries: 0,
            unmapped_pages: 0,
            mapped_bytes: 0,
            failure_reason: None,
            peak_mapped_bytes: 0,
        })
    }

    /// C# 以默认（不可取消）令牌构造的形态。
    ///
    /// NOTE(port): 校验失败时 panic（同 `new`）；不抛面为
    /// `try_new(config, CancellationToken::default())`。
    pub fn with_default_token(config: ProbeConfig) -> Self {
        Self::new(config, CancellationToken::default())
    }

    /// C# `public StopReason? FailureReason { get; private set; }`。
    pub fn failure_reason(&self) -> Option<StopReason> {
        self.failure_reason
    }

    /// C# `public int InstructionCount => _instructionCount;`。
    pub fn instruction_count(&self) -> i32 {
        self.instruction_count
    }

    /// C# `public long PeakMappedBytes { get; private set; }`。
    pub fn peak_mapped_bytes(&self) -> i64 {
        self.peak_mapped_bytes
    }

    /// C# `ConsumeInstruction(int traceEntries = 1)` 的默认参数面。
    pub fn consume_single_instruction(&mut self) -> bool {
        self.consume_instruction(1)
    }

    /// C# `ConsumeInstruction(int traceEntries = 1)`。
    pub fn consume_instruction(&mut self, trace_entries: i32) -> bool {
        if !self.check_external_stop() {
            return false;
        }
        if self.instruction_count >= self.config.instruction_budget {
            return self.fail(StopReason::InstructionBudgetExceeded);
        }
        self.instruction_count += 1;
        self.consume_trace_entries(trace_entries)
    }

    /// C# `ConsumeTraceEntries(int count)`。
    ///
    /// NOTE(port): `count < 0` 的 C# 抛错在此 panic（见模块头）。
    pub fn consume_trace_entries(&mut self, count: i32) -> bool {
        if count < 0 {
            panic!("消费的跟踪条目数不能为负（C# ArgumentOutOfRangeException，参数 'count'）。");
        }
        if count > self.config.trace_entry_budget - self.trace_entries {
            return self.fail(StopReason::TraceBudgetExceeded);
        }
        self.trace_entries += count;
        true
    }

    /// C# `ReserveMemory(long byteCount)`。
    ///
    /// NOTE(port): `byteCount < 0` 的 C# 抛错在此 panic（见模块头）。
    pub fn reserve_memory(&mut self, byte_count: i64) -> bool {
        if byte_count < 0 {
            panic!(
                "预留的内存字节数不能为负（C# ArgumentOutOfRangeException，参数 'byteCount'）。"
            );
        }
        if byte_count > self.config.memory_budget_bytes - self.mapped_bytes {
            return self.fail(StopReason::MemoryBudgetExceeded);
        }
        self.mapped_bytes += byte_count;
        if self.mapped_bytes > self.peak_mapped_bytes {
            self.peak_mapped_bytes = self.mapped_bytes;
        }
        true
    }

    /// C# `ReleaseMemory(long byteCount)`。
    ///
    /// NOTE(port): `byteCount < 0 || byteCount > _mappedBytes` 的 C#
    /// 抛错在此 panic（见模块头）。
    pub fn release_memory(&mut self, byte_count: i64) {
        if byte_count < 0 || byte_count > self.mapped_bytes {
            panic!("释放的内存字节数越界（C# ArgumentOutOfRangeException，参数 'byteCount'）。");
        }
        self.mapped_bytes -= byte_count;
    }

    /// C# `ConsumeUnmappedPage()`。
    pub fn consume_unmapped_page(&mut self) -> bool {
        if self.unmapped_pages >= self.config.unmapped_page_budget {
            return self.fail(StopReason::UnmappedPageBudgetExceeded);
        }
        self.unmapped_pages += 1;
        true
    }

    /// C# `EnterCall()`。
    pub fn enter_call(&mut self) -> bool {
        if self.call_count >= self.config.call_budget {
            return self.fail(StopReason::CallBudgetExceeded);
        }
        if self.call_depth >= self.config.call_depth_budget {
            return self.fail(StopReason::CallDepthExceeded);
        }
        self.call_count += 1;
        self.call_depth += 1;
        true
    }

    /// C# `LeaveCall()`。
    pub fn leave_call(&mut self) {
        if self.call_depth > 0 {
            self.call_depth -= 1;
        }
    }

    /// C# `public int CallDepth => _callDepth;`。
    pub fn call_depth(&self) -> i32 {
        self.call_depth
    }

    /// C# `CheckExternalStop()`：已失败短路返回 false；令牌取消 →
    /// `Cancelled`；墙钟未超 → true；否则墙钟超支失败。
    pub fn check_external_stop(&mut self) -> bool {
        if self.failure_reason.is_some() {
            return false;
        }
        if self.cancellation_token.is_cancellation_requested() {
            return self.fail(StopReason::Cancelled);
        }
        self.started_at.elapsed() <= self.config.wall_clock_budget
            || self.fail(StopReason::WallClockBudgetExceeded)
    }

    /// C# `public bool Fail(StopReason reason)`：首个失败原因粘滞，
    /// 恒返回 false。
    pub fn fail(&mut self, reason: StopReason) -> bool {
        if self.failure_reason.is_none() {
            self.failure_reason = Some(reason);
        }
        false
    }
}
