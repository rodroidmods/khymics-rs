//! Port of `Khymics.Decompiler/Dynamic/ProbeModels.cs` (231 lines).
//!
//! C# is a set of enums plus positional `sealed record`s and the
//! `IProbeExecutor` interface. This module mirrors every field, every
//! computed property (`EffectiveSize`, `Contains`, `IsSuccessful`,
//! `IsBudgetExceeded`), the `ProbeConfig` defaults/`Validate`, and the
//! `ProbeRequest.Create` / `RawTrace.Empty` factories exactly, with
//! `snake_case` field names and Rust `new(...)` constructors whose
//! parameter order matches the C# positional records (the same style as
//! `crate::verification::verification_models`).
//!
//! `ImmutableArray<T>` maps to `Vec<T>`; `byte[]` maps to `Vec<u8>`;
//! `ulong`/`long`/`int` map to `u64`/`i64`/`i32`; `TimeSpan` maps to
//! `std::time::Duration`; the nullable `string?`/`ulong?` members map to
//! `Option<String>`/`Option<u64>`.
//!
//! NOTE(port) — `IProbeExecutor`: C# `ValueTask<RawTrace> ExecuteAsync(...,
//! CancellationToken)` has no async runtime on this side, so the trait is
//! synchronous: `fn execute(&self, request: &ProbeRequest, config:
//! &ProbeConfig, cancellation_token: &CancellationToken) -> RawTrace`,
//! with `CancellationToken` = `khymics_core::model::CancellationToken`
//! (the finished core-layer port). `Name`/`Availability` become
//! `name(&self) -> &str` / `availability(&self) -> ProbeAvailability`.
//!
//! NOTE(port) — flags: C# `[Flags] enum ProbeMemoryPermissions` is a
//! transparent newtype over `i32` (same modelling as
//! `khymics_frontend::binary::elf_models::ElfSegmentPermissions`), so
//! arbitrary bit patterns from C# casts remain representable.
//!
//! NOTE(port) — `ProbeConfig.Validate` throws in C#; here it returns
//! `Result<(), String>` carrying the same messages (the two custom
//! Chinese messages verbatim; the framework `ArgumentOutOfRangeException`
//! texts in their .NET wording). Callers that mirror a bare C#
//! `config.Validate();` statement may ignore the `Result`.
//!
//! Enum `Display` impls render the C# member names (`Z`, `Returned`,
//! `Little`-style), because C# string interpolation of an enum prints the
//! member name — the canonical hash texts in `behavior_digest` and
//! `probe_cache` depend on this.

use std::fmt;
use std::ops::{BitOr, BitOrAssign};
use std::time::Duration;

use khymics_core::model::{CancellationToken, TargetAbi};

/// C# `public enum ProbeCase { Z, L, B, H }`。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProbeCase {
    /// <summary>全零标量与空指针。</summary>
    Z,
    /// <summary>有效指针链与低幅标量。</summary>
    L,
    /// <summary>关键字节/位翻转与边界标量。</summary>
    B,
    /// <summary>最小布局对象头与高幅标量。</summary>
    H,
}

impl ProbeCase {
    /// C# 成员名（字符串插值形态）。
    pub fn name(&self) -> &'static str {
        match self {
            ProbeCase::Z => "Z",
            ProbeCase::L => "L",
            ProbeCase::B => "B",
            ProbeCase::H => "H",
        }
    }

    /// 按 C# 成员名解析（JSON 反序列化面，见 `probe_cache`）。
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "Z" => Some(ProbeCase::Z),
            "L" => Some(ProbeCase::L),
            "B" => Some(ProbeCase::B),
            "H" => Some(ProbeCase::H),
            _ => None,
        }
    }
}

impl fmt::Display for ProbeCase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// C# `[Flags] public enum ProbeMemoryPermissions { None = 0, Read = 1,
/// Write = 2, Execute = 4 }` —— 透明 newtype（见模块头 NOTE(port)）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ProbeMemoryPermissions(pub i32);

impl ProbeMemoryPermissions {
    pub const NONE: Self = Self(0);
    pub const READ: Self = Self(1);
    pub const WRITE: Self = Self(2);
    pub const EXECUTE: Self = Self(4);

    /// C# `(int)permissions`。
    pub fn bits(&self) -> i32 {
        self.0
    }

    /// C# `(ProbeMemoryPermissions)bits`（任意位模式原样保留）。
    pub fn from_bits(bits: i32) -> Self {
        Self(bits)
    }

    /// C# `HasFlag(flag)`。
    pub fn has_flag(&self, flag: Self) -> bool {
        self.0 & flag.0 == flag.0
    }

    /// C# `HasFlag` 的别名形态（`contains` 惯例）。
    pub fn contains(&self, flag: Self) -> bool {
        self.has_flag(flag)
    }
}

impl BitOr for ProbeMemoryPermissions {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for ProbeMemoryPermissions {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

/// C# `public enum MemoryAccessKind { Read, Write }`。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemoryAccessKind {
    Read,
    Write,
}

impl MemoryAccessKind {
    pub fn name(&self) -> &'static str {
        match self {
            MemoryAccessKind::Read => "Read",
            MemoryAccessKind::Write => "Write",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "Read" => Some(MemoryAccessKind::Read),
            "Write" => Some(MemoryAccessKind::Write),
            _ => None,
        }
    }
}

impl fmt::Display for MemoryAccessKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// C# `public enum CallKind { Direct, Indirect }`。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CallKind {
    Direct,
    Indirect,
}

impl CallKind {
    pub fn name(&self) -> &'static str {
        match self {
            CallKind::Direct => "Direct",
            CallKind::Indirect => "Indirect",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "Direct" => Some(CallKind::Direct),
            "Indirect" => Some(CallKind::Indirect),
            _ => None,
        }
    }
}

impl fmt::Display for CallKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// C# `public enum StopReason { Returned, ReturnMarker,
/// NativeLibraryUnavailable, InstructionBudgetExceeded,
/// WallClockBudgetExceeded, UnmappedPageBudgetExceeded, CallBudgetExceeded,
/// CallDepthExceeded, MemoryBudgetExceeded, TraceBudgetExceeded,
/// UnmappedMemory, ProtectedMemory, InvalidInstruction, PltReturnStub,
/// InterpreterUnsupported, Cancelled, Fault }`。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StopReason {
    Returned,
    ReturnMarker,
    NativeLibraryUnavailable,
    InstructionBudgetExceeded,
    WallClockBudgetExceeded,
    UnmappedPageBudgetExceeded,
    CallBudgetExceeded,
    CallDepthExceeded,
    MemoryBudgetExceeded,
    TraceBudgetExceeded,
    UnmappedMemory,
    ProtectedMemory,
    InvalidInstruction,
    PltReturnStub,
    InterpreterUnsupported,
    Cancelled,
    Fault,
}

impl StopReason {
    pub fn name(&self) -> &'static str {
        match self {
            StopReason::Returned => "Returned",
            StopReason::ReturnMarker => "ReturnMarker",
            StopReason::NativeLibraryUnavailable => "NativeLibraryUnavailable",
            StopReason::InstructionBudgetExceeded => "InstructionBudgetExceeded",
            StopReason::WallClockBudgetExceeded => "WallClockBudgetExceeded",
            StopReason::UnmappedPageBudgetExceeded => "UnmappedPageBudgetExceeded",
            StopReason::CallBudgetExceeded => "CallBudgetExceeded",
            StopReason::CallDepthExceeded => "CallDepthExceeded",
            StopReason::MemoryBudgetExceeded => "MemoryBudgetExceeded",
            StopReason::TraceBudgetExceeded => "TraceBudgetExceeded",
            StopReason::UnmappedMemory => "UnmappedMemory",
            StopReason::ProtectedMemory => "ProtectedMemory",
            StopReason::InvalidInstruction => "InvalidInstruction",
            StopReason::PltReturnStub => "PltReturnStub",
            StopReason::InterpreterUnsupported => "InterpreterUnsupported",
            StopReason::Cancelled => "Cancelled",
            StopReason::Fault => "Fault",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "Returned" => Some(StopReason::Returned),
            "ReturnMarker" => Some(StopReason::ReturnMarker),
            "NativeLibraryUnavailable" => Some(StopReason::NativeLibraryUnavailable),
            "InstructionBudgetExceeded" => Some(StopReason::InstructionBudgetExceeded),
            "WallClockBudgetExceeded" => Some(StopReason::WallClockBudgetExceeded),
            "UnmappedPageBudgetExceeded" => Some(StopReason::UnmappedPageBudgetExceeded),
            "CallBudgetExceeded" => Some(StopReason::CallBudgetExceeded),
            "CallDepthExceeded" => Some(StopReason::CallDepthExceeded),
            "MemoryBudgetExceeded" => Some(StopReason::MemoryBudgetExceeded),
            "TraceBudgetExceeded" => Some(StopReason::TraceBudgetExceeded),
            "UnmappedMemory" => Some(StopReason::UnmappedMemory),
            "ProtectedMemory" => Some(StopReason::ProtectedMemory),
            "InvalidInstruction" => Some(StopReason::InvalidInstruction),
            "PltReturnStub" => Some(StopReason::PltReturnStub),
            "InterpreterUnsupported" => Some(StopReason::InterpreterUnsupported),
            "Cancelled" => Some(StopReason::Cancelled),
            "Fault" => Some(StopReason::Fault),
            _ => None,
        }
    }

    /// C# `StopReasonExtensions.IsSuccessful`：
    /// `reason is Returned or ReturnMarker`。
    pub fn is_successful(&self) -> bool {
        matches!(self, StopReason::Returned | StopReason::ReturnMarker)
    }

    /// C# `StopReasonExtensions.IsBudgetExceeded`：七种预算超支原因。
    pub fn is_budget_exceeded(&self) -> bool {
        matches!(
            self,
            StopReason::InstructionBudgetExceeded
                | StopReason::WallClockBudgetExceeded
                | StopReason::UnmappedPageBudgetExceeded
                | StopReason::CallBudgetExceeded
                | StopReason::CallDepthExceeded
                | StopReason::MemoryBudgetExceeded
                | StopReason::TraceBudgetExceeded
        )
    }
}

impl fmt::Display for StopReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// C# `public sealed record ProbeConfig`（init-only 属性逐一对应字段；
/// `WallClockBudget` 的 `TimeSpan` 映射为 `Duration`）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProbeConfig {
    pub instruction_budget: i32,
    pub wall_clock_budget: Duration,
    pub unmapped_page_budget: i32,
    pub call_budget: i32,
    pub call_depth_budget: i32,
    pub memory_budget_bytes: i64,
    pub trace_entry_budget: i32,
    pub stack_size_bytes: i32,
    pub allow_synthetic_zero_pages: bool,
}

impl ProbeConfig {
    /// C# `public static ProbeConfig Default { get; } = new();`。
    pub const DEFAULT: Self = Self {
        instruction_budget: 100_000,
        wall_clock_budget: Duration::from_millis(250),
        unmapped_page_budget: 0,
        call_budget: 256,
        call_depth_budget: 32,
        memory_budget_bytes: 32 * 1024 * 1024,
        trace_entry_budget: 250_000,
        stack_size_bytes: 1024 * 1024,
        allow_synthetic_zero_pages: false,
    };

    /// C# 位置参数顺序（九参全量构造面）。
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        instruction_budget: i32,
        wall_clock_budget: Duration,
        unmapped_page_budget: i32,
        call_budget: i32,
        call_depth_budget: i32,
        memory_budget_bytes: i64,
        trace_entry_budget: i32,
        stack_size_bytes: i32,
        allow_synthetic_zero_pages: bool,
    ) -> Self {
        Self {
            instruction_budget,
            wall_clock_budget,
            unmapped_page_budget,
            call_budget,
            call_depth_budget,
            memory_budget_bytes,
            trace_entry_budget,
            stack_size_bytes,
            allow_synthetic_zero_pages,
        }
    }

    /// C# `Validate()`：检查顺序与 C# 逐行一致；C# 的
    /// `ArgumentOutOfRangeException.ThrowIf*` 消息按 .NET 文案携带，
    /// 两处自定义中文消息原文保留。
    pub fn validate(&self) -> Result<(), String> {
        if self.instruction_budget <= 0 {
            return Err(less_than_or_equal_zero("InstructionBudget"));
        }
        if self.unmapped_page_budget < 0 {
            return Err(negative("UnmappedPageBudget"));
        }
        if self.call_budget <= 0 {
            return Err(less_than_or_equal_zero("CallBudget"));
        }
        if self.call_depth_budget <= 0 {
            return Err(less_than_or_equal_zero("CallDepthBudget"));
        }
        if self.memory_budget_bytes <= 0 {
            return Err(less_than_or_equal_zero("MemoryBudgetBytes"));
        }
        if self.trace_entry_budget <= 0 {
            return Err(less_than_or_equal_zero("TraceEntryBudget"));
        }
        if self.stack_size_bytes < 4096 {
            return Err(format!(
                "The value must be greater than or equal to 4096. (Parameter 'StackSizeBytes')"
            ));
        }
        if self.wall_clock_budget <= Duration::ZERO {
            return Err("墙钟预算必须大于零。".to_string());
        }
        if self.allow_synthetic_zero_pages && self.unmapped_page_budget == 0 {
            return Err("启用零填页时，未映射页预算必须大于零。".to_string());
        }
        Ok(())
    }
}

impl Default for ProbeConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// .NET `ArgumentOutOfRangeException.ThrowIfNegativeOrZero` 文案形态。
fn less_than_or_equal_zero(param: &str) -> String {
    format!("The value cannot be less than or equal to zero. (Parameter '{param}')")
}

/// .NET `ArgumentOutOfRangeException.ThrowIfNegative` 文案形态。
fn negative(param: &str) -> String {
    format!("The value cannot be negative. (Parameter '{param}')")
}

/// C# `public sealed record ProbeSegment(string Name, ulong Address,
/// byte[] Data, ProbeMemoryPermissions Permissions, ulong MemorySize = 0,
/// bool IsPlt = false)`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProbeSegment {
    pub name: String,
    pub address: u64,
    pub data: Vec<u8>,
    pub permissions: ProbeMemoryPermissions,
    pub memory_size: u64,
    pub is_plt: bool,
}

impl ProbeSegment {
    pub fn new(
        name: impl Into<String>,
        address: u64,
        data: Vec<u8>,
        permissions: ProbeMemoryPermissions,
        memory_size: u64,
        is_plt: bool,
    ) -> Self {
        Self {
            name: name.into(),
            address,
            data,
            permissions,
            memory_size,
            is_plt,
        }
    }

    /// C# 四参数构造点（`MemorySize = 0`、`IsPlt = false` 的默认值形态）。
    pub fn new4(
        name: impl Into<String>,
        address: u64,
        data: Vec<u8>,
        permissions: ProbeMemoryPermissions,
    ) -> Self {
        Self::new(name, address, data, permissions, 0, false)
    }

    /// C# `EffectiveSize => MemorySize == 0 ? checked((ulong)Data.Length) : MemorySize`。
    pub fn effective_size(&self) -> u64 {
        if self.memory_size == 0 {
            self.data.len() as u64
        } else {
            self.memory_size
        }
    }
}

/// C# `public sealed record SentinelSlot(string Name, ulong Address,
/// int Size, byte[] InitialData, bool Writable = true)`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SentinelSlot {
    pub name: String,
    pub address: u64,
    pub size: i32,
    pub initial_data: Vec<u8>,
    pub writable: bool,
}

impl SentinelSlot {
    pub fn new(
        name: impl Into<String>,
        address: u64,
        size: i32,
        initial_data: Vec<u8>,
        writable: bool,
    ) -> Self {
        Self {
            name: name.into(),
            address,
            size,
            initial_data,
            writable,
        }
    }

    /// C# 四参数构造点（`Writable = true` 的默认值形态）。
    pub fn new4(name: impl Into<String>, address: u64, size: i32, initial_data: Vec<u8>) -> Self {
        Self::new(name, address, size, initial_data, true)
    }

    /// C# `Contains(ulong value) =>
    /// value >= Address && value - Address < checked((ulong)Size)`。
    /// `Size` 为负时 C# 的 `checked` 转换抛溢出异常，此处对应 panic。
    pub fn contains(&self, value: u64) -> bool {
        let size = u64::try_from(self.size)
            .expect("SentinelSlot.Size 不能为负（C# checked((ulong)Size) 溢出）。");
        value >= self.address && value - self.address < size
    }
}

/// C# `public sealed record ProbeRegisterValue(string Name, ulong Value)`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProbeRegisterValue {
    pub name: String,
    pub value: u64,
}

impl ProbeRegisterValue {
    pub fn new(name: impl Into<String>, value: u64) -> Self {
        Self {
            name: name.into(),
            value,
        }
    }
}

/// C# `public sealed record ProbeRequest(ulong EntryAddress, TargetAbi Abi,
/// ProbeCase Case, ImmutableArray<ProbeSegment> Segments,
/// ImmutableArray<SentinelSlot> Sentinels,
/// ImmutableArray<ProbeRegisterValue> Registers, string ImageHash,
/// string ProfileHash, bool Arm32Thumb = false)`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProbeRequest {
    pub entry_address: u64,
    pub abi: TargetAbi,
    pub case: ProbeCase,
    pub segments: Vec<ProbeSegment>,
    pub sentinels: Vec<SentinelSlot>,
    pub registers: Vec<ProbeRegisterValue>,
    pub image_hash: String,
    pub profile_hash: String,
    pub arm32_thumb: bool,
}

impl ProbeRequest {
    pub fn new(
        entry_address: u64,
        abi: TargetAbi,
        case: ProbeCase,
        segments: Vec<ProbeSegment>,
        sentinels: Vec<SentinelSlot>,
        registers: Vec<ProbeRegisterValue>,
        image_hash: impl Into<String>,
        profile_hash: impl Into<String>,
        arm32_thumb: bool,
    ) -> Self {
        Self {
            entry_address,
            abi,
            case,
            segments,
            sentinels,
            registers,
            image_hash: image_hash.into(),
            profile_hash: profile_hash.into(),
            arm32_thumb,
        }
    }

    /// C# 八参数构造点（`Arm32Thumb = false` 的默认值形态）。
    #[allow(clippy::too_many_arguments)]
    pub fn new8(
        entry_address: u64,
        abi: TargetAbi,
        case: ProbeCase,
        segments: Vec<ProbeSegment>,
        sentinels: Vec<SentinelSlot>,
        registers: Vec<ProbeRegisterValue>,
        image_hash: impl Into<String>,
        profile_hash: impl Into<String>,
    ) -> Self {
        Self::new(
            entry_address,
            abi,
            case,
            segments,
            sentinels,
            registers,
            image_hash,
            profile_hash,
            false,
        )
    }

    /// C# `public static ProbeRequest Create(...)`：
    /// `sentinels`/`registers` 为 null 时落空数组，`arm32Thumb` 默认 false。
    #[allow(clippy::too_many_arguments)]
    pub fn create(
        entry_address: u64,
        abi: TargetAbi,
        case: ProbeCase,
        segments: Vec<ProbeSegment>,
        sentinels: Option<Vec<SentinelSlot>>,
        registers: Option<Vec<ProbeRegisterValue>>,
        image_hash: impl Into<String>,
        profile_hash: impl Into<String>,
        arm32_thumb: bool,
    ) -> Self {
        Self::new(
            entry_address,
            abi,
            case,
            segments,
            sentinels.unwrap_or_default(),
            registers.unwrap_or_default(),
            image_hash,
            profile_hash,
            arm32_thumb,
        )
    }
}

/// C# `public sealed record MemoryAccess(ulong InstructionAddress,
/// ulong Address, int Size, MemoryAccessKind Kind, ulong? Value = null,
/// string? ValueExpression = null)`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryAccess {
    pub instruction_address: u64,
    pub address: u64,
    pub size: i32,
    pub kind: MemoryAccessKind,
    pub value: Option<u64>,
    pub value_expression: Option<String>,
}

impl MemoryAccess {
    pub fn new(
        instruction_address: u64,
        address: u64,
        size: i32,
        kind: MemoryAccessKind,
        value: Option<u64>,
        value_expression: Option<String>,
    ) -> Self {
        Self {
            instruction_address,
            address,
            size,
            kind,
            value,
            value_expression,
        }
    }

    /// C# 四参数构造点（`Value = null`、`ValueExpression = null` 的默认值形态）。
    pub fn new4(instruction_address: u64, address: u64, size: i32, kind: MemoryAccessKind) -> Self {
        Self::new(instruction_address, address, size, kind, None, None)
    }
}

/// C# `public sealed record CallObservation(ulong InstructionAddress,
/// ulong Target, CallKind Kind, int Depth)`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CallObservation {
    pub instruction_address: u64,
    pub target: u64,
    pub kind: CallKind,
    pub depth: i32,
}

impl CallObservation {
    pub fn new(instruction_address: u64, target: u64, kind: CallKind, depth: i32) -> Self {
        Self {
            instruction_address,
            target,
            kind,
            depth,
        }
    }
}

/// C# `public sealed record RawTrace(ProbeCase Case,
/// ImmutableArray<ulong> ExecutedAddresses,
/// ImmutableArray<MemoryAccess> MemoryAccesses,
/// ImmutableArray<CallObservation> Calls, ulong? ReturnValue,
/// string? ReturnExpression, StopReason StopReason,
/// bool UsedSyntheticZeroPage, bool HitPltReturnStub, int InstructionCount,
/// long PeakMappedBytes, string? Diagnostic = null)`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawTrace {
    pub case: ProbeCase,
    pub executed_addresses: Vec<u64>,
    pub memory_accesses: Vec<MemoryAccess>,
    pub calls: Vec<CallObservation>,
    pub return_value: Option<u64>,
    pub return_expression: Option<String>,
    pub stop_reason: StopReason,
    pub used_synthetic_zero_page: bool,
    pub hit_plt_return_stub: bool,
    pub instruction_count: i32,
    pub peak_mapped_bytes: i64,
    pub diagnostic: Option<String>,
}

impl RawTrace {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        case: ProbeCase,
        executed_addresses: Vec<u64>,
        memory_accesses: Vec<MemoryAccess>,
        calls: Vec<CallObservation>,
        return_value: Option<u64>,
        return_expression: Option<String>,
        stop_reason: StopReason,
        used_synthetic_zero_page: bool,
        hit_plt_return_stub: bool,
        instruction_count: i32,
        peak_mapped_bytes: i64,
        diagnostic: Option<String>,
    ) -> Self {
        Self {
            case,
            executed_addresses,
            memory_accesses,
            calls,
            return_value,
            return_expression,
            stop_reason,
            used_synthetic_zero_page,
            hit_plt_return_stub,
            instruction_count,
            peak_mapped_bytes,
            diagnostic,
        }
    }

    /// C# `public static RawTrace Empty(ProbeCase probeCase,
    /// StopReason reason, string? diagnostic = null)`：空集合、
    /// `InstructionCount`/`PeakMappedBytes` 为 0，
    /// `HitPltReturnStub` 由 `reason == PltReturnStub` 派生。
    pub fn empty(case: ProbeCase, reason: StopReason, diagnostic: Option<String>) -> Self {
        Self::new(
            case,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            None,
            None,
            reason,
            false,
            reason == StopReason::PltReturnStub,
            0,
            0,
            diagnostic,
        )
    }
}

/// C# `public sealed record ProbeAvailability(bool IsAvailable, string? Reason)`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProbeAvailability {
    pub is_available: bool,
    pub reason: Option<String>,
}

impl ProbeAvailability {
    /// C# `public static ProbeAvailability Available { get; } = new(true, null);`。
    pub const AVAILABLE: Self = Self {
        is_available: true,
        reason: None,
    };

    pub fn new(is_available: bool, reason: Option<String>) -> Self {
        Self {
            is_available,
            reason,
        }
    }
}

/// C# `public interface IProbeExecutor` —— 见模块头 NOTE(port)：
/// async `ExecuteAsync` 落为同步 `execute`，`CancellationToken` 为
/// `khymics_core::model::CancellationToken`。
pub trait IProbeExecutor {
    /// C# `string Name { get; }`。
    fn name(&self) -> &str;

    /// C# `ProbeAvailability Availability { get; }`。
    fn availability(&self) -> ProbeAvailability;

    /// C# `ValueTask<RawTrace> ExecuteAsync(ProbeRequest request,
    /// ProbeConfig config, CancellationToken cancellationToken = default)`。
    fn execute(
        &self,
        request: &ProbeRequest,
        config: &ProbeConfig,
        cancellation_token: &CancellationToken,
    ) -> RawTrace;
}
