//! Port of `Khymics.Decompiler/Dynamic/BehaviorDigest.cs` (298 lines):
//! `NormalizedMemoryAccess` / `NormalizedCall` / `BehaviorDigest` records
//! and the static `BehaviorDigestBuilder` (`Build` / `ComputeConfigHash` /
//! `Verify` / `NormalizeAddress` / `NormalizeValue` / internal `Hash`).
//!
//! NOTE(port) — SHA-256 seam: C# uses `SHA256.HashData` directly and
//! `khymics-pipeline` declares no `sha2` dependency (and this port may not
//! add one), so — exactly as `cutover_gate.rs` did — hashing is routed
//! through [`crate::verification::cutover_gate::Sha256Provider`]: every
//! hashing entry point (`build`, `compute_config_hash`, `verify`, `hash`)
//! takes an extra `sha256: &dyn Sha256Provider` parameter, and production
//! wiring must supply the workspace-`sha2`-backed implementation (the honest
//! `UnavailableSha256` panics on use rather than producing a wrong digest).
//!
//! NOTE(port) — C# throw surfaces: `ArgumentNullException` has no Rust
//! analogue for owned references (callers pass non-null by construction);
//! `config.Validate()` failures and the probe-case mismatch
//! (`"请求与轨迹的探针类型不一致。"`) surface as `Err(String)` from
//! `build` / `compute_config_hash`.
//!
//! NOTE(port) — `ImmutableArray.IsDefault` checks in `Verify` have no Rust
//! analogue (`Vec` cannot distinguish default-uninitialized from empty);
//! the remaining whitespace checks are reproduced verbatim.
//!
//! NOTE(port) — C# interpolation formats: enums print their member name
//! (our `Display` impls), booleans print `True`/`False` (Rust prints
//! `true`/`false`, so every canonical-text boolean goes through
//! `csharp_bool`), hex formats are lowercase without padding
//! (`{value:x}`), and `TimeSpan.Ticks` is 100ns units
//! (`Duration::as_nanos() / 100`).
//!
//! `StringComparer.Ordinal` ordering (sentinels/segments by `Name` in
//! `NormalizeAddress` / `NormalizeCodeAddress`) maps to Rust `String`
//! ordering, which is ordinal by unicode scalar — equal to .NET ordinal
//! (UTF-16 code-unit order) for all BMP names.

use crate::verification::cutover_gate::Sha256Provider;

use super::probe_models::{
    CallKind, MemoryAccess, MemoryAccessKind, ProbeCase, ProbeConfig, ProbeRequest, RawTrace,
    StopReason,
};

/// C# `public sealed record NormalizedMemoryAccess(string Instruction,
/// string Location, int Size, string ValueExpression, MemoryAccessKind Kind)`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NormalizedMemoryAccess {
    pub instruction: String,
    pub location: String,
    pub size: i32,
    pub value_expression: String,
    pub kind: MemoryAccessKind,
}

impl NormalizedMemoryAccess {
    pub fn new(
        instruction: impl Into<String>,
        location: impl Into<String>,
        size: i32,
        value_expression: impl Into<String>,
        kind: MemoryAccessKind,
    ) -> Self {
        Self {
            instruction: instruction.into(),
            location: location.into(),
            size,
            value_expression: value_expression.into(),
            kind,
        }
    }
}

/// C# `public sealed record NormalizedCall(string Instruction,
/// string Target, CallKind Kind, int Depth)`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NormalizedCall {
    pub instruction: String,
    pub target: String,
    pub kind: CallKind,
    pub depth: i32,
}

impl NormalizedCall {
    pub fn new(
        instruction: impl Into<String>,
        target: impl Into<String>,
        kind: CallKind,
        depth: i32,
    ) -> Self {
        Self {
            instruction: instruction.into(),
            target: target.into(),
            kind,
            depth,
        }
    }
}

/// C# `public sealed record BehaviorDigest(ProbeCase Case,
/// string EntryPoint, ulong EntryAddress,
/// ImmutableArray<NormalizedMemoryAccess> Reads,
/// ImmutableArray<NormalizedMemoryAccess> Writes, string ReturnExpression,
/// ImmutableArray<NormalizedCall> DirectCalls,
/// ImmutableArray<NormalizedCall> IndirectCalls, string PathHash,
/// string ConfigHash, string ProfileHash, string ImageHash,
/// StopReason StopReason, bool UsedSyntheticZeroPage,
/// bool HitPltReturnStub, bool BudgetExceeded,
/// string StabilityFingerprint, string DigestHash)`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BehaviorDigest {
    pub case: ProbeCase,
    pub entry_point: String,
    pub entry_address: u64,
    pub reads: Vec<NormalizedMemoryAccess>,
    pub writes: Vec<NormalizedMemoryAccess>,
    pub return_expression: String,
    pub direct_calls: Vec<NormalizedCall>,
    pub indirect_calls: Vec<NormalizedCall>,
    pub path_hash: String,
    pub config_hash: String,
    pub profile_hash: String,
    pub image_hash: String,
    pub stop_reason: StopReason,
    pub used_synthetic_zero_page: bool,
    pub hit_plt_return_stub: bool,
    pub budget_exceeded: bool,
    pub stability_fingerprint: String,
    pub digest_hash: String,
}

impl BehaviorDigest {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        case: ProbeCase,
        entry_point: impl Into<String>,
        entry_address: u64,
        reads: Vec<NormalizedMemoryAccess>,
        writes: Vec<NormalizedMemoryAccess>,
        return_expression: impl Into<String>,
        direct_calls: Vec<NormalizedCall>,
        indirect_calls: Vec<NormalizedCall>,
        path_hash: impl Into<String>,
        config_hash: impl Into<String>,
        profile_hash: impl Into<String>,
        image_hash: impl Into<String>,
        stop_reason: StopReason,
        used_synthetic_zero_page: bool,
        hit_plt_return_stub: bool,
        budget_exceeded: bool,
        stability_fingerprint: impl Into<String>,
        digest_hash: impl Into<String>,
    ) -> Self {
        Self {
            case,
            entry_point: entry_point.into(),
            entry_address,
            reads,
            writes,
            return_expression: return_expression.into(),
            direct_calls,
            indirect_calls,
            path_hash: path_hash.into(),
            config_hash: config_hash.into(),
            profile_hash: profile_hash.into(),
            image_hash: image_hash.into(),
            stop_reason,
            used_synthetic_zero_page,
            hit_plt_return_stub,
            budget_exceeded,
            stability_fingerprint: stability_fingerprint.into(),
            digest_hash: digest_hash.into(),
        }
    }

    /// C# `IsPromotionEligible => StopReason.IsSuccessful()
    /// && !UsedSyntheticZeroPage && !HitPltReturnStub && !BudgetExceeded`。
    pub fn is_promotion_eligible(&self) -> bool {
        self.stop_reason.is_successful()
            && !self.used_synthetic_zero_page
            && !self.hit_plt_return_stub
            && !self.budget_exceeded
    }
}

/// C# `public static class BehaviorDigestBuilder`。
pub struct BehaviorDigestBuilder;

impl BehaviorDigestBuilder {
    /// C# `public const string Schema = "il2cpp-dynamic-digest/2";`。
    pub const SCHEMA: &'static str = "il2cpp-dynamic-digest/2";

    /// C# `Build(ProbeRequest request, ProbeConfig config, RawTrace trace)`。
    ///
    /// NOTE(port): extra `sha256` parameter — see the module-level SHA-256
    /// seam. The null-argument throws have no Rust analogue; the config
    /// validation and the case-mismatch throw surface as `Err(String)`.
    pub fn build(
        request: &ProbeRequest,
        config: &ProbeConfig,
        trace: &RawTrace,
        sha256: &dyn Sha256Provider,
    ) -> Result<BehaviorDigest, String> {
        config.validate()?;
        if request.case != trace.case {
            return Err("请求与轨迹的探针类型不一致。".to_string());
        }

        let accesses: Vec<NormalizedMemoryAccess> = trace
            .memory_accesses
            .iter()
            .map(|access| normalize_access(request, access))
            .collect();
        let calls: Vec<NormalizedCall> = trace
            .calls
            .iter()
            .map(|call| normalize_call(request, call))
            .collect();
        // C# re-derives each list by filtering the normalized arrays
        // (`Where`); the clones below preserve that partitioning and order.
        let reads: Vec<NormalizedMemoryAccess> = accesses
            .iter()
            .filter(|item| item.kind == MemoryAccessKind::Read)
            .cloned()
            .collect();
        let writes: Vec<NormalizedMemoryAccess> = accesses
            .into_iter()
            .filter(|item| item.kind == MemoryAccessKind::Write)
            .collect();
        let direct: Vec<NormalizedCall> = calls
            .iter()
            .filter(|item| item.kind == CallKind::Direct)
            .cloned()
            .collect();
        let indirect: Vec<NormalizedCall> = calls
            .into_iter()
            .filter(|item| item.kind == CallKind::Indirect)
            .collect();
        let result = match &trace.return_expression {
            Some(text) if !is_null_or_white_space(text) => text.clone(),
            _ => Self::normalize_value(request, trace.return_value),
        };
        let path_hash = Self::hash(
            &trace
                .executed_addresses
                .iter()
                .map(|value| normalize_code_address(request, *value))
                .collect::<Vec<String>>()
                .join("\n"),
            sha256,
        );
        let config_hash = Self::compute_config_hash(config, sha256)?;
        let profile_hash = normalize_hash(&request.profile_hash);
        let image_hash = normalize_hash(&request.image_hash);
        let entry_point = normalize_code_address(request, request.entry_address);
        let budget_exceeded = trace.stop_reason.is_budget_exceeded()
            || trace.instruction_count > config.instruction_budget
            || trace.peak_mapped_bytes > config.memory_budget_bytes;

        let stable_text = canonical_behavior(
            &reads,
            &writes,
            &result,
            &direct,
            &indirect,
            &path_hash,
            &config_hash,
            &profile_hash,
            &image_hash,
            &entry_point,
            request.entry_address,
            trace.stop_reason,
            trace.used_synthetic_zero_page,
            trace.hit_plt_return_stub,
            budget_exceeded,
        );
        let stability_fingerprint = Self::hash(&stable_text, sha256);
        let digest_hash = Self::hash(
            &format!("{}\ncase={}\n{}", Self::SCHEMA, request.case, stable_text),
            sha256,
        );
        Ok(BehaviorDigest::new(
            request.case,
            entry_point,
            request.entry_address,
            reads,
            writes,
            result,
            direct,
            indirect,
            path_hash,
            config_hash,
            profile_hash,
            image_hash,
            trace.stop_reason,
            trace.used_synthetic_zero_page,
            trace.hit_plt_return_stub,
            budget_exceeded,
            stability_fingerprint,
            digest_hash,
        ))
    }

    /// C# `ComputeConfigHash(ProbeConfig config)`。
    ///
    /// NOTE(port): extra `sha256` parameter — see the module-level seam;
    /// the `Validate()` throw surfaces as `Err(String)`.
    pub fn compute_config_hash(
        config: &ProbeConfig,
        sha256: &dyn Sha256Provider,
    ) -> Result<String, String> {
        config.validate()?;
        let ticks = (config.wall_clock_budget.as_nanos() / 100) as i64;
        let text = format!(
            "{}\nins={}\nwall={}\npages={}\ncalls={}\ndepth={}\nmem={}\ntrace={}\nstack={}\nzero={}",
            Self::SCHEMA,
            config.instruction_budget,
            ticks,
            config.unmapped_page_budget,
            config.call_budget,
            config.call_depth_budget,
            config.memory_budget_bytes,
            config.trace_entry_budget,
            config.stack_size_bytes,
            csharp_bool(config.allow_synthetic_zero_pages),
        );
        Ok(Self::hash(&text, sha256))
    }

    /// C# `Verify(BehaviorDigest digest)`。
    ///
    /// NOTE(port): the `IsDefault` array checks are dropped (no Rust
    /// analogue — see the module header); the whitespace checks and both
    /// ordinal hash comparisons are verbatim. Extra `sha256` parameter.
    pub fn verify(digest: &BehaviorDigest, sha256: &dyn Sha256Provider) -> bool {
        if is_null_or_white_space(&digest.entry_point)
            || is_null_or_white_space(&digest.return_expression)
            || is_null_or_white_space(&digest.path_hash)
            || is_null_or_white_space(&digest.config_hash)
            || is_null_or_white_space(&digest.profile_hash)
            || is_null_or_white_space(&digest.image_hash)
            || is_null_or_white_space(&digest.stability_fingerprint)
            || is_null_or_white_space(&digest.digest_hash)
        {
            return false;
        }

        let canonical = canonical_behavior(
            &digest.reads,
            &digest.writes,
            &digest.return_expression,
            &digest.direct_calls,
            &digest.indirect_calls,
            &digest.path_hash,
            &digest.config_hash,
            &digest.profile_hash,
            &digest.image_hash,
            &digest.entry_point,
            digest.entry_address,
            digest.stop_reason,
            digest.used_synthetic_zero_page,
            digest.hit_plt_return_stub,
            digest.budget_exceeded,
        );
        digest.stability_fingerprint == Self::hash(&canonical, sha256)
            && digest.digest_hash
                == Self::hash(
                    &format!("{}\ncase={}\n{}", Self::SCHEMA, digest.case, canonical),
                    sha256,
                )
    }

    /// C# `NormalizeAddress(ProbeRequest request, ulong value)`：先按名
    /// ordinal 排序的哨兵槽（命中返回 `slot:{name}+0x{offset:x}`），
    /// 否则 `abs:0x{value:x}`。
    pub fn normalize_address(request: &ProbeRequest, value: u64) -> String {
        let mut slots: Vec<&super::probe_models::SentinelSlot> = request.sentinels.iter().collect();
        slots.sort_by(|a, b| a.name.cmp(&b.name));
        for slot in slots {
            if slot.contains(value) {
                return format!("slot:{}+0x{:x}", slot.name, value - slot.address);
            }
        }
        format!("abs:0x{value:x}")
    }

    /// C# `NormalizeValue(ProbeRequest request, ulong? value)`：
    /// null → `void`；命中寄存器值 → `reg:{name-lower}`；命中哨兵 →
    /// 地址形态；否则 `const:0x{value:x}`。
    pub fn normalize_value(request: &ProbeRequest, value: Option<u64>) -> String {
        let Some(value) = value else {
            return "void".to_string();
        };
        for register in &request.registers {
            if register.value == value {
                return format!("reg:{}", register.name.to_lowercase());
            }
        }
        let address = Self::normalize_address(request, value);
        if address.starts_with("slot:") {
            address
        } else {
            format!("const:0x{value:x}")
        }
    }

    /// C# `internal static string Hash(string text)`：UTF-8 的 SHA-256
    /// 小写十六进制。
    ///
    /// NOTE(port): extra `sha256` parameter — see the module-level seam.
    pub fn hash(text: &str, sha256: &dyn Sha256Provider) -> String {
        let digest = sha256.sha256(text.as_bytes());
        let mut out = String::with_capacity(digest.len() * 2);
        for byte in digest {
            out.push_str(&format!("{byte:02x}"));
        }
        out
    }
}

/// C# 私有 `NormalizeAccess`。
fn normalize_access(request: &ProbeRequest, access: &MemoryAccess) -> NormalizedMemoryAccess {
    let value_expression = match &access.value_expression {
        Some(text) if !is_null_or_white_space(text) => text.clone(),
        _ => BehaviorDigestBuilder::normalize_value(request, access.value),
    };
    NormalizedMemoryAccess::new(
        normalize_code_address(request, access.instruction_address),
        BehaviorDigestBuilder::normalize_address(request, access.address),
        access.size,
        value_expression,
        access.kind,
    )
}

/// C# 私有 `NormalizeCall`。
fn normalize_call(
    request: &ProbeRequest,
    call: &super::probe_models::CallObservation,
) -> NormalizedCall {
    let target = if call.kind == CallKind::Direct {
        normalize_code_address(request, call.target)
    } else {
        BehaviorDigestBuilder::normalize_value(request, Some(call.target))
    };
    NormalizedCall::new(
        normalize_code_address(request, call.instruction_address),
        target,
        call.kind,
        call.depth,
    )
}

/// C# 私有 `NormalizeCodeAddress`：先按名 ordinal 排序的段（命中返回
/// `image:{name}+0x{offset:x}`），否则 `va:0x{value:x}`。
fn normalize_code_address(request: &ProbeRequest, value: u64) -> String {
    let mut segments: Vec<&super::probe_models::ProbeSegment> = request.segments.iter().collect();
    segments.sort_by(|a, b| a.name.cmp(&b.name));
    for segment in segments {
        let effective_size = segment.effective_size();
        if value >= segment.address && value - segment.address < effective_size {
            return format!("image:{}+0x{:x}", segment.name, value - segment.address);
        }
    }
    format!("va:0x{value:x}")
}

/// C# 私有 `CanonicalBehavior`。
#[allow(clippy::too_many_arguments)]
fn canonical_behavior(
    reads: &[NormalizedMemoryAccess],
    writes: &[NormalizedMemoryAccess],
    result: &str,
    direct: &[NormalizedCall],
    indirect: &[NormalizedCall],
    path_hash: &str,
    config_hash: &str,
    profile_hash: &str,
    image_hash: &str,
    entry_point: &str,
    entry_address: u64,
    reason: StopReason,
    used_zero_page: bool,
    hit_plt: bool,
    budget_exceeded: bool,
) -> String {
    fn access_text(values: &[NormalizedMemoryAccess]) -> String {
        values
            .iter()
            .map(|value| {
                format!(
                    "{}|{}|{}|{}|{}",
                    value.instruction,
                    value.location,
                    value.size,
                    value.value_expression,
                    value.kind
                )
            })
            .collect::<Vec<String>>()
            .join(";")
    }
    fn call_text(values: &[NormalizedCall]) -> String {
        values
            .iter()
            .map(|value| {
                format!(
                    "{}|{}|{}|{}",
                    value.instruction, value.target, value.kind, value.depth
                )
            })
            .collect::<Vec<String>>()
            .join(";")
    }

    format!(
        "reads={}\nwrites={}\nreturn={result}\ndirect={}\nindirect={}\npath={path_hash}\nconfig={config_hash}\nprofile={profile_hash}\nimage={image_hash}\nentry={entry_point}\nentry-va=0x{entry_address:x}\nstop={reason}\nzero={}\nplt={}\nbudget={}",
        access_text(reads),
        access_text(writes),
        call_text(direct),
        call_text(indirect),
        csharp_bool(used_zero_page),
        csharp_bool(hit_plt),
        csharp_bool(budget_exceeded),
    )
}

/// C# 私有 `NormalizeHash`：空白 → `none`，否则 trim + 小写不变量。
fn normalize_hash(value: &str) -> String {
    if is_null_or_white_space(value) {
        "none".to_string()
    } else {
        value.trim().to_lowercase()
    }
}

/// C# `string.IsNullOrWhiteSpace`（Rust `char::is_whitespace` 与 .NET
/// 空白集在探针哈希面等价）。
pub(crate) fn is_null_or_white_space(value: &str) -> bool {
    value.chars().all(|c| c.is_whitespace())
}

/// C# 插值中的 `bool` 形态：`True` / `False`。
pub(crate) fn csharp_bool(value: bool) -> &'static str {
    if value { "True" } else { "False" }
}
