//! Port of `Khymics.Decompiler/Dynamic/FactPromoter.cs` (214 lines):
//! 四类探针（Z/L/B/H）摘要的升格门——源码规则、布局验收、摘要哈希、
//! 安全性、上下文一致性、稳定性逐项检查，全过才升格为 `RuntimeFact`，
//! 任一不满足则保留为 `RuntimeCandidate` 并给出原因与中文说明。
//!
//! NOTE(port) — SHA-256 缝（与 `behavior_digest` 同约定）：C# 直接使用
//! `SHA256.HashData`，本 crate 无 `sha2` 依赖，故
//! [`BehaviorDigestBuilder::verify`] 与 [`BehaviorDigestBuilder::hash`]
//! 均需 `&dyn Sha256Provider`，[`FactPromoter::promote`] 尾随同参数输入
//! （`crate::verification::cutover_gate::Sha256Provider`）。
//! lead 接线提示：兄弟文件 `probe_campaign_runner` 假定三参数
//! `promote(source_rule, layout, &digests)`，其调用点（`run` 内）需在
//! `ProbeCampaignRunner` 上增持 provider 并透传本参数。
//!
//! NOTE(port) — `IEnumerable<BehaviorDigest>` 落为 `&[BehaviorDigest]`；
//! `OrderBy(item => item.Case)` 取 C# 枚举声明序（Z/L/B/H）本地秩函数
//! （兄弟 `probe_models::ProbeCase` 未派生 `Ord`），稳定排序与 LINQ 一致。
//! `ArgumentNullException.ThrowIfNull(observations)` 在切片参数下无对应形态。
//! `StopReason` 的插值经已落盘的 `Display`（成员名形态），与 C# 一致。

use crate::dynamic::behavior_digest::{BehaviorDigest, BehaviorDigestBuilder};
use crate::dynamic::probe_models::ProbeCase;
use crate::verification::cutover_gate::Sha256Provider;

/// C# 四个必需探针用例（声明序）。
const REQUIRED_CASES: [ProbeCase; 4] = [ProbeCase::Z, ProbeCase::L, ProbeCase::B, ProbeCase::H];

/// C# `public sealed record SourceRuleMatch(string RuleId, string SemanticId,
/// bool IsExplicit, bool Matched)`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceRuleMatch {
    pub rule_id: String,
    pub semantic_id: String,
    pub is_explicit: bool,
    pub matched: bool,
}

impl SourceRuleMatch {
    pub fn new(
        rule_id: impl Into<String>,
        semantic_id: impl Into<String>,
        is_explicit: bool,
        matched: bool,
    ) -> Self {
        Self {
            rule_id: rule_id.into(),
            semantic_id: semantic_id.into(),
            is_explicit,
            matched,
        }
    }
}

/// C# `public sealed record LayoutAcceptance(string ProfileHash, bool Accepted,
/// string Note)`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayoutAcceptance {
    pub profile_hash: String,
    pub accepted: bool,
    pub note: String,
}

impl LayoutAcceptance {
    pub fn new(profile_hash: impl Into<String>, accepted: bool, note: impl Into<String>) -> Self {
        Self {
            profile_hash: profile_hash.into(),
            accepted,
            note: note.into(),
        }
    }
}

/// C# `public enum RuntimeCandidateReason`（变体名保持 PascalCase，
/// 与 C# 插值/`{:?}` 文案一致）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RuntimeCandidateReason {
    SourceRuleMissing,
    SourceRuleRejected,
    LayoutRejected,
    ProfileMismatch,
    MissingProbeCases,
    UnstableAcrossProbes,
    UnsafeObservation,
    ConflictingContext,
}

/// C# `public sealed record RuntimeCandidate(string RuleId, string SemanticId,
/// RuntimeCandidateReason Reason, string Note,
/// ImmutableArray<BehaviorDigest> Digests)`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuntimeCandidate {
    pub rule_id: String,
    pub semantic_id: String,
    pub reason: RuntimeCandidateReason,
    pub note: String,
    pub digests: Vec<BehaviorDigest>,
}

impl RuntimeCandidate {
    pub fn new(
        rule_id: impl Into<String>,
        semantic_id: impl Into<String>,
        reason: RuntimeCandidateReason,
        note: impl Into<String>,
        digests: Vec<BehaviorDigest>,
    ) -> Self {
        Self {
            rule_id: rule_id.into(),
            semantic_id: semantic_id.into(),
            reason,
            note: note.into(),
            digests,
        }
    }
}

/// C# `public sealed record RuntimeFact(string RuleId, string SemanticId,
/// string EntryPoint, ulong EntryAddress, string ImageHash,
/// string ProfileHash, string ConfigHash, string StabilityFingerprint,
/// ImmutableArray<BehaviorDigest> Digests)`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuntimeFact {
    pub rule_id: String,
    pub semantic_id: String,
    pub entry_point: String,
    pub entry_address: u64,
    pub image_hash: String,
    pub profile_hash: String,
    pub config_hash: String,
    pub stability_fingerprint: String,
    pub digests: Vec<BehaviorDigest>,
}

impl RuntimeFact {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        rule_id: impl Into<String>,
        semantic_id: impl Into<String>,
        entry_point: impl Into<String>,
        entry_address: u64,
        image_hash: impl Into<String>,
        profile_hash: impl Into<String>,
        config_hash: impl Into<String>,
        stability_fingerprint: impl Into<String>,
        digests: Vec<BehaviorDigest>,
    ) -> Self {
        Self {
            rule_id: rule_id.into(),
            semantic_id: semantic_id.into(),
            entry_point: entry_point.into(),
            entry_address,
            image_hash: image_hash.into(),
            profile_hash: profile_hash.into(),
            config_hash: config_hash.into(),
            stability_fingerprint: stability_fingerprint.into(),
            digests,
        }
    }
}

/// C# `public sealed record FactPromotionResult(RuntimeFact? Fact,
/// RuntimeCandidate? Candidate)`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FactPromotionResult {
    pub fact: Option<RuntimeFact>,
    pub candidate: Option<RuntimeCandidate>,
}

impl FactPromotionResult {
    pub fn new(fact: Option<RuntimeFact>, candidate: Option<RuntimeCandidate>) -> Self {
        Self { fact, candidate }
    }

    /// C# `public bool IsFact => Fact is not null;`。
    pub fn is_fact(&self) -> bool {
        self.fact.is_some()
    }
}

/// C# `public sealed class FactPromoter`（无状态）。
pub struct FactPromoter;

impl FactPromoter {
    /// C# 隐式无参构造（`new FactPromoter()`）。
    pub fn new() -> Self {
        Self
    }

    /// C# `public FactPromotionResult Promote(SourceRuleMatch? sourceRule,
    /// LayoutAcceptance? layout, IEnumerable<BehaviorDigest> observations)`。
    ///
    /// NOTE(port): 尾随 `sha256` 参数为本 crate 的哈希接缝（见模块头）。
    pub fn promote(
        &self,
        source_rule: Option<&SourceRuleMatch>,
        layout: Option<&LayoutAcceptance>,
        observations: &[BehaviorDigest],
        sha256: &dyn Sha256Provider,
    ) -> FactPromotionResult {
        let mut digests: Vec<BehaviorDigest> = observations.to_vec();
        digests.sort_by_key(|digest| probe_case_order(digest.case));
        let rule_id = source_rule
            .map(|rule| rule.rule_id.clone())
            .unwrap_or_else(|| "missing".to_string());
        let semantic_id = source_rule
            .map(|rule| rule.semantic_id.clone())
            .unwrap_or_else(|| "unknown".to_string());

        if source_rule.is_none()
            || !source_rule.is_some_and(|rule| rule.is_explicit)
            || source_rule.is_some_and(|rule| is_null_or_white_space(&rule.rule_id))
            || source_rule.is_some_and(|rule| is_null_or_white_space(&rule.semantic_id))
        {
            return reject(
                &rule_id,
                &semantic_id,
                RuntimeCandidateReason::SourceRuleMissing,
                "没有显式源码规则，动态结果只能保留为候选。",
                digests,
            );
        }
        let source_rule = source_rule.unwrap();

        if !source_rule.matched {
            return reject(
                &rule_id,
                &semantic_id,
                RuntimeCandidateReason::SourceRuleRejected,
                "目标行为未满足源码规则的全部前置条件。",
                digests,
            );
        }

        if layout.is_none()
            || !layout.is_some_and(|item| item.accepted)
            || layout.is_some_and(|item| is_null_or_white_space(&item.profile_hash))
        {
            let note = layout
                .map(|item| item.note.clone())
                .unwrap_or_else(|| "缺少目标布局验收。".to_string());
            return reject(
                &rule_id,
                &semantic_id,
                RuntimeCandidateReason::LayoutRejected,
                &note,
                digests,
            );
        }
        let layout = layout.unwrap();

        if digests
            .iter()
            .any(|item| !BehaviorDigestBuilder::verify(item, sha256))
        {
            return reject(
                &rule_id,
                &semantic_id,
                RuntimeCandidateReason::ConflictingContext,
                "摘要哈希校验失败，不能作为运行时事实。",
                digests,
            );
        }

        if let Some(unsafe_digest) = digests.iter().find(|item| !item.is_promotion_eligible()) {
            let note = if unsafe_digest.hit_plt_return_stub {
                "观测经过 PLT ret 桩，不得升格。".to_string()
            } else if unsafe_digest.used_synthetic_zero_page {
                "观测依赖零填未映射页，不得升格。".to_string()
            } else if unsafe_digest.budget_exceeded {
                "观测因安全预算截断，不得升格。".to_string()
            } else {
                format!("观测未正常返回：{}。", unsafe_digest.stop_reason)
            };
            return reject(
                &rule_id,
                &semantic_id,
                RuntimeCandidateReason::UnsafeObservation,
                &note,
                digests,
            );
        }

        if !has_exactly_required_cases(&digests) {
            return reject(
                &rule_id,
                &semantic_id,
                RuntimeCandidateReason::MissingProbeCases,
                "必须各有一个 Z/L/B/H 探针且全部正常完成。",
                digests,
            );
        }

        let first = &digests[0];
        if first.image_hash == "none"
            || first.profile_hash == "none"
            || digests.iter().any(|item| {
                item.image_hash != first.image_hash
                    || item.config_hash != first.config_hash
                    || item.profile_hash != first.profile_hash
                    || item.entry_point != first.entry_point
                    || item.entry_address != first.entry_address
            })
        {
            return reject(
                &rule_id,
                &semantic_id,
                RuntimeCandidateReason::ConflictingContext,
                "探针使用的镜像、配置或 profile 不一致。",
                digests,
            );
        }

        let accepted_profile = normalize_hash(&layout.profile_hash);
        if first.profile_hash != accepted_profile {
            return reject(
                &rule_id,
                &semantic_id,
                RuntimeCandidateReason::ProfileMismatch,
                "摘要 profile 哈希与布局验收对象不一致。",
                digests,
            );
        }

        if digests
            .iter()
            .any(|item| item.stability_fingerprint != first.stability_fingerprint)
        {
            return reject(
                &rule_id,
                &semantic_id,
                RuntimeCandidateReason::UnstableAcrossProbes,
                "不同探针用例（Z/L/B/H）的行为稳定性指纹不一致，不得升格为运行时事实。",
                digests,
            );
        }

        let joined: Vec<String> = digests
            .iter()
            .map(|item| format!("{}:{}", item.case, item.stability_fingerprint))
            .collect();
        let corpus_fingerprint = BehaviorDigestBuilder::hash(&joined.join("\n"), sha256);
        FactPromotionResult::new(
            Some(RuntimeFact::new(
                rule_id,
                semantic_id,
                first.entry_point.clone(),
                first.entry_address,
                first.image_hash.clone(),
                first.profile_hash.clone(),
                first.config_hash.clone(),
                corpus_fingerprint,
                digests,
            )),
            None,
        )
    }
}

impl Default for FactPromoter {
    fn default() -> Self {
        Self::new()
    }
}

/// C# `OrderBy(item => item.Case)`：枚举声明序 Z/L/B/H 的本地秩。
fn probe_case_order(case: ProbeCase) -> u8 {
    match case {
        ProbeCase::Z => 0,
        ProbeCase::L => 1,
        ProbeCase::B => 2,
        ProbeCase::H => 3,
    }
}

/// C# `string.IsNullOrWhiteSpace`（`String` 无 null 形态，只判空白）。
fn is_null_or_white_space(value: &str) -> bool {
    value.trim().is_empty()
}

/// C# `HasExactlyRequiredCases`：恰四个用例且各出现一次。
fn has_exactly_required_cases(digests: &[BehaviorDigest]) -> bool {
    digests.len() == REQUIRED_CASES.len()
        && REQUIRED_CASES
            .iter()
            .all(|required| digests.iter().filter(|item| item.case == *required).count() == 1)
}

/// C# 私有 `Reject` 助手。
fn reject(
    rule_id: &str,
    semantic_id: &str,
    reason: RuntimeCandidateReason,
    note: &str,
    digests: Vec<BehaviorDigest>,
) -> FactPromotionResult {
    FactPromotionResult::new(
        None,
        Some(RuntimeCandidate::new(
            rule_id.to_string(),
            semantic_id.to_string(),
            reason,
            note.to_string(),
            digests,
        )),
    )
}

/// C# `NormalizeHash`：空白落 `"none"`，否则去空白转小写。
fn normalize_hash(value: &str) -> String {
    if is_null_or_white_space(value) {
        "none".to_string()
    } else {
        value.trim().to_lowercase()
    }
}
