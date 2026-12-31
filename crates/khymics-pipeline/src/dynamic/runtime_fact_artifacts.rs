//! Port of `Khymics.Decompiler/Dynamic/RuntimeFactArtifacts.cs` (73 lines).
//!
//! NOTE(port) — JSON seam: C# deserializes with `JsonSerializerOptions
//! { PropertyNameCaseInsensitive = true, Converters = { JsonStringEnumConverter } }`.
//! `khymics-pipeline` declares no `serde` (derive) dependency and this port
//! may not add one, so parsing runs over `serde_json::Value` with
//! case-insensitive property lookup (matching keys `eq_ignore_ascii_case`)
//! and exact PascalCase enum names for the string-enum converter values —
//! the same manual-Value approach as `verification::benchmark_artifacts`.
//! Differences from .NET that remain (only observable on malformed files,
//! never on C#-sealed round-trips): a non-array top level and other shape
//! errors surface as `Err(String)` field messages instead of
//! `JsonException`, and per-item validation is interleaved with parsing
//! instead of running after a whole-array deserialize.
//!
//! Sibling faces are the landed Dynamic ports, called at their landed
//! signatures: `crate::dynamic::fact_promoter::{FactPromoter,
//! LayoutAcceptance, RuntimeFact, SourceRuleMatch}` —
//! `SourceRuleMatch::new(rule_id, semantic_id, is_explicit, matched)`,
//! `LayoutAcceptance::new(profile_hash, accepted, note)`,
//! `FactPromotionResult { fact, candidate }`, `FactPromoter::new()` and
//! `promote(&self, Option<&SourceRuleMatch>, Option<&LayoutAcceptance>,
//! &[BehaviorDigest], sha256: &dyn Sha256Provider) -> FactPromotionResult`;
//! `RuntimeCandidateReason` variants keep C# PascalCase names (`{:?}`
//! prints the C# enum name in the promotion-failure message).
//! `crate::dynamic::behavior_digest::{BehaviorDigest, NormalizedCall,
//! NormalizedMemoryAccess}` positional `new(...)` in C# record order
//! (18/5/4 arguments), and `crate::dynamic::probe_models::{CallKind,
//! MemoryAccessKind, ProbeCase, StopReason}` `from_name` parsers.

use std::path::Path;

use serde_json::Value;

use crate::dynamic::behavior_digest::{BehaviorDigest, NormalizedCall, NormalizedMemoryAccess};
use crate::dynamic::fact_promoter::{FactPromoter, LayoutAcceptance, RuntimeFact, SourceRuleMatch};
use crate::dynamic::probe_models::{CallKind, MemoryAccessKind, ProbeCase, StopReason};
use crate::verification::cutover_gate::Sha256Provider;

/// C# `public sealed record RuntimeFactEvidence(SourceRuleMatch SourceRule,
/// LayoutAcceptance Layout, ImmutableArray<BehaviorDigest> Digests)`.
///
/// Auditable input to fact promotion. A serialized RuntimeFact is not accepted
/// directly because promotion must be replayed from its source/layout claims and
/// four content-sealed behavior digests.
#[derive(Clone, Debug)]
pub struct RuntimeFactEvidence {
    pub source_rule: SourceRuleMatch,
    pub layout: LayoutAcceptance,
    pub digests: Vec<BehaviorDigest>,
}

impl RuntimeFactEvidence {
    pub fn new(
        source_rule: SourceRuleMatch,
        layout: LayoutAcceptance,
        digests: Vec<BehaviorDigest>,
    ) -> Self {
        Self {
            source_rule,
            layout,
            digests,
        }
    }
}

/// C# `public static class RuntimeFactArtifacts`.
pub struct RuntimeFactArtifacts;

impl RuntimeFactArtifacts {
    /// C# `Read(string path)`: `ArgumentException.ThrowIfNullOrWhiteSpace`
    /// on the path, `InvalidDataException("运行时事实证据文件为空。")` on a
    /// JSON `null` document, and
    /// `InvalidDataException("运行时事实证据缺少必需字段。")` when any item
    /// is null, lacks source rule / layout / digests, or has a blank rule
    /// id, semantic id, or profile hash.
    ///
    /// NOTE(port): see the module-head JSON seam note.
    pub fn read(path: &Path) -> Result<Vec<RuntimeFactEvidence>, String> {
        if path.to_string_lossy().trim().is_empty() {
            return Err(
                "The value cannot be an empty string or composed entirely of whitespace. (Parameter 'path')"
                    .to_string(),
            );
        }
        let text = std::fs::read_to_string(path).map_err(|error| error.to_string())?;
        let document: Value = serde_json::from_str(&text).map_err(|error| error.to_string())?;
        if document.is_null() {
            return Err("运行时事实证据文件为空。".to_string());
        }
        let items = document
            .as_array()
            .ok_or_else(|| "运行时事实证据必须是 JSON 数组。".to_string())?;
        let mut evidence = Vec::with_capacity(items.len());
        for item in items {
            evidence.push(parse_evidence(item)?);
        }
        Ok(evidence)
    }

    /// C# `Promote(IEnumerable<RuntimeFactEvidence> evidence)`: every item
    /// must promote through a fresh `FactPromoter`, otherwise
    /// `InvalidDataException` names the rule and the candidate reason/note;
    /// facts come back ordered by `EntryAddress`, then `RuleId` ordinal.
    ///
    /// NOTE(port): extra `sha256` parameter forwarded to
    /// `FactPromoter::promote` per the shared SHA-256 seam.
    pub fn promote(
        evidence: &[RuntimeFactEvidence],
        sha256: &dyn Sha256Provider,
    ) -> Result<Vec<RuntimeFact>, String> {
        let promoter = FactPromoter::new();
        let mut facts: Vec<RuntimeFact> = Vec::new();
        for item in evidence {
            let result = promoter.promote(
                Some(&item.source_rule),
                Some(&item.layout),
                &item.digests,
                sha256,
            );
            match result.fact {
                Some(fact) => facts.push(fact),
                None => {
                    // C# `$"{result.Candidate?.Reason}: {result.Candidate?.Note}"`:
                    // a null candidate contributes empty reason and note.
                    let (reason, note) = match &result.candidate {
                        Some(candidate) => {
                            (format!("{:?}", candidate.reason), candidate.note.clone())
                        }
                        None => (String::new(), String::new()),
                    };
                    return Err(format!(
                        "运行时规则 {} 未能升格：{}: {}",
                        item.source_rule.rule_id, reason, note
                    ));
                }
            }
        }
        facts.sort_by(|left, right| {
            left.entry_address
                .cmp(&right.entry_address)
                .then_with(|| left.rule_id.cmp(&right.rule_id))
        });
        Ok(facts)
    }
}

const MISSING_FIELDS: &str = "运行时事实证据缺少必需字段。";

fn parse_evidence(value: &Value) -> Result<RuntimeFactEvidence, String> {
    // C# `item is null || item.SourceRule is null || item.Layout is null
    // || item.Digests.IsDefault` — all fold into the missing-fields error.
    if value.is_null() || value.as_object().is_none() {
        return Err(MISSING_FIELDS.to_string());
    }
    let source_raw = prop(value, "sourceRule").filter(|raw| !raw.is_null());
    let layout_raw = prop(value, "layout").filter(|raw| !raw.is_null());
    let digests_raw = prop(value, "digests").filter(|raw| !raw.is_null());
    let (Some(source_raw), Some(layout_raw), Some(digests_raw)) =
        (source_raw, layout_raw, digests_raw)
    else {
        return Err(MISSING_FIELDS.to_string());
    };

    let source_rule = SourceRuleMatch::new(
        req_str(source_raw, "ruleId")?,
        req_str(source_raw, "semanticId")?,
        req_bool(source_raw, "isExplicit")?,
        req_bool(source_raw, "matched")?,
    );
    let layout = LayoutAcceptance::new(
        req_str(layout_raw, "profileHash")?,
        req_bool(layout_raw, "accepted")?,
        req_str(layout_raw, "note")?,
    );
    let digest_items = digests_raw
        .as_array()
        .ok_or_else(|| "字段 digests 不是数组。".to_string())?;
    let mut digests = Vec::with_capacity(digest_items.len());
    for item in digest_items {
        digests.push(parse_behavior_digest(item)?);
    }
    if source_rule.rule_id.trim().is_empty()
        || source_rule.semantic_id.trim().is_empty()
        || layout.profile_hash.trim().is_empty()
    {
        return Err(MISSING_FIELDS.to_string());
    }
    Ok(RuntimeFactEvidence::new(source_rule, layout, digests))
}

fn parse_behavior_digest(value: &Value) -> Result<BehaviorDigest, String> {
    let case = parse_probe_case(&req_str(value, "case")?)?;
    let reads = parse_accesses(value, "reads")?;
    let writes = parse_accesses(value, "writes")?;
    let direct_calls = parse_calls(value, "directCalls")?;
    let indirect_calls = parse_calls(value, "indirectCalls")?;
    let stop_reason = parse_stop_reason(&req_str(value, "stopReason")?)?;
    Ok(BehaviorDigest::new(
        case,
        req_str(value, "entryPoint")?,
        req_u64(value, "entryAddress")?,
        reads,
        writes,
        req_str(value, "returnExpression")?,
        direct_calls,
        indirect_calls,
        req_str(value, "pathHash")?,
        req_str(value, "configHash")?,
        req_str(value, "profileHash")?,
        req_str(value, "imageHash")?,
        stop_reason,
        req_bool(value, "usedSyntheticZeroPage")?,
        req_bool(value, "hitPltReturnStub")?,
        req_bool(value, "budgetExceeded")?,
        req_str(value, "stabilityFingerprint")?,
        req_str(value, "digestHash")?,
    ))
}

fn parse_accesses(value: &Value, name: &str) -> Result<Vec<NormalizedMemoryAccess>, String> {
    let items = req_array(value, name)?;
    let mut accesses = Vec::with_capacity(items.len());
    for item in items {
        accesses.push(NormalizedMemoryAccess::new(
            req_str(item, "instruction")?,
            req_str(item, "location")?,
            req_i32(item, "size")?,
            req_str(item, "valueExpression")?,
            parse_memory_access_kind(&req_str(item, "kind")?)?,
        ));
    }
    Ok(accesses)
}

fn parse_calls(value: &Value, name: &str) -> Result<Vec<NormalizedCall>, String> {
    let items = req_array(value, name)?;
    let mut calls = Vec::with_capacity(items.len());
    for item in items {
        calls.push(NormalizedCall::new(
            req_str(item, "instruction")?,
            req_str(item, "target")?,
            parse_call_kind(&req_str(item, "kind")?)?,
            req_i32(item, "depth")?,
        ));
    }
    Ok(calls)
}

fn parse_probe_case(text: &str) -> Result<ProbeCase, String> {
    ProbeCase::from_name(text).ok_or_else(|| format!("字段 case 不是已知的 ProbeCase：{text}"))
}

fn parse_memory_access_kind(text: &str) -> Result<MemoryAccessKind, String> {
    MemoryAccessKind::from_name(text)
        .ok_or_else(|| format!("字段 kind 不是已知的 MemoryAccessKind：{text}"))
}

fn parse_call_kind(text: &str) -> Result<CallKind, String> {
    CallKind::from_name(text).ok_or_else(|| format!("字段 kind 不是已知的 CallKind：{text}"))
}

fn parse_stop_reason(text: &str) -> Result<StopReason, String> {
    StopReason::from_name(text)
        .ok_or_else(|| format!("字段 stopReason 不是已知的 StopReason：{text}"))
}

/// Case-insensitive property lookup (`PropertyNameCaseInsensitive = true`).
fn prop<'a>(value: &'a Value, name: &str) -> Option<&'a Value> {
    value
        .as_object()?
        .iter()
        .find(|(key, _)| key.eq_ignore_ascii_case(name))
        .map(|(_, entry)| entry)
}

fn req<'a>(value: &'a Value, name: &str) -> Result<&'a Value, String> {
    match prop(value, name) {
        Some(entry) if !entry.is_null() => Ok(entry),
        _ => Err(format!("缺少字段 {name}。")),
    }
}

fn req_str(value: &Value, name: &str) -> Result<String, String> {
    req(value, name)?
        .as_str()
        .map(str::to_owned)
        .ok_or_else(|| format!("字段 {name} 不是字符串。"))
}

fn req_bool(value: &Value, name: &str) -> Result<bool, String> {
    req(value, name)?
        .as_bool()
        .ok_or_else(|| format!("字段 {name} 不是布尔值。"))
}

fn req_i32(value: &Value, name: &str) -> Result<i32, String> {
    let raw = req(value, name)?;
    let number = raw
        .as_i64()
        .or_else(|| raw.as_u64().and_then(|u| i64::try_from(u).ok()))
        .ok_or_else(|| format!("字段 {name} 不是整数。"))?;
    i32::try_from(number).map_err(|_| format!("字段 {name} 超出 i32 范围。"))
}

fn req_u64(value: &Value, name: &str) -> Result<u64, String> {
    let raw = req(value, name)?;
    raw.as_u64()
        .or_else(|| raw.as_i64().and_then(|n| u64::try_from(n).ok()))
        .ok_or_else(|| format!("字段 {name} 不是非负整数。"))
}

fn req_array<'a>(value: &'a Value, name: &str) -> Result<&'a Vec<Value>, String> {
    req(value, name)?
        .as_array()
        .ok_or_else(|| format!("字段 {name} 不是数组。"))
}
