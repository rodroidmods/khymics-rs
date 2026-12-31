//! Port of `Khymics.Decompiler/Verification/CutoverGate.cs` (622 lines).
//!
//! The C# class is pure decision logic over the VerificationModels records;
//! it compiles/runs nothing. This port reproduces every check, every
//! Chinese diagnostic string, and every threshold exactly, and follows the
//! C# ordering line-for-line:
//! - `Evaluate`: per-method self-consistency/silent-loss checks first, then
//!   coverage vs baseline (map iteration order), then recall vs baseline,
//!   then the "no net improvement" failure.
//! - `EvaluateLayered`: starts from `Evaluate`'s failures/improvements, then
//!   schema/fingerprint/corpus checks, per-game ordered (`Ordinal`) checks
//!   for profiles/metadata/arm/semantics/emission, equivalence block, and
//!   the source-improvement tail check; both lists are de-duplicated with
//!   `Distinct(Ordinal)` (first occurrence wins) at the return.
//! - `FrozenBaseline` returns the frozen cohort verbatim (3545/3200 methods,
//!   gaps, fingerprints, and the two-colon identity-string comment).
//!
//! Data homes: all record types come from this crate's `verification_models`
//! (the sibling port of `VerificationModels.cs`); JSON serialization of
//! `CutoverManifest`/`LayeredBenchmarkResult` belongs to the sibling
//! `benchmark_artifacts` port and is not duplicated here.
//!
//! NOTE(port) — SHA-256 seam: `MethodIdentityFingerprint` hashes, for each
//! method id (ordinal-sorted), the little-endian `int32` byte length followed
//! by the UTF-8 bytes, with `IncrementalHash` SHA-256, returning the
//! lowercase hex. `khymics-pipeline` currently declares no `sha2`
//! dependency and may not gain one from this port, so the hashing is routed
//! through the [`Sha256Provider`] trait: production wiring must supply an
//! implementation backed by the workspace `sha2` crate (the exact surface
//! needed is `sha256_hex_incremental(chunks: &[(len, bytes)] …)` reduced to
//! `fn sha256(&[u8]) -> [u8; 32]` over the concatenated framing — see the
//! trait docs). The default [`UnavailableSha256`] panics honestly rather
//! than silently producing a wrong fingerprint; when the lead adds
//! `sha2.workspace = true` to `crates/khymics-pipeline/Cargo.toml`, the
//! one-line `Sha256Provider::sha2()` constructor in this file becomes the
//! default and [`CutoverGate::frozen_baseline`] /
//! [`CutoverGate::evaluate_layered`] need no signature change.
//!
//! Percent formatting: C# `{value:P1}` renders a ratio (0..1) as a
//! one-decimal percentage with a trailing `%`. C# uses the current culture's
//! decimal separator; the benchmark runs invariantly (en-US/invariant), and
//! the gate's thresholds are the constants `90.0%`/`80.0%`, so the
//! invariant-culture form (`12.3%`, half-to-even on the exact binary value —
//! matching Rust's `{:.1}`) is byte-identical to the C# output for every
//! value this gate formats (ratios of small integers and the threshold
//! constants). Only diagnostic text is affected, never the decision.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::verification::verification_models::{
    CoverageMetrics, CutoverBaseline, CutoverDecision, CutoverManifest, LayeredBenchmarkResult,
    MethodVerificationMetrics, SourceRecallMetrics,
};

/// C# `IncrementalHash` SHA-256 seam — see the module-level NOTE(port).
///
/// The single method is the whole surface the sidecar-free Rust side needs:
/// given the already-framed byte stream (each chunk is `int32 LE length` +
/// payload, exactly as `MethodIdentityFingerprint` appends), return the
/// 32-byte digest. Implementations must be byte-identical to
/// `SHA256` over the concatenated stream.
pub trait Sha256Provider {
    fn sha256(&self, data: &[u8]) -> [u8; 32];
}

/// Honest placeholder used when no `sha2`-backed provider has been wired:
/// panics with a wiring instruction instead of returning a wrong digest.
pub struct UnavailableSha256;

impl Sha256Provider for UnavailableSha256 {
    fn sha256(&self, _data: &[u8]) -> [u8; 32] {
        panic!(
            "NOTE(port): CutoverGate SHA-256 未接线 — 需为 khymics-pipeline 注入 \
             基于工作区 `sha2` crate 的 Sha256Provider（见 cutover_gate.rs 模块头）。"
        );
    }
}

/// C# `Convert.ToHexStringLower(hash)` — lowercase hex, no separators.
fn to_hex_lower(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

/// C# `Uri.IsHexDigit(char)`: 0-9 / a-f / A-F.
fn is_hex_digit(c: char) -> bool {
    c.is_ascii_hexdigit()
}

/// C# `{value:P1}` (invariant form): ratio → percentage with one decimal.
///
/// C# formats `value * 100` rounded to one fractional digit (half-to-even on
/// the exact binary product, then `%`). Rust's `{:.1}` rounds half-to-even
/// on the exact binary value too, and the two agree on every value this gate
/// produces (ratios of small integers in [0,1], threshold constants
/// 0.90/0.80). Negative ratios format with a leading `-`, matching C#.
fn format_percent_p1(value: f64) -> String {
    format!("{:.1}%", value * 100.0)
}

/// C# `public static class CutoverGate`.
pub struct CutoverGate;

impl CutoverGate {
    /// C# `Evaluate(CutoverBaseline baseline,
    /// IReadOnlyDictionary<string, CoverageMetrics> currentCoverage,
    /// IReadOnlyDictionary<string, SourceRecallMetrics> currentRecall,
    /// IEnumerable<MethodVerificationMetrics> methodMetrics)`.
    ///
    /// NOTE(port): C# `ArgumentNullException` surfaces have no Rust analogue
    /// for owned references; callers pass non-null values by construction.
    /// `current_coverage`/`current_recall` are `BTreeMap`s (ordinal order ==
    /// C# `SortedDictionary` enumeration; for hash maps the C# iteration
    /// order is unspecified and the port's deterministic order is a strict
    /// refinement).
    pub fn evaluate(
        baseline: &CutoverBaseline,
        current_coverage: &BTreeMap<String, CoverageMetrics>,
        current_recall: &BTreeMap<String, SourceRecallMetrics>,
        method_metrics: &[MethodVerificationMetrics],
    ) -> CutoverDecision {
        let mut failures: Vec<String> = Vec::new();
        let mut improvements: Vec<String> = Vec::new();

        for method in method_metrics {
            if method.decoded_instructions < 0
                || method.accounted_instructions < 0
                || method.opaque_instructions < 0
                || method.opaque_instructions > method.accounted_instructions
                || method.control_flow_edges < 0
                || method.covered_control_flow_edges < 0
                || method.covered_control_flow_edges > method.control_flow_edges
                || method.unknown_indirect_edges < 0
                || method.diagnostics < 0
                || method.has_silent_instruction_loss
                    != (method.decoded_instructions != method.accounted_instructions)
                || method.has_silent_edge_loss
                    != (method.covered_control_flow_edges != method.control_flow_edges)
            {
                failures.push(format!("{} 的逐方法计数或派生状态不自洽。", method.method));
            }

            if method.has_silent_instruction_loss {
                failures.push(format!("{} 存在静默指令丢失。", method.method));
            }

            if method.has_silent_edge_loss {
                failures.push(format!("{} 存在静默 CFG 边丢失。", method.method));
            }
        }

        for (game, expected) in baseline.coverage.iter() {
            let Some(actual) = current_coverage.get(game) else {
                failures.push(format!("{game} 缺少覆盖率结果。"));
                continue;
            };

            if actual.game != *game
                || actual.total_methods < 0
                || actual.fully_recovered < 0
                || actual.fully_recovered > actual.total_methods
            {
                failures.push(format!("{game} 覆盖率原始计数不自洽。"));
                continue;
            }

            if actual.total_methods < expected.total_methods {
                failures.push(format!(
                    "{game} 覆盖率样本 {} 少于冻结基线 {}。",
                    actual.total_methods, expected.total_methods
                ));
            }

            if actual.ratio() + 1e-9 < expected.ratio() {
                failures.push(format!(
                    "{game} 覆盖率 {} 低于基线 {}。",
                    format_percent_p1(actual.ratio()),
                    format_percent_p1(expected.ratio())
                ));
            } else if actual.ratio() > expected.ratio() {
                improvements.push(format!(
                    "{game} 覆盖率 {} → {}。",
                    format_percent_p1(expected.ratio()),
                    format_percent_p1(actual.ratio())
                ));
            }
        }

        for (game, expected) in baseline.recall.iter() {
            let Some(actual) = current_recall.get(game) else {
                failures.push(format!("{game} 缺少源码骨架召回结果。"));
                continue;
            };

            let expected_call_recall = if actual.source_calls == 0 {
                0.0
            } else {
                1.0 - actual.missing_calls as f64 / actual.source_calls as f64
            };
            let expected_string_recall = if actual.source_strings == 0 {
                0.0
            } else {
                1.0 - actual.missing_strings as f64 / actual.source_strings as f64
            };
            if actual.game != *game
                || actual.paired_methods < 0
                || actual.source_calls < 0
                || actual.missing_calls < 0
                || actual.missing_calls > actual.source_calls
                || !actual.call_recall.is_finite()
                || !(0.0..=1.0).contains(&actual.call_recall)
                || (actual.call_recall - expected_call_recall).abs() > 1e-9
                || !actual.string_recall.is_finite()
                || !(0.0..=1.0).contains(&actual.string_recall)
                || actual.source_strings < 0
                || actual.missing_strings < 0
                || actual.missing_strings > actual.source_strings
                || (actual.source_strings > 0
                    && (actual.string_recall - expected_string_recall).abs() > 1e-9)
                || actual.control_flow_gaps.values().any(|value| *value < 0)
            {
                failures.push(format!("{game} 源码召回原始计数或派生比例不自洽。"));
                continue;
            }

            if actual.paired_methods < expected.paired_methods
                || actual.source_calls < expected.source_calls
            {
                failures.push(format!(
                    "{game} 源码配对样本不足（方法 {}/{}，调用 {}/{}）。",
                    actual.paired_methods,
                    expected.paired_methods,
                    actual.source_calls,
                    expected.source_calls
                ));
            }

            if actual.call_recall + 1e-9 < expected.call_recall {
                failures.push(format!(
                    "{game} 调用召回 {} 低于基线 {}。",
                    format_percent_p1(actual.call_recall),
                    format_percent_p1(expected.call_recall)
                ));
            } else if actual.call_recall > expected.call_recall {
                improvements.push(format!(
                    "{game} 调用召回 {} → {}。",
                    format_percent_p1(expected.call_recall),
                    format_percent_p1(actual.call_recall)
                ));
            }

            if actual.string_recall + 1e-9 < expected.string_recall {
                failures.push(format!(
                    "{game} 字符串召回 {} 低于基线 {}。",
                    format_percent_p1(actual.string_recall),
                    format_percent_p1(expected.string_recall)
                ));
            } else if actual.string_recall > expected.string_recall {
                improvements.push(format!(
                    "{game} 字符串召回 {} → {}。",
                    format_percent_p1(expected.string_recall),
                    format_percent_p1(actual.string_recall)
                ));
            }

            let expected_gap: i32 = expected.control_flow_gaps.values().sum();
            let actual_gap: i32 = actual.control_flow_gaps.values().sum();
            if actual_gap > expected_gap {
                failures.push(format!(
                    "{game} 控制流缺口 {actual_gap} 高于基线 {expected_gap}。"
                ));
            } else if actual_gap < expected_gap {
                improvements.push(format!("{game} 控制流缺口 {expected_gap} → {actual_gap}。"));
            }
        }

        if improvements.is_empty() {
            failures.push("尚无可重复的覆盖率、调用召回或控制流净提升。".to_string());
        }

        CutoverDecision::new(failures.is_empty(), failures, improvements)
    }

    /// C# `EvaluateLayered(CutoverBaseline baseline, LayeredBenchmarkResult
    /// current)` — with the SHA-256 seam made explicit (see module docs).
    pub fn evaluate_layered(
        baseline: &CutoverBaseline,
        current: &LayeredBenchmarkResult,
        sha256: &dyn Sha256Provider,
    ) -> CutoverDecision {
        let basic = Self::evaluate(
            baseline,
            &current.coverage,
            &current.recall,
            &current.methods,
        );
        let mut failures: Vec<String> = basic.failures;
        let mut improvements: Vec<String> = basic.improvements;

        if current.schema != LayeredBenchmarkResult::CURRENT_SCHEMA {
            failures.push(format!("不支持的分层基准 schema：{}。", current.schema));
        }

        Self::validate_fingerprint(&current.input_fingerprint, "输入", &mut failures);
        Self::validate_fingerprint(&current.output_fingerprint, "输出", &mut failures);
        Self::validate_fingerprint(&current.corpus_fingerprint, "语料", &mut failures);
        if !current
            .corpus_fingerprint
            .eq_ignore_ascii_case(&baseline.corpus_fingerprint)
        {
            failures.push(
                "固定 ELF、metadata、script、参考源码或基准配置的语料指纹已漂移。".to_string(),
            );
        }
        let expected_method_count: i32 = baseline
            .coverage
            .values()
            .map(|item| item.total_methods)
            .sum();
        if current.methods.len() as i32 != expected_method_count {
            failures.push(format!(
                "逐方法核验样本 {} 不等于冻结样本 {}。",
                current.methods.len(),
                expected_method_count
            ));
        }

        // C# GroupBy(Ordinal).Where(Count != 1).Select(Key).Take(5): LINQ
        // GroupBy yields groups in first-appearance order of the key, so
        // the duplicate list is ordered by each key's FIRST occurrence
        // (not by where its second occurrence happens to land).
        let mut first_seen_order: Vec<&str> = Vec::new();
        let mut counts: HashMap<&str, usize> = HashMap::new();
        for method in &current.methods {
            let key = method.method.as_str();
            let count = counts.entry(key).or_insert_with(|| {
                first_seen_order.push(key);
                0
            });
            *count += 1;
        }
        let duplicate_methods: Vec<&str> = first_seen_order
            .into_iter()
            .filter(|key| counts[key] != 1)
            .take(5)
            .collect();
        if !duplicate_methods.is_empty() {
            failures.push(format!(
                "逐方法核验包含重复身份：{}。",
                duplicate_methods.join(", ")
            ));
        }

        // C# iterates baseline.Coverage.Keys.Order(Ordinal); BTreeMap keys are
        // already in ordinal order.
        for game in baseline.coverage.keys() {
            let prefix = format!("{game}:");
            let game_methods: Vec<&MethodVerificationMetrics> = current
                .methods
                .iter()
                .filter(|method| method.method.starts_with(&prefix))
                .collect();
            let game_method_count = game_methods.len() as i32;
            let expected_total = baseline.coverage[game].total_methods;
            if game_method_count != expected_total {
                failures.push(format!(
                    "{game} 逐方法身份数 {game_method_count} 不等于冻结样本 {expected_total}。"
                ));
            }

            let own_ids: Vec<&str> = game_methods.iter().map(|m| m.method.as_str()).collect();
            let method_fingerprint = Self::method_identity_fingerprint(&own_ids, sha256);
            let matches = baseline
                .method_identity_fingerprints
                .as_ref()
                .and_then(|map| map.get(game))
                .is_some_and(|expected| expected.eq_ignore_ascii_case(&method_fingerprint));
            if !matches {
                failures.push(format!("{game} 的固定方法身份集合已漂移。"));
            }

            match current.profiles.get(game) {
                None => failures.push(format!("{game} 缺少 source-profile 验收指标。")),
                Some(profile) => {
                    if profile.candidate_profiles < 0
                        || profile.accepted_profiles < 0
                        || profile.accepted_profiles > profile.candidate_profiles
                        || profile.exact_source_profiles < 0
                        || profile.exact_source_profiles > profile.candidate_profiles
                        || profile.layout_checks < 0
                        || profile.passed_layout_checks < 0
                        || profile.passed_layout_checks > profile.layout_checks
                        || profile.metadata_version <= 0
                        || profile.game != *game
                    {
                        failures.push(format!("{game} source-profile 原始计数不自洽。"));
                    }

                    if profile.candidate_profiles <= 0
                        || profile.accepted_profiles != 1
                        || profile.exact_source_profiles != 1
                        || profile.layout_checks <= 0
                        || profile.passed_layout_checks != profile.layout_checks
                        || profile.selected_profile.trim().is_empty()
                        || profile.evidence_facts <= 0
                        || profile.evidence_fingerprint.chars().count() != 64
                        || !profile.evidence_fingerprint.chars().all(is_hex_digit)
                    {
                        failures.push(format!(
                            "{game} source-profile 未通过唯一且完整的布局验收。"
                        ));
                    }
                }
            }

            match current.metadata.get(game) {
                None => failures.push(format!("{game} 缺少 metadata/registration 指标。")),
                Some(metadata) => {
                    if metadata.game != *game
                        || metadata.tables_expected < 0
                        || metadata.tables_validated < 0
                        || metadata.tables_validated > metadata.tables_expected
                        || metadata.type_definitions < 0
                        || metadata.method_definitions < 0
                        || metadata.field_definitions < 0
                        || metadata.registration_pointers_checked < 0
                        || metadata.registration_pointers_accepted < 0
                        || metadata.registration_pointers_accepted
                            > metadata.registration_pointers_checked
                        || metadata.fact_conflicts < 0
                    {
                        failures.push(format!("{game} metadata/registration 原始计数不自洽。"));
                    }

                    if metadata.tables_expected <= 0
                        || metadata.tables_validated != metadata.tables_expected
                        || metadata.type_definitions <= 0
                        || metadata.method_definitions <= 0
                        || metadata.field_definitions <= 0
                    {
                        failures.push(format!("{game} metadata 表或定义未完整验证。"));
                    }

                    if metadata.registration_pointers_checked < 8
                        || metadata.registration_pointers_accepted
                            != metadata.registration_pointers_checked
                    {
                        failures.push(format!("{game} registration 指针图验收不完整。"));
                    }

                    if metadata.fact_conflicts > 0 {
                        failures.push(format!(
                            "{game} 仍有 {} 个事实冲突。",
                            metadata.fact_conflicts
                        ));
                    }
                }
            }

            match current.arm.get(game) {
                None => failures.push(format!("{game} 缺少 ARM64/CFG 指标。")),
                Some(arm) => {
                    if arm.game != *game
                        || arm.methods < 0
                        || arm.decoded_instructions < 0
                        || arm.accounted_instructions < 0
                        || arm.opaque_instructions < 0
                        || arm.opaque_instructions > arm.accounted_instructions
                        || arm.control_flow_edges < 0
                        || arm.covered_control_flow_edges < 0
                        || arm.covered_control_flow_edges > arm.control_flow_edges
                        || arm.conditional_branches < 0
                        || arm.verified_branch_polarities < 0
                        || arm.verified_branch_polarities > arm.conditional_branches
                        || arm.calls < 0
                        || arm.resolved_call_targets < 0
                        || arm.resolved_call_targets > arm.calls
                    {
                        failures.push(format!("{game} ARM64 原始计数不自洽。"));
                    }

                    if arm.methods != expected_total {
                        failures.push(format!(
                            "{game} ARM64 方法样本 {} 不等于冻结样本 {}。",
                            arm.methods, expected_total
                        ));
                    }

                    if arm.decoded_instructions < arm.methods
                        || arm.accounted_instructions != arm.decoded_instructions
                    {
                        failures.push(format!(
                            "{game} 指令记账不闭合（{}/{}）。",
                            arm.accounted_instructions, arm.decoded_instructions
                        ));
                    }

                    if arm.covered_control_flow_edges != arm.control_flow_edges {
                        failures.push(format!(
                            "{game} CFG 边覆盖不闭合（{}/{}）。",
                            arm.covered_control_flow_edges, arm.control_flow_edges
                        ));
                    }

                    if arm.verified_branch_polarities != arm.conditional_branches {
                        failures.push(format!(
                            "{game} 分支极性验证不闭合（{}/{}）。",
                            arm.verified_branch_polarities, arm.conditional_branches
                        ));
                    }

                    if arm.calls <= 0 || arm.call_target_ratio() < 0.90 {
                        failures.push(format!(
                            "{game} 调用目标解析率 {} 未达到 90.0%。",
                            format_percent_p1(arm.call_target_ratio())
                        ));
                    }
                }
            }

            match current.semantics.get(game) {
                None => failures.push(format!("{game} 缺少字段/字符串/类型/helper 指标。")),
                Some(semantics) => {
                    if semantics.game != *game
                        || semantics.field_references < 0
                        || semantics.resolved_fields < 0
                        || semantics.resolved_fields > semantics.field_references
                        || semantics.string_references < 0
                        || semantics.resolved_strings < 0
                        || semantics.resolved_strings > semantics.string_references
                        || semantics.typed_values < 0
                        || semantics.values < 0
                        || semantics.typed_values > semantics.values
                        || semantics.helper_predictions < 0
                        || semantics.verified_helpers < 0
                        || semantics.verified_helpers > semantics.helper_predictions
                        || semantics.false_helper_recoveries < 0
                        || semantics.false_helper_recoveries > semantics.helper_predictions
                    {
                        failures.push(format!("{game} 语义恢复原始计数不自洽。"));
                    }

                    if semantics.verified_helpers != semantics.helper_predictions
                        || semantics.false_helper_recoveries != 0
                    {
                        failures.push(format!("{game} helper 精确率没有得到全量正例/反例验证。"));
                    }
                    if semantics.helper_predictions > 0 {
                        Self::validate_fingerprint(
                            &semantics.runtime_evidence_fingerprint,
                            &format!("{game} 运行时证据"),
                            &mut failures,
                        );
                    }

                    if semantics.field_references <= 0 || semantics.field_recall() < 0.80 {
                        failures.push(format!(
                            "{game} 字段恢复率 {} 未达到 80.0%。",
                            format_percent_p1(semantics.field_recall())
                        ));
                    }

                    if semantics.string_references <= 0 || semantics.string_recall() < 0.90 {
                        failures.push(format!(
                            "{game} 字符串事实恢复率 {} 未达到 90.0%。",
                            format_percent_p1(semantics.string_recall())
                        ));
                    }

                    if semantics.values <= 0 || semantics.type_ratio() < 0.80 {
                        failures.push(format!(
                            "{game} 类型约束覆盖率 {} 未达到 80.0%。",
                            format_percent_p1(semantics.type_ratio())
                        ));
                    }
                }
            }

            match current.emission.get(game) {
                None => failures.push(format!("{game} 缺少 C# 发射指标。")),
                Some(emission) => {
                    if emission.game != *game
                        || emission.methods < 0
                        || emission.syntax_clean_methods < 0
                        || emission.syntax_clean_methods > emission.methods
                        || emission.roslyn_clean_methods < 0
                        || emission.roslyn_clean_methods > emission.methods
                        || emission.structured_methods < 0
                        || emission.structured_methods > emission.methods
                        || emission.goto_methods < 0
                        || emission.goto_methods > emission.methods
                        || emission.dispatcher_methods < 0
                        || emission.dispatcher_methods > emission.methods
                        || emission.deterministic_methods < 0
                        || emission.deterministic_methods > emission.methods
                    {
                        failures.push(format!("{game} C# 发射原始计数不自洽。"));
                    }

                    if emission.methods != expected_total
                        || emission.syntax_clean_methods != emission.methods
                    {
                        failures.push(format!("{game} 不是全部方法都通过 Roslyn 语法检查。"));
                    }

                    if emission.roslyn_clean_methods != emission.methods {
                        failures.push(format!("{game} 不是全部方法都通过 Roslyn 编译诊断。"));
                    }

                    if emission.deterministic_methods != emission.methods {
                        failures.push(format!("{game} 发射结果未达到逐方法确定性。"));
                    }
                }
            }
        }

        if let Some(equivalence) = &current.equivalence {
            if equivalence.total_cases < 0
                || equivalence.passed_cases < 0
                || equivalence.failed_cases < 0
                || equivalence.passed_cases + equivalence.failed_cases != equivalence.total_cases
            {
                failures.push("运行期行为等价性验收原始计数不自洽。".to_string());
            } else if equivalence.total_cases == 0 {
                failures.push("运行期行为等价性验收样本数为 0。".to_string());
            } else if equivalence.failed_cases > 0 {
                let detail = match &equivalence.failure_details {
                    Some(details) if !details.is_empty() => {
                        format!(
                            "（{}）",
                            details
                                .iter()
                                .take(5)
                                .cloned()
                                .collect::<Vec<_>>()
                                .join("; ")
                        )
                    }
                    _ => String::new(),
                };
                // C#: $"...失败 {failed}/{total}{detail}。" — `detail` is
                // "（…）" or empty and abuts the counts with no space.
                failures.push(format!(
                    "运行期行为等价性验收失败 {}/{}{}。",
                    equivalence.failed_cases, equivalence.total_cases, detail
                ));
            } else {
                improvements.push(format!(
                    "运行期行为等价性验收通过 {}/{}。",
                    equivalence.passed_cases, equivalence.total_cases
                ));
            }
        }

        let source_improvement = baseline.recall.iter().any(|(key, expected)| {
            current.recall.get(key).is_some_and(|actual| {
                actual.call_recall > expected.call_recall
                    || actual.control_flow_gaps.values().sum::<i32>()
                        < expected.control_flow_gaps.values().sum::<i32>()
            })
        });
        if !source_improvement {
            failures.push("复杂方法的调用或控制流召回没有可重复净提升。".to_string());
        }

        CutoverDecision::new(
            failures.is_empty(),
            distinct_ordinal(&failures),
            distinct_ordinal(&improvements),
        )
    }

    /// C# `CreateManifest(LayeredBenchmarkResult benchmark, CutoverDecision
    /// decision)`: `SelectedCore` 是 `"csharp"`（接受）或 `"python-oracle"`
    /// （拒绝），指纹原样取自 benchmark。
    pub fn create_manifest(
        benchmark: &LayeredBenchmarkResult,
        decision: &CutoverDecision,
    ) -> CutoverManifest {
        CutoverManifest::new(
            CutoverManifest::CURRENT_SCHEMA,
            if decision.accepted {
                "csharp"
            } else {
                "python-oracle"
            },
            decision.accepted,
            benchmark.input_fingerprint.clone(),
            benchmark.output_fingerprint.clone(),
            decision.failures.clone(),
            decision.improvements.clone(),
        )
    }

    /// C# `ValidateFingerprint(string fingerprint, string name,
    /// ICollection<string> failures)`: 非 64 位十六进制即报
    /// `"{name}指纹不是 64 位 SHA256。"`（C# 用字符数，Rust 用字符数一致；
    /// `Uri.IsHexDigit` 只接受 ASCII 十六进制字符）。
    fn validate_fingerprint(fingerprint: &str, name: &str, failures: &mut Vec<String>) {
        if fingerprint.chars().count() != 64 || !fingerprint.chars().all(is_hex_digit) {
            failures.push(format!("{name}指纹不是 64 位 SHA256。"));
        }
    }

    /// C# `MethodIdentityFingerprint(IEnumerable<string> methods)`: 对每个
    /// 方法（Ordinal 排序）依次追加 `int32 LE 字节长度` 与 UTF-8 字节，
    /// SHA-256 后小写十六进制。Rust 侧经 [`Sha256Provider`] 接入（模块头
    /// NOTE(port)）。
    fn method_identity_fingerprint(methods: &[&str], sha256: &dyn Sha256Provider) -> String {
        let mut ordered: Vec<&str> = methods.to_vec();
        ordered.sort_unstable();
        let mut framed: Vec<u8> = Vec::new();
        for method in ordered {
            let bytes = method.as_bytes();
            framed.extend_from_slice(&(bytes.len() as i32).to_le_bytes());
            framed.extend_from_slice(bytes);
        }
        to_hex_lower(&sha256.sha256(&framed))
    }

    /// C# `FrozenBaseline()`: 冻结样本逐字保留（3545/3200、缺口表、指纹、
    /// 身份串双冒号注释）。
    pub fn frozen_baseline() -> CutoverBaseline {
        let mut coverage: BTreeMap<String, CoverageMetrics> = BTreeMap::new();
        coverage.insert(
            "game_1".to_string(),
            CoverageMetrics::new("game_1", 1176, 3545),
        );
        coverage.insert(
            "game_2".to_string(),
            CoverageMetrics::new("game_2", 906, 3200),
        );

        let mut game1_gaps: BTreeMap<String, i32> = BTreeMap::new();
        game1_gaps.insert("if".to_string(), 7);
        game1_gaps.insert("for".to_string(), 18);
        game1_gaps.insert("foreach".to_string(), 11);
        game1_gaps.insert("switch".to_string(), 1);
        game1_gaps.insert("return".to_string(), 23);
        let mut game2_gaps: BTreeMap<String, i32> = BTreeMap::new();
        game2_gaps.insert("if".to_string(), 27);
        game2_gaps.insert("for".to_string(), 50);
        game2_gaps.insert("foreach".to_string(), 8);
        game2_gaps.insert("while".to_string(), 3);
        game2_gaps.insert("switch".to_string(), 1);
        game2_gaps.insert("return".to_string(), 58);

        let mut recall: BTreeMap<String, SourceRecallMetrics> = BTreeMap::new();
        recall.insert(
            "game_1".to_string(),
            SourceRecallMetrics::new7(
                "game_1",
                188,
                496,
                210,
                1.0 - 210.0 / 496.0,
                0.92,
                game1_gaps,
            ),
        );
        recall.insert(
            "game_2".to_string(),
            SourceRecallMetrics::new7(
                "game_2",
                264,
                644,
                234,
                1.0 - 234.0 / 644.0,
                0.93,
                game2_gaps,
            ),
        );

        let mut fingerprints: BTreeMap<String, String> = BTreeMap::new();
        // 身份串是 $"{game}:" + MethodKey.ToString()，而 MethodKey 以空 Assembly 的
        // TypeKey 开头，所以 game 之后恰好两个冒号。此前的冻结值多拼了一个冒号，
        // 门禁因而恒报「身份集合已漂移」；cohort（3545/3200）本身从未变过。
        fingerprints.insert(
            "game_1".to_string(),
            "a5ea67a76b472808647ccc418d871a677d35df4d86edaf69b9956c27d4cc47fa".to_string(),
        );
        fingerprints.insert(
            "game_2".to_string(),
            "181c451784bc361ef5bb689dd1737dd2cca6b40b642dee55da24d701a090c3f2".to_string(),
        );

        CutoverBaseline::new(
            coverage,
            recall,
            "9fdd5c43678f6ed322fd1a8688358e47e9ecfaffec571de4756680292066713c",
            Some(fingerprints),
        )
    }
}

/// C# `failures.Distinct(StringComparer.Ordinal).ToArray()` /
/// `improvements.Distinct(StringComparer.Ordinal).ToArray()`: 保持首次出现
/// 顺序的去重。
fn distinct_ordinal(items: &[String]) -> Vec<String> {
    let mut seen: HashSet<&str> = HashSet::new();
    let mut out: Vec<String> = Vec::new();
    for item in items {
        if seen.insert(item.as_str()) {
            out.push(item.clone());
        }
    }
    out
}
