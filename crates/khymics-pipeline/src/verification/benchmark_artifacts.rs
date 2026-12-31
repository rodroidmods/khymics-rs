//! Port of `Khymics.Decompiler/Verification/BenchmarkArtifacts.cs` (199 lines):
//! `Seal`/`Verify`/`ReadBenchmark`/`WriteBenchmark`/`WriteManifest`/
//! `ComputeInputFingerprint` over the `verification_models` records, plus the
//! private `Normalize`/`Sorted`/`Serialize`/`Hash`/`WriteAtomic` helpers.
//!
//! NOTE(port) — SHA-256 seam: C# uses `SHA256.HashData`/`IncrementalHash`
//! directly. `khymics-pipeline` declares no `sha2` dependency (and this port
//! may not add one), so — exactly as `cutover_gate.rs` did — hashing is routed
//! through [`crate::verification::cutover_gate::Sha256Provider`]: every hashing entry point
//! takes an extra `sha256: &dyn Sha256Provider` parameter, and production
//! wiring must supply the workspace-`sha2`-backed implementation (the honest
//! `UnavailableSha256` panics on use rather than producing a wrong digest).
//! When the lead adds `sha2.workspace = true` to
//! `crates/khymics-pipeline/Cargo.toml`, the provider becomes the default and
//! these signatures lose the parameter with no other change.
//!
//! NOTE(port) — JSON wire format: C# `JsonSerializer` with camelCase naming,
//! indented output and get-only computed properties (`Ratio`, …) serialized
//! after the constructor properties. This port emits the same field order
//! (constructor properties in record order, computed ratios last, exactly as
//! .NET reflection enumerates them) through a small ordered writer, and
//! parses with `serde_json::Value`. Byte-level differences from .NET that
//! remain (and only affect interop with C#-sealed files, never Rust
//! round-trips): .NET's default encoder escapes some characters
//! (`<`, `>`, `&`, `'…`, non-ASCII) as `\uXXXX` while this writer emits raw
//! UTF-8; .NET prints doubles in shortest-round-trip form with exponent
//! notation for small/large magnitudes while Rust's `Display` stays decimal;
//! .NET indented output uses `\r\n` on Windows. Sealing/verifying within the
//! Rust port is self-consistent either way.
//!
//! C# `ArgumentNullException`/`InvalidDataException`/`ArgumentException`
//! throws surface as `Err(String)` carrying the identical Chinese text where
//! the C# message is Chinese.

use std::collections::{BTreeMap, HashSet};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value;

use crate::verification::cutover_gate::Sha256Provider;
use crate::verification::verification_models::{
    ArmRecoveryMetrics, BehavioralEquivalenceMetrics, CoverageMetrics, CutoverManifest,
    EmissionQualityMetrics, LayeredBenchmarkResult, MetadataRecoveryMetrics,
    MethodVerificationMetrics, SemanticRecoveryMetrics, SourceProfileAcceptanceMetrics,
    SourceRecallMetrics,
};

/// C# `public static class BenchmarkArtifacts`.
pub struct BenchmarkArtifacts;

impl BenchmarkArtifacts {
    /// C# `Seal(LayeredBenchmarkResult result)`: normalize with an empty
    /// output fingerprint, hash the serialized form, stamp the digest.
    ///
    /// NOTE(port): extra `sha256` parameter — see the module-level SHA-256 seam.
    pub fn seal(
        result: &LayeredBenchmarkResult,
        sha256: &dyn Sha256Provider,
    ) -> LayeredBenchmarkResult {
        let mut blanked = result.clone();
        blanked.output_fingerprint = String::new();
        let normalized = normalize(&blanked);
        let digest = hash_text(&serialize_benchmark(&normalized), sha256);
        let mut sealed = normalized;
        sealed.output_fingerprint = digest;
        sealed
    }

    /// C# `Verify(LayeredBenchmarkResult result)`: schema must equal
    /// `CurrentSchema` (ordinal), no required member may be null, and the
    /// stored output fingerprint must match a fresh `Seal` (ordinal-ignore-case).
    ///
    /// NOTE(port): the C# null checks have no Rust analogue for the
    /// non-optional fields (they are non-null by construction); `equivalence`
    /// is the only nullable member and null is legal there. The C#
    /// `catch (ArgumentException)` around `Seal` likewise cannot trigger.
    pub fn verify(result: &LayeredBenchmarkResult, sha256: &dyn Sha256Provider) -> bool {
        if result.schema != LayeredBenchmarkResult::CURRENT_SCHEMA {
            return false;
        }
        let expected = Self::seal(result, sha256).output_fingerprint;
        expected.eq_ignore_ascii_case(&result.output_fingerprint)
    }

    /// C# `ReadBenchmark(string path)`: read + deserialize, then `Verify`;
    /// a JSON `null` document throws `InvalidDataException("分层基准文件为空。")`
    /// and a failed verify throws
    /// `InvalidDataException("分层基准 schema 或输出指纹无效。")`.
    pub fn read_benchmark(
        path: &Path,
        sha256: &dyn Sha256Provider,
    ) -> Result<LayeredBenchmarkResult, String> {
        if path.to_string_lossy().trim().is_empty() {
            return Err(
                "The value cannot be an empty string or composed entirely of whitespace. (Parameter 'path')"
                    .to_string(),
            );
        }
        let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        let result = parse_benchmark(&text)?;
        if !Self::verify(&result, sha256) {
            return Err("分层基准 schema 或输出指纹无效。".to_string());
        }
        Ok(result)
    }

    /// C# `WriteBenchmark(string path, LayeredBenchmarkResult result) =>
    /// WriteAtomic(path, Serialize(Seal(result)) + "\n")`.
    pub fn write_benchmark(
        path: &Path,
        result: &LayeredBenchmarkResult,
        sha256: &dyn Sha256Provider,
    ) -> Result<(), String> {
        let contents = format!("{}\n", serialize_benchmark(&Self::seal(result, sha256)));
        write_atomic(path, &contents)
    }

    /// C# `WriteManifest(string path, CutoverManifest manifest)`: validates
    /// schema and the `accepted`/`selectedCore` consistency, then atomic-writes
    /// the indented JSON plus a trailing newline.
    pub fn write_manifest(path: &Path, manifest: &CutoverManifest) -> Result<(), String> {
        if manifest.schema != CutoverManifest::CURRENT_SCHEMA {
            return Err("切换清单 schema 无效。".to_string());
        }
        if manifest.accepted != (manifest.selected_core == "csharp") {
            return Err("切换清单的 accepted 与 selectedCore 不一致。".to_string());
        }
        let contents = format!("{}\n", serialize_manifest(manifest));
        write_atomic(path, &contents)
    }

    /// C# `CoreCutover.Resolve` inlines
    /// `JsonSerializer.Deserialize<CutoverManifest>(File.ReadAllText(...),
    /// CamelCase)`. Extracted here so `core_cutover` reuses the one parser,
    /// mirroring `ReadBenchmark`'s behavior (missing/invalid JSON is an `Err`
    /// the caller maps to the C# catch-all).
    pub fn read_manifest(path: &Path) -> Result<CutoverManifest, String> {
        let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        parse_manifest(&text)
    }

    /// C# `ComputeInputFingerprint(IEnumerable<string> paths,
    /// IEnumerable<string>? descriptors = null)`: per-file SHA-256 digests of
    /// the distinct full paths, sorted by their (uppercase) hex, appended raw
    /// into one incremental hash; then each ordinally-sorted descriptor as
    /// `int32 LE length + UTF-8 bytes`. Hex-lowercase result.
    pub fn compute_input_fingerprint(
        paths: &[PathBuf],
        descriptors: Option<&[String]>,
        sha256: &dyn Sha256Provider,
    ) -> Result<String, String> {
        let mut seen: HashSet<String> = HashSet::new();
        let mut file_hashes: Vec<(String, [u8; 32])> = Vec::new();
        for path in paths {
            let full = full_path(path);
            let key = full.to_string_lossy().into_owned();
            if !seen.insert(key) {
                continue;
            }
            let bytes = std::fs::read(&full).map_err(|e| e.to_string())?;
            let digest = sha256.sha256(&bytes);
            // C# sorts by Convert.ToHexString (uppercase).
            file_hashes.push((to_hex_upper(&digest), digest));
        }
        file_hashes.sort_by(|a, b| a.0.cmp(&b.0));

        let mut framed: Vec<u8> = Vec::new();
        for (_, digest) in &file_hashes {
            framed.extend_from_slice(digest);
        }
        if let Some(descriptors) = descriptors {
            let mut sorted: Vec<&String> = descriptors.iter().collect();
            sorted.sort();
            for descriptor in sorted {
                let bytes = descriptor.as_bytes();
                framed.extend_from_slice(&(bytes.len() as i32).to_le_bytes());
                framed.extend_from_slice(bytes);
            }
        }
        Ok(to_hex_lower(&sha256.sha256(&framed)))
    }
}

/// C# `Normalize`: every dictionary re-sorted ordinally (the Rust `BTreeMap`
/// already enumerates ordinally — `Sorted` is the identity on the key set),
/// methods ordered by `Method` (ordinal) then `DecodedInstructions` (stable,
/// matching LINQ `OrderBy(...).ThenBy(...)`), fingerprints lower-invariant.
fn normalize(result: &LayeredBenchmarkResult) -> LayeredBenchmarkResult {
    let mut normalized = result.clone();
    normalized.coverage = sorted_map(&result.coverage);
    normalized.recall = sorted_map(&result.recall);
    normalized.profiles = sorted_map(&result.profiles);
    normalized.metadata = sorted_map(&result.metadata);
    normalized.arm = sorted_map(&result.arm);
    normalized.semantics = sorted_map(&result.semantics);
    normalized.emission = sorted_map(&result.emission);
    let mut methods = result.methods.clone();
    methods.sort_by(|a, b| {
        a.method
            .cmp(&b.method)
            .then_with(|| a.decoded_instructions.cmp(&b.decoded_instructions))
    });
    normalized.methods = methods;
    normalized.corpus_fingerprint = result.corpus_fingerprint.to_lowercase();
    normalized.input_fingerprint = result.input_fingerprint.to_lowercase();
    normalized.output_fingerprint = result.output_fingerprint.to_lowercase();
    normalized
}

/// C# `Sorted<T>`: rebuild into an ordinal `SortedDictionary`. The Rust
/// `BTreeMap` keys are already in ordinal order, so this is a re-collect
/// (duplicate keys cannot exist in a map, unlike the C# `Add` throw).
fn sorted_map<T: Clone>(values: &BTreeMap<String, T>) -> BTreeMap<String, T> {
    values.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
}

/// C# `Hash(string value)`: SHA-256 over the UTF-8 bytes, hex lowercase.
fn hash_text(value: &str, sha256: &dyn Sha256Provider) -> String {
    to_hex_lower(&sha256.sha256(value.as_bytes()))
}

/// C# `Convert.ToHexStringLower(bytes)`.
fn to_hex_lower(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

/// C# `Convert.ToHexString(bytes)` (uppercase).
fn to_hex_upper(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push_str(&format!("{byte:02X}"));
    }
    out
}

/// Lexical `Path.GetFullPath` equivalent: absolutize against the current
/// directory and collapse `.`/`..` without touching the filesystem.
fn full_path(path: &Path) -> PathBuf {
    let joined: PathBuf = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    };
    let mut out = PathBuf::new();
    for component in joined.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// C# `WriteAtomic(string path, string contents)`: create the parent
/// directory, write `.{file}.{pid}.{guid:N}.tmp` beside the target (UTF-8,
/// no BOM — Rust `String` writes never emit a BOM), move over the target,
/// and always delete the temp file afterwards.
fn write_atomic(path: &Path, contents: &str) -> Result<(), String> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let full = full_path(path);
    let directory = full
        .parent()
        .ok_or_else(|| "输出路径没有父目录。".to_string())?
        .to_path_buf();
    std::fs::create_dir_all(&directory).map_err(|e| e.to_string())?;
    let file_name = full
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    let unique = COUNTER.fetch_add(1, Ordering::Relaxed);
    let temporary = directory.join(format!(
        ".{}.{}.{}.tmp",
        file_name,
        std::process::id(),
        unique
    ));
    let result = (|| -> Result<(), String> {
        std::fs::write(&temporary, contents).map_err(|e| e.to_string())?;
        match std::fs::rename(&temporary, &full) {
            Ok(()) => Ok(()),
            Err(first) => {
                // `File.Move(..., overwrite: true)`: on Windows a rename over
                // an existing destination fails, so remove then retry.
                if full.exists() {
                    std::fs::remove_file(&full).map_err(|e| e.to_string())?;
                    std::fs::rename(&temporary, &full).map_err(|e| e.to_string())
                } else {
                    Err(first.to_string())
                }
            }
        }
    })();
    let _ = std::fs::remove_file(&temporary);
    result
}

// ---------------------------------------------------------------------------
// Ordered JSON writing (see the module-level NOTE(port) on field order).
// ---------------------------------------------------------------------------

enum Json {
    Null,
    Bool(bool),
    Int(i64),
    Double(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

fn obj(fields: Vec<(&str, Json)>) -> Json {
    Json::Obj(
        fields
            .into_iter()
            .map(|(name, value)| (name.to_string(), value))
            .collect(),
    )
}

fn write_json(value: &Json, out: &mut String, indent: usize) {
    match value {
        Json::Null => out.push_str("null"),
        Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Json::Int(n) => out.push_str(&n.to_string()),
        Json::Double(d) => out.push_str(&format_double(*d)),
        Json::Str(s) => write_json_string(s, out),
        Json::Arr(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push_str("[\n");
            for (index, item) in items.iter().enumerate() {
                out.push_str(&"  ".repeat(indent + 1));
                write_json(item, out, indent + 1);
                if index + 1 < items.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            out.push_str(&"  ".repeat(indent));
            out.push(']');
        }
        Json::Obj(fields) => {
            if fields.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push_str("{\n");
            for (index, (name, item)) in fields.iter().enumerate() {
                out.push_str(&"  ".repeat(indent + 1));
                write_json_string(name, out);
                out.push_str(": ");
                write_json(item, out, indent + 1);
                if index + 1 < fields.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            out.push_str(&"  ".repeat(indent));
            out.push('}');
        }
    }
}

fn write_json_string(value: &str, out: &mut String) {
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// .NET renders integral doubles without a fraction (`0`, `1`); Rust's
/// `Display` does the same. Exponent notation for extreme magnitudes differs
/// (see the module NOTE(port)).
fn format_double(value: f64) -> String {
    format!("{value}")
}

fn serialize_benchmark(result: &LayeredBenchmarkResult) -> String {
    let value = benchmark_json(result);
    let mut out = String::new();
    write_json(&value, &mut out, 0);
    out
}

fn serialize_manifest(manifest: &CutoverManifest) -> String {
    let value = obj(vec![
        ("schema", Json::Str(manifest.schema.clone())),
        ("selectedCore", Json::Str(manifest.selected_core.clone())),
        ("accepted", Json::Bool(manifest.accepted)),
        (
            "benchmarkInputFingerprint",
            Json::Str(manifest.benchmark_input_fingerprint.clone()),
        ),
        (
            "benchmarkOutputFingerprint",
            Json::Str(manifest.benchmark_output_fingerprint.clone()),
        ),
        (
            "failures",
            Json::Arr(manifest.failures.iter().cloned().map(Json::Str).collect()),
        ),
        (
            "improvements",
            Json::Arr(
                manifest
                    .improvements
                    .iter()
                    .cloned()
                    .map(Json::Str)
                    .collect(),
            ),
        ),
    ]);
    let mut out = String::new();
    write_json(&value, &mut out, 0);
    out
}

fn coverage_json(m: &CoverageMetrics) -> Json {
    obj(vec![
        ("game", Json::Str(m.game.clone())),
        ("fullyRecovered", Json::Int(m.fully_recovered as i64)),
        ("totalMethods", Json::Int(m.total_methods as i64)),
        ("ratio", Json::Double(m.ratio())),
    ])
}

fn recall_json(m: &SourceRecallMetrics) -> Json {
    obj(vec![
        ("game", Json::Str(m.game.clone())),
        ("pairedMethods", Json::Int(m.paired_methods as i64)),
        ("sourceCalls", Json::Int(m.source_calls as i64)),
        ("missingCalls", Json::Int(m.missing_calls as i64)),
        ("callRecall", Json::Double(m.call_recall)),
        ("stringRecall", Json::Double(m.string_recall)),
        (
            "controlFlowGaps",
            Json::Obj(
                m.control_flow_gaps
                    .iter()
                    .map(|(k, v)| (k.clone(), Json::Int(*v as i64)))
                    .collect(),
            ),
        ),
        ("sourceStrings", Json::Int(m.source_strings as i64)),
        ("missingStrings", Json::Int(m.missing_strings as i64)),
    ])
}

fn profiles_json(m: &SourceProfileAcceptanceMetrics) -> Json {
    obj(vec![
        ("game", Json::Str(m.game.clone())),
        ("candidateProfiles", Json::Int(m.candidate_profiles as i64)),
        ("acceptedProfiles", Json::Int(m.accepted_profiles as i64)),
        (
            "exactSourceProfiles",
            Json::Int(m.exact_source_profiles as i64),
        ),
        ("layoutChecks", Json::Int(m.layout_checks as i64)),
        (
            "passedLayoutChecks",
            Json::Int(m.passed_layout_checks as i64),
        ),
        ("metadataVersion", Json::Int(m.metadata_version as i64)),
        ("selectedProfile", Json::Str(m.selected_profile.clone())),
        (
            "evidenceFingerprint",
            Json::Str(m.evidence_fingerprint.clone()),
        ),
        ("evidenceFacts", Json::Int(m.evidence_facts as i64)),
        ("acceptanceRatio", Json::Double(m.acceptance_ratio())),
        ("layoutPassRatio", Json::Double(m.layout_pass_ratio())),
    ])
}

fn metadata_json(m: &MetadataRecoveryMetrics) -> Json {
    obj(vec![
        ("game", Json::Str(m.game.clone())),
        ("tablesExpected", Json::Int(m.tables_expected as i64)),
        ("tablesValidated", Json::Int(m.tables_validated as i64)),
        ("typeDefinitions", Json::Int(m.type_definitions as i64)),
        ("methodDefinitions", Json::Int(m.method_definitions as i64)),
        ("fieldDefinitions", Json::Int(m.field_definitions as i64)),
        (
            "registrationPointersChecked",
            Json::Int(m.registration_pointers_checked as i64),
        ),
        (
            "registrationPointersAccepted",
            Json::Int(m.registration_pointers_accepted as i64),
        ),
        ("factConflicts", Json::Int(m.fact_conflicts as i64)),
        (
            "tableValidationRatio",
            Json::Double(m.table_validation_ratio()),
        ),
        (
            "registrationAcceptanceRatio",
            Json::Double(m.registration_acceptance_ratio()),
        ),
    ])
}

fn arm_json(m: &ArmRecoveryMetrics) -> Json {
    obj(vec![
        ("game", Json::Str(m.game.clone())),
        ("methods", Json::Int(m.methods as i64)),
        (
            "decodedInstructions",
            Json::Int(m.decoded_instructions as i64),
        ),
        (
            "accountedInstructions",
            Json::Int(m.accounted_instructions as i64),
        ),
        (
            "opaqueInstructions",
            Json::Int(m.opaque_instructions as i64),
        ),
        ("controlFlowEdges", Json::Int(m.control_flow_edges as i64)),
        (
            "coveredControlFlowEdges",
            Json::Int(m.covered_control_flow_edges as i64),
        ),
        (
            "conditionalBranches",
            Json::Int(m.conditional_branches as i64),
        ),
        (
            "verifiedBranchPolarities",
            Json::Int(m.verified_branch_polarities as i64),
        ),
        ("calls", Json::Int(m.calls as i64)),
        (
            "resolvedCallTargets",
            Json::Int(m.resolved_call_targets as i64),
        ),
        ("accountingRatio", Json::Double(m.accounting_ratio())),
        ("opaqueRatio", Json::Double(m.opaque_ratio())),
        ("edgeCoverageRatio", Json::Double(m.edge_coverage_ratio())),
        (
            "branchPolarityRatio",
            Json::Double(m.branch_polarity_ratio()),
        ),
        ("callTargetRatio", Json::Double(m.call_target_ratio())),
    ])
}

fn semantics_json(m: &SemanticRecoveryMetrics) -> Json {
    obj(vec![
        ("game", Json::Str(m.game.clone())),
        ("fieldReferences", Json::Int(m.field_references as i64)),
        ("resolvedFields", Json::Int(m.resolved_fields as i64)),
        ("stringReferences", Json::Int(m.string_references as i64)),
        ("resolvedStrings", Json::Int(m.resolved_strings as i64)),
        ("typedValues", Json::Int(m.typed_values as i64)),
        ("values", Json::Int(m.values as i64)),
        ("helperPredictions", Json::Int(m.helper_predictions as i64)),
        ("verifiedHelpers", Json::Int(m.verified_helpers as i64)),
        (
            "falseHelperRecoveries",
            Json::Int(m.false_helper_recoveries as i64),
        ),
        (
            "runtimeEvidenceFingerprint",
            Json::Str(m.runtime_evidence_fingerprint.clone()),
        ),
        ("fieldRecall", Json::Double(m.field_recall())),
        ("stringRecall", Json::Double(m.string_recall())),
        ("typeRatio", Json::Double(m.type_ratio())),
        ("helperPrecision", Json::Double(m.helper_precision())),
    ])
}

fn emission_json(m: &EmissionQualityMetrics) -> Json {
    obj(vec![
        ("game", Json::Str(m.game.clone())),
        ("methods", Json::Int(m.methods as i64)),
        (
            "syntaxCleanMethods",
            Json::Int(m.syntax_clean_methods as i64),
        ),
        (
            "roslynCleanMethods",
            Json::Int(m.roslyn_clean_methods as i64),
        ),
        ("structuredMethods", Json::Int(m.structured_methods as i64)),
        ("gotoMethods", Json::Int(m.goto_methods as i64)),
        ("dispatcherMethods", Json::Int(m.dispatcher_methods as i64)),
        (
            "deterministicMethods",
            Json::Int(m.deterministic_methods as i64),
        ),
        ("syntaxCleanRatio", Json::Double(m.syntax_clean_ratio())),
        ("roslynCleanRatio", Json::Double(m.roslyn_clean_ratio())),
        (
            "explicitFallbackRatio",
            Json::Double(m.explicit_fallback_ratio()),
        ),
        ("determinismRatio", Json::Double(m.determinism_ratio())),
    ])
}

fn method_json(m: &MethodVerificationMetrics) -> Json {
    obj(vec![
        ("method", Json::Str(m.method.clone())),
        (
            "decodedInstructions",
            Json::Int(m.decoded_instructions as i64),
        ),
        (
            "accountedInstructions",
            Json::Int(m.accounted_instructions as i64),
        ),
        (
            "opaqueInstructions",
            Json::Int(m.opaque_instructions as i64),
        ),
        ("controlFlowEdges", Json::Int(m.control_flow_edges as i64)),
        (
            "unknownIndirectEdges",
            Json::Int(m.unknown_indirect_edges as i64),
        ),
        ("diagnostics", Json::Int(m.diagnostics as i64)),
        (
            "hasSilentInstructionLoss",
            Json::Bool(m.has_silent_instruction_loss),
        ),
        (
            "coveredControlFlowEdges",
            Json::Int(m.covered_control_flow_edges as i64),
        ),
        ("hasSilentEdgeLoss", Json::Bool(m.has_silent_edge_loss)),
    ])
}

fn equivalence_json(m: &BehavioralEquivalenceMetrics) -> Json {
    let details = match &m.failure_details {
        Some(details) => Json::Arr(details.iter().cloned().map(Json::Str).collect()),
        None => Json::Null,
    };
    obj(vec![
        ("totalCases", Json::Int(m.total_cases as i64)),
        ("passedCases", Json::Int(m.passed_cases as i64)),
        ("failedCases", Json::Int(m.failed_cases as i64)),
        ("failureDetails", details),
        ("passRatio", Json::Double(m.pass_ratio())),
    ])
}

fn benchmark_json(result: &LayeredBenchmarkResult) -> Json {
    fn map_of<T>(map: &BTreeMap<String, T>, render: fn(&T) -> Json) -> Json {
        Json::Obj(map.iter().map(|(k, v)| (k.clone(), render(v))).collect())
    }
    let equivalence = match &result.equivalence {
        Some(eq) => equivalence_json(eq),
        None => Json::Null,
    };
    obj(vec![
        ("schema", Json::Str(result.schema.clone())),
        ("coverage", map_of(&result.coverage, coverage_json)),
        ("recall", map_of(&result.recall, recall_json)),
        ("profiles", map_of(&result.profiles, profiles_json)),
        ("metadata", map_of(&result.metadata, metadata_json)),
        ("arm", map_of(&result.arm, arm_json)),
        ("semantics", map_of(&result.semantics, semantics_json)),
        ("emission", map_of(&result.emission, emission_json)),
        (
            "methods",
            Json::Arr(result.methods.iter().map(method_json).collect()),
        ),
        (
            "corpusFingerprint",
            Json::Str(result.corpus_fingerprint.clone()),
        ),
        (
            "inputFingerprint",
            Json::Str(result.input_fingerprint.clone()),
        ),
        (
            "outputFingerprint",
            Json::Str(result.output_fingerprint.clone()),
        ),
        ("equivalence", equivalence),
    ])
}

// ---------------------------------------------------------------------------
// Parsing (mirror of the C# `JsonSerializer.Deserialize` shapes).
// ---------------------------------------------------------------------------

fn req<'a>(value: &'a Value, name: &str) -> Result<&'a Value, String> {
    let obj = value
        .as_object()
        .ok_or_else(|| "JSON 对象预期为 object。".to_string())?;
    match obj.get(name) {
        Some(v) if !v.is_null() => Ok(v),
        _ => Err(format!("缺少字段 {name}。")),
    }
}

fn req_str(value: &Value, name: &str) -> Result<String, String> {
    req(value, name)?
        .as_str()
        .map(str::to_owned)
        .ok_or_else(|| format!("字段 {name} 不是字符串。"))
}

fn req_i32(value: &Value, name: &str) -> Result<i32, String> {
    let raw = req(value, name)?;
    let n = raw
        .as_i64()
        .or_else(|| raw.as_u64().and_then(|u| i64::try_from(u).ok()))
        .ok_or_else(|| format!("字段 {name} 不是整数。"))?;
    i32::try_from(n).map_err(|_| format!("字段 {name} 超出 i32 范围。"))
}

fn opt_i32(value: &Value, name: &str, default: i32) -> Result<i32, String> {
    match value.as_object().and_then(|o| o.get(name)) {
        None | Some(Value::Null) => Ok(default),
        Some(_) => req_i32(value, name),
    }
}

fn opt_str(value: &Value, name: &str) -> Result<String, String> {
    match value.as_object().and_then(|o| o.get(name)) {
        None | Some(Value::Null) => Ok(String::new()),
        Some(_) => req_str(value, name),
    }
}

fn req_f64(value: &Value, name: &str) -> Result<f64, String> {
    req(value, name)?
        .as_f64()
        .ok_or_else(|| format!("字段 {name} 不是数字。"))
}

fn req_bool(value: &Value, name: &str) -> Result<bool, String> {
    req(value, name)?
        .as_bool()
        .ok_or_else(|| format!("字段 {name} 不是布尔值。"))
}

fn opt_bool(value: &Value, name: &str, default: bool) -> Result<bool, String> {
    match value.as_object().and_then(|o| o.get(name)) {
        None | Some(Value::Null) => Ok(default),
        Some(_) => req_bool(value, name),
    }
}

fn req_str_list(value: &Value, name: &str) -> Result<Vec<String>, String> {
    let raw = req(value, name)?;
    let arr = raw
        .as_array()
        .ok_or_else(|| format!("字段 {name} 不是数组。"))?;
    arr.iter()
        .map(|item| {
            item.as_str()
                .map(str::to_owned)
                .ok_or_else(|| format!("字段 {name} 的元素不是字符串。"))
        })
        .collect()
}

fn req_map<'a>(value: &'a Value, name: &str) -> Result<&'a serde_json::Map<String, Value>, String> {
    req(value, name)?
        .as_object()
        .ok_or_else(|| format!("字段 {name} 不是对象。"))
}

fn parse_coverage(value: &Value) -> Result<CoverageMetrics, String> {
    Ok(CoverageMetrics::new(
        req_str(value, "game")?,
        req_i32(value, "fullyRecovered")?,
        req_i32(value, "totalMethods")?,
    ))
}

fn parse_recall(value: &Value) -> Result<SourceRecallMetrics, String> {
    let gaps_raw = req_map(value, "controlFlowGaps")?;
    let mut gaps: BTreeMap<String, i32> = BTreeMap::new();
    for (key, item) in gaps_raw {
        let n = item
            .as_i64()
            .and_then(|n| i32::try_from(n).ok())
            .ok_or_else(|| "字段 controlFlowGaps 的值不是整数。".to_string())?;
        gaps.insert(key.clone(), n);
    }
    Ok(SourceRecallMetrics::new(
        req_str(value, "game")?,
        req_i32(value, "pairedMethods")?,
        req_i32(value, "sourceCalls")?,
        req_i32(value, "missingCalls")?,
        req_f64(value, "callRecall")?,
        req_f64(value, "stringRecall")?,
        gaps,
        opt_i32(value, "sourceStrings", 0)?,
        opt_i32(value, "missingStrings", 0)?,
    ))
}

fn parse_profiles(value: &Value) -> Result<SourceProfileAcceptanceMetrics, String> {
    Ok(SourceProfileAcceptanceMetrics::new(
        req_str(value, "game")?,
        req_i32(value, "candidateProfiles")?,
        req_i32(value, "acceptedProfiles")?,
        req_i32(value, "exactSourceProfiles")?,
        req_i32(value, "layoutChecks")?,
        req_i32(value, "passedLayoutChecks")?,
        req_i32(value, "metadataVersion")?,
        req_str(value, "selectedProfile")?,
        opt_str(value, "evidenceFingerprint")?,
        opt_i32(value, "evidenceFacts", 0)?,
    ))
}

fn parse_metadata(value: &Value) -> Result<MetadataRecoveryMetrics, String> {
    Ok(MetadataRecoveryMetrics::new(
        req_str(value, "game")?,
        req_i32(value, "tablesExpected")?,
        req_i32(value, "tablesValidated")?,
        req_i32(value, "typeDefinitions")?,
        req_i32(value, "methodDefinitions")?,
        req_i32(value, "fieldDefinitions")?,
        req_i32(value, "registrationPointersChecked")?,
        req_i32(value, "registrationPointersAccepted")?,
        req_i32(value, "factConflicts")?,
    ))
}

fn parse_arm(value: &Value) -> Result<ArmRecoveryMetrics, String> {
    Ok(ArmRecoveryMetrics::new(
        req_str(value, "game")?,
        req_i32(value, "methods")?,
        req_i32(value, "decodedInstructions")?,
        req_i32(value, "accountedInstructions")?,
        req_i32(value, "opaqueInstructions")?,
        req_i32(value, "controlFlowEdges")?,
        req_i32(value, "coveredControlFlowEdges")?,
        req_i32(value, "conditionalBranches")?,
        req_i32(value, "verifiedBranchPolarities")?,
        req_i32(value, "calls")?,
        req_i32(value, "resolvedCallTargets")?,
    ))
}

fn parse_semantics(value: &Value) -> Result<SemanticRecoveryMetrics, String> {
    Ok(SemanticRecoveryMetrics::new(
        req_str(value, "game")?,
        req_i32(value, "fieldReferences")?,
        req_i32(value, "resolvedFields")?,
        req_i32(value, "stringReferences")?,
        req_i32(value, "resolvedStrings")?,
        req_i32(value, "typedValues")?,
        req_i32(value, "values")?,
        req_i32(value, "helperPredictions")?,
        req_i32(value, "verifiedHelpers")?,
        req_i32(value, "falseHelperRecoveries")?,
        opt_str(value, "runtimeEvidenceFingerprint")?,
    ))
}

fn parse_emission(value: &Value) -> Result<EmissionQualityMetrics, String> {
    Ok(EmissionQualityMetrics::new(
        req_str(value, "game")?,
        req_i32(value, "methods")?,
        req_i32(value, "syntaxCleanMethods")?,
        req_i32(value, "roslynCleanMethods")?,
        req_i32(value, "structuredMethods")?,
        req_i32(value, "gotoMethods")?,
        req_i32(value, "dispatcherMethods")?,
        req_i32(value, "deterministicMethods")?,
    ))
}

fn parse_method(value: &Value) -> Result<MethodVerificationMetrics, String> {
    Ok(MethodVerificationMetrics::new(
        req_str(value, "method")?,
        req_i32(value, "decodedInstructions")?,
        req_i32(value, "accountedInstructions")?,
        req_i32(value, "opaqueInstructions")?,
        req_i32(value, "controlFlowEdges")?,
        req_i32(value, "unknownIndirectEdges")?,
        req_i32(value, "diagnostics")?,
        req_bool(value, "hasSilentInstructionLoss")?,
        opt_i32(value, "coveredControlFlowEdges", 0)?,
        opt_bool(value, "hasSilentEdgeLoss", false)?,
    ))
}

fn parse_equivalence(value: &Value) -> Result<BehavioralEquivalenceMetrics, String> {
    let details = match value.as_object().and_then(|o| o.get("failureDetails")) {
        None | Some(Value::Null) => None,
        Some(raw) => {
            let arr = raw
                .as_array()
                .ok_or_else(|| "字段 failureDetails 不是数组。".to_string())?;
            let mut out: Vec<String> = Vec::new();
            for item in arr {
                out.push(
                    item.as_str()
                        .ok_or_else(|| "字段 failureDetails 的元素不是字符串。".to_string())?
                        .to_owned(),
                );
            }
            Some(out)
        }
    };
    Ok(BehavioralEquivalenceMetrics::new(
        req_i32(value, "totalCases")?,
        req_i32(value, "passedCases")?,
        req_i32(value, "failedCases")?,
        details,
    ))
}

fn parse_map<T>(
    value: &Value,
    name: &str,
    parse: fn(&Value) -> Result<T, String>,
) -> Result<BTreeMap<String, T>, String> {
    let raw = req_map(value, name)?;
    let mut out: BTreeMap<String, T> = BTreeMap::new();
    for (key, item) in raw.iter() {
        out.insert(key.clone(), parse(item)?);
    }
    Ok(out)
}

fn parse_benchmark(text: &str) -> Result<LayeredBenchmarkResult, String> {
    let value: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
    if value.is_null() {
        return Err("分层基准文件为空。".to_string());
    }
    let methods_raw = req(&value, "methods")?;
    let methods_arr = methods_raw
        .as_array()
        .ok_or_else(|| "字段 methods 不是数组。".to_string())?;
    let mut methods: Vec<MethodVerificationMetrics> = Vec::new();
    for item in methods_arr {
        methods.push(parse_method(item)?);
    }
    let equivalence = match value.as_object().and_then(|o| o.get("equivalence")) {
        None | Some(Value::Null) => None,
        Some(raw) => Some(parse_equivalence(raw)?),
    };
    Ok(LayeredBenchmarkResult::new(
        req_str(&value, "schema")?,
        parse_map(&value, "coverage", parse_coverage)?,
        parse_map(&value, "recall", parse_recall)?,
        parse_map(&value, "profiles", parse_profiles)?,
        parse_map(&value, "metadata", parse_metadata)?,
        parse_map(&value, "arm", parse_arm)?,
        parse_map(&value, "semantics", parse_semantics)?,
        parse_map(&value, "emission", parse_emission)?,
        methods,
        req_str(&value, "corpusFingerprint")?,
        req_str(&value, "inputFingerprint")?,
        req_str(&value, "outputFingerprint")?,
        equivalence,
    ))
}

fn parse_manifest(text: &str) -> Result<CutoverManifest, String> {
    let value: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
    if value.is_null() {
        return Err("切换清单文件为空。".to_string());
    }
    Ok(CutoverManifest::new(
        req_str(&value, "schema")?,
        req_str(&value, "selectedCore")?,
        req_bool(&value, "accepted")?,
        req_str(&value, "benchmarkInputFingerprint")?,
        req_str(&value, "benchmarkOutputFingerprint")?,
        req_str_list(&value, "failures")?,
        req_str_list(&value, "improvements")?,
    ))
}
