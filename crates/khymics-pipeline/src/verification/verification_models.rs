//! Port of `Khymics.Decompiler/Verification/VerificationModels.cs` (210 lines).
//!
//! C# is a set of positional `sealed record`s plus computed ratio properties.
//! This module mirrors every field, every computed property, and both schema
//! constants exactly, with `snake_case` field names and Rust `new(...)`
//! constructors whose parameter order matches the C# positional records.
//!
//! NOTE(port): the C# records are consumed/serialized by sibling Verification
//! and Benchmarking files (`BenchmarkArtifacts`, `BenchmarkReportWriter`,
//! `LayeredBenchmarkRunner`, `SourceRecallOracle`, `MethodVerifier`,
//! `CoreCutover`) and by the JSON wire format
//! (`BenchmarkArtifacts.JsonOptions`: camelCase property names, indented
//! output, `JsonStringEnumConverter`). This port keeps the *data* 1:1
//! faithful — same fields, same defaults, same computed ratios, same schema
//! strings — and leaves JSON (de)serialization to the sibling
//! `benchmark_artifacts` port, which owns `JsonOptions`. Callers that hold
//! these records across the sibling boundary must name the fields exactly as
//! here; the JSON keys are the camelCase forms of these field names
//! (`game`, `fullyRecovered`, `totalMethods`, …), matching the C#
//! `PropertyNamingPolicy.CamelCase` output byte-for-byte in names (the
//! sibling emits the indented text).
//!
//! Dictionaries: C# `IReadOnlyDictionary<string, T>` with `StringComparer.Ordinal`
//! semantics map to `BTreeMap<String, T>` (ordinal key order, deterministic
//! enumeration — the same order the C# `SortedDictionary` produces in
//! `BenchmarkArtifacts.Normalize`/`Sorted`). `IReadOnlyList<T>` maps to
//! `Vec<T>`. The nullable `FailureDetails` / `Equivalence` are `Option<…>`.
//!
//! Integer fields are `i32` (C# `int`), ratios are `f64` (C# `double`).

use std::collections::BTreeMap;

/// C# `public sealed record MethodVerificationMetrics(string Method, int
/// DecodedInstructions, int AccountedInstructions, int OpaqueInstructions, int
/// ControlFlowEdges, int UnknownIndirectEdges, int Diagnostics, bool
/// HasSilentInstructionLoss, int CoveredControlFlowEdges = 0, bool
/// HasSilentEdgeLoss = false)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MethodVerificationMetrics {
    pub method: String,
    pub decoded_instructions: i32,
    pub accounted_instructions: i32,
    pub opaque_instructions: i32,
    pub control_flow_edges: i32,
    pub unknown_indirect_edges: i32,
    pub diagnostics: i32,
    pub has_silent_instruction_loss: bool,
    pub covered_control_flow_edges: i32,
    pub has_silent_edge_loss: bool,
}

impl MethodVerificationMetrics {
    /// C# 位置参数顺序与默认值（`CoveredControlFlowEdges = 0`、
    /// `HasSilentEdgeLoss = false`）逐一保留。
    pub fn new(
        method: impl Into<String>,
        decoded_instructions: i32,
        accounted_instructions: i32,
        opaque_instructions: i32,
        control_flow_edges: i32,
        unknown_indirect_edges: i32,
        diagnostics: i32,
        has_silent_instruction_loss: bool,
        covered_control_flow_edges: i32,
        has_silent_edge_loss: bool,
    ) -> Self {
        Self {
            method: method.into(),
            decoded_instructions,
            accounted_instructions,
            opaque_instructions,
            control_flow_edges,
            unknown_indirect_edges,
            diagnostics,
            has_silent_instruction_loss,
            covered_control_flow_edges,
            has_silent_edge_loss,
        }
    }

    /// C# 八参数构造点（`CoveredControlFlowEdges = 0`、`HasSilentEdgeLoss = false`
    /// 的默认值形态，见 `MethodVerifier.Verify` 的旧调用）。
    pub fn new8(
        method: impl Into<String>,
        decoded_instructions: i32,
        accounted_instructions: i32,
        opaque_instructions: i32,
        control_flow_edges: i32,
        unknown_indirect_edges: i32,
        diagnostics: i32,
        has_silent_instruction_loss: bool,
    ) -> Self {
        Self::new(
            method,
            decoded_instructions,
            accounted_instructions,
            opaque_instructions,
            control_flow_edges,
            unknown_indirect_edges,
            diagnostics,
            has_silent_instruction_loss,
            0,
            false,
        )
    }
}

/// C# `public sealed record SourceRecallMetrics(string Game, int
/// PairedMethods, int SourceCalls, int MissingCalls, double CallRecall,
/// double StringRecall, IReadOnlyDictionary<string, int> ControlFlowGaps,
/// int SourceStrings = 0, int MissingStrings = 0)`.
#[derive(Clone, Debug, PartialEq)]
pub struct SourceRecallMetrics {
    pub game: String,
    pub paired_methods: i32,
    pub source_calls: i32,
    pub missing_calls: i32,
    pub call_recall: f64,
    pub string_recall: f64,
    pub control_flow_gaps: BTreeMap<String, i32>,
    pub source_strings: i32,
    pub missing_strings: i32,
}

impl SourceRecallMetrics {
    pub fn new(
        game: impl Into<String>,
        paired_methods: i32,
        source_calls: i32,
        missing_calls: i32,
        call_recall: f64,
        string_recall: f64,
        control_flow_gaps: BTreeMap<String, i32>,
        source_strings: i32,
        missing_strings: i32,
    ) -> Self {
        Self {
            game: game.into(),
            paired_methods,
            source_calls,
            missing_calls,
            call_recall,
            string_recall,
            control_flow_gaps,
            source_strings,
            missing_strings,
        }
    }

    /// C# 七参数构造点（`SourceStrings = 0`、`MissingStrings = 0` 的默认值形态）。
    pub fn new7(
        game: impl Into<String>,
        paired_methods: i32,
        source_calls: i32,
        missing_calls: i32,
        call_recall: f64,
        string_recall: f64,
        control_flow_gaps: BTreeMap<String, i32>,
    ) -> Self {
        Self::new(
            game,
            paired_methods,
            source_calls,
            missing_calls,
            call_recall,
            string_recall,
            control_flow_gaps,
            0,
            0,
        )
    }
}

/// C# `public sealed record CoverageMetrics(string Game, int FullyRecovered,
/// int TotalMethods)`，含计算属性 `Ratio`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoverageMetrics {
    pub game: String,
    pub fully_recovered: i32,
    pub total_methods: i32,
}

impl CoverageMetrics {
    pub fn new(game: impl Into<String>, fully_recovered: i32, total_methods: i32) -> Self {
        Self {
            game: game.into(),
            fully_recovered,
            total_methods,
        }
    }

    /// C# `Ratio => TotalMethods == 0 ? 0 : (double)FullyRecovered / TotalMethods`。
    pub fn ratio(&self) -> f64 {
        if self.total_methods == 0 {
            0.0
        } else {
            self.fully_recovered as f64 / self.total_methods as f64
        }
    }
}

/// C# `public sealed record CutoverBaseline(IReadOnlyDictionary<string,
/// CoverageMetrics> Coverage, IReadOnlyDictionary<string, SourceRecallMetrics>
/// Recall, string CorpusFingerprint = "", IReadOnlyDictionary<string,
/// string>? MethodIdentityFingerprints = null)`.
#[derive(Clone, Debug, PartialEq)]
pub struct CutoverBaseline {
    pub coverage: BTreeMap<String, CoverageMetrics>,
    pub recall: BTreeMap<String, SourceRecallMetrics>,
    pub corpus_fingerprint: String,
    pub method_identity_fingerprints: Option<BTreeMap<String, String>>,
}

impl CutoverBaseline {
    pub fn new(
        coverage: BTreeMap<String, CoverageMetrics>,
        recall: BTreeMap<String, SourceRecallMetrics>,
        corpus_fingerprint: impl Into<String>,
        method_identity_fingerprints: Option<BTreeMap<String, String>>,
    ) -> Self {
        Self {
            coverage,
            recall,
            corpus_fingerprint: corpus_fingerprint.into(),
            method_identity_fingerprints,
        }
    }

    /// C# 三参数构造点（`MethodIdentityFingerprints = null` 的默认值形态）。
    pub fn new3(
        coverage: BTreeMap<String, CoverageMetrics>,
        recall: BTreeMap<String, SourceRecallMetrics>,
        corpus_fingerprint: impl Into<String>,
    ) -> Self {
        Self::new(coverage, recall, corpus_fingerprint, None)
    }
}

/// C# `public sealed record CutoverDecision(bool Accepted,
/// IReadOnlyList<string> Failures, IReadOnlyList<string> Improvements)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CutoverDecision {
    pub accepted: bool,
    pub failures: Vec<String>,
    pub improvements: Vec<String>,
}

impl CutoverDecision {
    pub fn new(accepted: bool, failures: Vec<String>, improvements: Vec<String>) -> Self {
        Self {
            accepted,
            failures,
            improvements,
        }
    }
}

/// C# `public sealed record SourceProfileAcceptanceMetrics(string Game, int
/// CandidateProfiles, int AcceptedProfiles, int ExactSourceProfiles, int
/// LayoutChecks, int PassedLayoutChecks, int MetadataVersion, string
/// SelectedProfile, string EvidenceFingerprint = "", int EvidenceFacts = 0)`，
/// 含计算属性 `AcceptanceRatio` / `LayoutPassRatio`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceProfileAcceptanceMetrics {
    pub game: String,
    pub candidate_profiles: i32,
    pub accepted_profiles: i32,
    pub exact_source_profiles: i32,
    pub layout_checks: i32,
    pub passed_layout_checks: i32,
    pub metadata_version: i32,
    pub selected_profile: String,
    pub evidence_fingerprint: String,
    pub evidence_facts: i32,
}

impl SourceProfileAcceptanceMetrics {
    pub fn new(
        game: impl Into<String>,
        candidate_profiles: i32,
        accepted_profiles: i32,
        exact_source_profiles: i32,
        layout_checks: i32,
        passed_layout_checks: i32,
        metadata_version: i32,
        selected_profile: impl Into<String>,
        evidence_fingerprint: impl Into<String>,
        evidence_facts: i32,
    ) -> Self {
        Self {
            game: game.into(),
            candidate_profiles,
            accepted_profiles,
            exact_source_profiles,
            layout_checks,
            passed_layout_checks,
            metadata_version,
            selected_profile: selected_profile.into(),
            evidence_fingerprint: evidence_fingerprint.into(),
            evidence_facts,
        }
    }

    /// C# 八参数构造点（`EvidenceFingerprint = ""`、`EvidenceFacts = 0`）。
    pub fn new8(
        game: impl Into<String>,
        candidate_profiles: i32,
        accepted_profiles: i32,
        exact_source_profiles: i32,
        layout_checks: i32,
        passed_layout_checks: i32,
        metadata_version: i32,
        selected_profile: impl Into<String>,
    ) -> Self {
        Self::new(
            game,
            candidate_profiles,
            accepted_profiles,
            exact_source_profiles,
            layout_checks,
            passed_layout_checks,
            metadata_version,
            selected_profile,
            "",
            0,
        )
    }

    /// C# `AcceptanceRatio => CandidateProfiles == 0 ? 0 : (double)AcceptedProfiles / CandidateProfiles`。
    pub fn acceptance_ratio(&self) -> f64 {
        if self.candidate_profiles == 0 {
            0.0
        } else {
            self.accepted_profiles as f64 / self.candidate_profiles as f64
        }
    }

    /// C# `LayoutPassRatio => LayoutChecks == 0 ? 0 : (double)PassedLayoutChecks / LayoutChecks`。
    pub fn layout_pass_ratio(&self) -> f64 {
        if self.layout_checks == 0 {
            0.0
        } else {
            self.passed_layout_checks as f64 / self.layout_checks as f64
        }
    }
}

/// C# `public sealed record MetadataRecoveryMetrics(string Game, int
/// TablesExpected, int TablesValidated, int TypeDefinitions, int
/// MethodDefinitions, int FieldDefinitions, int RegistrationPointersChecked,
/// int RegistrationPointersAccepted, int FactConflicts)`，含计算属性
/// `TableValidationRatio` / `RegistrationAcceptanceRatio`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetadataRecoveryMetrics {
    pub game: String,
    pub tables_expected: i32,
    pub tables_validated: i32,
    pub type_definitions: i32,
    pub method_definitions: i32,
    pub field_definitions: i32,
    pub registration_pointers_checked: i32,
    pub registration_pointers_accepted: i32,
    pub fact_conflicts: i32,
}

impl MetadataRecoveryMetrics {
    pub fn new(
        game: impl Into<String>,
        tables_expected: i32,
        tables_validated: i32,
        type_definitions: i32,
        method_definitions: i32,
        field_definitions: i32,
        registration_pointers_checked: i32,
        registration_pointers_accepted: i32,
        fact_conflicts: i32,
    ) -> Self {
        Self {
            game: game.into(),
            tables_expected,
            tables_validated,
            type_definitions,
            method_definitions,
            field_definitions,
            registration_pointers_checked,
            registration_pointers_accepted,
            fact_conflicts,
        }
    }

    /// C# `TableValidationRatio => TablesExpected == 0 ? 0 : (double)TablesValidated / TablesExpected`。
    pub fn table_validation_ratio(&self) -> f64 {
        if self.tables_expected == 0 {
            0.0
        } else {
            self.tables_validated as f64 / self.tables_expected as f64
        }
    }

    /// C# `RegistrationAcceptanceRatio => RegistrationPointersChecked == 0
    /// ? 0 : (double)RegistrationPointersAccepted / RegistrationPointersChecked`。
    pub fn registration_acceptance_ratio(&self) -> f64 {
        if self.registration_pointers_checked == 0 {
            0.0
        } else {
            self.registration_pointers_accepted as f64 / self.registration_pointers_checked as f64
        }
    }
}

/// C# `public sealed record ArmRecoveryMetrics(string Game, int Methods, int
/// DecodedInstructions, int AccountedInstructions, int OpaqueInstructions, int
/// ControlFlowEdges, int CoveredControlFlowEdges, int ConditionalBranches, int
/// VerifiedBranchPolarities, int Calls, int ResolvedCallTargets)`，含计算属性
/// `AccountingRatio` / `OpaqueRatio` / `EdgeCoverageRatio` /
/// `BranchPolarityRatio` / `CallTargetRatio`（分母为 0 一律返回 0，与 C# 注释一致）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArmRecoveryMetrics {
    pub game: String,
    pub methods: i32,
    pub decoded_instructions: i32,
    pub accounted_instructions: i32,
    pub opaque_instructions: i32,
    pub control_flow_edges: i32,
    pub covered_control_flow_edges: i32,
    pub conditional_branches: i32,
    pub verified_branch_polarities: i32,
    pub calls: i32,
    pub resolved_call_targets: i32,
}

impl ArmRecoveryMetrics {
    pub fn new(
        game: impl Into<String>,
        methods: i32,
        decoded_instructions: i32,
        accounted_instructions: i32,
        opaque_instructions: i32,
        control_flow_edges: i32,
        covered_control_flow_edges: i32,
        conditional_branches: i32,
        verified_branch_polarities: i32,
        calls: i32,
        resolved_call_targets: i32,
    ) -> Self {
        Self {
            game: game.into(),
            methods,
            decoded_instructions,
            accounted_instructions,
            opaque_instructions,
            control_flow_edges,
            covered_control_flow_edges,
            conditional_branches,
            verified_branch_polarities,
            calls,
            resolved_call_targets,
        }
    }

    /// C# `AccountingRatio => DecodedInstructions == 0 ? 0 : (double)AccountedInstructions / DecodedInstructions`。
    pub fn accounting_ratio(&self) -> f64 {
        if self.decoded_instructions == 0 {
            0.0
        } else {
            self.accounted_instructions as f64 / self.decoded_instructions as f64
        }
    }

    /// C# `OpaqueRatio => DecodedInstructions == 0 ? 0 : (double)OpaqueInstructions / DecodedInstructions`。
    pub fn opaque_ratio(&self) -> f64 {
        if self.decoded_instructions == 0 {
            0.0
        } else {
            self.opaque_instructions as f64 / self.decoded_instructions as f64
        }
    }

    // 分母为 0 一律返回 0，与 OpaqueRatio / TypeRatio / HelperPrecision 一致。
    // 返回 1 会把"一条边都没测到"渲染成 100%，让报告看起来完美而实际是零样本；
    // 门禁另有独立的计数下限检查，所以这里只影响展示的诚实度。
    /// C# `EdgeCoverageRatio => ControlFlowEdges == 0 ? 0 : (double)CoveredControlFlowEdges / ControlFlowEdges`。
    pub fn edge_coverage_ratio(&self) -> f64 {
        if self.control_flow_edges == 0 {
            0.0
        } else {
            self.covered_control_flow_edges as f64 / self.control_flow_edges as f64
        }
    }

    /// C# `BranchPolarityRatio => ConditionalBranches == 0 ? 0 : (double)VerifiedBranchPolarities / ConditionalBranches`。
    pub fn branch_polarity_ratio(&self) -> f64 {
        if self.conditional_branches == 0 {
            0.0
        } else {
            self.verified_branch_polarities as f64 / self.conditional_branches as f64
        }
    }

    /// C# `CallTargetRatio => Calls == 0 ? 0 : (double)ResolvedCallTargets / Calls`。
    pub fn call_target_ratio(&self) -> f64 {
        if self.calls == 0 {
            0.0
        } else {
            self.resolved_call_targets as f64 / self.calls as f64
        }
    }
}

/// C# `public sealed record SemanticRecoveryMetrics(string Game, int
/// FieldReferences, int ResolvedFields, int StringReferences, int
/// ResolvedStrings, int TypedValues, int Values, int HelperPredictions, int
/// VerifiedHelpers, int FalseHelperRecoveries, string RuntimeEvidenceFingerprint
/// = "")`，含计算属性 `FieldRecall` / `StringRecall` / `TypeRatio` /
/// `HelperPrecision`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SemanticRecoveryMetrics {
    pub game: String,
    pub field_references: i32,
    pub resolved_fields: i32,
    pub string_references: i32,
    pub resolved_strings: i32,
    pub typed_values: i32,
    pub values: i32,
    pub helper_predictions: i32,
    pub verified_helpers: i32,
    pub false_helper_recoveries: i32,
    pub runtime_evidence_fingerprint: String,
}

impl SemanticRecoveryMetrics {
    pub fn new(
        game: impl Into<String>,
        field_references: i32,
        resolved_fields: i32,
        string_references: i32,
        resolved_strings: i32,
        typed_values: i32,
        values: i32,
        helper_predictions: i32,
        verified_helpers: i32,
        false_helper_recoveries: i32,
        runtime_evidence_fingerprint: impl Into<String>,
    ) -> Self {
        Self {
            game: game.into(),
            field_references,
            resolved_fields,
            string_references,
            resolved_strings,
            typed_values,
            values,
            helper_predictions,
            verified_helpers,
            false_helper_recoveries,
            runtime_evidence_fingerprint: runtime_evidence_fingerprint.into(),
        }
    }

    /// C# 十参数构造点（`RuntimeEvidenceFingerprint = ""` 的默认值形态）。
    pub fn new10(
        game: impl Into<String>,
        field_references: i32,
        resolved_fields: i32,
        string_references: i32,
        resolved_strings: i32,
        typed_values: i32,
        values: i32,
        helper_predictions: i32,
        verified_helpers: i32,
        false_helper_recoveries: i32,
    ) -> Self {
        Self::new(
            game,
            field_references,
            resolved_fields,
            string_references,
            resolved_strings,
            typed_values,
            values,
            helper_predictions,
            verified_helpers,
            false_helper_recoveries,
            "",
        )
    }

    /// C# `FieldRecall => FieldReferences == 0 ? 0 : (double)ResolvedFields / FieldReferences`。
    pub fn field_recall(&self) -> f64 {
        if self.field_references == 0 {
            0.0
        } else {
            self.resolved_fields as f64 / self.field_references as f64
        }
    }

    /// C# `StringRecall => StringReferences == 0 ? 0 : (double)ResolvedStrings / StringReferences`。
    pub fn string_recall(&self) -> f64 {
        if self.string_references == 0 {
            0.0
        } else {
            self.resolved_strings as f64 / self.string_references as f64
        }
    }

    /// C# `TypeRatio => Values == 0 ? 0 : (double)TypedValues / Values`。
    pub fn type_ratio(&self) -> f64 {
        if self.values == 0 {
            0.0
        } else {
            self.typed_values as f64 / self.values as f64
        }
    }

    /// C# `HelperPrecision => HelperPredictions == 0 ? 0 : (double)(HelperPredictions - FalseHelperRecoveries) / HelperPredictions`。
    pub fn helper_precision(&self) -> f64 {
        if self.helper_predictions == 0 {
            0.0
        } else {
            (self.helper_predictions - self.false_helper_recoveries) as f64
                / self.helper_predictions as f64
        }
    }
}

/// C# `public sealed record EmissionQualityMetrics(string Game, int Methods,
/// int SyntaxCleanMethods, int RoslynCleanMethods, int StructuredMethods, int
/// GotoMethods, int DispatcherMethods, int DeterministicMethods)`，含计算属性
/// `SyntaxCleanRatio` / `RoslynCleanRatio` / `ExplicitFallbackRatio` /
/// `DeterminismRatio`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmissionQualityMetrics {
    pub game: String,
    pub methods: i32,
    pub syntax_clean_methods: i32,
    pub roslyn_clean_methods: i32,
    pub structured_methods: i32,
    pub goto_methods: i32,
    pub dispatcher_methods: i32,
    pub deterministic_methods: i32,
}

impl EmissionQualityMetrics {
    pub fn new(
        game: impl Into<String>,
        methods: i32,
        syntax_clean_methods: i32,
        roslyn_clean_methods: i32,
        structured_methods: i32,
        goto_methods: i32,
        dispatcher_methods: i32,
        deterministic_methods: i32,
    ) -> Self {
        Self {
            game: game.into(),
            methods,
            syntax_clean_methods,
            roslyn_clean_methods,
            structured_methods,
            goto_methods,
            dispatcher_methods,
            deterministic_methods,
        }
    }

    /// C# `SyntaxCleanRatio => Methods == 0 ? 0 : (double)SyntaxCleanMethods / Methods`。
    pub fn syntax_clean_ratio(&self) -> f64 {
        if self.methods == 0 {
            0.0
        } else {
            self.syntax_clean_methods as f64 / self.methods as f64
        }
    }

    /// C# `RoslynCleanRatio => Methods == 0 ? 0 : (double)RoslynCleanMethods / Methods`。
    pub fn roslyn_clean_ratio(&self) -> f64 {
        if self.methods == 0 {
            0.0
        } else {
            self.roslyn_clean_methods as f64 / self.methods as f64
        }
    }

    /// C# `ExplicitFallbackRatio => Methods == 0 ? 0 : (double)(GotoMethods + DispatcherMethods) / Methods`。
    pub fn explicit_fallback_ratio(&self) -> f64 {
        if self.methods == 0 {
            0.0
        } else {
            (self.goto_methods + self.dispatcher_methods) as f64 / self.methods as f64
        }
    }

    /// C# `DeterminismRatio => Methods == 0 ? 0 : (double)DeterministicMethods / Methods`。
    pub fn determinism_ratio(&self) -> f64 {
        if self.methods == 0 {
            0.0
        } else {
            self.deterministic_methods as f64 / self.methods as f64
        }
    }
}

/// C# `public sealed record BehavioralEquivalenceMetrics(int TotalCases, int
/// PassedCases, int FailedCases, IReadOnlyList<string>? FailureDetails = null)`，
/// 含计算属性 `PassRatio`。字段与 C# `BehavioralEquivalenceHarness` 同文件衔接
/// （见 `behavioral_equivalence_harness.rs` 的 `VerifyDifferentialCases` 返回值）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BehavioralEquivalenceMetrics {
    pub total_cases: i32,
    pub passed_cases: i32,
    pub failed_cases: i32,
    pub failure_details: Option<Vec<String>>,
}

impl BehavioralEquivalenceMetrics {
    pub fn new(
        total_cases: i32,
        passed_cases: i32,
        failed_cases: i32,
        failure_details: Option<Vec<String>>,
    ) -> Self {
        Self {
            total_cases,
            passed_cases,
            failed_cases,
            failure_details,
        }
    }

    /// C# 三参数构造点（`FailureDetails = null` 的默认值形态）。
    pub fn new3(total_cases: i32, passed_cases: i32, failed_cases: i32) -> Self {
        Self::new(total_cases, passed_cases, failed_cases, None)
    }

    /// C# `PassRatio => TotalCases == 0 ? 0 : (double)PassedCases / TotalCases`。
    pub fn pass_ratio(&self) -> f64 {
        if self.total_cases == 0 {
            0.0
        } else {
            self.passed_cases as f64 / self.total_cases as f64
        }
    }
}

/// C# `public sealed record LayeredBenchmarkResult(string Schema,
/// IReadOnlyDictionary<string, CoverageMetrics> Coverage,
/// IReadOnlyDictionary<string, SourceRecallMetrics> Recall,
/// IReadOnlyDictionary<string, SourceProfileAcceptanceMetrics> Profiles,
/// IReadOnlyDictionary<string, MetadataRecoveryMetrics> Metadata,
/// IReadOnlyDictionary<string, ArmRecoveryMetrics> Arm,
/// IReadOnlyDictionary<string, SemanticRecoveryMetrics> Semantics,
/// IReadOnlyDictionary<string, EmissionQualityMetrics> Emission,
/// IReadOnlyList<MethodVerificationMetrics> Methods, string
/// CorpusFingerprint, string InputFingerprint, string OutputFingerprint,
/// BehavioralEquivalenceMetrics? Equivalence = null)`，
/// 常量 `CurrentSchema = "il2cpp-layered-benchmark/2"`。
#[derive(Clone, Debug, PartialEq)]
pub struct LayeredBenchmarkResult {
    pub schema: String,
    pub coverage: BTreeMap<String, CoverageMetrics>,
    pub recall: BTreeMap<String, SourceRecallMetrics>,
    pub profiles: BTreeMap<String, SourceProfileAcceptanceMetrics>,
    pub metadata: BTreeMap<String, MetadataRecoveryMetrics>,
    pub arm: BTreeMap<String, ArmRecoveryMetrics>,
    pub semantics: BTreeMap<String, SemanticRecoveryMetrics>,
    pub emission: BTreeMap<String, EmissionQualityMetrics>,
    pub methods: Vec<MethodVerificationMetrics>,
    pub corpus_fingerprint: String,
    pub input_fingerprint: String,
    pub output_fingerprint: String,
    pub equivalence: Option<BehavioralEquivalenceMetrics>,
}

impl LayeredBenchmarkResult {
    pub const CURRENT_SCHEMA: &str = "il2cpp-layered-benchmark/2";

    pub fn new(
        schema: impl Into<String>,
        coverage: BTreeMap<String, CoverageMetrics>,
        recall: BTreeMap<String, SourceRecallMetrics>,
        profiles: BTreeMap<String, SourceProfileAcceptanceMetrics>,
        metadata: BTreeMap<String, MetadataRecoveryMetrics>,
        arm: BTreeMap<String, ArmRecoveryMetrics>,
        semantics: BTreeMap<String, SemanticRecoveryMetrics>,
        emission: BTreeMap<String, EmissionQualityMetrics>,
        methods: Vec<MethodVerificationMetrics>,
        corpus_fingerprint: impl Into<String>,
        input_fingerprint: impl Into<String>,
        output_fingerprint: impl Into<String>,
        equivalence: Option<BehavioralEquivalenceMetrics>,
    ) -> Self {
        Self {
            schema: schema.into(),
            coverage,
            recall,
            profiles,
            metadata,
            arm,
            semantics,
            emission,
            methods,
            corpus_fingerprint: corpus_fingerprint.into(),
            input_fingerprint: input_fingerprint.into(),
            output_fingerprint: output_fingerprint.into(),
            equivalence,
        }
    }

    /// C# 十二参数构造点（`Equivalence = null` 的默认值形态）。
    pub fn new12(
        schema: impl Into<String>,
        coverage: BTreeMap<String, CoverageMetrics>,
        recall: BTreeMap<String, SourceRecallMetrics>,
        profiles: BTreeMap<String, SourceProfileAcceptanceMetrics>,
        metadata: BTreeMap<String, MetadataRecoveryMetrics>,
        arm: BTreeMap<String, ArmRecoveryMetrics>,
        semantics: BTreeMap<String, SemanticRecoveryMetrics>,
        emission: BTreeMap<String, EmissionQualityMetrics>,
        methods: Vec<MethodVerificationMetrics>,
        corpus_fingerprint: impl Into<String>,
        input_fingerprint: impl Into<String>,
        output_fingerprint: impl Into<String>,
    ) -> Self {
        Self::new(
            schema,
            coverage,
            recall,
            profiles,
            metadata,
            arm,
            semantics,
            emission,
            methods,
            corpus_fingerprint,
            input_fingerprint,
            output_fingerprint,
            None,
        )
    }
}

/// C# `public sealed record CutoverManifest(string Schema, string
/// SelectedCore, bool Accepted, string BenchmarkInputFingerprint, string
/// BenchmarkOutputFingerprint, IReadOnlyList<string> Failures,
/// IReadOnlyList<string> Improvements)`，常量
/// `CurrentSchema = "il2cpp-core-cutover/1"`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CutoverManifest {
    pub schema: String,
    pub selected_core: String,
    pub accepted: bool,
    pub benchmark_input_fingerprint: String,
    pub benchmark_output_fingerprint: String,
    pub failures: Vec<String>,
    pub improvements: Vec<String>,
}

impl CutoverManifest {
    pub const CURRENT_SCHEMA: &str = "il2cpp-core-cutover/1";

    pub fn new(
        schema: impl Into<String>,
        selected_core: impl Into<String>,
        accepted: bool,
        benchmark_input_fingerprint: impl Into<String>,
        benchmark_output_fingerprint: impl Into<String>,
        failures: Vec<String>,
        improvements: Vec<String>,
    ) -> Self {
        Self {
            schema: schema.into(),
            selected_core: selected_core.into(),
            accepted,
            benchmark_input_fingerprint: benchmark_input_fingerprint.into(),
            benchmark_output_fingerprint: benchmark_output_fingerprint.into(),
            failures,
            improvements,
        }
    }
}
