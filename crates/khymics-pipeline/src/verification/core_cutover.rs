//! Port of `Khymics.Decompiler/Verification/CoreCutover.cs` (84 lines):
//! evaluate-and-write the cutover manifest against the frozen baseline, and
//! resolve which core (`csharp` vs `python-oracle`) the artifacts select.
//!
//! NOTE(port): the C# calls `CutoverGate.EvaluateLayered(baseline, benchmark)`
//! with no extra argument; the Rust `cutover_gate` port exposes the SHA-256
//! seam explicitly (`evaluate_layered(baseline, current, sha256)`), so both
//! entry points here take the extra `sha256: &dyn Sha256Provider` and thread
//! it through (see `benchmark_artifacts.rs` module docs). The manifest
//! deserialization that C# inlines in `Resolve` goes through
//! `BenchmarkArtifacts::read_manifest` (same camelCase shape).
//!
//! C# `ArgumentException`/`IOException`/`InvalidDataException`/`JsonException`
//! surfaces become `Err(String)` in `evaluate_and_write`; `resolve` maps every
//! such failure to `DecompilerCore::PythonOracle` exactly like the C#
//! `catch (Exception exception) when (exception is IOException or …)` filter.
//! The `UnavailableSha256` panic is a wiring bug, not one of the caught C#
//! exception types, so it propagates honestly instead of silently degrading.

use std::path::Path;

use crate::verification::benchmark_artifacts::BenchmarkArtifacts;
use crate::verification::cutover_gate::{CutoverGate, Sha256Provider};
use crate::verification::verification_models::CutoverDecision;

/// C# `public enum DecompilerCore`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecompilerCore {
    PythonOracle,
    CSharp,
}

/// C# `public static class CoreCutover`.
pub struct CoreCutover;

impl CoreCutover {
    /// C# `EvaluateAndWrite(string benchmarkPath, string manifestPath)`:
    /// read the sealed benchmark, evaluate against the frozen baseline,
    /// write the manifest, return the decision.
    pub fn evaluate_and_write(
        benchmark_path: &Path,
        manifest_path: &Path,
        sha256: &dyn Sha256Provider,
    ) -> Result<CutoverDecision, String> {
        let benchmark = BenchmarkArtifacts::read_benchmark(benchmark_path, sha256)?;
        let decision =
            CutoverGate::evaluate_layered(&CutoverGate::frozen_baseline(), &benchmark, sha256);
        BenchmarkArtifacts::write_manifest(
            manifest_path,
            &CutoverGate::create_manifest(&benchmark, &decision),
        )?;
        Ok(decision)
    }

    /// C# `Resolve(string benchmarkPath, string manifestPath)`: either file
    /// missing → `PythonOracle`; manifest schema/`accepted`/`selectedCore`
    /// or either fingerprint mismatch (ordinal-ignore-case) →
    /// `PythonOracle`; otherwise the fresh layered evaluation decides.
    pub fn resolve(
        benchmark_path: &Path,
        manifest_path: &Path,
        sha256: &dyn Sha256Provider,
    ) -> DecompilerCore {
        if !benchmark_path.exists() || !manifest_path.exists() {
            return DecompilerCore::PythonOracle;
        }

        match Self::resolve_inner(benchmark_path, manifest_path, sha256) {
            Some(core) => core,
            None => DecompilerCore::PythonOracle,
        }
    }

    fn resolve_inner(
        benchmark_path: &Path,
        manifest_path: &Path,
        sha256: &dyn Sha256Provider,
    ) -> Option<DecompilerCore> {
        let benchmark = BenchmarkArtifacts::read_benchmark(benchmark_path, sha256).ok()?;
        let manifest = BenchmarkArtifacts::read_manifest(manifest_path).ok()?;
        if manifest.schema
            != crate::verification::verification_models::CutoverManifest::CURRENT_SCHEMA
            || !manifest.accepted
            || manifest.selected_core != "csharp"
            || !manifest
                .benchmark_input_fingerprint
                .eq_ignore_ascii_case(&benchmark.input_fingerprint)
            || !manifest
                .benchmark_output_fingerprint
                .eq_ignore_ascii_case(&benchmark.output_fingerprint)
        {
            return Some(DecompilerCore::PythonOracle);
        }

        let decision =
            CutoverGate::evaluate_layered(&CutoverGate::frozen_baseline(), &benchmark, sha256);
        Some(if decision.accepted {
            DecompilerCore::CSharp
        } else {
            DecompilerCore::PythonOracle
        })
    }
}
