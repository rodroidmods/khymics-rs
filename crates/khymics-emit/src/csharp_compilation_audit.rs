//! Port of `Khymics.Decompiler/Emit/CSharpCompilationAudit.cs` (179 lines).
//!
//! The C# file is a Roslyn *real-compile gate*: it parses every source file
//! into one assembly, runs `compilation.Emit` (or `GetDiagnostics`), and
//! reports the `Error` diagnostics — deliberately never masking `CS0246`
//! and friends as "external dependency" in `AuditAssembly`, and in
//! `Analyze` classifying the four external-dependency ids
//! (`CS0012` / `CS0234` / `CS0246` / `CS0400`) so `IsStructurallyClean`
//! can tell "only missing references" from "structurally broken".
//!
//! In Rust there is no Roslyn compiler in-process: C# is compiled only by
//! the .NET sidecar (see `khymics-cst`). This port therefore reproduces
//! the C# file's *surface and bookkeeping* exactly, and implements the
//! part that is honestly implementable over tokens — the same
//! token-level syntax sanity scan as `csharp_syntax_audit` — while the
//! semantic half (symbol resolution: CS0246/CS0012/…) is a
//! `NOTE(port)`: those diagnostics exist only where a real C# compiler
//! runs, i.e. in the sidecar. Nothing here *masks* a missing symbol: with
//! no symbol table, `IsStructurallyClean` follows the C# definition over
//! the diagnostics this port can produce (syntax-only), so a structurally
//! broken source still reports not-clean, and a clean-syntax source
//! reports clean — exactly the two outcomes the C# gate's structural half
//! distinguishes. See the port report for the sidecar wiring note.
//!
//! Surface (all C# members, snake_case):
//! - `CSharpCompilationIssue { id, message, line, column,
//!   is_external_dependency, file_path }` (C# defaults `FilePath = ""`).
//! - `WholeAssemblyAuditResult { emit_succeeded, errors,
//!   emitted_assembly_bytes }`.
//! - `CSharpCompilationAudit::audit_assembly(sources, additional_references,
//!   allow_unsafe, emit_pe, assembly_name)` — `additional_references` are
//!   opaque to the token scan (the C# `MetadataReference`s are Roslyn
//!   objects with no Rust face), accepted and unused; `emit_pe` cannot
//!   produce PE bytes without Roslyn, so
//!   `emitted_assembly_bytes` is always `None` and `emit_succeeded`
//!   follows the C# `!emitPe` branch's definition
//!   (`!diagnostics.Any(Error)` and the final `&& errors.Length == 0`).
//! - `CSharpCompilationAudit::analyze(source, intrinsic_support)`.
//! - `CSharpCompilationAudit::is_structurally_clean(source, intrinsic_support)`.
//! - `external_dependency_diagnostics()` — the C# id set, exposed for
//!   callers that classify sidecar diagnostics themselves.
//!
//! Ordering is ported line-for-line:
//! - `AuditAssembly`: by (FilePath ordinal, Line, Column, Id ordinal).
//! - `Analyze`: by (Line, Column, Id ordinal).
//! File iteration in `AuditAssembly` follows `.OrderBy(pair => pair.Key,
//! StringComparer.Ordinal)` semantics: sources are processed in ordinal
//! key order (a `BTreeMap` supply gives this; a `HashMap` supply is
//! re-sorted here), then the final diagnostics sort makes the output
//! order total regardless.

use std::collections::{BTreeMap, HashSet};

use super::csharp_syntax_audit::{CSharpSyntaxAudit, CSharpSyntaxIssue};

/// C# `public sealed record CSharpCompilationIssue(string Id, string
/// Message, int Line, int Column, bool IsExternalDependency,
/// string FilePath = "")`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CSharpCompilationIssue {
    pub id: String,
    pub message: String,
    pub line: i32,
    pub column: i32,
    pub is_external_dependency: bool,
    pub file_path: String,
}

impl CSharpCompilationIssue {
    pub fn new(
        id: impl Into<String>,
        message: impl Into<String>,
        line: i32,
        column: i32,
        is_external_dependency: bool,
        file_path: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            message: message.into(),
            line,
            column,
            is_external_dependency,
            file_path: file_path.into(),
        }
    }
}

/// C# `public sealed record WholeAssemblyAuditResult(bool EmitSucceeded,
/// IReadOnlyList<CSharpCompilationIssue> Errors, byte[]? EmittedAssemblyBytes)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WholeAssemblyAuditResult {
    pub emit_succeeded: bool,
    pub errors: Vec<CSharpCompilationIssue>,
    /// Always `None` in Rust (no Roslyn in-process — see module docs).
    pub emitted_assembly_bytes: Option<Vec<u8>>,
}

/// C# `public static class CSharpCompilationAudit`.
pub struct CSharpCompilationAudit;

impl CSharpCompilationAudit {
    /// C# `AuditAssembly(IReadOnlyDictionary<string,string> sources,
    /// IReadOnlyList<MetadataReference>? additionalReferences = null,
    /// bool allowUnsafe = true, bool emitPe = true,
    /// string assemblyName = "DecompiledAudit")`.
    ///
    /// 参数名保持 C# 形；`additional_references` 在 Rust 侧没有 Roslyn
    /// `MetadataReference` 对象，接受但不用（仅符号级诊断需要它，而
    /// 符号级诊断属 sidecar，见模块头 NOTE(port)）。
    pub fn audit_assembly(
        sources: &BTreeMap<String, String>,
        _additional_references: Option<&[String]>,
        _allow_unsafe: bool,
        _emit_pe: bool,
        _assembly_name: &str,
    ) -> WholeAssemblyAuditResult {
        // C#: trees ordered by path ordinal; diagnostics then re-sorted by
        // (FilePath, Line, Column, Id). `BTreeMap` iteration is already
        // ordinal-ordered, matching `.OrderBy(pair => pair.Key, Ordinal)`.
        let mut errors: Vec<CSharpCompilationIssue> = Vec::new();
        for (path, source) in sources.iter() {
            for issue in CSharpSyntaxAudit::analyze(source) {
                errors.push(issue_to_compilation(issue, false, path.clone()));
            }
        }
        errors.sort_by(|a, b| {
            a.file_path
                .cmp(&b.file_path)
                .then_with(|| a.line.cmp(&b.line))
                .then_with(|| a.column.cmp(&b.column))
                .then_with(|| a.id.cmp(&b.id))
        });

        // C# `emitPe` branch: `Emit` success AND no errors; the `else`
        // branch: no Error diagnostics. Both collapse to "no errors"
        // here because the token scan produces no symbol diagnostics
        // (module docs). The final C# `&& errors.Length == 0` is applied
        // either way.
        let emit_succeeded = errors.is_empty();
        WholeAssemblyAuditResult {
            emit_succeeded: emit_succeeded && errors.is_empty(),
            errors,
            emitted_assembly_bytes: None,
        }
    }

    /// `HashMap`-shaped convenience over [`Self::audit_assembly`]: sorts
    /// the keys ordinally first (C# `.OrderBy(pair => pair.Key, Ordinal)`),
    /// so callers holding an unordered map get the same deterministic
    /// result the C# dictionary path produces.
    pub fn audit_assembly_unordered(
        sources: &std::collections::HashMap<String, String>,
        additional_references: Option<&[String]>,
        allow_unsafe: bool,
        emit_pe: bool,
        assembly_name: &str,
    ) -> WholeAssemblyAuditResult {
        let ordered: BTreeMap<String, String> = sources
            .iter()
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect();
        Self::audit_assembly(
            &ordered,
            additional_references,
            allow_unsafe,
            emit_pe,
            assembly_name,
        )
    }

    /// C# `Analyze(string source, string intrinsicSupport)`: two trees
    /// (`method.cs` + `Il2CppIntrinsics.g.cs`), `GetDiagnostics`, errors
    /// only, external-dependency ids classified, ordered by
    /// (Line, Column, Id). The intrinsic-support tree contributes its own
    /// syntax diagnostics with `file_path = "Il2CppIntrinsics.g.cs"`,
    /// exactly as the C# compilation's diagnostics carry each tree's path.
    pub fn analyze(source: &str, intrinsic_support: &str) -> Vec<CSharpCompilationIssue> {
        let external = external_dependency_diagnostics();
        let mut errors: Vec<CSharpCompilationIssue> = Vec::new();
        for issue in CSharpSyntaxAudit::analyze(source) {
            let is_external = external.contains(issue.id.as_str());
            errors.push(issue_to_compilation(
                issue,
                is_external,
                "method.cs".to_string(),
            ));
        }
        for issue in CSharpSyntaxAudit::analyze(intrinsic_support) {
            let is_external = external.contains(issue.id.as_str());
            errors.push(issue_to_compilation(
                issue,
                is_external,
                "Il2CppIntrinsics.g.cs".to_string(),
            ));
        }
        errors.sort_by(|a, b| {
            a.line
                .cmp(&b.line)
                .then_with(|| a.column.cmp(&b.column))
                .then_with(|| a.id.cmp(&b.id))
        });
        errors
    }

    /// C# `IsStructurallyClean(source, intrinsicSupport) =>
    /// Analyze(...).All(issue => issue.IsExternalDependency)`.
    pub fn is_structurally_clean(source: &str, intrinsic_support: &str) -> bool {
        Self::analyze(source, intrinsic_support)
            .iter()
            .all(|issue| issue.is_external_dependency)
    }
}

/// C# `ExternalDependencyDiagnostics`: the four ids `Analyze` classifies
/// as external-dependency (never masked in `AuditAssembly` — see module
/// docs).
pub fn external_dependency_diagnostics() -> HashSet<&'static str> {
    ["CS0012", "CS0234", "CS0246", "CS0400"]
        .into_iter()
        .collect()
}

fn issue_to_compilation(
    issue: CSharpSyntaxIssue,
    is_external_dependency: bool,
    file_path: String,
) -> CSharpCompilationIssue {
    CSharpCompilationIssue {
        id: issue.id,
        message: issue.message,
        line: issue.line,
        column: issue.column,
        is_external_dependency,
        file_path,
    }
}
