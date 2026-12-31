//! Port of `Khymics.Decompiler.Cli/Program.cs` (3,264 lines) — the `khymics`
//! binary's handler surface.
//!
//! User ruling (2026-12-14): argument parsing uses **clap (derive)** instead
//! of the C# manual `args[]` indexing. Mapping:
//! - Each C# verb (`Run` dispatch, L44) becomes a clap subcommand with typed
//!   positionals/flags mirroring the handler's expected arguments (defaults,
//!   required/optional, validation order) — see the `Command` enum.
//! - Differences from C# (accepted, per ruling): `--help`/`-h` and usage
//!   errors are clap-generated (exit 0 for help, 2 for parse errors) instead
//!   of the C# `PrintHelp()` text (kept in spirit via the crate `about` and
//!   per-subcommand help) and `ArgumentException` → `Main` catch (exit 1).
//!   Handler-level validation that clap cannot express (export's three
//!   calling forms, source-profile's `--all`/`--epochs` forms, selfaudit's
//!   trailing `fix`) still throws the C# Chinese usage text and exits 1,
//!   exactly like C#'s `Main` catch. `baseline` (C# `PrintBaseline`, L3071)
//!   remains an explicit subcommand printing the frozen baseline JSON.
//! - No-args invocation prints clap help to stdout and exits 0 (C#
//!   `args.Length == 0 → PrintHelp(); return 0`).
//!
//! Exit-code mapping (preserved from C# handlers):
//! - `0` success; `0` also when a handler's own gate passes (see below).
//! - `1` any uncaught error (C# `Main` catch prints `exception` to stderr).
//!   Clap parse errors exit `2` before dispatch (ruling-accepted difference).
//! - `2` audit findings: syntax-audit issues, compilation-audit internal
//!   errors, metadata-method no matches, fields type-not-found, metadata
//!   types missing in fields path, eh-audit detail undecodable LSDA,
//!   export per-method failures, selfaudit compile errors (sidecar seam).
//! - `3` metadata-members unreadable model, export missing member model /
//!   MetadataRegistration.types, decompile/cutover/core-status gate not
//!   accepted, benchmark decision not accepted.
//! - `4` metadata-members type-not-found; export `--strict-compile` with
//!   compile errors (sidecar seam).
//!
//! NOTE(port) seams (sidecar owns compilation loops per HANDOFF; never
//! fake-compiled here):
//! - `export` / `export-project`: the Roslyn stub-compile loop
//!   (`EmitStubRefsMemory` L1899 → `ExportStubReferences.Build/BuildStubSession/
//!   BuildSharedStubSession`, `ExportAccessWidening.Apply(workTrees, references)`,
//!   `ExportCompileFixes.Apply/Errors`, `SemanticNameSimplifier.Simplify`,
//!   peer `CSharpCompilation.Create(...).ToMetadataReference()`) is NOT run
//!   in-process. Assumed sidecar surface (to be wired by lead):
//!   `sidecar::export_compile::validate_and_fix(dir, options) -> { widened_count,
//!   fix_count, simplified_count, errors: Vec<String> }` operating on the
//!   exported `.cs` tree + stub references passed as paths. Until wired, the
//!   handler prints a NOTE(port) line to stderr, writes an empty
//!   `compile-errors.txt`, and reports 0 compile errors (the `.cs` tree,
//!   coverage report, project files and intrinsics are real).
//! - `selfaudit`: same seam; after the session/model checks (exit 3 paths
//!   preserved) it returns the NOTE(port) error instead of compiling.
//! - `widen` (`ExportAccessWidening.Apply(dir)`): no directory-level apply
//!   face has landed in `khymics-emit` (only `apply_to_stream`); returns the
//!   NOTE(port) error. Assumed surface: `sidecar::export_compile::widen(dir)
//!   -> usize` (declarations widened).
//! - Shell-emitter attribute catalog: `session.custom_attributes()` (the
//!   frontend `CustomAttributeCatalog`) is wrapped by
//!   `khymics_emit::shell_attribute_catalog_adapter::ShellAttributeCatalogAdapter`
//!   and passed to the shell emitter as `Arc<dyn IShellAttributeCatalog>`
//!   (C# passes the real catalog at Program.cs:1362,1662,1992).
//! - `export` parallelism: when `resolve_export_workers` yields more than
//!   one worker, roots fan out over scoped threads (512 MiB stacks), each
//!   with its own `create_parallel_worker()` session and emit-hooks scope;
//!   outcomes merge deterministically by root index. The single-worker
//!   path is byte-identical to the sequential loop.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use clap::{CommandFactory, Parser, Subcommand};
use sha2::{Digest, Sha256};

use khymics_core::ir::{MachineOpcode, SsaMethod, TypeConstraint};
use khymics_core::model::{CancellationToken, TypeKey};
use khymics_emit::csharp_compilation_audit::{CSharpCompilationAudit, CSharpCompilationIssue};
use khymics_emit::csharp_emitter::CSharpEmitter;
use khymics_emit::csharp_syntax_audit::CSharpSyntaxAudit;
use khymics_emit::csharp_type_shell_emitter::{
    Bodies, CSharpMethodBody, CSharpTypeShellEmitter, IShellAttributeCatalog,
};
use khymics_emit::export_project_writer::{self, ExportProjectOptions};
use khymics_emit::shell_attribute_catalog_adapter::ShellAttributeCatalogAdapter;
use khymics_frontend::binary::eh_frame_reader::EhFrameReader;
use khymics_frontend::binary::elf_image::ElfImage;
use khymics_frontend::binary::lsda_reader::LsdaCallSite;
use khymics_frontend::disasm::exarmo::ExarmoArm64Decoder;
use khymics_frontend::disasm::instruction_model::IInstructionDecoder;
use khymics_frontend::disasm::raw_arm64_decoder::RawArm64Decoder;
use khymics_frontend::metadata::fact_db::FactDb;
use khymics_frontend::metadata::global_metadata::GlobalMetadata;
use khymics_frontend::metadata::il2cpp_type_graph::Il2CppTypeGraph;
use khymics_frontend::metadata::metadata_codec;
use khymics_frontend::metadata::metadata_member_reader;
use khymics_frontend::metadata::metadata_members::{
    MetadataMemberModel, MetadataMethodMember, MetadataTypeMembers,
};
use khymics_frontend::metadata::metadata_type_naming::MetadataTypeNaming;
use khymics_frontend::profiles::compiled_layout_lookup::CompiledLayoutLookup;
use khymics_frontend::profiles::il2cpp_runtime_layout::Il2CppRuntimeLayout;
use khymics_frontend::profiles::portable_registration_layout::PortableRegistrationLayout;
use khymics_frontend::profiles::source_profile_generator::SourceProfileGenerator;
use khymics_frontend::profiles::source_profile_json::SourceProfileJson;
use khymics_frontend::profiles::source_profile_models::SourceProfileBundle;
use khymics_frontend::profiles::unity_version_comparer::UnityVersionComparer;
use khymics_passes::semantics::delegate_types::{DelegateTypes, IDelegateTypeLookup};
use khymics_passes::semantics::display_class_lambda_folding::DisplayClassLambdaFolding;
use khymics_passes::semantics::semantic_dump::SemanticDump;
use khymics_passes::semantics::semantic_resolvers::IInstanceFieldLookup;
use khymics_passes::semantics::unknown_call_census::UnknownCallCensus;
use khymics_passes::structuring::structured_ast::{StructuredStatement, StructuringFallback};
use khymics_passes::structuring::unreachable_block_census::UnreachableBlockCensus;
use khymics_pipeline::benchmarking::benchmark_report_writer::BenchmarkReportWriter;
use khymics_pipeline::benchmarking::layered_benchmark_runner::{
    BenchmarkGameConfiguration, LayeredBenchmarkRunner,
};
use khymics_pipeline::compatibility::legacy_ir_importer::LegacyIrImporter;
use khymics_pipeline::pipeline::native_decompiler_session::NativeDecompilerSession;
use khymics_pipeline::pipeline::runner_wiring::{RealBenchmarkPreparation, RealPipelineFactory};
use khymics_pipeline::verification::benchmark_artifacts::BenchmarkArtifacts;
use khymics_pipeline::verification::core_cutover::{CoreCutover, DecompilerCore};
use khymics_pipeline::verification::cutover_gate::{CutoverGate, Sha256Provider};

use crate::input_package_resolver::ResolvedGameInput;

/// C# `ExportMethodTimeBudget`（L29）：导出时单个方法的时间预算（5 分钟）。
const EXPORT_METHOD_TIME_BUDGET_SECS: f64 = 300.0;
/// C# 会话默认 `MaximumMethodBytes`（64K，见 `new_with_paths` 文档面）。
const DEFAULT_MAXIMUM_METHOD_BYTES: i32 = 64 * 1024;
const DEFAULT_IMAGE: &str = "Assembly-CSharp.dll";

/// Real SHA-256 provider over the workspace `sha2` crate (assignment wiring:
/// the same instance feeds `RealBenchmarkPreparation` and
/// `LayeredBenchmarkRunner`, and the verification entry points below).
pub struct RealSha256Provider;

impl Sha256Provider for RealSha256Provider {
    fn sha256(&self, data: &[u8]) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(data);
        hasher.finalize().into()
    }
}

fn sha256_hex_upper(data: &[u8]) -> String {
    let digest = RealSha256Provider.sha256(data);
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        out.push_str(&format!("{byte:02X}"));
    }
    out
}

// ---------------------------------------------------------------------------
// clap surface (C# `Run` dispatch → subcommands)
// ---------------------------------------------------------------------------

#[derive(Parser)]
#[command(
    name = "khymics",
    version,
    about = "Khymics.Decompiler — IL2CPP decompiler for ARM64, ARM32 and x64 (Unity 2020–6000)",
    long_about = "Khymics.Decompiler — native IL2CPP decompiler supporting ARM64 (AArch64), ARM32 (AArch32) and x64 (SysV/Win64) binaries.\n\nUse 'khymics export' to decompile a whole game (APK/AAB/XAPK/ZIP/game directory, or raw ELF + metadata), or the diagnostic subcommands to inspect metadata, profiles, exceptions and individual methods.",
    after_help = "EXAMPLES:\n  khymics export game.apk out\n  khymics export game.apk out all auto\n  khymics export libil2cpp.so global-metadata.dat out Assembly-CSharp.dll auto\n  khymics export libil2cpp.so global-metadata.dat script.json out Assembly-CSharp.dll 6000.2.15.profile.json\n  khymics native-decompile libil2cpp.so global-metadata.dat script.json 0x123456 out.cs\n\nRun 'khymics <COMMAND> --help' for command-specific arguments."
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Import a Python IR schema v1 file and emit C#, facts, and diagnostic sidecars.
    #[command(alias = "legacy")]
    LegacyEmit {
        /// LiftedMethod.json
        input: String,
        /// Output directory
        output_dir: String,
    },
    /// Check Roslyn-style syntax diagnostics using the khymics-emit token audit.
    SyntaxAudit {
        /// C# source file
        file: String,
    },
    /// Report compilation errors, separating external reference issues from emitter defects.
    CompilationAudit {
        /// C# source file or directory
        target: String,
        /// Il2CppIntrinsics.g.cs
        intrinsics: String,
    },
    /// Look up metadata method facts by token and method name.
    #[command(alias = "method")]
    MetadataMethod {
        /// global-metadata.dat
        metadata: String,
        /// Method token (0x… or decimal)
        token: String,
        /// Method name
        method_name: String,
    },
    /// Generate a portable runtime profile for a Unity version from an il2cpp source tree.
    #[command(alias = "profile")]
    SourceProfile {
        /// Scan all versions (source root remains this positional argument in --all/--epochs mode)
        #[arg(long)]
        all: bool,
        /// Scan and deduplicate layout epochs
        #[arg(long)]
        epochs: bool,
        /// il2cpp source root
        source_root: String,
        /// Unity version (single mode) or output directory (--all/--epochs mode)
        unity_version_or_output_dir: String,
        /// Output profile.json path (single mode)
        output: Option<String>,
    },
    /// Disassemble a range of instructions (diagnostic).
    #[command(alias = "disassemble")]
    Disasm {
        elf: String,
        /// Start address (0x…)
        start: String,
        /// Instruction count
        count: String,
    },
    /// Print instance fields resolvable by offset for a type (diagnostic).
    Fields {
        elf: String,
        metadata: String,
        script: String,
        /// Full type name
        type_full_name: String,
        /// profile.json or none
        profile: Option<String>,
    },
    /// Audit exception metadata (.eh_frame / LSDA) in an image.
    #[command(alias = "exceptions")]
    EhAudit {
        elf: String,
        script: String,
        /// Image name
        image_name: Option<String>,
        /// Method address (prints per-method detail when given)
        address: Option<String>,
    },
    /// Trace every memory access in a method to its effective address.
    #[command(alias = "usage")]
    UsageProbe {
        elf: String,
        metadata: String,
        script: String,
        /// Address
        address: String,
        /// Image name
        image_name: Option<String>,
        /// source-profile.json
        profile: Option<String>,
    },
    /// Census call targets across the corpus, grouped by target section.
    #[command(alias = "calls")]
    ResolveAudit {
        elf: String,
        metadata: String,
        script: String,
        /// Image name
        image_name: Option<String>,
        /// source-profile.json or none
        profile: Option<String>,
        /// Maximum number of methods
        limit: Option<i32>,
    },
    /// Decompile a single method from an IL2CPP binary and metadata, emitting C# and sidecars.
    #[command(alias = "decompile-native")]
    NativeDecompile {
        elf: String,
        metadata: String,
        script: String,
        /// Address or token:value
        selector: String,
        /// Output .cs path
        output: String,
        /// Image name
        image_name: Option<String>,
        /// source-profile.json
        profile: Option<String>,
        /// CodeRegistration|auto
        code_registration: Option<String>,
        /// MetadataRegistration|auto
        metadata_registration: Option<String>,
        /// runtime-facts.json
        runtime_facts: Option<String>,
    },
    /// Export a whole image by type (three calling forms; see --help / README).
    #[command(name = "export", alias = "export-project")]
    Export {
        /// Allow lossy heuristic fallbacks (default is SafeOnly, preserving semantics)
        #[arg(long)]
        allow_lossy_fixes: bool,
        /// Emit block-scoped namespaces (compatible with Unity 2020–2021 / C# 9)
        #[arg(long)]
        block_scoped_namespaces: bool,
        /// Emit only .cs sources; skip .csproj / .asmdef / .sln / Refs/Il2CppStubs.dll
        #[arg(long)]
        no_project_files: bool,
        /// Exit with code 4 when any compilation error remains
        #[arg(long)]
        strict_compile: bool,
        /// Per-method decompilation time budget in seconds (default 300)
        #[arg(long)]
        method_budget: Option<f64>,
        /// Positional arguments (mode auto-detected: one-shot / no-dump / classic; see --help)
        #[arg(num_args = 0.., value_name = "ARGS...")]
        inputs: Vec<String>,
    },
    /// Apply accessibility widening to an existing export directory.
    Widen {
        /// Export directory
        output_dir: String,
    },
    /// Compile an existing export directory against this game's own metadata (audit).
    #[command(name = "selfaudit", alias = "self-audit")]
    SelfAudit {
        elf: String,
        metadata: String,
        /// script.json or none
        script: String,
        /// Export directory
        output_dir: String,
        /// Image name
        image_name: String,
        /// profile|auto|none
        profile: String,
        /// fix (optional trailing positional, equivalent to --fix)
        fix: Option<String>,
        /// Run export post-processing first (accessibility widening + compile diagnostics)
        #[arg(long = "fix")]
        fix_flag: bool,
        /// Allow lossy fixes
        #[arg(long)]
        allow_lossy_fixes: bool,
        /// Block-scoped namespaces
        #[arg(long)]
        block_scoped_namespaces: bool,
    },
    /// Dump metadata member table stats and raw member indices for a type.
    #[command(alias = "members")]
    MetadataMembers {
        /// global-metadata.dat
        metadata: String,
        /// Full type name
        type_full_name: Option<String>,
        /// ELF image (used only for size placeholder; member tables come from metadata)
        elf: Option<String>,
    },
    /// Production entry: decompile one method after frozen cutover gates pass.
    Decompile {
        /// benchmark.json
        benchmark: String,
        /// cutover.json
        cutover: String,
        elf: String,
        metadata: String,
        script: String,
        /// Address or token:value
        selector: String,
        /// Output .cs path
        output: String,
        /// Image name
        image_name: String,
        /// source-profile.json
        profile: String,
        /// CodeRegistration|auto
        code_registration: Option<String>,
        /// MetadataRegistration|auto
        metadata_registration: Option<String>,
        /// runtime-facts.json
        runtime_facts: Option<String>,
    },
    /// Print the frozen cutover baseline JSON.
    Baseline,
    /// Run the layered benchmark and write a report.
    Benchmark {
        /// Config JSON
        config: String,
        /// Result JSON
        result: String,
    },
    /// Evaluate cutover and write the manifest.
    Cutover {
        /// Result JSON
        result: String,
        /// Cutover manifest JSON
        manifest: String,
    },
    /// Print the current default core (csharp / python-oracle).
    #[command(alias = "status")]
    CoreStatus {
        /// Result JSON
        result: String,
        /// Cutover manifest JSON
        manifest: String,
    },
}

/// Entry point called from `main.rs` (C# `Main`, L31): dispatch, and map any
/// handler error to stderr + exit 1 like the C# catch-all.
pub fn run() -> i32 {
    if std::env::args_os().count() <= 1 {
        // C#: args.Length == 0 → PrintHelp(); return 0.
        let mut cmd = Cli::command();
        let _ = cmd.print_help();
        println!();
        return 0;
    }
    let cli = Cli::parse();
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| dispatch(cli.command)));
    match outcome {
        Ok(Ok(code)) => code,
        Ok(Err(message)) => {
            eprintln!("{message}");
            1
        }
        Err(payload) => {
            if let Some(text) = payload.downcast_ref::<&str>() {
                eprintln!("{text}");
            } else if let Some(text) = payload.downcast_ref::<String>() {
                eprintln!("{text}");
            } else {
                eprintln!("Unexpected panic in worker thread.");
            }
            1
        }
    }
}

fn dispatch(command: Command) -> Result<i32, String> {
    match command {
        Command::LegacyEmit { input, output_dir } => legacy_emit(&input, &output_dir),
        Command::SyntaxAudit { file } => syntax_audit(&file),
        Command::CompilationAudit { target, intrinsics } => compilation_audit(&target, &intrinsics),
        Command::MetadataMethod {
            metadata,
            token,
            method_name,
        } => metadata_method(&metadata, &token, &method_name),
        Command::SourceProfile {
            all,
            epochs,
            source_root,
            unity_version_or_output_dir,
            output,
        } => source_profile(
            all,
            epochs,
            &source_root,
            &unity_version_or_output_dir,
            output.as_deref(),
        ),
        Command::Disasm { elf, start, count } => disassemble(&elf, &start, &count),
        Command::Fields {
            elf,
            metadata,
            script,
            type_full_name,
            profile,
        } => fields(
            &elf,
            &metadata,
            &script,
            &type_full_name,
            profile.as_deref(),
        ),
        Command::EhAudit {
            elf,
            script,
            image_name,
            address,
        } => exception_audit(&elf, &script, image_name.as_deref(), address.as_deref()),
        Command::UsageProbe {
            elf,
            metadata,
            script,
            address,
            image_name,
            profile,
        } => usage_probe(
            &elf,
            &metadata,
            &script,
            &address,
            image_name.as_deref(),
            profile.as_deref(),
        ),
        Command::ResolveAudit {
            elf,
            metadata,
            script,
            image_name,
            profile,
            limit,
        } => resolve_audit(
            &elf,
            &metadata,
            &script,
            image_name.as_deref(),
            profile.as_deref(),
            limit,
        ),
        Command::NativeDecompile {
            elf,
            metadata,
            script,
            selector,
            output,
            image_name,
            profile,
            code_registration,
            metadata_registration,
            runtime_facts,
        } => native_decompile(&NativeDecompileArgs {
            elf: &elf,
            metadata: &metadata,
            script: Some(&script),
            selector: &selector,
            output: &output,
            image_name: image_name.as_deref().unwrap_or(DEFAULT_IMAGE),
            profile: profile.as_deref(),
            code_registration: code_registration.as_deref(),
            metadata_registration: metadata_registration.as_deref(),
            runtime_facts: runtime_facts.as_deref(),
        }),
        Command::Export {
            allow_lossy_fixes,
            block_scoped_namespaces,
            no_project_files,
            strict_compile,
            method_budget,
            inputs,
        } => export_project(ExportCli {
            allow_lossy_fixes,
            block_scoped_namespaces,
            emit_project_files: !no_project_files,
            strict_compile,
            method_budget_secs: validate_method_budget(method_budget)?,
            inputs,
        }),
        Command::Widen { output_dir } => widen_export(&output_dir),
        Command::SelfAudit {
            elf,
            metadata,
            script,
            output_dir,
            image_name,
            profile,
            fix,
            fix_flag,
            allow_lossy_fixes,
            block_scoped_namespaces,
        } => self_audit(SelfAuditArgs {
            elf: &elf,
            metadata: &metadata,
            script: &script,
            output_dir: &output_dir,
            image_name: &image_name,
            profile: &profile,
            fix_positional: fix.as_deref(),
            run_fix_flag: fix_flag,
            allow_lossy_fixes,
            block_scoped_namespaces,
        }),
        Command::MetadataMembers {
            metadata,
            type_full_name,
            elf: _elf,
        } => metadata_members(&metadata, type_full_name.as_deref()),
        Command::Decompile {
            benchmark,
            cutover,
            elf,
            metadata,
            script,
            selector,
            output,
            image_name,
            profile,
            code_registration,
            metadata_registration,
            runtime_facts,
        } => decompile_gated(DecompileGateArgs {
            benchmark: &benchmark,
            cutover: &cutover,
            elf: &elf,
            metadata: &metadata,
            script: &script,
            selector: &selector,
            output: &output,
            image_name: &image_name,
            profile: &profile,
            code_registration: code_registration.as_deref(),
            metadata_registration: metadata_registration.as_deref(),
            runtime_facts: runtime_facts.as_deref(),
        }),
        Command::Baseline => print_baseline(),
        Command::Benchmark { config, result } => run_benchmark(&config, &result),
        Command::Cutover { result, manifest } => cutover(&result, &manifest),
        Command::CoreStatus { result, manifest } => core_status(&result, &manifest),
    }
}

// ---------------------------------------------------------------------------
// 小工具（C# ParseUnsigned / ParseOptionalUnsigned / SafeName / 路径）
// ---------------------------------------------------------------------------

/// C# `ParseUnsigned` (L3150): trim, optional `0x` hex prefix, else decimal.
fn parse_unsigned(text: &str) -> Result<u64, String> {
    let normalized = text.trim();
    if let Some(hex) = normalized
        .strip_prefix("0x")
        .or_else(|| normalized.strip_prefix("0X"))
    {
        u64::from_str_radix(hex, 16).map_err(|e| e.to_string())
    } else {
        normalized.parse::<u64>().map_err(|e| e.to_string())
    }
}

/// C# `ParseOptionalUnsigned` (L3216): `auto` → None.
fn parse_optional_unsigned(text: &str) -> Result<Option<u64>, String> {
    if text.eq_ignore_ascii_case("auto") {
        Ok(None)
    } else {
        parse_unsigned(text).map(Some)
    }
}

fn read_text(path: &str) -> Result<String, String> {
    std::fs::read_to_string(path).map_err(|e| e.to_string())
}

fn write_text(path: &Path, text: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    std::fs::write(path, text).map_err(|e| e.to_string())
}

/// 词法版 `Path.GetFullPath`（不要求路径已存在）。
fn full_path(path: &str) -> PathBuf {
    let raw = Path::new(path);
    let absolute: PathBuf = if raw.is_absolute() {
        raw.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(raw)
    };
    let mut out = PathBuf::new();
    for part in absolute.components() {
        use std::path::Component;
        match part {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn flush_stdout() {
    let _ = std::io::stdout().flush();
}

/// C# `SafeName` (L3147) → `ExportProjectWriter.SafeFileName(value)`。
fn safe_name(value: &str) -> String {
    export_project_writer::safe_file_name(Some(value), "Unknown")
}

fn script_none<'a>(value: &'a str) -> Option<&'a str> {
    if value.eq_ignore_ascii_case("none") {
        None
    } else {
        Some(value)
    }
}

/// C# `ParseProfileArg` (L1596): 空/auto → "auto"，none → None，其余原样。
fn parse_profile_arg(value: Option<&str>) -> Option<String> {
    match value {
        None => Some("auto".to_string()),
        Some(v) if v.trim().is_empty() || v.eq_ignore_ascii_case("auto") => {
            Some("auto".to_string())
        }
        Some(v) if v.eq_ignore_ascii_case("none") => None,
        Some(v) => Some(v.to_string()),
    }
}

fn is_script_json_arg(arg: &str) -> bool {
    arg.eq_ignore_ascii_case("none") || arg.to_lowercase().ends_with(".json")
}

struct SessionSpec {
    elf: String,
    metadata: String,
    script: Option<String>,
    image_name: String,
    profile: Option<String>,
    code_registration: Option<u64>,
    metadata_registration: Option<u64>,
    runtime_facts: Option<String>,
    allow_empty_image: bool,
}

impl SessionSpec {
    fn simple(elf: &str, metadata: &str, script: Option<&str>, image_name: &str) -> Self {
        Self {
            elf: elf.to_string(),
            metadata: metadata.to_string(),
            script: script.map(str::to_string),
            image_name: image_name.to_string(),
            profile: None,
            code_registration: None,
            metadata_registration: None,
            runtime_facts: None,
            allow_empty_image: false,
        }
    }

    fn open(&self) -> Result<Arc<NativeDecompilerSession>, String> {
        NativeDecompilerSession::new(
            &self.elf,
            &self.metadata,
            self.script.as_deref(),
            &self.image_name,
            DEFAULT_MAXIMUM_METHOD_BYTES,
            self.profile.as_deref(),
            self.code_registration,
            self.metadata_registration,
            self.runtime_facts.as_deref(),
            self.allow_empty_image,
        )
        .map_err(|e| e.to_string())
    }
}

/// 进程级单定时器线程：所有 `BudgetGuard` 共用一个按截止时间排序的队列。
/// 此前每个方法都 spawn 一个 OS 线程 + mpsc 通道（默认预算 300s 时永不超时，
/// 仍然每次方法创建/销毁线程）；现在注册/注销只是一次小锁 + 堆操作。
struct BudgetTimerState {
    deadlines: BinaryHeap<Reverse<(Instant, u64)>>,
    tokens: HashMap<u64, CancellationToken>,
    next_id: u64,
}

struct BudgetTimer {
    state: Mutex<BudgetTimerState>,
    wake: Condvar,
}

impl BudgetTimer {
    fn global() -> &'static Arc<BudgetTimer> {
        static TIMER: OnceLock<Arc<BudgetTimer>> = OnceLock::new();
        TIMER.get_or_init(|| {
            let timer = Arc::new(BudgetTimer {
                state: Mutex::new(BudgetTimerState {
                    deadlines: BinaryHeap::new(),
                    tokens: HashMap::new(),
                    next_id: 0,
                }),
                wake: Condvar::new(),
            });
            let worker = timer.clone();
            let _ = std::thread::Builder::new()
                .name("khymics-budget-timer".into())
                .spawn(move || budget_timer_loop(&worker));
            timer
        })
    }

    fn register(&'static self, deadline: Instant, token: CancellationToken) -> u64 {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.next_id += 1;
        let id = state.next_id;
        state.tokens.insert(id, token);
        state.deadlines.push(Reverse((deadline, id)));
        self.wake.notify_all();
        id
    }

    fn cancel_registration(&self, id: u64) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.tokens.remove(&id);
    }
}

fn budget_timer_loop(timer: &BudgetTimer) {
    let mut state = timer
        .state
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    loop {
        let Some(&Reverse((deadline, id))) = state.deadlines.peek() else {
            state = timer
                .wake
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            continue;
        };
        let now = Instant::now();
        if deadline <= now {
            state.deadlines.pop();
            // 守卫已 drop 的条目不在 tokens 里：静默跳过（不取消）。
            let token = state.tokens.remove(&id);
            drop(state);
            if let Some(token) = token {
                token.cancel();
            }
            state = timer
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            continue;
        }
        let (next, _) = timer
            .wake
            .wait_timeout(state, deadline - now)
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state = next;
    }
}

/// 单方法时间预算令牌（C# `new CancellationTokenSource(methodBudget)`）：
/// 守卫存活期内到时自动取消；守卫提前 drop 时注销登记（不再触发）。
struct BudgetGuard {
    token: CancellationToken,
    _registration: Option<(u64, &'static Arc<BudgetTimer>)>,
}

impl BudgetGuard {
    fn new(secs: f64) -> Self {
        let token = CancellationToken::new();
        if !(secs > 0.0) || !secs.is_finite() {
            return Self {
                token,
                _registration: None,
            };
        }
        // `Duration::from_secs_f64` panics on overflow/negative/NaN; the
        // caller-side validation (`validate_method_budget`) already rejects
        // non-finite, non-positive and > TimeSpan::MAX values, but keep the
        // guard total anyway: an unrepresentable budget degrades to
        // "no timeout" instead of panicking mid-export.
        let wait = match Duration::try_from_secs_f64(secs) {
            Ok(wait) => wait,
            Err(_) => {
                return Self {
                    token,
                    _registration: None,
                };
            }
        };
        let Some(deadline) = Instant::now().checked_add(wait) else {
            return Self {
                token,
                _registration: None,
            };
        };
        let timer = BudgetTimer::global();
        let id = timer.register(deadline, token.clone());
        Self {
            token,
            _registration: Some((id, timer)),
        }
    }
}

impl Drop for BudgetGuard {
    fn drop(&mut self) {
        if let Some((id, timer)) = self._registration.take() {
            timer.cancel_registration(id);
        }
    }
}

// ---------------------------------------------------------------------------
// legacy-emit / syntax-audit / compilation-audit
// ---------------------------------------------------------------------------

fn legacy_emit(input: &str, output_dir: &str) -> Result<i32, String> {
    let imported = LegacyIrImporter::import_file(input)?;
    let emitter = CSharpEmitter::new(None, None, None, None, None);
    let emitted = emitter.emit(&imported.structured);
    let output = full_path(output_dir);
    std::fs::create_dir_all(&output).map_err(|e| e.to_string())?;

    let method = &imported.structured.method;
    let stem = safe_name(&format!("{}_{}", method.declaring_type.name, method.name));
    let cs_path = output.join(format!("{stem}.cs"));
    write_text(&cs_path, &emitted.source)?;
    write_text(
        &output.join("Il2CppIntrinsics.g.cs"),
        &emitted.intrinsic_support,
    )?;
    write_text(
        &output.join(format!("{stem}.facts.json")),
        &emitted.facts_json,
    )?;
    write_text(
        &output.join(format!("{stem}.diagnostics.json")),
        &emitted.diagnostics_json,
    )?;
    println!("{}", cs_path.display());
    Ok(0)
}

fn syntax_audit(file: &str) -> Result<i32, String> {
    let issues = CSharpSyntaxAudit::analyze(&read_text(file)?);
    for issue in &issues {
        println!(
            "{} {}:{} {}",
            issue.id, issue.line, issue.column, issue.message
        );
    }
    Ok(if issues.is_empty() { 0 } else { 2 })
}

fn compilation_audit_report(issues: &[CSharpCompilationIssue]) -> i32 {
    for issue in issues {
        println!(
            "{} {}:{} {} {}",
            issue.id,
            issue.line,
            issue.column,
            if issue.is_external_dependency {
                "external"
            } else {
                "internal"
            },
            issue.message
        );
    }
    if issues.iter().all(|i| i.is_external_dependency) {
        0
    } else {
        2
    }
}

fn compilation_audit(target: &str, intrinsics_path: &str) -> Result<i32, String> {
    let intrinsics = read_text(intrinsics_path)?;
    if !Path::new(target).is_dir() {
        return Ok(compilation_audit_report(&CSharpCompilationAudit::analyze(
            &read_text(target)?,
            &intrinsics,
        )));
    }

    // 逐文件审计（C# L137-145 原样）：排除 Il2CppIntrinsics.g.cs 本身。
    let intrinsics_full = full_path(intrinsics_path);
    let mut files: Vec<PathBuf> = Vec::new();
    collect_cs_files(Path::new(target), &mut files);
    files.retain(|file| {
        let full = full_path(&file.to_string_lossy());
        let name = file
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        !path_eq_ignore_case(&full, &intrinsics_full)
            && !name.eq_ignore_ascii_case("Il2CppIntrinsics.g.cs")
    });
    files.sort_by(|a, b| a.to_string_lossy().cmp(&b.to_string_lossy()));

    let mut clean = 0usize;
    let mut internal_failures: BTreeMap<String, i32> = BTreeMap::new();
    let mut offenders: Vec<String> = Vec::new();
    for file in &files {
        let text = std::fs::read_to_string(file).map_err(|e| e.to_string())?;
        let issues = CSharpCompilationAudit::analyze(&text, &intrinsics);
        let internals: Vec<&CSharpCompilationIssue> = issues
            .iter()
            .filter(|issue| !issue.is_external_dependency)
            .collect();
        if internals.is_empty() {
            clean += 1;
            continue;
        }
        for issue in &internals {
            *internal_failures.entry(issue.id.clone()).or_insert(0) += 1;
        }
        let file_name = file
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        offenders.push(format!(
            "{}: {} {}",
            file_name, internals[0].id, internals[0].message
        ));
    }

    let ratio = if files.is_empty() {
        0.0
    } else {
        clean as f64 / files.len() as f64
    };
    println!(
        "{}/{} files have no internal emitter errors ({:.2}%)",
        clean,
        files.len(),
        ratio * 100.0
    );
    let mut failures: Vec<(&String, &i32)> = internal_failures.iter().collect();
    failures.sort_by(|a, b| b.1.cmp(a.1));
    for (id, count) in failures {
        println!("  {id}: {count}");
    }
    for offender in &offenders {
        println!("    {offender}");
    }
    Ok(if clean == files.len() { 0 } else { 2 })
}

fn collect_cs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(_) => return,
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_cs_files(&path, out);
        } else if path
            .extension()
            .map(|e| e.eq_ignore_ascii_case("cs"))
            .unwrap_or(false)
        {
            out.push(path);
        }
    }
}

fn path_eq_ignore_case(a: &Path, b: &Path) -> bool {
    a.to_string_lossy()
        .eq_ignore_ascii_case(&b.to_string_lossy())
}

// ---------------------------------------------------------------------------
// metadata-method / fields / metadata-members
// ---------------------------------------------------------------------------

fn metadata_method(
    metadata_path: &str,
    token_text: &str,
    method_name: &str,
) -> Result<i32, String> {
    let metadata = GlobalMetadata::load(Path::new(metadata_path)).map_err(|e| e.to_string())?;
    let mut facts = FactDb::new();
    metadata_codec::create(&metadata)
        .map_err(|e| e.to_string())?
        .populate_fact_db(&mut facts);
    let token = u32::try_from(parse_unsigned(token_text)?)
        .map_err(|_| "token is out of uint range.".to_string())?;

    let mut matches: Vec<_> = facts
        .methods()
        .values()
        .filter(|method| method.value.token == Some(token) && method.value.name == method_name)
        .collect();
    matches.sort_by_key(|method| method.value.index);

    for method in &matches {
        let owner = facts
            .types()
            .get(&method.value.declaring_type_index)
            .ok_or_else(|| {
                format!(
                    "KeyNotFoundException: type index {} is not in FactDb.",
                    method.value.declaring_type_index
                )
            })?;
        println!(
            "{} {}.{} assembly={} confidence={:?} return={}",
            method.value.index,
            owner.value.namespace,
            owner.value.name,
            owner.value.assembly_name,
            method.confidence,
            method
                .value
                .return_type_index
                .map(|v| v.to_string())
                .unwrap_or_else(|| "?".to_string())
        );
        let names = &method.value.parameter_names;
        let types = &method.value.parameter_type_indices;
        for (index, name) in names.iter().enumerate() {
            let type_index = types.get(index).copied().unwrap_or(-1);
            println!("  parameter {index} {name} type_index={type_index}");
        }
    }
    Ok(if matches.is_empty() { 2 } else { 0 })
}

fn fields(
    elf: &str,
    metadata: &str,
    script: &str,
    wanted: &str,
    profile: Option<&str>,
) -> Result<i32, String> {
    let mut spec = SessionSpec::simple(elf, metadata, script_none(script), DEFAULT_IMAGE);
    // C# `Fields` compares with ordinal `!= "none"` (case-sensitive):
    // "NONE" is passed through as a literal profile path there.
    spec.profile = match profile {
        Some(p) if p != "none" => Some(p.to_string()),
        _ => None,
    };
    let session = spec.open()?;
    let facts = session.facts().clone();
    let lookup = session.adapters().clone();

    let mut ordered: Vec<_> = facts.types().iter().collect();
    ordered.sort_by_key(|(key, _)| **key);
    for (_, entry) in ordered {
        let ty = &entry.value;
        let full_name = if ty.namespace.is_empty() {
            ty.name.clone()
        } else {
            format!("{}.{}", ty.namespace, ty.name)
        };
        if full_name != wanted {
            continue;
        }
        let key = TypeKey::new(
            ty.assembly_name.clone(),
            ty.namespace.clone(),
            ty.name.clone(),
        );
        println!("Type {full_name} (resolvable in offsets 0..512):");
        let mut found = 0;
        for offset in 0..=512i64 {
            if let Some(binding) = lookup.find_instance_field(&key, offset, None) {
                println!(
                    "  off={offset} → {} ({}) {}",
                    binding.key.name,
                    binding.key.declaring_type,
                    SemanticDump::type_name(&binding.ty)
                );
                found += 1;
            }
        }
        println!("  {found} offset hits total");
        return Ok(0);
    }
    eprintln!("Type not found: {wanted}");
    Ok(2)
}

fn metadata_members(metadata_path: &str, wanted: Option<&str>) -> Result<i32, String> {
    let metadata = GlobalMetadata::load(Path::new(metadata_path)).map_err(|e| e.to_string())?;
    let (model, reason) = metadata_member_reader::try_read_with_reason(&metadata);
    let Some(model) = model else {
        eprintln!("Unable to read complete member table: {reason}");
        return Ok(3);
    };
    println!("metadata version {}", model.version);
    println!(
        "types={} methods={} fields={} parameters={} properties={} events={} images={} nested={} interfaces={} genericContainers={} genericParameters={}",
        model.types.len(),
        model.methods.len(),
        model.fields.len(),
        model.parameters.len(),
        model.properties.len(),
        model.events.len(),
        model.images.len(),
        model.nested_type_indices.len(),
        model.interface_type_indices.len(),
        model.generic_containers.len(),
        model.generic_parameters.len()
    );
    for image in &model.images {
        println!(
            "  image {}: {} types=[{},{})",
            image.index,
            image.name,
            image.type_start,
            image.type_start + image.type_count
        );
    }
    let Some(wanted) = wanted else {
        return Ok(0);
    };
    let Some(target) = model.types.iter().find(|ty| ty.full_name() == wanted) else {
        eprintln!("No such type: {wanted}");
        return Ok(4);
    };
    println!(
        "{} #{} flags=0x{:X} bitfield=0x{:X} parent(typeIndex)={} generic={}",
        target.full_name(),
        target.index,
        target.flags,
        target.bitfield,
        target.parent_type_index,
        target.generic_container_index
    );
    for index in range_indices(&target.fields) {
        if let Some(field) = model.fields.get(index as usize) {
            println!(
                "  field {} {} typeIndex={}",
                field.index, field.name, field.type_index
            );
        }
    }
    for index in range_indices(&target.methods) {
        if let Some(method) = model.methods.get(index as usize) {
            println!(
                "  method {} {} flags=0x{:X} return={} params={}+{} token=0x{:X}",
                method.index,
                method.name,
                method.flags,
                method.return_type_index,
                method.parameter_start,
                method.parameter_count,
                method.token
            );
            for slot in 0..method.parameter_count {
                let pindex = method.parameter_start + slot;
                if pindex >= 0 {
                    if let Some(parameter) = model.parameters.get(pindex as usize) {
                        println!(
                            "    param {pindex} '{}' typeIndex={} token=0x{:X}",
                            parameter.name, parameter.type_index, parameter.token
                        );
                    }
                }
            }
        }
    }
    Ok(0)
}

fn range_indices(
    range: &khymics_frontend::metadata::metadata_members::DefinitionRange,
) -> Vec<i32> {
    let end = range.end().unwrap_or(range.start);
    (range.start..end).collect()
}

// ---------------------------------------------------------------------------
// source-profile
// ---------------------------------------------------------------------------

fn profile_epoch_fingerprint(profile: &SourceProfileBundle) -> String {
    const TRACKED: &[&str] = &[
        "Il2CppCodeRegistration",
        "Il2CppMetadataRegistration",
        "Il2CppCodeGenModule",
        "Il2CppTokenRangePair",
        "Il2CppRGCTXDefinition",
        "Il2CppFieldRef",
        "Il2CppClass",
        "MethodInfo",
        "Il2CppObject",
        "Il2CppDelegate",
        "Il2CppMulticastDelegate",
        "Il2CppArray",
        "Il2CppString",
        "FieldInfo",
        "Il2CppDefaults",
        "Il2CppType",
        "Il2CppRuntimeInterfaceOffsetPair",
    ];
    let mut sb = format!(
        "md={}|epoch={}",
        profile.metadata_version, profile.helper.codegen_epoch
    );
    for name in TRACKED {
        let layout = CompiledLayoutLookup::find(Some(&profile.compiled_layouts), name);
        sb.push('|');
        sb.push_str(name);
        sb.push('=');
        let Some(layout) = layout else {
            sb.push_str("null");
            continue;
        };
        sb.push_str(&layout.size.to_string());
        sb.push('{');
        let mut fields: Vec<(&String, &u64)> = layout.fields.iter().collect();
        fields.sort_by(|a, b| a.0.cmp(b.0));
        for (field, offset) in fields {
            sb.push_str(field);
            sb.push(':');
            sb.push_str(&offset.to_string());
            sb.push(',');
        }
        sb.push('}');
    }
    sb
}

fn source_profile(
    all: bool,
    epochs: bool,
    source_root: &str,
    second: &str,
    output: Option<&str>,
) -> Result<i32, String> {
    let generator = SourceProfileGenerator::new();
    if all || epochs {
        if output.is_some() {
            return Err(source_profile_usage());
        }
        let out_dir = full_path(second);
        std::fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
        let scan = generator
            .scan(Path::new(source_root))
            .map_err(|e| e.to_string())?;
        let scanned_total = scan.profiles.len();
        let mut selected: Vec<SourceProfileBundle> = scan.profiles.clone();
        if epochs {
            let mut groups: Vec<(String, Vec<SourceProfileBundle>)> = Vec::new();
            for profile in scan.profiles {
                let fp = profile_epoch_fingerprint(&profile);
                match groups.iter_mut().find(|(key, _)| *key == fp) {
                    Some((_, members)) => members.push(profile),
                    None => groups.push((fp, vec![profile])),
                }
            }
            selected = groups
                .into_iter()
                .map(|(_, mut members)| {
                    members.sort_by(|a, b| {
                        let a_stable =
                            UnityVersionComparer::is_stable_release(Some(&a.unity_version));
                        let b_stable =
                            UnityVersionComparer::is_stable_release(Some(&b.unity_version));
                        b_stable.cmp(&a_stable).then_with(|| {
                            UnityVersionComparer::compare(
                                Some(&b.unity_version),
                                Some(&a.unity_version),
                            )
                        })
                    });
                    members.into_iter().next().expect("group non-empty")
                })
                .collect();
            selected.sort_by(|a, b| {
                a.metadata_version.cmp(&b.metadata_version).then_with(|| {
                    UnityVersionComparer::compare(Some(&a.unity_version), Some(&b.unity_version))
                })
            });
        }
        // C# 打印 scan.Profiles.Count（去重前总数）。
        let scanned_count = scanned_total;
        for profile in &selected {
            let file_name = format!("{}.profile.json", profile.unity_version);
            let file_path = out_dir.join(&file_name);
            write_text(&file_path, &SourceProfileJson::serialize(profile))?;
            let cctor = Il2CppRuntimeLayout::from_profile(Some(profile))
                .and_then(|layout| layout.class_cctor_finished);
            println!(
                "Generated {file_name}: unity={} md={} cctor={} structs={}",
                profile.unity_version,
                profile.metadata_version,
                cctor
                    .map(|off| format!("0x{off:X}"))
                    .unwrap_or_else(|| "?".to_string()),
                profile.layout.structs.len()
            );
        }
        if epochs {
            println!(
                "Scanned {scanned_count} versions; wrote {} canonical epoch profiles to {}",
                selected.len(),
                out_dir.display()
            );
        } else {
            println!(
                "Wrote {} Unity source profiles to {}",
                selected.len(),
                out_dir.display()
            );
        }
        return Ok(0);
    }

    let Some(output) = output else {
        return Err(source_profile_usage());
    };
    let bundle = generator
        .generate(Path::new(source_root), second)
        .map_err(|e| e.to_string())?;
    let json = SourceProfileJson::serialize(&bundle);
    let full = full_path(output);
    if let Some(dir) = full.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    std::fs::write(output, json).map_err(|e| e.to_string())?;
    println!(
        "Generated {output}: unity={} metadata={} structs={}",
        bundle.unity_version,
        bundle.metadata_version,
        bundle.layout.structs.len()
    );
    Ok(0)
}

fn source_profile_usage() -> String {
    "Usage: source-profile <il2cpp-src-root> <Unity-version> <output-profile.json>\n  or:  source-profile --all <il2cpp-src-root> <output-dir>\n  or:  source-profile --epochs <il2cpp-src-root> <output-dir>"
        .to_string()
}

// ---------------------------------------------------------------------------
// disasm
// ---------------------------------------------------------------------------

fn disassemble(elf: &str, start_text: &str, count_text: &str) -> Result<i32, String> {
    let image = ElfImage::load(Path::new(elf)).map_err(|e| e.to_string())?;
    let start = parse_unsigned(start_text)?;
    let count = i32::try_from(parse_unsigned(count_text)?)
        .map_err(|_| "instruction count is out of int range.".to_string())?;
    let byte_len = count.checked_mul(4).ok_or("instruction count overflow.")?;
    let code = image
        .read_bytes(start, byte_len)
        .map_err(|e| e.to_string())?;
    let decoder = ExarmoArm64Decoder::new();
    let decoded = decoder.decode(code, start, count);
    for instruction in &decoded.instructions {
        println!(
            "0x{:X}  {:<10} {}",
            instruction.address,
            instruction.mnemonic,
            instruction.operand_text.as_deref().unwrap_or("")
        );
    }
    Ok(0)
}

// ---------------------------------------------------------------------------
// native-decompile（含 DumpStructured / DumpSsa 输出面）
// ---------------------------------------------------------------------------

struct NativeDecompileArgs<'a> {
    elf: &'a str,
    metadata: &'a str,
    script: Option<&'a str>,
    selector: &'a str,
    output: &'a str,
    image_name: &'a str,
    profile: Option<&'a str>,
    code_registration: Option<&'a str>,
    metadata_registration: Option<&'a str>,
    runtime_facts: Option<&'a str>,
}

fn native_decompile(args: &NativeDecompileArgs) -> Result<i32, String> {
    let (binary_path, _pe_temp) = crate::pe_loader::prepare_binary(args.elf)?;
    let mut spec = SessionSpec::simple(&binary_path, args.metadata, args.script, args.image_name);
    spec.profile = args.profile.map(str::to_string);
    spec.code_registration = match args.code_registration {
        Some(text) => parse_optional_unsigned(text)?,
        None => None,
    };
    spec.metadata_registration = match args.metadata_registration {
        Some(text) => parse_optional_unsigned(text)?,
        None => None,
    };
    spec.runtime_facts = args.runtime_facts.map(str::to_string);
    let session = spec.open()?;
    print_registration_banner(&session);

    run_warmup(&spec, &session);

    let token = CancellationToken::new();
    let selector = args.selector;
    let _activity =
        khymics_core::model::activity::begin_method(format!("native-decompile selector {selector}"));
    let result = if selector
        .get(..6)
        .map(|prefix| prefix.eq_ignore_ascii_case("token:"))
        .unwrap_or(false)
    {
        let token_value = u32::try_from(parse_unsigned(&selector[6..])?)
            .map_err(|_| "token is out of uint range.".to_string())?;
        session
            .analyze_token(token_value, &token)
            .map_err(|e| e.to_string())?
    } else {
        session
            .analyze_address(parse_unsigned(selector)?, &token)
            .map_err(|e| e.to_string())?
    };

    let output = full_path(args.output);
    if let Some(parent) = output.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    write_text(&output, &result.emission.source)?;
    let dir = output.parent().expect("output has parent").to_path_buf();
    write_text(
        &dir.join("Il2CppIntrinsics.g.cs"),
        &result.emission.intrinsic_support,
    )?;
    write_text(
        &change_extension(&output, "facts.json"),
        &result.emission.facts_json,
    )?;
    write_text(
        &change_extension(&output, ".diagnostics.json".trim_start_matches('.')),
        &result.emission.diagnostics_json,
    )?;
    if let Some(semantic) = &result.unit.semantic {
        write_text(
            &change_extension(&output, "semantic.txt"),
            &SemanticDump::render(semantic),
        )?;
    }
    if let Some(ssa) = &result.unit.ssa {
        write_text(&change_extension(&output, "ssa.txt"), &dump_ssa(ssa))?;
    }
    if let Some(structured) = &result.unit.structured {
        write_text(
            &change_extension(&output, "structured.txt"),
            &dump_structured(&structured.body, 0),
        )?;
    }
    println!("{}", output.display());
    Ok(0)
}

fn change_extension(path: &Path, ext: &str) -> PathBuf {
    path.with_extension(ext)
}

fn print_registration_banner(session: &NativeDecompilerSession) {
    let facts = session.facts();
    // C# interpolates the nullable address (`0x{...?.Address:X}`), which
    // renders as bare `0x` when the registration fact is absent — not `0x0`.
    let code = facts
        .code_registration()
        .map(|fact| format!("{:X}", fact.value.address))
        .unwrap_or_default();
    let metadata = facts
        .metadata_registration()
        .map(|fact| format!("{:X}", fact.value.address))
        .unwrap_or_default();
    eprintln!(
        "registration code=0x{code} metadata=0x{metadata} usages={} modules={}",
        facts.metadata_usages().len(),
        facts.code_gen_modules().len()
    );
    for item in facts.diagnostics().items() {
        eprintln!("{}: {}", item.code, item.message);
    }
}

fn run_warmup(spec: &SessionSpec, session: &NativeDecompilerSession) {
    let Ok(warmup) = std::env::var("IL2CPP_WARMUP") else {
        return;
    };
    if warmup.is_empty() {
        return;
    }
    let fresh = std::env::var("IL2CPP_WARMUP_FRESH").ok().as_deref() == Some("1");
    let fresh_session;
    let target: &NativeDecompilerSession = if fresh {
        // C# builds the fresh warmup session from (elf, metadata, script,
        // image, sourceProfilePath) only — code/metadata registration
        // overrides and runtime facts are NOT carried over.
        let mut fresh_spec = SessionSpec::simple(
            &spec.elf,
            &spec.metadata,
            spec.script.as_deref(),
            &spec.image_name,
        );
        fresh_spec.profile = spec.profile.clone();
        match fresh_spec.open() {
            Ok(opened) => {
                fresh_session = opened;
                &fresh_session
            }
            Err(_) => return,
        }
    } else {
        session
    };
    let token = CancellationToken::new();
    // C# splits with `RemoveEmptyEntries` (drops only "" segments, keeps
    // whitespace) and prints the raw segment plus the exception type name.
    for item in warmup.split(',').filter(|s| !s.is_empty()) {
        let outcome = parse_unsigned(item.trim()).map_err(|_| "FormatException".to_string());
        let outcome = outcome.and_then(|addr| {
            target
                .analyze_address(addr, &token)
                .map(|_| ())
                .map_err(|e| e.type_and_message().0)
        });
        if let Err(type_name) = outcome {
            eprintln!("[warmup] {item} failed: {type_name}");
        }
    }
}

fn format_semantic_statement(statement: &khymics_core::ir::SemanticStatement) -> String {
    SemanticDump::statement(statement)
}

fn format_semantic_expression(expression: Option<&khymics_core::ir::SemanticExpression>) -> String {
    match expression {
        Some(expr) => SemanticDump::expression(expr),
        None => String::new(),
    }
}

/// C# `DumpStructured` (L564): structured-statement diagnostic dump.
fn dump_structured(statement: &StructuredStatement, indent: usize) -> String {
    let pad = " ".repeat(indent);
    match statement {
        StructuredStatement::Block { statements, .. } => statements
            .iter()
            .map(|item| dump_structured(item, indent))
            .collect(),
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            ..
        } => {
            let mut out = format!(
                "{}if ({})\n{}",
                pad,
                format_semantic_expression(Some(condition)),
                dump_structured(then, indent + 2)
            );
            if let Some(otherwise) = otherwise {
                out.push_str(&format!(
                    "{pad}else\n{}",
                    dump_structured(otherwise, indent + 2)
                ));
            }
            out
        }
        StructuredStatement::Semantic { statement, .. } => {
            format!("{}{}\n", pad, format_semantic_statement(statement))
        }
        StructuredStatement::Break { .. } => format!("{pad}break\n"),
        StructuredStatement::Continue { .. } => format!("{pad}continue\n"),
        StructuredStatement::Goto { target_label, .. } => {
            format!("{pad}goto {target_label}\n")
        }
        StructuredStatement::Label { name, .. } => format!("{pad}{name}:\n"),
        StructuredStatement::While {
            condition, body, ..
        } => format!(
            "{pad}while ({})\n{}",
            format_semantic_expression(Some(condition)),
            dump_structured(body, indent + 2)
        ),
        StructuredStatement::DoWhile {
            body, condition, ..
        } => format!(
            "{pad}do\n{}{pad}while ({})\n",
            dump_structured(body, indent + 2),
            format_semantic_expression(Some(condition))
        ),
        StructuredStatement::For {
            initializer,
            condition,
            iterator,
            body,
            ..
        } => format!(
            "{pad}for ({}; {}; {})\n{}",
            format_semantic_statement(initializer),
            format_semantic_expression(Some(condition)),
            format_semantic_statement(iterator),
            dump_structured(body, indent + 2)
        ),
        StructuredStatement::Switch {
            selector,
            cases,
            default,
            ..
        } => {
            let mut out = format!(
                "{pad}switch ({})\n",
                format_semantic_expression(Some(selector))
            );
            for case in cases.iter() {
                if let StructuredStatement::SwitchCase { matches, body, .. } = case {
                    let values: Vec<String> = matches
                        .iter()
                        .map(|m| format_semantic_expression(Some(m)))
                        .collect();
                    out.push_str(&format!("{pad}  case {}\n", values.join(", ")));
                    out.push_str(&dump_structured(body, indent + 4));
                }
            }
            let default_empty = matches!(
                &**default,
                StructuredStatement::Block { statements, .. } if statements.is_empty()
            );
            if !default_empty {
                out.push_str(&format!("{pad}  default\n"));
                out.push_str(&dump_structured(default, indent + 4));
            }
            out
        }
        other => format!("{}{}\n", pad, variant_name_of(other)),
    }
}

fn variant_name_of<T: std::fmt::Debug>(value: &T) -> String {
    let debug = format!("{value:?}");
    debug
        .split(|c: char| c == ' ' || c == '{' || c == '(')
        .next()
        .unwrap_or(&debug)
        .to_string()
}

/// C# `DumpSsa` (L606).
fn dump_ssa(method: &SsaMethod) -> String {
    fn value_text(method: &SsaMethod, id: khymics_core::ir::SsaValueId) -> String {
        match method.values.get(&id) {
            Some(value) => {
                let ty_name = variant_name_of(&value.ty);
                let mut out = format!("{}#{}:{}", value.variable, value.version, ty_name);
                match &value.ty {
                    TypeConstraint::Integer { width, .. } => {
                        out.push_str(&width.to_string());
                    }
                    TypeConstraint::Float { width, .. } => {
                        out.push_str(&width.to_string());
                    }
                    _ => {}
                }
                if let Some(constant) = value.constant {
                    out.push_str(&format!("={constant}"));
                }
                out
            }
            None => id.to_string(),
        }
    }

    let mut blocks: Vec<_> = method.blocks.values().collect();
    blocks.sort_by_key(|block| block.id.0);
    let mut out = String::new();
    for block in blocks {
        out.push_str(&format!("B{}:\n", block.id.0));
        for operation in block.operations.iter() {
            let outputs: Vec<String> = operation
                .outputs
                .iter()
                .map(|id| value_text(method, *id))
                .collect();
            let mut inputs: Vec<String> = operation
                .inputs
                .iter()
                .map(|id| value_text(method, *id))
                .collect();
            for phi in operation.phi_inputs.iter() {
                inputs.push(format!(
                    "{}@b{}",
                    value_text(method, phi.value),
                    phi.predecessor.0
                ));
            }
            let mnemonic = operation
                .attributes
                .as_ref()
                .and_then(|attrs| attrs.get("mnemonic"))
                .map(|v| v.to_string())
                .unwrap_or_default();
            let kills = if operation.kills.is_empty() {
                String::new()
            } else {
                let list: Vec<String> = operation
                    .kills
                    .iter()
                    .map(|id| value_text(method, *id))
                    .collect();
                format!(" kills={}", list.join(","))
            };
            out.push_str(&format!(
                "  {} {} {}: [{}] <- [{}]{}\n",
                operation.source_operation,
                variant_name_of(&operation.opcode),
                mnemonic,
                outputs.join(", "),
                inputs.join(", "),
                kills
            ));
        }
    }
    out
}

// ---------------------------------------------------------------------------
// resolve-audit / usage-probe
// ---------------------------------------------------------------------------

fn resolve_audit(
    elf: &str,
    metadata: &str,
    script: &str,
    image_name: Option<&str>,
    profile: Option<&str>,
    limit: Option<i32>,
) -> Result<i32, String> {
    let mut spec = SessionSpec::simple(
        elf,
        metadata,
        script_none(script),
        image_name.unwrap_or(DEFAULT_IMAGE),
    );
    spec.profile = match profile {
        Some(p) if !p.eq_ignore_ascii_case("none") => Some(p.to_string()),
        _ => None,
    };
    let session = spec.open()?;

    let limit = limit.unwrap_or(i32::MAX);
    let mut sections: Vec<(u64, u64, String)> = session
        .image()
        .sections
        .iter()
        .filter(|s| s.address != 0 && s.size != 0)
        .map(|s| (s.address, s.size, s.name.clone()))
        .collect();
    sections.sort_by_key(|s| s.0);
    let section_of = |address: u64| -> String {
        let mut found: Option<&str> = None;
        for (start, size, name) in &sections {
            if *start <= address && address < start + size {
                found = Some(name);
            }
        }
        found.unwrap_or("(outside sections)").to_string()
    };

    let mut methods = session.methods();
    methods.sort_by_key(|r| r.address);
    let managed: HashSet<u64> = methods.iter().map(|r| r.address).collect();
    let take_n = if limit < 0 { 0usize } else { limit as usize };

    let mut by_target: HashMap<u64, i32> = HashMap::new();
    let mut indirect = 0i64;
    let mut direct = 0i64;
    let mut analyzed = 0i64;
    let token = CancellationToken::new();
    for record in methods.iter().take(take_n) {
        let ssa = match session.analyze_address(record.address, &token) {
            Ok(result) => result.unit.ssa,
            Err(_) => continue,
        };
        let Some(ssa) = ssa else { continue };
        analyzed += 1;
        for operation in ssa
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
            .filter(|op| matches!(op.opcode, MachineOpcode::Call | MachineOpcode::TailCall))
        {
            let target_text = operation
                .attributes
                .as_ref()
                .and_then(|attrs| attrs.get("target"));
            let parsed = target_text.and_then(|text| {
                let hex = text.strip_prefix("0x").unwrap_or(text);
                u64::from_str_radix(hex, 16).ok()
            });
            match parsed {
                Some(target) => {
                    direct += 1;
                    *by_target.entry(target).or_insert(0) += 1;
                }
                None => indirect += 1,
            }
        }
    }

    println!(
        "Analyzed {analyzed} methods: {direct} direct calls ({} distinct targets), {indirect} indirect calls",
        by_target.len()
    );
    // 按目标所在节分组（C# GroupBy + OrderByDescending(Sites)）。
    let mut by_section: Vec<(String, i64, i64, i64)>;
    {
        let mut groups: HashMap<String, (i64, i64, i64)> = HashMap::new();
        let mut order: Vec<String> = Vec::new();
        for (target, count) in &by_target {
            let section = section_of(*target);
            let entry = groups.entry(section.clone()).or_insert_with(|| {
                order.push(section.clone());
                (0, 0, 0)
            });
            entry.0 += *count as i64;
            entry.1 += 1;
            if managed.contains(target) {
                entry.2 += 1;
            }
        }
        by_section = order
            .into_iter()
            .map(|name| {
                let (sites, targets, mgd) = groups[&name];
                (name, sites, targets, mgd)
            })
            .collect();
        by_section.sort_by(|a, b| b.1.cmp(&a.1));
    }
    println!("\n=== Calls by target section ===");
    for (section, sites, targets, mgd) in &by_section {
        println!(
            "{:<16} call sites {:<7} distinct targets {:<6} managed in this image {}",
            section, sites, targets, mgd
        );
    }
    println!("\n=== Most-called unmanaged targets ===");
    let mut top: Vec<(&u64, &i32)> = by_target
        .iter()
        .filter(|(target, _)| !managed.contains(*target))
        .collect();
    top.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
    for (target, count) in top.into_iter().take(25) {
        println!("0x{target:X}  {:<6} {}", count, section_of(*target));
    }
    Ok(0)
}

fn usage_probe(
    elf: &str,
    metadata: &str,
    script: &str,
    address_text: &str,
    image_name: Option<&str>,
    profile: Option<&str>,
) -> Result<i32, String> {
    let mut spec = SessionSpec::simple(
        elf,
        metadata,
        script_none(script),
        image_name.unwrap_or(DEFAULT_IMAGE),
    );
    spec.profile = profile.map(str::to_string);
    let session = spec.open()?;
    let usages = session.facts().metadata_usages().clone();
    println!("Recognized usage slots: {}", usages.len());

    let token = CancellationToken::new();
    let result = session
        .analyze_address(parse_unsigned(address_text)?, &token)
        .map_err(|e| e.to_string())?;
    let ssa = result
        .unit
        .ssa
        .ok_or_else(|| "Method has no SSA.".to_string())?;

    let describe = |address: u64| -> Option<String> {
        if let Some(direct) = usages.get(&address) {
            return Some(format!("slot:{:?}#{}", direct.value.kind, direct.value.index));
        }
        if let Some(target) = session.image().try_get_relocation_target(address) {
            if let Some(indirect) = usages.get(&target) {
                return Some(format!(
                    "GOT→0x{target:X}:{:?}#{}",
                    indirect.value.kind, indirect.value.index
                ));
            }
        }
        None
    };

    let mut resolved_by_effective = 0;
    let mut resolved_by_base = 0;
    let mut unresolved = 0;
    for operation in ssa
        .blocks
        .values()
        .flat_map(|block| block.operations.iter())
        .filter(|op| {
            matches!(
                op.opcode,
                MachineOpcode::Load | MachineOpcode::Store | MachineOpcode::Address
            )
        })
    {
        let displacement: i64 = operation
            .attributes
            .as_ref()
            .and_then(|attrs| attrs.get("displacement"))
            .and_then(|text| text.parse::<i64>().ok())
            .unwrap_or(0);
        let mut bases: Vec<u64> = Vec::new();
        for input in operation.inputs.iter() {
            if let Some(value) = ssa.values.get(input) {
                if let Some(constant) = value.constant {
                    if !bases.contains(&constant) {
                        bases.push(constant);
                    }
                }
            }
        }
        if bases.is_empty() {
            continue;
        }
        let effective: Vec<u64> = bases
            .iter()
            .map(|origin| origin.wrapping_add(displacement as u64))
            .collect();
        let hit_effective: Vec<String> = effective
            .iter()
            .filter_map(|addr| describe(*addr))
            .collect();
        let hit_base: Vec<String> = bases.iter().filter_map(|addr| describe(*addr)).collect();
        if !hit_effective.is_empty() {
            resolved_by_effective += 1;
        } else if !hit_base.is_empty() {
            resolved_by_base += 1;
        } else {
            unresolved += 1;
        }
        let format_values = |ids: &[khymics_core::ir::SsaValueId]| -> String {
            ids.iter()
                .map(|id| match ssa.values.get(id) {
                    Some(value) => match value.constant {
                        Some(c) => format!("{}#{}=0x{:X}", value.variable, value.version, c),
                        None => format!("{}#{}=?", value.variable, value.version),
                    },
                    None => "?".to_string(),
                })
                .collect::<Vec<_>>()
                .join(" ")
        };
        let effective_text: Vec<String> = effective.iter().map(|v| format!("0x{v:X}")).collect();
        println!(
            "{:?} inputs[{}] outputs[{}] displacement {} -> effective {} effective hits[{}] base-only hits[{}]",
            operation.opcode,
            format_values(&operation.inputs),
            format_values(&operation.outputs),
            displacement,
            effective_text.join(","),
            hit_effective.join(","),
            hit_base.join(",")
        );
    }
    println!(
        "Total: effective-address hits {resolved_by_effective}, base-only hits {resolved_by_base}, unresolved {unresolved}"
    );
    Ok(0)
}

// ---------------------------------------------------------------------------
// eh-audit
// ---------------------------------------------------------------------------

fn read_u32_le(image: &ElfImage, address: u64) -> Option<u32> {
    let bytes = image.read_bytes(address, 4).ok()?;
    Some(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

fn contains_call(image: &ElfImage, site: &LsdaCallSite) -> bool {
    let mut address = site.start;
    while address + 4 <= site.start + site.length {
        let Some(word) = read_u32_le(image, address) else {
            return false;
        };
        let decoded = RawArm64Decoder::decode_word(word, address);
        if matches!(decoded.normalized_mnemonic().as_str(), "bl" | "blr") {
            return true;
        }
        address += 4;
    }
    false
}

fn fold_landing_pad(
    image: &ElfImage,
    landing_pad: u64,
    function_start: u64,
    function_end: u64,
) -> u64 {
    let mut visited: HashSet<u64> = HashSet::new();
    let mut current = landing_pad;
    while visited.insert(current) {
        if current < function_start || function_end.saturating_sub(current) < 4 {
            break;
        }
        let Some(word) = read_u32_le(image, current) else {
            break;
        };
        let decoded = RawArm64Decoder::decode_word(word, current);
        let Some(target) = decoded.branch_target else {
            break;
        };
        if decoded.normalized_mnemonic() != "b" || target < function_start || target >= function_end
        {
            break;
        }
        current = target;
    }
    current
}

fn exception_audit(
    elf: &str,
    script: &str,
    image_name: Option<&str>,
    address: Option<&str>,
) -> Result<i32, String> {
    let image = ElfImage::load(Path::new(elf)).map_err(|e| e.to_string())?;
    let image_name = image_name.unwrap_or(DEFAULT_IMAGE);
    if let Some(address_text) = address {
        return exception_audit_detail(&image, script, image_name, address_text);
    }

    let methods: Vec<_> = khymics_pipeline::benchmarking::script_method_catalog::ScriptMethodCatalog::read_in_file_order(script)
        .map_err(|e| e.to_string())?
        .into_iter()
        .filter(|record| record.image_name.eq_ignore_ascii_case(image_name))
        .collect();
    let parsed = EhFrameReader::parse(&image).map_err(|e| e.to_string())?;
    let mut fdes: HashMap<u64, usize> = HashMap::new();
    for (index, fde) in parsed.fdes.iter().enumerate() {
        fdes.entry(fde.start_address).or_insert(index);
    }

    let mut without_fde = 0i64;
    let mut without_lsda = 0i64;
    let mut undecodable = 0i64;
    let mut with_regions = 0i64;
    let mut call_sites = 0i64;
    let mut call_sites_without_call = 0i64;
    let mut raw_pads = 0i64;
    let mut merged = 0i64;
    let mut cleanup_regions = 0i64;
    let mut catch_regions = 0i64;
    let mut catch_any_regions = 0i64;
    let mut typed_catch_regions = 0i64;
    let mut unresolved_catch_regions = 0i64;
    let mut most_regions = 0usize;
    let mut most_regions_method = String::new();
    let mut merge_histogram: BTreeMap<i32, i32> = BTreeMap::new();

    for record in &methods {
        let Some(&fde_index) = fdes.get(&record.address) else {
            without_fde += 1;
            continue;
        };
        let fde = &parsed.fdes[fde_index];
        let Some(lsda_address) = fde.lsda_address else {
            without_lsda += 1;
            continue;
        };
        let function_end = fde.start_address + fde.address_range;
        let Some(table) =
            EhFrameReader::try_read_lsda(&image, lsda_address, fde.start_address, function_end)
        else {
            undecodable += 1;
            continue;
        };
        let pads: Vec<&LsdaCallSite> = table
            .call_sites
            .iter()
            .filter(|site| site.landing_pad != 0)
            .collect();
        if pads.is_empty() {
            without_lsda += 1;
            continue;
        }
        with_regions += 1;
        call_sites += pads.len() as i64;
        call_sites_without_call += pads
            .iter()
            .filter(|site| !contains_call(&image, site))
            .count() as i64;
        let distinct_pads: HashSet<u64> = pads.iter().map(|site| site.landing_pad).collect();
        raw_pads += distinct_pads.len() as i64;

        // 按折叠落地点分组（C# GroupBy(FoldLandingPad)）。
        let mut groups: Vec<(u64, Vec<&LsdaCallSite>)> = Vec::new();
        for site in &pads {
            let folded =
                fold_landing_pad(&image, site.landing_pad, fde.start_address, function_end);
            match groups.iter_mut().find(|(key, _)| *key == folded) {
                Some((_, members)) => members.push(site),
                None => groups.push((folded, vec![site])),
            }
        }
        merged += groups.len() as i64;
        *merge_histogram.entry(groups.len() as i32).or_insert(0) += 1;
        if groups.len() > most_regions {
            most_regions = groups.len();
            most_regions_method = record.method().to_string();
        }
        for (_, group) in &groups {
            if group.iter().all(|site| site.is_cleanup_only()) {
                cleanup_regions += 1;
                continue;
            }
            catch_regions += 1;
            if group.iter().any(|site| site.catches_anything()) {
                catch_any_regions += 1;
            } else if group.iter().any(|site| site.has_unresolved_catch_type()) {
                unresolved_catch_regions += 1;
            } else {
                typed_catch_regions += 1;
            }
        }
    }

    println!("Image {image_name}: {} methods", methods.len());
    println!("  .eh_frame without FDE: {without_fde}");
    println!("  No exception handling (FDE lacks LSDA or landing pads): {without_lsda}");
    println!("  LSDA present but undecodable: {undecodable}");
    println!("  Methods with exception regions: {with_regions}");
    println!("  Call-site ranges: {call_sites}; ranges containing no call instruction: {call_sites_without_call}");
    println!("  Raw landing pads: {raw_pads} (per-invoke compiler trampolines)");
    let avg = if merged == 0 {
        0.0
    } else {
        call_sites as f64 / merged as f64
    };
    println!("  Handlers after trampoline folding: {merged} (avg {avg:.1} call sites per handler)");
    println!("    Cleanup only (finally): {cleanup_regions}");
    println!(
        "    Catch: {catch_regions} (untyped {catch_any_regions}, resolved types {typed_catch_regions}, unresolved type slots {unresolved_catch_regions})"
    );
    println!("  Max regions in one method: {most_regions} ({most_regions_method})");
    println!("  Handlers per method distribution:");
    for (count, method_count) in &merge_histogram {
        println!("    {count} handlers: {method_count} methods");
    }
    Ok(0)
}

fn exception_audit_detail(
    image: &ElfImage,
    script: &str,
    image_name: &str,
    address_text: &str,
) -> Result<i32, String> {
    let stripped = address_text
        .strip_prefix("0x")
        .or_else(|| address_text.strip_prefix("0X"))
        .unwrap_or(address_text);
    let address = u64::from_str_radix(stripped, 16).map_err(|e| e.to_string())?;
    let records = khymics_pipeline::benchmarking::script_method_catalog::ScriptMethodCatalog::read_in_file_order(script)
        .map_err(|e| e.to_string())?;
    let record = records
        .iter()
        .find(|item| item.address == address && item.image_name.eq_ignore_ascii_case(image_name))
        .ok_or_else(|| format!("Method 0x{address:X} is not present in script.json."))?;
    let parsed = EhFrameReader::parse(image).map_err(|e| e.to_string())?;
    let fde = parsed
        .fdes
        .iter()
        .find(|item| item.start_address == address)
        .ok_or_else(|| format!("0x{address:X} has no FDE."))?;
    let Some(lsda_address) = fde.lsda_address else {
        println!("{}: FDE has no LSDA; the method has no exception handling.", record.method());
        return Ok(0);
    };
    let function_end = fde.start_address + fde.address_range;
    let Some(table) =
        EhFrameReader::try_read_lsda(image, lsda_address, fde.start_address, function_end)
    else {
        println!("{}: LSDA 0x{lsda_address:X} failed self-validation.", record.method());
        return Ok(2);
    };
    println!(
        "{}  function [0x{:X}, 0x{:X})  LSDA 0x{:X}  landing-pad base 0x{:X}",
        record.method(),
        fde.start_address,
        function_end,
        lsda_address,
        table.landing_pad_base
    );
    println!(
        "Type table encoding 0x{:02X}  type table base {}",
        table.type_encoding,
        if table.type_table_base == 0 {
            "none".to_string()
        } else {
            format!("0x{:X}", table.type_table_base)
        }
    );
    if table.type_table_base != 0 {
        let width: u64 = match table.type_encoding & 0x0F {
            0x00 => image.pointer_size() as u64,
            0x02 | 0x0A => 2,
            0x03 | 0x0B => 4,
            0x04 | 0x0C => 8,
            _ => 0,
        };
        for index in 1..=4u64 {
            if width == 0 {
                break;
            }
            // C# subtraction wraps (unchecked) and the subsequent read then
            // fails and breaks; mirror with wrapping instead of a debug
            // overflow panic.
            let slot = table.type_table_base.wrapping_sub(index * width);
            let Ok(bytes) = image.read_bytes(slot, width as i32) else {
                break;
            };
            let raw: String = bytes.iter().map(|b| format!("{b:02X}")).collect();
            println!("  Type table[{index}] @0x{slot:X} raw bytes {raw}");
        }
    }
    println!(
        "{} call sites, {} landing pads",
        table.call_sites.len(),
        table.landing_pads().len()
    );
    for site in &table.call_sites {
        let actions = if site.actions.is_empty() {
            "cleanup".to_string()
        } else {
            site.actions
                .iter()
                .map(|action| {
                    if action.is_cleanup() {
                        "cleanup".to_string()
                    } else if action.catches_anything() {
                        format!("catch(any) filter={}", action.filter)
                    } else if !action.type_info_resolved {
                        format!(
                            "catch(type slot 0x{:X} unresolved) filter={}",
                            action.type_info_address, action.filter
                        )
                    } else {
                        format!(
                            "catch(0x{:X}) filter={}",
                            action.type_info_address, action.filter
                        )
                    }
                })
                .collect::<Vec<_>>()
                .join(" | ")
        };
        println!(
            "  [0x{:X}, 0x{:X}) -> {}  {}",
            site.start,
            site.start + site.length,
            if site.landing_pad == 0 {
                "propagate".to_string()
            } else {
                format!("0x{:X}", site.landing_pad)
            },
            actions
        );
    }
    Ok(0)
}

// ---------------------------------------------------------------------------
// 导出辅助（FilterRoots / Owns / Reachable / 索引类，Program.cs L1829-3010）
// ---------------------------------------------------------------------------

fn is_user_assembly_name(name: &str) -> bool {
    if name.trim().is_empty() || name == "__Generated" {
        return false;
    }
    if name.to_lowercase().starts_with("assembly-csharp") {
        return true;
    }
    const FRAMEWORK_AND_SDK_PREFIXES: &[&str] = &[
        "mscorlib",
        "netstandard",
        "System",
        "Mono.",
        "Microsoft.",
        "I18N",
        "Accessibility",
        "UnityEngine",
        "UnityEditor",
        "Unity.",
        "Burst.",
        "Addressables",
        "Newtonsoft.",
        "Firebase.",
        "Google.",
        "DOTween",
        "DG.Tweening",
        "PrimeTween",
        "LitMotion",
        "TMPro",
        "TextMeshPro",
        "Cinemachine",
        "UniTask",
        "Cysharp.",
        "ZString",
        "R3",
        "UniRx",
        "Sirenix.",
        "Odin",
        "Spine",
        "FMOD",
        "Mirror",
        "Photon",
        "PlayFab",
        "Facebook.",
        "Sentry",
        "Protobuf",
        "MessagePack",
        "MemoryPack",
        "FlatBuffers",
        "LitJson",
        "Zenject",
        "VContainer",
        "HybridCLR",
        "XLua",
        "Puerts",
        "BestHTTP",
        "AppsFlyer",
        "Adjust",
        "IronSource",
        "MaxSdk",
        "AppLovin",
        "ByteDance.",
        "OneSignal",
        "Purchasing.",
        "InAppPurchasing",
        "Analytics.",
        "NaughtyAttributes",
        "MoreMountains.",
        "Feel.",
        "EasySave",
        "ES3",
        "AstarPathfinding",
        "Pathfinding.",
        "Rewired",
        "InControl",
        "LeanTouch",
        "I2.",
        "Localization",
    ];
    let lower = name.to_lowercase();
    !FRAMEWORK_AND_SDK_PREFIXES
        .iter()
        .any(|prefix| lower.starts_with(&prefix.to_lowercase()))
}

/// C# `SelectDefaultImageSpec(model)` (L1862)。
fn select_default_image_spec_model(model: &MetadataMemberModel) -> String {
    let user_images: Vec<&khymics_frontend::metadata::metadata_members::MetadataImage> = model
        .images
        .iter()
        .filter(|i| is_user_assembly_name(&i.name) && i.type_count > 2)
        .collect();
    if user_images.len() > 1 {
        return "all".to_string();
    }
    if user_images.len() == 1 {
        return user_images[0].name.clone();
    }
    model
        .images
        .iter()
        .find(|i| is_user_assembly_name(&i.name) && i.type_count > 0)
        .map(|i| i.name.clone())
        .unwrap_or_else(|| DEFAULT_IMAGE.to_string())
}

/// C# `SelectDefaultImageSpec(metadataPath)` (L1881)：任何失败退回 Assembly-CSharp.dll。
fn select_default_image_spec(metadata_path: &str) -> String {
    let loaded = GlobalMetadata::load(Path::new(metadata_path))
        .ok()
        .and_then(|metadata| metadata_member_reader::try_read(&metadata));
    match loaded {
        Some(model) => select_default_image_spec_model(&model),
        None => DEFAULT_IMAGE.to_string(),
    }
}

/// C# `Owns` (L2827)。
fn owns(model: &MetadataMemberModel, ty: &MetadataTypeMembers, image_name: &str) -> bool {
    for image in &model.images {
        if image.name.eq_ignore_ascii_case(image_name) {
            return ty.index >= image.type_start && ty.index < image.type_start + image.type_count;
        }
    }
    false
}

fn matches_type_filter(ty: &MetadataTypeMembers, filter_lower: &HashSet<String>) -> bool {
    let simple = MetadataTypeNaming::simple(&ty.name).to_lowercase();
    filter_lower.contains(&simple)
        || filter_lower.contains(&ty.name.to_lowercase())
        || filter_lower.contains(&ty.full_name().to_lowercase())
}

/// C# `FilterRoots` (L1912)。
fn filter_roots(
    model: &MetadataMemberModel,
    image_name: &str,
    filter_spec: Option<&str>,
) -> Vec<MetadataTypeMembers> {
    let mut limit = i32::MAX;
    let mut type_filter: Option<HashSet<String>> = None;
    let mut type_skip: Option<HashSet<String>> = None;
    if let Some(spec) = filter_spec {
        if !spec.trim().is_empty() {
            if let Ok(parsed) = spec.parse::<i32>() {
                limit = parsed;
            } else if spec
                .get(..5)
                .map(|prefix| prefix.eq_ignore_ascii_case("skip:"))
                .unwrap_or(false)
            {
                type_skip = Some(
                    spec[5..]
                        .split(',')
                        .map(|s| s.trim().to_lowercase())
                        .filter(|s| !s.is_empty())
                        .collect(),
                );
            } else {
                type_filter = Some(
                    spec.split(',')
                        .map(|s| s.trim().to_lowercase())
                        .filter(|s| !s.is_empty())
                        .collect(),
                );
            }
        }
    }
    let declaring = model.declaring_types();
    let mut out: Vec<MetadataTypeMembers> = model
        .types
        .iter()
        .filter(|ty| owns(model, ty, image_name) && !declaring.contains_key(&ty.index))
        .filter(|ty| match &type_filter {
            None => true,
            Some(filter) => matches_type_filter(ty, filter),
        })
        .filter(|ty| match &type_skip {
            None => true,
            Some(skip) => !matches_type_filter(ty, skip),
        })
        .take(if limit < 0 { 0 } else { limit as usize })
        .cloned()
        .collect();
    out.dedup_by(|a, b| a.index == b.index);
    out
}

/// C# `Reachable` (L2982)：类型及其全部嵌套类型的方法。
fn reachable(model: &MetadataMemberModel, ty: &MetadataTypeMembers) -> Vec<MetadataMethodMember> {
    let mut out = Vec::new();
    collect_reachable(model, ty, &mut out);
    out
}

fn collect_reachable(
    model: &MetadataMemberModel,
    ty: &MetadataTypeMembers,
    out: &mut Vec<MetadataMethodMember>,
) {
    for index in range_indices(&ty.methods) {
        if index >= 0 {
            if let Some(method) = model.methods.get(index as usize) {
                out.push(method.clone());
            }
        }
    }
    for slot in range_indices(&ty.nested_types) {
        if slot < 0 || slot as usize >= model.nested_type_indices.len() {
            continue;
        }
        let nested_index = model.nested_type_indices[slot as usize];
        if let Some(nested) = model.type_at(nested_index) {
            if nested.index != ty.index {
                let nested = nested.clone();
                collect_reachable(model, &nested, out);
            }
        }
    }
}

fn range_end_of(range: &khymics_frontend::metadata::metadata_members::DefinitionRange) -> i32 {
    range.end().unwrap_or(range.start)
}

/// C# `EventAccessorIndices` (L2843)。
fn event_accessor_indices(model: &MetadataMemberModel, ty: &MetadataTypeMembers) -> HashSet<i32> {
    const TYPE_INTERFACE: u32 = 0x20;
    const METHOD_ABSTRACT: u16 = 0x400;
    fn collect(
        model: &MetadataMemberModel,
        current: &MetadataTypeMembers,
        indices: &mut HashSet<i32>,
    ) {
        let is_interface = (current.flags & TYPE_INTERFACE) != 0;
        let mut field_names: HashSet<String> = HashSet::new();
        for f in current.fields.start..range_end_of(&current.fields) {
            if f >= 0 {
                if let Some(field) = model.fields.get(f as usize) {
                    field_names.insert(field.name.clone());
                }
            }
        }
        for slot in range_indices(&current.events) {
            if slot < 0 || slot as usize >= model.events.len() {
                continue;
            }
            let event = &model.events[slot as usize];
            let add_index = current.methods.start + event.add;
            let is_abstract = event.add >= 0
                && add_index < range_end_of(&current.methods)
                && add_index >= 0
                && model
                    .methods
                    .get(add_index as usize)
                    .map(|m| (m.flags & METHOD_ABSTRACT) != 0)
                    .unwrap_or(false);
            if !is_interface && !is_abstract && !field_names.contains(&event.name) {
                continue;
            }
            for relative in [event.add, event.remove] {
                let index = current.methods.start + relative;
                if relative >= 0
                    && index < range_end_of(&current.methods)
                    && index >= 0
                    && (index as usize) < model.methods.len()
                {
                    indices.insert(index);
                }
            }
        }
        collect_nested(
            model,
            current,
            &mut |nested, indices| {
                collect(model, nested, indices);
            },
            indices,
        );
    }
    fn collect_nested(
        model: &MetadataMemberModel,
        current: &MetadataTypeMembers,
        recurse: &mut impl FnMut(&MetadataTypeMembers, &mut HashSet<i32>),
        indices: &mut HashSet<i32>,
    ) {
        for slot in range_indices(&current.nested_types) {
            if slot < 0 || slot as usize >= model.nested_type_indices.len() {
                continue;
            }
            if let Some(nested) = model.type_at(model.nested_type_indices[slot as usize]) {
                if nested.index != current.index {
                    let nested = nested.clone();
                    recurse(&nested, indices);
                }
            }
        }
    }
    let mut indices = HashSet::new();
    collect(model, ty, &mut indices);
    indices
}

/// C# `DelegateMemberIndices` (L2908)。
fn delegate_member_indices(
    model: &MetadataMemberModel,
    naming: &MetadataTypeNaming,
    ty: &MetadataTypeMembers,
) -> HashSet<i32> {
    fn collect(
        model: &MetadataMemberModel,
        naming: &MetadataTypeNaming,
        current: &MetadataTypeMembers,
        indices: &mut HashSet<i32>,
    ) {
        if current.parent_type_index >= 0 {
            let rendered = naming.render(current.parent_type_index);
            if rendered == "System.MulticastDelegate" || rendered == "System.Delegate" {
                for index in current.methods.start..range_end_of(&current.methods) {
                    if index >= 0 && (index as usize) < model.methods.len() {
                        indices.insert(index);
                    }
                }
            }
        }
        for slot in range_indices(&current.nested_types) {
            if slot < 0 || slot as usize >= model.nested_type_indices.len() {
                continue;
            }
            if let Some(nested) = model.type_at(model.nested_type_indices[slot as usize]) {
                if nested.index != current.index {
                    let nested = nested.clone();
                    collect(model, naming, &nested, indices);
                }
            }
        }
    }
    let mut indices = HashSet::new();
    collect(model, naming, ty, &mut indices);
    indices
}

/// C# `StateMachineMethodIndices` (L2947)。
fn state_machine_method_indices(
    model: &MetadataMemberModel,
    ty: &MetadataTypeMembers,
) -> HashSet<i32> {
    fn visit(
        model: &MetadataMemberModel,
        current: &MetadataTypeMembers,
        hidden: bool,
        indices: &mut HashSet<i32>,
    ) {
        let hidden =
            hidden || DisplayClassLambdaFolding::is_state_machine_name(Some(&current.name));
        if hidden {
            for index in current.methods.start..range_end_of(&current.methods) {
                if index >= 0 {
                    if let Some(method) = model.methods.get(index as usize) {
                        indices.insert(method.index);
                    }
                }
            }
        }
        for slot in range_indices(&current.nested_types) {
            if slot < 0 || slot as usize >= model.nested_type_indices.len() {
                continue;
            }
            if let Some(nested) = model.type_at(model.nested_type_indices[slot as usize]) {
                if nested.index != current.index {
                    let nested = nested.clone();
                    visit(model, &nested, hidden, indices);
                }
            }
        }
    }
    let mut indices = HashSet::new();
    visit(model, ty, false, &mut indices);
    indices
}

/// C# `ScriptPath` (L2719)。
fn script_path(root: &Path, ty: &MetadataTypeMembers, taken: &mut HashSet<String>) -> PathBuf {
    let mut directory: PathBuf = if ty.namespace.is_empty() {
        root.to_path_buf()
    } else {
        let mut dir = root.to_path_buf();
        for segment in ty.namespace.split('.') {
            dir.push(safe_name(segment));
        }
        dir
    };
    let mut name = safe_name(&MetadataTypeNaming::simple(&ty.name));
    if name.chars().count() > 120 {
        let name_hash = sha256_hex_upper(ty.name.as_bytes());
        let hash12: String = name_hash.chars().take(12).collect();
        let prefix: String = name.chars().take(107).collect();
        name = format!("{prefix}_{hash12}");
    }
    let mut candidate = directory.join(format!("{name}.cs"));
    if candidate.to_string_lossy().chars().count() > 220 && !ty.namespace.is_empty() {
        let ns_hash = sha256_hex_upper(ty.namespace.as_bytes());
        let ns12: String = ns_hash.chars().take(12).collect();
        let mut first_seg = safe_name(ty.namespace.split('.').next().unwrap_or(""));
        if first_seg.chars().count() > 32 {
            first_seg = first_seg.chars().take(32).collect();
        }
        directory = root.join(format!("{first_seg}_{ns12}"));
        if name.chars().count() > 80 {
            let name_hash = sha256_hex_upper(ty.name.as_bytes());
            let hash8: String = name_hash.chars().take(8).collect();
            let prefix: String = name.chars().take(71).collect();
            name = format!("{prefix}_{hash8}");
        }
        candidate = directory.join(format!("{name}.cs"));
    }
    if taken.insert(candidate.to_string_lossy().into_owned()) {
        return candidate;
    }
    let mut suffix = 2i32;
    loop {
        candidate = directory.join(format!("{name}_{suffix}.cs"));
        if taken.insert(candidate.to_string_lossy().into_owned()) {
            return candidate;
        }
        suffix += 1;
    }
}

fn count_token(source: &str, token: &str) -> i32 {
    let mut count = 0;
    let mut index = 0usize;
    while let Some(found) = source[index..].find(token) {
        count += 1;
        index += found + token.len();
    }
    count
}

fn count_goto_block(source: &str) -> i32 {
    let mut count = 0;
    let mut index = 0usize;
    while let Some(found) = source[index..].find("goto B") {
        let at = index + found;
        let after = at + 6;
        if after < source.len() && source.as_bytes()[after].is_ascii_digit() {
            count += 1;
        }
        index = after;
    }
    count
}

/// 插入顺序计数表（C# Dictionary 枚举序的等价面）。
#[derive(Default)]
struct Counts {
    entries: Vec<(String, i32)>,
}

impl Counts {
    fn add(&mut self, key: &str, delta: i32) {
        match self.entries.iter_mut().find(|(k, _)| k == key) {
            Some((_, value)) => *value += delta,
            None => self.entries.push((key.to_string(), delta)),
        }
    }
    fn merge(&mut self, other: &Counts) {
        for (key, value) in &other.entries {
            self.add(key, *value);
        }
    }
    fn sorted_desc(&self) -> Vec<(String, i32)> {
        let mut out = self.entries.clone();
        out.sort_by(|a, b| b.1.cmp(&a.1));
        out
    }
    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

fn add_leftover(leftovers: &mut Counts, name: &str, count: i32) {
    if count > 0 {
        leftovers.add(name, count);
    }
}

fn count_export_leftovers(source: &str, outcome: &mut RootOutcome) {
    add_leftover(
        &mut outcome.leftovers,
        "call.indirect",
        count_token(source, "call.indirect"),
    );
    add_leftover(&mut outcome.leftovers, "goto B", count_goto_block(source));
    add_leftover(
        &mut outcome.leftovers,
        "int __block",
        count_token(source, "int __block"),
    );
    add_leftover(
        &mut outcome.leftovers,
        "CallUnknown",
        count_token(source, "CallUnknown"),
    );
    add_leftover(
        &mut outcome.leftovers,
        "Il2CppIntrinsics.Invoke",
        count_token(source, "Il2CppIntrinsics.Invoke"),
    );
    add_leftover(
        &mut outcome.leftovers,
        "load.unknown",
        count_token(source, "load.unknown"),
    );
    add_leftover(
        &mut outcome.leftovers,
        "store.unknown",
        count_token(source, "store.unknown"),
    );
}

fn replace_digits(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_digits = false;
    for ch in text.chars() {
        if ch.is_ascii_digit() {
            if !in_digits {
                out.push('N');
                in_digits = true;
            }
        } else {
            in_digits = false;
            out.push(ch);
        }
    }
    out
}

fn format_budget_secs(secs: f64) -> String {
    // C# `{methodBudget.TotalSeconds:0.#}`。
    if secs.fract() == 0.0 {
        format!("{}", secs as i64)
    } else {
        let text = format!("{secs:.1}");
        text.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

/// 导出工作线程数。工作项是「根 × 方法」（方法粒度），所以不再按根数封顶：
/// 只有一个根、几千个方法时同样要能跑满核。
fn resolve_export_workers(root_count: usize) -> usize {
    if root_count == 0 {
        return 1;
    }
    if let Ok(raw) = std::env::var("IL2CPP_EXPORT_JOBS") {
        if !raw.is_empty() {
            if let Ok(parsed) = raw.trim().parse::<i32>() {
                // 先在 i32 里 clamp：负数直接转 usize 会回绕成巨大值。
                let cap_i32 = 16;
                return parsed.clamp(1, cap_i32) as usize;
            }
        }
    }
    // Parallelism is per method (the task table flattens all roots), so a
    // single root type still uses every worker.
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 16)
}

#[derive(Default, Clone, Copy)]
struct Tally {
    methods: i32,
    blocks: i32,
}

impl Tally {
    fn add(&mut self, blocks: i32) {
        if blocks != 0 {
            self.methods += 1;
            self.blocks += blocks;
        }
    }
    fn merge(&mut self, other: Tally) {
        self.methods += other.methods;
        self.blocks += other.blocks;
    }
}

struct RootOutcome {
    output_path: PathBuf,
    members: i32,
    decompiled: i32,
    characters: i64,
    written: bool,
    shell_error: Option<String>,
    dropped_visible: Tally,
    dropped_hidden: Tally,
    emitted_landing: Tally,
    orphan_dead: Tally,
    indirect_dead: Tally,
    other_dead: Tally,
    unresolved_switches: i32,
    flow_rejected: i32,
    flow_mismatch: i32,
    failures: Vec<String>,
    diagnostic_logs: Vec<String>,
    shapes: Counts,
    leftovers: Counts,
    pass_reverts: Counts,
    dom_tree_skips: Counts,
    reductions: Counts,
}

impl RootOutcome {
    fn new(output_path: PathBuf) -> Self {
        Self {
            output_path,
            members: 0,
            decompiled: 0,
            characters: 0,
            written: false,
            shell_error: None,
            dropped_visible: Tally::default(),
            dropped_hidden: Tally::default(),
            emitted_landing: Tally::default(),
            orphan_dead: Tally::default(),
            indirect_dead: Tally::default(),
            other_dead: Tally::default(),
            unresolved_switches: 0,
            flow_rejected: 0,
            flow_mismatch: 0,
            failures: Vec::new(),
            diagnostic_logs: Vec::new(),
            shapes: Counts::default(),
            leftovers: Counts::default(),
            pass_reverts: Counts::default(),
            dom_tree_skips: Counts::default(),
            reductions: Counts::default(),
        }
    }

    /// 把单方法结果并入本根（方法顺序折叠时调用，输出顺序与顺序路径一致）。
    fn merge(&mut self, other: &RootOutcome) {
        self.members += other.members;
        self.decompiled += other.decompiled;
        self.dropped_visible.merge(other.dropped_visible);
        self.dropped_hidden.merge(other.dropped_hidden);
        self.emitted_landing.merge(other.emitted_landing);
        self.orphan_dead.merge(other.orphan_dead);
        self.indirect_dead.merge(other.indirect_dead);
        self.other_dead.merge(other.other_dead);
        self.unresolved_switches += other.unresolved_switches;
        self.flow_rejected += other.flow_rejected;
        self.flow_mismatch += other.flow_mismatch;
        self.failures.extend(other.failures.iter().cloned());
        self.diagnostic_logs.extend(other.diagnostic_logs.iter().cloned());
        self.shapes.merge(&other.shapes);
        self.leftovers.merge(&other.leftovers);
        self.pass_reverts.merge(&other.pass_reverts);
        self.dom_tree_skips.merge(&other.dom_tree_skips);
        self.reductions.merge(&other.reductions);
    }
}

/// 单方法分析结果（方法粒度并行导出用）。
struct MethodPart {
    body: Option<CSharpMethodBody>,
    reason: Option<String>,
    outcome: RootOutcome,
}

#[derive(Clone)]
struct ExportOptions {
    // NOTE(port): consumed by the sidecar compile-fix seam once wired (see
    // module header); carried from clap so the flag round-trips faithfully.
    #[allow(dead_code)]
    allow_lossy_fixes: bool,
    block_scoped_namespaces: bool,
    emit_project_files: bool,
    strict_compile: bool,
    method_budget_secs: f64,
}

fn validate_method_budget(value: Option<f64>) -> Result<f64, String> {
    // C# upper bound: `TimeSpan.FromSeconds` throws `OverflowException`
    // for values above `TimeSpan.MaxValue.TotalSeconds` (~9.223e11), and
    // the C# handler surfaces that as exit 1 before exporting anything.
    // Mirror the bound here so absurd values (e.g. 1e30, which clap parses
    // fine) fail fast instead of panicking inside `BudgetGuard`.
    const TIME_SPAN_MAX_SECS: f64 = 922_337_203_685.477_580_7;
    match value {
        None => Ok(EXPORT_METHOD_TIME_BUDGET_SECS),
        Some(secs) if secs > 0.0 && secs.is_finite() && secs <= TIME_SPAN_MAX_SECS => Ok(secs),
        Some(_) => Err("--method-budget requires a positive number of seconds (e.g. --method-budget 30).".to_string()),
    }
}

/// NOTE(port): sidecar 编译循环的接缝面（见模块头）。当前不假装编译：
/// 返回已写出的空诊断，由调用方报告计数（sidecar 接入后替换此函数体）。
struct SidecarCompileOutcome {
    errors: Vec<String>,
}

fn sidecar_compile_audit(_output_dir: &Path) -> SidecarCompileOutcome {
    eprintln!(
        "  [NOTE(port)] Roslyn compile/fix loop is a sidecar seam; not wired yet, compile-errors.txt is written empty."
    );
    SidecarCompileOutcome { errors: Vec::new() }
}

struct ExportCoreResult {
    exit_code: i32,
    emitted_intrinsics: bool,
}

/// C# `ExportSingleAssemblyCore` (L2020) 的 Rust 面。`project_references` /
/// `asmdef_references` 为多程序集模式的同级工程引用；`skip_intrinsics`
/// 对应 C# 的 `skipIntrinsicsBecauseInherited`。
#[allow(clippy::too_many_arguments)]
fn export_single_assembly_core(
    session: &Arc<NativeDecompilerSession>,
    model: &MetadataMemberModel,
    graph: &Il2CppTypeGraph,
    output: &Path,
    image_name: &str,
    filter_spec: Option<&str>,
    options: &ExportOptions,
    project_references: Option<Vec<String>>,
    asmdef_references: Option<Vec<String>>,
    skip_intrinsics_because_inherited: bool,
) -> Result<ExportCoreResult, String> {
    std::fs::create_dir_all(output).map_err(|e| e.to_string())?;
    session
        .specialization_withdrawals()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clear();
    let naming = MetadataTypeNaming::new(model, Some(graph));
    let addresses = session.method_body_addresses(model, &naming);
    let roots = filter_roots(model, image_name, filter_spec);
    println!("[{image_name}] {} root types after filtering", roots.len());
    flush_stdout();

    // 诊断：只列每个方法定义取哪一份机器码当方法体（C# L2055-2084）。
    if std::env::var("IL2CPP_LIST_BODIES").ok().as_deref() == Some("1") {
        let mut by_token: HashMap<(String, u32), Vec<_>> = HashMap::new();
        for record in session.methods() {
            if let Some(token) = record.token {
                by_token
                    .entry((record.image_name.clone(), token))
                    .or_default()
                    .push(record);
            }
        }
        for group in by_token.values_mut() {
            group.sort_by_key(|r| r.address);
        }
        for ty in &roots {
            for method in reachable(model, ty) {
                let Some(&body_address) = addresses.get(&method.index) else {
                    continue;
                };
                if body_address == 0 {
                    continue;
                }
                let chosen = session.record_at(body_address);
                let alternatives: Vec<_> = match &chosen {
                    Some(record) => by_token
                        .get(&(record.image_name.clone(), method.token))
                        .cloned()
                        .unwrap_or_default(),
                    None => Vec::new(),
                };
                let alts: Vec<String> = alternatives
                    .iter()
                    .filter(|r| r.address != body_address)
                    .take(24)
                    .map(|r| format!("0x{:X} {}", r.address, r.name))
                    .collect();
                println!(
                    "[body] idx={} token=0x{:08X} gm={} type={} method={} addr=0x{:X} n={} rec={} root={} alts={}",
                    method.index,
                    method.token,
                    if method.generic_container_index >= 0 {
                        1
                    } else {
                        0
                    },
                    naming.definition_name(method.declaring_type_index, true, true),
                    method.name,
                    body_address,
                    alternatives.len(),
                    chosen.map(|r| r.name).unwrap_or_default(),
                    ty.full_name(),
                    alts.join(" || ")
                );
            }
        }
        return Ok(ExportCoreResult {
            exit_code: 0,
            emitted_intrinsics: false,
        });
    }

    // 预先计算每根的跳过集合与委托名字面（naming 随后移交壳发射器）。
    let per_root_skips: Vec<HashSet<i32>> = roots
        .iter()
        .map(|ty| {
            let mut skips = event_accessor_indices(model, ty);
            skips.extend(delegate_member_indices(model, &naming, ty));
            skips
        })
        .collect();
    let per_root_hidden: Vec<HashSet<i32>> = roots
        .iter()
        .map(|ty| state_machine_method_indices(model, ty))
        .collect();
    let per_root_methods: Vec<Vec<MetadataMethodMember>> =
        roots.iter().map(|ty| reachable(model, ty)).collect();

    // C# 把真实 catalog 传进壳发射器（Program.cs:1362,1662,1992）：会话的
    // canonical catalog 经 emit 侧适配器包成 IShellAttributeCatalog 面。
    let shell_attributes: Option<Arc<dyn IShellAttributeCatalog>> =
        session.custom_attributes().map(|catalog| {
            Arc::new(ShellAttributeCatalogAdapter::new(catalog)) as Arc<dyn IShellAttributeCatalog>
        });
    let emitter = CSharpTypeShellEmitter::new_with(
        model,
        naming,
        shell_attributes,
        options.block_scoped_namespaces,
    );

    let worker_count = resolve_export_workers(roots.len());
    if worker_count > 1 {
        session.warmup_shared_indexes().map_err(|e| e.to_string())?;
        println!(
            "[{image_name}] exporting in parallel with {worker_count} threads ({} root types)",
            roots.len()
        );
        flush_stdout();
        // 并行 worker 会话与发射钩子作用域由 export_core_roots 在各工作
        // 线程内自建（钩子是 thread_local 面，必须装在分析所在线程上）。
    }

    // 未知调用普查（C# UnknownCallCensus.Current）。
    let census = Arc::new(UnknownCallCensus::new());
    UnknownCallCensus::set_current(Some(census.clone()));

    let result = export_core_roots(
        session,
        &census,
        &emitter,
        model,
        &roots,
        &per_root_methods,
        &per_root_skips,
        &per_root_hidden,
        &addresses,
        output,
        image_name,
        worker_count,
        options.method_budget_secs,
    );
    let outcomes = match result {
        Ok(outcomes) => outcomes,
        Err(e) => {
            UnknownCallCensus::set_current(None);
            return Err(e);
        }
    };
    UnknownCallCensus::set_current(None);

    // 按确定性顺序汇总（C# L2373-2412）。
    let mut files = 0i32;
    let mut members = 0i32;
    let mut decompiled = 0i32;
    let mut characters = 0i64;
    let mut dropped_visible = Tally::default();
    let mut dropped_hidden = Tally::default();
    let mut emitted_landing = Tally::default();
    let mut orphan_dead = Tally::default();
    let mut indirect_dead = Tally::default();
    let mut other_dead = Tally::default();
    let mut unresolved_switches = 0i32;
    let mut flow_rejected = 0i32;
    let mut flow_mismatch = 0i32;
    let mut failures: Vec<String> = Vec::new();
    let mut shapes = Counts::default();
    let mut leftovers = Counts::default();
    let mut pass_reverts = Counts::default();
    let mut dom_tree_skips = Counts::default();
    let mut reductions = Counts::default();
    for outcome in outcomes.iter().filter_map(|o| o.as_ref()) {
        if worker_count > 1 {
            if let Some(shell_error) = &outcome.shell_error {
                eprintln!("{shell_error}");
            }
        }
        members += outcome.members;
        decompiled += outcome.decompiled;
        characters += outcome.characters;
        if outcome.written {
            files += 1;
        }
        dropped_visible.merge(outcome.dropped_visible);
        dropped_hidden.merge(outcome.dropped_hidden);
        emitted_landing.merge(outcome.emitted_landing);
        orphan_dead.merge(outcome.orphan_dead);
        indirect_dead.merge(outcome.indirect_dead);
        other_dead.merge(outcome.other_dead);
        unresolved_switches += outcome.unresolved_switches;
        flow_rejected += outcome.flow_rejected;
        flow_mismatch += outcome.flow_mismatch;
        failures.extend(outcome.failures.iter().cloned());
        shapes.merge(&outcome.shapes);
        leftovers.merge(&outcome.leftovers);
        pass_reverts.merge(&outcome.pass_reverts);
        dom_tree_skips.merge(&outcome.dom_tree_skips);
        reductions.merge(&outcome.reductions);
    }

    println!(
        "Exported {files} types ({members} methods, {decompiled} with decompiled bodies) to {}",
        output.display()
    );
    for (shape, count) in shapes.sorted_desc() {
        println!("  Control-flow {shape}: {count}");
    }
    for (leftover, count) in leftovers.sorted_desc() {
        println!("  Leftover {leftover}: {count}");
    }

    let withdrawals: Vec<(String, i32, i32)> = session
        .specialization_withdrawals()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .iter()
        .map(|(method, specialized, plain)| (method.to_string(), *specialized, *plain))
        .collect();
    if !withdrawals.is_empty() {
        println!(
            "  Specialization withdrawn: {} methods (specialized version had more leftovers; emitted unspecialized)",
            withdrawals.len()
        );
        for (method, specialized, plain) in &withdrawals {
            println!("    SpecWithdrawn {method} specialized {specialized} / plain {plain}");
        }
    }
    for (shape, count) in reductions.sorted_desc().into_iter().take(12) {
        println!("  {count:>5} × {shape}");
    }

    // coverage.md 报告（C# L2442-2518 原样文本面）。
    let mut report = String::new();
    report.push_str("# Export Coverage\n\n");
    report.push_str(&format!("- Root types: {files}\n"));
    report.push_str(&format!("- Total methods: {members}\n"));
    report.push_str(&format!("- Emitted code: {decompiled}\n"));
    report.push_str(&format!("- Total failures: {}\n", failures.len()));
    report.push_str(&format!(
        "- **Incomplete logic** (blocks reachable via LSDA exception edges but missing from output): {} methods / {} blocks (plus hidden state-machine MoveNext {} / {} blocks, not emitted separately)\n",
        dropped_visible.methods, dropped_visible.blocks, dropped_hidden.methods, dropped_hidden.blocks
    ));
    report.push_str(&format!(
        "- Emitted exception landing pads (reachable only via exception edges, in try/catch or explicit flow): {} methods / {} blocks\n",
        emitted_landing.methods, emitted_landing.blocks
    ));
    report.push_str(&format!(
        "- Orphan dead blocks in exception methods (unreachable normally and via exception edges): {} methods / {} blocks\n",
        orphan_dead.methods, orphan_dead.blocks
    ));
    report.push_str(&format!(
        "- Unreachable blocks due to unresolved indirect branches: {} methods / {} blocks\n",
        indirect_dead.methods, indirect_dead.blocks
    ));
    report.push_str(&format!(
        "- Other unreachable dead blocks (orphans from resolved jump tables, etc.): {} methods / {} blocks\n",
        other_dead.methods, other_dead.blocks
    ));
    report.push_str(&format!(
        "- Unresolved indirect branches (jump tables): {unresolved_switches}\n"
    ));
    report.push_str(&format!("- Output characters: {characters}\n"));
    report.push_str("\n## Control-flow shapes\n\n");
    for (kind, count) in shapes.sorted_desc() {
        let ratio = if decompiled == 0 {
            0.0
        } else {
            count as f64 / decompiled as f64
        };
        report.push_str(&format!("- {kind}：{count}（{:.1}%）\n", ratio * 100.0));
    }
    if !leftovers.is_empty() {
        report.push_str("\n## Unconsumed leftovers\n\n");
        for (kind, count) in leftovers.sorted_desc() {
            report.push_str(&format!("- {kind}: {count}\n"));
        }
    }
    report.push_str("\n## Control-flow equivalence gate\n\n");
    report.push_str(&format!("- Methods whose region-reduction output was rejected: {flow_rejected}\n"));
    report.push_str(&format!(
        "- Methods whose explicit flow is still not equivalent to the CFG: {flow_mismatch}\n"
    ));
    for (pass, count) in pass_reverts.sorted_desc() {
        report.push_str(&format!("- Reverted {pass}: {count} times\n"));
    }
    if !dom_tree_skips.is_empty() {
        report.push_str("\n## Dominator-tree structuring skip reasons\n\n");
        for (why, count) in dom_tree_skips.sorted_desc() {
            report.push_str(&format!("- {count} × {why}\n"));
        }
    }
    if !reductions.is_empty() {
        report.push_str("\n## Reduction failure shapes\n\n");
        for (shape, count) in reductions.sorted_desc().into_iter().take(24) {
            report.push_str(&format!("- {count} × {shape}\n"));
        }
    }
    if !failures.is_empty() {
        let failures_text = failures
            .iter()
            .map(|f| format!("{f}\n"))
            .collect::<String>();
        write_text(&output.join("failures.txt"), &failures_text)?;
        println!("  {} methods failed to decompile; see failures.txt", failures.len());
        report.push_str("\n## Failed methods\n\n");
        for failure in failures.iter().take(200) {
            report.push_str(&format!("- {failure}\n"));
        }
    }
    write_text(&output.join("coverage.md"), &report)?;

    let mut emitted_intrinsics = false;
    if !skip_intrinsics_because_inherited
        && export_project_writer::write_intrinsics_if_needed(output)
    {
        emitted_intrinsics = true;
        println!("Writing Il2CppIntrinsics.g.cs (exported code references Il2CppIntrinsics)");
    }

    // 工程文件（C# L2597-2617）；stub 的 Roslyn 发射属 sidecar 缝（见模块头）。
    if options.emit_project_files {
        let exported_image_index = model
            .images
            .iter()
            .find(|i| i.name.eq_ignore_ascii_case(image_name))
            .map(|i| i.index);
        if let Some(index) = exported_image_index {
            let friends: Option<Vec<String>> = session
                .friend_assembly_map()
                .and_then(|map| map.get(&index).cloned())
                .map(|set| set.into_iter().collect());
            if let Some(friends) = &friends {
                if !friends.is_empty() {
                    export_project_writer::write_assembly_info_if_needed(output, Some(friends));
                }
            }
        }
        // NOTE(port): DiskStubTargetFramework 来自 sidecar stub 发射会话；当前无桩落盘 → netstandard2.1。
        let project_options = ExportProjectOptions {
            target_framework: "netstandard2.1".to_string(),
            lang_version: "latest".to_string(),
            allow_unsafe_blocks: true,
            emit_asmdef: true,
            assembly_references: None,
            project_references: project_references.clone(),
        };
        let csproj_path =
            export_project_writer::write_csproj(output, image_name, Some(&project_options));
        let asmdef_path = export_project_writer::write_asmdef(
            output,
            image_name,
            true,
            asmdef_references.as_deref(),
        );
        println!(
            "Writing project files: {}, {}",
            csproj_path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default(),
            asmdef_path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default()
        );
    }

    // 编译诊断补写/审计循环（C# L2619-2693）→ sidecar 缝。
    let compile_outcome = sidecar_compile_audit(output);
    let compile_errors = &compile_outcome.errors;
    println!("Compile errors: {}", compile_errors.len());
    let errors_text = compile_errors
        .iter()
        .map(|e| format!("{e}\n"))
        .collect::<String>();
    write_text(&output.join("compile-errors.txt"), &errors_text)?;
    if census.entry_count() > 0 {
        write_text(&output.join("unknown-calls.txt"), &census.render_with(200))?;
        println!(
            "  {} unrecognized direct-call target addresses; see unknown-calls.txt",
            census.entry_count()
        );
    }

    let exit_code = if !failures.is_empty() {
        2
    } else if options.strict_compile && !compile_errors.is_empty() {
        4
    } else {
        0
    };
    Ok(ExportCoreResult {
        exit_code,
        emitted_intrinsics,
    })
}

#[allow(clippy::too_many_arguments)]
fn export_core_roots(
    session: &Arc<NativeDecompilerSession>,
    census: &Arc<UnknownCallCensus>,
    emitter: &CSharpTypeShellEmitter,
    model: &MetadataMemberModel,
    roots: &[MetadataTypeMembers],
    per_root_methods: &[Vec<MetadataMethodMember>],
    per_root_skips: &[HashSet<i32>],
    per_root_hidden: &[HashSet<i32>],
    addresses: &HashMap<i32, u64>,
    output: &Path,
    image_name: &str,
    worker_count: usize,
    method_budget_secs: f64,
) -> Result<Vec<Option<RootOutcome>>, String> {
    // 预先按确定性顺序分配每个根类型的输出文件路径（C# L2116-2121）。
    let mut taken: HashSet<String> = HashSet::new();
    let planned_paths: Vec<PathBuf> = roots
        .iter()
        .map(|ty| script_path(output, ty, &mut taken))
        .collect();
    let thread_budget_secs = method_budget_secs;

    if worker_count > 1 && !roots.is_empty() {
        return export_core_roots_parallel(
            session,
            census,
            emitter,
            roots,
            per_root_methods,
            per_root_skips,
            per_root_hidden,
            addresses,
            &planned_paths,
            image_name,
            worker_count,
            thread_budget_secs,
        );
    }

    if khymics_pipeline::mem_trace::enabled() {
        eprintln!(
            "[mem] baseline live={}KB allocs={} frees={}",
            khymics_pipeline::mem_trace::live() / 1024,
            khymics_pipeline::mem_trace::allocs(),
            khymics_pipeline::mem_trace::frees()
        );
    }
    let mut outcomes: Vec<Option<RootOutcome>> = (0..roots.len()).map(|_| None).collect();
    for (root_index, ty) in roots.iter().enumerate() {
        let outcome = process_one_root(
            session,
            emitter,
            ty,
            &per_root_methods[root_index],
            &per_root_skips[root_index],
            &per_root_hidden[root_index],
            addresses,
            planned_paths[root_index].clone(),
            1,
            thread_budget_secs,
        );
        for log in &outcome.diagnostic_logs {
            println!("{log}");
        }
        if let Some(shell_error) = &outcome.shell_error {
            eprintln!("{shell_error}");
        } else if outcome.written {
            println!(
                "  Wrote {}",
                outcome
                    .output_path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default()
            );
        }
        flush_stdout();
        outcomes[root_index] = Some(outcome);
        if std::env::var("IL2CPP_TRACE_CACHES").is_ok() {
            eprintln!("[caches] {}", session.cache_stats());
        }
        if khymics_pipeline::mem_trace::enabled() {
            eprintln!(
                "[mem] after-root {} live={}KB allocs={} frees={}",
                ty.name,
                khymics_pipeline::mem_trace::live() / 1024,
                khymics_pipeline::mem_trace::allocs(),
                khymics_pipeline::mem_trace::frees()
            );
        }
    }
    let _ = (model, output, census);
    Ok(outcomes)
}


fn trace_records_enabled() -> bool {
    static VALUE: OnceLock<bool> = OnceLock::new();
    *VALUE.get_or_init(|| {
        std::env::var("IL2CPP_TRACE_RECORDS").ok().as_deref() == Some("1")
    })
}

/// 单方法分析 + 体发射（`process_one_root` 方法循环的逐方法体），
/// 顺序根路径与方法粒度并行导出共用。
#[allow(clippy::too_many_arguments)]
fn analyze_one_method(
    worker: &NativeDecompilerSession,
    ty: &MetadataTypeMembers,
    method: &MetadataMethodMember,
    address: u64,
    hidden_methods: &HashSet<i32>,
    thread_budget_secs: f64,
) -> MethodPart {
    let mut outcome = RootOutcome::new(PathBuf::new());
    let mut body_out: Option<CSharpMethodBody> = None;
    let mut reason_out: Option<String> = None;
    let _activity = khymics_core::model::activity::begin_method(format!(
        "{}::{} token=0x{:08X} addr=0x{:X}",
        ty.full_name(),
        method.name,
        method.token,
        address
    ));
    let budget = BudgetGuard::new(thread_budget_secs);
    let mem_trace = khymics_pipeline::mem_trace::enabled();
    if mem_trace {
        eprintln!("[mem-one] start {} live={}KB", method.name, khymics_pipeline::mem_trace::live() / 1024);
    }
    match worker.analyze_address(address, &budget.token) {
        Ok(result) => {
            if mem_trace {
                eprintln!("[mem-one] analyzed {} live={}KB", method.name, khymics_pipeline::mem_trace::live() / 1024);
            }
            if let Some(structured) = &result.unit.structured {
                let delegate_facts: Arc<dyn IDelegateTypeLookup> = worker.adapters().clone();
                let previous_delegates = DelegateTypes::enter(Some(delegate_facts));
                let body = CSharpEmitter::emit_body(
                    structured,
                    worker.enum_members(),
                    worker.parameter_defaults(),
                    None,
                );
                DelegateTypes::leave(previous_delegates);
                let body_text = body.body.to_text();
                if mem_trace {
                    eprintln!("[mem-one] emitted {} live={}KB", method.name, khymics_pipeline::mem_trace::live() / 1024);
                }
                if trace_records_enabled() {
                    eprintln!(
                        "[rec] idx={} name={} addr=0x{:X} invoke={} residue={} len={} type={} rec={}",
                        method.index,
                        method.name,
                        address,
                        count_token(&body_text, "Il2CppIntrinsics.Invoke"),
                        count_token(&body_text, "Il2CppIntrinsics."),
                        body_text.len(),
                        ty.full_name(),
                        worker
                            .record_at(address)
                            .map(|r| r.name)
                            .unwrap_or_default()
                    );
                }
                count_export_leftovers(&body_text, &mut outcome);
                outcome.decompiled += 1;
                let fallback_name = format!("{:?}", structured.fallback);
                outcome.shapes.add(&fallback_name, 1);
                let unreachable = UnreachableBlockCensus::of(structured);
                if hidden_methods.contains(&method.index) {
                    outcome.dropped_hidden.add(unreachable.dropped_landing);
                } else {
                    outcome.dropped_visible.add(unreachable.dropped_landing);
                }
                outcome.emitted_landing.add(unreachable.emitted_landing);
                outcome
                    .orphan_dead
                    .add(unreachable.orphan_in_exception_method);
                outcome
                    .indirect_dead
                    .add(unreachable.behind_unresolved_indirect);
                outcome.other_dead.add(unreachable.other_dead);
                // C# counts this once per method (`Diagnostics.Any(...)`),
                // not once per diagnostic occurrence.
                if structured
                    .diagnostics
                    .iter()
                    .any(|d| d.code.as_ref() == "STR_CFG_INDIRECT_UNRESOLVED")
                {
                    outcome.unresolved_switches += 1;
                }
                for diagnostic in structured.diagnostics.iter() {
                    let code = diagnostic.code.as_ref();
                    let message = diagnostic.message.as_ref();
                    match code {
                        "STR_CFG_INDIRECT_UNRESOLVED" => {
                            if trace_records_enabled() {
                                outcome.diagnostic_logs.push(format!(
                                    "    IndirectUnresolved {}::{} token:0x{:08X} {}",
                                    ty.full_name(),
                                    method.name,
                                    method.token,
                                    message
                                ));
                            }
                        }
                        "STR_REGION_FLOW_REJECTED" => {
                            outcome.flow_rejected += 1;
                            outcome.diagnostic_logs.push(format!(
                                "    FlowRejected {}::{} token:0x{:08X}",
                                ty.full_name(),
                                method.name,
                                method.token
                            ));
                        }
                        "STR_FLOW_MISMATCH" => {
                            outcome.flow_mismatch += 1;
                            outcome.diagnostic_logs.push(format!(
                                "    FlowMismatch {}::{} token:0x{:08X} {}",
                                ty.full_name(),
                                method.name,
                                method.token,
                                message
                            ));
                        }
                        "STR_PASS_REVERTED" => {
                            // C#: `sp > 0 ? message[..sp] : message` — a
                            // leading space keeps the whole message.
                            let pass = match message.find(' ') {
                                Some(sp) if sp > 0 => &message[..sp],
                                _ => message,
                            };
                            outcome.pass_reverts.add(pass, 1);
                            outcome.diagnostic_logs.push(format!(
                                "    PassReverted {}::{} token:0x{:08X} {}",
                                ty.full_name(),
                                method.name,
                                method.token,
                                message
                            ));
                        }
                        _ => {}
                    }
                    if code == "STR_IRREDUCIBLE_CFG" {
                        outcome.diagnostic_logs.push(format!(
                            "    Irreducible {}::{} token:0x{:08X}",
                            ty.full_name(),
                            method.name,
                            method.token
                        ));
                    }
                    if code == "STR_DOMTREE_SKIPPED" {
                        outcome.dom_tree_skips.add(message, 1);
                    }
                    if code == "STR_REGION_REDUCTION_FAILED" {
                        let shape = replace_digits(message);
                        outcome.reductions.add(&shape, 1);
                    }
                }
                if structured.fallback == StructuringFallback::Goto {
                    outcome.diagnostic_logs.push(format!(
                        "    Goto {}::{} token:0x{:08X}",
                        ty.full_name(),
                        method.name,
                        method.token
                    ));
                } else if structured.fallback == StructuringFallback::DominatorTree {
                    outcome.diagnostic_logs.push(format!(
                        "    DomTree {}::{} token:0x{:08X}",
                        ty.full_name(),
                        method.name,
                        method.token
                    ));
                }
                body_out = Some(body);
            } else {
                reason_out = Some("control flow could not be structured".to_string());
            }
            if mem_trace {
                eprintln!("[mem-one] kept {} live={}KB", method.name, khymics_pipeline::mem_trace::live() / 1024);
            }
            if std::env::var("IL2CPP_TRACE_CACHES").is_ok() {
                eprintln!("[caches-one] {} {}", method.name, worker.cache_stats());
            }
        }
        Err(error) => {
            let reason = if error.is_cancelled() {
                format!(
                    "exceeded per-method time budget of {} seconds",
                    format_budget_secs(thread_budget_secs)
                )
            } else {
                // C# failure text is `exception.Message` plus the first
                // stack frame in `（{origin}）` when a stack trace
                // exists. Rust `PipelineError` carries no stack, so
                // the message alone is the faithful part available
                // here (the parenthetical type name was invented).
                let (_type_name, message) = error.type_and_message();
                message
            };
            reason_out = Some(reason.clone());
            outcome.failures.push(format!(
                "0x{address:X} {}::{}：{reason}",
                ty.full_name(),
                method.name
            ));
        }
    }
    drop(budget);
    MethodPart {
        body: body_out,
        reason: reason_out,
        outcome,
    }
}

/// 单根处理体（顺序与并行两路共用）：逐方法分析、壳发射、写文件。
/// `worker_count == 1` 时保留逐根/逐方法的进度打印（与旧顺序循环逐字一致）；
/// 并行时只回 outcome，进度由工作线程按完成数汇总打印。
#[allow(clippy::too_many_arguments)]
fn process_one_root(
    worker: &NativeDecompilerSession,
    emitter: &CSharpTypeShellEmitter,
    ty: &MetadataTypeMembers,
    methods: &[MetadataMethodMember],
    skips: &HashSet<i32>,
    hidden_methods: &HashSet<i32>,
    addresses: &HashMap<i32, u64>,
    output_path: PathBuf,
    worker_count: usize,
    thread_budget_secs: f64,
) -> RootOutcome {
    let mut outcome = RootOutcome::new(output_path);
    if worker_count == 1 {
        let pending = methods
            .iter()
            .filter(|m| {
                addresses.get(&m.index).map(|a| *a != 0).unwrap_or(false)
                    && !skips.contains(&m.index)
            })
            .count();
        println!("  Analyzing {} ({} methods)", ty.full_name(), pending);
        flush_stdout();
    }

    let mut bodies: HashMap<i32, khymics_emit::csharp_type_shell_emitter::CSharpMethodBody> =
        HashMap::new();
    let mut reasons: HashMap<i32, String> = HashMap::new();
    for method in methods {
        outcome.members += 1;
        let Some(&address) = addresses.get(&method.index) else {
            continue;
        };
        if address == 0 || skips.contains(&method.index) {
            continue;
        }
        if worker_count == 1 {
            println!("    {}::{} 0x{:X}", ty.name, method.name, address);
        }
        let part = analyze_one_method(
            worker,
            ty,
            method,
            address,
            hidden_methods,
            thread_budget_secs,
        );
        outcome.merge(&part.outcome);
        if let Some(body) = part.body {
            bodies.insert(method.index, body);
        }
        if let Some(reason) = part.reason {
            reasons.insert(method.index, reason);
        }
    }

    finish_root(worker, emitter, ty, bodies, reasons, addresses, outcome)
}

/// 壳发射 + 写文件（顺序与并行两路共用）。
fn finish_root(
    worker: &NativeDecompilerSession,
    emitter: &CSharpTypeShellEmitter,
    ty: &MetadataTypeMembers,
    bodies: HashMap<i32, CSharpMethodBody>,
    reasons: HashMap<i32, String>,
    addresses: &HashMap<i32, u64>,
    mut outcome: RootOutcome,
) -> RootOutcome {
    let bodies_record = Bodies {
        emitted: bodies,
        addresses: addresses.clone(),
        failures: reasons,
    };
    let delegate_facts: Arc<dyn IDelegateTypeLookup> = worker.adapters().clone();
    let previous_delegates = DelegateTypes::enter(Some(delegate_facts));
    let emitted = emitter.emit(ty.index, &bodies_record, None);
    DelegateTypes::leave(previous_delegates);
    match emitted {
        Ok(source) => {
            if let Some(parent) = outcome.output_path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            if let Err(e) = std::fs::write(&outcome.output_path, &source) {
                outcome
                    .failures
                    .push(format!("[shell] {}：{e}", ty.full_name()));
                outcome.shell_error = Some(format!("  Shell emission failed for {}: {e}", ty.full_name()));
            } else {
                outcome.written = true;
                // C# `source.Length` counts UTF-16 code units.
                outcome.characters = source.encode_utf16().count() as i64;
            }
        }
        Err(e) => {
            outcome
                .failures
                .push(format!("[shell] {}：{e}", ty.full_name()));
            outcome.shell_error = Some(format!("  Shell emission failed for {}: {e}", ty.full_name()));
        }
    }

    outcome
}

/// 真并行导出（按方法认领）：
/// 每线程自建一个 `create_parallel_worker()` 会话并进入发射钩子作用域
/// （钩子面是 thread_local 的，装在分析所在线程）；512 MiB 栈避免深递归。
/// 工作项是「根 × 方法」：跨所有根拉平成任务队列，线程用 AtomicUsize 认领；
/// 每个方法的结果按（根, 方法序）回填预分配槽，汇合后按根与方法顺序合并，
/// 输出顺序与顺序路径一致。进度按完成方法数每 200 个打印一次。
#[allow(clippy::too_many_arguments)]
fn export_core_roots_parallel(
    session: &Arc<NativeDecompilerSession>,
    census: &Arc<UnknownCallCensus>,
    emitter: &CSharpTypeShellEmitter,
    roots: &[MetadataTypeMembers],
    per_root_methods: &[Vec<MetadataMethodMember>],
    per_root_skips: &[HashSet<i32>],
    per_root_hidden: &[HashSet<i32>],
    addresses: &HashMap<i32, u64>,
    planned_paths: &[PathBuf],
    image_name: &str,
    worker_count: usize,
    thread_budget_secs: f64,
) -> Result<Vec<Option<RootOutcome>>, String> {
    // 拉平任务表：只含可分析的方法（有地址且未被跳过）。
    let mut tasks: Vec<(usize, usize, u64)> = Vec::new();
    for (root_index, methods) in per_root_methods.iter().enumerate() {
        let skips = &per_root_skips[root_index];
        for (method_index, method) in methods.iter().enumerate() {
            let Some(&address) = addresses.get(&method.index) else {
                continue;
            };
            if address == 0 || skips.contains(&method.index) {
                continue;
            }
            tasks.push((root_index, method_index, address));
        }
    }
    // 大方法先跑：按符号大小降序排任务，避免末尾拖长尾（结果按 (root, method) 槽回填，顺序无关）。
    {
        let mut sizes: HashMap<u64, u64> = HashMap::new();
        for symbol in session.image().symbols() {
            if symbol.size > 0 {
                sizes.entry(symbol.virtual_address).or_insert(symbol.size);
            }
        }
        if !sizes.is_empty() {
            tasks.sort_by(|left, right| {
                let left_size = sizes.get(&left.2).copied().unwrap_or(0);
                let right_size = sizes.get(&right.2).copied().unwrap_or(0);
                right_size.cmp(&left_size)
            });
        }
    }

    let parts: Arc<Mutex<Vec<Vec<Option<MethodPart>>>>> = Arc::new(Mutex::new(
        per_root_methods
            .iter()
            .map(|methods| (0..methods.len()).map(|_| None).collect())
            .collect(),
    ));
    let next_task = Arc::new(AtomicUsize::new(0));
    let completed = Arc::new(AtomicUsize::new(0));
    let init_errors: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    const WORKER_STACK_BYTES: usize = 512 * 1024 * 1024;
    let task_count = tasks.len();

    if task_count > 0 {
        std::thread::scope(|scope| {
            for _ in 0..worker_count {
                let session = session;
                let census = census;
                let roots = roots;
                let per_root_methods = per_root_methods;
                let per_root_hidden = per_root_hidden;
                let tasks = &tasks;
                let parts = &parts;
                let next_task = &next_task;
                let completed = &completed;
                let init_errors = &init_errors;
                let image_name = image_name;
                let spawned = std::thread::Builder::new()
                    .stack_size(WORKER_STACK_BYTES)
                    .spawn_scoped(scope, move || {
                        // 未知调用普查是进程级单槽（全局 Mutex 面，非 thread_local）：
                        // 所有工作线程共用调用方装上的同一份 census Arc，在此重装同一
                        // Arc 与调用方口径一致；清 None 只能由调用方在 scope 汇合后
                        // 做，线程内清会竞态清掉兄弟线程仍在用的当前值。
                        UnknownCallCensus::set_current(Some(census.clone()));
                        let worker = match session.create_parallel_worker() {
                            Ok(worker) => worker,
                            Err(e) => {
                                init_errors
                                    .lock()
                                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                                    .push(format!("Failed to create parallel worker session: {e}"));
                                return;
                            }
                        };
                        // 钩子作用域在本线程进入、随本线程退出而释放（thread_local 面）。
                        let _hooks_scope = worker.enter_emit_hooks_scope();
                        // 每方法读一次环境变量（libc 锁 + 分配）没必要：循环外读一次。
                        let trace_time = std::env::var("KHYMICS_TRACE_METHOD_TIME").is_ok();
                        loop {
                            let task_index = next_task.fetch_add(1, Ordering::SeqCst);
                            if task_index >= task_count {
                                break;
                            }
                            let (root_index, method_index, address) = tasks[task_index];
                            let method = &per_root_methods[root_index][method_index];
                            let started = std::time::Instant::now();
                            if trace_time {
                                eprintln!(
                                    "[method] start {}::{}",
                                    roots[root_index].name, method.name
                                );
                            }
                            let part = analyze_one_method(
                                &worker,
                                &roots[root_index],
                                method,
                                address,
                                &per_root_hidden[root_index],
                                thread_budget_secs,
                            );
                            if trace_time {
                                eprintln!(
                                    "[method] done {}ms {}::{}",
                                    started.elapsed().as_millis(),
                                    roots[root_index].name,
                                    method.name
                                );
                            }
                            parts
                                .lock()
                                .unwrap_or_else(|poisoned| poisoned.into_inner())[root_index]
                                [method_index] = Some(part);
                            let done = completed.fetch_add(1, Ordering::SeqCst) + 1;
                            if done % 200 == 0 || done == task_count {
                                println!("  [{image_name}] progress {done}/{task_count} methods");
                                flush_stdout();
                            }
                        }
                        if std::env::var("IL2CPP_TRACE_CACHES").is_ok() {
                            eprintln!("[caches] {}", worker.cache_stats());
                        }
                    });
                if let Err(e) = spawned {
                    init_errors
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .push(format!("Failed to start export thread: {e}"));
                }
            }
        });
    }
    {
        let init_errors = init_errors
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if !init_errors.is_empty() {
            return Err(init_errors.join("；"));
        }
    }

    // 汇合后逐根装配：按方法序合并单方法结果，保证输出顺序与顺序路径一致。
    let mut parts = parts
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut results: Vec<Option<RootOutcome>> = (0..roots.len()).map(|_| None).collect();
    for root_index in 0..roots.len() {
        let ty = &roots[root_index];
        let methods = &per_root_methods[root_index];
        let mut outcome = RootOutcome::new(planned_paths[root_index].clone());
        outcome.members = methods.len() as i32;
        let mut bodies: HashMap<i32, CSharpMethodBody> = HashMap::new();
        let mut reasons: HashMap<i32, String> = HashMap::new();
        for (method_index, method) in methods.iter().enumerate() {
            let Some(part) = parts[root_index][method_index].take() else {
                continue;
            };
            outcome.merge(&part.outcome);
            if let Some(body) = part.body {
                bodies.insert(method.index, body);
            }
            if let Some(reason) = part.reason {
                reasons.insert(method.index, reason);
            }
        }
        results[root_index] = Some(finish_root(
            session,
            emitter,
            ty,
            bodies,
            reasons,
            addresses,
            outcome,
        ));
    }
    Ok(results)
}

/// C# `ExportSingleAssembly` (L1945)：建会话、成员表/类型表检查、再进 core。
fn export_single_assembly(
    elf: &str,
    metadata: &str,
    script: Option<&str>,
    output: &Path,
    image_name: &str,
    profile: Option<&str>,
    filter_spec: Option<&str>,
    options: &ExportOptions,
    project_references: Option<Vec<String>>,
    asmdef_references: Option<Vec<String>>,
) -> Result<i32, String> {
    let mut spec = SessionSpec::simple(elf, metadata, script, image_name);
    spec.profile = profile.map(str::to_string);
    spec.allow_empty_image = true;
    let session = spec.open()?;
    let Some(model) = session.metadata_members() else {
        eprintln!("Unable to read complete member table.");
        return Ok(3);
    };
    let types = session
        .facts()
        .metadata_registration()
        .and_then(|fact| fact.value.types);
    let types = match types {
        Some(types) if types.count > 0 => types,
        _ => {
            eprintln!(
                "MetadataRegistration.types is missing (usually a missing source profile or mismatched Unity profile): signatures will all fall back to object; fix this before exporting."
            );
            return Ok(3);
        }
    };
    let graph = Il2CppTypeGraph::new(session.image(), types, model.types.len() as i32);
    println!("Il2CppType table: {} entries @0x{:X}", graph.count(), types.address);
    let core = export_single_assembly_core(
        &session,
        &model,
        &graph,
        output,
        image_name,
        filter_spec,
        options,
        project_references,
        asmdef_references,
        false,
    )?;
    Ok(core.exit_code)
}

/// C# `ExportMultipleAssemblies` (L1616) 的 Rust 面（stub 会话为 sidecar 缝）。
#[allow(clippy::too_many_arguments)]
fn export_multiple_assemblies(
    elf: &str,
    metadata: &str,
    script: Option<&str>,
    output_root: &Path,
    solution_name: &str,
    image_spec: &str,
    profile: Option<&str>,
    filter_spec: Option<&str>,
    options: &ExportOptions,
) -> Result<i32, String> {
    let mut spec = SessionSpec::simple(elf, metadata, script, DEFAULT_IMAGE);
    spec.profile = profile.map(str::to_string);
    spec.allow_empty_image = true;
    let session = spec.open()?;
    let Some(model) = session.metadata_members() else {
        eprintln!("Unable to read complete member table.");
        return Ok(3);
    };
    let types = session
        .facts()
        .metadata_registration()
        .and_then(|fact| fact.value.types);
    let types = match types {
        Some(types) if types.count > 0 => types,
        _ => {
            eprintln!(
                "MetadataRegistration.types is missing (usually a missing source profile or mismatched Unity profile): signatures will all fall back to object; fix this before exporting."
            );
            return Ok(3);
        }
    };
    let graph = Il2CppTypeGraph::new(session.image(), types, model.types.len() as i32);
    println!("Il2CppType table: {} entries @0x{:X}", graph.count(), types.address);

    let mut images: Vec<String> = Vec::new();
    if image_spec.eq_ignore_ascii_case("all") {
        let mut seen: HashSet<String> = HashSet::new();
        for img in &model.images {
            if is_user_assembly_name(&img.name) && seen.insert(img.name.to_lowercase()) {
                images.push(img.name.clone());
            }
        }
        if images.is_empty()
            && model
                .images
                .iter()
                .any(|i| i.name.eq_ignore_ascii_case(DEFAULT_IMAGE))
        {
            images.push(DEFAULT_IMAGE.to_string());
        }
    } else {
        let mut seen: HashSet<String> = HashSet::new();
        for part in image_spec.split(',') {
            let trimmed = part.trim();
            if !trimmed.is_empty() && seen.insert(trimmed.to_lowercase()) {
                images.push(trimmed.to_string());
            }
        }
    }

    if let Some(spec_filter) = filter_spec {
        if !spec_filter.trim().is_empty() {
            images.retain(|img| !filter_roots(&model, img, Some(spec_filter)).is_empty());
            if images.is_empty() {
                println!("No assemblies match filter: {spec_filter}");
                return Ok(0);
            }
        }
    }

    let plan = export_project_writer::compute_assembly_dependencies(
        Some(&session.metadata()),
        &model,
        Some(&graph),
        &images,
    );
    let ordered_images = &plan.ordered_images;
    println!(
        "Multi-assembly topology export ({}): {}",
        ordered_images.len(),
        ordered_images.join(", ")
    );
    // NOTE(port): shared stub session + peer compilations 属 sidecar 编译循环（见模块头）。

    let mut project_entries: Vec<(String, String)> = Vec::new();
    let mut assemblies_with_intrinsics: HashSet<String> = HashSet::new();
    let mut exit_code = 0i32;
    let mut project_names: HashMap<String, String> = HashMap::new();
    for img in ordered_images.iter() {
        let stem = if img.to_lowercase().ends_with(".dll") {
            &img[..img.len() - 4]
        } else {
            img.as_str()
        };
        project_names.insert(
            img.to_lowercase(),
            export_project_writer::safe_file_name(Some(stem), "ExportedAssembly"),
        );
    }

    for image_name in ordered_images.iter() {
        let proj_name = project_names[&image_name.to_lowercase()].clone();
        let sub_dir = output_root.join(&proj_name);
        let peer_images: Vec<String> = plan
            .peer_dependencies
            .get(image_name)
            .cloned()
            .unwrap_or_default();
        let peer_csproj_refs: Vec<String> = peer_images
            .iter()
            .map(|other| {
                let other_proj = project_names[&other.to_lowercase()].clone();
                format!("..\\{other_proj}\\{other_proj}.csproj").replace('\\', "/")
            })
            .collect();
        let asmdef_refs: Vec<String> = peer_images
            .iter()
            .map(|other| project_names[&other.to_lowercase()].clone())
            .collect();

        // 传递依赖闭包 + InternalsVisibleTo 继承判定（C# L1746-1771）。
        let friend_map = session.friend_assembly_map();
        let mut transitive: HashSet<String> = HashSet::new();
        let mut queue: Vec<String> = peer_images.clone();
        let mut queue_index = 0;
        while queue_index < queue.len() {
            let p = queue[queue_index].clone();
            queue_index += 1;
            if !transitive.insert(p.to_lowercase()) {
                continue;
            }
            if let Some(next) = plan.peer_dependencies.get(&p) {
                for np in next {
                    queue.push(np.clone());
                }
            }
        }
        let inherits_intrinsics = transitive.iter().any(|peer_lower| {
            if !assemblies_with_intrinsics.contains(peer_lower) {
                return false;
            }
            let Some(peer_img) = model
                .images
                .iter()
                .find(|i| i.name.to_lowercase() == *peer_lower)
            else {
                return false;
            };
            match &friend_map {
                Some(map) => match map.get(&peer_img.index) {
                    Some(friends) => {
                        khymics_frontend::metadata::friend_assemblies::FriendAssemblies::grants(
                            friends, &proj_name,
                        )
                    }
                    None => false,
                },
                None => false,
            }
        });

        let _ = session.select_image(image_name);
        let core = export_single_assembly_core(
            &session,
            &model,
            &graph,
            &sub_dir,
            image_name,
            filter_spec,
            options,
            Some(peer_csproj_refs),
            Some(asmdef_refs),
            inherits_intrinsics,
        )?;
        if core.emitted_intrinsics {
            assemblies_with_intrinsics.insert(image_name.to_lowercase());
        }
        if core.exit_code != 0 && exit_code == 0 {
            exit_code = core.exit_code;
        }
        if options.emit_project_files {
            let csproj_rel = format!("{proj_name}/{proj_name}.csproj");
            if sub_dir.join(format!("{proj_name}.csproj")).exists() {
                project_entries.push((proj_name.clone(), csproj_rel));
            }
        }
    }

    if options.emit_project_files && !project_entries.is_empty() {
        let sln_path =
            export_project_writer::write_solution(output_root, solution_name, &project_entries);
        println!(
            "Writing multi-assembly solution: {} ({} projects)",
            sln_path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default(),
            project_entries.len()
        );
    }
    Ok(exit_code)
}

struct ExportCli {
    allow_lossy_fixes: bool,
    block_scoped_namespaces: bool,
    emit_project_files: bool,
    strict_compile: bool,
    method_budget_secs: f64,
    inputs: Vec<String>,
}

/// C# `ExportProject` (L1414)：三种调用方式的位置参模式分发。
fn export_project(cli: ExportCli) -> Result<i32, String> {
    let _ = cli.allow_lossy_fixes;
    let options = ExportOptions {
        allow_lossy_fixes: cli.allow_lossy_fixes,
        block_scoped_namespaces: cli.block_scoped_namespaces,
        emit_project_files: cli.emit_project_files,
        strict_compile: cli.strict_compile,
        method_budget_secs: cli.method_budget_secs,
    };
    let p = &cli.inputs;
    if p.len() < 2 {
        return Err(
            "Usage:\n  1) One-shot:  export [options] <game.apk|game.aab|game.xapk|game-dir> <output-dir> [image|all] [source-profile.json|auto|none] [filter]\n  2) No-dump:   export [options] <ELF> <global-metadata.dat> <output-dir> [image|all] [source-profile.json|auto|none] [filter]\n  3) Classic:   export [options] <ELF> <global-metadata.dat> <script.json|none> <output-dir> [image|all] [source-profile.json|auto|none] [filter]\n  Options: --allow-lossy-fixes --block-scoped-namespaces --no-project-files --strict-compile --method-budget <seconds>"
                .to_string(),
        );
    }

    let mut owned_container: Option<ResolvedGameInput> = None;
    let (elf, metadata, script, output_root, image_spec, profile, filter_spec, solution_name) =
        if ResolvedGameInput::is_single_container_input(Path::new(&p[0])) {
            if p.len() > 5 {
                return Err(
                    "One-shot mode accepts at most 5 positional arguments: <container-or-dir> <output-dir> [image|all] [profile|auto|none] [filter]"
                        .to_string(),
                );
            }
            let container = ResolvedGameInput::resolve_container(Path::new(&p[0]))
                .map_err(|e| e.to_string())?;
            let elf = container.elf_path.to_string_lossy().into_owned();
            let metadata = container.metadata_path.to_string_lossy().into_owned();
            let script = container
                .script_json_path
                .as_ref()
                .map(|s| s.to_string_lossy().into_owned());
            let output_root = full_path(&p[1]);
            let image_spec = p.get(2).cloned().unwrap_or_else(|| "auto".to_string());
            let profile = parse_profile_arg(p.get(3).map(|s| s.as_str()));
            let filter_spec = p.get(4).cloned();
            let solution = container.display_name.clone();
            println!(
                "One-shot input resolved: {} -> ELF={}, metadata={}{}",
                container.display_name,
                Path::new(&elf)
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default(),
                Path::new(&metadata)
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default(),
                match &script {
                    Some(s) => format!(
                        ", script={}",
                        Path::new(s)
                            .file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_default()
                    ),
                    None => "(no script.json; discovering method table independently)".to_string(),
                }
            );
            owned_container = Some(container);
            (
                elf,
                metadata,
                script,
                output_root,
                image_spec,
                profile,
                filter_spec,
                solution,
            )
        } else if p.len() >= 3 && !is_script_json_arg(&p[2]) {
            if p.len() > 6 {
                return Err(
                    "No-dump mode accepts at most 6 positional arguments: <ELF> <global-metadata.dat> <output-dir> [image|all] [profile|auto|none] [filter]"
                        .to_string(),
                );
            }
            let output_root = full_path(&p[2]);
            let solution = output_root
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            (
                p[0].clone(),
                p[1].clone(),
                None,
                output_root,
                p.get(3)
                    .cloned()
                    .unwrap_or_else(|| DEFAULT_IMAGE.to_string()),
                parse_profile_arg(p.get(4).map(|s| s.as_str())),
                p.get(5).cloned(),
                solution,
            )
        } else {
            if p.len() < 4 || p.len() > 7 {
                return Err(
                    "Usage: export|export-project [--allow-lossy-fixes] [--block-scoped-namespaces] [--no-project-files] [--strict-compile] [--method-budget <seconds>] <ELF> <global-metadata.dat> <script.json|none> <output-dir> [image|all] [source-profile.json|auto|none] [type-limit|TypeA,TypeB|skip:TypeA,TypeB]"
                        .to_string(),
                );
            }
            let output_root = full_path(&p[3]);
            let solution = output_root
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            (
                p[0].clone(),
                p[1].clone(),
                script_none(&p[2]).map(str::to_string),
                output_root,
                p.get(4)
                    .cloned()
                    .unwrap_or_else(|| DEFAULT_IMAGE.to_string()),
                parse_profile_arg(p.get(5).map(|s| s.as_str())),
                p.get(6).cloned(),
                solution,
            )
        };

    let (elf, _pe_temp) = crate::pe_loader::prepare_binary(&elf)?;
    std::fs::create_dir_all(&output_root).map_err(|e| e.to_string())?;
    let image_spec = if image_spec.eq_ignore_ascii_case("auto") {
        select_default_image_spec(&metadata)
    } else {
        image_spec
    };

    let result = if image_spec.eq_ignore_ascii_case("all") || image_spec.contains(',') {
        export_multiple_assemblies(
            &elf,
            &metadata,
            script.as_deref(),
            &output_root,
            &solution_name,
            &image_spec,
            profile.as_deref(),
            filter_spec.as_deref(),
            &options,
        )
    } else {
        export_single_assembly(
            &elf,
            &metadata,
            script.as_deref(),
            &output_root,
            &image_spec,
            profile.as_deref(),
            filter_spec.as_deref(),
            &options,
            None,
            None,
        )
    };
    drop(owned_container);
    result
}

// ---------------------------------------------------------------------------
// widen / selfaudit（sidecar 编译循环缝，见模块头 NOTE(port)）
// ---------------------------------------------------------------------------

fn widen_export(output_dir: &str) -> Result<i32, String> {
    if output_dir.trim().is_empty() {
        eprintln!("Usage: widen <export-dir>");
        return Ok(1);
    }
    let _ = output_dir;
    Err(
        "NOTE(port): directory-level ExportAccessWidening.Apply is part of the sidecar compile loop: \
         expected seam `sidecar::export_compile::widen(dir) -> usize` (declarations widened); \
         khymics-emit currently exposes only apply_to_stream."
            .to_string(),
    )
}

struct SelfAuditArgs<'a> {
    elf: &'a str,
    metadata: &'a str,
    script: &'a str,
    output_dir: &'a str,
    image_name: &'a str,
    profile: &'a str,
    fix_positional: Option<&'a str>,
    run_fix_flag: bool,
    allow_lossy_fixes: bool,
    block_scoped_namespaces: bool,
}

fn self_audit(args: SelfAuditArgs) -> Result<i32, String> {
    let mut run_fix = args.run_fix_flag;
    if let Some(fix) = args.fix_positional {
        if fix.eq_ignore_ascii_case("fix") {
            run_fix = true;
        } else {
            return Err(format!("selfaudit: unknown option: {fix}"));
        }
    }
    let _ = (
        run_fix,
        args.allow_lossy_fixes,
        args.block_scoped_namespaces,
    );

    let output = full_path(args.output_dir);
    let script_path = script_none(args.script);
    let mut spec = SessionSpec::simple(args.elf, args.metadata, script_path, args.image_name);
    spec.profile = parse_profile_arg(Some(args.profile));
    spec.allow_empty_image = true;
    let session = spec.open()?;
    let Some(model) = session.metadata_members() else {
        eprintln!("Unable to read complete member table or MetadataRegistration.types.");
        return Ok(3);
    };
    let types_ok = session
        .facts()
        .metadata_registration()
        .and_then(|fact| fact.value.types)
        .map(|types| types.count > 0)
        .unwrap_or(false);
    if !types_ok {
        eprintln!("Unable to read complete member table or MetadataRegistration.types.");
        return Ok(3);
    }
    // C# 在此建 Il2CppTypeGraph / MetadataTypeNaming / 桩引用并编译导出目录；
    // 该编译循环属 sidecar（见模块头 NOTE(port)），故在此停在接缝处报错，
    // 绝不假装编译通过。假定 sidecar 面：
    //   sidecar::export_compile::audit(dir, options) ->
    //     { stub_seconds, widened, fixes, compile_seconds, errors, error_file }
    let _ = (&model, &output);
    Err("NOTE(port): selfaudit Roslyn compile-audit loop is a sidecar seam: \
         expected seam `sidecar::export_compile::audit(dir, fix_mode, allow_fix) -> \
         { widened, fixes, errors }`, rewriting .cs and <dir>.selfaudit in place; \
         khymics-emit decision core is implemented."
        .to_string())
}

// ---------------------------------------------------------------------------
// decompile（门禁）/ baseline / benchmark / cutover / core-status
// ---------------------------------------------------------------------------

struct DecompileGateArgs<'a> {
    benchmark: &'a str,
    cutover: &'a str,
    elf: &'a str,
    metadata: &'a str,
    script: &'a str,
    selector: &'a str,
    output: &'a str,
    image_name: &'a str,
    profile: &'a str,
    code_registration: Option<&'a str>,
    metadata_registration: Option<&'a str>,
    runtime_facts: Option<&'a str>,
}

fn decompile_gated(args: DecompileGateArgs) -> Result<i32, String> {
    let provider = RealSha256Provider;
    if CoreCutover::resolve(
        Path::new(args.benchmark),
        Path::new(args.cutover),
        &provider,
    ) != DecompilerCore::CSharp
    {
        eprintln!("Frozen cutover gate has not accepted the C# core; default core remains python-oracle.");
        return Ok(3);
    }
    let benchmark = BenchmarkArtifacts::read_benchmark(Path::new(args.benchmark), &provider)?;
    let profile_text = read_text(args.profile)?;
    let bundle: SourceProfileBundle =
        SourceProfileJson::deserialize(&profile_text).map_err(|e| e.to_string())?;
    let profile = PortableRegistrationLayout::attach(&bundle);
    let suffix = format!("@{}", profile.content_hash).to_lowercase();
    let accepted_profile = benchmark.profiles.values().any(|item| {
        item.accepted_profiles == 1 && item.selected_profile.to_lowercase().ends_with(&suffix)
    });
    if !accepted_profile {
        return Err("Production source profile hash differs from the profile accepted by the gate.".to_string());
    }
    let mut runtime_evidence: Vec<String> = Vec::new();
    for item in benchmark.semantics.values() {
        if item.helper_predictions > 0
            && !runtime_evidence
                .iter()
                .any(|seen| seen.eq_ignore_ascii_case(&item.runtime_evidence_fingerprint))
        {
            runtime_evidence.push(item.runtime_evidence_fingerprint.clone());
        }
    }
    if !runtime_evidence.is_empty() && args.runtime_facts.is_none() {
        return Err(
            "Benchmark used dynamic helper facts; the production entry must supply runtime-facts.json for the same profile."
                .to_string(),
        );
    }
    if let Some(runtime_path) = args.runtime_facts {
        if !runtime_evidence.is_empty() {
            let fingerprint = BenchmarkArtifacts::compute_input_fingerprint(
                &[PathBuf::from(runtime_path)],
                None,
                &provider,
            )?;
            if !runtime_evidence
                .iter()
                .any(|seen| seen.eq_ignore_ascii_case(&fingerprint))
            {
                return Err(
                    "Production runtime-facts.json fingerprint differs from the runtime evidence accepted by the gate.".to_string()
                );
            }
        }
    }
    native_decompile(&NativeDecompileArgs {
        elf: args.elf,
        metadata: args.metadata,
        script: Some(args.script),
        selector: args.selector,
        output: args.output,
        image_name: args.image_name,
        profile: Some(args.profile),
        code_registration: args.code_registration,
        metadata_registration: args.metadata_registration,
        runtime_facts: args.runtime_facts,
    })
}

fn print_baseline() -> Result<i32, String> {
    let baseline = CutoverGate::frozen_baseline();
    // C# `JsonSerializer.Serialize(FrozenBaseline(), IndentedJsonOptions)`：
    // 默认命名策略（PascalCase 属性名）、缩进两空格、含计算属性 Ratio。
    // khymics-pipeline 的记录未派生 Serialize，手写同形 JSON（serde_json::json!）。
    let mut coverage = serde_json::Map::new();
    for (game, metrics) in &baseline.coverage {
        coverage.insert(
            game.clone(),
            serde_json::json!({
                "Game": metrics.game,
                "FullyRecovered": metrics.fully_recovered,
                "TotalMethods": metrics.total_methods,
                "Ratio": metrics.ratio(),
            }),
        );
    }
    let mut recall = serde_json::Map::new();
    for (game, metrics) in &baseline.recall {
        // C# serializes the gaps dictionary in insertion order
        // (if, for, foreach, switch, return — see `CutoverGate.FrozenBaseline`),
        // while the Rust model stores them in a `BTreeMap` (alphabetical).
        // Re-emit in the frozen insertion order; unknown keys (none in the
        // frozen baseline) follow in alphabetical order.
        const GAP_ORDER: &[&str] = &["if", "for", "foreach", "switch", "return"];
        let mut gaps = serde_json::Map::new();
        for key in GAP_ORDER {
            if let Some(value) = metrics.control_flow_gaps.get(*key) {
                gaps.insert((*key).to_string(), serde_json::json!(value));
            }
        }
        for (key, value) in &metrics.control_flow_gaps {
            gaps.entry(key.clone())
                .or_insert_with(|| serde_json::json!(value));
        }
        recall.insert(
            game.clone(),
            serde_json::json!({
                "Game": metrics.game,
                "PairedMethods": metrics.paired_methods,
                "SourceCalls": metrics.source_calls,
                "MissingCalls": metrics.missing_calls,
                "CallRecall": metrics.call_recall,
                "StringRecall": metrics.string_recall,
                "ControlFlowGaps": gaps,
                "SourceStrings": metrics.source_strings,
                "MissingStrings": metrics.missing_strings,
            }),
        );
    }
    let value = serde_json::json!({
        "Coverage": coverage,
        "Recall": recall,
        "CorpusFingerprint": baseline.corpus_fingerprint,
        "MethodIdentityFingerprints": baseline.method_identity_fingerprints,
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&value).map_err(|e| e.to_string())?
    );
    Ok(0)
}

fn json_get_ci<'a>(
    object: &'a serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> Option<&'a serde_json::Value> {
    object
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(key))
        .map(|(_, v)| v)
}

fn json_string(
    object: &serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> Result<String, String> {
    json_get_ci(object, key)
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .ok_or_else(|| format!("Benchmark config is missing string field {key}."))
}

fn json_opt_string(
    object: &serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> Option<String> {
    json_get_ci(object, key).and_then(|v| v.as_str().map(str::to_string))
}

fn json_opt_i32(object: &serde_json::Map<String, serde_json::Value>, key: &str) -> Option<i32> {
    json_get_ci(object, key)
        .and_then(|v| v.as_i64())
        .map(|n| n as i32)
}

fn json_opt_u64(object: &serde_json::Map<String, serde_json::Value>, key: &str) -> Option<u64> {
    json_get_ci(object, key).and_then(|v| v.as_u64())
}

fn parse_benchmark_configurations(text: &str) -> Result<Vec<BenchmarkGameConfiguration>, String> {
    let value: serde_json::Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
    if value.is_null() {
        return Err("Benchmark config is empty.".to_string());
    }
    let array = value
        .as_array()
        .ok_or_else(|| "Benchmark config must be a JSON array.".to_string())?;
    let mut configurations = Vec::new();
    for item in array {
        let object = item
            .as_object()
            .ok_or_else(|| "Each benchmark config entry must be a JSON object.".to_string())?;
        let mut config = BenchmarkGameConfiguration::new(
            json_string(object, "game")?,
            json_string(object, "elfPath")?,
            json_string(object, "metadataPath")?,
            json_string(object, "scriptJsonPath")?,
            json_string(object, "referenceSourceRoot")?,
        );
        if let Some(v) = json_opt_string(object, "imageName") {
            config = config.with_image_name(v);
        }
        if let Some(v) = json_get_ci(object, "methodLimit") {
            let limit = if v.is_null() {
                None
            } else {
                v.as_i64().map(|n| n as i32)
            };
            config = config.with_method_limit(limit);
        }
        if let Some(v) = json_opt_i32(object, "maximumMethodBytes") {
            config = config.with_maximum_method_bytes(v);
        }
        if let Some(v) = json_get_ci(object, "profileEvidencePaths") {
            let paths = v
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|s| s.as_str().map(str::to_string))
                        .collect::<Vec<String>>()
                })
                .filter(|arr| !arr.is_empty());
            config = config.with_profile_evidence_paths(paths);
        }
        config = config.with_source_profile_path(json_opt_string(object, "sourceProfilePath"));
        config =
            config.with_code_registration_address(json_opt_u64(object, "codeRegistrationAddress"));
        config = config.with_metadata_registration_address(json_opt_u64(
            object,
            "metadataRegistrationAddress",
        ));
        config = config
            .with_runtime_fact_evidence_path(json_opt_string(object, "runtimeFactEvidencePath"));
        config = config.with_source_profile_root(json_opt_string(object, "sourceProfileRoot"));
        config = config.with_source_profile_unity_version(json_opt_string(
            object,
            "sourceProfileUnityVersion",
        ));
        configurations.push(config);
    }
    Ok(configurations)
}

fn run_benchmark(config_path: &str, result_path: &str) -> Result<i32, String> {
    let text = read_text(config_path)?;
    let configurations = parse_benchmark_configurations(&text)?;
    let provider: Arc<dyn Sha256Provider + Send + Sync> = Arc::new(RealSha256Provider);
    let preparation: Arc<
        dyn khymics_pipeline::benchmarking::layered_benchmark_runner::BenchmarkPreparationSeam,
    > = Arc::new(RealBenchmarkPreparation::new(provider.clone()));
    let runner =
        LayeredBenchmarkRunner::new(RealPipelineFactory::new(), preparation, provider.clone());
    let cancelled = AtomicBool::new(false);
    let result = runner
        .run(&configurations, &cancelled)
        .map_err(|e| e.to_string())?;
    BenchmarkArtifacts::write_benchmark(Path::new(result_path), &result, &*provider)?;
    let decision =
        CutoverGate::evaluate_layered(&CutoverGate::frozen_baseline(), &result, &*provider);
    let report_path = Path::new(result_path).with_extension("md");
    BenchmarkReportWriter::write(&report_path, &result, &decision)?;
    println!("{}", full_path(result_path).display());
    println!(
        "{}",
        if decision.accepted {
            "ACCEPTED"
        } else {
            "REJECTED"
        }
    );
    for failure in &decision.failures {
        println!("- {failure}");
    }
    Ok(if decision.accepted { 0 } else { 3 })
}

fn cutover(result_path: &str, manifest_path: &str) -> Result<i32, String> {
    let provider = RealSha256Provider;
    let decision = CoreCutover::evaluate_and_write(
        Path::new(result_path),
        Path::new(manifest_path),
        &provider,
    )?;
    println!("{}", full_path(manifest_path).display());
    println!(
        "{}",
        if decision.accepted {
            "Default core may switch to C#."
        } else {
            "Thresholds not met; continuing with the Python regression oracle."
        }
    );
    for failure in &decision.failures {
        println!("- {failure}");
    }
    Ok(if decision.accepted { 0 } else { 3 })
}

fn core_status(result_path: &str, manifest_path: &str) -> Result<i32, String> {
    let provider = RealSha256Provider;
    let core = CoreCutover::resolve(Path::new(result_path), Path::new(manifest_path), &provider);
    let is_csharp = core == DecompilerCore::CSharp;
    println!("{}", if is_csharp { "csharp" } else { "python-oracle" });
    Ok(if is_csharp { 0 } else { 3 })
}
