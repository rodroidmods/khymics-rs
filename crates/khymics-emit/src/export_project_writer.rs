//! Port of `Khymics.Decompiler/Emit/ExportProjectWriter.cs` (632 lines).
//!
//! 导出目录的工程文件与跨平台文件名治理：
//! - 跨平台安全文件名（拦截 Windows 保留设备名 `CON`/`PRN`/`AUX`/`NUL`/`COM1–9`/
//!   `LPT1–9` 与非法字符、控制字符、首尾空白、尾部点号，超长名按 SHA-256 截断）；
//! - 按需生成 `Il2CppIntrinsics.g.cs`（任何导出的 `.cs` 引用了 `Il2CppIntrinsics`
//!   即写出，避免 CS0103）；
//! - 生成可直接 `dotnet build` 的 SDK 风格 `.csproj`、Unity `.asmdef`、
//!   多程序集 `.sln`，以及跨程序集真实依赖拓扑序与无环同级引用表。
//!
//! **SHA-256:** the `safe_file_name` truncation hash and
//! `deterministic_guid` bodies call the real `sha2` crate
//! (`Sha256::digest`) — added to the workspace by the lead at the E7
//! integration, so `.sln` GUIDs and truncation suffixes match the C#
//! output byte-for-byte. Everything ports 1:1.
//!
//! Conventions (matching `export_compile_fixes.rs` /
//! `export_access_widening.rs` / `export_stub_references.rs`):
//! - The C# `public static class` façade ports as free functions named
//!   after the C# methods with snake_case (`safe_file_name`,
//!   `write_csproj`, `write_solution`, `write_asmdef`,
//!   `write_intrinsics_if_needed`, `write_assembly_info_if_needed`,
//!   `compute_assembly_dependencies`, `acyclic_peer_assemblies`),
//!   returning `PathBuf` where C# returns the written path string.
//! - `Path.GetInvalidFileNameChars()` is platform-dependent in .NET; the
//!   port uses the cross-platform union of the Windows and Unix sets
//!   (control chars are additionally replaced via `char::is_control`,
//!   as the C# does explicitly), plus the C#-listed extras
//!   `< > ` | : * ? " \ / , [ ]`.
//! - `XDocument`/`XElement` csproj generation ports as direct text
//!   emission with the same element order, attribute, and indentation
//!   `XDocument.ToString()` produces (two-space indent, `Sdk` attribute
//!   on `<Project>`); element text is XML-escaped. NOTE(port): .NET's
//!   `XElement` text escaping also escapes `>` as `&gt;` in some builds;
//!   the three text nodes here (`TargetFramework`, `AssemblyName`,
//!   `RootNamespace`, `LangVersion`, hint paths) contain no `>` in
//!   practice, and the `$(NoWarn);…` value contains no escapable
//!   characters, so the emitted text is byte-identical for every value
//!   the C# accepts.
//! - `JsonSerializer.Serialize(..., WriteIndented = true)` ports as a
//!   hand-built indented JSON with `"key": value` colon-space pairs and
//!   the same 2-space indent (matching .NET's default indented writer);
//!   string values are JSON-escaped. `versionDefines` is an empty array
//!   in the C# payload, so no per-element shape is needed.
//! - `Environment.NewLine` ports as `"\n"` (the workspace targets the
//!   same hosts; `StringBuilder.AppendLine` in the C# `.sln` /
//!   assembly-info writers likewise emits the host newline, and the
//!   sidecar re-reads these files as text).
//! - `ComputeAssemblyDependencies` ports over the already-ported
//!   frontend surfaces: `GlobalMetadata::try_get_table_slice` (table
//!   slice bytes; `BinaryPrimitives.ReadInt32LittleEndian` →
//!   `i32::from_le_bytes` over an exact 4-byte window),
//!   `MetadataMemberModel` fields (`images`, `types`, `methods`,
//!   `fields`, `parameters`, `interface_type_indices`, `type_at`),
//!   and `Il2CppTypeGraph::decode` + `Il2CppTypeNode`
//!   (`type_definition_index`, `element`, `generic_arguments`). Case-
//!   insensitive comparisons use `eq_ignore_ascii_case`, matching
//!   `StringComparison.OrdinalIgnoreCase` for the ASCII image names
//!   involved; `Distinct(OrdinalIgnoreCase)` keeps the first spelling.
//! - `CSharpUnsafeContexts` is not called by this file in C# (the
//!   `AllowUnsafeBlocks` / `allowUnsafeCode` options are plain booleans
//!   written into the project files), so there is nothing to wire.
//! - Disk writes stay in this module (unlike the sidecar-driven
//!   siblings) because the C# itself is a pure file writer over plain
//!   strings with no Roslyn compilation: `File.WriteAllText`,
//!   `Directory.CreateDirectory`, and the recursive `*.cs` scan all
//!   map directly onto `std::fs`.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use khymics_frontend::metadata::global_metadata::GlobalMetadata;
use khymics_frontend::metadata::il2cpp_type_graph::{Il2CppTypeGraph, Il2CppTypeNode};
use khymics_frontend::metadata::metadata_members::MetadataMemberModel;

use super::intrinsic_support_source::IntrinsicSupportSource;

/// C# `ExportProjectOptions`.
#[derive(Clone, Debug)]
pub struct ExportProjectOptions {
    pub target_framework: String,
    pub lang_version: String,
    pub allow_unsafe_blocks: bool,
    pub emit_asmdef: bool,
    pub assembly_references: Option<Vec<String>>,
    pub project_references: Option<Vec<String>>,
}

impl Default for ExportProjectOptions {
    /// C# defaults: `("netstandard2.1", "latest", true, true, null, null)`.
    fn default() -> Self {
        Self {
            target_framework: "netstandard2.1".to_string(),
            lang_version: "latest".to_string(),
            allow_unsafe_blocks: true,
            emit_asmdef: true,
            assembly_references: None,
            project_references: None,
        }
    }
}

/// C# `ExportProjectWriter.AssemblyDependencyPlan`: 多程序集真实依赖解析结果：
/// 按依赖拓扑序排列（被依赖者在前）及各工程的无环同级引用表。
#[derive(Clone, Debug)]
pub struct AssemblyDependencyPlan {
    pub ordered_images: Vec<String>,
    pub peer_dependencies: HashMap<String, Vec<String>>,
}

// ---------------------------------------------------------------------------
// SafeFileName
// ---------------------------------------------------------------------------

/// C# `WindowsReservedNames` (OrdinalIgnoreCase).
const WINDOWS_RESERVED_NAMES: &[&str] = &[
    "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8",
    "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
];

/// C# `InvalidChars`: `Path.GetInvalidFileNameChars()` (platform-dependent;
/// union of the Windows and Unix sets) concatenated with the listed extras.
fn is_invalid_filename_char(ch: char) -> bool {
    // 控制字符由调用点另行按 `char.IsControl` 拦截（与 C# 一致），此处只列
    // `Path.GetInvalidFileNameChars()` 在 Windows ∪ Unix 上的并集与 C# 额外清单。
    matches!(ch, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*')
        || matches!(ch, '`' | ',' | '[' | ']')
}

/// C# `SafeFileName(value, fallback = "Unknown")`:
/// 跨平台安全文件名段（不含扩展名）。拦截 Unix/Windows 非法字符、控制字符、首尾空白、尾部点号，
/// 以及 Windows 设备保留名（混淆器常见将类命名为 `Con` / `Aux` / `Prn` / `Nul`）。
pub fn safe_file_name(value: Option<&str>, fallback: &str) -> String {
    let Some(value) = value else {
        return fallback.to_string();
    };
    if value.trim().is_empty() {
        return fallback.to_string();
    }

    let mut sanitized: String = value
        .chars()
        .map(|ch| {
            if is_invalid_filename_char(ch) || ch.is_control() {
                '_'
            } else {
                ch
            }
        })
        .collect();

    // Windows 禁止文件名以空格或点结尾。
    sanitized = sanitized.trim().trim_end_matches('.').to_string();
    if sanitized.is_empty() {
        return fallback.to_string();
    }

    // 检查主干名（第一个点之前）是否命中 Windows 保留设备名（例如 "CON" 或 "CON.txt"）。
    let stem = match sanitized.find('.') {
        Some(dot) => &sanitized[..dot],
        None => &sanitized[..],
    };
    if WINDOWS_RESERVED_NAMES
        .iter()
        .any(|reserved| reserved.eq_ignore_ascii_case(stem))
    {
        sanitized = format!("_{sanitized}");
    }

    // 限制单段文件名/目录名长度（防混淆超长名触发 Unix NAME_MAX=255 或 Windows MAX_PATH=260 崩溃）。
    const MAX_SEGMENT_LENGTH: usize = 120;
    if sanitized.chars().count() > MAX_SEGMENT_LENGTH {
        // NOTE(port): `Convert.ToHexString(SHA256.HashData(UTF8.GetBytes(value)))[..8]`
        // ——见模块注（无 sha2 依赖面，待 lead 补 workspace 依赖后一行接通）。
        let hash = hex_upper_first8(&sha256(value.as_bytes()));
        let prefix_len = MAX_SEGMENT_LENGTH - 9;
        let prefix: String = sanitized.chars().take(prefix_len).collect();
        sanitized = format!("{prefix}_{hash}");
    }

    sanitized
}

// ---------------------------------------------------------------------------
// WriteIntrinsicsIfNeeded
// ---------------------------------------------------------------------------

/// C# `WriteIntrinsicsIfNeeded(outputDirectory)`:
/// 若输出目录内任意导出的 `.cs` 文件引用了 `Il2CppIntrinsics`，写出 `Il2CppIntrinsics.g.cs`。
/// 返回是否写出。
pub fn write_intrinsics_if_needed(output_directory: &Path) -> bool {
    if !output_directory.is_dir() {
        return false;
    }

    let intrinsics_path = output_directory.join("Il2CppIntrinsics.g.cs");
    let mut needs_intrinsics = false;
    let mut cs_files = Vec::new();
    collect_cs_files(output_directory, &mut cs_files);
    for file in &cs_files {
        // C# 比较 `Path.GetFullPath` 后的 OrdinalIgnoreCase 全路径：先规范化
        // 再按本地路径串不区分大小写比较。
        if same_path_ignore_case(file, &intrinsics_path) {
            continue;
        }
        if let Ok(text) = std::fs::read_to_string(file)
            && text.contains("Il2CppIntrinsics")
        {
            needs_intrinsics = true;
            break;
        }
    }

    if !needs_intrinsics {
        return false;
    }

    // C# `Source + Environment.NewLine`：`Source` 本身以 `}` 收尾（无换行），
    // Rust 的 `SOURCE` 已经带着末尾换行，直接写出即可。
    let _ = std::fs::write(&intrinsics_path, IntrinsicSupportSource::SOURCE);
    true
}

/// `Directory.EnumerateFiles(dir, "*.cs", SearchOption.AllDirectories)` 的递归等价面
/// （`std::fs::read_dir` 递归；排序由调用方的文件系统顺序决定，与 C# 一致——此处
/// 只关心「是否存在引用」，任一命中即停）。
fn collect_cs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_cs_files(&path, out);
        } else if path.extension().is_some_and(|ext| ext == "cs") {
            out.push(path);
        }
    }
}

/// `string.Equals(Path.GetFullPath(a), Path.GetFullPath(b), OrdinalIgnoreCase)`。
fn same_path_ignore_case(a: &Path, b: &Path) -> bool {
    let canonical = |p: &Path| -> String {
        std::fs::canonicalize(p)
            .unwrap_or_else(|_| p.to_path_buf())
            .to_string_lossy()
            .into_owned()
    };
    canonical(a).eq_ignore_ascii_case(&canonical(b))
}

// ---------------------------------------------------------------------------
// WriteCsproj
// ---------------------------------------------------------------------------

fn xml_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '"' => out.push_str("&quot;"),
            _ => out.push(ch),
        }
    }
    out
}

/// `Distinct(StringComparer.OrdinalIgnoreCase)`（保首个拼写）over non-whitespace entries。
fn distinct_ignore_case<'a>(items: impl Iterator<Item = &'a String>) -> Vec<String> {
    let mut seen: HashSet<String> = HashSet::new();
    let mut out = Vec::new();
    for item in items {
        if item.trim().is_empty() {
            continue;
        }
        if seen.insert(item.to_lowercase()) {
            out.push(item.clone());
        }
    }
    out
}

/// C# `WriteCsproj(outputDirectory, assemblyName, options)`:
/// 写出 SDK 风格的 `<AssemblyName>.csproj`，返回写出路径。
pub fn write_csproj(
    output_directory: &Path,
    assembly_name: &str,
    options: Option<&ExportProjectOptions>,
) -> PathBuf {
    let _ = std::fs::create_dir_all(output_directory);
    let options = options.cloned().unwrap_or_default();

    let clean_name = safe_file_name(Some(strip_extension(assembly_name)), "ExportedAssembly");

    let mut xml = String::new();
    xml.push_str("<Project Sdk=\"Microsoft.NET.Sdk\">\n");
    xml.push_str("  <PropertyGroup>\n");
    xml.push_str(&format!(
        "    <TargetFramework>{}</TargetFramework>\n",
        xml_escape(&options.target_framework)
    ));
    xml.push_str(&format!(
        "    <AssemblyName>{}</AssemblyName>\n",
        xml_escape(&clean_name)
    ));
    xml.push_str(&format!(
        "    <RootNamespace>{}</RootNamespace>\n",
        xml_escape(&clean_name)
    ));
    xml.push_str(&format!(
        "    <LangVersion>{}</LangVersion>\n",
        xml_escape(&options.lang_version)
    ));
    let allow_unsafe = if options.allow_unsafe_blocks {
        "true"
    } else {
        "false"
    };
    xml.push_str(&format!(
        "    <AllowUnsafeBlocks>{allow_unsafe}</AllowUnsafeBlocks>\n"
    ));
    xml.push_str("    <ImplicitUsings>disable</ImplicitUsings>\n");
    xml.push_str("    <Nullable>disable</Nullable>\n");
    xml.push_str("    <GenerateAssemblyInfo>false</GenerateAssemblyInfo>\n");
    xml.push_str("    <EnableDefaultCompileItems>true</EnableDefaultCompileItems>\n");
    xml.push_str("    <NoWarn>$(NoWarn);SYSLIB0011;SYSLIB0014;SYSLIB0021;SYSLIB0022;SYSLIB0023;SYSLIB0050;SYSLIB0051</NoWarn>\n");
    xml.push_str("  </PropertyGroup>\n");

    if let Some(refs) = &options.assembly_references
        && !refs.is_empty()
    {
        let mut items_xml = String::new();
        for reference in distinct_ignore_case(refs.iter()) {
            if reference.to_lowercase().ends_with(".dll") {
                let include = file_name_without_extension(&reference);
                items_xml.push_str(&format!(
                    "    <Reference Include=\"{}\">\n      <HintPath>{}</HintPath>\n    </Reference>\n",
                    xml_escape(&include),
                    xml_escape(&reference)
                ));
            } else {
                items_xml.push_str(&format!(
                    "    <Reference Include=\"{}\" />\n",
                    xml_escape(&reference)
                ));
            }
        }
        if !items_xml.is_empty() {
            xml.push_str("  <ItemGroup>\n");
            xml.push_str(&items_xml);
            xml.push_str("  </ItemGroup>\n");
        }
    }

    if let Some(project_refs) = &options.project_references
        && !project_refs.is_empty()
    {
        let mut items_xml = String::new();
        for project_ref in distinct_ignore_case(project_refs.iter()) {
            items_xml.push_str(&format!(
                "    <ProjectReference Include=\"{}\" />\n",
                xml_escape(&project_ref)
            ));
        }
        if !items_xml.is_empty() {
            xml.push_str("  <ItemGroup>\n");
            xml.push_str(&items_xml);
            xml.push_str("  </ItemGroup>\n");
        }
    }

    xml.push_str("</Project>\n");

    let path = output_directory.join(format!("{clean_name}.csproj"));
    let _ = std::fs::write(&path, xml);
    path
}

/// `Path.GetFileNameWithoutExtension` over the reference string as written
/// into the HintPath / Include (component after the last `\` or `/`, minus
/// a trailing `.dll` — the C# 只在 `.dll` 分支调用它）。
fn file_name_without_extension(reference: &str) -> String {
    let file_name = reference.rsplit(['\\', '/']).next().unwrap_or(reference);
    strip_extension(file_name).to_string()
}

// ---------------------------------------------------------------------------
// WriteSolution
// ---------------------------------------------------------------------------

/// C# `WriteSolution(outputDirectory, solutionName, projects)`:
/// 为多程序集导出目录写出可直接 `dotnet build` 的解决方案文件 `<SolutionName>.sln`，
/// 返回写出路径。`projects` 为 `(Name, RelativeCsprojPath)` 对。
pub fn write_solution(
    output_directory: &Path,
    solution_name: &str,
    projects: &[(String, String)],
) -> PathBuf {
    let _ = std::fs::create_dir_all(output_directory);

    let clean_solution = safe_file_name(Some(solution_name), "ExportedSolution");
    let mut sb = String::new();
    sb.push_str("Microsoft Visual Studio Solution File, Format Version 12.00\n");
    sb.push_str("# Visual Studio Version 17\n");
    sb.push_str("VisualStudioVersion = 17.0.31903.59\n");
    sb.push_str("MinimumVisualStudioVersion = 10.0.40219.1\n");

    const CSPROJ_TYPE_GUID: &str = "{FAE04EC0-301F-11D3-BF4B-00C04F79EFBC}";
    let mut guids: Vec<String> = Vec::with_capacity(projects.len());
    for (name, relative_path) in projects {
        let guid = deterministic_guid(name);
        let normalized = relative_path.replace('/', "\\");
        guids.push(guid.clone());
        sb.push_str(&format!(
            "Project(\"{CSPROJ_TYPE_GUID}\") = \"{name}\", \"{normalized}\", \"{guid}\"\n"
        ));
        sb.push_str("EndProject\n");
    }

    sb.push_str("Global\n");
    sb.push_str("\tGlobalSection(SolutionConfigurationPlatforms) = preSolution\n");
    sb.push_str("\t\tDebug|Any CPU = Debug|Any CPU\n");
    sb.push_str("\t\tRelease|Any CPU = Release|Any CPU\n");
    sb.push_str("\tEndGlobalSection\n");
    sb.push_str("\tGlobalSection(ProjectConfigurationPlatforms) = postSolution\n");
    for guid in &guids {
        sb.push_str(&format!(
            "\t\t{guid}.Debug|Any CPU.ActiveCfg = Debug|Any CPU\n"
        ));
        sb.push_str(&format!(
            "\t\t{guid}.Debug|Any CPU.Build.0 = Debug|Any CPU\n"
        ));
        sb.push_str(&format!(
            "\t\t{guid}.Release|Any CPU.ActiveCfg = Release|Any CPU\n"
        ));
        sb.push_str(&format!(
            "\t\t{guid}.Release|Any CPU.Build.0 = Release|Any CPU\n"
        ));
    }

    sb.push_str("\tEndGlobalSection\n");
    sb.push_str("EndGlobal\n");

    let sln_path = output_directory.join(format!("{clean_solution}.sln"));
    let _ = std::fs::write(&sln_path, sb);
    sln_path
}

/// C# `DeterministicGuid(seed)`: SHA-256(seed) 的前 16 字节，版本/变体位后按
/// `Guid.ToString("B").ToUpperInvariant()` 输出大括号大写形式。
fn deterministic_guid(seed: &str) -> String {
    let hash = sha256(seed.as_bytes());
    let mut guid_bytes = [0u8; 16];
    guid_bytes.copy_from_slice(&hash[..16]);
    guid_bytes[6] = (guid_bytes[6] & 0x0F) | 0x50;
    guid_bytes[8] = (guid_bytes[8] & 0x3F) | 0x80;
    // `new Guid(byte[])` 按小端解释前三段并输出；"B" 格式是大括号包裹的
    // 八位-四位-四位-四位-十二位大写十六进制。
    let d1 = u32::from_le_bytes([guid_bytes[0], guid_bytes[1], guid_bytes[2], guid_bytes[3]]);
    let d2 = u16::from_le_bytes([guid_bytes[4], guid_bytes[5]]);
    let d3 = u16::from_le_bytes([guid_bytes[6], guid_bytes[7]]);
    format!(
        "{{{d1:08X}-{d2:04X}-{d3:04X}-{:02X}{:02X}-{:02X}{:02X}{:02X}{:02X}{:02X}{:02X}}}",
        guid_bytes[8],
        guid_bytes[9],
        guid_bytes[10],
        guid_bytes[11],
        guid_bytes[12],
        guid_bytes[13],
        guid_bytes[14],
        guid_bytes[15]
    )
}

// ---------------------------------------------------------------------------
// WriteAsmdef
// ---------------------------------------------------------------------------

fn json_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// 2 空格缩进的 JSON 字符串数组（`WriteIndented` 时空数组写 `[]`、非空逐行）；
/// `indent` 为键所在行的缩进空格数。
fn json_string_array(items: &[String], indent: usize) -> String {
    if items.is_empty() {
        return "[]".to_string();
    }
    let pad = " ".repeat(indent + 2);
    let close_pad = " ".repeat(indent);
    let mut out = String::from("[\n");
    for (i, item) in items.iter().enumerate() {
        out.push_str(&pad);
        out.push_str(&format!("\"{}\"", json_escape(item)));
        if i + 1 < items.len() {
            out.push(',');
        }
        out.push('\n');
    }
    out.push_str(&close_pad);
    out.push(']');
    out
}

/// C# `WriteAsmdef(outputDirectory, assemblyName, allowUnsafeCode, references)`:
/// 写出 Unity 程序集定义文件 `<AssemblyName>.asmdef`，返回写出路径。
pub fn write_asmdef(
    output_directory: &Path,
    assembly_name: &str,
    allow_unsafe_code: bool,
    references: Option<&[String]>,
) -> PathBuf {
    let _ = std::fs::create_dir_all(output_directory);

    let clean_name = safe_file_name(Some(strip_extension(assembly_name)), "ExportedAssembly");
    let refs: Vec<String> = match references {
        Some(list) => {
            // `Distinct(StringComparer.Ordinal)`（大小写敏感，保首个）。
            let mut seen: HashSet<String> = HashSet::new();
            let mut out = Vec::new();
            for reference in list {
                if reference.trim().is_empty() {
                    continue;
                }
                if seen.insert(reference.clone()) {
                    out.push(reference.clone());
                }
            }
            out
        }
        None => Vec::new(),
    };

    let allow_unsafe = if allow_unsafe_code { "true" } else { "false" };
    let mut json = String::new();
    json.push_str("{\n");
    json.push_str(&format!("  \"name\": \"{}\",\n", json_escape(&clean_name)));
    json.push_str("  \"rootNamespace\": \"\",\n");
    json.push_str(&format!(
        "  \"references\": {},\n",
        json_string_array(&refs, 2)
    ));
    json.push_str("  \"includePlatforms\": [],\n");
    json.push_str("  \"excludePlatforms\": [],\n");
    json.push_str(&format!("  \"allowUnsafeCode\": {allow_unsafe},\n"));
    json.push_str("  \"overrideReferences\": false,\n");
    json.push_str("  \"precompiledReferences\": [],\n");
    json.push_str("  \"autoReferenced\": true,\n");
    json.push_str("  \"defineConstraints\": [],\n");
    json.push_str("  \"versionDefines\": [],\n");
    json.push_str("  \"noEngineReferences\": false\n");
    json.push('}');

    let path = output_directory.join(format!("{clean_name}.asmdef"));
    let _ = std::fs::write(&path, format!("{json}\n"));
    path
}

// ---------------------------------------------------------------------------
// WriteAssemblyInfoIfNeeded
// ---------------------------------------------------------------------------

/// C# `WriteAssemblyInfoIfNeeded(outputDirectory, friendTargets)`:
/// 落盘 `[assembly: InternalsVisibleTo("...")]` 到 `Properties/AssemblyInfo.g.cs`，
/// 使跨程序集织入/友元内部字段在磁盘 `dotnet build` 时保持与运行期一致的可见性。
/// 返回是否写出。
pub fn write_assembly_info_if_needed(
    output_directory: &Path,
    friend_targets: Option<&[String]>,
) -> bool {
    let Some(friend_targets) = friend_targets else {
        return false;
    };
    if friend_targets.is_empty() {
        return false;
    }

    let mut ordered: Vec<String> = Vec::new();
    {
        // 非空白 → 去公钥/扩展名 → 再滤空白 → `Distinct(OrdinalIgnoreCase)` → `OrderBy(Ordinal)`。
        let mut seen: HashSet<String> = HashSet::new();
        for name in friend_targets {
            if name.trim().is_empty() {
                continue;
            }
            let stripped = strip_public_key_and_extension(name);
            if stripped.trim().is_empty() {
                continue;
            }
            if seen.insert(stripped.to_lowercase()) {
                ordered.push(stripped);
            }
        }
        ordered.sort();
    }
    if ordered.is_empty() {
        return false;
    }

    let props_dir = output_directory.join("Properties");
    let _ = std::fs::create_dir_all(&props_dir);
    let mut sb = String::new();
    sb.push_str("// <auto-generated />\n");
    for target in &ordered {
        let escaped = target.replace('\\', "\\\\").replace('"', "\\\"");
        sb.push_str(&format!(
            "[assembly: System.Runtime.CompilerServices.InternalsVisibleTo(\"{escaped}\")]\n"
        ));
    }

    let _ = std::fs::write(props_dir.join("AssemblyInfo.g.cs"), sb);
    true
}

/// C# `StripPublicKeyAndExtension`。
fn strip_public_key_and_extension(name: &str) -> String {
    let simple = match name.find(',') {
        Some(comma) => &name[..comma],
        None => name,
    };
    strip_extension(simple.trim()).to_string()
}

// ---------------------------------------------------------------------------
// ComputeAssemblyDependencies
// ---------------------------------------------------------------------------

fn eq_ignore_case(a: &str, b: &str) -> bool {
    a.eq_ignore_ascii_case(b)
}

/// C# `TieLayer` / `Layer`: `Assembly-CSharp-firstpass.dll` = 0、普通 = 1、
/// `Assembly-CSharp.dll` = 2。
fn tie_layer(name: &str) -> i32 {
    if eq_ignore_case(name, "Assembly-CSharp-firstpass.dll") {
        0
    } else if eq_ignore_case(name, "Assembly-CSharp.dll") {
        2
    } else {
        1
    }
}

/// `BinaryPrimitives.ReadInt32LittleEndian(span)` over an exact 4-byte window.
fn read_i32_le(bytes: &[u8]) -> i32 {
    i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// C# `ComputeAssemblyDependencies(metadata, model, graph, exportedImages)`:
/// 基于元数据真实程序集引用表（`assemblies` + `referencedAssemblies`）与 `Il2CppTypeGraph` 类型边
/// 构建跨程序集真实依赖图并做 Kahn 拓扑排序（破除 IL 级罕见环路以杜绝 MSBuild MSB4006），
/// 彻底取代易把真实依赖颠倒的纯字典序方案。
pub fn compute_assembly_dependencies(
    metadata: Option<&GlobalMetadata>,
    model: &MetadataMemberModel,
    graph: Option<&Il2CppTypeGraph<'_>>,
    exported_images: &[String],
) -> AssemblyDependencyPlan {
    // `Distinct(StringComparer.OrdinalIgnoreCase)`（保首个拼写）。
    let mut distinct_images: Vec<String> = Vec::new();
    {
        let mut seen: HashSet<String> = HashSet::new();
        for image in exported_images {
            if seen.insert(image.to_lowercase()) {
                distinct_images.push(image.clone());
            }
        }
    }
    if distinct_images.len() <= 1 {
        let mut single_map: HashMap<String, Vec<String>> = HashMap::new();
        for image in &distinct_images {
            single_map.insert(image.to_lowercase(), Vec::new());
        }
        return AssemblyDependencyPlan {
            ordered_images: distinct_images,
            peer_dependencies: single_map,
        };
    }

    let exported_set: HashSet<String> = distinct_images
        .iter()
        .map(|image| image.to_lowercase())
        .collect();
    let contains_exported =
        |set: &HashSet<String>, name: &str| -> bool { set.contains(&name.to_lowercase()) };

    let mut image_by_index: HashMap<i32, String> = HashMap::new();
    let mut image_by_assembly_index: HashMap<i32, String> = HashMap::new();
    for image in &model.images {
        image_by_index
            .entry(image.index)
            .or_insert_with(|| image.name.clone());
        image_by_assembly_index
            .entry(image.assembly_index)
            .or_insert_with(|| image.name.clone());
    }

    // deps[A] = { B | A depends on B }，仅限 exportedImages 内部边（键小写化
    // 等价于 OrdinalIgnoreCase 字典；值集合同理）。
    let mut deps: HashMap<String, HashSet<String>> = HashMap::new();
    for image in &distinct_images {
        deps.insert(image.to_lowercase(), HashSet::new());
    }

    // 1) 从 global-metadata.dat 的 assemblies + referencedAssemblies 表读取真实程序集引用边（v24–v108 通用校验）。
    if let Some(metadata) = metadata {
        try_collect_metadata_assembly_edges(
            metadata,
            model,
            &image_by_index,
            &image_by_assembly_index,
            &exported_set,
            &mut deps,
        );
    }

    // 2) 补充从 MetadataMemberModel + Il2CppTypeGraph 提取的跨程序集类型引用边（兼容无原始字节的合成模型及任意新版本）。
    if let Some(graph) = graph {
        collect_type_graph_edges(model, graph, &exported_set, &mut deps);
    }

    // 3) 若两程序集之间无显式边但其中一个是 Assembly-CSharp-firstpass，让 Assembly-CSharp 仍保留传统 Unity firstpass 依赖。
    if contains_exported(&exported_set, "Assembly-CSharp.dll")
        && contains_exported(&exported_set, "Assembly-CSharp-firstpass.dll")
        && !deps["assembly-csharp-firstpass.dll"].contains("assembly-csharp.dll")
    {
        deps.get_mut("assembly-csharp.dll")
            .expect("exported image key present")
            .insert("assembly-csharp-firstpass.dll".to_string());
    }

    // Kahn 拓扑排序（被依赖的程序集排在前面；若存在 IL 环路，按确定性层级与名字破环，保证严格 DAG）。
    let mut remaining: Vec<String> = distinct_images.clone();
    let mut ordered: Vec<String> = Vec::with_capacity(distinct_images.len());
    let mut position: HashMap<String, usize> = HashMap::new();
    while !remaining.is_empty() {
        let remaining_set: HashSet<String> = remaining.iter().map(|r| r.to_lowercase()).collect();
        let mut ready: Vec<String> = remaining
            .iter()
            .filter(|img| {
                let key = img.to_lowercase();
                deps.get(&key)
                    .is_some_and(|targets| targets.iter().all(|dep| !remaining_set.contains(dep)))
            })
            .cloned()
            .collect();
        ready.sort_by(|a, b| {
            tie_layer(a)
                .cmp(&tie_layer(b))
                .then_with(|| a.to_lowercase().cmp(&b.to_lowercase()))
        });
        let chosen = if let Some(first) = ready.first() {
            first.clone()
        } else {
            // 环路破环：优先挑入度（未满足依赖数）最少、层级最低的节点先行放出。
            let mut candidates = remaining.clone();
            candidates.sort_by(|a, b| {
                let unsatisfied = |name: &str| -> usize {
                    match deps.get(&name.to_lowercase()) {
                        Some(targets) => targets
                            .iter()
                            .filter(|dep| remaining_set.contains(*dep))
                            .count(),
                        None => 0,
                    }
                };
                unsatisfied(a)
                    .cmp(&unsatisfied(b))
                    .then_with(|| tie_layer(a).cmp(&tie_layer(b)))
                    .then_with(|| a.to_lowercase().cmp(&b.to_lowercase()))
            });
            candidates
                .first()
                .expect("remaining non-empty in break-glass branch")
                .clone()
        };

        position.insert(chosen.to_lowercase(), ordered.len());
        ordered.push(chosen.clone());
        remaining.retain(|img| !eq_ignore_case(img, &chosen));
    }

    // 仅保留指向拓扑序更前节点的边，确保无环；保留真实依赖边顺序。
    let mut acyclic_peers: HashMap<String, Vec<String>> = HashMap::new();
    for image in &ordered {
        let my_pos = position[&image.to_lowercase()];
        let key = image.to_lowercase();
        let mut peers: Vec<String> = match deps.get(&key) {
            Some(targets) => targets
                .iter()
                .filter_map(|dep| match position.get(dep) {
                    Some(&dep_pos) if dep_pos < my_pos => Some(dep.clone()),
                    _ => None,
                })
                .collect(),
            None => Vec::new(),
        };
        peers.sort_by_key(|dep| position[dep]);
        acyclic_peers.insert(image.to_lowercase(), peers);
    }

    AssemblyDependencyPlan {
        ordered_images: ordered,
        peer_dependencies: acyclic_peers,
    }
}

/// C# `TryCollectMetadataAssemblyEdges`。
fn try_collect_metadata_assembly_edges(
    metadata: &GlobalMetadata,
    model: &MetadataMemberModel,
    image_by_index: &HashMap<i32, String>,
    image_by_assembly_index: &HashMap<i32, String>,
    exported_set: &HashSet<String>,
    deps: &mut HashMap<String, HashSet<String>>,
) {
    // `metadata.TryGetTableSlice("assemblies", out asmSlice)` 等价面：
    // Rust 侧 `try_get_table_slice` 在出错（切片越界）时回 Err，此处按 C# 的
    // 「取不到即无边」语义折叠为提前返回。
    let asm_slice = match metadata.try_get_table_slice("assemblies") {
        Ok(Some(slice)) => slice,
        _ => return,
    };
    let ref_slice = match metadata.try_get_table_slice("referencedAssemblies") {
        Ok(Some(slice)) => slice,
        _ => return,
    };
    if asm_slice.is_empty()
        || ref_slice.is_empty()
        || ref_slice.len() % 4 != 0
        || model.images.is_empty()
    {
        return;
    }

    let assembly_count = model.images.len();
    if asm_slice.len() % assembly_count != 0 {
        return;
    }

    let entry_size = asm_slice.len() / assembly_count;
    // v24.5–v108 为 64 字节，v24.0–v24.4（含 hashValueIndex）为 68 字节。
    if entry_size != 64 && entry_size != 68 {
        return;
    }

    let ref_count = ref_slice.len() / 4;
    for i in 0..assembly_count {
        let offset = i * entry_size;
        let image_idx = read_i32_le(&asm_slice[offset..offset + 4]);
        let ref_start = read_i32_le(&asm_slice[offset + 8..offset + 12]);
        let ref_len = read_i32_le(&asm_slice[offset + 12..offset + 16]);
        let Some(from_name) = image_by_index.get(&image_idx) else {
            continue;
        };
        if image_idx < 0
            || !exported_set.contains(&from_name.to_lowercase())
            || ref_start < 0
            || ref_len <= 0
            || (ref_start as usize) + (ref_len as usize) > ref_count
        {
            continue;
        }

        for r in 0..ref_len {
            let target_asm_idx = read_i32_le(
                &ref_slice[((ref_start + r) as usize) * 4..((ref_start + r) as usize) * 4 + 4],
            );
            if let Some(target_name) = image_by_assembly_index.get(&target_asm_idx)
                && exported_set.contains(&target_name.to_lowercase())
                && !eq_ignore_case(from_name, target_name)
                && let Some(entry) = deps.get_mut(&from_name.to_lowercase())
            {
                entry.insert(target_name.to_lowercase());
            }
        }
    }
}

/// C# `CollectTypeGraphEdges`。
fn collect_type_graph_edges(
    model: &MetadataMemberModel,
    graph: &Il2CppTypeGraph<'_>,
    exported_set: &HashSet<String>,
    deps: &mut HashMap<String, HashSet<String>>,
) {
    let mut type_to_image_name: HashMap<i32, String> = HashMap::with_capacity(model.types.len());
    for image in &model.images {
        for i in image.type_start..image.type_start + image.type_count {
            type_to_image_name.insert(i, image.name.clone());
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn record_node(
        from_image: &str,
        node: Option<&Il2CppTypeNode>,
        type_to_image_name: &HashMap<i32, String>,
        exported_set: &HashSet<String>,
        deps: &mut HashMap<String, HashSet<String>>,
    ) {
        let Some(node) = node else {
            return;
        };
        if let Some(def_idx) = node.type_definition_index
            && let Some(target_image) = type_to_image_name.get(&def_idx)
            && exported_set.contains(&target_image.to_lowercase())
            && !eq_ignore_case(from_image, target_image)
            && let Some(entry) = deps.get_mut(&from_image.to_lowercase())
        {
            entry.insert(target_image.to_lowercase());
        }
        if let Some(element) = &node.element {
            record_node(
                from_image,
                Some(element),
                type_to_image_name,
                exported_set,
                deps,
            );
        }
        for argument in &node.generic_arguments {
            record_node(
                from_image,
                Some(argument),
                type_to_image_name,
                exported_set,
                deps,
            );
        }
    }

    fn record_type_ref(
        from_image: &str,
        type_index: i32,
        visited_types: &mut HashSet<i32>,
        graph: &Il2CppTypeGraph<'_>,
        type_to_image_name: &HashMap<i32, String>,
        exported_set: &HashSet<String>,
        deps: &mut HashMap<String, HashSet<String>>,
    ) {
        if type_index < 0 || !visited_types.insert(type_index) {
            return;
        }
        let owned = graph.decode(type_index);
        record_node(
            from_image,
            owned.as_ref(),
            type_to_image_name,
            exported_set,
            deps,
        );
    }

    for image in &model.images {
        if !exported_set.contains(&image.name.to_lowercase()) {
            continue;
        }

        let mut visited: HashSet<i32> = HashSet::new();
        for t in image.type_start..image.type_start + image.type_count {
            let Some(type_info) = model.type_at(t) else {
                continue;
            };
            // C# `model.TypeAt(t) is not { } type` 后按值取各范围；此处
            // 先拷出范围端点（字段均为 Copy），避免借用整表期间可变借 deps。
            let parent_type_index = type_info.parent_type_index;
            let interfaces = type_info.interfaces;
            let fields = type_info.fields;
            let methods = type_info.methods;

            record_type_ref(
                &image.name,
                parent_type_index,
                &mut visited,
                graph,
                &type_to_image_name,
                exported_set,
                deps,
            );
            // C# `Math.Max(0, range.Start)` 起、`range.End`（= `Start + Count`，
            // 负数/溢出时抛 `InvalidOperationException`）止、再以表长截断：
            // Rust 侧 `DefinitionRange::end()` 对负数范围回 `Err`，此处按
            // 「整段不可信即跳过该表」折叠（模型由元数据读取器产出，范围
            // 恒非负，Err 分支不可达）。
            let interfaces_end = interfaces.end().unwrap_or(interfaces.start.max(0));
            for i in usize::try_from(interfaces.start.max(0)).unwrap_or(0)
                ..usize::try_from(interfaces_end).unwrap_or(0)
            {
                if i >= model.interface_type_indices.len() {
                    break;
                }
                let type_index = model.interface_type_indices[i];
                record_type_ref(
                    &image.name,
                    type_index,
                    &mut visited,
                    graph,
                    &type_to_image_name,
                    exported_set,
                    deps,
                );
            }

            let fields_end = fields.end().unwrap_or(fields.start.max(0));
            for i in usize::try_from(fields.start.max(0)).unwrap_or(0)
                ..usize::try_from(fields_end).unwrap_or(0)
            {
                if i >= model.fields.len() {
                    break;
                }
                let type_index = model.fields[i].type_index;
                record_type_ref(
                    &image.name,
                    type_index,
                    &mut visited,
                    graph,
                    &type_to_image_name,
                    exported_set,
                    deps,
                );
            }

            let methods_end = methods.end().unwrap_or(methods.start.max(0));
            for m in usize::try_from(methods.start.max(0)).unwrap_or(0)
                ..usize::try_from(methods_end).unwrap_or(0)
            {
                if m >= model.methods.len() {
                    break;
                }
                let method = &model.methods[m];
                let return_type_index = method.return_type_index;
                let parameter_start = method.parameter_start;
                let parameter_count = method.parameter_count;
                record_type_ref(
                    &image.name,
                    return_type_index,
                    &mut visited,
                    graph,
                    &type_to_image_name,
                    exported_set,
                    deps,
                );
                for p in usize::try_from(parameter_start.max(0)).unwrap_or(0)
                    ..usize::try_from(parameter_start + parameter_count).unwrap_or(0)
                {
                    if p >= model.parameters.len() {
                        break;
                    }
                    let type_index = model.parameters[p].type_index;
                    record_type_ref(
                        &image.name,
                        type_index,
                        &mut visited,
                        graph,
                        &type_to_image_name,
                        exported_set,
                        deps,
                    );
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// AcyclicPeerAssemblies
// ---------------------------------------------------------------------------

/// C# `AcyclicPeerAssemblies(imageName, allImages)`:
/// 基于确定性拓扑序构建严格无环（DAG）的跨程序集引用图（无元数据依赖边时的兜底），彻底根治多程序集导出全互联导致的 MSBuild MSB4006 循环引用错误：
/// `Assembly-CSharp-firstpass`（层级 0）< 独立 `.asmdef`（层级 1，按字典序）< `Assembly-CSharp`（层级 2）。
/// 仅允许较高层级引用较低层级，保证严格无环。
pub fn acyclic_peer_assemblies(image_name: &str, all_images: &[String]) -> Vec<String> {
    // `Distinct(OrdinalIgnoreCase)`（保首个拼写）→ 按层级再按名字排序。
    let mut ordered: Vec<String> = Vec::new();
    {
        let mut seen: HashSet<String> = HashSet::new();
        for image in all_images {
            if seen.insert(image.to_lowercase()) {
                ordered.push(image.clone());
            }
        }
        ordered.sort_by(|a, b| {
            tie_layer(a)
                .cmp(&tie_layer(b))
                .then_with(|| a.to_lowercase().cmp(&b.to_lowercase()))
        });
    }
    let my_index = ordered
        .iter()
        .position(|name| eq_ignore_case(name, image_name));
    match my_index {
        Some(index) if index > 0 => ordered[..index].to_vec(),
        _ => Vec::new(),
    }
}

// ---------------------------------------------------------------------------
// StripExtension
// ---------------------------------------------------------------------------

/// C# `StripExtension(name)`: 去尾 `.dll`（OrdinalIgnoreCase）。
fn strip_extension(name: &str) -> &str {
    if name.len() >= 4 && name[name.len() - 4..].eq_ignore_ascii_case(".dll") {
        &name[..name.len() - 4]
    } else {
        name
    }
}

// ---------------------------------------------------------------------------
// SHA-256 面（sha2 workspace 依赖已补，summaries 与 C# 逐字节一致）
// ---------------------------------------------------------------------------

/// `SHA256.HashData(data)` — the two consumers (`safe_file_name`
/// truncation suffix, `deterministic_guid`) are aligned on the 32-byte
/// digest.
fn sha256(data: &[u8]) -> [u8; 32] {
    use sha2::Digest as _;
    sha2::Sha256::digest(data).into()
}

/// `Convert.ToHexString(digest)[..8]`: 前 4 字节的大写十六进制。
fn hex_upper_first8(digest: &[u8; 32]) -> String {
    let mut out = String::with_capacity(8);
    for byte in &digest[..4] {
        out.push_str(&format!("{byte:02X}"));
    }
    out
}
