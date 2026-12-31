//! Port of `Khymics/Khymics.Decompiler.Cli/InputPackageResolver.cs`。
//!
//! 一键输入解析器：将 `.apk`、`.xapk` / `.apks` / `.zip`、游戏目录（含拆包目录或 APK 集合目录）
//! 或直接给出的 `libil2cpp.so` + `global-metadata.dat` 统一解析为可立即反编译的二进制与元数据路径。
//!
//! NOTE(port): C# 用 `System.IO.Compression.ZipArchive`；`khymics-cli` 的依赖面没有 zip crate，
//! 故本文件内置一个最小 ZIP 读取器（中央目录解析 + store/raw-deflate 解压，流式落盘，
//! 含 ZIP64 extra 字段与 EOCD64 基本支持）。lead 补 `zip` 依赖后可将 `ZipReader` 一行换为
//! `zip::ZipArchive` 并删除文件尾部的读取器实现；对外公开面不变。语义对齐 `.NET ZipArchive`：
//! 容器损坏抛 InvalidData（`InputPackageResolveError::InvalidData`），IO 错误透传
//! （`InputPackageResolveError::Io`，含文件不存在），不支持的压缩方式按 InvalidData 处理。
//!
//! NOTE(port): C# `Path.GetFullPath` 对应 `std::path::absolute`（仅词法绝对化，不触碰文件系统、
//! 不解析符号链接）。C# 的 `new FileNotFoundException(message, full)` 在 .NET 运行时 `Message`
//! 还可能附加文件名后缀；此处 `Display` 只输出源码里的 message 原文，完整路径单独放在
//! `InputPackageResolveError::FileNotFound::path`（lead 对齐调用方时决定如何呈现）。
//!
//! NOTE(port): `Guid.NewGuid().ToString("N")[..12]` 的随机性用系统时间纳秒 + pid + 原子计数器
//! 混合（splitmix64）生成的十六进制串替代，仅用于临时目录唯一性，不影响任何确定性输出。

use std::collections::VecDeque;
use std::fmt;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// C# 异常的 Rust 对应面：`FileNotFoundException` / `InvalidDataException` / `IOException`。
#[derive(Debug)]
pub enum InputPackageResolveError {
    FileNotFound {
        message: String,
        // NOTE(port): carries the .NET `FileNotFoundException(message, fileName)`
        // parity payload; `Display` uses the verbatim message only (see header).
        #[allow(dead_code)]
        path: Option<PathBuf>,
    },
    InvalidData {
        message: String,
    },
    Io(io::Error),
}

impl fmt::Display for InputPackageResolveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            InputPackageResolveError::FileNotFound { message, .. } => f.write_str(message),
            InputPackageResolveError::InvalidData { message } => f.write_str(message),
            InputPackageResolveError::Io(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for InputPackageResolveError {}

impl From<io::Error> for InputPackageResolveError {
    fn from(e: io::Error) -> Self {
        InputPackageResolveError::Io(e)
    }
}

impl From<ZipError> for InputPackageResolveError {
    fn from(e: ZipError) -> Self {
        match e {
            ZipError::Io(inner) => InputPackageResolveError::Io(inner),
            ZipError::InvalidData(message) => InputPackageResolveError::InvalidData { message },
        }
    }
}

/// C# `ResolvedGameInput`：解析结果，临时目录随其析构一并清理（对应 `IDisposable`）。
#[derive(Debug)]
pub struct ResolvedGameInput {
    pub elf_path: PathBuf,
    pub metadata_path: PathBuf,
    pub script_json_path: Option<PathBuf>,
    pub display_name: String,
    temp_directory: Option<PathBuf>,
}

impl ResolvedGameInput {
    pub fn new(
        elf_path: impl Into<PathBuf>,
        metadata_path: impl Into<PathBuf>,
        script_json_path: Option<PathBuf>,
        display_name: impl Into<String>,
        temp_directory: Option<PathBuf>,
    ) -> Self {
        Self {
            elf_path: elf_path.into(),
            metadata_path: metadata_path.into(),
            script_json_path,
            display_name: display_name.into(),
            temp_directory,
        }
    }

    /// C# 私有 `_tempDirectory` 的只读访问（解包产生的临时目录；目录输入时为 `None`）。
    // NOTE(port): API parity surface (C# exposes the temp dir); current CLI
    // callers keep the resolver alive instead of querying the path.
    #[allow(dead_code)]
    pub fn temp_directory(&self) -> Option<&Path> {
        self.temp_directory.as_deref()
    }

    pub fn is_archive_path(path: &Path) -> bool {
        if !path.is_file() {
            return false;
        }
        let text = path_string(path).to_lowercase();
        [".apk", ".aab", ".xapk", ".apks", ".zip"]
            .iter()
            .any(|suffix| text.ends_with(suffix))
    }

    pub fn is_single_container_input(path: &Path) -> bool {
        path.is_dir() || Self::is_archive_path(path)
    }

    /// 从单个 `.apk`、`.aab`、`.xapk`、`.apks`、`.zip` 或目录自动提取/定位 ARM64 `libil2cpp.so` 与 `global-metadata.dat`。
    pub fn resolve_container(input_path: &Path) -> Result<Self, InputPackageResolveError> {
        let full = std::path::absolute(input_path)?;
        if full.is_dir() {
            return resolve_directory(&full);
        }
        if Self::is_archive_path(&full) {
            return resolve_archive(&full);
        }
        Err(InputPackageResolveError::FileNotFound {
            message: format!(
                "Unrecognized input path (expected .apk/.aab/.xapk/.apks/.zip or game directory): {}",
                full.display()
            ),
            path: Some(full),
        })
    }
}

impl Drop for ResolvedGameInput {
    fn drop(&mut self) {
        // 临时目录清理失败不影响主流程结果。
        if let Some(dir) = &self.temp_directory {
            if !dir.as_os_str().is_empty() && dir.exists() {
                let _ = std::fs::remove_dir_all(dir);
            }
        }
    }
}

fn resolve_directory(directory: &Path) -> Result<ResolvedGameInput, InputPackageResolveError> {
    // 1. 优先直接寻找已解包的 ARM64 libil2cpp.so 与 global-metadata.dat（深度放宽到 8 以覆盖 base/assets/bin/Data/Managed/Metadata/ 等拆包路径）。
    let all_elf_candidates = safe_enumerate_files(directory, "libil2cpp.so", 8);
    let mut elf_candidates: Vec<PathBuf> = all_elf_candidates
        .iter()
        .filter(|p| is_supported_elf_file(p))
        .cloned()
        .collect();
    elf_candidates.sort_by(|a, b| {
        let sa = path_string(a);
        let sb = path_string(b);
        elf_path_rank(&sa)
            .cmp(&elf_path_rank(&sb))
            .then_with(|| has_input_segment(&sb).cmp(&has_input_segment(&sa)))
            .then_with(|| sa.chars().count().cmp(&sb.chars().count()))
    });
    let mut meta_candidates = safe_enumerate_files(directory, "global-metadata.dat", 8);
    meta_candidates.sort_by(|a, b| {
        let sa = path_string(a);
        let sb = path_string(b);
        has_input_segment(&sb)
            .cmp(&has_input_segment(&sa))
            .then_with(|| sa.chars().count().cmp(&sb.chars().count()))
    });

    if !elf_candidates.is_empty() && !meta_candidates.is_empty() {
        // 优先按最长公共目录前缀配对 ELF 与 metadata，防止目录下含多个版本/游戏时张冠李戴。
        let (best_elf, best_meta) = pair_closest(&elf_candidates, &meta_candidates);
        let common_root_owned = common_directory(&best_elf, &best_meta);
        let common_root: &Path = common_root_owned.as_deref().unwrap_or(directory);
        let script = safe_enumerate_files(common_root, "script.json", 3)
            .into_iter()
            .next()
            .or_else(|| {
                safe_enumerate_files(directory, "script.json", 4)
                    .into_iter()
                    .next()
            });
        return Ok(ResolvedGameInput::new(
            best_elf,
            best_meta,
            script,
            dir_display_name(directory),
            None,
        ));
    }

    // 2. 目录内含单个或多个 .apk / .aab / .xapk（例如 base.apk + split_config.arm64_v8a.apk）：联合提取！
    let mut archives: Vec<PathBuf> = top_level_files(directory)?
        .into_iter()
        .filter(|p| ResolvedGameInput::is_archive_path(p))
        .collect();
    sort_archives(&mut archives);
    if archives.is_empty() {
        // 兼容一层子目录如 game_10/apks/*.apk
        let mut collected = Vec::new();
        for sub in top_level_subdirs(directory)? {
            collected.extend(
                top_level_files(&sub)?
                    .into_iter()
                    .filter(|p| ResolvedGameInput::is_archive_path(p)),
            );
        }
        sort_archives(&mut collected);
        archives = collected;
    }

    if !archives.is_empty() {
        return extract_from_archives(&archives, &dir_display_name(directory), true);
    }

    if !all_elf_candidates.is_empty() && elf_candidates.is_empty() {
        return Err(InputPackageResolveError::InvalidData {
            message: format!(
                "Directory {} only contains libil2cpp.so for an unsupported architecture (supports ARM64 ELF64 and ARM32 ELF32).",
                directory.display()
            ),
        });
    }

    Err(InputPackageResolveError::FileNotFound {
        message: format!(
            "Directory {} contains no ARM64/ARM32 libil2cpp.so + global-metadata.dat and no .apk/.aab/.xapk/.apks/.zip package.",
            directory.display()
        ),
        path: None,
    })
}

fn resolve_archive(archive_path: &Path) -> Result<ResolvedGameInput, InputPackageResolveError> {
    let display_name = archive_path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    extract_from_archives(&[archive_path.to_path_buf()], &display_name, false)
}

fn extract_from_archives(
    archive_paths: &[PathBuf],
    display_name: &str,
    ignore_bad_archives: bool,
) -> Result<ResolvedGameInput, InputPackageResolveError> {
    let guid = new_guid_n();
    let suffix: String = guid.chars().take(12).collect();
    let temp_dir = std::env::temp_dir().join(format!("il2cpp-decompiler-{suffix}"));
    std::fs::create_dir_all(&temp_dir)?;

    let mut elf_out: Option<PathBuf> = None;
    let mut meta_out: Option<PathBuf> = None;
    let mut script_out: Option<PathBuf> = None;

    let outcome = (|| -> Result<(), InputPackageResolveError> {
        for archive_path in archive_paths {
            let mut zip = match ZipReader::open(archive_path) {
                Ok(zip) => zip,
                Err(e) => {
                    let err = InputPackageResolveError::from(e);
                    if ignore_bad_archives && is_ignorable(&err) {
                        continue;
                    }
                    return Err(err);
                }
            };
            match scan_zip(
                &mut zip,
                &temp_dir,
                &mut elf_out,
                &mut meta_out,
                &mut script_out,
                0,
            ) {
                Ok(()) => {}
                Err(e) => {
                    if ignore_bad_archives && is_ignorable(&e) {
                        continue;
                    }
                    return Err(e);
                }
            }
            if elf_out.is_some() && meta_out.is_some() {
                break;
            }
        }
        Ok(())
    })();

    if let Err(e) = outcome {
        let _ = std::fs::remove_dir_all(&temp_dir);
        return Err(e);
    }

    if elf_out.is_none() || meta_out.is_none() {
        let missing = match (&elf_out, &meta_out) {
            (None, None) => "lib/arm64-v8a/libil2cpp.so (or lib/armeabi-v7a/libil2cpp.so) and global-metadata.dat",
            (None, _) => "lib/arm64-v8a/libil2cpp.so or lib/armeabi-v7a/libil2cpp.so (supports ARM64 ELF64 / ARM32 ELF32)",
            _ => "assets/bin/Data/Managed/Metadata/global-metadata.dat",
        };
        let _ = std::fs::remove_dir_all(&temp_dir);
        return Err(InputPackageResolveError::FileNotFound {
            message: format!("Failed to extract {missing} from input package."),
            path: None,
        });
    }

    Ok(ResolvedGameInput::new(
        elf_out.expect("checked above"),
        meta_out.expect("checked above"),
        script_out,
        display_name,
        Some(temp_dir),
    ))
}

fn is_ignorable(err: &InputPackageResolveError) -> bool {
    matches!(
        err,
        InputPackageResolveError::InvalidData { .. } | InputPackageResolveError::Io(_)
    )
}

fn scan_zip(
    archive: &mut ZipReader,
    temp_dir: &Path,
    elf_out: &mut Option<PathBuf>,
    meta_out: &mut Option<PathBuf>,
    script_out: &mut Option<PathBuf>,
    depth: u32,
) -> Result<(), InputPackageResolveError> {
    // 第一轮：精确匹配本层中的 ARM64 libil2cpp.so、global-metadata.dat 与可选 script.json。
    let mut fallback_elfs: Vec<usize> = Vec::new();
    for idx in 0..archive.entries.len() {
        let normalized = archive.entries[idx].name.replace('\\', "/");
        let is_il2cpp_so =
            eq_ic(&normalized, "libil2cpp.so") || ends_with_ic(&normalized, "/libil2cpp.so");
        let is_metadata = eq_ic(&normalized, "global-metadata.dat")
            || ends_with_ic(&normalized, "/global-metadata.dat");
        let is_script =
            eq_ic(&normalized, "script.json") || ends_with_ic(&normalized, "/script.json");

        if elf_out.is_none() && is_il2cpp_so {
            if contains_ic(&normalized, "arm64-v8a") {
                let info = archive.entries[idx].clone();
                let probe_path = temp_dir.join("libil2cpp.arm64.probe.so");
                archive
                    .extract_to_file(&info, &probe_path)
                    .map_err(InputPackageResolveError::from)?;
                if is_arm64_elf_file(&probe_path) {
                    let dest = temp_dir.join("libil2cpp.so");
                    move_overwrite(&probe_path, &dest)?;
                    *elf_out = Some(dest);
                } else {
                    let _ = std::fs::remove_file(&probe_path);
                }
            } else {
                fallback_elfs.push(idx);
            }
        } else if meta_out.is_none() && is_metadata {
            let info = archive.entries[idx].clone();
            let dest = temp_dir.join("global-metadata.dat");
            archive
                .extract_to_file(&info, &dest)
                .map_err(InputPackageResolveError::from)?;
            *meta_out = Some(dest);
        } else if script_out.is_none() && is_script {
            let info = archive.entries[idx].clone();
            let dest = temp_dir.join("script.json");
            archive
                .extract_to_file(&info, &dest)
                .map_err(InputPackageResolveError::from)?;
            *script_out = Some(dest);
        }
    }

    // 若未命中标准 arm64-v8a 路径，按优先级依次探测所有候选 libil2cpp.so，避免被首个 armeabi-v7a 条目截胡。
    if elf_out.is_none() && !fallback_elfs.is_empty() {
        fallback_elfs.sort_by(|&a, &b| {
            let na = &archive.entries[a].name;
            let nb = &archive.entries[b].name;
            let ka = contains_ic(na, "arm64") || contains_ic(na, "aarch64");
            let kb = contains_ic(nb, "arm64") || contains_ic(nb, "aarch64");
            let pa = if contains_ic(na, "armeabi") || contains_ic(na, "x86") {
                1
            } else {
                0
            };
            let pb = if contains_ic(nb, "armeabi") || contains_ic(nb, "x86") {
                1
            } else {
                0
            };
            kb.cmp(&ka)
                .then_with(|| pa.cmp(&pb))
                .then_with(|| na.chars().count().cmp(&nb.chars().count()))
        });
        let mut arm32_probe: Option<PathBuf> = None;
        for idx in fallback_elfs {
            let info = archive.entries[idx].clone();
            let probe_path = temp_dir.join("libil2cpp.probe.so");
            archive
                .extract_to_file(&info, &probe_path)
                .map_err(InputPackageResolveError::from)?;
            if is_arm64_elf_file(&probe_path) {
                let dest = temp_dir.join("libil2cpp.so");
                move_overwrite(&probe_path, &dest)?;
                *elf_out = Some(dest);
                break;
            }
            if arm32_probe.is_none() && is_arm32_elf_file(&probe_path) {
                let keep = temp_dir.join("libil2cpp.arm32.probe.so");
                move_overwrite(&probe_path, &keep)?;
                arm32_probe = Some(keep);
                continue;
            }
            let _ = std::fs::remove_file(&probe_path);
        }
        if elf_out.is_none()
            && let Some(keep) = arm32_probe
        {
            let dest = temp_dir.join("libil2cpp.so");
            move_overwrite(&keep, &dest)?;
            *elf_out = Some(dest);
        }
    }

    if elf_out.is_some() && meta_out.is_some() {
        return Ok(());
    }

    // 第二轮：支持 .xapk / .apks 内嵌的拆分 APK（优先探测 arm64 与 base APK，避免把数 GB 资源/语言分包白白解压到磁盘）。
    if depth >= 2 {
        return Ok(());
    }

    let mut nested_apks: Vec<usize> = (0..archive.entries.len())
        .filter(|&i| ends_with_ic(&archive.entries[i].name, ".apk"))
        .collect();
    nested_apks.sort_by(|&a, &b| {
        let na = &archive.entries[a].name;
        let nb = &archive.entries[b].name;
        nested_apk_priority(na)
            .cmp(&nested_apk_priority(nb))
            .then_with(|| na.to_lowercase().cmp(&nb.to_lowercase()))
    });

    for idx in nested_apks {
        if elf_out.is_some() && meta_out.is_some() {
            return Ok(());
        }
        // 流式落盘到临时文件而非整包读进内存，避免 1–2GB base.apk 造成数 GB 峰值内存/OOM。
        let info = archive.entries[idx].clone();
        let nested_temp_path = temp_dir.join(format!("nested-{}.apk", new_guid_n()));
        if let Err(e) = archive.extract_to_file(&info, &nested_temp_path) {
            let _ = std::fs::remove_file(&nested_temp_path);
            return Err(InputPackageResolveError::from(e));
        }
        let result = (|| -> Result<(), InputPackageResolveError> {
            let mut nested =
                ZipReader::open(&nested_temp_path).map_err(InputPackageResolveError::from)?;
            scan_zip(
                &mut nested,
                temp_dir,
                &mut *elf_out,
                &mut *meta_out,
                &mut *script_out,
                depth + 1,
            )
        })();
        let _ = std::fs::remove_file(&nested_temp_path);
        match result {
            Ok(()) => {}
            Err(InputPackageResolveError::InvalidData { .. }) => continue,
            Err(e) => return Err(e),
        }
    }

    Ok(())
}

fn nested_apk_priority(full_name: &str) -> i32 {
    let name = full_name
        .rsplit(|c| c == '\\' || c == '/')
        .next()
        .unwrap_or(full_name);
    if contains_ic(name, "arm64") {
        return 0;
    }
    if contains_ic(name, "armeabi") && !contains_ic(name, "x86") {
        return 1;
    }
    if eq_ic(name, "base.apk")
        || (!contains_ic(name, "split_config")
            && !contains_ic(name, "config.")
            && !contains_ic(name, "asset"))
    {
        return 2;
    }
    if contains_ic(name, "armeabi")
        || contains_ic(name, "x86")
        || contains_ic(name, "dpi")
        || contains_ic(name, "asset")
    {
        return 4;
    }
    3
}

/// Reads the ELF identification: `(EI_CLASS, e_machine)` for a valid ELF header.
fn elf_identity(path: &Path) -> Option<(u8, u16)> {
    let mut fs = File::open(path).ok()?;
    let mut header = [0u8; 20];
    let mut read = 0usize;
    while read < header.len() {
        match fs.read(&mut header[read..]) {
            Ok(0) => break,
            Ok(n) => read += n,
            Err(_) => return None,
        }
    }
    if read < 20 || header[0] != 0x7F || header[1] != b'E' || header[2] != b'L' || header[3] != b'F'
    {
        return None;
    }
    Some((header[4], u16::from_le_bytes([header[18], header[19]])))
}

fn is_arm64_elf_file(path: &Path) -> bool {
    // ELF64 + EM_AARCH64
    elf_identity(path) == Some((2, 183))
}

fn is_arm32_elf_file(path: &Path) -> bool {
    // ELF32 + EM_ARM
    elf_identity(path) == Some((1, 40))
}

fn is_supported_elf_file(path: &Path) -> bool {
    is_arm64_elf_file(path) || is_arm32_elf_file(path)
}

/// Sort rank for extracted `libil2cpp.so` paths: arm64 first, then arm32.
fn elf_path_rank(path: &str) -> i32 {
    if contains_ic(path, "arm64-v8a") || contains_ic(path, "aarch64") {
        0
    } else if contains_ic(path, "armeabi-v7a") || contains_ic(path, "armeabi") {
        1
    } else {
        2
    }
}

fn pair_closest(elfs: &[PathBuf], metas: &[PathBuf]) -> (PathBuf, PathBuf) {
    let mut best_elf = elfs[0].clone();
    let mut best_meta = metas[0].clone();
    let mut best_score: i64 = -1;
    for elf in elfs {
        let elf_text = path_string(elf);
        for meta in metas {
            let meta_text = path_string(meta);
            let score = common_prefix_length(&elf_text, &meta_text) as i64
                + if contains_ic(&elf_text, "arm64-v8a") {
                    1024
                } else if contains_ic(&elf_text, "armeabi") {
                    512
                } else {
                    0
                };
            if score > best_score {
                best_score = score;
                best_elf = elf.clone();
                best_meta = meta.clone();
            }
        }
    }
    (best_elf, best_meta)
}

fn common_prefix_length(a: &str, b: &str) -> usize {
    let mut last_sep = 0usize;
    for (i, (ca, cb)) in a.chars().zip(b.chars()).enumerate() {
        if !ca.to_lowercase().eq(cb.to_lowercase()) {
            break;
        }
        if ca == '\\' || ca == '/' {
            last_sep = i;
        }
    }
    last_sep
}

fn common_directory(a: &Path, b: &Path) -> Option<PathBuf> {
    let a_text = path_string(a);
    let b_text = path_string(b);
    let len = common_prefix_length(&a_text, &b_text);
    if len > 0 {
        Some(PathBuf::from(a_text.chars().take(len).collect::<String>()))
    } else {
        None
    }
}

fn safe_enumerate_files(root: &Path, pattern: &str, max_depth: u32) -> Vec<PathBuf> {
    let mut result = Vec::new();
    let mut pending: VecDeque<(PathBuf, u32)> = VecDeque::new();
    pending.push_back((root.to_path_buf(), 0));
    while let Some((dir, depth)) = pending.pop_front() {
        let read_dir = match std::fs::read_dir(&dir) {
            Ok(rd) => rd,
            Err(_) => continue,
        };
        let mut subdirs: Vec<PathBuf> = Vec::new();
        for entry in read_dir {
            let entry = match entry {
                Ok(e) => e,
                Err(_) => continue,
            };
            let path = entry.path();
            if path.is_file() {
                if eq_ic(&file_name_string(&path), pattern) {
                    result.push(path);
                }
            } else if path.is_dir() {
                subdirs.push(path);
            }
        }
        if depth >= max_depth {
            continue;
        }
        for sub in subdirs {
            pending.push_back((sub, depth + 1));
        }
    }
    result
}

fn top_level_files(dir: &Path) -> Result<Vec<PathBuf>, InputPackageResolveError> {
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_file() {
            files.push(path);
        }
    }
    Ok(files)
}

fn top_level_subdirs(dir: &Path) -> Result<Vec<PathBuf>, InputPackageResolveError> {
    let mut subdirs = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            subdirs.push(path);
        }
    }
    Ok(subdirs)
}

fn sort_archives(archives: &mut [PathBuf]) {
    archives.sort_by(|a, b| {
        let sa = path_string(a);
        let sb = path_string(b);
        let a_base = contains_ic(&file_name_string(a), "base");
        let b_base = contains_ic(&file_name_string(b), "base");
        contains_ic(&sb, "arm64")
            .cmp(&contains_ic(&sa, "arm64"))
            .then_with(|| b_base.cmp(&a_base))
            .then_with(|| sa.to_lowercase().cmp(&sb.to_lowercase()))
    });
}

fn has_input_segment(path_text: &str) -> bool {
    contains_ic(path_text, "\\input\\") || contains_ic(path_text, "/input/")
}

fn dir_display_name(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

fn move_overwrite(src: &Path, dst: &Path) -> Result<(), InputPackageResolveError> {
    if dst.exists() {
        std::fs::remove_file(dst)?;
    }
    std::fs::rename(src, dst)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// 路径文本大小写不敏感辅助（对应 C# OrdinalIgnoreCase 比较面）
// ---------------------------------------------------------------------------

fn path_string(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

fn file_name_string(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

fn eq_ic(a: &str, b: &str) -> bool {
    a.to_lowercase() == b.to_lowercase()
}

fn contains_ic(haystack: &str, needle: &str) -> bool {
    haystack.to_lowercase().contains(&needle.to_lowercase())
}

fn ends_with_ic(text: &str, suffix: &str) -> bool {
    text.to_lowercase().ends_with(&suffix.to_lowercase())
}

// ---------------------------------------------------------------------------
// GUID 替代生成（见文件头 NOTE(port)）
// ---------------------------------------------------------------------------

static GUID_COUNTER: AtomicU64 = AtomicU64::new(0);

fn new_guid_n() -> String {
    let counter = GUID_COUNTER.fetch_add(0x9E37_79B9_7F4A_7C15, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let pid = u64::from(std::process::id());
    let mut state = nanos
        ^ pid.wrapping_mul(0x2545_F491_4F6C_DD1D)
        ^ counter.wrapping_add(0xA076_1D64_78BD_642F);
    let mut next = move || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    format!("{:016x}{:016x}", next(), next())
}

// ---------------------------------------------------------------------------
// 最小 ZIP 读取器（见文件头 NOTE(port)）：中央目录 + store/deflate 流式解压
// ---------------------------------------------------------------------------

#[derive(Debug)]
enum ZipError {
    Io(io::Error),
    InvalidData(String),
}

impl fmt::Display for ZipError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ZipError::Io(e) => write!(f, "{e}"),
            ZipError::InvalidData(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for ZipError {}

impl From<io::Error> for ZipError {
    fn from(e: io::Error) -> Self {
        ZipError::Io(e)
    }
}

fn zip_invalid(message: impl Into<String>) -> ZipError {
    ZipError::InvalidData(message.into())
}

#[derive(Clone)]
struct ZipEntryInfo {
    name: String,
    method: u16,
    compressed_size: u64,
    #[allow(dead_code)]
    uncompressed_size: u64,
    local_header_offset: u64,
}

struct ZipReader {
    file: File,
    entries: Vec<ZipEntryInfo>,
}

impl ZipReader {
    fn open(path: &Path) -> Result<Self, ZipError> {
        let mut file = File::open(path)?;
        let file_len = file.metadata()?.len();
        let entries = zip_parse_central_directory(&mut file, file_len).map_err(|e| match e {
            ZipError::Io(inner) => ZipError::InvalidData(format!("corrupt zip archive: {inner}")),
            other => other,
        })?;
        Ok(Self { file, entries })
    }

    fn extract_to_file(&mut self, entry: &ZipEntryInfo, dest: &Path) -> Result<(), ZipError> {
        self.file.seek(SeekFrom::Start(entry.local_header_offset))?;
        let mut local_header = [0u8; 30];
        self.file.read_exact(&mut local_header)?;
        if local_header[0..4] != [0x50, 0x4B, 0x03, 0x04] {
            return Err(zip_invalid("invalid local file header signature"));
        }
        let name_len = u16_le(&local_header, 26) as u64;
        let extra_len = u16_le(&local_header, 28) as u64;
        let data_start = entry
            .local_header_offset
            .checked_add(30)
            .and_then(|v| v.checked_add(name_len))
            .and_then(|v| v.checked_add(extra_len))
            .ok_or_else(|| zip_invalid("local header offset overflow"))?;
        self.file.seek(SeekFrom::Start(data_start))?;

        let mut out = File::create(dest)?;
        match entry.method {
            0 => {
                let mut limited = (&mut self.file).take(entry.compressed_size);
                io::copy(&mut limited, &mut out)?;
            }
            8 => {
                let limited = (&mut self.file).take(entry.compressed_size);
                let buffered = BufReader::with_capacity(128 * 1024, limited);
                let mut reader = BitReader::new(buffered);
                inflate(&mut reader, &mut out)?;
            }
            method => {
                return Err(zip_invalid(format!(
                    "unsupported compression method: {method}"
                )));
            }
        }
        out.flush()?;
        Ok(())
    }
}

fn zip_parse_central_directory(
    file: &mut File,
    file_len: u64,
) -> Result<Vec<ZipEntryInfo>, ZipError> {
    if file_len < 22 {
        return Err(zip_invalid("zip archive too small"));
    }
    // End of central directory record：最多 22 + 65535（comment）字节，从末尾回找签名。
    let search_len = file_len.min(22 + 65_535) as usize;
    let start = file_len - search_len as u64;
    let mut tail = vec![0u8; search_len];
    file.seek(SeekFrom::Start(start))?;
    file.read_exact(&mut tail)?;

    let mut eocd_pos: Option<usize> = None;
    let mut i = tail.len() as i64 - 22;
    while i >= 0 {
        let p = i as usize;
        if tail[p..p + 4] == [0x50, 0x4B, 0x05, 0x06] {
            let comment_len = u16_le(&tail, p + 20) as usize;
            if p + 22 + comment_len == tail.len() {
                eocd_pos = Some(p);
                break;
            }
        }
        i -= 1;
    }
    let p = eocd_pos.ok_or_else(|| zip_invalid("end of central directory not found"))?;

    let mut total = u64::from(u16_le(&tail, p + 10));
    let mut cd_size = u64::from(u32_le(&tail, p + 12));
    let mut cd_offset = u64::from(u32_le(&tail, p + 16));

    if total == 0xFFFF || cd_size == 0xFFFF_FFFF || cd_offset == 0xFFFF_FFFF {
        // ZIP64：locator 位于 EOCD 记录正前方 20 字节，指向 ZIP64 EOCD 记录。
        let eocd_abs = start as usize + p;
        if eocd_abs < 20 {
            return Err(zip_invalid(
                "missing zip64 end of central directory locator",
            ));
        }
        let mut locator = [0u8; 20];
        file.seek(SeekFrom::Start((eocd_abs - 20) as u64))?;
        file.read_exact(&mut locator)?;
        if locator[0..4] != [0x50, 0x4B, 0x06, 0x07] {
            return Err(zip_invalid("invalid zip64 locator signature"));
        }
        let record_offset = u64_le(&locator, 8);
        let mut record = [0u8; 56];
        file.seek(SeekFrom::Start(record_offset))?;
        file.read_exact(&mut record)?;
        if record[0..4] != [0x50, 0x4B, 0x06, 0x06] {
            return Err(zip_invalid("invalid zip64 record signature"));
        }
        total = u64_le(&record, 32);
        cd_size = u64_le(&record, 40);
        cd_offset = u64_le(&record, 48);
    }
    let _ = cd_size;

    file.seek(SeekFrom::Start(cd_offset))?;
    let mut entries: Vec<ZipEntryInfo> = Vec::new();
    let mut remaining = total;
    while remaining > 0 {
        let mut header = [0u8; 46];
        file.read_exact(&mut header)?;
        if header[0..4] != [0x50, 0x4B, 0x01, 0x02] {
            return Err(zip_invalid("invalid central directory signature"));
        }
        let method = u16_le(&header, 10);
        let compressed_raw = u32_le(&header, 20);
        let uncompressed_raw = u32_le(&header, 24);
        let name_len = u16_le(&header, 28) as usize;
        let extra_len = u16_le(&header, 30) as usize;
        let comment_len = u16_le(&header, 32) as usize;
        let offset_raw = u32_le(&header, 42);

        let mut name_buf = vec![0u8; name_len];
        file.read_exact(&mut name_buf)?;
        let mut extra = vec![0u8; extra_len];
        file.read_exact(&mut extra)?;
        if comment_len > 0 {
            file.seek(SeekFrom::Current(comment_len as i64))?;
        }

        let mut compressed_size = u64::from(compressed_raw);
        let mut uncompressed_size = u64::from(uncompressed_raw);
        let mut local_header_offset = u64::from(offset_raw);
        if compressed_raw == u32::MAX || uncompressed_raw == u32::MAX || offset_raw == u32::MAX {
            // ZIP64 extra 字段（0x0001）：按 uncompressed/compressed/offset/disk 顺序
            // 仅为取值为 0xFFFFFFFF 的字段补齐 8 字节。
            let mut pos = 0usize;
            while pos + 4 <= extra.len() {
                let id = u16_le(&extra, pos);
                let size = u16_le(&extra, pos + 2) as usize;
                let data_start = pos + 4;
                let limit = (data_start + size).min(extra.len());
                if id == 0x0001 {
                    let mut cursor = data_start;
                    if uncompressed_raw == u32::MAX && cursor + 8 <= limit {
                        uncompressed_size = u64_le(&extra, cursor);
                        cursor += 8;
                    }
                    if compressed_raw == u32::MAX && cursor + 8 <= limit {
                        compressed_size = u64_le(&extra, cursor);
                        cursor += 8;
                    }
                    if offset_raw == u32::MAX && cursor + 8 <= limit {
                        local_header_offset = u64_le(&extra, cursor);
                    }
                }
                pos = data_start + size;
            }
        }

        entries.push(ZipEntryInfo {
            name: String::from_utf8_lossy(&name_buf).into_owned(),
            method,
            compressed_size,
            uncompressed_size,
            local_header_offset,
        });
        remaining -= 1;
    }
    Ok(entries)
}

fn u16_le(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

fn u32_le(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

fn u64_le(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
        bytes[offset + 4],
        bytes[offset + 5],
        bytes[offset + 6],
        bytes[offset + 7],
    ])
}

// ---------------------------------------------------------------------------
// Raw DEFLATE 解压（RFC 1951，流式写出，32KiB 滑动窗口）
// ---------------------------------------------------------------------------

struct BitReader<R: Read> {
    inner: R,
    bitbuf: u64,
    bitcnt: u32,
}

impl<R: Read> BitReader<R> {
    fn new(inner: R) -> Self {
        Self {
            inner,
            bitbuf: 0,
            bitcnt: 0,
        }
    }

    fn next_byte(&mut self) -> Result<u8, ZipError> {
        let mut buf = [0u8; 1];
        self.inner
            .read_exact(&mut buf)
            .map_err(|_| zip_invalid("unexpected end of deflate stream"))?;
        Ok(buf[0])
    }

    fn read_bit(&mut self) -> Result<u32, ZipError> {
        if self.bitcnt == 0 {
            self.bitbuf = u64::from(self.next_byte()?);
            self.bitcnt = 8;
        }
        let bit = (self.bitbuf & 1) as u32;
        self.bitbuf >>= 1;
        self.bitcnt -= 1;
        Ok(bit)
    }

    fn read_bits(&mut self, count: u32) -> Result<u32, ZipError> {
        let mut value = 0u32;
        for i in 0..count {
            value |= self.read_bit()? << i;
        }
        Ok(value)
    }

    fn align_to_byte(&mut self) {
        let drop = self.bitcnt % 8;
        self.bitbuf >>= drop;
        self.bitcnt -= drop;
    }

    fn read_aligned_byte(&mut self) -> Result<u8, ZipError> {
        if self.bitcnt >= 8 {
            let byte = (self.bitbuf & 0xFF) as u8;
            self.bitbuf >>= 8;
            self.bitcnt -= 8;
            Ok(byte)
        } else {
            self.next_byte()
        }
    }
}

struct Huffman {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl Huffman {
    fn build(lengths: &[u8]) -> Result<Self, ZipError> {
        let mut counts = [0u16; 16];
        for &len in lengths {
            if len > 15 {
                return Err(zip_invalid("invalid deflate code length"));
            }
            counts[len as usize] += 1;
        }
        counts[0] = 0;
        // 过订阅检测（与 zlib puff 一致）；不完整码放行，具体解码时校验。
        let mut left: i32 = 1;
        for len in 1..16 {
            left <<= 1;
            left -= i32::from(counts[len]);
            if left < 0 {
                return Err(zip_invalid("over-subscribed deflate code"));
            }
        }
        let symbol_count: usize = lengths.iter().filter(|&&l| l > 0).count();
        let mut symbols = vec![0u16; symbol_count];
        let mut offsets = [0usize; 16];
        for len in 1..16 {
            offsets[len] = offsets[len - 1] + usize::from(counts[len - 1]);
        }
        let mut next = offsets;
        for (symbol, &len) in lengths.iter().enumerate() {
            if len > 0 {
                symbols[next[len as usize]] = symbol as u16;
                next[len as usize] += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    fn decode<R: Read>(&self, reader: &mut BitReader<R>) -> Result<u16, ZipError> {
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index: i32 = 0;
        for len in 1..=15 {
            code |= reader.read_bit()? as i32;
            let count = i32::from(self.counts[len]);
            if code - first < count {
                let pos = (index + (code - first)) as usize;
                return self
                    .symbols
                    .get(pos)
                    .copied()
                    .ok_or_else(|| zip_invalid("invalid deflate huffman code"));
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(zip_invalid("invalid deflate huffman code"))
    }
}

const LENGTH_BASE: [u32; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LENGTH_EXTRA: [u32; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u32; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u32; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

struct Inflator<W: Write> {
    writer: W,
    window: Vec<u8>,
    window_pos: usize,
    total_out: u64,
    buffer: Vec<u8>,
}

impl<W: Write> Inflator<W> {
    fn new(writer: W) -> Self {
        Self {
            writer,
            window: vec![0u8; 32 * 1024],
            window_pos: 0,
            total_out: 0,
            buffer: Vec::with_capacity(128 * 1024),
        }
    }

    fn flush(&mut self) -> Result<(), ZipError> {
        self.writer.write_all(&self.buffer)?;
        self.buffer.clear();
        Ok(())
    }

    fn push_byte(&mut self, byte: u8) -> Result<(), ZipError> {
        self.window[self.window_pos] = byte;
        self.window_pos = (self.window_pos + 1) & 0x7FFF;
        self.total_out += 1;
        self.buffer.push(byte);
        if self.buffer.len() >= 128 * 1024 {
            self.flush()?;
        }
        Ok(())
    }

    fn copy_match(&mut self, distance: usize, length: usize) -> Result<(), ZipError> {
        if distance == 0 || distance as u64 > self.total_out || distance > 32 * 1024 {
            return Err(zip_invalid("invalid deflate back-reference distance"));
        }
        for _ in 0..length {
            let source = self.window_pos.wrapping_sub(distance) & 0x7FFF;
            let byte = self.window[source];
            self.push_byte(byte)?;
        }
        Ok(())
    }
}

fn inflate<R: Read, W: Write>(reader: &mut BitReader<R>, writer: &mut W) -> Result<(), ZipError> {
    let mut out = Inflator::new(writer);
    loop {
        let final_block = reader.read_bits(1)?;
        let block_type = reader.read_bits(2)?;
        match block_type {
            0 => inflate_stored_block(reader, &mut out)?,
            1 => {
                let (literal, distance) = fixed_huffman_tables()?;
                inflate_compressed_block(reader, &mut out, &literal, &distance)?;
            }
            2 => {
                let (literal, distance) = dynamic_huffman_tables(reader)?;
                inflate_compressed_block(reader, &mut out, &literal, &distance)?;
            }
            _ => return Err(zip_invalid("invalid deflate block type")),
        }
        if final_block == 1 {
            break;
        }
    }
    out.flush()
}

fn fixed_huffman_tables() -> Result<(Huffman, Huffman), ZipError> {
    let mut literal_lengths = [0u8; 288];
    for (i, len) in literal_lengths.iter_mut().enumerate() {
        *len = match i {
            0..=143 => 8,
            144..=255 => 9,
            256..=279 => 7,
            _ => 8,
        };
    }
    let distance_lengths = [5u8; 32];
    Ok((
        Huffman::build(&literal_lengths)?,
        Huffman::build(&distance_lengths)?,
    ))
}

fn dynamic_huffman_tables<R: Read>(
    reader: &mut BitReader<R>,
) -> Result<(Huffman, Huffman), ZipError> {
    let literal_count = reader.read_bits(5)? as usize + 257;
    let distance_count = reader.read_bits(5)? as usize + 1;
    let code_length_count = reader.read_bits(4)? as usize + 4;
    const ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];
    let mut code_lengths = [0u8; 19];
    for i in 0..code_length_count {
        code_lengths[ORDER[i]] = reader.read_bits(3)? as u8;
    }
    let code_huffman = Huffman::build(&code_lengths)?;

    let total = literal_count + distance_count;
    let mut lengths = vec![0u8; total];
    let mut index = 0usize;
    while index < total {
        let symbol = code_huffman.decode(reader)?;
        match symbol {
            0..=15 => {
                lengths[index] = symbol as u8;
                index += 1;
            }
            16 => {
                if index == 0 {
                    return Err(zip_invalid("repeat code with no previous length"));
                }
                let previous = lengths[index - 1];
                let repeat = 3 + reader.read_bits(2)? as usize;
                for _ in 0..repeat {
                    if index >= total {
                        return Err(zip_invalid("deflate code lengths overflow"));
                    }
                    lengths[index] = previous;
                    index += 1;
                }
            }
            17 => {
                let repeat = 3 + reader.read_bits(3)? as usize;
                for _ in 0..repeat {
                    if index >= total {
                        return Err(zip_invalid("deflate code lengths overflow"));
                    }
                    lengths[index] = 0;
                    index += 1;
                }
            }
            18 => {
                let repeat = 11 + reader.read_bits(7)? as usize;
                for _ in 0..repeat {
                    if index >= total {
                        return Err(zip_invalid("deflate code lengths overflow"));
                    }
                    lengths[index] = 0;
                    index += 1;
                }
            }
            _ => return Err(zip_invalid("invalid deflate code-length symbol")),
        }
    }

    Ok((
        Huffman::build(&lengths[..literal_count])?,
        Huffman::build(&lengths[literal_count..])?,
    ))
}

fn inflate_stored_block<R: Read, W: Write>(
    reader: &mut BitReader<R>,
    out: &mut Inflator<W>,
) -> Result<(), ZipError> {
    reader.align_to_byte();
    let len_lo = reader.read_aligned_byte()?;
    let len_hi = reader.read_aligned_byte()?;
    let length = u16::from_le_bytes([len_lo, len_hi]);
    let nlen_lo = reader.read_aligned_byte()?;
    let nlen_hi = reader.read_aligned_byte()?;
    let nlength = u16::from_le_bytes([nlen_lo, nlen_hi]);
    if length != !nlength {
        return Err(zip_invalid("stored deflate block length mismatch"));
    }
    for _ in 0..length {
        let byte = reader.read_aligned_byte()?;
        out.push_byte(byte)?;
    }
    Ok(())
}

fn inflate_compressed_block<R: Read, W: Write>(
    reader: &mut BitReader<R>,
    out: &mut Inflator<W>,
    literal: &Huffman,
    distance: &Huffman,
) -> Result<(), ZipError> {
    loop {
        let symbol = literal.decode(reader)?;
        match symbol {
            0..=255 => out.push_byte(symbol as u8)?,
            256 => return Ok(()),
            257..=285 => {
                let index = (symbol - 257) as usize;
                let length =
                    LENGTH_BASE[index] as usize + reader.read_bits(LENGTH_EXTRA[index])? as usize;
                let dist_symbol = distance.decode(reader)? as usize;
                if dist_symbol >= 30 {
                    return Err(zip_invalid("invalid deflate distance symbol"));
                }
                let dist = DIST_BASE[dist_symbol] as usize
                    + reader.read_bits(DIST_EXTRA[dist_symbol])? as usize;
                out.copy_match(dist, length)?;
            }
            _ => return Err(zip_invalid("invalid deflate literal/length symbol")),
        }
    }
}
