//! Port of `Khymics.Decompiler/Profiles/SourceFileInventory.cs`.
//!
//! 一个 libil2cpp 源码叶子里，画像采集要读的那些头文件与实现文件的清单，以及
//! codegen 文件的 epoch 判定。路径按 C# 原样用字符串持有。

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

#[derive(Debug, thiserror::Error)]
pub enum SourceFileInventoryError {
    /// C# `FirstContaining` 抛 `FileNotFoundException($"未找到包含 {marker} 的源码头文件。")`。
    #[error("未找到包含 {0} 的源码头文件。")]
    MarkerNotFound(String),
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

/// Mirrors the C# `record SourceFileInventory`（`internal sealed`；Rust 侧同 crate 可见即可，
/// 这里保持 `pub` 供并行移植的 generator 等模块使用）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceFileInventory {
    pub metadata_header: String,
    pub layout_headers: Vec<String>,
    pub registration_header: String,
    pub codegen_headers: Vec<String>,
    pub codegen_implementations: Vec<String>,
    pub vm_implementations: Vec<String>,
    pub codegen_epoch: String,
}

impl SourceFileInventory {
    /// C# `EvidenceFiles`：LayoutHeaders + MetadataHeader + RegistrationHeader +
    /// CodegenHeaders + CodegenImplementations + VmImplementations，序去重。
    pub fn evidence_files(&self) -> Vec<String> {
        let mut seen: BTreeSet<String> = BTreeSet::new();
        let mut out: Vec<String> = Vec::new();
        let mut push = |path: &str| {
            if seen.insert(path.to_owned()) {
                out.push(path.to_owned());
            }
        };
        for path in &self.layout_headers {
            push(path);
        }
        push(&self.metadata_header);
        push(&self.registration_header);
        for path in &self.codegen_headers {
            push(path);
        }
        for path in &self.codegen_implementations {
            push(path);
        }
        for path in &self.vm_implementations {
            push(path);
        }
        out
    }

    /// C# `Discover(string leaf)`。
    pub fn discover(leaf: &Path) -> Result<Self, SourceFileInventoryError> {
        let metadata_header = first_containing(
            leaf,
            "Il2CppGlobalMetadataHeader",
            &[
                "vm/GlobalMetadataFileInternals.h",
                "il2cpp-metadata.h",
                "metadata/il2cpp-metadata.h",
                "metadata.h",
            ],
        )?;

        let registration_header = first_containing(
            leaf,
            "Il2CppCodeRegistration",
            &[
                "il2cpp-class-internals.h",
                "class-internals.h",
                "il2cpp-runtime-metadata.h",
                "metadata.h",
            ],
        )?;

        let layout_headers = existing(
            leaf,
            &[
                "il2cpp-object-internals.h",
                "object-internals.h",
                "il2cpp-class-internals.h",
                "class-internals.h",
                "Il2CppDefaults.h",
                "il2cpp-runtime-metadata.h",
                "il2cpp-metadata.h",
                "metadata.h",
                "vm/GlobalMetadataFileInternals.h",
            ],
        );

        let codegen_directory = leaf.join("codegen");
        let codegen_headers = if codegen_directory.is_dir() {
            enumerate_codegen_files(&codegen_directory, ".h")?
        } else {
            Vec::new()
        };
        let codegen_implementations = if codegen_directory.is_dir() {
            enumerate_codegen_files(&codegen_directory, ".cpp")?
        } else {
            Vec::new()
        };

        let vm_implementations = existing(
            leaf,
            &[
                "vm/Object.cpp",
                "vm/Array.cpp",
                "vm/Exception.cpp",
                "vm/Class.cpp",
                "vm/Runtime.cpp",
                "vm/String.cpp",
                "vm/MetadataCache.cpp",
                "vm/GlobalMetadata.cpp",
                "vm/Thread.cpp",
                "vm/Monitor.cpp",
                "metadata/GenericMetadata.cpp",
                "gc/GarbageCollector.cpp",
            ],
        );

        let codegen_epoch = detect_epoch(&codegen_headers, &codegen_implementations)?;
        Ok(Self {
            metadata_header,
            layout_headers,
            registration_header,
            codegen_headers,
            codegen_implementations,
            vm_implementations,
            codegen_epoch,
        })
    }
}

fn file_name(path: &str) -> String {
    Path::new(path)
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default()
}

fn detect_epoch(
    headers: &[String],
    implementations: &[String],
) -> Result<String, SourceFileInventoryError> {
    if headers.is_empty() {
        return Ok("missing".to_owned());
    }

    let names: BTreeSet<String> = headers
        .iter()
        .map(|path| file_name(path).to_lowercase())
        .collect();
    if names.contains("il2cpp-codegen-common-big.h")
        || names.contains("il2cpp-codegen-common-small.h")
    {
        return Ok("size-specialized".to_owned());
    }

    if names.contains("il2cpp-codegen-il2cpp.h") || names.contains("il2cpp-codegen-mono.h") {
        return Ok("backend-split".to_owned());
    }

    // Unity 2023.2–6000.6 保留了 `il2cpp-codegen.h` 中的 `inline void il2cpp_codegen_register`，
    // 但已统一为带 `il2cpp-codegen.cpp` 的运行时架构，必须先于 legacy-inline 判定。
    if implementations
        .iter()
        .any(|path| file_name(path).eq_ignore_ascii_case("il2cpp-codegen.cpp"))
    {
        return Ok("unified-runtime".to_owned());
    }

    if let Some(main) = headers
        .iter()
        .find(|path| file_name(path).eq_ignore_ascii_case("il2cpp-codegen.h"))
    {
        if std::fs::read_to_string(main)?.contains("inline void il2cpp_codegen_register") {
            return Ok("legacy-inline".to_owned());
        }
    }

    Ok("declaration-only".to_owned())
}

fn first_containing(
    root: &Path,
    marker: &str,
    relative_paths: &[&str],
) -> Result<String, SourceFileInventoryError> {
    for path in existing(root, relative_paths) {
        if std::fs::read_to_string(&path)?.contains(marker) {
            return Ok(path);
        }
    }
    Err(SourceFileInventoryError::MarkerNotFound(marker.to_owned()))
}

fn existing(root: &Path, relative_paths: &[&str]) -> Vec<String> {
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut out: Vec<String> = Vec::new();
    for relative in relative_paths {
        let combined: PathBuf = root.join(relative.replace('/', std::path::MAIN_SEPARATOR_STR));
        if combined.is_file() {
            let text = combined.to_string_lossy().into_owned();
            if seen.insert(text.clone()) {
                out.push(text);
            }
        }
    }
    out.sort();
    out
}

fn enumerate_codegen_files(
    directory: &Path,
    extension: &str,
) -> Result<Vec<String>, SourceFileInventoryError> {
    let mut out: Vec<String> = Vec::new();
    for entry in std::fs::read_dir(directory)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let name = path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        if path
            .extension()
            .map(|ext| ext.to_string_lossy().into_owned())
            == Some(extension[1..].to_owned())
            && name.to_lowercase().contains("codegen")
        {
            out.push(path.to_string_lossy().into_owned());
        }
    }
    out.sort();
    Ok(out)
}
