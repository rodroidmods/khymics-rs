//! Port of `Khymics.Decompiler/Profiles/ClangProbeGenerator.cs`。
//!
//! NOTE(port) — Clang 子进程执行缝：C# 本身不执行编译，只生成探针源码与
//! [`ClangProbeCommand`] 并交给调用方执行。本移植照样只生成工件；真正写入源码、
//! 以命令在工作目录拉起编译器并收集 stdout 的执行器走 [`ClangProbeRunner`] 缝
//! （本文件只定义缝，不提供实现，接线波次按其签名实现生产执行器）。
//! 命令构造、源码生成、结构体/字段筛选等可移植逻辑全部按 C# 逐行移植。

use std::collections::BTreeSet;
use std::fmt;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::source_profile_models::{CppStructProfile, SourceProfileBundle, schemas};

/// C# `ClangProbeCommand` 记录。
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ClangProbeCommand {
    pub schema: String,
    pub compiler: String,
    pub working_directory: PathBuf,
    pub source_path: PathBuf,
    pub output_path: PathBuf,
    pub arguments: Vec<String>,
}

/// C# `ClangProbeArtifact` 记录：探针源码全文 + 编译命令。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClangProbeArtifact {
    pub source: String,
    pub command: ClangProbeCommand,
}

/// NOTE(port) 执行缝（见模块头）：生产实现须把 `artifact.source` 写入
/// `command.source_path`，在 `command.working_directory` 下以 `command.compiler`
/// 与 `command.arguments` 启动编译器，并返回其标准输出（探针可执行程序的输出）。
pub trait ClangProbeRunner {
    fn run(&self, command: &ClangProbeCommand) -> Result<String, ClangProbeRunError>;
}

/// NOTE(port) 执行缝的错误面：子进程启动失败 / 非零退出。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ClangProbeRunError {
    Spawn(String),
    NonZeroExit { code: Option<i32>, stderr: String },
}

impl fmt::Display for ClangProbeRunError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Spawn(message) => f.write_str(message),
            Self::NonZeroExit { code, stderr } => {
                write!(f, "clang 探针编译失败（exit={code:?}）：{stderr}")
            }
        }
    }
}

impl std::error::Error for ClangProbeRunError {}

/// Mirrors `ClangProbeGenerator`。
pub struct ClangProbeGenerator;

impl ClangProbeGenerator {
    /// C# `Generate(profile, leafDirectory, sourcePath, outputPath, compiler = "clang++")`
    /// 的默认编译器形态。
    pub fn generate_default(
        &self,
        profile: &SourceProfileBundle,
        leaf_directory: &Path,
        source_path: &Path,
        output_path: &Path,
    ) -> ClangProbeArtifact {
        self.generate(profile, leaf_directory, source_path, output_path, "clang++")
    }

    /// C# `Generate`：三个路径先取绝对路径，工作目录为源码叶子目录。
    pub fn generate(
        &self,
        profile: &SourceProfileBundle,
        leaf_directory: &Path,
        source_path: &Path,
        output_path: &Path,
        compiler: &str,
    ) -> ClangProbeArtifact {
        let leaf = absolute(leaf_directory);
        let probe_source = absolute(source_path);
        let probe_output = absolute(output_path);
        let source = build_source(profile, &leaf);
        let command = ClangProbeCommand {
            schema: schemas::PROBE_COMMAND.to_owned(),
            compiler: compiler.to_owned(),
            working_directory: leaf.clone(),
            source_path: probe_source.clone(),
            output_path: probe_output.clone(),
            arguments: vec![
                "-std=c++17".to_owned(),
                "-Wno-invalid-offsetof".to_owned(),
                "-I".to_owned(),
                leaf.to_string_lossy().into_owned(),
                probe_source.to_string_lossy().into_owned(),
                "-o".to_owned(),
                probe_output.to_string_lossy().into_owned(),
            ],
        };
        ClangProbeArtifact { source, command }
    }
}

fn absolute(path: &Path) -> PathBuf {
    std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf())
}

/// C# `BuildSource`。
fn build_source(profile: &SourceProfileBundle, leaf_directory: &Path) -> String {
    let mut builder = String::new();
    builder.push_str("#include <cstddef>\n");
    builder.push_str("#include <cstdio>\n");
    if leaf_directory.join("il2cpp-config.h").is_file() {
        builder.push_str("#include \"il2cpp-config.h\"\n");
    }

    let headers: Vec<String> = {
        let mut seen: BTreeSet<String> = BTreeSet::new();
        let mut all: Vec<String> = Vec::new();
        for header in profile
            .layout
            .header_paths
            .iter()
            .chain(profile.registration.header_paths.iter())
            .chain(std::iter::once(&profile.metadata.header_path))
        {
            if seen.insert(header.clone()) {
                all.push(header.clone());
            }
        }
        all.sort();
        all
    };
    for header in &headers {
        builder.push_str("#include \"");
        builder.push_str(&header.replace('\\', "/"));
        builder.push_str("\"\n");
    }

    builder.push('\n');
    builder.push_str("int main()\n");
    builder.push_str("{\n");

    for item in probe_structs(profile) {
        builder.push_str("    std::printf(\"type\\t");
        builder.push_str(&item.name);
        builder.push_str("\\t%zu\\n\", sizeof(");
        builder.push_str(&item.name);
        builder.push_str("));\n");

        for field in item.fields.iter().filter(|field| can_probe_field(field)) {
            builder.push_str("    std::printf(\"field\\t");
            builder.push_str(&item.name);
            builder.push('\t');
            builder.push_str(&field.name);
            builder.push_str("\\t%zu\\n\", offsetof(");
            builder.push_str(&item.name);
            builder.push_str(", ");
            builder.push_str(&field.name);
            builder.push_str("));\n");
        }
    }

    builder.push_str("    return 0;\n");
    builder.push_str("}\n");
    builder
}

/// C# `ProbeStructs`：元数据头结构体与画像里的结构混合、按名分组，
/// 每组取字段最多（同数按 `source_path` 序）的一个，最后按名排序。
fn probe_structs(profile: &SourceProfileBundle) -> Vec<CppStructProfile> {
    let metadata_header = CppStructProfile {
        name: profile.metadata.header_name.clone(),
        source_path: profile.metadata.header_path.clone(),
        fields: profile.metadata.header_fields.clone(),
        base_type: None,
    };

    let mut grouped: Vec<Vec<&CppStructProfile>> = Vec::new();
    let mut group_index: Vec<String> = Vec::new();
    fn push<'x>(
        item: &'x CppStructProfile,
        grouped: &mut Vec<Vec<&'x CppStructProfile>>,
        group_index: &mut Vec<String>,
    ) {
        if let Some(index) = group_index.iter().position(|name| name == &item.name) {
            grouped[index].push(item);
        } else {
            group_index.push(item.name.clone());
            grouped.push(vec![item]);
        }
    }
    for item in profile
        .layout
        .structs
        .iter()
        .chain(profile.registration.structs.iter())
        .chain(std::iter::once(&metadata_header))
        .filter(|item| is_identifier(&item.name))
    {
        push(item, &mut grouped, &mut group_index);
    }

    let mut picked: Vec<CppStructProfile> = Vec::new();
    for group in grouped {
        let mut best: Option<&CppStructProfile> = None;
        for item in group {
            best = Some(match best {
                None => item,
                Some(current) => {
                    if item.fields.len() > current.fields.len()
                        || (item.fields.len() == current.fields.len()
                            && item.source_path < current.source_path)
                    {
                        item
                    } else {
                        current
                    }
                }
            });
        }
        if let Some(best) = best {
            picked.push(best.clone());
        }
    }
    picked.sort_by(|left, right| left.name.cmp(&right.name));
    picked
}

/// C# `CanProbeField`：位域不能 `offsetof`，非标识符字段名也探不了。
fn can_probe_field(field: &super::source_profile_models::CppFieldProfile) -> bool {
    field.bit_width.is_none() && is_identifier(&field.name)
}

/// C# 正则 `^[A-Za-z_]\w*$`（`CultureInvariant`；C++ 标识符实际均为 ASCII）。
fn is_identifier(value: &str) -> bool {
    let mut bytes = value.bytes();
    match bytes.next() {
        Some(first) if first.is_ascii_alphabetic() || first == b'_' => {}
        _ => return false,
    }
    bytes.all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profiles::source_profile_models::{
        CppFieldProfile, CppStructProfile as StructProfile, LayoutProfile, MetadataProfile,
        RegistrationProfile,
    };

    fn profile() -> SourceProfileBundle {
        let field = |name: &str, bit_width: Option<i32>| CppFieldProfile {
            ordinal: 0,
            name: name.to_owned(),
            r#type: "void*".to_owned(),
            declaration: name.to_owned(),
            array_extent: None,
            bit_width,
            union_group: None,
            nested_fields: None,
        };
        SourceProfileBundle {
            schema: schemas::BUNDLE.to_owned(),
            unity_version: "2022.3.62".to_owned(),
            metadata_version: 29,
            source_hash: String::new(),
            layout: LayoutProfile {
                header_paths: vec!["il2cpp-object-internals.h".to_owned()],
                structs: vec![StructProfile {
                    name: "Il2CppObject".to_owned(),
                    source_path: "il2cpp-object-internals.h".to_owned(),
                    fields: vec![field("klass", None), field("bits", Some(3))],
                    base_type: None,
                }],
            },
            metadata: MetadataProfile {
                version_source_path: String::new(),
                header_name: "Il2CppGlobalMetadataHeader".to_owned(),
                header_path: "metadata.h".to_owned(),
                header_fields: vec![field("version", None)],
                sections: Vec::new(),
            },
            registration: RegistrationProfile {
                header_paths: Vec::new(),
                structs: Vec::new(),
            },
            helper: super::super::source_profile_models::HelperProfile {
                codegen_epoch: String::new(),
                header_paths: Vec::new(),
                helpers: Vec::new(),
                vm_implementations: Vec::new(),
            },
            changes: super::super::source_profile_models::AdjacentChangeProfile {
                previous_unity_version: None,
                next_unity_version: None,
                introduced: Vec::new(),
                removed: Vec::new(),
            },
            content_hash: String::new(),
            compiled_layouts: Default::default(),
        }
    }

    #[test]
    fn generates_probe_source_and_command() {
        let dir = std::env::temp_dir();
        let artifact = ClangProbeGenerator.generate_default(
            &profile(),
            &dir,
            &dir.join("probe.cpp"),
            &dir.join("probe.out"),
        );
        assert!(artifact.source.contains("#include <cstddef>"));
        assert!(
            artifact
                .source
                .contains("#include \"il2cpp-object-internals.h\"")
        );
        assert!(artifact.source.contains("sizeof(Il2CppObject)"));
        assert!(artifact.source.contains("offsetof(Il2CppObject, klass)"));
        assert!(!artifact.source.contains("offsetof(Il2CppObject, bits)"));
        assert_eq!(artifact.command.schema, schemas::PROBE_COMMAND);
        assert_eq!(artifact.command.compiler, "clang++");
        assert_eq!(artifact.command.arguments[0], "-std=c++17");
    }
}
