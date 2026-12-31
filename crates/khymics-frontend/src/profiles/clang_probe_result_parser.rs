//! Port of `Khymics.Decompiler/Profiles/ClangProbeResultParser.cs`（仅 `Parse`/`Attach`）。
//!
//! `ClangTypeLayout` 已并入 `source_profile_models`，直接复用该类型，不在此重定义。

use std::fmt;

use indexmap::IndexMap;

use super::source_profile_json::SourceProfileJson;
use super::source_profile_models::{ClangTypeLayout, SourceProfileBundle};

/// C# 的 `InvalidDataException`（探针输出非法）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ClangProbeResultError {
    InvalidData(String),
}

impl fmt::Display for ClangProbeResultError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidData(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for ClangProbeResultError {}

fn invalid_data(message: impl Into<String>) -> ClangProbeResultError {
    ClangProbeResultError::InvalidData(message.into())
}

/// Mirrors `ClangProbeResultParser`（C# 静态类）。
pub struct ClangProbeResultParser;

impl ClangProbeResultParser {
    /// C# `Parse(string output)`：逐行解析探针输出，重复 `type`/`field` 行、空输出、
    /// 有字段无 `sizeof` 均为 `InvalidDataException`。
    pub fn parse(output: &str) -> Result<IndexMap<String, ClangTypeLayout>, ClangProbeResultError> {
        let mut sizes: IndexMap<String, u64> = IndexMap::new();
        let mut fields: IndexMap<String, IndexMap<String, u64>> = IndexMap::new();

        for raw in output.split('\n') {
            let line = raw.trim_end_matches('\r');
            if line.is_empty() {
                continue;
            }

            let parts: Vec<&str> = line.split('\t').collect();
            if parts.len() == 3 && parts[0] == "type" {
                let name = required_identifier(parts[1], line)?;
                let size = required_number(parts[2], line)?;
                if sizes.contains_key(name) {
                    return Err(invalid_data(format!("探针重复输出 type {name}。")));
                }
                sizes.insert(name.to_owned(), size);
                fields.entry(name.to_owned()).or_default();
                continue;
            }

            if parts.len() == 4 && parts[0] == "field" {
                let owner = required_identifier(parts[1], line)?;
                let name = required_identifier(parts[2], line)?;
                let offset = required_number(parts[3], line)?;
                let owner_fields = fields.entry(owner.to_owned()).or_default();
                if owner_fields.contains_key(name) {
                    return Err(invalid_data(format!("探针重复输出 field {owner}.{name}。")));
                }
                owner_fields.insert(name.to_owned(), offset);
                continue;
            }

            return Err(invalid_data(format!("无法解析 Clang 探针输出：{line}")));
        }

        if sizes.is_empty() {
            return Err(invalid_data("Clang 探针输出不含任何 type 行。"));
        }

        for owner in fields.keys() {
            if !sizes.contains_key(owner) {
                return Err(invalid_data(format!(
                    "Clang 探针输出了 {owner} 字段，但没有对应 sizeof。"
                )));
            }
        }

        let mut layouts: IndexMap<String, ClangTypeLayout> = IndexMap::new();
        for (name, size) in sizes {
            let owner_fields = fields.swap_remove(&name).unwrap_or_default();
            layouts.insert(
                name,
                ClangTypeLayout {
                    size,
                    fields: owner_fields,
                },
            );
        }
        Ok(layouts)
    }

    /// C# `Attach(profile, probeOutput)`：把探针布局装进画像、清空内容哈希后重算。
    pub fn attach(
        profile: &SourceProfileBundle,
        probe_output: &str,
    ) -> Result<SourceProfileBundle, ClangProbeResultError> {
        let layouts = Self::parse(probe_output)?;
        let updated = SourceProfileBundle {
            compiled_layouts: layouts,
            content_hash: String::new(),
            ..profile.clone()
        };
        Ok(SourceProfileJson::with_content_hash(&updated))
    }
}

fn required_identifier<'a>(value: &'a str, line: &str) -> Result<&'a str, ClangProbeResultError> {
    let valid = !value.is_empty()
        && (value.as_bytes()[0].is_ascii_alphabetic() || value.as_bytes()[0] == b'_')
        && value
            .bytes()
            .all(|character| character.is_ascii_alphanumeric() || character == b'_');
    if !valid {
        return Err(invalid_data(format!("探针标识符非法：{line}")));
    }
    Ok(value)
}

fn required_number(value: &str, line: &str) -> Result<u64, ClangProbeResultError> {
    value
        .parse::<u64>()
        .map_err(|_| invalid_data(format!("探针数值非法：{line}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_bundle() -> SourceProfileBundle {
        SourceProfileJson::deserialize::<SourceProfileBundle>(
            r#"{"schema":"il2cpp-source-profile/1","unity_version":"2022.3.62","metadata_version":29,"source_hash":"","layout":{"header_paths":[],"structs":[]},"metadata":{"version_source_path":"","header_name":"","header_path":"","header_fields":[],"sections":[]},"registration":{"header_paths":[],"structs":[]},"helper":{"codegen_epoch":"","header_paths":[],"helpers":[],"vm_implementations":[]},"changes":{"previous_unity_version":null,"next_unity_version":null,"introduced":[],"removed":[]},"content_hash":""}"#,
        )
        .expect("sample bundle parses")
    }

    #[test]
    fn parses_type_and_field_lines() {
        let output = "type\tIl2CppObject\t16\nfield\tIl2CppObject\tklass\t0\nfield\tIl2CppObject\tmonitor\t8\n";
        let layouts = ClangProbeResultParser::parse(output).expect("parse ok");
        let object = layouts.get("Il2CppObject").expect("Il2CppObject present");
        assert_eq!(object.size, 16);
        assert_eq!(object.fields.get("klass"), Some(&0));
        assert_eq!(object.fields.get("monitor"), Some(&8));
    }

    #[test]
    fn attach_recomputes_content_hash() {
        let bundle = sample_bundle();
        let attached = ClangProbeResultParser::attach(
            &bundle,
            "type\tIl2CppObject\t16\nfield\tIl2CppObject\tmonitor\t8\n",
        )
        .expect("attach ok");
        assert!(attached.compiled_layouts.contains_key("Il2CppObject"));
        assert!(!attached.content_hash.is_empty());
        assert_eq!(
            SourceProfileJson::with_content_hash(&attached).content_hash,
            attached.content_hash
        );
    }

    #[test]
    fn rejects_output_without_type_lines() {
        assert!(ClangProbeResultParser::parse("").is_err());
        assert!(ClangProbeResultParser::parse("junk\n").is_err());
        assert!(
            ClangProbeResultParser::parse("type\tIl2CppObject\t16\ntype\tIl2CppObject\t16\n")
                .is_err()
        );
        assert!(ClangProbeResultParser::parse("field\tFoo\tbar\t0\n").is_err());
    }
}
