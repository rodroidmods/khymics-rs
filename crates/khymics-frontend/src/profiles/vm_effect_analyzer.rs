//! Port of `Khymics.Decompiler/Profiles/VmEffectAnalyzer.cs`。
//!
//! 在 libil2cpp 实现文件里找出对 VM 关键入口（分配、抛异常、类初始化等）的真实
//! 定义（带函数体的那次出现），把函数体连同目标名一起喂给关键词效应检测。
//!
//! NOTE(port): 本 crate 没有 `regex` 依赖，C# `Targets` 的 14 条正则
//! （`\bPrefix\s*\(`，`Array::New`/`String::New` 带可选后缀）在下面手写等价扫描：
//! 字面前缀必须在单词边界处出现，其后允许列出的可选后缀，再跟 `\s*(`。
//!
//! NOTE(port): C# `Analyze` 的 IO 异常（实现文件读失败）对应 `std::io::Result`。

use std::collections::BTreeSet;
use std::path::Path;

use super::cpp_text::CppText;
use super::effect_keyword_detector::EffectKeywordDetector;
use super::source_profile_json::SourceProfileJson;
use super::source_profile_models::VmImplementationProfile;

/// C# `Targets`：(目标全名, 字面前缀, 可选后缀)。后缀尝试顺序与正则交替一致。
const TARGETS: &[(&str, &str, &[&str])] = &[
    ("il2cpp::vm::Object::New", "Object::New", &[]),
    ("il2cpp::vm::Object::Box", "Object::Box", &[]),
    ("il2cpp::vm::Object::Unbox", "Object::Unbox", &[]),
    (
        "il2cpp::vm::Array::New",
        "Array::New",
        &["Specific", "Full"],
    ),
    ("il2cpp::vm::Exception::Raise", "Exception::Raise", &[]),
    ("il2cpp::vm::Class::Init", "Class::Init", &[]),
    ("il2cpp::vm::Runtime::Invoke", "Runtime::Invoke", &[]),
    ("il2cpp::vm::Runtime::ClassInit", "Runtime::ClassInit", &[]),
    ("il2cpp::vm::String::New", "String::New", &["Len", "Utf16"]),
    (
        "il2cpp::vm::MetadataCache::Initialize",
        "MetadataCache::Initialize",
        &[],
    ),
    (
        "il2cpp::vm::GlobalMetadata::Initialize",
        "GlobalMetadata::Initialize",
        &[],
    ),
    ("il2cpp::vm::Thread::Attach", "Thread::Attach", &[]),
    ("il2cpp::vm::Monitor::Enter", "Monitor::Enter", &[]),
    (
        "il2cpp::gc::GarbageCollector::SetWriteBarrier",
        "GarbageCollector::SetWriteBarrier",
        &[],
    ),
];

/// Mirrors `VmEffectAnalyzer`（C# public sealed class，无状态）。
#[derive(Clone, Copy, Default)]
pub struct VmEffectAnalyzer;

impl VmEffectAnalyzer {
    pub fn new() -> Self {
        Self
    }

    /// C# `Analyze(IEnumerable<string> implementationPaths, string sourceRoot)`。
    pub fn analyze(
        &self,
        implementation_paths: &[String],
        source_root: &Path,
    ) -> std::io::Result<Vec<VmImplementationProfile>> {
        let mut findings: Vec<VmImplementationProfile> = Vec::new();
        for path in implementation_paths
            .iter()
            .filter(|path| Path::new(path).is_file())
        {
            let clean = CppText::remove_comments(&std::fs::read_to_string(path)?);
            let relative = SourceProfileJson::relative(source_root, Path::new(path));
            for (target_name, prefix, suffixes) in TARGETS {
                let effects = find_effects(&clean, target_name, prefix, suffixes);
                if !effects.is_empty() {
                    findings.push(VmImplementationProfile {
                        name: (*target_name).to_owned(),
                        source_path: relative.clone(),
                        effects,
                    });
                }
            }
        }

        // GroupBy(Name\0SourcePath)：合并效应、去重、Ordinal 排序；
        // 最后按 Name、SourcePath Ordinal 排序。
        let mut merged: BTreeSet<(String, String, String)> = BTreeSet::new();
        for finding in &findings {
            for effect in &finding.effects {
                merged.insert((
                    finding.name.clone(),
                    finding.source_path.clone(),
                    effect.clone(),
                ));
            }
        }
        let mut by_key: Vec<(String, String, Vec<String>)> = Vec::new();
        for (name, source_path, effect) in merged {
            match by_key
                .last_mut()
                .filter(|last| last.0 == name && last.1 == source_path)
            {
                Some(last) => last.2.push(effect),
                None => by_key.push((name, source_path, vec![effect])),
            }
        }

        Ok(by_key
            .into_iter()
            .map(|(name, source_path, effects)| VmImplementationProfile {
                name,
                source_path,
                effects,
            })
            .collect())
    }
}

fn find_effects(source: &str, target_name: &str, prefix: &str, suffixes: &[&str]) -> Vec<String> {
    let bytes = source.as_bytes();
    let prefix_bytes = prefix.as_bytes();
    let mut snippets: Vec<String> = Vec::new();
    let mut index = 0usize;

    while index + prefix_bytes.len() <= bytes.len() {
        if &bytes[index..index + prefix_bytes.len()] != prefix_bytes
            || (index > 0 && is_word_byte(bytes[index - 1]))
        {
            index += 1;
            continue;
        }

        // (?:Specific|Full)?\s*\( —— 先尝试各后缀，都不合再试空后缀（正则回溯顺序）。
        let after_prefix = index + prefix_bytes.len();
        let mut paren: Option<usize> = None;
        for suffix in suffixes {
            if bytes[after_prefix..].starts_with(suffix.as_bytes()) {
                if let Some(found) = trailing_paren(bytes, after_prefix + suffix.len()) {
                    paren = Some(found);
                    break;
                }
            }
        }
        let paren = match paren.or_else(|| trailing_paren(bytes, after_prefix)) {
            Some(paren) => paren,
            None => {
                index += 1;
                continue;
            }
        };

        if let Some(close_parenthesis) = CppText::find_matching(source, paren, '(', ')')
            && let Some(open_brace) = find_body_open(bytes, close_parenthesis + 1)
            && let Some(close_brace) = CppText::find_matching(source, open_brace, '{', '}')
            && close_brace > open_brace
        {
            snippets.push(source[index..close_brace + 1].to_owned());
        }

        index = paren + 1;
    }

    if snippets.is_empty() {
        return Vec::new();
    }

    EffectKeywordDetector::detect(&format!("{} {}", target_name, snippets.join(" ")))
}

fn find_body_open(bytes: &[u8], start: usize) -> Option<usize> {
    let limit = bytes.len().min(start + 512);
    for index in start..limit {
        if bytes[index] == b';' {
            return None;
        }

        if bytes[index] == b'{' {
            return Some(index);
        }
    }

    None
}

/// `\s*` 之后指出 `(` 的位置（没有就返回 `None`）。
fn trailing_paren(bytes: &[u8], from: usize) -> Option<usize> {
    let mut cursor = from;
    while cursor < bytes.len() && is_space_byte(bytes[cursor]) {
        cursor += 1;
    }
    if cursor < bytes.len() && bytes[cursor] == b'(' {
        Some(cursor)
    } else {
        None
    }
}

fn is_word_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

fn is_space_byte(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_body_effects() {
        let source =
            "void* Object::New(Il2CppClass* klass) { void* result = CALLOC(1); return result; }\n";
        let effects = find_effects(source, "il2cpp::vm::Object::New", "Object::New", &[]);
        assert!(effects.iter().any(|effect| effect == "allocate"));
    }

    #[test]
    fn declaration_without_body_is_ignored() {
        let source = "void* Object::New(Il2CppClass* klass);\n";
        assert!(find_effects(source, "il2cpp::vm::Object::New", "Object::New", &[]).is_empty());
    }
}
