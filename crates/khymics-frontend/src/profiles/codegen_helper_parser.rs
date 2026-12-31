//! Port of `Khymics.Decompiler/Profiles/CodegenHelperParser.cs`。
//!
//! 从 codegen 头文件里找出 helper 函数声明与 helper 宏定义，记录签名、
//! 是否 inline / noreturn、有没有函数体、在哪些实现文件里出现、以及关键词效应。
//!
//! NOTE(port): 本 crate 没有 `regex` 依赖，C# 的 `HelperName` / `Macro` /
//! `HasInline` / `HasNoReturn` 及 `\b{name}\s*\(` 检查在下面手写等价扫描
//! （交替分支的尝试顺序与正则一致：长字面量在前，`il2cpp_codegen_` /
//! `Il2CppCodeGen` 前缀后跟 `[A-Za-z0-9_]+`）。
//!
//! NOTE(port): C# `Parse` 里实现文件用 `ToDictionary(path, File.ReadAllText)`
//! 收（重复路径键会抛错）；这里重复路径后写者覆盖先写者——清单来自去重后的
//! 库存，正常输入不会重复。IO 失败对应 `std::io::Result`（C# 抛错）。

use std::collections::HashMap;
use std::path::Path;

use super::cpp_text::CppText;
use super::effect_keyword_detector::EffectKeywordDetector;
use super::source_profile_json::SourceProfileJson;
use super::source_profile_models::CodegenHelperProfile;

/// `HelperNamePattern` 的交替分支（顺序即正则顺序）。
enum HelperAlt {
    /// `il2cpp_codegen_[A-Za-z0-9_]+` / `Il2CppCodeGen[A-Za-z0-9_]+`。
    Prefix(&'static str),
    Literal(&'static str),
}

const HELPER_ALTS: &[HelperAlt] = &[
    HelperAlt::Prefix("il2cpp_codegen_"),
    HelperAlt::Prefix("Il2CppCodeGen"),
    HelperAlt::Literal("BoxNullable"),
    HelperAlt::Literal("UnBoxNullable"),
    HelperAlt::Literal("Box"),
    HelperAlt::Literal("UnBox"),
    HelperAlt::Literal("IsInstClass"),
    HelperAlt::Literal("IsInstSealed"),
    HelperAlt::Literal("IsInst"),
    HelperAlt::Literal("CastclassClass"),
    HelperAlt::Literal("CastclassSealed"),
    HelperAlt::Literal("Castclass"),
    HelperAlt::Literal("SZArrayNew"),
    HelperAlt::Literal("GenArrayNew"),
    HelperAlt::Literal("ArrayElementTypeCheck"),
    HelperAlt::Literal("GetVirtualMethodInfo"),
    HelperAlt::Literal("GetInterfaceMethodInfo"),
];

struct MacroMatch {
    name: String,
    has_parameters: bool,
    body: String,
}

/// Mirrors `CodegenHelperParser`（C# public sealed class，无状态）。
#[derive(Clone, Copy, Default)]
pub struct CodegenHelperParser;

impl CodegenHelperParser {
    pub fn new() -> Self {
        Self
    }

    /// C# `Parse(IEnumerable<string> headerPaths, IEnumerable<string> implementationPaths, string sourceRoot)`。
    pub fn parse(
        &self,
        header_paths: &[String],
        implementation_paths: &[String],
        source_root: &Path,
    ) -> std::io::Result<Vec<CodegenHelperProfile>> {
        let mut implementations: HashMap<String, String> = HashMap::new();
        for path in implementation_paths
            .iter()
            .filter(|path| Path::new(path).is_file())
        {
            implementations.insert(path.clone(), std::fs::read_to_string(path)?);
        }

        let mut result: Vec<CodegenHelperProfile> = Vec::new();
        for header_path in header_paths.iter().filter(|path| Path::new(path).is_file()) {
            let source_path = SourceProfileJson::relative(source_root, Path::new(header_path));
            let source = std::fs::read_to_string(header_path)?;
            result.extend(parse_functions(
                &source,
                &source_path,
                &implementations,
                source_root,
            ));
            result.extend(parse_macros(&source, &source_path));
        }

        // GroupBy(Identity).Select(First)，再按 Name/Kind/Declaration/SourcePath Ordinal 排序。
        let mut seen = std::collections::HashSet::new();
        result.retain(|item| {
            seen.insert(format!(
                "{}\u{0}{}\u{0}{}\u{0}{}",
                item.name, item.kind, item.declaration, item.source_path
            ))
        });
        result.sort_by(|left, right| {
            left.name
                .cmp(&right.name)
                .then_with(|| left.kind.cmp(&right.kind))
                .then_with(|| left.declaration.cmp(&right.declaration))
                .then_with(|| left.source_path.cmp(&right.source_path))
        });
        Ok(result)
    }
}

fn parse_functions(
    source: &str,
    source_path: &str,
    implementations: &HashMap<String, String>,
    source_root: &Path,
) -> Vec<CodegenHelperProfile> {
    let clean = CppText::remove_comments(source);
    let bytes = clean.as_bytes();
    let mut profiles = Vec::new();

    for (name_start, name_end) in find_helper_matches(bytes) {
        let name = &clean[name_start..name_end];
        let Some(open_relative) = clean[name_start..].find('(') else {
            continue;
        };
        let open = name_start + open_relative;
        let Some(close) = CppText::find_matching(&clean, open, '(', ')') else {
            continue;
        };

        let start = find_declaration_start(bytes, name_start);
        let prefix = SourceProfileJson::normalize_space(&clean[start..name_start]);
        if !looks_like_declaration(&prefix) {
            continue;
        }

        let Some(terminator) = find_terminator(bytes, close + 1) else {
            continue;
        };

        let declaration = SourceProfileJson::normalize_space(&clean[start..terminator + 1]);
        let has_body = bytes[terminator] == b'{';
        let mut origins: Vec<String> = implementations
            .iter()
            .filter(|(_, text)| contains_helper_call(text, name))
            .map(|(path, _)| SourceProfileJson::relative(source_root, Path::new(path)))
            .collect();
        if has_body {
            origins.push(source_path.to_owned());
        }

        origins.sort();
        origins.dedup();
        let flags = declaration.clone();
        profiles.push(CodegenHelperProfile {
            name: name.to_owned(),
            kind: "declaration".to_owned(),
            declaration,
            source_path: source_path.to_owned(),
            is_inline: has_inline(&flags),
            is_no_return: has_no_return(&flags),
            has_body,
            implementation_paths: origins.clone(),
            effects: EffectKeywordDetector::detect(&format!("{} {}", flags, origins.join(" "))),
        });
    }

    profiles
}

fn parse_macros(source: &str, source_path: &str) -> Vec<CodegenHelperProfile> {
    let mut profiles = Vec::new();
    for logical_line in logical_lines(source) {
        let Some(found) = parse_macro_line(&logical_line) else {
            continue;
        };
        if !is_helper_macro(&found) {
            continue;
        }

        let declaration = SourceProfileJson::normalize_space(&logical_line);
        profiles.push(CodegenHelperProfile {
            name: found.name,
            kind: "macro".to_owned(),
            declaration: declaration.clone(),
            source_path: source_path.to_owned(),
            is_inline: contains_ignore_case(&declaration, "inline"),
            is_no_return: has_no_return(&declaration),
            has_body: true,
            implementation_paths: vec![source_path.to_owned()],
            effects: EffectKeywordDetector::detect(&declaration),
        });
    }
    profiles
}

fn logical_lines(source: &str) -> Vec<String> {
    let mut lines = Vec::new();
    let mut current = String::new();
    let normalized = source.replace("\r\n", "\n");
    for line in normalized.split('\n') {
        let trimmed_end = line.trim_end();
        current.push_str(trimmed_end);
        if trimmed_end.ends_with('\\') {
            current.pop();
            current.push(' ');
            continue;
        }

        lines.push(std::mem::take(&mut current));
    }

    if !current.is_empty() {
        lines.push(current);
    }
    lines
}

/// `Macro` 正则：`^\s*#\s*define\s+(?<name>[A-Za-z_]\w*)(?<parameters>\([^)]*\))?\s*(?<body>.*)$`
/// （作用在单条逻辑行上，`^`/`$` 即行首行尾）。
fn parse_macro_line(line: &str) -> Option<MacroMatch> {
    let bytes = line.as_bytes();
    let mut cursor = skip_spaces(bytes, 0);
    if cursor >= bytes.len() || bytes[cursor] != b'#' {
        return None;
    }
    cursor += 1;
    cursor = skip_spaces(bytes, cursor);
    if !bytes[cursor..].starts_with(b"define") {
        return None;
    }
    cursor += "define".len();
    if cursor >= bytes.len() || !is_space_byte(bytes[cursor]) {
        return None;
    }
    cursor = skip_spaces(bytes, cursor);
    if cursor >= bytes.len() || !is_ident_start(bytes[cursor]) {
        return None;
    }
    let name_start = cursor;
    cursor += 1;
    while cursor < bytes.len() && is_word_byte(bytes[cursor]) {
        cursor += 1;
    }
    let name = line[name_start..cursor].to_owned();

    // (?<parameters>\([^)]*\))?
    let mut has_parameters = false;
    if cursor < bytes.len() && bytes[cursor] == b'(' {
        let mut probe = cursor + 1;
        while probe < bytes.len() && bytes[probe] != b')' {
            probe += 1;
        }
        if probe < bytes.len() {
            has_parameters = true;
            cursor = probe + 1;
        }
    }

    cursor = skip_spaces(bytes, cursor);
    let body = line[cursor..].to_owned();
    Some(MacroMatch {
        name,
        has_parameters,
        body,
    })
}

fn is_helper_macro(found: &MacroMatch) -> bool {
    if !found.has_parameters {
        return false;
    }

    name_matches_helper_pattern(&found.name)
        || contains_ignore_case(&found.name, "CODEGEN")
        || found.body.contains("il2cpp_codegen_")
        || found.body.contains("WriteBarrier")
        || found.body.contains("Exception::Raise")
        || found.body.contains("Class::Init")
}

/// `Regex.IsMatch(name, HelperNamePattern)`（未锚定，任意位置命中交替分支即可；
/// 前缀分支要求其后至少一个 `[A-Za-z0-9_]`）。
fn name_matches_helper_pattern(name: &str) -> bool {
    let bytes = name.as_bytes();
    for start in 0..bytes.len() {
        for alt in HELPER_ALTS {
            match alt {
                HelperAlt::Literal(literal) => {
                    if bytes[start..].starts_with(literal.as_bytes()) {
                        return true;
                    }
                }
                HelperAlt::Prefix(prefix) => {
                    if bytes[start..].starts_with(prefix.as_bytes()) {
                        let after = start + prefix.len();
                        if after < bytes.len()
                            && (bytes[after].is_ascii_alphanumeric() || bytes[after] == b'_')
                        {
                            return true;
                        }
                    }
                }
            }
        }
    }
    false
}

fn looks_like_declaration(prefix: &str) -> bool {
    if prefix.is_empty()
        || prefix.contains('=')
        || prefix.contains('#')
        || prefix.ends_with('.')
        || prefix.ends_with("->")
    {
        return false;
    }

    let first = prefix.split(' ').next().unwrap_or_default();
    !matches!(
        first,
        "return" | "if" | "while" | "for" | "switch" | "sizeof"
    )
}

fn find_declaration_start(bytes: &[u8], name_index: usize) -> usize {
    let mut start: i64 = name_index as i64 - 1;
    while start >= 0 && !matches!(bytes[start as usize], b';' | b'{' | b'}' | b'\n') {
        start -= 1;
    }
    (start + 1) as usize
}

fn find_terminator(bytes: &[u8], start: usize) -> Option<usize> {
    let limit = bytes.len().min(start + 512);
    (start..limit).find(|&index| matches!(bytes[index], b';' | b'{'))
}

/// `HelperName` 正则的全部匹配（返回名字在文本中的字节范围）。
fn find_helper_matches(bytes: &[u8]) -> Vec<(usize, usize)> {
    let mut matches = Vec::new();
    let mut index = 0usize;
    while index < bytes.len() {
        if is_ident_start(bytes[index])
            && (index == 0 || !is_word_byte(bytes[index - 1]))
            && let Some(name_end) = try_helper_name_at(bytes, index)
        {
            matches.push((index, name_end));
            index = name_end;
            continue;
        }
        index += 1;
    }
    matches
}

fn try_helper_name_at(bytes: &[u8], start: usize) -> Option<usize> {
    for alt in HELPER_ALTS {
        match alt {
            HelperAlt::Literal(literal) => {
                if bytes[start..].starts_with(literal.as_bytes()) {
                    let end = start + literal.len();
                    if trailing_paren(bytes, end).is_some() {
                        return Some(end);
                    }
                }
            }
            HelperAlt::Prefix(prefix) => {
                if bytes[start..].starts_with(prefix.as_bytes()) {
                    let mut end = start + prefix.len();
                    let run_start = end;
                    while end < bytes.len()
                        && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_')
                    {
                        end += 1;
                    }
                    if end > run_start && trailing_paren(bytes, end).is_some() {
                        return Some(end);
                    }
                }
            }
        }
    }
    None
}

/// `\s*` 之后指出 `(` 的位置（没有就返回 `None`）。
fn trailing_paren(bytes: &[u8], from: usize) -> Option<usize> {
    let cursor = skip_spaces(bytes, from);
    if cursor < bytes.len() && bytes[cursor] == b'(' {
        Some(cursor)
    } else {
        None
    }
}

/// `Regex.IsMatch(text, $@"\b{name}\s*\(")`。
fn contains_helper_call(text: &str, name: &str) -> bool {
    let bytes = text.as_bytes();
    let name_bytes = name.as_bytes();
    if name_bytes.is_empty() || name_bytes.len() > bytes.len() {
        return false;
    }
    for start in 0..=(bytes.len() - name_bytes.len()) {
        if &bytes[start..start + name_bytes.len()] != name_bytes {
            continue;
        }
        if start > 0 && is_word_byte(bytes[start - 1]) {
            continue;
        }
        if trailing_paren(bytes, start + name_bytes.len()).is_some() {
            return true;
        }
    }
    false
}

/// `\b(?:inline|IL2CPP_FORCE_INLINE|FORCE_INLINE)\b`（大小写敏感）。
fn has_inline(declaration: &str) -> bool {
    ["inline", "IL2CPP_FORCE_INLINE", "FORCE_INLINE"]
        .iter()
        .any(|word| contains_word(declaration, word))
}

/// `\b(?:NORETURN|IL2CPP_NORETURN|NO_RETURN|noreturn)\b`（OrdinalIgnoreCase）。
fn has_no_return(declaration: &str) -> bool {
    ["NORETURN", "IL2CPP_NORETURN", "NO_RETURN", "noreturn"]
        .iter()
        .any(|word| contains_word_ignore_case(declaration, word))
}

fn contains_word(text: &str, word: &str) -> bool {
    let bytes = text.as_bytes();
    let word_bytes = word.as_bytes();
    if word_bytes.is_empty() || word_bytes.len() > bytes.len() {
        return false;
    }
    for start in 0..=(bytes.len() - word_bytes.len()) {
        if &bytes[start..start + word_bytes.len()] != word_bytes {
            continue;
        }
        let before_ok = start == 0 || !is_word_byte(bytes[start - 1]);
        let after_index = start + word_bytes.len();
        let after_ok = after_index >= bytes.len() || !is_word_byte(bytes[after_index]);
        if before_ok && after_ok {
            return true;
        }
    }
    false
}

fn contains_word_ignore_case(text: &str, word: &str) -> bool {
    contains_word(&text.to_lowercase(), &word.to_lowercase())
}

fn contains_ignore_case(text: &str, needle: &str) -> bool {
    text.to_lowercase().contains(&needle.to_lowercase())
}

fn is_word_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

fn is_ident_start(byte: u8) -> bool {
    byte.is_ascii_alphabetic() || byte == b'_'
}

fn is_space_byte(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

fn skip_spaces(bytes: &[u8], mut index: usize) -> usize {
    while index < bytes.len() && is_space_byte(bytes[index]) {
        index += 1;
    }
    index
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_helper_declarations() {
        let matches = find_helper_matches(b"void il2cpp_codegen_box(int x); BoxNullable y;");
        assert_eq!(matches.len(), 1);
        assert_eq!(
            &b"void il2cpp_codegen_box(int x); BoxNullable y;"[matches[0].0..matches[0].1],
            b"il2cpp_codegen_box"
        );
    }

    #[test]
    fn parses_function_like_helper_macro() {
        let found =
            parse_macro_line("#define il2cpp_codegen_assert(x) do { } while(0)").expect("macro");
        assert!(found.has_parameters);
        assert!(is_helper_macro(&found));
    }
}
