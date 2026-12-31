//! Port of `Khymics.Decompiler/Profiles/CppStructParser.cs`。
//!
//! 从 C++ 头文件文本里解析结构体画像（名字、基类、字段）。
//!
//! NOTE(port): 本 crate 没有 `regex` 依赖（workspace 也没有），因此 C# 的四条正则
//! （`StructStart` / `AliasName` / `FunctionPointerName` / `FieldEnd`）在下面逐字
//! 手写等价扫描：
//! - `StructStart`：在每个单词边界的 `struct` 处尝试「可选标签名 + 可选基类子句 +
//!   `{`」，失败则前移一位继续找（`typedef` 前缀只影响匹配起点，不影响捕获结果与
//!   匹配终点，C# 失败推进用的 `match.Index + match.Length` 与这里的 `{` 终点一致）。
//! - `AliasName`：`[A-Za-z_]\w*` 逐个扫描，非 ASCII 字母按非单词字节处理
//!   （头文件里的标识符均为 ASCII）。
//! - `FunctionPointerName` / `FieldEnd`：在每个 `(` / 每个标识符起始位尝试解析，
//!   与正则的左起匹配 + `$` 锚（`FieldEnd`）等价。
//! 字节级扫描：所有结构字符均为 ASCII，UTF-8 续字节不会误判。
//!
//! NOTE(port): C# `ParseFile` 的 IO 异常（文件不存在等）这里对应
//! `std::io::Result`；`Parse`（纯文本）不失败。

use std::collections::HashSet;

use super::cpp_text::CppText;
use super::source_profile_json::SourceProfileJson;
use super::source_profile_models::{CppFieldProfile, CppStructProfile};

#[derive(Clone, Copy, PartialEq, Eq)]
enum LiteralState {
    Code,
    String,
    Character,
}

struct StructMatch {
    /// 匹配终点（`{` 之后一位），即 C# `match.Index + match.Length`。
    end: usize,
    brace_index: usize,
    name: String,
    base_raw: String,
}

struct FieldEndMatch {
    name: String,
    name_index: usize,
    array: String,
    bits: Option<String>,
}

/// Mirrors `CppStructParser`（C# public sealed class，无状态）。
#[derive(Clone, Copy, Default)]
pub struct CppStructParser;

impl CppStructParser {
    pub fn new() -> Self {
        Self
    }

    /// C# `ParseFile(string filePath, string sourcePath)`；IO 失败对应 C# 抛错。
    pub fn parse_file(
        &self,
        file_path: &str,
        source_path: &str,
    ) -> std::io::Result<Vec<CppStructProfile>> {
        let source = std::fs::read_to_string(file_path)?;
        Ok(self.parse(&source, source_path))
    }

    /// C# `Parse(string source, string sourcePath)`。
    pub fn parse(&self, source: &str, source_path: &str) -> Vec<CppStructProfile> {
        let clean = CppText::select_cplusplus_branches(&CppText::remove_comments(source));
        let bytes = clean.as_bytes();
        let mut result: Vec<CppStructProfile> = Vec::new();
        let mut position = 0usize;

        while position < bytes.len() {
            let Some(found) = find_struct_match(bytes, position) else {
                break;
            };

            let open = found.brace_index;
            let Some(close) = CppText::find_matching(&clean, open, '{', '}') else {
                position = found.end;
                continue;
            };

            let Some(semicolon) = (close + 1..bytes.len()).find(|&index| bytes[index] == b';')
            else {
                position = close + 1;
                continue;
            };

            let name = resolve_name(&found.name, &clean[close + 1..semicolon]);
            if !name.is_empty() {
                let base_type = parse_base_type(&found.base_raw);
                let body = &clean[open + 1..close];
                let fields = parse_fields(body);
                if !fields.is_empty() || base_type.is_some() {
                    result.push(CppStructProfile {
                        name,
                        source_path: source_path.to_owned(),
                        fields,
                        base_type,
                    });
                }
            }

            position = close + 1;
        }

        // GroupBy(Identity).Select(First)，再按 Name、SourcePath Ordinal 排序。
        let mut seen: HashSet<String> = HashSet::new();
        result.retain(|item| seen.insert(identity(item)));
        result.sort_by(|left, right| {
            left.name
                .cmp(&right.name)
                .then_with(|| left.source_path.cmp(&right.source_path))
        });
        result
    }
}

fn identity(item: &CppStructProfile) -> String {
    let mut key = format!("{}\u{0}{}\u{0}", item.name, item.source_path);
    for (index, field) in item.fields.iter().enumerate() {
        if index > 0 {
            key.push('\u{0}');
        }
        key.push_str(&field.declaration);
    }
    key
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

fn slice(bytes: &[u8], start: usize, end: usize) -> String {
    String::from_utf8_lossy(&bytes[start..end]).into_owned()
}

/// `AliasName`（`[A-Za-z_]\w*`）的全部非重叠匹配。
fn alias_matches(text: &str) -> Vec<String> {
    let bytes = text.as_bytes();
    let mut matches = Vec::new();
    let mut index = 0usize;
    while index < bytes.len() {
        if is_ident_start(bytes[index]) {
            let start = index;
            index += 1;
            while index < bytes.len() && is_word_byte(bytes[index]) {
                index += 1;
            }
            matches.push(slice(bytes, start, index));
        } else {
            index += 1;
        }
    }
    matches
}

fn find_struct_match(bytes: &[u8], from: usize) -> Option<StructMatch> {
    let mut index = from;
    while index < bytes.len() {
        if bytes[index] == b's'
            && bytes[index..].starts_with(b"struct")
            && (index == 0 || !is_word_byte(bytes[index - 1]))
        {
            if let Some(found) = try_parse_struct_at(bytes, index) {
                return Some(found);
            }
        }
        index += 1;
    }
    None
}

/// `StructStart` 从 `struct` 起点处的一次尝试。
fn try_parse_struct_at(bytes: &[u8], start: usize) -> Option<StructMatch> {
    let after = start + "struct".len();

    // (?:\s+(?<name>[A-Za-z_]\w*))?
    let mut name = String::new();
    let mut probe = skip_spaces(bytes, after);
    let mut name_end = after;
    if probe > after && probe < bytes.len() && is_ident_start(bytes[probe]) {
        let name_start = probe;
        probe += 1;
        while probe < bytes.len() && is_word_byte(bytes[probe]) {
            probe += 1;
        }
        name = slice(bytes, name_start, probe);
        name_end = probe;
    }

    // (?:\s*:\s*(?<base>[^{]+))? 后跟 \s*\{
    let mut cursor = skip_spaces(bytes, name_end);
    if cursor < bytes.len() && bytes[cursor] == b':' {
        cursor += 1;
        cursor = skip_spaces(bytes, cursor);
        let base_start = cursor;
        let mut brace = cursor;
        while brace < bytes.len() && bytes[brace] != b'{' {
            brace += 1;
        }
        if brace >= bytes.len() || brace == base_start {
            return None;
        }
        return Some(StructMatch {
            end: brace + 1,
            brace_index: brace,
            name,
            base_raw: slice(bytes, base_start, brace),
        });
    }

    if cursor < bytes.len() && bytes[cursor] == b'{' {
        return Some(StructMatch {
            end: cursor + 1,
            brace_index: cursor,
            name,
            base_raw: String::new(),
        });
    }

    None
}

fn resolve_name(tag: &str, tail: &str) -> String {
    if !tag.trim().is_empty() {
        return tag.to_owned();
    }

    let aliases = alias_matches(tail);
    aliases.last().cloned().unwrap_or_default()
}

fn parse_base_type(raw_base: &str) -> Option<String> {
    if raw_base.trim().is_empty() {
        return None;
    }

    let first_clause = raw_base.split(',').next().unwrap_or_default();
    let tokens: Vec<String> = alias_matches(first_clause)
        .into_iter()
        .filter(|token| {
            !matches!(
                token.as_str(),
                "public" | "protected" | "private" | "virtual" | "struct" | "class"
            )
        })
        .collect();
    tokens.last().cloned()
}

fn parse_fields(body: &str) -> Vec<CppFieldProfile> {
    let without_directives = CppText::remove_directives(body);
    let declarations = split_declarations(&without_directives);
    let mut fields: Vec<CppFieldProfile> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    for declaration in declarations {
        // 匿名 union/struct 的成员就是外层结构体的成员（<c>Il2CppClass.rgctx_data</c> 就在
        // 这样一层里）。不展开的话整块成员都没有名字可查，画像里会留个空档，而调用点上
        // 那个偏移照样天天出现。union 各成员共用存储，偏移仍由探针逐个实测。
        if let Some((kind, group)) = try_read_anonymous_group(&declaration) {
            let union_group = if kind == "union" {
                Some(fields.len() as i32)
            } else {
                None
            };
            for member in parse_fields(&group) {
                if seen.insert(member.name.clone()) {
                    let ordinal = fields.len() as i32;
                    fields.push(CppFieldProfile {
                        ordinal,
                        union_group,
                        ..member
                    });
                }
            }

            continue;
        }

        if let Some((kind, nested_name, group)) = try_read_named_group(&declaration) {
            if seen.insert(nested_name.clone()) {
                let ordinal = fields.len() as i32;
                let nested_fields = parse_fields(&group);
                fields.push(CppFieldProfile {
                    ordinal,
                    name: nested_name,
                    r#type: kind,
                    declaration: declaration.clone(),
                    array_extent: None,
                    bit_width: None,
                    union_group: None,
                    nested_fields: Some(nested_fields),
                });
            }

            continue;
        }

        let field = parse_field(&declaration, fields.len() as i32);
        // 同名字段会在互斥的条件分支里各出现一次（例如按字节序分两套写法）。除了
        // __cplusplus，其余条件都是两侧都留的——留少了会漏字段。偏移反正来自实测探针，
        // 这里只需保证每个名字出现一次，否则探针会重复输出同一个字段。
        if let Some(field) = field {
            if seen.insert(field.name.clone()) {
                fields.push(field);
            }
        }
    }

    fields
}

/// <summary>
/// 声明是不是「匿名 union/struct 块」。带标签的是嵌套类型声明，花括号后面还有名字的是
/// 具名成员，这两种都不走这里。
/// </summary>
fn try_read_anonymous_group(declaration: &str) -> Option<(String, String)> {
    let text = SourceProfileJson::normalize_space(trim_access_specifier(declaration))
        .trim()
        .to_owned();
    let open = text.find('{')?;
    let kind = text[..open].trim();
    if kind != "union" && kind != "struct" {
        return None;
    }

    let close = CppText::find_matching(&text, open, '{', '}')?;
    if !text[close + 1..].trim().is_empty() {
        return None;
    }

    Some((kind.to_owned(), text[open + 1..close].to_owned()))
}

/// `union { ... } data;` / `struct { ... } foo;`：外层结构体里的具名成员。
fn try_read_named_group(declaration: &str) -> Option<(String, String, String)> {
    let text = SourceProfileJson::normalize_space(trim_access_specifier(declaration))
        .trim()
        .to_owned();
    let open = text.find('{')?;
    let kind = text[..open].trim();
    if kind != "union" && kind != "struct" {
        return None;
    }

    let close = CppText::find_matching(&text, open, '{', '}')?;
    let tail = text[close + 1..].trim();
    if tail.is_empty() {
        return None;
    }
    let first_alias = alias_matches(tail).into_iter().next().unwrap_or_default();
    if first_alias != tail {
        return None;
    }

    Some((
        kind.to_owned(),
        tail.to_owned(),
        text[open + 1..close].to_owned(),
    ))
}

fn split_declarations(body: &str) -> Vec<String> {
    let bytes = body.as_bytes();
    let mut declarations: Vec<String> = Vec::new();
    let mut current: Vec<u8> = Vec::new();
    let mut brace_depth: i32 = 0;
    let mut state = LiteralState::Code;
    let mut index = 0usize;

    while index < bytes.len() {
        let value = bytes[index];
        current.push(value);
        update_literal(bytes, &mut index, value, &mut current, &mut state);
        if state == LiteralState::Code {
            if value == b'{' {
                brace_depth += 1;
            } else if value == b'}' {
                brace_depth -= 1;
            } else if value == b';' && brace_depth == 0 {
                let end = current.len() - 1;
                declarations.push(String::from_utf8(current[..end].to_vec()).unwrap_or_else(
                    |error| String::from_utf8_lossy(error.as_bytes()).into_owned(),
                ));
                current.clear();
            }
        }
        index += 1;
    }

    declarations
}

fn update_literal(
    body: &[u8],
    index: &mut usize,
    value: u8,
    current: &mut Vec<u8>,
    state: &mut LiteralState,
) {
    if *state == LiteralState::Code && value == b'"' {
        *state = LiteralState::String;
    } else if *state == LiteralState::Code && value == b'\'' {
        *state = LiteralState::Character;
    } else if *state != LiteralState::Code && value == b'\\' && *index + 1 < body.len() {
        *index += 1;
        current.push(body[*index]);
    } else if (*state == LiteralState::String && value == b'"')
        || (*state == LiteralState::Character && value == b'\'')
    {
        *state = LiteralState::Code;
    }
}

fn parse_field(raw: &str, ordinal: i32) -> Option<CppFieldProfile> {
    let normalized = SourceProfileJson::normalize_space(raw);
    let declaration = trim_access_specifier(normalized.trim()).to_owned();
    if declaration.is_empty()
        || declaration.contains('{')
        || declaration.starts_with("typedef ")
        || declaration.starts_with("using ")
        || declaration.starts_with("friend ")
        || declaration.starts_with("static ")
        || declaration.starts_with("enum ")
        || declaration.starts_with("class ")
    {
        return None;
    }

    if let Some(pointer_name) = find_function_pointer_name(&declaration) {
        let ty = declaration.replace(&pointer_name, "").trim().to_owned();
        return Some(CppFieldProfile {
            ordinal,
            name: pointer_name,
            r#type: ty,
            declaration,
            array_extent: None,
            bit_width: None,
            union_group: None,
            nested_fields: None,
        });
    }

    let value_free = remove_initializer(&declaration).to_owned();
    let matched = parse_field_end(&value_free)?;

    let name = matched.name.clone();
    if contains_word_call(&value_free, &name) {
        return None;
    }

    let ty = value_free[..matched.name_index].trim().to_owned();
    if ty.is_empty() || ty.ends_with(',') {
        return None;
    }

    let bit_width = matched
        .bits
        .as_ref()
        .and_then(|text| text.parse::<i32>().ok());
    let array = matched.array.trim().to_owned();

    Some(CppFieldProfile {
        ordinal,
        name,
        r#type: ty,
        declaration,
        array_extent: if array.is_empty() { None } else { Some(array) },
        bit_width,
        union_group: None,
        nested_fields: None,
    })
}

/// `FunctionPointerName`（`\(\s*\*\s*(?<name>[A-Za-z_]\w*)\s*\)`）的左起第一次匹配。
fn find_function_pointer_name(declaration: &str) -> Option<String> {
    let bytes = declaration.as_bytes();
    for start in 0..bytes.len() {
        if bytes[start] != b'(' {
            continue;
        }
        let mut cursor = skip_spaces(bytes, start + 1);
        if cursor >= bytes.len() || bytes[cursor] != b'*' {
            continue;
        }
        cursor += 1;
        cursor = skip_spaces(bytes, cursor);
        if cursor >= bytes.len() || !is_ident_start(bytes[cursor]) {
            continue;
        }
        let name_start = cursor;
        cursor += 1;
        while cursor < bytes.len() && is_word_byte(bytes[cursor]) {
            cursor += 1;
        }
        let name_end = cursor;
        cursor = skip_spaces(bytes, cursor);
        if cursor < bytes.len() && bytes[cursor] == b')' {
            return Some(slice(bytes, name_start, name_end));
        }
    }
    None
}

/// `FieldEnd`（`(?<name>[A-Za-z_]\w*)\s*(?<array>(?:\[[^\]]*\]\s*)*)(?::\s*(?<bits>\d+))?$`）：
/// 从每个标识符起始位尝试，能到达串尾（含 .NET `$` 的“末尾换行前”）的第一个匹配。
fn parse_field_end(value: &str) -> Option<FieldEndMatch> {
    let bytes = value.as_bytes();
    for start in 0..bytes.len() {
        if !is_ident_start(bytes[start]) {
            continue;
        }
        let mut cursor = start + 1;
        while cursor < bytes.len() && is_word_byte(bytes[cursor]) {
            cursor += 1;
        }
        let name_end = cursor;

        cursor = skip_spaces(bytes, cursor);

        // (?<array>(?:\[[^\]]*\]\s*)*) —— 贪婪取数组段。
        let array_start = cursor;
        loop {
            if cursor >= bytes.len() || bytes[cursor] != b'[' {
                break;
            }
            let mut close = cursor + 1;
            while close < bytes.len() && bytes[close] != b']' {
                close += 1;
            }
            if close >= bytes.len() {
                break;
            }
            cursor = skip_spaces(bytes, close + 1);
        }
        let array_end = cursor;

        // (?::\s*(?<bits>\d+))?
        let mut bits: Option<String> = None;
        let mut end = cursor;
        if cursor < bytes.len() && bytes[cursor] == b':' {
            let mut probe = skip_spaces(bytes, cursor + 1);
            let digits_start = probe;
            while probe < bytes.len() && bytes[probe].is_ascii_digit() {
                probe += 1;
            }
            if probe > digits_start {
                bits = Some(slice(bytes, digits_start, probe));
                end = probe;
            }
        }

        if end == bytes.len() || (end + 1 == bytes.len() && bytes[end] == b'\n') {
            return Some(FieldEndMatch {
                name: slice(bytes, start, name_end),
                name_index: start,
                array: slice(bytes, array_start, array_end),
                bits,
            });
        }
    }
    None
}

/// `Regex.IsMatch(valueFree, $@"\b{name}\s*\(")`。
fn contains_word_call(text: &str, name: &str) -> bool {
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
        let cursor = skip_spaces(bytes, start + name_bytes.len());
        if cursor < bytes.len() && bytes[cursor] == b'(' {
            return true;
        }
    }
    false
}

fn remove_initializer(declaration: &str) -> &str {
    match declaration.find('=') {
        Some(equals) => declaration[..equals].trim_end(),
        None => declaration,
    }
}

fn trim_access_specifier(declaration: &str) -> &str {
    for access in ["public:", "private:", "protected:"] {
        if let Some(rest) = declaration.strip_prefix(access) {
            return rest.trim_start();
        }
    }
    declaration
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_struct_with_base_and_fields() {
        let parser = CppStructParser::new();
        let source = "struct Il2CppObject { void* klass; };\n\
                      struct Il2CppArray : public Il2CppObject { void* bounds; uintptr_t max_length; };\n";
        let profiles = parser.parse(source, "test.h");
        let array = profiles
            .iter()
            .find(|profile| profile.name == "Il2CppArray")
            .expect("array profile");
        assert_eq!(array.base_type.as_deref(), Some("Il2CppObject"));
        assert_eq!(array.fields.len(), 2);
        assert_eq!(array.fields[1].name, "max_length");
    }

    #[test]
    fn parses_typedef_array_and_bitfield() {
        let parser = CppStructParser::new();
        let source = "typedef struct Foo { int values[4]; unsigned flags : 3; } Foo;\n";
        let profiles = parser.parse(source, "test.h");
        assert_eq!(profiles.len(), 1);
        assert_eq!(profiles[0].fields[0].array_extent.as_deref(), Some("[4]"));
        assert_eq!(profiles[0].fields[1].bit_width, Some(3));
    }
}
