//! Port of `Khymics.Decompiler/Benchmarking/ScriptMethodCatalog.cs` (438 lines).
//!
//! 本文件是 `ScriptMethodRecord` 与 `ScriptStringRecord` 的 **canonical home**：
//! Pipeline session 与若干 sibling 文件都消费这两个记录。Rust 字段与 C# `record`
//! 位置参数逐一对应（`Address` / `Name` / `Signature` / `Token` / `ImageName` /
//! `TypeSignature`，以及 init 属性 `MethodDefinitionIndex` / `ClassArguments` /
//! `MethodArguments`）；`Method` 计算属性也原样移植（见 [`ScriptMethodRecord::method`]）。
//!
//! NOTE(port): `script_method_clones.rs` 里有一份本地镜像 `ScriptMethodRecord`
//! （其 agent 已注明 canonical home 在本文件）。本记录包含该镜像用到的每一个字段，
//! 字段名/类型与镜像一致（`address: u64`、`name: String`、`signature: String`、
//! `token: Option<u32>`、`image_name: String`、`type_signature: String`、
//! `method_definition_index: Option<i32>`、`class_arguments: Vec<i32>`、
//! `method_arguments: Vec<i32>`），且保留镜像的五参 `new(...)` 与四个 `with_*`
//! builder、`method()` 计算属性——lead 删除镜像后只需把 clones 的记录类型换成
//! `crate::benchmarking::script_method_catalog::ScriptMethodRecord` 即可零改动接线（C# 第六个位置参数
//! `TypeSignature` 另有 [`ScriptMethodRecord::new_full`]）。
//!
//! NOTE(port): C# 的 `InvalidDataException` / `JsonException` / IO 错误在 Rust 里是
//! `Err(String)` 返回（同 crate `legacy_json.rs` 的 `Result<_, String>` 形状），
//! 错误文本仍是 C# 的原文（例如 `script.json 的 {property} 数组不完整。`、
//! `ScriptMethod.Address 不是数字。`、`ScriptMethod.Address 无效：{text}`）。
//! `ArgumentException.ThrowIfNullOrWhiteSpace` 映射为等价的 .NET 文案
//! `The value cannot be an empty string. (Parameter 'path')`。

use std::collections::BTreeSet;

use khymics_core::model::{MethodKey, TypeKey};
use khymics_frontend::binary::elf_image::ElfImage;
use khymics_frontend::binary::elf_models::{ElfLoadSegment, ElfMachine};
use khymics_frontend::disasm::method_boundaries::MethodBoundary;
use serde_json::Value;

/// C# `public sealed record ScriptMethodRecord(ulong Address, string Name,
/// string Signature, uint? Token, string ImageName, string TypeSignature = "")`
/// 加 init 属性 `MethodDefinitionIndex` / `ClassArguments` / `MethodArguments`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScriptMethodRecord {
    pub address: u64,
    /// AArch32 only: the original pointer had the Thumb bit (T32 code).
    pub thumb: bool,
    pub name: String,
    pub signature: String,
    pub token: Option<u32>,
    pub image_name: String,
    pub type_signature: String,
    /// 按 registration 合成的泛型实例（`GenericMethodPointerCatalog`）：方法定义的 metadata 下标。转储里来的记录是 null。
    pub method_definition_index: Option<i32>,
    /// 合成的泛型实例的类实参（Il2CppType 下标），代换形参里的 VAR。
    pub class_arguments: Vec<i32>,
    /// 合成的泛型实例的方法实参（Il2CppType 下标），代换形参里的 MVAR。
    pub method_arguments: Vec<i32>,
}

impl ScriptMethodRecord {
    /// 镜像兼容的五参构造（`script_method_clones.rs` 本地镜像的 `new` 原样）：
    /// `type_signature` 为空、三个 init 属性取 C# 默认（null / 空）。
    pub fn new(
        address: u64,
        name: impl Into<String>,
        signature: impl Into<String>,
        token: Option<u32>,
        image_name: impl Into<String>,
    ) -> Self {
        Self {
            address,
            thumb: false,
            name: name.into(),
            signature: signature.into(),
            token,
            image_name: image_name.into(),
            type_signature: String::new(),
            method_definition_index: None,
            class_arguments: Vec::new(),
            method_arguments: Vec::new(),
        }
    }

    /// C# 位置参数全形：`(Address, Name, Signature, Token, ImageName, TypeSignature)`。
    pub fn new_full(
        address: u64,
        name: impl Into<String>,
        signature: impl Into<String>,
        token: Option<u32>,
        image_name: impl Into<String>,
        type_signature: impl Into<String>,
    ) -> Self {
        Self {
            address,
            thumb: false,
            name: name.into(),
            signature: signature.into(),
            token,
            image_name: image_name.into(),
            type_signature: type_signature.into(),
            method_definition_index: None,
            class_arguments: Vec::new(),
            method_arguments: Vec::new(),
        }
    }

    pub fn with_type_signature(mut self, type_signature: impl Into<String>) -> Self {
        self.type_signature = type_signature.into();
        self
    }

    pub fn with_method_definition_index(mut self, index: Option<i32>) -> Self {
        self.method_definition_index = index;
        self
    }

    pub fn with_class_arguments(mut self, arguments: Vec<i32>) -> Self {
        self.class_arguments = arguments;
        self
    }

    pub fn with_method_arguments(mut self, arguments: Vec<i32>) -> Self {
        self.method_arguments = arguments;
        self
    }

    /// C# `Method` 计算属性。
    pub fn method(&self) -> MethodKey {
        let separator = self.name.rfind("$$");
        let owner = separator.map_or("<global>", |at| &self.name[..at]);
        let method = separator.map_or(self.name.as_str(), |at| &self.name[at + 2..]);
        // 命名空间与类型名之间是尖括号外的最后一个点：`System.Collections.Generic.List<Outer.Inner>` 的实参里也有点。
        let namespace_separator = last_top_level_dot(owner);
        let namespace = namespace_separator.map_or("", |at| &owner[..at]);
        let ty = namespace_separator.map_or(owner, |at| &owner[at + 1..]);
        let mut key = MethodKey::new(TypeKey::new(self.image_name.clone(), namespace, ty), method);
        if let Some(token) = self.token {
            key = key.with_token(token);
        }
        key
    }
}

fn last_top_level_dot(owner: &str) -> Option<usize> {
    let bytes = owner.as_bytes();
    let mut depth: i32 = 0;
    let mut index = bytes.len();
    while index > 0 {
        index -= 1;
        match bytes[index] {
            b'>' => depth += 1,
            b'<' => depth -= 1,
            b'.' if depth == 0 => return Some(index),
            _ => {}
        }
    }
    None
}

/// C# `public sealed record ScriptStringRecord(ulong Address, string Value)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScriptStringRecord {
    pub address: u64,
    pub value: String,
}

impl ScriptStringRecord {
    pub fn new(address: u64, value: impl Into<String>) -> Self {
        Self {
            address,
            value: value.into(),
        }
    }
}

/// C# `public static class ScriptMethodCatalog`。
pub struct ScriptMethodCatalog;

impl ScriptMethodCatalog {
    /// C# `Read(path)`：按地址、镜像名、方法名、Token 排序（与 `ReadInFileOrder` 同源数据）。
    pub fn read(path: &str) -> Result<Vec<ScriptMethodRecord>, String> {
        let mut records = Self::read_in_file_order(path)?;
        records.sort_by(|left, right| {
            left.address
                .cmp(&right.address)
                .then_with(|| left.image_name.cmp(&right.image_name))
                .then_with(|| left.name.cmp(&right.name))
                .then_with(|| left.token.cmp(&right.token))
        });
        Ok(records)
    }

    /// C# `ReadInFileOrder(path)`：文件中出现的顺序即返回顺序。
    pub fn read_in_file_order(path: &str) -> Result<Vec<ScriptMethodRecord>, String> {
        read_array(path, "ScriptMethod", parse_record)
    }

    /// C# `ReadStrings(path)`：按地址、字符串值排序。
    pub fn read_strings(path: &str) -> Result<Vec<ScriptStringRecord>, String> {
        let mut records = Self::read_strings_in_file_order(path)?;
        records.sort_by(|left, right| {
            left.address
                .cmp(&right.address)
                .then_with(|| left.value.cmp(&right.value))
        });
        Ok(records)
    }

    /// C# `ReadStringsInFileOrder(path)`。
    pub fn read_strings_in_file_order(path: &str) -> Result<Vec<ScriptStringRecord>, String> {
        read_array(path, "ScriptString", parse_string)
    }

    /// C# `BuildBoundaries(image, records, maximumMethodBytes = 64 * 1024)`。
    ///
    /// `maximumMethodBytes < 4` 在 C# 抛 `ArgumentOutOfRangeException`；Rust 侧按同
    /// crate 的契约违反惯例 panic。段尾 `checked` 加法溢出同样 panic（镜像 C# `checked`）。
    pub fn build_boundaries(
        image: &ElfImage,
        records: &[ScriptMethodRecord],
        maximum_method_bytes: i32,
    ) -> Vec<MethodBoundary> {
        assert!(
            maximum_method_bytes >= 4,
            "maximumMethodBytes 必须至少为 4。"
        );
        let maximum = maximum_method_bytes as u64;

        let executable: Vec<&ElfLoadSegment> = image
            .load_segments
            .iter()
            .filter(|segment| segment.is_executable())
            .collect();

        let mut address_set = BTreeSet::new();
        let mut thumb_by_address: std::collections::HashMap<u64, bool> =
            std::collections::HashMap::new();
        for record in records {
            if executable
                .iter()
                .any(|segment| segment.contains_file_address(record.address))
            {
                address_set.insert(record.address);
                if record.thumb {
                    thumb_by_address.insert(record.address, true);
                }
            }
        }
        let addresses: Vec<u64> = address_set.into_iter().collect();
        let arm32 = image.machine == ElfMachine::Arm;

        let mut result: Vec<MethodBoundary> = Vec::with_capacity(addresses.len());
        for index in 0..addresses.len() {
            let start = addresses[index];
            let segment = executable
                .iter()
                .copied()
                .find(|item| item.contains_file_address(start))
                .expect("executable segment containing start address");
            let segment_end = segment
                .virtual_address
                .checked_add(segment.file_size)
                .expect("segment end overflow");
            let next = if index + 1 < addresses.len() && addresses[index + 1] <= segment_end {
                addresses[index + 1]
            } else {
                segment_end
            };
            let capped = next.min(start.checked_add(maximum).expect("method end overflow"));
            // T32 instructions are 2 bytes long, so an arm32 method can end on a
            // 2-byte boundary; AArch64 keeps the 4-byte alignment.
            let size = if arm32 {
                (capped - start) & !1u64
            } else {
                (capped - start) & !3u64
            };
            let minimum = if arm32 { 2 } else { 4 };
            if size >= minimum {
                result.push(
                    MethodBoundary::new(
                        start,
                        start
                            .checked_add(size)
                            .expect("method boundary end overflow"),
                    )
                    .with_thumb(thumb_by_address.get(&start).copied().unwrap_or(false)),
                );
            }
        }
        result
    }
}

/// 模块级自由函数别名（与 [`ScriptMethodCatalog`] 关联函数等价，供偏好自由函数形状的接线代码使用）。
pub fn read(path: &str) -> Result<Vec<ScriptMethodRecord>, String> {
    ScriptMethodCatalog::read(path)
}

/// 模块级自由函数别名，见 [`ScriptMethodCatalog::read_in_file_order`]。
pub fn read_in_file_order(path: &str) -> Result<Vec<ScriptMethodRecord>, String> {
    ScriptMethodCatalog::read_in_file_order(path)
}

/// 模块级自由函数别名，见 [`ScriptMethodCatalog::read_strings`]。
pub fn read_strings(path: &str) -> Result<Vec<ScriptStringRecord>, String> {
    ScriptMethodCatalog::read_strings(path)
}

/// 模块级自由函数别名，见 [`ScriptMethodCatalog::read_strings_in_file_order`]。
pub fn read_strings_in_file_order(path: &str) -> Result<Vec<ScriptStringRecord>, String> {
    ScriptMethodCatalog::read_strings_in_file_order(path)
}

/// 模块级自由函数别名，见 [`ScriptMethodCatalog::build_boundaries`]。
pub fn build_boundaries(
    image: &ElfImage,
    records: &[ScriptMethodRecord],
    maximum_method_bytes: i32,
) -> Vec<MethodBoundary> {
    ScriptMethodCatalog::build_boundaries(image, records, maximum_method_bytes)
}

/// C# `ReadArray<T>(path, property, parse)`：逐字符追踪顶层 JSON 字符串/嵌套深度，
/// 避免字符串字面量里的 `"ScriptMethod"` 劫持解析；数组收齐后逐个对象交给 `parse`。
fn read_array<T, F>(path: &str, property: &str, parse: F) -> Result<Vec<T>, String>
where
    F: Fn(&str) -> Result<T, String>,
{
    if path.trim().is_empty() {
        return Err("The value cannot be an empty string. (Parameter 'path')".to_string());
    }
    if property.trim().is_empty() {
        return Err("The value cannot be an empty string. (Parameter 'property')".to_string());
    }

    // C# StreamReader(Path.GetFullPath(path), UTF8, detectEncodingFromByteOrderMarks: true)。
    let contents = std::fs::read_to_string(path).map_err(|error| error.to_string())?;
    let contents = contents.strip_prefix('\u{feff}').unwrap_or(&contents);

    let mut records: Vec<T> = Vec::new();
    let mut object_text = String::new();
    let marker: Vec<char> = format!("\"{property}\"").chars().collect();
    let mut array_found = false;
    let mut closed = false;
    let mut depth: i32 = 0;
    let mut in_string = false;
    let mut escaped = false;
    let mut root_depth: i32 = 0;
    let mut root_in_string = false;
    let mut root_escaped = false;
    let mut awaiting_colon = false;
    let mut awaiting_bracket = false;

    for line in contents.lines() {
        let chars: Vec<char> = line.chars().collect();
        let mut start: usize = 0;

        if !array_found {
            // 逐字符追踪顶层 JSON 字符串/嵌套深度，避免字符串字面量里的 "\"ScriptMethod\"" 劫持解析。
            let mut i: usize = 0;
            while i < chars.len() {
                let ch = chars[i];
                if root_in_string {
                    if root_escaped {
                        root_escaped = false;
                    } else if ch == '\\' {
                        root_escaped = true;
                    } else if ch == '"' {
                        root_in_string = false;
                    }
                    i += 1;
                    continue;
                }

                if awaiting_colon {
                    if ch.is_whitespace() {
                        i += 1;
                        continue;
                    }
                    awaiting_colon = false;
                    if ch == ':' {
                        awaiting_bracket = true;
                        i += 1;
                        continue;
                    }
                }

                if awaiting_bracket {
                    if ch.is_whitespace() {
                        i += 1;
                        continue;
                    }
                    awaiting_bracket = false;
                    if ch == '[' {
                        array_found = true;
                        start = i + 1;
                        break;
                    }
                }

                if ch == '"' {
                    if root_depth == 1
                        && i + marker.len() <= chars.len()
                        && chars[i..i + marker.len()] == marker[..]
                    {
                        // C# `i += marker.Length - 1` 后 for 自增 1；此处合并为 +marker.len()。
                        i += marker.len();
                        awaiting_colon = true;
                        continue;
                    }
                    root_in_string = true;
                } else if ch == '{' || ch == '[' {
                    root_depth += 1;
                } else if ch == '}' || ch == ']' {
                    root_depth = (root_depth - 1).max(0);
                }
                i += 1;
            }

            if !array_found {
                continue;
            }
        }

        let mut index = start;
        while index < chars.len() {
            let character = chars[index];
            if depth == 0 {
                if character == ']' {
                    closed = true;
                    break;
                }
                if character != '{' {
                    index += 1;
                    continue;
                }
                depth = 1;
                in_string = false;
                escaped = false;
                object_text.push(character);
                index += 1;
                continue;
            }

            object_text.push(character);
            if in_string {
                if escaped {
                    escaped = false;
                } else if character == '\\' {
                    escaped = true;
                } else if character == '"' {
                    in_string = false;
                }
            } else if character == '"' {
                in_string = true;
            } else if character == '{' {
                depth += 1;
            } else if character == '}' {
                depth -= 1;
                if depth == 0 {
                    records.push(parse(&object_text)?);
                    object_text.clear();
                }
            }
            index += 1;
        }

        if closed {
            break;
        }

        if depth > 0 {
            // C# `objectText.AppendLine()`（Windows 为 \r\n，JSON 空白无差异）。
            object_text.push('\n');
        }
    }

    if !array_found || !closed || depth != 0 || !object_text.is_empty() {
        return Err(format!("script.json 的 {property} 数组不完整。"));
    }

    Ok(records)
}

fn parse_record(json: &str) -> Result<ScriptMethodRecord, String> {
    let normalized = normalize_object(json);
    let document: Value = serde_json::from_str(normalized).map_err(|error| error.to_string())?;
    let root = &document;
    let address = read_address(required_property(root, "Address")?)?;
    // C#：`GetProperty("Name").GetString() ?? "<unknown>"`。
    let name = match root.get("Name") {
        Some(property) => match property.as_str() {
            Some(text) => text.to_owned(),
            None if property.is_null() => "<unknown>".to_string(),
            None => panic!("JsonElement.GetString called on non-string property Name"),
        },
        None => return Err("缺少字段 Name。".to_string()),
    };
    let signature = optional_string_field(root, "Signature");
    let token = match root.get("Token") {
        Some(value) => read_optional_u_int32(value),
        None => None,
    };
    let image = optional_string_field(root, "ImageName");
    let type_signature = optional_string_field(root, "TypeSignature");
    Ok(ScriptMethodRecord::new_full(
        address,
        name,
        signature,
        token,
        image,
        type_signature,
    ))
}

fn parse_string(json: &str) -> Result<ScriptStringRecord, String> {
    let normalized = normalize_object(json);
    let document: Value = serde_json::from_str(normalized).map_err(|error| error.to_string())?;
    let root = &document;
    let address = read_address(required_property(root, "Address")?)?;
    let value = match root.get("Value") {
        Some(property) => match property.as_str() {
            Some(text) => text.to_owned(),
            None if property.is_null() => String::new(),
            None => panic!("JsonElement.GetString called on non-string property Value"),
        },
        None => return Err(format!("缺少字段 {}。", "Value")),
    };
    Ok(ScriptStringRecord::new(address, value))
}

/// C# `ParseRecord`/`ParseString` 的尾逗号归一化。
fn normalize_object(json: &str) -> &str {
    let normalized = json.trim();
    normalized.strip_suffix(',').unwrap_or(normalized)
}

fn required_property<'a>(root: &'a Value, name: &str) -> Result<&'a Value, String> {
    root.get(name).ok_or_else(|| format!("缺少字段 {name}。"))
}

/// `TryGetProperty(name)` 后 `GetString() ?? string.Empty`：缺失或 null 得空串。
/// 非字符串非 null 时 .NET `GetString()` 抛 `InvalidOperationException`，无对应
/// Err 臂，按 `legacy_json.rs` 惯例 panic。
fn optional_string_field(value: &Value, name: &str) -> String {
    match value.get(name) {
        None => String::new(),
        Some(property) => match property.as_str() {
            Some(text) => text.to_owned(),
            None if property.is_null() => String::new(),
            None => panic!("JsonElement.GetString called on non-string property {name}"),
        },
    }
}

/// C# `ReadAddress(JsonElement)`：数字直接取；字符串按 `0x` 前缀十六进制或十进制严格解析。
fn read_address(value: &Value) -> Result<u64, String> {
    if let Some(number) = value.as_u64() {
        return Ok(number);
    }
    if value.is_number() {
        // TryGetUInt64 失败（负数/浮点/越界）后 C# 调 GetString()，对非字符串抛
        // InvalidOperationException——按 legacy_json 惯例 panic，不冒充「不是数字」。
        panic!("JsonElement.GetString called on non-string property Address");
    }
    let text = match value.as_str() {
        Some(text) => text,
        None if value.is_null() => {
            return Err("ScriptMethod.Address 不是数字。".to_string());
        }
        None => panic!("JsonElement.GetString called on non-string property Address"),
    };
    parse_address_text(text).ok_or_else(|| format!("ScriptMethod.Address 无效：{text}"))
}

fn parse_address_text(text: &str) -> Option<u64> {
    if let Some(hexadecimal) = strip_hex_prefix(text) {
        if hexadecimal.is_empty() || !hexadecimal.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        u64::from_str_radix(hexadecimal, 16).ok()
    } else {
        if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        text.parse::<u64>().ok()
    }
}

/// C# `ReadOptionalUInt32(JsonElement)`。
fn read_optional_u_int32(value: &Value) -> Option<u32> {
    if let Some(number) = value.as_u64() {
        return u32::try_from(number).ok();
    }
    if !value.is_string() {
        return None;
    }
    let text = value.as_str()?;
    if text.trim().is_empty() {
        return None;
    }
    if let Some(hexadecimal) = strip_hex_prefix(text) {
        if hexadecimal.is_empty() || !hexadecimal.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        u32::from_str_radix(hexadecimal, 16).ok()
    } else {
        if !text.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        text.parse::<u32>().ok()
    }
}

fn strip_hex_prefix(text: &str) -> Option<&str> {
    if text.len() >= 2
        && text.as_bytes()[0] == b'0'
        && (text.as_bytes()[1] == b'x' || text.as_bytes()[1] == b'X')
    {
        Some(&text[2..])
    } else {
        None
    }
}
