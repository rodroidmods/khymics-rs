//! Port of `Khymics.Decompiler/Profiles/SourceProfileJson.cs`.
//!
//! JSON 形状与 C# 一致（snake_case 属性/字典键、UnsafeRelaxedJsonEscaping 不转义非 ASCII）。
//! `serde_json` 已在 `khymics-frontend` 依赖中（workspace `serde_json = "1"`）。
//!
//! SHA-256 走 workspace 的 `sha2` crate（输出与先前内置实现逐字一致）。

use std::collections::BTreeSet;
use std::path::{Component, Path, PathBuf};

use serde::Serialize;
use serde::de::DeserializeOwned;

use super::source_profile_models::SourceProfileBundle;

#[derive(Debug, thiserror::Error)]
pub enum SourceProfileJsonError {
    /// C# `Deserialize` 在结果为 null 时抛 `InvalidDataException("画像 JSON 内容为空。")`。
    #[error("画像 JSON 内容为空。")]
    Empty,
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

/// Mirrors `SourceProfileJson`（C# 静态类）。
pub struct SourceProfileJson;

impl SourceProfileJson {
    /// C# `Serialize<T>(T value, bool indented = true)`。
    pub fn serialize<T: Serialize>(value: &T) -> String {
        Self::serialize_with(value, true)
    }

    /// 同上，显式控制缩进；`indented == false` 即 C# 的 `CompactOptions`。
    pub fn serialize_with<T: Serialize>(value: &T, indented: bool) -> String {
        let value = serde_json::to_value(value).expect("画像序列化失败。");
        let value = snake_case_keys(value);
        if indented {
            serde_json::to_string_pretty(&value).expect("画像序列化失败。")
        } else {
            serde_json::to_string(&value).expect("画像序列化失败。")
        }
    }

    /// C# `Deserialize<T>(string json)`：结果为 `null` 时抛“画像 JSON 内容为空。”。
    pub fn deserialize<T: DeserializeOwned>(json: &str) -> Result<T, SourceProfileJsonError> {
        if matches!(
            serde_json::from_str::<serde_json::Value>(json),
            Ok(serde_json::Value::Null)
        ) {
            return Err(SourceProfileJsonError::Empty);
        }
        Ok(serde_json::from_str(json)?)
    }

    /// C# `WithContentHash`：先把 `ContentHash` 置空、紧凑序列化、SHA-256 小写十六进制。
    pub fn with_content_hash(bundle: &SourceProfileBundle) -> SourceProfileBundle {
        let unhashed = SourceProfileBundle {
            content_hash: String::new(),
            ..bundle.clone()
        };
        let bytes = Self::serialize_with(&unhashed, false);
        let hash = sha256_hex(bytes.as_bytes());
        SourceProfileBundle {
            content_hash: hash,
            ..bundle.clone()
        }
    }

    /// C# `ComputeSourceHash`（internal）：对存在的文件按相对路径排序后增量哈希，
    /// 每份文件写入 `相对路径 + "\0" + 归一化换行后的全文 + "\0"`。
    pub fn compute_source_hash<S: AsRef<Path>>(
        source_directory: &Path,
        source_files: &[S],
    ) -> Result<String, SourceProfileJsonError> {
        let mut paths: Vec<PathBuf> = Vec::new();
        let mut seen: BTreeSet<String> = BTreeSet::new();
        for file in source_files {
            let file = file.as_ref();
            if !file.is_file() {
                continue;
            }
            let full = absolute_path(file);
            let key = full.to_string_lossy().into_owned();
            if seen.insert(key) {
                paths.push(full);
            }
        }
        paths.sort_by(|left, right| {
            Self::relative(source_directory, left).cmp(&Self::relative(source_directory, right))
        });

        use sha2::Digest;
        let mut hasher = sha2::Sha256::new();
        for file in &paths {
            let relative = Self::relative(source_directory, file);
            hasher.update(relative.as_bytes());
            hasher.update(b"\0");
            let text = std::fs::read_to_string(file)?;
            hasher.update(normalize_newlines(&text).as_bytes());
            hasher.update(b"\0");
        }
        Ok(hex_lower(&hasher.finalize()))
    }

    /// C# `Relative`（internal）：`Path.GetRelativePath` 后把 `\` 换成 `/`。
    pub fn relative(root: &Path, path: &Path) -> String {
        let root = absolute_path(root);
        let path = absolute_path(path);
        let root_parts: Vec<Component<'_>> = root.components().collect();
        let path_parts: Vec<Component<'_>> = path.components().collect();

        let mut common = 0;
        while common < root_parts.len()
            && common < path_parts.len()
            && root_parts[common] == path_parts[common]
        {
            common += 1;
        }
        // 盘符/根不一致时 .NET 直接返回原路径。
        if common == 0 {
            return path.to_string_lossy().replace('\\', "/");
        }

        let mut parts: Vec<String> = Vec::new();
        for _ in common..root_parts.len() {
            parts.push("..".to_owned());
        }
        for part in &path_parts[common..] {
            parts.push(part.as_os_str().to_string_lossy().into_owned());
        }
        if parts.is_empty() {
            ".".to_owned()
        } else {
            parts.join("/").replace('\\', "/")
        }
    }

    /// C# `NormalizeSpace`（internal）：按任意空白切分后用单个空格连接。
    pub fn normalize_space(value: &str) -> String {
        value.split_whitespace().collect::<Vec<_>>().join(" ")
    }
}

fn absolute_path(path: &Path) -> PathBuf {
    std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf())
}

fn normalize_newlines(value: &str) -> String {
    value.replace("\r\n", "\n").replace('\r', "\n")
}

fn hex_lower(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

/// .NET `JsonNamingPolicy.SnakeCaseLower` 的逐字规则（大写字母前插 `_` 并转小写，
/// 已是 `_` 开头或已小写的字符原样），递归apply到全部对象键。
/// 结构体属性在 Rust 侧已由 serde `rename_all = "snake_case"` 处理过，重复apply是幂等的，
/// 真正补的是 `compiled_layouts` / `fields` 这类字典键（`Il2CppClass` → `il2_cpp_class`）。
fn snake_case_keys(value: serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::Object(map) => {
            let mut out = serde_json::Map::new();
            for (key, val) in map {
                out.insert(to_snake_case_lower(&key), snake_case_keys(val));
            }
            serde_json::Value::Object(out)
        }
        serde_json::Value::Array(items) => {
            serde_json::Value::Array(items.into_iter().map(snake_case_keys).collect())
        }
        other => other,
    }
}

fn to_snake_case_lower(name: &str) -> String {
    let mut out = String::with_capacity(name.len() + 4);
    for (index, ch) in name.chars().enumerate() {
        if ch.is_uppercase() {
            if index > 0 && !out.ends_with('_') {
                out.push('_');
            }
            out.extend(ch.to_lowercase());
        } else {
            out.push(ch);
        }
    }
    out
}

/// SHA-256 小写十六进制（`sha2` crate；输出与内置实现逐字一致）。
pub(crate) fn sha256_hex(data: &[u8]) -> String {
    use sha2::Digest;
    hex_lower(&sha2::Sha256::digest(data))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_known_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        // 56 字节边界：padding 恰好跨块。
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn normalize_space_collapses() {
        assert_eq!(
            SourceProfileJson::normalize_space("  a\t b\n\nc  "),
            "a b c"
        );
        assert_eq!(SourceProfileJson::normalize_space(""), "");
    }

    #[test]
    fn snake_case_lower_rule() {
        assert_eq!(to_snake_case_lower("Il2CppClass"), "il2_cpp_class");
        assert_eq!(to_snake_case_lower("static_fields"), "static_fields");
        assert_eq!(to_snake_case_lower("typeHierarchy"), "type_hierarchy");
    }
}
