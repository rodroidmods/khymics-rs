//! Port of the catalog half of `Khymics.Decompiler/Profiles/UnitySourceCatalog.cs`
//! （`UnitySourceVersion` + `UnitySourceCatalog` 两部分，约第 5–285 行）。
//!
//! `UnityVersionComparer` 已在 `unity_version_comparer.rs` 移植，这里复用它，不重复实现。

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};

use super::unity_version_comparer::UnityVersionComparer;

#[derive(Debug, thiserror::Error)]
pub enum UnitySourceCatalogError {
    /// C# `DirectoryNotFoundException($"未找到 Unity {unityVersion} 的 libil2cpp 源码目录。")`。
    #[error("未找到 Unity {0} 的 libil2cpp 源码目录。")]
    VersionNotFound(String),
    /// C# `InvalidDataException($"无法确定 {family} 下任何源码根的 metadata 版本。")`。
    #[error("无法确定 {0} 下任何源码根的 metadata 版本。")]
    MetadataUndetermined(String),
    /// C# `DirectoryNotFoundException($"在 {sourceRoot} 下未找到 libil2cpp/Unity_* 目录。")`。
    #[error("在 {0} 下未找到 libil2cpp/Unity_* 目录。")]
    LibraryRootNotFound(String),
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

/// Mirrors `record UnitySourceVersion`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnitySourceVersion {
    pub unity_version: String,
    pub directory_path: String,
    pub metadata_version: i32,
    pub version_evidence_path: String,
}

/// Mirrors `class UnitySourceCatalog`。
pub struct UnitySourceCatalog {
    pub source_root: String,
    pub library_root: String,
    pub version_reference_path: Option<String>,
    pub versions: Vec<UnitySourceVersion>,
}

impl UnitySourceCatalog {
    /// C# 构造器：`Path.GetFullPath(sourceRoot)` 后找库根、版本表，再发现全部版本叶子。
    pub fn new(source_root: &str) -> Result<Self, UnitySourceCatalogError> {
        let source_root_path =
            std::path::absolute(source_root).unwrap_or_else(|_| PathBuf::from(source_root));
        let library_root = find_library_root(&source_root_path)?;
        let version_reference_path = find_version_reference(&source_root_path, &library_root);
        let source_root = source_root_path.to_string_lossy().into_owned();
        let library_root_str = library_root.to_string_lossy().into_owned();
        let versions = discover_versions(&library_root, version_reference_path.as_deref())?;
        Ok(Self {
            source_root,
            library_root: library_root_str,
            version_reference_path,
            versions,
        })
    }

    /// C# `TryGetVersion`。
    pub fn try_get_version(&self, unity_version: &str) -> Option<&UnitySourceVersion> {
        self.versions
            .iter()
            .find(|item| item.unity_version == unity_version)
    }

    /// C# `GetRequiredVersion`。
    pub fn get_required_version(
        &self,
        unity_version: &str,
    ) -> Result<&UnitySourceVersion, UnitySourceCatalogError> {
        self.try_get_version(unity_version)
            .ok_or_else(|| UnitySourceCatalogError::VersionNotFound(unity_version.to_owned()))
    }

    /// 精确版本没有源码叶子时，先在同一条发布线（major.minor）里取最近的叶子。
    /// `metadataVersion` 有对应叶子时优先在那些叶子里找；没有就忽略，
    /// 不退到别的大版本去硬套一份差很远的 metadata。
    /// Mirrors C# `Resolve(string, int? = null)`。
    pub fn resolve(
        &self,
        unity_version: &str,
        metadata_version: Option<i32>,
    ) -> Result<&UnitySourceVersion, UnitySourceCatalogError> {
        if let Some(exact) = self.try_get_version(unity_version) {
            return Ok(exact);
        }

        if self.versions.is_empty() {
            return Err(UnitySourceCatalogError::VersionNotFound(
                unity_version.to_owned(),
            ));
        }

        let mut pool: Vec<&UnitySourceVersion> = self.versions.iter().collect();
        if let Some(metadata) = metadata_version {
            let matched: Vec<&UnitySourceVersion> = self
                .versions
                .iter()
                .filter(|item| item.metadata_version == metadata)
                .collect();
            if !matched.is_empty() {
                pool = matched;
            }
        }

        if let Some(family) = UnityVersionComparer::family(Some(unity_version)) {
            let same_family: Vec<&UnitySourceVersion> = pool
                .iter()
                .copied()
                .filter(|item| {
                    UnityVersionComparer::family(Some(&item.unity_version)).as_deref()
                        == Some(family.as_str())
                })
                .collect();
            if !same_family.is_empty() {
                pool = same_family;
            }
        }

        pool.into_iter()
            .min_by(|left, right| {
                UnityVersionComparer::distance(Some(unity_version), Some(&left.unity_version))
                    .cmp(&UnityVersionComparer::distance(
                        Some(unity_version),
                        Some(&right.unity_version),
                    ))
                    .then_with(|| {
                        UnityVersionComparer::compare(
                            Some(&left.unity_version),
                            Some(&right.unity_version),
                        )
                    })
            })
            .ok_or_else(|| UnitySourceCatalogError::VersionNotFound(unity_version.to_owned()))
    }
}

fn discover_versions(
    library_root: &Path,
    version_reference_path: Option<&str>,
) -> Result<Vec<UnitySourceVersion>, UnitySourceCatalogError> {
    let reference_versions = read_reference_versions(version_reference_path)?;
    let mut versions: Vec<UnitySourceVersion> = Vec::new();

    for family in enumerate_directories(library_root, "Unity_")? {
        let roots = source_roots(&family)?;
        // 源码树里会带 vendored 副本和构建产物，看着像源码根却没有版本信息。一个都
        // 认不出才是真出错；认出一个就够，其余跳过。同一版本有多个时取最浅的那个，
        // 它才是这棵树的正主。
        let resolved: Vec<UnitySourceVersion> = roots
            .iter()
            .filter_map(|leaf| {
                resolve_leaf(leaf, &family, &reference_versions, version_reference_path)
            })
            .collect::<Vec<_>>()
            // 按 UnityVersion 分组，组内取目录分隔符最少（最浅）的。
            .into_iter()
            .fold(Vec::<UnitySourceVersion>::new(), |mut acc, item| {
                if let Some(existing) = acc
                    .iter_mut()
                    .find(|existing| existing.unity_version == item.unity_version)
                {
                    if separator_count(&item.directory_path)
                        < separator_count(&existing.directory_path)
                    {
                        *existing = item;
                    }
                } else {
                    acc.push(item);
                }
                acc
            });

        if resolved.is_empty() && !roots.is_empty() {
            return Err(UnitySourceCatalogError::MetadataUndetermined(file_name(
                &family,
            )));
        }
        versions.extend(resolved);
    }

    versions.sort_by(|left, right| {
        UnityVersionComparer::compare(Some(&left.unity_version), Some(&right.unity_version))
    });
    Ok(versions)
}

fn read_reference_versions(
    version_reference_path: Option<&str>,
) -> Result<HashMap<String, i32>, UnitySourceCatalogError> {
    let mut result: HashMap<String, i32> = HashMap::new();
    let Some(path) = version_reference_path else {
        return Ok(result);
    };
    let text = std::fs::read_to_string(path)?;
    // C# 正则：`^\s*\|\s*(?<unity>[0-9][^|\s]*)\s*\|\s*(?<metadata>\d+)\s*\|`（Multiline）。
    for line in text.lines() {
        if let Some((unity, metadata)) = parse_table_row(line) {
            result.insert(unity, metadata);
        }
    }
    Ok(result)
}

fn parse_table_row(line: &str) -> Option<(String, i32)> {
    let trimmed = line.trim_start();
    let rest = trimmed.strip_prefix('|')?;
    let mut columns = rest.split('|');
    let unity = columns.next()?.trim();
    if unity.is_empty()
        || !unity
            .chars()
            .next()
            .map(|c| c.is_ascii_digit())
            .unwrap_or(false)
        || unity.chars().any(|c| c.is_whitespace())
    {
        return None;
    }
    let metadata_text = columns.next()?.trim();
    if metadata_text.is_empty() || !metadata_text.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let metadata: i32 = metadata_text.parse().ok()?;
    Some((unity.to_owned(), metadata))
}

/// Mirrors C# private `Resolve(leaf, family, referenceVersions)`。
fn resolve_leaf(
    leaf: &Path,
    family: &Path,
    reference_versions: &HashMap<String, i32>,
    version_reference_path: Option<&str>,
) -> Option<UnitySourceVersion> {
    let unity_version = read_unity_version(leaf, family);
    if let Some(metadata_version) = reference_versions.get(&unity_version) {
        return Some(UnitySourceVersion {
            unity_version,
            directory_path: leaf.to_string_lossy().into_owned(),
            metadata_version: *metadata_version,
            version_evidence_path: version_reference_path
                .map(str::to_owned)
                .unwrap_or_default(),
        });
    }

    let fallback = read_version_assert(leaf)?;
    Some(UnitySourceVersion {
        unity_version,
        directory_path: leaf.to_string_lossy().into_owned(),
        metadata_version: fallback.0,
        version_evidence_path: fallback.1,
    })
}

/// 家族目录下每个 libil2cpp 源码根。
///
/// 下载来的源码嵌几层没有定数：有的是 `Unity_6000.0/6000.0.5f1/vm/`，有的多包两层
/// 成 `Unity_6000.3.13f1/il2cpp/libil2cpp/vm/`。认「哪个目录是源码根」只看它自己带不带
/// 那份记着 metadata 版本的实现文件，不去猜目录名怎么排。
fn source_roots(family: &Path) -> Result<Vec<PathBuf>, UnitySourceCatalogError> {
    if is_source_root(family)? {
        return Ok(vec![family.to_path_buf()]);
    }

    let mut found: Vec<PathBuf> = Vec::new();
    let mut pending: VecDeque<(PathBuf, i32)> = VecDeque::new();
    pending.push_back((family.to_path_buf(), 0));
    while let Some((current, depth)) = pending.pop_front() {
        for child in enumerate_directories(&current, "*")? {
            if is_source_root(&child)? {
                found.push(child);
                continue;
            }
            // 越往下越可能撞上 vm/、metadata/ 这些子目录，没必要深挖。
            if depth < 2 {
                pending.push_back((child, depth + 1));
            }
        }
    }
    Ok(found)
}

/// 这个目录本身是不是一个 libil2cpp 源码根。metadata 版本可以来自版本表而不是那句断言，
/// 所以不能只认断言文件，还得认库自己的头文件。
fn is_source_root(path: &Path) -> Result<bool, UnitySourceCatalogError> {
    if !version_assert_candidates(path).is_empty() {
        return Ok(true);
    }
    for name in enumerate_file_names(path)? {
        if name.starts_with("il2cpp-") && name.ends_with(".h") {
            return Ok(true);
        }
    }
    Ok(false)
}

/// 源码根对应的 Unity 版本号。目录名本身像版本号就用它，否则回退到家族目录名——
/// 多包了一层时，版本号写在家族目录上（`Unity_6000.3.13f1/il2cpp/libil2cpp`）。
fn read_unity_version(leaf: &Path, family: &Path) -> String {
    let name = file_name(leaf);
    if UnityVersionComparer::is_version(&name) {
        return name;
    }
    let family_name = file_name(family);
    let stripped = family_name.strip_prefix("Unity_").unwrap_or(&family_name);
    if UnityVersionComparer::is_version(stripped) {
        stripped.to_owned()
    } else {
        name
    }
}

fn version_assert_candidates(leaf: &Path) -> Vec<PathBuf> {
    [
        leaf.join("vm").join("GlobalMetadata.cpp"),
        leaf.join("vm").join("MetadataCache.cpp"),
        leaf.join("metadata").join("GlobalMetadata.cpp"),
    ]
    .into_iter()
    .filter(|path| path.is_file())
    .collect()
}

fn read_version_assert(leaf: &Path) -> Option<(i32, String)> {
    for path in version_assert_candidates(leaf) {
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        if let Some(version) = find_version_assert(&text) {
            return Some((version, path.to_string_lossy().into_owned()));
        }
    }
    None
}

/// C# 正则 `\b\w*GlobalMetadataHeader\s*->\s*version\s*==\s*(?<metadata>\d+)` 的手写等价：
/// 找到 `GlobalMetadataHeader` 后按序跳过空白、要求 `->`、`version`、`==`，再读数字。
fn find_version_assert(text: &str) -> Option<i32> {
    let mut search_from = 0;
    while let Some(offset) = text[search_from..].find("GlobalMetadataHeader") {
        let mut rest = &text[search_from + offset + "GlobalMetadataHeader".len()..];
        rest = skip_whitespace(rest);
        if let Some(after) = rest.strip_prefix("->") {
            let after = skip_whitespace(after);
            if let Some(after) = after.strip_prefix("version") {
                let after = skip_whitespace(after);
                if let Some(after) = after.strip_prefix("==") {
                    let after = skip_whitespace(after);
                    let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
                    if !digits.is_empty() {
                        if let Ok(version) = digits.parse::<i32>() {
                            return Some(version);
                        }
                    }
                }
            }
        }
        search_from += offset + 1;
    }
    None
}

fn skip_whitespace(text: &str) -> &str {
    text.trim_start_matches(|c: char| c.is_whitespace())
}

fn find_library_root(source_root: &Path) -> Result<PathBuf, UnitySourceCatalogError> {
    let candidates = [
        source_root.to_path_buf(),
        source_root.join("libil2cpp"),
        source_root.join("libil2cpp-master").join("libil2cpp"),
    ];
    for candidate in candidates.iter().filter(|path| path.is_dir()) {
        if !enumerate_directories(candidate, "Unity_")?.is_empty() {
            return Ok(candidate.clone());
        }
    }
    Err(UnitySourceCatalogError::LibraryRootNotFound(
        source_root.to_string_lossy().into_owned(),
    ))
}

fn find_version_reference(source_root: &Path, library_root: &Path) -> Option<String> {
    let parent = library_root.parent();
    let grandparent = parent.and_then(|path| path.parent());
    let mut candidates: Vec<PathBuf> = vec![source_root.join("IL2CPP_Version.md")];
    if let Some(parent) = parent {
        candidates.push(parent.join("IL2CPP_Version.md"));
    }
    if let Some(grandparent) = grandparent {
        candidates.push(grandparent.join("IL2CPP_Version.md"));
    }
    candidates
        .into_iter()
        .find(|path| path.is_file())
        .map(|path| path.to_string_lossy().into_owned())
}

fn enumerate_directories(
    directory: &Path,
    prefix: &str,
) -> Result<Vec<PathBuf>, UnitySourceCatalogError> {
    let mut out: Vec<PathBuf> = Vec::new();
    for entry in std::fs::read_dir(directory)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            let name = file_name(&path);
            if prefix == "*" || name.starts_with(prefix) {
                out.push(path);
            }
        }
    }
    Ok(out)
}

fn enumerate_file_names(directory: &Path) -> Result<Vec<String>, UnitySourceCatalogError> {
    let mut out: Vec<String> = Vec::new();
    for entry in std::fs::read_dir(directory)? {
        let entry = entry?;
        if entry.path().is_file() {
            out.push(file_name(&entry.path()));
        }
    }
    Ok(out)
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default()
}

fn separator_count(path: &str) -> usize {
    path.chars().filter(|c| *c == '\\' || *c == '/').count()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_table_row() {
        assert_eq!(
            parse_table_row("  | 2022.3.62f2 | 29 |"),
            Some(("2022.3.62f2".to_owned(), 29))
        );
        assert_eq!(parse_table_row("| x | 29 |"), None);
        assert_eq!(parse_table_row("nope"), None);
    }

    #[test]
    fn finds_version_assert() {
        assert_eq!(find_version_assert("ig_global->version == 27;"), None);
        assert_eq!(
            find_version_assert("xGlobalMetadataHeader -> version == 29"),
            Some(29)
        );
        assert_eq!(
            find_version_assert("GlobalMetadataHeader\n->\nversion==\n31"),
            Some(31)
        );
    }
}
