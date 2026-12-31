//! Port of `Khymics.Decompiler/Profiles/SourceProfileResolver.cs`。
//!
//! 从已生成的源码画像里挑一份给目标游戏用。精确 Unity 版本优先，其次同一发布线，
//! 再退到 metadata 版本相同的最近叶子。选错家族会把 Il2CppClass 字段认偏，所以
//! 大版本不同只在实在没有更近叶子时才发生。

use std::path::{Path, PathBuf};

use super::source_profile_json::{SourceProfileJson, SourceProfileJsonError};
use super::source_profile_models::SourceProfileBundle;
use super::unity_version_comparer::UnityVersionComparer;

/// C# `InvalidDataException` / `DirectoryNotFoundException` / 文件 IO 失败的 Rust 面。
#[derive(Debug, thiserror::Error)]
pub enum SourceProfileResolverError {
    /// C# `InvalidDataException("没有可用的 source profile。")`。
    #[error("没有可用的 source profile。")]
    Empty,
    /// C# `ArgumentException.ThrowIfNullOrWhiteSpace(directory)`。
    #[error("画像目录不能为空。 (Parameter 'directory')")]
    InvalidDirectory,
    /// C# `DirectoryNotFoundException($"画像目录不存在：{root}")`。
    #[error("画像目录不存在：{0}")]
    DirectoryNotFound(PathBuf),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] SourceProfileJsonError),
}

/// Mirrors `SourceProfileResolver`（C# 静态类）。
pub struct SourceProfileResolver;

impl SourceProfileResolver {
    /// C# `Resolve(profiles, unityVersion, metadataVersion)`。
    /// C# 的 `ArgumentNullException.ThrowIfNull(profiles)` 在 Rust 侧由 `&[...]` 天然排除。
    pub fn resolve(
        profiles: &[SourceProfileBundle],
        unity_version: Option<&str>,
        metadata_version: Option<i32>,
    ) -> Result<SourceProfileBundle, SourceProfileResolverError> {
        if profiles.is_empty() {
            return Err(SourceProfileResolverError::Empty);
        }

        if let Some(wanted) = unity_version.filter(|version| !version.trim().is_empty()) {
            if let Some(exact) = profiles.iter().find(|item| item.unity_version == wanted) {
                return Ok(exact.clone());
            }
        }

        let mut pool: Vec<&SourceProfileBundle> = profiles.iter().collect();
        if let Some(metadata) = metadata_version {
            let matched: Vec<&SourceProfileBundle> = profiles
                .iter()
                .filter(|item| item.metadata_version == metadata)
                .collect();
            if !matched.is_empty() {
                pool = matched;
            }
        }

        let family = UnityVersionComparer::family(unity_version);
        if let Some(family) = family.as_deref() {
            let same_family: Vec<&SourceProfileBundle> = pool
                .iter()
                .copied()
                .filter(|item| {
                    UnityVersionComparer::family(Some(&item.unity_version)).as_deref()
                        == Some(family)
                })
                .collect();
            if !same_family.is_empty() {
                pool = same_family;
            }
        }

        let fallback = pool[0].unity_version.clone();
        let target: &str = unity_version.unwrap_or(&fallback);
        let mut pool = pool;
        pool.sort_by(|left, right| {
            UnityVersionComparer::distance(Some(target), Some(&left.unity_version))
                .cmp(&UnityVersionComparer::distance(
                    Some(target),
                    Some(&right.unity_version),
                ))
                .then_with(|| {
                    UnityVersionComparer::compare(
                        Some(&left.unity_version),
                        Some(&right.unity_version),
                    )
                })
        });
        Ok(pool[0].clone())
    }

    /// C# `LoadDirectory(directory)`：按路径序载入目录里全部 `*.profile.json`。
    pub fn load_directory(
        directory: &Path,
    ) -> Result<Vec<SourceProfileBundle>, SourceProfileResolverError> {
        if directory.as_os_str().is_empty() || directory.to_string_lossy().trim().is_empty() {
            return Err(SourceProfileResolverError::InvalidDirectory);
        }
        let root = absolute(directory);
        if !root.is_dir() {
            return Err(SourceProfileResolverError::DirectoryNotFound(root));
        }

        let mut paths: Vec<PathBuf> = Vec::new();
        for entry in std::fs::read_dir(&root)? {
            let entry = entry?;
            let path = entry.path();
            if is_profile_json(&path) {
                paths.push(path);
            }
        }
        paths.sort_by(|left, right| left.to_string_lossy().cmp(&right.to_string_lossy()));

        let mut profiles: Vec<SourceProfileBundle> = Vec::new();
        for path in &paths {
            let text = std::fs::read_to_string(path)?;
            profiles.push(SourceProfileJson::deserialize::<SourceProfileBundle>(
                &text,
            )?);
        }
        Ok(profiles)
    }
}

fn absolute(path: &Path) -> PathBuf {
    std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf())
}

fn is_profile_json(path: &Path) -> bool {
    path.file_name()
        .map(|name| name.to_string_lossy().ends_with(".profile.json"))
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profiles::source_profile_models::{
        AdjacentChangeProfile, HelperProfile, LayoutProfile, MetadataProfile, RegistrationProfile,
        schemas,
    };

    fn bundle(unity_version: &str, metadata_version: i32) -> SourceProfileBundle {
        SourceProfileBundle {
            schema: schemas::BUNDLE.to_owned(),
            unity_version: unity_version.to_owned(),
            metadata_version,
            source_hash: String::new(),
            layout: LayoutProfile {
                header_paths: Vec::new(),
                structs: Vec::new(),
            },
            metadata: MetadataProfile {
                version_source_path: String::new(),
                header_name: String::new(),
                header_path: String::new(),
                header_fields: Vec::new(),
                sections: Vec::new(),
            },
            registration: RegistrationProfile {
                header_paths: Vec::new(),
                structs: Vec::new(),
            },
            helper: HelperProfile {
                codegen_epoch: String::new(),
                header_paths: Vec::new(),
                helpers: Vec::new(),
                vm_implementations: Vec::new(),
            },
            changes: AdjacentChangeProfile {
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
    fn exact_version_wins() {
        let profiles = vec![bundle("2022.3.62", 31), bundle("2020.3.49", 27)];
        let picked = SourceProfileResolver::resolve(&profiles, Some("2020.3.49"), Some(31))
            .expect("resolve ok");
        assert_eq!(picked.unity_version, "2020.3.49");
    }

    #[test]
    fn metadata_pool_restricts_before_family() {
        let profiles = vec![
            bundle("2022.3.62", 31),
            bundle("2022.3.22", 31),
            bundle("2020.3.49", 27),
        ];
        let picked = SourceProfileResolver::resolve(&profiles, Some("2022.3.10"), Some(31))
            .expect("resolve ok");
        assert_eq!(picked.metadata_version, 31);
    }

    #[test]
    fn empty_pool_is_error() {
        assert!(matches!(
            SourceProfileResolver::resolve(&[], None, None),
            Err(SourceProfileResolverError::Empty)
        ));
    }
}
