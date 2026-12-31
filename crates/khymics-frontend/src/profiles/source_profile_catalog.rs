//! Port of `Khymics.Decompiler/Profiles/SourceProfileCatalog.cs`。
//!
//! 自动发现并按目标二进制不变量挑选最佳 Unity 2020–6000 源码画像
//!（`*.profile.json`）：无需人工指定 profile 路径，按 metadata 版本精确度、
//! 类初始化偏移指纹（`ProfileFingerprint`）、与 `RegistrationDiscovery` +
//! `TargetRegistrationAcceptance` 指针图验收自动闭环选出唯一吻合画像。
//!
//! `RegistrationReader` / `RegistrationDiscovery` 已落盘
//!（`crate::metadata::registration_reader` / `registration_discovery`），
//! [`SourceProfileCatalog::select_best`] 直接使用规范类型，与 C# 同形。
//!
//! NOTE(port) — `AppContext.BaseDirectory`：Rust 侧以 `std::env::current_exe` 的
//! 父目录等价；环境变量 `IL2CPP_PROFILE_DIR` 与向上遍历 `artifacts/profiles/`、
//! `profiles/` 的顺序与 C# 相同。

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use khymics_core::evidence::EvidenceConfidence;

use crate::binary::elf_image::ElfImage;
use crate::metadata::fact_models::RegistrationTable;
use crate::metadata::global_metadata::GlobalMetadata;
use crate::metadata::registration_discovery::RegistrationDiscovery;
use crate::metadata::registration_reader::RegistrationReader;

use super::il2cpp_runtime_layout::Il2CppRuntimeLayout;
use super::portable_registration_layout::PortableRegistrationLayout;
use super::profile_fingerprint::ProfileFingerprint;
use super::source_profile_json::SourceProfileJson;
use super::source_profile_models::{SourceProfileBundle, schemas};
use super::target_registration_acceptance::TargetRegistrationAcceptance;
use super::unity_version_comparer::UnityVersionComparer;

/// C# `SourceProfileCatalog.Selection` 记录的 Rust 面。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Selection {
    pub profile: SourceProfileBundle,
    pub path: PathBuf,
    pub exact_metadata_version: bool,
    pub accepted: bool,
    pub summary: String,
}

impl Selection {
    pub fn new(
        profile: SourceProfileBundle,
        path: PathBuf,
        exact_metadata_version: bool,
        accepted: bool,
        summary: impl Into<String>,
    ) -> Self {
        Self {
            profile,
            path,
            exact_metadata_version,
            accepted,
            summary: summary.into(),
        }
    }
}

/// Mirrors `SourceProfileCatalog`（C# 静态类）。
pub struct SourceProfileCatalog;

impl SourceProfileCatalog {
    /// 按优先级定位默认画像目录：显式目录参数或环境变量 `IL2CPP_PROFILE_DIR`、
    /// 可执行程序同级 `profiles/` 目录、从当前工作目录与程序目录向上遍历查找
    /// `artifacts/profiles/`。
    pub fn find_default_profile_directory(explicit_directory: Option<&Path>) -> Option<PathBuf> {
        if let Some(directory) = explicit_directory
            && !directory.as_os_str().is_empty()
            && !directory.to_string_lossy().trim().is_empty()
            && directory.is_dir()
        {
            return Some(absolute(directory));
        }

        if let Ok(env_dir) = std::env::var("IL2CPP_PROFILE_DIR")
            && !env_dir.is_empty()
            && Path::new(&env_dir).is_dir()
        {
            return Some(absolute(Path::new(&env_dir)));
        }

        let exe_directory = std::env::current_exe()
            .ok()
            .and_then(|exe| exe.parent().map(|path| path.to_path_buf()));
        if let Some(exe_directory) = &exe_directory {
            let beside_bin = exe_directory.join("profiles");
            if has_profiles(&beside_bin) {
                return Some(absolute(&beside_bin));
            }
        }

        let mut starts: Vec<PathBuf> = Vec::new();
        if let Ok(current) = std::env::current_dir() {
            starts.push(current);
        }
        if let Some(exe_directory) = exe_directory {
            starts.push(exe_directory);
        }
        for start in starts {
            if start.as_os_str().is_empty() {
                continue;
            }
            let mut current: Option<PathBuf> = Some(absolute(&start));
            for _depth in 0..8 {
                let Some(dir) = current else { break };
                let artifacts_profiles = dir.join("artifacts").join("profiles");
                if has_profiles(&artifacts_profiles) {
                    return Some(artifacts_profiles);
                }
                let direct_profiles = dir.join("profiles");
                if has_profiles(&direct_profiles) {
                    return Some(direct_profiles);
                }
                current = dir.parent().map(|path| path.to_path_buf());
            }
        }

        None
    }

    /// 加载并校验目录内所有有效的 `*.profile.json`。
    pub fn load_all(directory: &Path) -> Vec<(SourceProfileBundle, PathBuf)> {
        if directory.as_os_str().is_empty() || !directory.is_dir() {
            return Vec::new();
        }

        let mut paths: Vec<PathBuf> = match std::fs::read_dir(directory) {
            Ok(entries) => entries
                .flatten()
                .map(|entry| entry.path())
                .filter(|path| is_profile_json(path))
                .collect(),
            Err(_) => return Vec::new(),
        };
        paths.sort_by(|left, right| left.to_string_lossy().cmp(&right.to_string_lossy()));

        let mut loaded: Vec<(SourceProfileBundle, PathBuf)> = Vec::new();
        for path in paths {
            let Ok(text) = std::fs::read_to_string(&path) else {
                continue;
            };
            let Ok(bundle) = SourceProfileJson::deserialize::<SourceProfileBundle>(&text) else {
                continue;
            };
            if bundle.schema != schemas::BUNDLE
                || !SourceProfileJson::with_content_hash(&bundle)
                    .content_hash
                    .eq_ignore_ascii_case(&bundle.content_hash)
            {
                continue;
            }
            loaded.push((bundle, absolute(&path)));
        }
        loaded
    }

    /// 在画像目录中为目标 ELF + `global-metadata.dat` 自动挑选并通过
    /// registration 验收的最佳画像。
    pub fn select_best(
        image: &ElfImage,
        metadata: &GlobalMetadata,
        type_count: i32,
        image_count: i32,
        method_starts: Option<&[u64]>,
        profile_directory: Option<&Path>,
    ) -> Option<Selection> {
        let dir = Self::find_default_profile_directory(profile_directory)?;
        let candidates = Self::load_all(&dir);
        if candidates.is_empty() {
            return None;
        }

        let mut observed_cctor: Option<i64> = None;
        let mut observed_iface_count: Option<i64> = None;
        let mut observed_depth: Option<i64> = None;
        let mut observed_rgctx_uses_data_pointer: Option<bool> = None;
        if let Some(method_starts) = method_starts {
            let mut starts: Vec<u64> = method_starts
                .iter()
                .copied()
                .filter(|addr| *addr != 0)
                .collect();
            starts.sort();
            starts.dedup();
            if !starts.is_empty() {
                observed_cctor = ProfileFingerprint::observed_class_init_offset(image, &starts);
                observed_iface_count =
                    ProfileFingerprint::observed_interface_offsets_count(image, &starts);
                observed_depth = ProfileFingerprint::observed_type_hierarchy_depth(image, &starts);
            }
        }

        // 排序策略：
        // 1. metadata 版本精确匹配优先；
        // 2. 正式稳定版（f/p/三段版本）优先于 alpha/beta 预览版；
        // 3. 若已观察到 Il2CppClass 偏移指纹（cctor / interface_offsets_count /
        //    typeHierarchyDepth），全部吻合优先；
        // 4. 按 metadata 版本距离由近及远，平局时优先同一编辑器发布线上的最近补丁。
        let target_version = metadata.version();
        let any_observed =
            observed_cctor.is_some() || observed_iface_count.is_some() || observed_depth.is_some();
        let pointer_size = image.pointer_size() as u64;
        let editor_version = observed_editor_version(image);
        let editor_family = UnityVersionComparer::family(editor_version.as_deref());
        let mut ranked: Vec<(SourceProfileBundle, PathBuf, Option<bool>)> = candidates
            .into_iter()
            .map(|(raw, path)| {
                let layout_match = if any_observed {
                    let attached =
                        PortableRegistrationLayout::attach_with_pointer_size(&raw, pointer_size);
                    let layout = Il2CppRuntimeLayout::from_profile(Some(&attached));
                    Some(ProfileFingerprint::matches_observed_layout(
                        layout.as_ref(),
                        observed_cctor,
                        observed_iface_count,
                        observed_depth,
                        None,
                        None,
                    ))
                } else {
                    None
                };
                (raw, path, layout_match)
            })
            .collect();
        ranked.sort_by(|left, right| {
            (right.0.metadata_version == target_version)
                .cmp(&(left.0.metadata_version == target_version))
                .then_with(|| {
                    UnityVersionComparer::is_stable_release(Some(&right.0.unity_version)).cmp(
                        &UnityVersionComparer::is_stable_release(Some(&left.0.unity_version)),
                    )
                })
                .then_with(|| right.2.unwrap_or(false).cmp(&left.2.unwrap_or(false)))
                .then_with(|| {
                    (left.0.metadata_version - target_version)
                        .abs()
                        .cmp(&(right.0.metadata_version - target_version).abs())
                })
                .then_with(|| {
                    let left_distance = editor_family_distance(
                        editor_family.as_deref(),
                        editor_version.as_deref(),
                        &left.0.unity_version,
                    );
                    let right_distance = editor_family_distance(
                        editor_family.as_deref(),
                        editor_version.as_deref(),
                        &right.0.unity_version,
                    );
                    left_distance.cmp(&right_distance)
                })
                .then_with(|| {
                    UnityVersionComparer::compare(
                        Some(&right.0.unity_version),
                        Some(&left.0.unity_version),
                    )
                })
        });

        let mut accepted_layout_match: Option<Selection> = None;
        let mut accepted_mismatch: Option<Selection> = None;
        let mut fallback_valid: Option<Selection> = None;
        let mut sampled_module_fallback = false;
        for (raw_profile, path, _layout_match) in &ranked {
            let attached =
                PortableRegistrationLayout::attach_with_pointer_size(raw_profile, pointer_size);
            let exact = attached.metadata_version == target_version;
            let confidence = if exact {
                EvidenceConfidence::Fact
            } else {
                EvidenceConfidence::Candidate
            };
            let reader = RegistrationReader::new(image, &attached, confidence);
            let Ok(discovered) = RegistrationDiscovery::discover_with_confidence(
                image, &attached, type_count, confidence,
            ) else {
                // C# catch（InvalidData/Argument/IndexOutOfRange/Overflow）：
                // 当前候选布局不匹配目标二进制，继续尝试下一候选。
                continue;
            };
            let mut failures: Vec<String> = Vec::new();
            if !reader.validate_pointer_graph(
                &discovered.code.value,
                &discovered.metadata.value,
                &mut failures,
            ) {
                continue;
            }

            // 无 script.json 时，首次通过指针图验证即可从 CodeGenModule 采样方法
            // 入口与 RGCTX 形态，立即量出目标真实的 Il2CppClass 偏移指纹（cctor /
            // interface_offsets_count / typeHierarchyDepth）与 RGCTX 形态
            //（2020.3 8B 内联 vs 2021.1+ 16B 指针），避免错选同 metadata 版本的相邻大版本。
            if let Some(modules) = discovered
                .code
                .value
                .code_gen_modules
                .filter(|table| table.count > 0)
            {
                if !sampled_module_fallback
                    && (observed_cctor.is_none()
                        || observed_iface_count.is_none()
                        || observed_depth.is_none())
                {
                    let sampled = sample_method_pointers(image, &reader, &modules, 2000);
                    if !sampled.is_empty() {
                        sampled_module_fallback = true;
                        if observed_cctor.is_none() {
                            observed_cctor =
                                ProfileFingerprint::observed_class_init_offset(image, &sampled);
                        }
                        if observed_iface_count.is_none() {
                            observed_iface_count =
                                ProfileFingerprint::observed_interface_offsets_count(image, &sampled);
                        }
                        if observed_depth.is_none() {
                            observed_depth =
                                ProfileFingerprint::observed_type_hierarchy_depth(image, &sampled);
                        }
                    }
                }

                if observed_rgctx_uses_data_pointer.is_none() {
                    observed_rgctx_uses_data_pointer =
                        ProfileFingerprint::observed_rgctx_uses_data_pointer(
                            image, &reader, &modules,
                        );
                }
            }

            let acceptance = TargetRegistrationAcceptance::evaluate(
                metadata,
                &discovered.code.value,
                &discovered.metadata.value,
                true,
                type_count,
                image_count,
            );
            let layout_matches = ProfileFingerprint::matches_observed_layout(
                Il2CppRuntimeLayout::from_profile(Some(&attached)).as_ref(),
                observed_cctor,
                observed_iface_count,
                observed_depth,
                ProfileFingerprint::profile_rgctx_uses_data_pointer(Some(&attached)),
                observed_rgctx_uses_data_pointer,
            );
            let code_layout_native_match = discovered
                .code
                .value
                .generic_method_pointers
                .is_some_and(|table| table.count > 0)
                && !discovered.code.evidence.items().iter().any(|item| {
                    &*item.rule_id == "registration.discovery.codegen-modules"
                        || &*item.rule_id == "registration.discovery.codegen-modules-recovered"
                });
            let mut summary = format!(
                "Auto-selected profile {} (md{}, target md{}, acceptance={}",
                attached.unity_version,
                attached.metadata_version,
                target_version,
                if acceptance.accepted() {
                    format!("pass({}/{})", acceptance.passed(), acceptance.checked())
                } else {
                    format!("partial({}/{})", acceptance.passed(), acceptance.checked())
                }
            );
            if let Some(editor_version) = &editor_version {
                summary.push_str(&format!("，editor={editor_version}"));
            }
            if let Some(observed) = observed_cctor {
                summary.push_str(&format!("，cctor=0x{observed:X}"));
            }
            if let Some(observed) = observed_iface_count {
                summary.push_str(&format!("，ifaceCnt={observed}"));
            }
            if let Some(observed) = observed_depth {
                summary.push_str(&format!("，depth={observed}"));
            }
            if let Some(observed) = observed_rgctx_uses_data_pointer {
                summary.push_str(&format!(
                    "，rgctxPtr={}",
                    if observed { "True" } else { "False" }
                ));
            }
            summary.push('）');

            let selection = Selection::new(
                raw_profile.clone(),
                path.clone(),
                exact,
                acceptance.accepted(),
                summary,
            );
            if exact && acceptance.accepted() && layout_matches {
                return Some(selection);
            }
            if acceptance.accepted() && layout_matches && code_layout_native_match {
                return Some(selection);
            }
            if acceptance.accepted() && layout_matches {
                if accepted_layout_match.is_none() {
                    accepted_layout_match = Some(selection);
                }
            } else if acceptance.accepted() {
                if accepted_mismatch.is_none() {
                    accepted_mismatch = Some(selection);
                }
            } else if fallback_valid.is_none() {
                fallback_valid = Some(selection);
            }
        }

        if let Some(selection) = accepted_layout_match {
            return Some(selection);
        }
        if let Some(selection) = accepted_mismatch {
            return Some(selection);
        }
        if let Some(selection) = fallback_valid {
            return Some(selection);
        }

        // 若目标缺乏可自动发现的 registration（例如极端裁剪样本），回退到
        // metadata 版本最接近的画像以便绑定 dynsym helper。
        let (nearest_profile, nearest_path, _) =
            ranked.into_iter().next().expect("non-empty checked");
        Some(Selection::new(
            nearest_profile.clone(),
            nearest_path,
            nearest_profile.metadata_version == target_version,
            false,
            format!(
                "Falling back to profile {} by nearest metadata version (md{}, target md{})",
                nearest_profile.unity_version, nearest_profile.metadata_version, target_version
            ),
        ))
    }
}

fn editor_family_distance(
    editor_family: Option<&str>,
    editor_version: Option<&str>,
    profile_version: &str,
) -> i64 {
    match (editor_family, editor_version) {
        (Some(family), Some(editor))
            if UnityVersionComparer::family(Some(profile_version)).as_deref() == Some(family) =>
        {
            UnityVersionComparer::distance(Some(editor), Some(profile_version))
        }
        _ => i64::MAX,
    }
}

fn observed_editor_version(image: &ElfImage) -> Option<String> {
    let mut observed: Option<String> = None;
    for section in &image.sections {
        if !matches!(
            section.name.as_str(),
            ".rodata" | ".rdata" | "__cstring"
        ) || section.flags & 0x2 == 0
            || section.section_type == crate::binary::elf_models::ElfSectionType::NO_BITS
            || section.size > i32::MAX as u64
        {
            continue;
        }
        let Ok(bytes) = image.read_section(section) else {
            continue;
        };
        let marker = b"libil2cpp";
        let mut cursor = 0usize;
        while cursor + marker.len() <= bytes.len() {
            let Some(relative) = find_bytes(&bytes[cursor..], marker) else {
                break;
            };
            let start = cursor + relative;
            cursor = start + marker.len();
            if cursor == bytes.len()
                || !matches!(bytes[cursor], b'/' | b'\\')
            {
                continue;
            }

            let prefix_start = start.saturating_sub(96);
            let prefix = &bytes[prefix_start..start];
            let after_nul = prefix
                .iter()
                .rposition(|byte| *byte == 0)
                .map(|index| index + 1)
                .unwrap_or(0);
            let path = String::from_utf8_lossy(&prefix[after_nul..]).replace('\\', "/");
            let Some(version) = editor_version_from_path(&path) else {
                continue;
            };
            if observed.as_ref().is_some_and(|existing| *existing != version) {
                return None;
            }
            observed = Some(version);
        }
    }

    observed.or_else(|| {
        let source_name = image.source_name();
        observed_editor_version_from_assets(source_name)
    })
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|window| window == needle)
}

fn editor_version_from_path(path: &str) -> Option<String> {
    const SUFFIXES: [&str; 3] = [
        "/Editor/Data/il2cpp/",
        "/Unity.app/Contents/il2cpp/",
        "/Unity.app/Contents/Resources/Scripting/il2cpp/",
    ];
    let mut body = None;
    for suffix in SUFFIXES {
        if let Some(stripped) = path.strip_suffix(suffix) {
            body = Some(stripped);
            break;
        }
    }
    let mut body = body?;
    if let Some(index) = body.rfind('c') {
        let tail = &body[index + 1..];
        if !tail.is_empty() && tail.bytes().all(|byte| byte.is_ascii_digit()) {
            body = &body[..index];
        }
    }
    let start = body.rfind('/').map(|index| index + 1).unwrap_or(0);
    let version = &body[start..];
    if !is_editor_version_token(version) {
        return None;
    }
    Some(version.to_owned())
}

fn is_editor_version_token(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut pos = 0usize;
    let mut digit_count = 0usize;
    while pos < bytes.len() && bytes[pos].is_ascii_digit() {
        digit_count += 1;
        pos += 1;
    }
    if digit_count != 4 || bytes.get(pos) != Some(&b'.') {
        return false;
    }
    pos += 1;
    for _segment in 0..2 {
        let mut count = 0usize;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() {
            count += 1;
            pos += 1;
        }
        if !(1..=3).contains(&count) {
            return false;
        }
        if _segment == 0 {
            if bytes.get(pos) != Some(&b'.') {
                return false;
            }
            pos += 1;
        }
    }
    if pos >= bytes.len() || !matches!(bytes[pos], b'a' | b'b' | b'f' | b'p') {
        return false;
    }
    pos += 1;
    let mut build_count = 0usize;
    while pos < bytes.len() && bytes[pos].is_ascii_digit() {
        build_count += 1;
        pos += 1;
    }
    (1..=3).contains(&build_count) && pos == bytes.len()
}

fn observed_editor_version_from_assets(source_name: &str) -> Option<String> {
    if source_name.trim().is_empty() {
        return None;
    }
    let directory = std::path::absolute(source_name).ok()?.parent()?.to_path_buf();
    if directory.as_os_str().is_empty() || !directory.is_dir() {
        return None;
    }

    for hint_name in ["unity-version.txt", "UnityVersion.txt", "unity_version.txt"] {
        let hint_path = directory.join(hint_name);
        if !hint_path.is_file() {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&hint_path) else {
            continue;
        };
        for line in text.lines() {
            let candidate = line.trim();
            if UnityVersionComparer::is_version(candidate) {
                return Some(candidate.to_owned());
            }
        }
    }

    let managers = directory.join("globalgamemanagers");
    if managers.is_file()
        && let Some(version) = observed_version_from_text_file(&managers, false)
    {
        return Some(version);
    }

    let unity = directory.join("libunity.so");
    if unity.is_file()
        && let Some(version) = observed_version_from_text_file(&unity, true)
    {
        return Some(version);
    }

    None
}

fn observed_version_from_text_file(path: &Path, stable_only: bool) -> Option<String> {
    let file = File::open(path).ok()?;
    let mut buffer = Vec::new();
    file.take(4 * 1024 * 1024).read_to_end(&mut buffer).ok()?;

    let mut counts: HashMap<String, usize> = HashMap::new();
    let mut cursor = 0usize;
    while cursor < buffer.len() {
        if buffer[cursor].is_ascii_digit()
            && (cursor == 0 || !buffer[cursor - 1].is_ascii_digit())
            && let Some((version, consumed)) = parse_loose_version(&buffer[cursor..])
        {
            if UnityVersionComparer::is_version(&version)
                && (!stable_only || UnityVersionComparer::is_stable_release(Some(&version)))
            {
                *counts.entry(version).or_default() += 1;
            }
            cursor += consumed.max(1);
            continue;
        }
        cursor += 1;
    }

    let mut versions: Vec<(String, usize)> = counts.into_iter().collect();
    if versions.is_empty() {
        return None;
    }
    versions.sort_by(|left, right| right.1.cmp(&left.1));
    if versions.len() > 1 && versions[0].1 == versions[1].1 {
        return None;
    }
    Some(versions[0].0.clone())
}

fn parse_loose_version(bytes: &[u8]) -> Option<(String, usize)> {
    if bytes.len() < 8
        || !(bytes[0] == b'2'
            && bytes[1] == b'0'
            && bytes[2].is_ascii_digit()
            && bytes[3].is_ascii_digit()
            && bytes[4] == b'.')
    {
        return None;
    }
    let mut pos = 5usize;
    for segment in 0..2 {
        let mut count = 0usize;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() && count < 3 {
            count += 1;
            pos += 1;
        }
        if count == 0 {
            return None;
        }
        if pos < bytes.len() && bytes[pos].is_ascii_digit() {
            return None;
        }
        if segment == 0 {
            if bytes.get(pos) != Some(&b'.') {
                return None;
            }
            pos += 1;
        }
    }

    let channel = bytes.get(pos).copied();
    let mut end = pos;
    if matches!(channel, Some(b'a' | b'b' | b'f' | b'p')) {
        let mut build_pos = pos + 1;
        let mut build_count = 0usize;
        while build_pos < bytes.len()
            && bytes[build_pos].is_ascii_digit()
            && build_count < 3
        {
            build_count += 1;
            build_pos += 1;
        }
        if build_count > 0 && !(build_pos < bytes.len() && bytes[build_pos].is_ascii_digit()) {
            end = build_pos;
        }
    }
    if end < bytes.len() && bytes[end].is_ascii_digit() {
        return None;
    }
    let version = std::str::from_utf8(&bytes[..end]).ok()?.to_owned();
    Some((version, end))
}

fn sample_method_pointers(
    image: &ElfImage,
    reader: &RegistrationReader<'_>,
    modules: &RegistrationTable,
    limit: i32,
) -> Vec<u64> {
    let mut result: Vec<u64> = Vec::new();
    let mut seen: HashSet<u64> = HashSet::new();
    let module_count = usize::min(modules.count as usize, 128);
    let pointer_size = image.pointer_size() as u64;
    for m in 0..module_count {
        if result.len() >= limit as usize {
            break;
        }
        // C# 模块级 catch（InvalidData/Overflow/ArgumentOutOfRange）：坏槽跳过。
        let Some(module_address) = (m as u64)
            .checked_mul(pointer_size)
            .and_then(|offset| modules.address.checked_add(offset))
            .and_then(|slot| image.try_read_relocated_pointer(slot))
            .filter(|address| *address != 0)
        else {
            continue;
        };
        let Ok(module) = reader.read_code_gen_module(module_address) else {
            continue;
        };
        let method_pointers = module.value.method_pointers;
        let remaining = (limit as usize).saturating_sub(result.len());
        let ptr_count = usize::min(method_pointers.count as usize, remaining);
        for i in 0..ptr_count {
            if result.len() >= limit as usize {
                break;
            }
            let Some(ptr) = (i as u64)
                .checked_mul(pointer_size)
                .and_then(|offset| method_pointers.address.checked_add(offset))
                .and_then(|slot| image.try_read_relocated_pointer(slot))
            else {
                continue;
            };
            if ptr != 0 && seen.insert(ptr) {
                result.push(ptr);
            }
        }
    }
    result
}

fn absolute(path: &Path) -> PathBuf {
    std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf())
}

fn is_profile_json(path: &Path) -> bool {
    path.file_name()
        .map(|name| name.to_string_lossy().ends_with(".profile.json"))
        .unwrap_or(false)
}

fn has_profiles(directory: &Path) -> bool {
    if !directory.is_dir() {
        return false;
    }
    match std::fs::read_dir(directory) {
        Ok(entries) => entries
            .flatten()
            .any(|entry| is_profile_json(&entry.path())),
        Err(_) => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profiles::source_profile_models::{
        AdjacentChangeProfile, HelperProfile, LayoutProfile, MetadataProfile, RegistrationProfile,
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
    fn load_all_skips_missing_directory() {
        assert!(SourceProfileCatalog::load_all(Path::new("no-such-catalog-dir")).is_empty());
    }

    #[test]
    fn has_profiles_detects_profile_files() {
        let dir = std::env::temp_dir().join(format!("khymics-catalog-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("mkdir");
        assert!(!has_profiles(&dir));
        std::fs::write(dir.join("2022.3.62.profile.json"), "{}").expect("write");
        assert!(has_profiles(&dir));
        let loaded = SourceProfileCatalog::load_all(&dir);
        assert!(loaded.is_empty(), "invalid json bundle must be skipped");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn selection_carries_fields() {
        let selection = Selection::new(
            bundle("2022.3.62", 29),
            PathBuf::from("x.profile.json"),
            true,
            false,
            "s",
        );
        assert_eq!(selection.profile.unity_version, "2022.3.62");
        assert!(selection.exact_metadata_version);
        assert!(!selection.accepted);
    }
}
