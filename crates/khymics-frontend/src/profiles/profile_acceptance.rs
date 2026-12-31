//! Port of `Khymics.Decompiler/Profiles/ProfileAcceptance.cs`。
//!
//! 注：这与验证侧的 `SourceRecallMetrics` 不是同一个类型。此处是「画像能否
//! 按事实（Fact）使用」的验收：metadata/Unity 版本、registration 指针图、
//! 已知类型链、`Il2CppObject` 布局与目标实测偏移全部通过才升 Fact。

use std::collections::BTreeMap;

use khymics_core::evidence::EvidenceConfidence;
use khymics_core::model::TargetAbi;

use super::compiled_layout_lookup::CompiledLayoutLookup;
use super::source_profile_models::SourceProfileBundle;

/// C# `ProfileAcceptanceInput` 记录。
#[derive(Clone, Debug)]
pub struct ProfileAcceptanceInput {
    pub target_unity_version: String,
    pub target_metadata_version: i32,
    pub abi: TargetAbi,
    pub registration_pointer_graph_valid: bool,
    pub known_type_chain_valid: bool,
    pub observed_offsets: Option<BTreeMap<String, u64>>,
}

impl ProfileAcceptanceInput {
    pub fn new(
        target_unity_version: impl Into<String>,
        target_metadata_version: i32,
        abi: TargetAbi,
        registration_pointer_graph_valid: bool,
        known_type_chain_valid: bool,
    ) -> Self {
        Self {
            target_unity_version: target_unity_version.into(),
            target_metadata_version,
            abi,
            registration_pointer_graph_valid,
            known_type_chain_valid,
            observed_offsets: None,
        }
    }

    pub fn with_observed_offsets(mut self, observed_offsets: BTreeMap<String, u64>) -> Self {
        self.observed_offsets = Some(observed_offsets);
        self
    }
}

/// C# `ProfileAcceptanceCheck` 记录。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProfileAcceptanceCheck {
    pub id: String,
    pub passed: bool,
    pub required_for_fact: bool,
    pub message: String,
}

impl ProfileAcceptanceCheck {
    pub fn new(
        id: impl Into<String>,
        passed: bool,
        required_for_fact: bool,
        message: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            passed,
            required_for_fact,
            message: message.into(),
        }
    }
}

/// C# `ProfileAcceptanceResult` 记录。`AcceptedAsFact` 在 C# 是计算属性，
/// Rust 版为 [`ProfileAcceptanceResult::accepted_as_fact`] 方法。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProfileAcceptanceResult {
    pub confidence: EvidenceConfidence,
    pub checks: Vec<ProfileAcceptanceCheck>,
}

impl ProfileAcceptanceResult {
    pub fn accepted_as_fact(&self) -> bool {
        self.confidence == EvidenceConfidence::Fact
    }
}

/// Mirrors `ProfileAcceptance`（C# 静态类）。C# 的 `ArgumentNullException`
/// 在 Rust 侧由不可空的引用类型天然排除。
pub struct ProfileAcceptance;

impl ProfileAcceptance {
    pub fn evaluate(
        profile: &SourceProfileBundle,
        input: &ProfileAcceptanceInput,
    ) -> ProfileAcceptanceResult {
        let mut checks: Vec<ProfileAcceptanceCheck> = Vec::new();
        let mut add = |id: &str, passed: bool, required: bool, message: String| {
            checks.push(ProfileAcceptanceCheck::new(id, passed, required, message));
        };

        add(
            "metadata-version",
            profile.metadata_version == input.target_metadata_version,
            true,
            format!(
                "profile metadata {}，目标 {}",
                profile.metadata_version, input.target_metadata_version
            ),
        );
        add(
            "unity-version",
            profile.unity_version == input.target_unity_version,
            true,
            format!(
                "profile Unity {}，目标 {}",
                profile.unity_version, input.target_unity_version
            ),
        );
        add(
            "registration-graph",
            input.registration_pointer_graph_valid,
            true,
            "CodeRegistration/MetadataRegistration 计数与指针图".to_owned(),
        );
        add(
            "known-type-chain",
            input.known_type_chain_valid,
            true,
            "已知类型、名称和方法表指针链".to_owned(),
        );

        validate_object_layout(profile, &input.abi, &mut add);
        validate_observed_offsets(profile, input.observed_offsets.as_ref(), &mut add);

        let required_failed = checks
            .iter()
            .any(|check| check.required_for_fact && !check.passed);
        let confidence = if required_failed {
            EvidenceConfidence::Candidate
        } else {
            EvidenceConfidence::Fact
        };
        ProfileAcceptanceResult { confidence, checks }
    }
}

fn validate_object_layout(
    profile: &SourceProfileBundle,
    abi: &TargetAbi,
    add: &mut impl FnMut(&str, bool, bool, String),
) {
    let Some(layout) = CompiledLayoutLookup::find(Some(&profile.compiled_layouts), "Il2CppObject")
    else {
        add(
            "object-layout",
            false,
            true,
            "profile 尚未导入 Clang 实测 Il2CppObject 布局".to_owned(),
        );
        return;
    };

    // C# `checked((ulong)(abi.PointerSize * 2))`：int 乘法溢出即抛，Rust 侧
    // 以 i64 计算，结果不合法时按「校验失败」处理（不可能出现在真实 ABI 上）。
    let expected_size: Option<u64> = i64::try_from(abi.pointer_size)
        .ok()
        .and_then(|size| size.checked_mul(2))
        .and_then(|value| u64::try_from(value).ok());
    let pointer = u64::try_from(abi.pointer_size).unwrap_or(u64::MAX);
    let valid = expected_size.is_some_and(|expected| layout.size >= expected)
        && CompiledLayoutLookup::try_offset(Some(layout), "monitor") == Some(pointer)
        && (CompiledLayoutLookup::try_offset(Some(layout), "klass") == Some(0)
            || CompiledLayoutLookup::try_offset(Some(layout), "vtable") == Some(0));
    add(
        "object-layout",
        valid,
        true,
        format!(
            "Il2CppObject size={}，目标指针宽度={}",
            layout.size, abi.pointer_size
        ),
    );
}

fn validate_observed_offsets(
    profile: &SourceProfileBundle,
    observed: Option<&BTreeMap<String, u64>>,
    add: &mut impl FnMut(&str, bool, bool, String),
) {
    let Some(observed) = observed.filter(|observed| !observed.is_empty()) else {
        add(
            "observed-offsets",
            false,
            true,
            "目标 binary 未提供布局偏移交叉验证".to_owned(),
        );
        return;
    };

    for (key, expected) in observed {
        let separator = key.find('.');
        let valid = separator.is_some_and(|separator| {
            separator > 0
                && CompiledLayoutLookup::try_offset(
                    CompiledLayoutLookup::find(Some(&profile.compiled_layouts), &key[..separator]),
                    &key[separator + 1..],
                ) == Some(*expected)
        });
        add(
            &format!("offset:{key}"),
            valid,
            true,
            format!("{key} 目标偏移 0x{expected:X}"),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profiles::source_profile_json::SourceProfileJson;
    use crate::profiles::source_profile_models::{ClangTypeLayout, schemas};
    use indexmap::IndexMap;

    fn profile() -> SourceProfileBundle {
        let mut fields: IndexMap<String, u64> = IndexMap::new();
        fields.insert("klass".to_owned(), 0);
        fields.insert("monitor".to_owned(), 8);
        let mut layouts: IndexMap<String, ClangTypeLayout> = IndexMap::new();
        layouts.insert(
            "Il2CppObject".to_owned(),
            ClangTypeLayout { size: 16, fields },
        );
        SourceProfileBundle {
            schema: schemas::BUNDLE.to_owned(),
            unity_version: "2022.3.62".to_owned(),
            metadata_version: 29,
            source_hash: String::new(),
            layout: crate::profiles::source_profile_models::LayoutProfile {
                header_paths: Vec::new(),
                structs: Vec::new(),
            },
            metadata: crate::profiles::source_profile_models::MetadataProfile {
                version_source_path: String::new(),
                header_name: String::new(),
                header_path: String::new(),
                header_fields: Vec::new(),
                sections: Vec::new(),
            },
            registration: crate::profiles::source_profile_models::RegistrationProfile {
                header_paths: Vec::new(),
                structs: Vec::new(),
            },
            helper: crate::profiles::source_profile_models::HelperProfile {
                codegen_epoch: String::new(),
                header_paths: Vec::new(),
                helpers: Vec::new(),
                vm_implementations: Vec::new(),
            },
            changes: crate::profiles::source_profile_models::AdjacentChangeProfile {
                previous_unity_version: None,
                next_unity_version: None,
                introduced: Vec::new(),
                removed: Vec::new(),
            },
            content_hash: String::new(),
            compiled_layouts: layouts,
        }
    }

    #[test]
    fn accepts_matching_profile_with_observed_offsets() {
        let mut observed = BTreeMap::new();
        observed.insert("Il2CppObject.monitor".to_owned(), 8u64);
        let input = ProfileAcceptanceInput::new("2022.3.62", 29, TargetAbi::aapcs64(), true, true)
            .with_observed_offsets(observed);
        let result = ProfileAcceptance::evaluate(&profile(), &input);
        assert!(result.accepted_as_fact());
        assert!(result.checks.iter().all(|check| check.passed));
    }

    #[test]
    fn candidate_when_layout_missing_or_offsets_absent() {
        let mut bundle = profile();
        bundle.compiled_layouts.clear();
        let _ = SourceProfileJson::with_content_hash(&bundle);
        let input = ProfileAcceptanceInput::new("2022.3.62", 29, TargetAbi::aapcs64(), true, true);
        let result = ProfileAcceptance::evaluate(&bundle, &input);
        assert!(!result.accepted_as_fact());
        assert!(
            result
                .checks
                .iter()
                .any(|check| check.id == "object-layout" && !check.passed)
        );
        assert!(
            result
                .checks
                .iter()
                .any(|check| check.id == "observed-offsets" && !check.passed)
        );
    }
}
