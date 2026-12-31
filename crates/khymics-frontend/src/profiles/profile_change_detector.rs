//! Port of `Khymics.Decompiler/Profiles/ProfileChangeDetector.cs`.
//!
//! 把当前画像相对相邻版本（previous/next）的结构/字段/helper 特征变化写进
//! `AdjacentChangeProfile`，并重算 content hash。

use std::collections::HashMap;

use super::source_profile_json::SourceProfileJson;
use super::source_profile_models::{
    AdjacentChangeProfile, CppFieldProfile, CppStructProfile, ProfileFeatureChange,
    SourceProfileBundle, VersionRange,
};

/// Mirrors `ProfileChangeDetector`（C# 静态类）。
pub struct ProfileChangeDetector;

#[derive(Clone, Debug)]
struct FeatureValue {
    layer: String,
    feature: String,
}

impl ProfileChangeDetector {
    /// C# `Apply(SourceProfileBundle current, SourceProfileBundle? previous, SourceProfileBundle? next)`。
    pub fn apply(
        current: &SourceProfileBundle,
        previous: Option<&SourceProfileBundle>,
        next: Option<&SourceProfileBundle>,
    ) -> SourceProfileBundle {
        let current_features = features(current);
        let previous_features: HashMap<String, FeatureValue> = match previous {
            None => HashMap::new(),
            Some(previous) => features(previous),
        };
        let next_features: Option<HashMap<String, FeatureValue>> = next.map(|next| features(next));

        let mut introduced: Vec<ProfileFeatureChange> = current_features
            .iter()
            .filter(|(key, _)| !previous_features.contains_key(*key))
            .map(|(_, value)| ProfileFeatureChange {
                layer: value.layer.clone(),
                feature: value.feature.clone(),
                interval: VersionRange {
                    after_exclusive: previous.map(|bundle| bundle.unity_version.clone()),
                    at_or_before: current.unity_version.clone(),
                },
            })
            .collect();
        sort_changes(&mut introduced);

        let mut removed: Vec<ProfileFeatureChange> = match &next_features {
            None => Vec::new(),
            Some(next_features) => current_features
                .iter()
                .filter(|(key, _)| !next_features.contains_key(*key))
                .map(|(_, value)| ProfileFeatureChange {
                    layer: value.layer.clone(),
                    feature: value.feature.clone(),
                    interval: VersionRange {
                        after_exclusive: Some(current.unity_version.clone()),
                        at_or_before: next.map(|bundle| bundle.unity_version.clone()).unwrap(),
                    },
                })
                .collect(),
        };
        sort_changes(&mut removed);

        let changes = AdjacentChangeProfile {
            previous_unity_version: previous.map(|bundle| bundle.unity_version.clone()),
            next_unity_version: next.map(|bundle| bundle.unity_version.clone()),
            introduced,
            removed,
        };
        SourceProfileJson::with_content_hash(&SourceProfileBundle {
            changes,
            ..current.clone()
        })
    }
}

fn sort_changes(changes: &mut [ProfileFeatureChange]) {
    changes.sort_by(|left, right| {
        left.layer
            .cmp(&right.layer)
            .then_with(|| left.feature.cmp(&right.feature))
    });
}

fn features(bundle: &SourceProfileBundle) -> HashMap<String, FeatureValue> {
    let mut result: HashMap<String, FeatureValue> = HashMap::new();
    add_structs(&mut result, "layout", &bundle.layout.structs);
    add_structs(&mut result, "registration", &bundle.registration.structs);

    for field in &bundle.metadata.header_fields {
        add(
            &mut result,
            "metadata",
            &format!(
                "header/{}/{}:{}",
                field.ordinal,
                field.name,
                field_shape(field)
            ),
        );
    }

    for section in &bundle.metadata.sections {
        add(
            &mut result,
            "metadata",
            &format!(
                "section/{}:{}:{}:{}",
                section.name, section.offset_field, section.length_field, section.length_kind
            ),
        );
    }

    add(
        &mut result,
        "helper",
        &format!("epoch/{}", bundle.helper.codegen_epoch),
    );
    for path in &bundle.helper.header_paths {
        add(&mut result, "helper", &format!("header/{path}"));
    }

    for helper in &bundle.helper.helpers {
        add(
            &mut result,
            "helper",
            &format!(
                "{}/{}:{}:inline={}:noreturn={}",
                helper.kind,
                helper.name,
                helper.declaration,
                csharp_bool(helper.is_inline),
                csharp_bool(helper.is_no_return)
            ),
        );
    }

    for implementation in &bundle.helper.vm_implementations {
        add(
            &mut result,
            "helper",
            &format!(
                "vm/{}@{}:{}",
                implementation.name,
                implementation.source_path,
                implementation.effects.join(",")
            ),
        );
    }

    result
}

fn add_structs(
    target: &mut HashMap<String, FeatureValue>,
    layer: &str,
    structs: &[CppStructProfile],
) {
    for structure in structs {
        for field in &structure.fields {
            add(
                target,
                layer,
                &format!(
                    "struct/{}/{}/{}:{}",
                    structure.name,
                    field.ordinal,
                    field.name,
                    field_shape(field)
                ),
            );
        }
    }
}

fn field_shape(field: &CppFieldProfile) -> String {
    let mut shape = format!(
        "{}{}",
        field.r#type,
        field.array_extent.as_deref().unwrap_or("")
    );
    if let Some(bit_width) = field.bit_width {
        shape.push_str(&format!(":{bit_width}"));
    }
    shape
}

fn add(target: &mut HashMap<String, FeatureValue>, layer: &str, feature: &str) {
    let key = format!("{layer}\0{feature}");
    target.insert(
        key,
        FeatureValue {
            layer: layer.to_owned(),
            feature: feature.to_owned(),
        },
    );
}

/// C# 插值 `$"inline={bool}"` 产出 `True`/`False`，Rust 的 `bool` 显示是小写，必须对齐。
fn csharp_bool(value: bool) -> &'static str {
    if value { "True" } else { "False" }
}
