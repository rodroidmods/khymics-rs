//! Profile schema constants and data models.
//!
//! Mirrors `Khymics.Decompiler/Profiles/SourceProfileModels.cs` and the `ClangTypeLayout`
//! record from `ClangProbeResultParser.cs`. JSON uses the same snake_case naming policy as
//! the C# serializer.

use indexmap::IndexMap;
use serde::{Deserialize, Serialize};

/// Schema identifiers. Mirrors `SourceProfileSchemas`.
pub mod schemas {
    pub const BUNDLE: &str = "il2cpp-source-profile/1";
    pub const SCAN: &str = "il2cpp-source-profile-scan/1";
    pub const PROBE_COMMAND: &str = "il2cpp-clang-probe-command/1";
}

#[derive(Debug, thiserror::Error)]
pub enum ProfileError {
    #[error("source profile 未导入 {0} 的 Clang 布局。")]
    MissingClangLayout(String),
}

/// A type's measured layout, as reported by the Clang probe.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClangTypeLayout {
    pub size: u64,
    #[serde(default)]
    pub fields: IndexMap<String, u64>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct SourceProfileBundle {
    pub schema: String,
    pub unity_version: String,
    pub metadata_version: i32,
    pub source_hash: String,
    pub layout: LayoutProfile,
    pub metadata: MetadataProfile,
    pub registration: RegistrationProfile,
    pub helper: HelperProfile,
    pub changes: AdjacentChangeProfile,
    pub content_hash: String,
    #[serde(default)]
    pub compiled_layouts: IndexMap<String, ClangTypeLayout>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct LayoutProfile {
    pub header_paths: Vec<String>,
    pub structs: Vec<CppStructProfile>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct MetadataProfile {
    pub version_source_path: String,
    pub header_name: String,
    pub header_path: String,
    pub header_fields: Vec<CppFieldProfile>,
    pub sections: Vec<MetadataSectionProfile>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct MetadataSectionProfile {
    pub name: String,
    pub offset_field: String,
    pub length_field: String,
    pub length_kind: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct RegistrationProfile {
    pub header_paths: Vec<String>,
    pub structs: Vec<CppStructProfile>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct HelperProfile {
    pub codegen_epoch: String,
    pub header_paths: Vec<String>,
    pub helpers: Vec<CodegenHelperProfile>,
    pub vm_implementations: Vec<VmImplementationProfile>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct CppStructProfile {
    pub name: String,
    pub source_path: String,
    pub fields: Vec<CppFieldProfile>,
    /// C++ single-inheritance base (`Il2CppArray : public Il2CppObject`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_type: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct CppFieldProfile {
    pub ordinal: i32,
    pub name: String,
    pub r#type: String,
    pub declaration: String,
    pub array_extent: Option<String>,
    pub bit_width: Option<i32>,
    /// Members of the same anonymous union share this group and overlap in storage.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub union_group: Option<i32>,
    /// A named anonymous-type member (`union { ... } data;`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nested_fields: Option<Vec<CppFieldProfile>>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct CodegenHelperProfile {
    pub name: String,
    pub kind: String,
    pub declaration: String,
    pub source_path: String,
    pub is_inline: bool,
    pub is_no_return: bool,
    pub has_body: bool,
    pub implementation_paths: Vec<String>,
    pub effects: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct VmImplementationProfile {
    pub name: String,
    pub source_path: String,
    pub effects: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct AdjacentChangeProfile {
    pub previous_unity_version: Option<String>,
    pub next_unity_version: Option<String>,
    pub introduced: Vec<ProfileFeatureChange>,
    pub removed: Vec<ProfileFeatureChange>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ProfileFeatureChange {
    pub layer: String,
    pub feature: String,
    pub interval: VersionRange,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct VersionRange {
    pub after_exclusive: Option<String>,
    pub at_or_before: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct SourceProfileScanResult {
    pub schema: String,
    pub profiles: Vec<SourceProfileBundle>,
}
