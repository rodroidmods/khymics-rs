//! Unity IL2CPP source profiles. Mirrors `Khymics.Decompiler/Profiles`.
//!
//! Data models, compiled-layout lookup, C++/clang parsers, profile
//! generation/catalog/resolution, fingerprinting, and acceptance checks
//! (complete port of the C# folder as of 2026-12-14).

pub mod clang_probe_generator;
pub mod clang_probe_result_parser;
pub mod codegen_helper_parser;
pub mod compiled_layout_lookup;
pub mod cpp_struct_parser;
pub mod cpp_text;
pub mod effect_keyword_detector;
pub mod il2cpp_runtime_layout;
pub mod portable_registration_layout;
pub mod profile_acceptance;
pub mod profile_change_detector;
pub mod profile_fingerprint;
pub mod runtime_structure_model;
pub mod source_file_inventory;
pub mod source_profile_catalog;
pub mod source_profile_generator;
pub mod source_profile_json;
pub mod source_profile_models;
pub mod source_profile_resolver;
pub mod target_registration_acceptance;
pub mod unity_source_catalog;
pub mod unity_version_comparer;
pub mod vm_effect_analyzer;

pub use compiled_layout_lookup::CompiledLayoutLookup;
pub use il2cpp_runtime_layout::{
    DelegateInvokeLayout, Il2CppRuntimeLayout, InterfaceDispatchLayout, MethodInfoInvokeLayout,
};
pub use runtime_structure_model::{
    RuntimeStructure, RuntimeStructureMember, RuntimeStructureModel,
};
pub use source_profile_models::{
    AdjacentChangeProfile, ClangTypeLayout, CodegenHelperProfile, CppFieldProfile,
    CppStructProfile, HelperProfile, LayoutProfile, MetadataProfile, MetadataSectionProfile,
    ProfileError, ProfileFeatureChange, RegistrationProfile, SourceProfileBundle,
    SourceProfileScanResult, VersionRange, VmImplementationProfile, schemas,
};
