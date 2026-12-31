//! Port of `Khymics.Decompiler/Profiles/SourceProfileGenerator.cs`
//!（含同文件末尾的 `ReadOnlyListExtensions`）。
//!
//! 从一批 libil2cpp 源码叶子反推画像：结构、元数据头段表、codegen helper 与
//! VM 实现的副作用，再叠加相邻版本的特征增减与可移植 registration 布局。
//!
//! 兄弟模块均已落盘，按其真实签名调用：
//! `UnitySourceCatalog::{new, get_required_version}`（错误
//! [`UnitySourceCatalogError`]）、`CppStructParser::parse_file`、
//! `CodegenHelperParser::parse`、`VmEffectAnalyzer::analyze`（三者均为 `io::Result`）、
//! `ProfileChangeDetector::apply`、`PortableRegistrationLayout::attach`，以及
//! `source_file_inventory` / `source_profile_json`。

use std::collections::{BTreeSet, HashSet};
use std::path::{Path, PathBuf};

use super::codegen_helper_parser::CodegenHelperParser;
use super::cpp_struct_parser::CppStructParser;
use super::portable_registration_layout::PortableRegistrationLayout;
use super::profile_change_detector::ProfileChangeDetector;
use super::source_file_inventory::{SourceFileInventory, SourceFileInventoryError};
use super::source_profile_json::{SourceProfileJson, SourceProfileJsonError};
use super::source_profile_models::{
    AdjacentChangeProfile, CppFieldProfile, CppStructProfile, HelperProfile, LayoutProfile,
    MetadataProfile, MetadataSectionProfile, RegistrationProfile, SourceProfileBundle,
    SourceProfileScanResult, schemas,
};
use super::unity_source_catalog::{
    UnitySourceCatalog, UnitySourceCatalogError, UnitySourceVersion,
};
use super::vm_effect_analyzer::VmEffectAnalyzer;

const REGISTRATION_NAMES: &[&str] = &[
    "Il2CppCodeRegistration",
    "Il2CppMetadataRegistration",
    "Il2CppCodeGenModule",
    "Il2CppCodeGenOptions",
    "Il2CppDebuggerMetadataRegistration",
];

/// C# 抛出的 `InvalidDataException` / `DirectoryNotFoundException` 与文件 IO
/// 失败的 Rust 面。
#[derive(Debug, thiserror::Error)]
pub enum SourceProfileGeneratorError {
    #[error("{0}")]
    InvalidData(String),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] SourceProfileJsonError),
    #[error(transparent)]
    Inventory(#[from] SourceFileInventoryError),
    #[error(transparent)]
    Catalog(#[from] UnitySourceCatalogError),
}

fn invalid_data(message: impl Into<String>) -> SourceProfileGeneratorError {
    SourceProfileGeneratorError::InvalidData(message.into())
}

/// C# 同文件的 `ReadOnlyListExtensions.IndexOf<T>`（值相等比较，未找到返回 `None`）。
pub fn index_of<T: PartialEq>(values: &[T], value: &T) -> Option<usize> {
    values.iter().position(|item| item == value)
}

/// Mirrors `SourceProfileGenerator`。
pub struct SourceProfileGenerator {
    struct_parser: CppStructParser,
    helper_parser: CodegenHelperParser,
    effect_analyzer: VmEffectAnalyzer,
}

impl Default for SourceProfileGenerator {
    fn default() -> Self {
        Self::new()
    }
}

impl SourceProfileGenerator {
    pub fn new() -> Self {
        Self {
            struct_parser: CppStructParser::new(),
            helper_parser: CodegenHelperParser::new(),
            effect_analyzer: VmEffectAnalyzer::new(),
        }
    }

    /// C# `Generate(sourceRoot, unityVersion)`。
    pub fn generate(
        &self,
        source_root: &Path,
        unity_version: &str,
    ) -> Result<SourceProfileBundle, SourceProfileGeneratorError> {
        let catalog = UnitySourceCatalog::new(&source_root.to_string_lossy())?;
        let version = catalog.get_required_version(unity_version)?.clone();
        let index = index_of(&catalog.versions, &version).ok_or_else(|| {
            invalid_data(format!(
                "未找到 Unity {unity_version} 的 libil2cpp 源码目录。"
            ))
        })?;
        let current = self.build_raw(&catalog, &version)?;
        let previous = if index > 0 {
            Some(self.build_raw(&catalog, &catalog.versions[index - 1])?)
        } else {
            None
        };
        let next = if index + 1 < catalog.versions.len() {
            Some(self.build_raw(&catalog, &catalog.versions[index + 1])?)
        } else {
            None
        };
        Ok(PortableRegistrationLayout::attach(
            &ProfileChangeDetector::apply(&current, previous.as_ref(), next.as_ref()),
        ))
    }

    /// C# `Scan(sourceRoot)`：全量叶子一次扫完，相邻特征按序回填。
    pub fn scan(
        &self,
        source_root: &Path,
    ) -> Result<SourceProfileScanResult, SourceProfileGeneratorError> {
        let catalog = UnitySourceCatalog::new(&source_root.to_string_lossy())?;
        let mut raw: Vec<SourceProfileBundle> = Vec::with_capacity(catalog.versions.len());
        for version in catalog.versions.clone() {
            raw.push(self.build_raw(&catalog, &version)?);
        }

        let mut profiles: Vec<SourceProfileBundle> = Vec::with_capacity(raw.len());
        for index in 0..raw.len() {
            let previous = if index > 0 {
                Some(&raw[index - 1])
            } else {
                None
            };
            let next = if index + 1 < raw.len() {
                Some(&raw[index + 1])
            } else {
                None
            };
            profiles.push(PortableRegistrationLayout::attach(
                &ProfileChangeDetector::apply(&raw[index], previous, next),
            ));
        }

        Ok(SourceProfileScanResult {
            schema: schemas::SCAN.to_owned(),
            profiles,
        })
    }

    /// C# `BuildRaw`：单个源码叶子的原始画像（布局/元数据头/registration/helper 四块）。
    fn build_raw(
        &self,
        catalog: &UnitySourceCatalog,
        version: &UnitySourceVersion,
    ) -> Result<SourceProfileBundle, SourceProfileGeneratorError> {
        let _ = catalog;
        let leaf = PathBuf::from(&version.directory_path);
        let files = SourceFileInventory::discover(&leaf)?;
        let parsed_structs = self.parse_structs(&files.layout_headers, &leaf)?;
        let metadata_header = self.required_metadata_header(&files.metadata_header, &leaf)?;
        let mut registration_structs = self
            .struct_parser
            .parse_file(
                &files.registration_header,
                &SourceProfileJson::relative(&leaf, Path::new(&files.registration_header)),
            )?
            .into_iter()
            .filter(|item| {
                REGISTRATION_NAMES.contains(&item.name.as_str())
                    || item.name.ends_with("Registration")
            })
            .collect::<Vec<_>>();
        registration_structs.sort_by(|left, right| left.name.cmp(&right.name));

        let metadata_header_name = metadata_header.name.clone();
        let mut layout_structs = parsed_structs
            .into_iter()
            .filter(|item| {
                item.name != metadata_header_name
                    && !REGISTRATION_NAMES.contains(&item.name.as_str())
                    && !item.name.ends_with("Registration")
            })
            .collect::<Vec<_>>();
        layout_structs.sort_by(|left, right| {
            left.name
                .cmp(&right.name)
                .then_with(|| left.source_path.cmp(&right.source_path))
        });

        let codegen_headers = relative_paths(&leaf, &files.codegen_headers);
        let mut vm_sources: Vec<String> = files.vm_implementations.clone();
        vm_sources.extend(files.codegen_implementations.iter().cloned());
        let helper_profile = HelperProfile {
            codegen_epoch: files.codegen_epoch.clone(),
            header_paths: codegen_headers,
            helpers: self.helper_parser.parse(
                &files.codegen_headers,
                &files.codegen_implementations,
                &leaf,
            )?,
            vm_implementations: self.effect_analyzer.analyze(&vm_sources, &leaf)?,
        };

        let evidence_paths: Vec<PathBuf> =
            files.evidence_files().iter().map(PathBuf::from).collect();
        let bundle = SourceProfileBundle {
            schema: schemas::BUNDLE.to_owned(),
            unity_version: version.unity_version.clone(),
            metadata_version: version.metadata_version,
            source_hash: SourceProfileJson::compute_source_hash(&leaf, &evidence_paths)?,
            layout: LayoutProfile {
                header_paths: relative_paths(&leaf, &files.layout_headers),
                structs: layout_structs,
            },
            metadata: MetadataProfile {
                version_source_path: SourceProfileJson::relative(
                    &leaf,
                    Path::new(&version.version_evidence_path),
                ),
                header_name: metadata_header.name.clone(),
                header_path: metadata_header.source_path.clone(),
                header_fields: metadata_header.fields.clone(),
                sections: metadata_sections(&metadata_header.fields),
            },
            registration: RegistrationProfile {
                header_paths: relative_paths(&leaf, &[files.registration_header.clone()]),
                structs: registration_structs,
            },
            helper: helper_profile,
            changes: AdjacentChangeProfile {
                previous_unity_version: None,
                next_unity_version: None,
                introduced: Vec::new(),
                removed: Vec::new(),
            },
            content_hash: String::new(),
            compiled_layouts: Default::default(),
        };
        Ok(SourceProfileJson::with_content_hash(&bundle))
    }

    /// C# `ParseStructs`：多头文件合并、按结构身份去重（取首个）。
    fn parse_structs(
        &self,
        headers: &[String],
        leaf: &Path,
    ) -> Result<Vec<CppStructProfile>, SourceProfileGeneratorError> {
        let mut seen: HashSet<String> = HashSet::new();
        let mut result: Vec<CppStructProfile> = Vec::new();
        for path in headers {
            let parsed = self
                .struct_parser
                .parse_file(path, &SourceProfileJson::relative(leaf, Path::new(path)))?;
            for item in parsed {
                if seen.insert(struct_identity(&item)) {
                    result.push(item);
                }
            }
        }
        Ok(result)
    }

    /// C# `RequiredMetadataHeader`：在元数据头文件里找 GlobalMetadataHeader
    /// 结构体（字段最多者）；找不到抛 `InvalidDataException`。
    fn required_metadata_header(
        &self,
        header_path: &str,
        leaf: &Path,
    ) -> Result<CppStructProfile, SourceProfileGeneratorError> {
        let parsed = self.struct_parser.parse_file(
            header_path,
            &SourceProfileJson::relative(leaf, Path::new(header_path)),
        )?;
        let mut best: Option<CppStructProfile> = None;
        for item in parsed.into_iter().filter(|item| {
            item.name == "Il2CppGlobalMetadataHeader" || item.name == "GlobalMetadataHeader"
        }) {
            match &best {
                Some(current) if current.fields.len() >= item.fields.len() => {}
                _ => best = Some(item),
            }
        }
        best.ok_or_else(|| {
            invalid_data(format!(
                "无法解析 {header_path} 中的 GlobalMetadataHeader。"
            ))
        })
    }
}

/// C# `MetadataSections`：`XxxOffset` + `XxxCount`/`XxxSize` 配对成段；
/// 没有这种配对时（Unity 6000.3+ 三字段目录）按 `SectionMetadata` 成员直接成段。
fn metadata_sections(fields: &[CppFieldProfile]) -> Vec<MetadataSectionProfile> {
    let names: HashSet<&str> = fields.iter().map(|field| field.name.as_str()).collect();
    let mut sections: Vec<MetadataSectionProfile> = Vec::new();
    for offset in fields.iter().filter(|field| field.name.ends_with("Offset")) {
        let name = offset.name.strip_suffix("Offset").unwrap_or(&offset.name);
        let count_name = format!("{name}Count");
        let size_name = format!("{name}Size");
        if names.contains(count_name.as_str()) {
            sections.push(MetadataSectionProfile {
                name: name.to_owned(),
                offset_field: offset.name.clone(),
                length_field: count_name,
                length_kind: "count".to_owned(),
            });
        } else if names.contains(size_name.as_str()) {
            sections.push(MetadataSectionProfile {
                name: name.to_owned(),
                offset_field: offset.name.clone(),
                length_field: size_name,
                length_kind: "size".to_owned(),
            });
        }
    }

    // Unity 6000.3+ (md38/39/106/107/108+) 使用三字段
    // `Il2CppSectionMetadata { offset, size, count }` 成员直接表示表段。
    if sections.is_empty() {
        for field in fields {
            if field.r#type.contains("SectionMetadata")
                || field.declaration.contains("SectionMetadata")
            {
                sections.push(MetadataSectionProfile {
                    name: field.name.clone(),
                    offset_field: format!("{}.offset", field.name),
                    length_field: format!("{}.size", field.name),
                    length_kind: "section".to_owned(),
                });
            }
        }
    }

    sections.sort_by(|left, right| left.name.cmp(&right.name));
    sections
}

/// C# `RelativePaths`：相对化、去重、按序。
fn relative_paths(root: &Path, paths: &[String]) -> Vec<String> {
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut result: Vec<String> = Vec::new();
    for path in paths {
        let relative = SourceProfileJson::relative(root, Path::new(path));
        if seen.insert(relative.clone()) {
            result.push(relative);
        }
    }
    result.sort();
    result
}

/// C# `StructIdentity`：`Name\0SourcePath\0` + 字段声明以 `\0` 连接。
fn struct_identity(item: &CppStructProfile) -> String {
    let mut identity = format!("{}\0{}\0", item.name, item.source_path);
    for (index, field) in item.fields.iter().enumerate() {
        if index > 0 {
            identity.push('\0');
        }
        identity.push_str(&field.declaration);
    }
    identity
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field(name: &str) -> CppFieldProfile {
        CppFieldProfile {
            ordinal: 0,
            name: name.to_owned(),
            r#type: "uint32_t".to_owned(),
            declaration: format!("uint32_t {name};"),
            array_extent: None,
            bit_width: None,
            union_group: None,
            nested_fields: None,
        }
    }

    #[test]
    fn metadata_sections_pairs_offset_with_count() {
        let fields = vec![
            field("imagesOffset"),
            field("imagesCount"),
            field("typesOffset"),
            field("typesSize"),
        ];
        let sections = metadata_sections(&fields);
        assert_eq!(sections.len(), 2);
        assert_eq!(sections[0].name, "images");
        assert_eq!(sections[0].length_kind, "count");
        assert_eq!(sections[1].length_kind, "size");
    }

    #[test]
    fn metadata_sections_falls_back_to_section_metadata_members() {
        let mut section_field = field("images");
        section_field.r#type = "Il2CppSectionMetadata".to_owned();
        let sections = metadata_sections(&[section_field]);
        assert_eq!(sections.len(), 1);
        assert_eq!(sections[0].length_kind, "section");
        assert_eq!(sections[0].offset_field, "images.offset");
    }

    #[test]
    fn index_of_uses_value_equality() {
        assert_eq!(
            index_of(&["a".to_owned(), "b".to_owned()], &"b".to_owned()),
            Some(1)
        );
        assert_eq!(index_of(&["a".to_owned()], &"z".to_owned()), None);
    }
}
