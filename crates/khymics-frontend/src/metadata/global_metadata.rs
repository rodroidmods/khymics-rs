//! Port of `Khymics.Decompiler/Metadata/GlobalMetadata.cs`.
//!
//! Parses the table directory of `global-metadata.dat`. Every offset/length check
//! from the C# is preserved; malformed input yields [`BinaryImageError`], never a panic.

use indexmap::IndexMap;

use khymics_core::model::DiagnosticBag;

use super::BinaryImageError;
use super::global_metadata_models::{GlobalMetadataTable, StringLiteralLayout};
use crate::binary::little_endian_view::LittleEndianView;

/// `GlobalMetadata.ExpectedSanity`.
pub const EXPECTED_SANITY: u32 = 0xFAB1_1BAF;
const STRICT_ALIGNMENT_GAP: i32 = 16;
const RELAXED_ALIGNMENT_GAP: i32 = 4096;

const KNOWN_TABLE_NAMES: &[&str] = &[
    "stringLiteral",
    "stringLiteralData",
    "string",
    "events",
    "properties",
    "methods",
    "parameterDefaultValues",
    "fieldDefaultValues",
    "fieldAndParameterDefaultValueData",
    "fieldMarshaledSizes",
    "parameters",
    "fields",
    "genericParameters",
    "genericParameterConstraints",
    "genericContainers",
    "nestedTypes",
    "interfaces",
    "vtableMethods",
    "interfaceOffsets",
    "typeDefinitions",
    "images",
    "assemblies",
    "fieldRefs",
    "referencedAssemblies",
    "attributeData",
    "attributeDataRange",
    "unresolvedIndirectCallParameterTypes",
    "unresolvedIndirectCallParameterRanges",
    "windowsRuntimeTypeNames",
    "windowsRuntimeStrings",
    "exportedTypeDefinitions",
];

const V27_TABLE_NAMES: &[&str] = &[
    "stringLiteral",
    "stringLiteralData",
    "string",
    "events",
    "properties",
    "methods",
    "parameterDefaultValues",
    "fieldDefaultValues",
    "fieldAndParameterDefaultValueData",
    "fieldMarshaledSizes",
    "parameters",
    "fields",
    "genericParameters",
    "genericParameterConstraints",
    "genericContainers",
    "nestedTypes",
    "interfaces",
    "vtableMethods",
    "interfaceOffsets",
    "typeDefinitions",
    "images",
    "assemblies",
    "fieldRefs",
    "referencedAssemblies",
    "attributesInfo",
    "attributeTypes",
    "unresolvedIndirectCallParameterTypes",
    "unresolvedIndirectCallParameterRanges",
    "windowsRuntimeTypeNames",
    "windowsRuntimeStrings",
    "exportedTypeDefinitions",
];

const V24_TABLE_NAMES: &[&str] = &[
    "stringLiteral",
    "stringLiteralData",
    "string",
    "events",
    "properties",
    "methods",
    "parameterDefaultValues",
    "fieldDefaultValues",
    "fieldAndParameterDefaultValueData",
    "fieldMarshaledSizes",
    "parameters",
    "fields",
    "genericParameters",
    "genericParameterConstraints",
    "genericContainers",
    "nestedTypes",
    "interfaces",
    "vtableMethods",
    "interfaceOffsets",
    "typeDefinitions",
    "images",
    "assemblies",
    "metadataUsageLists",
    "metadataUsagePairs",
    "fieldRefs",
    "referencedAssemblies",
    "attributesInfo",
    "attributeTypes",
    "unresolvedIndirectCallParameterTypes",
    "unresolvedIndirectCallParameterRanges",
    "windowsRuntimeTypeNames",
    "exportedTypeDefinitions",
];

const V108_EXTRA: &[&str] = &[
    "methodSpecsOnGenericType",
    "genericMethodSpecsOnType",
    "methodSpecs",
    "genericMethodFunctionsDefinitions",
    "genericMethodFunctionsDefinitionsWithAdjustor",
    "invokerIndices",
    "rgctxRanges",
    "rgctxValues",
    "staticConstructorTypeIndices",
];

fn v106_table_names() -> Vec<String> {
    let mut names: Vec<String> = KNOWN_TABLE_NAMES.iter().map(|s| (*s).to_string()).collect();
    let at = KNOWN_TABLE_NAMES
        .iter()
        .position(|name| *name == "typeDefinitions")
        .expect("typeDefinitions present")
        + 1;
    names.insert(at, "typeInlineArrays".to_string());
    names
}

fn v108_table_names() -> Vec<String> {
    let mut names = v106_table_names();
    names.extend(V108_EXTRA.iter().map(|s| (*s).to_string()));
    names
}

fn v24_with_winrt_strings_table_names() -> Vec<String> {
    let mut names: Vec<String> = V24_TABLE_NAMES.iter().map(|s| (*s).to_string()).collect();
    let at = names.len() - 1;
    names.insert(at, "windowsRuntimeStrings".to_string());
    names
}

/// `GlobalMetadata`.
pub struct GlobalMetadata {
    pub(super) view: LittleEndianView,
    pub(super) tables_by_name: IndexMap<String, GlobalMetadataTable>,
    pub(super) source_name: String,
    pub(super) version: i32,
    pub(super) directory_stride: i32,
    pub(super) tables: Vec<GlobalMetadataTable>,
    pub(super) diagnostics: DiagnosticBag,
    pub(super) literal_layout: std::sync::OnceLock<Option<StringLiteralLayout>>,
}

struct DirectoryCandidate {
    stride: i32,
    tables: Vec<GlobalMetadataTable>,
}

impl GlobalMetadata {
    /// `GlobalMetadata.Parse`.
    pub fn parse(data: &[u8], source_name: &str) -> Result<Self, BinaryImageError> {
        let view = LittleEndianView::from_bytes(data.to_vec());
        let diagnostics = DiagnosticBag::new();

        let sanity = view.u32(0, "metadata sanity")?;
        if sanity != EXPECTED_SANITY {
            return Err(BinaryImageError::invalid_data(format!(
                "不是 global-metadata.dat：sanity=0x{sanity:08X}。"
            )));
        }

        let version = view.i32(4, "metadata version")?;
        if !(24..=255).contains(&version) {
            return Err(BinaryImageError::invalid_data(format!(
                "global metadata version 不合理：{version}。"
            )));
        }

        if version > 108 {
            diagnostics.warn(
                "METADATA_VERSION_NEW",
                format!("metadata version {version} 高于已知版本 108；仅接受目录自洽的事实。"),
                None,
            );
        }

        let mut candidates = parse_directory_candidates(&view, version, STRICT_ALIGNMENT_GAP);
        if candidates.is_empty() {
            candidates = parse_directory_candidates(&view, version, RELAXED_ALIGNMENT_GAP);
        }

        if candidates.is_empty() {
            return Err(BinaryImageError::invalid_data(
                "global metadata 表目录不满足两字段或三字段布局约束。",
            ));
        }

        if candidates.len() != 1 {
            return Err(BinaryImageError::invalid_data(
                "global metadata 表目录同时匹配多种布局，拒绝选择不确定结果。",
            ));
        }

        let selected = candidates.remove(0);
        let directory_stride = selected.stride;
        let tables = selected.tables;
        let tables_by_name: IndexMap<String, GlobalMetadataTable> = tables
            .iter()
            .map(|table| (table.name.clone(), table.clone()))
            .collect();

        if version >= 38 && directory_stride != 3 {
            diagnostics.warn(
                "METADATA_DIRECTORY_LEGACY",
                format!(
                    "metadata version {version} 使用两字段目录；已按内容约束接受，但未假定其等同标准 v38+/v39。"
                ),
                None,
            );
        } else if version < 38 && directory_stride == 3 {
            diagnostics.warn(
                "METADATA_DIRECTORY_NEW",
                format!("metadata version {version} 使用三字段目录；第三字段只保留为原始事实。"),
                None,
            );
        }

        Ok(Self {
            view,
            tables_by_name,
            source_name: source_name.to_string(),
            version,
            directory_stride,
            tables,
            diagnostics,
            literal_layout: std::sync::OnceLock::new(),
        })
    }

    /// `GlobalMetadata.Load`.
    pub fn load(path: &std::path::Path) -> Result<Self, BinaryImageError> {
        let data = std::fs::read(path)?;
        let source_name = std::path::absolute(path)
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|_| path.to_string_lossy().into_owned());
        Self::parse(&data, &source_name)
    }

    pub fn source_name(&self) -> &str {
        &self.source_name
    }

    pub fn version(&self) -> i32 {
        self.version
    }

    pub fn directory_stride(&self) -> i32 {
        self.directory_stride
    }

    pub fn tables(&self) -> &[GlobalMetadataTable] {
        &self.tables
    }

    pub fn table_names() -> &'static [&'static str] {
        KNOWN_TABLE_NAMES
    }

    pub fn diagnostics(&self) -> &DiagnosticBag {
        &self.diagnostics
    }

    pub fn data(&self) -> &[u8] {
        self.view.memory()
    }

    pub fn try_get_table(&self, name: &str) -> Option<&GlobalMetadataTable> {
        self.tables_by_name.get(name)
    }

    pub fn get_table(&self, name: &str) -> Result<&GlobalMetadataTable, BinaryImageError> {
        self.tables_by_name
            .get(name)
            .ok_or_else(|| BinaryImageError::invalid_data(format!("metadata 中没有表“{name}”。")))
    }

    pub fn get_table_slice(&self, name: &str) -> Result<&[u8], BinaryImageError> {
        let table = self.get_table(name)?;
        self.view.slice_memory(
            table.offset as u64,
            table.size as u64,
            &format!("metadata 表 {name}"),
        )
    }

    pub fn try_get_table_slice(&self, name: &str) -> Result<Option<&[u8]>, BinaryImageError> {
        let Some(table) = self.tables_by_name.get(name) else {
            return Ok(None);
        };
        self.view
            .slice_memory(
                table.offset as u64,
                table.size as u64,
                &format!("metadata 表 {name}"),
            )
            .map(Some)
    }

    /// `StringAt`.
    pub fn string_at(&self, index: i32) -> Option<String> {
        let table = self.tables_by_name.get("string")?;
        if index < 0 || index >= table.size {
            return None;
        }

        let offset = table.offset.checked_add(index)?;
        let end = table.end().ok()?;
        self.view
            .read_utf8_cstring(
                offset as u64,
                end as u64,
                table.size - index,
                "metadata 字符串",
            )
            .ok()
    }
}

fn parse_directory_candidates(
    view: &LittleEndianView,
    version: i32,
    max_alignment_gap: i32,
) -> Vec<DirectoryCandidate> {
    let mut candidates = Vec::with_capacity(2);
    for stride in [2, 3] {
        if let Some(candidate) = try_parse_directory(view, version, stride, max_alignment_gap) {
            candidates.push(candidate);
        }
    }
    candidates
}

fn select_table_names(view: &LittleEndianView, version: i32, stride: i32) -> Vec<String> {
    if version <= 24 {
        let first_offset = if view.length() >= 12 {
            view.i32(8, "first table offset").unwrap_or(0)
        } else {
            0
        };
        let inferred = if first_offset > 8 && (first_offset - 8) % (stride * 4) == 0 {
            (first_offset - 8) / (stride * 4)
        } else {
            0
        };
        let with_winrt = v24_with_winrt_strings_table_names();
        if inferred == with_winrt.len() as i32 {
            return with_winrt;
        }
        let base: Vec<String> = V24_TABLE_NAMES.iter().map(|s| (*s).to_string()).collect();
        let _ = inferred == base.len() as i32;
        return base;
    }

    if version < 29 {
        return V27_TABLE_NAMES.iter().map(|s| (*s).to_string()).collect();
    }

    let inferred_count = if view.length() >= 12 {
        match view.i32(8, "first table offset") {
            Ok(first_off) if first_off > 8 && (first_off - 8) % (stride * 4) == 0 => {
                (first_off - 8) / (stride * 4)
            }
            _ => 0,
        }
    } else {
        0
    };

    let known = KNOWN_TABLE_NAMES
        .iter()
        .map(|s| (*s).to_string())
        .collect::<Vec<_>>();
    let v106 = v106_table_names();
    let v108 = v108_table_names();

    let base = if inferred_count == v108.len() as i32 {
        v108
    } else if inferred_count == v106.len() as i32 && version >= 38 {
        v106
    } else if inferred_count == known.len() as i32 && version < 108 {
        known
    } else if version >= 108 {
        v108_table_names()
    } else if version >= 106 {
        v106_table_names()
    } else {
        KNOWN_TABLE_NAMES.iter().map(|s| (*s).to_string()).collect()
    };

    if version >= 38 && inferred_count > base.len() as i32 && inferred_count <= 64 {
        let mut builder = base;
        let mut extra = builder.len() as i32;
        while extra < inferred_count {
            builder.push(format!("extensionTable{extra}"));
            extra += 1;
        }
        return builder;
    }

    base
}

fn try_parse_directory(
    view: &LittleEndianView,
    version: i32,
    stride: i32,
    max_alignment_gap: i32,
) -> Option<DirectoryCandidate> {
    let table_names = select_table_names(view, version, stride);
    let header_bytes_i64 = 8i64 + table_names.len() as i64 * stride as i64 * 4;
    if header_bytes_i64 > i32::MAX as i64 {
        return None;
    }
    let header_bytes = header_bytes_i64 as i32;
    let view_length = view.length() as i64;
    if header_bytes as i64 > view_length {
        return None;
    }

    let mut tables = Vec::with_capacity(table_names.len());
    let mut cursor = 8i32;
    let mut previous_end = header_bytes;
    for (index, name) in table_names.iter().enumerate() {
        let offset = view.i32(cursor as u64, "metadata table offset").ok()?;
        let size = view.i32((cursor + 4) as u64, "metadata table size").ok()?;
        let mut extras = Vec::with_capacity((stride - 2).max(0) as usize);
        for field in 2..stride {
            extras.push(
                view.i32((cursor + field * 4) as u64, "metadata table extra")
                    .ok()?,
            );
        }

        if offset < header_bytes
            || size < 0
            || (offset as i64) > view_length
            || (size as i64) > view_length - offset as i64
        {
            return None;
        }

        if index == 0 {
            let first_gap = offset - header_bytes;
            let limit = if max_alignment_gap == STRICT_ALIGNMENT_GAP {
                0
            } else {
                max_alignment_gap
            };
            if first_gap < 0 || first_gap > limit {
                return None;
            }
        }

        let gap = offset - previous_end;
        if gap < 0 || gap > max_alignment_gap {
            return None;
        }

        if stride == 3 {
            let count = extras[0];
            if count < 0 || (size == 0 && count != 0) || count > size {
                return None;
            }
        }

        tables.push(GlobalMetadataTable::new(
            index as i32,
            name.clone(),
            offset,
            size,
            extras,
        ));
        previous_end = offset.checked_add(size)?;
        cursor += stride * 4;
    }

    if view_length - previous_end as i64 > max_alignment_gap as i64 {
        return None;
    }

    Some(DirectoryCandidate { stride, tables })
}
