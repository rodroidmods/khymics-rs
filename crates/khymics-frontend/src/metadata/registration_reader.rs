//! Port of `Khymics.Decompiler/Metadata/RegistrationReader.cs` (347 lines).
//!
//! 按 source profile 实测布局逐表读取 `Il2CppCodeRegistration` /
//! `Il2CppMetadataRegistration` / `Il2CppCodeGenModule`，每张表都建一份
//! `registration.<structure>` 证据。C# 的 `InvalidDataException` /
//! `OverflowException` / `ArgumentOutOfRangeException` 统一收成
//! [`BinaryImageError`]；C# 的 `out` 标量参数按本 crate 既有约定落为
//! `&mut` 出参（如 `metadata_usage.rs` 的 `try_decode`）。
//!
//! NOTE(port): C# 主构造 `(ElfImage, SourceProfileBundle, EvidenceConfidence)`
//! 捕获的是托管引用；Rust 落为借用字段 `&'a ElfImage` / `&'a SourceProfileBundle`，
//! `_countFields` 缓存改为 [`std::sync::Mutex`] 内 mutability，因为调用缝要求
//! `read_code_gen_module(&self, …)`。

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use khymics_core::evidence::{
    EvidenceConfidence, EvidenceRef, EvidenceSet, EvidenceSourceKind, ProvenFact,
};

use crate::binary::elf_image::ElfImage;
use crate::binary::error::BinaryImageError;
use crate::metadata::fact_models::{
    CodeGenModule, CodeRegistration, MetadataRegistration, RegistrationTable,
};
use crate::profiles::compiled_layout_lookup::CompiledLayoutLookup;
use crate::profiles::source_profile_models::{
    ClangTypeLayout, CppFieldProfile, CppStructProfile, SourceProfileBundle,
};

/// C# `MaximumRegistrationCount = 100_000_000`。
pub const MAXIMUM_REGISTRATION_COUNT: u64 = 100_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CountWidth {
    Int32,
    Int64,
    Pointer,
}

fn width_of(ty: &str) -> CountWidth {
    let normalized = ty.replace("const", "").trim().to_owned();
    if normalized.contains("64") {
        CountWidth::Int64
    } else if normalized.contains("size_t") {
        CountWidth::Pointer
    } else {
        CountWidth::Int32
    }
}

fn checked_add(left: u64, right: u64) -> Result<u64, BinaryImageError> {
    left.checked_add(right).ok_or(BinaryImageError::Overflow)
}

/// `RegistrationReader(ElfImage image, SourceProfileBundle profile, EvidenceConfidence profileConfidence)`。
pub struct RegistrationReader<'a> {
    image: &'a ElfImage,
    profile: &'a SourceProfileBundle,
    profile_confidence: EvidenceConfidence,
    count_fields: Mutex<HashMap<(String, String), Option<(u64, CountWidth)>>>,
}

impl<'a> RegistrationReader<'a> {
    pub fn new(
        image: &'a ElfImage,
        profile: &'a SourceProfileBundle,
        profile_confidence: EvidenceConfidence,
    ) -> Self {
        Self {
            image,
            profile,
            profile_confidence,
            count_fields: Mutex::new(HashMap::new()),
        }
    }

    pub fn image(&self) -> &ElfImage {
        self.image
    }

    pub fn profile(&self) -> &SourceProfileBundle {
        self.profile
    }

    pub fn profile_confidence(&self) -> EvidenceConfidence {
        self.profile_confidence
    }

    pub fn read_code_registration(
        &self,
        address: u64,
    ) -> Result<ProvenFact<CodeRegistration>, BinaryImageError> {
        let structure = self.required_struct("Il2CppCodeRegistration")?;
        let layout = self.required_layout(structure.name.as_str())?;
        let generic_methods = self.read_table(
            address,
            structure,
            layout,
            "genericMethodPointersCount",
            "genericMethodPointers",
        )?;
        // 全版本 Unity（2020–6000.6）中 genericAdjustorThunks 均无独立计数字段，与 genericMethodPointers 共享 genericMethodPointersCount。
        let generic_adjustor_thunks = match self.read_table(
            address,
            structure,
            layout,
            "genericAdjustorThunksCount",
            "genericAdjustorThunks",
        )? {
            Some(table) => Some(table),
            None => match generic_methods {
                Some(generic_methods) if generic_methods.count > 0 => self
                    .read_shared_count_table(
                        address,
                        layout,
                        "genericAdjustorThunks",
                        generic_methods.count,
                    )?,
                _ => None,
            },
        };
        let mut result = CodeRegistration::new(
            address,
            self.read_table(
                address,
                structure,
                layout,
                "reversePInvokeWrapperCount",
                "reversePInvokeWrappers",
            )?,
            generic_methods,
            self.read_table(
                address,
                structure,
                layout,
                "invokerPointersCount",
                "invokerPointers",
            )?,
            self.read_table(
                address,
                structure,
                layout,
                "codeGenModulesCount",
                "codeGenModules",
            )?,
        );
        result.generic_adjustor_thunks = generic_adjustor_thunks;
        Ok(self.fact(result, address, structure.name.as_str()))
    }

    pub fn read_metadata_registration(
        &self,
        address: u64,
    ) -> Result<ProvenFact<MetadataRegistration>, BinaryImageError> {
        let structure = self.required_struct("Il2CppMetadataRegistration")?;
        let layout = self.required_layout(structure.name.as_str())?;
        let mut result = MetadataRegistration::new(
            address,
            self.read_table(
                address,
                structure,
                layout,
                "genericClassesCount",
                "genericClasses",
            )?,
            self.read_table(
                address,
                structure,
                layout,
                "genericInstsCount",
                "genericInsts",
            )?,
            self.read_table(
                address,
                structure,
                layout,
                "genericMethodTableCount",
                "genericMethodTable",
            )?,
            self.read_table(address, structure, layout, "typesCount", "types")?,
            self.read_table(
                address,
                structure,
                layout,
                "methodSpecsCount",
                "methodSpecs",
            )?,
            self.read_table(
                address,
                structure,
                layout,
                "fieldOffsetsCount",
                "fieldOffsets",
            )?,
            self.read_table(
                address,
                structure,
                layout,
                "typeDefinitionsSizesCount",
                "typeDefinitionsSizes",
            )?,
            self.read_table(
                address,
                structure,
                layout,
                "metadataUsagesCount",
                "metadataUsages",
            )?,
        );
        result.always_init_metadata_usages = self.read_table(
            address,
            structure,
            layout,
            "alwaysInitMetadataUsagesCount",
            "alwaysInitMetadataUsages",
        )?;
        Ok(self.fact(result, address, structure.name.as_str()))
    }

    pub fn read_code_gen_module(
        &self,
        address: u64,
    ) -> Result<ProvenFact<CodeGenModule>, BinaryImageError> {
        let structure = self.required_struct("Il2CppCodeGenModule")?;
        let layout = self.required_layout(structure.name.as_str())?;
        let name_pointer = self.read_pointer_field(address, layout, "moduleName")?;
        let name = self.image.read_cstring(name_pointer, 4096)?;
        let methods = self
            .read_table(
                address,
                structure,
                layout,
                "methodPointerCount",
                "methodPointers",
            )?
            .ok_or_else(|| {
                BinaryImageError::invalid_data("Il2CppCodeGenModule 缺少 method pointer 表。")
            })?;
        // 全版本 Unity 中 Il2CppCodeGenModule.invokerIndices 均无独立计数字段，与 methodPointers 共享 methodPointerCount。
        let invoker_indices = match self.read_table(
            address,
            structure,
            layout,
            "invokerIndicesCount",
            "invokerIndices",
        )? {
            Some(table) => Some(table),
            None => {
                if methods.count > 0 {
                    self.read_shared_count_table(address, layout, "invokerIndices", methods.count)?
                } else {
                    None
                }
            }
        };
        let result = CodeGenModule::new(
            address,
            name,
            methods,
            self.read_table(
                address,
                structure,
                layout,
                "adjustorThunkCount",
                "adjustorThunks",
            )?,
            invoker_indices,
            self.read_table(
                address,
                structure,
                layout,
                "rgctxRangesCount",
                "rgctxRanges",
            )?,
            self.read_table(address, structure, layout, "rgctxsCount", "rgctxs")?,
        );
        Ok(self.fact(result, address, structure.name.as_str()))
    }

    pub fn validate_pointer_graph(
        &self,
        code: &CodeRegistration,
        metadata: &MetadataRegistration,
        failures: &mut Vec<String>,
    ) -> bool {
        validate_table(
            self.image,
            code.reverse_pinvoke_wrappers,
            "reverse P/Invoke wrappers",
            failures,
        );
        validate_table(
            self.image,
            code.generic_method_pointers,
            "generic method pointers",
            failures,
        );
        validate_table(
            self.image,
            code.generic_adjustor_thunks,
            "generic adjustor thunks",
            failures,
        );
        validate_table(
            self.image,
            code.invoker_pointers,
            "invoker pointers",
            failures,
        );
        validate_table(
            self.image,
            code.code_gen_modules,
            "codegen modules",
            failures,
        );
        validate_table(
            self.image,
            metadata.generic_classes,
            "generic classes",
            failures,
        );
        validate_table(
            self.image,
            metadata.generic_instantiations,
            "generic instantiations",
            failures,
        );
        validate_table(
            self.image,
            metadata.generic_method_table,
            "generic method table",
            failures,
        );
        validate_table(self.image, metadata.types, "types", failures);
        validate_table(self.image, metadata.method_specs, "method specs", failures);
        validate_table(
            self.image,
            metadata.field_offsets,
            "field offsets",
            failures,
        );
        validate_table(
            self.image,
            metadata.type_definition_sizes,
            "type definition sizes",
            failures,
        );
        validate_table(
            self.image,
            metadata.metadata_usages,
            "metadata usages",
            failures,
        );
        validate_table(
            self.image,
            metadata.always_init_metadata_usages,
            "always-init metadata usages",
            failures,
        );
        failures.is_empty()
    }

    /// <summary>
    /// 只读结构里一张表的计数：不读别的表、不建事实，布局里没有这个字段或地址读不到时返回 false。
    /// 按重定位逐条试 registration 基址时先用它筛——几乎每条都不是，整读一遍要读八张表、建一份证据，读不成的还抛异常。
    /// </summary>
    pub fn try_read_table_count(
        &self,
        address: u64,
        struct_name: &str,
        count_name: &str,
        count: &mut u64,
    ) -> bool {
        *count = 0;
        let known = {
            let mut cache = self
                .count_fields
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let key = (struct_name.to_owned(), count_name.to_owned());
            match cache.get(&key) {
                Some(value) => *value,
                None => {
                    let value = self.count_field(struct_name, count_name);
                    cache.insert(key, value);
                    value
                }
            }
        };

        let Some((offset, width)) = known else {
            return false;
        };
        if address > u64::MAX - offset {
            return false;
        }

        let at = address + offset;
        match width {
            CountWidth::Int64 => match self.image.try_read_uint64(at) {
                Some(value) => {
                    *count = value;
                    true
                }
                None => false,
            },
            CountWidth::Pointer => match self.image.read_relocated_pointer(at) {
                Ok(value) => {
                    *count = value;
                    true
                }
                Err(BinaryImageError::InvalidData(_)) => false,
                Err(_) => false,
            },
            CountWidth::Int32 => match self.image.try_read_uint32(at) {
                Some(value) => {
                    *count = u64::from(value);
                    true
                }
                None => false,
            },
        }
    }

    fn count_field(&self, struct_name: &str, count_name: &str) -> Option<(u64, CountWidth)> {
        let structure = self
            .profile
            .registration
            .structs
            .iter()
            .find(|item| item.name == struct_name)
            .or_else(|| {
                self.profile
                    .layout
                    .structs
                    .iter()
                    .find(|item| item.name == struct_name)
            })?;
        let field = find_struct_field(structure, count_name)?;
        let layout = match self.required_layout(structure.name.as_str()) {
            Ok(layout) => layout,
            Err(BinaryImageError::InvalidData(_)) => return None,
            Err(_) => return None,
        };
        CompiledLayoutLookup::try_offset(Some(layout), count_name)
            .map(|offset| (offset, width_of(field.r#type.as_str())))
    }

    fn read_shared_count_table(
        &self,
        address: u64,
        layout: &ClangTypeLayout,
        pointer_name: &str,
        shared_count: u64,
    ) -> Result<Option<RegistrationTable>, BinaryImageError> {
        let Some(pointer_offset) = CompiledLayoutLookup::try_offset(Some(layout), pointer_name)
        else {
            return Ok(None);
        };

        let pointer = match self
            .image
            .read_relocated_pointer(checked_add(address, pointer_offset)?)
        {
            Ok(pointer) => pointer,
            Err(BinaryImageError::InvalidData(_)) => return Ok(None),
            Err(error) => return Err(error),
        };

        if pointer == 0 {
            return Ok(None);
        }

        if !self
            .image
            .load_segments
            .iter()
            .any(|segment| segment.contains_memory_address(pointer))
        {
            return Ok(None);
        }

        Ok(Some(RegistrationTable::new(shared_count, pointer)))
    }

    fn read_table(
        &self,
        address: u64,
        structure: &CppStructProfile,
        layout: &ClangTypeLayout,
        count_name: &str,
        pointer_name: &str,
    ) -> Result<Option<RegistrationTable>, BinaryImageError> {
        let (Some(count_offset), Some(pointer_offset)) = (
            CompiledLayoutLookup::try_offset(Some(layout), count_name),
            CompiledLayoutLookup::try_offset(Some(layout), pointer_name),
        ) else {
            return Ok(None);
        };

        let field = find_struct_field(structure, count_name).ok_or_else(|| {
            BinaryImageError::invalid_data(format!(
                "{}.{count_name} 缺少源码字段描述。",
                structure.name
            ))
        })?;
        let count_address = checked_add(address, count_offset)?;
        if self
            .image
            .try_get_relocation_target(count_address)
            .is_some()
        {
            return Err(BinaryImageError::invalid_data(format!(
                "{}.{count_name} 地址 0x{count_address:X} 上存在重定位（实为指针而非计数）。",
                structure.name
            )));
        }

        let count = self.read_count(count_address, field.r#type.as_str())?;
        if count > MAXIMUM_REGISTRATION_COUNT {
            return Err(BinaryImageError::invalid_data(format!(
                "{}.{count_name}={count} 超过安全上限。",
                structure.name
            )));
        }

        let pointer = self
            .image
            .read_relocated_pointer(checked_add(address, pointer_offset)?)?;
        let table = RegistrationTable::new(count, pointer);
        if count > 0
            && !self
                .image
                .load_segments
                .iter()
                .any(|segment| segment.contains_memory_address(pointer))
        {
            return Err(BinaryImageError::invalid_data(format!(
                "{}.{pointer_name} 指针 0x{pointer:X} 不在 PT_LOAD。",
                structure.name
            )));
        }

        Ok(Some(table))
    }

    fn read_pointer_field(
        &self,
        address: u64,
        layout: &ClangTypeLayout,
        field: &str,
    ) -> Result<u64, BinaryImageError> {
        let Some(offset) = CompiledLayoutLookup::try_offset(Some(layout), field) else {
            return Err(BinaryImageError::invalid_data(format!(
                "布局中缺少字段 {field}。"
            )));
        };

        self.image
            .read_relocated_pointer(checked_add(address, offset)?)
    }

    fn read_count(&self, address: u64, ty: &str) -> Result<u64, BinaryImageError> {
        match width_of(ty) {
            CountWidth::Int64 => self.image.read_uint64(address),
            CountWidth::Pointer => self.image.read_relocated_pointer(address),
            CountWidth::Int32 => self.image.read_uint32(address).map(u64::from),
        }
    }

    fn required_struct(&self, name: &str) -> Result<&'a CppStructProfile, BinaryImageError> {
        self.profile
            .registration
            .structs
            .iter()
            .find(|item| item.name == name)
            .or_else(|| {
                self.profile
                    .layout
                    .structs
                    .iter()
                    .find(|item| item.name == name)
            })
            .ok_or_else(|| BinaryImageError::invalid_data(format!("source profile 缺少 {name}。")))
    }

    fn required_layout(&self, name: &str) -> Result<&'a ClangTypeLayout, BinaryImageError> {
        CompiledLayoutLookup::required(Some(&self.profile.compiled_layouts), name)
            .map_err(|error| BinaryImageError::invalid_data(error.to_string()))
    }

    fn fact<T>(&self, value: T, address: u64, structure: &str) -> ProvenFact<T> {
        let mut reference = EvidenceRef::new(
            EvidenceSourceKind::Registration,
            self.profile_confidence,
            format!("registration.{structure}"),
            format!("按 source profile {} 读取", self.profile.unity_version),
        );
        reference.address_start = Some(address);
        reference.address_end = None;
        reference.unity_profile = Some(Arc::from(self.profile.content_hash.as_str()));
        let evidence = EvidenceSet::new([reference]);
        ProvenFact::new(value, self.profile_confidence, evidence)
    }
}

fn find_struct_field<'a>(
    structure: &'a CppStructProfile,
    name: &str,
) -> Option<&'a CppFieldProfile> {
    if let Some(exact) = structure.fields.iter().find(|item| item.name == name) {
        return Some(exact);
    }

    let wanted = normalize_field_name(name);
    structure
        .fields
        .iter()
        .find(|item| normalize_field_name(&item.name) == wanted)
}

fn normalize_field_name(name: &str) -> String {
    name.replace('_', "").to_lowercase()
}

fn validate_table(
    image: &ElfImage,
    table: Option<RegistrationTable>,
    name: &str,
    failures: &mut Vec<String>,
) {
    let Some(table) = table else {
        return;
    };

    if table.count > MAXIMUM_REGISTRATION_COUNT {
        failures.push(format!("{name} count 超过安全上限。"));
    } else if table.count == 0 && table.address != 0 {
        failures.push(format!("{name} count 为 0 但指针非空。"));
    } else if table.count > 0
        && !image
            .load_segments
            .iter()
            .any(|segment| segment.contains_memory_address(table.address))
    {
        failures.push(format!("{name} 指针 0x{:X} 不在 PT_LOAD。", table.address));
    }
}
