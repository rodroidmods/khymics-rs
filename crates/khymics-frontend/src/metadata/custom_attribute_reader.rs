//! Port of `Khymics.Decompiler/Metadata/CustomAttributeReader.cs`.
//!
//! 通用 IL2CPP 自定义特性解码器（对齐 `libil2cpp/metadata/CustomAttributeDataReader.cpp`
//! 与 `BlobReader.cpp`）：
//! - v29+：按 `attributeDataRange` + `attributeData` 精确解码全部构造函数实参、命名字段与命名属性；
//! - v24–v27：按 `attributesInfo` + `attributeTypes` 解码所有无参/标记特性（`[Flags]`、
//!   `[SerializeField]`、`[IsByRefLike]` 等）。
//!
//! 按 `GlobalMetadata` 弱缓存，同一镜像只构建一次索引。
//!
//! NOTE(port) — emit adapter seam (crate direction!):
//! `khymics-emit` depends on `khymics-frontend` (see `crates/khymics-emit/Cargo.toml`),
//! so this crate CANNOT implement emit traits. The emit-side adapter (to be
//! written in `khymics-emit`, wrapping an `Arc<CustomAttributeCatalog>` obtained
//! from [`CustomAttributeCatalog::read`]) should forward 1:1 to
//! `IShellAttributeCatalog` (`crates/khymics-emit/src/csharp_type_shell_emitter.rs`):
//! `has_type_attribute`, `is_by_ref_like`, `is_read_only_struct`,
//! `is_read_only_method`, `is_scoped_ref`, `is_required_member`,
//! `is_serialize_field`, `is_serialize_reference`, `is_non_serialized`,
//! `is_thread_static`, `is_sets_required_members`, `is_preserve_base_overrides`,
//! `has_method_attribute`, `has_field_attribute`, `has_parameter_attribute`,
//! `is_unmanaged_generic_parameter`, `is_extension_method`, `is_param_array`,
//! `is_param_collection`, `get_obsolete`, `get_indexer_name`,
//! `get_unmanaged_function_pointer_calling_convention`,
//! `get_marshal_as_unmanaged_type`, `get_field_offset`, `get_decimal_constant`
//! (already invariant-culture `String` here, matching the emit mirror),
//! `get_parameter_decimal_constant`, `get_inline_array_length`,
//! `get_struct_layout`, `get_fixed_buffer`, `get_dll_import`,
//! `get_async_method_builder`, `get_conditional_symbols`.
//! The emit-side decoded shapes (`DecodedStructLayout` / `DecodedDllImport` /
//! `DecodedFixedBuffer` / `CustomAttributeTypeRef` in `khymics-emit`) have
//! field-for-field identical names and types to the canonical shapes below;
//! the adapter converts by direct field copy.
//! `get_datetime_constant_ticks` / `get_parameter_datetime_constant_ticks` /
//! `try_get_state_machine_type` exist here but are not part of that emit trait.
//!
//! NOTE(port) — caching: the C# caches one catalog per `GlobalMetadata` and
//! per `Il2CppTypeGraph` with `ConditionalWeakTable`. Rust reproduces the
//! metadata-only cache with a process-wide map keyed by the metadata pointer
//! (the same accepted pattern as `metadata_member_reader.rs`; a dropped and
//! reallocated metadata at the same address could alias a stale entry in a
//! multi-metadata-per-process host). A graph-provided catalog borrows the
//! graph for its lifetime and is NOT cached: each
//! `read(metadata, model, Some(graph))` builds a fresh `Arc`. The model and
//! the `attributeData`/`attributeTypes` slices are cloned into the catalog
//! (C# holds references), so a catalog is self-contained apart from the graph.
//!
//! NOTE(port) — boxed `object?` argument values become [`CustomAttributeValue`];
//! `[DecimalConstant]` `decimal` values become invariant-culture `String`
//! (Rust has no decimal type here), formatted from the 96-bit lo/mid/hi bits
//! with the declared scale preserved.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use indexmap::{IndexMap, IndexSet};

use super::global_metadata::GlobalMetadata;
use super::il2cpp_type_graph::Il2CppTypeGraph;
use super::metadata_blob_reader::MetadataBlobReader;
use super::metadata_members::{DefinitionRange, MetadataMemberModel, MetadataTypeMembers};
use super::metadata_usage::{MetadataUsage, MetadataUsageEncoding, MetadataUsageKind};

/// 自定义特性的命名实参（字段或属性）。 C# `DecodedCustomAttributeNamedArgument`.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedCustomAttributeNamedArgument {
    pub name: String,
    pub value: CustomAttributeValue,
    pub is_property: bool,
}

impl DecodedCustomAttributeNamedArgument {
    pub fn new(name: String, value: CustomAttributeValue, is_property: bool) -> Self {
        Self {
            name,
            value,
            is_property,
        }
    }
}

/// 表示特性实参中的 `typeof(T)` 引用（对应 `IL2CPP_TYPE_IL2CPP_TYPE_INDEX`）。
/// C# `CustomAttributeTypeRef`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CustomAttributeTypeRef {
    pub type_index: i32,
}

/// 解出的 `[StructLayout]` 元数据事实。 C# `DecodedStructLayout`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DecodedStructLayout {
    pub layout_kind: i32,
    pub pack: i32,
    pub size: i32,
    pub char_set: i32,
}

/// 解出的 `[DllImport]` 元数据事实。 C# `DecodedDllImport`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedDllImport {
    pub dll_name: String,
    pub entry_point: Option<String>,
    pub calling_convention: Option<i32>,
    pub char_set: Option<i32>,
    pub exact_spelling: bool,
    pub set_last_error: bool,
}

/// 解出的 `[FixedBuffer]` 元数据事实。 C# `DecodedFixedBuffer`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DecodedFixedBuffer {
    pub element_type_index: i32,
    pub length: i32,
}

/// A decoded custom-attribute argument value. C# boxes these as `object?`;
/// the variant set mirrors every boxed type `TryReadConstantByTypeEnum` produces.
#[derive(Clone, Debug, PartialEq)]
pub enum CustomAttributeValue {
    /// A typed null (`string`/`T[]`/`typeof` with index -1, or a class/object slot).
    Null,
    Bool(bool),
    SByte(i8),
    Byte(u8),
    Char(char),
    Int16(i16),
    UInt16(u16),
    Int32(i32),
    UInt32(u32),
    Int64(i64),
    UInt64(u64),
    Single(f32),
    Double(f64),
    String(String),
    TypeRef(CustomAttributeTypeRef),
    Array(Vec<CustomAttributeValue>),
}

impl CustomAttributeValue {
    /// The `as string` view used by the C# (`attr.ConstructorArguments[0] as string`).
    pub fn as_string(&self) -> Option<&str> {
        match self {
            CustomAttributeValue::String(value) => Some(value),
            _ => None,
        }
    }

    /// `value is true`.
    pub fn is_true(&self) -> bool {
        matches!(self, CustomAttributeValue::Bool(true))
    }
}

/// 一条完整解码的自定义特性记录（覆盖 v29+ 完整 blob 实参及 v24/v27 特性类型存在性）。
/// C# `DecodedCustomAttribute`.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedCustomAttribute {
    pub attribute_type_index: i32,
    pub attribute_namespace: String,
    pub attribute_name: String,
    pub constructor_method_index: Option<i32>,
    pub constructor_arguments: Vec<CustomAttributeValue>,
    pub named_arguments: Vec<DecodedCustomAttributeNamedArgument>,
}

impl DecodedCustomAttribute {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        attribute_type_index: i32,
        attribute_namespace: String,
        attribute_name: String,
        constructor_method_index: Option<i32>,
        constructor_arguments: Vec<CustomAttributeValue>,
        named_arguments: Vec<DecodedCustomAttributeNamedArgument>,
    ) -> Self {
        Self {
            attribute_type_index,
            attribute_namespace,
            attribute_name,
            constructor_method_index,
            constructor_arguments,
            named_arguments,
        }
    }

    pub fn is(&self, namespace: &str, name: &str) -> bool {
        self.attribute_namespace == namespace && self.attribute_name == name
    }

    pub fn find_named(&self, name: &str) -> Option<&CustomAttributeValue> {
        self.named_arguments
            .iter()
            .find(|arg| arg.name == name)
            .map(|arg| &arg.value)
    }
}

const ASSEMBLY_TOKEN: u32 = 0x2000_0001;
const TYPE_ENUM_BOOLEAN: u8 = 0x02;
const TYPE_ENUM_CHAR: u8 = 0x03;
const TYPE_ENUM_I1: u8 = 0x04;
const TYPE_ENUM_U1: u8 = 0x05;
const TYPE_ENUM_I2: u8 = 0x06;
const TYPE_ENUM_U2: u8 = 0x07;
const TYPE_ENUM_I4: u8 = 0x08;
const TYPE_ENUM_U4: u8 = 0x09;
const TYPE_ENUM_I8: u8 = 0x0A;
const TYPE_ENUM_U8: u8 = 0x0B;
const TYPE_ENUM_R4: u8 = 0x0C;
const TYPE_ENUM_R8: u8 = 0x0D;
const TYPE_ENUM_STRING: u8 = 0x0E;
const TYPE_ENUM_CLASS: u8 = 0x12;
const TYPE_ENUM_GENERIC_INST: u8 = 0x15;
const TYPE_ENUM_OBJECT: u8 = 0x1C;
const TYPE_ENUM_SZ_ARRAY: u8 = 0x1D;
const TYPE_ENUM_TYPE_INDEX: u8 = 0x50;
const TYPE_ENUM_ENUM: u8 = 0x55;

fn metadata_cache() -> &'static Mutex<HashMap<usize, Arc<CustomAttributeCatalog<'static>>>> {
    static CACHE: OnceLock<Mutex<HashMap<usize, Arc<CustomAttributeCatalog<'static>>>>> =
        OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// `CustomAttributeCatalog`.
pub struct CustomAttributeCatalog<'g> {
    /// `(_metadata?.Version ?? _model.Version)`.
    version: i32,
    model: MetadataMemberModel,
    graph: Option<&'g Il2CppTypeGraph<'g>>,
    v29_ranges: HashMap<(i32, u32), (i32, i32)>,
    legacy_ranges: HashMap<(i32, u32), (i32, i32)>,
    decoded: Mutex<HashMap<(i32, u32), Vec<DecodedCustomAttribute>>>,
    type_to_image: HashMap<i32, i32>,
    byval_type_to_def: HashMap<i32, i32>,
    generic_param_image_rid: HashMap<i32, u32>,
    /// v108 method-spec index -> method-definition index map (`-1` = unresolved).
    method_spec_map: Option<Vec<i32>>,
    v29_data: Vec<u8>,
    legacy_types: Vec<u8>,
}

struct ModelLookups {
    type_to_image: HashMap<i32, i32>,
    byval_type_to_def: HashMap<i32, i32>,
    generic_param_image_rid: HashMap<i32, u32>,
}

fn range_end(range: &DefinitionRange) -> i32 {
    if range.start < 0 || range.count < 0 {
        range.start
    } else {
        range.start.saturating_add(range.count)
    }
}

fn read_u32_le(span: &[u8], offset: usize) -> Option<u32> {
    let bytes = span.get(offset..offset + 4)?;
    Some(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

fn read_i32_le(span: &[u8], offset: usize) -> Option<i32> {
    read_u32_le(span, offset).map(|value| value as i32)
}

fn read_u16_le(span: &[u8], offset: usize) -> Option<u16> {
    let bytes = span.get(offset..offset + 2)?;
    Some(u16::from_le_bytes([bytes[0], bytes[1]]))
}

impl<'g> CustomAttributeCatalog<'g> {
    /// `CustomAttributeCatalog.FromSynthetic`.
    pub fn from_synthetic(
        model: MetadataMemberModel,
        synthetic: IndexMap<(i32, u32), Vec<DecodedCustomAttribute>>,
    ) -> CustomAttributeCatalog<'static> {
        let lookups = index_model_lookups(&model);
        let version = model.version;
        let decoded: HashMap<(i32, u32), Vec<DecodedCustomAttribute>> =
            synthetic.into_iter().collect();
        CustomAttributeCatalog {
            version,
            model,
            graph: None,
            v29_ranges: HashMap::new(),
            legacy_ranges: HashMap::new(),
            decoded: Mutex::new(decoded),
            type_to_image: lookups.type_to_image,
            byval_type_to_def: lookups.byval_type_to_def,
            generic_param_image_rid: lookups.generic_param_image_rid,
            method_spec_map: None,
            v29_data: Vec::new(),
            legacy_types: Vec::new(),
        }
    }

    /// `CustomAttributeCatalog.Read`.
    pub fn read(
        metadata: &GlobalMetadata,
        model: &MetadataMemberModel,
        graph: Option<&'g Il2CppTypeGraph<'g>>,
    ) -> Arc<CustomAttributeCatalog<'g>> {
        if graph.is_none() {
            // C# `Cache.GetValue(metadata, ...)` — pointer-keyed, see module NOTE(port).
            let key = metadata as *const GlobalMetadata as usize;
            {
                let guard = metadata_cache()
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                if let Some(cached) = guard.get(&key) {
                    let cached: Arc<CustomAttributeCatalog<'static>> = Arc::clone(cached);
                    return cached;
                }
            }

            let built: Arc<CustomAttributeCatalog<'static>> =
                Arc::new(Self::build_for(metadata, model.clone(), None));
            let mut guard = metadata_cache()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.entry(key).or_insert_with(|| Arc::clone(&built));
            let cached: Arc<CustomAttributeCatalog<'static>> =
                Arc::clone(guard.get(&key).expect("catalog cache entry"));
            return cached;
        }

        // C# `GraphCache.GetValue(graph, ...)` is not reproduced for borrowed
        // graphs (see module NOTE(port)); build a fresh catalog per call.
        Arc::new(Self::build_for(metadata, model.clone(), graph))
    }

    fn build_for<'b>(
        metadata: &GlobalMetadata,
        model: MetadataMemberModel,
        graph: Option<&'b Il2CppTypeGraph<'b>>,
    ) -> CustomAttributeCatalog<'b> {
        let lookups = index_model_lookups(&model);
        let method_spec_map = build_v108_method_spec_map(metadata, &model);
        let version = metadata.version();

        let mut v29_ranges: HashMap<(i32, u32), (i32, i32)> = HashMap::new();
        let mut legacy_ranges: HashMap<(i32, u32), (i32, i32)> = HashMap::new();
        let mut v29_data: Vec<u8> = Vec::new();
        let mut legacy_types: Vec<u8> = Vec::new();

        if version >= 29 {
            if let (Some(ranges), Some(data)) = (
                metadata
                    .try_get_table_slice("attributeDataRange")
                    .ok()
                    .flatten(),
                metadata.try_get_table_slice("attributeData").ok().flatten(),
            ) {
                // Copy the slices out of the metadata before the borrows end;
                // the C# `ReadOnlyMemory<byte>` aliases the metadata buffer.
                let ranges: Vec<u8> = ranges.to_vec();
                v29_data = data.to_vec();
                let total_entries = (ranges.len() / 8) as i64;
                for image in &model.images {
                    if image.custom_attribute_start < 0 || image.custom_attribute_count <= 0 {
                        continue;
                    }

                    let end_idx = ((image.custom_attribute_start as i64)
                        + image.custom_attribute_count as i64)
                        .min(total_entries);
                    let mut index = image.custom_attribute_start as i64;
                    while index < end_idx {
                        let base = (index as usize) * 8;
                        let token = match read_u32_le(&ranges, base) {
                            Some(value) => value,
                            None => break,
                        };
                        let start = match read_u32_le(&ranges, base + 4) {
                            Some(value) => value as i32,
                            None => break,
                        };
                        let end = if index + 1 < total_entries {
                            match read_u32_le(&ranges, ((index as usize) + 1) * 8 + 4) {
                                Some(value) => value as i32,
                                None => v29_data.len() as i32,
                            }
                        } else {
                            v29_data.len() as i32
                        };
                        if start >= 0 && end <= v29_data.len() as i32 && start < end {
                            v29_ranges
                                .entry((image.index, token))
                                .or_insert((start, end));
                        }
                        index += 1;
                    }
                }
            }
        } else if let (Some(info_slice), Some(types_slice)) = (
            metadata
                .try_get_table_slice("attributesInfo")
                .ok()
                .flatten(),
            metadata
                .try_get_table_slice("attributeTypes")
                .ok()
                .flatten(),
        ) {
            legacy_types = types_slice.to_vec();
            let info_slice: Vec<u8> = info_slice.to_vec();
            // v24/v27 Il2CppCustomAttributeTypeRange = { uint32 token; int32 start; int32 count; } (12 bytes)
            let total_entries = (info_slice.len() / 12) as i64;
            for image in &model.images {
                if image.custom_attribute_start < 0 || image.custom_attribute_count <= 0 {
                    continue;
                }

                let end_idx = ((image.custom_attribute_start as i64)
                    + image.custom_attribute_count as i64)
                    .min(total_entries);
                let mut index = image.custom_attribute_start as i64;
                while index < end_idx {
                    let at = (index as usize) * 12;
                    let (token, start, count) = match (
                        read_u32_le(&info_slice, at),
                        read_i32_le(&info_slice, at + 4),
                        read_i32_le(&info_slice, at + 8),
                    ) {
                        (Some(token), Some(start), Some(count)) => (token, start, count),
                        _ => break,
                    };
                    let max_legacy = (legacy_types.len() / 4) as i32;
                    if start >= 0 && count > 0 && start < max_legacy {
                        let clamped_count = count.min((max_legacy - start).min(4096));
                        legacy_ranges
                            .entry((image.index, token))
                            .or_insert((start, clamped_count));
                    }
                    index += 1;
                }
            }
        }

        CustomAttributeCatalog {
            version,
            model,
            graph,
            v29_ranges,
            legacy_ranges,
            decoded: Mutex::new(HashMap::new()),
            type_to_image: lookups.type_to_image,
            byval_type_to_def: lookups.byval_type_to_def,
            generic_param_image_rid: lookups.generic_param_image_rid,
            method_spec_map,
            v29_data,
            legacy_types,
        }
    }

    pub fn model(&self) -> &MetadataMemberModel {
        &self.model
    }

    pub fn image_index_of_type(&self, type_definition_index: i32) -> Option<i32> {
        self.type_to_image.get(&type_definition_index).copied()
    }

    pub fn get_attributes(&self, image_index: i32, token: u32) -> Vec<DecodedCustomAttribute> {
        let key = (image_index, token);
        {
            let guard = self
                .decoded
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(cached) = guard.get(&key) {
                return cached.clone();
            }
        }

        let parsed = if let Some(&(start, end)) = self.v29_ranges.get(&key) {
            match self
                .v29_data
                .get(start.max(0) as usize..end.max(0) as usize)
            {
                Some(blob) => self.decode_v29_blob(blob),
                None => Vec::new(),
            }
        } else if let Some(&(start, count)) = self.legacy_ranges.get(&key) {
            self.decode_legacy_attributes(start, count)
        } else {
            Vec::new()
        };

        {
            let mut guard = self
                .decoded
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.insert(key, parsed.clone());
        }

        parsed
    }

    pub fn get_type_attributes(&self, type_definition_index: i32) -> Vec<DecodedCustomAttribute> {
        match (
            self.model.type_at(type_definition_index),
            self.type_to_image.get(&type_definition_index),
        ) {
            (Some(ty), Some(&image)) => self.get_attributes(image, ty.token),
            _ => Vec::new(),
        }
    }

    pub fn get_field_attributes(
        &self,
        declaring_type_index: i32,
        field_token: u32,
    ) -> Vec<DecodedCustomAttribute> {
        match self.type_to_image.get(&declaring_type_index) {
            Some(&image) => self.get_attributes(image, field_token),
            None => Vec::new(),
        }
    }

    pub fn get_method_attributes(
        &self,
        declaring_type_index: i32,
        method_token: u32,
    ) -> Vec<DecodedCustomAttribute> {
        match self.type_to_image.get(&declaring_type_index) {
            Some(&image) => self.get_attributes(image, method_token),
            None => Vec::new(),
        }
    }

    pub fn get_parameter_attributes(
        &self,
        declaring_type_index: i32,
        param_token: u32,
    ) -> Vec<DecodedCustomAttribute> {
        match self.type_to_image.get(&declaring_type_index) {
            Some(&image) => self.get_attributes(image, param_token),
            None => Vec::new(),
        }
    }

    pub fn has_type_attribute(
        &self,
        type_definition_index: i32,
        namespace: &str,
        name: &str,
    ) -> bool {
        self.get_type_attributes(type_definition_index)
            .iter()
            .any(|attr| attr.is(namespace, name))
    }

    pub fn is_by_ref_like(&self, type_definition_index: i32) -> bool {
        (self
            .model
            .type_at(type_definition_index)
            .map(|ty| self.model.version >= 29 && ty.is_by_ref_like_bit())
            .unwrap_or(false))
            || self.has_type_attribute(
                type_definition_index,
                "System.Runtime.CompilerServices",
                "IsByRefLikeAttribute",
            )
    }

    pub fn is_read_only_struct(&self, type_definition_index: i32) -> bool {
        self.has_type_attribute(
            type_definition_index,
            "System.Runtime.CompilerServices",
            "IsReadOnlyAttribute",
        )
    }

    pub fn is_read_only_method(&self, declaring_type_index: i32, method_token: u32) -> bool {
        self.get_method_attributes(declaring_type_index, method_token)
            .iter()
            .any(|attr| attr.is("System.Runtime.CompilerServices", "IsReadOnlyAttribute"))
    }

    pub fn is_scoped_ref(&self, declaring_type_index: i32, param_token: u32) -> bool {
        self.get_parameter_attributes(declaring_type_index, param_token)
            .iter()
            .any(|attr| attr.is("System.Runtime.CompilerServices", "ScopedRefAttribute"))
    }

    pub fn is_required_member(&self, declaring_type_index: i32, member_token: u32) -> bool {
        match self.type_to_image.get(&declaring_type_index) {
            Some(&image) => self
                .get_attributes(image, member_token)
                .iter()
                .any(|attr| attr.is("System.Runtime.CompilerServices", "RequiredMemberAttribute")),
            None => false,
        }
    }

    pub fn is_serialize_field(&self, declaring_type_index: i32, field_token: u32) -> bool {
        self.get_field_attributes(declaring_type_index, field_token)
            .iter()
            .any(|attr| attr.is("UnityEngine", "SerializeField"))
    }

    pub fn is_serialize_reference(&self, declaring_type_index: i32, field_token: u32) -> bool {
        self.get_field_attributes(declaring_type_index, field_token)
            .iter()
            .any(|attr| attr.is("UnityEngine", "SerializeReference"))
    }

    pub fn is_non_serialized(&self, declaring_type_index: i32, field_token: u32) -> bool {
        self.get_field_attributes(declaring_type_index, field_token)
            .iter()
            .any(|attr| attr.is("System", "NonSerializedAttribute"))
    }

    pub fn is_thread_static(&self, declaring_type_index: i32, field_token: u32) -> bool {
        self.get_field_attributes(declaring_type_index, field_token)
            .iter()
            .any(|attr| attr.is("System", "ThreadStaticAttribute"))
    }

    pub fn is_sets_required_members(&self, declaring_type_index: i32, method_token: u32) -> bool {
        self.get_method_attributes(declaring_type_index, method_token)
            .iter()
            .any(|attr| {
                attr.is(
                    "System.Diagnostics.CodeAnalysis",
                    "SetsRequiredMembersAttribute",
                )
            })
    }

    pub fn is_preserve_base_overrides(&self, declaring_type_index: i32, method_token: u32) -> bool {
        self.get_method_attributes(declaring_type_index, method_token)
            .iter()
            .any(|attr| {
                attr.is(
                    "System.Runtime.CompilerServices",
                    "PreserveBaseOverridesAttribute",
                )
            })
    }

    /// 读取方法上的 `[AsyncStateMachine(typeof(T))]`、`[IteratorStateMachine(typeof(T))]` 或
    /// `[AsyncIteratorStateMachine(typeof(T))]` 自定义特性，返回状态机类型的 `Il2CppType` 下标。
    pub fn try_get_state_machine_type(
        &self,
        declaring_type_index: i32,
        method_token: u32,
    ) -> Option<(String, i32)> {
        for attr in self.get_method_attributes(declaring_type_index, method_token) {
            if attr.attribute_namespace != "System.Runtime.CompilerServices" {
                continue;
            }
            if attr.attribute_name != "AsyncStateMachineAttribute"
                && attr.attribute_name != "IteratorStateMachineAttribute"
                && attr.attribute_name != "AsyncIteratorStateMachineAttribute"
            {
                continue;
            }
            if let Some(CustomAttributeValue::TypeRef(type_ref)) =
                attr.constructor_arguments.first()
            {
                if type_ref.type_index >= 0 {
                    return Some((attr.attribute_name.clone(), type_ref.type_index));
                }
            }
        }
        None
    }

    pub fn has_method_attribute(
        &self,
        declaring_type_index: i32,
        method_token: u32,
        namespace: &str,
        name: &str,
    ) -> bool {
        self.get_method_attributes(declaring_type_index, method_token)
            .iter()
            .any(|attr| attr.is(namespace, name))
    }

    pub fn has_field_attribute(
        &self,
        declaring_type_index: i32,
        field_token: u32,
        namespace: &str,
        name: &str,
    ) -> bool {
        self.get_field_attributes(declaring_type_index, field_token)
            .iter()
            .any(|attr| attr.is(namespace, name))
    }

    pub fn has_parameter_attribute(
        &self,
        declaring_type_index: i32,
        param_token: u32,
        namespace: &str,
        name: &str,
    ) -> bool {
        self.get_parameter_attributes(declaring_type_index, param_token)
            .iter()
            .any(|attr| attr.is(namespace, name))
    }

    pub fn has_member_attribute(
        &self,
        declaring_type_index: i32,
        member_token: u32,
        namespace: &str,
        name: &str,
    ) -> bool {
        match self.type_to_image.get(&declaring_type_index) {
            Some(&image) => self
                .get_attributes(image, member_token)
                .iter()
                .any(|attr| attr.is(namespace, name)),
            None => false,
        }
    }

    pub fn get_member_attributes(
        &self,
        declaring_type_index: i32,
        member_token: u32,
    ) -> Vec<DecodedCustomAttribute> {
        match self.type_to_image.get(&declaring_type_index) {
            Some(&image) => self.get_attributes(image, member_token),
            None => Vec::new(),
        }
    }

    /// 检查泛型形参（通过其宿主类型或成员上的自定义特性 / metadata token）是否标注了 `[IsUnmanagedAttribute]`。
    pub fn is_unmanaged_generic_parameter(
        &self,
        declaring_type_index: i32,
        generic_parameter_index: i32,
    ) -> bool {
        if generic_parameter_index < 0 {
            return false;
        }
        let image = match self.type_to_image.get(&declaring_type_index) {
            Some(&image) => image,
            None => return false,
        };

        // ECMA-335 GenericParam 表 token 为 0x2A000000 | per-image RID（按各图像内部泛型参数顺序从 1 编号，避免跨图像偏移错位）。
        let rid = self
            .generic_param_image_rid
            .get(&generic_parameter_index)
            .copied()
            .unwrap_or((generic_parameter_index + 1) as u32);
        let token = 0x2A00_0000u32 | rid;
        self.get_attributes(image, token)
            .iter()
            .any(|attr| attr.is("System.Runtime.CompilerServices", "IsUnmanagedAttribute"))
    }

    pub fn get_conditional_symbols(
        &self,
        declaring_type_index: i32,
        method_token: u32,
    ) -> Vec<String> {
        let mut result = Vec::new();
        for attr in self.get_method_attributes(declaring_type_index, method_token) {
            if !attr.is("System.Diagnostics", "ConditionalAttribute") {
                continue;
            }
            if let Some(CustomAttributeValue::String(symbol)) = attr.constructor_arguments.first() {
                if !symbol.is_empty() {
                    result.push(symbol.clone());
                }
            }
        }
        result
    }

    pub fn get_obsolete(
        &self,
        declaring_type_index: i32,
        member_token: u32,
    ) -> Option<(Option<String>, bool)> {
        let attrs = self.get_member_attributes(declaring_type_index, member_token);
        let attr = attrs
            .iter()
            .find(|attr| attr.is("System", "ObsoleteAttribute"))?;

        let message = attr
            .constructor_arguments
            .first()
            .and_then(|value| value.as_string().map(|text| text.to_string()));
        let is_error = attr
            .constructor_arguments
            .get(1)
            .map(|value| value.is_true())
            .unwrap_or(false);
        Some((message, is_error))
    }

    pub fn get_indexer_name(
        &self,
        declaring_type_index: i32,
        property_token: u32,
    ) -> Option<String> {
        let attrs = self.get_member_attributes(declaring_type_index, property_token);
        let attr = attrs
            .iter()
            .find(|attr| attr.is("System.Runtime.CompilerServices", "IndexerNameAttribute"))?;
        match attr.constructor_arguments.first() {
            Some(CustomAttributeValue::String(name)) if !name.trim().is_empty() => {
                Some(name.clone())
            }
            _ => None,
        }
    }

    pub fn get_unmanaged_function_pointer_calling_convention(
        &self,
        type_definition_index: i32,
    ) -> Option<i32> {
        let attrs = self.get_type_attributes(type_definition_index);
        let attr = attrs.iter().find(|attr| {
            attr.is(
                "System.Runtime.InteropServices",
                "UnmanagedFunctionPointerAttribute",
            )
        })?;
        try_as_int32(attr.constructor_arguments.first()?)
    }

    pub fn get_marshal_as_unmanaged_type(
        &self,
        declaring_type_index: i32,
        member_token: u32,
    ) -> Option<i32> {
        let attrs = self.get_member_attributes(declaring_type_index, member_token);
        let attr = attrs
            .iter()
            .find(|attr| attr.is("System.Runtime.InteropServices", "MarshalAsAttribute"))?;
        try_as_int32(attr.constructor_arguments.first()?)
    }

    pub fn is_extension_method(&self, declaring_type_index: i32, method_token: u32) -> bool {
        self.get_method_attributes(declaring_type_index, method_token)
            .iter()
            .any(|attr| attr.is("System.Runtime.CompilerServices", "ExtensionAttribute"))
    }

    pub fn is_param_array(&self, declaring_type_index: i32, param_token: u32) -> bool {
        self.get_parameter_attributes(declaring_type_index, param_token)
            .iter()
            .any(|attr| attr.is("System", "ParamArrayAttribute"))
    }

    /// C# 13 `params` 集合形参（如 `params ReadOnlySpan<T>`、`params List<T>`）。
    pub fn is_param_collection(&self, declaring_type_index: i32, param_token: u32) -> bool {
        self.get_parameter_attributes(declaring_type_index, param_token)
            .iter()
            .any(|attr| {
                attr.is(
                    "System.Runtime.CompilerServices",
                    "ParamCollectionAttribute",
                )
            })
    }

    pub fn get_field_offset(&self, declaring_type_index: i32, field_token: u32) -> Option<i32> {
        let attrs = self.get_field_attributes(declaring_type_index, field_token);
        let attr = attrs
            .iter()
            .find(|attr| attr.is("System.Runtime.InteropServices", "FieldOffsetAttribute"))?;
        try_as_int32(attr.constructor_arguments.first()?)
    }

    /// 解码 `[System.Runtime.CompilerServices.DecimalConstantAttribute(byte scale, byte sign, uint/int hi, uint/int mid, uint/int low)]`：
    /// C# 的 `const decimal` 在 IL 元数据中不走 FieldLiteral，而是以 static readonly + DecimalConstantAttribute 表达。
    /// Returns the invariant-culture text form (see module NOTE(port)).
    pub fn get_decimal_constant(
        &self,
        declaring_type_index: i32,
        field_token: u32,
    ) -> Option<String> {
        decode_decimal_constant(&self.get_field_attributes(declaring_type_index, field_token))
    }

    /// 解码 `[System.Runtime.CompilerServices.DateTimeConstantAttribute(long ticks)]`。
    pub fn get_datetime_constant_ticks(
        &self,
        declaring_type_index: i32,
        field_token: u32,
    ) -> Option<i64> {
        decode_datetime_constant_ticks(
            &self.get_field_attributes(declaring_type_index, field_token),
        )
    }

    /// 解码形参上的 `[DecimalConstantAttribute]` 默认值。
    pub fn get_parameter_decimal_constant(
        &self,
        declaring_type_index: i32,
        param_token: u32,
    ) -> Option<String> {
        decode_decimal_constant(&self.get_parameter_attributes(declaring_type_index, param_token))
    }

    /// 解码形参上的 `[DateTimeConstantAttribute(long ticks)]` 默认值。
    pub fn get_parameter_datetime_constant_ticks(
        &self,
        declaring_type_index: i32,
        param_token: u32,
    ) -> Option<i64> {
        decode_datetime_constant_ticks(
            &self.get_parameter_attributes(declaring_type_index, param_token),
        )
    }

    /// 解码 C# 12 `[System.Runtime.CompilerServices.InlineArrayAttribute(int length)]`（v29–v105），
    /// 或直接返回 v106+ `typeInlineArrays` 表记录的元素长度。
    pub fn get_inline_array_length(&self, type_definition_index: i32) -> Option<i32> {
        if let Some(type_def) = self.model.type_at(type_definition_index) {
            if let Some(&table_len) = self
                .model
                .inline_array_lengths
                .get(&type_def.byval_type_index)
            {
                if table_len > 0 {
                    return Some(table_len);
                }
            }
        }

        let attrs = self.get_type_attributes(type_definition_index);
        let attr = attrs
            .iter()
            .find(|attr| attr.is("System.Runtime.CompilerServices", "InlineArrayAttribute"))?;
        let length = try_as_int32(attr.constructor_arguments.first()?)?;
        if length > 0 { Some(length) } else { None }
    }

    pub fn get_struct_layout(&self, type_definition_index: i32) -> Option<DecodedStructLayout> {
        let attrs = self.get_type_attributes(type_definition_index);
        if let Some(attr) = attrs
            .iter()
            .find(|attr| attr.is("System.Runtime.InteropServices", "StructLayoutAttribute"))
        {
            if let Some(first) = attr.constructor_arguments.first() {
                if let Some(layout_kind) = try_as_int32(first) {
                    let pack = attr.find_named("Pack").and_then(try_as_int32).unwrap_or(0);
                    let size = attr.find_named("Size").and_then(try_as_int32).unwrap_or(0);
                    let char_set = attr
                        .find_named("CharSet")
                        .and_then(try_as_int32)
                        .unwrap_or(0);
                    return Some(DecodedStructLayout {
                        layout_kind,
                        pack,
                        size,
                        char_set,
                    });
                }
            }
        }

        // ECMA-335 伪特性：Roslyn 绝不把 [StructLayout] 写入 CustomAttribute 表，而是直接编码到
        // Il2CppTypeDefinition.flags（0x18 掩码：0x10 Explicit / 0x08 Sequential）和 bitfield bit 6..9（PackingSize）。
        if let Some(type_def) = self.model.type_at(type_definition_index) {
            if type_def.is_explicit_layout() || type_def.packing_size() > 0 {
                let pseudo_kind = if type_def.is_explicit_layout() { 2 } else { 0 };
                return Some(DecodedStructLayout {
                    layout_kind: pseudo_kind,
                    pack: type_def.packing_size(),
                    size: 0,
                    char_set: 0,
                });
            }
        }

        None
    }

    pub fn get_fixed_buffer(
        &self,
        declaring_type_index: i32,
        field_token: u32,
    ) -> Option<DecodedFixedBuffer> {
        let attrs = self.get_field_attributes(declaring_type_index, field_token);
        let attr = attrs
            .iter()
            .find(|attr| attr.is("System.Runtime.CompilerServices", "FixedBufferAttribute"))?;

        let type_ref = match attr.constructor_arguments.first() {
            Some(CustomAttributeValue::TypeRef(type_ref)) => type_ref,
            _ => return None,
        };
        let length = try_as_int32(attr.constructor_arguments.get(1)?)?;
        if length > 0 {
            return Some(DecodedFixedBuffer {
                element_type_index: type_ref.type_index,
                length,
            });
        }
        None
    }

    pub fn get_dll_import(
        &self,
        declaring_type_index: i32,
        method_token: u32,
    ) -> Option<DecodedDllImport> {
        let attrs = self.get_method_attributes(declaring_type_index, method_token);
        let attr = attrs
            .iter()
            .find(|attr| attr.is("System.Runtime.InteropServices", "DllImportAttribute"))?;

        let dll_name = match attr.constructor_arguments.first() {
            Some(CustomAttributeValue::String(name)) => name.clone(),
            _ => return None,
        };

        let entry_point = attr
            .find_named("EntryPoint")
            .and_then(|value| value.as_string().map(|text| text.to_string()));
        let calling_convention = attr.find_named("CallingConvention").and_then(try_as_int32);
        let char_set = attr.find_named("CharSet").and_then(try_as_int32);
        let exact_spelling = attr
            .find_named("ExactSpelling")
            .map(|value| value.is_true())
            .unwrap_or(false);
        let set_last_error = attr
            .find_named("SetLastError")
            .map(|value| value.is_true())
            .unwrap_or(false);
        Some(DecodedDllImport {
            dll_name,
            entry_point,
            calling_convention,
            char_set,
            exact_spelling,
            set_last_error,
        })
    }

    pub fn get_async_method_builder(
        &self,
        type_definition_index: i32,
    ) -> Option<CustomAttributeTypeRef> {
        let attrs = self.get_type_attributes(type_definition_index);
        let attr = attrs.iter().find(|attr| {
            attr.is(
                "System.Runtime.CompilerServices",
                "AsyncMethodBuilderAttribute",
            )
        })?;
        match attr.constructor_arguments.first() {
            Some(CustomAttributeValue::TypeRef(type_ref)) => Some(*type_ref),
            _ => None,
        }
    }

    /// 精确解码每个程序集的 `[assembly: InternalsVisibleTo("…")]`（不会把 `[AssemblyTitle]` 误当成友元）。
    pub fn get_internals_visible_to(&self) -> IndexMap<i32, IndexSet<String>> {
        let mut result: IndexMap<i32, IndexSet<String>> = IndexMap::new();
        for image in &self.model.images {
            let attrs = self.get_attributes(image.index, ASSEMBLY_TOKEN);
            if attrs.is_empty() {
                continue;
            }

            let mut names: IndexSet<String> = IndexSet::new();
            for attr in &attrs {
                if attr.is(
                    "System.Runtime.CompilerServices",
                    "InternalsVisibleToAttribute",
                ) {
                    if let Some(CustomAttributeValue::String(assembly_name)) =
                        attr.constructor_arguments.first()
                    {
                        if !assembly_name.trim().is_empty() {
                            names.insert(assembly_name.clone());
                        }
                    }
                }
            }

            if !names.is_empty() {
                result.insert(image.index, names);
            }
        }

        result
    }

    /// 返回所有标有 `[System.Flags]` 的枚举类型下标（支持 v24–v40+）。
    pub fn get_flags_enums(&self) -> IndexSet<i32> {
        let mut result: IndexSet<i32> = IndexSet::new();
        for ty in &self.model.types {
            if ty.is_enum() && self.has_type_attribute(ty.index, "System", "FlagsAttribute") {
                result.insert(ty.index);
            }
        }
        result
    }

    fn resolve_method_spec_to_method_def(&self, spec_index: i32) -> Option<i32> {
        let map = self.method_spec_map.as_ref()?;
        if spec_index < 0 || spec_index as usize >= map.len() {
            return None;
        }
        let method_def = map[spec_index as usize];
        if method_def >= 0 {
            Some(method_def)
        } else {
            None
        }
    }

    fn resolve_type_index_to_def(&self, type_index: i32) -> Option<i32> {
        if type_index < 0 {
            return None;
        }

        if let Some(from_graph) = self
            .graph
            .and_then(|graph| graph.decode(type_index))
            .and_then(|node| node.type_definition_index)
        {
            return Some(from_graph);
        }

        self.byval_type_to_def.get(&type_index).copied()
    }

    fn decode_legacy_attributes(&self, start: i32, count: i32) -> Vec<DecodedCustomAttribute> {
        let span = &self.legacy_types;
        let max_entries = (span.len() / 4) as i32;
        if start < 0 || count <= 0 || start >= max_entries {
            return Vec::new();
        }

        let safe_count = count.min((max_entries - start).min(4096));
        let mut result: Vec<DecodedCustomAttribute> =
            Vec::with_capacity(safe_count.max(0) as usize);
        for i in 0..safe_count {
            let offset = ((start as i64 + i as i64) * 4) as usize;
            let type_index = match read_i32_le(span, offset) {
                Some(value) => value,
                None => break,
            };
            if let Some(def_idx) = self.resolve_type_index_to_def(type_index) {
                if let Some(type_def) = self.model.type_at(def_idx) {
                    result.push(DecodedCustomAttribute {
                        attribute_type_index: def_idx,
                        attribute_namespace: type_def.namespace.clone(),
                        attribute_name: type_def.name.clone(),
                        constructor_method_index: None,
                        constructor_arguments: Vec::new(),
                        named_arguments: Vec::new(),
                    });
                }
            }
        }

        result
    }

    fn decode_v29_blob(&self, blob: &[u8]) -> Vec<DecodedCustomAttribute> {
        let (count, mut pos) = match read_first_compressed_uint32(blob) {
            Some(pair) => pair,
            None => return Vec::new(),
        };
        if count == 0 || count > 4096 || (pos as i64) + (count as i64) * 4 > blob.len() as i64 {
            return Vec::new();
        }

        let v106_encoded_ctors = self.version >= 106;
        let ctor_encoding = if self.version >= 108 {
            MetadataUsageEncoding::v108()
        } else {
            MetadataUsageEncoding::top_three_bits()
        };

        let mut ctors: Vec<i32> = Vec::with_capacity(count as usize);
        // Declaring type-definition index of each ctor's attribute type, if any.
        let mut attr_type_indices: Vec<Option<i32>> = Vec::with_capacity(count as usize);
        for i in 0..count {
            let raw_ctor = read_u32_le(blob, pos + (i as usize) * 4).unwrap_or(0);
            let mut ctor = raw_ctor as i32;
            if v106_encoded_ctors && (raw_ctor & 0xE000_0000u32) != 0 {
                // Unity 6000.5+ (v106+) attributeData 头里的 ctor 改为 EncodedMethodIndex（兼容 C# 11 泛型特性）：
                // 非泛型特性是 MetadataUsageKind.Method，泛型特性是 MetadataUsageKind.GenericMethod（MethodSpec 索引）。
                let mut usage = MetadataUsage::default();
                if ctor_encoding.try_decode(raw_ctor, &mut usage) {
                    ctor = match usage.kind {
                        MetadataUsageKind::Method => usage.index as i32,
                        MetadataUsageKind::GenericMethod => self
                            .resolve_method_spec_to_method_def(usage.index as i32)
                            .unwrap_or(-1),
                        _ => -1,
                    };
                } else {
                    ctor = -1;
                }
            }

            ctors.push(ctor);
            let attr_type_index = if ctor >= 0 && (ctor as usize) < self.model.methods.len() {
                self.model
                    .type_at(self.model.methods[ctor as usize].declaring_type_index)
                    .map(|ty| ty.index)
            } else {
                None
            };
            attr_type_indices.push(attr_type_index);
        }

        pos += (count as usize) * 4;
        let mut result: Vec<DecodedCustomAttribute> = Vec::with_capacity(count as usize);
        let mut blob_aligned = true;

        for i in 0..count as usize {
            let attr_type_index = attr_type_indices[i];
            let attr_type = attr_type_index.and_then(|index| self.model.type_at(index));
            let mut ctor_args: Vec<CustomAttributeValue> = Vec::new();
            let mut named_args: Vec<DecodedCustomAttributeNamedArgument> = Vec::new();

            if blob_aligned && pos < blob.len() {
                if self.try_decode_attribute_arguments(
                    blob,
                    &mut pos,
                    attr_type,
                    &mut ctor_args,
                    &mut named_args,
                ) {
                    // ctor_args / named_args were assigned by the callee.
                } else {
                    // 某条实参解码失败后流位置不可信，后续特性仍保留其构造函数与类型存在性。
                    blob_aligned = false;
                    ctor_args = Vec::new();
                    named_args = Vec::new();
                }
            }

            if let Some(attr_type) = attr_type {
                result.push(DecodedCustomAttribute {
                    attribute_type_index: attr_type.index,
                    attribute_namespace: attr_type.namespace.clone(),
                    attribute_name: attr_type.name.clone(),
                    constructor_method_index: Some(ctors[i]),
                    constructor_arguments: ctor_args,
                    named_arguments: named_args,
                });
            }
        }

        result
    }

    #[allow(clippy::too_many_arguments)]
    fn try_decode_attribute_arguments(
        &self,
        blob: &[u8],
        pos: &mut usize,
        attr_type: Option<&MetadataTypeMembers>,
        ctor_args: &mut Vec<CustomAttributeValue>,
        named_args: &mut Vec<DecodedCustomAttributeNamedArgument>,
    ) -> bool {
        let ctor_arg_count = match try_read_compressed_uint32(blob, pos) {
            Some(value) => value,
            None => return false,
        };
        let field_arg_count = match try_read_compressed_uint32(blob, pos) {
            Some(value) => value,
            None => return false,
        };
        let prop_arg_count = match try_read_compressed_uint32(blob, pos) {
            Some(value) => value,
            None => return false,
        };
        if ctor_arg_count > 256 || field_arg_count > 256 || prop_arg_count > 256 {
            return false;
        }

        let mut ctor_builder: Vec<CustomAttributeValue> =
            Vec::with_capacity(ctor_arg_count as usize);
        for _ in 0..ctor_arg_count {
            match self.try_read_attribute_value(blob, pos, 0) {
                Some(value) => ctor_builder.push(value),
                None => return false,
            }
        }

        let mut named_builder: Vec<DecodedCustomAttributeNamedArgument> =
            Vec::with_capacity((field_arg_count + prop_arg_count) as usize);
        for _ in 0..field_arg_count {
            let value = match self.try_read_attribute_value(blob, pos, 0) {
                Some(value) => value,
                None => return false,
            };
            let raw_field_index = match try_read_compressed_int32(blob, pos) {
                Some(value) => value,
                None => return false,
            };

            let mut owner = attr_type;
            let mut local_index = raw_field_index;
            if raw_field_index < 0 {
                let declaring_type_idx = match try_read_compressed_uint32(blob, pos) {
                    Some(value) => value,
                    None => return false,
                };
                owner = self
                    .resolve_named_member_declaring_type(declaring_type_idx as i32)
                    .and_then(|index| self.model.type_at(index));
                local_index = -(raw_field_index + 1);
            }

            let field_name = resolve_field_name(&self.model, owner, local_index);
            named_builder.push(DecodedCustomAttributeNamedArgument {
                name: field_name,
                value,
                is_property: false,
            });
        }

        for _ in 0..prop_arg_count {
            let value = match self.try_read_attribute_value(blob, pos, 0) {
                Some(value) => value,
                None => return false,
            };
            let raw_prop_index = match try_read_compressed_int32(blob, pos) {
                Some(value) => value,
                None => return false,
            };

            let mut owner = attr_type;
            let mut local_index = raw_prop_index;
            if raw_prop_index < 0 {
                let declaring_type_idx = match try_read_compressed_uint32(blob, pos) {
                    Some(value) => value,
                    None => return false,
                };
                owner = self
                    .resolve_named_member_declaring_type(declaring_type_idx as i32)
                    .and_then(|index| self.model.type_at(index));
                local_index = -(raw_prop_index + 1);
            }

            let prop_name = resolve_property_name(&self.model, owner, local_index);
            named_builder.push(DecodedCustomAttributeNamedArgument {
                name: prop_name,
                value,
                is_property: true,
            });
        }

        *ctor_args = ctor_builder;
        *named_args = named_builder;
        true
    }

    fn try_read_attribute_value(
        &self,
        blob: &[u8],
        pos: &mut usize,
        depth: i32,
    ) -> Option<CustomAttributeValue> {
        if depth > 8 {
            return None;
        }
        let element_type = self.try_read_encoded_type_enum(blob, pos)?;
        self.try_read_constant_by_type_enum(blob, pos, element_type, depth)
    }

    fn try_read_encoded_type_enum(&self, blob: &[u8], pos: &mut usize) -> Option<u8> {
        let raw = *blob.get(*pos)?;
        *pos += 1;
        if raw == TYPE_ENUM_ENUM {
            let enum_type_index = try_read_compressed_int32(blob, pos)?;
            return Some(self.resolve_enum_underlying_type_enum(enum_type_index));
        }

        Some(raw)
    }

    fn try_read_constant_by_type_enum(
        &self,
        blob: &[u8],
        pos: &mut usize,
        type_enum: u8,
        depth: i32,
    ) -> Option<CustomAttributeValue> {
        if depth > 8 {
            return None;
        }

        match type_enum {
            TYPE_ENUM_BOOLEAN => {
                let byte = *blob.get(*pos)?;
                *pos += 1;
                Some(CustomAttributeValue::Bool(byte != 0))
            }
            TYPE_ENUM_I1 => {
                let byte = *blob.get(*pos)?;
                *pos += 1;
                Some(CustomAttributeValue::SByte(byte as i8))
            }
            TYPE_ENUM_U1 => {
                let byte = *blob.get(*pos)?;
                *pos += 1;
                Some(CustomAttributeValue::Byte(byte))
            }
            TYPE_ENUM_CHAR => {
                let raw = read_u16_le(blob, *pos)?;
                *pos += 2;
                Some(CustomAttributeValue::Char(
                    char::from_u32(raw as u32).unwrap_or('\u{FFFD}'),
                ))
            }
            TYPE_ENUM_I2 => {
                let raw = read_u16_le(blob, *pos)?;
                *pos += 2;
                Some(CustomAttributeValue::Int16(raw as i16))
            }
            TYPE_ENUM_U2 => {
                let raw = read_u16_le(blob, *pos)?;
                *pos += 2;
                Some(CustomAttributeValue::UInt16(raw))
            }
            TYPE_ENUM_I4 => {
                let value = try_read_compressed_int32(blob, pos)?;
                Some(CustomAttributeValue::Int32(value))
            }
            TYPE_ENUM_U4 => {
                let value = try_read_compressed_uint32(blob, pos)?;
                Some(CustomAttributeValue::UInt32(value))
            }
            TYPE_ENUM_I8 => {
                let bytes = blob.get(*pos..*pos + 8)?;
                let value = i64::from_le_bytes([
                    bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
                ]);
                *pos += 8;
                Some(CustomAttributeValue::Int64(value))
            }
            TYPE_ENUM_U8 => {
                let bytes = blob.get(*pos..*pos + 8)?;
                let value = u64::from_le_bytes([
                    bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
                ]);
                *pos += 8;
                Some(CustomAttributeValue::UInt64(value))
            }
            TYPE_ENUM_R4 => {
                let raw = read_u32_le(blob, *pos)?;
                *pos += 4;
                Some(CustomAttributeValue::Single(f32::from_bits(raw)))
            }
            TYPE_ENUM_R8 => {
                let bytes = blob.get(*pos..*pos + 8)?;
                let raw = u64::from_le_bytes([
                    bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
                ]);
                *pos += 8;
                Some(CustomAttributeValue::Double(f64::from_bits(raw)))
            }
            TYPE_ENUM_STRING => {
                let len = try_read_compressed_int32(blob, pos)?;
                if len == -1 {
                    return Some(CustomAttributeValue::Null);
                }
                if len < 0 {
                    return None;
                }
                let len = len as usize;
                let bytes = blob.get(*pos..*pos + len)?;
                let text = String::from_utf8_lossy(bytes).into_owned();
                *pos += len;
                Some(CustomAttributeValue::String(text))
            }
            TYPE_ENUM_TYPE_INDEX => {
                let type_idx = try_read_compressed_int32(blob, pos)?;
                if type_idx < 0 {
                    Some(CustomAttributeValue::Null)
                } else {
                    Some(CustomAttributeValue::TypeRef(CustomAttributeTypeRef {
                        type_index: type_idx,
                    }))
                }
            }
            TYPE_ENUM_SZ_ARRAY => {
                let array_len = try_read_compressed_int32(blob, pos)?;
                if array_len == -1 {
                    return Some(CustomAttributeValue::Null);
                }
                if array_len < 0 || array_len > 65536 {
                    return None;
                }
                let elem_type = self.try_read_encoded_type_enum(blob, pos)?;
                let elements_different = *blob.get(*pos)?;
                *pos += 1;

                let mut items: Vec<CustomAttributeValue> = Vec::with_capacity(array_len as usize);
                for _ in 0..array_len {
                    let mut item_type = elem_type;
                    if elements_different == 1 {
                        item_type = self.try_read_encoded_type_enum(blob, pos)?;
                    }
                    let item =
                        self.try_read_constant_by_type_enum(blob, pos, item_type, depth + 1)?;
                    items.push(item);
                }

                Some(CustomAttributeValue::Array(items))
            }
            TYPE_ENUM_CLASS | TYPE_ENUM_GENERIC_INST | TYPE_ENUM_OBJECT => {
                Some(CustomAttributeValue::Null)
            }
            _ => None,
        }
    }

    fn resolve_named_member_declaring_type(&self, raw_index: i32) -> Option<i32> {
        // Unity 6000.5+ (v106+) 改为 TypeIndex，v29–v39 为 TypeDefinitionIndex。
        if self.version >= 106 {
            if let Some(def_idx) = self.resolve_type_index_to_def(raw_index) {
                if self.model.type_at(def_idx).is_some() {
                    return Some(def_idx);
                }
            }
        }

        if self.model.type_at(raw_index).is_some() {
            Some(raw_index)
        } else {
            None
        }
    }

    fn resolve_enum_underlying_type_enum(&self, enum_type_index: i32) -> u8 {
        if let Some(def_idx) = self.resolve_type_index_to_def(enum_type_index) {
            if let Some(type_def) = self.model.type_at(def_idx) {
                let fields_end = range_end(&type_def.fields);
                let mut field_index = type_def.fields.start;
                while field_index < fields_end
                    && field_index >= 0
                    && (field_index as usize) < self.model.fields.len()
                {
                    let field = &self.model.fields[field_index as usize];
                    if field.name == "value__" {
                        let field_type_idx = field.type_index;

                        if let Some(node) =
                            self.graph.and_then(|graph| graph.decode(field_type_idx))
                        {
                            let kind = node.kind;
                            if kind >= TYPE_ENUM_BOOLEAN as i32 && kind <= TYPE_ENUM_U8 as i32 {
                                return kind as u8;
                            }
                        }

                        // 无 Il2CppTypeGraph 时，按 value__ 的 ByvalTypeIndex 反查 System 基元类型名，避免 enum : byte/long 错按 int32 读坏后续流。
                        if let Some(&prim_def_idx) = self.byval_type_to_def.get(&field_type_idx) {
                            if let Some(prim) = self.model.type_at(prim_def_idx) {
                                if prim.namespace == "System" {
                                    return match prim.name.as_str() {
                                        "Boolean" => TYPE_ENUM_BOOLEAN,
                                        "Char" => TYPE_ENUM_CHAR,
                                        "SByte" => TYPE_ENUM_I1,
                                        "Byte" => TYPE_ENUM_U1,
                                        "Int16" => TYPE_ENUM_I2,
                                        "UInt16" => TYPE_ENUM_U2,
                                        "Int32" => TYPE_ENUM_I4,
                                        "UInt32" => TYPE_ENUM_U4,
                                        "Int64" => TYPE_ENUM_I8,
                                        "UInt64" => TYPE_ENUM_U8,
                                        _ => TYPE_ENUM_I4,
                                    };
                                }
                            }
                        }
                    }
                    field_index += 1;
                }
            }
        }

        // C# 枚举默认底层类型为 int32 (IL2CPP_TYPE_I4)
        TYPE_ENUM_I4
    }
}

/// `IndexModelLookups`.
fn index_model_lookups(model: &MetadataMemberModel) -> ModelLookups {
    let mut type_to_image: HashMap<i32, i32> = HashMap::new();
    let mut byval_type_to_def: HashMap<i32, i32> = HashMap::new();
    let mut generic_param_image_rid: HashMap<i32, u32> = HashMap::new();

    for image in &model.images {
        let mut next_generic_param_rid: u32 = 1;
        let type_end = image.type_start.saturating_add(image.type_count);
        let mut t = image.type_start;
        while t < type_end && t >= 0 && (t as usize) < model.types.len() {
            type_to_image.insert(t, image.index);
            let ty = &model.types[t as usize];
            if ty.generic_container_index >= 0
                && (ty.generic_container_index as usize) < model.generic_containers.len()
            {
                let container = &model.generic_containers[ty.generic_container_index as usize];
                for g in 0..container.type_argument_count {
                    let global_idx = container.generic_parameter_start + g;
                    if global_idx >= 0 && !generic_param_image_rid.contains_key(&global_idx) {
                        generic_param_image_rid.insert(global_idx, next_generic_param_rid);
                        next_generic_param_rid += 1;
                    }
                }
            }

            let methods_end = range_end(&ty.methods);
            let mut m = ty.methods.start;
            while m < methods_end && m >= 0 && (m as usize) < model.methods.len() {
                let method = &model.methods[m as usize];
                if method.generic_container_index >= 0
                    && (method.generic_container_index as usize) < model.generic_containers.len()
                {
                    let container =
                        &model.generic_containers[method.generic_container_index as usize];
                    for g in 0..container.type_argument_count {
                        let global_idx = container.generic_parameter_start + g;
                        if global_idx >= 0 && !generic_param_image_rid.contains_key(&global_idx) {
                            generic_param_image_rid.insert(global_idx, next_generic_param_rid);
                            next_generic_param_rid += 1;
                        }
                    }
                }
                m += 1;
            }
            t += 1;
        }
    }

    for ty in &model.types {
        if ty.byval_type_index >= 0 {
            byval_type_to_def
                .entry(ty.byval_type_index)
                .or_insert(ty.index);
        }
    }

    ModelLookups {
        type_to_image,
        byval_type_to_def,
        generic_param_image_rid,
    }
}

/// `BuildV108MethodSpecResolver`, returning the spec->definition map.
fn build_v108_method_spec_map(
    metadata: &GlobalMetadata,
    model: &MetadataMemberModel,
) -> Option<Vec<i32>> {
    if metadata.version() < 108 || model.methods.is_empty() {
        return None;
    }

    // Unity 6000.6 (v108) methodSpecs 已迁入 global-metadata.dat 的三张连续压缩表，可直接将 MethodSpec 索引映射回 MethodDefinitionIndex。
    let method_index_size: i32 = if model.methods.len() <= u8::MAX as usize {
        1
    } else if model.methods.len() <= u16::MAX as usize {
        2
    } else {
        4
    };
    let mut entries: Vec<i32> = Vec::new();
    for table_name in [
        "methodSpecsOnGenericType",
        "genericMethodSpecsOnType",
        "methodSpecs",
    ] {
        let table = match metadata.try_get_table(table_name) {
            Some(table) => table,
            None => continue,
        };
        if table.size <= 0 || table.extra_fields.is_empty() || table.extra_fields[0] <= 0 {
            continue;
        }

        let count = table.extra_fields[0];
        if table.size % count != 0 {
            return None;
        }
        let slice = match metadata.try_get_table_slice(table_name).ok().flatten() {
            Some(slice) => slice,
            None => return None,
        };

        let stride = table.size / count;
        if stride < method_index_size || (slice.len() as i64) < (count as i64) * (stride as i64) {
            return None;
        }

        for i in 0..count {
            let at = (i * stride) as usize;
            let method_def = match method_index_size {
                1 => slice.get(at).map(|byte| *byte as i32),
                2 => read_u16_le(slice, at).map(|value| value as i32),
                _ => read_i32_le(slice, at),
            };
            entries.push(match method_def {
                Some(value) if value >= 0 && (value as usize) < model.methods.len() => value,
                _ => -1,
            });
        }
    }

    if entries.is_empty() {
        return None;
    }

    Some(entries)
}

fn resolve_field_name(
    model: &MetadataMemberModel,
    owner: Option<&MetadataTypeMembers>,
    local_index: i32,
) -> String {
    if let Some(owner) = owner {
        if local_index >= 0 && local_index < owner.fields.count {
            let global_index = owner.fields.start + local_index;
            if global_index >= 0 && (global_index as usize) < model.fields.len() {
                return model.fields[global_index as usize].name.clone();
            }
        }
    }

    format!("field_{local_index}")
}

fn resolve_property_name(
    model: &MetadataMemberModel,
    owner: Option<&MetadataTypeMembers>,
    local_index: i32,
) -> String {
    if let Some(owner) = owner {
        if local_index >= 0 && local_index < owner.properties.count {
            let global_index = owner.properties.start + local_index;
            if global_index >= 0 && (global_index as usize) < model.properties.len() {
                return model.properties[global_index as usize].name.clone();
            }
        }
    }

    format!("property_{local_index}")
}

fn read_first_compressed_uint32(blob: &[u8]) -> Option<(u32, usize)> {
    let mut value = 0u32;
    let mut consumed = 0i32;
    if MetadataBlobReader::try_read_compressed_uint32(blob, &mut value, &mut consumed) {
        if consumed < 0 {
            return None;
        }
        Some((value, consumed as usize))
    } else {
        None
    }
}

fn try_read_compressed_uint32(blob: &[u8], pos: &mut usize) -> Option<u32> {
    let slice = blob.get(*pos..)?;
    let mut value = 0u32;
    let mut consumed = 0i32;
    if !MetadataBlobReader::try_read_compressed_uint32(slice, &mut value, &mut consumed) {
        return None;
    }
    if consumed < 0 {
        return None;
    }
    *pos += consumed as usize;
    Some(value)
}

fn try_read_compressed_int32(blob: &[u8], pos: &mut usize) -> Option<i32> {
    let slice = blob.get(*pos..)?;
    let mut value = 0i32;
    let mut consumed = 0i32;
    if !MetadataBlobReader::try_read_compressed_int32(slice, &mut value, &mut consumed) {
        return None;
    }
    if consumed < 0 {
        return None;
    }
    *pos += consumed as usize;
    Some(value)
}

/// `TryAsInt32`.
fn try_as_int32(value: &CustomAttributeValue) -> Option<i32> {
    match *value {
        CustomAttributeValue::Int32(i) => Some(i),
        CustomAttributeValue::UInt32(u) if u <= i32::MAX as u32 => Some(u as i32),
        CustomAttributeValue::Int16(s) => Some(s as i32),
        CustomAttributeValue::UInt16(us) => Some(us as i32),
        CustomAttributeValue::SByte(sb) => Some(sb as i32),
        CustomAttributeValue::Byte(b) => Some(b as i32),
        CustomAttributeValue::Int64(l) if l >= i32::MIN as i64 && l <= i32::MAX as i64 => {
            Some(l as i32)
        }
        _ => None,
    }
}

/// `TryAsByte`.
fn try_as_byte(value: &CustomAttributeValue) -> Option<u8> {
    match *value {
        CustomAttributeValue::Byte(b) => Some(b),
        CustomAttributeValue::SByte(sb) if sb >= 0 => Some(sb as u8),
        CustomAttributeValue::Int32(i) if (0..=255).contains(&i) => Some(i as u8),
        _ => None,
    }
}

/// `TryAsInt32Bits`.
fn try_as_int32_bits(value: &CustomAttributeValue) -> Option<i32> {
    match *value {
        CustomAttributeValue::Int32(i) => Some(i),
        CustomAttributeValue::UInt32(u) => Some(u as i32),
        _ => None,
    }
}

/// `DecodeDecimalConstant`, formatted as invariant-culture text.
fn decode_decimal_constant(attrs: &[DecodedCustomAttribute]) -> Option<String> {
    let attr = attrs.iter().find(|attr| {
        attr.is(
            "System.Runtime.CompilerServices",
            "DecimalConstantAttribute",
        )
    })?;

    if attr.constructor_arguments.len() != 5 {
        return None;
    }
    let scale = try_as_byte(&attr.constructor_arguments[0])?;
    if scale > 28 {
        return None;
    }
    let sign = try_as_byte(&attr.constructor_arguments[1])?;
    let hi = try_as_int32_bits(&attr.constructor_arguments[2])?;
    let mid = try_as_int32_bits(&attr.constructor_arguments[3])?;
    let low = try_as_int32_bits(&attr.constructor_arguments[4])?;

    Some(format_decimal(
        low as u32,
        mid as u32,
        hi as u32,
        sign != 0,
        scale as u32,
    ))
}

/// `DecodeDateTimeConstantTicks`.
fn decode_datetime_constant_ticks(attrs: &[DecodedCustomAttribute]) -> Option<i64> {
    let attr = attrs.iter().find(|attr| {
        attr.is(
            "System.Runtime.CompilerServices",
            "DateTimeConstantAttribute",
        )
    })?;
    if attr.constructor_arguments.len() != 1 {
        return None;
    }
    match attr.constructor_arguments[0] {
        CustomAttributeValue::Int64(ticks) => Some(ticks),
        _ => None,
    }
}

/// Formats a 96-bit decimal (lo/mid/hi limbs) with the given scale, mirroring
/// C# `decimal.ToString()` (invariant culture, scale trailing zeros preserved).
fn format_decimal(low: u32, mid: u32, hi: u32, negative: bool, scale: u32) -> String {
    let magnitude: u128 = ((hi as u128) << 64) | ((mid as u128) << 32) | (low as u128);
    let sign_prefix = if negative { "-" } else { "" };
    if scale == 0 {
        return format!("{sign_prefix}{magnitude}");
    }

    let scale = scale as usize;
    let mut digits = magnitude.to_string();
    while digits.len() <= scale {
        digits.insert(0, '0');
    }
    let split = digits.len() - scale;
    let (int_part, frac_part) = digits.split_at(split);
    format!("{sign_prefix}{int_part}.{frac_part}")
}
