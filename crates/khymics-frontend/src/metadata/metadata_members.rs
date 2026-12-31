//! Port of `Khymics.Decompiler/Metadata/MetadataMembers.cs`.
//!
//! The member-table records read out of `global-metadata.dat`. `ImmutableArray<T>`
//! and `ImmutableDictionary<K,V>` become `Vec<T>` / `IndexMap<K,V>` so iteration
//! order stays observable.

use indexmap::IndexMap;

/// `DefinitionRange`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct DefinitionRange {
    pub start: i32,
    pub count: i32,
}

impl DefinitionRange {
    pub fn new(start: i32, count: i32) -> Self {
        Self { start, count }
    }

    /// C# `checked(Start + Count)`; negative bounds throw `InvalidOperationException`.
    pub fn end(&self) -> Result<i32, super::BinaryImageError> {
        if self.start < 0 || self.count < 0 {
            return Err(super::BinaryImageError::invalid_data(
                "定义范围不能含负数。",
            ));
        }
        self.start
            .checked_add(self.count)
            .ok_or(super::BinaryImageError::Overflow)
    }

    pub fn contains(&self, index: i32) -> bool {
        self.start >= 0 && self.count >= 0 && index >= self.start && index - self.start < self.count
    }
}

/// `MetadataTypeMembers`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetadataTypeMembers {
    pub index: i32,
    pub name: String,
    pub namespace: String,
    pub byval_type_index: i32,
    pub declaring_type_index: i32,
    pub parent_type_index: i32,
    pub generic_container_index: i32,
    pub flags: u32,
    pub bitfield: u32,
    pub token: u32,
    pub fields: DefinitionRange,
    pub methods: DefinitionRange,
    pub events: DefinitionRange,
    pub properties: DefinitionRange,
    pub nested_types: DefinitionRange,
    pub interfaces: DefinitionRange,
    pub vtable_methods: DefinitionRange,
    pub interface_offsets: DefinitionRange,
}

impl MetadataTypeMembers {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        index: i32,
        name: String,
        namespace: String,
        byval_type_index: i32,
        declaring_type_index: i32,
        parent_type_index: i32,
        generic_container_index: i32,
        flags: u32,
        bitfield: u32,
        token: u32,
        fields: DefinitionRange,
        methods: DefinitionRange,
        events: DefinitionRange,
        properties: DefinitionRange,
        nested_types: DefinitionRange,
        interfaces: DefinitionRange,
    ) -> Self {
        Self {
            index,
            name,
            namespace,
            byval_type_index,
            declaring_type_index,
            parent_type_index,
            generic_container_index,
            flags,
            bitfield,
            token,
            fields,
            methods,
            events,
            properties,
            nested_types,
            interfaces,
            vtable_methods: DefinitionRange::default(),
            interface_offsets: DefinitionRange::default(),
        }
    }

    pub fn is_value_type(&self) -> bool {
        (self.bitfield & 1) != 0
    }

    pub fn is_enum(&self) -> bool {
        ((self.bitfield >> 1) & 1) != 0
    }

    pub fn has_finalize(&self) -> bool {
        ((self.bitfield >> 2) & 1) != 0
    }

    pub fn has_cctor(&self) -> bool {
        ((self.bitfield >> 3) & 1) != 0
    }

    pub fn is_blittable(&self) -> bool {
        ((self.bitfield >> 4) & 1) != 0
    }

    pub fn is_by_ref_like_bit(&self) -> bool {
        ((self.bitfield >> 16) & 1) != 0
    }

    pub fn has_inline_array_bit(&self) -> bool {
        ((self.bitfield >> 17) & 1) != 0
    }

    pub fn is_explicit_layout(&self) -> bool {
        (self.flags & 0x18) == 0x10
    }

    pub fn is_sequential_layout(&self) -> bool {
        (self.flags & 0x18) == 0x08
    }

    pub fn is_serializable(&self) -> bool {
        (self.flags & 0x2000) != 0
    }

    pub fn packing_size(&self) -> i32 {
        match (self.bitfield >> 6) & 0xF {
            1 => 1,
            2 => 2,
            3 => 4,
            4 => 8,
            5 => 16,
            6 => 32,
            7 => 64,
            8 => 128,
            _ => 0,
        }
    }

    pub fn full_name(&self) -> String {
        if self.namespace.is_empty() {
            self.name.clone()
        } else {
            format!("{}.{}", self.namespace, self.name)
        }
    }
}

/// `MetadataMethodMember`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetadataMethodMember {
    pub index: i32,
    pub name: String,
    pub declaring_type_index: i32,
    pub return_type_index: i32,
    pub parameter_start: i32,
    pub parameter_count: i32,
    pub generic_container_index: i32,
    pub token: u32,
    pub flags: u16,
    pub implementation_flags: u16,
    pub slot: u16,
}

/// `MetadataFieldMember`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetadataFieldMember {
    pub index: i32,
    pub name: String,
    pub type_index: i32,
    pub token: u32,
}

/// `MetadataParameterMember`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetadataParameterMember {
    pub index: i32,
    pub name: String,
    pub type_index: i32,
    pub token: u32,
}

/// `MetadataPropertyMember`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetadataPropertyMember {
    pub index: i32,
    pub name: String,
    pub get: i32,
    pub set: i32,
    pub attributes: u32,
    pub token: u32,
}

/// `MetadataEventMember`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetadataEventMember {
    pub index: i32,
    pub name: String,
    pub type_index: i32,
    pub add: i32,
    pub remove: i32,
    pub raise: i32,
    pub token: u32,
}

/// `MetadataGenericContainer`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetadataGenericContainer {
    pub index: i32,
    pub owner_index: i32,
    pub type_argument_count: i32,
    pub is_method: i32,
    pub generic_parameter_start: i32,
}

/// `MetadataGenericParameter`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetadataGenericParameter {
    pub index: i32,
    pub owner_index: i32,
    pub name: String,
    pub constraints_start: i32,
    pub constraints_count: i32,
    pub number: i32,
    pub flags: i32,
}

/// `MetadataImage`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetadataImage {
    pub index: i32,
    pub name: String,
    pub assembly_index: i32,
    pub type_start: i32,
    pub type_count: i32,
    pub custom_attribute_start: i32,
    pub custom_attribute_count: i32,
    pub rgctx_ranges_start: i32,
    pub rgctx_ranges_count: i32,
}

impl MetadataImage {
    pub fn new(
        index: i32,
        name: String,
        assembly_index: i32,
        type_start: i32,
        type_count: i32,
    ) -> Self {
        Self {
            index,
            name,
            assembly_index,
            type_start,
            type_count,
            custom_attribute_start: -1,
            custom_attribute_count: 0,
            rgctx_ranges_start: -1,
            rgctx_ranges_count: 0,
        }
    }
}

/// `MetadataDefaultValue`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetadataDefaultValue {
    pub type_index: i32,
    pub data_index: i32,
}

impl MetadataDefaultValue {
    pub fn new(type_index: i32, data_index: i32) -> Self {
        Self {
            type_index,
            data_index,
        }
    }
}

/// `MetadataInterfaceOffset`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetadataInterfaceOffset {
    pub interface_type_index: i32,
    pub offset: i32,
}

/// `MetadataMemberModel`.
#[derive(Clone, Debug)]
pub struct MetadataMemberModel {
    pub version: i32,
    pub types: Vec<MetadataTypeMembers>,
    pub methods: Vec<MetadataMethodMember>,
    pub fields: Vec<MetadataFieldMember>,
    pub parameters: Vec<MetadataParameterMember>,
    pub properties: Vec<MetadataPropertyMember>,
    pub events: Vec<MetadataEventMember>,
    pub generic_containers: Vec<MetadataGenericContainer>,
    pub generic_parameters: Vec<MetadataGenericParameter>,
    pub generic_parameter_constraints: Vec<i32>,
    pub nested_type_indices: Vec<i32>,
    pub interface_type_indices: Vec<i32>,
    pub images: Vec<MetadataImage>,
    pub field_defaults: IndexMap<i32, MetadataDefaultValue>,
    pub parameter_defaults: IndexMap<i32, MetadataDefaultValue>,
    pub default_value_data: Vec<u8>,
    pub vtable_method_tokens: Vec<u32>,
    pub interface_offset_pairs: Vec<MetadataInterfaceOffset>,
    pub inline_array_lengths: IndexMap<i32, i32>,
    /// Lazy cache of [`Self::declaring_types`]. Rebuilding that table on every
    /// lookup is O(types) and turned `MetadataTypeNaming::definition_name`
    /// (called per type per method during emit) quadratic.
    pub(crate) declaring_types_cache: std::sync::OnceLock<IndexMap<i32, i32>>,
}

impl MetadataMemberModel {
    /// Cached [`Self::declaring_types`] (built once per model).
    pub fn declaring_types_cached(&self) -> &IndexMap<i32, i32> {
        self.declaring_types_cache
            .get_or_init(|| self.declaring_types())
    }

    /// `DeclaringTypes` — computed once from `Types` + `NestedTypeIndices`.
    pub fn declaring_types(&self) -> IndexMap<i32, i32> {
        let mut builder = IndexMap::new();
        for ty in &self.types {
            let start = ty.nested_types.start;
            let end = match ty.nested_types.end() {
                Ok(end) => end,
                Err(_) => continue,
            };
            for slot in start..end {
                if slot >= 0 && (slot as usize) < self.nested_type_indices.len() {
                    builder.insert(self.nested_type_indices[slot as usize], ty.index);
                }
            }
        }
        builder
    }

    pub fn type_at(&self, index: i32) -> Option<&MetadataTypeMembers> {
        if index >= 0 && (index as usize) < self.types.len() {
            Some(&self.types[index as usize])
        } else {
            None
        }
    }
}
