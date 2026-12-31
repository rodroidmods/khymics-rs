//! Port of `Khymics.Decompiler/Metadata/MetadataMemberReader.cs`.
//!
//! Reads every member table of `global-metadata.dat` with the exact per-version
//! record layout, self-validating with "record length × count == segment length".
//! A mismatch rejects the whole model instead of guessing. The C# caches one
//! result per `GlobalMetadata` instance with a `ConditionalWeakTable`; Rust keys a
//! process-wide map by the metadata pointer, matching `il2cpp_type_bitfield.rs`.
//!
//! Malformed input returns `None` with a reason; nothing panics.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use indexmap::IndexMap;

use super::BinaryImageError;
use super::global_metadata::GlobalMetadata;
use super::metadata_members::{
    DefinitionRange, MetadataDefaultValue, MetadataEventMember, MetadataFieldMember,
    MetadataGenericContainer, MetadataGenericParameter, MetadataImage, MetadataInterfaceOffset,
    MetadataMemberModel, MetadataMethodMember, MetadataParameterMember, MetadataPropertyMember,
    MetadataTypeMembers,
};

/// `MetadataMemberReader.Layout`.
#[derive(Clone, Copy)]
struct Layout {
    type_index: i32,
    type_definition_index: i32,
    method_index: i32,
    field_index: i32,
    parameter_index: i32,
    property_index: i32,
    event_index: i32,
    nested_type_index: i32,
    interfaces_start_index: i32,
    interface_offsets_start_index: i32,
    vtable_start_index: i32,
    generic_container_index: i32,
    generic_parameter_index: i32,
}

struct ReadOutcome {
    model: Option<MetadataMemberModel>,
    reason: String,
}

enum ReadFailure {
    /// The C# `Read` returned `false` with an explicit reason string.
    Reason(String),
    /// An exception the C# `catch` block would have wrapped.
    Exception(BinaryImageError),
}

fn cache() -> &'static Mutex<HashMap<usize, ReadOutcome>> {
    static CACHE: OnceLock<Mutex<HashMap<usize, ReadOutcome>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn metadata_key(metadata: &GlobalMetadata) -> usize {
    metadata as *const GlobalMetadata as usize
}

/// `MetadataMemberReader.TryRead`.
pub fn try_read(metadata: &GlobalMetadata) -> Option<MetadataMemberModel> {
    try_read_with_reason(metadata).0
}

/// `MetadataMemberReader.TryRead` including the failure reason.
pub fn try_read_with_reason(metadata: &GlobalMetadata) -> (Option<MetadataMemberModel>, String) {
    let key = metadata_key(metadata);
    {
        let guard = cache()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(outcome) = guard.get(&key) {
            return (outcome.model.clone(), outcome.reason.clone());
        }
    }

    let (model, reason) = read_uncached(metadata);
    let mut guard = cache()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    guard.insert(
        key,
        ReadOutcome {
            model: model.clone(),
            reason: reason.clone(),
        },
    );
    (model, reason)
}

/// `MetadataMemberReader.ReadUncached`.
fn read_uncached(metadata: &GlobalMetadata) -> (Option<MetadataMemberModel>, String) {
    let version = metadata.version();
    if version < 24 {
        return (
            None,
            format!("metadata version {version} 的成员表布局未实现（已实现 24 及以上）。"),
        );
    }

    let layout = sizes(metadata, version);
    let result = (|| -> Result<MetadataMemberModel, ReadFailure> {
        let types = read_table(
            metadata,
            "typeDefinitions",
            type_size(&layout, version),
            |cursor, index| read_type(cursor, index, &layout, version),
        )?;
        let methods = read_table(
            metadata,
            "methods",
            method_size(&layout, version),
            |cursor, index| read_method(cursor, index, &layout, version),
        )?;
        let fields = read_table(
            metadata,
            "fields",
            8 + layout.type_index,
            |cursor, index| read_field(cursor, index, &layout),
        )?;
        let parameters = read_table(
            metadata,
            "parameters",
            8 + layout.type_index,
            |cursor, index| read_parameter(cursor, index, &layout),
        )?;
        let properties = read_table(
            metadata,
            "properties",
            8 + (2 * layout.method_index) + 4,
            |cursor, index| read_property(cursor, index, &layout),
        )?;
        let events = read_table(
            metadata,
            "events",
            8 + layout.type_index + (3 * layout.method_index),
            |cursor, index| read_event(cursor, index, &layout),
        )?;
        let containers = read_table(
            metadata,
            "genericContainers",
            generic_container_size(&layout, version),
            |cursor, index| read_container(cursor, index, &layout, version),
        )?;
        let generic_parameters = read_table(
            metadata,
            "genericParameters",
            layout.generic_container_index + 12,
            |cursor, index| read_generic_parameter(cursor, index, &layout),
        )?;
        let images = read_table(
            metadata,
            "images",
            image_size(&layout, version),
            |cursor, index| read_image(cursor, index, &layout, version),
        )?;

        let nested = read_indices(metadata, "nestedTypes", layout.type_definition_index);
        let interfaces = read_indices(metadata, "interfaces", layout.type_index);
        let constraints = read_indices(metadata, "genericParameterConstraints", layout.type_index);
        let field_defaults = read_field_defaults(metadata, &layout);
        let parameter_defaults = read_defaults(
            metadata,
            "parameterDefaultValues",
            layout.parameter_index,
            &layout,
        );
        let default_data = metadata
            .try_get_table_slice("fieldAndParameterDefaultValueData")
            .ok()
            .flatten()
            .map(|blob| blob.to_vec())
            .unwrap_or_default();
        let vtable_methods = read_vtable_methods(metadata);
        let interface_offsets = read_interface_offsets(metadata, &layout);
        let inline_array_lengths = read_inline_array_lengths(metadata, &layout);

        Ok(MetadataMemberModel {
            version,
            types,
            methods,
            fields,
            parameters,
            properties,
            events,
            generic_containers: containers,
            generic_parameters,
            generic_parameter_constraints: constraints,
            nested_type_indices: nested,
            interface_type_indices: interfaces,
            images,
            field_defaults,
            parameter_defaults,
            default_value_data: default_data,
            vtable_method_tokens: vtable_methods,
            interface_offset_pairs: interface_offsets,
            inline_array_lengths,
            declaring_types_cache: std::sync::OnceLock::new(),
        })
    })();

    match result {
        Ok(model) => (Some(model), String::new()),
        Err(ReadFailure::Reason(reason)) => (None, reason),
        Err(ReadFailure::Exception(error)) => (None, format!("读 metadata 成员表失败：{error}")),
    }
}

/// `MetadataMemberReader.Sizes`.
fn sizes(metadata: &GlobalMetadata, version: i32) -> Layout {
    let iface_offset_index = if version >= 104 {
        index_size(count(metadata, "interfaceOffsets"))
    } else {
        4
    };

    let mut layout = if version < 38 {
        Layout {
            type_index: 4,
            type_definition_index: 4,
            method_index: 4,
            field_index: 4,
            parameter_index: 4,
            property_index: 4,
            event_index: 4,
            nested_type_index: 4,
            interfaces_start_index: 4,
            interface_offsets_start_index: 4,
            vtable_start_index: 4,
            generic_container_index: 4,
            generic_parameter_index: 4,
        }
    } else {
        Layout {
            type_index: pair(metadata).unwrap_or(4),
            type_definition_index: index_size(count(metadata, "typeDefinitions")),
            method_index: if version >= 105 {
                index_size(count(metadata, "methods"))
            } else {
                4
            },
            field_index: if version >= 106 {
                index_size(count(metadata, "fields"))
            } else {
                4
            },
            parameter_index: if version >= 39 {
                index_size(count(metadata, "parameters"))
            } else {
                4
            },
            property_index: if version >= 104 {
                index_size(count(metadata, "properties"))
            } else {
                4
            },
            event_index: if version >= 104 {
                index_size(count(metadata, "events"))
            } else {
                4
            },
            nested_type_index: if version >= 104 {
                index_size(count(metadata, "nestedTypes"))
            } else {
                4
            },
            interfaces_start_index: iface_offset_index,
            interface_offsets_start_index: iface_offset_index,
            vtable_start_index: 4,
            generic_container_index: index_size(count(metadata, "genericContainers")),
            generic_parameter_index: if version >= 106 {
                index_size(count(metadata, "genericParameters"))
            } else {
                4
            },
        }
    };

    // fields = { nameIndex(4), typeIndex(tis), token(4) }
    layout = with_layout(
        layout,
        entry(metadata, "fields").map(|value| value - 8),
        move |size| Layout {
            type_index: size,
            ..layout
        },
    );
    // properties = { nameIndex(4), get(mis), set(mis), attrs(4), token(4) }
    layout = with_layout(
        layout,
        half(entry(metadata, "properties").map(|value| value - 12)),
        move |size| Layout {
            method_index: size,
            ..layout
        },
    );
    // genericParameters = { owner(gcis), nameIndex(4), 4×int16 }
    layout = with_layout(
        layout,
        entry(metadata, "genericParameters").map(|value| value - 12),
        move |size| Layout {
            generic_container_index: size,
            ..layout
        },
    );
    // genericContainers：v24–v105 为 { owner(4), argc(4), isMethod(4), start(gpis) }；
    // v106+（Unity 6000.5+）紧凑序列化为 { owner(4), argc(2), isMethod(1), start(gpis) }（总固定宽 7 字节）。
    let container_fixed = if version >= 106 { 7 } else { 12 };
    layout = with_layout(
        layout,
        entry(metadata, "genericContainers").map(|value| value - container_fixed),
        move |size| Layout {
            generic_parameter_index: size,
            ..layout
        },
    );
    // methods 记录里剩下的未知量只有形参下标宽度：定宽部分是名字 4、token 4、四个 u16 共 8，
    // v31 起还多一个 4。
    let known = 16
        + layout.type_definition_index
        + layout.type_index
        + layout.generic_container_index
        + if version >= 31 { 4 } else { 0 };
    layout = with_layout(
        layout,
        entry(metadata, "methods").map(|value| value - known),
        move |size| Layout {
            parameter_index: size,
            ..layout
        },
    );

    // 若目标版本的 typeDefinitions 记录宽度与标准规则不等，按实际 interfaces / vtableMethods 条数解耦校验：
    // 避免某版本独立收窄 interfacesStart 或 vtableStart 时导致整张 typeDefinitions 表被拒。
    if let Some(measured_type_size) = entry(metadata, "typeDefinitions") {
        if type_size(&layout, version) != measured_type_size {
            let decoupled_interfaces = index_size(count(metadata, "interfaces"));
            let decoupled_vtable = index_size(count(metadata, "vtableMethods"));
            let candidates = [
                Layout {
                    interfaces_start_index: decoupled_interfaces,
                    ..layout
                },
                Layout {
                    vtable_start_index: decoupled_vtable,
                    ..layout
                },
                Layout {
                    interfaces_start_index: decoupled_interfaces,
                    vtable_start_index: decoupled_vtable,
                    ..layout
                },
            ];
            let matched: Vec<Layout> = candidates
                .iter()
                .copied()
                .filter(|candidate| type_size(candidate, version) == measured_type_size)
                .collect();
            if matched.len() == 1 {
                layout = matched[0];
            }
        }
    }

    layout
}

/// `MetadataMemberReader.With` — a solved width counts only when it is 1/2/4.
fn with_layout(layout: Layout, solved: Option<i32>, apply: impl FnOnce(i32) -> Layout) -> Layout {
    match solved {
        Some(value) if matches!(value, 1 | 2 | 4) => apply(value),
        _ => layout,
    }
}

fn half(value: Option<i32>) -> Option<i32> {
    value
        .filter(|number| number % 2 == 0)
        .map(|number| number / 2)
}

/// `MetadataMemberReader.Entry` — record length: segment length divided by count.
fn entry(metadata: &GlobalMetadata, table: &str) -> Option<i32> {
    let count = count(metadata, table);
    let size = size(metadata, table);
    if count > 0 && size > 0 && size % count == 0 {
        Some(size / count)
    } else {
        None
    }
}

/// `MetadataMemberReader.Pair` — `Il2CppInterfaceOffsetPair` is `{ typeIndex, int32 offset }`.
fn pair(metadata: &GlobalMetadata) -> Option<i32> {
    match entry(metadata, "interfaceOffsets") {
        Some(8) => Some(4),
        Some(6) => Some(2),
        Some(5) => Some(1),
        _ => None,
    }
}

fn index_size(count: i32) -> i32 {
    if count <= u8::MAX as i32 {
        1
    } else if count <= u16::MAX as i32 {
        2
    } else {
        4
    }
}

fn type_size(layout: &Layout, version: i32) -> i32 {
    let mut total: i64 = 8;
    total += if version <= 24 { 4 } else { 0 }; // v24 含 byrefTypeIndex
    total += 3 * layout.type_index as i64;
    total += if version <= 31 { 4 } else { 0 };
    total += layout.generic_container_index as i64;
    total += 4;
    total += layout.field_index as i64;
    total += layout.method_index as i64;
    total += layout.event_index as i64;
    total += layout.property_index as i64;
    total += layout.nested_type_index as i64;
    total += layout.interfaces_start_index as i64;
    total += layout.vtable_start_index as i64;
    total += layout.interface_offsets_start_index as i64;
    total += 16;
    total += 8;
    total as i32
}

fn method_size(layout: &Layout, version: i32) -> i32 {
    let mut total: i64 = 4;
    total += layout.type_definition_index as i64;
    total += layout.type_index as i64;
    total += if version >= 31 { 4 } else { 0 };
    total += layout.parameter_index as i64;
    total += layout.generic_container_index as i64;
    total += 4;
    total += 8;
    total as i32
}

fn generic_container_size(layout: &Layout, version: i32) -> i32 {
    (if version >= 106 { 7 } else { 12 }) + layout.generic_parameter_index
}

// v108 (Unity 6000.6+)：invokerIndicesStart(4) + rgctxRangesStart(4) + rgctxRangesCount(4)
// + staticConstructorStart(TypeDefinitionIndex 窄宽) + staticConstructorCount(4)
fn image_size(layout: &Layout, version: i32) -> i32 {
    let mut total: i64 = 8;
    total += 2 * layout.type_definition_index as i64;
    total += 8;
    total += layout.method_index as i64;
    total += 4;
    total += 8;
    total += if version >= 108 {
        16 + layout.type_definition_index as i64
    } else {
        0
    };
    total as i32
}

fn read_type(
    cursor: &mut MetadataCursor<'_>,
    index: i32,
    layout: &Layout,
    version: i32,
) -> Result<MetadataTypeMembers, BinaryImageError> {
    let name = cursor.string()?;
    let namespace = cursor.string()?;
    let byval = cursor.index(layout.type_index)?;
    if version <= 24 {
        cursor.i32()?; // byrefTypeIndex (v24)
    }

    let declaring = cursor.index(layout.type_index)?;
    let parent = cursor.index(layout.type_index)?;
    if version <= 31 {
        cursor.i32()?;
    }

    let container = cursor.index(layout.generic_container_index)?;
    let flags = cursor.u32()?;
    let field_start = cursor.index(layout.field_index)?;
    let method_start = cursor.index(layout.method_index)?;
    let event_start = cursor.index(layout.event_index)?;
    let property_start = cursor.index(layout.property_index)?;
    let nested_start = cursor.index(layout.nested_type_index)?;
    let interface_start = cursor.index(layout.interfaces_start_index)?;
    let vtable_start = cursor.index(layout.vtable_start_index)?;
    let interface_offset_start = cursor.index(layout.interface_offsets_start_index)?;
    let method_count = cursor.u16()?;
    let property_count = cursor.u16()?;
    let field_count = cursor.u16()?;
    let event_count = cursor.u16()?;
    let nested_count = cursor.u16()?;
    let vtable_count = cursor.u16()?;
    let interface_count = cursor.u16()?;
    let interface_offset_count = cursor.u16()?;
    let bitfield = cursor.u32()?;
    let token = cursor.u32()?;

    let mut members = MetadataTypeMembers::new(
        index,
        name,
        namespace,
        byval,
        declaring,
        parent,
        container,
        flags,
        bitfield,
        token,
        span(field_start, field_count),
        span(method_start, method_count),
        span(event_start, event_count),
        span(property_start, property_count),
        span(nested_start, nested_count),
        span(interface_start, interface_count),
    );
    members.vtable_methods = span(vtable_start, vtable_count);
    members.interface_offsets = span(interface_offset_start, interface_offset_count);
    Ok(members)
}

/// 没有成员时起点是 `kInvalidIndex`（-1），不是 0。
fn span(start: i32, count: i32) -> DefinitionRange {
    if start < 0 || count <= 0 {
        DefinitionRange::new(0, 0)
    } else {
        DefinitionRange::new(start, count)
    }
}

fn read_method(
    cursor: &mut MetadataCursor<'_>,
    index: i32,
    layout: &Layout,
    version: i32,
) -> Result<MetadataMethodMember, BinaryImageError> {
    let name = cursor.string()?;
    let declaring = cursor.index(layout.type_definition_index)?;
    let return_type = cursor.index(layout.type_index)?;
    if version >= 31 {
        cursor.i32()?;
    }

    let parameter_start = cursor.index(layout.parameter_index)?;
    let container = cursor.index(layout.generic_container_index)?;
    let token = cursor.u32()?;
    let flags = cursor.u16()? as u16;
    let implementation = cursor.u16()? as u16;
    let slot = cursor.u16()? as u16;
    let parameter_count = cursor.u16()?;
    Ok(MetadataMethodMember {
        index,
        name,
        declaring_type_index: declaring,
        return_type_index: return_type,
        parameter_start,
        parameter_count,
        generic_container_index: container,
        token,
        flags,
        implementation_flags: implementation,
        slot,
    })
}

fn read_field(
    cursor: &mut MetadataCursor<'_>,
    index: i32,
    layout: &Layout,
) -> Result<MetadataFieldMember, BinaryImageError> {
    Ok(MetadataFieldMember {
        index,
        name: cursor.string()?,
        type_index: cursor.index(layout.type_index)?,
        token: cursor.u32()?,
    })
}

fn read_parameter(
    cursor: &mut MetadataCursor<'_>,
    index: i32,
    layout: &Layout,
) -> Result<MetadataParameterMember, BinaryImageError> {
    let name = cursor.string()?;
    let token = cursor.u32()?;
    Ok(MetadataParameterMember {
        index,
        name,
        type_index: cursor.index(layout.type_index)?,
        token,
    })
}

fn read_property(
    cursor: &mut MetadataCursor<'_>,
    index: i32,
    layout: &Layout,
) -> Result<MetadataPropertyMember, BinaryImageError> {
    Ok(MetadataPropertyMember {
        index,
        name: cursor.string()?,
        get: cursor.index(layout.method_index)?,
        set: cursor.index(layout.method_index)?,
        attributes: cursor.u32()?,
        token: cursor.u32()?,
    })
}

fn read_event(
    cursor: &mut MetadataCursor<'_>,
    index: i32,
    layout: &Layout,
) -> Result<MetadataEventMember, BinaryImageError> {
    Ok(MetadataEventMember {
        index,
        name: cursor.string()?,
        type_index: cursor.index(layout.type_index)?,
        add: cursor.index(layout.method_index)?,
        remove: cursor.index(layout.method_index)?,
        raise: cursor.index(layout.method_index)?,
        token: cursor.u32()?,
    })
}

fn read_container(
    cursor: &mut MetadataCursor<'_>,
    index: i32,
    layout: &Layout,
    version: i32,
) -> Result<MetadataGenericContainer, BinaryImageError> {
    let container = if version >= 106 {
        MetadataGenericContainer {
            index,
            owner_index: cursor.i32()?,
            type_argument_count: cursor.u16()?,
            is_method: cursor.u8()?,
            generic_parameter_start: cursor.index(layout.generic_parameter_index)?,
        }
    } else {
        MetadataGenericContainer {
            index,
            owner_index: cursor.i32()?,
            type_argument_count: cursor.i32()?,
            is_method: cursor.i32()?,
            generic_parameter_start: cursor.index(layout.generic_parameter_index)?,
        }
    };
    Ok(container)
}

fn read_generic_parameter(
    cursor: &mut MetadataCursor<'_>,
    index: i32,
    layout: &Layout,
) -> Result<MetadataGenericParameter, BinaryImageError> {
    let owner = cursor.index(layout.generic_container_index)?;
    let name = cursor.string()?;
    Ok(MetadataGenericParameter {
        index,
        owner_index: owner,
        name,
        constraints_start: cursor.i16()?,
        constraints_count: cursor.i16()?,
        number: cursor.u16()?,
        flags: cursor.u16()?,
    })
}

fn read_image(
    cursor: &mut MetadataCursor<'_>,
    index: i32,
    layout: &Layout,
    version: i32,
) -> Result<MetadataImage, BinaryImageError> {
    let name = cursor.string()?;
    let assembly = cursor.i32()?;
    let type_start = cursor.index(layout.type_definition_index)?;
    let type_count = cursor.u32()? as i32;
    // exportedTypeStart / exportedTypeCount / entryPointIndex / token，之后是特性区间（见 ImageSize）。
    cursor.index(layout.type_definition_index)?;
    cursor.u32()?;
    cursor.index(layout.method_index)?;
    cursor.u32()?;
    let attribute_start = cursor.i32()?;
    let attribute_count = cursor.u32()? as i32;
    let mut rgctx_start = -1;
    let mut rgctx_count = 0;
    if version >= 108 {
        // v108 (Unity 6000.6+)：invokerIndicesStart(4) + rgctxRangesStart(4) + rgctxRangesCount(4)
        // + staticConstructorStart(TypeDefinitionIndex 窄宽，见 MetadataDeserialization.cpp:194) + staticConstructorCount(4)
        cursor.u32()?;
        rgctx_start = cursor.u32()? as i32;
        rgctx_count = cursor.u32()? as i32;
        cursor.index(layout.type_definition_index)?;
        cursor.u32()?;
    }

    let mut image = MetadataImage::new(index, name, assembly, type_start, type_count);
    image.custom_attribute_start = attribute_start;
    image.custom_attribute_count = attribute_count;
    image.rgctx_ranges_start = rgctx_start;
    image.rgctx_ranges_count = rgctx_count;
    Ok(image)
}

/// 逐条读一张表。记录长度必须整除段长度，且（v38 起有条数时）与条数相符。
fn read_table<'m, T>(
    metadata: &'m GlobalMetadata,
    table: &str,
    entry_size: i32,
    mut read: impl FnMut(&mut MetadataCursor<'m>, i32) -> Result<T, BinaryImageError>,
) -> Result<Vec<T>, ReadFailure> {
    let Some(found) = metadata.try_get_table(table) else {
        return Ok(Vec::new());
    };

    if entry_size <= 0 || found.size < 0 {
        return Err(ReadFailure::Reason(format!(
            "表 {table} 的记录长度算出来是 {entry_size}。"
        )));
    }

    let declared = count(metadata, table);
    let row_count = found.size / entry_size;
    if found.size % entry_size != 0 || (declared > 0 && declared != row_count) {
        let mut reason = format!(
            "表 {table}：段长 {} 与记录长 {entry_size} 不整除",
            found.size
        );
        if declared > 0 {
            reason.push_str(&format!("，或条数 {row_count} 与目录里的 {declared} 不符"));
        }
        reason.push_str("，按未知布局处理。");
        return Err(ReadFailure::Reason(reason));
    }

    let data = metadata
        .get_table_slice(table)
        .map_err(ReadFailure::Exception)?;
    let mut rows = Vec::with_capacity(row_count.max(0) as usize);
    for index in 0..row_count {
        let mut cursor = MetadataCursor::new(metadata, data, index * entry_size);
        rows.push(read(&mut cursor, index).map_err(ReadFailure::Exception)?);
    }
    Ok(rows)
}

/// 字段默认值。
fn read_field_defaults(
    metadata: &GlobalMetadata,
    layout: &Layout,
) -> IndexMap<i32, MetadataDefaultValue> {
    let default_data_count = count(metadata, "fieldAndParameterDefaultValueData");
    let data_index_size = if metadata.version() >= 106 {
        index_size(if default_data_count > 0 {
            default_data_count
        } else {
            size(metadata, "fieldAndParameterDefaultValueData")
        })
    } else {
        4
    };
    let field_index_size = if metadata.version() >= 106 {
        layout.field_index
    } else {
        4
    };

    if let Some(size) = entry(metadata, "fieldDefaultValues") {
        if metadata.version() < 106 && matches!(size - 8, 1 | 2 | 4) {
            return read_defaults_sizes(metadata, "fieldDefaultValues", 4, size - 8, 4);
        }
    }

    read_defaults_sizes(
        metadata,
        "fieldDefaultValues",
        field_index_size,
        layout.type_index,
        data_index_size,
    )
}

/// 默认值表：`{ 成员下标, 类型下标, 数据偏移 }`。v31 起同一个成员可能出现多条，取第一条。
fn read_defaults(
    metadata: &GlobalMetadata,
    table: &str,
    member_index_size: i32,
    layout: &Layout,
) -> IndexMap<i32, MetadataDefaultValue> {
    let default_data_count = count(metadata, "fieldAndParameterDefaultValueData");
    let data_index_size = if metadata.version() >= 106 {
        index_size(if default_data_count > 0 {
            default_data_count
        } else {
            size(metadata, "fieldAndParameterDefaultValueData")
        })
    } else {
        4
    };
    read_defaults_sizes(
        metadata,
        table,
        member_index_size,
        layout.type_index,
        data_index_size,
    )
}

fn read_defaults_sizes(
    metadata: &GlobalMetadata,
    table: &str,
    mut member_index_size: i32,
    type_index_size: i32,
    mut data_index_size: i32,
) -> IndexMap<i32, MetadataDefaultValue> {
    let record =
        entry(metadata, table).unwrap_or(member_index_size + type_index_size + data_index_size);
    if record != member_index_size + type_index_size + data_index_size {
        let inferred_member = record - type_index_size - data_index_size;
        if matches!(inferred_member, 1 | 2 | 4) {
            member_index_size = inferred_member;
        } else {
            let inferred_data = record - member_index_size - type_index_size;
            if matches!(inferred_data, 1 | 2 | 4) {
                data_index_size = inferred_data;
            }
        }
    }

    let Some(found) = metadata.try_get_table(table) else {
        return IndexMap::new();
    };
    if !matches!(member_index_size, 1 | 2 | 4)
        || !matches!(type_index_size, 1 | 2 | 4)
        || !matches!(data_index_size, 1 | 2 | 4)
        || found.size < record
        || record == 0
        || found.size % record != 0
    {
        return IndexMap::new();
    }

    let Ok(data) = metadata.get_table_slice(table) else {
        return IndexMap::new();
    };
    let mut builder = IndexMap::new();
    for index in 0..(found.size / record) {
        let mut cursor = MetadataCursor::new(metadata, data, index * record);
        let member = cursor.index(member_index_size).unwrap_or(-1);
        let type_index = cursor.index(type_index_size).unwrap_or(-1);
        let offset = cursor.index(data_index_size).unwrap_or(-1);
        // dataIndex == -1 是 il2cpp 的 kDefaultValueIndexNull：显式默认 null。
        if member >= 0 {
            builder
                .entry(member)
                .or_insert_with(|| MetadataDefaultValue::new(type_index, offset));
        }
    }
    builder
}

/// 纯下标表（嵌套类型、接口、泛型约束）。
fn read_indices(metadata: &GlobalMetadata, table: &str, entry_size: i32) -> Vec<i32> {
    let Some(found) = metadata.try_get_table(table) else {
        return Vec::new();
    };
    if found.size <= 0 {
        return Vec::new();
    }

    let width = match entry(metadata, table) {
        Some(solved) if matches!(solved, 1 | 2 | 4) => solved,
        _ => entry_size,
    };
    if width <= 0 || found.size < width {
        return Vec::new();
    }

    let Ok(data) = metadata.get_table_slice(table) else {
        return Vec::new();
    };
    let row_count = found.size / width;
    let mut builder = Vec::with_capacity(row_count.max(0) as usize);
    for index in 0..row_count {
        let mut cursor = MetadataCursor::new(metadata, data, index * width);
        builder.push(cursor.index(width).unwrap_or(-1));
    }
    builder
}

fn read_vtable_methods(metadata: &GlobalMetadata) -> Vec<u32> {
    let Some(found) = metadata.try_get_table("vtableMethods") else {
        return Vec::new();
    };
    if found.size < 4 || found.size % 4 != 0 {
        return Vec::new();
    }

    let Ok(data) = metadata.get_table_slice("vtableMethods") else {
        return Vec::new();
    };
    let row_count = found.size / 4;
    let mut builder = Vec::with_capacity(row_count.max(0) as usize);
    for i in 0..row_count {
        let at = (i as usize) * 4;
        if let Some(bytes) = data.get(at..at + 4) {
            builder.push(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]));
        }
    }
    builder
}

fn read_interface_offsets(
    metadata: &GlobalMetadata,
    layout: &Layout,
) -> Vec<MetadataInterfaceOffset> {
    let Some(found) = metadata.try_get_table("interfaceOffsets") else {
        return Vec::new();
    };
    if found.size <= 0 {
        return Vec::new();
    }

    let entry_size = entry(metadata, "interfaceOffsets").unwrap_or(layout.type_index + 4);
    let type_index_size = entry_size - 4;
    if !matches!(type_index_size, 1 | 2 | 4) || entry_size <= 0 || found.size % entry_size != 0 {
        return Vec::new();
    }

    let Ok(data) = metadata.get_table_slice("interfaceOffsets") else {
        return Vec::new();
    };
    let row_count = found.size / entry_size;
    let mut builder = Vec::with_capacity(row_count.max(0) as usize);
    for i in 0..row_count {
        let mut cursor = MetadataCursor::new(metadata, data, i * entry_size);
        let type_index = cursor.index(type_index_size).unwrap_or(-1);
        let offset = cursor.i32().unwrap_or(0);
        builder.push(MetadataInterfaceOffset {
            interface_type_index: type_index,
            offset,
        });
    }
    builder
}

/// v106+ (Unity 6000.5+) `typeInlineArrays` 表。
fn read_inline_array_lengths(metadata: &GlobalMetadata, layout: &Layout) -> IndexMap<i32, i32> {
    let Some(found) = metadata.try_get_table("typeInlineArrays") else {
        return IndexMap::new();
    };
    if found.size <= 0 {
        return IndexMap::new();
    }

    let entry_size = entry(metadata, "typeInlineArrays").unwrap_or(layout.type_index + 4);
    let type_index_size = entry_size - 4;
    if !matches!(type_index_size, 1 | 2 | 4) || entry_size <= 0 || found.size % entry_size != 0 {
        return IndexMap::new();
    }

    let Ok(data) = metadata.get_table_slice("typeInlineArrays") else {
        return IndexMap::new();
    };
    let row_count = found.size / entry_size;
    let mut builder = IndexMap::new();
    for i in 0..row_count {
        let mut cursor = MetadataCursor::new(metadata, data, i * entry_size);
        let type_index = cursor.index(type_index_size).unwrap_or(-1);
        let length = cursor.i32().unwrap_or(0);
        if type_index >= 0 && length > 0 {
            builder.insert(type_index, length);
        }
    }
    builder
}

fn count(metadata: &GlobalMetadata, table: &str) -> i32 {
    metadata
        .try_get_table(table)
        .filter(|found| !found.extra_fields.is_empty())
        .map(|found| found.extra_fields[0])
        .unwrap_or(0)
}

fn size(metadata: &GlobalMetadata, table: &str) -> i32 {
    metadata
        .try_get_table(table)
        .map(|found| found.size)
        .unwrap_or(0)
}

/// 一条记录上的顺序读。字段顺序就是磁盘顺序，读错一列后面全错，所以只准顺读。
struct MetadataCursor<'a> {
    metadata: &'a GlobalMetadata,
    data: &'a [u8],
    position: usize,
}

impl<'a> MetadataCursor<'a> {
    fn new(metadata: &'a GlobalMetadata, data: &'a [u8], offset: i32) -> Self {
        Self {
            metadata,
            data,
            position: offset.max(0) as usize,
        }
    }

    fn u32(&mut self) -> Result<u32, BinaryImageError> {
        let end = self
            .position
            .checked_add(4)
            .ok_or_else(|| BinaryImageError::invalid_data("成员记录越界。"))?;
        let bytes = self
            .data
            .get(self.position..end)
            .ok_or_else(|| BinaryImageError::invalid_data("成员记录越界。"))?;
        let value = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        self.position = end;
        Ok(value)
    }

    fn i32(&mut self) -> Result<i32, BinaryImageError> {
        Ok(self.u32()? as i32)
    }

    fn u8(&mut self) -> Result<i32, BinaryImageError> {
        let byte = *self
            .data
            .get(self.position)
            .ok_or_else(|| BinaryImageError::invalid_data("成员记录越界。"))?;
        self.position += 1;
        Ok(byte as i32)
    }

    fn u16(&mut self) -> Result<i32, BinaryImageError> {
        let end = self
            .position
            .checked_add(2)
            .ok_or_else(|| BinaryImageError::invalid_data("成员记录越界。"))?;
        let bytes = self
            .data
            .get(self.position..end)
            .ok_or_else(|| BinaryImageError::invalid_data("成员记录越界。"))?;
        let value = u16::from_le_bytes([bytes[0], bytes[1]]);
        self.position = end;
        Ok(value as i32)
    }

    fn i16(&mut self) -> Result<i32, BinaryImageError> {
        Ok((self.u16()? as u16) as i16 as i32)
    }

    /// 收窄过的下标：一字节的 0xFF 与两字节的 0xFFFF 都是“没有”。
    fn index(&mut self, size: i32) -> Result<i32, BinaryImageError> {
        match size {
            1 => {
                let single = *self
                    .data
                    .get(self.position)
                    .ok_or_else(|| BinaryImageError::invalid_data("成员记录越界。"))?;
                self.position += 1;
                Ok(if single == u8::MAX { -1 } else { single as i32 })
            }
            2 => {
                let pair = self.u16()?;
                Ok(if pair == u16::MAX as i32 { -1 } else { pair })
            }
            _ => self.i32(),
        }
    }

    fn string(&mut self) -> Result<String, BinaryImageError> {
        let index = self.i32()?;
        Ok(self.metadata.string_at(index).unwrap_or_default())
    }
}
