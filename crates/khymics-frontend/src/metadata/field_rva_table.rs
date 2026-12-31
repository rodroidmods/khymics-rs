//! Port of `Khymics.Decompiler/Metadata/FieldRvaTable.cs`.
//!
//! `fieldRefs` 与字段 RVA 初值。
//!
//! 2020–6000 的 `Il2CppFieldRef` 都是 `{ TypeIndex, FieldIndex }`，
//! `FieldIndex` 是类型字段表里的局部下标（`GetFieldInfoFromIndex`）。
//! v38 起 `TypeIndex` 按条数收窄；`FieldIndex` 在 v106 之前仍是 4 字节。
//! `InitializeArray` 的 `FieldInfo` 走这张表，数据在
//! `fieldDefaultValues` 指向的 `fieldAndParameterDefaultValueData`。
//!
//! NOTE(port): 消费者契约是 khymics-passes 的 `IFieldInitializerData`
//! （`semantic_resolvers.rs:1447`，`try_get(field_ref_index, byte_count) ->
//! Option<Vec<u8>>`）。khymics-frontend 不能反向实现 khymics-passes 的
//! trait（依赖方向 frontend ← passes），故本类型只提供与该契约同形的
//! 固有方法 [`FieldRvaTable::try_ref`] / [`FieldRvaTable::try_slice`] 以及
//! 全局下标映射注入版的 [`FieldRvaTable::try_get`]；passes 侧的
//! `FactDbSemanticAdapters`（C# `FactDbSemanticAdapters.TryGet`，它持有
//! FactDb 才能把 `(TypeIndex, FieldIndex)` 换成全局字段下标）以一层
//! 会话层适配器（`native_decompiler_session.rs` 的 `FieldRvaAdapter`）已落盘
//! 并转发到这里的 `try_get` 实现该 trait。

use indexmap::IndexMap;

use super::global_metadata::GlobalMetadata;

/// `fieldRefs` 与字段 RVA 初值表（C# `FieldRvaTable`）。
#[derive(Debug)]
pub struct FieldRvaTable {
    refs: Vec<(i32, i32)>,
    data_index_by_field: IndexMap<i32, i32>,
    data_indices: Vec<i32>,
    blob: Vec<u8>,
}

impl FieldRvaTable {
    fn new(
        refs: Vec<(i32, i32)>,
        data_index_by_field: IndexMap<i32, i32>,
        data_indices: Vec<i32>,
        blob: Vec<u8>,
    ) -> Self {
        Self {
            refs,
            data_index_by_field,
            data_indices,
            blob,
        }
    }

    /// C# `FieldRvaTable.TryLoad(GlobalMetadata)`。
    pub fn try_load(metadata: &GlobalMetadata) -> Option<FieldRvaTable> {
        let refs = try_refs(metadata)?;
        let defaults = read_defaults(metadata, "fieldDefaultValues");
        let blob = match metadata.try_get_table_slice("fieldAndParameterDefaultValueData") {
            Ok(Some(data)) => data.to_vec(),
            _ => Vec::new(),
        };
        // 同一块 fieldAndParameterDefaultValueData 里还夹着形参默认值：它们的起点也是边界。不收的话，夹在两块字段数据之间的
        // 形参默认值会让前一块看着变长，正好多出那几个字节的初值就对不上（colordots 的 7273 字节数组后面跟着 7 字节的形参默认值）。
        let mut indices: Vec<i32> = defaults
            .values()
            .copied()
            .chain(
                read_defaults(metadata, "parameterDefaultValues")
                    .values()
                    .copied(),
            )
            .filter(|index| *index >= 0)
            .collect();
        indices.sort_unstable();
        indices.dedup();
        Some(Self::new(refs, defaults, indices, blob))
    }

    /// C# `TryRef(int index, out int typeIndex, out int fieldIndex)`。
    pub fn try_ref(&self, index: i32) -> Option<(i32, i32)> {
        if index < 0 || index as usize >= self.refs.len() {
            return None;
        }
        let (type_index, field_index) = self.refs[index as usize];
        if type_index >= 0 && field_index >= 0 {
            Some((type_index, field_index))
        } else {
            None
        }
    }

    /// 这块字段的初值正好是 `byte_count` 字节才返回。
    /// 下一块默认值的起点就是这段的结尾；对不上不截断。
    ///
    /// C# `TrySlice(int globalFieldIndex, int byteCount, out ReadOnlyMemory<byte> bytes)`。
    pub fn try_slice(&self, global_field_index: i32, byte_count: i32) -> Option<&[u8]> {
        if byte_count <= 0 {
            return None;
        }
        let data_index = *self.data_index_by_field.get(&global_field_index)?;
        if data_index < 0 || data_index as usize > self.blob.len() {
            return None;
        }

        let mut end = self.blob.len() as i64;
        if let Ok(position) = self.data_indices.binary_search(&data_index) {
            if position + 1 < self.data_indices.len() {
                end = self.data_indices[position + 1] as i64;
            }
        }

        // 下一块默认值的起点就是这段的结尾。中间可能空出不到 8 字节：
        // il2cpp 把字段 RVA 按 8 字节对齐（MappedFieldDataAlignment，2020–6000）。
        let data_index_i64 = data_index as i64;
        let span = end - data_index_i64;
        let byte_count_i64 = byte_count as i64;
        if end < data_index_i64
            || end > self.blob.len() as i64
            || span < byte_count_i64
            || span - byte_count_i64 > 8
        {
            return None;
        }

        self.blob
            .get(data_index as usize..data_index as usize + byte_count as usize)
    }

    /// 与消费契约 `IFieldInitializerData::try_get(field_ref_index, byte_count)`
    /// 同形的取数入口；多出的全局下标映射由调用方注入（C# 中是
    /// `FactDbSemanticAdapters` 的 `GlobalFieldIndex(typeIndex, fieldIndex)`，
    /// 它需要 FactDb 才能解算）。结果拷贝为 `Vec<u8>`，与 passes 侧 trait
    /// 的返回形状一致。
    ///
    /// NOTE(port): passes 侧适配器形如
    /// `impl IFieldInitializerData for ... { fn try_get(&self, idx, n) ->
    /// Option<Vec<u8>> { self.field_rva.try_get(idx, n, |t, f|
    /// self.global_field_index(t, f)) } }`。
    pub fn try_get(
        &self,
        field_ref_index: i32,
        byte_count: i32,
        global_field_index: impl Fn(i32, i32) -> Option<i32>,
    ) -> Option<Vec<u8>> {
        let (type_index, field_index) = self.try_ref(field_ref_index)?;
        let global = global_field_index(type_index, field_index)?;
        self.try_slice(global, byte_count).map(<[u8]>::to_vec)
    }
}

/// C# `TryRefs`。
fn try_refs(metadata: &GlobalMetadata) -> Option<Vec<(i32, i32)>> {
    let table = metadata.try_get_table("fieldRefs")?;
    if table.size <= 0 {
        return None;
    }

    let mut count = table.extra_fields.first().copied().unwrap_or(0);
    let entry;
    if count > 0 && table.size % count == 0 {
        entry = table.size / count;
    } else if table.size % 8 == 0 {
        entry = 8;
        count = table.size / 8;
    } else {
        return None;
    }
    if count < 0 {
        return None;
    }

    let mut type_size = type_index_size(metadata).unwrap_or(if entry >= 4 { 4 } else { 0 });
    let mut field_size = entry - type_size;
    if metadata.version() < 106 {
        field_size = 4;
        type_size = entry - field_size;
    }

    if !matches!(type_size, 1 | 2 | 4)
        || !matches!(field_size, 1 | 2 | 4)
        || type_size + field_size != entry
    {
        return None;
    }

    let raw = metadata.get_table_slice("fieldRefs").ok()?;
    let mut refs = Vec::with_capacity(count as usize);
    for index in 0..count {
        let cursor = index as usize * entry as usize;
        let type_index = read_index(raw, cursor, type_size)?;
        let field_index = read_index(raw, cursor + type_size as usize, field_size)?;
        refs.push((type_index, field_index));
    }

    Some(refs)
}

/// C# `TypeIndexSize`。
fn type_index_size(metadata: &GlobalMetadata) -> Option<i32> {
    let table = metadata.try_get_table("interfaceOffsets")?;
    if table.size <= 0 {
        return None;
    }

    let count = table.extra_fields.first().copied().unwrap_or(0);
    let entry = if count > 0 && table.size % count == 0 {
        table.size / count
    } else if table.size % 8 == 0 {
        8
    } else {
        0
    };
    match entry {
        8 => Some(4),
        6 => Some(2),
        5 => Some(1),
        _ => None,
    }
}

/// `fieldDefaultValues` / `parameterDefaultValues`：每项 `{ 成员下标; TypeIndex; int32 数据下标 }`。
/// v38 起 `TypeIndex` 按条数收窄，v39 起 `parameterDefaultValues` 的 `ParameterIndex` 同样可收窄成 1 / 2 字节。
/// 按 `TypeIndexSize` 结合条长精确反推成员下标宽度，避免 v39+ 把 `parameterDefaultValues` 边界全部丢弃。
///
/// C# `ReadDefaults`。
fn read_defaults(metadata: &GlobalMetadata, table_name: &str) -> IndexMap<i32, i32> {
    let mut result: IndexMap<i32, i32> = IndexMap::new();
    let Some(table) = metadata.try_get_table(table_name) else {
        return result;
    };
    if table.size <= 0 {
        return result;
    }

    let mut count = table.extra_fields.first().copied().unwrap_or(0);
    let entry;
    if count > 0 && table.size % count == 0 {
        entry = table.size / count;
    } else if table.size % 12 == 0 {
        entry = 12;
        count = table.size / 12;
    } else {
        return result;
    }
    if count < 0 {
        return result;
    }

    let mut data_index_size = default_value_data_index_size(metadata);
    let known_type_size = type_index_size(metadata);
    let (member_size, type_size);
    if table_name == "fieldDefaultValues" && metadata.version() < 106 {
        member_size = 4;
        type_size = entry - 4 - data_index_size;
    } else if matches!(known_type_size, Some(known) if matches!(entry - known - data_index_size, 1 | 2 | 4))
    {
        let known = known_type_size.expect("matched Some");
        type_size = known;
        member_size = entry - known - data_index_size;
    } else if data_index_size != 4
        && matches!(known_type_size, Some(fallback) if matches!(entry - fallback - 4, 1 | 2 | 4))
    {
        // 防御性回退：若实际条长使用了 4B dataIndex（例如合成单测夹具），不丢失读取。
        let fallback_type = known_type_size.expect("matched Some");
        data_index_size = 4;
        type_size = fallback_type;
        member_size = entry - fallback_type - 4;
    } else {
        member_size = 4;
        type_size = entry - 4 - data_index_size;
    }

    if !matches!(member_size, 1 | 2 | 4)
        || !matches!(type_size, 1 | 2 | 4)
        || !matches!(data_index_size, 1 | 2 | 4)
        || member_size + type_size + data_index_size != entry
    {
        return result;
    }

    let Ok(raw) = metadata.get_table_slice(table_name) else {
        return result;
    };
    for index in 0..count {
        let cursor = index as usize * entry as usize;
        let Some(member) = read_index(raw, cursor, member_size) else {
            continue;
        };
        let Some(data) = read_index(
            raw,
            cursor + member_size as usize + type_size as usize,
            data_index_size,
        ) else {
            continue;
        };
        if member >= 0 {
            result.entry(member).or_insert(data);
        }
    }

    result
}

/// C# `DefaultValueDataIndexSize`。
fn default_value_data_index_size(metadata: &GlobalMetadata) -> i32 {
    if metadata.version() < 106 {
        return 4;
    }
    let Some(data) = metadata.try_get_table("fieldAndParameterDefaultValueData") else {
        return 4;
    };

    let count = match data.extra_fields.first() {
        Some(&first) if first > 0 => first,
        _ => data.size,
    };
    if count <= u8::MAX as i32 {
        1
    } else if count <= u16::MAX as i32 {
        2
    } else {
        4
    }
}

/// 收窄后的无符号哨兵（1B 的 0xFF、2B 的 0xFFFF、4B 的 0xFFFFFFFF）在 libil2cpp `ReadIndex<T>`
/// 中均还原为 -1（`kInvalidIndex` / `kDefaultValueIndexNull`），绝不能当成 255 / 65535 使用。
///
/// C# `ReadIndex`。Rust 侧越界返回 `None`（调用方按整表/整项失败处理），不 panic。
fn read_index(bytes: &[u8], offset: usize, size: i32) -> Option<i32> {
    match size {
        1 => {
            let byte = *bytes.get(offset)?;
            if byte == u8::MAX {
                Some(-1)
            } else {
                Some(i32::from(byte))
            }
        }
        2 => {
            let pair = u16::from_le_bytes([*bytes.get(offset)?, *bytes.get(offset + 1)?]);
            if pair == u16::MAX {
                Some(-1)
            } else {
                Some(i32::from(pair))
            }
        }
        _ => {
            let raw = [
                *bytes.get(offset)?,
                *bytes.get(offset + 1)?,
                *bytes.get(offset + 2)?,
                *bytes.get(offset + 3)?,
            ];
            Some(i32::from_le_bytes(raw))
        }
    }
}
