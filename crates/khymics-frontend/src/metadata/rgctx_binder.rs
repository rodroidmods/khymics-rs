//! Port of `Khymics.Decompiler/Metadata/RgctxBinder.cs`.
//!
//! 解码 `Il2CppCodeGenModule.rgctxRanges / rgctxs`。
//!
//! libil2cpp `MetadataCache::GetRGCTXs(image, token)` 按
//! `Il2CppTokenRangePair` 二分，再读 `rgctxs[range.start + i]`。
//! token 既可能是方法（`GenericMethod::InflateRGCTXLocked` 填
//! `method->rgctx_data`），也可能是类型（`Class::InitLocked` 填
//! `klass->rgctx_data`）。两张表共用这套字节布局，按 token 分开存。

use std::sync::OnceLock;

use khymics_core::evidence::{
    EvidenceConfidence, EvidenceRef, EvidenceSet, EvidenceSourceKind, ProvenFact,
};

use crate::binary::elf_image::ElfImage;
use crate::profiles::compiled_layout_lookup::CompiledLayoutLookup;
use crate::profiles::source_profile_models::{ClangTypeLayout, SourceProfileBundle};

use super::fact_db::FactDb;
use super::fact_models::{CodeGenModule, RgctxSlot, il2cpp_rgctx_data_type};
use super::global_metadata::GlobalMetadata;
use super::metadata_member_reader;
use super::metadata_usage::{MetadataUsageEncoding, MetadataUsageKind};

const PACKED_RANGE_START_OFFSET: i32 = 4;
const PACKED_RANGE_LENGTH_OFFSET: i32 = 8;
const POINTER_DEFINITION_SIZE: i32 = 16;
const POINTER_DATA_OFFSET: i32 = 8;
const INLINE_DEFINITION_SIZE: i32 = 8;
const INLINE_DATA_OFFSET: i32 = 4;
const V108_VALUE_STRIDE: i32 = 5;
const V108_CONSTRAINED_CALL_TYPE: u8 = 5;
const V108_CONSTRAINED_CALL_METHOD: u8 = 6;
const V108_FIELD_OFFSET_TYPE: u8 = 7;
const V108_FIELD_OFFSET_FIELD: u8 = 8;
const MAXIMUM_SLOTS_PER_TOKEN: i32 = 65_536;

/// `RgctxBinder`。C# `PackedTokenRangePairSize`。
pub struct RgctxBinder;

impl RgctxBinder {
    /// `Il2CppTokenRangePair` 在 2020–6000 源码里都是
    /// `{ uint32_t token; Il2CppRange { int32_t start, length; } }`。
    /// AAPCS64 三个 4 字节字段紧排，12 字节。macOS 宿主探针曾把内嵌
    /// `Il2CppRange` 按 8 对齐量成 16，不能拿去切 Android ELF。
    pub const PACKED_TOKEN_RANGE_PAIR_SIZE: i32 = 12;

    pub fn bind(
        image: &ElfImage,
        facts: &mut FactDb,
        profile: Option<&SourceProfileBundle>,
        metadata: Option<&GlobalMetadata>,
    ) -> i32 {
        bind(image, facts, profile, metadata)
    }

    /// 约束调用项里编码过的方法下标（`GetEncodedIndexType` / `GetDecodedMethodIndex`）：
    /// MethodDef 或 MethodRef（methodSpec）。v108 (Unity 6000.6+) 移除了
    /// `kIl2CppMetadataUsageIl2CppType`，Method 前移为 2、GenericMethod 前移为 5。
    /// 别的种类返回 `None`。
    pub fn decoded_constrained_method(
        encoded: i32,
        metadata_version: i32,
    ) -> Option<(MetadataUsageKind, i32)> {
        decoded_constrained_method(encoded, metadata_version)
    }
}

/// `RgctxBinder.PackedTokenRangePairSize` 的自由常量镜像。
pub const PACKED_TOKEN_RANGE_PAIR_SIZE: i32 = RgctxBinder::PACKED_TOKEN_RANGE_PAIR_SIZE;

/// `RgctxBinder.Bind`。
pub fn bind(
    image: &ElfImage,
    facts: &mut FactDb,
    profile: Option<&SourceProfileBundle>,
    metadata: Option<&GlobalMetadata>,
) -> i32 {
    if let Some(metadata) = metadata
        && metadata.version() >= 108
        && let Some(v108_bound) = try_bind_from_global_metadata(metadata, facts)
    {
        return v108_bound;
    }

    if facts.code_gen_modules().is_empty() {
        return 0;
    }
    let Some(layout) = try_resolve_layout(profile) else {
        return 0;
    };

    // C# 直接枚举 `facts.CodeGenModules.Values` 并在同一 FactDb 上写入 RGCTX；
    // Rust 先克隆模块表，避免 &mut 事实库与迭代借用冲突（顺序保持插入序）。
    let modules: Vec<ProvenFact<CodeGenModule>> =
        facts.code_gen_modules().values().cloned().collect();

    let mut bound: i32 = 0;
    for module in &modules {
        bound += bind_module(
            image,
            facts,
            module,
            layout.range_size,
            layout.start_offset,
            layout.length_offset,
            layout.definition_size,
            layout.type_offset,
            layout.data_offset,
            layout.data_is_pointer,
        );
    }

    bound
}

/// Unity 6000.6（metadata v108）起 `rgctxRanges` 与 `rgctxValues` 移入 `global-metadata.dat`，
/// 每个镜像在 `Il2CppImageDefinition.rgctxRangesStart/Count` 给出它在 `rgctxRanges`（12B `Il2CppTokenRangePair`）
/// 中的区间；`rgctxValues` 每项 5 字节（1B `type` + 4B `data`），其中
/// `(CONSTRAINED_CALL_TYPE=5, CONSTRAINED_CALL_METHOD=6)` 与 `(FIELD_OFFSET_TYPE=7, FIELD_OFFSET_FIELD=8)`
/// 各占连续两项 5B 记录并合成为运行期 `rgctx_data[]` 中的 1 个槽位（见 libil2cpp `GenericMetadata::InflateRGCTXLocked`）。
///
/// 返回 `Some(bound)` 对应 C# 返回 `true`（含 `bound == 0` 时也不再走 ELF 路径）；
/// `None` 对应 C# 返回 `false`。
fn try_bind_from_global_metadata(metadata: &GlobalMetadata, facts: &mut FactDb) -> Option<i32> {
    let ranges_slice = metadata.try_get_table_slice("rgctxRanges").ok().flatten()?;
    let values_slice = metadata.try_get_table_slice("rgctxValues").ok().flatten()?;
    if ranges_slice.is_empty() || values_slice.is_empty() {
        return None;
    }
    let ranges_span: &[u8] = ranges_slice;
    let values_span: &[u8] = values_slice;
    let member_model = metadata_member_reader::try_read(metadata)?;

    let packed_size = PACKED_TOKEN_RANGE_PAIR_SIZE;
    if packed_size <= 0 || V108_VALUE_STRIDE <= 0 {
        return None;
    }
    let total_ranges: i32 = (ranges_span.len() / packed_size as usize) as i32;
    let total_values: i32 = (values_span.len() / V108_VALUE_STRIDE as usize) as i32;
    if total_ranges <= 0 || total_values <= 0 {
        return None;
    }

    let mut bound: i32 = 0;
    let mut any_image_ranges: bool = false;
    for img in &member_model.images {
        if img.rgctx_ranges_start < 0 || img.rgctx_ranges_count <= 0 {
            continue;
        }

        any_image_ranges = true;
        let range_start: i32 = img.rgctx_ranges_start;
        let range_end: i32 =
            (range_start as i64 + img.rgctx_ranges_count as i64).min(total_ranges as i64) as i32;
        let mut r: i32 = range_start;
        while r < range_end {
            let at: usize = (r as usize) * (packed_size as usize);
            let Some(token) = read_u32_le(ranges_span, at) else {
                r += 1;
                continue;
            };
            let Some(start) = read_i32_le(ranges_span, at + PACKED_RANGE_START_OFFSET as usize)
            else {
                r += 1;
                continue;
            };
            let Some(length) = read_i32_le(ranges_span, at + PACKED_RANGE_LENGTH_OFFSET as usize)
            else {
                r += 1;
                continue;
            };
            if token == 0
                || start < 0
                || length <= 0
                || length > MAXIMUM_SLOTS_PER_TOKEN
                || (start as i64 + length as i64) > total_values as i64
            {
                r += 1;
                continue;
            }

            let mut slots: Vec<RgctxSlot> = Vec::with_capacity(length as usize);
            let mut readable: i32 = 0;
            let mut i: i32 = 0;
            while i < length {
                let val_at: usize = ((start + i) as usize) * (V108_VALUE_STRIDE as usize);
                let Some(&raw_type) = values_span.get(val_at) else {
                    slots.push(RgctxSlot::default());
                    i += 1;
                    continue;
                };
                let raw_data: i32 = read_i32_le(values_span, val_at + 1).unwrap_or(0);

                if (raw_type as i32) >= il2cpp_rgctx_data_type::TYPE
                    && (raw_type as i32) <= il2cpp_rgctx_data_type::ARRAY
                {
                    let valid = raw_data >= 0
                        && (if (raw_type as i32) == il2cpp_rgctx_data_type::METHOD {
                            facts.method_specs().is_empty()
                                || facts.method_specs().contains_key(&raw_data)
                        } else {
                            facts.type_models().is_empty()
                                || facts.type_models().contains_key(&raw_data)
                        });
                    if valid {
                        slots.push(RgctxSlot::new(raw_type as i32, raw_data, -1));
                        readable += 1;
                    } else {
                        slots.push(RgctxSlot::default());
                    }
                    i += 1;
                    continue;
                }

                if raw_type == V108_CONSTRAINED_CALL_TYPE {
                    let mut consumed_next: bool = false;
                    if i + 1 < length {
                        let next_at: usize =
                            ((start + i + 1) as usize) * (V108_VALUE_STRIDE as usize);
                        let next_type: Option<u8> = values_span.get(next_at).copied();
                        if next_type == Some(V108_CONSTRAINED_CALL_METHOD) {
                            let next_data: i32 = read_i32_le(values_span, next_at + 1).unwrap_or(0);
                            consumed_next = true;
                            let decoded = decoded_constrained_method(next_data, metadata.version());
                            let accepted = match decoded {
                                Some((usage, method)) => {
                                    !(usage == MetadataUsageKind::GenericMethod
                                        && !facts.method_specs().is_empty()
                                        && !facts.method_specs().contains_key(&method))
                                        && !(usage == MetadataUsageKind::Method
                                            && !facts.methods().is_empty()
                                            && !facts.methods().contains_key(&method))
                                }
                                None => false,
                            };
                            if accepted {
                                let (usage, method) = decoded.unwrap();
                                // 规范化为统一的 TopThreeBits 编码存入 RgctxSlot，确保下游 FactDbSemanticAdapters 跨版本一致解码。
                                match MetadataUsageEncoding::top_three_bits()
                                    .encode(usage, method as u32)
                                {
                                    Ok(canonical) => {
                                        slots.push(RgctxSlot::new(
                                            il2cpp_rgctx_data_type::CONSTRAINED,
                                            canonical as i32,
                                            raw_data,
                                        ));
                                        readable += 1;
                                    }
                                    Err(_) => slots.push(RgctxSlot::default()),
                                }
                            } else {
                                slots.push(RgctxSlot::default());
                            }
                            i += 1;
                            // 已消费下一项；外层再进 1 次即对应 C# 的 `i++` + 循环递增。
                        }
                    }
                    if !consumed_next {
                        slots.push(RgctxSlot::default());
                    }
                    i += 1;
                    continue;
                }

                if raw_type == V108_FIELD_OFFSET_TYPE {
                    let mut consumed_next: bool = false;
                    if i + 1 < length {
                        let next_index: usize =
                            ((start + i + 1) as usize) * (V108_VALUE_STRIDE as usize);
                        if values_span.get(next_index).copied() == Some(V108_FIELD_OFFSET_FIELD) {
                            let field_data: i32 =
                                read_i32_le(values_span, next_index + 1).unwrap_or(0);
                            consumed_next = true;
                            slots.push(RgctxSlot::new(
                                il2cpp_rgctx_data_type::FIELD_OFFSET,
                                field_data,
                                raw_data,
                            ));
                            readable += 1;
                            i += 1;
                        }
                    }
                    if !consumed_next {
                        // 字段偏移对在运行期 rgctx_data[] 中同样占 1 个槽位，保留占位以维持后续槽号精确对齐。
                        slots.push(RgctxSlot::default());
                    }
                    i += 1;
                    continue;
                }

                slots.push(RgctxSlot::default());
                i += 1;
            }

            if readable == 0 {
                r += 1;
                continue;
            }

            let evidence = EvidenceSet::new([EvidenceRef::new(
                EvidenceSourceKind::Metadata,
                EvidenceConfidence::Fact,
                "metadata.v108.rgctx",
                format!(
                    "{} token 0x{:08X} 的 {}/{} 项 v108 RGCTX",
                    img.name,
                    token,
                    readable,
                    slots.len()
                ),
            )]);
            if matches!(
                facts.add_rgctx(&img.name, token, slots, &evidence, EvidenceConfidence::Fact),
                Ok(true)
            ) {
                bound += readable;
            }
            r += 1;
        }
    }

    if any_image_ranges { Some(bound) } else { None }
}

#[allow(clippy::too_many_arguments)]
fn bind_module(
    image: &ElfImage,
    facts: &mut FactDb,
    module: &ProvenFact<CodeGenModule>,
    range_size: i32,
    start_offset: i32,
    length_offset: i32,
    definition_size: i32,
    type_offset: i32,
    data_offset: i32,
    data_is_pointer: bool,
) -> i32 {
    let Some(ranges) = module.value.rgctx_ranges else {
        return 0;
    };
    let Some(definitions) = module.value.rgctx_definitions else {
        return 0;
    };
    if ranges.count == 0
        || definitions.count == 0
        || range_size <= 0
        || definition_size <= 0
        || ranges.count > ((i32::MAX / range_size) as u64)
        || definitions.count > ((i32::MAX / definition_size) as u64)
    {
        return 0;
    }

    let count: i32 = ranges.count as i32;
    let Some(total_bytes) = count.checked_mul(range_size) else {
        return 0;
    };
    let bytes: &[u8] = match image.read_bytes(ranges.address, total_bytes) {
        Ok(bytes) => bytes,
        Err(_) => return 0,
    };

    let mut bound: i32 = 0;
    let mut index: i32 = 0;
    while index < count {
        let at: usize = (index as usize) * (range_size as usize);
        let token = read_u32_le(bytes, at);
        let start = read_i32_le(bytes, at + start_offset.max(0) as usize);
        let length = read_i32_le(bytes, at + length_offset.max(0) as usize);
        let (Some(token), Some(start), Some(length)) = (token, start, length) else {
            index += 1;
            continue;
        };
        if token == 0
            || start < 0
            || length <= 0
            || length > MAXIMUM_SLOTS_PER_TOKEN
            || (start as i64 + length as i64) as u64 > definitions.count
        {
            index += 1;
            continue;
        }

        let mut slots: Vec<RgctxSlot> = vec![RgctxSlot::default(); length as usize];
        let mut readable: i32 = 0;
        let mut slot: i32 = 0;
        while slot < length {
            let address = (start as i64 + slot as i64)
                .checked_mul(definition_size as i64)
                .and_then(|disp| u64::try_from(disp).ok())
                .and_then(|disp| definitions.address.checked_add(disp));
            let Some(address) = address else {
                slot += 1;
                continue;
            };
            match try_read_slot(
                image,
                facts,
                address,
                type_offset,
                data_offset,
                data_is_pointer,
            ) {
                Some(entry) => {
                    slots[slot as usize] = entry;
                    readable += 1;
                }
                None => {
                    trace_dropped(
                        image,
                        &module.value.name,
                        token,
                        slot,
                        address,
                        type_offset,
                        data_offset,
                        data_is_pointer,
                        facts,
                    );
                }
            }
            slot += 1;
        }

        if readable == 0 {
            index += 1;
            continue;
        }

        let start_address = definitions
            .address
            .checked_add(
                (start as u64)
                    .checked_mul(definition_size as u64)
                    .unwrap_or(0),
            )
            .unwrap_or(definitions.address);
        let end_address = definitions
            .address
            .checked_add(
                ((start as i64 + length as i64) as u64)
                    .checked_mul(definition_size as u64)
                    .unwrap_or(0),
            )
            .unwrap_or(definitions.address);
        let mut evidence_ref = EvidenceRef::new(
            EvidenceSourceKind::Registration,
            module.confidence,
            "registration.rgctx",
            format!(
                "{} token 0x{:08X} 的 {}/{} 项 RGCTX",
                module.value.name, token, readable, length
            ),
        );
        evidence_ref.address_start = Some(start_address);
        evidence_ref.address_end = Some(end_address);
        let evidence = module.evidence.add(evidence_ref);
        if matches!(
            facts.add_rgctx(
                &module.value.name,
                token,
                slots,
                &evidence,
                module.confidence
            ),
            Ok(true)
        ) {
            bound += readable;
        }
        index += 1;
    }

    bound
}

// IL2CPP_TRACE_RGCTXBIND=1：每个读不出来的 RGCTX 项打一行（模块、token、槽号、种类、原始数据），看是哪一步丢的。
fn trace_binding() -> bool {
    static TRACE_BINDING: OnceLock<bool> = OnceLock::new();
    *TRACE_BINDING.get_or_init(|| {
        std::env::var("IL2CPP_TRACE_RGCTXBIND")
            .map(|value| value == "1")
            .unwrap_or(false)
    })
}

#[allow(clippy::too_many_arguments)]
fn trace_dropped(
    image: &ElfImage,
    module: &str,
    token: u32,
    slot: i32,
    address: u64,
    type_offset: i32,
    data_offset: i32,
    data_is_pointer: bool,
    facts: &FactDb,
) {
    if !trace_binding() {
        return;
    }

    let kind_address = checked_offset(address, type_offset);
    let kind = kind_address
        .and_then(|at| image.try_read_uint32(at))
        .map(|value| value.to_string())
        .unwrap_or_else(|| "?".to_string());
    let mut data: String = "?".to_string();
    let mut index: String = "?".to_string();
    if data_is_pointer {
        match kind_address
            .and_then(|_| checked_offset(address, data_offset))
            .and_then(|at| image.read_relocated_pointer(at).ok())
        {
            Some(pointer) => {
                data = format!("0x{pointer:X}");
                index = if pointer != 0 {
                    image
                        .try_read_uint32(pointer)
                        .map(|pointed| pointed.to_string())
                        .unwrap_or_else(|| "?".to_string())
                } else {
                    "?".to_string()
                };
            }
            None => {
                // C# 区分「未重定位」与普通读失败：read_relocated_pointer 抛 InvalidDataException 时记 unrelocated。
                data = if checked_offset(address, data_offset)
                    .map(|at| image.read_relocated_pointer(at))
                    .map(|result| result.is_err())
                    .unwrap_or(false)
                {
                    "unrelocated".to_string()
                } else {
                    "?".to_string()
                };
            }
        }
    } else if let Some(at) = checked_offset(address, data_offset)
        && let Some(inline) = image.try_read_uint32(at)
    {
        index = inline.to_string();
    }

    eprintln!(
        "[rgctx-bind] {module}\t0x{token:08X}\t[{slot}]\tkind={kind}\tdata={data}\tindex={index}\tmethodSpecs={}\ttypes={}",
        facts.method_specs().len(),
        facts.type_models().len()
    );
}

fn try_read_slot(
    image: &ElfImage,
    facts: &FactDb,
    address: u64,
    type_offset: i32,
    data_offset: i32,
    data_is_pointer: bool,
) -> Option<RgctxSlot> {
    let kind_address = checked_offset(address, type_offset)?;
    let kind = image.try_read_uint32(kind_address)?;
    if (kind as i32) < il2cpp_rgctx_data_type::TYPE
        || (kind as i32) > il2cpp_rgctx_data_type::CONSTRAINED
    {
        return None;
    }

    let data_index: i32;
    if data_is_pointer {
        let data_address = checked_offset(address, data_offset)?;
        let data: u64 = image.read_relocated_pointer(data_address).ok()?;

        if data == 0 {
            return None;
        }
        let index: u32 = image.try_read_uint32(data)?;

        // 2022+ 完整泛型共享的约束调用（`il2cpp_codegen_runtime_constrained_call`）：data 指向
        // `Il2CppRGCTXConstrainedData { TypeIndex __typeIndex; uint32_t __encodedMethodIndex; }`，方法下标与 metadata usage
        // 同一种编码（高 3 位是 MethodDef / MethodRef，GlobalMetadata::GetConstrainedCallFromRgctxDefinition）。槽里记被调的方法。
        if (kind as i32) == il2cpp_rgctx_data_type::CONSTRAINED {
            let encoded_address = data.checked_add(4)?;
            let encoded: u32 = image.try_read_uint32(encoded_address)?;
            let (usage, method) = decoded_constrained_method(encoded as i32, 0)?;
            if usage == MetadataUsageKind::GenericMethod
                && !facts.method_specs().is_empty()
                && !facts.method_specs().contains_key(&method)
            {
                return None;
            }
            if usage == MetadataUsageKind::Method
                && !facts.methods().is_empty()
                && !facts.methods().contains_key(&method)
            {
                return None;
            }

            return Some(RgctxSlot::new(
                il2cpp_rgctx_data_type::CONSTRAINED,
                encoded as i32,
                index as i32,
            ));
        }

        data_index = index as i32;
    } else {
        let data_address = checked_offset(address, data_offset)?;
        let encoded: u32 = image.try_read_uint32(data_address)?;
        if (encoded as i32) < 0 {
            return None;
        }
        data_index = encoded as i32;
    }

    if data_index < 0 {
        return None;
    }

    if (kind as i32) == il2cpp_rgctx_data_type::METHOD {
        if !facts.method_specs().is_empty() && !facts.method_specs().contains_key(&data_index) {
            return None;
        }
    } else if !facts.type_models().is_empty() && !facts.type_models().contains_key(&data_index) {
        return None;
    }

    Some(RgctxSlot::new(kind as i32, data_index, -1))
}

/// 约束调用项里编码过的方法下标（`GetEncodedIndexType` / `GetDecodedMethodIndex`）：MethodDef 或 MethodRef（methodSpec）。
/// v108 (Unity 6000.6+) 移除了 `kIl2CppMetadataUsageIl2CppType`，Method 前移为 2、GenericMethod 前移为 5。
/// 别的种类返回 `None`。
pub fn decoded_constrained_method(
    encoded: i32,
    metadata_version: i32,
) -> Option<(MetadataUsageKind, i32)> {
    let bits: u32 = encoded as u32;
    let raw_kind: u32 = (bits & 0xE000_0000) >> 29;
    let usage = if metadata_version >= 108 {
        match raw_kind {
            2 => MetadataUsageKind::Method,
            5 => MetadataUsageKind::GenericMethod,
            _ => MetadataUsageKind::Invalid,
        }
    } else {
        match raw_kind {
            0 => MetadataUsageKind::Invalid,
            1 => MetadataUsageKind::TypeInfo,
            2 => MetadataUsageKind::Type,
            3 => MetadataUsageKind::Method,
            4 => MetadataUsageKind::Field,
            5 => MetadataUsageKind::String,
            6 => MetadataUsageKind::GenericMethod,
            7 => MetadataUsageKind::FieldData,
            _ => MetadataUsageKind::Invalid,
        }
    };
    let index: i32 = if (1..=24).contains(&metadata_version) {
        (bits & 0x1FFF_FFFF) as i32
    } else {
        ((bits & 0x1FFF_FFFE) >> 1) as i32
    };
    if usage == MetadataUsageKind::Method || usage == MetadataUsageKind::GenericMethod {
        Some((usage, index))
    } else {
        None
    }
}

struct RgctxLayout {
    range_size: i32,
    start_offset: i32,
    length_offset: i32,
    definition_size: i32,
    type_offset: i32,
    data_offset: i32,
    data_is_pointer: bool,
}

/// TokenRangePair 一律按 AAPCS64 紧排 12 字节。RGCTX 定义：2020 是内嵌
/// `Il2CppRGCTXDefinitionData`（int32），2021+ 是 `const void*`。
/// 没有画像时沿用指针形态，给单元测试夹具用。
fn try_resolve_layout(profile: Option<&SourceProfileBundle>) -> Option<RgctxLayout> {
    let range_size: i32 = PACKED_TOKEN_RANGE_PAIR_SIZE;
    let start_offset: i32 = PACKED_RANGE_START_OFFSET;
    let length_offset: i32 = PACKED_RANGE_LENGTH_OFFSET;

    let Some(profile) = profile else {
        return Some(RgctxLayout {
            range_size,
            start_offset,
            length_offset,
            definition_size: POINTER_DEFINITION_SIZE,
            type_offset: 0,
            data_offset: POINTER_DATA_OFFSET,
            data_is_pointer: true,
        });
    };

    let (definition_size, type_offset, data_offset, data_is_pointer) =
        try_rgctx_definition_layout(profile)?;
    Some(RgctxLayout {
        range_size,
        start_offset,
        length_offset,
        definition_size,
        type_offset,
        data_offset,
        data_is_pointer,
    })
}

fn try_rgctx_definition_layout(profile: &SourceProfileBundle) -> Option<(i32, i32, i32, bool)> {
    let mut pointer_from_source: bool = false;
    let mut found_source: bool = false;
    for structure in &profile.layout.structs {
        if structure.name != "Il2CppRGCTXDefinition" {
            continue;
        }

        found_source = true;
        pointer_from_source = structure
            .fields
            .iter()
            .any(|field| field.name == "data" && field.r#type.contains('*'));
        break;
    }

    let compiled =
        CompiledLayoutLookup::find(Some(&profile.compiled_layouts), "Il2CppRGCTXDefinition");
    if let Some(compiled) =
        compiled.filter(|layout| layout.size > 0 && layout.size <= i32::MAX as u64)
    {
        let definition_size: i32 = compiled.size as i32;
        let type_offset: i32 = offset_of(compiled, "type", 0);
        let compiled_data: i32 = offset_of(
            compiled,
            "data",
            if pointer_from_source {
                POINTER_DATA_OFFSET
            } else {
                INLINE_DATA_OFFSET
            },
        );
        let data_offset: i32 = compiled_data;
        let data_is_pointer: bool = pointer_from_source || definition_size - data_offset >= 8;
        return if definition_size >= 8 && data_offset < definition_size {
            Some((definition_size, type_offset, data_offset, data_is_pointer))
        } else {
            None
        };
    }

    if !found_source {
        return None;
    }

    if pointer_from_source {
        return Some((POINTER_DEFINITION_SIZE, 0, POINTER_DATA_OFFSET, true));
    }

    Some((INLINE_DEFINITION_SIZE, 0, INLINE_DATA_OFFSET, false))
}

fn offset_of(layout: &ClangTypeLayout, field: &str, fallback: i32) -> i32 {
    CompiledLayoutLookup::try_offset(Some(layout), field)
        .and_then(|offset| i32::try_from(offset).ok())
        .unwrap_or(fallback)
}

fn checked_offset(address: u64, offset: i32) -> Option<u64> {
    if offset >= 0 {
        address.checked_add(offset as u64)
    } else {
        address.checked_sub(offset.unsigned_abs() as u64)
    }
}

fn read_u32_le(bytes: &[u8], at: usize) -> Option<u32> {
    let slice = bytes.get(at..at.checked_add(4)?)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_i32_le(bytes: &[u8], at: usize) -> Option<i32> {
    read_u32_le(bytes, at).map(|value| value as i32)
}
