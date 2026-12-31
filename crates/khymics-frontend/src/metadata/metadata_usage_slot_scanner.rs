//! Port of `Khymics.Decompiler/Metadata/MetadataUsageSlotScanner.cs` (317 lines).
//!
//! C# 的会话级 `TryBind` 捕获扫描期异常，故 `scan` / `bind`
//! 返回 `Result<…, BinaryImageError>`。

use khymics_core::evidence::{
    EvidenceConfidence, EvidenceRef, EvidenceSet, EvidenceSourceKind, ProvenFact,
};

use crate::binary::elf_image::ElfImage;
use crate::binary::error::BinaryImageError;
use crate::metadata::fact_db::FactDb;
use crate::metadata::fact_models::MetadataRegistration;
use crate::metadata::global_metadata::GlobalMetadata;
use crate::metadata::metadata_codec::IMetadataCodec;
use crate::metadata::metadata_usage::{MetadataUsage, MetadataUsageEncoding, MetadataUsageKind};

/// <summary>
/// 每种 usage kind 所指表的元素个数。越界判据是这套扫描唯一的强约束，因此这些计数
/// 必须全部来自目标自身——metadata 目录的计数字段，或 MetadataRegistration 的表计数。
/// 计数为 0 表示该 kind 没有可信上界，对应的槽一律不接受。
/// </summary>
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetadataUsageBounds {
    pub type_count: u64,
    pub method_count: u64,
    pub field_ref_count: u64,
    pub string_literal_count: u64,
    pub method_spec_count: u64,
    pub accept_field_rva: bool,
}

impl MetadataUsageBounds {
    pub fn new(
        type_count: u64,
        method_count: u64,
        field_ref_count: u64,
        string_literal_count: u64,
        method_spec_count: u64,
        accept_field_rva: bool,
    ) -> Self {
        Self {
            type_count,
            method_count,
            field_ref_count,
            string_literal_count,
            method_spec_count,
            accept_field_rva,
        }
    }

    pub fn try_get_limit(&self, kind: MetadataUsageKind, limit: &mut u64) -> bool {
        *limit = match kind {
            MetadataUsageKind::TypeInfo | MetadataUsageKind::Type => self.type_count,
            MetadataUsageKind::Method => self.method_count,
            MetadataUsageKind::Field => self.field_ref_count,
            // FieldRva 与 FieldInfo 都走 GetFieldInfoFromIndex → fieldRefs。
            // 2020.3（metadata 27）枚举没有这一项；2021.3 起才有。
            MetadataUsageKind::FieldData => {
                if self.accept_field_rva {
                    self.field_ref_count
                } else {
                    0
                }
            }
            MetadataUsageKind::String => self.string_literal_count,
            MetadataUsageKind::GenericMethod => self.method_spec_count,
            _ => 0,
        };
        *limit > 0
    }

    /// <summary>该 kind 的上界是否来自 MetadataRegistration（而非 metadata 目录）。</summary>
    pub fn comes_from_registration(kind: MetadataUsageKind) -> bool {
        matches!(
            kind,
            MetadataUsageKind::TypeInfo
                | MetadataUsageKind::Type
                | MetadataUsageKind::GenericMethod
        )
    }
}

/// `MetadataUsageSlot`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetadataUsageSlot {
    pub address: u64,
    pub usage: MetadataUsage,
}

impl MetadataUsageSlot {
    pub fn new(address: u64, usage: MetadataUsage) -> Self {
        Self { address, usage }
    }
}

/// `MetadataUsageSlotScan`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetadataUsageSlotScan {
    pub slots: Vec<MetadataUsageSlot>,
    pub token_candidates: i32,
    pub rejected_by_bounds: i32,
    pub rejected_by_relocation: i32,
}

impl MetadataUsageSlotScan {
    pub fn new(
        slots: Vec<MetadataUsageSlot>,
        token_candidates: i32,
        rejected_by_bounds: i32,
        rejected_by_relocation: i32,
    ) -> Self {
        Self {
            slots,
            token_candidates,
            rejected_by_bounds,
            rejected_by_relocation,
        }
    }

    /// C# `MetadataUsageSlotScan.Empty`。
    pub fn empty() -> Self {
        Self {
            slots: Vec::new(),
            token_candidates: 0,
            rejected_by_bounds: 0,
            rejected_by_relocation: 0,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }
}

/// <summary>
/// 扫描可写数据段里的 metadata usage 槽。
///
/// 从 metadata v27 起 usage 槽不再由 <c>MetadataRegistration.metadataUsages</c> 集中列出
/// （v39 上该表计数为 0），而是散布在数据段：每个槽先存一个编码 token，运行期才被替换成
/// 真正的指针。识别只用三条目标侧不变量，没有任何阈值或形状假设：
///
/// 1. 槽值按 <see cref="MetadataUsageEncoding"/> 重新编码后与原值逐位相同；
/// 2. 解出的 index 小于该 kind 所指表的元素个数（<see cref="MetadataUsageBounds"/>）；
/// 3. 槽位于可写、非可执行、有文件内容的 PT_LOAD 段，且自身没有重定位——带重定位的槽
///    存的是真指针，不可能同时是待替换的 token。
/// </summary>
pub struct MetadataUsageSlotScanner;

const CHUNK_BYTES: u64 = 1 << 20;

impl MetadataUsageSlotScanner {
    /// <summary>
    /// <c>Il2CppFieldRef</c> 在 2020–6000 源码里都是 <c>TypeIndex</c> + <c>FieldIndex</c>
    /// 两个 int32。两字段目录没有计数字段，只能靠这个宽度换算条数。
    /// </summary>
    pub const IL2CPP_FIELD_REF_ENTRY_SIZE: i32 = 8;

    /// <summary>
    /// <c>kIl2CppMetadataUsageFieldRva</c> 从 Unity 2021.2 / metadata 29 进入枚举。
    /// 2020.3（v27）的 <c>InitializeRuntimeMetadata</c> 没有这一支。
    /// </summary>
    pub const MINIMUM_FIELD_RVA_METADATA_VERSION: i32 = 29;

    pub fn derive_bounds(
        metadata: &GlobalMetadata,
        registration: &MetadataRegistration,
        codec: Option<&dyn IMetadataCodec>,
        field_ref_entry_size: Option<i32>,
    ) -> MetadataUsageBounds {
        let literals = if metadata.string_literal_count() > 0 {
            u64::try_from(metadata.string_literal_count()).unwrap_or(0)
        } else {
            table_count(metadata, "stringLiteral", None)
        };
        let field_refs = table_count(
            metadata,
            "fieldRefs",
            Some(field_ref_entry_size.unwrap_or(Self::IL2CPP_FIELD_REF_ENTRY_SIZE)),
        );
        MetadataUsageBounds::new(
            registration.types.map(|table| table.count).unwrap_or(0),
            table_count(
                metadata,
                "methods",
                codec.map(|codec| codec.layout().methods.entry_size),
            ),
            field_refs,
            literals,
            registration
                .method_specs
                .map(|table| table.count)
                .unwrap_or_else(|| {
                    table_count(metadata, "methodSpecsOnGenericType", None)
                        + table_count(metadata, "genericMethodSpecsOnType", None)
                        + table_count(metadata, "methodSpecs", None)
                }),
            metadata.version() >= Self::MINIMUM_FIELD_RVA_METADATA_VERSION && field_refs > 0,
        )
    }

    pub fn scan(
        image: &ElfImage,
        bounds: &MetadataUsageBounds,
        encoding: Option<MetadataUsageEncoding>,
    ) -> Result<MetadataUsageSlotScan, BinaryImageError> {
        let rules = encoding.unwrap_or_else(MetadataUsageEncoding::top_three_bits);
        let stride = image.pointer_size();
        let stride_u64 = u64::try_from(stride).map_err(|_| BinaryImageError::Overflow)?;
        let mut slots: Vec<MetadataUsageSlot> = Vec::new();
        let mut candidates: i32 = 0;
        let mut out_of_bounds: i32 = 0;
        let mut relocated: i32 = 0;

        for segment in &image.load_segments {
            if !segment.is_readable() || !segment.is_writable() || segment.is_executable() {
                continue;
            }

            let length = segment.file_size - segment.file_size % stride_u64;
            let mut start: u64 = 0;
            while start < length {
                let take_u64 = CHUNK_BYTES.min(length - start);
                let take = i32::try_from(take_u64).map_err(|_| BinaryImageError::Overflow)?;
                let window_address = segment
                    .virtual_address
                    .checked_add(start)
                    .ok_or(BinaryImageError::Overflow)?;
                let window = image.read_bytes(window_address, take)?;
                let mut offset: i32 = 0;
                while offset + stride <= take {
                    let offset_usize = offset as usize;
                    let raw: u64 = if stride == 8 {
                        u64::from_le_bytes([
                            window[offset_usize],
                            window[offset_usize + 1],
                            window[offset_usize + 2],
                            window[offset_usize + 3],
                            window[offset_usize + 4],
                            window[offset_usize + 5],
                            window[offset_usize + 6],
                            window[offset_usize + 7],
                        ])
                    } else {
                        u64::from(u32::from_le_bytes([
                            window[offset_usize],
                            window[offset_usize + 1],
                            window[offset_usize + 2],
                            window[offset_usize + 3],
                        ]))
                    };
                    let mut usage = MetadataUsage::default();
                    if raw == 0
                        || raw > u64::from(u32::MAX)
                        || !rules.try_decode(raw as u32, &mut usage)
                    {
                        offset += stride;
                        continue;
                    }

                    candidates += 1;
                    let mut limit: u64 = 0;
                    if !bounds.try_get_limit(usage.kind, &mut limit)
                        || u64::from(usage.index) >= limit
                    {
                        out_of_bounds += 1;
                        offset += stride;
                        continue;
                    }

                    let address = segment
                        .virtual_address
                        .checked_add(start)
                        .and_then(|address| address.checked_add(offset as u64))
                        .ok_or(BinaryImageError::Overflow)?;
                    // PT_GNU_RELRO 区域虽位于可写 PT_LOAD 段，但加载期重定位后立即只读；运行期懒初始化的 usage 槽绝不可能位于 RELRO 中。
                    if let Some(relro) = &image.relro_segment
                        && relro.contains_memory_address(address)
                    {
                        offset += stride;
                        continue;
                    }

                    if image.relocations_by_offset.contains_key(&address) {
                        relocated += 1;
                        offset += stride;
                        continue;
                    }

                    slots.push(MetadataUsageSlot::new(address, usage));
                    offset += stride;
                }
                start += CHUNK_BYTES;
            }
        }

        Ok(MetadataUsageSlotScan::new(
            slots,
            candidates,
            out_of_bounds,
            relocated,
        ))
    }

    pub fn bind(
        image: &ElfImage,
        metadata: &GlobalMetadata,
        registration: &ProvenFact<MetadataRegistration>,
        facts: &mut FactDb,
        codec: Option<&dyn IMetadataCodec>,
        field_ref_entry_size: Option<i32>,
    ) -> Result<i32, BinaryImageError> {
        // metadata v24（Unity 2019–2020.1）不在 .data 中存放编码 token，全部 usage 由 metadataUsageLists +
        // metadataUsagePairs + MetadataRegistration.metadataUsages 确定性绑定（RegistrationMetadataUsageBinder）；
        // LegacyV24 的 RequiredMask == 0，若盲扫 .data 会把大量普通整数常量误识别为 usage 槽。
        if metadata.version() <= 24 {
            return Ok(0);
        }

        let bounds =
            Self::derive_bounds(metadata, &registration.value, codec, field_ref_entry_size);
        let missing = missing_bound_kinds(&bounds);
        if !missing.is_empty() {
            facts.diagnostics().warn(
                "METADATA_USAGE_BOUNDS",
                format!(
                    "缺少 {} 的目标侧表计数；对应 usage 槽不予接受。",
                    missing.join("、")
                ),
                None,
            );
        }

        let encoding = if metadata.version() >= 108 {
            MetadataUsageEncoding::v108()
        } else {
            MetadataUsageEncoding::top_three_bits()
        };
        let scan = Self::scan(image, &bounds, Some(encoding))?;
        if scan.slots.is_empty() {
            return Ok(0);
        }

        let bounds_evidence = EvidenceRef::new(
            EvidenceSourceKind::Metadata,
            EvidenceConfidence::Fact,
            "metadata.usage-slot.bounds",
            format!(
                "kind 上界取自目标：types={}、methods={}、fieldRefs={}、stringLiteral={}、methodSpecs={}",
                bounds.type_count,
                bounds.method_count,
                bounds.field_ref_count,
                bounds.string_literal_count,
                bounds.method_spec_count
            ),
        );
        let pointer_size =
            u64::try_from(image.pointer_size()).map_err(|_| BinaryImageError::Overflow)?;
        let mut bound = 0;
        for slot in &scan.slots {
            // 已由 MetadataRegistration（如 v108 alwaysInitMetadataUsages 或 v27/v29 registration 表）确定绑定的地址不重复覆盖。
            if facts.metadata_usages().contains_key(&slot.address) {
                continue;
            }
            let from_registration = MetadataUsageBounds::comes_from_registration(slot.usage.kind);
            let mut token_ref = EvidenceRef::new(
                EvidenceSourceKind::Derived,
                EvidenceConfidence::Fact,
                "metadata.usage-slot.encoded-token",
                format!(
                    "可写数据段槽存 token 0x{:08X}：重编码逐位自洽，kind={:?}、index={} 在目标表计数内，且该槽无重定位",
                    slot.usage.encoded_token, slot.usage.kind, slot.usage.index
                ),
            );
            token_ref.address_start = Some(slot.address);
            token_ref.address_end = Some(
                slot.address
                    .checked_add(pointer_size)
                    .ok_or(BinaryImageError::Overflow)?,
            );
            let mut evidence = EvidenceSet::new([bounds_evidence.clone(), token_ref]);
            let mut confidence = EvidenceConfidence::Fact;
            if from_registration {
                evidence = evidence.union(&registration.evidence);
                confidence = registration.confidence;
            }

            if facts.add_metadata_usage(
                slot.address,
                ProvenFact::new(slot.usage, confidence, evidence),
            ) {
                bound += 1;
            }
        }

        Ok(bound)
    }
}

fn missing_bound_kinds(bounds: &MetadataUsageBounds) -> Vec<&'static str> {
    [
        ("types", bounds.type_count),
        ("methods", bounds.method_count),
        ("fieldRefs", bounds.field_ref_count),
        ("stringLiteral", bounds.string_literal_count),
        ("methodSpecs", bounds.method_spec_count),
    ]
    .into_iter()
    .filter(|(_, value)| *value == 0)
    .map(|(name, _)| name)
    .collect()
}

/// <summary>
/// 表元素个数。三字段目录（v39）直接给出计数，用 <c>size % count == 0</c> 复核它确实
/// 是定宽表的计数；两字段目录只能靠调用方提供的元素宽度换算，换算不整除就返回 0。
/// </summary>
fn table_count(metadata: &GlobalMetadata, name: &str, entry_size: Option<i32>) -> u64 {
    let Some(table) = metadata.try_get_table(name) else {
        return 0;
    };
    if table.size <= 0 {
        return 0;
    }

    if !table.extra_fields.is_empty()
        && table.extra_fields[0] > 0
        && table.size % table.extra_fields[0] == 0
    {
        return u64::try_from(table.extra_fields[0]).unwrap_or(0);
    }

    match entry_size {
        Some(entry_size) if entry_size > 0 && table.size % entry_size == 0 => {
            u64::try_from(table.size / entry_size).unwrap_or(0)
        }
        _ => 0,
    }
}
