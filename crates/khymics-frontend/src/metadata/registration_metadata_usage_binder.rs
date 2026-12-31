//! Port of `Khymics.Decompiler/Metadata/RegistrationMetadataUsageBinder.cs` (206 lines).
//!
//! C# 的会话级 `TryBind` 捕获 `InvalidDataException` / `OverflowException` /
//! `ArgumentOutOfRangeException`，故 `bind` / `bind_string_literals` 返回
//! `Result<i32, BinaryImageError>`
//! （与 `registration_method_binder.rs` 的 `bind_field_offsets` 同形）。
//!
//! `MetadataFactProviders.StringLiteral` 已落盘为独立模块
//! （`metadata_fact_providers.rs`）；本文件经私有助手 [`string_literal_fact`]
//! 转发到它，只把 `String` 换成 `Arc<str>`。

use std::collections::HashSet;
use std::sync::Arc;

use khymics_core::evidence::{EvidenceConfidence, EvidenceRef, EvidenceSourceKind, ProvenFact};

use crate::binary::elf_image::ElfImage;
use crate::binary::error::BinaryImageError;
use crate::metadata::fact_db::FactDb;
use crate::metadata::fact_models::MetadataRegistration;
use crate::metadata::global_metadata::GlobalMetadata;
use crate::metadata::metadata_fact_providers::MetadataFactProviders;
use crate::metadata::metadata_usage::{MetadataUsage, MetadataUsageEncoding, MetadataUsageKind};

const PAIR_SIZE: i32 = 8;

fn checked_add(left: u64, right: u64) -> Result<u64, BinaryImageError> {
    left.checked_add(right).ok_or(BinaryImageError::Overflow)
}

fn checked_mul(left: u64, right: u64) -> Result<u64, BinaryImageError> {
    left.checked_mul(right).ok_or(BinaryImageError::Overflow)
}

fn evidence_ref(
    source_kind: EvidenceSourceKind,
    confidence: EvidenceConfidence,
    rule_id: &str,
    note: String,
    address_start: u64,
    address_end: u64,
) -> EvidenceRef {
    let mut reference = EvidenceRef::new(source_kind, confidence, rule_id, note);
    reference.address_start = Some(address_start);
    reference.address_end = Some(address_end);
    reference
}

fn in_load_segment(image: &ElfImage, address: u64) -> bool {
    image
        .load_segments
        .iter()
        .any(|segment| segment.contains_memory_address(address))
}

/// 转发到 C# `MetadataFactProviders.StringLiteral`（`metadata_fact_providers.rs`），
/// 只把值换成 `Arc<str>`；证据与置信度原样保留。
fn string_literal_fact(metadata: &GlobalMetadata, index: u32) -> Option<ProvenFact<Arc<str>>> {
    let fact = MetadataFactProviders::string_literal(metadata, index)?;
    Some(ProvenFact::new(
        Arc::from(fact.value.as_str()),
        fact.confidence,
        fact.evidence,
    ))
}

/// C# `public static class RegistrationMetadataUsageBinder`。
pub struct RegistrationMetadataUsageBinder;

impl RegistrationMetadataUsageBinder {
    pub fn bind(
        image: &ElfImage,
        metadata: &GlobalMetadata,
        registration: &ProvenFact<MetadataRegistration>,
        facts: &mut FactDb,
    ) -> Result<i32, BinaryImageError> {
        let mut bound = 0;
        let usages = registration
            .value
            .metadata_usages
            .filter(|table| table.count > 0);
        if let Some(usages) = usages
            && let Some(pairs) = metadata.try_get_table("metadataUsagePairs")
            && pairs.size > 0
            && pairs.size % PAIR_SIZE == 0
        {
            let encoding = if metadata.version() <= 24 {
                MetadataUsageEncoding::legacy_v24()
            } else if metadata.version() >= 108 {
                MetadataUsageEncoding::v108()
            } else {
                MetadataUsageEncoding::top_three_bits()
            };
            let pairs_data = metadata
                .try_get_table_slice("metadataUsagePairs")?
                .ok_or_else(|| {
                    BinaryImageError::invalid_data("metadata 中没有表“metadataUsagePairs”。")
                })?;
            let pairs_offset = pairs.offset;
            let count = pairs.size / PAIR_SIZE;
            let pointer_size =
                u64::try_from(image.pointer_size()).map_err(|_| BinaryImageError::Overflow)?;
            for index in 0..count {
                let offset = pairs_offset
                    .checked_add(
                        index
                            .checked_mul(PAIR_SIZE)
                            .ok_or(BinaryImageError::Overflow)?,
                    )
                    .ok_or(BinaryImageError::Overflow)?;
                // `pairs_data` 是表相对切片（第 0 字节对应 `pairs.offset`），
                // 不能拿绝对文件偏移 `offset` 直接索引；证据地址仍用绝对偏移。
                let pair_start = usize::try_from(
                    index
                        .checked_mul(PAIR_SIZE)
                        .ok_or(BinaryImageError::Overflow)?,
                )
                .map_err(|_| BinaryImageError::Overflow)?;
                let pair = pairs_data
                    .get(pair_start..pair_start + PAIR_SIZE as usize)
                    .ok_or_else(|| {
                        BinaryImageError::argument_out_of_range(format!(
                            "metadataUsagePairs[{index}] 越界。"
                        ))
                    })?;
                let destination = u32::from_le_bytes([pair[0], pair[1], pair[2], pair[3]]);
                let encoded = u32::from_le_bytes([pair[4], pair[5], pair[6], pair[7]]);
                let mut usage = MetadataUsage::default();
                if u64::from(destination) >= usages.count
                    || !encoding.try_decode(encoded, &mut usage)
                {
                    continue;
                }

                let entry_address = checked_add(
                    usages.address,
                    checked_mul(u64::from(destination), pointer_size)?,
                )?;
                let slot_address = image.read_relocated_pointer(entry_address)?;
                if slot_address == 0 || !in_load_segment(image, slot_address) {
                    continue;
                }

                let metadata_start =
                    u64::try_from(offset).map_err(|_| BinaryImageError::Overflow)?;
                let evidence = registration.evidence.add(evidence_ref(
                    EvidenceSourceKind::Metadata,
                    EvidenceConfidence::Fact,
                    "metadata.usage-pair",
                    format!("metadataUsagePairs[{index}] -> metadataUsages[{destination}]"),
                    metadata_start,
                    checked_add(metadata_start, PAIR_SIZE as u64)?,
                ));
                if facts.add_metadata_usage(
                    slot_address,
                    ProvenFact::new(usage, EvidenceConfidence::Fact, evidence),
                ) {
                    bound += 1;
                }
            }
        }

        // Unity 6000.6 (v108): alwaysInitMetadataUsages 指向一组在启动时由 MetadataCache::InitAlwaysInitMetadataUsages
        // 直接按 V108 编码解开的 Il2CppClass** 槽位（不经过 metadataUsagePairs）。
        if metadata.version() >= 108
            && let Some(always_init) = registration
                .value
                .always_init_metadata_usages
                .filter(|table| table.count > 0)
        {
            let pointer_size =
                u64::try_from(image.pointer_size()).map_err(|_| BinaryImageError::Overflow)?;
            let limit = always_init.count.min(1_000_000);
            for index in 0..limit {
                let entry_address =
                    checked_add(always_init.address, checked_mul(index, pointer_size)?)?;
                let slot_address = match image.read_relocated_pointer(entry_address) {
                    Ok(address) => address,
                    Err(BinaryImageError::InvalidData(_)) => continue,
                    Err(error) => return Err(error),
                };

                let mut usage = MetadataUsage::default();
                if slot_address == 0
                    || !in_load_segment(image, slot_address)
                    || !(match image.try_read_pointer(slot_address) {
                        Some(raw_token) => {
                            raw_token != 0
                                && raw_token <= u64::from(u32::MAX)
                                && MetadataUsageEncoding::v108()
                                    .try_decode(raw_token as u32, &mut usage)
                        }
                        None => false,
                    })
                {
                    continue;
                }

                let evidence = registration.evidence.add(evidence_ref(
                    EvidenceSourceKind::Metadata,
                    EvidenceConfidence::Fact,
                    "metadata.always-init-usage",
                    format!("alwaysInitMetadataUsages[{index}] -> 0x{slot_address:X}"),
                    entry_address,
                    checked_add(entry_address, pointer_size)?,
                ));
                if facts.add_metadata_usage(
                    slot_address,
                    ProvenFact::new(usage, EvidenceConfidence::Fact, evidence),
                ) {
                    bound += 1;
                }
            }
        }

        Ok(bound)
    }

    pub fn bind_string_literals(
        image: &ElfImage,
        metadata: &GlobalMetadata,
        registration: &ProvenFact<MetadataRegistration>,
        facts: &mut FactDb,
        script_strings: &[(u64, String)],
    ) -> Result<i32, BinaryImageError> {
        let records = script_strings;
        let Some(usages) = registration
            .value
            .metadata_usages
            .filter(|table| table.count > 0)
        else {
            return Ok(0);
        };
        if usages.count != records.len() as u64
            || records.len() as i64 != i64::from(metadata.string_literal_count())
            || records
                .iter()
                .map(|record| record.0)
                .collect::<HashSet<u64>>()
                .len()
                != records.len()
        {
            return Ok(0);
        }

        let pointer_size =
            u64::try_from(image.pointer_size()).map_err(|_| BinaryImageError::Overflow)?;
        for (index, record) in records.iter().enumerate() {
            let literal_matches = metadata
                .string_literal_at(i32::try_from(index).map_err(|_| BinaryImageError::Overflow)?)
                .is_some_and(|value| value == record.1);
            if !literal_matches
                || record.0 == 0
                || record.0 % pointer_size != 0
                || !in_load_segment(image, record.0)
                || image.read_relocated_pointer(checked_add(
                    usages.address,
                    checked_mul(index as u64, pointer_size)?,
                )?)? != record.0
            {
                return Ok(0);
            }
        }

        let literals: Vec<Option<ProvenFact<Arc<str>>>> = (0..records.len())
            .map(|index| {
                u32::try_from(index)
                    .ok()
                    .and_then(|index| string_literal_fact(metadata, index))
            })
            .collect();
        if literals
            .iter()
            .any(|literal| !literal.as_ref().is_some_and(|fact| fact.can_rewrite()))
        {
            return Ok(0);
        }

        let corpus_evidence = registration.evidence.add(evidence_ref(
            EvidenceSourceKind::Derived,
            EvidenceConfidence::Fact,
            "registration.string-literal-parity",
            format!(
                "{} 项 metadataUsages、script 字符串与 metadata literal 按完整文件序逐项一致",
                records.len()
            ),
            usages.address,
            checked_add(
                usages.address,
                checked_mul(records.len() as u64, pointer_size)?,
            )?,
        ));
        let encoding = MetadataUsageEncoding::for_version(metadata.version());
        let mut bound = 0;
        for (index, record) in records.iter().enumerate() {
            let literal = literals[index].as_ref().expect("checked above");
            let index_u32 = u32::try_from(index).map_err(|_| BinaryImageError::Overflow)?;
            let encoded = encoding.encode(MetadataUsageKind::String, index_u32)?;
            if facts.add_metadata_usage(
                record.0,
                ProvenFact::new(
                    MetadataUsage::new(MetadataUsageKind::String, index_u32, encoded),
                    EvidenceConfidence::Fact,
                    corpus_evidence.union(&literal.evidence),
                ),
            ) {
                bound += 1;
            }
        }

        Ok(bound)
    }
}
