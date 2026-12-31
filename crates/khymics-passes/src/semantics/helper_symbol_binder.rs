//! Port of `Khymics.Decompiler/Semantics/HelperSymbolBinder.cs`.

use std::sync::Arc;

use khymics_core::evidence::{EvidenceConfidence, EvidenceRef, EvidenceSet, EvidenceSourceKind};
use khymics_frontend::binary::elf_image::ElfImage;
use khymics_frontend::binary::elf_models::ElfMachine;
use khymics_frontend::profiles::SourceProfileBundle;

use super::helper_operation_map::HelperOperationMap;
use super::runtime_operations::{HelperAddressBinding, HelperAddressBindingTable, HelperIdentity};

/// 用 dynsym 里与源码等价的 C API 绑定 helper 地址。
pub struct HelperSymbolBinder;

impl HelperSymbolBinder {
    pub fn bind(image: &ElfImage, profile: &SourceProfileBundle) -> HelperAddressBindingTable {
        let authorized = HelperOperationMap::authorized_operations(Some(&profile.helper.helpers));
        if authorized.is_empty() {
            return HelperAddressBindingTable::default();
        }

        let mut bindings: Vec<HelperAddressBinding> = Vec::new();
        for symbol in &image.dynamic_symbols {
            if symbol.name.is_empty()
                || symbol.value == 0
                || HelperOperationMap::from_name(Some(&symbol.name))
                    .is_none_or(|operation| !authorized.contains(&operation))
                || !image.load_segments.iter().any(|segment| {
                    segment.is_executable() && segment.contains_memory_address(symbol.value)
                })
            {
                continue;
            }
            let operation = HelperOperationMap::from_name(Some(&symbol.name)).unwrap();
            let evidence = EvidenceSet::new([EvidenceRef {
                source_kind: EvidenceSourceKind::Derived,
                confidence: EvidenceConfidence::Fact,
                rule_id: Arc::from("helper.dynsym"),
                note: Arc::from(format!(
                    "dynsym {} 由 helper catalog 授权为 {}",
                    symbol.name,
                    operation.canonical_name()
                )),
                address_start: Some(symbol.value),
                address_end: Some(symbol.value),
                metadata_token: None,
                image_hash: None,
                unity_profile: Some(Arc::from(profile.content_hash.as_str())),
            }]);
            let identity = HelperIdentity {
                operation,
                name: Arc::from(symbol.name.as_str()),
                effects: HelperOperationMap::default_effects(operation),
                argument_count: None,
                return_type: None,
                managed_type: None,
                argument_map: Arc::from(Vec::<i32>::new()),
                message: None,
            };
            bindings.push(HelperAddressBinding {
                address: symbol.value,
                identity: identity.clone(),
                confidence: EvidenceConfidence::Fact,
                evidence: evidence.clone(),
            });
            if (4..=12).contains(&symbol.size)
                && let Some(target) = Self::try_follow_unconditional_branch(image, symbol.value)
                && target != symbol.value
            {
                let mut tail_identity = identity;
                tail_identity.name = Arc::from(format!("{}+b", symbol.name));
                bindings.push(HelperAddressBinding {
                    address: target,
                    identity: tail_identity,
                    confidence: EvidenceConfidence::Fact,
                    evidence: evidence.add(EvidenceRef {
                        source_kind: EvidenceSourceKind::Derived,
                        confidence: EvidenceConfidence::Fact,
                        rule_id: Arc::from("helper.tail-b"),
                        note: Arc::from(format!("4 字节 B 蹦床 {} → 0x{:X}", symbol.name, target)),
                        address_start: Some(symbol.value),
                        address_end: Some(target),
                        metadata_token: None,
                        image_hash: None,
                        unity_profile: Some(Arc::from(profile.content_hash.as_str())),
                    }),
                });
            }
        }

        HelperAddressBindingTable::new(bindings)
    }

    /// 跟一条无条件 `b target`（可带 1–2 条前导提示）；目标须落在可执行段内。
    pub fn try_follow_unconditional_branch(image: &ElfImage, address: u64) -> Option<u64> {
        if image.machine == ElfMachine::Arm {
            return Self::try_follow_unconditional_branch_arm32(image, address);
        }
        if image.machine != ElfMachine::AArch64 {
            return None;
        }
        // Android 12+ BTI/PAC 构建的导出的蹦床常带 1–2 条前导提示再接 `b target`。
        let mut cursor = address;
        let mut instruction: u32 = 0;
        for _skip in 0..3 {
            instruction = image.try_read_uint32(cursor)?;
            if Self::is_prologue_hint_word(instruction) {
                cursor = cursor.wrapping_add(4);
                continue;
            }
            break;
        }
        if instruction >> 26 != 0b000101 {
            return None;
        }
        let mut imm26 = (instruction & 0x3FF_FFFF) as i32;
        if imm26 & (1 << 25) != 0 {
            imm26 |= 0xFC00_0000u32 as i32;
        }
        let destination = cursor.wrapping_add((imm26 as i64 * 4) as u64);
        if !image
            .load_segments
            .iter()
            .any(|segment| segment.is_executable() && segment.contains_memory_address(destination))
        {
            return None;
        }
        Some(destination)
    }

    /// 跟一条 A32 无条件 `b target`：目标须落在可执行段内。
    fn try_follow_unconditional_branch_arm32(image: &ElfImage, address: u64) -> Option<u64> {
        let word = image.try_read_uint32(address & !1)?;
        if word >> 24 != 0xEA {
            return None;
        }
        let mut imm24 = (word & 0x00FF_FFFF) as i32;
        if imm24 & 0x0080_0000 != 0 {
            imm24 |= 0xFF00_0000u32 as i32;
        }
        let destination = (address & !1)
            .wrapping_add(8)
            .wrapping_add((imm24 as i64 * 4) as u64)
            & 0xFFFF_FFFF;
        if !image.load_segments.iter().any(|segment| {
            segment.is_executable() && segment.contains_memory_address(destination)
        }) {
            return None;
        }
        Some(destination)
    }

    pub fn is_prologue_hint_word(word: u32) -> bool {
        word == 0xD503_201F // nop
            || (word & 0xFFFF_FF3F) == 0xD503_241F // bti / bti c / bti j / bti jc
            || word == 0xD503_233F // paciasp
            || word == 0xD503_237F // pacibsp
    }
}
