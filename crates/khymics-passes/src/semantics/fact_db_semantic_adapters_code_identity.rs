//! Port of `Khymics.Decompiler/Semantics/FactDbSemanticAdapters.CodeIdentity.cs`
//! (additional `impl FactDbSemanticAdapters` block).
//! NOTE(port): C# 的 `_identicalCode` / `_methodsByFirstWord` 缓存未移植
//! （每次现算，语义同）；`IL2CPP_TRACE_CODEIDENTITY` 代差诊断未移植。

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexSet;

use khymics_core::evidence::ProvenFact;
use khymics_frontend::metadata::fact_models::MethodDefinition;

use super::fact_db_semantic_adapters::FactDbSemanticAdapters;

const CODE_IDENTITY_LIMIT: usize = 4096;

#[derive(Clone, Copy, PartialEq, Eq)]
enum PcKind {
    Branch,
    Call,
    Address,
    Page,
    Literal,
}

struct PcRelative {
    mask: u32,
    target: u64,
    kind: PcKind,
}

impl FactDbSemanticAdapters {
    /// 与 `target` 代码同一的方法（函数体归一化后相同、且身份唯一）。
    pub fn methods_with_identical_code(&self, target: u64) -> Vec<ProvenFact<MethodDefinition>> {
        if let Some(cached) = self
            .identical_code_cache()
            .lock()
            .expect("identical_code poisoned")
            .get(&target)
            .cloned()
        {
            return cached;
        }
        let result = self.methods_with_identical_code_uncached(target);
        self.identical_code_cache()
            .lock()
            .expect("identical_code poisoned")
            .insert(target, result.clone());
        result
    }

    fn methods_with_identical_code_uncached(
        &self,
        target: u64,
    ) -> Vec<ProvenFact<MethodDefinition>> {
        let Some(first) = self.read_code_word(target) else {
            return Vec::new();
        };
        let Some(body) = normalized_body(self, target) else {
            return Vec::new();
        };
        let bucket_key = Self::first_word_key(first);
        let mut matches: Vec<ProvenFact<MethodDefinition>> = Vec::new();
        let all_addresses = self.methods_by_first_word(bucket_key);
        for address in all_addresses {
            if address == target
                || Self::first_word_key(self.read_code_word(address).unwrap_or(0)) != bucket_key
            {
                continue;
            }
            if normalized_body(self, address).as_deref() == Some(body.as_slice()) {
                matches.extend(self.methods_at_address(address));
            }
        }
        if matches.is_empty() {
            return Vec::new();
        }
        let identities: HashSet<(i32, String, Option<u32>, i32)> = matches
            .iter()
            .map(|m| {
                (
                    m.value.declaring_type_index,
                    m.value.name.clone(),
                    m.value.token,
                    m.value.generic_arity,
                )
            })
            .collect();
        if identities.len() == 1 {
            matches
        } else {
            Vec::new()
        }
    }

    fn methods_by_first_word(&self, bucket_key: u32) -> Vec<u64> {
        let slot_arc = self.methods_by_first_word_slot();
        if slot_arc.lock().expect("first_word poisoned").is_none() {
            // 不持锁构建（同 `methods_by_initialization`：读代码路径可能重入该缓存）。
            let mut index: indexmap::IndexMap<u32, Vec<u64>> = indexmap::IndexMap::new();
            let addresses: Vec<u64> = self
                .facts()
                .methods()
                .values()
                .filter_map(|m| m.value.native_address)
                .collect();
            for address in addresses {
                if let Some(word) = self.read_code_word(address) {
                    index
                        .entry(Self::first_word_key(word))
                        .or_default()
                        .push(address);
                }
            }
            let mut slot = slot_arc.lock().expect("first_word poisoned");
            if slot.is_none() {
                *slot = Some(index);
            }
        }
        slot_arc
            .lock()
            .expect("first_word poisoned")
            .as_ref()
            .and_then(|m| m.get(&bucket_key).cloned())
            .unwrap_or_default()
    }

    /// 首字键（`FirstWordKey`）：PC 相对的首条只按操作码分桶。
    pub fn first_word_key(word: u32) -> u32 {
        match pc_relative(word, 0) {
            Some(rel) => word & rel.mask,
            None => word,
        }
    }

    /// 带符号扩展（`SignExtend`）。
    pub fn sign_extend(value: u32, bits: u32) -> i64 {
        (((value as u64) << (64 - bits)) as i64) >> (64 - bits)
    }

    /// 一级内联能解释的候选（`CallsExplainedByOneLevelOfInlining`）。
    pub fn calls_explained_by_one_level_of_inlining(
        candidate: &[u64],
        copy: &[u64],
        calls_of: &dyn Fn(u64) -> Vec<u64>,
    ) -> bool {
        if candidate.iter().all(|c| copy.contains(c)) {
            return true;
        }
        let mut inlined_there: HashSet<u64> = HashSet::new();
        for extra in copy.iter().filter(|c| !candidate.contains(c)) {
            inlined_there.extend(calls_of(*extra));
        }
        candidate
            .iter()
            .all(|c| copy.contains(c) || inlined_there.contains(c))
    }

    /// 函数体里直接调用（BL）的目标集合；取不完整返回 None（C# `DirectCallTargets`）。
    pub fn direct_call_targets(&self, start: u64, end: Option<u64>) -> Option<IndexSet<u64>> {
        let mut targets: IndexSet<u64> = IndexSet::new();
        if let Some(limit) = end
            && limit > start
            && limit - start <= CODE_IDENTITY_LIMIT as u64 * 4
        {
            let mut address = start;
            while address < limit {
                let word = self.read_code_word(address)?;
                if let Some(rel) = pc_relative(word, address)
                    && rel.kind == PcKind::Call
                {
                    targets.insert(rel.target);
                }
                address += 4;
            }
            return Some(targets);
        }
        let mut furthest = start;
        for index in 0..CODE_IDENTITY_LIMIT {
            let address = start + index as u64 * 4;
            let word = self.read_code_word(address)?;
            if word & 0xFFFF_FC1F == 0xD61F_0000 {
                return None;
            }
            if let Some(rel) = pc_relative(word, address) {
                match rel.kind {
                    PcKind::Call => {
                        targets.insert(rel.target);
                    }
                    PcKind::Branch
                        if rel.target > address
                            && rel.target < start + CODE_IDENTITY_LIMIT as u64 * 4 =>
                    {
                        furthest = furthest.max(rel.target);
                    }
                    _ => {}
                }
            }
            let ends = word & 0xFFFF_FC1F == 0xD65F_0000 || word & 0xFC00_0000 == 0x1400_0000;
            if ends && address >= furthest {
                return Some(targets);
            }
        }
        None
    }
}

fn normalized_body(adapters: &FactDbSemanticAdapters, start: u64) -> Option<Vec<(u32, char, i64)>> {
    let mut words: Vec<u32> = Vec::new();
    let mut furthest = start;
    for index in 0..CODE_IDENTITY_LIMIT {
        let address = start + index as u64 * 4;
        let word = adapters.read_code_word(address)?;
        words.push(word);
        if word & 0xFFFF_FC1F == 0xD61F_0000 {
            return None;
        }
        if let Some(rel) = pc_relative(word, address)
            && rel.kind == PcKind::Branch
            && rel.target > address
            && rel.target < start + CODE_IDENTITY_LIMIT as u64 * 4
        {
            furthest = furthest.max(rel.target);
        }
        let ends = word & 0xFFFF_FC1F == 0xD65F_0000 || word & 0xFC00_0000 == 0x1400_0000;
        if ends && address >= furthest {
            let end = address + 4;
            return Some(
                words
                    .iter()
                    .enumerate()
                    .map(|(position, item)| {
                        if is_guarded_init_argument(&words, position) {
                            (0u32, 'G', 0i64)
                        } else {
                            normalize(*item, start + position as u64 * 4, start, end)
                        }
                    })
                    .collect(),
            );
        }
    }
    None
}

fn normalize(word: u32, address: u64, start: u64, end: u64) -> (u32, char, i64) {
    match pc_relative(word, address) {
        Some(rel)
            if matches!(rel.kind, PcKind::Branch | PcKind::Address)
                && rel.target >= start
                && rel.target < end =>
        {
            (word & rel.mask, 'L', (rel.target - start) as i64)
        }
        Some(rel) => (word & rel.mask, 'A', rel.target as i64),
        None => (word, '-', 0),
    }
}

fn pc_relative(word: u32, address: u64) -> Option<PcRelative> {
    if word & 0x7C00_0000 == 0x1400_0000 {
        let kind = if word & 0x8000_0000 != 0 {
            PcKind::Call
        } else {
            PcKind::Branch
        };
        return Some(PcRelative {
            mask: 0xFC00_0000,
            target: address.wrapping_add(
                (FactDbSemanticAdapters::sign_extend(word & 0x03FF_FFFF, 26) * 4) as u64,
            ),
            kind,
        });
    }
    let imm19 = address
        .wrapping_add((FactDbSemanticAdapters::sign_extend((word >> 5) & 0x7_FFFF, 19) * 4) as u64);
    if word & 0xFF00_0010 == 0x5400_0000 || word & 0x7E00_0000 == 0x3400_0000 {
        return Some(PcRelative {
            mask: 0xFF00_001F,
            target: imm19,
            kind: PcKind::Branch,
        });
    }
    if word & 0x3B00_0000 == 0x1800_0000 {
        return Some(PcRelative {
            mask: 0xFF00_001F,
            target: imm19,
            kind: PcKind::Literal,
        });
    }
    if word & 0x7E00_0000 == 0x3600_0000 {
        return Some(PcRelative {
            mask: 0xFFF8_001F,
            target: address.wrapping_add(
                (FactDbSemanticAdapters::sign_extend((word >> 5) & 0x3FFF, 14) * 4) as u64,
            ),
            kind: PcKind::Branch,
        });
    }
    if word & 0x1F00_0000 == 0x1000_0000 {
        let immediate = FactDbSemanticAdapters::sign_extend(
            ((word >> 5) & 0x7_FFFF) << 2 | ((word >> 29) & 3),
            21,
        );
        return Some(if word & 0x8000_0000 != 0 {
            PcRelative {
                mask: 0x9F00_001F,
                target: (address & !0xFFF).wrapping_add((immediate << 12) as u64),
                kind: PcKind::Page,
            }
        } else {
            PcRelative {
                mask: 0x9F00_001F,
                target: address.wrapping_add(immediate as u64),
                kind: PcKind::Address,
            }
        });
    }
    None
}

fn is_guarded_init_argument(words: &[u32], position: usize) -> bool {
    fn is_adrp_x0(word: u32) -> bool {
        word & 0x9F00_001F == 0x9000_0000
    }
    let page = if position > 0 && is_adrp_x0(words[position - 1]) {
        position - 1
    } else if is_adrp_x0(words[position]) {
        position
    } else {
        return false;
    };
    page > 0
        && page + 2 < words.len()
        && words[page - 1] & 0x7C00_0000 == 0x3400_0000
        && (words[page + 1] & 0xFFC0_03FF == 0x9100_0000
            || words[page + 1] & 0xFFC0_03FF == 0xF940_0000)
        && words[page + 2] & 0xFC00_0000 == 0x9400_0000
}

#[allow(dead_code)]
fn _arc_marker(_: Arc<()>) {}
