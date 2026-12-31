//! Port of `Khymics.Decompiler/Semantics/FactDbSemanticAdapters.InitializationIdentity.cs`
//! (additional `impl FactDbSemanticAdapters` block).

use std::collections::HashSet;

use indexmap::{IndexMap, IndexSet};

use khymics_core::evidence::ProvenFact;
use khymics_frontend::metadata::fact_models::MethodDefinition;

use super::fact_db_semantic_adapters::FactDbSemanticAdapters;
use super::fact_db_semantic_adapters_static_result_identity::static_result_signature;

const INITIALIZATION_SCAN_LIMIT: usize = 96;

/// `MethodInitialization`：初始化 helper、槽位串与实参个数。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MethodInitialization {
    pub helper: u64,
    pub slots: String,
    pub arguments: i32,
}

impl FactDbSemanticAdapters {
    /// 这个地址是不是 metadata usage 槽（`IsUsageSlot`）。
    pub fn is_usage_slot(&self, address: u64) -> bool {
        self.facts().metadata_usages().contains_key(&address)
    }

    /// 初始化块指纹相同的唯一方法身份（C# `MethodsWithSameInitialization` 基干）。
    pub fn methods_with_same_initialization(
        &self,
        target: u64,
    ) -> Vec<ProvenFact<MethodDefinition>> {
        if let Some(cached) = self
            .same_initialization_cache()
            .lock()
            .expect("same_initialization poisoned")
            .get(&target)
            .cloned()
        {
            return cached;
        }
        let result = self.methods_with_same_initialization_uncached(target);
        self.same_initialization_cache()
            .lock()
            .expect("same_initialization poisoned")
            .insert(target, result.clone());
        result
    }

    fn methods_with_same_initialization_uncached(
        &self,
        target: u64,
    ) -> Vec<ProvenFact<MethodDefinition>> {
        if self.script_targets_at(target).is_some() {
            return Vec::new();
        }
        let Some(key) = self.initialization_of(target) else {
            return Vec::new();
        };
        let addresses = self.methods_by_initialization(&key);
        let mut matches: Vec<ProvenFact<MethodDefinition>> = Vec::new();
        for address in &addresses {
            if *address == target {
                continue;
            }
            matches.extend(self.methods_at_address(*address));
        }
        if matches.is_empty() {
            return Vec::new();
        }
        fn identity_count(matches: &[ProvenFact<MethodDefinition>]) -> usize {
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
            identities.len()
        }

        // 初始化块相同的几个方法：再比方法体里直接调用的目标。几个候选共有的调用（运行时
        // helper）分不出谁；每个候选自己才调的那几个，副本得全都调到——副本可以多调，
        // 不会少调别人才调的东西。这样的候选恰好一个才认。
        if identity_count(&matches) > 1
            && let Some(calls) = self.direct_call_targets(target, self.function_end_address(target))
        {
            let candidates: Vec<(u64, Option<IndexSet<u64>>)> = addresses
                .iter()
                .filter(|address| **address != target)
                .map(|address| {
                    (
                        *address,
                        self.direct_call_targets(*address, self.function_end_address(*address)),
                    )
                })
                .collect();
            if candidates.iter().all(|(_, calls)| calls.is_some()) {
                let mut shared: IndexSet<u64> = candidates[0]
                    .1
                    .as_ref()
                    .expect("checked above")
                    .clone();
                for (_, candidate_calls) in candidates.iter().skip(1) {
                    let candidate_calls = candidate_calls.as_ref().expect("checked above");
                    shared = shared
                        .iter()
                        .copied()
                        .filter(|item| candidate_calls.contains(item))
                        .collect();
                }
                matches = candidates
                    .iter()
                    .filter(|(_, candidate_calls)| {
                        let candidate_calls = candidate_calls.as_ref().expect("checked above");
                        let own: Vec<u64> = candidate_calls
                            .iter()
                            .copied()
                            .filter(|item| !shared.contains(item))
                            .collect();
                        !own.is_empty() && own.iter().all(|item| calls.contains(item))
                    })
                    .flat_map(|(address, _)| self.methods_at_address(*address))
                    .collect();

                // 还不止一个：调用集合完全相同的那一个才是。
                if identity_count(&matches) > 1 {
                    let same: Vec<ProvenFact<MethodDefinition>> = candidates
                        .iter()
                        .filter(|(_, candidate_calls)| {
                            candidate_calls.as_ref().expect("checked above") == &calls
                        })
                        .flat_map(|(address, _)| self.methods_at_address(*address))
                        .collect();
                    if !same.is_empty() && identity_count(&same) == 1 {
                        matches = same;
                    }
                }
            }
        }

        // 初始化块与直接调用都分不出（同一个类的几个静态属性 getter）：再比初始化之后读进
        // 返回寄存器的是类静态存储的哪几格。
        if identity_count(&matches) != 1 {
            let read = |address: u64| self.read_code_word(address);
            let got = |slot: u64| self.got_target(slot);
            let is_slot = |slot: u64| self.is_usage_slot(slot);
            if let Some(signature) = static_result_signature(target, &read, &got, &is_slot) {
                matches = addresses
                    .iter()
                    .filter(|address| {
                        **address != target
                            && static_result_signature(**address, &read, &got, &is_slot).as_deref()
                                == Some(signature.as_str())
                    })
                    .flat_map(|address| self.methods_at_address(*address))
                    .collect();
                // 返回值只取自类静态存储、不读实参也不写别处：只有一个无参的就是它。
                let parameterless: Vec<ProvenFact<MethodDefinition>> = matches
                    .iter()
                    .filter(|fact| fact.value.parameter_type_indices.is_empty())
                    .cloned()
                    .collect();
                if identity_count(&matches) > 1 && identity_count(&parameterless) == 1 {
                    matches = parameterless;
                }
            }
        }

        // 剩下一个候选也要核对直接调用：候选自己调的每个目标，副本都得调到——或者是副本
        // 多调的某个被调方自己调的（副本没内联那个小方法，候选内联了）。
        if !matches.is_empty() {
            let target_calls = self.direct_call_targets(target, self.function_end_address(target));
            let agreeing: HashSet<(i32, String, Option<u32>, i32)> = addresses
                .iter()
                .filter(|address| **address != target)
                .filter(|address| {
                    let Some(target_calls) = target_calls.as_ref() else {
                        return false;
                    };
                    let Some(own) =
                        self.direct_call_targets(**address, self.function_end_address(**address))
                    else {
                        return false;
                    };
                    let own_calls: Vec<u64> = own.iter().copied().collect();
                    let target_call_list: Vec<u64> = target_calls.iter().copied().collect();
                    Self::calls_explained_by_one_level_of_inlining(
                        &own_calls,
                        &target_call_list,
                        &|callee| {
                            self.direct_call_targets(callee, self.function_end_address(callee))
                                .map(|targets| targets.into_iter().collect())
                                .unwrap_or_default()
                        },
                    )
                })
                .flat_map(|address| self.methods_at_address(*address))
                .map(|fact| {
                    (
                        fact.value.declaring_type_index,
                        fact.value.name.clone(),
                        fact.value.token,
                        fact.value.generic_arity,
                    )
                })
                .collect();
            matches.retain(|fact| {
                agreeing.contains(&(
                    fact.value.declaring_type_index,
                    fact.value.name.clone(),
                    fact.value.token,
                    fact.value.generic_arity,
                ))
            });
        }

        if !matches.is_empty() && identity_count(&matches) == 1 {
            matches
        } else {
            Vec::new()
        }
    }

    /// 从入口线性往后读出方法初始化块（C# `InitializationOf`）。
    pub fn initialization_of(&self, start: u64) -> Option<MethodInitialization> {
        let mut pages: [Option<u64>; 32] = [None; 32];
        let mut addresses: [Option<u64>; 32] = [None; 32];
        let mut written = 0i32;
        let mut arguments = 0i32;
        let mut flag: Option<u64> = None;
        let mut flag_register = -1i32;
        let mut in_block = false;
        let mut helper = 0u64;
        let mut slots: Vec<u64> = Vec::new();

        fn forget(
            pages: &mut [Option<u64>; 32],
            addresses: &mut [Option<u64>; 32],
            written: &mut i32,
            in_block: bool,
            register: usize,
        ) {
            pages[register] = None;
            addresses[register] = None;
            if !in_block && register < 8 {
                *written |= 1 << register;
            }
        }
        fn read_argument(
            arguments: &mut i32,
            written: i32,
            in_block: bool,
            register: usize,
            vector: bool,
        ) {
            let bit = register + if vector { 8 } else { 0 };
            if !in_block && register < 8 && written & (1 << bit) == 0 {
                *arguments |= 1 << bit;
            }
        }

        for index in 0..INITIALIZATION_SCAN_LIMIT {
            let address = start + index as u64 * 4;
            let word = self.read_code_word(address)?;
            let rd = (word & 31) as usize;
            let rn = ((word >> 5) & 31) as usize;

            if word & 0x9F00_0000 == 0x9000_0000 {
                // ADRP
                let immediate = ((((word >> 5) & 0x7_FFFF) << 2) | ((word >> 29) & 3)) as i64;
                let immediate = (immediate << 43) >> 43;
                forget(&mut pages, &mut addresses, &mut written, in_block, rd);
                pages[rd] = Some((address & !0xFFF).wrapping_add((immediate << 12) as u64));
                continue;
            }
            if word & 0xFF80_0000 == 0x9100_0000 {
                // ADD (immediate, 64 位)
                read_argument(&mut arguments, written, in_block, rn, false);
                let page = pages[rn];
                let shift = if word & 0x0040_0000 != 0 { 12 } else { 0 };
                forget(&mut pages, &mut addresses, &mut written, in_block, rd);
                if let Some(base_page) = page {
                    addresses[rd] = Some(base_page + (((word >> 10) & 0xFFF) as u64) << shift);
                }
                continue;
            }
            if word & 0xFFC0_0000 == 0xF940_0000 {
                // LDR Xt, [Xn, #imm]：GOT 项
                read_argument(&mut arguments, written, in_block, rn, false);
                let page = pages[rn];
                forget(&mut pages, &mut addresses, &mut written, in_block, rd);
                if let Some(base_page) = page
                    && let Some(relocated) =
                        self.got_target(base_page + (((word >> 10) & 0xFFF) as u64) * 8)
                {
                    addresses[rd] = Some(relocated);
                }
                continue;
            }
            if word & 0xFFC0_0000 == 0x3940_0000
                && flag.is_none()
                && let Some(flag_page) = pages[rn]
            {
                // LDRB Wt, [Xn, #imm]：s_Il2CppMethodInitialized
                flag = Some(flag_page + ((word >> 10) & 0xFFF) as u64);
                flag_register = rd as i32;
                forget(&mut pages, &mut addresses, &mut written, in_block, rd);
                continue;
            }
            if !in_block
                && flag.is_some()
                && rd as i32 == flag_register
                && (word & 0x7F00_0000 == 0x3500_0000
                    || (word & 0x7F00_0000 == 0x3700_0000
                        && (word >> 19) & 31 == 0
                        && word & 0x8000_0000 == 0))
            {
                in_block = true;
                continue;
            }
            if word & 0xFC00_0000 == 0x9400_0000 {
                // BL
                let Some(slot) = addresses[0] else {
                    return None;
                };
                if !in_block || !self.is_usage_slot(slot) {
                    return None;
                }
                let offset = (((word & 0x03FF_FFFF) as u64) << 38) as i64 >> 36;
                let callee = address.wrapping_add(offset as u64);
                if helper != 0 && callee != helper {
                    return None;
                }
                helper = callee;
                slots.push(slot);
                for register in 0..=18 {
                    pages[register] = None;
                    addresses[register] = None;
                }
                continue;
            }
            if word & 0xFFC0_0000 == 0x3900_0000
                && in_block
                && let Some(store_page) = pages[rn]
                && Some(store_page + ((word >> 10) & 0xFFF) as u64) == flag
            {
                if slots.is_empty() {
                    return None;
                }
                let slots_text = slots
                    .iter()
                    .map(|s| format!("{s:X}"))
                    .collect::<Vec<_>>()
                    .join(",");
                return Some(MethodInitialization {
                    helper,
                    slots: slots_text,
                    arguments,
                });
            }
            if word & 0xFC00_0000 == 0x1400_0000
                || word & 0xFF00_0010 == 0x5400_0000
                || word & 0x7E00_0000 == 0x3400_0000
                || word & 0x7E00_0000 == 0x3600_0000
                || matches!(word & 0xFFFF_FC1F, 0xD65F_0000 | 0xD61F_0000 | 0xD63F_0000)
            {
                return None;
            }
            if word & 0x7FE0_FFE0 == 0x2A00_03E0 {
                read_argument(
                    &mut arguments,
                    written,
                    in_block,
                    ((word >> 16) & 31) as usize,
                    false,
                );
                forget(&mut pages, &mut addresses, &mut written, in_block, rd);
                continue;
            }
            if word & 0xFFBF_FC00 == 0x1E20_4000 {
                read_argument(&mut arguments, written, in_block, rn, true);
                continue;
            }
            if word & 0xBFC0_0000 == 0xB900_0000 || word & 0xBFE0_0C00 == 0xB800_0000 {
                read_argument(&mut arguments, written, in_block, rd, false);
                continue;
            }
            if word & 0x7E40_0000 == 0x2800_0000 && word & 0x0400_0000 == 0 {
                read_argument(&mut arguments, written, in_block, rd, false);
                read_argument(
                    &mut arguments,
                    written,
                    in_block,
                    ((word >> 10) & 31) as usize,
                    false,
                );
                continue;
            }
            if word & 0x3F40_0000 == 0x2D00_0000 || word & 0x3F40_0000 == 0x2C00_0000 {
                read_argument(&mut arguments, written, in_block, rd, true);
                read_argument(
                    &mut arguments,
                    written,
                    in_block,
                    ((word >> 10) & 31) as usize,
                    true,
                );
                continue;
            }
            if word & 0x3F40_0000 == 0x3D00_0000 {
                read_argument(&mut arguments, written, in_block, rd, true);
                continue;
            }
            forget(&mut pages, &mut addresses, &mut written, in_block, rd);
        }
        None
    }
}

#[allow(dead_code)]
fn _marker(_: &IndexMap<u64, u64>) {}

impl FactDbSemanticAdapters {
    fn methods_by_initialization(&self, key: &MethodInitialization) -> Vec<u64> {
        let slot_arc = self.methods_by_initialization_slot();
        if slot_arc
            .lock()
            .expect("methods_by_initialization poisoned")
            .is_none()
        {
            // 不持锁构建：`initialization_of` 的解码路径可能回头查同一缓存，
            // 重入 `std::sync::Mutex` 会死锁。
            let mut index: indexmap::IndexMap<MethodInitialization, Vec<u64>> =
                indexmap::IndexMap::new();
            let addresses: Vec<u64> = self
                .facts()
                .methods()
                .values()
                .filter_map(|m| m.value.native_address)
                .collect();
            for address in addresses {
                if let Some(fingerprint) = self.initialization_of(address) {
                    index.entry(fingerprint).or_default().push(address);
                }
            }
            let mut slot = slot_arc.lock().expect("methods_by_initialization poisoned");
            if slot.is_none() {
                *slot = Some(index);
            }
        }
        slot_arc
            .lock()
            .expect("methods_by_initialization poisoned")
            .as_ref()
            .and_then(|m| m.get(key).cloned())
            .unwrap_or_default()
    }
}
