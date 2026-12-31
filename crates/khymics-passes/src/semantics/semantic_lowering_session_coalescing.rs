//! Port of `Khymics.Decompiler/Semantics/SemanticLoweringSession.Coalescing.cs` (941 lines).
//!
//! φ 拷贝的合并（出 SSA 时的 copy coalescing）。方法名按已落地 partial 的 snake_case 口径
//! （`representative`/`web_size`/`operation_positions`，见 linear_pointers）。
//!
//! NOTE(port) — 与 lead core 的接口注意点：
//! - `Value`/`ValueWithType`/`ValueCore` 在 C# 属于 **Expressions** partial，不在本文件；
//! - `definition()` 在 C# 属于 **Arrays** partial（SemanticLoweringSession.Arrays.cs:3368），
//!   本文件先给一个扫描式 shim（语义同 C# 的 TryAdd 首胜，后续 Arrays 落地时删除）；
//! - `successor_targets`/`exception_targets` 在 C# 属于 core partial，本文件先给等价实现；
//! - core 结构体没有 `_reachableBits` 缓存字段，`reachable_bits` 每次现算闭包（结果集相同，无记忆化）；
//! - `representative` 在 C# 带路径压缩写回，本文件按 `&self` 口径无写回
//!   （linear_pointers 的 `readable_at(&self)` 需要此签名），结果不变、仅少压缩加速；
//!   `web_size`/`semantic_types`/`operation_positions` 经 RefCell 惰性建表写回，与 C# 一致；
//! - 操作身份键：`operation_positions`/`semantic_types` 用操作在源方法块内的指针地址
//!   （`op as *const SsaOperation as usize`，同 stack_reload_analysis::operation_key 先例），
//!   不用 operation_match_key，后者是为跨分配克隆对齐用的。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    BlockId, MachineOpcode, SsaBlock, SsaMethod, SsaOperation, SsaValueId, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::semantic_lowering_session::SemanticLoweringSession;
use crate::analysis::ssa_liveness_analysis::{SsaLivenessAnalysis, SsaLivenessResult};
use crate::analysis::type_constraint_propagation::TypeConstraintPropagationPass;

/// 存储类别。C# `StorageClass` (Coalescing.cs:771)。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum StorageClass {
    /// 类型未知或冲突：按可合并处理。
    Unclassified,
    Boolean,
    Integer,
    Real,
    Reference,
    Value,
}

/// AAPCS64 整数实参寄存器 x0–x7 在调用输入里的个数（其后是 v0–v7，再是 x8）。
const GENERAL_ARGUMENT_REGISTERS: i32 = 8;
/// 未解析的不返回助手最多读的整数实参数：`__cxa_throw(obj, tinfo, dtor)`。
const UNRESOLVED_NORETURN_INTEGER_ARGUMENTS: i32 = 3;

impl<'a> SemanticLoweringSession<'a> {
    /// 出 SSA 合并之后，在 `use_op` 处再读一遍 `address` 的输入还是不是那些值。
    /// C# `AddressInputsReadableAt` (Coalescing.cs:37)。
    pub(crate) fn address_inputs_readable_at(
        &self,
        address: &SsaOperation,
        use_op: &SsaOperation,
    ) -> bool {
        if self.coalesced.is_empty() {
            return true;
        }
        self.ensure_operation_positions();
        let positions_guard = self.operation_positions.borrow();
        let Some(positions) = positions_guard.as_ref() else {
            return false;
        };
        for input in address.inputs.iter() {
            let variable = self.representative(*input);
            if self.web_size(variable) <= 1 {
                continue;
            }
            let (Some(start), Some(end)) = (
                positions.get(&(address as *const SsaOperation as usize)),
                positions.get(&(use_op as *const SsaOperation as usize)),
            ) else {
                return false;
            };
            if start.0 != end.0 || start.1 >= end.1 {
                return false;
            }
            let operations = &self.source.blocks[&start.0].operations;
            for index in (start.1 + 1)..end.1 {
                for output in operations[index as usize].outputs.iter() {
                    if *output != *input && self.representative(*output) == variable {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// 地址值按定义链往回重建时，每条展开定义的输入在 `use_op` 处仍是同一个值。
    /// C# `AddressChainReadableAt` (:83)。
    pub(crate) fn address_chain_readable_at(
        &self,
        address: SsaValueId,
        use_op: &SsaOperation,
        depth: i32,
    ) -> bool {
        if self.coalesced.is_empty() || depth > 8 {
            return true;
        }
        let Some(definition) = self.definition(address) else {
            return true;
        };
        let expanded = match definition.opcode {
            MachineOpcode::Copy => definition.inputs.len() == 1,
            MachineOpcode::Multiply | MachineOpcode::Add => definition.inputs.len() >= 2,
            _ => false,
        };
        expanded
            && self.address_inputs_readable_at(definition, use_op)
            && definition
                .inputs
                .iter()
                .all(|input| self.address_chain_readable_at(*input, use_op, depth + 1))
    }

    /// 合并进同一个变量的 SSA 版本有几个（含代表元自己）。C# `WebSize` (:102)。
    pub(crate) fn web_size(&self, variable: SsaValueId) -> i32 {
        if self.web_sizes.borrow().is_none() {
            // C# 惰性建表：每个合流成员给其代表元计数（首见从 1 起再 +1）。
            let mut built: IndexMap<SsaValueId, i32> = IndexMap::new();
            for member in self.coalesced.keys() {
                let representative = self.representative(*member);
                let entry = built.entry(representative).or_insert(1);
                *entry += 1;
            }
            *self.web_sizes.borrow_mut() = Some(built);
        }
        self.web_sizes
            .borrow()
            .as_ref()
            .and_then(|sizes| sizes.get(&variable).copied())
            .unwrap_or(1)
    }

    pub(crate) fn ensure_operation_positions(&self) {
        if self.operation_positions.borrow().is_some() {
            return;
        }
        let mut positions: IndexMap<usize, (BlockId, i32)> = IndexMap::new();
        for block in self.source.blocks.values() {
            for (index, operation) in block.operations.iter().enumerate() {
                positions
                    .entry(operation as *const SsaOperation as usize)
                    .or_insert((block.id, index as i32));
            }
        }
        *self.operation_positions.borrow_mut() = Some(positions);
    }

    /// 合并后代表这个值的那个值。C# `Representative` (:135)（无路径压缩写回，见文件头）。
    pub(crate) fn representative(&self, id: SsaValueId) -> SsaValueId {
        let mut root = id;
        let mut guard = 0;
        while let Some(next) = self.coalesced.get(&root) {
            if *next == root || guard >= 4096 {
                break;
            }
            root = *next;
            guard += 1;
        }
        root
    }

    pub(crate) fn is_clobbered(&self, id: SsaValueId) -> bool {
        if self.clobbered.contains(&id) {
            return true;
        }
        let rep = self.representative(id);
        if self.clobbered.contains(&rep) {
            return true;
        }
        self.clobbered
            .iter()
            .any(|&clobbered| self.representative(clobbered) == rep)
    }

    pub(crate) fn is_uninformative_clobber(&self, id: SsaValueId) -> bool {
        self.is_uninformative_clobber_depth(id, 0)
    }

    fn is_uninformative_clobber_depth(&self, id: SsaValueId, depth: i32) -> bool {
        if depth > 16 {
            return false;
        }
        if self.is_clobbered(id) {
            return true;
        }
        let rep = self.representative(id);
        let Some(definition) = self.definition(rep).or_else(|| self.definition(id)) else {
            return false;
        };
        match definition.opcode {
            khymics_core::ir::MachineOpcode::Copy => definition
                .inputs
                .first()
                .is_some_and(|input| self.is_uninformative_clobber_depth(*input, depth + 1)),
            khymics_core::ir::MachineOpcode::Phi => {
                !definition.inputs.is_empty()
                    && definition
                        .inputs
                        .iter()
                        .all(|input| self.is_uninformative_clobber_depth(*input, depth + 1))
            }
            _ => false,
        }
    }

    pub(crate) fn liveness(&mut self) -> &SsaLivenessResult {
        if self.ssa_liveness.is_none() {
            self.ssa_liveness = Some(SsaLivenessAnalysis::compute(self.source));
        }
        self.ssa_liveness.as_ref().unwrap()
    }

    /// C# `BuildCoalescing` (:158)。
    pub(crate) fn build_coalescing(&mut self) {
        if self.phi_copies.is_empty() {
            return;
        }

        let mut use_blocks: HashMap<SsaValueId, HashSet<BlockId>> = HashMap::new();
        let mut definitions: HashMap<SsaValueId, (BlockId, i32)> = HashMap::new();
        let mut used_outside_calls: HashSet<SsaValueId> = HashSet::new();
        for block in self.source.blocks.values() {
            for (index, operation) in block.operations.iter().enumerate() {
                let is_call = matches!(
                    operation.opcode,
                    MachineOpcode::Call | MachineOpcode::TailCall
                );
                for input in operation.inputs.iter() {
                    Self::record(&mut use_blocks, *input, block.id);
                    if !is_call {
                        used_outside_calls.insert(*input);
                    }
                }
                // φ 实参读的是这条边的起点块，不是 φ 所在的块。
                for input in operation.phi_inputs.iter() {
                    Self::record(&mut use_blocks, input.value, input.predecessor);
                }
                for output in operation.outputs.iter() {
                    definitions.insert(*output, (block.id, index as i32));
                }
            }
        }

        // 每个 φ 目标可能在哪些块里被写（宁可保守）。
        let mut write_sites: HashMap<SsaValueId, HashSet<BlockId>> = HashMap::new();
        for ((edge_source, _), copies) in self.phi_copies.clone() {
            for copy in copies.iter() {
                Self::record(&mut write_sites, copy.target, edge_source);
                if let Some(site) = definitions.get(&copy.source) {
                    Self::record(&mut write_sites, copy.target, site.0);
                }
            }
        }

        let liveness = self.liveness().clone();
        let live_in = &liveness.live_in;
        let live_out = &liveness.live_out;
        let source: &SsaMethod = self.source;

        // Web 成员/定义/写点集（Chaitin/Briggs Web 合并语义）。
        let mut web_members: HashMap<SsaValueId, Vec<SsaValueId>> = HashMap::new();
        let mut web_defs: HashMap<SsaValueId, Vec<(BlockId, i32)>> = HashMap::new();
        let mut web_write_sites: HashMap<SsaValueId, HashSet<BlockId>> = HashMap::new();

        fn members_of<'m>(
            web_members: &'m mut HashMap<SsaValueId, Vec<SsaValueId>>,
            rep: SsaValueId,
        ) -> &'m mut Vec<SsaValueId> {
            web_members.entry(rep).or_insert_with(|| vec![rep])
        }
        fn defs_of<'m>(
            web_defs: &'m mut HashMap<SsaValueId, Vec<(BlockId, i32)>>,
            definitions: &HashMap<SsaValueId, (BlockId, i32)>,
            rep: SsaValueId,
        ) -> &'m mut Vec<(BlockId, i32)> {
            web_defs
                .entry(rep)
                .or_insert_with(|| match definitions.get(&rep) {
                    Some(site) => vec![*site],
                    None => Vec::new(),
                })
        }
        fn write_sites_of<'m>(
            web_write_sites: &'m mut HashMap<SsaValueId, HashSet<BlockId>>,
            write_sites: &HashMap<SsaValueId, HashSet<BlockId>>,
            rep: SsaValueId,
        ) -> &'m mut HashSet<BlockId> {
            web_write_sites
                .entry(rep)
                .or_insert_with(|| write_sites.get(&rep).cloned().unwrap_or_default())
        }

        // 只被调用按 ABI 推测性地当 x8 读的 φ 不是源码里的变量（见 C# 注释）。
        let speculative = TypeConstraintPropagationPass::speculative_result_register_webs(source);
        let mut merged_sources: HashMap<SsaValueId, Vec<(BlockId, BlockId)>> = HashMap::new();

        let phi_edges: Vec<(
            (BlockId, BlockId),
            Arc<[super::semantic_lowering_session::PhiEdgeCopy]>,
        )> = self
            .phi_copies
            .iter()
            .map(|(edge, copies)| (*edge, copies.clone()))
            .collect();
        for ((source_block, target_block), copies) in &phi_edges {
            let (source_block, target_block) = (*source_block, *target_block);
            if !source.blocks.contains_key(&source_block) {
                continue;
            }
            let placeholders = if self.is_dead_end(target_block) {
                Some(self.placeholder_call_inputs(target_block, &used_outside_calls, &use_blocks))
            } else {
                None
            };
            for copy in copies.iter() {
                if (placeholders
                    .as_ref()
                    .is_some_and(|p| p.contains(&copy.target)))
                    || (speculative.contains(&copy.target)
                        && self.target_classes(copy.target).len() > 1)
                {
                    continue;
                }

                let src_rep = self.representative(copy.source);
                let tgt_rep = self.representative(copy.target);
                if src_rep == tgt_rep {
                    continue;
                }

                let Some(definition) = definitions.get(&copy.source).copied() else {
                    continue;
                };
                let Some(owner) = source.blocks.get(&definition.0) else {
                    continue;
                };
                let Some(live) = live_out.get(&definition.0) else {
                    continue;
                };
                if live.contains(copy.target)
                    || Self::reads_after(owner, definition.1, copy.target)
                    || !self.is_local_valued(copy.source)
                    || !self.same_storage_class(copy.source, copy.target)
                    || !self.web_types_compatible(src_rep, tgt_rep, &mut web_members)
                    || !Self::used_only_in(&use_blocks, copy.source, definition.0, source_block)
                {
                    continue;
                }

                // 传递 Web 干涉检查。
                if Self::webs_interfere(
                    src_rep,
                    tgt_rep,
                    &mut web_members,
                    &mut web_defs,
                    &definitions,
                    source,
                    live_in,
                    live_out,
                ) {
                    continue;
                }

                let tgt_writes =
                    write_sites_of(&mut web_write_sites, &write_sites, tgt_rep).clone();
                let src_writes =
                    write_sites_of(&mut web_write_sites, &write_sites, src_rep).clone();
                let src_defs = defs_of(&mut web_defs, &definitions, src_rep).clone();

                if definition.0 != source_block
                    && self.clobbered(&tgt_writes, definition.0, source_block, target_block)
                {
                    continue;
                }

                let mut transitive_clobber = false;
                if let Some(src_inherited) = merged_sources.get(&src_rep).cloned() {
                    for inherited_pair in &src_inherited {
                        if (inherited_pair.0 != inherited_pair.1
                            && self.clobbered(
                                &tgt_writes,
                                inherited_pair.0,
                                inherited_pair.1,
                                target_block,
                            ))
                            || (inherited_pair.0 != source_block
                                && self.clobbered(
                                    &tgt_writes,
                                    inherited_pair.0,
                                    source_block,
                                    target_block,
                                ))
                        {
                            transitive_clobber = true;
                            break;
                        }
                    }
                }
                if !transitive_clobber {
                    for src_def in &src_defs {
                        if src_def.0 != source_block
                            && self.clobbered(&tgt_writes, src_def.0, source_block, target_block)
                        {
                            transitive_clobber = true;
                            break;
                        }
                    }
                }
                if !transitive_clobber
                    && let Some(existing_merged) = merged_sources.get(&tgt_rep).cloned()
                {
                    for existing_pair in &existing_merged {
                        if existing_pair.0 != existing_pair.1
                            && self.clobbered(
                                &src_writes,
                                existing_pair.0,
                                existing_pair.1,
                                target_block,
                            )
                        {
                            transitive_clobber = true;
                            break;
                        }
                    }
                }
                if transitive_clobber {
                    continue;
                }

                // 同一个 φ 目标 Web 的另一路来源已经改名成它了。
                let others_snapshot = merged_sources.get(&tgt_rep).cloned();
                if let Some(others) = &others_snapshot
                    && others.iter().any(|other| {
                        other.0 == definition.0
                            || src_defs.iter().any(|d| d.0 == other.0)
                            || (other.0 == source_block && definition.0 != source_block)
                            || (definition.0 == other.1 && other.0 != other.1)
                    })
                {
                    continue;
                }

                // 合并 srcRep → tgtRep。
                self.coalesced.insert(src_rep, tgt_rep);
                {
                    let src_members = members_of(&mut web_members, src_rep).clone();
                    members_of(&mut web_members, tgt_rep).extend(src_members);
                }
                defs_of(&mut web_defs, &definitions, tgt_rep).extend(src_defs.clone());
                write_sites_of(&mut web_write_sites, &write_sites, tgt_rep)
                    .extend(src_writes.iter().copied());
                let inherited = merged_sources.remove(&src_rep);
                let others = merged_sources.entry(tgt_rep).or_default();
                others.push((definition.0, source_block));
                if let Some(inherited) = inherited {
                    others.extend(inherited);
                }
            }
        }
    }

    fn webs_interfere(
        web_a: SsaValueId,
        web_b: SsaValueId,
        web_members: &mut HashMap<SsaValueId, Vec<SsaValueId>>,
        web_defs: &mut HashMap<SsaValueId, Vec<(BlockId, i32)>>,
        definitions: &HashMap<SsaValueId, (BlockId, i32)>,
        source: &SsaMethod,
        live_in: &IndexMap<BlockId, crate::analysis::ssa_liveness_analysis::LiveSet>,
        live_out: &IndexMap<BlockId, crate::analysis::ssa_liveness_analysis::LiveSet>,
    ) -> bool {
        fn members_of<'m>(
            web_members: &'m mut HashMap<SsaValueId, Vec<SsaValueId>>,
            rep: SsaValueId,
        ) -> &'m mut Vec<SsaValueId> {
            web_members.entry(rep).or_insert_with(|| vec![rep])
        }
        fn defs_of<'m>(
            web_defs: &'m mut HashMap<SsaValueId, Vec<(BlockId, i32)>>,
            definitions: &HashMap<SsaValueId, (BlockId, i32)>,
            rep: SsaValueId,
        ) -> &'m mut Vec<(BlockId, i32)> {
            web_defs
                .entry(rep)
                .or_insert_with(|| match definitions.get(&rep) {
                    Some(site) => vec![*site],
                    None => Vec::new(),
                })
        }
        let members_a = members_of(web_members, web_a).clone();
        let members_b = members_of(web_members, web_b).clone();
        let defs_a = defs_of(web_defs, definitions, web_a).clone();
        let defs_b = defs_of(web_defs, definitions, web_b).clone();
        for def_a in &defs_a {
            for member_b in &members_b {
                if Self::is_live_after_def_pub(
                    source,
                    definitions,
                    live_in,
                    live_out,
                    *def_a,
                    *member_b,
                ) {
                    return true;
                }
            }
        }
        for def_b in &defs_b {
            for member_a in &members_a {
                if Self::is_live_after_def_pub(
                    source,
                    definitions,
                    live_in,
                    live_out,
                    *def_b,
                    *member_a,
                ) {
                    return true;
                }
            }
        }
        false
    }

    fn is_live_after_def_pub(
        source: &SsaMethod,
        definitions: &HashMap<SsaValueId, (BlockId, i32)>,
        live_in: &IndexMap<BlockId, crate::analysis::ssa_liveness_analysis::LiveSet>,
        live_out: &IndexMap<BlockId, crate::analysis::ssa_liveness_analysis::LiveSet>,
        def_site: (BlockId, i32),
        other: SsaValueId,
    ) -> bool {
        let Some(owner) = source.blocks.get(&def_site.0) else {
            return false;
        };
        let def_op = &owner.operations[def_site.1 as usize];
        let other_in_live_out = live_out
            .get(&def_site.0)
            .is_some_and(|set| set.contains(other));
        let other_in_live_in = live_in
            .get(&def_site.0)
            .is_some_and(|set| set.contains(other));
        if def_op.opcode == MachineOpcode::Phi {
            if other_in_live_in {
                return true;
            }
            return definitions.get(&other).is_some_and(|other_def| {
                other_def.0 == def_site.0
                    && owner.operations[other_def.1 as usize].opcode == MachineOpcode::Phi
                    && (other_in_live_out || Self::reads_after(owner, other_def.1, other))
            });
        }
        let defined_before = other_in_live_in
            || match definitions.get(&other) {
                Some(other_def) => other_def.0 == def_site.0 && other_def.1 < def_site.1,
                None => def_site.0 == source.entry_block,
            };
        defined_before && (other_in_live_out || Self::reads_after(owner, def_site.1, other))
    }

    fn web_types_compatible(
        &self,
        web_a: SsaValueId,
        web_b: SsaValueId,
        web_members: &mut HashMap<SsaValueId, Vec<SsaValueId>>,
    ) -> bool {
        let members_a = web_members
            .entry(web_a)
            .or_insert_with(|| vec![web_a])
            .clone();
        let members_b = web_members
            .entry(web_b)
            .or_insert_with(|| vec![web_b])
            .clone();
        for a in &members_a {
            let a_class = self.classify(*a);
            let a_exact = self.concrete_value_or_enum_key(*a);
            for b in &members_b {
                let b_class = self.classify(*b);
                if a_class != b_class
                    && a_class != StorageClass::Unclassified
                    && b_class != StorageClass::Unclassified
                {
                    return false;
                }
                // 两个不同具体值类型结构体或两个不同具体枚举类型绝不能合进同一个局部。
                let b_exact = self.concrete_value_or_enum_key(*b);
                if let (Some((left_key, left_is_enum)), Some((right_key, right_is_enum))) =
                    (&a_exact, &b_exact)
                    && (left_is_enum != right_is_enum
                        || !TypeKey::same_definition(left_key, right_key))
                {
                    return false;
                }
            }
        }
        true
    }

    /// 从定义块走到这条 φ 边的起点，中途是否可能有人改写 φ 目标。C# `Clobbered` (:506)。
    fn clobbered(
        &mut self,
        sites: &HashSet<BlockId>,
        definition_block: BlockId,
        edge_source: BlockId,
        phi_block: BlockId,
    ) -> bool {
        sites
            .iter()
            .copied()
            .chain(std::iter::once(phi_block))
            .filter(|site| *site != definition_block && *site != edge_source)
            .any(|site| {
                self.is_reachable(definition_block, site) && self.is_reachable(site, edge_source)
            })
    }

    fn is_reachable(&mut self, from: BlockId, to: BlockId) -> bool {
        self.ensure_reachability_graph();
        let (Some(from_ordinal), Some(to_ordinal)) = (
            self.block_ordinals
                .as_ref()
                .and_then(|m| m.get(&from).copied()),
            self.block_ordinals
                .as_ref()
                .and_then(|m| m.get(&to).copied()),
        ) else {
            return false;
        };
        let bits = self.reachable_bits(from_ordinal);
        let to = to_ordinal as usize;
        (bits[to >> 6] & (1u64 << (to & 63))) != 0
    }

    fn ensure_reachability_graph(&mut self) {
        if self.block_ordinals.is_some() {
            return;
        }
        let count = self.source.blocks.len();
        let mut ordinals: IndexMap<BlockId, i32> = IndexMap::new();
        let blocks: Vec<&SsaBlock> = self.source.blocks.values().collect();
        for (index, block) in blocks.iter().enumerate() {
            ordinals.insert(block.id, index as i32);
        }
        let mut successors: Vec<Vec<i32>> = Vec::with_capacity(count);
        for block in &blocks {
            // 可达性图必须同时包含普通边与异常边。
            let mut targets = Self::successor_targets(block);
            targets.extend(self.exception_targets(block));
            let mut seen: HashSet<BlockId> = HashSet::new();
            let mut mapped = Vec::new();
            for target in targets {
                if seen.insert(target)
                    && let Some(ordinal) = ordinals.get(&target)
                {
                    mapped.push(*ordinal);
                }
            }
            successors.push(mapped);
        }
        self.block_ordinals = Some(ordinals);
        self.successor_ordinals = Some(successors);
        self.reach_words = ((count + 63) >> 6) as i32;
        self.reach_stack = Some(vec![0; count]);
    }

    /// 从 `from_ordinal` 出发可达的块位图（现算闭包，无记忆化——core 无该缓存字段，见文件头）。
    /// C# `ReachableBits` (:571)。
    fn reachable_bits(&mut self, from_ordinal: i32) -> Vec<u64> {
        self.ensure_reachability_graph();
        let words = self.reach_words as usize;
        let mut bits = vec![0u64; words];
        let mut stack: Vec<i32> = Vec::new();
        let visit = |target: i32, bits: &mut Vec<u64>, stack: &mut Vec<i32>| {
            let target = target as usize;
            let word = target >> 6;
            let mask = 1u64 << (target & 63);
            if bits[word] & mask != 0 {
                return;
            }
            bits[word] |= mask;
            stack.push(target as i32);
        };
        let successors = self.successor_ordinals.as_ref().unwrap()[from_ordinal as usize].clone();
        for successor in successors {
            visit(successor, &mut bits, &mut stack);
        }
        while let Some(current) = stack.pop() {
            let nexts = self.successor_ordinals.as_ref().unwrap()[current as usize].clone();
            for successor in nexts {
                visit(successor, &mut bits, &mut stack);
            }
        }
        bits
    }

    fn successors(&self, block: BlockId) -> Vec<BlockId> {
        match self.source.blocks.get(&block) {
            Some(found) => Self::successor_targets(found),
            None => Vec::new(),
        }
    }

    /// 没有任何后继的块：以不返回的调用（抛出助手）收尾。C# `IsDeadEnd` (:627)。
    fn is_dead_end(&self, block: BlockId) -> bool {
        self.successors(block).is_empty()
    }

    /// 不返回的收尾块里那次调用读到的、却不是被调方真实实参的输入值。C# `PlaceholderCallInputs` (:644)。
    fn placeholder_call_inputs(
        &self,
        block: BlockId,
        used_outside_calls: &HashSet<SsaValueId>,
        use_blocks: &HashMap<SsaValueId, HashSet<BlockId>>,
    ) -> HashSet<SsaValueId> {
        let mut placeholders: HashSet<SsaValueId> = HashSet::new();
        let Some(found) = self.source.blocks.get(&block) else {
            return placeholders;
        };
        let Some(call) = found.operations.iter().rev().find(|operation| {
            matches!(
                operation.opcode,
                MachineOpcode::Call | MachineOpcode::TailCall
            )
        }) else {
            return placeholders;
        };

        let mut real: HashSet<i32> = HashSet::new();
        let managed = self.resolved_call(call)
            .filter(|fact| fact.can_rewrite());
        if let Some(managed) = &managed {
            let binding = &managed.value;
            if let Some(receiver) = binding.receiver_input_index {
                real.insert(receiver);
            }
            for index in binding.argument_input_indices.iter() {
                real.insert(*index);
            }
            // 隐藏的 MethodInfo* 跟在最后一个整数实参后面。
            let last_integer = real
                .iter()
                .copied()
                .filter(|index| *index < GENERAL_ARGUMENT_REGISTERS)
                .max()
                .unwrap_or(-1);
            if last_integer + 1 < GENERAL_ARGUMENT_REGISTERS {
                real.insert(last_integer + 1);
            }
        } else if let Some(helper) = self.try_resolve_helper(call)
            && let Some(count) = helper.0.argument_count
        {
            for index in 0..count.min(GENERAL_ARGUMENT_REGISTERS) {
                real.insert(index);
            }
        } else {
            for index in 0..UNRESOLVED_NORETURN_INTEGER_ARGUMENTS {
                real.insert(index);
            }
        }

        if let Some(attrs) = &call.attributes
            && let Some(text) = attrs.get("target-input-index")
            && let Ok(target_index) = text.trim().parse::<i32>()
        {
            real.insert(target_index);
        }

        for (index, input) in call.inputs.iter().enumerate() {
            let index = index as i32;
            if real.contains(&index)
                || used_outside_calls.contains(input)
                || use_blocks
                    .get(input)
                    .is_some_and(|readers| readers.iter().any(|reader| *reader != block))
            {
                continue;
            }
            // 同一个值若还占着某个真实位置（x0 与 x8 同值），仍算真实。
            let also_real = call.inputs.iter().enumerate().any(|(other, other_input)| {
                other as i32 != index && other_input == input && real.contains(&(other as i32))
            });
            if !also_real {
                placeholders.insert(*input);
            }
        }
        placeholders
    }

    fn record(
        use_blocks: &mut HashMap<SsaValueId, HashSet<BlockId>>,
        value: SsaValueId,
        block: BlockId,
    ) {
        use_blocks.entry(value).or_default().insert(block);
    }

    /// C# `UsedOnlyIn` (:758)。
    fn used_only_in(
        use_blocks: &HashMap<SsaValueId, HashSet<BlockId>>,
        value: SsaValueId,
        definition_block: BlockId,
        edge_source: BlockId,
    ) -> bool {
        match use_blocks.get(&value) {
            None => true,
            Some(blocks) => blocks
                .iter()
                .all(|id| *id == definition_block || *id == edge_source),
        }
    }

    /// 两个值能否共用一个局部。C# `SameStorageClass` (:790)。
    fn same_storage_class(&self, source: SsaValueId, target: SsaValueId) -> bool {
        let left = self.classify(source);
        for right in self.target_classes(target) {
            if left != right
                && left != StorageClass::Unclassified
                && right != StorageClass::Unclassified
            {
                return false;
            }
        }
        true
    }

    /// φ 目标算的是它各路来源的类别。C# `TargetClasses` (:811)。
    fn target_classes(&self, target: SsaValueId) -> Vec<StorageClass> {
        if let Some(definition) = self.definition(target)
            && definition.opcode == MachineOpcode::Phi
        {
            let sources: Vec<SsaValueId> = if definition.phi_inputs.is_empty() {
                definition.inputs.to_vec()
            } else {
                definition.phi_inputs.iter().map(|i| i.value).collect()
            };
            if !sources.is_empty() {
                let mut classes: Vec<StorageClass> = Vec::new();
                for source in sources {
                    let class = self.classify(source);
                    if !classes.contains(&class) {
                        classes.push(class);
                    }
                }
                return classes;
            }
        }
        vec![self.classify(target)]
    }

    /// C# `ConcreteValueOrEnumKey` (:831)。
    fn concrete_value_or_enum_key(&self, id: SsaValueId) -> Option<(TypeKey, bool)> {
        let ty = match self.definition(id).and_then(|d| self.semantic_type_of(d)) {
            Some(semantic) => semantic,
            None => self.source.values.get(&id)?.ty.clone(),
        };
        match &ty {
            TypeConstraint::Enum { ty: enum_key, .. } => Some((enum_key.clone(), true)),
            TypeConstraint::ManagedValue { ty: value_key, .. }
                if value_key.namespace.as_ref() != "System"
                    || !matches!(
                        value_key.name.as_ref(),
                        "Boolean"
                            | "Single"
                            | "Double"
                            | "SByte"
                            | "Byte"
                            | "Int16"
                            | "UInt16"
                            | "Int32"
                            | "UInt32"
                            | "Int64"
                            | "UInt64"
                            | "Char"
                            | "IntPtr"
                            | "UIntPtr"
                    ) =>
            {
                Some((value_key.clone(), false))
            }
            _ => None,
        }
    }

    /// 值的存储类别（按 id）。C# `Classify(SsaValueId)` (:850)。
    fn classify(&self, id: SsaValueId) -> StorageClass {
        let semantic = self
            .definition(id)
            .and_then(|definition| self.semantic_type_of(definition));
        match semantic {
            Some(ty) => Self::classify_type(&ty),
            None => match self.source.values.get(&id) {
                Some(value) => Self::classify_type(&value.ty),
                None => StorageClass::Unclassified,
            },
        }
    }

    fn resolve_semantic_type(&self, definition: &SsaOperation) -> Option<TypeConstraint> {
        match definition.opcode {
            MachineOpcode::Load => self
                .resolved_field(definition)
                .filter(|fact| fact.can_rewrite())
                .and_then(|fact| fact.value.field_type.clone()),
            MachineOpcode::Call | MachineOpcode::TailCall => self.resolved_call(definition)
                .filter(|fact| fact.can_rewrite())
                .and_then(|fact| fact.value.return_type.clone()),
            _ => None,
        }
    }

    /// 定义点的真类型（带缓存）。C# `SemanticTypeOf` (:869)。
    /// 缓存键为操作指针地址（见文件头操作身份说明）。
    pub(crate) fn semantic_type_of(&self, definition: &SsaOperation) -> Option<TypeConstraint> {
        let key = definition as *const SsaOperation as usize;
        let cached = { self.semantic_types.borrow().get(&key).cloned() };
        if let Some(cached) = cached {
            return cached;
        }
        let resolved = self.resolve_semantic_type(definition);
        self.semantic_types
            .borrow_mut()
            .insert(key, resolved.clone());
        resolved
    }

    /// C# `Classify(TypeConstraint)` (:893)。
    fn classify_type(ty: &TypeConstraint) -> StorageClass {
        match ty {
            TypeConstraint::Integer { width: 1, .. } => StorageClass::Boolean,
            TypeConstraint::Integer { .. }
            | TypeConstraint::Enum { .. }
            | TypeConstraint::NativePointer { .. } => StorageClass::Integer,
            TypeConstraint::Float { .. } => StorageClass::Real,
            TypeConstraint::ManagedReference { .. } | TypeConstraint::ManagedByRef { .. } => {
                StorageClass::Reference
            }
            // 装箱过的基元类型按它装的东西算。
            TypeConstraint::ManagedValue { ty: key, .. } if key.namespace.as_ref() == "System" => {
                match key.name.as_ref() {
                    "Boolean" => StorageClass::Boolean,
                    "Single" | "Double" => StorageClass::Real,
                    "SByte" | "Byte" | "Int16" | "UInt16" | "Int32" | "UInt32" | "Int64"
                    | "UInt64" | "Char" | "IntPtr" | "UIntPtr" => StorageClass::Integer,
                    _ => StorageClass::Value,
                }
            }
            TypeConstraint::ManagedValue { .. } => StorageClass::Value,
            _ => StorageClass::Unclassified,
        }
    }

    /// 这个值会落成一个局部变量吗。C# `IsLocalValued` (:921)。
    fn is_local_valued(&self, id: SsaValueId) -> bool {
        self.defined_values.contains(&id)
            && self.source.values.get(&id).is_some_and(|value| {
                value.constant.is_none()
                    && self
                        .type_model
                        .resolve_constant(self.source, value)
                        .is_none_or(|fact| !fact.can_rewrite())
            })
    }

    /// C# `ReadsAfter` (:927)。
    pub(crate) fn reads_after(block: &SsaBlock, definition_index: i32, value: SsaValueId) -> bool {
        for operation in block
            .operations
            .iter()
            .skip((definition_index + 1) as usize)
        {
            if operation.inputs.contains(&value)
                || operation.phi_inputs.iter().any(|phi| phi.value == value)
            {
                return true;
            }
        }
        false
    }
}
