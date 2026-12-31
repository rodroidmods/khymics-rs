//! Port of `Khymics.Decompiler/Analysis/SsaLivenessAnalysis.cs`.
//!
//! 每块入口 / 出口活跃的值。集合直接用迭代时的散列集合（只读视图），不再转成 ImmutableHashSet：
//! 那是每个元素一个平衡树节点，几千块 × 上万个活跃值的巨型方法上光这一步就是十几 GB。

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{BlockId, MachineOpcode, SsaMethod, SsaValueId};

use super::control_flow_graph::ControlFlowGraph;

#[derive(Clone, Debug)]
pub struct SsaLivenessResult {
    pub live_in: IndexMap<BlockId, LiveSet>,
    pub live_out: IndexMap<BlockId, LiveSet>,
}

/// 一块的活跃集合：位图加上全方法共用的「值 → 位」编号。
#[derive(Clone, Debug)]
pub struct LiveSet {
    bits: Arc<[u64]>,
    index: Arc<IndexMap<SsaValueId, i32>>,
    values: Arc<[SsaValueId]>,
}

impl LiveSet {
    pub(crate) fn new(
        bits: Arc<[u64]>,
        index: Arc<IndexMap<SsaValueId, i32>>,
        values: Arc<[SsaValueId]>,
    ) -> Self {
        Self {
            bits,
            index,
            values,
        }
    }

    pub fn count(&self) -> usize {
        self.bits
            .iter()
            .map(|word| word.count_ones() as usize)
            .sum()
    }

    pub fn is_empty(&self) -> bool {
        self.count() == 0
    }

    pub fn contains(&self, item: SsaValueId) -> bool {
        match self.index.get(&item) {
            Some(bit) => {
                let bit = *bit as usize;
                (self.bits[bit >> 6] & (1u64 << (bit & 63))) != 0
            }
            None => false,
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = SsaValueId> + '_ {
        let bits = self.bits.clone();
        let values = self.values.clone();
        // Capture the values by clone of Arc so the closure is 'static w.r.t. bits/values.
        let iter = (0..bits.len()).flat_map(move |word| {
            let mut remaining = bits[word];
            let mut out: Vec<SsaValueId> = Vec::new();
            while remaining != 0 {
                let bit = remaining.trailing_zeros();
                remaining &= remaining - 1;
                out.push(values[(word << 6) + bit as usize]);
            }
            out.into_iter()
        });
        iter
    }

    pub fn is_proper_subset_of(&self, other: impl IntoIterator<Item = SsaValueId>) -> bool {
        let other: IndexSet<SsaValueId> = other.into_iter().collect();
        self.is_subset_of(other.iter().copied()) && other.len() > self.count()
    }

    pub fn is_proper_superset_of(&self, other: impl IntoIterator<Item = SsaValueId>) -> bool {
        let other: IndexSet<SsaValueId> = other.into_iter().collect();
        self.is_superset_of(other.iter().copied()) && self.count() > other.len()
    }

    pub fn is_subset_of(&self, other: impl IntoIterator<Item = SsaValueId>) -> bool {
        let other: IndexSet<SsaValueId> = other.into_iter().collect();
        self.iter().all(|value| other.contains(&value))
    }

    pub fn is_superset_of(&self, other: impl IntoIterator<Item = SsaValueId>) -> bool {
        other.into_iter().all(|value| self.contains(value))
    }

    pub fn overlaps(&self, other: impl IntoIterator<Item = SsaValueId>) -> bool {
        other.into_iter().any(|value| self.contains(value))
    }

    pub fn set_equals(&self, other: impl IntoIterator<Item = SsaValueId>) -> bool {
        let other: IndexSet<SsaValueId> = other.into_iter().collect();
        other.len() == self.count() && other.iter().all(|value| self.contains(*value))
    }
}

pub struct SsaLivenessAnalysis;

impl SsaLivenessAnalysis {
    pub fn compute(method: &SsaMethod) -> SsaLivenessResult {
        let graph = ControlFlowGraph::from_ssa(method);

        // 立即数种子（`value:N#0 = 7`）没有定义操作，从入口到用点一路"活"着；几千条指令的方法有上万个，
        // 把它们装进每个块的活跃集合，集合大小和迭代代价都翻几十倍。活跃性的两个用途——φ 合并查
        // φ 目标是否跨块活、流水线结果记录——都不问这类值，直接不记。
        // 注意：着陆点入口由 unwinder 提供的版本（LandingPadBlock != null）以及调用 Kills 也是真实定义，
        // 必须登记到 defined 与对应块的 blockDefinitions，否则 x0_lp/x1_lp 会向上泄漏到入口块制造虚假干涉！
        let mut defined: IndexSet<SsaValueId> = IndexSet::new();
        let mut landing_pad_defs: IndexMap<BlockId, Vec<SsaValueId>> = IndexMap::new();
        for value in method.values.values() {
            if let Some(lp_block) = value.landing_pad_block {
                defined.insert(value.id);
                landing_pad_defs.entry(lp_block).or_default().push(value.id);
            }
        }

        for operation in method
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
        {
            defined.extend(operation.outputs.iter().copied());
            defined.extend(operation.kills.iter().copied());
        }

        let tracked = |value: SsaValueId| -> bool {
            defined.contains(&value)
                || !(method
                    .values
                    .get(&value)
                    .is_some_and(|known| known.constant.is_some()))
        };

        let mut uses: IndexMap<BlockId, IndexSet<SsaValueId>> = IndexMap::new();
        let mut definitions: IndexMap<BlockId, IndexSet<SsaValueId>> = IndexMap::new();
        let mut phi_definitions: IndexMap<BlockId, IndexSet<SsaValueId>> = IndexMap::new();
        let mut phi_edge_uses: IndexMap<(BlockId, BlockId), IndexSet<SsaValueId>> = IndexMap::new();
        for block in method.blocks.values() {
            let mut block_uses: IndexSet<SsaValueId> = IndexSet::new();
            let mut block_definitions: IndexSet<SsaValueId> = IndexSet::new();
            let mut block_phi_definitions: IndexSet<SsaValueId> = IndexSet::new();
            if let Some(lp_values) = landing_pad_defs.get(&block.id) {
                block_definitions.extend(lp_values.iter().copied());
            }

            for operation in block.operations.iter() {
                if operation.opcode == MachineOpcode::Phi {
                    block_definitions.extend(operation.outputs.iter().copied());
                    block_phi_definitions.extend(operation.outputs.iter().copied());
                    for input in operation.phi_inputs.iter() {
                        if !tracked(input.value) {
                            continue;
                        }

                        phi_edge_uses
                            .entry((input.predecessor, block.id))
                            .or_default()
                            .insert(input.value);
                    }

                    continue;
                }

                for input in operation.inputs.iter() {
                    if !block_definitions.contains(input) && tracked(*input) {
                        block_uses.insert(*input);
                    }
                }

                block_definitions.extend(operation.outputs.iter().copied());
                block_definitions.extend(operation.kills.iter().copied());
            }

            uses.insert(block.id, block_uses);
            definitions.insert(block.id, block_definitions);
            phi_definitions.insert(block.id, block_phi_definitions);
        }

        // 只有被读到的值才可能活：按它们编号成位，每块的活跃集合是一行位图。以前每轮迭代给每块整份重建散列集合，
        // 巨型方法（几千块 × 上万个活跃值，g3 NicknameGenerator.InitializeNameParts）上是三十 GB 的临时分配、几 GB 的常驻。
        let mut index: IndexMap<SsaValueId, i32> = IndexMap::new();
        let mut values: Vec<SsaValueId> = Vec::new();
        fn number(
            used: &IndexSet<SsaValueId>,
            index: &mut IndexMap<SsaValueId, i32>,
            values: &mut Vec<SsaValueId>,
        ) {
            for value in used {
                if !index.contains_key(value) {
                    index.insert(*value, values.len() as i32);
                    values.push(*value);
                }
            }
        }

        for used in uses.values() {
            number(used, &mut index, &mut values);
        }

        for used in phi_edge_uses.values() {
            number(used, &mut index, &mut values);
        }

        let words = (values.len() + 63) / 64;
        fn bits(
            members: &IndexSet<SsaValueId>,
            index: &IndexMap<SsaValueId, i32>,
            words: usize,
        ) -> Vec<u64> {
            let mut bits = vec![0u64; words];
            for member in members {
                if let Some(bit) = index.get(member) {
                    let bit = *bit as usize;
                    bits[bit >> 6] |= 1u64 << bit;
                }
            }
            bits
        }

        let use_bits: IndexMap<BlockId, Vec<u64>> = uses
            .iter()
            .map(|(key, value)| (*key, bits(value, &index, words)))
            .collect();
        let definition_bits: IndexMap<BlockId, Vec<u64>> = definitions
            .iter()
            .map(|(key, value)| (*key, bits(value, &index, words)))
            .collect();
        let phi_definition_bits: IndexMap<BlockId, Vec<u64>> = phi_definitions
            .iter()
            .map(|(key, value)| (*key, bits(value, &index, words)))
            .collect();
        let phi_edge_bits: IndexMap<(BlockId, BlockId), Vec<u64>> = phi_edge_uses
            .iter()
            .map(|(key, value)| (*key, bits(value, &index, words)))
            .collect();

        // 反向数据流按后序（逆 RPO 的反转）迭代收敛最快；不可达块排在后面照旧算。
        let mut order: Vec<BlockId> = graph.reverse_post_order().iter().rev().copied().collect();
        let mut unreachable: Vec<BlockId> = graph
            .blocks()
            .iter()
            .copied()
            .filter(|block| !graph.reachable().contains(block))
            .collect();
        unreachable.reverse();
        order.extend(unreachable);
        let mut live_in: IndexMap<BlockId, Vec<u64>> = graph
            .blocks()
            .iter()
            .map(|block| (*block, vec![0u64; words]))
            .collect();
        let mut live_out: IndexMap<BlockId, Vec<u64>> = graph
            .blocks()
            .iter()
            .map(|block| (*block, vec![0u64; words]))
            .collect();
        let mut next_out = vec![0u64; words];
        let mut next_in = vec![0u64; words];
        let mut changed = true;
        while changed {
            changed = false;
            for block in &order {
                next_out.iter_mut().for_each(|word| *word = 0);
                for successor in graph.successors_of(*block) {
                    let successor_live = &live_in[successor];
                    let successor_phis = &phi_definition_bits[successor];
                    for word in 0..words {
                        next_out[word] |= successor_live[word] & !successor_phis[word];
                    }

                    if let Some(edge_uses) = phi_edge_bits.get(&(*block, *successor)) {
                        for word in 0..words {
                            next_out[word] |= edge_uses[word];
                        }
                    }
                }

                let killed = &definition_bits[block];
                let generated = &use_bits[block];
                for word in 0..words {
                    next_in[word] = (next_out[word] & !killed[word]) | generated[word];
                }

                if next_out != live_out[block] || next_in != live_in[block] {
                    live_out.insert(*block, next_out.clone());
                    live_in.insert(*block, next_in.clone());
                    changed = true;
                }
            }
        }

        let index = Arc::new(index);
        let values: Arc<[SsaValueId]> = Arc::from(values);
        let live_in = live_in
            .into_iter()
            .map(|(key, value)| {
                (
                    key,
                    LiveSet::new(Arc::from(value), index.clone(), values.clone()),
                )
            })
            .collect();
        let live_out = live_out
            .into_iter()
            .map(|(key, value)| {
                (
                    key,
                    LiveSet::new(Arc::from(value), index.clone(), values.clone()),
                )
            })
            .collect();
        SsaLivenessResult { live_in, live_out }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use khymics_core::evidence::EvidenceSet;
    use khymics_core::ir::{
        MachineOpcode, PhiInput, SsaBlock, SsaMethod, SsaOperation, SsaValue, TypeConstraint,
    };
    use khymics_core::model::{MethodKey, TypeKey};

    fn value(id: i32) -> SsaValue {
        SsaValue::new(
            SsaValueId(id),
            8,
            TypeConstraint::unknown(EvidenceSet::empty()),
            "v",
            0,
            EvidenceSet::empty(),
        )
    }

    fn op(source: i32, inputs: Vec<i32>, outputs: Vec<i32>) -> SsaOperation {
        let mut operation = SsaOperation::new(
            khymics_core::ir::OperationId(source),
            MachineOpcode::Copy,
            inputs.iter().map(|i| SsaValueId(*i)).collect::<Vec<_>>(),
            outputs.iter().map(|i| SsaValueId(*i)).collect::<Vec<_>>(),
            Vec::<PhiInput>::new(),
            None,
            None,
            EvidenceSet::empty(),
        );
        operation.address = source as u64;
        operation
    }

    #[test]
    fn straight_line_liveness() {
        // b0: s1 = copy(s0);  b1: s2 = copy(s1)
        let mut method = SsaMethod::new(
            MethodKey::new(TypeKey::new("Asm", "Ns", "T"), "M"),
            BlockId(0),
            Some(0),
        );
        for id in [0, 1, 2] {
            method.add_value(value(id));
        }
        method.add_block(SsaBlock::new(
            BlockId(0),
            vec![op(10, vec![0], vec![1])],
            Vec::<BlockId>::new(),
            vec![BlockId(1)],
        ));
        method.add_block(SsaBlock::new(
            BlockId(1),
            vec![op(11, vec![1], vec![2])],
            vec![BlockId(0)],
            Vec::<BlockId>::new(),
        ));
        let result = SsaLivenessAnalysis::compute(&method);
        assert!(result.live_in[&BlockId(0)].contains(SsaValueId(0)));
        assert!(result.live_out[&BlockId(0)].contains(SsaValueId(1)));
        assert!(!result.live_out[&BlockId(0)].contains(SsaValueId(0)));
        assert!(result.live_in[&BlockId(1)].contains(SsaValueId(1)));
        assert!(result.live_out[&BlockId(1)].is_empty());
        assert_eq!(result.live_in[&BlockId(1)].count(), 1);
    }
}
