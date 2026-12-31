//! Port of `Khymics.Decompiler/Analysis/ControlFlowGraph.cs`.
//!
//! 架构无关的控制流视图；未知目标边保留在 Machine IR 中，但不伪造成块。

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{BlockId, MachineMethod, SsaMethod};

#[derive(Clone, Debug)]
pub struct ControlFlowGraph {
    entry: BlockId,
    blocks: Arc<[BlockId]>,
    predecessors: IndexMap<BlockId, Arc<[BlockId]>>,
    successors: IndexMap<BlockId, Arc<[BlockId]>>,
    reverse_post_order: Arc<[BlockId]>,
    reachable: IndexSet<BlockId>,
}

impl ControlFlowGraph {
    fn new(
        entry: BlockId,
        blocks: Arc<[BlockId]>,
        predecessors: IndexMap<BlockId, Arc<[BlockId]>>,
        successors: IndexMap<BlockId, Arc<[BlockId]>>,
    ) -> Self {
        let reverse_post_order = Self::compute_reverse_post_order(entry, &successors);
        let reachable: IndexSet<BlockId> = reverse_post_order.iter().copied().collect();
        Self {
            entry,
            blocks,
            predecessors,
            successors,
            reverse_post_order,
            reachable,
        }
    }

    pub fn entry(&self) -> BlockId {
        self.entry
    }

    pub fn blocks(&self) -> &[BlockId] {
        &self.blocks
    }

    pub fn predecessors(&self) -> &IndexMap<BlockId, Arc<[BlockId]>> {
        &self.predecessors
    }

    pub fn successors(&self) -> &IndexMap<BlockId, Arc<[BlockId]>> {
        &self.successors
    }

    pub fn reverse_post_order(&self) -> &[BlockId] {
        &self.reverse_post_order
    }

    pub fn reachable(&self) -> &IndexSet<BlockId> {
        &self.reachable
    }

    pub fn from_machine(method: &MachineMethod) -> Self {
        let mut blocks: Vec<BlockId> = method.blocks.keys().copied().collect();
        blocks.sort_by_key(|id| id.0);
        let blocks: Arc<[BlockId]> = Arc::from(blocks);
        let known: HashSet<BlockId> = blocks.iter().copied().collect();
        let mut successors: IndexMap<BlockId, Arc<[BlockId]>> = IndexMap::new();
        for id in blocks.iter() {
            let mut targets: Vec<BlockId> = method.blocks[id]
                .successors
                .iter()
                .filter(|edge| edge.source == *id)
                .filter_map(|edge| edge.target)
                .filter(|target| known.contains(target))
                .collect();
            targets.sort_by_key(|target| target.0);
            targets.dedup();
            successors.insert(*id, Arc::from(targets));
        }
        Self::create(method.entry_block, blocks, successors)
    }

    pub fn from_ssa(method: &SsaMethod) -> Self {
        let mut blocks: Vec<BlockId> = method.blocks.keys().copied().collect();
        blocks.sort_by_key(|id| id.0);
        let blocks: Arc<[BlockId]> = Arc::from(blocks);
        let known: HashSet<BlockId> = blocks.iter().copied().collect();
        let mut successors: IndexMap<BlockId, Arc<[BlockId]>> = IndexMap::new();
        for id in blocks.iter() {
            let mut targets: Vec<BlockId> = method.blocks[id]
                .successors
                .iter()
                .copied()
                .filter(|target| known.contains(target))
                .collect();
            targets.sort_by_key(|target| target.0);
            targets.dedup();
            successors.insert(*id, Arc::from(targets));
        }
        Self::create(method.entry_block, blocks, successors)
    }

    pub fn predecessors_of(&self, block: BlockId) -> &[BlockId] {
        self.predecessors
            .get(&block)
            .map(|result| result.as_ref())
            .unwrap_or(&[])
    }

    pub fn successors_of(&self, block: BlockId) -> &[BlockId] {
        self.successors
            .get(&block)
            .map(|result| result.as_ref())
            .unwrap_or(&[])
    }

    fn create(
        entry: BlockId,
        blocks: Arc<[BlockId]>,
        successors: IndexMap<BlockId, Arc<[BlockId]>>,
    ) -> Self {
        let mut predecessor_lists: IndexMap<BlockId, Vec<BlockId>> =
            blocks.iter().map(|id| (*id, Vec::new())).collect();
        for (source, targets) in &successors {
            for target in targets.iter() {
                predecessor_lists[target].push(*source);
            }
        }

        let predecessors: IndexMap<BlockId, Arc<[BlockId]>> = predecessor_lists
            .into_iter()
            .map(|(key, mut value)| {
                value.sort_by_key(|id| id.0);
                value.dedup();
                (key, Arc::from(value))
            })
            .collect();
        Self::new(entry, blocks, predecessors, successors)
    }

    fn compute_reverse_post_order(
        entry: BlockId,
        successors: &IndexMap<BlockId, Arc<[BlockId]>>,
    ) -> Arc<[BlockId]> {
        if !successors.contains_key(&entry) {
            return Arc::from(Vec::<BlockId>::new());
        }

        let mut seen: HashSet<BlockId> = HashSet::new();
        let mut postorder: Vec<BlockId> = Vec::new();
        let mut stack: Vec<(BlockId, bool)> = Vec::new();
        stack.push((entry, false));
        while let Some((block, expanded)) = stack.pop() {
            if expanded {
                postorder.push(block);
                continue;
            }

            if !seen.insert(block) {
                continue;
            }

            stack.push((block, true));
            let targets = &successors[&block];
            for index in (0..targets.len()).rev() {
                if !seen.contains(&targets[index]) {
                    stack.push((targets[index], false));
                }
            }
        }

        postorder.reverse();
        Arc::from(postorder)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use khymics_core::ir::{ControlFlowEdge, ControlFlowEdgeKind, MachineBasicBlock};
    use khymics_core::model::{MethodKey, TargetAbi, TypeKey};

    fn diamond() -> MachineMethod {
        let method_key = MethodKey::new(TypeKey::new("Asm", "Ns", "T"), "M");
        let mut method = MachineMethod::new(method_key, 0x1000, TargetAbi::aapcs64());
        // b0 -> b1, b2 ; b1 -> b3 ; b2 -> b3 ; b3 -> (unknown b9 filtered)
        for (id, targets) in [(0, vec![1, 2]), (1, vec![3]), (2, vec![3]), (3, vec![9])] {
            let mut block = MachineBasicBlock::new(BlockId(id), 0x1000 + id as u64 * 4);
            for target in targets {
                block.add_edge(ControlFlowEdge::new(
                    BlockId(id),
                    Some(BlockId(target)),
                    ControlFlowEdgeKind::Direct,
                ));
            }
            method.add_block(block);
        }
        method
    }

    #[test]
    fn from_machine_filters_unknown_and_orders() {
        let method = diamond();
        let graph = ControlFlowGraph::from_machine(&method);
        assert_eq!(graph.entry(), BlockId(0));
        assert_eq!(
            graph.blocks(),
            &[BlockId(0), BlockId(1), BlockId(2), BlockId(3)]
        );
        assert_eq!(graph.successors_of(BlockId(0)), &[BlockId(1), BlockId(2)]);
        assert_eq!(graph.successors_of(BlockId(3)), &[] as &[BlockId]);
        assert_eq!(graph.predecessors_of(BlockId(3)), &[BlockId(1), BlockId(2)]);
        assert_eq!(graph.predecessors_of(BlockId(9)), &[] as &[BlockId]);
        // RPO starts at entry and contains every reachable block exactly once.
        assert_eq!(graph.reverse_post_order()[0], BlockId(0));
        assert_eq!(graph.reachable().len(), 4);
        let mut rpo = graph.reverse_post_order().to_vec();
        rpo.sort_by_key(|b| b.0);
        assert_eq!(rpo, vec![BlockId(0), BlockId(1), BlockId(2), BlockId(3)]);
    }

    #[test]
    fn unreachable_block_not_in_reverse_post_order() {
        let method_key = MethodKey::new(TypeKey::new("Asm", "Ns", "T"), "M");
        let mut method = MachineMethod::new(method_key, 0, TargetAbi::aapcs64());
        method.add_block(MachineBasicBlock::new(BlockId(0), 0));
        method.add_block(MachineBasicBlock::new(BlockId(1), 4));
        let graph = ControlFlowGraph::from_machine(&method);
        assert_eq!(graph.reverse_post_order(), &[BlockId(0)]);
        assert!(!graph.reachable().contains(&BlockId(1)));
    }
}
