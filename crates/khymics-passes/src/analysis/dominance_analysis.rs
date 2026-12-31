//! Port of `Khymics.Decompiler/Analysis/DominanceAnalysis.cs`.

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::BlockId;

use super::control_flow_graph::ControlFlowGraph;
use super::post_dominance_analysis::PostDominanceAnalysis;

#[derive(Clone, Debug)]
pub struct DominanceInfo {
    graph: ControlFlowGraph,
    /// 入口块的直接支配者约定为自身；不可达块不在映射中。
    immediate_dominators: IndexMap<BlockId, BlockId>,
    dominator_tree: IndexMap<BlockId, Arc<[BlockId]>>,
    dominance_frontiers: IndexMap<BlockId, IndexSet<BlockId>>,
    /// 出口和无法到达任何出口的块均为 null，后二者可由 CanReachExit 区分。
    immediate_post_dominators: IndexMap<BlockId, Option<BlockId>>,
    post_dominator_tree: IndexMap<BlockId, Arc<[BlockId]>>,
}

impl DominanceInfo {
    pub(crate) fn new(
        graph: ControlFlowGraph,
        immediate_dominators: IndexMap<BlockId, BlockId>,
        dominator_tree: IndexMap<BlockId, Arc<[BlockId]>>,
        dominance_frontiers: IndexMap<BlockId, IndexSet<BlockId>>,
        immediate_post_dominators: IndexMap<BlockId, Option<BlockId>>,
        post_dominator_tree: IndexMap<BlockId, Arc<[BlockId]>>,
    ) -> Self {
        Self {
            graph,
            immediate_dominators,
            dominator_tree,
            dominance_frontiers,
            immediate_post_dominators,
            post_dominator_tree,
        }
    }

    pub fn graph(&self) -> &ControlFlowGraph {
        &self.graph
    }

    pub fn immediate_dominators(&self) -> &IndexMap<BlockId, BlockId> {
        &self.immediate_dominators
    }

    pub fn dominator_tree(&self) -> &IndexMap<BlockId, Arc<[BlockId]>> {
        &self.dominator_tree
    }

    pub fn dominance_frontiers(&self) -> &IndexMap<BlockId, IndexSet<BlockId>> {
        &self.dominance_frontiers
    }

    pub fn immediate_post_dominators(&self) -> &IndexMap<BlockId, Option<BlockId>> {
        &self.immediate_post_dominators
    }

    pub fn post_dominator_tree(&self) -> &IndexMap<BlockId, Arc<[BlockId]>> {
        &self.post_dominator_tree
    }

    pub fn can_reach_exit(&self, block: BlockId) -> bool {
        self.immediate_post_dominators.contains_key(&block)
    }

    pub fn dominates(&self, dominator: BlockId, block: BlockId) -> bool {
        Self::walks_to(&self.immediate_dominators, dominator, block)
    }

    pub fn post_dominates(&self, post_dominator: BlockId, block: BlockId) -> bool {
        if post_dominator == block {
            return self.can_reach_exit(block);
        }

        let mut cursor = block;
        let mut seen: HashSet<BlockId> = HashSet::new();
        while seen.insert(cursor)
            && let Some(parent) = self.immediate_post_dominators.get(&cursor)
            && let Some(next) = parent
        {
            if *next == post_dominator {
                return true;
            }

            cursor = *next;
        }

        false
    }

    fn walks_to(parents: &IndexMap<BlockId, BlockId>, expected: BlockId, start: BlockId) -> bool {
        if !parents.contains_key(&start) {
            return false;
        }

        let mut cursor = start;
        let mut seen: HashSet<BlockId> = HashSet::new();
        while seen.insert(cursor) {
            if cursor == expected {
                return true;
            }

            match parents.get(&cursor) {
                None => return false,
                Some(parent) if *parent == cursor => return false,
                Some(parent) => cursor = *parent,
            }
        }

        false
    }
}

pub struct DominanceAnalysis;

impl DominanceAnalysis {
    pub fn compute(graph: ControlFlowGraph) -> DominanceInfo {
        let idom = Self::compute_immediate_dominators(
            graph.reverse_post_order(),
            graph.entry(),
            &|block| graph.predecessors_of(block).to_vec(),
        );
        let tree = Self::build_tree(graph.reverse_post_order(), &idom, graph.entry());
        let frontiers = Self::compute_frontiers(&graph, &idom);
        let (post_idom, post_tree) = PostDominanceAnalysis::compute(&graph);
        DominanceInfo::new(graph, idom, tree, frontiers, post_idom, post_tree)
    }

    fn compute_immediate_dominators(
        order: &[BlockId],
        root: BlockId,
        predecessors: &dyn Fn(BlockId) -> Vec<BlockId>,
    ) -> IndexMap<BlockId, BlockId> {
        if order.is_empty() {
            return IndexMap::new();
        }

        let position: IndexMap<BlockId, usize> = order
            .iter()
            .enumerate()
            .map(|(i, block)| (*block, i))
            .collect();
        let mut idom: IndexMap<BlockId, BlockId> = IndexMap::new();
        idom.insert(root, root);
        let mut changed = true;
        while changed {
            changed = false;
            for block in order {
                if *block == root {
                    continue;
                }

                let mut candidate: Option<BlockId> = None;
                for predecessor in predecessors(*block) {
                    if !idom.contains_key(&predecessor) {
                        continue;
                    }

                    candidate = Some(match candidate {
                        None => predecessor,
                        Some(current) => Self::intersect(current, predecessor, &idom, &position),
                    });
                }

                if let Some(value) = candidate
                    && idom.get(block) != Some(&value)
                {
                    idom.insert(*block, value);
                    changed = true;
                }
            }
        }

        idom
    }

    fn intersect(
        mut left: BlockId,
        mut right: BlockId,
        idom: &IndexMap<BlockId, BlockId>,
        position: &IndexMap<BlockId, usize>,
    ) -> BlockId {
        while left != right {
            while position[&left] > position[&right] {
                left = idom[&left];
            }

            while position[&right] > position[&left] {
                right = idom[&right];
            }
        }

        left
    }

    fn compute_frontiers(
        graph: &ControlFlowGraph,
        idom: &IndexMap<BlockId, BlockId>,
    ) -> IndexMap<BlockId, IndexSet<BlockId>> {
        let mut result: IndexMap<BlockId, IndexSet<BlockId>> = graph
            .blocks()
            .iter()
            .map(|id| (*id, IndexSet::new()))
            .collect();
        for block in graph.reverse_post_order() {
            let predecessors: Vec<BlockId> = graph
                .predecessors_of(*block)
                .iter()
                .copied()
                .filter(|pred| idom.contains_key(pred))
                .collect();
            if predecessors.len() < 2 {
                continue;
            }

            for predecessor in predecessors {
                let mut runner = predecessor;
                while runner != idom[block] {
                    result.get_mut(&runner).unwrap().insert(*block);
                    let parent = idom[&runner];
                    if parent == runner {
                        break;
                    }

                    runner = parent;
                }
            }
        }

        result
    }

    fn build_tree(
        blocks: &[BlockId],
        parents: &IndexMap<BlockId, BlockId>,
        root: BlockId,
    ) -> IndexMap<BlockId, Arc<[BlockId]>> {
        let mut children: IndexMap<BlockId, Vec<BlockId>> =
            blocks.iter().map(|id| (*id, Vec::new())).collect();
        for (block, parent) in parents {
            if *block != root {
                children.get_mut(parent).unwrap().push(*block);
            }
        }

        children
            .into_iter()
            .map(|(key, mut value)| {
                value.sort_by_key(|id| id.0);
                (key, Arc::from(value))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use khymics_core::ir::{
        ControlFlowEdge, ControlFlowEdgeKind, MachineBasicBlock, MachineMethod,
    };
    use khymics_core::model::{MethodKey, TargetAbi, TypeKey};

    #[test]
    fn diamond_dominance_and_post_dominance() {
        let mut method = MachineMethod::new(
            MethodKey::new(TypeKey::new("Asm", "Ns", "T"), "M"),
            0,
            TargetAbi::aapcs64(),
        );
        for (id, targets) in [(0, vec![1, 2]), (1, vec![3]), (2, vec![3]), (3, vec![])] {
            let mut block = MachineBasicBlock::new(BlockId(id), id as u64 * 4);
            for target in targets {
                block.add_edge(ControlFlowEdge::new(
                    BlockId(id),
                    Some(BlockId(target)),
                    ControlFlowEdgeKind::Direct,
                ));
            }
            method.add_block(block);
        }
        let graph = ControlFlowGraph::from_machine(&method);
        let dom = DominanceAnalysis::compute(graph);
        assert_eq!(dom.immediate_dominators()[&BlockId(0)], BlockId(0));
        assert_eq!(dom.immediate_dominators()[&BlockId(1)], BlockId(0));
        assert_eq!(dom.immediate_dominators()[&BlockId(3)], BlockId(0));
        assert!(dom.dominates(BlockId(0), BlockId(3)));
        assert!(!dom.dominates(BlockId(1), BlockId(3)));
        // b3 is in the dominance frontier of both arms.
        assert!(dom.dominance_frontiers()[&BlockId(1)].contains(&BlockId(3)));
        assert!(dom.dominance_frontiers()[&BlockId(2)].contains(&BlockId(3)));
        // Post-dominance: exit (b3) post-dominates everything; b3 itself maps to None.
        assert_eq!(dom.immediate_post_dominators()[&BlockId(3)], None);
        assert_eq!(
            dom.immediate_post_dominators()[&BlockId(1)],
            Some(BlockId(3))
        );
        assert!(dom.can_reach_exit(BlockId(0)));
        assert!(dom.post_dominates(BlockId(3), BlockId(0)));
        assert!(!dom.post_dominates(BlockId(1), BlockId(2)));
    }
}
