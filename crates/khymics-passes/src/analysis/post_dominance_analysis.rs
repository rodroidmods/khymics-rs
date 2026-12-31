//! Port of `Khymics.Decompiler/Analysis/PostDominanceAnalysis.cs`.

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::BlockId;

use super::control_flow_graph::ControlFlowGraph;

pub(crate) struct PostDominanceAnalysis;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct PostNode {
    block: Option<BlockId>,
}

impl PostDominanceAnalysis {
    pub(crate) fn compute(
        graph: &ControlFlowGraph,
    ) -> (
        IndexMap<BlockId, Option<BlockId>>,
        IndexMap<BlockId, Arc<[BlockId]>>,
    ) {
        let mut exits: Vec<BlockId> = graph
            .blocks()
            .iter()
            .copied()
            .filter(|block| graph.successors_of(*block).is_empty())
            .collect();
        exits.sort_by_key(|block| block.0);
        if exits.is_empty() {
            return (IndexMap::new(), IndexMap::new());
        }

        let virtual_exit = PostNode { block: None };
        let exit_set: IndexSet<BlockId> = exits.iter().copied().collect();
        let reverse_successors = |node: PostNode| -> Vec<PostNode> {
            match node.block {
                None => exits
                    .iter()
                    .map(|block| PostNode {
                        block: Some(*block),
                    })
                    .collect(),
                Some(block) => graph
                    .predecessors_of(block)
                    .iter()
                    .map(|pred| PostNode { block: Some(*pred) })
                    .collect(),
            }
        };
        let reverse_predecessors = |node: PostNode| -> Vec<PostNode> {
            match node.block {
                None => Vec::new(),
                Some(block) => {
                    let mut result: Vec<PostNode> = graph
                        .successors_of(block)
                        .iter()
                        .map(|succ| PostNode { block: Some(*succ) })
                        .collect();
                    if exit_set.contains(&block) {
                        result.push(virtual_exit);
                    }
                    result
                }
            }
        };

        let order = Self::reverse_post_order(virtual_exit, &reverse_successors);
        let generic_parents = Self::compute_idom(&order, virtual_exit, &reverse_predecessors);
        let mut parents: IndexMap<BlockId, Option<BlockId>> = IndexMap::new();
        for node in order.iter().filter(|node| node.block.is_some()) {
            parents.insert(node.block.unwrap(), generic_parents[node].block);
        }

        let mut children: IndexMap<BlockId, Vec<BlockId>> =
            parents.keys().map(|id| (*id, Vec::new())).collect();
        for (block, parent) in &parents {
            if let Some(value) = parent {
                children[value].push(*block);
            }
        }

        (
            parents,
            children
                .into_iter()
                .map(|(key, mut value)| {
                    value.sort_by_key(|id| id.0);
                    (key, Arc::from(value))
                })
                .collect(),
        )
    }

    fn reverse_post_order(
        root: PostNode,
        successors: &dyn Fn(PostNode) -> Vec<PostNode>,
    ) -> Vec<PostNode> {
        // 使用显式栈迭代计算逆后序，彻底消除深链 CFG（数千~数万块）导致的 StackOverflowException。
        let mut seen: HashSet<PostNode> = HashSet::new();
        let mut postorder: Vec<PostNode> = Vec::new();
        // (node, successors, next_index) replaces the C# Stack<(T, IEnumerator<T>)>.
        let mut stack: Vec<(PostNode, Vec<PostNode>, usize)> = Vec::new();
        if seen.insert(root) {
            let succ = successors(root);
            stack.push((root, succ, 0));
        }

        while !stack.is_empty() {
            let top = stack.len() - 1;
            if stack[top].2 < stack[top].1.len() {
                let next = stack[top].1[stack[top].2];
                stack[top].2 += 1;
                if seen.insert(next) {
                    let succ = successors(next);
                    stack.push((next, succ, 0));
                }
            } else {
                postorder.push(stack.pop().unwrap().0);
            }
        }
        postorder.reverse();
        postorder
    }

    fn compute_idom(
        order: &[PostNode],
        root: PostNode,
        predecessors: &dyn Fn(PostNode) -> Vec<PostNode>,
    ) -> IndexMap<PostNode, PostNode> {
        let position: IndexMap<PostNode, usize> = order
            .iter()
            .enumerate()
            .map(|(i, node)| (*node, i))
            .collect();
        let mut parents: IndexMap<PostNode, PostNode> = IndexMap::new();
        parents.insert(root, root);
        let mut changed = true;
        while changed {
            changed = false;
            for node in order.iter().skip(1) {
                let candidates: Vec<PostNode> = predecessors(*node)
                    .into_iter()
                    .filter(|pred| parents.contains_key(pred))
                    .collect();
                if candidates.is_empty() {
                    continue;
                }

                let mut candidate = candidates[0];
                for other in candidates.iter().skip(1) {
                    candidate = Self::intersect(candidate, *other, &parents, &position);
                }

                if parents.get(node) != Some(&candidate) {
                    parents.insert(*node, candidate);
                    changed = true;
                }
            }
        }

        parents
    }

    fn intersect(
        mut left: PostNode,
        mut right: PostNode,
        parents: &IndexMap<PostNode, PostNode>,
        position: &IndexMap<PostNode, usize>,
    ) -> PostNode {
        while left != right {
            while position[&left] > position[&right] {
                left = parents[&left];
            }

            while position[&right] > position[&left] {
                right = parents[&right];
            }
        }

        left
    }
}
