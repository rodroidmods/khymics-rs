//! Port of `Khymics.Decompiler/Semantics/SemanticDominators.cs`.
//!
//! 语义 IR 块级支配关系（只走正常边，不走异常边）。迭代交集算法，块数不多时够用；
//! 不可达块支配集为空、也不支配任何块。

use std::collections::VecDeque;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{SemanticBlock, SemanticMethod};
use khymics_frontend::disasm::arm64_jump_table_resolver::JumpTableRegistry;

use super::semantic_jump_tables::SemanticJumpTables;
use super::semantic_reachability::SemanticReachability;

/// 语义 IR 块级支配关系。
pub struct SemanticDominators {
    dominators: IndexMap<i32, IndexSet<i32>>,
}

impl SemanticDominators {
    fn new(dominators: IndexMap<i32, IndexSet<i32>>) -> Self {
        Self { dominators }
    }

    /// 语义阶段里用当前方法登记的跳转表（见 `SemanticReachability::use_jump_tables`）：case 块经跳转表进来，也有支配关系。
    pub fn compute(method: &SemanticMethod) -> Self {
        Self::compute_with_jump_tables(method, SemanticReachability::current_registry().as_ref())
    }

    fn compute_with_jump_tables(
        method: &SemanticMethod,
        jump_tables: Option<&JumpTableRegistry>,
    ) -> Self {
        let blocks: IndexMap<i32, &SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block))
            .collect();
        let ids: IndexSet<i32> = blocks.keys().copied().collect();

        let successors_of = |block: &SemanticBlock| -> Vec<i32> {
            if let Some(tables) = jump_tables
                && let Some(jumps) = SemanticJumpTables::targets(block, Some(tables), &ids)
                && !jumps.is_empty()
            {
                let mut result = SemanticReachability::successors(block);
                for jump in jumps {
                    if !result.contains(&jump) {
                        result.push(jump);
                    }
                }
                result
            } else {
                SemanticReachability::successors(block)
            }
        };

        let mut predecessors: IndexMap<i32, Vec<i32>> =
            blocks.keys().map(|id| (*id, Vec::new())).collect();
        for block in method.blocks.iter() {
            for successor in successors_of(block) {
                if let Some(list) = predecessors.get_mut(&successor) {
                    list.push(block.id);
                }
            }
        }

        let order = Self::reverse_post_order(method, &blocks, &successors_of);
        let all: IndexSet<i32> = order.iter().copied().collect();
        let mut dominators: IndexMap<i32, IndexSet<i32>> =
            order.iter().map(|id| (*id, all.clone())).collect();
        if dominators.contains_key(&method.entry_block_id) {
            dominators.insert(
                method.entry_block_id,
                IndexSet::from([method.entry_block_id]),
            );
        }

        let mut changed = true;
        while changed {
            changed = false;
            for id in &order {
                if *id == method.entry_block_id || predecessors[id].is_empty() {
                    continue;
                }

                let mut merged: Option<IndexSet<i32>> = None;
                for predecessor in &predecessors[id] {
                    let Some(owned) = dominators.get(predecessor) else {
                        continue;
                    };
                    match &mut merged {
                        None => merged = Some(owned.clone()),
                        Some(current) => {
                            current.retain(|item| owned.contains(item));
                        }
                    }
                }

                let mut merged = merged.unwrap_or_default();
                merged.insert(*id);
                let equal = merged.len() == dominators[id].len()
                    && merged.iter().all(|item| dominators[id].contains(item));
                if !equal {
                    dominators.insert(*id, merged);
                    changed = true;
                }
            }
        }

        Self::new(dominators)
    }

    /// `dominator` 是否支配 `block`（自己支配自己）。
    pub fn dominates(&self, dominator: i32, block: i32) -> bool {
        self.dominators
            .get(&block)
            .is_some_and(|owned| owned.contains(&dominator))
    }

    /// 直接支配者：支配 `block` 的块里（不算它自己）离它最近的那个，即自己的支配集最大的那个；入口或不可达时为 null。
    pub fn immediate_dominator(&self, block: i32) -> Option<i32> {
        let owned = self.dominators.get(&block)?;

        let mut nearest: Option<i32> = None;
        let mut largest = -1i32;
        for candidate in owned {
            if *candidate != block
                && let Some(above) = self.dominators.get(candidate)
                && (above.len() as i32) > largest
            {
                nearest = Some(*candidate);
                largest = above.len() as i32;
            }
        }

        nearest
    }

    fn reverse_post_order<F>(
        method: &SemanticMethod,
        blocks: &IndexMap<i32, &SemanticBlock>,
        successors_of: &F,
    ) -> Vec<i32>
    where
        F: Fn(&SemanticBlock) -> Vec<i32>,
    {
        let mut seen: IndexSet<i32> = IndexSet::new();
        let mut post: Vec<i32> = Vec::new();
        let mut pending: Vec<(i32, usize)> = Vec::new();
        if blocks.contains_key(&method.entry_block_id) {
            pending.push((method.entry_block_id, 0));
            seen.insert(method.entry_block_id);
        }

        // 显式栈，深图不吃调用栈。
        let mut successors: IndexMap<i32, Vec<i32>> = IndexMap::new();
        while let Some((id, next)) = pending.pop() {
            if !successors.contains_key(&id) {
                let targets: Vec<i32> = successors_of(blocks[&id])
                    .into_iter()
                    .filter(|target| blocks.contains_key(target))
                    .collect();
                successors.insert(id, targets);
            }

            let targets = successors[&id].clone();
            if next < targets.len() {
                pending.push((id, next + 1));
                let target = targets[next];
                if seen.insert(target) {
                    pending.push((target, 0));
                }
                continue;
            }

            post.push(id);
        }

        post.reverse();
        post
    }

    /// 块级支配集（块 → 支配它的块），普通边与异常边都走：落地点里的读也要被那次写支配。到不了的块没有记录。
    pub fn with_exception_edges(method: &SemanticMethod) -> IndexMap<i32, IndexSet<i32>> {
        let blocks: IndexMap<i32, &SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block))
            .collect();

        fn successors(block: &SemanticBlock) -> Vec<i32> {
            let mut result = SemanticReachability::statement_successors(block);
            for exceptional in block.exception_successors.iter() {
                if !result.contains(exceptional) {
                    result.push(*exceptional);
                }
            }
            result
        }

        // 显式栈的后序遍历（C# 用枚举器栈；此处按下标栈等价）。
        let mut order: Vec<i32> = Vec::new();
        let mut seen: IndexSet<i32> = IndexSet::new();
        let mut stack: Vec<(i32, usize)> = Vec::new();
        if let Some(entry) = blocks.get(&method.entry_block_id) {
            seen.insert(entry.id);
            stack.push((entry.id, 0));
        }

        while let Some(&(id, next)) = stack.last() {
            let targets = successors(blocks[&id]);
            if next < targets.len() {
                stack.last_mut().expect("stack top").1 += 1;
                let next_block = targets[next];
                if blocks.contains_key(&next_block) && seen.insert(next_block) {
                    stack.push((next_block, 0));
                }
                continue;
            }

            stack.pop();
            order.push(id);
        }

        order.reverse();
        let mut predecessors: IndexMap<i32, Vec<i32>> =
            order.iter().map(|id| (*id, Vec::new())).collect();
        for id in &order {
            for successor in successors(blocks[id]) {
                if let Some(list) = predecessors.get_mut(&successor) {
                    list.push(*id);
                }
            }
        }

        let all: IndexSet<i32> = order.iter().copied().collect();
        let mut dominators: IndexMap<i32, IndexSet<i32>> = order
            .iter()
            .map(|id| {
                (
                    *id,
                    if *id == method.entry_block_id {
                        IndexSet::from([*id])
                    } else {
                        all.clone()
                    },
                )
            })
            .collect();
        let mut changed = true;
        while changed {
            changed = false;
            for id in &order {
                if *id == method.entry_block_id {
                    continue;
                }

                let mut merged: Option<IndexSet<i32>> = None;
                for predecessor in &predecessors[id] {
                    match &mut merged {
                        None => merged = Some(dominators[predecessor].clone()),
                        Some(current) => {
                            let owned = &dominators[predecessor];
                            current.retain(|item| owned.contains(item));
                        }
                    }
                }

                let mut merged = merged.unwrap_or_default();
                merged.insert(*id);
                let equal = merged.len() == dominators[id].len()
                    && merged.iter().all(|item| dominators[id].contains(item));
                if !equal {
                    dominators.insert(*id, merged);
                    changed = true;
                }
            }
        }

        dominators
    }
}

/// 队列仅供到达分析内部使用锚点（与 C# 队列语义的对应）。
#[allow(dead_code)]
fn _queue_anchor() -> VecDeque<i32> {
    VecDeque::new()
}
