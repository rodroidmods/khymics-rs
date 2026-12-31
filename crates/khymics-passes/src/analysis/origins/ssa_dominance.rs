//! Port of `Khymics.Decompiler/Analysis/Origins/SsaDominance.cs`.
//!
//! 机器 SSA 的块上的支配关系（Cooper–Harvey–Kennedy 的迭代算法，按逆后序）。
//! 从入口到不了的块不被任何块支配，也不支配别的块。

use indexmap::IndexMap;
use khymics_core::ir::{BlockId, SsaMethod};

pub struct SsaDominance {
    /// 块的逆后序号（入口是 0）。
    order: IndexMap<BlockId, i32>,
    /// 按逆后序号记的直接支配者；入口的是它自己。
    immediate: Vec<i32>,
    blocks: Vec<BlockId>,
}

impl SsaDominance {
    pub fn new(method: &SsaMethod) -> Self {
        let mut postorder: Vec<BlockId> = Vec::new();
        let mut seen: indexmap::IndexSet<BlockId> = indexmap::IndexSet::from([method.entry_block]);
        let mut walk: Vec<(BlockId, usize)> = vec![(method.entry_block, 0)];
        while let Some((block, next)) = walk.pop() {
            let successors: &[BlockId] = method
                .blocks
                .get(&block)
                .map(|body| body.successors.as_ref())
                .unwrap_or(&[]);
            if next < successors.len() {
                walk.push((block, next + 1));
                if seen.insert(successors[next]) {
                    walk.push((successors[next], 0));
                }
            } else {
                postorder.push(block);
            }
        }

        postorder.reverse();
        let blocks = postorder.clone();
        let mut order: IndexMap<BlockId, i32> = IndexMap::new();
        for (index, block) in postorder.iter().enumerate() {
            order.insert(*block, index as i32);
        }

        let mut immediate = vec![-1; postorder.len()];
        if !postorder.is_empty() {
            immediate[0] = 0;
        }

        let mut changed = true;
        while changed {
            changed = false;
            for index in 1..postorder.len() {
                let Some(body) = method.blocks.get(&postorder[index]) else {
                    continue;
                };

                let mut chosen: i32 = -1;
                for predecessor in body.predecessors.iter() {
                    if let Some(arriving) = order.get(predecessor).copied()
                        && immediate[arriving as usize] >= 0
                    {
                        chosen = if chosen < 0 {
                            arriving
                        } else {
                            Self::meet(chosen, arriving, &immediate)
                        };
                    }
                }

                if chosen >= 0 && immediate[index] != chosen {
                    immediate[index] = chosen;
                    changed = true;
                }
            }
        }

        Self {
            order,
            immediate,
            blocks,
        }
    }

    fn meet(mut left: i32, mut right: i32, immediate: &[i32]) -> i32 {
        while left != right {
            while left > right {
                left = immediate[left as usize];
            }

            while right > left {
                right = immediate[right as usize];
            }
        }

        left
    }

    /// 直接支配者；入口、到不了的块没有。
    pub fn immediate_dominator(&self, block: BlockId) -> Option<BlockId> {
        let index = self.order.get(&block).copied()?;
        if index > 0 && self.immediate[index as usize] >= 0 {
            Some(self.blocks[self.immediate[index as usize] as usize])
        } else {
            None
        }
    }

    /// 到 `block` 的每条路都先经过 `dominator`（块支配它自己）。
    pub fn dominates(&self, dominator: BlockId, block: BlockId) -> bool {
        let (Some(mut top), Some(mut current)) = (
            self.order.get(&dominator).copied(),
            self.order.get(&block).copied(),
        ) else {
            return false;
        };
        let _ = &mut top;

        while current > top && self.immediate[current as usize] >= 0 {
            current = self.immediate[current as usize];
        }

        current == top
    }
}
