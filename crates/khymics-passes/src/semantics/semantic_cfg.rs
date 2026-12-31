//! Port of `Khymics.Decompiler/Semantics/SemanticCfg.cs`.
//!
//! 语义 IR 的统一控制流图：唯一真源地整合普通分支边、switch 跳转表目标以及异常边。
//! 所有语义趟统一查询此类，彻底替代按 `block.Id` 数值排序、漏掉异常边或漏掉跳转表的手写遍历。

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{SemanticBlock, SemanticMethod, SemanticStatementKind};
use khymics_frontend::disasm::arm64_jump_table_resolver::JumpTableRegistry;

use super::semantic_jump_tables::SemanticJumpTables;
use super::semantic_reachability::SemanticReachability;

/// 语义 IR 的统一控制流图。
pub struct SemanticCfg {
    entry_block_id: i32,
    blocks: IndexMap<i32, SemanticBlock>,
    normal_successors: IndexMap<i32, Arc<[i32]>>,
    all_successors: IndexMap<i32, Arc<[i32]>>,
    normal_predecessors: IndexMap<i32, Arc<[i32]>>,
    all_predecessors: IndexMap<i32, Arc<[i32]>>,
    has_unresolved_indirect_branch: bool,
}

impl SemanticCfg {
    fn new(
        entry_block_id: i32,
        blocks: IndexMap<i32, SemanticBlock>,
        normal_successors: IndexMap<i32, Arc<[i32]>>,
        all_successors: IndexMap<i32, Arc<[i32]>>,
        normal_predecessors: IndexMap<i32, Arc<[i32]>>,
        all_predecessors: IndexMap<i32, Arc<[i32]>>,
        has_unresolved_indirect_branch: bool,
    ) -> Self {
        Self {
            entry_block_id,
            blocks,
            normal_successors,
            all_successors,
            normal_predecessors,
            all_predecessors,
            has_unresolved_indirect_branch,
        }
    }

    pub fn entry_block_id(&self) -> i32 {
        self.entry_block_id
    }

    /// 是否存在未能从跳转表精确解析目标的间接分支。
    pub fn has_unresolved_indirect_branch(&self) -> bool {
        self.has_unresolved_indirect_branch
    }

    pub fn blocks(&self) -> &IndexMap<i32, SemanticBlock> {
        &self.blocks
    }

    pub fn build(method: &SemanticMethod, jump_tables: Option<&JumpTableRegistry>) -> Self {
        let registry_owned = if jump_tables.is_none() {
            SemanticReachability::current_registry()
        } else {
            None
        };
        let registry = jump_tables.or(registry_owned.as_ref());
        let blocks: IndexMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let valid_ids: IndexSet<i32> = blocks.keys().copied().collect();

        let has_indirect = method.blocks.iter().any(|block| {
            block.statements.iter().any(|statement| {
                matches!(statement.kind, SemanticStatementKind::IndirectBranch { .. })
            })
        });
        let fallback_indirect_targets: Vec<i32> = if has_indirect {
            SemanticReachability::indirect_targets(method)
        } else {
            Vec::new()
        };
        let mut unresolved_indirect = false;

        let mut normal_succs: IndexMap<i32, Arc<[i32]>> = IndexMap::new();
        let mut all_succs: IndexMap<i32, Arc<[i32]>> = IndexMap::new();
        let mut normal_preds_builder: IndexMap<i32, IndexSet<i32>> =
            blocks.keys().map(|id| (*id, IndexSet::new())).collect();
        let mut all_preds_builder: IndexMap<i32, IndexSet<i32>> =
            blocks.keys().map(|id| (*id, IndexSet::new())).collect();

        for block in method.blocks.iter() {
            let mut normal: Vec<i32> = Vec::new();
            for successor in SemanticReachability::statement_successors(block) {
                if valid_ids.contains(&successor) && !normal.contains(&successor) {
                    normal.push(successor);
                }
            }

            if block.statements.iter().any(|statement| {
                matches!(statement.kind, SemanticStatementKind::IndirectBranch { .. })
            }) {
                let mut targets: Option<Vec<i32>> = None;
                if let Some(registry) = registry {
                    let resolved = SemanticJumpTables::targets(block, Some(registry), &valid_ids);
                    if let Some(resolved) = resolved
                        && !resolved.is_empty()
                    {
                        targets = Some(resolved);
                    }
                }

                let targets = match targets {
                    Some(resolved) => resolved,
                    None => {
                        unresolved_indirect = true;
                        fallback_indirect_targets.clone()
                    }
                };

                for target in targets {
                    if valid_ids.contains(&target) && !normal.contains(&target) {
                        normal.push(target);
                    }
                }
            }

            let mut all: Vec<i32> = normal.clone();
            for exceptional in block.exception_successors.iter() {
                if valid_ids.contains(exceptional) && !all.contains(exceptional) {
                    all.push(*exceptional);
                }
            }

            let normal_arr: Arc<[i32]> = Arc::from(normal.as_slice());
            let all_arr: Arc<[i32]> = Arc::from(all.as_slice());
            normal_succs.insert(block.id, normal_arr.clone());
            all_succs.insert(block.id, all_arr.clone());

            for successor in normal_arr.iter() {
                normal_preds_builder
                    .get_mut(successor)
                    .expect("valid successor")
                    .insert(block.id);
            }

            for successor in all_arr.iter() {
                all_preds_builder
                    .get_mut(successor)
                    .expect("valid successor")
                    .insert(block.id);
            }
        }

        let sort_preds = |builder: IndexMap<i32, IndexSet<i32>>| -> IndexMap<i32, Arc<[i32]>> {
            builder
                .into_iter()
                .map(|(id, set)| {
                    let mut ids: Vec<i32> = set.iter().copied().collect();
                    ids.sort_unstable();
                    (id, Arc::from(ids.as_slice()))
                })
                .collect()
        };

        Self::new(
            method.entry_block_id,
            blocks,
            normal_succs,
            all_succs,
            sort_preds(normal_preds_builder),
            sort_preds(all_preds_builder),
            unresolved_indirect,
        )
    }

    pub fn successors_of(&self, block_id: i32, include_exceptions: bool) -> Arc<[i32]> {
        let map = if include_exceptions {
            &self.all_successors
        } else {
            &self.normal_successors
        };
        map.get(&block_id)
            .cloned()
            .unwrap_or_else(|| Arc::from(Vec::<i32>::new()))
    }

    pub fn predecessors_of(&self, block_id: i32, include_exceptions: bool) -> Arc<[i32]> {
        let map = if include_exceptions {
            &self.all_predecessors
        } else {
            &self.normal_predecessors
        };
        map.get(&block_id)
            .cloned()
            .unwrap_or_else(|| Arc::from(Vec::<i32>::new()))
    }

    /// 从 `start_block` 出发沿出边可达的块集合（含自身，可选择是否算入自环第一步）。
    pub fn reachable_from(
        &self,
        start_block: i32,
        include_self: bool,
        include_exceptions: bool,
    ) -> HashSet<i32> {
        let mut visited: HashSet<i32> = HashSet::new();
        let mut stack: Vec<i32> = Vec::new();
        if include_self {
            if self.blocks.contains_key(&start_block) {
                visited.insert(start_block);
                stack.push(start_block);
            }
        } else {
            for successor in self.successors_of(start_block, include_exceptions).iter() {
                if visited.insert(*successor) {
                    stack.push(*successor);
                }
            }
        }

        while let Some(current) = stack.pop() {
            for successor in self.successors_of(current, include_exceptions).iter() {
                if visited.insert(*successor) {
                    stack.push(*successor);
                }
            }
        }

        visited
    }

    /// 语句点 `(from_block, from_index)` 之后（严格在之后，包含沿回边再次回到 `from_block` 较早语句）
    /// 是否能到达语句点 `(to_block, to_index)`。
    pub fn can_reach_statement_after(
        &self,
        from_block: i32,
        from_index: i32,
        to_block: i32,
        to_index: i32,
        include_exceptions: bool,
    ) -> bool {
        if from_block == to_block && to_index > from_index {
            return true;
        }

        let reachable_after = self.reachable_from(from_block, false, include_exceptions);
        reachable_after.contains(&to_block)
    }

    /// 按逆后序（RPO）返回从入口可达的所有块。
    pub fn reverse_post_order(&self, include_exceptions: bool) -> Vec<i32> {
        let mut post: Vec<i32> = Vec::with_capacity(self.blocks.len());
        let mut visited: HashSet<i32> = HashSet::new();
        let mut stack: Vec<(i32, usize)> = Vec::new();
        if self.blocks.contains_key(&self.entry_block_id) && visited.insert(self.entry_block_id) {
            stack.push((self.entry_block_id, 0));
        }

        while let Some((id, next_index)) = stack.pop() {
            let successors = self.successors_of(id, include_exceptions);
            if next_index < successors.len() {
                stack.push((id, next_index + 1));
                let child = successors[next_index];
                if visited.insert(child) {
                    stack.push((child, 0));
                }
            } else {
                post.push(id);
            }
        }

        post.reverse();
        post
    }

    /// 计算包含跳转表边（以及可选异常边）的支配集合。
    pub fn compute_dominators(&self, include_exceptions: bool) -> IndexMap<i32, IndexSet<i32>> {
        let order = self.reverse_post_order(include_exceptions);
        let all: IndexSet<i32> = order.iter().copied().collect();
        let mut dom: IndexMap<i32, IndexSet<i32>> =
            order.iter().map(|id| (*id, all.clone())).collect();
        if dom.contains_key(&self.entry_block_id) {
            dom.insert(self.entry_block_id, IndexSet::from([self.entry_block_id]));
        }

        let mut changed = true;
        while changed {
            changed = false;
            for id in &order {
                if *id == self.entry_block_id {
                    continue;
                }

                let mut merged: Option<IndexSet<i32>> = None;
                for predecessor in self.predecessors_of(*id, include_exceptions).iter() {
                    // C# dict iteration in the original over a Dictionary<,> of
                    // HashSet<int>; insertion order is block-id order of the
                    // RPO map here, which is equivalent for set intersection.
                    let Some(pred_dom) = dom.get(predecessor) else {
                        continue;
                    };
                    match &mut merged {
                        None => merged = Some(pred_dom.clone()),
                        Some(current) => {
                            current.retain(|item| pred_dom.contains(item));
                        }
                    }
                }

                let mut merged = merged.unwrap_or_default();
                merged.insert(*id);
                let sets_eq = merged.len() == dom[id].len()
                    && merged.iter().all(|item| dom[id].contains(item));
                if !sets_eq {
                    dom.insert(*id, merged);
                    changed = true;
                }
            }
        }

        dom
    }
}
