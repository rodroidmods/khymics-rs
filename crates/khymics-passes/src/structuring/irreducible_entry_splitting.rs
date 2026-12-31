//! Port of `Khymics.Decompiler/Structuring/IrreducibleEntrySplitting.cs` (355 lines):
//! 多入口的环（不可约 CFG）按受控节点分裂改成单入口。
//!
//! NOTE(port): C# `Apply` 以引用取参、无可拆时返回 null；此处 `apply` 取
//! `&SemanticMethod`、`Option<&JumpTableRegistry>`，无可拆时返回 `None`
//! （与 control_flow_structurer 的 NOTE(port) 桩签名一致）。`TrySplitInSubgraph`
//! 的 `allowed` 以 `Option<&HashSet<i32>>` 承接；`subSucc` 在 allowed 非空时
//! 物化一份过滤后的映射（C# 同口径）。第 133 行 `(allowed is null ||
//! allowed.Contains(source) || true)` 的 `|| true` 在 C# 即恒真，此处按其
//! 实际语义（只看前驱不在分量内）移植。

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{SemanticBlock, SemanticMethod, SemanticStatement, SemanticStatementKind};
use khymics_frontend::disasm::arm64_jump_table_resolver::JumpTableRegistry;

use crate::semantics::semantic_jump_tables::SemanticJumpTables;
use crate::semantics::semantic_reachability::SemanticReachability;

/// C# `IrreducibleEntrySplitting`（public static）。
pub struct IrreducibleEntrySplitting;

impl IrreducibleEntrySplitting {
    /// C# `MaxCopiedStatements`：一次复制最多这么多条语句。
    const MAX_COPIED_STATEMENTS: usize = 128;
    /// C# `MaxSplits`：一个方法最多分裂这么多个入口。
    const MAX_SPLITS: i32 = 24;

    /// C# `Apply`。
    pub fn apply(
        method: &SemanticMethod,
        jump_tables: Option<&JumpTableRegistry>,
    ) -> Option<SemanticMethod> {
        let mut current = method.clone();
        let mut splits: i32 = 0;
        while splits < Self::MAX_SPLITS
            && let Some(next) = Self::split_one(&current, jump_tables)
        {
            current = next;
            splits += 1;
        }

        if splits == 0 { None } else { Some(current) }
    }

    /// C# `SplitOne`。
    fn split_one(
        method: &SemanticMethod,
        jump_tables: Option<&JumpTableRegistry>,
    ) -> Option<SemanticMethod> {
        let blocks: IndexMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let ids: IndexSet<i32> = blocks.keys().copied().collect();
        let mut successors: HashMap<i32, Vec<i32>> = HashMap::new();
        for block in method.blocks.iter() {
            let cases = SemanticJumpTables::targets(block, jump_tables, &ids)?;
            let mut targets: Vec<i32> = Vec::new();
            for target in SemanticReachability::successors(block)
                .into_iter()
                .chain(cases.into_iter())
            {
                if !targets.contains(&target) {
                    targets.push(target);
                }
            }
            successors.insert(block.id, targets);
        }

        let mut landing_pads: HashSet<i32> = HashSet::new();
        for block in method.blocks.iter() {
            landing_pads.extend(block.exception_successors.iter().copied());
        }
        let order = Self::reverse_postorder(method.entry_block_id, &successors);
        let rank: HashMap<i32, i32> = order
            .iter()
            .enumerate()
            .map(|(index, id)| (*id, index as i32))
            .collect();
        let mut predecessors: HashMap<i32, Vec<i32>> = HashMap::new();
        for (source, targets) in successors.iter() {
            if !rank.contains_key(source) {
                continue;
            }
            for target in targets {
                predecessors.entry(*target).or_default().push(*source);
            }
        }

        // 经典 Havlak 嵌套环扫描：对单个外层单入口强连通分量，剥去其唯一入口头 H 后在子图 C \ {H} 上递归
        // 寻找内部多入口不可约环，彻底解决「外层可约循环嵌套内层不可约循环」无法分裂的缺陷。
        Self::try_split_in_subgraph(
            method,
            &blocks,
            &order,
            &rank,
            &successors,
            &predecessors,
            &landing_pads,
            None,
            0,
        )
    }

    /// C# `TrySplitInSubgraph`。
    #[allow(clippy::too_many_arguments)]
    fn try_split_in_subgraph(
        method: &SemanticMethod,
        blocks: &IndexMap<i32, SemanticBlock>,
        order: &[i32],
        rank: &HashMap<i32, i32>,
        successors: &HashMap<i32, Vec<i32>>,
        predecessors: &HashMap<i32, Vec<i32>>,
        landing_pads: &HashSet<i32>,
        allowed: Option<&HashSet<i32>>,
        depth: i32,
    ) -> Option<SemanticMethod> {
        if depth > 16 {
            return None;
        }

        let sub_order: Vec<i32> = match allowed {
            None => order.to_vec(),
            Some(allowed) => order
                .iter()
                .copied()
                .filter(|id| allowed.contains(id))
                .collect(),
        };
        if sub_order.len() < 2 {
            return None;
        }

        let sub_succ: HashMap<i32, Vec<i32>> = match allowed {
            None => successors.clone(),
            Some(allowed) => sub_order
                .iter()
                .map(|id| {
                    (
                        *id,
                        successors
                            .get(id)
                            .cloned()
                            .unwrap_or_default()
                            .into_iter()
                            .filter(|target| allowed.contains(target))
                            .collect(),
                    )
                })
                .collect(),
        };

        for component in Self::strongly_connected_components(&sub_order, &sub_succ) {
            if component.len() < 2 {
                continue;
            }

            let mut entries: Vec<i32> = component
                .iter()
                .copied()
                .filter(|id| {
                    *id == method.entry_block_id
                        || predecessors.get(id).is_some_and(|sources| {
                            sources.iter().any(|source| !component.contains(source))
                        })
                })
                .collect();
            entries.sort_by_key(|id| rank.get(id).copied().unwrap_or(i32::MAX));
            if entries.len() == 1 {
                // 单入口外层循环：剥去头节点 entries[0]，递归检查内层是否存在嵌套不可约环！
                let mut inner_allowed: HashSet<i32> = component.clone();
                inner_allowed.remove(&entries[0]);
                if let Some(nested_split) = Self::try_split_in_subgraph(
                    method,
                    blocks,
                    order,
                    rank,
                    successors,
                    predecessors,
                    landing_pads,
                    Some(&inner_allowed),
                    depth + 1,
                ) {
                    return Some(nested_split);
                }

                continue;
            }

            if entries.len() < 2 {
                continue;
            }

            let head = entries[0];
            for entry in entries.iter().skip(1).copied() {
                if entry == method.entry_block_id {
                    continue;
                }

                let region = Self::region(entry, head, &component, &sub_succ);
                let has_landing = region.iter().any(|id| landing_pads.contains(id));
                let has_indirect = region.iter().any(|id| {
                    matches!(
                        blocks
                            .get(id)
                            .and_then(|block| block.statements.last())
                            .map(|statement| &statement.kind),
                        Some(SemanticStatementKind::IndirectBranch { .. })
                    )
                });
                let statement_count: usize = region
                    .iter()
                    .map(|id| {
                        blocks
                            .get(id)
                            .map(|block| block.statements.len())
                            .unwrap_or(0)
                    })
                    .sum();
                if has_landing || has_indirect || statement_count > Self::MAX_COPIED_STATEMENTS {
                    continue;
                }

                let Some(entry_predecessors) = predecessors.get(&entry) else {
                    continue;
                };
                let mut outside: Vec<i32> = Vec::new();
                for source in entry_predecessors.iter().copied() {
                    if !component.contains(&source) && !outside.contains(&source) {
                        outside.push(source);
                    }
                }
                // 经跳转表进来的前驱改不了跳转（case 目标按登记取），这个入口不动。
                let outside_ok = outside.iter().all(|source| {
                    matches!(
                        blocks
                            .get(source)
                            .and_then(|block| block.statements.last())
                            .map(|statement| &statement.kind),
                        Some(
                            SemanticStatementKind::Branch { .. }
                                | SemanticStatementKind::ConditionalBranch { .. }
                        )
                    )
                });
                if !outside_ok {
                    continue;
                }

                return Some(Self::duplicate(method, blocks, &region, entry, &outside));
            }
        }

        None
    }

    /// C# `Region`：环里从 `entry` 出发、不经过 `head` 能走到的块（含 entry）。
    fn region(
        entry: i32,
        head: i32,
        component: &HashSet<i32>,
        successors: &HashMap<i32, Vec<i32>>,
    ) -> Vec<i32> {
        let mut region: Vec<i32> = Vec::new();
        let mut seen: HashSet<i32> = HashSet::new();
        seen.insert(entry);
        let mut pending: VecDeque<i32> = VecDeque::new();
        pending.push_back(entry);
        while let Some(id) = pending.pop_front() {
            region.push(id);
            if let Some(targets) = successors.get(&id) {
                for next in targets.iter().copied() {
                    if next != head && component.contains(&next) && seen.insert(next) {
                        pending.push_back(next);
                    }
                }
            }
        }
        region
    }

    /// C# `Duplicate`。
    fn duplicate(
        method: &SemanticMethod,
        blocks: &IndexMap<i32, SemanticBlock>,
        region: &[i32],
        entry: i32,
        outside: &[i32],
    ) -> SemanticMethod {
        let mut next_id: i32 = blocks.keys().copied().max().unwrap_or(0) + 1;
        let mut copies: HashMap<i32, i32> = HashMap::new();
        for id in region {
            copies.insert(*id, next_id);
            next_id += 1;
        }
        let added: Vec<SemanticBlock> = region
            .iter()
            .map(|id| {
                let original = &blocks[id];
                SemanticBlock::with_exception_successors(
                    copies[id],
                    Arc::from(
                        original
                            .statements
                            .iter()
                            .map(|statement| Self::retarget(statement, &copies))
                            .collect::<Vec<_>>(),
                    ),
                    original.exception_successors.clone(),
                )
            })
            .collect();

        let mut redirect: HashMap<i32, i32> = HashMap::new();
        redirect.insert(entry, copies[&entry]);
        let mut result = SemanticMethod::new(
            method.method.clone(),
            method.is_static,
            method.return_type.clone(),
            method.parameters.clone(),
        );
        result.entry_block_id = method.entry_block_id;
        result.copy_metadata_from(method, false);
        for block in method.blocks.iter() {
            if outside.contains(&block.id) {
                let mut statements: Vec<SemanticStatement> =
                    block.statements.iter().cloned().collect();
                let last_index = statements.len() - 1;
                statements[last_index] = Self::retarget(
                    block
                        .statements
                        .last()
                        .expect("outside blocks end in a branch"),
                    &redirect,
                );
                result.add_block(SemanticBlock::with_exception_successors(
                    block.id,
                    Arc::from(statements),
                    block.exception_successors.clone(),
                ));
            } else {
                result.add_block(block.clone());
            }
        }

        for block in added {
            result.add_block(block);
        }

        result.diagnostics.extend_from(&method.diagnostics);

        result
    }

    /// C# `Retarget`。
    fn retarget(statement: &SemanticStatement, map: &HashMap<i32, i32>) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Branch { target_block } => {
                if let Some(target) = map.get(target_block).copied() {
                    SemanticStatement {
                        kind: SemanticStatementKind::Branch {
                            target_block: target,
                        },
                        evidence: statement.evidence.clone(),
                    }
                } else {
                    statement.clone()
                }
            }
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => SemanticStatement {
                kind: SemanticStatementKind::ConditionalBranch {
                    condition: condition.clone(),
                    true_block: map.get(true_block).copied().unwrap_or(*true_block),
                    false_block: map.get(false_block).copied().unwrap_or(*false_block),
                },
                evidence: statement.evidence.clone(),
            },
            _ => statement.clone(),
        }
    }

    /// C# `ReversePostorder`。
    fn reverse_postorder(entry: i32, successors: &HashMap<i32, Vec<i32>>) -> Vec<i32> {
        let mut visited: HashSet<i32> = HashSet::new();
        let mut postorder: Vec<i32> = Vec::new();
        let mut stack: Vec<(i32, usize)> = Vec::new();
        stack.push((entry, 0));
        visited.insert(entry);
        while let Some(&(id, next)) = stack.last() {
            let targets: &[i32] = successors
                .get(&id)
                .map(|list| list.as_slice())
                .unwrap_or(&[]);
            if next < targets.len() {
                stack.pop();
                stack.push((id, next + 1));
                let target = targets[next];
                if successors.contains_key(&target) && visited.insert(target) {
                    stack.push((target, 0));
                }
                continue;
            }

            stack.pop();
            postorder.push(id);
        }

        postorder.reverse();
        postorder
    }

    /// C# `StronglyConnectedComponents`：可达块上按普通边（含跳转表 case 边）的强连通分量（Tarjan，迭代）。
    fn strongly_connected_components(
        nodes: &[i32],
        successors: &HashMap<i32, Vec<i32>>,
    ) -> Vec<HashSet<i32>> {
        let reachable: HashSet<i32> = nodes.iter().copied().collect();
        let mut index: HashMap<i32, i32> = HashMap::new();
        let mut low: HashMap<i32, i32> = HashMap::new();
        let mut on_stack: HashSet<i32> = HashSet::new();
        let mut stack: Vec<i32> = Vec::new();
        let mut components: Vec<HashSet<i32>> = Vec::new();
        let mut counter: i32 = 0;
        for root in nodes.iter().copied() {
            if index.contains_key(&root) {
                continue;
            }

            let mut work: Vec<(i32, usize, Vec<i32>)> = Vec::new();
            index.insert(root, counter);
            low.insert(root, counter);
            counter += 1;
            stack.push(root);
            on_stack.insert(root);
            work.push((
                root,
                0,
                Self::reachable_targets(root, successors, &reachable),
            ));
            while let Some(&(id, next, _)) = work.last() {
                let targets: Vec<i32> = work.last().expect("checked").2.clone();
                if next < targets.len() {
                    work.pop();
                    work.push((id, next + 1, targets.clone()));
                    let target = targets[next];
                    if !index.contains_key(&target) {
                        index.insert(target, counter);
                        low.insert(target, counter);
                        counter += 1;
                        stack.push(target);
                        on_stack.insert(target);
                        let target_successors =
                            Self::reachable_targets(target, successors, &reachable);
                        work.push((target, 0, target_successors));
                    } else if on_stack.contains(&target) {
                        let target_index = index[&target];
                        let entry = low.get_mut(&id).expect("indexed");
                        *entry = (*entry).min(target_index);
                    }

                    continue;
                }

                work.pop();
                if let Some(&(parent, _, _)) = work.last() {
                    let child_low = low[&id];
                    let entry = low.get_mut(&parent).expect("indexed");
                    *entry = (*entry).min(child_low);
                }

                if low[&id] == index[&id] {
                    let mut component: HashSet<i32> = HashSet::new();
                    loop {
                        let member = stack.pop().expect("Tarjan stack non-empty at SCC root");
                        on_stack.remove(&member);
                        component.insert(member);
                        if member == id {
                            break;
                        }
                    }
                    components.push(component);
                }
            }
        }

        components
    }

    fn reachable_targets(
        id: i32,
        successors: &HashMap<i32, Vec<i32>>,
        reachable: &HashSet<i32>,
    ) -> Vec<i32> {
        successors
            .get(&id)
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .filter(|target| reachable.contains(target))
            .collect()
    }
}
