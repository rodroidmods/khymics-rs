//! Port of `Khymics.Decompiler/Semantics/StraightLineMerge.cs`.
//!
//! 把「A 只落到 B、B 只有 A 一个前驱」的两块合成一块。
//! 空 `goto` 收掉之后，`PopLast` / `SerializableClone` 这类
//! 直线方法还剩 `assign; goto next`；不合成，结构化会当成 Dispatcher。
//! 回边、异常边、多前驱都不碰。跳转表的 case / default 目标另有一条看不见的入边（表在
//! `Disassembly.JumpTableRegistry` 里，不在语句里）：它们不并进前驱，否则表指向一块已经没了的块，
//! 整个 switch 退回「间接分支未解析」。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{SemanticBlock, SemanticMethod, SemanticStatement, SemanticStatementKind};
use khymics_frontend::disasm::arm64_jump_table_resolver::JumpTableRegistry;

pub struct StraightLineMerge;

impl StraightLineMerge {
    pub fn apply(
        method: SemanticMethod,
        jump_tables: Option<&JumpTableRegistry>,
    ) -> SemanticMethod {
        if method.blocks.iter().any(Self::has_exception_edges) {
            return method;
        }

        let pinned = Self::jump_table_targets(&method, jump_tables);
        let mut blocks: HashMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        loop {
            let predecessors = Self::predecessors(&blocks);
            let mut ordered: Vec<i32> = blocks.keys().copied().collect();
            ordered.sort_unstable();
            let mut merged = false;
            for block_id in ordered {
                let Some(block) = blocks.get(&block_id).cloned() else {
                    continue;
                };
                let Some(next_id) = Self::try_successor(&block) else {
                    continue;
                };
                if next_id == block.id
                    || !blocks.contains_key(&next_id)
                    || next_id == method.entry_block_id
                    || pinned.contains(&next_id)
                {
                    continue;
                }
                let next = blocks[&next_id].clone();
                let Some(sources) = predecessors.get(&next_id) else {
                    continue;
                };
                if sources.len() != 1 || sources[0] != block.id {
                    continue;
                }
                if Self::has_exception_edges(&block) || Self::has_exception_edges(&next) {
                    continue;
                }

                let mut statements: Vec<SemanticStatement> =
                    block.statements[..block.statements.len() - 1].to_vec();
                statements.extend(next.statements.iter().cloned());
                blocks.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(statements),
                        exception_successors: next.exception_successors,
                    },
                );
                blocks.remove(&next_id);
                merged = true;
                break;
            }
            if !merged {
                break;
            }
        }

        if blocks.len() == method.blocks.len() {
            return method;
        }

        let mut result = method.clone();
        result.blocks = method
            .blocks
            .iter()
            .filter_map(|block| blocks.get(&block.id).cloned())
            .collect();
        result
    }

    fn try_successor(block: &SemanticBlock) -> Option<i32> {
        match block.statements.last().map(|statement| &statement.kind) {
            Some(SemanticStatementKind::Branch { target_block }) => Some(*target_block),
            _ => None,
        }
    }

    /// 方法里各间接分支（按证据里的分支地址）在跳转表登记的 case / default 目标块。
    fn jump_table_targets(
        method: &SemanticMethod,
        jump_tables: Option<&JumpTableRegistry>,
    ) -> HashSet<i32> {
        let mut targets = HashSet::new();
        for indirect in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .filter_map(|statement| match &statement.kind {
                SemanticStatementKind::IndirectBranch { .. } => Some(statement),
                _ => None,
            })
        {
            let Some(registry) = jump_tables else {
                // 不知道表在哪：所有块都可能是 case 目标，一块都不并。
                return method.blocks.iter().map(|block| block.id).collect();
            };
            for address in indirect
                .evidence
                .items()
                .iter()
                .filter_map(|item| item.address_start)
            {
                if let Some(table) = registry.try_get(address) {
                    targets.extend(table.cases.iter().map(|(_, target)| target.0));
                    targets.insert(table.default.0);
                }
            }
        }
        targets
    }

    fn has_exception_edges(block: &SemanticBlock) -> bool {
        !block.exception_successors.is_empty()
            || block
                .statements
                .iter()
                .any(|statement| matches!(statement.kind, SemanticStatementKind::Throw { .. }))
    }

    fn predecessors(blocks: &HashMap<i32, SemanticBlock>) -> HashMap<i32, Vec<i32>> {
        // NOTE(port): C# uses `SemanticReachability.StatementSuccessors`
        // (Wave 0 foundation, not yet ported); inlined over the last
        // terminator statements of each block (all Branch/ConditionalBranch
        // statements, matching the C# iterator).
        let mut incoming: HashMap<i32, Vec<i32>> = HashMap::new();
        for block in blocks.values() {
            for successor in statement_successors(block) {
                incoming.entry(successor).or_default().push(block.id);
            }
        }
        incoming
    }
}

/// 转发到已移植的 `SemanticReachability.StatementSuccessors`（含登记表边，与 C# 一致）。
pub(crate) fn statement_successors(block: &SemanticBlock) -> Vec<i32> {
    super::semantic_reachability::SemanticReachability::statement_successors(block)
}

/// 转发到已移植的 `SemanticReachability.Successors`。
pub(crate) fn successors(block: &SemanticBlock) -> Vec<i32> {
    super::semantic_reachability::SemanticReachability::successors(block)
}

/// 转发到已移植的 `SemanticReachability.KeepReachable`（参数由 HashMap 换成 IndexMap）。
pub(crate) fn keep_reachable(
    method: &SemanticMethod,
    rewritten: &HashMap<i32, SemanticBlock>,
) -> SemanticMethod {
    let rewritten_index: indexmap::IndexMap<i32, SemanticBlock> = rewritten
        .iter()
        .map(|(id, block)| (*id, block.clone()))
        .collect();
    super::semantic_reachability::SemanticReachability::keep_reachable(method, &rewritten_index)
}

/// 转发到已移植的 `SemanticReachability.StatementReachable`（IndexSet → HashSet）。
#[allow(dead_code)]
pub(crate) fn statement_reachable(method: &SemanticMethod) -> HashSet<i32> {
    super::semantic_reachability::SemanticReachability::statement_reachable(method)
        .into_iter()
        .collect()
}

/// `SemanticReachability` 区域收集的内联版：从 seeds 沿语句后继走，stop_at 里的块不进。
pub(crate) fn statement_reachable_from(
    seeds: &[i32],
    blocks: &std::collections::HashMap<i32, SemanticBlock>,
    stop_at: Option<&HashSet<i32>>,
) -> HashSet<i32> {
    let mut visited: HashSet<i32> = HashSet::new();
    let mut pending: Vec<i32> = Vec::new();
    for &seed in seeds {
        if stop_at.is_none_or(|stop| !stop.contains(&seed)) {
            pending.push(seed);
        }
    }
    while let Some(id) = pending.pop() {
        if stop_at.is_some_and(|stop| stop.contains(&id)) || !visited.insert(id) {
            continue;
        }
        if let Some(block) = blocks.get(&id) {
            for successor in statement_successors(block) {
                if stop_at.is_none_or(|stop| !stop.contains(&successor)) {
                    pending.push(successor);
                }
            }
        }
    }
    visited
}

/// `SemanticMethod` 按新块表重建（C# 各趟的 `new SemanticMethod(...)` + 拷贝诊断的等价物；
/// Rust 版保留 locals / landing_pads / 诊断，与 `copy_metadata_from` 一致）。
pub(crate) fn with_blocks(method: &SemanticMethod, blocks: Vec<SemanticBlock>) -> SemanticMethod {
    let mut result = method.clone();
    result.blocks = blocks;
    result
}
