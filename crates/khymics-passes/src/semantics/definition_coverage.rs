//! Port of `Khymics.Decompiler/Semantics/Types/DefinitionCoverage.cs`.
//!
//! 语义 IR 不是严格 SSA：寄存器合并之后，同一个局部编号在不同位置可能是不同的值（callee-saved 寄存器里
//! 先放一个地址、catch 块里再放异常对象）。"只写一次"推不出"定义支配所有使用"。
//!
//! 这里做一次前向数据流：每个块入口"可能还没被定义"的局部集合（入口块全体；经正常边减去前驱里定义过的；
//! 经异常边不减——异常可能在定义之前发生）。一次使用若所在块入口可能未定义、且块内在它之前也没有定义，
//! 就是没被覆盖。凡有一次使用没被覆盖的局部，不能拿它的定义当它的值 / 类型。
//! 从未被赋值的局部（入参 / live-in）不在此列：它们的值就是入口值。
//!
//! NOTE(port): C# 经 `SemanticCfg.Build` 取后继（含跳转表边）。`SemanticCfg`（Wave 0
//! foundation）落地前，本文件从终结语句直接取正常后继（`Branch`/`ConditionalBranch`），
//! 未能解析的间接分支保守连向所有非入口块——与 C# 对 `HasUnresolvedIndirectBranch`
//! 的处理一致；跳转表边待 foundation 接线后补齐（见报告跨族符号）。

use std::collections::{HashSet, VecDeque};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind,
};

pub struct DefinitionCoverage;

impl DefinitionCoverage {
    pub fn uncovered(method: &SemanticMethod) -> HashSet<i32> {
        // 定理：某局部 L 只有在「某块中存在位于 L 首次定义之前的读（上暴露读）」时，才可能落入 Uncovered。
        // 全在单块内先定后读的局部（巨型初始化方法里占 99%）不必进入跨块位集数据流。
        let mut all_defined: HashSet<i32> = HashSet::new();
        let mut exposed_reads: HashSet<i32> = HashSet::new();
        let mut block_defs: IndexMap<i32, Vec<i32>> = IndexMap::new();
        let mut block_exposed: IndexMap<i32, Vec<i32>> = IndexMap::new();

        for block in &method.blocks {
            let mut defined_here: HashSet<i32> = HashSet::new();
            let mut exposed_here: Vec<i32> = Vec::new();
            for statement in block.statements.iter() {
                let uses = Self::uses(statement);
                for root in uses {
                    for local in SemanticExpressionWalk::all(Some(&root)) {
                        if let SemanticExpressionKind::Local { id, .. } = &local.kind
                            && !defined_here.contains(id)
                        {
                            exposed_reads.insert(*id);
                            exposed_here.push(*id);
                        }
                    }
                }

                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    all_defined.insert(*id);
                    defined_here.insert(*id);
                }
            }

            if !defined_here.is_empty() {
                block_defs.insert(block.id, defined_here.into_iter().collect());
            }
            if !exposed_here.is_empty() {
                block_exposed.insert(block.id, exposed_here);
            }
        }

        let mut defined: IndexMap<i32, usize> = IndexMap::new();
        let mut index_to_local: Vec<i32> = Vec::new();
        for id in &exposed_reads {
            if all_defined.contains(id) {
                defined.insert(*id, index_to_local.len());
                index_to_local.push(*id);
            }
        }

        let mut result: HashSet<i32> = HashSet::new();
        if defined.is_empty() || method.blocks.is_empty() {
            return result;
        }

        let words = (defined.len() + 63) / 64;
        let last_mask: u64 = if defined.len() & 63 == 0 {
            u64::MAX
        } else {
            (1u64 << (defined.len() & 63)) - 1
        };
        let block_count = method.blocks.len();
        let mut ordinal_by_id: IndexMap<i32, usize> = IndexMap::new();
        for (i, block) in method.blocks.iter().enumerate() {
            ordinal_by_id.insert(block.id, i);
        }

        // 每块定义掩码（按 ~defsIn 存，转出时直接 outgoing = maybeUndefined & notDefsIn）。
        let mut not_defs_in: Vec<Vec<u64>> = Vec::with_capacity(block_count);
        for block in &method.blocks {
            let mut mask = vec![u64::MAX; words];
            mask[words - 1] &= last_mask;
            if let Some(defs) = block_defs.get(&block.id) {
                for id in defs {
                    if let Some(bit) = defined.get(id) {
                        mask[bit >> 6] &= !(1u64 << (bit & 63));
                    }
                }
            }
            not_defs_in.push(mask);
        }

        // 正常后继与异常后继；间接分支保守连向所有非入口块（与 C# 一致）。
        let entry_ord = ordinal_by_id.get(&method.entry_block_id).copied();
        let all_non_entry: Vec<usize> = (0..block_count)
            .filter(|ord| Some(*ord) != entry_ord)
            .collect();
        let mut normal_succs: Vec<Vec<usize>> = Vec::with_capacity(block_count);
        let mut exc_succs: Vec<Vec<usize>> = Vec::with_capacity(block_count);
        for block in &method.blocks {
            let has_indirect = block
                .statements
                .iter()
                .any(|s| matches!(s.kind, SemanticStatementKind::IndirectBranch { .. }));
            if has_indirect {
                normal_succs.push(all_non_entry.clone());
            } else {
                let mut list = Vec::new();
                for (target, _exceptional) in Self::successors(block) {
                    if _exceptional {
                        continue;
                    }
                    if let Some(ord) = ordinal_by_id.get(&target) {
                        list.push(*ord);
                    }
                }
                normal_succs.push(list);
            }

            let mut list = Vec::new();
            for et in block.exception_successors.iter() {
                if let Some(ord) = ordinal_by_id.get(et) {
                    list.push(*ord);
                }
            }
            exc_succs.push(list);
        }

        let mut maybe_undefined: Vec<Vec<u64>> = vec![vec![0u64; words]; block_count];

        // 逆后序（RPO）入队：无环图单趟收敛，避免按块号乱序导致的 O(B²) 级联重算。
        let mut work: VecDeque<usize> = VecDeque::new();
        let mut queued = vec![false; block_count];
        if let Some(entry_index) = ordinal_by_id.get(&method.entry_block_id).copied() {
            maybe_undefined[entry_index]
                .iter_mut()
                .for_each(|w| *w = u64::MAX);
            maybe_undefined[entry_index][words - 1] &= last_mask;
            work.push_back(entry_index);
            queued[entry_index] = true;
        }

        let mut outgoing = vec![0u64; words];
        while let Some(i) = work.pop_front() {
            queued[i] = false;
            let current = maybe_undefined[i].clone();
            if !normal_succs[i].is_empty() {
                let mask = &not_defs_in[i];
                for w in 0..words {
                    outgoing[w] = current[w] & mask[w];
                }
                for &target in &normal_succs[i] {
                    let mut grew = false;
                    for w in 0..words {
                        let next = maybe_undefined[target][w] | outgoing[w];
                        if next != maybe_undefined[target][w] {
                            maybe_undefined[target][w] = next;
                            grew = true;
                        }
                    }
                    if grew && !queued[target] {
                        queued[target] = true;
                        work.push_back(target);
                    }
                }
            }

            if !exc_succs[i].is_empty() {
                for &target in &exc_succs[i] {
                    let mut grew = false;
                    for w in 0..words {
                        let next = maybe_undefined[target][w] | current[w];
                        if next != maybe_undefined[target][w] {
                            maybe_undefined[target][w] = next;
                            grew = true;
                        }
                    }
                    if grew && !queued[target] {
                        queued[target] = true;
                        work.push_back(target);
                    }
                }
            }
        }

        // 仅检查每块的上暴露读：若对应位在块入口 maybeUndefined 为 1，则该局部未覆盖。
        for (i, block) in method.blocks.iter().enumerate() {
            let Some(exposed) = block_exposed.get(&block.id) else {
                continue;
            };
            let state = &maybe_undefined[i];
            for id in exposed {
                if let Some(bit) = defined.get(id)
                    && (state[bit >> 6] & (1u64 << (bit & 63))) != 0
                {
                    result.insert(*id);
                }
            }
        }

        result
    }

    /// 语句里读到的表达式：赋值的目标是局部时只看右边。
    fn uses(statement: &SemanticStatement) -> Vec<Arc<SemanticExpression>> {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value }
                if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
            {
                vec![value.clone()]
            }
            _ => SemanticExpressionWalk::roots(statement),
        }
    }

    fn successors(block: &SemanticBlock) -> Vec<(i32, bool)> {
        let mut result = Vec::new();
        match block.statements.last() {
            Some(statement) => match &statement.kind {
                SemanticStatementKind::Branch { target_block } => {
                    result.push((*target_block, false));
                }
                SemanticStatementKind::ConditionalBranch {
                    true_block,
                    false_block,
                    ..
                } => {
                    result.push((*true_block, false));
                    result.push((*false_block, false));
                }
                _ => {}
            },
            None => {}
        }
        for target in block.exception_successors.iter() {
            result.push((*target, true));
        }
        result
    }
}
