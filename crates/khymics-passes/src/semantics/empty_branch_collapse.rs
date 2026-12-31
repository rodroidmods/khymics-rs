//! Port of `Khymics.Decompiler/Semantics/EmptyBranchCollapse.cs`.
//!
//! 只含一条 `goto` 的空块是 lowering / 搜索钻石留下的跳板。
//! 直线方法（`PopLast`、`SerializableClone`）若带着二三十个空块
//! 进结构化，会被收成 Dispatcher。把跳转压到真正有语句的块上，
//! 和 Unity / metadata 版本无关。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind,
};
use khymics_frontend::disasm::arm64_jump_table_resolver::JumpTableRegistry;

use super::straight_line_merge::keep_reachable;

pub struct EmptyBranchCollapse;

impl EmptyBranchCollapse {
    /// 方法自己的 `br`（间接分支语句证据上的指令地址）。
    fn own_branch_addresses(method: &SemanticMethod) -> HashSet<u64> {
        let mut addresses = HashSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if matches!(statement.kind, SemanticStatementKind::IndirectBranch { .. }) {
                    for item in statement.evidence.items() {
                        if let Some(address) = item.address_start {
                            addresses.insert(address);
                        }
                    }
                }
            }
        }
        addresses
    }

    pub fn apply(
        method: SemanticMethod,
        jump_tables: Option<&JumpTableRegistry>,
    ) -> SemanticMethod {
        let mut empty: HashMap<i32, i32> = HashMap::new();
        for block in &method.blocks {
            if let Some(target) = Self::is_empty_branch(block) {
                if target != block.id {
                    empty.insert(block.id, target);
                }
            }
        }

        let has_same_target_conditional = method.blocks.iter().any(|block| {
            matches!(
                block.statements.last().map(|statement| &statement.kind),
                Some(SemanticStatementKind::ConditionalBranch {
                    true_block,
                    false_block,
                    ..
                }) if true_block == false_block
            )
        });
        if empty.is_empty() && !has_same_target_conditional {
            return method;
        }

        let compressed: HashMap<i32, i32> = empty
            .keys()
            .map(|&id| (id, Self::compress(id, &empty)))
            .collect();

        if let Some(registry) = jump_tables {
            registry.remap_blocks(&compressed, &Self::own_branch_addresses(&method));
        }

        let entry = compressed
            .get(&method.entry_block_id)
            .copied()
            .unwrap_or(method.entry_block_id);
        let mut result_blocks: Vec<SemanticBlock> = Vec::new();
        for block in &method.blocks {
            if empty.contains_key(&block.id) {
                continue;
            }
            result_blocks.push(Self::remap(block, &compressed));
        }
        if result_blocks.is_empty() {
            return method;
        }

        let mut result = method.clone();
        result.entry_block_id = entry;
        result.blocks = result_blocks;
        result
    }

    fn remap(block: &SemanticBlock, compressed: &HashMap<i32, i32>) -> SemanticBlock {
        let mapped = Self::map_exception_successors(&block.exception_successors, compressed);
        let mut changed = mapped[..] != block.exception_successors[..];
        let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
        for statement in block.statements.iter() {
            let next = match &statement.kind {
                SemanticStatementKind::Branch { target_block }
                    if compressed
                        .get(target_block)
                        .is_some_and(|target| target != target_block) =>
                {
                    SemanticStatement {
                        kind: SemanticStatementKind::Branch {
                            target_block: compressed[target_block],
                        },
                        evidence: statement.evidence.clone(),
                    }
                }
                SemanticStatementKind::ConditionalBranch { .. } => {
                    Self::map_conditional(statement, compressed)
                }
                _ => statement.clone(),
            };
            changed |= next != *statement;
            statements.push(next);
        }

        if changed {
            SemanticBlock {
                id: block.id,
                statements: Arc::from(statements),
                exception_successors: mapped,
            }
        } else {
            block.clone()
        }
    }

    fn map_conditional(
        statement: &SemanticStatement,
        compressed: &HashMap<i32, i32>,
    ) -> SemanticStatement {
        let SemanticStatementKind::ConditionalBranch {
            condition,
            true_block,
            false_block,
        } = &statement.kind
        else {
            return statement.clone();
        };
        let new_true = compressed.get(true_block).copied().unwrap_or(*true_block);
        let new_false = compressed.get(false_block).copied().unwrap_or(*false_block);
        // 两路落到同一块、条件又没有效果：这次分支什么也不决定，就是一次跳转。
        if new_true == new_false && Self::is_inert(condition) {
            return SemanticStatement {
                kind: SemanticStatementKind::Branch {
                    target_block: new_true,
                },
                evidence: statement.evidence.clone(),
            };
        }

        if new_true == *true_block && new_false == *false_block {
            statement.clone()
        } else {
            SemanticStatement {
                kind: SemanticStatementKind::ConditionalBranch {
                    condition: condition.clone(),
                    true_block: new_true,
                    false_block: new_false,
                },
                evidence: statement.evidence.clone(),
            }
        }
    }

    /// 求值没有效果、也不会出错的条件：常量、局部、形参的运算，以及从运行时结构上读（基址是本方法的 MethodInfo 或 metadata usage：
    /// 运行时自己的数据结构，指针恒有效）。读用户对象 / 数组的不算——那可能是一次判空。
    fn is_inert(condition: &Arc<SemanticExpression>) -> bool {
        SemanticExpressionWalk::all(Some(condition))
            .iter()
            .all(|node| match &node.kind {
                SemanticExpressionKind::Constant { .. }
                | SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Unary { .. }
                | SemanticExpressionKind::Binary { .. } => true,
                SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if name.as_ref() == "runtime.methodinfo" =>
                {
                    true
                }
                SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if name.starts_with("metadata.") =>
                {
                    true
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(name.as_ref(), "load.unknown" | "load.compound") => arguments
                    .first()
                    .is_some_and(|address| match &address.kind {
                        SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                            name.as_ref() == "runtime.methodinfo" || name.starts_with("metadata.")
                        }
                        _ => false,
                    }),
                _ => false,
            })
    }

    fn map_exception_successors(
        successors: &Arc<[i32]>,
        compressed: &HashMap<i32, i32>,
    ) -> Arc<[i32]> {
        if successors.is_empty() {
            return successors.clone();
        }
        let mut changed = false;
        let mut builder: Vec<i32> = Vec::with_capacity(successors.len());
        for &successor in successors.iter() {
            let mapped = compressed.get(&successor).copied().unwrap_or(successor);
            changed |= mapped != successor;
            builder.push(mapped);
        }
        if changed {
            Arc::from(builder)
        } else {
            successors.clone()
        }
    }

    fn is_empty_branch(block: &SemanticBlock) -> Option<i32> {
        if !block.exception_successors.is_empty() || block.statements.len() != 1 {
            return None;
        }
        match &block.statements[0].kind {
            SemanticStatementKind::Branch { target_block } => Some(*target_block),
            _ => None,
        }
    }

    fn compress(id: i32, empty: &HashMap<i32, i32>) -> i32 {
        let mut seen: HashSet<i32> = HashSet::new();
        let mut current = id;
        while let Some(&next) = empty.get(&current) {
            if !seen.insert(current) {
                break;
            }
            current = next;
        }
        current
    }

    /// 两条边只经空块（只有一条 goto）就汇到同一个块的条件分支，改成直接跳过去。
    /// 穿过的空块上的异常后继必须包含在分支块或汇合块的异常后继里，避免缩短 try 区间边界。
    pub fn fold_trivial_branches(method: SemanticMethod) -> (SemanticMethod, i32) {
        let blocks: HashMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();
        for block in &method.blocks {
            let Some(last) = block.statements.last() else {
                continue;
            };
            let SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } = &last.kind
            else {
                continue;
            };
            if Self::any_observable(condition) {
                continue;
            }

            let mut handlers: HashSet<i32> = HashSet::new();
            let left = Self::follow_empty(*true_block, &blocks, &mut handlers);
            let right = Self::follow_empty(*false_block, &blocks, &mut handlers);
            let mut allowed: HashSet<i32> = block.exception_successors.iter().copied().collect();
            if let Some(join) = blocks.get(&left) {
                allowed.extend(join.exception_successors.iter().copied());
            }
            if left != right || !handlers.is_subset(&allowed) {
                continue;
            }

            let mut statements = block.statements.to_vec();
            let last_index = statements.len() - 1;
            statements[last_index] = SemanticStatement {
                kind: SemanticStatementKind::Branch { target_block: left },
                evidence: last.evidence.clone(),
            };
            rewritten.insert(
                block.id,
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(statements),
                    exception_successors: block.exception_successors.clone(),
                },
            );
        }

        if rewritten.is_empty() {
            (method.clone(), 0)
        } else {
            let count = rewritten.len() as i32;
            (keep_reachable(&method, &rewritten), count)
        }
    }

    fn follow_empty(
        start: i32,
        blocks: &HashMap<i32, SemanticBlock>,
        handlers: &mut HashSet<i32>,
    ) -> i32 {
        let mut current = start;
        for _ in 0..16 {
            let Some(block) = blocks.get(&current) else {
                return current;
            };
            if block.statements.len() != 1 {
                return current;
            }
            let SemanticStatementKind::Branch { target_block } = &block.statements[0].kind else {
                return current;
            };
            handlers.extend(block.exception_successors.iter().copied());
            current = *target_block;
        }
        current
    }

    /// 转发到已移植的 `EvaluationEffects.AnyObservable`（签名一致）。
    fn any_observable(expression: &Arc<SemanticExpression>) -> bool {
        super::evaluation_effects::EvaluationEffects::any_observable(expression)
    }
}
