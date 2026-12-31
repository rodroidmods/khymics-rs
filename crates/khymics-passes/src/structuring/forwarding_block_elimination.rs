//! Port of `Khymics.Decompiler/Structuring/ForwardingBlockElimination.cs` (119 lines):
//! 只剩一句 `goto` 的块在归约之前连上。
//!
//! NOTE(port): C# `Apply`/`Redirect`/`PinnedBlocks` 均以引用取 `SemanticMethod`、
//! 未改动时返回原对象（引用相等判改动）；此处按本仓既有口径取 `&SemanticMethod`、
//! 未改动时返回克隆。`CopyMetadataFrom(method)` 默认不拷诊断，随后手动拷诊断，与 C# 逐字同序。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{SemanticBlock, SemanticMethod, SemanticStatementKind};

use super::control_flow_graph::ControlFlowGraph;

/// C# `ForwardingBlockElimination`（internal static）。
pub struct ForwardingBlockElimination;

impl ForwardingBlockElimination {
    /// C# `Apply`。
    pub fn apply(method: &SemanticMethod, graph: &ControlFlowGraph) -> SemanticMethod {
        let pinned = Self::pinned_blocks(method, graph);
        let mut forwards: HashMap<i32, i32> = HashMap::new();
        for block in method.blocks.iter() {
            if block.statements.len() == 1
                && let SemanticStatementKind::Branch { target_block } = &block.statements[0].kind
                && *target_block != block.id
                && block.exception_successors.is_empty()
                && !pinned.contains(&block.id)
            {
                forwards.insert(block.id, *target_block);
            }
        }

        if forwards.is_empty() {
            method.clone()
        } else {
            Self::redirect(method, &forwards)
        }
    }

    /// C# `PinnedBlocks`：块号别处还记着的块——入口、落地点（异常边指向它）、
    /// 跳转表和间接跳转的目标。
    pub fn pinned_blocks(method: &SemanticMethod, graph: &ControlFlowGraph) -> HashSet<i32> {
        let mut pinned: HashSet<i32> = HashSet::new();
        pinned.insert(method.entry_block_id);
        for block in method.blocks.iter() {
            if !block.exception_successors.is_empty() {
                pinned.extend(block.exception_successors.iter().copied());
            }

            if matches!(
                block.statements.last().map(|statement| &statement.kind),
                Some(SemanticStatementKind::IndirectBranch { .. })
            ) && let Some(node) = graph.node(block.id)
            {
                pinned.extend(node.successors().iter().map(|edge| edge.target));
            }
        }

        for node in graph.nodes().values() {
            if let Some(selection) = &node.switch {
                pinned.insert(selection.default_block);
                pinned.extend(selection.cases.iter().map(|item| item.target_block));
            }
        }

        pinned
    }

    /// C# `Redirect`：去掉 `forwards` 里的块，指向它们的跳转改成指向对应的块（可以连着转）。
    pub fn redirect(method: &SemanticMethod, forwards: &HashMap<i32, i32>) -> SemanticMethod {
        fn resolve(forwards: &HashMap<i32, i32>, mut target: i32) -> i32 {
            let mut seen: HashSet<i32> = HashSet::new();
            while let Some(next) = forwards.get(&target).copied()
                && seen.insert(target)
            {
                target = next;
            }
            target
        }

        let mut result = SemanticMethod::new(
            method.method.clone(),
            method.is_static,
            method.return_type.clone(),
            method.parameters.clone(),
        );
        result.entry_block_id = method.entry_block_id;
        result.copy_metadata_from(method, false);
        for block in method.blocks.iter() {
            if forwards.contains_key(&block.id) {
                continue;
            }

            let mut statements: Vec<khymics_core::ir::SemanticStatement> =
                block.statements.iter().cloned().collect();
            let mut changed = false;
            if let Some(last) = statements.last().cloned() {
                let rewritten = match &last.kind {
                    SemanticStatementKind::Branch { target_block }
                        if resolve(forwards, *target_block) != *target_block =>
                    {
                        Some(khymics_core::ir::SemanticStatement {
                            kind: SemanticStatementKind::Branch {
                                target_block: resolve(forwards, *target_block),
                            },
                            evidence: last.evidence.clone(),
                        })
                    }
                    SemanticStatementKind::ConditionalBranch {
                        condition,
                        true_block,
                        false_block,
                    } if resolve(forwards, *true_block) != *true_block
                        || resolve(forwards, *false_block) != *false_block =>
                    {
                        Some(khymics_core::ir::SemanticStatement {
                            kind: SemanticStatementKind::ConditionalBranch {
                                condition: condition.clone(),
                                true_block: resolve(forwards, *true_block),
                                false_block: resolve(forwards, *false_block),
                            },
                            evidence: last.evidence.clone(),
                        })
                    }
                    _ => None,
                };
                if let Some(rewritten) = rewritten {
                    let last_index = statements.len() - 1;
                    statements[last_index] = rewritten;
                    changed = true;
                }
            }

            if changed {
                result.add_block(SemanticBlock::with_exception_successors(
                    block.id,
                    Arc::from(statements),
                    block.exception_successors.clone(),
                ));
            } else {
                result.add_block(block.clone());
            }
        }

        result.diagnostics.extend_from(&method.diagnostics);

        result
    }
}
