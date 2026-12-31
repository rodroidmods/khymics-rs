//! Port of `Khymics.Decompiler/Structuring/NestedLoopHeaderMerging.cs` (142 lines):
//! LLVM 的 LoopSimplify 把一个多回边的循环拆成两层：φ 值没变的回边留在内层，变了的回边去一个新造的外层头，LICM 再把只依赖那些 φ 的不变量提到外层头上。
//! 源码 `foreach (e in c) { if ((a == null || b == null) && …) { … } }` 就成了
//! `L: f = a == null || b == null; do { if (!MoveNext) goto 出; … if (!f) continue; … } while (…); … goto L;`，内层多了一条穿透两层的出口，归约不了（sa EntranceExitMapObject.FindMatchingEnex）。
//! 外层头只做这种提取时，把提出去的式子放回读它的地方，外层头成了空跳板，两层自然合回一层。
//! 判据：外层头里只有给局部赋值 + 直跳内层头；局部全方法只赋这一次、只在内层循环里读；式子只读局部和常数（不碰内存、不调用），它读的局部在内层循环里没人写。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexSet;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionRewrite,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
};

use crate::semantics::semantic_flow::SemanticFlow;

use super::control_flow_analysis::ControlFlowAnalysis;
use super::control_flow_graph::ControlFlowGraph;

/// C# `NestedLoopHeaderMerging`（internal static）。
pub struct NestedLoopHeaderMerging;

impl NestedLoopHeaderMerging {
    pub fn apply(method: &SemanticMethod, graph: &ControlFlowGraph) -> SemanticMethod {
        let analysis = ControlFlowAnalysis::analyze(graph);
        if analysis.loops().len() < 2 {
            return method.clone();
        }

        let mut assignments: HashMap<i32, i32> = HashMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                *assignments.entry(*id).or_insert(0) += 1;
            }
        }

        let mut current = method.clone();
        let mut changed = false;
        let outers: Vec<(i32, IndexSet<i32>)> = analysis
            .loops()
            .values()
            .map(|outer_loop| (outer_loop.header, outer_loop.nodes.clone()))
            .collect();
        for (header, outer_nodes) in &outers {
            let Some(block) = current
                .blocks
                .iter()
                .find(|item| item.id == *header)
                .cloned()
            else {
                continue;
            };
            if !block.exception_successors.is_empty() || block.statements.len() < 2 {
                continue;
            }
            let hop = block.statements[block.statements.len() - 1].clone();
            let SemanticStatementKind::Branch {
                target_block: hop_target,
            } = hop.kind
            else {
                continue;
            };
            if hop_target == *header {
                continue;
            }
            let Some(inner) = analysis.loops().get(&hop_target) else {
                continue;
            };
            let inner_nodes = inner.nodes.clone();
            if !outer_nodes.is_superset(&inner_nodes) {
                continue;
            }
            if !block.statements[..block.statements.len() - 1]
                .iter()
                .all(|statement| {
                    matches!(
                        &statement.kind,
                        SemanticStatementKind::Assign { target, .. }
                            if matches!(target.kind, SemanticExpressionKind::Local { .. })
                    )
                })
            {
                continue;
            }

            let mut sunk: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
            let mut eligible = true;
            for assign in &block.statements[..block.statements.len() - 1] {
                let SemanticStatementKind::Assign { target, value } = &assign.kind else {
                    continue;
                };
                let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                    continue;
                };
                let id = *id;
                if assignments.get(&id).copied().unwrap_or(0) != 1
                    || !Self::is_register_expression(value)
                    || Self::written_in(&current, &inner_nodes, value)
                    || Self::read_outside(&current, &inner_nodes, block.id, id)
                {
                    eligible = false;
                    break;
                }

                sunk.insert(id, value.clone());
            }

            if !eligible {
                continue;
            }

            current = Self::substitute(&current, block.id, &hop, &sunk);
            changed = true;
        }

        if changed { current } else { method.clone() }
    }

    /// 只读局部、形参和常数的算术、比较与逻辑。
    fn is_register_expression(expression: &Arc<SemanticExpression>) -> bool {
        SemanticExpressionWalk::all(Some(expression))
            .iter()
            .all(|item| match &item.kind {
                SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Constant { .. }
                | SemanticExpressionKind::Binary { .. } => true,
                SemanticExpressionKind::Unary { operator, .. } => {
                    matches!(operator.as_ref(), "!" | "-" | "~")
                }
                _ => false,
            })
    }

    fn written_in(
        method: &SemanticMethod,
        nodes: &IndexSet<i32>,
        value: &Arc<SemanticExpression>,
    ) -> bool {
        let reads: HashSet<i32> = SemanticExpressionWalk::all(Some(value))
            .iter()
            .filter_map(|item| match &item.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            })
            .collect();
        method
            .blocks
            .iter()
            .filter(|block| nodes.contains(&block.id))
            .flat_map(|block| block.statements.iter())
            .any(|statement| {
                (matches!(
                    &statement.kind,
                    SemanticStatementKind::Assign { target, .. }
                        if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if reads.contains(id))
                )) || SemanticExpressionWalk::roots(statement)
                    .iter()
                    .flat_map(SemanticFlow::by_ref_locals)
                    .any(|id| reads.contains(&id))
            })
    }

    fn read_outside(
        method: &SemanticMethod,
        nodes: &IndexSet<i32>,
        defined_in: i32,
        id: i32,
    ) -> bool {
        method
            .blocks
            .iter()
            .filter(|block| !nodes.contains(&block.id))
            .flat_map(|block| {
                block
                    .statements
                    .iter()
                    .filter(move |statement| {
                        !(block.id == defined_in
                            && matches!(
                                &statement.kind,
                                SemanticStatementKind::Assign { target, .. }
                                    if matches!(&target.kind, SemanticExpressionKind::Local { id: target_id, .. } if *target_id == id)
                            ))
                    })
            })
            .any(|statement| {
                SemanticExpressionWalk::all_statement(statement)
                    .iter()
                    .any(|local| {
                        matches!(&local.kind, SemanticExpressionKind::Local { id: local_id, .. } if *local_id == id)
                    })
            })
    }

    fn substitute(
        method: &SemanticMethod,
        header: i32,
        hop: &SemanticStatement,
        sunk: &HashMap<i32, Arc<SemanticExpression>>,
    ) -> SemanticMethod {
        let mut result = SemanticMethod::new(
            method.method.clone(),
            method.is_static,
            method.return_type.clone(),
            method.parameters.clone(),
        );
        result.entry_block_id = method.entry_block_id;
        result.copy_metadata_from(method, false);
        for block in &method.blocks {
            if block.id == header {
                result.add_block(SemanticBlock {
                    id: block.id,
                    statements: Arc::from([hop.clone()]),
                    exception_successors: block.exception_successors.clone(),
                });
                continue;
            }

            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            let mut replaced = false;
            for index in 0..statements.len() {
                let original = statements[index].clone();
                let rewritten = SemanticExpressionRewrite::statement(
                    &original,
                    &|expression: Arc<SemanticExpression>| {
                        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                            && let Some(value) = sunk.get(id)
                        {
                            value.clone()
                        } else {
                            expression
                        }
                    },
                    false,
                );
                if rewritten != original {
                    statements[index] = rewritten;
                    replaced = true;
                }
            }

            if replaced {
                result.add_block(SemanticBlock {
                    id: block.id,
                    statements: Arc::from(statements),
                    exception_successors: block.exception_successors.clone(),
                });
            } else {
                result.add_block(block.clone());
            }
        }

        result.diagnostics.extend_from(&method.diagnostics);

        result
    }
}
