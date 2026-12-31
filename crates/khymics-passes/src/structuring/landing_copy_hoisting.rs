//! Port of `Khymics.Decompiler/Structuring/LandingCopyHoisting.cs` (127 lines):
//! 落地点入口上的 φ 拷贝提回 try 之前。<c>T r = null; try { … r = F(); … } catch { … } return r;</c> 里 r 的初值在调用抛出那条边上才物化：
//! clang 给每条抛出边各开一个跳板块（<c>r = 0; goto 处理器</c>），同一个 try 的几次调用落到不同的跳板，折不成一个处理器，try 收不回来（sa AudioManager.CreateAudioClipFromSfx）。
//! 跳板里只有「局部 = 常数」、只从异常边进来时，把这些赋值提到抛出块的开头：抛出时局部已经是这个值，跳板变空；
//! 正常路上要求这个值读不到（从抛出块往下，读之前一定被改写，沿途抛出后也一样），那句赋值只是源码里的初值。
//!
//! NOTE(port): C# `Apply` 以引用取 `SemanticMethod`、未改动时返回原对象（引用相等判改动）；
//! 此处按本仓既有口径（`forwarding_block_elimination` 同形）取 `&SemanticMethod`、未改动时返回克隆。
//! `CopyMetadataFrom(method)` 默认不拷诊断，随后手动拷诊断，与 C# 逐字同序（本文件尾）。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    SemanticBlock, SemanticExpressionKind, SemanticExpressionWalk, SemanticMethod,
    SemanticStatement, SemanticStatementKind,
};

use crate::semantics::semantic_reachability::SemanticReachability;

use super::control_flow_graph::{ControlFlowGraph, StructuredEdgeKind};

/// C# `LandingCopyHoisting`（internal static）。
pub struct LandingCopyHoisting;

impl LandingCopyHoisting {
    /// C# `Apply`。
    pub fn apply(method: &SemanticMethod, graph: &ControlFlowGraph) -> SemanticMethod {
        let blocks: HashMap<i32, &SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block))
            .collect();
        let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();

        for block in method.blocks.iter() {
            // 末句是 Branch、至少两句、无异常后继、且前驱全是异常边。
            let Some(hop) = block.statements.last() else {
                continue;
            };
            let SemanticStatementKind::Branch { target_block } = &hop.kind else {
                continue;
            };
            let hop_target = *target_block;
            if block.statements.len() < 2 || !block.exception_successors.is_empty() {
                continue;
            }
            let Some(node) = graph.node(block.id) else {
                continue;
            };
            let predecessors = node.predecessors();
            if predecessors.is_empty()
                || predecessors
                    .iter()
                    .any(|edge| edge.kind != StructuredEdgeKind::Exception)
            {
                continue;
            }

            // 跳到的得是几份跳板共用的处理器。只有一条路进去：这几句就是 catch 体的开头（`catch { x = 1; … }`）；还有别的路直落进去（正常路的汇合点、别的 catch 体的中段）：
            // 这几句是这条路自己的活，提走之后 catch 什么也不剩。
            if graph
                .reachable()
                .contains(&forwarded_target(&blocks, hop_target))
            {
                continue;
            }
            let Some(handler) = graph.node(hop_target) else {
                continue;
            };
            if handler.predecessors().len() < 2
                || !handler.predecessors().iter().all(|edge| {
                    edge.kind == StructuredEdgeKind::Exception
                        || is_trampoline(edge.source, &blocks, graph)
                })
            {
                continue;
            }

            let copies: Vec<SemanticStatement> =
                block.statements[..block.statements.len() - 1].to_vec();
            if !copies.iter().all(|statement| {
                matches!(
                    &statement.kind,
                    SemanticStatementKind::Assign { target, value }
                        if matches!(&target.kind, SemanticExpressionKind::Local { .. })
                            && matches!(&value.kind, SemanticExpressionKind::Constant { .. })
                )
            }) {
                continue;
            }

            // 前驱块（去重保序）与被赋常量的局部编号。
            let mut sources: Vec<i32> = Vec::new();
            for edge in predecessors {
                if !sources.contains(&edge.source) {
                    sources.push(edge.source);
                }
            }
            let locals: Vec<i32> = copies
                .iter()
                .map(|statement| match &statement.kind {
                    SemanticStatementKind::Assign { target, .. } => match &target.kind {
                        SemanticExpressionKind::Local { id, .. } => *id,
                        _ => unreachable!("checked above"),
                    },
                    _ => unreachable!("checked above"),
                })
                .collect();
            if !sources.iter().all(|source| {
                locals
                    .iter()
                    .all(|local| !read_before_write(&blocks, *source, *local, block.id))
            }) {
                continue;
            }

            for source in &sources {
                // 抛出块只从一块直落进来：放在那一块末尾，这样它落在 try 之前（抛出块多半就是 try 的第一块）。
                let placed_above = graph
                    .nodes()
                    .get(source)
                    .is_some_and(|thrower| {
                        thrower.predecessors().len() == 1
                            && thrower.predecessors()[0].kind == StructuredEdgeKind::Direct
                    })
                    .then(|| graph.nodes()[source].predecessors()[0].source)
                    .filter(|only| blocks.contains_key(only))
                    .is_some_and(|only| {
                        let above = rewritten
                            .get(&only)
                            .cloned()
                            .unwrap_or_else(|| blocks[&only].clone());
                        if matches!(
                            above.statements.last().map(|last| &last.kind),
                            Some(SemanticStatementKind::Branch { .. })
                        ) {
                            let mut statements: Vec<SemanticStatement> =
                                above.statements[..above.statements.len() - 1].to_vec();
                            statements.extend(copies.iter().cloned());
                            statements.push(above.statements[above.statements.len() - 1].clone());
                            rewritten.insert(
                                only,
                                SemanticBlock::with_exception_successors(
                                    above.id,
                                    Arc::from(statements),
                                    above.exception_successors.clone(),
                                ),
                            );
                            true
                        } else {
                            false
                        }
                    });
                if placed_above {
                    continue;
                }

                let start = rewritten
                    .get(source)
                    .cloned()
                    .unwrap_or_else(|| blocks[source].clone());
                let mut statements: Vec<SemanticStatement> = copies.clone();
                statements.extend(start.statements.iter().cloned());
                rewritten.insert(
                    *source,
                    SemanticBlock::with_exception_successors(
                        start.id,
                        Arc::from(statements),
                        start.exception_successors.clone(),
                    ),
                );
            }

            rewritten.insert(
                block.id,
                SemanticBlock::with_exception_successors(
                    block.id,
                    Arc::from(vec![hop.clone()]),
                    block.exception_successors.clone(),
                ),
            );
        }

        if rewritten.is_empty() {
            return method.clone();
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
            result.add_block(
                rewritten
                    .get(&block.id)
                    .cloned()
                    .unwrap_or_else(|| block.clone()),
            );
        }

        result.diagnostics.extend_from(&method.diagnostics);

        result
    }
}

/// <summary>只从异常边进来、只给局部赋常量就走的块。</summary>
fn is_trampoline(id: i32, blocks: &HashMap<i32, &SemanticBlock>, graph: &ControlFlowGraph) -> bool {
    let Some(block) = blocks.get(&id) else {
        return false;
    };
    if !block.exception_successors.is_empty() {
        return false;
    }
    let Some((last, copies)) = block.statements.split_last() else {
        return false;
    };
    if !matches!(last.kind, SemanticStatementKind::Branch { .. }) {
        return false;
    }
    if !copies.iter().all(|statement| {
        matches!(
            &statement.kind,
            SemanticStatementKind::Assign { target, value }
                if matches!(&target.kind, SemanticExpressionKind::Local { .. })
                    && matches!(&value.kind, SemanticExpressionKind::Constant { .. })
        )
    }) {
        return false;
    }
    let Some(node) = graph.node(id) else {
        return false;
    };
    node.predecessors()
        .iter()
        .all(|edge| edge.kind == StructuredEdgeKind::Exception)
}

/// <summary>沿只有一句跳转的块走到底。</summary>
fn forwarded_target(blocks: &HashMap<i32, &SemanticBlock>, start: i32) -> i32 {
    let mut current = start;
    let mut seen: HashSet<i32> = HashSet::new();
    while seen.insert(current)
        && let Some(block) = blocks.get(&current)
        && block.exception_successors.is_empty()
        && block.statements.len() == 1
        && let SemanticStatementKind::Branch { target_block } = &block.statements[0].kind
    {
        current = *target_block;
    }
    current
}

/// <summary>从 <paramref name="start"/> 块开头往下（跟正常边，也跟别的异常边），有没有一条路在改写之前读 <paramref name="local"/>。</summary>
fn read_before_write(
    blocks: &HashMap<i32, &SemanticBlock>,
    start: i32,
    local: i32,
    trampoline: i32,
) -> bool {
    let mut seen: HashSet<i32> = HashSet::new();
    let mut pending: Vec<i32> = vec![start];
    while let Some(current) = pending.pop() {
        if !seen.insert(current) {
            continue;
        }
        let Some(block) = blocks.get(&current) else {
            continue;
        };
        if current == trampoline {
            continue;
        }

        // 块里任何一句都可能抛：异常边算在块开头的状态上。
        for handler in block.exception_successors.iter() {
            pending.push(*handler);
        }

        let mut written = false;
        for statement in block.statements.iter() {
            let reads_value_only = match &statement.kind {
                SemanticStatementKind::Assign { target, value }
                    if matches!(&target.kind, SemanticExpressionKind::Local { .. }) =>
                {
                    Some(value.clone())
                }
                _ => None,
            };
            let read_hit = match &reads_value_only {
                Some(value) => SemanticExpressionWalk::all(Some(value))
                    .iter()
                    .any(|item| {
                        matches!(&item.kind, SemanticExpressionKind::Local { id, .. } if *id == local)
                    }),
                None => SemanticExpressionWalk::all_statement(statement)
                    .iter()
                    .any(|item| {
                        matches!(&item.kind, SemanticExpressionKind::Local { id, .. } if *id == local)
                    }),
            };
            if read_hit {
                return true;
            }

            if matches!(
                &statement.kind,
                SemanticStatementKind::Assign { target, .. }
                    if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local)
            ) {
                written = true;
                break;
            }
        }

        if written {
            continue;
        }

        for next in SemanticReachability::statement_successors(block) {
            pending.push(next);
        }
    }
    false
}
