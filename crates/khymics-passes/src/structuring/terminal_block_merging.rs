//! Port of `Khymics.Decompiler/Structuring/TerminalBlockMerging.cs` (65 lines):
//! 语句一模一样、都以 return / throw 收尾的块并成一块。
//!
//! NOTE(port): C# `Apply` 以引用取参、未改动时返回原对象；此处取 `&SemanticMethod`、
//! 未改动时返回克隆。`groups` 的插入序以 IndexMap 承接（C# Dictionary 的插入序）。

use std::collections::{HashMap, HashSet};

use indexmap::IndexMap;
use khymics_core::ir::{SemanticBlock, SemanticMethod, SemanticStatementKind};

use super::control_flow_graph::ControlFlowGraph;
use super::flow_equivalence::StructuralEquality;
use super::forwarding_block_elimination::ForwardingBlockElimination;
use super::structured_ast::StructuredStatement;
use super::structured_dump::StructuredDump;
use super::structured_statement_factory::StructuredStatementFactory;

/// C# `TerminalBlockMerging`（internal static）。
pub struct TerminalBlockMerging;

impl TerminalBlockMerging {
    /// C# `Apply`。
    pub fn apply(method: &SemanticMethod, graph: &ControlFlowGraph) -> SemanticMethod {
        let pinned = ForwardingBlockElimination::pinned_blocks(method, graph);
        // 落地点不并：正常路接进落地点，它就不再只是处理器，try 收不回来（两句一样的 throw 并到 catch 上）。
        let mut landing_pads: HashSet<i32> = HashSet::new();
        for block in method.blocks.iter() {
            landing_pads.extend(block.exception_successors.iter().copied());
        }

        let mut groups: IndexMap<String, Vec<SemanticBlock>> = IndexMap::new();
        for block in method.blocks.iter() {
            if matches!(
                block.statements.last().map(|statement| &statement.kind),
                Some(SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. })
            ) && !landing_pads.contains(&block.id)
            {
                let key = StructuredDump::key(&StructuredStatementFactory::block(
                    block
                        .statements
                        .iter()
                        .map(|statement| StructuredStatement::Semantic {
                            statement: statement.clone(),
                            evidence: statement.evidence.clone(),
                        }),
                ));
                groups.entry(key).or_default().push(block.clone());
            }
        }

        let mut merged: HashMap<i32, i32> = HashMap::new();
        for group in groups.values() {
            if group.len() <= 1 {
                continue;
            }
            let mut remaining: Vec<SemanticBlock> = group.to_vec();
            // pinned 在前，其次按 Id（C# OrderBy(pinned ? 0 : 1).ThenBy(Id)）。
            remaining.sort_by(|left, right| {
                let left_rank = if pinned.contains(&left.id) { 0 } else { 1 };
                let right_rank = if pinned.contains(&right.id) { 0 } else { 1 };
                left_rank.cmp(&right_rank).then(left.id.cmp(&right.id))
            });
            while remaining.len() > 1 {
                let kept = remaining.remove(0);
                let mut index = 0;
                while index < remaining.len() {
                    let other = &remaining[index];
                    if !pinned.contains(&other.id) && Self::same_block(&kept, other) {
                        merged.insert(other.id, kept.id);
                        remaining.remove(index);
                    } else {
                        index += 1;
                    }
                }
            }
        }

        if merged.is_empty() {
            method.clone()
        } else {
            ForwardingBlockElimination::redirect(method, &merged)
        }
    }

    /// C# `SameBlock`。
    fn same_block(left: &SemanticBlock, right: &SemanticBlock) -> bool {
        if left.statements.len() != right.statements.len() {
            return false;
        }
        let left_set: HashSet<i32> = left.exception_successors.iter().copied().collect();
        let right_set: HashSet<i32> = right.exception_successors.iter().copied().collect();
        if left_set != right_set {
            return false;
        }
        left.statements
            .iter()
            .zip(right.statements.iter())
            .all(|(a, b)| StructuralEquality::equal_statement(a, b))
    }
}
