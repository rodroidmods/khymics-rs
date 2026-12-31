//! Port of `Khymics.Decompiler/Structuring/SeseRegion.cs` (135 lines):
//! 单入口单出口区域（SESE）求解。
//!
//! 一个区域 `(entry, exit)` 成立的条件：
//! 1. 成员是「被 `entry` 支配、且被 `exit` 后支配」的块（`exit` 自己不算），
//!    实现上取「从 entry 沿正常边走得到、且不穿过 exit」的块；
//! 2. 除 `entry` 外，成员的入边只能来自区域内；
//! 3. 成员的出边只能落在区域内或 `exit` 上（异常边指向豁免落地点除外）。

use std::collections::VecDeque;

use indexmap::IndexSet;

use super::control_flow_analysis::ControlFlowAnalysis;
use super::control_flow_graph::{ControlFlowGraph, StructuredEdgeKind};

/// C# `SeseRegion`（internal static）。
pub struct SeseRegion;

impl SeseRegion {
    /// 求 `(entry, exit)` 之间的 SESE 区域；不成立时返回 `None`。
    /// `allowed` 是当前归约区域（成员必须落在里面）；
    /// `exempt_exception_targets` 是允许被异常边指向的区域外块（try 的落地点与处理器）。
    pub fn try_find(
        graph: &ControlFlowGraph,
        analysis: &ControlFlowAnalysis,
        entry: i32,
        exit: i32,
        allowed: &IndexSet<i32>,
        exempt_exception_targets: Option<&IndexSet<i32>>,
    ) -> Option<IndexSet<i32>> {
        if entry == exit
            || !allowed.contains(&entry)
            || !graph.node(entry).is_some()
            || !graph.node(exit).is_some()
        {
            return None;
        }

        let members = Self::members(graph, analysis, entry, exit, allowed)?;
        if !members.contains(&entry) {
            return None;
        }

        let empty_exempt = IndexSet::new();
        let exempt = exempt_exception_targets.unwrap_or(&empty_exempt);
        for id in members.iter().copied() {
            let node = &graph.nodes()[&id];
            // 死块指进来的边不算跳进区域：它正常和异常两条路都到不了。
            let incoming: Vec<_> = node
                .predecessors()
                .iter()
                .filter(|edge| graph.reachable_with_exceptions().contains(&edge.source))
                .collect();
            if id != entry
                && (incoming.is_empty()
                    || !incoming.iter().all(|edge| members.contains(&edge.source)))
            {
                return None;
            }

            for edge in node.successors() {
                if members.contains(&edge.target) || edge.target == exit {
                    continue;
                }
                // 离开区域的异常边只能指向登记过的落地点/处理器。
                if edge.kind == StructuredEdgeKind::Exception && exempt.contains(&edge.target) {
                    continue;
                }
                return None;
            }
        }

        Some(members)
    }

    /// 被 `entry` 支配、且被 `exit` 后支配的块（`exit` 自己排除在外）。
    fn members(
        graph: &ControlFlowGraph,
        analysis: &ControlFlowAnalysis,
        entry: i32,
        exit: i32,
        allowed: &IndexSet<i32>,
    ) -> Option<IndexSet<i32>> {
        // exit 后支配 entry：区域里的正常路径最终都汇到 exit，它才是唯一出口。
        let entry_post_dominators = analysis.post_dominators().get(&entry)?;
        if !entry_post_dominators.contains(&exit) {
            return None;
        }

        // 成员取「从 entry 沿正常边走得到、且不穿过 exit」的块。不要求 entry
        // 支配 exit（try 段在 if 里时 return 块谁都不支配它）。
        let mut members: IndexSet<i32> = IndexSet::new();
        let mut pending: VecDeque<i32> = VecDeque::new();
        pending.push_back(entry);
        while let Some(current) = pending.pop_front() {
            if current == exit || !allowed.contains(&current) || !members.insert(current) {
                continue;
            }
            if let Some(node) = graph.node(current) {
                for edge in node.normal_successors() {
                    pending.push_back(edge.target);
                }
            }
        }

        if members.is_empty() {
            None
        } else {
            Some(members)
        }
    }
}
