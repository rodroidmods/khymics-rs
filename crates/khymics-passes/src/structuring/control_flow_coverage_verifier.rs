//! Port of `Khymics.Decompiler/Structuring/ControlFlowCoverageVerifier.cs`
//! (110 lines): 边覆盖核对（源边 vs 已表达边）与归约记账跟踪器。

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexSet;

use super::control_flow_graph::{ControlFlowGraph, StructuredControlFlowEdge, StructuredEdgeKind};

/// C# `ControlFlowEdgeIdentity`（readonly record struct）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ControlFlowEdgeIdentity {
    pub source: i32,
    pub target: i32,
    pub kind: StructuredEdgeKind,
    pub case_index: Option<i32>,
}

impl ControlFlowEdgeIdentity {
    /// C# `From(edge)`。
    pub fn from_edge(edge: &StructuredControlFlowEdge) -> Self {
        Self {
            source: edge.source,
            target: edge.target,
            kind: edge.kind,
            case_index: edge.case_index,
        }
    }
}

/// C# `ControlFlowCoverageReport` 记录。
#[derive(Clone, Debug)]
pub struct ControlFlowCoverageReport {
    pub source_edges: Arc<[ControlFlowEdgeIdentity]>,
    pub covered_edges: Arc<[ControlFlowEdgeIdentity]>,
    pub missing_edges: Arc<[ControlFlowEdgeIdentity]>,
    pub extra_edges: Arc<[ControlFlowEdgeIdentity]>,
}

impl ControlFlowCoverageReport {
    /// C# `IsComplete`：无缺口、无多余。
    pub fn is_complete(&self) -> bool {
        self.missing_edges.is_empty() && self.extra_edges.is_empty()
    }
}

/// C# `ControlFlowCoverageVerifier`（static）。
pub struct ControlFlowCoverageVerifier;

impl ControlFlowCoverageVerifier {
    /// C# `Verify(graph, coveredEdges)`。
    pub fn verify(
        graph: &ControlFlowGraph,
        covered_edges: &[ControlFlowEdgeIdentity],
    ) -> ControlFlowCoverageReport {
        Self::verify_edges(graph.edges(), covered_edges)
    }

    /// C# `Verify(sourceEdges, coveredEdges)`：两侧各自去重排序后求差。
    pub fn verify_edges(
        source_edges: &[StructuredControlFlowEdge],
        covered_edges: &[ControlFlowEdgeIdentity],
    ) -> ControlFlowCoverageReport {
        let source = Self::order(
            source_edges
                .iter()
                .map(ControlFlowEdgeIdentity::from_edge)
                .collect(),
        );
        let covered = Self::order(covered_edges.to_vec());
        let source_set: HashSet<ControlFlowEdgeIdentity> = source.iter().copied().collect();
        let covered_set: HashSet<ControlFlowEdgeIdentity> = covered.iter().copied().collect();
        let missing: Vec<ControlFlowEdgeIdentity> = source
            .iter()
            .copied()
            .filter(|edge| !covered_set.contains(edge))
            .collect();
        let extra: Vec<ControlFlowEdgeIdentity> = covered
            .iter()
            .copied()
            .filter(|edge| !source_set.contains(edge))
            .collect();
        ControlFlowCoverageReport {
            source_edges: Arc::from(source),
            covered_edges: Arc::from(covered),
            missing_edges: Arc::from(missing),
            extra_edges: Arc::from(extra),
        }
    }

    fn order(edges: Vec<ControlFlowEdgeIdentity>) -> Vec<ControlFlowEdgeIdentity> {
        let mut seen: HashSet<ControlFlowEdgeIdentity> = HashSet::new();
        let mut distinct: Vec<ControlFlowEdgeIdentity> = Vec::new();
        for edge in edges {
            if seen.insert(edge) {
                distinct.push(edge);
            }
        }
        distinct.sort_by(|a, b| {
            a.source
                .cmp(&b.source)
                .then(a.target.cmp(&b.target))
                .then((a.kind as i32).cmp(&(b.kind as i32)))
                .then(a.case_index.unwrap_or(-1).cmp(&b.case_index.unwrap_or(-1)))
        });
        distinct
    }
}

/// C# `EdgeCoverageTracker`（internal sealed）：区域归约的边覆盖记账。
#[derive(Clone, Debug, Default)]
pub struct EdgeCoverageTracker {
    covered: IndexSet<ControlFlowEdgeIdentity>,
}

impl EdgeCoverageTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// C# `Cover(edge)`。
    pub fn cover(&mut self, edge: &StructuredControlFlowEdge) {
        self.covered
            .insert(ControlFlowEdgeIdentity::from_edge(edge));
    }

    /// C# `Cover(edges)`：按后继集合批量记账。异常边被排除在外：它只有在真的
    /// 发出 try/catch 时才算表达。
    pub fn cover_many(&mut self, edges: &[StructuredControlFlowEdge]) {
        for edge in edges {
            if edge.kind != StructuredEdgeKind::Exception {
                self.cover(edge);
            }
        }
    }

    /// C# `Covered`。
    pub fn covered(&self) -> &IndexSet<ControlFlowEdgeIdentity> {
        &self.covered
    }

    /// C# `Clear()`。
    pub fn clear(&mut self) {
        self.covered.clear();
    }

    /// C# `Snapshot()`。
    pub fn snapshot(&self) -> Vec<ControlFlowEdgeIdentity> {
        self.covered.iter().copied().collect()
    }

    /// C# `Restore(snapshot)`。
    pub fn restore(&mut self, snapshot: &[ControlFlowEdgeIdentity]) {
        self.covered.clear();
        for edge in snapshot {
            self.covered.insert(*edge);
        }
    }

    /// C# `Verify(graph)`。
    pub fn verify(&self, graph: &ControlFlowGraph) -> ControlFlowCoverageReport {
        let covered: Vec<ControlFlowEdgeIdentity> = self.covered.iter().copied().collect();
        ControlFlowCoverageVerifier::verify(graph, &covered)
    }

    /// C# `VerifyReachable(graph)`：验证集按「含异常边的可达集」取——区域归约
    /// 会把受保护块收成 try/catch，那条异常边是真的表达出来了，得算进来。
    pub fn verify_reachable(&self, graph: &ControlFlowGraph) -> ControlFlowCoverageReport {
        let covered: Vec<ControlFlowEdgeIdentity> = self.covered.iter().copied().collect();
        let source_edges: Vec<StructuredControlFlowEdge> = graph
            .edges()
            .iter()
            .filter(|edge| {
                graph.reachable_with_exceptions().contains(&edge.source)
                    && graph.reachable_with_exceptions().contains(&edge.target)
            })
            .cloned()
            .collect();
        ControlFlowCoverageVerifier::verify_edges(&source_edges, &covered)
    }
}
