//! Port of `Khymics.Decompiler/Structuring/ControlFlowGraph.cs` (454 lines):
//! 语义级控制流图（块 + 边 + switch 事实 + 诊断），区域归约的输入形状。
//!
//! NOTE(port): 与 Analysis 层的 `analysis::control_flow_graph::ControlFlowGraph`
//! （机器级、BlockId 键）是两个不同类型（C# 两处同名类在不同命名空间），
//! 此处镜像 Structuring 层那个语义级图。

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    SemanticBlock, SemanticExpressionKind, SemanticMethod, SemanticStatementKind,
};
use khymics_core::model::{DecompilerDiagnostic, DiagnosticSeverity};

use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{ISwitchStructureProvider, SwitchStructure};

/// C# `StructuredEdgeKind` 枚举。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StructuredEdgeKind {
    Direct,
    True,
    False,
    SwitchCase,
    SwitchDefault,
    /// 受保护区间抛出后到达落地点；由 LSDA 给出，不由终结符推导。
    Exception,
}

/// C# `StructuredControlFlowEdge` 记录。
#[derive(Clone, Debug, PartialEq)]
pub struct StructuredControlFlowEdge {
    pub source: i32,
    pub target: i32,
    pub kind: StructuredEdgeKind,
    pub case_index: Option<i32>,
    pub evidence: EvidenceSet,
}

/// C# `ControlFlowNode` 记录：一个语义块连同其 switch 事实与出入边。
#[derive(Clone, Debug)]
pub struct ControlFlowNode {
    pub block: SemanticBlock,
    pub switch: Option<SwitchStructure>,
    successors: Arc<[StructuredControlFlowEdge]>,
    predecessors: Arc<[StructuredControlFlowEdge]>,
    /// 归约只用普通控制流（异常边已在构造时滤掉，见文件头 C# 注释）。
    normal_successors: Arc<[StructuredControlFlowEdge]>,
}

impl ControlFlowNode {
    pub fn new(
        block: SemanticBlock,
        switch: Option<SwitchStructure>,
        successors: Arc<[StructuredControlFlowEdge]>,
        predecessors: Arc<[StructuredControlFlowEdge]>,
    ) -> Self {
        let normal_successors = Self::normal(&successors);
        Self {
            block,
            switch,
            successors,
            predecessors,
            normal_successors,
        }
    }

    /// C# `NormalSuccessors`：`Kind != Exception` 的后继。
    pub fn normal_successors(&self) -> &[StructuredControlFlowEdge] {
        &self.normal_successors
    }

    pub fn successors(&self) -> &[StructuredControlFlowEdge] {
        &self.successors
    }

    pub fn predecessors(&self) -> &[StructuredControlFlowEdge] {
        &self.predecessors
    }

    /// C# 记录 `with` + init 重算的等价面：换后继时同步重算 predecessors 由
    /// 调用方给出，normal_successors 在此处重算。
    pub fn with_edges(
        &self,
        successors: Arc<[StructuredControlFlowEdge]>,
        predecessors: Arc<[StructuredControlFlowEdge]>,
    ) -> Self {
        Self::new(
            self.block.clone(),
            self.switch.clone(),
            successors,
            predecessors,
        )
    }

    fn normal(edges: &[StructuredControlFlowEdge]) -> Arc<[StructuredControlFlowEdge]> {
        Arc::from(
            edges
                .iter()
                .filter(|edge| edge.kind != StructuredEdgeKind::Exception)
                .cloned()
                .collect::<Vec<_>>(),
        )
    }
}

/// C# `ControlFlowGraph` 类（语义级）。
#[derive(Clone, Debug)]
pub struct ControlFlowGraph {
    entry_block: i32,
    nodes: IndexMap<i32, ControlFlowNode>,
    /// 块号 → `nodes` 里的稠密下标（`u32::MAX` 表示没有这块）。块号是小整数，
    /// 直接按号索引省掉每次查节点的哈希。
    index_by_id: Vec<u32>,
    edges: Arc<[StructuredControlFlowEdge]>,
    reachable: IndexSet<i32>,
    /// 沿 LSDA 异常边也算上的可达集（决定哪些块必须出现在输出里）。
    reachable_with_exceptions: IndexSet<i32>,
    diagnostics: Arc<[DecompilerDiagnostic]>,
    /// 被移出归约图、改由显式 goto 承载的边。
    cut_edges: Arc<[StructuredControlFlowEdge]>,
}

impl ControlFlowGraph {
    pub fn entry_block(&self) -> i32 {
        self.entry_block
    }

    pub fn nodes(&self) -> &IndexMap<i32, ControlFlowNode> {
        &self.nodes
    }

    /// 按块号取节点：经稠密下标表直接索引，不查哈希。
    pub fn node(&self, id: i32) -> Option<&ControlFlowNode> {
        let index = *self.index_by_id.get(id as usize)?;
        if index == u32::MAX {
            return None;
        }
        self.nodes.get_index(index as usize).map(|(_, node)| node)
    }

    /// 按块号取 `nodes` 里的稠密下标。
    pub fn node_index(&self, id: i32) -> Option<usize> {
        let index = *self.index_by_id.get(id as usize)?;
        (index != u32::MAX).then_some(index as usize)
    }

    fn index_nodes(nodes: &IndexMap<i32, ControlFlowNode>) -> Vec<u32> {
        let mut index_by_id: Vec<u32> = Vec::new();
        for (index, id) in nodes.keys().enumerate() {
            if *id < 0 {
                continue;
            }
            let slot = *id as usize;
            if slot >= index_by_id.len() {
                index_by_id.resize(slot + 1, u32::MAX);
            }
            index_by_id[slot] = index as u32;
        }
        index_by_id
    }

    pub fn edges(&self) -> &[StructuredControlFlowEdge] {
        &self.edges
    }

    pub fn reachable(&self) -> &IndexSet<i32> {
        &self.reachable
    }

    pub fn reachable_with_exceptions(&self) -> &IndexSet<i32> {
        &self.reachable_with_exceptions
    }

    pub fn diagnostics(&self) -> &[DecompilerDiagnostic] {
        &self.diagnostics
    }

    pub fn cut_edges(&self) -> &[StructuredControlFlowEdge] {
        &self.cut_edges
    }

    /// C# `IsValid`：无 Error 级诊断。
    pub fn is_valid(&self) -> bool {
        self.diagnostics
            .iter()
            .all(|item| item.severity != DiagnosticSeverity::Error)
    }

    /// 把若干条边从归约图里摘掉（C# `Cut`）。可达性不变——被摘掉的边在输出里
    /// 仍以 goto 保留。`keep_earlier_cuts` 为 false 时只摘这一刀（切边搜索的
    /// 第二遍）。
    pub fn cut(
        &self,
        edges_to_cut: &IndexSet<(i32, i32)>,
        keep_earlier_cuts: bool,
    ) -> ControlFlowGraph {
        if edges_to_cut.is_empty() {
            return self.clone();
        }

        let already: HashSet<(i32, i32)> = if keep_earlier_cuts {
            self.cut_edges
                .iter()
                .map(|edge| (edge.source, edge.target))
                .collect()
        } else {
            HashSet::new()
        };
        let cut: Vec<StructuredControlFlowEdge> = self
            .edges
            .iter()
            .filter(|edge| {
                edges_to_cut.contains(&(edge.source, edge.target))
                    && !already.contains(&(edge.source, edge.target))
            })
            .cloned()
            .collect();
        if cut.is_empty() {
            return self.clone();
        }

        let remaining: Vec<StructuredControlFlowEdge> = self
            .edges
            .iter()
            .filter(|edge| {
                !edges_to_cut.contains(&(edge.source, edge.target))
                    && !already.contains(&(edge.source, edge.target))
            })
            .cloned()
            .collect();
        let mut outgoing: IndexMap<i32, Vec<StructuredControlFlowEdge>> = IndexMap::new();
        let mut incoming: IndexMap<i32, Vec<StructuredControlFlowEdge>> = IndexMap::new();
        for edge in &remaining {
            outgoing.entry(edge.source).or_default().push(edge.clone());
            incoming.entry(edge.target).or_default().push(edge.clone());
        }
        let nodes: IndexMap<i32, ControlFlowNode> = self
            .nodes
            .iter()
            .map(|(key, node)| {
                let succ: Arc<[StructuredControlFlowEdge]> = Arc::from(
                    outgoing
                        .get(key)
                        .cloned()
                        .unwrap_or_default()
                        .into_boxed_slice(),
                );
                let pred: Arc<[StructuredControlFlowEdge]> = Arc::from(
                    incoming
                        .get(key)
                        .cloned()
                        .unwrap_or_default()
                        .into_boxed_slice(),
                );
                (*key, node.with_edges(succ, pred))
            })
            .collect();
        let mut new_cut: Vec<StructuredControlFlowEdge> = self.cut_edges.to_vec();
        new_cut.extend(cut);
        ControlFlowGraph {
            entry_block: self.entry_block,
            index_by_id: Self::index_nodes(&nodes),
            nodes,
            edges: self.edges.clone(),
            reachable: self.reachable.clone(),
            diagnostics: self.diagnostics.clone(),
            cut_edges: Arc::from(new_cut),
            reachable_with_exceptions: self.reachable_with_exceptions.clone(),
        }
    }

    /// C# `ControlFlowGraph.Build`：由语义方法与（可选）jump table 事实建图。
    pub fn build(
        method: &SemanticMethod,
        switch_provider: Option<&dyn ISwitchStructureProvider>,
    ) -> ControlFlowGraph {
        let mut diagnostics: Vec<DecompilerDiagnostic> = Vec::new();
        let mut blocks: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            if blocks.contains_key(&block.id) {
                Self::error(
                    &mut diagnostics,
                    "STR_CFG_DUPLICATE_BLOCK",
                    &format!("基本块 B{} 重复。", block.id),
                );
            } else {
                blocks.insert(block.id, block.clone());
            }
        }

        if !blocks.contains_key(&method.entry_block_id) {
            Self::error(
                &mut diagnostics,
                "STR_CFG_BAD_ENTRY",
                &format!("入口块 B{} 不存在。", method.entry_block_id),
            );
        }

        let mut switches: IndexMap<i32, Option<SwitchStructure>> = IndexMap::new();
        let mut edges: Vec<StructuredControlFlowEdge> = Vec::new();
        for block in blocks.values() {
            let terminator = StructuredStatementFactory::terminator(block);
            // 表和目标是机器层读字节自证的（按 br 地址登记，每个目标都在方法体内）。
            let mut jump_table =
                switch_provider.and_then(|provider| provider.get_switch(method, block));
            if let Some(table) = &jump_table
                && !Self::validate_switch(table, block.id, &mut diagnostics)
            {
                jump_table = None;
            }

            if jump_table.is_some()
                && matches!(
                    terminator.map(|t| &t.kind),
                    Some(SemanticStatementKind::Return { .. })
                        | Some(SemanticStatementKind::Throw { .. })
                )
            {
                Self::error(
                    &mut diagnostics,
                    "STR_CFG_SWITCH_AFTER_EXIT",
                    &format!(
                        "B{} 已由 return/throw 终结，不能再附加 jump table。",
                        block.id
                    ),
                );
                jump_table = None;
            }

            switches.insert(block.id, jump_table.clone());
            Self::validate_terminator(block, jump_table.as_ref(), &mut diagnostics);
            if jump_table.is_none()
                && matches!(
                    terminator.map(|t| &t.kind),
                    Some(SemanticStatementKind::IndirectBranch { .. })
                )
            {
                let why = switch_provider
                    .and_then(|provider| provider.last_reject_reason())
                    .map(|reason| format!("（{reason}）"))
                    .unwrap_or_default();
                diagnostics.push(DecompilerDiagnostic::new(
                    "STR_CFG_INDIRECT_UNRESOLVED",
                    DiagnosticSeverity::Warning,
                    format!(
                        "B{} 的间接分支没有已验证 jump table，输出将显式失败{}。",
                        block.id, why
                    ),
                ));
            }

            if jump_table.is_none()
                && terminator.is_none()
                && !StructuredStatementFactory::is_void(&method.return_type)
            {
                Self::error(
                    &mut diagnostics,
                    "STR_CFG_NONVOID_FALLOFF",
                    &format!("非 void 方法的 B{} 缺少显式终结符。", block.id),
                );
            }

            if let Some(jump_table) = &jump_table {
                for (index, item) in jump_table.cases.iter().enumerate() {
                    edges.push(StructuredControlFlowEdge {
                        source: block.id,
                        target: item.target_block,
                        kind: StructuredEdgeKind::SwitchCase,
                        case_index: Some(index as i32),
                        evidence: item.evidence.clone(),
                    });
                }
                edges.push(StructuredControlFlowEdge {
                    source: block.id,
                    target: jump_table.default_block,
                    kind: StructuredEdgeKind::SwitchDefault,
                    case_index: None,
                    evidence: jump_table.evidence.clone(),
                });
                continue;
            }

            match terminator.map(|t| &t.kind) {
                Some(&SemanticStatementKind::Branch { target_block }) => {
                    edges.push(StructuredControlFlowEdge {
                        source: block.id,
                        target: target_block,
                        kind: StructuredEdgeKind::Direct,
                        case_index: None,
                        evidence: terminator.expect("checked").evidence.clone(),
                    });
                }
                Some(&SemanticStatementKind::ConditionalBranch {
                    true_block,
                    false_block,
                    ..
                }) => {
                    let evidence = terminator.expect("checked").evidence.clone();
                    edges.push(StructuredControlFlowEdge {
                        source: block.id,
                        target: true_block,
                        kind: StructuredEdgeKind::True,
                        case_index: None,
                        evidence: evidence.clone(),
                    });
                    edges.push(StructuredControlFlowEdge {
                        source: block.id,
                        target: false_block,
                        kind: StructuredEdgeKind::False,
                        case_index: None,
                        evidence,
                    });
                }
                _ => {}
            }
        }

        // 异常边独立于终结符：放在主循环之后统一补。
        for block in blocks.values() {
            for target in block.exception_successors.iter() {
                edges.push(StructuredControlFlowEdge {
                    source: block.id,
                    target: *target,
                    kind: StructuredEdgeKind::Exception,
                    case_index: None,
                    evidence: EvidenceSet::empty(),
                });
            }
        }

        let trace_cfg = crate::cached_env!("IL2CPP_TRACE_CFG") == Some("1");
        for edge in edges
            .iter()
            .filter(|edge| !blocks.contains_key(&edge.target))
        {
            if trace_cfg {
                eprintln!(
                    "[cfg-bad-target] {} B{} -> B{} ({:?})",
                    method.method, edge.source, edge.target, edge.kind
                );
            }
            Self::error(
                &mut diagnostics,
                "STR_CFG_BAD_TARGET",
                &format!("B{} 指向不存在的 B{}。", edge.source, edge.target),
            );
        }

        let reachable = Self::reach(method.entry_block_id, &blocks, &edges, false);
        let reachable_with_exceptions = Self::reach(method.entry_block_id, &blocks, &edges, true);
        let mut unreachable_ids: Vec<i32> = blocks
            .keys()
            .copied()
            .filter(|id| !reachable.contains(id))
            .collect();
        unreachable_ids.sort_unstable();
        for id in unreachable_ids {
            // 只靠异常边到达的落地点不参与区域归约，但显式控制流形态仍会输出它。
            diagnostics.push(DecompilerDiagnostic::new(
                "STR_CFG_UNREACHABLE",
                DiagnosticSeverity::Warning,
                format!(
                    "基本块 B{id} 从普通入口不可达，不参与可达区域归约{}",
                    if reachable_with_exceptions.contains(&id) {
                        "；它经 LSDA 异常边可达，显式控制流形态仍会输出它。"
                    } else {
                        "；经异常边也不可达。"
                    }
                ),
            ));
        }

        let mut outgoing: IndexMap<i32, Vec<StructuredControlFlowEdge>> = IndexMap::new();
        let mut incoming: IndexMap<i32, Vec<StructuredControlFlowEdge>> = IndexMap::new();
        for edge in &edges {
            outgoing.entry(edge.source).or_default().push(edge.clone());
            incoming.entry(edge.target).or_default().push(edge.clone());
        }
        let nodes: IndexMap<i32, ControlFlowNode> = blocks
            .iter()
            .map(|(key, block)| {
                let succ: Arc<[StructuredControlFlowEdge]> = Arc::from(
                    outgoing
                        .get(key)
                        .cloned()
                        .unwrap_or_default()
                        .into_boxed_slice(),
                );
                let pred: Arc<[StructuredControlFlowEdge]> = Arc::from(
                    incoming
                        .get(key)
                        .cloned()
                        .unwrap_or_default()
                        .into_boxed_slice(),
                );
                (
                    *key,
                    ControlFlowNode::new(
                        block.clone(),
                        switches.get(key).cloned().flatten(),
                        succ,
                        pred,
                    ),
                )
            })
            .collect();
        ControlFlowGraph {
            entry_block: method.entry_block_id,
            index_by_id: Self::index_nodes(&nodes),
            nodes,
            edges: Arc::from(edges),
            reachable,
            diagnostics: Arc::from(diagnostics),
            cut_edges: Arc::from(Vec::<StructuredControlFlowEdge>::new()),
            reachable_with_exceptions,
        }
    }

    fn validate_terminator(
        block: &SemanticBlock,
        jump_table: Option<&SwitchStructure>,
        diagnostics: &mut Vec<DecompilerDiagnostic>,
    ) {
        let terminator_indexes: Vec<usize> = block
            .statements
            .iter()
            .enumerate()
            .filter(|(_, statement)| StructuredStatementFactory::is_terminator(statement))
            .map(|(index, _)| index)
            .collect();
        if terminator_indexes
            .iter()
            .any(|index| *index != block.statements.len() - 1)
        {
            Self::error(
                diagnostics,
                "STR_CFG_MID_BLOCK_TERMINATOR",
                &format!("B{} 在块尾之前含控制转移。", block.id),
            );
        }

        if jump_table.is_some() && !terminator_indexes.is_empty() {
            diagnostics.push(DecompilerDiagnostic::new(
                "STR_CFG_SWITCH_OVERRIDE",
                DiagnosticSeverity::Warning,
                format!("B{} 的 jump table 事实覆盖普通分支终结符。", block.id),
            ));
        }
    }

    /// `with_exceptions` 为假时只沿正常控制流走（区域归约口径）；为真时连
    /// LSDA 异常边一起走（输出块集合口径）。
    fn reach(
        entry: i32,
        blocks: &IndexMap<i32, SemanticBlock>,
        edges: &[StructuredControlFlowEdge],
        with_exceptions: bool,
    ) -> IndexSet<i32> {
        if !blocks.contains_key(&entry) {
            return IndexSet::new();
        }
        let mut by_source: IndexMap<i32, Vec<&StructuredControlFlowEdge>> = IndexMap::new();
        for edge in edges {
            by_source.entry(edge.source).or_default().push(edge);
        }
        let mut seen: IndexSet<i32> = IndexSet::new();
        let mut pending: std::collections::VecDeque<i32> = std::collections::VecDeque::new();
        pending.push_back(entry);
        while let Some(current) = pending.pop_front() {
            if !seen.insert(current) {
                continue;
            }
            if let Some(outgoing) = by_source.get(&current) {
                for edge in outgoing {
                    if edge.kind == StructuredEdgeKind::Exception && !with_exceptions {
                        continue;
                    }
                    if blocks.contains_key(&edge.target) && !seen.contains(&edge.target) {
                        pending.push_back(edge.target);
                    }
                }
            }
        }
        seen
    }

    fn error(diagnostics: &mut Vec<DecompilerDiagnostic>, code: &str, message: &str) {
        diagnostics.push(DecompilerDiagnostic::new(
            code,
            DiagnosticSeverity::Error,
            message,
        ));
    }

    fn validate_switch(
        jump_table: &SwitchStructure,
        block_id: i32,
        diagnostics: &mut Vec<DecompilerDiagnostic>,
    ) -> bool {
        // NOTE(port): C# 按 (Value, Type.GetType()) 分组判重；ConstValue 无 Eq，
        // 以 Debug 文本 + 类型变体名作键（字面量值域内等价）。
        let mut constants: Vec<(String, String)> = Vec::new();
        for case in jump_table.cases.iter() {
            match &case.matched.kind {
                SemanticExpressionKind::Constant { value, .. } => {
                    constants.push((
                        format!("{value:?}"),
                        crate::semantics::semantic_dump::type_name(&case.matched.ty),
                    ));
                }
                _ => {
                    Self::error(
                        diagnostics,
                        "STR_SWITCH_NON_CONSTANT_CASE",
                        &format!("B{block_id} 的 jump table 包含非常量 case。"),
                    );
                    return false;
                }
            }
        }

        if constants.len() != jump_table.cases.len() {
            Self::error(
                diagnostics,
                "STR_SWITCH_NON_CONSTANT_CASE",
                &format!("B{block_id} 的 jump table 包含非常量 case。"),
            );
            return false;
        }

        let mut seen: HashSet<(String, String)> = HashSet::new();
        for key in &constants {
            if !seen.insert(key.clone()) {
                Self::error(
                    diagnostics,
                    "STR_SWITCH_DUPLICATE_CASE",
                    &format!("B{block_id} 的 jump table 包含重复 case 值。"),
                );
                return false;
            }
        }
        true
    }
}
