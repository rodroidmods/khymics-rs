//! Port of `Khymics.Decompiler/Structuring/DeadBlockPruning.cs` (183 lines):
//! 结构化之前剪掉正常边与 LSDA 异常边都到不了的块。
//!
//! NOTE(port): C# `Apply(..., out ImmutableArray<DecompilerDiagnostic>)` 的 out 面
//! 在 Rust 以第二返回值 `Vec<DecompilerDiagnostic>` 承接（与 control_flow_structurer
//! 的 NOTE(port) 桩签名一致）。`SemanticExpression.RuntimeIntrinsic.Operation`
//! 在 Rust core IR 无字段（semantic_ir TODO），`IsInitializer` 的 Operation 判据
//! 降级为 `RuntimeOperation::try_parse_intrinsic(name)` 名字解析（与其它族口径一致）；
//! `call.unknown` 一臂的 `Operation: null` 条件在 Rust 无对应字段，只剩名字判据。

use std::collections::HashSet;

use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticMethod,
    SemanticStatementKind,
};
use khymics_core::model::{DecompilerDiagnostic, DiagnosticSeverity};

use crate::semantics::runtime_operations::RuntimeOperation;

use super::control_flow_graph::ControlFlowGraph;
use super::structured_statement_factory::StructuredStatementFactory;

/// C# `DeadBlockPruning`（internal static）。
pub struct DeadBlockPruning;

impl DeadBlockPruning {
    /// C# `Apply`。
    pub fn apply(
        method: &SemanticMethod,
        graph: &ControlFlowGraph,
    ) -> (SemanticMethod, Vec<DecompilerDiagnostic>) {
        if !Self::can_prune(method, graph) {
            return (method.clone(), Vec::new());
        }

        let dead: HashSet<i32> = method
            .blocks
            .iter()
            .map(|block| block.id)
            .filter(|id| !graph.reachable_with_exceptions().contains(id))
            .collect();
        if dead.is_empty() {
            return (method.clone(), Vec::new());
        }

        let folded = Self::folded_slow_paths(graph, &dead);
        let mut pruned = SemanticMethod::new(
            method.method.clone(),
            method.is_static,
            method.return_type.clone(),
            method.parameters.clone(),
        );
        pruned.entry_block_id = method.entry_block_id;
        pruned.copy_metadata_from(method, false);
        for block in method.blocks.iter() {
            if !dead.contains(&block.id) {
                pruned.add_block(block.clone());
            }
        }

        for item in method.diagnostics.items() {
            pruned.diagnostics.add(item);
        }

        let mut dead_sorted: Vec<i32> = dead.iter().copied().collect();
        dead_sorted.sort_unstable();
        let mut notes: Vec<DecompilerDiagnostic> = Vec::with_capacity(dead_sorted.len());
        for id in dead_sorted {
            if folded.contains(&id) {
                notes.push(DecompilerDiagnostic::new(
                    "STR_CFG_DEAD_FOLDED",
                    DiagnosticSeverity::Info,
                    format!(
                        "基本块 B{id} 是已折叠的类初始化 / once 标志慢路径，正常与异常边都不可达，结构化前已剪掉。"
                    ),
                ));
            } else {
                notes.push(DecompilerDiagnostic::new(
                    "STR_CFG_UNREACHABLE",
                    DiagnosticSeverity::Warning,
                    format!(
                        "基本块 B{id} 从普通入口不可达，不参与可达区域归约；经异常边也不可达。"
                    ),
                ));
            }
        }

        (pruned, notes)
    }

    /// C# `CanPrune`。
    fn can_prune(method: &SemanticMethod, graph: &ControlFlowGraph) -> bool {
        graph.node(method.entry_block_id).is_some()
            && graph.nodes().len() == method.blocks.len()
            && !graph.nodes().values().any(|node| {
                node.switch.is_none()
                    && matches!(
                        StructuredStatementFactory::terminator(&node.block)
                            .map(|statement| &statement.kind),
                        Some(SemanticStatementKind::IndirectBranch { .. })
                    )
            })
    }

    /// C# `FoldedSlowPaths`。
    fn folded_slow_paths(graph: &ControlFlowGraph, dead: &HashSet<i32>) -> HashSet<i32> {
        let mut slow: HashSet<i32> = HashSet::new();
        let mut other: HashSet<i32> = HashSet::new();
        let mut dead_sorted: Vec<i32> = dead.iter().copied().collect();
        dead_sorted.sort_unstable();
        for root in dead_sorted {
            let Some(root_node) = graph.node(root) else {
                continue;
            };
            if !root_node.predecessors().is_empty() {
                continue;
            }

            let into_slow = Self::starts_with_slow_path_marker(&root_node.block);
            let mut pending: Vec<i32> = vec![root];
            let mut seen: HashSet<i32> = HashSet::new();
            while let Some(current) = pending.pop() {
                if !seen.insert(current) {
                    continue;
                }

                if into_slow {
                    slow.insert(current);
                } else {
                    other.insert(current);
                }
                if let Some(node) = graph.node(current) {
                    for edge in node.successors() {
                        if dead.contains(&edge.target) {
                            pending.push(edge.target);
                        }
                    }
                }
            }
        }

        slow.retain(|id| !other.contains(id));
        slow
    }

    /// C# `StartsWithSlowPathMarker`。
    fn starts_with_slow_path_marker(block: &SemanticBlock) -> bool {
        match block.statements.first() {
            Some(statement) => match &statement.kind {
                SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
                    match arguments.first() {
                        Some(SemanticExpression {
                            kind: SemanticExpressionKind::Constant { value, .. },
                            ..
                        }) => Self::is_one(value),
                        _ => false,
                    }
                }
                SemanticStatementKind::Expression { value } => Self::is_initializer(value),
                SemanticStatementKind::Assign { value, .. } => Self::is_initializer(value),
                _ => false,
            },
            None => false,
        }
    }

    /// C# `IsInitializer`。
    fn is_initializer(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic { name, operation, .. } => {
                matches!(
                    operation.or_else(|| RuntimeOperation::try_parse_intrinsic(name)),
                    Some(
                        RuntimeOperation::ClassInit
                            | RuntimeOperation::TypeInit
                            | RuntimeOperation::MetadataInit
                            | RuntimeOperation::Rgctx
                    )
                ) || (name.as_ref() == "call.unknown" && operation.is_none())
            }
            SemanticExpressionKind::NewObject { arguments, .. } => arguments.is_empty(),
            _ => false,
        }
    }

    /// C# `IsOne`。
    fn is_one(value: &ConstValue) -> bool {
        match value {
            ConstValue::I8(number) => *number == 1,
            ConstValue::I16(number) => *number == 1,
            ConstValue::I32(number) => *number == 1,
            ConstValue::I64(number) => *number == 1,
            ConstValue::U8(number) => *number == 1,
            ConstValue::U16(number) => *number == 1,
            ConstValue::U32(number) => *number == 1,
            ConstValue::U64(number) => *number == 1,
            ConstValue::Bool(flag) => *flag,
            _ => false,
        }
    }
}
