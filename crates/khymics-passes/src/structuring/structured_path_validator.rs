//! Port of `Khymics.Decompiler/Structuring/StructuredPathValidator.cs` (18 lines):
//! 区域归约结果的路径核对便利外壳。
//!
//! 实现在 `FlowEquivalence`（Rust 侧便利重载 `check_body_graph`，即 C#
//! `CheckBody(ControlFlowGraph, Block)`）；这里只是“不等价才返回原因”的外壳，
//! 无法判定（含异常边、含 try 的体）时不下结论。

use super::control_flow_graph::ControlFlowGraph;
use super::flow_equivalence::FlowEquivalence;
use super::structured_ast::StructuredStatement;

/// C# `StructuredPathValidator`（internal static）。
pub struct StructuredPathValidator;

impl StructuredPathValidator {
    /// 返回第一处不一致的描述；一致或核对不了时返回 `None`。
    /// C# `FindMismatch(graph, body) -> string?`。
    pub fn find_mismatch(
        graph: &ControlFlowGraph,
        body: &StructuredStatement,
        token: &khymics_core::model::CancellationToken,
    ) -> Option<String> {
        let result = FlowEquivalence::check_body_graph(graph, body, token);
        if result.is_mismatch() {
            result.reason
        } else {
            None
        }
    }
}
