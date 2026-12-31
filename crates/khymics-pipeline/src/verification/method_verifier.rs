//! Port of `Khymics.Decompiler/Verification/MethodVerifier.cs` (95 lines):
//! per-method machine accounting checks plus the structured-stage edge
//! coverage cross-check.
//!
//! Sibling faces are the already-ported crates: `MachineMethod` /
//! `MachineOpcode` / `ControlFlowEdgeKind` from
//! `khymics_core::ir::machine_ir`, `StructuredMethod` from
//! `khymics_passes::structuring::structured_ast` (its `edge_coverage` is the
//! C# `EdgeCoverage` init property, `Option<ControlFlowCoverageReport>` with
//! `is_complete()` / `covered_edges`).

use std::collections::HashSet;

use khymics_core::ir::machine_ir::{ControlFlowEdgeKind, MachineMethod, MachineOpcode};
use khymics_passes::structuring::structured_ast::StructuredMethod;

use crate::verification::verification_models::MethodVerificationMetrics;

/// C# `public static class MethodVerifier`.
pub struct MethodVerifier;

impl MethodVerifier {
    /// C# `Verify(MachineMethod method)`: flatten every block's operations,
    /// count accounted instructions as the distinct `(address, size)` pairs
    /// with `instruction_size > 0`, opaque the distinct pairs whose opcode is
    /// `Opaque`, edges over all `successors`, unknown-indirect = indirect
    /// edges with no target, valid = edges whose target block exists.
    ///
    /// 只把指向真实存在基本块的边计为已覆盖：悬空边或未解析间接边必须反映在
    /// HasSilentEdgeLoss 中，不能硬编码 false。
    pub fn verify(method: &MachineMethod) -> MethodVerificationMetrics {
        let mut accounted_pairs: HashSet<(u64, i32)> = HashSet::new();
        let mut opaque_pairs: HashSet<(u64, i32)> = HashSet::new();
        let mut edge_count: i32 = 0;
        let mut unknown_indirect: i32 = 0;
        let mut valid_edges: i32 = 0;
        for block in method.blocks.values() {
            for operation in &block.operations {
                if operation.instruction_size > 0 {
                    accounted_pairs.insert((operation.address, operation.instruction_size));
                }
                if operation.opcode == MachineOpcode::Opaque {
                    opaque_pairs.insert((operation.address, operation.instruction_size));
                }
            }
            for edge in &block.successors {
                edge_count += 1;
                if edge.kind == ControlFlowEdgeKind::Indirect && edge.target.is_none() {
                    unknown_indirect += 1;
                }
                // 只把指向真实存在基本块的边计为已覆盖：悬空边或未解析间接边必须反映在 HasSilentEdgeLoss 中，不能硬编码 false。
                if let Some(target) = edge.target {
                    if method.blocks.contains_key(&target) {
                        valid_edges += 1;
                    }
                }
            }
        }
        let accounted = accounted_pairs.len() as i32;
        let opaque = opaque_pairs.len() as i32;
        MethodVerificationMetrics::new(
            method.method.to_string(),
            method.decoded_instruction_count,
            accounted,
            opaque,
            edge_count,
            unknown_indirect,
            method.diagnostics.items().len() as i32,
            method.decoded_instruction_count != accounted,
            valid_edges,
            valid_edges != edge_count,
        )
    }

    /// 端到端验证：同时校验 Machine 记账与结构化阶段的控制流边覆盖完整度。
    ///
    /// C# `Verify(MachineMethod method, StructuredMethod? structured)`.
    pub fn verify_structured(
        method: &MachineMethod,
        structured: Option<&StructuredMethod>,
    ) -> MethodVerificationMetrics {
        let baseline = Self::verify(method);
        let Some(structured) = structured else {
            return baseline;
        };

        let structured_complete = structured
            .edge_coverage
            .as_ref()
            .is_some_and(|report| report.is_complete());
        let has_silent_loss = baseline.has_silent_edge_loss
            || (!structured_complete && baseline.control_flow_edges > 0);
        let covered = if structured_complete {
            baseline.covered_control_flow_edges
        } else {
            let structured_covered = structured
                .edge_coverage
                .as_ref()
                .map(|report| report.covered_edges.len() as i32)
                .unwrap_or(0);
            (baseline.control_flow_edges - 1)
                .max(0)
                .min(baseline.covered_control_flow_edges.min(structured_covered))
        };
        let mut result = baseline;
        result.covered_control_flow_edges = covered;
        result.has_silent_edge_loss = has_silent_loss;
        result
    }

    /// C# `ValidateAccounting(MachineMethod method)`: silent instruction loss,
    /// empty blocks, and edges pointing at nonexistent blocks, in block
    /// iteration order (C# `Blocks.Values` == the Rust `IndexMap` order).
    pub fn validate_accounting(method: &MachineMethod) -> Vec<String> {
        let metrics = Self::verify(method);
        let mut failures: Vec<String> = Vec::new();
        if metrics.has_silent_instruction_loss {
            failures.push(format!(
                "{}: 解码 {} 条，只记账 {} 条。",
                metrics.method, metrics.decoded_instructions, metrics.accounted_instructions
            ));
        }

        for block in method.blocks.values() {
            if block.operations.is_empty() {
                failures.push(format!("{}: 空基本块 {}。", metrics.method, block.id));
            }

            for edge in &block.successors {
                if let Some(target) = edge.target {
                    if !method.blocks.contains_key(&target) {
                        failures.push(format!(
                            "{}: {} 指向不存在的块 {}。",
                            metrics.method, block.id, target
                        ));
                    }
                }
            }
        }

        failures
    }
}
