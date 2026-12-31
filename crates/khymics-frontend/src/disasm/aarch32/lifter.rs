//! `Arm32Lifter`: decodes/lifts an A32/T32 method into a `MachineMethod`,
//! mirroring `arm64_lifter.rs`.

use std::sync::Arc;

use khymics_core::ir::{
    ControlFlowEdge, ControlFlowEdgeKind, MachineBasicBlock, MachineMethod, MachineOpcode,
};
use khymics_core::model::diagnostics::{DecompilerDiagnostic, DiagnosticSeverity};
use khymics_core::model::{MethodKey, TargetAbi};

use super::super::arm64_control_flow_graph::ControlFlowGraphOptions;
use super::super::arm64_lift_context::{Arm64LiftContext, EmptyRetCallKind};
use super::super::decided_branches::DecidedBranches;
use super::super::tail_unmerging::{TailUnmergePlan, TailUnmerging};
use super::super::arm64_lift_semantics::{Arm64ControlFlowEdge, Arm64ControlFlowEdgeKind};
use super::super::instruction_model::{
    DecodedInstruction, DecoderDiagnosticSeverity, InstructionDecodeResult,
};
use super::super::method_boundaries::IMethodBoundaryProvider;
use super::cfg::Aarch32ControlFlowGraphBuilder;
use super::lift::Aarch32LiftSemantics;

pub struct Arm32Lifter {
    graph_builder: Aarch32ControlFlowGraphBuilder,
}

impl Arm32Lifter {
    pub fn new(graph_builder: Option<Aarch32ControlFlowGraphBuilder>) -> Self {
        Self {
            graph_builder: graph_builder.unwrap_or_default(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lift_decoded(
        &self,
        method: MethodKey,
        entry_address: u64,
        decoded: &InstructionDecodeResult,
        boundary_provider: Option<&dyn IMethodBoundaryProvider>,
        graph_options: Option<&ControlFlowGraphOptions>,
        read_instruction: Option<Arc<dyn Fn(u64) -> Option<u32> + Send + Sync>>,
        read_constant: Option<Arc<dyn Fn(u64) -> Option<u32> + Send + Sync>>,
        unmerge: &[TailUnmergePlan],
        classify_empty_ret: Option<Arc<dyn Fn(u64) -> EmptyRetCallKind + Send + Sync>>,
    ) -> MachineMethod {
        let result = self.lift(
            method,
            entry_address,
            &decoded.instructions,
            boundary_provider,
            graph_options,
            read_instruction,
            read_constant,
            unmerge,
            classify_empty_ret,
        );
        for diagnostic in &decoded.diagnostics {
            let severity = match diagnostic.severity {
                DecoderDiagnosticSeverity::Info => DiagnosticSeverity::Info,
                DecoderDiagnosticSeverity::Warning => DiagnosticSeverity::Warning,
                _ => DiagnosticSeverity::Error,
            };
            let mut item = DecompilerDiagnostic::new(
                diagnostic.code.clone(),
                severity,
                diagnostic.message.clone(),
            );
            item.address = diagnostic.address;
            result.diagnostics.add(item);
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lift(
        &self,
        method: MethodKey,
        entry_address: u64,
        instructions: &[DecodedInstruction],
        boundary_provider: Option<&dyn IMethodBoundaryProvider>,
        graph_options: Option<&ControlFlowGraphOptions>,
        read_instruction: Option<Arc<dyn Fn(u64) -> Option<u32> + Send + Sync>>,
        read_constant: Option<Arc<dyn Fn(u64) -> Option<u32> + Send + Sync>>,
        unmerge: &[TailUnmergePlan],
        classify_empty_ret: Option<Arc<dyn Fn(u64) -> EmptyRetCallKind + Send + Sync>>,
    ) -> MachineMethod {
        let mut method_instructions: Vec<DecodedInstruction> = instructions.to_vec();
        if let Some(provider) = boundary_provider
            && let Some(boundary) = provider.try_get_method(entry_address)
        {
            method_instructions = instructions
                .iter()
                .filter(|instruction| boundary.contains(instruction.address))
                .cloned()
                .collect();
        }

        let mut machine = MachineMethod::new(method, entry_address, TargetAbi::aapcs32());
        machine.decoded_instruction_count = method_instructions.len() as i32;
        if method_instructions.is_empty() {
            machine.diagnostics.error(
                "ARM32LIFT002",
                "方法边界内没有可提升指令。",
                Some(entry_address),
            );
            return machine;
        }

        // arm32 函数指针可能带 Thumb 位（奇数入口），指令地址都是偶数。
        let mut graph = self.graph_builder.build(
            &method_instructions,
            Some(entry_address & !1),
            boundary_provider,
            graph_options,
        );
        if let Some(dead) = DecidedBranches::dead(&graph)
            && !dead.is_empty()
        {
            method_instructions.retain(|instruction| !dead.contains(&instruction.address));
            graph = self.graph_builder.build(
                &method_instructions,
                Some(entry_address & !1),
                boundary_provider,
                graph_options,
            );
        }
        if !unmerge.is_empty() {
            let registry = graph_options.and_then(|options| options.jump_table_registry.as_ref());
            graph = TailUnmerging::apply(graph, unmerge, registry);
        }
        machine.decoded_instruction_count = graph
            .blocks
            .iter()
            .map(|block| block.instructions.len() as i32)
            .sum();
        machine.entry_block = graph.entry_block;
        for diagnostic in &graph.diagnostics {
            machine.diagnostics.add(diagnostic.clone());
        }

        let mut context = Arm64LiftContext::new(machine, read_instruction, classify_empty_ret);
        context.read_constant = read_constant;
        for source_block in &graph.blocks {
            context.begin_block();
            let mut target_block =
                MachineBasicBlock::new(source_block.id, source_block.start_address);
            let length = source_block.instructions.len();
            for index in 0..length {
                let outgoing: &[Arm64ControlFlowEdge] = if index == length - 1 {
                    &source_block.successors
                } else {
                    &[]
                };
                let instruction = &source_block.instructions[index];
                let operations =
                    Aarch32LiftSemantics::lift_all(&mut context, instruction, outgoing);
                let extra = operations.len().saturating_sub(1) as i32;
                if extra > 0 {
                    context.method.decoded_instruction_count += extra;
                }
                for operation in operations {
                    let opcode = operation.opcode;
                    let mnemonic = operation.mnemonic.clone();
                    let address = operation.address;
                    target_block.add(operation);
                    if opcode == MachineOpcode::Opaque {
                        context.method.diagnostics.warn(
                            "ARM32LIFT003",
                            format!("指令 {mnemonic} 已按不透明副作用保守提升。"),
                            Some(address),
                        );
                    }
                }
            }
            for edge in &source_block.successors {
                if matches!(
                    edge.kind,
                    Arm64ControlFlowEdgeKind::Return
                        | Arm64ControlFlowEdgeKind::DirectCall
                        | Arm64ControlFlowEdgeKind::IndirectCall
                        | Arm64ControlFlowEdgeKind::TailCall
                ) {
                    continue;
                }
                target_block.add_edge(ControlFlowEdge {
                    source: edge.source,
                    target: edge.target,
                    kind: map_edge_kind(edge),
                    native_target: edge.native_target,
                    is_cleanup_only: edge
                        .exception_site
                        .as_ref()
                        .map(|site| site.is_cleanup_only()),
                    exception_action_offset: edge
                        .exception_site
                        .as_ref()
                        .map(|site| site.action_offset),
                });
            }
            context.method.add_block(target_block);
        }

        if context.method.has_silent_instruction_loss() {
            let decoded_count = context.method.decoded_instruction_count;
            let accounted = context.method.accounted_instruction_count();
            context.method.diagnostics.error(
                "ARM32LIFT001",
                format!("解码 {decoded_count} 条，Machine IR 仅记账 {accounted} 条。"),
                Some(entry_address),
            );
        }
        context.into_method()
    }
}

fn map_edge_kind(edge: &Arm64ControlFlowEdge) -> ControlFlowEdgeKind {
    match edge.kind {
        Arm64ControlFlowEdgeKind::FallThrough => ControlFlowEdgeKind::FallThrough,
        Arm64ControlFlowEdgeKind::True => ControlFlowEdgeKind::True,
        Arm64ControlFlowEdgeKind::False => ControlFlowEdgeKind::False,
        Arm64ControlFlowEdgeKind::Exception => ControlFlowEdgeKind::Exception,
        Arm64ControlFlowEdgeKind::IndirectBranch | Arm64ControlFlowEdgeKind::IndirectCall => {
            ControlFlowEdgeKind::Indirect
        }
        Arm64ControlFlowEdgeKind::TailCall if edge.is_indirect => ControlFlowEdgeKind::Indirect,
        _ => ControlFlowEdgeKind::Direct,
    }
}
