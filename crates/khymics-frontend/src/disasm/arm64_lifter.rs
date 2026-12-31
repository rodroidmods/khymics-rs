//! Port of `Khymics.Decompiler/Disassembly/Arm64Lifter.cs`.

use std::sync::Arc;

use khymics_core::ir::{
    ControlFlowEdge, ControlFlowEdgeKind, MachineBasicBlock, MachineMethod, MachineOpcode,
    MachineOperation,
};
use khymics_core::model::diagnostics::{DecompilerDiagnostic, DiagnosticSeverity};
use khymics_core::model::{MethodKey, TargetAbi};

use super::arm64_control_flow_graph::ControlFlowGraphOptions;
use super::arm64_lift_context::{Arm64LiftContext, EmptyRetCallKind};
use super::arm64_lift_semantics::{
    Arm64ControlFlowEdge, Arm64ControlFlowEdgeKind, Arm64LiftSemantics,
};
use super::control_flow_graph_builder::ControlFlowGraphBuilder;
use super::decided_branches::DecidedBranches;
use super::instruction_model::{
    DecodedInstruction, DecoderDiagnosticSeverity, InstructionDecodeResult,
};
use super::instruction_substitution::InstructionSubstitutions;
use super::method_boundaries::IMethodBoundaryProvider;
use super::tail_unmerging::{TailUnmergePlan, TailUnmerging};

/// `sealed class Arm64Lifter`.
pub struct Arm64Lifter {
    graph_builder: ControlFlowGraphBuilder,
}

impl Arm64Lifter {
    pub fn new(graph_builder: Option<ControlFlowGraphBuilder>) -> Self {
        Self {
            graph_builder: graph_builder.unwrap_or_default(),
        }
    }

    pub fn lift_decoded(
        &self,
        method: MethodKey,
        entry_address: u64,
        decoded: &InstructionDecodeResult,
        boundary_provider: Option<&dyn IMethodBoundaryProvider>,
        graph_options: Option<&ControlFlowGraphOptions>,
        read_instruction: Option<Arc<dyn Fn(u64) -> Option<u32> + Send + Sync>>,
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
        unmerge: &[TailUnmergePlan],
        classify_empty_ret: Option<Arc<dyn Fn(u64) -> EmptyRetCallKind + Send + Sync>>,
    ) -> MachineMethod {
        let mut method_instructions: Vec<DecodedInstruction> = instructions.to_vec();
        if let Some(provider) = boundary_provider {
            if let Some(boundary) = provider.try_get_method(entry_address) {
                method_instructions = instructions
                    .iter()
                    .filter(|instruction| {
                        boundary.contains(instruction.address)
                            || InstructionSubstitutions::is_island_address(instruction.address)
                    })
                    .cloned()
                    .collect();
            }
        }

        let mut machine = MachineMethod::new(method, entry_address, TargetAbi::aapcs64());
        machine.decoded_instruction_count = sum_operations(&method_instructions);
        if method_instructions.is_empty() {
            machine.diagnostics.error(
                "ARM64LIFT002",
                "方法边界内没有可提升指令。",
                Some(entry_address),
            );
            return machine;
        }

        let mut graph = self.graph_builder.build(
            &method_instructions,
            Some(entry_address),
            boundary_provider,
            graph_options,
        );
        if let Some(dead) = DecidedBranches::dead(&graph) {
            if !dead.is_empty() {
                // 判定了的分支断掉的出路上、只经它才到得了的块：这一版里不执行，连指令拿掉再建一次图。
                method_instructions.retain(|instruction| !dead.contains(&instruction.address));
                machine.decoded_instruction_count = sum_operations(&method_instructions);
                graph = self.graph_builder.build(
                    &method_instructions,
                    Some(entry_address),
                    boundary_provider,
                    graph_options,
                );
            }
        }

        // 被合并的尾巴按方案拆回各前驱（方案来自上一次提升建出的 SSA；指令数随拷贝增加，照实记账）。
        if !unmerge.is_empty() {
            let before: i32 = graph
                .blocks
                .iter()
                .flat_map(|block| block.instructions.iter())
                .map(operations)
                .sum();
            let registry = graph_options.and_then(|options| options.jump_table_registry.as_ref());
            graph = TailUnmerging::apply(graph, unmerge, registry);
            let after: i32 = graph
                .blocks
                .iter()
                .flat_map(|block| block.instructions.iter())
                .map(operations)
                .sum();
            machine.decoded_instruction_count += after - before;
        }

        machine.entry_block = graph.entry_block;
        for diagnostic in &graph.diagnostics {
            machine.diagnostics.add(diagnostic.clone());
        }

        let mut context = Arm64LiftContext::new(machine, read_instruction, classify_empty_ret);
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
                // 展开出来的前置指令：同一个地址上先执行，各出一条运算。
                if !instruction.prelude.is_empty() {
                    for before in &instruction.prelude {
                        let prelude_instruction = DecodedInstruction {
                            address: instruction.address,
                            size: instruction.size,
                            ..before.clone()
                        };
                        let operation =
                            Arm64LiftSemantics::lift(&mut context, &prelude_instruction, &[]);
                        target_block.add(tagged(operation, before));
                    }
                }

                let operation = Arm64LiftSemantics::lift(&mut context, instruction, outgoing);
                let operation = tagged(operation, instruction);
                let opcode = operation.opcode;
                let mnemonic = operation.mnemonic.clone();
                let address = operation.address;
                target_block.add(operation);
                if opcode == MachineOpcode::Opaque {
                    context.method.diagnostics.warn(
                        "ARM64LIFT003",
                        format!("指令 {mnemonic} 已按不透明副作用保守提升。"),
                        Some(address),
                    );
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
                "ARM64LIFT001",
                format!("解码 {decoded_count} 条，Machine IR 仅记账 {accounted} 条。"),
                Some(entry_address),
            );
        }

        context.into_method()
    }
}

/// 一条指令提升出几条运算：它自己一条，前置指令各一条。
fn operations(instruction: &DecodedInstruction) -> i32 {
    1 + instruction.prelude.len() as i32
}

fn sum_operations(instructions: &[DecodedInstruction]) -> i32 {
    instructions.iter().map(operations).sum()
}

/// 指令带着的、机器码里没有的事实（替换方案里的身份、托管调用目标）抄到运算的属性上。
fn tagged(mut operation: MachineOperation, instruction: &DecodedInstruction) -> MachineOperation {
    if instruction.site == 0 && instruction.facts.is_none() {
        return operation;
    }

    if instruction.site != 0 {
        Arc::make_mut(&mut operation.attributes)
            .insert(Arc::from("site"), Arc::from(instruction.site.to_string()));
    }

    if let Some(facts) = &instruction.facts {
        for (key, value) in facts {
            Arc::make_mut(&mut operation.attributes)
                .insert(Arc::from(key.as_str()), Arc::from(value.as_str()));
        }
    }

    operation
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
