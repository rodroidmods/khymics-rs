//! Port of `Khymics.Decompiler/Disassembly/X64/X64Lifter.cs`.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    ControlFlowEdge, ControlFlowEdgeKind, MachineBasicBlock, MachineMethod, MachineOpcode,
    MachineOperation,
};
use khymics_core::model::diagnostics::{DecompilerDiagnostic, DiagnosticSeverity};
use khymics_core::model::{MethodKey, TargetAbi, TargetArchitecture};

use super::super::arm64_control_flow_graph::{
    Arm64BasicBlock, Arm64ControlFlowEdge, Arm64ControlFlowEdgeKind, Arm64ControlFlowGraph,
    ControlFlowGraphOptions,
};
use super::super::decided_branches::DecidedBranches;
use super::super::instruction_model::{
    DecodedInstruction, DecoderDiagnosticSeverity, InstructionDecodeResult, OperandKind, Register,
    RegisterClass,
};
use super::super::instruction_substitution::InstructionSubstitutions;
use super::super::method_boundaries::IMethodBoundaryProvider;
use super::super::tail_unmerging::{TailUnmergePlan, TailUnmerging};
use super::abi::{X64Abi, X64AbiSpec};
use super::cfg::X64ControlFlowGraphBuilder;
use super::flow::{X64FlowKind, X64InstructionFlowClassifier};
use super::lift_context::X64LiftContext;
use super::lift_semantics::X64LiftSemantics;
use super::register_model::{canonical_name, gpr, gpr32, gpr64};

/// C# `MachineLiftOptions` plus the x64 graph options.
pub struct X64LiftOptions {
    pub abi: Option<TargetAbi>,
    pub boundaries: Option<Arc<dyn IMethodBoundaryProvider>>,
    pub graph_options: Option<ControlFlowGraphOptions>,
    pub unmerge: Vec<TailUnmergePlan>,
    pub returns_void: bool,
}

impl Default for X64LiftOptions {
    fn default() -> Self {
        Self {
            abi: None,
            boundaries: None,
            graph_options: None,
            unmerge: Vec::new(),
            returns_void: false,
        }
    }
}

impl X64LiftOptions {
    pub fn new() -> Self {
        Self::default()
    }
}

pub struct X64Lifter {
    abi: X64Abi,
    default_abi: TargetAbi,
    graph_builder: X64ControlFlowGraphBuilder,
}

impl X64Lifter {
    pub fn new(abi: Option<X64Abi>) -> Self {
        let abi = abi.unwrap_or_else(X64Abi::sysv);
        let default_abi = abi.abi().clone();
        Self {
            abi,
            default_abi,
            graph_builder: X64ControlFlowGraphBuilder::new(),
        }
    }

    pub fn with_target_abi(abi: TargetAbi) -> Self {
        Self::new(Some(X64Abi::new(&abi)))
    }

    pub fn with_graph_builder(
        graph_builder: Option<X64ControlFlowGraphBuilder>,
        default_abi: Option<TargetAbi>,
    ) -> Self {
        let default_abi = default_abi.unwrap_or_else(TargetAbi::sysv_x64);
        Self {
            abi: X64Abi::new(&default_abi),
            default_abi,
            graph_builder: graph_builder.unwrap_or_default(),
        }
    }

    pub fn abi(&self) -> &X64Abi {
        &self.abi
    }

    pub fn classify_instruction(&self, instruction: &DecodedInstruction) -> &'static str {
        match X64InstructionFlowClassifier::new().classify(instruction) {
            X64FlowKind::Normal => "next",
            X64FlowKind::Conditional => "conditional_branch",
            X64FlowKind::DirectBranch | X64FlowKind::IndirectBranch => "branch",
            X64FlowKind::DirectCall | X64FlowKind::IndirectCall => "call",
            X64FlowKind::Return => "return",
            X64FlowKind::Trap => "trap",
        }
    }

    pub fn lift_decoded(
        &self,
        method: MethodKey,
        entry_address: u64,
        decoded: &InstructionDecodeResult,
        options: Option<&X64LiftOptions>,
    ) -> MachineMethod {
        let result = self.lift(method, entry_address, &decoded.instructions, options);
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

    pub fn lift(
        &self,
        method: MethodKey,
        entry_address: u64,
        instructions: &[DecodedInstruction],
        options: Option<&X64LiftOptions>,
    ) -> MachineMethod {
        let owned_options;
        let options = match options {
            Some(options) => options,
            None => {
                owned_options = X64LiftOptions::default();
                &owned_options
            }
        };
        let effective_abi = options
            .abi
            .clone()
            .unwrap_or_else(|| self.default_abi.clone());
        assert_eq!(
            effective_abi.architecture,
            TargetArchitecture::X64,
            "X64Lifter 不支持架构 {:?}。",
            effective_abi.architecture
        );

        let mut method_instructions: Vec<DecodedInstruction> = instructions.to_vec();
        if let Some(provider) = options.boundaries.as_deref() {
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

        let mut machine = MachineMethod::new(method, entry_address, effective_abi.clone());
        machine.decoded_instruction_count = method_instructions.len() as i32;
        if method_instructions.is_empty() {
            machine
                .diagnostics
                .error("X64LIFT002", "方法边界内没有可提升指令。", Some(entry_address));
            return machine;
        }

        let graph_options = options.graph_options.as_ref();
        let mut graph = self.graph_builder.build(
            &method_instructions,
            Some(entry_address),
            options.boundaries.as_deref(),
            graph_options,
        );
        if let Some(dead) = DecidedBranches::dead(&graph) {
            if !dead.is_empty() {
                method_instructions
                    .retain(|instruction| !dead.contains(&instruction.address));
                machine.decoded_instruction_count = method_instructions.len() as i32;
                graph = self.graph_builder.build(
                    &method_instructions,
                    Some(entry_address),
                    options.boundaries.as_deref(),
                    graph_options,
                );
            }
        }

        if !options.unmerge.is_empty() {
            let before: i32 = graph
                .blocks
                .iter()
                .flat_map(|block| block.instructions.iter())
                .map(operations)
                .sum();
            let registry = graph_options.and_then(|options| options.jump_table_registry.as_ref());
            graph = TailUnmerging::apply(graph, &options.unmerge, registry);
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

        let is_win64 = X64AbiSpec::from_abi(&effective_abi).is_win64();
        let needed_out_masks = compute_cross_block_needed_read_masks(&graph, is_win64);
        let (incoming_defined_widths, incoming_max_widths, method_seed_widths) =
            compute_cross_block_gpr_widths_and_seeds(&graph, is_win64, &needed_out_masks);
        let mut initial_live_in_read_widths = [0i32; 16];
        let mut future_read_widths = [0i32; 16];
        let mut context = X64LiftContext::new(machine, options.returns_void);
        context.set_method_seed_widths(Some(&method_seed_widths[..]));

        for source_block in &graph.blocks {
            compute_initial_live_in_read_widths(
                &source_block.instructions,
                is_win64,
                &mut initial_live_in_read_widths,
            );
            let block_needed_out = needed_out_masks.get(&source_block.id);
            let incoming_def = incoming_defined_widths.get(&source_block.id);
            let incoming_max = incoming_max_widths.get(&source_block.id);
            context.begin_block(
                incoming_def.map(|widths| &widths[..]),
                incoming_max.map(|widths| &widths[..]),
                Some(&initial_live_in_read_widths[..]),
            );

            let mut target_block = MachineBasicBlock::new(source_block.id, source_block.start_address);
            let length = source_block.instructions.len();
            for index in 0..length {
                let outgoing: &[Arm64ControlFlowEdge] = if index == length - 1 {
                    &source_block.successors
                } else {
                    &[]
                };
                let instruction = &source_block.instructions[index];
                compute_intra_block_future_read_widths(
                    &source_block.instructions,
                    index,
                    is_win64,
                    block_needed_out,
                    &mut future_read_widths,
                );
                context.set_pending_future_read_widths(Some(&future_read_widths[..]));
                context.current_address = instruction.address;
                let operation = X64LiftSemantics::lift(&mut context, instruction, outgoing);
                let operation = tagged(operation, instruction);

                for micro_op in context.drain_pre_operations() {
                    target_block.add(micro_op);
                }

                let warn = operation.opcode == MachineOpcode::Opaque
                    && !is_pure_or_fence_opaque(&operation);
                let mnemonic = operation.mnemonic.clone();
                let address = operation.address;
                target_block.add(operation);
                for micro_op in context.drain_post_operations() {
                    target_block.add(micro_op);
                }

                if warn {
                    context.method.diagnostics.warn(
                        "X64LIFT003",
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

        let accounted: i32 = context
            .method
            .blocks
            .values()
            .map(|block| {
                block
                    .operations
                    .iter()
                    .filter(|operation| operation.instruction_size > 0)
                    .count() as i32
            })
            .sum();
        if context.method.decoded_instruction_count != accounted {
            let decoded_count = context.method.decoded_instruction_count;
            context.method.diagnostics.error(
                "X64LIFT001",
                format!("解码 {decoded_count} 条，Machine IR 仅记账 {accounted} 条。"),
                Some(entry_address),
            );
        }

        context.into_method()
    }
}

fn operations(instruction: &DecodedInstruction) -> i32 {
    1 + instruction.prelude.len() as i32
}

fn is_pure_or_fence_opaque(operation: &MachineOperation) -> bool {
    operation
        .attributes
        .get("memory.effects")
        .map(|value| &**value)
        == Some("none")
        || operation.attributes.contains_key("memory-fence")
}

fn tagged(mut operation: MachineOperation, instruction: &DecodedInstruction) -> MachineOperation {
    if instruction.site == 0 && instruction.facts.is_none() {
        return operation;
    }

    if instruction.site != 0 {
        Arc::make_mut(&mut operation.attributes)
            .insert(Arc::from("site"), Arc::from(instruction.site.to_string()));
    }

    if let Some(facts) = instruction.facts.as_ref() {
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

fn is_followed_edge(kind: Arm64ControlFlowEdgeKind) -> bool {
    !matches!(
        kind,
        Arm64ControlFlowEdgeKind::Return
            | Arm64ControlFlowEdgeKind::DirectCall
            | Arm64ControlFlowEdgeKind::IndirectCall
            | Arm64ControlFlowEdgeKind::TailCall
    )
}

fn mask_to_width(mask: u64) -> i32 {
    if mask == 0 {
        0
    } else if mask & !0xFFu64 == 0 {
        8
    } else if mask & !0xFFFFu64 == 0 {
        16
    } else if mask & !0xFFFF_FFFFu64 == 0 {
        32
    } else {
        64
    }
}

fn compute_rpo_and_reachable(
    graph: &Arm64ControlFlowGraph,
) -> (
    Vec<Arm64BasicBlock>,
    HashSet<khymics_core::ir::BlockId>,
    HashMap<khymics_core::ir::BlockId, Vec<khymics_core::ir::BlockId>>,
) {
    let block_map: HashMap<khymics_core::ir::BlockId, &Arm64BasicBlock> =
        graph.blocks.iter().map(|block| (block.id, block)).collect();
    let mut preds: HashMap<khymics_core::ir::BlockId, Vec<khymics_core::ir::BlockId>> =
        HashMap::with_capacity(graph.blocks.len());
    for block in &graph.blocks {
        preds.insert(block.id, Vec::new());
    }

    let mut rpo: Vec<Arm64BasicBlock> = Vec::with_capacity(graph.blocks.len());
    let mut reachable: HashSet<khymics_core::ir::BlockId> = HashSet::new();
    let mut stack: Vec<(khymics_core::ir::BlockId, usize)> = Vec::new();
    if block_map.contains_key(&graph.entry_block) {
        reachable.insert(graph.entry_block);
        stack.push((graph.entry_block, 0));
        while let Some((cur_id, edge_idx)) = stack.pop() {
            let cur = block_map[&cur_id];
            if edge_idx < cur.successors.len() {
                stack.push((cur_id, edge_idx + 1));
                let edge = &cur.successors[edge_idx];
                if is_followed_edge(edge.kind) {
                    if let Some(target) = edge.target {
                        if block_map.contains_key(&target) && reachable.insert(target) {
                            stack.push((target, 0));
                        }
                    }
                }
            } else {
                rpo.push((*cur).clone());
            }
        }
        rpo.reverse();
    }

    for block in &graph.blocks {
        if !reachable.contains(&block.id) {
            continue;
        }
        for edge in &block.successors {
            if is_followed_edge(edge.kind) {
                if let Some(target) = edge.target {
                    if let Some(pred_list) = preds.get_mut(&target) {
                        pred_list.push(block.id);
                    }
                }
            }
        }
    }

    for block in &graph.blocks {
        if !reachable.contains(&block.id) {
            rpo.push(block.clone());
        }
    }

    (rpo, reachable, preds)
}

fn compute_cross_block_needed_read_masks(
    graph: &Arm64ControlFlowGraph,
    is_win64: bool,
) -> HashMap<khymics_core::ir::BlockId, [u64; 16]> {
    let (rpo, _reachable, _preds) = compute_rpo_and_reachable(graph);
    let mut needed_in: HashMap<khymics_core::ir::BlockId, [u64; 16]> = HashMap::new();
    let mut needed_out: HashMap<khymics_core::ir::BlockId, [u64; 16]> = HashMap::new();
    for block in &graph.blocks {
        needed_in.insert(block.id, [0; 16]);
        needed_out.insert(block.id, [0; 16]);
    }

    let mut post_order = rpo;
    post_order.reverse();

    let mut temp_in = [0u64; 16];
    let mut changed = true;
    while changed {
        changed = false;
        for block in &post_order {
            let mut temp_out = [0u64; 16];
            for edge in &block.successors {
                if is_followed_edge(edge.kind) {
                    if let Some(target) = edge.target {
                        if let Some(succ_in) = needed_in.get(&target) {
                            for r in 0..16 {
                                if r != 4 {
                                    temp_out[r] |= succ_in[r];
                                }
                            }
                        }
                    }
                }
            }

            {
                let cur_out = needed_out.get_mut(&block.id).unwrap();
                for r in 0..16 {
                    if cur_out[r] != temp_out[r] {
                        cur_out[r] = temp_out[r];
                        changed = true;
                    }
                }
            }

            temp_in = temp_out;
            for i in (0..block.instructions.len()).rev() {
                let instruction = &block.instructions[i];
                let mut write_masks = [0u64; 16];
                let mut write_widths = [0i32; 16];
                let mut write_high = [false; 16];
                let mut unused_narrow = false;
                collect_written_gprs(
                    instruction,
                    is_win64,
                    &mut write_masks,
                    &mut write_widths,
                    &mut write_high,
                    &mut unused_narrow,
                );
                for r in 0..16 {
                    if r == 4 || write_masks[r] == 0 {
                        continue;
                    }
                    temp_in[r] = if write_masks[r] == u64::MAX {
                        0
                    } else {
                        temp_in[r] & !write_masks[r]
                    };
                }

                let mut read_masks = [0u64; 16];
                let mut read_widths = [0i32; 16];
                collect_read_gprs(instruction, &mut read_masks, &mut read_widths);
                for r in 0..16 {
                    if r != 4 && read_masks[r] != 0 {
                        temp_in[r] |= read_masks[r];
                    }
                }
            }

            let cur_in = needed_in.get_mut(&block.id).unwrap();
            for r in 0..16 {
                if cur_in[r] != temp_in[r] {
                    cur_in[r] = temp_in[r];
                    changed = true;
                }
            }
        }
    }

    needed_out
}

#[allow(clippy::type_complexity)]
fn compute_cross_block_gpr_widths_and_seeds(
    graph: &Arm64ControlFlowGraph,
    is_win64: bool,
    needed_out_masks: &HashMap<khymics_core::ir::BlockId, [u64; 16]>,
) -> (
    HashMap<khymics_core::ir::BlockId, [i32; 16]>,
    HashMap<khymics_core::ir::BlockId, [i32; 16]>,
    [i32; 16],
) {
    let (rpo, reachable, preds) = compute_rpo_and_reachable(graph);

    let mut in_def_widths: HashMap<khymics_core::ir::BlockId, [i32; 16]> = HashMap::new();
    let mut in_max_widths: HashMap<khymics_core::ir::BlockId, [i32; 16]> = HashMap::new();
    let mut in_all_defined: HashMap<khymics_core::ir::BlockId, [bool; 16]> = HashMap::new();
    let mut out_widths: HashMap<khymics_core::ir::BlockId, [i32; 16]> = HashMap::new();
    let mut out_defined: HashMap<khymics_core::ir::BlockId, [bool; 16]> = HashMap::new();
    let mut block_initial_read_widths: HashMap<khymics_core::ir::BlockId, [i32; 16]> =
        HashMap::new();

    for block in &graph.blocks {
        in_def_widths.insert(block.id, [0; 16]);
        in_max_widths.insert(block.id, [0; 16]);
        let mut init_all_def = [false; 16];
        let mut init_out_def = [false; 16];
        if block.id != graph.entry_block
            && reachable.contains(&block.id)
            && preds.get(&block.id).is_some_and(|list| !list.is_empty())
        {
            init_all_def = [true; 16];
            init_out_def = [true; 16];
            init_all_def[4] = false;
            init_out_def[4] = false;
        }
        in_all_defined.insert(block.id, init_all_def);
        out_widths.insert(block.id, [0; 16]);
        out_defined.insert(block.id, init_out_def);
        let mut init_reads = [0i32; 16];
        compute_initial_live_in_read_widths(&block.instructions, is_win64, &mut init_reads);
        block_initial_read_widths.insert(block.id, init_reads);
    }

    let mut method_seed_widths = [0i32; 16];
    let mut temp_in_max = [0i32; 16];
    let mut temp_in_def = [0i32; 16];
    let mut temp_in_all_def = [false; 16];
    let mut temp_out_w = [0i32; 16];
    let mut temp_out_def = [false; 16];
    let mut block_seed_w = [0i32; 16];

    for _seed_iter in 0..8 {
        for block in &graph.blocks {
            in_def_widths.insert(block.id, [0; 16]);
            in_max_widths.insert(block.id, [0; 16]);
            out_widths.insert(block.id, [0; 16]);
            let is_optimistic = block.id != graph.entry_block
                && reachable.contains(&block.id)
                && preds.get(&block.id).is_some_and(|list| !list.is_empty());
            let mut all_def = [is_optimistic; 16];
            let mut out_def = [is_optimistic; 16];
            all_def[4] = false;
            out_def[4] = false;
            in_all_defined.insert(block.id, all_def);
            out_defined.insert(block.id, out_def);
        }

        let mut changed = true;
        while changed {
            changed = false;
            for block in &rpo {
                temp_in_max = [0; 16];
                temp_in_def = [0; 16];
                let can_be_all_def = block.id != graph.entry_block
                    && reachable.contains(&block.id)
                    && preds.get(&block.id).is_some_and(|list| !list.is_empty());
                temp_in_all_def = [can_be_all_def; 16];
                temp_in_all_def[4] = false;

                if let Some(pred_list) = preds.get(&block.id) {
                    for pred in pred_list {
                        let pred_out = out_widths[pred];
                        let pred_def = out_defined[pred];
                        for r in 0..16 {
                            if r == 4 {
                                continue;
                            }
                            if !pred_def[r] {
                                temp_in_all_def[r] = false;
                            }
                            if pred_out[r] > temp_in_max[r] {
                                temp_in_max[r] = pred_out[r];
                            }
                        }
                    }
                }

                for r in 0..16 {
                    temp_in_def[r] = if temp_in_all_def[r] {
                        temp_in_max[r]
                    } else {
                        0
                    };
                }

                {
                    let cur_in_def = in_def_widths.get_mut(&block.id).unwrap();
                    let cur_in_max = in_max_widths.get_mut(&block.id).unwrap();
                    let cur_in_all_def = in_all_defined.get_mut(&block.id).unwrap();
                    for r in 0..16 {
                        if cur_in_def[r] != temp_in_def[r]
                            || cur_in_max[r] != temp_in_max[r]
                            || cur_in_all_def[r] != temp_in_all_def[r]
                        {
                            cur_in_def[r] = temp_in_def[r];
                            cur_in_max[r] = temp_in_max[r];
                            cur_in_all_def[r] = temp_in_all_def[r];
                            changed = true;
                        }
                    }
                }

                let init_reads = block_initial_read_widths[&block.id];
                simulate_block_gpr_state(
                    block,
                    is_win64,
                    needed_out_masks.get(&block.id),
                    &temp_in_all_def,
                    &temp_in_def,
                    &temp_in_max,
                    &init_reads,
                    &method_seed_widths,
                    &mut temp_out_w,
                    &mut temp_out_def,
                    &mut block_seed_w,
                );

                {
                    let cur_out_w = out_widths.get_mut(&block.id).unwrap();
                    let cur_out_def = out_defined.get_mut(&block.id).unwrap();
                    for r in 0..16 {
                        if cur_out_w[r] != temp_out_w[r] || cur_out_def[r] != temp_out_def[r] {
                            cur_out_w[r] = temp_out_w[r];
                            cur_out_def[r] = temp_out_def[r];
                            changed = true;
                        }
                    }
                }
            }
        }

        let mut next_seed_widths = method_seed_widths;
        for block in &graph.blocks {
            let all_def = in_all_defined[&block.id];
            let in_def = in_def_widths[&block.id];
            let in_max = in_max_widths[&block.id];
            let init_reads = block_initial_read_widths[&block.id];
            simulate_block_gpr_state(
                block,
                is_win64,
                needed_out_masks.get(&block.id),
                &all_def,
                &in_def,
                &in_max,
                &init_reads,
                &method_seed_widths,
                &mut temp_out_w,
                &mut temp_out_def,
                &mut block_seed_w,
            );

            for r in 0..16 {
                if r != 4 && block_seed_w[r] > next_seed_widths[r] {
                    next_seed_widths[r] = block_seed_w[r];
                }
            }
        }

        let mut seeds_changed = false;
        for r in 0..16 {
            if next_seed_widths[r] != method_seed_widths[r] {
                method_seed_widths[r] = next_seed_widths[r];
                seeds_changed = true;
            }
        }

        if !seeds_changed {
            break;
        }
    }

    (in_def_widths, in_max_widths, method_seed_widths)
}

#[allow(clippy::too_many_arguments)]
fn simulate_block_gpr_state(
    block: &Arm64BasicBlock,
    is_win64: bool,
    block_needed_out: Option<&[u64; 16]>,
    in_all_defined: &[bool; 16],
    in_def_widths: &[i32; 16],
    in_max_widths: &[i32; 16],
    init_read_widths: &[i32; 16],
    method_seed_widths: &[i32; 16],
    out_widths: &mut [i32; 16],
    out_defined: &mut [bool; 16],
    block_seed_widths: &mut [i32; 16],
) {
    out_widths[..].copy_from_slice(&in_max_widths[..]);
    out_defined[..].copy_from_slice(&in_all_defined[..]);
    block_seed_widths[..].fill(0);

    let mut seeded = [false; 16];
    let mut cur_reg_widths = [0i32; 16];
    let mut future_read_widths = [0i32; 16];
    let classifier = X64InstructionFlowClassifier::new();
    let instructions = &block.instructions;

    for (index, instruction) in instructions.iter().enumerate() {
        let flow = classifier.classify(instruction);
        let is_tail_call = index == instructions.len().saturating_sub(1)
            && matches!(flow, X64FlowKind::DirectBranch | X64FlowKind::IndirectBranch)
            && block
                .successors
                .iter()
                .any(|edge| edge.kind == Arm64ControlFlowEdgeKind::TailCall);

        if matches!(
            flow,
            X64FlowKind::DirectCall | X64FlowKind::IndirectCall | X64FlowKind::Return
        ) || is_tail_call
        {
            if flow == X64FlowKind::Return {
                // ReturnCandidateRegisters: rax (0), plus rdx (2) on SysV.
                if !seeded[0] {
                    block_seed_widths[0] = block_seed_widths[0].max(64);
                }
                if !is_win64 && !seeded[2] {
                    block_seed_widths[2] = block_seed_widths[2].max(64);
                }
            } else {
                // CallArgumentRegisters: Win64 = rcx(1), rdx(2), r8(8), r9(9);
                // SysV = rdi(7), rsi(6), rdx(2), rcx(1), r8(8), r9(9).
                let arg_regs: &[usize] = if is_win64 {
                    &[1usize, 2, 8, 9][..]
                } else {
                    &[7usize, 6, 2, 1, 8, 9][..]
                };
                for &ar in arg_regs {
                    if !seeded[ar] {
                        block_seed_widths[ar] = block_seed_widths[ar].max(64);
                    }
                }

                if flow == X64FlowKind::IndirectCall
                    || (is_tail_call && flow == X64FlowKind::IndirectBranch)
                {
                    let mut read_masks = [0u64; 16];
                    let mut read_widths = [0i32; 16];
                    collect_read_gprs(instruction, &mut read_masks, &mut read_widths);
                    for r in 0..16 {
                        if r == 4 || read_masks[r] == 0 || seeded[r] {
                            continue;
                        }
                        seeded[r] = true;
                        let width = if in_all_defined[r] {
                            in_def_widths[r]
                        } else {
                            read_widths[r].max(
                                in_max_widths[r].max(
                                    init_read_widths[r].max(method_seed_widths[r]),
                                ),
                            )
                        };
                        block_seed_widths[r] = block_seed_widths[r].max(width);
                        cur_reg_widths[r] = width;
                    }
                }

                if matches!(flow, X64FlowKind::DirectCall | X64FlowKind::IndirectCall) {
                    out_defined[0] = true;
                    out_widths[0] = 64;
                    seeded[0] = true;
                    cur_reg_widths[0] = 64;
                    if !is_win64 {
                        out_defined[2] = true;
                        out_widths[2] = 64;
                        seeded[2] = true;
                        cur_reg_widths[2] = 64;
                    } else {
                        out_defined[2] = false;
                        out_widths[2] = 64;
                        seeded[2] = true;
                        cur_reg_widths[2] = 64;
                    }

                    out_defined[1] = false;
                    out_widths[1] = 64;
                    seeded[1] = true;
                    cur_reg_widths[1] = 64;
                    if !is_win64 {
                        out_defined[6] = false;
                        out_widths[6] = 64;
                        seeded[6] = true;
                        cur_reg_widths[6] = 64;
                        out_defined[7] = false;
                        out_widths[7] = 64;
                        seeded[7] = true;
                        cur_reg_widths[7] = 64;
                    }

                    out_defined[8] = false;
                    out_widths[8] = 64;
                    seeded[8] = true;
                    cur_reg_widths[8] = 64;
                    out_defined[9] = false;
                    out_widths[9] = 64;
                    seeded[9] = true;
                    cur_reg_widths[9] = 64;
                    out_defined[10] = false;
                    out_widths[10] = 64;
                    seeded[10] = true;
                    cur_reg_widths[10] = 64;
                    out_defined[11] = false;
                    out_widths[11] = 64;
                    seeded[11] = true;
                    cur_reg_widths[11] = 64;
                }
            }

            continue;
        }

        let mut read_masks = [0u64; 16];
        let mut read_widths = [0i32; 16];
        collect_read_gprs(instruction, &mut read_masks, &mut read_widths);
        for r in 0..16 {
            if r == 4 || read_masks[r] == 0 || seeded[r] {
                continue;
            }

            seeded[r] = true;
            let is_high_read = read_masks[r] == 0xFF00;
            if in_all_defined[r] {
                let width = in_def_widths[r];
                block_seed_widths[r] = block_seed_widths[r].max(width);
                cur_reg_widths[r] = width;
            } else {
                let min_w = if is_high_read { 16 } else { read_widths[r] };
                let width = min_w.max(
                    in_max_widths[r]
                        .max(init_read_widths[r].max(method_seed_widths[r])),
                );
                block_seed_widths[r] = block_seed_widths[r].max(width);
                cur_reg_widths[r] = width;
            }
        }

        let mut mnemonic = instruction.normalized_mnemonic();
        if let Some(rest) = mnemonic.strip_prefix("lock ").map(|rest| rest.to_string()) {
            mnemonic = rest;
        }

        if matches!(mnemonic.as_str(), "idiv" | "div")
            && infer_instruction_width_bits(instruction) == 8
        {
            out_defined[0] = true;
            out_widths[0] = out_widths[0].max(16);
            continue;
        }

        let mut write_masks = [0u64; 16];
        let mut write_widths = [0i32; 16];
        let mut write_high = [false; 16];
        let mut has_narrow = false;
        collect_written_gprs(
            instruction,
            is_win64,
            &mut write_masks,
            &mut write_widths,
            &mut write_high,
            &mut has_narrow,
        );
        if has_narrow {
            compute_intra_block_future_read_widths(
                instructions,
                index,
                is_win64,
                block_needed_out,
                &mut future_read_widths,
            );
        } else {
            future_read_widths = [0; 16];
        }

        for r in 0..16 {
            if r == 4 || write_masks[r] == 0 {
                continue;
            }

            let reg_w = write_widths[r];
            let is_high = write_high[r];
            if write_masks[r] == u64::MAX {
                out_defined[r] = true;
                out_widths[r] = reg_w;
                seeded[r] = true;
                cur_reg_widths[r] = reg_w;
            } else {
                let cur_live = if seeded[r] { cur_reg_widths[r] } else { 0 };
                let in_def_w = if in_all_defined[r] { in_def_widths[r] } else { 0 };
                let fut_w = future_read_widths[r];
                let seed_w = if cur_live == 0 && in_def_w == 0 {
                    method_seed_widths[r]
                } else {
                    0
                };
                let base_w = if cur_live > 0 {
                    cur_live
                } else {
                    in_def_w.max(in_max_widths[r].max(seed_w))
                };
                let capped_fut = if (cur_live == 32 || (cur_live == 0 && in_def_w == 32))
                    && fut_w > 32
                {
                    32
                } else {
                    fut_w
                };
                let wide_w = if is_high {
                    16.max(base_w.max(capped_fut))
                } else {
                    base_w.max(capped_fut)
                };

                if is_high || wide_w > reg_w {
                    if !seeded[r] {
                        let created_seed = if in_def_w > 0 && in_def_w < wide_w {
                            in_def_w
                        } else {
                            wide_w
                        };
                        block_seed_widths[r] = block_seed_widths[r].max(created_seed);
                    }

                    seeded[r] = true;
                    cur_reg_widths[r] = wide_w;
                    out_defined[r] = true;
                    out_widths[r] = wide_w;
                } else {
                    seeded[r] = true;
                    cur_reg_widths[r] = reg_w;
                    out_defined[r] = true;
                    out_widths[r] = reg_w;
                }
            }
        }
    }
}

fn compute_initial_live_in_read_widths(
    instructions: &[DecodedInstruction],
    is_win64: bool,
    initial_read_widths: &mut [i32; 16],
) {
    initial_read_widths[..].fill(0);
    let mut killed_masks = [0u64; 16];

    for instruction in instructions {
        let mut read_masks = [0u64; 16];
        let mut read_widths = [0i32; 16];
        collect_read_gprs(instruction, &mut read_masks, &mut read_widths);

        for r in 0..16 {
            if r == 4 || killed_masks[r] == u64::MAX {
                continue;
            }

            if read_masks[r] != 0
                && (read_masks[r] & !killed_masks[r]) != 0
                && read_widths[r] > initial_read_widths[r]
            {
                initial_read_widths[r] = read_widths[r];
            }
        }

        let mut write_masks = [0u64; 16];
        let mut write_widths = [0i32; 16];
        let mut write_high = [false; 16];
        let mut unused = false;
        collect_written_gprs(
            instruction,
            is_win64,
            &mut write_masks,
            &mut write_widths,
            &mut write_high,
            &mut unused,
        );
        for r in 0..16 {
            if r == 4 || killed_masks[r] == u64::MAX || write_masks[r] == 0 {
                continue;
            }

            killed_masks[r] = if write_masks[r] == u64::MAX {
                u64::MAX
            } else {
                killed_masks[r] | write_masks[r]
            };
        }
    }
}

fn compute_intra_block_future_read_widths(
    instructions: &[DecodedInstruction],
    index: usize,
    is_win64: bool,
    block_needed_out: Option<&[u64; 16]>,
    future_read_widths: &mut [i32; 16],
) {
    future_read_widths[..].fill(0);
    let current = &instructions[index];
    let mut initial_masks = [0u64; 16];
    let mut initial_widths = [0i32; 16];
    let mut initial_high = [false; 16];
    let mut has_narrow_write = false;
    collect_written_gprs(
        current,
        is_win64,
        &mut initial_masks,
        &mut initial_widths,
        &mut initial_high,
        &mut has_narrow_write,
    );
    if !has_narrow_write {
        return;
    }

    for r in 0..16 {
        if r == 4 || initial_masks[r] == 0 || initial_masks[r] == u64::MAX {
            continue;
        }

        let mut written_mask = initial_masks[r];
        let mut killed_later_mask = 0u64;
        for next in instructions.iter().skip(index + 1) {
            let mut read_masks = [0u64; 16];
            let mut read_widths = [0i32; 16];
            collect_read_gprs(next, &mut read_masks, &mut read_widths);
            if read_masks[r] != 0
                && (read_masks[r] & !written_mask) != 0
                && read_widths[r] > future_read_widths[r]
            {
                future_read_widths[r] = read_widths[r];
            }

            let mut later_write_masks = [0u64; 16];
            let mut later_write_widths = [0i32; 16];
            let mut later_write_high = [false; 16];
            let mut unused = false;
            collect_written_gprs(
                next,
                is_win64,
                &mut later_write_masks,
                &mut later_write_widths,
                &mut later_write_high,
                &mut unused,
            );
            if later_write_masks[r] == u64::MAX {
                killed_later_mask = u64::MAX;
                break;
            }

            written_mask |= later_write_masks[r];
            killed_later_mask |= later_write_masks[r];
        }

        if let Some(block_needed_out) = block_needed_out {
            if killed_later_mask != u64::MAX {
                let live_across_exit_mask = block_needed_out[r] & !killed_later_mask;
                let cross_block_w = mask_to_width(live_across_exit_mask);
                if cross_block_w > future_read_widths[r] {
                    future_read_widths[r] = cross_block_w;
                }
            }
        }
    }
}

fn write_mask_for_register(register: &Register) -> u64 {
    if register.width >= 32 {
        u64::MAX
    } else if register.width == 16 {
        0xFFFF
    } else if register.width == 8
        && register.element_index == Some(1)
        && register.element_width == 8
    {
        0xFF00
    } else {
        0xFF
    }
}

fn record_reg(
    register: &Register,
    masks: &mut [u64; 16],
    widths: &mut [i32; 16],
    is_high_bytes: &mut [bool; 16],
    has_narrow_write: &mut bool,
) {
    if register.class != RegisterClass::GeneralPurpose
        || !(0..16).contains(&register.index)
        || register.index == 4
    {
        return;
    }

    let index = register.index as usize;
    let mask = write_mask_for_register(register);
    masks[index] |= mask;
    if register.width > widths[index] {
        widths[index] = register.width;
    }

    if register.element_index == Some(1) && register.element_width == 8 {
        is_high_bytes[index] = true;
    }

    if mask != u64::MAX {
        *has_narrow_write = true;
    }
}

fn collect_written_gprs(
    instruction: &DecodedInstruction,
    is_win64: bool,
    masks: &mut [u64; 16],
    widths: &mut [i32; 16],
    is_high_bytes: &mut [bool; 16],
    has_narrow_write: &mut bool,
) {
    let flow = X64InstructionFlowClassifier::new().classify(instruction);
    if matches!(flow, X64FlowKind::DirectCall | X64FlowKind::IndirectCall) {
        masks[0] = u64::MAX;
        widths[0] = 64;
        masks[1] = u64::MAX;
        widths[1] = 64;
        masks[2] = u64::MAX;
        widths[2] = 64;
        if !is_win64 {
            masks[6] = u64::MAX;
            widths[6] = 64;
            masks[7] = u64::MAX;
            widths[7] = 64;
        }
        masks[8] = u64::MAX;
        widths[8] = 64;
        masks[9] = u64::MAX;
        widths[9] = 64;
        masks[10] = u64::MAX;
        widths[10] = 64;
        masks[11] = u64::MAX;
        widths[11] = 64;
        return;
    }

    if flow != X64FlowKind::Normal {
        return;
    }

    let mut mnemonic = instruction.normalized_mnemonic();
    if let Some(rest) = mnemonic.strip_prefix("lock ").map(|rest| rest.to_string()) {
        mnemonic = rest;
    }

    match mnemonic.as_str() {
        "leave" => {
            masks[5] = u64::MAX;
            widths[5] = 64;
            return;
        }
        "cbw" => {
            masks[0] |= 0xFFFF;
            widths[0] = widths[0].max(16);
            *has_narrow_write = true;
            return;
        }
        "cwde" => {
            masks[0] = u64::MAX;
            widths[0] = 32;
            return;
        }
        "cdqe" => {
            masks[0] = u64::MAX;
            widths[0] = 64;
            return;
        }
        "cwd" => {
            masks[2] |= 0xFFFF;
            widths[2] = widths[2].max(16);
            *has_narrow_write = true;
            return;
        }
        "cdq" => {
            masks[2] = u64::MAX;
            widths[2] = 32;
            return;
        }
        "cqo" => {
            masks[2] = u64::MAX;
            widths[2] = 64;
            return;
        }
        "idiv" | "div" => {
            let width = infer_instruction_width_bits(instruction);
            if width >= 32 {
                masks[0] = u64::MAX;
                widths[0] = width;
                masks[2] = u64::MAX;
                widths[2] = width;
            } else if width == 16 {
                masks[0] |= 0xFFFF;
                widths[0] = widths[0].max(16);
                masks[2] |= 0xFFFF;
                widths[2] = widths[2].max(16);
                *has_narrow_write = true;
            } else if width == 8 {
                masks[0] |= 0xFFFF;
                widths[0] = widths[0].max(16);
                *has_narrow_write = true;
            }
            return;
        }
        "cmpxchg8b" => {
            masks[0] = u64::MAX;
            widths[0] = 32;
            masks[2] = u64::MAX;
            widths[2] = 32;
            return;
        }
        "cmpxchg16b" => {
            masks[0] = u64::MAX;
            widths[0] = 64;
            masks[2] = u64::MAX;
            widths[2] = 64;
            return;
        }
        "cmpxchg" => {
            let width = infer_instruction_width_bits(instruction);
            if let Some(dst_reg) = instruction
                .operands
                .first()
                .and_then(|operand| operand.register.as_ref())
            {
                record_reg(dst_reg, masks, widths, is_high_bytes, has_narrow_write);
            }

            let acc_mask = if width >= 32 {
                u64::MAX
            } else if width == 16 {
                0xFFFF
            } else {
                0xFF
            };
            masks[0] |= acc_mask;
            if width > widths[0] {
                widths[0] = width;
            }
            if acc_mask != u64::MAX {
                *has_narrow_write = true;
            }
            return;
        }
        "xadd" | "xchg" => {
            if let Some(r0) = instruction
                .operands
                .first()
                .and_then(|operand| operand.register.as_ref())
            {
                record_reg(r0, masks, widths, is_high_bytes, has_narrow_write);
            }
            if let Some(r1) = instruction
                .operands
                .get(1)
                .and_then(|operand| operand.register.as_ref())
            {
                record_reg(r1, masks, widths, is_high_bytes, has_narrow_write);
            }
            return;
        }
        _ => {}
    }

    if !does_not_write_dst_reg(&mnemonic, instruction) {
        if let Some(dst) = instruction.operands.first().and_then(|operand| {
            if operand.kind == OperandKind::Register {
                operand.register.as_ref()
            } else {
                None
            }
        }) {
            record_reg(dst, masks, widths, is_high_bytes, has_narrow_write);
        }
    }
}

fn record_read(register: Option<&Register>, masks: &mut [u64; 16], widths: &mut [i32; 16]) {
    let Some(register) = register else {
        return;
    };
    if register.class != RegisterClass::GeneralPurpose
        || !(0..16).contains(&register.index)
        || register.index == 4
    {
        return;
    }

    let (mask, width) = if register.width == 8
        && register.element_index == Some(1)
        && register.element_width == 8
    {
        (0xFF00u64, 16)
    } else if register.width == 8 {
        (0xFFu64, 8)
    } else if register.width == 16 {
        (0xFFFFu64, 16)
    } else if register.width == 32 {
        (0xFFFF_FFFFu64, 32)
    } else {
        (u64::MAX, 64)
    };
    let index = register.index as usize;
    masks[index] |= mask;
    if width > widths[index] {
        widths[index] = width;
    }
}

fn collect_read_gprs(
    instruction: &DecodedInstruction,
    read_masks: &mut [u64; 16],
    read_widths: &mut [i32; 16],
) {
    let flow = X64InstructionFlowClassifier::new().classify(instruction);
    if matches!(flow, X64FlowKind::IndirectBranch | X64FlowKind::IndirectCall) {
        if let Some(operand) = instruction.operands.first() {
            if operand.kind == OperandKind::Register {
                record_read(operand.register.as_ref(), read_masks, read_widths);
            } else if operand.kind == OperandKind::Memory {
                if let Some(memory) = operand.memory.as_ref() {
                    record_read(memory.base.as_ref(), read_masks, read_widths);
                    record_read(memory.index.as_ref(), read_masks, read_widths);
                }
            }
        }
        return;
    }

    if flow != X64FlowKind::Normal {
        return;
    }

    let mut mnemonic = instruction.normalized_mnemonic();
    if let Some(rest) = mnemonic.strip_prefix("lock ").map(|rest| rest.to_string()) {
        mnemonic = rest;
    }

    match mnemonic.as_str() {
        "leave" => {
            record_read(Some(&gpr64(5)), read_masks, read_widths);
            return;
        }
        "cbw" => {
            record_read(Some(&gpr(0, 8, true)), read_masks, read_widths);
            return;
        }
        "cwde" | "cwd" => {
            record_read(Some(&gpr(0, 16, true)), read_masks, read_widths);
            return;
        }
        "cdqe" | "cdq" => {
            record_read(Some(&gpr32(0)), read_masks, read_widths);
            return;
        }
        "cqo" => {
            record_read(Some(&gpr64(0)), read_masks, read_widths);
            return;
        }
        "idiv" | "div" => {
            let width = infer_instruction_width_bits(instruction);
            if width >= 16 {
                record_read(Some(&gpr(0, width, true)), read_masks, read_widths);
                record_read(Some(&gpr(2, width, true)), read_masks, read_widths);
            } else if width == 8 {
                record_read(Some(&gpr(0, 16, true)), read_masks, read_widths);
            }
        }
        "cmpxchg" => {
            record_read(
                Some(&gpr(0, infer_instruction_width_bits(instruction), true)),
                read_masks,
                read_widths,
            );
        }
        "cmpxchg8b" => {
            record_read(Some(&gpr32(0)), read_masks, read_widths);
            record_read(Some(&gpr32(2)), read_masks, read_widths);
            record_read(Some(&gpr32(1)), read_masks, read_widths);
            record_read(Some(&gpr32(3)), read_masks, read_widths);
        }
        "cmpxchg16b" => {
            record_read(Some(&gpr64(0)), read_masks, read_widths);
            record_read(Some(&gpr64(2)), read_masks, read_widths);
            record_read(Some(&gpr64(1)), read_masks, read_widths);
            record_read(Some(&gpr64(3)), read_masks, read_widths);
        }
        _ => {}
    }

    if is_self_xor_zero_idiom(&mnemonic, instruction) {
        return;
    }

    let skip_op0_reg = is_pure_write_dst(&mnemonic, instruction);
    for (index, operand) in instruction.operands.iter().enumerate() {
        if operand.kind == OperandKind::Memory {
            if let Some(memory) = operand.memory.as_ref() {
                record_read(memory.base.as_ref(), read_masks, read_widths);
                record_read(memory.index.as_ref(), read_masks, read_widths);
            }
        } else if operand.kind == OperandKind::Register && !(index == 0 && skip_op0_reg) {
            record_read(operand.register.as_ref(), read_masks, read_widths);
        }
    }
}

fn is_self_xor_zero_idiom(mnemonic: &str, instruction: &DecodedInstruction) -> bool {
    if mnemonic != "xor" || instruction.operands.len() < 2 {
        return false;
    }
    if instruction.operands[0].kind != OperandKind::Register
        || instruction.operands[1].kind != OperandKind::Register
    {
        return false;
    }
    let (Some(r0), Some(r1)) = (
        instruction.operands[0].register.as_ref(),
        instruction.operands[1].register.as_ref(),
    ) else {
        return false;
    };
    r0.width >= 32 && canonical_name(r0).eq_ignore_ascii_case(&canonical_name(r1))
}

fn is_pure_write_dst(mnemonic: &str, instruction: &DecodedInstruction) -> bool {
    if matches!(
        mnemonic,
        "mov"
            | "movabs"
            | "movzx"
            | "movsx"
            | "movsxd"
            | "lea"
            | "pop"
            | "movd"
            | "movq"
            | "cvtsi2ss"
            | "cvtsi2sd"
            | "vcvtsi2ss"
            | "vcvtsi2sd"
            | "cvtss2si"
            | "cvtsd2si"
            | "cvttss2si"
            | "cvttsd2si"
            | "vcvtss2si"
            | "vcvtsd2si"
            | "vcvttss2si"
            | "vcvttsd2si"
    ) || mnemonic.starts_with("set")
    {
        return true;
    }

    if mnemonic == "imul" && instruction.operands.len() >= 3 {
        return true;
    }

    is_self_xor_zero_idiom(mnemonic, instruction)
}

fn does_not_write_dst_reg(mnemonic: &str, instruction: &DecodedInstruction) -> bool {
    matches!(
        mnemonic,
        "cmp"
            | "test"
            | "ucomiss"
            | "ucomisd"
            | "comiss"
            | "comisd"
            | "vucomiss"
            | "vucomisd"
            | "vcomiss"
            | "vcomisd"
            | "push"
            | "ret"
            | "retf"
            | "iret"
            | "iretq"
            | "jmp"
            | "call"
            | "nop"
            | "pause"
            | "endbr64"
            | "lfence"
            | "mfence"
            | "sfence"
            | "ud2"
            | "int3"
            | "hlt"
            | "int"
            | "mul"
    ) || (mnemonic == "imul" && instruction.operands.len() == 1)
        || mnemonic.starts_with('j')
        || mnemonic.starts_with("loop")
}

fn infer_instruction_width_bits(instruction: &DecodedInstruction) -> i32 {
    if let Some(register) = instruction
        .operands
        .first()
        .and_then(|operand| operand.register.as_ref())
    {
        return register.width;
    }

    if let Some(register) = instruction
        .operands
        .get(1)
        .and_then(|operand| operand.register.as_ref())
    {
        return register.width;
    }

    if let Some(facts) = instruction.facts.as_ref() {
        if let Some(text) = facts.get("mem-size") {
            if let Ok(parsed) = text.parse::<i32>() {
                if parsed > 0 {
                    return parsed * 8;
                }
            }
        }
    }

    let text = instruction
        .operands
        .first()
        .and_then(|operand| operand.text.as_deref())
        .or(instruction.operand_text.as_deref())
        .unwrap_or("");
    let lower = text.to_ascii_lowercase();
    if lower.starts_with("byte ptr") {
        return 8;
    }
    if lower.starts_with("word ptr") {
        return 16;
    }
    if lower.starts_with("dword ptr") {
        return 32;
    }
    64
}
