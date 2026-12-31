//! AArch32 (A32 / T32) control-flow graph builder, producing the shared
//! `Arm64ControlFlowGraph` types.
//!
//! Differences from the arm64 builder (`control_flow_graph_builder.rs`):
//! - T32 instructions are 2 or 4 bytes long, so block partitioning uses each
//!   instruction's own `size`;
//! - IT-block instructions carry their condition on the instruction itself
//!   (`DecodedInstruction::condition`), so a predicated instruction is a
//!   conditional flow point;
//! - jump tables (`tbb` / `tbh`) are left as unresolved indirect branches
//!   (NOTE: table resolution for arm32 is not implemented yet);
//! - outlined thunks and call clones are not wired.

use std::collections::{BTreeMap, HashMap, HashSet};

use khymics_core::ir::BlockId;
use khymics_core::model::{DecompilerDiagnostic, DiagnosticSeverity};

use crate::binary::lsda_reader::LsdaCallSite;
use crate::disasm::exception_region_provider::EhFrameExceptionRegionProvider;

use super::super::arm64_control_flow_graph::{
    Arm64BasicBlock, Arm64ControlFlowEdge, Arm64ControlFlowEdgeKind, Arm64ControlFlowGraph,
    ControlFlowGraphOptions,
};
use super::super::arm64_instruction_classifier::Arm64FlowInstructionKind;
use super::super::arm64_jump_table_resolver::{DecodedJumpTable, ResolvedJumpTable};
use super::super::instruction_model::{DecodedInstruction, OperandKind};
use super::super::method_boundaries::{IMethodBoundaryProvider, MethodBoundary};
use super::classifier::Aarch32InstructionClassifier;

pub struct Aarch32ControlFlowGraphBuilder;

impl Default for Aarch32ControlFlowGraphBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl Aarch32ControlFlowGraphBuilder {
    pub fn new() -> Self {
        Self
    }

    pub fn build(
        &self,
        instructions: &[DecodedInstruction],
        entry_address: Option<u64>,
        boundary_provider: Option<&dyn IMethodBoundaryProvider>,
        options: Option<&ControlFlowGraphOptions>,
    ) -> Arm64ControlFlowGraph {
        let owned_options;
        let options = match options {
            Some(options) => options,
            None => {
                owned_options = ControlFlowGraphOptions::default();
                &owned_options
            }
        };

        let mut diagnostics: Vec<DecompilerDiagnostic> = Vec::new();
        if instructions.is_empty() {
            diagnostics.push(diagnostic(
                "ARM32CFG001",
                DiagnosticSeverity::Error,
                "无法为零条指令构建控制流图。".to_string(),
                None,
            ));
            return Arm64ControlFlowGraph::new(BlockId(0), Vec::new(), diagnostics);
        }

        let mut ordered = instructions.to_vec();
        ordered.sort_by_key(|item| item.address);
        if !validate_ranges(&ordered, &mut diagnostics) {
            return Arm64ControlFlowGraph::new(BlockId(0), Vec::new(), diagnostics);
        }

        let mut entry = entry_address.unwrap_or(ordered[0].address);
        if !ordered.iter().any(|item| item.address == entry) {
            diagnostics.push(diagnostic(
                "ARM32CFG002",
                DiagnosticSeverity::Warning,
                format!(
                    "入口 0x{entry:X} 不在指令首地址上，改用 0x{:X}。",
                    ordered[0].address
                ),
                Some(entry),
            ));
            entry = ordered[0].address;
        }

        let by_address: HashMap<u64, usize> = ordered
            .iter()
            .enumerate()
            .map(|(index, item)| (item.address, index))
            .collect();
        let mut starts: HashSet<u64> = HashSet::new();
        starts.insert(entry);
        for (index, instruction) in ordered.iter().enumerate() {
            let kind = Aarch32InstructionClassifier::classify(instruction);
            match kind {
                Arm64FlowInstructionKind::Conditional
                | Arm64FlowInstructionKind::DirectBranch
                | Arm64FlowInstructionKind::IndirectBranch
                | Arm64FlowInstructionKind::Return => {
                    if let Some(target) = Aarch32InstructionClassifier::get_target(instruction) {
                        if by_address.contains_key(&target) {
                            starts.insert(target);
                        }
                    }
                    if let Some(next) = ordered.get(index + 1) {
                        starts.insert(next.address);
                    }
                }
                Arm64FlowInstructionKind::DirectCall
                | Arm64FlowInstructionKind::IndirectCall => {
                    if let Some(next) = ordered.get(index + 1) {
                        starts.insert(next.address);
                    }
                }
                Arm64FlowInstructionKind::Normal => {}
            }
        }

        let current_method =
            boundary_provider.and_then(|provider| provider.try_get_method(entry));
        ordered = splice_outlined_thunks(
            &ordered,
            current_method.as_ref(),
            options,
            &mut diagnostics,
        );
        ordered = splice_call_clones(&ordered, entry, options, &mut diagnostics);
        let jump_tables = resolve_jump_tables(&ordered, current_method.as_ref(), options);
        for table in jump_tables.values() {
            for (_, address) in &table.cases {
                if by_address.contains_key(address) {
                    starts.insert(*address);
                }
            }
        }

        let mut regions: Vec<LsdaCallSite> = Vec::new();
        if let Some(raw_found) = options
            .exception_regions
            .as_ref()
            .and_then(|provider| provider.try_get_raw_regions(entry))
        {
            let raw_protected: Vec<&LsdaCallSite> = raw_found
                .iter()
                .filter(|site| site.landing_pad != 0 && by_address.contains_key(&site.landing_pad))
                .collect();

            let mut forbidden_gaps: HashSet<u64> = HashSet::new();
            for instruction in &ordered {
                let kind = Aarch32InstructionClassifier::classify(instruction);
                if matches!(
                    kind,
                    Arm64FlowInstructionKind::DirectCall
                        | Arm64FlowInstructionKind::IndirectCall
                ) && !raw_protected
                    .iter()
                    .any(|site| site.covers(instruction.address))
                {
                    forbidden_gaps.insert(instruction.address);
                }
            }

            let landing_pad_entries: HashSet<u64> =
                raw_protected.iter().map(|site| site.landing_pad).collect();
            let normal_reach = collect_normal_reachable_addresses(
                &ordered,
                &by_address,
                entry,
                &landing_pad_entries,
            );
            for landing_pad in &landing_pad_entries {
                mark_landing_pad_body_addresses(
                    &ordered,
                    &by_address,
                    *landing_pad,
                    &normal_reach,
                    &mut forbidden_gaps,
                );
            }

            let coalesced = EhFrameExceptionRegionProvider::coalesce_with_forbidden(
                &raw_found,
                Some(&forbidden_gaps),
            );
            regions = coalesced
                .into_iter()
                .filter(|site| by_address.contains_key(&site.landing_pad))
                .collect();
            for site in &regions {
                starts.insert(site.landing_pad);
                if by_address.contains_key(&site.start) {
                    starts.insert(site.start);
                }
                if let Ok(end) = site.end()
                    && by_address.contains_key(&end)
                {
                    starts.insert(end);
                }
            }
        }

        let blocks = partition(&ordered, &starts);
        let mut address_to_block: HashMap<u64, BlockId> = HashMap::new();
        for (index, block) in blocks.iter().enumerate() {
            for instruction in block {
                address_to_block.insert(instruction.address, BlockId(index as i32));
            }
        }

        let mut result: Vec<Arm64BasicBlock> = Vec::with_capacity(blocks.len());
        for (index, block_instructions) in blocks.iter().enumerate() {
            let block_id = BlockId(index as i32);
            let mut edges = build_edges(
                block_id,
                block_instructions,
                &address_to_block,
                current_method.as_ref(),
                options,
                &mut diagnostics,
            );
            if let Some(last) = block_instructions.last() {
                register_jump_table(last, &jump_tables, &address_to_block, options, &mut diagnostics);
                let case_edges = jump_table_edges(block_id, last, &jump_tables, &address_to_block);
                if !case_edges.is_empty() {
                    edges.retain(|edge| {
                        !(edge.target.is_none()
                            && matches!(
                                edge.kind,
                                Arm64ControlFlowEdgeKind::IndirectBranch
                                    | Arm64ControlFlowEdgeKind::TailCall
                            ))
                    });
                    edges.extend(case_edges);
                }
            }
            edges.extend(exception_edges(
                block_id,
                block_instructions,
                &regions,
                &address_to_block,
            ));
            result.push(Arm64BasicBlock::new(
                block_id,
                block_instructions
                    .first()
                    .map(|instruction| instruction.address)
                    .unwrap_or(0),
                block_instructions.clone(),
                edges,
            ));
        }
        let entry_block = address_to_block.get(&entry).copied().unwrap_or(BlockId(0));
        Arm64ControlFlowGraph::new(entry_block, result, diagnostics)
    }
}

fn validate_ranges(
    ordered: &[DecodedInstruction],
    diagnostics: &mut Vec<DecompilerDiagnostic>,
) -> bool {
    for pair in ordered.windows(2) {
        let current = &pair[0];
        let next = &pair[1];
        if current.size <= 0 {
            diagnostics.push(diagnostic(
                "ARM32CFG003",
                DiagnosticSeverity::Error,
                format!("指令 0x{:X} 长度非法：{}。", current.address, current.size),
                Some(current.address),
            ));
            return false;
        }
        let end = current.address.wrapping_add(current.size as u64);
        if end != next.address {
            // 解码器会跳过字面量池 / 内嵌数据中无法解码的字；只要前一条指令
            // 不可能顺序落到下一条（返回 / 无条件跳转），这段空隙就是数据，
            // 不是控制流断裂。
            let kind = Aarch32InstructionClassifier::classify(current);
            let non_fallthrough = matches!(
                kind,
                Arm64FlowInstructionKind::Return
                    | Arm64FlowInstructionKind::DirectBranch
                    | Arm64FlowInstructionKind::IndirectBranch
            ) && current.condition == super::super::instruction_model::ConditionCode::None;
            if non_fallthrough {
                continue;
            }
            diagnostics.push(diagnostic(
                "ARM32CFG003",
                DiagnosticSeverity::Error,
                format!(
                    "指令 0x{:X}（{} 字节）与下一条 0x{:X} 不连续。",
                    current.address, current.size, next.address
                ),
                Some(current.address),
            ));
            return false;
        }
    }
    true
}

fn partition(
    ordered: &[DecodedInstruction],
    starts: &HashSet<u64>,
) -> Vec<Vec<DecodedInstruction>> {
    let mut blocks: Vec<Vec<DecodedInstruction>> = Vec::new();
    let mut current: Vec<DecodedInstruction> = Vec::new();
    for instruction in ordered {
        if starts.contains(&instruction.address) && !current.is_empty() {
            blocks.push(std::mem::take(&mut current));
        }
        current.push(instruction.clone());
    }
    if !current.is_empty() {
        blocks.push(current);
    }
    blocks
}

/// 寄存器间接分支是否其实是尾调用：块内先把返回地址从栈上恢复
/// （`pop {..., lr}` / `ldm ... {..., pc}`），或者分支目标寄存器来自
/// 一次普通的内存加载（委托/虚调用目标），而不是跳转表的变址加载。
fn branches_through_function_pointer(block_instructions: &[DecodedInstruction]) -> bool {
    let Some(branch) = block_instructions.last() else {
        return false;
    };
    let Some(register) = branch
        .operands
        .iter()
        .find(|operand| operand.kind == OperandKind::Register)
        .and_then(|operand| operand.register.as_ref())
    else {
        return false;
    };
    let target = register.name.to_ascii_lowercase();
    if target == "pc" {
        return false;
    }

    for instruction in block_instructions[..block_instructions.len().saturating_sub(1)]
        .iter()
        .rev()
    {
        let mnemonic = instruction.normalized_mnemonic();
        let base = mnemonic.split('.').next().unwrap_or(mnemonic.as_str());
        if matches!(base, "pop" | "ldm" | "ldmia" | "ldmfd" | "ldmdb")
            && Aarch32InstructionClassifier::register_list(instruction)
                .iter()
                .any(|name| name.eq_ignore_ascii_case("lr") || name.eq_ignore_ascii_case("pc"))
        {
            return true;
        }

        let defines_target = instruction
            .operands
            .iter()
            .find(|operand| operand.kind == OperandKind::Register)
            .and_then(|operand| operand.register.as_ref())
            .is_some_and(|defined| defined.name.eq_ignore_ascii_case(&target));
        if !defines_target {
            continue;
        }

        if base == "ldr" {
            if instruction.operands.iter().any(|operand| {
                operand
                    .memory
                    .as_ref()
                    .is_some_and(|memory| memory.index.is_some())
            }) {
                return false;
            }
            return true;
        }
        return false;
    }
    false
}

fn next_address(instruction: &DecodedInstruction) -> u64 {
    instruction.address.wrapping_add(instruction.size.max(1) as u64)
}

fn build_edges(
    source: BlockId,
    block_instructions: &[DecodedInstruction],
    address_to_block: &HashMap<u64, BlockId>,
    current_method: Option<&super::super::method_boundaries::MethodBoundary>,
    options: &ControlFlowGraphOptions,
    diagnostics: &mut Vec<DecompilerDiagnostic>,
) -> Vec<Arm64ControlFlowEdge> {
    let Some(last) = block_instructions.last() else {
        return Vec::new();
    };
    let mut edges: Vec<Arm64ControlFlowEdge> = Vec::new();
    let kind = Aarch32InstructionClassifier::classify(last);
    let target = Aarch32InstructionClassifier::get_target(last);
    let fall_through = address_to_block.get(&next_address(last)).copied();
    let conditional = last.condition != super::super::instruction_model::ConditionCode::None
        && matches!(
            kind,
            Arm64FlowInstructionKind::DirectBranch
                | Arm64FlowInstructionKind::IndirectBranch
                | Arm64FlowInstructionKind::Return
                | Arm64FlowInstructionKind::DirectCall
                | Arm64FlowInstructionKind::IndirectCall
        );

    match kind {
        Arm64FlowInstructionKind::Conditional => {
            let resolved = target.and_then(|target| address_to_block.get(&target).copied());
            let tail = resolved.is_none()
                && is_tail_call(target, address_to_block, current_method, options);
            edges.push(edge(
                source,
                if tail { None } else { resolved },
                if tail {
                    Arm64ControlFlowEdgeKind::TailCall
                } else {
                    Arm64ControlFlowEdgeKind::True
                },
                target,
                false,
                false,
            ));
            edges.push(edge(
                source,
                fall_through,
                Arm64ControlFlowEdgeKind::False,
                Some(next_address(last)),
                false,
                false,
            ));
        }
        Arm64FlowInstructionKind::DirectBranch => {
            let tail = is_tail_call(target, address_to_block, current_method, options);
            let resolved = if tail {
                None
            } else {
                target.and_then(|target| address_to_block.get(&target).copied())
            };
            edges.push(edge(
                source,
                resolved,
                if tail {
                    Arm64ControlFlowEdgeKind::TailCall
                } else {
                    Arm64ControlFlowEdgeKind::DirectBranch
                },
                target,
                false,
                false,
            ));
            if conditional {
                edges.push(edge(
                    source,
                    fall_through,
                    Arm64ControlFlowEdgeKind::False,
                    Some(next_address(last)),
                    false,
                    false,
                ));
            }
            if resolved.is_none() && !tail && target.is_some() {
                diagnostics.push(diagnostic(
                    "ARM32CFG004",
                    DiagnosticSeverity::Warning,
                    format!(
                        "分支目标 0x{:X} 不在指令范围内。",
                        target.unwrap_or_default()
                    ),
                    Some(last.address),
                ));
            }
        }
        Arm64FlowInstructionKind::IndirectBranch => {
            let tail = options.treat_register_branches_as_tail_calls
                || branches_through_function_pointer(block_instructions);
            edges.push(edge(
                source,
                None,
                if tail {
                    Arm64ControlFlowEdgeKind::TailCall
                } else {
                    Arm64ControlFlowEdgeKind::IndirectBranch
                },
                None,
                true,
                false,
            ));
            if conditional {
                edges.push(edge(
                    source,
                    fall_through,
                    Arm64ControlFlowEdgeKind::False,
                    Some(next_address(last)),
                    false,
                    false,
                ));
            }
        }
        Arm64FlowInstructionKind::DirectCall => {
            edges.push(edge(
                source,
                None,
                Arm64ControlFlowEdgeKind::DirectCall,
                target,
                false,
                false,
            ));
            let no_return = target.is_some_and(|target| options.no_return_targets.contains(&target));
            if !no_return {
                edges.push(edge(
                    source,
                    fall_through,
                    Arm64ControlFlowEdgeKind::FallThrough,
                    Some(next_address(last)),
                    false,
                    false,
                ));
            }
            if conditional {
                // A conditional `bl<cc>` still falls through on the false path.
                edges.push(edge(
                    source,
                    fall_through,
                    Arm64ControlFlowEdgeKind::False,
                    Some(next_address(last)),
                    false,
                    false,
                ));
            }
        }
        Arm64FlowInstructionKind::IndirectCall => {
            edges.push(edge(
                source,
                None,
                Arm64ControlFlowEdgeKind::IndirectCall,
                None,
                true,
                false,
            ));
            edges.push(edge(
                source,
                fall_through,
                Arm64ControlFlowEdgeKind::FallThrough,
                Some(next_address(last)),
                false,
                false,
            ));
        }
        Arm64FlowInstructionKind::Return => {
            edges.push(edge(
                source,
                None,
                Arm64ControlFlowEdgeKind::Return,
                None,
                false,
                false,
            ));
            if conditional {
                edges.push(edge(
                    source,
                    fall_through,
                    Arm64ControlFlowEdgeKind::False,
                    Some(next_address(last)),
                    false,
                    false,
                ));
            }
        }
        Arm64FlowInstructionKind::Normal => {
            if let Some(fall_through) = fall_through {
                edges.push(edge(
                    source,
                    Some(fall_through),
                    Arm64ControlFlowEdgeKind::FallThrough,
                    Some(next_address(last)),
                    false,
                    false,
                ));
            }
        }
    }
    edges
}

fn is_tail_call(
    target: Option<u64>,
    address_to_block: &HashMap<u64, BlockId>,
    current_method: Option<&super::super::method_boundaries::MethodBoundary>,
    options: &ControlFlowGraphOptions,
) -> bool {
    let Some(target) = target else {
        return false;
    };
    if address_to_block.contains_key(&target) {
        return false;
    }
    if let Some(boundary) = current_method {
        return !boundary.contains(target);
    }
    options.treat_targets_outside_method_as_tail_calls
}

/// Resolves `tbb`/`tbh` and `add pc, pc, rM, lsl #2` tables before the blocks
/// are cut, using the straight-line run before each indirect branch.
fn resolve_jump_tables(
    ordered: &[DecodedInstruction],
    current_method: Option<&MethodBoundary>,
    options: &ControlFlowGraphOptions,
) -> HashMap<u64, DecodedJumpTable> {
    let mut result: HashMap<u64, DecodedJumpTable> = HashMap::new();
    let (Some(resolver), Some(method)) = (options.jump_tables.as_ref(), current_method) else {
        return result;
    };
    let mut run_start: i32 = 0;
    let mut previous_run_start: i32 = 0;
    for index in 0..ordered.len() {
        let instruction = &ordered[index];
        let kind = Aarch32InstructionClassifier::classify(instruction);
        if kind == Arm64FlowInstructionKind::IndirectBranch {
            let start = previous_run_start.max(0) as usize;
            let end = index + 1;
            if start <= end && end <= ordered.len() {
                if let Some(table) =
                    resolver.try_resolve(&ordered[start..end], method, Some(ordered))
                {
                    result.insert(instruction.address, table);
                }
            }
        }
        if kind != Arm64FlowInstructionKind::Normal {
            previous_run_start = run_start;
            run_start = index as i32 + 1;
        }
    }
    result
}

fn jump_table_edges(
    block_id: BlockId,
    last: &DecodedInstruction,
    jump_tables: &HashMap<u64, DecodedJumpTable>,
    address_to_block: &HashMap<u64, BlockId>,
) -> Vec<Arm64ControlFlowEdge> {
    let Some(table) = jump_tables.get(&last.address) else {
        return Vec::new();
    };
    let mut seen: HashSet<u64> = HashSet::new();
    let mut edges: Vec<Arm64ControlFlowEdge> = Vec::new();
    for (_, address) in &table.cases {
        if !seen.insert(*address) {
            continue;
        }
        let Some(target) = address_to_block.get(address).copied() else {
            continue;
        };
        edges.push(edge(
            block_id,
            Some(target),
            Arm64ControlFlowEdgeKind::IndirectBranch,
            Some(*address),
            false,
            false,
        ));
    }
    edges
}

fn register_jump_table(
    last: &DecodedInstruction,
    jump_tables: &HashMap<u64, DecodedJumpTable>,
    address_to_block: &HashMap<u64, BlockId>,
    options: &ControlFlowGraphOptions,
    diagnostics: &mut Vec<DecompilerDiagnostic>,
) {
    let Some(registry) = options.jump_table_registry.as_ref() else {
        return;
    };
    let Some(table) = jump_tables.get(&last.address) else {
        return;
    };
    let mut cases: Vec<(i64, BlockId)> = Vec::with_capacity(table.cases.len());
    for (value, address) in &table.cases {
        let Some(target) = address_to_block.get(address).copied() else {
            return;
        };
        cases.push((*value, target));
    }
    let Some(default) = cases.first().map(|(_, target)| *target) else {
        return;
    };
    let case_count = cases.len();
    registry.add(ResolvedJumpTable::new(
        table.branch_address,
        table.table_address,
        cases,
        default,
    ));
    diagnostics.push(diagnostic(
        "ARM32CFG_JUMPTABLE",
        DiagnosticSeverity::Info,
        format!(
            "0x{:X} 的跳转表已从 0x{:X} 解出 {case_count} 个 case，待结构化层还原为 switch。",
            last.address, table.table_address
        ),
        Some(last.address),
    ));
}

fn edge(
    source: BlockId,
    target: Option<BlockId>,
    kind: Arm64ControlFlowEdgeKind,
    native_target: Option<u64>,
    is_indirect: bool,
    is_no_return: bool,
) -> Arm64ControlFlowEdge {
    Arm64ControlFlowEdge {
        source,
        target,
        kind,
        native_target,
        is_indirect,
        is_no_return,
        exception_site: None,
    }
}

fn splice_call_clones(
    ordered: &[DecodedInstruction],
    entry: u64,
    options: &ControlFlowGraphOptions,
    diagnostics: &mut Vec<DecompilerDiagnostic>,
) -> Vec<DecodedInstruction> {
    let Some(resolver) = options.call_clones.as_ref() else {
        return ordered.to_vec();
    };
    let regions = options
        .exception_regions
        .as_ref()
        .and_then(|provider| provider.try_get_regions(entry))
        .unwrap_or_default();
    let mut added: Vec<DecodedInstruction> = Vec::new();
    let mut copies: HashMap<u64, i32> = HashMap::new();
    let mut rewritten: Option<Vec<DecodedInstruction>> = None;
    for (index, instruction) in ordered.iter().enumerate() {
        if Aarch32InstructionClassifier::classify(instruction)
            != Arm64FlowInstructionKind::DirectCall
        {
            continue;
        }
        let Some(target) = Aarch32InstructionClassifier::get_target(instruction) else {
            continue;
        };
        if !regions.is_empty() && regions.iter().any(|site| site.covers(instruction.address)) {
            continue;
        }
        let copy = copies.get(&target).copied().unwrap_or(0);
        let Some((branch, body)) = resolver.try_resolve(instruction, copy) else {
            continue;
        };
        copies.insert(target, copy + 1);
        if rewritten.is_none() {
            rewritten = Some(ordered.to_vec());
        }
        if let Some(rewritten) = rewritten.as_mut() {
            rewritten[index] = branch;
        }
        let body_length = body.len();
        added.extend(body);
        diagnostics.push(diagnostic(
            "ARM32CFG_CLONE",
            DiagnosticSeverity::Info,
            format!(
                "0x{:X} 调用的 0x{target:X} 是不在方法表里的直线副本（{body_length} 条），已并入本方法分析。",
                instruction.address
            ),
            Some(instruction.address),
        ));
    }
    match rewritten {
        None => ordered.to_vec(),
        Some(mut rewritten) => {
            rewritten.extend(added);
            rewritten.sort_by_key(|item| item.address);
            rewritten
        }
    }
}

fn splice_outlined_thunks(
    ordered: &[DecodedInstruction],
    current_method: Option<&MethodBoundary>,
    options: &ControlFlowGraphOptions,
    diagnostics: &mut Vec<DecompilerDiagnostic>,
) -> Vec<DecodedInstruction> {
    let (Some(resolver), Some(current_method)) = (options.outlined_thunks.as_ref(), current_method)
    else {
        return ordered.to_vec();
    };
    let mut known: HashSet<u64> = ordered.iter().map(|item| item.address).collect();
    let mut added: Vec<DecodedInstruction> = Vec::new();
    let mut frontier: Vec<DecodedInstruction> = ordered.to_vec();
    for _pass in 0..4 {
        if frontier.is_empty() {
            break;
        }
        let mut next_frontier: Vec<DecodedInstruction> = Vec::new();
        for instruction in &frontier {
            let flow = Aarch32InstructionClassifier::classify(instruction);
            if !matches!(
                flow,
                Arm64FlowInstructionKind::DirectBranch | Arm64FlowInstructionKind::Conditional
            ) {
                continue;
            }
            let Some(target) = Aarch32InstructionClassifier::get_target(instruction) else {
                continue;
            };
            if current_method.contains(target) || known.contains(&target) {
                continue;
            }
            let Some(body) = resolver.try_resolve(
                target,
                current_method.start_address,
                current_method.end_address,
            ) else {
                continue;
            };
            let body_length = body.len();
            for outlined in body {
                if known.insert(outlined.address) {
                    added.push(outlined.clone());
                    next_frontier.push(outlined);
                }
            }
            diagnostics.push(diagnostic(
                "ARM32CFG_THUNK",
                DiagnosticSeverity::Info,
                format!(
                    "0x{:X} 跳往外联指令岛 0x{target:X}（{body_length} 条），已并入本方法分析。",
                    instruction.address
                ),
                Some(instruction.address),
            ));
        }
        frontier = next_frontier;
    }
    if added.is_empty() {
        ordered.to_vec()
    } else {
        let mut result = ordered.to_vec();
        result.extend(added);
        result.sort_by_key(|item| item.address);
        result
    }
}

fn exception_edges(
    block_id: BlockId,
    block_instructions: &[DecodedInstruction],
    regions: &[LsdaCallSite],
    address_to_block: &HashMap<u64, BlockId>,
) -> Vec<Arm64ControlFlowEdge> {
    if regions.is_empty() || block_instructions.is_empty() {
        return Vec::new();
    }
    let Some(throw_site) = block_instructions.last() else {
        return Vec::new();
    };
    if !matches!(
        Aarch32InstructionClassifier::classify(throw_site),
        Arm64FlowInstructionKind::DirectCall | Arm64FlowInstructionKind::IndirectCall
    ) {
        return Vec::new();
    }
    let mut site_by_pad: BTreeMap<u64, LsdaCallSite> = BTreeMap::new();
    for site in regions
        .iter()
        .filter(|site| site.covers(throw_site.address))
    {
        let replace = match site_by_pad.get(&site.landing_pad) {
            Some(existing) => existing.is_cleanup_only() && !site.is_cleanup_only(),
            None => true,
        };
        if replace {
            site_by_pad.insert(site.landing_pad, site.clone());
        }
    }
    site_by_pad
        .into_iter()
        .filter_map(|(landing_pad, site)| {
            address_to_block
                .get(&landing_pad)
                .map(|target| Arm64ControlFlowEdge {
                    source: block_id,
                    target: Some(*target),
                    kind: Arm64ControlFlowEdgeKind::Exception,
                    native_target: Some(landing_pad),
                    is_indirect: false,
                    is_no_return: false,
                    exception_site: Some(site),
                })
        })
        .collect()
}

fn collect_normal_reachable_addresses(
    ordered: &[DecodedInstruction],
    by_address: &HashMap<u64, usize>,
    entry: u64,
    landing_pads: &HashSet<u64>,
) -> HashSet<u64> {
    let mut reachable: HashSet<u64> = HashSet::new();
    let mut pending: Vec<u64> = vec![entry];
    while let Some(address) = pending.pop() {
        let Some(&index) = by_address.get(&address) else {
            continue;
        };
        let instruction = &ordered[index];
        if landing_pads.contains(&address) || !reachable.insert(address) {
            continue;
        }
        let kind = Aarch32InstructionClassifier::classify(instruction);
        let target = Aarch32InstructionClassifier::get_target(instruction);
        if let Some(branch_target) = target
            && by_address.contains_key(&branch_target)
            && matches!(
                kind,
                Arm64FlowInstructionKind::Conditional | Arm64FlowInstructionKind::DirectBranch
            )
        {
            pending.push(branch_target);
        }
        if !matches!(
            kind,
            Arm64FlowInstructionKind::DirectBranch
                | Arm64FlowInstructionKind::Return
                | Arm64FlowInstructionKind::IndirectBranch
        ) {
            let next = next_address(instruction);
            if by_address.contains_key(&next) {
                pending.push(next);
            }
        }
    }
    reachable
}

fn mark_landing_pad_body_addresses(
    ordered: &[DecodedInstruction],
    by_address: &HashMap<u64, usize>,
    landing_pad: u64,
    normal_reachable: &HashSet<u64>,
    forbidden_gaps: &mut HashSet<u64>,
) {
    let mut visited: HashSet<u64> = HashSet::new();
    let mut pending: Vec<u64> = vec![landing_pad];
    while let Some(address) = pending.pop() {
        let Some(&index) = by_address.get(&address) else {
            continue;
        };
        let instruction = &ordered[index];
        if normal_reachable.contains(&address) || !visited.insert(address) {
            continue;
        }
        forbidden_gaps.insert(address);
        let kind = Aarch32InstructionClassifier::classify(instruction);
        let target = Aarch32InstructionClassifier::get_target(instruction);
        if let Some(branch_target) = target
            && by_address.contains_key(&branch_target)
            && matches!(
                kind,
                Arm64FlowInstructionKind::Conditional | Arm64FlowInstructionKind::DirectBranch
            )
        {
            pending.push(branch_target);
        }
        if !matches!(
            kind,
            Arm64FlowInstructionKind::DirectBranch
                | Arm64FlowInstructionKind::Return
                | Arm64FlowInstructionKind::IndirectBranch
        ) {
            let next = next_address(instruction);
            if by_address.contains_key(&next) {
                pending.push(next);
            }
        }
    }
}

fn diagnostic(
    code: &str,
    severity: DiagnosticSeverity,
    message: String,
    address: Option<u64>,
) -> DecompilerDiagnostic {
    let mut item = DecompilerDiagnostic::new(code, severity, message);
    item.address = address;
    item
}

#[allow(dead_code)]
fn _uses_operand_kind(_: OperandKind) {}
