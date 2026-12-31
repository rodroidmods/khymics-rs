//! Port of `Khymics.Decompiler/Disassembly/ControlFlowGraphBuilder.cs` and
//! `ControlFlowGraphBuilder.Edges.cs`.

use std::collections::{BTreeMap, HashMap, HashSet};

use khymics_core::ir::BlockId;
use khymics_core::model::{DecompilerDiagnostic, DiagnosticSeverity};

use super::arm64_control_flow_graph::{
    Arm64BasicBlock, Arm64ControlFlowEdge, Arm64ControlFlowEdgeKind, Arm64ControlFlowGraph,
    ControlFlowGraphOptions,
};
use super::arm64_instruction_classifier::{Arm64FlowInstructionKind, Arm64InstructionClassifier};
use super::arm64_jump_table_resolver::{DecodedJumpTable, ResolvedJumpTable};
use super::exception_region_provider::EhFrameExceptionRegionProvider;
use super::instruction_model::{
    DecodedInstruction, DecoderDiagnosticSeverity, IInstructionDecoder,
};
use super::method_boundaries::{IMethodBoundaryProvider, MethodBoundary};
use super::raw_arm64_decoder::RawArm64Decoder;
use crate::binary::lsda_reader::LsdaCallSite;

/// `sealed partial class ControlFlowGraphBuilder`.
pub struct ControlFlowGraphBuilder;

impl Default for ControlFlowGraphBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl ControlFlowGraphBuilder {
    pub fn new() -> Self {
        Self
    }

    /// C# `Build(ReadOnlySpan<byte> code, ulong entryAddress, ...)`.
    pub fn build_from_code(
        &self,
        code: &[u8],
        entry_address: u64,
        boundary_provider: Option<&dyn IMethodBoundaryProvider>,
        options: Option<&ControlFlowGraphOptions>,
    ) -> Arm64ControlFlowGraph {
        let decoded = RawArm64Decoder::new().decode(code, entry_address, 0);
        let graph = self.build(
            &decoded.instructions,
            Some(entry_address),
            boundary_provider,
            options,
        );

        let mut diagnostics: Vec<DecompilerDiagnostic> = decoded
            .diagnostics
            .iter()
            .map(|item| {
                let severity = match item.severity {
                    DecoderDiagnosticSeverity::Info => DiagnosticSeverity::Info,
                    DecoderDiagnosticSeverity::Warning => DiagnosticSeverity::Warning,
                    _ => DiagnosticSeverity::Error,
                };
                diagnostic(&item.code, severity, item.message.clone(), item.address)
            })
            .collect();
        diagnostics.extend(graph.diagnostics.iter().cloned());

        Arm64ControlFlowGraph {
            diagnostics,
            ..graph
        }
    }

    /// C# `Build(IReadOnlyList<DecodedInstruction> instructions, ulong? entryAddress, ...)`.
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
                "ARM64CFG001",
                DiagnosticSeverity::Error,
                "无法为零条指令构建控制流图。".to_string(),
                None,
            ));
            return Arm64ControlFlowGraph::new(BlockId(0), Vec::new(), diagnostics);
        }

        let mut ordered = instructions.to_vec();
        ordered.sort_by_key(|item| item.address);
        if !validate_instruction_ranges(&ordered, &mut diagnostics) {
            return Arm64ControlFlowGraph::new(BlockId(0), Vec::new(), diagnostics);
        }

        let mut entry = entry_address.unwrap_or(ordered[0].address);
        if !ordered.iter().any(|item| item.address == entry) {
            diagnostics.push(diagnostic(
                "ARM64CFG002",
                DiagnosticSeverity::Warning,
                format!(
                    "入口 0x{entry:X} 不在指令首地址上，改用 0x{:X}。",
                    ordered[0].address
                ),
                Some(entry),
            ));
            entry = ordered[0].address;
        }

        let current_method = boundary_provider.and_then(|provider| provider.try_get_method(entry));

        ordered =
            splice_outlined_thunks(&ordered, current_method.as_ref(), options, &mut diagnostics);
        ordered = splice_call_clones(&ordered, entry, options, &mut diagnostics);
        let jump_tables = resolve_jump_tables(&ordered, current_method.as_ref(), options);

        let by_address: HashMap<u64, DecodedInstruction> = ordered
            .iter()
            .map(|item| (item.address, item.clone()))
            .collect();
        let mut starts = find_block_starts(&ordered, &by_address);

        starts.insert(entry);

        // 跳转表的 case 目标只能从表里得知，没有任何指令直接分支到它们。不立为块首、
        // 不建边，这些块就从入口不可达：SSA 不会给它们造 φ，块里读到的寄存器会落到
        // 函数入口的 live-in（隐藏 MethodInfo* 首当其冲），实参、条件全是错的。
        for table in jump_tables.values() {
            for (_, address) in &table.cases {
                if by_address.contains_key(address) {
                    starts.insert(*address);
                }
            }
        }

        // 落地点只能靠 LSDA 得知：没有任何指令分支到它，不显式立为块首就会被并进
        // 前一个块，异常边也就无处可指。优先读取未合并的原始调用点表，按真实指令流避开
        // nounwind 调用与落地点体块再合并。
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
                let kind = Arm64InstructionClassifier::classify(instruction);
                if matches!(
                    kind,
                    Arm64FlowInstructionKind::DirectCall | Arm64FlowInstructionKind::IndirectCall
                ) && !raw_protected
                    .iter()
                    .any(|site| site.covers(instruction.address))
                {
                    forbidden_gaps.insert(instruction.address);
                }
            }

            // 沿着仅从落地点入口出发的直线/分支路径标记落地点非入口体指令，禁止合并跨过
            // 落地点体。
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

                // 再把受保护区间的首尾也立为块首。LSDA 的调用点区间互不重叠，这样切开后
                // 每个块至多落在一个区间内，一个块就只对应一个落地点——try/catch 才写得出来。
                if by_address.contains_key(&site.start) {
                    starts.insert(site.start);
                }

                if let Ok(end) = site.end() {
                    if by_address.contains_key(&end) {
                        starts.insert(end);
                    }
                }
            }
        }

        let mutable_blocks = partition(&ordered, &starts);
        let mut address_to_block: HashMap<u64, BlockId> = HashMap::new();
        for (index, block) in mutable_blocks.iter().enumerate() {
            for instruction in block {
                address_to_block.insert(instruction.address, BlockId(index as i32));
            }
        }

        let mut result: Vec<Arm64BasicBlock> = Vec::with_capacity(mutable_blocks.len());
        for (index, block_instructions) in mutable_blocks.iter().enumerate() {
            let block_id = BlockId(index as i32);
            let Some(last) = block_instructions.last() else {
                continue;
            };

            let mut edges = build_edges(
                block_id,
                block_instructions,
                &address_to_block,
                current_method.as_ref(),
                boundary_provider,
                options,
                &mut diagnostics,
            );
            register_jump_table(
                last,
                &jump_tables,
                &address_to_block,
                options,
                &mut diagnostics,
            );
            let case_edges = jump_table_edges(block_id, last, &jump_tables, &address_to_block);
            if !case_edges.is_empty() {
                // 表解出来了，br 的去向就是这几个 case。原来那条"目标未解析"的空边——无论被
                // 误标成 IndirectBranch 还是因表基址外提被 BranchesThroughFunctionPointer 误判
                // 成 TailCall——都必须一并清除，否则 CreateBranch 会把整条 switch 错抬成
                // MachineOpcode.TailCall。
                edges.retain(|edge| {
                    !(edge.target.is_none()
                        && matches!(
                            edge.kind,
                            Arm64ControlFlowEdgeKind::IndirectBranch
                                | Arm64ControlFlowEdgeKind::TailCall
                        ))
                });
            }

            let mut successors = edges;
            successors.extend(case_edges);
            successors.extend(exception_edges(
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
                successors,
            ));
        }

        let entry_block = address_to_block.get(&entry).copied().unwrap_or(BlockId(0));

        Arm64ControlFlowGraph::new(entry_block, result, diagnostics)
    }
}

/// `br` 到各 case 目标的边。
///
/// 表已经整张从镜像读出并自证过（每个目标都落在本方法体内），所以这些边和 `b.cond`
/// 的边一样是事实。建了边这些块才可达，SSA 才会在汇合处造 φ；否则块里读到的寄存器是
/// 函数入口的 live-in——`Haptic` 里就表现为隐藏的 `MethodInfo*` 被当成用户实参传进
/// `AndroidVibrate`。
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
        // 同一个目标出现在多个 case 上很常见（几个分支共用一段），边只连一次；重复的边会让
        // 后支配与 φ 都算错。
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

/// 登记已解出的跳转表，供结构化层把 `br` 还原成 switch。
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
        "ARM64CFG_JUMPTABLE",
        DiagnosticSeverity::Info,
        format!(
            "0x{:X} 的跳转表已从 0x{:X} 解出 {case_count} 个 case，待结构化层还原为 switch。",
            last.address, table.table_address
        ),
        Some(last.address),
    ));
}

/// 在分块之前把每条 `br` 所属的直线指令段拿去试解跳转表。块还没切开，所以用
/// "上一条控制转移之后到该 br 为止"这段指令代替块——两者范围一致。
fn resolve_jump_tables(
    ordered: &[DecodedInstruction],
    current_method: Option<&MethodBoundary>,
    options: &ControlFlowGraphOptions,
) -> HashMap<u64, DecodedJumpTable> {
    let mut result: HashMap<u64, DecodedJumpTable> = HashMap::new();
    let (Some(resolver), Some(method)) = (options.jump_tables.as_ref(), current_method) else {
        return result;
    };

    // 窗口要含上一段：限定索引上界的 `cmp` 在守卫用的 `b.hi` 之前，属于前一个直线段，
    // 只看 br 自己那段就读不到 case 个数。
    let mut run_start: i32 = 0;
    let mut previous_run_start: i32 = 0;
    for index in 0..ordered.len() {
        let instruction = &ordered[index];
        let kind = Arm64InstructionClassifier::classify(instruction);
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

/// 把外联指令岛的指令并入本次分析。链接器会把方法里放不下的指令挪到远处，用 `b`
/// 跳过去再跳回下一条；不纳进来的话，那条 `b` 会被当成尾调用，其后整段代码从入口
/// 不可达而被整体丢弃。岛的指令地址与方法不连续，切块时自然独立成块。
fn splice_call_clones(
    ordered: &[DecodedInstruction],
    entry: u64,
    options: &ControlFlowGraphOptions,
    diagnostics: &mut Vec<DecompilerDiagnostic>,
) -> Vec<DecodedInstruction> {
    let Some(resolver) = options.call_clones.as_ref() else {
        return ordered.to_vec();
    };

    // try 里的调用有异常边：并进来的那段不在 LSDA 区间内，会把 try 切开。那种留着。
    let regions = options
        .exception_regions
        .as_ref()
        .and_then(|provider| provider.try_get_regions(entry))
        .unwrap_or_default();
    let mut added: Vec<DecodedInstruction> = Vec::new();
    let mut copies: HashMap<u64, i32> = HashMap::new();
    let mut rewritten: Option<Vec<DecodedInstruction>> = None;

    for (index, instruction) in ordered.iter().enumerate() {
        if Arm64InstructionClassifier::classify(instruction) != Arm64FlowInstructionKind::DirectCall
        {
            continue;
        }

        let Some(target) = Arm64InstructionClassifier::get_target(instruction) else {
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
            "ARM64CFG_CLONE",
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
    // 多轮迭代（上限 4 轮）以覆盖链式外联跳板（b thunk1 -> b thunk2 -> 方法内）以及
    // 条件分支指向的指令岛。
    for _pass in 0..4 {
        if frontier.is_empty() {
            break;
        }

        let mut next_frontier: Vec<DecodedInstruction> = Vec::new();
        for instruction in &frontier {
            let flow = Arm64InstructionClassifier::classify(instruction);
            if !matches!(
                flow,
                Arm64FlowInstructionKind::DirectBranch | Arm64FlowInstructionKind::Conditional
            ) {
                continue;
            }

            let Some(target) = Arm64InstructionClassifier::get_target(instruction) else {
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
                "ARM64CFG_THUNK",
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

/// 按抛出点建边，而不是按区间里的每一个块建边。
///
/// C++ 异常一律由调用发起（`__cxa_throw` 以及任何可能抛的被调方），硬件陷阱不进落地点。
/// 而 `FindBlockStarts` 已经把调用之后的那条指令立为块首，所以"可能抛的块"恰好就是以调用
/// 收尾的块。
///
/// LSDA 的一个调用点区间往往横跨好几个块（编译器把连续的 invoke 并成一段）。给区间内
/// 那些不含调用的块也连边，落地点就凭空多出前驱，SSA 不得不为它们造 φ，把调用之后根本
/// 没执行的搬运结果、甚至被调用破坏掉的 caller-saved 寄存器当成流入落地点的值。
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
        Arm64InstructionClassifier::classify(throw_site),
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
    by_address: &HashMap<u64, DecodedInstruction>,
    entry: u64,
    landing_pads: &HashSet<u64>,
) -> HashSet<u64> {
    let _ = ordered;
    let mut reachable: HashSet<u64> = HashSet::new();
    let mut pending: Vec<u64> = vec![entry];
    while let Some(address) = pending.pop() {
        let Some(instruction) = by_address.get(&address) else {
            continue;
        };

        if landing_pads.contains(&address) || !reachable.insert(address) {
            continue;
        }

        let kind = Arm64InstructionClassifier::classify(instruction);
        let target = Arm64InstructionClassifier::get_target(instruction);
        if let Some(branch_target) = target {
            if by_address.contains_key(&branch_target)
                && matches!(
                    kind,
                    Arm64FlowInstructionKind::Conditional | Arm64FlowInstructionKind::DirectBranch
                )
            {
                pending.push(branch_target);
            }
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
    by_address: &HashMap<u64, DecodedInstruction>,
    landing_pad: u64,
    normal_reachable: &HashSet<u64>,
    forbidden_gaps: &mut HashSet<u64>,
) {
    let _ = ordered;
    let mut visited: HashSet<u64> = HashSet::new();
    let mut pending: Vec<u64> = vec![landing_pad];
    while let Some(address) = pending.pop() {
        let Some(instruction) = by_address.get(&address) else {
            continue;
        };

        if normal_reachable.contains(&address) || !visited.insert(address) {
            continue;
        }

        forbidden_gaps.insert(address);
        let kind = Arm64InstructionClassifier::classify(instruction);
        let target = Arm64InstructionClassifier::get_target(instruction);
        if let Some(branch_target) = target {
            if by_address.contains_key(&branch_target)
                && matches!(
                    kind,
                    Arm64FlowInstructionKind::Conditional | Arm64FlowInstructionKind::DirectBranch
                )
            {
                pending.push(branch_target);
            }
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

fn find_block_starts(
    instructions: &[DecodedInstruction],
    by_address: &HashMap<u64, DecodedInstruction>,
) -> HashSet<u64> {
    let mut starts: HashSet<u64> = HashSet::new();
    if let Some(first) = instructions.first() {
        starts.insert(first.address);
    }

    for (index, instruction) in instructions.iter().enumerate() {
        if index > 0 && next_address(&instructions[index - 1]) != instruction.address {
            starts.insert(instruction.address);
        }

        let flow_kind = Arm64InstructionClassifier::classify(instruction);
        let target = Arm64InstructionClassifier::get_target(instruction);
        if let Some(target) = target {
            if by_address.contains_key(&target) {
                starts.insert(target);
            }
        }

        if flow_kind != Arm64FlowInstructionKind::Normal && index + 1 < instructions.len() {
            starts.insert(instructions[index + 1].address);
        }
    }

    starts
}

fn partition(
    instructions: &[DecodedInstruction],
    starts: &HashSet<u64>,
) -> Vec<Vec<DecodedInstruction>> {
    let mut blocks: Vec<Vec<DecodedInstruction>> = Vec::new();
    let mut current: Option<usize> = None;
    for instruction in instructions {
        if current.is_none() || starts.contains(&instruction.address) {
            blocks.push(Vec::new());
            current = Some(blocks.len() - 1);
        }

        if let Some(current) = current {
            blocks[current].push(instruction.clone());
        }
    }

    blocks
}

fn validate_instruction_ranges(
    instructions: &[DecodedInstruction],
    diagnostics: &mut Vec<DecompilerDiagnostic>,
) -> bool {
    for (index, current) in instructions.iter().enumerate() {
        if current.size <= 0 {
            diagnostics.push(diagnostic(
                "ARM64CFG004",
                DiagnosticSeverity::Error,
                "指令大小必须大于零。".to_string(),
                Some(current.address),
            ));
            return false;
        }

        if index > 0 && next_address(&instructions[index - 1]) > current.address {
            diagnostics.push(diagnostic(
                "ARM64CFG005",
                DiagnosticSeverity::Error,
                "指令地址重复或范围重叠。".to_string(),
                Some(current.address),
            ));
            return false;
        }
    }

    true
}

fn build_edges(
    source: BlockId,
    block_instructions: &[DecodedInstruction],
    address_to_block: &HashMap<u64, BlockId>,
    current_method: Option<&MethodBoundary>,
    boundary_provider: Option<&dyn IMethodBoundaryProvider>,
    options: &ControlFlowGraphOptions,
    diagnostics: &mut Vec<DecompilerDiagnostic>,
) -> Vec<Arm64ControlFlowEdge> {
    let Some(last) = block_instructions.last() else {
        return Vec::new();
    };

    let mut edges: Vec<Arm64ControlFlowEdge> = Vec::new();
    let kind = Arm64InstructionClassifier::classify(last);
    let target = Arm64InstructionClassifier::get_target(last);
    let fall_through_block = address_to_block.get(&next_address(last)).copied();

    match kind {
        Arm64FlowInstructionKind::Conditional => {
            let resolved = resolve_block(target, address_to_block);
            let conditional_tail = resolved.is_none()
                && is_tail_call(
                    target,
                    address_to_block,
                    current_method,
                    boundary_provider,
                    options,
                );
            edges.push(edge(
                source,
                if conditional_tail { None } else { resolved },
                if conditional_tail {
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
                fall_through_block,
                Arm64ControlFlowEdgeKind::False,
                Some(next_address(last)),
                false,
                false,
            ));
            warn_for_missing_internal_target(target, address_to_block, current_method, diagnostics);
        }
        Arm64FlowInstructionKind::DirectBranch => {
            let tail_call = is_tail_call(
                target,
                address_to_block,
                current_method,
                boundary_provider,
                options,
            );
            edges.push(edge(
                source,
                if tail_call {
                    None
                } else {
                    resolve_block(target, address_to_block)
                },
                if tail_call {
                    Arm64ControlFlowEdgeKind::TailCall
                } else {
                    Arm64ControlFlowEdgeKind::DirectBranch
                },
                target,
                false,
                false,
            ));
            warn_for_missing_internal_target(target, address_to_block, current_method, diagnostics);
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
        }
        Arm64FlowInstructionKind::DirectCall => {
            add_call_edges(
                &mut edges,
                source,
                target,
                false,
                is_no_return(target, boundary_provider, options),
                fall_through_block,
                next_address(last),
                address_to_block,
            );
        }
        Arm64FlowInstructionKind::IndirectCall => {
            add_call_edges(
                &mut edges,
                source,
                None,
                true,
                false,
                fall_through_block,
                next_address(last),
                address_to_block,
            );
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
        }
        Arm64FlowInstructionKind::Normal => {
            if let Some(fall_through_block) = fall_through_block {
                edges.push(edge(
                    source,
                    Some(fall_through_block),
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

#[allow(clippy::too_many_arguments)]
fn add_call_edges(
    edges: &mut Vec<Arm64ControlFlowEdge>,
    source: BlockId,
    target: Option<u64>,
    indirect: bool,
    no_return: bool,
    fall_through_block: Option<BlockId>,
    fall_through_address: u64,
    address_to_block: &HashMap<u64, BlockId>,
) {
    edges.push(edge(
        source,
        resolve_block(target, address_to_block),
        if indirect {
            Arm64ControlFlowEdgeKind::IndirectCall
        } else {
            Arm64ControlFlowEdgeKind::DirectCall
        },
        target,
        indirect,
        no_return,
    ));
    if !no_return {
        if let Some(fall_through_block) = fall_through_block {
            edges.push(edge(
                source,
                Some(fall_through_block),
                Arm64ControlFlowEdgeKind::FallThrough,
                Some(fall_through_address),
                false,
                false,
            ));
        }
    }
}

fn is_tail_call(
    target: Option<u64>,
    address_to_block: &HashMap<u64, BlockId>,
    current_method: Option<&MethodBoundary>,
    boundary_provider: Option<&dyn IMethodBoundaryProvider>,
    options: &ControlFlowGraphOptions,
) -> bool {
    let Some(target) = target else {
        return false;
    };

    if let Some(provider) = boundary_provider {
        if let Some(target_method) = provider.try_get_method(target) {
            if target_method.start_address == target
                && (current_method.is_none()
                    || target_method.start_address != current_method.unwrap().start_address)
            {
                return true;
            }
        }
    }

    // 目标已经作为块纳入本次分析（外联指令岛就是这么并进来的）：控制流还在方法内部，
    // 不是尾调用。放在"目标是别的方法入口"之后判，避免误伤真正的尾调用。
    if address_to_block.contains_key(&target) {
        return false;
    }

    if let Some(current_method) = current_method {
        return !current_method.contains(target);
    }

    options.treat_targets_outside_method_as_tail_calls && !address_to_block.contains_key(&target)
}

fn is_no_return(
    target: Option<u64>,
    boundary_provider: Option<&dyn IMethodBoundaryProvider>,
    options: &ControlFlowGraphOptions,
) -> bool {
    let Some(target) = target else {
        return false;
    };

    if options.no_return_targets.contains(&target) {
        return true;
    }

    match boundary_provider {
        Some(provider) => provider
            .try_get_method(target)
            .is_some_and(|method| method.start_address == target && method.is_no_return),
        None => false,
    }
}

fn resolve_block(
    address: Option<u64>,
    address_to_block: &HashMap<u64, BlockId>,
) -> Option<BlockId> {
    address.and_then(|address| address_to_block.get(&address).copied())
}

fn warn_for_missing_internal_target(
    target: Option<u64>,
    address_to_block: &HashMap<u64, BlockId>,
    current_method: Option<&MethodBoundary>,
    diagnostics: &mut Vec<DecompilerDiagnostic>,
) {
    if let Some(target) = target {
        if current_method.is_some_and(|method| method.contains(target))
            && !address_to_block.contains_key(&target)
        {
            diagnostics.push(diagnostic(
                "ARM64CFG003",
                DiagnosticSeverity::Warning,
                format!("方法内目标 0x{target:X} 没有对应的已解码指令。"),
                Some(target),
            ));
        }
    }
}

/// 区分 `br <reg>` 的两种含义。jump table 的目标一定是"PC 相对表基址 + 变址"算出来的，
/// 途中必然出现 `adr`/`adrp`；而委托、虚调用的尾调用目标是直接从内存取出的函数指针。
/// 目标寄存器在本块内由一条纯 load 定义、且本块没有取过 PC 相对地址时，判为尾调用——
/// 它是函数出口，不该留下一条指向未知块的间接边。
///
/// 只看本块，跨块的定义一律按未知处理，保持原来的显式失败。
fn branches_through_function_pointer(block_instructions: &[DecodedInstruction]) -> bool {
    let Some(branch) = block_instructions.last() else {
        return false;
    };
    if branch.operands.is_empty() {
        return false;
    }

    let register = branch.operands[0].text.clone().unwrap_or_default();
    if register.is_empty() {
        return false;
    }

    for index in (0..block_instructions.len().saturating_sub(1)).rev() {
        let instruction = &block_instructions[index];
        if is_pc_relative_address(instruction) {
            return false;
        }

        // 块里把返回地址 x30 从栈上装回来了：这是尾声，`br` 是尾调用（虚调用 / 委托的
        // 目标常在几条前驱路上各 ldr 一次再汇到尾声块，本块里看不到定义）。跳转表分发
        // 从不先拆栈帧。AAPCS64 的事实，与 Unity 版本无关。
        if restores_link_register(instruction) {
            return true;
        }

        if !defines_register(instruction, &register) {
            continue;
        }

        // 带索引寄存器的查表加载（ldr x8, [x20, x9, lsl #3]）属于循环外提基址的绝对指针
        // 跳转表，不是普通函数指针尾调用。
        if instruction.operands.iter().any(|operand| {
            operand
                .memory
                .as_ref()
                .is_some_and(|memory| memory.index.is_some())
        }) {
            return false;
        }

        let mnemonic = instruction.normalized_mnemonic();
        return mnemonic.starts_with("ldr") || mnemonic.starts_with("ldp");
    }

    false
}

fn restores_link_register(instruction: &DecodedInstruction) -> bool {
    let mnemonic = instruction.normalized_mnemonic();
    (mnemonic.starts_with("ldr") || mnemonic.starts_with("ldp"))
        && (defines_register(instruction, "x30") || defines_register(instruction, "lr"))
}

fn is_pc_relative_address(instruction: &DecodedInstruction) -> bool {
    let mnemonic = instruction.normalized_mnemonic();
    mnemonic.eq_ignore_ascii_case("adr") || mnemonic.eq_ignore_ascii_case("adrp")
}

/// 目的寄存器就是第一个操作数；`ldp` / `ldnp` 一次写两个，所以前两个都算。存储、比较、
/// 测试、条件/无条件分支、返回、系统写与仅设标志指令不定义目的寄存器。
fn defines_register(instruction: &DecodedInstruction, register: &str) -> bool {
    let mnemonic = instruction.normalized_mnemonic();
    if mnemonic.starts_with("st")
        || matches!(
            mnemonic.as_str(),
            "cmp"
                | "cmn"
                | "tst"
                | "ccmp"
                | "ccmn"
                | "fcmp"
                | "fcmpe"
                | "fccmp"
                | "fccmpe"
                | "cbz"
                | "cbnz"
                | "tbz"
                | "tbnz"
                | "b"
                | "bl"
                | "br"
                | "blr"
                | "braa"
                | "brab"
                | "braaz"
                | "brabz"
                | "blraa"
                | "blrab"
                | "blraaz"
                | "blrabz"
                | "ret"
                | "retaa"
                | "retab"
                | "prfm"
                | "msr"
                | "dc"
                | "setf8"
                | "setf16"
                | "rmif"
        )
        || mnemonic.starts_with("b.")
        || mnemonic.starts_with("bc.")
    {
        return false;
    }

    let written =
        if mnemonic.starts_with("ldp") || matches!(mnemonic.as_str(), "ldnp" | "ldxp" | "ldaxp") {
            2
        } else {
            1
        };

    for index in 0..written.min(instruction.operands.len()) {
        let operand = &instruction.operands[index];
        if let Some(register_value) = operand.register.as_ref() {
            if register_value.name.eq_ignore_ascii_case(register)
                || register_value
                    .canonical_name()
                    .eq_ignore_ascii_case(register)
            {
                return true;
            }
        }

        if let Some(text) = operand.text.as_deref() {
            if !text.starts_with('[') && text.eq_ignore_ascii_case(register) {
                return true;
            }
        }
    }

    false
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

/// C# `DecodedInstruction.NextAddress` (`checked(Address + Size)`), saturating instead
/// of panicking on an out-of-range size/address.
fn next_address(instruction: &DecodedInstruction) -> u64 {
    instruction
        .address
        .saturating_add(u64::try_from(instruction.size).unwrap_or(0))
}
