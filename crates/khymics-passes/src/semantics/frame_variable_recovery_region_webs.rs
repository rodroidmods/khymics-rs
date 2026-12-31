//! Port of `Khymics.Decompiler/Semantics/FrameVariableRecovery.RegionWebs.cs` (1493 lines).
//!
//! 本 partial 的成员全部挂在 `FrameVariableRecovery` 上（C# 为同一 `partial class`）：
//! `RegionAccess`/`RegionScan` 数据结构、`SplitRegionWebs`、`StoredRoots`/`StoredRoot`、
//! `CarriesCall`/`IsCallNode`、`DeadLanes`、`WiderStoredScalars`、`ColoredSlots`、
//! `HasCutFields`/`FitsOneValueField`、`HasFloatOverReference`、`Displacement`/`Receiver`/
//! `StructureReturnOperand`、`OperandIndex`、`ContainerOccurrences`、`Relocate`、
//! `RawFrameAccesses`、`UnsettledFrameAccesses`、`Region`、`ScanRegionStatement`、
//! `ScanRegionExpression`、`ScanRegionLoad`、`IsNonNegative`、
//! `HasUnresolvedIndirectBranch`/`FlowSuccessors`（在 main file）、`RegionWebs`、
//! `OccupiedSpans`、`Short`。
//!
//! `SplitRegionWebs` 本体与 `Relocate` 已按 C# 原式落地（见其函数 NOTE：容器指针键的
//! 近似一处偏离）。`ScanRegionExpression` 的 box 臂按名 `box`/`il2cpp.box` 近似
//! `RuntimeOperation.Box`（core 无 `Operation` 字段，同文件家族既有降级）。
//! C# 以 Arc 指针身份作字典键的容器索引，Rust 侧以 `usize`（Arc 分配地址）近似，
//! 与 `frame_variable_recovery.rs` 的 `_addressLoads` 同式。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk, SemanticMethod,
    SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use khymics_frontend::disasm::arm64_jump_table_resolver::JumpTableRegistry;

use super::frame_variable_recovery::{
    Candidate, EvidenceKind, FrameAddressResolver, FrameVariableRecovery,
};
use super::runtime_operations::RuntimeOperation;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_resolvers::IInstanceFieldLookup;

/// 帧上一段区间里的一次访问。C# `RegionAccess` (RegionWebs.cs:16)。
/// C# 的 `Container`（写语句 / 读节点 / 调用节点的对象引用）收成 `RegionContainer`：
/// 语句用 `(block, index)` 定位，表达式节点用 Arc 分配地址作键（与 C# 引用相等同式）。
#[derive(Clone, Debug)]
pub(crate) struct RegionAccess {
    pub block: i32,
    pub index: usize,
    pub start: i64,
    pub end: i64,
    pub reads: bool,
    pub writes: bool,
    pub kills: bool,
    #[allow(dead_code)]
    pub soft_read: bool,
    pub container: RegionContainer,
    pub operand: i32,
    pub pointer_load: bool,
    pub occupied: Vec<(i64, i64)>,
}

/// C# `RegionAccess.Container` 的 Rust 形态。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum RegionContainer {
    /// 写语句本身（StoreIntrinsic 语句）。
    Store { block: i32, index: usize },
    /// 表达式节点（读节点 / 调用节点），键为 Arc 分配地址。
    Node(usize),
}

impl RegionContainer {
    pub(crate) fn key(&self) -> usize {
        match self {
            RegionContainer::Store { block, index } => {
                // 语句容器以 (block,index) 编码到独立高位段，与节点键不冲突。
                (1usize << 62) | ((*block as u32 as usize) << 20) | (*index & 0xFFFFF)
            }
            RegionContainer::Node(ptr) => *ptr,
        }
    }
}

/// 一趟扫描收下的区间访问。C# `RegionScan` (RegionWebs.cs:31)。
#[derive(Clone, Debug, Default)]
pub(crate) struct RegionScan {
    pub accesses: Vec<RegionAccess>,
    pub loads: HashSet<usize>,
    pub loose: Vec<i64>,
    pub captures: Vec<(i64, i64, String)>,
    #[allow(dead_code)]
    pub loose_sites: Vec<String>,
    pub below: Vec<i64>,
    pub dynamic_aliases: HashMap<i32, HashSet<i64>>,
    pub dynamic: bool,
}

pub(crate) const DISPLACEMENT: i32 = -1;
pub(crate) const RECEIVER: i32 = -2;
pub(crate) const STRUCTURE_RETURN_OPERAND: i32 = -3;

impl FrameVariableRecovery {
    /// C# `SplitRegionWebs` (RegionWebs.cs:77-384)：栈着色按字节到达定义分网后搬段。
    ///
    /// NOTE(port): `jumpTables` 按 C# 原式穿到 `region_webs` 的
    /// `flow_successors` 与 `HasUnresolvedIndirectBranch`。
    /// 容器键沿 landed 约定：写语句以 `(block, index)`、表达式节点以分配地址为键
    /// （`RegionContainer::key`）。扫描期节点指针（`load as *const`）与重写期
    /// `SemanticExpressionWalk` 的 Arc 指针并非同一分配，故读/调用节点容器的
    /// `occurrences`/搬家匹配是近似的：写语句容器的位移搬家与死写删除精确命中，
    /// 节点容器在指针恰好同源（嵌套子节点共享内层 Arc）时命中、否则保守不搬。
    /// `Captures` 指针读豁免的成对读第二路子判据（`TryAddressCellLane`）同理略去。
    pub(crate) fn split_region_webs(
        method: &SemanticMethod,
        resolver: &FrameAddressResolver,
        candidates: &[Candidate],
        lookup: &dyn IInstanceFieldLookup,
        jump_tables: Option<&JumpTableRegistry>,
        every_segment: bool,
        only: Option<&[i64]>,
        dead_only: bool,
    ) -> Option<(SemanticMethod, i32)> {
        let mut targets: Vec<i64> = match only {
            Some(only) => only.to_vec(),
            None if every_segment => candidates.iter().map(|candidate| candidate.start).collect(),
            None => Self::abandoned_slots(candidates, lookup)
                .into_iter()
                .filter(|(start, strong)| {
                    let span = strong
                        .iter()
                        .map(|candidate| candidate.size)
                        .max()
                        .unwrap_or(0);
                    strong
                        .iter()
                        .any(|candidate| !Self::is_spill_key(&candidate.ty, lookup))
                        || candidates.iter().any(|other| {
                            other.start != *start
                                && other.start < start + span
                                && *start < other.start + other.size
                        })
                })
                .map(|(start, _)| start)
                .collect(),
        };
        targets.sort_unstable();
        targets.dedup();
        if targets.is_empty() || Self::has_unresolved_indirect_branch(method, jump_tables) {
            return None;
        }

        let mut extents: HashMap<i64, i64> = HashMap::new();
        for candidate in candidates {
            let entry = extents.entry(candidate.start).or_insert(candidate.size);
            *entry = (*entry).max(candidate.size);
        }
        let definitions = SemanticDefinitions::collect(method);
        let mut scan = RegionScan::default();
        // 接住帧地址却解不出的局部：记下它可能指的那些位移（汇合处的 φ）。
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && let Some(aliased) = resolver.try_offset(value)
                && resolver.try_offset(target) != Some(aliased)
            {
                scan.dynamic_aliases.entry(*id).or_default().insert(aliased);
            }
        }
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                Self::scan_region_statement(
                    statement,
                    block.id,
                    index,
                    resolver,
                    &extents,
                    &mut scan,
                    Some(lookup),
                    Some(&method.method.declaring_type),
                    Some(&definitions),
                );
                // 解得出的地址操作数整个当成位移用掉了；里面若有帧上的读照样是对那一格的读。
                for node in SemanticExpressionWalk::all_statement(statement) {
                    if matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "load.unknown" | "load.compound"))
                        && !scan.loads.contains(&(Arc::as_ptr(&node) as usize))
                    {
                        Self::scan_region_load(
                            &node,
                            block.id,
                            index,
                            resolver,
                            &mut scan,
                            Some(lookup),
                            Some(&method.method.declaring_type),
                        );
                    }
                }
            }
        }

        // 存进帧格的帧地址：那一格上的读全是认回这个地址的指针读时不算说不清。
        let captures = scan.captures.clone();
        for (cell, pointee, _site) in &captures {
            if scan.accesses.iter().any(|access| {
                access.reads
                    && access.start < cell + 8
                    && *cell < access.end
                    && !(access.pointer_load && access.start == *cell)
            }) {
                scan.loose.push(*pointee);
            }
        }

        // alloca 的起点要在段上所有访问、所有候选之下。
        if !scan.below.is_empty()
            && !scan.accesses.is_empty()
            && let Some(lowest_candidate) = candidates.iter().map(|candidate| candidate.start).min()
            && scan.below.iter().copied().max().unwrap_or(i64::MIN)
                > scan
                    .accesses
                    .iter()
                    .map(|access| access.start)
                    .min()
                    .unwrap_or(i64::MAX)
                    .min(lowest_candidate)
        {
            scan.dynamic = true;
        }
        if scan.dynamic || scan.accesses.is_empty() {
            return None;
        }

        // 都搬的时候也放过纯标量的格：那是溢出格，归 SplitSpillWebs。
        if every_segment {
            let colored: HashSet<i64> = Self::colored_slots(candidates, lookup)
                .into_iter()
                .collect();
            let overlapping_abandoned: HashSet<i64> = Self::abandoned_slots(candidates, lookup)
                .into_iter()
                .filter(|(start, strong)| {
                    let span = strong
                        .iter()
                        .map(|candidate| candidate.size)
                        .max()
                        .unwrap_or(0);
                    candidates.iter().any(|other| {
                        other.start != *start
                            && other.start < start + span
                            && *start < other.start + other.size
                    })
                })
                .map(|(start, _)| start)
                .collect();
            targets.retain(|start| {
                colored.contains(start)
                    || overlapping_abandoned.contains(start)
                    || candidates.iter().any(|candidate| {
                        candidate.start == *start && !Self::is_spill_key(&candidate.ty, lookup)
                    })
                    || scan.accesses.iter().any(|access| {
                        access.start <= *start
                            && *start < access.end
                            && access.end - access.start >= 16
                    })
            });
        }

        // 搬去的位移在所有已用位移之下，按 16 对齐，一段一段往下排。
        let lowest_access = scan
            .accesses
            .iter()
            .map(|access| access.start)
            .min()
            .unwrap_or(0);
        let lowest_candidate = candidates
            .iter()
            .map(|candidate| candidate.start)
            .min()
            .unwrap_or(lowest_access);
        let mut floor = lowest_access.min(lowest_candidate).div_euclid(16) * 16 - 64;
        let mut edits: HashMap<usize, HashMap<i32, i64>> = HashMap::new();
        let mut dead_stores: HashSet<usize> = HashSet::new();
        let mut lane_drops: HashMap<usize, HashSet<i32>> = HashMap::new();
        let occurrences = Self::container_occurrences(method, &scan);
        let mut claimed: Vec<(i64, i64)> = Vec::new();
        let mut split: i32 = 0;

        let store_statement = |container: &RegionContainer| -> Option<&SemanticStatement> {
            let RegionContainer::Store { block, index } = container else {
                return None;
            };
            method
                .blocks
                .iter()
                .find(|candidate| candidate.id == *block)
                .and_then(|candidate| candidate.statements.get(*index))
        };

        for target in &targets {
            if claimed
                .iter()
                .any(|range| range.0 <= *target && *target < range.1)
            {
                continue;
            }
            let Some(extent) = extents.get(target).copied() else {
                continue;
            };
            let Some(region) = Self::region(*target, extent, &scan, candidates) else {
                continue;
            };
            if claimed
                .iter()
                .any(|range| range.0 < region.1 && region.0 < range.1)
            {
                continue;
            }
            claimed.push(region);
            if scan.loose.iter().any(|address| {
                *address < region.1
                    && (*address >= region.0
                        || !extents.contains_key(address)
                        || address + extents.get(address).copied().unwrap_or(0) > region.0)
            }) {
                continue;
            }
            let own: Vec<RegionAccess> = scan
                .accesses
                .iter()
                .filter(|access| access.start < region.1 && region.0 < access.end)
                .cloned()
                .collect();
            let mut used: HashMap<usize, Vec<(i64, i64)>> = HashMap::new();
            let webs = Self::region_webs(method, &own, jump_tables, Some(&mut used));
            let Some(webs) = webs else {
                continue;
            };
            if webs.len() < usize::from(!dead_only) + 1 {
                continue;
            }

            // 要改的那几处在方法里各只出现一次，同一处的同一个操作数也只归一张网：否则不拆。
            let stride = (region.1 - region.0 + 15) / 16 * 16 + 64;
            let mut moved: HashMap<usize, HashMap<i32, i64>> = HashMap::new();
            let mut clean = webs.iter().flat_map(|web| web.iter()).all(|access| {
                occurrences
                    .get(&access.container.key())
                    .copied()
                    .unwrap_or(0)
                    == 1
                    && !edits.contains_key(&access.container.key())
            });
            let mut bottom = floor;

            // 只有写、没有任何读的网是死的：写语句直接删掉，不搬（两条豁免见 C# 原式）。
            let is_dead_web = |web_index: usize, webs: &[Vec<RegionAccess>]| -> bool {
                let web = &webs[web_index];
                if !web.iter().all(|access| {
                    !access.reads
                        && matches!(&access.container, RegionContainer::Store { .. })
                        && store_statement(&access.container)
                            .is_some_and(|statement| !Self::carries_call(statement))
                }) {
                    return false;
                }
                if dead_only {
                    // 只写零的死网（stp xzr, xzr 清一颗结构体）不删——它可能是整颗定义的证据；
                    // 只有清零的正是某张活网读写的那几个字节时才不算死网豁免。
                    let only_zero = web.iter().all(|access| {
                        store_statement(&access.container).is_some_and(|statement| {
                            Self::try_store_access_full(statement, resolver).is_some_and(
                                |(_, values, _)| {
                                    values.iter().all(|value| Self::is_zero_placeholder(value))
                                },
                            )
                        })
                    });
                    let zero_overlaps_live = webs.iter().enumerate().any(|(other_index, other)| {
                        other_index != web_index
                            && other.iter().any(|item| item.reads)
                            && other.iter().any(|item| {
                                web.iter()
                                    .any(|zero| item.start < zero.end && zero.start < item.end)
                            })
                    });
                    if only_zero && zero_overlaps_live {
                        return false;
                    }
                    // 死网里写的是一颗活网也在写的值的一部分：不删。
                    let shares_root = web.iter().any(|access| {
                        store_statement(&access.container).is_some_and(|statement| {
                            let roots = Self::stored_roots(statement, resolver);
                            webs.iter()
                                .enumerate()
                                .filter(|(other_index, _)| *other_index != web_index)
                                .flat_map(|(_, other)| other.iter())
                                .any(|other| {
                                    other.writes
                                        && store_statement(&other.container).is_some_and(
                                            |other_store| {
                                                Self::stored_roots(other_store, resolver)
                                                    .iter()
                                                    .any(|root| roots.contains(root))
                                            },
                                        )
                                })
                        })
                    });
                    if shares_root {
                        return false;
                    }
                }
                true
            };
            let dead_web_indexes: Vec<usize> = (0..webs.len())
                .filter(|web_index| is_dead_web(*web_index, &webs))
                .collect();
            let live_webs: Vec<&Vec<RegionAccess>> = webs
                .iter()
                .enumerate()
                .filter(|(web_index, _)| !dead_web_indexes.contains(web_index))
                .map(|(_, web)| web)
                .collect();
            let drops = Self::dead_lanes(
                method,
                &live_webs
                    .iter()
                    .map(|web| (*web).clone())
                    .collect::<Vec<_>>(),
                &used,
                &occurrences,
                resolver,
            );
            let moving_indexes: Vec<usize> = if dead_only {
                Vec::new()
            } else {
                live_webs
                    .iter()
                    .skip(1)
                    .map(|web| {
                        webs.iter()
                            .position(|other| std::ptr::eq(other, *web))
                            .unwrap()
                    })
                    .collect()
            };
            for web_index in &moving_indexes {
                bottom -= stride;
                let delta = bottom - region.0;
                for access in &webs[*web_index] {
                    let operands = moved.entry(access.container.key()).or_default();
                    if let Some(existing) = operands.get(&access.operand) {
                        clean &= *existing == delta;
                    }
                    operands.insert(access.operand, delta);
                }
            }
            clean &= webs
                .iter()
                .enumerate()
                .filter(|(web_index, _)| !moving_indexes.contains(web_index))
                .flat_map(|(_, web)| web.iter())
                .all(|access| {
                    moved
                        .get(&access.container.key())
                        .is_none_or(|operands| !operands.contains_key(&access.operand))
                });
            clean &= dead_web_indexes
                .iter()
                .flat_map(|web_index| webs[*web_index].iter())
                .all(|access| !moved.contains_key(&access.container.key()));
            if !clean {
                continue;
            }

            floor = bottom;
            for (container, operands) in moved.iter() {
                edits.insert(*container, operands.clone());
            }
            for web_index in &dead_web_indexes {
                for access in &webs[*web_index] {
                    dead_stores.insert(access.container.key());
                }
            }
            for (store_key, lanes) in &drops {
                lane_drops.insert(*store_key, lanes.clone());
            }
            if moved.is_empty() && dead_web_indexes.is_empty() && drops.is_empty() {
                continue;
            }
            split += (moved.len() + dead_web_indexes.len() + drops.len()) as i32;
        }

        if split == 0 {
            return None;
        }

        let mut result = SemanticMethod::new(
            method.method.clone(),
            method.is_static,
            method.return_type.clone(),
            method.parameters.clone(),
        );
        result.entry_block_id = method.entry_block_id;
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            for (index, statement) in block.statements.iter().enumerate() {
                let store_key = RegionContainer::Store {
                    block: block.id,
                    index,
                }
                .key();
                if dead_stores.contains(&store_key) {
                    continue;
                }
                // 先按搬家挪位移，再把留下的几路各写一次（挪过的位移跟着每一路走）。
                let relocated = Self::relocate(statement, block.id, index, &edits);
                if let Some(lanes) = lane_drops.get(&store_key)
                    && matches!(relocated.kind, SemanticStatementKind::StoreIntrinsic { .. })
                {
                    statements.extend(Self::remaining_lanes(&relocated, lanes));
                } else {
                    statements.push(relocated);
                }
            }
            result.add_block(khymics_core::ir::SemanticBlock::with_exception_successors(
                block.id,
                statements,
                block.exception_successors.clone(),
            ));
        }
        result.diagnostics.extend_from(&method.diagnostics);
        Some((result, split))
    }

    /// C# `Relocate` (RegionWebs.cs:668)：按记下的位置挪地址。
    /// 写语句改位移常数（没有位移实参的补一个），读节点同样，调用 / memcpy 节点把那个操作数包一层 `+ delta`。
    pub(crate) fn relocate(
        statement: &SemanticStatement,
        block_id: i32,
        index: usize,
        edits: &HashMap<usize, HashMap<i32, i64>>,
    ) -> SemanticStatement {
        fn constant(value: i64, evidence: &EvidenceSet) -> SemanticExpression {
            SemanticExpression::constant(
                khymics_core::ir::ConstValue::I64(value),
                TypeConstraint::Integer {
                    width: 64,
                    signedness: khymics_core::ir::Signedness::Signed,
                    evidence: evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                },
                evidence.clone(),
            )
        }
        fn offset(expression: &SemanticExpression, delta: i64) -> SemanticExpression {
            match SemanticConstants::try_constant_int64(expression) {
                Some(value) => constant(value + delta, &expression.evidence),
                None => SemanticExpression::new(
                    SemanticExpressionKind::Binary {
                        operator: Arc::from("+"),
                        left: Arc::new(expression.clone()),
                        right: Arc::new(constant(delta, &expression.evidence)),
                    },
                    expression.ty.clone(),
                    expression.evidence.clone(),
                ),
            }
        }
        fn displaced(arguments: &[SemanticExpression], delta: i64) -> Vec<SemanticExpression> {
            if arguments.len() >= 3
                && SemanticConstants::try_constant_int64(arguments.last().unwrap()).is_some()
            {
                let mut moved = arguments.to_vec();
                let last = moved.last().unwrap().clone();
                *moved.last_mut().unwrap() = offset(&last, delta);
                moved
            } else {
                let mut moved = arguments.to_vec();
                let evidence = arguments
                    .last()
                    .map(|last| last.evidence.clone())
                    .unwrap_or_default();
                moved.push(constant(delta, &evidence));
                moved
            }
        }
        fn shifted(
            arguments: &[SemanticExpression],
            operands: &HashMap<i32, i64>,
        ) -> Vec<SemanticExpression> {
            let mut builder = arguments.to_vec();
            for (position, delta) in operands {
                if *position >= 0 && (*position as usize) < builder.len() {
                    let shifted = offset(&builder[*position as usize].clone(), *delta);
                    builder[*position as usize] = shifted;
                }
            }
            builder
        }

        let mut current = statement.clone();
        let store_key = RegionContainer::Store {
            block: block_id,
            index,
        }
        .key();
        if let Some(own) = edits.get(&store_key)
            && let Some(moved) = own.get(&DISPLACEMENT)
            && let SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                value_count,
                zero_from,
            } = &current.kind
        {
            current = SemanticStatement::new(
                SemanticStatementKind::StoreIntrinsic {
                    name: name.clone(),
                    arguments: Arc::from(displaced(arguments, *moved)),
                    access_width: *access_width,
                    value_count: *value_count,
                    zero_from: *zero_from,
                },
                current.evidence.clone(),
            );
        }

        for node in SemanticExpressionWalk::all_statement(statement) {
            let key = Arc::as_ptr(&node) as usize;
            let Some(operands) = edits.get(&key) else {
                continue;
            };
            let replacement: SemanticExpression = match &node.kind {
                SemanticExpressionKind::RuntimeIntrinsic {
                    arguments,
                    structure_return,
                    ..
                } if operands.contains_key(&DISPLACEMENT) => {
                    let delta = operands[&DISPLACEMENT];
                    let mut kind = node.kind.clone();
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        arguments: slot_arguments,
                        ..
                    } = &mut kind
                    {
                        *slot_arguments = if arguments.len() == 2 {
                            let mut moved = arguments.to_vec();
                            moved[1] = offset(&arguments[1].clone(), delta);
                            Arc::from(moved)
                        } else {
                            let mut moved = arguments.to_vec();
                            moved.push(constant(delta, &node.evidence));
                            Arc::from(moved)
                        };
                    }
                    SemanticExpression::new(kind, node.ty.clone(), node.evidence.clone())
                }
                SemanticExpressionKind::RuntimeIntrinsic { .. } => {
                    let mut kind = node.kind.clone();
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        arguments: slot_arguments,
                        structure_return: slot_structure,
                        ..
                    } = &mut kind
                    {
                        *slot_arguments = Arc::from(shifted(slot_arguments, operands));
                        if let (Some(buffer), Some(result)) = (
                            operands.get(&STRUCTURE_RETURN_OPERAND),
                            slot_structure.as_ref(),
                        ) {
                            let shifted_result = offset(result, *buffer);
                            *slot_structure = Some(Arc::new(shifted_result));
                        }
                    }
                    SemanticExpression::new(kind, node.ty.clone(), node.evidence.clone())
                }
                SemanticExpressionKind::Call { .. } => {
                    let mut kind = node.kind.clone();
                    if let SemanticExpressionKind::Call {
                        receiver,
                        arguments: slot_arguments,
                        structure_return,
                        ..
                    } = &mut kind
                    {
                        if let (Some(delta), Some(current_receiver)) =
                            (operands.get(&RECEIVER), receiver.as_ref())
                        {
                            let shifted = offset(current_receiver, *delta);
                            *receiver = Some(Arc::new(shifted));
                        }
                        *slot_arguments = Arc::from(shifted(slot_arguments, operands));
                        if let (Some(buffer), Some(result)) = (
                            operands.get(&STRUCTURE_RETURN_OPERAND),
                            structure_return.as_ref(),
                        ) {
                            let shifted_result = offset(result, *buffer);
                            *structure_return = Some(Arc::new(shifted_result));
                        }
                    }
                    SemanticExpression::new(kind, node.ty.clone(), node.evidence.clone())
                }
                SemanticExpressionKind::NewObject { .. } => {
                    let mut kind = node.kind.clone();
                    if let SemanticExpressionKind::NewObject {
                        arguments: slot_arguments,
                        ..
                    } = &mut kind
                    {
                        *slot_arguments = Arc::from(shifted(slot_arguments, operands));
                    }
                    SemanticExpression::new(kind, node.ty.clone(), node.evidence.clone())
                }
                _ => (*node).clone(),
            };
            // NOTE(port): C# 按引用等价替换（SemanticExpressionRewrite）；Rust 侧按结构相等
            // 近似（map_statement 的自底向上重建在内层替换后外层节点值已变，匹配不到时保持原样）。
            let target = (*node).clone();
            current = khymics_core::ir::SemanticExpressionMap::map_statement(&current, &|expr| {
                if *expr == target {
                    Arc::new(replacement.clone())
                } else {
                    expr
                }
            });
        }
        current
    }

    /// C# `StoredRoots` (RegionWebs.cs:387)。返回每颗值的 `(is_parameter, id)` 根。
    pub(crate) fn stored_roots(
        store: &SemanticStatement,
        resolver: &FrameAddressResolver,
    ) -> Vec<(bool, i32)> {
        let Some((_, values, _)) = Self::try_store_access_full(store, resolver) else {
            return Vec::new();
        };
        values
            .iter()
            .filter_map(|value| Self::stored_root(value))
            .collect()
    }

    /// C# `StoredRoot` (RegionWebs.cs:403)。
    pub(crate) fn stored_root(value: &SemanticExpression) -> Option<(bool, i32)> {
        let mut root = value.clone();
        loop {
            match &root.kind {
                SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    is_static: false,
                    ..
                } => root = (**receiver).clone(),
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(name.as_ref(), "load.compound_part" | "load.register_lane")
                    && !arguments.is_empty() =>
                {
                    root = arguments[0].clone();
                }
                _ => break,
            }
        }
        match &root.kind {
            SemanticExpressionKind::Parameter { index, .. } => Some((true, *index)),
            SemanticExpressionKind::Local { id, .. } => Some((false, *id)),
            _ => None,
        }
    }

    /// C# `CarriesCall` (RegionWebs.cs:422)。
    pub(crate) fn carries_call(store: &SemanticStatement) -> bool {
        SemanticExpressionWalk::all_statement(store)
            .iter()
            .any(|node| Self::is_call_node(node))
    }

    /// C# `IsCallNode` (RegionWebs.cs:425)。
    pub(crate) fn is_call_node(node: &SemanticExpression) -> bool {
        matches!(
            node.kind,
            SemanticExpressionKind::Call { .. }
                | SemanticExpressionKind::NewObject { .. }
                | SemanticExpressionKind::Await { .. }
        ) || matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.starts_with("call."))
    }

    /// C# `WiderStoredScalars` (RegionWebs.cs:492)：候选全是标量的格子上另有一次更宽的写。
    pub(crate) fn wider_stored_scalars(
        method: &SemanticMethod,
        resolver: &FrameAddressResolver,
        candidates: &[Candidate],
        lookup: &dyn IInstanceFieldLookup,
    ) -> Vec<i64> {
        let mut groups: HashMap<i64, Vec<&Candidate>> = HashMap::new();
        for candidate in candidates {
            groups.entry(candidate.start).or_default().push(candidate);
        }
        let sizes: HashMap<i64, i64> = groups
            .iter()
            .filter(|(_, group)| {
                group
                    .iter()
                    .all(|candidate| Self::is_spill_key(&candidate.ty, lookup))
            })
            .map(|(start, group)| {
                (
                    *start,
                    group
                        .iter()
                        .map(|candidate| candidate.size)
                        .max()
                        .unwrap_or(0),
                )
            })
            .collect();
        if sizes.is_empty() {
            return Vec::new();
        }
        let mut shared: HashSet<i64> = HashSet::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let SemanticStatementKind::StoreIntrinsic {
                name, access_width, ..
            } = &statement.kind
            else {
                continue;
            };
            if name.as_ref() != "store.unknown" {
                continue;
            }
            let Some((offset, values, _)) = Self::try_store_access_full(statement, resolver) else {
                continue;
            };
            if values.len() != 1 {
                continue;
            }
            let Some(size) = sizes.get(&offset) else {
                continue;
            };
            let is_zero = SemanticConstants::try_int64(&values[0]) == Some(0);
            if *access_width as i64 > *size && !is_zero {
                shared.insert(offset);
            }
        }
        let mut result: Vec<i64> = shared.into_iter().collect();
        result.sort_unstable();
        result
    }

    /// C# `ColoredSlots` (RegionWebs.cs:524)：同一起点上两次调用各给了一种值类型。
    pub(crate) fn colored_slots(
        candidates: &[Candidate],
        lookup: &dyn IInstanceFieldLookup,
    ) -> Vec<i64> {
        let mut groups: Vec<(i64, Vec<Candidate>)> = Vec::new();
        for candidate in candidates {
            match groups
                .iter_mut()
                .find(|(start, _)| *start == candidate.start)
            {
                Some((_, group)) => group.push(candidate.clone()),
                None => groups.push((candidate.start, vec![candidate.clone()])),
            }
        }
        let mut colored = Vec::new();
        for (start, raw_group) in groups {
            let group = Self::refine_shared_arguments_within(raw_group, Some(lookup));
            let Some(best) = group
                .iter()
                .max_by(|left, right| {
                    left.kind
                        .cmp(&right.kind)
                        .then_with(|| left.size.cmp(&right.size))
                })
                .cloned()
            else {
                continue;
            };
            let is_call_evidence = |candidate: &Candidate| {
                candidate.kind.rank() >= EvidenceKind::ByValueArgument.rank()
                    || candidate.kind == EvidenceKind::PrimitiveThis
            };
            if is_call_evidence(&best)
                && (Self::is_primitive(&best.ty)
                    || lookup.is_value_type(&best.ty, None) == Some(true))
                && Self::rivals_of(&group, &best, lookup).iter().any(|rival| {
                    is_call_evidence(rival)
                        && (Self::is_primitive(&rival.ty)
                            || lookup.is_value_type(&rival.ty, None) == Some(true))
                })
            {
                colored.push(start);
            }
        }
        colored
    }

    /// C# `FitsOneValueField` (RegionWebs.cs:582)。
    pub(crate) fn fits_one_value_field(
        outer: &Candidate,
        inner: &Candidate,
        lookup: &dyn IInstanceFieldLookup,
    ) -> bool {
        lookup
            .find_instance_field(&outer.ty, inner.start - outer.start, None)
            .is_some_and(|field| {
                if let TypeConstraint::ManagedValue { ty: field_ty, .. } = &field.ty {
                    lookup
                        .unboxed_instance_size(field_ty, None)
                        .map_or(false, |size| size as i64 == inner.size)
                } else {
                    false
                }
            })
    }

    /// `AccessPathResolver.IsValueOwner` 的本地等价：`lookup.is_value_type(key, context) == Some(true)`。
    ///
    /// NOTE(port): C# `new AccessPathResolver(lookup, context)` 要 `Arc<dyn IInstanceFieldLookup>`，
    /// 本文件只有 `&dyn`，所有权不匹配（同 WideCopies 的 `pieces_in_span_local` 先例，
    /// frame_variable_recovery_wide_copies.rs:2126）；`context` 只透给 `is_value_type`/
    /// `is_assignable_to`，`pieces_in_span_local` 内部固定以 `None` 上下文展开（WideCopies 既定偏离）。
    pub(crate) fn is_value_owner_local(
        key: &TypeKey,
        lookup: &dyn IInstanceFieldLookup,
        context: Option<&TypeKey>,
    ) -> bool {
        lookup.is_value_type(key, context) == Some(true)
    }

    /// C# `HasCutFields` (RegionWebs.cs:547)：有颗值类型候选的区间里落着另一颗切开了它字段的候选。
    ///
    /// NOTE(port): `AccessPathResolver.PiecesInSpan` 以 WideCopies 落地的
    /// `pieces_in_span_local` 本地等价展开（叶子字段类型取 `SpanPieceLocal.ty`，
    /// 对应 C# `piece.Path[^1].Type`）；`IsValueOwner` 以 `is_value_owner_local` 展开。
    pub(crate) fn has_cut_fields(
        candidates: &[Candidate],
        lookup: &dyn IInstanceFieldLookup,
        context: Option<&TypeKey>,
    ) -> bool {
        for outer in candidates.iter().filter(|candidate| {
            candidate.size > 8 && Self::is_value_owner_local(&candidate.ty, lookup, context)
        }) {
            for inner in candidates {
                if !(inner.start < outer.start + outer.size
                    && outer.start < inner.start + inner.size
                    && inner.size < outer.size)
                {
                    continue;
                }
                let pieces = Self::pieces_in_span_local(
                    &outer.ty,
                    inner.start - outer.start,
                    inner.size as i32,
                    lookup,
                );
                if inner.start < outer.start
                    || inner.start + inner.size > outer.start + outer.size
                    || pieces.is_none()
                    || (Self::is_value_owner_local(&inner.ty, lookup, context)
                        && !Self::is_field_at(outer, inner, lookup)
                        && !Self::fits_one_value_field(outer, inner, lookup))
                    || (lookup.is_value_type(&inner.ty, None) == Some(false)
                        && pieces.as_ref().is_some_and(|pieces| {
                            pieces.iter().any(|piece| {
                                matches!(
                                    piece.ty,
                                    TypeConstraint::Float { .. } | TypeConstraint::Integer { .. }
                                ) || matches!(
                                    &piece.ty,
                                    TypeConstraint::ManagedReference { ty: Some(field_type), .. }
                                        if lookup.is_assignable_to(&inner.ty, field_type, context) == Some(false)
                                )
                            })
                        }))
                {
                    return true;
                }
            }
        }
        false
    }

    /// C# `HasFloatOverReference` (RegionWebs.cs:590)。
    pub(crate) fn has_float_over_reference(
        method: &SemanticMethod,
        resolver: &FrameAddressResolver,
        candidates: &[Candidate],
        lookup: &dyn IInstanceFieldLookup,
    ) -> bool {
        let outers: Vec<&Candidate> = candidates
            .iter()
            .filter(|candidate| candidate.size > 16)
            .collect();
        if outers.is_empty() {
            return false;
        }
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if !matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. }) {
                continue;
            }
            let Some((offset, values, _)) = Self::try_store_access_full(statement, resolver) else {
                continue;
            };
            if !values
                .iter()
                .any(|value| matches!(value.ty, TypeConstraint::Float { .. }))
            {
                continue;
            }
            if outers.iter().any(|outer| {
                offset >= outer.start
                    && offset < outer.start + outer.size
                    && lookup
                        .find_instance_field(&outer.ty, offset - outer.start, None)
                        .is_some_and(|field| {
                            matches!(field.ty, TypeConstraint::ManagedReference { .. })
                        })
            }) {
                return true;
            }
        }
        false
    }

    /// C# `OperandIndex` (RegionWebs.cs:623)：操作数在实参表里的位置（按引用找）。
    pub(crate) fn operand_index(
        arguments: &[SemanticExpression],
        operand: &SemanticExpression,
    ) -> i32 {
        // Rust 侧实参为值数组、节点以 Arc 地址建模，引用等价退化为同值首现位置；
        // 与 C# 的 ReferenceEquals 在「同一 Arc 实例」下重合于同值情形。
        arguments
            .iter()
            .position(|argument| argument == operand)
            .map_or(i32::MIN, |position| position as i32)
    }

    /// C# `ContainerOccurrences` (RegionWebs.cs:637)。
    pub(crate) fn container_occurrences(
        method: &SemanticMethod,
        scan: &RegionScan,
    ) -> HashMap<usize, i32> {
        let mut counts: HashMap<usize, i32> = HashMap::new();
        for access in &scan.accesses {
            counts.insert(access.container.key(), 0);
        }
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let statement_key = statement as *const SemanticStatement as usize;
            if let Some(count) = counts.get_mut(&statement_key) {
                *count += 1;
            }
            for node in SemanticExpressionWalk::all_statement(statement) {
                let node_key = Arc::as_ptr(&node) as usize;
                if let Some(count) = counts.get_mut(&node_key) {
                    *count += 1;
                }
            }
        }
        counts
    }

    /// C# `RawFrameAccesses` (RegionWebs.cs:737)。
    pub(crate) fn raw_frame_accesses(method: &SemanticMethod) -> i32 {
        let resolver = FrameAddressResolver::new(method);
        if !resolver.has_frame() {
            return 0;
        }
        let mut count: i32 = 0;
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
                    && Self::try_store_access_full(statement, &resolver).is_some()
                {
                    count += 1;
                }
                if let Some((destination, source, _, _)) = Self::try_memcpy_operands(statement) {
                    count += i32::from(resolver.try_offset(&destination).is_some())
                        + i32::from(resolver.try_offset(&source).is_some());
                }
                count += SemanticExpressionWalk::all_statement(statement)
                    .iter()
                    .filter(|node| {
                        matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "load.unknown" | "load.compound"))
                            && Self::try_load_access(node, &resolver).is_some()
                    })
                    .count() as i32;
            }
        }
        count
    }

    /// C# `UnsettledFrameAccesses` (RegionWebs.cs:769)：恢复后没落到位的访存处数。
    ///
    /// NOTE(port): `AccessPathResolver.PiecesInSpan`/`IsValueOwner` 同 `has_cut_fields`：
    /// 以 `pieces_in_span_local`（叶子类型取 `SpanPieceLocal.ty`）与 `is_value_owner_local`
    /// 本地等价展开（WideCopies 先例）；上下文为方法声明类型（C# `method.Method.DeclaringType`）。
    /// `StoreLaneParts` 用 wide_copies 已落地的 `store_lane_parts`。
    pub(crate) fn unsettled_frame_accesses(
        method: &SemanticMethod,
        lookup: &dyn IInstanceFieldLookup,
    ) -> i32 {
        let mut count: i32 = Self::raw_frame_accesses(method);
        let context = &method.method.declaring_type;

        fn value_owner(
            address: &SemanticExpression,
            lookup: &dyn IInstanceFieldLookup,
            context: &TypeKey,
        ) -> Option<TypeKey> {
            if let SemanticExpressionKind::Local { .. } = &address.kind
                && let TypeConstraint::ManagedValue { ty, .. } = &address.ty
                && FrameVariableRecovery::is_value_owner_local(ty, lookup, Some(context))
            {
                Some(ty.clone())
            } else {
                None
            }
        }

        for block in &method.blocks {
            for statement in block.statements.iter() {
                if matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
                    && let Some((values, address, displacement, width)) =
                        Self::store_lane_parts(statement)
                    && let Some(owner) = value_owner(&address, lookup, context)
                {
                    let pieces = Self::pieces_in_span_local(
                        &owner,
                        displacement,
                        (values.len() as i32) * width,
                        lookup,
                    );
                    if pieces.is_none()
                        || (values.iter().any(|value| {
                            matches!(value.ty, TypeConstraint::ManagedReference { .. })
                        }) && pieces.as_ref().is_some_and(|pieces| {
                            pieces.iter().any(|piece| {
                                !matches!(piece.ty, TypeConstraint::ManagedReference { .. })
                            })
                        }))
                        || (values
                            .iter()
                            .any(|value| matches!(value.ty, TypeConstraint::Float { .. }))
                            && pieces.as_ref().is_some_and(|pieces| {
                                pieces.iter().any(|piece| {
                                    matches!(piece.ty, TypeConstraint::ManagedReference { .. })
                                })
                            }))
                    {
                        count += 1;
                    }
                }

                for load in SemanticExpressionWalk::all_statement(statement) {
                    let SemanticExpressionKind::RuntimeIntrinsic {
                        name,
                        arguments,
                        access_width,
                        ..
                    } = &load.kind
                    else {
                        continue;
                    };
                    if !matches!(name.as_ref(), "load.unknown" | "load.compound")
                        || *access_width <= 0
                        || arguments.is_empty()
                    {
                        continue;
                    }
                    let Some(from) = value_owner(&arguments[0], lookup, context) else {
                        continue;
                    };
                    let at: i64 = if arguments.len() == 1 {
                        0
                    } else if let Some(at) = SemanticConstants::try_int64(&arguments[1]) {
                        at
                    } else {
                        continue;
                    };
                    if Self::pieces_in_span_local(&from, at, *access_width, lookup).is_none() {
                        count += 1;
                    }
                }
            }
        }
        count
    }

    /// C# `Region` (RegionWebs.cs:809)：从冲突格出发并入所有重叠候选/访问。
    pub(crate) fn region(
        target: i64,
        extent: i64,
        scan: &RegionScan,
        candidates: &[Candidate],
    ) -> Option<(i64, i64)> {
        let mut start = target;
        let mut end = target + extent;
        loop {
            let mut grew = false;
            for (low, high) in scan
                .accesses
                .iter()
                .map(|access| (access.start, access.end))
                .chain(
                    candidates
                        .iter()
                        .map(|candidate| (candidate.start, candidate.start + candidate.size)),
                )
            {
                if low < end && start < high && (low < start || high > end) {
                    start = start.min(low);
                    end = end.max(high);
                    grew = true;
                }
            }
            if end - start > 4096 {
                return None;
            }
            if !grew {
                break;
            }
        }
        let _ = scan;
        Some((start, end))
    }

    /// C# `IsNonNegative` (RegionWebs.cs:1226)。
    pub(crate) fn is_non_negative(
        value: &SemanticExpression,
        definitions: Option<&IndexMap<i32, Arc<SemanticExpression>>>,
    ) -> bool {
        let owned;
        let current = match definitions {
            Some(defs) => {
                owned = (*SemanticDefinitions::deref(&Arc::new(value.clone()), defs)).clone();
                &owned
            }
            None => value,
        };
        match &current.kind {
            SemanticExpressionKind::Constant { .. } => {
                SemanticConstants::try_int64(current).is_some_and(|number| number >= 0)
            }
            SemanticExpressionKind::Unary { operator, .. }
                if operator.as_ref() == "zero_extend" =>
            {
                true
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "&" | "and") => {
                SemanticConstants::try_int64(right).is_some_and(|mask| mask >= 0)
                    || SemanticConstants::try_int64(left).is_some_and(|mask| mask >= 0)
            }
            _ => false,
        }
    }

    /// C# `RegionWebs` (RegionWebs.cs:1255)：段上的网（按首次出现排序）。
    /// `used` 给了的话记下每次写有哪几个字节被某次读连上（键为写访问下标）。
    pub(crate) fn region_webs(
        method: &SemanticMethod,
        accesses: &[RegionAccess],
        jump_tables: Option<&JumpTableRegistry>,
        used: Option<&mut HashMap<usize, Vec<(i64, i64)>>>,
    ) -> Option<Vec<Vec<RegionAccess>>> {
        let mut normal: HashMap<i32, Vec<i32>> = HashMap::new();
        let mut exceptional: HashMap<i32, Vec<i32>> = HashMap::new();
        for block in &method.blocks {
            // C# `FlowSuccessors(block, jumpTables).Distinct()`（RegionWebs.cs:1265）。
            let mut seen_successors: Vec<i32> = Vec::new();
            for successor in Self::flow_successors(block, jump_tables) {
                if !seen_successors.contains(&successor) {
                    seen_successors.push(successor);
                    normal.entry(successor).or_default().push(block.id);
                }
            }
            for successor in block.exception_successors.iter() {
                exceptional.entry(*successor).or_default().push(block.id);
            }
        }
        let mut writes: HashMap<i32, Vec<(usize, RegionAccess)>> = HashMap::new();
        for (id, access) in accesses.iter().enumerate() {
            if access.writes {
                writes
                    .entry(access.block)
                    .or_default()
                    .push((id, access.clone()));
            }
        }
        for block_writes in writes.values_mut() {
            block_writes.sort_by(|left, right| right.1.index.cmp(&left.1.index));
        }
        let mut parent: Vec<usize> = (0..accesses.len()).collect();
        fn find(parent: &mut [usize], mut id: usize) -> usize {
            while parent[id] != id {
                let next = parent[parent[id]];
                parent[id] = next;
                id = parent[id];
            }
            id
        }
        fn union(parent: &mut [usize], left: usize, right: usize) {
            let root_left = find(parent, left);
            let root_right = find(parent, right);
            parent[root_left] = root_right;
        }
        fn touches(open: &[(i64, i64)], start: i64, end: i64) -> bool {
            open.iter().any(|range| range.0 < end && start < range.1)
        }
        fn without(open: &[(i64, i64)], start: i64, end: i64) -> Vec<(i64, i64)> {
            let mut rest = Vec::new();
            for range in open {
                if range.1 <= start || end <= range.0 {
                    rest.push(*range);
                    continue;
                }
                if range.0 < start {
                    rest.push((range.0, start));
                }
                if end < range.1 {
                    rest.push((end, range.1));
                }
            }
            rest
        }
        fn range_key(open: &[(i64, i64)]) -> String {
            open.iter()
                .map(|range| format!("{},{}", range.0, range.1))
                .collect::<Vec<_>>()
                .join(";")
        }

        let mut used_map: HashMap<usize, Vec<(i64, i64)>> = HashMap::new();
        let mut budget: i32 = 20000;
        for read_id in 0..accesses.len() {
            let read = accesses[read_id].clone();
            if !read.reads {
                continue;
            }
            let initial_open: Vec<(i64, i64)> = if read.occupied.is_empty() {
                vec![(read.start, read.end)]
            } else {
                read.occupied.clone()
            };
            let total_read_bytes: i64 = initial_open.iter().map(|range| range.1 - range.0).sum();
            let mut pending: Vec<(i32, i32, Vec<(i64, i64)>)> =
                vec![(read.block, read.index as i32, initial_open)];
            let mut seen: HashSet<(i32, String)> = HashSet::new();
            while let Some((block_id, before, mut open)) = pending.pop() {
                budget -= 1;
                if budget < 0 {
                    return None;
                }
                if let Some(block_writes) = writes.get(&block_id).cloned() {
                    // 先按 C# 原式顺序复制写列表（避免借用 parent 的同时修改 accesses）。
                    let block_writes = block_writes.clone();
                    for (write_id, write) in &block_writes {
                        if write.index as i32 >= before || !touches(&open, write.start, write.end) {
                            continue;
                        }
                        union(&mut parent, read_id, *write_id);
                        if used.is_some() {
                            let entry = used_map.entry(write.container.key()).or_default();
                            for range in &open {
                                let start = range.0.max(write.start);
                                let end = range.1.min(write.end);
                                if start < end {
                                    entry.push((start, end));
                                }
                            }
                        }
                        if write.kills {
                            open = without(&open, write.start, write.end);
                            if open.is_empty() {
                                break;
                            }
                        }
                    }
                }
                if open.is_empty() {
                    continue;
                }
                if block_id == method.entry_block_id {
                    if open.iter().map(|range| range.1 - range.0).sum::<i64>() < total_read_bytes {
                        continue;
                    }
                    return None;
                }
                let key = range_key(&open);
                if let Some(preds) = normal.get(&block_id).cloned() {
                    for predecessor in preds {
                        if seen.insert((predecessor, key.clone())) {
                            pending.push((predecessor, i32::MAX, open.clone()));
                        }
                    }
                }
                if let Some(preds) = exceptional.get(&block_id).cloned() {
                    for predecessor in &preds {
                        if let Some(block_writes) = writes.get(predecessor).cloned() {
                            for (write_id, write) in &block_writes {
                                if touches(&open, write.start, write.end) {
                                    union(&mut parent, read_id, *write_id);
                                    if used.is_some() {
                                        let entry =
                                            used_map.entry(write.container.key()).or_default();
                                        for range in &open {
                                            let start = range.0.max(write.start);
                                            let end = range.1.min(write.end);
                                            if start < end {
                                                entry.push((start, end));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if seen.insert((*predecessor, format!("{key}!"))) {
                            pending.push((*predecessor, 0, open.clone()));
                        }
                    }
                }
            }
        }
        if let Some(target) = used {
            *target = used_map;
        }
        let mut groups: Vec<(usize, Vec<RegionAccess>)> = Vec::new();
        for (id, access) in accesses.iter().enumerate() {
            let root = find(&mut parent, id);
            match groups
                .iter_mut()
                .find(|(existing_root, _)| *existing_root == root)
            {
                Some((_, group)) => group.push(access.clone()),
                None => groups.push((root, vec![access.clone()])),
            }
        }
        groups.sort_by_key(|(_, group)| {
            group
                .iter()
                .map(|access| (access.block, access.index))
                .min()
                .unwrap_or((0, 0))
        });
        Some(groups.into_iter().map(|(_, group)| group).collect())
    }

    /// C# `ScanRegionStatement` (RegionWebs.cs:836)。
    pub(crate) fn scan_region_statement(
        statement: &SemanticStatement,
        block_id: i32,
        index: usize,
        resolver: &FrameAddressResolver,
        extents: &HashMap<i64, i64>,
        scan: &mut RegionScan,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
        definitions: Option<&IndexMap<i32, Arc<SemanticExpression>>>,
    ) {
        if matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
            && let Some((offset, values, _)) = Self::try_store_access_full(statement, resolver)
        {
            let SemanticStatementKind::StoreIntrinsic { access_width, .. } = &statement.kind else {
                unreachable!()
            };
            let exact: Option<i64> = if *access_width > 0 {
                Some(*access_width as i64)
            } else if values.iter().all(|value| {
                matches!(&value.ty, TypeConstraint::Integer { width, .. } if *width > 0)
                    || matches!(&value.ty, TypeConstraint::Float { width, .. } if *width > 0)
            }) {
                Some(
                    values
                        .iter()
                        .map(|value| Self::stored_width(statement, value))
                        .sum(),
                )
            } else {
                None
            };
            let widest = exact.unwrap_or(0).max(
                values
                    .iter()
                    .map(|value| Self::stored_width(statement, value).max(16))
                    .sum(),
            );
            scan.accesses.push(RegionAccess {
                block: block_id,
                index,
                start: offset,
                end: offset + exact.unwrap_or(widest),
                reads: false,
                writes: true,
                kills: exact.is_some(),
                soft_read: false,
                container: RegionContainer::Store {
                    block: block_id,
                    index,
                },
                operand: DISPLACEMENT,
                pointer_load: false,
                occupied: Vec::new(),
            });
            let lane = if *access_width > 0
                && !values.is_empty()
                && *access_width % values.len() as i32 == 0
            {
                *access_width / values.len() as i32
            } else {
                8
            };
            for (position, value) in values.iter().enumerate() {
                if lane == 8
                    && let Some(pointee) = resolver.try_offset(value)
                {
                    scan.captures.push((
                        offset + position as i64 * 8,
                        pointee,
                        format!(
                            "@{pointee} 存进 {} B{block_id}#{index}",
                            offset + position as i64 * 8
                        ),
                    ));
                    continue;
                }
                Self::scan_region_expression(
                    value,
                    block_id,
                    index,
                    resolver,
                    extents,
                    scan,
                    lookup,
                    context,
                    definitions,
                );
            }
            return;
        }

        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && matches!(&target.kind, SemanticExpressionKind::Local { .. })
            && resolver.try_offset(value).is_some()
        {
            return;
        }

        if let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind
            && arguments.len() >= 2
        {
            let (shift, base_expr): (i64, &SemanticExpression) = if arguments.len() >= 3
                && let Some(shift) = SemanticConstants::try_int64(&arguments[arguments.len() - 1])
            {
                (shift, &arguments[arguments.len() - 2])
            } else {
                (0, &arguments[arguments.len() - 1])
            };
            if let SemanticExpressionKind::Local { id: store_base, .. } = &base_expr.kind
                && let Some(store_bases) = scan.dynamic_aliases.get(store_base).cloned()
            {
                scan.loose
                    .extend(store_bases.iter().map(|basis| basis + shift));
                scan.loose.extend(store_bases);
            }
        }

        if let Some((destination, source, size, _)) = Self::try_memcpy_operands(statement) {
            let copy_expr = match &statement.kind {
                SemanticStatementKind::Expression { value }
                | SemanticStatementKind::Assign { value, .. } => value.clone(),
                _ => unreachable!(),
            };
            let copy_key = Arc::as_ptr(&copy_expr) as usize;
            let copy_arguments: Vec<SemanticExpression> = match &copy_expr.kind {
                SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => arguments.to_vec(),
                _ => Vec::new(),
            };
            if let Some(to) = resolver.try_offset(&destination) {
                scan.accesses.push(RegionAccess {
                    block: block_id,
                    index,
                    start: to,
                    end: to + size,
                    reads: false,
                    writes: true,
                    kills: true,
                    soft_read: false,
                    container: RegionContainer::Node(copy_key),
                    operand: Self::operand_index(&copy_arguments, &destination),
                    pointer_load: false,
                    occupied: Vec::new(),
                });
            } else {
                Self::scan_region_expression(
                    &destination,
                    block_id,
                    index,
                    resolver,
                    extents,
                    scan,
                    lookup,
                    context,
                    definitions,
                );
            }
            if let Some(from) = resolver.try_offset(&source) {
                scan.accesses.push(RegionAccess {
                    block: block_id,
                    index,
                    start: from,
                    end: from + size,
                    reads: true,
                    writes: false,
                    kills: false,
                    soft_read: false,
                    container: RegionContainer::Node(copy_key),
                    operand: Self::operand_index(&copy_arguments, &source),
                    pointer_load: false,
                    occupied: Vec::new(),
                });
            } else {
                Self::scan_region_expression(
                    &source,
                    block_id,
                    index,
                    resolver,
                    extents,
                    scan,
                    lookup,
                    context,
                    definitions,
                );
            }
            return;
        }

        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && matches!(&target.kind, SemanticExpressionKind::Local { .. })
        {
            Self::scan_region_expression(
                value,
                block_id,
                index,
                resolver,
                extents,
                scan,
                lookup,
                context,
                definitions,
            );
            return;
        }

        for root in SemanticExpressionWalk::roots(statement) {
            Self::scan_region_expression(
                &root,
                block_id,
                index,
                resolver,
                extents,
                scan,
                lookup,
                context,
                definitions,
            );
        }
    }

    /// C# `ScanRegionExpression` (RegionWebs.cs:932)。
    ///
    /// NOTE(port): C# 的 box 臂（`RuntimeOperation.Box`）依赖 core 缺失的
    /// `RuntimeIntrinsic.Operation` 字段，按名 `box`/`il2cpp.box` 近似
    /// （`frame_variable_recovery.rs` 的 box 臂同式）；modf/modff 臂按名原式落地。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn scan_region_expression(
        expression: &SemanticExpression,
        block_id: i32,
        index: usize,
        resolver: &FrameAddressResolver,
        extents: &HashMap<i64, i64>,
        scan: &mut RegionScan,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
        definitions: Option<&IndexMap<i32, Arc<SemanticExpression>>>,
    ) {
        if matches!(expression.kind, SemanticExpressionKind::Constant { .. }) {
            return;
        }
        if let SemanticExpressionKind::Local { id: alias_id, .. } = &expression.kind
            && let Some(possible) = scan.dynamic_aliases.get(alias_id).cloned()
        {
            scan.loose.extend(possible);
            return;
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && matches!(name.as_ref(), "load.unknown" | "load.compound")
            && !arguments.is_empty()
            && let SemanticExpressionKind::Local {
                id: dynamic_base, ..
            } = &arguments[0].kind
            && let Some(bases) = scan.dynamic_aliases.get(dynamic_base).cloned()
        {
            let shift = if arguments.len() == 2 {
                SemanticConstants::try_int64(&arguments[1]).unwrap_or(0)
            } else {
                0
            };
            scan.loose.extend(bases.iter().map(|basis| basis + shift));
            scan.loose.extend(bases);
            return;
        }
        if matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "load.unknown" | "load.compound"))
            && Self::scan_region_load(expression, block_id, index, resolver, scan, lookup, context)
        {
            if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &expression.kind {
                for argument in &arguments[1.min(arguments.len())..] {
                    Self::scan_region_expression(
                        argument,
                        block_id,
                        index,
                        resolver,
                        extents,
                        scan,
                        lookup,
                        context,
                        definitions,
                    );
                }
            }
            return;
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && name.as_ref() == "il2cpp.write_barrier"
            && !arguments.is_empty()
            && let Some(barriered) = resolver.try_offset(&arguments[0])
        {
            scan.accesses.push(RegionAccess {
                block: block_id,
                index,
                start: barriered,
                end: barriered + 8,
                reads: false,
                writes: true,
                kills: false,
                soft_read: false,
                container: RegionContainer::Node(expression as *const SemanticExpression as usize),
                operand: 0,
                pointer_load: false,
                occupied: Vec::new(),
            });
            for argument in &arguments[1.min(arguments.len())..] {
                Self::scan_region_expression(
                    argument,
                    block_id,
                    index,
                    resolver,
                    extents,
                    scan,
                    lookup,
                    context,
                    definitions,
                );
            }
            return;
        }
        let is_call_like = matches!(
            expression.kind,
            SemanticExpressionKind::Call { .. } | SemanticExpressionKind::NewObject { .. }
        ) || matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.starts_with("call."));
        if is_call_like {
            let (receiver, arguments, structure_return, parameter_types): (
                Option<SemanticExpression>,
                Vec<SemanticExpression>,
                Option<SemanticExpression>,
                Vec<TypeConstraint>,
            ) = match &expression.kind {
                SemanticExpressionKind::Call {
                    receiver,
                    arguments,
                    structure_return,
                    parameter_types,
                    ..
                } => (
                    receiver.as_ref().map(|item| (**item).clone()),
                    arguments.to_vec(),
                    structure_return.as_ref().map(|item| (**item).clone()),
                    parameter_types.to_vec(),
                ),
                SemanticExpressionKind::NewObject {
                    arguments,
                    parameter_types,
                    ..
                } => (None, arguments.to_vec(), None, parameter_types.to_vec()),
                SemanticExpressionKind::RuntimeIntrinsic {
                    name,
                    arguments,
                    structure_return,
                    float_registers,
                    ..
                } => {
                    if name.as_ref().starts_with("call.") {
                        for register in float_registers.iter() {
                            Self::scan_region_expression(
                                register,
                                block_id,
                                index,
                                resolver,
                                extents,
                                scan,
                                lookup,
                                context,
                                definitions,
                            );
                        }
                    }
                    (
                        None,
                        arguments.to_vec(),
                        structure_return.as_ref().map(|item| (**item).clone()),
                        Vec::new(),
                    )
                }
                _ => (None, Vec::new(), None, Vec::new()),
            };
            let container_key = expression as *const SemanticExpression as usize;
            let mut positions: Vec<i32> = Vec::new();
            if receiver.is_some() {
                positions.push(RECEIVER);
            }
            positions.extend(0..arguments.len() as i32);
            for position in positions {
                let operand = if position == RECEIVER {
                    receiver.clone().unwrap()
                } else {
                    arguments[position as usize].clone()
                };
                let Some(passed) = resolver.try_offset(&operand) else {
                    Self::scan_region_expression(
                        &operand,
                        block_id,
                        index,
                        resolver,
                        extents,
                        scan,
                        lookup,
                        context,
                        definitions,
                    );
                    continue;
                };
                // C# 装箱臂（RegionWebs.cs:1012）：`box(typeof(T), &v)` 只读这颗 T，
                // 同起点最大的候选可能是复用这段栈的另一颗，不按候选体积记。
                // NOTE(port): core 无 `Operation` 字段，按名 `box`/`il2cpp.box` 近似。
                let intrinsic_name: Option<&str> = match &expression.kind {
                    SemanticExpressionKind::RuntimeIntrinsic { name, .. } => Some(name.as_ref()),
                    _ => None,
                };
                if position == 1
                    && (matches!(intrinsic_name, Some("box"))
                        || expression.runtime_operation() == Some(RuntimeOperation::Box))
                    && let SemanticExpressionKind::RuntimeIntrinsic {
                        arguments: box_arguments,
                        ..
                    } = &expression.kind
                    && let Some(first) = box_arguments.first()
                    && let TypeConstraint::ManagedReference {
                        ty: Some(boxed), ..
                    } = &first.ty
                {
                    let boxed_size: Option<i64> = if Self::is_primitive(boxed) {
                        Some(Self::primitive_size(boxed) as i64)
                    } else {
                        lookup
                            .and_then(|l| l.unboxed_instance_size(boxed, context))
                            .map(i64::from)
                    };
                    if let Some(boxed_size) = boxed_size.filter(|size| *size > 0) {
                        let occupied = if Self::is_primitive(boxed) {
                            Vec::new()
                        } else {
                            Self::occupied_spans(boxed, passed, boxed_size, lookup, context)
                        };
                        scan.accesses.push(RegionAccess {
                            block: block_id,
                            index,
                            start: passed,
                            end: passed + boxed_size,
                            reads: true,
                            writes: false,
                            kills: false,
                            soft_read: false,
                            container: RegionContainer::Node(container_key),
                            operand: position,
                            pointer_load: false,
                            occupied,
                        });
                        continue;
                    }
                }
                // C# libm 出参臂（RegionWebs.cs:1024）：`modf(x, &整数部分)` 只写
                // 那几个字节（modf 8 字节、modff 4 字节），不读，也盖得住先前的写。
                if matches!(intrinsic_name, Some("call.modf" | "call.modff")) {
                    let width: i64 = if intrinsic_name == Some("call.modf") {
                        8
                    } else {
                        4
                    };
                    scan.accesses.push(RegionAccess {
                        block: block_id,
                        index,
                        start: passed,
                        end: passed + width,
                        reads: false,
                        writes: true,
                        kills: true,
                        soft_read: false,
                        container: RegionContainer::Node(container_key),
                        operand: position,
                        pointer_load: false,
                        occupied: Vec::new(),
                    });
                    continue;
                }
                let Some(mut extent) = extents.get(&passed).copied() else {
                    scan.loose.push(passed);
                    continue;
                };
                let mut reads = true;
                let mut writes = true;
                let mut kills = false;
                let mut soft_read = true;
                let mut occupied: Vec<(i64, i64)> = Vec::new();
                if position >= 0
                    && (position as usize) < parameter_types.len()
                    && !parameter_types.is_empty()
                {
                    let param_ty = &parameter_types[position as usize];
                    let passed_value_type: Option<TypeKey> = match param_ty {
                        TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
                        TypeConstraint::ManagedReference { ty: Some(rt), .. }
                            if matches!(&expression.kind, SemanticExpressionKind::Call { .. })
                                && Self::is_type_parameter_key(rt) =>
                        {
                            match &expression.kind {
                                SemanticExpressionKind::Call { .. } => {
                                    Self::substitute_generic_parameter(rt, &expression.kind).filter(
                                        |key| {
                                            lookup.is_some_and(|l| {
                                                l.is_value_type(key, context) == Some(true)
                                            })
                                        },
                                    )
                                }
                                _ => None,
                            }
                        }
                        _ => None,
                    };
                    if let Some(passed_type) = &passed_value_type
                        && let Some(taken) =
                            lookup.and_then(|l| l.unboxed_instance_size(passed_type, context))
                    {
                        if taken > 0 {
                            writes = false;
                            extent = extent.min(taken as i64);
                            if extent == taken as i64 {
                                occupied = Self::occupied_spans(
                                    passed_type,
                                    passed,
                                    taken as i64,
                                    lookup,
                                    context,
                                );
                            }
                        }
                    } else if let TypeConstraint::ManagedByRef {
                        ty: ref_ty,
                        direction,
                        erased_reference,
                        ..
                    } = param_ty
                    {
                        let resolved_ref_key: Option<TypeKey> = ref_ty.clone().and_then(|raw| {
                            if Self::is_type_parameter_key(&raw)
                                && matches!(&expression.kind, SemanticExpressionKind::Call { .. })
                            {
                                Self::substitute_generic_parameter(&raw, &expression.kind)
                            } else {
                                Some(raw)
                            }
                        });
                        let by_ref_size: Option<i64> = match &resolved_ref_key {
                            Some(ref_key) => {
                                if Self::is_primitive(ref_key) {
                                    Some(Self::primitive_size(ref_key) as i64)
                                } else {
                                    match lookup.and_then(|l| l.is_value_type(ref_key, context)) {
                                        Some(false) => Some(8),
                                        Some(true) => lookup
                                            .and_then(|l| l.unboxed_instance_size(ref_key, context))
                                            .map(|size| size as i64),
                                        None => None,
                                    }
                                }
                            }
                            None => {
                                if *erased_reference {
                                    Some(8)
                                } else {
                                    None
                                }
                            }
                        };
                        if let Some(size) = by_ref_size.filter(|size| *size > 0) {
                            extent = extent.min(size);
                        }
                        match direction {
                            khymics_core::ir::ByRefDirection::Out => {
                                reads = false;
                                writes = true;
                                kills = by_ref_size.is_some_and(|size| size > 0);
                                soft_read = false;
                            }
                            khymics_core::ir::ByRefDirection::In => {
                                reads = true;
                                writes = false;
                                kills = false;
                                soft_read = true;
                                if let Some(in_key) = &resolved_ref_key
                                    && !Self::is_primitive(in_key)
                                    && by_ref_size.is_some_and(|size| size > 0)
                                    && extent == by_ref_size.unwrap()
                                    && lookup.is_some_and(|l| {
                                        l.is_value_type(in_key, context) == Some(true)
                                    })
                                {
                                    occupied = Self::occupied_spans(
                                        in_key,
                                        passed,
                                        by_ref_size.unwrap(),
                                        lookup,
                                        context,
                                    );
                                }
                            }
                            khymics_core::ir::ByRefDirection::Ref => {}
                        }
                    }
                }
                scan.accesses.push(RegionAccess {
                    block: block_id,
                    index,
                    start: passed,
                    end: passed + extent,
                    reads,
                    writes,
                    kills,
                    soft_read,
                    container: RegionContainer::Node(container_key),
                    operand: position,
                    pointer_load: false,
                    occupied,
                });
            }
            if let Some(buffer_expr) = &structure_return {
                if let Some(buffer) = resolver.try_offset(buffer_expr)
                    && let Some(extent) = extents.get(&buffer)
                {
                    scan.accesses.push(RegionAccess {
                        block: block_id,
                        index,
                        start: buffer,
                        end: buffer + *extent,
                        reads: false,
                        writes: true,
                        kills: true,
                        soft_read: false,
                        container: RegionContainer::Node(container_key),
                        operand: STRUCTURE_RETURN_OPERAND,
                        pointer_load: false,
                        occupied: Vec::new(),
                    });
                } else if let Some(unknown_buffer) = resolver.try_offset(buffer_expr) {
                    scan.loose.push(unknown_buffer);
                }
            }
            return;
        }

        if let Some(address) = resolver.try_offset(expression) {
            scan.loose.push(address);
            return;
        }

        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
            && matches!(operator.as_ref(), "-" | "sub")
            && let Some(from) = resolver.try_offset(left)
            && Self::is_non_negative(right, definitions)
        {
            scan.below.push(from);
            Self::scan_region_expression(
                right,
                block_id,
                index,
                resolver,
                extents,
                scan,
                lookup,
                context,
                definitions,
            );
            return;
        }

        let is_add = matches!(&expression.kind, SemanticExpressionKind::Binary { operator, .. } if matches!(operator.as_ref(), "+" | "add" | "-" | "sub"))
            || matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "ptr.add" | "ptr.subtract"));
        if is_add
            && SemanticExpressionWalk::children(expression)
                .iter()
                .any(|child| {
                    !matches!(child.kind, SemanticExpressionKind::Constant { .. })
                        && resolver.try_offset(child).is_some()
                })
        {
            scan.dynamic = true;
            return;
        }

        for child in SemanticExpressionWalk::children(expression) {
            Self::scan_region_expression(
                &child,
                block_id,
                index,
                resolver,
                extents,
                scan,
                lookup,
                context,
                definitions,
            );
        }
    }

    /// C# `OccupiedSpans` (RegionWebs.cs:1454)：结构体真正承载数据的字节区间（不含填充）。
    ///
    /// NOTE(port): C# 经 `AccessPathResolver.PiecesInSpan` 取字段片；该查询属 F1、
    /// 尚未落地，这里按 `complete_unboxed_instance_fields` 的字段表本地等价展开
    /// （偏移+字段宽，合并相接区间），不发明 F1 的路径逻辑。
    pub(crate) fn occupied_spans(
        ty: &TypeKey,
        base_offset: i64,
        size: i64,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
    ) -> Vec<(i64, i64)> {
        let Some(lookup) = lookup else {
            return Vec::new();
        };
        if size <= 0 || size > i32::MAX as i64 {
            return Vec::new();
        }
        let Some(fields) = lookup.complete_unboxed_instance_fields(ty, context) else {
            return Vec::new();
        };
        if fields.is_empty() {
            return Vec::new();
        }
        let mut spans: Vec<(i64, i64)> = Vec::new();
        for (offset, field) in &fields {
            let width = Self::field_width(&field.ty, lookup);
            if width <= 0 {
                continue;
            }
            let start = base_offset + offset;
            let end = start + width;
            if let Some(last) = spans.last_mut()
                && start <= last.1
            {
                if end > last.1 {
                    last.1 = end;
                }
            } else {
                spans.push((start, end));
            }
        }
        spans
    }

    /// C# `DeadLanes` (RegionWebs.cs:438)：活网里多路写中没有读连得上的死路。
    /// `used` 按写容器键（`RegionContainer::key`）给已连字节；返回 `(store_key, dead_lanes)`。
    pub(crate) fn dead_lanes(
        method: &SemanticMethod,
        live_webs: &[Vec<RegionAccess>],
        used: &HashMap<usize, Vec<(i64, i64)>>,
        occurrences: &HashMap<usize, i32>,
        resolver: &FrameAddressResolver,
    ) -> Vec<(usize, HashSet<i32>)> {
        let writes: Vec<&RegionAccess> = live_webs
            .iter()
            .flat_map(|web| web.iter())
            .filter(|access| access.writes)
            .collect();
        // 写语句的根计数（值的根另有一路也在写的豁免判据）。
        let mut root_counts: HashMap<(bool, i32), usize> = HashMap::new();
        {
            let mut seen_stores: HashSet<usize> = HashSet::new();
            for access in &writes {
                let RegionContainer::Store { block, index } = &access.container else {
                    continue;
                };
                if !seen_stores.insert(access.container.key()) {
                    continue;
                }
                let Some(statement) = method
                    .blocks
                    .iter()
                    .find(|candidate| candidate.id == *block)
                    .and_then(|candidate| candidate.statements.get(*index))
                else {
                    continue;
                };
                for root in Self::stored_roots(statement, resolver) {
                    *root_counts.entry(root).or_insert(0) += 1;
                }
            }
        }
        let mut drops: Vec<(usize, HashSet<i32>)> = Vec::new();
        for access in &writes {
            let RegionContainer::Store { block, index } = &access.container else {
                continue;
            };
            if !access.kills {
                continue;
            }
            let store_key = access.container.key();
            if occurrences.get(&store_key).copied().unwrap_or(0) != 1 {
                continue;
            }
            let Some(statement) = method
                .blocks
                .iter()
                .find(|candidate| candidate.id == *block)
                .and_then(|candidate| candidate.statements.get(*index))
            else {
                continue;
            };
            let SemanticStatementKind::StoreIntrinsic {
                name, access_width, ..
            } = &statement.kind
            else {
                continue;
            };
            if name.as_ref() != "store.compound" || *access_width <= 0 {
                continue;
            }
            if access.end - access.start != *access_width as i64 {
                continue;
            }
            let Some((values, _, _, width)) = Self::store_lane_parts(statement) else {
                continue;
            };
            if values.len() < 2 {
                continue;
            }
            if values
                .iter()
                .any(|value| matches!(value.ty, TypeConstraint::ManagedValue { .. }))
            {
                continue;
            }
            let reached = used.get(&store_key).cloned().unwrap_or_default();
            let dead: HashSet<i32> = (0..values.len() as i32)
                .filter(|lane| {
                    let lane_start = access.start + *lane as i64 * width as i64;
                    !reached
                        .iter()
                        .any(|range| range.0 < lane_start + width as i64 && lane_start < range.1)
                        && !Self::is_zero_placeholder(&values[*lane as usize])
                        && !SemanticExpressionWalk::all(Some(&Arc::new(
                            values[*lane as usize].clone(),
                        )))
                        .iter()
                        .any(|node| Self::is_call_node(node))
                        && !(Self::stored_root(&values[*lane as usize])
                            .is_some_and(|root| root_counts.get(&root).copied().unwrap_or(0) > 1))
                })
                .collect();
            if !dead.is_empty() && dead.len() < values.len() {
                drops.push((store_key, dead));
            }
        }
        drops
    }

    /// C# `ScanRegionLoad` (RegionWebs.cs:1201)。
    pub(crate) fn scan_region_load(
        load: &SemanticExpression,
        block_id: i32,
        index: usize,
        resolver: &FrameAddressResolver,
        scan: &mut RegionScan,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
    ) -> bool {
        let Some((offset, width)) = Self::try_load_access(load, resolver) else {
            return false;
        };
        let load_key = load as *const SemanticExpression as usize;
        if scan.loads.insert(load_key) {
            let (name, access_width) = match &load.kind {
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, access_width, ..
                } => (name.clone(), *access_width),
                _ => return false,
            };
            let mut widest = width as i64;
            if name.as_ref() == "load.compound" {
                widest = widest.max(16);
            }
            if access_width <= 0
                && let Some(held) = Self::value_type_key_of(&load.ty)
                && !Self::is_primitive(&held)
            {
                let held_size = lookup
                    .and_then(|l| l.unboxed_instance_size(&held, context))
                    .map_or(16, |size| size as i64);
                widest = widest.max(held_size);
            }
            let pointer_load = (access_width == 0
                || access_width == 8
                || (name.as_ref() == "load.compound" && access_width == 16))
                && resolver.try_offset(load).is_some();
            scan.accesses.push(RegionAccess {
                block: block_id,
                index,
                start: offset,
                end: offset + widest,
                reads: true,
                writes: false,
                kills: false,
                soft_read: false,
                container: RegionContainer::Node(load_key),
                operand: DISPLACEMENT,
                pointer_load,
                occupied: Vec::new(),
            });
        }
        true
    }

    /// C# `Short` (RegionWebs.cs:1491)。
    #[allow(dead_code)]
    pub(crate) fn short(text: &str) -> String {
        if text.len() <= 120 {
            text.to_string()
        } else {
            format!("{}…", &text[..120])
        }
    }
}
