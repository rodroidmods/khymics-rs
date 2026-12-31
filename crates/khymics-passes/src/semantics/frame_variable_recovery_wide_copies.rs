//! Port of `Khymics.Decompiler/Semantics/FrameVariableRecovery.WideCopies.cs` (1692 lines).
//!
//! 本 partial 的成员全部挂在 `FrameVariableRecovery` 上（C# 为同一 `partial class`）：
//! `WideCopyRounds`/`RegionRounds` 常量、`CopyEnd`/`CopyRead`/`CopyLane`/`RelayedRange`/
//! `CopyPiece` 数据结构、`ApplyWideCopies`、`SplitWideCopies`、`AddressArguments`、
//! `TypedFrameWrites`、`ReachingDefinitionSites`、`RemainingLanes`、`StoreLaneParts`、
//! `CollectCopyLanes`、`WholeValueHead`、`HasContinuation`、`CopyEndOf`、
//! `IsWritebackAddress`、`ParseCopyRead`、`FieldChainEnd`、`LayoutOwner`、`CopyGroups`、
//! `RootName`、`SameDeltas`、`CopyLayout`、`OverwrittenTailEnd`、`TypedLayout`、
//! `RelayedLayout`、`SlotLayout`、`IsAlreadyFieldwise`、`CopyGroupIsQuiet`、`DisturbsCopy`、
//! `FrameAccessRanges`（含 `WritersReaching`/`Reads`/`WritesElsewhere`/`LiveAfter`）。
//!
//! NOTE(port): C# 以 ARC 指针身份/引用相等作组键；Rust 侧以 `(block, index, lane)` 与
//! Arc 分配地址近似（与 `frame_variable_recovery.rs` 的 `_addressLoads` 同式）。
//! `AccessPathResolver` 的构造签名（`Arc<dyn IInstanceFieldLookup>`）与 C# 的
//! 接口引用不同，内部持有 `Arc` 包装。`SplitWideCopies` 的 relayed/slots 布局来源与
//! typed 来源同式移植；`DeadLocalElimination.Apply` 走既有 Rust 入口。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ManagedArrayType, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness,
    TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::access_path_folding::AccessPathFolding;
use super::dead_local_elimination::DeadLocalElimination;
use super::frame_addresses::FrameAddresses;
use super::frame_variable_recovery::{FrameAddressResolver, FrameVariableRecovery, Slot};
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;
use super::wide_access_evidence::WideAccessEvidence;
use super::writeback_folding::{ADDRESS_WRITEBACK, STORE_WRITEBACK};

/// 本地字段片（对应 `AccessPathResolver.SpanPiece` 的片面：偏移 / 宽 / 叶类型）。
#[derive(Clone, Debug)]
pub(crate) struct SpanPieceLocal {
    pub offset: i64,
    pub width: i32,
    pub ty: TypeConstraint,
}

/// 拆完重新恢复的轮数上限。C# `WideCopyRounds` (WideCopies.cs:11)。
pub(crate) const WIDE_COPY_ROUNDS: i32 = 8;
/// 按网搬开的层数上限。C# `RegionRounds` (:14)。
pub(crate) const REGION_ROUNDS: i32 = 3;

/// 地址的一端：`root` 为 None 时在本帧上（偏移是帧位移）。C# `CopyEnd` (:17)。
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CopyEnd {
    pub root: Option<SemanticExpression>,
    pub offset: i64,
}

impl CopyEnd {
    /// C# `SameRootAs` (:19)。
    pub(crate) fn same_root_as(&self, other: &CopyEnd) -> bool {
        match (&self.root, &other.root) {
            (None, None) => true,
            (Some(left), Some(right)) => FrameAddresses::same_root(left, right),
            _ => false,
        }
    }
}

/// 值的一处定义。C# `CopyRead` (:28)。
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CopyRead {
    pub block: i32,
    pub index: usize,
    pub from: CopyEnd,
    pub base: Option<SemanticExpression>,
    pub displacement: i64,
    pub zero: bool,
    pub keep: bool,
}

/// 一次写里的一路。C# `CopyLane` (:35)。
#[derive(Clone, Debug)]
pub(crate) struct CopyLane {
    pub block: i32,
    pub index: usize,
    pub lane: i32,
    pub evidence: EvidenceSet,
    pub to: CopyEnd,
    pub base: SemanticExpression,
    pub displacement: i64,
    pub width: i32,
    pub reads: Vec<CopyRead>,
    pub carrier: Option<i32>,
}

impl CopyLane {
    pub(crate) fn end(&self) -> i64 {
        self.to.offset + self.width as i64
    }
}

/// 别的搬运已经切出来的一段帧。C# `RelayedRange` (:57)。
#[derive(Clone, Debug)]
pub(crate) struct RelayedRange {
    pub start: i64,
    pub width: i64,
    pub pieces: Vec<CopyPiece>,
    pub block: i32,
    pub index: usize,
}

/// 区间按布局切出的一段。C# `CopyPiece` (:60)。
#[derive(Clone, Debug)]
pub(crate) struct CopyPiece {
    pub offset: i64,
    pub width: i32,
    pub ty: TypeConstraint,
}

/// 方法里所有落在帧上的读写区间。C# `FrameAccessRanges` (:1498)。
#[derive(Clone, Debug)]
pub(crate) struct FrameAccessRanges {
    reads: HashMap<(i32, usize), Vec<(i64, i64)>>,
    writes: HashMap<(i32, usize), Vec<(i64, i64)>>,
    /// 块序与 `method.blocks` 一致（C# `SemanticFlow.Predecessors` 按块序建前驱表，
    /// 前驱列表的顺序进 DFS 栈，影响到达定义的先后）。
    successors: IndexMap<i32, Vec<i32>>,
    pub all_writes: Vec<(i64, i64)>,
}

impl FrameAccessRanges {
    pub(crate) fn new(method: &SemanticMethod, resolver: &FrameAddressResolver) -> Self {
        let mut ranges = FrameAccessRanges {
            reads: HashMap::new(),
            writes: HashMap::new(),
            successors: IndexMap::new(),
            all_writes: Vec::new(),
        };
        for (from, targets) in SemanticReachability::liveness_successors(&method.blocks) {
            ranges.successors.insert(from, targets);
        }
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                let mut reads: Vec<(i64, i64)> = Vec::new();
                let mut writes: Vec<(i64, i64)> = Vec::new();
                if let Some((values, address, displacement, width)) =
                    FrameVariableRecovery::store_lane_parts(statement)
                    && let Some(frame) = resolver.try_offset(&address)
                {
                    writes.push((
                        frame + displacement,
                        frame + displacement + values.len() as i64 * width as i64,
                    ));
                }
                if let Some((copy_to, copy_from, copied, _)) =
                    FrameVariableRecovery::try_memcpy_operands(statement)
                {
                    if let Some(written) = resolver.try_offset(&copy_to) {
                        writes.push((written, written + copied));
                    }
                    if let Some(read) = resolver.try_offset(&copy_from) {
                        reads.push((read, read + copied));
                    }
                }
                for node in SemanticExpressionWalk::all_statement(statement) {
                    match &node.kind {
                        SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                            if matches!(name.as_ref(), "load.unknown" | "load.compound") =>
                        {
                            if let Some((offset, bytes)) =
                                FrameVariableRecovery::try_load_access(&node, resolver)
                            {
                                reads.push((offset, offset + bytes as i64));
                            }
                        }
                        SemanticExpressionKind::Call {
                            receiver,
                            arguments,
                            structure_return,
                            ..
                        } => {
                            let mut operands: Vec<Option<Arc<SemanticExpression>>> = arguments
                                .iter()
                                .map(|arg| Some(Arc::new(arg.clone())))
                                .collect();
                            operands.push(receiver.clone());
                            operands.push(structure_return.clone());
                            Self::escape(&operands, resolver, &mut reads, &mut writes);
                        }
                        SemanticExpressionKind::RuntimeIntrinsic {
                            name,
                            arguments,
                            structure_return,
                            ..
                        } if name.starts_with("call.")
                            && FrameVariableRecovery::try_memcpy_operands(statement).is_none() =>
                        {
                            let mut operands: Vec<Option<Arc<SemanticExpression>>> = arguments
                                .iter()
                                .map(|arg| Some(Arc::new(arg.clone())))
                                .collect();
                            operands.push(structure_return.clone());
                            Self::escape(&operands, resolver, &mut reads, &mut writes);
                        }
                        _ => {}
                    }
                }
                ranges.reads.insert((block.id, index), reads);
                ranges.writes.insert((block.id, index), writes.clone());
                ranges.all_writes.extend(writes);
            }
        }
        ranges
    }

    fn escape(
        arguments: &[Option<Arc<SemanticExpression>>],
        resolver: &FrameAddressResolver,
        reads: &mut Vec<(i64, i64)>,
        writes: &mut Vec<(i64, i64)>,
    ) {
        for argument in arguments.iter().flatten() {
            if let Some(at) = resolver.try_offset(argument) {
                reads.push((at, i64::MAX));
                writes.push((at, i64::MAX));
            }
        }
    }

    fn predecessors(&self) -> HashMap<i32, Vec<i32>> {
        let mut predecessors: HashMap<i32, Vec<i32>> = HashMap::new();
        for (from, targets) in &self.successors {
            for target in targets {
                predecessors.entry(*target).or_default().push(*from);
            }
        }
        predecessors
    }

    /// C# `WritersReaching` (:1583)。
    pub(crate) fn writers_reaching(
        &self,
        method: &SemanticMethod,
        block_id: i32,
        index: usize,
        start: i64,
        end: i64,
    ) -> HashSet<(i32, i32)> {
        let mut found: HashSet<(i32, i32)> = HashSet::new();
        let blocks: HashMap<i32, &SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block))
            .collect();
        if !blocks.contains_key(&block_id) {
            found.insert((-1, -1));
            return found;
        }
        let predecessors = self.predecessors();
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: Vec<(i32, usize)> =
            vec![(block_id, index.min(blocks[&block_id].statements.len()))];
        while let Some((current_block, before)) = pending.pop() {
            let mut covered = false;
            for at in (0..before).rev() {
                let Some(writes) = self.writes.get(&(current_block, at)) else {
                    continue;
                };
                if writes.iter().any(|range| range.0 < end && start < range.1) {
                    found.insert((current_block, at as i32));
                    covered = writes
                        .iter()
                        .any(|range| range.0 <= start && end <= range.1);
                    if covered {
                        break;
                    }
                }
            }
            if covered {
                continue;
            }
            let before_preds: Vec<i32> = predecessors
                .get(&current_block)
                .cloned()
                .unwrap_or_default()
                .into_iter()
                .filter(|pred| blocks.contains_key(pred))
                .collect();
            if before_preds.is_empty() {
                found.insert((-1, -1));
            }
            for predecessor in before_preds {
                if seen.insert(predecessor) {
                    pending.push((predecessor, blocks[&predecessor].statements.len()));
                }
            }
        }
        found
    }

    /// C# `Reads` (:1649)。
    pub(crate) fn reads(&self, block_id: i32, index: usize, start: i64, end: i64) -> bool {
        self.reads
            .get(&(block_id, index))
            .is_some_and(|ranges| ranges.iter().any(|range| range.0 < end && start < range.1))
    }

    /// C# `WritesElsewhere` (:1653)。
    pub(crate) fn writes_elsewhere(
        &self,
        block_id: i32,
        index: usize,
        ranges: &[(i64, i64)],
    ) -> bool {
        let Some(writes) = self.writes.get(&(block_id, index)) else {
            return false;
        };
        !writes.is_empty()
            && !writes.iter().any(|range| {
                ranges
                    .iter()
                    .any(|other| range.0 < other.1 && other.0 < range.1)
            })
    }

    /// C# `LiveAfter` (:1658)。
    pub(crate) fn live_after(
        &self,
        method: &SemanticMethod,
        block_id: i32,
        index: usize,
        start: i64,
        end: i64,
    ) -> bool {
        let blocks: HashMap<i32, &SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block))
            .collect();
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: Vec<(i32, usize)> = vec![(block_id, index + 1)];
        while let Some((current_block, from)) = pending.pop() {
            let Some(block) = blocks.get(&current_block) else {
                continue;
            };
            let mut covered = false;
            for at in from..block.statements.len() {
                if self.reads.get(&(current_block, at)).is_some_and(|ranges| {
                    ranges.iter().any(|range| range.0 < end && start < range.1)
                }) {
                    return true;
                }
                covered = self.writes.get(&(current_block, at)).is_some_and(|ranges| {
                    ranges
                        .iter()
                        .any(|range| range.0 <= start && end <= range.1)
                });
                if covered {
                    break;
                }
            }
            if !covered && let Some(next_blocks) = self.successors.get(&current_block) {
                for next in next_blocks {
                    if seen.insert(*next) && blocks.contains_key(next) {
                        pending.push((*next, 0));
                    }
                }
            }
        }
        false
    }
}

impl FrameVariableRecovery {
    /// C# `ApplyWideCopies` (WideCopies.cs:70)。
    pub fn apply_wide_copies(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        let Some(lookup) = lookup else {
            return method;
        };
        let resolver = FrameAddressResolver::new(&method);
        Self::split_wide_copies(&method, &resolver, &[], lookup, false).unwrap_or(method)
    }

    /// C# `SplitWideCopies` (WideCopies.cs:76)。
    ///
    /// NOTE(port): 本体按 C# 原式移植；组键以 `(block, index, lane)` 替代 C#
    /// `List<CopyLane>` 的引用键（Rust 侧无引用表）。`TypedZero` 走
    /// `AccessPathFolding::typed_zero` 的既有签名（F1）。
    pub(crate) fn split_wide_copies(
        method: &SemanticMethod,
        resolver: &FrameAddressResolver,
        slots: &[Slot],
        lookup: &dyn IInstanceFieldLookup,
        array_cursors: bool,
    ) -> Option<SemanticMethod> {
        let definitions = SemanticDefinitions::collect(method);
        let _ = array_cursors;
        let lanes = Self::collect_copy_lanes(method, resolver, &definitions, lookup);
        if lanes.is_empty() {
            return None;
        }
        let accesses = FrameAccessRanges::new(method, resolver);
        let mut next_id: i32 = method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
            .filter_map(|node| match &node.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            })
            .max()
            .unwrap_or(0)
            + 1;
        let mut split_reads: HashMap<(i32, usize), i32> = HashMap::new();
        let mut first_reads: HashMap<(i32, usize), Vec<SemanticStatement>> = HashMap::new();
        let mut finished: HashMap<(i32, usize), HashSet<i32>> = HashMap::new();
        let mut last_stores: HashMap<(i32, usize), Vec<SemanticStatement>> = HashMap::new();

        // 按块分组 → CopyGroups → 不安静的组拆成单路（与 C# 同式）。
        // 块序按首现（C# `lanes.GroupBy(lane => lane.Block)` 保首现序）：HashMap 的迭代序
        // 随进程随机，`groups` 的顺序会跟着变，`relayed` 的累加顺序与 `next_id` 的分配
        // 就跟着变，同一份 IR 拆出不同的宽写切法（跨运行不确定性）。
        let mut by_block: IndexMap<i32, Vec<CopyLane>> = IndexMap::new();
        for lane in &lanes {
            by_block.entry(lane.block).or_default().push(lane.clone());
        }
        let mut groups: Vec<Vec<CopyLane>> = Vec::new();
        for (_block_id, block_lanes) in &by_block {
            for group in Self::copy_groups(block_lanes) {
                if group.len() > 1 && !Self::copy_group_is_quiet(method, &group, &accesses) {
                    for lane in group {
                        groups.push(vec![lane]);
                    }
                } else {
                    groups.push(group);
                }
            }
        }

        let mut relayed = Self::typed_frame_writes(method, resolver, &definitions, lookup);
        let mut layouts: HashMap<usize, Vec<CopyPiece>> = HashMap::new();
        // 组以首路 (block,index,lane) 作键（C# 用 List 引用键）。
        let group_key = |group: &[CopyLane]| -> usize {
            group[0].block as usize * 1_000_003 + group[0].index * 131 + group[0].lane as usize
        };
        loop {
            let mut changed = false;
            for group in groups.iter() {
                let key = group_key(group);
                if layouts.contains_key(&key) {
                    continue;
                }
                let Some(layout) = Self::copy_layout(
                    method,
                    group,
                    slots,
                    &relayed,
                    lookup,
                    &accesses,
                    resolver,
                    &definitions,
                    array_cursors,
                ) else {
                    continue;
                };
                let width = group
                    .iter()
                    .map(|lane| lane.end())
                    .max()
                    .unwrap_or(group[0].to.offset)
                    - group[0].to.offset;
                layouts.insert(key, layout.clone());
                changed = true;
                if group[0].to.root.is_none() {
                    relayed.push(RelayedRange {
                        start: group[0].to.offset,
                        width,
                        pieces: layout.clone(),
                        block: group[0].block,
                        index: group.iter().map(|lane| lane.index).max().unwrap_or(0) + 1,
                    });
                }
                for read in &group[0].reads {
                    if !read.zero && read.from.root.is_none() {
                        relayed.push(RelayedRange {
                            start: read.from.offset,
                            width,
                            pieces: layout.clone(),
                            block: read.block,
                            index: read.index,
                        });
                    }
                }
            }
            if !changed {
                break;
            }
        }

        for group in groups.iter() {
            let key = group_key(group);
            let Some(pieces) = layouts.get(&key).cloned() else {
                continue;
            };
            if Self::is_already_fieldwise(group, &pieces, slots) {
                continue;
            }
            let evidence = group[0].evidence.clone();
            // C# `pieces.Select(piece => new Local(next++, ...))`：每片一个新局部号。
            // 之前所有片共用同一个 next_id（递增循环写在了建表之后），各片的读定义互相覆盖、
            // 目标字段全指到同一颗局部（最后一片的读），结构体拷贝因此写成一堆错类型字段。
            let mut values: Vec<SemanticExpression> = Vec::with_capacity(pieces.len());
            for piece in &pieces {
                values.push(SemanticExpression::local(
                    next_id,
                    None,
                    piece.ty.clone(),
                    evidence.clone(),
                ));
                next_id += 1;
            }
            let low = &group[0];
            let mut arms: Vec<i32> = Vec::new();
            for read in &low.reads {
                if !arms.contains(&read.block) {
                    arms.push(read.block);
                }
            }
            for arm in &arms {
                let arm_reads: Vec<&CopyRead> = group
                    .iter()
                    .flat_map(|lane| lane.reads.iter())
                    .filter(|read| read.block == *arm)
                    .collect();
                let anchor = low
                    .reads
                    .iter()
                    .find(|read| read.block == *arm)
                    .unwrap()
                    .clone();
                let position = arm_reads.iter().map(|read| read.index).max().unwrap_or(0);
                let entry = first_reads.entry((*arm, position)).or_default();
                let (read_base, read_displacement) = if let Some(src_root) = &anchor.from.root
                    && anchor.base.is_some()
                    && Self::is_writeback_address(anchor.base.as_ref(), &definitions)
                {
                    (Some(src_root.clone()), anchor.from.offset)
                } else {
                    (anchor.base.clone(), anchor.displacement)
                };
                for (piece_index, piece) in pieces.iter().enumerate() {
                    let value = if anchor.zero {
                        (*AccessPathFolding::typed_zero(&piece.ty, evidence.clone(), None)).clone()
                    } else if let Some(base) = &read_base {
                        SemanticExpression::new(
                            SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                                name: Arc::from("load.unknown"),
                                arguments: Arc::from(Self::address_arguments(
                                    base,
                                    read_displacement + piece.offset,
                                    &evidence,
                                )),
                                access: None,
                                is_slot_address: false,
                                access_width: piece.width,
                                structure_return: None,
                                calls_resolved_method: false,
                                float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                                argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                                usage_method: None,
                                usage_field: None,
                            },
                            piece.ty.clone(),
                            evidence.clone(),
                        )
                    } else {
                        continue;
                    };
                    entry.push(SemanticStatement::new(
                        SemanticStatementKind::Assign {
                            target: Arc::new(values[piece_index].clone()),
                            value: Arc::new(value),
                        },
                        evidence.clone(),
                    ));
                }
            }
            for lane in group {
                for read in &lane.reads {
                    *split_reads.entry((read.block, read.index)).or_insert(0) += 1;
                }
                finished
                    .entry((lane.block, lane.index))
                    .or_default()
                    .insert(lane.lane);
            }
            let last = group.iter().map(|lane| lane.index).max().unwrap_or(0);
            let entry = last_stores.entry((low.block, last)).or_default();
            let (store_base, store_displacement) = if let Some(dst_root) = &low.to.root
                && Self::is_writeback_address(Some(&low.base), &definitions)
            {
                (dst_root.clone(), low.to.offset)
            } else {
                (low.base.clone(), low.displacement)
            };
            for (piece_index, piece) in pieces.iter().enumerate() {
                let mut arguments = vec![values[piece_index].clone()];
                arguments.extend(Self::address_arguments(
                    &store_base,
                    store_displacement + piece.offset,
                    &evidence,
                ));
                entry.push(SemanticStatement::new(
                    SemanticStatementKind::StoreIntrinsic {
                        name: Arc::from("store.unknown"),
                        arguments: Arc::from(arguments),
                        access_width: piece.width,
                        value_count: 1,
                        zero_from: 0,
                    },
                    evidence.clone(),
                ));
            }
        }

        if finished.is_empty() {
            return None;
        }
        let mut uses_of_read: HashMap<(i32, usize), (i32, bool)> = HashMap::new();
        for lane in &lanes {
            for read in &lane.reads {
                let entry = uses_of_read
                    .entry((read.block, read.index))
                    .or_insert((0, false));
                entry.0 += 1;
                entry.1 |= read.keep;
            }
        }
        let removed_reads: HashSet<(i32, usize)> = split_reads
            .iter()
            .filter(|(key, count)| {
                uses_of_read
                    .get(*key)
                    .is_some_and(|(total, keep)| !keep && *total == **count)
            })
            .map(|(key, _)| *key)
            .collect();

        let new_blocks: Vec<SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| {
                let mut statements: Vec<SemanticStatement> = Vec::new();
                for (index, statement) in block.statements.iter().enumerate() {
                    if let Some(reads) = first_reads.get(&(block.id, index)) {
                        statements.extend(reads.iter().cloned());
                    }
                    if let Some(done) = finished.get(&(block.id, index)) {
                        statements.extend(Self::remaining_lanes(statement, done));
                    } else if !removed_reads.contains(&(block.id, index)) {
                        statements.push(statement.clone());
                    }
                    if let Some(stores) = last_stores.get(&(block.id, index)) {
                        statements.extend(stores.iter().cloned());
                    }
                }
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(statements),
                    exception_successors: block.exception_successors.clone(),
                }
            })
            .collect();
        Some(DeadLocalElimination::apply(AccessPathFolding::with_blocks(
            method, new_blocks,
        )))
    }

    /// C# `ApplyWideCopies` 的两参形由 `split_wide_copies` 提供；此处保持
    /// 本文件尾部 NOTE 说明的组键近似（见文件头）。
    #[allow(dead_code)]
    pub(crate) fn apply_wide_copies_entry(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        Self::apply_wide_copies(method, lookup)
    }

    /// C# `StoreLaneParts` (WideCopies.cs:425)：一次写拆成值、基址、位移、每路宽度。
    /// 返回 `(values, address, displacement, width)`。
    pub(crate) fn store_lane_parts(
        statement: &SemanticStatement,
    ) -> Option<(Vec<SemanticExpression>, SemanticExpression, i64, i32)> {
        let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &statement.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "store.unknown" | "store.compound")
            || *access_width <= 0
            || arguments.len() < 2
        {
            return None;
        }
        let mut displacement: i64 = 0;
        let has_displacement = arguments.len() >= 3
            && SemanticConstants::try_int64(&arguments[arguments.len() - 1]).map_or(
                false,
                |value| {
                    displacement = value;
                    true
                },
            );
        let values: Vec<SemanticExpression> = if has_displacement {
            arguments[..arguments.len() - 2].to_vec()
        } else {
            arguments[..arguments.len() - 1].to_vec()
        };
        let address = if has_displacement {
            arguments[arguments.len() - 2].clone()
        } else {
            arguments[arguments.len() - 1].clone()
        };
        if values.is_empty()
            || (name.as_ref() == "store.unknown" && values.len() != 1)
            || *access_width % values.len() as i32 != 0
        {
            return None;
        }
        Some((
            values.clone(),
            address,
            displacement,
            access_width / values.len() as i32,
        ))
    }

    /// C# `AddressArguments` (WideCopies.cs:281)。
    pub(crate) fn address_arguments(
        address: &SemanticExpression,
        displacement: i64,
        evidence: &EvidenceSet,
    ) -> Vec<SemanticExpression> {
        if displacement == 0 {
            vec![address.clone()]
        } else {
            vec![
                address.clone(),
                SemanticExpression::constant(
                    khymics_core::ir::ConstValue::I64(displacement),
                    TypeConstraint::Integer {
                        width: 64,
                        signedness: Signedness::Signed,
                        evidence: evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    },
                    evidence.clone(),
                ),
            ]
        }
    }

    /// C# `RemainingLanes` (WideCopies.cs:405)：一条成对写里没搬的那几路各自写一次。
    pub(crate) fn remaining_lanes(
        statement: &SemanticStatement,
        done: &HashSet<i32>,
    ) -> Vec<SemanticStatement> {
        let Some((values, address, displacement, width)) = Self::store_lane_parts(statement) else {
            return Vec::new();
        };
        let SemanticStatementKind::StoreIntrinsic { .. } = &statement.kind else {
            unreachable!()
        };
        let mut result = Vec::new();
        for (lane, value) in values.iter().enumerate() {
            if done.contains(&(lane as i32)) {
                continue;
            }
            let mut arguments = vec![value.clone()];
            arguments.extend(Self::address_arguments(
                &address,
                displacement + lane as i64 * width as i64,
                &statement.evidence,
            ));
            result.push(SemanticStatement::new(
                SemanticStatementKind::StoreIntrinsic {
                    name: Arc::from("store.unknown"),
                    arguments: Arc::from(arguments),
                    access_width: width,
                    value_count: 1,
                    zero_from: 0,
                },
                statement.evidence.clone(),
            ));
        }
        result
    }

    /// C# `RootName` (WideCopies.cs:930)。
    pub(crate) fn root_name(root: &SemanticExpression) -> String {
        match &root.kind {
            SemanticExpressionKind::Local { id, .. } => format!("l{id}"),
            SemanticExpressionKind::Parameter { index, .. } => format!("p{index}"),
            _ => "?".to_string(),
        }
    }

    fn mentions_of_local(
        statement: &SemanticStatement,
        target_id: Option<i32>,
    ) -> Vec<SemanticExpression> {
        let _ = target_id;
        SemanticExpressionWalk::all_statement(statement)
            .into_iter()
            .map(|node| (*node).clone())
            .collect()
    }

    /// C# `CollectCopyLanes` (WideCopies.cs:443)：值只读进来、只作为一路同宽的写用一次的那些写。
    ///
    /// NOTE(port): `paths`（`AccessPathResolver`）在 Rust 侧持有 `Arc<dyn …>`，
    /// 本函数的 `&dyn` 签名无法直接构造它；`ParseCopyRead` 的字段链分支需要
    /// `paths.OffsetOf`/`IsPadding` 等查询。当前实现以 `lookup` 直查字段表等价展开
    /// （见 `field_chain_end` 的 NOTE），`whole_value_head` 的值所有权判据同理。
    pub(crate) fn collect_copy_lanes(
        method: &SemanticMethod,
        resolver: &FrameAddressResolver,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: &dyn IInstanceFieldLookup,
    ) -> Vec<CopyLane> {
        let mut mentions: HashMap<i32, i32> = HashMap::new();
        let mut guessed_arguments: HashSet<i32> = HashSet::new();
        let mut assignments: HashMap<i32, Vec<(i32, usize, SemanticExpression)>> = HashMap::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                let target_id = match &statement.kind {
                    SemanticStatementKind::Assign { target, value } => {
                        if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                            assignments.entry(*id).or_default().push((
                                block.id,
                                index,
                                (**value).clone(),
                            ));
                            Some(*id)
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                let nodes = SemanticExpressionWalk::all_statement(statement);
                if nodes.iter().any(|node| {
                    matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "call.__stack_chk_fail")
                }) {
                    continue;
                }
                let guessed: HashSet<usize> = nodes
                    .iter()
                    .filter_map(|node| {
                        if let SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. } =
                            &node.kind
                            && name.starts_with("call.")
                        {
                            Some(
                                arguments
                                    .iter()
                                    .filter(|argument| {
                                        matches!(&argument.kind, SemanticExpressionKind::Local { preferred_name: Some(name), .. } if name.starts_with('v') && name[1..].chars().next().is_some_and(|c| c.is_ascii_digit()))
                                    })
                                    .map(|argument| argument as *const SemanticExpression as usize)
                                    .collect::<Vec<_>>(),
                            )
                        } else {
                            None
                        }
                    })
                    .flatten()
                    .collect();
                for node in &nodes {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        let node_key = Arc::as_ptr(node) as usize;
                        if guessed.contains(&node_key) {
                            guessed_arguments.insert(*id);
                        } else if Some(*id) != target_id
                            || !matches!(&statement.kind, SemanticStatementKind::Assign { target, .. } if Arc::as_ptr(target) == Arc::as_ptr(node))
                        {
                            // C# `!ReferenceEquals(local, target)`：赋值目标不是用处。
                            let is_target_node = matches!(&statement.kind, SemanticStatementKind::Assign { target, .. } if Arc::as_ptr(target) == Arc::as_ptr(node));
                            if !is_target_node {
                                *mentions.entry(*id).or_insert(0) += 1;
                            }
                        }
                    }
                }
                let _ = Self::mentions_of_local(statement, target_id);
            }
        }

        let mut relays: Vec<(i32, i32)> = Vec::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
                    && let SemanticExpressionKind::Local { id: source_id, .. } = &value.kind
                {
                    relays.push((*target_id, *source_id));
                }
            }
        }
        loop {
            let mut changed = false;
            for (relay, source) in &relays {
                if guessed_arguments.contains(relay)
                    && mentions.get(relay).copied().unwrap_or(0) == 0
                    && guessed_arguments.insert(*source)
                {
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        for (relay, source) in &relays {
            if guessed_arguments.contains(relay) && mentions.get(relay).copied().unwrap_or(0) == 0 {
                *mentions.entry(*source).or_insert(0) -= 1;
            }
        }

        let mut found: Vec<CopyLane> = Vec::new();
        let mut heads: Vec<CopyLane> = Vec::new();
        let mut predecessors_of: Option<HashMap<i32, Vec<i32>>> = None;

        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                if let Some((copy_to, copy_from, bytes, copied)) =
                    Self::try_memcpy_operands(statement)
                    && bytes <= 4096
                    && (!matches!(&statement.kind, SemanticStatementKind::Assign { target, .. } if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if mentions.get(id).copied().unwrap_or(0) != 0))
                        || !matches!(&statement.kind, SemanticStatementKind::Assign { .. }))
                    && let Some(copy_end) = Self::copy_end_of(&copy_to, 0, resolver, definitions)
                    && let Some(copy_source) =
                        Self::copy_end_of(&copy_from, 0, resolver, definitions)
                {
                    found.push(CopyLane {
                        block: block.id,
                        index,
                        lane: 0,
                        evidence: copied,
                        to: copy_end,
                        base: copy_to.clone(),
                        displacement: 0,
                        width: bytes as i32,
                        reads: vec![CopyRead {
                            block: block.id,
                            index,
                            from: copy_source,
                            base: Some(copy_from.clone()),
                            displacement: 0,
                            zero: false,
                            keep: false,
                        }],
                        carrier: None,
                    });
                    continue;
                }

                let Some((values, address, displacement, width)) =
                    Self::store_lane_parts(statement)
                else {
                    continue;
                };
                let Some(to) = Self::copy_end_of(&address, displacement, resolver, definitions)
                else {
                    continue;
                };
                for (lane_index, value_expr) in values.iter().enumerate() {
                    let lane = lane_index as i32;
                    let mut reads: Vec<Option<CopyRead>> = Vec::new();
                    if let SemanticExpressionKind::Local { id: value_id, .. } = &value_expr.kind {
                        if mentions.get(value_id).copied().unwrap_or(0) < 1 {
                            continue;
                        }
                        let Some(defined) = assignments.get(value_id) else {
                            continue;
                        };
                        let keep = guessed_arguments.contains(value_id);
                        let effective: Vec<(i32, usize, SemanticExpression)> = if defined.len() > 1
                        {
                            Self::reaching_definition_sites(
                                method,
                                block.id,
                                index,
                                *value_id,
                                &mut predecessors_of,
                            )
                            .filter(|reached| !reached.is_empty())
                            .unwrap_or_else(|| defined.clone())
                        } else {
                            defined.clone()
                        };
                        for item in &effective {
                            let mut read_item = item.clone();
                            let mut relayed = false;
                            for _hop in 0..8 {
                                if let SemanticExpressionKind::Local { id: relay, .. } =
                                    &read_item.2.kind
                                    && let Some(relayed_from) = assignments.get(relay)
                                    && relayed_from.len() == 1
                                {
                                    read_item = relayed_from[0].clone();
                                    relayed = true;
                                } else {
                                    break;
                                }
                            }
                            if let SemanticExpressionKind::Local { id: merged, .. } =
                                &read_item.2.kind
                                && assignments.get(merged).is_some_and(|m| m.len() > 1)
                                && let Some(reaching) = Self::reaching_definition_sites(
                                    method,
                                    read_item.0,
                                    read_item.1,
                                    *merged,
                                    &mut predecessors_of,
                                )
                                .filter(|reached| reached.len() > 1)
                            {
                                let merged_reads: Vec<Option<CopyRead>> = reaching
                                    .iter()
                                    .map(|origin| {
                                        Self::parse_copy_read(
                                            origin.0,
                                            origin.1,
                                            &origin.2,
                                            width,
                                            resolver,
                                            definitions,
                                            lookup,
                                            to.root.is_none(),
                                        )
                                    })
                                    .collect();
                                if merged_reads.iter().all(|read| read.is_some()) {
                                    for merged_read in merged_reads {
                                        let mut kept = merged_read.unwrap();
                                        kept.keep = true;
                                        reads.push(Some(kept));
                                    }
                                    continue;
                                }
                            }
                            let parsed = Self::parse_copy_read(
                                read_item.0,
                                read_item.1,
                                &read_item.2,
                                width,
                                resolver,
                                definitions,
                                lookup,
                                to.root.is_none(),
                            );
                            if parsed.is_none()
                                && effective.len() == 1
                                && let Some(head) =
                                    Self::whole_value_head(item.0, item.1, &item.2, width, lookup)
                            {
                                let mut head_read = head;
                                head_read.keep = keep;
                                heads.push(CopyLane {
                                    block: block.id,
                                    index,
                                    lane,
                                    evidence: statement.evidence.clone(),
                                    to: CopyEnd {
                                        root: to.root.clone(),
                                        offset: to.offset + lane as i64 * width as i64,
                                    },
                                    base: address.clone(),
                                    displacement: displacement + lane as i64 * width as i64,
                                    width,
                                    reads: vec![head_read],
                                    carrier: Some(*value_id),
                                });
                            }
                            reads.push(parsed.map(|mut read| {
                                read.keep = keep || relayed;
                                read
                            }));
                        }
                    } else {
                        if SemanticConstants::try_int64(value_expr).is_some() {
                            reads.push(None);
                        } else {
                            reads.push(Self::parse_copy_read(
                                block.id,
                                index,
                                value_expr,
                                width,
                                resolver,
                                definitions,
                                lookup,
                                to.root.is_none(),
                            ));
                        }
                    }
                    if reads.iter().all(|read| read.is_some())
                        && reads
                            .iter()
                            .any(|read| read.as_ref().is_some_and(|item| !item.zero))
                    {
                        let carrier = match &value_expr.kind {
                            SemanticExpressionKind::Local { id, .. } => Some(*id),
                            _ => None,
                        };
                        found.push(CopyLane {
                            block: block.id,
                            index,
                            lane,
                            evidence: statement.evidence.clone(),
                            to: CopyEnd {
                                root: to.root.clone(),
                                offset: to.offset + lane as i64 * width as i64,
                            },
                            base: address.clone(),
                            displacement: displacement + lane as i64 * width as i64,
                            width,
                            reads: reads.into_iter().map(|read| read.unwrap()).collect(),
                            carrier,
                        });
                    }
                }
            }
        }

        let continuations: Vec<CopyLane> = heads
            .into_iter()
            .filter(|head| Self::has_continuation(head, &found))
            .collect();
        found.extend(continuations);

        let mut lanes_of_carrier: HashMap<i32, i32> = HashMap::new();
        for lane in &found {
            if let Some(carrier) = lane.carrier {
                *lanes_of_carrier.entry(carrier).or_insert(0) += 1;
            }
        }
        found
            .into_iter()
            .map(|mut lane| {
                if let Some(carrier) = lane.carrier
                    && mentions.get(&carrier).copied().unwrap_or(0)
                        != lanes_of_carrier.get(&carrier).copied().unwrap_or(0)
                {
                    for read in &mut lane.reads {
                        read.keep = true;
                    }
                }
                lane
            })
            .collect()
    }

    /// C# `ReachingDefinitionSites` (WideCopies.cs:333)。
    pub(crate) fn reaching_definition_sites(
        method: &SemanticMethod,
        block_id: i32,
        index: usize,
        local: i32,
        predecessors: &mut Option<HashMap<i32, Vec<i32>>>,
    ) -> Option<Vec<(i32, usize, SemanticExpression)>> {
        let blocks: HashMap<i32, &SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block))
            .collect();
        let start = blocks.get(&block_id)?;
        fn last_definition(block: &SemanticBlock, before: usize, local: i32) -> Option<usize> {
            for position in (0..before.min(block.statements.len())).rev() {
                if let SemanticStatementKind::Assign { target, .. } =
                    &block.statements[position].kind
                    && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local)
                {
                    return Some(position);
                }
            }
            None
        }
        let mut found: Vec<(i32, usize, SemanticExpression)> = Vec::new();
        if let Some(here) = last_definition(start, index, local) {
            if let SemanticStatementKind::Assign { value, .. } = &start.statements[here].kind {
                found.push((block_id, here, (**value).clone()));
            }
            return Some(found);
        }
        let preds = predecessors.get_or_insert_with(|| {
            let mut map: HashMap<i32, Vec<i32>> = HashMap::new();
            for block in &method.blocks {
                for successor in SemanticReachability::statement_successors(block) {
                    map.entry(successor).or_default().push(block.id);
                }
            }
            map
        });
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: Vec<i32> = vec![block_id];
        while let Some(current) = pending.pop() {
            if current == method.entry_block_id {
                return None;
            }
            let Some(incoming) = preds.get(&current) else {
                return None;
            };
            if incoming.is_empty() {
                return None;
            }
            for predecessor in incoming.clone() {
                if !seen.insert(predecessor) {
                    continue;
                }
                let Some(previous) = blocks.get(&predecessor) else {
                    continue;
                };
                if let Some(at) = last_definition(previous, previous.statements.len(), local) {
                    if let SemanticStatementKind::Assign { value, .. } =
                        &previous.statements[at].kind
                    {
                        found.push((predecessor, at, (**value).clone()));
                    }
                } else if seen.len() > 4096 {
                    return None;
                } else {
                    pending.push(predecessor);
                }
            }
        }
        Some(found)
    }

    /// C# `WholeValueHead` (WideCopies.cs:682)。
    pub(crate) fn whole_value_head(
        block_id: i32,
        index: usize,
        value: &SemanticExpression,
        width: i32,
        lookup: &dyn IInstanceFieldLookup,
    ) -> Option<CopyRead> {
        let held = match (&value.kind, &value.ty) {
            (
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. },
                TypeConstraint::ManagedValue { ty, .. },
            ) => ty.clone(),
            _ => return None,
        };
        if lookup.is_value_type(&held, None) != Some(true) {
            return None;
        }
        let size = lookup.unboxed_instance_size(&held, None)?;
        if size <= width {
            return None;
        }
        Some(CopyRead {
            block: block_id,
            index,
            from: CopyEnd {
                root: Some(value.clone()),
                offset: 0,
            },
            base: Some(value.clone()),
            displacement: 0,
            zero: false,
            keep: false,
        })
    }

    /// C# `HasContinuation` (WideCopies.cs:702)。
    pub(crate) fn has_continuation(head: &CopyLane, lanes: &[CopyLane]) -> bool {
        if head.reads.len() != 1 {
            return false;
        }
        let Some(root) = &head.reads[0].from.root else {
            return false;
        };
        lanes.iter().any(|next| {
            next.block == head.block
                && next.to.same_root_as(&head.to)
                && next.to.offset == head.to.offset + head.width as i64
                && next.reads.len() == 1
                && !next.reads[0].zero
                && next.reads[0]
                    .from
                    .root
                    .as_ref()
                    .is_some_and(|continued| FrameAddresses::same_root(continued, root))
                && next.reads[0].from.offset == head.width as i64
        })
    }

    /// C# `CopyEndOf` (WideCopies.cs:712)。
    pub(crate) fn copy_end_of(
        address: &SemanticExpression,
        displacement: i64,
        resolver: &FrameAddressResolver,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<CopyEnd> {
        if let Some(frame) = resolver.try_offset(address) {
            // 入口 sp 之上是调用方压的实参，归实参那几趟。
            if frame + displacement < 0 {
                return Some(CopyEnd {
                    root: None,
                    offset: frame + displacement,
                });
            }
            return None;
        }
        let mut total = displacement;
        let mut current = address.clone();
        for _depth in 0..8 {
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &current.kind
                && matches!(name.as_ref(), STORE_WRITEBACK | ADDRESS_WRITEBACK)
                && arguments.len() == 2
                && let Some(direct_stepped) = SemanticConstants::try_int64(&arguments[1])
            {
                total += direct_stepped;
                current = arguments[0].clone();
                continue;
            }
            let (root, offset) = FrameAddresses::try_flatten(&current, definitions, None, false);
            total += offset;
            if let SemanticExpressionKind::Local { id, .. } = &root.kind
                && let Some(defined) = definitions.get(id)
                && matches!(&defined.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. } if matches!(name.as_ref(), STORE_WRITEBACK | ADDRESS_WRITEBACK) && arguments.len() == 2)
                && let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &defined.kind
                && let Some(stepped) = SemanticConstants::try_int64(&arguments[1])
            {
                total += stepped;
                current = arguments[0].clone();
                continue;
            }
            return match &root.kind {
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. } => {
                    Some(CopyEnd {
                        root: Some(root),
                        offset: total,
                    })
                }
                _ => None,
            };
        }
        None
    }

    /// C# `IsWritebackAddress` (WideCopies.cs:767)。
    pub(crate) fn is_writeback_address(
        expression: Option<&SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        match expression {
            Some(expr) => {
                let is_writeback = |kind: &SemanticExpressionKind| matches!(kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), STORE_WRITEBACK | ADDRESS_WRITEBACK));
                if is_writeback(&expr.kind) {
                    true
                } else if let SemanticExpressionKind::Local { id, .. } = &expr.kind {
                    definitions
                        .get(id)
                        .is_some_and(|defined| is_writeback(&defined.kind))
                } else {
                    false
                }
            }
            None => false,
        }
    }

    /// C# `ParseCopyRead` (WideCopies.cs:773)。
    pub(crate) fn parse_copy_read(
        block_id: i32,
        index: usize,
        value: &SemanticExpression,
        width: i32,
        resolver: &FrameAddressResolver,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: &dyn IInstanceFieldLookup,
        to_frame: bool,
    ) -> Option<CopyRead> {
        match &value.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments,
                access_width,
                ..
            } if matches!(name.as_ref(), "load.unknown" | "load.compound") => {
                let bytes = if *access_width > 0 {
                    *access_width
                } else if name.as_ref() == "load.compound" {
                    16
                } else {
                    0
                };
                if bytes != width || arguments.is_empty() || arguments.len() > 2 {
                    return None;
                }
                let mut displacement: i64 = 0;
                if arguments.len() == 2 {
                    displacement = SemanticConstants::try_int64(&arguments[1])?;
                }
                let from = Self::copy_end_of(&arguments[0], displacement, resolver, definitions)?;
                Some(CopyRead {
                    block: block_id,
                    index,
                    from,
                    base: Some(arguments[0].clone()),
                    displacement,
                    zero: false,
                    keep: false,
                })
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments,
                access_width,
                ..
            } if name.as_ref() == "load.compound_part" && arguments.len() == 2 => {
                if *access_width != width {
                    return None;
                }
                let part = SemanticConstants::try_int64(&arguments[1])?;
                let SemanticExpressionKind::Local { id: token_id, .. } = &arguments[0].kind else {
                    return None;
                };
                let whole = definitions.get(token_id)?;
                if matches!(
                    &whole.kind,
                    SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
                ) && matches!(whole.ty, TypeConstraint::ManagedValue { .. })
                {
                    return Some(CopyRead {
                        block: block_id,
                        index,
                        from: CopyEnd {
                            root: Some((**whole).clone()),
                            offset: part * *access_width as i64,
                        },
                        base: Some((**whole).clone()),
                        displacement: part * *access_width as i64,
                        zero: false,
                        keep: false,
                    });
                }
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    name: wide_name,
                    arguments: wide_args,
                    ..
                } = &whole.kind
                    && wide_name.as_ref() == "load.compound"
                {
                    if wide_args.is_empty() || wide_args.len() > 2 {
                        return None;
                    }
                    let mut displacement: i64 = 0;
                    if wide_args.len() == 2 {
                        displacement = SemanticConstants::try_int64(&wide_args[1])?;
                    }
                    let from = Self::copy_end_of(
                        &wide_args[0],
                        displacement + part * *access_width as i64,
                        resolver,
                        definitions,
                    )?;
                    return Some(CopyRead {
                        block: block_id,
                        index,
                        from,
                        base: Some(wide_args[0].clone()),
                        displacement: displacement + part * *access_width as i64,
                        zero: false,
                        keep: false,
                    });
                }
                None
            }
            SemanticExpressionKind::Field { .. } => {
                let (root, offset, owner, start) = Self::field_chain_end(value, lookup)?;
                let bytes = Self::field_width(&value.ty, lookup);
                if bytes < width as i64
                    && !(bytes > 0
                        && Self::is_padding_range(
                            &owner,
                            start + bytes,
                            start + width as i64,
                            lookup,
                        ))
                    && !(to_frame
                        && WideAccessEvidence::read(&value.evidence)
                            .is_some_and(|(read, _)| read as i64 >= width as i64))
                {
                    return None;
                }
                Some(CopyRead {
                    block: block_id,
                    index,
                    from: CopyEnd {
                        root: Some(root.clone()),
                        offset,
                    },
                    base: Some(root),
                    displacement: offset,
                    zero: false,
                    keep: false,
                })
            }
            _ => {
                if SemanticConstants::try_int64(value) == Some(0) {
                    Some(CopyRead {
                        block: block_id,
                        index,
                        from: CopyEnd {
                            root: None,
                            offset: 0,
                        },
                        base: None,
                        displacement: 0,
                        zero: true,
                        keep: false,
                    })
                } else {
                    None
                }
            }
        }
    }

    fn is_padding_range(
        owner: &TypeKey,
        start: i64,
        end: i64,
        lookup: &dyn IInstanceFieldLookup,
    ) -> bool {
        let Some(fields) = lookup.complete_unboxed_instance_fields(owner, None) else {
            return false;
        };
        !fields.iter().any(|(offset, field)| {
            let width = Self::field_width(&field.ty, lookup);
            *offset < end && start < offset + width
        })
    }

    /// C# `FieldChainEnd` (WideCopies.cs:852)。
    ///
    /// NOTE(port): C# 经 `AccessPathResolver.OffsetOf` 取每级字段偏移；Rust 侧以
    /// `find_instance_field_by_name` + 反查偏移等价（`instance_field_offset_for`），
    /// 任一级查不到即返回 None，与 C# 的「链断」同式。
    pub(crate) fn field_chain_end(
        field: &SemanticExpression,
        lookup: &dyn IInstanceFieldLookup,
    ) -> Option<(SemanticExpression, i64, TypeKey, i64)> {
        let mut chain: Vec<SemanticExpression> = Vec::new();
        let mut current = field.clone();
        while matches!(current.kind, SemanticExpressionKind::Field { .. }) {
            chain.push(current.clone());
            match &current.kind {
                SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    ..
                } => {
                    current = (**receiver).clone();
                }
                _ => return None,
            }
        }
        if !matches!(
            current.kind,
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
        ) {
            return None;
        }
        let mut owner = Self::layout_owner(&current, lookup)?;
        let mut offset: i64 = 0;
        let mut start: i64 = 0;
        for (position, link) in chain.iter().rev().enumerate() {
            let SemanticExpressionKind::Field { key, .. } = &link.kind else {
                return None;
            };
            let at = lookup
                .instance_field_offset_for(&owner, key, None)
                .or_else(|| {
                    lookup
                        .find_instance_field_by_name(&owner, &key.name, None)
                        .and_then(|binding| {
                            // 字段表按偏移给键时退化为同式查找（无偏移事实时为 None）。
                            lookup.instance_field_offset(&binding.key)
                        })
                })?;
            offset += at;
            start = at;
            let is_outermost = position == chain.len() - 1;
            if !is_outermost {
                if let TypeConstraint::ManagedValue { ty: nested, .. } = &link.ty
                    && lookup.is_value_type(nested, None) == Some(true)
                {
                    owner = nested.clone();
                } else {
                    return None;
                }
            }
        }
        Some((current, offset, owner, start))
    }

    /// C# `LayoutOwner` (WideCopies.cs:894)。`paths` 查询以 `lookup` 等价展开。
    pub(crate) fn layout_owner(
        root: &SemanticExpression,
        lookup: &dyn IInstanceFieldLookup,
    ) -> Option<TypeKey> {
        match &root.ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. }
                if !ManagedArrayType::is_array(&root.ty) =>
            {
                if lookup.is_value_type(key, None) == Some(true) {
                    Some(key.clone())
                } else {
                    Some(key.clone())
                }
            }
            TypeConstraint::ManagedByRef { ty: Some(key), .. } => {
                (lookup.is_value_type(key, None) == Some(true)).then(|| key.clone())
            }
            TypeConstraint::ManagedValue { ty: key, .. } => {
                (lookup.is_value_type(key, None) == Some(true)).then(|| key.clone())
            }
            _ => None,
        }
    }

    /// C# `CopyGroups` (WideCopies.cs:905)。
    pub(crate) fn copy_groups(lanes: &[CopyLane]) -> Vec<Vec<CopyLane>> {
        let mut groups: Vec<Vec<CopyLane>> = Vec::new();
        // C# `GroupBy` 保首现序：根键按第一次出现排，不按名字排。
        let mut by_root: IndexMap<String, Vec<CopyLane>> = IndexMap::new();
        for lane in lanes {
            let key = match &lane.to.root {
                None => "frame".to_string(),
                Some(root) => Self::root_name(root),
            };
            by_root.entry(key).or_default().push(lane.clone());
        }
        for (_key, mut root_lanes) in by_root {
            root_lanes.sort_by_key(|lane| lane.to.offset);
            let mut current: Option<Vec<CopyLane>> = None;
            for lane in root_lanes {
                let split = match &current {
                    Some(group) => {
                        let max_end = group
                            .iter()
                            .map(|item| item.end())
                            .max()
                            .unwrap_or(group[0].to.offset);
                        lane.to.offset > max_end || !Self::same_deltas(&group[0], &lane)
                    }
                    None => false,
                };
                if split {
                    groups.push(current.take().unwrap());
                }
                current.get_or_insert_with(Vec::new).push(lane);
            }
            if let Some(group) = current {
                groups.push(group);
            }
        }
        groups
    }

    /// C# `SameDeltas` (WideCopies.cs:938)。
    pub(crate) fn same_deltas(left: &CopyLane, right: &CopyLane) -> bool {
        if left.reads.len() != right.reads.len() {
            return false;
        }
        for read in &left.reads {
            let Some(matching) = right.reads.iter().find(|other| other.block == read.block) else {
                return false;
            };
            if matching.zero != read.zero {
                return false;
            }
            if !read.zero
                && (!read.from.same_root_as(&matching.from)
                    || read.from.offset - left.to.offset != matching.from.offset - right.to.offset)
            {
                return false;
            }
        }
        true
    }

    /// C# `CopyLayout` (WideCopies.cs:965)。
    ///
    /// NOTE(port): `paths`（`AccessPathResolver`）的 PiecesInSpan/UsedExtent/
    /// IsValueOwner 查询以 `lookup` 字段表等价展开（见 `typed_layout`/`relayed_layout`/
    /// `slot_layout` 的 NOTE）；relayed/slots 两源同式。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn copy_layout(
        method: &SemanticMethod,
        group: &[CopyLane],
        slots: &[Slot],
        relayed: &[RelayedRange],
        lookup: &dyn IInstanceFieldLookup,
        accesses: &FrameAccessRanges,
        resolver: &FrameAddressResolver,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        array_cursors: bool,
    ) -> Option<Vec<CopyPiece>> {
        let low = &group[0];
        let width = (group.iter().map(|lane| lane.end()).max()? - low.to.offset) as i32;
        let sources: Vec<&CopyRead> = low.reads.iter().filter(|read| !read.zero).collect();
        // 各源都算一遍，取片数最少的那个（并列取靠前的源，与原先「按序试到第一个」一致）。
        // 取第一个能定型的源时，结果取决于组被定型的先后：`relayed` 里先到的字段式片段会把
        // 后面组的整颗类型片段盖掉（整颗拷贝退化成逐字段拷贝、再被当成已成型跳过），
        // 而遍历次序随进程随机 → 同一方法时好时坏。按片数取最粗的，既与次序无关，也保住
        // 类型最完整的那份布局（整颗 Vector3/Quaternion/结构体优先于它的字段拆分）。
        let mut candidates: Vec<Vec<CopyPiece>> = Vec::new();
        if let Some(written) = Self::typed_layout(&low.to, width, lookup, array_cursors) {
            candidates.push(written);
        }
        for read in &sources {
            if let Some(read_from) = Self::typed_layout(&read.from, width, lookup, array_cursors) {
                candidates.push(read_from);
            }
        }
        let last = group.iter().map(|lane| lane.index).max().unwrap_or(0);
        let dead_in_destination =
            |start: i64, end: i64| !accesses.live_after(method, low.block, last, start, end);
        let never_written = |start: i64, end: i64| {
            !accesses
                .all_writes
                .iter()
                .any(|range| range.0 < end && start < range.1)
        };
        if low.to.root.is_none() && width > 1 {
            let live_end = Self::overwritten_tail_end(
                method,
                low.block,
                last,
                low.to.offset,
                width,
                resolver,
                definitions,
            );
            let live_width = (live_end - low.to.offset) as i32;
            if live_width > 0 && live_width < width {
                for read in &sources {
                    if let Some(trimmed) =
                        Self::typed_layout(&read.from, live_width, lookup, array_cursors)
                    {
                        candidates.push(trimmed);
                    }
                }
            }
        }
        let same_content_at = |block_id: i32, index: usize, range: &RelayedRange| {
            accesses.writers_reaching(
                method,
                block_id,
                index,
                range.start,
                range.start + range.width,
            ) == accesses.writers_reaching(
                method,
                range.block,
                range.index,
                range.start,
                range.start + range.width,
            )
        };
        if low.to.root.is_none()
            && let Some(into_relayed) = Self::relayed_layout(
                low.to.offset,
                width,
                relayed,
                lookup,
                &dead_in_destination,
                &|range| same_content_at(low.block, last + 1, range),
            )
        {
            candidates.push(into_relayed);
        }
        for read in &sources {
            if read.from.root.is_none()
                && let Some(from_relayed) = Self::relayed_layout(
                    read.from.offset,
                    width,
                    relayed,
                    lookup,
                    &never_written,
                    &|range| same_content_at(read.block, read.index, range),
                )
            {
                candidates.push(from_relayed);
            }
        }
        if low.to.root.is_none()
            && let Some(into_slots) =
                Self::slot_layout(low.to.offset, width, slots, lookup, &dead_in_destination)
        {
            candidates.push(into_slots);
        }
        for read in &sources {
            if read.from.root.is_none()
                && let Some(from_slots) =
                    Self::slot_layout(read.from.offset, width, slots, lookup, &never_written)
            {
                candidates.push(from_slots);
            }
        }
        if candidates.is_empty() {
            return None;
        }
        // 按源序取第一份；只有当第一份是「已成型」（片边界与各路完全一致，等于什么都不拆）
        // 且后面某源给出更粗的布局（片数更少，即把逐字段的几路合成整颗值）时，才改用那份。
        // 不能一律取片数最少的：那会把已经成型的整颗拷贝拆成逐字段（Ray → 4 片）。
        // 也不能一律取第一份：`relayed` 里先到的逐字段片段会把后面源给出的整颗类型布局挡掉，
        // 而遍历次序随进程随机，同一方法时好时坏。
        let first_len = candidates[0].len();
        let pick = if Self::is_already_fieldwise(group, &candidates[0], slots) {
            candidates
                .iter()
                .position(|pieces| pieces.len() < first_len)
                .unwrap_or(0)
        } else {
            0
        };
        Some(candidates.swap_remove(pick))
    }

    /// C# `OverwrittenTailEnd` (WideCopies.cs:1065)。
    pub(crate) fn overwritten_tail_end(
        method: &SemanticMethod,
        block_id: i32,
        after_index: usize,
        start: i64,
        width: i32,
        resolver: &FrameAddressResolver,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> i64 {
        let mut live_end = start + width as i64;
        let Some(block) = method.blocks.iter().find(|block| block.id == block_id) else {
            return live_end;
        };
        for index in (after_index + 1)..block.statements.len() {
            if live_end <= start {
                break;
            }
            let statement = &block.statements[index];
            let mut observes_frame = false;
            for expr in SemanticExpressionWalk::all_statement(statement) {
                match &expr.kind {
                    SemanticExpressionKind::Call { .. }
                    | SemanticExpressionKind::NewObject { .. }
                    | SemanticExpressionKind::NewArray { .. } => {
                        observes_frame = true;
                    }
                    SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } if name.starts_with("call.") => {
                        observes_frame = true;
                    }
                    SemanticExpressionKind::RuntimeIntrinsic {
                        name,
                        arguments,
                        access_width,
                        ..
                    } if matches!(name.as_ref(), "load.unknown" | "load.compound") => {
                        if arguments.is_empty() {
                            observes_frame = true;
                        } else {
                            let mut disp: i64 = 0;
                            let has_disp = arguments.len() >= 2
                                && SemanticConstants::try_int64(&arguments[1]).map_or(
                                    false,
                                    |value| {
                                        disp = value;
                                        true
                                    },
                                );
                            match Self::copy_end_of(
                                &arguments[0],
                                if has_disp { disp } else { 0 },
                                resolver,
                                definitions,
                            ) {
                                None => observes_frame = true,
                                Some(load_end) => {
                                    if load_end.root.is_none() {
                                        let load_width = if *access_width > 0 {
                                            *access_width as i64
                                        } else {
                                            16
                                        };
                                        if load_end.offset < live_end
                                            && start < load_end.offset + load_width
                                        {
                                            observes_frame = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
                if observes_frame {
                    break;
                }
            }
            if observes_frame {
                break;
            }
            if let SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                ..
            } = &statement.kind
                && matches!(name.as_ref(), "store.unknown" | "store.compound")
                && arguments.len() >= 2
            {
                let mut disp: i64 = 0;
                let has_disp = arguments.len() >= 3
                    && SemanticConstants::try_int64(&arguments[arguments.len() - 1]).map_or(
                        false,
                        |value| {
                            disp = value;
                            true
                        },
                    );
                let address = if has_disp {
                    &arguments[arguments.len() - 2]
                } else {
                    &arguments[arguments.len() - 1]
                };
                let store_width: i64 = if *access_width > 0 {
                    *access_width as i64
                } else if name.as_ref() == "store.compound" {
                    16
                } else {
                    0
                };
                if store_width > 0
                    && let Some(copy_end) = Self::copy_end_of(address, disp, resolver, definitions)
                    && copy_end.root.is_none()
                {
                    let s_start = copy_end.offset;
                    let s_end = s_start + store_width;
                    if s_start < live_end && s_end >= live_end {
                        live_end = s_start.max(start);
                    }
                }
            }
        }
        live_end
    }

    /// C# `TypedLayout` (WideCopies.cs:1159)。
    ///
    /// NOTE(port): `paths.PiecesInSpan`/`UsedExtent`/`IsValueOwner`/`SlotWidth`
    /// 以 `lookup` 字段表等价展开：字段片按 `complete_unboxed_instance_fields`
    /// 的偏移+宽给出（见 `pieces_in_span_local`）。
    pub(crate) fn typed_layout(
        end: &CopyEnd,
        width: i32,
        lookup: &dyn IInstanceFieldLookup,
        array_cursors: bool,
    ) -> Option<Vec<CopyPiece>> {
        if array_cursors
            && let Some(array_root) = &end.root
            && let Some(element) = ManagedArrayType::try_element(&array_root.ty)
            && end.offset >= ManagedArrayType::VECTOR_OFFSET as i64
        {
            let element_key = ManagedArrayType::key_of(&element);
            let is_value_element = element_key
                .as_ref()
                .is_some_and(|key| lookup.is_value_type(key, None) == Some(true));
            let stride: Option<i64> = if let Some(key) = &element_key
                && is_value_element
            {
                lookup
                    .unboxed_instance_size(key, None)
                    .map(|size| size as i64)
            } else {
                Self::slot_width_local(&element, lookup).map(|width| width as i64)
            };
            if let Some(elem_stride) = stride.filter(|stride| *stride > 0) {
                let mut pieces: Vec<CopyPiece> = Vec::new();
                let mut cursor: i32 = 0;
                let mut ok = true;
                while cursor < width {
                    let in_element = (end.offset - ManagedArrayType::VECTOR_OFFSET as i64
                        + cursor as i64)
                        % elem_stride;
                    let slice = (elem_stride - in_element).min((width - cursor) as i64) as i32;
                    if in_element == 0 && slice as i64 == elem_stride {
                        let piece_type = if matches!(
                            element,
                            TypeConstraint::Float { .. }
                                | TypeConstraint::Integer { .. }
                                | TypeConstraint::Enum { .. }
                        ) {
                            element.clone()
                        } else if is_value_element {
                            TypeConstraint::ManagedValue {
                                ty: element_key.clone().unwrap(),
                                evidence: array_root.evidence.clone(),
                            }
                        } else {
                            element.clone()
                        };
                        pieces.push(CopyPiece {
                            offset: cursor as i64,
                            width: elem_stride as i32,
                            ty: piece_type,
                        });
                        cursor += elem_stride as i32;
                        continue;
                    }
                    if in_element == 0
                        && is_value_element
                        && let Some(key) = &element_key
                        && Self::used_extent_local(key, lookup) <= slice as i64
                    {
                        pieces.push(CopyPiece {
                            offset: cursor as i64,
                            width: elem_stride as i32,
                            ty: TypeConstraint::ManagedValue {
                                ty: key.clone(),
                                evidence: array_root.evidence.clone(),
                            },
                        });
                        cursor += slice;
                        continue;
                    }
                    if is_value_element
                        && let Some(key) = &element_key
                        && let Some(inner) =
                            Self::pieces_in_span_local(key, in_element, slice, lookup)
                    {
                        for piece in inner {
                            pieces.push(CopyPiece {
                                offset: cursor as i64 + (piece.offset - in_element),
                                width: piece.width,
                                ty: piece.ty,
                            });
                        }
                        cursor += slice;
                        continue;
                    }
                    ok = false;
                    break;
                }
                if ok && !pieces.is_empty() {
                    return Some(pieces);
                }
            }
            return None;
        }

        let owner = Self::layout_owner(end.root.as_ref()?, lookup)?;
        if lookup.is_value_type(&owner, None) == Some(true)
            && !super::semantic_resolvers::AbiTypeKeys::is_fully_bound(&owner)
        {
            return None;
        }
        if end.offset == 0
            && lookup.is_value_type(&owner, None) == Some(true)
            && let Some(size) = lookup.unboxed_instance_size(&owner, None)
            && size > 0
            && Self::used_extent_local(&owner, lookup) <= width as i64
            && width <= size
        {
            return Some(vec![CopyPiece {
                offset: 0,
                width: size,
                ty: TypeConstraint::ManagedValue {
                    ty: owner.clone(),
                    evidence: end.root.as_ref().unwrap().evidence.clone(),
                },
            }]);
        }
        Self::pieces_in_span_local(&owner, end.offset, width, lookup).map(|pieces| {
            pieces
                .into_iter()
                .map(|piece| CopyPiece {
                    offset: piece.offset - end.offset,
                    width: piece.width,
                    ty: piece.ty,
                })
                .collect()
        })
    }

    pub(crate) fn slot_width_local(
        ty: &TypeConstraint,
        lookup: &dyn IInstanceFieldLookup,
    ) -> Option<i32> {
        match ty {
            TypeConstraint::Integer { width, .. } if *width > 0 => Some((*width / 8).max(1)),
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } if *width > 0 => Some((*width / 8).max(1)),
                _ => None,
            },
            TypeConstraint::Float { width, .. } => Some(width / 8),
            TypeConstraint::ManagedReference { .. }
            | TypeConstraint::NativePointer { .. }
            | TypeConstraint::FunctionPointer { .. } => Some(8),
            TypeConstraint::ManagedValue { ty: key, .. } => lookup.unboxed_instance_size(key, None),
            _ => None,
        }
    }

    /// `AccessPathResolver.UsedExtent` 的本地等价：字段表覆盖的最高尾端。
    pub(crate) fn used_extent_local(owner: &TypeKey, lookup: &dyn IInstanceFieldLookup) -> i64 {
        lookup
            .complete_unboxed_instance_fields(owner, None)
            .map(|fields| {
                fields
                    .iter()
                    .map(|(offset, field)| offset + Self::field_width(&field.ty, lookup))
                    .max()
                    .unwrap_or(0)
            })
            .unwrap_or(0)
    }

    /// `AccessPathResolver.PiecesInSpan` 的本地等价（单层字段展开）：
    /// 区间内完整字段原样给，跨界的值类型字段往里递归拆一层，标量被切开则 None。
    pub(crate) fn pieces_in_span_local(
        owner: &TypeKey,
        start: i64,
        width: i32,
        lookup: &dyn IInstanceFieldLookup,
    ) -> Option<Vec<SpanPieceLocal>> {
        Self::pieces_in_span_depth(owner, start, width, lookup, 0)
    }

    fn pieces_in_span_depth(
        owner: &TypeKey,
        start: i64,
        width: i32,
        lookup: &dyn IInstanceFieldLookup,
        depth: i32,
    ) -> Option<Vec<SpanPieceLocal>> {
        if depth > 6 || width <= 0 {
            return None;
        }
        let fields = lookup.complete_unboxed_instance_fields(owner, None)?;
        if fields.is_empty() {
            return None;
        }
        let end = start + width as i64;
        let mut result: Vec<SpanPieceLocal> = Vec::new();
        for (offset, field) in &fields {
            let field_end = offset + Self::field_width(&field.ty, lookup);
            if field_end <= start || *offset >= end {
                continue;
            }
            if *offset >= start && field_end <= end {
                result.push(SpanPieceLocal {
                    offset: *offset,
                    width: (field_end - offset) as i32,
                    ty: field.ty.clone(),
                });
                continue;
            }
            if let TypeConstraint::ManagedValue { ty: inner, .. } = &field.ty
                && lookup.is_value_type(inner, None) == Some(true)
            {
                let from = (start - offset).max(0);
                let to = (end - offset).min(field_end - offset);
                let nested =
                    Self::pieces_in_span_depth(inner, from, (to - from) as i32, lookup, depth + 1)?;
                for piece in nested {
                    result.push(SpanPieceLocal {
                        offset: offset + piece.offset,
                        width: piece.width,
                        ty: piece.ty,
                    });
                }
                continue;
            }
            return None;
        }
        if result.is_empty() {
            None
        } else {
            Some(result)
        }
    }

    /// C# `RelayedLayout` (WideCopies.cs:1254)。
    pub(crate) fn relayed_layout(
        start: i64,
        width: i32,
        relayed: &[RelayedRange],
        lookup: &dyn IInstanceFieldLookup,
        droppable: &dyn Fn(i64, i64) -> bool,
        same_content: &dyn Fn(&RelayedRange) -> bool,
    ) -> Option<Vec<CopyPiece>> {
        let end = start + width as i64;
        let overlapping: Vec<&RelayedRange> = relayed
            .iter()
            .filter(|range| {
                range.start < end && start < range.start + range.width && same_content(range)
            })
            .collect();
        let mut known: Vec<(i64, i64)> = overlapping
            .iter()
            .map(|range| (range.start, range.start + range.width))
            .collect();
        known.sort_by_key(|range| range.0);
        known.push((end, end));
        let mut cursor = start;
        for (range_start, range_end) in &known {
            if *range_start > cursor && !droppable(cursor, *range_start) {
                return None;
            }
            cursor = cursor.max(*range_end);
        }
        let mut found: Vec<CopyPiece> = Vec::new();
        for range in &overlapping {
            for piece in &range.pieces {
                let at = range.start + piece.offset;
                if at + piece.width as i64 <= start || at >= end {
                    continue;
                }
                if at < start || at + piece.width as i64 > end {
                    let from = at.max(start);
                    let to = (at + piece.width as i64).min(end);
                    let TypeConstraint::ManagedValue { ty: owner, .. } = &piece.ty else {
                        return None;
                    };
                    if lookup.is_value_type(owner, None) != Some(true) {
                        return None;
                    }
                    if from == at && Self::used_extent_local(owner, lookup) <= to - from {
                        if !found.iter().any(|item| item.offset == at - start) {
                            found.push(CopyPiece {
                                offset: at - start,
                                width: piece.width,
                                ty: piece.ty.clone(),
                            });
                        }
                        continue;
                    }
                    let inner =
                        Self::pieces_in_span_local(owner, from - at, (to - from) as i32, lookup)?;
                    for part in inner {
                        let part_offset = at + part.offset - start;
                        if !found.iter().any(|item| item.offset == part_offset) {
                            found.push(CopyPiece {
                                offset: part_offset,
                                width: part.width,
                                ty: part.ty,
                            });
                        }
                    }
                    continue;
                }
                if !found.iter().any(|item| item.offset == at - start) {
                    found.push(CopyPiece {
                        offset: at - start,
                        width: piece.width,
                        ty: piece.ty.clone(),
                    });
                }
            }
        }
        found.sort_by_key(|piece| piece.offset);
        for index in 1..found.len() {
            if found[index - 1].offset + found[index - 1].width as i64 > found[index].offset {
                return None;
            }
        }
        if found.is_empty() { None } else { Some(found) }
    }

    /// C# `SlotLayout` (WideCopies.cs:1344)。
    pub(crate) fn slot_layout(
        start: i64,
        width: i32,
        slots: &[Slot],
        lookup: &dyn IInstanceFieldLookup,
        droppable: &dyn Fn(i64, i64) -> bool,
    ) -> Option<Vec<CopyPiece>> {
        let end = start + width as i64;
        let mut pieces: Vec<CopyPiece> = Vec::new();
        let mut cursor = start;
        let mut typed = false;
        let mut ordered: Vec<&Slot> = slots
            .iter()
            .filter(|slot| slot.start < end && start < slot.end())
            .collect();
        ordered.sort_by_key(|slot| slot.start);
        for slot in ordered {
            if slot.versioned || (slot.start < cursor && cursor != start) {
                return None;
            }
            if slot.start > cursor && !droppable(cursor, slot.start) {
                return None;
            }
            let from = start.max(slot.start);
            let to = end.min(slot.end());
            if from == slot.start
                && (to == slot.end()
                    || (lookup.is_value_type(&slot.ty, None) == Some(true)
                        && Self::used_extent_local(&slot.ty, lookup) <= to - from))
            {
                pieces.push(CopyPiece {
                    offset: from - start,
                    width: (to - from) as i32,
                    ty: slot.local.ty.clone(),
                });
            } else if lookup.is_value_type(&slot.ty, None) == Some(true)
                && let Some(inner) = Self::pieces_in_span_local(
                    &slot.ty,
                    from - slot.start,
                    (to - from) as i32,
                    lookup,
                )
            {
                for piece in inner {
                    pieces.push(CopyPiece {
                        offset: slot.start + piece.offset - start,
                        width: piece.width,
                        ty: piece.ty,
                    });
                }
            } else {
                return None;
            }
            typed = true;
            cursor = to;
        }
        if !typed || (cursor < end && !droppable(cursor, end)) {
            None
        } else {
            Some(pieces)
        }
    }

    /// C# `IsAlreadyFieldwise` (WideCopies.cs:1392)。
    pub(crate) fn is_already_fieldwise(
        group: &[CopyLane],
        pieces: &[CopyPiece],
        slots: &[Slot],
    ) -> bool {
        let start = group[0].to.offset;
        if group.len() == pieces.len()
            && group.iter().zip(pieces.iter()).all(|(lane, piece)| {
                lane.to.offset - start == piece.offset && lane.width == piece.width
            })
        {
            return true;
        }
        pieces.len() == 1
            && group[0].to.root.is_none()
            && group[0]
                .reads
                .iter()
                .all(|read| read.from.root.is_none() && !read.zero)
            && slots
                .iter()
                .any(|slot| slot.start == start && slot.size == pieces[0].width as i64)
            && group[0].reads.iter().all(|read| {
                slots.iter().any(|slot| {
                    slot.start == read.from.offset && slot.size == pieces[0].width as i64
                })
            })
    }

    /// C# `CopyGroupIsQuiet` (WideCopies.cs:1412)。
    pub(crate) fn copy_group_is_quiet(
        method: &SemanticMethod,
        group: &[CopyLane],
        accesses: &FrameAccessRanges,
    ) -> bool {
        let Some(block) = method
            .blocks
            .iter()
            .find(|block| block.id == group[0].block)
        else {
            return false;
        };
        let low = group[0].to.offset;
        let high = group.iter().map(|lane| lane.end()).max().unwrap_or(low);
        let group_stores: HashSet<usize> = group.iter().map(|lane| lane.index).collect();
        let mut addresses: HashSet<i32> = HashSet::new();
        let add_locals = |expr: &SemanticExpression, addresses: &mut HashSet<i32>| {
            for node in SemanticExpressionWalk::all(Some(&Arc::new(expr.clone()))) {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                    addresses.insert(*id);
                }
            }
        };
        for read in &group[0].reads {
            if let Some(base) = &read.base {
                add_locals(base, &mut addresses);
            }
        }
        add_locals(&group[0].base, &mut addresses);
        for lane in group {
            for read in &lane.reads {
                if let Some(root) = &read.from.root {
                    add_locals(root, &mut addresses);
                }
            }
            if let Some(root) = &lane.to.root {
                add_locals(root, &mut addresses);
            }
        }
        let min_store = group_stores.iter().min().copied().unwrap_or(0);
        let max_store = group_stores.iter().max().copied().unwrap_or(0);
        for index in min_store..=max_store {
            if !group_stores.contains(&index)
                && (Self::disturbs_copy(&block.statements[index], &addresses, false)
                    || (group[0].to.root.is_none()
                        && accesses.reads(group[0].block, index, low, high)))
            {
                return false;
            }
        }
        let mut arms: Vec<i32> = Vec::new();
        for read in &group[0].reads {
            if !arms.contains(&read.block) {
                arms.push(read.block);
            }
        }
        for arm in &arms {
            let reads: Vec<&CopyRead> = group
                .iter()
                .flat_map(|lane| lane.reads.iter())
                .filter(|read| read.block == *arm)
                .collect();
            let from = reads.iter().map(|read| read.index).min().unwrap_or(0);
            let to = reads.iter().map(|read| read.index).max().unwrap_or(0);
            let Some(arm_block) = method.blocks.iter().find(|block| block.id == *arm) else {
                continue;
            };
            for index in from..=to {
                if reads.iter().any(|read| read.index == index) {
                    continue;
                }
                if *arm == group[0].block && group_stores.contains(&index) {
                    let overlapping = reads.iter().any(|read| {
                        !read.zero
                            && read.from.same_root_as(&group[0].to)
                            && read.from.offset < high
                            && low < read.from.offset + group[0].width as i64
                    });
                    if overlapping {
                        return false;
                    }
                    continue;
                }
                let elsewhere = reads
                    .iter()
                    .all(|read| read.zero || read.from.root.is_none())
                    && accesses.writes_elsewhere(
                        *arm,
                        index,
                        &group
                            .iter()
                            .flat_map(|lane| lane.reads.iter())
                            .filter(|read| !read.zero && read.block == *arm && read.index < index)
                            .map(|read| {
                                let lane =
                                    group.iter().find(|lane| lane.reads.contains(read)).unwrap();
                                (read.from.offset, read.from.offset + lane.width as i64)
                            })
                            .collect::<Vec<_>>(),
                    );
                if Self::disturbs_copy(&arm_block.statements[index], &addresses, !elsewhere) {
                    return false;
                }
            }
        }
        true
    }

    /// C# `DisturbsCopy` (WideCopies.cs:1481)。
    pub(crate) fn disturbs_copy(
        statement: &SemanticStatement,
        addresses: &HashSet<i32>,
        stores: bool,
    ) -> bool {
        if let SemanticStatementKind::Assign { target, .. } = &statement.kind
            && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if addresses.contains(id))
        {
            return true;
        }
        if stores
            && (matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
                || matches!(&statement.kind, SemanticStatementKind::Assign { target, .. } if !matches!(&target.kind, SemanticExpressionKind::Local { .. })))
        {
            return true;
        }
        SemanticExpressionWalk::all_statement(statement).iter().any(|node| {
            matches!(node.kind, SemanticExpressionKind::Call { .. } | SemanticExpressionKind::NewObject { .. })
                || matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.starts_with("call."))
        })
    }

    /// C# `TypedFrameWrites` (WideCopies.cs:290)。
    pub(crate) fn typed_frame_writes(
        method: &SemanticMethod,
        resolver: &FrameAddressResolver,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: &dyn IInstanceFieldLookup,
    ) -> Vec<RelayedRange> {
        let mut found: Vec<RelayedRange> = Vec::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                let SemanticStatementKind::StoreIntrinsic {
                    name,
                    arguments,
                    access_width,
                    ..
                } = &statement.kind
                else {
                    continue;
                };
                if !matches!(name.as_ref(), "store.compound" | "store.unknown")
                    || arguments.len() < 2
                {
                    continue;
                }
                let mut displacement: i64 = 0;
                let has_displacement = arguments.len() >= 3
                    && SemanticConstants::try_int64(&arguments[arguments.len() - 1]).map_or(
                        false,
                        |value| {
                            displacement = value;
                            true
                        },
                    );
                let values: &[SemanticExpression] = if has_displacement {
                    &arguments[..arguments.len() - 2]
                } else {
                    &arguments[..arguments.len() - 1]
                };
                let address = if has_displacement {
                    &arguments[arguments.len() - 2]
                } else {
                    &arguments[arguments.len() - 1]
                };
                if values.len() != 1 {
                    continue;
                }
                let TypeConstraint::ManagedValue { ty: value_type, .. } = &values[0].ty else {
                    continue;
                };
                if lookup.is_value_type(value_type, None) != Some(true) {
                    continue;
                }
                let Some(size) = lookup
                    .unboxed_instance_size(value_type, None)
                    .filter(|size| *size > 0)
                else {
                    continue;
                };
                if *access_width > 0 && *access_width < size {
                    continue;
                }
                let Some(to) = Self::copy_end_of(address, displacement, resolver, definitions)
                else {
                    continue;
                };
                if to.root.is_some() {
                    continue;
                }
                found.push(RelayedRange {
                    start: to.offset,
                    width: size as i64,
                    pieces: vec![CopyPiece {
                        offset: 0,
                        width: size,
                        ty: values[0].ty.clone(),
                    }],
                    block: block.id,
                    index: index + 1,
                });
                let _ = &value_type;
            }
        }
        found
    }
}
