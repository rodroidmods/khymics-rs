//! Port of `Khymics.Decompiler/Analysis/StackSlotAnalysis.cs`
//! (models, `Mem2RegPromoter`, and the main `StackSlotAnalyzer.Analyze`).
//! The partial-class helpers live in `stack_slot_inference.rs` and
//! `stack_slot_analysis_indexed.rs`.

use std::fmt;
use std::sync::{Arc, OnceLock};

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    BlockId, MachineMethod, MachineOpcode, MachineOperation, MemoryRegion, OperationId, ValueId,
};

use super::control_flow_graph::ControlFlowGraph;
use super::dominance_analysis::{DominanceAnalysis, DominanceInfo};
use super::pointer_extent::PointerExtent;
use super::stack_slot_analysis_indexed::{IndexedStackAccess, IndexedStackExtents};
use super::stack_slot_inference::{StackAddress, StackAddressInference, edge_kind_name};

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct StackSlot {
    pub base: Arc<str>,
    pub offset: i64,
    pub size: i32,
}

impl StackSlot {
    pub fn new(base: impl Into<Arc<str>>, offset: i64, size: i32) -> Self {
        Self {
            base: base.into(),
            offset,
            size,
        }
    }

    pub fn end(&self) -> i64 {
        if self.offset > i64::MAX - self.size as i64 {
            i64::MAX
        } else {
            self.offset + self.size as i64
        }
    }
}

impl fmt::Display for StackSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // C# $"[{Base}{Offset:+#;-#;+0}, {Size}]"
        if self.offset >= 0 {
            write!(f, "[{}+{}, {}]", self.base, self.offset, self.size)
        } else {
            write!(f, "[{}{}, {}]", self.base, self.offset, self.size)
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StackAccessKind {
    Load,
    Store,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StackAccess {
    pub operation: OperationId,
    pub block: BlockId,
    pub kind: StackAccessKind,
    pub slot: StackSlot,
    pub address_input_index: i32,
    pub value_input_index: Option<i32>,
    pub address_value: Option<ValueId>,
    pub is_volatile_or_atomic: bool,
}

#[derive(Clone, Debug)]
pub struct StackSlotInfo {
    pub slot: StackSlot,
    pub accesses: Arc<[StackAccess]>,
    pub has_overlap: bool,
    pub escapes: bool,
    pub is_promotable: bool,
    pub rejection_reason: Option<String>,
    /// 结构体分段搬运里的一段（与相邻那段是同一颗值的字节，见 AggregateCopyPieces）。
    pub is_aggregate_piece: bool,
}

#[derive(Clone, Debug)]
pub struct StackSlotAnalysisResult {
    pub slots: IndexMap<StackSlot, StackSlotInfo>,
    pub accesses: IndexMap<OperationId, StackAccess>,
    pub promotable_slots: IndexSet<StackSlot>,
    pub has_unknown_stack_access: bool,
    /// 所在对象没有按保守区间处理的按下标访问：它们只碰哪几格是假设，要在建好的 SSA 上验证（`StackSlotAnalyzer::check_indexed_extents`）。
    pub assumed_indexed_accesses: Arc<[IndexedStackAccess]>,
    pub indexed_extents: Option<IndexedStackExtents>,
}

impl StackSlotAnalysisResult {
    pub fn new(
        slots: IndexMap<StackSlot, StackSlotInfo>,
        accesses: IndexMap<OperationId, StackAccess>,
        has_unknown_stack_access: bool,
        assumed_indexed_accesses: Vec<IndexedStackAccess>,
        indexed_extents: Option<IndexedStackExtents>,
    ) -> Self {
        let promotable_slots: IndexSet<StackSlot> = slots
            .values()
            .filter(|info| info.is_promotable)
            .map(|info| info.slot.clone())
            .collect();
        Self {
            slots,
            accesses,
            promotable_slots,
            has_unknown_stack_access,
            assumed_indexed_accesses: Arc::from(assumed_indexed_accesses),
            indexed_extents,
        }
    }

    pub fn try_get_promotable_access(&self, operation: OperationId) -> Option<StackAccess> {
        let access = self.accesses.get(&operation)?;
        if self.promotable_slots.contains(&access.slot) {
            Some(access.clone())
        } else {
            None
        }
    }

    pub fn variable_name(slot: &StackSlot) -> String {
        format!("stack:{}:{}:{}", slot.base, slot.offset, slot.size)
    }
}

#[derive(Clone, Debug)]
pub struct Mem2RegResult {
    pub stack_analysis: StackSlotAnalysisResult,
    pub promoted_operations: IndexMap<OperationId, Arc<str>>,
    pub promoted_slots: IndexSet<StackSlot>,
}

impl Mem2RegResult {
    pub fn is_promoted(&self, operation: OperationId) -> bool {
        self.promoted_operations.contains_key(&operation)
    }
}

pub struct Mem2RegPromoter;

impl Mem2RegPromoter {
    /// 产生无副作用的提升计划；真正的 load/store 改写由 SSA rename 同步完成。
    pub fn plan(analysis: &StackSlotAnalysisResult) -> Mem2RegResult {
        let promoted_operations: IndexMap<OperationId, Arc<str>> = analysis
            .accesses
            .values()
            .filter(|access| analysis.promotable_slots.contains(&access.slot))
            .map(|access| {
                (
                    access.operation,
                    Arc::from(StackSlotAnalysisResult::variable_name(&access.slot)),
                )
            })
            .collect();
        Mem2RegResult {
            stack_analysis: analysis.clone(),
            promoted_operations,
            promoted_slots: analysis.promotable_slots.clone(),
        }
    }
}

fn wide_slot_hold_enabled() -> bool {
    // C# static readonly: env read once at type init.
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| crate::cached_env!("IL2CPP_HOLD_WIDE_SLOTS") == Some("1"))
}

fn trace_stackslot() -> Option<String> {
    crate::cached_env!("IL2CPP_TRACE_STACKSLOT")
        .filter(|value| !value.is_empty())
        .map(str::to_string)
}

pub struct StackSlotAnalyzer;

impl StackSlotAnalyzer {
    pub fn analyze(method: &MachineMethod) -> StackSlotAnalysisResult {
        Self::analyze_with(method, None, None, None)
    }

    pub fn analyze_with(
        method: &MachineMethod,
        mut indexed_extents: Option<IndexedStackExtents>,
        callee_reads: Option<&dyn Fn(u64, &str) -> bool>,
        callee_extent: Option<&dyn Fn(u64, &str) -> Option<PointerExtent>>,
    ) -> StackSlotAnalysisResult {
        let inference = Self::infer_stack_addresses(method, callee_reads);
        let addresses = &inference.addresses;
        let mut accesses: IndexMap<OperationId, StackAccess> = IndexMap::new();
        let mut escaped_offsets: IndexSet<i64> = inference.merged_offsets.clone();
        // 交给直接调用、被调方碰到哪儿说得清的帧对象：起点 → 被调方碰到的最远末端（相对起点）。
        let mut known_escapes: IndexMap<i64, i64> = IndexMap::new();
        let mut used_values: Option<IndexSet<ValueId>> = None;
        let allocations = Self::dynamic_allocation_results(method);
        let mut indexed_objects: IndexSet<i64> = IndexSet::new();
        let mut indexed_accesses: Vec<IndexedStackAccess> = Vec::new();
        let mut indescribable: IndexSet<i64> = IndexSet::new();
        let mut promotion_blocked_slots: IndexSet<StackSlot> = IndexSet::new();
        let mut unknown_stack_access = inference.unresolved;
        let diagnose = crate::cached_env!("IL2CPP_TRACE_STACKSLOT") == Some("2");
        let opcode_map = if diagnose {
            Some(Self::build_opcode_map(method))
        } else {
            None
        };
        let reachability = if diagnose {
            Some(Self::build_reachability(method))
        } else {
            None
        };
        let in_edges = if diagnose {
            Some(Self::build_in_edges(method))
        } else {
            None
        };

        let mut blocks: Vec<_> = method.blocks.values().collect();
        blocks.sort_by_key(|block| block.id.0);
        for block in blocks {
            for operation in &block.operations {
                if matches!(operation.opcode, MachineOpcode::Load | MachineOpcode::Store) {
                    match Self::try_create_access(method, block.id, operation, addresses) {
                        Some(access) => {
                            if Self::is_promotion_blocked(method, operation) {
                                promotion_blocked_slots.insert(access.slot.clone());
                            }
                            accesses.insert(operation.id, access);
                        }
                        None => {
                            if let Some(indexed_object) =
                                Self::indexed_stack_object(method, operation, addresses)
                            {
                                indexed_objects.insert(indexed_object);
                                if let Some(indexed) =
                                    Self::describe_indexed_access(method, operation, indexed_object)
                                {
                                    indexed_accesses.push(indexed);
                                } else {
                                    indescribable.insert(indexed_object);
                                }
                            } else {
                                let is_stack = operation.memory_region == Some(MemoryRegion::Stack)
                                    || Self::has_stack_attribute(operation);
                                unknown_stack_access |= is_stack;
                                if is_stack && diagnose {
                                    Self::dump_unknown_access(
                                        method,
                                        block.id,
                                        operation,
                                        &inference,
                                        opcode_map.as_ref().unwrap(),
                                        reachability.as_ref().unwrap(),
                                        in_edges.as_ref().unwrap(),
                                    );
                                }
                            }
                        }
                    }
                }

                Self::mark_escapes(
                    method,
                    operation,
                    addresses,
                    &mut escaped_offsets,
                    &allocations,
                    callee_reads,
                    callee_extent,
                    &mut known_escapes,
                    &mut used_values,
                );
            }
        }

        let aggregate_pieces = Self::aggregate_copy_pieces(method, &accesses);
        let mut grouped: IndexMap<StackSlot, Vec<StackAccess>> = IndexMap::new();
        for access in accesses.values() {
            grouped
                .entry(access.slot.clone())
                .or_default()
                .push(access.clone());
        }
        let mut overlapping: IndexSet<StackSlot> = IndexSet::new();
        let slots: Vec<StackSlot> = grouped.keys().cloned().collect();
        for left in 0..slots.len() {
            for right in left + 1..slots.len() {
                if Self::overlaps(&slots[left], &slots[right]) {
                    overlapping.insert(slots[left].clone());
                    overlapping.insert(slots[right].clone());
                }
            }
        }

        let mut result: IndexMap<StackSlot, StackSlotInfo> = IndexMap::new();
        // 说不清下标的那次访问（没有下标输入的编号）没法验证：所在对象只能按保守区间。
        if indexed_extents.is_some() && !indescribable.is_empty() {
            let extents = indexed_extents.as_mut().unwrap();
            extents.conservative.extend(indescribable.iter().copied());
        }

        for conservative in &escaped_offsets {
            known_escapes.shift_remove(conservative);
        }

        let allocation_boundaries = Self::allocation_boundaries(method, addresses, &allocations);
        let escape_ranges = Self::build_escape_ranges(
            &escaped_offsets,
            &indexed_objects,
            indexed_extents.as_ref(),
            Some(&allocation_boundaries),
            Some(&known_escapes),
        );
        // 被调方碰到哪儿只说明它读写哪几格；交出去的那颗对象可能比这长——有读的格按精确区间提升，
        // 只写不读的格仍按不知道范围时的区间算逃逸。
        let unbounded_ranges = if known_escapes.is_empty() {
            escape_ranges.clone()
        } else {
            let union: IndexSet<i64> = escaped_offsets
                .iter()
                .copied()
                .chain(known_escapes.keys().copied())
                .collect();
            Self::build_escape_ranges(
                &union,
                &indexed_objects,
                indexed_extents.as_ref(),
                Some(&allocation_boundaries),
                None,
            )
        };
        let mut dominance: Option<DominanceInfo> = None;
        // 出参区（AAPCS64 NSAA）：本方法从不读。不仅保护「低于方法最低读」的只写槽，也按调用点实际 sp
        // 保护从 `[callSp + 0]` 起连续写出、且写与调用之间未被读回的出参区间。
        let has_calls = method.blocks.values().any(|block| {
            block.operations.iter().any(|operation| {
                matches!(
                    operation.opcode,
                    MachineOpcode::Call | MachineOpcode::TailCall
                )
            })
        });
        let lowest_read = grouped
            .iter()
            .filter(|(_, accesses)| {
                accesses
                    .iter()
                    .any(|access| access.kind == StackAccessKind::Load)
            })
            .map(|(slot, _)| slot.offset)
            .min()
            .unwrap_or(i64::MAX);
        let outgoing_call_ranges = if has_calls {
            Self::collect_contiguous_outgoing_argument_ranges(method, &accesses, addresses)
        } else {
            Vec::new()
        };
        for (slot, slot_accesses) in &grouped {
            // 逃逸地址 A 指向的对象大小未知，覆盖区间从 A 算到下一个逃逸地址之前。
            let escapes = escape_ranges
                .iter()
                .any(|range| slot.end() > range.0 && slot.offset < range.1)
                || !slot_accesses
                    .iter()
                    .any(|access| access.kind == StackAccessKind::Load)
                    && unbounded_ranges
                        .iter()
                        .any(|range| slot.end() > range.0 && slot.offset < range.1);
            let has_overlap = overlapping.contains(slot);
            let volatile_or_atomic = slot_accesses
                .iter()
                .any(|access| access.is_volatile_or_atomic);
            // 本方法内从未写过的槽：读到的值来自方法外部（入参区 / caller 的帧）。
            let read_only = !slot_accesses
                .iter()
                .any(|access| access.kind == StackAccessKind::Store);
            let hold_wide = wide_slot_hold_enabled() && slot.size >= 16;
            let write_covered =
                Self::has_dominating_write_for_every_read(method, slot_accesses, &mut dominance);
            let write_only = !slot_accesses
                .iter()
                .any(|access| access.kind == StackAccessKind::Load);
            let outgoing = has_calls
                && write_only
                && (slot.offset < lowest_read
                    || outgoing_call_ranges
                        .iter()
                        .any(|range| slot.end() > range.0 && slot.offset < range.1));
            let aggregate_piece = aggregate_pieces.contains(slot);
            let promotion_blocked = promotion_blocked_slots.contains(slot)
                || read_only
                || hold_wide
                || !write_covered
                || outgoing
                || aggregate_piece;
            let promotable = !unknown_stack_access
                && !escapes
                && !has_overlap
                && !volatile_or_atomic
                && !promotion_blocked;
            let reason: Option<String> = if unknown_stack_access {
                Some("存在无法归属到常量 SP 偏移的栈访问。".to_string())
            } else if escapes {
                Some("栈地址逃逸到非局部内存操作。".to_string())
            } else if has_overlap {
                Some("栈槽与另一不同范围的栈槽重叠。".to_string())
            } else if volatile_or_atomic {
                Some("volatile/atomic 访问不得提升。".to_string())
            } else if read_only {
                Some("本方法内从未写过该槽（入参区/外部值），提升会读到未定义变量。".to_string())
            } else if !write_covered {
                Some("存在读访问不被任何写支配（读的是进入方法时的内存值）。".to_string())
            } else if outgoing {
                Some("出参区（只写不读、在本方法最低的读之下）：被调方读的栈传实参。".to_string())
            } else if aggregate_piece {
                Some("结构体分段搬运里的一段：与相邻那段是同一颗值的字节。".to_string())
            } else if promotion_blocked {
                Some("带写回（pre/post-index）的访问提升会丢失 sp 更新。".to_string())
            } else {
                None
            };
            result.insert(
                slot.clone(),
                StackSlotInfo {
                    slot: slot.clone(),
                    accesses: Arc::from(slot_accesses.clone()),
                    has_overlap,
                    escapes,
                    is_promotable: promotable,
                    rejection_reason: reason,
                    is_aggregate_piece: aggregate_piece,
                },
            );
        }

        if let Some(trace_level) = trace_stackslot()
            && trace_level != "0"
        {
            eprintln!(
                "[stackslot] {}\tunknown={}\tslots={}\tpromotable={}\tescape={}\toverlap={}",
                method.method,
                unknown_stack_access,
                result.len(),
                result.values().filter(|info| info.is_promotable).count(),
                result.values().filter(|info| info.escapes).count(),
                result.values().filter(|info| info.has_overlap).count()
            );
            if (trace_level == "2" || trace_level == "3")
                && (!escaped_offsets.is_empty()
                    || !indexed_objects.is_empty()
                    || trace_level == "3")
            {
                let mut escaped_sorted: Vec<i64> = escaped_offsets.iter().copied().collect();
                escaped_sorted.sort();
                let mut merged_sorted: Vec<i64> =
                    inference.merged_offsets.iter().copied().collect();
                merged_sorted.sort();
                let mut indexed_sorted: Vec<i64> = indexed_objects.iter().copied().collect();
                indexed_sorted.sort();
                let indexed_text: Vec<String> = indexed_sorted
                    .iter()
                    .map(|value| match indexed_extents.as_ref() {
                        None => format!("{}:保守", value),
                        Some(extents) if extents.conservative.contains(value) => {
                            format!("{}:保守", value)
                        }
                        Some(extents) => {
                            let ranges: Vec<String> = extents
                                .proven
                                .get(value)
                                .map(|ranges| {
                                    ranges
                                        .iter()
                                        .map(|range| format!("{}..{}", range.0, range.1))
                                        .collect()
                                })
                                .unwrap_or_default();
                            format!("{}:[{}]", value, ranges.join(" "))
                        }
                    })
                    .collect();
                eprintln!(
                    "[sse] {}\tescOffsets=[{}]\tmerged=[{}]\tindexed=[{}]",
                    method.method,
                    escaped_sorted
                        .iter()
                        .map(|value| value.to_string())
                        .collect::<Vec<_>>()
                        .join(","),
                    merged_sorted
                        .iter()
                        .map(|value| value.to_string())
                        .collect::<Vec<_>>()
                        .join(","),
                    indexed_text.join(",")
                );
                let mut trace_slots: Vec<&StackSlotInfo> = result
                    .values()
                    .filter(|info| info.escapes || (trace_level == "3" && !info.is_promotable))
                    .collect();
                trace_slots.sort_by_key(|info| info.slot.offset);
                for info in trace_slots {
                    eprintln!(
                        "[sse] {}\tslot=[{},{})\tpromotable={}\treason={}",
                        method.method,
                        info.slot.offset,
                        info.slot.end(),
                        info.is_promotable,
                        info.rejection_reason.as_deref().unwrap_or("")
                    );
                }
            }
        }

        if diagnose {
            Self::dump_inference_summary(method, &inference);
        }

        StackSlotAnalysisResult::new(
            result,
            accesses,
            unknown_stack_access,
            indexed_accesses
                .into_iter()
                .filter(|access| {
                    indexed_extents
                        .as_ref()
                        .is_some_and(|extents| !extents.conservative.contains(&access.object))
                })
                .collect(),
            indexed_extents,
        )
    }

    /// 结构体被拆成几段搬：同一块里两次读（基址相同、位移首尾相接）读出的值原样写到另一处（基址相同、位移以同样间距首尾相接），
    /// 是 clang 展开的聚合体拷贝。落在栈上的那几段是同一颗值的字节，不是各自独立的溢出槽。
    /// 只看 LDR/STR 立即数寻址的位移与访问宽度，与类型、脚本、Unity 版本无关；成对、写回、寄存器变址、单 lane 的访存不算。
    fn aggregate_copy_pieces(
        method: &MachineMethod,
        accesses: &IndexMap<OperationId, StackAccess>,
    ) -> IndexSet<StackSlot> {
        #[derive(Clone, Copy)]
        struct Copy {
            source_offset: i64,
            destination_offset: i64,
            size: i32,
            load: OperationId,
            store: OperationId,
        }
        let mut pieces: IndexSet<StackSlot> = IndexSet::new();
        for block in method.blocks.values() {
            // 块内的值编号：同一块里读寄存器拿到的就是这块里最近一次写它的结果。
            let mut loads: IndexMap<ValueId, usize> = IndexMap::new();
            let mut copies: Vec<(String, String, Copy)> = Vec::new();
            for (index, operation) in block.operations.iter().enumerate() {
                if !Self::is_plain_immediate_access(operation) {
                    continue;
                }

                if operation.opcode == MachineOpcode::Load {
                    if operation.outputs.len() == 1 {
                        loads.insert(operation.outputs[0], index);
                    }
                    continue;
                }

                if operation.opcode != MachineOpcode::Store || operation.inputs.is_empty() {
                    continue;
                }
                let Some(load_index) = loads.get(&operation.inputs[0]) else {
                    continue;
                };
                let load = &block.operations[*load_index];
                let (
                    Some((source, source_offset, source_size)),
                    Some((destination, destination_offset, destination_size)),
                ) = (
                    Self::copy_endpoint(load, accesses),
                    Self::copy_endpoint(operation, accesses),
                )
                else {
                    continue;
                };
                if source_size != destination_size {
                    continue;
                }
                copies.push((
                    source,
                    destination,
                    Copy {
                        source_offset,
                        destination_offset,
                        size: source_size,
                        load: load.id,
                        store: operation.id,
                    },
                ));
            }

            for (first_source, first_destination, first) in &copies {
                for (second_source, second_destination, second) in &copies {
                    if first_source != second_source
                        || first_destination != second_destination
                        || second.source_offset != first.source_offset + first.size as i64
                        || second.destination_offset != first.destination_offset + first.size as i64
                    {
                        continue;
                    }

                    for id in [first.load, first.store, second.load, second.store] {
                        if let Some(access) = accesses.get(&id) {
                            pieces.insert(access.slot.clone());
                        }
                    }
                }
            }
        }

        pieces
    }

    fn is_plain_immediate_access(operation: &MachineOperation) -> bool {
        matches!(operation.opcode, MachineOpcode::Load | MachineOpcode::Store)
            && !Self::is_true(operation, "pair")
            && !Self::is_true(operation, "writeback")
            && !operation.attributes.contains_key("indexInput")
            && !operation.attributes.contains_key("vector-lane")
            && (operation.opcode != MachineOpcode::Store
                || Self::try_int(operation, &["valueInput"]).is_some_and(|value| value == 0))
    }

    /// 访存的「基址 + 位移 + 宽」：栈上按帧偏移（几个不同的 sp 派生值指的是同一帧），别处按地址值本身。
    fn copy_endpoint(
        operation: &MachineOperation,
        accesses: &IndexMap<OperationId, StackAccess>,
    ) -> Option<(String, i64, i32)> {
        if let Some(access) = accesses.get(&operation.id) {
            return Some((
                format!("stack:{}", access.slot.base),
                access.slot.offset,
                access.slot.size,
            ));
        }

        let address_index = Self::try_int(operation, &["addressInput"])?;
        if address_index < 0 || address_index as usize >= operation.inputs.len() {
            return None;
        }
        let size = Self::try_int(operation, &["size"])?;
        if size <= 0 {
            return None;
        }
        let displacement = Self::try_long(operation, &["displacement"])?;
        Some((
            format!("value:{}", operation.inputs[address_index as usize].0),
            displacement,
            size,
        ))
    }

    /// 每方法的 sp live-in 推断覆盖率（IL2CPP_TRACE_STACKSLOT=2）。定位传播链断点。
    fn dump_inference_summary(method: &MachineMethod, inference: &StackAddressInference) {
        let entry = method.entry_block;
        let entry_live: Vec<ValueId> = method
            .blocks
            .get(&entry)
            .map(|entry_block| Self::stack_pointer_live_ins(method, entry_block))
            .unwrap_or_default();
        let mut total = 0usize;
        let mut known = 0usize;
        let mut ambiguous_count = 0usize;
        for block in method.blocks.values() {
            for live_in in Self::stack_pointer_live_ins(method, block) {
                total += 1;
                if inference.addresses.contains_key(&live_in) {
                    known += 1;
                } else if inference.ambiguous.contains(&live_in) {
                    ambiguous_count += 1;
                }
            }
        }

        let entry_seeded = entry_live
            .iter()
            .filter(|id| inference.addresses.contains_key(*id))
            .count();
        eprintln!(
            "[ssi] {}\tentry={}\tentryLive={}\tentrySeeded={}\tliveInTotal={}\tliveInKnown={}\tliveInAmb={}",
            method.method,
            entry.0,
            entry_live.len(),
            entry_seeded,
            total,
            known,
            ambiguous_count
        );

        if known == total {
            return;
        }

        let state = |id: &ValueId| -> &'static str {
            if inference.addresses.contains_key(id) {
                "known"
            } else if inference.ambiguous.contains(id) {
                "amb"
            } else if inference.ever_known.contains(id) {
                "ever"
            } else {
                "none"
            }
        };
        let out_state = |id: &BlockId| -> &'static str {
            match inference.block_out.get(id) {
                None => "?",
                Some(None) => "null",
                Some(Some(_)) => "known",
            }
        };

        let mut detailed_preds: IndexMap<BlockId, Vec<String>> = IndexMap::new();
        for candidate in method.blocks.values() {
            for edge in &candidate.successors {
                if let Some(target) = edge.target {
                    detailed_preds.entry(target).or_default().push(format!(
                        "{}:{}(out={})",
                        candidate.id.0,
                        edge_kind_name(edge.kind),
                        out_state(&candidate.id)
                    ));
                }
            }
        }

        let mut ordered_blocks: Vec<_> = method.blocks.values().collect();
        ordered_blocks.sort_by_key(|block| block.id.0);
        for block in ordered_blocks {
            let live_ins = Self::stack_pointer_live_ins(method, block);
            let mut writes: Vec<(OperationId, ValueId)> = Vec::new();
            for operation in &block.operations {
                for output in operation.outputs.iter() {
                    if let Some(value) = method.values.get(output)
                        && Self::is_stack_pointer(value.register.as_deref())
                    {
                        writes.push((operation.id, *output));
                    }
                }
            }

            eprintln!(
                "[ssl] {}\tblock={}\tstart=0x{:x}\tspIn=[{}]\tspOut=[{}]\tout={}\tin={}",
                method.method,
                block.id.0,
                block.start_address,
                live_ins
                    .iter()
                    .map(|id| format!("{}:{}", id.0, state(id)))
                    .collect::<Vec<_>>()
                    .join(","),
                writes
                    .iter()
                    .map(|(operation, value)| format!(
                        "{}->{}:{}",
                        operation.0,
                        value.0,
                        state(value)
                    ))
                    .collect::<Vec<_>>()
                    .join(","),
                out_state(&block.id),
                detailed_preds
                    .get(&block.id)
                    .map(|list| list.join(","))
                    .unwrap_or_default()
            );
        }
    }

    /// 每个读都必须被某次写支配（definite assignment 的对应物）。
    fn has_dominating_write_for_every_read(
        method: &MachineMethod,
        slot_accesses: &[StackAccess],
        dominance: &mut Option<DominanceInfo>,
    ) -> bool {
        let has_read = slot_accesses
            .iter()
            .any(|access| access.kind == StackAccessKind::Load);
        if !has_read {
            // 只写不读的槽：提升无害（写进变量没人读）。
            return true;
        }

        let writes: Vec<&StackAccess> = slot_accesses
            .iter()
            .filter(|access| access.kind == StackAccessKind::Store)
            .collect();
        if writes.is_empty() {
            return false;
        }

        // 按每块内指令顺序建表，避免克隆/拆尾后 Operation.Id 与真实块内执行次序不一致。
        let mut op_order_by_block: IndexMap<BlockId, IndexMap<OperationId, i32>> = IndexMap::new();
        for block in method.blocks.values() {
            let mut map: IndexMap<OperationId, i32> = IndexMap::new();
            for (i, operation) in block.operations.iter().enumerate() {
                map.insert(operation.id, i as i32);
            }
            op_order_by_block.insert(block.id, map);
        }
        let order_of = |block_id: BlockId, op_id: OperationId| -> i32 {
            op_order_by_block
                .get(&block_id)
                .and_then(|map| map.get(&op_id).copied())
                .unwrap_or(op_id.0)
        };

        let mut cfg: Option<ControlFlowGraph> = None;
        for read in slot_accesses
            .iter()
            .filter(|access| access.kind == StackAccessKind::Load)
        {
            let read_order = order_of(read.block, read.operation);
            let mut covered = false;
            for write in &writes {
                if write.block == read.block {
                    if order_of(write.block, write.operation) < read_order {
                        covered = true;
                        break;
                    }
                    continue;
                }

                if dominance.is_none() {
                    *dominance = Some(DominanceAnalysis::compute(
                        cfg.clone()
                            .unwrap_or_else(|| ControlFlowGraph::from_machine(method)),
                    ));
                }
                if dominance
                    .as_ref()
                    .unwrap()
                    .dominates(write.block, read.block)
                {
                    covered = true;
                    break;
                }
            }

            if covered {
                continue;
            }

            // 严格定值分析：若所有到达 read.Block 的路径都必然先经过至少一次写，则安全；
            // 若存在一条不经任何写即可从入口到达 read 的路径，禁止提升。
            if cfg.is_none() {
                cfg = Some(ControlFlowGraph::from_machine(method));
            }
            let write_refs: Vec<StackAccess> =
                writes.iter().map(|write| (*write).clone()).collect();
            if !Self::can_reach_without_write(
                cfg.as_ref().unwrap(),
                method.entry_block,
                read.block,
                read_order,
                &write_refs,
                &order_of,
            ) {
                continue;
            }

            return false;
        }

        true
    }

    /// 判断是否存在一条从 `entry` 出发、中途未经过对本槽的写而直达 `target_block` 读点的路径。
    fn can_reach_without_write(
        graph: &ControlFlowGraph,
        entry: BlockId,
        target_block: BlockId,
        target_read_order: i32,
        writes: &[StackAccess],
        order_of: &dyn Fn(BlockId, OperationId) -> i32,
    ) -> bool {
        let mut write_blocks: IndexSet<BlockId> = IndexSet::new();
        let mut target_has_write_before_read = false;
        for write in writes {
            if write.block == target_block {
                if order_of(write.block, write.operation) < target_read_order {
                    target_has_write_before_read = true;
                }
            } else {
                write_blocks.insert(write.block);
            }
        }

        if target_has_write_before_read {
            return false;
        }

        if entry == target_block {
            return true;
        }

        if write_blocks.contains(&entry) {
            return false;
        }

        let mut visited: IndexSet<BlockId> = IndexSet::from([entry]);
        let mut work: Vec<BlockId> = vec![entry];
        while let Some(current) = work.pop() {
            for successor in graph.successors_of(current) {
                if *successor == target_block {
                    return true;
                }

                if write_blocks.contains(successor) {
                    continue;
                }

                if visited.insert(*successor) {
                    work.push(*successor);
                }
            }
        }

        false
    }

    /// 收集每个调用点前从当前 `callSp` 起连续写出（写后至调用间未被读回）的出参区字节区间。
    fn collect_contiguous_outgoing_argument_ranges(
        method: &MachineMethod,
        accesses: &IndexMap<OperationId, StackAccess>,
        addresses: &IndexMap<ValueId, StackAddress>,
    ) -> Vec<(i64, i64)> {
        let mut ranges: Vec<(i64, i64)> = Vec::new();
        for block in method.blocks.values() {
            let mut current_sp: Option<i64> = None;
            let mut pending_stores: Vec<(i64, i64)> = Vec::new();
            for op in &block.operations {
                for output in op.outputs.iter() {
                    if let Some(val) = method.values.get(output)
                        && val.register.as_deref().is_some_and(|register| {
                            register.eq_ignore_ascii_case("sp")
                                || register.eq_ignore_ascii_case("wsp")
                        })
                        && let Some(sp_addr) = addresses.get(output)
                    {
                        current_sp = Some(sp_addr.offset);
                    }
                }

                if let Some(access) = accesses.get(&op.id) {
                    if access.kind == StackAccessKind::Store {
                        pending_stores.push((access.slot.offset, access.slot.end()));
                    } else {
                        // 被本方法读回的区间不再是本次调用前「只写待传」的出参写。
                        pending_stores
                            .retain(|s| !(s.0 < access.slot.end() && access.slot.offset < s.1));
                    }
                }

                if matches!(op.opcode, MachineOpcode::Call | MachineOpcode::TailCall) {
                    let mut call_sp = current_sp;
                    if call_sp.is_none() && !pending_stores.is_empty() {
                        call_sp =
                            Some(pending_stores.iter().map(|s| s.0).min().unwrap_or(i64::MAX));
                    }

                    if let Some(base_sp) = call_sp
                        && !pending_stores.is_empty()
                    {
                        let mut ordered: Vec<(i64, i64)> = pending_stores
                            .iter()
                            .copied()
                            .filter(|s| s.0 >= base_sp)
                            .collect();
                        ordered.sort_by_key(|s| s.0);
                        let mut cursor = base_sp;
                        for (s_start, s_end) in ordered {
                            // 允许最多 8 字节对齐填充间隙（例如 16B 对齐结构体前空 8B）。
                            if s_start <= cursor + 8 {
                                if s_end > cursor {
                                    cursor = s_end;
                                }
                            } else {
                                break;
                            }
                        }

                        if cursor > base_sp {
                            ranges.push((base_sp, cursor));
                        }
                    }

                    pending_stores.clear();
                }
            }
        }

        ranges
    }

    /// 逃逸地址 A 的覆盖区间：从 A 起一直算到下一个逃逸地址（那是另一颗对象）之前，再以 512B 封顶（注释原文如此；实现不设硬上限，见下）。
    fn build_escape_ranges(
        escaped_offsets: &IndexSet<i64>,
        indexed_objects: &IndexSet<i64>,
        indexed_extents: Option<&IndexedStackExtents>,
        allocation_ends: Option<&IndexSet<i64>>,
        known_escapes: Option<&IndexMap<i64, i64>>,
    ) -> Vec<(i64, i64)> {
        let mut ranges: Vec<(i64, i64)> = Vec::new();
        if let Some(known) = known_escapes {
            for (start, extent) in known {
                if *extent > 0 {
                    ranges.push((*start, start + extent));
                }
            }
        }

        let mut open: IndexSet<i64> = escaped_offsets.clone();
        for indexed in indexed_objects {
            match indexed_extents {
                None => {
                    open.insert(*indexed);
                }
                Some(extents) if extents.conservative.contains(indexed) => {
                    open.insert(*indexed);
                }
                Some(extents) => {
                    if let Some(proven) = extents.proven.get(indexed) {
                        ranges.extend(proven.iter().copied());
                    }
                }
            }
        }

        // knownEscapes 与已证有界的 indexedObjects 均可能是父结构体内部的子字段/定长数组，
        // 绝不可用它们截断外层父结构体的开放逃逸区间！仅开放逃逸起点与动态栈分配边界可作分段边界，且不设 4096B 硬上限。
        let mut boundaries: Vec<i64> = open
            .iter()
            .copied()
            .chain(allocation_ends.iter().flat_map(|ends| ends.iter().copied()))
            .collect();
        boundaries.sort();
        boundaries.dedup();
        for start in &open {
            let end = boundaries
                .iter()
                .copied()
                .find(|value| value > start)
                .unwrap_or(i64::MAX);
            ranges.push((*start, end));
        }

        ranges
    }

    /// unknown 访存的成因明细（IL2CPP_TRACE_STACKSLOT=2）。用于统计推断链断在哪里。
    fn dump_unknown_access(
        method: &MachineMethod,
        block: BlockId,
        operation: &MachineOperation,
        inference: &StackAddressInference,
        opcodes: &IndexMap<OperationId, MachineOpcode>,
        reachable: &IndexSet<BlockId>,
        in_edges: &IndexMap<BlockId, String>,
    ) {
        let address_index =
            Self::try_int(operation, &["addressInput", "address.input"]).unwrap_or(0);
        let has_value = address_index >= 0 && (address_index as usize) < operation.inputs.len();
        let mut value_text = "none".to_string();
        let mut kind = "none".to_string();
        let mut register = "-".to_string();
        let mut constant = "-".to_string();
        let mut definition = "-".to_string();
        let mut in_addresses = false;
        let mut was_ambiguous = false;
        let mut ever_known = false;
        if has_value {
            let value_id = operation.inputs[address_index as usize];
            value_text = value_id.to_string();
            in_addresses = inference.addresses.contains_key(&value_id);
            was_ambiguous = inference.ambiguous.contains(&value_id);
            ever_known = inference.ever_known.contains(&value_id);
            if let Some(value) = method.values.get(&value_id) {
                kind = format!("{:?}", value.kind);
                register = value.register.as_deref().unwrap_or("-").to_string();
                constant = value
                    .constant
                    .map(|bits| format!("{:x}", bits))
                    .unwrap_or_else(|| "-".to_string());
                if let Some(definition_id) = value.definition
                    && let Some(opcode) = opcodes.get(&definition_id)
                {
                    definition = format!("{:?}", opcode);
                }
            }
        }

        eprintln!(
            "[ssu] {}\tblock={}\t{:?}{}\tregion={:?}\tstackAttr={}\taddrIdx={}\tinput={}\tkind={}\treg={}\tconst={}\tdef={}\tsize={}\tinAddr={}\tamb={}\tever={}\tnInputs={}\treach={}\tin={}",
            method.method,
            block,
            operation.opcode,
            Self::try_attribute(operation, "mnemonic")
                .map(|mnemonic| format!("/{}", mnemonic))
                .unwrap_or_default(),
            operation.memory_region,
            Self::has_stack_attribute(operation),
            address_index,
            value_text,
            kind,
            register,
            constant,
            definition,
            Self::access_size(method, operation, address_index),
            in_addresses,
            was_ambiguous,
            ever_known,
            operation.inputs.len(),
            if reachable.contains(&block) { "Y" } else { "N" },
            in_edges.get(&block).map(|s| s.as_str()).unwrap_or("-")
        );
    }

    fn build_reachability(method: &MachineMethod) -> IndexSet<BlockId> {
        let mut reachable: IndexSet<BlockId> = IndexSet::new();
        let mut work: Vec<BlockId> = Vec::new();
        if method.blocks.contains_key(&method.entry_block) {
            reachable.insert(method.entry_block);
            work.push(method.entry_block);
        }

        while let Some(id) = work.pop() {
            let Some(block) = method.blocks.get(&id) else {
                continue;
            };

            for edge in &block.successors {
                if let Some(target) = edge.target
                    && reachable.insert(target)
                {
                    work.push(target);
                }
            }
        }

        reachable
    }

    fn build_in_edges(method: &MachineMethod) -> IndexMap<BlockId, String> {
        let mut result: IndexMap<BlockId, Vec<String>> = IndexMap::new();
        for block in method.blocks.values() {
            for edge in &block.successors {
                let Some(target) = edge.target else {
                    continue;
                };

                let list = result.entry(target).or_default();
                if list.len() < 8 {
                    list.push(format!("{}:{}", block.id.0, edge_kind_name(edge.kind)));
                }
            }
        }

        result
            .into_iter()
            .map(|(key, value)| (key, value.join(",")))
            .collect()
    }

    fn build_opcode_map(method: &MachineMethod) -> IndexMap<OperationId, MachineOpcode> {
        let mut result: IndexMap<OperationId, MachineOpcode> = IndexMap::new();
        for block in method.blocks.values() {
            for operation in &block.operations {
                result.insert(operation.id, operation.opcode);
            }
        }

        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use khymics_core::evidence::EvidenceSet;
    use khymics_core::ir::{MachineBasicBlock, MachineValue, MachineValueKind};
    use khymics_core::model::{MethodKey, TargetAbi, TypeKey};

    fn attrs(pairs: &[(&str, &str)]) -> IndexMap<Arc<str>, Arc<str>> {
        pairs
            .iter()
            .map(|(key, value)| (Arc::from(*key), Arc::from(*value)))
            .collect()
    }

    fn value(id: i32, kind: MachineValueKind, register: Option<&str>) -> MachineValue {
        let mut value = MachineValue::new(ValueId(id), 64, kind);
        value.register = register.map(Arc::from);
        value
    }

    #[test]
    fn store_then_load_same_slot_is_promotable() {
        // v0 = sp (entry live-in); v1 = scrutinee value; v2 = loaded result.
        // op10: str v1, [v0]      (addressInput=1, displacement=0, size=8)
        // op11: ldr v2, [v0]      (addressInput=0, displacement=0, size=8)
        let mut method = MachineMethod::new(
            MethodKey::new(TypeKey::new("Asm", "Ns", "T"), "M"),
            0x1000,
            TargetAbi::aapcs64(),
        );
        method.add_value(value(0, MachineValueKind::RegisterInput, Some("sp")));
        method.add_value(value(1, MachineValueKind::RegisterInput, Some("x1")));
        method.add_value(value(2, MachineValueKind::OperationResult, Some("x0")));

        let mut block = MachineBasicBlock::new(BlockId(0), 0x1000);
        block.add(MachineOperation::new(
            OperationId(10),
            0x1000,
            4,
            "str",
            MachineOpcode::Store,
            vec![ValueId(1), ValueId(0)],
            Vec::<ValueId>::new(),
            None,
            None,
            Some(MemoryRegion::Stack),
            attrs(&[
                ("addressInput", "1"),
                ("valueInput", "0"),
                ("displacement", "0"),
                ("size", "8"),
            ]),
            EvidenceSet::empty(),
        ));
        block.add(MachineOperation::new(
            OperationId(11),
            0x1004,
            4,
            "ldr",
            MachineOpcode::Load,
            vec![ValueId(0)],
            vec![ValueId(2)],
            None,
            None,
            Some(MemoryRegion::Stack),
            attrs(&[("addressInput", "0"), ("displacement", "0"), ("size", "8")]),
            EvidenceSet::empty(),
        ));
        method.add_block(block);

        let result = StackSlotAnalyzer::analyze(&method);
        assert!(
            !result.has_unknown_stack_access,
            "slots: {:?}",
            result.slots.keys().collect::<Vec<_>>()
        );
        assert_eq!(result.slots.len(), 1);
        let slot = StackSlot::new("sp", 0, 8);
        assert!(result.promotable_slots.contains(&slot));
        assert_eq!(
            StackSlotAnalysisResult::variable_name(&slot),
            "stack:sp:0:8"
        );
        assert_eq!(format!("{}", slot), "[sp+0, 8]");

        let mem2reg = Mem2RegPromoter::plan(&result);
        assert!(mem2reg.is_promoted(OperationId(10)));
        assert!(mem2reg.is_promoted(OperationId(11)));
        assert_eq!(
            mem2reg.promoted_operations[&OperationId(10)].as_ref(),
            "stack:sp:0:8"
        );
    }
}
