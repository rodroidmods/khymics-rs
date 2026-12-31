//! Port of `Khymics.Decompiler/Analysis/StackSlotInference.cs`
//! (partial `StackSlotAnalyzer` helpers).

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    BlockId, ControlFlowEdge, ControlFlowEdgeKind, MachineBasicBlock, MachineMethod, MachineOpcode,
    MachineOperation, MachineValue, MachineValueKind, ValueId,
};
use khymics_core::model::safe_numerics;

use super::pointer_extent::PointerExtent;
use super::register_operand_modifier::RegisterOperandModifier;
use super::stack_slot_analysis::{StackAccess, StackAccessKind, StackSlot, StackSlotAnalyzer};

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct StackAddress {
    pub(crate) base: Arc<str>,
    pub(crate) offset: i64,
}

impl StackAddress {
    pub(crate) fn new(base: impl Into<Arc<str>>, offset: i64) -> Self {
        Self {
            base: base.into(),
            offset,
        }
    }
}

/// 推断结果：可用地址、被合流判为歧义的地址、曾经推断出过地址的值、块级 sp 出口（诊断用），
/// 经寄存器跨块合流后跟不住的栈偏移（按逃逸算），以及寄存器合流不自洽（整方法不提升）。
#[derive(Clone, Debug)]
pub(crate) struct StackAddressInference {
    pub(crate) addresses: IndexMap<ValueId, StackAddress>,
    pub(crate) ambiguous: IndexSet<ValueId>,
    pub(crate) ever_known: IndexSet<ValueId>,
    pub(crate) block_out: IndexMap<BlockId, Option<StackAddress>>,
    pub(crate) merged_offsets: IndexSet<i64>,
    pub(crate) unresolved: bool,
}

/// 块内寄存器流：寄存器在块里写之前被读到的 live-in 值、块尾最后一次写出的值、块里写过它的全部值（异常边用）。
#[derive(Clone, Debug, Default)]
pub(crate) struct BlockRegisters {
    pub(crate) live_ins: IndexMap<Arc<str>, ValueId>,
    pub(crate) last_writes: IndexMap<Arc<str>, ValueId>,
    pub(crate) writes: IndexMap<Arc<str>, Vec<ValueId>>,
}

/// 块边界上一个寄存器里的栈地址：恰好是 `exact`，或可能是 `candidates` 中任一个（也可能不是栈地址）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RegisterAddress {
    pub(crate) exact: Option<StackAddress>,
    pub(crate) candidates: IndexSet<StackAddress>,
}

impl RegisterAddress {
    pub(crate) fn none() -> Self {
        Self {
            exact: None,
            candidates: IndexSet::new(),
        }
    }

    pub(crate) fn of(address: StackAddress) -> Self {
        Self {
            exact: Some(address.clone()),
            candidates: IndexSet::from([address]),
        }
    }

    pub(crate) fn join(&self, other: &RegisterAddress) -> RegisterAddress {
        if let Some(left) = &self.exact
            && other.exact.as_ref() == Some(left)
        {
            return self.clone();
        }
        RegisterAddress {
            exact: None,
            candidates: self
                .candidates
                .iter()
                .cloned()
                .chain(other.candidates.iter().cloned())
                .collect(),
        }
    }
}

pub(crate) fn edge_kind_name(kind: ControlFlowEdgeKind) -> &'static str {
    match kind {
        ControlFlowEdgeKind::FallThrough => "FallThrough",
        ControlFlowEdgeKind::True => "True",
        ControlFlowEdgeKind::False => "False",
        ControlFlowEdgeKind::Direct => "Direct",
        ControlFlowEdgeKind::Indirect => "Indirect",
        ControlFlowEdgeKind::Exception => "Exception",
    }
}

fn trace_level() -> Option<String> {
    crate::cached_env!("IL2CPP_TRACE_STACKSLOT")
        .filter(|value| !value.is_empty())
        .map(str::to_string)
}

impl StackSlotAnalyzer {
    pub(crate) fn infer_stack_addresses(
        method: &MachineMethod,
        callee_reads: Option<&dyn Fn(u64, &str) -> bool>,
    ) -> StackAddressInference {
        let registers = Self::build_block_registers(method);
        let mut result: IndexMap<ValueId, StackAddress> = IndexMap::new();
        let mut ever_known: IndexSet<ValueId> = IndexSet::new();
        // 只有入口块的 live-in sp 才是调用约定里的入口栈指针。lifting 每个块都会
        // 重新读一遍寄存器，后继块里那个 RegisterInput 其实已经是「减过帧」的 sp。
        // 若一律标成偏移 0，入口里 str [sp,#12] 和后面 ldr [sp,#12] 会变成两个槽，
        // 跨 call 溢出的 float / 小值类型就接不回去。
        Self::seed_entry_stack_pointer(method, &mut result, &mut ever_known);

        let operations: Vec<&MachineOperation> = method
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
            .collect();
        let constants = Self::collect_known_constants(method);
        let mut ambiguous: IndexSet<ValueId> = IndexSet::new();
        // 块级 sp 出口：null 表示未知（或冲突）。传播按块继承——中间块不读 sp 时
        // 出口 sp 就是入口 sp，不因「没有可挂靠的 live-in 值」而断链。
        let mut block_out: IndexMap<BlockId, Option<StackAddress>> = IndexMap::new();
        let ordinary_preds = Self::build_ordinary_predecessors(method);
        let sp_writers = Self::build_sp_writers(method);
        let limit = operations.len() + 2 * method.blocks.len() + 8;
        let mut assigned_live_ins: IndexSet<ValueId> = IndexSet::new();
        let mut changed = true;
        let mut iteration = 0usize;
        while changed && iteration <= limit {
            changed = false;
            changed |= Self::infer_operation_addresses(
                method,
                &operations,
                &mut result,
                &mut ever_known,
                &constants,
            );
            changed |= Self::propagate_stack_pointer_across_blocks(
                method,
                &mut result,
                &mut block_out,
                &ordinary_preds,
                &sp_writers,
                &mut ever_known,
                &mut ambiguous,
            );
            let entries =
                Self::register_addresses_at_entry(method, &registers, &ordinary_preds, &result);
            for (block, flow) in &registers {
                for (register, live_in) in &flow.live_ins {
                    if let Some(entry) = entries.get(&(*block, register.clone()))
                        && let Some(address) = &entry.exact
                        && !result.contains_key(live_in)
                    {
                        result.insert(*live_in, address.clone());
                        assigned_live_ins.insert(*live_in);
                        ever_known.insert(*live_in);
                        changed = true;
                    }
                }
            }
            iteration += 1;
        }

        for id in ambiguous.clone() {
            result.shift_remove(&id);
        }

        // 收敛后按最终地址再合流一次：没给地址的 live-in，它可能指向的那些栈偏移经这个跟不住的值被访问，全按逃逸算。
        // 地址只增不改，给过地址的 live-in 应当仍被所有前驱一致地给出；不然从它派生的值都不可信，整方法不提升。
        let final_entries =
            Self::register_addresses_at_entry(method, &registers, &ordinary_preds, &result);
        let mut unresolved = false;
        let mut merged: IndexSet<i64> = IndexSet::new();
        for (block, flow) in &registers {
            for (register, live_in) in &flow.live_ins {
                let Some(entry) = final_entries.get(&(*block, register.clone())) else {
                    continue;
                };

                if assigned_live_ins.contains(live_in) {
                    unresolved |= entry.exact.as_ref() != result.get(live_in);
                } else if !result.contains_key(live_in)
                    && !Self::only_ignored_call_inputs(
                        method,
                        &method.blocks[block],
                        *live_in,
                        callee_reads,
                    )
                {
                    merged.extend(entry.candidates.iter().map(|candidate| candidate.offset));
                    if !entry.candidates.is_empty() && trace_level().as_deref() == Some("3") {
                        let uses: Vec<String> = method.blocks[block]
                            .operations
                            .iter()
                            .filter(|operation| operation.inputs.contains(live_in))
                            .map(|operation| {
                                let index = operation
                                    .inputs
                                    .iter()
                                    .position(|input| input == live_in)
                                    .unwrap_or(0);
                                format!(
                                    "{}:{:?}/{}@{}",
                                    operation.id,
                                    operation.opcode,
                                    Self::try_attribute(operation, "mnemonic").unwrap_or(""),
                                    index
                                )
                            })
                            .collect();
                        let candidates: Vec<String> = entry
                            .candidates
                            .iter()
                            .map(|candidate| candidate.offset.to_string())
                            .collect();
                        eprintln!(
                            "[ssm] {}\tblock={}\t{}\tcandidates=[{}]\tuses=[{}]",
                            method.method,
                            block,
                            register,
                            candidates.join(","),
                            uses.join(" ")
                        );
                    }
                }
            }
        }

        StackAddressInference {
            addresses: result,
            ambiguous,
            ever_known,
            block_out,
            merged_offsets: merged,
            unresolved,
        }
    }

    /// 提升按块读寄存器（`BeginBlock` 清空寄存器表），同一块里一个寄存器至多一个 live-in 值。sp 另有一套块级传播，不在这里。
    pub(crate) fn build_block_registers(
        method: &MachineMethod,
    ) -> IndexMap<BlockId, BlockRegisters> {
        let mut result: IndexMap<BlockId, BlockRegisters> = IndexMap::new();
        for block in method.blocks.values() {
            let mut flow = BlockRegisters::default();
            for operation in &block.operations {
                for input in operation.inputs.iter() {
                    if let Some(value) = method.values.get(input)
                        && value.kind == MachineValueKind::RegisterInput
                        && let Some(register) = value
                            .register
                            .as_ref()
                            .filter(|register| !register.is_empty())
                        && !Self::is_stack_pointer(Some(register))
                    {
                        flow.live_ins.entry(register.clone()).or_insert(*input);
                    }
                }

                for output in operation.outputs.iter() {
                    if let Some(value) = method.values.get(output)
                        && let Some(register) = value
                            .register
                            .as_ref()
                            .filter(|register| !register.is_empty())
                        && !Self::is_stack_pointer(Some(register))
                    {
                        flow.last_writes.insert(register.clone(), *output);
                        flow.writes
                            .entry(register.clone())
                            .or_default()
                            .push(*output);
                    }
                }
            }

            result.insert(block.id, flow);
        }

        result
    }

    /// 非 sp 寄存器里的栈地址跨块。只跟踪确实装过栈地址的寄存器；入口块的寄存器是调用方的值，不是本帧的地址。
    pub(crate) fn register_addresses_at_entry(
        method: &MachineMethod,
        registers: &IndexMap<BlockId, BlockRegisters>,
        ordinary_preds: &IndexMap<BlockId, Vec<(BlockId, ControlFlowEdgeKind)>>,
        addresses: &IndexMap<ValueId, StackAddress>,
    ) -> IndexMap<(BlockId, Arc<str>), RegisterAddress> {
        let tracked: IndexSet<Arc<str>> = registers
            .values()
            .flat_map(|flow| {
                flow.writes
                    .iter()
                    .filter(|(_, writes)| writes.iter().any(|write| addresses.contains_key(write)))
                    .map(|(register, _)| register.clone())
                    .chain(
                        flow.live_ins
                            .iter()
                            .filter(|(_, live_in)| addresses.contains_key(*live_in))
                            .map(|(register, _)| register.clone()),
                    )
            })
            .collect();
        let mut entries: IndexMap<(BlockId, Arc<str>), RegisterAddress> = IndexMap::new();
        if tracked.is_empty() {
            return entries;
        }

        let mut blocks: Vec<BlockId> = method.blocks.keys().copied().collect();
        blocks.sort_by_key(|id| id.0);
        let mut changed = true;
        let max_rounds = std::cmp::max(64, blocks.len() * 4);
        let mut rounds = 0usize;
        while changed && {
            rounds += 1;
            rounds <= max_rounds
        } {
            // NOTE(port): C# calls DecompilerCancellation.ThrowIfCancellationRequested()
            // (ambient AsyncLocal) here; the Rust port threads CancellationToken
            // explicitly (§5.3), so the check is wired when the pipeline supplies one.
            changed = false;
            for block in &blocks {
                for register in &tracked {
                    let mut joined: Option<RegisterAddress> = if *block == method.entry_block {
                        Some(RegisterAddress::none())
                    } else {
                        None
                    };
                    if let Some(preds) = ordinary_preds.get(block) {
                        for (source, kind) in preds {
                            if registers.contains_key(source)
                                && let Some(outgoing) = Self::register_outgoing(
                                    registers, &entries, *source, register, *kind, addresses,
                                )
                            {
                                joined = Some(match joined {
                                    None => outgoing,
                                    Some(current) => current.join(&outgoing),
                                });
                            }
                        }
                    }

                    if let Some(joined) = joined
                        && entries.get(&(*block, register.clone())) != Some(&joined)
                    {
                        entries.insert((*block, register.clone()), joined);
                        changed = true;
                    }
                }
            }
        }

        entries
    }

    fn register_outgoing(
        registers: &IndexMap<BlockId, BlockRegisters>,
        entries: &IndexMap<(BlockId, Arc<str>), RegisterAddress>,
        source: BlockId,
        register: &Arc<str>,
        kind: ControlFlowEdgeKind,
        addresses: &IndexMap<ValueId, StackAddress>,
    ) -> Option<RegisterAddress> {
        let flow = &registers[&source];
        let mut incoming = entries.get(&(source, register.clone())).cloned();
        let value_of = |value: ValueId| -> RegisterAddress {
            match addresses.get(&value) {
                Some(address) => RegisterAddress::of(address.clone()),
                None => RegisterAddress::none(),
            }
        };
        if kind == ControlFlowEdgeKind::Exception {
            if let Some(writes) = flow.writes.get(register) {
                for write in writes {
                    let joined = value_of(*write);
                    incoming = Some(match incoming {
                        None => joined,
                        Some(current) => current.join(&joined),
                    });
                }
            }

            return incoming;
        }

        match flow.last_writes.get(register) {
            Some(last) => Some(value_of(*last)),
            None => incoming,
        }
    }

    pub(crate) fn build_ordinary_predecessors(
        method: &MachineMethod,
    ) -> IndexMap<BlockId, Vec<(BlockId, ControlFlowEdgeKind)>> {
        let mut result: IndexMap<BlockId, Vec<(BlockId, ControlFlowEdgeKind)>> = IndexMap::new();
        for block in method.blocks.values() {
            for edge in &block.successors {
                if !Self::is_ordinary_successor(edge) {
                    continue;
                }
                if let Some(target) = edge
                    .target
                    .filter(|target| method.blocks.contains_key(target))
                {
                    let entry = result.entry(target).or_default();
                    entry.push((block.id, edge.kind));
                }
            }
        }

        result
    }

    /// 块级「是否写 sp」。异常边只在源块不写 sp 时才能把块尾 sp 当异常点 sp 用。
    pub(crate) fn build_sp_writers(method: &MachineMethod) -> IndexMap<BlockId, bool> {
        let mut result: IndexMap<BlockId, bool> = IndexMap::new();
        for block in method.blocks.values() {
            let mut writes = false;
            for operation in &block.operations {
                for output in operation.outputs.iter() {
                    if let Some(value) = method.values.get(output)
                        && Self::is_stack_pointer(value.register.as_deref())
                    {
                        writes = true;
                    }
                }
            }

            result.insert(block.id, writes);
        }

        result
    }

    pub(crate) fn seed_entry_stack_pointer(
        method: &MachineMethod,
        addresses: &mut IndexMap<ValueId, StackAddress>,
        ever_known: &mut IndexSet<ValueId>,
    ) {
        let Some(entry) = method.blocks.get(&method.entry_block) else {
            return;
        };

        for id in Self::stack_pointer_live_ins(method, entry) {
            if !addresses.contains_key(&id) {
                addresses.insert(id, StackAddress::new("sp", 0));
                ever_known.insert(id);
            }
        }
    }

    /// 收集方法内常量值及其纯常量合成链（如 `movz/movk/add/orr` 构造的 >4095 大栈帧偏移）。
    pub(crate) fn collect_known_constants(method: &MachineMethod) -> IndexMap<ValueId, u64> {
        let mut constants: IndexMap<ValueId, u64> = IndexMap::new();
        for (id, val) in &method.values {
            if let Some(raw) = val.constant {
                constants.insert(*id, raw);
            }
        }

        for block in method.blocks.values() {
            for op in &block.operations {
                if op.outputs.len() != 1 || constants.contains_key(&op.outputs[0]) {
                    continue;
                }

                if RegisterOperandModifier::has_machine(op) {
                    continue;
                }

                let mnemonic_owned;
                let mnemonic: &str = match Self::try_attribute(op, "mnemonic") {
                    Some(text) => text,
                    None => {
                        mnemonic_owned = op.mnemonic.clone();
                        &mnemonic_owned
                    }
                };
                let invert_rhs = Self::is_true(op, "invert-rhs");
                let constant =
                    |id: ValueId, constants: &IndexMap<ValueId, u64>| constants.get(&id).copied();
                let evaluated: Option<u64> = match op.opcode {
                    MachineOpcode::Copy if op.inputs.len() == 1 => {
                        constant(op.inputs[0], &constants)
                    }
                    MachineOpcode::Add if op.inputs.len() == 2 && !invert_rhs => {
                        match (
                            constant(op.inputs[0], &constants),
                            constant(op.inputs[1], &constants),
                        ) {
                            (Some(a), Some(b)) => Some(a.wrapping_add(b)),
                            _ => None,
                        }
                    }
                    MachineOpcode::Subtract if op.inputs.len() == 2 && !invert_rhs => {
                        if mnemonic.eq_ignore_ascii_case("mneg") {
                            match (
                                constant(op.inputs[0], &constants),
                                constant(op.inputs[1], &constants),
                            ) {
                                (Some(a), Some(b)) => {
                                    Some((a as i64).wrapping_neg().wrapping_mul(b as i64) as u64)
                                }
                                _ => None,
                            }
                        } else {
                            match (
                                constant(op.inputs[0], &constants),
                                constant(op.inputs[1], &constants),
                            ) {
                                (Some(a), Some(b)) => Some(a.wrapping_sub(b)),
                                _ => None,
                            }
                        }
                    }
                    MachineOpcode::Or if op.inputs.len() == 2 => {
                        match (
                            constant(op.inputs[0], &constants),
                            constant(op.inputs[1], &constants),
                        ) {
                            (Some(a), Some(b)) => Some(if invert_rhs { a | !b } else { a | b }),
                            _ => None,
                        }
                    }
                    MachineOpcode::And if op.inputs.len() == 2 => {
                        match (
                            constant(op.inputs[0], &constants),
                            constant(op.inputs[1], &constants),
                        ) {
                            (Some(a), Some(b)) => Some(if invert_rhs { a & !b } else { a & b }),
                            _ => None,
                        }
                    }
                    MachineOpcode::ShiftLeft if op.inputs.len() == 2 => {
                        match (
                            constant(op.inputs[0], &constants),
                            constant(op.inputs[1], &constants),
                        ) {
                            (Some(a), Some(b)) if b < 64 => Some(a << b as u32),
                            _ => None,
                        }
                    }
                    _ => None,
                };
                if let Some(result) = evaluated {
                    constants.insert(op.outputs[0], result);
                }
            }
        }

        constants
    }

    pub(crate) fn infer_operation_addresses(
        method: &MachineMethod,
        operations: &[&MachineOperation],
        addresses: &mut IndexMap<ValueId, StackAddress>,
        ever_known: &mut IndexSet<ValueId>,
        constants: &IndexMap<ValueId, u64>,
    ) -> bool {
        let mut changed = false;
        for operation in operations {
            if operation.outputs.is_empty() {
                continue;
            }

            for output in operation.outputs.iter() {
                let Some(inferred) =
                    Self::infer_address(operation, *output, &method.values, addresses, constants)
                else {
                    continue;
                };
                if !addresses.contains_key(output) {
                    addresses.insert(*output, inferred);
                    ever_known.insert(*output);
                    changed = true;
                }
            }
        }

        changed
    }

    pub(crate) fn propagate_stack_pointer_across_blocks(
        method: &MachineMethod,
        addresses: &mut IndexMap<ValueId, StackAddress>,
        block_out: &mut IndexMap<BlockId, Option<StackAddress>>,
        ordinary_preds: &IndexMap<BlockId, Vec<(BlockId, ControlFlowEdgeKind)>>,
        sp_writers: &IndexMap<BlockId, bool>,
        ever_known: &mut IndexSet<ValueId>,
        ambiguous: &mut IndexSet<ValueId>,
    ) -> bool {
        let mut changed = false;
        let mut blocks: Vec<&MachineBasicBlock> = method.blocks.values().collect();
        blocks.sort_by_key(|block| block.id.0);
        for block in blocks {
            // 1) 入口 sp：entry 视作帧基准；其余块 join 普通前驱的出口。
            let mut sp_in_known = false;
            let mut sp_in = StackAddress::new("sp", 0);
            let mut conflict = false;
            if block.id == method.entry_block {
                sp_in = StackAddress::new("sp", 0);
                sp_in_known = true;
            } else if let Some(preds) = ordinary_preds.get(&block.id) {
                for (pred, kind) in preds {
                    if *pred == block.id {
                        continue;
                    }

                    if *kind == ControlFlowEdgeKind::Exception
                        && sp_writers.get(pred).copied().unwrap_or(false)
                    {
                        // 源块内部写过 sp：异常可能在块中间抛出，块尾 sp 不等于异常点 sp。
                        conflict = true;
                        continue;
                    }

                    let Some(outgoing_value) = block_out.get(pred) else {
                        // 前驱尚未落定（⊥）：循环回边首次不提供新信息，不参与 join。
                        continue;
                    };

                    match outgoing_value {
                        None => {
                            // 前驱的出口 sp 已判定不可知（⊤）→ 本块入口同样不可知。
                            conflict = true;
                        }
                        Some(outgoing) => {
                            if !sp_in_known {
                                sp_in = outgoing.clone();
                                sp_in_known = true;
                            } else if sp_in != *outgoing {
                                conflict = true;
                            }
                        }
                    }
                }
            }

            if sp_in_known && !conflict {
                for live_in in Self::stack_pointer_live_ins(method, block) {
                    if !addresses.contains_key(&live_in) {
                        addresses.insert(live_in, sp_in.clone());
                        ever_known.insert(live_in);
                        changed = true;
                    }
                }
            } else if conflict {
                // 冲突出现时收回已回填的值：同一 live-in 在不同路径上指向不同地址，
                // 不能当成单一常量偏移继续用（沿用 ambiguous 的保守语义）。
                for live_in in Self::stack_pointer_live_ins(method, block) {
                    if addresses.shift_remove(&live_in).is_some() {
                        ambiguous.insert(live_in);
                        changed = true;
                    }
                }
            } else {
                // 没有任何落定的前驱（全部还在等待）：本轮不动，等下一轮。
                continue;
            }

            // 2) 出口 sp：块内没有任何 sp 写就继承入口；有写时取块尾最后一个
            //    写（写值必须已推出地址，否则整个出口保守置未知）。
            let mut has_write = false;
            let mut last_write_known = false;
            let mut last_write = StackAddress::new("sp", 0);
            for operation in &block.operations {
                for output in operation.outputs.iter() {
                    if let Some(value) = method.values.get(output)
                        && Self::is_stack_pointer(value.register.as_deref())
                    {
                        has_write = true;
                        last_write_known = addresses.get(output).is_some();
                        if let Some(address) = addresses.get(output) {
                            last_write = address.clone();
                        }
                    }
                }
            }

            let outgoing_result: Option<StackAddress> = if !has_write {
                if sp_in_known && !conflict {
                    Some(sp_in.clone())
                } else {
                    None
                }
            } else if last_write_known {
                Some(last_write)
            } else {
                None
            };

            // 3) 更新块级出口表。
            if block_out.get(&block.id) != Some(&outgoing_result) {
                block_out.insert(block.id, outgoing_result);
                changed = true;
            }
        }

        changed
    }

    pub(crate) fn stack_pointer_live_ins(
        method: &MachineMethod,
        block: &MachineBasicBlock,
    ) -> Vec<ValueId> {
        let mut seen: IndexSet<ValueId> = IndexSet::new();
        let mut result: Vec<ValueId> = Vec::new();
        for operation in &block.operations {
            for input in operation.inputs.iter() {
                if !seen.insert(*input) {
                    continue;
                }
                let Some(value) = method.values.get(input) else {
                    continue;
                };
                if value.kind != MachineValueKind::RegisterInput
                    || !Self::is_stack_pointer(value.register.as_deref())
                {
                    continue;
                }

                result.push(*input);
            }
        }

        result
    }

    /// sp 传播可见的后继边。间接分支（跳转表分发）不改变 sp；异常边进入的
    /// landing pad 由 unwinder 把 sp 恢复到调用点的值，同一帧内同样是可推导的常量偏移。
    pub(crate) fn is_ordinary_successor(edge: &ControlFlowEdge) -> bool {
        matches!(
            edge.kind,
            ControlFlowEdgeKind::FallThrough
                | ControlFlowEdgeKind::True
                | ControlFlowEdgeKind::False
                | ControlFlowEdgeKind::Direct
                | ControlFlowEdgeKind::Indirect
                | ControlFlowEdgeKind::Exception
        )
    }

    pub(crate) fn infer_address(
        operation: &MachineOperation,
        output: ValueId,
        values: &khymics_core::FxIndexMap<ValueId, MachineValue>,
        addresses: &IndexMap<ValueId, StackAddress>,
        constants: &IndexMap<ValueId, u64>,
    ) -> Option<StackAddress> {
        if let Some(output_value) = values.get(&output)
            && Self::is_stack_pointer(output_value.register.as_deref())
            && Self::is_true(operation, "writeback")
        {
            let address_index =
                Self::try_int(operation, &["addressInput", "address.input"]).unwrap_or(0);
            if address_index >= 0
                && (address_index as usize) < operation.inputs.len()
                && let Some(writeback_basis) =
                    addresses.get(&operation.inputs[address_index as usize])
                && let Some(update) = Self::try_long(operation, &["writeback-offset"])
                && let Some(updated) = safe_numerics::try_add_int64(writeback_basis.offset, update)
            {
                return Some(StackAddress {
                    base: writeback_basis.base.clone(),
                    offset: updated,
                });
            }
        }

        if operation.inputs.is_empty() {
            return None;
        }

        if matches!(
            operation.opcode,
            MachineOpcode::Copy | MachineOpcode::BitCast
        ) {
            // record struct 的 GetValueOrDefault 在 miss 时返回 StackAddress(Base:null)，
            // 而不是 null——那会把一个"栈地址"凭空安到普通寄存器拷贝上（例如 mov x20, this）。
            // 只有源确实是已知栈地址时才传播。
            return addresses.get(&operation.inputs[0]).cloned();
        }

        if !matches!(
            operation.opcode,
            MachineOpcode::Add | MachineOpcode::Subtract | MachineOpcode::Address
        ) {
            return None;
        }

        let op_mnemonic_owned;
        let op_mnemonic: &str = match Self::try_attribute(operation, "mnemonic") {
            Some(text) => text,
            None => {
                op_mnemonic_owned = operation.mnemonic.clone();
                &op_mnemonic_owned
            }
        };
        if op_mnemonic.eq_ignore_ascii_case("mneg") || Self::is_true(operation, "invert-rhs") {
            return None;
        }

        let operand_modifier = if RegisterOperandModifier::has_machine(operation) {
            Some(RegisterOperandModifier::try_parse_machine(operation)?)
        } else {
            None
        };

        // 只有「栈地址 ± 常量」还是栈地址。两栈指针相减（`&b - &a`）得到整数距离而非栈地址；
        // `常量 - &a` 同样不是栈地址；寄存器变址（`add x10, x9, x11`）也不可当成位移 0。
        let mut basis: Option<StackAddress> = None;
        let mut displacement: i64 = 0;
        let mut address_count = 0;
        for (i, input) in operation.inputs.iter().enumerate() {
            if let Some(address) = addresses.get(input) {
                address_count += 1;
                if address_count > 1 || (operation.opcode == MachineOpcode::Subtract && i != 0) {
                    return None;
                }

                basis = Some(address.clone());
            } else if let Some(mut bits) = constants.get(input).copied() {
                if let Some(modifier) = operand_modifier
                    && i == operation.inputs.len() - 1
                {
                    bits = RegisterOperandModifier::apply(bits, modifier, 64);
                }

                displacement = bits as i64;
            } else {
                return None;
            }
        }

        let basis = basis?;
        let offset = if operation.opcode == MachineOpcode::Subtract {
            basis.offset.checked_sub(displacement)?
        } else {
            basis.offset.checked_add(displacement)?
        };
        Some(StackAddress {
            base: basis.base,
            offset,
        })
    }

    pub(crate) fn try_create_access(
        method: &MachineMethod,
        block: BlockId,
        operation: &MachineOperation,
        addresses: &IndexMap<ValueId, StackAddress>,
    ) -> Option<StackAccess> {
        let address_index =
            Self::try_int(operation, &["addressInput", "address.input"]).unwrap_or(0);
        let address_value: Option<ValueId> =
            if address_index >= 0 && (address_index as usize) < operation.inputs.len() {
                Some(operation.inputs[address_index as usize])
            } else {
                None
            };
        let mut address: Option<StackAddress> =
            address_value.and_then(|id| addresses.get(&id).cloned());
        if let Some(explicit_offset) = Self::try_long(operation, &["stackOffset", "spOffset"]) {
            address = Some(StackAddress::new("sp", explicit_offset));
        }

        let mut address = address?;

        if let Some(displacement) =
            Self::try_long(operation, &["displacement", "memory.displacement"])
        {
            let shifted = safe_numerics::try_add_int64(address.offset, displacement)?;
            address.offset = shifted;
        }

        // 寄存器变址：常量下标照算，否则落在对象里哪一格不知道，不归到基址那格上。
        if let Some((indexed, constant)) = Self::indexed_offset(method, operation) {
            if !constant {
                return None;
            }
            let indexed_offset = safe_numerics::try_add_int64(address.offset, indexed)?;
            address.offset = indexed_offset;
        }

        let size = Self::access_size(method, operation, address_index);
        if size <= 0 {
            return None;
        }

        let mut value_index: Option<i32> = None;
        if operation.opcode == MachineOpcode::Store {
            let configured = Self::try_int(operation, &["valueInput", "value.input"])
                .unwrap_or_else(|| {
                    operation
                        .inputs
                        .iter()
                        .enumerate()
                        .rev()
                        .find(|(index, _)| *index as i32 != address_index)
                        .map(|(index, _)| index as i32)
                        .unwrap_or(-1)
                });
            if configured >= 0 {
                value_index = Some(configured);
            }
        }

        Some(StackAccess {
            operation: operation.id,
            block,
            kind: if operation.opcode == MachineOpcode::Load {
                StackAccessKind::Load
            } else {
                StackAccessKind::Store
            },
            slot: StackSlot {
                base: address.base.clone(),
                offset: address.offset,
                size,
            },
            address_input_index: address_index,
            value_input_index: value_index,
            address_value,
            is_volatile_or_atomic: Self::is_true(operation, "volatile")
                || Self::is_true(operation, "atomic")
                || Self::is_true(operation, "compound"),
        })
    }

    /// 访存的寄存器变址部分：没有变址时为 None；下标是常量时给出 `常量 << shift`，否则 Constant=false。
    pub(crate) fn indexed_offset(
        method: &MachineMethod,
        operation: &MachineOperation,
    ) -> Option<(i64, bool)> {
        let index_input = Self::try_int(operation, &["indexInput"])?;
        if index_input < 0 || index_input as usize >= operation.inputs.len() {
            return Some((0, false));
        }
        let Some(index) = method.values.get(&operation.inputs[index_input as usize]) else {
            return Some((0, false));
        };
        let Some(bits) = index.constant else {
            return Some((0, false));
        };

        let extended = match Self::try_attribute(operation, "index-extend") {
            Some(extend_kind) => match extend_kind.to_lowercase().as_str() {
                "uxtw" => bits & 0xFFFF_FFFF,
                "sxtw" => (bits as u32) as i32 as i64 as u64,
                "sxtx" => bits,
                _ => bits,
            },
            None => bits,
        };
        let shift = Self::try_int(operation, &["index-shift"]).unwrap_or(0);
        if (0..64).contains(&shift) {
            Some(((extended << shift as u32) as i64, true))
        } else {
            Some((0, false))
        }
    }

    /// 基址是已知栈地址、下标不是常量的访存：对象从 `基址 + 位移` 起，按哪一格读写不知道。
    /// 这是那个对象的地址逃逸（与把它传给调用同理），不是「整方法的栈都归不了槽」。
    pub(crate) fn indexed_stack_object(
        method: &MachineMethod,
        operation: &MachineOperation,
        addresses: &IndexMap<ValueId, StackAddress>,
    ) -> Option<i64> {
        match Self::indexed_offset(method, operation) {
            Some((_, false)) => {}
            _ => return None,
        }

        let address_index =
            Self::try_int(operation, &["addressInput", "address.input"]).unwrap_or(0);
        if address_index < 0 || address_index as usize >= operation.inputs.len() {
            return None;
        }
        let address = addresses.get(&operation.inputs[address_index as usize])?;

        match Self::try_long(operation, &["displacement", "memory.displacement"]) {
            None => Some(address.offset),
            Some(displacement) => safe_numerics::try_add_int64(address.offset, displacement),
        }
    }

    pub(crate) fn access_size(
        method: &MachineMethod,
        operation: &MachineOperation,
        address_index: i32,
    ) -> i32 {
        if let Some(size) = Self::try_int(operation, &["size", "accessSize", "memory.size"]) {
            return size;
        }

        if let Some(width) = Self::try_int(operation, &["width", "widthBits"]) {
            return std::cmp::max(1, (width + 7) / 8);
        }

        let value: Option<ValueId> = if operation.opcode == MachineOpcode::Load {
            operation.outputs.first().copied()
        } else {
            operation
                .inputs
                .iter()
                .enumerate()
                .rev()
                .find(|(index, _)| *index as i32 != address_index)
                .map(|(_, value)| *value)
        };
        match value.and_then(|value| method.values.get(&value)) {
            Some(machine_value) => std::cmp::max(1, (machine_value.width + 7) / 8),
            None => 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mark_escapes(
        method: &MachineMethod,
        operation: &MachineOperation,
        addresses: &IndexMap<ValueId, StackAddress>,
        escaped_offsets: &mut IndexSet<i64>,
        allocations: &IndexSet<ValueId>,
        callee_reads: Option<&dyn Fn(u64, &str) -> bool>,
        callee_extent: Option<&dyn Fn(u64, &str) -> Option<PointerExtent>>,
        known_escapes: &mut IndexMap<i64, i64>,
        used_values: &mut Option<IndexSet<ValueId>>,
    ) {
        if operation.opcode == MachineOpcode::Subtract
            && operation
                .outputs
                .iter()
                .any(|output| allocations.contains(output))
        {
            return;
        }

        for index in 0..operation.inputs.len() {
            let Some(address) = addresses.get(&operation.inputs[index]) else {
                continue;
            };
            if Self::callee_ignores(method, operation, index as i32, callee_reads) {
                continue;
            }
            let address = address.clone();

            let configured_address = address_index_of(operation);
            let is_address_operand =
                matches!(operation.opcode, MachineOpcode::Load | MachineOpcode::Store)
                    && index as i32 == configured_address;
            // 地址运算只在结果仍是跟踪中的栈地址时不算逃逸；结果跟不住（寄存器变址）时，经它的访问落不到槽上。
            let is_address_arithmetic = matches!(
                operation.opcode,
                MachineOpcode::Add
                    | MachineOpcode::Subtract
                    | MachineOpcode::Address
                    | MachineOpcode::Copy
                    | MachineOpcode::BitCast
            ) && operation
                .outputs
                .iter()
                .any(|output| addresses.contains_key(output));
            if !is_address_operand && !is_address_arithmetic {
                if let Some(extent) = Self::callee_extent(
                    method,
                    operation,
                    index as i32,
                    &address,
                    callee_extent,
                    used_values,
                ) {
                    let entry = known_escapes.entry(address.offset).or_insert(extent);
                    *entry = std::cmp::max(*entry, extent);
                    continue;
                }

                escaped_offsets.insert(address.offset);
            }
        }
    }

    /// 帧地址经传参寄存器交给直接调用、被调方经它碰到哪儿按机器码说得清（`PointerExtent`）时，那段的长度（相对交出去的地址）。
    /// 被调方可能把它原样从 x0 / x1 带回、而这次调用的那颗结果有人用：调用方之后还会经它访问，不认。
    pub(crate) fn callee_extent(
        method: &MachineMethod,
        operation: &MachineOperation,
        index: i32,
        address: &StackAddress,
        callee_extent_provider: Option<&dyn Fn(u64, &str) -> Option<PointerExtent>>,
        used_values: &mut Option<IndexSet<ValueId>>,
    ) -> Option<i64> {
        let Some(provider) = callee_extent_provider else {
            return None;
        };
        if operation.opcode != MachineOpcode::Call {
            return None;
        }
        let text = Self::try_attribute(operation, "target")?;
        if text.len() <= 2 || !text[..2].eq_ignore_ascii_case("0x") {
            return None;
        }
        let target = u64::from_str_radix(&text[2..], 16).ok()?;
        if target == 0 || index < 0 || index as usize >= operation.inputs.len() {
            return None;
        }
        let value = method.values.get(&operation.inputs[index as usize])?;
        let register = Self::argument_register(value.register.as_deref())?;
        if !register.starts_with('x') {
            return None;
        }
        let extent = provider(target, &register)?;

        if extent.may_return() {
            if used_values.is_none() {
                *used_values = Some(
                    method
                        .blocks
                        .values()
                        .flat_map(|block| block.operations.iter())
                        .flat_map(|item| item.inputs.iter().copied())
                        .collect(),
                );
            }
            let used = used_values.as_ref().unwrap();
            for output in operation.outputs.iter() {
                if let Some(result) = method.values.get(output)
                    && let Some(result_register) = result.register.as_deref()
                    && matches!(result_register, "x0" | "w0" | "x1" | "w1")
                {
                    let returned = if result_register.as_bytes()[1] == b'0' {
                        extent.in_x0
                    } else {
                        extent.in_x1
                    };
                    if returned.is_some() && used.contains(output) {
                        return None;
                    }
                }
            }
        }

        if trace_level().as_deref() == Some("3") {
            eprintln!(
                "[ssk] {}\t{} → 0x{:X} {} 帧位移 {} 被调方碰到 {}",
                method.method, operation.id, target, register, address.offset, extent.bytes
            );
        }

        Some(extent.bytes)
    }

    /// 直接调用的第 `index` 个输入落在被调方入口根本不读的传参寄存器上：那颗值没交给被调方。
    pub(crate) fn callee_ignores(
        method: &MachineMethod,
        operation: &MachineOperation,
        index: i32,
        callee_reads: Option<&dyn Fn(u64, &str) -> bool>,
    ) -> bool {
        let Some(reads) = callee_reads else {
            return false;
        };
        if !matches!(
            operation.opcode,
            MachineOpcode::Call | MachineOpcode::TailCall
        ) {
            return false;
        }
        let Some(text) = Self::try_attribute(operation, "target") else {
            return false;
        };
        if text.len() <= 2 || !text[..2].eq_ignore_ascii_case("0x") {
            return false;
        }
        let Ok(target) = u64::from_str_radix(&text[2..], 16) else {
            return false;
        };
        if target == 0 || index < 0 || index as usize >= operation.inputs.len() {
            return false;
        }
        let Some(value) = method.values.get(&operation.inputs[index as usize]) else {
            return false;
        };
        let Some(register) = Self::argument_register(value.register.as_deref()) else {
            return false;
        };

        let ignored = !reads(target, &register);
        if ignored && trace_level().as_deref() == Some("3") {
            eprintln!(
                "[ssc] {}\t{} → 0x{:X} 不读 {}",
                method.method, operation.id, target, register
            );
        }

        ignored
    }

    /// 传参寄存器的规范名（`x0`–`x8`、`v0`–`v7`）；别的名字不是传参寄存器，返回 None。
    pub(crate) fn argument_register(register: Option<&str>) -> Option<String> {
        let register = register?;
        if register.len() != 2 {
            return None;
        }
        let bytes = register.as_bytes();
        let digit = bytes[1];
        if !(b'0'..=b'8').contains(&digit) {
            return None;
        }
        match bytes[0] {
            b'x' | b'w' => Some(format!("x{}", digit as char)),
            b'v' | b'q' | b'd' | b's' | b'h' | b'b' if digit != b'8' => {
                Some(format!("v{}", digit as char))
            }
            _ => None,
        }
    }

    /// 块里读到这颗 live-in 的全是直接调用、且都落在被调方不读的传参寄存器上：它可能是哪颗栈地址都没人经它访问。
    pub(crate) fn only_ignored_call_inputs(
        method: &MachineMethod,
        block: &MachineBasicBlock,
        live_in: ValueId,
        callee_reads: Option<&dyn Fn(u64, &str) -> bool>,
    ) -> bool {
        if callee_reads.is_none() {
            return false;
        }

        let mut any = false;
        for operation in &block.operations {
            for index in 0..operation.inputs.len() {
                if operation.inputs[index] != live_in {
                    continue;
                }

                if !Self::callee_ignores(method, operation, index as i32, callee_reads) {
                    return false;
                }

                any = true;
            }
        }

        any
    }

    /// 动态栈分配（`alloca`）算出的新栈顶。
    pub(crate) fn dynamic_allocation_results(method: &MachineMethod) -> IndexSet<ValueId> {
        let mut result: IndexSet<ValueId> = IndexSet::new();
        let mut definitions: IndexMap<ValueId, &MachineOperation> = IndexMap::new();
        for operation in method
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
        {
            for output in operation.outputs.iter() {
                definitions.insert(*output, operation);
            }
        }

        for operation in method
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
        {
            if !operation.outputs.iter().any(|output| {
                method
                    .values
                    .get(output)
                    .is_some_and(|value| Self::is_stack_pointer(value.register.as_deref()))
            }) {
                continue;
            }

            // 写 sp 的这一条自己就是减法，或者把减法的结果原样搬进 sp。
            let mut current: Option<&MachineOperation> = Some(operation);
            for _depth in 0..4 {
                let Some(current_op) = current else { break };
                if current_op.opcode == MachineOpcode::Subtract {
                    result.extend(current_op.outputs.iter().copied());
                    break;
                }

                if !matches!(
                    current_op.opcode,
                    MachineOpcode::Copy | MachineOpcode::BitCast
                ) || current_op.inputs.len() != 1
                {
                    break;
                }

                current = definitions.get(&current_op.inputs[0]).copied();
            }
        }

        result
    }

    /// 每次动态栈分配之前的 sp 在帧上的位移。
    pub(crate) fn allocation_boundaries(
        method: &MachineMethod,
        addresses: &IndexMap<ValueId, StackAddress>,
        allocations: &IndexSet<ValueId>,
    ) -> IndexSet<i64> {
        let mut result: IndexSet<i64> = IndexSet::new();
        for operation in method
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
        {
            if operation.opcode == MachineOpcode::Subtract
                && operation
                    .outputs
                    .iter()
                    .any(|output| allocations.contains(output))
                && !operation.inputs.is_empty()
                && let Some(before) = addresses.get(&operation.inputs[0])
            {
                result.insert(before.offset);
            }
        }

        result
    }

    pub(crate) fn overlaps(left: &StackSlot, right: &StackSlot) -> bool {
        left != right
            && left.base == right.base
            && left.offset < right.end()
            && right.offset < left.end()
    }

    pub(crate) fn is_stack_pointer(register: Option<&str>) -> bool {
        register.is_some_and(|register| {
            register.eq_ignore_ascii_case("sp") || register.eq_ignore_ascii_case("wsp")
        })
    }

    /// 带写回（pre/post-index）的内存操作提升后只保留数据部分，会吞掉它的基址写回输出，导致后续地址步进丢失。
    pub(crate) fn is_promotion_blocked(
        method: &MachineMethod,
        operation: &MachineOperation,
    ) -> bool {
        if !Self::is_true(operation, "writeback") {
            return false;
        }

        // 任何带写回的 Store 有输出即基址写回输出；带写回的 Load 除数据输出外还有基址写回输出（Outputs.Length > dataOutputs）。
        let expected_data_outputs = if operation.opcode == MachineOpcode::Store {
            0
        } else if Self::is_true(operation, "pair") {
            2
        } else {
            1
        };
        if operation.outputs.len() > expected_data_outputs {
            return true;
        }

        operation.outputs.iter().any(|output| {
            method
                .values
                .get(output)
                .is_some_and(|value| Self::is_stack_pointer(value.register.as_deref()))
        })
    }

    pub(crate) fn has_stack_attribute(operation: &MachineOperation) -> bool {
        operation.attributes.keys().any(|key| {
            key.to_lowercase().contains("stack") || key.to_lowercase().contains("spoffset")
        })
    }

    pub(crate) fn is_true(operation: &MachineOperation, key: &str) -> bool {
        match Self::try_attribute(operation, key) {
            Some(text) => {
                let trimmed = text.trim();
                if trimmed.eq_ignore_ascii_case("true") {
                    true
                } else if trimmed.eq_ignore_ascii_case("false") {
                    false
                } else {
                    text == "1"
                }
            }
            None => false,
        }
    }

    pub(crate) fn try_int(operation: &MachineOperation, keys: &[&str]) -> Option<i32> {
        for key in keys {
            if let Some(text) = Self::try_attribute(operation, key)
                && let Ok(value) = text.trim().parse::<i32>()
            {
                return Some(value);
            }
        }

        None
    }

    pub(crate) fn try_long(operation: &MachineOperation, keys: &[&str]) -> Option<i64> {
        for key in keys {
            if let Some(text) = Self::try_attribute(operation, key)
                && let Ok(value) = text.trim().parse::<i64>()
            {
                return Some(value);
            }
        }

        None
    }

    pub(crate) fn try_attribute<'a>(operation: &'a MachineOperation, key: &str) -> Option<&'a str> {
        operation
            .attributes
            .iter()
            .find(|(existing, _)| existing.eq_ignore_ascii_case(key))
            .map(|(_, value)| value.as_ref())
    }
}

fn address_index_of(operation: &MachineOperation) -> i32 {
    StackSlotAnalyzer::try_int(operation, &["addressInput", "address.input"]).unwrap_or(0)
}
