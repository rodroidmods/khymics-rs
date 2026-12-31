//! Port of `Khymics.Decompiler/Analysis/StackReloadForwarding.cs`.
//!
//! 没提升成变量的栈格上的读回，换成写进那一格的那个 SSA 值。

use std::sync::OnceLock;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{MachineOpcode, OperationId, SsaMethod, SsaOperation, SsaValueId};

use super::constant_folding::ssa_attribute;
use super::ssa_pass_infrastructure::SsaPassContext;
use super::stack_reload_analysis::StackReloadAnalysis;
use super::stack_slot_analysis::{StackAccessKind, StackSlot, StackSlotAnalysisResult};

pub struct StackReloadForwarding;

fn maximum_forwarded_bytes() -> i32 {
    static VALUE: OnceLock<i32> = OnceLock::new();
    *VALUE.get_or_init(|| {
        crate::cached_env!("IL2CPP_RELOAD_FORWARD_MAXBYTES")
            .and_then(|text| text.trim().parse::<i32>().ok())
            .unwrap_or(8)
    })
}

impl StackReloadForwarding {
    /// 换掉的读回个数，与删掉写的那几格（交给下标落点验证当作已提升的格）。
    /// 只转发标量宽（≤ 8 字节）的读回； IL2CPP_RELOAD_FORWARD_MAXBYTES 可改（实验用）。
    pub fn apply(
        context: &mut SsaPassContext,
        stack: &StackSlotAnalysisResult,
        tombstone: bool,
    ) -> (i32, IndexSet<StackSlot>) {
        if stack.has_unknown_stack_access
            || crate::cached_env!("IL2CPP_NO_RELOAD_FORWARDING") == Some("1")
        {
            return (0, IndexSet::new());
        }

        let mut replacements: IndexMap<SsaValueId, SsaValueId> = IndexMap::new();
        let mut forwarded_load_slots: IndexSet<StackSlot> = IndexSet::new();
        {
            let method = context.method();
            // References into the live method: StackReloadAnalysis keys
            // operations by identity (pointer), so clones would miss.
            let operations: Vec<&SsaOperation> = method
                .blocks
                .values()
                .flat_map(|block| block.operations.iter())
                .collect();
            let mut analysis = StackReloadAnalysis::new(method, stack);
            let mut definitions: Option<IndexMap<SsaValueId, &SsaOperation>> = None;
            for operation in operations {
                if operation.opcode != MachineOpcode::Load
                    || !stack.accesses.contains_key(&operation.source_operation)
                {
                    continue;
                }

                for output in operation.outputs.iter().copied() {
                    let Some(reload) = analysis.reload(output, operation) else {
                        continue;
                    };
                    if reload.signed
                        || reload.size > maximum_forwarded_bytes()
                        || stack
                            .slots
                            .get(&stack.accesses[&operation.source_operation].slot)
                            .is_some_and(|read| read.is_aggregate_piece)
                    {
                        continue;
                    }
                    let distinct_writers: Vec<SsaValueId> = reload
                        .writers
                        .iter()
                        .copied()
                        .collect::<IndexSet<_>>()
                        .into_iter()
                        .collect();
                    let [written] = distinct_writers.as_slice() else {
                        continue;
                    };
                    let written = *written;
                    if written == output
                        || !Self::same_register_view(method, output, written, reload.size)
                    {
                        continue;
                    }

                    if definitions.is_none() {
                        let mut built: IndexMap<SsaValueId, &SsaOperation> = IndexMap::new();
                        for candidate in method
                            .blocks
                            .values()
                            .flat_map(|block| block.operations.iter())
                        {
                            for candidate_output in candidate.outputs.iter() {
                                built.entry(*candidate_output).or_insert(candidate);
                            }
                        }
                        definitions = Some(built);
                    }
                    let definition = definitions.as_ref().unwrap().get(&written);
                    if analysis.stays_current(operation, &reload, definition.copied()) {
                        replacements.insert(output, written);
                        let access = &stack.accesses[&operation.source_operation];
                        let lanes: i32 = if ssa_attribute(operation, "pair") == Some("true") {
                            2
                        } else {
                            1
                        };
                        let lane = operation
                            .outputs
                            .iter()
                            .position(|candidate| *candidate == output)
                            .map(|index| index as i32)
                            .unwrap_or(-1);
                        if lane >= 0 && lane < lanes && access.slot.size % lanes == 0 {
                            let lane_size = access.slot.size / lanes;
                            forwarded_load_slots.insert(StackSlot {
                                base: access.slot.base.clone(),
                                offset: access.slot.offset + lane as i64 * lane_size as i64,
                                size: lane_size,
                            });
                        } else {
                            forwarded_load_slots.insert(access.slot.clone());
                        }
                    }
                }
            }
        }

        let dead_loads = if tombstone {
            Self::dead_loads(context.method(), stack, &replacements)
        } else {
            IndexSet::new()
        };
        let dead_stores = if tombstone {
            Self::dead_stores(context.method(), stack, &dead_loads)
        } else {
            IndexSet::new()
        };
        if let Some(trace) = crate::cached_env!("IL2CPP_TRACE_STACKSLOT")
            .filter(|trace| !trace.is_empty() && *trace != "0")
        {
            let _ = trace;
            eprintln!(
                "[reload-forward] {}\tforwarded={}\tdeadLoads={}\tdeadStores={}\ttombstone={}",
                context.method().method,
                replacements.len(),
                dead_loads.len(),
                dead_stores.len(),
                tombstone
            );
        }

        context.replace_uses(&replacements);
        if !dead_loads.is_empty() || !dead_stores.is_empty() {
            let transformed: Vec<SsaOperation> = context
                .method()
                .blocks
                .values()
                .flat_map(|block| block.operations.iter())
                .map(|operation| {
                    if (operation.opcode == MachineOpcode::Store
                        && dead_stores.contains(&operation.source_operation))
                        || (operation.opcode == MachineOpcode::Load
                            && dead_loads.contains(&operation.source_operation))
                    {
                        SsaPassContext::tombstone(operation)
                    } else {
                        operation.clone()
                    }
                })
                .collect();
            context.rewrite_operations_in_order(transformed);
        }

        for store in &dead_stores {
            if let Some(access) = stack.accesses.get(store) {
                forwarded_load_slots.insert(access.slot.clone());
            }
        }

        (replacements.len() as i32, forwarded_load_slots)
    }

    /// 全部输出都已替换为写入值的非回写、非原子栈读：结果已无使用者，与死写同步置空。
    fn dead_loads(
        method: &SsaMethod,
        stack: &StackSlotAnalysisResult,
        forwarded: &IndexMap<SsaValueId, SsaValueId>,
    ) -> IndexSet<OperationId> {
        let mut dead: IndexSet<OperationId> = IndexSet::new();
        if forwarded.is_empty() {
            return dead;
        }

        for operation in method
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
        {
            if operation.opcode != MachineOpcode::Load {
                continue;
            }
            let Some(access) = stack.accesses.get(&operation.source_operation) else {
                continue;
            };
            if access.kind != StackAccessKind::Load
                || access.is_volatile_or_atomic
                || ssa_attribute(operation, "writeback") == Some("true")
                || operation.outputs.is_empty()
                || !operation
                    .outputs
                    .iter()
                    .all(|output| forwarded.contains_key(output))
            {
                continue;
            }

            dead.insert(operation.source_operation);
        }

        dead
    }

    /// 读全换成值之后没人再读的栈写：本方法里原本读过这几个字节的读全都已随同置空。
    fn dead_stores(
        method: &SsaMethod,
        stack: &StackSlotAnalysisResult,
        dead_loads: &IndexSet<OperationId>,
    ) -> IndexSet<OperationId> {
        let mut dead: IndexSet<OperationId> = IndexSet::new();
        if dead_loads.is_empty() {
            return dead;
        }

        let operations: Vec<&SsaOperation> = method
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
            .collect();
        let loads: Vec<(&SsaOperation, StackSlot)> = operations
            .iter()
            .copied()
            .filter(|operation| {
                operation.opcode == MachineOpcode::Load
                    && stack.accesses.contains_key(&operation.source_operation)
            })
            .map(|operation| {
                (
                    operation,
                    stack.accesses[&operation.source_operation].slot.clone(),
                )
            })
            .collect();
        for store in &operations {
            if store.opcode != MachineOpcode::Store || store.outputs.len() != 0 {
                continue;
            }
            let Some(access) = stack.accesses.get(&store.source_operation) else {
                continue;
            };
            if access.kind != StackAccessKind::Store
                || access.is_volatile_or_atomic
                || ssa_attribute(store, "writeback") == Some("true")
            {
                continue;
            }

            let slot = &access.slot;
            // 若存在不同栈基址的逃逸格或未转发读，它们可能与本槽别名，绝不能误删本槽写。
            if stack.slots.values().any(|info| {
                info.escapes
                    && (info.slot.base != slot.base
                        || (info.slot.offset < slot.end() && slot.offset < info.slot.end()))
            }) {
                continue;
            }

            if loads.iter().any(|(load, load_slot)| {
                load_slot.base != slot.base && !dead_loads.contains(&load.source_operation)
            }) {
                continue;
            }

            let readers: Vec<&SsaOperation> = loads
                .iter()
                .filter(|(_, load_slot)| {
                    load_slot.base == slot.base
                        && load_slot.offset < slot.end()
                        && slot.offset < load_slot.end()
                })
                .map(|(load, _)| *load)
                .collect();
            if !readers.is_empty()
                && readers
                    .iter()
                    .all(|reader| dead_loads.contains(&reader.source_operation))
            {
                dead.insert(store.source_operation);
            }
        }

        dead
    }

    /// 读出的值与写进去的值是同一种寄存器、同宽，且正好是这一格的宽。
    fn same_register_view(
        method: &SsaMethod,
        loaded: SsaValueId,
        written: SsaValueId,
        size: i32,
    ) -> bool {
        let (Some(output), Some(input)) = (method.values.get(&loaded), method.values.get(&written))
        else {
            return false;
        };
        output.width == size * 8
            && input.width == size * 8
            && Self::register_file(Some(&output.variable))
                .is_some_and(|left| Some(left) == Self::register_file(Some(&input.variable)))
    }

    fn register_file(variable: Option<&str>) -> Option<char> {
        let variable = variable?;
        if variable.is_empty() {
            return None;
        }
        match variable.as_bytes()[0] {
            b'x' | b'w' => Some('r'),
            b'v' | b'q' | b'd' | b's' | b'h' | b'b' => Some('v'),
            _ => None,
        }
    }
}
