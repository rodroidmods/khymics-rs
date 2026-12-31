//! Port of `Khymics.Decompiler/Analysis/StackReloadAnalysis.cs`.
//!
//! 从没提升的栈格读回：那一格的全部写（各自的值）、这次读的字节宽、是不是带符号扩展的读。

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    BlockId, ControlFlowEdgeKind, MachineOpcode, SsaMethod, SsaOperation, SsaValueId,
};

use super::stack_slot_analysis::{StackAccessKind, StackSlotAnalysisResult};

/// SsaOperation identity key. C# uses `ReferenceEqualityComparer.Instance` on
/// `SsaOperation` references; the Rust operations live inside `Arc<[SsaOperation]>`
/// blocks for the lifetime of the method, so the raw pointer is the same identity.
pub(crate) fn operation_key(operation: &SsaOperation) -> usize {
    operation as *const SsaOperation as usize
}

#[derive(Clone, Debug)]
pub(crate) struct StackReload {
    pub(crate) writers: Arc<[SsaValueId]>,
    pub(crate) size: i32,
    pub(crate) signed: bool,
    /// 正好写这一格（这一路）的全部写，值是写的哪个输入。Keyed by `operation_key`.
    pub(crate) exact: IndexMap<usize, i32>,
}

/// 没提升成变量的栈格上的读回：到达这次读的那几次写各存了什么值。给按寄存器下标访问的帧对象求下标的值集
/// （`StackSlotAnalyzer.CheckIndexedExtents`），也给 `StackReloadForwarding` 把读回换成存进去的那个值。
pub(crate) struct StackReloadAnalysis<'a> {
    method: &'a SsaMethod,
    stack: &'a StackSlotAnalysisResult,
    reloads: IndexMap<SsaValueId, Option<StackReload>>,
    predecessors: Option<IndexMap<BlockId, Vec<(BlockId, bool)>>>,
}

impl<'a> StackReloadAnalysis<'a> {
    pub(crate) fn new(method: &'a SsaMethod, stack: &'a StackSlotAnalysisResult) -> Self {
        Self {
            method,
            stack,
            reloads: IndexMap::new(),
            predecessors: None,
        }
    }

    pub(crate) fn reload(&mut self, value: SsaValueId, load: &SsaOperation) -> Option<StackReload> {
        if !self.reloads.contains_key(&value) {
            let known = self.compute_reload(value, load);
            self.reloads.insert(value, known);
        }
        self.reloads.get(&value).cloned().unwrap()
    }

    /// 从没提升成变量的栈格读回（溢出再读回）：读到的是写进那一格的某一次值。成立的条件全是机器层事实：
    /// 方法里没有说不清的栈访存、这一格不在任何逃逸区间里（被调方写不到），碰到这一格的写全是立即数位移、
    /// 范围正好就是这一格（成对写按路算），而且每条路上读之前都写过它（否则读到的是入口的旧内容）。
    fn compute_reload(&mut self, value: SsaValueId, load: &SsaOperation) -> Option<StackReload> {
        let access = self.stack.accesses.get(&load.source_operation)?;
        if self.stack.has_unknown_stack_access
            || access.kind != StackAccessKind::Load
            || Self::is_volatile_or_atomic_operation(load)
            || (access.is_volatile_or_atomic
                && load
                    .attributes
                    .as_ref()
                    .and_then(|attributes| attributes.get("pair"))
                    .map(|value| value.as_ref())
                    != Some("true"))
        {
            return None;
        }

        let lanes: i32 = if load
            .attributes
            .as_ref()
            .and_then(|attributes| attributes.get("pair"))
            .map(|value| value.as_ref())
            == Some("true")
        {
            2
        } else {
            1
        };
        let lane = load
            .outputs
            .iter()
            .position(|output| *output == value)
            .map(|index| index as i32)
            .unwrap_or(-1);
        if lane < 0 || lane >= lanes || access.slot.size % lanes != 0 {
            return None;
        }

        let size = access.slot.size / lanes;
        let start = access.slot.offset + lane as i64 * size as i64;
        let end = start + size as i64;
        // 若方法同时经不同栈基址（如 sp 与 fp/x29）访问/逃逸栈帧，不同基址间的字节可能别名，保守拒绝按单一基址转发。
        if self.stack.slots.values().any(|info| {
            info.escapes
                && (info.slot.base != access.slot.base
                    || (info.slot.offset < end && start < info.slot.end()))
        }) {
            return None;
        }

        // 这一格的每次写：位移与宽正好就是这一格（成对写按路）；碰到这一格又不是正好这一格的写说不清（部分覆盖）。
        let mut exact: IndexMap<usize, i32> = IndexMap::new();
        for operation in self
            .method
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
        {
            if operation.opcode != MachineOpcode::Store {
                continue;
            }
            let Some(store) = self.stack.accesses.get(&operation.source_operation) else {
                continue;
            };

            if store.slot.base != access.slot.base {
                return None;
            }

            if store.slot.offset >= end || start >= store.slot.end() {
                continue;
            }

            if Self::is_volatile_or_atomic_operation(operation) {
                return None;
            }

            let pair = operation
                .attributes
                .as_ref()
                .and_then(|attributes| attributes.get("pair"))
                .map(|value| value.as_ref())
                == Some("true");
            let store_lanes: i32 = if pair { 2 } else { 1 };
            let store_size = store.slot.size / store_lanes;
            let hit = (0..store_lanes)
                .find(|index| {
                    store.slot.offset + *index as i64 * store_size as i64 == start
                        && store_size == size
                })
                .unwrap_or(-1);
            let input = if hit < 0 {
                -1
            } else if pair {
                hit
            } else {
                store.value_input_index.unwrap_or(-1)
            };
            if input < 0 || input as usize >= operation.inputs.len() {
                return None;
            }

            exact.insert(operation_key(operation), input);
        }

        let mnemonic = load
            .attributes
            .as_ref()
            .and_then(|attributes| attributes.get("mnemonic"))
            .map(|value| value.as_ref())
            .unwrap_or("");
        match self.reaching_stores(load, &exact, None) {
            Some(reaching) if !reaching.is_empty() => {
                let writers: Vec<SsaValueId> = reaching
                    .iter()
                    .map(|key| {
                        let store = self.find_operation(*key).unwrap();
                        store.inputs[exact[key] as usize]
                    })
                    .collect();
                Some(StackReload {
                    writers: Arc::from(writers),
                    size,
                    signed: mnemonic.starts_with("ldrs")
                        || mnemonic.starts_with("ldurs")
                        || mnemonic == "ldpsw",
                    exact,
                })
            }
            _ => None,
        }
    }

    fn find_operation(&self, key: usize) -> Option<&'a SsaOperation> {
        self.method
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
            .find(|operation| operation_key(operation) == key)
    }

    /// 到达这次读的那几次写：从读往回沿每条路走，碰到这一格的写就停在那里。走到方法入口还没碰到写（那条路上读到的是入口的旧内容）、
    /// 路太多时说不清。异常边上抛出点是块里的调用，从每次调用之前往回走。栈着色让几颗寿命不相交的变量共用这一格：
    /// 只认到达这次读的写，别的变量写进来的值不算。
    fn reaching_stores(
        &mut self,
        load: &SsaOperation,
        stores: &IndexMap<usize, i32>,
        forbidden: Option<&SsaOperation>,
    ) -> Option<IndexSet<usize>> {
        if self.predecessors.is_none() {
            let mut predecessors: IndexMap<BlockId, Vec<(BlockId, bool)>> = self
                .method
                .blocks
                .keys()
                .map(|id| (*id, Vec::new()))
                .collect();
            for block in self.method.blocks.values() {
                let successors: Vec<(BlockId, bool)> = if block.edges.is_empty() {
                    block
                        .successors
                        .iter()
                        .map(|target| (*target, false))
                        .collect()
                } else {
                    block
                        .edges
                        .iter()
                        .filter_map(|edge| {
                            edge.target
                                .map(|target| (target, edge.kind == ControlFlowEdgeKind::Exception))
                        })
                        .collect()
                };
                // Distinct() over (target, exceptional) pairs.
                let distinct: IndexSet<(BlockId, bool)> = successors.into_iter().collect();
                for (target, exceptional) in distinct {
                    if let Some(list) = predecessors.get_mut(&target) {
                        list.push((block.id, exceptional));
                    }
                }
            }
            self.predecessors = Some(predecessors);
        }
        let predecessors = self.predecessors.as_ref().unwrap();

        let mut home: Option<(BlockId, usize)> = None;
        for block in self.method.blocks.values() {
            if let Some(index) = block
                .operations
                .iter()
                .position(|operation| operation_key(operation) == operation_key(load))
            {
                home = Some((block.id, index));
                break;
            }
        }
        let (home_id, home_index) = home?;

        let mut found: IndexSet<usize> = IndexSet::new();
        let mut seen: IndexSet<(BlockId, i32)> = IndexSet::new();
        let mut pending: Vec<(BlockId, i32)> = vec![(home_id, home_index as i32)];
        let mut budget: i32 = 20_000;
        while let Some(item) = pending.pop() {
            if !seen.insert(item) {
                continue;
            }

            budget -= 1;
            if budget < 0 {
                return None;
            }
            let Some(block) = self.method.blocks.get(&item.0) else {
                return None;
            };

            let mut stopped = false;
            let mut index = item.1 - 1;
            while index >= 0 {
                let candidate = &block.operations[index as usize];
                if stores.contains_key(&operation_key(candidate)) {
                    found.insert(operation_key(candidate));
                    stopped = true;
                    break;
                }

                if forbidden
                    .is_some_and(|forbidden| operation_key(candidate) == operation_key(forbidden))
                {
                    return None;
                }
                index -= 1;
            }

            if stopped {
                continue;
            }

            if item.0 == self.method.entry_block {
                return None;
            }

            for (source, exceptional) in predecessors.get(&item.0).cloned().unwrap_or_default() {
                let Some(predecessor) = self.method.blocks.get(&source) else {
                    return None;
                };

                if !exceptional {
                    pending.push((source, predecessor.operations.len() as i32));
                    continue;
                }

                let mut pushed_call_site = false;
                for index in 0..predecessor.operations.len() {
                    if matches!(
                        predecessor.operations[index].opcode,
                        MachineOpcode::Call | MachineOpcode::TailCall
                    ) {
                        pending.push((source, index as i32));
                        pushed_call_site = true;
                    }
                }

                // 异常前驱块里若无 Call（如陷入异常指令 / 显式 Throw），块入口处的状态也能经异常边到达落地点。
                if !pushed_call_site {
                    pending.push((source, 0));
                }
            }
        }

        Some(found)
    }

    /// 读到的仍是写进去的那一次值：从这次读往回走到每次到达的写，路上没有再执行 `definition`（存进去的那个 SSA 值的定义）。
    /// 循环里值先被存、定义又执行一次才读的话，SSA 名字说的是新值，那一格里还是旧值。
    pub(crate) fn stays_current(
        &mut self,
        load: &SsaOperation,
        reload: &StackReload,
        definition: Option<&SsaOperation>,
    ) -> bool {
        self.reaching_stores(load, &reload.exact, definition)
            .is_some_and(|reaching| !reaching.is_empty())
    }

    pub(crate) fn is_volatile_or_atomic_operation(operation: &SsaOperation) -> bool {
        operation.attributes.as_ref().is_some_and(|attributes| {
            attributes.get("volatile").map(|value| value.as_ref()) == Some("true")
                || attributes.contains_key("atomic")
                || attributes.contains_key("memory-order")
        })
    }
}
