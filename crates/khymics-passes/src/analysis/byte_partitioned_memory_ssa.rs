//! Port of `Khymics.Decompiler/Analysis/BytePartitionedMemorySsa.cs`.
//!
//! 7 分区字节精确内存模型（Phase 2B）：彼此互不别名（除 `Unknown` 保守覆盖所有可变分区外），
//! 并通过 `ByteInterval` 精确刻画同分区内重叠字段、联合体（`[FieldOffset]`）、部分写与宽写（`stp` / `str q`）。

use std::collections::VecDeque;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    BlockId, MachineOpcode, MemoryRegion, OperationId, SsaMethod, SsaOperation, SsaValueId,
    TypeConstraint,
};

use super::constant_folding::ssa_attribute;
use super::control_flow_graph::ControlFlowGraph;
use super::dominance_analysis::DominanceInfo;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MemoryPartitionKind {
    /// 函数入口固定栈帧：`sp#0 + offset`。
    StaticFrame = 0,
    /// 运行期动态栈分配（`sub sp, sp, alignedSize` / FGS `alloca` 缓冲）：按分配点隔离。
    DynamicAlloca = 1,
    /// 托管堆对象实例（按 SSA 根值分组）。
    HeapObject = 2,
    /// 托管数组元素区（按 SSA 根值分组）。
    Array = 3,
    /// 静态字段存储块（按静态字段块根分组）。
    StaticFields = 4,
    /// 只读/初始化一次的运行时结构（Il2CppClass / MethodInfo / RGCTX / FieldInfo）。
    RuntimeStruct = 5,
    /// ELF .rodata 只读常量区。
    Rodata = 6,
    /// 未知/逃逸指针：保守与所有可变分区形成别名边。
    Unknown = 7,
}

/// 规范化内存分区键：(分区种类, 根标识)。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MemoryPartitionKey {
    pub kind: MemoryPartitionKind,
    pub root_id: i32,
}

impl MemoryPartitionKey {
    pub fn frame() -> Self {
        Self {
            kind: MemoryPartitionKind::StaticFrame,
            root_id: 0,
        }
    }

    pub fn alloca(site_id: i32) -> Self {
        Self {
            kind: MemoryPartitionKind::DynamicAlloca,
            root_id: site_id,
        }
    }

    pub fn heap(root_value_id: i32) -> Self {
        Self {
            kind: MemoryPartitionKind::HeapObject,
            root_id: root_value_id,
        }
    }

    pub fn array_of(root_value_id: i32) -> Self {
        Self {
            kind: MemoryPartitionKind::Array,
            root_id: root_value_id,
        }
    }

    pub fn statics(root_value_id: i32) -> Self {
        Self {
            kind: MemoryPartitionKind::StaticFields,
            root_id: root_value_id,
        }
    }

    pub fn runtime(root_value_id: i32) -> Self {
        Self {
            kind: MemoryPartitionKind::RuntimeStruct,
            root_id: root_value_id,
        }
    }

    pub fn read_only_data() -> Self {
        Self {
            kind: MemoryPartitionKind::Rodata,
            root_id: 0,
        }
    }

    pub fn unknown_any() -> Self {
        Self {
            kind: MemoryPartitionKind::Unknown,
            root_id: 0,
        }
    }

    pub fn is_immutable(&self) -> bool {
        matches!(
            self.kind,
            MemoryPartitionKind::Rodata | MemoryPartitionKind::RuntimeStruct
        )
    }

    pub fn may_alias(&self, other: MemoryPartitionKey) -> bool {
        if self.is_immutable() || other.is_immutable() {
            return self.kind == other.kind && self.root_id == other.root_id;
        }

        if self.kind == MemoryPartitionKind::Unknown || other.kind == MemoryPartitionKind::Unknown {
            return true;
        }

        if self.kind != other.kind {
            return false;
        }

        // StaticFrame / DynamicAlloca 按精确站点隔离；HeapObject / Array 若根值未知（RootId == 0）或同根则可能别名。
        if matches!(
            self.kind,
            MemoryPartitionKind::StaticFrame | MemoryPartitionKind::DynamicAlloca
        ) {
            self.root_id == other.root_id
        } else {
            self.root_id == other.root_id || self.root_id == 0 || other.root_id == 0
        }
    }
}

/// 半开字节区间 `[Start, Start + Length)`；`IsUnknown` 表示动态/索引位移。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ByteInterval {
    pub start: i64,
    pub length: i32,
    pub is_unknown: bool,
}

impl ByteInterval {
    pub const ANY: ByteInterval = ByteInterval {
        start: 0,
        length: 0,
        is_unknown: true,
    };

    pub fn new(start: i64, length: i32) -> Self {
        Self {
            start,
            length,
            is_unknown: false,
        }
    }

    pub fn end(&self) -> i64 {
        if self.is_unknown {
            i64::MAX
        } else {
            self.start
                .wrapping_add(std::cmp::max(1, self.length) as i64)
        }
    }

    pub fn overlaps(&self, other: ByteInterval) -> bool {
        if self.is_unknown || other.is_unknown {
            return true;
        }

        self.start < other.end() && other.start < self.end()
    }

    pub fn covers(&self, other: ByteInterval) -> bool {
        if self.is_unknown || other.is_unknown {
            return false;
        }

        self.start <= other.start && self.end() >= other.end()
    }

    pub fn exact_match(&self, other: ByteInterval) -> bool {
        !self.is_unknown
            && !other.is_unknown
            && self.start == other.start
            && self.length == other.length
    }
}

/// 记录一个动态栈分配点（`sub sp, sp, size`）的元数据。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DynamicAllocaSite {
    pub site_id: i32,
    pub block: BlockId,
    pub operation: OperationId,
    pub result_pointer: SsaValueId,
    pub size_value: Option<SsaValueId>,
    pub base_pointer: Option<SsaValueId>,
}

/// SSA 地址值到规范分区 + 常量字节偏移的线性分解结果。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PartitionedAddress {
    pub partition: MemoryPartitionKey,
    pub offset: i64,
    pub has_constant_offset: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PartitionAccessKind {
    Load,
    Store,
    CallClobber,
    FenceClobber,
}

/// 单条 SSA 内存操作的字节精确分区记录。
#[derive(Clone, Debug)]
pub struct PartitionMemoryAccess {
    pub block: BlockId,
    pub operation_index: i32,
    pub operation_id: OperationId,
    pub address: u64,
    pub kind: PartitionAccessKind,
    pub partition: MemoryPartitionKey,
    pub interval: ByteInterval,
    pub value: Option<SsaValueId>,
    pub secondary_value: Option<SsaValueId>,
    pub version_in: i32,
    pub version_out: i32,
}

/// 在控制流汇合点按分区放置的内存 φ 节点。
#[derive(Clone, Debug)]
pub struct PartitionMemoryPhi {
    pub block: BlockId,
    pub partition: MemoryPartitionKey,
    pub version_out: i32,
    pub inputs: Arc<[(BlockId, i32)]>,
}

/// 到达某次读取的写集合求解结果。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReachingStoreStatus {
    None,
    Exact,
    CoveringSlice,
    ClobberedOrAmbiguous,
}

#[derive(Clone, Debug)]
pub struct ReachingStoreQueryResult {
    pub status: ReachingStoreStatus,
    pub store: Option<PartitionMemoryAccess>,
    pub slice_byte_offset: i64,
}

/// 实时挂在 `SsaMethod` 上的 7 分区字节精确 MemorySSA 产物。
pub struct BytePartitionedMemorySsa {
    pub addresses: IndexMap<SsaValueId, PartitionedAddress>,
    pub allocas: Arc<[DynamicAllocaSite]>,
    pub accesses_by_block: IndexMap<BlockId, Arc<[PartitionMemoryAccess]>>,
    pub phis_by_block: IndexMap<BlockId, Arc<[PartitionMemoryPhi]>>,
    defs_by_partition: IndexMap<MemoryPartitionKey, IndexMap<i32, PartitionMemoryAccess>>,
    phis_by_partition: IndexMap<MemoryPartitionKey, IndexMap<i32, PartitionMemoryPhi>>,
    access_by_site: IndexMap<(BlockId, i32), PartitionMemoryAccess>,
}

impl BytePartitionedMemorySsa {
    pub(crate) fn new(
        addresses: IndexMap<SsaValueId, PartitionedAddress>,
        allocas: Vec<DynamicAllocaSite>,
        accesses_by_block: IndexMap<BlockId, Arc<[PartitionMemoryAccess]>>,
        phis_by_block: IndexMap<BlockId, Arc<[PartitionMemoryPhi]>>,
        defs_by_partition: IndexMap<MemoryPartitionKey, IndexMap<i32, PartitionMemoryAccess>>,
        phis_by_partition: IndexMap<MemoryPartitionKey, IndexMap<i32, PartitionMemoryPhi>>,
        access_by_site: IndexMap<(BlockId, i32), PartitionMemoryAccess>,
    ) -> Self {
        Self {
            addresses,
            allocas: Arc::from(allocas),
            accesses_by_block,
            phis_by_block,
            defs_by_partition,
            phis_by_partition,
            access_by_site,
        }
    }

    pub fn try_get_address(&self, value: SsaValueId) -> Option<&PartitionedAddress> {
        self.addresses.get(&value)
    }

    pub fn try_get_access(
        &self,
        block: BlockId,
        operation_index: i32,
    ) -> Option<&PartitionMemoryAccess> {
        self.access_by_site.get(&(block, operation_index))
    }

    /// 沿分区 MemorySSA 的版本链向上精确回溯，寻找覆盖 `read_interval` 的唯一到达存储。
    pub fn query_reaching_store(
        &self,
        partition: MemoryPartitionKey,
        start_version: i32,
        read_interval: ByteInterval,
        max_depth: i32,
    ) -> ReachingStoreQueryResult {
        if read_interval.is_unknown || start_version <= 0 {
            return ReachingStoreQueryResult {
                status: ReachingStoreStatus::None,
                store: None,
                slice_byte_offset: 0,
            };
        }

        let defs = self.defs_by_partition.get(&partition);
        let phis = self.phis_by_partition.get(&partition);
        let mut visited: IndexSet<i32> = IndexSet::new();
        self.walk_reaching(
            start_version,
            0,
            max_depth,
            read_interval,
            defs,
            phis,
            &mut visited,
        )
    }

    fn walk_reaching(
        &self,
        version: i32,
        depth: i32,
        max_depth: i32,
        read_interval: ByteInterval,
        defs: Option<&IndexMap<i32, PartitionMemoryAccess>>,
        phis: Option<&IndexMap<i32, PartitionMemoryPhi>>,
        visited: &mut IndexSet<i32>,
    ) -> ReachingStoreQueryResult {
        let none_result = ReachingStoreQueryResult {
            status: ReachingStoreStatus::None,
            store: None,
            slice_byte_offset: 0,
        };
        if version <= 0 || depth >= max_depth || !visited.insert(version) {
            return none_result;
        }

        if let Some(def) = defs.and_then(|defs| defs.get(&version)) {
            if matches!(
                def.kind,
                PartitionAccessKind::CallClobber | PartitionAccessKind::FenceClobber
            ) {
                if def.interval.overlaps(read_interval) {
                    return ReachingStoreQueryResult {
                        status: ReachingStoreStatus::ClobberedOrAmbiguous,
                        store: Some(def.clone()),
                        slice_byte_offset: 0,
                    };
                }

                return self.walk_reaching(
                    def.version_in,
                    depth + 1,
                    max_depth,
                    read_interval,
                    defs,
                    phis,
                    visited,
                );
            }

            if def.kind == PartitionAccessKind::Store {
                if def.interval.exact_match(read_interval) {
                    return ReachingStoreQueryResult {
                        status: ReachingStoreStatus::Exact,
                        store: Some(def.clone()),
                        slice_byte_offset: 0,
                    };
                }

                if def.interval.covers(read_interval) {
                    return ReachingStoreQueryResult {
                        status: ReachingStoreStatus::CoveringSlice,
                        store: Some(def.clone()),
                        slice_byte_offset: read_interval.start - def.interval.start,
                    };
                }

                if def.interval.overlaps(read_interval) {
                    // 部分重叠（如联合体成员写入只覆盖了一半字节）：严格终止，不伪造完整前递。
                    return ReachingStoreQueryResult {
                        status: ReachingStoreStatus::ClobberedOrAmbiguous,
                        store: Some(def.clone()),
                        slice_byte_offset: 0,
                    };
                }

                // 完全不相交的写入（相邻字段）：安全穿透继续沿版本链向上找。
                return self.walk_reaching(
                    def.version_in,
                    depth + 1,
                    max_depth,
                    read_interval,
                    defs,
                    phis,
                    visited,
                );
            }

            return self.walk_reaching(
                def.version_in,
                depth + 1,
                max_depth,
                read_interval,
                defs,
                phis,
                visited,
            );
        }

        if let Some(phi) = phis.and_then(|phis| phis.get(&version)) {
            // 仅当所有前驱输入解析到同一个精确存储（同一 SSA 值）时，跨汇合点前递才成立。
            let mut agreed: Option<ReachingStoreQueryResult> = None;
            for (_, pred_version) in phi.inputs.iter() {
                if *pred_version == version {
                    continue;
                }

                let branch = self.walk_reaching(
                    *pred_version,
                    depth + 1,
                    max_depth,
                    read_interval,
                    defs,
                    phis,
                    visited,
                );
                if !matches!(
                    branch.status,
                    ReachingStoreStatus::Exact | ReachingStoreStatus::CoveringSlice
                ) || branch.store.is_none()
                {
                    return ReachingStoreQueryResult {
                        status: ReachingStoreStatus::ClobberedOrAmbiguous,
                        store: None,
                        slice_byte_offset: 0,
                    };
                }

                match &agreed {
                    None => agreed = Some(branch),
                    Some(current) => {
                        if current.status != branch.status
                            || current.slice_byte_offset != branch.slice_byte_offset
                            || current.store.as_ref().map(|store| store.value)
                                != branch.store.as_ref().map(|store| store.value)
                        {
                            return ReachingStoreQueryResult {
                                status: ReachingStoreStatus::ClobberedOrAmbiguous,
                                store: None,
                                slice_byte_offset: 0,
                            };
                        }
                    }
                }
            }

            return agreed.unwrap_or(none_result);
        }

        none_result
    }

    pub fn build(
        method: &SsaMethod,
        graph: &ControlFlowGraph,
        dominance: &DominanceInfo,
    ) -> BytePartitionedMemorySsa {
        let (addresses, allocas) = Self::analyze_addresses_and_allocas(method, graph, dominance);
        let (raw_by_block, def_blocks_by_partition) =
            Self::classify_operations(method, graph, &addresses);

        // 对每个有写入的分区在支配边界上放置 MemoryPhi
        let mut phi_slots: IndexMap<(BlockId, MemoryPartitionKey), (i32, IndexMap<BlockId, i32>)> =
            IndexMap::new();
        for (partition, def_blocks) in &def_blocks_by_partition {
            if def_blocks.is_empty() {
                continue;
            }

            let mut worklist: VecDeque<BlockId> = def_blocks.iter().copied().collect();
            let mut queued: IndexSet<BlockId> = def_blocks.clone();
            let mut placed: IndexSet<BlockId> = IndexSet::new();
            while let Some(current) = worklist.pop_front() {
                let Some(frontier) = dominance.dominance_frontiers().get(&current).cloned() else {
                    continue;
                };

                for df in frontier {
                    if !graph.reachable().contains(&df) || !placed.insert(df) {
                        continue;
                    }

                    phi_slots.insert((df, *partition), (0, IndexMap::new()));
                    if queued.insert(df) {
                        worklist.push_back(df);
                    }
                }
            }
        }

        let mut state = RenameState {
            graph,
            raw_by_block: &raw_by_block,
            phi_slots: &mut phi_slots,
            next_version: IndexMap::new(),
            stacks: IndexMap::new(),
            defs_by_partition: IndexMap::new(),
            phis_by_partition: IndexMap::new(),
            access_by_site: IndexMap::new(),
            final_accesses_by_block: IndexMap::new(),
            all_partitions: def_blocks_by_partition.keys().copied().collect(),
        };
        for partition in state.all_partitions.clone() {
            state.next_version.insert(partition, 1);
            state.stacks.insert(partition, vec![0]);
            state.defs_by_partition.insert(partition, IndexMap::new());
            state.phis_by_partition.insert(partition, IndexMap::new());
        }

        // 沿支配树执行单遍 O(N) 重命名，为每个分区赋予 SSA 内存版本号。
        // 显式栈迭代遍历支配树（避免深链 CFG 递归重命名栈溢出）。
        if graph.reachable().contains(&method.entry_block) {
            let mut rename_stack: Vec<(
                BlockId,
                Vec<MemoryPartitionKey>,
                Option<Arc<[BlockId]>>,
                usize,
            )> = Vec::new();
            let pushed = state.enter_rename_block(method.entry_block);
            let children = dominance.dominator_tree().get(&method.entry_block).cloned();
            rename_stack.push((method.entry_block, pushed, children, 0));
            while let Some((block_id, pushed, children, mut next_child)) = rename_stack.pop() {
                // NOTE(port): C# checks DecompilerCancellation here (ambient);
                // explicit-token wiring happens at the pipeline layer.
                let mut next_reachable: Option<BlockId> = None;
                if let Some(children) = children.as_ref() {
                    while next_child < children.len() {
                        let candidate = children[next_child];
                        next_child += 1;
                        if graph.reachable().contains(&candidate) {
                            next_reachable = Some(candidate);
                            break;
                        }
                    }
                }

                if let Some(child) = next_reachable {
                    rename_stack.push((block_id, pushed, children, next_child));
                    let child_pushed = state.enter_rename_block(child);
                    let child_children = dominance.dominator_tree().get(&child).cloned();
                    rename_stack.push((child, child_pushed, child_children, 0));
                } else {
                    for partition in pushed.iter().rev() {
                        state.stacks.get_mut(partition).unwrap().pop();
                    }
                }
            }
        }

        let RenameState {
            phi_slots,
            defs_by_partition,
            phis_by_partition,
            access_by_site,
            final_accesses_by_block,
            ..
        } = state;

        let mut phis_by_block_builder: IndexMap<BlockId, Vec<PartitionMemoryPhi>> = IndexMap::new();
        let mut phis_by_partition = phis_by_partition;
        for ((block_id, partition), (version_out, inputs)) in phi_slots.iter_mut() {
            let block_id = *block_id;
            let partition = *partition;
            let version_out = *version_out;
            if version_out <= 0 {
                continue;
            }

            let inputs = std::mem::take(inputs);
            let mut sorted_inputs: Vec<(BlockId, i32)> = inputs.into_iter().collect();
            sorted_inputs.sort_by_key(|pair| pair.0.0);
            let phi = PartitionMemoryPhi {
                block: block_id,
                partition,
                version_out,
                inputs: Arc::from(sorted_inputs),
            };
            phis_by_block_builder
                .entry(block_id)
                .or_default()
                .push(phi.clone());
            phis_by_partition
                .entry(partition)
                .or_default()
                .insert(version_out, phi);
        }

        BytePartitionedMemorySsa::new(
            addresses,
            allocas,
            final_accesses_by_block,
            phis_by_block_builder
                .into_iter()
                .map(|(key, value)| (key, Arc::from(value)))
                .collect(),
            defs_by_partition,
            phis_by_partition,
            access_by_site,
        )
    }

    fn analyze_addresses_and_allocas(
        method: &SsaMethod,
        graph: &ControlFlowGraph,
        dominance: &DominanceInfo,
    ) -> (
        IndexMap<SsaValueId, PartitionedAddress>,
        Vec<DynamicAllocaSite>,
    ) {
        let mut addresses: IndexMap<SsaValueId, PartitionedAddress> = IndexMap::new();
        let mut allocas: Vec<DynamicAllocaSite> = Vec::new();
        let mut next_alloca_id: i32 = 1;

        // 1. 种子：入口值（sp#0 / x29 -> StaticFrame，托管引用/数组形参 -> HeapObject/Array）
        for (id, value) in &method.values {
            if value.version == 0 && Self::is_stack_pointer_name(Some(&value.variable)) {
                addresses.insert(
                    *id,
                    PartitionedAddress {
                        partition: MemoryPartitionKey::frame(),
                        offset: 0,
                        has_constant_offset: true,
                    },
                );
            } else if value.version == 0 && Self::is_array_constraint(&value.ty) {
                addresses.insert(
                    *id,
                    PartitionedAddress {
                        partition: MemoryPartitionKey::array_of(id.0),
                        offset: 0,
                        has_constant_offset: true,
                    },
                );
            } else if value.version == 0
                && matches!(value.ty, TypeConstraint::ManagedReference { .. })
            {
                addresses.insert(
                    *id,
                    PartitionedAddress {
                        partition: MemoryPartitionKey::heap(id.0),
                        offset: 0,
                        has_constant_offset: true,
                    },
                );
            }
        }

        // 2. 按支配树先序显式栈收集遍历顺序（再做三轮收敛回边 Phi）
        let mut order: Vec<BlockId> = Vec::new();
        if graph.reachable().contains(&method.entry_block) {
            let mut pending: Vec<BlockId> = vec![method.entry_block];
            while let Some(current) = pending.pop() {
                order.push(current);
                if let Some(children) = dominance.dominator_tree().get(&current) {
                    for child in children.iter().rev() {
                        if graph.reachable().contains(child) {
                            pending.push(*child);
                        }
                    }
                }
            }
        }

        let mut alloca_by_op: IndexMap<OperationId, i32> = IndexMap::new();

        for _pass in 0..3 {
            let mut changed = false;
            for block_id in &order {
                let Some(block) = method.blocks.get(block_id) else {
                    continue;
                };

                for op in block.operations.iter() {
                    if op.outputs.is_empty() {
                        continue;
                    }

                    let output = op.outputs[0];
                    let mut derived: Option<PartitionedAddress> = None;

                    match op.opcode {
                        MachineOpcode::Copy => {
                            if op.inputs.len() == 1
                                && let Some(copied) = addresses.get(&op.inputs[0]).copied()
                            {
                                derived = Some(copied);
                            }
                        }
                        MachineOpcode::Add | MachineOpcode::Subtract => {
                            if op.inputs.len() == 2 {
                                let lhs = addresses.get(&op.inputs[0]).copied();
                                let (rhs_const, rhs_delta) =
                                    match Self::try_constant_int64(method, op.inputs[1]) {
                                        Some(delta) => (true, delta),
                                        None => (false, 0),
                                    };
                                if let Some(lhs) = lhs
                                    && rhs_const
                                    && lhs.has_constant_offset
                                {
                                    let delta = if op.opcode == MachineOpcode::Add {
                                        rhs_delta
                                    } else {
                                        rhs_delta.wrapping_neg()
                                    };
                                    derived = Some(PartitionedAddress {
                                        partition: lhs.partition,
                                        offset: lhs.offset.wrapping_add(delta),
                                        has_constant_offset: lhs.has_constant_offset,
                                    });
                                } else if op.opcode == MachineOpcode::Subtract
                                    && let Some(lhs) = lhs
                                    && matches!(
                                        lhs.partition.kind,
                                        MemoryPartitionKind::StaticFrame
                                            | MemoryPartitionKind::DynamicAlloca
                                    )
                                    && !rhs_const
                                    && method.values.get(&output).is_some_and(|out_val| {
                                        Self::is_stack_pointer_name(Some(&out_val.variable))
                                    })
                                {
                                    // 动态栈分配：sp_new = sp_prev - dynamicSize（绝不放弃整方法！）
                                    let site_id = match alloca_by_op.get(&op.source_operation) {
                                        Some(site_id) => *site_id,
                                        None => {
                                            let site_id = next_alloca_id;
                                            next_alloca_id += 1;
                                            alloca_by_op.insert(op.source_operation, site_id);
                                            allocas.push(DynamicAllocaSite {
                                                site_id,
                                                block: *block_id,
                                                operation: op.source_operation,
                                                result_pointer: output,
                                                size_value: Some(op.inputs[1]),
                                                base_pointer: Some(op.inputs[0]),
                                            });
                                            site_id
                                        }
                                    };

                                    derived = Some(PartitionedAddress {
                                        partition: MemoryPartitionKey::alloca(site_id),
                                        offset: 0,
                                        has_constant_offset: true,
                                    });
                                } else if let Some(lhs) = lhs {
                                    derived = Some(PartitionedAddress {
                                        partition: lhs.partition,
                                        offset: 0,
                                        has_constant_offset: false,
                                    });
                                }
                            }
                        }
                        MachineOpcode::Phi => {
                            if !op.phi_inputs.is_empty() {
                                let mut merged: Option<PartitionedAddress> = None;
                                let mut compatible = true;
                                for input in op.phi_inputs.iter() {
                                    if input.value == output {
                                        continue;
                                    }

                                    let Some(candidate) = addresses.get(&input.value).copied()
                                    else {
                                        compatible = false;
                                        break;
                                    };

                                    match &mut merged {
                                        None => merged = Some(candidate),
                                        Some(current) => {
                                            if current.partition != candidate.partition {
                                                compatible = false;
                                                break;
                                            } else if !current.has_constant_offset
                                                || !candidate.has_constant_offset
                                                || current.offset != candidate.offset
                                            {
                                                current.offset = 0;
                                                current.has_constant_offset = false;
                                            }
                                        }
                                    }
                                }

                                if compatible && merged.is_some() {
                                    derived = merged;
                                }
                            }
                        }
                        MachineOpcode::Call | MachineOpcode::Load => {
                            if let Some(out_info) = method.values.get(&output) {
                                if Self::is_array_constraint(&out_info.ty) {
                                    derived = Some(PartitionedAddress {
                                        partition: MemoryPartitionKey::array_of(output.0),
                                        offset: 0,
                                        has_constant_offset: true,
                                    });
                                } else if matches!(
                                    out_info.ty,
                                    TypeConstraint::ManagedReference { .. }
                                ) {
                                    derived = Some(PartitionedAddress {
                                        partition: MemoryPartitionKey::heap(output.0),
                                        offset: 0,
                                        has_constant_offset: true,
                                    });
                                } else if op.memory_region == Some(MemoryRegion::Global) {
                                    derived = Some(PartitionedAddress {
                                        partition: MemoryPartitionKey::read_only_data(),
                                        offset: 0,
                                        has_constant_offset: false,
                                    });
                                } else if op.memory_region == Some(MemoryRegion::StaticField) {
                                    derived = Some(PartitionedAddress {
                                        partition: MemoryPartitionKey::statics(output.0),
                                        offset: 0,
                                        has_constant_offset: true,
                                    });
                                }
                            }
                        }
                        _ => {}
                    }

                    if let Some(next) = derived
                        && addresses.get(&output).copied() != Some(next)
                    {
                        addresses.insert(output, next);
                        changed = true;
                    }
                }
            }

            if !changed {
                break;
            }
        }

        (addresses, allocas)
    }

    fn classify_operations(
        method: &SsaMethod,
        graph: &ControlFlowGraph,
        addresses: &IndexMap<SsaValueId, PartitionedAddress>,
    ) -> (
        IndexMap<BlockId, Vec<PartitionMemoryAccess>>,
        IndexMap<MemoryPartitionKey, IndexSet<BlockId>>,
    ) {
        let mut by_block: IndexMap<BlockId, Vec<PartitionMemoryAccess>> = IndexMap::new();
        let mut def_blocks: IndexMap<MemoryPartitionKey, IndexSet<BlockId>> = IndexMap::new();

        for block_id in graph.reachable().clone() {
            let Some(block) = method.blocks.get(&block_id) else {
                continue;
            };

            let mut list: Vec<PartitionMemoryAccess> = Vec::new();
            for (index, op) in block.operations.iter().enumerate() {
                if op.opcode == MachineOpcode::Load {
                    let (partition, interval) =
                        Self::resolve_memory_access(method, op, addresses, false);
                    list.push(PartitionMemoryAccess {
                        block: block_id,
                        operation_index: index as i32,
                        operation_id: op.source_operation,
                        address: op.address,
                        kind: PartitionAccessKind::Load,
                        partition,
                        interval,
                        value: op.outputs.first().copied(),
                        secondary_value: op.outputs.get(1).copied(),
                        version_in: 0,
                        version_out: 0,
                    });
                } else if op.opcode == MachineOpcode::Store {
                    let (partition, interval) =
                        Self::resolve_memory_access(method, op, addresses, true);
                    let (primary, secondary) = Self::extract_stored_values(op);
                    list.push(PartitionMemoryAccess {
                        block: block_id,
                        operation_index: index as i32,
                        operation_id: op.source_operation,
                        address: op.address,
                        kind: PartitionAccessKind::Store,
                        partition,
                        interval,
                        value: primary,
                        secondary_value: secondary,
                        version_in: 0,
                        version_out: 0,
                    });
                    def_blocks.entry(partition).or_default().insert(block_id);
                } else if matches!(op.opcode, MachineOpcode::Call | MachineOpcode::TailCall) {
                    let partition = MemoryPartitionKey::unknown_any();
                    list.push(PartitionMemoryAccess {
                        block: block_id,
                        operation_index: index as i32,
                        operation_id: op.source_operation,
                        address: op.address,
                        kind: PartitionAccessKind::CallClobber,
                        partition,
                        interval: ByteInterval::ANY,
                        value: None,
                        secondary_value: None,
                        version_in: 0,
                        version_out: 0,
                    });
                    def_blocks.entry(partition).or_default().insert(block_id);
                } else if op.opcode == MachineOpcode::Opaque && Self::is_memory_fence_opcode(op) {
                    let partition = MemoryPartitionKey::unknown_any();
                    list.push(PartitionMemoryAccess {
                        block: block_id,
                        operation_index: index as i32,
                        operation_id: op.source_operation,
                        address: op.address,
                        kind: PartitionAccessKind::FenceClobber,
                        partition,
                        interval: ByteInterval::ANY,
                        value: None,
                        secondary_value: None,
                        version_in: 0,
                        version_out: 0,
                    });
                    def_blocks.entry(partition).or_default().insert(block_id);
                }
            }

            if !list.is_empty() {
                by_block.insert(block_id, list);
            }
        }

        // 所有曾被 Load 访问但从未显式 Store 的分区也加入键集，保证 CallClobber 能正确传播版本号
        for list in by_block.values() {
            for access in list {
                def_blocks.entry(access.partition).or_default();
            }
        }

        (by_block, def_blocks)
    }

    fn resolve_memory_access(
        method: &SsaMethod,
        op: &SsaOperation,
        addresses: &IndexMap<SsaValueId, PartitionedAddress>,
        is_store: bool,
    ) -> (MemoryPartitionKey, ByteInterval) {
        let width = Self::infer_byte_width(method, op, is_store);
        let mut base_input: Option<SsaValueId> = op.inputs.first().copied();
        let mut extra_offset: i64 = 0;
        let mut has_extra_offset = true;

        // 常见 ARM64 访存操作数形式：Load(base[, offset]) / Store(value, base[, offset]) 或 Store(v1, v2, base[, offset])
        if is_store {
            if op.inputs.len() >= 2 && addresses.contains_key(&op.inputs[1]) {
                base_input = Some(op.inputs[1]);
                if op.inputs.len() >= 3 {
                    has_extra_offset =
                        Self::try_constant_int64(method, op.inputs[2]).is_some_and(|value| {
                            extra_offset = value;
                            true
                        });
                }
            } else if op.inputs.len() >= 3 && addresses.contains_key(&op.inputs[2]) {
                base_input = Some(op.inputs[2]);
                if op.inputs.len() >= 4 {
                    has_extra_offset =
                        Self::try_constant_int64(method, op.inputs[3]).is_some_and(|value| {
                            extra_offset = value;
                            true
                        });
                }
            } else if op.inputs.len() >= 2 {
                base_input = Some(op.inputs[1]);
                has_extra_offset = op.inputs.len() < 3
                    || Self::try_constant_int64(method, op.inputs[2]).is_some_and(|value| {
                        extra_offset = value;
                        true
                    });
            }
        } else if op.inputs.len() >= 2 {
            has_extra_offset =
                Self::try_constant_int64(method, op.inputs[1]).is_some_and(|value| {
                    extra_offset = value;
                    true
                });
        }

        if let Some(attr_offset_text) = op
            .attributes
            .as_ref()
            .and_then(|attributes| attributes.get("offset"))
            && let Ok(attr_offset) = attr_offset_text.trim().parse::<i64>()
        {
            extra_offset = extra_offset.wrapping_add(attr_offset);
        }

        if let Some(base_id) = base_input
            && let Some(resolved) = addresses.get(&base_id).copied()
        {
            let interval = if resolved.has_constant_offset && has_extra_offset {
                ByteInterval::new(resolved.offset.wrapping_add(extra_offset), width)
            } else {
                ByteInterval::ANY
            };
            return (resolved.partition, interval);
        }

        let fallback_partition = match op.memory_region {
            Some(MemoryRegion::Stack) => MemoryPartitionKey::frame(),
            Some(MemoryRegion::ObjectField) => {
                MemoryPartitionKey::heap(base_input.map(|id| id.0).unwrap_or(0))
            }
            Some(MemoryRegion::StaticField) => {
                MemoryPartitionKey::statics(base_input.map(|id| id.0).unwrap_or(0))
            }
            Some(MemoryRegion::Global) => MemoryPartitionKey::read_only_data(),
            _ => MemoryPartitionKey::unknown_any(),
        };
        (fallback_partition, ByteInterval::ANY)
    }

    fn extract_stored_values(op: &SsaOperation) -> (Option<SsaValueId>, Option<SsaValueId>) {
        if op.inputs.len() >= 4
            && ssa_attribute(op, "mnemonic")
                .is_some_and(|mnemonic| mnemonic.to_lowercase().starts_with("stp"))
        {
            (Some(op.inputs[0]), Some(op.inputs[1]))
        } else if !op.inputs.is_empty() {
            (Some(op.inputs[0]), None)
        } else {
            (None, None)
        }
    }

    fn infer_byte_width(method: &SsaMethod, op: &SsaOperation, is_store: bool) -> i32 {
        if let Some(attributes) = op.attributes.as_ref()
            && let Some(width_text) = attributes.get("width")
            && let Ok(bits) = width_text.trim().parse::<i32>()
            && bits >= 8
        {
            return bits / 8;
        }

        if let Some(mnemonic) = ssa_attribute(op, "mnemonic") {
            let lower = mnemonic.to_lowercase();
            if lower.starts_with("ldrb") || lower.starts_with("strb") || lower.starts_with("ldrsb")
            {
                return 1;
            }

            if lower.starts_with("ldrh") || lower.starts_with("strh") || lower.starts_with("ldrsh")
            {
                return 2;
            }

            if lower.starts_with("ldrsw") {
                return 4;
            }

            if lower.starts_with("ldp") || lower.starts_with("stp") {
                let sample = if is_store {
                    op.inputs.first().copied()
                } else {
                    op.outputs.first().copied()
                };
                if let Some(value) =
                    sample.and_then(|id| method.values.get(&id).filter(|value| value.width > 0))
                {
                    return std::cmp::max(8, (value.width / 8) * 2);
                }

                return 16;
            }
        }

        let value_id = if is_store {
            op.inputs.first().copied()
        } else {
            op.outputs.first().copied()
        };
        if let Some(info) =
            value_id.and_then(|id| method.values.get(&id).filter(|value| value.width >= 8))
        {
            return info.width / 8;
        }

        8
    }

    fn try_constant_int64(method: &SsaMethod, id: SsaValueId) -> Option<i64> {
        method
            .values
            .get(&id)
            .and_then(|info| info.constant)
            .map(|raw| raw as i64)
    }

    fn is_array_constraint(ty: &TypeConstraint) -> bool {
        matches!(ty, TypeConstraint::ManagedReference { ty: Some(type_key), .. } if type_key.name.ends_with("[]"))
    }

    fn is_stack_pointer_name(variable: Option<&str>) -> bool {
        variable.is_some_and(|variable| {
            variable.eq_ignore_ascii_case("sp")
                || variable.eq_ignore_ascii_case("x29")
                || variable.eq_ignore_ascii_case("fp")
        })
    }

    fn is_memory_fence_opcode(op: &SsaOperation) -> bool {
        ssa_attribute(op, "mnemonic").is_some_and(|mnemonic| {
            let lower = mnemonic.to_lowercase();
            lower.starts_with("dmb")
                || lower.starts_with("dsb")
                || lower.starts_with("isb")
                || lower.starts_with("ldar")
                || lower.starts_with("stlr")
        })
    }
}

struct RenameState<'a> {
    graph: &'a ControlFlowGraph,
    raw_by_block: &'a IndexMap<BlockId, Vec<PartitionMemoryAccess>>,
    phi_slots: &'a mut IndexMap<(BlockId, MemoryPartitionKey), (i32, IndexMap<BlockId, i32>)>,
    next_version: IndexMap<MemoryPartitionKey, i32>,
    stacks: IndexMap<MemoryPartitionKey, Vec<i32>>,
    defs_by_partition: IndexMap<MemoryPartitionKey, IndexMap<i32, PartitionMemoryAccess>>,
    phis_by_partition: IndexMap<MemoryPartitionKey, IndexMap<i32, PartitionMemoryPhi>>,
    access_by_site: IndexMap<(BlockId, i32), PartitionMemoryAccess>,
    final_accesses_by_block: IndexMap<BlockId, Arc<[PartitionMemoryAccess]>>,
    all_partitions: Vec<MemoryPartitionKey>,
}

impl<'a> RenameState<'a> {
    fn peek(&self, partition: MemoryPartitionKey) -> i32 {
        self.stacks
            .get(&partition)
            .and_then(|stack| stack.last().copied())
            .unwrap_or(0)
    }

    fn push_new(&mut self, partition: MemoryPartitionKey) -> i32 {
        if !self.stacks.contains_key(&partition) {
            self.stacks.insert(partition, vec![0]);
            self.next_version.insert(partition, 1);
            self.defs_by_partition.entry(partition).or_default();
            self.phis_by_partition.entry(partition).or_default();
        }

        let version = *self.next_version.entry(partition).or_insert(1);
        self.next_version.insert(partition, version + 1);
        self.stacks.get_mut(&partition).unwrap().push(version);
        version
    }

    fn enter_rename_block(&mut self, block_id: BlockId) -> Vec<MemoryPartitionKey> {
        let mut pushed: Vec<MemoryPartitionKey> = Vec::new();

        // 1. 给本块头部的 MemoryPhi 分配新版本号
        for partition in self.all_partitions.clone() {
            if self.phi_slots.contains_key(&(block_id, partition)) {
                let version = self.push_new(partition);
                let slot = self.phi_slots.get_mut(&(block_id, partition)).unwrap();
                slot.0 = version;
                pushed.push(partition);
            }
        }

        // 2. 重命名本块内的加载、存储与 clobber
        if let Some(raw_ops) = self.raw_by_block.get(&block_id).cloned()
            && !raw_ops.is_empty()
        {
            let mut builder: Vec<PartitionMemoryAccess> = Vec::with_capacity(raw_ops.len());
            for raw in raw_ops {
                if matches!(
                    raw.kind,
                    PartitionAccessKind::CallClobber | PartitionAccessKind::FenceClobber
                ) {
                    // Clobber 刷新所有可能别名的可变分区；仅当操作指定某精确区间时只推进对应分区。
                    let targets: Vec<MemoryPartitionKey> =
                        if raw.partition.kind == MemoryPartitionKind::Unknown {
                            self.all_partitions
                                .iter()
                                .copied()
                                .filter(|partition| !partition.is_immutable())
                                .collect()
                        } else {
                            self.all_partitions
                                .iter()
                                .copied()
                                .filter(|partition| partition.may_alias(raw.partition))
                                .collect()
                        };
                    let mut representative: Option<PartitionMemoryAccess> = None;
                    for target in targets {
                        let version_in = self.peek(target);
                        let version_out = self.push_new(target);
                        pushed.push(target);
                        let mut record = raw.clone();
                        record.partition = target;
                        record.version_in = version_in;
                        record.version_out = version_out;
                        self.defs_by_partition
                            .entry(target)
                            .or_default()
                            .insert(version_out, record.clone());
                        if representative.is_none() {
                            representative = Some(record);
                        }
                    }

                    if let Some(representative) = representative {
                        self.access_by_site
                            .insert((block_id, raw.operation_index), representative.clone());
                        builder.push(representative);
                    }
                } else if raw.kind == PartitionAccessKind::Store {
                    let version_in = self.peek(raw.partition);
                    let version_out = self.push_new(raw.partition);
                    pushed.push(raw.partition);
                    let mut record = raw.clone();
                    record.version_in = version_in;
                    record.version_out = version_out;
                    self.defs_by_partition
                        .entry(raw.partition)
                        .or_default()
                        .insert(version_out, record.clone());
                    self.access_by_site
                        .insert((block_id, raw.operation_index), record.clone());
                    builder.push(record);

                    // 未知基址存储同时保守刷新其余可变分区
                    if raw.partition.kind == MemoryPartitionKind::Unknown {
                        for other in self.all_partitions.clone() {
                            if other == raw.partition || other.is_immutable() {
                                continue;
                            }
                            let other_in = self.peek(other);
                            let other_out = self.push_new(other);
                            pushed.push(other);
                            let mut clobber = raw.clone();
                            clobber.kind = PartitionAccessKind::CallClobber;
                            clobber.partition = other;
                            clobber.interval = ByteInterval::ANY;
                            clobber.version_in = other_in;
                            clobber.version_out = other_out;
                            self.defs_by_partition
                                .entry(other)
                                .or_default()
                                .insert(other_out, clobber);
                        }
                    }
                } else {
                    let version_in = self.peek(raw.partition);
                    let mut record = raw.clone();
                    record.version_in = version_in;
                    record.version_out = version_in;
                    self.access_by_site
                        .insert((block_id, raw.operation_index), record.clone());
                    builder.push(record);
                }
            }

            self.final_accesses_by_block
                .insert(block_id, Arc::from(builder));
        }

        // 3. 填充后继块中 MemoryPhi 来自本前驱块的输入版本号
        for successor in self.graph.successors_of(block_id).to_vec() {
            for partition in self.all_partitions.clone() {
                let peeked = self.peek(partition);
                if let Some(slot) = self.phi_slots.get_mut(&(successor, partition)) {
                    slot.1.insert(block_id, peeked);
                }
            }
        }

        pushed
    }
}
