//! Port of `Khymics.Decompiler/Semantics/FullySharedValueFolding.cs`（编排骨架；
//! partial 的 `FullySharedValueFolding.Allocations.cs` 属 F7，本文件只保留中心类型）。
//!
//! 完整泛型共享里开放 `T` 的值不进寄存器，本机代码只拿着指向它的「数据指针」：
//! 局部与 IL 栈上的临时量是 `alloca(il2cpp_codegen_sizeof(T))`；T 形参是指向值的指针；
//! 数组元素是 `arr + kIl2CppSizeOfArray + i * element_size`；返回值是隐藏的 `il2cppRetVal`。
//! 这里把每个数据指针换回它指的那个值，再把搬运/清零/装箱换成赋值、`default`、值本身、`return`。
//! 一个栈槽只要还有一处用法认不出，这个槽整个不动。
//!
//! 已移植：`Apply` 编排序列（前导门、非共享清理分支、16 轮 `Shape::plan` 不动点）、
//! `DropDeadFakeBoxBuffers` 公开入口、`DropDeadFakeBoxAllocations` 全家
//! （`IsFakeBoxAlignedAmount`/`TryPeelLinearSize`/`DropDeadFakeBoxSizeTemps`/`IsPureFakeBoxTemp`）、
//! `ForwardSpilledAllocations`（436–706 行）、`ForwardBranchPassedSlots`（715–1064 行）、
//! `IsDynamicStackAllocation`/`AlignedDynamicAmount`/`Peel`/`ValueTypeTest`
//! （1067–1129、3491–3532 行），以及 `Shape` 主体（1168–3533 行：`Pointer` 七种 +
//! `RawPointer`、`Plan`/`Rewrite`/`RewriteUse`/`Resolve`/`Read`/`Write`、
//! `BranchPassedValue`/`OnlyPassesValues`/`OnlyConvertsObjects`/`PassingCopy`、
//! `TryCopy`/`TryTypeOfSize`/`TokenType`/`FrameStore` 收集、`PhiIsStable`、
//! `TryElement`、`UnmanagedRawPointer`/`MakeUnsafe*` 等；`NameAllocations` 一轮在
//! F7 的 Allocations partial 中接线，见该文件）。
//! `Tracing`（IL2CPP_TRACE_SHARED_VALUES）日志省略，pair 的 `ReferenceEquals`
//! 以结构等价近似——见各函数内注。
//! NOTE(port): `SemanticDump::Expression` 尚未移植（只有 `SemanticDump::Type`），
//! C# 按 dump 文本比对之处（`SameToken`/`SameValue`）以 `Debug` 格式近似，见各内注。
//! NOTE(port): C# 的 `(layout as IInstanceFieldLookup)` 在 Rust 侧无从下转
//! （`apply` 只持有 `&dyn IStaticFieldLookup`），见 `Shape::instance_lookup`；
//! 精确缺口签名：`apply(method, layout: Option<&dyn IStaticFieldLookup>,
//! instances: Option<&dyn IInstanceFieldLookup>,
//! stack_parameters: Option<&HashMap<i64, Arc<SemanticExpression>>>)`。
//! 跨族约定：F7 `FullySharedValueFolding.Allocations` partial 的 `IsDynamicStackAllocation`
//! 在 ValueBoxFolding 中按签名引用（见该文件 is_dynamic_stack_allocation 的 NOTE）。

use std::collections::HashMap as StdHashMap;
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, ConstValue, InlinedAccessorKind, ManagedArrayType, MemoryRegion, SemanticBlock,
    SemanticExpression, SemanticExpressionKind, SemanticExpressionRewrite, SemanticExpressionWalk,
    SemanticIntrinsicKind, SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness,
    TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use crate::analysis::origins::linear_form::OriginRootKind;
use crate::analysis::origins::origin_analysis::AddressKind;
use crate::analysis::origins::origin_scope::OriginScope;

use super::access_path_folding::AccessPathFolding;
use super::address_form::AddressForm;
use super::async_await_plan::store_destination_index;
use super::fully_shared_value_folding_allocations::AllocShape;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_dominators::SemanticDominators;
use super::semantic_reachability::SemanticReachability;
use super::shared_generic_use_folding::SharedGenericUseFolding;
use super::writeback_folding::{ADDRESS_WRITEBACK, STORE_WRITEBACK};

use super::fully_shared_generic_abi::FullySharedGenericAbi;
use super::semantic_resolvers::{IInstanceFieldLookup, IStaticFieldLookup};

#[derive(Clone, Debug)]
pub struct FullySharedValueFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

impl FullySharedValueFoldingResult {
    pub fn new(method: SemanticMethod, folded: i32) -> Self {
        Self { method, folded }
    }
}

pub struct FullySharedValueFolding;

impl FullySharedValueFolding {
    /// `stack_parameters`：落在入口栈上的形参（相对入口 sp 的位移）。
    pub fn apply(
        method: SemanticMethod,
        layout: Option<&dyn IStaticFieldLookup>,
        stack_parameters: Option<&StdHashMap<i64, Arc<SemanticExpression>>>,
    ) -> FullySharedValueFoldingResult {
        if !super::pass_relevance::has(&method, super::pass_relevance::SHARED_GENERIC) {
            return FullySharedValueFoldingResult {
                method,
                folded: 0,
            };
        }
        let Some(layout) = layout else {
            return FullySharedValueFoldingResult::new(method, 0);
        };
        let Some(size_offset) = layout.class_stack_slot_size_displacement() else {
            return FullySharedValueFoldingResult::new(method, 0);
        };
        if size_offset <= 0 {
            return FullySharedValueFoldingResult::new(method, 0);
        }
        // The caller owns this map (pipeline, std hasher); internal maps are
        // FxHashMap. Convert once at the boundary - the map is small.
        let stack_parameters: Option<HashMap<i64, Arc<SemanticExpression>>> = stack_parameters
            .map(|parameters| parameters.iter().map(|(id, value)| (*id, value.clone())).collect());

        if !FullySharedGenericAbi::is_fully_shared_generic_method(&method.method) {
            // 非完全共享或闭合泛型实例化（如 Unity 6000.3/6000.4 的 AsyncTaskMethodBuilder.Start<Foo_d__N>）
            // 在调用 il2cpp_codegen_runtime_constrained_call 时仍会分配 Il2CppFakeBoxBuffer；
            // 一旦受限调用已折成托管调用，这里必须清掉残留的死 FakeBoxBuffer 分配及尺寸计算。
            let (cleaned, dropped_fake_boxes) =
                Self::drop_dead_fake_box_allocations(&method, layout, size_offset);
            return FullySharedValueFoldingResult::new(cleaned, dropped_fake_boxes);
        }

        let mut method = Self::forward_spilled_allocations(&method);
        method = Self::forward_branch_passed_slots(&method, layout);
        // NameAllocations 在 F7 的 Allocations partial 中（owned 签名），此处直接调用。
        method = Self::name_allocations(method, layout, size_offset);

        let mut shape = Shape::new(&method, layout, size_offset, stack_parameters.as_ref());
        let mut excluded: HashSet<i32> = HashSet::default();
        for _round in 0..16 {
            let plan_result = shape.plan(excluded.clone());
            if plan_result.leaked.is_empty() {
                let planned_method = if plan_result.folded == 0 {
                    method.clone()
                } else {
                    SemanticReachability::keep_reachable(&method, &plan_result.rewritten)
                };
                let (result_method, dropped_fake_boxes) =
                    Self::drop_dead_fake_box_allocations(&planned_method, layout, size_offset);
                return FullySharedValueFoldingResult::new(
                    result_method,
                    plan_result.folded + dropped_fake_boxes,
                );
            }
            excluded.extend(plan_result.leaked.iter().copied());
        }

        let (fallback_cleaned, fallback_dropped) =
            Self::drop_dead_fake_box_allocations(&method, layout, size_offset);
        FullySharedValueFoldingResult::new(fallback_cleaned, fallback_dropped)
    }

    /// 仅清理已失去活使用点的 `Il2CppFakeBoxBuffer` 动态栈分配（不触碰活跃 FGS 槽），
    /// 供早趟 `MethodInfoCallFolding` 刚折完受限调用后立即执行。
    pub fn drop_dead_fake_box_buffers(
        method: SemanticMethod,
        layout: Option<&dyn IStaticFieldLookup>,
    ) -> SemanticMethod {
        let Some(layout) = layout else {
            return method;
        };
        let Some(size_offset) = layout.class_stack_slot_size_displacement() else {
            return method;
        };
        if size_offset <= 0 {
            return method;
        }
        Self::drop_dead_fake_box_allocations(&method, layout, size_offset).0
    }

    /// C# `ForwardSpilledAllocations`（436–706 行）：alloca 数据指针溢出到帧上又读回的格，
    /// 读换回指针、删掉那次写。`Tracing`（IL2CPP_TRACE_SHARED_VALUES）不移植，仅省略日志。
    fn forward_spilled_allocations(method: &SemanticMethod) -> SemanticMethod {
        let definitions = SemanticDefinitions::collect(method);
        // 只赋值一次的局部集合。
        let mut write_counts: HashMap<i32, i32> = HashMap::default();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, .. } = &statement.kind else {
                    continue;
                };
                if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                    *write_counts.entry(*id).or_insert(0) += 1;
                }
            }
        }
        let assigned_once: HashSet<i32> = write_counts
            .iter()
            .filter(|(_, count)| **count == 1)
            .map(|(id, _)| *id)
            .collect();

        struct SpillSite {
            offset: i64,
            block: i32,
            index: usize,
            value: Arc<SemanticExpression>,
        }
        let mut stores: Vec<SpillSite> = Vec::new();
        let mut touched: HashMap<i64, i32> = HashMap::default();
        let mut escapes: HashSet<i64> = HashSet::default();
        let frame_form = |expression: &SemanticExpression| -> Option<i64> {
            let form = AddressForm::of(&Arc::new(expression.clone()), &definitions);
            form.is_frame().then_some(form.constant)
        };
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                if let SemanticStatementKind::StoreIntrinsic {
                    name,
                    arguments,
                    access_width,
                    ..
                } = &statement.kind
                    && matches!(name.as_ref(), "store.unknown" | "store.compound")
                    && let Some(destination) = store_destination_index(arguments)
                {
                    if let Some(mut offset) = frame_form(&arguments[destination]) {
                        if destination + 1 < arguments.len()
                            && let Some(known) =
                                SemanticConstants::try_int64(&arguments[destination + 1])
                        {
                            offset += known;
                        }
                        for lane in 0..destination {
                            *touched.entry(offset + (lane as i64) * 8).or_insert(0) += 1;
                        }
                        if destination == 1
                            && name.as_ref() == "store.unknown"
                            && matches!(access_width, 0 | 8)
                        {
                            let value = &arguments[0];
                            let spilled_local_ok = match &value.kind {
                                SemanticExpressionKind::Local { id, .. } => {
                                    assigned_once.contains(id)
                                }
                                _ => false,
                            };
                            if Self::is_dynamic_stack_allocation_with(value, &definitions)
                                || matches!(value.kind, SemanticExpressionKind::Constant { .. })
                                || spilled_local_ok
                            {
                                stores.push(SpillSite {
                                    offset,
                                    block: block.id,
                                    index,
                                    value: Arc::new(value.clone()),
                                });
                            }
                        }
                        for value in &arguments[..destination] {
                            if let Some(stored) = frame_form(value) {
                                escapes.insert(stored);
                            }
                        }
                    }
                }

                for node in SemanticExpressionWalk::all_statement(statement) {
                    let call_args: &[SemanticExpression] = match &node.kind {
                        SemanticExpressionKind::Call { arguments, .. } => arguments,
                        SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        } if name.starts_with("call.") => arguments,
                        _ => &[],
                    };
                    for argument in call_args {
                        if let Some(passed) = frame_form(argument) {
                            escapes.insert(passed);
                        }
                    }
                }
            }
        }

        let mut candidates: HashMap<i64, SpillSite> = HashMap::default();
        for site in stores {
            if touched.get(&site.offset).copied().unwrap_or(0) == 1
                && !escapes
                    .iter()
                    .any(|escaped| *escaped > site.offset - 16 && *escaped < site.offset + 8)
            {
                candidates.insert(site.offset, site);
            }
        }
        if candidates.is_empty() {
            return method.clone();
        }

        let dominators = SemanticDominators::compute(method);
        let mut reads: HashMap<i64, Vec<(i32, usize)>> = HashMap::default();
        let mut pair_lane0_parts: HashMap<i32, i32> = HashMap::default();
        let mut pair_lane1_parts: HashMap<i32, i32> = HashMap::default();
        let mut pair_other_parts: HashMap<i32, i32> = HashMap::default();
        let mut local_reads: HashMap<i32, i32> = HashMap::default();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let nodes: Vec<Arc<SemanticExpression>> =
                    if let SemanticStatementKind::Assign { target, value } = &statement.kind
                        && matches!(target.kind, SemanticExpressionKind::Local { .. })
                    {
                        SemanticExpressionWalk::all(Some(value))
                    } else {
                        SemanticExpressionWalk::all_statement(statement)
                    };
                for node in &nodes {
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } = &node.kind
                        && name.as_ref() == "load.compound_part"
                        && arguments.len() == 2
                        && let SemanticExpressionKind::Local { id: pair_id, .. } =
                            &arguments[0].kind
                    {
                        match SemanticConstants::try_int64(&arguments[1]) {
                            Some(0) => *pair_lane0_parts.entry(*pair_id).or_insert(0) += 1,
                            Some(1) => *pair_lane1_parts.entry(*pair_id).or_insert(0) += 1,
                            _ => *pair_other_parts.entry(*pair_id).or_insert(0) += 1,
                        }
                    }
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        *local_reads.entry(*id).or_insert(0) += 1;
                    }
                }
            }
        }

        let mut remove_offsets: HashSet<i64> = HashSet::default();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                let pair_target: Option<(i32, Arc<SemanticExpression>)> =
                    if let SemanticStatementKind::Assign { target, value } = &statement.kind
                        && matches!(target.kind, SemanticExpressionKind::Local { .. })
                        && matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.compound")
                    {
                        let tid = match &target.kind {
                            SemanticExpressionKind::Local { id, .. } => *id,
                            _ => unreachable!(),
                        };
                        Some((tid, value.clone()))
                    } else {
                        None
                    };
                for node in SemanticExpressionWalk::all_statement(statement) {
                    let SemanticExpressionKind::RuntimeIntrinsic {
                        name,
                        arguments,
                        access_width,
                        ..
                    } = &node.kind
                    else {
                        continue;
                    };
                    if !name.starts_with("load.") || arguments.is_empty() {
                        continue;
                    }
                    let Some(base) = frame_form(&arguments[0]) else {
                        continue;
                    };
                    let extra = if arguments.len() > 1 {
                        SemanticConstants::try_int64(&arguments[1]).unwrap_or(0)
                    } else {
                        0
                    };
                    let start = base + extra;
                    let width = if *access_width > 0 {
                        *access_width as i64
                    } else if name.as_ref() == "load.compound" {
                        16
                    } else {
                        8
                    };
                    let is_register_pair = name.as_ref() == "load.compound"
                        && width == 16
                        && arguments.len() <= 2
                        && pair_target.is_some()
                        && !matches!(
                            pair_target.as_ref().unwrap().1.ty,
                            TypeConstraint::ManagedValue { .. }
                        )
                        && definitions.contains_key(&pair_target.as_ref().unwrap().0)
                        && pair_other_parts
                            .get(&pair_target.as_ref().unwrap().0)
                            .copied()
                            .unwrap_or(0)
                            == 0;
                    // C# 要求 node 与 Assign.Value 同一引用；Rust 无引用同一性，用结构等价近似。
                    let is_pair_value = pair_target.as_ref().is_some_and(|(_, pair_value)| {
                        SemanticDefinitions::structurally_equal(pair_value, &node)
                    });
                    let is_register_pair = is_register_pair && is_pair_value;
                    let pair_id = pair_target.as_ref().map(|(id, _)| *id).unwrap_or(-1);
                    let lane0 = if is_register_pair {
                        pair_lane0_parts.get(&pair_id).copied().unwrap_or(0)
                    } else {
                        0
                    };
                    let lane1 = if is_register_pair {
                        pair_lane1_parts.get(&pair_id).copied().unwrap_or(0)
                    } else {
                        0
                    };
                    let direct_uses = if is_register_pair {
                        local_reads.get(&pair_id).copied().unwrap_or(0) - lane0 - lane1
                    } else {
                        0
                    };
                    let reads_low = is_register_pair && (direct_uses > 0 || lane0 > 0);
                    let reads_high = is_register_pair && lane1 > 0;
                    let overlapping: Vec<i64> = candidates
                        .keys()
                        .copied()
                        .filter(|offset| start < offset + 8 && *offset < start + width)
                        .collect();
                    for offset in overlapping {
                        if is_register_pair
                            && ((offset == start && !reads_low)
                                || (offset == start + 8 && !reads_high))
                        {
                            continue;
                        }
                        let exact = name.as_ref() == "load.unknown"
                            && start == offset
                            && matches!(access_width, 0 | 8);
                        let lane = is_register_pair && (offset == start || offset == start + 8);
                        if !exact && !lane {
                            remove_offsets.insert(offset);
                            continue;
                        }
                        reads.entry(offset).or_default().push((block.id, index));
                    }
                }
            }
        }
        for offset in &remove_offsets {
            candidates.remove(offset);
        }

        let to_remove: Vec<i64> = candidates
            .iter()
            .filter(|(offset, store)| match reads.get(*offset) {
                None => true,
                Some(list) => list.iter().any(|(read_block, read_index)| {
                    if *read_block == store.block {
                        *read_index <= store.index
                    } else {
                        !dominators.dominates(store.block, *read_block)
                    }
                }),
            })
            .map(|(offset, _)| *offset)
            .collect();
        for offset in to_remove {
            candidates.remove(&offset);
        }
        if candidates.is_empty() {
            return method.clone();
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for (index, statement) in block.statements.iter().enumerate() {
                if candidates
                    .values()
                    .any(|item| item.block == block.id && item.index == index)
                {
                    changed = true;
                    continue;
                }
                let mut next = SemanticExpressionRewrite::statement(
                    statement,
                    &|node: Arc<SemanticExpression>| -> Arc<SemanticExpression> {
                        if let SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        } = &node.kind
                            && name.as_ref() == "load.compound_part"
                            && arguments.len() == 2
                            && let Some(lane_index) = SemanticConstants::try_int64(&arguments[1])
                            && matches!(lane_index, 0 | 1)
                        {
                            let pair = Self::peel(&Arc::new(arguments[0].clone()), &definitions);
                            if let SemanticExpressionKind::RuntimeIntrinsic {
                                name: pair_name,
                                arguments: pair_args,
                                ..
                            } = &pair.kind
                                && pair_name.as_ref() == "load.compound"
                                && pair_args.len() <= 2
                                && let Some(pair_base) = frame_form(&pair_args[0])
                            {
                                let pair_extra = if pair_args.len() > 1 {
                                    SemanticConstants::try_int64(&pair_args[1]).unwrap_or(0)
                                } else {
                                    0
                                };
                                let pair_start = pair_base + pair_extra;
                                if let Some(spilled) =
                                    candidates.get(&(pair_start + lane_index * 8))
                                {
                                    return spilled.value.clone();
                                }
                                if lane_index == 1 && candidates.contains_key(&pair_start) {
                                    return Arc::new(SemanticExpression::new(
                                        SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                                            name: Arc::from("load.unknown"),
                                            arguments: Arc::from(vec![
                                                pair_args[0].clone(),
                                                SemanticExpression::constant(
                                                    khymics_core::ir::ConstValue::I64(
                                                        pair_extra + 8,
                                                    ),
                                                    TypeConstraint::Integer {
                                                        width: 64,
                                                        signedness:
                                                            khymics_core::ir::Signedness::Signed,
                                                        evidence: node.evidence.clone(),
                                                        is_character: false,
                                                        is_zero_literal: false,
                                                    },
                                                    node.evidence.clone(),
                                                ),
                                            ]),
                                            access: None,
                                            is_slot_address: false,
                                            access_width: 8,
                                            structure_return: None,
                                            calls_resolved_method: false,
                                            float_registers: Arc::from(Vec::new()),
                                            argument_registers: Arc::from(Vec::new()),
                                            usage_method: None,
                                            usage_field: None,
                                        },
                                        node.ty.clone(),
                                        node.evidence.clone(),
                                    ));
                                }
                            }
                        }
                        if let SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        } = &node.kind
                            && name.as_ref() == "load.unknown"
                            && !arguments.is_empty()
                            && let Some(base) = frame_form(&arguments[0])
                        {
                            let extra = if arguments.len() > 1 {
                                SemanticConstants::try_int64(&arguments[1]).unwrap_or(0)
                            } else {
                                0
                            };
                            if let Some(spilled) = candidates.get(&(base + extra)) {
                                return spilled.value.clone();
                            }
                        }
                        node
                    },
                    false,
                );
                if let SemanticStatementKind::Assign { target, value } = &next.kind
                    && matches!(target.kind, SemanticExpressionKind::Local { .. })
                    && !matches!(target.ty, TypeConstraint::ManagedValue { .. })
                    && let SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } = &value.kind
                    && name.as_ref() == "load.compound"
                    && arguments.len() <= 2
                    && let Some(base) = frame_form(&arguments[0])
                {
                    let extra = if arguments.len() > 1 {
                        SemanticConstants::try_int64(&arguments[1]).unwrap_or(0)
                    } else {
                        0
                    };
                    if let Some(spilled) = candidates.get(&(base + extra)) {
                        next = SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: target.clone(),
                                value: spilled.value.clone(),
                            },
                            evidence: next.evidence.clone(),
                        };
                    }
                }
                if next != *statement {
                    changed = true;
                }
                statements.push(next);
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        Arc::from(statements),
                        block.exception_successors.clone(),
                    ),
                );
            }
        }
        let blocks: Vec<SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| {
                rewritten
                    .get(&block.id)
                    .cloned()
                    .unwrap_or_else(|| block.clone())
            })
            .collect();
        AccessPathFolding::with_blocks(method, blocks)
    }

    /// C# `ForwardBranchPassedSlots`（715–1064 行）：往 T 形参传值的帧格形式换成局部。
    fn forward_branch_passed_slots(
        method: &SemanticMethod,
        layout: &dyn IStaticFieldLookup,
    ) -> SemanticMethod {
        let definitions = SemanticDefinitions::collect(method);
        let frame_form = |expression: &SemanticExpression| -> Option<i64> {
            let form = AddressForm::of(&Arc::new(expression.clone()), &definitions);
            form.is_frame().then_some(form.constant)
        };
        struct WriteSite {
            block: i32,
            index: usize,
            arguments: Arc<[SemanticExpression]>,
        }
        let mut writes: HashMap<i64, Vec<WriteSite>> = HashMap::default();
        let mut touched: HashMap<i64, i32> = HashMap::default();
        let mut escapes: HashSet<i64> = HashSet::default();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                if let SemanticStatementKind::StoreIntrinsic {
                    name,
                    arguments,
                    access_width,
                    ..
                } = &statement.kind
                    && matches!(name.as_ref(), "store.unknown" | "store.compound")
                    && let Some(destination) = store_destination_index(arguments)
                {
                    if let Some(mut offset) = frame_form(&arguments[destination]) {
                        if destination + 1 < arguments.len()
                            && let Some(known) =
                                SemanticConstants::try_int64(&arguments[destination + 1])
                        {
                            offset += known;
                        }
                        for lane in 0..destination {
                            *touched.entry(offset + (lane as i64) * 8).or_insert(0) += 1;
                        }
                        if destination == 1
                            && name.as_ref() == "store.unknown"
                            && matches!(access_width, 0 | 8)
                        {
                            writes.entry(offset).or_default().push(WriteSite {
                                block: block.id,
                                index,
                                arguments: arguments.clone(),
                            });
                        }
                        for value in &arguments[..destination] {
                            if let Some(stored) = frame_form(value) {
                                escapes.insert(stored);
                            }
                        }
                    }
                }
                for node in SemanticExpressionWalk::all_statement(statement) {
                    let call_args: &[SemanticExpression] = match &node.kind {
                        SemanticExpressionKind::Call { arguments, .. } => arguments,
                        SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        } if name.starts_with("call.") => arguments,
                        _ => &[],
                    };
                    for argument in call_args {
                        if let Some(handed_out) = frame_form(argument) {
                            escapes.insert(handed_out);
                        }
                    }
                }
            }
        }

        let blocks_by_id: HashMap<i32, &SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block))
            .collect();
        let dominators = SemanticDominators::compute(method);
        struct BranchPlan {
            reference_arm: i32,
            reference_index: usize,
            value_arm: i32,
            copy_index: usize,
            branch_block: i32,
            pointer: Arc<SemanticExpression>,
            source: Arc<SemanticExpression>,
            allocation_block: i32,
            allocation_index: usize,
        }
        let mut plans: HashMap<i64, BranchPlan> = HashMap::default();
        for (offset, list) in &writes {
            let offset = *offset;
            if list.len() != 2
                || touched.get(&offset).copied().unwrap_or(0) != 2
                || escapes
                    .iter()
                    .any(|escaped| *escaped > offset - 16 && *escaped < offset + 8)
            {
                continue;
            }
            let (allocated, dereferenced) =
                if Self::is_dynamic_stack_allocation_with(&list[0].arguments[0], &definitions) {
                    (&list[0], &list[1])
                } else {
                    (&list[1], &list[0])
                };
            if !Self::is_dynamic_stack_allocation_with(&allocated.arguments[0], &definitions) {
                continue;
            }
            let source_expr = match &dereferenced.arguments[0].kind {
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if name.as_ref() == "load.unknown" && arguments.len() == 1 => {
                    Arc::new(arguments[0].clone())
                }
                _ => continue,
            };

            // 引用类型那臂就是这次 *V 写所在的块，它的前驱按 T 是不是值类型分叉，另一臂里有 memcpy(P, V, …)。
            let mut forks: Vec<i32> = Vec::new();
            for block in &method.blocks {
                if let Some(last) = block.statements.last()
                    && let SemanticStatementKind::ConditionalBranch {
                        true_block,
                        false_block,
                        ..
                    } = &last.kind
                    && (*true_block == dereferenced.block || *false_block == dereferenced.block)
                {
                    forks.push(block.id);
                }
            }
            if forks.len() != 1 {
                continue;
            }
            let fork_block_id = forks[0];
            let fork_block = blocks_by_id[&fork_block_id];
            let Some(last) = fork_block.statements.last() else {
                continue;
            };
            let SemanticStatementKind::ConditionalBranch {
                condition: test,
                true_block: when_true,
                false_block: when_false,
            } = &last.kind
            else {
                continue;
            };
            if when_true == when_false {
                continue;
            }
            let Some(positive) = Self::value_type_test(test, layout, &definitions) else {
                continue;
            };
            let reference_side = if positive { *when_false } else { *when_true };
            if reference_side != dereferenced.block {
                continue;
            }
            let value_arm = if positive { *when_true } else { *when_false };

            let mut copy_at: Option<usize> = None;
            if let Some(arm_block) = blocks_by_id.get(&value_arm) {
                for (idx, stmt) in arm_block.statements.iter().enumerate() {
                    if let SemanticStatementKind::Expression { value } = &stmt.kind
                        && let SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        } = &value.kind
                        && matches!(name.as_ref(), "call.memcpy" | "call.memmove")
                        && arguments.len() >= 3
                    {
                        let to_peeled = Self::peel(&Arc::new(arguments[0].clone()), &definitions);
                        let from_peeled = Self::peel(&Arc::new(arguments[1].clone()), &definitions);
                        let alloc_peeled =
                            Self::peel(&Arc::new(allocated.arguments[0].clone()), &definitions);
                        let source_peeled = Self::peel(&source_expr, &definitions);
                        if SemanticDefinitions::structurally_equal(&to_peeled, &alloc_peeled)
                            && SemanticDefinitions::structurally_equal(&from_peeled, &source_peeled)
                        {
                            copy_at = Some(idx);
                            break;
                        }
                    }
                }
            }
            let Some(copy_at) = copy_at else {
                continue;
            };
            if !dominators.dominates(allocated.block, fork_block_id)
                || (allocated.block == fork_block_id
                    && allocated.index >= fork_block.statements.len().saturating_sub(1))
            {
                continue;
            }
            plans.insert(
                offset,
                BranchPlan {
                    reference_arm: dereferenced.block,
                    reference_index: dereferenced.index,
                    value_arm,
                    copy_index: copy_at,
                    branch_block: fork_block_id,
                    pointer: Arc::new(allocated.arguments[0].clone()),
                    source: source_expr,
                    allocation_block: allocated.block,
                    allocation_index: allocated.index,
                },
            );
        }
        if plans.is_empty() {
            return method.clone();
        }

        // 读：8 字节 load.unknown 正好落在格上，或 16 字节成对读落在它上面的那一路；
        // 都得在分叉的块之后（受它支配、又不是分叉和两臂自己）。别的读碰到格子，这一格不动。
        let mut pair_lane0_parts: HashMap<i32, i32> = HashMap::default();
        let mut pair_lane1_parts: HashMap<i32, i32> = HashMap::default();
        let mut pair_other_parts: HashMap<i32, i32> = HashMap::default();
        let mut local_reads: HashMap<i32, i32> = HashMap::default();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let nodes: Vec<Arc<SemanticExpression>> =
                    if let SemanticStatementKind::Assign { target, value } = &statement.kind
                        && matches!(target.kind, SemanticExpressionKind::Local { .. })
                    {
                        SemanticExpressionWalk::all(Some(value))
                    } else {
                        SemanticExpressionWalk::all_statement(statement)
                    };
                for node in &nodes {
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } = &node.kind
                        && name.as_ref() == "load.compound_part"
                        && arguments.len() == 2
                        && let SemanticExpressionKind::Local { id: pair_id, .. } =
                            &arguments[0].kind
                    {
                        match SemanticConstants::try_int64(&arguments[1]) {
                            Some(0) => *pair_lane0_parts.entry(*pair_id).or_insert(0) += 1,
                            Some(1) => *pair_lane1_parts.entry(*pair_id).or_insert(0) += 1,
                            _ => *pair_other_parts.entry(*pair_id).or_insert(0) += 1,
                        }
                    }
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        *local_reads.entry(*id).or_insert(0) += 1;
                    }
                }
            }
        }

        let mut remove_offsets: HashSet<i64> = HashSet::default();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let pair_target: Option<(i32, Arc<SemanticExpression>)> =
                    if let SemanticStatementKind::Assign { target, value } = &statement.kind
                        && matches!(target.kind, SemanticExpressionKind::Local { .. })
                        && matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.compound")
                    {
                        let tid = match &target.kind {
                            SemanticExpressionKind::Local { id, .. } => *id,
                            _ => unreachable!(),
                        };
                        Some((tid, value.clone()))
                    } else {
                        None
                    };
                for node in SemanticExpressionWalk::all_statement(statement) {
                    let SemanticExpressionKind::RuntimeIntrinsic {
                        name,
                        arguments,
                        access_width,
                        ..
                    } = &node.kind
                    else {
                        continue;
                    };
                    if !name.starts_with("load.") || arguments.is_empty() {
                        continue;
                    }
                    let Some(base) = frame_form(&arguments[0]) else {
                        continue;
                    };
                    let extra = if arguments.len() > 1 {
                        SemanticConstants::try_int64(&arguments[1]).unwrap_or(0)
                    } else {
                        0
                    };
                    let start = base + extra;
                    let width = if *access_width > 0 {
                        *access_width as i64
                    } else if name.as_ref() == "load.compound" {
                        16
                    } else {
                        8
                    };
                    let pair_value_match = pair_target.as_ref().is_some_and(|(_, pair_value)| {
                        SemanticDefinitions::structurally_equal(pair_value, &node)
                    });
                    let is_register_pair = name.as_ref() == "load.compound"
                        && width == 16
                        && arguments.len() <= 2
                        && pair_target.is_some()
                        && !matches!(
                            pair_target.as_ref().unwrap().1.ty,
                            TypeConstraint::ManagedValue { .. }
                        )
                        && definitions.contains_key(&pair_target.as_ref().unwrap().0)
                        && pair_value_match
                        && pair_other_parts
                            .get(&pair_target.as_ref().unwrap().0)
                            .copied()
                            .unwrap_or(0)
                            == 0;
                    let pair_id = pair_target.as_ref().map(|(id, _)| *id).unwrap_or(-1);
                    let lane0 = if is_register_pair {
                        pair_lane0_parts.get(&pair_id).copied().unwrap_or(0)
                    } else {
                        0
                    };
                    let lane1 = if is_register_pair {
                        pair_lane1_parts.get(&pair_id).copied().unwrap_or(0)
                    } else {
                        0
                    };
                    let direct_uses = if is_register_pair {
                        local_reads.get(&pair_id).copied().unwrap_or(0) - lane0 - lane1
                    } else {
                        0
                    };
                    let reads_low = is_register_pair && (direct_uses > 0 || lane0 > 0);
                    let reads_high = is_register_pair && lane1 > 0;
                    let overlapping: Vec<i64> = plans
                        .keys()
                        .copied()
                        .filter(|offset| start < offset + 8 && *offset < start + width)
                        .collect();
                    for offset in overlapping {
                        let plan = &plans[&offset];
                        if is_register_pair
                            && ((offset == start && !reads_low)
                                || (offset == start + 8 && !reads_high))
                        {
                            continue;
                        }
                        let shape_known = (name.as_ref() == "load.unknown"
                            && start == offset
                            && width == 8
                            && arguments.len() <= 2)
                            || (is_register_pair && (offset == start || offset == start + 8));
                        if !shape_known
                            || block.id == plan.branch_block
                            || block.id == plan.reference_arm
                            || block.id == plan.value_arm
                            || !dominators.dominates(plan.branch_block, block.id)
                        {
                            remove_offsets.insert(offset);
                        }
                    }
                }
            }
        }
        for offset in &remove_offsets {
            plans.remove(offset);
        }
        if plans.is_empty() {
            return method.clone();
        }

        let mut next_local: i32 = method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(|statement| SemanticExpressionWalk::all_statement(statement))
            .filter_map(|node| match &node.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            })
            .max()
            .unwrap_or(-1)
            + 1;
        let mut sorted_offsets: Vec<i64> = plans.keys().copied().collect();
        sorted_offsets.sort_unstable();
        let mut passed: HashMap<i64, Arc<SemanticExpression>> = HashMap::default();
        for offset in &sorted_offsets {
            let evidence = plans[offset].source.evidence.clone();
            passed.insert(
                *offset,
                Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::Local {
                        id: next_local,
                        preferred_name: None,
                        ssa_identity: 0,
                    },
                    TypeConstraint::unknown(evidence.clone()),
                    evidence,
                )),
            );
            next_local += 1;
        }

        // P 那块只在这次拷贝里当地址用（alloca 链上减出下一块不算）：拷贝没人看得见，删掉。
        let only_copied_into = |pointer: &Arc<SemanticExpression>,
                                arm: i32,
                                copy: usize,
                                plans: &HashMap<i64, BranchPlan>|
         -> bool {
            let target = Self::peel(pointer, &definitions);
            for block in &method.blocks {
                for (index, statement) in block.statements.iter().enumerate() {
                    if (block.id == arm && index == copy)
                        || matches!(
                            &statement.kind,
                            SemanticStatementKind::StoreIntrinsic { .. }
                        ) && plans.values().any(|plan| {
                            plan.allocation_block == block.id && plan.allocation_index == index
                        })
                    {
                        continue;
                    }
                    for node in SemanticExpressionWalk::all_statement(statement) {
                        let addresses: Vec<Arc<SemanticExpression>> = match &node.kind {
                            SemanticExpressionKind::RuntimeIntrinsic {
                                name, arguments, ..
                            } if name.starts_with("load.") && !arguments.is_empty() => {
                                vec![Arc::new(arguments[0].clone())]
                            }
                            SemanticExpressionKind::RuntimeIntrinsic {
                                name, arguments, ..
                            } if name.starts_with("call.") => {
                                arguments.iter().map(|arg| Arc::new(arg.clone())).collect()
                            }
                            SemanticExpressionKind::Call {
                                receiver,
                                arguments,
                                ..
                            } => {
                                let mut all: Vec<Arc<SemanticExpression>> =
                                    arguments.iter().map(|arg| Arc::new(arg.clone())).collect();
                                if let Some(recv) = receiver {
                                    all.push(recv.clone());
                                }
                                all
                            }
                            _ => Vec::new(),
                        };
                        if addresses.iter().any(|address| {
                            SemanticDefinitions::structurally_equal(
                                &Self::peel(address, &definitions),
                                &target,
                            )
                        }) {
                            return false;
                        }
                    }
                    if let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind
                        && let Some(at) = store_destination_index(arguments)
                    {
                        let dest = Self::peel(&Arc::new(arguments[at].clone()), &definitions);
                        if SemanticDefinitions::structurally_equal(&dest, &target) {
                            return false;
                        }
                    }
                }
            }
            true
        };
        let mut drop_copies: HashSet<i64> = HashSet::default();
        for (offset, plan) in &plans {
            if only_copied_into(&plan.pointer, plan.value_arm, plan.copy_index, &plans) {
                drop_copies.insert(*offset);
            }
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for (index, statement) in block.statements.iter().enumerate() {
                if plans
                    .values()
                    .any(|plan| plan.allocation_block == block.id && plan.allocation_index == index)
                {
                    changed = true;
                    continue;
                }
                let reference_offset = plans
                    .iter()
                    .find(|(_, plan)| {
                        plan.reference_arm == block.id && plan.reference_index == index
                    })
                    .map(|(offset, _)| *offset);
                if let Some(offset) = reference_offset {
                    let plan = &plans[&offset];
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: passed[&offset].clone(),
                            value: Arc::new(SemanticExpression::new(
                                SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                                    name: Arc::from("load.unknown"),
                                    arguments: Arc::from(vec![(*plan.source).clone()]),
                                    access: None,
                                    is_slot_address: false,
                                    access_width: 0,
                                    structure_return: None,
                                    calls_resolved_method: false,
                                    float_registers: Arc::from(Vec::new()),
                                    argument_registers: Arc::from(Vec::new()),
                                    usage_method: None,
                                    usage_field: None,
                                },
                                TypeConstraint::unknown(statement.evidence.clone()),
                                plan.source.evidence.clone(),
                            )),
                        },
                        evidence: statement.evidence.clone(),
                    });
                    changed = true;
                    continue;
                }
                let copied_offset = plans
                    .iter()
                    .find(|(_, plan)| plan.value_arm == block.id && plan.copy_index == index)
                    .map(|(offset, _)| *offset);
                if let Some(offset) = copied_offset {
                    let plan = &plans[&offset];
                    if !drop_copies.contains(&offset) {
                        statements.push(statement.clone());
                    }
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: passed[&offset].clone(),
                            value: plan.source.clone(),
                        },
                        evidence: statement.evidence.clone(),
                    });
                    changed = true;
                    continue;
                }

                let mut next = SemanticExpressionRewrite::statement(
                    statement,
                    &|node: Arc<SemanticExpression>| -> Arc<SemanticExpression> {
                        if let SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        } = &node.kind
                            && name.as_ref() == "load.compound_part"
                            && arguments.len() == 2
                            && let Some(lane_index) = SemanticConstants::try_int64(&arguments[1])
                            && matches!(lane_index, 0 | 1)
                        {
                            let pair = Self::peel(&Arc::new(arguments[0].clone()), &definitions);
                            if let SemanticExpressionKind::RuntimeIntrinsic {
                                name: pair_name,
                                arguments: pair_args,
                                ..
                            } = &pair.kind
                                && pair_name.as_ref() == "load.compound"
                                && pair_args.len() <= 2
                                && let Some(pair_base) = frame_form(&pair_args[0])
                            {
                                let pair_extra = if pair_args.len() > 1 {
                                    SemanticConstants::try_int64(&pair_args[1]).unwrap_or(0)
                                } else {
                                    0
                                };
                                let pair_start = pair_base + pair_extra;
                                if let Some(lane_passed) =
                                    passed.get(&(pair_start + lane_index * 8))
                                {
                                    return lane_passed.clone();
                                }
                                if lane_index == 1 && passed.contains_key(&pair_start) {
                                    return Arc::new(SemanticExpression::new(
                                        SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                                            name: Arc::from("load.unknown"),
                                            arguments: Arc::from(vec![
                                                pair_args[0].clone(),
                                                SemanticExpression::constant(
                                                    khymics_core::ir::ConstValue::I64(
                                                        pair_extra + 8,
                                                    ),
                                                    TypeConstraint::Integer {
                                                        width: 64,
                                                        signedness:
                                                            khymics_core::ir::Signedness::Signed,
                                                        evidence: node.evidence.clone(),
                                                        is_character: false,
                                                        is_zero_literal: false,
                                                    },
                                                    node.evidence.clone(),
                                                ),
                                            ]),
                                            access: None,
                                            is_slot_address: false,
                                            access_width: 8,
                                            structure_return: None,
                                            calls_resolved_method: false,
                                            float_registers: Arc::from(Vec::new()),
                                            argument_registers: Arc::from(Vec::new()),
                                            usage_method: None,
                                            usage_field: None,
                                        },
                                        node.ty.clone(),
                                        node.evidence.clone(),
                                    ));
                                }
                            }
                        }
                        if let SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        } = &node.kind
                            && name.as_ref() == "load.unknown"
                            && !arguments.is_empty()
                            && let Some(base) = frame_form(&arguments[0])
                        {
                            let extra = if arguments.len() > 1 {
                                SemanticConstants::try_int64(&arguments[1]).unwrap_or(0)
                            } else {
                                0
                            };
                            if let Some(read) = passed.get(&(base + extra)) {
                                return read.clone();
                            }
                        }
                        node
                    },
                    false,
                );
                if let SemanticStatementKind::Assign { target, value } = &next.kind
                    && matches!(target.kind, SemanticExpressionKind::Local { .. })
                    && !matches!(target.ty, TypeConstraint::ManagedValue { .. })
                    && let SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } = &value.kind
                    && name.as_ref() == "load.compound"
                    && arguments.len() <= 2
                    && let Some(base) = frame_form(&arguments[0])
                {
                    let extra = if arguments.len() > 1 {
                        SemanticConstants::try_int64(&arguments[1]).unwrap_or(0)
                    } else {
                        0
                    };
                    if let Some(low_passed) = passed.get(&(base + extra)) {
                        next = SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: target.clone(),
                                value: low_passed.clone(),
                            },
                            evidence: next.evidence.clone(),
                        };
                    }
                }
                if next != *statement {
                    changed = true;
                }
                statements.push(next);
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        Arc::from(statements),
                        block.exception_successors.clone(),
                    ),
                );
            }
        }
        let blocks: Vec<SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| {
                rewritten
                    .get(&block.id)
                    .cloned()
                    .unwrap_or_else(|| block.clone())
            })
            .collect();
        AccessPathFolding::with_blocks(method, blocks)
    }

    // name_allocations 由 F7 Allocations partial 提供（pub(crate)，owned 签名）。

    /// 清理已经失去全部活使用点的 `Il2CppFakeBoxBuffer` 动态栈分配（`sp' = sp - ((stack_slot_size + ObjectHeaderSize + 15) & ~15)`）
    /// 及其连带的死尺寸计算局部；若后续有链式动态分配把该假装箱缓冲当基址，在确认无引用后将其基址改回上一级栈指针。
    fn drop_dead_fake_box_allocations(
        method: &SemanticMethod,
        layout: &dyn IStaticFieldLookup,
        size_offset: i64,
    ) -> (SemanticMethod, i32) {
        let Some(header) = layout.object_header_size() else {
            return (method.clone(), 0);
        };
        if header <= 0 {
            return (method.clone(), 0);
        }

        let mut dropped = 0i32;
        let mut current = method.clone();
        for _round in 0..8 {
            let definitions = SemanticDefinitions::collect(&current);
            let mut assignment_counts: HashMap<i32, i32> = HashMap::default();
            let mut reads: HashMap<i32, i32> = HashMap::default();
            let mut non_chain_reads: HashSet<i32> = HashSet::default();
            for block in &current.blocks {
                for statement in block.statements.iter() {
                    if let SemanticStatementKind::Assign { target, value } = &statement.kind
                        && let SemanticExpressionKind::Local { id: def_id, .. } = &target.kind
                    {
                        let def_id = *def_id;
                        *assignment_counts.entry(def_id).or_insert(0) += 1;
                        let is_sub_chain = match &value.kind {
                            SemanticExpressionKind::Binary { operator, left, .. }
                                if matches!(operator.as_ref(), "-" | "sub") =>
                            {
                                match &left.kind {
                                    SemanticExpressionKind::Local { id, .. } => Some(*id),
                                    _ => None,
                                }
                            }
                            _ => None,
                        };
                        let mut seen_chain_base = false;
                        for expr in SemanticExpressionWalk::all(Some(value)) {
                            if let SemanticExpressionKind::Local { id: read_id, .. } = &expr.kind {
                                *reads.entry(*read_id).or_insert(0) += 1;
                                if Some(*read_id) == is_sub_chain && !seen_chain_base {
                                    seen_chain_base = true;
                                } else {
                                    non_chain_reads.insert(*read_id);
                                }
                            }
                        }
                    } else {
                        for expr in SemanticExpressionWalk::all_statement(statement) {
                            if let SemanticExpressionKind::Local { id: read_id, .. } = &expr.kind {
                                *reads.entry(*read_id).or_insert(0) += 1;
                                non_chain_reads.insert(*read_id);
                            }
                        }
                    }
                }
            }
            let _ = &reads;

            // 识别所有死 FakeBoxBuffer 分配：单赋值、满足 sp - Aligned(klass->stack_slot_size, header)、且无任何非链式读。
            let mut dead_fake_boxes: HashMap<i32, Arc<SemanticExpression>> = HashMap::default();
            let mut size_sources: HashSet<i32> = HashSet::default();
            for block in &current.blocks {
                for statement in block.statements.iter() {
                    let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                        continue;
                    };
                    let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind else {
                        continue;
                    };
                    let SemanticExpressionKind::Binary {
                        operator,
                        left: sp_base,
                        right: amount,
                    } = &value.kind
                    else {
                        continue;
                    };
                    if !matches!(operator.as_ref(), "-" | "sub")
                        || assignment_counts.get(target_id).copied().unwrap_or(0) != 1
                        || non_chain_reads.contains(target_id)
                        || !Self::is_fake_box_aligned_amount(
                            amount,
                            &definitions,
                            size_offset,
                            header,
                        )
                    {
                        continue;
                    }
                    dead_fake_boxes.insert(*target_id, sp_base.clone());
                    for expr in SemanticExpressionWalk::all(Some(amount)) {
                        if let SemanticExpressionKind::Local { id: src_id, .. } = &expr.kind {
                            size_sources.insert(*src_id);
                        }
                    }
                }
            }

            if dead_fake_boxes.is_empty() {
                break;
            }

            let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
            let mut round_dropped = 0i32;
            for block in &current.blocks {
                let mut statements: Vec<SemanticStatement> =
                    Vec::with_capacity(block.statements.len());
                let mut changed = false;
                for statement in block.statements.iter() {
                    if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                        && let SemanticExpressionKind::Local { id, .. } = &target.kind
                        && dead_fake_boxes.contains_key(id)
                    {
                        round_dropped += 1;
                        changed = true;
                        continue;
                    }
                    if let SemanticStatementKind::Assign { target, value } = &statement.kind
                        && let SemanticExpressionKind::Binary {
                            operator,
                            left,
                            right,
                        } = &value.kind
                        && matches!(operator.as_ref(), "-" | "sub")
                        && let SemanticExpressionKind::Local { id: base_id, .. } = &left.kind
                        && let Some(prev_sp) = dead_fake_boxes.get(base_id)
                    {
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: target.clone(),
                                value: Arc::new(SemanticExpression::new(
                                    SemanticExpressionKind::Binary {
                                        operator: operator.clone(),
                                        left: prev_sp.clone(),
                                        right: right.clone(),
                                    },
                                    value.ty.clone(),
                                    value.evidence.clone(),
                                )),
                            },
                            evidence: statement.evidence.clone(),
                        });
                        changed = true;
                        continue;
                    }
                    statements.push(statement.clone());
                }
                if changed {
                    rewritten.insert(
                        block.id,
                        SemanticBlock::with_exception_successors(
                            block.id,
                            Arc::from(statements),
                            block.exception_successors.clone(),
                        ),
                    );
                }
            }

            if round_dropped == 0 {
                break;
            }
            dropped += round_dropped;
            current = SemanticReachability::keep_reachable(&current, &rewritten);
            current = Self::drop_dead_fake_box_size_temps(&current, &size_sources, size_offset);
        }

        (current, dropped)
    }

    fn is_fake_box_aligned_amount(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        size_offset: i64,
        header: i64,
    ) -> bool {
        // (klass->stack_slot_size + header + 15) & ~15  或  ~15 & (15 + zero_extend(16 + klass->stack_slot_size))
        let current = SemanticDefinitions::deref(&Arc::new(expression.clone()), definitions);
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
            && matches!(operator.as_ref(), "&" | "and")
        {
            for (mask_expr, payload_expr) in
                [(right.clone(), left.clone()), (left.clone(), right.clone())]
            {
                if let Some(mask) = SemanticConstants::try_int64(&mask_expr)
                    && (mask & 0xF) == 0
                    && (mask & !0xFi64) != 0
                    && Self::try_peel_linear_size(&payload_expr, definitions, size_offset)
                        .is_some_and(|total_add| total_add >= header && total_add <= header + 31)
                {
                    return true;
                }
            }
        }

        Self::try_peel_linear_size(&current, definitions, size_offset) == Some(header)
    }

    fn try_peel_linear_size(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        size_offset: i64,
    ) -> Option<i64> {
        let mut added = 0i64;
        let mut current = expression.clone();
        for _depth in 0..8 {
            current = SemanticDefinitions::deref(&current, definitions);
            if let SemanticExpressionKind::Unary { operator, operand } = &current.kind
                && matches!(
                    operator.as_ref(),
                    "zero_extend" | "sign_extend" | "cast" | "truncate"
                )
            {
                current = operand.clone();
                continue;
            }

            if let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &current.kind
                && matches!(operator.as_ref(), "+" | "add")
            {
                if let Some(right_const) = SemanticConstants::try_int64(right) {
                    added += right_const;
                    current = left.clone();
                    continue;
                }
                if let Some(left_const) = SemanticConstants::try_int64(left) {
                    added += left_const;
                    current = right.clone();
                    continue;
                }
            }

            if let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &current.kind
                && matches!(operator.as_ref(), "&" | "and")
                && SemanticConstants::try_int64(right).is_some_and(|m| (m & 0xF) == 0)
            {
                current = left.clone();
                continue;
            }

            break;
        }

        let is_sizeof = matches!(&current.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if name.as_ref() == "sizeof");
        let is_stack_slot_load = matches!(&current.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
            if name.as_ref() == "load.unknown"
                && arguments.len() == 2
                && SemanticConstants::try_int64(&arguments[1]) == Some(size_offset));
        if is_sizeof || is_stack_slot_load {
            Some(added)
        } else {
            None
        }
    }

    fn drop_dead_fake_box_size_temps(
        method: &SemanticMethod,
        seed_locals: &HashSet<i32>,
        size_offset: i64,
    ) -> SemanticMethod {
        let mut current = method.clone();
        let mut candidates: HashSet<i32> = seed_locals.clone();
        for _pass in 0..6 {
            if candidates.is_empty() {
                break;
            }
            let mut reads: HashMap<i32, i32> = HashMap::default();
            let mut def_counts: HashMap<i32, i32> = HashMap::default();
            for block in &current.blocks {
                for statement in block.statements.iter() {
                    if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                        if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                            *def_counts.entry(*id).or_insert(0) += 1;
                        }
                        for expr in SemanticExpressionWalk::all(Some(value)) {
                            if let SemanticExpressionKind::Local { id, .. } = &expr.kind {
                                *reads.entry(*id).or_insert(0) += 1;
                            }
                        }
                    } else {
                        for expr in SemanticExpressionWalk::all_statement(statement) {
                            if let SemanticExpressionKind::Local { id, .. } = &expr.kind {
                                *reads.entry(*id).or_insert(0) += 1;
                            }
                        }
                    }
                }
            }

            let mut next_candidates: HashSet<i32> = HashSet::default();
            let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
            let mut removed = false;
            for block in &current.blocks {
                let mut statements: Vec<SemanticStatement> =
                    Vec::with_capacity(block.statements.len());
                let mut changed = false;
                for statement in block.statements.iter() {
                    if let SemanticStatementKind::Assign { target, value } = &statement.kind
                        && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
                        && candidates.contains(target_id)
                        && def_counts.get(target_id).copied().unwrap_or(0) == 1
                        && reads.get(target_id).copied().unwrap_or(0) == 0
                        && Self::is_pure_fake_box_temp(value, size_offset)
                    {
                        for expr in SemanticExpressionWalk::all(Some(value)) {
                            if let SemanticExpressionKind::Local { id: nested_id, .. } = &expr.kind
                            {
                                next_candidates.insert(*nested_id);
                            }
                        }
                        changed = true;
                        removed = true;
                        continue;
                    }
                    statements.push(statement.clone());
                }
                if changed {
                    rewritten.insert(
                        block.id,
                        SemanticBlock::with_exception_successors(
                            block.id,
                            Arc::from(statements),
                            block.exception_successors.clone(),
                        ),
                    );
                }
            }

            if !removed {
                break;
            }
            current = SemanticReachability::keep_reachable(&current, &rewritten);
            candidates = next_candidates;
        }
        current
    }

    fn is_pure_fake_box_temp(value: &SemanticExpression, size_offset: i64) -> bool {
        match &value.kind {
            SemanticExpressionKind::Binary { operator, .. } => {
                matches!(operator.as_ref(), "+" | "add" | "-" | "sub" | "&" | "and")
            }
            SemanticExpressionKind::Unary { operator, .. } => {
                matches!(
                    operator.as_ref(),
                    "zero_extend" | "sign_extend" | "cast" | "truncate"
                )
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } => {
                name.as_ref() == "sizeof"
                    || (name.as_ref() == "load.unknown"
                        && arguments.len() == 2
                        && SemanticConstants::try_int64(&arguments[1]) == Some(size_offset))
            }
            _ => false,
        }
    }

    /// C# `IsDynamicStackAllocation`（1122–1129 行）+ `AlignedDynamicAmount`（3508–3532 行）+
    /// `Peel`（3491–3506 行，8 深看穿单赋值局部）。公开签名保留无 definitions 形参
    /// （调用点 `runtime_helper_call_folding.rs:779`、`value_box_folding.rs` 的 TryBox），
    /// 本地以空 definitions 承担；带 definitions 的完整形在文件内 `is_dynamic_stack_allocation_with`。
    pub fn is_dynamic_stack_allocation(expression: &SemanticExpression) -> bool {
        let empty: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
        Self::is_dynamic_stack_allocation_with(expression, &empty)
    }

    pub(crate) fn is_dynamic_stack_allocation_with(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let current = Self::peel(&Arc::new(expression.clone()), definitions);
        matches!(&current.kind, SemanticExpressionKind::Binary { operator, right, .. }
            if matches!(operator.as_ref(), "-" | "sub")
                && Self::aligned_dynamic_amount(right, definitions).is_some())
    }

    /// C# `Peel`（3491–3506 行）：至多 8 层看穿单赋值局部。
    fn peel(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        for _depth in 0..8 {
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && let Some(definition) = definitions.get(id)
            {
                current = definition.clone();
                continue;
            }
            return current;
        }
        current
    }

    /// C# `AlignedDynamicAmount`（3508–3532 行）：`((x + C) & ~15)` 形，返回 (padded 表达式, 0)。
    fn aligned_dynamic_amount(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(Arc<SemanticExpression>, i64)> {
        let peeled = Self::peel(&Arc::new(expression.clone()), definitions);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled.kind
        else {
            return None;
        };
        if operator.as_ref() != "&" {
            return None;
        }
        let (bits, padded) = if let Some(mask) = SemanticConstants::try_int64(right) {
            (mask, left.clone())
        } else if let Some(mask) = SemanticConstants::try_int64(left) {
            (mask, right.clone())
        } else {
            return None;
        };
        if (bits & 0xF) != 0 || bits == 0 {
            return None;
        }
        let current = Self::peel(&padded, definitions);
        let SemanticExpressionKind::Binary {
            operator: add_op,
            left: add_left,
            right: add_right,
        } = &current.kind
        else {
            return None;
        };
        if !matches!(add_op.as_ref(), "+" | "add") {
            return None;
        }
        let left_const = SemanticConstants::try_int64(add_left).is_some();
        let right_const = SemanticConstants::try_int64(add_right).is_some();
        if left_const ^ right_const {
            Some((current, 0))
        } else {
            None
        }
    }

    /// C# `ValueTypeTest`（1067–1116 行）：`(int32)load(klass, byval_arg 类型字) < 0` 或
    /// `(word & 0x80000000) != 0`。`positive` 为真时条件成立即值类型。
    fn value_type_test(
        condition: &SemanticExpression,
        layout: &dyn IStaticFieldLookup,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<bool> {
        let word = layout.class_value_type_word_displacement()?;
        let peeled = Self::peel(&Arc::new(condition.clone()), definitions);
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled.kind
            && matches!(operator.as_ref(), "!=" | "==")
            && SemanticConstants::try_int64(right) == Some(0)
        {
            let masked = Self::peel(left, definitions);
            if let SemanticExpressionKind::Binary {
                operator: mask_op,
                left: mask_left,
                right: mask_right,
            } = &masked.kind
                && matches!(mask_op.as_ref(), "&" | "and")
            {
                let (mask, tested) = if let Some(mask) = SemanticConstants::try_int64(mask_right) {
                    (mask, mask_left.clone())
                } else if let Some(mask) = SemanticConstants::try_int64(mask_left) {
                    (mask, mask_right.clone())
                } else {
                    return None;
                };
                if mask == 0x8000_0000 && Self::class_word(&tested, word, definitions) {
                    return Some(operator.as_ref() == "!=");
                }
            }
        }
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled.kind
            && matches!(operator.as_ref(), "<" | ">=")
            && SemanticConstants::try_int64(right) == Some(0)
            && Self::class_word(left, word, definitions)
        {
            return Some(operator.as_ref() == "<");
        }
        None
    }

    fn class_word(
        expression: &Arc<SemanticExpression>,
        word: i64,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let mut current = Self::peel(expression, definitions);
        for _depth in 0..8 {
            if let SemanticExpressionKind::Unary { operator, operand } = &current.kind
                && matches!(
                    operator.as_ref(),
                    "sign_extend"
                        | "zero_extend"
                        | "truncate"
                        | "int_convert"
                        | "uint_convert"
                        | "cast"
                )
            {
                current = Self::peel(operand, definitions);
                continue;
            }
            break;
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
        else {
            return false;
        };
        if name.as_ref() != "load.unknown" || arguments.len() != 2 {
            return false;
        }
        if SemanticConstants::try_int64(&arguments[1]) != Some(word) {
            return false;
        }
        let token = Self::peel(&Arc::new(arguments[0].clone()), definitions);
        matches!(&token.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if name.starts_with("metadata.type") || name.starts_with("typeof"))
    }
}

/// C# `Pointer` 家族（1131–1164 行）：`Shape` 改写时认出的数据指针种类。
/// Rust conventions: 内嵌表达式一律存 `Arc<SemanticExpression>`（owned 值取源 `Arc` 或 `(*x).clone()`）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Pointer {
    /// alloca 开出来的一块 T（1134 行 `SlotPointer`）。
    Slot(i32),
    /// 形参的数据指针：值就是形参本身（1137 行 `ParameterPointer`）。
    Parameter(Arc<SemanticExpression>),
    Element {
        array: Arc<SemanticExpression>,
        index: Arc<SemanticExpression>,
    },
    /// 拆出来的值（1145 行 `UnboxedPointer`）：数据指针按隐式拆箱约定写成了对象本身。
    Unboxed(Arc<SemanticExpression>),
    /// T 型实例字段的数据指针（1148 行 `FieldPointer`）。
    Field(Arc<SemanticExpression>),
    /// 隐藏返回值缓冲 `il2cppRetVal`（1150 行 `ReturnPointer`）。
    Return,
    /// 几种数据指针汇合的局部（1153 行 `PhiPointer`）。
    Phi(i32),
    /// 别的趟已换成值类型局部的那块（1161 行 `ValuePointer`）。
    Value(Arc<SemanticExpression>),
    /// 非托管裸指针（1164 行 `RawPointer`）。
    Raw(Arc<SemanticExpression>),
}

/// C# `PlanResult`（1166 行）。
pub(crate) struct PlanResult {
    pub(crate) rewritten: IndexMap<i32, SemanticBlock>,
    pub(crate) folded: i32,
    pub(crate) leaked: HashSet<i32>,
}

/// C# `Shape` 改写时「这条语句删掉」的记号（1169 行 `Dropped`）以返回值枚举承担。
enum RewriteOutcome {
    Statement(SemanticStatement),
    Dropped,
}

/// C# `FrameStore` 记录（3160 行）。
#[allow(dead_code)]
#[derive(Clone)]
struct FrameStore {
    offset: i64,
    value: SemanticExpression,
    block: i32,
    index: i32,
}

/// C# `Shape`（1171–3533 行，主文件部分）：槽位规划与折叠主体。
/// `Allocations.cs` 的 partial 部分（`NameAllocations` 一轮等）见
/// `fully_shared_value_folding_allocations.rs` 的 `impl Shape`。
/// 字段按 C# 分类：`method/layout/size_offset/definitions/writes/reads/slots/
/// allocations/first_local/frame_stores/frame_escapes/stack_parameters/excluded`。
/// `_stackBases` 一并由 `AllocShape` 投影承担（`TryAllocation`/`IsStackBase`），
/// `_canonicalLocals` 供 Allocations 一轮的 `Canonical` 使用。
pub(crate) struct Shape<'a> {
    pub(crate) method: &'a SemanticMethod,
    layout: &'a dyn IStaticFieldLookup,
    size_offset: i64,
    pub(crate) definitions: IndexMap<i32, Arc<SemanticExpression>>,
    pub(crate) writes: IndexMap<i32, Vec<(i32, i32, Arc<SemanticExpression>)>>,
    reads: HashMap<i32, i32>,
    pub(crate) slots: HashMap<i32, Arc<SemanticExpression>>,
    pub(crate) allocations: HashSet<i32>,
    pub(crate) first_local: i32,
    frame_stores: Vec<FrameStore>,
    frame_escapes: HashSet<i64>,
    stack_parameters: HashMap<i64, SemanticExpression>,
    excluded: HashSet<i32>,
    pub(crate) alloc_shape: AllocShape,
    pub(crate) canonical_locals: std::cell::RefCell<HashMap<i32, String>>,
    unread_arithmetic: std::cell::RefCell<Option<HashSet<i32>>>,
    vector_array_locals: std::cell::RefCell<Option<HashSet<i32>>>,
}

impl<'a> Shape<'a> {
    /// C# `Shape` 构造器（1187–1247 行）。
    pub(crate) fn new(
        method: &'a SemanticMethod,
        layout: &'a dyn IStaticFieldLookup,
        size_offset: i64,
        stack_parameters: Option<&HashMap<i64, Arc<SemanticExpression>>>,
    ) -> Self {
        let definitions = SemanticDefinitions::collect(method);
        let alloc_shape = AllocShape::new(method, layout.object_header_size(), size_offset);
        let mut writes: IndexMap<i32, Vec<(i32, i32, Arc<SemanticExpression>)>> = IndexMap::new();
        let mut reads: HashMap<i32, i32> = HashMap::default();
        let mut max_local: i32 = -1;
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    writes
                        .entry(*id)
                        .or_default()
                        .push((block.id, index as i32, value.clone()));
                }
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                        max_local = max_local.max(*id);
                    }
                }
                let read_nodes: Vec<Arc<SemanticExpression>> =
                    if let SemanticStatementKind::Assign { target, value } = &statement.kind
                        && matches!(target.kind, SemanticExpressionKind::Local { .. })
                    {
                        SemanticExpressionWalk::all(Some(value))
                    } else {
                        SemanticExpressionWalk::all_statement(statement)
                    };
                for expression in read_nodes {
                    if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                        *reads.entry(*id).or_insert(0) += 1;
                    }
                }
            }
        }
        let first_local = max_local + 1;
        let mut slots: HashMap<i32, Arc<SemanticExpression>> = HashMap::default();
        let mut allocations: HashSet<i32> = HashSet::default();
        for (id, list) in &writes {
            if list.len() == 1
                && let Some((token, box_buffer)) =
                    FullySharedValueFolding::try_allocation(&list[0].2, &alloc_shape)
            {
                allocations.insert(*id);
                if !box_buffer {
                    slots.insert(*id, token);
                }
            }
        }
        let owned_stack_parameters: HashMap<i64, SemanticExpression> = stack_parameters
            .map(|map| {
                map.iter()
                    .map(|(offset, parameter)| (*offset, (**parameter).clone()))
                    .collect()
            })
            .unwrap_or_default();
        let frame_stores = Self::collect_frame_stores(method, &definitions);
        let frame_escapes = Self::collect_frame_escapes(method, &definitions);
        Self {
            method,
            layout,
            size_offset,
            definitions,
            writes,
            reads,
            slots,
            allocations,
            first_local,
            frame_stores,
            frame_escapes,
            stack_parameters: owned_stack_parameters,
            excluded: HashSet::default(),
            alloc_shape,
            canonical_locals: std::cell::RefCell::new(HashMap::default()),
            unread_arithmetic: std::cell::RefCell::new(None),
            vector_array_locals: std::cell::RefCell::new(None),
        }
    }

    /// C# 的 `(layout as IInstanceFieldLookup)` 下转：`IStaticFieldLookup` 上的
    /// `instance_fields_lookup` 桥由 `FactDbSemanticAdapters` 覆盖返回自身。
    fn instance_lookup(&self) -> Option<&dyn IInstanceFieldLookup> {
        self.layout
            .instance_fields_lookup()
            .map(|lookup| lookup as &dyn IInstanceFieldLookup)
    }

    /// C# `Plan`（1249–1424 行）：一轮规划。`Tracing` 分支省略（见文件头）。
    pub(crate) fn plan(&mut self, excluded: HashSet<i32>) -> PlanResult {
        self.excluded = excluded;
        let mut phis: HashMap<i32, Arc<SemanticExpression>> = HashMap::default();
        let mut homes: HashMap<i32, Arc<SemanticExpression>> = HashMap::default();
        let mut next_local: i32 = self.first_local;
        let mut slot_ids: Vec<i32> = self.slots.keys().copied().collect();
        slot_ids.sort_unstable();
        for slot in &slot_ids {
            if !self.excluded.contains(slot) {
                let token = &self.slots[slot];
                homes.insert(
                    *slot,
                    Arc::new(SemanticExpression::local(
                        next_local,
                        None,
                        Self::token_type(token),
                        token.evidence.clone(),
                    )),
                );
                next_local += 1;
            }
        }

        let mut leaked: HashSet<i32> = HashSet::default();
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut folded: i32 = 0;
        let mut phi_types: HashMap<i32, TypeConstraint> = HashMap::default();
        let mut statement_index_map: HashMap<(i32, i32), i32> = HashMap::default();
        for block in &self.method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for (index, statement) in block.statements.iter().enumerate() {
                let outcome = self.rewrite(
                    statement,
                    &homes,
                    &mut phis,
                    &mut phi_types,
                    &mut next_local,
                );
                // C# 以引用同一性判改动；Rust 无引用同一性，结构不等即改动（同 F5c 约定）。
                let (next, dropped) = match outcome {
                    RewriteOutcome::Dropped => (statement.clone(), true),
                    RewriteOutcome::Statement(next) => (next, false),
                };
                if dropped || next != *statement {
                    changed = true;
                    folded += 1;
                }
                if dropped {
                    continue;
                }
                statement_index_map.insert((block.id, index as i32), statements.len() as i32);
                let became_return = matches!(next.kind, SemanticStatementKind::Return { .. })
                    && !matches!(statement.kind, SemanticStatementKind::Return { .. });
                statements.push(next);
                if became_return {
                    // memcpy(il2cppRetVal, …) 换成了 return：块里后面只剩跳到空 return 的那一跳。
                    break;
                }
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        Arc::from(statements),
                        block.exception_successors.clone(),
                    ),
                );
            }
        }

        // φ 的定义点：换成值之后再看一遍，用处之外没有别的读、定义到用处之间没有写内存才算数。
        let phi_entries: Vec<(i32, Arc<SemanticExpression>)> =
            phis.iter().map(|(id, home)| (*id, home.clone())).collect();
        for (local, home) in &phi_entries {
            let local = *local;
            if !self.phi_is_stable(local) {
                leaked.insert(local);
                continue;
            }
            let Some(local_writes) = self.writes.get(&local).cloned() else {
                leaked.insert(local);
                continue;
            };
            for (block_id, index, value) in &local_writes {
                let mut resolved_arm = self.resolve(value, 0);
                if matches!(resolved_arm, Some(Pointer::Phi(_)))
                    && let Some(boxed_arm) = self.unboxed_arm(value)
                {
                    resolved_arm = Some(boxed_arm);
                }
                let pointer = match resolved_arm.or_else(|| self.unboxed_arm(value)) {
                    Some(pointer) => pointer,
                    None => {
                        leaked.insert(local);
                        break;
                    }
                };
                let Some(read) = Self::read_with_phis(
                    &pointer,
                    &homes,
                    &phis,
                    &home.ty.clone(),
                    &home.evidence.clone(),
                ) else {
                    leaked.insert(local);
                    break;
                };
                let original_block = self
                    .method
                    .blocks
                    .iter()
                    .find(|candidate| candidate.id == *block_id)
                    .cloned();
                let Some(original_block) = original_block else {
                    leaked.insert(local);
                    break;
                };
                let mut statements: Vec<SemanticStatement> = rewritten
                    .get(block_id)
                    .map(|already| already.statements.to_vec())
                    .unwrap_or_else(|| original_block.statements.to_vec());
                let mapped_index = statement_index_map
                    .get(&(*block_id, *index))
                    .copied()
                    .unwrap_or(*index);
                let valid = mapped_index >= 0
                    && (mapped_index as usize) < statements.len()
                    && match &statements[mapped_index as usize].kind {
                        SemanticStatementKind::Assign { target, .. } => matches!(
                            &target.kind,
                            SemanticExpressionKind::Local { id, .. } if *id == local
                        ),
                        _ => false,
                    };
                if !valid {
                    leaked.insert(local);
                    break;
                }
                let mapped = mapped_index as usize;
                let evidence = statements[mapped].evidence.clone();
                statements[mapped] = SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: home.clone(),
                        value: read,
                    },
                    evidence,
                };
                rewritten.insert(
                    *block_id,
                    SemanticBlock::with_exception_successors(
                        *block_id,
                        Arc::from(statements),
                        original_block.exception_successors.clone(),
                    ),
                );
                folded += 1;
            }
        }

        // 改写之后还提到栈槽 / φ 的语句：定义自己（以及以它为基址的下一块 alloca、原样的别名拷贝）之外都是认不出的用法。
        for block in &self.method.blocks {
            let statements: Vec<SemanticStatement> = rewritten
                .get(&block.id)
                .map(|changed_block| changed_block.statements.to_vec())
                .unwrap_or_else(|| block.statements.to_vec());
            for statement in &statements {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && (self.allocations.contains(id)
                        || phis.contains_key(id)
                        || self.is_pointer_alias(*id)
                        || self.is_unread_arithmetic(statement))
                {
                    continue;
                }

                if let SemanticStatementKind::Assign { value: rhs, .. } = &statement.kind
                    && let Some(sub_amount) = self.try_disjoint_sub_allocation_amount(rhs)
                {
                    for expression in SemanticExpressionWalk::all(Some(&sub_amount)) {
                        if let SemanticExpressionKind::Local { id: amount_id, .. } =
                            &expression.kind
                        {
                            let amount_id = *amount_id;
                            if phis.contains_key(&amount_id) {
                                leaked.insert(amount_id);
                            }
                            if let Some(Pointer::Phi(amount_phi)) = self.resolve(&expression, 0)
                                && phis.contains_key(&amount_phi)
                            {
                                leaked.insert(amount_phi);
                            }
                            for slot in self.slots_behind(&expression) {
                                leaked.insert(slot);
                            }
                        }
                    }
                    continue;
                }

                for expression in SemanticExpressionWalk::all_statement(statement) {
                    let SemanticExpressionKind::Local { id, .. } = &expression.kind else {
                        continue;
                    };
                    let id = *id;
                    if phis.contains_key(&id) {
                        leaked.insert(id);
                    }
                    if let Some(Pointer::Phi(behind_phi)) = self.resolve(&expression, 0)
                        && phis.contains_key(&behind_phi)
                    {
                        leaked.insert(behind_phi);
                    }
                    for slot in self.slots_behind(&expression) {
                        leaked.insert(slot);
                    }
                }
            }
        }

        PlanResult {
            rewritten,
            folded,
            leaked,
        }
    }

    fn with_ty(
        expression: &Arc<SemanticExpression>,
        ty: TypeConstraint,
    ) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression {
            kind: expression.kind.clone(),
            ty,
            evidence: expression.evidence.clone(),
        })
    }

    fn assign_stmt(
        target: Arc<SemanticExpression>,
        value: Arc<SemanticExpression>,
        evidence: &EvidenceSet,
    ) -> SemanticStatement {
        SemanticStatement {
            kind: SemanticStatementKind::Assign { target, value },
            evidence: evidence.clone(),
        }
    }

    /// C# `Rewrite`（1426–1668 行）。`Tracing` 分支省略（见文件头）。
    fn rewrite(
        &self,
        statement: &SemanticStatement,
        homes: &HashMap<i32, Arc<SemanticExpression>>,
        phis: &mut HashMap<i32, Arc<SemanticExpression>>,
        phi_types: &mut HashMap<i32, TypeConstraint>,
        next_local: &mut i32,
    ) -> RewriteOutcome {
        let evidence = statement.evidence.clone();
        // 往 T 的存储里 memcpy 之后的 GC 写屏障：只删提到本方法栈槽 / φ 的那几次。
        if let SemanticStatementKind::Expression { value } = &statement.kind
            && matches!(
                &value.kind,
                SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if name.as_ref() == "il2cpp.write_barrier"
            )
            && SemanticExpressionWalk::all(Some(value)).iter().any(|node| {
                matches!(&node.kind, SemanticExpressionKind::Local { id, .. }
                    if phis.contains_key(id))
                    || matches!(&node.kind, SemanticExpressionKind::Local { .. })
                        && !self.slots_behind(node).is_empty()
            })
        {
            return RewriteOutcome::Dropped;
        }

        if let SemanticStatementKind::Assign {
            target,
            value: passed_rhs,
        } = &statement.kind
            && let SemanticExpressionKind::Local { id: passed_id, .. } = &target.kind
        {
            let passed_id = *passed_id;
            if let Some(passed_pointer) = self.branch_passed_value(passed_id) {
                // 拆箱交的值：类型是引用臂那次转换写明的 T（见 UnboxedPassedValue）。
                let conversion: Option<Arc<SemanticExpression>> =
                    if matches!(passed_pointer, Pointer::Unboxed(_)) {
                        self.writes.get(&passed_id).and_then(|ws| {
                            ws.iter().find_map(|write| match &write.2.kind {
                                SemanticExpressionKind::Unary { operator, .. }
                                    if operator.as_ref() == "cast" =>
                                {
                                    Some(write.2.clone())
                                }
                                _ => None,
                            })
                        })
                    } else {
                        None
                    };
                let passed_type = match &conversion {
                    Some(conversion) => conversion.ty.clone(),
                    None => Self::tested_type(&passed_pointer, homes),
                };
                if let SemanticExpressionKind::Local { id: source_id, .. } = &passed_rhs.kind {
                    let source_id = *source_id;
                    if self.resolve(passed_rhs, 0).is_none()
                        && self.branch_passed_value(source_id).as_ref() == Some(&passed_pointer)
                    {
                        return RewriteOutcome::Statement(Self::assign_stmt(
                            Self::with_ty(target, passed_type.clone()),
                            Self::with_ty(passed_rhs, passed_type),
                            &evidence,
                        ));
                    }
                }
                let phi_home = Self::ensure_phi(
                    &passed_pointer,
                    phis,
                    phi_types,
                    &passed_type,
                    &evidence,
                    next_local,
                );
                if let Some(passed_value) = Self::read_with_phi_home(
                    &passed_pointer,
                    homes,
                    phi_home,
                    &passed_type,
                    &evidence,
                ) {
                    return RewriteOutcome::Statement(Self::assign_stmt(
                        Self::with_ty(target, passed_value.ty.clone()),
                        passed_value,
                        &evidence,
                    ));
                }
            }
        }

        // 两臂现在写的是同一个值：按 T 是不是值类型分叉已经没有意义。
        if let SemanticStatementKind::ConditionalBranch {
            condition: arm_test,
            true_block: when_true,
            false_block: when_false,
        } = &statement.kind
            && self.is_value_type_test(arm_test).is_some()
            && let Some(true_locals) = self.only_passes_values(*when_true)
            && let Some(false_locals) = self.only_passes_values(*when_false)
            && true_locals == false_locals
        {
            return RewriteOutcome::Statement(SemanticStatement {
                kind: SemanticStatementKind::Branch {
                    target_block: *when_true,
                },
                evidence: evidence.clone(),
            });
        }

        // 内联的 UnBox_Any：两臂把同样的对象交给同样的局部再汇合。留 castclass 那一臂。
        if let SemanticStatementKind::ConditionalBranch {
            condition: unbox_test,
            true_block: unbox_arm,
            false_block: cast_arm,
        } = &statement.kind
            && let Some(value_type_when_true) = self.is_value_type_test(unbox_test)
            && let Some((unboxed, unbox_join)) = self.only_converts_objects(*unbox_arm)
            && let Some((cast, cast_join)) = self.only_converts_objects(*cast_arm)
            && unbox_join == cast_join
            && unboxed.len() == cast.len()
            && unboxed.iter().all(|(key, value)| {
                cast.get(key)
                    .is_some_and(|other| SemanticDefinitions::structurally_equal(value, other))
            })
        {
            return RewriteOutcome::Statement(SemanticStatement {
                kind: SemanticStatementKind::Branch {
                    target_block: if value_type_when_true {
                        *cast_arm
                    } else {
                        *unbox_arm
                    },
                },
                evidence: evidence.clone(),
            });
        }

        // 调用已经定名，实参数组里那一格没人读了：只是数据指针写进帧，不算用法。
        if let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &statement.kind
            && name.as_ref() == "store.unknown"
            && arguments.len() >= 2
            && matches!(self.resolve(&arguments[0], 0), Some(Pointer::Slot(_)))
            && (arguments.len() == 2
                || arguments.len() == 3
                    && matches!(arguments[2].kind, SemanticExpressionKind::Constant { .. }))
        {
            let form = AddressForm::of(&Arc::new(arguments[1].clone()), &self.definitions);
            if form.is_frame() {
                let extra = if arguments.len() > 2 {
                    SemanticConstants::try_int64(&arguments[2]).unwrap_or(0)
                } else {
                    0
                };
                if !self.frame_cell_is_read(form.constant + extra) {
                    return RewriteOutcome::Dropped;
                }
            }
        }

        // 往 T 形参传值的那一臂把值拷进交出去的那块：这次拷贝就是对那个局部的赋值。
        let passing_copy = self
            .try_copy(statement, "memcpy")
            .or_else(|| self.try_copy(statement, "memmove"));
        if let Some(copy) = &passing_copy
            && let Some((passing_target, passing_from)) = self.passing_copy(copy)
        {
            let passing_type = Self::tested_type(&passing_from, homes);
            let phi_home = Self::ensure_phi(
                &passing_from,
                phis,
                phi_types,
                &passing_type,
                &evidence,
                next_local,
            );
            return match Self::read_with_phi_home(
                &passing_from,
                homes,
                phi_home,
                &passing_type,
                &evidence,
            ) {
                Some(passing_value) => RewriteOutcome::Statement(Self::assign_stmt(
                    Self::with_ty(&passing_target, passing_value.ty.clone()),
                    passing_value,
                    &evidence,
                )),
                None => RewriteOutcome::Dropped,
            };
        }

        if let Some(copy) = &self
            .try_copy(statement, "memcpy")
            .or_else(|| self.try_copy(statement, "memmove"))
            && let Some(arguments) = Self::intrinsic_arguments(copy)
            && arguments.len() >= 3
            && let Some(copied) = self.try_type_of_size(&Arc::new(arguments[2].clone()))
        {
            let type_ = Self::token_type(&copied);
            let known_destination = self
                .resolve(&arguments[0], 0)
                .or_else(|| Self::written_parameter(&arguments[0]))
                .or_else(|| Self::value_storage(&arguments[0], &type_));
            let known_source = self
                .resolve(&arguments[1], 0)
                .or_else(|| self.unboxed(&arguments[1]))
                .or_else(|| Self::value_storage(&arguments[1], &type_));
            let slot_token_ok = |destination: &Pointer| -> bool {
                match destination {
                    Pointer::Slot(slot) => self
                        .slots
                        .get(slot)
                        .is_some_and(|token| Self::same_token(token, &copied)),
                    _ => true,
                }
            };
            if let (Some(destination), Some(source)) =
                (known_destination.clone(), known_source.clone())
                && !matches!(destination, Pointer::Phi(_))
                && slot_token_ok(&destination)
            {
                let phi_home =
                    Self::ensure_phi(&source, phis, phi_types, &type_, &evidence, next_local);
                if let Some(value) =
                    Self::read_with_phi_home(&source, homes, phi_home, &type_, &evidence)
                {
                    if matches!(destination, Pointer::Return) {
                        return RewriteOutcome::Statement(SemanticStatement {
                            kind: SemanticStatementKind::Return { value: Some(value) },
                            evidence: evidence.clone(),
                        });
                    }
                    if let Some(target) = Self::write(&destination, homes, &type_, &evidence) {
                        return RewriteOutcome::Statement(Self::assign_stmt(
                            target, value, &evidence,
                        ));
                    }
                }
            } else if let (Some(raw_read_dest), None) =
                (known_destination.clone(), known_source.clone())
                && !matches!(raw_read_dest, Pointer::Phi(_))
                && slot_token_ok(&raw_read_dest)
                && let Some(read_type_key) = Self::key_of(&type_)
                && let Some(Pointer::Raw(raw_address)) =
                    self.unmanaged_raw_pointer(&arguments[1], phis)
            {
                // ECMA-335 ldobj !!T：从非托管裸指针拷贝 sizeof(T) 到 T 槽/返回槽。
                let read_value = Self::make_unsafe_read_unaligned(
                    &raw_address,
                    &read_type_key,
                    &type_,
                    &evidence,
                );
                if matches!(raw_read_dest, Pointer::Return) {
                    return RewriteOutcome::Statement(SemanticStatement {
                        kind: SemanticStatementKind::Return {
                            value: Some(read_value),
                        },
                        evidence: evidence.clone(),
                    });
                }
                if let Some(read_target) = Self::write(&raw_read_dest, homes, &type_, &evidence) {
                    return RewriteOutcome::Statement(Self::assign_stmt(
                        read_target,
                        read_value,
                        &evidence,
                    ));
                }
            } else if known_destination.is_none()
                && let Some(raw_write_src) = known_source.clone()
                && !matches!(raw_write_src, Pointer::Return)
                && let Some(write_type_key) = Self::key_of(&type_)
                && let Some(Pointer::Raw(raw_address)) =
                    self.unmanaged_raw_pointer(&arguments[0], phis)
            {
                // ECMA-335 stobj !!T：把 T 值拷贝到非托管裸指针。
                let phi_home = Self::ensure_phi(
                    &raw_write_src,
                    phis,
                    phi_types,
                    &type_,
                    &evidence,
                    next_local,
                );
                if let Some(written_value) =
                    Self::read_with_phi_home(&raw_write_src, homes, phi_home, &type_, &evidence)
                {
                    return RewriteOutcome::Statement(Self::make_unsafe_write_unaligned(
                        &raw_address,
                        &written_value,
                        &write_type_key,
                        &type_,
                        &evidence,
                    ));
                }
            }
        }

        if let Some(clear) = self.try_copy(statement, "memset")
            && let Some(arguments) = Self::intrinsic_arguments(&clear)
            && arguments.len() >= 3
            && SemanticConstants::try_int64(&arguments[1]) == Some(0)
            && let Some(cleared) = self.try_type_of_size(&Arc::new(arguments[2].clone()))
            && let Some(zeroed) = self.resolve(&arguments[0], 0)
            && (!matches!(zeroed, Pointer::Slot(_))
                || matches!(&zeroed, Pointer::Slot(slot)
                    if self.slots.get(slot)
                        .is_some_and(|token| Self::same_token(token, &cleared))))
        {
            let type_ = Self::token_type(&cleared);
            let initial = Arc::new(SemanticExpression::new(
                SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: Arc::from("Default"),
                    arguments: Arc::from(Vec::<SemanticExpression>::new()),
                    access: None,
                    is_slot_address: false,
                    access_width: 0,
                    structure_return: None,
                    calls_resolved_method: false,
                    float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                    argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                    usage_method: None,
                    usage_field: None,
                },
                type_.clone(),
                evidence.clone(),
            ));
            if matches!(zeroed, Pointer::Return) {
                return RewriteOutcome::Statement(SemanticStatement {
                    kind: SemanticStatementKind::Return {
                        value: Some(initial),
                    },
                    evidence: evidence.clone(),
                });
            }
            if let Some(target) = Self::write(&zeroed, homes, &type_, &evidence) {
                return RewriteOutcome::Statement(Self::assign_stmt(target, initial, &evidence));
            }
        }

        // 在栈块上就地调结构体构造：块的局部就是 `new T(args)`。
        if let SemanticStatementKind::Expression { value } = &statement.kind
            && let SemanticExpressionKind::Call {
                method: Some(constructor),
                receiver: Some(constructed),
                arguments: construct_args,
                parameter_types: construct_params,
                ..
            } = &value.kind
            && constructor.name.as_ref() == ".ctor"
            && let Some(built) = self
                .resolve(constructed, 0)
                .filter(|built| !matches!(built, Pointer::Phi(_) | Pointer::Return))
        {
            let built_probe_type = Self::tested_type(&built, homes);
            if let Some(built_target) = Self::write(&built, homes, &built_probe_type, &evidence)
                && let Some(built_type) = Self::key_of(&built_target.ty)
                && TypeKey::same_definition(&constructor.declaring_type, &built_type)
            {
                let creation = Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::NewObject {
                        object_type: built_type,
                        arguments: construct_args.clone(),
                        parameter_types: construct_params.clone(),
                        members: Arc::from(Vec::<khymics_core::model::FieldKey>::new()),
                        collection_items: Arc::from(Vec::<
                            khymics_core::ir::CollectionInitializerItem,
                        >::new()),
                    },
                    built_target.ty.clone(),
                    value.evidence.clone(),
                ));
                let assign_statement = Self::assign_stmt(built_target, creation, &evidence);
                let mut built_local = *next_local;
                let mapped = Self::map_statement(&assign_statement, &mut |expression: Arc<
                    SemanticExpression,
                >| {
                    self.rewrite_use(expression, homes, phis, phi_types, &mut built_local)
                });
                *next_local = built_local;
                return RewriteOutcome::Statement(mapped);
            }
        }

        // 返回 T 的被调方把结果写进调用方给的数据指针。
        if let Some(call) = self.structure_return_call(statement)
            && let SemanticExpressionKind::Call {
                structure_return: Some(written),
                ..
            } = &call.kind
        {
            let written = written.clone();
            if let Some(result) = self
                .resolve(&written, 0)
                .filter(|result| !matches!(result, Pointer::Phi(_) | Pointer::Return))
                && let Some(result_target) =
                    Self::write(&result, homes, &call.ty.clone(), &evidence)
            {
                let call_without_sret = Self::call_with_structure_return(&call, None);
                let assign_statement =
                    Self::assign_stmt(result_target, call_without_sret, &evidence);
                let mut returned_local = *next_local;
                let mapped = Self::map_statement(&assign_statement, &mut |expression: Arc<
                    SemanticExpression,
                >| {
                    self.rewrite_use(expression, homes, phis, phi_types, &mut returned_local)
                });
                *next_local = returned_local;
                return RewriteOutcome::Statement(mapped);
            }
        }

        // il2cpp_codegen_write_instance_field_data 收成的 `obj.field = src`，src 仍是 T 的数据指针。
        if let SemanticStatementKind::Assign {
            target: field_target,
            value: stored,
        } = &statement.kind
            && matches!(&field_target.kind, SemanticExpressionKind::Field { .. })
            && let Some(field_type) = Self::shared_value_type(&field_target.ty)
                .or_else(|| self.stored_slot_type(&field_target.ty, stored))
            && let Some(stored_pointer) = self.resolve(stored, 0)
            && !matches!(stored_pointer, Pointer::Return)
            && !(matches!(stored.kind, SemanticExpressionKind::Local { .. })
                && matches!(stored_pointer, Pointer::Field(_) | Pointer::Parameter(_)))
        {
            let phi_home = Self::ensure_phi(
                &stored_pointer,
                phis,
                phi_types,
                &field_type,
                &evidence,
                next_local,
            );
            // C# 以引用同一性排除「读回的就是存进去的那颗」；Rust 以结构等价近似（见文件头约定）。
            if let Some(stored_value) =
                Self::read_with_phi_home(&stored_pointer, homes, phi_home, &field_type, &evidence)
                && stored_value.as_ref() != stored.as_ref()
            {
                let mut field_local = *next_local;
                let rewritten_field =
                    Self::top_down(field_target.clone(), &mut |expression: Arc<
                        SemanticExpression,
                    >| {
                        self.rewrite_use(expression, homes, phis, phi_types, &mut field_local)
                    });
                *next_local = field_local;
                return RewriteOutcome::Statement(Self::assign_stmt(
                    rewritten_field,
                    stored_value,
                    &evidence,
                ));
            }
        }

        let phi_definition = if let SemanticStatementKind::Assign { target, .. } = &statement.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
        {
            phis.contains_key(id)
        } else {
            false
        };
        if phi_definition {
            return RewriteOutcome::Statement(statement.clone());
        }

        let mut allocated = *next_local;
        let mapped = Self::map_statement(statement, &mut |expression: Arc<SemanticExpression>| {
            self.rewrite_use(expression, homes, phis, phi_types, &mut allocated)
        });
        *next_local = allocated;
        RewriteOutcome::Statement(mapped)
    }

    /// C# `Map`（1670–1692 行）。
    fn map_statement<F>(statement: &SemanticStatement, rewrite: &mut F) -> SemanticStatement
    where
        F: FnMut(Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>>,
    {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                let new_target = if matches!(target.kind, SemanticExpressionKind::Local { .. }) {
                    target.clone()
                } else {
                    Self::top_down(target.clone(), rewrite)
                };
                let new_value = Self::top_down(value.clone(), rewrite);
                if Arc::ptr_eq(&new_target, target) && Arc::ptr_eq(&new_value, value) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: new_target,
                            value: new_value,
                        },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            SemanticStatementKind::Expression { value } => {
                let new_value = Self::top_down(value.clone(), rewrite);
                if Arc::ptr_eq(&new_value, value) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::Expression { value: new_value },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            SemanticStatementKind::Return { value: Some(value) } => {
                let new_value = Self::top_down(value.clone(), rewrite);
                if Arc::ptr_eq(&new_value, value) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::Return {
                            value: Some(new_value),
                        },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => {
                let new_condition = Self::top_down(condition.clone(), rewrite);
                if Arc::ptr_eq(&new_condition, condition) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::ConditionalBranch {
                            condition: new_condition,
                            true_block: *true_block,
                            false_block: *false_block,
                        },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => {
                let new_value = Self::top_down(value.clone(), rewrite);
                if Arc::ptr_eq(&new_value, value) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::Throw {
                            value: new_value,
                            runtime_raised: *runtime_raised,
                            is_rethrow: *is_rethrow,
                        },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            _ => statement.clone(),
        }
    }

    /// C# `TopDown`（1694–1777 行）：先看整棵，认不出再进子表达式。
    fn top_down<F>(expression: Arc<SemanticExpression>, rewrite: &mut F) -> Arc<SemanticExpression>
    where
        F: FnMut(Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>>,
    {
        if let Some(replaced) = rewrite(expression.clone()) {
            return replaced;
        }
        match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                let new_left = Self::top_down(left.clone(), rewrite);
                let new_right = Self::top_down(right.clone(), rewrite);
                if Arc::ptr_eq(&new_left, left) && Arc::ptr_eq(&new_right, right) {
                    expression
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Binary {
                            operator: operator.clone(),
                            left: new_left,
                            right: new_right,
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::Unary { operator, operand } => {
                let new_operand = Self::top_down(operand.clone(), rewrite);
                if Arc::ptr_eq(&new_operand, operand) {
                    expression
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Unary {
                            operator: operator.clone(),
                            operand: new_operand,
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static,
            } => {
                let new_receiver = Self::top_down(receiver.clone(), rewrite);
                if Arc::ptr_eq(&new_receiver, receiver) {
                    expression
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Field {
                            key: key.clone(),
                            receiver: Some(new_receiver),
                            is_static: *is_static,
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => {
                let new_array = Self::top_down(array.clone(), rewrite);
                let new_index = Self::top_down(index.clone(), rewrite);
                let new_second = second
                    .as_ref()
                    .map(|trailing| Self::top_down(trailing.clone(), rewrite));
                let new_extra = Self::arguments(extra_indices, rewrite);
                if Arc::ptr_eq(&new_array, array)
                    && Arc::ptr_eq(&new_index, index)
                    && match (&new_second, second) {
                        (None, None) => true,
                        (Some(next), Some(original)) => Arc::ptr_eq(next, original),
                        _ => false,
                    }
                    && Arc::ptr_eq(&new_extra, extra_indices)
                {
                    expression
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::ArrayElement {
                            array: new_array,
                            index: new_index,
                            second: new_second,
                            extra_indices: new_extra,
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::Call {
                method,
                display_name,
                receiver,
                arguments,
                dispatch,
                parameter_types,
                structure_return,
                inlined_accessor,
                inlined_field,
                hidden_method_info,
                runtime_method_stack_offset,
                generic_arguments_proven,
                instance_value_return,
                usage_instance,
                receiver_read,
                limited_argument,
                is_fully_shared_callee,
                shared_generic_pointer_param_mask,
            } => {
                let new_receiver = receiver
                    .as_ref()
                    .map(|original| Self::top_down(original.clone(), rewrite));
                let new_arguments = Self::arguments(arguments, rewrite);
                let receiver_same = match (&new_receiver, receiver) {
                    (None, None) => true,
                    (Some(next), Some(original)) => Arc::ptr_eq(next, original),
                    _ => false,
                };
                if receiver_same && Arc::ptr_eq(&new_arguments, arguments) {
                    expression
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Call {
                            method: method.clone(),
                            display_name: display_name.clone(),
                            receiver: new_receiver,
                            arguments: new_arguments,
                            dispatch: *dispatch,
                            parameter_types: parameter_types.clone(),
                            structure_return: structure_return.clone(),
                            inlined_accessor: *inlined_accessor,
                            inlined_field: inlined_field.clone(),
                            hidden_method_info: hidden_method_info.clone(),
                            runtime_method_stack_offset: *runtime_method_stack_offset,
                            generic_arguments_proven: *generic_arguments_proven,
                            instance_value_return: instance_value_return.clone(),
                            usage_instance: usage_instance.clone(),
                            receiver_read: *receiver_read,
                            limited_argument: *limited_argument,
                            is_fully_shared_callee: *is_fully_shared_callee,
                            shared_generic_pointer_param_mask: *shared_generic_pointer_param_mask,
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic { operation: _,
                name,
                access,
                is_slot_address,
                access_width,
                structure_return,
                calls_resolved_method,
                float_registers,
                argument_registers,
                usage_method,
                usage_field,
                arguments,
            } => {
                let new_arguments = Self::arguments(arguments, rewrite);
                if Arc::ptr_eq(&new_arguments, arguments) {
                    expression
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                            name: name.clone(),
                            arguments: new_arguments,
                            access: access.clone(),
                            is_slot_address: *is_slot_address,
                            access_width: *access_width,
                            structure_return: structure_return.clone(),
                            calls_resolved_method: *calls_resolved_method,
                            float_registers: float_registers.clone(),
                            argument_registers: argument_registers.clone(),
                            usage_method: usage_method.clone(),
                            usage_field: usage_field.clone(),
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                parameter_types,
                members,
                collection_items,
            } => {
                let new_arguments = Self::arguments(arguments, rewrite);
                if Arc::ptr_eq(&new_arguments, arguments) {
                    expression
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::NewObject {
                            object_type: object_type.clone(),
                            arguments: new_arguments,
                            parameter_types: parameter_types.clone(),
                            members: members.clone(),
                            collection_items: collection_items.clone(),
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            _ => expression,
        }
    }

    fn arguments<F>(
        arguments: &Arc<[SemanticExpression]>,
        rewrite: &mut F,
    ) -> Arc<[SemanticExpression]>
    where
        F: FnMut(Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>>,
    {
        let mut builder: Option<Vec<SemanticExpression>> = None;
        for (index, argument) in arguments.iter().enumerate() {
            let argument_arc = Arc::new(argument.clone());
            let rebuilt = Self::top_down(argument_arc.clone(), rewrite);
            if !Arc::ptr_eq(&rebuilt, &argument_arc) {
                let builder = builder.get_or_insert_with(|| arguments.to_vec());
                builder[index] = (*rebuilt).clone();
            }
        }
        builder.map(Arc::from).unwrap_or_else(|| arguments.clone())
    }

    /// C# `RewriteUse`（1779–2030 行）。
    #[allow(clippy::too_many_lines)]
    fn rewrite_use(
        &self,
        expression: Arc<SemanticExpression>,
        homes: &HashMap<i32, Arc<SemanticExpression>>,
        phis: &mut HashMap<i32, Arc<SemanticExpression>>,
        phi_types: &mut HashMap<i32, TypeConstraint>,
        next_local: &mut i32,
    ) -> Option<Arc<SemanticExpression>> {
        // Box(T, src)：装进去的是 src 指着的那个 T。
        if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &expression.kind
            && (expression.intrinsic_kind() == Some(SemanticIntrinsicKind::Box)
                || expression.runtime_operation()
                    == Some(super::runtime_operations::RuntimeOperation::Box))
            && arguments.len() >= 2
            && let Some(boxed) = self
                .resolve(&arguments[1], 0)
                .filter(|boxed| !matches!(boxed, Pointer::Return))
        {
            let type_ = self
                .try_token(&Arc::new(arguments[0].clone()))
                .map(|token| Self::token_type(&token))
                .unwrap_or_else(|| expression.ty.clone());
            let phi_home = Self::ensure_phi(
                &boxed,
                phis,
                phi_types,
                &type_,
                &expression.evidence,
                next_local,
            );
            let read =
                Self::read_with_phi_home(&boxed, homes, phi_home, &type_, &expression.evidence);
            // 类型 usage 的值形一律写成引用（为了 object_new），值类型按 metadata 认。
            let boxes_value = match &read {
                Some(read) => match &read.ty {
                    TypeConstraint::ManagedValue { .. } => true,
                    TypeConstraint::ManagedReference {
                        ty: Some(boxed_key),
                        ..
                    } => {
                        self.instance_lookup()
                            .and_then(|lookup| lookup.is_value_type(boxed_key, None))
                            == Some(true)
                    }
                    _ => false,
                },
                None => false,
            };
            if boxes_value {
                let read = read?;
                return Some(Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::Unary {
                        operator: Arc::from("box"),
                        operand: read,
                    },
                    TypeConstraint::ManagedReference {
                        ty: Some(TypeKey::new("mscorlib.dll", "System", "Object")),
                        evidence: expression.evidence.clone(),
                    },
                    expression.evidence.clone(),
                )));
            }
            return read;
        }

        // 往 T 形参传值：值类型传数据指针，引用类型传指针里的那个引用。
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && matches!(name.as_ref(), "cselect" | "ssa.select")
            && arguments.len() == 3
            && let Some(positive) = self.is_value_type_test(&arguments[0])
        {
            let (pointer_arm, reference_arm) = if positive {
                (&arguments[1], &arguments[2])
            } else {
                (&arguments[2], &arguments[1])
            };
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name: reference_name,
                arguments: reference_args,
                ..
            } = &reference_arm.kind
                && reference_name.as_ref() == "load.unknown"
                && reference_args.len() == 1
                && let Some(passed) = self
                    .resolve(pointer_arm, 0)
                    .filter(|passed| !matches!(passed, Pointer::Return))
                && let Some(again) = self.resolve(&reference_args[0], 0)
                && again == passed
            {
                let type_ = Self::shared_value_type(&expression.ty)
                    .or_else(|| Self::shared_value_type(&reference_arm.ty))
                    .unwrap_or_else(|| expression.ty.clone());
                let phi_home = Self::ensure_phi(
                    &passed,
                    phis,
                    phi_types,
                    &type_,
                    &expression.evidence,
                    next_local,
                );
                return Self::read_with_phi_home(
                    &passed,
                    homes,
                    phi_home,
                    &type_,
                    &expression.evidence,
                );
            }
        }

        // 约束调用的接收者、按 T 读出来的值：数据指针上那一读就是值本身。
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && name.as_ref() == "load.unknown"
            && arguments.len() == 1
            && let Some(loaded) = self
                .resolve(&arguments[0], 0)
                .filter(|loaded| !matches!(loaded, Pointer::Return))
        {
            let loaded_type = Self::shared_value_type(&expression.ty)
                .or_else(|| match &loaded {
                    Pointer::Slot(slot) => match &expression.ty {
                        TypeConstraint::ManagedValue { ty: load_key, .. } => self
                            .slots
                            .get(slot)
                            .and_then(|token| Self::key_of(&Self::token_type(token)))
                            .and_then(|slot_key| {
                                TypeKey::same_definition(load_key, &slot_key)
                                    .then(|| expression.ty.clone())
                            }),
                        _ => None,
                    },
                    _ => None,
                })
                .or_else(|| match &loaded {
                    Pointer::Element { array, .. }
                        if matches!(expression.ty, TypeConstraint::Unknown { .. }) =>
                    {
                        let peeled = FullySharedValueFolding::peel(array, &self.definitions);
                        ManagedArrayType::try_element(&peeled.ty)
                            .and_then(|element_type| Self::shared_value_type(&element_type))
                    }
                    _ => None,
                });
            if let Some(loaded_type) = loaded_type {
                let phi_home = Self::ensure_phi(
                    &loaded,
                    phis,
                    phi_types,
                    &loaded_type,
                    &expression.evidence,
                    next_local,
                );
                return Self::read_with_phi_home(
                    &loaded,
                    homes,
                    phi_home,
                    &loaded_type,
                    &expression.evidence,
                );
            }
        }

        // 问的是 src 指着的那个 T 是不是 null。
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
            && matches!(operator.as_ref(), "==" | "!=")
        {
            let probed: Option<Arc<SemanticExpression>> = if Self::is_null(right) {
                Some(left.clone())
            } else if Self::is_null(left) {
                Some(right.clone())
            } else {
                None
            };
            if let Some(probed) = probed {
                let tested = match &probed.kind {
                    SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } if name.as_ref() == "load.unknown" && arguments.len() == 1 => {
                        self.resolve(&arguments[0], 0)
                    }
                    _ => self
                        .resolve(&probed, 0)
                        .filter(|tested| matches!(tested, Pointer::Slot(_))),
                };
                if let Some(tested) =
                    tested.filter(|tested| !matches!(tested, Pointer::Return | Pointer::Phi(_)))
                {
                    let tested_type = Self::tested_type(&tested, homes);
                    if let Some(value) = Self::read_with_phis(
                        &tested,
                        homes,
                        phis,
                        &tested_type,
                        &expression.evidence,
                    ) {
                        return Some(Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Binary {
                                operator: operator.clone(),
                                left: value.clone(),
                                right: Arc::new(SemanticExpression {
                                    kind: SemanticExpressionKind::Constant {
                                        value: ConstValue::Null,
                                        written_to_register: false,
                                    },
                                    ty: value.ty.clone(),
                                    evidence: expression.evidence.clone(),
                                }),
                            },
                            ty: expression.ty.clone(),
                            evidence: expression.evidence.clone(),
                        }));
                    }
                }
            }
        }

        // 经槽的数据指针读写槽里那颗结构体的字段：落在槽的局部上。
        if let SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            is_static,
        } = &expression.kind
            && matches!(receiver.kind, SemanticExpressionKind::Local { .. })
            && let Some(Pointer::Slot(owner)) = self.resolve(receiver, 0)
            && let Some(owner_home) = homes.get(&owner).cloned()
            && let Some(owner_type) = self
                .slots
                .get(&owner)
                .and_then(|token| Self::key_of(&Self::token_type(token)))
            && TypeKey::same_definition(&key.declaring_type, &owner_type)
        {
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: key.clone(),
                    receiver: Some(owner_home),
                    is_static: *is_static,
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }));
        }

        // 值类型实例方法接收者与调用实参统一改写。
        if let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver,
            arguments,
            dispatch,
            parameter_types,
            structure_return,
            inlined_accessor,
            inlined_field,
            hidden_method_info,
            runtime_method_stack_offset,
            generic_arguments_proven,
            instance_value_return,
            usage_instance,
            receiver_read,
            limited_argument,
            is_fully_shared_callee,
            shared_generic_pointer_param_mask,
        } = &expression.kind
        {
            let declaring_is_system_object = |method_key: &MethodKey| -> bool {
                method_key.declaring_type.namespace.as_ref() == "System"
                    && matches!(
                        method_key.declaring_type.name.as_ref(),
                        "Object" | "ValueType" | "Enum"
                    )
            };
            let mut rewritten_receiver: Option<Arc<SemanticExpression>> = None;
            if let Some(receiver_local) = receiver.as_ref()
                && matches!(receiver_local.kind, SemanticExpressionKind::Local { .. })
                && let Some(method_key) = method.as_ref()
                && let Some(Pointer::Slot(target)) = self.resolve(receiver_local, 0)
                && let Some(receiver_home) = homes.get(&target).cloned()
                && (declaring_is_system_object(method_key)
                    || self
                        .slots
                        .get(&target)
                        .and_then(|token| Self::key_of(&Self::token_type(token)))
                        .is_some_and(|receiver_type| {
                            TypeKey::same_definition(&method_key.declaring_type, &receiver_type)
                                || self.instance_lookup().and_then(|lookup| {
                                    lookup.is_assignable_to(
                                        &receiver_type,
                                        &method_key.declaring_type,
                                        None,
                                    )
                                }) == Some(true)
                        }))
            {
                rewritten_receiver = Some(receiver_home);
            } else if let (Some(raw_receiver), Some(constrained_method)) =
                (receiver.as_ref(), method.as_ref())
                && let Some(Pointer::Element { array, index }) = self.resolve(raw_receiver, 0)
                && let Some(elem_type) = {
                    let peeled = FullySharedValueFolding::peel(&array, &self.definitions);
                    ManagedArrayType::try_element(&peeled.ty)
                }
                && (declaring_is_system_object(constrained_method)
                    || Self::shared_value_type(&elem_type).is_some())
            {
                rewritten_receiver = Some(Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::ArrayElement {
                        array: array.clone(),
                        index: index.clone(),
                        second: None,
                        extra_indices: Arc::from(Vec::<SemanticExpression>::new()),
                    },
                    Self::shared_value_type(&elem_type).unwrap_or(elem_type),
                    raw_receiver.evidence.clone(),
                )));
            }

            let mut builder: Option<Vec<SemanticExpression>> = None;
            let mut replaced_args: HashSet<usize> = HashSet::default();
            if !parameter_types.is_empty() {
                for index in 0..arguments.len().min(parameter_types.len()) {
                    let argument = &arguments[index];
                    let replacement: Option<Arc<SemanticExpression>> = match &parameter_types[index]
                    {
                        TypeConstraint::ManagedByRef {
                            ty: pointee,
                            evidence: by_ref_evidence,
                            ..
                        } => self
                            .resolve(argument, 0)
                            .filter(|referenced| {
                                !matches!(referenced, Pointer::Return | Pointer::Phi(_))
                            })
                            .and_then(|referenced| {
                                let variable_type = match pointee {
                                    Some(pointee_key) => TypeConstraint::ManagedReference {
                                        ty: Some(pointee_key.clone()),
                                        evidence: by_ref_evidence.clone(),
                                    },
                                    None => argument.ty.clone(),
                                };
                                Self::write(
                                    &referenced,
                                    homes,
                                    &variable_type,
                                    &expression.evidence,
                                )
                            }),
                        TypeConstraint::ManagedValue { .. } => {
                            let by_value = parameter_types[index].clone();
                            if (Self::shared_value_type(&by_value).is_some()
                                || self.depends_on_shared(&by_value))
                                && !matches!(argument.ty, TypeConstraint::ManagedValue { .. })
                            {
                                self.resolve(argument, 0)
                                    .filter(|passed| {
                                        !matches!(passed, Pointer::Return | Pointer::Phi(_))
                                    })
                                    .and_then(|passed| {
                                        Self::read_with_phis(
                                            &passed,
                                            homes,
                                            phis,
                                            &by_value,
                                            &expression.evidence,
                                        )
                                    })
                            } else {
                                None
                            }
                        }
                        TypeConstraint::ManagedReference { .. } => {
                            let open_parameter = parameter_types[index].clone();
                            if Self::shared_value_type(&open_parameter).is_some() {
                                match self.resolve(argument, 0) {
                                    Some(Pointer::Slot(slot)) => {
                                        self.slots.get(&slot).and_then(|token| {
                                            let slot_type = Self::token_type(token);
                                            if matches!(
                                                slot_type,
                                                TypeConstraint::ManagedReference { .. }
                                                    | TypeConstraint::ManagedValue { .. }
                                            ) {
                                                Self::read_with_phis(
                                                    &Pointer::Slot(slot),
                                                    homes,
                                                    phis,
                                                    &slot_type,
                                                    &expression.evidence,
                                                )
                                            } else {
                                                None
                                            }
                                        })
                                    }
                                    _ => None,
                                }
                            } else {
                                None
                            }
                        }
                        _ => None,
                    };
                    if let Some(variable) = replacement {
                        let builder = builder.get_or_insert_with(|| arguments.to_vec());
                        builder[index] = (*variable).clone();
                        replaced_args.insert(index);
                    }
                }
            }

            if rewritten_receiver.is_none() && builder.is_none() {
                return None;
            }

            let mut local_next = *next_local;
            let mut recurse = |sub: Arc<SemanticExpression>| {
                self.rewrite_use(sub, homes, phis, phi_types, &mut local_next)
            };
            let final_receiver = match rewritten_receiver {
                Some(rewritten) => Some(rewritten),
                None => receiver
                    .as_ref()
                    .map(|original| Self::top_down(original.clone(), &mut recurse)),
            };
            for index in 0..arguments.len() {
                if replaced_args.contains(&index) {
                    continue;
                }
                let original = Arc::new(arguments[index].clone());
                let sub = Self::top_down(original.clone(), &mut recurse);
                if !Arc::ptr_eq(&sub, &original) {
                    let builder = builder.get_or_insert_with(|| arguments.to_vec());
                    builder[index] = (*sub).clone();
                }
            }
            *next_local = local_next;
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Call {
                    method: method.clone(),
                    display_name: display_name.clone(),
                    receiver: final_receiver,
                    arguments: builder.map(Arc::from).unwrap_or_else(|| arguments.clone()),
                    dispatch: *dispatch,
                    parameter_types: parameter_types.clone(),
                    structure_return: structure_return.clone(),
                    inlined_accessor: *inlined_accessor,
                    inlined_field: inlined_field.clone(),
                    hidden_method_info: hidden_method_info.clone(),
                    runtime_method_stack_offset: *runtime_method_stack_offset,
                    generic_arguments_proven: *generic_arguments_proven,
                    instance_value_return: instance_value_return.clone(),
                    usage_instance: usage_instance.clone(),
                    receiver_read: *receiver_read,
                    limited_argument: *limited_argument,
                    is_fully_shared_callee: *is_fully_shared_callee,
                    shared_generic_pointer_param_mask: *shared_generic_pointer_param_mask,
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }));
        }

        // 构造调用分配折叠之后成了 `new T(args)`：实参同上。
        if let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            parameter_types,
            members,
            collection_items,
        } = &expression.kind
            && !parameter_types.is_empty()
        {
            let mut builder: Option<Vec<SemanticExpression>> = None;
            let mut replaced_args: HashSet<usize> = HashSet::default();
            for index in 0..arguments.len().min(parameter_types.len()) {
                let argument = &arguments[index];
                let replacement: Option<Arc<SemanticExpression>> = match &parameter_types[index] {
                    TypeConstraint::ManagedValue { .. } => {
                        let by_value = parameter_types[index].clone();
                        if (Self::shared_value_type(&by_value).is_some()
                            || self.depends_on_shared(&by_value))
                            && !matches!(argument.ty, TypeConstraint::ManagedValue { .. })
                        {
                            self.resolve(argument, 0)
                                .filter(|passed| {
                                    !matches!(passed, Pointer::Return | Pointer::Phi(_))
                                })
                                .and_then(|passed| {
                                    Self::read_with_phis(
                                        &passed,
                                        homes,
                                        phis,
                                        &by_value,
                                        &expression.evidence,
                                    )
                                })
                        } else {
                            None
                        }
                    }
                    TypeConstraint::ManagedReference { .. } => {
                        let open_parameter = parameter_types[index].clone();
                        if Self::shared_value_type(&open_parameter).is_some() {
                            match self.resolve(argument, 0) {
                                Some(Pointer::Slot(slot)) => {
                                    self.slots.get(&slot).and_then(|token| {
                                        let slot_type = Self::token_type(token);
                                        if matches!(
                                            slot_type,
                                            TypeConstraint::ManagedReference { .. }
                                                | TypeConstraint::ManagedValue { .. }
                                        ) {
                                            Self::read_with_phis(
                                                &Pointer::Slot(slot),
                                                homes,
                                                phis,
                                                &slot_type,
                                                &expression.evidence,
                                            )
                                        } else {
                                            None
                                        }
                                    })
                                }
                                _ => None,
                            }
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                if let Some(variable) = replacement {
                    let builder = builder.get_or_insert_with(|| arguments.to_vec());
                    builder[index] = (*variable).clone();
                    replaced_args.insert(index);
                }
            }

            if builder.is_none() {
                return None;
            }
            let mut builder = builder.unwrap();
            let mut local_next = *next_local;
            let mut recurse = |sub: Arc<SemanticExpression>| {
                self.rewrite_use(sub, homes, phis, phi_types, &mut local_next)
            };
            for index in 0..arguments.len() {
                if replaced_args.contains(&index) {
                    continue;
                }
                let original = Arc::new(arguments[index].clone());
                let sub = Self::top_down(original.clone(), &mut recurse);
                if !Arc::ptr_eq(&sub, &original) {
                    builder[index] = (*sub).clone();
                }
            }
            *next_local = local_next;
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::NewObject {
                    object_type: object_type.clone(),
                    arguments: Arc::from(builder),
                    parameter_types: parameter_types.clone(),
                    members: members.clone(),
                    collection_items: collection_items.clone(),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }));
        }

        None
    }

    /// C# `TestedType`（2032–2039 行）。
    fn tested_type(
        pointer: &Pointer,
        homes: &HashMap<i32, Arc<SemanticExpression>>,
    ) -> TypeConstraint {
        match pointer {
            Pointer::Slot(slot) => homes
                .get(slot)
                .map(|home| home.ty.clone())
                .unwrap_or_else(|| TypeConstraint::unknown(EvidenceSet::empty())),
            Pointer::Parameter(parameter) => parameter.ty.clone(),
            Pointer::Field(field) => field.ty.clone(),
            _ => TypeConstraint::unknown(EvidenceSet::empty()),
        }
    }

    /// C# `EnsurePhi`（2041–2062 行）。
    fn ensure_phi(
        pointer: &Pointer,
        phis: &mut HashMap<i32, Arc<SemanticExpression>>,
        phi_types: &mut HashMap<i32, TypeConstraint>,
        ty: &TypeConstraint,
        evidence: &EvidenceSet,
        next_local: &mut i32,
    ) -> Option<Arc<SemanticExpression>> {
        let Pointer::Phi(local) = pointer else {
            return None;
        };
        if let Some(home) = phis.get(local) {
            return Some(home.clone());
        }
        let home = Arc::new(SemanticExpression::local(
            *next_local,
            None,
            ty.clone(),
            evidence.clone(),
        ));
        *next_local += 1;
        phis.insert(*local, home.clone());
        phi_types.insert(*local, ty.clone());
        Some(home)
    }

    /// C# `Read`（2064–2080 行，带 phiHome 形）。
    fn read_with_phi_home(
        pointer: &Pointer,
        homes: &HashMap<i32, Arc<SemanticExpression>>,
        phi_home: Option<Arc<SemanticExpression>>,
        ty: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        match pointer {
            Pointer::Slot(slot) => homes.get(slot).cloned(),
            Pointer::Parameter(parameter) => Some(parameter.clone()),
            Pointer::Element { array, index } => Some(Arc::new(SemanticExpression::new(
                SemanticExpressionKind::ArrayElement {
                    array: array.clone(),
                    index: index.clone(),
                    second: None,
                    extra_indices: Arc::from(Vec::<SemanticExpression>::new()),
                },
                ty.clone(),
                evidence.clone(),
            ))),
            Pointer::Field(field) => Some(Self::on_home(field, homes)),
            Pointer::Unboxed(boxed) => Some(Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Unary {
                    operator: Arc::from("cast"),
                    operand: boxed.clone(),
                },
                ty.clone(),
                evidence.clone(),
            ))),
            Pointer::Phi(_) => phi_home,
            Pointer::Value(variable) => Some(variable.clone()),
            Pointer::Return | Pointer::Raw(_) => None,
        }
    }

    /// C# `Read`（2082–2088 行，带 phis 字典形）。
    fn read_with_phis(
        pointer: &Pointer,
        homes: &HashMap<i32, Arc<SemanticExpression>>,
        phis: &HashMap<i32, Arc<SemanticExpression>>,
        ty: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let phi_home = match pointer {
            Pointer::Phi(local) => phis.get(local).cloned(),
            _ => None,
        };
        Self::read_with_phi_home(pointer, homes, phi_home, ty, evidence)
    }

    /// C# `Write`（2090–2103 行）。
    fn write(
        pointer: &Pointer,
        homes: &HashMap<i32, Arc<SemanticExpression>>,
        ty: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        match pointer {
            Pointer::Slot(slot) => homes.get(slot).cloned(),
            Pointer::Parameter(parameter) => Some(parameter.clone()),
            Pointer::Element { array, index } => Some(Arc::new(SemanticExpression::new(
                SemanticExpressionKind::ArrayElement {
                    array: array.clone(),
                    index: index.clone(),
                    second: None,
                    extra_indices: Arc::from(Vec::<SemanticExpression>::new()),
                },
                ty.clone(),
                evidence.clone(),
            ))),
            Pointer::Field(field) => Some(Self::on_home(field, homes)),
            Pointer::Value(variable) => Some(variable.clone()),
            Pointer::Unboxed(_) | Pointer::Phi(_) | Pointer::Return | Pointer::Raw(_) => None,
        }
    }

    /// C# `OnHome`（2109–2112 行）。
    fn on_home(
        field: &Arc<SemanticExpression>,
        homes: &HashMap<i32, Arc<SemanticExpression>>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            is_static,
        } = &field.kind
        else {
            return field.clone();
        };
        if let SemanticExpressionKind::Local { id, .. } = &receiver.kind
            && let Some(home) = homes.get(id)
        {
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: key.clone(),
                    receiver: Some(home.clone()),
                    is_static: *is_static,
                },
                ty: field.ty.clone(),
                evidence: field.evidence.clone(),
            });
        }
        field.clone()
    }

    /// C# `StoredSlotType`（2118–2124 行）。
    fn stored_slot_type(
        &self,
        field_type: &TypeConstraint,
        stored: &SemanticExpression,
    ) -> Option<TypeConstraint> {
        let TypeConstraint::ManagedValue { ty: held, .. } = field_type else {
            return None;
        };
        let Pointer::Slot(slot) = self.resolve(stored, 0)? else {
            return None;
        };
        let slot_type = Self::key_of(&Self::token_type(self.slots.get(&slot)?))?;
        TypeKey::same_definition(held, &slot_type).then(|| field_type.clone())
    }

    /// C# `ValueStorage`（2126–2131 行）。
    fn value_storage(expression: &SemanticExpression, copied: &TypeConstraint) -> Option<Pointer> {
        let SemanticExpressionKind::Local { .. } = &expression.kind else {
            return None;
        };
        let TypeConstraint::ManagedValue { ty: held, .. } = &expression.ty else {
            return None;
        };
        let type_key = Self::key_of(copied)?;
        TypeKey::same_definition(held, &type_key)
            .then(|| Pointer::Value(Arc::new(expression.clone())))
    }

    /// C# `KeyOf`（2133–2139 行）。
    fn key_of(ty: &TypeConstraint) -> Option<TypeKey> {
        match ty {
            TypeConstraint::ManagedValue { ty: key, .. } => Some(key.clone()),
            TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
            _ => None,
        }
    }

    /// C# `Resolve`（2141–2248 行）。
    fn resolve(&self, expression: &SemanticExpression, depth: i32) -> Option<Pointer> {
        if depth > 12 {
            return None;
        }
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => {
                let id = *id;
                if self.slots.contains_key(&id) {
                    return if self.excluded.contains(&id) {
                        None
                    } else {
                        Some(Pointer::Slot(id))
                    };
                }
                if let Some(definition) = self.definitions.get(&id) {
                    return self.resolve(definition, depth + 1);
                }
                if self.excluded.contains(&id) {
                    return None;
                }
                let Some(writes) = self.writes.get(&id) else {
                    return None;
                };
                if writes.len() < 2 {
                    return None;
                }
                let writes = writes.clone();
                let mut has_genuine_pointer_arm = false;
                for (_, _, written) in &writes {
                    let arm = self.resolve(written, depth + 1);
                    if matches!(arm, Some(Pointer::Return)) {
                        return None;
                    }
                    if matches!(arm, Some(Pointer::Phi(_))) {
                        // 多处赋值的纯托管对象局部作为外层 φ 的一路时按拆箱源处理。
                        if self.unboxed_arm(written).is_some() {
                            has_genuine_pointer_arm = true;
                            continue;
                        }
                        return None;
                    }
                    if let Some(arm) = arm {
                        if matches!(arm, Pointer::Slot(_) | Pointer::Element { .. })
                            || matches!(
                                written.ty,
                                TypeConstraint::NativePointer { .. }
                                    | TypeConstraint::ManagedByRef { .. }
                                    | TypeConstraint::Unknown { .. }
                            )
                            || matches!(&written.ty, TypeConstraint::Integer { width: 64, .. })
                        {
                            has_genuine_pointer_arm = true;
                        }
                        continue;
                    }
                    if self.unboxed_arm(written).is_none() {
                        return None;
                    }
                    has_genuine_pointer_arm = true;
                }
                // 幂等性守卫：所有分支都是已折叠的普通值时不再当作 PhiPointer。
                if !has_genuine_pointer_arm
                    && !matches!(
                        expression.ty,
                        TypeConstraint::NativePointer { .. }
                            | TypeConstraint::ManagedByRef { .. }
                            | TypeConstraint::Unknown { .. }
                    )
                    && !matches!(&expression.ty, TypeConstraint::Integer { width: 64, .. })
                {
                    return None;
                }
                Some(Pointer::Phi(id))
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.as_ref() == "runtime.shared_return" =>
            {
                Some(Pointer::Return)
            }
            SemanticExpressionKind::Parameter { .. }
                if Self::is_struct_marker(&expression.ty)
                    || self.depends_on_shared(&expression.ty)
                    || self.is_unconstrained_shared_type_parameter(&expression.ty) =>
            {
                Some(Pointer::Parameter(Arc::new(expression.clone())))
            }
            SemanticExpressionKind::Field { .. }
                if Self::shared_value_type(&expression.ty).is_some()
                    || self.depends_on_shared(&expression.ty)
                    || Self::is_struct_marker(&expression.ty) =>
            {
                Some(Pointer::Field(Arc::new(expression.clone())))
            }
            _ => {
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &expression.kind
                    && matches!(name.as_ref(), "cselect" | "ssa.select")
                    && arguments.len() == 3
                    && self.is_value_type_test(&arguments[0]).is_some()
                {
                    let first = self
                        .shared_parameter(&arguments[1])
                        .or_else(|| self.spilled_parameter(&arguments[1]))
                        .or_else(|| self.dereferenced_shared_parameter(&arguments[1]));
                    let second = self
                        .shared_parameter(&arguments[2])
                        .or_else(|| self.spilled_parameter(&arguments[2]))
                        .or_else(|| self.dereferenced_shared_parameter(&arguments[2]));
                    if let (Some(first), Some(second)) = (first, second) {
                        let index_of = |parameter: &Arc<SemanticExpression>| -> Option<i32> {
                            match &parameter.kind {
                                SemanticExpressionKind::Parameter { index, .. } => Some(*index),
                                _ => None,
                            }
                        };
                        if index_of(&first).is_some() && index_of(&first) == index_of(&second) {
                            return Some(Pointer::Parameter(first));
                        }
                    }
                }
                self.try_element(expression)
                    .map(|(array, index)| Pointer::Element { array, index })
            }
        }
    }

    /// C# `WrittenParameter`（2251–2254 行）。
    fn written_parameter(destination: &SemanticExpression) -> Option<Pointer> {
        if matches!(destination.kind, SemanticExpressionKind::Parameter { .. })
            && Self::shared_value_type(&destination.ty).is_some()
        {
            Some(Pointer::Parameter(Arc::new(destination.clone())))
        } else {
            None
        }
    }

    /// C# `UnboxedArm`（2263–2264 行）。
    fn unboxed_arm(&self, value: &SemanticExpression) -> Option<Pointer> {
        self.is_boxed_object(value, &mut HashSet::default())
            .then(|| Pointer::Unboxed(Arc::new(value.clone())))
    }

    /// C# `Unboxed`（2267–2268 行）。
    fn unboxed(&self, source: &SemanticExpression) -> Option<Pointer> {
        self.is_boxed_object(source, &mut HashSet::default())
            .then(|| Pointer::Unboxed(Arc::new(source.clone())))
    }

    /// C# `IsBoxedObject`（2270–2320 行）。
    fn is_boxed_object(&self, value: &SemanticExpression, visited: &mut HashSet<i32>) -> bool {
        let peeled = FullySharedValueFolding::peel(&Arc::new(value.clone()), &self.definitions);
        if let TypeConstraint::ManagedReference {
            ty: Some(boxed), ..
        } = &peeled.ty
            && !Self::is_shared_key(boxed)
            && !ManagedArrayType::is_array_key(boxed)
        {
            return true;
        }
        let is_box_unary = matches!(
            &peeled.kind,
            SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "box"
        );
        let is_box_intrinsic = peeled.intrinsic_kind() == Some(SemanticIntrinsicKind::Box)
            || peeled.runtime_operation() == Some(super::runtime_operations::RuntimeOperation::Box);
        if is_box_unary || is_box_intrinsic {
            return true;
        }
        if let SemanticExpressionKind::ArrayElement { array, .. } = &peeled.kind
            && let Some(element) = {
                let array_peeled = FullySharedValueFolding::peel(array, &self.definitions);
                ManagedArrayType::try_element(&array_peeled.ty)
            }
            && let TypeConstraint::ManagedReference { ty: Some(held), .. } = &element
            && !Self::is_shared_key(held)
        {
            return true;
        }
        if let SemanticExpressionKind::Local { id, .. } = &peeled.kind {
            let id = *id;
            if !self.slots.contains_key(&id)
                && !self.allocations.contains(&id)
                && visited.insert(id)
                && let Some(writes) = self.writes.get(&id)
                && !writes.is_empty()
            {
                let writes = writes.clone();
                let mut saw_non_self = false;
                for (_, _, written) in &writes {
                    if matches!(&written.kind, SemanticExpressionKind::Local { id: same, .. } if *same == id)
                    {
                        continue;
                    }
                    saw_non_self = true;
                    if !self.is_boxed_object(written, visited) {
                        return false;
                    }
                }
                return saw_non_self;
            }
        }
        false
    }

    /// C# `IsPointerAlias`（2322–2325 行）。
    fn is_pointer_alias(&self, local: i32) -> bool {
        !self.slots.contains_key(&local)
            && self.definitions.get(&local).is_some_and(|definition| {
                matches!(
                    self.resolve(definition, 0),
                    Some(Pointer::Slot(_)) | Some(Pointer::Phi(_))
                )
            })
    }

    /// C# `IsUnreadArithmetic`（2331–2332 行）。
    fn is_unread_arithmetic(&self, statement: &SemanticStatement) -> bool {
        if let SemanticStatementKind::Assign { target, .. } = &statement.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
        {
            self.unread_arithmetic().contains(id)
        } else {
            false
        }
    }

    /// C# `UnreadArithmetic`（2337–2379 行，惰性缓存）。
    fn unread_arithmetic(&self) -> HashSet<i32> {
        if let Some(cached) = self.unread_arithmetic.borrow().as_ref() {
            return cached.clone();
        }
        let computed = self.compute_unread_arithmetic();
        *self.unread_arithmetic.borrow_mut() = Some(computed.clone());
        computed
    }

    fn compute_unread_arithmetic(&self) -> HashSet<i32> {
        fn arithmetic(value: &Arc<SemanticExpression>) -> bool {
            SemanticExpressionWalk::all(Some(value)).iter().all(|node| {
                matches!(
                    node.kind,
                    SemanticExpressionKind::Local { .. }
                        | SemanticExpressionKind::Constant { .. }
                        | SemanticExpressionKind::Binary { .. }
                ) || matches!(
                    &node.kind,
                    SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                        if matches!(name.as_ref(), STORE_WRITEBACK | ADDRESS_WRITEBACK)
                )
            })
        }
        // 读者：读到这个局部的语句是给哪个局部赋值（不是给局部赋值的语句记 -1）。
        let mut readers: HashMap<i32, HashSet<i32>> = HashMap::default();
        for block in &self.method.blocks {
            for statement in block.statements.iter() {
                let (reader, reads): (i32, Vec<Arc<SemanticExpression>>) =
                    if let SemanticStatementKind::Assign { target, value } = &statement.kind
                        && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    {
                        (*id, SemanticExpressionWalk::all(Some(value)))
                    } else {
                        (-1, SemanticExpressionWalk::all_statement(statement))
                    };
                for read in reads {
                    if let SemanticExpressionKind::Local { id, .. } = &read.kind {
                        readers.entry(*id).or_default().insert(reader);
                    }
                }
            }
        }
        let candidates: HashSet<i32> = self
            .writes
            .iter()
            .filter(|(_, list)| list.iter().all(|write| arithmetic(&write.2)))
            .map(|(id, _)| *id)
            .collect();
        let mut unread: HashSet<i32> = HashSet::default();
        let mut grown = true;
        while grown {
            grown = false;
            for local in &candidates {
                if !unread.contains(local)
                    && readers.get(local).is_none_or(|set| {
                        set.iter()
                            .all(|reader| reader == local || unread.contains(reader))
                    })
                {
                    unread.insert(*local);
                    grown = true;
                }
            }
        }
        unread
    }

    /// C# `SlotsBehind`（2389–2407 行）。
    fn slots_behind(&self, local: &Arc<SemanticExpression>) -> Vec<i32> {
        match self.resolve(local, 0) {
            Some(Pointer::Slot(slot)) => vec![slot],
            Some(Pointer::Phi(phi_local)) => {
                let mut result = Vec::new();
                if let Some(writes) = self.writes.get(&phi_local) {
                    for (_, _, written) in writes {
                        if let Some(Pointer::Slot(slot)) = self.resolve(written, 0) {
                            result.push(slot);
                        }
                    }
                }
                result
            }
            _ => Vec::new(),
        }
    }

    /// C# `PhiIsStable`（2412–2461 行）。`Tracing` 分支省略（见 `plan`）。
    fn phi_is_stable(&self, local: i32) -> bool {
        let blocks: HashMap<i32, &SemanticBlock> = self
            .method
            .blocks
            .iter()
            .map(|block| (block.id, block))
            .collect();
        let Some(local_writes) = self.writes.get(&local) else {
            return true;
        };
        for (block_id, index, _) in local_writes.clone() {
            let mut pending: Vec<(i32, i32)> = Vec::new();
            let mut seen: HashSet<(i32, i32)> = HashSet::default();
            pending.push((block_id, index + 1));
            while let Some((current, position)) = pending.pop() {
                if !seen.insert((current, position)) {
                    continue;
                }
                let Some(block) = blocks.get(&current).copied() else {
                    continue;
                };
                if position >= block.statements.len() as i32 {
                    for successor in SemanticReachability::statement_successors(block) {
                        pending.push((successor, 0));
                    }
                    continue;
                }
                let statement = &block.statements[position as usize];
                let uses = SemanticExpressionWalk::all_statement(statement)
                    .iter()
                    .any(|expression| {
                        matches!(&expression.kind, SemanticExpressionKind::Local { id, .. } if *id == local)
                    });
                if uses {
                    continue;
                }
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local)
                {
                    continue;
                }
                if Self::writes_memory(statement) {
                    return false;
                }
                pending.push((current, position + 1));
            }
        }
        true
    }

    /// C# `WritesMemory`（2463–2469 行）。
    fn writes_memory(statement: &SemanticStatement) -> bool {
        if matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. }) {
            return true;
        }
        if let SemanticStatementKind::Assign { target, .. } = &statement.kind
            && !matches!(target.kind, SemanticExpressionKind::Local { .. })
        {
            return true;
        }
        SemanticExpressionWalk::all_statement(statement)
            .iter()
            .any(|expression| match &expression.kind {
                SemanticExpressionKind::Call { .. }
                | SemanticExpressionKind::NewObject { .. }
                | SemanticExpressionKind::NewArray { .. } => true,
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                    name.starts_with("call.") || name.starts_with("store.")
                }
                _ => false,
            })
    }

    /// C# `TryAllocation`（2471–2497 行）：经 F7 Allocations 的自由函数 + `AllocShape` 投影。
    fn try_allocation(
        &self,
        value: &SemanticExpression,
    ) -> Option<(Arc<SemanticExpression>, bool)> {
        FullySharedValueFolding::try_allocation(value, &self.alloc_shape)
    }

    /// C# `IsStackBase`（2660–2694 行）：经 `AllocShape` 投影（同一判据与记忆表）。
    fn is_stack_base(&self, expression: &SemanticExpression, depth: i32) -> bool {
        self.alloc_shape.is_stack_base(expression, depth)
    }

    /// C# `Terms`（2738–2764 行）：经 F7 自由函数。
    fn terms(
        &self,
        expression: &Arc<SemanticExpression>,
        depth: i32,
    ) -> Vec<Arc<SemanticExpression>> {
        FullySharedValueFolding::terms(expression, &self.definitions, depth)
    }

    /// C# `TryTypeOfSize`（2767–2780 行）：经 F7 自由函数。
    fn try_type_of_size(
        &self,
        expression: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        FullySharedValueFolding::try_type_of_size(
            expression,
            &self.definitions,
            Some(self.size_offset),
        )
    }

    /// C# `TryToken`（3073–3078 行）：经 F7 自由函数。
    fn try_token(&self, expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        FullySharedValueFolding::try_token(expression, &self.definitions)
    }

    /// C# `PeelThroughCasts`（3359–3374 行）：经 F7 自由函数。
    fn peel_through_casts(&self, expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        FullySharedValueFolding::peel_through_casts(expression, &self.definitions)
    }

    /// C# `BranchPassedValue`（2786–2859 行）。
    fn branch_passed_value(&self, local: i32) -> Option<Pointer> {
        let mut visited: Option<HashSet<i32>> = None;
        self.branch_passed_value_inner(local, &mut visited)
    }

    fn branch_passed_value_inner(
        &self,
        local: i32,
        visited: &mut Option<HashSet<i32>>,
    ) -> Option<Pointer> {
        let writes = self.writes.get(&local)?;
        if writes.len() < 2 {
            return None;
        }
        let writes = writes.clone();
        // 引用类型那臂是 `x = *src`，值类型那臂是 `x = src`（或把 src 拷进一块 P 再 `x = P`）。
        let mut deref_pointer: Option<Pointer> = None;
        let mut direct_pointer: Option<Pointer> = None;
        let mut forwarded_pointer: Option<Pointer> = None;
        let mut reference_blocks: HashSet<i32> = HashSet::default();
        for (block_id, _, written) in &writes {
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &written.kind
                && name.as_ref() == "load.unknown"
                && arguments.len() == 1
            {
                let Some(resolved_deref) = self.resolve(&arguments[0], 0) else {
                    return None;
                };
                if matches!(resolved_deref, Pointer::Return | Pointer::Phi(_))
                    || deref_pointer
                        .as_ref()
                        .is_some_and(|deref| deref != &resolved_deref)
                {
                    return None;
                }
                deref_pointer = Some(resolved_deref);
                reference_blocks.insert(*block_id);
                continue;
            }
            if let Some(arm) = self.resolve(written, 0) {
                if matches!(arm, Pointer::Return | Pointer::Phi(_))
                    || direct_pointer.as_ref().is_some_and(|direct| direct != &arm)
                {
                    return None;
                }
                direct_pointer = Some(arm);
                continue;
            }
            if let SemanticExpressionKind::Local { id: other_id, .. } = &written.kind {
                let other_id = *other_id;
                let added = {
                    let seen = visited.get_or_insert_with(|| {
                        let mut set = HashSet::default();
                        set.insert(local);
                        set
                    });
                    seen.insert(other_id)
                };
                if added
                    && let Some(forwarded) = self.branch_passed_value_inner(other_id, visited)
                    && (forwarded_pointer.is_none()
                        || forwarded_pointer.as_ref() == Some(&forwarded))
                {
                    forwarded_pointer = Some(forwarded);
                    continue;
                }
            }
            return None;
        }
        let Some(deref_pointer) = deref_pointer else {
            return self.unboxed_passed_value(&writes);
        };
        if direct_pointer.is_none()
            || forwarded_pointer
                .as_ref()
                .is_some_and(|forwarded| forwarded != &deref_pointer)
        {
            return None;
        }
        let direct_pointer = direct_pointer.unwrap();
        // 值类型那臂交的也可以是 V 拷出来的一块 P（`memcpy(P, V, …)` 之后交 P）。
        if deref_pointer == direct_pointer
            || (matches!(direct_pointer, Pointer::Slot(_))
                && self.only_copied_from(&direct_pointer, &deref_pointer, local, &reference_blocks))
        {
            Some(deref_pointer)
        } else {
            None
        }
    }

    /// C# `UnboxedPassedValue`（2867–2915 行）。
    fn unboxed_passed_value(
        &self,
        writes: &[(i32, i32, Arc<SemanticExpression>)],
    ) -> Option<Pointer> {
        let mut boxed: Option<Arc<SemanticExpression>> = None;
        let mut pointer: Option<Pointer> = None;
        for (_, _, written) in writes {
            if let SemanticExpressionKind::Unary {
                operator,
                operand: converted,
            } = &written.kind
                && operator.as_ref() == "cast"
                && self.unboxed(converted).is_some()
            {
                if let Some(existing) = &boxed {
                    let converted_peeled =
                        FullySharedValueFolding::peel(converted, &self.definitions);
                    let existing_peeled =
                        FullySharedValueFolding::peel(existing, &self.definitions);
                    if !SemanticDefinitions::structurally_equal(&converted_peeled, &existing_peeled)
                    {
                        return None;
                    }
                }
                boxed = Some(converted.clone());
                continue;
            }
            match self.resolve(written, 0) {
                Some(arm @ Pointer::Slot(_))
                    if pointer.is_none() || pointer.as_ref() == Some(&arm) =>
                {
                    pointer = Some(arm);
                }
                _ => return None,
            }
        }
        let boxed = boxed?;
        let pointer = pointer?;
        let mut copies: i32 = 0;
        for block in &self.method.blocks {
            for statement in block.statements.iter() {
                let Some(call) = self
                    .try_copy(statement, "memcpy")
                    .or_else(|| self.try_copy(statement, "memmove"))
                else {
                    continue;
                };
                let Some(arguments) = Self::intrinsic_arguments(&call) else {
                    continue;
                };
                if arguments.len() < 2 {
                    continue;
                }
                if self.resolve(&arguments[0], 0).as_ref() == Some(&pointer) {
                    copies += 1;
                    let source_peeled = FullySharedValueFolding::peel(
                        &Arc::new(arguments[1].clone()),
                        &self.definitions,
                    );
                    let boxed_peeled = FullySharedValueFolding::peel(&boxed, &self.definitions);
                    if copies > 1
                        || self.unboxed(&arguments[1]).is_none()
                        || !SemanticDefinitions::structurally_equal(&source_peeled, &boxed_peeled)
                    {
                        return None;
                    }
                }
            }
        }
        if copies == 1 {
            self.unboxed(&boxed)
        } else {
            None
        }
    }

    /// C# `OnlyCopiedFrom`（2921–2941 行）。
    fn only_copied_from(
        &self,
        copy: &Pointer,
        source: &Pointer,
        passed: i32,
        reference_blocks: &HashSet<i32>,
    ) -> bool {
        let mut found = false;
        for block in &self.method.blocks {
            for statement in block.statements.iter() {
                let Some(call) = self
                    .try_copy(statement, "memcpy")
                    .or_else(|| self.try_copy(statement, "memmove"))
                else {
                    continue;
                };
                let Some(arguments) = Self::intrinsic_arguments(&call) else {
                    continue;
                };
                if arguments.len() < 2 {
                    continue;
                }
                let destination_matches = self.resolve(&arguments[0], 0).as_ref() == Some(copy);
                let into_passed = !reference_blocks.contains(&block.id)
                    && matches!(&arguments[0].kind, SemanticExpressionKind::Local { id, .. } if *id == passed);
                if destination_matches || into_passed {
                    if found || self.resolve(&arguments[1], 0).as_ref() != Some(source) {
                        return false;
                    }
                    found = true;
                }
            }
        }
        found
    }

    /// C# `OnlyPassesValues`（2948–2971 行）。
    fn only_passes_values(&self, block_id: i32) -> Option<HashSet<i32>> {
        let block = self.method.blocks.iter().find(|b| b.id == block_id)?;
        if block.statements.len() < 2
            || !matches!(
                block.statements.last().map(|s| &s.kind),
                Some(SemanticStatementKind::Branch { .. })
            )
        {
            return None;
        }
        let passing = &block.statements[..block.statements.len() - 1];
        if passing.is_empty() {
            return None;
        }
        let mut locals: HashSet<i32> = HashSet::default();
        for only in passing {
            let passed: Option<i32> = if let SemanticStatementKind::Assign { target, .. } =
                &only.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                Some(*id)
            } else if let Some(copy) = self
                .try_copy(only, "memcpy")
                .or_else(|| self.try_copy(only, "memmove"))
                && let Some((into, _)) = self.passing_copy(&copy)
            {
                match &into.kind {
                    SemanticExpressionKind::Local { id, .. } => Some(*id),
                    _ => None,
                }
            } else {
                None
            };
            let Some(local) = passed else {
                return None;
            };
            if self.branch_passed_value(local).is_none() || !locals.insert(local) {
                return None;
            }
        }
        Some(locals)
    }

    /// C# `PassingCopy`（2978–3027 行）。
    fn passing_copy(
        &self,
        copy: &Arc<SemanticExpression>,
    ) -> Option<(Arc<SemanticExpression>, Pointer)> {
        let arguments = Self::intrinsic_arguments(copy)?;
        if arguments.len() < 2 {
            return None;
        }
        if let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind {
            let direct_id = *id;
            if let Some(from) = self.branch_passed_value(direct_id)
                && let Some(source) = self.resolve(&arguments[1], 0)
                && source == from
            {
                return Some((Arc::new(arguments[0].clone()), from));
            }
        }
        let SemanticExpressionKind::Local { id: block, .. } = &arguments[0].kind else {
            return None;
        };
        let block = *block;
        if !self.slots.contains_key(&block) {
            return None;
        }
        let copied = self.resolve(&arguments[1], 0)?;
        let mut passed: Option<Arc<SemanticExpression>> = None;
        for statement in self
            .method
            .blocks
            .iter()
            .flat_map(|item| item.statements.iter())
        {
            if !SemanticExpressionWalk::all_statement(statement)
                .iter()
                .any(|node| matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == block))
            {
                continue;
            }
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == block)
            {
                continue;
            }
            if let SemanticStatementKind::Assign {
                target: holder,
                value: held,
            } = &statement.kind
                && let SemanticExpressionKind::Local { id: holder_id, .. } = &holder.kind
                && matches!(&held.kind, SemanticExpressionKind::Local { id: held_id, .. } if *held_id == block)
                && (passed.is_none()
                    || matches!(&passed.as_ref().map(|p| &p.kind), Some(SemanticExpressionKind::Local { id: known, .. }) if *known == *holder_id))
            {
                passed = Some(holder.clone());
                continue;
            }
            if let SemanticStatementKind::Assign { value, .. } = &statement.kind
                && let SemanticExpressionKind::Binary { operator, left, .. } = &value.kind
                && matches!(operator.as_ref(), "-" | "sub")
                && matches!(&left.kind, SemanticExpressionKind::Local { id, .. } if *id == block)
                && self.try_allocation(value).is_some()
            {
                continue;
            }
            let is_memset_of_block = self
                .try_copy(statement, "memset")
                .and_then(|cleared| Self::intrinsic_arguments(&cleared))
                .is_some_and(|args| {
                    args.first().is_some_and(|first| {
                        matches!(&first.kind, SemanticExpressionKind::Local { id, .. } if *id == block)
                    })
                });
            // C# 以引用同一性认「就是这次拷贝」；Rust 无引用同一性，以结构等价近似（同 F5c 约定）。
            let is_this_copy = self
                .try_copy(statement, "memcpy")
                .or_else(|| self.try_copy(statement, "memmove"))
                .is_some_and(|other| SemanticDefinitions::structurally_equal(&other, copy));
            if is_memset_of_block || is_this_copy {
                continue;
            }
            return None;
        }
        let passed = passed?;
        let SemanticExpressionKind::Local { id: passed_id, .. } = &passed.kind else {
            return None;
        };
        let through = self.branch_passed_value(*passed_id)?;
        (through == copied).then(|| (passed, through))
    }

    /// C# `OnlyConvertsObjects`（3033–3055 行）。
    fn only_converts_objects(
        &self,
        block_id: i32,
    ) -> Option<(IndexMap<i32, Arc<SemanticExpression>>, i32)> {
        let block = self.method.blocks.iter().find(|b| b.id == block_id)?;
        let (assigns, join) = match block.statements.last().map(|s| &s.kind) {
            Some(SemanticStatementKind::Branch { target_block }) => (
                &block.statements[..block.statements.len() - 1],
                *target_block,
            ),
            _ => return None,
        };
        if assigns.is_empty() {
            return None;
        }
        let mut converted: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
        for statement in assigns {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                return None;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                return None;
            };
            let source = FullySharedValueFolding::strip_casts(value);
            if !matches!(source.ty, TypeConstraint::ManagedReference { .. }) {
                return None;
            }
            if converted.insert(*id, source).is_some() {
                return None;
            }
        }
        let reads_converted = converted.values().any(|source| {
            SemanticExpressionWalk::all(Some(source)).iter().any(|node| {
                matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if converted.contains_key(id))
            })
        });
        if reads_converted {
            None
        } else {
            Some((converted, self.landing(join)))
        }
    }

    /// C# `Landing`（3058–3071 行）。
    fn landing(&self, mut block_id: i32) -> i32 {
        for _hop in 0..self.method.blocks.len() {
            let next = self
                .method
                .blocks
                .iter()
                .find(|candidate| candidate.id == block_id)
                .and_then(|block| {
                    if block.statements.len() == 1
                        && let SemanticStatementKind::Branch { target_block } =
                            &block.statements[0].kind
                    {
                        Some(*target_block)
                    } else {
                        None
                    }
                });
            match next {
                Some(next) => block_id = next,
                None => break,
            }
        }
        block_id
    }

    /// C# `IsValueTypeTest`（3081–3119 行）：条件成立即值类型时返回 `Some(positive)`。
    fn is_value_type_test(&self, condition: &SemanticExpression) -> Option<bool> {
        let sign_word = self.layout.class_value_type_word_displacement();
        if let Some(sign_word) = sign_word {
            let peeled =
                FullySharedValueFolding::peel(&Arc::new(condition.clone()), &self.definitions);
            if let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &peeled.kind
                && matches!(operator.as_ref(), "!=" | "==")
                && SemanticConstants::try_int64(right) == Some(0)
            {
                let masked = FullySharedValueFolding::peel(left, &self.definitions);
                if let SemanticExpressionKind::Binary {
                    operator: mask_op,
                    left: mask_left,
                    right: mask_right,
                } = &masked.kind
                    && matches!(mask_op.as_ref(), "&" | "and")
                {
                    let tested = if let Some(mask) = SemanticConstants::try_int64(mask_right) {
                        (mask == 0x8000_0000).then(|| mask_left.clone())
                    } else if let Some(mask) = SemanticConstants::try_int64(mask_left) {
                        (mask == 0x8000_0000).then(|| mask_right.clone())
                    } else {
                        None
                    };
                    if let Some(tested) = tested {
                        let through_casts = self.peel_through_casts(&tested);
                        if let SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        } = &through_casts.kind
                            && name.as_ref() == "load.unknown"
                            && arguments.len() == 2
                            && SemanticConstants::try_int64(&arguments[1]) == Some(sign_word)
                            && self.try_token(&Arc::new(arguments[0].clone())).is_some()
                        {
                            return Some(operator.as_ref() == "!=");
                        }
                    }
                }
            }
        }
        let word = self.layout.class_value_type_word_displacement()?;
        let peeled = FullySharedValueFolding::peel(&Arc::new(condition.clone()), &self.definitions);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "<" | ">=")
            || SemanticConstants::try_int64(right) != Some(0)
        {
            return None;
        }
        let through_casts = self.peel_through_casts(left);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &through_casts.kind
        else {
            return None;
        };
        if name.as_ref() != "load.unknown"
            || arguments.len() != 2
            || SemanticConstants::try_int64(&arguments[1]) != Some(word)
            || self.try_token(&Arc::new(arguments[0].clone())).is_none()
        {
            return None;
        }
        Some(operator.as_ref() == "<")
    }

    /// C# `SpilledParameter`（3127–3158 行）。
    fn spilled_parameter(
        &self,
        expression: &SemanticExpression,
    ) -> Option<Arc<SemanticExpression>> {
        // 来源引擎先答：这一格在整个方法里只被整格存过同一颗入口形参值时，它就是这个形参。
        if let Some(facts) = OriginScope::current()
            && let Some(types) = OriginScope::current_types()
            && let Some(address) = OriginScope::form_of(expression)
            && facts.classify(&address).kind == AddressKind::Frame
        {
            let cell = facts.classify(&address).offset;
            // C# `OriginSemanticFrame.For(facts, types, _method)`：无现成帧内容时现算。
            let frame_contents = super::origin_semantic_frame::OriginSemanticFrame::for_frame(
                &facts,
                &types,
                self.method,
            );
            let stored = frame_contents.only_value_stored_at(cell, cell + 8);
            if let Some(stored_id) = stored
                && let Some((entry, moved)) = facts.form_of(stored_id).try_single_root()
                && moved == 0
                && entry.kind == OriginRootKind::Entry
                && let Some(bound) = OriginScope::entry_expression(entry.value)
                && let Some(spilled) = self.shared_parameter(&bound)
            {
                return Some(spilled);
            }
        }
        let form = AddressForm::of(&Arc::new(expression.clone()), &self.definitions);
        if !form.is_frame() || self.frame_escapes.contains(&form.constant) {
            return None;
        }
        let stores: Vec<&FrameStore> = self
            .frame_stores
            .iter()
            .filter(|store| store.offset < form.constant + 8 && form.constant < store.offset + 8)
            .collect();
        if stores.is_empty() {
            return self
                .stack_parameters
                .get(&form.constant)
                .and_then(|incoming| self.shared_parameter(incoming));
        }
        if stores.len() == 1 && stores[0].offset == form.constant {
            return self.shared_parameter(&Arc::new(stores[0].value.clone()));
        }
        None
    }

    /// C# `FrameCellIsRead`（3163–3184 行）。
    fn frame_cell_is_read(&self, offset: i64) -> bool {
        if self
            .frame_escapes
            .iter()
            .any(|escaped| *escaped <= offset && offset < *escaped + 8)
        {
            return true;
        }
        for block in &self.method.blocks {
            for statement in block.statements.iter() {
                for node in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } = &node.kind
                        && name.starts_with("load.")
                        && !arguments.is_empty()
                    {
                        let form =
                            AddressForm::of(&Arc::new(arguments[0].clone()), &self.definitions);
                        if form.is_frame() {
                            let extra = if arguments.len() > 1 {
                                SemanticConstants::try_int64(&arguments[1]).unwrap_or(0)
                            } else {
                                0
                            };
                            let start = form.constant + extra;
                            if start < offset + 8 && offset < start + 16 {
                                return true;
                            }
                        }
                    }
                }
            }
        }
        false
    }

    /// C# `CollectFrameStores`（3186–3208 行）。
    fn collect_frame_stores(
        method: &SemanticMethod,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Vec<FrameStore> {
        let mut stores: Vec<FrameStore> = Vec::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                if let SemanticStatementKind::StoreIntrinsic {
                    name, arguments, ..
                } = &statement.kind
                    && matches!(name.as_ref(), "store.unknown" | "store.compound")
                    && let Some(destination) = store_destination_index(arguments)
                {
                    let form =
                        AddressForm::of(&Arc::new(arguments[destination].clone()), definitions);
                    if form.is_frame() {
                        // `stp x2, x1, [sp, #-32]` 一次写两格。
                        let mut offset = form.constant;
                        if destination + 1 < arguments.len()
                            && let Some(known) =
                                SemanticConstants::try_int64(&arguments[destination + 1])
                        {
                            offset += known;
                        }
                        for lane in 0..destination {
                            stores.push(FrameStore {
                                offset: offset + (lane as i64) * 8,
                                value: arguments[lane].clone(),
                                block: block.id,
                                index: index as i32,
                            });
                        }
                    }
                }
            }
        }
        stores
    }

    /// C# `CollectFrameEscapes`（3211–3232 行）。
    fn collect_frame_escapes(
        method: &SemanticMethod,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> HashSet<i64> {
        let mut escapes: HashSet<i64> = HashSet::default();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for node in SemanticExpressionWalk::all_statement(statement) {
                    let arguments: &[SemanticExpression] = match &node.kind {
                        SemanticExpressionKind::Call { arguments, .. } => arguments,
                        SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        } if name.starts_with("call.") => arguments,
                        _ => &[],
                    };
                    for argument in arguments {
                        let form = AddressForm::of(&Arc::new(argument.clone()), definitions);
                        if form.is_frame() {
                            escapes.insert(form.constant);
                        }
                    }
                }
            }
        }
        escapes
    }

    /// C# `DereferencedSharedParameter`（3238–3241 行）。
    fn dereferenced_shared_parameter(
        &self,
        expression: &SemanticExpression,
    ) -> Option<Arc<SemanticExpression>> {
        let peeled =
            FullySharedValueFolding::peel(&Arc::new(expression.clone()), &self.definitions);
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &peeled.kind
            && name.as_ref() == "load.unknown"
            && arguments.len() == 1
        {
            self.shared_parameter(&arguments[0])
        } else {
            None
        }
    }

    /// C# `SharedParameter`（3243–3262 行）。
    fn shared_parameter(&self, expression: &SemanticExpression) -> Option<Arc<SemanticExpression>> {
        let mut current = Arc::new(expression.clone());
        for _depth in 0..8 {
            if matches!(current.kind, SemanticExpressionKind::Parameter { .. }) {
                return Self::shared_value_type(&current.ty).map(|_| current.clone());
            }
            let SemanticExpressionKind::Local { id, .. } = &current.kind else {
                return None;
            };
            current = self.definitions.get(id)?.clone();
        }
        None
    }

    /// C# `TryElement`（3268–3322 行）。
    fn try_element(
        &self,
        expression: &SemanticExpression,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        let element_size = self.layout.class_element_size_displacement()?;
        let mut constant: i64 = 0;
        let mut others: Vec<Arc<SemanticExpression>> = Vec::new();
        for term in self.terms(&Arc::new(expression.clone()), 0) {
            if let Some(value) = SemanticConstants::try_int64(&term) {
                constant += value;
            } else {
                others.push(term);
            }
        }
        // 下标 0 的元素：没有乘法那一项替它证明是数组，就看它声明成的类型是不是一维数组。
        if constant == ManagedArrayType::VECTOR_OFFSET as i64
            && others.len() == 1
            && self.is_vector_array(&others[0])
        {
            return Some((
                others[0].clone(),
                Arc::new(SemanticExpression::constant(
                    ConstValue::I32(0),
                    TypeConstraint::Integer {
                        width: 32,
                        signedness: Signedness::Signed,
                        evidence: expression.evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    },
                    expression.evidence.clone(),
                )),
            ));
        }
        if constant != ManagedArrayType::VECTOR_OFFSET as i64 || others.len() != 2 {
            return None;
        }
        for side in 0..2 {
            let array = others[side].clone();
            let peeled_other = FullySharedValueFolding::peel(&others[1 - side], &self.definitions);
            let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &peeled_other.kind
            else {
                continue;
            };
            if !matches!(operator.as_ref(), "*" | "mul") {
                continue;
            }
            if self.is_element_size_of(right, &array, element_size) {
                return Some((array, Self::strip_extension(left)));
            }
            if self.is_element_size_of(left, &array, element_size) {
                return Some((array, Self::strip_extension(right)));
            }
        }
        None
    }

    /// C# `IsVectorArray`（3327–3348 行）。
    fn is_vector_array(&self, value: &Arc<SemanticExpression>) -> bool {
        let peeled = FullySharedValueFolding::peel(value, &self.definitions);
        if ManagedArrayType::rank_of(&peeled.ty) == 1 || ManagedArrayType::rank_of(&value.ty) == 1 {
            return true;
        }
        let SemanticExpressionKind::Local { id, .. } = &value.kind else {
            return false;
        };
        if let Some(cached) = self.vector_array_locals.borrow().as_ref() {
            return cached.contains(id);
        }
        let computed: HashSet<i32> = self
            .method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .filter_map(|statement| match &statement.kind {
                SemanticStatementKind::Assign { target, .. } => Some(target),
                _ => None,
            })
            .filter_map(|target| match &target.kind {
                SemanticExpressionKind::Local { id, .. }
                    if ManagedArrayType::rank_of(&target.ty) == 1 =>
                {
                    Some(*id)
                }
                _ => None,
            })
            .collect();
        let result = computed.contains(id);
        *self.vector_array_locals.borrow_mut() = Some(computed);
        result
    }

    /// C# `IsElementSizeOf`（3350–3357 行）。
    fn is_element_size_of(
        &self,
        size: &Arc<SemanticExpression>,
        array: &Arc<SemanticExpression>,
        element_size: i64,
    ) -> bool {
        let through_casts = self.peel_through_casts(size);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &through_casts.kind
        else {
            return false;
        };
        if name.as_ref() != "load.unknown"
            || arguments.len() != 2
            || SemanticConstants::try_int64(&arguments[1]) != Some(element_size)
        {
            return false;
        }
        let klass =
            FullySharedValueFolding::peel(&Arc::new(arguments[0].clone()), &self.definitions);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name: klass_name,
            arguments: klass_args,
            ..
        } = &klass.kind
        else {
            return false;
        };
        if klass_name.as_ref() != "load.unknown" {
            return false;
        }
        let offset_ok = klass_args.len() == 1
            || klass_args.len() == 2 && SemanticConstants::try_int64(&klass_args[1]) == Some(0);
        offset_ok && self.same_value(&Arc::new(klass_args[0].clone()), array)
    }

    /// C# `SameValue`（3376–3377 行）：经 `Peel` 后按 `SemanticDump.Expression` 比对。
    /// 结构相等与 Debug 文本等价（`ConstValue` 浮点按位、NaN 彼此相等），且带指针快路径。
    fn same_value(&self, left: &Arc<SemanticExpression>, right: &Arc<SemanticExpression>) -> bool {
        let peeled_left = FullySharedValueFolding::peel(left, &self.definitions);
        let peeled_right = FullySharedValueFolding::peel(right, &self.definitions);
        peeled_left == peeled_right
    }

    /// C# `StripExtension`（3379–3382 行）。
    fn strip_extension(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        match &expression.kind {
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(operator.as_ref(), "sign_extend" | "zero_extend") =>
            {
                operand.clone()
            }
            _ => expression.clone(),
        }
    }

    /// C# `StructureReturnCall`（3398–3406 行）。
    fn structure_return_call(
        &self,
        statement: &SemanticStatement,
    ) -> Option<Arc<SemanticExpression>> {
        match &statement.kind {
            SemanticStatementKind::Expression { value } => {
                if let SemanticExpressionKind::Call {
                    structure_return: Some(_),
                    ..
                } = &value.kind
                {
                    Some(value.clone())
                } else {
                    None
                }
            }
            SemanticStatementKind::Assign { target, value }
                if matches!(
                    &value.kind,
                    SemanticExpressionKind::Call {
                        structure_return: Some(_),
                        ..
                    }
                ) =>
            {
                if let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && self.reads.get(id).copied().unwrap_or(0) == 0
                {
                    Some(value.clone())
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// C# `TryCopy`（3408–3434 行）。
    fn try_copy(
        &self,
        statement: &SemanticStatement,
        kind: &str,
    ) -> Option<Arc<SemanticExpression>> {
        let value: Arc<SemanticExpression> = match &statement.kind {
            SemanticStatementKind::Expression { value } => value.clone(),
            SemanticStatementKind::Assign { target, value } => {
                let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                    return None;
                };
                if self.reads.get(id).copied().unwrap_or(0) != 0 {
                    return None;
                }
                value.clone()
            }
            SemanticStatementKind::Return { value: Some(value) } => value.clone(),
            _ => return None,
        };
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
        else {
            return None;
        };
        let called_name: &str = name.as_ref();
        if arguments.len() < 3
            || !(called_name == kind || called_name.strip_prefix("call.") == Some(kind))
        {
            return None;
        }
        // return memcpy/memset(…) 只在写的是 il2cppRetVal 时才是 return 本身。
        if matches!(statement.kind, SemanticStatementKind::Return { .. })
            && !matches!(
                &arguments[0].kind,
                SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if name.as_ref() == "runtime.shared_return"
            )
        {
            return None;
        }
        Some(value)
    }

    fn intrinsic_arguments(
        expression: &Arc<SemanticExpression>,
    ) -> Option<Arc<[SemanticExpression]>> {
        match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => Some(arguments.clone()),
            _ => None,
        }
    }

    /// C# `call with { StructureReturn = null }`（1629 行）。
    fn call_with_structure_return(
        call: &Arc<SemanticExpression>,
        structure_return: Option<Arc<SemanticExpression>>,
    ) -> Arc<SemanticExpression> {
        match &call.kind {
            SemanticExpressionKind::Call {
                method,
                display_name,
                receiver,
                arguments,
                dispatch,
                parameter_types,
                inlined_accessor,
                inlined_field,
                hidden_method_info,
                runtime_method_stack_offset,
                generic_arguments_proven,
                instance_value_return,
                usage_instance,
                receiver_read,
                limited_argument,
                is_fully_shared_callee,
                shared_generic_pointer_param_mask,
                ..
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Call {
                    method: method.clone(),
                    display_name: display_name.clone(),
                    receiver: receiver.clone(),
                    arguments: arguments.clone(),
                    dispatch: *dispatch,
                    parameter_types: parameter_types.clone(),
                    structure_return,
                    inlined_accessor: *inlined_accessor,
                    inlined_field: inlined_field.clone(),
                    hidden_method_info: hidden_method_info.clone(),
                    runtime_method_stack_offset: *runtime_method_stack_offset,
                    generic_arguments_proven: *generic_arguments_proven,
                    instance_value_return: instance_value_return.clone(),
                    usage_instance: usage_instance.clone(),
                    receiver_read: *receiver_read,
                    limited_argument: *limited_argument,
                    is_fully_shared_callee: *is_fully_shared_callee,
                    shared_generic_pointer_param_mask: *shared_generic_pointer_param_mask,
                },
                ty: call.ty.clone(),
                evidence: call.evidence.clone(),
            }),
            _ => call.clone(),
        }
    }

    /// C# `UnmanagedRawPointer`（2502–2531 行）。
    fn unmanaged_raw_pointer(
        &self,
        expression: &SemanticExpression,
        phis: &HashMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Pointer> {
        if self.is_boxed_object(expression, &mut HashSet::default()) {
            return None;
        }
        for node in SemanticExpressionWalk::all(Some(&Arc::new(expression.clone()))) {
            match &node.kind {
                SemanticExpressionKind::Local { id, .. }
                    if self.slots.contains_key(id)
                        || self.allocations.contains(id)
                        || phis.contains_key(id) =>
                {
                    return None;
                }
                SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if name.as_ref() == "runtime.shared_return" =>
                {
                    return None;
                }
                _ => {}
            }
        }
        // 仅接受明确证成非托管裸指针的表达式；绝不把未定型的堆地址误当裸指针。
        if !self.is_proven_unmanaged_raw_pointer(expression, &mut HashSet::default()) {
            return None;
        }
        Some(Pointer::Raw(Arc::new(expression.clone())))
    }

    /// C# `IsProvenUnmanagedRawPointer`（2533–2580 行）。
    fn is_proven_unmanaged_raw_pointer(
        &self,
        expression: &SemanticExpression,
        visited: &mut HashSet<i32>,
    ) -> bool {
        let current = FullySharedValueFolding::strip_casts(&Arc::new(expression.clone()));
        let is_native_pointer = matches!(current.ty, TypeConstraint::NativePointer { .. });
        let is_intptr = match &current.ty {
            TypeConstraint::ManagedValue { ty: key, .. } => {
                key.namespace.as_ref() == "System"
                    && matches!(key.name.as_ref(), "IntPtr" | "UIntPtr")
            }
            _ => false,
        };
        if is_native_pointer || is_intptr {
            return true;
        }
        let is_proven_intrinsic = matches!(
            &current.kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(), "stackalloc" | "ptr.to_pointer")
        );
        let is_proven_call = matches!(
            &current.kind,
            SemanticExpressionKind::Call { method: Some(method), .. }
                if matches!(method.name.as_ref(), "AsPointer" | "ToPointer" | "AddrOfPinnedObject")
        );
        if is_proven_intrinsic || is_proven_call {
            return true;
        }
        if self.try_disjoint_sub_allocation_amount(&current).is_some() {
            return true;
        }
        if let SemanticExpressionKind::Local { id, .. } = &current.kind {
            let id = *id;
            if !self.slots.contains_key(&id)
                && !self.allocations.contains(&id)
                && visited.insert(id)
                && let Some(writes) = self.writes.get(&id)
                && !writes.is_empty()
            {
                let writes = writes.clone();
                let mut saw_non_zero = false;
                for (_, _, written) in &writes {
                    if SemanticConstants::try_int64(written) == Some(0) {
                        continue;
                    }
                    if !self.is_proven_unmanaged_raw_pointer(written, visited) {
                        return false;
                    }
                    saw_non_zero = true;
                }
                return saw_non_zero;
            }
        }
        false
    }

    /// C# `MakeUnsafeReadUnaligned`（2582–2604 行）。
    fn make_unsafe_read_unaligned(
        address: &Arc<SemanticExpression>,
        type_key: &TypeKey,
        ty: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        let raw_void_ptr = TypeConstraint::NativePointer {
            pointee: None,
            address_space: MemoryRegion::UnknownHeap,
            evidence: evidence.clone(),
        };
        let ptr_arg = if matches!(address.ty, TypeConstraint::NativePointer { .. }) {
            address.clone()
        } else {
            Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Unary {
                    operator: Arc::from("cast"),
                    operand: address.clone(),
                },
                raw_void_ptr.clone(),
                evidence.clone(),
            ))
        };
        Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Call {
                method: Some(
                    MethodKey::new(Self::unsafe_type_key(), "ReadUnaligned")
                        .with_generic_arity(1)
                        .with_generic_arguments(Arc::from(vec![type_key.clone()])),
                ),
                display_name: Arc::from("Unsafe.ReadUnaligned"),
                receiver: None,
                arguments: Arc::from(vec![(*ptr_arg).clone()]),
                dispatch: CallDispatch::Direct,
                parameter_types: Arc::from(vec![raw_void_ptr]),
                structure_return: None,
                inlined_accessor: InlinedAccessorKind::None,
                inlined_field: None,
                hidden_method_info: None,
                runtime_method_stack_offset: None,
                generic_arguments_proven: true,
                instance_value_return: None,
                usage_instance: None,
                receiver_read: None,
                limited_argument: None,
                is_fully_shared_callee: false,
                shared_generic_pointer_param_mask: 0,
            },
            ty.clone(),
            evidence.clone(),
        ))
    }

    /// C# `MakeUnsafeWriteUnaligned`（2606–2631 行）。
    fn make_unsafe_write_unaligned(
        address: &Arc<SemanticExpression>,
        value: &Arc<SemanticExpression>,
        type_key: &TypeKey,
        ty: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> SemanticStatement {
        let raw_void_ptr = TypeConstraint::NativePointer {
            pointee: None,
            address_space: MemoryRegion::UnknownHeap,
            evidence: evidence.clone(),
        };
        let ptr_arg = if matches!(address.ty, TypeConstraint::NativePointer { .. }) {
            address.clone()
        } else {
            Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Unary {
                    operator: Arc::from("cast"),
                    operand: address.clone(),
                },
                raw_void_ptr.clone(),
                evidence.clone(),
            ))
        };
        let void_type = TypeConstraint::ManagedValue {
            ty: TypeKey::new("mscorlib.dll", "System", "Void"),
            evidence: evidence.clone(),
        };
        let call = Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Call {
                method: Some(
                    MethodKey::new(Self::unsafe_type_key(), "WriteUnaligned")
                        .with_generic_arity(1)
                        .with_generic_arguments(Arc::from(vec![type_key.clone()])),
                ),
                display_name: Arc::from("Unsafe.WriteUnaligned"),
                receiver: None,
                arguments: Arc::from(vec![
                    SemanticExpression::clone(&*ptr_arg),
                    SemanticExpression::clone(&*value),
                ]),
                dispatch: CallDispatch::Direct,
                parameter_types: Arc::from(vec![raw_void_ptr, ty.clone()]),
                structure_return: None,
                inlined_accessor: InlinedAccessorKind::None,
                inlined_field: None,
                hidden_method_info: None,
                runtime_method_stack_offset: None,
                generic_arguments_proven: true,
                instance_value_return: None,
                usage_instance: None,
                receiver_read: None,
                limited_argument: None,
                is_fully_shared_callee: false,
                shared_generic_pointer_param_mask: 0,
            },
            void_type,
            evidence.clone(),
        ));
        SemanticStatement {
            kind: SemanticStatementKind::Expression { value: call },
            evidence: evidence.clone(),
        }
    }

    /// C# `UnsafeTypeKey`（1155 行）。
    fn unsafe_type_key() -> TypeKey {
        TypeKey::new("mscorlib.dll", "System.Runtime.CompilerServices", "Unsafe")
    }

    /// C# `TryDisjointSubAllocationAmount`（2633–2658 行）：返回金额表达式。
    fn try_disjoint_sub_allocation_amount(
        &self,
        expression: &SemanticExpression,
    ) -> Option<Arc<SemanticExpression>> {
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
            && matches!(operator.as_ref(), "-" | "sub")
            && FullySharedValueFolding::aligned_dynamic_amount(right, &self.definitions).is_some()
            && self.is_stack_base(left, 0)
        {
            return Some(right.clone());
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && matches!(name.as_ref(), "cselect" | "ssa.select")
            && arguments.len() == 3
        {
            if SemanticConstants::try_int64(&arguments[2]) == Some(0)
                && let Some(amount) = self.try_disjoint_sub_allocation_amount(&arguments[1])
            {
                return Some(amount);
            }
            if SemanticConstants::try_int64(&arguments[1]) == Some(0)
                && let Some(amount) = self.try_disjoint_sub_allocation_amount(&arguments[2])
            {
                return Some(amount);
            }
        }
        None
    }

    /// C# `TokenType`（3437–3440 行）。
    fn token_type(token: &SemanticExpression) -> TypeConstraint {
        if matches!(
            token.ty,
            TypeConstraint::ManagedReference { .. } | TypeConstraint::ManagedValue { .. }
        ) {
            token.ty.clone()
        } else {
            TypeConstraint::unknown(token.evidence.clone())
        }
    }

    /// C# `SameToken`（3442–3443 行）：按 `SemanticDump.Expression` 比对。
    fn same_token(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        left == right
    }

    /// C# `IsNull`（3445–3447 行）。
    fn is_null(expression: &SemanticExpression) -> bool {
        matches!(
            &expression.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::Null,
                ..
            }
        ) || SemanticConstants::try_int64(expression) == Some(0)
    }

    /// C# `SharedValueType`（3450–3456 行）：T 本身（类型形参或完全共享占位类型）。
    fn shared_value_type(ty: &TypeConstraint) -> Option<TypeConstraint> {
        match ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. } if Self::is_shared_key(key) => {
                Some(ty.clone())
            }
            TypeConstraint::ManagedValue { ty: key, .. } if Self::is_shared_key(key) => {
                Some(ty.clone())
            }
            _ => None,
        }
    }

    /// C# `IsShared`（3472–3474 行）。
    fn is_shared_key(key: &TypeKey) -> bool {
        SharedGenericUseFolding::is_type_parameter(key)
            || !key.is_constructed()
                && FullySharedGenericAbi::contains_marker(Some(key.name.as_ref()))
    }

    /// C# `IsBareTypeParameter`（3458–3460 行；C# 侧亦无调用点，保留对齐行号）。
    #[allow(dead_code)]
    fn is_bare_type_parameter(ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::ManagedValue { ty: value, .. } => {
                SharedGenericUseFolding::is_type_parameter(value)
            }
            TypeConstraint::ManagedReference {
                ty: Some(reference),
                ..
            } => SharedGenericUseFolding::is_type_parameter(reference),
            _ => false,
        }
    }

    /// C# `IsUnconstrainedSharedTypeParameter`（3462–3470 行）。
    fn is_unconstrained_shared_type_parameter(&self, ty: &TypeConstraint) -> bool {
        let context = &self.method.method.declaring_type;
        match ty {
            TypeConstraint::ManagedValue { ty: value, .. }
                if SharedGenericUseFolding::is_type_parameter(value) =>
            {
                FullySharedGenericAbi::layout_varies_with_shared_lookup(
                    value,
                    self.instance_lookup(),
                    Some(context),
                )
            }
            TypeConstraint::ManagedReference {
                ty: Some(reference),
                ..
            } if SharedGenericUseFolding::is_type_parameter(reference) => {
                FullySharedGenericAbi::layout_varies_with_shared_lookup(
                    reference,
                    self.instance_lookup(),
                    Some(context),
                )
            }
            _ => false,
        }
    }

    /// C# `DependsOnShared`（3477–3480 行）：值类型的布局随 T 变。
    fn depends_on_shared(&self, ty: &TypeConstraint) -> bool {
        let TypeConstraint::ManagedValue { ty: key, .. } = ty else {
            return false;
        };
        if key.generic_arguments.is_empty() {
            return false;
        }
        FullySharedGenericAbi::layout_varies_with_shared_lookup(
            key,
            self.instance_lookup(),
            Some(&self.method.method.declaring_type),
        )
    }

    /// C# `IsStructMarker`（3482–3489 行）。
    fn is_struct_marker(ty: &TypeConstraint) -> bool {
        let key = match ty {
            TypeConstraint::ManagedValue { ty: value, .. } => Some(value),
            TypeConstraint::ManagedReference {
                ty: Some(reference),
                ..
            } => Some(reference),
            _ => None,
        };
        key.is_some_and(|key| {
            (*key.name).contains(super::fully_shared_generic_abi::STRUCT_TYPE_NAME)
        })
    }
}
