//! Port of `Khymics.Decompiler/Semantics/VirtualDispatchFolding.SharedTail.cs`
//! (partial sibling of `virtual_dispatch_folding.rs`, 2,356 lines).
//!
//! 已移植：`SpecializeSharedInterfaceTails`（24–177）连同 `CollectSlotOrigins` /
//! `TryOriginSlot` / `ReceiverAlong` / `InterfaceReaching` / `InterfacesIn` /
//! `MentionsInterfaceDispatchLayout` / `HasPairInterfaceCompare` /
//! `IsPairInterfaceLoad` / `TryFoundPathSlot` / `ContainsPairShift` /
//! `InterfaceAlong`（412–849）、`RewriteOriginWithCall`（978–1118）、
//! `SkipOffsetSearches`（1120–1173）；`SpecializeSharedVirtualTails`（186–269）
//! 连同 `VirtualSlotOrigins`（275–369）；`SkipRemainingOffsetSearches`（1180–1275）
//! 连同 `CanonicalizeCallReceivers` / `ReadAfterSearch` / `RewriteSearchToBranch`
//! 及其簇（1281–1673、`HoistedCountKlassOwner` 2032–2053、
//! `LooksLikeInterfaceOffsetSearch` 2059–2102、`HasKlassLoadOf` 2104–2132、
//! `SameDispatchReceiver` / `UniqueReceiverRoot` / `PeelReceiver` 2139–2256、
//! `InferStructureReturn` / `ReconstructFrameAddress` / `IsFrameRoot` 2258–2355）；
//! `CollapseReconvergedInterfaceSearches`（1674–1735）连同其簇（1737–2029）。
//! 记录类型 `SlotOrigin` / `TailAfterCall`，谓词 `IsPureRelayBlock`、
//! `IsInvokeAddressTail`、`IsSlotComputationAssign`、`IsArmBlock`、
//! `IsUserOnlyBlock`、`IsUserSideEffect`、`CallContinuation`、`ReadAfterCall`、
//! `NextLocalId`、`NamedInterfaceCall`、`DisplayNameOfUserCall`、`FirstEvidence`，
//! 以及 `FindNestedIndirectCall`（主文件 C# 3934–3958 的 Rust 对应物）。
//! NOTE(port): C# `IL2CPP_TRACE_SHAREDTAIL` 的 `Console.Error.WriteLine` trace
//! 省略（与主文件其它 trace 一致）；`IsSlotLookupCall` 的
//! `Operation: Interface|Virtual` 绑定分支降级为 `calls_resolved_method`
//! （见该函数注释）。

use std::collections::{HashMap, HashSet, VecDeque};
use rustc_hash::FxHashMap;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::async_state_machine_graph::AsyncStateMachineGraph;
use super::frame_addresses::FrameAddresses;
use super::frame_pointer_address_folding::FramePointerAddressFolding;
use super::indirect_result_abi::IndirectResultAbi;
use super::semantic_constants::SemanticConstants;
use super::semantic_dominators::SemanticDominators;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{
    AbiLayoutClassifier, DispatchMethodInfo, IVirtualDispatchResolver, InterfaceDispatchFacts,
};
use super::virtual_dispatch_folding::{
    VirtualDispatchFolding, VirtualDispatchFoldingResult, resolver_named,
};
use super::virtual_dispatch_folding_stack_arguments::StackArgumentSite;

type ExprRef = Arc<SemanticExpression>;
type SingleAssignmentsMap = IndexMap<i32, ExprRef>;
type AllAssignmentsMap = IndexMap<i32, Vec<ExprRef>>;

/// C# `SlotOrigin`（371–377）：一个 `(interface, slot)` 起源块。
#[derive(Clone, Debug)]
pub struct SlotOrigin {
    pub block_id: i32,
    pub interface_name: Arc<str>,
    pub slot: i32,
    pub path_to_call: Arc<[i32]>,
    pub receiver: Arc<SemanticExpression>,
    pub closed: Option<TypeKey>,
}

/// C# `TailAfterCall`（383）：`blr` 之后是跳到汇合块，还是就在原地 `ret`。
#[derive(Clone, Debug)]
pub struct TailAfterCall {
    pub block_id: Option<i32>,
    pub returned: Option<SemanticStatement>,
}

impl VirtualDispatchFolding {
    /// C# `SpecializeSharedInterfaceTails`（24–177）。`IL2CPP_TRACE_SHAREDTAIL`
    /// 的 trace 打印省略（见文件头）。
    pub fn specialize_shared_interface_tails(
        &mut self,
        method: SemanticMethod,
        resolver: Option<&dyn IVirtualDispatchResolver>,
        abi: Option<&dyn AbiLayoutClassifier>,
    ) -> VirtualDispatchFoldingResult {
        let Some(resolver) = resolver else {
            return VirtualDispatchFoldingResult { method, folded: 0 };
        };
        let Some(layout) = resolver.dispatch_layout() else {
            return VirtualDispatchFoldingResult { method, folded: 0 };
        };

        let blocks: HashMap<i32, SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b.clone())).collect();
        let predecessors = Self::build_predecessors(&method);
        let assignments = Self::all_assignments(&method);
        let single_assignments = Self::single_assignments_from_all(&assignments);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut folded = 0;
        let mut next_local = Self::next_local_id(&method);

        for call_block in method.blocks.clone() {
            if rewritten.contains_key(&call_block.id) {
                continue;
            }
            let Some((indirect_index, indirect)) = Self::find_indirect_call(&call_block) else {
                continue;
            };
            let SemanticExpressionKind::RuntimeIntrinsic {
                arguments: indirect_arguments,
                ..
            } = &indirect.kind
            else {
                continue;
            };
            if indirect_arguments.is_empty() {
                continue;
            }
            let receiver_arg = Arc::new(indirect_arguments[0].clone());
            let Some(receiver_key) = Self::receiver_key(&receiver_arg) else {
                continue;
            };
            let Some(continuation) = Self::call_continuation(&call_block, indirect_index) else {
                continue;
            };
            let Some(origins) = Self::collect_slot_origins(
                call_block.id,
                receiver_key,
                &receiver_arg,
                &blocks,
                &predecessors,
                layout,
                &single_assignments,
                &assignments,
            )
            .filter(|origins| origins.len() >= 2) else {
                continue;
            };

            let mut distinct: Vec<(String, i32)> = Vec::new();
            for origin in &origins {
                let key = (origin.interface_name.to_string(), origin.slot);
                if !distinct.contains(&key) {
                    distinct.push(key);
                }
            }
            let mut distinct_interfaces: Vec<String> = Vec::new();
            for (name, _) in &distinct {
                if !distinct_interfaces.contains(name) {
                    distinct_interfaces.push(name.clone());
                }
            }
            if distinct.len() < 2 || distinct_interfaces.len() != 1 {
                continue;
            }

            let mut site = StackArgumentSite::default();
            let extras = self.collect_frame_passed_aggregates(
                &mut site,
                &method,
                Some(&call_block),
                indirect_index,
                &single_assignments,
                abi,
            );
            let read_after = Self::read_after_call(&continuation, &blocks);
            let declaring = method.method.declaring_type.clone();
            let mut specialized: IndexMap<i32, SemanticBlock> = IndexMap::new();
            let mut ok = true;
            for origin in &origins {
                let resolved = resolver.resolve_interface_method_ctx(
                    &origin.interface_name,
                    origin.slot,
                    Some(&declaring),
                );
                let Some(resolved) = resolved else {
                    ok = false;
                    break;
                };
                let info = self.inflate(resolved, origin.closed.as_ref());
                let Some(user_arguments) = self.try_extract_user_arguments(
                    &indirect,
                    &info,
                    &single_assignments,
                    abi,
                    &extras,
                    Some(&site),
                ) else {
                    ok = false;
                    break;
                };
                let ty = info
                    .return_type
                    .clone()
                    .unwrap_or_else(|| indirect.ty.clone());
                let structure_return = Self::infer_structure_return(
                    continuation.block_id.and_then(|id| blocks.get(&id)),
                    &info,
                    &single_assignments,
                );
                let call = Self::named_call(
                    &info,
                    Some(origin.receiver.clone()),
                    user_arguments,
                    CallDispatch::Interface,
                    ty,
                    &indirect.evidence,
                    structure_return,
                );
                let Some(next) = Self::rewrite_origin_with_call(
                    origin,
                    &call,
                    &call_block.statements[indirect_index],
                    &continuation,
                    &blocks,
                    &specialized,
                    &read_after,
                    Some(&mut next_local),
                ) else {
                    ok = false;
                    break;
                };
                specialized.insert(origin.block_id, next);
            }

            if !ok || specialized.keys().any(|id| rewritten.contains_key(id)) {
                continue;
            }

            let specialized_count = specialized.len() as i32;
            for (id, block) in specialized {
                rewritten.insert(id, block);
            }

            if let Some(skipped) = Self::skip_offset_searches(
                &origins,
                layout,
                &single_assignments,
                &blocks,
                &rewritten,
            ) {
                for (id, block) in skipped {
                    rewritten.insert(id, block);
                }
            }

            folded += specialized_count;
        }

        if rewritten.is_empty() {
            VirtualDispatchFoldingResult { method, folded: 0 }
        } else {
            VirtualDispatchFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded,
            }
        }
    }

    /// C# `SpecializeSharedVirtualTails`（186–269）。
    pub fn specialize_shared_virtual_tails(
        &mut self,
        method: SemanticMethod,
        resolver: &dyn IVirtualDispatchResolver,
        abi: Option<&dyn AbiLayoutClassifier>,
    ) -> VirtualDispatchFoldingResult {
        let Some(layout) = resolver.dispatch_layout() else {
            return VirtualDispatchFoldingResult { method, folded: 0 };
        };

        let blocks: HashMap<i32, SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b.clone())).collect();
        let predecessors = Self::build_predecessors(&method);
        let single_assignments = Self::single_assignments(&method);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut folded = 0;
        let mut next_local = Self::next_local_id(&method);

        for call_block in method.blocks.clone() {
            if rewritten.contains_key(&call_block.id) {
                continue;
            }
            let Some((indirect_index, indirect)) = Self::find_indirect_call(&call_block) else {
                continue;
            };
            let (receiver_arc, indirect_structure_return, target_id) = match &indirect.kind {
                SemanticExpressionKind::RuntimeIntrinsic {
                    arguments,
                    structure_return,
                    ..
                } if arguments.len() >= 2 => {
                    let SemanticExpressionKind::Local { id: target_id, .. } =
                        &arguments[arguments.len() - 1].kind
                    else {
                        continue;
                    };
                    if single_assignments.contains_key(target_id) {
                        continue;
                    }
                    (
                        Arc::new(arguments[0].clone()),
                        structure_return.clone(),
                        *target_id,
                    )
                }
                _ => continue,
            };
            let Some(continuation) = Self::call_continuation(&call_block, indirect_index) else {
                continue;
            };
            let Some(origins) = Self::virtual_slot_origins(
                call_block.id,
                target_id,
                &receiver_arc,
                &blocks,
                &predecessors,
                layout,
                &single_assignments,
            )
            .filter(|origins| origins.len() >= 2) else {
                continue;
            };
            let mut distinct_slots: Vec<i32> = Vec::new();
            for origin in &origins {
                if !distinct_slots.contains(&origin.slot) {
                    distinct_slots.push(origin.slot);
                }
            }
            if distinct_slots.len() < 2 {
                continue;
            }

            let declaring = method.method.declaring_type.clone();
            let fields = resolver.instance_fields();
            let declared = Self::receiver_declared_type(
                &receiver_arc,
                &declaring,
                &single_assignments,
                fields.as_deref(),
                resolver_named(resolver),
            );
            let mut site = StackArgumentSite::default();
            let extras = self.collect_frame_passed_aggregates(
                &mut site,
                &method,
                Some(&call_block),
                indirect_index,
                &single_assignments,
                abi,
            );
            let read_after = Self::read_after_call(&continuation, &blocks);
            let mut specialized: IndexMap<i32, SemanticBlock> = IndexMap::new();
            let mut ok = true;
            for origin in &origins {
                let Some(info) = self.resolve_virtual_on_receiver(
                    &receiver_arc,
                    declared.as_ref(),
                    origin.slot,
                    resolver,
                ) else {
                    ok = false;
                    break;
                };
                if Self::is_leftover_array_this(&receiver_arc, &info.method.declaring_type) {
                    ok = false;
                    break;
                }
                let Some(user_arguments) = self.try_extract_user_arguments(
                    &indirect,
                    &info,
                    &single_assignments,
                    abi,
                    &extras,
                    Some(&site),
                ) else {
                    ok = false;
                    break;
                };
                let ty = info
                    .return_type
                    .clone()
                    .unwrap_or_else(|| indirect.ty.clone());
                let structure_return = IndirectResultAbi::admit(
                    info.return_type.as_ref(),
                    indirect_structure_return.clone(),
                    abi,
                );
                let call = Self::named_call(
                    &info,
                    Some(receiver_arc.clone()),
                    user_arguments,
                    CallDispatch::Virtual,
                    ty,
                    &indirect.evidence,
                    structure_return,
                );
                let Some(next) = Self::rewrite_origin_with_call(
                    origin,
                    &call,
                    &call_block.statements[indirect_index],
                    &continuation,
                    &blocks,
                    &specialized,
                    &read_after,
                    Some(&mut next_local),
                ) else {
                    ok = false;
                    break;
                };
                specialized.insert(origin.block_id, next);
            }

            if !ok
                || specialized.keys().any(|id| rewritten.contains_key(id))
                || specialized.len() != origins.len()
            {
                continue;
            }

            let specialized_count = specialized.len() as i32;
            for (id, block) in specialized {
                rewritten.insert(id, block);
            }
            folded += specialized_count;
        }

        if rewritten.is_empty() {
            VirtualDispatchFoldingResult { method, folded: 0 }
        } else {
            VirtualDispatchFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded,
            }
        }
    }

    /// C# `VirtualSlotOrigins`（275–369；内嵌 `IsPureRelayBlock`/`IsPureRelayValue`
    /// 与已有 `is_pure_relay_block`/`is_pure_relay_value` 同式，复用之）。
    fn virtual_slot_origins(
        call_block_id: i32,
        target: i32,
        receiver: &Arc<SemanticExpression>,
        blocks: &HashMap<i32, SemanticBlock>,
        predecessors: &FxHashMap<i32, Vec<i32>>,
        layout: InterfaceDispatchFacts,
        single_assignments: &SingleAssignmentsMap,
    ) -> Option<Vec<SlotOrigin>> {
        let mut origins: Vec<SlotOrigin> = Vec::new();
        let mut seen: HashSet<i32> = HashSet::from([call_block_id]);
        let mut pending: Vec<(i32, Vec<i32>)> = Vec::new();
        let start = predecessors.get(&call_block_id)?;
        for predecessor in start {
            pending.push((*predecessor, vec![*predecessor]));
        }
        while let Some((id, path)) = pending.pop() {
            if !seen.insert(id) {
                return None;
            }
            let Some(block) = blocks.get(&id) else {
                return None;
            };
            let definition = block.statements.iter().rev().find_map(|statement| {
                match &statement.kind {
                    SemanticStatementKind::Assign { target: t, value }
                        if matches!(&t.kind, SemanticExpressionKind::Local { id: tid, .. } if *tid == target) =>
                    {
                        Some(value.clone())
                    }
                    _ => None,
                }
            });
            if let Some(definition_value) = definition {
                let unwrapped = Self::unwrap(&definition_value, single_assignments);
                let Some((basis, offset)) = Self::try_memory_offset(&unwrapped, single_assignments)
                else {
                    return None;
                };
                if !Self::is_klass_of(&basis, receiver, single_assignments) {
                    return None;
                }
                let Some(slot) = Self::vtable_slot(offset, layout) else {
                    return None;
                };
                origins.push(SlotOrigin {
                    block_id: id,
                    interface_name: Arc::from(""),
                    slot,
                    path_to_call: Arc::from(path),
                    receiver: receiver.clone(),
                    closed: None,
                });
                continue;
            }
            if !Self::is_pure_relay_block(block, target) {
                return None;
            }
            let Some(upstream) = predecessors.get(&id).filter(|up| !up.is_empty()) else {
                return None;
            };
            for predecessor in upstream.clone() {
                let mut new_path: Vec<i32> = vec![predecessor];
                new_path.extend(path.iter().copied());
                pending.push((predecessor, new_path));
            }
        }
        Some(origins)
    }

    /// C# `CollectSlotOrigins`（412–471）。
    #[allow(clippy::too_many_arguments)]
    fn collect_slot_origins(
        call_block_id: i32,
        receiver_key: i32,
        call_receiver: &Arc<SemanticExpression>,
        blocks: &HashMap<i32, SemanticBlock>,
        predecessors: &FxHashMap<i32, Vec<i32>>,
        layout: InterfaceDispatchFacts,
        single_assignments: &SingleAssignmentsMap,
        assignments: &AllAssignmentsMap,
    ) -> Option<Vec<SlotOrigin>> {
        let mut origins: Vec<SlotOrigin> = Vec::new();
        let mut seen: HashSet<i32> = HashSet::from([call_block_id]);
        let mut pending: Vec<(i32, Vec<i32>)> = Vec::new();
        let start = predecessors.get(&call_block_id)?;
        for pred in start {
            pending.push((*pred, vec![*pred]));
        }
        while let Some((id, path)) = pending.pop() {
            if !seen.insert(id) {
                continue;
            }
            let Some(block) = blocks.get(&id) else {
                continue;
            };
            if let Some(origin) = Self::try_origin_slot(
                block,
                &path,
                receiver_key,
                call_receiver,
                blocks,
                predecessors,
                layout,
                single_assignments,
                assignments,
            ) {
                origins.push(origin);
                continue;
            }
            if !Self::is_arm_block(block) {
                continue;
            }
            let Some(preds) = predecessors.get(&id) else {
                continue;
            };
            for pred in preds.clone() {
                let mut new_path: Vec<i32> = vec![pred];
                new_path.extend(path.iter().copied());
                pending.push((pred, new_path));
            }
        }
        (!origins.is_empty()).then_some(origins)
    }

    /// C# `TryOriginSlot`（473–560）。
    #[allow(clippy::too_many_arguments)]
    fn try_origin_slot(
        block: &SemanticBlock,
        path: &[i32],
        receiver_key: i32,
        call_receiver: &Arc<SemanticExpression>,
        blocks: &HashMap<i32, SemanticBlock>,
        predecessors: &FxHashMap<i32, Vec<i32>>,
        layout: InterfaceDispatchFacts,
        single_assignments: &SingleAssignmentsMap,
        assignments: &AllAssignmentsMap,
    ) -> Option<SlotOrigin> {
        let along = Self::interface_along(path, blocks, single_assignments, assignments);
        let mut interface_name: Option<String> = along.as_ref().map(|named| named.0.clone());
        let mut closed: Option<TypeKey> = along.and_then(|named| named.1);
        let mut slot: Option<i32> = None;
        for statement in block.statements.iter() {
            let value = match &statement.kind {
                SemanticStatementKind::Assign { value, .. } => Some(value),
                SemanticStatementKind::Expression { value } => Some(value),
                _ => None,
            };
            let Some(value) = value else {
                continue;
            };
            if let Some(found) = Self::try_found_path_slot(value, layout, single_assignments) {
                slot = Some(found);
            }
            if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                if name.as_ref() == "call.unknown" && arguments.len() >= 3)
                && let Some(matched) = Self::match_interface_resolve(
                    value,
                    receiver_key,
                    single_assignments,
                    assignments,
                )
            {
                if interface_name.is_none() {
                    interface_name = Some(matched.0.clone());
                    closed = matched.2.clone();
                }
                slot = Some(matched.1);
            }
            if let SemanticStatementKind::Assign {
                value: assign_value,
                ..
            } = &statement.kind
                && matches!(assign_value.kind, SemanticExpressionKind::Constant { .. })
                && let Some(assigned) = Self::small_constant(assign_value)
                && interface_name.is_some()
            {
                slot = slot.or(Some(assigned));
            }
            if interface_name.is_none()
                && let Some(named) =
                    Self::interface_of(value, single_assignments, Some(assignments))
            {
                interface_name = Some(named.0);
                closed = named.1;
            }
        }

        // 不能扫整方法的 metadata.type：同一方法里还有 as MonoBehaviour、
        // 显示类、委托类型，FindFastPathInterface 会因撞名放弃。
        // 接口名在到达这块的 interfaceOffsets 搜索里，那才是这次派发的接口。
        if interface_name.is_none() {
            let reached = Self::interface_reaching(
                block.id,
                layout,
                blocks,
                predecessors,
                single_assignments,
                assignments,
            )
            .or_else(|| {
                let values: Vec<SemanticBlock> = blocks.values().cloned().collect();
                Self::find_fast_path_interface(&values, single_assignments, assignments)
            });
            if let Some(reached) = reached {
                interface_name = Some(reached.0);
                closed = reached.1;
            }
        }

        match (interface_name, slot) {
            (Some(name), Some(s)) => Some(SlotOrigin {
                block_id: block.id,
                interface_name: Arc::from(name),
                slot: s,
                path_to_call: Arc::from(path.to_vec()),
                receiver: Self::receiver_along(block.id, path, call_receiver, blocks),
                closed,
            }),
            _ => None,
        }
    }

    /// C# `ReceiverAlong`（566–607）。
    fn receiver_along(
        origin_block_id: i32,
        path: &[i32],
        receiver: &Arc<SemanticExpression>,
        blocks: &HashMap<i32, SemanticBlock>,
    ) -> ExprRef {
        let SemanticExpressionKind::Local { id: local_id, .. } = &receiver.kind else {
            return receiver.clone();
        };
        let local_id = *local_id;
        let mut found: Option<ExprRef> = None;
        let mut ids: Vec<i32> = vec![origin_block_id];
        for id in path {
            if !ids.contains(id) {
                ids.push(*id);
            }
        }
        for id in ids {
            let Some(block) = blocks.get(&id) else {
                continue;
            };
            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                if !matches!(&target.kind, SemanticExpressionKind::Local { id: tid, .. } if *tid == local_id)
                {
                    continue;
                }
                if matches!(&value.kind, SemanticExpressionKind::Local { id: source, .. } if *source == local_id)
                {
                    continue;
                }
                found = Some(value.clone());
            }
        }
        found.unwrap_or_else(|| receiver.clone())
    }

    /// C# `InterfaceReaching`（609–655）。
    #[allow(clippy::too_many_arguments)]
    fn interface_reaching(
        origin_id: i32,
        layout: InterfaceDispatchFacts,
        blocks: &HashMap<i32, SemanticBlock>,
        predecessors: &FxHashMap<i32, Vec<i32>>,
        single_assignments: &SingleAssignmentsMap,
        assignments: &AllAssignmentsMap,
    ) -> Option<(String, Option<TypeKey>)> {
        fn agreed(
            found: Option<(String, Option<TypeKey>)>,
            named: (String, Option<TypeKey>),
        ) -> (String, Option<TypeKey>) {
            match found {
                Some((_, agreed_closed)) if agreed_closed != named.1 => (named.0.clone(), None),
                _ => named,
            }
        }
        let mut found: Option<(String, Option<TypeKey>)> = None;
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: VecDeque<i32> = VecDeque::new();
        pending.push_back(origin_id);
        for _ in 0..24 {
            let Some(id) = pending.pop_front() else {
                break;
            };
            if !seen.insert(id) {
                continue;
            }
            let Some(block) = blocks.get(&id) else {
                continue;
            };
            if id == origin_id
                || Self::mentions_interface_dispatch_layout(block, layout)
                || Self::has_pair_interface_compare(block, single_assignments, assignments)
            {
                for named in Self::interfaces_in(block, single_assignments, assignments) {
                    if let Some((seen_name, _)) = &found
                        && *seen_name != named.0
                    {
                        return None;
                    }
                    found = Some(agreed(found, named));
                }
            }
            let Some(preds) = predecessors.get(&id) else {
                continue;
            };
            for pred in preds {
                pending.push_back(*pred);
            }
        }
        found
    }

    /// C# `InterfacesIn`（657–678）。
    fn interfaces_in(
        block: &SemanticBlock,
        single_assignments: &SingleAssignmentsMap,
        assignments: &AllAssignmentsMap,
    ) -> Vec<(String, Option<TypeKey>)> {
        let mut result: Vec<(String, Option<TypeKey>)> = Vec::new();
        for statement in block.statements.iter() {
            let value = match &statement.kind {
                SemanticStatementKind::Assign { value, .. } => Some(value),
                SemanticStatementKind::Expression { value } => Some(value),
                SemanticStatementKind::ConditionalBranch { condition, .. } => Some(condition),
                _ => None,
            };
            if let Some(value) = value
                && let Some(named) =
                    Self::interface_of(value, single_assignments, Some(assignments))
                && !Self::is_delegate_full_name(&named.0)
            {
                result.push(named);
            }
        }
        result
    }

    /// C# `MentionsInterfaceDispatchLayout`（680–703）。
    fn mentions_interface_dispatch_layout(
        block: &SemanticBlock,
        layout: InterfaceDispatchFacts,
    ) -> bool {
        for statement in block.statements.iter() {
            for expression in SemanticExpressionWalk::all_statement(statement) {
                let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &expression.kind
                else {
                    continue;
                };
                if name.as_ref() != "load.unknown" || arguments.len() < 2 {
                    continue;
                }
                if let Some(offset) = SemanticConstants::try_int64(&arguments[arguments.len() - 1])
                    && (offset == layout.interface_offsets_count
                        || offset == layout.interface_offsets)
                {
                    return true;
                }
            }
        }
        false
    }

    /// C# `HasPairInterfaceCompare`（709–736）。
    fn has_pair_interface_compare(
        block: &SemanticBlock,
        single_assignments: &SingleAssignmentsMap,
        assignments: &AllAssignmentsMap,
    ) -> bool {
        for statement in block.statements.iter() {
            let SemanticStatementKind::ConditionalBranch { condition, .. } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Binary { left, right, .. } = &condition.kind else {
                continue;
            };
            if Self::is_pair_interface_load(left)
                && Self::interface_name_of(right, single_assignments, Some(assignments)).is_some()
            {
                return true;
            }
            if Self::is_pair_interface_load(right)
                && Self::interface_name_of(left, single_assignments, Some(assignments)).is_some()
            {
                return true;
            }
        }
        false
    }

    /// C# `IsPairInterfaceLoad`（738–744）。
    fn is_pair_interface_load(expression: &Arc<SemanticExpression>) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
            if name.as_ref() == "load.unknown" && arguments.len() >= 2)
            && matches!(
                Self::signed_displacement(&Arc::new(match &expression.kind {
                    SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                        arguments[arguments.len() - 1].clone()
                    }
                    _ => unreachable!(),
                })),
                Some(0) | Some(-8)
            )
    }

    /// C# `TryFoundPathSlot`（751–790）。
    fn try_found_path_slot(
        expression: &Arc<SemanticExpression>,
        layout: InterfaceDispatchFacts,
        single_assignments: &SingleAssignmentsMap,
    ) -> Option<i32> {
        let mut current = expression.clone();
        for _depth in 0..8 {
            match &current.kind {
                SemanticExpressionKind::Local { id, .. } => match single_assignments.get(id) {
                    Some(definition) => {
                        current = definition.clone();
                        continue;
                    }
                    None => {
                        return Self::try_slot_from_shifted_pair_offset(
                            &current,
                            layout,
                            single_assignments,
                            0,
                        );
                    }
                },
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(name.as_ref(), "arm64.add" | "ptr.add") && arguments.len() == 2 => {
                    return Self::try_slot_from_pair_index(
                        &Arc::new(arguments[1].clone()),
                        single_assignments,
                        0,
                    )
                    .or_else(|| {
                        Self::try_slot_from_shifted_pair_offset(
                            &current,
                            layout,
                            single_assignments,
                            0,
                        )
                    });
                }
                SemanticExpressionKind::Binary { operator, .. }
                    if matches!(operator.as_ref(), "+" | "add") =>
                {
                    // 有移位先看移位；没有移位先取加数（见 C# 773–782 注释）。
                    return (Self::contains_pair_shift(&current, layout, single_assignments, 0)
                        .then(|| {
                            Self::try_slot_from_shifted_pair_offset(
                                &current,
                                layout,
                                single_assignments,
                                0,
                            )
                        })
                        .flatten())
                    .or_else(|| Self::try_slot_from_pair_index(&current, single_assignments, 0))
                    .or_else(|| {
                        Self::try_slot_from_shifted_pair_offset(
                            &current,
                            layout,
                            single_assignments,
                            0,
                        )
                    });
                }
                _ => {
                    return Self::try_slot_from_shifted_pair_offset(
                        &current,
                        layout,
                        single_assignments,
                        0,
                    );
                }
            }
        }
        None
    }

    /// C# `ContainsPairShift`（793–809）。
    fn contains_pair_shift(
        expression: &Arc<SemanticExpression>,
        layout: InterfaceDispatchFacts,
        single_assignments: &SingleAssignmentsMap,
        depth: i32,
    ) -> bool {
        if depth > 12 {
            return false;
        }
        match &expression.kind {
            SemanticExpressionKind::Binary {
                operator, right, ..
            } if operator.as_ref() == "<<" => Self::small_constant(right).is_some_and(|bits| {
                (1i64).wrapping_shl(bits as u32) == layout.interface_offset_pair_size
            }),
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add") => {
                Self::contains_pair_shift(left, layout, single_assignments, depth + 1)
                    || Self::contains_pair_shift(right, layout, single_assignments, depth + 1)
            }
            SemanticExpressionKind::Local { id, .. } => match single_assignments.get(id) {
                Some(definition) => {
                    Self::contains_pair_shift(definition, layout, single_assignments, depth + 1)
                }
                None => false,
            },
            _ => false,
        }
    }

    /// C# `InterfaceAlong`（811–849）。
    fn interface_along(
        path: &[i32],
        blocks: &HashMap<i32, SemanticBlock>,
        single_assignments: &SingleAssignmentsMap,
        assignments: &AllAssignmentsMap,
    ) -> Option<(String, Option<TypeKey>)> {
        fn agreed(
            found: Option<(String, Option<TypeKey>)>,
            named: (String, Option<TypeKey>),
        ) -> (String, Option<TypeKey>) {
            match found {
                Some((_, agreed_closed)) if agreed_closed != named.1 => (named.0.clone(), None),
                _ => named,
            }
        }
        let mut found: Option<(String, Option<TypeKey>)> = None;
        for id in path {
            let Some(block) = blocks.get(id) else {
                continue;
            };
            for statement in block.statements.iter() {
                let value = match &statement.kind {
                    SemanticStatementKind::Assign { value, .. } => Some(value),
                    SemanticStatementKind::Expression { value } => Some(value),
                    _ => None,
                };
                let Some(value) = value else {
                    continue;
                };
                let Some(named) = Self::interface_of(value, single_assignments, Some(assignments))
                else {
                    continue;
                };
                if let Some((seen_name, _)) = &found
                    && *seen_name != named.0
                {
                    return None;
                }
                found = Some(agreed(found, named));
            }
        }
        found
    }

    /// C# `RewriteOriginWithCall`（978–1118）。`fresh` 形参在 C# 是
    /// `Func<int>?`（新局部号发生器），Rust 传当前计数槽的 `&mut i32`。
    #[allow(clippy::too_many_arguments)]
    fn rewrite_origin_with_call(
        origin: &SlotOrigin,
        call: &Arc<SemanticExpression>,
        call_statement: &SemanticStatement,
        continuation: &TailAfterCall,
        blocks: &HashMap<i32, SemanticBlock>,
        _already: &IndexMap<i32, SemanticBlock>,
        read_after: &HashSet<i32>,
        fresh: Option<&mut i32>,
    ) -> Option<SemanticBlock> {
        let origin_block = blocks.get(&origin.block_id)?;

        // 这次调用自己读的局部（臂上算好的实参）也得留。
        let mut call_locals: HashSet<i32> = HashSet::new();
        for node in SemanticExpressionWalk::all(Some(call)) {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                call_locals.insert(*id);
            }
        }

        let mut arm: Vec<SemanticStatement> = origin_block.statements.iter().cloned().collect();
        for id in origin.path_to_call.iter() {
            if *id != origin.block_id
                && let Some(along) = blocks.get(id)
            {
                arm.extend(along.statements.iter().cloned());
            }
        }

        let mut keep = vec![false; arm.len()];
        let mut needed: HashSet<i32> = read_after.clone();
        needed.extend(call_locals.iter().copied());
        for index in (0..arm.len()).rev() {
            let statement = &arm[index];
            keep[index] = Self::is_user_side_effect(statement)
                || matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                    if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if needed.contains(id)));
            if keep[index] {
                for node in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        needed.insert(*id);
                    }
                }
            }
        }

        // 只在这一臂里赋值、调用之后没人读、赋值之前臂上没人读的实参局部，这一臂换个新号。
        let mut renamed: HashMap<i32, ExprRef> = HashMap::new();
        let mut fresh = fresh;
        if fresh.is_some() {
            for id in &call_locals {
                if read_after.contains(id) {
                    continue;
                }
                let mut last_value: Option<ExprRef> = None;
                let mut read_first = false;
                let mut template: Option<ExprRef> = None;
                for (index, statement) in arm.iter().enumerate() {
                    if read_first {
                        break;
                    }
                    if !keep[index] {
                        continue;
                    }
                    let (target_arc, target_id) = match &statement.kind {
                        SemanticStatementKind::Assign { target, value } => match &target.kind {
                            SemanticExpressionKind::Local { id: tid, .. } => {
                                (Some(target.clone()), Some((*tid, value.clone())))
                            }
                            _ => (None, None),
                        },
                        _ => (None, None),
                    };
                    let reads = SemanticExpressionWalk::all_statement(statement).iter().any(|local| {
                        matches!(&local.kind, SemanticExpressionKind::Local { id: lid, .. } if lid == id)
                            && !target_arc
                                .as_ref()
                                .is_some_and(|target| Arc::ptr_eq(local, target))
                    });
                    if reads && last_value.is_none() {
                        read_first = true;
                        break;
                    }
                    if let Some((tid, value)) = &target_id
                        && *tid == *id
                    {
                        template = target_arc.clone();
                        last_value = Some(value.clone());
                    }
                }
                if read_first || template.is_none() || last_value.is_none() {
                    continue;
                }
                let Some(template) = template else {
                    continue;
                };
                let Some(last_value) = last_value else {
                    continue;
                };
                let fresh_id = {
                    let slot = fresh.as_deref_mut().unwrap();
                    let value = *slot;
                    *slot = value + 1;
                    value
                };
                let mut replacement = (*template).clone();
                if let SemanticExpressionKind::Local { id: rid, .. } = &mut replacement.kind {
                    *rid = fresh_id;
                }
                replacement.ty = if matches!(last_value.ty, TypeConstraint::Unknown { .. }) {
                    template.ty.clone()
                } else {
                    last_value.ty.clone()
                };
                renamed.insert(*id, Arc::new(replacement));
            }
        }

        let rename = |node: Arc<SemanticExpression>| -> Arc<SemanticExpression> {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind
                && let Some(replacement) = renamed.get(id)
            {
                return replacement.clone();
            }
            node
        };

        let mut statements: Vec<SemanticStatement> = Vec::new();
        for (index, statement) in arm.iter().enumerate() {
            if keep[index] {
                statements.push(if renamed.is_empty() {
                    statement.clone()
                } else {
                    SemanticExpressionMap::map_statement(statement, &rename)
                });
            }
        }

        let call_owned: ExprRef = if renamed.is_empty() {
            call.clone()
        } else {
            SemanticExpressionMap::map(call.clone(), &rename)
        };

        let returned_with_value = continuation.returned.as_ref().is_some_and(|returned| {
            matches!(
                &returned.kind,
                SemanticStatementKind::Return { value: Some(_), .. }
            )
        });
        if returned_with_value {
            let returned = continuation.returned.as_ref().unwrap();
            statements.push(SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: Some(call_owned),
                },
                evidence: returned.evidence.clone(),
            });
        } else {
            // 调用结果在汇合块里还要用：沿用原句的赋值目标。
            if matches!(call_statement.kind, SemanticStatementKind::Assign { .. }) {
                statements.push(Self::replace_indirect_call_statement(
                    call_statement,
                    &call_owned,
                ));
            } else {
                statements.push(SemanticStatement {
                    kind: SemanticStatementKind::Expression {
                        value: call_owned.clone(),
                    },
                    evidence: call_owned.evidence.clone(),
                });
            }
            let returned_without_value = continuation.returned.as_ref().filter(|returned| {
                matches!(
                    &returned.kind,
                    SemanticStatementKind::Return { value: None, .. }
                )
            });
            if let Some(tail) = returned_without_value {
                statements.push(tail.clone());
            } else if let Some(target) = continuation.block_id {
                statements.push(SemanticStatement {
                    kind: SemanticStatementKind::Branch {
                        target_block: target,
                    },
                    evidence: call_owned.evidence.clone(),
                });
            }
        }

        Some(SemanticBlock {
            id: origin.block_id,
            statements: Arc::from(statements),
            exception_successors: origin_block.exception_successors.clone(),
        })
    }

    /// C# `SkipOffsetSearches`（1120–1173）。
    fn skip_offset_searches(
        origins: &[SlotOrigin],
        layout: InterfaceDispatchFacts,
        singles: &SingleAssignmentsMap,
        blocks: &HashMap<i32, SemanticBlock>,
        rewritten: &IndexMap<i32, SemanticBlock>,
    ) -> Option<IndexMap<i32, SemanticBlock>> {
        let mut by_klass: HashMap<i32, i32> = HashMap::new();
        for block in blocks.values() {
            if rewritten.contains_key(&block.id)
                || !Self::looks_like_interface_offset_search(block, layout)
            {
                continue;
            }
            // 各臂的接收者可能是不同对象。只把 klass 读和同一对象的槽连起来。
            let reached: Vec<&SlotOrigin> = origins
                .iter()
                .filter(|origin| {
                    Self::has_klass_load_of(block, &origin.receiver, singles, None)
                        && Self::can_reach(block.id, origin.block_id, blocks)
                })
                .collect();
            if reached.is_empty() {
                continue;
            }
            let mut distinct: Vec<(String, i32)> = Vec::new();
            for origin in &reached {
                let key = (origin.interface_name.to_string(), origin.slot);
                if !distinct.contains(&key) {
                    distinct.push(key);
                }
            }
            if distinct.len() != 1 {
                continue;
            }
            by_klass.insert(block.id, reached[0].block_id);
        }

        if by_klass.is_empty() {
            return None;
        }

        let mut skipped: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for (klass_id, target) in by_klass {
            let Some(klass) = blocks.get(&klass_id) else {
                continue;
            };
            let target_block = rewritten.get(&target).or_else(|| blocks.get(&target));
            let read_after = Self::read_after_search(klass_id, target, &|id| {
                rewritten.get(&id).or_else(|| blocks.get(&id)).cloned()
            });
            skipped.insert(
                klass_id,
                Self::rewrite_search_to_branch(klass, target, target_block, &read_after),
            );
        }
        (!skipped.is_empty()).then_some(skipped)
    }

    /// C# `SkipRemainingOffsetSearches`（1180–1275）。
    pub fn skip_remaining_offset_searches(
        &self,
        method: SemanticMethod,
        resolver: &dyn IVirtualDispatchResolver,
    ) -> VirtualDispatchFoldingResult {
        let Some(layout) = resolver.dispatch_layout() else {
            return VirtualDispatchFoldingResult { method, folded: 0 };
        };

        // 快/慢路径汇合后接收者常是 φ。跳搜索会删掉各臂上的拷贝，
        // φ 变成 default(T)。各臂根相同就先写成字段/参数，再收搜索。
        let method = Self::canonicalize_call_receivers(method);

        let blocks: HashMap<i32, SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b.clone())).collect();
        let assignments = Self::all_assignments(&method);
        let singles = Self::single_assignments_from_all(&assignments);
        let mut named: Vec<(i32, ExprRef, String)> = Vec::new();
        let mut indirects: Vec<(i32, ExprRef)> = Vec::new();
        for block in &method.blocks {
            if let Some((_, indirect)) = Self::find_indirect_call(block)
                && let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &indirect.kind
                && !arguments.is_empty()
            {
                indirects.push((block.id, Arc::new(arguments[0].clone())));
            }
            for statement in block.statements.iter() {
                let Some(call) = Self::named_interface_call(statement) else {
                    continue;
                };
                let SemanticExpressionKind::Call {
                    method: call_method,
                    display_name,
                    receiver,
                    ..
                } = &call.kind
                else {
                    continue;
                };
                let Some(receiver) = receiver else {
                    continue;
                };
                named.push((
                    block.id,
                    receiver.clone(),
                    call_method
                        .as_ref()
                        .map(|m| m.to_string())
                        .unwrap_or_else(|| display_name.to_string()),
                ));
            }
        }

        if named.is_empty() {
            return VirtualDispatchFoldingResult { method, folded: 0 };
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in method.blocks.clone() {
            if rewritten.contains_key(&block.id) {
                continue;
            }
            // 两个分支各做一次接口调用时，clang 把 klass 和 count 的读提到分支之前。
            let hoisted = Self::hoisted_count_klass_owner(&block, layout, &singles);
            if hoisted.is_none() && !Self::looks_like_interface_offset_search(&block, layout) {
                continue;
            }
            let fed: Vec<(i32, ExprRef, String)> = named
                .iter()
                .filter(|(call_block_id, receiver, _)| {
                    (match &hoisted {
                        Some(hoisted) => Self::same_dispatch_receiver(
                            hoisted,
                            receiver,
                            &singles,
                            Some(&assignments),
                        ),
                        None => {
                            Self::has_klass_load_of(&block, receiver, &singles, Some(&assignments))
                        }
                    }) && Self::can_reach_without_crossing_search(
                        block.id,
                        *call_block_id,
                        &blocks,
                        layout,
                    )
                })
                .cloned()
                .collect();
            // 同一段搜索后面常常还有另一次接口调用。名字不唯一时取 BFS 最近的那次，不要整段放弃。
            if fed.is_empty() {
                continue;
            }
            let Some(nearest) = Self::try_nearest_named_call(block.id, &fed, &blocks, layout)
            else {
                continue;
            };

            if indirects.iter().any(|(indirect_block, indirect_receiver)| {
                Self::same_dispatch_receiver(
                    &nearest.1,
                    indirect_receiver,
                    &singles,
                    Some(&assignments),
                ) && Self::can_reach_without_crossing_search(
                    block.id,
                    *indirect_block,
                    &blocks,
                    layout,
                )
            }) {
                continue;
            }

            let read_after = Self::read_after_search(block.id, nearest.0, &|id| {
                rewritten.get(&id).or_else(|| blocks.get(&id)).cloned()
            });
            rewritten.insert(
                block.id,
                Self::rewrite_search_to_branch(
                    &block,
                    nearest.0,
                    blocks.get(&nearest.0),
                    &read_after,
                ),
            );
        }

        if rewritten.is_empty() {
            VirtualDispatchFoldingResult { method, folded: 0 }
        } else {
            VirtualDispatchFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded: rewritten.len() as i32,
            }
        }
    }

    /// C# `CanonicalizeCallReceivers`（1281–1347）。
    fn canonicalize_call_receivers(method: SemanticMethod) -> SemanticMethod {
        let assignments = Self::all_assignments(&method);
        let singles = Self::single_assignments_from_all(&assignments);
        let mut captured: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for node in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Lambda { body, .. } = &node.kind {
                        for body_statement in body.iter() {
                            for inner in SemanticExpressionWalk::all_statement(body_statement) {
                                if let SemanticExpressionKind::Local { id, .. } = &inner.kind {
                                    captured.insert(*id);
                                }
                            }
                        }
                    }
                }
            }
        }
        let mut defined_in: HashMap<i32, i32> = HashMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    defined_in.insert(*id, block.id);
                }
            }
        }

        // C# 里 dominators 是 ??= 懒算的；此处一次算好，行为一致（纯函数）。
        let dominators = SemanticDominators::compute(&method);
        let mut rebuilt = SemanticMethod::new(
            method.method.clone(),
            method.is_static,
            method.return_type.clone(),
            method.parameters.clone(),
        );
        rebuilt.entry_block_id = method.entry_block_id;
        for block in &method.blocks {
            let block_id = block.id;
            let statements: Vec<SemanticStatement> = block
                .statements
                .iter()
                .map(|statement| {
                    SemanticExpressionMap::map_statement(statement, &|expression| {
                        let SemanticExpressionKind::Call { receiver, .. } = &expression.kind else {
                            return expression;
                        };
                        let Some(receiver) = receiver else {
                            return expression;
                        };
                        let SemanticExpressionKind::Local {
                            id: receiver_id, ..
                        } = &receiver.kind
                        else {
                            return expression;
                        };
                        if captured.contains(receiver_id) {
                            return expression;
                        }
                        let Some(definitions) = assignments.get(receiver_id) else {
                            return expression;
                        };
                        if definitions.len() <= 1 {
                            return expression;
                        }
                        let Some(root) =
                            Self::unique_receiver_root(receiver, &singles, &assignments)
                        else {
                            return expression;
                        };
                        if !matches!(
                            root.kind,
                            SemanticExpressionKind::Field { .. }
                                | SemanticExpressionKind::Parameter { .. }
                        ) {
                            return expression;
                        }
                        // 根里引用的单赋值局部要在调用处有值：定义块支配调用块。
                        let roots_ok = SemanticExpressionWalk::all(Some(&root)).iter().all(
                            |local| match &local.kind {
                                SemanticExpressionKind::Local { id, .. } => {
                                    !singles.contains_key(id)
                                        || defined_in
                                            .get(id)
                                            .is_some_and(|at| dominators.dominates(*at, block_id))
                                }
                                _ => true,
                            },
                        );
                        if !roots_ok {
                            return expression;
                        }
                        let mut copy = (*expression).clone();
                        if let SemanticExpressionKind::Call {
                            receiver: copy_receiver,
                            ..
                        } = &mut copy.kind
                        {
                            *copy_receiver = Some(root);
                        }
                        Arc::new(copy)
                    })
                })
                .collect();
            rebuilt.add_block(SemanticBlock {
                id: block.id,
                statements: Arc::from(statements),
                exception_successors: block.exception_successors.clone(),
            });
        }
        rebuilt.copy_metadata_from(&method, true);
        rebuilt
    }

    /// C# `ReadAfterSearch`（1365–1412）。
    fn read_after_search(
        klass: i32,
        target: i32,
        block_at: &dyn Fn(i32) -> Option<SemanticBlock>,
    ) -> HashSet<i32> {
        let mut region: HashSet<i32> = HashSet::from([klass]);
        let mut pending: Vec<i32> = Vec::new();
        if let Some(start) = block_at(klass) {
            for successor in SemanticReachability::statement_successors(&start) {
                pending.push(successor);
            }
        }
        while let Some(id) = pending.pop() {
            if id == target || !region.insert(id) {
                continue;
            }
            let Some(block) = block_at(id) else {
                continue;
            };
            for successor in SemanticReachability::statement_successors(&block) {
                pending.push(successor);
            }
        }

        let mut read: HashSet<i32> = HashSet::new();
        let mut seen: HashSet<i32> = region;
        pending.push(target);
        while let Some(id) = pending.pop() {
            if !seen.insert(id) {
                continue;
            }
            let Some(block) = block_at(id) else {
                continue;
            };
            for statement in block.statements.iter() {
                for node in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        read.insert(*id);
                    }
                }
            }
            for successor in SemanticReachability::statement_successors(&block) {
                pending.push(successor);
            }
        }
        read
    }

    /// C# `RewriteSearchToBranch`（1418–1451）。
    fn rewrite_search_to_branch(
        klass: &SemanticBlock,
        target: i32,
        target_block: Option<&SemanticBlock>,
        read_after: &HashSet<i32>,
    ) -> SemanticBlock {
        let mut keep = vec![false; klass.statements.len()];
        let mut needed: HashSet<i32> = read_after.clone();
        for index in (0..klass.statements.len()).rev() {
            let statement = &klass.statements[index];
            keep[index] = (Self::is_user_side_effect(statement)
                && !Self::target_already_has_call(target_block, statement))
                || matches!(&statement.kind, SemanticStatementKind::Assign { target: t, .. }
                    if matches!(&t.kind, SemanticExpressionKind::Local { id, .. } if needed.contains(id)));
            if keep[index] {
                for node in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        needed.insert(*id);
                    }
                }
            }
        }
        let mut statements: Vec<SemanticStatement> = Vec::new();
        for (index, statement) in klass.statements.iter().enumerate() {
            if keep[index] {
                statements.push(statement.clone());
            }
        }
        statements.push(SemanticStatement {
            kind: SemanticStatementKind::Branch {
                target_block: target,
            },
            evidence: Self::first_evidence(Some(klass)),
        });
        SemanticBlock {
            id: klass.id,
            statements: Arc::from(statements),
            exception_successors: klass.exception_successors.clone(),
        }
    }

    /// C# `TargetAlreadyHasCall`（1453–1462）。
    fn target_already_has_call(
        target: Option<&SemanticBlock>,
        statement: &SemanticStatement,
    ) -> bool {
        let Some(target) = target else {
            return false;
        };
        let Some(name) = Self::display_name_of_user_call(statement) else {
            return false;
        };
        target
            .statements
            .iter()
            .any(|item| Self::display_name_of_user_call(item).as_deref() == Some(name.as_str()))
    }

    /// C# `EndsWithOffsetSearch`（1481–1494）。
    fn ends_with_offset_search(block: &SemanticBlock) -> bool {
        for statement in block.statements.iter().rev() {
            let SemanticStatementKind::ConditionalBranch { condition, .. } = &statement.kind else {
                continue;
            };
            return Self::is_offset_search_condition(condition);
        }
        false
    }

    /// C# `IsOffsetSearchCondition`（1496–1522）。
    fn is_offset_search_condition(condition: &Arc<SemanticExpression>) -> bool {
        let mut current = condition.clone();
        for _ in 0..6 {
            match &current.kind {
                SemanticExpressionKind::Unary { operand, .. } => {
                    current = operand.clone();
                    continue;
                }
                SemanticExpressionKind::Binary { left, right, .. } => {
                    return Self::is_offset_search_operand(left)
                        || Self::is_offset_search_operand(right);
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if name.as_ref() == "load.unknown" && arguments.len() >= 2 => {
                    return matches!(
                        Self::signed_displacement(&Arc::new(
                            arguments[arguments.len() - 1].clone()
                        )),
                        Some(0) | Some(-8)
                    );
                }
                _ => return false,
            }
        }
        false
    }

    /// C# `IsOffsetSearchOperand`（1524–1531）。
    fn is_offset_search_operand(expression: &Arc<SemanticExpression>) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
            if name.as_ref() == "load.unknown" && !arguments.is_empty())
            || matches!(expression.kind, SemanticExpressionKind::Local { .. })
            || matches!(Self::small_constant(expression), Some(0) | Some(1))
    }

    /// C# `CanReachWithoutCrossingSearch`（1538–1578）。
    fn can_reach_without_crossing_search(
        from: i32,
        to: i32,
        blocks: &HashMap<i32, SemanticBlock>,
        layout: InterfaceDispatchFacts,
    ) -> bool {
        if from == to {
            return true;
        }
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: VecDeque<i32> = VecDeque::new();
        pending.push_back(from);
        while let Some(id) = pending.pop_front() {
            if !seen.insert(id) {
                continue;
            }
            let Some(block) = blocks.get(&id) else {
                continue;
            };
            for successor in SemanticReachability::statement_successors(block) {
                if successor == to {
                    return true;
                }
                if successor != from
                    && blocks
                        .get(&successor)
                        .is_some_and(|next| Self::looks_like_interface_offset_search(next, layout))
                {
                    continue;
                }
                pending.push_back(successor);
            }
        }
        false
    }

    /// C# `TryNearestNamedCall`（1580–1632）。
    fn try_nearest_named_call(
        from: i32,
        fed: &[(i32, ExprRef, String)],
        blocks: &HashMap<i32, SemanticBlock>,
        layout: InterfaceDispatchFacts,
    ) -> Option<(i32, ExprRef, String)> {
        if fed.len() == 1 {
            return Some(fed[0].clone());
        }
        let mut targets: HashMap<i32, Vec<usize>> = HashMap::new();
        for (index, call) in fed.iter().enumerate() {
            targets.entry(call.0).or_default().push(index);
        }
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: VecDeque<i32> = VecDeque::new();
        pending.push_back(from);
        while let Some(id) = pending.pop_front() {
            if !seen.insert(id) {
                continue;
            }
            let Some(block) = blocks.get(&id) else {
                continue;
            };
            if let Some(hits) = targets.get(&id) {
                let mut identities: Vec<String> = Vec::new();
                for hit in hits {
                    if !identities.contains(&fed[*hit].2) {
                        identities.push(fed[*hit].2.clone());
                    }
                }
                if identities.len() != 1 {
                    return None;
                }
                return Some(fed[hits[0]].clone());
            }
            for successor in SemanticReachability::statement_successors(block) {
                if successor != from
                    && blocks
                        .get(&successor)
                        .is_some_and(|next| Self::looks_like_interface_offset_search(next, layout))
                {
                    continue;
                }
                pending.push_back(successor);
            }
        }
        None
    }

    /// C# `CanReach`（1634–1666）。
    fn can_reach(from: i32, to: i32, blocks: &HashMap<i32, SemanticBlock>) -> bool {
        if from == to {
            return true;
        }
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: VecDeque<i32> = VecDeque::new();
        pending.push_back(from);
        while let Some(id) = pending.pop_front() {
            if !seen.insert(id) {
                continue;
            }
            let Some(block) = blocks.get(&id) else {
                continue;
            };
            for successor in SemanticReachability::statement_successors(block) {
                if successor == to {
                    return true;
                }
                pending.push_back(successor);
            }
        }
        false
    }

    /// C# `CollapseReconvergedInterfaceSearches`（1674–1735）。
    pub fn collapse_reconverged_interface_searches(
        &self,
        method: SemanticMethod,
        resolver: &dyn IVirtualDispatchResolver,
    ) -> VirtualDispatchFoldingResult {
        let Some(layout) = resolver
            .dispatch_layout()
            .filter(|layout| layout.interface_offsets_count > 0 && layout.interface_offsets > 0)
        else {
            return VirtualDispatchFoldingResult { method, folded: 0 };
        };

        let blocks: HashMap<i32, SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b.clone())).collect();
        let mut pure: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            if Self::is_offset_search_pure(block) {
                pure.insert(block.id);
            }
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in method.blocks.clone() {
            if rewritten.contains_key(&block.id)
                || block.statements.is_empty()
                || !matches!(
                    block.statements.last().map(|s| &s.kind),
                    Some(SemanticStatementKind::ConditionalBranch { .. })
                )
                || block.statements.iter().any(|statement| {
                    !matches!(
                        statement.kind,
                        SemanticStatementKind::Assign { .. }
                            | SemanticStatementKind::Branch { .. }
                            | SemanticStatementKind::ConditionalBranch { .. }
                    )
                })
                || block
                    .statements
                    .iter()
                    .filter(|s| matches!(s.kind, SemanticStatementKind::ConditionalBranch { .. }))
                    .count()
                    != 1
            {
                continue;
            }
            let (true_block, false_block) = match &block.statements.last().unwrap().kind {
                SemanticStatementKind::ConditionalBranch {
                    true_block,
                    false_block,
                    ..
                } => (*true_block, *false_block),
                _ => unreachable!(),
            };
            let Some((true_exit, true_skipped)) =
                Self::try_single_search_exit(true_block, &pure, &blocks)
            else {
                continue;
            };
            let Some((false_exit, false_skipped)) =
                Self::try_single_search_exit(false_block, &pure, &blocks)
            else {
                continue;
            };
            if true_exit != false_exit {
                continue;
            }
            let mut skipped: HashSet<i32> = true_skipped;
            skipped.extend(false_skipped);
            if !Self::mentions_interface_layout(&block, layout)
                && !skipped.iter().any(|id| {
                    blocks.get(id).is_some_and(|skipped_block| {
                        Self::mentions_interface_layout(skipped_block, layout)
                    })
                })
            {
                continue;
            }
            if Self::search_defs_escape(&skipped, true_exit, &blocks) {
                continue;
            }
            rewritten.insert(
                block.id,
                Self::rewrite_search_join(&block, true_exit, &blocks, &skipped),
            );
        }

        if rewritten.is_empty() {
            VirtualDispatchFoldingResult { method, folded: 0 }
        } else {
            VirtualDispatchFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded: rewritten.len() as i32,
            }
        }
    }

    /// C# `TrySingleSearchExit`（1737–1788）。
    fn try_single_search_exit(
        start: i32,
        pure: &HashSet<i32>,
        blocks: &HashMap<i32, SemanticBlock>,
    ) -> Option<(i32, HashSet<i32>)> {
        let mut skipped: HashSet<i32> = HashSet::new();
        let mut found: Option<i32> = None;
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: Vec<i32> = vec![start];
        while let Some(id) = pending.pop() {
            if !seen.insert(id) {
                continue;
            }
            let Some(block) = blocks.get(&id) else {
                continue;
            };
            if !pure.contains(&id) {
                if let Some(previous) = found
                    && previous != id
                {
                    return None;
                }
                found = Some(id);
                continue;
            }
            skipped.insert(id);
            let successors = SemanticReachability::statement_successors(block);
            if successors.is_empty() {
                return None;
            }
            pending.extend(successors);
        }
        found.map(|exit| (exit, skipped))
    }

    /// C# `IsOffsetSearchPure`（1790–1811）。
    fn is_offset_search_pure(block: &SemanticBlock) -> bool {
        for statement in block.statements.iter() {
            match &statement.kind {
                SemanticStatementKind::Branch { .. }
                | SemanticStatementKind::ConditionalBranch { .. } => continue,
                SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. })
                        && Self::is_search_computation(value) =>
                {
                    continue;
                }
                _ => return false,
            }
        }
        !block.statements.is_empty()
    }

    /// C# `IsSearchComputation`（1813–1831）。
    fn is_search_computation(expression: &SemanticExpression) -> bool {
        for node in SemanticExpressionWalk::all(Some(&Arc::new(expression.clone()))) {
            match &node.kind {
                SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::Call { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::NewObject { .. } => return false,
                SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if !Self::is_search_intrinsic(name) =>
                {
                    return false;
                }
                _ => {}
            }
        }
        true
    }

    /// C# `IsSearchIntrinsic`（1833–1837）。
    fn is_search_intrinsic(name: &str) -> bool {
        matches!(
            name,
            "load.unknown"
                | "load.compound"
                | "load.compound_part"
                | "arm64.add"
                | "arm64.sub"
                | "ptr.add"
                | "ptr.subtract"
                | "arm64.nzcv.subtract"
                | "arm64.nzcv.add"
                | "arm64.nzcv.and"
        ) || name.starts_with("metadata.type")
    }

    /// C# `MentionsInterfaceLayout`（1839–1861）。
    fn mentions_interface_layout(block: &SemanticBlock, layout: InterfaceDispatchFacts) -> bool {
        for statement in block.statements.iter() {
            for expression in SemanticExpressionWalk::all_statement(statement) {
                let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &expression.kind
                else {
                    continue;
                };
                if arguments.len() < 2 {
                    continue;
                }
                let layout_load = matches!(
                    name.as_ref(),
                    "load.unknown" | "load.compound" | "load.compound_part"
                );
                if layout_load
                    && let Some(offset) =
                        SemanticConstants::try_int64(&arguments[arguments.len() - 1])
                    && (offset == layout.interface_offsets_count
                        || offset == layout.interface_offsets)
                {
                    return true;
                }
            }
        }
        false
    }

    /// C# `SearchDefsEscape`（1863–1915）。
    fn search_defs_escape(
        skipped: &HashSet<i32>,
        exit: i32,
        blocks: &HashMap<i32, SemanticBlock>,
    ) -> bool {
        let mut defined: HashSet<i32> = HashSet::new();
        for id in skipped {
            let Some(block) = blocks.get(id) else {
                continue;
            };
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    defined.insert(*id);
                }
            }
        }
        if defined.is_empty() {
            return false;
        }
        let mut seen: HashSet<i32> = skipped.clone();
        let mut pending: Vec<i32> = vec![exit];
        while let Some(id) = pending.pop() {
            if !seen.insert(id) {
                continue;
            }
            let Some(block) = blocks.get(&id) else {
                continue;
            };
            for statement in block.statements.iter() {
                for node in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind
                        && defined.contains(id)
                    {
                        return true;
                    }
                }
            }
            pending.extend(SemanticReachability::statement_successors(block));
        }
        false
    }

    /// C# `IsSlotLookupCall`（1921–1938）。
    /// NOTE(port): `call.Operation is Interface|Virtual` 无 IR 字段，降级为
    /// `calls_resolved_method` 为真即 helper 绑定（与主文件 `IsDispatchLookup` 一致）。
    fn is_slot_lookup_call(value: &Arc<SemanticExpression>) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            calls_resolved_method,
            ..
        } = &value.kind
        else {
            return false;
        };
        if name.as_ref() != "call.unknown" || arguments.len() < 3 {
            return false;
        }
        if *calls_resolved_method {
            return true;
        }
        fn is_metadata_type(argument: &SemanticExpression) -> bool {
            matches!(&argument.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.starts_with("metadata.type:"))
        }
        (is_metadata_type(&arguments[1]) && Self::small_constant(&arguments[2]).is_some())
            || (Self::small_constant(&arguments[0]).is_some() && is_metadata_type(&arguments[2]))
    }

    /// C# `RewriteSearchJoin`（1940–2029）。
    fn rewrite_search_join(
        block: &SemanticBlock,
        exit: i32,
        blocks: &HashMap<i32, SemanticBlock>,
        skipped: &HashSet<i32>,
    ) -> SemanticBlock {
        let mut used_after: HashSet<i32> = HashSet::new();
        let mut seen: HashSet<i32> = skipped.clone();
        seen.insert(block.id);
        let mut pending: Vec<i32> = vec![exit];
        while let Some(id) = pending.pop() {
            if !seen.insert(id) {
                continue;
            }
            let Some(next) = blocks.get(&id) else {
                continue;
            };
            for statement in next.statements.iter() {
                for node in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        used_after.insert(*id);
                    }
                }
            }
            pending.extend(SemanticReachability::statement_successors(next));
        }

        let body: Vec<SemanticStatement> = block
            .statements
            .iter()
            .filter(|statement| {
                !matches!(
                    statement.kind,
                    SemanticStatementKind::ConditionalBranch { .. }
                )
            })
            .cloned()
            .collect();
        // 结果没人读的赋值随搜索一起丢，前提是那次求值本身没有副作用，或者就是协议自己的槽查询。
        let mut keep = vec![false; body.len()];
        for (index, statement) in body.iter().enumerate() {
            keep[index] = !(matches!(&statement.kind, SemanticStatementKind::Assign { target, value }
                if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if !used_after.contains(id))
                    && (AsyncStateMachineGraph::is_side_effect_free(value.as_ref())
                        || Self::is_slot_lookup_call(value))));
        }
        let mut changed = true;
        while changed {
            changed = false;
            let mut used_here: HashSet<i32> = HashSet::new();
            for (index, statement) in body.iter().enumerate() {
                if !keep[index] {
                    continue;
                }
                for node in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        used_here.insert(*id);
                    }
                }
            }
            for (index, statement) in body.iter().enumerate() {
                if keep[index] {
                    continue;
                }
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && used_here.contains(id)
                {
                    keep[index] = true;
                    changed = true;
                }
            }
        }

        let mut statements: Vec<SemanticStatement> = Vec::new();
        for (index, statement) in body.iter().enumerate() {
            if keep[index] {
                statements.push(statement.clone());
            }
        }
        statements.push(SemanticStatement {
            kind: SemanticStatementKind::Branch { target_block: exit },
            evidence: block.statements[block.statements.len() - 1]
                .evidence
                .clone(),
        });
        SemanticBlock {
            id: block.id,
            statements: Arc::from(statements),
            exception_successors: block.exception_successors.clone(),
        }
    }

    /// C# `HoistedCountKlassOwner`（2032–2053）。
    fn hoisted_count_klass_owner(
        block: &SemanticBlock,
        layout: InterfaceDispatchFacts,
        singles: &SingleAssignmentsMap,
    ) -> Option<ExprRef> {
        if !Self::ends_with_offset_search(block) {
            return None;
        }
        let last = block.statements.last()?;
        let SemanticStatementKind::ConditionalBranch { condition, .. } = &last.kind else {
            return None;
        };
        let SemanticExpressionKind::Binary { operator, left, .. } = &condition.kind else {
            return None;
        };
        if !matches!(operator.as_ref(), "==" | "!=") {
            return None;
        }
        let SemanticExpressionKind::Local { id: count_id, .. } = &left.kind else {
            return None;
        };
        let read = singles.get(count_id)?;
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &read.kind
        else {
            return None;
        };
        if arguments.len() != 2 {
            return None;
        }
        let SemanticExpressionKind::Local { id: klass_id, .. } = &arguments[0].kind else {
            return None;
        };
        if !Self::is_memory_load(name)
            || SemanticConstants::try_int64(&arguments[1]) != Some(layout.interface_offsets_count)
        {
            return None;
        }
        let klass_read = singles.get(klass_id)?;
        let SemanticExpressionKind::RuntimeIntrinsic {
            name: load_name,
            arguments: load_arguments,
            ..
        } = &klass_read.kind
        else {
            return None;
        };
        if load_arguments.is_empty()
            || !Self::is_memory_load(load_name)
            || !(load_arguments.len() == 1
                || Self::small_constant(&load_arguments[load_arguments.len() - 1]) == Some(0))
        {
            return None;
        }
        Some(Arc::new(load_arguments[0].clone()))
    }

    /// C# `LooksLikeInterfaceOffsetSearch`（2059–2102）。
    fn looks_like_interface_offset_search(
        block: &SemanticBlock,
        layout: InterfaceDispatchFacts,
    ) -> bool {
        if !Self::ends_with_offset_search(block) {
            return false;
        }
        let mut saw_klass = false;
        let mut saw_layout = false;
        for statement in block.statements.iter() {
            let value = match &statement.kind {
                SemanticStatementKind::Assign { value, .. } => Some(value),
                SemanticStatementKind::Expression { value } => Some(value),
                _ => None,
            };
            let Some(value) = value else {
                continue;
            };
            let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &value.kind
            else {
                continue;
            };
            if !Self::is_memory_load(name) || arguments.is_empty() {
                continue;
            }
            if arguments.len() == 1
                || Self::small_constant(&arguments[arguments.len() - 1]) == Some(0)
            {
                saw_klass = true;
            }
            // klass->interfaceOffsetsCount / interfaceOffsets 的位移来自画像。
            if arguments.len() >= 2
                && let Some(offset) = SemanticConstants::try_int64(&arguments[arguments.len() - 1])
                && (offset == layout.interface_offsets_count || offset == layout.interface_offsets)
            {
                saw_layout = true;
            }
        }
        saw_klass && saw_layout
    }

    /// C# `HasKlassLoadOf`（2104–2132）。
    fn has_klass_load_of(
        block: &SemanticBlock,
        receiver: &Arc<SemanticExpression>,
        singles: &SingleAssignmentsMap,
        assignments: Option<&AllAssignmentsMap>,
    ) -> bool {
        for statement in block.statements.iter() {
            let SemanticStatementKind::Assign { value, .. } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &value.kind
            else {
                continue;
            };
            if name.as_ref() != "load.unknown" || arguments.is_empty() {
                continue;
            }
            if !Self::same_dispatch_receiver(
                &Arc::new(arguments[0].clone()),
                receiver,
                singles,
                assignments,
            ) {
                continue;
            }
            if arguments.len() == 1
                || Self::small_constant(&arguments[arguments.len() - 1]) == Some(0)
            {
                return true;
            }
        }
        false
    }

    /// C# `SameDispatchReceiver`（2139–2184）。
    fn same_dispatch_receiver(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        singles: &SingleAssignmentsMap,
        assignments: Option<&AllAssignmentsMap>,
    ) -> bool {
        if let (Some(left_key), Some(right_key)) =
            (Self::receiver_key(left), Self::receiver_key(right))
            && left_key == right_key
        {
            return true;
        }
        let peeled_left = Self::peel_receiver(left, singles);
        let peeled_right = Self::peel_receiver(right, singles);
        if let (Some(left_key), Some(right_key)) = (
            Self::receiver_key(&peeled_left),
            Self::receiver_key(&peeled_right),
        ) && left_key == right_key
        {
            return true;
        }
        if let (
            SemanticExpressionKind::Field {
                key: left_key,
                receiver: left_receiver,
                is_static: left_static,
            },
            SemanticExpressionKind::Field {
                key: right_key,
                receiver: right_receiver,
                is_static: right_static,
            },
        ) = (&peeled_left.kind, &peeled_right.kind)
            && left_key == right_key
            && left_static == right_static
            && (*left_static
                || (left_receiver.is_some()
                    && right_receiver.is_some()
                    && Self::same_dispatch_receiver(
                        left_receiver.as_ref().unwrap(),
                        right_receiver.as_ref().unwrap(),
                        singles,
                        None,
                    ))
                || (left_receiver.is_none() && right_receiver.is_none()))
        {
            return true;
        }
        // 快/慢路径汇合后接收者常是 φ：各臂都是同一字段的拷贝。
        if let Some(assignments) = assignments
            && let Some(left_root) = Self::unique_receiver_root(&peeled_left, singles, assignments)
            && let Some(right_root) =
                Self::unique_receiver_root(&peeled_right, singles, assignments)
        {
            return Self::same_dispatch_receiver(&left_root, &right_root, singles, None);
        }
        false
    }

    /// C# `UniqueReceiverRoot`（2186–2233）。
    fn unique_receiver_root(
        expression: &Arc<SemanticExpression>,
        singles: &SingleAssignmentsMap,
        assignments: &AllAssignmentsMap,
    ) -> Option<ExprRef> {
        fn inner(
            expression: &Arc<SemanticExpression>,
            singles: &SingleAssignmentsMap,
            assignments: &AllAssignmentsMap,
            visiting: &mut HashSet<i32>,
        ) -> Option<ExprRef> {
            let peeled = VirtualDispatchFolding::peel_receiver(expression, singles);
            if matches!(
                peeled.kind,
                SemanticExpressionKind::Field { .. } | SemanticExpressionKind::Parameter { .. }
            ) {
                return Some(peeled);
            }
            let SemanticExpressionKind::Local { id, .. } = &peeled.kind else {
                return None;
            };
            let id = *id;
            let values = assignments.get(&id).filter(|values| !values.is_empty())?;
            if !visiting.insert(id) {
                return None;
            }
            let mut root: Option<ExprRef> = None;
            for value in values.clone() {
                let inner_root = inner(&value, singles, assignments, visiting)?;
                match &root {
                    None => root = Some(inner_root),
                    Some(existing) => {
                        if !VirtualDispatchFolding::same_dispatch_receiver(
                            existing,
                            &inner_root,
                            singles,
                            None,
                        ) {
                            return None;
                        }
                    }
                }
            }
            root
        }
        inner(expression, singles, assignments, &mut HashSet::new())
    }

    /// C# `PeelReceiver`（2235–2256）。
    fn peel_receiver(
        expression: &Arc<SemanticExpression>,
        singles: &SingleAssignmentsMap,
    ) -> ExprRef {
        let mut current = expression.clone();
        for _ in 0..8 {
            let SemanticExpressionKind::Local { id, .. } = &current.kind else {
                return current;
            };
            let Some(definition) = singles.get(id) else {
                return current;
            };
            if !matches!(
                definition.kind,
                SemanticExpressionKind::Local { .. }
                    | SemanticExpressionKind::Field { .. }
                    | SemanticExpressionKind::Parameter { .. }
            ) {
                return current;
            }
            current = definition.clone();
        }
        current
    }

    /// C# `InferStructureReturn`（2258–2324）。
    fn infer_structure_return(
        continuation: Option<&SemanticBlock>,
        info: &DispatchMethodInfo,
        single_assignments: &SingleAssignmentsMap,
    ) -> Option<ExprRef> {
        let continuation = continuation?;
        if info.returns_void
            || !matches!(info.return_type, Some(TypeConstraint::ManagedValue { .. }))
        {
            return None;
        }
        let mut root: Option<SemanticExpression> = None;
        let mut min_offset: Option<i64> = None;
        let mut evidence: Option<EvidenceSet> = None;
        for statement in continuation.statements.iter() {
            let SemanticStatementKind::Assign { value, .. } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &value.kind
            else {
                continue;
            };
            if !matches!(name.as_ref(), "load.unknown" | "load.compound") || arguments.is_empty() {
                continue;
            }
            let (candidate, mut offset) =
                FrameAddresses::try_flatten(&arguments[0], single_assignments, None, false);
            if !Self::is_frame_root(&candidate, single_assignments) {
                continue;
            }
            if arguments.len() >= 2
                && let Some(displacement) = SemanticConstants::try_int64(&arguments[1])
            {
                offset += displacement;
            }
            match &root {
                None => {
                    root = Some(candidate);
                    min_offset = Some(offset);
                    evidence = Some(value.evidence.clone());
                }
                Some(existing) => {
                    if !FrameAddresses::same_root(existing, &candidate) {
                        return None;
                    }
                    if offset < min_offset.unwrap() {
                        min_offset = Some(offset);
                    }
                }
            }
        }
        match (root, min_offset) {
            (Some(frame), Some(start)) => Some(Self::reconstruct_frame_address(
                &frame,
                start,
                evidence.unwrap_or_else(|| frame.evidence.clone()),
            )),
            _ => None,
        }
    }

    /// C# `ReconstructFrameAddress`（2326–2345）。
    fn reconstruct_frame_address(
        root: &SemanticExpression,
        offset: i64,
        evidence: EvidenceSet,
    ) -> ExprRef {
        if offset == 0 {
            return Arc::new(root.clone());
        }
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from("+"),
                left: Arc::new(root.clone()),
                right: Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: ConstValue::I64(offset),
                        written_to_register: false,
                    },
                    ty: TypeConstraint::Integer {
                        width: 64,
                        signedness: Signedness::Signed,
                        evidence: evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    },
                    evidence: evidence.clone(),
                }),
            },
            ty: root.ty.clone(),
            evidence,
        })
    }

    /// C# `IsFrameRoot`（2347–2355）。
    fn is_frame_root(root: &SemanticExpression, single_assignments: &SingleAssignmentsMap) -> bool {
        FramePointerAddressFolding::is_frame_address(root)
            || (matches!(&root.kind, SemanticExpressionKind::Local { id, .. }
            if single_assignments.get(id).is_some_and(|definition| {
                FramePointerAddressFolding::is_lost_stack_allocation(definition)
                    || FramePointerAddressFolding::is_frame_address(definition)
            })))
    }

    /// C# `FindNestedIndirectCall`（3934–3958）：语句值里第一个嵌套的
    /// `call.indirect` intrinsic（只穿 Unary）。
    pub fn find_nested_indirect_call(
        statement: &SemanticStatement,
    ) -> Option<Arc<SemanticExpression>> {
        let value = match &statement.kind {
            SemanticStatementKind::Assign { value, .. }
            | SemanticStatementKind::Expression { value }
            | SemanticStatementKind::Return {
                value: Some(value), ..
            }
            | SemanticStatementKind::Throw { value, .. }
            | SemanticStatementKind::ConditionalBranch {
                condition: value, ..
            } => value,
            _ => return None,
        };
        Self::find_nested_indirect_call_expr(value)
    }

    /// 表达式版 `FindNestedIndirectCall`。
    pub fn find_nested_indirect_call_expr(
        expression: &SemanticExpression,
    ) -> Option<Arc<SemanticExpression>> {
        match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "call.indirect" => {
                let _ = arguments;
                Some(Arc::new(expression.clone()))
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                Self::find_nested_indirect_call_expr(operand)
            }
            _ => None,
        }
    }

    /// C# `CallContinuation`（385–410）。
    pub fn call_continuation(
        call_block: &SemanticBlock,
        call_index: usize,
    ) -> Option<TailAfterCall> {
        if let Some(statement) = call_block.statements.get(call_index)
            && matches!(statement.kind, SemanticStatementKind::Return { .. })
            && Self::find_nested_indirect_call(statement).is_some()
        {
            return Some(TailAfterCall {
                block_id: None,
                returned: Some(statement.clone()),
            });
        }
        for statement in call_block.statements.iter().skip(call_index + 1) {
            match &statement.kind {
                SemanticStatementKind::Branch { target_block } => {
                    return Some(TailAfterCall {
                        block_id: Some(*target_block),
                        returned: None,
                    });
                }
                SemanticStatementKind::Return { .. } => {
                    return Some(TailAfterCall {
                        block_id: None,
                        returned: Some(statement.clone()),
                    });
                }
                SemanticStatementKind::Assign { target, value }
                    if Self::is_slot_computation_value(value) =>
                {
                    let _ = target;
                    continue;
                }
                _ => return None,
            }
        }
        None
    }

    /// C# `IsSlotComputationAssign`（874–891）的值谓词部分。
    fn is_slot_computation_value(value: &SemanticExpression) -> bool {
        match &value.kind {
            SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Binary { .. } => true,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                matches!(
                    name.as_ref(),
                    "load.unknown"
                        | "load.compound"
                        | "load.compound_part"
                        | "arm64.add"
                        | "ptr.add"
                        | "ptr.subtract"
                ) || name.starts_with("metadata.type:")
                    || Self::is_interface_resolve_call(value)
            }
            _ => false,
        }
    }

    /// C# `IsInterfaceResolveCall`（VirtualDispatchFolding.cs:7421–7426）。
    pub fn is_interface_resolve_call(value: &SemanticExpression) -> bool {
        matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
            if name.as_ref() == "call.unknown" && arguments.len() >= 3)
    }

    /// C# `IsPureRelayBlock`（338–357）：relay 块（纯拷贝赋值 + Branch）。
    pub fn is_pure_relay_block(block: &SemanticBlock, target_local: i32) -> bool {
        if block.statements.is_empty()
            || !matches!(
                block.statements.last().map(|s| &s.kind),
                Some(SemanticStatementKind::Branch { .. })
            )
        {
            return false;
        }
        for statement in block.statements[..block.statements.len() - 1].iter() {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                return false;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                return false;
            };
            if *id == target_local || !Self::is_pure_relay_value(value.as_ref()) {
                return false;
            }
        }
        true
    }

    /// C# `IsPureRelayValue`（359–368）。
    pub fn is_pure_relay_value(value: &SemanticExpression) -> bool {
        match &value.kind {
            SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Unknown { .. } => true,
            SemanticExpressionKind::Unary { operator, operand } => {
                matches!(
                    operator.as_ref(),
                    "cast" | "zero_extend" | "sign_extend" | "truncate" | "as"
                ) && Self::is_pure_relay_value(operand)
            }
            _ => false,
        }
    }

    /// C# `IsInvokeAddressTail`（855–872）。
    pub fn is_invoke_address_tail(block: &SemanticBlock) -> bool {
        for statement in block.statements.iter() {
            match &statement.kind {
                SemanticStatementKind::Branch { .. } => continue,
                SemanticStatementKind::Assign { value, .. }
                    if Self::is_slot_computation_value(value) =>
                {
                    continue;
                }
                _ => return false,
            }
        }
        true
    }

    /// C# `IsArmBlock`（893–899）。
    pub fn is_arm_block(block: &SemanticBlock) -> bool {
        Self::is_invoke_address_tail(block)
            || Self::is_user_only_block(block)
            || block.statements.iter().all(|statement| {
                matches!(statement.kind, SemanticStatementKind::Branch { .. })
                    || matches!(&statement.kind, SemanticStatementKind::Assign { value, .. }
                        if Self::is_slot_computation_value(value))
                    || Self::is_user_side_effect(statement)
            })
    }

    /// C# `IsUserOnlyBlock`（901–919）。
    pub fn is_user_only_block(block: &SemanticBlock) -> bool {
        let mut saw_user = false;
        for statement in block.statements.iter() {
            match &statement.kind {
                SemanticStatementKind::Branch { .. } => continue,
                _ if Self::is_user_side_effect(statement) => saw_user = true,
                _ => return false,
            }
        }
        saw_user
    }

    /// C# `IsUserSideEffect`（921–935）。
    pub fn is_user_side_effect(statement: &SemanticStatement) -> bool {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                matches!(target.kind, SemanticExpressionKind::Field { .. })
                    || matches!(
                        value.kind,
                        SemanticExpressionKind::Call { .. }
                            | SemanticExpressionKind::Field { .. }
                            | SemanticExpressionKind::NewObject { .. }
                    )
            }
            SemanticStatementKind::Expression { value } => {
                matches!(value.kind, SemanticExpressionKind::Call { .. })
            }
            SemanticStatementKind::StoreIntrinsic { .. } => true,
            _ => false,
        }
    }

    /// C# `ReadAfterCall`（937–967）。
    pub fn read_after_call(
        continuation: &TailAfterCall,
        blocks: &HashMap<i32, SemanticBlock>,
    ) -> HashSet<i32> {
        let mut read: HashSet<i32> = HashSet::new();
        if let Some(returned) = &continuation.returned {
            for node in SemanticExpressionWalk::all_statement(returned) {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                    read.insert(*id);
                }
            }
        }
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: Vec<i32> = Vec::new();
        if let Some(start) = continuation.block_id {
            pending.push(start);
        }
        while let Some(id) = pending.pop() {
            if !seen.insert(id) {
                continue;
            }
            let Some(block) = blocks.get(&id) else {
                continue;
            };
            for statement in block.statements.iter() {
                for node in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        read.insert(*id);
                    }
                }
            }
            let mut successors = SemanticReachability::statement_successors(block);
            successors.extend(block.exception_successors.iter().copied());
            pending.extend(successors);
        }
        read
    }

    /// C# `NextLocalId`（969–976）：最大局部 id + 1。
    pub fn next_local_id(method: &SemanticMethod) -> i32 {
        let mut max = 0;
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for node in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind
                        && *id > max
                    {
                        max = *id;
                    }
                }
            }
        }
        max + 1
    }

    /// C# `NamedInterfaceCall`（1349–1359）。
    pub fn named_interface_call(statement: &SemanticStatement) -> Option<Arc<SemanticExpression>> {
        let value = match &statement.kind {
            SemanticStatementKind::Assign { value, .. }
            | SemanticStatementKind::Expression { value }
            | SemanticStatementKind::Return {
                value: Some(value), ..
            } => value,
            _ => return None,
        };
        if matches!(
            &value.kind,
            SemanticExpressionKind::Call {
                dispatch: CallDispatch::Interface,
                ..
            }
        ) {
            Some(value.clone())
        } else {
            None
        }
    }

    /// C# `DisplayNameOfUserCall`（1464–1470）。
    pub fn display_name_of_user_call(statement: &SemanticStatement) -> Option<String> {
        let value = match &statement.kind {
            SemanticStatementKind::Assign { value, .. }
            | SemanticStatementKind::Expression { value } => value,
            _ => return None,
        };
        match &value.kind {
            SemanticExpressionKind::Call { display_name, .. } => Some(display_name.to_string()),
            _ => None,
        }
    }

    /// C# `FirstEvidence`（1472–1475）。
    pub fn first_evidence(block: Option<&SemanticBlock>) -> EvidenceSet {
        match block {
            Some(block) if !block.statements.is_empty() => block.statements[0].evidence.clone(),
            _ => EvidenceSet::empty(),
        }
    }
}
