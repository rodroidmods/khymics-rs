//! Port of `Khymics.Decompiler/Semantics/FullySharedCallerFolding.cs` (1,536 lines).
//!
//! 双向完整泛型共享（Full Generic Sharing，Unity 2021.2+ / 6000.4 md39 默认开启）调用方侧 ABI 解包引擎。
//! 与仅针对“调用方本身是 FGS 方法体”的 `FullySharedValueFolding` 不同，本趟按每次调用的被调方是否为 FGS
//! 自动完成两类解包：
//! 1. **FGS 值参数栈槽解包**：被调方原生 ABI 将开放 `T` 形参按 `void*` 指针接收；调用方先把值存入临时栈槽
//!    `sp + off` 再传指针。本趟回溯该栈槽的最近覆盖写，将指针实参解包为原值（含 9–16B 双字打包结构体经
//!    `IntegerAggregateArgumentPacking` 还原 `new T(...)`），并在确认槽后续无读/逃逸时安全删除死写。
//! 2. **FGS 隐藏返回缓冲（`il2cppRetVal`）解包**：被调方把标量/引用/单槽值类型返回值写入 `StructureReturn = sp + retOff`，
//!    调用方紧接着 `load.unknown(sp, retOff)` 读回。本趟在严格支配且无重叠写/逃逸前提下把调用写成
//!    `retLocal = Call(...)`（清空 `StructureReturn`），并把受支配的精确读替换为 `retLocal`。
//!
//! NOTE(port)：C# `ContainsPotentialClobberCall` 还查 `RuntimeIntrinsic.Operation != MetadataInit`；
//! Rust IR 无 `operation` 字段（见 `SemanticExpressionKind::RuntimeIntrinsic` 的 TODO(port)），
//! 只有 `call.` 名称前缀可用，精确等价需 IR 落地该字段后补。

use std::collections::{HashSet, VecDeque};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, ConstValue, InlinedAccessorKind, SemanticBlock, SemanticExpression,
    SemanticExpressionKind, SemanticExpressionMap, SemanticExpressionWalk, SemanticMethod,
    SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use super::frame_addresses::FrameAddresses;
use super::fully_shared_generic_abi::FullySharedGenericAbi;
use super::integer_aggregate_argument_packing::IntegerAggregateArgumentPacking;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_dominators::SemanticDominators;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;
use super::shared_generic_use_folding::SharedGenericUseFolding;

type Definitions = IndexMap<i32, Arc<SemanticExpression>>;

#[derive(Clone, Debug)]
pub struct FullySharedCallerFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// 完全共享泛型（FGS）调用方 ABI 折叠。
pub struct FullySharedCallerFolding;

/// `UnwrapPointerValueArguments` 收集的死栈槽写候选。
struct DeadStoreCandidate {
    store_block: i32,
    store_index: usize,
    call_block: i32,
    call_index: usize,
    root: SemanticExpression,
    offset: i64,
    size: i32,
}

impl FullySharedCallerFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> FullySharedCallerFoldingResult {
        if !super::pass_relevance::has(&method, super::pass_relevance::SHARED_GENERIC) {
            return FullySharedCallerFoldingResult {
                method,
                folded: 0,
            };
        }
        if !Self::has_candidate_calls(&method) {
            return FullySharedCallerFoldingResult { method, folded: 0 };
        }

        let mut folded = 0;
        let mut current = method;

        // 先解包 FGS 值参数栈槽（可能释放原本被传址占用的临时槽），再解包 FGS 隐藏返回缓冲。
        current = Self::unwrap_pointer_value_arguments(current, lookup, &mut folded);
        current = Self::unwrap_shared_return_buffers(current, lookup, &mut folded);

        if folded == 0 {
            // C#：folded==0 时返回原始 method（引用同一对象）；Rust 值语义下返回 current
            // （两趟在无折叠时都原样返回入参，故等价）。
            FullySharedCallerFoldingResult {
                method: current,
                folded: 0,
            }
        } else {
            FullySharedCallerFoldingResult {
                method: current,
                folded,
            }
        }
    }

    fn has_candidate_calls(method: &SemanticMethod) -> bool {
        method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
            .any(|node| {
                matches!(&node.kind, SemanticExpressionKind::Call { is_fully_shared_callee: true, .. })
                    || matches!(&node.kind, SemanticExpressionKind::Call { shared_generic_pointer_param_mask, .. } if *shared_generic_pointer_param_mask != 0)
                    || matches!(&node.kind, SemanticExpressionKind::Call { structure_return: Some(_), .. }
                        if Self::is_scalar_or_ref_type(&node.ty))
            })
    }

    /// C# `UnwrapPointerValueArguments`（74–269）。
    fn unwrap_pointer_value_arguments(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
        folded: &mut i32,
    ) -> SemanticMethod {
        let definitions = SemanticDefinitions::collect(&method);
        let blocks: IndexMap<i32, SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b.clone())).collect();
        let preds = Self::build_predecessors(&method);
        let mut block_map: IndexMap<i32, Vec<SemanticStatement>> = IndexMap::new();
        let mut dead_store_candidates: Vec<DeadStoreCandidate> = Vec::new();
        let mut changed = false;

        for block in &method.blocks {
            let mut block_defs: Definitions = IndexMap::new();
            for stmt_index in 0..block.statements.len() {
                let stmt = &block.statements[stmt_index];
                if let Some(call) = Self::try_extract_call(stmt)
                    && let SemanticExpressionKind::Call {
                        parameter_types,
                        shared_generic_pointer_param_mask: mask0,
                        ..
                    } = &call.kind
                    && *mask0 != 0
                    && !parameter_types.is_empty()
                {
                    let mut args: Vec<SemanticExpression> = match &call.kind {
                        SemanticExpressionKind::Call { arguments, .. } => arguments.to_vec(),
                        _ => unreachable!(),
                    };
                    let mut mask = *mask0;
                    let evidence = call.evidence.clone();
                    let mut call_changed = false;
                    let declaring = method.method.declaring_type.clone();
                    for i in 0..args.len().min(parameter_types.len()).min(64) {
                        if (mask & (1u64 << i)) == 0 {
                            continue;
                        }
                        let param_type = parameter_types[i].clone();
                        let Some(expected_size) =
                            Self::try_unwrappable_value_type(&param_type, lookup, &declaring)
                        else {
                            continue;
                        };
                        let Some((root, arg_off)) =
                            Self::try_flatten_frame_slot(&args[i], &definitions, Some(&block_defs))
                        else {
                            continue;
                        };

                        if (9..=16).contains(&expected_size)
                            && matches!(param_type, TypeConstraint::ManagedValue { .. })
                            && lookup.is_some()
                        {
                            let lookup = lookup.expect("checked above");
                            if let Some((
                                low_block,
                                low_idx,
                                low_val,
                                low_width,
                                high_block,
                                high_idx,
                                high_val,
                                high_width,
                            )) = Self::try_find_preceding_two_word_slot_stores(
                                &blocks,
                                &preds,
                                block.id,
                                stmt_index,
                                &root,
                                arg_off,
                                expected_size,
                                &definitions,
                            ) && let Some(packed_wide) =
                                IntegerAggregateArgumentPacking::try_pack(
                                    &param_type,
                                    expected_size,
                                    &low_val,
                                    &high_val,
                                    lookup,
                                    None,
                                    &evidence,
                                )
                            {
                                args[i] = (*packed_wide).clone();
                                mask &= !(1u64 << i);
                                call_changed = true;
                                dead_store_candidates.push(DeadStoreCandidate {
                                    store_block: low_block,
                                    store_index: low_idx,
                                    call_block: block.id,
                                    call_index: stmt_index,
                                    root: root.clone(),
                                    offset: arg_off,
                                    size: low_width,
                                });
                                if high_block != low_block || high_idx != low_idx {
                                    dead_store_candidates.push(DeadStoreCandidate {
                                        store_block: high_block,
                                        store_index: high_idx,
                                        call_block: block.id,
                                        call_index: stmt_index,
                                        root: root.clone(),
                                        offset: arg_off + 8,
                                        size: high_width,
                                    });
                                }
                            }
                            continue;
                        }

                        let Some((store_block_id, store_index, stored_value, store_width)) =
                            Self::try_find_preceding_slot_store(
                                &blocks,
                                &preds,
                                block.id,
                                stmt_index,
                                &root,
                                arg_off,
                                expected_size,
                                &definitions,
                            )
                        else {
                            continue;
                        };
                        let Some(materialized) = Self::materialize_value(
                            &stored_value,
                            store_width,
                            &param_type,
                            expected_size,
                            lookup,
                            &evidence,
                        ) else {
                            continue;
                        };
                        args[i] = materialized;
                        mask &= !(1u64 << i);
                        call_changed = true;
                        dead_store_candidates.push(DeadStoreCandidate {
                            store_block: store_block_id,
                            store_index: store_index,
                            call_block: block.id,
                            call_index: stmt_index,
                            root: root.clone(),
                            offset: arg_off,
                            size: expected_size.max(store_width),
                        });
                    }

                    if call_changed {
                        let updated_call = Self::with_call_arguments_and_mask(&call, args, mask);
                        let list = Self::get_mutable_statements(&mut block_map, block);
                        list[stmt_index] = Self::replace_call_in_statement(stmt, &updated_call);
                        changed = true;
                        *folded += 1;
                    }
                }
                Self::update_block_defs(&mut block_defs, stmt);
            }
        }

        if !changed {
            return method;
        }

        // 先构造已解包调用后的视图，再判断临时栈槽的 store 在调用后是否死写（避免把刚才已经替换掉的调用实参算成槽读取）。
        let updated_method = Self::apply_block_edits(method, &block_map);
        if dead_store_candidates.is_empty() {
            return updated_method;
        }

        let updated_blocks: IndexMap<i32, SemanticBlock> = updated_method
            .blocks
            .iter()
            .map(|b| (b.id, b.clone()))
            .collect();
        let updated_defs = SemanticDefinitions::collect(&updated_method);
        let mut to_delete: HashSet<(i32, usize)> = HashSet::new();
        for cand in &dead_store_candidates {
            if Self::is_slot_dead_after_call(
                &updated_blocks,
                cand.call_block,
                cand.call_index,
                &cand.root,
                cand.offset,
                cand.size,
                &updated_defs,
            ) {
                to_delete.insert((cand.store_block, cand.store_index));
            }
        }

        if to_delete.is_empty() {
            return updated_method;
        }

        let mut cleaned: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &updated_method.blocks {
            if !to_delete.iter().any(|(bid, _)| *bid == block.id) {
                continue;
            }
            let kept: Vec<SemanticStatement> = block
                .statements
                .iter()
                .enumerate()
                .filter(|(i, _)| !to_delete.contains(&(block.id, *i)))
                .map(|(_, s)| s.clone())
                .collect();
            cleaned.insert(
                block.id,
                SemanticBlock::with_exception_successors(
                    block.id,
                    Arc::from(kept),
                    block.exception_successors.clone(),
                ),
            );
        }

        if cleaned.is_empty() {
            updated_method
        } else {
            SemanticReachability::keep_reachable(&updated_method, &cleaned)
        }
    }

    /// C# `UnwrapSharedReturnBuffers`（271–359）。
    fn unwrap_shared_return_buffers(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
        folded: &mut i32,
    ) -> SemanticMethod {
        let definitions = SemanticDefinitions::collect(&method);
        let blocks: IndexMap<i32, SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b.clone())).collect();
        let dominators = SemanticDominators::compute(&method);
        let read_locals = Self::collect_read_locals(&method);
        let mut next_local_id = Self::next_local_id(&method);

        let mut block_map: IndexMap<i32, Vec<SemanticStatement>> = IndexMap::new();
        let mut changed = false;

        for block in &method.blocks {
            let mut block_defs: Definitions = IndexMap::new();
            for stmt_index in 0..block.statements.len() {
                let stmt: SemanticStatement = match block_map.get(&block.id) {
                    Some(list) => list[stmt_index].clone(),
                    None => block.statements[stmt_index].clone(),
                };
                let Some((call, existing_dead_local)) =
                    Self::try_extract_return_buffer_call(&stmt, &read_locals)
                else {
                    Self::update_block_defs(&mut block_defs, &stmt);
                    continue;
                };
                let Some(ret_buf) = Self::call_structure_return(&call) else {
                    Self::update_block_defs(&mut block_defs, &stmt);
                    continue;
                };

                // 只对 FGS 被调方，或明确非 AAPCS64 sret 的标量/枚举/引用/单槽值类型（≤8B）解包；
                // 大结构体（>8B）继续交给 FrameVariableRecovery / StructureReturnBufferFolding。
                let is_fgs_return = Self::call_is_fully_shared(&call)
                    || call.method_key().is_some_and(|key| {
                        FullySharedGenericAbi::is_fully_shared_generic_method(&key)
                    })
                    || Self::is_scalar_or_ref_type(&call.ty);
                let declaring = method.method.declaring_type.clone();
                let ret_width =
                    Self::try_return_slot_width(&call.ty, lookup, &declaring).unwrap_or(0);
                let flattened =
                    Self::try_flatten_frame_slot(&ret_buf, &definitions, Some(&block_defs));
                if !is_fgs_return || !(1..=8).contains(&ret_width) || flattened.is_none() {
                    Self::update_block_defs(&mut block_defs, &stmt);
                    continue;
                }
                let (root, ret_off) = flattened.expect("checked above");

                // 收集受当前调用严格支配、且在 [retOff, retOff + retWidth) 未被覆盖/逃逸之前出现的全部精确 load.unknown。
                let Some(matched_loads) = Self::try_collect_dominated_return_loads(
                    &method,
                    &blocks,
                    &block_map,
                    &dominators,
                    block.id,
                    stmt_index,
                    &root,
                    ret_off,
                    ret_width,
                    Self::is_scalar_or_ref_type(&call.ty),
                    &definitions,
                ) else {
                    Self::update_block_defs(&mut block_defs, &stmt);
                    continue;
                };

                let ret_local: Arc<SemanticExpression> = match existing_dead_local {
                    Some(dead) => {
                        let mut local = (*dead).clone();
                        local.ty = call.ty.clone();
                        Arc::new(local)
                    }
                    None => {
                        let local = SemanticExpression::local(
                            next_local_id,
                            None,
                            call.ty.clone(),
                            call.evidence.clone(),
                        );
                        next_local_id += 1;
                        Arc::new(local)
                    }
                };
                let cleaned_call = Self::with_call_structure_return(&call, None);
                let call_stmt = SemanticStatement::new(
                    SemanticStatementKind::Assign {
                        target: ret_local.clone(),
                        value: cleaned_call,
                    },
                    stmt.evidence.clone(),
                );
                {
                    let list = Self::get_mutable_statements(&mut block_map, block);
                    list[stmt_index] = call_stmt.clone();
                }

                // 按 (BlockId, StmtIndex) 替换对应语句内的精确 load.unknown 表达式为 retLocal。
                // NOTE(port)：C# 用 ReferenceEqualityComparer 收同一引用实例；Rust Walk 给子节点新建 Arc，
                // 指针身份不可靠，改用结构相等比对（同一语句内同一条读只会以同一形态出现，结果等价）。
                let mut by_stmt: IndexMap<(i32, usize), Vec<Arc<SemanticExpression>>> =
                    IndexMap::new();
                for (bid, sidx, load) in matched_loads {
                    by_stmt.entry((bid, sidx)).or_default().push(load);
                }
                for ((bid, sidx), targets) in by_stmt {
                    let target_block = blocks.get(&bid).expect("matched block exists").clone();
                    let list = Self::get_mutable_statements(&mut block_map, &target_block);
                    let current = list[sidx].clone();
                    let ret_local_ref = ret_local.clone();
                    list[sidx] = SemanticExpressionMap::map_statement(&current, &|expr| {
                        if targets
                            .iter()
                            .any(|t| Arc::ptr_eq(t, &expr) || **t == *expr)
                        {
                            ret_local_ref.clone()
                        } else {
                            expr
                        }
                    });
                }

                changed = true;
                *folded += 1;
                Self::update_block_defs(&mut block_defs, &call_stmt);
            }
        }

        if changed {
            Self::apply_block_edits(method, &block_map)
        } else {
            method
        }
    }

    /// C# `TryCollectDominatedReturnLoads`（361–521）。
    #[allow(clippy::too_many_arguments)]
    fn try_collect_dominated_return_loads(
        method: &SemanticMethod,
        blocks: &IndexMap<i32, SemanticBlock>,
        edits: &IndexMap<i32, Vec<SemanticStatement>>,
        dominators: &SemanticDominators,
        call_block_id: i32,
        call_stmt_index: usize,
        root: &SemanticExpression,
        ret_off: i64,
        ret_width: i32,
        is_indivisible_scalar_or_ref: bool,
        definitions: &Definitions,
    ) -> Option<Vec<(i32, usize, Arc<SemanticExpression>)>> {
        let mut loads: Vec<(i32, usize, Arc<SemanticExpression>)> = Vec::new();
        let end_off = ret_off + i64::from(ret_width);
        let mut visited: HashSet<i32> = HashSet::new();
        let mut queue: VecDeque<(i32, usize)> = VecDeque::new();
        queue.push_back((call_block_id, call_stmt_index + 1));

        while let Some((bid, start_idx)) = queue.pop_front() {
            if start_idx == 0 && !visited.insert(bid) {
                continue;
            }
            let Some(block) = blocks.get(&bid) else {
                continue;
            };
            let stmts: Vec<SemanticStatement> = match edits.get(&bid) {
                Some(edited) => edited.clone(),
                None => block.statements.to_vec(),
            };
            let mut block_defs: Definitions = IndexMap::new();
            for pre in 0..start_idx.min(stmts.len()) {
                Self::update_block_defs(&mut block_defs, &stmts[pre]);
            }

            let mut killed = false;
            for i in start_idx..stmts.len() {
                let s = &stmts[i];

                // 先检查语句内部是否读到了该槽（包括精确读、不对齐/部分重叠读，以及把该槽地址交给其他调用）。
                for node in SemanticExpressionWalk::all_statement(s) {
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        name,
                        arguments,
                        access_width,
                        ..
                    } = &node.kind
                        && name.starts_with("load.")
                        && !arguments.is_empty()
                    {
                        if let Some((l_root, l_off, l_width)) =
                            Self::try_load_frame_range(&node, definitions, Some(&block_defs))
                            && FrameAddresses::same_root(&l_root, root)
                            && Self::ranges_overlap(
                                l_off,
                                l_off + i64::from(l_width),
                                ret_off,
                                end_off,
                            )
                        {
                            if name.as_ref() == "load.unknown"
                                && l_off == ret_off
                                && (*access_width == 0 || l_width == ret_width)
                            {
                                loads.push((bid, i, node.clone()));
                            } else {
                                // 部分字段读或 compound 宽读：交给 FrameVariableRecovery 处理整颗结构体，不硬拆。
                                return None;
                            }
                        }
                        continue;
                    }

                    // 任何逃逸到调用/内建的该区间地址均中止，避免丢掉真实的 sret/byref 语义。
                    if let SemanticExpressionKind::Call {
                        structure_return: nested_sret,
                        arguments,
                        ..
                    } = &node.kind
                    {
                        if let Some(sret) = nested_sret
                            && let Some((sr_root, sr_off)) =
                                Self::try_flatten_frame_slot(sret, definitions, Some(&block_defs))
                            && FrameAddresses::same_root(&sr_root, root)
                            && Self::ranges_overlap(sr_off, sr_off + 8, ret_off, end_off)
                        {
                            // 下一次调用复用同一个栈槽作为 sret，视为覆盖终止。
                            killed = true;
                            break;
                        }
                        for arg in arguments.iter() {
                            if let Some((a_root, a_off)) =
                                Self::try_flatten_frame_slot(arg, definitions, Some(&block_defs))
                                && FrameAddresses::same_root(&a_root, root)
                                && Self::ranges_overlap(a_off, a_off + 8, ret_off, end_off)
                            {
                                return None;
                            }
                        }
                    } else if let SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } = &node.kind
                        && name.starts_with("call.")
                    {
                        for arg in arguments.iter() {
                            if let Some((a_root, a_off)) =
                                Self::try_flatten_frame_slot(arg, definitions, Some(&block_defs))
                                && FrameAddresses::same_root(&a_root, root)
                                && Self::ranges_overlap(a_off, a_off + 8, ret_off, end_off)
                            {
                                return None;
                            }
                        }
                    }
                }

                if killed {
                    break;
                }

                // 若当前语句覆盖了 [retOff, endOff)，沿本路停止传播；
                // 对于不可分割的标量/托管引用，任意重叠写均彻底破坏旧值，直接视为覆盖终止；
                // 仅多字段值类型部分覆盖时保守中止（交由 FrameVariableRecovery 处理部分字段更新）。
                if matches!(s.kind, SemanticStatementKind::StoreIntrinsic { .. })
                    && let Some((s_root, s_off, s_width, _)) =
                        Self::try_store_frame_range(s, definitions, Some(&block_defs))
                    && FrameAddresses::same_root(&s_root, root)
                    && Self::ranges_overlap(s_off, s_off + i64::from(s_width), ret_off, end_off)
                {
                    if is_indivisible_scalar_or_ref
                        || (s_off <= ret_off && s_off + i64::from(s_width) >= end_off)
                    {
                        killed = true;
                        break;
                    }
                    return None;
                }

                Self::update_block_defs(&mut block_defs, s);
            }

            if killed {
                continue;
            }

            for succ in Self::successors_of(block, &stmts) {
                if !dominators.dominates(call_block_id, succ) {
                    // 离开支配区前槽仍未覆盖：若任意非支配块读了该槽，不能清空 StructureReturn。
                    if Self::any_non_dominated_block_reads_slot(
                        method,
                        blocks,
                        edits,
                        dominators,
                        call_block_id,
                        root,
                        ret_off,
                        end_off,
                        definitions,
                    ) {
                        return None;
                    }
                    continue;
                }
                if !visited.contains(&succ) {
                    queue.push_back((succ, 0));
                }
            }
        }

        if loads.is_empty() { None } else { Some(loads) }
    }

    /// C# `AnyNonDominatedBlockReadsSlot`（523–562）。
    #[allow(clippy::too_many_arguments)]
    fn any_non_dominated_block_reads_slot(
        method: &SemanticMethod,
        _blocks: &IndexMap<i32, SemanticBlock>,
        edits: &IndexMap<i32, Vec<SemanticStatement>>,
        dominators: &SemanticDominators,
        call_block_id: i32,
        root: &SemanticExpression,
        ret_off: i64,
        end_off: i64,
        definitions: &Definitions,
    ) -> bool {
        for block in &method.blocks {
            if dominators.dominates(call_block_id, block.id) {
                continue;
            }
            let stmts: Vec<SemanticStatement> = match edits.get(&block.id) {
                Some(edited) => edited.clone(),
                None => block.statements.to_vec(),
            };
            let mut block_defs: Definitions = IndexMap::new();
            for stmt in &stmts {
                for node in SemanticExpressionWalk::all_statement(stmt) {
                    if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &node.kind
                        && name.starts_with("load.")
                        && let Some((l_root, l_off, l_width)) =
                            Self::try_load_frame_range(&node, definitions, Some(&block_defs))
                        && FrameAddresses::same_root(&l_root, root)
                        && Self::ranges_overlap(l_off, l_off + i64::from(l_width), ret_off, end_off)
                    {
                        return true;
                    }
                }
                Self::update_block_defs(&mut block_defs, stmt);
            }
        }
        false
    }

    /// C# `TryFindPrecedingSlotStore`（564–668）。
    #[allow(clippy::too_many_arguments)]
    fn try_find_preceding_slot_store(
        blocks: &IndexMap<i32, SemanticBlock>,
        preds: &IndexMap<i32, Vec<i32>>,
        call_block_id: i32,
        call_stmt_index: usize,
        root: &SemanticExpression,
        arg_off: i64,
        expected_size: i32,
        definitions: &Definitions,
    ) -> Option<(i32, usize, SemanticExpression, i32)> {
        let end_off = arg_off + i64::from(expected_size);
        let mut current_block_id = call_block_id;
        let mut start_idx: i64 = call_stmt_index as i64 - 1;
        let mut visited: HashSet<i32> = HashSet::new();
        let mut overwritten_locals: HashSet<i32> = HashSet::new();

        for _hops in 0..4 {
            let block = blocks.get(&current_block_id)?;
            let block_defs_at = Self::block_defs_snapshots(block, start_idx);

            let mut i = start_idx;
            while i >= 0 {
                let s = &block.statements[i as usize];
                if matches!(s.kind, SemanticStatementKind::StoreIntrinsic { .. }) {
                    // 未知地址写：可能别名同一栈槽，保守中止。
                    let (s_root, s_off, s_width, s_val) = Self::try_store_frame_range(
                        s,
                        definitions,
                        Some(&block_defs_at[i as usize]),
                    )?;
                    if FrameAddresses::same_root(&s_root, root)
                        && Self::ranges_overlap(s_off, s_off + i64::from(s_width), arg_off, end_off)
                    {
                        if s_val.is_none()
                            || s_off != arg_off
                            || (s_width < expected_size
                                && !matches!(&s_val, Some(v) if matches!(&v.kind, SemanticExpressionKind::Constant { .. }) && SemanticConstants::try_int64(v) == Some(0)))
                        {
                            return None;
                        }
                        let s_val = s_val.expect("checked above");
                        // 被存的值若依赖了在 store 和 call 之间被改写的局部，不可直接挪到 call 处求值。
                        if Self::references_any_local(&s_val, &overwritten_locals) {
                            return None;
                        }
                        return Some((current_block_id, i as usize, s_val, s_width));
                    }
                    i -= 1;
                    continue;
                }

                if matches!(
                    s.kind,
                    SemanticStatementKind::MemoryFence { .. } | SemanticStatementKind::Throw { .. }
                ) {
                    return None;
                }

                // 跨过普通纯赋值或元数据初始化；遇到其他托管/未知调用则中止（可能修改槽或有副作用顺序问题）。
                if Self::contains_potential_clobber_call(s) {
                    return None;
                }

                if let SemanticStatementKind::Assign { target, .. } = &s.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    overwritten_locals.insert(*id);
                }
                i -= 1;
            }

            let block_preds = preds.get(&current_block_id)?;
            if block_preds.len() != 1 || !visited.insert(block_preds[0]) {
                return None;
            }
            current_block_id = block_preds[0];
            start_idx = blocks.get(&current_block_id)?.statements.len() as i64 - 1;
        }
        None
    }

    /// 面向 9–16 字节托管值类型（`Vector3Int`、`Vector3`、`Quaternion`、`Color`、`Nullable<long>`）的
    /// FGS 栈槽双字覆盖写采集（C# 670–827）：回溯一对 8B 写或一条 16B `store.compound`。
    #[allow(clippy::too_many_arguments)]
    fn try_find_preceding_two_word_slot_stores(
        blocks: &IndexMap<i32, SemanticBlock>,
        preds: &IndexMap<i32, Vec<i32>>,
        call_block_id: i32,
        call_stmt_index: usize,
        root: &SemanticExpression,
        arg_off: i64,
        expected_size: i32,
        definitions: &Definitions,
    ) -> Option<(
        i32,
        usize,
        SemanticExpression,
        i32,
        i32,
        usize,
        SemanticExpression,
        i32,
    )> {
        let end_off = arg_off + i64::from(expected_size);
        let high_need = expected_size - 8;
        let mut current_block_id = call_block_id;
        let mut start_idx: i64 = call_stmt_index as i64 - 1;
        let mut visited: HashSet<i32> = HashSet::new();
        let mut overwritten_locals: HashSet<i32> = HashSet::new();
        let mut low: Option<(i32, usize, SemanticExpression, i32)> = None;
        let mut high: Option<(i32, usize, SemanticExpression, i32)> = None;

        for _hops in 0..4 {
            let block = blocks.get(&current_block_id)?;
            let block_defs_at = Self::block_defs_snapshots(block, start_idx);

            let mut i = start_idx;
            while i >= 0 {
                let s = &block.statements[i as usize];
                if let SemanticStatementKind::StoreIntrinsic {
                    name, arguments, ..
                } = &s.kind
                {
                    // 优先支持单条 16B store.compound(lo, hi, base, off)
                    if name.as_ref() == "store.compound"
                        && (arguments.len() == 3 || arguments.len() == 4)
                        && let Some((c_root, c_off, c_lo, c_hi)) =
                            Self::try_compound_pair_store_range(
                                s,
                                definitions,
                                &block_defs_at[i as usize],
                            )
                    {
                        if FrameAddresses::same_root(&c_root, root)
                            && Self::ranges_overlap(c_off, c_off + 16, arg_off, end_off)
                        {
                            if c_off != arg_off
                                || Self::references_any_local(&c_lo, &overwritten_locals)
                                || Self::references_any_local(&c_hi, &overwritten_locals)
                            {
                                return None;
                            }
                            if low.is_none() {
                                low = Some((current_block_id, i as usize, c_lo, 8));
                            }
                            if high.is_none() {
                                high = Some((current_block_id, i as usize, c_hi, 8));
                            }
                            let low = low.take().expect("just set");
                            let high = high.take().expect("just set");
                            return Some((
                                low.0, low.1, low.2, low.3, high.0, high.1, high.2, high.3,
                            ));
                        }
                        i -= 1;
                        continue;
                    }

                    let (s_root, s_off, s_width, s_val) = Self::try_store_frame_range(
                        s,
                        definitions,
                        Some(&block_defs_at[i as usize]),
                    )?;
                    if FrameAddresses::same_root(&s_root, root)
                        && Self::ranges_overlap(s_off, s_off + i64::from(s_width), arg_off, end_off)
                    {
                        if s_val.is_none()
                            || Self::references_any_local(
                                s_val.as_ref().expect("checked above"),
                                &overwritten_locals,
                            )
                        {
                            return None;
                        }
                        let s_val = s_val.expect("checked above");
                        if s_off == arg_off && s_width == 8 && low.is_none() {
                            low = Some((current_block_id, i as usize, s_val, s_width));
                        } else if s_off == arg_off + 8 && s_width >= high_need && high.is_none() {
                            high = Some((current_block_id, i as usize, s_val, s_width));
                        } else if !(s_off == arg_off && low.is_some())
                            && !(s_off == arg_off + 8 && high.is_some())
                        {
                            // 部分/交错重叠写，保守中止
                            return None;
                        }
                        if low.is_some() && high.is_some() {
                            let low = low.take().expect("just set");
                            let high = high.take().expect("just set");
                            return Some((
                                low.0, low.1, low.2, low.3, high.0, high.1, high.2, high.3,
                            ));
                        }
                    }
                    i -= 1;
                    continue;
                }

                if matches!(
                    s.kind,
                    SemanticStatementKind::MemoryFence { .. } | SemanticStatementKind::Throw { .. }
                ) || Self::contains_potential_clobber_call(s)
                {
                    return None;
                }

                if let SemanticStatementKind::Assign { target, .. } = &s.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    overwritten_locals.insert(*id);
                }
                i -= 1;
            }

            let block_preds = preds.get(&current_block_id)?;
            if block_preds.len() != 1 || !visited.insert(block_preds[0]) {
                return None;
            }
            current_block_id = block_preds[0];
            start_idx = blocks.get(&current_block_id)?.statements.len() as i64 - 1;
        }
        None
    }

    /// 预建当前块内每个语句之前的 blockDefs 快照（仅需到 start_idx）。
    fn block_defs_snapshots(block: &SemanticBlock, start_idx: i64) -> Vec<Definitions> {
        let count = (start_idx + 1).max(0) as usize;
        let mut snapshots: Vec<Definitions> = Vec::with_capacity(count);
        let mut running: Definitions = IndexMap::new();
        for k in 0..count {
            snapshots.push(running.clone());
            if k < block.statements.len() {
                Self::update_block_defs(&mut running, &block.statements[k]);
            }
        }
        snapshots
    }

    /// C# `TryCompoundPairStoreRange`（829–863）。
    fn try_compound_pair_store_range(
        store: &SemanticStatement,
        definitions: &Definitions,
        block_defs: &Definitions,
    ) -> Option<(
        SemanticExpression,
        i64,
        SemanticExpression,
        SemanticExpression,
    )> {
        let SemanticStatementKind::StoreIntrinsic {
            arguments,
            value_count,
            ..
        } = &store.kind
        else {
            return None;
        };
        if *value_count != 2 && arguments.len() != 4 {
            return None;
        }
        if arguments.len() < 2 {
            return None;
        }
        let lo = arguments[0].clone();
        let hi = arguments[1].clone();
        if arguments.len() == 3 {
            let (root, offset) =
                Self::try_flatten_frame_slot(&arguments[2], definitions, Some(block_defs))?;
            return Some((root, offset, lo, hi));
        }
        if arguments.len() == 4 {
            let disp = SemanticConstants::try_int64(&arguments[3])?;
            let (root, base_off) =
                Self::try_flatten_frame_slot(&arguments[2], definitions, Some(block_defs))?;
            return Some((root, base_off + disp, lo, hi));
        }
        None
    }

    /// C# `IsSlotDeadAfterCall`（865–983）。
    #[allow(clippy::too_many_arguments)]
    fn is_slot_dead_after_call(
        blocks: &IndexMap<i32, SemanticBlock>,
        call_block_id: i32,
        call_stmt_index: usize,
        root: &SemanticExpression,
        slot_off: i64,
        slot_size: i32,
        definitions: &Definitions,
    ) -> bool {
        let end_off = slot_off + i64::from(slot_size);
        let mut visited: HashSet<i32> = HashSet::new();
        let mut queue: VecDeque<(i32, usize)> = VecDeque::new();
        queue.push_back((call_block_id, call_stmt_index + 1));

        while let Some((bid, start_idx)) = queue.pop_front() {
            if start_idx == 0 && !visited.insert(bid) {
                continue;
            }
            let Some(block) = blocks.get(&bid) else {
                continue;
            };
            let mut block_defs: Definitions = IndexMap::new();
            for pre in 0..start_idx.min(block.statements.len()) {
                Self::update_block_defs(&mut block_defs, &block.statements[pre]);
            }

            let mut killed = false;
            for i in start_idx..block.statements.len() {
                let s = &block.statements[i];
                for node in SemanticExpressionWalk::all_statement(s) {
                    if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &node.kind
                        && name.starts_with("load.")
                        && let Some((l_root, l_off, l_width)) =
                            Self::try_load_frame_range(&node, definitions, Some(&block_defs))
                        && FrameAddresses::same_root(&l_root, root)
                        && Self::ranges_overlap(
                            l_off,
                            l_off + i64::from(l_width),
                            slot_off,
                            end_off,
                        )
                    {
                        return false;
                    }

                    if let SemanticExpressionKind::Call {
                        structure_return: sret,
                        arguments,
                        ..
                    } = &node.kind
                    {
                        for arg in arguments.iter() {
                            if let Some((a_root, a_off)) =
                                Self::try_flatten_frame_slot(arg, definitions, Some(&block_defs))
                                && FrameAddresses::same_root(&a_root, root)
                                && Self::ranges_overlap(a_off, a_off + 8, slot_off, end_off)
                            {
                                return false;
                            }
                        }
                        if let Some(sret) = sret
                            && let Some((sr_root, sr_off)) =
                                Self::try_flatten_frame_slot(sret, definitions, Some(&block_defs))
                            && FrameAddresses::same_root(&sr_root, root)
                            && sr_off <= slot_off
                            && sr_off + 8 >= end_off
                        {
                            killed = true;
                        }
                    } else if let SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } = &node.kind
                        && name.starts_with("call.")
                    {
                        for arg in arguments.iter() {
                            if let Some((a_root, a_off)) =
                                Self::try_flatten_frame_slot(arg, definitions, Some(&block_defs))
                                && FrameAddresses::same_root(&a_root, root)
                                && Self::ranges_overlap(a_off, a_off + 8, slot_off, end_off)
                            {
                                return false;
                            }
                        }
                    }
                }

                if killed {
                    break;
                }

                if matches!(s.kind, SemanticStatementKind::StoreIntrinsic { .. })
                    && let Some((s_root, s_off, s_width, _)) =
                        Self::try_store_frame_range(s, definitions, Some(&block_defs))
                    && FrameAddresses::same_root(&s_root, root)
                    && s_off <= slot_off
                    && s_off + i64::from(s_width) >= end_off
                {
                    killed = true;
                    break;
                }

                Self::update_block_defs(&mut block_defs, s);
            }

            if killed {
                continue;
            }

            for succ in Self::successors_of(block, &block.statements) {
                if !visited.contains(&succ) {
                    queue.push_back((succ, 0));
                }
            }
        }

        true
    }

    /// C# `MaterializeValue`（985–1079）。
    fn materialize_value(
        stored_value: &SemanticExpression,
        _store_width: i32,
        param_type: &TypeConstraint,
        expected_size: i32,
        lookup: Option<&dyn IInstanceFieldLookup>,
        evidence: &EvidenceSet,
    ) -> Option<SemanticExpression> {
        match param_type {
            TypeConstraint::Integer { width, .. } => {
                if matches!(stored_value.kind, SemanticExpressionKind::Constant { .. })
                    && let Some(iv) = SemanticConstants::try_int64(stored_value)
                {
                    let v = if *width == 1 { i64::from(iv != 0) } else { iv };
                    return Some(SemanticExpression::constant(
                        ConstValue::I64(v),
                        param_type.clone(),
                        stored_value.evidence.clone(),
                    ));
                }
                Some(stored_value.clone())
            }
            TypeConstraint::Enum { .. } => Some(stored_value.clone()),
            TypeConstraint::Float { width: f_bits, .. } if *f_bits == 32 || *f_bits == 64 => {
                if let TypeConstraint::Float {
                    width: existing, ..
                } = &stored_value.ty
                    && existing == f_bits
                {
                    return Some(stored_value.clone());
                }
                if matches!(stored_value.kind, SemanticExpressionKind::Constant { .. })
                    && let Some(raw_bits) = SemanticConstants::try_int64(stored_value)
                {
                    if *f_bits == 32 {
                        let f = f32::from_bits(raw_bits as u32);
                        if !f.is_nan() {
                            return Some(SemanticExpression::constant(
                                ConstValue::F32(f),
                                param_type.clone(),
                                stored_value.evidence.clone(),
                            ));
                        }
                    } else {
                        let d = f64::from_bits(raw_bits as u64);
                        if !d.is_nan() {
                            return Some(SemanticExpression::constant(
                                ConstValue::F64(d),
                                param_type.clone(),
                                stored_value.evidence.clone(),
                            ));
                        }
                    }
                }
                let bit_converter = TypeKey::new("mscorlib.dll", "System", "BitConverter");
                let conv_name = if *f_bits == 64 {
                    "Int64BitsToDouble"
                } else {
                    "Int32BitsToSingle"
                };
                let int_param = TypeConstraint::Integer {
                    width: *f_bits,
                    signedness: Signedness::Signed,
                    evidence: evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                };
                let int_val = if matches!(&stored_value.ty, TypeConstraint::Integer { width: vw, .. } if *vw == *f_bits)
                {
                    stored_value.clone()
                } else {
                    SemanticExpression::new(
                        SemanticExpressionKind::Unary {
                            operator: Arc::from("truncate"),
                            operand: Arc::new(stored_value.clone()),
                        },
                        int_param.clone(),
                        evidence.clone(),
                    )
                };
                Some(SemanticExpression::new(
                    SemanticExpressionKind::Call {
                        method: Some(MethodKey::new(bit_converter, conv_name)),
                        display_name: Arc::from(conv_name),
                        receiver: None,
                        arguments: Arc::from([int_val]),
                        dispatch: CallDispatch::Direct,
                        parameter_types: Arc::from([int_param]),
                        structure_return: None,
                        inlined_accessor: InlinedAccessorKind::None,
                        inlined_field: None,
                        hidden_method_info: None,
                        runtime_method_stack_offset: None,
                        generic_arguments_proven: false,
                        instance_value_return: None,
                        usage_instance: None,
                        receiver_read: None,
                        limited_argument: None,
                        is_fully_shared_callee: false,
                        shared_generic_pointer_param_mask: 0,
                    },
                    param_type.clone(),
                    evidence.clone(),
                ))
            }
            TypeConstraint::ManagedValue { ty: vt, .. } => {
                if let TypeConstraint::ManagedValue { ty: st_key, .. } = &stored_value.ty
                    && TypeKey::same_definition(st_key, vt)
                {
                    return Some(stored_value.clone());
                }
                if (1..=8).contains(&expected_size)
                    && let Some(lookup) = lookup
                {
                    if matches!(stored_value.kind, SemanticExpressionKind::Constant { .. })
                        && SemanticConstants::try_int64(stored_value) == Some(0)
                    {
                        return Some(SemanticExpression::new(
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
                            param_type.clone(),
                            evidence.clone(),
                        ));
                    }
                    // NOTE(port)：C# 把同一 lookup 下行成 ITrivialConstructorLookup 传入；
                    // Rust  trait object 无法下行，落地面惯例传 None（同 stack_argument_binding 等三方言）。
                    return IntegerAggregateArgumentPacking::try_pack_single_register(
                        param_type,
                        expected_size,
                        stored_value,
                        lookup,
                        None,
                        evidence,
                    )
                    .map(|packed| (*packed).clone());
                }
                None
            }
            _ => None,
        }
    }

    /// C# `TryUnwrappableValueType`（1081–1117）。
    fn try_unwrappable_value_type(
        ty: &TypeConstraint,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
    ) -> Option<i32> {
        if SharedGenericUseFolding::may_hold_shared_argument(ty) {
            return None;
        }
        match ty {
            TypeConstraint::Integer { width: bits, .. } => {
                let size = (bits / 8).max(1);
                if matches!(size, 1 | 2 | 4 | 8) {
                    Some(size)
                } else {
                    None
                }
            }
            TypeConstraint::Float { width: bits, .. } => {
                let size = bits / 8;
                if matches!(size, 4 | 8) {
                    Some(size)
                } else {
                    None
                }
            }
            TypeConstraint::Enum { underlying, .. } => {
                // NOTE(port)：Rust Enum 恒带 underlying 盒；Unknown 视为 C# 无 Underlying 的 4B 枚举。
                if matches!(&**underlying, TypeConstraint::Unknown { .. }) {
                    Some(4)
                } else {
                    Self::try_unwrappable_value_type(underlying, lookup, context)
                }
            }
            TypeConstraint::ManagedValue { ty: vt, .. } => {
                if lookup.is_some_and(|l| l.is_value_type(vt, Some(context)) == Some(true))
                    && let Some(l) = lookup
                    && let Some(unboxed) = l.unboxed_instance_size(vt, Some(context))
                    && (1..=16).contains(&unboxed)
                {
                    Some(unboxed)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// C# `TryReturnSlotWidth`（1119–1162）。
    fn try_return_slot_width(
        ty: &TypeConstraint,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
    ) -> Option<i32> {
        if matches!(
            ty,
            TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
        ) || matches!(ty, TypeConstraint::ManagedValue { ty: vt, .. }
                if vt.namespace.as_ref() == "System" && vt.name.as_ref() == "Void")
            || SharedGenericUseFolding::is_erased_result(ty)
        {
            return None;
        }
        match ty {
            TypeConstraint::ManagedReference { .. }
            | TypeConstraint::NativePointer { .. }
            | TypeConstraint::ManagedByRef { .. } => Some(8),
            TypeConstraint::Integer { width: bits, .. } => {
                let width = (bits / 8).max(1);
                if matches!(width, 1 | 2 | 4 | 8) {
                    Some(width)
                } else {
                    None
                }
            }
            TypeConstraint::Float { width: bits, .. } => {
                let width = bits / 8;
                if matches!(width, 4 | 8) {
                    Some(width)
                } else {
                    None
                }
            }
            TypeConstraint::Enum { underlying, .. } => {
                if matches!(&**underlying, TypeConstraint::Unknown { .. }) {
                    Some(4)
                } else {
                    Self::try_return_slot_width(underlying, lookup, context)
                }
            }
            TypeConstraint::ManagedValue { ty: vt, .. } => {
                let unboxed = lookup.and_then(|l| l.unboxed_instance_size(vt, Some(context)))?;
                if (1..=8).contains(&unboxed) {
                    Some(unboxed)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// C# `IsScalarOrRefType`（1164）：Integer / Float / Enum / ManagedReference。
    pub fn is_scalar_or_ref_type(ty: &TypeConstraint) -> bool {
        matches!(
            ty,
            TypeConstraint::Integer { .. }
                | TypeConstraint::Float { .. }
                | TypeConstraint::Enum { .. }
                | TypeConstraint::ManagedReference { .. }
        )
    }

    /// C# `TryExtractCall`（1167）：语句顶层就是一个 Call 时返回它。
    pub fn try_extract_call(statement: &SemanticStatement) -> Option<Arc<SemanticExpression>> {
        match &statement.kind {
            SemanticStatementKind::Expression { value }
            | SemanticStatementKind::Assign { value, .. }
            | SemanticStatementKind::Return {
                value: Some(value), ..
            } => {
                if matches!(value.kind, SemanticExpressionKind::Call { .. }) {
                    Some(value.clone())
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// C# `TryExtractReturnBufferCall`（1186）：带 StructureReturn 的顶层 Call；
    /// 赋值目标是没人读的死局部时连同该局部一起返回。
    fn try_extract_return_buffer_call(
        statement: &SemanticStatement,
        read_locals: &HashSet<i32>,
    ) -> Option<(Arc<SemanticExpression>, Option<Arc<SemanticExpression>>)> {
        match &statement.kind {
            SemanticStatementKind::Expression { value }
                if matches!(
                    &value.kind,
                    SemanticExpressionKind::Call {
                        structure_return: Some(_),
                        ..
                    }
                ) =>
            {
                Some((value.clone(), None))
            }
            SemanticStatementKind::Assign { target, value }
                if matches!(
                    &value.kind,
                    SemanticExpressionKind::Call {
                        structure_return: Some(_),
                        ..
                    }
                ) && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if !read_locals.contains(id)) =>
            {
                Some((value.clone(), Some(target.clone())))
            }
            _ => None,
        }
    }

    /// C# `ReplaceCallInStatement`（1209）。
    fn replace_call_in_statement(
        statement: &SemanticStatement,
        updated: &Arc<SemanticExpression>,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Expression { .. } => SemanticStatement::new(
                SemanticStatementKind::Expression {
                    value: updated.clone(),
                },
                statement.evidence.clone(),
            ),
            SemanticStatementKind::Assign { target, .. } => SemanticStatement::new(
                SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: updated.clone(),
                },
                statement.evidence.clone(),
            ),
            SemanticStatementKind::Return { .. } => SemanticStatement::new(
                SemanticStatementKind::Return {
                    value: Some(updated.clone()),
                },
                statement.evidence.clone(),
            ),
            _ => statement.clone(),
        }
    }

    /// C# `TryFlattenFrameSlot`（1217）：摊成帧根 + 位移，且根必须是帧根。
    fn try_flatten_frame_slot(
        expression: &SemanticExpression,
        definitions: &Definitions,
        block_defs: Option<&Definitions>,
    ) -> Option<(SemanticExpression, i64)> {
        let (root, offset) =
            FrameAddresses::try_flatten(expression, definitions, block_defs, false);
        if Self::is_frame_root(&root) {
            Some((root, offset))
        } else {
            None
        }
    }

    /// C# `IsFrameRoot`（1232）。
    fn is_frame_root(root: &SemanticExpression) -> bool {
        match &root.kind {
            SemanticExpressionKind::Local { preferred_name, .. } => match preferred_name {
                Some(name) => {
                    name.as_ref() == "sp"
                        || name.as_ref() == "fp"
                        || name.as_ref() == "x29"
                        || name.starts_with("sp#")
                        || name.starts_with("fp#")
                }
                None => false,
            },
            SemanticExpressionKind::Unknown { reason, .. } => {
                reason.contains("sp#0") || reason.contains("x29#0")
            }
            _ => false,
        }
    }

    /// C# `TryStoreFrameRange`（1241）：返回 (root, offset, width, value?)。
    /// `store.compound` 形的值不单设（同 C#，value 为 None）。
    fn try_store_frame_range(
        store: &SemanticStatement,
        definitions: &Definitions,
        block_defs: Option<&Definitions>,
    ) -> Option<(SemanticExpression, i64, i32, Option<SemanticExpression>)> {
        let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &store.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "store.unknown" | "store.compound") || arguments.len() < 2 {
            return None;
        }

        let mut value: Option<SemanticExpression> = None;
        let addr_expr: SemanticExpression;
        let mut extra_offset: i64 = 0;
        let width: i32;
        if name.as_ref() == "store.unknown" {
            value = Some(arguments[0].clone());
            addr_expr = arguments[1].clone();
            if arguments.len() >= 3 {
                extra_offset = SemanticConstants::try_int64(&arguments[2])?;
            }
            width = if *access_width > 0 {
                *access_width
            } else {
                Self::infer_expression_width(value.as_ref().expect("just set"))
            };
        } else {
            // store.compound(v0, v1, base [, off])
            if arguments.len() < 3 {
                return None;
            }
            if arguments.len() >= 4
                && let Some(compound_off) = SemanticConstants::try_int64(&arguments[3])
            {
                addr_expr = arguments[2].clone();
                extra_offset = compound_off;
            } else if arguments.len() == 3 {
                addr_expr = arguments[2].clone();
            } else {
                return None;
            }
            width = if *access_width > 0 { *access_width } else { 16 };
        }

        let (root, base_off) = Self::try_flatten_frame_slot(&addr_expr, definitions, block_defs)?;
        let offset = base_off + extra_offset;
        if width > 0 {
            Some((root, offset, width, value))
        } else {
            None
        }
    }

    /// C# `TryLoadFrameRange`（1310）：返回 (root, offset, width)。
    fn try_load_frame_range(
        load: &SemanticExpression,
        definitions: &Definitions,
        block_defs: Option<&Definitions>,
    ) -> Option<(SemanticExpression, i64, i32)> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &load.kind
        else {
            return None;
        };
        if arguments.is_empty() {
            return None;
        }
        let mut extra: i64 = 0;
        if arguments.len() >= 2 {
            extra = SemanticConstants::try_int64(&arguments[1])?;
        }
        let (root, base_off) =
            Self::try_flatten_frame_slot(&arguments[0], definitions, block_defs)?;
        let offset = base_off + extra;
        let width = if *access_width > 0 {
            *access_width
        } else if name.as_ref() == "load.compound" {
            16
        } else {
            Self::infer_expression_width(load)
        };
        if width > 0 {
            Some((root, offset, width))
        } else {
            None
        }
    }

    /// C# `InferExpressionWidth`（1350）。
    fn infer_expression_width(expr: &SemanticExpression) -> i32 {
        match &expr.ty {
            TypeConstraint::Integer { width: b, .. } => (b / 8).max(1),
            TypeConstraint::Float { width: b, .. } => (b / 8).max(4),
            TypeConstraint::Enum { underlying, .. } => match &**underlying {
                TypeConstraint::Integer { width: eb, .. } => (eb / 8).max(1),
                _ => 4,
            },
            TypeConstraint::ManagedReference { .. }
            | TypeConstraint::NativePointer { .. }
            | TypeConstraint::ManagedByRef { .. } => 8,
            _ => 8,
        }
    }

    /// C# `RangesOverlap`（1364）。
    pub fn ranges_overlap(a_start: i64, a_end: i64, b_start: i64, b_end: i64) -> bool {
        a_start < b_end && b_start < a_end
    }

    /// C# `ContainsPotentialClobberCall`（1367）。NOTE(port)：C# 还查
    /// `RuntimeIntrinsic.Operation != MetadataInit`；Rust IR 无 `operation`
    /// 字段，只有 `call.` 名称前缀可用，精确等价需 IR TODO 落地后补。
    pub fn contains_potential_clobber_call(statement: &SemanticStatement) -> bool {
        SemanticExpressionWalk::all_statement(statement)
            .iter()
            .any(|node| {
                matches!(
                    node.kind,
                    SemanticExpressionKind::Call { .. }
                        | SemanticExpressionKind::NewObject { .. }
                        | SemanticExpressionKind::NewArray { .. }
                ) || matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.starts_with("call."))
            })
    }

    /// C# `ReferencesAnyLocal`（1387）。
    pub fn references_any_local(expression: &SemanticExpression, locals: &HashSet<i32>) -> bool {
        if locals.is_empty() {
            return false;
        }
        SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
            .iter()
            .any(|node| {
                matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if locals.contains(id))
            })
    }

    /// C# `UpdateBlockDefs`（1405）。
    pub fn update_block_defs(
        block_defs: &mut IndexMap<i32, Arc<SemanticExpression>>,
        statement: &SemanticStatement,
    ) {
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
        {
            block_defs.insert(*id, value.clone());
        }
    }

    /// C# `SuccessorsOf`（1413）：末语句的 Branch/ConditionalBranch + EH 后继。
    /// Rust 侧等价于 `SemanticReachability` 的块后继（statement_successors +
    /// exception_successors），此处保持显式实现以对齐 C# 读法（只看末语句）。
    pub fn successors_of(block: &SemanticBlock, statements: &[SemanticStatement]) -> Vec<i32> {
        let mut result = Vec::new();
        if let Some(last) = statements.last() {
            match &last.kind {
                SemanticStatementKind::Branch { target_block } => result.push(*target_block),
                SemanticStatementKind::ConditionalBranch {
                    true_block,
                    false_block,
                    ..
                } => {
                    result.push(*true_block);
                    result.push(*false_block);
                }
                _ => {}
            }
        }
        result.extend(block.exception_successors.iter().copied());
        result
    }

    /// C# `BuildPredecessors`（1435）。
    pub fn build_predecessors(method: &SemanticMethod) -> IndexMap<i32, Vec<i32>> {
        let mut preds: IndexMap<i32, Vec<i32>> = IndexMap::new();
        for block in &method.blocks {
            for succ in Self::successors_of(block, &block.statements) {
                let list = preds.entry(succ).or_default();
                if !list.contains(&block.id) {
                    list.push(block.id);
                }
            }
        }
        preds
    }

    /// 与 `SemanticReachability::successors` 对照（C# `SuccessorsOf` 的块级读法）。
    pub fn successors_via_reachability(block: &SemanticBlock) -> Vec<i32> {
        SemanticReachability::successors(block)
    }

    /// C# `CollectReadLocals`（1457）：被读取的局部集合（写入目标不计）。
    pub fn collect_read_locals(method: &SemanticMethod) -> HashSet<i32> {
        let mut reads: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let roots: Vec<Arc<SemanticExpression>> = match &statement.kind {
                    SemanticStatementKind::Assign { target, value }
                        if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                    {
                        vec![value.clone()]
                    }
                    _ => SemanticExpressionWalk::roots(statement),
                };
                for root in &roots {
                    for node in SemanticExpressionWalk::all(Some(root)) {
                        if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                            reads.insert(*id);
                        }
                    }
                }
            }
        }
        reads
    }

    /// C# `NextLocalId`（1483）：最大局部 id + 1。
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

    /// C# `GetMutableStatements`（1503）。
    fn get_mutable_statements<'a>(
        block_map: &'a mut IndexMap<i32, Vec<SemanticStatement>>,
        block: &SemanticBlock,
    ) -> &'a mut Vec<SemanticStatement> {
        block_map
            .entry(block.id)
            .or_insert_with(|| block.statements.to_vec())
    }

    /// C# `ApplyBlockEdits`（1516）。
    fn apply_block_edits(
        method: SemanticMethod,
        block_map: &IndexMap<i32, Vec<SemanticStatement>>,
    ) -> SemanticMethod {
        if block_map.is_empty() {
            return method;
        }
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            if let Some(list) = block_map.get(&block.id) {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        Arc::from(list.clone()),
                        block.exception_successors.clone(),
                    ),
                );
            }
        }
        SemanticReachability::keep_reachable(&method, &rewritten)
    }

    fn call_structure_return(call: &SemanticExpression) -> Option<Arc<SemanticExpression>> {
        match &call.kind {
            SemanticExpressionKind::Call {
                structure_return, ..
            } => structure_return.clone(),
            _ => None,
        }
    }

    fn call_is_fully_shared(call: &SemanticExpression) -> bool {
        matches!(
            &call.kind,
            SemanticExpressionKind::Call {
                is_fully_shared_callee: true,
                ..
            }
        )
    }

    /// 以新的实参列表与指针形参掩码重建 Call 节点（C# `call with { Arguments, SharedGenericPointerParamMask }`）。
    fn with_call_arguments_and_mask(
        call: &Arc<SemanticExpression>,
        arguments: Vec<SemanticExpression>,
        mask: u64,
    ) -> Arc<SemanticExpression> {
        match &call.kind {
            SemanticExpressionKind::Call {
                method,
                display_name,
                receiver,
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
                ..
            } => Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Call {
                    method: method.clone(),
                    display_name: display_name.clone(),
                    receiver: receiver.clone(),
                    arguments: Arc::from(arguments),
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
                    shared_generic_pointer_param_mask: mask,
                },
                call.ty.clone(),
                call.evidence.clone(),
            )),
            _ => call.clone(),
        }
    }

    /// 以新的 StructureReturn 重建 Call 节点（C# `call with { StructureReturn = null }`）。
    fn with_call_structure_return(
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
            } => Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Call {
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
                call.ty.clone(),
                call.evidence.clone(),
            )),
            _ => call.clone(),
        }
    }
}

/// Call 表达式的方法键（C# `call.Method`）。
trait CallMethodKey {
    fn method_key(&self) -> Option<MethodKey>;
}

impl CallMethodKey for SemanticExpression {
    fn method_key(&self) -> Option<MethodKey> {
        match &self.kind {
            SemanticExpressionKind::Call { method, .. } => method.clone(),
            _ => None,
        }
    }
}
