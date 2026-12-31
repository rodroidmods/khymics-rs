//! Port of `Khymics.Decompiler/Semantics/FrameAddressSlotFolding.cs` (1161 lines).
//!
//! NOTE(port): 全量移植完成——`Apply`（:33）、`ForwardCapturedArguments`（:270）、
//! `RemoveUnreadStores`（:556）、`Scan` / `FindEscapes` / `ResultBytes` /
//! `Extent` ×2 / `Lanes` / `ValueWidth` / `PairStride` /
//! `IsPairWithoutDisplacement` / `DropLane` / `TryLoad` / `RemainingReads` /
//! `FrameOffset`（签名同桩内既有 `frame_offset`，转调
//! `FramePointerAddressFolding::try_lost_stack_pointer`）/ `FrameRoot` /
//! `Address` / `Overlaps` / `Dominates`、内嵌 `EscapeFlow`
//! （`Harmless` / `Reaches` / `ReachableFrom` / `Returning`）、`ReadsOf` 与
//! `IsCapturedOnly`。无残余跨族缺口；`AccessPathFolding::with_blocks` 已在
//! 本 crate 落地（C# 的 `AccessPathFolding.WithBlocks`）。

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionRewrite, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::access_path_folding::AccessPathFolding;
use super::frame_byte_intervals::FrameByteIntervals;
use super::frame_pointer_address_folding::FramePointerAddressFolding;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_dominators::SemanticDominators;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;
use super::stack_argument_binding::StackArgumentBinding;

/// C# `record FrameAddressSlotFoldingResult(SemanticMethod Method, int Folded)`.
#[derive(Debug)]
pub struct FrameAddressSlotFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct FrameAddressSlotFolding;

/// C# 的 ObjectReach（:26）：体积不明的逃逸帧指针可能访问任意大小对象。
const OBJECT_REACH: i64 = i64::MAX;

/// C# 的 `Access`（:31）。
#[derive(Clone)]
struct Access {
    block: i32,
    index: i32,
    offset: i64,
    width: i64,
    lane: i32,
    value: Option<Arc<SemanticExpression>>,
}

impl FrameAddressSlotFolding {
    /// C# `Apply` (:33)。
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> FrameAddressSlotFoldingResult {
        let definitions = SemanticDefinitions::collect(&method);
        let mut writes: Vec<Access> = Vec::new();
        let mut escapes: Vec<(i64, i64)> = Vec::new();
        let mut escape_sites: Vec<(i32, i32)> = Vec::new();
        let context = method.method.declaring_type.clone();
        let mut no_returns: Option<Vec<(i64, i64)>> = None;
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                Self::scan(
                    block.id,
                    index as i32,
                    statement,
                    &definitions,
                    &mut writes,
                    &mut escapes,
                    lookup,
                    &context,
                    &mut no_returns,
                );
                while escape_sites.len() < escapes.len() {
                    escape_sites.push((block.id, index as i32));
                }
            }
        }

        if writes.is_empty() {
            return FrameAddressSlotFoldingResult { method, folded: 0 };
        }

        let flow = EscapeFlow::new(&method);

        // 候选：8 字节、写的是帧地址常量、盖到这格的写写的都是这个地址。
        let mut candidates: IndexMap<i64, (Vec<Access>, i64)> = IndexMap::new();
        for write in &writes {
            if candidates.contains_key(&write.offset) || write.width != 8 {
                continue;
            }
            let Some(value) = &write.value else {
                continue;
            };
            let Some(target) = Self::frame_offset(value, &definitions, 0) else {
                continue;
            };

            // 这格被写几次、每次写的都是同一个帧地址（一个方法里几段 foreach / using 的 FinallyHelper 先后摆在同一段栈上，
            // 捕获的又是同一格局部）：不管哪一次写到达，读出来的都是那个地址。别的写（别的值、别的宽度、只盖住一部分）才算改写。
            let overlapping: Vec<Access> = writes
                .iter()
                .filter(|other| Self::overlaps(other.offset, other.width, write.offset, 8))
                .cloned()
                .collect();
            let overwritten: Vec<&Access> = overlapping
                .iter()
                .filter(|other| {
                    !(other.offset == write.offset
                        && other.width == 8
                        && other.value.as_deref().is_some_and(|stored| {
                            Self::frame_offset(stored, &definitions, 0) == Some(target)
                        }))
                })
                .collect();
            let reaching: Vec<i64> = escapes
                .iter()
                .zip(escape_sites.iter())
                .filter(|((escaped_offset, extent), _)| {
                    *escaped_offset <= write.offset
                        && write.offset < escaped_offset.saturating_add(*extent)
                })
                // 交出去的时候这格还没写（复用这段栈的 sret 结果），或者交出去以后再也回不到读这格的地方、也回不到方法出口（foreign 异常的清理路）：
                // 那次调用碰不到读这格时看到的值。不看先后的话，同一段栈先装过结构体的 FinallyHelper 永远收不掉。
                .filter(|(_, site)| {
                    !overlapping.iter().any(|same| {
                        flow.harmless(**site, same, &|| {
                            Self::reads_of(&method, write.offset, &definitions)
                        })
                    })
                })
                .map(|((escaped_offset, _), _)| *escaped_offset)
                .collect();
            if Self::trace_enabled() {
                eprintln!(
                    "[frameaddr] {} 格 {} 存 {}：写 {} 次，别的写 [{}] 逃逸 [{}]",
                    method.method,
                    write.offset,
                    target,
                    overlapping.len(),
                    overwritten
                        .iter()
                        .map(|other| format!("{}/{}", other.offset, other.width))
                        .collect::<Vec<_>>()
                        .join(","),
                    reaching
                        .iter()
                        .map(|offset| offset.to_string())
                        .collect::<Vec<_>>()
                        .join(",")
                );
            }

            if !overwritten.is_empty() || !reaching.is_empty() {
                continue;
            }

            candidates.insert(write.offset, (overlapping, target));
        }

        if candidates.is_empty() {
            return FrameAddressSlotFoldingResult { method, folded: 0 };
        }

        let dominators = SemanticDominators::with_exception_edges(&method);
        let Some((frame_root, frame_root_offset)) = Self::frame_root(&method) else {
            return FrameAddressSlotFoldingResult { method, folded: 0 };
        };

        // 成对读（`ldp x8, x9, [sp, #24]` 一次读回 lambda 对象里相邻的两格）：结果先落在一颗局部上，两格各经 load.compound_part 取。
        // 读发生在成对读那一句，支配关系按它的位置算。
        let mut pair_loads: HashMap<i32, (i32, i32, i64)> = HashMap::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                    continue;
                };
                let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &value.kind
                else {
                    continue;
                };
                if name.as_ref() != "load.compound"
                    || !(arguments.len() == 1 || arguments.len() == 2)
                    || !definitions.contains_key(id)
                {
                    continue;
                }
                let Some(pair_base) = Self::frame_offset(&arguments[0], &definitions, 0) else {
                    continue;
                };
                if arguments.len() == 1 {
                    pair_loads.insert(id.clone(), (block.id, index as i32, pair_base));
                } else if let Some(parsed) = SemanticConstants::try_int64(&arguments[1]) {
                    pair_loads.insert(id.clone(), (block.id, index as i32, pair_base + parsed));
                }
            }
        }

        let folded = Cell::new(0i32);
        let still_read: RefCell<HashSet<i64>> = RefCell::new(HashSet::new());
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            let mut changed = false;
            for (index, statement) in block.statements.iter().enumerate() {
                let index_i32 = index as i32;
                let replaced = SemanticExpressionMap::map_statement(statement, &|expression| {
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } = &expression.kind
                        && name.as_ref() == "load.compound_part"
                        && arguments.len() == 2
                        && let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
                        && let Some(&(pair_block, pair_index, pair_offset)) = pair_loads.get(id)
                        && let Some(lane) = SemanticConstants::try_int64(&arguments[1])
                        && (lane == 0 || lane == 1)
                        && let Some((half_writes, half_target)) =
                            candidates.get(&(pair_offset + lane * 8))
                    {
                        if !half_writes.iter().any(|write| {
                            Self::dominates(write, pair_block, pair_index, &dominators)
                        }) {
                            still_read.borrow_mut().insert(pair_offset + lane * 8);
                            return expression;
                        }

                        folded.set(folded.get() + 1);
                        return Self::address(
                            &frame_root,
                            frame_root_offset,
                            *half_target,
                            &expression,
                        );
                    }

                    let Some((offset, width)) = Self::try_load(&expression, &definitions) else {
                        return expression;
                    };
                    let Some((candidate_writes, candidate_target)) = candidates.get(&offset) else {
                        return expression;
                    };

                    if !(width == 0 || width == 8)
                        || !candidate_writes
                            .iter()
                            .any(|write| Self::dominates(write, block.id, index_i32, &dominators))
                    {
                        still_read.borrow_mut().insert(offset);
                        return expression;
                    }

                    folded.set(folded.get() + 1);
                    Self::address(
                        &frame_root,
                        frame_root_offset,
                        *candidate_target,
                        &expression,
                    )
                });
                if replaced != *statement {
                    statements[index] = replaced;
                    changed = true;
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

        if folded.get() == 0 {
            return FrameAddressSlotFoldingResult { method, folded: 0 };
        }

        // 没人再读的格子：那次写去掉（成对写换成只写另一半，单写整句删）。下标从后往前删，前面的下标不受影响。
        let mut dropped: IndexMap<i32, BTreeMap<i32, Option<SemanticStatement>>> = IndexMap::new();
        for (offset, (candidate_writes, _)) in &candidates {
            if still_read.borrow().contains(offset)
                || Self::remaining_reads(
                    &rewritten,
                    &method,
                    *offset,
                    &definitions,
                    &flow,
                    candidate_writes,
                )
            {
                continue;
            }

            for write in candidate_writes {
                let block_statement = rewritten
                    .get(&write.block)
                    .cloned()
                    .or_else(|| {
                        method
                            .blocks
                            .iter()
                            .find(|item| item.id == write.block)
                            .cloned()
                    })
                    .and_then(|found| found.statements.get(write.index as usize).cloned());
                let Some(store_statement) = block_statement else {
                    continue;
                };
                let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &store_statement.kind
                else {
                    continue;
                };
                let arguments_len = arguments.len();

                let edits = dropped.entry(write.block).or_default();
                if arguments_len == 3
                    && Self::is_pair_without_displacement(&store_statement, &definitions).is_none()
                {
                    edits.insert(write.index, None);
                } else if !edits.contains_key(&write.index)
                    && let Some(kept) = Self::drop_lane(&store_statement, write.lane)
                {
                    edits.insert(write.index, Some(kept));
                } else if edits.contains_key(&write.index) {
                    // 成对写两半都没人读：第二半到这里时整句删掉。
                    edits.insert(write.index, None);
                }
            }
        }

        for (block_id, edits) in &dropped {
            let block = rewritten
                .get(block_id)
                .cloned()
                .or_else(|| {
                    method
                        .blocks
                        .iter()
                        .find(|item| item.id == *block_id)
                        .cloned()
                })
                .expect("recorded block exists");
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            for (index, replacement) in edits.iter().rev() {
                if let Some(replacement) = replacement {
                    statements[*index as usize] = replacement.clone();
                } else {
                    statements.remove(*index as usize);
                }
            }

            rewritten.insert(
                *block_id,
                SemanticBlock::with_exception_successors(
                    block.id,
                    Arc::from(statements),
                    block.exception_successors.clone(),
                ),
            );
        }

        let result = Self::build_result(
            &method,
            method
                .blocks
                .iter()
                .map(|block| {
                    rewritten
                        .get(&block.id)
                        .cloned()
                        .unwrap_or_else(|| block.clone())
                })
                .collect(),
        );

        FrameAddressSlotFoldingResult {
            method: result,
            folded: folded.get(),
        }
    }

    /// C# `Trace`（:29）：`IL2CPP_TRACE_FRAMEADDR=1` 时每个存帧地址的格子为什么收 / 不收。
    fn trace_enabled() -> bool {
        static VALUE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *VALUE.get_or_init(|| crate::cached_env!("IL2CPP_TRACE_FRAMEADDR") == Some("1"))
    }

    /// C# `ForwardCapturedArguments` (:270)。
    pub fn forward_captured_arguments(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> FrameAddressSlotFoldingResult {
        let Some(entry) = method
            .blocks
            .iter()
            .find(|block| block.id == method.entry_block_id)
        else {
            return FrameAddressSlotFoldingResult { method, folded: 0 };
        };
        let has_incoming_spill = entry.statements.iter().any(|statement| {
            let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind else {
                return false;
            };
            let take = arguments.len().saturating_sub(2);
            arguments[..take].iter().any(Self::is_incoming_argument)
        });
        if !has_incoming_spill {
            return FrameAddressSlotFoldingResult { method, folded: 0 };
        }

        let definitions = SemanticDefinitions::collect(&method);
        let mut writes: Vec<Access> = Vec::new();
        let mut escapes: Vec<(i64, i64)> = Vec::new();
        let context = method.method.declaring_type.clone();
        let mut no_returns: Option<Vec<(i64, i64)>> = None;
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                Self::scan(
                    block.id,
                    index as i32,
                    statement,
                    &definitions,
                    &mut writes,
                    &mut escapes,
                    lookup,
                    &context,
                    &mut no_returns,
                );
            }
        }

        let mut spills: HashMap<i64, Access> = HashMap::new();
        for spill in writes.iter().filter(|write| {
            write.block == entry.id
                && write.width == 8
                && write
                    .value
                    .as_deref()
                    .is_some_and(Self::is_incoming_argument)
        }) {
            if writes
                .iter()
                .filter(|other| Self::overlaps(other.offset, other.width, spill.offset, 8))
                .count()
                == 1
                && Self::is_captured_only(&method, spill.offset, &definitions)
            {
                spills.insert(spill.offset, spill.clone());
            }
        }

        if spills.is_empty() {
            return FrameAddressSlotFoldingResult { method, folded: 0 };
        }

        let mut pair_loads: HashMap<i32, i64> = HashMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                continue;
            };
            let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &value.kind
            else {
                continue;
            };
            if name.as_ref() != "load.compound"
                || !(arguments.len() == 1 || arguments.len() == 2)
                || !definitions.contains_key(id)
            {
                continue;
            }
            let Some(pair_base) = Self::frame_offset(&arguments[0], &definitions, 0) else {
                continue;
            };
            if arguments.len() == 1 {
                pair_loads.insert(*id, pair_base);
            } else if let Some(displacement) = SemanticConstants::try_int64(&arguments[1]) {
                pair_loads.insert(*id, pair_base + displacement);
            }
        }

        let folded = Cell::new(0i32);
        let mut rewritten_blocks: Vec<SemanticBlock> = Vec::with_capacity(method.blocks.len());
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            for (index, statement) in block.statements.iter().enumerate() {
                let position = index as i32;
                let block_id = block.id;
                let replaced = SemanticExpressionMap::map_statement(statement, &|expression| {
                    let mut spill: Option<&Access> = None;
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } = &expression.kind
                        && name.as_ref() == "load.compound_part"
                        && arguments.len() == 2
                        && let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
                        && let Some(&pair_offset) = pair_loads.get(id)
                        && let Some(lane) = SemanticConstants::try_int64(&arguments[1])
                        && (lane == 0 || lane == 1)
                    {
                        spill = spills.get(&(pair_offset + lane * 8));
                    } else if let Some((offset, width)) = Self::try_load(&expression, &definitions)
                        && (width == 0 || width == 8)
                    {
                        spill = spills.get(&offset);
                    }

                    let Some(spill) = spill else {
                        return expression;
                    };
                    if block_id == spill.block && position <= spill.index {
                        return expression;
                    }

                    folded.set(folded.get() + 1);
                    spill.value.clone().expect("spill value recorded")
                });
                if replaced != *statement {
                    statements[index] = replaced;
                }
            }

            rewritten_blocks.push(if SemanticStatement::slice_ptr_eq(&statements, &block.statements) {
                block.clone()
            } else {
                SemanticBlock::with_exception_successors(
                    block.id,
                    Arc::from(statements),
                    block.exception_successors.clone(),
                )
            });
        }

        if folded.get() == 0 {
            FrameAddressSlotFoldingResult { method, folded: 0 }
        } else {
            let folded_count = folded.get();
            FrameAddressSlotFoldingResult {
                method: AccessPathFolding::with_blocks(&method, rewritten_blocks),
                folded: folded_count,
            }
        }
    }

    /// C# `IsIncomingArgument` (:378)。
    fn is_incoming_argument(value: &SemanticExpression) -> bool {
        match &value.kind {
            SemanticExpressionKind::Parameter { index, .. } => *index == -1,
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } => name.as_ref() == "runtime.methodinfo" && arguments.is_empty(),
            _ => false,
        }
    }

    /// C# `IsCapturedOnly` (:385)。
    fn is_captured_only(
        method: &SemanticMethod,
        slot: i64,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let mut captured = false;
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind
                && arguments.len() >= 2
            {
                let value_count = FrameByteIntervals::value_operand_count(statement);
                if value_count >= arguments.len() as i32 {
                    return false;
                }

                let on_frame =
                    Self::frame_offset(&arguments[value_count as usize], definitions, 0).is_some();
                for value in &arguments[..value_count as usize] {
                    if Self::frame_offset(value, definitions, 0) == Some(slot) {
                        if !on_frame {
                            return false;
                        }

                        captured = true;
                    } else if Self::leaks(value, slot, definitions) {
                        return false;
                    }
                }

                continue;
            }

            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && Self::frame_offset(value, definitions, 0) == Some(slot)
            {
                if !definitions.contains_key(id) {
                    return false;
                }

                continue;
            }

            if SemanticExpressionWalk::roots(statement)
                .iter()
                .any(|root| Self::leaks(root, slot, definitions))
            {
                return false;
            }
        }

        captured
    }

    /// C# `IsCapturedOnly` 里的本地 `Leaks` (:387)。
    fn leaks(
        expression: &SemanticExpression,
        slot: i64,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        Self::frame_offset(expression, definitions, 0) == Some(slot)
            || !(matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "load.unknown" | "load.compound" | "load.compound_part")))
                && SemanticExpressionWalk::children(expression)
                    .iter()
                    .any(|child| Self::leaks(child, slot, definitions))
    }

    /// C# `ReadsOf` (:448)。
    fn reads_of(
        method: &SemanticMethod,
        slot: i64,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Vec<(i32, i32)> {
        let mut reads: Vec<(i32, i32)> = Vec::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                if SemanticExpressionWalk::all_statement(statement)
                    .iter()
                    .any(|node| {
                        Self::try_load(node, definitions).is_some_and(|(offset, _)| offset == slot)
                    })
                {
                    reads.push((block.id, index as i32));
                }
            }
        }

        reads
    }

    /// C# `RemoveUnreadStores` (:556)。
    pub fn remove_unread_stores(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> FrameAddressSlotFoldingResult {
        let definitions = SemanticDefinitions::collect(&method);
        let mut writes: Vec<Access> = Vec::new();
        let mut escapes: Vec<(i64, i64)> = Vec::new();
        let context = method.method.declaring_type.clone();
        let mut returns_opt: Option<Vec<(i64, i64)>> = Some(Vec::new());
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                Self::scan(
                    block.id,
                    index as i32,
                    statement,
                    &definitions,
                    &mut writes,
                    &mut escapes,
                    lookup,
                    &context,
                    &mut returns_opt,
                );
            }
        }
        let returns = returns_opt.unwrap_or_default();

        // 帧上的局部都收完了也可能剩这种写（`stp x30, xzr, [sp, #-16]!` 里 sret 槽的清零，基址就是入口 sp）。
        if writes.is_empty() && returns.is_empty() {
            return FrameAddressSlotFoldingResult { method, folded: 0 };
        }

        let mut reads: Vec<(i64, i64)> = Vec::new();
        // 出参区保护：可能被调方读到的栈传实参（NSAA）绝不可当未读死写删除。
        for (out_start, out_end) in
            StackArgumentBinding::outgoing_reads(&method, Some(&definitions))
        {
            if out_end > out_start {
                reads.push((out_start, out_end - out_start));
            }
        }

        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            for expression in SemanticExpressionWalk::all_statement(statement) {
                let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &expression.kind
                else {
                    continue;
                };
                if !name.starts_with("load.") {
                    continue;
                }

                let start: Option<i64> = match arguments.len() {
                    1 => Self::frame_offset(&arguments[0], &definitions, 0),
                    2 => SemanticConstants::try_int64(&arguments[1]).and_then(|displacement| {
                        Self::frame_offset(&arguments[0], &definitions, 0)
                            .map(|base| base + displacement)
                    }),
                    _ => None,
                };
                if let Some(at) = start {
                    reads.push((
                        at,
                        FrameByteIntervals::conservative_load_width(
                            &expression,
                            lookup,
                            Some(&context),
                        ) as i64,
                    ));
                } else if arguments.iter().any(|argument| {
                    SemanticExpressionWalk::all(Some(&Arc::new(argument.clone())))
                        .iter()
                        .any(|node| Self::frame_offset(node, &definitions, 0).is_some())
                }) {
                    // 读帧上说不清的位置：哪一格都可能被它读到。
                    return FrameAddressSlotFoldingResult { method, folded: 0 };
                }
            }
        }

        // 结果缓冲那几个字节没人读、地址也没另外交出去：这次调用的结果没人要，缓冲从调用上拿掉（完全共享体里经 invoker 调返回 bool 的
        // 方法、结果丢弃：留着它，`fp - 20` 这句地址和帧基址就一直有人引用，产物里多两句 `long num = 0 - 96; long num2 = num - 20;`）。
        // 还有人读的缓冲照旧挡着盖到它的写。
        let unread: HashSet<(i64, i64)> = returns
            .iter()
            .filter(|buffer| {
                !reads
                    .iter()
                    .any(|read| Self::overlaps(read.0, read.1, buffer.0, buffer.1))
                    && !escapes
                        .iter()
                        .any(|escaped| Self::overlaps(escaped.0, escaped.1, buffer.0, buffer.1))
            })
            .copied()
            .collect();
        escapes.extend(
            returns
                .iter()
                .filter(|buffer| !unread.contains(buffer))
                .copied(),
        );

        let mut dead: IndexMap<i32, BTreeMap<i32, Option<SemanticStatement>>> = IndexMap::new();
        let mut removed: i32 = 0;
        for write in &writes {
            if write.lane < 0
                || reads
                    .iter()
                    .any(|read| Self::overlaps(read.0, read.1, write.offset, write.width))
                || escapes
                    .iter()
                    .any(|escaped| Self::overlaps(escaped.0, escaped.1, write.offset, write.width))
            {
                continue;
            }

            let store_statement = method
                .blocks
                .iter()
                .find(|item| item.id == write.block)
                .and_then(|block| block.statements.get(write.index as usize).cloned());
            let Some(store_statement) = store_statement else {
                continue;
            };
            let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &store_statement.kind
            else {
                continue;
            };
            let arguments_len = arguments.len();

            let edits = dead.entry(write.block).or_default();
            if (arguments_len == 2 || arguments_len == 3)
                && Self::is_pair_without_displacement(&store_statement, &definitions).is_none()
            {
                edits.insert(write.index, None);
                removed += 1;
            } else if !edits.contains_key(&write.index)
                && let Some(kept) = Self::drop_lane(&store_statement, write.lane)
            {
                // 成对写两半都没人读：第二半到这里时整句删掉。
                edits.insert(write.index, Some(kept));
                removed += 1;
            } else if matches!(edits.get(&write.index), Some(Some(_))) {
                edits.insert(write.index, None);
            }
        }

        if removed == 0 && unread.is_empty() {
            return FrameAddressSlotFoldingResult { method, folded: 0 };
        }

        let mut result_blocks: Vec<SemanticBlock> = Vec::with_capacity(method.blocks.len());
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            if let Some(edits) = dead.get(&block.id) {
                for (index, replacement) in edits.iter().rev() {
                    if let Some(replacement) = replacement {
                        statements[*index as usize] = replacement.clone();
                    } else {
                        statements.remove(*index as usize);
                    }
                }
            }

            for index in 0..statements.len() {
                if unread.is_empty() {
                    break;
                }
                let rewritten = SemanticExpressionRewrite::statement(
                    &statements[index],
                    &|expression| {
                        if let SemanticExpressionKind::Call {
                            structure_return: Some(buffer),
                            ..
                        } = &expression.kind
                            && let Some(offset) = Self::frame_offset(buffer, &definitions, 0)
                            && let Some(bytes) =
                                Self::result_bytes(Some(&expression.ty), lookup, &context)
                            && unread.contains(&(offset, bytes))
                        {
                            let mut next = (*expression).clone();
                            if let SemanticExpressionKind::Call {
                                structure_return: slot,
                                ..
                            } = &mut next.kind
                            {
                                *slot = None;
                            }
                            Arc::new(next)
                        } else {
                            expression
                        }
                    },
                    false,
                );
                if !rewritten.ptr_eq(&statements[index]) {
                    statements[index] = rewritten;
                    removed += 1;
                }
            }

            result_blocks.push(if SemanticStatement::slice_ptr_eq(&statements, &block.statements) {
                block.clone()
            } else {
                SemanticBlock::with_exception_successors(
                    block.id,
                    Arc::from(statements),
                    block.exception_successors.clone(),
                )
            });
        }

        FrameAddressSlotFoldingResult {
            method: Self::build_result(&method, result_blocks),
            folded: removed,
        }
    }

    /// C# `Apply` / `RemoveUnreadStores` 末尾的手工组装（:247 / :662）。
    fn build_result(method: &SemanticMethod, blocks: Vec<SemanticBlock>) -> SemanticMethod {
        let mut result = SemanticMethod::new(
            method.method.clone(),
            method.is_static,
            method.return_type.clone(),
            method.parameters.clone(),
        );
        result.entry_block_id = method.entry_block_id;
        for block in blocks {
            result.add_block(block);
        }
        result.copy_metadata_from(method, true);
        result
    }

    /// C# `Scan` (:706)。
    fn scan(
        block: i32,
        index: i32,
        statement: &SemanticStatement,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        writes: &mut Vec<Access>,
        escapes: &mut Vec<(i64, i64)>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
        returns: &mut Option<Vec<(i64, i64)>>,
    ) {
        match &statement.kind {
            SemanticStatementKind::StoreIntrinsic {
                arguments,
                access_width,
                ..
            } => {
                let lanes = Self::lanes(statement, lookup, context);
                if arguments.len() >= 3
                    && let Some(displacement) =
                        SemanticConstants::try_int64(&arguments[arguments.len() - 1])
                    && let Some(base_offset) =
                        Self::frame_offset(&arguments[arguments.len() - 2], definitions, 0)
                {
                    for (lane, (start, width)) in lanes.iter().enumerate() {
                        writes.push(Access {
                            block,
                            index,
                            offset: base_offset + displacement + start,
                            width: *width,
                            lane: lane as i32,
                            value: Some(Arc::new(arguments[lane].clone())),
                        });
                    }

                    if lanes.is_empty() {
                        // 宽度说不清的帧写：按 16 字节记，挡住附近的候选。
                        writes.push(Access {
                            block,
                            index,
                            offset: base_offset + displacement,
                            width: 16,
                            lane: -1,
                            value: None,
                        });
                    }
                } else if let Some((pair_offset, pair_stride)) =
                    Self::is_pair_without_displacement(statement, definitions)
                {
                    // 成对写、地址整个在基址里（`add x21, sp, #144; stp x1, x0, [x21]`）：没有位移那一项。
                    writes.push(Access {
                        block,
                        index,
                        offset: pair_offset,
                        width: pair_stride,
                        lane: 0,
                        value: Some(Arc::new(arguments[0].clone())),
                    });
                    writes.push(Access {
                        block,
                        index,
                        offset: pair_offset + pair_stride,
                        width: pair_stride,
                        lane: 1,
                        value: Some(Arc::new(arguments[1].clone())),
                    });
                    Self::find_escapes(
                        &arguments[0],
                        definitions,
                        escapes,
                        lookup,
                        context,
                        OBJECT_REACH,
                        returns,
                    );
                    Self::find_escapes(
                        &arguments[1],
                        definitions,
                        escapes,
                        lookup,
                        context,
                        OBJECT_REACH,
                        returns,
                    );
                    return;
                } else if arguments.len() == 2
                    && let Some(whole_offset) = Self::frame_offset(&arguments[1], definitions, 0)
                {
                    // 没有位移的单写（`str q0, [sp]`）。
                    writes.push(Access {
                        block,
                        index,
                        offset: whole_offset,
                        width: if *access_width > 0 {
                            i64::from(*access_width)
                        } else {
                            16
                        },
                        lane: 0,
                        value: Some(Arc::new(arguments[0].clone())),
                    });
                    Self::find_escapes(
                        &arguments[0],
                        definitions,
                        escapes,
                        lookup,
                        context,
                        OBJECT_REACH,
                        returns,
                    );
                    return;
                } else if arguments.len() >= 2 {
                    // 地址说不清（帧地址加变量下标）：里面出现的帧地址都当逃逸，挡住它上方的候选。
                    Self::find_escapes(
                        &arguments[arguments.len() - 2],
                        definitions,
                        escapes,
                        lookup,
                        context,
                        OBJECT_REACH,
                        returns,
                    );
                }

                if arguments.len() >= 2 {
                    for value in &arguments[..arguments.len() - 2] {
                        Self::find_escapes(
                            value,
                            definitions,
                            escapes,
                            lookup,
                            context,
                            OBJECT_REACH,
                            returns,
                        );
                    }
                }
                return;
            }
            // throw 的操作数是托管堆上的异常对象：帧地址出现在这里只能是 IR 已经错了，不是地址交出去。
            SemanticStatementKind::Throw { value, .. }
                if Self::frame_offset(value, definitions, 0).is_some() =>
            {
                return;
            }
            SemanticStatementKind::Assign { target, value }
                if matches!(target.kind, SemanticExpressionKind::Local { .. })
                    && Self::frame_offset(value, definitions, 0).is_some() =>
            {
                // 单一定义的局部按定义式看它的每处用法；被赋过几次的局部追不到用处，当逃逸。
                let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                    unreachable!()
                };
                if !definitions.contains_key(id) {
                    escapes.push((
                        Self::frame_offset(value, definitions, 0).expect("guarded"),
                        OBJECT_REACH,
                    ));
                }

                return;
            }
            _ => {}
        }

        for root in SemanticExpressionWalk::roots(statement) {
            Self::find_escapes(
                &root,
                definitions,
                escapes,
                lookup,
                context,
                OBJECT_REACH,
                returns,
            );
        }
    }

    /// C# `FindEscapes` (:791)。
    fn find_escapes(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        escapes: &mut Vec<(i64, i64)>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
        extent: i64,
        returns: &mut Option<Vec<(i64, i64)>>,
    ) {
        if let Some(offset) = Self::frame_offset(expression, definitions, 0) {
            escapes.push((offset, extent));
            return;
        }

        match &expression.kind {
            // GC 写屏障只记一笔「这个地址刚被写过」，不经它读写、也不留着它。
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.starts_with("il2cpp.write_barrier") && arguments.len() == 2 => {
                if Self::frame_offset(&arguments[0], definitions, 0).is_none() {
                    Self::find_escapes(
                        &arguments[0],
                        definitions,
                        escapes,
                        lookup,
                        context,
                        OBJECT_REACH,
                        returns,
                    );
                }

                Self::find_escapes(
                    &arguments[1],
                    definitions,
                    escapes,
                    lookup,
                    context,
                    OBJECT_REACH,
                    returns,
                );
            }
            // 常量长度的 memcpy：只碰 [dst, dst+n) 与 [src, src+n)，指针不留下。
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "call.memcpy" | "call.memmove")
                && arguments.len() == 3
                && SemanticConstants::try_int64(&arguments[2]).is_some_and(|length| length > 0) =>
            {
                let length = SemanticConstants::try_int64(&arguments[2]).expect("guarded above");
                Self::find_escapes(
                    &arguments[0],
                    definitions,
                    escapes,
                    lookup,
                    context,
                    length,
                    returns,
                );
                Self::find_escapes(
                    &arguments[1],
                    definitions,
                    escapes,
                    lookup,
                    context,
                    length,
                    returns,
                );
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.starts_with("load.") && (arguments.len() == 1 || arguments.len() == 2) => {
                if Self::frame_offset(&arguments[0], definitions, 0).is_none() {
                    Self::find_escapes(
                        &arguments[0],
                        definitions,
                        escapes,
                        lookup,
                        context,
                        OBJECT_REACH,
                        returns,
                    );
                }
            }
            SemanticExpressionKind::Call {
                method,
                receiver,
                structure_return,
                arguments,
                parameter_types,
                ..
            } => {
                if let Some(receiver) = receiver {
                    let extent = Self::extent_key(
                        method.as_ref().map(|m| &m.declaring_type),
                        lookup,
                        context,
                    );
                    Self::find_escapes(
                        receiver,
                        definitions,
                        escapes,
                        lookup,
                        context,
                        extent,
                        returns,
                    );
                }

                if let Some(structure_return) = structure_return {
                    // 结果缓冲（sret、invoker 的 ret）：被调方只往里填结果，不读它、也不留着这个地址——是一次写，不是逃逸。
                    let mut recorded = false;
                    if returns.is_some()
                        && let Some(buffer) = Self::frame_offset(structure_return, definitions, 0)
                        && let Some(bytes) =
                            Self::result_bytes(Some(&expression.ty), lookup, context)
                    {
                        returns
                            .as_mut()
                            .expect("checked above")
                            .push((buffer, bytes));
                        recorded = true;
                    }
                    if !recorded {
                        let extent = Self::extent_type(Some(&expression.ty), lookup, context);
                        Self::find_escapes(
                            structure_return,
                            definitions,
                            escapes,
                            lookup,
                            context,
                            extent,
                            returns,
                        );
                    }
                }

                for (index, argument) in arguments.iter().enumerate() {
                    let parameter = if parameter_types.is_empty() || index >= parameter_types.len()
                    {
                        None
                    } else {
                        Some(&parameter_types[index])
                    };
                    let extent = Self::extent_type(parameter, lookup, context);
                    Self::find_escapes(
                        argument,
                        definitions,
                        escapes,
                        lookup,
                        context,
                        extent,
                        returns,
                    );
                }
            }
            _ => {
                for child in SemanticExpressionWalk::children(expression) {
                    Self::find_escapes(
                        &child,
                        definitions,
                        escapes,
                        lookup,
                        context,
                        OBJECT_REACH,
                        returns,
                    );
                }
            }
        }
    }

    /// C# `ResultBytes` (:869)。
    fn result_bytes(
        ty: Option<&TypeConstraint>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
    ) -> Option<i64> {
        match ty? {
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => {
                Some(8)
            }
            TypeConstraint::Integer { width, .. } if *width > 0 => {
                Some(i64::from((*width + 7) / 8))
            }
            TypeConstraint::Float { width, .. } if *width > 0 => Some(i64::from(*width / 8)),
            TypeConstraint::Enum { underlying, .. } => {
                Self::result_bytes(Some(underlying), lookup, context)
            }
            TypeConstraint::ManagedValue { ty: key, .. } => lookup
                .and_then(|l| l.unboxed_instance_size(key, Some(context)))
                .filter(|size| *size > 0)
                .map(i64::from),
            _ => None,
        }
    }

    /// C# `Extent(TypeConstraint)` (:880)。
    fn extent_type(
        ty: Option<&TypeConstraint>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
    ) -> i64 {
        match ty {
            Some(TypeConstraint::ManagedByRef {
                ty: Some(referent), ..
            }) => Self::extent_key(Some(referent), lookup, context),
            Some(TypeConstraint::ManagedValue { ty: value, .. }) => {
                Self::extent_key(Some(value), lookup, context)
            }
            _ => OBJECT_REACH,
        }
    }

    /// C# `Extent(TypeKey)` (:888)。
    fn extent_key(
        ty: Option<&TypeKey>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
    ) -> i64 {
        match ty {
            Some(key) => lookup
                .and_then(|l| l.unboxed_instance_size(key, Some(context)))
                .filter(|size| *size > 0)
                .map_or(OBJECT_REACH, i64::from),
            None => OBJECT_REACH,
        }
    }

    /// C# `Lanes` (:892)。
    fn lanes(
        store: &SemanticStatement,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
    ) -> Vec<(i64, i64)> {
        let SemanticStatementKind::StoreIntrinsic {
            arguments,
            access_width,
            ..
        } = &store.kind
        else {
            return Vec::new();
        };
        if arguments.len() < 2 {
            return Vec::new();
        }
        let values = arguments.len() - 2;
        if values == 1 {
            let width = if *access_width > 0 {
                i64::from(*access_width)
            } else {
                Self::value_width(&arguments[0], lookup, context)
            };
            if width > 0 {
                return vec![(0, width)];
            }
        }

        if values == 2
            && let Some(stride) = Self::pair_stride(store)
        {
            return vec![(0, stride), (stride, stride)];
        }

        Vec::new()
    }

    /// C# `ValueWidth` (:909)。
    fn value_width(
        value: &SemanticExpression,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
    ) -> i64 {
        if let SemanticExpressionKind::RuntimeIntrinsic { access_width, .. } = &value.kind
            && *access_width > 0
        {
            return i64::from(*access_width);
        }

        match &value.ty {
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => 8,
            TypeConstraint::Integer { width, .. } if *width > 0 => i64::from(*width / 8),
            TypeConstraint::Float { width, .. } if *width > 0 => i64::from(*width / 8),
            TypeConstraint::ManagedValue { ty: key, .. } => lookup
                .and_then(|l| l.unboxed_instance_size(key, Some(context)))
                .map_or(0, i64::from),
            _ => 0,
        }
    }

    /// C# `PairStride` (:923)。
    fn pair_stride(statement: &SemanticStatement) -> Option<i64> {
        for item in statement.evidence.items() {
            if item.rule_id.as_ref() == "abi.pair-stride"
                && let Ok(stride) = item.note.parse::<i64>()
                && matches!(stride, 4 | 8 | 16)
            {
                return Some(stride);
            }
        }

        None
    }

    /// C# `IsPairWithoutDisplacement` (:937)。
    fn is_pair_without_displacement(
        store: &SemanticStatement,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(i64, i64)> {
        let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &store.kind
        else {
            return None;
        };
        if name.as_ref() != "store.compound"
            || arguments.len() != 3
            || SemanticConstants::try_int64(&arguments[2]).is_some()
        {
            return None;
        }
        let start = Self::frame_offset(&arguments[2], definitions, 0)?;
        let step = Self::pair_stride(store)?;

        Some((start, step))
    }

    /// C# `DropLane` (:960)。
    fn drop_lane(store: &SemanticStatement, lane: i32) -> Option<SemanticStatement> {
        let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &store.kind
        else {
            return None;
        };
        let evidence = &store.evidence;
        // 没有位移项的成对写（见 IsPairWithoutDisplacement）：留下的那一半位移是 0 或一个步长。
        if name.as_ref() == "store.compound"
            && arguments.len() == 3
            && SemanticConstants::try_int64(&arguments[2]).is_none()
            && let Some(step) = Self::pair_stride(store)
            && (lane == 0 || lane == 1)
        {
            let kept_value = if lane == 0 {
                arguments[1].clone()
            } else {
                arguments[0].clone()
            };
            return Some(SemanticStatement {
                kind: SemanticStatementKind::StoreIntrinsic {
                    name: Arc::from("store.unknown"),
                    arguments: Arc::from(vec![
                        kept_value,
                        arguments[2].clone(),
                        SemanticExpression::constant(
                            ConstValue::I64(if lane == 0 { step } else { 0 }),
                            arguments[2].ty.clone(),
                            arguments[2].evidence.clone(),
                        ),
                    ]),
                    access_width: step as i32,
                    value_count: 0,
                    zero_from: 0,
                },
                evidence: evidence.clone(),
            });
        }

        if arguments.len() != 4 {
            return None;
        }
        let stride = Self::pair_stride(store)?;
        if !(lane == 0 || lane == 1) {
            return None;
        }
        let displacement = SemanticConstants::try_int64(&arguments[3])?;
        let kept_value = arguments[1 - lane as usize].clone();
        let kept_displacement = displacement + if lane == 0 { stride } else { 0 };
        Some(SemanticStatement {
            kind: SemanticStatementKind::StoreIntrinsic {
                name: Arc::from("store.unknown"),
                arguments: Arc::from(vec![
                    kept_value,
                    arguments[2].clone(),
                    SemanticExpression::constant(
                        ConstValue::I64(kept_displacement),
                        arguments[3].ty.clone(),
                        arguments[3].evidence.clone(),
                    ),
                ]),
                access_width: stride as i32,
                value_count: 0,
                zero_from: 0,
            },
            evidence: evidence.clone(),
        })
    }

    /// C# `TryLoad` (:999)。
    fn try_load(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(i64, i32)> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() != "load.unknown" {
            return None;
        }

        match arguments.len() {
            1 => Self::frame_offset(&arguments[0], definitions, 0)
                .map(|direct| (direct, *access_width)),
            2 => {
                let displacement = SemanticConstants::try_int64(&arguments[1])?;
                Self::frame_offset(&arguments[0], definitions, 0)
                    .map(|base_offset| (base_offset + displacement, *access_width))
            }
            _ => None,
        }
    }

    /// C# `RemainingReads` (:1023)。
    fn remaining_reads(
        rewritten: &IndexMap<i32, SemanticBlock>,
        method: &SemanticMethod,
        offset: i64,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        flow: &EscapeFlow,
        writes: &[Access],
    ) -> bool {
        for block in &method.blocks {
            let current = rewritten.get(&block.id).unwrap_or(block);
            for (index, statement) in current.statements.iter().enumerate() {
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    let SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } = &expression.kind
                    else {
                        continue;
                    };
                    if !name.starts_with("load.") || !(arguments.len() == 1 || arguments.len() == 2)
                    {
                        continue;
                    }

                    let start: Option<i64> = if arguments.len() == 2
                        && let Some(displacement) = SemanticConstants::try_int64(&arguments[1])
                    {
                        Self::frame_offset(&arguments[0], definitions, 0)
                            .map(|base| base + displacement)
                    } else {
                        Self::frame_offset(&arguments[0], definitions, 0)
                    };
                    let width =
                        FrameByteIntervals::conservative_load_width(&expression, None, None) as i64;
                    // 这次写到不了的读（复用这段栈的上一颗值，读在写之前）不是读这次写的。
                    if start.is_some()
                        && !writes.iter().any(|write| {
                            flow.reaches((write.block, write.index), (block.id, index as i32))
                        })
                    {
                        continue;
                    }

                    let hit = match start {
                        Some(at) => Self::overlaps(at, width, offset, 8),
                        None => {
                            let first = Arc::new(arguments[0].clone());
                            SemanticExpressionWalk::all(Some(&first))
                                .iter()
                                .any(|node| Self::frame_offset(node, definitions, 0).is_some())
                        }
                    };
                    if hit {
                        // 读到这格，或读的是帧上说不清的位置：那次写得留着。
                        return true;
                    }
                }
            }
        }

        false
    }

    /// 相对入口 sp 的帧位移：入口 sp（live-in）加减常量，或定义成那样的局部。
    pub fn frame_offset(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        depth: i32,
    ) -> Option<i64> {
        if depth > 8 {
            return None;
        }

        if let Some(lost) = FramePointerAddressFolding::try_lost_stack_pointer(expression) {
            return Some(lost);
        }

        match &expression.kind {
            SemanticExpressionKind::Unknown { reason, .. }
                if Self::is_stack_pointer_live_in(reason) =>
            {
                Some(0)
            }
            SemanticExpressionKind::Local { id, .. } => definitions
                .get(id)
                .and_then(|defined| Self::frame_offset(defined, definitions, depth + 1)),
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "+" => {
                if let Some(left_value) = SemanticConstants::try_int64(left) {
                    Self::frame_offset(right, definitions, depth + 1).map(|base| base + left_value)
                } else if let Some(right_value) = SemanticConstants::try_int64(right) {
                    Self::frame_offset(left, definitions, depth + 1).map(|base| base + right_value)
                } else {
                    None
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "-" => {
                let right_value = SemanticConstants::try_int64(right)?;
                Self::frame_offset(left, definitions, depth + 1).map(|base| base - right_value)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "arm64.store_writeback" | "arm64.address_writeback"
            ) && arguments.len() == 2 =>
            {
                let step = SemanticConstants::try_int64(&arguments[1])?;
                Self::frame_offset(&arguments[0], definitions, depth + 1).map(|base| base + step)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ptr.add" | "arm64.add") && arguments.len() == 2 => {
                if let Some(add_b) = SemanticConstants::try_int64(&arguments[1]) {
                    Self::frame_offset(&arguments[0], definitions, depth + 1)
                        .map(|base| base + add_b)
                } else if let Some(add_a) = SemanticConstants::try_int64(&arguments[0]) {
                    Self::frame_offset(&arguments[1], definitions, depth + 1)
                        .map(|base| base + add_a)
                } else {
                    None
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "arm64.sub" && arguments.len() == 2 => {
                let sub = SemanticConstants::try_int64(&arguments[1])?;
                Self::frame_offset(&arguments[0], definitions, depth + 1).map(|base| base - sub)
            }
            _ => None,
        }
    }

    fn is_stack_pointer_live_in(reason: &str) -> bool {
        const LIVE_IN_PREFIX: &str = "未绑定的 SSA live-in ";
        let Some(rest) = reason.strip_prefix(LIVE_IN_PREFIX) else {
            return false;
        };
        let register = match rest.find('#') {
            Some(hash) => &rest[..hash],
            None => rest,
        };
        register == "sp"
    }

    /// C# `FrameRoot` (:1116)。
    fn frame_root(method: &SemanticMethod) -> Option<(Arc<SemanticExpression>, i64)> {
        let definitions = SemanticDefinitions::collect(method);
        let mut best: Option<(Arc<SemanticExpression>, i64)> = None;
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let SemanticStatementKind::Assign { target, .. } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                continue;
            };
            if !definitions.contains_key(id) {
                continue;
            }
            let Some(offset) = Self::frame_offset(target, &definitions, 0) else {
                continue;
            };
            if best
                .as_ref()
                .is_none_or(|(_, best_offset)| offset < *best_offset)
            {
                best = Some((target.clone(), offset));
            }
        }

        best
    }

    /// C# `Address` (:1135)。帧地址写成 `root + (target - root 位移)`，类型沿用原来那次读的结果类型。
    fn address(
        frame_root: &Arc<SemanticExpression>,
        frame_offset_value: i64,
        target: i64,
        load: &SemanticExpression,
    ) -> Arc<SemanticExpression> {
        let delta = target - frame_offset_value;
        if delta == 0 {
            frame_root.clone()
        } else {
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from("+"),
                    left: Arc::new(SemanticExpression::constant(
                        ConstValue::I64(delta),
                        frame_root.ty.clone(),
                        load.evidence.clone(),
                    )),
                    right: frame_root.clone(),
                },
                ty: frame_root.ty.clone(),
                evidence: load.evidence.clone(),
            })
        }
    }

    /// C# `Overlaps` (:1148)。
    fn overlaps(start: i64, width: i64, other_start: i64, other_width: i64) -> bool {
        let end = if width == i64::MAX || (width > 0 && start > i64::MAX - width) {
            i64::MAX
        } else {
            start + width
        };
        let other_end = if other_width == i64::MAX
            || (other_width > 0 && other_start > i64::MAX - other_width)
        {
            i64::MAX
        } else {
            other_start + other_width
        };
        start < other_end && other_start < end
    }

    /// C# `Dominates` (:1155)。
    fn dominates(
        write: &Access,
        block: i32,
        index: i32,
        dominators: &IndexMap<i32, IndexSet<i32>>,
    ) -> bool {
        if write.block == block {
            write.index < index
        } else {
            dominators
                .get(&block)
                .is_some_and(|owners| owners.contains(&write.block))
        }
    }
}

/// C# 内嵌 `EscapeFlow` (:469)：块图上的先后——哪次逃逸碰不到某一格的写和读。
struct EscapeFlow {
    blocks: HashMap<i32, SemanticBlock>,
    reachable: RefCell<HashMap<i32, HashSet<i32>>>,
    returning: HashSet<i32>,
}

impl EscapeFlow {
    fn new(method: &SemanticMethod) -> Self {
        Self {
            blocks: method
                .blocks
                .iter()
                .map(|block| (block.id, block.clone()))
                .collect(),
            reachable: RefCell::new(HashMap::new()),
            returning: Self::returning_blocks(method),
        }
    }

    /// C# `Harmless` (:474)。
    fn harmless(
        &self,
        escape: (i32, i32),
        write: &Access,
        reads: &dyn Fn() -> Vec<(i32, i32)>,
    ) -> bool {
        if !self.reaches((write.block, write.index), escape) {
            return true;
        }

        !self.returning.contains(&escape.0)
            && !reads().iter().any(|read| self.reaches(escape, *read))
    }

    /// C# `Reaches` (:488)。
    fn reaches(&self, from: (i32, i32), to: (i32, i32)) -> bool {
        from.0 == to.0 && from.1 < to.1 || self.reachable_from(from.0).contains(&to.0)
    }

    /// C# `ReachableFrom` (:493)：从这块的后继出发走得到的块（走回自己才算自己）。
    fn reachable_from(&self, start: i32) -> HashSet<i32> {
        if let Some(known) = self.reachable.borrow().get(&start) {
            return known.clone();
        }

        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: Vec<i32> = self
            .blocks
            .get(&start)
            .map_or_else(Vec::new, SemanticReachability::successors);
        while let Some(id) = pending.pop() {
            if seen.insert(id)
                && let Some(block) = self.blocks.get(&id)
            {
                pending.extend(SemanticReachability::successors(block));
            }
        }

        self.reachable.borrow_mut().insert(start, seen.clone());
        seen
    }

    /// C# `Returning` (:517)：走得到 `return` 的块。
    fn returning_blocks(method: &SemanticMethod) -> HashSet<i32> {
        let mut predecessors: HashMap<i32, Vec<i32>> = HashMap::new();
        let mut returning: HashSet<i32> = HashSet::new();
        let mut pending: Vec<i32> = Vec::new();
        for block in &method.blocks {
            for next in SemanticReachability::successors(block) {
                predecessors.entry(next).or_default().push(block.id);
            }

            if matches!(
                block.statements.last().map(|statement| &statement.kind),
                Some(SemanticStatementKind::Return { .. })
            ) && returning.insert(block.id)
            {
                pending.push(block.id);
            }
        }

        while let Some(id) = pending.pop() {
            if let Some(previous) = predecessors.get(&id) {
                for &prev in previous {
                    if returning.insert(prev) {
                        pending.push(prev);
                    }
                }
            }
        }

        returning
    }
}
