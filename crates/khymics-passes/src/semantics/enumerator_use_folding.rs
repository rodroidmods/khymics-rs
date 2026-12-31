//! Port of `Khymics.Decompiler/Semantics/EnumeratorUseFolding.cs`.
//!
//! 把 foreach 降成的两段协议接回用户写法。
//!
//! `GetEnumerator()` 的返回值常被 store 进状态机，随后又被前向代入收成
//! `GetEnumerator().MoveNext()`。真分支里的 `load.unknown(d__, off)`
//! 才是 `Current`。先把枚举器剥回局部，再接 Current。对不上就原样保留。
//!
//! NOTE(port): `FramePointerAddressFolding` 已移植，直接引用；
//! `WellKnownBclMembers` 在 khymics-core。Trace 无。

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, ConstValue, ManagedArrayType, SemanticAbi, SemanticBlock, SemanticExpression,
    SemanticExpressionKind, SemanticExpressionMap, SemanticExpressionRewrite,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness,
    TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey, WellKnownBclMembers};

use super::compiler_generated_names::CompilerGeneratedNames;
use super::display_class_lambda_folding::DisplayClassLambdaFolding;
use super::frame_pointer_address_folding::FramePointerAddressFolding;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_dominators::SemanticDominators;
use super::semantic_resolvers::IInstanceFieldLookup;
use super::straight_line_merge::{keep_reachable, statement_successors};

#[derive(Clone, Debug)]
pub struct EnumeratorUseFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

type Definitions = IndexMap<i32, Arc<SemanticExpression>>;

/// AAPCS64 `stp Xt1, Xt2, [fp, #imm]` 第二路在 `imm+8`。
const ARM64_PAIR_STRIDE: i64 = 8;

static KEY_VALUE_PAIR_NAME: &str = "KeyValuePair`2";

fn key_value_pair_type() -> TypeKey {
    TypeKey::new(
        "mscorlib.dll",
        "System.Collections.Generic",
        KEY_VALUE_PAIR_NAME,
    )
}

/// 一次溅槽写：帧槽 (frame_id, offset) 里存的 enumerator。
#[derive(Clone, Debug)]
pub struct EnumeratorSpill {
    pub frame_id: i32,
    pub offset: i64,
    pub enumerator: SemanticExpression,
    pub cookie: bool,
    /// 写这一格的语句所在块；不知道时为 -1。
    pub block: i32,
    /// 那条语句在块里的下标。
    pub index: i32,
}

/// 一次读所在的位置，以及判到达定义要用的支配集与块表。
struct SpillReadSite {
    block: i32,
    index: usize,
    dominators: IndexMap<i32, IndexSet<i32>>,
    blocks: HashMap<i32, SemanticBlock>,
}

pub struct EnumeratorUseFolding;

impl EnumeratorUseFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> EnumeratorUseFoldingResult {
        let instantiated = Self::instantiate_enumerators(&method);
        // 栈格提升后编译器把值类型枚举器从 GetEnumerator 返回值按字段拷到另一颗局部；
        // 先按字段把它们合成一颗（见 fold_local_enumerator_spills），再走既有 foreach 折回。
        let (unspilled, unspill_count) = Self::fold_local_enumerator_spills(instantiated);
        let (peeled, peeled_count) = Self::peel_get_enumerator(&unspilled);
        let (current, mut current_count) = Self::fold_current(&peeled, lookup);
        let (pair_values, pair_count) = Self::recover_discarded_pair_value(&current);
        current_count += pair_count;

        let definitions = SemanticDefinitions::collect(&pair_values);
        let frame_locals = Self::collect_frame_locals(&pair_values);
        let spills = Self::collect_enumerator_spills(&pair_values, &definitions, &frame_locals);
        let (recovered, mut recover_count) = Self::recover_spilled_enumerator_uses(
            &pair_values,
            &spills,
            &definitions,
            &frame_locals,
        );
        let (orphaned, orphan_count) =
            Self::recover_orphaned_frame_cookies(&recovered, &definitions, &frame_locals);
        recover_count += orphan_count;
        let (spilled, spill_count) = Self::drop_enumerator_spill(&orphaned, &spills, &frame_locals);
        let (exited, exit_count) = Self::fold_move_next_exit_dispose(&spilled);
        let (dominated, dominate_count) = Self::recover_dominating_move_next_dispose(&exited);
        let (disposed, mut dispose_count) =
            Self::fold_spilled_dispose(&dominated, &spills, &frame_locals);
        dispose_count += exit_count + dominate_count;
        let retyped = Self::retype_enumerator_locals(&disposed, lookup);
        let redirected = Self::redirect_embedded_pair_calls(&retyped, lookup);
        let total = unspill_count + peeled_count + current_count + recover_count + spill_count + dispose_count;
        if total == 0 {
            EnumeratorUseFoldingResult { method, folded: 0 }
        } else {
            EnumeratorUseFoldingResult {
                method: redirected,
                folded: total.max(1),
            }
        }
    }

    /// 编译器把值类型枚举器从 GetEnumerator() 的返回处按字段拷进另一颗栈局部
    /// （dst = default; dst.f = src.f; ...; while (dst.MoveNext())）：
    /// 帧恢复把栈槽提升成局部后，原先的帧溢出拷贝变成局部字段赋值，后面的
    /// DropEnumeratorSpill 只认帧 StoreIntrinsic，于是副本留下、foreach 折不回去。
    /// 这里把这种编译器副本折掉：dst 只被 MoveNext/Current/Dispose 使用、初始化只有
    /// Default()、逐字段来源同一个由 GetEnumerator 赋值的 src 时，改用 src 并删掉拷贝。
    fn fold_local_enumerator_spills(method: SemanticMethod) -> (SemanticMethod, i32) {
        // 便宜的闸门：没有「值类型枚举器局部 = Default()」的方法不可能有这种副本，
        // 直接原样返回（避免每个方法每次调用都深拷一遍整个方法）。
        if !Self::mentions_default_enumerator_local(&method) {
            return (method, 0);
        }
        let mut current = method;
        let mut total = 0;
        for _round in 0..8 {
            let Some((next, count)) = Self::fold_one_local_enumerator_spill(&current) else {
                break;
            };
            current = next;
            total += count;
        }
        (current, total)
    }

    fn mentions_default_enumerator_local(method: &SemanticMethod) -> bool {
        method.blocks.iter().any(|block| {
            block.statements.iter().any(|statement| {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    return false;
                };
                matches!(
                    &target.ty,
                    TypeConstraint::ManagedValue { ty, .. } if ty.name.contains("Enumerator")
                ) && matches!(
                    &value.kind,
                    SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                        if name.as_ref() == "Default" && arguments.is_empty()
                )
            })
        })
    }

    fn fold_one_local_enumerator_spill(method: &SemanticMethod) -> Option<(SemanticMethod, i32)> {
        struct AssignInfo {
            block: usize,
            index: usize,
            target: Arc<SemanticExpression>,
            value: Arc<SemanticExpression>,
        }
        let mut whole: HashMap<i32, Vec<AssignInfo>> = HashMap::new();
        let mut fields: HashMap<i32, Vec<(usize, usize, Option<i32>)>> = HashMap::new();
        for (block_index, block) in method.blocks.iter().enumerate() {
            for (statement_index, statement) in block.statements.iter().enumerate() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                    whole.entry(*id).or_default().push(AssignInfo {
                        block: block_index,
                        index: statement_index,
                        target: target.clone(),
                        value: value.clone(),
                    });
                } else if let SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    ..
                } = &target.kind
                    && let Some(root) = Self::spill_root_local(receiver)
                {
                    let rhs_root = Self::spill_expression_root_local(value);
                    fields.entry(root).or_default().push((
                        block_index,
                        statement_index,
                        rhs_root,
                    ));
                }
            }
        }
        let get_enum_locals: HashSet<i32> = whole
            .iter()
            .filter_map(|(id, values)| {
                if values.len() != 1 {
                    return None;
                }
                let peeled = Self::peel_conversion(&values[0].value);
                if let SemanticExpressionKind::Call {
                    display_name,
                    method: callee,
                    ..
                } = &peeled.kind
                    && Self::is_get_enumerator(
                        Some(display_name),
                        callee.as_ref().map(|key| key.name.as_ref()),
                    )
                {
                    Some(*id)
                } else {
                    None
                }
            })
            .collect();
        if get_enum_locals.is_empty() {
            return None;
        }

        let mut chosen: Option<(i32, i32, Arc<SemanticExpression>)> = None;
        'candidates: for (&dst, copies) in fields.iter() {
            let Some(whole_assigns) = whole.get(&dst) else {
                continue;
            };
            if copies.is_empty() {
                continue;
            }
            if !whole_assigns.iter().all(|info| {
                matches!(
                    &info.value.kind,
                    SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                        if name.as_ref() == "Default" && arguments.is_empty()
                )
            }) {
                continue;
            }
            // 拷贝来源里认出「由 GetEnumerator 赋值的枚举器局部」；其余来源（sret 缓冲上
            // 直接读出的局部）是本履带按字段补的值，dst 换成 src 后它们不再需要。
            let mut src_id: Option<i32> = None;
            for (_, _, rhs_root) in copies {
                if let Some(id) = rhs_root
                    && *id != dst
                    && get_enum_locals.contains(id)
                {
                    match src_id {
                        None => src_id = Some(*id),
                        Some(existing) if existing == *id => {}
                        Some(_) => continue 'candidates,
                    }
                }
            }
            let Some(src) = src_id else {
                continue;
            };
            let Some(src_assign) = whole.get(&src).and_then(|values| values.first()) else {
                continue;
            };
            let dst_ty = whole_assigns[0].target.ty.clone();
            let src_ty = src_assign.target.ty.clone();
            let (
                TypeConstraint::ManagedValue {
                    ty: dst_key, ..
                },
                TypeConstraint::ManagedValue {
                    ty: src_key, ..
                },
            ) = (&dst_ty, &src_ty)
            else {
                continue;
            };
            if !TypeKey::same_definition(dst_key, src_key)
                || !dst_key.name.contains("Enumerator")
            {
                continue;
            }

            // dst 在别处只允许作为枚举器访问链的接收者；src 在拷贝之外不得再有使用。
            let mut valid = true;
            for (block_index, block) in method.blocks.iter().enumerate() {
                for (statement_index, statement) in block.statements.iter().enumerate() {
                    let is_dst_copy = fields.get(&dst).is_some_and(|items| {
                        items.iter().any(|(bi, si, _)| {
                            *bi == block_index && *si == statement_index
                        })
                    }) || whole.get(&dst).is_some_and(|items| {
                        items
                            .iter()
                            .any(|info| info.block == block_index && info.index == statement_index)
                    });
                    if is_dst_copy {
                        continue;
                    }
                    if whole.get(&src).is_some_and(|items| {
                        items
                            .iter()
                            .any(|info| info.block == block_index && info.index == statement_index)
                    }) {
                        continue;
                    }
                    for root in SemanticExpressionWalk::roots(statement) {
                        if !Self::local_use_allowed(&root, dst, false) {
                            valid = false;
                            break;
                        }
                    }
                    if !valid {
                        break;
                    }
                    if SemanticExpressionWalk::all_statement(statement)
                        .iter()
                        .any(|node| matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == src))
                    {
                        valid = false;
                        break;
                    }
                }
                if !valid {
                    break;
                }
            }
            if !valid {
                continue;
            }
            let replacement = src_assign.target.clone();
            chosen = Some((dst, src, replacement));
            break;
        }
        let (dst, _src, replacement) = chosen?;

        let dst_copy_positions: HashSet<(usize, usize)> = fields
            .get(&dst)
            .map(|items| items.iter().map(|(bi, si, _)| (*bi, *si)).collect())
            .unwrap_or_default();
        let whole_dst_positions: HashSet<(usize, usize)> = whole
            .get(&dst)
            .map(|items| items.iter().map(|info| (info.block, info.index)).collect())
            .unwrap_or_default();
        let mut blocks: Vec<SemanticBlock> = Vec::with_capacity(method.blocks.len());
        let mut changed = false;
        for (block_index, block) in method.blocks.iter().enumerate() {
            let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            for (statement_index, statement) in block.statements.iter().enumerate() {
                if dst_copy_positions.contains(&(block_index, statement_index))
                    || whole_dst_positions.contains(&(block_index, statement_index))
                {
                    changed = true;
                    continue;
                }
                let mapped = SemanticExpressionMap::map_reads_without_written(
                    statement,
                    &|expression: Arc<SemanticExpression>| {
                        if matches!(&expression.kind, SemanticExpressionKind::Local { id, .. } if *id == dst)
                        {
                            replacement.clone()
                        } else {
                            expression
                        }
                    },
                );
                statements.push(mapped);
            }
            blocks.push(SemanticBlock::with_exception_successors(
                block.id,
                Arc::from(statements),
                block.exception_successors.clone(),
            ));
        }
        if !changed {
            return None;
        }
        let mut next = method.clone();
        next.blocks = blocks;
        Some((next, 1))
    }

    fn spill_root_local(expression: &SemanticExpression) -> Option<i32> {
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            }
            | SemanticExpressionKind::Call {
                receiver: Some(receiver),
                ..
            } => Self::spill_root_local(receiver),
            SemanticExpressionKind::Unary { operand, .. } => Self::spill_root_local(operand),
            _ => None,
        }
    }

    fn spill_expression_root_local(expression: &Arc<SemanticExpression>) -> Option<i32> {
        let peeled = Self::peel_conversion(expression);
        Self::spill_root_local(&peeled)
    }

    fn local_use_allowed(
        expression: &SemanticExpression,
        id: i32,
        receiver_chain: bool,
    ) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Local { id: local_id, .. } => *local_id != id || receiver_chain,
            SemanticExpressionKind::Call {
                display_name,
                receiver,
                arguments,
                ..
            } => {
                let chain = matches!(
                    display_name.as_ref(),
                    "MoveNext" | "get_Current" | "get_Key" | "get_Value" | "Dispose"
                );
                let receiver_ok = receiver
                    .as_deref()
                    .is_none_or(|receiver| Self::local_use_allowed(receiver, id, chain));
                receiver_ok
                    && arguments
                        .iter()
                        .all(|argument| Self::local_use_allowed(argument, id, false))
            }
            SemanticExpressionKind::Field { receiver, .. } => receiver
                .as_deref()
                .is_none_or(|receiver| Self::local_use_allowed(receiver, id, receiver_chain)),
            _ => SemanticExpressionWalk::children(expression)
                .iter()
                .all(|child| Self::local_use_allowed(child, id, false)),
        }
    }

    fn peel_get_enumerator(method: &SemanticMethod) -> (SemanticMethod, i32) {
        let mut folded: i32 = 0;
        let assigned = Self::assigned_locals(method);
        let mut available_unused = Self::unassigned_enumerator_locals(method, &assigned);
        let mut claimed_ids: HashSet<i32> = HashSet::new();
        let mut next_id = Self::next_local_id(method);

        // 统计方法内所有需要剥离的 GetEnumerator() 站点数量：仅当全方法恰好只有一个站点时，
        // 才允许无类型约束地匹配唯一的未赋值枚举器局部。
        let mut total_get_enumerator_sites = 0usize;
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Expression { value } = &statement.kind {
                if let SemanticExpressionKind::Call {
                    display_name,
                    method: callee,
                    ..
                } = &value.kind
                {
                    if Self::is_get_enumerator(
                        Some(display_name),
                        callee.as_ref().map(|key| key.name.as_ref()),
                    ) {
                        total_get_enumerator_sites += 1;
                        continue;
                    }
                }
            }
            if let Some(call) = Self::try_move_next_call_statement(statement) {
                if let SemanticExpressionKind::Call {
                    receiver: Some(receiver),
                    ..
                } = &call.kind
                {
                    if let SemanticExpressionKind::Call {
                        display_name,
                        method: callee,
                        ..
                    } = &Self::unwrap(receiver).kind
                    {
                        if Self::is_get_enumerator(
                            Some(display_name),
                            callee.as_ref().map(|key| key.name.as_ref()),
                        ) {
                            total_get_enumerator_sites += 1;
                        }
                    }
                }
            }
        }

        fn claim_existing(
            method: &SemanticMethod,
            call_type: &TypeConstraint,
            available_unused: &mut Vec<SemanticExpression>,
            claimed_ids: &mut HashSet<i32>,
            total_sites: usize,
        ) -> Option<SemanticExpression> {
            let call_managed = managed_type_of(call_type);
            let mut matched: Option<SemanticExpression> = None;
            let mut match_count = 0usize;
            for candidate in available_unused.iter() {
                let candidate_id = local_id_of(candidate);
                if claimed_ids.contains(&candidate_id) {
                    continue;
                }
                let cand_managed = managed_type_of(&candidate.ty);
                let type_matches = call_managed.is_some()
                    && cand_managed.is_some()
                    && (TypeKey::same_definition(
                        cand_managed.as_ref().expect("checked"),
                        call_managed.as_ref().expect("checked"),
                    ) || EnumeratorUseFolding::is_weaker_enumerator(
                        cand_managed.as_ref().expect("checked"),
                        call_managed.as_ref().expect("checked"),
                    ));
                if type_matches || (total_sites == 1 && available_unused.len() == 1) {
                    matched = Some(candidate.clone());
                    match_count += 1;
                }
            }
            if match_count == 1 {
                if let Some(matched_local) = matched {
                    claimed_ids.insert(local_id_of(&matched_local));
                    available_unused
                        .retain(|candidate| local_id_of(candidate) != local_id_of(&matched_local));
                    return Some(matched_local);
                }
            }
            if let Some(sole_default) =
                EnumeratorUseFolding::sole_default_enumerator(method, call_type)
            {
                if claimed_ids.insert(local_id_of(&sole_default)) {
                    return Some(sole_default);
                }
            }
            None
        }

        let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Expression { value } = &statement.kind {
                    if let SemanticExpressionKind::Call {
                        display_name,
                        method: callee,
                        receiver,
                        ..
                    } = &value.kind
                    {
                        if Self::is_get_enumerator(
                            Some(display_name),
                            callee.as_ref().map(|key| key.name.as_ref()),
                        ) {
                            let typed_call = match receiver {
                                Some(receiver_expr) => match managed_type_of(&receiver_expr.ty) {
                                    Some(collection) if collection.is_constructed() => {
                                        Self::instantiate_get_enumerator(value, &collection)
                                    }
                                    _ => (**value).clone(),
                                },
                                None => (**value).clone(),
                            };
                            let host = claim_existing(
                                method,
                                &typed_call.ty,
                                &mut available_unused,
                                &mut claimed_ids,
                                total_get_enumerator_sites,
                            );
                            if let Some(host) = host {
                                let mut typed = host.clone();
                                typed.ty = typed_call.ty.clone();
                                statements.push(SemanticStatement {
                                    kind: SemanticStatementKind::Assign {
                                        target: Arc::new(typed),
                                        value: Arc::new(typed_call),
                                    },
                                    evidence: statement.evidence.clone(),
                                });
                                folded += 1;
                                changed = true;
                                continue;
                            }
                        }
                    }
                }

                if let Some((assigned_stmt, peeled_stmt)) = Self::try_peel(
                    statement,
                    method,
                    &mut available_unused,
                    &mut claimed_ids,
                    total_get_enumerator_sites,
                    &mut next_id,
                ) {
                    statements.push(assigned_stmt);
                    statements.push(peeled_stmt);
                    folded += 1;
                    changed = true;
                    continue;
                }

                statements.push(statement.clone());
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(statements),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }

        if rewritten.is_empty() {
            (method.clone(), folded)
        } else {
            (keep_reachable(method, &rewritten), folded)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn try_peel(
        statement: &SemanticStatement,
        method: &SemanticMethod,
        available_unused: &mut Vec<SemanticExpression>,
        claimed_ids: &mut HashSet<i32>,
        total_sites: usize,
        next_id: &mut i32,
    ) -> Option<(SemanticStatement, SemanticStatement)> {
        let (call, rebuild) = Self::try_move_next_call_statement_rebuild(statement)?;
        let SemanticExpressionKind::Call {
            receiver: Some(receiver),
            ..
        } = &call.kind
        else {
            return None;
        };
        let unwrapped = Self::unwrap(receiver);
        let SemanticExpressionKind::Call {
            display_name,
            method: callee,
            receiver: getter_receiver,
            ..
        } = &unwrapped.kind
        else {
            return None;
        };
        if !Self::is_get_enumerator(
            Some(display_name),
            callee.as_ref().map(|key| key.name.as_ref()),
        ) {
            return None;
        }
        let getter = unwrapped.clone();
        let typed_getter = match getter_receiver {
            Some(collection_receiver) => match managed_type_of(&collection_receiver.ty) {
                Some(collection) if collection.is_constructed() => {
                    Self::instantiate_get_enumerator(&getter, &collection)
                }
                _ => getter.clone(),
            },
            None => getter.clone(),
        };
        // 每个 GetEnumerator().MoveNext() 站点必须拥有独立的枚举器局部。
        let enumerator = Self::claim_existing_for_peel(
            method,
            &typed_getter.ty,
            available_unused,
            claimed_ids,
            total_sites,
        )
        .map(|existing| {
            let mut retyped = existing.clone();
            retyped.ty = typed_getter.ty.clone();
            retyped
        })
        .unwrap_or_else(|| {
            let local = SemanticExpression {
                kind: SemanticExpressionKind::Local {
                    id: *next_id,
                    preferred_name: Some(Arc::from("enumerator")),
                    ssa_identity: 0,
                },
                ty: typed_getter.ty.clone(),
                evidence: getter.evidence.clone(),
            };
            *next_id += 1;
            local
        });
        let assigned_stmt = SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: Arc::new(enumerator.clone()),
                value: Arc::new(typed_getter),
            },
            evidence: statement.evidence.clone(),
        };
        let mut new_call = (*call).clone();
        if let SemanticExpressionKind::Call { receiver: slot, .. } = &mut new_call.kind {
            *slot = Some(Arc::new(enumerator));
        }
        let peeled = rebuild(Arc::new(new_call));
        Some((assigned_stmt, peeled))
    }

    fn claim_existing_for_peel(
        method: &SemanticMethod,
        call_type: &TypeConstraint,
        available_unused: &mut Vec<SemanticExpression>,
        claimed_ids: &mut HashSet<i32>,
        total_sites: usize,
    ) -> Option<SemanticExpression> {
        let call_managed = managed_type_of(call_type);
        let mut matched: Option<SemanticExpression> = None;
        let mut match_count = 0usize;
        for candidate in available_unused.iter() {
            let candidate_id = local_id_of(candidate);
            if claimed_ids.contains(&candidate_id) {
                continue;
            }
            let cand_managed = managed_type_of(&candidate.ty);
            let type_matches = call_managed.is_some()
                && cand_managed.is_some()
                && (TypeKey::same_definition(
                    cand_managed.as_ref().expect("checked"),
                    call_managed.as_ref().expect("checked"),
                ) || EnumeratorUseFolding::is_weaker_enumerator(
                    cand_managed.as_ref().expect("checked"),
                    call_managed.as_ref().expect("checked"),
                ));
            if type_matches || (total_sites == 1 && available_unused.len() == 1) {
                matched = Some(candidate.clone());
                match_count += 1;
            }
        }
        if match_count == 1 {
            if let Some(matched_local) = matched {
                claimed_ids.insert(local_id_of(&matched_local));
                available_unused
                    .retain(|candidate| local_id_of(candidate) != local_id_of(&matched_local));
                return Some(matched_local);
            }
        }
        if let Some(sole_default) = EnumeratorUseFolding::sole_default_enumerator(method, call_type)
        {
            if claimed_ids.insert(local_id_of(&sole_default)) {
                return Some(sole_default);
            }
        }
        None
    }

    fn try_move_next_call_statement(
        statement: &SemanticStatement,
    ) -> Option<Arc<SemanticExpression>> {
        match &statement.kind {
            SemanticStatementKind::ConditionalBranch { condition, .. } => {
                Self::try_move_next_call(condition)
            }
            SemanticStatementKind::Expression { value } => Self::try_move_next_call(value),
            SemanticStatementKind::Assign { value, .. } => Self::try_move_next_call(value),
            _ => None,
        }
    }

    /// 返回 (MoveNext 调用节点, 按新调用重建语句的函数)。
    fn try_move_next_call_statement_rebuild(
        statement: &SemanticStatement,
    ) -> Option<(
        Arc<SemanticExpression>,
        Box<dyn Fn(Arc<SemanticExpression>) -> SemanticStatement>,
    )> {
        match &statement.kind {
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => {
                let call = Self::try_move_next_call(condition)?;
                let condition = condition.clone();
                let (true_block, false_block) = (*true_block, *false_block);
                let evidence = statement.evidence.clone();
                Some((
                    call,
                    Box::new(move |next| SemanticStatement {
                        kind: SemanticStatementKind::ConditionalBranch {
                            condition: Self::replace_move_next(&condition, &next),
                            true_block,
                            false_block,
                        },
                        evidence: evidence.clone(),
                    }),
                ))
            }
            SemanticStatementKind::Expression { value } => {
                let call = Self::try_move_next_call(value)?;
                let value = value.clone();
                let evidence = statement.evidence.clone();
                Some((
                    call,
                    Box::new(move |next| SemanticStatement {
                        kind: SemanticStatementKind::Expression {
                            value: Self::replace_move_next(&value, &next),
                        },
                        evidence: evidence.clone(),
                    }),
                ))
            }
            SemanticStatementKind::Assign { target, value } => {
                let call = Self::try_move_next_call(value)?;
                let target = target.clone();
                let value = value.clone();
                let evidence = statement.evidence.clone();
                Some((
                    call,
                    Box::new(move |next| SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: Self::replace_move_next(&value, &next),
                        },
                        evidence: evidence.clone(),
                    }),
                ))
            }
            _ => None,
        }
    }

    fn unwrap(expression: &SemanticExpression) -> SemanticExpression {
        let mut current = expression.clone();
        loop {
            match &current.kind {
                SemanticExpressionKind::Unary { operand, .. } => {
                    current = (**operand).clone();
                }
                _ => return current,
            }
        }
    }

    fn try_move_next_call(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        let mut visited: HashSet<i32> = HashSet::new();
        Self::try_move_next_call_inner(expression, &mut visited, true)
    }

    fn try_move_next_call_inner(
        expression: &Arc<SemanticExpression>,
        _visited: &mut HashSet<i32>,
        _top: bool,
    ) -> Option<Arc<SemanticExpression>> {
        match &expression.kind {
            SemanticExpressionKind::Call {
                display_name,
                method,
                ..
            } if Self::is_move_next(
                Some(display_name),
                method.as_ref().map(|key| key.name.as_ref()),
            ) =>
            {
                Some(expression.clone())
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::try_move_next_call_inner(left, _visited, false)
                    .or_else(|| Self::try_move_next_call_inner(right, _visited, false))
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                Self::try_move_next_call_inner(operand, _visited, false)
            }
            _ => None,
        }
    }

    fn replace_move_next(
        expression: &Arc<SemanticExpression>,
        replacement: &Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::Call {
            display_name,
            method,
            ..
        } = &expression.kind
        {
            if Self::is_move_next(
                Some(display_name),
                method.as_ref().map(|key| key.name.as_ref()),
            ) {
                return replacement.clone();
            }
        }
        match &expression.kind {
            SemanticExpressionKind::Binary { left, right, .. } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::Binary {
                    left: l, right: r, ..
                } = &mut rebuilt.kind
                {
                    if Self::try_move_next_call(left).is_some() {
                        *l = Self::replace_move_next(left, replacement);
                    } else {
                        *r = Self::replace_move_next(right, replacement);
                    }
                }
                Arc::new(rebuilt)
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::Unary { operand: slot, .. } = &mut rebuilt.kind {
                    *slot = Self::replace_move_next(operand, replacement);
                }
                Arc::new(rebuilt)
            }
            _ => expression.clone(),
        }
    }

    fn fold_current(
        method: &SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> (SemanticMethod, i32) {
        let unique = Self::unique_move_next_receiver(method);
        let predecessors = Self::move_next_true_blocks(method);
        let definitions = SemanticDefinitions::collect(method);
        let pair_enumerator = Self::unique_pair_enumerator(method, &definitions);
        let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();
        let mut count: i32 = 0;
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            let mut current_enumerator: Option<SemanticExpression> = unique
                .clone()
                .or_else(|| predecessors.get(&block.id).cloned());
            for statement in block.statements.iter() {
                if unique.is_none() {
                    // C# `TryMoveNextReceiver(statement, out receiver)`（无 definitions 参数的重载）。
                    if let Some(receiver) = Self::try_move_next_receiver_statement(statement, None)
                    {
                        if matches!(
                            receiver.kind,
                            SemanticExpressionKind::Local { .. }
                                | SemanticExpressionKind::Parameter { .. }
                        ) {
                            current_enumerator = Some(receiver);
                        }
                    }
                }
                let block_count = std::cell::Cell::new(0i32);
                let next = SemanticExpressionRewrite::statement(
                    statement,
                    &|expression: Arc<SemanticExpression>| {
                        let enumerator_arg = current_enumerator.clone();
                        match Self::try_fold_current_expression(
                            method,
                            &expression,
                            enumerator_arg.as_ref(),
                            pair_enumerator.as_ref(),
                            &definitions,
                            lookup,
                        ) {
                            Some(replacement) => {
                                block_count.set(block_count.get() + 1);
                                Arc::new(replacement)
                            }
                            None => expression,
                        }
                    },
                    true,
                );
                count += block_count.get();
                changed |= next != *statement;
                statements.push(next);
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(statements),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }
        if rewritten.is_empty() {
            (method.clone(), count)
        } else {
            (keep_reachable(method, &rewritten), count)
        }
    }

    /// `KeyValuePair<K,V>` 的 Value 在第二枚 GPR 的高 32 位：Current 被丢掉之后只剩 `unbound >>u 32`。
    fn recover_discarded_pair_value(method: &SemanticMethod) -> (SemanticMethod, i32) {
        let mut folded: i32 = 0;
        let definitions = SemanticDefinitions::collect(method);
        let predecessors = Self::all_predecessors(method);
        let blocks: HashMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();
        for block in &method.blocks {
            let Some(enumerator) =
                Self::dominating_discarded_current(block, &blocks, &predecessors, &definitions)
            else {
                continue;
            };
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                    if Self::is_lost_word_shift(&Self::peel_conversion(value)) {
                        let current = Self::current_call(
                            &enumerator,
                            &Self::pair_current_type(
                                &enumerator,
                                &definitions,
                                &statement.evidence,
                            ),
                            &statement.evidence,
                        );
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: target.clone(),
                                value: Arc::new(Self::pair_member(
                                    current,
                                    "Value",
                                    target.ty.clone(),
                                    &statement.evidence,
                                )),
                            },
                            evidence: statement.evidence.clone(),
                        });
                        folded += 1;
                        changed = true;
                        continue;
                    }
                }
                statements.push(statement.clone());
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(statements),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }
        if rewritten.is_empty() {
            (method.clone(), folded)
        } else {
            (keep_reachable(method, &rewritten), folded)
        }
    }

    fn dominating_discarded_current(
        start: &SemanticBlock,
        blocks: &HashMap<i32, SemanticBlock>,
        predecessors: &HashMap<i32, HashSet<i32>>,
        definitions: &Definitions,
    ) -> Option<SemanticExpression> {
        let mut pending: VecDeque<i32> = VecDeque::new();
        let mut seen: HashSet<i32> = HashSet::from([start.id]);
        if let Some(roots) = predecessors.get(&start.id) {
            for id in roots {
                pending.push_back(*id);
            }
        }
        for _hop in 0..8 {
            let Some(id) = pending.pop_front() else {
                break;
            };
            if !seen.insert(id) {
                continue;
            }
            let Some(block) = blocks.get(&id) else {
                continue;
            };
            for statement in block.statements.iter().rev() {
                if let Some(enumerator) = Self::try_discarded_current(statement, definitions) {
                    return Some(enumerator);
                }
            }
            if let Some(next) = predecessors.get(&id) {
                for predecessor in next {
                    pending.push_back(*predecessor);
                }
            }
        }
        None
    }

    fn try_discarded_current(
        statement: &SemanticStatement,
        definitions: &Definitions,
    ) -> Option<SemanticExpression> {
        let value: Option<SemanticExpression> = match &statement.kind {
            SemanticStatementKind::Expression { value } => Some(Self::peel_conversion(value)),
            SemanticStatementKind::Assign { value, .. } => Some(Self::peel_conversion(value)),
            _ => None,
        };
        let value = value?;
        let SemanticExpressionKind::Call {
            display_name,
            receiver: Some(receiver),
            ..
        } = &value.kind
        else {
            return None;
        };
        if display_name.as_ref() != "get_Current" {
            return None;
        }
        let enumerator = Self::peel_enumerator(receiver);
        if matches!(
            enumerator.kind,
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
        ) || Self::is_pair_value_enumerator(&enumerator, definitions)
        {
            Some(enumerator)
        } else {
            None
        }
    }

    fn is_lost_word_shift(expression: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return false;
        };
        if !matches!(
            operator.as_ref(),
            ">>u" | ">>" | "lsr" | "ushr" | "logical_shift_right"
        ) {
            return false;
        }
        if SemanticConstants::try_int64(right) != Some(32) {
            return false;
        }
        SemanticAbi::is_placeholder(left)
            || matches!(left.kind, SemanticExpressionKind::Unknown { .. })
            || matches!(&left.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(), "Default" | "Uninitialized"))
    }

    fn is_pair_value_enumerator(
        enumerator: &SemanticExpression,
        definitions: &Definitions,
    ) -> bool {
        if Self::is_dictionary_pair_enumerator(enumerator, definitions) {
            return true;
        }
        if let Some(ty) = managed_type_of(&enumerator.ty) {
            if ty.generic_arguments.len() == 1
                && WellKnownBclMembers::is_key_value_pair(&ty.generic_arguments[0])
            {
                return true;
            }
        }
        let source = SemanticDefinitions::deref(&Arc::new(enumerator.clone()), definitions);
        if let SemanticExpressionKind::Call {
            display_name,
            method,
            receiver: Some(receiver),
            ..
        } = &source.kind
        {
            if Self::is_get_enumerator(
                Some(display_name),
                method.as_ref().map(|key| key.name.as_ref()),
            ) {
                if let Some(collection) = Self::collection_type(receiver, definitions) {
                    if collection.generic_arguments.len() == 2
                        && WellKnownBclMembers::is_key_value_pair(&collection.generic_arguments[1])
                    {
                        return true;
                    }
                    if collection.generic_arguments.len() == 1
                        && WellKnownBclMembers::is_key_value_pair(&collection.generic_arguments[0])
                    {
                        return true;
                    }
                }
            }
        }
        let current_ty = Self::current_type_of(enumerator, &enumerator.ty, definitions, None);
        matches!(&current_ty, TypeConstraint::ManagedValue { ty, .. } if WellKnownBclMembers::is_key_value_pair(ty))
    }

    fn is_current_extract(expression: &SemanticExpression) -> bool {
        let value = Self::peel_conversion(expression);
        match &value.kind {
            SemanticExpressionKind::Call {
                display_name,
                receiver,
                ..
            } => {
                if display_name.as_ref() == "get_Current" {
                    return true;
                }
                if matches!(display_name.as_ref(), "get_Key" | "get_Value") {
                    if let Some(receiver) = receiver {
                        return Self::is_current_extract(receiver);
                    }
                }
                false
            }
            SemanticExpressionKind::Field { key, receiver, .. } => {
                if key.name.as_ref() == "Current" {
                    return true;
                }
                if matches!(key.name.as_ref(), "Key" | "Value") {
                    if let Some(host) = receiver {
                        return Self::is_current_extract(host);
                    }
                }
                false
            }
            _ => false,
        }
    }

    /// 值类型 enumerator 会被 il2cpp 再 store 一份到栈上：栈副本是 EH 记账，删掉。
    fn drop_enumerator_spill(
        method: &SemanticMethod,
        spills: &[EnumeratorSpill],
        frame_locals: &HashSet<i32>,
    ) -> (SemanticMethod, i32) {
        let mut folded: i32 = 0;
        let enumerators = Self::move_next_receivers(method);
        let getter_locals = Self::get_enumerator_local_ids(method);
        if enumerators.is_empty() && spills.is_empty() && getter_locals.is_empty() {
            return (method.clone(), 0);
        }

        let definitions = SemanticDefinitions::collect(method);
        let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();
        for block in &method.blocks {
            let kept: Vec<SemanticStatement> = block
                .statements
                .iter()
                .filter(|statement| {
                    !Self::is_enumerator_stack_spill(
                        statement,
                        &enumerators,
                        &definitions,
                        frame_locals,
                    ) && !Self::is_enumerator_cookie_store(
                        statement,
                        spills,
                        &definitions,
                        frame_locals,
                    ) && !Self::is_redundant_enumerator_sret_copy(
                        statement,
                        &definitions,
                        frame_locals,
                        &getter_locals,
                    ) && !Self::is_enumerator_self_pair_store(statement, &getter_locals)
                        && !Self::is_rethrown_exception_spill(statement, method, &getter_locals)
                        && !Self::is_discarded_current_probe(statement, &getter_locals)
                })
                .cloned()
                .collect();
            if kept.len() == block.statements.len() {
                continue;
            }
            folded += (block.statements.len() - kept.len()) as i32;
            rewritten.insert(
                block.id,
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(kept),
                    exception_successors: block.exception_successors.clone(),
                },
            );
        }
        if rewritten.is_empty() {
            (method.clone(), folded)
        } else {
            (keep_reachable(method, &rewritten), folded)
        }
    }

    fn is_redundant_enumerator_sret_copy(
        statement: &SemanticStatement,
        definitions: &Definitions,
        frame_locals: &HashSet<i32>,
        getter_locals: &HashSet<i32>,
    ) -> bool {
        if let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind {
            if let Some((destination, values)) = Self::try_stored_destination(arguments) {
                if let Some(SemanticExpressionKind::Local {
                    id: stored_root_id, ..
                }) = Self::enumerator_root(&destination).map(|root| root.kind.clone())
                {
                    let _ = stored_root_id;
                }
                if let Some(root) = Self::enumerator_root(&destination) {
                    if let SemanticExpressionKind::Local { id: root_id, .. } = &root.kind {
                        if getter_locals.contains(root_id)
                            && values.iter().any(|value| {
                                Self::is_frame_derived_value(value, definitions, frame_locals)
                            })
                        {
                            return true;
                        }
                    }
                }
            }
        }

        matches!(&statement.kind, SemanticStatementKind::Assign { target, value }
            if matches!(&target.kind, SemanticExpressionKind::Field { .. })
                && Self::enumerator_root(target).is_some_and(|root| {
                    matches!(&root.kind, SemanticExpressionKind::Local { id, .. } if getter_locals.contains(id))
                })
                && Self::is_frame_derived_value(value, definitions, frame_locals))
    }

    /// `stp xzr, &enumerator, [sp]` 被收成写进枚举器自己的字段：源码没有这种自赋值。
    fn is_enumerator_self_pair_store(
        statement: &SemanticStatement,
        getter_locals: &HashSet<i32>,
    ) -> bool {
        let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind else {
            return false;
        };
        let Some((destination, values)) = Self::try_stored_destination(arguments) else {
            return false;
        };
        let Some(root) = Self::enumerator_root(&destination) else {
            return false;
        };
        let SemanticExpressionKind::Local { id: root_id, .. } = &root.kind else {
            return false;
        };
        if !getter_locals.contains(root_id) {
            return false;
        }
        let mut saw_self = false;
        for value in &values {
            if Self::is_integer_zero(value) {
                continue;
            }
            match Self::enumerator_root(value) {
                Some(other) if local_id_of(&other) == *root_id => {
                    saw_self = true;
                }
                _ => return false,
            }
        }
        saw_self
    }

    /// catch 里把异常对象写进枚举器字段再 throw 同一个对象：personality 溅栈，不是用户赋值。
    fn is_rethrown_exception_spill(
        statement: &SemanticStatement,
        method: &SemanticMethod,
        getter_locals: &HashSet<i32>,
    ) -> bool {
        let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind else {
            return false;
        };
        let Some((destination, values)) = Self::try_stored_destination(arguments) else {
            return false;
        };
        if values.len() != 1 {
            return false;
        }
        let SemanticExpressionKind::Local { id: thrown_id, .. } = &values[0].kind else {
            return false;
        };
        let Some(root) = Self::enumerator_root(&destination) else {
            return false;
        };
        let SemanticExpressionKind::Local { id: root_id, .. } = &root.kind else {
            return false;
        };
        if *root_id == *thrown_id || !getter_locals.contains(root_id) {
            return false;
        }
        if !matches!(destination.kind, SemanticExpressionKind::Field { .. }) {
            return false;
        }
        method.blocks.iter().flat_map(|block| block.statements.iter()).any(|item| {
            matches!(&item.kind, SemanticStatementKind::Throw { value, .. }
                if matches!(&value.kind, SemanticExpressionKind::Local { id, .. } if *id == *thrown_id))
        })
    }

    /// `GetEnumerator` 之后丢掉的 `get_Current()` 是 sret 拷贝被看成取值：源码不会先取一次 Current。
    fn is_discarded_current_probe(
        statement: &SemanticStatement,
        getter_locals: &HashSet<i32>,
    ) -> bool {
        matches!(&statement.kind, SemanticStatementKind::Expression { value }
            if matches!(&value.kind, SemanticExpressionKind::Call { display_name, receiver: Some(receiver), structure_return: None, .. }
                if display_name.as_ref() == "get_Current"
                    && matches!(&receiver.kind, SemanticExpressionKind::Local { id, .. } if getter_locals.contains(id))))
    }

    fn is_integer_zero(expression: &SemanticExpression) -> bool {
        SemanticConstants::try_int64(expression) == Some(0)
    }

    fn get_enumerator_local_ids(method: &SemanticMethod) -> HashSet<i32> {
        let mut ids: HashSet<i32> = HashSet::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                    let peeled = Self::peel_conversion(value);
                    if let SemanticExpressionKind::Call {
                        display_name,
                        method: callee,
                        ..
                    } = &peeled.kind
                    {
                        if Self::is_get_enumerator(
                            Some(display_name),
                            callee.as_ref().map(|key| key.name.as_ref()),
                        ) {
                            ids.insert(*id);
                        }
                    }
                }
            }
        }
        ids
    }

    fn try_stored_destination(
        arguments: &[SemanticExpression],
    ) -> Option<(SemanticExpression, Vec<SemanticExpression>)> {
        if arguments.len() < 2 {
            return None;
        }
        if SemanticConstants::try_int64(&arguments[arguments.len() - 1]).is_some()
            && arguments.len() >= 3
        {
            return Some((
                arguments[arguments.len() - 2].clone(),
                arguments[..arguments.len() - 2].to_vec(),
            ));
        }
        Some((
            arguments[arguments.len() - 1].clone(),
            arguments[..arguments.len() - 1].to_vec(),
        ))
    }

    fn enumerator_root(expression: &SemanticExpression) -> Option<SemanticExpression> {
        let mut current = expression.clone();
        for _ in 0..6 {
            match &current.kind {
                SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    ..
                } => {
                    current = (**receiver).clone();
                }
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. } => {
                    return Some(current);
                }
                _ => return None,
            }
        }
        None
    }

    fn is_frame_derived_value(
        expression: &SemanticExpression,
        definitions: &Definitions,
        frame_locals: &HashSet<i32>,
    ) -> bool {
        let mut current = expression.clone();
        for _ in 0..6 {
            if let SemanticExpressionKind::Unary { operand, .. } = &current.kind {
                current = (**operand).clone();
                continue;
            }
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &current.kind
            {
                if matches!(name.as_ref(), "load.unknown" | "load.compound")
                    && !arguments.is_empty()
                {
                    if Self::is_frame_slot(&arguments[0], definitions, frame_locals) {
                        return true;
                    }
                }
            }
            if Self::is_frame_slot(&current, definitions, frame_locals) {
                return true;
            }
            if let SemanticExpressionKind::Local { id, .. } = &current.kind {
                match definitions.get(id) {
                    Some(defined) if **defined != current => {
                        current = (**defined).clone();
                        continue;
                    }
                    _ => return false,
                }
            }
            return false;
        }
        false
    }

    fn is_enumerator_stack_spill(
        statement: &SemanticStatement,
        enumerators: &[SemanticExpression],
        definitions: &Definitions,
        frame_locals: &HashSet<i32>,
    ) -> bool {
        let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &statement.kind
        else {
            return false;
        };
        matches!(name.as_ref(), "store.compound" | "store.unknown")
            && arguments.len() >= 2
            && arguments
                .iter()
                .any(|argument| Self::is_tracked_enumerator(argument, enumerators, definitions, 0))
            && arguments
                .iter()
                .any(|argument| Self::is_frame_slot(argument, definitions, frame_locals))
    }

    fn is_enumerator_cookie_store(
        statement: &SemanticStatement,
        spills: &[EnumeratorSpill],
        definitions: &Definitions,
        frame_locals: &HashSet<i32>,
    ) -> bool {
        let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &statement.kind
        else {
            return false;
        };
        let _ = access_width;
        if !name.starts_with("store.") {
            return false;
        }
        let Some((value, leftover, destination, offset)) =
            Self::try_parse_frame_store(arguments, name)
        else {
            return false;
        };
        let Some((frame_id, extra)) = Self::try_frame_slot(&destination, definitions, frame_locals)
        else {
            return false;
        };
        let Some((inner_offset, _cookie_offset)) = Self::try_enumerator_cookie(
            &value,
            leftover.as_ref(),
            frame_id,
            extra + offset,
            definitions,
            frame_locals,
        ) else {
            return false;
        };
        spills.iter().any(|spill| {
            !spill.cookie && spill.frame_id == frame_id && spill.offset == inner_offset
        })
    }

    fn collect_enumerator_spills(
        method: &SemanticMethod,
        definitions: &Definitions,
        frame_locals: &HashSet<i32>,
    ) -> Vec<EnumeratorSpill> {
        let mut enumerators = Self::move_next_receivers(method);
        Self::add_get_enumerator_targets(method, &mut enumerators);
        let mut spills: Vec<EnumeratorSpill> = Vec::new();
        if enumerators.is_empty() {
            return spills;
        }

        for block in &method.blocks {
            let mut last_enumerator: Option<SemanticExpression> = None;
            for (position, statement) in block.statements.iter().enumerate() {
                if let Some(assigned) =
                    Self::try_assigned_enumerator(statement, &enumerators, definitions)
                {
                    last_enumerator = Some(assigned);
                } else if let Some(moving) = Self::try_move_next_receiver_statement(statement, None)
                {
                    if matches!(
                        moving.kind,
                        SemanticExpressionKind::Local { .. }
                            | SemanticExpressionKind::Parameter { .. }
                    ) {
                        last_enumerator = Some(Self::peel_enumerator(&moving));
                    }
                }

                let SemanticStatementKind::StoreIntrinsic {
                    name, arguments, ..
                } = &statement.kind
                else {
                    continue;
                };
                let Some((value, leftover, destination, offset)) =
                    Self::try_parse_frame_store(arguments, name)
                else {
                    continue;
                };
                let Some((frame_id, extra)) =
                    Self::try_frame_slot(&destination, definitions, frame_locals)
                else {
                    continue;
                };
                let slot = extra + offset;
                if Self::is_tracked_enumerator(&value, &enumerators, definitions, 0) {
                    spills.push(EnumeratorSpill {
                        frame_id,
                        offset: slot,
                        enumerator: Self::peel_enumerator(&value),
                        cookie: false,
                        block: block.id,
                        index: position as i32,
                    });
                }
                if let Some(leftover) = &leftover {
                    if Self::is_tracked_enumerator(leftover, &enumerators, definitions, 0) {
                        spills.push(EnumeratorSpill {
                            frame_id,
                            offset: slot + ARM64_PAIR_STRIDE,
                            enumerator: Self::peel_enumerator(leftover),
                            cookie: false,
                            block: block.id,
                            index: position as i32,
                        });
                    }
                }

                // finally cookie：`stp xzr, &slot, [fp, #off]`。只认本块里刚拿到的 GetEnumerator。
                if let Some(enumerator) = &last_enumerator {
                    if let Some((inner_offset, cookie_offset)) = Self::try_enumerator_cookie(
                        &value,
                        leftover.as_ref(),
                        frame_id,
                        slot,
                        definitions,
                        frame_locals,
                    ) {
                        spills.push(EnumeratorSpill {
                            frame_id,
                            offset: inner_offset,
                            enumerator: enumerator.clone(),
                            cookie: false,
                            block: block.id,
                            index: position as i32,
                        });
                        spills.push(EnumeratorSpill {
                            frame_id,
                            offset: cookie_offset,
                            enumerator: enumerator.clone(),
                            cookie: true,
                            block: block.id,
                            index: position as i32,
                        });
                    }
                }
            }
        }
        spills
    }

    fn try_assigned_enumerator(
        statement: &SemanticStatement,
        enumerators: &[SemanticExpression],
        definitions: &Definitions,
    ) -> Option<SemanticExpression> {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return None;
        };
        if !matches!(
            target.kind,
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
        ) {
            return None;
        }
        let peeled_target = Self::peel_enumerator(target);
        let peeled_value = Self::peel_conversion(value);
        let is_getter = matches!(&peeled_value.kind, SemanticExpressionKind::Call { display_name, method, .. }
            if Self::is_get_enumerator(Some(display_name), method.as_ref().map(|key| key.name.as_ref())));
        if Self::is_tracked_enumerator(&peeled_target, enumerators, definitions, 0)
            || Self::is_tracked_enumerator(value, enumerators, definitions, 0)
            || is_getter
        {
            Some(peeled_target)
        } else {
            None
        }
    }

    fn try_enumerator_cookie(
        value: &SemanticExpression,
        leftover: Option<&SemanticExpression>,
        frame_id: i32,
        store_offset: i64,
        definitions: &Definitions,
        frame_locals: &HashSet<i32>,
    ) -> Option<(i64, i64)> {
        if let Some(leftover) = leftover {
            if let Some((leftover_frame, inner_offset)) =
                Self::try_frame_slot(leftover, definitions, frame_locals)
            {
                if leftover_frame == frame_id && Self::is_zero_like(value) {
                    let cookie_offset = store_offset + ARM64_PAIR_STRIDE;
                    if inner_offset != cookie_offset {
                        return Some((inner_offset, cookie_offset));
                    }
                    return None;
                }
            }
        }
        if let Some((value_frame, inner_offset)) =
            Self::try_frame_slot(value, definitions, frame_locals)
        {
            if value_frame == frame_id {
                let cookie_offset = store_offset;
                if inner_offset != cookie_offset {
                    return Some((inner_offset, cookie_offset));
                }
            }
        }
        None
    }

    fn is_zero_like(expression: &SemanticExpression) -> bool {
        SemanticConstants::try_int64(expression) == Some(0)
            || FramePointerAddressFolding::is_zero_like_base(expression)
    }

    /// finally / catch 里的 `load.unknown(fp, off)` 就是溅出去的那份 enumerator。
    fn recover_spilled_enumerator_uses(
        method: &SemanticMethod,
        spills: &[EnumeratorSpill],
        definitions: &Definitions,
        frame_locals: &HashSet<i32>,
    ) -> (SemanticMethod, i32) {
        if spills.is_empty() {
            return (method.clone(), 0);
        }
        let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();
        let count = std::cell::Cell::new(0i32);
        let dominators = SemanticDominators::with_exception_edges(method);
        let blocks: HashMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for (position, statement) in block.statements.iter().enumerate() {
                let next = SemanticExpressionRewrite::statement(
                    statement,
                    &|expression: Arc<SemanticExpression>| {
                        let site = SpillReadSite {
                            block: block.id,
                            index: position,
                            dominators: dominators.clone(),
                            blocks: blocks.clone(),
                        };
                        match Self::try_recover_spilled_enumerator(
                            &expression,
                            spills,
                            definitions,
                            frame_locals,
                            Some(&site),
                        ) {
                            Some(recovered) => {
                                count.set(count.get() + 1);
                                Arc::new(recovered)
                            }
                            None => expression,
                        }
                    },
                    true,
                );
                changed |= next != *statement;
                statements.push(next);
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(statements),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }
        if rewritten.is_empty() {
            (method.clone(), count.get())
        } else {
            (keep_reachable(method, &rewritten), count.get())
        }
    }

    /// cookie store 可能在上一轮已经被删掉，catch 里只剩双层 load：认最先拿到的那份（外层）。
    fn recover_orphaned_frame_cookies(
        method: &SemanticMethod,
        definitions: &Definitions,
        frame_locals: &HashSet<i32>,
    ) -> (SemanticMethod, i32) {
        let Some(enumerator) = Self::first_reference_enumerator(method) else {
            return (method.clone(), 0);
        };
        let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();
        let count = std::cell::Cell::new(0i32);
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                let next = SemanticExpressionRewrite::statement(
                    statement,
                    &|expression: Arc<SemanticExpression>| {
                        let SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        } = &expression.kind
                        else {
                            return expression;
                        };
                        if !matches!(name.as_ref(), "load.unknown" | "load.compound")
                            || arguments.is_empty()
                            || !Self::is_zero_offset_load(&expression)
                            || !Self::is_frame_cookie_load(&arguments[0], definitions, frame_locals)
                        {
                            return expression;
                        }
                        count.set(count.get() + 1);
                        Arc::new(enumerator.clone())
                    },
                    true,
                );
                changed |= next != *statement;
                statements.push(next);
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(statements),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }
        if rewritten.is_empty() {
            (method.clone(), count.get())
        } else {
            (keep_reachable(method, &rewritten), count.get())
        }
    }

    fn first_reference_enumerator(method: &SemanticMethod) -> Option<SemanticExpression> {
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                if matches!(
                    target.kind,
                    SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
                ) {
                    let peeled = Self::peel_conversion(value);
                    if let SemanticExpressionKind::Call {
                        display_name,
                        method: callee,
                        ..
                    } = &peeled.kind
                    {
                        if Self::is_get_enumerator(
                            Some(display_name),
                            callee.as_ref().map(|key| key.name.as_ref()),
                        ) {
                            let target_expr = Self::peel_enumerator(target);
                            if matches!(target_expr.ty, TypeConstraint::ManagedReference { .. }) {
                                return Some(target_expr);
                            }
                        }
                    }
                }
            }
        }

        let mut found: Option<SemanticExpression> = None;
        for receiver in Self::move_next_receivers(method) {
            if !matches!(receiver.ty, TypeConstraint::ManagedReference { .. }) {
                continue;
            }
            match &found {
                None => found = Some(receiver),
                Some(existing) => {
                    if !Self::same_enumerator(existing, &receiver) {
                        return found;
                    }
                }
            }
        }
        found
    }

    /// foreach 结束臂：`if (!en.MoveNext()) { d = load.unknown(fp+off); d.Dispose(); }`。
    fn fold_move_next_exit_dispose(method: &SemanticMethod) -> (SemanticMethod, i32) {
        let mut folded: i32 = 0;
        let definitions = SemanticDefinitions::collect(method);
        let frame_locals = Self::collect_frame_locals(method);
        let blocks: HashMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();
        for block in &method.blocks {
            // C# `LastOrDefault() is not ConditionalBranch` also skips empty blocks.
            let Some(last) = block.statements.last() else {
                continue;
            };
            let SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } = &last.kind
            else {
                continue;
            };
            let Some((enumerator, true_when_moving)) =
                Self::try_move_next_polarity(condition, &definitions)
            else {
                continue;
            };
            let done = if true_when_moving {
                *false_block
            } else {
                *true_block
            };
            for arm in Self::goto_chain(done, &blocks, 8) {
                let current = rewritten
                    .get(&arm.id)
                    .cloned()
                    .unwrap_or_else(|| arm.clone());
                let (next, count) = Self::rewrite_idisposable_frame_loads(
                    &current,
                    &enumerator,
                    &definitions,
                    &frame_locals,
                    &blocks,
                );
                if count == 0 {
                    continue;
                }
                folded += count;
                rewritten.insert(arm.id, next);
            }
        }
        if rewritten.is_empty() {
            (method.clone(), folded)
        } else {
            (keep_reachable(method, &rewritten), folded)
        }
    }

    /// catch / finally 里的 `load.unknown(fp+off).Dispose()` 不在 MoveNext 假臂上时，沿前驱找最近一次 MoveNext。
    fn recover_dominating_move_next_dispose(method: &SemanticMethod) -> (SemanticMethod, i32) {
        let mut folded: i32 = 0;
        let definitions = SemanticDefinitions::collect(method);
        let frame_locals = Self::collect_frame_locals(method);
        let predecessors = Self::all_predecessors(method);
        let blocks: HashMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();
        for block in &method.blocks {
            let Some(enumerator) =
                Self::nearest_move_next_receiver(block, method, &predecessors, &definitions)
            else {
                continue;
            };
            let (next, count) = Self::rewrite_idisposable_frame_loads(
                block,
                &enumerator,
                &definitions,
                &frame_locals,
                &blocks,
            );
            if count == 0 {
                continue;
            }
            folded += count;
            rewritten.insert(block.id, next);
        }
        if rewritten.is_empty() {
            (method.clone(), folded)
        } else {
            (keep_reachable(method, &rewritten), folded)
        }
    }

    fn goto_chain(
        start: i32,
        blocks: &HashMap<i32, SemanticBlock>,
        hops: usize,
    ) -> Vec<SemanticBlock> {
        let mut result: Vec<SemanticBlock> = Vec::new();
        let mut seen: HashSet<i32> = HashSet::new();
        let mut current = start;
        for _ in 0..hops {
            if !seen.insert(current) {
                break;
            }
            let Some(block) = blocks.get(&current) else {
                break;
            };
            result.push(block.clone());
            match block.statements.last().map(|stmt| &stmt.kind) {
                Some(SemanticStatementKind::Branch { target_block }) => current = *target_block,
                _ => break,
            }
        }
        result
    }

    fn normal_predecessors(method: &SemanticMethod) -> HashMap<i32, HashSet<i32>> {
        let mut predecessors: HashMap<i32, HashSet<i32>> = HashMap::new();
        for block in &method.blocks {
            for successor in statement_successors(block) {
                predecessors.entry(successor).or_default().insert(block.id);
            }
        }
        predecessors
    }

    /// Itanium 落地点常只有异常边，没有语句边：catch 里的 cookie Dispose 要沿异常前驱找刚做过的 MoveNext。
    fn all_predecessors(method: &SemanticMethod) -> HashMap<i32, HashSet<i32>> {
        let mut predecessors = Self::normal_predecessors(method);
        for block in &method.blocks {
            for successor in block.exception_successors.iter() {
                predecessors.entry(*successor).or_default().insert(block.id);
            }
        }
        predecessors
    }

    fn reaching_def_is_frame_load(
        local: &SemanticExpression,
        start: &SemanticBlock,
        blocks: &HashMap<i32, SemanticBlock>,
        definitions: &Definitions,
        frame_locals: &HashSet<i32>,
    ) -> bool {
        let local_id = local_id_of(local);
        if let Some(here) = Self::last_assign_to(start, local_id) {
            return Self::is_frame_pointer_load(
                &Self::peel_conversion(&here),
                definitions,
                frame_locals,
                Some(start),
                Some(blocks),
            );
        }
        Self::try_reaching_frame_address(local, start, blocks, definitions, frame_locals).is_some()
    }

    fn reaching_def_is_enumerator(
        local: &SemanticExpression,
        enumerator: &SemanticExpression,
        start: &SemanticBlock,
        blocks: &HashMap<i32, SemanticBlock>,
    ) -> bool {
        let local_id = local_id_of(local);
        if let Some(here) = Self::last_assign_to(start, local_id) {
            return Self::same_enumerator(
                &Self::peel_enumerator(&here),
                &Self::peel_enumerator(enumerator),
            ) && !Self::is_as_cast(&here);
        }

        let mut predecessors: HashMap<i32, Vec<i32>> = HashMap::new();
        for block in blocks.values() {
            for successor in statement_successors(block) {
                predecessors.entry(successor).or_default().push(block.id);
            }
        }

        let mut pending: VecDeque<i32> = VecDeque::new();
        let mut seen: HashSet<i32> = HashSet::from([start.id]);
        if let Some(roots) = predecessors.get(&start.id) {
            for id in roots {
                pending.push_back(*id);
            }
        }

        // 所有前驱路径到达的定义必须一致指向同一份 enumerator。
        let mut found_any = false;
        let mut expanded = 0usize;
        while let Some(id) = pending.pop_front() {
            if !seen.insert(id) {
                continue;
            }
            let Some(block) = blocks.get(&id) else {
                continue;
            };
            if let Some(value) = Self::last_assign_to(block, local_id) {
                if !Self::same_enumerator(
                    &Self::peel_enumerator(&value),
                    &Self::peel_enumerator(enumerator),
                ) || Self::is_as_cast(&value)
                {
                    return false;
                }
                found_any = true;
                continue;
            }
            expanded += 1;
            if expanded > 16 {
                return false;
            }
            match predecessors.get(&id) {
                Some(next) if !next.is_empty() => {
                    for predecessor in next {
                        pending.push_back(*predecessor);
                    }
                }
                _ => return false,
            }
        }
        found_any
    }

    /// 接收者已经是 `en as IDisposable`：不是帧槽残留，不能再改写成 `en.Dispose()`。
    fn is_as_cast(value: &SemanticExpression) -> bool {
        matches!(&Self::peel_conversion(value).kind, SemanticExpressionKind::Unary { operator, .. }
            if operator.as_ref() == "as")
    }

    fn nearest_move_next_receiver(
        block: &SemanticBlock,
        method: &SemanticMethod,
        predecessors: &HashMap<i32, HashSet<i32>>,
        definitions: &Definitions,
    ) -> Option<SemanticExpression> {
        if let Some(local) = Self::last_move_next_in_block(block, definitions) {
            return Some(local);
        }

        let mut pending: VecDeque<i32> = VecDeque::new();
        let mut seen: HashSet<i32> = HashSet::from([block.id]);
        if let Some(incoming) = predecessors.get(&block.id) {
            for id in incoming {
                pending.push_back(*id);
            }
        }

        let blocks: HashMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        // 必须检查所有可达前驱路径上的最近 MoveNext 接收者是否唯一。
        let mut agreed: Option<SemanticExpression> = None;
        for _hop in 0..32 {
            let Some(id) = pending.pop_front() else {
                break;
            };
            if !seen.insert(id) {
                continue;
            }
            let Some(predecessor) = blocks.get(&id) else {
                continue;
            };
            if let Some(receiver) = Self::last_move_next_in_block(predecessor, definitions) {
                match &agreed {
                    None => agreed = Some(receiver),
                    Some(existing) => {
                        if !Self::same_enumerator(existing, &receiver) {
                            return None;
                        }
                    }
                }
                continue;
            }
            if let Some(next) = predecessors.get(&id) {
                for predecessor_id in next {
                    pending.push_back(*predecessor_id);
                }
            }
        }
        agreed
    }

    fn last_move_next_in_block(
        block: &SemanticBlock,
        definitions: &Definitions,
    ) -> Option<SemanticExpression> {
        let mut found: Option<SemanticExpression> = None;
        for statement in block.statements.iter() {
            if let Some(receiver) =
                Self::try_move_next_receiver_statement(statement, Some(definitions))
            {
                if matches!(
                    receiver.kind,
                    SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
                ) {
                    found = Some(Self::peel_enumerator(&receiver));
                }
            }
        }
        found
    }

    fn try_move_next_polarity(
        condition: &SemanticExpression,
        definitions: &Definitions,
    ) -> Option<(SemanticExpression, bool)> {
        let value = Self::peel_conversion(condition);
        if let SemanticExpressionKind::Unary { operator, operand } = &value.kind {
            if matches!(operator.as_ref(), "!" | "not" | "lnot") {
                if let Some(enumerator) =
                    Self::try_move_next_receiver_expr(operand, Some(definitions))
                {
                    return Some((enumerator, false));
                }
            }
        }
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &value.kind
        {
            if matches!(operator.as_ref(), "==" | "eq" | "!=" | "ne") {
                if let Some(enumerator) = Self::try_move_next_receiver_expr(left, Some(definitions))
                {
                    if let Some(right_value) = SemanticConstants::try_int64(right) {
                        let equals_zero = right_value == 0;
                        let true_when_moving = if matches!(operator.as_ref(), "!=" | "ne") {
                            equals_zero
                        } else {
                            !equals_zero
                        };
                        return Some((enumerator, true_when_moving));
                    }
                }
                if let Some(enumerator) =
                    Self::try_move_next_receiver_expr(right, Some(definitions))
                {
                    if let Some(left_value) = SemanticConstants::try_int64(left) {
                        let equals_zero = left_value == 0;
                        let true_when_moving = if matches!(operator.as_ref(), "!=" | "ne") {
                            equals_zero
                        } else {
                            !equals_zero
                        };
                        return Some((enumerator, true_when_moving));
                    }
                }
            }
        }
        Self::try_move_next_receiver_expr(&Arc::new(value), Some(definitions))
            .map(|enumerator| (enumerator, true))
    }

    fn rewrite_idisposable_frame_loads(
        block: &SemanticBlock,
        enumerator: &SemanticExpression,
        definitions: &Definitions,
        frame_locals: &HashSet<i32>,
        blocks: &HashMap<i32, SemanticBlock>,
    ) -> (SemanticBlock, i32) {
        let mut folded: i32 = 0;
        let mut statements: Vec<SemanticStatement> = Vec::new();
        let mut rebound: HashSet<i32> = HashSet::new();
        let mut changed = false;
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                let peeled_value = Self::peel_conversion(value);
                let assign_view = SemanticStatement {
                    kind: statement.kind.clone(),
                    evidence: statement.evidence.clone(),
                };
                if Self::is_frame_pointer_load(
                    &peeled_value,
                    definitions,
                    frame_locals,
                    Some(block),
                    Some(blocks),
                ) && (Self::is_idisposable_binding(&assign_view)
                    || Self::local_used_as_dispose(block, target)
                    || Self::local_disposed_after_null_check(block, target, blocks))
                {
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: Arc::new(enumerator.clone()),
                        },
                        evidence: statement.evidence.clone(),
                    });
                    if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                        rebound.insert(*id);
                    }
                    folded += 1;
                    changed = true;
                    continue;
                }
            }

            if let SemanticStatementKind::Expression { value } = &statement.kind {
                if let SemanticExpressionKind::Call {
                    display_name,
                    method,
                    receiver: Some(receiver),
                    ..
                } = &value.kind
                {
                    let is_dispose = Self::is_dispose_name_named(
                        Some(display_name),
                        method.as_ref().map(|key| key.name.as_ref()),
                    );
                    let peeled_receiver = Self::peel_conversion(receiver);
                    let receiver_is_frame = Self::is_frame_pointer_load(
                        &peeled_receiver,
                        definitions,
                        frame_locals,
                        None,
                        None,
                    );
                    let receiver_is_rebound = matches!(&receiver.kind, SemanticExpressionKind::Local { id, .. }
                        if rebound.contains(id)
                            || Self::reaching_def_is_frame_load(receiver, block, blocks, definitions, frame_locals)
                            || Self::reaching_def_is_enumerator(receiver, enumerator, block, blocks));
                    if is_dispose && (receiver_is_frame || receiver_is_rebound) {
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Expression {
                                value: Arc::new(Self::dispose_call(
                                    enumerator,
                                    &statement.evidence,
                                )),
                            },
                            evidence: statement.evidence.clone(),
                        });
                        folded += 1;
                        changed = true;
                        continue;
                    }
                }
            }

            statements.push(statement.clone());
        }

        if changed {
            (
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(statements),
                    exception_successors: block.exception_successors.clone(),
                },
                folded,
            )
        } else {
            (block.clone(), folded)
        }
    }

    fn is_idisposable_binding(assign: &SemanticStatement) -> bool {
        let SemanticStatementKind::Assign { target, value } = &assign.kind else {
            return false;
        };
        if Self::is_idisposable_type(&target.ty) || Self::is_idisposable_type(&value.ty) {
            return true;
        }
        let cast_shaped = matches!(&value.kind, SemanticExpressionKind::Unary { operator, .. }
            if matches!(operator.as_ref(), "cast" | "as" | "conv")
                && Self::is_idisposable_type(&value.ty));
        let intrinsic_cast = matches!(&Self::peel_conversion(value).kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if matches!(name.as_ref(), "castclass" | "isinst" | "abi.return_cast")
                && Self::is_idisposable_type(&value.ty));
        cast_shaped || intrinsic_cast
    }

    fn is_idisposable_type(ty: &TypeConstraint) -> bool {
        managed_type_of(ty).is_some_and(|key| {
            matches!(
                key.name.as_ref(),
                "IDisposable" | "IEnumerator" | "IEnumerator`1"
            ) || key.name.contains("IEnumerator")
        })
    }

    fn is_dispose_name_named(display: Option<&str>, method: Option<&str>) -> bool {
        Self::is_dispose_name(display, method)
    }

    fn is_frame_pointer_load(
        expression: &SemanticExpression,
        definitions: &Definitions,
        frame_locals: &HashSet<i32>,
        block: Option<&SemanticBlock>,
        blocks: Option<&HashMap<i32, SemanticBlock>>,
    ) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &expression.kind
        else {
            return false;
        };
        let _ = access_width;
        if !matches!(name.as_ref(), "load.unknown" | "load.compound") || arguments.is_empty() {
            return false;
        }
        if Self::is_frame_cookie_load(&arguments[0], definitions, frame_locals) {
            return true;
        }
        if let Some((_, offset)) =
            Self::try_frame_slot_from_load(expression, definitions, frame_locals)
        {
            if offset != 0 {
                return true;
            }
        }
        if let Some((_, offset)) = Self::try_frame_slot(&arguments[0], definitions, frame_locals) {
            if offset != 0 {
                return true;
            }
        }
        if let (Some(block), Some(blocks)) = (block, blocks) {
            if Self::try_reaching_frame_address(
                &arguments[0],
                block,
                blocks,
                definitions,
                frame_locals,
            )
            .is_some_and(|offset| offset != 0)
            {
                return true;
            }
        }
        false
    }

    fn local_used_as_dispose(block: &SemanticBlock, target: &SemanticExpression) -> bool {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Expression { value } = &statement.kind {
                if let SemanticExpressionKind::Call {
                    display_name,
                    method,
                    receiver: Some(receiver),
                    ..
                } = &value.kind
                {
                    if Self::is_dispose_name_named(
                        Some(display_name),
                        method.as_ref().map(|key| key.name.as_ref()),
                    ) && Self::same_enumerator(
                        &Self::peel_enumerator(receiver),
                        &Self::peel_enumerator(target),
                    ) {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// foreach finally 的标准拆块：`x = load(slot); if (x == null) skip; x.Dispose()`。
    fn local_disposed_after_null_check(
        block: &SemanticBlock,
        target: &SemanticExpression,
        blocks: &HashMap<i32, SemanticBlock>,
    ) -> bool {
        if let Some(SemanticStatementKind::Branch { target_block }) =
            block.statements.last().map(|stmt| &stmt.kind)
        {
            return Self::goto_chain(*target_block, blocks, 4)
                .iter()
                .any(|item| Self::local_used_as_dispose(item, target));
        }
        let Some(last) = block.statements.last() else {
            return false;
        };
        let SemanticStatementKind::ConditionalBranch {
            condition,
            true_block,
            false_block,
        } = &last.kind
        else {
            return false;
        };
        let Some(null_is_true) = Self::is_null_check(condition, target) else {
            return false;
        };
        let dispose_arm = if null_is_true {
            *false_block
        } else {
            *true_block
        };
        blocks.get(&dispose_arm).is_some_and(|arm| {
            Self::local_used_as_dispose(arm, target)
                || Self::goto_chain(dispose_arm, blocks, 3)
                    .iter()
                    .any(|item| Self::local_used_as_dispose(item, target))
        })
    }

    fn is_null_check(condition: &SemanticExpression, target: &SemanticExpression) -> Option<bool> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "==" | "!=" | "eq" | "ne") {
            return None;
        }
        let peeled = Self::peel_enumerator(target);
        let other = if Self::same_enumerator(&Self::peel_enumerator(left), &peeled) {
            right.clone()
        } else if Self::same_enumerator(&Self::peel_enumerator(right), &peeled) {
            left.clone()
        } else {
            return None;
        };
        if !Self::is_null_like(&other) {
            return None;
        }
        Some(matches!(operator.as_ref(), "==" | "eq"))
    }

    fn is_null_like(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Constant { value, .. }
            if matches!(value, ConstValue::Null | ConstValue::I64(0) | ConstValue::U64(0) | ConstValue::I32(0) | ConstValue::U32(0)))
            || matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(), "Default" | "Uninitialized"))
    }

    fn is_frame_cookie_load(
        expression: &SemanticExpression,
        definitions: &Definitions,
        frame_locals: &HashSet<i32>,
    ) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if matches!(name.as_ref(), "load.unknown" | "load.compound"))
            && Self::try_frame_slot_from_load(expression, definitions, frame_locals)
                .is_some_and(|(_, offset)| offset != 0 && offset % ARM64_PAIR_STRIDE == 0)
    }

    fn try_recover_spilled_enumerator(
        expression: &SemanticExpression,
        spills: &[EnumeratorSpill],
        definitions: &Definitions,
        frame_locals: &HashSet<i32>,
        site: Option<&SpillReadSite>,
    ) -> Option<SemanticExpression> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "load.unknown" | "load.compound") || arguments.is_empty() {
            return None;
        }
        if let Some((frame_id, offset)) =
            Self::try_frame_slot_from_load(expression, definitions, frame_locals)
        {
            if let Some(enumerator) = Self::try_spill_at(spills, frame_id, offset, false, site) {
                return Some(enumerator);
            }
        }

        // load.unknown(load(fp, cookie)) / load.unknown(fp+inner)：cookie 是槽地址，再读一次才是 enumerator。
        if Self::is_zero_offset_load(expression) {
            if let Some(enumerator) =
                Self::try_cookie_peel(&arguments[0], spills, definitions, frame_locals)
            {
                return Some(enumerator);
            }
        }

        if Self::is_reference_enumerator_peel(expression) {
            let tracked: Vec<SemanticExpression> = spills
                .iter()
                .map(|spill| spill.enumerator.clone())
                .collect();
            if Self::is_tracked_enumerator(&arguments[0], &tracked, definitions, 0) {
                return Some(Self::peel_enumerator(&arguments[0]));
            }
        }
        None
    }

    fn is_zero_offset_load(expression: &SemanticExpression) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &expression.kind else {
            return false;
        };
        arguments.len() < 2
            || SemanticConstants::try_int64(&arguments[1]).is_none_or(|offset| offset == 0)
    }

    fn is_reference_enumerator_peel(expression: &SemanticExpression) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &expression.kind else {
            return false;
        };
        Self::is_zero_offset_load(expression)
            && matches!(
                Self::peel_enumerator(&arguments[0]).ty,
                TypeConstraint::ManagedReference { .. }
            )
    }

    fn try_spill_at(
        spills: &[EnumeratorSpill],
        frame_id: i32,
        offset: i64,
        cookie: bool,
        site: Option<&SpillReadSite>,
    ) -> Option<SemanticExpression> {
        let matching: Vec<&EnumeratorSpill> = spills
            .iter()
            .filter(|spill| {
                spill.frame_id == frame_id && spill.offset == offset && spill.cookie == cookie
            })
            .collect();
        if matching.is_empty() {
            return None;
        }
        if matching
            .iter()
            .all(|spill| Self::same_enumerator(&spill.enumerator, &matching[0].enumerator))
        {
            return Some(matching[0].enumerator.clone());
        }

        let site = site?;
        if matching.iter().any(|spill| spill.block < 0) {
            return None;
        }
        let dominates = |spill: &EnumeratorSpill, block: i32, index: usize| -> bool {
            if spill.block == block {
                (spill.index as usize) < index
            } else {
                site.dominators
                    .get(&block)
                    .is_some_and(|owners| owners.contains(&spill.block))
            }
        };
        let dominating: Vec<&EnumeratorSpill> = matching
            .iter()
            .copied()
            .filter(|spill| dominates(spill, site.block, site.index))
            .collect();
        let nearest = dominating.iter().copied().find(|candidate| {
            dominating.iter().all(|other| {
                std::ptr::eq(*other, *candidate)
                    || dominates(other, candidate.block, candidate.index as usize)
            })
        })?;
        for other in &matching {
            if !std::ptr::eq(*other, nearest)
                && !Self::same_enumerator(&other.enumerator, &nearest.enumerator)
                && Self::reaches_avoiding(other, site, nearest)
            {
                return None;
            }
        }
        Some(nearest.enumerator.clone())
    }

    /// 从 `from` 那次写出发、不经过 `barrier` 那次写，能否走到读的位置。
    fn reaches_avoiding(
        from: &EnumeratorSpill,
        site: &SpillReadSite,
        barrier: &EnumeratorSpill,
    ) -> bool {
        if from.block == site.block && (from.index as usize) < site.index {
            return !(barrier.block == site.block
                && (from.index as usize) < (barrier.index as usize)
                && (barrier.index as usize) < site.index);
        }
        if from.block == barrier.block && from.index < barrier.index {
            // 同块里那次写之后就是屏障：出块之前必经它。
            return false;
        }

        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: Vec<i32> = successors_of(&site.blocks, from.block);
        while let Some(id) = pending.pop() {
            if !seen.insert(id) {
                continue;
            }
            if id == barrier.block {
                continue;
            }
            if id == site.block {
                return true;
            }
            pending.extend(successors_of(&site.blocks, id));
        }
        false
    }

    fn try_cookie_peel(
        expression: &SemanticExpression,
        spills: &[EnumeratorSpill],
        definitions: &Definitions,
        frame_locals: &HashSet<i32>,
    ) -> Option<SemanticExpression> {
        if matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if matches!(name.as_ref(), "load.unknown" | "load.compound"))
        {
            if let Some((frame_id, offset)) =
                Self::try_frame_slot_from_load(expression, definitions, frame_locals)
            {
                if let Some(enumerator) = Self::try_spill_at(spills, frame_id, offset, true, None) {
                    return Some(enumerator);
                }
            }
        }
        let (frame_id, offset) = Self::try_frame_slot(expression, definitions, frame_locals)?;
        Self::try_spill_at(spills, frame_id, offset, false, None)
    }

    fn is_frame_slot(
        expression: &SemanticExpression,
        definitions: &Definitions,
        frame_locals: &HashSet<i32>,
    ) -> bool {
        Self::try_frame_slot(expression, definitions, frame_locals).is_some()
    }

    fn is_stack_slot(expression: &SemanticExpression) -> bool {
        Self::is_named_stack_pointer(expression)
            || FramePointerAddressFolding::is_lost_stack_allocation(expression)
            || FramePointerAddressFolding::is_frame_address(expression)
            || matches!(&expression.kind, SemanticExpressionKind::Binary { operator, left, right, .. }
                if matches!(operator.as_ref(), "+" | "add" | "-" | "sub")
                    && (Self::is_stack_slot(left) || Self::is_stack_slot(right)))
    }

    fn is_named_stack_pointer(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Local {
                preferred_name: Some(name),
                ..
            } => {
                name.eq_ignore_ascii_case("sp")
                    || name.eq_ignore_ascii_case("wsp")
                    || name.eq_ignore_ascii_case("fp")
                    || name.eq_ignore_ascii_case("x29")
            }
            SemanticExpressionKind::Unknown { reason, .. } => {
                reason.to_lowercase().contains("sp") || reason.to_lowercase().contains("x29")
            }
            _ => false,
        }
    }

    /// foreach 的 finally 会对栈上那份 enumerator 调 `Dispose`。
    fn fold_spilled_dispose(
        method: &SemanticMethod,
        spills: &[EnumeratorSpill],
        frame_locals: &HashSet<i32>,
    ) -> (SemanticMethod, i32) {
        let mut folded: i32 = 0;
        let unique = Self::unique_move_next_receiver(method);
        if unique.is_none() && spills.is_empty() {
            return (method.clone(), 0);
        }

        let definitions = SemanticDefinitions::collect(method);
        let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Expression { value } = &statement.kind {
                    if let Some(enumerator) = Self::try_spilled_dispose(
                        value,
                        unique.as_ref(),
                        spills,
                        &definitions,
                        frame_locals,
                    ) {
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Expression {
                                value: Arc::new(Self::dispose_call(
                                    &enumerator,
                                    &statement.evidence,
                                )),
                            },
                            evidence: statement.evidence.clone(),
                        });
                        folded += 1;
                        changed = true;
                        continue;
                    }
                }
                statements.push(statement.clone());
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(statements),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }
        if rewritten.is_empty() {
            (method.clone(), folded)
        } else {
            (keep_reachable(method, &rewritten), folded)
        }
    }

    fn try_spilled_dispose(
        expression: &SemanticExpression,
        unique: Option<&SemanticExpression>,
        spills: &[EnumeratorSpill],
        definitions: &Definitions,
        frame_locals: &HashSet<i32>,
    ) -> Option<SemanticExpression> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "call.unknown" | "call.indirect")
            || arguments.is_empty()
            || arguments.len() > 3
        {
            return None;
        }
        if arguments.iter().any(|argument| {
            matches!(&argument.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.starts_with("metadata.method:") || name.starts_with("metadata.candidate:"))
        }) {
            return None;
        }

        let address = &arguments[0];
        if let Some((frame_id, offset)) = Self::try_frame_slot(address, definitions, frame_locals) {
            if let Some(enumerator) = Self::try_spill_at(spills, frame_id, offset, false, None) {
                return Some(enumerator);
            }
        }
        if matches!(&address.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if matches!(name.as_ref(), "load.unknown" | "load.compound"))
        {
            if let Some((frame_id, offset)) =
                Self::try_frame_slot_from_load(address, definitions, frame_locals)
            {
                if let Some(enumerator) = Self::try_spill_at(spills, frame_id, offset, false, None)
                {
                    return Some(enumerator);
                }
            }
        }

        // 没有记到 store 时保持原来的「唯一 enumerator + 帧地址」启发式。
        if let Some(unique_expr) = unique {
            if spills.is_empty() && Self::is_enumerator_spill_address(address, unique_expr) {
                return Some(unique_expr.clone());
            }
        }
        None
    }

    fn is_enumerator_spill_address(
        expression: &SemanticExpression,
        enumerator: &SemanticExpression,
    ) -> bool {
        if Self::is_stack_slot(expression) {
            return true;
        }
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        {
            if matches!(operator.as_ref(), "+" | "add" | "-" | "sub") {
                let left_ok = SemanticConstants::try_int64(left).is_some()
                    && matches!(&right.kind, SemanticExpressionKind::Local { .. }
                        if !Self::same_enumerator(right, enumerator));
                let right_ok = SemanticConstants::try_int64(right).is_some()
                    && matches!(&left.kind, SemanticExpressionKind::Local { .. }
                        if !Self::same_enumerator(left, enumerator));
                return left_ok || right_ok;
            }
        }
        false
    }

    fn dispose_call(enumerator: &SemanticExpression, evidence: &EvidenceSet) -> SemanticExpression {
        let ty = match &enumerator.ty {
            TypeConstraint::ManagedValue { ty, .. } => ty.clone(),
            TypeConstraint::ManagedReference { ty: Some(key), .. } => key.clone(),
            _ => TypeKey::new("mscorlib.dll", "System", "IDisposable"),
        };
        SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(MethodKey::new(ty, "Dispose")),
                display_name: Arc::from("Dispose"),
                receiver: Some(Arc::new(enumerator.clone())),
                arguments: Arc::from(Vec::new()),
                dispatch: CallDispatch::Direct,
                parameter_types: Arc::from(Vec::new()),
                structure_return: None,
                inlined_accessor: khymics_core::ir::InlinedAccessorKind::None,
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
            ty: TypeConstraint::ManagedValue {
                ty: TypeKey::new("mscorlib.dll", "System", "Void"),
                evidence: evidence.clone(),
            },
            evidence: evidence.clone(),
        }
    }

    fn unique_move_next_receiver(method: &SemanticMethod) -> Option<SemanticExpression> {
        let receivers = Self::move_next_receivers(method);
        (receivers.len() == 1).then(|| receivers.into_iter().next().expect("one receiver"))
    }

    fn move_next_receivers(method: &SemanticMethod) -> Vec<SemanticExpression> {
        let mut found: Vec<SemanticExpression> = Vec::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let Some(receiver) = Self::try_move_next_receiver_statement(statement, None) else {
                continue;
            };
            if !matches!(
                receiver.kind,
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
            ) {
                continue;
            }
            let peeled = Self::peel_enumerator(&receiver);
            if found
                .iter()
                .any(|existing| Self::same_enumerator(existing, &peeled))
            {
                continue;
            }
            found.push(peeled);
        }
        found
    }

    fn add_get_enumerator_targets(
        method: &SemanticMethod,
        enumerators: &mut Vec<SemanticExpression>,
    ) {
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            if !matches!(
                target.kind,
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
            ) {
                continue;
            }
            let peeled_value = Self::peel_conversion(value);
            if let SemanticExpressionKind::Call {
                display_name,
                method: callee,
                ..
            } = &peeled_value.kind
            {
                if Self::is_get_enumerator(
                    Some(display_name),
                    callee.as_ref().map(|key| key.name.as_ref()),
                ) {
                    let peeled = Self::peel_enumerator(target);
                    if !enumerators
                        .iter()
                        .any(|existing| Self::same_enumerator(existing, &peeled))
                    {
                        enumerators.push(peeled);
                    }
                }
            }
        }
    }

    fn peel_enumerator(expression: &SemanticExpression) -> SemanticExpression {
        let peeled = Self::peel_conversion(expression);
        match &peeled.kind {
            SemanticExpressionKind::Unary { operand, .. } => Self::peel_enumerator(operand),
            _ => peeled,
        }
    }

    fn is_tracked_enumerator(
        expression: &SemanticExpression,
        enumerators: &[SemanticExpression],
        definitions: &Definitions,
        depth: usize,
    ) -> bool {
        if depth > 6 {
            return false;
        }
        let value = Self::peel_enumerator(expression);
        if enumerators
            .iter()
            .any(|enumerator| Self::same_enumerator(enumerator, &value))
        {
            return true;
        }
        let defined = SemanticDefinitions::deref(&Arc::new(value.clone()), definitions);
        if *defined != value
            && Self::is_tracked_enumerator(&defined, enumerators, definitions, depth + 1)
        {
            return true;
        }
        matches!(&defined.kind, SemanticExpressionKind::Call { display_name, method, .. }
            if Self::is_get_enumerator(Some(display_name), method.as_ref().map(|key| key.name.as_ref())))
    }

    fn try_parse_frame_store(
        arguments: &[SemanticExpression],
        name: &str,
    ) -> Option<(
        SemanticExpression,
        Option<SemanticExpression>,
        SemanticExpression,
        i64,
    )> {
        match (name, arguments.len()) {
            ("store.unknown", 3) => {
                let offset = SemanticConstants::try_int64(&arguments[2])?;
                Some((arguments[0].clone(), None, arguments[1].clone(), offset))
            }
            ("store.unknown", 2) => Some((arguments[0].clone(), None, arguments[1].clone(), 0)),
            ("store.compound", 4) => {
                let offset = SemanticConstants::try_int64(&arguments[3])?;
                Some((
                    arguments[0].clone(),
                    Some(arguments[1].clone()),
                    arguments[2].clone(),
                    offset,
                ))
            }
            ("store.compound", 3) => {
                if let Some(offset) = SemanticConstants::try_int64(&arguments[2]) {
                    if SemanticConstants::try_int64(&arguments[1]).is_none() {
                        return Some((arguments[0].clone(), None, arguments[1].clone(), offset));
                    }
                }
                Some((
                    arguments[0].clone(),
                    Some(arguments[1].clone()),
                    arguments[2].clone(),
                    0,
                ))
            }
            _ => None,
        }
    }

    /// 寄存器复用时按到达定义看当前这块之前最后一次地址赋值，各前驱必须一致。
    fn try_reaching_frame_address(
        address: &SemanticExpression,
        start: &SemanticBlock,
        blocks: &HashMap<i32, SemanticBlock>,
        definitions: &Definitions,
        frame_locals: &HashSet<i32>,
    ) -> Option<i64> {
        let SemanticExpressionKind::Local { id: local_id, .. } = &address.kind else {
            return None;
        };
        let mut predecessors: HashMap<i32, Vec<i32>> = HashMap::new();
        for block in blocks.values() {
            for successor in statement_successors(block) {
                predecessors.entry(successor).or_default().push(block.id);
            }
        }

        let mut unique: Option<i64> = None;
        let mut pending: VecDeque<i32> = VecDeque::new();
        let mut seen: HashSet<i32> = HashSet::from([start.id]);
        if let Some(roots) = predecessors.get(&start.id) {
            for id in roots {
                pending.push_back(*id);
            }
        }
        for _hop in 0..24 {
            let Some(id) = pending.pop_front() else {
                break;
            };
            if !seen.insert(id) {
                continue;
            }
            let Some(block) = blocks.get(&id) else {
                continue;
            };
            if let Some(value) = Self::last_assign_to(block, *local_id) {
                let reached = Self::try_frame_offset(&value, definitions, frame_locals)?;
                unique.get_or_insert(reached);
                continue;
            }
            if let Some(next) = predecessors.get(&id) {
                for predecessor in next {
                    pending.push_back(*predecessor);
                }
            }
        }
        unique.filter(|slot| *slot != 0)
    }

    fn last_assign_to(block: &SemanticBlock, local_id: i32) -> Option<SemanticExpression> {
        let mut found: Option<SemanticExpression> = None;
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                {
                    found = Some((**value).clone());
                }
            }
        }
        found
    }

    fn try_frame_offset(
        expression: &SemanticExpression,
        definitions: &Definitions,
        frame_locals: &HashSet<i32>,
    ) -> Option<i64> {
        let mut visited: HashSet<i32> = HashSet::new();
        let mut current = expression.clone();
        for _ in 0..16 {
            if let Some((_, offset)) = Self::try_frame_slot(&current, definitions, frame_locals) {
                if offset != 0 {
                    return Some(offset);
                }
            }
            if matches!(&current.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(), "load.unknown" | "load.compound"))
            {
                if let Some((_, offset)) =
                    Self::try_frame_slot_from_load(&current, definitions, frame_locals)
                {
                    if offset != 0 {
                        return Some(offset);
                    }
                }
            }
            // cookie 拆块：`x = load(fp,16); y = load(x)`，y 的到达定义仍是帧槽。
            if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &current.kind {
                if let Some(SemanticExpressionKind::Local { id: inner_id, .. }) =
                    arguments.first().map(|arg| &arg.kind)
                {
                    if visited.insert(*inner_id) {
                        if let Some(defined) = definitions.get(inner_id) {
                            current = (**defined).clone();
                            continue;
                        }
                    }
                }
            }
            break;
        }
        None
    }

    fn collect_frame_locals(method: &SemanticMethod) -> HashSet<i32> {
        let mut frames: HashSet<i32> = HashSet::new();
        let mut copies: Vec<(i32, i32)> = Vec::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind else {
                continue;
            };
            if Self::is_named_stack_pointer(value)
                || FramePointerAddressFolding::is_lost_stack_allocation(value)
                || FramePointerAddressFolding::is_frame_address(value)
                || Self::is_named_stack_pointer(target)
            {
                frames.insert(*target_id);
            }
            if let SemanticExpressionKind::Local { id: source_id, .. } = &value.kind {
                copies.push((*target_id, *source_id));
            }
        }
        loop {
            let mut changed = false;
            for (target, source) in &copies {
                if frames.contains(source) && frames.insert(*target) {
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        frames
    }

    fn canonical_frame(
        local_id: i32,
        definitions: &Definitions,
        frame_locals: &HashSet<i32>,
    ) -> i32 {
        let mut current = local_id;
        for _ in 0..8 {
            let Some(defined) = definitions.get(&current) else {
                return current;
            };
            let SemanticExpressionKind::Local { id: source_id, .. } = &defined.kind else {
                return current;
            };
            if !frame_locals.contains(source_id) || *source_id == current {
                return current;
            }
            current = *source_id;
        }
        current
    }

    fn try_frame_slot_from_load(
        expression: &SemanticExpression,
        definitions: &Definitions,
        frame_locals: &HashSet<i32>,
    ) -> Option<(i32, i64)> {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &expression.kind else {
            return None;
        };
        if !arguments.is_empty() {
            if arguments.len() >= 2 {
                if let Some(displacement) = SemanticConstants::try_int64(&arguments[1]) {
                    if let Some((frame_id, extra)) =
                        Self::try_frame_slot(&arguments[0], definitions, frame_locals)
                    {
                        return Some((frame_id, extra + displacement));
                    }
                }
            }
            return Self::try_frame_slot(&arguments[0], definitions, frame_locals);
        }
        None
    }

    fn try_frame_slot(
        expression: &SemanticExpression,
        definitions: &Definitions,
        frame_locals: &HashSet<i32>,
    ) -> Option<(i32, i64)> {
        Self::try_frame_slot_inner(expression, definitions, frame_locals, &mut HashSet::new())
    }

    fn try_frame_slot_inner(
        expression: &SemanticExpression,
        definitions: &Definitions,
        frame_locals: &HashSet<i32>,
        visited: &mut HashSet<i32>,
    ) -> Option<(i32, i64)> {
        let mut current = expression.clone();
        for _depth in 0..8 {
            if let SemanticExpressionKind::Binary { operator, .. } = &current.kind {
                if matches!(operator.as_ref(), "+" | "add" | "-" | "sub") {
                    if let Some((basis, displacement)) = Self::try_split_offset(&current) {
                        if let Some((frame_id, inner)) =
                            Self::try_frame_slot_inner(&basis, definitions, frame_locals, visited)
                        {
                            return Some((frame_id, inner + displacement));
                        }
                    }
                }
            }
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &current.kind
            {
                if matches!(
                    name.as_ref(),
                    "ptr.add" | "arm64.add" | "ptr.subtract" | "arm64.sub"
                ) && arguments.len() == 2
                {
                    if let Some(added) = SemanticConstants::try_int64(&arguments[1]) {
                        if let Some((frame_id, inner)) = Self::try_frame_slot_inner(
                            &arguments[0],
                            definitions,
                            frame_locals,
                            visited,
                        ) {
                            let delta = if matches!(name.as_ref(), "ptr.subtract" | "arm64.sub") {
                                -added
                            } else {
                                added
                            };
                            return Some((frame_id, inner + delta));
                        }
                    }
                }
            }

            if Self::is_named_stack_pointer(&current)
                || FramePointerAddressFolding::is_lost_stack_allocation(&current)
                || FramePointerAddressFolding::is_frame_address(&current)
            {
                let frame_id = match &current.kind {
                    SemanticExpressionKind::Local { id, .. } => {
                        Self::canonical_frame(*id, definitions, frame_locals)
                    }
                    _ => -1,
                };
                return Some((frame_id, 0));
            }

            let SemanticExpressionKind::Local { id: local_id, .. } = &current.kind else {
                return None;
            };
            if !visited.insert(*local_id) {
                return None;
            }
            let Some(defined) = definitions.get(local_id).cloned() else {
                if Self::is_named_stack_pointer(&current) || frame_locals.contains(local_id) {
                    return Some((
                        Self::canonical_frame(*local_id, definitions, frame_locals),
                        0,
                    ));
                }
                return None;
            };

            // fp+N 的派生局部仍在 frameLocals 里，不能当新的帧基（偏移 0）。
            if Self::is_address_arithmetic(&defined) {
                current = (*defined).clone();
                continue;
            }
            if FramePointerAddressFolding::is_lost_stack_allocation(&defined)
                || Self::is_named_stack_pointer(&defined)
                || Self::is_named_stack_pointer(&current)
                || frame_locals.contains(local_id)
            {
                return Some((
                    Self::canonical_frame(*local_id, definitions, frame_locals),
                    0,
                ));
            }
            current = (*defined).clone();
        }
        None
    }

    fn try_split_offset(expression: &SemanticExpression) -> Option<(SemanticExpression, i64)> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if let Some(raw_offset) = SemanticConstants::try_int64(right) {
            let offset = if matches!(operator.as_ref(), "-" | "sub") {
                -raw_offset
            } else {
                raw_offset
            };
            return Some(((**left).clone(), offset));
        }
        if matches!(operator.as_ref(), "+" | "add") {
            if let Some(offset) = SemanticConstants::try_int64(left) {
                return Some(((**right).clone(), offset));
            }
        }
        None
    }

    fn is_address_arithmetic(expression: &SemanticExpression) -> bool {
        (matches!(&expression.kind, SemanticExpressionKind::Binary { operator, .. }
            if matches!(operator.as_ref(), "+" | "add" | "-" | "sub"))
            && Self::try_split_offset(expression).is_some())
            || matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                if matches!(name.as_ref(), "ptr.add" | "arm64.add" | "ptr.subtract" | "arm64.sub")
                    && arguments.len() == 2)
    }

    fn same_enumerator(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Parameter { index: a, .. },
                SemanticExpressionKind::Parameter { index: b, .. },
            ) => a == b,
            _ => false,
        }
    }

    fn try_fold_current_expression(
        method: &SemanticMethod,
        expression: &SemanticExpression,
        enumerator: Option<&SemanticExpression>,
        pair_enumerator: Option<&SemanticExpression>,
        definitions: &Definitions,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<SemanticExpression> {
        let value = Self::peel_conversion(expression);
        if let Some((inner, lane)) = Self::try_pair_lane(&value) {
            if let Some(pair) = Self::pair_enumerator(enumerator, pair_enumerator, definitions) {
                // C# `IsStateMachineSlot(method, inner.Arguments[0])`：判的是读的基址
                // （d__ 实例），不是读本身——读的类型是元素类型，拿整条读去判恒假。
                let inner_base = match &inner.kind {
                    SemanticExpressionKind::RuntimeIntrinsic { arguments, .. }
                        if !arguments.is_empty() =>
                    {
                        &arguments[0]
                    }
                    _ => &inner,
                };
                if Self::is_state_machine_slot(method, inner_base)
                    || Self::is_enumerator_current_load(&inner, &pair, lookup)
                    || Self::is_loop_pair_load(&inner)
                {
                    let current = Self::current_call(
                        &pair,
                        &Self::pair_current_type(&pair, definitions, &expression.evidence),
                        &expression.evidence,
                    );
                    return Some(Self::pair_member(
                        current,
                        if lane == 0 { "Key" } else { "Value" },
                        expression.ty.clone(),
                        &expression.evidence,
                    ));
                }
            }
        }

        let enumerator = enumerator?;
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &value.kind else {
            return None;
        };
        if !matches!(name.as_ref(), "load.unknown" | "load.compound") {
            return None;
        }

        // foreach 协议：MoveNext 为真之后，从枚举器读出的那个值就是 Current。
        // C# 判 `load.Arguments[0]`（§TryFoldCurrentExpression）：状态机先把 Current
        // store 进 d__ 字段再 load 回来，基址是状态机实例，读的类型却是元素类型。
        let load_base = match &value.kind {
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } if !arguments.is_empty() => {
                &arguments[0]
            }
            _ => &value,
        };
        if Self::is_state_machine_slot(method, load_base)
            || Self::is_enumerator_current_load(&value, enumerator, lookup)
        {
            return Some(Self::current_call(
                enumerator,
                &Self::current_type_of(enumerator, &expression.ty, definitions, lookup),
                &expression.evidence,
            ));
        }
        None
    }

    fn try_pair_lane(expression: &SemanticExpression) -> Option<(SemanticExpression, i64)> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() != "load.compound_part" || arguments.len() != 2 {
            return None;
        }
        let lane = SemanticConstants::try_int64(&arguments[1])?;
        if !matches!(lane, 0 | 1) {
            return None;
        }
        let host = Self::peel_conversion(&arguments[0]);
        if !matches!(&host.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
            if matches!(name.as_ref(), "load.compound" | "load.unknown") && !arguments.is_empty())
        {
            return None;
        }
        Some((host, lane))
    }

    fn is_loop_pair_load(load: &SemanticExpression) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &load.kind else {
            return false;
        };
        !arguments.is_empty()
            && matches!(
                arguments[0].kind,
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
            )
            && (arguments.len() < 2 || SemanticConstants::try_int64(&arguments[1]).is_some())
            && !Self::is_current_extract(&arguments[0])
    }

    fn pair_enumerator(
        enumerator: Option<&SemanticExpression>,
        pair_fallback: Option<&SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<SemanticExpression> {
        if let Some(enumerator) = enumerator {
            if Self::is_dictionary_pair_enumerator(enumerator, definitions) {
                return Some(enumerator.clone());
            }
        }
        pair_fallback
            .filter(|fallback| Self::is_dictionary_pair_enumerator(fallback, definitions))
            .cloned()
    }

    fn unique_pair_enumerator(
        method: &SemanticMethod,
        definitions: &Definitions,
    ) -> Option<SemanticExpression> {
        let mut found: Option<SemanticExpression> = None;
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let Some(receiver) = Self::try_move_next_receiver_statement(statement, None) else {
                continue;
            };
            if !matches!(
                receiver.kind,
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
            ) {
                continue;
            }
            if !Self::is_dictionary_pair_enumerator(&receiver, definitions) {
                continue;
            }
            match &found {
                None => found = Some(receiver),
                Some(existing) => {
                    if !Self::same_enumerator(existing, &receiver) {
                        return None;
                    }
                }
            }
        }
        found
    }

    fn is_dictionary_pair_enumerator(
        enumerator: &SemanticExpression,
        definitions: &Definitions,
    ) -> bool {
        if let Some(ty) = managed_type_of(&enumerator.ty) {
            if ty.generic_arguments.len() == 2
                || WellKnownBclMembers::is_dictionary(&ty)
                || ty.name.contains("Dictionary")
            {
                return true;
            }
        }
        let source = SemanticDefinitions::deref(&Arc::new(enumerator.clone()), definitions);
        if let SemanticExpressionKind::Call {
            display_name,
            method,
            receiver: Some(receiver),
            ..
        } = &source.kind
        {
            if Self::is_get_enumerator(
                Some(display_name),
                method.as_ref().map(|key| key.name.as_ref()),
            ) {
                if let Some(collection) = Self::collection_type(receiver, definitions) {
                    return collection.generic_arguments.len() == 2;
                }
            }
        }
        false
    }

    fn peel_conversion(expression: &SemanticExpression) -> SemanticExpression {
        let mut current = expression.clone();
        loop {
            match &current.kind {
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(
                    name.as_ref(),
                    "abi.return_cast" | "castclass" | "isinst" | "unbox"
                ) && !arguments.is_empty() =>
                {
                    current = arguments[0].clone();
                }
                SemanticExpressionKind::Call {
                    display_name,
                    arguments,
                    ..
                } if matches!(display_name.as_ref(), "Cast" | "Castclass")
                    && arguments.len() == 1 =>
                {
                    current = arguments[0].clone();
                }
                _ => return current,
            }
        }
    }

    fn pair_current_type(
        enumerator: &SemanticExpression,
        definitions: &Definitions,
        evidence: &EvidenceSet,
    ) -> TypeConstraint {
        let mut args: Vec<TypeKey> = managed_type_of(&enumerator.ty)
            .map(|ty| ty.generic_arguments.to_vec())
            .unwrap_or_default();
        if args.is_empty() {
            let source = SemanticDefinitions::deref(&Arc::new(enumerator.clone()), definitions);
            if let SemanticExpressionKind::Call {
                receiver: Some(receiver),
                ..
            } = &source.kind
            {
                if let Some(collection) = Self::collection_type(receiver, definitions) {
                    if collection.generic_arguments.len() == 2 {
                        args = collection.generic_arguments.to_vec();
                    }
                }
            }
        }
        let kvp = if args.len() == 2 {
            let mut key = key_value_pair_type();
            key.generic_arguments = Arc::from(args);
            key
        } else {
            key_value_pair_type()
        };
        TypeConstraint::ManagedValue {
            ty: kvp,
            evidence: evidence.clone(),
        }
    }

    fn pair_member(
        current: SemanticExpression,
        member: &str,
        ty: TypeConstraint,
        evidence: &EvidenceSet,
    ) -> SemanticExpression {
        let owner = managed_type_of(&current.ty).unwrap_or_else(key_value_pair_type);
        SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(MethodKey::new(owner, format!("get_{member}"))),
                display_name: Arc::from(format!("get_{member}")),
                receiver: Some(Arc::new(current)),
                arguments: Arc::from(Vec::new()),
                dispatch: CallDispatch::Direct,
                parameter_types: Arc::from(Vec::new()),
                structure_return: None,
                inlined_accessor: khymics_core::ir::InlinedAccessorKind::None,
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
            ty,
            evidence: evidence.clone(),
        }
    }

    fn is_enumerator_current_load(
        load: &SemanticExpression,
        enumerator: &SemanticExpression,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &load.kind
        else {
            return false;
        };
        let _ = name;
        if arguments.is_empty() {
            return false;
        }
        if Self::same_enumerator(&arguments[0], enumerator) {
            // 对枚举器自身的整颗解引用不是读 `_current`。
            if let (
                TypeConstraint::ManagedValue { ty: load_key, .. },
                TypeConstraint::ManagedValue { ty: enum_key, .. },
            ) = (&load.ty, &enumerator.ty)
            {
                if TypeKey::same_definition(load_key, enum_key) {
                    return false;
                }
            }
            if arguments.len() < 2 {
                return Self::current_field_offset(enumerator, lookup) == Some(0);
            }
            let Some(offset) = SemanticConstants::try_int64(&arguments[1]) else {
                return false;
            };
            return match Self::current_field_offset(enumerator, lookup) {
                Some(current) => offset == current,
                None => offset != 0,
            };
        }

        matches!(&arguments[0].kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments: add_args, .. }
            if matches!(name.as_ref(), "ptr.add" | "arm64.add")
                && add_args.len() == 2
                && Self::same_enumerator(&add_args[0], enumerator)
                && SemanticConstants::try_int64(&add_args[1]).is_some_and(|displacement| displacement != 0))
            && arguments.len() >= 1
    }

    fn current_field_offset(
        enumerator: &SemanticExpression,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<i64> {
        let TypeConstraint::ManagedValue { ty, .. } = &enumerator.ty else {
            return None;
        };
        let fields = lookup?.value_type_instance_fields(ty, None)?;
        fields
            .iter()
            .find(|field| field.key.name.to_lowercase().contains("current"))
            .map(|field| field.offset as i64)
    }

    fn current_call(
        enumerator: &SemanticExpression,
        ty: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> SemanticExpression {
        let method = match &enumerator.ty {
            TypeConstraint::ManagedValue { ty, .. } => {
                Some(MethodKey::new(ty.clone(), "get_Current"))
            }
            TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                Some(MethodKey::new(key.clone(), "get_Current"))
            }
            _ => None,
        };
        SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method,
                display_name: Arc::from("get_Current"),
                receiver: Some(Arc::new(enumerator.clone())),
                arguments: Arc::from(Vec::new()),
                dispatch: CallDispatch::Direct,
                parameter_types: Arc::from(Vec::new()),
                structure_return: None,
                inlined_accessor: khymics_core::ir::InlinedAccessorKind::None,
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
            ty: ty.clone(),
            evidence: evidence.clone(),
        }
    }

    /// `List<T>.GetEnumerator()` 的返回值类型恢复（共享泛型实例常把声明类型留在裸 `List\`1` 上）。
    fn instantiate_enumerators(method: &SemanticMethod) -> SemanticMethod {
        let definitions = SemanticDefinitions::collect(method);
        let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                let next = Self::rewrite_enumerator_statement(statement, &definitions);
                changed |= next != *statement;
                statements.push(next);
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(statements),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }
        if rewritten.is_empty() {
            method.clone()
        } else {
            keep_reachable(method, &rewritten)
        }
    }

    fn rewrite_enumerator_statement(
        statement: &SemanticStatement,
        definitions: &Definitions,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                let new_value = Self::rewrite_enumerator_expression(value, definitions);
                if let SemanticExpressionKind::Local { .. } = &target.kind {
                    if let SemanticExpressionKind::Call {
                        display_name,
                        method: callee,
                        ..
                    } = &new_value.kind
                    {
                        if Self::is_get_enumerator(
                            Some(display_name),
                            callee.as_ref().map(|key| key.name.as_ref()),
                        ) {
                            let mut new_target = (**target).clone();
                            new_target.ty = new_value.ty.clone();
                            return SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: Arc::new(new_target),
                                    value: new_value,
                                },
                                evidence: statement.evidence.clone(),
                            };
                        }
                    }
                }
                SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: Self::rewrite_enumerator_expression(target, definitions),
                        value: new_value.clone(),
                    },
                    evidence: statement.evidence.clone(),
                }
            }
            SemanticStatementKind::Expression { value } => SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: Self::rewrite_enumerator_expression(value, definitions),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Return { value } => SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: value
                        .as_ref()
                        .map(|item| Self::rewrite_enumerator_expression(item, definitions)),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => SemanticStatement {
                kind: SemanticStatementKind::Throw {
                    value: Self::rewrite_enumerator_expression(value, definitions),
                    runtime_raised: *runtime_raised,
                    is_rethrow: *is_rethrow,
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => SemanticStatement {
                kind: SemanticStatementKind::ConditionalBranch {
                    condition: Self::rewrite_enumerator_expression(condition, definitions),
                    true_block: *true_block,
                    false_block: *false_block,
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                value_count,
                zero_from,
            } => SemanticStatement {
                kind: SemanticStatementKind::StoreIntrinsic {
                    name: name.clone(),
                    arguments: Self::rewrite_enumerator_arguments(arguments, definitions),
                    access_width: *access_width,
                    value_count: *value_count,
                    zero_from: *zero_from,
                },
                evidence: statement.evidence.clone(),
            },
            _ => statement.clone(),
        }
    }

    fn rewrite_enumerator_arguments(
        arguments: &[SemanticExpression],
        definitions: &Definitions,
    ) -> Arc<[SemanticExpression]> {
        Arc::from(
            arguments
                .iter()
                .map(|argument| {
                    (*Self::rewrite_enumerator_expression(&Arc::new(argument.clone()), definitions))
                        .clone()
                })
                .collect::<Vec<_>>(),
        )
    }

    fn rewrite_enumerator_expression(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Arc<SemanticExpression> {
        let current: Arc<SemanticExpression> = match &expression.kind {
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::Call {
                    receiver: slot_r,
                    arguments: slot_a,
                    ..
                } = &mut rebuilt.kind
                {
                    *slot_r = receiver
                        .as_ref()
                        .map(|item| Self::rewrite_enumerator_expression(item, definitions));
                    *slot_a = Self::rewrite_enumerator_arguments(arguments, definitions);
                }
                Arc::new(rebuilt)
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::NewObject {
                    arguments: args, ..
                } = &mut rebuilt.kind
                {
                    *args = Self::rewrite_enumerator_arguments(arguments, definitions);
                }
                Arc::new(rebuilt)
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::Binary {
                    left: l, right: r, ..
                } = &mut rebuilt.kind
                {
                    *l = Self::rewrite_enumerator_expression(left, definitions);
                    *r = Self::rewrite_enumerator_expression(right, definitions);
                }
                Arc::new(rebuilt)
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::Unary { operand: slot, .. } = &mut rebuilt.kind {
                    *slot = Self::rewrite_enumerator_expression(operand, definitions);
                }
                Arc::new(rebuilt)
            }
            SemanticExpressionKind::Field { receiver, .. } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::Field { receiver: slot, .. } = &mut rebuilt.kind {
                    *slot = receiver
                        .as_ref()
                        .map(|item| Self::rewrite_enumerator_expression(item, definitions));
                }
                Arc::new(rebuilt)
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    arguments: args, ..
                } = &mut rebuilt.kind
                {
                    *args = Self::rewrite_enumerator_arguments(arguments, definitions);
                }
                Arc::new(rebuilt)
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::ArrayElement {
                    array: a,
                    index: i,
                    second: s,
                    ..
                } = &mut rebuilt.kind
                {
                    *a = Self::rewrite_enumerator_expression(array, definitions);
                    *i = Self::rewrite_enumerator_expression(index, definitions);
                    *s = second
                        .as_ref()
                        .map(|item| Self::rewrite_enumerator_expression(item, definitions));
                }
                Arc::new(rebuilt)
            }
            _ => expression.clone(),
        };

        if let SemanticExpressionKind::Call {
            display_name,
            method,
            receiver: Some(receiver),
            ..
        } = &current.kind
        {
            if Self::is_get_enumerator(
                Some(display_name),
                method.as_ref().map(|key| key.name.as_ref()),
            ) {
                if let Some(collection) = Self::collection_type(receiver, definitions) {
                    if collection.is_constructed() {
                        return Arc::new(Self::instantiate_get_enumerator(&current, &collection));
                    }
                }
            }
        }
        current
    }

    fn instantiate_get_enumerator(
        getter: &SemanticExpression,
        collection: &TypeKey,
    ) -> SemanticExpression {
        let mut rebuilt = getter.clone();
        if let SemanticExpressionKind::Call { method: slot_m, .. } = &mut rebuilt.kind {
            if let Some(key) = slot_m.as_ref() {
                if TypeKey::same_definition(&key.declaring_type, collection) {
                    let mut new_key = key.clone();
                    new_key.declaring_type = collection.clone();
                    *slot_m = Some(new_key);
                }
            }
        }
        rebuilt.ty = Self::enumerator_type(getter, collection);
        rebuilt
    }

    fn enumerator_type(getter: &SemanticExpression, collection: &TypeKey) -> TypeConstraint {
        let existing = managed_type_of(&getter.ty);
        // 集合的实参只在枚举器与集合同元数时照抄。
        if let Some(declared) = &existing {
            if Self::looks_like_enumerator_name(&declared.name) {
                if let Some(arity) = Self::generic_arity(&declared.name) {
                    if arity != collection.generic_arguments.len() as i32 {
                        return getter.ty.clone();
                    }
                }
            }
        }
        let key = match &existing {
            Some(found) if Self::looks_like_enumerator_name(&found.name) => {
                let mut replaced = found.clone();
                replaced.generic_arguments = collection.generic_arguments.clone();
                replaced
            }
            _ => {
                let mut key = TypeKey::new(
                    collection.assembly.clone(),
                    collection.namespace.clone(),
                    Self::enumerator_type_name(&collection.name),
                );
                key.generic_arguments = collection.generic_arguments.clone();
                key
            }
        };
        if matches!(getter.ty, TypeConstraint::ManagedReference { .. }) {
            TypeConstraint::ManagedReference {
                ty: Some(key),
                evidence: getter.evidence.clone(),
            }
        } else {
            TypeConstraint::ManagedValue {
                ty: key,
                evidence: getter.evidence.clone(),
            }
        }
    }

    /// 名字里写着的元数（`IEnumerator\`1` → 1）；没写反引号时为空。
    fn generic_arity(name: &str) -> Option<i32> {
        let tick = name.rfind('`')?;
        if tick == 0 {
            return None;
        }
        name[tick + 1..].parse::<i32>().ok()
    }

    fn enumerator_type_name(collection_name: &str) -> String {
        let stem = match collection_name.find('`') {
            Some(tick) => &collection_name[..tick],
            None => collection_name,
        };
        format!("{stem}.Enumerator")
    }

    fn looks_like_enumerator_name(name: &str) -> bool {
        name.contains("Enumerator")
    }

    fn current_type_of(
        enumerator: &SemanticExpression,
        fallback: &TypeConstraint,
        definitions: &Definitions,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> TypeConstraint {
        if let Some(from_enumerator) = Self::collection_element_of_type(&enumerator.ty) {
            return Self::element_constraint(&from_enumerator, &enumerator.evidence, lookup);
        }
        let source = SemanticDefinitions::deref(&Arc::new(enumerator.clone()), definitions);
        if let SemanticExpressionKind::Call {
            display_name,
            method,
            receiver: Some(receiver),
            ..
        } = &source.kind
        {
            if Self::is_get_enumerator(
                Some(display_name),
                method.as_ref().map(|key| key.name.as_ref()),
            ) {
                if let Some(collection) = Self::collection_type(receiver, definitions) {
                    if let Some(from_collection) = Self::collection_element_of_key(&collection) {
                        return Self::element_constraint(
                            &from_collection,
                            &enumerator.evidence,
                            lookup,
                        );
                    }
                }
            }
        }
        fallback.clone()
    }

    fn collection_type(
        receiver: &SemanticExpression,
        definitions: &Definitions,
    ) -> Option<TypeKey> {
        let current = SemanticDefinitions::deref(&Arc::new(receiver.clone()), definitions);
        match &current.kind {
            SemanticExpressionKind::NewObject { object_type, .. }
                if object_type.is_constructed() =>
            {
                Some(object_type.clone())
            }
            _ => match &current.ty {
                TypeConstraint::ManagedReference { ty: Some(key), .. } if key.is_constructed() => {
                    Some(key.clone())
                }
                TypeConstraint::ManagedValue { ty, .. } if ty.is_constructed() => Some(ty.clone()),
                _ => None,
            },
        }
    }

    fn collection_element_of_type(ty: &TypeConstraint) -> Option<TypeKey> {
        if let Some(element) = ManagedArrayType::try_element(ty) {
            return managed_type_of(&element);
        }
        let key = managed_type_of(ty)?;
        (key.generic_arguments.len() == 1).then(|| key.generic_arguments[0].clone())
    }

    fn collection_element_of_key(ty: &TypeKey) -> Option<TypeKey> {
        if ty.name.ends_with("[]") && ty.name.len() > 2 {
            let mut element = ty.clone();
            element.name = Arc::from(&ty.name[..ty.name.len() - 2]);
            element.generic_arguments = Arc::from(Vec::new());
            return Some(element);
        }
        (ty.generic_arguments.len() == 1).then(|| ty.generic_arguments[0].clone())
    }

    /// 元素类型的约束：值类型元素是值本身，引用类型元素是引用。
    fn element_constraint(
        element: &TypeKey,
        evidence: &EvidenceSet,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> TypeConstraint {
        if lookup.is_some_and(|lk| lk.is_value_type(element, None) == Some(true)) {
            TypeConstraint::ManagedValue {
                ty: element.clone(),
                evidence: evidence.clone(),
            }
        } else {
            TypeConstraint::ManagedReference {
                ty: Some(element.clone()),
                evidence: evidence.clone(),
            }
        }
    }

    /// GetEnumerator 的类型更新之后，MoveNext / Dispose / Current 上还挂着旧局部：全部改成带 T 的枚举器类型。
    fn retype_enumerator_locals(
        method: &SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        let mut types: HashMap<i32, TypeConstraint> = HashMap::new();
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
            if let SemanticExpressionKind::Call {
                display_name,
                method: callee,
                ..
            } = &value.kind
            {
                if Self::is_get_enumerator(
                    Some(display_name),
                    callee.as_ref().map(|key| key.name.as_ref()),
                ) && managed_type_of(&value.ty).is_some_and(|ty| ty.is_constructed())
                {
                    types.insert(*id, value.ty.clone());
                }
            }
        }
        if types.is_empty() {
            return method.clone();
        }

        SemanticExpressionMap::map_method(method, &|expression| match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => match types.get(id) {
                Some(ty) if *ty != expression.ty => {
                    let mut rebuilt = (*expression).clone();
                    rebuilt.ty = ty.clone();
                    Arc::new(rebuilt)
                }
                _ => expression,
            },
            SemanticExpressionKind::Call { .. } => {
                let specialized = Self::specialize_enumerator_member(&expression, lookup);
                Arc::new(Self::redirect_pair_field_call(&specialized, lookup))
            }
            _ => expression,
        })
    }

    /// 枚举器局部换成带实参的类型之后，`get_Value` 还停在 `object`：按引用类型写回。
    fn specialize_enumerator_member(
        call: &SemanticExpression,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticExpression {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver: Some(receiver),
            ..
        } = &call.kind
        else {
            return call.clone();
        };
        let Some(owner) = managed_type_of(&receiver.ty) else {
            return call.clone();
        };
        if !owner.is_constructed() || owner.generic_arguments.is_empty() {
            return call.clone();
        }
        let name = method
            .as_ref()
            .map(|key| key.name.as_ref())
            .unwrap_or(display_name.as_ref());

        // Dictionary 的 ValueCollection / KeyCollection 枚举器也带两个实参，但 Current 是值 / 键，不是一对。
        if name == "get_Current"
            && owner.generic_arguments.len() == 2
            && nested_in(&owner, "ValueCollection")
        {
            let element = &owner.generic_arguments[1];
            if Self::is_object_type(element) {
                return call.clone();
            }
            let mut rebuilt = call.clone();
            rebuilt.ty = Self::element_constraint(element, &call.evidence, lookup);
            return rebuilt;
        }
        if name == "get_Current"
            && owner.generic_arguments.len() == 2
            && nested_in(&owner, "KeyCollection")
        {
            let element = &owner.generic_arguments[0];
            if Self::is_object_type(element) {
                return call.clone();
            }
            let mut rebuilt = call.clone();
            rebuilt.ty = Self::element_constraint(element, &call.evidence, lookup);
            return rebuilt;
        }
        if name == "get_Current"
            && owner.generic_arguments.len() >= 2
            && owner.name.contains("Enumerator")
        {
            let mut kvp = TypeKey::new(
                "mscorlib.dll",
                "System.Collections.Generic",
                KEY_VALUE_PAIR_NAME,
            );
            kvp.generic_arguments = owner.generic_arguments.clone();
            let pair = TypeConstraint::ManagedValue {
                ty: kvp,
                evidence: call.evidence.clone(),
            };
            if call.ty == pair {
                return call.clone();
            }
            let mut rebuilt = call.clone();
            rebuilt.ty = pair;
            return rebuilt;
        }

        let element: Option<TypeKey> = match name {
            "get_Value" if owner.generic_arguments.len() >= 2 => {
                Some(owner.generic_arguments[owner.generic_arguments.len() - 1].clone())
            }
            "get_Current"
                if owner.generic_arguments.len() == 1 && owner.name.contains("Enumerator") =>
            {
                Some(owner.generic_arguments[0].clone())
            }
            _ => None,
        };
        let Some(element) = element else {
            return call.clone();
        };
        if Self::is_object_type(&element) {
            return call.clone();
        }
        let ty = Self::element_constraint(&element, &call.evidence, lookup);
        if call.ty == ty {
            call.clone()
        } else {
            let mut rebuilt = call.clone();
            rebuilt.ty = ty;
            rebuilt
        }
    }

    fn redirect_embedded_pair_calls(
        method: &SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        SemanticExpressionMap::map_method(method, &|expression| {
            if matches!(expression.kind, SemanticExpressionKind::Call { .. }) {
                Arc::new(Self::redirect_pair_field_call(&expression, lookup))
            } else {
                expression
            }
        })
    }

    /// 值类型当 `this` 传的是字段地址。Key 在 0 偏移，所以 `Int32.ToString(&pair)` 和 `pair` 地址相同。
    fn redirect_pair_field_call(
        expression: &SemanticExpression,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticExpression {
        let SemanticExpressionKind::Call {
            method: Some(callee_key),
            receiver: Some(receiver),
            display_name,
            ..
        } = &expression.kind
        else {
            return expression.clone();
        };
        if matches!(callee_key.name.as_ref(), "get_Key" | "get_Value") {
            return expression.clone();
        }
        let _ = display_name;
        let Some(owner) = managed_type_of(&receiver.ty) else {
            return expression.clone();
        };
        if owner.name.as_ref() != KEY_VALUE_PAIR_NAME || owner.generic_arguments.len() != 2 {
            return expression.clone();
        }
        if !TypeKey::same_definition(&callee_key.declaring_type, &owner.generic_arguments[0]) {
            return expression.clone();
        }
        let key_call = SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(MethodKey::new(owner.clone(), "get_Key")),
                display_name: Arc::from("get_Key"),
                receiver: Some(receiver.clone()),
                arguments: Arc::from(Vec::new()),
                dispatch: CallDispatch::Direct,
                parameter_types: Arc::from(Vec::new()),
                structure_return: None,
                inlined_accessor: khymics_core::ir::InlinedAccessorKind::None,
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
            ty: Self::primitive_or_reference(
                &owner.generic_arguments[0],
                &expression.evidence,
                lookup,
            ),
            evidence: expression.evidence.clone(),
        };
        let mut rebuilt = expression.clone();
        if let SemanticExpressionKind::Call { receiver: slot, .. } = &mut rebuilt.kind {
            *slot = Some(Arc::new(key_call));
        }
        rebuilt
    }

    fn primitive_or_reference(
        ty: &TypeKey,
        evidence: &EvidenceSet,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> TypeConstraint {
        if ty.namespace.as_ref() == "System" {
            let integer =
                |width: i32, signedness: Signedness, is_character: bool| TypeConstraint::Integer {
                    width,
                    signedness,
                    evidence: evidence.clone(),
                    is_character,
                    is_zero_literal: false,
                };
            let primitive = match ty.name.as_ref() {
                "Boolean" => Some(integer(1, Signedness::Unsigned, false)),
                "Byte" => Some(integer(8, Signedness::Unsigned, false)),
                "SByte" => Some(integer(8, Signedness::Signed, false)),
                "Int16" => Some(integer(16, Signedness::Signed, false)),
                "UInt16" => Some(integer(16, Signedness::Unsigned, false)),
                "Int32" => Some(integer(32, Signedness::Signed, false)),
                "UInt32" => Some(integer(32, Signedness::Unsigned, false)),
                "Int64" => Some(integer(64, Signedness::Signed, false)),
                "UInt64" => Some(integer(64, Signedness::Unsigned, false)),
                "Single" => Some(TypeConstraint::Float {
                    width: 32,
                    evidence: evidence.clone(),
                }),
                "Double" => Some(TypeConstraint::Float {
                    width: 64,
                    evidence: evidence.clone(),
                }),
                "Char" => Some(integer(16, Signedness::Unsigned, true)),
                _ => None,
            };
            if let Some(primitive) = primitive {
                return primitive;
            }
        }
        Self::element_constraint(ty, evidence, lookup)
    }

    fn move_next_true_blocks(method: &SemanticMethod) -> HashMap<i32, SemanticExpression> {
        let blocks: HashMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let mut targets: HashMap<i32, SemanticExpression> = HashMap::new();
        for block in &method.blocks {
            // C# `block.Statements.LastOrDefault()` tolerates empty blocks
            // (lowering/DCE can leave a block with no statements); skip those.
            let Some(last) = block.statements.last() else {
                continue;
            };
            let SemanticStatementKind::ConditionalBranch { true_block, .. } = &last.kind else {
                continue;
            };
            let Some(receiver) = Self::try_move_next_receiver_statement(last, None) else {
                continue;
            };
            if !matches!(
                receiver.kind,
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
            ) {
                continue;
            }
            targets.insert(Self::follow(*true_block, &blocks), receiver);
        }
        targets
    }

    fn follow(start: i32, blocks: &HashMap<i32, SemanticBlock>) -> i32 {
        let mut current = start;
        let mut seen: HashSet<i32> = HashSet::new();
        while seen.insert(current) {
            let Some(block) = blocks.get(&current) else {
                return start;
            };
            let non_branch = block
                .statements
                .iter()
                .any(|statement| !matches!(statement.kind, SemanticStatementKind::Branch { .. }));
            if non_branch {
                return current;
            }
            match block.statements.last().map(|stmt| &stmt.kind) {
                Some(SemanticStatementKind::Branch { target_block }) => current = *target_block,
                _ => return current,
            }
        }
        start
    }

    fn try_move_next_receiver_statement(
        statement: &SemanticStatement,
        definitions: Option<&Definitions>,
    ) -> Option<SemanticExpression> {
        let condition: Option<&Arc<SemanticExpression>> = match &statement.kind {
            SemanticStatementKind::ConditionalBranch { condition, .. } => Some(condition),
            SemanticStatementKind::Expression { value } => Some(value),
            SemanticStatementKind::Assign { value, .. } => Some(value),
            _ => None,
        };
        let condition = condition?;
        Self::try_move_next_receiver_expr(condition, definitions)
    }

    fn try_move_next_receiver_expr(
        expression: &Arc<SemanticExpression>,
        definitions: Option<&Definitions>,
    ) -> Option<SemanticExpression> {
        Self::try_move_next_receiver_inner(expression, definitions, &mut HashSet::new(), 0)
    }

    fn try_move_next_receiver_inner(
        expression: &Arc<SemanticExpression>,
        definitions: Option<&Definitions>,
        visited: &mut HashSet<i32>,
        depth: usize,
    ) -> Option<SemanticExpression> {
        if depth > 16 {
            return None;
        }
        match &expression.kind {
            SemanticExpressionKind::Call {
                display_name,
                method,
                receiver: Some(receiver),
                ..
            } if Self::is_move_next(
                Some(display_name),
                method.as_ref().map(|key| key.name.as_ref()),
            ) =>
            {
                Some((**receiver).clone())
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::try_move_next_receiver_inner(left, definitions, visited, depth + 1).or_else(
                    || Self::try_move_next_receiver_inner(right, definitions, visited, depth + 1),
                )
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                Self::try_move_next_receiver_inner(operand, definitions, visited, depth + 1)
            }
            SemanticExpressionKind::Local { id, .. } => {
                if !visited.insert(*id) {
                    return None;
                }
                let definitions = definitions?;
                let defined = definitions.get(id)?;
                Self::try_move_next_receiver_inner(defined, Some(definitions), visited, depth + 1)
            }
            _ => None,
        }
    }

    /// 只被 `default` 过的枚举器局部：恰好一颗、且比调用的返回类型更弱，才接上。
    fn sole_default_enumerator(
        method: &SemanticMethod,
        enumerator_type: &TypeConstraint,
    ) -> Option<SemanticExpression> {
        let concrete = managed_type_of(enumerator_type)?;
        if !concrete.is_constructed() {
            return None;
        }
        let mut defaults: HashMap<i32, SemanticExpression> = HashMap::new();
        let mut rejected: HashSet<i32> = HashSet::new();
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
            if !Self::looks_like_enumerator(&target.ty) {
                continue;
            }
            let Some(current) = managed_type_of(&target.ty) else {
                continue;
            };
            if !Self::is_weaker_enumerator(&current, &concrete) {
                continue;
            }
            if !Self::is_default_value(value) {
                rejected.insert(*id);
                defaults.remove(id);
                continue;
            }
            if !rejected.contains(id) {
                defaults.entry(*id).or_insert_with(|| (**target).clone());
            }
        }
        (defaults.len() == 1).then(|| {
            defaults
                .into_values()
                .next()
                .expect("one default enumerator")
        })
    }

    fn is_default_value(value: &SemanticExpression) -> bool {
        matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if matches!(name.as_ref(), "Default" | "Uninitialized"))
    }

    fn is_weaker_enumerator(local: &TypeKey, concrete: &TypeKey) -> bool {
        if !TypeKey::same_definition(local, concrete)
            || !concrete.is_constructed()
            || concrete.generic_arguments.is_empty()
        {
            return false;
        }
        if !local.is_constructed() {
            return true;
        }
        if local.generic_arguments.len() != concrete.generic_arguments.len() {
            return false;
        }
        let mut upgraded = false;
        for (weaker, specific) in local
            .generic_arguments
            .iter()
            .zip(concrete.generic_arguments.iter())
        {
            if TypeKey::same_definition(weaker, specific)
                && weaker.generic_arguments.len() == specific.generic_arguments.len()
            {
                continue;
            }
            if Self::is_object_type(weaker) && !Self::is_object_type(specific) {
                upgraded = true;
                continue;
            }
            return false;
        }
        upgraded
    }

    fn is_object_type(ty: &TypeKey) -> bool {
        ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Object" && !ty.is_constructed()
    }

    fn unassigned_enumerator_locals(
        method: &SemanticMethod,
        assigned: &HashSet<i32>,
    ) -> Vec<SemanticExpression> {
        let mut locals: HashMap<i32, SemanticExpression> = HashMap::new();
        for node in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
        {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                if !assigned.contains(id) && Self::looks_like_enumerator(&node.ty) {
                    locals.entry(*id).or_insert_with(|| (*node).clone());
                }
            }
        }
        locals.into_values().collect()
    }

    fn looks_like_enumerator(ty: &TypeConstraint) -> bool {
        let name = match ty {
            TypeConstraint::ManagedValue { ty, .. } => Some(ty.name.as_ref()),
            TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.name.as_ref()),
            _ => None,
        };
        name.is_some_and(|name| !name.is_empty() && name.contains("Enumerator"))
    }

    fn assigned_locals(method: &SemanticMethod) -> HashSet<i32> {
        let mut assigned: HashSet<i32> = HashSet::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
                if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                    assigned.insert(*id);
                }
            }
        }
        assigned
    }

    fn next_local_id(method: &SemanticMethod) -> i32 {
        method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
            .filter_map(|node| match &node.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            })
            .max()
            .unwrap_or(-1)
            + 1
    }

    fn is_state_machine_slot(method: &SemanticMethod, expression: &SemanticExpression) -> bool {
        if matches!(&expression.kind, SemanticExpressionKind::Unknown { reason, .. }
            if reason.contains("未声明参数索引 -1"))
        {
            return true;
        }
        // 静态宿主没有 this。折回之后还在的 Parameter(-1) 就是状态机实例。
        if matches!(
            &expression.kind,
            SemanticExpressionKind::Parameter { index: -1, .. }
        ) && (method.is_static || Self::is_state_machine_typed(&expression.ty))
        {
            return true;
        }
        Self::is_state_machine_typed(&expression.ty)
    }

    fn is_state_machine_typed(ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                DisplayClassLambdaFolding::is_state_machine_name(Some(&key.name))
            }
            TypeConstraint::ManagedValue { ty: key, .. } => {
                DisplayClassLambdaFolding::is_state_machine_name(Some(&key.name))
            }
            TypeConstraint::ManagedByRef { ty: Some(key), .. } => {
                DisplayClassLambdaFolding::is_state_machine_name(Some(&key.name))
            }
            _ => false,
        }
    }

    fn is_move_next(display: Option<&str>, method: Option<&str>) -> bool {
        Self::name_is(display, "MoveNext") || Self::name_is(method, "MoveNext")
    }

    fn is_get_enumerator(display: Option<&str>, method: Option<&str>) -> bool {
        Self::name_is(display, "GetEnumerator") || Self::name_is(method, "GetEnumerator")
    }

    fn name_is(name: Option<&str>, expected: &str) -> bool {
        let Some(name) = name.filter(|name| !name.is_empty()) else {
            return false;
        };
        let simple = CompilerGeneratedNames::nested_simple_name(name);
        simple == expected
            || simple.ends_with(&format!(".{expected}"))
            || simple.ends_with(&format!("::{expected}"))
    }

    /// 识别 Dispose 形状的调用名（C# `IsDisposeName(display, method)`）。
    pub fn is_dispose_name(display: Option<&str>, method_name: Option<&str>) -> bool {
        display == Some("Dispose")
            || method_name == Some("Dispose")
            || display.is_some_and(|name| name.ends_with(".Dispose"))
    }
}

fn successors_of(blocks: &HashMap<i32, SemanticBlock>, id: i32) -> Vec<i32> {
    match blocks.get(&id) {
        Some(block) => {
            let mut result = statement_successors(block);
            result.extend(block.exception_successors.iter().copied());
            result
        }
        None => Vec::new(),
    }
}

/// 嵌套类型的两种拼法：外层在命名空间里或名字里。
fn nested_in(ty: &TypeKey, outer: &str) -> bool {
    ty.namespace.ends_with(&format!(".{outer}")) || ty.name.starts_with(&format!("{outer}."))
}

fn managed_type_of(ty: &TypeConstraint) -> Option<TypeKey> {
    match ty {
        TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
        TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
        _ => None,
    }
}

fn local_id_of(expression: &SemanticExpression) -> i32 {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => *id,
        _ => -1,
    }
}
