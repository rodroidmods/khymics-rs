//! Port of `Khymics.Decompiler/Semantics/AccessPaths/AccessPathFolding.SplitCopy.cs`.
//!
//! `CoalesceSplitCopies` 主体（`Chunks` / `Quiet` / `TrimIdempotentBoundary` /
//! `FindStraddlingLeaf` / `HasMatchingFieldCopy` / `MatchesFieldChain`）、
//! `AllLanesComplete` / `Contiguous` / `MentionsLocal` / `RootLocalId` 与 `CopyChunk` 均已 port。

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::access_path_facts::AccessPathFacts;
use super::access_path_folding::AccessPathFolding;
use super::access_path_resolver::AccessPathResolver;
use super::linear_address::{AddressEvaluator, LinearAddress};
use super::semantic_resolvers::InstanceFieldBinding;

/// 一块搬运：读进局部 `Value`，再按同样的宽度写出去。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct CopyChunk {
    pub(crate) value: i32,
    pub(crate) read_index: i32,
    pub(crate) store_index: i32,
    pub(crate) store_lanes_total: i32,
    pub(crate) width: i32,
    pub(crate) from: LinearAddress,
    pub(crate) to: LinearAddress,
    pub(crate) load: Arc<SemanticExpression>,
}

impl AccessPathFolding {
    /// clang 把 memcpy 拆成首尾相接、甚至互相重叠的几块。合起来看整段逐叶子 / 整颗赋值。
    pub(crate) fn coalesce_split_copies(
        method: SemanticMethod,
        resolver: &mut AccessPathResolver,
        folded: &mut i32,
    ) -> SemanticMethod {
        let facts = Arc::new(AccessPathFacts::new(&method, None));
        let mut evaluator = AddressEvaluator::new(facts.clone());
        let mut mentions: IndexMap<i32, i32> = IndexMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let target_id = match &statement.kind {
                    SemanticStatementKind::Assign { target, .. } => match &target.kind {
                        SemanticExpressionKind::Local { id, .. } => {
                            Some((*id, Arc::as_ptr(target)))
                        }
                        _ => None,
                    },
                    _ => None,
                };
                for local in SemanticExpressionWalk::all_statement(statement) {
                    let is_target = target_id.is_some_and(|(_, ptr)| ptr == Arc::as_ptr(&local));
                    if let SemanticExpressionKind::Local { id, .. } = &local.kind
                        && !is_target
                    {
                        *mentions.entry(*id).or_insert(0) += 1;
                    }
                }
            }
        }
        let mut next: i32 = 0;
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for expr in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &expr.kind {
                        next = next.max(*id + 1);
                    }
                }
            }
        }
        let mut plans: IndexMap<(i32, i32), Vec<SemanticStatement>> = IndexMap::new();
        let mut removed_reads: HashSet<(i32, i32)> = HashSet::new();
        let mut claimed_by_value: IndexMap<i32, i32> = IndexMap::new();
        let mut read_index_by_value: IndexMap<i32, (i32, i32)> = IndexMap::new();

        fn chunks_of(
            block: &SemanticBlock,
            facts: &AccessPathFacts,
            evaluator: &mut AddressEvaluator,
            mentions: &IndexMap<i32, i32>,
        ) -> Vec<CopyChunk> {
            // reads: local -> (index, load, width, from)
            let mut reads: IndexMap<i32, (i32, Arc<SemanticExpression>, i32, LinearAddress)> =
                IndexMap::new();
            let mut found: Vec<CopyChunk> = Vec::new();
            for (index, statement) in block.statements.iter().enumerate() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "load.unknown" | "load.compound"))
                    && facts.assign_count(*id) == 1
                {
                    let width_opt = match &value.kind {
                        SemanticExpressionKind::RuntimeIntrinsic {
                            name, access_width, ..
                        } => {
                            if *access_width > 0 {
                                Some(*access_width)
                            } else if name.as_ref() == "load.compound" {
                                Some(16)
                            } else {
                                None
                            }
                        }
                        _ => None,
                    };
                    if let Some(width) = width_opt.filter(|w| *w > 0) {
                        evaluator.use_site = Some((block.id, index as i32));
                        let from = if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.compound")
                        {
                            AccessPathFolding::compound_address(value, evaluator)
                        } else {
                            AccessPathFolding::load_address(value, evaluator).0
                        };
                        evaluator.use_site = None;
                        if let Some(from) = from {
                            reads.insert(*id, (index as i32, value.clone(), width, from));
                        }
                    }
                    continue;
                }
                if matches!(
                    &statement.kind,
                    SemanticStatementKind::StoreIntrinsic { .. }
                ) && let Some(lanes) = AccessPathFolding::store_lanes(statement)
                {
                    let mut matched: Vec<(
                        i32,
                        (i32, Arc<SemanticExpression>, i32, LinearAddress),
                    )> = Vec::new();
                    let mut all_ok = true;
                    for lane_value in &lanes.0 {
                        if let SemanticExpressionKind::Local { id, .. } = &lane_value.kind
                            && mentions.get(id).copied().unwrap_or(0) >= 1
                            && reads.get(id).is_some_and(|r| r.2 == lanes.3)
                        {
                            matched.push((*id, reads[id].clone()));
                        } else {
                            all_ok = false;
                            break;
                        }
                    }
                    if !all_ok {
                        continue;
                    }
                    evaluator.use_site = Some((block.id, index as i32));
                    let to = evaluator.evaluate_raw(&lanes.1).0;
                    evaluator.use_site = None;
                    if let Some(to) = to {
                        for (lane_idx, (value_id, read)) in matched.iter().enumerate() {
                            let mut dest = to.clone();
                            dest.offset = to
                                .offset
                                .wrapping_add(lanes.2)
                                .wrapping_add(lane_idx as i64 * lanes.3 as i64);
                            if let Some(dest) = AddressEvaluator::rebase(Some(dest)) {
                                found.push(CopyChunk {
                                    value: *value_id,
                                    read_index: read.0,
                                    store_index: index as i32,
                                    store_lanes_total: matched.len() as i32,
                                    width: read.2,
                                    from: read.3.clone(),
                                    to: dest,
                                    load: read.1.clone(),
                                });
                            }
                        }
                    }
                }
            }
            found
        }

        for block in &method.blocks {
            let chunks = chunks_of(block, &facts, &mut evaluator, &mentions);
            let mut claimed: HashSet<CopyChunk> = HashSet::new();
            for chunk in &chunks {
                if claimed.contains(chunk) {
                    continue;
                }
                let delta = chunk.to.offset - chunk.from.offset;
                let mut group: Vec<CopyChunk> = chunks
                    .iter()
                    .filter(|other| {
                        !claimed.contains(other)
                            && Self::same_linear(
                                &other.from,
                                &chunk.from,
                                other.from.offset - chunk.from.offset,
                            )
                            && Self::same_linear(
                                &other.to,
                                &chunk.to,
                                other.from.offset - chunk.from.offset,
                            )
                            && other.to.offset - other.from.offset == delta
                    })
                    .cloned()
                    .collect();
                group.sort_by_key(|c| c.from.offset);
                if group.len() < 2
                    || !Self::all_lanes_complete(&group)
                    || !Self::contiguous(&group)
                    || !Self::quiet_split(block, &group)
                {
                    continue;
                }
                let mut start = group[0].from.clone();
                let mut dst_start = group[0].to.clone();
                let mut width = (group
                    .iter()
                    .map(|item| item.from.offset + item.width as i64)
                    .max()
                    .unwrap()
                    - start.offset) as i32;
                let first = group.iter().min_by_key(|c| c.read_index).unwrap().clone();
                let last = group.iter().max_by_key(|c| c.store_index).unwrap().clone();
                let evidence = last.load.evidence.clone();

                // 整颗结构体拷贝：两头正好是同类型整颗值类型槽时直接整颗赋值。
                let unknown = TypeConstraint::unknown(evidence.clone());
                let whole_src =
                    Self::resolve_sized(resolver, &start, &unknown, &evidence, width, false);
                let whole_dst =
                    Self::resolve_sized(resolver, &dst_start, &unknown, &evidence, width, false);
                if let (Some(whole_src), Some(whole_dst)) = (whole_src, whole_dst)
                    && matches!(&whole_src.ty, TypeConstraint::ManagedValue { ty: st, .. } if matches!(&whole_dst.ty, TypeConstraint::ManagedValue { ty: dt, .. } if super::access_path_facts::same_type(Some(st), Some(dt)) && resolver.value_size(st) == Some(width)))
                {
                    let temporary = Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Local {
                            id: next,
                            preferred_name: None,
                            ssa_identity: 0,
                        },
                        ty: whole_src.ty.clone(),
                        evidence: evidence.clone(),
                    });
                    next += 1;
                    for item in &group {
                        *claimed_by_value.entry(item.value).or_insert(0) += 1;
                        read_index_by_value.insert(item.value, (block.id, item.read_index));
                        plans.insert((block.id, item.store_index), Vec::new());
                        claimed.insert(item.clone());
                    }
                    plans.entry((block.id, first.read_index)).or_default().push(
                        SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: temporary.clone(),
                                value: whole_src,
                            },
                            evidence: evidence.clone(),
                        },
                    );
                    plans.insert(
                        (block.id, last.store_index),
                        vec![SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: whole_dst,
                                value: temporary,
                            },
                            evidence: evidence.clone(),
                        }],
                    );
                    *folded += group.len() as i32;
                    continue;
                }

                let mut source = Self::range_leaves(&start, width, resolver);
                let mut destination = Self::range_leaves(&dst_start, width, resolver);
                if (source.is_none() || destination.is_none())
                    && Self::trim_idempotent_boundary(
                        block, &group, &start, &dst_start, width, resolver, &facts,
                    )
                    .is_some_and(|(ts, td, tw)| {
                        start = ts;
                        dst_start = td;
                        width = tw;
                        true
                    })
                {
                    source = Self::range_leaves(&start, width, resolver);
                    destination = Self::range_leaves(&dst_start, width, resolver);
                }
                let (
                    Some((src_container, resolved_source)),
                    Some((dst_container, resolved_destination)),
                ) = (source, destination)
                else {
                    continue;
                };
                if resolved_source.is_empty()
                    || !Self::same_leaves(&resolved_source, &resolved_destination)
                {
                    continue;
                }
                let temporaries: Vec<Arc<SemanticExpression>> = resolved_source
                    .iter()
                    .map(|path| {
                        let temporary = Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Local {
                                id: next,
                                preferred_name: None,
                                ssa_identity: 0,
                            },
                            ty: path.last().unwrap().ty.clone(),
                            evidence: evidence.clone(),
                        });
                        next += 1;
                        temporary
                    })
                    .collect();
                for item in &group {
                    *claimed_by_value.entry(item.value).or_insert(0) += 1;
                    read_index_by_value.insert(item.value, (block.id, item.read_index));
                    plans.insert((block.id, item.store_index), Vec::new());
                    claimed.insert(item.clone());
                }
                let read_list = plans.entry((block.id, first.read_index)).or_default();
                for (temporary, leaf) in temporaries.iter().zip(resolved_source.iter()) {
                    read_list.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: temporary.clone(),
                            value: Self::chain(&src_container, leaf, &evidence),
                        },
                        evidence: evidence.clone(),
                    });
                }
                plans.insert(
                    (block.id, last.store_index),
                    temporaries
                        .iter()
                        .zip(resolved_destination.iter())
                        .map(|(temporary, leaf)| SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: Self::chain(&dst_container, leaf, &evidence),
                                value: temporary.clone(),
                            },
                            evidence: evidence.clone(),
                        })
                        .collect(),
                );
                *folded += group.len() as i32;
            }
        }

        if plans.is_empty() {
            return method;
        }
        // 仅当某次读局部的所有使用都已被合并拷贝组消费时，才删除原读语句。
        for (value_id, count) in &claimed_by_value {
            if *count == mentions.get(value_id).copied().unwrap_or(0)
                && let Some(read_site) = read_index_by_value.get(value_id)
            {
                removed_reads.insert(*read_site);
            }
        }
        Self::with_blocks(
            &method,
            method
                .blocks
                .iter()
                .map(|block| {
                    let mut statements: Vec<SemanticStatement> = Vec::new();
                    for (index, statement) in block.statements.iter().enumerate() {
                        let key = (block.id, index as i32);
                        if removed_reads.contains(&key) {
                            if let Some(replacement) = plans.get(&key) {
                                statements.extend(replacement.iter().cloned());
                            }
                        } else if let Some(replacement) = plans.get(&key) {
                            if matches!(statement.kind, SemanticStatementKind::Assign { .. }) {
                                statements.push(statement.clone());
                            }
                            statements.extend(replacement.iter().cloned());
                        } else {
                            statements.push(statement.clone());
                        }
                    }
                    SemanticBlock {
                        id: block.id,
                        statements: statements.into(),
                        exception_successors: block.exception_successors.clone(),
                    }
                })
                .collect(),
        )
    }

    fn quiet_split(block: &SemanticBlock, group: &[CopyChunk]) -> bool {
        let first_read = group.iter().map(|c| c.read_index).min().unwrap();
        let last_read = group.iter().map(|c| c.read_index).max().unwrap();
        let last_store = group.iter().map(|c| c.store_index).max().unwrap();
        let group_stores: HashSet<i32> = group.iter().map(|c| c.store_index).collect();
        let src_local = match &group[0].from.base {
            Some(b) if matches!(&b.ty, TypeConstraint::ManagedValue { .. }) => match &b.kind {
                SemanticExpressionKind::Local { id, .. } => *id,
                _ => -1,
            },
            _ => -1,
        };
        let dst_local = match &group[0].to.base {
            Some(b) if matches!(&b.ty, TypeConstraint::ManagedValue { .. }) => match &b.kind {
                SemanticExpressionKind::Local { id, .. } => *id,
                _ => -1,
            },
            _ => -1,
        };
        let local_value_copy = src_local >= 0 && dst_local >= 0 && src_local != dst_local;
        let group_reads: HashSet<i32> = group.iter().map(|c| c.read_index).collect();
        for index in first_read..=last_store {
            let statement = &block.statements[index as usize];
            if !local_value_copy {
                let has_call_like = SemanticExpressionWalk::all_statement(statement)
                    .iter()
                    .any(|node| {
                        matches!(
                            node.kind,
                            SemanticExpressionKind::Call { .. }
                                | SemanticExpressionKind::NewObject { .. }
                                | SemanticExpressionKind::NewArray { .. }
                        ) || matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.starts_with("call."))
                    });
                if matches!(statement.kind, SemanticStatementKind::MemoryFence { .. })
                    || has_call_like
                {
                    return false;
                }
                if !group_stores.contains(&index) && !group_reads.contains(&index) {
                    if matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
                        || matches!(&statement.kind, SemanticStatementKind::Assign { target, .. } if !matches!(target.kind, SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }))
                        || matches!(&statement.kind, SemanticStatementKind::Assign { target, .. } if matches!(target.kind, SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }) && matches!(target.ty, TypeConstraint::ManagedByRef { .. }))
                    {
                        return false;
                    }
                    if index > first_read && SemanticExpressionWalk::all_statement(statement).iter().any(|node| {
                        matches!(
                            node.kind,
                            SemanticExpressionKind::Field { .. }
                                | SemanticExpressionKind::ArrayElement { .. }
                                | SemanticExpressionKind::Dereference { .. }
                        ) || matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.starts_with("load."))
                    }) {
                        return false;
                    }
                }
                continue;
            }
            // 源与目标都是不同的非逃逸值类型局部。
            if matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
                && !group_stores.contains(&index)
            {
                if index <= last_read && Self::mentions_local(statement, src_local) {
                    return false;
                }
                if Self::mentions_local(statement, dst_local) {
                    return false;
                }
            }
            if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                if Self::root_local_id(target) == Some(src_local) {
                    return false;
                }
                if SemanticExpressionWalk::all(Some(value)).iter().any(|node| {
                    matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == dst_local)
                }) {
                    return false;
                }
            }
            for node in SemanticExpressionWalk::all_statement(statement) {
                if matches!(
                    node.kind,
                    SemanticExpressionKind::Call { .. } | SemanticExpressionKind::NewObject { .. }
                ) || matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.starts_with("call."))
                {
                    if SemanticExpressionWalk::all(Some(&node)).iter().any(|part| {
                        matches!(&part.kind, SemanticExpressionKind::Local { id, .. } if *id == src_local || *id == dst_local)
                    }) {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn trim_idempotent_boundary(
        block: &SemanticBlock,
        group: &[CopyChunk],
        start: &LinearAddress,
        dst_start: &LinearAddress,
        width: i32,
        resolver: &mut AccessPathResolver,
        facts: &AccessPathFacts,
    ) -> Option<(LinearAddress, LinearAddress, i32)> {
        let (src_container, src_owner) = Self::span_container(start, resolver)?;
        let (dst_container, dst_owner) = Self::span_container(dst_start, resolver)?;
        let first_read = group.iter().map(|c| c.read_index).min().unwrap();
        let last_store = group.iter().map(|c| c.store_index).max().unwrap();
        let mut trimmed_start = start.clone();
        let mut trimmed_dst = dst_start.clone();
        let mut trimmed_width = width;
        let mut changed = false;

        let tail_byte = trimmed_start.offset + trimmed_width as i64 - 1;
        let dst_tail_byte = trimmed_dst.offset + trimmed_width as i64 - 1;
        if let Some((src_field_start, src_field_end, src_path)) = Self::find_straddling_leaf(
            resolver,
            &src_owner,
            tail_byte,
            trimmed_start.offset + trimmed_width as i64,
        ) && src_field_start > trimmed_start.offset
            && src_field_end > trimmed_start.offset + trimmed_width as i64
            && let Some((dst_field_start, dst_field_end, dst_path)) = Self::find_straddling_leaf(
                resolver,
                &dst_owner,
                dst_tail_byte,
                trimmed_dst.offset + trimmed_width as i64,
            )
            && dst_field_start - trimmed_dst.offset == src_field_start - trimmed_start.offset
            && dst_field_end - dst_field_start == src_field_end - src_field_start
            && Self::same_leaves(&[src_path.clone()], &[dst_path.clone()])
            && Self::has_matching_field_copy(
                block,
                first_read,
                last_store,
                &src_container,
                &src_path,
                &dst_container,
                &dst_path,
                facts,
            )
        {
            trimmed_width = (src_field_start - trimmed_start.offset) as i32;
            changed = true;
        }

        if trimmed_width > 0
            && let Some((lead_src_start, lead_src_end, lead_src_path)) = Self::find_straddling_leaf(
                resolver,
                &src_owner,
                trimmed_start.offset,
                trimmed_start.offset + trimmed_width as i64,
            )
            && lead_src_start < trimmed_start.offset
            && lead_src_end < trimmed_start.offset + trimmed_width as i64
            && let Some((lead_dst_start, lead_dst_end, lead_dst_path)) = Self::find_straddling_leaf(
                resolver,
                &dst_owner,
                trimmed_dst.offset,
                trimmed_dst.offset + trimmed_width as i64,
            )
            && lead_dst_end - trimmed_dst.offset == lead_src_end - trimmed_start.offset
            && lead_dst_end - lead_dst_start == lead_src_end - lead_src_start
            && Self::same_leaves(&[lead_src_path.clone()], &[lead_dst_path.clone()])
            && Self::has_matching_field_copy(
                block,
                first_read,
                last_store,
                &src_container,
                &lead_src_path,
                &dst_container,
                &lead_dst_path,
                facts,
            )
        {
            let cut = lead_src_end - trimmed_start.offset;
            trimmed_start.offset = lead_src_end;
            trimmed_dst.offset = lead_dst_end;
            trimmed_width -= cut as i32;
            changed = true;
        }

        if changed && trimmed_width > 0 {
            Some((trimmed_start, trimmed_dst, trimmed_width))
        } else {
            None
        }
    }

    fn find_straddling_leaf(
        resolver: &AccessPathResolver,
        owner: &TypeKey,
        probe_byte: i64,
        _span_end: i64,
    ) -> Option<(i64, i64, Vec<InstanceFieldBinding>)> {
        let owner_size = resolver.value_size(owner)?;
        if probe_byte < 0 || probe_byte >= owner_size as i64 {
            return None;
        }
        let mut path: Vec<InstanceFieldBinding> = Vec::new();
        let mut current_owner = owner.clone();
        let mut offset = probe_byte;
        let mut base_offset: i64 = 0;
        for _ in 0..8 {
            let (binding, field_start, field_width) =
                resolver.find_field_covering(&current_owner, offset)?;
            path.push(binding.clone());
            base_offset += field_start;
            if let TypeConstraint::ManagedValue { ty: nested, .. } = &binding.ty
                && resolver.is_value_owner(nested)
            {
                current_owner = nested.clone();
                offset -= field_start;
                continue;
            }
            return Some((base_offset, base_offset + field_width as i64, path));
        }
        None
    }

    fn has_matching_field_copy(
        block: &SemanticBlock,
        first_read: i32,
        last_store: i32,
        src_container: &Arc<SemanticExpression>,
        src_path: &[InstanceFieldBinding],
        dst_container: &Arc<SemanticExpression>,
        dst_path: &[InstanceFieldBinding],
        facts: &AccessPathFacts,
    ) -> bool {
        for index in first_read..=last_store {
            let SemanticStatementKind::Assign { target, value } =
                &block.statements[index as usize].kind
            else {
                continue;
            };
            if !Self::matches_field_chain(target, dst_container, dst_path) {
                continue;
            }
            let mut rhs = value.clone();
            if let SemanticExpressionKind::Local { id, .. } = &rhs.kind
                && let Some(defined) = facts.single_definition(*id)
            {
                rhs = defined;
            }
            if Self::matches_field_chain(&rhs, src_container, src_path) {
                return true;
            }
        }
        false
    }

    fn matches_field_chain(
        expression: &Arc<SemanticExpression>,
        expected_container: &Arc<SemanticExpression>,
        expected_path: &[InstanceFieldBinding],
    ) -> bool {
        let mut names: Vec<String> = Vec::new();
        let mut current = expression.clone();
        while let SemanticExpressionKind::Field {
            is_static: false,
            receiver: Some(receiver),
            key,
            ..
        } = &current.kind
        {
            names.push(key.name.to_string());
            current = receiver.clone();
        }
        names.reverse();
        if names.len() != expected_path.len()
            || !AccessPathFacts::same_value(&current, expected_container)
        {
            return false;
        }
        names
            .iter()
            .zip(expected_path.iter())
            .all(|(name, step)| name == &step.key.name.as_ref())
    }

    pub(crate) fn all_lanes_complete(group: &[CopyChunk]) -> bool {
        let mut by_store: indexmap::IndexMap<i32, (i32, i32)> = indexmap::IndexMap::new();
        for item in group {
            let entry = by_store
                .entry(item.store_index)
                .or_insert((0, item.store_lanes_total));
            entry.0 += 1;
        }
        by_store.values().all(|(count, total)| *count == *total)
    }

    pub(crate) fn contiguous(sorted: &[CopyChunk]) -> bool {
        if sorted.is_empty() {
            return true;
        }
        let mut end = sorted[0].from.offset + sorted[0].width as i64;
        for chunk in &sorted[1..] {
            if chunk.from.offset > end {
                return false;
            }
            end = end.max(chunk.from.offset + chunk.width as i64);
        }
        true
    }

    pub(crate) fn mentions_local(statement: &SemanticStatement, id: i32) -> bool {
        SemanticExpressionWalk::all_statement(statement).iter().any(|node| {
            matches!(&node.kind, SemanticExpressionKind::Local { id: lid, .. } if *lid == id)
        })
    }

    pub(crate) fn root_local_id(expression: &SemanticExpression) -> Option<i32> {
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => Self::root_local_id(receiver),
            _ => None,
        }
    }

    // 供 deferred 主体引用的块类型（C# `SemanticBlock` 形参）。
}
