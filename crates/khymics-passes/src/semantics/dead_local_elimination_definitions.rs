//! Port of `Khymics.Decompiler/Semantics/DeadLocalElimination.Definitions.cs`
//! (additional `impl DeadLocalElimination` block; free entry
//! `eliminate_dead_definitions` is the same code the C# partial carries).

use std::collections::VecDeque;

use indexmap::{IndexMap, IndexSet};

use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatementKind, TypeConstraint,
};

use super::dead_local_elimination::DeadLocalElimination;
use super::semantic_cfg::SemanticCfg;

pub const UNDEFINED: (i32, i32) = (-1, -1);

pub fn variable(id: i32) -> (i32, i32) {
    (-2, id)
}

/// 流敏感的到达定义加细：每个被跟踪局部的每次定义单独判定有用与否。
pub fn eliminate_dead_definitions(method: SemanticMethod) -> (SemanticMethod, i32) {
    let mut counts: IndexMap<i32, i32> = IndexMap::new();
    let mut copied: IndexSet<i32> = IndexSet::new();
    let mut pinned: IndexSet<i32> = IndexSet::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                *counts.entry(*id).or_insert(0) += 1;
                if matches!(value.kind, SemanticExpressionKind::Local { .. }) {
                    copied.insert(*id);
                }
            }
            SemanticExpressionWalk::for_each_statement(statement, &mut |node| {
                match &node.kind {
                    SemanticExpressionKind::Call {
                        arguments,
                        parameter_types,
                        ..
                    } => {
                        for (index, argument) in arguments.iter().enumerate() {
                            if let SemanticExpressionKind::Local { id, .. } = &argument.kind
                                && (parameter_types.is_empty()
                                    || index >= parameter_types.len()
                                    || matches!(
                                        parameter_types[index],
                                        TypeConstraint::ManagedByRef { .. }
                                    ))
                            {
                                pinned.insert(*id);
                            }
                        }
                    }
                    SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } if name.as_ref().starts_with("call.") => {
                        for argument in arguments.iter() {
                            if let SemanticExpressionKind::Local { id, .. } = &argument.kind {
                                pinned.insert(*id);
                            }
                        }
                    }
                    SemanticExpressionKind::Lambda { .. } => {
                        SemanticExpressionWalk::for_each_ref(node, &mut |local| {
                            if let SemanticExpressionKind::Local { id, .. } = &local.kind {
                                pinned.insert(*id);
                            }
                        });
                    }
                    _ => {}
                }
            });
        }
    }
    let tracked: IndexSet<i32> = counts
        .iter()
        .filter_map(|(id, count)| {
            (*count >= 2 && copied.contains(id) && !pinned.contains(id)).then_some(*id)
        })
        .collect();
    if tracked.is_empty() {
        return (method, 0);
    }
    let mut normal: IndexMap<i32, Vec<i32>> =
        method.blocks.iter().map(|b| (b.id, Vec::new())).collect();
    let mut exceptional: IndexMap<i32, Vec<i32>> =
        method.blocks.iter().map(|b| (b.id, Vec::new())).collect();
    let cfg = SemanticCfg::build(&method, None);
    for block in &method.blocks {
        for successor in cfg.successors_of(block.id, false).iter() {
            normal.entry(*successor).or_default().push(block.id);
        }
        let mut seen: IndexSet<i32> = IndexSet::new();
        for successor in block.exception_successors.iter() {
            if seen.insert(*successor) {
                exceptional.entry(*successor).or_default().push(block.id);
            }
        }
    }
    let mut sites: IndexMap<i32, Vec<(i32, usize)>> =
        tracked.iter().map(|id| (*id, Vec::new())).collect();
    for block in &method.blocks {
        for (index, statement) in block.statements.iter().enumerate() {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && tracked.contains(id)
            {
                sites.entry(*id).or_default().push((block.id, index));
            }
        }
    }
    let mut bits: Vec<(i32, i32)> = Vec::new();
    let mut bit_of: IndexMap<(i32, usize), usize> = IndexMap::new();
    let mut ranges: IndexMap<i32, (usize, usize)> = IndexMap::new();
    let mut tracked_sorted: Vec<i32> = tracked.iter().copied().collect();
    tracked_sorted.sort_unstable();
    for id in &tracked_sorted {
        ranges.insert(*id, (bits.len(), sites[id].len() + 1));
        bits.push(UNDEFINED);
        for site in &sites[id] {
            bit_of.insert(*site, bits.len());
            bits.push((site.0, site.1 as i32));
        }
    }
    let words = bits.len().div_ceil(64).max(1);
    let mut assigned_locals: IndexMap<i32, Vec<i32>> = IndexMap::new();
    let mut last_bits: IndexMap<i32, Vec<usize>> = IndexMap::new();
    let mut all_bits: IndexMap<i32, Vec<usize>> = IndexMap::new();
    for block in &method.blocks {
        let mut last_here: IndexMap<i32, usize> = IndexMap::new();
        let mut all_here: Vec<usize> = Vec::new();
        for (index, statement) in block.statements.iter().enumerate() {
            if let Some(bit) = bit_of.get(&(block.id, index))
                && let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                last_here.insert(*id, *bit);
                all_here.push(*bit);
            }
        }
        assigned_locals.insert(block.id, last_here.keys().copied().collect());
        last_bits.insert(block.id, last_here.values().copied().collect());
        all_bits.insert(block.id, all_here);
    }
    let mut successors: IndexMap<i32, Vec<i32>> =
        method.blocks.iter().map(|b| (b.id, Vec::new())).collect();
    for block in &method.blocks {
        for predecessor in normal[&block.id]
            .iter()
            .chain(exceptional[&block.id].iter())
        {
            successors.entry(*predecessor).or_default().push(block.id);
        }
    }
    let mut entries: IndexMap<i32, Vec<u64>> = method
        .blocks
        .iter()
        .map(|b| (b.id, vec![0u64; words]))
        .collect();
    let mut exit = vec![0u64; words];
    let mut into = vec![0u64; words];
    let mut pending: VecDeque<i32> = method.blocks.iter().map(|b| b.id).collect();
    let mut queued: IndexSet<i32> = pending.iter().copied().collect();
    let mut visits = 0usize;
    while let Some(id) = pending.pop_front() {
        visits += 1;
        if visits > 64 * method.blocks.len() + 64 {
            return (method, 0);
        }
        queued.shift_remove(&id);
        into.iter_mut().for_each(|w| *w = 0);
        if id == method.entry_block_id {
            for (start, _) in ranges.values() {
                set_bit(&mut into, *start);
            }
        }
        for predecessor in &normal[&id] {
            // Exit(predecessor)
            exit.copy_from_slice(&entries[predecessor]);
            for local_id in &assigned_locals[predecessor] {
                clear_range(&mut exit, ranges[local_id]);
            }
            for bit in &last_bits[predecessor] {
                set_bit(&mut exit, *bit);
            }
            or_into(&mut into, &exit);
        }
        for predecessor in &exceptional[&id] {
            or_into(&mut into, &entries[predecessor]);
            for bit in &all_bits[predecessor] {
                set_bit(&mut into, *bit);
            }
        }
        if into[..] == entries[&id][..] {
            continue;
        }
        entries.insert(id, into.clone());
        for successor in &successors[&id] {
            if queued.insert(*successor) {
                pending.push_back(*successor);
            }
        }
    }

    let node_of = |id: i32, block: i32, index: usize| -> (i32, i32) {
        if tracked.contains(&id) {
            (block, index as i32)
        } else {
            variable(id)
        }
    };
    let mut useful: IndexSet<(i32, i32)> = IndexSet::new();
    let mut feeds: IndexMap<(i32, i32), Vec<(i32, i32)>> = IndexMap::new();
    for block in &method.blocks {
        let mut current: Vec<u64> = entries[&block.id].clone();
        for (index, statement) in block.statements.iter().enumerate() {
            let fed: Option<(i32, i32)> = match &statement.kind {
                SemanticStatementKind::Assign { target, value }
                    if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if !pinned.contains(id))
                        && DeadLocalElimination::is_removable_value(value) =>
                {
                    let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                        unreachable!()
                    };
                    Some(node_of(*id, block.id, index))
                }
                _ => None,
            };
            let mut handle_read = |read: &SemanticExpression| {
                let SemanticExpressionKind::Local { id: read_id, .. } = &read.kind else {
                    return;
                };
                if pinned.contains(read_id) {
                    return;
                }
                let reaching: Vec<(i32, i32)> = if tracked.contains(read_id) {
                    let hits = reaching_bits(&current, ranges[read_id], &bits);
                    if !hits.is_empty() {
                        hits
                    } else {
                        sites[read_id]
                            .iter()
                            .map(|(b, i)| (*b, *i as i32))
                            .collect()
                    }
                } else {
                    vec![variable(*read_id)]
                };
                match fed {
                    Some(node) => {
                        feeds.entry(node).or_default().extend(reaching);
                    }
                    None => {
                        useful.extend(reaching);
                    }
                }
            };
            match &statement.kind {
                SemanticStatementKind::Assign { target, value } => {
                    SemanticExpressionWalk::for_each(Some(value), &mut handle_read);
                    if !matches!(target.kind, SemanticExpressionKind::Local { .. }) {
                        SemanticExpressionWalk::for_each(Some(target), &mut handle_read);
                    }
                }
                _ => SemanticExpressionWalk::for_each_statement(statement, &mut handle_read),
            }
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
                && tracked.contains(target_id)
            {
                clear_range(&mut current, ranges[target_id]);
                set_bit(&mut current, bit_of[&(block.id, index)]);
            }
        }
    }
    let mut closure: VecDeque<(i32, i32)> = useful.iter().copied().collect();
    while let Some(site) = closure.pop_front() {
        if let Some(sources) = feeds.get(&site).cloned() {
            for source in sources {
                if useful.insert(source) {
                    closure.push_back(source);
                }
            }
        }
    }
    let mut removed = 0i32;
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    for block in &method.blocks {
        let dead: IndexSet<usize> = block
            .statements
            .iter()
            .enumerate()
            .filter_map(|(index, statement)| {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && !matches!(target.ty, TypeConstraint::ManagedByRef { .. })
                    && !pinned.contains(id)
                    && !useful.contains(&node_of(*id, block.id, index))
                    && DeadLocalElimination::is_removable_value(value)
                {
                    Some(index)
                } else {
                    None
                }
            })
            .collect();
        if dead.is_empty() {
            continue;
        }
        removed += dead.len() as i32;
        rewritten.insert(
            block.id,
            SemanticBlock::with_exception_successors(
                block.id,
                block
                    .statements
                    .iter()
                    .enumerate()
                    .filter_map(|(i, s)| (!dead.contains(&i)).then_some(s.clone()))
                    .collect::<Vec<_>>(),
                block.exception_successors.clone(),
            ),
        );
    }
    if removed == 0 {
        return (method, 0);
    }
    let mut result = SemanticMethod::new(
        method.method.clone(),
        method.is_static,
        method.return_type.clone(),
        method.parameters.clone(),
    );
    result.entry_block_id = method.entry_block_id;
    for block in &method.blocks {
        result.add_block(
            rewritten
                .get(&block.id)
                .cloned()
                .unwrap_or_else(|| block.clone()),
        );
    }
    result.copy_metadata_from(&method, true);
    (result, removed)
}

fn reaching_bits(set: &[u64], range: (usize, usize), bits: &[(i32, i32)]) -> Vec<(i32, i32)> {
    let mut hits = Vec::new();
    for bit in range.0..range.0 + range.1 {
        if (set[bit >> 6] & (1u64 << (bit & 63))) != 0 {
            hits.push(bits[bit]);
        }
    }
    hits
}

fn set_bit(set: &mut [u64], bit: usize) {
    set[bit >> 6] |= 1u64 << (bit & 63);
}

fn clear_range(set: &mut [u64], range: (usize, usize)) {
    for bit in range.0..range.0 + range.1 {
        set[bit >> 6] &= !(1u64 << (bit & 63));
    }
}

fn or_into(into: &mut [u64], from: &[u64]) {
    for (a, b) in into.iter_mut().zip(from.iter()) {
        *a |= *b;
    }
}
