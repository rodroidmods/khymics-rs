//! Port of `Khymics.Decompiler/Semantics/JoinedWideReadFolding.cs`.
//!
//! 汇合点上的宽读：寄存器局部 L 在各条来路上各赋值一次，每次都是同一个值类型 T 的某颗值 V_k 在同一偏移、同一宽度上的读
//! （`load.unknown(V_k, 16)` / `load.compound(V_k, 0)`）。L 用作一次写的值时，在每个赋值块里补 `w = V_k`，
//! 写的值换成从 w 的同一次读：整颗拷贝与逐字段拷才认得出同一个来源。来源要都是局部 / 形参，各块里 L 只赋值一次；有一条来路对不上就不动。
//!
//! NOTE(port): C# groups joined sources by `SemanticDump.Expression(receiver)`
//! string key; Rust's `semantic_dump` only ports type names, so grouping
//! here compares receiver expressions structurally instead.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;

/// C# `record JoinedWideReadFoldingResult(SemanticMethod Method, int Folded)`.
#[derive(Debug)]
pub struct JoinedWideReadFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

struct Site {
    block: i32,
    index: usize,
    value: Arc<SemanticExpression>,
}

pub struct JoinedWideReadFolding;

impl JoinedWideReadFolding {
    pub fn apply(method: SemanticMethod) -> JoinedWideReadFoldingResult {
        let mut assigned: HashMap<i32, Vec<Site>> = HashMap::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    assigned.entry(*id).or_default().push(Site {
                        block: block.id,
                        index,
                        value: value.clone(),
                    });
                }
            }
        }

        let by_ref = SemanticDefinitions::by_ref_arguments(&method, None);
        // 来源得是整方法里不变的那颗值：只赋值一次（或没赋值的形参）、没被逐字段写、没按引用交出。
        let mut field_written: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && matches!(&target.kind, SemanticExpressionKind::Field { .. })
                {
                    let root = Self::root(target);
                    if let SemanticExpressionKind::Local { id, .. } = &root.kind {
                        field_written.insert(*id);
                    }
                }
            }
        }
        let mut next_local = method
            .blocks
            .iter()
            .flat_map(|b| b.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
            .filter_map(|expr| match &expr.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            })
            .max()
            .unwrap_or(-1)
            + 1;

        // 同一组来路（各块各是哪颗值）共用一个 w。
        let mut joined: Vec<(Vec<(i32, Arc<SemanticExpression>)>, Arc<SemanticExpression>)> =
            Vec::new();
        let mut additions: HashMap<i32, Vec<(usize, SemanticStatement)>> = HashMap::new();
        let mut placed: HashMap<(i32, i32), usize> = HashMap::new();
        let mut rewritten: IndexMap<i32, Vec<SemanticStatement>> = IndexMap::new();
        let mut folded = 0i32;

        // Join 是有状态的本地函数（C# 闭包），Rust 里展开成内联块并借用同一组可变状态。
        macro_rules! join_read {
            ($lane:expr) => {{
                let mut lane: Arc<SemanticExpression> = $lane;
                // 写的值常是汇合局部的一层拷贝（`x9 = x8` 之后 `str x9`）：顺着只赋值一次的局部拷贝往回找。
                for _depth in 0..4 {
                    let SemanticExpressionKind::Local { id: lane_id, .. } = &lane.kind else {
                        break;
                    };
                    let copies = assigned.get(lane_id);
                    let copied = match copies {
                        Some(sites) if sites.len() == 1 => match &sites[0].value.kind {
                            SemanticExpressionKind::Local { .. } => Some(sites[0].value.clone()),
                            _ => None,
                        },
                        _ => None,
                    };
                    if copied.is_none() || by_ref.contains(lane_id) {
                        break;
                    }
                    lane = copied.unwrap();
                }

                let lane_id = match &lane.kind {
                    SemanticExpressionKind::Local { id, .. } => *id,
                    _ => 0,
                };
                let join_result: Option<Arc<SemanticExpression>> = (|| {
                    if by_ref.contains(&lane_id) {
                        return None;
                    }
                    let sites = assigned.get(&lane_id)?;
                    if sites.len() < 2 {
                        return None;
                    }
                    let distinct_blocks: HashSet<i32> = sites.iter().map(|s| s.block).collect();
                    if distinct_blocks.len() != sites.len() {
                        return None;
                    }

                    let mut first: Option<Arc<SemanticExpression>> = None;
                    let mut sources: Vec<(i32, usize, Arc<SemanticExpression>)> = Vec::new();
                    for site in sites {
                        let SemanticExpressionKind::RuntimeIntrinsic {
                            name,
                            arguments,
                            access_width,
                            ..
                        } = &site.value.kind
                        else {
                            return None;
                        };
                        if !matches!(name.as_ref(), "load.unknown" | "load.compound")
                            || arguments.len() != 2
                            || *access_width <= 0
                        {
                            return None;
                        }
                        let receiver = Arc::new(arguments[0].clone());
                        if !matches!(
                            &receiver.kind,
                            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
                        ) {
                            return None;
                        }
                        let TypeConstraint::ManagedValue { ty: owner, .. } = &receiver.ty else {
                            return None;
                        };
                        if !Self::invariant(&receiver, &assigned, &field_written, &by_ref) {
                            return None;
                        }
                        let Some(offset) = SemanticConstants::try_int64(&arguments[1]) else {
                            return None;
                        };
                        if let Some(first_expr) = &first {
                            let SemanticExpressionKind::RuntimeIntrinsic {
                                name: first_name,
                                arguments: first_args,
                                access_width: first_width,
                                ..
                            } = &first_expr.kind
                            else {
                                return None;
                            };
                            let first_offset =
                                SemanticConstants::try_int64(&first_args[1]).unwrap_or(i64::MIN);
                            let TypeConstraint::ManagedValue { ty: first_owner, .. } =
                                &first_args[0].ty
                            else {
                                return None;
                            };
                            if first_name.as_ref() != name.as_ref()
                                || first_width != access_width
                                || first_offset != offset
                                || !TypeKey::same_definition(first_owner, owner)
                            {
                                return None;
                            }
                        }
                        if first.is_none() {
                            first = Some(site.value.clone());
                        }
                        sources.push((site.block, site.index, receiver));
                    }
                    let first = first?;

                    let mut sorted_sources: Vec<(i32, Arc<SemanticExpression>)> = sources
                        .iter()
                        .map(|(block, _, receiver)| (*block, receiver.clone()))
                        .collect();
                    sorted_sources.sort_by_key(|(block, _)| *block);
                    let whole = match joined.iter().find(|(key_sources, _)| {
                        key_sources.len() == sorted_sources.len()
                            && key_sources.iter().zip(sorted_sources.iter()).all(|((b1, r1), (b2, r2))| {
                                b1 == b2
                                    && SemanticDefinitions::structurally_equal(r1, r2)
                            })
                    }) {
                        Some((_, whole)) => whole.clone(),
                        None => {
                            let SemanticExpressionKind::RuntimeIntrinsic {
                                arguments: first_args, ..
                            } = &first.kind
                            else {
                                return None;
                            };
                            let first_evidence = &first.evidence;
                            let whole = Arc::new(SemanticExpression {
                                kind: SemanticExpressionKind::Local {
                                    id: next_local,
                                    preferred_name: None,
                                    ssa_identity: 0,
                                },
                                ty: first_args[0].ty.clone(),
                                evidence: first_evidence.clone(),
                            });
                            next_local += 1;
                            joined.push((sorted_sources, whole.clone()));
                            whole
                        }
                    };
                    let whole_id = match &whole.kind {
                        SemanticExpressionKind::Local { id, .. } => id.clone(),
                        _ => unreachable!(),
                    };

                    for (block, index, receiver) in &sources {
                        let added = additions.entry(*block).or_default();
                        // 一组来路在同一块里只补一次，补在最早的那次读之后。
                        if let Some(earlier) = placed.get(&(*block, whole_id)).copied() {
                            if earlier <= *index {
                                continue;
                            }
                            added.retain(|(after, statement)| {
                                !(*after == earlier
                                    && matches!(&statement.kind, SemanticStatementKind::Assign { target, .. } if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == whole_id)))
                            });
                        }
                        placed.insert((*block, whole_id), *index);
                        added.push((
                            *index,
                            SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: whole.clone(),
                                    value: receiver.clone(),
                                },
                                evidence: receiver.evidence.clone(),
                            },
                        ));
                    }

                    let SemanticExpressionKind::RuntimeIntrinsic { arguments: first_args, .. } =
                        &first.kind
                    else {
                        return None;
                    };
                    let mut kind = first.kind.clone();
                    if let SemanticExpressionKind::RuntimeIntrinsic { arguments: args, .. } =
                        &mut kind
                    {
                        *args = Arc::from([(*whole).clone(), first_args[1].clone()]);
                    }
                    Some(Arc::new(SemanticExpression {
                        kind,
                        ty: first.ty.clone(),
                        evidence: first.evidence.clone(),
                    }))
                })();
                join_result
            }};
        }

        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                let SemanticStatementKind::StoreIntrinsic {
                    name,
                    arguments,
                    access_width,
                    value_count,
                    zero_from,
                } = &statement.kind
                else {
                    continue;
                };
                if !matches!(name.as_ref(), "store.unknown" | "store.compound")
                    || arguments.len() < 2
                {
                    continue;
                }
                let values_count = if SemanticConstants::try_int64(&arguments[arguments.len() - 1])
                    .is_some()
                    && arguments.len() >= 3
                {
                    arguments.len() - 2
                } else {
                    arguments.len() - 1
                };
                let mut new_arguments: Option<Vec<SemanticExpression>> = None;
                for position in 0..values_count {
                    if matches!(
                        &arguments[position].kind,
                        SemanticExpressionKind::Local { .. }
                    ) {
                        let lane = Arc::new(arguments[position].clone());
                        if let Some(read) = join_read!(lane) {
                            let builder = new_arguments.get_or_insert_with(|| arguments.to_vec());
                            builder[position] = (*read).clone();
                            folded += 1;
                        }
                    }
                }
                if let Some(new_arguments) = new_arguments {
                    let statements = rewritten
                        .entry(block.id)
                        .or_insert_with(|| block.statements.to_vec());
                    statements[index] = SemanticStatement {
                        kind: SemanticStatementKind::StoreIntrinsic {
                            name: name.clone(),
                            arguments: Arc::from(new_arguments),
                            access_width: *access_width,
                            value_count: *value_count,
                            zero_from: *zero_from,
                        },
                        evidence: statement.evidence.clone(),
                    };
                }
            }
        }

        if folded == 0 {
            return JoinedWideReadFoldingResult { method, folded: 0 };
        }

        let mut result: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let changed = rewritten.get(&block.id);
            let statements: Vec<SemanticStatement> = changed
                .cloned()
                .unwrap_or_else(|| block.statements.to_vec());
            let Some(added) = additions.get(&block.id) else {
                if changed.is_some() {
                    result.insert(
                        block.id,
                        SemanticBlock {
                            id: block.id,
                            statements: Arc::from(statements),
                            exception_successors: block.exception_successors.clone(),
                        },
                    );
                }
                continue;
            };
            let mut merged: Vec<SemanticStatement> = Vec::new();
            for (index, statement) in statements.iter().enumerate() {
                merged.push(statement.clone());
                for (after, addition) in added.iter().filter(|(after, _)| *after == index) {
                    let _ = after;
                    merged.push(addition.clone());
                }
            }
            result.insert(
                block.id,
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(merged),
                    exception_successors: block.exception_successors.clone(),
                },
            );
        }

        JoinedWideReadFoldingResult {
            method: SemanticReachability::keep_reachable(&method, &result),
            folded,
        }
    }

    fn invariant(
        receiver: &Arc<SemanticExpression>,
        assigned: &HashMap<i32, Vec<Site>>,
        field_written: &HashSet<i32>,
        by_ref: &indexmap::IndexSet<i32>,
    ) -> bool {
        match &receiver.kind {
            SemanticExpressionKind::Local { id, .. } => {
                assigned.get(id).is_some_and(|writes| writes.len() == 1)
                    && !field_written.contains(id)
                    && !by_ref.contains(id)
            }
            SemanticExpressionKind::Parameter { .. } => true,
            _ => false,
        }
    }

    fn root(target: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let mut current = target.clone();
        loop {
            match &current.kind {
                SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    ..
                } => current = receiver.clone(),
                _ => return current,
            }
        }
    }
}
