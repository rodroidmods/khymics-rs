//! Port of `Khymics.Decompiler/Semantics/AccessPaths/AccessPathFolding.ChunkCopy.cs`.
//!
//! `SplitChunkCopies` 主体、`SplitLaneReads` 与各叶子/地址辅助均已 port。

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    ManagedArrayType, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint, TypeConstraintShape,
};
use khymics_core::model::TypeKey;

use super::access_path_facts::AccessPathFacts;
use super::access_path_folding::AccessPathFolding;
use super::access_path_resolver::{AccessPathResolver, SpanPiece};
use super::linear_address::{AddressEvaluator, LinearAddress};
use super::semantic_resolvers::InstanceFieldBinding;

impl AccessPathFolding {
    pub(crate) fn split_chunk_copies(
        method: SemanticMethod,
        resolver: &mut AccessPathResolver,
        folded: &mut i32,
    ) -> SemanticMethod {
        let facts = Arc::new(AccessPathFacts::new(&method, None));
        let mut evaluator = AddressEvaluator::new(facts.clone());
        // reads: local -> (block, index, load, width)
        let mut reads: IndexMap<i32, (i32, i32, Arc<SemanticExpression>, i32)> = IndexMap::new();
        let mut stores: Vec<(i32, i32, SemanticStatement)> = Vec::new();
        let mut escaped: HashSet<i32> = HashSet::new();
        fn escape_into(exprs: &[Arc<SemanticExpression>], escaped: &mut HashSet<i32>) {
            for e in exprs {
                for item in SemanticExpressionWalk::all(Some(e)) {
                    if let SemanticExpressionKind::Local { id, .. } = &item.kind {
                        escaped.insert(*id);
                    }
                }
            }
        }
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { .. })
                    && facts.assign_count(*id) == 1
                    && !facts.is_uncovered(*id)
                    && let Some(width) = Self::chunk_width(value)
                {
                    reads.insert(*id, (block.id, index as i32, value.clone(), width));
                    let all = SemanticExpressionWalk::all(Some(value));
                    escape_into(&all, &mut escaped);
                    continue;
                }
                if matches!(
                    &statement.kind,
                    SemanticStatementKind::StoreIntrinsic { .. }
                ) && let Some(lanes) = Self::store_lanes(statement)
                {
                    stores.push((block.id, index as i32, statement.clone()));
                    // 地址实参里的局部不是被搬的值；lane 值里嵌着的局部（不是整条 lane 本身）也不是。
                    if let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind
                    {
                        let rest: Vec<Arc<SemanticExpression>> = arguments
                            .iter()
                            .skip(lanes.0.len())
                            .map(|a| Arc::new(a.clone()))
                            .collect();
                        escape_into(&rest, &mut escaped);
                    }
                    let non_local_values: Vec<Arc<SemanticExpression>> = lanes
                        .0
                        .iter()
                        .filter(|v| !matches!(v.kind, SemanticExpressionKind::Local { .. }))
                        .cloned()
                        .collect();
                    escape_into(&non_local_values, &mut escaped);
                    continue;
                }
                let all = SemanticExpressionWalk::all_statement(statement);
                escape_into(&all, &mut escaped);
            }
        }

        // 候选：源区间叶子可得。
        let mut sources: IndexMap<i32, (Arc<SemanticExpression>, i64, Vec<SpanPiece>)> =
            IndexMap::new();
        let mut froms: IndexMap<i32, LinearAddress> = IndexMap::new();
        for (id, read) in reads.clone() {
            if escaped.contains(&id) {
                continue;
            }
            evaluator.use_site = Some((read.0, read.1));
            let from = if matches!(&read.2.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.compound")
            {
                Self::compound_address(&read.2, &mut evaluator)
            } else {
                Self::load_address(&read.2, &mut evaluator).0
            };
            evaluator.use_site = None;
            if let Some(from) = from
                && let Some(source) = Self::range_pieces(&from, read.3, resolver)
                && !source.2.is_empty()
            {
                sources.insert(id, source);
                froms.insert(id, from);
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

        // WholeCopies：一条写的各条 lane 恰是从同一颗槽连续读出的几块。
        let (mut wholes, copied) = {
            let mut planned: IndexMap<(i32, i32), Vec<SemanticStatement>> = IndexMap::new();
            let mut copies = 0i32;
            let mut uses: IndexMap<i32, i32> = IndexMap::new();
            for (_, _, store) in &stores {
                if let Some(lanes) = Self::store_lanes(store) {
                    for v in &lanes.0 {
                        if let SemanticExpressionKind::Local { id, .. } = &v.kind {
                            *uses.entry(*id).or_insert(0) += 1;
                        }
                    }
                }
            }
            for (block_id, index, store) in stores.clone() {
                let Some(lanes) = Self::store_lanes(&store) else {
                    continue;
                };
                let ids: Vec<i32> = lanes
                    .0
                    .iter()
                    .map(|v| match &v.kind {
                        SemanticExpressionKind::Local { id, .. } => *id,
                        _ => i32::MIN,
                    })
                    .collect();
                if ids.iter().any(|id| {
                    !sources.contains_key(id)
                        || uses.get(id).copied().unwrap_or(0) != 1
                        || reads.get(id).is_none_or(|r| r.3 != lanes.3)
                }) {
                    continue;
                }
                if HashSet::<i32>::from_iter(ids.iter().copied()).len() != ids.len() {
                    continue;
                }
                let block = reads[&ids[0]].0;
                let positions: Vec<i32> = ids.iter().map(|id| reads[id].1).collect();
                if ids.iter().any(|id| reads[id].0 != block)
                    || positions.iter().max().unwrap() - positions.iter().min().unwrap() + 1
                        != ids.len() as i32
                    || ids.iter().enumerate().any(|(lane_idx, id)| {
                        !Self::same_linear(
                            &froms[id],
                            &froms[&ids[0]],
                            lane_idx as i64 * lanes.3 as i64,
                        )
                    })
                {
                    continue;
                }
                evaluator.use_site = Some((block_id, index));
                let target = evaluator.evaluate_with_displacement(&lanes.1, lanes.2).0;
                evaluator.use_site = None;
                let width = lanes.3 * ids.len() as i32;
                let evidence = store.evidence.clone();
                let unknown = TypeConstraint::unknown(evidence.clone());
                let whole_src = Self::resolve_sized(
                    resolver,
                    &froms[&ids[0]],
                    &unknown,
                    &evidence,
                    width,
                    false,
                );
                let whole_dst = target.as_ref().and_then(|t| {
                    Self::resolve_sized(resolver, t, &unknown, &evidence, width, false)
                });
                let (Some(whole), Some(slot)) = (whole_src, whole_dst) else {
                    continue;
                };
                let (
                    TypeConstraint::ManagedValue {
                        ty: source_type, ..
                    },
                    TypeConstraint::ManagedValue {
                        ty: target_type, ..
                    },
                ) = (&whole.ty, &slot.ty)
                else {
                    continue;
                };
                if !super::access_path_facts::same_type(Some(source_type), Some(target_type))
                    || resolver.value_size(source_type) != Some(width)
                {
                    continue;
                }
                let first = *positions.iter().min().unwrap();
                let first_id = ids[positions.iter().position(|p| *p == first).unwrap()];
                let read_evidence = reads[&first_id].2.evidence.clone();
                let temporary = Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Local {
                        id: next,
                        preferred_name: None,
                        ssa_identity: 0,
                    },
                    ty: whole.ty.clone(),
                    evidence: read_evidence.clone(),
                });
                next += 1;
                for id in &ids {
                    planned.insert(
                        (block, reads[id].1),
                        if reads[id].1 == first {
                            vec![SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: temporary.clone(),
                                    value: whole.clone(),
                                },
                                evidence: read_evidence.clone(),
                            }]
                        } else {
                            Vec::new()
                        },
                    );
                    sources.shift_remove(id);
                }
                planned.insert(
                    (block_id, index),
                    vec![SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: slot,
                            value: temporary,
                        },
                        evidence: evidence.clone(),
                    }],
                );
                copies += 1;
            }
            (planned, copies)
        };
        *folded += copied;
        let mut placeholders: IndexMap<i32, (i32, i32)> = IndexMap::new();
        let mut next_placeholder: i32 = -1;
        let make_temporary = |placeholders: &mut IndexMap<i32, (i32, i32)>,
                              next_placeholder: &mut i32,
                              chunk: i32,
                              leaf: i32,
                              ty: TypeConstraint| {
            let id = *next_placeholder;
            *next_placeholder -= 1;
            placeholders.insert(id, (chunk, leaf));
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Local {
                    id,
                    preferred_name: None,
                    ssa_identity: 0,
                },
                ty,
                evidence: khymics_core::evidence::EvidenceSet::empty(),
            })
        };

        let mut plans: IndexMap<(i32, i32), Vec<SemanticStatement>> = IndexMap::new();
        let mut used: HashSet<i32> = HashSet::new();
        loop {
            let mut changed = false;
            plans.clear();
            used.clear();
            for (block_id, index, store) in stores.clone() {
                let Some(lanes) = Self::store_lanes(&store) else {
                    continue;
                };
                if !lanes.0.iter().any(|v| {
                    matches!(&v.kind, SemanticExpressionKind::Local { id, .. } if sources.contains_key(id))
                }) {
                    continue;
                }
                evaluator.use_site = Some((block_id, index));
                let target = evaluator.evaluate_raw(&lanes.1).0;
                evaluator.use_site = None;
                let Some(target) = target else {
                    continue;
                };
                let mut assignments: Option<Vec<SemanticStatement>> = Some(Vec::new());
                let mut chunks: Vec<i32> = Vec::new();
                for (lane_idx, value) in lanes.0.iter().enumerate() {
                    let mut at = target.clone();
                    at.offset = target
                        .offset
                        .wrapping_add(lanes.2)
                        .wrapping_add(lane_idx as i64 * lanes.3 as i64);
                    let Some(at) = AddressEvaluator::rebase(Some(at)) else {
                        assignments = None;
                        break;
                    };
                    if let SemanticExpressionKind::Local { id, .. } = &value.kind
                        && sources.contains_key(id)
                    {
                        let source = sources[id].clone();
                        if reads[id].3 != lanes.3 {
                            assignments = None;
                            break;
                        }
                        let Some(destination) = Self::range_pieces(&at, lanes.3, resolver) else {
                            assignments = None;
                            break;
                        };
                        if !Self::same_pieces(&source.2, source.1, &destination.2, destination.1) {
                            assignments = None;
                            break;
                        }
                        chunks.push(*id);
                        let mut list = assignments.take().unwrap();
                        for (leaf_idx, piece) in destination.2.iter().enumerate() {
                            let temporary = make_temporary(
                                &mut placeholders,
                                &mut next_placeholder,
                                *id,
                                leaf_idx as i32,
                                piece.path.last().unwrap().ty.clone(),
                            );
                            list.push(SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: Self::chain(
                                        &destination.0,
                                        &piece.path,
                                        &store.evidence,
                                    ),
                                    value: temporary,
                                },
                                evidence: store.evidence.clone(),
                            });
                        }
                        assignments = Some(list);
                        continue;
                    }
                    let mut dummy_next = 1_000_000i32;
                    let (resolved, _) = Self::lane_assignments(
                        value,
                        &at,
                        lanes.3,
                        &store.evidence,
                        None,
                        resolver,
                        &mut dummy_next,
                        None,
                        -1,
                    );
                    match resolved {
                        Some(resolved) => assignments.as_mut().unwrap().extend(resolved),
                        None => {
                            assignments = None;
                            break;
                        }
                    }
                }
                let Some(assignments) = assignments else {
                    for value in &lanes.0 {
                        if let SemanticExpressionKind::Local { id, .. } = &value.kind
                            && sources.shift_remove(id).is_some()
                        {
                            changed = true;
                        }
                    }
                    continue;
                };
                plans.insert((block_id, index), assignments);
                used.extend(chunks.iter().copied());
            }
            if !changed {
                break;
            }
        }

        for (position, whole) in wholes.drain(..) {
            plans.insert(position, whole);
        }
        if plans.is_empty() {
            return method;
        }

        let mut temporaries: IndexMap<(i32, i32), Arc<SemanticExpression>> = IndexMap::new();
        for id in &used {
            let read = reads[id].clone();
            let source = sources[id].clone();
            let evidence = read.2.evidence.clone();
            let mut locals: Vec<Arc<SemanticExpression>> = Vec::new();
            for piece in &source.2 {
                let temporary = Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Local {
                        id: next,
                        preferred_name: None,
                        ssa_identity: 0,
                    },
                    ty: piece.path.last().unwrap().ty.clone(),
                    evidence: evidence.clone(),
                });
                next += 1;
                locals.push(temporary);
            }
            for (leaf, temporary) in locals.iter().enumerate() {
                temporaries.insert((*id, leaf as i32), temporary.clone());
            }
            plans.insert(
                (read.0, read.1),
                locals
                    .iter()
                    .zip(source.2.iter())
                    .map(|(temporary, piece)| SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: temporary.clone(),
                            value: Self::chain(&source.0, &piece.path, &evidence),
                        },
                        evidence: evidence.clone(),
                    })
                    .collect(),
            );
        }
        *folded += used.len() as i32;
        let blocks: Vec<SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| {
                let mut statements: Vec<SemanticStatement> = Vec::new();
                for (index, statement) in block.statements.iter().enumerate() {
                    if let Some(split) = plans.get(&(block.id, index as i32)) {
                        for stmt in split {
                            statements.push(
                                khymics_core::ir::SemanticExpressionMap::map_statement(
                                    stmt,
                                    &|expr| {
                                        if let SemanticExpressionKind::Local { id, .. } = &expr.kind
                                            && *id < 0
                                            && let Some(key) = placeholders.get(id)
                                            && let Some(real) = temporaries.get(key)
                                        {
                                            return real.clone();
                                        }
                                        expr
                                    },
                                ),
                            );
                        }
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
            .collect();
        Self::with_blocks(&method, blocks)
    }

    /// 读进来只是为了原样写走的 q 值：只赋值一次、每次使用都是一次写里的整条 lane。
    pub(crate) fn chunk_copied_locals(
        method: &SemanticMethod,
        facts: &AccessPathFacts,
    ) -> HashSet<i32> {
        let mut chunks: HashSet<i32> = HashSet::new();
        let mut escaped: HashSet<i32> = HashSet::new();
        let mentioned = |exprs: Vec<Arc<SemanticExpression>>, escaped: &mut HashSet<i32>| {
            for e in exprs {
                for item in SemanticExpressionWalk::all(Some(&e)) {
                    if let SemanticExpressionKind::Local { id, .. } = &item.kind {
                        escaped.insert(*id);
                    }
                }
            }
        };
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.compound")
                    && Self::chunk_width(value).is_some()
                    && facts.assign_count(*id) == 1
                {
                    chunks.insert(*id);
                    let loads: Vec<Arc<SemanticExpression>> =
                        SemanticExpressionWalk::all(Some(value));
                    mentioned(loads, &mut escaped);
                } else if let SemanticStatementKind::StoreIntrinsic { arguments, .. } =
                    &statement.kind
                    && let Some(lanes) = Self::store_lanes(statement)
                {
                    let mut exprs: Vec<Arc<SemanticExpression>> = arguments
                        .iter()
                        .skip(lanes.0.len())
                        .map(|a| Arc::new(a.clone()))
                        .collect();
                    for v in &lanes.0 {
                        if !matches!(v.kind, SemanticExpressionKind::Local { .. }) {
                            exprs.push(v.clone());
                        }
                    }
                    mentioned(exprs, &mut escaped);
                } else {
                    let all = SemanticExpressionWalk::all_statement(statement);
                    mentioned(all, &mut escaped);
                }
            }
        }
        chunks.retain(|c| !escaped.contains(c));
        chunks
    }

    /// 整块读进 SIMD 寄存器、之后只按 lane 取用：在原来的读那一点把每条用到的 lane 读成窄读进临时量。
    pub(crate) fn split_lane_reads(
        method: &SemanticMethod,
        resolver: &mut AccessPathResolver,
    ) -> SemanticMethod {
        let mut definitions: IndexMap<i32, (i32, i32, Arc<SemanticExpression>)> = IndexMap::new();
        let mut counts: IndexMap<i32, i32> = IndexMap::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    *counts.entry(*id).or_insert(0) += 1;
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } = &value.kind
                        && name.as_ref() == "load.compound"
                        && !arguments.is_empty()
                        && arguments.len() <= 2
                        && AccessPathFacts::is_loose_pure(&Arc::new(arguments[0].clone()), 0)
                        && (arguments.len() == 1
                            || AccessPathFacts::try_integer(&arguments[1]).is_some())
                    {
                        definitions.insert(*id, (block.id, index as i32, value.clone()));
                    }
                }
            }
        }
        // 每颗候选用到的 lane（序号 → 宽度与类型）；在取用之外出现就不拆。
        let mut lanes: IndexMap<i32, BTreeMap<i64, (TypeConstraint, i32)>> = IndexMap::new();
        let mut spoiled: HashSet<i32> = HashSet::new();
        fn visit(
            expression: &Arc<SemanticExpression>,
            is_target: bool,
            definitions: &IndexMap<i32, (i32, i32, Arc<SemanticExpression>)>,
            lanes: &mut IndexMap<i32, BTreeMap<i64, (TypeConstraint, i32)>>,
            spoiled: &mut HashSet<i32>,
        ) {
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &expression.kind
                && name.as_ref() == "load.compound_part"
                && arguments.len() == 2
                && let SemanticExpressionKind::Local { id: source_id, .. } = &arguments[0].kind
                && definitions.contains_key(source_id)
            {
                let lane_opt = AccessPathFacts::try_integer(&arguments[1]);
                let width_opt = AccessPathFolding::lane_bytes(expression);
                let bad_width = match lanes.get(source_id) {
                    Some(seen) if !seen.is_empty() => {
                        seen.values().next().map(|v| v.1) != width_opt
                    }
                    _ => false,
                };
                let bad_type = lanes
                    .get(source_id)
                    .and_then(|seen| lane_opt.and_then(|l| seen.get(&l)))
                    .is_some_and(|same| {
                        !TypeConstraintShape::same(Some(&same.0), Some(&expression.ty))
                    });
                if lane_opt.is_none()
                    || lane_opt.is_some_and(|l| l < 0)
                    || width_opt.is_none()
                    || bad_width
                    || bad_type
                {
                    spoiled.insert(*source_id);
                    return;
                }
                let lane = lane_opt.unwrap();
                let width = width_opt.unwrap();
                lanes
                    .entry(*source_id)
                    .or_default()
                    .insert(lane, (expression.ty.clone(), width));
                return;
            }
            if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                && definitions.contains_key(id)
                && !is_target
            {
                spoiled.insert(*id);
                return;
            }
            for child in SemanticExpressionWalk::children(expression) {
                visit(&child, false, definitions, lanes, spoiled);
            }
        }
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let is_assign = matches!(statement.kind, SemanticStatementKind::Assign { .. });
                for root in SemanticExpressionWalk::roots(statement) {
                    let is_target = is_assign
                        && matches!(&statement.kind, SemanticStatementKind::Assign { target, .. } if Arc::ptr_eq(target, &root));
                    visit(&root, is_target, &definitions, &mut lanes, &mut spoiled);
                }
            }
        }
        let facts = Arc::new(AccessPathFacts::new(method, None));
        let mut evaluator = AddressEvaluator::new(facts);
        let chosen: HashSet<i32> = definitions
            .keys()
            .copied()
            .filter(|id| {
                counts.get(id).copied().unwrap_or(0) == 1
                    && !spoiled.contains(id)
                    && lanes.contains_key(id)
                    && Self::split_lane_resolvable(
                        &definitions[id],
                        &lanes[id],
                        &mut evaluator,
                        resolver,
                    )
            })
            .collect();
        if chosen.is_empty() {
            return method.clone();
        }
        let mut next: i32;
        let mut max_seen = -1i32;
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for expr in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &expr.kind {
                        max_seen = max_seen.max(*id);
                    }
                }
            }
        }
        next = max_seen.max(0) + 1;
        let mut temporaries: IndexMap<(i32, i64), Arc<SemanticExpression>> = IndexMap::new();
        let mut replacements: IndexMap<(i32, i32), Vec<SemanticStatement>> = IndexMap::new();
        for id in &chosen {
            let (block_id, index, load) = &definitions[id];
            let offset = match &load.kind {
                SemanticExpressionKind::RuntimeIntrinsic { arguments, .. }
                    if arguments.len() == 2 =>
                {
                    AccessPathFacts::try_integer(&arguments[1]).unwrap_or(0)
                }
                _ => 0,
            };
            let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &load.kind else {
                unreachable!()
            };
            let mut statements = Vec::new();
            for (lane, (ty, width)) in &lanes[id] {
                let temporary = Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Local {
                        id: next,
                        preferred_name: None,
                        ssa_identity: 0,
                    },
                    ty: ty.clone(),
                    evidence: load.evidence.clone(),
                });
                next += 1;
                temporaries.insert((*id, *lane), temporary.clone());
                let narrow = Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                        name: Arc::from("load.unknown"),
                        arguments: Arc::from(vec![
                            arguments[0].clone(),
                            SemanticExpression {
                                kind: SemanticExpressionKind::Constant {
                                    value: khymics_core::ir::ConstValue::I64(
                                        offset + lane * (*width as i64),
                                    ),
                                    written_to_register: false,
                                },
                                ty: TypeConstraint::Integer {
                                    width: 64,
                                    signedness: Signedness::Signed,
                                    evidence: load.evidence.clone(),
                                    is_character: false,
                                    is_zero_literal: false,
                                },
                                evidence: load.evidence.clone(),
                            },
                        ]),
                        access: None,
                        is_slot_address: false,
                        access_width: *width,
                        structure_return: None,
                        calls_resolved_method: false,
                        float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                        argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                        usage_method: None,
                        usage_field: None,
                    },
                    ty: ty.clone(),
                    evidence: load.evidence.clone(),
                });
                statements.push(SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: temporary,
                        value: narrow,
                    },
                    evidence: load.evidence.clone(),
                });
            }
            replacements.insert((*block_id, *index), statements);
        }
        let blocks: Vec<SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| {
                let mut out: Vec<SemanticStatement> = Vec::new();
                for (index, statement) in block.statements.iter().enumerate() {
                    if let Some(split) = replacements.get(&(block.id, index as i32)) {
                        out.extend(split.iter().cloned());
                        continue;
                    }
                    out.push(SemanticExpressionMap::map_statement(
                        statement,
                        &|expression| {
                            if let SemanticExpressionKind::RuntimeIntrinsic {
                                name, arguments, ..
                            } = &expression.kind
                                && name.as_ref() == "load.compound_part"
                                && arguments.len() == 2
                                && let SemanticExpressionKind::Local { id: source_id, .. } =
                                    &arguments[0].kind
                                && chosen.contains(source_id)
                                && let Some(lane) = AccessPathFacts::try_integer(&arguments[1])
                                && let Some(tmp) = temporaries.get(&(*source_id, lane))
                            {
                                return tmp.clone();
                            }
                            expression
                        },
                    ));
                }
                SemanticBlock {
                    id: block.id,
                    statements: out.into(),
                    exception_successors: block.exception_successors.clone(),
                }
            })
            .collect();
        Self::with_blocks(method, blocks)
    }

    fn split_lane_resolvable(
        definition: &(i32, i32, Arc<SemanticExpression>),
        used: &BTreeMap<i64, (TypeConstraint, i32)>,
        evaluator: &mut AddressEvaluator,
        resolver: &mut AccessPathResolver,
    ) -> bool {
        evaluator.use_site = Some((definition.0, definition.1));
        let at = Self::compound_address(&definition.2, evaluator);
        evaluator.use_site = None;
        let Some(at) = at else {
            return false;
        };
        resolver.aggregate = true;
        let aggregate_hit = resolver.resolve(&at, &definition.2.ty, &definition.2.evidence);
        resolver.aggregate = false;
        if matches!(aggregate_hit, Some(ref e) if matches!(e.ty, TypeConstraint::ManagedValue { .. }))
        {
            return false;
        }
        for (lane, (ty, width)) in used {
            resolver.access_bytes = *width;
            let mut shifted = at.clone();
            shifted.offset = at.offset.wrapping_add(lane * (*width as i64));
            let ok = resolver
                .resolve(&shifted, ty, &definition.2.evidence)
                .is_some();
            resolver.access_bytes = 0;
            if !ok {
                return false;
            }
        }
        true
    }

    /// 类型还没定的 lane：宽度在指令上。
    pub(crate) fn lane_bytes(part: &Arc<SemanticExpression>) -> Option<i32> {
        let SemanticExpressionKind::RuntimeIntrinsic { access_width, .. } = &part.kind else {
            return None;
        };
        match &part.ty {
            TypeConstraint::Float { width, .. } if matches!(*width, 32 | 64) => Some(width / 8),
            TypeConstraint::Integer { width, .. } if matches!(*width, 32 | 64) => Some(width / 8),
            TypeConstraint::Unknown { .. } if matches!(*access_width, 4 | 8) => Some(*access_width),
            _ => None,
        }
    }

    /// 两个线性地址同基、同项，位移差 `delta`。
    pub(crate) fn same_linear(address: &LinearAddress, origin: &LinearAddress, delta: i64) -> bool {
        let same_base = match (&address.base, &origin.base) {
            (None, None) => true,
            (Some(a), Some(b)) => AccessPathFacts::same_value(a, b) || a == b,
            _ => false,
        };
        same_base
            && address.offset == origin.offset.wrapping_add(delta)
            && address.terms.len() == origin.terms.len()
            && address.terms.iter().all(|term| {
                origin.terms.iter().any(|other| {
                    other.scale == term.scale
                        && AccessPathFacts::same_value(&other.index, &term.index)
                })
            })
    }

    /// 一次读出整块的宽度。
    pub(crate) fn chunk_width(load: &Arc<SemanticExpression>) -> Option<i32> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, access_width, ..
        } = &load.kind
        else {
            return None;
        };
        match name.as_ref() {
            "load.unknown" if *access_width >= 2 => Some(*access_width),
            "load.compound" if *access_width > 4 => Some(*access_width),
            "load.compound" if *access_width == 0 => Some(16),
            _ => None,
        }
    }

    /// `load.compound(addr[, off])` 的地址。
    pub(crate) fn compound_address(
        load: &Arc<SemanticExpression>,
        evaluator: &mut AddressEvaluator,
    ) -> Option<LinearAddress> {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &load.kind else {
            return None;
        };
        if arguments.is_empty() || arguments.len() > 2 {
            return None;
        }
        let offset = if arguments.len() == 2 {
            AccessPathFacts::try_integer(&arguments[1])?
        } else {
            0
        };
        let base = Arc::new(arguments[0].clone());
        evaluator.evaluate_with_displacement(&base, offset).0
    }

    /// 一次写的各条 lane。
    pub(crate) fn store_lanes(
        store: &SemanticStatement,
    ) -> Option<(
        Vec<Arc<SemanticExpression>>,
        Arc<SemanticExpression>,
        i64,
        i32,
    )> {
        let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &store.kind
        else {
            return None;
        };
        match name.as_ref() {
            "store.unknown"
                if (arguments.len() == 2 || arguments.len() == 3) && *access_width > 0 =>
            {
                let mut offset: i64 = 0;
                if arguments.len() == 3 {
                    offset = AccessPathFacts::try_integer(&arguments[2])?;
                }
                Some((
                    vec![Arc::new(arguments[0].clone())],
                    Arc::new(arguments[1].clone()),
                    offset,
                    *access_width,
                ))
            }
            "store.compound" if arguments.len() >= 3 && *access_width > 0 => {
                let (values, target, displacement) = Self::span_store_parts(store)?;
                if values.is_empty() {
                    return None;
                }
                if access_width % values.len() as i32 == 0 {
                    let lane_width = access_width / values.len() as i32;
                    Some((values, target, displacement, lane_width))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// 一段地址区间所在的容器、起点偏移与区间里的带偏移叶子。
    pub(crate) fn range_pieces(
        at: &LinearAddress,
        width: i32,
        resolver: &mut AccessPathResolver,
    ) -> Option<(Arc<SemanticExpression>, i64, Vec<SpanPiece>)> {
        if let Some(array) = &at.base
            && ManagedArrayType::is_array(&array.ty)
        {
            let (element, stride) = resolver.element_layout(&array.ty)?;
            let vector = ManagedArrayType::VECTOR_OFFSET as i64;
            let mut within = (at.offset - vector).rem_euclid(stride);
            if within < 0 {
                within += stride;
            }
            let mut start = at.clone();
            start.offset = at.offset - within;
            let slot = resolver.resolve(
                &start,
                &TypeConstraint::ManagedValue {
                    ty: element.clone(),
                    evidence: array.evidence.clone(),
                },
                &array.evidence,
            )?;
            let pieces = resolver.pieces_in_span(&element, within, width, 0)?;
            return Some((slot, within, pieces));
        }
        let (container, owner) = Self::span_container(at, resolver)?;
        let pieces = resolver.pieces_in_span(&owner, at.offset, width, 0)?;
        Some((container, at.offset, pieces))
    }

    /// 两段区间的叶子一一对上：个数、相对字节偏移、宽度与类型。
    pub(crate) fn same_pieces(
        left: &[SpanPiece],
        left_base: i64,
        right: &[SpanPiece],
        right_base: i64,
    ) -> bool {
        left.len() == right.len()
            && left.iter().zip(right.iter()).all(|(a, b)| {
                a.offset - left_base == b.offset - right_base
                    && a.width == b.width
                    && TypeConstraintShape::same(
                        Some(&a.path.last().unwrap().ty),
                        Some(&b.path.last().unwrap().ty),
                    )
            })
    }

    /// 供 `SplitCopy` 复用的叶子视图。
    pub(crate) fn range_leaves(
        at: &LinearAddress,
        width: i32,
        resolver: &mut AccessPathResolver,
    ) -> Option<(Arc<SemanticExpression>, Vec<Vec<InstanceFieldBinding>>)> {
        let (container, _, pieces) = Self::range_pieces(at, width, resolver)?;
        Some((container, pieces.into_iter().map(|p| p.path).collect()))
    }

    /// 供 `SplitCopy` 复用的叶子比较：个数、叶子名、类型。
    pub(crate) fn same_leaves(
        left: &[Vec<InstanceFieldBinding>],
        right: &[Vec<InstanceFieldBinding>],
    ) -> bool {
        left.len() == right.len()
            && left.iter().zip(right.iter()).all(|(a, b)| {
                a.last().unwrap().key.name == b.last().unwrap().key.name
                    && TypeConstraintShape::same(
                        Some(&a.last().unwrap().ty),
                        Some(&b.last().unwrap().ty),
                    )
            })
    }

    // C# partial surface; currently unwired.
    #[allow(dead_code)]
    pub(crate) fn quad_width() -> i32 {
        16
    }

    // C# partial surface; currently unwired.
    #[allow(dead_code)]
    pub(crate) fn span_owner_type(arg: &TypeKey) -> TypeKey {
        arg.clone()
    }
}
