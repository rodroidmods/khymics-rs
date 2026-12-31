//! Port of `Khymics.Decompiler/Semantics/LockstepAddressRebasing.cs`.

use std::collections::{HashSet, VecDeque};
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};

use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness,
    TypeConstraint,
};

use super::access_path_facts::AccessPathFacts;
use super::definition_coverage::DefinitionCoverage;
use super::semantic_cfg::SemanticCfg;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_flow::SemanticFlow;
use super::semantic_reachability::SemanticReachability;

/// 同步更新的两颗局部：`q` 是对象，`p` 是它上面的地址 `q + C`。在每个使用点若每条到达
/// 路径上 p 此刻就是 `q + C`，这次使用改写成它。只换地址的写法，不挪动任何读写。
pub struct LockstepAddressRebasing;

impl LockstepAddressRebasing {
    pub fn apply(method: SemanticMethod) -> (SemanticMethod, i32) {
        let mut assigned: IndexMap<i32, Vec<Arc<SemanticExpression>>> = IndexMap::new();
        let mut references: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                    continue;
                };
                assigned.entry(*id).or_default().push(value.clone());
                if matches!(target.ty, TypeConstraint::ManagedReference { .. }) {
                    references.insert(*id);
                }
            }
        }
        let mut excluded: HashSet<i32> = DefinitionCoverage::uncovered(&method);
        excluded.extend(
            SemanticDefinitions::by_ref_arguments(&method, None)
                .iter()
                .copied(),
        );
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for node in SemanticExpressionWalk::all_statement(statement) {
                    match &node.kind {
                        SemanticExpressionKind::AddressOf { target }
                            if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                        {
                            if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                                excluded.insert(*id);
                            }
                        }
                        SemanticExpressionKind::Lambda { body, .. } if !body.is_empty() => {
                            for inner_stmt in body.iter() {
                                for loc in SemanticExpressionWalk::all_statement(inner_stmt) {
                                    if let SemanticExpressionKind::Local { id, .. } = &loc.kind {
                                        excluded.insert(*id);
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        let (mut current, mut rebased) = rebase_onto_parameters(method.clone(), &assigned);
        let mut ordered: Vec<(i32, Vec<Arc<SemanticExpression>>)> =
            assigned.iter().map(|(k, v)| (*k, v.clone())).collect();
        ordered.sort_by_key(|(k, _)| *k);
        for (pointer, values) in &ordered {
            if values.len() < 2 || excluded.contains(pointer) {
                continue;
            }
            let Some(displacement) = common_displacement(*pointer, values) else {
                continue;
            };
            let bases: Vec<Arc<SemanticExpression>> = values
                .iter()
                .map(|value| match try_split(value) {
                    Some((basis, _, _)) => basis,
                    None => value.clone(),
                })
                .collect();
            let mut partners: IndexSet<i32> = bases
                .iter()
                .filter_map(|basis| match &basis.kind {
                    SemanticExpressionKind::Local { id, .. } => Some(*id),
                    _ => None,
                })
                .filter(|id| *id != *pointer && references.contains(id) && !excluded.contains(id))
                .collect();
            for (other, other_values) in &assigned {
                if *other != *pointer
                    && references.contains(other)
                    && !excluded.contains(other)
                    && other_values
                        .iter()
                        .any(|value| bases.iter().any(|basis| same_value(basis, value)))
                {
                    partners.insert(*other);
                }
            }
            let mut best_partner = -1i32;
            let mut best_uses: Vec<(i32, usize)> = Vec::new();
            for partner in &partners {
                let uses = related_uses(&current, *pointer, *partner, displacement);
                if uses.len() > best_uses.len() {
                    best_partner = *partner;
                    best_uses = uses;
                }
            }
            if best_uses.is_empty() {
                continue;
            }
            let template = values
                .iter()
                .find(|v| matches!(v.ty, TypeConstraint::ManagedReference { .. }))
                .cloned()
                .unwrap_or_else(|| values[0].clone());
            let _partner_local = find_local(&current, best_partner);
            let template_clone = template.clone();
            let rebuild = move |replacement: Arc<SemanticExpression>| -> Arc<SemanticExpression> {
                match try_split(&template) {
                    Some((_, _, rebuild_fn)) => rebuild_fn(replacement),
                    None => replacement,
                }
            };
            let supplier = || rebuild(template_clone.clone());
            current = rewrite_uses(&current, *pointer, &supplier, &best_uses);
            rebased += best_uses.len() as i32;
        }
        (current, rebased)
    }

    /// 公共常量位移提取：`load(basis_i + C, d)` ≡ `load(basis_i, d + C)`。
    pub fn factor_common_displacement(method: SemanticMethod) -> (SemanticMethod, i32) {
        factor_common_displacement(method)
    }
}

fn factor_common_displacement(method: SemanticMethod) -> (SemanticMethod, i32) {
    let blocks: IndexMap<i32, SemanticBlock> =
        method.blocks.iter().map(|b| (b.id, b.clone())).collect();
    let mut def_sites: IndexMap<i32, Vec<(i32, usize, Arc<SemanticExpression>)>> = IndexMap::new();
    let mut total_reads: IndexMap<i32, i32> = IndexMap::new();
    let mut direct_mem_uses: IndexMap<i32, i32> = IndexMap::new();
    let mut derived_addr_uses: IndexMap<i32, i32> = IndexMap::new();
    let mut disqualified: HashSet<i32> = HashSet::new();
    for block in &method.blocks {
        for (index, statement) in block.statements.iter().enumerate() {
            let mut assign_target: Option<Arc<SemanticExpression>> = None;
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                assign_target = Some(target.clone());
                def_sites
                    .entry(*id)
                    .or_default()
                    .push((block.id, index, value.clone()));
                if let Some((derived_base, _)) = try_split_address(value)
                    && let SemanticExpressionKind::Local { id: derived_id, .. } = &derived_base.kind
                    && *derived_id != *id
                {
                    *derived_addr_uses.entry(*derived_id).or_insert(0) += 1;
                }
            }
            if let SemanticStatementKind::StoreIntrinsic { .. } = &statement.kind
                && let Some(store_addr) = store_address(statement)
                && let SemanticExpressionKind::Local { id, .. } = &store_addr.kind
            {
                *direct_mem_uses.entry(*id).or_insert(0) += 1;
            }
            let mut skipped_target = false;
            for node in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::Lambda { body, graph, .. } = &node.kind {
                    let mut inners: Vec<&SemanticStatement> = body.iter().collect();
                    if let Some(graph) = graph {
                        for b in graph.blocks.iter() {
                            inners.extend(b.statements.iter());
                        }
                    }
                    for inner in inners {
                        for cap in SemanticExpressionWalk::all_statement(inner) {
                            if let SemanticExpressionKind::Local { id, .. } = &cap.kind {
                                disqualified.insert(*id);
                            }
                        }
                    }
                }
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &node.kind
                    && matches!(
                        name.as_ref(),
                        "load.unknown" | "load.compound" | "load.field_candidate"
                    )
                    && matches!(
                        arguments.first().map(|a| &a.kind),
                        Some(SemanticExpressionKind::Local { .. })
                    )
                    && (arguments.len() == 1
                        || SemanticConstants::try_int64(&arguments[1]).is_some())
                    && let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
                {
                    *direct_mem_uses.entry(*id).or_insert(0) += 1;
                }
                if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                    if !skipped_target
                        && assign_target
                            .as_ref()
                            .is_some_and(|t| std::ptr::eq(t.as_ref(), node.as_ref()))
                    {
                        skipped_target = true;
                        continue;
                    }
                    *total_reads.entry(*id).or_insert(0) += 1;
                }
            }
        }
    }
    let single_defs: IndexMap<i32, (i32, usize, Arc<SemanticExpression>)> = def_sites
        .iter()
        .filter_map(|(id, list)| (list.len() == 1).then(|| (*id, list[0].clone())))
        .collect();
    let mut excluded_pointers: HashSet<i32> = DefinitionCoverage::uncovered(&method);
    excluded_pointers.extend(
        SemanticDefinitions::by_ref_arguments(&method, None)
            .iter()
            .copied(),
    );
    for block in &method.blocks {
        for statement in block.statements.iter() {
            for node in SemanticExpressionWalk::all_statement(statement) {
                match &node.kind {
                    SemanticExpressionKind::AddressOf { target }
                        if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                    {
                        if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                            excluded_pointers.insert(*id);
                        }
                    }
                    SemanticExpressionKind::Lambda { body, .. } if !body.is_empty() => {
                        for inner in body.iter() {
                            for loc in SemanticExpressionWalk::all_statement(inner) {
                                if let SemanticExpressionKind::Local { id, .. } = &loc.kind {
                                    excluded_pointers.insert(*id);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    let cfg = SemanticCfg::build(&method, None);
    let mut plan: IndexMap<i32, PlanEntry> = IndexMap::new();
    let mut ordered_defs: Vec<(i32, Vec<(i32, usize, Arc<SemanticExpression>)>)> =
        def_sites.iter().map(|(k, v)| (*k, v.clone())).collect();
    ordered_defs.sort_by_key(|(k, _)| *k);
    for (pointer, defs) in &ordered_defs {
        let allowed_uses = direct_mem_uses.get(pointer).copied().unwrap_or(0)
            + derived_addr_uses.get(pointer).copied().unwrap_or(0);
        if defs.len() < 2
            || disqualified.contains(pointer)
            || excluded_pointers.contains(pointer)
            || allowed_uses == 0
            || total_reads.get(pointer).copied().unwrap_or(0) != allowed_uses
        {
            continue;
        }
        let mut common_offset: Option<i64> = None;
        let mut common_type: Option<TypeConstraint> = None;
        let mut type_consistent = true;
        let mut bases: IndexMap<(i32, usize), Arc<SemanticExpression>> = IndexMap::new();
        let mut ok = true;
        for (block_id, stmt_index, raw_value) in defs {
            let mut candidate = raw_value.clone();
            let mut alias_from: Option<(i32, usize)> = None;
            if let SemanticExpressionKind::Local { id: alias_id, .. } = &candidate.kind
                && *alias_id != *pointer
                && let Some((alias_block, alias_index, alias_value)) = single_defs.get(alias_id)
            {
                candidate = alias_value.clone();
                alias_from = Some((*alias_block, *alias_index));
            }
            let Some((basis, offset)) = try_split_address(&candidate) else {
                ok = false;
                break;
            };
            if offset == 0
                || mentions(&basis, *pointer)
                || !matches!(
                    &basis.ty,
                    TypeConstraint::ManagedReference { ty: Some(_), .. }
                )
                || common_offset.is_some_and(|prev| prev != offset)
            {
                ok = false;
                break;
            }
            match &common_type {
                None => common_type = Some(basis.ty.clone()),
                Some(existing) => {
                    let same = AccessPathFacts::same_type(
                        match existing {
                            TypeConstraint::ManagedReference { ty: Some(k), .. } => Some(k),
                            _ => None,
                        },
                        match &basis.ty {
                            TypeConstraint::ManagedReference { ty: Some(k), .. } => Some(k),
                            _ => None,
                        },
                    );
                    if !same {
                        type_consistent = false;
                    }
                }
            }
            if let Some(from) = alias_from {
                let used_locals: HashSet<i32> = SemanticExpressionWalk::all(Some(&basis))
                    .iter()
                    .filter_map(|n| match &n.kind {
                        SemanticExpressionKind::Local { id, .. } => Some(*id),
                        _ => None,
                    })
                    .collect();
                let used_params: HashSet<i32> = SemanticExpressionWalk::all(Some(&basis))
                    .iter()
                    .filter_map(|n| match &n.kind {
                        SemanticExpressionKind::Parameter { index, .. } => Some(*index),
                        _ => None,
                    })
                    .collect();
                let basis_reads_memory = SemanticExpressionWalk::all(Some(&basis))
                    .iter()
                    .any(|node| {
                        matches!(
                            node.kind,
                            SemanticExpressionKind::Field { .. }
                                | SemanticExpressionKind::ArrayElement { .. }
                                | SemanticExpressionKind::Dereference { .. }
                                | SemanticExpressionKind::Call { .. }
                                | SemanticExpressionKind::NewObject { .. }
                        ) || matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref().starts_with("load."))
                            || matches!(node.ty, TypeConstraint::ManagedByRef { .. })
                    });
                if (!used_locals.is_empty() || !used_params.is_empty() || basis_reads_memory)
                    && is_any_modified_between(
                        &blocks,
                        &cfg,
                        from,
                        (*block_id, *stmt_index),
                        &used_locals,
                        &used_params,
                        basis_reads_memory,
                    )
                {
                    ok = false;
                    break;
                }
            }
            common_offset = Some(offset);
            bases.insert((*block_id, *stmt_index), basis);
        }
        if ok && let Some(displacement) = common_offset {
            plan.insert(
                *pointer,
                PlanEntry {
                    offset: displacement,
                    common_type: if type_consistent { common_type } else { None },
                    bases,
                },
            );
        }
    }
    // 基址本身也在计划里的留给下一轮。
    let deferred: Vec<i32> = plan
        .iter()
        .filter_map(|(id, entry)| {
            entry
                .bases
                .values()
                .any(|basis| matches!(&basis.kind, SemanticExpressionKind::Local { id: bid, .. } if plan.contains_key(bid)))
                .then_some(*id)
        })
        .collect();
    for id in deferred {
        plan.shift_remove(&id);
    }
    if plan.is_empty() {
        return (method, 0);
    }
    let factored = std::cell::Cell::new(0i32);
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    for block in &method.blocks {
        let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
        let mut changed = false;
        for index in 0..statements.len() {
            if let SemanticStatementKind::Assign { target, .. } = &statements[index].kind
                && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
                && let Some(def_plan) = plan.get(target_id)
                && let Some(new_basis) = def_plan.bases.get(&(block.id, index))
            {
                let next_target = if def_plan.common_type.is_some()
                    && matches!(target.ty, TypeConstraint::Unknown { .. })
                {
                    Arc::new(SemanticExpression {
                        kind: target.kind.clone(),
                        ty: def_plan.common_type.clone().expect("common type"),
                        evidence: target.evidence.clone(),
                    })
                } else {
                    target.clone()
                };
                if let SemanticStatementKind::Assign {
                    target: t,
                    value: v,
                } = &mut statements[index].kind
                {
                    *t = next_target;
                    *v = new_basis.clone();
                }
                changed = true;
                factored.set(factored.get() + 1);
                continue;
            }
            if let SemanticStatementKind::Assign { value, .. } = &statements[index].kind
                && let Some(rewritten_value) = try_rewrite_derived_address(value, &plan)
            {
                if let SemanticStatementKind::Assign { value: v, .. } = &mut statements[index].kind
                {
                    *v = rewritten_value;
                }
                changed = true;
                factored.set(factored.get() + 1);
                continue;
            }
            if let SemanticStatementKind::StoreIntrinsic { name, arguments, access_width, value_count, zero_from } = &statements[index].kind.clone()
                && store_address(&statements[index]).is_some_and(|a| matches!(&a.kind, SemanticExpressionKind::Local { id, .. } if plan.contains_key(id)))
            {
                let store_addr = store_address(&statements[index]).expect("addr");
                let SemanticExpressionKind::Local { id: store_id, .. } = &store_addr.kind else {
                    unreachable!()
                };
                let store_plan = &plan[store_id];
                let has_disp = arguments.len() >= 3
                    && SemanticConstants::try_int64(arguments.last().expect("last")).is_some();
                let old_disp = if has_disp {
                    SemanticConstants::try_int64(arguments.last().expect("last")).unwrap_or(0)
                } else {
                    0
                };
                let addr_at = if has_disp { arguments.len() - 2 } else { arguments.len() - 1 };
                let mut new_args: Vec<SemanticExpression> = arguments.to_vec();
                new_args[addr_at] = if store_plan.common_type.is_some()
                    && matches!(store_addr.ty, TypeConstraint::Unknown { .. })
                {
                    SemanticExpression {
                        kind: store_addr.kind.clone(),
                        ty: store_plan.common_type.clone().expect("common type"),
                        evidence: store_addr.evidence.clone(),
                    }
                } else {
                    (*store_addr).clone()
                };
                let new_disp = displacement_expr(old_disp + store_plan.offset, &statements[index].evidence);
                if has_disp {
                    let last = new_args.len() - 1;
                    new_args[last] = new_disp;
                } else {
                    new_args.push(new_disp);
                }
                statements[index] = SemanticStatement {
                    kind: SemanticStatementKind::StoreIntrinsic {
                        name: name.clone(),
                        arguments: Arc::from(new_args),
                        access_width: *access_width,
                        value_count: *value_count,
                        zero_from: *zero_from,
                    },
                    evidence: statements[index].evidence.clone(),
                };
                changed = true;
                factored.set(factored.get() + 1);
            }
            let updated = SemanticExpressionMap::map_statement(
                &statements[index].clone(),
                &|expr: Arc<SemanticExpression>| {
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } = &expr.kind
                        && matches!(
                            name.as_ref(),
                            "load.unknown" | "load.compound" | "load.field_candidate"
                        )
                        && matches!(
                            arguments.first().map(|a| &a.kind),
                            Some(SemanticExpressionKind::Local { .. })
                        )
                        && let SemanticExpressionKind::Local { id: load_id, .. } =
                            &arguments[0].kind
                        && let Some(load_plan) = plan.get(load_id)
                    {
                        let has_disp = arguments.len() >= 2
                            && SemanticConstants::try_int64(&arguments[1]).is_some();
                        if arguments.len() == 1 || has_disp {
                            let old_disp = if has_disp {
                                SemanticConstants::try_int64(&arguments[1]).unwrap_or(0)
                            } else {
                                0
                            };
                            let next_addr = if load_plan.common_type.is_some()
                                && matches!(arguments[0].ty, TypeConstraint::Unknown { .. })
                            {
                                SemanticExpression {
                                    kind: arguments[0].kind.clone(),
                                    ty: load_plan.common_type.clone().expect("common type"),
                                    evidence: arguments[0].evidence.clone(),
                                }
                            } else {
                                arguments[0].clone()
                            };
                            let mut new_args: Vec<SemanticExpression> = arguments.to_vec();
                            new_args[0] = next_addr;
                            let new_disp =
                                displacement_expr(old_disp + load_plan.offset, &expr.evidence);
                            factored.set(factored.get() + 1);
                            if has_disp {
                                new_args[1] = new_disp;
                            } else {
                                new_args.push(new_disp);
                            }
                            let mut e = (*expr).clone();
                            if let SemanticExpressionKind::RuntimeIntrinsic {
                                arguments: a, ..
                            } = &mut e.kind
                            {
                                *a = Arc::from(new_args);
                            }
                            return Arc::new(e);
                        }
                    }
                    expr
                },
            );
            if !std::ptr::eq(&updated, &statements[index]) {
                statements[index] = updated;
                changed = true;
            }
        }
        if changed {
            rewritten.insert(
                block.id,
                SemanticBlock::with_exception_successors(
                    block.id,
                    statements,
                    block.exception_successors.clone(),
                ),
            );
        }
    }
    if factored.get() == 0 {
        (method, 0)
    } else {
        (
            SemanticReachability::keep_reachable(&method, &rewritten),
            factored.get(),
        )
    }
}

fn displacement_expr(
    offset: i64,
    evidence: &khymics_core::evidence::EvidenceSet,
) -> SemanticExpression {
    SemanticExpression::constant(
        ConstValue::I64(offset),
        TypeConstraint::Integer {
            width: 64,
            signedness: Signedness::Signed,
            evidence: evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        },
        evidence.clone(),
    )
}

struct PlanEntry {
    offset: i64,
    common_type: Option<TypeConstraint>,
    bases: IndexMap<(i32, usize), Arc<SemanticExpression>>,
}

fn try_rewrite_derived_address(
    value: &Arc<SemanticExpression>,
    plan: &IndexMap<i32, PlanEntry>,
) -> Option<Arc<SemanticExpression>> {
    let (basis, old_offset, _rebuild) = try_split_full(value)?;
    let SemanticExpressionKind::Local { id: base_id, .. } = &basis.kind else {
        return None;
    };
    let base_plan = plan.get(base_id)?;
    let next_base =
        if base_plan.common_type.is_some() && matches!(basis.ty, TypeConstraint::Unknown { .. }) {
            Arc::new(SemanticExpression {
                kind: basis.kind.clone(),
                ty: base_plan.common_type.clone().expect("common type"),
                evidence: basis.evidence.clone(),
            })
        } else {
            basis.clone()
        };
    let new_offset = displacement_expr(old_offset + base_plan.offset, &value.evidence);
    Some(rebuild_with_offset(value, &next_base, &new_offset))
}

fn rebuild_with_offset(
    value: &Arc<SemanticExpression>,
    replacement: &Arc<SemanticExpression>,
    new_offset: &SemanticExpression,
) -> Arc<SemanticExpression> {
    match &value.kind {
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
            ..
        } if operator.as_ref() == "+" => {
            if SemanticConstants::try_int64(right).is_some() {
                let mut e = (**value).clone();
                if let SemanticExpressionKind::Binary {
                    left: l, right: r, ..
                } = &mut e.kind
                {
                    *l = replacement.clone();
                    *r = Arc::new((*new_offset).clone());
                }
                Arc::new(e)
            } else {
                let mut e = (**value).clone();
                if let SemanticExpressionKind::Binary {
                    left: l, right: r, ..
                } = &mut e.kind
                {
                    *l = Arc::new((*new_offset).clone());
                    *r = replacement.clone();
                }
                Arc::new(e)
            }
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if name.as_ref() == "ptr.add" && arguments.len() == 2 => {
            let mut e = (**value).clone();
            if let SemanticExpressionKind::RuntimeIntrinsic { arguments: a, .. } = &mut e.kind {
                if SemanticConstants::try_int64(&arguments[0]).is_some() {
                    *a = Arc::from(vec![(*new_offset).clone(), (**replacement).clone()]);
                } else {
                    *a = Arc::from(vec![(**replacement).clone(), (*new_offset).clone()]);
                }
            }
            Arc::new(e)
        }
        _ => {
            let mut e = (**value).clone();
            if let SemanticExpressionKind::RuntimeIntrinsic { arguments: a, .. } = &mut e.kind {
                *a = Arc::from(vec![(**replacement).clone(), (*new_offset).clone()]);
            }
            Arc::new(e)
        }
    }
}

fn is_any_modified_between(
    blocks: &IndexMap<i32, SemanticBlock>,
    cfg: &SemanticCfg,
    start: (i32, usize),
    end: (i32, usize),
    tracked_locals: &HashSet<i32>,
    tracked_params: &HashSet<i32>,
    basis_reads_memory: bool,
) -> bool {
    let mut visited: HashSet<i32> = HashSet::new();
    let mut queue: VecDeque<(i32, usize)> = VecDeque::new();
    queue.push_back((start.0, start.1 + 1));
    while let Some((bid, from_index)) = queue.pop_front() {
        let Some(blk) = blocks.get(&bid) else {
            continue;
        };
        let limit = if bid == end.0 && from_index <= end.1 {
            end.1
        } else {
            blk.statements.len()
        };
        for i in from_index..limit {
            let stmt = &blk.statements[i];
            if basis_reads_memory && writes_memory(stmt) {
                return true;
            }
            if let SemanticStatementKind::Assign { target, .. } = &stmt.kind {
                match &target.kind {
                    SemanticExpressionKind::Local { id, .. } if tracked_locals.contains(id) => {
                        return true;
                    }
                    SemanticExpressionKind::Parameter { index, .. }
                        if tracked_params.contains(index) =>
                    {
                        return true;
                    }
                    _ => {}
                }
            }
            for root in SemanticExpressionWalk::roots(stmt) {
                for by_ref in SemanticFlow::by_ref_locals(&root) {
                    if tracked_locals.contains(&by_ref) {
                        return true;
                    }
                }
                for node in SemanticExpressionWalk::all(Some(&root)) {
                    match &node.kind {
                        SemanticExpressionKind::AddressOf { target } => match &target.kind {
                            SemanticExpressionKind::Local { id, .. }
                                if tracked_locals.contains(id) =>
                            {
                                return true;
                            }
                            SemanticExpressionKind::Parameter { index, .. }
                                if tracked_params.contains(index) =>
                            {
                                return true;
                            }
                            _ => {}
                        },
                        SemanticExpressionKind::Call {
                            arguments,
                            parameter_types,
                            ..
                        } => {
                            for (a, param_ty) in parameter_types.iter().enumerate() {
                                if matches!(param_ty, TypeConstraint::ManagedByRef { .. })
                                    && matches!(arguments.get(a).map(|x| &x.kind),
                                        Some(SemanticExpressionKind::Parameter { index, .. }) if tracked_params.contains(index))
                                {
                                    return true;
                                }
                            }
                        }
                        SemanticExpressionKind::NewObject {
                            arguments,
                            parameter_types,
                            ..
                        } => {
                            for (a, param_ty) in parameter_types.iter().enumerate() {
                                if matches!(param_ty, TypeConstraint::ManagedByRef { .. })
                                    && matches!(arguments.get(a).map(|x| &x.kind),
                                        Some(SemanticExpressionKind::Parameter { index, .. }) if tracked_params.contains(index))
                                {
                                    return true;
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        if bid == end.0 && from_index <= end.1 {
            continue;
        }
        for succ in cfg.successors_of(bid, true).iter() {
            if visited.insert(*succ) {
                queue.push_back((*succ, 0));
            }
        }
    }
    false
}

fn writes_memory(statement: &SemanticStatement) -> bool {
    if matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. }) {
        return true;
    }
    if let SemanticStatementKind::Assign { target, .. } = &statement.kind
        && !matches!(
            target.kind,
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
        )
    {
        return true;
    }
    SemanticExpressionWalk::all_statement(statement).iter().any(|node| {
        matches!(
            node.kind,
            SemanticExpressionKind::Call { .. }
                | SemanticExpressionKind::NewObject { .. }
                | SemanticExpressionKind::NewArray { .. }
        ) || matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if matches!(name.as_ref(), "call.unknown" | "call.memcpy" | "call.memmove" | "call.memset"))
    })
}

fn rebase_onto_parameters(
    method: SemanticMethod,
    assigned: &IndexMap<i32, Vec<Arc<SemanticExpression>>>,
) -> (SemanticMethod, i32) {
    let candidates: HashSet<i32> = assigned
        .iter()
        .filter_map(|(id, values)| (values.len() >= 2).then_some(*id))
        .collect();
    if candidates.is_empty() {
        return (method.clone(), 0);
    }
    let definitions = SemanticDefinitions::collect(&method);
    let mut assigned_parameters: HashSet<i32> = HashSet::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let SemanticExpressionKind::Parameter { index, .. } = &target.kind
            {
                assigned_parameters.insert(*index);
            }
            for node in SemanticExpressionWalk::all_statement(statement) {
                match &node.kind {
                    SemanticExpressionKind::AddressOf { target }
                        if matches!(target.kind, SemanticExpressionKind::Parameter { .. }) =>
                    {
                        if let SemanticExpressionKind::Parameter { index, .. } = &target.kind {
                            assigned_parameters.insert(*index);
                        }
                    }
                    SemanticExpressionKind::Call {
                        arguments,
                        parameter_types,
                        ..
                    } => {
                        for (a, param_ty) in parameter_types.iter().enumerate() {
                            if matches!(param_ty, TypeConstraint::ManagedByRef { .. })
                                && matches!(
                                    arguments.get(a).map(|x| &x.kind),
                                    Some(SemanticExpressionKind::Parameter { .. })
                                )
                                && let SemanticExpressionKind::Parameter { index, .. } =
                                    &arguments[a].kind
                            {
                                assigned_parameters.insert(*index);
                            }
                        }
                    }
                    SemanticExpressionKind::NewObject {
                        arguments,
                        parameter_types,
                        ..
                    } => {
                        for (a, param_ty) in parameter_types.iter().enumerate() {
                            if matches!(param_ty, TypeConstraint::ManagedByRef { .. })
                                && matches!(
                                    arguments.get(a).map(|x| &x.kind),
                                    Some(SemanticExpressionKind::Parameter { .. })
                                )
                                && let SemanticExpressionKind::Parameter { index, .. } =
                                    &arguments[a].kind
                            {
                                assigned_parameters.insert(*index);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    let mut single_local_sites: IndexMap<i32, (i32, usize)> = IndexMap::new();
    let mut pointer_sites: IndexMap<i32, HashSet<(i32, usize)>> = IndexMap::new();
    for block in &method.blocks {
        for (index, statement) in block.statements.iter().enumerate() {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                if assigned.get(id).is_some_and(|defs| defs.len() == 1) {
                    single_local_sites.insert(*id, (block.id, index));
                }
                if candidates.contains(id) {
                    pointer_sites
                        .entry(*id)
                        .or_default()
                        .insert((block.id, index));
                }
            }
        }
    }
    let mut addresses: IndexMap<
        i32,
        Option<(Arc<SemanticExpression>, i64, Arc<SemanticExpression>)>,
    > = IndexMap::new();
    for block in &method.blocks {
        for (index, statement) in block.statements.iter().enumerate() {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id: pointer, .. } = &target.kind else {
                continue;
            };
            if !candidates.contains(pointer) {
                continue;
            }
            if addresses.get(pointer).is_some_and(|known| known.is_none()) {
                continue;
            }
            let resolved = if matches!(value.kind, SemanticExpressionKind::Local { .. }) {
                SemanticDefinitions::reaching(value, &method, block, index, None)
            } else {
                value.clone()
            };
            let Some((basis, displacement)) = try_split_address(&resolved) else {
                addresses.insert(*pointer, None);
                continue;
            };
            if displacement == 0 {
                addresses.insert(*pointer, None);
                continue;
            }
            let candidate_root: Option<Arc<SemanticExpression>> = {
                let derefed = SemanticDefinitions::deref(&basis, &definitions);
                if let SemanticExpressionKind::Parameter { index, .. } = &derefed.kind
                    && !assigned_parameters.contains(index)
                {
                    Some(derefed.clone())
                } else if let SemanticExpressionKind::Local { id: basis_id, .. } = &basis.kind
                    && *basis_id != *pointer
                    && single_local_sites.contains_key(basis_id)
                {
                    Some(basis.clone())
                } else {
                    None
                }
            };
            let compatible = match (
                candidate_root.clone(),
                addresses.get(pointer).cloned().flatten(),
            ) {
                (Some(root), Some((seen_root, seen_disp, _))) => {
                    same_fixed_root(&seen_root, &root) && seen_disp == displacement
                }
                (Some(_), None) => true,
                _ => false,
            };
            if candidate_root.is_none() || !compatible {
                addresses.insert(*pointer, None);
                continue;
            }
            addresses.insert(
                *pointer,
                Some((
                    candidate_root.expect("root"),
                    displacement,
                    resolved.clone(),
                )),
            );
        }
    }
    let by_id: IndexMap<i32, SemanticBlock> =
        method.blocks.iter().map(|b| (b.id, b.clone())).collect();
    let mut current = method.clone();
    let mut rebased = 0i32;
    let mut ordered: Vec<(
        i32,
        Option<(Arc<SemanticExpression>, i64, Arc<SemanticExpression>)>,
    )> = addresses.iter().map(|(k, v)| (*k, v.clone())).collect();
    ordered.sort_by_key(|(k, _)| *k);
    for (pointer, address) in &ordered {
        let Some((root, displacement, sample)) = address else {
            continue;
        };
        if let SemanticExpressionKind::Local { id: root_id, .. } = &root.kind
            && (!single_local_sites.contains_key(root_id)
                || !pointer_sites.get(pointer).is_some_and(|defs| {
                    !root_redefined_between(&by_id, defs, *pointer, single_local_sites[root_id])
                }))
        {
            continue;
        }
        let mut uses: Vec<(i32, usize)> = Vec::new();
        for block in &current.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                if addresses_through(statement, *pointer) {
                    uses.push((block.id, index));
                }
            }
        }
        if uses.is_empty() {
            continue;
        }
        let displacement_value = *displacement;
        let root_clone = root.clone();
        let sample_clone = sample.clone();
        let make_address = move || -> Arc<SemanticExpression> {
            Arc::new(SemanticExpression::new(
                SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: Arc::from("ptr.add"),
                    arguments: Arc::from(vec![
                        SemanticExpression::constant(
                            ConstValue::I64(displacement_value),
                            TypeConstraint::Integer {
                                width: 64,
                                signedness: Signedness::Unknown,
                                evidence: sample_clone.evidence.clone(),
                                is_character: false,
                                is_zero_literal: false,
                            },
                            sample_clone.evidence.clone(),
                        ),
                        (*root_clone).clone(),
                    ]),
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
                root_clone.ty.clone(),
                sample_clone.evidence.clone(),
            ))
        };
        current = rewrite_uses(&current, *pointer, &make_address, &uses);
        rebased += uses.len() as i32;
    }
    (current, rebased)
}

fn same_fixed_root(left: &SemanticExpression, right: &SemanticExpression) -> bool {
    match (&left.kind, &right.kind) {
        (
            SemanticExpressionKind::Parameter { index: a, .. },
            SemanticExpressionKind::Parameter { index: b, .. },
        ) => a == b,
        (
            SemanticExpressionKind::Local { id: a, .. },
            SemanticExpressionKind::Local { id: b, .. },
        ) => a == b,
        _ => false,
    }
}

fn root_redefined_between(
    blocks: &IndexMap<i32, SemanticBlock>,
    pointer_defs: &HashSet<(i32, usize)>,
    pointer_id: i32,
    root_site: (i32, usize),
) -> bool {
    let mut visited: HashSet<i32> = HashSet::new();
    let mut work: VecDeque<(i32, usize)> = VecDeque::new();
    for (block_id, def_index) in pointer_defs {
        work.push_back((*block_id, def_index + 1));
    }
    while let Some((block_id, start)) = work.pop_front() {
        let Some(block) = blocks.get(&block_id) else {
            continue;
        };
        let mut killed = false;
        for i in start..block.statements.len() {
            if block_id == root_site.0 && i == root_site.1 {
                return true;
            }
            if let SemanticStatementKind::Assign { target, .. } = &block.statements[i].kind
                && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == pointer_id)
            {
                killed = true;
                break;
            }
        }
        if killed {
            continue;
        }
        for successor in SemanticReachability::successors(block) {
            if visited.insert(successor) {
                work.push_back((successor, 0));
            }
        }
    }
    false
}

#[derive(Clone)]
struct Facts {
    address: Option<Arc<SemanticExpression>>,
    partner: Option<Arc<SemanticExpression>>,
    related: bool,
}

impl Facts {
    fn nothing() -> Facts {
        Facts {
            address: None,
            partner: None,
            related: false,
        }
    }
}

fn related_uses(
    method: &SemanticMethod,
    pointer: i32,
    partner: i32,
    displacement: i64,
) -> Vec<(i32, usize)> {
    let blocks: IndexMap<i32, SemanticBlock> =
        method.blocks.iter().map(|b| (b.id, b.clone())).collect();
    let order = SemanticFlow::reverse_post_order(method, None);
    let predecessors = SemanticFlow::predecessors(method, false, None);
    let landings: HashSet<i32> = method
        .blocks
        .iter()
        .flat_map(|b| b.exception_successors.iter().copied())
        .collect();
    let indirect: Vec<i32> = method
        .blocks
        .iter()
        .filter(|b| {
            b.statements
                .iter()
                .any(|s| matches!(s.kind, SemanticStatementKind::IndirectBranch { .. }))
        })
        .map(|b| b.id)
        .collect();
    let entry_facts = |id: i32,
                       exits: &IndexMap<i32, Facts>,
                       predecessors: &IndexMap<i32, Vec<i32>>|
     -> Option<Facts> {
        if id == method.entry_block_id || landings.contains(&id) {
            return Some(Facts::nothing());
        }
        let mut merged: Option<Facts> = None;
        for predecessor in predecessors
            .get(&id)
            .cloned()
            .unwrap_or_default()
            .iter()
            .chain(indirect.iter())
        {
            if let Some(facts) = exits.get(predecessor) {
                merged = Some(match merged {
                    None => facts.clone(),
                    Some(current) => meet_facts(&current, facts),
                });
            }
        }
        merged
    };
    let mut exits: IndexMap<i32, Facts> = IndexMap::new();
    let mut converged = false;
    for _round in 0..64 {
        converged = true;
        for id in &order {
            let Some(mut facts) = entry_facts(*id, &exits, &predecessors) else {
                continue;
            };
            for statement in blocks[id].statements.iter() {
                facts = step_facts(statement, facts, pointer, partner, displacement);
            }
            match exits.get(id) {
                Some(old) if same_facts(old, &facts) => {}
                _ => {
                    exits.insert(*id, facts);
                    converged = false;
                }
            }
        }
        if converged {
            break;
        }
    }
    let mut uses: Vec<(i32, usize)> = Vec::new();
    if !converged {
        return uses;
    }
    for id in &order {
        let Some(mut facts) = entry_facts(*id, &exits, &predecessors) else {
            continue;
        };
        for (index, statement) in blocks[id].statements.iter().enumerate() {
            if facts.related && addresses_through(statement, pointer) {
                uses.push((*id, index));
            }
            facts = step_facts(statement, facts, pointer, partner, displacement);
        }
    }
    uses
}

fn meet_facts(left: &Facts, right: &Facts) -> Facts {
    Facts {
        address: match (&left.address, &right.address) {
            (Some(a), Some(b)) if same_value(a, b) => Some(a.clone()),
            _ => None,
        },
        partner: match (&left.partner, &right.partner) {
            (Some(a), Some(b)) if same_value(a, b) => Some(a.clone()),
            _ => None,
        },
        related: left.related && right.related,
    }
}

fn same_facts(left: &Facts, right: &Facts) -> bool {
    left.related == right.related
        && same_optional(&left.address, &right.address)
        && same_optional(&left.partner, &right.partner)
}

fn same_optional(a: &Option<Arc<SemanticExpression>>, b: &Option<Arc<SemanticExpression>>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => same_value(x, y),
        _ => false,
    }
}

fn step_facts(
    statement: &SemanticStatement,
    mut facts: Facts,
    pointer: i32,
    partner: i32,
    displacement: i64,
) -> Facts {
    // 交给调用按引用传出的局部，调用回来就不一定是原值。
    for root in SemanticExpressionWalk::roots(statement) {
        for id in SemanticFlow::by_ref_locals(&root) {
            facts = forget_facts(facts, id, pointer, partner);
        }
    }
    if writes_memory(statement) {
        facts = invalidate_field_facts(facts);
    }
    let SemanticStatementKind::Assign { target, value } = &statement.kind else {
        return facts;
    };
    match &target.kind {
        SemanticExpressionKind::Local { id, .. } if *id == pointer => {
            let partner_known = if facts.partner.as_ref().is_some_and(|p| mentions(p, pointer)) {
                None
            } else {
                facts.partner.clone()
            };
            let Some((basis, offset)) = try_split_address(value) else {
                return Facts {
                    address: None,
                    partner: partner_known,
                    related: false,
                };
            };
            if offset != displacement || mentions(&basis, pointer) {
                return Facts {
                    address: None,
                    partner: partner_known,
                    related: false,
                };
            }
            let related = matches!(&basis.kind, SemanticExpressionKind::Local { id: direct, .. } if *direct == partner)
                || partner_known
                    .as_ref()
                    .is_some_and(|known| same_value(known, &basis));
            Facts {
                address: is_trackable(&basis).then_some(basis),
                partner: partner_known,
                related,
            }
        }
        SemanticExpressionKind::Local { id, .. } if *id == partner => {
            let related = facts
                .address
                .as_ref()
                .is_some_and(|pending| same_value(pending, value));
            Facts {
                address: if facts.address.as_ref().is_some_and(|a| mentions(a, partner)) {
                    None
                } else {
                    facts.address.clone()
                },
                partner: if is_trackable(value) && !mentions(value, partner) {
                    Some(value.clone())
                } else {
                    None
                },
                related,
            }
        }
        SemanticExpressionKind::Local { id, .. } => forget_facts(facts, *id, pointer, partner),
        SemanticExpressionKind::Parameter { index, .. } => Facts {
            address: if facts
                .address
                .as_ref()
                .is_some_and(|a| mentions_parameter(a, *index))
            {
                None
            } else {
                facts.address.clone()
            },
            partner: if facts
                .partner
                .as_ref()
                .is_some_and(|p| mentions_parameter(p, *index))
            {
                None
            } else {
                facts.partner.clone()
            },
            related: facts.related,
        },
        _ => facts,
    }
}

fn forget_facts(facts: Facts, id: i32, pointer: i32, partner: i32) -> Facts {
    Facts {
        address: if id == pointer || facts.address.as_ref().is_some_and(|a| mentions(a, id)) {
            None
        } else {
            facts.address.clone()
        },
        partner: if id == partner || facts.partner.as_ref().is_some_and(|p| mentions(p, id)) {
            None
        } else {
            facts.partner.clone()
        },
        related: facts.related && id != pointer && id != partner,
    }
}

fn invalidate_field_facts(facts: Facts) -> Facts {
    Facts {
        address: if reads_field(facts.address.as_deref()) {
            None
        } else {
            facts.address.clone()
        },
        partner: if reads_field(facts.partner.as_deref()) {
            None
        } else {
            facts.partner.clone()
        },
        related: facts.related,
    }
}

fn reads_field(expression: Option<&SemanticExpression>) -> bool {
    expression.is_some_and(|expr| {
        SemanticExpressionWalk::all(Some(&Arc::new(expr.clone())))
            .iter()
            .any(|item| matches!(item.kind, SemanticExpressionKind::Field { .. }))
    })
}

fn is_trackable(expression: &SemanticExpression) -> bool {
    SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
        .iter()
        .all(|item| {
            matches!(
                item.kind,
                SemanticExpressionKind::Local { .. }
                    | SemanticExpressionKind::Parameter { .. }
                    | SemanticExpressionKind::Constant { .. }
                    | SemanticExpressionKind::Field { .. }
                    | SemanticExpressionKind::Binary { .. }
                    | SemanticExpressionKind::Unary { .. }
            ) || matches!(&item.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "ptr.add")
        })
}

fn same_value(left: &SemanticExpression, right: &SemanticExpression) -> bool {
    match (&left.kind, &right.kind) {
        (
            SemanticExpressionKind::Local { id: a, .. },
            SemanticExpressionKind::Local { id: b, .. },
        ) => a == b,
        (
            SemanticExpressionKind::Parameter { index: a, .. },
            SemanticExpressionKind::Parameter { index: b, .. },
        ) => a == b,
        (SemanticExpressionKind::Constant { .. }, SemanticExpressionKind::Constant { .. }) => {
            SemanticConstants::try_int64(left).is_some()
                && SemanticConstants::try_int64(left) == SemanticConstants::try_int64(right)
        }
        (
            SemanticExpressionKind::Field {
                key: ka,
                receiver: ra,
                is_static: sa,
            },
            SemanticExpressionKind::Field {
                key: kb,
                receiver: rb,
                is_static: sb,
            },
        ) => {
            sa == sb
                && ka == kb
                && match (ra, rb) {
                    (None, None) => true,
                    (Some(a), Some(b)) => same_value(a, b),
                    _ => false,
                }
        }
        (
            SemanticExpressionKind::Binary {
                operator: oa,
                left: la,
                right: ra,
            },
            SemanticExpressionKind::Binary {
                operator: ob,
                left: lb,
                right: rb,
            },
        ) => oa == ob && same_value(la, lb) && same_value(ra, rb),
        (
            SemanticExpressionKind::Unary {
                operator: oa,
                operand: pa,
            },
            SemanticExpressionKind::Unary {
                operator: ob,
                operand: pb,
            },
        ) => oa == ob && same_value(pa, pb),
        (
            SemanticExpressionKind::RuntimeIntrinsic {
                name: na,
                arguments: aa,
                ..
            },
            SemanticExpressionKind::RuntimeIntrinsic {
                name: nb,
                arguments: ab,
                ..
            },
        ) if na.as_ref() == "ptr.add"
            && nb.as_ref() == "ptr.add"
            && aa.len() == 2
            && ab.len() == 2 =>
        {
            same_value(&aa[0], &ab[0]) && same_value(&aa[1], &ab[1])
        }
        _ => false,
    }
}

fn mentions(expression: &SemanticExpression, id: i32) -> bool {
    SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
        .iter()
        .any(|item| matches!(&item.kind, SemanticExpressionKind::Local { id: other, .. } if *other == id))
}

fn mentions_parameter(expression: &SemanticExpression, index: i32) -> bool {
    SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
        .iter()
        .any(|item| matches!(&item.kind, SemanticExpressionKind::Parameter { index: other, .. } if *other == index))
}

fn addresses_through(statement: &SemanticStatement, pointer: i32) -> bool {
    let stored = store_address(statement);
    if matches!(&stored, Some(a) if matches!(&a.kind, SemanticExpressionKind::Local { id, .. } if *id == pointer))
    {
        return true;
    }
    SemanticExpressionWalk::all_statement(statement)
        .iter()
        .any(|item| {
            matches!(&item.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
            if name.as_ref().starts_with("load.")
                && matches!(arguments.first().map(|a| &a.kind),
                    Some(SemanticExpressionKind::Local { id, .. }) if *id == pointer))
        })
}

fn store_address(statement: &SemanticStatement) -> Option<Arc<SemanticExpression>> {
    let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind else {
        return None;
    };
    if arguments.len() < 2 {
        return None;
    }
    if SemanticConstants::try_int64(arguments.last()?).is_some() && arguments.len() >= 3 {
        Some(Arc::new(arguments[arguments.len() - 2].clone()))
    } else {
        Some(Arc::new(arguments.last()?.clone()))
    }
}

fn find_local(method: &SemanticMethod, id: i32) -> Arc<SemanticExpression> {
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && matches!(&target.kind, SemanticExpressionKind::Local { id: target_id, .. } if *target_id == id)
                && matches!(target.ty, TypeConstraint::ManagedReference { .. })
            {
                return target.clone();
            }
        }
    }
    for block in &method.blocks {
        for statement in block.statements.iter() {
            for node in SemanticExpressionWalk::all_statement(statement) {
                if matches!(&node.kind, SemanticExpressionKind::Local { id: found, .. } if *found == id)
                {
                    return node.clone();
                }
            }
        }
    }
    Arc::new(SemanticExpression::local(
        id,
        None,
        TypeConstraint::unknown(khymics_core::evidence::EvidenceSet::empty()),
        khymics_core::evidence::EvidenceSet::empty(),
    ))
}

fn rewrite_uses<F>(
    method: &SemanticMethod,
    pointer: i32,
    address: &F,
    uses: &[(i32, usize)],
) -> SemanticMethod
where
    F: Fn() -> Arc<SemanticExpression>,
{
    let mut by_block: IndexMap<i32, Vec<usize>> = IndexMap::new();
    for (block_id, index) in uses {
        by_block.entry(*block_id).or_default().push(*index);
    }
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    for block in &method.blocks {
        let Some(indices) = by_block.get(&block.id) else {
            continue;
        };
        let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
        for index in indices {
            let mut statement = statements[*index].clone();
            if let SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                value_count,
                zero_from,
            } = &statement.kind
            {
                let addr_arc = store_address(&statement);
                if let Some(SemanticExpressionKind::Local { id, .. }) =
                    addr_arc.as_ref().map(|a| &a.kind)
                    && *id == pointer
                {
                    let at = if arguments.len() >= 3
                        && SemanticConstants::try_int64(arguments.last().expect("last")).is_some()
                    {
                        arguments.len() - 2
                    } else {
                        arguments.len() - 1
                    };
                    let mut new_args: Vec<SemanticExpression> = arguments.to_vec();
                    new_args[at] = (*address()).clone();
                    statement = SemanticStatement {
                        kind: SemanticStatementKind::StoreIntrinsic {
                            name: name.clone(),
                            arguments: Arc::from(new_args),
                            access_width: *access_width,
                            value_count: *value_count,
                            zero_from: *zero_from,
                        },
                        evidence: statement.evidence.clone(),
                    };
                }
            }
            statements[*index] = match &statement.kind {
                SemanticStatementKind::Assign { target, .. }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                {
                    SemanticExpressionMap::map_statement(&statement, &|expr: Arc<
                        SemanticExpression,
                    >| {
                        replace_load_address(expr, pointer, address)
                    })
                }
                _ => SemanticExpressionMap::map_statement(&statement, &|expr: Arc<
                    SemanticExpression,
                >| {
                    replace_load_address(expr, pointer, address)
                }),
            };
        }
        rewritten.insert(
            block.id,
            SemanticBlock::with_exception_successors(
                block.id,
                statements,
                block.exception_successors.clone(),
            ),
        );
    }
    SemanticReachability::keep_reachable(method, &rewritten)
}

fn replace_load_address<F>(
    node: Arc<SemanticExpression>,
    pointer: i32,
    address: &F,
) -> Arc<SemanticExpression>
where
    F: Fn() -> Arc<SemanticExpression>,
{
    if let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &node.kind
        && name.as_ref().starts_with("load.")
        && matches!(arguments.first().map(|a| &a.kind),
            Some(SemanticExpressionKind::Local { id, .. }) if *id == pointer)
    {
        let mut expr = (*node).clone();
        if let SemanticExpressionKind::RuntimeIntrinsic {
            arguments: args, ..
        } = &mut expr.kind
        {
            let mut new_args = args.to_vec();
            new_args[0] = (*address()).clone();
            *args = Arc::from(new_args);
        }
        return Arc::new(expr);
    }
    node
}

fn try_split_address(value: &SemanticExpression) -> Option<(Arc<SemanticExpression>, i64)> {
    if let Some((basis, displacement)) = try_split(value).map(|(b, d, _)| (b, d)) {
        return Some((basis, displacement));
    }
    if let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &value.kind
        && matches!(
            name.as_ref(),
            "arm64.address_writeback" | "arm64.store_writeback"
        )
        && arguments.len() == 2
        && let Some(step) = SemanticConstants::try_int64(&arguments[1])
    {
        return Some((Arc::new(arguments[0].clone()), step));
    }
    None
}

fn common_displacement(pointer: i32, values: &[Arc<SemanticExpression>]) -> Option<i64> {
    let mut common: Option<i64> = None;
    for value in values {
        let (basis, displacement) = try_split(value).map(|(b, d, _)| (b, d))?;
        if displacement == 0 || mentions(&basis, pointer) {
            return None;
        }
        if common.is_some_and(|seen| seen != displacement) {
            return None;
        }
        common = Some(displacement);
    }
    common
}

fn try_split(
    value: &SemanticExpression,
) -> Option<(
    Arc<SemanticExpression>,
    i64,
    Box<dyn Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>>,
)> {
    match &value.kind {
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "+"
            && let Some(displacement) = SemanticConstants::try_int64(right) =>
        {
            let template = value.clone();
            Some((
                left.clone(),
                displacement,
                Box::new(move |replacement| {
                    let mut e = template.clone();
                    if let SemanticExpressionKind::Binary { left: l, .. } = &mut e.kind {
                        *l = replacement;
                    }
                    Arc::new(e)
                }),
            ))
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "+"
            && let Some(displacement) = SemanticConstants::try_int64(left) =>
        {
            let template = value.clone();
            Some((
                right.clone(),
                displacement,
                Box::new(move |replacement| {
                    let mut e = template.clone();
                    if let SemanticExpressionKind::Binary { right: r, .. } = &mut e.kind {
                        *r = replacement;
                    }
                    Arc::new(e)
                }),
            ))
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if name.as_ref() == "ptr.add" && arguments.len() == 2 => {
            if let Some(displacement) = SemanticConstants::try_int64(&arguments[0]) {
                let template = value.clone();
                let second = arguments[1].clone();
                return Some((
                    Arc::new(second),
                    displacement,
                    Box::new(move |replacement| {
                        let mut e = template.clone();
                        if let SemanticExpressionKind::RuntimeIntrinsic { arguments: a, .. } =
                            &mut e.kind
                        {
                            let mut args: Vec<SemanticExpression> = (**a).to_vec();
                            args[1] = (*replacement).clone();
                            *a = Arc::from(args);
                        }
                        Arc::new(e)
                    }),
                ));
            }
            if let Some(displacement) = SemanticConstants::try_int64(&arguments[1]) {
                let template = value.clone();
                let first = arguments[0].clone();
                return Some((
                    Arc::new(first),
                    displacement,
                    Box::new(move |replacement| {
                        let mut e = template.clone();
                        if let SemanticExpressionKind::RuntimeIntrinsic { arguments: a, .. } =
                            &mut e.kind
                        {
                            let mut args: Vec<SemanticExpression> = (**a).to_vec();
                            args[0] = (*replacement).clone();
                            *a = Arc::from(args);
                        }
                        Arc::new(e)
                    }),
                ));
            }
            None
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if matches!(
            name.as_ref(),
            "arm64.address_writeback" | "arm64.store_writeback"
        ) && arguments.len() == 2
            && let Some(displacement) = SemanticConstants::try_int64(&arguments[1]) =>
        {
            let step = arguments[1].clone();
            let evidence = value.evidence.clone();
            Some((
                Arc::new(arguments[0].clone()),
                displacement,
                Box::new(move |replacement| {
                    Arc::new(SemanticExpression::new(
                        SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                            name: Arc::from("ptr.add"),
                            arguments: Arc::from(vec![step.clone(), (*replacement).clone()]),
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
                        replacement.ty.clone(),
                        evidence.clone(),
                    ))
                }),
            ))
        }
        _ => None,
    }
}

fn try_split_full(
    value: &Arc<SemanticExpression>,
) -> Option<(
    Arc<SemanticExpression>,
    i64,
    Box<dyn Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>>,
)> {
    try_split(value)
}
