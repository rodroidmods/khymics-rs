//! Port of `Khymics.Decompiler/Semantics/SubtypeLoadNarrowing.cs`.

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness,
    TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::access_path_folding::AccessPathFolding;
use super::instance_offset_fields::InstanceOffsetFields;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_dominators::SemanticDominators;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;
use super::unknown_store_folding::UnknownStoreFolding;
use khymics_core::ir::SemanticLocalRenumbering;

/// C# `{struct}Result`（`SemanticMethod Method, int Folded`）— 内部；公开 `apply` 保持既有签名。
pub struct SubtypeLoadNarrowingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// 控制流敏感的子类型收窄与兄弟子类尾合并读拆分。
pub struct SubtypeLoadNarrowing;

struct TestInfo {
    entry: i32,
    after_statement: i32,
    subject: Arc<SemanticExpression>,
    narrowed: TypeKey,
    require_single_predecessor: bool,
}

struct EdgeTest {
    pred_block: i32,
    target_block: i32,
    subject: Arc<SemanticExpression>,
    narrowed: TypeKey,
}

impl SubtypeLoadNarrowing {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        let Some(lookup) = lookup else {
            return method;
        };
        let mut folded = 0i32;
        narrow_tested_load_bases(method, lookup, &mut folded)
    }
}

fn narrow_tested_load_bases(
    method: SemanticMethod,
    lookup: &dyn IInstanceFieldLookup,
    folded: &mut i32,
) -> SemanticMethod {
    let context = method.method.declaring_type.clone();
    let mut predecessors: IndexMap<i32, i32> = IndexMap::new();
    let mut assigned: IndexMap<i32, i32> = IndexMap::new();
    let mut assigned_parameters: IndexSet<i32> = IndexSet::new();
    let mut tests: Vec<TestInfo> = Vec::new();
    let mut edge_tests: Vec<EdgeTest> = Vec::new();
    for block in &method.blocks {
        for (stmt_index, statement) in block.statements.iter().enumerate() {
            match &statement.kind {
                SemanticStatementKind::Branch { target_block } => {
                    *predecessors.entry(*target_block).or_insert(0) += 1;
                }
                SemanticStatementKind::ConditionalBranch {
                    condition,
                    true_block,
                    false_block,
                } => {
                    *predecessors.entry(*true_block).or_insert(0) += 1;
                    *predecessors.entry(*false_block).or_insert(0) += 1;
                    if let SemanticExpressionKind::Binary {
                        operator,
                        left,
                        right,
                    } = &condition.kind
                        && matches!(operator.as_ref(), "!=" | "ne" | "==" | "eq")
                    {
                        let subject_expr = if is_null_or_zero(right) {
                            Some(left.clone())
                        } else if is_null_or_zero(left) {
                            Some(right.clone())
                        } else {
                            None
                        };
                        if let Some(tested) = subject_expr
                            && let SemanticExpressionKind::Unary {
                                operator: uop,
                                operand,
                                ..
                            } = &tested.kind
                            && uop.as_ref() == "as"
                            && matches!(
                                operand.kind,
                                SemanticExpressionKind::Local { .. }
                                    | SemanticExpressionKind::Parameter { .. }
                            )
                            && let TypeConstraint::ManagedReference {
                                ty: Some(narrowed), ..
                            } = &tested.ty
                        {
                            let match_target = if matches!(operator.as_ref(), "!=" | "ne") {
                                *true_block
                            } else {
                                *false_block
                            };
                            tests.push(TestInfo {
                                entry: match_target,
                                after_statement: -1,
                                subject: operand.clone(),
                                narrowed: narrowed.clone(),
                                require_single_predecessor: true,
                            });
                            edge_tests.push(EdgeTest {
                                pred_block: block.id,
                                target_block: match_target,
                                subject: operand.clone(),
                                narrowed: narrowed.clone(),
                            });
                        }
                    }
                }
                SemanticStatementKind::Assign { target, .. } => {
                    if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                        *assigned.entry(*id).or_insert(0) += 1;
                    } else if let SemanticExpressionKind::Parameter { index, .. } = &target.kind {
                        assigned_parameters.insert(*index);
                    }
                }
                _ => {}
            }
            // 块内已经成功执行的显式向下转型，或以严格子类成员为目标的访问。
            for node in SemanticExpressionWalk::all_statement(statement) {
                match &node.kind {
                    SemanticExpressionKind::Unary {
                        operator, operand, ..
                    } if operator.as_ref() == "cast"
                        && matches!(
                            operand.kind,
                            SemanticExpressionKind::Local { .. }
                                | SemanticExpressionKind::Parameter { .. }
                        ) =>
                    {
                        if let TypeConstraint::ManagedReference {
                            ty: Some(cast_to), ..
                        } = &node.ty
                            && let TypeConstraint::ManagedReference {
                                ty: Some(op_type), ..
                            } = &operand.ty
                            && !TypeKey::same_definition(cast_to, op_type)
                        {
                            tests.push(TestInfo {
                                entry: block.id,
                                after_statement: stmt_index as i32,
                                subject: operand.clone(),
                                narrowed: cast_to.clone(),
                                require_single_predecessor: false,
                            });
                        }
                    }
                    SemanticExpressionKind::Field {
                        key,
                        receiver: Some(receiver),
                        is_static: false,
                    } if matches!(
                        receiver.kind,
                        SemanticExpressionKind::Local { .. }
                            | SemanticExpressionKind::Parameter { .. }
                    ) =>
                    {
                        if let TypeConstraint::ManagedReference {
                            ty: Some(rec_type), ..
                        } = &receiver.ty
                            && !TypeKey::same_definition(&key.declaring_type, rec_type)
                        {
                            tests.push(TestInfo {
                                entry: block.id,
                                after_statement: stmt_index as i32,
                                subject: receiver.clone(),
                                narrowed: key.declaring_type.clone(),
                                require_single_predecessor: false,
                            });
                        }
                    }
                    SemanticExpressionKind::Call {
                        method: Some(m),
                        receiver: Some(receiver),
                        ..
                    } if matches!(
                        receiver.kind,
                        SemanticExpressionKind::Local { .. }
                            | SemanticExpressionKind::Parameter { .. }
                    ) =>
                    {
                        if let TypeConstraint::ManagedReference {
                            ty: Some(rec_type), ..
                        } = &receiver.ty
                            && !TypeKey::same_definition(&m.declaring_type, rec_type)
                        {
                            tests.push(TestInfo {
                                entry: block.id,
                                after_statement: stmt_index as i32,
                                subject: receiver.clone(),
                                narrowed: m.declaring_type.clone(),
                                require_single_predecessor: false,
                            });
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let subject_excluded = |subject: &SemanticExpression| -> bool {
        match &subject.kind {
            SemanticExpressionKind::Local { id, .. } => assigned.get(id).copied().unwrap_or(0) > 1,
            SemanticExpressionKind::Parameter { index, .. } => assigned_parameters.contains(index),
            _ => false,
        }
    };
    tests.retain(|test| {
        if test.require_single_predecessor
            && predecessors.get(&test.entry).copied().unwrap_or(0) != 1
        {
            return false;
        }
        if subject_excluded(&test.subject) {
            return false;
        }
        let TypeConstraint::ManagedReference {
            ty: Some(declared), ..
        } = &test.subject.ty
        else {
            return false;
        };
        !TypeKey::same_definition(&test.narrowed, declared)
            && lookup.is_assignable_to(&test.narrowed, declared, Some(&context)) == Some(true)
    });
    edge_tests.retain(|test| {
        if subject_excluded(&test.subject) {
            return false;
        }
        let TypeConstraint::ManagedReference {
            ty: Some(declared), ..
        } = &test.subject.ty
        else {
            return false;
        };
        !TypeKey::same_definition(&test.narrowed, declared)
            && lookup.is_assignable_to(&test.narrowed, declared, Some(&context)) != Some(false)
    });

    if tests.is_empty() {
        return split_sibling_subtype_loads(method, &edge_tests, lookup, folded);
    }

    let dominators = SemanticDominators::compute(&method);
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    let narrowed_loads = std::cell::RefCell::new(0i32);
    for block in &method.blocks {
        let applicable: Vec<&TestInfo> = tests
            .iter()
            .filter(|test| dominators.dominates(test.entry, block.id))
            .collect();
        if applicable.is_empty() {
            continue;
        }
        let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
        let mut changed = false;
        for index in 0..statements.len() {
            // store.unknown/store.compound 的基址收窄（先于表达式重写，同 C#）。
            let mut current_stmt = statements[index].clone();
            if let SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                value_count,
                zero_from,
            } = &current_stmt.kind
                && matches!(name.as_ref(), "store.unknown" | "store.compound")
                && arguments.len() == 3
                && let Some(store_offset) = SemanticConstants::try_int64(&arguments[2])
                && let TypeConstraint::ManagedReference {
                    ty: Some(store_declared),
                    ..
                } = &arguments[1].ty
                && resolve_none(
                    store_declared,
                    store_offset,
                    &arguments[1],
                    lookup,
                    &context,
                    &current_stmt.evidence,
                )
            {
                for test in &applicable {
                    if test.entry == block.id && (index as i32) <= test.after_statement {
                        continue;
                    }
                    if SemanticDefinitions::structurally_equal(
                        &Arc::new(arguments[1].clone()),
                        &test.subject,
                    ) && resolve_some(
                        &test.narrowed,
                        store_offset,
                        &arguments[1],
                        lookup,
                        &context,
                        &current_stmt.evidence,
                    ) {
                        *narrowed_loads.borrow_mut() += 1;
                        let cast = cast_to(&Arc::new(arguments[1].clone()), &test.narrowed);
                        let mut new_arguments = arguments.to_vec();
                        new_arguments[1] = (*cast).clone();
                        current_stmt = SemanticStatement {
                            kind: SemanticStatementKind::StoreIntrinsic {
                                name: name.clone(),
                                arguments: Arc::from(new_arguments),
                                access_width: *access_width,
                                value_count: *value_count,
                                zero_from: *zero_from,
                            },
                            evidence: current_stmt.evidence.clone(),
                        };
                        break;
                    }
                }
            }
            let next = SemanticExpressionMap::map_statement(&current_stmt, &|expression: Arc<
                SemanticExpression,
            >| {
                narrow_load_expr(
                    expression,
                    &applicable,
                    block.id,
                    index,
                    lookup,
                    &context,
                    &mut *narrowed_loads.borrow_mut(),
                )
            });
            if !std::ptr::eq(&next, &current_stmt) {
                statements[index] = next;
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
    *folded += *narrowed_loads.borrow();
    let after_dominated = if rewritten.is_empty() {
        method
    } else {
        SemanticReachability::keep_reachable(&method, &rewritten)
    };
    split_sibling_subtype_loads(after_dominated, &edge_tests, lookup, folded)
}

fn resolve_none(
    owner: &TypeKey,
    offset: i64,
    receiver: &SemanticExpression,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
    evidence: &EvidenceSet,
) -> bool {
    InstanceOffsetFields::resolve(
        owner,
        offset,
        receiver,
        lookup,
        Some(context),
        evidence,
        None,
    )
    .is_none()
}

fn resolve_some(
    owner: &TypeKey,
    offset: i64,
    receiver: &SemanticExpression,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
    evidence: &EvidenceSet,
) -> bool {
    InstanceOffsetFields::resolve(
        owner,
        offset,
        receiver,
        lookup,
        Some(context),
        evidence,
        None,
    )
    .is_some()
}

fn cast_to(basis: &Arc<SemanticExpression>, narrowed: &TypeKey) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression::new(
        SemanticExpressionKind::Unary {
            operator: Arc::from("cast"),
            operand: basis.clone(),
        },
        TypeConstraint::ManagedReference {
            ty: Some(narrowed.clone()),
            evidence: basis.evidence.clone(),
        },
        basis.evidence.clone(),
    ))
}

fn narrow_load_expr(
    expression: Arc<SemanticExpression>,
    applicable: &[&TestInfo],
    block_id: i32,
    index: usize,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
    narrowed_loads: &mut i32,
) -> Arc<SemanticExpression> {
    let (basis, offset): (Arc<SemanticExpression>, i64) =
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && matches!(name.as_ref(), "load.unknown" | "load.compound")
            && arguments.len() == 2
            && let Some(off) = SemanticConstants::try_int64(&arguments[1])
        {
            (Arc::new(arguments[0].clone()), off)
        } else if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && matches!(name.as_ref(), "load.unknown" | "load.compound")
            && arguments.len() == 1
            && let Some((root, baked)) =
                UnknownStoreFolding::try_address(&Arc::new(arguments[0].clone()))
        {
            (root, baked)
        } else {
            return expression;
        };
    let TypeConstraint::ManagedReference {
        ty: Some(declared), ..
    } = &basis.ty
    else {
        return expression;
    };
    if resolve_some(
        declared,
        offset,
        &basis,
        lookup,
        context,
        &expression.evidence,
    ) {
        return expression;
    }
    for test in applicable {
        if test.entry == block_id && (index as i32) <= test.after_statement {
            continue;
        }
        if SemanticDefinitions::structurally_equal(&basis, &test.subject)
            && resolve_some(
                &test.narrowed,
                offset,
                &basis,
                lookup,
                context,
                &expression.evidence,
            )
        {
            *narrowed_loads += 1;
            let cast = cast_to(&basis, &test.narrowed);
            let mut expr = (*expression).clone();
            if let SemanticExpressionKind::RuntimeIntrinsic {
                arguments: args, ..
            } = &mut expr.kind
            {
                *args = Arc::from(vec![
                    (*cast).clone(),
                    SemanticExpression::constant(
                        ConstValue::I64(offset),
                        TypeConstraint::Integer {
                            width: 64,
                            signedness: Signedness::Unknown,
                            evidence: expression.evidence.clone(),
                            is_character: false,
                            is_zero_literal: false,
                        },
                        expression.evidence.clone(),
                    ),
                ]);
            }
            return Arc::new(expr);
        }
    }
    expression
}

fn split_sibling_subtype_loads(
    method: SemanticMethod,
    edge_tests: &[EdgeTest],
    lookup: &dyn IInstanceFieldLookup,
    folded: &mut i32,
) -> SemanticMethod {
    if edge_tests.len() < 2 {
        return method;
    }
    let context = method.method.declaring_type.clone();
    let blocks_by_id: IndexMap<i32, SemanticBlock> =
        method.blocks.iter().map(|b| (b.id, b.clone())).collect();
    let mut incoming_edges: IndexMap<i32, Vec<i32>> = IndexMap::new();
    for block in &method.blocks {
        let mut seen: IndexSet<i32> = IndexSet::new();
        for succ in SemanticReachability::successors(block) {
            if seen.insert(succ) {
                incoming_edges.entry(succ).or_default().push(block.id);
            }
        }
    }
    let mut edge_lookup: IndexMap<(i32, i32), Vec<(Arc<SemanticExpression>, TypeKey)>> =
        IndexMap::new();
    for test in edge_tests {
        edge_lookup
            .entry((test.pred_block, test.target_block))
            .or_default()
            .push((test.subject.clone(), test.narrowed.clone()));
    }
    let edge_subtypes =
        |pred: i32,
         target: i32,
         edge_lookup: &IndexMap<(i32, i32), Vec<(Arc<SemanticExpression>, TypeKey)>>,
         blocks_by_id: &IndexMap<i32, SemanticBlock>,
         incoming_edges: &IndexMap<i32, Vec<i32>>|
         -> Option<Vec<(Arc<SemanticExpression>, TypeKey)>> {
            let mut cur_pred = pred;
            let mut cur_target = target;
            for _ in 0..4 {
                if let Some(direct) = edge_lookup.get(&(cur_pred, cur_target)) {
                    return Some(direct.clone());
                }
                let pred_block = blocks_by_id.get(&cur_pred)?;
                if pred_block.statements.len() != 1 {
                    return None;
                }
                let SemanticStatementKind::Branch { target_block: next } =
                    &pred_block.statements[0].kind
                else {
                    return None;
                };
                if *next != cur_target {
                    return None;
                }
                let above = incoming_edges.get(&cur_pred)?;
                if above.len() != 1 {
                    return None;
                }
                cur_target = cur_pred;
                cur_pred = above[0];
            }
            None
        };

    let mut next_local_id = method
        .blocks
        .iter()
        .flat_map(|b| b.statements.iter())
        .flat_map(|s| SemanticExpressionWalk::all_statement(s))
        .filter_map(|node| match &node.kind {
            SemanticExpressionKind::Local { id, .. }
                if *id < SemanticLocalRenumbering::NESTED_BASE =>
            {
                Some(*id)
            }
            _ => None,
        })
        .max()
        .unwrap_or(0)
        + 1;
    let mut next_block_id = method.blocks.iter().map(|b| b.id).max().unwrap_or(0) + 1;
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    let mut extra_blocks: Vec<SemanticBlock> = Vec::new();
    let mut split_count = 0i32;

    for block in &method.blocks {
        let Some(preds) = incoming_edges.get(&block.id) else {
            continue;
        };
        if preds.len() < 2 {
            continue;
        }
        let preds = preds.clone();
        let current_block = rewritten
            .get(&block.id)
            .cloned()
            .unwrap_or_else(|| block.clone());
        let mut statements: Vec<SemanticStatement> = current_block.statements.to_vec();
        let mut block_changed = false;
        'stmts: for stmt_index in 0..statements.len() {
            let stmt = statements[stmt_index].clone();
            let mut target_load: Option<Arc<SemanticExpression>> = None;
            let mut target_basis: Option<Arc<SemanticExpression>> = None;
            let mut target_offset: i64 = 0;
            let mut edge_plans: Option<Vec<(i32, TypeKey)>> = None;
            for node in SemanticExpressionWalk::all_statement(&stmt) {
                let (basis, offset, load_arc): (
                    Arc<SemanticExpression>,
                    i64,
                    Arc<SemanticExpression>,
                ) = if let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &node.kind
                    && matches!(name.as_ref(), "load.unknown" | "load.compound")
                    && arguments.len() == 2
                    && let Some(off) = SemanticConstants::try_int64(&arguments[1])
                {
                    (Arc::new(arguments[0].clone()), off, node.clone())
                } else if let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &node.kind
                    && matches!(name.as_ref(), "load.unknown" | "load.compound")
                    && arguments.len() == 1
                    && let Some((root, baked)) =
                        UnknownStoreFolding::try_address(&Arc::new(arguments[0].clone()))
                {
                    (root, baked, node.clone())
                } else {
                    continue;
                };
                let TypeConstraint::ManagedReference {
                    ty: Some(declared), ..
                } = &basis.ty
                else {
                    target_load = None;
                    continue;
                };
                if resolve_some(
                    declared,
                    offset,
                    &basis,
                    lookup,
                    &context,
                    &load_arc.evidence,
                ) {
                    target_load = None;
                    continue;
                }
                let mut subject_basis = basis.clone();
                while let SemanticExpressionKind::Unary {
                    operator: uop,
                    operand,
                } = &subject_basis.kind
                {
                    if uop.as_ref() != "cast" {
                        break;
                    }
                    subject_basis = operand.clone();
                }
                let mut matched: Vec<(i32, TypeKey)> = Vec::new();
                let mut all_match = true;
                for pred in &preds {
                    let Some(proven) = edge_subtypes(
                        *pred,
                        block.id,
                        &edge_lookup,
                        &blocks_by_id,
                        &incoming_edges,
                    ) else {
                        all_match = false;
                        break;
                    };
                    let mut chosen: Option<TypeKey> = None;
                    for (subject, narrowed) in &proven {
                        if (SemanticDefinitions::structurally_equal(&basis, subject)
                            || SemanticDefinitions::structurally_equal(&subject_basis, subject))
                            && resolve_some(
                                narrowed,
                                offset,
                                &subject_basis,
                                lookup,
                                &context,
                                &load_arc.evidence,
                            )
                        {
                            chosen = Some(narrowed.clone());
                            break;
                        }
                    }
                    let Some(sub) = chosen else {
                        all_match = false;
                        break;
                    };
                    matched.push((*pred, sub));
                }
                if all_match {
                    target_load = Some(load_arc);
                    target_basis = Some(subject_basis);
                    target_offset = offset;
                    edge_plans = Some(matched);
                    break;
                }
                target_load = None;
            }
            if let (Some(load), Some(basis), Some(plans)) =
                (target_load.clone(), target_basis.clone(), &edge_plans)
            {
                let fresh_local = Arc::new(SemanticExpression::local(
                    next_local_id,
                    None,
                    load.ty.clone(),
                    load.evidence.clone(),
                ));
                next_local_id += 1;
                for (pred_id, subtype) in plans {
                    let cast = cast_to(&basis, subtype);
                    let mut narrowed_load = (*load).clone();
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        arguments: args, ..
                    } = &mut narrowed_load.kind
                    {
                        *args = Arc::from(vec![
                            (*cast).clone(),
                            SemanticExpression::constant(
                                ConstValue::I64(target_offset),
                                TypeConstraint::Integer {
                                    width: 64,
                                    signedness: Signedness::Unknown,
                                    evidence: load.evidence.clone(),
                                    is_character: false,
                                    is_zero_literal: false,
                                },
                                load.evidence.clone(),
                            ),
                        ]);
                    }
                    let load_assign = SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: fresh_local.clone(),
                            value: Arc::new(narrowed_load),
                        },
                        evidence: load.evidence.clone(),
                    };
                    let pred_block = rewritten
                        .get(pred_id)
                        .cloned()
                        .unwrap_or_else(|| blocks_by_id[pred_id].clone());
                    let ends_with_branch = matches!(pred_block.statements.last().map(|s| &s.kind),
                        Some(SemanticStatementKind::Branch { target_block: br }) if *br == block.id);
                    if ends_with_branch && pred_block.exception_successors.is_empty() {
                        let mut new_statements = pred_block.statements.to_vec();
                        let branch_stmt = new_statements.pop().expect("branch");
                        new_statements.push(load_assign);
                        new_statements.push(branch_stmt);
                        rewritten.insert(
                            *pred_id,
                            SemanticBlock::with_exception_successors(
                                *pred_id,
                                new_statements,
                                pred_block.exception_successors.clone(),
                            ),
                        );
                    } else if let Some(last) = pred_block.statements.last()
                        && let SemanticStatementKind::ConditionalBranch {
                            condition,
                            true_block,
                            false_block,
                        } = &last.kind
                    {
                        let edge_block_id = next_block_id;
                        next_block_id += 1;
                        extra_blocks.push(SemanticBlock::with_exception_successors(
                            edge_block_id,
                            vec![
                                load_assign,
                                SemanticStatement {
                                    kind: SemanticStatementKind::Branch {
                                        target_block: block.id,
                                    },
                                    evidence: load.evidence.clone(),
                                },
                            ],
                            Arc::from(Vec::new()),
                        ));
                        let retargeted = SemanticStatement {
                            kind: SemanticStatementKind::ConditionalBranch {
                                condition: condition.clone(),
                                true_block: if *true_block == block.id {
                                    edge_block_id
                                } else {
                                    *true_block
                                },
                                false_block: if *false_block == block.id {
                                    edge_block_id
                                } else {
                                    *false_block
                                },
                            },
                            evidence: last.evidence.clone(),
                        };
                        let mut new_statements = pred_block.statements.to_vec();
                        *new_statements.last_mut().expect("last") = retargeted;
                        rewritten.insert(
                            *pred_id,
                            SemanticBlock::with_exception_successors(
                                *pred_id,
                                new_statements,
                                pred_block.exception_successors.clone(),
                            ),
                        );
                    }
                }
                statements[stmt_index] =
                    SemanticExpressionMap::map_statement(&stmt, &|expr: Arc<
                        SemanticExpression,
                    >| {
                        if std::ptr::eq(expr.as_ref(), load.as_ref())
                            || SemanticDefinitions::structurally_equal(&expr, &load)
                        {
                            fresh_local.clone()
                        } else {
                            expr
                        }
                    });
                block_changed = true;
                split_count += 1;
                break 'stmts;
            }
            if terminator_blocks_further(&stmt) {
                break;
            }
        }
        if block_changed {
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
    if split_count == 0 {
        return method;
    }
    *folded += split_count;
    let mut updated: Vec<SemanticBlock> = method
        .blocks
        .iter()
        .map(|b| rewritten.get(&b.id).cloned().unwrap_or_else(|| b.clone()))
        .collect();
    updated.extend(extra_blocks);
    AccessPathFolding::with_blocks(&method, updated)
}

fn terminator_blocks_further(stmt: &SemanticStatement) -> bool {
    matches!(stmt.kind, SemanticStatementKind::StoreIntrinsic { .. })
        || matches!(&stmt.kind, SemanticStatementKind::Assign { target, .. }
            if matches!(target.kind, SemanticExpressionKind::Field { .. } | SemanticExpressionKind::ArrayElement { .. }))
        || SemanticExpressionWalk::all_statement(stmt).iter().any(|e| {
            matches!(
                e.kind,
                SemanticExpressionKind::Call { .. }
                    | SemanticExpressionKind::NewObject { .. }
                    | SemanticExpressionKind::NewArray { .. }
            ) || matches!(&e.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if name.as_ref().starts_with("call.") || name.as_ref().starts_with("store."))
        })
}

fn is_null_or_zero(expression: &SemanticExpression) -> bool {
    matches!(
        &expression.kind,
        SemanticExpressionKind::Constant {
            value: ConstValue::Null,
            ..
        }
    ) || SemanticConstants::try_int64(expression) == Some(0)
}
