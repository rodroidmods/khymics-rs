//! Port of `Khymics.Decompiler/Semantics/PaddingStoreElimination.cs`.
//! NOTE(port): the two `AccessPathResolver`-based overlap branches need an
//! `Arc<dyn IInstanceFieldLookup>`; the borrowed lookup in the existing
//! signature cannot be upgraded, so those branches use the lookup trait
//! directly (value sizes / field offsets) — see `is_overwritten_by_whole_container_assign`.

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, ManagedArrayType, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness,
    TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::access_path_facts::AccessPathFacts;
use super::linear_address::AddressEvaluator;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{IInstanceFieldLookup, InstanceFieldBinding};

/// C# `{struct}Result` — 内部；公开 `apply` 保持既有签名。
pub struct PaddingStoreEliminationResult {
    pub method: SemanticMethod,
    pub removed: i32,
}

/// 统一的值类型/结构体填充与恒等裸写消除。
pub struct PaddingStoreElimination;

type Leaf = (Vec<String>, i64, i32);

impl PaddingStoreElimination {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        apply_result(method, lookup).method
    }

    pub fn fold_padding_zero_stores(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        fold_padding_zero_stores(method, lookup)
    }
}

pub fn apply_result(
    method: SemanticMethod,
    lookup: Option<&dyn IInstanceFieldLookup>,
) -> PaddingStoreEliminationResult {
    let Some(lookup) = lookup else {
        return PaddingStoreEliminationResult { method, removed: 0 };
    };
    let context = method.method.declaring_type.clone();
    let mut removed = 0i32;
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    let facts = AccessPathFacts::new(&method, None);
    let mut evaluator = AddressEvaluator::new(Arc::new(facts));
    for block in &method.blocks {
        let mut dead: IndexSet<usize> = IndexSet::new();
        for index in 0..block.statements.len() {
            let SemanticStatementKind::StoreIntrinsic { .. } = &block.statements[index].kind else {
                continue;
            };
            let store_stmt = &block.statements[index];
            let mut matched = false;
            if let Some((local, start, width)) = target(store_stmt)
                && matches!(local.ty, TypeConstraint::ManagedValue { .. })
            {
                let owner = match &local.ty {
                    TypeConstraint::ManagedValue { ty, .. } => ty.clone(),
                    _ => unreachable!(),
                };
                if let Some(leaves) = leaves_of(&owner, lookup, &context)
                    && (overwritten(&block.statements, index, &local, start, width, &leaves)
                        || is_identity_round_trip(
                            &block.statements,
                            index,
                            store_stmt,
                            &local,
                            start,
                            width,
                            &leaves,
                        ))
                {
                    dead.insert(index);
                    matched = true;
                }
            }
            if !matched
                && let SemanticStatementKind::StoreIntrinsic {
                    name, access_width, ..
                } = &store_stmt.kind
                && matches!(name.as_ref(), "store.unknown" | "store.compound")
                && *access_width > 0
                && (is_overwritten_by_whole_container_assign(
                    block,
                    index,
                    store_stmt,
                    &mut evaluator,
                    lookup,
                    &context,
                ) || is_overlapping_frame_identity_padding_store(
                    block,
                    index,
                    store_stmt,
                    &mut evaluator,
                    lookup,
                    &context,
                ))
            {
                dead.insert(index);
            }
        }
        if !dead.is_empty() {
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
    }
    if removed == 0 {
        PaddingStoreEliminationResult { method, removed: 0 }
    } else {
        PaddingStoreEliminationResult {
            method: SemanticReachability::keep_reachable(&method, &rewritten),
            removed,
        }
    }
}

fn is_overwritten_by_whole_container_assign(
    block: &SemanticBlock,
    index: usize,
    statement: &SemanticStatement,
    evaluator: &mut AddressEvaluator,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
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
    if arguments.len() < 2 {
        return false;
    }
    let mut offset = 0i64;
    let address_expr: Arc<SemanticExpression> = if arguments.len() >= 3
        && let Some(disp) = SemanticConstants::try_int64(arguments.last().expect("last"))
        && !(name.as_ref() == "store.compound"
            && arguments.len() == 3
            && SemanticConstants::try_int64(&arguments[1]).is_some())
    {
        offset = disp;
        Arc::new(arguments[arguments.len() - 2].clone())
    } else if (name.as_ref() == "store.unknown" || arguments.len() == 3) && arguments.len() == 3 {
        // NOTE(port): C# builds Binary("+", [1], [2]) here; evaluator handles
        // the sum form directly, so evaluate the last argument with offset.
        offset = SemanticConstants::try_int64(&arguments[2]).unwrap_or(0);
        Arc::new(arguments[1].clone())
    } else {
        Arc::new(arguments.last().expect("last").clone())
    };
    evaluator.use_site = Some((block.id, index as i32));
    evaluator.statement = Some(statement.clone());
    let linear = evaluator
        .evaluate_with_displacement(&address_expr, offset)
        .0;
    evaluator.use_site = None;
    evaluator.statement = None;
    let Some(linear) = linear else {
        return false;
    };
    let Some(base_expr) = linear.base.clone() else {
        return false;
    };
    let container: Option<Arc<SemanticExpression>> = if ManagedArrayType::is_array(&base_expr.ty)
        && let Some((elem_key, stride)) = element_layout(&base_expr.ty, lookup, context)
        && linear.terms.len() <= 1
        && (linear.terms.is_empty() || linear.terms[0].scale == stride)
    {
        let adjusted = linear.offset - ManagedArrayType::VECTOR_OFFSET as i64;
        let whole = adjusted.div_euclid(stride);
        let remainder = adjusted.rem_euclid(stride);
        if remainder >= 0 && remainder + *access_width as i64 <= stride {
            let idx_expr = if linear.terms.is_empty() {
                (whole >= 0).then(|| {
                    SemanticExpression::constant(
                        ConstValue::I64(whole),
                        TypeConstraint::Integer {
                            width: 32,
                            signedness: Signedness::Signed,
                            evidence: statement.evidence.clone(),
                            is_character: false,
                            is_zero_literal: false,
                        },
                        statement.evidence.clone(),
                    )
                })
            } else if whole == 0 {
                Some((*linear.terms[0].index).clone())
            } else {
                Some(SemanticExpression::new(
                    SemanticExpressionKind::Binary {
                        operator: Arc::from(if whole > 0 { "+" } else { "-" }),
                        left: linear.terms[0].index.clone(),
                        right: Arc::new(SemanticExpression::constant(
                            ConstValue::I64(whole.abs()),
                            linear.terms[0].index.ty.clone(),
                            statement.evidence.clone(),
                        )),
                    },
                    linear.terms[0].index.ty.clone(),
                    statement.evidence.clone(),
                ))
            };
            idx_expr.map(|idx| {
                Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::ArrayElement {
                        array: base_expr.clone(),
                        index: Arc::new(idx),
                        second: None,
                        extra_indices: Arc::from(Vec::new()),
                    },
                    TypeConstraint::ManagedValue {
                        ty: elem_key,
                        evidence: statement.evidence.clone(),
                    },
                    statement.evidence.clone(),
                ))
            })
        } else {
            None
        }
    } else if linear.terms.is_empty()
        && let TypeConstraint::ManagedValue { ty: val_key, .. } = &base_expr.ty
        && let Some(val_size) = lookup.unboxed_instance_size(val_key, Some(context))
        && linear.offset >= 0
        && linear.offset + *access_width as i64 <= val_size as i64
    {
        Some(base_expr.clone())
    } else {
        None
    };
    let Some(container) = container else {
        return false;
    };
    for next in index + 1..block.statements.len() {
        let stmt = &block.statements[next];
        if let SemanticStatementKind::Assign { target, value } = &stmt.kind
            && SemanticDefinitions::structurally_equal(target, &container)
            && !SemanticExpressionWalk::all(Some(value)).iter().any(|n| {
                SemanticDefinitions::structurally_equal(n, &container)
                    || SemanticDefinitions::structurally_equal(n, &base_expr)
            })
        {
            return true;
        }
        if matches!(&stmt.kind, SemanticStatementKind::Expression { value }
            if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "il2cpp.write_barrier"))
        {
            continue;
        }
        if let SemanticStatementKind::Assign { target, value } = &stmt.kind
            && let SemanticExpressionKind::Local { id: assigned_id, .. } = &target.kind
            && !SemanticExpressionWalk::all(Some(&container))
                .iter()
                .any(|n| matches!(&n.kind, SemanticExpressionKind::Local { id, .. } if id == assigned_id))
            && !SemanticExpressionWalk::all(Some(&base_expr))
                .iter()
                .any(|n| matches!(&n.kind, SemanticExpressionKind::Local { id, .. } if *id == *assigned_id))
            && !SemanticExpressionWalk::all(Some(value)).iter().any(|n| {
                SemanticDefinitions::structurally_equal(n, &container)
                    || SemanticDefinitions::structurally_equal(n, &base_expr)
                    || matches!(&n.kind, SemanticExpressionKind::Call { .. } | SemanticExpressionKind::NewObject { .. } | SemanticExpressionKind::NewArray { .. })
                    || matches!(&n.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                        if name.as_ref().starts_with("call.") || matches!(name.as_ref(), "load.unknown" | "load.compound"))
            })
        {
            continue;
        }
        return false;
    }
    false
}

fn element_layout(
    ty: &TypeConstraint,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> Option<(TypeKey, i64)> {
    let element = ManagedArrayType::try_element(ty)?;
    let (key, size) = match &element {
        TypeConstraint::ManagedReference { ty: Some(k), .. } => {
            let size = if lookup.is_value_type(k, Some(context)) == Some(true) {
                lookup.unboxed_instance_size(k, Some(context))? as i64
            } else {
                8
            };
            (k.clone(), size)
        }
        TypeConstraint::ManagedValue { ty: k, .. } => (
            k.clone(),
            lookup.unboxed_instance_size(k, Some(context))? as i64,
        ),
        TypeConstraint::Integer { width, .. } => {
            let key = ManagedArrayType::key_of(&element)?;
            (key, (*width / 8) as i64)
        }
        _ => return None,
    };
    Some((key, size))
}

fn is_overlapping_frame_identity_padding_store(
    block: &SemanticBlock,
    index: usize,
    statement: &SemanticStatement,
    evaluator: &mut AddressEvaluator,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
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
    if name.as_ref() != "store.unknown"
        || *access_width <= 0
        || *access_width > 16
        || !(2..=3).contains(&arguments.len())
    {
        return false;
    }
    let mut dst_disp = 0i64;
    if arguments.len() == 3 {
        let Some(value) = SemanticConstants::try_int64(&arguments[2]) else {
            return false;
        };
        dst_disp = value;
    }
    evaluator.use_site = Some((block.id, index as i32));
    evaluator.statement = Some(statement.clone());
    let linear = evaluator
        .evaluate_with_displacement(&Arc::new(arguments[1].clone()), dst_disp)
        .0;
    evaluator.use_site = None;
    evaluator.statement = None;
    let Some(linear) = linear else {
        return false;
    };
    let Some(dst_base) = linear.base.clone() else {
        return false;
    };
    if !linear.terms.is_empty() || ManagedArrayType::is_array(&dst_base.ty) {
        return false;
    }
    let dst_off = linear.offset;
    let width = *access_width as i64;
    let (enclosing_type, enclosing_start, enclosing_size) =
        if let TypeConstraint::ManagedValue { ty: val_key, .. } = &dst_base.ty
            && let Some(vs) = lookup.unboxed_instance_size(val_key, Some(context))
        {
            (val_key.clone(), 0i64, vs as i64)
        } else if let TypeConstraint::ManagedReference {
            ty: Some(ref_key), ..
        } = &dst_base.ty
            && lookup.is_value_type(ref_key, Some(context)) != Some(true)
            && let Some((binding, field_start)) =
                lookup.find_enclosing_value_field(ref_key, dst_off, Some(context))
            && let TypeConstraint::ManagedValue {
                ty: field_val_type, ..
            } = &binding.ty
            && let Some(fvs) = lookup.unboxed_instance_size(field_val_type, Some(context))
        {
            (field_val_type.clone(), field_start, fvs as i64)
        } else {
            return false;
        };
    if dst_off < enclosing_start || dst_off + width > enclosing_start + enclosing_size {
        return false;
    }
    let Some((src_base, src_off, src_width)) =
        try_block_frame_load(&block.statements, index as i64 - 1, &arguments[0])
    else {
        return false;
    };
    if src_width < width {
        return false;
    }
    let mut identical_covered: Vec<(i64, i64)> = Vec::new();
    for prev in (0..index).rev() {
        let stmt = &block.statements[prev];
        let has_call = SemanticExpressionWalk::all_statement(stmt).iter().any(|e| {
            matches!(&e.kind, SemanticExpressionKind::Call { .. })
                || matches!(&e.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref().starts_with("call."))
        });
        if has_call {
            break;
        }
        if let SemanticStatementKind::StoreIntrinsic {
            arguments: other_args,
            ..
        } = &stmt.kind
        {
            let touches = !other_args.is_empty()
                && (SemanticDefinitions::structurally_equal(
                    &Arc::new(other_args[other_args.len() - 1].clone()),
                    &src_base,
                ) || SemanticDefinitions::structurally_equal(
                    &Arc::new(other_args[other_args.len() - 1].clone()),
                    &dst_base,
                ) || (other_args.len() >= 3
                    && (SemanticDefinitions::structurally_equal(
                        &Arc::new(other_args[other_args.len() - 2].clone()),
                        &src_base,
                    ) || SemanticDefinitions::structurally_equal(
                        &Arc::new(other_args[other_args.len() - 2].clone()),
                        &dst_base,
                    ))));
            if touches {
                break;
            }
            continue;
        }
        if let SemanticStatementKind::Assign {
            target,
            value: written_val,
        } = &stmt.kind
            && let Some((field_abs_start, field_bytes)) = try_resolve_field_byte_span(
                target,
                &dst_base,
                enclosing_start,
                &enclosing_type,
                lookup,
                context,
            )
            && let Some((other_src_base, other_src_off, other_src_width)) =
                try_block_frame_load(&block.statements, prev as i64 - 1, written_val)
            && other_src_width >= field_bytes
            && SemanticDefinitions::structurally_equal(&other_src_base, &src_base)
            && other_src_off - src_off == field_abs_start - dst_off
        {
            identical_covered.push((field_abs_start, field_abs_start + field_bytes));
        }
    }
    if identical_covered.is_empty() {
        return false;
    }
    for b in dst_off..dst_off + width {
        let rel = b - enclosing_start;
        if is_padding_byte(&enclosing_type, rel, lookup, context) {
            continue;
        }
        if !identical_covered.iter().any(|(s, e)| b >= *s && b < *e) {
            return false;
        }
    }
    true
}

fn is_padding_byte(
    owner: &TypeKey,
    offset: i64,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> bool {
    lookup
        .value_type_instance_fields(owner, Some(context))
        .is_some_and(|fields| {
            !fields.iter().any(|field| {
                let size = field_byte_size(&field.ty, lookup, context).unwrap_or(0);
                offset >= field.offset as i64 && offset < field.offset as i64 + size
            })
        })
}

fn try_block_frame_load(
    statements: &[SemanticStatement],
    search_from: i64,
    expr: &SemanticExpression,
) -> Option<(Arc<SemanticExpression>, i64, i64)> {
    fn unwrap_copy(expression: &SemanticExpression) -> SemanticExpression {
        let mut current = expression.clone();
        while let SemanticExpressionKind::Unary {
            operator, operand, ..
        } = &current.kind
        {
            if operator.as_ref() != "copy" {
                break;
            }
            current = (**operand).clone();
        }
        current
    }
    fn try_match_load(
        candidate: &SemanticExpression,
    ) -> Option<(Arc<SemanticExpression>, i64, i64)> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &candidate.kind
        else {
            return None;
        };
        if name.as_ref() != "load.unknown"
            || *access_width <= 0
            || arguments.is_empty()
            || arguments.len() > 2
        {
            return None;
        }
        let mut off = 0i64;
        if arguments.len() == 2 {
            off = SemanticConstants::try_int64(&arguments[1])?;
        }
        Some((Arc::new(arguments[0].clone()), off, *access_width as i64))
    }
    let current = unwrap_copy(expr);
    if let Some(found) = try_match_load(&current) {
        return Some(found);
    }
    let SemanticExpressionKind::Local { id: tracked_id, .. } = &current.kind else {
        return None;
    };
    let mut tracked_id = *tracked_id;
    let mut i = search_from;
    while i >= 0 {
        let stmt = &statements[i as usize];
        if let SemanticStatementKind::Assign { target, value: rhs } = &stmt.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
            && *id == tracked_id
        {
            let unwrapped = unwrap_copy(rhs);
            if let Some((loaded_base, off, width)) = try_match_load(&unwrapped) {
                for k in (i + 1)..=search_from {
                    if let SemanticStatementKind::StoreIntrinsic { arguments, .. } =
                        &statements[k as usize].kind
                        && arguments.iter().any(|a| {
                            SemanticDefinitions::structurally_equal(
                                &Arc::new(a.clone()),
                                &loaded_base,
                            )
                        })
                    {
                        return None;
                    }
                }
                return Some((loaded_base, off, width));
            }
            if let SemanticExpressionKind::Local { id: prev_id, .. } = &unwrapped.kind {
                tracked_id = *prev_id;
                i -= 1;
                continue;
            }
            return None;
        }
        let has_call = SemanticExpressionWalk::all_statement(stmt).iter().any(|e| {
            matches!(&e.kind, SemanticExpressionKind::Call { .. })
                || matches!(&e.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref().starts_with("call."))
        });
        if has_call {
            return None;
        }
        i -= 1;
    }
    None
}

fn try_resolve_field_byte_span(
    target: &SemanticExpression,
    expected_root: &Arc<SemanticExpression>,
    enclosing_start: i64,
    enclosing_type: &TypeKey,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> Option<(i64, i64)> {
    let SemanticExpressionKind::Field {
        key: field_key,
        receiver,
        is_static: false,
        ..
    } = &target.kind
    else {
        return None;
    };
    let field_width = field_byte_size(&target.ty, lookup, context)?;
    if let Some(receiver) = receiver
        && let SemanticExpressionKind::Field {
            key: outer_key,
            receiver: Some(outer_receiver),
            ..
        } = &receiver.kind
        && SemanticDefinitions::structurally_equal(outer_receiver, expected_root)
        && let TypeConstraint::ManagedValue {
            ty: outer_val_type, ..
        } = &receiver.ty
        && TypeKey::same_definition(outer_val_type, enclosing_type)
        && let Some(inner_off) =
            field_offset_by_name(enclosing_type, &field_key.name, lookup, context)
    {
        let _ = outer_key;
        return Some((enclosing_start + inner_off, field_width));
    }
    if let Some(receiver) = receiver
        && SemanticDefinitions::structurally_equal(receiver, expected_root)
        && enclosing_start == 0
        && let Some(direct_off) =
            field_offset_by_name(enclosing_type, &field_key.name, lookup, context)
    {
        return Some((direct_off, field_width));
    }
    None
}

fn field_offset_by_name(
    owner: &TypeKey,
    name: &str,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> Option<i64> {
    lookup
        .value_type_instance_fields(owner, Some(context))
        .and_then(|fields| {
            fields
                .iter()
                .find(|f| f.key.name.as_ref() == name)
                .map(|f| f.offset as i64)
        })
        .or_else(|| {
            lookup
                .find_instance_field_by_name(owner, name, Some(context))
                .map(|b| {
                    lookup
                        .instance_field_offset_for(owner, &b.key, Some(context))
                        .unwrap_or(0)
                })
        })
}

fn target(statement: &SemanticStatement) -> Option<(Arc<SemanticExpression>, i64, i32)> {
    let SemanticStatementKind::StoreIntrinsic {
        name,
        arguments,
        access_width,
        ..
    } = &statement.kind
    else {
        return None;
    };
    if name.as_ref() != "store.unknown" || *access_width <= 0 || arguments.len() < 2 {
        return None;
    }
    let SemanticExpressionKind::Local { id: _, .. } = &arguments[1].kind else {
        return None;
    };
    let start = match arguments.len() {
        2 => 0,
        3 => SemanticConstants::try_int64(&arguments[2])?,
        _ => return None,
    };
    Some((Arc::new(arguments[1].clone()), start, *access_width))
}

fn overwritten(
    statements: &[SemanticStatement],
    index: usize,
    local: &SemanticExpression,
    start: i64,
    width: i32,
    leaves: &[Leaf],
) -> bool {
    let local_id = match &local.kind {
        SemanticExpressionKind::Local { id, .. } => *id,
        _ => return false,
    };
    let mut pending: Vec<Vec<String>> = leaves
        .iter()
        .filter(|(_, offset, leaf_width)| {
            *offset < start + width as i64 && start < *offset + *leaf_width as i64
        })
        .map(|(path, _, _)| path.clone())
        .collect();
    for next_stmt in &statements[index + 1..] {
        if pending.is_empty() {
            break;
        }
        if let SemanticStatementKind::Assign { target, value } = &next_stmt.kind
            && matches!(target.kind, SemanticExpressionKind::Field { .. })
            && let Some(path) = path_on(target, local_id)
            && !mentions(value, local_id)
        {
            pending.retain(|leaf| *leaf != path);
            continue;
        }
        if SemanticExpressionWalk::all_statement(next_stmt)
            .iter()
            .any(|e| matches!(&e.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id))
        {
            return false;
        }
    }
    pending.is_empty()
}

fn is_identity_round_trip(
    statements: &[SemanticStatement],
    index: usize,
    statement: &SemanticStatement,
    local: &SemanticExpression,
    start: i64,
    width: i32,
    leaves: &[Leaf],
) -> bool {
    let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind else {
        return false;
    };
    if arguments.len() < 2 {
        return false;
    }
    let local_id = match &local.kind {
        SemanticExpressionKind::Local { id, .. } => *id,
        _ => return false,
    };
    fn unwrap_casts(expression: &SemanticExpression) -> SemanticExpression {
        let mut current = expression.clone();
        while let SemanticExpressionKind::Unary {
            operator, operand, ..
        } = &current.kind
        {
            if operator.as_ref() != "cast" {
                break;
            }
            current = (**operand).clone();
        }
        current
    }
    fn has_call(stmt: &SemanticStatement) -> bool {
        SemanticExpressionWalk::all_statement(stmt).iter().any(|e| {
            matches!(&e.kind, SemanticExpressionKind::Call { .. })
                || matches!(&e.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref().starts_with("call."))
        })
    }
    let matches_same_load = |candidate: &SemanticExpression| -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments: load_args,
            access_width,
            ..
        } = &candidate.kind
        else {
            return false;
        };
        if name.as_ref() != "load.unknown" || load_args.is_empty() || load_args.len() > 2 {
            return false;
        }
        if !matches!(&load_args[0].kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
        {
            return false;
        }
        if *access_width > 0 && *access_width < width {
            return false;
        }
        let load_offset = if load_args.len() == 2 {
            match SemanticConstants::try_int64(&load_args[1]) {
                Some(v) => v,
                None => return false,
            }
        } else {
            0
        };
        load_offset == start
    };
    let tracked = unwrap_casts(&arguments[0]);
    if matches_same_load(&tracked) {
        return true;
    }
    let SemanticExpressionKind::Local {
        id: current_local, ..
    } = &tracked.kind
    else {
        return false;
    };
    let mut current_local = *current_local;
    let end = start + width as i64;
    for i in (0..index).rev() {
        let prior = &statements[i];
        if let SemanticStatementKind::Assign { target, value: rhs } = &prior.kind
            && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == current_local)
        {
            let unwrapped = unwrap_casts(rhs);
            if let SemanticExpressionKind::Local { id: prev_id, .. } = &unwrapped.kind {
                current_local = *prev_id;
                continue;
            }
            return matches_same_load(&unwrapped);
        }
        if has_call(prior) {
            return false;
        }
        match &prior.kind {
            SemanticStatementKind::Assign { target, .. } if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id != local_id) =>
            {
                continue;
            }
            SemanticStatementKind::Assign { target, .. }
                if matches!(target.kind, SemanticExpressionKind::Field { .. }) =>
            {
                if let Some(path) = path_on(target, local_id) {
                    let mut matched = false;
                    for (leaf_path, leaf_offset, leaf_width) in leaves {
                        if leaf_path.len() < path.len() {
                            continue;
                        }
                        if leaf_path[..path.len()] != path[..] {
                            continue;
                        }
                        matched = true;
                        if *leaf_offset < end && start < *leaf_offset + *leaf_width as i64 {
                            return false;
                        }
                    }
                    if matched {
                        continue;
                    }
                    return false;
                }
                let other_value = matches!(&target.kind, SemanticExpressionKind::Field { receiver: Some(rec), .. }
                    if matches!(&rec.ty, TypeConstraint::ManagedValue { .. })
                        && matches!(&rec.kind, SemanticExpressionKind::Local { id, .. } if *id != local_id));
                if other_value {
                    continue;
                }
                return false;
            }
            SemanticStatementKind::StoreIntrinsic { .. } => {
                if let Some((prior_local, prior_start, prior_width)) = target(prior)
                    && (match &prior_local.kind {
                        SemanticExpressionKind::Local { id, .. } => *id != local_id,
                        _ => false,
                    } || prior_start + prior_width as i64 <= start
                        || end <= prior_start)
                {
                    continue;
                }
                return false;
            }
            _ => return false,
        }
    }
    false
}

fn path_on(field: &SemanticExpression, local_id: i32) -> Option<Vec<String>> {
    let mut path: Vec<String> = Vec::new();
    let mut current = field.clone();
    while let SemanticExpressionKind::Field {
        key,
        receiver: Some(receiver),
        is_static: false,
        ..
    } = &current.kind
    {
        path.push(key.name.to_string());
        current = (**receiver).clone();
    }
    path.reverse();
    match &current.kind {
        SemanticExpressionKind::Local { id, .. } if *id == local_id => Some(path),
        _ => None,
    }
}

fn mentions(expression: &SemanticExpression, local_id: i32) -> bool {
    SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
        .iter()
        .any(|item| matches!(&item.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id))
}

/// 值类型按布局展开到叶字段。有一个宽度量不出就整颗不认。
fn leaves_of(
    owner: &TypeKey,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> Option<Vec<Leaf>> {
    let mut result: Vec<Leaf> = Vec::new();
    fn collect(
        ty: &TypeKey,
        prefix: &[String],
        origin: i64,
        depth: usize,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        result: &mut Vec<Leaf>,
    ) -> bool {
        if depth > 4 {
            return false;
        }
        let Some(fields) = lookup.value_type_instance_fields(ty, Some(context)) else {
            return false;
        };
        for field in fields.iter() {
            let mut path = prefix.to_vec();
            path.push(field.key.name.to_string());
            if let TypeConstraint::ManagedValue { ty: nested, .. } = &field.ty
                && lookup
                    .value_type_instance_fields(nested, Some(context))
                    .is_some()
            {
                if !collect(
                    nested,
                    &path,
                    origin + field.offset as i64,
                    depth + 1,
                    lookup,
                    context,
                    result,
                ) {
                    return false;
                }
                continue;
            }
            let Some(bytes) = bytes_of(&field.ty) else {
                return false;
            };
            result.push((path, origin + field.offset as i64, bytes));
        }
        true
    }
    collect(owner, &[], 0, 0, lookup, context, &mut result).then_some(result)
}

fn bytes_of(ty: &TypeConstraint) -> Option<i32> {
    match ty {
        TypeConstraint::ManagedReference { .. }
        | TypeConstraint::NativePointer { .. }
        | TypeConstraint::ManagedByRef { .. } => Some(8),
        TypeConstraint::Integer { width, .. } if *width > 0 => Some((*width + 7) / 8),
        TypeConstraint::Float { width, .. } if *width > 0 => Some(*width / 8),
        TypeConstraint::Enum { underlying, .. } => match &**underlying {
            TypeConstraint::Integer { width, .. } if *width > 0 => Some((*width + 7) / 8),
            _ => None,
        },
        _ => None,
    }
}

// ===== FoldPaddingZeroStores =====

pub fn fold_padding_zero_stores(
    method: SemanticMethod,
    lookup: Option<&dyn IInstanceFieldLookup>,
) -> SemanticMethod {
    let Some(lookup) = lookup else {
        return method;
    };
    let context = method.method.declaring_type.clone();
    let mut folded = 0i32;
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    for block in &method.blocks {
        let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
        let mut start = 0usize;
        while start < statements.len() {
            let mut end = start;
            while end < statements.len() && in_zero_segment(&statements[end]) {
                end += 1;
            }
            if end > start
                && let Some(replaced) = fold_zero_segment(&statements, start, end, lookup, &context)
            {
                folded += replaced.0;
                let removed = replaced.2;
                statements = replaced.1;
                end = start + (end - start) - removed as usize;
            }
            start = end.max(start) + 1;
        }
        if statements.len() != block.statements.len()
            || statements
                .iter()
                .zip(block.statements.iter())
                .any(|(a, b)| !std::ptr::eq(a, b))
        {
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
    if folded == 0 {
        method
    } else {
        let blocks: Vec<SemanticBlock> = method
            .blocks
            .iter()
            .map(|b| rewritten.get(&b.id).cloned().unwrap_or_else(|| b.clone()))
            .collect();
        super::access_path_folding::AccessPathFolding::with_blocks(&method, blocks)
    }
}

#[derive(Clone)]
struct ZeroLeaf {
    root: Arc<SemanticExpression>,
    path: Vec<InstanceFieldBinding>,
    start: i64,
    size: i64,
}

impl ZeroLeaf {
    fn key(&self) -> String {
        format!(
            "{}:{}",
            zero_identity(&self.root),
            self.path
                .iter()
                .map(|step| step.key.name.as_ref())
                .collect::<Vec<_>>()
                .join(".")
        )
    }
}

fn in_zero_segment(statement: &SemanticStatement) -> bool {
    match &statement.kind {
        SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } => {
            name.as_ref() == "store.unknown"
                && matches!(arguments.len(), 2 | 3)
                && !arguments.is_empty()
                && is_zero_constant(&arguments[0])
        }
        SemanticStatementKind::Assign { target, value } => {
            matches!(target.kind, SemanticExpressionKind::Field { .. })
                && zero_root(target).is_some()
                && is_inert_zero_expr(value)
        }
        _ => false,
    }
}

fn fold_zero_segment(
    statements: &[SemanticStatement],
    start: usize,
    end: usize,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> Option<(i32, Vec<SemanticStatement>, i32)> {
    struct Entry {
        index: usize,
        touched: IndexMap<String, (ZeroLeaf, HashSet<i64>)>,
    }
    let mut stores: Vec<Entry> = Vec::new();
    for index in start..end {
        let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &statements[index].kind
        else {
            continue;
        };
        if name.as_ref() != "store.unknown" || arguments.len() < 2 {
            continue;
        }
        let value = &arguments[0];
        // StoreAddress 近似：address arg 是 [1]，位移是 [2]（0 时无）。
        let offset = if arguments.len() == 3 {
            SemanticConstants::try_int64(&arguments[2])?
        } else {
            0
        };
        let root = Arc::new(arguments[1].clone());
        if zero_root(&root).is_none() {
            continue;
        }
        let width = zero_store_width(*access_width, value)?;
        let touched = touched_zero_leaves(&root, offset, width, lookup, context)?;
        stores.push(Entry { index, touched });
    }
    if stores.is_empty() {
        return None;
    }
    let mut zeroed: IndexMap<String, (ZeroLeaf, HashSet<i64>, usize)> = IndexMap::new();
    for store in &stores {
        for (key, (leaf, bytes)) in &store.touched {
            let entry = zeroed
                .entry(key.clone())
                .or_insert_with(|| (leaf.clone(), HashSet::new(), store.index));
            entry.1.extend(bytes.iter().copied());
            entry.2 = entry.2.max(store.index);
        }
    }
    let mut resolved: IndexMap<String, Option<usize>> = IndexMap::new();
    for (key, (leaf, bytes, last)) in &zeroed {
        let mut overwritten = false;
        for index in *last + 1..end {
            if let SemanticStatementKind::Assign { target, .. } = &statements[index].kind
                && matches!(target.kind, SemanticExpressionKind::Field { .. })
                && covers_zero_leaf(target.as_ref(), leaf)
            {
                overwritten = true;
                break;
            }
        }
        if overwritten {
            resolved.insert(key.clone(), None);
        } else if bytes.len() as i64 == leaf.size {
            resolved.insert(key.clone(), Some(*last));
        }
    }
    let removable: IndexSet<usize> = stores
        .iter()
        .filter(|store| store.touched.keys().all(|key| resolved.contains_key(key)))
        .map(|store| store.index)
        .collect();
    if removable.is_empty() {
        return None;
    }
    let mut inserted: IndexMap<usize, Vec<SemanticStatement>> = IndexMap::new();
    for (key, at) in &resolved {
        let Some(index) = at else {
            continue;
        };
        if !removable.contains(index) {
            continue;
        }
        let leaf = &zeroed[key].0;
        let Some(last_step) = leaf.path.last() else {
            continue;
        };
        let Some(zero) = zero_literal(&last_step.ty, &statements[*index].evidence) else {
            return None;
        };
        inserted.entry(*index).or_default().push(SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: zero_leaf_target(leaf, &statements[*index].evidence),
                value: zero,
            },
            evidence: statements[*index].evidence.clone(),
        });
    }
    let mut builder: Vec<SemanticStatement> = Vec::new();
    let mut removed = 0i32;
    for (index, statement) in statements.iter().enumerate() {
        if !removable.contains(&index) {
            builder.push(statement.clone());
            continue;
        }
        removed += 1;
        if let Some(replacements) = inserted.get(&index) {
            builder.extend(replacements.iter().cloned());
            removed -= replacements.len() as i32;
        }
    }
    Some((removable.len() as i32, builder, removed))
}

fn touched_zero_leaves(
    root: &Arc<SemanticExpression>,
    offset: i64,
    width: i64,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> Option<IndexMap<String, (ZeroLeaf, HashSet<i64>)>> {
    let mut touched: IndexMap<String, (ZeroLeaf, HashSet<i64>)> = IndexMap::new();
    for at in offset..offset + width {
        match locate_zero_byte(root, at, lookup, context)? {
            ZeroLocated::Padding => continue,
            ZeroLocated::Leaf(leaf) => {
                let key = leaf.key();
                let relative = at - leaf.start;
                touched
                    .entry(key)
                    .or_insert_with(|| (leaf.clone(), HashSet::new()))
                    .1
                    .insert(relative);
            }
        }
    }
    Some(touched)
}

enum ZeroLocated {
    Padding,
    Leaf(ZeroLeaf),
}

fn locate_zero_byte(
    root: &Arc<SemanticExpression>,
    at: i64,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> Option<ZeroLocated> {
    match &root.ty {
        TypeConstraint::ManagedReference {
            ty: Some(owner), ..
        } if lookup.is_value_type(owner, Some(context)) == Some(false) => {
            for probe in (0..=at).rev() {
                let Some(field) = lookup.find_instance_field(owner, probe, Some(context)) else {
                    continue;
                };
                return match field_byte_size(&field.ty, lookup, context) {
                    Some(size) if at < probe + size => locate_inside(
                        root,
                        vec![field.clone()],
                        probe,
                        at - probe,
                        &field.ty,
                        lookup,
                        context,
                    ),
                    _ => None,
                };
            }
            None
        }
        TypeConstraint::ManagedReference {
            ty: Some(owner), ..
        } if matches!(
            &root.kind,
            SemanticExpressionKind::Parameter { index: -1, .. }
        ) && lookup.is_value_type(owner, Some(context)) == Some(true) =>
        {
            locate_inside(
                root,
                Vec::new(),
                0,
                at,
                &TypeConstraint::ManagedValue {
                    ty: owner.clone(),
                    evidence: root.evidence.clone(),
                },
                lookup,
                context,
            )
        }
        TypeConstraint::ManagedByRef {
            ty: Some(owner), ..
        } if lookup.is_value_type(owner, Some(context)) == Some(true) => locate_inside(
            root,
            Vec::new(),
            0,
            at,
            &TypeConstraint::ManagedValue {
                ty: owner.clone(),
                evidence: root.evidence.clone(),
            },
            lookup,
            context,
        ),
        TypeConstraint::ManagedValue { .. } => {
            locate_inside(root, Vec::new(), 0, at, &root.ty, lookup, context)
        }
        _ => None,
    }
}

fn locate_inside(
    root: &Arc<SemanticExpression>,
    mut path: Vec<InstanceFieldBinding>,
    mut start: i64,
    mut relative: i64,
    ty: &TypeConstraint,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> Option<ZeroLocated> {
    let mut ty = ty.clone();
    for _ in 0..6 {
        let TypeConstraint::ManagedValue { ty: owner, .. } = &ty else {
            return if path.is_empty() {
                None
            } else {
                field_byte_size(&ty, lookup, context).map(|size| {
                    ZeroLocated::Leaf(ZeroLeaf {
                        root: root.clone(),
                        path: path.clone(),
                        start,
                        size,
                    })
                })
            };
        };
        let Some(fields) = lookup.complete_unboxed_instance_fields(owner, Some(context)) else {
            return if path.is_empty() {
                None
            } else {
                field_byte_size(&ty, lookup, context).map(|size| {
                    ZeroLocated::Leaf(ZeroLeaf {
                        root: root.clone(),
                        path: path.clone(),
                        start,
                        size,
                    })
                })
            };
        };
        if fields.is_empty() {
            return if path.is_empty() {
                None
            } else {
                field_byte_size(&ty, lookup, context).map(|size| {
                    ZeroLocated::Leaf(ZeroLeaf {
                        root: root.clone(),
                        path: path.clone(),
                        start,
                        size,
                    })
                })
            };
        }
        if fields.len() == 1 && fields[0].1.key.name.as_ref() == "value__" {
            return if path.is_empty() {
                None
            } else {
                field_byte_size(&ty, lookup, context).map(|size| {
                    ZeroLocated::Leaf(ZeroLeaf {
                        root: root.clone(),
                        path: path.clone(),
                        start,
                        size,
                    })
                })
            };
        }
        let inner: Vec<&(i64, InstanceFieldBinding)> = fields
            .iter()
            .filter(|(field_offset, field)| {
                *field_offset <= relative
                    && field_byte_size(&field.ty, lookup, context)
                        .is_some_and(|size| relative < *field_offset + size)
            })
            .collect();
        if inner.is_empty() {
            return fields
                .iter()
                .all(|(_, field)| field_byte_size(&field.ty, lookup, context).is_some())
                .then_some(ZeroLocated::Padding);
        }
        if inner.len() > 1 {
            return None;
        }
        let (field_offset, field) = inner[0];
        path.push(field.clone());
        start += *field_offset;
        relative -= *field_offset;
        ty = field.ty.clone();
    }
    None
}

fn covers_zero_leaf(target: &SemanticExpression, leaf: &ZeroLeaf) -> bool {
    let mut chain: Vec<String> = Vec::new();
    let mut current = target.clone();
    while let SemanticExpressionKind::Field {
        key,
        receiver: Some(receiver),
        is_static: false,
        ..
    } = &current.kind
    {
        chain.insert(0, key.name.to_string());
        current = (**receiver).clone();
    }
    if zero_identity(&Arc::new(current.clone())) != zero_identity(&leaf.root) {
        return false;
    }
    chain.len() <= leaf.path.len()
        && chain
            .iter()
            .zip(leaf.path.iter())
            .all(|(name, step)| name == &step.key.name.as_ref())
}

fn zero_leaf_target(leaf: &ZeroLeaf, evidence: &EvidenceSet) -> Arc<SemanticExpression> {
    let mut current = leaf.root.clone();
    for field in &leaf.path {
        current = Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Field {
                key: field.key.clone(),
                receiver: Some(current),
                is_static: false,
            },
            field.ty.clone(),
            evidence.clone(),
        ));
    }
    current
}

fn zero_root(expression: &SemanticExpression) -> Option<Arc<SemanticExpression>> {
    let mut current = Arc::new(expression.clone());
    while let SemanticExpressionKind::Field {
        receiver: Some(receiver),
        is_static: false,
        ..
    } = &current.kind
    {
        current = receiver.clone();
    }
    matches!(
        current.kind,
        SemanticExpressionKind::Parameter { .. } | SemanticExpressionKind::Local { .. }
    )
    .then_some(current)
}

fn zero_identity(expression: &Arc<SemanticExpression>) -> String {
    match &expression.kind {
        SemanticExpressionKind::Parameter { index, .. } => format!("p:{index}"),
        SemanticExpressionKind::Local { id, .. } => format!("l:{id}"),
        _ => "?".to_string(),
    }
}

fn is_inert_zero_expr(value: &SemanticExpression) -> bool {
    match &value.kind {
        SemanticExpressionKind::Constant { .. }
        | SemanticExpressionKind::Local { .. }
        | SemanticExpressionKind::Parameter { .. } => true,
        SemanticExpressionKind::Unary { operand, .. } => is_inert_zero_expr(operand),
        SemanticExpressionKind::Binary { left, right, .. } => {
            is_inert_zero_expr(left) && is_inert_zero_expr(right)
        }
        _ => false,
    }
}

fn is_zero_constant(value: &SemanticExpression) -> bool {
    match &value.kind {
        SemanticExpressionKind::Constant { value: cv, .. } => match cv {
            ConstValue::Null => true,
            ConstValue::Bool(b) => !b,
            ConstValue::F32(v) => v.to_bits() == 0,
            ConstValue::F64(v) => v.to_bits() == 0,
            _ => SemanticConstants::try_int64(value) == Some(0),
        },
        _ => false,
    }
}

fn zero_store_width(access_width: i32, value: &SemanticExpression) -> Option<i64> {
    if access_width > 0 {
        return Some(access_width as i64);
    }
    match &value.ty {
        TypeConstraint::Integer { width, .. } if matches!(width, 8 | 16 | 32 | 64) => {
            Some((width / 8) as i64)
        }
        TypeConstraint::Float { width, .. } if matches!(width, 32 | 64) => Some((width / 8) as i64),
        _ => None,
    }
}

fn field_byte_size(
    ty: &TypeConstraint,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> Option<i64> {
    match ty {
        TypeConstraint::Integer { width: 1, .. } => Some(1),
        TypeConstraint::Integer { width, .. } if matches!(width, 8 | 16 | 32 | 64) => {
            Some((width / 8) as i64)
        }
        TypeConstraint::Float { width, .. } if matches!(width, 32 | 64) => Some((width / 8) as i64),
        TypeConstraint::Enum { underlying, .. } => match &**underlying {
            TypeConstraint::Integer { width, .. } => {
                Some(if *width <= 8 { 1 } else { (*width / 8) as i64 })
            }
            _ => None,
        },
        TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => Some(8),
        TypeConstraint::ManagedValue { ty: key, .. } => lookup
            .unboxed_instance_size(key, Some(context))
            .and_then(|size| (size > 0).then_some(size as i64)),
        _ => None,
    }
}

fn zero_literal(ty: &TypeConstraint, evidence: &EvidenceSet) -> Option<Arc<SemanticExpression>> {
    let value = match ty {
        TypeConstraint::Integer { width: 1, .. } => ConstValue::Bool(false),
        TypeConstraint::Integer { .. } => ConstValue::I64(0),
        TypeConstraint::Float { width: 32, .. } => ConstValue::F32(0.0),
        TypeConstraint::Float { .. } => ConstValue::F64(0.0),
        TypeConstraint::Enum { .. } => ConstValue::I64(0),
        TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => {
            ConstValue::Null
        }
        _ => return None,
    };
    Some(Arc::new(SemanticExpression::constant(
        value,
        ty.clone(),
        evidence.clone(),
    )))
}
