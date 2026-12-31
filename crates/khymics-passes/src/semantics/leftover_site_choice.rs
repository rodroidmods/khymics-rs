//! Port of `Khymics.Decompiler/Semantics/LeftoverSiteChoice.cs`.
//! NOTE(port): `LeftoverSiteChoiceResult` is defined here (F8 owns it);
//! F4's `manual_open_recovery.rs` mirrors it locally — lead dedupes.

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ManagedArrayType, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};
use khymics_core::model::{FieldKey, TypeKey};

use super::compiler_generated_names::CompilerGeneratedNames;
use super::frame_pointer_address_folding::FramePointerAddressFolding;
use super::manual_open_recovery::ManualOpenRecovery;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{IInstanceFieldLookup, INamedMethodResolver, InstanceFieldBinding};

/// C# `LeftoverSiteChoiceResult`（`SemanticMethod Method, int Folded`）。
#[derive(Clone, Debug)]
pub struct LeftoverSiteChoiceResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// 每条还在的访存单独成题：精确命中的字段直接写上；对不上的按整颗拷贝/宽字段续处理。
pub struct LeftoverSiteChoice;

struct Site {
    statement_index: usize,
    block_id: i32,
    store: bool,
    value: Arc<SemanticExpression>,
    base: Arc<SemanticExpression>,
    offset: i64,
    width: i32,
    fields: Vec<InstanceFieldBinding>,
}

impl LeftoverSiteChoice {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
        methods: Option<&dyn INamedMethodResolver>,
    ) -> LeftoverSiteChoiceResult {
        let Some(lookup) = lookup else {
            return LeftoverSiteChoiceResult { method, folded: 0 };
        };
        apply_with(method, lookup, methods)
    }
}

fn apply_with(
    method: SemanticMethod,
    lookup: &dyn IInstanceFieldLookup,
    methods: Option<&dyn INamedMethodResolver>,
) -> LeftoverSiteChoiceResult {
    let mut method = method;
    let mut carried = 0i32;
    let recovered = ManualOpenRecovery::apply(method.clone(), lookup, methods);
    if recovered.folded > 0 {
        carried += recovered.folded;
        method = recovered.method;
    }
    let paired = apply_unassigned_pairs(method.clone(), lookup);
    if paired.folded > 0 {
        carried += paired.folded;
        method = paired.method.clone();
    } else {
        let _ = paired;
    }

    let context = method.method.declaring_type.clone();
    let types: Vec<TypeKey> = collect_appearing_types(&method)
        .into_values()
        .take(16)
        .collect();
    let definitions = SemanticDefinitions::collect(&method);
    let mut sites: Vec<Site> = Vec::new();
    for block in &method.blocks {
        for (index, statement) in block.statements.iter().enumerate() {
            if let Some(mut site) = try_site(statement, lookup, &definitions) {
                site.fields =
                    fields_on_base(&site, &types, lookup, &context, &method, &definitions);
                site.block_id = block.id;
                site.statement_index = index;
                if !site.fields.is_empty() {
                    sites.push(site);
                }
            }
        }
    }
    if sites.is_empty() {
        return apply_manual(method, lookup, carried);
    }
    let mut chosen: IndexMap<usize, InstanceFieldBinding> = IndexMap::new();
    for (site_index, site) in sites.iter().enumerate() {
        if site.fields.len() == 1 {
            chosen.insert(site_index, site.fields[0].clone());
        }
    }
    if chosen.is_empty() {
        return apply_manual(method, lookup, carried);
    }
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    let mut folded = 0i32;
    for block in &method.blocks {
        let mut statements: Vec<SemanticStatement> = Vec::new();
        let mut changed = false;
        for (index, statement) in block.statements.iter().enumerate() {
            let site_choice = sites
                .iter()
                .enumerate()
                .find(|(_, s)| s.block_id == block.id && s.statement_index == index)
                .and_then(|(site_index, site)| {
                    chosen.get(&site_index).map(|field| (site, field.clone()))
                });
            match site_choice {
                Some((site, field)) => {
                    statements.push(rewrite_site(site, &field, lookup, &context, statement));
                    folded += 1;
                    changed = true;
                }
                None => statements.push(statement.clone()),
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
    let current = if folded == 0 {
        method
    } else {
        SemanticReachability::keep_reachable(&method, &rewritten)
    };
    apply_manual(current, lookup, folded + carried)
}

/// 字段表对不上的访存也要问（手动还原那几样事实）。
fn apply_manual(
    method: SemanticMethod,
    lookup: &dyn IInstanceFieldLookup,
    already: i32,
) -> LeftoverSiteChoiceResult {
    apply_span(method, lookup, already)
}

fn apply_whole(
    method: SemanticMethod,
    lookup: &dyn IInstanceFieldLookup,
    already: i32,
) -> LeftoverSiteChoiceResult {
    let definitions = SemanticDefinitions::collect(&method);
    let context = method.method.declaring_type.clone();
    let mut plans: Vec<(usize, i32, SemanticStatement, String)> = Vec::new();
    for block in &method.blocks {
        for (index, statement) in block.statements.iter().enumerate() {
            if let SemanticStatementKind::StoreIntrinsic { .. } = &statement.kind
                && let Some(plan) = try_whole(statement, &definitions, lookup, &context)
            {
                plans.push((index, block.id, plan.0, plan.1));
            }
        }
    }
    if plans.is_empty() {
        return LeftoverSiteChoiceResult {
            method,
            folded: already,
        };
    }
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    let mut folded = already;
    for block in &method.blocks {
        let mut statements: Vec<SemanticStatement> = Vec::new();
        let mut changed = false;
        for (index, statement) in block.statements.iter().enumerate() {
            if let Some((_, _, assign, _)) = plans
                .iter()
                .find(|(idx, bid, _, _)| *idx == index && *bid == block.id)
            {
                statements.push(assign.clone());
                folded += 1;
                changed = true;
            } else {
                statements.push(statement.clone());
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
    eprintln!("[analyst] {} whole={}", method.method.name, plans.len());
    LeftoverSiteChoiceResult {
        method: SemanticReachability::keep_reachable(&method, &rewritten),
        folded,
    }
}

fn try_whole(
    statement: &SemanticStatement,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> Option<(SemanticStatement, String)> {
    let SemanticStatementKind::StoreIntrinsic {
        name, arguments, ..
    } = &statement.kind
    else {
        return None;
    };
    if name.as_ref() != "store.compound" || arguments.len() != 4 {
        return None;
    }
    if SemanticConstants::try_int64(&arguments[3]) != Some(0) {
        return None;
    }
    let destination = fresh(&Arc::new(arguments[2].clone()), definitions);
    let TypeConstraint::ManagedValue { ty: dest_type, .. } = &destination.ty else {
        return None;
    };
    let size = lookup.unboxed_instance_size(dest_type, Some(context))?;
    if size <= 8 {
        return None;
    }
    let source = source_of(&arguments[0], &arguments[1], dest_type, lookup, context)?;
    Some((
        SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: destination.clone(),
                value: source,
            },
            evidence: statement.evidence.clone(),
        },
        dest_type.name.to_string(),
    ))
}

fn source_of(
    first: &SemanticExpression,
    second: &SemanticExpression,
    destination_type: &TypeKey,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> Option<Arc<SemanticExpression>> {
    if let TypeConstraint::ManagedValue { ty: whole, .. } = &first.ty
        && same_value_type(whole, destination_type, lookup, context)
        && let SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } = &second.kind
        && same_place(receiver, &Arc::new(first.clone()))
    {
        return Some(Arc::new(first.clone()));
    }
    if let (
        SemanticExpressionKind::Field {
            key: left_key,
            receiver: Some(shared),
            ..
        },
        SemanticExpressionKind::Field {
            key: right_key,
            receiver: Some(right_receiver),
            ..
        },
    ) = (&first.kind, &second.kind)
        && same_place(shared, right_receiver)
        && let TypeConstraint::ManagedValue {
            ty: source_type, ..
        } = &shared.ty
        && same_value_type(source_type, destination_type, lookup, context)
        && let Some(left_at) = field_start_of(source_type, &left_key.name, lookup, context)
        && let Some(right_at) = field_start_of(source_type, &right_key.name, lookup, context)
        && let left_width = field_width(&first.ty, lookup, context) as i64
        && left_width > 0
        && left_at + left_width != right_at
    {
        return Some(shared.clone());
    }
    None
}

fn field_start_of(
    ty: &TypeKey,
    name: &str,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> Option<i64> {
    let size = lookup.unboxed_instance_size(ty, Some(context))? as i64;
    for at in 0..size {
        if let Some(field) = lookup.find_instance_field(ty, at, Some(context))
            && starts_at(lookup, ty, at, context, &field.key)
            && field.key.name.as_ref() == name
        {
            return Some(at);
        }
    }
    None
}

fn fresh(
    expression: &Arc<SemanticExpression>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Arc<SemanticExpression> {
    if let SemanticExpressionKind::Local { id, .. } = &expression.kind
        && let Some(defined) = definitions.get(id)
        && matches!(&defined.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if matches!(name.as_ref(), "Default" | "Uninitialized"))
    {
        return expression.clone();
    }
    expression.clone()
}

fn same_place(left: &SemanticExpression, right: &SemanticExpression) -> bool {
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

/// 一次宽访问对不上单个字段：字段从源抄到目标（同种结构体同位移时逐字段赋值）。
fn apply_span(
    method: SemanticMethod,
    lookup: &dyn IInstanceFieldLookup,
    already: i32,
) -> LeftoverSiteChoiceResult {
    let whole = apply_whole(method.clone(), lookup, already);
    let method = whole.method;
    let already = whole.folded;
    let definitions = SemanticDefinitions::collect(&method);
    let context = method.method.declaring_type.clone();
    struct SpanPlan {
        block_id: i32,
        index: usize,
        load_index: Option<usize>,
        assigns: Vec<SemanticStatement>,
    }
    let mut plans: Vec<SpanPlan> = Vec::new();
    for block in &method.blocks {
        for (index, statement) in block.statements.iter().enumerate() {
            if let SemanticStatementKind::StoreIntrinsic { .. } = &statement.kind
                && let Some(plan) = try_span(&method, statement, &definitions, lookup, &context)
            {
                plans.push(SpanPlan {
                    block_id: block.id,
                    index,
                    load_index: plan.0,
                    assigns: plan.1,
                });
            }
        }
    }
    if plans.is_empty() {
        return LeftoverSiteChoiceResult {
            method,
            folded: already,
        };
    }
    let mut replacements: IndexMap<(i32, usize), Vec<SemanticStatement>> = IndexMap::new();
    for plan in &plans {
        replacements.insert((plan.block_id, plan.index), plan.assigns.clone());
        if let Some(load_index) = plan.load_index {
            replacements.insert((plan.block_id, load_index), Vec::new());
        }
    }
    // 内层单字段写已被宽写计划覆盖时一并删掉。
    let plans_assigns: Vec<Vec<SemanticStatement>> =
        plans.iter().map(|plan| plan.assigns.clone()).collect();
    let interiors = interior_stores(&method, &plans_assigns, &definitions, lookup, &context);
    if !interiors.is_empty() {
        for store_key in &interiors {
            replacements.insert(*store_key, Vec::new());
        }
        let mut load_candidates: Vec<(i32, usize)> = Vec::new();
        for (bid, idx) in &interiors {
            if let Some(block) = method.blocks.iter().find(|b| b.id == *bid)
                && let SemanticStatementKind::StoreIntrinsic { arguments, .. } =
                    &block.statements[*idx].kind
                && matches!(
                    arguments.first().map(|a| &a.kind),
                    Some(SemanticExpressionKind::Local { id: _, .. })
                )
                && let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
                && let Some(load_key) = load_assign_key(&method, *id)
            {
                load_candidates.push(load_key);
            }
        }
        for load_key in load_candidates {
            if !used_outside(&method, load_key, &interiors) {
                replacements.insert(load_key, Vec::new());
            }
        }
    }
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    let mut folded = already;
    for block in &method.blocks {
        let mut statements: Vec<SemanticStatement> = Vec::new();
        let mut changed = false;
        for (index, statement) in block.statements.iter().enumerate() {
            if let Some(replacement) = replacements.get(&(block.id, index)) {
                statements.extend(replacement.iter().cloned());
                folded += 1;
                changed = true;
            } else {
                statements.push(statement.clone());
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
    eprintln!("[analyst] {} wide-fields={}", method.method.name, plans.len());
    LeftoverSiteChoiceResult {
        method: SemanticReachability::keep_reachable(&method, &rewritten),
        folded,
    }
}

fn interior_stores(
    method: &SemanticMethod,
    plans: &[Vec<SemanticStatement>],
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> Vec<(i32, usize)> {
    let mut found = Vec::new();
    for block in &method.blocks {
        for (index, statement) in block.statements.iter().enumerate() {
            if let SemanticStatementKind::StoreIntrinsic { .. } = &statement.kind
                && inside_copied_field(statement, plans, definitions, lookup, context)
            {
                found.push((block.id, index));
            }
        }
    }
    let _ = method;
    found
}

fn inside_copied_field(
    statement: &SemanticStatement,
    plans: &[Vec<SemanticStatement>],
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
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
    if name.as_ref() != "store.unknown" || arguments.len() != 3 {
        return false;
    }
    let Some(offset) = SemanticConstants::try_int64(&arguments[2]) else {
        return false;
    };
    let SemanticExpressionKind::Local { id: dest_id, .. } = &arguments[1].kind else {
        return false;
    };
    let SemanticExpressionKind::Local { id: value_id, .. } = &arguments[0].kind else {
        return false;
    };
    let TypeConstraint::ManagedValue { ty: dest_type, .. } = &arguments[1].ty else {
        return false;
    };
    let Some(defined) = definitions.get(value_id) else {
        return false;
    };
    let SemanticExpressionKind::RuntimeIntrinsic {
        name: load_name,
        arguments: load_args,
        ..
    } = &defined.kind
    else {
        return false;
    };
    if !matches!(load_name.as_ref(), "load.unknown" | "load.compound") || load_args.len() < 2 {
        return false;
    }
    if SemanticConstants::try_int64(&load_args[1]) != Some(offset) {
        return false;
    }
    let mut width = *access_width;
    let Some(field) = try_piece(dest_type, offset, &mut width, lookup, context) else {
        return false;
    };
    plans.iter().any(|plan| {
        plan.iter().any(|assign| {
            matches!(&assign.kind, SemanticStatementKind::Assign { target, .. }
                if matches!(&target.kind, SemanticExpressionKind::Field { key, receiver: Some(rec), .. }
                    if key.name == field.key.name
                        && matches!(&rec.kind, SemanticExpressionKind::Local { id, .. } if id == dest_id)))
        })
    })
}

fn try_piece(
    ty: &TypeKey,
    offset: i64,
    width: &mut i32,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> Option<InstanceFieldBinding> {
    if *width > 0
        && *width < 8
        && let Some(known) = containing_field(ty, offset, *width, lookup, context)
    {
        return Some(known);
    }
    if *width > 0 {
        return None;
    }
    let mut found: Option<InstanceFieldBinding> = None;
    let mut piece = 0i32;
    for at in (offset - 16).max(0)..offset {
        let Some(candidate) = lookup.find_instance_field(ty, at, Some(context)) else {
            continue;
        };
        if !starts_at(lookup, ty, at, context, &candidate.key) {
            continue;
        }
        let field_width = field_width(&candidate.ty, lookup, context);
        let rest = at + field_width as i64 - offset;
        if !matches!(rest, 1 | 2 | 4) || at + field_width as i64 <= offset {
            continue;
        }
        if found.is_some() {
            return None;
        }
        found = Some(candidate);
        piece = rest as i32;
    }
    let found = found?;
    *width = piece;
    Some(found)
}

fn containing_field(
    ty: &TypeKey,
    offset: i64,
    width: i32,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> Option<InstanceFieldBinding> {
    for at in (offset - 16).max(0)..offset {
        let Some(field) = lookup.find_instance_field(ty, at, Some(context)) else {
            continue;
        };
        if !starts_at(lookup, ty, at, context, &field.key) {
            continue;
        }
        let field_width = field_width(&field.ty, lookup, context);
        if field_width > width && at + field_width as i64 >= offset + width as i64 {
            return Some(field);
        }
    }
    None
}

fn load_assign_key(method: &SemanticMethod, id: i32) -> Option<(i32, usize)> {
    for block in &method.blocks {
        for (index, statement) in block.statements.iter().enumerate() {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && matches!(&target.kind, SemanticExpressionKind::Local { id: sound, .. } if *sound == id)
            {
                return Some((block.id, index));
            }
        }
    }
    None
}

fn used_outside(
    method: &SemanticMethod,
    load_key: (i32, usize),
    interiors: &[(i32, usize)],
) -> bool {
    let Some(block) = method.blocks.iter().find(|b| b.id == load_key.0) else {
        return true;
    };
    let load_stmt = &block.statements[load_key.1];
    let SemanticStatementKind::Assign { target, .. } = &load_stmt.kind else {
        return true;
    };
    let SemanticExpressionKind::Local { id, .. } = &target.kind else {
        return true;
    };
    for b in &method.blocks {
        for (index, statement) in b.statements.iter().enumerate() {
            if (b.id, index) == load_key || interiors.contains(&(b.id, index)) {
                continue;
            }
            if SemanticExpressionWalk::all_statement(statement)
                .iter()
                .any(|e| matches!(&e.kind, SemanticExpressionKind::Local { id: other, .. } if other == id))
            {
                return true;
            }
        }
    }
    false
}

fn try_span(
    method: &SemanticMethod,
    statement: &SemanticStatement,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> Option<(Option<usize>, Vec<SemanticStatement>)> {
    let SemanticStatementKind::StoreIntrinsic {
        name,
        arguments,
        access_width,
        ..
    } = &statement.kind
    else {
        return None;
    };
    if !matches!(name.as_ref(), "store.unknown" | "store.compound") || arguments.len() != 3 {
        return None;
    }
    let offset = SemanticConstants::try_int64(&arguments[2])?;
    let width = if *access_width > 0 {
        *access_width
    } else if name.as_ref() == "store.compound" {
        16
    } else {
        0
    };
    if width < 8 {
        return None;
    }
    let mut origin = Arc::new(arguments[0].clone());
    let mut loaded_local: Option<i32> = None;
    let mut load_index: Option<usize> = None;
    if let SemanticExpressionKind::Local { id, .. } = &origin.kind {
        loaded_local = Some(*id);
        if let Some(defined) = definitions.get(id) {
            origin = defined.clone();
        }
    }
    let mut loaded_base: Option<Arc<SemanticExpression>> = None;
    let mut loaded_offset = offset;
    if let SemanticExpressionKind::RuntimeIntrinsic {
        name: load_name,
        arguments: load_args,
        ..
    } = &origin.kind
        && matches!(load_name.as_ref(), "load.unknown" | "load.compound")
        && load_args.len() == 2
        && let Some(value) = SemanticConstants::try_int64(&load_args[1])
    {
        loaded_offset = value;
        loaded_base = Some(Arc::new(load_args[0].clone()));
        if let Some(id) = loaded_local
            && let Some(key) = load_assign_key(method, id)
        {
            // load 还在别处被用则不删（C# UsedElsewhere）。
            let used_elsewhere = {
                let load_stmt = &method
                    .blocks
                    .iter()
                    .find(|b| b.id == key.0)
                    .expect("block")
                    .statements[key.1];
                let store_stmt = statement;
                let mut used = false;
                for b in &method.blocks {
                    for s in b.statements.iter() {
                        if std::ptr::eq(s, load_stmt) || std::ptr::eq(s, store_stmt) {
                            continue;
                        }
                        if SemanticExpressionWalk::all_statement(s).iter().any(|e| {
                            matches!(&e.kind, SemanticExpressionKind::Local { id: other, .. } if *other == id)
                        }) {
                            used = true;
                            break;
                        }
                    }
                    if used {
                        break;
                    }
                }
                used
            };
            if !used_elsewhere {
                load_index = Some(key.1);
                let _ = key.0;
            }
        }
    }
    let loaded_base = loaded_base?;
    if loaded_offset != offset {
        return None;
    }
    let source = struct_address(&loaded_base, offset, width, definitions, lookup, context);
    let target = struct_address(
        &Arc::new(arguments[1].clone()),
        offset,
        width,
        definitions,
        lookup,
        context,
    );
    let TypeConstraint::ManagedValue {
        ty: source_type, ..
    } = &source.ty
    else {
        return None;
    };
    let TypeConstraint::ManagedValue {
        ty: target_type, ..
    } = &target.ty
    else {
        return None;
    };
    if !same_value_type(source_type, target_type, lookup, context) {
        return None;
    }
    let size = lookup.unboxed_instance_size(source_type, Some(context))?;
    if size <= 8 {
        return None;
    }
    let fields = fields_in_span(source_type, offset, width, lookup, context);
    if fields.is_empty() || !span_covered(&fields, offset, width, lookup, context) {
        return None;
    }
    let evidence = statement.evidence.clone();
    let assigns = fields
        .iter()
        .map(|field| SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::Field {
                        key: field.key.clone(),
                        receiver: Some(target.clone()),
                        is_static: false,
                    },
                    field.ty.clone(),
                    evidence.clone(),
                )),
                value: Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::Field {
                        key: field.key.clone(),
                        receiver: Some(source.clone()),
                        is_static: false,
                    },
                    field.ty.clone(),
                    evidence.clone(),
                )),
            },
            evidence: evidence.clone(),
        })
        .collect();
    Some((load_index, assigns))
}

fn same_value_type(
    left: &TypeKey,
    right: &TypeKey,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> bool {
    TypeKey::same_definition(left, right)
        || (left.name == right.name
            && lookup
                .unboxed_instance_size(left, Some(context))
                .is_some_and(|size| {
                    lookup.unboxed_instance_size(right, Some(context)) == Some(size)
                }))
}

fn struct_address(
    expression: &Arc<SemanticExpression>,
    offset: i64,
    _width: i32,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> Arc<SemanticExpression> {
    let mut current = expression.clone();
    if let SemanticExpressionKind::Local { id, .. } = &current.kind
        && let Some(defined) = definitions.get(id)
        && !matches!(&defined.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if matches!(name.as_ref(), "Default" | "Uninitialized"))
    {
        current = SemanticDefinitions::deref(expression, definitions);
    }
    if let SemanticExpressionKind::Field {
        key,
        receiver: Some(receiver),
        is_static: false,
        ..
    } = &current.kind
        && let TypeConstraint::ManagedValue { ty: parent, .. } = &receiver.ty
        && TypeKey::same_definition(&key.declaring_type, parent)
        && lookup
            .unboxed_instance_size(parent, Some(context))
            .is_some_and(|size| size > 8)
        && lookup
            .find_instance_field(parent, 0, Some(context))
            .is_some_and(|first| first.key.name == key.name)
        && pointed_type(&current.ty)
            .and_then(|pointed| lookup.find_instance_field(&pointed, offset, Some(context)))
            .is_none()
    {
        return receiver.clone();
    }
    current
}

fn fields_in_span(
    ty: &TypeKey,
    offset: i64,
    width: i32,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> Vec<InstanceFieldBinding> {
    let mut found: Vec<InstanceFieldBinding> = Vec::new();
    let mut seen: IndexSet<String> = IndexSet::new();
    let end = offset + width as i64;
    for at in offset..end {
        let Some(field) = lookup.find_instance_field(ty, at, Some(context)) else {
            continue;
        };
        if !starts_at(lookup, ty, at, context, &field.key) {
            continue;
        }
        let field_width = field_width(&field.ty, lookup, context);
        if field_width <= 0 || at + field_width as i64 > end + 8 {
            continue;
        }
        let name = format!("{}.{}", field.key.declaring_type.name, field.key.name);
        if seen.insert(name) {
            found.push(field);
        }
    }
    found
}

fn span_covered(
    fields: &[InstanceFieldBinding],
    offset: i64,
    width: i32,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> bool {
    let end = offset + width as i64;
    let mut cursor = offset;
    let mut leading = true;
    for field in fields {
        let start = field_start(field, offset, end, lookup, context);
        let field_width = field_width(&field.ty, lookup, context);
        if start < cursor || field_width <= 0 {
            return false;
        }
        if !leading && start != cursor {
            return false;
        }
        leading = false;
        cursor = end.min(start + field_width as i64);
    }
    cursor == end
}

fn pointed_type(ty: &TypeConstraint) -> Option<TypeKey> {
    match ty {
        TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
        TypeConstraint::ManagedValue { ty: key, .. } => Some(key.clone()),
        _ => None,
    }
}

fn field_start(
    field: &InstanceFieldBinding,
    offset: i64,
    end: i64,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> i64 {
    for at in offset..end {
        if let Some(found) =
            lookup.find_instance_field(&field.key.declaring_type, at, Some(context))
            && found.key.name == field.key.name
            && starts_at(lookup, &field.key.declaring_type, at, context, &found.key)
        {
            return at;
        }
    }
    end
}

fn starts_at(
    lookup: &dyn IInstanceFieldLookup,
    ty: &TypeKey,
    offset: i64,
    context: &TypeKey,
    key: &FieldKey,
) -> bool {
    offset == 0
        || lookup
            .find_instance_field(ty, offset - 1, Some(context))
            .is_none_or(|previous| previous.key != *key)
}

#[allow(dead_code)]
fn reaches_stack(
    expression: &Arc<SemanticExpression>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    let mut seen: HashSet<i32> = HashSet::new();
    let mut current = expression.clone();
    for _ in 0..8 {
        match &current.kind {
            SemanticExpressionKind::Local {
                id, preferred_name, ..
            } => {
                if preferred_name.as_deref() == Some("sp") {
                    return true;
                }
                if !seen.insert(*id) {
                    return FramePointerAddressFolding::is_lost_stack_allocation(&current);
                }
                let Some(defined) = definitions.get(id) else {
                    return FramePointerAddressFolding::is_lost_stack_allocation(&current);
                };
                current = defined.clone();
            }
            _ if FramePointerAddressFolding::is_lost_stack_allocation(&current) => return true,
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add" | "-") => {
                return reaches_stack(left, definitions) || reaches_stack(right, definitions);
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ptr.add" | "arm64.add") && !arguments.is_empty() => {
                current = Arc::new(arguments[0].clone());
            }
            _ => return false,
        }
    }
    false
}

fn try_site(
    statement: &SemanticStatement,
    lookup: &dyn IInstanceFieldLookup,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Option<Site> {
    if let SemanticStatementKind::StoreIntrinsic {
        name,
        arguments,
        access_width,
        ..
    } = &statement.kind
        && matches!(name.as_ref(), "store.unknown" | "store.compound")
        && arguments.len() == 3
    {
        let store_offset = SemanticConstants::try_int64(&arguments[2])?;
        let (store_base, store_at) =
            try_place(&Arc::new(arguments[1].clone()), store_offset, definitions)?;
        if !is_frame_base(&store_base, definitions) {
            let width = width_of(*access_width, &arguments[0], lookup);
            if width > 0 {
                return Some(Site {
                    statement_index: 0,
                    block_id: 0,
                    store: true,
                    value: Arc::new(arguments[0].clone()),
                    base: store_base,
                    offset: store_at,
                    width,
                    fields: Vec::new(),
                });
            }
        }
    }
    if let SemanticStatementKind::Assign { target, value } = &statement.kind
        && let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &value.kind
        && matches!(name.as_ref(), "load.unknown" | "load.compound")
        && arguments.len() == 2
    {
        let load_offset = SemanticConstants::try_int64(&arguments[1])?;
        let (loaded_base, load_at) =
            try_place(&Arc::new(arguments[0].clone()), load_offset, definitions)?;
        if !is_frame_base(&loaded_base, definitions) {
            let mut width = *access_width;
            if width <= 0 {
                width = match &target.ty {
                    TypeConstraint::ManagedReference { .. }
                    | TypeConstraint::NativePointer { .. } => 8,
                    TypeConstraint::Integer { width: w, .. } if *w > 0 => w / 8,
                    TypeConstraint::Float { width: w, .. } if *w > 0 => w / 8,
                    _ => 0,
                };
            }
            if width > 0 {
                return Some(Site {
                    statement_index: 0,
                    block_id: 0,
                    store: false,
                    value: target.clone(),
                    base: loaded_base,
                    offset: load_at,
                    width,
                    fields: Vec::new(),
                });
            }
        }
    }
    None
}

fn is_frame_base(
    expression: &Arc<SemanticExpression>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    let mut seen: HashSet<i32> = HashSet::new();
    let mut current = expression.clone();
    for _ in 0..8 {
        if FramePointerAddressFolding::is_frame_address(&current)
            || matches!(&current.kind, SemanticExpressionKind::Local { preferred_name: Some(name), .. } if name.as_ref() == "sp")
        {
            return true;
        }
        match &current.kind {
            SemanticExpressionKind::Local { id, .. }
                if seen.insert(*id) && definitions.contains_key(id) =>
            {
                current = definitions[id].clone();
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "-")
                && matches!(right.kind, SemanticExpressionKind::Constant { .. }) =>
            {
                current = left.clone();
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "arm64.store_writeback"
                    | "arm64.address_writeback"
                    | "ptr.add"
                    | "arm64.add"
                    | "arm64.sub"
            ) && matches!(
                arguments.get(1).map(|a| &a.kind),
                Some(SemanticExpressionKind::Constant { .. })
            ) =>
            {
                current = Arc::new(arguments[0].clone());
            }
            _ => return false,
        }
    }
    false
}

fn width_of(
    access_width: i32,
    value: &SemanticExpression,
    lookup: &dyn IInstanceFieldLookup,
) -> i32 {
    if access_width > 0 {
        return access_width;
    }
    match &value.ty {
        TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => 8,
        TypeConstraint::Integer { width, .. } if *width > 0 => width / 8,
        TypeConstraint::Float { width, .. } if *width > 0 => width / 8,
        TypeConstraint::ManagedValue { ty: key, .. } => {
            lookup.unboxed_instance_size(key, None).unwrap_or(0)
        }
        _ => 0,
    }
}

fn try_place(
    destination: &Arc<SemanticExpression>,
    displacement: i64,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Option<(Arc<SemanticExpression>, i64)> {
    let mut base_expression = destination.clone();
    let mut offset = displacement;
    if (0..=4096).contains(&offset) {
        return Some((base_expression, offset));
    }
    let mut seen: HashSet<i32> = HashSet::new();
    for _ in 0..6 {
        let mut current = base_expression.clone();
        if let SemanticExpressionKind::Local { id, .. } = &current.kind
            && seen.insert(*id)
            && let Some(defined) = definitions.get(id)
        {
            current = defined.clone();
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && matches!(
                name.as_ref(),
                "arm64.store_writeback"
                    | "arm64.address_writeback"
                    | "ptr.add"
                    | "arm64.add"
                    | "arm64.sub"
            )
            && arguments.len() == 2
            && let Some(extra) = SemanticConstants::try_int64(&arguments[1])
        {
            offset += if name.as_ref() == "arm64.sub" {
                -extra
            } else {
                extra
            };
            base_expression = Arc::new(arguments[0].clone());
            continue;
        }
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
            && matches!(operator.as_ref(), "+" | "add")
            && let Some(added) = SemanticConstants::try_int64(right)
        {
            offset += added;
            base_expression = left.clone();
            continue;
        }
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
            && operator.as_ref() == "-"
            && let Some(subtracted) = SemanticConstants::try_int64(right)
        {
            offset -= subtracted;
            base_expression = left.clone();
            continue;
        }
        break;
    }
    (0..=4096)
        .contains(&offset)
        .then_some((base_expression, offset))
}

fn fields_on_base(
    site: &Site,
    _types: &[TypeKey],
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
    method: &SemanticMethod,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Vec<InstanceFieldBinding> {
    if ManagedArrayType::is_array(&site.base.ty) {
        return Vec::new();
    }
    if let TypeConstraint::ManagedValue { ty: value, .. } = &site.base.ty {
        return lookup
            .value_type_instance_fields(value, Some(context))
            .map(|unboxed| {
                unboxed
                    .iter()
                    .filter(|field| {
                        field.offset as i64 == site.offset
                            && field_width(&field.ty, lookup, context) == site.width
                            && compatible(&field.ty, &site.value.ty)
                    })
                    .map(|field| InstanceFieldBinding {
                        key: field.key.clone(),
                        ty: field.ty.clone(),
                    })
                    .collect()
            })
            .unwrap_or_default();
    }
    if let Some(owner) = owner_of(&site.base) {
        let own = fields_at(site, &[owner.clone()], lookup, context);
        if !own.is_empty() {
            return own;
        }
        // 静态类型是具体类时不再猜派生类（由类型测试证明后 VirtualDispatchFolding 处理）。
        let is_object = owner.namespace.as_ref() == "System" && owner.name.as_ref() == "Object";
        if !is_object && !is_bare_type_parameter(&owner) {
            return Vec::new();
        }
        // 共享实现里擦成 object 的 T，或已经定成类型形参：T 的实参只能是约束类的派生，字段在约束类上。
        let constraints = lookup.class_constraints_in_scope(&method.method);
        if !constraints.is_empty() {
            let constrained = fields_at(site, &constraints, lookup, context);
            if !constrained.is_empty() {
                return constrained;
            }
        }
    }
    if let Some(proven) = same_pointer_type(method, &site.base, definitions) {
        let own = fields_at(site, &[proven], lookup, context);
        if !own.is_empty() {
            return own;
        }
    }
    Vec::new()
}

fn is_bare_type_parameter(key: &TypeKey) -> bool {
    key.assembly.is_empty()
        && key.namespace.is_empty()
        && key.generic_arguments.is_empty()
        && !key.name.is_empty()
        && key.name.starts_with('T')
        && key.name[1..].chars().all(|c| c.is_ascii_digit())
}

fn same_pointer_type(
    method: &SemanticMethod,
    base_expression: &Arc<SemanticExpression>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Option<TypeKey> {
    let root = pointer_root(base_expression, definitions)?;
    let mut found: Option<TypeKey> = None;
    for block in &method.blocks {
        for statement in block.statements.iter() {
            for expr in SemanticExpressionWalk::all_statement(statement) {
                let SemanticExpressionKind::Field {
                    key,
                    receiver: Some(receiver),
                    is_static: false,
                    ..
                } = &expr.kind
                else {
                    continue;
                };
                if pointer_root(receiver, definitions) != Some(root) {
                    continue;
                }
                let declaring = key.declaring_type.clone();
                match &found {
                    None => found = Some(declaring),
                    Some(existing) => {
                        if existing != &declaring && !TypeKey::same_definition(existing, &declaring)
                        {
                            return None;
                        }
                    }
                }
            }
        }
    }
    found
}

fn pointer_root(
    expression: &Arc<SemanticExpression>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Option<(bool, i32)> {
    let mut current = expression.clone();
    let mut seen: HashSet<i32> = HashSet::new();
    for _ in 0..4 {
        match &current.kind {
            SemanticExpressionKind::Parameter { index, .. } => return Some((true, *index)),
            SemanticExpressionKind::Local { id, .. } => {
                if !seen.insert(*id) {
                    return Some((false, *id));
                }
                let Some(defined) = definitions.get(id) else {
                    return Some((false, *id));
                };
                if !matches!(
                    defined.kind,
                    SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
                ) {
                    return Some((false, *id));
                }
                current = defined.clone();
            }
            _ => return None,
        }
    }
    match &current.kind {
        SemanticExpressionKind::Local { id, .. } => Some((false, *id)),
        _ => None,
    }
}

fn owner_of(expression: &SemanticExpression) -> Option<TypeKey> {
    match &expression.ty {
        TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
        TypeConstraint::ManagedValue { ty: key, .. } => Some(key.clone()),
        _ => None,
    }
}

fn fields_at(
    site: &Site,
    types: &[TypeKey],
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> Vec<InstanceFieldBinding> {
    let mut found: Vec<InstanceFieldBinding> = Vec::new();
    let mut seen: IndexSet<String> = IndexSet::new();
    for ty in types {
        let Some(field) = lookup.find_instance_field(ty, site.offset, Some(context)) else {
            continue;
        };
        if site.offset > 0
            && lookup
                .find_instance_field(ty, site.offset - 1, Some(context))
                .is_some_and(|previous| previous.key == field.key)
        {
            continue;
        }
        let width = field_width(&field.ty, lookup, context);
        if width != site.width || !compatible(&field.ty, &site.value.ty) {
            continue;
        }
        let name = format!("{}.{}", field.key.declaring_type.name, field.key.name);
        if seen.insert(name) {
            found.push(field);
        }
    }
    found.truncate(6);
    found
}

fn compatible(field: &TypeConstraint, value: &TypeConstraint) -> bool {
    if matches!(value, TypeConstraint::Unknown { .. }) {
        return true;
    }
    match (field, value) {
        (
            TypeConstraint::ManagedReference { ty: Some(left), .. },
            TypeConstraint::ManagedReference {
                ty: Some(right), ..
            },
        ) => {
            TypeKey::same_definition(left, right)
                || left.name.as_ref() == "Object"
                || right.name.as_ref() == "Object"
        }
        (TypeConstraint::ManagedReference { .. }, TypeConstraint::ManagedReference { .. }) => true,
        (TypeConstraint::Integer { .. }, TypeConstraint::Integer { .. }) => true,
        (TypeConstraint::Float { width: left, .. }, TypeConstraint::Float { width: right, .. }) => {
            left == right
        }
        (
            TypeConstraint::ManagedValue { ty: left, .. },
            TypeConstraint::ManagedValue { ty: right, .. },
        ) => TypeKey::same_definition(left, right),
        (TypeConstraint::Integer { .. }, TypeConstraint::Enum { .. }) => true,
        (TypeConstraint::Enum { .. }, TypeConstraint::Integer { .. }) => true,
        _ => false,
    }
}

fn field_width(ty: &TypeConstraint, lookup: &dyn IInstanceFieldLookup, context: &TypeKey) -> i32 {
    match ty {
        TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => 8,
        TypeConstraint::Integer { width, .. } if *width > 0 => width / 8,
        TypeConstraint::Float { width, .. } if *width > 0 => width / 8,
        TypeConstraint::Enum { underlying, .. } => match &**underlying {
            TypeConstraint::Integer { width, .. } if *width > 0 => width / 8,
            _ => 0,
        },
        TypeConstraint::ManagedValue { ty: key, .. } => lookup
            .unboxed_instance_size(key, Some(context))
            .unwrap_or(0),
        _ => 0,
    }
}

fn downcast(
    basis: &Arc<SemanticExpression>,
    declaring: &TypeKey,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> Arc<SemanticExpression> {
    if let TypeConstraint::ManagedReference {
        ty: Some(owner), ..
    } = &basis.ty
        && !TypeKey::same_definition(owner, declaring)
        && lookup.is_assignable_to(owner, declaring, Some(context)) != Some(true)
        && lookup.is_assignable_to(declaring, owner, Some(context)) == Some(true)
    {
        return Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Unary {
                operator: Arc::from("cast"),
                operand: basis.clone(),
            },
            TypeConstraint::ManagedReference {
                ty: Some(declaring.clone()),
                evidence: basis.evidence.clone(),
            },
            basis.evidence.clone(),
        ));
    }
    basis.clone()
}

fn rewrite_site(
    site: &Site,
    field: &InstanceFieldBinding,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
    original: &SemanticStatement,
) -> SemanticStatement {
    let access = Arc::new(SemanticExpression::new(
        SemanticExpressionKind::Field {
            key: field.key.clone(),
            receiver: Some(downcast(
                &site.base,
                &field.key.declaring_type,
                lookup,
                context,
            )),
            is_static: false,
        },
        field.ty.clone(),
        original.evidence.clone(),
    ));
    if site.store {
        SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: access,
                value: site.value.clone(),
            },
            evidence: original.evidence.clone(),
        }
    } else if let SemanticStatementKind::Assign { target, .. } = &original.kind {
        SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: target.clone(),
                value: access,
            },
            evidence: original.evidence.clone(),
        }
    } else {
        original.clone()
    }
}

struct FieldFact {
    name: String,
    offset: i64,
    width: i32,
    binding: InstanceFieldBinding,
}

fn field_table(
    ty: &TypeKey,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
    cache: &mut IndexMap<TypeKey, Vec<FieldFact>>,
) -> Vec<FieldFact> {
    if let Some(cached) = cache.get(ty) {
        return cached.clone();
    }
    let is_value = lookup.is_value_type(ty, Some(context)) == Some(true);
    let size = lookup.unboxed_instance_size(ty, Some(context));
    let start = if is_value || size.is_some() { 0 } else { 16 };
    let mut limit = size
        .map(|s| s as i64)
        .unwrap_or(if is_value { 64 } else { 96 });
    if !is_value && size.is_none() {
        limit += 16;
    }
    let mut found: Vec<FieldFact> = Vec::new();
    let mut seen: IndexSet<String> = IndexSet::new();
    let mut empty = 0i32;
    let mut at = start;
    while at < limit && found.len() < 8 {
        let field_option = lookup
            .find_instance_field(ty, at, Some(context))
            .filter(|field| starts_at(lookup, ty, at, context, &field.key));
        let Some(field) = field_option else {
            empty += 1;
            if empty > 16 && !found.is_empty() {
                break;
            }
            at += 1;
            continue;
        };
        empty = 0;
        let width = field_width(&field.ty, lookup, context);
        if seen.insert(field.key.name.to_string()) {
            found.push(FieldFact {
                name: field.key.name.to_string(),
                offset: at,
                width,
                binding: field,
            });
        }
        at += (width.max(4) - 1) as i64;
    }
    cache.insert(ty.clone(), found.clone());
    found
}

impl Clone for FieldFact {
    fn clone(&self) -> Self {
        FieldFact {
            name: self.name.clone(),
            offset: self.offset,
            width: self.width,
            binding: self.binding.clone(),
        }
    }
}

pub fn collect_appearing_types(method: &SemanticMethod) -> IndexMap<String, TypeKey> {
    let mut found: IndexMap<String, TypeKey> = IndexMap::new();
    fn add(ty: Option<&TypeConstraint>, found: &mut IndexMap<String, TypeKey>) {
        let key = match ty {
            Some(TypeConstraint::ManagedValue { ty, .. }) => Some(ty.clone()),
            Some(TypeConstraint::ManagedReference { ty: Some(ty), .. }) => Some(ty.clone()),
            _ => None,
        };
        let Some(named) = key else {
            return;
        };
        if matches!(
            named.name.as_ref(),
            "Object" | "ValueType" | "Void" | "String" | "Int32"
        ) {
            return;
        }
        found.entry(named.full_name()).or_insert(named);
    }
    for parameter in method.parameters.iter() {
        add(Some(&parameter.ty), &mut found);
    }
    add(Some(&method.return_type), &mut found);
    for block in &method.blocks {
        for statement in block.statements.iter() {
            for expression in SemanticExpressionWalk::all_statement(statement) {
                add(Some(&expression.ty), &mut found);
                if let SemanticExpressionKind::Field { key, .. } = &expression.kind {
                    let declaring = TypeConstraint::ManagedValue {
                        ty: key.declaring_type.clone(),
                        evidence: expression.evidence.clone(),
                    };
                    add(Some(&declaring), &mut found);
                }
                if let SemanticExpressionKind::Call {
                    method: Some(called),
                    ..
                } = &expression.kind
                {
                    let declaring = TypeConstraint::ManagedValue {
                        ty: called.declaring_type.clone(),
                        evidence: expression.evidence.clone(),
                    };
                    add(Some(&declaring), &mut found);
                }
            }
        }
    }
    found
}

pub struct ListedField {
    pub ty: TypeKey,
    pub field: InstanceFieldBinding,
}

pub fn exact_matches(
    method: &SemanticMethod,
    offset: i64,
    access_width: i32,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> Vec<ListedField> {
    let mut found: Vec<ListedField> = Vec::new();
    if access_width <= 0 {
        return found;
    }
    for ty in collect_appearing_types(method).into_values().take(64) {
        let Some(field) = lookup.find_instance_field(&ty, offset, Some(context)) else {
            continue;
        };
        if offset > 0
            && lookup
                .find_instance_field(&ty, offset - 1, Some(context))
                .is_some_and(|previous| previous.key == field.key)
        {
            continue;
        }
        if field_width(&field.ty, lookup, context) != access_width {
            continue;
        }
        found.push(ListedField { ty, field });
        if found.len() > 8 {
            return Vec::new();
        }
    }
    found
}

pub fn field_from_listed(
    method: &SemanticMethod,
    base_expression: &Arc<SemanticExpression>,
    offset: i64,
    access_width: i32,
    choice: &str,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
    evidence: &EvidenceSet,
) -> Option<Arc<SemanticExpression>> {
    let matches = exact_matches(method, offset, access_width, lookup, context);
    if matches.is_empty() || choice.trim().is_empty() {
        return None;
    }
    let (type_name, leaf) = split_choice(choice.trim());
    let hits: Vec<&ListedField> = matches
        .iter()
        .filter(|item| {
            item.field.key.name.as_ref() == leaf
                && type_name
                    .as_ref()
                    .is_none_or(|name| type_listed(&item.ty, name))
        })
        .collect();
    if hits.len() != 1 {
        return None;
    }
    let hit = hits[0];
    Some(Arc::new(SemanticExpression::new(
        SemanticExpressionKind::Field {
            key: hit.field.key.clone(),
            receiver: Some(base_expression.clone()),
            is_static: false,
        },
        hit.field.ty.clone(),
        evidence.clone(),
    )))
}

fn split_choice(choice: &str) -> (Option<String>, String) {
    if let Some(split_at) = choice.find("::")
        && split_at > 0
        && split_at + 2 < choice.len()
    {
        return (
            Some(choice[..split_at].trim().to_string()),
            choice[split_at + 2..].trim().to_string(),
        );
    }
    if let Some(dot) = choice.rfind('.')
        && dot > 0
        && dot + 1 < choice.len()
    {
        return (
            Some(choice[..dot].trim().to_string()),
            choice[dot + 1..].trim().to_string(),
        );
    }
    (None, choice.to_string())
}

fn type_listed(ty: &TypeKey, name: &str) -> bool {
    ty.full_name() == name || ty.name.as_ref() == name
}

fn apply_unassigned_pairs(
    method: SemanticMethod,
    lookup: &dyn IInstanceFieldLookup,
) -> LeftoverSiteChoiceResult {
    let mut tables: IndexMap<TypeKey, Vec<FieldFact>> = IndexMap::new();
    let context = method.method.declaring_type.clone();
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    let mut folded = 0i32;
    for block in &method.blocks {
        let mut statements: Vec<SemanticStatement> = Vec::new();
        let mut changed = false;
        for statement in block.statements.iter() {
            if let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind
                && let Some(paired) =
                    try_unassigned_pair(&method, arguments, lookup, &context, &mut tables)
            {
                statements.extend(paired);
                changed = true;
                folded += 1;
                continue;
            }
            statements.push(statement.clone());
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
    if folded == 0 {
        LeftoverSiteChoiceResult { method, folded: 0 }
    } else {
        LeftoverSiteChoiceResult {
            method: SemanticReachability::keep_reachable(&method, &rewritten),
            folded,
        }
    }
}

fn try_unassigned_pair(
    method: &SemanticMethod,
    arguments: &[SemanticExpression],
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
    tables: &mut IndexMap<TypeKey, Vec<FieldFact>>,
) -> Option<Vec<SemanticStatement>> {
    if arguments.len() != 3 {
        return None;
    }
    let SemanticExpressionKind::Parameter {
        name: receiver_name,
        ..
    } = &arguments[2].kind
    else {
        return None;
    };
    let receiver = Arc::new(arguments[2].clone());
    let _ = receiver_name;
    let widths = [
        width_of(0, &arguments[0], lookup),
        width_of(0, &arguments[1], lookup),
    ];
    if widths[0] <= 0 || widths[1] <= 0 {
        return None;
    }
    let mut assigned: IndexSet<String> = IndexSet::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let SemanticExpressionKind::Field {
                    key,
                    receiver: Some(rec),
                    ..
                } = &target.kind
                && matches!(&rec.kind, SemanticExpressionKind::Parameter { name, .. } if name.as_ref() == "this")
            {
                assigned.insert(key.name.to_string());
            }
        }
    }
    let declaring = method.method.declaring_type.clone();
    let table = field_table(&declaring, lookup, context, tables);
    let mut open: Vec<&FieldFact> = table
        .iter()
        .filter(|field| field.width == widths[0] || field.width == widths[1])
        .filter(|field| !assigned.contains(&field.name))
        .collect();
    open.sort_by_key(|field| field.offset);
    if open.len() != 2 || open[0].width != widths[0] || open[1].width != widths[1] {
        return None;
    }
    if open[1].offset != open[0].offset + open[0].width as i64 {
        return None;
    }
    let evidence = arguments[0].evidence.clone();
    Some(vec![
        SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::Field {
                        key: open[0].binding.key.clone(),
                        receiver: Some(receiver.clone()),
                        is_static: false,
                    },
                    open[0].binding.ty.clone(),
                    evidence.clone(),
                )),
                value: Arc::new(arguments[0].clone()),
            },
            evidence: evidence.clone(),
        },
        SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::Field {
                        key: open[1].binding.key.clone(),
                        receiver: Some(receiver),
                        is_static: false,
                    },
                    open[1].binding.ty.clone(),
                    evidence.clone(),
                )),
                value: Arc::new(arguments[1].clone()),
            },
            evidence: evidence.clone(),
        },
    ])
}

#[allow(dead_code)]
fn _compiler_marker(_: &CompilerGeneratedNames) {}
