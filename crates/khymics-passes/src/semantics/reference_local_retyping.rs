//! Port of `Khymics.Decompiler/Semantics/ReferenceLocalRetyping.cs`.

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};

use khymics_core::ir::{
    ConstValue, ManagedArrayType, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use super::async_state_machine_folding::AsyncStateMachineFolding;
use super::definition_coverage::DefinitionCoverage;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;

/// C# `{struct}Result` — 内部；公开 `apply` 保持既有签名。
pub struct ReferenceLocalRetypingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// 把已经能定成托管引用的 64 位 GPR 局部写回每一次使用。
pub struct ReferenceLocalRetyping;

impl ReferenceLocalRetyping {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        apply_result(method, lookup).method
    }

    /// 局部的 byref 类型是 SSA 按当时整张 φ 定的：那几路折掉之后全赋同一种引用时改回该引用。
    pub fn stale_by_ref_locals(method: SemanticMethod) -> SemanticMethod {
        stale_by_ref_locals(method)
    }

    /// 地址局部的每次赋值都已收成同一种标量/值类型字段读时，残留引用型改回字段类型。
    pub fn retype_field_value_locals(method: SemanticMethod) -> SemanticMethod {
        retype_field_value_locals(method)
    }
}

pub fn apply_result(
    method: SemanticMethod,
    lookup: Option<&dyn IInstanceFieldLookup>,
) -> ReferenceLocalRetypingResult {
    let (mut types, boxed) = infer(&method, lookup);
    if types.is_empty() {
        return ReferenceLocalRetypingResult { method, folded: 0 };
    }
    // 已经定成值类型的局部读字段、调实例方法时不能因此改成引用。
    let context = method.method.declaring_type.clone();
    let mut remove: Vec<i32> = Vec::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            for expr in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::Local { id, .. } = &expr.kind
                    && let TypeConstraint::ManagedValue { ty: held, .. } = &expr.ty
                    && let Some(inferred) = types.get(id)
                    && let TypeConstraint::ManagedReference {
                        ty: Some(referenced),
                        ..
                    } = inferred
                    && (TypeKey::same_definition(held, referenced)
                        || held.name == referenced.name
                        || lookup
                            .is_some_and(|l| l.is_value_type(held, Some(&context)) == Some(true)))
                {
                    remove.push(*id);
                }
            }
        }
    }
    for id in remove {
        types.shift_remove(&id);
    }
    if types.is_empty() {
        return ReferenceLocalRetypingResult { method, folded: 0 };
    }
    retype(method, &types, Some(&boxed))
}

fn retype(
    method: SemanticMethod,
    types: &IndexMap<i32, TypeConstraint>,
    boxed: Option<&IndexSet<i32>>,
) -> ReferenceLocalRetypingResult {
    let folded = std::cell::Cell::new(0i32);
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    for block in &method.blocks {
        let before = folded.get();
        let statements: Vec<SemanticStatement> = block
            .statements
            .iter()
            .map(|statement| {
                SemanticExpressionMap::map_statement(statement, &|expression: Arc<
                    SemanticExpression,
                >| {
                    if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                        && let Some(ty) = types.get(id)
                        && !same_shape(&expression.ty, ty)
                        && (!carries_specific_reference(&expression.ty)
                            || boxed.is_some_and(|b| b.contains(id)))
                    {
                        folded.set(folded.get() + 1);
                        return Arc::new(SemanticExpression {
                            kind: expression.kind.clone(),
                            ty: ty.clone(),
                            evidence: expression.evidence.clone(),
                        });
                    }
                    expression
                })
            })
            .collect();
        if folded.get() != before {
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
    let count = folded.get();
    if count == 0 {
        ReferenceLocalRetypingResult { method, folded: 0 }
    } else {
        ReferenceLocalRetypingResult {
            method: if rewritten.is_empty() {
                method
            } else {
                SemanticReachability::keep_reachable(&method, &rewritten)
            },
            folded: count,
        }
    }
}

fn stale_by_ref_locals(mut method: SemanticMethod) -> SemanticMethod {
    let mut excluded = collect_unsafe_retype_locals(&method, true);
    for (id, symbol) in method.locals.symbols() {
        if symbol.is_ref_local {
            excluded.insert(*id);
        }
    }
    let mut has_by_ref_occurrence: IndexSet<i32> = IndexSet::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Return {
                value: Some(returned),
            } = &statement.kind
                && matches!(method.return_type, TypeConstraint::ManagedByRef { .. })
                && let SemanticExpressionKind::Local { id, .. } = &returned.kind
            {
                excluded.insert(*id);
            }
            for expr in SemanticExpressionWalk::all_statement(statement) {
                match &expr.kind {
                    SemanticExpressionKind::Local { id, .. }
                        if matches!(expr.ty, TypeConstraint::ManagedByRef { .. }) =>
                    {
                        has_by_ref_occurrence.insert(*id);
                    }
                    SemanticExpressionKind::Dereference { pointer }
                        if matches!(pointer.kind, SemanticExpressionKind::Local { .. }) =>
                    {
                        if let SemanticExpressionKind::Local { id, .. } = &pointer.kind {
                            excluded.insert(*id);
                        }
                    }
                    SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } if matches!(name.as_ref(), "load.unknown" | "store.unknown")
                        && !arguments.is_empty() =>
                    {
                        let addr_arg = if name.as_ref() == "store.unknown" && arguments.len() >= 2 {
                            &arguments[1]
                        } else {
                            &arguments[0]
                        };
                        if let SemanticExpressionKind::Local { id, .. } = &addr_arg.kind {
                            excluded.insert(*id);
                        }
                    }
                    SemanticExpressionKind::Call {
                        arguments,
                        parameter_types,
                        ..
                    } => {
                        for (i, pty) in parameter_types.iter().enumerate() {
                            if matches!(pty, TypeConstraint::ManagedByRef { .. })
                                && matches!(
                                    arguments.get(i).map(|a| &a.kind),
                                    Some(SemanticExpressionKind::Local { id: _, .. })
                                )
                                && let SemanticExpressionKind::Local { id, .. } = &arguments[i].kind
                            {
                                excluded.insert(*id);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    for _round in 0..4 {
        let mut by_local: IndexMap<i32, Vec<TypeConstraint>> = IndexMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && has_by_ref_occurrence.contains(id)
                    && !excluded.contains(id)
                {
                    by_local.entry(*id).or_default().push(value.ty.clone());
                }
            }
        }
        let chosen: IndexMap<i32, TypeConstraint> = by_local
            .iter()
            .filter_map(|(id, tys)| {
                let first = &tys[0];
                (matches!(first, &TypeConstraint::ManagedReference { ty: Some(_), .. })
                    && tys.iter().all(|t| same_shape(t, first)))
                .then_some((*id, first.clone()))
            })
            .collect();
        if chosen.is_empty() {
            break;
        }
        method =
            SemanticExpressionMap::map_method(&method, &|expression: Arc<SemanticExpression>| {
                if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                    && let Some(ty) = chosen.get(id)
                {
                    return Arc::new(SemanticExpression {
                        kind: expression.kind.clone(),
                        ty: ty.clone(),
                        evidence: expression.evidence.clone(),
                    });
                }
                expression
            });
    }
    retype_field_value_locals(method)
}

fn retype_field_value_locals(method: SemanticMethod) -> SemanticMethod {
    let mut excluded = collect_unsafe_retype_locals(&method, true);
    for block in &method.blocks {
        for statement in block.statements.iter() {
            for expr in SemanticExpressionWalk::all_statement(statement) {
                match &expr.kind {
                    SemanticExpressionKind::Dereference { pointer }
                        if matches!(pointer.kind, SemanticExpressionKind::Local { .. }) =>
                    {
                        if let SemanticExpressionKind::Local { id, .. } = &pointer.kind {
                            excluded.insert(*id);
                        }
                    }
                    SemanticExpressionKind::Field {
                        key,
                        receiver: Some(receiver),
                        is_static: false,
                    } if matches!(&receiver.kind, SemanticExpressionKind::Local { .. })
                        && matches!(&receiver.ty, TypeConstraint::ManagedReference { ty: Some(stale_owner), .. } if TypeKey::same_definition(stale_owner, &key.declaring_type)) =>
                    {
                        if let SemanticExpressionKind::Local { id, .. } = &receiver.kind {
                            excluded.insert(*id);
                        }
                    }
                    SemanticExpressionKind::Call {
                        method: Some(m),
                        receiver: Some(receiver),
                        ..
                    } if matches!(&receiver.kind, SemanticExpressionKind::Local { .. })
                        && !is_object(&m.declaring_type)
                        && matches!(&receiver.ty, TypeConstraint::ManagedReference { ty: Some(stale_owner), .. } if TypeKey::same_definition(stale_owner, &m.declaring_type)) =>
                    {
                        if let SemanticExpressionKind::Local { id, .. } = &receiver.kind {
                            excluded.insert(*id);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    let mut types: IndexMap<i32, Option<TypeConstraint>> = IndexMap::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                continue;
            };
            if excluded.contains(id) {
                continue;
            }
            let ty = if matches!(value.kind, SemanticExpressionKind::Field { .. })
                && matches!(
                    value.ty,
                    TypeConstraint::Integer { .. }
                        | TypeConstraint::Float { .. }
                        | TypeConstraint::ManagedValue { .. }
                ) {
                Some(value.ty.clone())
            } else {
                None
            };
            match types.get(id) {
                None => {
                    types.insert(*id, ty);
                }
                Some(Some(known)) => {
                    let keep = ty
                        .as_ref()
                        .is_some_and(|t| same_shape(known, t))
                        .then_some(known.clone());
                    types.insert(*id, keep);
                }
                Some(None) => {}
            }
        }
    }
    if types.values().all(|t| t.is_none()) {
        return method;
    }
    let retyped = std::cell::Cell::new(0i32);
    let mapped =
        SemanticExpressionMap::map_method(&method, &|expression: Arc<SemanticExpression>| {
            if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                && matches!(
                    expression.ty,
                    TypeConstraint::ManagedReference { .. }
                        | TypeConstraint::ManagedByRef { .. }
                        | TypeConstraint::NativePointer { .. }
                )
                && let Some(Some(ty)) = types.get(id)
            {
                retyped.set(retyped.get() + 1);
                return Arc::new(SemanticExpression {
                    kind: expression.kind.clone(),
                    ty: ty.clone(),
                    evidence: expression.evidence.clone(),
                });
            }
            expression
        });
    if retyped.get() == 0 { method } else { mapped }
}

fn collect_unsafe_retype_locals(
    method: &SemanticMethod,
    include_lambda_locals: bool,
) -> IndexSet<i32> {
    let mut unsafe_locals: IndexSet<i32> = DefinitionCoverage::uncovered(method)
        .iter()
        .copied()
        .collect();
    unsafe_locals.extend(
        SemanticDefinitions::by_ref_arguments(method, None)
            .iter()
            .copied(),
    );
    for block in &method.blocks {
        for statement in block.statements.iter() {
            for expr in SemanticExpressionWalk::all_statement(statement) {
                match &expr.kind {
                    SemanticExpressionKind::AddressOf { target }
                        if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                    {
                        if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                            unsafe_locals.insert(*id);
                        }
                    }
                    SemanticExpressionKind::Unary {
                        operator, operand, ..
                    } if operator.to_ascii_lowercase().contains("addr")
                        || matches!(operator.as_ref(), "&" | "ref" | "out") =>
                    {
                        if let SemanticExpressionKind::Local { id, .. } = &operand.kind {
                            unsafe_locals.insert(*id);
                        }
                    }
                    SemanticExpressionKind::Lambda { .. } if include_lambda_locals => {
                        for captured in SemanticExpressionWalk::all(Some(&expr)) {
                            if let SemanticExpressionKind::Local { id, .. } = &captured.kind {
                                unsafe_locals.insert(*id);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    unsafe_locals
}

fn all_statements(method: &SemanticMethod) -> Vec<SemanticStatement> {
    let mut result = Vec::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            result.push(statement.clone());
            for expr in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::Lambda { body, graph, .. } = &expr.kind {
                    result.extend(body.iter().cloned());
                    if let Some(graph) = graph {
                        for b in graph.blocks.iter() {
                            result.extend(b.statements.iter().cloned());
                        }
                    }
                }
            }
        }
    }
    result
}

fn infer(
    method: &SemanticMethod,
    lookup: Option<&dyn IInstanceFieldLookup>,
) -> (IndexMap<i32, TypeConstraint>, IndexSet<i32>) {
    let mut found: IndexMap<i32, Option<TypeConstraint>> = IndexMap::new();
    let mut copies: Vec<(i32, i32)> = Vec::new();
    let unsafe_locals = collect_unsafe_retype_locals(method, false);
    let mut rejected: IndexSet<i32> = unsafe_locals.iter().copied().collect();
    let mut strong: IndexSet<i32> = IndexSet::new();
    let context = method.method.declaring_type.clone();
    let return_type = AsyncStateMachineFolding::body_return_type(method, lookup);
    for statement in all_statements(method) {
        collect_statement(
            &statement,
            return_type.as_ref(),
            &mut found,
            &mut copies,
            &mut rejected,
            &mut strong,
            lookup,
            &context,
        );
    }
    collect_integer_uses(method, &mut rejected);

    // 装箱流到的局部只能是 object。
    let mut boxed: IndexMap<i32, TypeConstraint> = IndexMap::new();
    for statement in all_statements(method) {
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
            && matches!(&value.kind, SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "box")
        {
            boxed.insert(*id, value.ty.clone());
        }
    }
    let mut changed = true;
    for _round in 0..64 {
        if !changed {
            break;
        }
        changed = false;
        for (destination, source) in copies.clone() {
            if rejected.contains(&source) {
                changed |= rejected.insert(destination);
                if found.contains_key(&destination) {
                    found.insert(destination, None);
                }
                continue;
            }
            if rejected.contains(&destination) {
                continue;
            }
            changed |= propagate_forward(
                &mut found,
                &mut strong,
                &mut rejected,
                source,
                destination,
                lookup,
                &context,
            );
            changed |= propagate_backward_untyped(&mut found, &strong, destination, source);
        }
    }
    let mut not_reference: IndexSet<i32> = unsafe_locals.iter().copied().collect();
    if !boxed.is_empty() {
        collect_integer_uses(method, &mut not_reference);
        for statement in all_statements(method) {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && !matches!(&value.kind, SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "box")
                && (is_clearly_not_reference(value)
                    || is_narrow_integer(&target.ty)
                    || ManagedArrayType::is_array(&value.ty))
            {
                not_reference.insert(*id);
            }
        }
        let mut grew = true;
        while grew {
            grew = false;
            for (destination, source) in &copies {
                if !not_reference.contains(destination)
                    && let Some(box_ty) = boxed.get(source).cloned()
                    && !boxed.contains_key(destination)
                {
                    boxed.insert(*destination, box_ty);
                    grew = true;
                }
            }
        }
    }
    for id in rejected.clone() {
        found.insert(id, None);
    }
    let mut boxed_locals: IndexSet<i32> = IndexSet::new();
    for (id, box_ty) in &boxed {
        if !not_reference.contains(id) {
            found.insert(*id, Some(box_ty.clone()));
            boxed_locals.insert(*id);
        }
    }
    let types: IndexMap<i32, TypeConstraint> = found
        .into_iter()
        .filter_map(|(id, ty)| ty.filter(|t| can_retype_to(t)).map(|t| (id, t)))
        .collect();
    (types, boxed_locals)
}

fn collect_statement(
    statement: &SemanticStatement,
    return_type: Option<&TypeConstraint>,
    found: &mut IndexMap<i32, Option<TypeConstraint>>,
    copies: &mut Vec<(i32, i32)>,
    rejected: &mut IndexSet<i32>,
    strong: &mut IndexSet<i32>,
    lookup: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
) {
    match &statement.kind {
        SemanticStatementKind::Assign { target, value } => {
            if let SemanticExpressionKind::Local { id: dest_id, .. } = &target.kind {
                if is_clearly_not_reference(value) || is_narrow_integer(&target.ty) {
                    rejected.insert(*dest_id);
                } else {
                    if let TypeConstraint::ManagedReference {
                        ty: Some(dest_key), ..
                    } = &target.ty
                        && !is_object(dest_key)
                    {
                        mark(
                            found,
                            rejected,
                            strong,
                            *dest_id,
                            target.ty.clone(),
                            lookup,
                            context,
                            true,
                        );
                    }
                    mark(
                        found,
                        rejected,
                        strong,
                        *dest_id,
                        value_type_of(value, lookup, context),
                        lookup,
                        context,
                        true,
                    );
                }
                if let SemanticExpressionKind::Local { id: source_id, .. } = &value.kind {
                    copies.push((*dest_id, *source_id));
                }
            } else if let SemanticExpressionKind::Local { id: copied_id, .. } = &value.kind {
                mark(
                    found,
                    rejected,
                    strong,
                    *copied_id,
                    target.ty.clone(),
                    lookup,
                    context,
                    !is_object_type(&target.ty),
                );
            }
            collect_expression(target, found, copies, rejected, strong, lookup, context);
            collect_expression(value, found, copies, rejected, strong, lookup, context);
        }
        SemanticStatementKind::Return { value: Some(value) } => {
            if let SemanticExpressionKind::Local {
                id: returned_id, ..
            } = &value.kind
                && let Some(return_type) = return_type
            {
                mark(
                    found,
                    rejected,
                    strong,
                    *returned_id,
                    return_type.clone(),
                    lookup,
                    context,
                    !is_object_type(return_type),
                );
            }
            collect_expression(value, found, copies, rejected, strong, lookup, context);
        }
        SemanticStatementKind::Expression { value } => {
            collect_expression(value, found, copies, rejected, strong, lookup, context);
        }
        SemanticStatementKind::Throw { value, .. } => {
            collect_expression(value, found, copies, rejected, strong, lookup, context);
        }
        SemanticStatementKind::ConditionalBranch { condition, .. } => {
            collect_expression(condition, found, copies, rejected, strong, lookup, context);
        }
        SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
            for argument in arguments.iter() {
                collect_expression(
                    &Arc::new(argument.clone()),
                    found,
                    copies,
                    rejected,
                    strong,
                    lookup,
                    context,
                );
            }
        }
        SemanticStatementKind::IndirectBranch { target } => {
            collect_expression(target, found, copies, rejected, strong, lookup, context);
        }
        _ => {}
    }
}

fn collect_expression(
    expression: &Arc<SemanticExpression>,
    found: &mut IndexMap<i32, Option<TypeConstraint>>,
    copies: &mut Vec<(i32, i32)>,
    rejected: &mut IndexSet<i32>,
    strong: &mut IndexSet<i32>,
    lookup: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
) {
    match &expression.kind {
        SemanticExpressionKind::Call {
            receiver,
            method,
            arguments,
            parameter_types,
            structure_return,
            hidden_method_info,
            ..
        } => {
            if let Some(receiver) = receiver {
                if let SemanticExpressionKind::Local {
                    id: receiver_id, ..
                } = &receiver.kind
                    && let Some(owner) = method.as_ref().map(|m| &m.declaring_type)
                    && !ManagedArrayType::is_array(&TypeConstraint::ManagedReference {
                        ty: Some(owner.clone()),
                        evidence: expression.evidence.clone(),
                    })
                    && lookup.is_none_or(|l| l.is_value_type(owner, Some(context)) != Some(true))
                {
                    mark(
                        found,
                        rejected,
                        strong,
                        *receiver_id,
                        TypeConstraint::ManagedReference {
                            ty: Some(owner.clone()),
                            evidence: expression.evidence.clone(),
                        },
                        lookup,
                        context,
                        false,
                    );
                }
                collect_expression(receiver, found, copies, rejected, strong, lookup, context);
            }
            for (index, argument) in arguments.iter().enumerate() {
                if index < parameter_types.len()
                    && let SemanticExpressionKind::Local { id: arg_id, .. } = &argument.kind
                {
                    mark(
                        found,
                        rejected,
                        strong,
                        *arg_id,
                        parameter_types[index].clone(),
                        lookup,
                        context,
                        false,
                    );
                }
                collect_expression(
                    &Arc::new(argument.clone()),
                    found,
                    copies,
                    rejected,
                    strong,
                    lookup,
                    context,
                );
            }
            for extra in [structure_return.as_ref(), hidden_method_info.as_ref()]
                .into_iter()
                .flatten()
            {
                collect_expression(extra, found, copies, rejected, strong, lookup, context);
            }
        }
        SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } => {
            collect_expression(receiver, found, copies, rejected, strong, lookup, context);
        }
        SemanticExpressionKind::Binary { left, right, .. } => {
            collect_expression(left, found, copies, rejected, strong, lookup, context);
            collect_expression(right, found, copies, rejected, strong, lookup, context);
        }
        SemanticExpressionKind::Unary { operand, .. } => {
            collect_expression(operand, found, copies, rejected, strong, lookup, context);
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            arguments,
            structure_return,
            float_registers,
            ..
        } => {
            for argument in arguments.iter() {
                collect_expression(
                    &Arc::new(argument.clone()),
                    found,
                    copies,
                    rejected,
                    strong,
                    lookup,
                    context,
                );
            }
            for extra in [structure_return.clone()]
                .into_iter()
                .flatten()
                .chain(float_registers.iter().map(|a| Arc::new(a.clone())))
            {
                collect_expression(&extra, found, copies, rejected, strong, lookup, context);
            }
        }
        SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            extra_indices,
            ..
        } => {
            collect_expression(array, found, copies, rejected, strong, lookup, context);
            collect_expression(index, found, copies, rejected, strong, lookup, context);
            if let Some(second) = second {
                collect_expression(second, found, copies, rejected, strong, lookup, context);
            }
            for extra in extra_indices.iter() {
                collect_expression(
                    &Arc::new(extra.clone()),
                    found,
                    copies,
                    rejected,
                    strong,
                    lookup,
                    context,
                );
            }
        }
        SemanticExpressionKind::NewObject { arguments, .. } => {
            for argument in arguments.iter() {
                collect_expression(
                    &Arc::new(argument.clone()),
                    found,
                    copies,
                    rejected,
                    strong,
                    lookup,
                    context,
                );
            }
        }
        SemanticExpressionKind::NewArray { .. } => {
            // Operands = lengths + elements (core `operands()` helper).
            if let SemanticExpressionKind::NewArray { .. } = &expression.kind {
                for operand in SemanticExpression::operands(expression) {
                    collect_expression(&operand, found, copies, rejected, strong, lookup, context);
                }
            }
        }
        SemanticExpressionKind::Dereference { pointer } => {
            collect_expression(pointer, found, copies, rejected, strong, lookup, context);
        }
        SemanticExpressionKind::AddressOf { target } => {
            collect_expression(target, found, copies, rejected, strong, lookup, context);
        }
        SemanticExpressionKind::StackAlloc { count, .. } => {
            collect_expression(count, found, copies, rejected, strong, lookup, context);
        }
        SemanticExpressionKind::Await { expression: inner } => {
            collect_expression(inner, found, copies, rejected, strong, lookup, context);
        }
        SemanticExpressionKind::Lambda { body, graph, .. } => {
            let unknown = TypeConstraint::unknown(expression.evidence.clone());
            for statement in body.iter() {
                collect_statement(
                    statement,
                    Some(&unknown),
                    found,
                    copies,
                    rejected,
                    strong,
                    lookup,
                    context,
                );
            }
            if let Some(graph) = graph {
                for block in graph.blocks.iter() {
                    for statement in block.statements.iter() {
                        collect_statement(
                            statement,
                            Some(&unknown),
                            found,
                            copies,
                            rejected,
                            strong,
                            lookup,
                            context,
                        );
                    }
                }
            }
        }
        _ => {}
    }
}

fn collect_integer_uses(method: &SemanticMethod, rejected: &mut IndexSet<i32>) {
    for statement in all_statements(method) {
        if let SemanticStatementKind::IndirectBranch { target } = &statement.kind {
            reject_local(target, rejected);
        }
        for root in SemanticExpressionWalk::roots(&statement) {
            reject_integer_uses(&root, rejected);
        }
    }
}

fn reject_integer_uses(expression: &Arc<SemanticExpression>, rejected: &mut IndexSet<i32>) {
    match &expression.kind {
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
            ..
        } if !matches!(operator.as_ref(), "==" | "!=" | "eq" | "ne" | "ceq" | "cne") => {
            reject_local(left, rejected);
            reject_local(right, rejected);
            reject_integer_uses(left, rejected);
            reject_integer_uses(right, rejected);
        }
        SemanticExpressionKind::Binary { left, right, .. } => {
            reject_integer_uses(left, rejected);
            reject_integer_uses(right, rejected);
        }
        SemanticExpressionKind::Unary {
            operator, operand, ..
        } if !matches!(operator.as_ref(), "cast" | "int_convert" | "uint_convert") => {
            reject_local(operand, rejected);
            reject_integer_uses(operand, rejected);
        }
        SemanticExpressionKind::Unary { operand, .. } => {
            reject_integer_uses(operand, rejected);
        }
        SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            extra_indices,
            ..
        } => {
            reject_local(index, rejected);
            reject_integer_uses(array, rejected);
            reject_integer_uses(index, rejected);
            if let Some(second) = second {
                reject_local(second, rejected);
                reject_integer_uses(second, rejected);
            }
            for extra in extra_indices.iter() {
                let extra_arc = Arc::new(extra.clone());
                reject_local(&extra_arc, rejected);
                reject_integer_uses(&extra_arc, rejected);
            }
        }
        SemanticExpressionKind::StackAlloc { count, .. } => {
            reject_local(count, rejected);
            reject_integer_uses(count, rejected);
        }
        SemanticExpressionKind::Dereference { pointer } => {
            reject_local(pointer, rejected);
            reject_integer_uses(pointer, rejected);
        }
        SemanticExpressionKind::Call {
            receiver,
            method,
            display_name,
            arguments,
            parameter_types,
            ..
        } => {
            if let Some(receiver) = receiver {
                reject_integer_uses(receiver, rejected);
            }
            let comparison = is_comparison_call(method.as_ref(), display_name);
            for (index, argument) in arguments.iter().enumerate() {
                if !comparison
                    && index < parameter_types.len()
                    && matches!(
                        parameter_types[index],
                        TypeConstraint::Integer { .. }
                            | TypeConstraint::Float { .. }
                            | TypeConstraint::Enum { .. }
                    )
                {
                    reject_local(&Arc::new(argument.clone()), rejected);
                }
                reject_integer_uses(&Arc::new(argument.clone()), rejected);
            }
        }
        SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } => {
            reject_integer_uses(receiver, rejected);
        }
        SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
            for argument in arguments.iter() {
                reject_integer_uses(&Arc::new(argument.clone()), rejected);
            }
        }
        SemanticExpressionKind::NewObject { arguments, .. } => {
            for argument in arguments.iter() {
                reject_integer_uses(&Arc::new(argument.clone()), rejected);
            }
        }
        SemanticExpressionKind::NewArray { .. } => {
            for length in expression.lengths() {
                reject_local(&length, rejected);
                reject_integer_uses(&length, rejected);
            }
            if let SemanticExpressionKind::NewArray { elements, .. } = &expression.kind {
                for element in elements.iter() {
                    reject_integer_uses(&Arc::new(element.clone()), rejected);
                }
            }
        }
        _ => {}
    }
}

fn reject_local(expression: &Arc<SemanticExpression>, rejected: &mut IndexSet<i32>) {
    if let SemanticExpressionKind::Local { id, .. } = &peel(expression).kind {
        rejected.insert(*id);
    }
}

fn peel(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
    let mut current = expression.clone();
    while let SemanticExpressionKind::Unary {
        operator, operand, ..
    } = &current.kind
    {
        if !matches!(operator.as_ref(), "cast" | "int_convert" | "uint_convert") {
            break;
        }
        current = operand.clone();
    }
    current
}

fn is_clearly_not_reference(value: &SemanticExpression) -> bool {
    let peeled = peel(&Arc::new(value.clone()));
    if is_reference(&peeled.ty) || is_null_like(&peeled) {
        return false;
    }
    if let SemanticExpressionKind::Call {
        method,
        display_name,
        ..
    } = &peeled.kind
        && is_comparison_call(method.as_ref(), display_name)
    {
        return true;
    }
    matches!(
        peeled.kind,
        SemanticExpressionKind::Binary { .. } | SemanticExpressionKind::NewArray { .. }
    ) || matches!(&peeled.ty, TypeConstraint::Integer { width, .. } if *width <= 32)
        || matches!(
            peeled.ty,
            TypeConstraint::Float { .. }
                | TypeConstraint::Enum { .. }
                | TypeConstraint::ManagedValue { .. }
        )
}

fn is_null_like(value: &SemanticExpression) -> bool {
    matches!(
        &value.kind,
        SemanticExpressionKind::Constant {
            value: ConstValue::Null,
            ..
        }
    ) || SemanticConstants::try_int64(value) == Some(0)
}

fn is_comparison_call(method: Option<&MethodKey>, display_name: &str) -> bool {
    let name = method.map(|m| m.name.as_ref()).unwrap_or(display_name);
    let simple = name.rsplit('.').next().unwrap_or(name);
    matches!(
        simple,
        "op_Equality"
            | "op_Inequality"
            | "op_GreaterThan"
            | "op_GreaterThanOrEqual"
            | "op_LessThan"
            | "op_LessThanOrEqual"
    )
}

fn is_narrow_integer(ty: &TypeConstraint) -> bool {
    matches!(&ty, TypeConstraint::Integer { width, .. } if *width <= 32)
        || matches!(
            ty,
            TypeConstraint::Float { .. }
                | TypeConstraint::Enum { .. }
                | TypeConstraint::ManagedValue { .. }
        )
}

fn can_retype_to(ty: &TypeConstraint) -> bool {
    is_reference(ty) && !ManagedArrayType::is_array(ty)
}

fn is_reference(ty: &TypeConstraint) -> bool {
    matches!(&ty, TypeConstraint::ManagedReference { ty: Some(key), .. } if !key.name.is_empty())
}

fn is_object(ty: &TypeKey) -> bool {
    ty.full_name() == "System.Object" || ty.full_name() == "object"
}

fn is_object_type(ty: &TypeConstraint) -> bool {
    matches!(&ty, TypeConstraint::ManagedReference { ty: Some(key), .. } if is_object(key))
}

/// 赋进来的值的类型；选择按两臂取上界。
fn value_type_of(
    value: &Arc<SemanticExpression>,
    lookup: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
) -> TypeConstraint {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &value.kind
    else {
        return value.ty.clone();
    };
    if !matches!(name.as_ref(), "ssa.select" | "cselect") || arguments.len() != 3 {
        return value.ty.clone();
    }
    let left = value_type_of(&Arc::new(arguments[1].clone()), lookup, context);
    let right = value_type_of(&Arc::new(arguments[2].clone()), lookup, context);
    if is_null_reference(&Arc::new(arguments[1].clone())) {
        return if matches!(right, TypeConstraint::ManagedReference { .. }) {
            right
        } else {
            value.ty.clone()
        };
    }
    if is_null_reference(&Arc::new(arguments[2].clone())) {
        return if matches!(left, TypeConstraint::ManagedReference { .. }) {
            left
        } else {
            value.ty.clone()
        };
    }
    let (
        TypeConstraint::ManagedReference {
            ty: Some(left_key), ..
        },
        TypeConstraint::ManagedReference {
            ty: Some(right_key),
            ..
        },
    ) = (&left, &right)
    else {
        return value.ty.clone();
    };
    if same_shape(&left, &right)
        || lookup
            .is_some_and(|l| l.is_assignable_to(right_key, left_key, Some(context)) == Some(true))
    {
        return left;
    }
    if lookup.is_some_and(|l| l.is_assignable_to(left_key, right_key, Some(context)) == Some(true))
    {
        return right;
    }
    if !ManagedArrayType::is_array_key(left_key)
        && !ManagedArrayType::is_array_key(right_key)
        && let Some(common) = lookup
            .and_then(|l| l.common_supertype(&[left_key.clone(), right_key.clone()], Some(context)))
    {
        return TypeConstraint::ManagedReference {
            ty: Some(common),
            evidence: value.evidence.clone(),
        };
    }
    TypeConstraint::ManagedReference {
        ty: Some(TypeKey::new(left_key.assembly.clone(), "System", "Object")),
        evidence: value.evidence.clone(),
    }
}

fn is_null_reference(expression: &Arc<SemanticExpression>) -> bool {
    matches!(
        &expression.kind,
        SemanticExpressionKind::Constant {
            value: ConstValue::Null,
            ..
        }
    ) || (matches!(expression.ty, TypeConstraint::ManagedReference { .. })
        && SemanticConstants::try_int64(expression) == Some(0))
}

fn mark(
    found: &mut IndexMap<i32, Option<TypeConstraint>>,
    rejected: &mut IndexSet<i32>,
    strong: &mut IndexSet<i32>,
    id: i32,
    ty: TypeConstraint,
    lookup: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
    definite: bool,
) {
    if rejected.contains(&id) {
        return;
    }
    if !can_retype_to(&ty) {
        if definite && ManagedArrayType::is_array(&ty) {
            rejected.insert(id);
        }
        return;
    }
    let Some(existing) = found.get(&id).cloned() else {
        found.insert(id, Some(ty));
        if definite {
            strong.insert(id);
        }
        return;
    };
    let Some(existing_ty) = existing else {
        return;
    };
    if same_shape(&existing_ty, &ty) {
        if definite {
            strong.insert(id);
        }
        return;
    }
    // 共享泛型擦除成 System.Object 的局部被具体形参使用时证明为该约束类型。
    if !definite
        && strong.contains(&id)
        && let TypeConstraint::ManagedReference {
            ty: Some(only_object),
            ..
        } = &existing_ty
        && is_object(only_object)
        && let TypeConstraint::ManagedReference {
            ty: Some(required), ..
        } = &ty
        && !is_object(required)
    {
        found.insert(id, Some(ty));
        return;
    }
    // 使用点上界不放宽已定的派生定义。
    if !definite
        && strong.contains(&id)
        && let TypeConstraint::ManagedReference {
            ty: Some(defined), ..
        } = &existing_ty
        && !is_object(defined)
        && let TypeConstraint::ManagedReference {
            ty: Some(bound), ..
        } = &ty
        && (is_object(bound)
            || lookup
                .is_some_and(|l| l.is_assignable_to(defined, bound, Some(context)) == Some(true)))
    {
        return;
    }
    // 先碰到上界、后到更派生定义时取定义。
    if definite
        && !strong.contains(&id)
        && let TypeConstraint::ManagedReference {
            ty: Some(assigned), ..
        } = &ty
        && !is_object(assigned)
        && let TypeConstraint::ManagedReference {
            ty: Some(upper), ..
        } = &existing_ty
        && (is_object(upper)
            || lookup
                .is_some_and(|l| l.is_assignable_to(assigned, upper, Some(context)) == Some(true)))
    {
        found.insert(id, Some(ty));
        strong.insert(id);
        return;
    }
    let merged = if !definite && !strong.contains(&id) {
        merge_use_bounds(&existing_ty, &ty, lookup, context)
    } else {
        merge_types(&existing_ty, &ty, lookup, context)
    };
    match merged {
        None => {
            if !definite || !strong.contains(&id) {
                if definite {
                    found.insert(id, Some(ty));
                    strong.insert(id);
                }
            } else {
                rejected.insert(id);
                found.insert(id, None);
            }
        }
        Some(merged_ty) => {
            found.insert(id, Some(merged_ty));
            if definite {
                strong.insert(id);
            }
        }
    }
}

fn merge_use_bounds(
    existing: &TypeConstraint,
    ty: &TypeConstraint,
    lookup: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
) -> Option<TypeConstraint> {
    if same_shape(existing, ty) {
        return Some(existing.clone());
    }
    let (
        TypeConstraint::ManagedReference { ty: Some(left), .. },
        TypeConstraint::ManagedReference {
            ty: Some(right), ..
        },
    ) = (existing, ty)
    else {
        return None;
    };
    if is_object(left) {
        return Some(ty.clone());
    }
    if is_object(right) {
        return Some(existing.clone());
    }
    if lookup.is_some_and(|l| l.is_assignable_to(left, right, Some(context)) == Some(true)) {
        return Some(existing.clone());
    }
    if lookup.is_some_and(|l| l.is_assignable_to(right, left, Some(context)) == Some(true)) {
        return Some(ty.clone());
    }
    None
}

/// 定义类型的最小上界（协变并）：System.Object 是顶元。
fn merge_types(
    existing: &TypeConstraint,
    ty: &TypeConstraint,
    lookup: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
) -> Option<TypeConstraint> {
    if same_shape(existing, ty) {
        return Some(existing.clone());
    }
    let (
        TypeConstraint::ManagedReference { ty: Some(left), .. },
        TypeConstraint::ManagedReference {
            ty: Some(right), ..
        },
    ) = (existing, ty)
    else {
        return None;
    };
    if is_object(left) {
        return Some(existing.clone());
    }
    if is_object(right) {
        return Some(ty.clone());
    }
    if lookup.is_some_and(|l| l.is_assignable_to(right, left, Some(context)) == Some(true)) {
        return Some(existing.clone());
    }
    if lookup.is_some_and(|l| l.is_assignable_to(left, right, Some(context)) == Some(true)) {
        return Some(ty.clone());
    }
    None
}

fn propagate_forward(
    found: &mut IndexMap<i32, Option<TypeConstraint>>,
    strong: &mut IndexSet<i32>,
    rejected: &mut IndexSet<i32>,
    source: i32,
    destination: i32,
    lookup: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
) -> bool {
    let Some(Some(ty)) = found.get(&source).cloned() else {
        return false;
    };
    if !found.contains_key(&destination) {
        found.insert(destination, Some(ty));
        if strong.contains(&source) {
            strong.insert(destination);
        }
        return true;
    }
    let existing = found.get(&destination).cloned().flatten();
    let Some(existing_ty) = existing else {
        return false;
    };
    if same_shape(&existing_ty, &ty) {
        return false;
    }
    let Some(merged) = merge_types(&existing_ty, &ty, lookup, context) else {
        if strong.contains(&source) && strong.contains(&destination) {
            rejected.insert(destination);
            found.insert(destination, None);
            return true;
        }
        return false;
    };
    if same_shape(&existing_ty, &merged) {
        return false;
    }
    found.insert(destination, Some(merged));
    if strong.contains(&source) {
        strong.insert(destination);
    }
    true
}

fn propagate_backward_untyped(
    found: &mut IndexMap<i32, Option<TypeConstraint>>,
    strong: &IndexSet<i32>,
    destination: i32,
    source: i32,
) -> bool {
    if found.contains_key(&source) || strong.contains(&source) {
        return false;
    }
    let Some(Some(dest_ty)) = found.get(&destination).cloned() else {
        return false;
    };
    if is_object_type(&dest_ty) {
        return false;
    }
    found.insert(source, Some(dest_ty));
    true
}

fn same_shape(a: &TypeConstraint, b: &TypeConstraint) -> bool {
    match (a, b) {
        (TypeConstraint::Unknown { .. }, TypeConstraint::Unknown { .. }) => true,
        (
            TypeConstraint::Integer {
                width: wa,
                signedness: sa,
                ..
            },
            TypeConstraint::Integer {
                width: wb,
                signedness: sb,
                ..
            },
        ) => wa == wb && sa == sb,
        (TypeConstraint::Float { width: wa, .. }, TypeConstraint::Float { width: wb, .. }) => {
            wa == wb
        }
        (
            TypeConstraint::ManagedReference { ty: ta, .. },
            TypeConstraint::ManagedReference { ty: tb, .. },
        ) => ta == tb,
        (
            TypeConstraint::ManagedValue { ty: ta, .. },
            TypeConstraint::ManagedValue { ty: tb, .. },
        ) => ta == tb,
        (
            TypeConstraint::NativePointer { pointee: pa, .. },
            TypeConstraint::NativePointer { pointee: pb, .. },
        ) => match (pa, pb) {
            (None, None) => true,
            (Some(x), Some(y)) => same_shape(x, y),
            _ => false,
        },
        (
            TypeConstraint::ManagedByRef { ty: ta, .. },
            TypeConstraint::ManagedByRef { ty: tb, .. },
        ) => ta == tb,
        (
            TypeConstraint::Enum {
                ty: ta,
                underlying: ua,
                ..
            },
            TypeConstraint::Enum {
                ty: tb,
                underlying: ub,
                ..
            },
        ) => ta == tb && same_shape(ua, ub),
        _ => false,
    }
}

/// 这次出现已经带着具体的托管引用类型时，不拿寄存器推断盖掉它。
fn carries_specific_reference(ty: &TypeConstraint) -> bool {
    let TypeConstraint::ManagedReference { ty: Some(key), .. } = ty else {
        return false;
    };
    !(key.namespace.as_ref() == "System"
        && key.name.as_ref() == "Object"
        && key.generic_arguments.is_empty())
        && !(key.assembly.is_empty()
            && key.namespace.is_empty()
            && key.generic_arguments.is_empty()
            && !key.name.contains('.'))
        && !(key.name.contains('`') && key.generic_arguments.is_empty())
}
