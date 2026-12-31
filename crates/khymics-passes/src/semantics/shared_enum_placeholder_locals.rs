//! Port of `Khymics.Decompiler/Semantics/SharedEnumPlaceholderLocals.cs`.

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::printed_generic_type_keys::PrintedGenericTypeKeys;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;
use super::shared_generic_placeholders::enum_underlying;

/// 按底层整数共享的枚举实参漏到了局部的定型上：按局部装进去的值、交出去的位置统一出闭合的枚举 E，
/// 一组里各处说的 E 都一样才换。
pub struct SharedEnumPlaceholderLocals;

struct PlaceholderForm {
    placeholder: TypeKey,
    nullable: Option<TypeKey>,
}

impl SharedEnumPlaceholderLocals {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        let Some(lookup) = lookup else {
            return method;
        };
        let context = method.method.declaring_type.clone();
        let mut placeholders: IndexMap<i32, PlaceholderForm> = IndexMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for node in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind
                        && !placeholders.contains_key(id)
                        && let Some(form) = placeholder_form(&node.ty)
                    {
                        placeholders.insert(*id, form);
                    }
                }
            }
        }
        if placeholders.is_empty() {
            return method;
        }
        let mut parent: IndexMap<i32, i32> = placeholders.keys().map(|id| (*id, *id)).collect();
        fn find(parent: &mut IndexMap<i32, i32>, mut id: i32) -> i32 {
            while parent[&id] != id {
                let next = parent[&parent[&id]];
                parent.insert(id, next);
                id = parent[&id];
            }
            id
        }
        let mut witnesses: IndexMap<i32, Vec<TypeKey>> = IndexMap::new();
        let witness =
            |id: i32, closed: Option<TypeKey>, witnesses: &mut IndexMap<i32, Vec<TypeKey>>| {
                if let Some(closed) = closed {
                    witnesses.entry(id).or_default().push(closed);
                }
            };

        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
                    && placeholders.contains_key(target_id)
                {
                    let target_nullable = placeholders[target_id].nullable.is_some();
                    if let Some(linked) = source_of(value, &placeholders)
                        && !target_nullable
                    {
                        let a = find(&mut parent, linked);
                        let b = find(&mut parent, *target_id);
                        parent.insert(a, b);
                    } else if let SemanticExpressionKind::Local { id: other, .. } = &value.kind
                        && placeholders.contains_key(other)
                    {
                        let a = find(&mut parent, *other);
                        let b = find(&mut parent, *target_id);
                        parent.insert(a, b);
                    } else {
                        let closed = stored_enum(value, target_id, &placeholders, lookup, &context);
                        witness(*target_id, closed, &mut witnesses);
                    }
                }
                for node in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Binary {
                        operator,
                        left,
                        right,
                    } = &node.kind
                        && matches!(operator.as_ref(), "|" | "&" | "^" | "==" | "!=")
                    {
                        if let Some(left_side) = source_of(left, &placeholders) {
                            witness(
                                left_side,
                                closed_enum(&right.ty, lookup, &context),
                                &mut witnesses,
                            );
                        }
                        if let Some(right_side) = source_of(right, &placeholders) {
                            witness(
                                right_side,
                                closed_enum(&left.ty, lookup, &context),
                                &mut witnesses,
                            );
                        }
                    }
                    let (arguments, parameters): (Vec<TypeConstraint>, Vec<TypeConstraint>) =
                        match &node.kind {
                            SemanticExpressionKind::Call {
                                arguments,
                                parameter_types,
                                ..
                            } => (
                                arguments.iter().map(|a| a.ty.clone()).collect(),
                                parameter_types.to_vec(),
                            ),
                            SemanticExpressionKind::NewObject {
                                arguments,
                                parameter_types,
                                ..
                            } => (
                                arguments.iter().map(|a| a.ty.clone()).collect(),
                                parameter_types.to_vec(),
                            ),
                            _ => (Vec::new(), Vec::new()),
                        };
                    if arguments.is_empty() || parameters.is_empty() {
                        continue;
                    }
                    // Arguments themselves (not just their types) for Source().
                    let arg_exprs: Vec<&SemanticExpression> = match &node.kind {
                        SemanticExpressionKind::Call { arguments, .. } => {
                            arguments.iter().collect()
                        }
                        SemanticExpressionKind::NewObject { arguments, .. } => {
                            arguments.iter().collect()
                        }
                        _ => continue,
                    };
                    for index in 0..arg_exprs.len().min(parameters.len()) {
                        if let Some(passed) =
                            source_of(&Arc::new(arg_exprs[index].clone()), &placeholders)
                        {
                            witness(
                                passed,
                                closed_enum(&parameters[index], lookup, &context),
                                &mut witnesses,
                            );
                        } else if let SemanticExpressionKind::Local { id: whole, .. } =
                            &arg_exprs[index].kind
                            && placeholders
                                .get(whole)
                                .is_some_and(|f| f.nullable.is_some())
                        {
                            let closed = nullable_argument(&parameters[index])
                                .and_then(|na| closed_enum(&na, lookup, &context));
                            witness(*whole, closed, &mut witnesses);
                        }
                    }
                }
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && !matches!(target.kind, SemanticExpressionKind::Local { .. })
                    && let Some(written) = source_of(value, &placeholders)
                {
                    witness(
                        written,
                        closed_enum(&target.ty, lookup, &context),
                        &mut witnesses,
                    );
                }
            }
        }

        let mut chosen: IndexMap<i32, TypeKey> = IndexMap::new();
        let mut groups: IndexMap<i32, Vec<i32>> = IndexMap::new();
        for id in placeholders.keys() {
            let root = find(&mut parent, *id);
            groups.entry(root).or_default().push(*id);
        }
        for (_, group) in &groups {
            let said: Vec<TypeKey> = group
                .iter()
                .flat_map(|id| witnesses.get(id).cloned().unwrap_or_default())
                .collect();
            if said.is_empty()
                || said
                    .iter()
                    .any(|other| !TypeKey::same_definition(other, &said[0]))
            {
                continue;
            }
            let distinct_placeholders: IndexSet<String> = group
                .iter()
                .map(|id| placeholders[id].placeholder.name.to_string())
                .collect();
            if distinct_placeholders.len() != 1 {
                continue;
            }
            if !same_underlying(
                &said[0],
                &placeholders[&group[0]].placeholder,
                lookup,
                &context,
            ) {
                continue;
            }
            for id in group {
                chosen.insert(*id, said[0].clone());
            }
        }
        if chosen.is_empty() {
            return method;
        }
        if crate::cached_env!("IL2CPP_TRACE_ENUMPLACEHOLDER") == Some("1") {
            for (id, closed) in &chosen {
                eprintln!(
                    "[enum-placeholder] {} 局部 {}: {} → {}",
                    method.method.declaring_type.full_name(),
                    id,
                    placeholders[id].placeholder.name,
                    closed.full_name()
                );
            }
        }

        let retyped = |id: i32,
                       original: &TypeConstraint,
                       placeholders: &IndexMap<i32, PlaceholderForm>,
                       chosen: &IndexMap<i32, TypeKey>|
         -> TypeConstraint {
            match &placeholders[&id].nullable {
                Some(nullable) => {
                    let mut closed_nullable = nullable.clone();
                    closed_nullable.generic_arguments = Arc::from(vec![chosen[&id].clone()]);
                    TypeConstraint::ManagedValue {
                        ty: closed_nullable,
                        evidence: original.evidence().clone(),
                    }
                }
                None => TypeConstraint::ManagedValue {
                    ty: chosen[&id].clone(),
                    evidence: original.evidence().clone(),
                },
            }
        };

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<khymics_core::ir::SemanticStatement> =
                block.statements.to_vec();
            let mut changed = false;
            for statement in statements.iter_mut() {
                // 构造：new Nullable<P>(e.value__) → new Nullable<E>(e)。
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
                    && chosen.contains_key(target_id)
                    && placeholders[target_id].nullable.is_some()
                    && let SemanticExpressionKind::NewObject { arguments, .. } = &value.kind
                    && arguments.len() == 1
                {
                    let closed_enum_key = chosen[target_id].clone();
                    let nullable_key = placeholders[target_id].nullable.clone().unwrap();
                    let mut closed_nullable = nullable_key.clone();
                    closed_nullable.generic_arguments = Arc::from(vec![closed_enum_key.clone()]);
                    if let SemanticStatementKind::Assign { value: v, .. } = &mut statement.kind {
                        let mut owned = SemanticExpression::clone(&**v);
                        if let SemanticExpressionKind::NewObject {
                            object_type,
                            arguments: args,
                            parameter_types,
                            ..
                        } = &mut owned.kind
                        {
                            let raw = args[0].clone();
                            if let Some(replacement) =
                                enum_value(&raw, &closed_enum_key, lookup, &context)
                            {
                                let mut new_args: Vec<SemanticExpression> = (**args).to_vec();
                                new_args[0] = replacement;
                                *args = Arc::from(new_args);
                            }
                            *object_type = closed_nullable.clone();
                            if !parameter_types.is_empty() {
                                *parameter_types = Arc::from(vec![TypeConstraint::ManagedValue {
                                    ty: closed_enum_key.clone(),
                                    evidence: owned.evidence.clone(),
                                }]);
                            }
                        }
                        owned.ty = TypeConstraint::ManagedValue {
                            ty: closed_nullable,
                            evidence: owned.evidence.clone(),
                        };
                        *v = Arc::new(owned);
                        changed = true;
                    }
                }
                // 赋给直接形式的局部的那次取值：结果同样是 E。
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local {
                        id: value_target, ..
                    } = &target.kind
                    && chosen.contains_key(value_target)
                    && placeholders[value_target].nullable.is_none()
                    && let SemanticExpressionKind::Call {
                        method: Some(value_key),
                        ..
                    } = &value.kind
                    && matches!(&value.ty, TypeConstraint::ManagedValue { ty: value_type, .. } if enum_underlying(value_type).is_some())
                    && matches!(value_key.name.as_ref(), "GetValueOrDefault" | "get_Value")
                {
                    let value_enum = chosen[value_target].clone();
                    let declaring =
                        PrintedGenericTypeKeys::normalize(value_key.declaring_type.clone());
                    if let SemanticStatementKind::Assign { value: v, .. } = &mut statement.kind {
                        let mut owned = SemanticExpression::clone(&**v);
                        if let SemanticExpressionKind::Call { method: m, .. } = &mut owned.kind {
                            if declaring.generic_arguments.len() == 1
                                && enum_underlying(&declaring.generic_arguments[0]).is_some()
                            {
                                let mut new_declaring = declaring.clone();
                                new_declaring.generic_arguments =
                                    Arc::from(vec![value_enum.clone()]);
                                if let Some(method_key) = m {
                                    method_key.declaring_type = new_declaring;
                                }
                            }
                        }
                        owned.ty = TypeConstraint::ManagedValue {
                            ty: value_enum,
                            evidence: owned.ty.evidence().clone(),
                        };
                        *v = Arc::new(owned);
                        changed = true;
                    }
                }
                let next = SemanticExpressionMap::map_statement(statement, &|expression: Arc<
                    SemanticExpression,
                >| {
                    rewrite_expr(expression, &placeholders, &chosen, &retyped)
                });
                if !std::ptr::eq(&next, statement) {
                    *statement = next;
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
        if rewritten.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }
}

fn rewrite_expr<F>(
    expression: Arc<SemanticExpression>,
    placeholders: &IndexMap<i32, PlaceholderForm>,
    chosen: &IndexMap<i32, TypeKey>,
    retyped: &F,
) -> Arc<SemanticExpression>
where
    F: Fn(
        i32,
        &TypeConstraint,
        &IndexMap<i32, PlaceholderForm>,
        &IndexMap<i32, TypeKey>,
    ) -> TypeConstraint,
{
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } if chosen.contains_key(id) => {
            Arc::new(SemanticExpression {
                kind: expression.kind.clone(),
                ty: retyped(*id, &expression.ty, placeholders, chosen),
                evidence: expression.evidence.clone(),
            })
        }
        SemanticExpressionKind::Call {
            method: Some(key),
            receiver: Some(receiver),
            ..
        } if matches!(&receiver.kind, SemanticExpressionKind::Local { id, .. } if chosen.contains_key(id))
            && matches!(
                key.name.as_ref(),
                "GetValueOrDefault" | "get_Value" | "get_HasValue"
            ) =>
        {
            let SemanticExpressionKind::Local { id, .. } = &receiver.kind else {
                unreachable!()
            };
            let Some(nullable) = placeholders[id].nullable.clone() else {
                return expression;
            };
            let closed = chosen[id].clone();
            let mut new_key = key.clone();
            let mut declaring = nullable.clone();
            declaring.generic_arguments = Arc::from(vec![closed.clone()]);
            new_key.declaring_type = declaring;
            let ty = if key.name.as_ref() == "get_HasValue" {
                expression.ty.clone()
            } else {
                TypeConstraint::ManagedValue {
                    ty: closed,
                    evidence: expression.evidence.clone(),
                }
            };
            let mut expr = (*expression).clone();
            if let SemanticExpressionKind::Call { method: m, .. } = &mut expr.kind {
                *m = Some(new_key);
            }
            expr.ty = ty;
            Arc::new(expr)
        }
        SemanticExpressionKind::Field {
            key: field_key,
            receiver: Some(receiver),
            is_static: false,
        } if matches!(field_key.name.as_ref(), "value" | "hasValue")
            && matches!(&receiver.kind, SemanticExpressionKind::Local { id, .. } if chosen.contains_key(id)) =>
        {
            let SemanticExpressionKind::Local { id, .. } = &receiver.kind else {
                unreachable!()
            };
            let Some(nullable) = placeholders[id].nullable.clone() else {
                return expression;
            };
            let closed = chosen[id].clone();
            let mut new_field_key = field_key.clone();
            let mut declaring = nullable.clone();
            declaring.generic_arguments = Arc::from(vec![closed.clone()]);
            new_field_key.declaring_type = declaring;
            let mut expr = (*expression).clone();
            if let SemanticExpressionKind::Field { key: k, .. } = &mut expr.kind {
                *k = new_field_key;
            }
            if field_key.name.as_ref() == "value" {
                expr.ty = TypeConstraint::ManagedValue {
                    ty: closed,
                    evidence: expression.evidence.clone(),
                };
            }
            Arc::new(expr)
        }
        _ => expression,
    }
}

/// 取出值：直接形式是 L 本身；可空形式是 `GetValueOrDefault()`/`get_Value()` 或 `value` 字段读。
fn source_of(
    expression: &SemanticExpression,
    placeholders: &IndexMap<i32, PlaceholderForm>,
) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. }
            if placeholders.get(id).is_some_and(|f| f.nullable.is_none()) =>
        {
            Some(*id)
        }
        SemanticExpressionKind::Call {
            receiver: Some(receiver),
            method: Some(key),
            arguments,
            ..
        } if matches!(key.name.as_ref(), "GetValueOrDefault" | "get_Value")
            && arguments.is_empty()
            && matches!(&receiver.kind, SemanticExpressionKind::Local { id, .. } if placeholders.get(id).is_some_and(|f| f.nullable.is_some())) =>
        {
            if let SemanticExpressionKind::Local { id, .. } = &receiver.kind {
                Some(*id)
            } else {
                None
            }
        }
        SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            is_static: false,
        } if key.name.as_ref() == "value"
            && matches!(&receiver.kind, SemanticExpressionKind::Local { id, .. } if placeholders.get(id).is_some_and(|f| f.nullable.is_some())) =>
        {
            if let SemanticExpressionKind::Local { id, .. } = &receiver.kind {
                Some(*id)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn placeholder_form(ty: &TypeConstraint) -> Option<PlaceholderForm> {
    let TypeConstraint::ManagedValue { ty: key, .. } = ty else {
        return None;
    };
    if enum_underlying(key).is_some() {
        return Some(PlaceholderForm {
            placeholder: key.clone(),
            nullable: None,
        });
    }
    let normalized = PrintedGenericTypeKeys::normalize(key.clone());
    if normalized.namespace.as_ref() == "System"
        && normalized.name.as_ref().starts_with("Nullable")
        && normalized.generic_arguments.len() == 1
        && enum_underlying(&normalized.generic_arguments[0]).is_some()
    {
        Some(PlaceholderForm {
            placeholder: normalized.generic_arguments[0].clone(),
            nullable: Some(normalized),
        })
    } else {
        None
    }
}

fn stored_enum(
    value: &SemanticExpression,
    target_id: &i32,
    placeholders: &IndexMap<i32, PlaceholderForm>,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> Option<TypeKey> {
    if placeholders[target_id].nullable.is_some() {
        match &value.kind {
            SemanticExpressionKind::NewObject { arguments, .. } if arguments.len() == 1 => {
                raw_enum(&arguments[0], lookup, context)
            }
            _ => nullable_argument(&value.ty).and_then(|arg| closed_enum(&arg, lookup, context)),
        }
    } else {
        raw_enum(value, lookup, context)
    }
}

fn raw_enum(
    value: &SemanticExpression,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> Option<TypeKey> {
    if let SemanticExpressionKind::Field {
        key,
        receiver: Some(receiver),
        is_static: false,
    } = &value.kind
        && key.name.as_ref() == "value__"
    {
        return closed_enum(&receiver.ty, lookup, context);
    }
    closed_enum(&value.ty, lookup, context)
}

fn enum_value(
    raw: &SemanticExpression,
    closed: &TypeKey,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> Option<SemanticExpression> {
    if let SemanticExpressionKind::Field {
        key,
        receiver: Some(receiver),
        is_static: false,
    } = &raw.kind
        && key.name.as_ref() == "value__"
        && let Some(owner) = closed_enum(&receiver.ty, lookup, context)
        && TypeKey::same_definition(&owner, closed)
    {
        return Some((**receiver).clone());
    }
    None
}

fn nullable_argument(ty: &TypeConstraint) -> Option<TypeConstraint> {
    let TypeConstraint::ManagedValue { ty: key, evidence } = ty else {
        return None;
    };
    let normalized = PrintedGenericTypeKeys::normalize(key.clone());
    if normalized.namespace.as_ref() == "System"
        && normalized.name.as_ref().starts_with("Nullable")
        && normalized.generic_arguments.len() == 1
    {
        Some(TypeConstraint::ManagedValue {
            ty: normalized.generic_arguments[0].clone(),
            evidence: evidence.clone(),
        })
    } else {
        None
    }
}

/// 这个类型是一个真的（不是占位的）枚举：metadata 里唯一的实例字段是 value__。
fn closed_enum(
    ty: &TypeConstraint,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> Option<TypeKey> {
    let key = match ty {
        TypeConstraint::ManagedValue { ty, .. } => ty.clone(),
        TypeConstraint::Enum { ty, .. } => ty.clone(),
        _ => return None,
    };
    if enum_underlying(&key).is_some() {
        return None;
    }
    let fields = lookup.value_type_instance_fields(&key, Some(context))?;
    if fields.len() == 1 && fields[0].key.name.as_ref() == "value__" {
        Some(key)
    } else {
        None
    }
}

/// E 的底层整数（value__ 的类型）与占位说的同宽同号。
fn same_underlying(
    closed: &TypeKey,
    placeholder: &TypeKey,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> bool {
    let Some((width, signedness)) = enum_underlying(placeholder) else {
        return false;
    };
    let Some(fields) = lookup.value_type_instance_fields(closed, Some(context)) else {
        return false;
    };
    fields.len() == 1
        && matches!(&fields[0].ty, TypeConstraint::Integer { width: w, signedness: s, .. }
            if *w == width && (*s == signedness || *s == Signedness::Unknown))
}

#[allow(dead_code)]
fn _evidence_marker(_: &EvidenceSet) {}
