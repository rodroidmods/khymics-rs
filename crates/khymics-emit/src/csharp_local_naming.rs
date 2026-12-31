//! Port of `Khymics.Decompiler/Emit/CSharpLocalNaming.cs`.
//!
//! NOTE(NestedLambdaBodies): the C# port reads lambda bodies from
//! `SemanticExpression.Lambda.StructuredBody`. The Rust core IR now carries
//! that carrier (`Lambda.structured_body`, filled by the structurer), so
//! `collect_lambda_bodies` below collects it exactly like the C#
//! `NestedLambdaBodies.Of` faces.

#![allow(dead_code)]

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;

use khymics_core::ir::{
    ByRefDirection, CallDispatch, ConstValue, ManagedArrayType, SemanticExpression,
    SemanticExpressionKind, SemanticExpressionWalk, SemanticStatementKind, Signedness,
    TypeConstraint,
};
use khymics_core::model::{FieldKey, MethodKey, TypeKey};
use khymics_passes::semantics::identity_copy_folding::is_placeholder_name;
use khymics_passes::semantics::semantic_constants::SemanticConstants;
use khymics_passes::semantics::semantic_substitution::SemanticSubstitution;
use khymics_passes::structuring::flow_equivalence::StructuralEquality;
use khymics_passes::structuring::structured_ast::StructuredStatement;
use khymics_passes::structuring::structured_expression_walk::StructuredExpressionWalk;

use super::csharp_names::CSharpNames;
use super::csharp_statement_emitter::CSharpStatementEmitter;
use super::csharp_type_renderer::CSharpTypeRenderer;
use super::parameter_default_lookup::IParameterNameLookup;

// ---------------------------------------------------------------------------
// The naming scope (C# static AsyncLocal fields)
// ---------------------------------------------------------------------------

struct NamingScope {
    counters: HashSet<i32>,
    elements: HashMap<i32, String>,
    extremes: HashMap<i32, (bool, Vec<Arc<SemanticExpression>>)>,
    /// Extracted type nouns that survived the scope restore in C# timing:
    /// assigned into the scope before `Walk`, read after the restore, so the
    /// map is shared through the scope (`Rc`) rather than owned by it.
    type_nouns: Rc<RefCell<HashMap<i32, String>>>,
    shared_items: HashSet<i32>,
}

thread_local! {
    static SCOPE: RefCell<Option<NamingScope>> = const { RefCell::new(None) };
}

fn scope_counters_contains(id: i32) -> bool {
    SCOPE.with(|scope| {
        scope
            .borrow()
            .as_ref()
            .is_some_and(|s| s.counters.contains(&id))
    })
}

fn scope_element_get(id: i32) -> Option<String> {
    SCOPE.with(|scope| {
        scope
            .borrow()
            .as_ref()
            .and_then(|s| s.elements.get(&id).cloned())
    })
}

fn scope_element_try_add(id: i32, name: String) {
    SCOPE.with(|scope| {
        if let Some(s) = scope.borrow_mut().as_mut() {
            s.elements.entry(id).or_insert(name);
        }
    });
}

fn scope_element_remove(id: i32) {
    SCOPE.with(|scope| {
        if let Some(s) = scope.borrow_mut().as_mut() {
            s.elements.remove(&id);
        }
    });
}

fn scope_extreme_contains(id: i32) -> bool {
    SCOPE.with(|scope| {
        scope
            .borrow()
            .as_ref()
            .is_some_and(|s| s.extremes.contains_key(&id))
    })
}

fn scope_type_noun_try_add(id: i32, noun: String) {
    SCOPE.with(|scope| {
        if let Some(s) = scope.borrow().as_ref() {
            s.type_nouns.borrow_mut().entry(id).or_insert(noun);
        }
    });
}

fn scope_shared_contains(id: i32) -> bool {
    SCOPE.with(|scope| {
        scope
            .borrow()
            .as_ref()
            .is_some_and(|s| s.shared_items.contains(&id))
    })
}

// ---------------------------------------------------------------------------
// Small expression accessors over the Rust IR
// ---------------------------------------------------------------------------

fn local_id(expr: &SemanticExpression) -> Option<i32> {
    match &expr.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

fn local_preferred(expr: &SemanticExpression) -> Option<&str> {
    match &expr.kind {
        SemanticExpressionKind::Local { preferred_name, .. } => {
            preferred_name.as_deref().map(|s| s.as_ref())
        }
        _ => None,
    }
}

fn param_index_name(expr: &SemanticExpression) -> Option<(i32, &str)> {
    match &expr.kind {
        SemanticExpressionKind::Parameter { index, name, .. } => Some((*index, &**name)),
        _ => None,
    }
}

struct CallView<'a> {
    method: Option<&'a MethodKey>,
    display_name: &'a str,
    receiver: Option<&'a SemanticExpression>,
    arguments: &'a [SemanticExpression],
    parameter_types: &'a [TypeConstraint],
    dispatch: CallDispatch,
}

fn call_view(expr: &SemanticExpression) -> Option<CallView<'_>> {
    match &expr.kind {
        SemanticExpressionKind::Call {
            method,
            display_name,
            receiver,
            arguments,
            dispatch,
            parameter_types,
            ..
        } => Some(CallView {
            method: method.as_ref(),
            display_name,
            receiver: receiver.as_deref(),
            arguments,
            dispatch: *dispatch,
            parameter_types,
        }),
        _ => None,
    }
}

struct FieldView<'a> {
    name: &'a str,
    receiver: Option<&'a SemanticExpression>,
    key: &'a FieldKey,
}

fn field_view(expr: &SemanticExpression) -> Option<FieldView<'_>> {
    match &expr.kind {
        SemanticExpressionKind::Field { key, receiver, .. } => Some(FieldView {
            name: &key.name,
            receiver: receiver.as_deref(),
            key,
        }),
        _ => None,
    }
}

fn binary_view(
    expr: &SemanticExpression,
) -> Option<(&str, &SemanticExpression, &SemanticExpression)> {
    match &expr.kind {
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } => Some((operator, left, right)),
        _ => None,
    }
}

fn unary_view(expr: &SemanticExpression) -> Option<(&str, &SemanticExpression)> {
    match &expr.kind {
        SemanticExpressionKind::Unary { operator, operand } => Some((operator, operand)),
        _ => None,
    }
}

// NOTE: `lower_first` is assumed by call sites in `is_type_derived_name`;
// C# `CSharpLocalNaming` itself does not define `LowerFirst` — the
// `CSharpStatementEmitter` version (empty -> "value", else first char
// lowercased) is the consistent choice.
fn lower_first(name: &str) -> String {
    match name.chars().next() {
        None => "value".to_string(),
        Some(first) => {
            let mut result: String = first.to_lowercase().collect();
            result.push_str(&name[first.len_utf8()..]);
            result
        }
    }
}

fn last_word(name: &str) -> Option<String> {
    let chars: Vec<char> = name.chars().collect();
    if chars.is_empty() {
        return None;
    }
    let mut start = chars.len() - 1;
    while start > 0 && !chars[start].is_uppercase() {
        start -= 1;
    }
    if start > 0 && chars.len() - start >= 2 {
        let tail: String = chars[start..].iter().collect();
        Some(camel(&tail))
    } else {
        None
    }
}

fn is_byref_slot(call: &CallView<'_>, index: usize) -> bool {
    match call.parameter_types.get(index) {
        Some(TypeConstraint::ManagedByRef { direction, .. }) => {
            matches!(direction, ByRefDirection::Out | ByRefDirection::Ref)
        }
        _ => false,
    }
}

fn try_int64_expr(expr: &SemanticExpression) -> Option<i64> {
    SemanticConstants::try_int64(expr)
}

fn is_number(expr: &SemanticExpression, number: f64) -> bool {
    match &expr.kind {
        SemanticExpressionKind::Constant { value, .. } => match value {
            ConstValue::F32(v) => (*v as f64) == number,
            ConstValue::F64(v) => *v == number,
            _ => SemanticConstants::try_int64_value(value).is_some_and(|i| i as f64 == number),
        },
        _ => false,
    }
}

fn walk_all_expr(expr: &SemanticExpression) -> Vec<Arc<SemanticExpression>> {
    SemanticExpressionWalk::all(Some(&Arc::new(expr.clone())))
}

/// The `structured_body` of one expression when it is a lambda carrying
/// one (C# `.OfType<Lambda>().Select(StructuredBody).Where(not null)`).
fn lambda_structured_body(expr: &SemanticExpression) -> Option<StructuredStatement> {
    match &expr.kind {
        SemanticExpressionKind::Lambda {
            structured_body: Some(body),
            ..
        } => Some((**body).clone()),
        _ => None,
    }
}

/// C# `NestedLambdaBodies.Of(SemanticStatement)`: one walk over the
/// statement's expressions, collecting each lambda's structured body once.
fn collect_lambda_bodies(
    statement: &khymics_core::ir::SemanticStatement,
) -> Vec<StructuredStatement> {
    SemanticExpressionWalk::all_statement(statement)
        .iter()
        .filter_map(|expr| lambda_structured_body(expr))
        .collect()
}

// ---------------------------------------------------------------------------
// CSharpLocalNaming
// ---------------------------------------------------------------------------

pub struct CSharpLocalNaming;

impl CSharpLocalNaming {
    pub fn suggest(
        body: &StructuredStatement,
        local_types: &HashMap<i32, TypeConstraint>,
        names: Option<&dyn IParameterNameLookup>,
    ) -> HashMap<i32, String> {
        let mut result: HashMap<i32, String> = HashMap::new();
        collect_out_names_structured(body, &mut result, local_types, names);

        let mut loops = 0;
        let mut pending: HashMap<i32, TypeConstraint> = HashMap::new();

        // Restore the caller's scope after Walk, exactly like the C#
        // `try/finally` around the scope assignment.
        let saved = SCOPE.with(|scope| scope.borrow_mut().take());
        let deferred_nouns: Rc<RefCell<HashMap<i32, String>>> =
            Rc::new(RefCell::new(HashMap::new()));
        let current_extremes = extremes(body);
        SCOPE.with(|scope| {
            *scope.borrow_mut() = Some(NamingScope {
                counters: HashSet::new(),
                elements: HashMap::new(),
                extremes: current_extremes.clone(),
                type_nouns: deferred_nouns.clone(),
                shared_items: shared_items(body),
            });
        });
        walk(body, &mut result, &mut pending, local_types, &mut loops);
        for (id, extreme) in &current_extremes {
            if !result.contains_key(id) {
                let name = extreme_name(extreme.0, &extreme.1, &result);
                result.insert(*id, name);
            }
        }
        SCOPE.with(|scope| *scope.borrow_mut() = saved);

        for (id, name) in sink_names(body, names) {
            if pending.contains_key(&id) && !result.contains_key(&id) {
                result.insert(id, name);
            }
        }

        let candidates: HashMap<i32, TypeConstraint> = pending
            .iter()
            .filter(|(id, _)| !result.contains_key(id))
            .map(|(id, ty)| (*id, ty.clone()))
            .collect();
        for (id, name) in role_names(body, &candidates, &result) {
            result.insert(id, name);
        }

        for (id, ty) in &pending {
            if !result.contains_key(id) {
                let fallback = deferred_nouns
                    .borrow()
                    .get(id)
                    .cloned()
                    .or_else(|| from_type(ty, ty));
                if let Some(fallback) = fallback {
                    result.insert(*id, fallback);
                }
            }
        }

        for node in StructuredExpressionWalk::all(body) {
            let Some(call) = call_view(&node) else {
                continue;
            };
            for (index, arg) in call.arguments.iter().enumerate() {
                let Some(id) = local_id(arg) else {
                    continue;
                };
                if is_byref_slot(&call, index)
                    && !result.contains_key(&id)
                    && !has_user_name(local_preferred(arg))
                    && from_type(&type_of(arg, local_types), &arg.ty).is_some()
                {
                    let name = from_type(&type_of(arg, local_types), &arg.ty).unwrap();
                    result.insert(id, name);
                }
            }
        }

        for local in StructuredExpressionWalk::all(body) {
            let Some(id) = local_id(&local) else {
                continue;
            };
            if !result.contains_key(&id) {
                if let Some(register) = local_preferred(&local) {
                    if !has_user_name(Some(register)) && is_machine_register_name(register) {
                        let name = from_type(&type_of(&local, local_types), &local.ty)
                            .unwrap_or_else(|| "obj".to_string());
                        result.insert(id, name);
                    }
                }
            }
        }

        result
    }
}

// ---------------------------------------------------------------------------
// CollectOutNames
// ---------------------------------------------------------------------------

fn collect_out_names_structured(
    statement: &StructuredStatement,
    result: &mut HashMap<i32, String>,
    local_types: &HashMap<i32, TypeConstraint>,
    lookup: Option<&dyn IParameterNameLookup>,
) {
    match statement {
        StructuredStatement::Semantic { statement, .. } => {
            collect_out_names_semantic(statement, result, local_types, lookup);
            for nested in collect_lambda_bodies(statement) {
                collect_out_names_structured(&nested, result, local_types, lookup);
            }
        }
        StructuredStatement::Block { statements, .. } => {
            for child in statements.iter() {
                collect_out_names_structured(child, result, local_types, lookup);
            }
        }
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            ..
        } => {
            collect_out_names_expr_arc(condition, result, local_types, lookup);
            collect_out_names_structured(then, result, local_types, lookup);
            if let Some(otherwise) = otherwise.as_deref() {
                collect_out_names_structured(otherwise, result, local_types, lookup);
            }
        }
        StructuredStatement::While {
            condition, body, ..
        } => {
            collect_out_names_expr_arc(condition, result, local_types, lookup);
            collect_out_names_structured(body, result, local_types, lookup);
        }
        StructuredStatement::DoWhile {
            condition, body, ..
        } => {
            collect_out_names_expr_arc(condition, result, local_types, lookup);
            collect_out_names_structured(body, result, local_types, lookup);
        }
        StructuredStatement::For {
            initializer,
            extra_initializers,
            condition,
            iterator,
            extra_iterators,
            body,
            ..
        } => {
            collect_out_names_semantic(initializer, result, local_types, lookup);
            for extra in extra_initializers.iter() {
                collect_out_names_semantic(extra, result, local_types, lookup);
            }
            collect_out_names_expr_arc(condition, result, local_types, lookup);
            collect_out_names_semantic(iterator, result, local_types, lookup);
            for extra in extra_iterators.iter() {
                collect_out_names_semantic(extra, result, local_types, lookup);
            }
            collect_out_names_structured(body, result, local_types, lookup);
        }
        StructuredStatement::ForEach {
            collection, body, ..
        } => {
            collect_out_names_expr_arc(collection, result, local_types, lookup);
            collect_out_names_structured(body, result, local_types, lookup);
        }
        StructuredStatement::Using {
            initializer, body, ..
        } => {
            collect_out_names_expr_arc(initializer, result, local_types, lookup);
            collect_out_names_structured(body, result, local_types, lookup);
        }
        StructuredStatement::Switch {
            selector,
            cases,
            default,
            ..
        } => {
            collect_out_names_expr_arc(selector, result, local_types, lookup);
            for case in cases.iter() {
                match case {
                    StructuredStatement::SwitchCase { body, .. } => {
                        collect_out_names_structured(body, result, local_types, lookup);
                    }
                    other => collect_out_names_structured(other, result, local_types, lookup),
                }
            }
            match &**default {
                StructuredStatement::SwitchCase { body, .. } => {
                    collect_out_names_structured(body, result, local_types, lookup);
                }
                other => collect_out_names_structured(other, result, local_types, lookup),
            }
        }
        StructuredStatement::Try {
            body,
            handler,
            catches,
            finally,
            ..
        } => {
            collect_out_names_structured(body, result, local_types, lookup);
            collect_out_names_structured(handler, result, local_types, lookup);
            for catch in catches.iter() {
                if let Some(filter) = catch.filter.as_ref() {
                    collect_out_names_expr_arc(filter, result, local_types, lookup);
                }
                collect_out_names_structured(&catch.body, result, local_types, lookup);
            }
            if let Some(finally) = finally.as_deref() {
                collect_out_names_structured(finally, result, local_types, lookup);
            }
        }
        _ => {}
    }
}

fn collect_out_names_semantic(
    statement: &khymics_core::ir::SemanticStatement,
    result: &mut HashMap<i32, String>,
    local_types: &HashMap<i32, TypeConstraint>,
    lookup: Option<&dyn IParameterNameLookup>,
) {
    for expr in SemanticExpressionWalk::all_statement(statement) {
        collect_out_names_expr_inner(&expr, result, local_types, lookup);
    }
}

fn collect_out_names_expr_arc(
    expr: &Arc<SemanticExpression>,
    result: &mut HashMap<i32, String>,
    local_types: &HashMap<i32, TypeConstraint>,
    lookup: Option<&dyn IParameterNameLookup>,
) {
    for item in SemanticExpressionWalk::all(Some(expr)) {
        collect_out_names_expr_inner(&item, result, local_types, lookup);
    }
}

fn collect_out_names_expr_inner(
    item: &SemanticExpression,
    result: &mut HashMap<i32, String>,
    local_types: &HashMap<i32, TypeConstraint>,
    lookup: Option<&dyn IParameterNameLookup>,
) {
    let Some(lookup) = lookup else { return };
    let Some(call) = call_view(item) else { return };
    let Some(method) = call.method else { return };
    if call.arguments.is_empty() {
        return;
    }
    let Some(names) = lookup.try_get_names(method, call.arguments.len() as i32) else {
        return;
    };
    let mut count = call.arguments.len().min(names.len());
    if !call.parameter_types.is_empty() {
        count = count.min(call.parameter_types.len());
    }
    for index in 0..count {
        let arg = &call.arguments[index];
        let Some(id) = local_id(arg) else { continue };
        if !is_byref_slot(&call, index) || result.contains_key(&id) {
            continue;
        }
        // C#: `IsPlaceholderName(names[i]) || HasUserName(...) &&
        // !IsTypeDerivedName(...)` — `&&` binds tighter than `||`.
        let skip = is_placeholder_arg_name(Some(&names[index]))
            || (has_user_name(local_preferred(arg))
                && !is_type_derived_name(local_preferred(arg), &type_of(arg, local_types)));
        if skip {
            continue;
        }
        if let Some(name) = from_member(Some(&names[index])) {
            result.insert(id, name);
        }
    }
}

/// C#'s private `IsPlaceholderName` (distinct from
/// `IdentityCopyFolding.IsPlaceholderName` used by `HasUserName`): an
/// `argNNN` compiler parameter name.
fn is_placeholder_arg_name(name: Option<&str>) -> bool {
    match name {
        None => true,
        Some(name) => {
            if name.trim().is_empty() {
                return true;
            }
            let chars: Vec<char> = name.chars().collect();
            chars.len() >= 4
                && chars[..3] == ['a', 'r', 'g']
                && chars[3..].iter().all(|c| c.is_ascii_digit())
        }
    }
}

fn is_type_derived_name(preferred: Option<&str>, ty: &TypeConstraint) -> bool {
    let Some(preferred) = preferred else {
        return true;
    };
    if preferred.trim().is_empty() {
        return true;
    }
    if let Some(from_type_name) = from_type(ty, ty) {
        if from_type_name == preferred {
            return true;
        }
    }
    let raw_name: Option<&str> = match ty {
        TypeConstraint::ManagedValue { ty: key, .. } => Some(&key.name),
        TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(&key.name),
        _ => None,
    };
    if raw_name.is_none_or(|n| n.is_empty()) {
        return primitive_bcl_name(ty).is_some_and(|bcl| {
            let mut lowered = lower_first(bcl);
            if lowered == preferred {
                true
            } else {
                lowered.clear();
                false
            }
        });
    }
    preferred == lower_first(raw_name.unwrap())
}

fn primitive_bcl_name(ty: &TypeConstraint) -> Option<&'static str> {
    match ty {
        TypeConstraint::Float { width, .. } => match width {
            32 => Some("Single"),
            64 => Some("Double"),
            _ => None,
        },
        TypeConstraint::Integer {
            width,
            signedness,
            is_character,
            ..
        } => {
            if *is_character {
                return Some("Char");
            }
            Some(match (width, signedness) {
                (1, _) => "Boolean",
                (8, Signedness::Signed) => "SByte",
                (8, _) => "Byte",
                (16, Signedness::Unsigned) => "UInt16",
                (16, _) => "Int16",
                (32, Signedness::Unsigned) => "UInt32",
                (32, _) => "Int32",
                (64, Signedness::Unsigned) => "UInt64",
                (64, _) => "Int64",
                _ => return None,
            })
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Walk
// ---------------------------------------------------------------------------

const LOOP_NAMES: [&str; 6] = ["i", "j", "k", "l", "m", "n"];

fn walk(
    statement: &StructuredStatement,
    result: &mut HashMap<i32, String>,
    pending: &mut HashMap<i32, TypeConstraint>,
    local_types: &HashMap<i32, TypeConstraint>,
    loops: &mut i32,
) {
    match statement {
        StructuredStatement::Semantic { statement, .. } => {
            walk_semantic(statement, result, pending, local_types);
            for nested in collect_lambda_bodies(statement) {
                walk(&nested, result, pending, local_types, loops);
            }
        }
        StructuredStatement::Block { statements, .. } => {
            for child in statements.iter() {
                walk(child, result, pending, local_types, loops);
            }
        }
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            walk(then, result, pending, local_types, loops);
            if let Some(otherwise) = otherwise.as_deref() {
                walk(otherwise, result, pending, local_types, loops);
            }
        }
        StructuredStatement::While { body, .. } | StructuredStatement::DoWhile { body, .. } => {
            walk(body, result, pending, local_types, loops);
        }
        StructuredStatement::For {
            initializer, body, ..
        } => {
            if let SemanticStatementKind::Assign { target, .. } = &initializer.kind {
                if let Some(id) = local_id(target) {
                    if !result.contains_key(&id) {
                        let name = if *loops < LOOP_NAMES.len() as i32 {
                            LOOP_NAMES[*loops as usize].to_string()
                        } else {
                            format!("i{loops}")
                        };
                        result.insert(id, name);
                        SCOPE.with(|scope| {
                            if let Some(s) = scope.borrow_mut().as_mut() {
                                s.counters.insert(id);
                            }
                        });
                        *loops += 1;
                    }
                }
            }
            walk(body, result, pending, local_types, loops);
        }
        StructuredStatement::ForEach {
            item,
            collection,
            body,
            ..
        } => {
            if let Some(element_symbol) = item.as_deref() {
                if let Some(id) = local_id(element_symbol) {
                    let existing = result.get(&id).cloned();
                    if existing.is_none() || existing.as_deref().is_some_and(looks_like_register) {
                        let typed = element_name_local(element_symbol, local_types);
                        let choice = if !scope_shared_contains(id) {
                            plural_collection_element(collection, result).filter(|single| {
                                !CSharpNames::is_keyword(single) && !truncates(single, &typed)
                            })
                        } else {
                            None
                        };
                        result.insert(id, choice.unwrap_or(typed));
                    }
                }
            }
            walk(body, result, pending, local_types, loops);
        }
        StructuredStatement::Using {
            resource,
            initializer,
            body,
            ..
        } => {
            if let Some(id) = local_id(resource) {
                if !result.contains_key(&id) && !has_user_name(local_preferred(resource)) {
                    name_local(resource, initializer, result, pending, local_types);
                }
            }
            walk(body, result, pending, local_types, loops);
        }
        StructuredStatement::Switch { cases, default, .. } => {
            for case in cases.iter() {
                match case {
                    StructuredStatement::SwitchCase { body, .. } => {
                        walk(body, result, pending, local_types, loops)
                    }
                    other => walk(other, result, pending, local_types, loops),
                }
            }
            match &**default {
                StructuredStatement::SwitchCase { body, .. } => {
                    walk(body, result, pending, local_types, loops)
                }
                other => walk(other, result, pending, local_types, loops),
            }
        }
        StructuredStatement::Try {
            body,
            handler,
            exception,
            catches,
            finally,
            ..
        } => {
            if let Some(exception_local) = exception.as_deref() {
                if let Some(id) = local_id(exception_local) {
                    result
                        .entry(id)
                        .or_insert_with(|| catch_name(exception_local));
                }
            }
            walk(body, result, pending, local_types, loops);
            walk(handler, result, pending, local_types, loops);
            for catch in catches.iter() {
                if let Some(exception_local) = catch.exception.as_deref() {
                    if let Some(id) = local_id(exception_local) {
                        result
                            .entry(id)
                            .or_insert_with(|| catch_name(exception_local));
                    }
                }
                walk(&catch.body, result, pending, local_types, loops);
            }
            if let Some(finally) = finally.as_deref() {
                walk(finally, result, pending, local_types, loops);
            }
        }
        _ => {}
    }
}

fn walk_semantic(
    statement: &khymics_core::ir::SemanticStatement,
    result: &mut HashMap<i32, String>,
    pending: &mut HashMap<i32, TypeConstraint>,
    local_types: &HashMap<i32, TypeConstraint>,
) {
    let SemanticStatementKind::Assign { target, value } = &statement.kind else {
        return;
    };
    let Some(target_id) = local_id(target) else {
        return;
    };
    if !result.contains_key(&target_id) && !has_user_name(local_preferred(target)) {
        if scope_extreme_contains(target_id) {
            pending
                .entry(target_id)
                .or_insert_with(|| type_of(target, local_types));
        } else {
            name_local(target, value, result, pending, local_types);
            if let Some(given) = result.get(&target_id).cloned() {
                if element_of(value, result).as_ref() == Some(&given) {
                    scope_element_try_add(target_id, given);
                }
            }
        }
    } else if let Some(collected) = scope_element_get(target_id) {
        if element_of(value, result).as_ref() != Some(&collected) {
            scope_element_remove(target_id);
            result.remove(&target_id);
            pending
                .entry(target_id)
                .or_insert_with(|| type_of(target, local_types));
        }
    }
}

fn looks_like_register(name: &str) -> bool {
    let chars: Vec<char> = name.chars().collect();
    chars.len() >= 2
        && matches!(chars[0], 'x' | 'w' | 'v' | 's' | 'd' | 'q')
        && chars[1..].iter().all(|c| c.is_ascii_digit() || *c == '_')
}

fn is_register_like(name: &str) -> bool {
    if matches!(
        name,
        "num" | "flag" | "text" | "array" | "sp" | "fp" | "lr" | "wsp" | "nzcv"
    ) {
        return true;
    }
    let chars: Vec<char> = name.chars().collect();
    if chars.len() >= 2
        && matches!(chars[0], 'x' | 'w' | 'v')
        && chars[1..].iter().all(|c| c.is_ascii_digit())
    {
        return true;
    }
    let generated = name.trim_end_matches(|c: char| c.is_ascii_digit());
    matches!(generated, "num" | "flag" | "text")
}

fn is_machine_register_name(name: &str) -> bool {
    let chars: Vec<char> = name.chars().collect();
    chars.len() >= 2
        && matches!(chars[0], 'x' | 'w' | 'v' | 's' | 'd' | 'q')
        && chars[1..].iter().all(|c| c.is_ascii_digit())
}

fn has_user_name(preferred: Option<&str>) -> bool {
    let Some(name) = preferred else { return false };
    if name.trim().is_empty()
        || name.chars().count() < 3
        || is_register_like(name)
        || is_placeholder_name(Some(name))
    {
        return false;
    }
    name.chars().any(|c| c.is_alphabetic())
}

fn type_of(
    local: &SemanticExpression,
    local_types: &HashMap<i32, TypeConstraint>,
) -> TypeConstraint {
    match local_id(local).and_then(|id| local_types.get(&id)) {
        Some(ty) => ty.clone(),
        None => local.ty.clone(),
    }
}

fn catch_name(local: &SemanticExpression) -> String {
    match local_preferred(local) {
        Some(preferred) if !preferred.trim().is_empty() && !is_register_like(preferred) => {
            preferred.to_string()
        }
        _ => "e".to_string(),
    }
}

fn element_name_local(
    element: &SemanticExpression,
    local_types: &HashMap<i32, TypeConstraint>,
) -> String {
    let ty = type_of(element, local_types);
    let key: Option<&TypeKey> = match &ty {
        TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key),
        TypeConstraint::ManagedValue { ty: key, .. } => Some(key),
        TypeConstraint::Enum { ty: key, .. } => Some(key),
        _ => None,
    };
    let Some(key) = key else {
        return "item".to_string();
    };
    let name: &str = &key.name;
    if name.is_empty()
        || matches!(name, "Object" | "String" | "Int32" | "Single" | "Boolean")
        || name.contains('`')
        || name.contains('<')
    {
        return "item".to_string();
    }
    camel(name)
}

// ---------------------------------------------------------------------------
// TryName
// ---------------------------------------------------------------------------

fn name_local(
    target: &SemanticExpression,
    value: &SemanticExpression,
    result: &mut HashMap<i32, String>,
    pending: &mut HashMap<i32, TypeConstraint>,
    local_types: &HashMap<i32, TypeConstraint>,
) {
    let declared = type_of(target, local_types);
    match try_name(value, &declared, result, pending) {
        (true, Some(name)) => {
            if let Some(id) = local_id(target) {
                result.insert(id, name);
            }
        }
        (true, None) => {}
        (false, _) => {
            if let Some(id) = local_id(target) {
                pending.entry(id).or_insert_with(|| declared.clone());
                if let Some(noun_text) = type_only_noun(value, &declared) {
                    scope_type_noun_try_add(id, noun_text);
                }
            }
        }
    }
}

fn is_conversion_name(name: &str) -> bool {
    matches!(name, "op_Implicit" | "op_Explicit")
}

const CONVERSION_OPERATORS: [&str; 7] = [
    "cast",
    "int_convert",
    "uint_convert",
    "float_convert",
    "truncate",
    "zero_extend",
    "sign_extend",
];

fn try_name(
    value: &SemanticExpression,
    declared: &TypeConstraint,
    named: &HashMap<i32, String>,
    pending: &HashMap<i32, TypeConstraint>,
) -> (bool, Option<String>) {
    // Field
    if let Some(field) = field_view(value) {
        return (true, from_member(Some(field.name)));
    }
    if let Some(call) = call_view(value) {
        // MathQuantity
        if let Some(quantity) = math_quantity(value, named) {
            return (true, Some(quantity));
        }
        let Some(method) = call.method else {
            return due_default(value, declared, named, pending);
        };
        // get_Item collection element
        if method.name.as_ref() == "get_Item"
            && call.receiver.is_some()
            && call.arguments.len() == 1
        {
            if let Some(single) = element_name_collection(call.receiver.unwrap(), named) {
                return (true, Some(single));
            }
        }
        // Property getter (C#: the arm has no argument-count condition;
        // `Property` itself only checks the `get_`/`set_` shape)
        if let Some(prop) = property(&method.name) {
            return (true, from_member(Some(prop)));
        }
        // Conversion peel (single argument)
        if call.arguments.len() == 1
            && (is_conversion_name(&method.name) || is_conversion_name(call.display_name))
        {
            return try_name(&call.arguments[0], declared, named, pending);
        }
        // Noun from a zero-arity generic method name
        if CSharpNames::open_generic_arity_method(method) == 0 {
            if let Some(noun_text) = noun(&method.name) {
                if !names_its_type(&noun_text, &value.ty, declared) {
                    return (true, Some(noun_text));
                }
            }
        }
    }
    // ArrayElement collection element
    if let SemanticExpressionKind::ArrayElement { array, .. } = &value.kind {
        if let Some(single) = element_name_collection(array, named) {
            return (true, Some(single));
        }
    }
    // Unary conversion operators
    if let Some((operator, operand)) = unary_view(value) {
        if CONVERSION_OPERATORS.contains(&operator) {
            return try_name(operand, declared, named, pending);
        }
    }
    // NewObject
    if matches!(value.kind, SemanticExpressionKind::NewObject { .. }) {
        return (true, from_type(&value.ty, declared));
    }
    // Local
    match &value.kind {
        SemanticExpressionKind::Local { id, .. } => {
            if scope_counters_contains(*id) {
                return (false, None);
            }
            let name = named.get(id).cloned();
            return (name.is_some() || !pending.contains_key(id), name);
        }
        SemanticExpressionKind::Parameter { index, name, .. } => {
            if *index >= 0 {
                return (true, from_member(Some(&**name)));
            }
        }
        SemanticExpressionKind::Unknown { .. } => return (true, None),
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if SemanticSubstitution::is_select(name) && arguments.len() == 3 => {
            if matches!(arguments[1].kind, SemanticExpressionKind::Constant { .. }) {
                return try_name(&arguments[2], declared, named, pending);
            }
            if matches!(arguments[2].kind, SemanticExpressionKind::Constant { .. }) {
                return try_name(&arguments[1], declared, named, pending);
            }
        }
        _ => {}
    }
    // Bounded (Math.Max/Min/Clamp with a constant bound)
    if call_view(value).is_some() {
        if let Some(bounded) = bounded(value) {
            if let Some(operand) = operand_name(bounded, named) {
                let lw = last_word(&operand);
                return (lw.is_some(), lw);
            }
            return try_name(bounded, declared, named, pending);
        }
    }
    // SumOfSquares
    if matches!(value.kind, SemanticExpressionKind::Binary { .. }) {
        if let Some(differences) = sum_of_squares(value, named) {
            return (true, Some(squared_length(differences).to_string()));
        }
    }
    // DerivedName
    if let Some(derived) = derived_name(value, named) {
        return (true, Some(derived));
    }
    (false, None)
}

/// The trailing `default:` arm of C#'s `TryName` switch runs the bounded /
/// sum-of-squares / derived-name analysis even when the call has no method;
/// kept as a tiny indirection so the call-shaped arms above stay readable.
fn due_default(
    value: &SemanticExpression,
    declared: &TypeConstraint,
    named: &HashMap<i32, String>,
    pending: &HashMap<i32, TypeConstraint>,
) -> (bool, Option<String>) {
    let _ = declared;
    if let Some(bounded) = bounded(value) {
        if let Some(operand) = operand_name(bounded, named) {
            let lw = last_word(&operand);
            return (lw.is_some(), lw);
        }
        return try_name(bounded, declared, named, pending);
    }
    if let Some(derived) = derived_name(value, named) {
        return (true, Some(derived));
    }
    (false, None)
}

fn bounded(expr: &SemanticExpression) -> Option<&SemanticExpression> {
    let call = call_view(expr)?;
    let method = call.method?;
    let declaring = &method.declaring_type;
    let is_math = (declaring.namespace.as_ref() == "UnityEngine"
        && declaring.name.as_ref() == "Mathf")
        || (declaring.namespace.as_ref() == "System"
            && matches!(declaring.name.as_ref(), "Math" | "MathF"));
    if !is_math {
        return None;
    }
    match method.name.as_ref() {
        "Max" | "Min" if call.arguments.len() == 2 => {
            let left = &call.arguments[0];
            let right = &call.arguments[1];
            let left_const = matches!(left.kind, SemanticExpressionKind::Constant { .. });
            let right_const = matches!(right.kind, SemanticExpressionKind::Constant { .. });
            if left_const || right_const {
                Some(if left_const { right } else { left })
            } else {
                None
            }
        }
        "Clamp" if call.arguments.len() == 3 => Some(&call.arguments[0]),
        _ => None,
    }
}

fn noun(method: &str) -> Option<String> {
    const VERBS: [&str; 8] = [
        "Get",
        "Find",
        "Create",
        "Load",
        "Read",
        "Calculate",
        "Calc",
        "Compute",
    ];
    for verb in VERBS {
        if method.len() > verb.len() && method.starts_with(verb) {
            let rest = &method[verb.len()..];
            if rest.chars().next().is_some_and(|c| c.is_uppercase()) {
                return from_member(Some(rest));
            }
        }
    }
    None
}

fn names_its_type(noun_text: &str, ty: &TypeConstraint, declared: &TypeConstraint) -> bool {
    let rendered_source = match ty {
        TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. } => declared,
        other => other,
    };
    let rendered = CSharpTypeRenderer::render_name(rendered_source);
    if noun_text.eq_ignore_ascii_case(&tail(&rendered)) {
        return true;
    }
    if let Some(clr) = clr_name(&rendered) {
        return noun_text.eq_ignore_ascii_case(clr);
    }
    false
}

fn clr_name(rendered: &str) -> Option<&'static str> {
    Some(match rendered {
        "bool" => "Boolean",
        "short" => "Int16",
        "ushort" => "UInt16",
        "int" => "Int32",
        "uint" => "UInt32",
        "long" => "Int64",
        "ulong" => "UInt64",
        "float" => "Single",
        _ => return None,
    })
}

fn type_only_noun(value: &SemanticExpression, declared: &TypeConstraint) -> Option<String> {
    let mut expr = value;
    loop {
        if let Some((operator, operand)) = unary_view(expr) {
            if CONVERSION_OPERATORS.contains(&operator) {
                expr = operand;
                continue;
            }
        }
        break;
    }
    let call = call_view(expr)?;
    let method = call.method?;
    if CSharpNames::open_generic_arity_method(method) != 0 {
        return None;
    }
    let noun_text = noun(&method.name)?;
    if names_its_type(&noun_text, &expr.ty, declared) {
        Some(noun_text)
    } else {
        None
    }
}

fn property(name: &str) -> Option<&str> {
    if name.len() > 4 && name.starts_with("get_") {
        Some(&name[4..])
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// MathQuantity
// ---------------------------------------------------------------------------

fn math_quantity(call: &SemanticExpression, named: &HashMap<i32, String>) -> Option<String> {
    let view = call_view(call)?;
    let method = view.method?;
    let declaring = &method.declaring_type;
    if !matches!(declaring.namespace.as_ref(), "UnityEngine" | "System") {
        return None;
    }
    let owner = declaring.name.as_ref();
    if !matches!(
        owner,
        "Mathf" | "Math" | "MathF" | "Vector2" | "Vector3" | "Vector4" | "Quaternion"
    ) {
        return None;
    }
    match method.name.as_ref() {
        "Sin" => Some("sin".to_string()),
        "Cos" => Some("cos".to_string()),
        "Tan" => Some("tan".to_string()),
        "Asin" | "Acos" | "Atan" | "Atan2" | "Angle" | "SignedAngle" | "DeltaAngle" => {
            Some("angle".to_string())
        }
        "Distance" => Some("distance".to_string()),
        "Dot" => {
            let differences = sum_of_squares(call, named);
            Some(match differences {
                Some(d) => squared_length(d).to_string(),
                None => "dot".to_string(),
            })
        }
        "Cross" => Some("cross".to_string()),
        "Clamp01" | "InverseLerp" => Some("t".to_string()),
        "PerlinNoise" => Some("noise".to_string()),
        "Normalize" | "get_normalized" => Some("direction".to_string()),
        "Sqrt" if view.arguments.len() == 1 => {
            let differences = sum_of_squares(&view.arguments[0], named)?;
            Some(if differences {
                "distance".to_string()
            } else {
                "length".to_string()
            })
        }
        "Euler" | "AngleAxis" | "LookRotation" | "FromToRotation" | "RotateTowards" | "Inverse"
        | "Slerp" | "SlerpUnclamped" | "Lerp" | "LerpUnclamped"
            if owner == "Quaternion" =>
        {
            Some("rotation".to_string())
        }
        "op_Multiply" if owner == "Quaternion" && view.arguments.len() == 2 => {
            let second = &view.arguments[1];
            let is_quaternion = matches!(&second.ty, TypeConstraint::ManagedValue { ty, .. } if ty.name.as_ref() == "Quaternion");
            if is_quaternion {
                Some("rotation".to_string())
            } else {
                axis(second)
            }
        }
        "op_Subtraction" if matches!(owner, "Vector2" | "Vector3") => Some("delta".to_string()),
        _ => None,
    }
}

fn squared_length(differences: bool) -> &'static str {
    if differences {
        "sqrDistance"
    } else {
        "sqrLength"
    }
}

fn sum_of_squares(expr: &SemanticExpression, named: &HashMap<i32, String>) -> Option<bool> {
    fn flatten<'a>(expr: &'a SemanticExpression, terms: &mut Vec<&'a SemanticExpression>) {
        match binary_view(expr) {
            Some((op, left, right)) if matches!(op, "+f" | "+") => {
                flatten(left, terms);
                flatten(right, terms);
            }
            _ => terms.push(expr),
        }
    }
    fn is_square_fn(term: &SemanticExpression) -> Option<&SemanticExpression> {
        let (op, left, right) = binary_view(term)?;
        if matches!(op, "*f" | "*") && StructuralEquality::equal_expression(left, right) {
            Some(left)
        } else {
            None
        }
    }
    if let Some(call) = call_view(expr)
        && call
            .method
            .is_some_and(|method| method.name.as_ref() == "Dot")
        && call.arguments.len() == 2
        && StructuralEquality::equal_expression(&call.arguments[0], &call.arguments[1])
    {
        return Some(is_difference(&call.arguments[0], named));
    }
    let mut terms: Vec<&SemanticExpression> = Vec::new();
    flatten(expr, &mut terms);
    if terms.len() < 2 {
        return None;
    }
    if !terms.iter().all(|t| is_square_fn(t).is_some()) {
        return None;
    }
    Some(
        terms
            .iter()
            .all(|t| is_difference(is_square_fn(t).unwrap(), named)),
    )
}

fn is_difference(expr: &SemanticExpression, named: &HashMap<i32, String>) -> bool {
    match binary_view(expr) {
        Some((op, _, _)) if matches!(op, "-f" | "-") => return true,
        _ => {}
    }
    if let Some(call) = call_view(expr) {
        if call
            .method
            .is_some_and(|m| m.name.as_ref() == "op_Subtraction")
        {
            return true;
        }
    }
    if let Some(id) = local_id(expr) {
        if let Some(name) = named.get(&id) {
            return matches!(name.as_str(), "dx" | "dy" | "dz" | "dw");
        }
    }
    false
}

fn axis(expr: &SemanticExpression) -> Option<String> {
    let call = call_view(expr)?;
    if call.receiver.is_some() {
        return None;
    }
    let method = call.method?;
    let declaring = &method.declaring_type;
    if !matches!(declaring.name.as_ref(), "Vector3" | "Vector2") {
        return None;
    }
    match method.name.as_ref() {
        "get_forward" => Some("forward".to_string()),
        "get_back" => Some("back".to_string()),
        "get_right" => Some("right".to_string()),
        "get_left" => Some("left".to_string()),
        "get_up" => Some("up".to_string()),
        "get_down" => Some("down".to_string()),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// DerivedName helpers
// ---------------------------------------------------------------------------

fn prefixed(prefix: &str, name: Option<String>) -> Option<String> {
    let name = name?;
    let mut chars = name.chars();
    let first = chars.next()?;
    let mut result = String::from(prefix);
    result.extend(first.to_uppercase());
    result.push_str(chars.as_str());
    Some(result)
}

fn is_constant_like(expr: &SemanticExpression) -> bool {
    matches!(expr.kind, SemanticExpressionKind::Constant { .. })
}

fn derived_name(value: &SemanticExpression, named: &HashMap<i32, String>) -> Option<String> {
    if let Some((op, left, right)) = binary_view(value) {
        match op {
            "*f" if is_number(left, 0.5) || is_number(right, 0.5) => {
                let operand = if is_number(right, 0.5) { left } else { right };
                return prefixed("half", operand_name(operand, named));
            }
            "/f" | "/" if is_number(right, 2.0) => {
                return prefixed("half", operand_name(left, named));
            }
            "/f" if is_number(left, 1.0) => {
                return prefixed("inv", operand_name(right, named));
            }
            "-f" if !is_clock(left) => {
                if let (Some(a), Some(b)) = (component(left), component(right)) {
                    if a == b {
                        return Some(format!("d{a}"));
                    }
                }
            }
            "-" if !(is_number(right, 1.0) && count_of(left).is_some()) => {
                if let (Some(a), Some(b)) = (component(left), component(right)) {
                    if a == b {
                        return Some(format!("d{a}"));
                    }
                }
            }
            "-f" if is_clock(left) => return Some("elapsed".to_string()),
            "-" if is_number(right, 1.0) && count_of(left).is_some() => {
                return Some("last".to_string());
            }
            "*f" | "*" | "/f" | "/" => {
                let operand = if is_constant_like(right) {
                    left
                } else if is_constant_like(left) {
                    right
                } else {
                    return None;
                };
                return prefixed("scaled", operand_name(operand, named));
            }
            "+f" | "+" | "-f" | "-" => {
                let operand = if is_constant_like(right) {
                    left
                } else if is_constant_like(left) {
                    right
                } else {
                    return None;
                };
                return prefixed("offset", operand_name(operand, named));
            }
            _ => {}
        }
    }
    if let Some((operator, operand)) = unary_view(value)
        && matches!(operator, "-" | "-f" | "neg")
    {
        return prefixed("neg", operand_name(operand, named));
    }
    if let Some(call) = call_view(value) {
        if let Some(method) = call.method {
            let easing = method.name.as_ref();
            if (easing.starts_with("EaseIn") || easing.starts_with("EaseOut"))
                && call.arguments.len() == 1
            {
                return Some("t".to_string());
            }
            let declaring = &method.declaring_type;
            let is_math = (declaring.namespace.as_ref() == "UnityEngine"
                && declaring.name.as_ref() == "Mathf")
                || (declaring.namespace.as_ref() == "System"
                    && matches!(declaring.name.as_ref(), "Math" | "MathF"));
            if is_math && easing == "Abs" && call.arguments.len() == 1 {
                return prefixed("abs", operand_name(&call.arguments[0], named));
            }
        }
    }
    if let Some(tested) = non_null(value) {
        return prefixed("has", operand_name(tested, named));
    }
    None
}

fn operand_name(expr: &SemanticExpression, named: &HashMap<i32, String>) -> Option<String> {
    let name: Option<String> = if let Some(field) = field_view(expr) {
        from_member(Some(field.name))
    } else if let Some(call) = call_view(expr) {
        match call.method {
            Some(method) if call.arguments.is_empty() => {
                property(&method.name).and_then(|prop| from_member(Some(prop)))
            }
            _ => None,
        }
    } else if let Some((index, pname)) = param_index_name(expr) {
        if index >= 0 {
            from_member(Some(pname))
        } else {
            None
        }
    } else if let Some(id) = local_id(expr) {
        if scope_counters_contains(id) {
            None
        } else {
            named.get(&id).cloned().or_else(|| {
                local_preferred(expr)
                    .filter(|p| has_user_name(Some(p)))
                    .map(|p| p.to_string())
            })
        }
    } else if let Some((operator, operand)) = unary_view(expr) {
        if CONVERSION_OPERATORS.contains(&operator) {
            return operand_name(operand, named);
        }
        None
    } else {
        None
    };
    name.filter(|n| !is_register_like(n))
}

fn component(expr: &SemanticExpression) -> Option<String> {
    if let Some(field) = field_view(expr) {
        if field.receiver.is_some() {
            return match field.name {
                "x" | "y" | "z" | "w" => Some(field.name.to_string()),
                _ => None,
            };
        }
        return None;
    }
    if let Some(call) = call_view(expr) {
        let method = call.method?;
        if call.receiver.is_some() && call.arguments.is_empty() {
            return match method.name.as_ref() {
                "get_x" => Some("x".to_string()),
                "get_y" => Some("y".to_string()),
                "get_z" => Some("z".to_string()),
                "get_w" => Some("w".to_string()),
                _ => None,
            };
        }
    }
    None
}

fn is_clock(expr: &SemanticExpression) -> bool {
    let Some(call) = call_view(expr) else {
        return false;
    };
    if call.receiver.is_some() {
        return false;
    }
    let Some(method) = call.method else {
        return false;
    };
    let declaring = &method.declaring_type;
    declaring.namespace.as_ref() == "UnityEngine"
        && declaring.name.as_ref() == "Time"
        && matches!(
            method.name.as_ref(),
            "get_time"
                | "get_realtimeSinceStartup"
                | "get_fixedTime"
                | "get_unscaledTime"
                | "get_timeSinceLevelLoad"
        )
}

fn count_of(expr: &SemanticExpression) -> Option<&SemanticExpression> {
    if let Some(field) = field_view(expr) {
        if field.name == "Length" {
            return field.receiver;
        }
        return None;
    }
    if let Some(call) = call_view(expr) {
        let method = call.method?;
        if call.arguments.is_empty() && matches!(method.name.as_ref(), "get_Count" | "get_Length") {
            return call.receiver;
        }
    }
    None
}

fn is_null_expr(expr: &SemanticExpression) -> bool {
    matches!(
        &expr.kind,
        SemanticExpressionKind::Constant {
            value: ConstValue::Null,
            ..
        }
    ) || try_int64_expr(expr) == Some(0)
}

fn non_null(value: &SemanticExpression) -> Option<&SemanticExpression> {
    if let Some((op, left, right)) = binary_view(value) {
        match op {
            "!=" => {
                if matches!(left.ty, TypeConstraint::ManagedReference { .. }) && is_null_expr(right)
                {
                    return Some(left);
                }
            }
            "&&" => {
                let tested = non_null(left)?;
                if let Some((inner_op, count, zero)) = binary_view(right) {
                    if inner_op == ">" && is_number(zero, 0.0) {
                        if let Some(counted) = count_of(count) {
                            if StructuralEquality::equal_expression(counted, tested) {
                                return Some(tested);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    if let Some(call) = call_view(value) {
        let method = call.method?;
        if method.name.as_ref() == "op_Inequality" && call.arguments.len() == 2 {
            let first = &call.arguments[0];
            if matches!(first.ty, TypeConstraint::ManagedReference { .. })
                && is_null_expr(&call.arguments[1])
            {
                return Some(first);
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Extremes
// ---------------------------------------------------------------------------

fn extremes(body: &StructuredStatement) -> HashMap<i32, (bool, Vec<Arc<SemanticExpression>>)> {
    let mut assignments: Vec<(i32, Arc<SemanticExpression>)> = Vec::new();
    for statement in structured_statements(body) {
        if let StructuredStatement::Semantic { statement, .. } = statement {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                if let Some(id) = local_id(target) {
                    if !has_user_name(local_preferred(target)) {
                        assignments.push((id, value.clone()));
                    }
                }
            }
        }
    }
    if !assignments.iter().any(|(_, v)| bound(v) != 0) {
        return HashMap::new();
    }
    let started: HashSet<i32> = assignments
        .iter()
        .filter(|(_, v)| bound(v) != 0)
        .map(|(id, _)| *id)
        .collect();
    let mut writes: HashMap<i32, Vec<Arc<SemanticExpression>>> = HashMap::new();
    for (id, value) in &assignments {
        if started.contains(id) {
            writes.entry(*id).or_default().push(value.clone());
        }
    }

    let comparisons: Vec<Arc<SemanticExpression>> = StructuredExpressionWalk::all(body)
        .into_iter()
        .filter(|node| {
            matches!(binary_view(node), Some((op, _, _)) if matches!(op, "<" | "<=" | ">" | ">="))
        })
        .collect();

    let mut result: HashMap<i32, (bool, Vec<Arc<SemanticExpression>>)> = HashMap::new();
    for (id, values) in &writes {
        let low_clamped = values.iter().any(|v| bound(v) > 0);
        let high_clamped = values.iter().any(|v| bound(v) < 0);
        if low_clamped == high_clamped {
            continue;
        }
        let low = low_clamped;
        let self_is = |e: &SemanticExpression| local_id(e) == Some(*id);
        let mut candidates: Vec<Arc<SemanticExpression>> = Vec::new();
        let mut failed = false;
        for value in values.iter().filter(|v| bound(v) == 0) {
            let reduced: Option<Arc<SemanticExpression>> = (|| {
                if let Some(call) = call_view(value) {
                    let method = call.method?;
                    let declaring = &method.declaring_type;
                    let is_math = (declaring.namespace.as_ref() == "UnityEngine"
                        && declaring.name.as_ref() == "Mathf")
                        || (declaring.namespace.as_ref() == "System"
                            && matches!(declaring.name.as_ref(), "Math" | "MathF"));
                    let wanted = if low { "Min" } else { "Max" };
                    if is_math && method.name.as_ref() == wanted && call.arguments.len() == 2 {
                        let first = &call.arguments[0];
                        let second = &call.arguments[1];
                        if self_is(first) {
                            return Some(Arc::new(second.clone()));
                        }
                        if self_is(second) {
                            return Some(Arc::new(first.clone()));
                        }
                    }
                }
                None
            })();
            let candidate = reduced.or_else(|| {
                let compared = comparisons.iter().any(|c| {
                    let (left, right) = match binary_view(c) {
                        Some((_, l, r)) => (l, r),
                        None => return false,
                    };
                    (self_is(left) && StructuralEquality::equal_expression(right, value))
                        || (self_is(right) && StructuralEquality::equal_expression(left, value))
                });
                if compared { Some(value.clone()) } else { None }
            });
            match candidate {
                Some(candidate) => candidates.push(candidate),
                None => {
                    candidates.clear();
                    failed = true;
                    break;
                }
            }
        }
        if !failed && !candidates.is_empty() {
            result.insert(*id, (low, candidates));
        }
    }
    result
}

fn bound(value: &SemanticExpression) -> i32 {
    let SemanticExpressionKind::Constant { value: raw, .. } = &value.kind else {
        return 0;
    };
    fn sign_f64(v: f64) -> i32 {
        if v > 0.0 {
            1
        } else if v < 0.0 {
            -1
        } else {
            0
        }
    }
    match raw {
        ConstValue::F32(f) if f.is_infinite() || f.abs() == f32::MAX => sign_f64(*f as f64),
        ConstValue::F64(d) if d.is_infinite() || d.abs() == f64::MAX => sign_f64(*d),
        _ => match SemanticConstants::try_int64_value(raw) {
            Some(i) if i == i32::MAX as i64 => 1,
            Some(i) if i == i32::MIN as i64 => -1,
            _ => 0,
        },
    }
}

fn extreme_name(
    low: bool,
    candidates: &[Arc<SemanticExpression>],
    named: &HashMap<i32, String>,
) -> String {
    let prefix = if low { "min" } else { "max" };
    let mut subjects: Vec<Option<String>> = Vec::new();
    for candidate in candidates {
        let subject = operand_name(candidate, named);
        if !subjects.contains(&subject) {
            subjects.push(subject);
        }
    }
    if subjects.len() == 1 {
        if let Some(subject) = &subjects[0] {
            if let Some(first) = subject.chars().next() {
                let mut name = String::from(prefix);
                name.extend(first.to_uppercase());
                name.push_str(&subject[first.len_utf8()..]);
                return name;
            }
        }
    }
    prefix.to_string()
}

// ---------------------------------------------------------------------------
// SinkNames
// ---------------------------------------------------------------------------

fn sink_names(
    body: &StructuredStatement,
    lookup: Option<&dyn IParameterNameLookup>,
) -> Vec<(i32, String)> {
    let local_functions = local_function_parameters(body);
    let mut results: Vec<(i32, String)> = Vec::new();

    for statement in structured_statements(body) {
        if let StructuredStatement::Semantic { statement, .. } = statement {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                if let (Some(field), Some(stored_id)) = (field_view(target), local_id(value)) {
                    if let Some(member) = from_member(Some(field.name)) {
                        results.push((stored_id, member));
                    }
                }
            }
        }
    }

    for node in StructuredExpressionWalk::all(body) {
        match &node.kind {
            SemanticExpressionKind::Call { .. } => {
                let call = call_view(&node).unwrap();
                let Some(method) = call.method else { continue };
                let name = &method.name;
                if name.starts_with("set_") && name.len() > 4 && call.arguments.len() == 1 {
                    if let Some(id) = local_id(&call.arguments[0]) {
                        if let Some(prop) = from_member(Some(&name[4..])) {
                            results.push((id, prop));
                        }
                        continue;
                    }
                }
                let declaring = &method.declaring_type;
                let is_math = (declaring.namespace.as_ref() == "UnityEngine"
                    && declaring.name.as_ref() == "Mathf")
                    || (declaring.namespace.as_ref() == "System"
                        && matches!(declaring.name.as_ref(), "Math" | "MathF"));
                if is_math
                    && matches!(name.as_ref(), "Sin" | "Cos" | "Tan")
                    && call.arguments.len() == 1
                {
                    if let Some(id) = local_id(&call.arguments[0]) {
                        results.push((id, "angle".to_string()));
                        continue;
                    }
                }
                if lookup.is_some() && !call.arguments.is_empty() && !name.starts_with("op_") {
                    results.extend(argument_names_lookup(
                        lookup.unwrap(),
                        method,
                        call.arguments,
                    ));
                    continue;
                }
                if call.dispatch == CallDispatch::LocalFunction {
                    if let Some(params) = local_functions.get(call.display_name) {
                        results.extend(argument_names_strs(params, call.arguments));
                    }
                    continue;
                }
            }
            SemanticExpressionKind::NewObject {
                object_type,
                members,
                arguments,
                ..
            } => {
                if !members.is_empty() {
                    let count = members.len().min(arguments.len());
                    for index in 0..count {
                        let arg = &arguments[index];
                        if let Some(id) = local_id(arg) {
                            if let Some(member) = from_member(Some(&members[index].name)) {
                                results.push((id, member));
                            }
                        }
                    }
                    continue;
                }
                if let Some(lookup) = lookup {
                    if !arguments.is_empty() {
                        let ctor = MethodKey::new(object_type.clone(), ".ctor");
                        results.extend(argument_names_lookup(lookup, &ctor, arguments));
                    }
                }
            }
            _ => {}
        }
    }
    results
}

fn argument_names_lookup(
    lookup: &dyn IParameterNameLookup,
    method: &MethodKey,
    arguments: &[SemanticExpression],
) -> Vec<(i32, String)> {
    match lookup.try_get_names(method, arguments.len() as i32) {
        Some(names) => argument_names_strs(&names, arguments),
        None => Vec::new(),
    }
}

fn argument_names_strs(names: &[String], arguments: &[SemanticExpression]) -> Vec<(i32, String)> {
    let positional = positional_series(names);
    let mut results = Vec::new();
    for index in 0..names.len().min(arguments.len()) {
        let arg = &arguments[index];
        let Some(id) = local_id(arg) else { continue };
        let param_name = &names[index];
        if positional.contains(param_name) {
            continue;
        }
        if !is_descriptive_parameter_name(Some(param_name)) {
            continue;
        }
        if let Some(name) = from_member(Some(param_name)) {
            results.push((id, name));
        }
    }
    results
}

fn is_descriptive_parameter_name(name: Option<&str>) -> bool {
    let Some(name) = name else { return false };
    if is_placeholder_arg_name(Some(name)) {
        return false;
    }
    if matches!(name, "value" | "obj" | "o" | "arg" | "args" | "lhs" | "rhs") {
        return false;
    }
    name.chars().count() >= 2 || matches!(name, "x" | "y" | "z" | "w" | "t")
}

fn positional_series(names: &[String]) -> HashSet<String> {
    let mut groups: HashMap<String, Vec<String>> = HashMap::new();
    for name in names {
        let stem = name.trim_end_matches(|c: char| c.is_ascii_digit());
        let last_is_digit = name.chars().last().is_some_and(|c| c.is_ascii_digit());
        if last_is_digit && !stem.is_empty() && stem != name {
            groups
                .entry(stem.to_string())
                .or_default()
                .push(name.clone());
        }
    }
    // C#: `name.Length > stem.Length` — a name that is all digits has an
    // empty stem and is already excluded above.
    let mut result = HashSet::new();
    for group in groups.values() {
        if group.len() >= 2 {
            for name in group {
                result.insert(name.clone());
            }
        }
    }
    result
}

fn local_function_parameters(body: &StructuredStatement) -> HashMap<String, Vec<String>> {
    let mut map: HashMap<String, Vec<String>> = HashMap::new();
    for statement in structured_statements(body) {
        if let StructuredStatement::Semantic { statement, .. } = statement {
            if let SemanticStatementKind::Expression { value } = &statement.kind {
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &value.kind
                {
                    let prefix = CSharpStatementEmitter::LOCAL_FUNCTION_PREFIX;
                    if name.starts_with(prefix) && arguments.len() == 1 {
                        if let SemanticExpressionKind::Lambda { parameters, .. } =
                            &arguments[0].kind
                        {
                            let params: Vec<String> = parameters
                                .iter()
                                .map(|p| {
                                    param_index_name(p)
                                        .map(|(_, n)| n.to_string())
                                        .unwrap_or_default()
                                })
                                .collect();
                            map.entry(name[prefix.len()..].to_string())
                                .or_insert(params);
                        }
                    }
                }
            }
        }
    }
    map
}

/// Pre-order statement enumeration mirroring C#'s `StructuredStatements`:
/// the statement itself, then children. `For` contributes only its body;
/// `Try` contributes body, catch bodies (or the synthesized handler) and the
/// effective finally.
fn structured_statements<'a>(statement: &'a StructuredStatement) -> Vec<&'a StructuredStatement> {
    fn children<'a>(statement: &'a StructuredStatement) -> Vec<&'a StructuredStatement> {
        match statement {
            StructuredStatement::Block { statements, .. } => statements.iter().collect(),
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                let mut v = vec![then.as_ref()];
                if let Some(otherwise) = otherwise.as_deref() {
                    v.push(otherwise);
                }
                v
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. }
            | StructuredStatement::ForEach { body, .. }
            | StructuredStatement::Using { body, .. } => vec![body.as_ref()],
            StructuredStatement::Switch { cases, default, .. } => {
                let mut v: Vec<&StructuredStatement> = Vec::new();
                for case in cases.iter() {
                    match case {
                        StructuredStatement::SwitchCase { body, .. } => v.push(body),
                        other => v.push(other),
                    }
                }
                match &**default {
                    StructuredStatement::SwitchCase { body, .. } => v.push(body),
                    other => v.push(other),
                }
                v
            }
            StructuredStatement::Try {
                body,
                handler,
                catches,
                finally,
                is_finally,
                ..
            } => {
                let mut v = vec![body.as_ref()];
                if !catches.is_empty() {
                    for catch in catches.iter() {
                        v.push(&catch.body);
                    }
                } else if !*is_finally {
                    v.push(handler.as_ref());
                }
                if let Some(finally) = finally.as_deref() {
                    v.push(finally);
                } else if *is_finally {
                    v.push(handler.as_ref());
                }
                v
            }
            _ => Vec::new(),
        }
    }

    let mut result = vec![statement];
    for child in children(statement) {
        result.extend(structured_statements(child));
    }
    result
}

// ---------------------------------------------------------------------------
// RoleNames
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, PartialEq)]
enum Role {
    Index,
    Bound,
    Return,
    Other,
}

type RoleWrites = HashMap<i32, Vec<(Option<Arc<SemanticExpression>>, bool)>>;

fn note(reads: &mut HashMap<i32, Vec<Role>>, id: i32, role: Role) {
    reads.entry(id).or_default().push(role);
}

fn wrote(
    writes: &mut RoleWrites,
    id: i32,
    value: Option<Arc<SemanticExpression>>,
    conditional: bool,
) {
    writes.entry(id).or_default().push((value, conditional));
}

fn role_names(
    body: &StructuredStatement,
    candidates: &HashMap<i32, TypeConstraint>,
    named: &HashMap<i32, String>,
) -> Vec<(i32, String)> {
    if candidates.is_empty() {
        return Vec::new();
    }
    let mut compared: HashSet<i32> = HashSet::new();
    let mut inequalities: Vec<(i32, i32)> = Vec::new();
    let mut reads: HashMap<i32, Vec<Role>> = HashMap::new();
    let mut writes: RoleWrites = HashMap::new();

    fn read_expr(
        expr: &SemanticExpression,
        role: Role,
        self_id: i32,
        reads: &mut HashMap<i32, Vec<Role>>,
        writes: &mut RoleWrites,
    ) {
        match &expr.kind {
            SemanticExpressionKind::Local { id, .. } => {
                if *id != self_id {
                    note(reads, *id, role);
                }
                return;
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if role == Role::Index && matches!(operator.as_ref(), "+" | "-") => {
                read_expr(left, Role::Index, self_id, reads, writes);
                read_expr(right, Role::Index, self_id, reads, writes);
                return;
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => {
                read_expr(array, Role::Other, self_id, reads, writes);
                read_expr(index, Role::Index, self_id, reads, writes);
                if let Some(second) = second.as_deref() {
                    read_expr(second, Role::Index, self_id, reads, writes);
                }
                return;
            }
            SemanticExpressionKind::Call {
                method,
                receiver,
                arguments,
                ..
            } => {
                let is_indexer = method
                    .as_ref()
                    .is_some_and(|m| matches!(m.name.as_ref(), "get_Item" | "set_Item"));
                if is_indexer {
                    if let Some(receiver) = receiver.as_deref() {
                        read_expr(receiver, Role::Other, self_id, reads, writes);
                    }
                    for (index, arg) in arguments.iter().enumerate() {
                        let arg_role = if index == 0 { Role::Index } else { Role::Other };
                        read_expr(arg, arg_role, self_id, reads, writes);
                    }
                    return;
                }
                let view = call_view(expr).unwrap();
                for (index, arg) in arguments.iter().enumerate() {
                    if let Some(id) = local_id(arg) {
                        if is_byref_slot(&view, index) {
                            wrote(writes, id, None, true);
                        }
                    }
                }
                // fall through to visiting children
            }
            SemanticExpressionKind::Lambda { .. } => {
                for captured in walk_all_expr(expr) {
                    if let Some(id) = local_id(&captured) {
                        note(reads, id, Role::Other);
                        wrote(writes, id, None, true);
                    }
                }
                return;
            }
            _ => {}
        }
        for child in SemanticExpressionWalk::children(expr) {
            let child_role = if role == Role::Index {
                Role::Other
            } else {
                role
            };
            read_expr(&child, child_role, self_id, reads, writes);
        }
    }

    fn read_statement(
        statement: &khymics_core::ir::SemanticStatement,
        conditional: bool,
        reads: &mut HashMap<i32, Vec<Role>>,
        writes: &mut RoleWrites,
    ) {
        if let SemanticStatementKind::Assign { target, value } = &statement.kind {
            if let Some(target_id) = local_id(target) {
                wrote(writes, target_id, Some(value.clone()), conditional);
                read_expr(value, Role::Other, target_id, reads, writes);
                return;
            }
        }
        if let SemanticStatementKind::Return {
            value: Some(returned),
        } = &statement.kind
        {
            if let Some(id) = local_id(returned) {
                note(reads, id, Role::Return);
                return;
            }
        }
        for root in SemanticExpressionWalk::roots(statement) {
            read_expr(&root, Role::Other, -1, reads, writes);
        }
    }

    fn read_condition(
        condition: &SemanticExpression,
        compared: &mut HashSet<i32>,
        inequalities: &mut Vec<(i32, i32)>,
        reads: &mut HashMap<i32, Vec<Role>>,
        writes: &mut RoleWrites,
    ) {
        if let Some((op, left, right)) = binary_view(condition) {
            if matches!(op, "<" | "<=" | ">" | ">=" | "!=") {
                for side in [left, right] {
                    if let Some(id) = local_id(side) {
                        compared.insert(id);
                        if op == "!=" {
                            // recorded below as the pair
                        }
                    }
                }
            }
            match op {
                "<" if local_id(left).is_some() && local_id(right).is_some() => {
                    let counter = local_id(left).unwrap();
                    let bound_id = local_id(right).unwrap();
                    read_expr(left, Role::Other, counter, reads, writes);
                    note(reads, bound_id, Role::Bound);
                    return;
                }
                ">" if local_id(left).is_some() && local_id(right).is_some() => {
                    let bound_id = local_id(left).unwrap();
                    let counter = local_id(right).unwrap();
                    note(reads, bound_id, Role::Bound);
                    read_expr(right, Role::Other, counter, reads, writes);
                    return;
                }
                "!=" if local_id(left).is_some() && local_id(right).is_some() => {
                    inequalities.push((local_id(left).unwrap(), local_id(right).unwrap()));
                    return;
                }
                _ => {}
            }
        }
        read_expr(condition, Role::Other, -1, reads, writes);
    }

    fn visit(
        statement: &StructuredStatement,
        conditional: bool,
        compared: &mut HashSet<i32>,
        inequalities: &mut Vec<(i32, i32)>,
        reads: &mut HashMap<i32, Vec<Role>>,
        writes: &mut RoleWrites,
    ) {
        match statement {
            StructuredStatement::Semantic { statement, .. } => {
                read_statement(statement, conditional, reads, writes);
            }
            StructuredStatement::Block { statements, .. } => {
                for child in statements.iter() {
                    visit(child, conditional, compared, inequalities, reads, writes);
                }
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                read_expr(condition, Role::Other, -1, reads, writes);
                visit(then, true, compared, inequalities, reads, writes);
                if let Some(otherwise) = otherwise.as_deref() {
                    visit(otherwise, true, compared, inequalities, reads, writes);
                }
            }
            StructuredStatement::While {
                condition, body, ..
            } => {
                read_condition(condition, compared, inequalities, reads, writes);
                visit(body, false, compared, inequalities, reads, writes);
            }
            StructuredStatement::DoWhile {
                condition, body, ..
            } => {
                read_condition(condition, compared, inequalities, reads, writes);
                visit(body, false, compared, inequalities, reads, writes);
            }
            StructuredStatement::For {
                initializer,
                extra_initializers,
                condition,
                iterator,
                extra_iterators,
                body,
                ..
            } => {
                read_statement(initializer, conditional, reads, writes);
                for extra in extra_initializers.iter() {
                    read_statement(extra, conditional, reads, writes);
                }
                read_condition(condition, compared, inequalities, reads, writes);
                read_statement(iterator, false, reads, writes);
                for extra in extra_iterators.iter() {
                    read_statement(extra, false, reads, writes);
                }
                visit(body, false, compared, inequalities, reads, writes);
            }
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                ..
            } => {
                read_expr(collection, Role::Other, -1, reads, writes);
                if let Some(id) = item.as_deref().and_then(local_id) {
                    wrote(writes, id, None, false);
                }
                visit(body, false, compared, inequalities, reads, writes);
            }
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                ..
            } => {
                read_expr(initializer, Role::Other, -1, reads, writes);
                if let Some(id) = local_id(resource) {
                    wrote(writes, id, None, conditional);
                }
                visit(body, conditional, compared, inequalities, reads, writes);
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                read_expr(selector, Role::Other, -1, reads, writes);
                for case in cases.iter() {
                    match case {
                        StructuredStatement::SwitchCase { body, .. } => {
                            visit(body, true, compared, inequalities, reads, writes)
                        }
                        other => visit(other, true, compared, inequalities, reads, writes),
                    }
                }
                match &**default {
                    StructuredStatement::SwitchCase { body, .. } => {
                        visit(body, true, compared, inequalities, reads, writes)
                    }
                    other => visit(other, true, compared, inequalities, reads, writes),
                }
            }
            StructuredStatement::Try {
                body,
                handler,
                exception,
                catches,
                finally,
                ..
            } => {
                if let Some(id) = exception.as_deref().and_then(local_id) {
                    wrote(writes, id, None, true);
                }
                visit(body, conditional, compared, inequalities, reads, writes);
                visit(handler, true, compared, inequalities, reads, writes);
                for catch in catches.iter() {
                    if let Some(id) = catch.exception.as_deref().and_then(local_id) {
                        wrote(writes, id, None, true);
                    }
                    if let Some(filter) = catch.filter.as_deref() {
                        read_expr(filter, Role::Other, -1, reads, writes);
                    }
                    visit(&catch.body, true, compared, inequalities, reads, writes);
                }
                if let Some(finally) = finally.as_deref() {
                    visit(finally, conditional, compared, inequalities, reads, writes);
                }
            }
            _ => {}
        }
    }

    visit(
        body,
        false,
        &mut compared,
        &mut inequalities,
        &mut reads,
        &mut writes,
    );

    for (left, right) in &inequalities {
        let left_steps = steps(
            *left,
            writes.get(left).cloned().unwrap_or_default().as_slice(),
        );
        let right_steps = steps(
            *right,
            writes.get(right).cloned().unwrap_or_default().as_slice(),
        );
        note(
            &mut reads,
            *left,
            if right_steps && !left_steps {
                Role::Bound
            } else {
                Role::Other
            },
        );
        note(
            &mut reads,
            *right,
            if left_steps && !right_steps {
                Role::Bound
            } else {
                Role::Other
            },
        );
    }

    fn steps(id: i32, assigned: &[(Option<Arc<SemanticExpression>>, bool)]) -> bool {
        fn is_step(write: &(Option<Arc<SemanticExpression>>, bool), id: i32) -> bool {
            let (Some(value), false) = write else {
                return false;
            };
            let Some((op, left, right)) = binary_view(value) else {
                return false;
            };
            if op != "+" {
                return false;
            }
            local_id(left) == Some(id) && try_int64_expr(right).is_some()
        }
        assigned.iter().any(|w| is_step(w, id))
            && assigned.iter().all(|w| {
                matches!(
                    w.0.as_deref().map(|v| &v.kind),
                    Some(SemanticExpressionKind::Constant { .. })
                ) || is_step(w, id)
            })
    }

    fn accumulates(
        id: i32,
        assigned: &[(Option<Arc<SemanticExpression>>, bool)],
        is_step: &dyn Fn(&SemanticExpression) -> bool,
        conditional_steps: bool,
    ) -> bool {
        fn is_zero(value: &Option<Arc<SemanticExpression>>) -> bool {
            let Some(value) = value else { return false };
            let SemanticExpressionKind::Constant { value: raw, .. } = &value.kind else {
                return false;
            };
            SemanticConstants::try_int64_value(raw) == Some(0)
                || matches!(raw, ConstValue::F32(v) if *v == 0.0)
                || matches!(raw, ConstValue::F64(v) if *v == 0.0)
        }
        fn is_step_for(
            expr: &SemanticExpression,
            id: i32,
            is_step: &dyn Fn(&SemanticExpression) -> bool,
        ) -> bool {
            let Some((op, left, right)) = binary_view(expr) else {
                return false;
            };
            if !matches!(op, "+" | "+f") {
                return false;
            }
            (local_id(left) == Some(id) && is_step(right))
                || (local_id(right) == Some(id) && is_step(left))
        }
        assigned.iter().any(|w| is_zero(&w.0))
            && assigned
                .iter()
                .any(|w| w.0.as_deref().is_some_and(|v| is_step_for(v, id, is_step)))
            && assigned.iter().all(|w| {
                is_zero(&w.0)
                    || (w.0.as_deref().is_some_and(|v| is_step_for(v, id, is_step))
                        && (w.1 || !conditional_steps))
            })
    }

    let mut result: Vec<(i32, String)> = Vec::new();
    for (id, ty) in candidates.iter() {
        let Some(roles) = reads.get(id) else { continue };
        let assigned = writes.get(id).cloned().unwrap_or_default();
        let is_integer = matches!(ty, TypeConstraint::Integer { .. });
        let is_float = matches!(ty, TypeConstraint::Float { .. });
        let name: Option<String> = if is_integer && roles.iter().all(|r| *r == Role::Index) {
            Some("index".to_string())
        } else if is_integer && roles.iter().all(|r| *r == Role::Bound) {
            Some("count".to_string())
        } else if compared.contains(id) && steps(*id, &assigned) {
            LOOP_NAMES
                .iter()
                .find(|loop_name| !named.values().any(|v| v == *loop_name))
                .map(|loop_name| loop_name.to_string())
        } else if is_integer
            && accumulates(
                *id,
                &assigned,
                &|step: &SemanticExpression| try_int64_expr(step) == Some(1),
                true,
            )
        {
            Some("count".to_string())
        } else if is_float
            && accumulates(
                *id,
                &assigned,
                &|step: &SemanticExpression| {
                    !walk_all_expr(step).iter().any(|n| local_id(n) == Some(*id))
                },
                false,
            )
        {
            Some("sum".to_string())
        } else if roles.iter().all(|r| *r == Role::Return) {
            Some("result".to_string())
        } else {
            None
        };
        if let Some(name) = name {
            result.push((*id, name));
        }
    }
    result
}

// ---------------------------------------------------------------------------
// Element helpers
// ---------------------------------------------------------------------------

fn element_of(value: &SemanticExpression, named: &HashMap<i32, String>) -> Option<String> {
    match &value.kind {
        SemanticExpressionKind::ArrayElement { array, .. } => element_name_collection(array, named),
        SemanticExpressionKind::Call {
            method,
            receiver,
            arguments,
            ..
        } => {
            if method
                .as_ref()
                .is_some_and(|m| m.name.as_ref() == "get_Item")
                && receiver.is_some()
                && arguments.len() == 1
            {
                element_name_collection(receiver.as_deref().unwrap(), named)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn element_name_collection(
    collection: &SemanticExpression,
    named: &HashMap<i32, String>,
) -> Option<String> {
    let name = collection_name(collection, named)?;
    let single = singular(Some(&name))?;
    let raw: String = if let Some(field) = field_view(collection) {
        field.name.to_string()
    } else if let Some(call) = call_view(collection) {
        match call.method {
            Some(method) if call.arguments.is_empty() => match property(&method.name) {
                Some(prop) => prop.to_string(),
                None => name.clone(),
            },
            _ => name.clone(),
        }
    } else if let Some((index, pname)) = param_index_name(collection) {
        if index >= 0 {
            pname.to_string()
        } else {
            name.clone()
        }
    } else {
        name.clone()
    };
    if single == name && raw == name {
        None
    } else {
        Some(single)
    }
}

fn collection_name(
    collection: &SemanticExpression,
    named: &HashMap<i32, String>,
) -> Option<String> {
    let name: Option<String> = if let Some(field) = field_view(collection) {
        from_member(Some(field.name))
    } else if let Some(call) = call_view(collection) {
        match call.method {
            Some(method) if call.arguments.is_empty() => {
                property(&method.name).and_then(|prop| from_member(Some(prop)))
            }
            _ => None,
        }
    } else if let Some((index, pname)) = param_index_name(collection) {
        if index >= 0 {
            from_member(Some(pname))
        } else {
            None
        }
    } else if let Some(id) = local_id(collection) {
        named.get(&id).cloned().or_else(|| {
            local_preferred(collection)
                .filter(|p| has_user_name(Some(p)))
                .map(|p| p.to_string())
        })
    } else {
        None
    };
    let name = name?;
    if is_register_like(&name) {
        return None;
    }
    let generated = name.trim_end_matches(|c: char| c.is_ascii_digit());
    if matches!(generated, "array" | "list" | "collection" | "dictionary") {
        return None;
    }
    Some(name)
}

// ---------------------------------------------------------------------------
// Shared items
// ---------------------------------------------------------------------------

fn shared_items(body: &StructuredStatement) -> HashSet<i32> {
    let mut seen: HashSet<i32> = HashSet::new();
    let mut shared: HashSet<i32> = HashSet::new();
    for statement in structured_statements(body) {
        if let StructuredStatement::ForEach { item, .. } = statement {
            if let Some(id) = item.as_deref().and_then(local_id) {
                if !seen.insert(id) {
                    shared.insert(id);
                }
            }
        }
    }
    shared
}

// ---------------------------------------------------------------------------
// FromMember / FromType / Tail / Camel / Plural
// ---------------------------------------------------------------------------

fn from_member(member: Option<&str>) -> Option<String> {
    let name = member?;
    if name.trim().is_empty() {
        return None;
    }
    let mut name = name.trim_start_matches('_');
    if name.starts_with("m_") && name.chars().count() > 2 {
        name = &name[2..];
    }
    let open = name.find('<');
    let close = name.find('>');
    if let (Some(open), Some(close)) = (open, close) {
        if close > open + 1 {
            name = &name[open + 1..close];
        }
    }
    let name = name.trim_start_matches('_');
    if name.is_empty() {
        return None;
    }
    let result = camel(name);
    if result.trim().is_empty() {
        None
    } else {
        Some(result)
    }
}

fn from_type(ty: &TypeConstraint, declared: &TypeConstraint) -> Option<String> {
    let rendered_source = match ty {
        TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. } => declared,
        other => other,
    };
    let rendered = CSharpTypeRenderer::render_name(rendered_source);
    if rendered.ends_with('*') {
        return Some("ptr".to_string());
    }
    if rendered.ends_with(']') && ManagedArrayType::rank_of_name(&rendered) >= 1 {
        return Some("array".to_string());
    }
    Some(match rendered.as_str() {
        "bool" => "flag".to_string(),
        "string" => "text".to_string(),
        "char" => "character".to_string(),
        "byte" | "sbyte" | "short" | "ushort" | "int" | "uint" | "long" | "ulong" | "nint"
        | "nuint" | "float" | "double" => "num".to_string(),
        "object" | "void" | "" => return None,
        _ => not_the_type(&camel(&tail(&rendered)), &tail(&rendered)),
    })
}

fn is_identifier_text(name: &str) -> bool {
    let mut chars = name.chars();
    match chars.next() {
        Some(first) if first == '_' || first.is_alphabetic() => {}
        _ => return false,
    }
    chars.all(|c| c == '_' || c.is_alphanumeric())
}

fn not_the_type(name: &str, ty: &str) -> String {
    if name == ty && is_identifier_text(ty) && !CSharpNames::is_keyword(ty) {
        format!("{name}Value")
    } else {
        name.to_string()
    }
}

fn tail(name: &str) -> String {
    let stripped =
        CSharpNames::strip_shared_generic_suffix(Some(name)).unwrap_or_else(|| name.to_string());
    let mut without_generics = String::new();
    let mut depth = 0i32;
    for ch in stripped.chars() {
        match ch {
            '<' => depth += 1,
            '>' => {
                if depth > 0 {
                    depth -= 1;
                } else {
                    without_generics.push(ch);
                }
            }
            _ => {
                if depth == 0 {
                    without_generics.push(ch);
                }
            }
        }
    }
    let last = match without_generics.rsplit('.').next() {
        Some(part) => part.to_string(),
        None => without_generics.clone(),
    };
    match last.find('`') {
        Some(tick) => last[..tick].to_string(),
        None => last,
    }
}

fn camel(name: &str) -> String {
    let chars: Vec<char> = name.chars().collect();
    if !chars.is_empty()
        && chars[0].is_uppercase()
        && name.contains('_')
        && !name.chars().any(|c| c.is_lowercase())
    {
        let parts: Vec<String> = name
            .split('_')
            .filter(|p| !p.is_empty())
            .map(|p| p.to_lowercase())
            .collect();
        let mut result = parts[0].clone();
        for part in &parts[1..] {
            let mut part_chars = part.chars();
            if let Some(first) = part_chars.next() {
                result.extend(first.to_uppercase());
                result.push_str(part_chars.as_str());
            }
        }
        return result;
    }
    let mut upper = 0usize;
    while upper < chars.len() && chars[upper].is_uppercase() {
        upper += 1;
    }
    let lowered = if upper > 1 && upper < chars.len() && chars[upper].is_lowercase() {
        upper - 1
    } else {
        upper
    };
    let mut result = String::new();
    for ch in &chars[..lowered] {
        result.extend(ch.to_lowercase());
    }
    result.extend(&chars[lowered..]);
    result
}

fn singular(plural: Option<&str>) -> Option<String> {
    let plural = plural?;
    let chars: Vec<char> = plural.chars().collect();
    if chars.len() < 2 {
        return None;
    }
    fn replace(chars: &[char], drop: usize, tail_text: &str) -> String {
        let mut result: String = chars[..chars.len() - drop].iter().collect();
        result.push_str(tail_text);
        result
    }
    let result = if plural.ends_with("vertices") || plural.ends_with("Vertices") {
        replace(&chars, 4, "ex")
    } else if plural.ends_with("indices") || plural.ends_with("Indices") {
        replace(&chars, 4, "ex")
    } else if plural.ends_with("matrices") || plural.ends_with("Matrices") {
        replace(&chars, 4, "ix")
    } else if chars.len() > 3 && plural.ends_with("ies") {
        replace(&chars, 3, "y")
    } else if plural.ends_with("sses")
        || plural.ends_with("shes")
        || plural.ends_with("ches")
        || plural.ends_with("xes")
    {
        replace(&chars, 2, "")
    } else if chars.len() > 2
        && plural.ends_with('s')
        && !plural.ends_with("ss")
        && !plural.ends_with("us")
        && !plural.ends_with("is")
        && !plural.ends_with("os")
    {
        replace(&chars, 1, "")
    } else {
        plural.to_string()
    };
    Some(result)
}

fn plural_collection_element(
    collection: &SemanticExpression,
    named: &HashMap<i32, String>,
) -> Option<String> {
    let name = collection_name(collection, named)?;
    let single = singular(Some(&name))?;
    if single == name { None } else { Some(single) }
}

// ---------------------------------------------------------------------------
// Truncates / Words
// ---------------------------------------------------------------------------

fn truncates(short: &str, full: &str) -> bool {
    let full_words = words(full);
    let mut at = 0usize;
    let mut truncated = false;
    for word in words(short) {
        let lowered_word = word.to_lowercase();
        while at < full_words.len() && !full_words[at].to_lowercase().starts_with(&lowered_word) {
            at += 1;
        }
        if at >= full_words.len() {
            return false;
        }
        truncated |= full_words[at].chars().count() > word.chars().count();
        at += 1;
    }
    truncated
}

fn words(name: &str) -> Vec<String> {
    let chars: Vec<char> = name.chars().collect();
    let n = chars.len();
    let mut result: Vec<String> = Vec::new();
    let mut start = 0usize;
    for index in 1..=n {
        let boundary = index == n
            || chars[index] == '_'
            || (chars[index].is_uppercase()
                && (chars[index - 1].is_lowercase() || chars[index - 1].is_ascii_digit()));
        if boundary {
            if index > start {
                let word: String = chars[start..index]
                    .iter()
                    .collect::<String>()
                    .trim_matches('_')
                    .to_string();
                if !word.is_empty() {
                    result.push(word);
                }
            }
            start = index;
        }
    }
    result
}
