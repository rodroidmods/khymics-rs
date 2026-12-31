//! Shared helpers for the `hir` port (CSharpHir.cs + HirLegalizer.cs).
//!
//! Included from `hir.rs` via `#[path = "hir_helpers.rs"] mod hir_helpers;`
//! so the public module surface stays exactly `crate::hir::*` while the
//! implementation can be split across files. Everything here is
//! `pub(crate)` machinery for sections 2–4 of the legalizer plus the
//! structural helpers both files share.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ByRefDirection, ConstValue, ManagedArrayType, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionRewrite, SemanticExpressionWalk, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::{MethodKey, TargetAbi, TargetArchitecture, TypeKey};

use khymics_passes::semantics::fully_shared_generic_abi::{ANY_TYPE_NAME, STRUCT_TYPE_NAME};
use khymics_passes::semantics::semantic_constants::SemanticConstants;
use khymics_passes::semantics::semantic_resolvers::IInstanceFieldLookup;
use khymics_passes::structuring::structured_ast::StructuredStatement;
use khymics_passes::structuring::structured_expression_walk::StructuredExpressionWalk;
use khymics_passes::structuring::structuring_options::IEnumMemberNamer;

use crate::csharp_coercion::CSharpCoercion;
use crate::csharp_names::CSharpNames;
use crate::csharp_type_renderer::CSharpTypeRenderer;
use crate::method_signature_lookup::IMethodSignatureLookup;
use crate::parameter_default_lookup::IParameterNameLookup;

pub(crate) const ALLOCA_ALIGNMENT_MASK: i64 = 0x1_FFFF_FFF0; // 8589934576L = ((long)(uint)x + 15) & 0x1FFFFFFF0

#[derive(Clone, Copy, Debug)]
pub(crate) struct TargetAbiSpecInfo {
    pub pointer_size: i32,
    pub stack_alignment_bytes: i32,
}

impl TargetAbiSpecInfo {
    pub fn from_abi(target_abi: Option<&TargetAbi>) -> Self {
        let fallback = TargetAbi::aapcs64();
        let abi = target_abi.unwrap_or(&fallback);
        let stack_alignment_bytes = match abi.architecture {
            TargetArchitecture::Arm32 => 8,
            _ => 16,
        };
        Self {
            pointer_size: abi.pointer_size,
            stack_alignment_bytes,
        }
    }
}

// ---------------------------------------------------------------------------
// Small accessors over the (kind, ty, evidence) semantic model
// ---------------------------------------------------------------------------

/// The `SemanticStatement.kind` of a `StructuredStatement.Semantic`, if any.
pub(crate) fn semantic_kind_of(stmt: &StructuredStatement) -> Option<&SemanticStatementKind> {
    match stmt {
        StructuredStatement::Semantic { statement, .. } => Some(&statement.kind),
        _ => None,
    }
}

/// C# `s.Evidence` where `s` is the `StructuredStatement.Semantic` — the
/// outer (structured) statement's evidence.
pub(crate) fn semantic_evidence_of(stmt: &StructuredStatement) -> EvidenceSet {
    stmt.evidence().clone()
}

/// `Local.Id` if the expression is a local read (C# `SemanticExpression.Local l`).
pub(crate) fn local_id(expr: &SemanticExpression) -> Option<i32> {
    match &expr.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

pub(crate) fn local_id_of(expr: &Arc<SemanticExpression>) -> Option<i32> {
    local_id(expr)
}

/// Whether `expr` is a bare local read with the given id.
pub(crate) fn is_local_with(expr: &SemanticExpression, id: i32) -> bool {
    local_id(expr) == Some(id)
}

// ---------------------------------------------------------------------------
// Shared structural helpers (C# "Shared Structural Helpers" section)
// ---------------------------------------------------------------------------

/// C# `UnwrapTrivialCast`: peel cast-like unary operators.
pub(crate) fn unwrap_trivial_cast(expr: &SemanticExpression) -> SemanticExpression {
    let mut current = expr.clone();
    loop {
        if let SemanticExpressionKind::Unary { operator, operand } = &current.kind {
            if matches!(
                operator.as_ref(),
                "cast"
                    | "zero_extend"
                    | "sign_extend"
                    | "truncate"
                    | "zext"
                    | "sext"
                    | "trunc"
                    | "bitcast"
            ) {
                current = (**operand).clone();
                continue;
            }
        }
        return current;
    }
}

/// C# `UnwrapPointerCast`: peel cast-like unary operators and `&`/address-of.
pub(crate) fn unwrap_pointer_cast(expr: &SemanticExpression) -> SemanticExpression {
    let mut current = expr.clone();
    loop {
        match &current.kind {
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(
                    operator.as_ref(),
                    "cast"
                        | "zero_extend"
                        | "sign_extend"
                        | "truncate"
                        | "zext"
                        | "sext"
                        | "trunc"
                        | "bitcast"
                        | "&"
                ) =>
            {
                current = (**operand).clone();
            }
            SemanticExpressionKind::AddressOf { target } => {
                current = (**target).clone();
            }
            _ => return current,
        }
    }
}

/// C# `SameExpression`.
pub(crate) fn same_expression(a: &SemanticExpression, b: &SemanticExpression) -> bool {
    match (&a.kind, &b.kind) {
        (
            SemanticExpressionKind::Local { id: ai, .. },
            SemanticExpressionKind::Local { id: bi, .. },
        ) => ai == bi,
        (
            SemanticExpressionKind::Parameter { index: ai, .. },
            SemanticExpressionKind::Parameter { index: bi, .. },
        ) => ai == bi,
        (
            SemanticExpressionKind::Constant { value: av, .. },
            SemanticExpressionKind::Constant { value: bv, .. },
        ) => av == bv,
        (
            SemanticExpressionKind::Field {
                key: ak,
                receiver: ar,
                is_static: as_,
            },
            SemanticExpressionKind::Field {
                key: bk,
                receiver: br,
                is_static: bs,
            },
        ) => {
            as_ == bs
                && ak.name == bk.name
                && TypeKey::same_definition(&ak.declaring_type, &bk.declaring_type)
                && match (ar, br) {
                    (None, None) => true,
                    (Some(x), Some(y)) => same_expression(x, y),
                    _ => false,
                }
        }
        (
            SemanticExpressionKind::Call {
                display_name: ad,
                receiver: ar,
                arguments: aa,
                ..
            },
            SemanticExpressionKind::Call {
                display_name: bd,
                receiver: br,
                arguments: ba,
                ..
            },
        ) => {
            ad == bd
                && aa.len() == ba.len()
                && match (ar, br) {
                    (None, None) => true,
                    (Some(x), Some(y)) => same_expression(x, y),
                    _ => false,
                }
                && aa.iter().zip(ba.iter()).all(|(x, y)| same_expression(x, y))
        }
        _ => false,
    }
}

/// C# `MentionsReceiver(expr, receiver)`.
pub(crate) fn mentions_receiver(expr: &SemanticExpression, receiver: &SemanticExpression) -> bool {
    SemanticExpressionWalk::all(Some(&Arc::new(expr.clone())))
        .iter()
        .any(|node| same_expression(node, receiver))
}

/// C# `MentionsLocal(expr, localId)`.
pub(crate) fn mentions_local(expr: &SemanticExpression, local_id: i32) -> bool {
    SemanticExpressionWalk::all(Some(&Arc::new(expr.clone())))
        .iter()
        .any(|node| is_local_with(node, local_id))
}

/// C# `LocalUsedInRange(statements, startIndex, localId)`.
pub(crate) fn local_used_in_range(
    statements: &[StructuredStatement],
    start_index: usize,
    local_id: i32,
) -> bool {
    for stmt in statements.iter().skip(start_index) {
        if StructuredExpressionWalk::all(stmt)
            .iter()
            .any(|node| is_local_with(node, local_id))
        {
            return true;
        }
    }
    false
}

/// Structural equality stand-in for C#'s `ReferenceEquals` change checks on
/// structured statements. The C# legalizer rebuilds a node only when a
/// child changed (`ReferenceEquals` against the original); comparing by
/// value here is the observable equivalent (`changed` flags are also
/// maintained explicitly in the ports that use this).
pub(crate) fn structured_same(a: &StructuredStatement, b: &StructuredStatement) -> bool {
    a == b
}

// ---------------------------------------------------------------------------
// MapChildBlocks / RewriteAllExpressions (C# "Shared Structural Helpers")
// ---------------------------------------------------------------------------

/// C# `MapChildBlocks(statement, map)`: apply `map` to every child block,
/// rebuilding the parent only when a child actually changed.
/// `map` is `Fn(&StructuredStatement) -> StructuredStatement`.
pub(crate) fn map_child_blocks<F>(
    statement: &StructuredStatement,
    map: &mut F,
) -> StructuredStatement
where
    F: FnMut(&StructuredStatement) -> StructuredStatement,
{
    match statement {
        StructuredStatement::Block { .. } => map(statement),
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } => {
            let new_then = map(then);
            let new_else = otherwise.as_ref().map(|e| Box::new(map(e)));
            if structured_same(&new_then, then)
                && match (&new_else, otherwise) {
                    (None, None) => true,
                    (Some(n), Some(o)) => structured_same(n, o),
                    _ => false,
                }
            {
                statement.clone()
            } else {
                StructuredStatement::If {
                    condition: condition.clone(),
                    then: Box::new(new_then),
                    otherwise: new_else,
                    evidence: evidence.clone(),
                }
            }
        }
        StructuredStatement::While {
            condition,
            body,
            evidence,
        } => {
            let new_body = map(body);
            if structured_same(&new_body, body) {
                statement.clone()
            } else {
                StructuredStatement::While {
                    condition: condition.clone(),
                    body: Box::new(new_body),
                    evidence: evidence.clone(),
                }
            }
        }
        StructuredStatement::DoWhile {
            body,
            condition,
            evidence,
        } => {
            let new_body = map(body);
            if structured_same(&new_body, body) {
                statement.clone()
            } else {
                StructuredStatement::DoWhile {
                    body: Box::new(new_body),
                    condition: condition.clone(),
                    evidence: evidence.clone(),
                }
            }
        }
        StructuredStatement::For {
            initializer,
            condition,
            iterator,
            body,
            evidence,
            extra_initializers,
            extra_iterators,
        } => {
            let new_body = map(body);
            if structured_same(&new_body, body) {
                statement.clone()
            } else {
                StructuredStatement::For {
                    initializer: initializer.clone(),
                    condition: condition.clone(),
                    iterator: iterator.clone(),
                    body: Box::new(new_body),
                    evidence: evidence.clone(),
                    extra_initializers: extra_initializers.clone(),
                    extra_iterators: extra_iterators.clone(),
                }
            }
        }
        StructuredStatement::ForEach {
            item,
            collection,
            body,
            evidence,
            typed_item,
        } => {
            let new_body = map(body);
            if structured_same(&new_body, body) {
                statement.clone()
            } else {
                StructuredStatement::ForEach {
                    item: item.clone(),
                    collection: collection.clone(),
                    body: Box::new(new_body),
                    evidence: evidence.clone(),
                    typed_item: *typed_item,
                }
            }
        }
        StructuredStatement::Using {
            resource,
            initializer,
            body,
            evidence,
            is_lock,
        } => {
            let new_body = map(body);
            if structured_same(&new_body, body) {
                statement.clone()
            } else {
                StructuredStatement::Using {
                    resource: resource.clone(),
                    initializer: initializer.clone(),
                    body: Box::new(new_body),
                    evidence: evidence.clone(),
                    is_lock: *is_lock,
                }
            }
        }
        StructuredStatement::Switch {
            selector,
            cases,
            default,
            evidence,
        } => {
            let mut changed = false;
            let mut new_cases: Vec<StructuredStatement> = Vec::with_capacity(cases.len());
            for case in cases.iter() {
                if let StructuredStatement::SwitchCase {
                    matches,
                    body,
                    includes_default,
                    evidence: case_evidence,
                } = case
                {
                    let new_body = map(body);
                    if !structured_same(&new_body, body) {
                        changed = true;
                    }
                    new_cases.push(StructuredStatement::SwitchCase {
                        matches: matches.clone(),
                        body: Box::new(new_body),
                        evidence: case_evidence.clone(),
                        includes_default: *includes_default,
                    });
                } else {
                    new_cases.push(case.clone());
                }
            }
            let new_default = map(default);
            if !structured_same(&new_default, default) {
                changed = true;
            }
            if changed {
                StructuredStatement::Switch {
                    selector: selector.clone(),
                    cases: Arc::from(new_cases),
                    default: Box::new(new_default),
                    evidence: evidence.clone(),
                }
            } else {
                statement.clone()
            }
        }
        StructuredStatement::Try {
            body,
            handler,
            evidence,
            exception,
            catch_type,
            is_finally,
            catches,
            finally,
            is_fault,
        } => {
            let new_body = map(body);
            let new_handler = map(handler);
            let mut changed =
                !structured_same(&new_body, body) || !structured_same(&new_handler, handler);
            let mut new_catches: Vec<khymics_passes::structuring::structured_ast::CatchClause> =
                Vec::with_capacity(catches.len());
            for clause in catches.iter() {
                let new_cbody = map(&clause.body);
                if !structured_same(&new_cbody, &clause.body) {
                    changed = true;
                }
                new_catches.push(khymics_passes::structuring::structured_ast::CatchClause {
                    body: Box::new(new_cbody),
                    evidence: clause.evidence.clone(),
                    exception: clause.exception.clone(),
                    catch_type: clause.catch_type.clone(),
                    filter: clause.filter.clone(),
                });
            }
            let new_finally = finally.as_ref().map(|f| Box::new(map(f)));
            if let (Some(nf), Some(of)) = (&new_finally, finally) {
                if !structured_same(nf, of) {
                    changed = true;
                }
            }
            if changed {
                StructuredStatement::Try {
                    body: Box::new(new_body),
                    handler: Box::new(new_handler),
                    evidence: evidence.clone(),
                    exception: exception.clone(),
                    catch_type: catch_type.clone(),
                    is_finally: *is_finally,
                    catches: Arc::from(new_catches),
                    finally: new_finally,
                    is_fault: *is_fault,
                }
            } else {
                statement.clone()
            }
        }
        _ => statement.clone(),
    }
}

/// C# `RewriteAllExpressions(block, rewrite)`.
pub(crate) fn rewrite_all_expressions<F>(
    block: &StructuredStatement,
    rewrite: &F,
) -> StructuredStatement
where
    F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
{
    let StructuredStatement::Block {
        statements,
        evidence,
    } = block
    else {
        return block.clone();
    };
    let mut changed = false;
    let mut builder: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
    for stmt in statements.iter() {
        let next = rewrite_statement_expressions(stmt, rewrite);
        if !structured_same(&next, stmt) {
            changed = true;
        }
        builder.push(next);
    }
    if changed {
        StructuredStatement::Block {
            statements: Arc::from(builder),
            evidence: evidence.clone(),
        }
    } else {
        block.clone()
    }
}

/// C# `RewriteStatementExpressions(statement, rewrite)`.
pub(crate) fn rewrite_statement_expressions<F>(
    statement: &StructuredStatement,
    rewrite: &F,
) -> StructuredStatement
where
    F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
{
    fn map_expr<F>(e: &Arc<SemanticExpression>, rewrite: &F) -> Arc<SemanticExpression>
    where
        F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    {
        SemanticExpressionRewrite::expression(e.clone(), rewrite, false)
    }

    match statement {
        StructuredStatement::Block { .. } => rewrite_all_expressions(statement, rewrite),
        StructuredStatement::Semantic {
            statement: sem,
            evidence,
        } => {
            let next_stmt = SemanticExpressionRewrite::statement(sem, rewrite, false);
            if next_stmt == *sem {
                statement.clone()
            } else {
                StructuredStatement::Semantic {
                    statement: next_stmt,
                    evidence: evidence.clone(),
                }
            }
        }
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } => {
            let cond = map_expr(condition, rewrite);
            let then_block = rewrite_all_expressions(then, rewrite);
            let else_block = otherwise
                .as_ref()
                .map(|e| Box::new(rewrite_all_expressions(e, rewrite)));
            if Arc::ptr_eq(&cond, condition)
                && structured_same(&then_block, then)
                && match (&else_block, otherwise) {
                    (None, None) => true,
                    (Some(n), Some(o)) => structured_same(n, o),
                    _ => false,
                }
            {
                statement.clone()
            } else {
                StructuredStatement::If {
                    condition: cond,
                    then: Box::new(then_block),
                    otherwise: else_block,
                    evidence: evidence.clone(),
                }
            }
        }
        StructuredStatement::While {
            condition,
            body,
            evidence,
        } => {
            let cond = map_expr(condition, rewrite);
            let new_body = rewrite_all_expressions(body, rewrite);
            if Arc::ptr_eq(&cond, condition) && structured_same(&new_body, body) {
                statement.clone()
            } else {
                StructuredStatement::While {
                    condition: cond,
                    body: Box::new(new_body),
                    evidence: evidence.clone(),
                }
            }
        }
        StructuredStatement::DoWhile {
            body,
            condition,
            evidence,
        } => {
            let new_body = rewrite_all_expressions(body, rewrite);
            let cond = map_expr(condition, rewrite);
            if structured_same(&new_body, body) && Arc::ptr_eq(&cond, condition) {
                statement.clone()
            } else {
                StructuredStatement::DoWhile {
                    body: Box::new(new_body),
                    condition: cond,
                    evidence: evidence.clone(),
                }
            }
        }
        StructuredStatement::For {
            initializer,
            condition,
            iterator,
            body,
            evidence,
            extra_initializers,
            extra_iterators,
        } => {
            let init = SemanticExpressionRewrite::statement(initializer, rewrite, false);
            let cond = map_expr(condition, rewrite);
            let iter = SemanticExpressionRewrite::statement(iterator, rewrite, false);
            let new_body = rewrite_all_expressions(body, rewrite);
            if init == *initializer
                && Arc::ptr_eq(&cond, condition)
                && iter == *iterator
                && structured_same(&new_body, body)
            {
                statement.clone()
            } else {
                StructuredStatement::For {
                    initializer: init,
                    condition: cond,
                    iterator: iter,
                    body: Box::new(new_body),
                    evidence: evidence.clone(),
                    extra_initializers: extra_initializers.clone(),
                    extra_iterators: extra_iterators.clone(),
                }
            }
        }
        StructuredStatement::ForEach {
            item,
            collection,
            body,
            evidence,
            typed_item,
        } => {
            let new_item = match item {
                Some(existing) => {
                    let mapped = map_expr(existing, rewrite);
                    match &mapped.kind {
                        SemanticExpressionKind::Local { .. } => Some(mapped),
                        _ => Some(existing.clone()),
                    }
                }
                None => None,
            };
            let coll = map_expr(collection, rewrite);
            let new_body = rewrite_all_expressions(body, rewrite);
            let item_same = match (&new_item, item) {
                (None, None) => true,
                (Some(n), Some(o)) => Arc::ptr_eq(n, o),
                _ => false,
            };
            if item_same && Arc::ptr_eq(&coll, collection) && structured_same(&new_body, body) {
                statement.clone()
            } else {
                StructuredStatement::ForEach {
                    item: new_item,
                    collection: coll,
                    body: Box::new(new_body),
                    evidence: evidence.clone(),
                    typed_item: *typed_item,
                }
            }
        }
        StructuredStatement::Using {
            resource,
            initializer,
            body,
            evidence,
            is_lock,
        } => {
            let res = {
                let mapped = map_expr(resource, rewrite);
                match &mapped.kind {
                    SemanticExpressionKind::Local { .. } => mapped,
                    _ => resource.clone(),
                }
            };
            let init = map_expr(initializer, rewrite);
            let new_body = rewrite_all_expressions(body, rewrite);
            if Arc::ptr_eq(&res, resource)
                && Arc::ptr_eq(&init, initializer)
                && structured_same(&new_body, body)
            {
                statement.clone()
            } else {
                StructuredStatement::Using {
                    resource: res,
                    initializer: init,
                    body: Box::new(new_body),
                    evidence: evidence.clone(),
                    is_lock: *is_lock,
                }
            }
        }
        StructuredStatement::Switch {
            selector,
            cases,
            default,
            evidence,
        } => {
            let new_selector = map_expr(selector, rewrite);
            let mut changed = !Arc::ptr_eq(&new_selector, selector);
            let mut new_cases: Vec<StructuredStatement> = Vec::with_capacity(cases.len());
            for case in cases.iter() {
                if let StructuredStatement::SwitchCase {
                    matches,
                    body,
                    includes_default,
                    evidence: case_evidence,
                } = case
                {
                    let new_body = rewrite_all_expressions(body, rewrite);
                    if !structured_same(&new_body, body) {
                        changed = true;
                    }
                    new_cases.push(StructuredStatement::SwitchCase {
                        matches: matches.clone(),
                        body: Box::new(new_body),
                        evidence: case_evidence.clone(),
                        includes_default: *includes_default,
                    });
                } else {
                    new_cases.push(case.clone());
                }
            }
            let new_default = rewrite_all_expressions(default, rewrite);
            if !structured_same(&new_default, default) {
                changed = true;
            }
            if changed {
                StructuredStatement::Switch {
                    selector: new_selector,
                    cases: Arc::from(new_cases),
                    default: Box::new(new_default),
                    evidence: evidence.clone(),
                }
            } else {
                statement.clone()
            }
        }
        StructuredStatement::Try {
            body,
            handler,
            evidence,
            exception,
            catch_type,
            is_finally,
            catches,
            finally,
            is_fault,
        } => {
            let new_body = rewrite_all_expressions(body, rewrite);
            let new_handler = rewrite_all_expressions(handler, rewrite);
            let mut changed =
                !structured_same(&new_body, body) || !structured_same(&new_handler, handler);
            let mut new_catches: Vec<khymics_passes::structuring::structured_ast::CatchClause> =
                Vec::with_capacity(catches.len());
            for clause in catches.iter() {
                let new_cbody = rewrite_all_expressions(&clause.body, rewrite);
                let new_filter = clause.filter.as_ref().map(|f| map_expr(f, rewrite));
                let filter_same = match (&new_filter, &clause.filter) {
                    (None, None) => true,
                    (Some(n), Some(o)) => Arc::ptr_eq(n, o),
                    _ => false,
                };
                if !structured_same(&new_cbody, &clause.body) || !filter_same {
                    changed = true;
                }
                new_catches.push(khymics_passes::structuring::structured_ast::CatchClause {
                    body: Box::new(new_cbody),
                    evidence: clause.evidence.clone(),
                    exception: clause.exception.clone(),
                    catch_type: clause.catch_type.clone(),
                    filter: new_filter,
                });
            }
            let new_finally = finally
                .as_ref()
                .map(|f| Box::new(rewrite_all_expressions(f, rewrite)));
            if let (Some(nf), Some(of)) = (&new_finally, finally) {
                if !structured_same(nf, of) {
                    changed = true;
                }
            }
            if changed {
                StructuredStatement::Try {
                    body: Box::new(new_body),
                    handler: Box::new(new_handler),
                    evidence: evidence.clone(),
                    exception: exception.clone(),
                    catch_type: catch_type.clone(),
                    is_finally: *is_finally,
                    catches: Arc::from(new_catches),
                    finally: new_finally,
                    is_fault: *is_fault,
                }
            } else {
                statement.clone()
            }
        }
        _ => statement.clone(),
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// 2. FGS Generic Value-Type Block-Init & Copy-Through-Buffer Folding
// ═══════════════════════════════════════════════════════════════════════════

pub(crate) fn fold_fgs_copy_chains(
    root: &StructuredStatement,
    local_types: &mut HashMap<i32, TypeConstraint>,
    refined_types: &mut HashMap<i32, TypeConstraint>,
    enum_members: Option<&dyn IEnumMemberNamer>,
    abi: TargetAbiSpecInfo,
    instance_fields: Option<&dyn IInstanceFieldLookup>,
    signatures: Option<&dyn IMethodSignatureLookup>,
    is_value_type: Option<&dyn Fn(&TypeKey) -> Option<bool>>,
) -> StructuredStatement {
    let sizeof_locals = collect_single_def_size_of_locals(root);
    let for_each_items = collect_for_each_item_collections(root);

    // Step 2a: 递归折叠 InitBlockUnaligned / CopyBlockUnaligned 链为标准值赋值
    let (rewritten, _changed) = fold_fgs_copy_block_recursive(
        root,
        local_types,
        refined_types,
        enum_members,
        instance_fields,
        signatures,
        is_value_type,
        &sizeof_locals,
        &for_each_items,
    );
    // Step 2b: 若 foreach 体内第一句把循环变量直接拷给某个仅在循环内读的 FGS 临时结构体局部（如 kv = item;），
    // 且原 foreach 变量被 FGS 标为指针/整数，在集合元素类型与目标类型兼容时把读替换为循环变量，消除 FromPointer 与多余副本。
    let rewritten = eliminate_for_each_fgs_copy_local(
        &rewritten,
        local_types,
        refined_types,
        enum_members,
        signatures,
        is_value_type,
    );

    // Step 2c: 清理因 CopyBlock / InitBlock（本趟或前序语义趟）折回后悬空的 FGS 动态 alloca 指针算术局部与死栈槽写
    cleanup_dead_fgs_alloca_locals(&rewritten, local_types, abi)
}

fn child_blocks_of(statement: &StructuredStatement) -> Vec<StructuredStatement> {
    let mut out = Vec::new();
    match statement {
        StructuredStatement::Block { .. } => out.push(statement.clone()),
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            out.push((**then).clone());
            if let Some(else_block) = otherwise {
                out.push((**else_block).clone());
            }
        }
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::For { body, .. }
        | StructuredStatement::ForEach { body, .. }
        | StructuredStatement::Using { body, .. } => {
            out.push((**body).clone());
        }
        StructuredStatement::Switch { cases, default, .. } => {
            for case in cases.iter() {
                if let StructuredStatement::SwitchCase { body, .. } = case {
                    out.push((**body).clone());
                }
            }
            out.push((**default).clone());
        }
        StructuredStatement::Try { .. } => {
            if let StructuredStatement::Try { body, .. } = statement {
                out.push((**body).clone());
            }
            for clause in statement.try_all_catches() {
                out.push((*clause.body).clone());
            }
            if let Some(fin) = statement.try_effective_finally() {
                out.push((*fin).clone());
            }
        }
        _ => {}
    }
    out
}

fn eliminate_for_each_fgs_copy_local(
    root: &StructuredStatement,
    local_types: &mut HashMap<i32, TypeConstraint>,
    refined_types: &mut HashMap<i32, TypeConstraint>,
    enum_members: Option<&dyn IEnumMemberNamer>,
    signatures: Option<&dyn IMethodSignatureLookup>,
    is_value_type: Option<&dyn Fn(&TypeKey) -> Option<bool>>,
) -> StructuredStatement {
    // 收集所有 foreach 体中 `tmpLocal = fe.Item` 且 tmpLocal 在 foreach 外只有 `tmpLocal = default`（无读/无其他写）的局部
    let mut candidates: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
    fn scan(
        stmt: &StructuredStatement,
        candidates: &mut HashMap<i32, Arc<SemanticExpression>>,
        local_types: &HashMap<i32, TypeConstraint>,
        enum_members: Option<&dyn IEnumMemberNamer>,
        signatures: Option<&dyn IMethodSignatureLookup>,
        is_value_type: Option<&dyn Fn(&TypeKey) -> Option<bool>>,
    ) {
        if let StructuredStatement::ForEach {
            item: Some(fe_item),
            collection,
            body,
            ..
        } = stmt
        {
            if let StructuredStatement::Block { statements, .. } = &**body {
                if statements.len() >= 2 {
                    if let Some(SemanticStatementKind::Assign { target, value }) =
                        semantic_kind_of(&statements[0])
                    {
                        if let (
                            SemanticExpressionKind::Local {
                                id: copy_target_id, ..
                            },
                            SemanticExpressionKind::Local {
                                id: copy_source_id, ..
                            },
                        ) = (&target.kind, &value.kind)
                        {
                            let fe_id = local_id(fe_item);
                            if Some(*copy_source_id) == fe_id
                                && fe_id != Some(*copy_target_id)
                                && is_managed_value_local(
                                    target,
                                    local_types,
                                    enum_members,
                                )
                                .is_some_and(|copy_key| {
                                    is_for_each_collection_compatible_with_copy_target(
                                        collection,
                                        Some(fe_item),
                                        &copy_key,
                                        local_types,
                                        signatures,
                                        is_value_type,
                                    )
                                })
                            {
                                candidates
                                    .entry(*copy_target_id)
                                    .or_insert_with(|| fe_item.clone());
                            }
                        }
                    }
                }
            }
        }
        for child in child_blocks_of(stmt) {
            if let StructuredStatement::Block { statements, .. } = &child {
                for s in statements.iter() {
                    scan(s, candidates, local_types, enum_members, signatures, is_value_type);
                }
            }
        }
    }
    scan(
        root,
        &mut candidates,
        local_types,
        enum_members,
        signatures,
        is_value_type,
    );
    if candidates.is_empty() {
        return root.clone();
    }

    // 验证每个候选 copyTarget 在整个方法内除了 `= default` 和 `foreach` 内那一次赋值外不被其他地方写或读
    let mut eligible: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
    for (copy_id, fe_item) in &candidates {
        let fe_item_id = local_id(fe_item);
        let mut valid = true;
        let mut inside_for_each_count = 0usize;

        fn verify(
            stmt: &StructuredStatement,
            copy_id: i32,
            fe_item_id: Option<i32>,
            valid: &mut bool,
            inside_for_each_count: &mut usize,
        ) {
            if !*valid {
                return;
            }
            if let StructuredStatement::ForEach {
                item: Some(item),
                collection,
                body,
                ..
            } = stmt
            {
                if fe_item_id.is_some() && local_id(item) == fe_item_id {
                    if SemanticExpressionWalk::all(Some(collection))
                        .iter()
                        .any(|e| is_local_with(e, copy_id))
                    {
                        *valid = false;
                        return;
                    }
                    *inside_for_each_count += 1;
                    // 在该 foreach 体内：除首句 `copyTarget = feItem` 外不允许再赋值给 copyTarget 或对其取址
                    if let StructuredStatement::Block { statements, .. } = &**body {
                        for idx in 1..statements.len() {
                            for sem in StructuredExpressionWalk::semantics(&statements[idx]) {
                                if let SemanticStatementKind::Assign { target, .. } = &sem.kind {
                                    if is_local_with(target, copy_id) {
                                        *valid = false;
                                        return;
                                    }
                                }
                                for expr in SemanticExpressionWalk::all_statement(&sem) {
                                    if let SemanticExpressionKind::AddressOf { target } = &expr.kind
                                    {
                                        if is_local_with(target, copy_id) {
                                            *valid = false;
                                            return;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    return;
                }
            }
            if let StructuredStatement::Semantic { statement, .. } = stmt {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                    if is_local_with(target, copy_id)
                        && matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "Default")
                    {
                        return;
                    }
                }
                for expr in SemanticExpressionWalk::all_statement(statement) {
                    if is_local_with(&expr, copy_id) {
                        *valid = false;
                        return;
                    }
                }
                return;
            }
            for expr in header_expressions_only(stmt) {
                if SemanticExpressionWalk::all(Some(&expr))
                    .iter()
                    .any(|e| is_local_with(e, copy_id))
                {
                    *valid = false;
                    return;
                }
            }
            for child in child_blocks_of(stmt) {
                if let StructuredStatement::Block { statements, .. } = &child {
                    for cs in statements.iter() {
                        verify(cs, copy_id, fe_item_id, valid, inside_for_each_count);
                        if !*valid {
                            return;
                        }
                    }
                }
            }
        }

        verify(
            root,
            *copy_id,
            fe_item_id,
            &mut valid,
            &mut inside_for_each_count,
        );
        if valid && inside_for_each_count == 1 {
            eligible.insert(*copy_id, fe_item.clone());
        }
    }

    if eligible.is_empty() {
        return root.clone();
    }

    fn rewrite_block(
        block: &StructuredStatement,
        eligible: &HashMap<i32, Arc<SemanticExpression>>,
        local_types: &mut HashMap<i32, TypeConstraint>,
        refined_types: &mut HashMap<i32, TypeConstraint>,
    ) -> StructuredStatement {
        let StructuredStatement::Block {
            statements,
            evidence,
        } = block
        else {
            return block.clone();
        };
        let mut list: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        for stmt in statements.iter() {
            // 删除外层 `copyTarget = default;`
            if let Some(SemanticStatementKind::Assign { target, value }) = semantic_kind_of(stmt) {
                if is_local_with(target, local_id(target).unwrap_or(i32::MIN))
                    && matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "Default")
                {
                    if let Some(id) = local_id(target) {
                        if eligible.contains_key(&id) {
                            continue;
                        }
                    }
                }
            }
            if let StructuredStatement::ForEach {
                item: Some(item),
                body,
                collection,
                evidence: fe_evidence,
                typed_item: typed_flag,
            } = stmt
            {
                if let StructuredStatement::Block {
                    statements: body_stmts,
                    evidence: body_evidence,
                } = &**body
                {
                    if body_stmts.len() >= 2 {
                        if let Some(SemanticStatementKind::Assign { target, .. }) =
                            semantic_kind_of(&body_stmts[0])
                        {
                            if let Some(copy_target_id) = local_id(target) {
                                if let Some(matched_item) = eligible.get(&copy_target_id) {
                                    if local_id(matched_item) == local_id(item) {
                                        // 用 foreach 的 item 局部（类型统一为 copyTarget 的托管值类型）替换体中全部 copyTarget 引用，删掉首句赋值。
                                        let copy_type = local_types
                                            .get(&copy_target_id)
                                            .cloned()
                                            .unwrap_or_else(|| target.ty.clone());
                                        let mut typed_item = (**item).clone();
                                        typed_item.ty = copy_type.clone();
                                        let typed_item_arc = Arc::new(typed_item);
                                        if let Some(item_id) = local_id(item) {
                                            local_types.insert(item_id, copy_type.clone());
                                            refined_types.insert(item_id, copy_type);
                                        }
                                        let tail = StructuredStatement::Block {
                                            statements: Arc::from(body_stmts[1..].to_vec()),
                                            evidence: body_evidence.clone(),
                                        };
                                        let replaced_tail = rewrite_all_expressions(
                                            &tail,
                                            &|expr: Arc<SemanticExpression>| {
                                                if is_local_with(&expr, copy_target_id) {
                                                    let mut replacement = (*typed_item_arc).clone();
                                                    replacement.evidence = expr.evidence.clone();
                                                    Arc::new(replacement)
                                                } else {
                                                    expr
                                                }
                                            },
                                        );
                                        let rewritten_tail = rewrite_block(
                                            &replaced_tail,
                                            eligible,
                                            local_types,
                                            refined_types,
                                        );
                                        list.push(StructuredStatement::ForEach {
                                            item: Some(typed_item_arc),
                                            collection: collection.clone(),
                                            body: Box::new(rewritten_tail),
                                            evidence: fe_evidence.clone(),
                                            typed_item: *typed_flag,
                                        });
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            list.push(map_child_blocks(stmt, &mut |child| {
                rewrite_block(child, eligible, local_types, refined_types)
            }));
        }
        StructuredStatement::Block {
            statements: Arc::from(list),
            evidence: evidence.clone(),
        }
    }

    rewrite_block(root, &eligible, local_types, refined_types)
}

fn fold_fgs_copy_block_recursive(
    block: &StructuredStatement,
    local_types: &mut HashMap<i32, TypeConstraint>,
    refined_types: &mut HashMap<i32, TypeConstraint>,
    enum_members: Option<&dyn IEnumMemberNamer>,
    instance_fields: Option<&dyn IInstanceFieldLookup>,
    signatures: Option<&dyn IMethodSignatureLookup>,
    is_value_type: Option<&dyn Fn(&TypeKey) -> Option<bool>>,
    sizeof_locals: &HashMap<i32, TypeKey>,
    for_each_items: &HashMap<i32, SemanticExpression>,
) -> (StructuredStatement, bool) {
    let StructuredStatement::Block {
        statements,
        evidence,
    } = block
    else {
        return (block.clone(), false);
    };
    let mut any_changed = false;
    let mut stmts: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
    for raw in statements.iter() {
        let raw_clone = raw.clone();
        // MapChildBlocks with a capturing closure: fold each child block.
        let mapped = map_child_blocks(&raw_clone, &mut |child| {
            let (sub, sub_changed) = fold_fgs_copy_block_recursive(
                child,
                local_types,
                refined_types,
                enum_members,
                instance_fields,
                signatures,
                is_value_type,
                sizeof_locals,
                for_each_items,
            );
            if sub_changed {
                any_changed = true;
            }
            sub
        });
        stmts.push(mapped);
    }

    let mut changed = any_changed;
    let mut output: Vec<StructuredStatement> = Vec::with_capacity(stmts.len());
    let mut i = 0usize;
    while i < stmts.len() {
        // 模式 1：CopyBlockUnaligned(tmpBuf, src, size1); CopyBlockUnaligned(dstLocal, tmpBuf, size2);
        // 其中 dstLocal 是托管值类型局部（如 KeyValuePair<TKey, TValue>），tmpBuf 是临时动态栈地址局部
        if i + 1 < stmts.len() {
            if let (Some((dst1, src1, size1, _ev1)), Some((dst2, src2, size2, ev2))) = (
                try_match_copy_block(&stmts[i]),
                try_match_copy_block(&stmts[i + 1]),
            ) {
                let tmp_buf1 = unwrap_single_cast_or_address_of(&dst1);
                let tmp_buf2 = unwrap_single_cast_or_address_of(&src2);
                if let (
                    SemanticExpressionKind::Local { id: id1, .. },
                    SemanticExpressionKind::Local { id: id2, .. },
                ) = (&tmp_buf1.kind, &tmp_buf2.kind)
                {
                    if id1 == id2 {
                        if let Some((target, target_key)) =
                            try_extract_copy_target(&dst2, local_types, enum_members)
                        {
                            if matches_target_byte_size(
                                &size1,
                                &target_key,
                                sizeof_locals,
                                instance_fields,
                            ) && matches_target_byte_size(
                                &size2,
                                &target_key,
                                sizeof_locals,
                                instance_fields,
                            ) {
                                if let Some(unwrapped_src) = try_extract_compatible_copy_source(
                                    &src1,
                                    &target_key,
                                    local_types,
                                    for_each_items,
                                    signatures,
                                    is_value_type,
                                ) {
                                    try_record_refined_type(
                                        &target,
                                        &unwrapped_src,
                                        local_types,
                                        refined_types,
                                    );
                                    output.push(StructuredStatement::Semantic {
                                        statement: SemanticStatement {
                                            kind: SemanticStatementKind::Assign {
                                                target: Arc::new(target.clone()),
                                                value: Arc::new(unwrapped_src),
                                            },
                                            evidence: ev2.clone(),
                                        },
                                        evidence: ev2.clone(),
                                    });
                                    changed = true;
                                    i += 2;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }
        }

        // 模式 2：单条 CopyBlockUnaligned(dstLocal, src, size)
        if let Some((s_dst, s_src, s_size, s_ev)) = try_match_copy_block(&stmts[i]) {
            if let Some((direct_target, direct_key)) =
                try_extract_copy_target(&s_dst, local_types, enum_members)
            {
                if matches_target_byte_size(
                    &s_size,
                    &direct_key,
                    sizeof_locals,
                    instance_fields,
                ) {
                    if let Some(unwrapped_src) = try_extract_compatible_copy_source(
                        &s_src,
                        &direct_key,
                        local_types,
                        for_each_items,
                        signatures,
                        is_value_type,
                    ) {
                        try_record_refined_type(
                            &direct_target,
                            &unwrapped_src,
                            local_types,
                            refined_types,
                        );
                        output.push(StructuredStatement::Semantic {
                            statement: SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: Arc::new(direct_target.clone()),
                                    value: Arc::new(unwrapped_src),
                                },
                                evidence: s_ev.clone(),
                            },
                            evidence: s_ev.clone(),
                        });
                        changed = true;
                        i += 1;
                        continue;
                    }
                }
            }
        }

        // 模式 3：InitBlockUnaligned(dstLocal, 0, size) → dstLocal = default;
        if let Some((z_dst, z_size, z_ev)) = try_match_init_block_zero(&stmts[i]) {
            if let Some((zero_target, zero_key)) =
                try_extract_copy_target(&z_dst, local_types, enum_members)
            {
                if matches_target_byte_size(
                    &z_size,
                    &zero_key,
                    sizeof_locals,
                    instance_fields,
                ) {
                    let default_expr = SemanticExpression::new(
                        SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                            name: Arc::from("Default"),
                            arguments: Arc::from(Vec::<SemanticExpression>::new()),
                            access: None,
                            is_slot_address: false,
                            access_width: 0,
                            structure_return: None,
                            calls_resolved_method: false,
                            float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                            argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                            usage_method: None,
                            usage_field: None,
                        },
                        zero_target.ty.clone(),
                        z_ev.clone(),
                    );
                    output.push(StructuredStatement::Semantic {
                        statement: SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: Arc::new(zero_target.clone()),
                                value: Arc::new(default_expr),
                            },
                            evidence: z_ev.clone(),
                        },
                        evidence: z_ev.clone(),
                    });
                    changed = true;
                    i += 1;
                    continue;
                }
            }
        }

        output.push(stmts[i].clone());
        i += 1;
    }

    // 若前一条语句把虚假的指针算术赋给托管值类型局部（如 KeyValuePair kv = num6 - num4 - num5;，
    // 含 Binary("+/-") 与 RuntimeIntrinsic("ptr.add"/"ptr.subtract")），且紧跟一句把它清零（kv = default;），
    // 则去掉虚假指针算术初始化，只留 kv = default;。
    let mut deduped: Vec<StructuredStatement> = Vec::with_capacity(output.len());
    for k in 0..output.len() {
        if k + 1 < output.len() {
            let mut skip = false;
            if let Some(SemanticStatementKind::Assign {
                target: ptr_target,
                value: ptr_val,
            }) = semantic_kind_of(&output[k])
            {
                if is_pointer_offset_expression(ptr_val)
                    && is_managed_value_local(ptr_target, local_types, enum_members).is_some()
                {
                    if let Some(SemanticStatementKind::Assign {
                        target: next_target,
                        value: next_val,
                    }) = semantic_kind_of(&output[k + 1])
                    {
                        if matches!(&next_val.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "Default")
                            && local_id(next_target) == local_id(ptr_target)
                            && local_id(ptr_target).is_some()
                        {
                            changed = true;
                            skip = true;
                        }
                    }
                }
            }
            if skip {
                continue;
            }
        }
        deduped.push(output[k].clone());
    }

    if changed {
        (
            StructuredStatement::Block {
                statements: Arc::from(deduped),
                evidence: evidence.clone(),
            },
            true,
        )
    } else {
        (block.clone(), false)
    }
}

fn cleanup_dead_fgs_alloca_locals(
    root: &StructuredStatement,
    local_types: &HashMap<i32, TypeConstraint>,
    abi: TargetAbiSpecInfo,
) -> StructuredStatement {
    // 仅在方法内实际存在 FGS 动态 alloca 标志（sizeof 或目标 ABI 栈对齐掩码）时启用，防止误触普通代码。
    if !has_fgs_alloca_marker(root, abi) {
        return root.clone();
    }

    // 识别动态 alloca 算术局部（sizeof(...)、0 - N、sp - N、((long)(uint)x + 15) & 0x1FFFFFFF0、alloca - alignedSize）
    // 仅当整个方法内该局部只被其它死 alloca 局部或死 store.unknown/store.compound 引用（无任何读/调用/返回）时，迭代删除。
    let mut current = root.clone();
    for _round in 0..8 {
        let mut alloca_defs: HashSet<i32> = HashSet::new();
        let mut all_def_counts: HashMap<i32, i32> = HashMap::new();
        for stmt in StructuredExpressionWalk::semantics(&current) {
            if let SemanticStatementKind::Assign { target, value } = &stmt.kind {
                if let Some(target_id) = local_id(target) {
                    *all_def_counts.entry(target_id).or_insert(0) += 1;
                    if is_fgs_alloca_arithmetic(value, &alloca_defs, abi) {
                        alloca_defs.insert(target_id);
                    }
                }
            }
        }

        // 多遍扩展依赖集合（如 num6 = num - aligned - num4 - num5）
        let mut grew = true;
        while grew {
            grew = false;
            for stmt in StructuredExpressionWalk::semantics(&current) {
                if let SemanticStatementKind::Assign { target, value } = &stmt.kind {
                    if let Some(target_id) = local_id(target) {
                        let single_def = all_def_counts.get(&target_id).copied().unwrap_or(0) == 1;
                        if single_def
                            && !alloca_defs.contains(&target_id)
                            && is_fgs_alloca_arithmetic(value, &alloca_defs, abi)
                        {
                            alloca_defs.insert(target_id);
                            grew = true;
                        }
                    }
                }
            }
        }

        if alloca_defs.is_empty() {
            break;
        }

        // 找出被任何非死语句（非 alloca 定义、非死 store.unknown/store.compound 到 alloca 基址）读取的局部
        let mut live_locals: HashSet<i32> = HashSet::new();
        for stmt in StructuredExpressionWalk::semantics(&current) {
            if let SemanticStatementKind::Assign { target, .. } = &stmt.kind {
                if let Some(id) = local_id(target) {
                    if alloca_defs.contains(&id) {
                        continue;
                    }
                }
            }
            if let SemanticStatementKind::StoreIntrinsic {
                name, arguments, ..
            } = &stmt.kind
            {
                if matches!(name.as_ref(), "store.unknown" | "store.compound")
                    && is_store_solely_over_alloca_locals(arguments, &alloca_defs, abi)
                {
                    continue;
                }
            }
            for expr in SemanticExpressionWalk::all_statement(&stmt) {
                if let Some(id) = local_id(&expr) {
                    live_locals.insert(id);
                }
            }
        }

        // Also check non-semantic structured statement conditions / foreach collections / switch selectors / for loops
        collect_structured_header_locals(&current, &mut live_locals);

        // 闭包反向传播活跃性（活局部依赖的 alloca 局部也是活的）
        let mut live_grew = true;
        while live_grew {
            live_grew = false;
            for stmt in StructuredExpressionWalk::semantics(&current) {
                if let SemanticStatementKind::Assign { target, value } = &stmt.kind {
                    if let Some(id) = local_id(target) {
                        if live_locals.contains(&id) {
                            for expr in SemanticExpressionWalk::all(Some(value)) {
                                if let Some(dep) = local_id(&expr) {
                                    if live_locals.insert(dep) {
                                        live_grew = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let dead_allocas: HashSet<i32> = alloca_defs
            .iter()
            .filter(|id| !live_locals.contains(*id))
            .copied()
            .collect();
        if dead_allocas.is_empty() {
            break;
        }

        let (next, removed_any) = remove_dead_alloca_statements(&current, &dead_allocas, abi);
        if !removed_any {
            break;
        }
        current = next;
    }
    let _ = local_types;
    current
}

fn is_stack_alignment_mask(mask: i64, abi: TargetAbiSpecInfo) -> bool {
    matches_alignment_mask(
        mask,
        abi.stack_alignment_bytes,
        abi.pointer_size,
    )
}

fn matches_alignment_mask(mask: i64, stack_alignment_bytes: i32, pointer_size: i32) -> bool {
    let align = stack_alignment_bytes.max(1) as u64;
    if (align & (align - 1)) != 0 {
        return false;
    }

    if mask == -(align as i64) {
        return true;
    }

    let low32_mask = (0xFFFF_FFFFu64 & !(align - 1)) as i64;
    if mask == low32_mask {
        return true;
    }

    if pointer_size == 8 {
        let arm64_mask = (0x1_FFFF_FFFFu64 & !(align - 1)) as i64;
        if mask == arm64_mask {
            return true;
        }
    }

    false
}

fn has_fgs_alloca_marker(root: &StructuredStatement, abi: TargetAbiSpecInfo) -> bool {
    for stmt in StructuredExpressionWalk::semantics(root) {
        for expr in SemanticExpressionWalk::all_statement(&stmt) {
            if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expr.kind {
                if matches!(name.as_ref(), "sizeof" | "SizeOf" | "runtime.sizeof") {
                    return true;
                }
            }
            if let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &expr.kind
            {
                if operator.as_ref() == "&" {
                    if SemanticConstants::try_int64(right)
                        .is_some_and(|mask| is_stack_alignment_mask(mask, abi))
                        || SemanticConstants::try_int64(left)
                            .is_some_and(|mask| is_stack_alignment_mask(mask, abi))
                    {
                        return true;
                    }
                }
            }
        }
    }
    false
}

fn is_zero_or_default_base(expr: &SemanticExpression) -> bool {
    let unwrapped = unwrap_trivial_cast(expr);
    matches!(&unwrapped.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "Default" | "Uninitialized"))
        || SemanticConstants::try_int64(&unwrapped).is_some_and(|z| z == 0)
}

fn is_pointer_offset_expression(expr: &SemanticExpression) -> bool {
    let unwrapped = unwrap_trivial_cast(expr);
    matches!(&unwrapped.kind, SemanticExpressionKind::Binary { operator, .. } if matches!(operator.as_ref(), "-" | "+"))
        || matches!(&unwrapped.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "ptr.add" | "ptr.subtract"))
}

fn is_fgs_alloca_arithmetic(
    expr: &SemanticExpression,
    known_alloca_locals: &HashSet<i32>,
    abi: TargetAbiSpecInfo,
) -> bool {
    match &expr.kind {
        SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if matches!(name.as_ref(), "sizeof" | "SizeOf" | "runtime.sizeof") =>
        {
            true
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if matches!(name.as_ref(), "ptr.add" | "ptr.subtract") && arguments.len() == 2 => {
            if is_zero_or_default_base(&arguments[0])
                && SemanticConstants::try_int64(&arguments[1]).is_some()
            {
                return true;
            }
            is_alloca_atom(&arguments[0], known_alloca_locals, abi)
                && is_alloca_atom(&arguments[1], known_alloca_locals, abi)
        }
        SemanticExpressionKind::Unary { operator, operand }
            if matches!(
                operator.as_ref(),
                "cast" | "zero_extend" | "sign_extend" | "truncate" | "zext" | "sext" | "trunc"
            ) =>
        {
            is_fgs_alloca_arithmetic(operand, known_alloca_locals, abi)
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "&" => {
            SemanticConstants::try_int64(right).is_some_and(|mask| is_stack_alignment_mask(mask, abi))
                || SemanticConstants::try_int64(left)
                    .is_some_and(|mask| is_stack_alignment_mask(mask, abi))
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(operator.as_ref(), "-" | "+")
            && is_zero_or_default_base(left)
            && SemanticConstants::try_int64(right).is_some() =>
        {
            true
        }
        SemanticExpressionKind::Binary { left, right, .. } => {
            is_alloca_atom(left, known_alloca_locals, abi)
                && is_alloca_atom(right, known_alloca_locals, abi)
        }
        SemanticExpressionKind::Local { id, .. } => known_alloca_locals.contains(id),
        _ => false,
    }
}

fn is_alloca_atom(
    expr: &SemanticExpression,
    known_alloca_locals: &HashSet<i32>,
    abi: TargetAbiSpecInfo,
) -> bool {
    matches!(expr.kind, SemanticExpressionKind::Constant { .. })
        || matches!(&expr.kind, SemanticExpressionKind::Local { id, .. } if known_alloca_locals.contains(id))
        || is_fgs_alloca_arithmetic(expr, known_alloca_locals, abi)
}

fn is_store_solely_over_alloca_locals(
    arguments: &[SemanticExpression],
    alloca_defs: &HashSet<i32>,
    abi: TargetAbiSpecInfo,
) -> bool {
    let mut saw_alloca = false;
    for arg in arguments {
        if matches!(arg.kind, SemanticExpressionKind::Constant { .. }) {
            continue;
        }
        if let SemanticExpressionKind::Local { id, .. } = &arg.kind {
            if alloca_defs.contains(id) {
                saw_alloca = true;
                continue;
            }
        }
        if is_fgs_alloca_arithmetic(arg, alloca_defs, abi) {
            saw_alloca = true;
            continue;
        }
        return false;
    }
    saw_alloca
}

/// 仅返回当前结构化控制流节点自身的头部表达式（条件、集合、选择子、for 头、catch 过滤器等），
/// 绝不递归进入子块，也不包含 `StructuredStatement.Semantic` 内部表达式。
pub(crate) fn header_expressions_only(
    statement: &StructuredStatement,
) -> Vec<Arc<SemanticExpression>> {
    let mut out: Vec<Arc<SemanticExpression>> = Vec::new();
    match statement {
        StructuredStatement::If { condition, .. } => out.push(condition.clone()),
        StructuredStatement::While { condition, .. } => out.push(condition.clone()),
        StructuredStatement::DoWhile { condition, .. } => out.push(condition.clone()),
        StructuredStatement::For {
            initializer,
            extra_initializers,
            condition,
            iterator,
            extra_iterators,
            ..
        } => {
            out.extend(SemanticExpressionWalk::roots(initializer));
            for extra in extra_initializers.iter() {
                out.extend(SemanticExpressionWalk::roots(extra));
            }
            out.push(condition.clone());
            out.extend(SemanticExpressionWalk::roots(iterator));
            for extra in extra_iterators.iter() {
                out.extend(SemanticExpressionWalk::roots(extra));
            }
        }
        StructuredStatement::ForEach {
            item, collection, ..
        } => {
            if let Some(item) = item {
                out.push(item.clone());
            }
            out.push(collection.clone());
        }
        StructuredStatement::Using {
            resource,
            initializer,
            ..
        } => {
            out.push(resource.clone());
            out.push(initializer.clone());
        }
        StructuredStatement::GotoCase { case_value, .. } => {
            if let Some(label) = case_value {
                out.push(label.clone());
            }
        }
        StructuredStatement::Switch {
            selector, cases, ..
        } => {
            out.push(selector.clone());
            for case in cases.iter() {
                if let StructuredStatement::SwitchCase { matches, .. } = case {
                    for matched in matches.iter() {
                        out.push(Arc::new(matched.clone()));
                    }
                }
            }
        }
        StructuredStatement::Try { .. } => {
            for clause in statement.try_all_catches() {
                if let Some(ex) = &clause.exception {
                    out.push(ex.clone());
                }
                if let Some(filter) = &clause.filter {
                    out.push(filter.clone());
                }
            }
        }
        _ => {}
    }
    out
}

fn collect_structured_header_locals(statement: &StructuredStatement, live: &mut HashSet<i32>) {
    for expr in header_expressions_only(statement) {
        for sub in SemanticExpressionWalk::all(Some(&expr)) {
            if let Some(id) = local_id(&sub) {
                live.insert(id);
            }
        }
    }
    match statement {
        StructuredStatement::Block { statements, .. } => {
            for s in statements.iter() {
                collect_structured_header_locals(s, live);
            }
        }
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            collect_structured_header_locals(then, live);
            if let Some(else_block) = otherwise {
                collect_structured_header_locals(else_block, live);
            }
        }
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::For { body, .. }
        | StructuredStatement::ForEach { body, .. }
        | StructuredStatement::Using { body, .. } => {
            collect_structured_header_locals(body, live);
        }
        StructuredStatement::Switch { cases, default, .. } => {
            for case in cases.iter() {
                if let StructuredStatement::SwitchCase { body, .. } = case {
                    collect_structured_header_locals(body, live);
                }
            }
            collect_structured_header_locals(default, live);
        }
        StructuredStatement::Try { .. } => {
            if let StructuredStatement::Try { body, .. } = statement {
                collect_structured_header_locals(body, live);
            }
            for clause in statement.try_all_catches() {
                collect_structured_header_locals(&clause.body, live);
            }
            if let Some(fin) = statement.try_effective_finally() {
                collect_structured_header_locals(&fin, live);
            }
        }
        _ => {}
    }
}

fn remove_dead_alloca_statements(
    block: &StructuredStatement,
    dead_allocas: &HashSet<i32>,
    abi: TargetAbiSpecInfo,
) -> (StructuredStatement, bool) {
    let StructuredStatement::Block {
        statements,
        evidence,
    } = block
    else {
        return (block.clone(), false);
    };
    let mut removed_any = false;
    let mut kept: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
    for stmt in statements.iter() {
        if let Some(SemanticStatementKind::Assign { target, .. }) = semantic_kind_of(stmt) {
            if let Some(id) = local_id(target) {
                if dead_allocas.contains(&id) {
                    removed_any = true;
                    continue;
                }
            }
        }
        if let Some(SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        }) = semantic_kind_of(stmt)
        {
            if matches!(name.as_ref(), "store.unknown" | "store.compound")
                && is_store_solely_over_alloca_locals(arguments, dead_allocas, abi)
            {
                removed_any = true;
                continue;
            }
        }
        let mut sub_removed = false;
        let mapped = map_child_blocks(stmt, &mut |child| {
            let (next_child, r) = remove_dead_alloca_statements(child, dead_allocas, abi);
            if r {
                sub_removed = true;
            }
            next_child
        });
        if sub_removed {
            removed_any = true;
        }
        kept.push(mapped);
    }
    if removed_any {
        (
            StructuredStatement::Block {
                statements: Arc::from(kept),
                evidence: evidence.clone(),
            },
            true,
        )
    } else {
        (block.clone(), false)
    }
}

fn try_match_copy_block(
    stmt: &StructuredStatement,
) -> Option<(
    SemanticExpression,
    SemanticExpression,
    SemanticExpression,
    EvidenceSet,
)> {
    let SemanticStatementKind::Expression { value } = semantic_kind_of(stmt)? else {
        return None;
    };
    let SemanticExpressionKind::Call {
        method: Some(key),
        arguments,
        ..
    } = &value.kind
    else {
        return None;
    };
    if matches!(key.name.as_ref(), "CopyBlockUnaligned" | "CopyBlock") && arguments.len() == 3 {
        return Some((
            arguments[0].clone(),
            arguments[1].clone(),
            arguments[2].clone(),
            semantic_evidence_of(stmt),
        ));
    }
    None
}

fn try_match_init_block_zero(
    stmt: &StructuredStatement,
) -> Option<(SemanticExpression, SemanticExpression, EvidenceSet)> {
    let SemanticStatementKind::Expression { value } = semantic_kind_of(stmt)? else {
        return None;
    };
    let SemanticExpressionKind::Call {
        method: Some(key),
        arguments,
        ..
    } = &value.kind
    else {
        return None;
    };
    if matches!(key.name.as_ref(), "InitBlockUnaligned" | "InitBlock")
        && arguments.len() == 3
        && SemanticConstants::try_int64(&unwrap_trivial_cast(&arguments[1]))
            .is_some_and(|fill| fill == 0)
    {
        return Some((
            arguments[0].clone(),
            arguments[2].clone(),
            semantic_evidence_of(stmt),
        ));
    }
    None
}

fn collect_single_def_size_of_locals(root: &StructuredStatement) -> HashMap<i32, TypeKey> {
    let mut counts: HashMap<i32, i32> = HashMap::new();
    let mut sizes: HashMap<i32, TypeKey> = HashMap::new();
    for stmt in StructuredExpressionWalk::semantics(root) {
        if let SemanticStatementKind::Assign { target, value } = &stmt.kind {
            if let Some(target_id) = local_id(target) {
                *counts.entry(target_id).or_insert(0) += 1;
                if let Some(size_key) = try_extract_size_of_type_key(value) {
                    sizes.insert(target_id, size_key);
                }
            }
        }
    }
    sizes
        .into_iter()
        .filter(|(id, _)| counts.get(id).copied().unwrap_or(0) == 1)
        .collect()
}

fn collect_for_each_item_collections(root: &StructuredStatement) -> HashMap<i32, SemanticExpression> {
    fn scan(stmt: &StructuredStatement, result: &mut HashMap<i32, SemanticExpression>) {
        if let StructuredStatement::ForEach {
            item: Some(fe_item),
            collection,
            ..
        } = stmt
        {
            if let Some(id) = local_id(fe_item) {
                result.entry(id).or_insert_with(|| (**collection).clone());
            }
        }
        for child in child_blocks_of(stmt) {
            if let StructuredStatement::Block { statements, .. } = &child {
                for s in statements.iter() {
                    scan(s, result);
                }
            }
        }
    }
    let mut result = HashMap::new();
    scan(root, &mut result);
    result
}

fn try_extract_size_of_type_key(expr: &SemanticExpression) -> Option<TypeKey> {
    let unwrapped = unwrap_trivial_cast(expr);
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &unwrapped.kind
    else {
        return None;
    };
    if !matches!(name.as_ref(), "sizeof" | "SizeOf" | "runtime.sizeof") || arguments.len() != 1 {
        return None;
    }

    let arg = &arguments[0];
    if let SemanticExpressionKind::Constant {
        value: ConstValue::Type(constant_key),
        ..
    } = &arg.kind
    {
        return Some(constant_key.clone());
    }

    if let SemanticExpressionKind::RuntimeIntrinsic {
        name: arg_name, ..
    } = &arg.kind
    {
        if let TypeConstraint::ManagedValue { ty, .. } = &arg.ty {
            return Some(ty.clone());
        }

        if let TypeConstraint::ManagedReference { ty: Some(rt), .. } = &arg.ty {
            if rt.name.as_ref() != "Type" {
                return Some(rt.clone());
            }
        }

        let prefix = if arg_name.starts_with("metadata.type:") {
            Some("metadata.type:")
        } else if arg_name.starts_with("typeof:") {
            Some("typeof:")
        } else {
            None
        };
        if let Some(prefix) = prefix {
            let raw = &arg_name[prefix.len()..];
            let (asm, full_name) = match raw.find(':') {
                Some(colon) if colon > 0 => {
                    let full = if colon + 1 < raw.len() {
                        &raw[colon + 1..]
                    } else {
                        raw
                    };
                    (&raw[..colon], full)
                }
                _ => ("", raw),
            };
            if !full_name.is_empty() {
                let (ns, type_name) = match full_name.rfind('.') {
                    Some(dot) if dot > 0 => (&full_name[..dot], &full_name[dot + 1..]),
                    _ => ("", full_name),
                };
                return Some(TypeKey::new(asm, ns, type_name));
            }
        }
    }

    None
}

fn matches_target_byte_size(
    size_expr: &SemanticExpression,
    target_key: &TypeKey,
    sizeof_locals: &HashMap<i32, TypeKey>,
    instance_fields: Option<&dyn IInstanceFieldLookup>,
) -> bool {
    if let Some(intrinsic_size_key) = try_extract_size_of_type_key(size_expr) {
        return is_compatible_managed_value_key(target_key, &intrinsic_size_key);
    }

    let unwrapped = unwrap_trivial_cast(size_expr);

    if let SemanticExpressionKind::Local { id, .. } = &unwrapped.kind {
        if let Some(local_size_key) = sizeof_locals.get(id) {
            return is_compatible_managed_value_key(target_key, local_size_key);
        }
    }

    if let Some(bytes) = SemanticConstants::try_int64(&unwrapped) {
        if bytes > 0 {
            if let Some(expected_size) = instance_fields
                .and_then(|fields| fields.unboxed_instance_size(target_key, None))
                .filter(|size| *size > 0)
            {
                return bytes == expected_size as i64;
            }

            if let Some(primitive_size) = try_known_primitive_size(target_key) {
                return bytes == primitive_size as i64;
            }
        }
    }

    false
}

fn try_known_primitive_size(key: &TypeKey) -> Option<i32> {
    if key.namespace.as_ref() == "System" && !key.is_constructed() {
        let size = match key.name.as_ref() {
            "Boolean" | "Byte" | "SByte" => 1,
            "Int16" | "UInt16" | "Char" => 2,
            "Int32" | "UInt32" | "Single" => 4,
            "Int64" | "UInt64" | "Double" => 8,
            "Decimal" | "Guid" => 16,
            _ => 0,
        };
        if size > 0 {
            return Some(size);
        }
    }
    None
}

fn is_managed_value_local(
    local: &SemanticExpression,
    local_types: &HashMap<i32, TypeConstraint>,
    enum_members: Option<&dyn IEnumMemberNamer>,
) -> Option<TypeKey> {
    let ty = match &local.kind {
        SemanticExpressionKind::Local { id, .. } => local_types
            .get(id)
            .cloned()
            .unwrap_or_else(|| local.ty.clone()),
        _ => local.ty.clone(),
    };
    if let TypeConstraint::ManagedValue { ty: tk, .. } = &ty {
        if tk.full_name() != "System.Void" && !enum_members.is_some_and(|e| e.is_enum(tk)) {
            return Some(tk.clone());
        }
    }
    None
}

fn unwrap_single_cast_or_address_of(expr: &SemanticExpression) -> SemanticExpression {
    match &expr.kind {
        SemanticExpressionKind::AddressOf { target } => (**target).clone(),
        SemanticExpressionKind::Unary { operator, operand }
            if matches!(operator.as_ref(), "cast" | "bitcast") =>
        {
            (**operand).clone()
        }
        _ => expr.clone(),
    }
}

fn try_extract_copy_target(
    raw_dst: &SemanticExpression,
    local_types: &HashMap<i32, TypeConstraint>,
    enum_members: Option<&dyn IEnumMemberNamer>,
) -> Option<(SemanticExpression, TypeKey)> {
    let inner = unwrap_single_cast_or_address_of(raw_dst);
    if let SemanticExpressionKind::Local { .. } = &inner.kind {
        if let Some(target_key) = is_managed_value_local(&inner, local_types, enum_members) {
            return Some((inner, target_key));
        }
    }
    None
}

fn query_is_value_type(
    is_value_type: Option<&dyn Fn(&TypeKey) -> Option<bool>>,
    key: &TypeKey,
) -> Option<bool> {
    match is_value_type {
        Some(query) => query(key),
        None => CSharpCoercion::is_value_type(key),
    }
}

fn try_extract_compatible_copy_source(
    raw_src: &SemanticExpression,
    target_key: &TypeKey,
    local_types: &HashMap<i32, TypeConstraint>,
    for_each_items: &HashMap<i32, SemanticExpression>,
    signatures: Option<&dyn IMethodSignatureLookup>,
    is_value_type: Option<&dyn Fn(&TypeKey) -> Option<bool>>,
) -> Option<SemanticExpression> {
    let inner = unwrap_single_cast_or_address_of(raw_src);
    if let SemanticExpressionKind::Local { id: sl_id, .. } = &inner.kind {
        if let Some(collection) = for_each_items.get(sl_id) {
            if let Some(elem_type) = try_resolve_collection_element_type(
                collection,
                local_types,
                signatures,
                is_value_type,
            ) {
                if let Some(elem_key) = try_extract_managed_value_key(&elem_type) {
                    if is_compatible_managed_value_key(target_key, &elem_key) {
                        return Some(inner);
                    }
                }
                return None;
            }

            // 无法解析集合元素类型：仅当循环变量自身已确认是兼容的 ManagedValue 时才放行
            let item_type = local_types
                .get(sl_id)
                .cloned()
                .unwrap_or_else(|| inner.ty.clone());
            if let Some(item_key) = try_extract_managed_value_key(&item_type) {
                if is_compatible_managed_value_key(target_key, &item_key) {
                    return Some(inner);
                }
            }
            return None;
        }
    }

    let inner_type = match &inner.kind {
        SemanticExpressionKind::Local { id, .. } => local_types
            .get(id)
            .cloned()
            .unwrap_or_else(|| inner.ty.clone()),
        _ => inner.ty.clone(),
    };

    let is_value_source = matches!(
        &inner.kind,
        SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Call { .. }
            | SemanticExpressionKind::Field { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::ArrayElement { .. }
    );

    if is_value_source {
        if let TypeConstraint::ManagedValue { ty: val_key, .. } = &inner_type {
            if is_compatible_managed_value_key(target_key, val_key) {
                return Some(inner);
            }
        }

        if let TypeConstraint::ManagedByRef {
            ty: Some(by_ref_key),
            ..
        } = &inner_type
        {
            if is_compatible_managed_value_key(target_key, by_ref_key) {
                return Some(inner);
            }
        }
    }

    None
}

fn try_extract_managed_value_key(ty: &TypeConstraint) -> Option<TypeKey> {
    match ty {
        TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
        _ => None,
    }
}

fn is_compatible_managed_value_key(target_key: &TypeKey, source_key: &TypeKey) -> bool {
    if !TypeKey::same_definition(target_key, source_key) {
        return false;
    }

    if target_key.is_constructed()
        && source_key.is_constructed()
        && target_key.arguments().len() == source_key.arguments().len()
    {
        for (t_arg, s_arg) in target_key
            .arguments()
            .iter()
            .zip(source_key.arguments().iter())
        {
            if is_erased_or_generic_arg(t_arg) || is_erased_or_generic_arg(s_arg) {
                continue;
            }
            if !is_compatible_managed_value_key(t_arg, s_arg) {
                return false;
            }
        }
    }

    true
}

fn is_erased_or_generic_arg(arg: &TypeKey) -> bool {
    (arg.namespace.as_ref() == "System" && arg.name.as_ref() == "Object")
        || arg.name.as_ref() == ANY_TYPE_NAME
        || arg.name.as_ref() == STRUCT_TYPE_NAME
        || (arg.namespace.is_empty() && arg.assembly.is_empty() && arg.arguments().is_empty())
}

fn is_for_each_collection_compatible_with_copy_target(
    collection: &SemanticExpression,
    item: Option<&SemanticExpression>,
    copy_key: &TypeKey,
    local_types: &HashMap<i32, TypeConstraint>,
    signatures: Option<&dyn IMethodSignatureLookup>,
    is_value_type: Option<&dyn Fn(&TypeKey) -> Option<bool>>,
) -> bool {
    if let Some(elem_type) =
        try_resolve_collection_element_type(collection, local_types, signatures, is_value_type)
    {
        return try_extract_managed_value_key(&elem_type)
            .is_some_and(|elem_key| is_compatible_managed_value_key(copy_key, &elem_key));
    }

    let Some(item) = item else {
        return false;
    };
    let item_type = match &item.kind {
        SemanticExpressionKind::Local { id, .. } => local_types
            .get(id)
            .cloned()
            .unwrap_or_else(|| item.ty.clone()),
        _ => item.ty.clone(),
    };
    try_extract_managed_value_key(&item_type)
        .is_some_and(|item_key| is_compatible_managed_value_key(copy_key, &item_key))
}

fn try_resolve_collection_element_type(
    collection: &SemanticExpression,
    local_types: &HashMap<i32, TypeConstraint>,
    signatures: Option<&dyn IMethodSignatureLookup>,
    is_value_type: Option<&dyn Fn(&TypeKey) -> Option<bool>>,
) -> Option<TypeConstraint> {
    let collection_type = match &collection.kind {
        SemanticExpressionKind::Local { id, .. } => local_types
            .get(id)
            .cloned()
            .unwrap_or_else(|| collection.ty.clone()),
        _ => collection.ty.clone(),
    };
    let evidence = &collection.evidence;

    let query = |key: &TypeKey| query_is_value_type(is_value_type, key);
    if let Some(array_elem) =
        ManagedArrayType::try_element_with(&collection_type, Some(&query))
    {
        return Some(array_elem);
    }

    let col_key = match &collection_type {
        TypeConstraint::ManagedReference { ty: Some(rk), .. } => rk.clone(),
        TypeConstraint::ManagedValue { ty: vk, .. } => vk.clone(),
        _ => return None,
    };
    let key = &col_key;

    if key.full_name() == "System.String" {
        return Some(TypeConstraint::Integer {
            width: 16,
            signedness: Signedness::Unsigned,
            evidence: evidence.clone(),
            is_character: true,
            is_zero_literal: false,
        });
    }

    if key.arguments().len() == 1
        && matches!(
            key.name.as_ref(),
            "List`1"
                | "IList`1"
                | "IEnumerable`1"
                | "ICollection`1"
                | "IReadOnlyList`1"
                | "IReadOnlyCollection`1"
                | "HashSet`1"
                | "Queue`1"
                | "Stack`1"
                | "LinkedList`1"
                | "Span`1"
                | "ReadOnlySpan`1"
                | "Memory`1"
                | "ReadOnlyMemory`1"
                | "ArraySegment`1"
                | "ImmutableArray`1"
                | "ImmutableList`1"
                | "SortedSet`1"
                | "ConcurrentBag`1"
                | "ConcurrentQueue`1"
                | "ConcurrentStack`1"
        )
    {
        return Some(ManagedArrayType::constraint_of_with(
            &key.arguments()[0],
            evidence,
            Some(&query),
        ));
    }

    if key.arguments().len() == 2
        && matches!(
            key.name.as_ref(),
            "Dictionary`2"
                | "IDictionary`2"
                | "IReadOnlyDictionary`2"
                | "SortedDictionary`2"
                | "SortedList`2"
                | "ConcurrentDictionary`2"
        )
    {
        return Some(TypeConstraint::ManagedValue {
            ty: TypeKey::with_generic_arguments(
                "mscorlib.dll",
                "System.Collections.Generic",
                "KeyValuePair`2",
                key.arguments().to_vec(),
            ),
            evidence: evidence.clone(),
        });
    }

    if let Some(signatures) = signatures {
        if let Some(enumerator_type_name) =
            signatures.try_get_return_type(&MethodKey::new(key.clone(), "GetEnumerator"), 0)
        {
            if !enumerator_type_name.is_empty() {
                let enum_key =
                    CSharpTypeRenderer::from_printed_name(&key.assembly, &enumerator_type_name);
                if let Some(current_type_name) = signatures
                    .try_get_return_type(&MethodKey::new(enum_key.clone(), "get_Current"), 0)
                {
                    if !current_type_name.is_empty() {
                        return Some(ManagedArrayType::constraint_of_with(
                            &CSharpTypeRenderer::from_printed_name(
                                &enum_key.assembly,
                                &current_type_name,
                            ),
                            evidence,
                            Some(&query),
                        ));
                    }
                }
            }
        }
    }

    None
}

fn try_record_refined_type(
    target: &SemanticExpression,
    source: &SemanticExpression,
    local_types: &HashMap<i32, TypeConstraint>,
    refined_types: &mut HashMap<i32, TypeConstraint>,
) {
    let Some(target_id) = local_id(target) else {
        return;
    };
    let target_type = local_types
        .get(&target_id)
        .cloned()
        .unwrap_or_else(|| target.ty.clone());
    let source_type = match &source.kind {
        SemanticExpressionKind::Local { id, .. } => local_types
            .get(id)
            .cloned()
            .unwrap_or_else(|| source.ty.clone()),
        _ => source.ty.clone(),
    };
    let (Some(target_key), Some(source_key)) = (
        try_extract_managed_type_key(&target_type),
        try_extract_managed_type_key(&source_type),
    ) else {
        return;
    };
    if !TypeKey::same_definition(&target_key, &source_key) {
        return;
    }
    if has_erased_or_missing_generic_args(&target_key)
        && !has_erased_or_missing_generic_args(&source_key)
    {
        refined_types.insert(target_id, source_type);
    }
}

fn try_extract_managed_type_key(ty: &TypeConstraint) -> Option<TypeKey> {
    match ty {
        TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
        TypeConstraint::ManagedReference { ty: Some(k), .. } => Some(k.clone()),
        _ => None,
    }
}

fn has_erased_or_missing_generic_args(key: &TypeKey) -> bool {
    let open_arity = CSharpNames::open_generic_arity_type(key);
    if open_arity > 0 && key.generic_arguments.is_empty() {
        return true;
    }
    !key.generic_arguments.is_empty()
        && key.generic_arguments.iter().any(|arg| {
            (arg.namespace.as_ref() == "System" && arg.name.as_ref() == "Object")
                || arg.name.as_ref() == ANY_TYPE_NAME
                || arg.name.as_ref() == STRUCT_TYPE_NAME
        })
}

pub(crate) fn apply_refined_local_types(
    block: &StructuredStatement,
    refined_types: &HashMap<i32, TypeConstraint>,
) -> StructuredStatement {
    let updated =
        rewrite_all_expressions(block, &|expr: Arc<SemanticExpression>| match &expr.kind {
            SemanticExpressionKind::Local { id, .. } => {
                if let Some(refined) = refined_types.get(id) {
                    let mut next = (*expr).clone();
                    next.ty = refined.clone();
                    Arc::new(next)
                } else {
                    expr
                }
            }
            SemanticExpressionKind::Field { key, receiver, .. }
                if matches!(
                    receiver.as_deref().map(|r| &r.kind),
                    Some(SemanticExpressionKind::Local { .. })
                ) =>
            {
                let local = receiver.as_ref().unwrap();
                let Some(local_id) = local_id(local) else {
                    return expr;
                };
                let Some(refined) = refined_types.get(&local_id) else {
                    return expr;
                };
                let Some(refined_key) = try_extract_managed_type_key(refined) else {
                    return expr;
                };
                if !TypeKey::same_definition(&key.declaring_type, &refined_key) {
                    return expr;
                }
                let mut next = (*expr).clone();
                if let SemanticExpressionKind::Field { key: next_key, .. } = &mut next.kind {
                    next_key.declaring_type = refined_key;
                }
                Arc::new(next)
            }
            _ => expr,
        });

    // 同步更新 `local = default(T)` 中 Default 节点与局部类型一致，避免 DeclaredMemberCollector 混入旧的 object 占位实参
    fn fix_default_values(
        b: &StructuredStatement,
        refined_types: &HashMap<i32, TypeConstraint>,
    ) -> StructuredStatement {
        let StructuredStatement::Block {
            statements,
            evidence,
        } = b
        else {
            return b.clone();
        };
        let mut changed = false;
        let mut list: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        for stmt in statements.iter() {
            if let Some(SemanticStatementKind::Assign { target, value }) = semantic_kind_of(stmt) {
                if let Some(target_id) = local_id(target) {
                    if let Some(refined) = refined_types.get(&target_id) {
                        if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &value.kind {
                            if name.as_ref() == "Default" {
                                let mut next_stmt = stmt.clone();
                                if let StructuredStatement::Semantic { statement: sem, .. } =
                                    &mut next_stmt
                                {
                                    if let SemanticStatementKind::Assign {
                                        value: new_value, ..
                                    } = &mut sem.kind
                                    {
                                        let mut fixed = (**new_value).clone();
                                        fixed.ty = refined.clone();
                                        *new_value = Arc::new(fixed);
                                    }
                                }
                                list.push(next_stmt);
                                changed = true;
                                continue;
                            }
                        }
                    }
                }
            }
            let mapped =
                map_child_blocks(stmt, &mut |child| fix_default_values(child, refined_types));
            if !structured_same(&mapped, stmt) {
                changed = true;
            }
            list.push(mapped);
        }
        if changed {
            StructuredStatement::Block {
                statements: Arc::from(list),
                evidence: evidence.clone(),
            }
        } else {
            b.clone()
        }
    }

    fix_default_values(&updated, refined_types)
}

// ═══════════════════════════════════════════════════════════════════════════
// 3. Post-Constructor Struct Field/Property Folding
// ═══════════════════════════════════════════════════════════════════════════

pub(crate) fn fold_post_ctor_struct_writes(
    block: &StructuredStatement,
    local_types: &HashMap<i32, TypeConstraint>,
    parameter_names: Option<&dyn IParameterNameLookup>,
    ctor_param_maps_directly_to_field: Option<&dyn Fn(&MethodKey, i32, &str) -> bool>,
) -> StructuredStatement {
    let StructuredStatement::Block {
        statements,
        evidence,
    } = block
    else {
        return block.clone();
    };
    let mut changed = false;
    let mut mapped_list: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
    for stmt in statements.iter() {
        let next = map_child_blocks(stmt, &mut |child| {
            fold_post_ctor_struct_writes(
                child,
                local_types,
                parameter_names,
                ctor_param_maps_directly_to_field,
            )
        });
        if !structured_same(&next, stmt) {
            changed = true;
        }
        mapped_list.push(next);
    }

    let mut output: Vec<StructuredStatement> = Vec::with_capacity(mapped_list.len());
    let mut i = 0usize;
    while i < mapped_list.len() {
        let ctor_matched = match_ctor_statement(&mapped_list[i]);
        if let Some((
            struct_local_id,
            object_type,
            new_obj_type,
            arguments,
            parameter_types,
            members_empty,
            collection_empty,
        )) = ctor_matched
        {
            if members_empty
                && collection_empty
                && !arguments.is_empty()
                && matches!(new_obj_type, TypeConstraint::ManagedValue { .. })
            {
                let ctor_key = MethodKey::new(object_type.clone(), ".ctor");
                let param_names: Option<Vec<String>> = parameter_names
                    .and_then(|lookup| lookup.try_get_names(&ctor_key, arguments.len() as i32));
                let mut args_builder: Vec<SemanticExpression> = arguments.clone();
                let mut ctor_modified = false;
                let mut consumed = 0usize;

                while i + 1 + consumed < mapped_list.len() {
                    let candidate = &mapped_list[i + 1 + consumed];
                    let Some(SemanticStatementKind::Assign {
                        target: target_field,
                        value: write_val,
                    }) = semantic_kind_of(candidate)
                    else {
                        break;
                    };
                    let SemanticExpressionKind::Field {
                        key: target_key,
                        receiver: Some(target_receiver),
                        ..
                    } = &target_field.kind
                    else {
                        break;
                    };

                    // 情况 1：嵌套子字段冗余写，例如 `r.LandingNormal.z = hitNormal.z`（r.LandingNormal 已由 ctor 实参 hitNormal 初始化）
                    if let SemanticExpressionKind::Field {
                        key: outer_key,
                        receiver: Some(outer_receiver),
                        ..
                    } = &target_receiver.kind
                    {
                        if is_local_with(outer_receiver, struct_local_id) {
                            if let SemanticExpressionKind::Field {
                                key: rhs_key,
                                receiver: Some(rhs_owner),
                                ..
                            } = &write_val.kind
                            {
                                if rhs_key.name == target_key.name
                                    && !mentions_local(rhs_owner, struct_local_id)
                                    && is_safe_struct_fold_expression(
                                        rhs_owner,
                                        &arguments,
                                        &parameter_types,
                                        local_types,
                                    )
                                {
                                    let param_index = match_ctor_parameter_index(
                                        &ctor_key,
                                        &outer_key.name,
                                        args_builder.len(),
                                        param_names.as_deref(),
                                        ctor_param_maps_directly_to_field,
                                    );
                                    if param_index >= 0 {
                                        let p = param_index as usize;
                                        if p < args_builder.len()
                                            && same_expression(&args_builder[p], rhs_owner)
                                        {
                                            consumed += 1;
                                            changed = true;
                                            continue;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // 情况 2：直接字段/自动属性写，例如 `r.HasLandingPoint = true;`
                    if is_local_with(target_receiver, struct_local_id)
                        && !mentions_local(write_val, struct_local_id)
                        && is_safe_struct_fold_expression(
                            write_val,
                            &arguments,
                            &parameter_types,
                            local_types,
                        )
                    {
                        let param_index = match_ctor_parameter_index(
                            &ctor_key,
                            &target_key.name,
                            args_builder.len(),
                            param_names.as_deref(),
                            ctor_param_maps_directly_to_field,
                        );
                        if param_index >= 0 {
                            let p = param_index as usize;
                            if p < args_builder.len() {
                                // 子情况 2a：与已传入的构造实参完全等价 → 冗余写直接移除
                                if same_expression(&args_builder[p], write_val) {
                                    // same_expression takes &SemanticExpression;
                                    // args_builder elements are Arc<…> (coerces).
                                    consumed += 1;
                                    changed = true;
                                    continue;
                                }
                                // 子情况 2b：构造实参是占位零值/false/default → 直接折回构造器实参位
                                if is_default_placeholder(&args_builder[p]) {
                                    args_builder[p] = (**write_val).clone();
                                    ctor_modified = true;
                                    consumed += 1;
                                    changed = true;
                                    continue;
                                }
                            }
                        }
                    }

                    break;
                }

                if ctor_modified {
                    let mut updated_stmt = mapped_list[i].clone();
                    if let StructuredStatement::Semantic { statement: sem, .. } = &mut updated_stmt
                    {
                        if let SemanticStatementKind::Assign { value, .. } = &mut sem.kind {
                            let mut new_obj = (**value).clone();
                            if let SemanticExpressionKind::NewObject {
                                arguments: new_args,
                                ..
                            } = &mut new_obj.kind
                            {
                                *new_args = Arc::from(args_builder.clone());
                            }
                            *value = Arc::new(new_obj);
                        }
                    }
                    output.push(updated_stmt);
                } else {
                    output.push(mapped_list[i].clone());
                }
                i += 1 + consumed;
                continue;
            }
        }
        output.push(mapped_list[i].clone());
        i += 1;
    }

    if changed {
        StructuredStatement::Block {
            statements: Arc::from(output),
            evidence: evidence.clone(),
        }
    } else {
        block.clone()
    }
}

/// If `stmt` is `local = new T(args)` with empty members/collection, return
/// `(localId, objectType, type, arguments, parameterTypes, membersEmpty, collectionEmpty)`.
fn match_ctor_statement(
    stmt: &StructuredStatement,
) -> Option<(
    i32,
    TypeKey,
    TypeConstraint,
    Vec<SemanticExpression>,
    Vec<TypeConstraint>,
    bool,
    bool,
)> {
    let SemanticStatementKind::Assign { target, value } = semantic_kind_of(stmt)? else {
        return None;
    };
    let local_id = local_id(target)?;
    let SemanticExpressionKind::NewObject {
        object_type,
        arguments,
        parameter_types,
        members,
        collection_items,
        ..
    } = &value.kind
    else {
        return None;
    };
    Some((
        local_id,
        object_type.clone(),
        value.ty.clone(),
        arguments.iter().cloned().collect(),
        parameter_types.iter().cloned().collect(),
        members.is_empty(),
        collection_items.is_empty(),
    ))
}

fn match_ctor_parameter_index(
    ctor_key: &MethodKey,
    field_name: &str,
    argument_count: usize,
    param_names: Option<&[String]>,
    ctor_param_maps_directly_to_field: Option<&dyn Fn(&MethodKey, i32, &str) -> bool>,
) -> i32 {
    let Some(names) = param_names else {
        return -1;
    };
    if names.len() != argument_count {
        return -1;
    }

    let logical_name = normalize_member_name(field_name);
    let mut match_index: i32 = -1;
    for (p, param) in names.iter().enumerate() {
        if normalize_member_name(param).eq_ignore_ascii_case(&logical_name) {
            if match_index >= 0 {
                // 同名或归一化后重名形参存在歧义，拒绝猜测
                return -1;
            }
            match_index = p as i32;
        }
    }

    if match_index < 0 {
        return -1;
    }

    if let Some(maps_directly) = ctor_param_maps_directly_to_field {
        if !maps_directly(ctor_key, match_index, field_name) {
            return -1;
        }
    }

    match_index
}

fn is_safe_struct_fold_expression(
    expr: &SemanticExpression,
    new_obj_arguments: &[SemanticExpression],
    new_obj_parameter_types: &[TypeConstraint],
    local_types: &HashMap<i32, TypeConstraint>,
) -> bool {
    match &expr.kind {
        SemanticExpressionKind::Constant { .. } => true,
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } => {
            (matches!(
                name.as_ref(),
                "Default" | "default" | "sizeof" | "SizeOf" | "runtime.sizeof"
            ) || name.starts_with("metadata.type:"))
                && arguments.iter().all(|a| {
                    matches!(&a.kind, SemanticExpressionKind::Constant { .. })
                        || is_safe_struct_fold_expression(
                            a,
                            new_obj_arguments,
                            new_obj_parameter_types,
                            local_types,
                        )
                })
        }
        SemanticExpressionKind::Local { .. } => !is_potentially_mutated_by_ctor(
            expr,
            new_obj_arguments,
            new_obj_parameter_types,
        ),
        SemanticExpressionKind::Parameter { index, .. } => {
            *index >= 0
                && !matches!(expr.ty, TypeConstraint::ManagedByRef { .. })
                && !is_potentially_mutated_by_ctor(
                    expr,
                    new_obj_arguments,
                    new_obj_parameter_types,
                )
        }
        SemanticExpressionKind::Field {
            receiver: Some(receiver),
            is_static: false,
            ..
        } => {
            let receiver_type = match &receiver.kind {
                SemanticExpressionKind::Local { id, .. } => local_types
                    .get(id)
                    .cloned()
                    .unwrap_or_else(|| receiver.ty.clone()),
                _ => receiver.ty.clone(),
            };
            matches!(receiver_type, TypeConstraint::ManagedValue { .. })
                && is_safe_struct_fold_expression(
                    receiver,
                    new_obj_arguments,
                    new_obj_parameter_types,
                    local_types,
                )
        }
        SemanticExpressionKind::Field { .. } => false,
        SemanticExpressionKind::Unary { operator, operand } => {
            !matches!(operator.as_ref(), "throw" | "await" | "deref" | "*" | "box")
                && is_safe_struct_fold_expression(
                    operand,
                    new_obj_arguments,
                    new_obj_parameter_types,
                    local_types,
                )
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } => {
            (if matches!(operator.as_ref(), "/" | "%") {
                SemanticConstants::try_int64(right).is_some_and(|divisor| divisor != 0)
            } else {
                true
            })
                && is_safe_struct_fold_expression(
                    left,
                    new_obj_arguments,
                    new_obj_parameter_types,
                    local_types,
                )
                && is_safe_struct_fold_expression(
                    right,
                    new_obj_arguments,
                    new_obj_parameter_types,
                    local_types,
                )
        }
        _ => false,
    }
}

fn is_potentially_mutated_by_ctor(
    target: &SemanticExpression,
    new_obj_arguments: &[SemanticExpression],
    new_obj_parameter_types: &[TypeConstraint],
) -> bool {
    for (idx, arg) in new_obj_arguments.iter().enumerate() {
        if let SemanticExpressionKind::AddressOf { target: addr_target } = &arg.kind {
            if mentions_receiver(addr_target, target) {
                return true;
            }
        }

        if idx < new_obj_parameter_types.len() {
            if matches!(
                &new_obj_parameter_types[idx],
                TypeConstraint::ManagedByRef {
                    direction: ByRefDirection::Ref | ByRefDirection::Out,
                    ..
                }
            ) {
                let unwrapped = unwrap_single_cast_or_address_of(arg);
                if mentions_receiver(&unwrapped, target) {
                    return true;
                }
            }
        }
    }

    false
}

fn normalize_member_name(name: &str) -> String {
    let mut prop = CSharpNames::backing_property(Some(name)).unwrap_or_else(|| name.to_string());
    if let Some(stripped) = prop.strip_prefix("m_") {
        prop = stripped.to_string();
    } else if let Some(stripped) = prop.strip_prefix('_') {
        prop = stripped.to_string();
    }
    prop
}

fn is_default_placeholder(expr: &SemanticExpression) -> bool {
    match &expr.kind {
        SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.as_ref() == "Default",
        SemanticExpressionKind::Constant { value, .. } => matches!(
            value,
            ConstValue::Null
                | ConstValue::Bool(false)
                | ConstValue::I8(0)
                | ConstValue::I16(0)
                | ConstValue::I32(0)
                | ConstValue::I64(0)
                | ConstValue::U8(0)
                | ConstValue::U16(0)
                | ConstValue::U32(0)
                | ConstValue::U64(0)
                | ConstValue::F32(0.0)
                | ConstValue::F64(0.0)
        ),
        _ => false,
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// 4. Expression-Level C# Legality (ARM64 Bitwise-OR Null Test, Enum Ctor)
// ═══════════════════════════════════════════════════════════════════════════

pub(crate) fn legalize_expression(
    expr: Arc<SemanticExpression>,
    local_types: &HashMap<i32, TypeConstraint>,
    enum_members: Option<&dyn IEnumMemberNamer>,
    is_value_type: Option<&dyn Fn(&TypeKey) -> Option<bool>>,
) -> Arc<SemanticExpression> {
    // 规则 4a：ARM64/LLVM 位或空引用判等
    // `(a | b) == 0` → `a == null && b == null`
    // `(a | b) != 0` → `a != null || b != null`
    // `(long)a == 0` → `a == null`；`(long)a != 0` → `a != null`
    if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &expr.kind
    {
        if matches!(operator.as_ref(), "==" | "!=") {
            let subject: Option<&Arc<SemanticExpression>> =
                if SemanticConstants::try_int64(right).is_some_and(|rv| rv == 0) {
                    Some(left)
                } else if SemanticConstants::try_int64(left).is_some_and(|lv| lv == 0) {
                    Some(right)
                } else {
                    None
                };
            if let Some(subject) = subject {
                let unwrapped_subject = unwrap_trivial_cast(subject);
                if let SemanticExpressionKind::Binary {
                    operator: bor_op,
                    left: bor_left,
                    right: bor_right,
                } = &unwrapped_subject.kind
                {
                    if bor_op.as_ref() == "|" {
                        let left_op = unwrap_trivial_cast(bor_left);
                        let right_op = unwrap_trivial_cast(bor_right);
                        if is_managed_reference_like(&left_op, local_types, enum_members, is_value_type)
                            && is_managed_reference_like(&right_op, local_types, enum_members, is_value_type)
                        {
                            let bool_type = TypeConstraint::Integer {
                                width: 1,
                                signedness: khymics_core::ir::Signedness::Unsigned,
                                evidence: expr.evidence.clone(),
                                is_character: false,
                                is_zero_literal: false,
                            };
                            let null_const = SemanticExpression::constant(
                                ConstValue::Null,
                                TypeConstraint::ManagedReference {
                                    ty: None,
                                    evidence: expr.evidence.clone(),
                                },
                                expr.evidence.clone(),
                            );
                            let op = operator.clone();
                            let combine = if operator.as_ref() == "==" {
                                "&&"
                            } else {
                                "||"
                            };
                            let left_check = SemanticExpression::new(
                                SemanticExpressionKind::Binary {
                                    operator: op.clone(),
                                    left: Arc::new(left_op),
                                    right: Arc::new(null_const.clone()),
                                },
                                bool_type.clone(),
                                expr.evidence.clone(),
                            );
                            let right_check = SemanticExpression::new(
                                SemanticExpressionKind::Binary {
                                    operator: op,
                                    left: Arc::new(right_op),
                                    right: Arc::new(null_const),
                                },
                                bool_type.clone(),
                                expr.evidence.clone(),
                            );
                            return Arc::new(SemanticExpression::new(
                                SemanticExpressionKind::Binary {
                                    operator: Arc::from(combine),
                                    left: Arc::new(left_check),
                                    right: Arc::new(right_check),
                                },
                                bool_type,
                                expr.evidence.clone(),
                            ));
                        }
                    }
                }

                // `(long)refExpr == 0` / `refExpr == 0` / `genericT == 0` → `refExpr == null`
                if is_managed_reference_like(&unwrapped_subject, local_types, enum_members, is_value_type) {
                    let null_const = SemanticExpression::constant(
                        ConstValue::Null,
                        TypeConstraint::ManagedReference {
                            ty: None,
                            evidence: expr.evidence.clone(),
                        },
                        expr.evidence.clone(),
                    );
                    return Arc::new(SemanticExpression::new(
                        SemanticExpressionKind::Binary {
                            operator: operator.clone(),
                            left: Arc::new(unwrapped_subject),
                            right: Arc::new(null_const),
                        },
                        expr.ty.clone(),
                        expr.evidence.clone(),
                    ));
                }
            }
        }
    }

    // 规则 4c：位级恒等化简 `truncate_32(zero_extend_64([cast_32](inner_32)))` → `inner_32`
    // 仅当目标宽度、内层（及可选中间强转）均严格为 32 位且符号性完全一致（非 char）时可抵消；
    // 绝不可丢弃 <32 位（sbyte/byte/short/ushort/bool/char）或 signed <-> unsigned 之间的截断/零扩展！
    if let SemanticExpressionKind::Unary {
        operator, operand, ..
    } = &expr.kind
    {
        if matches!(operator.as_ref(), "truncate" | "trunc")
            && matches!(
                &expr.ty,
                TypeConstraint::Integer {
                    width: 32,
                    is_character: false,
                    ..
                }
            )
        {
            let target_signed = match &expr.ty {
                TypeConstraint::Integer { signedness, .. } => *signedness,
                _ => Signedness::Unknown,
            };
            if let SemanticExpressionKind::Unary {
                operator: inner_op,
                operand: zext_operand,
            } = &operand.kind
            {
                if matches!(inner_op.as_ref(), "zero_extend" | "zext") {
                    let inner = match &zext_operand.kind {
                        SemanticExpressionKind::Unary {
                            operator: cast_op,
                            operand: cast_inner,
                        } if cast_op.as_ref() == "cast" => match &zext_operand.ty {
                            TypeConstraint::Integer {
                                width: 32,
                                signedness: cast_signed,
                                is_character: false,
                                ..
                            } if *cast_signed == target_signed => Some((**cast_inner).clone()),
                            _ => None,
                        },
                        SemanticExpressionKind::Unary { operator: cast_op, .. }
                            if cast_op.as_ref() == "cast" =>
                        {
                            None
                        }
                        _ => Some((**zext_operand).clone()),
                    };
                    if let Some(inner) = inner {
                        if let TypeConstraint::Integer {
                            width: 32,
                            signedness: inner_signed,
                            is_character: false,
                            ..
                        } = &inner.ty
                        {
                            if *inner_signed == target_signed {
                                return Arc::new(inner);
                            }
                        }
                    }
                }
            }
        }
    }

    // 规则 4b：`new EnumType { value__ = k }` → `(EnumType)k`
    if let SemanticExpressionKind::NewObject {
        object_type,
        arguments,
        members,
        collection_items: _,
        ..
    } = &expr.kind
    {
        if !members.is_empty()
            && members.len() == 1
            && arguments.len() == 1
            && members[0].name.as_ref() == "value__"
            && (matches!(expr.ty, TypeConstraint::Enum { .. })
                || enum_members.is_some_and(|e| e.is_enum(object_type)))
        {
            return Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Unary {
                    operator: Arc::from("cast"),
                    operand: Arc::new(arguments[0].clone()),
                },
                expr.ty.clone(),
                expr.evidence.clone(),
            ));
        }
    }

    expr
}

fn is_managed_reference_like(
    expr: &SemanticExpression,
    local_types: &HashMap<i32, TypeConstraint>,
    enum_members: Option<&dyn IEnumMemberNamer>,
    is_value_type: Option<&dyn Fn(&TypeKey) -> Option<bool>>,
) -> bool {
    let ty = match &expr.kind {
        SemanticExpressionKind::Local { id, .. } => local_types
            .get(id)
            .cloned()
            .unwrap_or_else(|| expr.ty.clone()),
        _ => expr.ty.clone(),
    };
    if let TypeConstraint::ManagedReference { ty: key, .. } = &ty {
        return match key {
            None => true,
            Some(k) => {
                !enum_members.is_some_and(|e| e.is_enum(k))
                    && (query_is_value_type(is_value_type, k) != Some(true)
                        || CSharpTypeRenderer::is_nullable(k))
            }
        };
    }

    if let TypeConstraint::ManagedValue { ty: val_key, .. } = &ty {
        return CSharpTypeRenderer::is_nullable(val_key);
    }
    false
}
