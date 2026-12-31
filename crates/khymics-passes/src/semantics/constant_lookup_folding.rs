//! Port of `Khymics.Decompiler/Semantics/ConstantLookupFolding.cs`.
//! C# 的 `JumpTableRegistry? jumpTables` 按原式在签名上，经
//! `SemanticReachability::use_jump_tables` 作用域传给 `SemanticDominators::compute`
//! （C# `SemanticDominators.Compute(working, jumpTables)`，:68）。

use std::cell::Cell;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness,
    TypeConstraint,
};

use khymics_frontend::disasm::arm64_jump_table_resolver::JumpTableRegistry;

use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_dominators::SemanticDominators;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{IConstantMemoryReader, IUsageAddressLookup};

const MIN_LENGTH: i32 = 2;
const MAX_LENGTH: i32 = 64;
const MAX_MAGNITUDE: i32 = 10_000_000;

/// C# `{struct}Result`（`SemanticMethod Method, int Folded`）— 内部；公开 `apply` 保持既有签名。
pub struct ConstantLookupFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// 把「小整数/枚举下标 + 只读常量表」收成 `const.lookup`（整数表、浮点表、usage 指针表）。
pub struct ConstantLookupFolding;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum IndexKind {
    Local,
    Parameter,
    Field,
    Shifted,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct IndexKey {
    kind: IndexKind,
    id: i32,
    extra: i32,
    name: Option<String>,
}

#[derive(Clone, Copy)]
struct BoundCheck {
    length: i32,
    in_bounds_block: i32,
}

struct Context<'a> {
    memory: &'a dyn IConstantMemoryReader,
    usages: Option<&'a dyn IUsageAddressLookup>,
    definitions: IndexMap<i32, Arc<SemanticExpression>>,
    bounds: IndexMap<IndexKey, Vec<BoundCheck>>,
    dominators: SemanticDominators,
    current_block: i32,
    return_type: TypeConstraint,
}

impl ConstantLookupFolding {
    pub fn apply(
        method: SemanticMethod,
        memory: Option<&dyn IConstantMemoryReader>,
        usages: Option<&dyn IUsageAddressLookup>,
        jump_tables: Option<&JumpTableRegistry>,
    ) -> SemanticMethod {
        apply_result(method, memory, usages, jump_tables).method
    }
}

pub fn apply_result(
    method: SemanticMethod,
    memory: Option<&dyn IConstantMemoryReader>,
    usages: Option<&dyn IUsageAddressLookup>,
    jump_tables: Option<&JumpTableRegistry>,
) -> ConstantLookupFoldingResult {
    let Some(memory) = memory else {
        return ConstantLookupFoldingResult { method, folded: 0 };
    };
    let (sunk, sunk_folded) = sink_shared_table_loads(&method);
    let working: &SemanticMethod = sunk.as_ref().unwrap_or(&method);
    let definitions = SemanticDefinitions::collect(working);
    let bounds = collect_bounds(working, &definitions);
    // 没有越界检查时只有 boolean 下标两格表与 select 守着的读可折。
    let has_candidate = has_candidate(working, &definitions);
    if bounds.is_empty() && !has_candidate {
        return if sunk_folded == 0 {
            ConstantLookupFoldingResult { method, folded: 0 }
        } else {
            ConstantLookupFoldingResult {
                method: sunk.expect("sunk method"),
                folded: sunk_folded,
            }
        };
    }
    // 块内到达定义叠加在单赋值表之上（sibling 块复用同一寄存器存不同表基址）。
    let mut block_defs: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
    // C# `SemanticDominators.Compute(working, jumpTables)`（:68）：case 块只经跳转表
    // 可达，支配关系要把那几条边算进去。Rust 的 `compute` 走登记在案的跳转表作用域。
    let dominators = {
        let _tables = SemanticReachability::use_jump_tables(jump_tables.cloned());
        SemanticDominators::compute(working)
    };
    let mut context = Context {
        memory,
        usages,
        definitions: definitions.clone(),
        bounds,
        dominators,
        current_block: 0,
        return_type: method.return_type.clone(),
    };
    let folded = Cell::new(sunk_folded);
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    for block in &working.blocks {
        block_defs.clear();
        // overlay 借 block_defs：每块重建合并视图（C# 是同一字典的清零）。
        context.definitions = definitions.clone();
        context.current_block = block.id;
        let mut statements: Vec<SemanticStatement> = Vec::new();
        let mut changed = false;
        for statement in block.statements.iter() {
            let next = rewrite_statement(statement, &mut context, &folded);
            changed |= !std::ptr::eq(&next, statement);
            update_block_defs(&definitions, &mut block_defs, &mut context.definitions, &next);
            statements.push(next);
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
        return if sunk_folded == 0 {
            ConstantLookupFoldingResult { method, folded: 0 }
        } else {
            ConstantLookupFoldingResult {
                method: sunk.expect("sunk method"),
                folded: sunk_folded,
            }
        };
    }
    let kept = SemanticReachability::keep_reachable(working, &rewritten);
    let final_method = reads_through_method_lookup(kept);
    ConstantLookupFoldingResult {
        method: final_method,
        folded: folded.get(),
    }
}

fn has_candidate(
    working: &SemanticMethod,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    working.blocks.iter().any(|b| {
        b.statements.iter().any(|s| {
            SemanticExpressionWalk::all_statement(s)
                .iter()
                .any(|expression| candidate_expr(expression, definitions))
        })
    })
}

fn candidate_expr(
    expression: &Arc<SemanticExpression>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    if try_table_access(expression, definitions)
        .is_some_and(|(_, index, _)| is_boolean_valued(&index, definitions))
    {
        return true;
    }
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
    else {
        return false;
    };
    if name.as_ref() == "load.unknown" && !arguments.is_empty() {
        let derefed = SemanticDefinitions::deref(&Arc::new(arguments[0].clone()), definitions);
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name: n,
            arguments: a,
            ..
        } = &derefed.kind
            && matches!(n.as_ref(), "ssa.select" | "cselect")
            && a.len() == 3
            && try_bound(&Arc::new(a[0].clone()), definitions).is_some()
        {
            return true;
        }
    }
    matches!(name.as_ref(), "ssa.select" | "cselect")
        && arguments.len() == 3
        && try_bound(&Arc::new(arguments[0].clone()), definitions).is_some()
}

fn update_block_defs(
    global: &IndexMap<i32, Arc<SemanticExpression>>,
    block_defs: &mut IndexMap<i32, Arc<SemanticExpression>>,
    merged: &mut IndexMap<i32, Arc<SemanticExpression>>,
    statement: &SemanticStatement,
) {
    let SemanticStatementKind::Assign { target, value } = &statement.kind else {
        return;
    };
    let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind else {
        return;
    };
    if !block_defs.is_empty() {
        let stale: Vec<i32> = block_defs
            .iter()
            .filter_map(|(key, rhs)| {
                (*key == *target_id
                    || SemanticExpressionWalk::all(Some(rhs))
                        .iter()
                        .any(|n| matches!(&n.kind, SemanticExpressionKind::Local { id, .. } if id == target_id)))
                .then_some(*key)
            })
            .collect();
        for key in stale {
            block_defs.shift_remove(&key);
            match global.get(&key) {
                Some(value) => {
                    merged.insert(key, value.clone());
                }
                None => {
                    merged.shift_remove(&key);
                }
            }
        }
    }
    let self_ref = SemanticExpressionWalk::all(Some(value))
        .iter()
        .any(|n| matches!(&n.kind, SemanticExpressionKind::Local { id, .. } if id == target_id));
    if !self_ref {
        block_defs.insert(*target_id, value.clone());
        merged.insert(*target_id, value.clone());
    }
}

/// 查表取出的是 usage 表项，再读一次就是字串/方法本身。
fn reads_through_method_lookup(method: SemanticMethod) -> SemanticMethod {
    let definitions = SemanticDefinitions::collect(&method);
    let resolved_phis = collect_resolved_usage_phis(&method, &definitions);
    let changed = Cell::new(false);
    SemanticExpressionMap::map_method(&method, &|expression: Arc<SemanticExpression>| {
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && name.as_ref().starts_with("load.")
            && arguments.len() == 1
        {
            let table = &arguments[0];
            let derefed = if matches!(table.kind, SemanticExpressionKind::Local { .. }) {
                SemanticDefinitions::deref(&Arc::new(table.clone()), &definitions)
            } else {
                Arc::new(table.clone())
            };
            let phi_hit = matches!(&table.kind, SemanticExpressionKind::Local { id, .. } if resolved_phis.contains(id));
            if is_usage_lookup(&derefed) || phi_hit {
                changed.set(true);
                return Arc::new(table.clone());
            }
        }
        expression
    })
}

fn collect_resolved_usage_phis(
    method: &SemanticMethod,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> IndexSet<i32> {
    let mut all_defs: IndexMap<i32, Vec<Arc<SemanticExpression>>> = IndexMap::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                all_defs.entry(*id).or_default().push(value.clone());
            }
        }
    }
    let mut resolved: IndexSet<i32> = IndexSet::new();
    let mut has_lookup: IndexSet<i32> = IndexSet::new();
    let mut progress = true;
    while progress {
        progress = false;
        for (id, values) in &all_defs {
            if resolved.contains(id) || values.is_empty() {
                continue;
            }
            let mut all_valid = true;
            let mut any_lookup = false;
            for raw in values {
                let peeled = peel_usage_def(raw, definitions);
                if is_usage_lookup(&peeled) {
                    any_lookup = true;
                } else if is_resolved_usage_leaf(&peeled) {
                    // 已解好的字面量/metadata，等待至少一臂 const.lookup。
                } else if let SemanticExpressionKind::Local { id: other, .. } = &peeled.kind
                    && resolved.contains(other)
                {
                    any_lookup |= has_lookup.contains(other);
                } else {
                    all_valid = false;
                    break;
                }
            }
            if all_valid && any_lookup {
                resolved.insert(*id);
                has_lookup.insert(*id);
                progress = true;
            }
        }
    }
    resolved
}

fn peel_usage_def(
    expr: &SemanticExpression,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Arc<SemanticExpression> {
    let mut current = Arc::new(expr.clone());
    for _ in 0..8 {
        match &current.kind {
            SemanticExpressionKind::Unary {
                operator, operand, ..
            } if matches!(operator.as_ref(), "copy" | "cast") => {
                current = operand.clone();
            }
            SemanticExpressionKind::Local { id, .. } => {
                let Some(def) = definitions.get(id) else {
                    break;
                };
                current = def.clone();
            }
            _ => break,
        }
    }
    current
}

fn is_resolved_usage_leaf(expr: &SemanticExpression) -> bool {
    matches!(
        &expr.kind,
        SemanticExpressionKind::Constant {
            value: ConstValue::Str(_),
            ..
        }
    ) || matches!(&expr.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
            if arguments.is_empty() && name.as_ref().starts_with("metadata."))
}

fn is_usage_lookup(expr: &SemanticExpression) -> bool {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expr.kind
    else {
        return false;
    };
    name.as_ref() == "const.lookup"
        && arguments.len() > 1
        && arguments[1..].iter().all(|entry| {
            matches!(&entry.kind, SemanticExpressionKind::Constant { value: ConstValue::Str(_), .. })
                || matches!(&entry.kind, SemanticExpressionKind::RuntimeIntrinsic { name: n, arguments: a, .. }
                    if a.is_empty() && n.as_ref().starts_with("metadata."))
        })
}

fn is_method_lookup(expr: &SemanticExpression) -> bool {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expr.kind
    else {
        return false;
    };
    name.as_ref() == "const.lookup" && arguments.len() > 1 && arguments[1..].iter().all(|entry| {
        matches!(&entry.kind, SemanticExpressionKind::RuntimeIntrinsic { name: n, arguments: a, .. }
                if a.is_empty() && n.as_ref().starts_with("metadata.method:"))
    })
}

fn delegate_over_lookup(
    created: &SemanticExpression,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Option<Arc<SemanticExpression>> {
    if let SemanticExpressionKind::NewObject { arguments, .. } = &created.kind
        && arguments.len() == 2
        && matches!(&arguments[0].kind, SemanticExpressionKind::Constant { value, .. }
            if matches!(value, ConstValue::Null) || SemanticConstants::try_int64(&arguments[0]) == Some(0))
        && matches!(created.ty, TypeConstraint::ManagedReference { .. })
    {
        let chosen_arc = Arc::new(arguments[1].clone());
        let derefed = SemanticDefinitions::deref(&chosen_arc, definitions);
        if is_method_lookup(&derefed) {
            return Some(Arc::new(SemanticExpression {
                kind: derefed.kind.clone(),
                ty: created.ty.clone(),
                evidence: derefed.evidence.clone(),
            }));
        }
    }
    None
}

// ---- 共享读下沉 ----

fn sink_shared_table_loads(method: &SemanticMethod) -> (Option<SemanticMethod>, i32) {
    let blocks: IndexMap<i32, &SemanticBlock> =
        method.blocks.iter().map(|b| (b.id, b)).collect();
    let mut predecessors: IndexMap<i32, Vec<i32>> =
        blocks.keys().map(|id| (*id, Vec::new())).collect();
    for block in &method.blocks {
        for successor in SemanticReachability::successors(block) {
            if let Some(list) = predecessors.get_mut(&successor) {
                list.push(block.id);
            }
        }
    }
    let mut assignments: IndexMap<i32, Vec<(i32, Arc<SemanticExpression>)>> = IndexMap::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                assignments
                    .entry(*id)
                    .or_default()
                    .push((block.id, value.clone()));
            }
        }
    }
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    let mut folded = 0i32;
    for block in &method.blocks {
        if block.statements.is_empty() || rewritten.contains_key(&block.id) {
            continue;
        }
        let first = &block.statements[0];
        let SemanticStatementKind::Assign {
            value: load_value, ..
        } = &first.kind
        else {
            continue;
        };
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &load_value.kind
        else {
            continue;
        };
        if name.as_ref() != "load.unknown" || arguments.len() != 2 {
            continue;
        }
        let SemanticExpressionKind::Local { id: base_id, .. } = &arguments[0].kind else {
            continue;
        };
        let offset = arguments[1].clone();
        if try_shift_scale(&offset).is_none() {
            continue;
        }
        let Some(base_definitions) = assignments.get(base_id) else {
            continue;
        };
        if base_definitions.len() < 2 {
            continue;
        }
        let Some(preds) = predecessors.get(&block.id) else {
            continue;
        };
        if preds.len() != base_definitions.len() {
            continue;
        }
        let mut per_predecessor: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
        let mut ok = true;
        for (defining_block, value) in base_definitions {
            let ends_here = matches!(blocks[defining_block].statements.last().map(|s| &s.kind),
                Some(SemanticStatementKind::Branch { target_block }) if *target_block == block.id);
            if try_integer(value).is_none()
                || !preds.contains(defining_block)
                || per_predecessor.contains_key(defining_block)
                || !ends_here
                || rewritten.contains_key(defining_block)
            {
                ok = false;
                break;
            }
            per_predecessor.insert(*defining_block, value.clone());
        }
        if !ok || per_predecessor.len() != preds.len() {
            continue;
        }
        for (predecessor, constant) in &per_predecessor {
            let source = blocks[predecessor];
            let mut copy = first.clone();
            if let SemanticStatementKind::Assign { value: v, .. } = &mut copy.kind {
                let mut load_expr = (**v).clone();
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    arguments: args, ..
                } = &mut load_expr.kind
                {
                    *args = Arc::from(vec![(**constant).clone(), offset.clone()]);
                }
                *v = Arc::new(load_expr);
            }
            let mut statements: Vec<SemanticStatement> = source.statements.to_vec();
            let insert_at = statements.len() - 1;
            statements.insert(insert_at, copy);
            rewritten.insert(
                *predecessor,
                SemanticBlock::with_exception_successors(
                    *predecessor,
                    statements,
                    source.exception_successors.clone(),
                ),
            );
        }
        rewritten.insert(
            block.id,
            SemanticBlock::with_exception_successors(
                block.id,
                block.statements[1..].to_vec(),
                block.exception_successors.clone(),
            ),
        );
        folded += 1;
    }
    if rewritten.is_empty() {
        (None, 0)
    } else {
        (
            Some(SemanticReachability::keep_reachable(method, &rewritten)),
            folded,
        )
    }
}

// ---- 改写 ----

fn rewrite_statement(
    statement: &SemanticStatement,
    context: &mut Context<'_>,
    folded: &Cell<i32>,
) -> SemanticStatement {
    let kind = match &statement.kind {
        SemanticStatementKind::Assign { target, value } => SemanticStatementKind::Assign {
            target: target.clone(),
            value: rewrite_expr(value, context, folded, Some(&target.ty)),
        },
        SemanticStatementKind::Expression { value } => SemanticStatementKind::Expression {
            value: rewrite_expr(value, context, folded, None),
        },
        SemanticStatementKind::Return { value: Some(value) } => SemanticStatementKind::Return {
            value: Some(rewrite_expr(
                value,
                context,
                folded,
                Some(&context.return_type.clone()),
            )),
        },
        SemanticStatementKind::Throw {
            value,
            runtime_raised,
            is_rethrow,
        } => SemanticStatementKind::Throw {
            value: rewrite_expr(value, context, folded, None),
            runtime_raised: *runtime_raised,
            is_rethrow: *is_rethrow,
        },
        SemanticStatementKind::ConditionalBranch {
            condition,
            true_block,
            false_block,
        } => SemanticStatementKind::ConditionalBranch {
            condition: rewrite_expr(condition, context, folded, None),
            true_block: *true_block,
            false_block: *false_block,
        },
        SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            value_count,
            zero_from,
        } => SemanticStatementKind::StoreIntrinsic {
            name: name.clone(),
            arguments: rewrite_args(arguments, context, folded),
            access_width: *access_width,
            value_count: *value_count,
            zero_from: *zero_from,
        },
        _ => return statement.clone(),
    };
    SemanticStatement {
        kind,
        evidence: statement.evidence.clone(),
    }
}

fn rewrite_args(
    arguments: &Arc<[SemanticExpression]>,
    context: &mut Context<'_>,
    folded: &Cell<i32>,
) -> Arc<[SemanticExpression]> {
    if arguments.is_empty() {
        return arguments.clone();
    }
    let mut builder: Option<Vec<SemanticExpression>> = None;
    for (index, argument) in arguments.iter().enumerate() {
        let original = Arc::new(argument.clone());
        let rewritten = rewrite_expr(&original, context, folded, None);
        if !Arc::ptr_eq(&rewritten, &original) {
            let builder = builder.get_or_insert_with(|| arguments.to_vec());
            builder[index] = (*rewritten).clone();
        }
    }
    builder.map(Arc::from).unwrap_or_else(|| arguments.clone())
}

fn rewrite_expr(
    expression: &Arc<SemanticExpression>,
    context: &mut Context<'_>,
    folded: &Cell<i32>,
    expected: Option<&TypeConstraint>,
) -> Arc<SemanticExpression> {
    if let Some(lookup) = try_fold_load(expression, context, expected, None) {
        folded.set(folded.get() + 1);
        return lookup;
    }
    if let Some(guarded) = try_select_guarded_load(expression, context, expected) {
        folded.set(folded.get() + 1);
        return guarded;
    }
    match &expression.kind {
        SemanticExpressionKind::Call {
            receiver,
            arguments,
            ..
        } => {
            let new_receiver = receiver
                .as_ref()
                .map(|rec| rewrite_expr(rec, context, folded, None));
            let new_arguments = rewrite_args(arguments, context, folded);
            let receiver_same = match (&new_receiver, receiver) {
                (None, None) => true,
                (Some(next), Some(old)) => Arc::ptr_eq(next, old),
                _ => false,
            };
            if receiver_same && Arc::ptr_eq(&new_arguments, arguments) {
                return expression.clone();
            }
            let mut expr = (**expression).clone();
            if let SemanticExpressionKind::Call {
                receiver: rec,
                arguments: args,
                ..
            } = &mut expr.kind
            {
                *rec = new_receiver;
                *args = new_arguments;
            }
            Arc::new(expr)
        }
        SemanticExpressionKind::Field { receiver, .. } => {
            let new_receiver = receiver
                .as_ref()
                .map(|rec| rewrite_expr(rec, context, folded, None));
            let receiver_same = match (&new_receiver, receiver) {
                (None, None) => true,
                (Some(next), Some(old)) => Arc::ptr_eq(next, old),
                _ => false,
            };
            if receiver_same {
                return expression.clone();
            }
            let mut expr = (**expression).clone();
            if let SemanticExpressionKind::Field { receiver: rec, .. } = &mut expr.kind {
                *rec = new_receiver;
            }
            Arc::new(expr)
        }
        SemanticExpressionKind::Binary { left, right, .. } => {
            let new_left = rewrite_expr(left, context, folded, None);
            let new_right = rewrite_expr(right, context, folded, None);
            if Arc::ptr_eq(&new_left, left) && Arc::ptr_eq(&new_right, right) {
                return expression.clone();
            }
            let mut expr = (**expression).clone();
            if let SemanticExpressionKind::Binary {
                left: l, right: r, ..
            } = &mut expr.kind
            {
                *l = new_left;
                *r = new_right;
            }
            Arc::new(expr)
        }
        SemanticExpressionKind::Unary { operand, .. } => {
            let new_operand = rewrite_expr(operand, context, folded, None);
            if Arc::ptr_eq(&new_operand, operand) {
                return expression.clone();
            }
            let mut expr = (**expression).clone();
            if let SemanticExpressionKind::Unary { operand: op, .. } = &mut expr.kind {
                *op = new_operand;
            }
            Arc::new(expr)
        }
        SemanticExpressionKind::NewObject { arguments, .. } => {
            let new_arguments = rewrite_args(arguments, context, folded);
            if Arc::ptr_eq(&new_arguments, arguments) {
                if let Some(replaced) = delegate_over_lookup(expression, &context.definitions) {
                    return replaced;
                }
                return expression.clone();
            }
            let mut expr = (**expression).clone();
            if let SemanticExpressionKind::NewObject { arguments: args, .. } = &mut expr.kind {
                *args = new_arguments;
            }
            let created = Arc::new(expr);
            if let Some(replaced) = delegate_over_lookup(&created, &context.definitions) {
                return replaced;
            }
            created
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if name.as_ref() == "abi.return_cast" && arguments.len() == 1 => {
            let original_inner = Arc::new(arguments[0].clone());
            let rewritten_inner =
                rewrite_expr(&original_inner, context, folded, expected);
            if Arc::ptr_eq(&rewritten_inner, &original_inner) {
                return expression.clone();
            }
            let mut expr = (**expression).clone();
            if let SemanticExpressionKind::RuntimeIntrinsic { arguments: args, .. } =
                &mut expr.kind
            {
                let mut new_args: Vec<SemanticExpression> = (**args).to_vec();
                new_args[0] = (*rewritten_inner).clone();
                *args = Arc::from(new_args);
            }
            Arc::new(expr)
        }
        SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
            let new_arguments = rewrite_args(arguments, context, folded);
            if Arc::ptr_eq(&new_arguments, arguments) {
                return expression.clone();
            }
            let mut expr = (**expression).clone();
            if let SemanticExpressionKind::RuntimeIntrinsic { arguments: args, .. } =
                &mut expr.kind
            {
                *args = new_arguments;
            }
            Arc::new(expr)
        }
        SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            ..
        } => {
            let new_array = rewrite_expr(array, context, folded, None);
            let new_index = rewrite_expr(index, context, folded, None);
            let new_second = second
                .as_ref()
                .map(|s| rewrite_expr(s, context, folded, None));
            let second_same = match (&new_second, second) {
                (None, None) => true,
                (Some(next), Some(old)) => Arc::ptr_eq(next, old),
                _ => false,
            };
            if Arc::ptr_eq(&new_array, array) && Arc::ptr_eq(&new_index, index) && second_same {
                return expression.clone();
            }
            let mut expr = (**expression).clone();
            if let SemanticExpressionKind::ArrayElement {
                array: a,
                index: i,
                second: s,
                ..
            } = &mut expr.kind
            {
                *a = new_array;
                *i = new_index;
                *s = new_second;
            }
            Arc::new(expr)
        }
        SemanticExpressionKind::Lambda { body, .. } => {
            let new_body: Vec<SemanticStatement> = body
                .iter()
                .map(|s| rewrite_statement(s, context, folded))
                .collect();
            if new_body.as_slice() == &body[..] {
                return expression.clone();
            }
            let mut expr = (**expression).clone();
            if let SemanticExpressionKind::Lambda { body: b, .. } = &mut expr.kind {
                *b = Arc::from(new_body);
            }
            Arc::new(expr)
        }
        _ => expression.clone(),
    }
}

fn try_select_guarded_load(
    expression: &Arc<SemanticExpression>,
    context: &mut Context<'_>,
    expected: Option<&TypeConstraint>,
) -> Option<Arc<SemanticExpression>> {
    // 越界检查直接套在三元选择上。
    if let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
        && matches!(name.as_ref(), "ssa.select" | "cselect")
        && arguments.len() == 3
    {
        let (direct_cond, direct_true, direct_false) = (
            Arc::new(arguments[0].clone()),
            Arc::new(arguments[1].clone()),
            Arc::new(arguments[2].clone()),
        );
        if let Some((direct_key, direct_length, direct_in_on_true)) =
            try_bound(&direct_cond, &context.definitions)
            && (MIN_LENGTH..=MAX_LENGTH).contains(&direct_length)
        {
            let (direct_in, direct_out) = if direct_in_on_true {
                (direct_true.clone(), direct_false.clone())
            } else {
                (direct_false.clone(), direct_true.clone())
            };
            let unwrapped_in = SemanticDefinitions::deref(&direct_in, &context.definitions);
            if let Some((_, direct_idx, _)) = try_table_access(&unwrapped_in, &context.definitions)
                && let Some(direct_read_key) = try_key(&direct_idx, &context.definitions)
                && direct_read_key == direct_key
                && let Some(direct_table) = try_fold_load(
                    &unwrapped_in,
                    context,
                    Some(expected.unwrap_or(&expression.ty)),
                    Some(direct_length),
                )
            {
                let (first, second) = if direct_in_on_true {
                    (direct_table, direct_out)
                } else {
                    (direct_out, direct_table)
                };
                return Some(select_intrinsic(
                    name,
                    direct_cond,
                    first,
                    second,
                    &expression.ty,
                    &expression.evidence,
                ));
            }
        }
    }

    let mut loads: Vec<Arc<SemanticExpression>> = Vec::new();
    let mut current = expression.clone();
    while let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &current.kind
    {
        if name.as_ref() != "load.unknown" || arguments.len() != 1 || loads.len() >= 3 {
            break;
        }
        loads.push(current.clone());
        current = SemanticDefinitions::deref(&Arc::new(arguments[0].clone()), &context.definitions);
    }
    if loads.is_empty() {
        return None;
    }
    let SemanticExpressionKind::RuntimeIntrinsic {
        name: select_name,
        arguments: select_args,
        ..
    } = &current.kind
    else {
        return None;
    };
    if !matches!(select_name.as_ref(), "ssa.select" | "cselect") || select_args.len() != 3 {
        return None;
    }
    let (condition, when_true, when_false) = (
        Arc::new(select_args[0].clone()),
        Arc::new(select_args[1].clone()),
        Arc::new(select_args[2].clone()),
    );
    let (key, length, in_bounds_on_true) = try_bound(&condition, &context.definitions)?;
    if !(MIN_LENGTH..=MAX_LENGTH).contains(&length) {
        return None;
    }
    let (in_bounds, out_of_bounds) = if in_bounds_on_true {
        (when_true.clone(), when_false.clone())
    } else {
        (when_false.clone(), when_true.clone())
    };
    let innermost = replace_load28(&loads[loads.len() - 1], &in_bounds);
    let (_, index, _) = try_table_access(&innermost, &context.definitions)?;
    let read_key = try_key(&index, &context.definitions)?;
    if read_key != key {
        return None;
    }
    let expected_for_table = if loads.len() == 1 { expected } else { None };
    let table = try_fold_load(&innermost, context, expected_for_table, Some(length))?;
    let rebuild = |address: &Arc<SemanticExpression>,
                   first: Option<Arc<SemanticExpression>>|
     -> Arc<SemanticExpression> {
        let mut built = first.unwrap_or_else(|| replace_load28(&loads[loads.len() - 1], address));
        for depth in (0..loads.len().saturating_sub(1)).rev() {
            built = replace_load28(&loads[depth], &built);
        }
        built
    };
    let table_arm = rebuild(&in_bounds, Some(table));
    let other_arm = rebuild(&out_of_bounds, None);
    let (first, second) = if in_bounds_on_true {
        (table_arm, other_arm)
    } else {
        (other_arm, table_arm)
    };
    Some(select_intrinsic(
        &select_name.clone(),
        condition,
        first,
        second,
        &expression.ty,
        &current.evidence,
    ))
}

fn replace_load28(
    load: &Arc<SemanticExpression>,
    address: &Arc<SemanticExpression>,
) -> Arc<SemanticExpression> {
    let mut expr = (**load).clone();
    if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &mut expr.kind {
        *arguments = Arc::from(vec![(**address).clone()]);
    }
    Arc::new(expr)
}

fn select_intrinsic(
    name: &Arc<str>,
    condition: Arc<SemanticExpression>,
    when_true: Arc<SemanticExpression>,
    when_false: Arc<SemanticExpression>,
    ty: &TypeConstraint,
    evidence: &EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression::new(
        SemanticExpressionKind::RuntimeIntrinsic { operation: None,
            name: name.clone(),
            arguments: Arc::from(vec![
                (*condition).clone(),
                (*when_true).clone(),
                (*when_false).clone(),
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
        ty.clone(),
        evidence.clone(),
    ))
}

fn try_fold_load(
    expression: &Arc<SemanticExpression>,
    context: &mut Context<'_>,
    expected: Option<&TypeConstraint>,
    guarded_length: Option<i32>,
) -> Option<Arc<SemanticExpression>> {
    let (address, index, stride) = try_table_access(expression, &context.definitions)?;
    let key = try_key(&index, &context.definitions)?;
    if let Some(selected) =
        try_boolean_indexed_float(expression, expected, address, &index, stride, context)
    {
        return Some(selected);
    }
    if !(1..=8).contains(&stride) {
        return None;
    }
    if guarded_length.is_none() && !context.bounds.contains_key(&key) {
        return None;
    }
    // 多条越界检查时取支配这条读那一条；都支配（嵌套）取最紧的。
    let mut length: Option<i32> = guarded_length;
    if let Some(checks) = context.bounds.get(&key) {
        for check in checks.clone() {
            if !context
                .dominators
                .dominates(check.in_bounds_block, context.current_block)
            {
                continue;
            }
            length = Some(match length {
                Some(current) => current.min(check.length),
                None => check.length,
            });
        }
    }
    let count = length?;
    if !(MIN_LENGTH..=MAX_LENGTH).contains(&count) {
        return None;
    }
    let bytes_needed = (count * stride) as i32;
    let bytes = context.memory.try_read(address, bytes_needed)?;
    if (bytes.len() as i32) < bytes_needed {
        return None;
    }
    if let Some(usage_table) = try_usage_table(expression, &index, address, count, stride, context)
    {
        return Some(usage_table);
    }
    // 8 字节格里有重定位项的是指针表：认不出就不要当成整数表折成一串 0。
    if stride == 8 && has_relocated_entry(address, count, &bytes, context.memory) {
        return None;
    }
    let float_ty = if matches!(expression.ty, TypeConstraint::Float { .. }) {
        Some(expression.ty.clone())
    } else {
        expected.cloned()
    };
    if let Some(float_type @ TypeConstraint::Float { width: bits, .. }) = &float_ty
        && *bits == stride * 8
    {
        return try_float_table(expression, &index, &bytes, count, stride, float_type);
    }
    try_integer_table(expression, &index, &bytes, count, stride)
}

fn is_boolean_valued(
    index: &SemanticExpression,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    let derefed = SemanticDefinitions::deref(&Arc::new(index.clone()), definitions);
    matches!(&derefed.kind, SemanticExpressionKind::Binary { operator, .. }
        if matches!(operator.as_ref(), "<" | "<=" | ">" | ">=" | "==" | "!="))
        || matches!(&derefed.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "ssa.select")
}

fn try_boolean_indexed_float(
    expression: &Arc<SemanticExpression>,
    expected: Option<&TypeConstraint>,
    address: u64,
    index: &SemanticExpression,
    stride: i32,
    context: &mut Context<'_>,
) -> Option<Arc<SemanticExpression>> {
    let float_ty = if matches!(expression.ty, TypeConstraint::Float { .. }) {
        expression.ty.clone()
    } else {
        expected?.clone()
    };
    let TypeConstraint::Float { width: bits, .. } = &float_ty else {
        return None;
    };
    if *bits != stride * 8 || !is_boolean_valued(index, &context.definitions) {
        return None;
    }
    let bytes = context.memory.try_read(address, 2 * stride)?;
    if (bytes.len() as i32) < 2 * stride {
        return None;
    }
    let table = try_float_table(expression, index, &bytes, 2, stride, &float_ty)?;
    let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &table.kind else {
        return None;
    };
    let ty = &table.ty;
    if arguments.len() != 3 {
        return None;
    }
    Some(select_intrinsic(
        &Arc::from("cselect"),
        Arc::new(index.clone()),
        Arc::new(arguments[2].clone()),
        Arc::new(arguments[1].clone()),
        ty,
        &expression.evidence,
    ))
}

fn try_float_table(
    expression: &SemanticExpression,
    index: &SemanticExpression,
    bytes: &[u8],
    length: i32,
    stride: i32,
    ty: &TypeConstraint,
) -> Option<Arc<SemanticExpression>> {
    let mut values: Vec<SemanticExpression> = vec![index.clone()];
    for slot in 0..length {
        let base = (slot * stride) as usize;
        let entry = if stride == 4 {
            if base + 4 > bytes.len() {
                return None;
            }
            let bits = i32::from_le_bytes(bytes[base..base + 4].try_into().ok()?);
            let value = f32::from_bits(bits as u32);
            if !value.is_finite() {
                return None;
            }
            ConstValue::F32(value)
        } else {
            if base + 8 > bytes.len() {
                return None;
            }
            let bits = i64::from_le_bytes(bytes[base..base + 8].try_into().ok()?);
            let value = f64::from_bits(bits as u64);
            if !value.is_finite() {
                return None;
            }
            ConstValue::F64(value)
        };
        values.push(SemanticExpression::constant(
            entry,
            ty.clone(),
            expression.evidence.clone(),
        ));
    }
    Some(const_lookup_intrinsic(
        values,
        ty.clone(),
        &expression.evidence,
    ))
}

fn has_relocated_entry(
    address: u64,
    length: i32,
    raw: &[u8],
    memory: &dyn IConstantMemoryReader,
) -> bool {
    for slot in 0..length {
        let offset = (slot * 8) as u64;
        if let Some(pointer) = memory.try_read_pointer(address + offset)
            && pointer
                != u64::from_le_bytes(
                    raw[offset as usize..offset as usize + 8]
                        .try_into()
                        .unwrap_or([0; 8]),
                )
        {
            return true;
        }
    }
    false
}

fn try_usage_table(
    expression: &SemanticExpression,
    index: &SemanticExpression,
    address: u64,
    length: i32,
    stride: i32,
    context: &mut Context<'_>,
) -> Option<Arc<SemanticExpression>> {
    if stride != 8 {
        return None;
    }
    let usages = context.usages?;
    let mut values: Vec<SemanticExpression> = vec![index.clone()];
    let mut ty: Option<TypeConstraint> = None;
    for slot in 0..length {
        let entry = context
            .memory
            .try_read_pointer(address + (slot * 8) as u64)?;
        if entry == 0 {
            return None;
        }
        let binding = usages.find_usage_at(entry)?;
        // NOTE(port): `RuntimeStructureQueries.UsageExpression`（本 family,
        // runtime_structure_queries.rs 的补全）把 binding 收成字面量表达式。
        let value =
            super::runtime_structure_queries::usage_expression(&binding, &expression.evidence)?;
        ty.get_or_insert_with(|| value.ty.clone());
        values.push((*value).clone());
    }
    Some(const_lookup_intrinsic(
        values,
        ty.unwrap_or_else(|| expression.ty.clone()),
        &expression.evidence,
    ))
}

fn try_integer_table(
    expression: &SemanticExpression,
    index: &SemanticExpression,
    bytes: &[u8],
    length: i32,
    stride: i32,
) -> Option<Arc<SemanticExpression>> {
    let mut values: Vec<SemanticExpression> = vec![index.clone()];
    for slot in 0..length {
        let base = (slot * stride) as usize;
        let entry = try_table_entry(&bytes[base..base + stride as usize])?;
        values.push(SemanticExpression::constant(
            ConstValue::I32(entry),
            TypeConstraint::Integer {
                width: 32,
                signedness: Signedness::Signed,
                evidence: expression.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
            expression.evidence.clone(),
        ));
    }
    Some(const_lookup_intrinsic(
        values,
        expression.ty.clone(),
        &expression.evidence,
    ))
}

fn const_lookup_intrinsic(
    values: Vec<SemanticExpression>,
    ty: TypeConstraint,
    evidence: &EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression::new(
        SemanticExpressionKind::RuntimeIntrinsic { operation: None,
            name: Arc::from("const.lookup"),
            arguments: Arc::from(values),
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
        ty,
        evidence.clone(),
    ))
}

fn try_table_access(
    expression: &SemanticExpression,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Option<(u64, SemanticExpression, i32)> {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
    else {
        return None;
    };
    if !matches!(name.as_ref(), "load.unknown" | "arm64.ldr")
        || arguments.is_empty()
        || arguments.len() > 2
    {
        return None;
    }
    let base_expr = Arc::new(arguments[0].clone());
    let base = SemanticDefinitions::deref(&base_expr, definitions);
    let (address, offset_expr): (u64, SemanticExpression) = if arguments.len() == 1 {
        let (linear_base, linear_offset) = try_linear_table_address(&base, definitions)?;
        (linear_base, linear_offset)
    } else {
        let offset_arc = Arc::new(arguments[1].clone());
        let offset = SemanticDefinitions::deref(&offset_arc, definitions);
        // 地址已是常量偏移时不是表读（C# 先判 TryInteger(offset) 非空则退）。
        if try_integer(&offset).is_some() {
            return None;
        }
        let page = try_constant_sum(&base, definitions)?;
        (page, (*offset).clone())
    };
    if let Some((scaled, stride)) =
        try_shift_scale(&peel_integer_conversions(&Arc::new(offset_expr.clone())))
    {
        return Some((address, scaled, stride));
    }
    if name.as_ref() == "arm64.ldr" {
        return Some((address, offset_expr, 4));
    }
    None
}

fn try_constant_sum(
    expression: &Arc<SemanticExpression>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Option<u64> {
    try_constant_sum_depth(expression, definitions, 0)
}

fn try_constant_sum_depth(
    expression: &Arc<SemanticExpression>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    depth: usize,
) -> Option<u64> {
    if depth > 8 {
        return None;
    }
    let current = SemanticDefinitions::deref(expression, definitions);
    if let Some(literal) = try_integer(&current) {
        return Some(literal);
    }
    match &current.kind {
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "+" => {
            let a = try_constant_sum_depth(left, definitions, depth + 1)?;
            let b = try_constant_sum_depth(right, definitions, depth + 1)?;
            Some(a.wrapping_add(b))
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if matches!(name.as_ref(), "ptr.add" | "arm64.add") && arguments.len() == 2 => {
            let a =
                try_constant_sum_depth(&Arc::new(arguments[0].clone()), definitions, depth + 1)?;
            let b =
                try_constant_sum_depth(&Arc::new(arguments[1].clone()), definitions, depth + 1)?;
            Some(a.wrapping_add(b))
        }
        _ => None,
    }
}

fn try_linear_table_address(
    expression: &Arc<SemanticExpression>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Option<(u64, SemanticExpression)> {
    let mut sum: u64 = 0;
    let mut non_const: Option<Arc<SemanticExpression>> = None;
    let mut work: Vec<Arc<SemanticExpression>> = vec![expression.clone()];
    let mut steps = 0;
    while let Some(current0) = work.pop() {
        steps += 1;
        if steps > 16 {
            break;
        }
        let current = SemanticDefinitions::deref(&current0, definitions);
        if let Some(literal) = try_integer(&current) {
            sum = sum.wrapping_add(literal);
            continue;
        }
        match &current.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "+" => {
                work.push(left.clone());
                work.push(right.clone());
                continue;
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ptr.add" | "arm64.add") && arguments.len() == 2 => {
                work.push(Arc::new(arguments[0].clone()));
                work.push(Arc::new(arguments[1].clone()));
                continue;
            }
            _ => {}
        }
        if non_const.is_some() {
            return None;
        }
        non_const = Some(current);
    }
    let non_const = non_const?;
    if sum == 0 {
        return None;
    }
    Some((sum, (*non_const).clone()))
}

fn try_shift_scale(expression: &SemanticExpression) -> Option<(SemanticExpression, i32)> {
    if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &expression.kind
        && operator.as_ref() == "<<"
        && let Some(bits) = try_integer(right)
        && (0..=3).contains(&bits)
    {
        return Some(((**left).clone(), 1 << bits as i32));
    }
    if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &expression.kind
        && matches!(operator.as_ref(), "*" | "*u")
        && let Some(width) = try_integer(right)
        && matches!(width, 1 | 2 | 4 | 8)
    {
        return Some(((**left).clone(), width as i32));
    }
    None
}

fn collect_bounds(
    method: &SemanticMethod,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> IndexMap<IndexKey, Vec<BoundCheck>> {
    let mut found: IndexMap<IndexKey, Vec<BoundCheck>> = IndexMap::new();
    for block in &method.blocks {
        let Some(last) = block.statements.last() else {
            continue;
        };
        let SemanticStatementKind::ConditionalBranch {
            condition,
            true_block,
            false_block,
        } = &last.kind
        else {
            continue;
        };
        let Some((key, length, in_bounds_on_true)) = try_bound(condition, definitions) else {
            continue;
        };
        found.entry(key).or_default().push(BoundCheck {
            length,
            in_bounds_block: if in_bounds_on_true {
                *true_block
            } else {
                *false_block
            },
        });
    }
    found
}

fn try_bound(
    condition: &Arc<SemanticExpression>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Option<(IndexKey, i32, bool)> {
    let condition = SemanticDefinitions::deref(condition, definitions);
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &condition.kind
    else {
        return None;
    };
    if !matches!(operator.as_ref(), ">" | ">=" | "<" | "<=") {
        return None;
    }
    let (index, bound, true_is_out, exclusive) = if let Some(right_value) =
        try_integer(&SemanticDefinitions::deref(right, definitions))
    {
        (
            left.clone(),
            right_value,
            matches!(operator.as_ref(), ">" | ">="),
            matches!(operator.as_ref(), ">" | "<="),
        )
    } else if let Some(left_value) = try_integer(&SemanticDefinitions::deref(left, definitions)) {
        (
            right.clone(),
            left_value,
            matches!(operator.as_ref(), "<" | "<="),
            matches!(operator.as_ref(), "<" | ">="),
        )
    } else {
        return None;
    };
    let key = try_key(&index, definitions)?;
    if bound == 0 || bound > MAX_LENGTH as u64 {
        return None;
    }
    let length = if exclusive {
        bound as i32 + 1
    } else {
        bound as i32
    };
    if !(MIN_LENGTH..=MAX_LENGTH).contains(&length) {
        return None;
    }
    Some((key, length, !true_is_out))
}

fn try_key(
    expression: &SemanticExpression,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Option<IndexKey> {
    let mut current = peel_integer_conversions(&Arc::new(expression.clone()));
    if let Some((scaled, _)) = try_shift_scale(&current) {
        current = peel_integer_conversions(&Arc::new(scaled));
    }
    let surface = match &current.kind {
        SemanticExpressionKind::Parameter { index, .. } => Some(IndexKey {
            kind: IndexKind::Parameter,
            id: *index,
            extra: 0,
            name: None,
        }),
        SemanticExpressionKind::Local { id, .. } => Some(IndexKey {
            kind: IndexKind::Local,
            id: *id,
            extra: 0,
            name: None,
        }),
        _ => None,
    };
    let mut inner = SemanticDefinitions::deref(&current, definitions);
    if let Some((scaled, _)) = try_shift_scale(&inner) {
        inner = SemanticDefinitions::deref(&Arc::new(scaled), definitions);
    }
    match &inner.kind {
        SemanticExpressionKind::Parameter { index, .. } => Some(IndexKey {
            kind: IndexKind::Parameter,
            id: *index,
            extra: 0,
            name: None,
        }),
        SemanticExpressionKind::Local { id, .. } => Some(IndexKey {
            kind: IndexKind::Local,
            id: *id,
            extra: 0,
            name: None,
        }),
        SemanticExpressionKind::Field { .. } => try_field_key(&inner, definitions).or(surface),
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(operator.as_ref(), ">>" | ">>u") => {
            let bits = SemanticConstants::try_int64(right)?;
            let shifted_left = peel_integer_conversions(left);
            if let SemanticExpressionKind::Local { id, .. } = &shifted_left.kind {
                Some(IndexKey {
                    kind: IndexKind::Shifted,
                    id: *id,
                    extra: bits as i32,
                    name: None,
                })
            } else {
                surface
            }
        }
        _ => surface,
    }
}

fn try_field_key(
    field: &SemanticExpression,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Option<IndexKey> {
    let SemanticExpressionKind::Field { key, receiver, .. } = &field.kind else {
        return None;
    };
    let (receiver_kind, receiver_id) = match receiver {
        None => (0, 0),
        Some(rec) => {
            let derefed = SemanticDefinitions::deref(rec, definitions);
            match &derefed.kind {
                SemanticExpressionKind::Parameter { index, .. } => (1, *index),
                SemanticExpressionKind::Local { id, .. } => (2, *id),
                _ => return None,
            }
        }
    };
    let owner = &key.declaring_type;
    Some(IndexKey {
        kind: IndexKind::Field,
        id: receiver_id,
        extra: receiver_kind,
        name: Some(format!(
            "{}\u{1f}{}\u{1f}{}\u{1f}{}",
            owner.assembly, owner.namespace, owner.name, key.name
        )),
    })
}

fn peel_integer_conversions(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
    let mut current = expression.clone();
    for _ in 0..4 {
        match &current.kind {
            SemanticExpressionKind::Unary {
                operator, operand, ..
            } if matches!(
                operator.as_ref(),
                "cast"
                    | "zero_extend"
                    | "sign_extend"
                    | "truncate"
                    | "int_convert"
                    | "uint_convert"
            ) && matches!(
                current.ty,
                TypeConstraint::Integer { .. }
                    | TypeConstraint::Enum { .. }
                    | TypeConstraint::ManagedValue { .. }
            ) =>
            {
                current = operand.clone();
            }
            _ => break,
        }
    }
    current
}

fn try_table_entry(bytes: &[u8]) -> Option<i32> {
    if bytes.len() < 4 {
        return None;
    }
    let value = i32::from_le_bytes(bytes[..4].try_into().ok()?);
    if value.abs() <= MAX_MAGNITUDE && value != i32::MIN {
        Some(value)
    } else {
        None
    }
}

fn try_integer(expression: &SemanticExpression) -> Option<u64> {
    let raw = SemanticConstants::try_int64(expression)?;
    if raw < 0 {
        return None;
    }
    Some(raw as u64)
}
