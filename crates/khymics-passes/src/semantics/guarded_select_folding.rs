//! Port of `Khymics.Decompiler/Semantics/GuardedSelectFolding.cs`.

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};

use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};

use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_dominators::SemanticDominators;
use super::semantic_reachability::SemanticReachability;
use super::semantic_substitution::SemanticSubstitution;

/// `cmp x20, #0; csel x9, xzr, x21, eq; cbz x20, L`：选择和分支测的是同一个条件，
/// 分支之后走哪条臂已经定了。单赋值的 `x = select(c, a, b)` 用在真臂就是 a、假臂就是 b。
pub struct GuardedSelectFolding;

impl GuardedSelectFolding {
    pub fn apply(method: SemanticMethod) -> SemanticMethod {
        let definitions = SemanticDefinitions::collect(&method);
        let folded = fold_guarded(&method, &definitions);
        drop_dead_arms(folded, &definitions)
    }

    /// 写回留下的地址再加减常数：写成基址加总位移的 `ptr.add`。
    pub fn flatten_writeback_offsets(method: SemanticMethod) -> SemanticMethod {
        flatten_writeback_offsets(&method)
    }
}

fn fold_guarded(
    method: &SemanticMethod,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> SemanticMethod {
    // 单赋值且条件稳定的 select 局部。
    let mut selects: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
    for (id, value) in definitions {
        if let Some(select) = is_select(value)
            && stable(&select_args(&select).0, definitions)
        {
            selects.insert(*id, select.clone());
        }
    }
    let mut predecessors: IndexMap<i32, i32> = IndexMap::new();
    for block in &method.blocks {
        for successor in SemanticReachability::successors(block) {
            *predecessors.entry(successor).or_insert(0) += 1;
        }
    }
    struct Guard {
        test: Arc<SemanticExpression>,
        block: i32,
        branch_block: i32,
    }
    let mut guards: Vec<Guard> = Vec::new();
    let mut branch_selects: IndexMap<(i32, i32), Arc<SemanticExpression>> = IndexMap::new();
    for block in &method.blocks {
        if let Some(last) = block.statements.last()
            && let SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } = &last.kind
            && true_block != false_block
        {
            // 只有这条边进来的块，才是这个条件定了的地方。
            if predecessors.get(true_block).copied().unwrap_or(0) == 1 {
                guards.push(Guard {
                    test: condition.clone(),
                    block: *true_block,
                    branch_block: block.id,
                });
            }
            if predecessors.get(false_block).copied().unwrap_or(0) == 1 {
                guards.push(Guard {
                    test: negated(condition),
                    block: *false_block,
                    branch_block: block.id,
                });
            }
            collect_same_block_selects(block, definitions, &mut branch_selects);
        }
    }
    if guards.is_empty() {
        return method.clone();
    }
    let dominators = SemanticDominators::compute(method);
    let mut local_write_blocks: IndexMap<i32, IndexSet<i32>> = IndexMap::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                local_write_blocks.entry(*id).or_default().insert(block.id);
            }
        }
    }
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    for block in &method.blocks {
        let known: Vec<&Guard> = guards
            .iter()
            .filter(|guard| dominators.dominates(guard.block, block.id))
            .collect();
        if known.is_empty() {
            continue;
        }
        let mut overwritten_in_block: IndexSet<i32> = IndexSet::new();
        let mut changed = false;
        let mut statements: Vec<SemanticStatement> = Vec::new();
        for statement in block.statements.iter() {
            let next =
                SemanticExpressionMap::map_reads_without_written(statement, &|expression: Arc<
                    SemanticExpression,
                >| {
                    match &expression.kind {
                        SemanticExpressionKind::Local { id, .. } => {
                            if let Some(single_select) = selects.get(id) {
                                let (cond, _, _) = select_args(single_select);
                                for guard in &known {
                                    match match_guard(&guard.test, &cond, definitions) {
                                        x if x > 0 => return select_args(single_select).1.clone(),
                                        x if x < 0 => return select_args(single_select).2.clone(),
                                        _ => {}
                                    }
                                }
                            } else if !overwritten_in_block.contains(id) {
                                for guard in &known {
                                    if let Some(local_select) =
                                        branch_selects.get(&(guard.branch_block, *id))
                                        && is_unmodified_on_guarded_subtree(
                                            *id,
                                            local_select,
                                            guard.block,
                                            block.id,
                                            &dominators,
                                            &local_write_blocks,
                                        )
                                    {
                                        let (cond, _, _) = select_args(local_select);
                                        match match_guard(&guard.test, &cond, definitions) {
                                            x if x > 0 => {
                                                return select_args(local_select).1.clone();
                                            }
                                            x if x < 0 => {
                                                return select_args(local_select).2.clone();
                                            }
                                            _ => {}
                                        }
                                    }
                                }
                            }
                            expression
                        }
                        _ => {
                            if let Some(select) = is_select(&expression) {
                                let (cond, when_true, when_false) = select_args(&select);
                                if stable(&cond, definitions) {
                                    for guard in &known {
                                        match match_guard(&guard.test, &cond, definitions) {
                                            x if x > 0 => return when_true.clone(),
                                            x if x < 0 => return when_false.clone(),
                                            _ => {}
                                        }
                                    }
                                }
                            }
                            expression
                        }
                    }
                });
            changed |= !std::ptr::eq(&next, statement);
            if let SemanticStatementKind::Assign { target, .. } = &next.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                overwritten_in_block.insert(*id);
            }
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
        method.clone()
    } else {
        SemanticReachability::keep_reachable(method, &rewritten)
    }
}

fn drop_dead_arms(
    method: SemanticMethod,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> SemanticMethod {
    let blocks: IndexMap<i32, SemanticBlock> =
        method.blocks.iter().map(|b| (b.id, b.clone())).collect();
    let successors = SemanticReachability::liveness_successors(&method.blocks);
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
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
        if true_block == false_block {
            continue;
        }
        let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
        let mut changed = false;
        for index in (0..statements.len().saturating_sub(1)).rev() {
            let (target_id, raw_select) = match &statements[index].kind {
                SemanticStatementKind::Assign { target, value } => match &target.kind {
                    SemanticExpressionKind::Local { id, .. } => (*id, value.clone()),
                    _ => continue,
                },
                _ => continue,
            };
            let Some(select) = is_select(&raw_select) else {
                continue;
            };
            let (test, first, second) = select_args(&select);
            if !stable(&test, definitions) {
                continue;
            }
            if statements[index + 1..statements.len() - 1]
                .iter()
                .any(|s| reads(s, target_id))
            {
                continue;
            }
            let m = match_guard(condition, &test, definitions);
            let kept = if m > 0 {
                if live_at(*true_block, target_id, &blocks, &successors) {
                    if live_at(*false_block, target_id, &blocks, &successors) {
                        None
                    } else {
                        Some(first.clone())
                    }
                } else {
                    Some(second.clone())
                }
            } else if m < 0 {
                if live_at(*false_block, target_id, &blocks, &successors) {
                    if live_at(*true_block, target_id, &blocks, &successors) {
                        None
                    } else {
                        Some(first.clone())
                    }
                } else {
                    Some(second.clone())
                }
            } else {
                None
            };
            if let Some(kept) = kept {
                if let SemanticStatementKind::Assign { value, .. } = &mut statements[index].kind {
                    *value = kept;
                }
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

fn reads(statement: &SemanticStatement, local: i32) -> bool {
    let mut uses: IndexMap<i32, i32> = IndexMap::new();
    SemanticSubstitution::count_uses_statement(statement, &mut uses);
    uses.contains_key(&local)
}

/// 从这个块开始往下走，这个局部的当前值会不会在被整句覆盖之前读到。
fn live_at(
    start: i32,
    local: i32,
    blocks: &IndexMap<i32, SemanticBlock>,
    successors: &IndexMap<i32, Vec<i32>>,
) -> bool {
    let mut visited: IndexSet<i32> = IndexSet::new();
    let mut pending: Vec<i32> = vec![start];
    while let Some(id) = pending.pop() {
        if !visited.insert(id) {
            continue;
        }
        let Some(block) = blocks.get(&id) else {
            continue;
        };
        let mut killed = false;
        for statement in block.statements.iter() {
            if reads(statement, local) {
                return true;
            }
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && matches!(&target.kind, SemanticExpressionKind::Local { id: written, .. } if *written == local)
            {
                killed = true;
                break;
            }
        }
        // 块里随时可能抛异常进落地点，整句覆盖也挡不住落地点读到旧值。
        if killed && block.exception_successors.is_empty() {
            continue;
        }
        if let Some(succs) = successors.get(&id) {
            pending.extend(succs.iter().copied());
        }
    }
    false
}

fn flatten_writeback_offsets(method: &SemanticMethod) -> SemanticMethod {
    // NOTE(port): `WritebackFolding.StoreWriteback/AddressWriteback` constants
    // live in the F2-owned `writeback_folding.rs` (still a stub there); the
    // literal names below are the C# values.
    const STORE_WRITEBACK: &str = "arm64.store_writeback";
    const ADDRESS_WRITEBACK: &str = "arm64.address_writeback";
    let definitions = SemanticDefinitions::collect(method);
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    for block in &method.blocks {
        let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
        let mut changed = false;
        for index in 0..statements.len() {
            let flattened = match &statements[index].kind {
                SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                {
                    let SemanticExpressionKind::Binary {
                        operator,
                        left,
                        right,
                    } = &value.kind
                    else {
                        continue;
                    };
                    if !matches!(operator.as_ref(), "+" | "-") {
                        continue;
                    }
                    let SemanticExpressionKind::Local { id: address_id, .. } = &left.kind else {
                        continue;
                    };
                    let Some(delta) = SemanticConstants::try_int64(right) else {
                        continue;
                    };
                    let Some(defined) = definitions.get(address_id) else {
                        continue;
                    };
                    let SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } = &defined.kind
                    else {
                        continue;
                    };
                    if name.as_ref() != STORE_WRITEBACK && name.as_ref() != ADDRESS_WRITEBACK {
                        continue;
                    }
                    if arguments.len() != 2 {
                        continue;
                    }
                    let root = &arguments[0];
                    if !matches!(
                        root.kind,
                        SemanticExpressionKind::Parameter { .. }
                            | SemanticExpressionKind::Local { .. }
                    ) {
                        continue;
                    }
                    if let SemanticExpressionKind::Local { id: root_id, .. } = &root.kind
                        && !definitions.contains_key(root_id)
                    {
                        continue;
                    }
                    let Some(written) = SemanticConstants::try_int64(&arguments[1]) else {
                        continue;
                    };
                    let total = written
                        + if operator.as_ref() == "+" {
                            delta
                        } else {
                            -delta
                        };
                    let replacement = Arc::new(SemanticExpression::new(
                        SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                            name: Arc::from("ptr.add"),
                            arguments: Arc::from(vec![
                                root.clone(),
                                SemanticExpression::constant(
                                    ConstValue::I64(total),
                                    arguments[1].ty.clone(),
                                    value.evidence.clone(),
                                ),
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
                        value.ty.clone(),
                        value.evidence.clone(),
                    ));
                    replacement
                }
                _ => continue,
            };
            if let SemanticStatementKind::Assign { value: v, .. } = &mut statements[index].kind {
                *v = flattened;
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
        method.clone()
    } else {
        SemanticReachability::keep_reachable(method, &rewritten)
    }
}

fn is_select(expression: &SemanticExpression) -> Option<Arc<SemanticExpression>> {
    let peeled = peel_cast(&Arc::new(expression.clone()));
    if matches!(&peeled.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
        if matches!(name.as_ref(), "ssa.select" | "cselect") && arguments.len() == 3)
    {
        Some(peeled)
    } else {
        None
    }
}

fn peel_cast(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
    let mut current = expression.clone();
    while let SemanticExpressionKind::Unary { operator, operand } = &current.kind {
        if !matches!(
            operator.as_ref(),
            "cast" | "int_convert" | "zero_extend" | "sign_extend" | "to_pointer"
        ) {
            break;
        }
        current = operand.clone();
    }
    current
}

/// 三参 select 的 `(condition, whenTrue, whenFalse)`（剥转换后取；参数本身已是 select 时直接取）。
fn select_args(
    expression: &Arc<SemanticExpression>,
) -> (
    Arc<SemanticExpression>,
    Arc<SemanticExpression>,
    Arc<SemanticExpression>,
) {
    let peeled = peel_cast(expression);
    let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &peeled.kind else {
        unreachable!("select_args on non-select");
    };
    (
        Arc::new(arguments[0].clone()),
        Arc::new(arguments[1].clone()),
        Arc::new(arguments[2].clone()),
    )
}

fn collect_same_block_selects(
    block: &SemanticBlock,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    result: &mut IndexMap<(i32, i32), Arc<SemanticExpression>>,
) {
    let statements = &block.statements;
    if statements.len() < 2 {
        return;
    }
    for i in 0..statements.len() - 1 {
        let SemanticStatementKind::Assign { target, value } = &statements[i].kind else {
            continue;
        };
        let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind else {
            continue;
        };
        if definitions.contains_key(target_id) {
            continue;
        }
        let Some(select) = is_select(value) else {
            continue;
        };
        let (test, true_arm, false_arm) = select_args(&select);
        let mut referenced: IndexSet<i32> = IndexSet::from([*target_id]);
        for node in SemanticExpressionWalk::all(Some(&test))
            .into_iter()
            .chain(SemanticExpressionWalk::all(Some(&true_arm)))
            .chain(SemanticExpressionWalk::all(Some(&false_arm)))
        {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                referenced.insert(*id);
            }
        }
        let mut clobbered = false;
        for statement in &statements[i + 1..statements.len() - 1] {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let SemanticExpressionKind::Local { id: written, .. } = &target.kind
                && referenced.contains(written)
            {
                clobbered = true;
                break;
            }
        }
        if !clobbered {
            result.insert((block.id, *target_id), select.clone());
        }
    }
}

fn is_unmodified_on_guarded_subtree(
    target_local_id: i32,
    select: &Arc<SemanticExpression>,
    guard_block_id: i32,
    use_block_id: i32,
    dominators: &SemanticDominators,
    local_write_blocks: &IndexMap<i32, IndexSet<i32>>,
) -> bool {
    let mut locals: IndexSet<i32> = IndexSet::from([target_local_id]);
    for node in SemanticExpressionWalk::all(Some(select)) {
        if let SemanticExpressionKind::Local { id, .. } = &node.kind {
            locals.insert(*id);
        }
    }
    for id in locals {
        let Some(write_blocks) = local_write_blocks.get(&id) else {
            continue;
        };
        for write_block in write_blocks {
            if *write_block != use_block_id && dominators.dominates(guard_block_id, *write_block) {
                return false;
            }
        }
    }
    true
}

/// 分支守卫条件与选择条件是否同真（+1）/互逆（-1）/无关（0）。
fn match_guard(
    guard_test: &Arc<SemanticExpression>,
    select_cond: &Arc<SemanticExpression>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> i32 {
    let (left_atom, left_neg) = canonical_truth(guard_test, definitions);
    let (right_atom, right_neg) = canonical_truth(select_cond, definitions);
    if !SemanticDefinitions::structurally_equal(&left_atom, &right_atom) {
        return 0;
    }
    if left_neg == right_neg { 1 } else { -1 }
}

fn canonical_truth(
    expression: &Arc<SemanticExpression>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> (Arc<SemanticExpression>, bool) {
    let mut negated = false;
    let mut current = expression.clone();
    let mut visited: IndexSet<i32> = IndexSet::new();
    for _ in 0..12 {
        current = peel_cast(&current);
        if let SemanticExpressionKind::Local { id, .. } = &current.kind
            && visited.insert(*id)
            && let Some(defined) = definitions.get(id)
            && is_pure_truth_definition(defined)
        {
            current = defined.clone();
            continue;
        }
        if let SemanticExpressionKind::Unary { operator, operand } = &current.kind
            && matches!(operator.as_ref(), "!" | "not")
        {
            negated = !negated;
            current = operand.clone();
            continue;
        }
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
            && operator.as_ref() == "&"
        {
            if SemanticConstants::try_int64(left) == Some(1) && is_boolean_like(right, definitions)
            {
                current = right.clone();
                continue;
            }
            if SemanticConstants::try_int64(right) == Some(1) && is_boolean_like(left, definitions)
            {
                current = left.clone();
                continue;
            }
        }
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
            && matches!(operator.as_ref(), "==" | "!=")
        {
            let is_not_equal = operator.as_ref() == "!=";
            let left_owned = left.clone();
            let right_owned = right.clone();
            let mut handled = false;
            if let Some((is_zero, is_one)) = extract_bool_or_zero(&right_owned) {
                if is_zero {
                    negated = if is_not_equal { negated } else { !negated };
                    current = left_owned.clone();
                    handled = true;
                } else if is_one && is_boolean_like(&left_owned, definitions) {
                    negated = if is_not_equal { !negated } else { negated };
                    current = left_owned.clone();
                    handled = true;
                }
            }
            if handled {
                continue;
            }
            if let Some((is_zero, is_one)) = extract_bool_or_zero(&left_owned) {
                if is_zero {
                    negated = if is_not_equal { negated } else { !negated };
                    current = right_owned.clone();
                    handled = true;
                } else if is_one && is_boolean_like(&right_owned, definitions) {
                    negated = if is_not_equal { !negated } else { negated };
                    current = right_owned.clone();
                    handled = true;
                }
            }
            if handled {
                continue;
            }
            if is_not_equal {
                negated = !negated;
                // `eq with { Operator = "==" }`
                let mut expr = (*current).clone();
                if let SemanticExpressionKind::Binary { operator: op, .. } = &mut expr.kind {
                    *op = Arc::from("==");
                }
                current = Arc::new(expr);
            }
            break;
        }
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
            && matches!(operator.as_ref(), ">=" | ">")
            && !matches!(left.ty, TypeConstraint::Float { .. })
            && !matches!(right.ty, TypeConstraint::Float { .. })
        {
            negated = !negated;
            let mut expr = (*current).clone();
            if let SemanticExpressionKind::Binary { operator: op, .. } = &mut expr.kind {
                *op = Arc::from(if op.as_ref() == ">=" { "<" } else { "<=" });
            }
            current = Arc::new(expr);
            break;
        }
        break;
    }
    (current, negated)
}

fn is_pure_truth_definition(expr: &SemanticExpression) -> bool {
    match &expr.kind {
        SemanticExpressionKind::Local { .. }
        | SemanticExpressionKind::Parameter { .. }
        | SemanticExpressionKind::Constant { .. } => true,
        SemanticExpressionKind::Unary { operator, .. } => {
            matches!(
                operator.as_ref(),
                "!" | "not" | "cast" | "int_convert" | "zero_extend" | "sign_extend"
            )
        }
        SemanticExpressionKind::Binary { operator, .. } => {
            matches!(
                operator.as_ref(),
                "&" | "==" | "!=" | "<" | "<=" | ">" | ">="
            )
        }
        _ => false,
    }
}

fn is_boolean_like(
    expr: &SemanticExpression,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    let peeled = peel_cast(&Arc::new(expr.clone()));
    if matches!(&peeled.ty, TypeConstraint::Integer { width: 1, .. })
        || matches!(&peeled.ty, TypeConstraint::ManagedValue { ty, .. } if ty.name.as_ref() == "Boolean")
    {
        return true;
    }
    if matches!(&peeled.kind, SemanticExpressionKind::Binary { operator, .. }
        if matches!(operator.as_ref(), "==" | "!=" | "<" | "<=" | ">" | ">=" | "&&" | "||"))
        || matches!(&peeled.kind, SemanticExpressionKind::Unary { operator, .. }
            if matches!(operator.as_ref(), "!" | "not"))
    {
        return true;
    }
    matches!(&peeled.kind, SemanticExpressionKind::Local { id, .. }
    if definitions.get(id).is_some_and(|defined| {
        matches!(&defined.kind, SemanticExpressionKind::Binary { operator, .. }
            if matches!(operator.as_ref(), "==" | "!=" | "<" | "<=" | ">" | ">="))
    }))
}

fn extract_bool_or_zero(expr: &SemanticExpression) -> Option<(bool, bool)> {
    let peeled = peel_cast(&Arc::new(expr.clone()));
    if let SemanticExpressionKind::Constant { value, .. } = &peeled.kind {
        match value {
            ConstValue::Bool(b) => return Some((!b, *b)),
            ConstValue::Null => return Some((true, false)),
            _ => {}
        }
    }
    match SemanticConstants::try_int64(&peeled) {
        Some(0) => Some((true, false)),
        Some(1) => Some((false, true)),
        _ => None,
    }
}

fn stable(test: &SemanticExpression, definitions: &IndexMap<i32, Arc<SemanticExpression>>) -> bool {
    SemanticExpressionWalk::all(Some(&Arc::new(test.clone())))
        .iter()
        .all(|node| match &node.kind {
            SemanticExpressionKind::Local { id, .. } => definitions.contains_key(id),
            SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Binary { .. }
            | SemanticExpressionKind::Unary { .. } => true,
            _ => false,
        })
}

fn negated(test: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
    if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &test.kind
        && matches!(operator.as_ref(), "==" | "!=")
    {
        Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Binary {
                operator: Arc::from(if operator.as_ref() == "==" {
                    "!="
                } else {
                    "=="
                }),
                left: left.clone(),
                right: right.clone(),
            },
            test.ty.clone(),
            test.evidence.clone(),
        ))
    } else {
        Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Unary {
                operator: Arc::from("!"),
                operand: test.clone(),
            },
            test.ty.clone(),
            test.evidence.clone(),
        ))
    }
}
