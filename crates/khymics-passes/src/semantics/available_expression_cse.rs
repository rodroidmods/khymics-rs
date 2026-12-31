//! Port of `Khymics.Decompiler/Semantics/AvailableExpressionCse.cs`.
//!
//! 把已经算过的纯表达式代回后续使用点，并把反复出现的值类型加减提到一个局部。
//!
//! il2cpp 把 `Vector2` 减法打进标量寄存器，源码写的是
//! `delta = localPoint - pressLocalPos`，后面的平方和、缩放都用 `delta`。
//! 已经赋给局部的 `sqr = dx*dx+dy*dy` 在 `Sqrt` 里又算一遍，源码是
//! `Mathf.Sqrt(sqrMagnitude)`。只在方法里已经出现整颗向量加减时才把分量差收成
//! `delta.x`——只有 `x,z` 两路的 hypot 不能发明一次 `pos - origin`。
//! 引用类型的 `new T()` 是 `object_new`，有对象身份，不能当纯表达式复用。
use super::dead_local_elimination::DeadLocalElimination;
use super::known_pure_calls::KnownPureCalls;
use super::register_lanes::LOAD;
use super::semantic_reachability::SemanticReachability;
use super::semantic_value_stability::SemanticValueStability;
use indexmap::{IndexMap, IndexSet};
use khymics_core::evidence::{EvidenceSet, EvidenceSourceKind};
use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;
use std::collections::{BTreeSet, HashSet};
use std::sync::Arc;
pub struct AvailableExpressionCseResult {
    pub method: SemanticMethod,
    pub folded: i32,
}
/// 把已经算过的纯表达式代回后续使用点，并把反复出现的值类型加减提到一个局部。
pub struct AvailableExpressionCse;
impl AvailableExpressionCse {
    pub fn apply(method: SemanticMethod) -> SemanticMethod {
        apply_result(method).method
    }
}
pub fn apply_result(method: SemanticMethod) -> AvailableExpressionCseResult {
    let (hoisted, hoisted_folded) = hoist_value_type_arithmetic(method, None);
    let (reused, reused_folded) = reuse_available(hoisted);
    AvailableExpressionCseResult {
        method: reused,
        folded: hoisted_folded + reused_folded,
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct FamilyKey {
    op: String,
    left: String,
    right: String,
}
#[derive(Clone)]
struct Family {
    left: Option<Arc<SemanticExpression>>,
    right: Option<Arc<SemanticExpression>>,
    ty: Option<TypeConstraint>,
    evidence: Option<EvidenceSet>,
    vectors: i32,
    lanes: i32,
    sites: Vec<(i32, i32)>,
}
impl Family {
    fn new() -> Self {
        Self {
            left: None,
            right: None,
            ty: None,
            evidence: None,
            vectors: 0,
            lanes: 0,
            sites: Vec::new(),
        }
    }
}
fn collect_families(method: &SemanticMethod) -> IndexMap<FamilyKey, Family> {
    let mut families: IndexMap<FamilyKey, Family> = IndexMap::new();
    for block in &method.blocks {
        for (index, statement) in block.statements.iter().enumerate() {
            for expression in SemanticExpressionWalk::all_statement(statement) {
                if let Some((op, left, right)) = try_vector_form(&expression) {
                    let family = get_family(&mut families, &op, &left, &right);
                    family.vectors += 1;
                    if family.left.is_none() {
                        family.left = Some(left.clone());
                    }
                    if family.right.is_none() {
                        family.right = Some(right.clone());
                    }
                    if family.ty.is_none() {
                        family.ty = Some(if is_managed_value(&expression.ty) {
                            expression.ty.clone()
                        } else {
                            left.ty.clone()
                        });
                    }
                    if family.evidence.is_none() {
                        family.evidence = Some(expression.evidence.clone());
                    }
                    family.sites.push((block.id, index as i32));
                    continue;
                }
                if let Some((op, left, right, _lane)) = try_lane_form(&expression) {
                    let family = get_family(&mut families, &op, &left, &right);
                    family.lanes += 1;
                    family.sites.push((block.id, index as i32));
                }
            }
        }
    }
    families
}
fn get_family<'a>(
    families: &'a mut IndexMap<FamilyKey, Family>,
    op: &str,
    left: &Arc<SemanticExpression>,
    right: &Arc<SemanticExpression>,
) -> &'a mut Family {
    let key = FamilyKey {
        op: op.to_string(),
        left: fingerprint(left),
        right: fingerprint(right),
    };
    families.entry(key).or_insert_with(Family::new)
}
fn try_vector_form(
    expression: &SemanticExpression,
) -> Option<(String, Arc<SemanticExpression>, Arc<SemanticExpression>)> {
    if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &expression.kind
        && let Some(op) = is_linear_operator(operator)
        && (is_managed_value(&expression.ty)
            || (is_managed_value(&left.ty) && is_managed_value(&right.ty)))
    {
        return Some((op.to_string(), left.clone(), right.clone()));
    }
    if let SemanticExpressionKind::Call {
        receiver: None,
        arguments,
        ..
    } = &expression.kind
        && arguments.len() == 2
        && KnownPureCalls::is_pure(expression)
        && let Some(named) = operator_name(expression)
        && let Some(op) = is_linear_operator(&named)
        && (is_managed_value(&expression.ty)
            || (is_managed_value(&arguments[0].ty) && is_managed_value(&arguments[1].ty)))
    {
        return Some((
            op.to_string(),
            Arc::new(arguments[0].clone()),
            Arc::new(arguments[1].clone()),
        ));
    }
    None
}
fn try_lane_form(
    expression: &SemanticExpression,
) -> Option<(
    String,
    Arc<SemanticExpression>,
    Arc<SemanticExpression>,
    Arc<SemanticExpression>,
)> {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &expression.kind
    else {
        return None;
    };
    let Some(op) = is_linear_operator(operator) else {
        return None;
    };
    let (
        SemanticExpressionKind::Field {
            key: lk,
            receiver: Some(lr),
            ..
        },
        SemanticExpressionKind::Field {
            key: rk,
            receiver: Some(rr),
            ..
        },
    ) = (&left.kind, &right.kind)
    else {
        return None;
    };
    if lk.name != rk.name || !matches!(lk.name.as_ref(), "x" | "y" | "z") {
        return None;
    }
    Some((op.to_string(), lr.clone(), rr.clone(), left.clone()))
}
fn is_managed_value(ty: &TypeConstraint) -> bool {
    matches!(ty, TypeConstraint::ManagedValue { .. })
}
fn is_linear_operator<'a>(op: &'a str) -> Option<&'a str> {
    match normalize_operator(op) {
        "+" | "-" => Some(normalize_operator(op)),
        _ => None,
    }
}
fn normalize_operator<'a>(op: &'a str) -> &'a str {
    match op {
        "add" | "fadd" | "+f" => "+",
        "sub" | "fsub" | "-f" => "-",
        "mul" | "fmul" | "*f" => "*",
        "div" | "fdiv" | "/f" => "/",
        _ => op,
    }
}
fn operator_name(expression: &SemanticExpression) -> Option<String> {
    let SemanticExpressionKind::Call {
        method,
        display_name,
        ..
    } = &expression.kind
    else {
        return None;
    };
    let name = match method {
        Some(method) => method.name.as_ref(),
        None => display_name.as_ref(),
    };
    match name {
        "op_Addition" => Some("+".to_string()),
        "op_Subtraction" => Some("-".to_string()),
        _ => None,
    }
}
fn hoist_value_type_arithmetic(
    method: SemanticMethod,
    excluded: Option<IndexSet<FamilyKey>>,
) -> (SemanticMethod, i32) {
    let families = collect_families(&method);
    let profitable: Vec<(FamilyKey, Family)> = families
        .into_iter()
        .filter(|(key, family)| {
            excluded.as_ref().is_none_or(|set| !set.contains(key))
                && family.left.is_some()
                && family.right.is_some()
                && (family.vectors >= 2 || (family.vectors >= 1 && family.lanes >= 1))
        })
        .collect();
    if profitable.is_empty() {
        return (method, 0);
    }
    let blocks: IndexMap<i32, SemanticBlock> = method
        .blocks
        .iter()
        .map(|block| (block.id, block.clone()))
        .collect();
    let predecessors = predecessors(&method);
    let order = reverse_post_order(&method, &blocks);
    let dominators = dominators(&method, &predecessors, &order);
    let mut next_local = next_local_id(&method);
    let mut replacements: IndexMap<FamilyKey, Arc<SemanticExpression>> = IndexMap::new();
    let mut inserts: IndexMap<i32, Vec<(i32, SemanticStatement)>> = IndexMap::new();
    let mut folded = 0i32;
    for (key, family) in &profitable {
        let (Some(left), Some(right), Some(ty)) = (&family.left, &family.right, &family.ty) else {
            continue;
        };
        let distinct_blocks: Vec<i32> = {
            let mut seen: HashSet<i32> = HashSet::new();
            let mut out = Vec::new();
            for (block, _) in &family.sites {
                if seen.insert(*block) {
                    out.push(*block);
                }
            }
            out
        };
        let insert_block = nearest_common_dominator(&distinct_blocks, &dominators);
        let insert_index = insert_index(&blocks, insert_block, &family.sites);
        // 提出点若早于原始求值点，不能把可能触发 NullReferenceException / IndexOutOfRangeException 的访问
        // 提到空/越界守卫之上，也不能把操作数局部提到其定义点之前。
        if !can_hoist_to(
            left,
            right,
            insert_block,
            insert_index,
            &family.sites,
            &blocks,
            &dominators,
        ) {
            continue;
        }
        let Some(evidence) = &family.evidence else {
            continue;
        };
        let local = Arc::new(SemanticExpression::local(
            next_local,
            None,
            ty.clone(),
            evidence.clone(),
        ));
        next_local += 1;
        replacements.insert(key.clone(), local.clone());
        inserts.entry(insert_block).or_default().push((
            insert_index,
            SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: local.clone(),
                    value: Arc::new(SemanticExpression::new(
                        SemanticExpressionKind::Binary {
                            operator: Arc::from(key.op.as_str()),
                            left: left.clone(),
                            right: right.clone(),
                        },
                        ty.clone(),
                        evidence.clone(),
                    )),
                },
                evidence: evidence.clone(),
            },
        ));
        folded += 1;
    }
    if replacements.is_empty() {
        return (method, 0);
    }
    for list in inserts.values_mut() {
        list.sort_by_key(|(index, _)| *index);
    }
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    for block in &method.blocks {
        let mut statements: Vec<SemanticStatement> = Vec::new();
        let pending = inserts.get(&block.id);
        let mut slot = 0usize;
        let mut changed = pending.is_some_and(|list| !list.is_empty());
        for index in 0..block.statements.len() {
            while let Some(list) = pending
                && slot < list.len()
                && list[slot].0 == index as i32
            {
                statements.push(list[slot].1.clone());
                slot += 1;
                changed = true;
            }
            let next = rewrite_family_statement(&block.statements[index], &replacements);
            changed |= !next.ptr_eq(&block.statements[index]);
            statements.push(next);
        }
        while let Some(list) = pending
            && slot < list.len()
        {
            statements.push(list[slot].1.clone());
            slot += 1;
            changed = true;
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
    let hoisted = SemanticReachability::keep_reachable(&method, &rewritten);
    // 提出来的局部在每个使用点都得还是那颗值：提出点到使用点之间，定义式读的字段 / 局部被写过就不能换
    // （g3 ControlManagerGame.UpdateInput：开头 `deltaOffset = fingerCurPos - fingerDownPos`，末尾内联的 Lerp 又现算一次 fingerCurPos - fingerDownPos，
    // 中间一个分支里 `fingerDownPos += …`；两处并成一个局部之后，末尾用的是改写之前的差）。这样的族不提。
    if excluded.is_none() {
        let unstable = unstable_families(&hoisted, &replacements);
        if !unstable.is_empty() {
            return hoist_value_type_arithmetic(method, Some(unstable));
        }
    }
    (hoisted, folded)
}
fn unstable_families(
    method: &SemanticMethod,
    replacements: &IndexMap<FamilyKey, Arc<SemanticExpression>>,
) -> IndexSet<FamilyKey> {
    let replacement_ids: HashSet<i32> = replacements
        .values()
        .filter_map(|expr| local_id(expr))
        .collect();
    let mut definitions: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let Some(target_id) = local_id(target)
                && replacement_ids.contains(&target_id)
            {
                definitions.insert(target_id, value.clone());
            }
        }
    }
    let stability = SemanticValueStability::new(method);
    let mut unstable: IndexSet<FamilyKey> = IndexSet::new();
    for block in &method.blocks {
        for (index, statement) in block.statements.iter().enumerate() {
            let mentioned: HashSet<i32> = SemanticExpressionWalk::roots(statement)
                .iter()
                .flat_map(|root| SemanticExpressionWalk::all(Some(root)))
                .filter_map(|node| local_id(&node))
                .collect();
            for (key, local) in replacements {
                let Some(local_id_value) = local_id(local) else {
                    continue;
                };
                if unstable.contains(key)
                    || !mentioned.contains(&local_id_value)
                    || (statement_is_assign_to(statement, local_id_value))
                    || !definitions.contains_key(&local_id_value)
                {
                    continue;
                }
                let definition = definitions.get(&local_id_value).unwrap();
                if !stability.is_stable_at(local_id_value, definition, block.id, index as i32) {
                    unstable.insert(key.clone());
                }
            }
        }
    }
    unstable
}
fn statement_is_assign_to(statement: &SemanticStatement, id: i32) -> bool {
    matches!(&statement.kind, SemanticStatementKind::Assign { target, .. } if local_id(target) == Some(id))
}
fn local_id(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}
fn rewrite_family_statement(
    statement: &SemanticStatement,
    replacements: &IndexMap<FamilyKey, Arc<SemanticExpression>>,
) -> SemanticStatement {
    let mut next = statement.clone();
    match &mut next.kind {
        SemanticStatementKind::Assign { target, value } => {
            *target = rewrite_family_expr(target, replacements);
            *value = rewrite_family_expr(value, replacements);
        }
        SemanticStatementKind::Expression { value } => {
            *value = rewrite_family_expr(value, replacements);
        }
        SemanticStatementKind::Return { value: Some(value) } => {
            *value = rewrite_family_expr(value, replacements);
        }
        SemanticStatementKind::Throw { value, .. } => {
            *value = rewrite_family_expr(value, replacements);
        }
        SemanticStatementKind::ConditionalBranch { condition, .. } => {
            *condition = rewrite_family_expr(condition, replacements);
        }
        SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
            *arguments = map_exprs(arguments, &mut |expr| {
                rewrite_family_expr(&expr, replacements)
            });
        }
        _ => {}
    }
    next
}
fn map_exprs<F>(items: &Arc<[SemanticExpression]>, map: &mut F) -> Arc<[SemanticExpression]>
where
    F: FnMut(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
{
    if items.is_empty() {
        return items.clone();
    }
    let mut builder: Option<Vec<SemanticExpression>> = None;
    for (index, item) in items.iter().enumerate() {
        let wrapped = Arc::new(item.clone());
        let mapped = map(wrapped.clone());
        if !Arc::ptr_eq(&mapped, &wrapped) {
            let builder = builder.get_or_insert_with(|| items.to_vec());
            builder[index] = (*mapped).clone();
        }
    }
    builder.map(Arc::from).unwrap_or_else(|| items.clone())
}
fn option_ptr_eq(a: &Option<Arc<SemanticExpression>>, b: &Option<Arc<SemanticExpression>>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => Arc::ptr_eq(x, y),
        _ => false,
    }
}
fn rewrite_family_expr(
    expression: &Arc<SemanticExpression>,
    replacements: &IndexMap<FamilyKey, Arc<SemanticExpression>>,
) -> Arc<SemanticExpression> {
    let current = rewrite_family_children(expression, replacements);
    if let Some((op, left, right)) = try_vector_form(&current) {
        let key = FamilyKey {
            op,
            left: fingerprint(&left),
            right: fingerprint(&right),
        };
        if let Some(vector) = replacements.get(&key) {
            let mut out = (**vector).clone();
            out.ty = current.ty.clone();
            out.evidence = current.evidence.union(&vector.evidence);
            return Arc::new(out);
        }
    }
    if let Some((op, left, right, lane)) = try_lane_form(&current) {
        let key = FamilyKey {
            op,
            left: fingerprint(&left),
            right: fingerprint(&right),
        };
        if let Some(projected) = replacements.get(&key) {
            let mut projected_local = (**projected).clone();
            projected_local.evidence = current.evidence.union(&projected.evidence);
            let mut out = (*lane).clone();
            if let SemanticExpressionKind::Field { receiver, .. } = &mut out.kind {
                *receiver = Some(Arc::new(projected_local));
            }
            out.evidence = current.evidence.union(&projected.evidence);
            return Arc::new(out);
        }
    }
    current
}
fn rewrite_family_children(
    expression: &Arc<SemanticExpression>,
    replacements: &IndexMap<FamilyKey, Arc<SemanticExpression>>,
) -> Arc<SemanticExpression> {
    let mut out = (**expression).clone();
    let changed = match &mut out.kind {
        SemanticExpressionKind::Call {
            receiver,
            arguments,
            ..
        } => {
            let new_receiver = receiver
                .as_ref()
                .map(|item| rewrite_family_expr(item, replacements));
            let receiver_changed = !option_ptr_eq(&new_receiver, receiver);
            let new_arguments = map_exprs(arguments, &mut |item| {
                rewrite_family_expr(&item, replacements)
            });
            let arguments_changed = !Arc::ptr_eq(&new_arguments, arguments);
            if receiver_changed || arguments_changed {
                *receiver = new_receiver;
                *arguments = new_arguments;
                true
            } else {
                false
            }
        }
        SemanticExpressionKind::Field { receiver, .. } => {
            let new_receiver = receiver
                .as_ref()
                .map(|item| rewrite_family_expr(item, replacements));
            if !option_ptr_eq(&new_receiver, receiver) {
                *receiver = new_receiver;
                true
            } else {
                false
            }
        }
        SemanticExpressionKind::Binary { left, right, .. } => {
            let new_left = rewrite_family_expr(left, replacements);
            let new_right = rewrite_family_expr(right, replacements);
            let changed = !Arc::ptr_eq(&new_left, left) || !Arc::ptr_eq(&new_right, right);
            if changed {
                *left = new_left;
                *right = new_right;
            }
            changed
        }
        SemanticExpressionKind::Unary { operand, .. } => {
            let new_operand = rewrite_family_expr(operand, replacements);
            if Arc::ptr_eq(&new_operand, operand) {
                false
            } else {
                *operand = new_operand;
                true
            }
        }
        SemanticExpressionKind::NewObject { arguments, .. } => {
            let new_arguments = map_exprs(arguments, &mut |item| {
                rewrite_family_expr(&item, replacements)
            });
            if Arc::ptr_eq(&new_arguments, arguments) {
                false
            } else {
                *arguments = new_arguments;
                true
            }
        }
        SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
            let new_arguments = map_exprs(arguments, &mut |item| {
                rewrite_family_expr(&item, replacements)
            });
            if Arc::ptr_eq(&new_arguments, arguments) {
                false
            } else {
                *arguments = new_arguments;
                true
            }
        }
        SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            ..
        } => {
            let new_array = rewrite_family_expr(array, replacements);
            let new_index = rewrite_family_expr(index, replacements);
            let new_second = second
                .as_ref()
                .map(|item| rewrite_family_expr(item, replacements));
            let changed = !Arc::ptr_eq(&new_array, array)
                || !Arc::ptr_eq(&new_index, index)
                || !option_ptr_eq(&new_second, second);
            if changed {
                *array = new_array;
                *index = new_index;
                *second = new_second;
            }
            changed
        }
        _ => false,
    };
    if changed {
        Arc::new(out)
    } else {
        expression.clone()
    }
}
fn insert_index(blocks: &IndexMap<i32, SemanticBlock>, block: i32, sites: &[(i32, i32)]) -> i32 {
    let in_block = sites
        .iter()
        .filter(|site| site.0 == block)
        .map(|site| site.1)
        .min()
        .unwrap_or(-1);
    if in_block >= 0 {
        return in_block;
    }
    let Some(body) = blocks.get(&block) else {
        return 0;
    };
    if body.statements.is_empty() {
        return 0;
    }
    let len = body.statements.len() as i32;
    match body.statements.last().map(|statement| &statement.kind) {
        Some(
            SemanticStatementKind::Branch { .. }
            | SemanticStatementKind::ConditionalBranch { .. }
            | SemanticStatementKind::IndirectBranch { .. }
            | SemanticStatementKind::Return { .. }
            | SemanticStatementKind::Throw { .. },
        ) => len - 1,
        _ => len,
    }
}
fn next_local_id(method: &SemanticMethod) -> i32 {
    let mut max = -1;
    for block in &method.blocks {
        for statement in block.statements.iter() {
            for expression in SemanticExpressionWalk::all_statement(statement) {
                if let Some(id) = local_id(&expression) {
                    max = max.max(id);
                }
            }
        }
    }
    max + 1
}
fn can_hoist_to(
    left: &Arc<SemanticExpression>,
    right: &Arc<SemanticExpression>,
    insert_block: i32,
    insert_index: i32,
    sites: &[(i32, i32)],
    blocks: &IndexMap<i32, SemanticBlock>,
    dominators_map: &IndexMap<i32, HashSet<i32>>,
) -> bool {
    let evaluated_at_insert_block = sites
        .iter()
        .any(|site| site.0 == insert_block && site.1 == insert_index);
    if !evaluated_at_insert_block && (may_trap_on_hoist(left) || may_trap_on_hoist(right)) {
        return false;
    }
    // 所有被操作数读取的局部必须在提出点之前已由支配定义就绪。
    let mut needed_locals: Vec<i32> = Vec::new();
    for node in SemanticExpressionWalk::all(Some(left))
        .into_iter()
        .chain(SemanticExpressionWalk::all(Some(right)))
    {
        if let Some(id) = local_id(&node)
            && !needed_locals.contains(&id)
        {
            needed_locals.push(id);
        }
    }
    if needed_locals.is_empty() {
        return true;
    }
    let Some(insert_doms) = dominators_map.get(&insert_block) else {
        return false;
    };
    let mut defined_in_method: HashSet<i32> = HashSet::new();
    for block in blocks.values() {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let Some(id) = local_id(&**target)
            {
                defined_in_method.insert(id);
            }
        }
    }
    for local_id_value in needed_locals {
        // 方法内没有赋值语句的局部（如外层段带入的活入局部）在入口即已就绪。
        if !defined_in_method.contains(&local_id_value) {
            continue;
        }
        let mut defined_before = false;
        for dom_block_id in insert_doms {
            let Some(dom_block) = blocks.get(dom_block_id) else {
                continue;
            };
            let limit = if *dom_block_id == insert_block {
                insert_index.max(0) as usize
            } else {
                dom_block.statements.len()
            };
            for statement in dom_block.statements.iter().take(limit) {
                if matches!(&statement.kind, SemanticStatementKind::Assign { target, .. } if local_id(&**target) == Some(local_id_value))
                {
                    defined_before = true;
                    break;
                }
            }
            if defined_before {
                break;
            }
        }
        if !defined_before {
            return false;
        }
    }
    true
}
fn may_trap_on_hoist(expression: &Arc<SemanticExpression>) -> bool {
    for node in SemanticExpressionWalk::all(Some(expression)) {
        match &node.kind {
            SemanticExpressionKind::ArrayElement { .. }
            | SemanticExpressionKind::Dereference { .. }
            | SemanticExpressionKind::Call { .. }
            | SemanticExpressionKind::NewObject { .. }
            | SemanticExpressionKind::NewArray { .. } => return true,
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                is_static: false,
                ..
            } if !matches!(
                &receiver.kind,
                SemanticExpressionKind::Parameter { index: -1, .. }
            ) && !is_managed_value(&receiver.ty) =>
            {
                return true;
            }
            _ => {}
        }
    }
    false
}
fn dominators(
    method: &SemanticMethod,
    predecessors_map: &IndexMap<i32, Vec<(i32, bool)>>,
    order: &[i32],
) -> IndexMap<i32, HashSet<i32>> {
    let all: HashSet<i32> = order.iter().copied().collect();
    let mut dom: IndexMap<i32, HashSet<i32>> = order.iter().map(|id| (*id, all.clone())).collect();
    if dom.contains_key(&method.entry_block_id) {
        dom.insert(
            method.entry_block_id,
            HashSet::from([method.entry_block_id]),
        );
    }
    let mut changed = true;
    while changed {
        changed = false;
        for id in order {
            if *id == method.entry_block_id {
                continue;
            }
            let Some(incoming) = predecessors_map.get(id) else {
                continue;
            };
            if incoming.is_empty() {
                continue;
            }
            let mut merged: Option<HashSet<i32>> = None;
            for (predecessor, _) in incoming {
                let Some(owned) = dom.get(predecessor) else {
                    continue;
                };
                match &mut merged {
                    None => merged = Some(owned.clone()),
                    Some(current) => current.retain(|item| owned.contains(item)),
                }
            }
            let mut merged = merged.unwrap_or_default();
            merged.insert(*id);
            if dom.get(id) != Some(&merged) {
                dom.insert(*id, merged);
                changed = true;
            }
        }
    }
    dom
}
fn nearest_common_dominator(
    blocks_list: &[i32],
    dominators_map: &IndexMap<i32, HashSet<i32>>,
) -> i32 {
    let mut common: Option<HashSet<i32>> = None;
    for block in blocks_list {
        let Some(owned) = dominators_map.get(block) else {
            continue;
        };
        match &mut common {
            None => common = Some(owned.clone()),
            Some(current) => current.retain(|item| owned.contains(item)),
        }
    }
    let Some(common) = common else {
        return blocks_list[0];
    };
    if common.is_empty() {
        return blocks_list[0];
    }
    let mut best: Option<i32> = None;
    let mut best_count = 0usize;
    for id in &common {
        let count = dominators_map.get(id).map(|set| set.len()).unwrap_or(0);
        if best.is_none() || count > best_count {
            best = Some(*id);
            best_count = count;
        }
    }
    best.unwrap_or(blocks_list[0])
}
fn predecessors(method: &SemanticMethod) -> IndexMap<i32, Vec<(i32, bool)>> {
    let mut result: IndexMap<i32, Vec<(i32, bool)>> = method
        .blocks
        .iter()
        .map(|block| (block.id, Vec::new()))
        .collect();
    for block in &method.blocks {
        for successor in SemanticReachability::statement_successors(block) {
            if let Some(list) = result.get_mut(&successor) {
                list.push((block.id, false));
            }
        }
        for handler in block.exception_successors.iter() {
            if let Some(list) = result.get_mut(handler) {
                list.push((block.id, true));
            }
        }
    }
    result
}
fn reverse_post_order(method: &SemanticMethod, blocks: &IndexMap<i32, SemanticBlock>) -> Vec<i32> {
    let mut seen: HashSet<i32> = HashSet::new();
    let mut post: Vec<i32> = Vec::new();
    let mut stack: Vec<(i32, bool)> = vec![(method.entry_block_id, false)];
    while let Some((id, expanded)) = stack.pop() {
        if expanded {
            post.push(id);
            continue;
        }
        if !seen.insert(id) {
            continue;
        }
        let Some(block) = blocks.get(&id) else {
            continue;
        };
        stack.push((id, true));
        for successor in SemanticReachability::successors(block).into_iter().rev() {
            stack.push((successor, false));
        }
    }
    post.reverse();
    for block in &method.blocks {
        if seen.insert(block.id) {
            post.push(block.id);
        }
    }
    post
}
#[derive(Clone)]
struct Available {
    local: Arc<SemanticExpression>,
    value: Arc<SemanticExpression>,
}
fn reuse_available(method: SemanticMethod) -> (SemanticMethod, i32) {
    let blocks: IndexMap<i32, SemanticBlock> = method
        .blocks
        .iter()
        .map(|block| (block.id, block.clone()))
        .collect();
    let predecessors_map = predecessors(&method);
    let order = reverse_post_order(&method, &blocks);
    let mut available_at_exit: IndexMap<i32, IndexMap<String, Available>> = IndexMap::new();
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    let copies = copy_classes(&method);
    let address_taken = SemanticValueStability::collect_address_taken_locals(&method);
    let liveness = LocalLiveness::new(&method, None);
    let mut folded = 0i32;
    for id in &order {
        let Some(block) = blocks.get(id) else {
            continue;
        };
        let mut available = incoming(*id, &predecessors_map, &available_at_exit);
        let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
        let mut changed = false;
        for (index, statement) in block.statements.iter().enumerate() {
            let dead_after = |temporary: i32| -> bool {
                match &statement.kind {
                    SemanticStatementKind::Assign { .. } => coalesces(
                        temporary,
                        statement,
                        &method,
                        &blocks,
                        block,
                        index as i32,
                        &copies,
                        &liveness,
                    ),
                    _ => false,
                }
            };
            let next = rewrite_available_statement(
                statement,
                &available,
                &copies,
                Some(&dead_after),
                &mut folded,
            );
            changed |= next != *statement;
            kill(&next, &mut available, &address_taken);
            record(&next, &mut available);
            statements.push(next);
        }
        available_at_exit.insert(*id, available);
        if changed {
            rewritten.insert(
                *id,
                SemanticBlock::with_exception_successors(
                    *id,
                    statements,
                    block.exception_successors.clone(),
                ),
            );
        }
    }
    if folded == 0 {
        (method, 0)
    } else {
        (
            SemanticReachability::keep_reachable(&method, &rewritten),
            folded,
        )
    }
}
fn incoming(
    block: i32,
    predecessors_map: &IndexMap<i32, Vec<(i32, bool)>>,
    exits: &IndexMap<i32, IndexMap<String, Available>>,
) -> IndexMap<String, Available> {
    let Some(predecessors_list) = predecessors_map.get(&block) else {
        return IndexMap::new();
    };
    if predecessors_list.is_empty() {
        return IndexMap::new();
    }
    let mut merged: Option<IndexMap<String, Available>> = None;
    for (predecessor, is_exception) in predecessors_list {
        // 绝不可把 try 块出口的可用表达式经异常边带入 catch/finally：异常可能在 try 块更早的语句抛出，
        // 此时出口处才计算的临时局部尚未初始化。
        if *is_exception {
            return IndexMap::new();
        }
        let Some(available) = exits.get(predecessor) else {
            return IndexMap::new();
        };
        match &mut merged {
            None => merged = Some(available.clone()),
            Some(current) => {
                let keys: Vec<String> = current.keys().cloned().collect();
                for key in keys {
                    let remove = match (available.get(&key), current.get(&key)) {
                        (Some(other), Some(mine)) => {
                            local_id(&other.local) != local_id(&mine.local)
                        }
                        _ => true,
                    };
                    if remove {
                        current.shift_remove(&key);
                    }
                }
            }
        }
    }
    merged.unwrap_or_default()
}
/// <summary>
/// 局部之间的拷贝（`a = b`，出 SSA 时 φ 留下的那些）把同一个源码变量的几段连成一类：每个局部到它那一类的代表。
/// </summary>
fn copy_classes(method: &SemanticMethod) -> IndexMap<i32, i32> {
    fn find(parent: &IndexMap<i32, i32>, mut id: i32) -> i32 {
        while let Some(&above) = parent.get(&id) {
            if above == id {
                break;
            }
            id = above;
        }
        id
    }
    let mut parent: IndexMap<i32, i32> = IndexMap::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let (Some(target_id), Some(source_id)) = (local_id(target), local_id(value))
            {
                let left = find(&parent, target_id);
                let right = find(&parent, source_id);
                if left != right {
                    parent.insert(left, right);
                }
            }
        }
    }
    let keys: Vec<i32> = parent.keys().copied().collect();
    keys.into_iter().map(|id| (id, find(&parent, id))).collect()
}
/// <summary>
/// 往前走一步的赋值拿临时量来顶之后，`v = t` 能不能并回同一个变量：
/// t 在这一句之后不再被读，而且 t 活着的那一段里（从它唯一的定义起），这个变量的别的几段除了这一句自己之外不被读——
/// 否则两者同时活着，t 拴进拷贝类之后几段就并不成一个变量（SimpleJSON.Parse 的 `t = i + 1`：另一条路上 i 还要用）。
/// t 定义之后这个变量被改写过的情形不用管：那时同一个式子已经不在可用表里了。
/// </summary>
fn coalesces(
    temporary: i32,
    step: &SemanticStatement,
    method: &SemanticMethod,
    blocks: &IndexMap<i32, SemanticBlock>,
    block: &SemanticBlock,
    index: i32,
    copies: &IndexMap<i32, i32>,
    liveness: &LocalLiveness,
) -> bool {
    let SemanticStatementKind::Assign { target, .. } = &step.kind else {
        return false;
    };
    let Some(target_id) = local_id(target) else {
        return false;
    };
    if liveness.live_after(temporary, block, index) {
        return false;
    }
    let mut definition: Option<(i32, i32)> = None;
    for candidate in &method.blocks {
        for (at, statement) in candidate.statements.iter().enumerate() {
            if matches!(&statement.kind, SemanticStatementKind::Assign { target, .. } if local_id(target) == Some(temporary))
            {
                if definition.is_some() {
                    return false;
                }
                definition = Some((candidate.id, at as i32));
            }
        }
    }
    let Some((site_block_id, site_index)) = definition else {
        return false;
    };
    let Some(site_block) = blocks.get(&site_block_id) else {
        return false;
    };
    let own = copies.get(&target_id).copied().unwrap_or(target_id);
    let mut members: HashSet<i32> = HashSet::new();
    for (member, representative) in copies {
        if *representative == own {
            members.insert(*member);
        }
    }
    members.insert(target_id);
    members.insert(own);
    members.remove(&temporary);
    let without_step = LocalLiveness::new(method, Some((block.id, index)));
    !members
        .iter()
        .any(|member| without_step.live_after(*member, site_block, site_index))
}
/// <summary>
/// 局部在块入口处活不活（向后的数据流）。读 = 语句里出现的局部，目标是局部的那一次赋值算写；异常后继也算后继。
/// </summary>
struct LocalLiveness {
    live_in: IndexMap<i32, HashSet<i32>>,
    ignored: Option<(i32, i32)>,
}
impl LocalLiveness {
    fn new(method: &SemanticMethod, ignored: Option<(i32, i32)>) -> Self {
        let mut liveness = Self {
            live_in: method
                .blocks
                .iter()
                .map(|block| (block.id, HashSet::new()))
                .collect(),
            ignored,
        };
        let mut changed = true;
        while changed {
            changed = false;
            for block in method.blocks.iter().rev() {
                let mut live = liveness.live_out(block);
                let eh_live = liveness.eh_live_in(block);
                for index in (0..block.statements.len()).rev() {
                    let statement = &block.statements[index];
                    if let Some(written) = written_local(statement) {
                        live.remove(&written);
                    }
                    live.extend(liveness.reads(statement, block.id, index as i32));
                    if let Some(eh) = &eh_live
                        && DeadLocalElimination::may_throw_statement(statement)
                    {
                        live.extend(eh.iter().copied());
                    }
                }
                if liveness.live_in.get(&block.id) != Some(&live) {
                    liveness.live_in.insert(block.id, live);
                    changed = true;
                }
            }
        }
        liveness
    }
    /// <summary>局部在块里第 `index` 句之后还会被读（含异常处理器）。</summary>
    fn live_after(&self, local: i32, block: &SemanticBlock, index: i32) -> bool {
        let eh_needs_local = self.eh_live_in(block).is_some_and(|eh| eh.contains(&local));
        for next in (index + 1)..(block.statements.len() as i32) {
            let statement = &block.statements[next as usize];
            if self.reads(statement, block.id, next).contains(&local) {
                return true;
            }
            if eh_needs_local && DeadLocalElimination::may_throw_statement(statement) {
                return true;
            }
            if written_local(statement) == Some(local) {
                return false;
            }
        }
        self.live_out(block).contains(&local)
    }
    fn eh_live_in(&self, block: &SemanticBlock) -> Option<HashSet<i32>> {
        if block.exception_successors.is_empty() {
            return None;
        }
        let mut eh: Option<HashSet<i32>> = None;
        for handler in block.exception_successors.iter() {
            if let Some(entry) = self.live_in.get(handler)
                && !entry.is_empty()
            {
                eh.get_or_insert_with(HashSet::new)
                    .extend(entry.iter().copied());
            }
        }
        eh
    }
    fn live_out(&self, block: &SemanticBlock) -> HashSet<i32> {
        let mut live = HashSet::new();
        for successor in SemanticReachability::statement_successors(block)
            .into_iter()
            .chain(block.exception_successors.iter().copied())
        {
            if let Some(entry) = self.live_in.get(&successor) {
                live.extend(entry.iter().copied());
            }
        }
        live
    }
    fn reads(&self, statement: &SemanticStatement, block_id: i32, index: i32) -> HashSet<i32> {
        // 这一句的读不算（问「去掉它的读之后还活不活」）。
        if self.ignored == Some((block_id, index)) {
            return HashSet::new();
        }
        let nodes = match &statement.kind {
            SemanticStatementKind::Assign { target, value } if local_id(target).is_some() => {
                SemanticExpressionWalk::all(Some(value))
            }
            _ => SemanticExpressionWalk::all_statement(statement),
        };
        nodes.iter().filter_map(|node| local_id(node)).collect()
    }
}
fn written_local(statement: &SemanticStatement) -> Option<i32> {
    match &statement.kind {
        SemanticStatementKind::Assign { target, .. } => local_id(target),
        _ => None,
    }
}
/// <summary>
/// 这次赋值是「同一个变量往前走一步」：读到的局部里有目标自己，或者有和目标经拷贝连成一类的。
/// `j = i + 1`（内层循环从 i 的下一格起，出来再拷回 i）几段并成一个变量之后就是 `i = i + 1`。
/// 这样的值不拿别处算过同一个式子的局部来顶：顶了就是一次拷贝 `j = t`，t 被拴进这个变量的拷贝类；t 活着的时候 i 还在用，
/// 这几段就再也并不成一个变量（SimpleJSON.Parse：`i + 1 &lt; len &amp;&amp; s[i + 1] == '/'` 之后 `while (++i &lt; len …)`，
/// 内层的起点被顶成前面比较用的那颗临时量，外层的 `for` 收不回来、每个 case 末尾多一句 `index2 = index`）。
/// 临时量在这一句之后就不再被读时（循环里 `t = j + 1` 用完、末尾 `j = j + 1`，或 `s2 = s + d` 之后 `s = s + d`）
/// 顶了只是一次改名、并得回同一个变量，不顶反倒把同一个式子算两遍（TrackTerrain、MeshUtility.Area、ImageSliceWithUV）。
/// </summary>
fn advances(
    target: &Arc<SemanticExpression>,
    value: &Arc<SemanticExpression>,
    copies: &IndexMap<i32, i32>,
) -> bool {
    let Some(target_id) = local_id(target) else {
        return false;
    };
    let own = copies.get(&target_id).copied().unwrap_or(target_id);
    SemanticExpressionWalk::all(Some(value))
        .iter()
        .filter_map(|node| local_id(node))
        .any(|read| copies.get(&read).copied().unwrap_or(read) == own)
}
fn rewrite_available_statement(
    statement: &SemanticStatement,
    available: &IndexMap<String, Available>,
    copies: &IndexMap<i32, i32>,
    dead_after: Option<&dyn Fn(i32) -> bool>,
    folded: &mut i32,
) -> SemanticStatement {
    let mut next = statement.clone();
    match &mut next.kind {
        SemanticStatementKind::Assign { target, value } => {
            let new_target = rewrite_write_target(target, available, folded);
            let new_value = if advances(target, value, copies) {
                rewrite_available_expr(value, available, folded, false, dead_after)
            } else {
                rewrite_available_expr(value, available, folded, true, None)
            };
            *target = new_target;
            *value = new_value;
        }
        SemanticStatementKind::Expression { value } => {
            *value = rewrite_available_expr(value, available, folded, true, None);
        }
        SemanticStatementKind::Return { value: Some(value) } => {
            *value = rewrite_available_expr(value, available, folded, true, None);
        }
        SemanticStatementKind::Throw { value, .. } => {
            *value = rewrite_available_expr(value, available, folded, true, None);
        }
        SemanticStatementKind::ConditionalBranch { condition, .. } => {
            *condition = rewrite_available_expr(condition, available, folded, true, None);
        }
        SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
            *arguments = map_exprs(arguments, &mut |expr| {
                rewrite_available_expr(&expr, available, folded, true, None)
            });
        }
        _ => {}
    }
    next
}
fn rewrite_write_target(
    expression: &Arc<SemanticExpression>,
    available: &IndexMap<String, Available>,
    folded: &mut i32,
) -> Arc<SemanticExpression> {
    match &expression.kind {
        SemanticExpressionKind::Local { .. } => expression.clone(),
        SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } => {
            let new_receiver = rewrite_available_expr(receiver, available, folded, true, None);
            if Arc::ptr_eq(&new_receiver, receiver) {
                expression.clone()
            } else {
                let mut out = (**expression).clone();
                if let SemanticExpressionKind::Field { receiver, .. } = &mut out.kind {
                    *receiver = Some(new_receiver);
                }
                Arc::new(out)
            }
        }
        SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            ..
        } => {
            let new_array = rewrite_available_expr(array, available, folded, true, None);
            let new_index = rewrite_available_expr(index, available, folded, true, None);
            let new_second = second
                .as_ref()
                .map(|item| rewrite_available_expr(item, available, folded, true, None));
            if Arc::ptr_eq(&new_array, array)
                && Arc::ptr_eq(&new_index, index)
                && option_ptr_eq(&new_second, second)
            {
                expression.clone()
            } else {
                let mut out = (**expression).clone();
                if let SemanticExpressionKind::ArrayElement {
                    array: out_array,
                    index: out_index,
                    second: out_second,
                    ..
                } = &mut out.kind
                {
                    *out_array = new_array;
                    *out_index = new_index;
                    *out_second = new_second;
                }
                Arc::new(out)
            }
        }
        _ => rewrite_available_expr(expression, available, folded, true, None),
    }
}
/// `whole` 为 false 时只在它的操作数里找复用，整颗值不顶（见 `advances`）；
/// `whole_if_dead`：顶它的那个局部在这一句之后死掉的，仍可整颗顶。
fn rewrite_available_expr(
    expression: &Arc<SemanticExpression>,
    available: &IndexMap<String, Available>,
    folded: &mut i32,
    whole: bool,
    whole_if_dead: Option<&dyn Fn(i32) -> bool>,
) -> Arc<SemanticExpression> {
    let current = rewrite_available_children(expression, available, folded);
    if !is_profitable(&current) {
        return current;
    }
    let Some(key) = reuse_key(&current) else {
        return current;
    };
    if key.is_empty() {
        return current;
    }
    let Some(reused) = available.get(&key) else {
        return current;
    };
    if !whole {
        let dead = local_id(&reused.local)
            .and_then(|id| whole_if_dead.map(|check| check(id)))
            .unwrap_or(false);
        if !dead {
            return current;
        }
    }
    *folded += 1;
    let mut out = (*reused.local).clone();
    out.ty = current.ty.clone();
    out.evidence = current.evidence.union(&reused.local.evidence);
    Arc::new(out)
}
fn rewrite_available_children(
    expression: &Arc<SemanticExpression>,
    available: &IndexMap<String, Available>,
    folded: &mut i32,
) -> Arc<SemanticExpression> {
    let mut out = (**expression).clone();
    let changed = match &mut out.kind {
        SemanticExpressionKind::Call {
            receiver,
            arguments,
            ..
        } => {
            let new_receiver = receiver
                .as_ref()
                .map(|item| rewrite_available_expr(item, available, folded, true, None));
            let receiver_changed = !option_ptr_eq(&new_receiver, receiver);
            let new_arguments = map_exprs(arguments, &mut |item| {
                rewrite_available_expr(&item, available, folded, true, None)
            });
            let arguments_changed = !Arc::ptr_eq(&new_arguments, arguments);
            if receiver_changed || arguments_changed {
                *receiver = new_receiver;
                *arguments = new_arguments;
                true
            } else {
                false
            }
        }
        SemanticExpressionKind::Field { receiver, .. } => {
            let new_receiver = receiver
                .as_ref()
                .map(|item| rewrite_available_expr(item, available, folded, true, None));
            if !option_ptr_eq(&new_receiver, receiver) {
                *receiver = new_receiver;
                true
            } else {
                false
            }
        }
        SemanticExpressionKind::Binary { left, right, .. } => {
            let new_left = rewrite_available_expr(left, available, folded, true, None);
            let new_right = rewrite_available_expr(right, available, folded, true, None);
            let changed = !Arc::ptr_eq(&new_left, left) || !Arc::ptr_eq(&new_right, right);
            if changed {
                *left = new_left;
                *right = new_right;
            }
            changed
        }
        SemanticExpressionKind::Unary { operand, .. } => {
            let new_operand = rewrite_available_expr(operand, available, folded, true, None);
            if Arc::ptr_eq(&new_operand, operand) {
                false
            } else {
                *operand = new_operand;
                true
            }
        }
        SemanticExpressionKind::NewObject { arguments, .. } => {
            let new_arguments = map_exprs(arguments, &mut |item| {
                rewrite_available_expr(&item, available, folded, true, None)
            });
            if Arc::ptr_eq(&new_arguments, arguments) {
                false
            } else {
                *arguments = new_arguments;
                true
            }
        }
        SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
            let new_arguments = map_exprs(arguments, &mut |item| {
                rewrite_available_expr(&item, available, folded, true, None)
            });
            if Arc::ptr_eq(&new_arguments, arguments) {
                false
            } else {
                *arguments = new_arguments;
                true
            }
        }
        SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            ..
        } => {
            let new_array = rewrite_available_expr(array, available, folded, true, None);
            let new_index = rewrite_available_expr(index, available, folded, true, None);
            let new_second = second
                .as_ref()
                .map(|item| rewrite_available_expr(item, available, folded, true, None));
            let changed = !Arc::ptr_eq(&new_array, array)
                || !Arc::ptr_eq(&new_index, index)
                || !option_ptr_eq(&new_second, second);
            if changed {
                *array = new_array;
                *index = new_index;
                *second = new_second;
            }
            changed
        }
        _ => false,
    };
    if changed {
        Arc::new(out)
    } else {
        expression.clone()
    }
}
fn record(statement: &SemanticStatement, available: &mut IndexMap<String, Available>) {
    let SemanticStatementKind::Assign { target, value } = &statement.kind else {
        return;
    };
    let Some(target_id) = local_id(target) else {
        return;
    };
    if !is_profitable(value) {
        return;
    }
    let Some(key) = reuse_key(value) else {
        return;
    };
    if key.is_empty() || mentions_local(value, target_id) {
        return;
    }
    available.entry(key).or_insert_with(|| Available {
        local: target.clone(),
        value: value.clone(),
    });
}
fn kill(
    statement: &SemanticStatement,
    available: &mut IndexMap<String, Available>,
    address_taken: &IndexSet<i32>,
) {
    if available.is_empty() {
        return;
    }
    if matches!(
        statement.kind,
        SemanticStatementKind::StoreIntrinsic { .. } | SemanticStatementKind::MemoryFence { .. }
    ) {
        available.clear();
        return;
    }
    // 扫描语句中全部嵌套节点（不限于顶层 Assign.Value/Expression.Value）：
    // await / 内存屏障 / 原子指令清空；任意非纯调用或引用类型构造杀死全部堆/数组/指针读与传址/取址局部。
    let mut has_side_effecting_call = false;
    for node in SemanticExpressionWalk::all_statement(statement) {
        match &node.kind {
            SemanticExpressionKind::Await { .. } => {
                available.clear();
                return;
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.starts_with("atomic.")
                    || matches!(
                        name.as_ref(),
                        "memory.fence" | "arm64.dmb" | "arm64.dsb" | "arm64.isb"
                    )
                    || name.starts_with("arm64.ldxr")
                    || name.starts_with("arm64.stxr")
                    || name.starts_with("arm64.ldaxr")
                    || name.starts_with("arm64.stlxr") =>
            {
                available.clear();
                return;
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.starts_with("call.") => {
                has_side_effecting_call = true;
                for local in SemanticExpressionWalk::all(Some(&node)) {
                    if let Some(id) = local_id(&local) {
                        kill_local(available, id);
                    }
                }
            }
            SemanticExpressionKind::Call { .. } if !is_pure_call(&node) => {
                has_side_effecting_call = true;
                kill_call(available, &node);
            }
            SemanticExpressionKind::NewObject { .. } if !is_value_construction(&node) => {
                has_side_effecting_call = true;
                for local in SemanticExpressionWalk::all(Some(&node)) {
                    if let Some(id) = local_id(&local) {
                        kill_local(available, id);
                    }
                }
            }
            _ => {}
        }
    }
    if has_side_effecting_call {
        kill_heap_and_address_taken(available, address_taken);
    }
    if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
        match &target.kind {
            SemanticExpressionKind::Local { id, .. } => kill_local(available, *id),
            SemanticExpressionKind::Parameter { index, .. } => kill_parameter(available, *index),
            SemanticExpressionKind::Field { .. } => kill_field(available, target),
            SemanticExpressionKind::ArrayElement { .. } => {
                kill_memory_kind(available, false, true, true, None)
            }
            SemanticExpressionKind::Dereference { .. } => {
                kill_memory_kind(available, true, true, true, Some(address_taken))
            }
            _ => {}
        }
    }
}
fn kill_call(available: &mut IndexMap<String, Available>, call: &Arc<SemanticExpression>) {
    for node in SemanticExpressionWalk::all(Some(call)) {
        if let Some(id) = local_id(&node) {
            kill_local(available, id);
        }
    }
    for node in SemanticExpressionWalk::all(Some(call)) {
        if matches!(node.kind, SemanticExpressionKind::Field { .. }) {
            kill_field(available, &node);
        }
    }
}
fn kill_heap_and_address_taken(
    available: &mut IndexMap<String, Available>,
    address_taken: &IndexSet<i32>,
) {
    kill_memory_kind(available, true, true, true, Some(address_taken));
}
fn kill_memory_kind(
    available: &mut IndexMap<String, Available>,
    kill_fields: bool,
    kill_arrays: bool,
    kill_derefs: bool,
    address_taken: Option<&IndexSet<i32>>,
) {
    let keys: Vec<String> = available.keys().cloned().collect();
    for key in keys {
        let Some(entry) = available.get(&key).cloned() else {
            continue;
        };
        let mut kill = address_taken
            .is_some_and(|taken| local_id(&entry.local).is_some_and(|id| taken.contains(&id)));
        if !kill {
            for node in SemanticExpressionWalk::all(Some(&entry.value)) {
                let node_kills = (kill_fields
                    && matches!(node.kind, SemanticExpressionKind::Field { .. }))
                    || (kill_arrays
                        && matches!(node.kind, SemanticExpressionKind::ArrayElement { .. }))
                    || (kill_derefs
                        && matches!(node.kind, SemanticExpressionKind::Dereference { .. }))
                    || (address_taken.is_some_and(|taken| {
                        local_id(&node).is_some_and(|id| taken.contains(&id))
                            && matches!(node.kind, SemanticExpressionKind::Local { .. })
                    }));
                if node_kills {
                    kill = true;
                    break;
                }
            }
        }
        if kill {
            available.shift_remove(&key);
        }
    }
}
fn kill_parameter(available: &mut IndexMap<String, Available>, parameter_index: i32) {
    let keys: Vec<String> = available.keys().cloned().collect();
    for key in keys {
        let Some(entry) = available.get(&key) else {
            continue;
        };
        let kills = SemanticExpressionWalk::all(Some(&entry.value)).iter().any(|node| {
            matches!(&node.kind, SemanticExpressionKind::Parameter { index, .. } if *index == parameter_index)
        });
        if kills {
            available.shift_remove(&key);
        }
    }
}
fn kill_local(available: &mut IndexMap<String, Available>, local: i32) {
    let keys: Vec<String> = available.keys().cloned().collect();
    for key in keys {
        let Some(entry) = available.get(&key) else {
            continue;
        };
        if local_id(&entry.local) == Some(local) || mentions_local(&entry.value, local) {
            available.shift_remove(&key);
        }
    }
}
fn kill_field(available: &mut IndexMap<String, Available>, stored: &Arc<SemanticExpression>) {
    // 若写入的是值类型局部/形参上的字段链（如 s.x = 5 或 s.inner.x = 5），整颗值类型局部/形参已变更！
    let SemanticExpressionKind::Field { receiver, .. } = &stored.kind else {
        return;
    };
    let mut root: Option<Arc<SemanticExpression>> = receiver.clone();
    while let Some(current) = root.clone() {
        if let SemanticExpressionKind::Field {
            receiver: Some(inner),
            is_static: false,
            ..
        } = &current.kind
            && is_managed_value(&current.ty)
        {
            root = Some(inner.clone());
        } else {
            break;
        }
    }
    if let Some(root_expr) = &root {
        if local_id(root_expr).is_some() && is_managed_value(&root_expr.ty) {
            kill_local(available, local_id(root_expr).unwrap());
        } else if let SemanticExpressionKind::Parameter { index, .. } = &root_expr.kind
            && is_managed_value(&root_expr.ty)
        {
            kill_parameter(available, *index);
        }
    }
    let keys: Vec<String> = available.keys().cloned().collect();
    for key in keys {
        let Some(entry) = available.get(&key) else {
            continue;
        };
        if mentions_field(&entry.value, stored) {
            available.shift_remove(&key);
        }
    }
}
fn mentions_field(expression: &Arc<SemanticExpression>, stored: &Arc<SemanticExpression>) -> bool {
    let SemanticExpressionKind::Field {
        key: stored_key,
        is_static: stored_static,
        ..
    } = &stored.kind
    else {
        return false;
    };
    SemanticExpressionWalk::all(Some(expression))
        .iter()
        .any(|node| match &node.kind {
            // 同声明类型字段写（含不同别名引用 a.f / b.f 及 Explicit 联合体字段）与裸解引用均保守失效。
            SemanticExpressionKind::Dereference { .. } => true,
            SemanticExpressionKind::Field { key, is_static, .. } => {
                *is_static == *stored_static
                    && (*key == *stored_key
                        || TypeKey::same_definition(
                            &key.declaring_type,
                            &stored_key.declaring_type,
                        ))
            }
            _ => false,
        })
}
/// <summary>
/// 引用类型的 `new T()` 是 `object_new`，每次都是新对象。
/// 指纹如果只写 `List`1`，还会把 `List&lt;Color&gt;` 和
/// `List&lt;Material&gt;` 并成同一个局部。值类型构造没有身份，可以复用。
/// </summary>
fn is_profitable(expression: &Arc<SemanticExpression>) -> bool {
    (matches!(
        expression.kind,
        SemanticExpressionKind::Binary { .. } | SemanticExpressionKind::Unary { .. }
    ) || (matches!(expression.kind, SemanticExpressionKind::NewObject { .. })
        && is_value_construction(expression))
        || (matches!(expression.kind, SemanticExpressionKind::Call { .. })
            && is_pure_call(expression)))
        && !reads_through_intrinsic(expression)
}
/// <summary>
/// 经内存的读（`load.unknown` / `load.compound` / `field.get:` …）跨过一次写可能读到另一个值，而 `Kill`
/// 只认得局部、字段与调用，认不出经指针的写：这样的表达式不复用。调用、写、arm64 的访存与系统寄存器读同理。
/// 其余 intrinsic 只在寄存器里算（`ptr.add`、`cselect`、回写后的基址、寄存器 lane、arm64 的算术），算纯。
/// </summary>
fn reads_through_intrinsic(expression: &Arc<SemanticExpression>) -> bool {
    SemanticExpressionWalk::all(Some(expression)).iter().any(|item| {
        matches!(&item.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if !is_pure_intrinsic(name))
    })
}
fn is_pure_intrinsic(name: &str) -> bool {
    name == "load.compound_part"
        || name == LOAD
        || matches!(
            name,
            "arm64.store_writeback" | "arm64.load_writeback" | "arm64.address_writeback"
        )
        || !(name.starts_with("load.")
            || name.starts_with("field.")
            || name.starts_with("call.")
            || name.starts_with("store.")
            || name.starts_with("runtime.")
            || name.starts_with("arm64.ld")
            || name.starts_with("arm64.st")
            || name == "arm64.mrs")
}
fn is_value_construction(created: &SemanticExpression) -> bool {
    is_managed_value(&created.ty)
}
/// <summary>
/// 能当纯表达式复用的调用：契约上没有副作用、结果只取决于实参的框架数学函数与数学值类型的运算（`KnownPureCalls`，按声明类型全名认），
/// 以及 getter——getter 不一定纯，但复用键要求它出自同一条机器指令（`ReuseKey`），那只是降层 / 传播把一次调用抄到了几处。
/// 以前按名字（Sqrt / Min / op_Addition …）认，游戏代码里同名的方法有副作用时会被跨指令并掉一次调用。
/// </summary>
fn is_pure_call(call: &SemanticExpression) -> bool {
    KnownPureCalls::is_pure(call) || KnownPureCalls::is_pure_value_getter(call) || is_getter(call)
}
fn is_getter(call: &SemanticExpression) -> bool {
    let SemanticExpressionKind::Call {
        method,
        display_name,
        ..
    } = &call.kind
    else {
        return false;
    };
    let name = match method {
        Some(method) => method.name.as_ref(),
        None => display_name.as_ref(),
    };
    name.starts_with("get_")
}
fn mentions_local(expression: &Arc<SemanticExpression>, id: i32) -> bool {
    SemanticExpressionWalk::all(Some(expression))
        .iter()
        .any(|node| local_id(node) == Some(id))
}
/// <summary>
/// 复用用的键：`Fingerprint` 再带上其中每个读内存的节点（字段、数组元素、getter）出自哪几条机器指令。
/// 同一条指令的值被降层 / 传播抄到多处，才是同一个值；出自不同指令的两次读，机器码里就读了两次（clang 只会合并，
/// 不会凭空多读），源码也读了两次——并成一个局部既不忠实，隔着调用 / 写（另一个对象的 setter、数组元素写）也不可靠。
/// 读内存的节点、调用没有指令证据时无从判断，不复用。纯寄存器算术不受影响。
/// </summary>
fn reuse_key(expression: &Arc<SemanticExpression>) -> Option<String> {
    let mut sites: Vec<String> = Vec::new();
    for item in SemanticExpressionWalk::all(Some(expression)) {
        // 未知值（未绑定 live-in / 被调用破坏的寄存器）、闭包、await、数组分配、stackalloc、裸指针解引用不可跨出现点并成同一个局部。
        if matches!(
            item.kind,
            SemanticExpressionKind::Unknown { .. }
                | SemanticExpressionKind::Lambda { .. }
                | SemanticExpressionKind::Await { .. }
                | SemanticExpressionKind::NewArray { .. }
                | SemanticExpressionKind::StackAlloc { .. }
                | SemanticExpressionKind::Dereference { .. }
        ) {
            return None;
        }
        // 调用（纯的也一样）：出自不同 bl 的两次调用源码里就是两次（g2 GameCamera.HandleIntroSequence 两处内联的
        // `rotation.eulerAngles` 各有一次 Internal_ToEulerRad），并成一个局部既不忠实，也让后面认内联 getter 的趟看不到整棵式子。
        if matches!(
            item.kind,
            SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::ArrayElement { .. }
                | SemanticExpressionKind::Call { .. }
        ) {
            // 没有调用点的纯函数调用是从内联的算式认出来的（`fcmp; fcsel` 认成 Mathf.Min）：没有 bl，源码里就是一次计算，
            // 几份只是传播把它抄到了几处（g2 ModifyMesh 的 minX / maxX 循环，曾把四个 Min / Max 各算两遍、循环后改用抄出来的局部）。
            let site = site_of(&item).or_else(|| {
                if matches!(item.kind, SemanticExpressionKind::Call { .. })
                    && KnownPureCalls::is_pure(&item)
                {
                    Some("inline".to_string())
                } else {
                    None
                }
            })?;
            sites.push(site);
        }
    }
    let fp = fingerprint(expression);
    if sites.is_empty() {
        Some(fp)
    } else {
        Some(format!("{fp}@{}", sites.join(";")))
    }
}
fn site_of(expression: &SemanticExpression) -> Option<String> {
    let mut sites: BTreeSet<u64> = BTreeSet::new();
    for item in expression.evidence.items() {
        if item.source_kind == EvidenceSourceKind::Instruction
            && let Some(address) = item.address_start
        {
            sites.insert(address);
        }
    }
    if sites.is_empty() {
        None
    } else {
        Some(
            sites
                .iter()
                .map(|address| address.to_string())
                .collect::<Vec<_>>()
                .join(","),
        )
    }
}
fn fingerprint(expression: &SemanticExpression) -> String {
    let mut builder = String::new();
    append_fingerprint(&mut builder, Some(expression));
    builder
}
fn append_fingerprint(builder: &mut String, expression: Option<&SemanticExpression>) {
    let Some(expression) = expression else {
        builder.push('n');
        return;
    };
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => {
            builder.push_str(&format!("L:{id}"));
        }
        SemanticExpressionKind::Parameter { index, .. } => {
            builder.push_str(&format!("P:{index}"));
        }
        SemanticExpressionKind::Constant { value, .. } => {
            builder.push_str("C:");
            builder.push_str(&format_const(value));
        }
        SemanticExpressionKind::Field {
            key,
            receiver,
            is_static,
        } => {
            builder.push_str("F:");
            builder.push(if *is_static { 's' } else { 'i' });
            builder.push(':');
            builder.push_str(&key.declaring_type.name);
            builder.push('.');
            builder.push_str(&key.name);
            builder.push(':');
            append_fingerprint(builder, receiver.as_ref().map(|item| item.as_ref()));
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } => {
            builder.push_str("B:");
            builder.push_str(normalize_operator(operator));
            builder.push(':');
            append_fingerprint(builder, Some(left));
            builder.push(':');
            append_fingerprint(builder, Some(right));
        }
        SemanticExpressionKind::Unary { operator, operand } => {
            builder.push_str("U:");
            builder.push_str(normalize_operator(operator));
            builder.push(':');
            // 转换/截断/扩展/位转型/类型测试的结果类型是表达式语义的一部分（(byte)x != (short)x，(int)x != (uint)x，(float)x != (double)x）。
            if matches!(
                operator.as_ref(),
                "as" | "cast"
                    | "is"
                    | "truncate"
                    | "zero_extend"
                    | "sign_extend"
                    | "int_convert"
                    | "uint_convert"
                    | "float_convert"
                    | "bit_cast"
                    | "reinterpret"
                    | "unbox"
            ) {
                append_constraint(builder, &expression.ty);
                builder.push(':');
            }
            append_fingerprint(builder, Some(operand));
        }
        SemanticExpressionKind::Call {
            method,
            display_name,
            receiver,
            arguments,
            ..
        } => {
            builder.push_str("K:");
            if let Some(method) = method {
                append_type(builder, &method.declaring_type);
                builder.push_str("::");
                for generic in method.generic_arguments.iter() {
                    builder.push('<');
                    append_type(builder, generic);
                    builder.push('>');
                }
            }
            builder.push_str(display_name);
            builder.push(':');
            if let TypeConstraint::ManagedReference {
                ty: Some(result), ..
            } = &expression.ty
            {
                append_type(builder, result);
                builder.push(':');
            }
            append_fingerprint(builder, receiver.as_ref().map(|item| item.as_ref()));
            for argument in arguments.iter() {
                builder.push(':');
                append_fingerprint(builder, Some(argument));
            }
        }
        SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            members,
            collection_items,
            ..
        } => {
            builder.push_str("N:");
            append_type(builder, object_type);
            if !members.is_empty() {
                builder.push('{');
                for member in members.iter() {
                    builder.push_str(&member.name);
                    builder.push(',');
                }
                builder.push('}');
            }
            if !collection_items.is_empty() {
                builder.push('[');
                for item in collection_items.iter() {
                    builder.push_str(
                        item.method
                            .as_ref()
                            .map(|method| method.name.as_ref())
                            .unwrap_or(""),
                    );
                    builder.push('/');
                    builder.push_str(&item.arity.to_string());
                    builder.push(',');
                }
                builder.push(']');
            }
            for argument in arguments.iter() {
                builder.push(':');
                append_fingerprint(builder, Some(argument));
            }
        }
        SemanticExpressionKind::NewArray { .. } => {
            builder.push_str("NA:");
            if let SemanticExpressionKind::NewArray { element_type, .. } = &expression.kind {
                append_type(builder, element_type);
            }
            for operand in expression.operands() {
                builder.push(':');
                append_fingerprint(builder, Some(&operand));
            }
        }
        SemanticExpressionKind::Await { expression: inner } => {
            builder.push_str("AW:");
            append_fingerprint(builder, Some(inner));
        }
        SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            extra_indices,
        } => {
            builder.push_str("A:");
            append_fingerprint(builder, Some(array));
            builder.push(':');
            append_fingerprint(builder, Some(index));
            if let Some(trailing) = second {
                builder.push(',');
                append_fingerprint(builder, Some(trailing));
            }
            if !extra_indices.is_empty() {
                for extra in extra_indices.iter() {
                    builder.push(',');
                    append_fingerprint(builder, Some(extra));
                }
            }
        }
        SemanticExpressionKind::Dereference { pointer } => {
            builder.push_str("D:");
            append_constraint(builder, &expression.ty);
            builder.push(':');
            append_fingerprint(builder, Some(pointer));
        }
        SemanticExpressionKind::AddressOf { target } => {
            builder.push_str("AO:");
            append_fingerprint(builder, Some(target));
        }
        SemanticExpressionKind::StackAlloc {
            element_type,
            count,
            ..
        } => {
            builder.push_str("SA:");
            append_constraint(builder, element_type);
            builder.push(':');
            append_fingerprint(builder, Some(count));
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } => {
            // 名字与实参都是这次计算的一部分：只写类型名时，
            // ptr.add(off, keys).get_inTangent() 与 ptr.add(off, lastKeys).get_inTangent() 会并成同一个局部。
            builder.push_str("I:");
            builder.push_str(name);
            builder.push(':');
            builder.push_str(&access_width.to_string());
            for argument in arguments.iter() {
                builder.push(':');
                append_fingerprint(builder, Some(argument));
            }
        }
        SemanticExpressionKind::Unknown { reason, address } => {
            builder.push_str("?:");
            match address {
                Some(value) => builder.push_str(&format!("{value:X}")),
                None => builder.push('n'),
            }
            builder.push(':');
            builder.push_str(reason);
        }
        SemanticExpressionKind::Lambda { .. } => {
            builder.push_str("?Lambda");
        }
    }
}
fn append_constraint(builder: &mut String, ty: &TypeConstraint) {
    match ty {
        TypeConstraint::ManagedReference { ty: Some(key), .. } => {
            builder.push_str("ref:");
            append_type(builder, key);
        }
        TypeConstraint::ManagedValue { ty: key, .. } => {
            builder.push_str("val:");
            append_type(builder, key);
        }
        TypeConstraint::Integer {
            width,
            signedness,
            is_character,
            ..
        } => {
            builder.push_str(&format!(
                "i{width}:{signedness:?}{}",
                if *is_character { ":c" } else { "" }
            ));
        }
        TypeConstraint::Enum { ty: key, .. } => {
            builder.push_str("enum:");
            append_type(builder, key);
        }
        TypeConstraint::Float { width, .. } => {
            builder.push_str(&format!("f{width}"));
        }
        other => {
            builder.push_str(other.variant_name());
        }
    }
}
fn append_type(builder: &mut String, ty: &TypeKey) {
    builder.push_str(&ty.full_name());
    let arguments = ty.arguments();
    if arguments.is_empty() {
        return;
    }
    builder.push('<');
    for (index, argument) in arguments.iter().enumerate() {
        if index != 0 {
            builder.push(',');
        }
        append_type(builder, argument);
    }
    builder.push('>');
}
fn format_const(value: &ConstValue) -> String {
    match value {
        ConstValue::Null => "null".to_string(),
        ConstValue::Bool(v) => {
            if *v {
                "True".to_string()
            } else {
                "False".to_string()
            }
        }
        ConstValue::Char(v) => v.to_string(),
        ConstValue::I8(v) => v.to_string(),
        ConstValue::I16(v) => v.to_string(),
        ConstValue::I32(v) => v.to_string(),
        ConstValue::I64(v) => v.to_string(),
        ConstValue::U8(v) => v.to_string(),
        ConstValue::U16(v) => v.to_string(),
        ConstValue::U32(v) => v.to_string(),
        ConstValue::U64(v) => v.to_string(),
        ConstValue::F32(v) => format_float_f32(*v),
        ConstValue::F64(v) => format_float_f64(*v),
        ConstValue::Str(v) => v.to_string(),
        ConstValue::Type(v) => v.to_string(),
        ConstValue::Undef => "undef".to_string(),
        ConstValue::Other(v) => v.clone(),
    }
}
fn format_float_f32(value: f32) -> String {
    // C# `ToString("R")` 的等价目标是可往返且互不混淆的写法；指纹只在本次运行内比较，
    // 故用 Rust 的往返格式（`{:?}`），±0 与 NaN 的拼写差异不影响等价关系。
    format!("{value:?}")
}
fn format_float_f64(value: f64) -> String {
    format!("{value:?}")
}
