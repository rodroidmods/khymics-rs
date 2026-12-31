//! Port of `Khymics.Decompiler/Semantics/ImplicitCheckFolding.GuardedAccess.cs`
//! (additional `impl ImplicitCheckFolding` block; free entry `guarded_access_entry`
//! 是因为 core 的 SemanticMethod 不是 partial-safe 的宿主类型，impl 块仍保留同名方法面)。

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};

use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticMethod,
    SemanticStatementKind,
};

use super::implicit_check_folding::{ImplicitCheckFolding, throws_runtime_exception};
use super::semantic_constants::SemanticConstants;

impl ImplicitCheckFolding {}

pub(crate) fn guarded_access_entry(
    condition: &Arc<SemanticExpression>,
    true_block: i32,
    false_block: i32,
    blocks: &IndexMap<i32, SemanticBlock>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    definitions: &IndexMap<i32, Vec<Arc<SemanticExpression>>>,
) -> Option<i32> {
    guarded_access_inner(
        condition,
        true_block,
        false_block,
        blocks,
        assignments,
        definitions,
    )
}

fn guarded_access_inner(
    condition_input: &Arc<SemanticExpression>,
    true_block: i32,
    false_block: i32,
    blocks: &IndexMap<i32, SemanticBlock>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    definitions: &IndexMap<i32, Vec<Arc<SemanticExpression>>>,
) -> Option<i32> {
    let (condition, negated) = {
        let mut negated = false;
        let mut current = resolve(condition_input, assignments);
        while let SemanticExpressionKind::Unary {
            operator, operand, ..
        } = &current.kind
        {
            if !matches!(operator.as_ref(), "!" | "not") {
                break;
            }
            negated = !negated;
            current = resolve(operand, assignments);
        }
        (current, negated)
    };
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &condition.kind
    else {
        return None;
    };
    let (when_true, when_false) = if negated {
        (false_block, true_block)
    } else {
        (true_block, false_block)
    };
    if let Some(bounds) = bounds_compare(operator, left, right, assignments, definitions) {
        let (kept, failing) = if bounds.in_range_when_true {
            (when_true, when_false)
        } else {
            (when_false, when_true)
        };
        if throws_runtime_exception_pub(failing, "IndexOutOfRangeException", blocks)
            && let Some(SemanticExpressionKind::ArrayElement { .. }) =
                first_effect_guarded(kept, blocks, Some((&bounds.array, assignments)))
                    .map(|e| e.kind.clone())
            && let Some(element) =
                first_effect_guarded(kept, blocks, Some((&bounds.array, assignments)))
            && guards(&bounds, &element, assignments)
        {
            return Some(kept);
        }
        return None;
    }
    if matches!(operator.as_ref(), "==" | "!=") {
        let (value, other) = if is_null(right) {
            (left, right)
        } else {
            (right, left)
        };
        if !is_null(other) || is_null(value) {
            return None;
        }
        let (failing, kept) = if operator.as_ref() == "==" {
            (when_true, when_false)
        } else {
            (when_false, when_true)
        };
        if !throws_runtime_exception_pub(failing, "NullReferenceException", blocks) {
            return None;
        }
        let first = first_effect_guarded(kept, blocks, None)?;
        let dereferenced = dereferenced_by(&first)?;
        return guards_null_of(value, &dereferenced, assignments, definitions).then_some(kept);
    }
    None
}

fn throws_runtime_exception_pub(
    block_id: i32,
    name: &str,
    blocks: &IndexMap<i32, SemanticBlock>,
) -> bool {
    throws_runtime_exception(block_id, name, blocks)
}

struct Bounds {
    array: Arc<SemanticExpression>,
    dimension: i32,
    index: Arc<SemanticExpression>,
    in_range_when_true: bool,
}

fn bounds_compare(
    operator: &Arc<str>,
    left: &Arc<SemanticExpression>,
    right: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    definitions: &IndexMap<i32, Vec<Arc<SemanticExpression>>>,
) -> Option<Bounds> {
    if !matches!(
        operator.as_ref(),
        "<" | "<=" | ">" | ">=" | "<u" | "<=u" | ">u" | ">=u"
    ) {
        return None;
    }
    let op = operator.trim_end_matches('u');
    let length_left = length_of(left, assignments, definitions);
    let length_right = length_of(right, assignments, definitions);
    if let Some((array, dimension)) = &length_right
        && length_left.is_none()
    {
        return match op {
            "<" | ">=" => Some(Bounds {
                array: array.clone(),
                dimension: *dimension,
                index: left.clone(),
                in_range_when_true: op == "<",
            }),
            ">" | "<=" => preceding_index(left).map(|index| Bounds {
                array: array.clone(),
                dimension: *dimension,
                index,
                in_range_when_true: op == "<=",
            }),
            _ => None,
        };
    }
    if let Some((array, dimension)) = &length_left
        && length_right.is_none()
    {
        return match op {
            ">" | "<=" => Some(Bounds {
                array: array.clone(),
                dimension: *dimension,
                index: right.clone(),
                in_range_when_true: op == ">",
            }),
            "<" | ">=" => preceding_index(right).map(|index| Bounds {
                array: array.clone(),
                dimension: *dimension,
                index,
                in_range_when_true: op == ">=",
            }),
            _ => None,
        };
    }
    None
}

fn preceding_index(bound: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
    let value = SemanticConstants::try_int64(bound)?;
    (value >= 1).then(|| {
        Arc::new(SemanticExpression::constant(
            khymics_core::ir::ConstValue::I64(value - 1),
            bound.ty.clone(),
            bound.evidence.clone(),
        ))
    })
}

fn length_of(
    expression: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    definitions: &IndexMap<i32, Vec<Arc<SemanticExpression>>>,
) -> Option<(Arc<SemanticExpression>, i32)> {
    let value = peel_width(expression, assignments);
    let SemanticExpressionKind::Local { id: start_id, .. } = &value.kind else {
        return direct_length(&value, assignments);
    };
    let mut common: Option<(Arc<SemanticExpression>, i32)> = None;
    let mut visited: IndexSet<i32> = IndexSet::new();
    let mut pending: Vec<i32> = vec![*start_id];
    while let Some(id) = pending.pop() {
        if !visited.insert(id) {
            continue;
        }
        if visited.len() > 16 {
            return None;
        }
        let Some(defined) = definitions.get(&id).filter(|v| !v.is_empty()) else {
            return None;
        };
        for definition in defined.clone() {
            let peeled = peel_width(&definition, assignments);
            if let SemanticExpressionKind::Local { id: copied, .. } = &peeled.kind {
                pending.push(*copied);
                continue;
            }
            let Some(candidate) = direct_length(&peeled, assignments) else {
                return None;
            };
            if !is_stable_array(&candidate.0, definitions) {
                return None;
            }
            if let Some((seen_array, seen_dim)) = &common
                && (*seen_dim != candidate.1 || !same_value(seen_array, &candidate.0, assignments))
            {
                return None;
            }
            common = Some(candidate);
        }
    }
    common
}

fn direct_length(
    value: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Option<(Arc<SemanticExpression>, i32)> {
    match &value.kind {
        SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            is_static: false,
            ..
        } if key.name.as_ref() == "Length"
            && is_array_value(receiver, assignments)
            && !is_multi_dimensional_array(receiver, assignments) =>
        {
            Some((receiver.clone(), -1))
        }
        SemanticExpressionKind::Call {
            display_name,
            receiver: Some(receiver),
            arguments,
            ..
        } if display_name.as_ref() == "get_Length"
            && arguments.is_empty()
            && is_array_value(receiver, assignments)
            && !is_multi_dimensional_array(receiver, assignments) =>
        {
            Some((receiver.clone(), -1))
        }
        SemanticExpressionKind::Call {
            display_name,
            receiver: Some(receiver),
            arguments,
            ..
        } if display_name.as_ref() == "GetLength"
            && arguments.len() == 1
            && is_array_value(receiver, assignments)
            && SemanticConstants::try_int64(&arguments[0])
                .is_some_and(|k| (0..=1).contains(&(k as i32))) =>
        {
            Some((
                receiver.clone(),
                SemanticConstants::try_int64(&arguments[0]).expect("checked") as i32,
            ))
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if name.as_ref() == "load.unknown"
            && arguments.len() == 2
            && SemanticConstants::try_int64(&arguments[1])
                == Some(khymics_core::ir::ManagedArrayType::LENGTH_OFFSET as i64)
            && is_array_value(&Arc::new(arguments[0].clone()), assignments)
            && !is_multi_dimensional_array(&Arc::new(arguments[0].clone()), assignments) =>
        {
            Some((Arc::new(arguments[0].clone()), -1))
        }
        _ => None,
    }
}

fn is_stable_array(
    array: &Arc<SemanticExpression>,
    definitions: &IndexMap<i32, Vec<Arc<SemanticExpression>>>,
) -> bool {
    match &array.kind {
        SemanticExpressionKind::Local { id, .. } => definitions
            .get(id)
            .is_some_and(|defined| defined.len() == 1),
        SemanticExpressionKind::Parameter { .. } => true,
        _ => false,
    }
}

fn guards(
    bounds: &Bounds,
    element: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    let SemanticExpressionKind::ArrayElement {
        array,
        index,
        second,
        ..
    } = &element.kind
    else {
        return false;
    };
    if !same_value(array, &bounds.array, assignments) {
        return false;
    }
    match bounds.dimension {
        -1 => second.is_none() && same_index(index, &bounds.index, assignments),
        0 => second.is_some() && same_index(index, &bounds.index, assignments),
        1 => second
            .as_ref()
            .is_some_and(|second| same_index(second, &bounds.index, assignments)),
        _ => false,
    }
}

fn same_index(
    left: &Arc<SemanticExpression>,
    right: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    same_value(
        &peel_width(left, assignments),
        &peel_width(right, assignments),
        assignments,
    )
}

fn same_value(
    left: &Arc<SemanticExpression>,
    right: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    if matches!((&left.kind, &right.kind),
        (SemanticExpressionKind::Local { id: a, .. }, SemanticExpressionKind::Local { id: b, .. }) if a == b)
    {
        return true;
    }
    let left_resolved = resolve(left, assignments);
    let right_resolved = resolve(right, assignments);
    match (&left_resolved.kind, &right_resolved.kind) {
        (
            SemanticExpressionKind::Local { id: a, .. },
            SemanticExpressionKind::Local { id: b, .. },
        ) => a == b,
        (
            SemanticExpressionKind::Parameter { index: a, .. },
            SemanticExpressionKind::Parameter { index: b, .. },
        ) => a == b,
        (SemanticExpressionKind::Constant { .. }, SemanticExpressionKind::Constant { .. }) => {
            SemanticConstants::try_int64(&left_resolved).is_some()
                && SemanticConstants::try_int64(&left_resolved)
                    == SemanticConstants::try_int64(&right_resolved)
        }
        (
            SemanticExpressionKind::Field {
                key: ka,
                receiver: ra,
                is_static: sa,
            },
            SemanticExpressionKind::Field {
                key: kb,
                receiver: rb,
                is_static: sb,
            },
        ) => {
            ka == kb
                && sa == sb
                && match (ra, rb) {
                    (None, None) => true,
                    (Some(a), Some(b)) => same_value(a, b, assignments),
                    _ => false,
                }
        }
        (
            SemanticExpressionKind::Unary {
                operator: oa,
                operand: pa,
            },
            SemanticExpressionKind::Unary {
                operator: ob,
                operand: pb,
            },
        ) => oa == ob && same_value(pa, pb, assignments),
        (
            SemanticExpressionKind::Binary {
                operator: oa,
                left: la,
                right: ra,
            },
            SemanticExpressionKind::Binary {
                operator: ob,
                left: lb,
                right: rb,
            },
        ) => oa == ob && same_value(la, lb, assignments) && same_value(ra, rb, assignments),
        _ => false,
    }
}

fn dereferenced_by(access: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
    match &access.kind {
        SemanticExpressionKind::Field {
            receiver: Some(receiver),
            is_static: false,
            ..
        } => Some(receiver.clone()),
        SemanticExpressionKind::Call {
            receiver: Some(receiver),
            ..
        } => Some(receiver.clone()),
        SemanticExpressionKind::ArrayElement { array, .. } => Some(array.clone()),
        _ => None,
    }
}

fn first_effect_guarded(
    start: i32,
    blocks: &IndexMap<i32, SemanticBlock>,
    guarded: Option<(
        &Arc<SemanticExpression>,
        &IndexMap<i32, Arc<SemanticExpression>>,
    )>,
) -> Option<Arc<SemanticExpression>> {
    let mut current = start;
    for _ in 0..4 {
        let block = blocks.get(&current)?;
        let mut next: Option<i32> = None;
        let mut returned: Option<Arc<SemanticExpression>> = None;
        let mut stop = false;
        for statement in block.statements.iter() {
            match &statement.kind {
                SemanticStatementKind::Branch { target_block } => {
                    next = Some(*target_block);
                    break;
                }
                SemanticStatementKind::ConditionalBranch { condition, .. } => {
                    returned = first_effect_in_guarded(condition, guarded);
                    stop = true;
                    break;
                }
                SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                {
                    if let Some(found) = first_effect_in_guarded(value, guarded) {
                        returned = Some(found);
                        stop = true;
                        break;
                    }
                }
                SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::ArrayElement { .. }) =>
                {
                    let SemanticExpressionKind::ArrayElement {
                        array,
                        index,
                        second,
                        ..
                    } = &target.kind
                    else {
                        unreachable!()
                    };
                    returned = first_effect_in_guarded(array, guarded)
                        .or_else(|| first_effect_in_guarded(index, guarded))
                        .or_else(|| {
                            second
                                .as_ref()
                                .and_then(|s| first_effect_in_guarded(s, guarded))
                        })
                        .or_else(|| first_effect_in_guarded(value, guarded))
                        .or_else(|| Some(target.clone()));
                    stop = true;
                    break;
                }
                SemanticStatementKind::Assign { target, value }
                    if matches!(
                        &target.kind,
                        SemanticExpressionKind::Field {
                            is_static: false,
                            ..
                        }
                    ) =>
                {
                    let SemanticExpressionKind::Field {
                        receiver: Some(receiver),
                        ..
                    } = &target.kind
                    else {
                        unreachable!()
                    };
                    returned = first_effect_in_guarded(receiver, guarded)
                        .or_else(|| first_effect_in_guarded(value, guarded))
                        .or_else(|| Some(target.clone()));
                    stop = true;
                    break;
                }
                SemanticStatementKind::Expression { value } => {
                    if let Some(found) = first_effect_in_guarded(value, guarded) {
                        returned = Some(found);
                        stop = true;
                        break;
                    }
                }
                SemanticStatementKind::Return { value: Some(value) } => {
                    returned = first_effect_in_guarded(value, guarded);
                    stop = true;
                    break;
                }
                _ => {
                    stop = true;
                    break;
                }
            }
        }
        if stop {
            return returned;
        }
        current = next?;
    }
    None
}

fn first_effect_in_guarded(
    expression: &Arc<SemanticExpression>,
    guarded: Option<(
        &Arc<SemanticExpression>,
        &IndexMap<i32, Arc<SemanticExpression>>,
    )>,
) -> Option<Arc<SemanticExpression>> {
    match guarded {
        None => first_effect_plain(expression),
        Some((array, assignments)) => match &expression.kind {
            SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Constant { .. } => None,
            SemanticExpressionKind::Unary { operand, .. } => {
                first_effect_in_guarded(operand, guarded)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
                ..
            } => first_effect_in_guarded(left, guarded)
                .or_else(|| first_effect_in_guarded(right, guarded))
                .or_else(|| matches!(operator.as_ref(), "/" | "%").then_some(expression.clone())),
            SemanticExpressionKind::Field { receiver, .. } => receiver
                .as_ref()
                .and_then(|r| first_effect_in_guarded(r, guarded)),
            SemanticExpressionKind::ArrayElement {
                array: elem_array,
                index,
                second,
                ..
            } => first_effect_in_guarded(elem_array, guarded)
                .or_else(|| first_effect_in_guarded(index, guarded))
                .or_else(|| {
                    second
                        .as_ref()
                        .and_then(|s| first_effect_in_guarded(s, guarded))
                })
                .or_else(|| {
                    same_value(elem_array, array, assignments).then_some(expression.clone())
                }),
            SemanticExpressionKind::Call {
                inlined_accessor,
                receiver,
                arguments,
                ..
            } if *inlined_accessor == khymics_core::ir::InlinedAccessorKind::Getter => receiver
                .as_ref()
                .and_then(|r| first_effect_in_guarded(r, guarded)),
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                if let Some(receiver) = receiver
                    && let Some(found) = first_effect_in_guarded(receiver, guarded)
                {
                    return Some(found);
                }
                for argument in arguments.iter() {
                    if let Some(found) =
                        first_effect_in_guarded(&Arc::new(argument.clone()), guarded)
                    {
                        return Some(found);
                    }
                }
                Some(expression.clone())
            }
            _ => Some(expression.clone()),
        },
    }
}

fn first_effect_plain(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
    match &expression.kind {
        SemanticExpressionKind::Local { .. }
        | SemanticExpressionKind::Parameter { .. }
        | SemanticExpressionKind::Constant { .. } => None,
        SemanticExpressionKind::Unary { operand, .. } => first_effect_plain(operand),
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
            ..
        } => first_effect_plain(left)
            .or_else(|| first_effect_plain(right))
            .or_else(|| matches!(operator.as_ref(), "/" | "%").then_some(expression.clone())),
        SemanticExpressionKind::Field {
            receiver: None,
            is_static: true,
            ..
        } => None,
        SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } if matches!(
            &receiver.kind,
            SemanticExpressionKind::Parameter { index: -1, .. }
        ) =>
        {
            first_effect_plain(receiver)
        }
        SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } => first_effect_plain(receiver).or_else(|| Some(expression.clone())),
        SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            ..
        } => first_effect_plain(array)
            .or_else(|| first_effect_plain(index))
            .or_else(|| second.as_ref().and_then(|s| first_effect_plain(s)))
            .or_else(|| Some(expression.clone())),
        SemanticExpressionKind::Call {
            receiver,
            arguments,
            ..
        } => {
            if let Some(receiver) = receiver
                && let Some(found) = first_effect_plain(receiver)
            {
                return Some(found);
            }
            for argument in arguments.iter() {
                if let Some(found) = first_effect_plain(&Arc::new(argument.clone())) {
                    return Some(found);
                }
            }
            Some(expression.clone())
        }
        _ => Some(expression.clone()),
    }
}

fn guards_null_of(
    checked_value: &Arc<SemanticExpression>,
    dereferenced: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    definitions: &IndexMap<i32, Vec<Arc<SemanticExpression>>>,
) -> bool {
    if same_value(dereferenced, checked_value, assignments) {
        return true;
    }
    let peeled_checked = peel_width(checked_value, assignments);
    let SemanticExpressionKind::Local { id, .. } = &peeled_checked.kind else {
        return false;
    };
    let Some(defined) = definitions.get(id).filter(|v| v.len() >= 2) else {
        return false;
    };
    let mut saw_target = false;
    for definition in defined.clone() {
        if same_value(dereferenced, &definition, assignments) {
            saw_target = true;
            continue;
        }
        let peeled = peel_width(&definition, assignments);
        if same_value(dereferenced, &peeled, assignments) {
            saw_target = true;
            continue;
        }
        if SemanticConstants::try_int64(&peeled).is_some_and(|c| c != 0) {
            continue;
        }
        return false;
    }
    saw_target
}

fn resolve(
    expression: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Arc<SemanticExpression> {
    let mut current = expression.clone();
    let mut seen: std::collections::HashSet<i32> = std::collections::HashSet::new();
    while let SemanticExpressionKind::Local { id, .. } = &current.kind {
        if !seen.insert(*id) {
            break;
        }
        let Some(value) = assignments.get(id) else {
            break;
        };
        current = value.clone();
    }
    current
}

fn peel_width(
    expression: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Arc<SemanticExpression> {
    let mut current = resolve(expression, assignments);
    while let SemanticExpressionKind::Unary {
        operator, operand, ..
    } = &current.kind
    {
        if !matches!(
            operator.as_ref(),
            "uint_convert" | "int_convert" | "truncate" | "zero_extend" | "sign_extend" | "cast"
        ) {
            break;
        }
        current = resolve(operand, assignments);
    }
    peel_zero_extend(&current, assignments)
}

fn peel_zero_extend(
    expression: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Arc<SemanticExpression> {
    let mut current = resolve(expression, assignments);
    while let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
        ..
    } = &current.kind
    {
        if !matches!(operator.as_ref(), "&" | "and") {
            break;
        }
        if is_zero_extend_mask(right) {
            current = resolve(left, assignments);
            continue;
        }
        if is_zero_extend_mask(left) {
            current = resolve(right, assignments);
            continue;
        }
        break;
    }
    current
}

fn is_zero_extend_mask(expression: &SemanticExpression) -> bool {
    SemanticConstants::try_int64(expression)
        .is_some_and(|mask| matches!(mask as u64, 0xFF | 0xFFFF | 0xFFFF_FFFF))
}

fn is_array_value(
    expression: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    if khymics_core::ir::ManagedArrayType::is_array(&expression.ty) {
        return true;
    }
    let current = resolve(expression, assignments);
    if khymics_core::ir::ManagedArrayType::is_array(&current.ty)
        || matches!(current.kind, SemanticExpressionKind::NewArray { .. })
    {
        return true;
    }
    matches!(&current.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
        if matches!(name.as_ref(), "call.unknown" | "call.indirect") && arguments.len() >= 2
            && is_type_info_operand_local(&Arc::new(arguments[0].clone()), assignments))
}

fn is_type_info_operand_local(
    expression: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    let current = resolve(expression, assignments);
    matches!(&current.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
        if name.as_ref().starts_with("metadata.type:") || name.as_ref().starts_with("metadata.candidate:"))
}

fn is_multi_dimensional_array(
    expression: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    khymics_core::ir::ManagedArrayType::rank_of(&expression.ty) >= 2
        || khymics_core::ir::ManagedArrayType::rank_of(&resolve(expression, assignments).ty) >= 2
}

fn is_null(expression: &SemanticExpression) -> bool {
    matches!(
        &expression.kind,
        SemanticExpressionKind::Constant {
            value: ConstValue::Null,
            ..
        }
    ) || (matches!(&expression.kind, SemanticExpressionKind::Constant { .. })
        && SemanticConstants::try_int64(expression) == Some(0))
}

use khymics_core::ir::ConstValue;

#[allow(dead_code)]
fn _method_marker(_: &SemanticMethod) {}
