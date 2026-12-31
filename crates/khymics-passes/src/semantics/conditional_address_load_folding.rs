//! Port of `Khymics.Decompiler/Semantics/ConditionalAddressLoadFolding.cs`.

use std::cell::{Cell, RefCell};
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};

use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};

use super::access_path_folding::AccessPathFolding;
use super::address_form::AddressForm;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;

/// C# `{struct}Result`（`SemanticMethod Method, int Folded`）— 内部；公开 `apply` 保持既有签名。
pub struct ConditionalAddressLoadFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// `ldr x0, [csel(c, &a.f, &b.g)]`：读搬进两臂 `c ? load(A) : load(B)`；
/// `str x0, [csel(...)]` 则在该句拆菱形。只在至少一臂是对象内部地址或栈帧地址时做。
pub struct ConditionalAddressLoadFolding;

impl ConditionalAddressLoadFolding {
    pub fn apply(method: SemanticMethod, frame_only: bool) -> SemanticMethod {
        apply_result(method, frame_only).method
    }
}

pub fn apply_result(
    method: SemanticMethod,
    frame_only: bool,
) -> ConditionalAddressLoadFoldingResult {
    let definitions = collect_unified_definitions(&method);
    let folded = Cell::new(0i32);
    let split_locals = RefCell::new(IndexSet::<i32>::new());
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
                    split(
                        expression,
                        &definitions,
                        &mut *split_locals.borrow_mut(),
                        frame_only,
                        &folded,
                    )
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
    let mut result = if folded.get() == 0 {
        method.clone()
    } else {
        SemanticReachability::keep_reachable(&method, &rewritten)
    };
    let mut split_locals = split_locals.into_inner();
    result = split_conditional_address_uses(
        result,
        &definitions,
        &mut split_locals,
        frame_only,
        &folded,
    );
    let total = folded.get();
    if total == 0 {
        return ConditionalAddressLoadFoldingResult { method, folded: 0 };
    }
    ConditionalAddressLoadFoldingResult {
        method: drop_unused_selections(result, &split_locals),
        folded: total,
    }
}

fn split_conditional_address_uses(
    method: SemanticMethod,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    split_locals: &mut IndexSet<i32>,
    frame_only: bool,
    folded: &Cell<i32>,
) -> SemanticMethod {
    let mut blocks: Vec<SemanticBlock> = method.blocks.clone();
    let mut next_block_id = blocks.iter().map(|b| b.id).max().unwrap_or(0) + 1;
    let mut next_local: Option<i32> = None;
    let allocate_local = |blocks: &[SemanticBlock], next_local: &mut Option<i32>| -> i32 {
        if next_local.is_none() {
            let max_id = blocks
                .iter()
                .flat_map(|b| b.statements.iter())
                .flat_map(|s| SemanticExpressionWalk::all_statement(s))
                .filter_map(|node| match &node.kind {
                    SemanticExpressionKind::Local { id, .. } => Some(*id),
                    _ => None,
                })
                .max()
                .unwrap_or(0);
            *next_local = Some(max_id + 1);
        }
        let id = next_local.expect("initialized");
        *next_local = Some(id + 1);
        id
    };
    let mut changed = false;
    let mut block_index = 0usize;
    while block_index < blocks.len() {
        let block = blocks[block_index].clone();
        if matches!(
            block.statements.last().map(|s| &s.kind),
            Some(SemanticStatementKind::IndirectBranch { .. })
        ) {
            block_index += 1;
            continue;
        }
        let mut split_done = false;
        for stmt_index in 0..block.statements.len() {
            let statement = block.statements[stmt_index].clone();
            let mut hoisted: Vec<SemanticStatement> = Vec::new();
            let matched = try_split_address_use(
                &statement,
                definitions,
                frame_only,
                &mut |blocks_snapshot| allocate_local(blocks_snapshot, &mut next_local),
                &blocks,
                &mut hoisted,
            );
            let Some((condition, stmt_true, stmt_false, address_local)) = matched else {
                continue;
            };
            if let Some(used) = address_local {
                split_locals.insert(used);
            }
            let true_id = next_block_id;
            let false_id = next_block_id + 1;
            let cont_id = next_block_id + 2;
            next_block_id += 3;
            let mut prefix: Vec<SemanticStatement> = block.statements[..stmt_index].to_vec();
            prefix.extend(hoisted);
            prefix.push(SemanticStatement {
                kind: SemanticStatementKind::ConditionalBranch {
                    condition,
                    true_block: true_id,
                    false_block: false_id,
                },
                evidence: statement.evidence.clone(),
            });
            let suffix: Vec<SemanticStatement> = block.statements[stmt_index + 1..].to_vec();
            let true_block = SemanticBlock::with_exception_successors(
                true_id,
                vec![stmt_true, branch_stmt(cont_id, &statement.evidence)],
                block.exception_successors.clone(),
            );
            let false_block = SemanticBlock::with_exception_successors(
                false_id,
                vec![stmt_false, branch_stmt(cont_id, &statement.evidence)],
                block.exception_successors.clone(),
            );
            let cont_block = SemanticBlock::with_exception_successors(
                cont_id,
                suffix,
                block.exception_successors.clone(),
            );
            blocks[block_index] = SemanticBlock::with_exception_successors(
                block.id,
                prefix,
                block.exception_successors.clone(),
            );
            blocks.push(true_block);
            blocks.push(false_block);
            blocks.push(cont_block);
            folded.set(folded.get() + 1);
            changed = true;
            split_done = true;
            break;
        }
        let _ = split_done;
        block_index += 1;
    }
    if changed {
        AccessPathFolding::with_blocks(&method, blocks)
    } else {
        method
    }
}

fn branch_stmt(target: i32, evidence: &khymics_core::evidence::EvidenceSet) -> SemanticStatement {
    SemanticStatement {
        kind: SemanticStatementKind::Branch {
            target_block: target,
        },
        evidence: evidence.clone(),
    }
}

fn try_split_address_use(
    statement: &SemanticStatement,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    frame_only: bool,
    allocate_local: &mut dyn FnMut(&[SemanticBlock]) -> i32,
    blocks: &[SemanticBlock],
    hoisted: &mut Vec<SemanticStatement>,
) -> Option<(
    Arc<SemanticExpression>,
    SemanticStatement,
    SemanticStatement,
    Option<i32>,
)> {
    if let SemanticStatementKind::StoreIntrinsic {
        name,
        arguments,
        access_width,
        value_count,
        zero_from,
    } = &statement.kind
        && matches!(name.as_ref(), "store.unknown" | "store.compound")
        && let Some((condition, store_true, store_false, address_local)) = try_split_store(
            name,
            arguments,
            *access_width,
            *value_count,
            *zero_from,
            definitions,
            frame_only,
        )
    {
        return Some((condition, store_true, store_false, address_local));
    }
    // Expression / Assign with a Call or RuntimeIntrinsic call value.
    let (value, wrap_kind) = match &statement.kind {
        SemanticStatementKind::Expression { value } => (value.clone(), 0),
        SemanticStatementKind::Assign { target, value }
            if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
        {
            (value.clone(), 1)
        }
        _ => return None,
    };
    let wrap = |updated: Arc<SemanticExpression>| -> SemanticStatement {
        match (&statement.kind, wrap_kind) {
            (_, 0) => SemanticStatement {
                kind: SemanticStatementKind::Expression { value: updated },
                evidence: statement.evidence.clone(),
            },
            (SemanticStatementKind::Assign { target, .. }, _) => SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: updated,
                },
                evidence: statement.evidence.clone(),
            },
            _ => unreachable!(),
        }
    };
    if let SemanticExpressionKind::Call {
        receiver,
        arguments,
        ..
    } = &value.kind
    {
        if let Some(rec) = receiver
            && let Some((condition, true_rec, false_rec, address_local)) =
                matches_conditional_address(rec, definitions, frame_only, false)
        {
            let pure_args = hoist_impure_arguments(
                arguments,
                -1,
                allocate_local,
                blocks,
                hoisted,
                &statement.evidence,
            );
            return Some((
                condition,
                wrap(replace_call_part(&value, Some(true_rec), &pure_args)),
                wrap(replace_call_part(&value, Some(false_rec), &pure_args)),
                address_local,
            ));
        }
        for (index, argument) in arguments.iter().enumerate() {
            if let Some((condition, true_arg, false_arg, address_local)) =
                matches_conditional_address(
                    &Arc::new(argument.clone()),
                    definitions,
                    frame_only,
                    false,
                )
            {
                let pure_receiver = receiver.as_ref().map(|r| {
                    hoist_if_impure(r, allocate_local, blocks, hoisted, &statement.evidence)
                });
                let pure_args = hoist_impure_arguments(
                    arguments,
                    index as i32,
                    allocate_local,
                    blocks,
                    hoisted,
                    &statement.evidence,
                );
                let mut true_args = pure_args.clone();
                true_args[index] = (*true_arg).clone();
                let mut false_args = pure_args.clone();
                false_args[index] = (*false_arg).clone();
                return Some((
                    condition,
                    wrap(replace_call_part(&value, pure_receiver.clone(), &true_args)),
                    wrap(replace_call_part(&value, pure_receiver, &false_args)),
                    address_local,
                ));
            }
        }
    } else if let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &value.kind
        && matches!(name.as_ref(), "call.unknown" | "call.indirect")
    {
        for (index, argument) in arguments.iter().enumerate() {
            if let Some((condition, true_arg, false_arg, address_local)) =
                matches_conditional_address(
                    &Arc::new(argument.clone()),
                    definitions,
                    frame_only,
                    false,
                )
            {
                let pure_args = hoist_impure_arguments(
                    arguments,
                    index as i32,
                    allocate_local,
                    blocks,
                    hoisted,
                    &statement.evidence,
                );
                let mut true_args = pure_args.clone();
                true_args[index] = (*true_arg).clone();
                let mut false_args = pure_args.clone();
                false_args[index] = (*false_arg).clone();
                let make = |args: &[SemanticExpression]| {
                    let mut expr = (*value).clone();
                    if let SemanticExpressionKind::RuntimeIntrinsic { arguments: a, .. } =
                        &mut expr.kind
                    {
                        *a = Arc::from(args.to_vec());
                    }
                    Arc::new(expr)
                };
                return Some((
                    condition,
                    wrap(make(&true_args)),
                    wrap(make(&false_args)),
                    address_local,
                ));
            }
        }
    }
    None
}

fn replace_call_part(
    call: &Arc<SemanticExpression>,
    receiver: Option<Arc<SemanticExpression>>,
    arguments: &[SemanticExpression],
) -> Arc<SemanticExpression> {
    let mut expr = (**call).clone();
    if let SemanticExpressionKind::Call {
        receiver: r,
        arguments: a,
        ..
    } = &mut expr.kind
    {
        *r = receiver;
        *a = Arc::from(arguments.to_vec());
    }
    Arc::new(expr)
}

fn matches_conditional_address(
    address: &Arc<SemanticExpression>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    frame_only: bool,
    has_explicit_offset: bool,
) -> Option<(
    Arc<SemanticExpression>,
    Arc<SemanticExpression>,
    Arc<SemanticExpression>,
    Option<i32>,
)> {
    let (select, address_local) = selection(address, definitions)?;
    let (cond, raw_true, raw_false) = select_args_of(&select);
    let peeled_true = peel(&raw_true);
    let peeled_false = peel(&raw_false);
    let ok = if frame_only {
        is_frame_address(&peeled_true, definitions) || is_frame_address(&peeled_false, definitions)
    } else {
        is_address(&peeled_true, definitions)
            || is_address(&peeled_false, definitions)
            || differ_by_a_constant(&peeled_true, &peeled_false)
            || (has_explicit_offset
                && (is_addressable_storage(&peeled_true) || is_addressable_storage(&peeled_false)))
    };
    if !ok {
        return None;
    }
    Some((cond, peeled_true, peeled_false, address_local))
}

fn select_args_of(
    select: &Arc<SemanticExpression>,
) -> (
    Arc<SemanticExpression>,
    Arc<SemanticExpression>,
    Arc<SemanticExpression>,
) {
    let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &select.kind else {
        unreachable!();
    };
    (
        Arc::new(arguments[0].clone()),
        Arc::new(arguments[1].clone()),
        Arc::new(arguments[2].clone()),
    )
}

fn is_addressable_storage(expression: &SemanticExpression) -> bool {
    matches!(
        expression.kind,
        SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
    ) && matches!(
        expression.ty,
        TypeConstraint::ManagedValue { .. }
            | TypeConstraint::ManagedByRef { .. }
            | TypeConstraint::ManagedReference { .. }
    )
}

fn hoist_impure_arguments(
    arguments: &[SemanticExpression],
    skip_index: i32,
    allocate_local: &mut dyn FnMut(&[SemanticBlock]) -> i32,
    blocks: &[SemanticBlock],
    hoisted: &mut Vec<SemanticStatement>,
    evidence: &khymics_core::evidence::EvidenceSet,
) -> Vec<SemanticExpression> {
    arguments
        .iter()
        .enumerate()
        .map(|(i, argument)| {
            if i as i32 == skip_index {
                argument.clone()
            } else {
                let updated = hoist_if_impure(
                    &Arc::new(argument.clone()),
                    allocate_local,
                    blocks,
                    hoisted,
                    evidence,
                );
                (*updated).clone()
            }
        })
        .collect()
}

fn hoist_if_impure(
    expression: &Arc<SemanticExpression>,
    allocate_local: &mut dyn FnMut(&[SemanticBlock]) -> i32,
    blocks: &[SemanticBlock],
    hoisted: &mut Vec<SemanticStatement>,
    evidence: &khymics_core::evidence::EvidenceSet,
) -> Arc<SemanticExpression> {
    if matches!(
        expression.kind,
        SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Constant { .. }
    ) {
        return expression.clone();
    }
    let temp = Arc::new(SemanticExpression::local(
        allocate_local(blocks),
        None,
        expression.ty.clone(),
        expression.evidence.clone(),
    ));
    hoisted.push(SemanticStatement {
        kind: SemanticStatementKind::Assign {
            target: temp.clone(),
            value: expression.clone(),
        },
        evidence: evidence.clone(),
    });
    temp
}

#[allow(clippy::too_many_arguments)]
fn try_split_store(
    name: &Arc<str>,
    arguments: &[SemanticExpression],
    access_width: i32,
    value_count: i32,
    zero_from: i32,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    frame_only: bool,
) -> Option<(
    Arc<SemanticExpression>,
    SemanticStatement,
    SemanticStatement,
    Option<i32>,
)> {
    let address_slot = if name.as_ref() == "store.unknown" && matches!(arguments.len(), 2 | 3) {
        1
    } else if name.as_ref() == "store.compound" && arguments.len() >= 2 {
        if arguments.len() >= 3 && SemanticConstants::try_int64(arguments.last()?).is_some() {
            arguments.len() - 2
        } else {
            arguments.len() - 1
        }
    } else {
        return None;
    };
    let has_offset = arguments.len() == address_slot + 2
        && SemanticConstants::try_int64(&arguments[address_slot + 1]).is_some();
    let (condition, true_addr, false_addr, address_local) = matches_conditional_address(
        &Arc::new(arguments[address_slot].clone()),
        definitions,
        frame_only,
        has_offset,
    )?;
    let make = |replacement: &SemanticExpression| SemanticStatement {
        kind: SemanticStatementKind::StoreIntrinsic {
            name: name.clone(),
            arguments: Arc::from(
                arguments
                    .iter()
                    .enumerate()
                    .map(|(i, a)| {
                        if i == address_slot {
                            replacement.clone()
                        } else {
                            a.clone()
                        }
                    })
                    .collect::<Vec<_>>(),
            ),
            access_width,
            value_count,
            zero_from,
        },
        evidence: khymics_core::evidence::EvidenceSet::empty(),
    };
    Some((
        condition,
        make(&true_addr),
        make(&false_addr),
        address_local,
    ))
}

fn split(
    expression: Arc<SemanticExpression>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    split_locals: &mut IndexSet<i32>,
    frame_only: bool,
    folded: &Cell<i32>,
) -> Arc<SemanticExpression> {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
    else {
        return expression;
    };
    if !name.as_ref().starts_with("load.") || arguments.is_empty() {
        return expression;
    }
    let address = Arc::new(arguments[0].clone());
    let rest: Vec<SemanticExpression> = arguments[1..].to_vec();
    // 偏移位上的选择（含嵌套条件偏移树）：递归按条件分配到叶子偏移。
    if !frame_only
        && name.as_ref() == "load.unknown"
        && rest.len() == 1
        && let Some((offset_select, offset_local)) =
            selection(&Arc::new(rest[0].clone()), definitions)
    {
        let (offset_condition, first_offset, second_offset) = select_args_of(&offset_select);
        if is_constant_offset_tree(&first_offset, definitions, 0)
            && is_constant_offset_tree(&second_offset, definitions, 0)
        {
            folded.set(folded.get() + 1);
            if let Some(used) = offset_local {
                split_locals.insert(used);
            }
            let true_load = split(
                replace_load_args(&expression, &address, vec![(*first_offset).clone()]),
                definitions,
                split_locals,
                frame_only,
                folded,
            );
            let false_load = split(
                replace_load_args(&expression, &address, vec![(*second_offset).clone()]),
                definitions,
                split_locals,
                frame_only,
                folded,
            );
            return select_intrinsic(
                &offset_select,
                offset_condition,
                true_load,
                false_load,
                &expression,
            );
        }
    }
    let inline = matches!(&peel(&address).kind, SemanticExpressionKind::RuntimeIntrinsic { name: n, .. }
        if matches!(n.as_ref(), "cselect" | "ssa.select"));
    if !inline && name.as_ref() != "load.unknown" {
        return expression;
    }
    let Some((select, address_local)) = selection(&address, definitions) else {
        return expression;
    };
    let (condition, when_true, when_false) = select_args_of(&select);
    let ok = if frame_only {
        is_frame_address(&peel(&when_true), definitions)
            || is_frame_address(&peel(&when_false), definitions)
            || (is_data_load(&expression)
                && (is_address(&peel(&when_true), definitions)
                    || is_address(&peel(&when_false), definitions)))
    } else {
        is_address(&peel(&when_true), definitions)
            || is_address(&peel(&when_false), definitions)
            || differ_by_a_constant(&peel(&when_true), &peel(&when_false))
    };
    if !ok {
        return expression;
    }
    folded.set(folded.get() + 1);
    if let Some(used) = address_local {
        split_locals.insert(used);
    }
    select_intrinsic(
        &select,
        condition,
        replace_load_args(&expression, &peel(&when_true), rest.clone()),
        replace_load_args(&expression, &peel(&when_false), rest),
        &expression,
    )
}

fn replace_load_args(
    load: &Arc<SemanticExpression>,
    address: &Arc<SemanticExpression>,
    rest: Vec<SemanticExpression>,
) -> Arc<SemanticExpression> {
    let mut expr = (**load).clone();
    if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &mut expr.kind {
        let mut args = vec![(**address).clone()];
        args.extend(rest);
        *arguments = Arc::from(args);
    }
    Arc::new(expr)
}

fn select_intrinsic(
    select: &Arc<SemanticExpression>,
    condition: Arc<SemanticExpression>,
    when_true: Arc<SemanticExpression>,
    when_false: Arc<SemanticExpression>,
    load: &Arc<SemanticExpression>,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression::new(
        SemanticExpressionKind::RuntimeIntrinsic { operation: None,
            name: match &select.kind {
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.clone(),
                _ => Arc::from("ssa.select"),
            },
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
        load.ty.clone(),
        select.evidence.clone(),
    ))
}

/// 收集单赋值定义，并补上多处赋值但展开后都是同一颗条件地址选择、的局部。
fn collect_unified_definitions(method: &SemanticMethod) -> IndexMap<i32, Arc<SemanticExpression>> {
    let mut single = SemanticDefinitions::collect(method);
    let mut by_local: IndexMap<i32, Vec<Arc<SemanticExpression>>> = IndexMap::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                by_local.entry(*id).or_default().push(value.clone());
            }
        }
    }
    for (id, values) in &by_local {
        if single.contains_key(id) || values.len() < 2 {
            continue;
        }
        let resolved: Vec<Option<Arc<SemanticExpression>>> = values
            .iter()
            .map(|value| resolve_select_copy(value, &single))
            .collect();
        if let Some(first) = &resolved[0] {
            if resolved.iter().all(|item| {
                item.as_ref()
                    .is_some_and(|v| SemanticDefinitions::structurally_equal(v, first))
            }) {
                single.insert(*id, first.clone());
            }
        }
    }
    single
}

fn resolve_select_copy(
    expression: &Arc<SemanticExpression>,
    defs: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Option<Arc<SemanticExpression>> {
    let mut current = peel(expression);
    for _ in 0..6 {
        let SemanticExpressionKind::Local { id, .. } = &current.kind else {
            break;
        };
        let Some(next) = defs.get(id) else {
            break;
        };
        current = peel(next);
    }
    if matches!(&current.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
        if matches!(name.as_ref(), "cselect" | "ssa.select") && arguments.len() == 3)
    {
        Some(current)
    } else {
        None
    }
}

/// 选择本身，或单次赋值成选择的局部（返回的第二项是那个局部号）。
fn selection(
    expression: &Arc<SemanticExpression>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Option<(Arc<SemanticExpression>, Option<i32>)> {
    let mut peeled = peel(expression);
    let mut local = None;
    if let SemanticExpressionKind::Local { id, .. } = &peeled.kind
        && let Some(defined) = definitions.get(id)
    {
        local = Some(*id);
        peeled = peel(defined);
    }
    if matches!(&peeled.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
        if matches!(name.as_ref(), "cselect" | "ssa.select") && arguments.len() == 3)
    {
        Some((peeled, local))
    } else {
        None
    }
}

fn is_constant_offset_tree(
    expression: &Arc<SemanticExpression>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    depth: usize,
) -> bool {
    if SemanticConstants::try_int64(expression).is_some() {
        return true;
    }
    if depth >= 4 {
        return false;
    }
    match selection(expression, definitions) {
        Some((select, _)) => {
            let (_, when_true, when_false) = select_args_of(&select);
            is_constant_offset_tree(&when_true, definitions, depth + 1)
                && is_constant_offset_tree(&when_false, definitions, depth + 1)
        }
        None => false,
    }
}

fn differ_by_a_constant(first: &Arc<SemanticExpression>, second: &Arc<SemanticExpression>) -> bool {
    offset_from(first, second) || offset_from(second, first)
}

fn offset_from(plain: &Arc<SemanticExpression>, displaced: &Arc<SemanticExpression>) -> bool {
    let SemanticExpressionKind::Local { id, .. } = &plain.kind else {
        return false;
    };
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &displaced.kind
    else {
        return false;
    };
    if operator.as_ref() != "+" {
        return false;
    }
    (matches!(&left.kind, SemanticExpressionKind::Local { id: left_id, .. } if left_id == id)
        && SemanticConstants::try_int64(right).is_some())
        || (matches!(&right.kind, SemanticExpressionKind::Local { id: right_id, .. } if right_id == id)
            && SemanticConstants::try_int64(left).is_some())
}

fn is_address(
    arm: &Arc<SemanticExpression>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    if is_interior_pointer(arm) {
        return true;
    }
    if let SemanticExpressionKind::Local { id, .. } = &arm.kind
        && let Some(defined) = definitions.get(id)
        && is_interior_pointer(&peel(defined))
    {
        return true;
    }
    AddressForm::of(arm, definitions).is_frame()
}

fn is_frame_address(
    arm: &Arc<SemanticExpression>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    AddressForm::of(arm, definitions).is_frame()
}

/// 读出来的值按类型或指令宽度就是数据，不会是方法指针 / MethodInfo*（指针恒为 8 字节）。
fn is_data_load(load: &Arc<SemanticExpression>) -> bool {
    let access_width = match &load.kind {
        SemanticExpressionKind::RuntimeIntrinsic { access_width, .. } => *access_width,
        _ => 0,
    };
    matches!(access_width, 1 | 2 | 4)
        || matches!(
            load.ty,
            TypeConstraint::Float { .. }
                | TypeConstraint::ManagedValue { .. }
                | TypeConstraint::Enum { .. }
        )
        || matches!(&load.ty, TypeConstraint::Integer { width, .. } if *width > 0 && *width < 64)
        || matches!(
            &load.ty,
            TypeConstraint::ManagedReference { ty: Some(_), .. }
        )
}

/// 读都拆进两臂之后，没人再用的选择赋值删掉。
fn drop_unused_selections(method: SemanticMethod, split_locals: &IndexSet<i32>) -> SemanticMethod {
    if split_locals.is_empty() {
        return method;
    }
    let mut used: IndexSet<i32> = IndexSet::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            let roots: Vec<Arc<SemanticExpression>> = match &statement.kind {
                SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                {
                    vec![value.clone()]
                }
                _ => SemanticExpressionWalk::roots(statement),
            };
            for root in &roots {
                for node in SemanticExpressionWalk::all(Some(root)) {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        used.insert(*id);
                    }
                }
            }
        }
    }
    let dead: IndexSet<i32> = split_locals
        .iter()
        .copied()
        .filter(|id| !used.contains(id))
        .collect();
    if dead.is_empty() {
        return method;
    }
    let is_dead_selection = |statement: &SemanticStatement| -> bool {
        matches!(&statement.kind, SemanticStatementKind::Assign { target, value }
            if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if dead.contains(id))
                && matches!(&peel(value).kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if matches!(name.as_ref(), "cselect" | "ssa.select")))
    };
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    for block in &method.blocks {
        if block.statements.iter().any(is_dead_selection) {
            rewritten.insert(
                block.id,
                SemanticBlock::with_exception_successors(
                    block.id,
                    block
                        .statements
                        .iter()
                        .filter(|s| !is_dead_selection(s))
                        .cloned()
                        .collect::<Vec<_>>(),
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

/// 寄存器宽度的整数转换不改变地址本身。
fn peel(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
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

fn is_interior_pointer(expression: &Arc<SemanticExpression>) -> bool {
    match &expression.kind {
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } => {
            if name.as_ref() == "ptr.add" {
                arguments.iter().any(|part| {
                    SemanticConstants::try_int64(part).is_some_and(|offset| offset != 0)
                }) && arguments.iter().any(|part| {
                    matches!(
                        peel(&Arc::new(part.clone())).ty,
                        TypeConstraint::ManagedReference { .. }
                    )
                })
            } else if matches!(
                name.as_ref(),
                "arm64.store_writeback" | "arm64.load_writeback" | "arm64.address_writeback"
            ) && arguments.len() == 2
            {
                matches!(
                    peel(&Arc::new(arguments[0].clone())).ty,
                    TypeConstraint::ManagedReference { .. }
                ) && SemanticConstants::try_int64(&arguments[1]).is_some_and(|offset| offset != 0)
            } else {
                false
            }
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "+" => {
            (matches!(peel(left).ty, TypeConstraint::ManagedReference { .. })
                && SemanticConstants::try_int64(right).is_some_and(|offset| offset != 0))
                || (matches!(peel(right).ty, TypeConstraint::ManagedReference { .. })
                    && SemanticConstants::try_int64(left).is_some_and(|offset| offset != 0))
        }
        _ => false,
    }
}
