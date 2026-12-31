//! Port of `Khymics.Decompiler/Semantics/SelectAddressSplitting.cs`.

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness,
    TypeConstraint,
};

use super::by_ref_parameter_access_folding::ByRefParameterAccessFolding;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;

/// C# `{struct}Result` — 内部；公开 `apply` 保持既有签名。
pub struct SelectAddressSplittingResult {
    pub method: SemanticMethod,
    pub split: i32,
}

#[derive(Clone)]
struct SelectedAddress {
    condition: Arc<SemanticExpression>,
    true_address: Arc<SemanticExpression>,
    true_offset_delta: i64,
    false_address: Arc<SemanticExpression>,
    false_offset_delta: i64,
    source_local_id: Option<i32>,
}

/// 撤销条件地址选择：纯读上分配进 select；写/读改写拆菱形；`base + select(off)` 等价展开。
pub struct SelectAddressSplitting;

impl SelectAddressSplitting {
    pub fn apply(method: SemanticMethod) -> SemanticMethod {
        apply_result(method).method
    }
}

pub fn apply_result(method: SemanticMethod) -> SelectAddressSplittingResult {
    let original = method.clone();
    let mut current = method;
    let mut total = 0i32;
    // 先把纯读上的条件地址分配进 ssa.select，随后迭代拆条件地址写。
    let (next, loads_split) = distribute_selected_loads(current.clone());
    current = next;
    total += loads_split;
    for _ in 0..8 {
        let (next, split) = split_selected_stores_once(current.clone());
        if split == 0 {
            break;
        }
        current = next;
        total += split;
    }
    if total == 0 {
        SelectAddressSplittingResult {
            method: original,
            split: 0,
        }
    } else {
        SelectAddressSplittingResult {
            method: current,
            split: total,
        }
    }
}

fn distribute_selected_loads(method: SemanticMethod) -> (SemanticMethod, i32) {
    let definitions = SemanticDefinitions::collect(&method);
    let split = std::cell::Cell::new(0i32);
    let rewritten =
        SemanticExpressionMap::map_method(&method, &|expression: Arc<SemanticExpression>| {
            let SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments,
                access_width,
                ..
            } = &expression.kind
            else {
                return expression;
            };
            if name.as_ref() != "load.unknown"
                || !(1..=8).contains(access_width)
                || arguments.is_empty()
                || arguments.len() > 2
            {
                return expression;
            }
            let mut disp = 0i64;
            if arguments.len() == 2 {
                let Some(value) = SemanticConstants::try_int64(&arguments[1]) else {
                    return expression;
                };
                disp = value;
            }
            let distributed = distribute_load(
                &expression,
                &Arc::new(arguments[0].clone()),
                disp,
                &definitions,
                0,
            );
            if std::ptr::eq(distributed.as_ref(), expression.as_ref()) {
                return expression;
            }
            split.set(split.get() + 1);
            distributed
        });
    let count = split.get();
    if count == 0 {
        (method, 0)
    } else {
        (rewritten, count)
    }
}

fn distribute_load(
    load: &Arc<SemanticExpression>,
    address: &Arc<SemanticExpression>,
    displacement: i64,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    depth: usize,
) -> Arc<SemanticExpression> {
    if depth > 4 {
        return load.clone();
    }
    let Some(selected) = try_unpack_selected_address(address, definitions) else {
        return load.clone();
    };
    if !is_address_leaf_or_select(&selected.true_address, definitions, depth + 1)
        || !is_address_leaf_or_select(&selected.false_address, definitions, depth + 1)
    {
        return load.clone();
    }
    let true_load = distribute_load(
        &with_address_and_displacement(
            load,
            &selected.true_address,
            displacement + selected.true_offset_delta,
        ),
        &selected.true_address,
        displacement + selected.true_offset_delta,
        definitions,
        depth + 1,
    );
    let false_load = distribute_load(
        &with_address_and_displacement(
            load,
            &selected.false_address,
            displacement + selected.false_offset_delta,
        ),
        &selected.false_address,
        displacement + selected.false_offset_delta,
        definitions,
        depth + 1,
    );
    select_intrinsic(
        &selected.condition,
        true_load,
        false_load,
        &load.ty,
        &load.evidence,
    )
}

fn split_selected_stores_once(method: SemanticMethod) -> (SemanticMethod, i32) {
    let definitions = SemanticDefinitions::collect(&method);
    let mut next_block_id = method.blocks.iter().map(|b| b.id).max().unwrap_or(0) + 1;
    let mut next_local_id = method
        .blocks
        .iter()
        .flat_map(|b| b.statements.iter())
        .flat_map(|s| SemanticExpressionWalk::all_statement(s))
        .filter_map(|e| match &e.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => None,
        })
        .max()
        .unwrap_or(0)
        + 1;
    let mut new_blocks: Vec<SemanticBlock> = Vec::new();
    let mut split = 0i32;
    for block in &method.blocks.clone() {
        if block.statements.is_empty()
            || matches!(
                block.statements.last().map(|s| &s.kind),
                Some(SemanticStatementKind::IndirectBranch { .. })
            )
        {
            new_blocks.push(block.clone());
            continue;
        }
        let Some((store_index, selected, addr_arg_index)) =
            try_find_selected_store(block, &definitions)
        else {
            new_blocks.push(block.clone());
            continue;
        };
        let start_index =
            find_read_modify_slice_start(&method, block, store_index, selected.source_local_id);
        if condition_depends_on_slice(
            &selected.condition,
            &block.statements,
            start_index,
            store_index,
        ) {
            new_blocks.push(block.clone());
            continue;
        }
        let true_id = next_block_id;
        let false_id = next_block_id + 1;
        let cont_id = next_block_id + 2;
        next_block_id += 3;
        let store_evidence = block.statements[store_index].evidence.clone();
        let mut prefix: Vec<SemanticStatement> = block.statements[..start_index].to_vec();
        prefix.push(SemanticStatement {
            kind: SemanticStatementKind::ConditionalBranch {
                condition: selected.condition.clone(),
                true_block: true_id,
                false_block: false_id,
            },
            evidence: store_evidence.clone(),
        });
        let slice: Vec<SemanticStatement> = block.statements[start_index..=store_index].to_vec();
        let true_stmts = build_arm_statements(
            &slice,
            addr_arg_index,
            selected.source_local_id,
            &selected.condition,
            true,
            &selected.true_address,
            selected.true_offset_delta,
            &definitions,
            cont_id,
            &store_evidence,
            false,
            &mut next_local_id,
        );
        let false_stmts = build_arm_statements(
            &slice,
            addr_arg_index,
            selected.source_local_id,
            &selected.condition,
            false,
            &selected.false_address,
            selected.false_offset_delta,
            &definitions,
            cont_id,
            &store_evidence,
            true,
            &mut next_local_id,
        );
        let cont_stmts: Vec<SemanticStatement> = block.statements[store_index + 1..].to_vec();
        new_blocks.push(SemanticBlock::with_exception_successors(
            block.id,
            prefix,
            block.exception_successors.clone(),
        ));
        new_blocks.push(SemanticBlock::with_exception_successors(
            true_id,
            true_stmts,
            block.exception_successors.clone(),
        ));
        new_blocks.push(SemanticBlock::with_exception_successors(
            false_id,
            false_stmts,
            block.exception_successors.clone(),
        ));
        new_blocks.push(SemanticBlock::with_exception_successors(
            cont_id,
            cont_stmts,
            block.exception_successors.clone(),
        ));
        split += 1;
    }
    if split == 0 {
        return (method, 0);
    }
    let mut result = SemanticMethod::new(
        method.method.clone(),
        method.is_static,
        method.return_type.clone(),
        method.parameters.clone(),
    );
    result.entry_block_id = method.entry_block_id;
    for block in new_blocks {
        result.add_block(block);
    }
    result.diagnostics.extend_from(&method.diagnostics);
    (result, split)
}

fn try_find_selected_store(
    block: &SemanticBlock,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Option<(usize, SelectedAddress, usize)> {
    for (i, statement) in block.statements.iter().enumerate() {
        let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &statement.kind
        else {
            continue;
        };
        if !matches!(name.as_ref(), "store.unknown" | "store.compound") {
            continue;
        }
        let index = if name.as_ref() == "store.compound" {
            2
        } else {
            1
        };
        if arguments.len() <= index || arguments.len() > index + 2 {
            continue;
        }
        if arguments.len() == index + 2
            && SemanticConstants::try_int64(&arguments[index + 1]).is_none()
        {
            // 条件位移写：store(val, base, select(cond, offT, offF))
            if let Some((disp_cond, disp_true, disp_false)) =
                try_select_of_constants(&Arc::new(arguments[index + 1].clone()), definitions)
                && is_address_leaf_or_select(&Arc::new(arguments[index].clone()), definitions, 0)
            {
                let disp_local_id = match &arguments[index + 1].kind {
                    SemanticExpressionKind::Local { id, .. } => Some(*id),
                    _ => None,
                };
                return Some((
                    i,
                    SelectedAddress {
                        condition: disp_cond,
                        true_address: Arc::new(arguments[index].clone()),
                        true_offset_delta: disp_true,
                        false_address: Arc::new(arguments[index].clone()),
                        false_offset_delta: disp_false,
                        source_local_id: disp_local_id,
                    },
                    index,
                ));
            }
            continue;
        }
        if let Some(candidate) =
            try_unpack_selected_address(&Arc::new(arguments[index].clone()), definitions)
            && is_address_leaf_or_select(&candidate.true_address, definitions, 0)
            && is_address_leaf_or_select(&candidate.false_address, definitions, 0)
        {
            return Some((i, candidate, index));
        }
    }
    None
}

fn find_read_modify_slice_start(
    method: &SemanticMethod,
    block: &SemanticBlock,
    store_index: usize,
    source_local_id: Option<i32>,
) -> usize {
    let Some(addr_id) = source_local_id else {
        return store_index;
    };
    let mut total_uses: IndexMap<i32, i32> = IndexMap::new();
    for candidate_block in &method.blocks {
        for stmt in candidate_block.statements.iter() {
            let target_is = |expr: &Arc<SemanticExpression>| -> bool {
                matches!(&stmt.kind, SemanticStatementKind::Assign { target, .. }
                    if std::ptr::eq(target.as_ref(), expr.as_ref()))
            };
            for node in SemanticExpressionWalk::all_statement(stmt) {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind
                    && !target_is(&node)
                {
                    *total_uses.entry(*id).or_insert(0) += 1;
                }
            }
        }
    }
    let mut slice_uses: IndexMap<i32, i32> = IndexMap::new();
    let add_uses = |stmt: &SemanticStatement, slice_uses: &mut IndexMap<i32, i32>| {
        let target_is = |expr: &Arc<SemanticExpression>| -> bool {
            matches!(&stmt.kind, SemanticStatementKind::Assign { target, .. }
                if std::ptr::eq(target.as_ref(), expr.as_ref()))
        };
        for node in SemanticExpressionWalk::all_statement(stmt) {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind
                && !target_is(&node)
            {
                *slice_uses.entry(*id).or_insert(0) += 1;
            }
        }
    };
    add_uses(&block.statements[store_index], &mut slice_uses);
    let mut start = store_index;
    while start > 0 && store_index - start < 4 {
        let prev = &block.statements[start - 1];
        let SemanticStatementKind::Assign { target, value: rhs } = &prev.kind else {
            break;
        };
        let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind else {
            break;
        };
        if *target_id == addr_id
            || slice_uses.get(target_id).copied().unwrap_or(0) == 0
            || slice_uses.get(target_id).copied().unwrap_or(0)
                != total_uses.get(target_id).copied().unwrap_or(0)
            || has_side_effect(rhs)
        {
            break;
        }
        let mentions_addr = SemanticExpressionWalk::all(Some(rhs))
            .iter()
            .any(|n| matches!(&n.kind, SemanticExpressionKind::Local { id, .. } if *id == addr_id));
        let is_select_def = matches!(&rhs.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if matches!(name.as_ref(), "ssa.select" | "cselect"));
        if !mentions_addr
            && !is_select_def
            && !mentions_load_of(&block.statements, start - 1, addr_id)
        {
            break;
        }
        add_uses(prev, &mut slice_uses);
        start -= 1;
    }
    start
}

fn mentions_load_of(statements: &[SemanticStatement], index: usize, id: i32) -> bool {
    let mut needed: IndexSet<i32> = SemanticExpressionWalk::all_statement(&statements[index])
        .iter()
        .filter_map(|n| match &n.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => None,
        })
        .collect();
    let lower = index.saturating_sub(3);
    for j in (lower..index).rev() {
        if let SemanticStatementKind::Assign { target, value } = &statements[j].kind
            && let SemanticExpressionKind::Local { id: def_id, .. } = &target.kind
            && needed.contains(def_id)
        {
            if SemanticExpressionWalk::all(Some(value))
                .iter()
                .any(|n| matches!(&n.kind, SemanticExpressionKind::Local { id: used, .. } if *used == id))
            {
                return true;
            }
            for local in SemanticExpressionWalk::all(Some(value)) {
                if let SemanticExpressionKind::Local { id: lid, .. } = &local.kind {
                    needed.insert(*lid);
                }
            }
        }
    }
    false
}

fn has_side_effect(expression: &SemanticExpression) -> bool {
    SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
        .iter()
        .any(|node| {
            matches!(
                node.kind,
                SemanticExpressionKind::Call { .. }
                    | SemanticExpressionKind::NewObject { .. }
                    | SemanticExpressionKind::NewArray { .. }
                    | SemanticExpressionKind::Lambda { .. }
            ) || matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.as_ref().starts_with("call.")
                    || name.as_ref().starts_with("store.")
                    || name.as_ref().starts_with("il2cpp."))
        })
}

fn condition_depends_on_slice(
    condition: &Arc<SemanticExpression>,
    statements: &[SemanticStatement],
    start_index: usize,
    store_index: usize,
) -> bool {
    let mut defined: IndexSet<i32> = IndexSet::new();
    for statement in &statements[start_index..=store_index] {
        if let SemanticStatementKind::Assign { target, .. } = &statement.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
        {
            defined.insert(*id);
        }
    }
    !defined.is_empty()
        && SemanticExpressionWalk::all(Some(condition))
            .iter()
            .any(|node| matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if defined.contains(id)))
}

#[allow(clippy::too_many_arguments)]
fn build_arm_statements(
    slice: &[SemanticStatement],
    store_addr_arg_index: usize,
    source_local_id: Option<i32>,
    branch_condition: &Arc<SemanticExpression>,
    arm_condition_value: bool,
    arm_address: &Arc<SemanticExpression>,
    offset_delta: i64,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    cont_id: i32,
    branch_evidence: &EvidenceSet,
    rename_locals: bool,
    next_local_id: &mut i32,
) -> Vec<SemanticStatement> {
    let mut renames: IndexMap<i32, i32> = IndexMap::new();
    if rename_locals {
        for statement in &slice[..slice.len().saturating_sub(1)] {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                renames.insert(*id, *next_local_id);
                *next_local_id += 1;
            }
        }
    }
    let mut builder: Vec<SemanticStatement> = Vec::new();
    for (i, stmt) in slice.iter().enumerate() {
        let is_store = i == slice.len() - 1;
        builder.push(rewrite_arm_statement(
            stmt,
            is_store,
            store_addr_arg_index,
            source_local_id,
            branch_condition,
            arm_condition_value,
            arm_address,
            offset_delta,
            definitions,
            &renames,
        ));
    }
    builder.push(SemanticStatement {
        kind: SemanticStatementKind::Branch {
            target_block: cont_id,
        },
        evidence: branch_evidence.clone(),
    });
    builder
}

fn rewrite_arm_statement(
    statement: &SemanticStatement,
    is_target_store: bool,
    store_addr_arg_index: usize,
    source_local_id: Option<i32>,
    branch_condition: &Arc<SemanticExpression>,
    arm_condition_value: bool,
    arm_address: &Arc<SemanticExpression>,
    offset_delta: i64,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    renames: &IndexMap<i32, i32>,
) -> SemanticStatement {
    let mut current = statement.clone();
    if is_target_store
        && let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            value_count,
            zero_from,
        } = &current.kind
    {
        let existing_disp = if arguments.len() == store_addr_arg_index + 2 {
            SemanticConstants::try_int64(&arguments[store_addr_arg_index + 1]).unwrap_or(0)
        } else {
            0
        };
        let (base_addr, combined_disp) =
            peel_constant_add(arm_address, existing_disp + offset_delta, Some(definitions));
        current = SemanticStatement {
            kind: SemanticStatementKind::StoreIntrinsic {
                name: name.clone(),
                arguments: with_store_address_and_displacement(
                    arguments,
                    store_addr_arg_index,
                    &base_addr,
                    combined_disp,
                    &current.evidence,
                ),
                access_width: *access_width,
                value_count: *value_count,
                zero_from: *zero_from,
            },
            evidence: current.evidence.clone(),
        };
    }
    SemanticExpressionMap::map_statement(&current, &|expression: Arc<SemanticExpression>| {
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && matches!(name.as_ref(), "ssa.select" | "cselect")
            && arguments.len() == 3
            && try_match_condition_polarity(&Arc::new(arguments[0].clone()), branch_condition)
                .is_some_and(|same| same == arm_condition_value)
        {
            let same =
                try_match_condition_polarity(&Arc::new(arguments[0].clone()), branch_condition)
                    .expect("matched");
            return Arc::new(arguments[if same == arm_condition_value { 1 } else { 2 }].clone());
        }
        if let SemanticExpressionKind::Local {
            id,
            preferred_name,
            ssa_identity,
        } = &expression.kind
            && let Some(new_id) = renames.get(id)
        {
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Local {
                    id: *new_id,
                    preferred_name: preferred_name.clone(),
                    ssa_identity: *ssa_identity,
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            });
        }
        if let Some(addr_id) = source_local_id
            && let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &expression.kind
            && name.as_ref() == "load.unknown"
            && (arguments.len() == 1 || arguments.len() == 2)
            && matches!(&arguments[0].kind, SemanticExpressionKind::Local { id, .. } if *id == addr_id)
        {
            let existing_disp = if arguments.len() == 2 {
                SemanticConstants::try_int64(&arguments[1]).unwrap_or(0)
            } else {
                0
            };
            let (base_addr, combined_disp) =
                peel_constant_add(arm_address, existing_disp + offset_delta, Some(definitions));
            return with_address_and_displacement(&expression, &base_addr, combined_disp);
        }
        expression
    })
}

fn try_match_condition_polarity(
    select_condition: &Arc<SemanticExpression>,
    branch_condition: &Arc<SemanticExpression>,
) -> Option<bool> {
    if SemanticDefinitions::structurally_equal(select_condition, branch_condition) {
        return Some(true);
    }
    if let SemanticExpressionKind::Unary { operator, operand } = &select_condition.kind
        && operator.as_ref() == "!"
        && SemanticDefinitions::structurally_equal(operand, branch_condition)
    {
        return Some(false);
    }
    if let SemanticExpressionKind::Unary { operator, operand } = &branch_condition.kind
        && operator.as_ref() == "!"
        && SemanticDefinitions::structurally_equal(select_condition, operand)
    {
        return Some(false);
    }
    None
}

fn try_unpack_selected_address(
    expression: &Arc<SemanticExpression>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Option<SelectedAddress> {
    let mut source_local_id: Option<i32> = None;
    let mut current = expression.clone();
    for _ in 0..4 {
        let SemanticExpressionKind::Local { id, .. } = &current.kind else {
            break;
        };
        let Some(def) = definitions.get(id) else {
            break;
        };
        source_local_id.get_or_insert(*id);
        current = def.clone();
    }
    // 1. 直接 ssa.select / cselect
    if let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &current.kind
        && matches!(name.as_ref(), "ssa.select" | "cselect")
        && arguments.len() == 3
    {
        return Some(SelectedAddress {
            condition: Arc::new(arguments[0].clone()),
            true_address: Arc::new(arguments[1].clone()),
            true_offset_delta: 0,
            false_address: Arc::new(arguments[2].clone()),
            false_offset_delta: 0,
            source_local_id,
        });
    }
    // 2. base + ssa.select(cond, o1, o2) / ptr.add(base, select)
    if let Some((base, cond, t, f)) = try_base_and_selected_offset(&current, definitions, false) {
        return Some(SelectedAddress {
            condition: cond,
            true_address: base.clone(),
            true_offset_delta: t,
            false_address: base,
            false_offset_delta: f,
            source_local_id,
        });
    }
    // 3. 对齐基址上的 base | ssa.select(cond, o1, o2)
    if let Some((base, cond, t, f)) = try_base_and_selected_offset(&current, definitions, true)
        && t >= 0
        && f >= 0
        && ((t | f) & !15) == 0
        && is_aligned_for_or(&base, t | f, definitions)
    {
        return Some(SelectedAddress {
            condition: cond,
            true_address: base.clone(),
            true_offset_delta: t,
            false_address: base,
            false_offset_delta: f,
            source_local_id,
        });
    }
    None
}

fn try_base_and_selected_offset(
    expression: &Arc<SemanticExpression>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    is_bitwise_or: bool,
) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>, i64, i64)> {
    let (left, right): (Arc<SemanticExpression>, Arc<SemanticExpression>) = if is_bitwise_or {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if operator.as_ref() != "|" {
            return None;
        }
        (left.clone(), right.clone())
    } else if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &expression.kind
        && operator.as_ref() == "+"
    {
        (left.clone(), right.clone())
    } else if let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
        && name.as_ref() == "ptr.add"
        && arguments.len() == 2
    {
        (
            Arc::new(arguments[0].clone()),
            Arc::new(arguments[1].clone()),
        )
    } else {
        return None;
    };
    if let Some((cond, t, f)) = try_select_of_constants(&right, definitions) {
        return Some((peel_cast_to_pointer(&left), cond, t, f));
    }
    if let Some((cond, t, f)) = try_select_of_constants(&left, definitions) {
        return Some((peel_cast_to_pointer(&right), cond, t, f));
    }
    None
}

fn peel_cast_to_pointer(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
    if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind
        && matches!(operator.as_ref(), "cast" | "zero_extend" | "sign_extend")
        && matches!(
            operand.ty,
            TypeConstraint::ManagedValue { .. }
                | TypeConstraint::ManagedByRef { .. }
                | TypeConstraint::ManagedReference { .. }
                | TypeConstraint::NativePointer { .. }
        )
    {
        operand.clone()
    } else {
        expression.clone()
    }
}

fn try_select_of_constants(
    expression: &Arc<SemanticExpression>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Option<(Arc<SemanticExpression>, i64, i64)> {
    let mut current = expression.clone();
    for _ in 0..4 {
        match &current.kind {
            SemanticExpressionKind::Unary {
                operator, operand, ..
            } if matches!(operator.as_ref(), "cast" | "zero_extend" | "sign_extend") => {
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
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &current.kind
    else {
        return None;
    };
    if !matches!(name.as_ref(), "ssa.select" | "cselect") || arguments.len() != 3 {
        return None;
    }
    let true_value = SemanticConstants::try_int64(&arguments[1])?;
    let false_value = SemanticConstants::try_int64(&arguments[2])?;
    if true_value == false_value {
        return None;
    }
    Some((Arc::new(arguments[0].clone()), true_value, false_value))
}

fn is_aligned_for_or(
    base_address: &Arc<SemanticExpression>,
    mask: i64,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    if mask == 0 {
        return true;
    }
    let (root, offset) = peel_constant_add(base_address, 0, Some(definitions));
    if matches!(&root.kind, SemanticExpressionKind::Local { preferred_name: Some(name), .. } if name.as_ref() == "sp")
    {
        return (offset & mask) == 0;
    }
    if matches!(
        root.ty,
        TypeConstraint::ManagedReference { .. }
            | TypeConstraint::ManagedByRef { .. }
            | TypeConstraint::ManagedValue { .. }
    ) {
        return mask < 8 && (offset & mask) == 0;
    }
    false
}

fn is_address_leaf_or_select(
    expression: &Arc<SemanticExpression>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    depth: usize,
) -> bool {
    if depth > 5 {
        return false;
    }
    if let SemanticExpressionKind::Local { id, .. } = &expression.kind
        && let Some(defined) = definitions.get(id)
    {
        return is_address_leaf_or_select(defined, definitions, depth + 1);
    }
    if let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
        && matches!(name.as_ref(), "ssa.select" | "cselect")
        && arguments.len() == 3
    {
        return is_address_leaf_or_select(&Arc::new(arguments[1].clone()), definitions, depth + 1)
            && is_address_leaf_or_select(&Arc::new(arguments[2].clone()), definitions, depth + 1);
    }
    let (root, _) = peel_constant_add(expression, 0, Some(definitions));
    match &root.kind {
        SemanticExpressionKind::Parameter { .. } => {
            matches!(
                root.ty,
                TypeConstraint::ManagedByRef { .. }
                    | TypeConstraint::ManagedReference { .. }
                    | TypeConstraint::ManagedValue { .. }
                    | TypeConstraint::NativePointer { .. }
            ) || ByRefParameterAccessFolding::is_by_ref(&root)
        }
        SemanticExpressionKind::Field { .. } | SemanticExpressionKind::ArrayElement { .. } => true,
        SemanticExpressionKind::Local {
            preferred_name: Some(name),
            ..
        } if matches!(name.as_ref(), "sp" | "x29") => true,
        SemanticExpressionKind::Local { .. } => matches!(
            root.ty,
            TypeConstraint::ManagedByRef { .. }
                | TypeConstraint::ManagedReference { .. }
                | TypeConstraint::ManagedValue { .. }
                | TypeConstraint::NativePointer { .. }
        ),
        SemanticExpressionKind::RuntimeIntrinsic { name, .. } => matches!(
            name.as_ref(),
            "ptr.add" | "frame.slot" | "arm64.address_writeback" | "arm64.store_writeback"
        ),
        _ => false,
    }
}

fn peel_constant_add(
    expression: &Arc<SemanticExpression>,
    initial_offset: i64,
    definitions: Option<&IndexMap<i32, Arc<SemanticExpression>>>,
) -> (Arc<SemanticExpression>, i64) {
    let mut current = expression.clone();
    let mut offset = initial_offset;
    for _ in 0..6 {
        match &current.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "+" => {
                if let Some(c) = SemanticConstants::try_int64(right) {
                    offset += c;
                    current = left.clone();
                    continue;
                }
                if let Some(c) = SemanticConstants::try_int64(left) {
                    offset += c;
                    current = right.clone();
                    continue;
                }
                break;
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "-"
                && let Some(c) = SemanticConstants::try_int64(right) =>
            {
                offset -= c;
                current = left.clone();
                continue;
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "ptr.add" && arguments.len() == 2 => {
                if let Some(c) = SemanticConstants::try_int64(&arguments[1]) {
                    offset += c;
                    current = Arc::new(arguments[0].clone());
                    continue;
                }
                if let Some(c) = SemanticConstants::try_int64(&arguments[0]) {
                    offset += c;
                    current = Arc::new(arguments[1].clone());
                    continue;
                }
                break;
            }
            SemanticExpressionKind::Local {
                id, preferred_name, ..
            } if definitions.is_some()
                && !matches!(preferred_name.as_deref(), Some("sp" | "x29")) =>
            {
                let Some(defs) = definitions else { break };
                let Some(defined) = defs.get(id) else {
                    break;
                };
                if matches!(&defined.kind,
                    SemanticExpressionKind::Binary { operator, .. } if matches!(operator.as_ref(), "+" | "-"))
                    || matches!(&defined.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "ptr.add")
                {
                    current = defined.clone();
                    continue;
                }
                break;
            }
            _ => break,
        }
    }
    (current, offset)
}

fn with_address_and_displacement(
    load: &Arc<SemanticExpression>,
    address: &Arc<SemanticExpression>,
    displacement: i64,
) -> Arc<SemanticExpression> {
    let mut expr = (**load).clone();
    if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &mut expr.kind {
        if displacement == 0 {
            *arguments = Arc::from(vec![(**address).clone()]);
        } else {
            *arguments = Arc::from(vec![
                (**address).clone(),
                SemanticExpression::constant(
                    ConstValue::U64(displacement as u64),
                    TypeConstraint::Integer {
                        width: 64,
                        signedness: Signedness::Unknown,
                        evidence: load.evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    },
                    load.evidence.clone(),
                ),
            ]);
        }
    }
    Arc::new(expr)
}

fn with_store_address_and_displacement(
    arguments: &[SemanticExpression],
    addr_arg_index: usize,
    address: &Arc<SemanticExpression>,
    displacement: i64,
    evidence: &EvidenceSet,
) -> Arc<[SemanticExpression]> {
    let mut args: Vec<SemanticExpression> = arguments[..addr_arg_index].to_vec();
    args.push((**address).clone());
    if displacement != 0 {
        args.push(SemanticExpression::constant(
            ConstValue::U64(displacement as u64),
            TypeConstraint::Integer {
                width: 64,
                signedness: Signedness::Unknown,
                evidence: evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
            evidence.clone(),
        ));
    }
    Arc::from(args)
}

fn select_intrinsic(
    condition: &Arc<SemanticExpression>,
    when_true: Arc<SemanticExpression>,
    when_false: Arc<SemanticExpression>,
    ty: &TypeConstraint,
    evidence: &EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression::new(
        SemanticExpressionKind::RuntimeIntrinsic { operation: None,
            name: Arc::from("ssa.select"),
            arguments: Arc::from(vec![
                (**condition).clone(),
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
