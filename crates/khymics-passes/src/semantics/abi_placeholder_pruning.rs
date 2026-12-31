//! Port of `Khymics.Decompiler/Semantics/AbiPlaceholderPruning.cs`.

use std::cell::Cell;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};

use khymics_core::ir::{
    ConstValue, SemanticAbi, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    SyntheticNoreturn,
};

use super::late_hfa_return_element_folding::LateHfaReturnElementFolding;
use super::semantic_constants::SemanticConstants;

/// 栈帧算术：只把占位地址搬来搬去，本身不产生程序数据。
const FRAME_INTRINSICS: [&str; 2] = ["arm64.store_writeback", "arm64.load_writeback"];
/// 由栈指针派生地址的算术 intrinsic。
const FRAME_ADDRESS_INTRINSICS: [&str; 6] = [
    "arm64.store_writeback",
    "arm64.load_writeback",
    "arm64.add",
    "arm64.sub",
    "ptr.add",
    "ptr.subtract",
];
const LIVE_IN_PREFIX: &str = "未绑定的 SSA live-in ";
const CLOBBER_PREFIX: &str = "调用破坏了 caller-saved 寄存器";

/// C# `{struct}Result` — 内部；公开 `apply` 保持既有签名。
pub struct AbiPlaceholderPruningResult {
    pub method: SemanticMethod,
    pub pruned: i32,
}

/// 删掉"按构造就不携带信息"的值在 ABI 账目上的传播（占位 φ 最大不动点、序言寄存器保存、
/// noreturn 助手实参剪枝、尾部寄存器残留）。
pub struct AbiPlaceholderPruning;

impl AbiPlaceholderPruning {
    pub fn apply(method: SemanticMethod) -> SemanticMethod {
        apply_result(method).method
    }
}

pub fn apply_result(method: SemanticMethod) -> AbiPlaceholderPruningResult {
    let placeholders = placeholders_of(&method);
    let float_return_locals = collect_float_return_placeholders(&method);
    let frame_bases = stack_frame_bases(&method);
    let undefined_somewhere = undefined_somewhere_locals(&method);
    if placeholders.is_empty() && !has_spillable_store(&method) && undefined_somewhere.is_empty() {
        return AbiPlaceholderPruningResult { method, pruned: 0 };
    }
    let program_slots = program_stack_slots(&method, &placeholders, &frame_bases);
    let loaded_slots = loaded_stack_slots(&method);
    let pruned = Cell::new(0i32);
    let mut result = SemanticMethod::new(
        method.method.clone(),
        method.is_static,
        method.return_type.clone(),
        method.parameters.clone(),
    );
    result.entry_block_id = method.entry_block_id;
    result.copy_metadata_from(&method, false);
    for block in &method.blocks {
        let mut frame_locals: IndexSet<i32> = frame_bases.iter().copied().collect();
        let noreturn_tail = block
            .statements
            .last()
            .is_some_and(SyntheticNoreturn::is_terminator);
        let mut statements: Vec<SemanticStatement> = Vec::new();
        for statement in block.statements.iter() {
            if is_register_spill(statement, &placeholders, &frame_locals)
                && !keep_spill(statement, &program_slots, &loaded_slots)
            {
                pruned.set(pruned.get() + 1);
                if let Some(kept) = constant_lane_of_spill(statement, &placeholders) {
                    statements.push(kept);
                }
                continue;
            }
            if noreturn_tail
                && let Some(trimmed) =
                    trim_noreturn_helper_arguments(statement, &undefined_somewhere, &pruned)
            {
                statements.push(rewrite_statement(
                    &trimmed,
                    &placeholders,
                    &float_return_locals,
                    &pruned,
                ));
                continue;
            }
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                if is_frame_address(value, &frame_locals) {
                    frame_locals.insert(*id);
                } else {
                    frame_locals.shift_remove(id);
                }
            }
            statements.push(rewrite_statement(
                statement,
                &placeholders,
                &float_return_locals,
                &pruned,
            ));
        }
        result.add_block(SemanticBlock::with_exception_successors(
            block.id,
            statements,
            block.exception_successors.clone(),
        ));
    }
    result.diagnostics.extend_from(&method.diagnostics);
    AbiPlaceholderPruningResult {
        method: result,
        pruned: pruned.get(),
    }
}

fn trim_noreturn_helper_arguments(
    statement: &SemanticStatement,
    undefined_somewhere: &IndexSet<i32>,
    pruned: &Cell<i32>,
) -> Option<SemanticStatement> {
    let SemanticStatementKind::Expression { value } = &statement.kind else {
        return None;
    };
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &value.kind
    else {
        return None;
    };
    if name.as_ref() != "call.unknown" || arguments.len() <= 1 {
        return None;
    }
    let mut kept: Vec<SemanticExpression> = vec![arguments[0].clone()];
    for argument in &arguments[1..] {
        let drop_it = matches!(&argument.kind, SemanticExpressionKind::Local { id, .. } if undefined_somewhere.contains(id));
        if !drop_it {
            kept.push(argument.clone());
        }
    }
    if kept.len() == arguments.len() {
        return None;
    }
    pruned.set(pruned.get() + (arguments.len() - kept.len()) as i32);
    let mut expr = (**value).clone();
    if let SemanticExpressionKind::RuntimeIntrinsic {
        arguments: args, ..
    } = &mut expr.kind
    {
        *args = Arc::from(kept);
    }
    Some(SemanticStatement {
        kind: SemanticStatementKind::Expression {
            value: Arc::new(expr),
        },
        evidence: statement.evidence.clone(),
    })
}

fn undefined_somewhere_locals(method: &SemanticMethod) -> IndexSet<i32> {
    let mut assignments: IndexMap<i32, Vec<Arc<SemanticExpression>>> = IndexMap::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                assignments.entry(*id).or_default().push(value.clone());
            }
        }
    }
    let mut undefined: IndexSet<i32> = IndexSet::new();
    let mut changed = true;
    while changed {
        changed = false;
        for (id, values) in &assignments {
            if undefined.contains(id) {
                continue;
            }
            let tainted = values.iter().any(|value| {
                (matches!(&value.kind, SemanticExpressionKind::Unknown { reason, .. } if is_abi_unknown_reason(reason)))
                    || matches!(&value.kind, SemanticExpressionKind::Local { id: source, .. } if undefined.contains(source))
            });
            if tainted {
                undefined.insert(*id);
                changed = true;
            }
        }
    }
    undefined
}

fn placeholders_of(method: &SemanticMethod) -> IndexSet<i32> {
    let mut assignments: IndexMap<i32, Vec<Arc<SemanticExpression>>> = IndexMap::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                assignments.entry(*id).or_default().push(value.clone());
            }
        }
    }
    let mut placeholders: IndexSet<i32> = assignments.keys().copied().collect();
    for id in locals_consumed_as_lane_aggregate(method) {
        placeholders.shift_remove(&id);
    }
    for id in return_lane_copies(method) {
        placeholders.shift_remove(&id);
    }
    for id in pending_float_arguments(method) {
        placeholders.shift_remove(&id);
    }
    for id in float_arguments_below_a_real_one(method, &assignments) {
        placeholders.shift_remove(&id);
    }
    // 上一次调用的 x1 搬进别的寄存器：那是两寄存器返回值的第二格，不是调用破坏的残值。
    let mut second_return_locals: IndexSet<i32> = IndexSet::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local {
                    id: moved_id,
                    preferred_name: moved,
                    ..
                } = &target.kind
                && let SemanticExpressionKind::Unknown { reason, .. } = &value.kind
                && reason.contains(super::late_second_return_lane_folding::MARKER_START)
            {
                second_return_locals.insert(*moved_id);
                let is_livein_of_moved = moved
                    .as_ref()
                    .is_some_and(|name| reason.starts_with(&format!("{LIVE_IN_PREFIX}{name}#")));
                if !is_livein_of_moved {
                    placeholders.shift_remove(moved_id);
                }
            }
        }
    }
    if !second_return_locals.is_empty() {
        // call.indirect 里坐进非 x1/w1 通用实参槽的第二格保留。
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for call in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        name,
                        arguments,
                        argument_registers,
                        ..
                    } = &call.kind
                        && name.as_ref() == "call.indirect"
                        && !argument_registers.is_empty()
                        && argument_registers.len() == arguments.len()
                    {
                        for (index, argument) in arguments.iter().enumerate() {
                            let register = &argument_registers[index];
                            let slot_ok = register.len() == 2
                                && register.as_bytes()[0] == b'x'
                                && (b'0'..=b'7').contains(&register.as_bytes()[1])
                                || register.len() == 2
                                    && register.as_bytes()[0] == b'w'
                                    && (b'0'..=b'7').contains(&register.as_bytes()[1]);
                            if slot_ok
                                && register.as_ref() != "x1"
                                && register.as_ref() != "w1"
                                && matches!(&argument.kind, SemanticExpressionKind::Local { id, .. } if second_return_locals.contains(id))
                                && let SemanticExpressionKind::Local { id, .. } = &argument.kind
                            {
                                placeholders.shift_remove(id);
                            }
                        }
                    }
                }
            }
        }
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::StoreIntrinsic {
                    name, arguments, ..
                } = &statement.kind
                    && matches!(name.as_ref(), "store.unknown" | "store.compound")
                    && arguments.len() >= 2
                {
                    let value_count = if name.as_ref() == "store.compound" && arguments.len() >= 4 {
                        2
                    } else if name.as_ref() == "store.compound"
                        && arguments.len() == 3
                        && SemanticConstants::try_int64(&arguments[2]).is_none()
                    {
                        2
                    } else {
                        1
                    };
                    for value_index in 0..value_count.min(arguments.len()) {
                        for read in SemanticExpressionWalk::all(Some(&Arc::new(
                            arguments[value_index].clone(),
                        ))) {
                            if let SemanticExpressionKind::Local { id, .. } = &read.kind
                                && second_return_locals.contains(id)
                            {
                                placeholders.shift_remove(id);
                            }
                        }
                    }
                }
            }
        }
    }
    // 程序在用的值（判过空、写进字段/数组元素）：当成占位删掉会丢第一实参。
    for block in &method.blocks {
        for statement in block.statements.iter() {
            let data: Vec<Arc<SemanticExpression>> = match &statement.kind {
                SemanticStatementKind::ConditionalBranch { condition, .. } => {
                    vec![condition.clone()]
                }
                SemanticStatementKind::Assign { target, value }
                    if !matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                {
                    vec![value.clone()]
                }
                _ => Vec::new(),
            };
            for node_arc in data {
                for read in SemanticExpressionWalk::all(Some(&node_arc)) {
                    if let SemanticExpressionKind::Local { id, .. } = &read.kind {
                        placeholders.shift_remove(id);
                    }
                }
            }
        }
    }
    // 最大不动点：有一次定义不是占位就剔除。
    let mut changed = true;
    while changed {
        changed = false;
        for (id, values) in &assignments {
            if !placeholders.contains(id) {
                continue;
            }
            if !values
                .iter()
                .all(|value| is_placeholder(value, &placeholders))
            {
                placeholders.shift_remove(id);
                changed = true;
            }
        }
    }
    placeholders
}

fn return_lane_copies(method: &SemanticMethod) -> IndexSet<i32> {
    let mut copies = IndexSet::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local {
                    id,
                    preferred_name: Some(target_name),
                    ..
                } = &target.kind
                && let SemanticExpressionKind::Unknown { reason, .. } = &value.kind
                && let Some(rest) = reason.strip_prefix(LIVE_IN_PREFIX)
            {
                let source = rest.split('#').next().unwrap_or("");
                if matches!(source, "v1" | "v2" | "v3") && target_name.as_ref() != source {
                    copies.insert(*id);
                }
            }
        }
    }
    copies
}

fn pending_float_arguments(method: &SemanticMethod) -> IndexSet<i32> {
    let mut assign_counts: IndexMap<i32, i32> = IndexMap::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                *assign_counts.entry(*id).or_insert(0) += 1;
            }
        }
    }
    let mut clobbers: IndexSet<i32> = IndexSet::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && let SemanticExpressionKind::Unknown { reason, .. } = &value.kind
                && reason.starts_with(CLOBBER_PREFIX)
                && reason[CLOBBER_PREFIX.len()..].trim() == "v0"
                && assign_counts.get(id).copied().unwrap_or(0) == 1
            {
                clobbers.insert(*id);
            }
        }
    }
    if clobbers.is_empty() {
        return IndexSet::new();
    }
    let mut result = IndexSet::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            for node in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &node.kind
                    && name.as_ref() == "call.indirect"
                {
                    for argument in arguments.iter() {
                        if let SemanticExpressionKind::Local { id, .. } = &argument.kind
                            && clobbers.contains(id)
                        {
                            result.insert(*id);
                        }
                    }
                }
            }
        }
    }
    result
}

fn float_arguments_below_a_real_one(
    method: &SemanticMethod,
    assignments: &IndexMap<i32, Vec<Arc<SemanticExpression>>>,
) -> IndexSet<i32> {
    let mut result = IndexSet::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            for call in SemanticExpressionWalk::all_statement(statement) {
                let SemanticExpressionKind::RuntimeIntrinsic {
                    name,
                    arguments,
                    argument_registers,
                    ..
                } = &call.kind
                else {
                    continue;
                };
                if name.as_ref() != "call.indirect"
                    || argument_registers.is_empty()
                    || argument_registers.len() != arguments.len()
                {
                    continue;
                }
                let is_real = |argument: &SemanticExpression| -> bool {
                    matches!(&argument.kind, SemanticExpressionKind::Local { id, .. } if assignments.get(id).is_some_and(|values| {
                        values.iter().all(|v| !matches!(v.kind, SemanticExpressionKind::Unknown { .. } | SemanticExpressionKind::Local { .. }))
                    }))
                };
                let mut highest = -1i32;
                for (index, argument) in arguments.iter().enumerate() {
                    let register = &argument_registers[index];
                    if register.len() == 2 && register.as_bytes()[0] == b'v' && is_real(argument) {
                        highest = highest.max((register.as_bytes()[1] - b'0') as i32);
                    }
                }
                for (index, argument) in arguments.iter().enumerate() {
                    let register = &argument_registers[index];
                    if register.len() == 2
                        && register.as_bytes()[0] == b'v'
                        && ((register.as_bytes()[1] - b'0') as i32) < highest
                        && let SemanticExpressionKind::Local { id, .. } = &argument.kind
                    {
                        result.insert(*id);
                    }
                }
            }
        }
    }
    result
}

fn locals_consumed_as_lane_aggregate(method: &SemanticMethod) -> IndexSet<i32> {
    let mut consumed = IndexSet::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            for expression in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &expression.kind
                    && matches!(name.as_ref(), "load.compound_part" | "load.compound")
                    && matches!(
                        arguments.first().map(|a| &a.kind),
                        Some(SemanticExpressionKind::Local { id: _, .. })
                    )
                    && let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
                {
                    consumed.insert(*id);
                }
            }
        }
    }
    consumed
}

fn is_placeholder(expression: &SemanticExpression, placeholders: &IndexSet<i32>) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Unknown { reason, .. } => is_abi_unknown_reason(reason),
        SemanticExpressionKind::Local { id, .. } => placeholders.contains(id),
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } => {
            FRAME_INTRINSICS.contains(&name.as_ref())
                && arguments.iter().all(|a| is_neutral(a, placeholders))
        }
        _ => false,
    }
}

fn is_abi_unknown_reason(reason: &str) -> bool {
    reason.starts_with(CLOBBER_PREFIX) || reason.starts_with(LIVE_IN_PREFIX)
}

fn is_neutral(expression: &SemanticExpression, placeholders: &IndexSet<i32>) -> bool {
    matches!(expression.kind, SemanticExpressionKind::Constant { .. })
        || is_placeholder(expression, placeholders)
}

fn is_register_spill(
    statement: &SemanticStatement,
    placeholders: &IndexSet<i32>,
    frame_bases: &IndexSet<i32>,
) -> bool {
    let SemanticStatementKind::StoreIntrinsic {
        name, arguments, ..
    } = &statement.kind
    else {
        return false;
    };
    if !name.as_ref().starts_with("store.") || arguments.is_empty() {
        return false;
    }
    let mut saved_register = false;
    for argument in arguments.iter() {
        if matches!(argument.kind, SemanticExpressionKind::Constant { .. })
            || is_frame_address(&Arc::new(argument.clone()), frame_bases)
        {
            continue;
        }
        if is_placeholder(argument, placeholders) {
            saved_register = true;
            continue;
        }
        return false;
    }
    saved_register
}

fn keep_spill(
    statement: &SemanticStatement,
    program_slots: &IndexSet<(i32, i64)>,
    loaded_slots: &IndexSet<(i32, i64)>,
) -> bool {
    let Some(slot) = try_stack_slot(statement) else {
        return false;
    };
    if program_slots.contains(&slot) {
        return true;
    }
    stores_second_return_marker(statement)
        || (is_caller_saved_simd_spill(statement)
            && (slot_has_load(&slot, loaded_slots) || stores_return_lane(statement)))
}

fn stores_second_return_marker(statement: &SemanticStatement) -> bool {
    let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind else {
        return false;
    };
    arguments.iter().any(|a| {
        matches!(&a.kind, SemanticExpressionKind::Unknown { reason, .. } if reason.contains(super::late_second_return_lane_folding::MARKER_START))
    })
}

fn stores_return_lane(statement: &SemanticStatement) -> bool {
    let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind else {
        return false;
    };
    arguments.iter().any(|a| {
        matches!(&a.kind, SemanticExpressionKind::Unknown { reason, .. }
            if is_abi_unknown_reason(reason)
                && try_live_in_register(reason).is_some_and(|(bank, index)| matches!(bank, 'v' | 's' | 'd' | 'q') && (0..=3).contains(&index)))
    })
}

fn is_caller_saved_simd_spill(statement: &SemanticStatement) -> bool {
    let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind else {
        return false;
    };
    if arguments.iter().any(is_caller_saved_simd_live_in) {
        return true;
    }
    let values_end = if arguments.len() >= 3
        && SemanticConstants::try_int64(arguments.last().expect("last")).is_some()
    {
        arguments.len() - 2
    } else {
        arguments.len().saturating_sub(1)
    };
    arguments[..values_end]
        .iter()
        .any(is_caller_saved_simd_local)
}

fn is_caller_saved_simd_local(expression: &SemanticExpression) -> bool {
    if let SemanticExpressionKind::Local {
        preferred_name: Some(name),
        ..
    } = &expression.kind
        && name.starts_with('v')
        && let Ok(index) = name[1..].parse::<i32>()
    {
        return (0..=31).contains(&index) && !(8..=15).contains(&index);
    }
    false
}

fn is_caller_saved_simd_live_in(expression: &SemanticExpression) -> bool {
    let SemanticExpressionKind::Unknown { reason, .. } = &expression.kind else {
        return false;
    };
    if !is_abi_unknown_reason(reason) {
        return false;
    }
    match try_live_in_register(reason) {
        Some((bank, index)) => {
            matches!(bank, 'v' | 's' | 'd' | 'q')
                && (0..=31).contains(&index)
                && !(8..=15).contains(&index)
        }
        None => false,
    }
}

fn try_live_in_register(reason: &str) -> Option<(char, i32)> {
    let rest = if let Some(rest) = reason.strip_prefix(LIVE_IN_PREFIX) {
        rest
    } else if let Some(rest) = reason.strip_prefix("调用破坏了 caller-saved 寄存器") {
        rest.trim_start()
    } else {
        return None;
    };
    let name = rest.split('#').next().unwrap_or("").trim();
    if name.len() < 2 || !name.chars().next().is_some_and(|c| c.is_ascii_alphabetic()) {
        return None;
    }
    let bank = name.chars().next()?;
    let index: i32 = name[cession_index(name)..].parse().ok()?;
    Some((bank, index))
}

fn cession_index(name: &str) -> usize {
    // bank 是单字符（ASCII 字母），其后是数字。
    name.char_indices()
        .nth(1)
        .map(|(i, _)| i)
        .unwrap_or(name.len())
}

fn slot_has_load(slot: &(i32, i64), loaded_slots: &IndexSet<(i32, i64)>) -> bool {
    loaded_slots.contains(slot)
        || loaded_slots.contains(&(slot.0, slot.1 + 4))
        || loaded_slots.contains(&(slot.0, slot.1 + 8))
}

fn loaded_stack_slots(method: &SemanticMethod) -> IndexSet<(i32, i64)> {
    let mut slots = IndexSet::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            for expression in SemanticExpressionWalk::all_statement(statement) {
                let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &expression.kind
                else {
                    continue;
                };
                if !matches!(name.as_ref(), "load.unknown" | "load.compound")
                    || arguments.is_empty()
                {
                    continue;
                }
                let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind else {
                    continue;
                };
                let mut offset = 0i64;
                if arguments.len() >= 2 {
                    let Some(value) = SemanticConstants::try_int64(&arguments[1]) else {
                        continue;
                    };
                    offset = value;
                }
                slots.insert((*id, offset));
            }
        }
    }
    slots
}

fn program_stack_slots(
    method: &SemanticMethod,
    placeholders: &IndexSet<i32>,
    frame_bases: &IndexSet<i32>,
) -> IndexSet<(i32, i64)> {
    let mut slots = IndexSet::new();
    for block in &method.blocks {
        let mut frame_locals: IndexSet<i32> = frame_bases.iter().copied().collect();
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                if is_frame_address(value, &frame_locals) {
                    frame_locals.insert(*id);
                } else {
                    frame_locals.shift_remove(id);
                }
            }
            if let Some(slot) = try_stack_slot(statement)
                && !is_register_spill(statement, placeholders, &frame_locals)
            {
                slots.insert(slot);
            }
        }
    }
    slots
}

fn constant_lane_of_spill(
    statement: &SemanticStatement,
    placeholders: &IndexSet<i32>,
) -> Option<SemanticStatement> {
    let SemanticStatementKind::StoreIntrinsic {
        name,
        arguments,
        access_width,
        ..
    } = &statement.kind
    else {
        return None;
    };
    if name.as_ref() != "store.compound" || arguments.len() != 4 {
        return None;
    }
    let offset = SemanticConstants::try_int64(&arguments[3])?;
    let lane = if *access_width > 0 {
        *access_width / 2
    } else {
        8
    };
    let (value, at) = if matches!(arguments[0].kind, SemanticExpressionKind::Constant { .. })
        && is_placeholder(&arguments[1], placeholders)
    {
        (arguments[0].clone(), offset)
    } else if matches!(arguments[1].kind, SemanticExpressionKind::Constant { .. })
        && is_placeholder(&arguments[0], placeholders)
    {
        (arguments[1].clone(), offset + lane as i64)
    } else {
        return None;
    };
    Some(SemanticStatement {
        kind: SemanticStatementKind::StoreIntrinsic {
            name: Arc::from("store.unknown"),
            arguments: Arc::from(vec![
                value,
                arguments[2].clone(),
                SemanticExpression::constant(
                    ConstValue::I64(at),
                    arguments[3].ty.clone(),
                    arguments[3].evidence.clone(),
                ),
            ]),
            access_width: lane,
            value_count: 1,
            zero_from: 0,
        },
        evidence: statement.evidence.clone(),
    })
}

fn try_stack_slot(statement: &SemanticStatement) -> Option<(i32, i64)> {
    let SemanticStatementKind::StoreIntrinsic {
        name, arguments, ..
    } = &statement.kind
    else {
        return None;
    };
    if !name.as_ref().starts_with("store.") || arguments.len() < 2 {
        return None;
    }
    let mut offset = 0i64;
    let address: &SemanticExpression = if name.as_ref() == "store.compound" && arguments.len() >= 4
    {
        offset = SemanticConstants::try_int64(&arguments[3])?;
        &arguments[2]
    } else if name.as_ref() == "store.compound" && arguments.len() == 3 {
        if matches!(arguments[1].kind, SemanticExpressionKind::Local { .. })
            && let Some(value) = SemanticConstants::try_int64(&arguments[2])
        {
            offset = value;
            &arguments[1]
        } else if matches!(arguments[2].kind, SemanticExpressionKind::Local { .. }) {
            &arguments[2]
        } else {
            return None;
        }
    } else {
        if arguments.len() >= 3 {
            offset = SemanticConstants::try_int64(&arguments[2])?;
        }
        &arguments[1]
    };
    if let SemanticExpressionKind::Local { id, .. } = &address.kind {
        Some((*id, offset))
    } else {
        None
    }
}

fn has_spillable_store(method: &SemanticMethod) -> bool {
    method.blocks.iter().any(|b| {
        b.statements.iter().any(|s| {
            matches!(&s.kind, SemanticStatementKind::StoreIntrinsic { name, .. } if name.as_ref().starts_with("store."))
        })
    })
}

fn single_assignments(method: &SemanticMethod) -> IndexMap<i32, Arc<SemanticExpression>> {
    let mut counts: IndexMap<i32, i32> = IndexMap::new();
    let mut values: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                *counts.entry(*id).or_insert(0) += 1;
                values.insert(*id, value.clone());
            }
        }
    }
    values.retain(|id, _| counts.get(id).copied().unwrap_or(0) == 1);
    values
}

fn stack_frame_bases(method: &SemanticMethod) -> IndexSet<i32> {
    let single = single_assignments(method);
    let mut frame_bases: IndexSet<i32> = IndexSet::new();
    let mut changed = true;
    while changed {
        changed = false;
        for (id, definition) in &single {
            if !frame_bases.contains(id) && is_frame_address(definition, &frame_bases) {
                frame_bases.insert(*id);
                changed = true;
            }
        }
    }
    frame_bases
}

fn is_frame_address(expression: &Arc<SemanticExpression>, frame_bases: &IndexSet<i32>) -> bool {
    is_frame_address_inner(expression, frame_bases)
}

fn is_frame_address_inner(expression: &SemanticExpression, frame_bases: &IndexSet<i32>) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Unknown { reason, .. } => is_stack_pointer_live_in(reason),
        SemanticExpressionKind::Local { id, .. } => frame_bases.contains(id),
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(operator.as_ref(), "+" | "-") => {
            (is_frame_address_inner(left, frame_bases)
                && matches!(right.kind, SemanticExpressionKind::Constant { .. }))
                || (is_frame_address_inner(right, frame_bases)
                    && matches!(left.kind, SemanticExpressionKind::Constant { .. }))
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if FRAME_ADDRESS_INTRINSICS.contains(&name.as_ref()) => arguments
            .iter()
            .any(|a| is_frame_address_inner(a, frame_bases)),
        _ => false,
    }
}

fn is_stack_pointer_live_in(reason: &str) -> bool {
    let Some(rest) = reason.strip_prefix(LIVE_IN_PREFIX) else {
        return false;
    };
    let register = rest.split('#').next().unwrap_or("");
    register == "sp" || register == "wsp"
}

fn collect_float_return_placeholders(method: &SemanticMethod) -> IndexSet<i32> {
    let mut definitions: IndexMap<i32, Vec<Arc<SemanticExpression>>> = IndexMap::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                definitions.entry(*id).or_default().push(value.clone());
            }
        }
    }
    let mut result: IndexSet<i32> = IndexSet::new();
    let mut changed = true;
    while changed {
        changed = false;
        for (id, values) in &definitions {
            if result.contains(id) || values.is_empty() {
                continue;
            }
            let all_float = values.iter().all(|value| {
                let is_direct = matches!(&value.kind, SemanticExpressionKind::Unknown { reason, .. }
                    if (reason.starts_with(CLOBBER_PREFIX)
                        && reason[CLOBBER_PREFIX.len()..].trim() == "v0")
                        || LateHfaReturnElementFolding::producer(reason.as_ref()).is_some());
                let is_copy = matches!(&value.kind, SemanticExpressionKind::Local { id: copied, .. } if result.contains(copied));
                is_direct || is_copy
            });
            if all_float {
                result.insert(*id);
                changed = true;
            }
        }
    }
    result
}

fn rewrite_statement(
    statement: &SemanticStatement,
    placeholders: &IndexSet<i32>,
    float_return_locals: &IndexSet<i32>,
    pruned: &Cell<i32>,
) -> SemanticStatement {
    match &statement.kind {
        SemanticStatementKind::Assign { target, value } => SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: target.clone(),
                value: rewrite_expr(value, placeholders, float_return_locals, pruned),
            },
            evidence: statement.evidence.clone(),
        },
        SemanticStatementKind::Expression { value } => SemanticStatement {
            kind: SemanticStatementKind::Expression {
                value: rewrite_expr(value, placeholders, float_return_locals, pruned),
            },
            evidence: statement.evidence.clone(),
        },
        SemanticStatementKind::Return { value } => SemanticStatement {
            kind: SemanticStatementKind::Return {
                value: value
                    .as_ref()
                    .map(|v| rewrite_expr(v, placeholders, float_return_locals, pruned)),
            },
            evidence: statement.evidence.clone(),
        },
        _ => statement.clone(),
    }
}

fn rewrite_expr(
    expression: &Arc<SemanticExpression>,
    placeholders: &IndexSet<i32>,
    float_return_locals: &IndexSet<i32>,
    pruned: &Cell<i32>,
) -> Arc<SemanticExpression> {
    let rewritten_children =
        rewrite_children(expression, placeholders, float_return_locals, pruned);
    if let SemanticExpressionKind::RuntimeIntrinsic {
        name,
        arguments,
        argument_registers,
        float_registers,
        ..
    } = &rewritten_children.kind
        && name.as_ref().starts_with("call.")
    {
        let keep: Vec<bool> = arguments
            .iter()
            .map(|a| !is_placeholder(&Arc::new(a.clone()), placeholders))
            .collect();
        if keep.iter().all(|k| *k) {
            return rewritten_children;
        }
        pruned.set(pruned.get() + (arguments.len() - keep.iter().filter(|k| **k).count()) as i32);
        let kept: Vec<SemanticExpression> = arguments
            .iter()
            .zip(keep.iter())
            .filter_map(|(a, k)| k.then_some(a.clone()))
            .collect();
        let has_registers =
            !argument_registers.is_empty() && argument_registers.len() == arguments.len();
        let mut new_float_registers = float_registers.clone();
        if name.as_ref() == "call.indirect" && has_registers && !float_return_locals.is_empty() {
            let mut updated: Option<Vec<SemanticExpression>> = None;
            for (index, argument) in arguments.iter().enumerate() {
                if keep[index] {
                    continue;
                }
                let SemanticExpressionKind::Local { id, .. } = &argument.kind else {
                    continue;
                };
                if !float_return_locals.contains(id) {
                    continue;
                }
                let register = &argument_registers[index];
                if !(register.len() == 2
                    && register.as_bytes()[0] == b'v'
                    && (b'0'..=b'7').contains(&register.as_bytes()[1]))
                {
                    continue;
                }
                let slot = (register.as_bytes()[1] - b'0') as usize;
                let list = updated.get_or_insert_with(|| new_float_registers.to_vec());
                while list.len() <= slot {
                    list.push((**SemanticExpression::float_register_hole()).clone());
                }
                if SemanticExpression::is_float_register_hole(&Arc::new(list[slot].clone())) {
                    list[slot] = argument.clone();
                }
            }
            if let Some(list) = updated {
                new_float_registers = Arc::from(list);
            }
        }
        let registers: Arc<[Arc<str>]> = if has_registers {
            Arc::from(
                argument_registers
                    .iter()
                    .zip(keep.iter())
                    .filter_map(|(r, k)| k.then_some(r.clone()))
                    .collect::<Vec<_>>(),
            )
        } else {
            Arc::from(Vec::new())
        };
        let mut expr = (*rewritten_children).clone();
        if let SemanticExpressionKind::RuntimeIntrinsic {
            arguments: args,
            argument_registers: regs,
            float_registers: floats,
            ..
        } = &mut expr.kind
        {
            *args = Arc::from(kept);
            *regs = registers;
            *floats = new_float_registers;
        }
        return Arc::new(expr);
    }
    if let SemanticExpressionKind::Call { arguments, .. } = &rewritten_children.kind
        && let Some((remaining, dropped)) = try_drop_trailing_residue(arguments, placeholders)
    {
        pruned.set(pruned.get() + dropped);
        let mut expr = (*rewritten_children).clone();
        if let SemanticExpressionKind::Call {
            arguments: args, ..
        } = &mut expr.kind
        {
            *args = Arc::from(remaining);
        }
        return Arc::new(expr);
    }
    rewritten_children
}

fn rewrite_children(
    expression: &Arc<SemanticExpression>,
    placeholders: &IndexSet<i32>,
    float_return_locals: &IndexSet<i32>,
    pruned: &Cell<i32>,
) -> Arc<SemanticExpression> {
    let mut expr = (**expression).clone();
    match &mut expr.kind {
        SemanticExpressionKind::Call {
            receiver,
            arguments,
            ..
        } => {
            if let Some(rec) = receiver {
                *rec = rewrite_expr(rec, placeholders, float_return_locals, pruned);
            }
            *arguments = rewrite_all(arguments, placeholders, float_return_locals, pruned);
        }
        SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
            *arguments = rewrite_all(arguments, placeholders, float_return_locals, pruned);
        }
        SemanticExpressionKind::Binary { left, right, .. } => {
            *left = rewrite_expr(left, placeholders, float_return_locals, pruned);
            *right = rewrite_expr(right, placeholders, float_return_locals, pruned);
        }
        SemanticExpressionKind::Unary { operand, .. } => {
            *operand = rewrite_expr(operand, placeholders, float_return_locals, pruned);
        }
        SemanticExpressionKind::Field { receiver, .. } => {
            if let Some(rec) = receiver {
                *rec = rewrite_expr(rec, placeholders, float_return_locals, pruned);
            }
        }
        SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            ..
        } => {
            *array = rewrite_expr(array, placeholders, float_return_locals, pruned);
            *index = rewrite_expr(index, placeholders, float_return_locals, pruned);
            if let Some(second) = second {
                *second = rewrite_expr(second, placeholders, float_return_locals, pruned);
            }
        }
        SemanticExpressionKind::NewObject { arguments, .. } => {
            *arguments = rewrite_all(arguments, placeholders, float_return_locals, pruned);
        }
        _ => {}
    }
    Arc::new(expr)
}

fn rewrite_all(
    arguments: &[SemanticExpression],
    placeholders: &IndexSet<i32>,
    float_return_locals: &IndexSet<i32>,
    pruned: &Cell<i32>,
) -> Arc<[SemanticExpression]> {
    Arc::from(
        arguments
            .iter()
            .map(|a| {
                let rewritten = rewrite_expr(
                    &Arc::new(a.clone()),
                    placeholders,
                    float_return_locals,
                    pruned,
                );
                (*rewritten).clone()
            })
            .collect::<Vec<_>>(),
    )
}

/// 已绑定调用的尾部占位寄存器残留剥掉（至少留一个实参）。
fn try_drop_trailing_residue(
    arguments: &[SemanticExpression],
    placeholders: &IndexSet<i32>,
) -> Option<(Vec<SemanticExpression>, i32)> {
    if arguments.is_empty() {
        return None;
    }
    let mut kept: Vec<SemanticExpression> = arguments.to_vec();
    let mut dropped = 0i32;
    while kept.len() > 1 {
        let last = kept.last().expect("last");
        if SemanticAbi::is_register_residue_with(last, &|value| is_placeholder(value, placeholders))
        {
            kept.pop();
            dropped += 1;
        } else {
            break;
        }
    }
    (dropped > 0).then_some((kept, dropped))
}
