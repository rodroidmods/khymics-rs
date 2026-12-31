//! Port of `Khymics.Decompiler/Structuring/TryFinallyPass.AsyncFinally.cs` (660 lines):
//! `TryFinallyPass` 的 partial 补充面——识别 Roslyn 降层的 C# 6+ `async` 块内 `await`：
//! 1. `try { B } finally { await F(); }`（含 `await using` 的 `DisposeAsync()`）：
//!    Roslyn 降成 `saved = null; try { B } catch (object e) { saved = e; } F; if (saved != null) { ... ExceptionDispatchInfo.Capture(ex).Throw(); }`，
//!    否则直接发射会产生非法 `catch (object)` / `throw object`（CS0155）。
//! 2. `try { B } catch (T e) { await H(e); }`：
//!    Roslyn 降成 `mode = 0; try { B } catch (T e) { saved = e; mode = 1; } if (mode == 1) { H(saved); }`。
//!
//! 本文件是主文件的第二块 `impl TryFinallyPass`（Rust partial 等价面），
//! 共享状态字段（`uses` 等）声明在主文件 `try_finally_pass.rs`。

use std::collections::HashSet;
use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap as CoreMap,
    SemanticExpressionWalk as CoreWalk, SemanticStatementKind,
};

use crate::semantics::semantic_constants::SemanticConstants;

use super::structured_ast::{CatchClause, StructuredStatement};
use super::structured_continuation::StructuredContinuation;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_statement_factory::StructuredStatementFactory;
use super::try_finally_pass::{
    TryFinallyPass, block_statements, is_catch_all_type, labels, local_id, make_finally_try,
};

impl TryFinallyPass {
    pub(crate) fn try_fold_async_try_clause(
        &self,
        guarded: &StructuredStatement,
        statements: &[StructuredStatement],
        index: i32,
        output: &mut Vec<StructuredStatement>,
    ) -> Option<i32> {
        let StructuredStatement::Try {
            is_finally,
            catches,
            finally,
            ..
        } = guarded
        else {
            return None;
        };
        if *is_finally || !catches.is_empty() || finally.is_some() {
            return None;
        }

        self.try_fold_async_finally(guarded, statements, index, output)
            .or_else(|| self.try_fold_async_catch(guarded, statements, index, output))
    }

    fn try_fold_async_finally(
        &self,
        guarded: &StructuredStatement,
        statements: &[StructuredStatement],
        index: i32,
        output: &mut Vec<StructuredStatement>,
    ) -> Option<i32> {
        let StructuredStatement::Try {
            body,
            handler,
            evidence,
            catch_type,
            ..
        } = guarded
        else {
            return None;
        };
        let (saved_id, mode_id, _) = try_extract_pending_exception_save(guarded);
        if !is_catch_all_type(catch_type.as_ref()) || mode_id.is_some() || saved_id.is_none() {
            return None;
        }
        let pending_id = saved_id.expect("checked");

        // 若 try 体内有直接绕过后续 finally 段的 return / break / continue / 外部 goto，则不能盲目合并。
        if body_may_bypass_following_finally(body) {
            return None;
        }

        // 向前找 Roslyn 生成的 `if (saved != null) { ... ExceptionDispatchInfo.Capture(ex).Throw(); }` 重抛段。
        let mut rethrow_start: i32 = -1;
        let mut rethrow_end: i32 = -1;
        let mut search = index + 1;
        while search < statements.len() as i32 {
            if let Some(end_idx) = try_match_pending_rethrow(statements, search, pending_id) {
                rethrow_start = search;
                rethrow_end = end_idx;
                break;
            }
            search += 1;
        }

        if rethrow_start <= index + 1 {
            return None;
        }

        let finally_start = (index + 1) as usize;
        let finally_stmts = statements[finally_start..rethrow_start as usize].to_vec();
        if !finally_stmts.iter().any(has_await)
            || finally_stmts
                .iter()
                .any(|stmt| mentions_local(stmt, pending_id))
            || finally_stmts.iter().any(may_jump_out_of_finally)
        {
            return None;
        }

        // 检查紧邻 try 之前的 `saved = null` 初始清零与重抛之后的 `saved = null` 收尾。
        let mut seed_removed = false;
        let mut seed_count: i32 = 0;
        if !output.is_empty()
            && is_null_or_default_assign(output.last().expect("checked"), pending_id)
        {
            seed_removed = true;
            seed_count = count_local_occurrences(output.last().expect("checked"), pending_id);
        }

        let mut cleanup_end = rethrow_end;
        let mut cleanup_count: i32 = 0;
        if (cleanup_end + 1) < statements.len() as i32
            && is_null_or_default_assign(&statements[(cleanup_end + 1) as usize], pending_id)
        {
            cleanup_end += 1;
            cleanup_count = count_local_occurrences(&statements[cleanup_end as usize], pending_id);
        }

        let mut accounted =
            seed_count + cleanup_count + count_local_occurrences(handler, pending_id);
        for i in rethrow_start..=rethrow_end {
            accounted += count_local_occurrences(&statements[i as usize], pending_id);
        }

        if let Some(uses) = &self.uses
            && uses.get(&pending_id).copied().unwrap_or(0) != accounted
        {
            return None;
        }

        if seed_removed {
            output.pop();
        }

        output.push(make_finally_try(
            (**body).clone(),
            StructuredStatementFactory::block(finally_stmts),
            evidence.clone(),
        ));
        Some(cleanup_end - index)
    }

    fn try_fold_async_catch(
        &self,
        guarded: &StructuredStatement,
        statements: &[StructuredStatement],
        index: i32,
        output: &mut Vec<StructuredStatement>,
    ) -> Option<i32> {
        if index + 1 >= statements.len() as i32 {
            return None;
        }
        let (saved_id, mode_id, mode_const) = try_extract_pending_exception_save(guarded);
        let flag_id = mode_id?;
        let expected_mode = mode_const?;
        if expected_mode == 0 {
            return None;
        }

        let StructuredStatement::Try {
            handler, exception, ..
        } = guarded
        else {
            return None;
        };
        let StructuredStatement::If {
            condition: dispatch_condition,
            then: dispatch_then,
            otherwise: dispatch_else,
            ..
        } = &statements[(index + 1) as usize]
        else {
            return None;
        };
        if dispatch_else.is_some()
            || !is_local_equals_constant(dispatch_condition, flag_id, expected_mode)
            || !has_await(dispatch_then)
        {
            return None;
        }

        // 在 output 末尾找 `mode = 0`（以及可选的 `saved = null`）初始清零。
        let mut remove_output_count: usize = 0;
        let mut flag_seed_count: i32 = 0;
        let mut saved_seed_count: i32 = 0;
        let mut saw_flag_zero = false;
        let mut back: usize = 1;
        while back <= 2 && output.len() >= back {
            let prev = output[output.len() - back].clone();
            if !saw_flag_zero && is_local_zero_assign(&prev, flag_id) {
                saw_flag_zero = true;
                remove_output_count = back;
                flag_seed_count += count_local_occurrences(&prev, flag_id);
                back += 1;
                continue;
            }

            if let Some(sid) = saved_id
                && is_null_or_default_assign(&prev, sid)
            {
                remove_output_count = back;
                saved_seed_count += count_local_occurrences(&prev, sid);
                back += 1;
                continue;
            }

            break;
        }

        if !saw_flag_zero {
            return None;
        }

        let flag_accounted = flag_seed_count
            + count_local_occurrences(handler, flag_id)
            + count_local_occurrences_in_expr(dispatch_condition, flag_id);
        if let Some(uses) = &self.uses
            && uses.get(&flag_id).copied().unwrap_or(0) != flag_accounted
        {
            return None;
        }

        let mut end_index = index + 1;
        let mut saved_cleanup_count: i32 = 0;
        if let Some(sid2) = saved_id
            && end_index + 1 < statements.len() as i32
            && is_null_or_default_assign(&statements[(end_index + 1) as usize], sid2)
        {
            end_index += 1;
            saved_cleanup_count = count_local_occurrences(&statements[end_index as usize], sid2);
        }

        if let Some(sid_check) = saved_id {
            let saved_accounted = saved_seed_count
                + count_local_occurrences(handler, sid_check)
                + count_local_occurrences(dispatch_then, sid_check)
                + saved_cleanup_count;
            if let Some(uses) = &self.uses
                && uses.get(&sid_check).copied().unwrap_or(0) != saved_accounted
            {
                return None;
            }
        }

        for _ in 0..remove_output_count {
            output.pop();
        }

        let mut handler_body = (**dispatch_then).clone();
        if let Some(sid_replace) = saved_id
            && let Some(caught_local) = exception.clone()
        {
            handler_body = replace_local_in_block(&handler_body, sid_replace, &caught_local);
        }
        // `guarded with { Handler = handlerBody }`
        let mut result = guarded.clone();
        if let StructuredStatement::Try { handler: slot, .. } = &mut result {
            *slot = Box::new(handler_body);
        }
        output.push(result);
        Some(end_index - index)
    }
}

fn try_extract_pending_exception_save(
    guarded: &StructuredStatement,
) -> (Option<i32>, Option<i32>, Option<i64>) {
    let StructuredStatement::Try {
        handler, exception, ..
    } = guarded
    else {
        return (None, None, None);
    };
    let caught_id = exception.as_ref().and_then(|e| local_id(e));
    let mut saved_id: Option<i32> = None;
    let mut mode_id: Option<i32> = None;
    let mut mode_value: Option<i64> = None;
    let mut visible: i32 = 0;
    for stmt in block_statements(handler) {
        if StructuredContinuation::is_invisible(&stmt) {
            continue;
        }

        visible += 1;
        let StructuredStatement::Semantic { statement, .. } = &stmt else {
            return (None, None, None);
        };
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return (None, None, None);
        };
        let Some(target_id) = local_id(target) else {
            return (None, None, None);
        };

        let peeled = peel_cast_or_copy(value);
        if caught_id.is_some() && local_id(peeled) == caught_id {
            if saved_id.is_some() {
                return (None, None, None);
            }

            saved_id = Some(target_id);
            continue;
        }

        if let Some(constant) = SemanticConstants::try_int64(peeled) {
            if mode_id.is_some() {
                return (None, None, None);
            }

            mode_id = Some(target_id);
            mode_value = Some(constant);
            continue;
        }

        return (None, None, None);
    }

    if visible > 0 && (saved_id.is_some() || mode_id.is_some()) {
        (saved_id, mode_id, mode_value)
    } else {
        (None, None, None)
    }
}

fn try_match_pending_rethrow(
    statements: &[StructuredStatement],
    start_index: i32,
    saved_id: i32,
) -> Option<i32> {
    let mut check_id = saved_id;
    let mut if_index = start_index;

    // Roslyn 有时先拷贝 `object obj = saved;` 再 `if (obj != null)`。
    if let StructuredStatement::Semantic { statement, .. } = &statements[start_index as usize]
        && let SemanticStatementKind::Assign { target, value: rhs } = &statement.kind
        && local_id(peel_cast_or_copy(rhs)) == Some(saved_id)
        && let Some(copy_id) = local_id(target)
        && start_index + 1 < statements.len() as i32
    {
        check_id = copy_id;
        if_index = start_index + 1;
    }

    let StructuredStatement::If {
        condition,
        then,
        otherwise: None,
        ..
    } = &statements[if_index as usize]
    else {
        return None;
    };
    if !is_local_not_null_condition(condition, check_id)
        || !is_exception_dispatch_info_rethrow_body(then, check_id, saved_id)
    {
        return None;
    }

    Some(if_index)
}

fn is_exception_dispatch_info_rethrow_body(
    body: &StructuredStatement,
    check_id: i32,
    saved_id: i32,
) -> bool {
    let mut aliases: HashSet<i32> = HashSet::new();
    aliases.insert(check_id);
    aliases.insert(saved_id);
    let mut saw_edi_throw = false;
    for stmt in block_statements(body) {
        if StructuredContinuation::is_invisible(&stmt) {
            continue;
        }

        match &stmt {
            StructuredStatement::Semantic { statement, .. } => match &statement.kind {
                SemanticStatementKind::Assign { target, value } => {
                    if is_pure_alias_or_capture(value, &aliases)
                        && let Some(local_id_value) = local_id(target)
                    {
                        aliases.insert(local_id_value);
                        continue;
                    }

                    return false;
                }
                SemanticStatementKind::Expression { value }
                    if is_edi_throw_call(value, &aliases) =>
                {
                    saw_edi_throw = true;
                    continue;
                }
                SemanticStatementKind::Throw {
                    value: thrown,
                    is_rethrow,
                    ..
                } => {
                    // NOTE(port): C# `thrown is null` 对应裸重抛（Rust `is_rethrow`，值是 Constant(null)）。
                    if *is_rethrow
                        || aliases.contains(&local_id(peel_cast_or_copy(thrown)).unwrap_or(-1))
                    {
                        continue;
                    }

                    return false;
                }
                _ => return false,
            },
            StructuredStatement::If {
                condition,
                then,
                otherwise: None,
                ..
            } if is_alias_null_check(condition, &aliases)
                && block_statements(then)
                    .iter()
                    .filter(|s| !StructuredContinuation::is_invisible(s))
                    .all(|s| {
                        matches!(
                            s,
                            StructuredStatement::Semantic { statement, .. }
                                if matches!(
                                    &statement.kind,
                                    SemanticStatementKind::Throw { value: tv, .. }
                                        if local_id(peel_cast_or_copy(tv)).is_some_and(|id| aliases.contains(&id))
                                )
                        )
                    }) =>
            {
                continue;
            }
            _ => return false,
        }
    }

    saw_edi_throw
}

fn is_pure_alias_or_capture(value: &SemanticExpression, aliases: &HashSet<i32>) -> bool {
    let peeled = peel_cast_or_copy(value);
    if let Some(id) = local_id(peeled)
        && aliases.contains(&id)
    {
        return true;
    }

    if let SemanticExpressionKind::Binary { operator, left, .. } = &peeled.kind
        && operator.as_ref() == "as"
        && let Some(id) = local_id(peel_cast_or_copy(left))
        && aliases.contains(&id)
    {
        return true;
    }

    if let SemanticExpressionKind::Call {
        method,
        display_name,
        arguments,
        ..
    } = &peeled.kind
        && (method
            .as_ref()
            .is_some_and(|m| m.name.as_ref() == "Capture")
            || matches!(
                display_name.as_ref(),
                "Capture" | "ExceptionDispatchInfo.Capture"
            ))
        && (method
            .as_ref()
            .is_some_and(|m| m.declaring_type.name.as_ref() == "ExceptionDispatchInfo")
            || display_name.as_ref().contains("ExceptionDispatchInfo"))
        && arguments.len() == 1
        && let Some(id) = local_id(peel_cast_or_copy(&arguments[0]))
        && aliases.contains(&id)
    {
        return true;
    }

    false
}

fn is_edi_throw_call(expression: &SemanticExpression, aliases: &HashSet<i32>) -> bool {
    let SemanticExpressionKind::Call {
        method,
        display_name,
        receiver,
        ..
    } = &expression.kind
    else {
        return false;
    };
    if !(method.as_ref().is_some_and(|m| m.name.as_ref() == "Throw")
        || matches!(
            display_name.as_ref(),
            "Throw" | "ExceptionDispatchInfo.Throw"
        ))
    {
        return false;
    }

    let Some(receiver) = receiver else {
        return false;
    };
    let peeled = peel_cast_or_copy(receiver);
    (local_id(peeled).is_some_and(|id| aliases.contains(&id)))
        || is_pure_alias_or_capture(peeled, aliases)
}

fn is_alias_null_check(condition: &SemanticExpression, aliases: &HashSet<i32>) -> bool {
    let peeled = peel_cast_or_copy(condition);
    match &peeled.kind {
        SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => {
            local_id(peel_cast_or_copy(operand)).is_some_and(|id| aliases.contains(&id))
        }
        SemanticExpressionKind::Binary {
            operator,
            left: l,
            right: r,
        } if operator.as_ref() == "==" => {
            (local_id(peel_cast_or_copy(l)).is_some_and(|id| aliases.contains(&id))
                && is_zero_or_null(r))
                || (local_id(peel_cast_or_copy(r)).is_some_and(|id| aliases.contains(&id))
                    && is_zero_or_null(l))
        }
        _ => false,
    }
}

fn is_local_not_null_condition(condition: &SemanticExpression, local_id_value: i32) -> bool {
    let peeled = peel_cast_or_copy(condition);
    match &peeled.kind {
        SemanticExpressionKind::Local { .. } => local_id(peeled) == Some(local_id_value),
        SemanticExpressionKind::Binary {
            operator,
            left: l,
            right: r,
        } if operator.as_ref() == "!=" => {
            (local_id(peel_cast_or_copy(l)) == Some(local_id_value) && is_zero_or_null(r))
                || (local_id(peel_cast_or_copy(r)) == Some(local_id_value) && is_zero_or_null(l))
        }
        _ => false,
    }
}

fn is_local_equals_constant(
    condition: &SemanticExpression,
    local_id_value: i32,
    constant: i64,
) -> bool {
    let peeled = peel_cast_or_copy(condition);
    let SemanticExpressionKind::Binary {
        operator,
        left: l,
        right: r,
    } = &peeled.kind
    else {
        return false;
    };
    operator.as_ref() == "=="
        && ((local_id(peel_cast_or_copy(l)) == Some(local_id_value)
            && SemanticConstants::try_int64(peel_cast_or_copy(r)) == Some(constant))
            || (local_id(peel_cast_or_copy(r)) == Some(local_id_value)
                && SemanticConstants::try_int64(peel_cast_or_copy(l)) == Some(constant)))
}

fn is_null_or_default_assign(statement: &StructuredStatement, local_id_value: i32) -> bool {
    matches!(
        statement,
        StructuredStatement::Semantic { statement, .. }
            if matches!(
                &statement.kind,
                SemanticStatementKind::Assign { target, value }
                    if local_id(target) == Some(local_id_value) && is_zero_or_null(value)
            )
    )
}

fn is_local_zero_assign(statement: &StructuredStatement, local_id_value: i32) -> bool {
    let StructuredStatement::Semantic { statement, .. } = statement else {
        return false;
    };
    let SemanticStatementKind::Assign { target, value } = &statement.kind else {
        return false;
    };
    local_id(target) == Some(local_id_value)
        && SemanticConstants::try_int64(peel_cast_or_copy(value)) == Some(0)
}

fn is_zero_or_null(expression: &SemanticExpression) -> bool {
    let peeled = peel_cast_or_copy(expression);
    matches!(
        &peeled.kind,
        SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if matches!(name.as_ref(), "Default" | "Uninitialized")
    ) || matches!(
        &peeled.kind,
        SemanticExpressionKind::Constant {
            value: ConstValue::Null,
            ..
        }
    ) || SemanticConstants::try_int64(peeled) == Some(0)
}

fn peel_cast_or_copy(expression: &SemanticExpression) -> &SemanticExpression {
    let mut current = expression;
    loop {
        match &current.kind {
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(
                    operator.as_ref(),
                    "copy" | "cast" | "as" | "zero_extend" | "sign_extend"
                ) =>
            {
                current = operand;
            }
            _ => return current,
        }
    }
}

fn has_await(statement: &StructuredStatement) -> bool {
    StructuredExpressionWalk::all(statement)
        .iter()
        .any(|node| matches!(node.kind, SemanticExpressionKind::Await { .. }))
}

fn mentions_local(statement: &StructuredStatement, local_id_value: i32) -> bool {
    StructuredExpressionWalk::all(statement)
        .iter()
        .any(|node| local_id(node) == Some(local_id_value))
}

fn count_local_occurrences(statement: &StructuredStatement, local_id_value: i32) -> i32 {
    StructuredExpressionWalk::all(statement)
        .iter()
        .filter(|node| local_id(node) == Some(local_id_value))
        .count() as i32
}

fn count_local_occurrences_in_expr(expression: &SemanticExpression, local_id_value: i32) -> i32 {
    let wrapped = Arc::new(expression.clone());
    CoreWalk::all(Some(&wrapped))
        .iter()
        .filter(|node| local_id(node) == Some(local_id_value))
        .count() as i32
}

fn body_may_bypass_following_finally(body: &StructuredStatement) -> bool {
    let defined_labels = labels(body);
    has_escaping_jump(body, &defined_labels, 0, 0)
}

fn has_escaping_jump(
    stmt: &StructuredStatement,
    defined_labels: &HashSet<String>,
    loop_depth: i32,
    switch_depth: i32,
) -> bool {
    match stmt {
        StructuredStatement::Semantic { statement, .. } => {
            matches!(statement.kind, SemanticStatementKind::Return { .. })
        }
        StructuredStatement::Break { .. } => loop_depth == 0 && switch_depth == 0,
        StructuredStatement::Continue { .. } => loop_depth == 0,
        StructuredStatement::Goto { target_label, .. } => {
            !defined_labels.contains(target_label.as_ref())
        }
        StructuredStatement::Block { statements, .. } => statements
            .iter()
            .any(|s| has_escaping_jump(s, defined_labels, loop_depth, switch_depth)),
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            has_escaping_jump(then, defined_labels, loop_depth, switch_depth)
                || otherwise.as_ref().is_some_and(|el| {
                    has_escaping_jump(el, defined_labels, loop_depth, switch_depth)
                })
        }
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::For { body, .. }
        | StructuredStatement::ForEach { body, .. } => {
            has_escaping_jump(body, defined_labels, loop_depth + 1, switch_depth)
        }
        StructuredStatement::Using { body, .. } => {
            has_escaping_jump(body, defined_labels, loop_depth, switch_depth)
        }
        StructuredStatement::Switch { cases, default, .. } => {
            cases.iter().any(|case| {
                let StructuredStatement::SwitchCase { body, .. } = case else {
                    return false;
                };
                has_escaping_jump(body, defined_labels, loop_depth, switch_depth + 1)
            }) || has_escaping_jump(default, defined_labels, loop_depth, switch_depth + 1)
        }
        StructuredStatement::Try { .. } => {
            let StructuredStatement::Try {
                body,
                handler,
                catches,
                finally,
                ..
            } = stmt
            else {
                unreachable!("matched Try above")
            };
            has_escaping_jump(body, defined_labels, loop_depth, switch_depth)
                || has_escaping_jump(handler, defined_labels, loop_depth, switch_depth)
                || (!catches.is_empty()
                    && catches.iter().any(|c| {
                        has_escaping_jump(&c.body, defined_labels, loop_depth, switch_depth)
                    }))
                || finally.as_ref().is_some_and(|fin| {
                    has_escaping_jump(fin, defined_labels, loop_depth, switch_depth)
                })
        }
        _ => false,
    }
}

fn may_jump_out_of_finally(stmt: &StructuredStatement) -> bool {
    matches!(
        stmt,
        StructuredStatement::Goto { .. }
            | StructuredStatement::Label { .. }
            | StructuredStatement::Break { .. }
            | StructuredStatement::Continue { .. }
    ) || matches!(
        stmt,
        StructuredStatement::Semantic { statement, .. }
            if matches!(statement.kind, SemanticStatementKind::Return { .. })
    ) || matches!(
        stmt,
        StructuredStatement::Block { statements, .. }
            if statements.iter().any(may_jump_out_of_finally)
    ) || matches!(
        stmt,
        StructuredStatement::If { then, otherwise, .. }
            if may_jump_out_of_finally(then)
                || otherwise
                    .as_ref()
                    .is_some_and(|el| may_jump_out_of_finally(el))
    )
}

fn replace_local_in_block(
    block: &StructuredStatement,
    from_id: i32,
    to_local: &Arc<SemanticExpression>,
) -> StructuredStatement {
    fn map_expr(
        expr: &Arc<SemanticExpression>,
        from_id: i32,
        to_local: &Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        let to_local = to_local.clone();
        CoreMap::map(expr.clone(), &|node: Arc<SemanticExpression>| {
            if local_id(&node) == Some(from_id) {
                to_local.clone()
            } else {
                node
            }
        })
    }

    fn map_stmt(
        stmt: &StructuredStatement,
        from_id: i32,
        to_local: &Arc<SemanticExpression>,
    ) -> StructuredStatement {
        match stmt {
            StructuredStatement::Semantic {
                statement,
                evidence,
            } => {
                let to_local = to_local.clone();
                StructuredStatement::Semantic {
                    statement: CoreMap::map_statement(statement, &|node: Arc<
                        SemanticExpression,
                    >| {
                        if local_id(&node) == Some(from_id) {
                            to_local.clone()
                        } else {
                            node
                        }
                    }),
                    evidence: evidence.clone(),
                }
            }
            StructuredStatement::Block { statements, .. } => StructuredStatementFactory::block(
                statements
                    .iter()
                    .map(|s| map_stmt(s, from_id, to_local))
                    .collect::<Vec<_>>(),
            ),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: map_expr(condition, from_id, to_local),
                then: Box::new(map_stmt(then, from_id, to_local)),
                otherwise: otherwise
                    .as_ref()
                    .map(|el| Box::new(map_stmt(el, from_id, to_local))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: map_expr(condition, from_id, to_local),
                body: Box::new(map_stmt(body, from_id, to_local)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(map_stmt(body, from_id, to_local)),
                condition: map_expr(condition, from_id, to_local),
                evidence: evidence.clone(),
            },
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                evidence,
                extra_initializers,
                extra_iterators,
            } => StructuredStatement::For {
                initializer: {
                    let to_local = to_local.clone();
                    CoreMap::map_statement(initializer, &|node: Arc<SemanticExpression>| {
                        if local_id(&node) == Some(from_id) {
                            to_local.clone()
                        } else {
                            node
                        }
                    })
                },
                condition: map_expr(condition, from_id, to_local),
                iterator: {
                    let to_local = to_local.clone();
                    CoreMap::map_statement(iterator, &|node: Arc<SemanticExpression>| {
                        if local_id(&node) == Some(from_id) {
                            to_local.clone()
                        } else {
                            node
                        }
                    })
                },
                body: Box::new(map_stmt(body, from_id, to_local)),
                evidence: evidence.clone(),
                extra_initializers: extra_initializers.clone(),
                extra_iterators: extra_iterators.clone(),
            },
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => StructuredStatement::ForEach {
                item: item.clone(),
                collection: map_expr(collection, from_id, to_local),
                body: Box::new(map_stmt(body, from_id, to_local)),
                evidence: evidence.clone(),
                typed_item: *typed_item,
            },
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                evidence,
                is_lock,
            } => StructuredStatement::Using {
                resource: if local_id(resource) == Some(from_id) {
                    to_local.clone()
                } else {
                    resource.clone()
                },
                initializer: initializer.clone(),
                body: Box::new(map_stmt(body, from_id, to_local)),
                evidence: evidence.clone(),
                is_lock: *is_lock,
            },
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => StructuredStatement::Switch {
                selector: map_expr(selector, from_id, to_local),
                cases: Arc::from(
                    cases
                        .iter()
                        .map(|case| {
                            let StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence: case_evidence,
                                includes_default,
                            } = case
                            else {
                                return case.clone();
                            };
                            StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(map_stmt(body, from_id, to_local)),
                                evidence: case_evidence.clone(),
                                includes_default: *includes_default,
                            }
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(map_stmt(default, from_id, to_local)),
                evidence: evidence.clone(),
            },
            StructuredStatement::Try { .. } => {
                let StructuredStatement::Try {
                    body,
                    handler,
                    evidence,
                    exception,
                    catch_type,
                    is_finally,
                    catches,
                    finally,
                    is_fault,
                } = stmt
                else {
                    unreachable!("matched Try above")
                };
                StructuredStatement::Try {
                    body: Box::new(map_stmt(body, from_id, to_local)),
                    handler: Box::new(map_stmt(handler, from_id, to_local)),
                    evidence: evidence.clone(),
                    exception: exception.clone(),
                    catch_type: catch_type.clone(),
                    is_finally: *is_finally,
                    catches: if catches.is_empty() {
                        catches.clone()
                    } else {
                        Arc::from(
                            catches
                                .iter()
                                .map(|c| CatchClause {
                                    body: Box::new(map_stmt(&c.body, from_id, to_local)),
                                    evidence: c.evidence.clone(),
                                    exception: c.exception.clone(),
                                    catch_type: c.catch_type.clone(),
                                    filter: c
                                        .filter
                                        .as_ref()
                                        .map(|flt| map_expr(flt, from_id, to_local)),
                                })
                                .collect::<Vec<_>>(),
                        )
                    },
                    finally: finally
                        .as_ref()
                        .map(|fin| Box::new(map_stmt(fin, from_id, to_local))),
                    is_fault: *is_fault,
                }
            }
            other => other.clone(),
        }
    }

    map_stmt(block, from_id, to_local)
}
