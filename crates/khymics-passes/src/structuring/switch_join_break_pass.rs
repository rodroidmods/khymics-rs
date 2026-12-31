//! Port of `Khymics.Decompiler/Structuring/SwitchJoinBreakPass.cs` (1217 lines):
//! 把「跳到 switch 后面那一个标签」收成 `break`。
//!
//! 归约/内联之后，共享收尾常紧挨在 switch 后面：`case N: goto L; } L: 收尾`。
//! 归约器按区域包块，L 可能隔着一层裸 Block；先摊平再认下一句。
//! 源码里这就是 case 做完 `break`，落到 switch 后的语句。
//! `goto L` 与 `break` 在 L 是下一句时语义相同；其它地方跳到 L 的
//! goto 不动。循环和内层 switch 里的 goto 也不动——那里的 `break`
//! 会跳出内层，不是这张表。
//!
//! 判据只看「下一句是不是这个落点」，跟 Unity / metadata / 脚本无关。
//! switch 和汇合标签之间若还夹着与 default 前缀相同的赋值，那是表后落入留下的
//! 一份拷贝——default 自己已经做了再跳汇合。删掉拷贝后 `break` 才落得对。

use std::cell::Cell;
use std::collections::HashSet;
use std::sync::Arc;

use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk, SemanticStatementKind,
};

use super::structured_ast::{CatchClause, StructuredStatement};
use super::structured_blocks::StructuredBlocks;
use super::structured_continuation::StructuredContinuation;
use super::structured_equality::StructuredEquality as StructuredEqualityLocal;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{
    IControlFlowRewrite, IStructuredResugaringPass, StructuredResugaringContext,
};

/// C# `SwitchJoinBreakPass : IControlFlowRewrite`。
pub struct SwitchJoinBreakPass;

impl IStructuredResugaringPass for SwitchJoinBreakPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Box::new(Self::rewrite_block(
            &StructuredBlocks::flatten(&body),
            context,
        ))
    }
}

impl IControlFlowRewrite for SwitchJoinBreakPass {}

impl SwitchJoinBreakPass {
    fn rewrite_block(
        block: &StructuredStatement,
        context: &StructuredResugaringContext,
    ) -> StructuredStatement {
        let flattened = StructuredBlocks::flatten(block);
        let statements = Self::drop_default_join_prefix(statements_of(&flattened).to_vec());
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        for index in 0..statements.len() {
            let current = Self::rewrite_nested(&statements[index], context);
            if matches!(current, StructuredStatement::Switch { .. }) {
                let mut selection = current;
                let join =
                    Self::next_join_label(&statements, index as i32, &selection).or_else(|| {
                        Self::duplicated_prefix_join(&statements, index as i32, &selection)
                    });
                if let Some(join) = join {
                    let dropped =
                        Self::drop_arm_join_suffix(&selection, &statements, index as i32, &join);
                    selection = Self::replace_join_gotos(&dropped, &join);
                }

                output.push(Self::fold_tail_slice_arms(
                    &selection,
                    &statements,
                    index as i32,
                ));
                continue;
            }

            output.push(current);
        }

        StructuredStatementFactory::block(output)
    }

    /// `default: 前缀; goto L; } 前缀; L:` 里，表后那份前缀只应由 default
    /// 走到。别的 case `break` 再跑一遍会改错 SSA 拷贝。
    fn drop_default_join_prefix(statements: Vec<StructuredStatement>) -> Vec<StructuredStatement> {
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        let mut index: i32 = 0;
        while (index as usize) < statements.len() {
            output.push(statements[index as usize].clone());
            if matches!(
                statements[index as usize],
                StructuredStatement::Switch { .. }
            ) {
                let mut label_index: i32 = -1;
                if Self::try_default_join_prefix_end(
                    &statements,
                    index,
                    &statements[index as usize],
                    &mut label_index,
                ) {
                    index = label_index - 1;
                }
            }
            index += 1;
        }

        output
    }

    fn try_default_join_prefix_end(
        statements: &[StructuredStatement],
        switch_index: i32,
        selection: &StructuredStatement,
        label_index: &mut i32,
    ) -> bool {
        *label_index = -1;
        let mut between: Vec<StructuredStatement> = Vec::new();
        let mut index = switch_index + 1;
        while (index as usize) < statements.len() {
            let statement = &statements[index as usize];
            if StructuredContinuation::is_invisible(statement) {
                index += 1;
                continue;
            }

            if matches!(statement, StructuredStatement::Label { .. }) {
                *label_index = index;
                break;
            }

            if let StructuredStatement::Goto { target_label, .. } = statement {
                let after = StructuredContinuation::next_visible(statements, index);
                if (after as usize) < statements.len()
                    && let StructuredStatement::Label { name, .. } = &statements[after as usize]
                    && name == target_label
                {
                    *label_index = after;
                    break;
                }

                return false;
            }

            between.push(statement.clone());
            index += 1;
        }

        if *label_index < 0
            || between.is_empty()
            || !matches!(
                statements[*label_index as usize],
                StructuredStatement::Label { .. }
            )
        {
            return false;
        }

        let StructuredStatement::Label {
            name: join_name, ..
        } = &statements[*label_index as usize]
        else {
            return false;
        };
        let default = switch_default_of(selection);
        let default_work = Self::work_before_join(default, join_name);
        !default_work.is_empty()
            && Self::ends_at_join(default, join_name)
            && StructuredEqualityLocal::is_prefix(&between, &default_work)
    }

    fn work_before_join(body: &StructuredStatement, join: &str) -> Vec<StructuredStatement> {
        let flattened = StructuredBlocks::flatten(body);
        let mut work: Vec<StructuredStatement> = Vec::new();
        for statement in statements_of(&flattened).iter() {
            if StructuredContinuation::is_invisible(statement) {
                continue;
            }

            work.push(statement.clone());
        }

        if !work.is_empty()
            && ((matches!(&work[work.len() - 1], StructuredStatement::Goto { target_label, .. } if target_label.as_ref() == join))
                || matches!(&work[work.len() - 1], StructuredStatement::Break { .. }))
        {
            work.pop();
        }

        let goto_at = work.iter().position(|item| {
            matches!(item, StructuredStatement::Goto { target_label, .. } if &**target_label == join)
        });
        if let Some(goto_at) = goto_at {
            work.truncate(goto_at);
        }

        work
    }

    fn ends_at_join(body: &StructuredStatement, join: &str) -> bool {
        let flattened = StructuredBlocks::flatten(body);
        let statements = statements_of(&flattened);
        let mut index = statements.len() as i32 - 1;
        while index >= 0 {
            let statement = &statements[index as usize];
            if StructuredContinuation::is_invisible(statement) {
                index -= 1;
                continue;
            }

            return (matches!(statement, StructuredStatement::Goto { target_label, .. } if &**target_label == join))
                || matches!(statement, StructuredStatement::Break { .. });
        }

        false
    }

    fn has_top_level_goto(body: &StructuredStatement, join: &str) -> bool {
        let flattened = StructuredBlocks::flatten(body);
        statements_of(&flattened).iter().any(|statement| {
            matches!(statement, StructuredStatement::Goto { target_label, .. } if &**target_label == join)
        })
    }

    /// 表后第一枚真标签 L 若正是 switch 里的 `goto` 目标，L 就是汇合。
    /// 前面的 If/赋值是汇合前缀（恢复购买早退、SSA 拷贝），不是「有意跳过」。
    /// IL2CPP/clang 常把空 case 直接接到前缀之后；源码里那就是 `break`。
    /// 只认第一枚标签，避免把更后面的中途入口收成汇合。
    fn duplicated_prefix_join(
        statements: &[StructuredStatement],
        switch_index: i32,
        selection: &StructuredStatement,
    ) -> Option<Arc<str>> {
        let mut between: Vec<StructuredStatement> = Vec::new();
        let mut index = switch_index + 1;
        while (index as usize) < statements.len() {
            let statement = &statements[index as usize];
            if StructuredContinuation::is_invisible(statement) {
                index += 1;
                continue;
            }

            if let StructuredStatement::Label { name, .. } = statement {
                let after = StructuredContinuation::next_visible(statements, index);
                if (after as usize) < statements.len()
                    && matches!(
                        statements[after as usize],
                        StructuredStatement::Label { .. }
                    )
                {
                    index += 1;
                    continue;
                }

                // `break` 落到前缀之后只有顺着前缀直落才到得了 L。前缀以 return / throw 收尾时
                // L 是别处（case 里的循环、独立的中途入口）挂在方法末尾的代码，不是这张表的汇合。
                return if !between.is_empty()
                    && Self::falls_through_to_label(&between)
                    && Self::switch_goes_to(selection, name)
                {
                    Some(name.clone())
                } else {
                    None
                };
            }

            if let StructuredStatement::Goto { target_label, .. } = statement {
                let after = StructuredContinuation::next_visible(statements, index);
                if (after as usize) < statements.len()
                    && let StructuredStatement::Label { name, .. } = &statements[after as usize]
                    && name == target_label
                {
                    return if !between.is_empty() && Self::switch_goes_to(selection, target_label) {
                        Some(target_label.clone())
                    } else {
                        None
                    };
                }

                return None;
            }

            between.push(statement.clone());
            index += 1;
        }

        None
    }

    fn falls_through_to_label(between: &[StructuredStatement]) -> bool {
        between.is_empty() || Self::falls_through(&between[between.len() - 1])
    }

    /// 这条语句执行完是否可能直落到下一句。
    fn falls_through(statement: &StructuredStatement) -> bool {
        match statement {
            StructuredStatement::Semantic { statement, .. }
                if matches!(
                    statement.kind,
                    SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. }
                ) =>
            {
                false
            }
            StructuredStatement::Goto { .. }
            | StructuredStatement::Break { .. }
            | StructuredStatement::Continue { .. } => false,
            StructuredStatement::Block { statements, .. } => {
                statements.is_empty() || Self::falls_through(&statements[statements.len() - 1])
            }
            StructuredStatement::If {
                then,
                otherwise: Some(otherwise),
                ..
            } => Self::falls_through(then) || Self::falls_through(otherwise),
            _ => true,
        }
    }

    fn switch_goes_to(selection: &StructuredStatement, join: &str) -> bool {
        Self::ends_at_join(switch_default_of(selection), join)
            || switch_cases_of(selection)
                .iter()
                .any(|item| Self::ends_at_join(case_body_of(item), join))
            || Self::contains_goto(selection, join)
    }

    fn contains_goto(statement: &StructuredStatement, join: &str) -> bool {
        match statement {
            StructuredStatement::Goto { target_label, .. } => &**target_label == join,
            StructuredStatement::Block { statements, .. } => statements
                .iter()
                .any(|item| Self::contains_goto(item, join)),
            _ => StructuredBlocks::children(statement)
                .iter()
                .any(|child| Self::contains_goto(child, join)),
        }
    }

    fn drop_arm_join_suffix(
        selection: &StructuredStatement,
        statements: &[StructuredStatement],
        switch_index: i32,
        join: &str,
    ) -> StructuredStatement {
        let between = Self::visible_between(statements, switch_index, join);
        if between.is_empty() {
            return selection.clone();
        }

        let cases: Vec<StructuredStatement> = switch_cases_of(selection)
            .iter()
            .map(|item| {
                let body = Self::drop_matching_suffix(case_body_of(item), &between, join);
                make_case(item, body)
            })
            .collect();
        let default = Self::drop_matching_suffix(switch_default_of(selection), &between, join);
        make_switch(selection, cases, default)
    }

    fn visible_between(
        statements: &[StructuredStatement],
        switch_index: i32,
        join: &str,
    ) -> Vec<StructuredStatement> {
        let mut between: Vec<StructuredStatement> = Vec::new();
        let mut index = switch_index + 1;
        while (index as usize) < statements.len() {
            let statement = &statements[index as usize];
            if StructuredContinuation::is_invisible(statement) {
                index += 1;
                continue;
            }

            if let StructuredStatement::Label { name, .. } = statement
                && &**name == join
            {
                break;
            }

            if let StructuredStatement::Goto { target_label, .. } = statement
                && &**target_label == join
            {
                break;
            }

            between.push(statement.clone());
            index += 1;
        }

        between
    }

    fn drop_matching_suffix(
        body: &StructuredStatement,
        between: &[StructuredStatement],
        join: &str,
    ) -> StructuredStatement {
        let flattened = StructuredBlocks::flatten(body);
        let work = Self::work_before_join(&flattened, join);
        let drop = StructuredEqualityLocal::common_suffix_length(&work, between);
        if !Self::has_top_level_goto(&flattened, join) || drop == 0 {
            return body.clone();
        }

        let statements = statements_of(&flattened);
        let mut cut: i32 = -1;
        let mut index: i32 = 0;
        while (index as usize) < statements.len() {
            if let StructuredStatement::Goto { target_label, .. } = &statements[index as usize]
                && &**target_label == join
            {
                cut = index;
                break;
            }
            index += 1;
        }

        if cut < 0 {
            return body.clone();
        }

        let mut before: Vec<StructuredStatement> = Vec::new();
        let mut remaining = drop;
        let mut rev_index = cut - 1;
        while rev_index >= 0 {
            let statement = &statements[rev_index as usize];
            if StructuredContinuation::is_invisible(statement) {
                before.push(statement.clone());
                rev_index -= 1;
                continue;
            }

            if remaining > 0 {
                remaining -= 1;
                rev_index -= 1;
                continue;
            }

            before.push(statement.clone());
            rev_index -= 1;
        }

        before.reverse();
        before.extend(statements[(cut as usize)..].iter().cloned());
        StructuredStatementFactory::block(before)
    }

    /// 离开 switch 后马上执行的那条边。下一句标签总是汇合。
    /// 下一句 `goto L; L:` 是内联留下的跳板——`break` 落到它再进 L，
    /// 和 case 里的 `goto L` 相同；随后清理会把跳板删掉。
    /// 下一句单独一个 `goto L`、后面不是 `L:` 时，只有 default
    /// 也跳 L 才认，以免把某条 case 体当成汇合。
    fn next_join_label(
        statements: &[StructuredStatement],
        index: i32,
        selection: &StructuredStatement,
    ) -> Option<Arc<str>> {
        let next = StructuredContinuation::next_visible(statements, index);
        if next >= statements.len() as i32 {
            return None;
        }

        if let StructuredStatement::Label { name, .. } = &statements[next as usize] {
            return Some(name.clone());
        }

        let StructuredStatement::Goto { target_label, .. } = &statements[next as usize] else {
            return None;
        };

        let after = StructuredContinuation::next_visible(statements, next);
        if (after as usize) < statements.len()
            && let StructuredStatement::Label { name, .. } = &statements[after as usize]
            && name == target_label
        {
            return Some(target_label.clone());
        }

        if Self::ends_with_goto(switch_default_of(selection), target_label) {
            Some(target_label.clone())
        } else {
            None
        }
    }

    fn ends_with_goto(body: &StructuredStatement, label: &str) -> bool {
        let statements = statements_of(body);
        !statements.is_empty()
            && matches!(
                &statements[statements.len() - 1],
                StructuredStatement::Goto { target_label, .. } if target_label.as_ref() == label
            )
    }

    fn replace_join_gotos(selection: &StructuredStatement, join: &str) -> StructuredStatement {
        let cases: Vec<StructuredStatement> = switch_cases_of(selection)
            .iter()
            .map(|item| {
                make_case(
                    item,
                    Self::replace_goto_with_break(case_body_of(item), join),
                )
            })
            .collect();
        let default = Self::replace_goto_with_break(switch_default_of(selection), join);
        make_switch(selection, cases, default)
    }

    fn replace_goto_with_break(block: &StructuredStatement, join: &str) -> StructuredStatement {
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements_of(block).len());
        for statement in statements_of(block).iter() {
            output.push(Self::replace_goto_with_break_nested(statement, join));
        }

        StructuredStatementFactory::block(output)
    }

    fn replace_goto_with_break_nested(
        statement: &StructuredStatement,
        join: &str,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Goto {
                target_label,
                evidence,
            } if &**target_label == join => StructuredStatement::Break {
                evidence: evidence.clone(),
            },
            StructuredStatement::Block { .. } => Self::replace_goto_with_break(statement, join),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::replace_goto_with_break(then, join)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::replace_goto_with_break(otherwise, join))),
                evidence: evidence.clone(),
            },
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
            } => StructuredStatement::Try {
                body: Box::new(Self::replace_goto_with_break(body, join)),
                handler: if *is_finally {
                    handler.clone()
                } else {
                    Box::new(Self::replace_goto_with_break(handler, join))
                },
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
                            .map(|clause| CatchClause {
                                body: Box::new(Self::replace_goto_with_break(&clause.body, join)),
                                evidence: clause.evidence.clone(),
                                exception: clause.exception.clone(),
                                catch_type: clause.catch_type.clone(),
                                filter: clause.filter.clone(),
                            })
                            .collect::<Vec<_>>(),
                    )
                },
                // C# 禁止在 finally 内 break 跳出外层 switch，因此不改写 guarded.Finally。
                finally: finally.clone(),
                is_fault: *is_fault,
            },
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                evidence,
                is_lock,
            } => StructuredStatement::Using {
                resource: resource.clone(),
                initializer: initializer.clone(),
                body: Box::new(Self::replace_goto_with_break(body, join)),
                evidence: evidence.clone(),
                is_lock: *is_lock,
            },
            _ => statement.clone(),
        }
    }

    /// jump table 槽落到共享收尾中段时，clang 常把那一段收尾抄进 case。
    /// 整臂没有跳到表外的 goto，体又是收尾的切片（或互反 if、带
    /// `return` 的收尾拷贝），源码就是空 case + `break`。
    /// 单条赋值不算切片，避免把碰巧同形的真实 case 体收掉。
    fn fold_tail_slice_arms(
        selection: &StructuredStatement,
        statements: &[StructuredStatement],
        switch_index: i32,
    ) -> StructuredStatement {
        let mut tail: Vec<StructuredStatement> = Vec::new();
        let mut tail_labels: HashSet<Arc<str>> = HashSet::new();
        let mut index = switch_index + 1;
        while (index as usize) < statements.len() {
            if let StructuredStatement::Label { name, .. } = &statements[index as usize] {
                tail_labels.insert(name.clone());
            }

            if !StructuredContinuation::is_invisible(&statements[index as usize]) {
                tail.push(statements[index as usize].clone());
            }
            index += 1;
        }

        if tail.is_empty() {
            return selection.clone();
        }

        let cases: Vec<StructuredStatement> = switch_cases_of(selection)
            .iter()
            .map(|item| {
                make_case(
                    item,
                    Self::fold_if_tail_slice(case_body_of(item), &tail, &tail_labels),
                )
            })
            .collect();
        let default = Self::fold_if_tail_slice(switch_default_of(selection), &tail, &tail_labels);
        make_switch(selection, cases, default)
    }

    fn fold_if_tail_slice(
        body: &StructuredStatement,
        tail: &[StructuredStatement],
        tail_labels: &HashSet<Arc<str>>,
    ) -> StructuredStatement {
        if Self::has_foreign_goto(body, tail_labels) {
            return body.clone();
        }

        let mut work = Self::work_without_trailing_tail_gotos(body, tail_labels);
        let mut peeled = false;
        while !work.is_empty() {
            if let Some(prefix) = Self::try_inverted_if_goto_slice(
                &StructuredStatementFactory::block(work.clone()),
                tail,
                tail_labels,
            ) {
                peeled = true;
                work = if prefix.is_empty()
                    || StructuredEqualityLocal::contains_slice(&prefix, tail)
                {
                    Vec::new()
                } else {
                    prefix
                };
                continue;
            }

            if let Some(remaining) = Self::try_drop_tail_diamond_if(&work, tail, tail_labels) {
                peeled = true;
                work = remaining;
                continue;
            }

            if let Some(remaining) = Self::try_inverted_if_terminal_slice(&work, tail) {
                peeled = true;
                work = remaining;
                continue;
            }

            if let Some(remaining) = Self::try_full_tail_copy_if(&work, tail) {
                peeled = true;
                work = remaining;
                continue;
            }

            if let Some(remaining) = Self::try_peel_tail_suffix(&work, tail) {
                peeled = true;
                work = remaining;
                continue;
            }

            if Self::is_tail_slice(&work, tail)
                || (peeled
                    && work.len() == 1
                    && StructuredEqualityLocal::contains_slice(&work, tail))
            {
                return StructuredStatementFactory::block([StructuredStatement::Break {
                    evidence: body.evidence().clone(),
                }]);
            }

            break;
        }

        if work.is_empty() {
            return if peeled {
                StructuredStatementFactory::block([StructuredStatement::Break {
                    evidence: body.evidence().clone(),
                }])
            } else {
                body.clone()
            };
        }

        if peeled {
            work.push(StructuredStatement::Break {
                evidence: body.evidence().clone(),
            });
            return StructuredStatementFactory::block(work);
        }

        body.clone()
    }

    /// 两条以上、一条 `If`、或一条调用/表达式：都够当「从收尾抄来的切片」。
    /// 单条赋值不算——SSA 拷贝太容易碰巧同形。
    fn is_tail_slice(work: &[StructuredStatement], tail: &[StructuredStatement]) -> bool {
        !work.is_empty()
            && (work.len() >= 2
                || matches!(work[0], StructuredStatement::If { .. })
                || matches!(
                    &work[0],
                    StructuredStatement::Semantic { statement, .. }
                        if matches!(statement.kind, SemanticStatementKind::Expression { .. })
                ))
            && StructuredEqualityLocal::contains_slice(work, tail)
    }

    /// `if (c) { 收尾切片; goto L }` 是 jump table 把一段收尾抄进 case、
    /// 再跳回切片之后的汇合。源码就是 `break` 进整段收尾。
    fn try_drop_tail_diamond_if(
        work: &[StructuredStatement],
        tail: &[StructuredStatement],
        tail_labels: &HashSet<Arc<str>>,
    ) -> Option<Vec<StructuredStatement>> {
        if work.is_empty() {
            return None;
        }

        // 仅当该 if 位于 work 末尾（没有后续会被 `goto join` 绕过的语句）且条件无副作用/不抛异常时才可安全删去。
        let index = work.len() - 1;
        let StructuredStatement::If {
            condition,
            then,
            otherwise: None,
            ..
        } = &work[index]
        else {
            return None;
        };
        if !Self::is_pure_and_non_throwing(condition) {
            return None;
        }
        let join = Self::trailing_goto_target(then)?;
        if !tail_labels.contains(&*join) {
            return None;
        }

        let then_work = Self::work_without_trailing_tail_gotos(then, tail_labels);
        if then_work.is_empty()
            || (then_work.len() < 2 && !matches!(then_work[0], StructuredStatement::If { .. }))
            || !StructuredEqualityLocal::contains_slice(&then_work, tail)
        {
            return None;
        }

        Some(work[..index].to_vec())
    }

    fn is_pure_and_non_throwing(expression: &Arc<SemanticExpression>) -> bool {
        SemanticExpressionWalk::all(Some(expression))
            .iter()
            .all(|node| match &node.kind {
                SemanticExpressionKind::Constant { .. }
                | SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. } => true,
                SemanticExpressionKind::Binary { operator, .. } => {
                    !matches!(operator.as_ref(), "/" | "%" | "/u" | "%u" | "sdiv" | "udiv")
                }
                SemanticExpressionKind::Unary { operator, .. } => !matches!(
                    operator.as_ref(),
                    "++" | "--"
                        | "post++"
                        | "post--"
                        | "pre_inc"
                        | "post_inc"
                        | "pre_dec"
                        | "post_dec"
                        | "cast"
                        | "unbox"
                        | "box"
                ),
                SemanticExpressionKind::Field {
                    is_static: false,
                    receiver: Some(receiver),
                    ..
                } => {
                    matches!(
                        &receiver.kind,
                        SemanticExpressionKind::Parameter { index: -1, .. }
                    ) || matches!(
                        receiver.ty,
                        khymics_core::ir::TypeConstraint::ManagedValue { .. }
                    )
                }
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                    matches!(name.as_ref(), "ssa.select" | "cselect" | "Default")
                }
                _ => false,
            })
    }

    fn trailing_goto_target(block: &StructuredStatement) -> Option<Arc<str>> {
        let flattened = StructuredBlocks::flatten(block);
        let mut visible: Vec<StructuredStatement> = Vec::new();
        for statement in statements_of(&flattened).iter() {
            if StructuredContinuation::is_invisible(statement) {
                continue;
            }

            visible.push(statement.clone());
        }

        if !visible.is_empty()
            && let StructuredStatement::Goto { target_label, .. } = &visible[visible.len() - 1]
        {
            Some(target_label.clone())
        } else {
            None
        }
    }

    fn has_foreign_goto(body: &StructuredStatement, tail_labels: &HashSet<Arc<str>>) -> bool {
        let foreign = Cell::new(false);
        Self::walk_gotos(body, &|jump| {
            let StructuredStatement::Goto { target_label, .. } = jump else {
                return;
            };
            if !tail_labels.contains(&**target_label) {
                foreign.set(true);
            }
        });
        foreign.get()
    }

    /// `if (c) { 收尾切片; return } 另一臂` 对表后
    /// `if (!c) { 另一臂 } 收尾切片; return`。
    /// 编译器把极性翻过来抄进 case；源码是 `break` 进整段收尾。
    fn try_inverted_if_terminal_slice(
        work: &[StructuredStatement],
        tail: &[StructuredStatement],
    ) -> Option<Vec<StructuredStatement>> {
        for (index, statement) in work.iter().enumerate() {
            let StructuredStatement::If {
                condition,
                then,
                otherwise: None,
                ..
            } = statement
            else {
                continue;
            };

            let then_work = Self::work_without_trailing_tail_gotos(then, &HashSet::new());
            if !Self::is_tail_slice(&then_work, tail) {
                continue;
            }

            let after_block = StructuredStatementFactory::block(work[(index + 1)..].to_vec());
            let after = Self::work_without_trailing_tail_gotos(&after_block, &HashSet::new());
            if !Self::has_inverted_if_followed_by(condition, &after, &then_work, tail) {
                continue;
            }

            return Some(work[..index].to_vec());
        }

        None
    }

    /// `if (c) { 整段收尾 }` 且 if 之后再没有可见语句：两条极性都落到
    /// 同一份收尾（then 抄一遍，!c 落到表后）。源码就是 `break`。
    /// then 必须是整段表后，不能只是后缀——否则 c 为真时会多跑前缀。
    fn try_full_tail_copy_if(
        work: &[StructuredStatement],
        tail: &[StructuredStatement],
    ) -> Option<Vec<StructuredStatement>> {
        let visible_tail = Self::visible_statements(tail);
        for (index, statement) in work.iter().enumerate() {
            let StructuredStatement::If {
                then,
                otherwise: None,
                ..
            } = statement
            else {
                continue;
            };

            let after_block = StructuredStatementFactory::block(work[(index + 1)..].to_vec());
            let after = Self::work_without_trailing_tail_gotos(&after_block, &HashSet::new());
            if !after.is_empty() {
                continue;
            }

            let then_work = Self::work_without_trailing_tail_gotos(then, &HashSet::new());
            if then_work.len() != visible_tail.len()
                || !Self::is_tail_slice(&then_work, tail)
                || !StructuredEqualityLocal::is_suffix(&then_work, &visible_tail)
            {
                continue;
            }

            return Some(work[..index].to_vec());
        }

        None
    }

    fn has_inverted_if_followed_by(
        condition: &Arc<SemanticExpression>,
        inverted_then: &[StructuredStatement],
        following: &[StructuredStatement],
        tail: &[StructuredStatement],
    ) -> bool {
        if Self::find_inverted_if_followed_by(
            condition,
            inverted_then,
            following,
            &Self::visible_statements(tail),
        ) {
            return true;
        }

        for statement in tail {
            if let StructuredStatement::If {
                then, otherwise, ..
            } = statement
                && (Self::has_inverted_if_followed_by(
                    condition,
                    inverted_then,
                    following,
                    statements_of(then),
                ) || (otherwise.is_some()
                    && Self::has_inverted_if_followed_by(
                        condition,
                        inverted_then,
                        following,
                        statements_of(otherwise.as_ref().expect("checked above")),
                    )))
            {
                return true;
            }

            if matches!(statement, StructuredStatement::Block { .. })
                && Self::has_inverted_if_followed_by(
                    condition,
                    inverted_then,
                    following,
                    statements_of(statement),
                )
            {
                return true;
            }
        }

        false
    }

    fn find_inverted_if_followed_by(
        condition: &Arc<SemanticExpression>,
        inverted_then: &[StructuredStatement],
        following: &[StructuredStatement],
        visible: &[StructuredStatement],
    ) -> bool {
        for (index, statement) in visible.iter().enumerate() {
            let StructuredStatement::If {
                condition: inverted_condition,
                then,
                otherwise: None,
                ..
            } = statement
            else {
                continue;
            };
            if !StructuredEqualityLocal::same_inverted(condition, inverted_condition) {
                continue;
            }

            let then_work = Self::work_without_trailing_tail_gotos(then, &HashSet::new());
            if !Self::inverted_then_matches(inverted_then, &then_work) {
                continue;
            }

            let rest = &visible[(index + 1)..];
            if following.is_empty()
                || (StructuredEqualityLocal::is_prefix(following, rest)
                    && (following.len() == rest.len() || Self::always_transfers_last(following)))
            {
                return true;
            }
        }

        false
    }

    fn inverted_then_matches(copied: &[StructuredStatement], then: &[StructuredStatement]) -> bool {
        if copied.is_empty() {
            return true;
        }

        if copied.len() == then.len() && StructuredEqualityLocal::is_prefix(copied, then) {
            return true;
        }

        copied.len() >= 2 && StructuredEqualityLocal::contains_slice(copied, then)
    }

    fn always_transfers_last(statements: &[StructuredStatement]) -> bool {
        !statements.is_empty()
            && (matches!(
                statements[statements.len() - 1],
                StructuredStatement::Goto { .. }
                    | StructuredStatement::Break { .. }
                    | StructuredStatement::Continue { .. }
            ) || matches!(
                &statements[statements.len() - 1],
                StructuredStatement::Semantic { statement, .. }
                    if matches!(
                        statement.kind,
                        SemanticStatementKind::Return { .. }
                            | SemanticStatementKind::Throw { .. }
                    )
            ))
    }

    fn visible_statements(statements: &[StructuredStatement]) -> Vec<StructuredStatement> {
        let mut visible: Vec<StructuredStatement> = Vec::new();
        for statement in statements {
            if matches!(statement, StructuredStatement::Label { .. })
                || StructuredContinuation::is_invisible(statement)
            {
                continue;
            }

            visible.push(statement.clone());
        }

        visible
    }

    /// 最长的真后缀是表后切片：前面是 case 独有工作，后面是抄来的收尾（常带
    /// `return`）。源码是独有工作 + `break`，收尾只留一份在表后。
    fn try_peel_tail_suffix(
        work: &[StructuredStatement],
        tail: &[StructuredStatement],
    ) -> Option<Vec<StructuredStatement>> {
        for start in 1..work.len() {
            let suffix = &work[start..];
            if !Self::is_tail_slice(suffix, tail) {
                continue;
            }

            return Some(work[..start].to_vec());
        }

        None
    }

    fn walk_gotos(statement: &StructuredStatement, visit: &dyn Fn(&StructuredStatement)) {
        match statement {
            StructuredStatement::Goto { .. } => visit(statement),
            StructuredStatement::Block { statements, .. } => {
                for child in statements.iter() {
                    Self::walk_gotos(child, visit);
                }
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::walk_gotos(then, visit);
                if let Some(otherwise) = otherwise {
                    Self::walk_gotos(otherwise, visit);
                }
            }
            StructuredStatement::Try { body, handler, .. } => {
                Self::walk_gotos(body, visit);
                Self::walk_gotos(handler, visit);
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. } => {
                Self::walk_gotos(body, visit);
            }
            StructuredStatement::Switch { cases, default, .. } => {
                for item in cases.iter() {
                    Self::walk_gotos(case_body_of(item), visit);
                }

                Self::walk_gotos(default, visit);
            }
            _ => {}
        }
    }

    fn work_without_trailing_tail_gotos(
        body: &StructuredStatement,
        tail_labels: &HashSet<Arc<str>>,
    ) -> Vec<StructuredStatement> {
        let flattened = StructuredBlocks::flatten(body);
        let mut work: Vec<StructuredStatement> = Vec::new();
        for statement in statements_of(&flattened).iter() {
            if StructuredContinuation::is_invisible(statement)
                || matches!(statement, StructuredStatement::Label { .. })
            {
                continue;
            }

            work.push(statement.clone());
        }

        while !work.is_empty()
            && (matches!(work[work.len() - 1], StructuredStatement::Break { .. })
                || matches!(
                    &work[work.len() - 1],
                    StructuredStatement::Goto { target_label, .. }
                        if tail_labels.contains(&**target_label)
                ))
        {
            work.pop();
        }

        work
    }

    fn try_inverted_if_goto_slice(
        body: &StructuredStatement,
        tail: &[StructuredStatement],
        tail_labels: &HashSet<Arc<str>>,
    ) -> Option<Vec<StructuredStatement>> {
        let flattened = StructuredBlocks::flatten(body);
        let mut visible: Vec<StructuredStatement> = Vec::new();
        for statement in statements_of(&flattened).iter() {
            if StructuredContinuation::is_invisible(statement)
                || matches!(statement, StructuredStatement::Label { .. })
            {
                continue;
            }

            visible.push(statement.clone());
        }

        for (index, statement) in visible.iter().enumerate() {
            let StructuredStatement::If {
                condition,
                then,
                otherwise: None,
                ..
            } = statement
            else {
                continue;
            };
            let Some(join) = Self::sole_goto_target(then) else {
                continue;
            };
            if !tail_labels.contains(&*join) {
                continue;
            }

            let suffix = &visible[(index + 1)..];
            if suffix.is_empty() && visible.len() == 1 {
                continue;
            }

            // 前缀不必出现在表后 if 正前方：那是 case 自己的活，或更早一段收尾拷贝。
            // 只认互反 if + 后缀；前缀留给调用方决定是切片还是独有工作。
            if Self::has_inverted_if(&[], condition, suffix, tail) {
                return Some(visible[..index].to_vec());
            }
        }

        None
    }

    fn sole_goto_target(block: &StructuredStatement) -> Option<Arc<str>> {
        let flattened = StructuredBlocks::flatten(block);
        let mut jump: Option<Arc<str>> = None;
        for statement in statements_of(&flattened).iter() {
            if StructuredContinuation::is_invisible(statement) {
                continue;
            }

            if let StructuredStatement::Goto { target_label, .. } = statement
                && jump.is_none()
            {
                jump = Some(target_label.clone());
                continue;
            }

            return None;
        }

        jump
    }

    fn has_inverted_if(
        prefix: &[StructuredStatement],
        condition: &Arc<SemanticExpression>,
        suffix: &[StructuredStatement],
        tail: &[StructuredStatement],
    ) -> bool {
        let mut visible: Vec<StructuredStatement> = Vec::new();
        for statement in tail {
            if matches!(statement, StructuredStatement::Label { .. })
                || StructuredContinuation::is_invisible(statement)
            {
                continue;
            }

            visible.push(statement.clone());
        }

        if Self::find_inverted_if(prefix, condition, suffix, &visible) {
            return true;
        }

        for statement in tail {
            if let StructuredStatement::If {
                then, otherwise, ..
            } = statement
                && (Self::has_inverted_if(prefix, condition, suffix, statements_of(then))
                    || (otherwise.is_some()
                        && Self::has_inverted_if(
                            prefix,
                            condition,
                            suffix,
                            statements_of(otherwise.as_ref().expect("checked above")),
                        )))
            {
                return true;
            }

            if matches!(statement, StructuredStatement::Block { .. })
                && Self::has_inverted_if(prefix, condition, suffix, statements_of(statement))
            {
                return true;
            }
        }

        false
    }

    fn find_inverted_if(
        prefix: &[StructuredStatement],
        condition: &Arc<SemanticExpression>,
        suffix: &[StructuredStatement],
        visible: &[StructuredStatement],
    ) -> bool {
        let mut start: usize = 0;
        while start + prefix.len() < visible.len() {
            let mut matched = true;
            for index in 0..prefix.len() {
                if !StructuredEqualityLocal::same_statement(&prefix[index], &visible[start + index])
                {
                    matched = false;
                    break;
                }
            }

            if !matched {
                start += 1;
                continue;
            }

            let StructuredStatement::If {
                condition: inverted_condition,
                then,
                otherwise: None,
                ..
            } = &visible[start + prefix.len()]
            else {
                start += 1;
                continue;
            };
            if !StructuredEqualityLocal::same_inverted(condition, inverted_condition) {
                start += 1;
                continue;
            }

            let then_work = Self::work_without_trailing_tail_gotos(then, &HashSet::new());
            if suffix.len() == then_work.len()
                && (suffix.is_empty() || StructuredEqualityLocal::is_prefix(suffix, &then_work))
            {
                return true;
            }
            start += 1;
        }

        false
    }

    fn rewrite_nested(
        statement: &StructuredStatement,
        context: &StructuredResugaringContext,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => Self::rewrite_block(statement, context),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::rewrite_block(then, context)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::rewrite_block(otherwise, context))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::rewrite_block(body, context)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::rewrite_block(body, context)),
                condition: condition.clone(),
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
                initializer: initializer.clone(),
                condition: condition.clone(),
                iterator: iterator.clone(),
                body: Box::new(Self::rewrite_block(body, context)),
                evidence: evidence.clone(),
                extra_initializers: extra_initializers.clone(),
                extra_iterators: extra_iterators.clone(),
            },
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => StructuredStatement::Switch {
                selector: selector.clone(),
                cases: Arc::from(
                    cases
                        .iter()
                        .map(|item| {
                            make_case(item, Self::rewrite_block(case_body_of(item), context))
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(Self::rewrite_block(default, context)),
                evidence: evidence.clone(),
            },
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
            } => StructuredStatement::Try {
                body: Box::new(Self::rewrite_block(body, context)),
                handler: Box::new(Self::rewrite_block(handler, context)),
                evidence: evidence.clone(),
                exception: exception.clone(),
                catch_type: catch_type.clone(),
                is_finally: *is_finally,
                catches: catches.clone(),
                finally: finally.clone(),
                is_fault: *is_fault,
            },
            _ => statement.clone(),
        }
    }
}

/// 块内语句切片（C# `Block.Statements`）；非 Block 按空片处理，本趟调用点恒为块。
fn statements_of(statement: &StructuredStatement) -> &[StructuredStatement] {
    match statement {
        StructuredStatement::Block { statements, .. } => statements,
        _ => &[],
    }
}

fn switch_cases_of(statement: &StructuredStatement) -> &[StructuredStatement] {
    match statement {
        StructuredStatement::Switch { cases, .. } => cases,
        _ => unreachable!("调用点恒为 Switch 变体"),
    }
}

fn switch_default_of(statement: &StructuredStatement) -> &StructuredStatement {
    match statement {
        StructuredStatement::Switch { default, .. } => default,
        _ => unreachable!("调用点恒为 Switch 变体"),
    }
}

fn case_body_of(case: &StructuredStatement) -> &StructuredStatement {
    match case {
        StructuredStatement::SwitchCase { body, .. } => body,
        _ => unreachable!("Switch.cases 恒为 SwitchCase 变体"),
    }
}

fn make_case(original: &StructuredStatement, body: StructuredStatement) -> StructuredStatement {
    match original {
        StructuredStatement::SwitchCase {
            matches,
            evidence,
            includes_default,
            ..
        } => StructuredStatement::SwitchCase {
            matches: matches.clone(),
            body: Box::new(body),
            evidence: evidence.clone(),
            includes_default: *includes_default,
        },
        other => other.clone(),
    }
}

fn make_switch(
    original: &StructuredStatement,
    cases: Vec<StructuredStatement>,
    default: StructuredStatement,
) -> StructuredStatement {
    match original {
        StructuredStatement::Switch {
            selector, evidence, ..
        } => StructuredStatement::Switch {
            selector: selector.clone(),
            cases: Arc::from(cases),
            default: Box::new(default),
            evidence: evidence.clone(),
        },
        other => other.clone(),
    }
}
