//! Port of `Khymics.Decompiler/Structuring/TryFinallyPass.cs` (1951 lines):
//! il2cpp 的 `try { B } finally { F }` 落到 C++ 里是 catch-all + 再抛：
//! `try { B } catch (Exception e) { F; throw e; }`，正常路上每个离开 try 的出口
//! （落出 try 体、try 里的 return / break / continue / 跳出去的 goto，即 IL 的 leave）
//! 各带一份 F。那份 F 可能在 try 后面紧跟着，也可能在 try 体里出口之前——clang 把 F
//! 抄到各出口，LSDA 还把正常路上那份 F 的调用登记给同一个 catch（2022.3 的 leave
//! 目标写法、2021+ 的 FinallyHelper 都会这样）。每个正常出口都找到一份 F 时就是源码
//! 的 finally：拿掉这些副本。异常路那一份也有时被 clang 复制成不同的 SSA 版本，
//! 比较时忽略局部编号。有出口找不到 F 的（F 在别处、不是 finally）保持 catch 写法。
//! 形状来自 il2cpp 的 IL2CPP_LEAVE / RETHROW_IF_UNHANDLED 宏与 FinallyHelper，
//! 2020–6000 一致。
//!
//! C# 类声明为 `IStructuredResugaringPass`（非 `IControlFlowRewrite`），故只实现
//! `rewrite`，无流等价标记面。

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock};

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk as CoreWalk,
    SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};

use crate::semantics::semantic_constants::SemanticConstants;
use crate::semantics::semantic_variable_writes::SemanticVariableWrites;

use super::structured_ast::{CatchClause, StructuredStatement};
use super::structured_blocks::StructuredBlocks;
use super::structured_continuation::StructuredContinuation;
use super::structured_dump::StructuredDump;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_liveness::StructuredLiveness;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `TryFinallyPass`。
pub struct TryFinallyPass {
    pub(crate) unwinding: Option<Unwinding>,
    /// 整份方法体里每个局部的全部赋值：判两份 F 里编号不同的局部是不是同一颗值（见 `distinct_values`）。
    pub(crate) definitions: Option<HashMap<i32, Vec<Arc<SemanticExpression>>>>,
    /// 整份方法体里各局部出现的次数（判断返回值临时变量是不是只为这次 return 而设）。
    pub(crate) uses: Option<IndexMap<i32, i32>>,
    pub(crate) method_name: Option<String>,
}

impl Default for TryFinallyPass {
    fn default() -> Self {
        Self {
            unwinding: None,
            definitions: None,
            uses: None,
            method_name: None,
        }
    }
}

impl TryFinallyPass {
    pub fn new() -> Self {
        Self::default()
    }

    /// IL2CPP_TRACE_FINALLY=1：catch-all + 再抛像 finally、却没收成的 try 卡在哪一步（[finally-miss]）。
    fn trace_misses() -> bool {
        static TRACE: OnceLock<bool> = OnceLock::new();
        *TRACE.get_or_init(|| crate::cached_env!("IL2CPP_TRACE_FINALLY") == Some("1"))
    }
}

impl IStructuredResugaringPass for TryFinallyPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let mut current = *body;
        // 外层先成了 finally，内层处理器里重抛前那句清零才看得出是死写（见 DeadOnUnwind）：到不动点为止（封顶防意外）。
        for _round in 0..3 {
            let mut definitions: HashMap<i32, Vec<Arc<SemanticExpression>>> = HashMap::new();
            for statement in semantics(&current) {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    definitions.entry(*id).or_default().push(value.clone());
                }
            }
            let run = TryFinallyPass {
                uses: Some(StructuredExpressionWalk::count_locals(&current)),
                definitions: Some(definitions),
                unwinding: Some(Unwinding::of(&current)),
                method_name: if Self::trace_misses() {
                    Some(format!("{}", context.semantic.method))
                } else {
                    None
                },
            };
            let next = run.rewrite_block(&current);
            if StructuredDump::key(&next) == StructuredDump::key(&current) {
                return Box::new(next);
            }

            current = next;
        }

        Box::new(current)
    }
}

/// 重抛之后哪些局部再也读不到：方法里每个处理器都以抛出收尾（catch-all 再抛）或是 finally——没有接住了就往下走的 catch，
/// 异常一路展开到方法外面，路上只跑这些处理器。除了正在认的这一个，别的处理器都没提到、也没被 lambda 捕获的局部，
/// 重抛前那次写就没人读。
pub(crate) struct Unwinding {
    handlers: HashMap<i32, i32>,
    captured: HashSet<i32>,
    swallows: bool,
}

impl Unwinding {
    pub(crate) fn of(body: &StructuredStatement) -> Self {
        let mut result = Unwinding {
            handlers: HashMap::new(),
            captured: HashSet::new(),
            swallows: false,
        };
        result.visit(body);
        for lambda in StructuredExpressionWalk::all(body) {
            if matches!(lambda.kind, SemanticExpressionKind::Lambda { .. }) {
                for captured in CoreWalk::all(Some(&lambda)) {
                    if let SemanticExpressionKind::Local { id, .. } = &captured.kind {
                        result.captured.insert(*id);
                    }
                }
            }
        }

        result
    }

    /// `<paramref name="local"/>` 只在正在认的那个处理器里出现、重抛之后读不到。
    pub(crate) fn dead(&self, local: i32) -> bool {
        !self.swallows
            && !self.captured.contains(&local)
            && self.handlers.get(&local).copied().unwrap_or(0) <= 1
    }

    fn visit(&mut self, statement: &StructuredStatement) {
        if let StructuredStatement::Try { .. } = statement {
            let StructuredStatement::Try {
                handler,
                exception,
                is_finally,
                catches,
                ..
            } = statement
            else {
                unreachable!("matched Try above")
            };
            if !catches.is_empty() {
                for clause in catches.iter() {
                    let settled_clause: Vec<StructuredStatement> =
                        match clause.exception.as_ref().and_then(|e| local_id(e)) {
                            Some(clause_ex_id) => {
                                settled_rethrow(&block_statements(&clause.body), clause_ex_id)
                            }
                            None => block_statements(&clause.body),
                        };
                    if handler_may_complete_without_throwing(&settled_clause) {
                        self.swallows = true;
                    }

                    let settled_block = StructuredStatementFactory::block(settled_clause);
                    let mut seen: HashSet<i32> = HashSet::new();
                    for local in StructuredExpressionWalk::all(&settled_block) {
                        if let SemanticExpressionKind::Local { id, .. } = &local.kind
                            && seen.insert(*id)
                        {
                            *self.handlers.entry(*id).or_insert(0) += 1;
                        }
                    }
                }
            } else {
                let settled: Vec<StructuredStatement> = match exception
                    .as_ref()
                    .and_then(|e| local_id(e))
                {
                    Some(exception_id) => settled_rethrow(&block_statements(handler), exception_id),
                    None => block_statements(handler),
                };
                if !is_finally && handler_may_complete_without_throwing(&settled) {
                    self.swallows = true;
                }

                let settled_block = StructuredStatementFactory::block(settled);
                let mut seen: HashSet<i32> = HashSet::new();
                for local in StructuredExpressionWalk::all(&settled_block) {
                    if let SemanticExpressionKind::Local { id, .. } = &local.kind
                        && seen.insert(*id)
                    {
                        *self.handlers.entry(*id).or_insert(0) += 1;
                    }
                }
            }
        }

        if let StructuredStatement::Block { statements, .. } = statement {
            for item in statements.iter() {
                self.visit(item);
            }

            return;
        }

        for child in StructuredBlocks::children(statement) {
            self.visit(&child);
        }
    }
}

fn handler_may_complete_without_throwing(statements: &[StructuredStatement]) -> bool {
    let last = statements
        .iter()
        .rev()
        .find(|item| !StructuredContinuation::is_invisible(item));
    let is_throw = matches!(
        last,
        Some(StructuredStatement::Semantic { statement, .. })
            if matches!(statement.kind, SemanticStatementKind::Throw { .. })
    );
    if !is_throw {
        return true;
    }

    // 即使末句是 throw，handler 内部若有提早 return / break / continue / 跳出 handler 的 goto，也会吞掉异常并读到局部值。
    let handler_block = StructuredStatementFactory::block(statements.iter().cloned());
    let inner_labels = labels(&handler_block);
    let mut may_exit = false;
    for stmt in statements {
        scan_may_exit(stmt, 0, 0, &inner_labels, &mut may_exit);
    }

    may_exit
}

fn scan_may_exit(
    node: &StructuredStatement,
    loops: i32,
    switches: i32,
    inner_labels: &HashSet<String>,
    may_exit: &mut bool,
) {
    if *may_exit {
        return;
    }

    match node {
        StructuredStatement::Semantic { statement, .. }
            if matches!(statement.kind, SemanticStatementKind::Return { .. }) =>
        {
            *may_exit = true;
        }
        StructuredStatement::Break { .. } if loops == 0 && switches == 0 => {
            *may_exit = true;
        }
        StructuredStatement::Continue { .. } if loops == 0 => {
            *may_exit = true;
        }
        StructuredStatement::Goto { target_label, .. }
            if !inner_labels.contains(target_label.as_ref()) =>
        {
            *may_exit = true;
        }
        StructuredStatement::Block { statements, .. } => {
            for child in statements.iter() {
                scan_may_exit(child, loops, switches, inner_labels, may_exit);
            }
        }
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            scan_may_exit(then, loops, switches, inner_labels, may_exit);
            if let Some(otherwise) = otherwise {
                scan_may_exit(otherwise, loops, switches, inner_labels, may_exit);
            }
        }
        StructuredStatement::While { body, .. } | StructuredStatement::DoWhile { body, .. } => {
            scan_may_exit(body, loops + 1, switches, inner_labels, may_exit);
        }
        StructuredStatement::For { body, .. } | StructuredStatement::ForEach { body, .. } => {
            scan_may_exit(body, loops + 1, switches, inner_labels, may_exit);
        }
        StructuredStatement::Using { body, .. } => {
            scan_may_exit(body, loops, switches, inner_labels, may_exit);
        }
        StructuredStatement::Switch { cases, default, .. } => {
            for item in cases.iter() {
                if let StructuredStatement::SwitchCase { body, .. } = item {
                    scan_may_exit(body, loops, switches + 1, inner_labels, may_exit);
                }
            }

            scan_may_exit(default, loops, switches + 1, inner_labels, may_exit);
        }
        StructuredStatement::Try { .. } => {
            let StructuredStatement::Try {
                body,
                handler,
                catches,
                finally,
                ..
            } = node
            else {
                unreachable!("matched Try above")
            };
            scan_may_exit(body, loops, switches, inner_labels, may_exit);
            scan_may_exit(handler, loops, switches, inner_labels, may_exit);
            if !catches.is_empty() {
                for c in catches.iter() {
                    scan_may_exit(&c.body, loops, switches, inner_labels, may_exit);
                }
            }

            if let Some(fin) = finally {
                scan_may_exit(fin, loops, switches, inner_labels, may_exit);
            }
        }
        _ => {}
    }
}

impl TryFinallyPass {
    fn rewrite_block(&self, block: &StructuredStatement) -> StructuredStatement {
        let distributed = self.distribute_shared_copies(block_statements(block));
        let mut statements: Vec<StructuredStatement> =
            distributed.iter().map(|s| self.rewrite_nested(s)).collect();
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        let mut index: i32 = 0;
        while (index as usize) < statements.len() {
            let idx = index as usize;
            let current = statements[idx].clone();
            let is_try = matches!(current, StructuredStatement::Try { .. });
            let finally_body = if is_try {
                self.try_finally_body(&current)
            } else {
                None
            };
            if let Some(finally_body) = finally_body {
                let StructuredStatement::Try {
                    body: guarded_body, ..
                } = &current
                else {
                    unreachable!("matched Try above")
                };
                // finally 体为空（Dispose 是空方法被内联掉了）：catch-all + 再抛什么都不做，整个 try 拆掉。
                if block_statements(&finally_body)
                    .iter()
                    .all(|item| StructuredContinuation::is_invisible(item))
                {
                    output.extend(block_statements(guarded_body));
                    index += 1;
                    continue;
                }

                if let Some(consumed) = self.try_as_finally_flexible(
                    &current,
                    &finally_body,
                    &statements,
                    index,
                    &mut output,
                ) {
                    index += consumed + 1;
                    continue;
                }

                // 出口前的 F 被守卫翻转写成了提前跳出（见 FoldEarlyExits）：换回去再认一次，认不出就照旧。
                let mut unfolded: Vec<StructuredStatement> = statements[..idx].to_vec();
                unfolded.push(try_with_body(&current, fold_early_exits_deep(guarded_body)));
                unfolded.extend(fold_early_exits(statements[idx + 1..].to_vec()));
                let unfolded_try = unfolded[idx].clone();
                if let Some(consumed) = self.try_as_finally_flexible(
                    &unfolded_try,
                    &finally_body,
                    &unfolded,
                    index,
                    &mut output,
                ) {
                    statements = unfolded;
                    index += consumed + 1;
                    continue;
                }

                if Self::trace_misses() {
                    self.trace_miss(&current, &finally_body, &statements, index);
                }
            } else if is_try {
                if let Some((inner_index, inner_try, nested_finally)) =
                    self.try_nested_finally_in_catch(&current)
                {
                    let inner_is_finally = matches!(
                        &inner_try,
                        StructuredStatement::Try {
                            is_finally: true,
                            ..
                        }
                    );
                    if block_statements(&nested_finally)
                        .iter()
                        .all(|item| StructuredContinuation::is_invisible(item))
                    {
                        let StructuredStatement::Try {
                            body: inner_body, ..
                        } = &inner_try
                        else {
                            unreachable!("matched Try above")
                        };
                        let StructuredStatement::Try { handler, .. } = &current else {
                            unreachable!("matched Try above")
                        };
                        let handler_statements = block_statements(handler);
                        let mut merged: Vec<StructuredStatement> =
                            handler_statements[..inner_index as usize].to_vec();
                        merged.extend(block_statements(inner_body));
                        merged.extend(
                            handler_statements[(inner_index as usize) + 1..]
                                .iter()
                                .cloned(),
                        );
                        output.push(try_with_handler(
                            &current,
                            StructuredStatementFactory::block(merged),
                        ));
                        index += 1;
                        continue;
                    }

                    if let Some(consumed) = self.try_as_catch_finally_flexible(
                        &current,
                        &inner_try,
                        inner_index,
                        &nested_finally,
                        &statements,
                        index,
                        &mut output,
                    ) {
                        index += consumed + 1;
                        continue;
                    }

                    let StructuredStatement::Try {
                        body: outer_body, ..
                    } = &current
                    else {
                        unreachable!("matched Try above")
                    };
                    let mut unfolded_catch: Vec<StructuredStatement> = statements[..idx].to_vec();
                    unfolded_catch.push(try_with_body(&current, fold_early_exits_deep(outer_body)));
                    unfolded_catch.extend(fold_early_exits(statements[idx + 1..].to_vec()));
                    let unfolded_try = unfolded_catch[idx].clone();
                    if let Some(consumed) = self.try_as_catch_finally_flexible(
                        &unfolded_try,
                        &inner_try,
                        inner_index,
                        &nested_finally,
                        &unfolded_catch,
                        index,
                        &mut output,
                    ) {
                        statements = unfolded_catch;
                        index += consumed + 1;
                        continue;
                    }

                    if Self::trace_misses() {
                        let (vars, _) = build_equivalent_variants(&nested_finally);
                        let StructuredStatement::Try {
                            body: unfolded_outer_body,
                            ..
                        } = &unfolded_try
                        else {
                            unreachable!("matched Try above")
                        };
                        let stripped_check = self.strip_exit_copies(
                            unfolded_outer_body,
                            &nested_finally,
                            Some(&vars),
                        );
                        eprintln!(
                            "[finally-catch-miss] {} innerIsFinally={} variants={} strippedOuter={} finally={}",
                            self.method_name.as_deref().unwrap_or(""),
                            if inner_is_finally { "True" } else { "False" },
                            vars.len(),
                            match &stripped_check {
                                None => "null".to_string(),
                                Some(stripped) => format!(
                                    "copies={},falls={}",
                                    stripped.copies,
                                    bool_csharp(stripped.falls_through)
                                ),
                            },
                            StructuredDump::key(&nested_finally)
                        );
                    }
                } else if let Some(async_consumed) =
                    self.try_fold_async_try_clause(&current, &statements, index, &mut output)
                {
                    index += async_consumed + 1;
                    continue;
                }
            }

            output.push(current);
            index += 1;
        }

        StructuredStatementFactory::block(output)
    }

    /// 没收成的原因：有出口前找不到那份 F（exit），落出 try 体的那条路上找不到（fallthrough），或别的（other）。
    /// 打出 F 的首句，便于按 Dispose / Monitor.Exit / 别的清理归类。
    fn trace_miss(
        &self,
        guarded: &StructuredStatement,
        finally_body: &StructuredStatement,
        statements: &[StructuredStatement],
        index: i32,
    ) {
        let StructuredStatement::Try { body, .. } = guarded else {
            return;
        };
        let stripped = self.strip_exit_copies(body, finally_body, None);
        let reason = if stripped.is_none() {
            "exit"
        } else if stripped.as_ref().is_some_and(|s| s.falls_through)
            && self.match_trailing_copy(
                statements,
                index + 1 + non_throwing_run(statements, index + 1),
                finally_body,
                None,
            ) == 0
            && self.match_trailing_copy(statements, index + 1, finally_body, None) == 0
        {
            "fallthrough"
        } else {
            "other"
        };
        let first = block_statements(finally_body)
            .into_iter()
            .find(|item| !StructuredContinuation::is_invisible(item));
        let shown = match &first {
            None => "-".to_string(),
            Some(first) => {
                let rendered =
                    StructuredDump::render(&StructuredStatementFactory::block(vec![first.clone()]));
                rendered
                    .replace("\r\n", " ")
                    .replace('\n', " ")
                    .replace('\r', " ")
            }
        };
        let shown160: String = shown.chars().take(160).collect();
        eprintln!(
            "[finally-miss] {}\t{}\t{}",
            self.method_name.as_deref().unwrap_or(""),
            reason,
            if shown.chars().count() > 160 {
                shown160.as_str()
            } else {
                shown.as_str()
            }
        );
    }

    /// clang 把两条臂各自 try 后面那份相同的 F 并成一份、放到汇合之后：
    /// `if (c) { …; try { A } catch { F; throw; } } else { …; try { B } catch { F; throw; } } F;`
    /// （两条臂各有一个 foreach，枚举器同型、落在同一格上，两份 Dispose 一模一样）。if 的每条臂都以这样的 try 收尾、
    /// 它们的 F 都是 if 后面那一段时，把那一段还给各臂（接在各自的 try 后面），两种写法等价；之后各臂按常规认 finally。
    fn distribute_shared_copies(
        &self,
        statements_in: Vec<StructuredStatement>,
    ) -> Vec<StructuredStatement> {
        let mut statements = statements_in;
        let mut index: usize = 0;
        while index + 1 < statements.len() {
            let conditional = statements[index].clone();
            let length = if matches!(
                &conditional,
                StructuredStatement::If {
                    otherwise: Some(_),
                    ..
                }
            ) {
                self.shared_copy_length(&conditional, &statements, (index + 1) as i32)
            } else {
                0
            };
            if length > 0 {
                let length_usize = length as usize;
                let copy: Vec<StructuredStatement> =
                    statements[index + 1..index + 1 + length_usize].to_vec();
                if !copy.iter().any(|item| !labels(item).is_empty()) {
                    let appended = append_to_arms(&conditional, &copy);
                    let mut next: Vec<StructuredStatement> = statements[..index].to_vec();
                    next.push(appended);
                    next.extend(statements[index + 1 + length_usize..].iter().cloned());
                    statements = next;
                }
            }

            index += 1;
        }

        statements
    }

    /// if 的每条臂（else 里再套的 if / else 同理）末尾的 try 都拿 `after` 起的同一段当 F：那一段的语句数；不是就 0。
    fn shared_copy_length(
        &self,
        conditional: &StructuredStatement,
        statements: &[StructuredStatement],
        after: i32,
    ) -> i32 {
        let StructuredStatement::If {
            then,
            otherwise: Some(otherwise),
            ..
        } = conditional
        else {
            return 0;
        };
        let then_len = self.shared_copy_arm(then, statements, after);
        if then_len > 0 && self.shared_copy_arm(otherwise, statements, after) == then_len {
            then_len
        } else {
            0
        }
    }

    fn shared_copy_arm(
        &self,
        arm: &StructuredStatement,
        statements: &[StructuredStatement],
        after: i32,
    ) -> i32 {
        let arm_statements = block_statements(arm);
        let last = arm_statements
            .iter()
            .rev()
            .find(|item| !StructuredContinuation::is_invisible(item));
        let Some(last) = last else {
            return 0;
        };
        match last {
            StructuredStatement::If {
                otherwise: Some(_), ..
            } => self.shared_copy_length(last, statements, after),
            StructuredStatement::Try {
                is_finally: false, ..
            } => {
                let Some(finally_body) = self.try_finally_body(last) else {
                    return 0;
                };
                // 和 TryAsFinally 一样，那份 F 之前可以夹着不会抛的语句（它们随 F 一起还给各臂，先后不变）。
                let non_throwing = non_throwing_run(statements, after);
                let candidates: [Option<StructuredStatement>; 3] = [
                    Some(finally_body.clone()),
                    null_guarded(&finally_body),
                    unguarded(&finally_body),
                ];
                for candidate in candidates.iter().flatten() {
                    for absorbed in 0..=non_throwing {
                        let matched =
                            self.match_trailing_copy(statements, after + absorbed, candidate, None);
                        if matched > 0 {
                            return absorbed + matched;
                        }
                    }
                }

                0
            }
            _ => 0,
        }
    }
}

fn append_to_arms(
    conditional: &StructuredStatement,
    copy: &[StructuredStatement],
) -> StructuredStatement {
    fn arm(arm: &StructuredStatement, copy: &[StructuredStatement]) -> StructuredStatement {
        let mut statements = block_statements(arm);
        if statements.is_empty() {
            return arm.clone();
        }
        let mut last = statements.len() - 1;
        while StructuredContinuation::is_invisible(&statements[last]) {
            last -= 1;
        }

        if matches!(
            &statements[last],
            StructuredStatement::If {
                otherwise: Some(_),
                ..
            }
        ) {
            let nested = append_to_arms(&statements[last].clone(), copy);
            statements[last] = nested;
        } else {
            let insert_at = last + 1;
            for (offset, item) in copy.iter().enumerate() {
                statements.insert(insert_at + offset, item.clone());
            }
        }
        with_block_statements(arm, statements)
    }

    let StructuredStatement::If {
        condition,
        then,
        otherwise: Some(otherwise),
        evidence,
    } = conditional
    else {
        return conditional.clone();
    };
    StructuredStatement::If {
        condition: condition.clone(),
        then: Box::new(arm(then, copy)),
        otherwise: Some(Box::new(arm(otherwise, copy))),
        evidence: evidence.clone(),
    }
}

/// 「`if (c) J; rest; J`」与「`if (!c) { rest } J`」等价：J 是同一句跳转（return / break / continue / goto / throw），
/// rest 落出去也到那句 J。减嵌套的守卫翻转常把出口前那份 F 写成前者——FindApplicationChildNodeWithPath 的 foreach 之后是
/// `if (d == null) continue; d.Dispose(); continue;`，F 是 `if (d != null) d.Dispose();`。认 finally 时换回后者再比。
/// 从离 J 最近的守卫往前折；rest 里有标签的不折（别处可能跳进来）。
fn fold_early_exits(statements_in: Vec<StructuredStatement>) -> Vec<StructuredStatement> {
    let mut current = statements_in;
    loop {
        let last = StructuredContinuation::previous_visible(&current, current.len() as i32);
        if last < 1 || !is_jump(&current[last as usize]) {
            return current;
        }

        let exit = StructuredDump::key(&current[last as usize]);
        let mut guard: i32 = -1;
        let mut index = last - 1;
        while index >= 0 && guard < 0 {
            let candidate = &current[index as usize];
            if let StructuredStatement::If {
                then,
                otherwise: None,
                ..
            } = candidate
            {
                let visible: Vec<StructuredStatement> = block_statements(then)
                    .into_iter()
                    .filter(|item| !StructuredContinuation::is_invisible(item))
                    .collect();
                if visible.len() == 1 {
                    let jump_text = StructuredDump::key(&visible[0]);
                    if jump_text == exit {
                        guard = index;
                    }
                }
            }
            index -= 1;
        }

        let rest: Vec<StructuredStatement> = if guard < 0 {
            Vec::new()
        } else {
            current[(guard as usize) + 1..last as usize].to_vec()
        };
        if guard < 0 || rest.iter().any(|item| !labels(item).is_empty()) {
            return current;
        }

        let StructuredStatement::If {
            condition: early_condition,
            evidence: early_evidence,
            ..
        } = &current[guard as usize]
        else {
            return current;
        };
        let early_condition = early_condition.clone();
        let early_evidence = early_evidence.clone();
        let mut folded: Vec<StructuredStatement> = current[..guard as usize].to_vec();
        folded.push(StructuredStatement::If {
            condition: StructuredStatementFactory::negate(&early_condition),
            then: Box::new(StructuredStatementFactory::block(rest)),
            otherwise: None,
            evidence: early_evidence,
        });
        folded.extend(current[(last as usize)..].iter().cloned());
        current = folded;
    }
}

fn is_jump(statement: &StructuredStatement) -> bool {
    matches!(
        statement,
        StructuredStatement::Break { .. }
            | StructuredStatement::Continue { .. }
            | StructuredStatement::Goto { .. }
    ) || matches!(
        statement,
        StructuredStatement::Semantic { statement, .. }
            if matches!(
                statement.kind,
                SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. }
            )
    )
}

fn fold_early_exits_deep(block: &StructuredStatement) -> StructuredStatement {
    StructuredStatementFactory::block(
        block_statements(block)
            .iter()
            .map(fold_early_exits_nested)
            .collect::<Vec<_>>(),
    )
}

fn fold_early_exits_nested(statement: &StructuredStatement) -> StructuredStatement {
    match statement {
        StructuredStatement::Block { .. } => fold_early_exits_deep(statement),
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } => StructuredStatement::If {
            condition: condition.clone(),
            then: Box::new(fold_early_exits_deep(then)),
            otherwise: otherwise
                .as_ref()
                .map(|otherwise| Box::new(fold_early_exits_deep(otherwise))),
            evidence: evidence.clone(),
        },
        StructuredStatement::While {
            condition,
            body,
            evidence,
        } => StructuredStatement::While {
            condition: condition.clone(),
            body: Box::new(fold_early_exits_deep(body)),
            evidence: evidence.clone(),
        },
        StructuredStatement::DoWhile {
            body,
            condition,
            evidence,
        } => StructuredStatement::DoWhile {
            body: Box::new(fold_early_exits_deep(body)),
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
            body: Box::new(fold_early_exits_deep(body)),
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
            collection: collection.clone(),
            body: Box::new(fold_early_exits_deep(body)),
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
            resource: resource.clone(),
            initializer: initializer.clone(),
            body: Box::new(fold_early_exits_deep(body)),
            evidence: evidence.clone(),
            is_lock: *is_lock,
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
                        switch_case_with_body(item, fold_early_exits_deep(switch_case_body(item)))
                    })
                    .collect::<Vec<_>>(),
            ),
            default: Box::new(fold_early_exits_deep(default)),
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
            } = statement
            else {
                unreachable!("matched Try above")
            };
            StructuredStatement::Try {
                body: Box::new(fold_early_exits_deep(body)),
                handler: Box::new(fold_early_exits_deep(handler)),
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
                                body: Box::new(fold_early_exits_deep(&c.body)),
                                evidence: c.evidence.clone(),
                                exception: c.exception.clone(),
                                catch_type: c.catch_type.clone(),
                                filter: c.filter.clone(),
                            })
                            .collect::<Vec<_>>(),
                    )
                },
                finally: finally
                    .as_ref()
                    .map(|fin| Box::new(fold_early_exits_deep(fin))),
                is_fault: *is_fault,
            }
        }
        other => other.clone(),
    }
}

impl TryFinallyPass {
    /// 路径敏感 finally 匹配：对单个资源清理块同时允许「带判空（`if (x != null) x.Dispose()`）」与
    /// 「去判空（`x.Dispose()`）」两种等价变体按各自出口独立匹配（LLVM 常在已证明非空的正常出口删去判空、
    /// 而另一出口或异常路保留判空）；只要任一路径或处理器带判空，均发射安全的判空形态。
    fn try_as_finally_flexible(
        &self,
        guarded: &StructuredStatement,
        finally_body: &StructuredStatement,
        statements: &[StructuredStatement],
        index: i32,
        output: &mut Vec<StructuredStatement>,
    ) -> Option<i32> {
        if let Some(consumed) =
            self.try_as_finally(guarded, finally_body, statements, index, output, None, None)
        {
            return Some(consumed);
        }
        if let Some(guarded_body) = null_guarded(finally_body)
            && let Some(consumed) = self.try_as_finally(
                guarded,
                &guarded_body,
                statements,
                index,
                output,
                None,
                None,
            )
        {
            return Some(consumed);
        }
        if let Some(unguarded_body) = unguarded(finally_body)
            && let Some(consumed) = self.try_as_finally(
                guarded,
                &unguarded_body,
                statements,
                index,
                output,
                Some(finally_body),
                None,
            )
        {
            return Some(consumed);
        }

        // 混合路径回退：部分出口带判空、部分出口已去判空。
        let (variants, safe_emitted) = build_equivalent_variants(finally_body);
        if variants.len() > 1 {
            return self.try_as_finally(
                guarded,
                &safe_emitted,
                statements,
                index,
                output,
                Some(&safe_emitted),
                Some(&variants),
            );
        }

        None
    }

    fn try_as_catch_finally_flexible(
        &self,
        outer: &StructuredStatement,
        inner: &StructuredStatement,
        inner_index: i32,
        finally_body: &StructuredStatement,
        statements: &[StructuredStatement],
        index: i32,
        output: &mut Vec<StructuredStatement>,
    ) -> Option<i32> {
        if let Some(consumed) = self.try_as_catch_finally(
            outer,
            inner,
            inner_index,
            finally_body,
            statements,
            index,
            output,
            None,
            None,
        ) {
            return Some(consumed);
        }
        if let Some(guarded_body) = null_guarded(finally_body)
            && let Some(consumed) = self.try_as_catch_finally(
                outer,
                inner,
                inner_index,
                &guarded_body,
                statements,
                index,
                output,
                None,
                None,
            )
        {
            return Some(consumed);
        }
        if let Some(unguarded_body) = unguarded(finally_body)
            && let Some(consumed) = self.try_as_catch_finally(
                outer,
                inner,
                inner_index,
                &unguarded_body,
                statements,
                index,
                output,
                Some(finally_body),
                None,
            )
        {
            return Some(consumed);
        }

        let (variants, safe_emitted) = build_equivalent_variants(finally_body);
        if variants.len() > 1 {
            return self.try_as_catch_finally(
                outer,
                inner,
                inner_index,
                &safe_emitted,
                statements,
                index,
                output,
                Some(&safe_emitted),
                Some(&variants),
            );
        }

        None
    }

    /// 每个正常出口都找到一份 `finallyBody` 时收成 try/finally 写进 `output`，
    /// 返回额外吃掉的后续语句数。
    /// `emitted` 写进 finally 的体；不给就是比对用的 `finallyBody`（见 `unguarded`）。
    fn try_as_finally(
        &self,
        guarded: &StructuredStatement,
        finally_body: &StructuredStatement,
        statements: &[StructuredStatement],
        index: i32,
        output: &mut Vec<StructuredStatement>,
        emitted: Option<&StructuredStatement>,
        variants: Option<&[Vec<StructuredStatement>]>,
    ) -> Option<i32> {
        let emitted_body = emitted.cloned().unwrap_or_else(|| finally_body.clone());
        let stripped = self.strip_exit_copies(try_body(guarded), finally_body, variants)?;
        let StructuredStatement::Try { evidence, .. } = guarded else {
            return None;
        };
        let guarded_evidence = evidence.clone();

        // 落出 try 体的那条路：F 要么已在体尾拿掉，要么紧跟在 try 后面。try 和那份 F 之间
        // 夹着不会抛的语句（LSDA 只登记调用点，体末没有调用的那几句落在区间外）：它们在 try 里
        // 和在 try 外没有分别，并进 try 体再找 F。F 自己也可能不会抛（`_isInUpdate = false`，sanandreas WorldSystem.Update）：
        // 只并到第一份 F 之前，不把它也吞进去。
        let mut absorbed: i32 = 0;
        let mut trailing: i32 = 0;
        if stripped.falls_through {
            let non_throwing = non_throwing_run(statements, index + 1);
            loop {
                trailing = self.match_trailing_copy(
                    statements,
                    index + 1 + absorbed,
                    finally_body,
                    variants,
                );
                if trailing != 0 || absorbed >= non_throwing {
                    break;
                }
                absorbed += 1;
            }
        }
        if !((!stripped.falls_through || trailing > 0) && (stripped.copies > 0 || trailing > 0)) {
            return None;
        }

        let run = self.without_unhandled_markers(
            guarded,
            statements[(index as usize) + 1..(index as usize) + 1 + absorbed as usize].to_vec(),
        );
        let body = if absorbed == 0 {
            stripped.body.clone()
        } else {
            let mut merged = block_statements(&stripped.body);
            merged.extend(run);
            StructuredStatementFactory::block(merged)
        };
        let after = index + absorbed + trailing + 1;
        if let Some(returning) = self.try_fold_return(&body, statements, after) {
            output.push(make_finally_try(
                returning,
                emitted_body,
                guarded_evidence.clone(),
            ));
            return Some(after - index);
        }

        // 体尾是一句不带值的 return / yield break（共用的返回块被抄进了 try 体）：`try { S; return; } finally { F }` 与
        // `try { S } finally { F } return;` 是一回事，写成后者——try 体里只剩那个循环，foreach / using 才认得出来。
        let body_statements = block_statements(&body);
        let exit = StructuredContinuation::previous_visible(
            &body_statements,
            body_statements.len() as i32,
        );
        if exit > 0 && is_valueless_return(&body_statements[exit as usize]) {
            let mut without_exit = body_statements.clone();
            without_exit.remove(exit as usize);
            output.push(make_finally_try(
                StructuredStatementFactory::block(without_exit),
                emitted_body.clone(),
                guarded_evidence.clone(),
            ));
            output.push(body_statements[exit as usize].clone());
            return Some(absorbed + trailing);
        }

        output.push(make_finally_try(body, emitted_body, guarded_evidence));
        Some(absorbed + trailing)
    }

    fn try_nested_finally_in_catch(
        &self,
        outer: &StructuredStatement,
    ) -> Option<(i32, StructuredStatement, StructuredStatement)> {
        let StructuredStatement::Try {
            handler,
            catch_type,
            is_finally,
            ..
        } = outer
        else {
            return None;
        };
        if *is_finally || !is_catch_all_type(catch_type.as_ref()) {
            return None;
        }

        let handler_statements = block_statements(handler);
        let mut inner_index: i32 = -1;
        let mut inner: Option<StructuredStatement> = None;
        let mut finally_body: Option<StructuredStatement> = None;
        for (pos, statement) in handler_statements.iter().enumerate() {
            let i = pos as i32;
            if matches!(statement, StructuredStatement::Try { .. }) && inner_index < 0 {
                let candidate_is_finally = matches!(
                    statement,
                    StructuredStatement::Try {
                        is_finally: true,
                        ..
                    }
                );
                if !candidate_is_finally
                    && let Some(candidate_finally) = self.try_finally_body(statement)
                {
                    inner_index = i;
                    inner = Some(statement.clone());
                    finally_body = Some(candidate_finally);
                    continue;
                }

                if candidate_is_finally {
                    let StructuredStatement::Try {
                        handler: candidate_handler,
                        ..
                    } = statement
                    else {
                        unreachable!("matched Try above")
                    };
                    inner_index = i;
                    inner = Some(statement.clone());
                    finally_body = Some((**candidate_handler).clone());
                    continue;
                }
            }

            let inner_is_finally = inner.as_ref().is_some_and(|inner_try| {
                matches!(
                    inner_try,
                    StructuredStatement::Try {
                        is_finally: true,
                        ..
                    }
                )
            });
            if inner_index >= 0
                && inner_is_finally
                && is_valueless_return(statement)
                && handler_statements[pos + 1..]
                    .iter()
                    .all(|item| StructuredContinuation::is_invisible(item))
            {
                continue;
            }

            if !is_non_throwing_arm(statement) {
                return None;
            }
        }

        match (inner, finally_body) {
            (Some(inner_try), Some(finally_block)) if inner_index >= 0 => {
                Some((inner_index, inner_try, finally_block))
            }
            _ => None,
        }
    }

    /// ECMA-334 §13.11：`try { A } catch (Exception e) { C } finally { F }` 等价于
    /// `try { try { A } catch (Exception e) { C } } finally { F }`。因为 catch-all 拦截了 A 的全部托管异常，
    /// clang 的 LSDA 只把 C 的调用点登记给外层 finally，生成 `try { A } catch (Exception e) { P; try { B } catch (Exception e2) { F; throw e2; } Q } F;`
    /// （P、Q 为不会抛出的前置/后置语句，例如 `as`）。A 与 B 的正常出口均有同一份 F 且 F 不引用 e 时，收成外层 finally。
    fn try_as_catch_finally(
        &self,
        outer: &StructuredStatement,
        inner: &StructuredStatement,
        inner_index: i32,
        finally_body: &StructuredStatement,
        statements: &[StructuredStatement],
        index: i32,
        output: &mut Vec<StructuredStatement>,
        emitted: Option<&StructuredStatement>,
        variants: Option<&[Vec<StructuredStatement>]>,
    ) -> Option<i32> {
        let final_handler = emitted.cloned().unwrap_or_else(|| finally_body.clone());
        let StructuredStatement::Try {
            body: outer_body,
            handler: outer_handler,
            evidence: outer_evidence,
            exception: outer_exception,
            ..
        } = outer
        else {
            return None;
        };
        if let Some(outer_exception_id) = outer_exception.as_ref().and_then(|e| local_id(e))
            && mentions(&final_handler, outer_exception_id)
        {
            return None;
        }

        let stripped_outer = self.strip_exit_copies(outer_body, finally_body, variants)?;
        let inner_is_finally = matches!(
            inner,
            StructuredStatement::Try {
                is_finally: true,
                ..
            }
        );
        let handler_statements = block_statements(outer_handler);
        if inner_is_finally {
            if stripped_outer.falls_through {
                return None;
            }

            let trailing_handler: Vec<StructuredStatement> = handler_statements
                [(inner_index as usize) + 1..]
                .iter()
                .filter(|item| !StructuredContinuation::is_invisible(item))
                .cloned()
                .collect();
            if trailing_handler.len() > 1
                || (trailing_handler.len() == 1 && !is_valueless_return(&trailing_handler[0]))
            {
                return None;
            }

            if stripped_outer.copies == 0
                && StructuredContinuation::can_complete_normally(&stripped_outer.body)
            {
                return None;
            }

            let StructuredStatement::Try {
                body: inner_body,
                evidence: inner_evidence,
                ..
            } = inner
            else {
                return None;
            };
            let mut merged: Vec<StructuredStatement> =
                handler_statements[..inner_index as usize].to_vec();
            merged.extend(block_statements(inner_body));
            merged.extend(
                handler_statements[(inner_index as usize) + 1..]
                    .iter()
                    .cloned(),
            );
            let merged_finally_handler = StructuredStatementFactory::block(merged);
            let lifted = {
                let mut lifted_try_catch = outer.clone();
                if let StructuredStatement::Try {
                    body: b,
                    handler: h,
                    ..
                } = &mut lifted_try_catch
                {
                    *b = Box::new(stripped_outer.body.clone());
                    *h = Box::new(merged_finally_handler);
                }
                lifted_try_catch
            };
            output.push(make_finally_try(
                StructuredStatementFactory::block(vec![lifted]),
                final_handler,
                outer_evidence.union(inner_evidence),
            ));
            return Some(0);
        }

        let StructuredStatement::Try {
            body: inner_body, ..
        } = inner
        else {
            return None;
        };
        let stripped_inner = self.strip_exit_copies(inner_body, finally_body, variants)?;

        let outer_tail_covered = !stripped_outer.falls_through
            && StructuredContinuation::can_complete_normally(&stripped_outer.body);
        let inner_tail_covered = !stripped_inner.falls_through
            && StructuredContinuation::can_complete_normally(&stripped_inner.body);
        let needs_trailing = stripped_outer.falls_through || stripped_inner.falls_through;
        if needs_trailing && (outer_tail_covered || inner_tail_covered) {
            return None;
        }

        if inner_tail_covered
            && handler_statements[(inner_index as usize) + 1..]
                .iter()
                .any(|item| !StructuredContinuation::is_invisible(item))
        {
            return None;
        }

        let mut absorbed: i32 = 0;
        let mut trailing: i32 = 0;
        if needs_trailing {
            let non_throwing = non_throwing_run(statements, index + 1);
            loop {
                trailing = self.match_trailing_copy(
                    statements,
                    index + 1 + absorbed,
                    finally_body,
                    variants,
                );
                if trailing != 0 || absorbed >= non_throwing {
                    break;
                }
                absorbed += 1;
            }

            if trailing == 0 {
                return None;
            }
        } else if stripped_outer.copies + stripped_inner.copies == 0 {
            return None;
        }

        let run = self.without_unhandled_markers(
            inner,
            statements[(index as usize) + 1..(index as usize) + 1 + absorbed as usize].to_vec(),
        );
        let mut merged_handler_stmts: Vec<StructuredStatement> =
            handler_statements[..inner_index as usize].to_vec();
        merged_handler_stmts.extend(block_statements(&stripped_inner.body));
        merged_handler_stmts.extend(
            handler_statements[(inner_index as usize) + 1..]
                .iter()
                .cloned(),
        );
        let merged_handler = StructuredStatementFactory::block(merged_handler_stmts);
        let inner_try_catch = {
            let mut try_catch = outer.clone();
            if let StructuredStatement::Try {
                body: b,
                handler: h,
                ..
            } = &mut try_catch
            {
                *b = Box::new(stripped_outer.body.clone());
                *h = Box::new(merged_handler);
            }
            try_catch
        };
        let outer_body = if run.is_empty() {
            StructuredStatementFactory::block(vec![inner_try_catch])
        } else {
            let mut stmts = vec![inner_try_catch];
            stmts.extend(run);
            StructuredStatementFactory::block(stmts)
        };
        let StructuredStatement::Try {
            evidence: inner_evidence,
            ..
        } = inner
        else {
            return None;
        };
        output.push(make_finally_try(
            outer_body,
            final_handler,
            outer_evidence.union(inner_evidence),
        ));
        Some(absorbed + trailing)
    }
}

fn build_equivalent_variants(
    finally_body: &StructuredStatement,
) -> (Vec<Vec<StructuredStatement>>, StructuredStatement) {
    let base_visible: Vec<StructuredStatement> = block_statements(finally_body)
        .into_iter()
        .filter(|item| !StructuredContinuation::is_invisible(item))
        .collect();
    if let Some(bare) = unguarded(finally_body) {
        let bare_visible: Vec<StructuredStatement> = block_statements(&bare)
            .into_iter()
            .filter(|item| !StructuredContinuation::is_invisible(item))
            .collect();
        if !bare_visible.is_empty() {
            return (vec![base_visible, bare_visible], finally_body.clone());
        }
    } else if let Some(guarded) = null_guarded(finally_body) {
        let guarded_visible: Vec<StructuredStatement> = block_statements(&guarded)
            .into_iter()
            .filter(|item| !StructuredContinuation::is_invisible(item))
            .collect();
        if !guarded_visible.is_empty() {
            return (vec![guarded_visible, base_visible], guarded);
        }
    }

    (vec![base_visible], finally_body.clone())
}

pub(crate) fn is_catch_all_type(catch_type: Option<&TypeConstraint>) -> bool {
    match catch_type {
        None => true,
        Some(TypeConstraint::Unknown { .. }) => true,
        Some(TypeConstraint::ManagedReference { ty: None, .. }) => true,
        Some(TypeConstraint::ManagedReference { ty: Some(ty), .. }) => {
            ty.namespace.as_ref() == "System" && matches!(ty.name.as_ref(), "Exception" | "Object")
        }
        Some(_) => false,
    }
}

fn is_valueless_return(statement: &StructuredStatement) -> bool {
    matches!(
        statement,
        StructuredStatement::Semantic { statement, .. }
            if matches!(
                &statement.kind,
                SemanticStatementKind::Return { value: None }
            )
    ) || matches!(
        statement,
        StructuredStatement::Semantic { statement, .. }
            if matches!(
                &statement.kind,
                SemanticStatementKind::Return { value: Some(value) }
                    if matches!(
                        &value.kind,
                        SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                            if name.as_ref() == "yield.break" && arguments.is_empty()
                    )
            )
    )
}

impl TryFinallyPass {
    /// 正常路上给异常局部赋的 null（il2cpp 的 `__last_unhandled_exception = 0`，供 finally 之后的 RETHROW_IF_UNHANDLED 判断）：
    /// 收成 finally 之后再抛的判断没了，这个局部除了处理器（已拿掉）和这几句再没别处出现时，它们是死写，一并删掉——
    /// 留在 using 体尾（`Exception exception = null;`）还挡住 foreach 的识别。
    fn without_unhandled_markers(
        &self,
        guarded: &StructuredStatement,
        run: Vec<StructuredStatement>,
    ) -> Vec<StructuredStatement> {
        let Some(caught) = try_exception_id(guarded) else {
            return run;
        };
        if mentions(try_body(guarded), caught) {
            return run;
        }

        fn is_marker(statement: &StructuredStatement, caught: i32) -> bool {
            matches!(
                statement,
                StructuredStatement::Semantic { statement, .. }
                    if matches!(
                        &statement.kind,
                        SemanticStatementKind::Assign { target, value }
                            if is_local(target, caught) && is_null(value)
                    )
            )
        }

        let marker_count = run
            .iter()
            .filter(|statement| is_marker(statement, caught))
            .count() as i32;
        let total_uses = StructuredExpressionWalk::count_locals(guarded)
            .get(&caught)
            .copied()
            .unwrap_or(0)
            + marker_count;
        let uses_match = match &self.uses {
            Some(uses) => uses.get(&caught).copied().unwrap_or(0) == total_uses,
            None => false,
        };
        if uses_match {
            run.into_iter()
                .filter(|statement| !is_marker(statement, caught))
                .collect()
        } else {
            run
        }
    }

    fn rewrite_nested(&self, statement: &StructuredStatement) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => self.rewrite_block(statement),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(self.rewrite_block(then)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(self.rewrite_block(otherwise))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(self.rewrite_block(body)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(self.rewrite_block(body)),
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
                body: Box::new(self.rewrite_block(body)),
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
                collection: collection.clone(),
                body: Box::new(self.rewrite_block(body)),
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
                resource: resource.clone(),
                initializer: initializer.clone(),
                body: Box::new(self.rewrite_block(body)),
                evidence: evidence.clone(),
                is_lock: *is_lock,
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
                            switch_case_with_body(item, self.rewrite_block(switch_case_body(item)))
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(self.rewrite_block(default)),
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
                } = statement
                else {
                    unreachable!("matched Try above")
                };
                StructuredStatement::Try {
                    body: Box::new(self.rewrite_block(body)),
                    handler: Box::new(self.rewrite_block(handler)),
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
                                    body: Box::new(self.rewrite_block(&c.body)),
                                    evidence: c.evidence.clone(),
                                    exception: c.exception.clone(),
                                    catch_type: c.catch_type.clone(),
                                    filter: c.filter.clone(),
                                })
                                .collect::<Vec<_>>(),
                        )
                    },
                    finally: finally
                        .as_ref()
                        .map(|fin| Box::new(self.rewrite_block(fin))),
                    is_fault: *is_fault,
                }
            }
            other => other.clone(),
        }
    }

    /// `catch (Exception e) { F; throw e; }`：取出 F。带类型过滤的 `catch (IOException)` 绝不能误转成 `finally`。
    fn try_finally_body(&self, guarded: &StructuredStatement) -> Option<StructuredStatement> {
        let StructuredStatement::Try {
            handler,
            exception,
            catch_type,
            is_finally,
            ..
        } = guarded
        else {
            return None;
        };
        if *is_finally {
            return None;
        }
        let exception_id = exception.as_ref().and_then(|e| local_id(e))?;
        if !is_catch_all_type(catch_type.as_ref()) {
            return None;
        }

        let statements = settled_rethrow(&block_statements(handler), exception_id);
        let mut last = statements.len() as i32 - 1;
        while last >= 0 && StructuredContinuation::is_invisible(&statements[last as usize]) {
            last -= 1;
        }

        if last < 0 {
            return None;
        }
        let thrown_id = match &statements[last as usize] {
            StructuredStatement::Semantic { statement, .. } => match &statement.kind {
                SemanticStatementKind::Throw { value, .. } => local_id(value),
                _ => None,
            },
            _ => None,
        };
        if thrown_id != Some(exception_id) {
            return None;
        }

        let body = self.drop_dead_resets(
            &fold_early_rethrows(&statements[..last as usize], exception_id),
            exception_id,
        );
        if mentions(
            &StructuredStatementFactory::block(body.clone()),
            exception_id,
        ) {
            // F 里还用到 e 的是真 catch。
            return None;
        }

        Some(StructuredStatementFactory::block(body))
    }

    /// 重抛前给局部的复位（landing pad 把返回值变量清成 null，紧接着清理、重抛）：之后的 F 里没再提到它、重抛之后也读不到
    /// （`Unwinding`），不是 F 的一部分。留着它正常出口就找不到同样的 F（JRaw.Create 的内层 using）。
    fn drop_dead_resets(
        &self,
        statements: &[StructuredStatement],
        exception: i32,
    ) -> Vec<StructuredStatement> {
        let mut kept: Vec<StructuredStatement> = statements.to_vec();
        let mut index = kept.len() as i32 - 1;
        while index >= 0 {
            let idx = index as usize;
            let reset = match &kept[idx] {
                StructuredStatement::Semantic { statement, .. } => match &statement.kind {
                    SemanticStatementKind::Assign { target, value } if pure(value, exception) => {
                        reset_local(target)
                    }
                    _ => None,
                },
                _ => None,
            };
            if let Some(reset) = reset
                && !kept[idx + 1..]
                    .iter()
                    .any(|item| StructuredLiveness::mentions(item, reset))
                && self.unwinding.as_ref().is_some_and(|u| u.dead(reset))
            {
                kept.remove(idx);
            }
            index -= 1;
        }

        if kept.len() == statements.len() {
            statements.to_vec()
        } else {
            kept
        }
    }
}

fn unwrap_local_receiver(receiver: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
    match &receiver.kind {
        SemanticExpressionKind::Local { .. } => Some(receiver.clone()),
        SemanticExpressionKind::Unary { operator, operand }
            if matches!(operator.as_ref(), "cast" | "copy") =>
        {
            unwrap_local_receiver(operand)
        }
        _ => None,
    }
}

fn null_not_equal_target(condition: &SemanticExpression) -> Option<Arc<SemanticExpression>> {
    if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &condition.kind
        && operator.as_ref() == "!="
    {
        if is_null(right) {
            return unwrap_local_receiver(left);
        }
        if is_null(left) {
            return unwrap_local_receiver(right);
        }
    }

    None
}

/// 源码的 finally 常是 `if (x != null) x.Dispose();`（foreach / using）。落地点那份里 x 已证非空，clang 把判空删了，
/// 只剩 `x.Dispose();`；正常路上的副本还带着判空。取带判空的写法当 finally 体：异常路上判空恒真，两份一回事。
/// F 的第一句以某个局部为接收者时才这样试。
fn null_guarded(finally_body: &StructuredStatement) -> Option<StructuredStatement> {
    let first = block_statements(finally_body)
        .into_iter()
        .find(|item| !StructuredContinuation::is_invisible(item))?;
    let call = match &first {
        StructuredStatement::Semantic { statement, .. } => match &statement.kind {
            SemanticStatementKind::Expression { value }
                if matches!(value.kind, SemanticExpressionKind::Call { .. }) =>
            {
                value.clone()
            }
            _ => return None,
        },
        _ => return None,
    };
    let SemanticExpressionKind::Call { receiver, .. } = &call.kind else {
        return None;
    };
    let receiver = unwrap_local_receiver(receiver.as_ref()?)?;
    if !matches!(
        receiver.ty,
        TypeConstraint::ManagedReference { .. } | TypeConstraint::Unknown { .. }
    ) {
        return None;
    }

    let evidence = call.evidence.clone();
    let condition = Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Binary {
            operator: Arc::from("!="),
            left: receiver.clone(),
            right: Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::I64(0),
                    written_to_register: false,
                },
                ty: receiver.ty.clone(),
                evidence: evidence.clone(),
            }),
        },
        ty: TypeConstraint::Integer {
            width: 1,
            signedness: Signedness::Unsigned,
            evidence: evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        },
        evidence: evidence.clone(),
    });
    Some(StructuredStatementFactory::block(vec![
        StructuredStatement::If {
            condition,
            then: Box::new(finally_body.clone()),
            otherwise: None,
            evidence,
        },
    ]))
}

/// 反过来的那一种：落地点那份是 `if (x != null) { x.M(); … }`，正常路上的副本只有体——x 在正常路上已被解引用过
/// （Tracker 的 `streamReader.ReadToEnd()`），clang 证出非空、删了判空。按体去比各出口，finally 写带判空的那份
/// （源码 using / foreach 的写法）：正常路上判空恒真，两份一回事。
fn unguarded(finally_body: &StructuredStatement) -> Option<StructuredStatement> {
    let visible: Vec<StructuredStatement> = block_statements(finally_body)
        .into_iter()
        .filter(|item| !StructuredContinuation::is_invisible(item))
        .collect();
    if visible.len() != 1 {
        return None;
    }
    let StructuredStatement::If {
        condition,
        then,
        otherwise: None,
        ..
    } = &visible[0]
    else {
        return None;
    };
    let receiver = null_not_equal_target(condition)?;
    let first_then = block_statements(then)
        .into_iter()
        .find(|item| !StructuredContinuation::is_invisible(item))?;
    let call = match &first_then {
        StructuredStatement::Semantic { statement, .. } => match &statement.kind {
            SemanticStatementKind::Expression { value }
                if matches!(value.kind, SemanticExpressionKind::Call { .. }) =>
            {
                value.clone()
            }
            _ => return None,
        },
        _ => return None,
    };
    let SemanticExpressionKind::Call {
        receiver: call_receiver,
        ..
    } = &call.kind
    else {
        return None;
    };
    let called = unwrap_local_receiver(call_receiver.as_ref()?)?;
    if local_id(&called) == local_id(&receiver) && local_id(&receiver).is_some() {
        Some((**then).clone())
    } else {
        None
    }
}

/// 写的是哪个局部：局部本身，或值类型局部的字段（landing pad 把异常指针存进和某个结构体局部共用的那格栈，
/// 帧恢复写成 `position.Type = (JsonContainerType)e`——LLVM 按生存期复用栈格，JsonPosition.BuildPath）。
fn reset_local(target: &SemanticExpression) -> Option<i32> {
    match &target.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        SemanticExpressionKind::Field {
            receiver: Some(receiver),
            is_static: false,
            ..
        } if matches!(receiver.kind, SemanticExpressionKind::Local { .. })
            && matches!(receiver.ty, TypeConstraint::ManagedValue { .. }) =>
        {
            local_id(receiver)
        }
        _ => None,
    }
}

/// 求值没有副作用、也不会抛：常量、局部、默认值、它们的转换，接住的异常（不会是 null）上的字段读。
fn pure(value: &SemanticExpression, exception: i32) -> bool {
    match &value.kind {
        SemanticExpressionKind::Constant { .. } | SemanticExpressionKind::Local { .. } => true,
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } => name.as_ref() == "Default" && arguments.is_empty(),
        SemanticExpressionKind::Unary { operator, operand }
            if matches!(operator.as_ref(), "cast" | "box") =>
        {
            pure(operand, exception)
        }
        SemanticExpressionKind::Field {
            receiver: Some(receiver),
            is_static: false,
            ..
        } => local_id(receiver) == Some(exception),
        _ => false,
    }
}

/// 处理器里的 `if (e != null) throw e;`（il2cpp 的 RETHROW_IF_UNHANDLED）：接住的异常不会是 null（`throw null` 抛的也是
/// NullReferenceException），处理器里没改写过 e 时这句一定抛，else 臂和后面的语句都到不了——那是 finally 之后的代码被 clang 抄进处理器的一份
/// （`GUILayout.Space(10f); continue;`，sanandreas VehicleSpawnerWindow 的 foreach）。收成 `throw …;` 后面才认得出 finally。
/// 这里不查抛的是不是 e、之前有没有改写 e：调用方只收「最后一句是 `throw e;`、前面的 F 一次也不提 e」的处理器，
/// 改写过 e（提到了 e）或抛的是别的值时都不会被认成 finally。
fn settled_rethrow(statements: &[StructuredStatement], exception: i32) -> Vec<StructuredStatement> {
    for (index, statement) in statements.iter().enumerate() {
        if let StructuredStatement::If {
            condition,
            then,
            otherwise: None,
            ..
        } = statement
            && let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &condition.kind
            && operator.as_ref() == "!="
            && ((is_local(left, exception) && is_null(right))
                || (is_null(left) && is_local(right, exception)))
        {
            let visible: Vec<StructuredStatement> = block_statements(then)
                .into_iter()
                .filter(|item| !StructuredContinuation::is_invisible(item))
                .collect();
            if visible.len() == 1
                && matches!(
                    &visible[0],
                    StructuredStatement::Semantic { statement, .. }
                        if matches!(statement.kind, SemanticStatementKind::Throw { .. })
                )
            {
                let mut result: Vec<StructuredStatement> = statements[..index].to_vec();
                result.push(visible[0].clone());
                return result;
            }
        }
    }

    statements.to_vec()
}

fn is_local(expression: &SemanticExpression, local: i32) -> bool {
    local_id(expression) == Some(local)
}

pub(crate) fn is_null(expression: &SemanticExpression) -> bool {
    matches!(
        expression.kind,
        SemanticExpressionKind::Constant {
            value: ConstValue::Null,
            ..
        }
    ) || SemanticConstants::try_int64(expression) == Some(0)
}

/// 处理器里 F 的条件部分常被 clang 写成提前再抛：`if (!taken) throw e; Exit(); throw e;`。
/// 「`if (c) throw e; rest; throw e;`」与「`if (!c) { rest } throw e;`」总是等价（rest 落出去也是那句 throw），
/// 换成后者，F 才是不提 e 的 `if (taken) Exit();`。
fn fold_early_rethrows(body: &[StructuredStatement], exception: i32) -> Vec<StructuredStatement> {
    for (index, statement) in body.iter().enumerate() {
        if let StructuredStatement::If {
            condition,
            then,
            otherwise: None,
            evidence,
        } = statement
        {
            let visible: Vec<StructuredStatement> = block_statements(then)
                .into_iter()
                .filter(|item| !StructuredContinuation::is_invisible(item))
                .collect();
            let thrown = visible.first().and_then(|stmt| match stmt {
                StructuredStatement::Semantic { statement, .. } => match &statement.kind {
                    SemanticStatementKind::Throw { value, .. } => local_id(value),
                    _ => None,
                },
                _ => None,
            });
            if visible.len() == 1 && thrown == Some(exception) {
                let rest = fold_early_rethrows(&body[index + 1..], exception);
                let mut result: Vec<StructuredStatement> = body[..index].to_vec();
                result.push(StructuredStatement::If {
                    condition: StructuredStatementFactory::negate(condition),
                    then: Box::new(StructuredStatementFactory::block(rest)),
                    otherwise: None,
                    evidence: evidence.clone(),
                });
                return result;
            }
        }
    }

    body.to_vec()
}

struct Stripped {
    body: StructuredStatement,
    copies: i32,
    falls_through: bool,
}

impl TryFinallyPass {
    /// 拿掉 try 体里每个正常出口前的那份 F。出口是 return、跳出 try 体的 break / continue / goto，以及落出体尾。
    /// 有一个 return / 跳出没带 F 就不是 finally（返回 null）；体尾没带 F 时记成 `Stripped.FallsThrough`，
    /// 由调用方去 try 后面找。
    fn strip_exit_copies(
        &self,
        body: &StructuredStatement,
        finally_body: &StructuredStatement,
        variants: Option<&[Vec<StructuredStatement>]>,
    ) -> Option<Stripped> {
        let default_variant: Vec<Vec<StructuredStatement>> = vec![
            block_statements(finally_body)
                .into_iter()
                .filter(|item| !StructuredContinuation::is_invisible(item))
                .collect(),
        ];
        let effective_variants: &[Vec<StructuredStatement>] = match variants {
            Some(v) if !v.is_empty() => v,
            _ => &default_variant,
        };
        if effective_variants.iter().all(|v| v.is_empty()) {
            return None;
        }

        let mut stripper = ExitStripper {
            owner: self,
            variants: effective_variants,
            inner_labels: labels(body),
            assigned_by_finally: assigned_locals(finally_body),
            assigned_params_by_finally: assigned_parameters(finally_body),
            copies: 0,
        };
        let stripped = stripper.block(body, 0, 0)?;
        let (tail_body, covered) = stripper.tail(&stripped)?;
        Some(Stripped {
            body: tail_body,
            copies: stripper.copies,
            falls_through: !covered,
        })
    }
}

struct ExitStripper<'a> {
    owner: &'a TryFinallyPass,
    variants: &'a [Vec<StructuredStatement>],
    inner_labels: HashSet<String>,
    assigned_by_finally: HashSet<i32>,
    assigned_params_by_finally: HashSet<i32>,
    copies: i32,
}

impl ExitStripper<'_> {
    /// 递归处理一个块：每个离开 try 的跳转之前拿掉一份 F。loops / switches 是当前所在的嵌套层数。
    fn block(
        &mut self,
        block: &StructuredStatement,
        loops: i32,
        switches: i32,
    ) -> Option<StructuredStatement> {
        let mut output: Vec<StructuredStatement> = Vec::new();
        for statement in block_statements(block) {
            if self.is_exit(&statement, loops, switches) {
                if let StructuredStatement::Semantic { statement: sem, .. } = &statement
                    && let SemanticStatementKind::Return { value: Some(value) } = &sem.kind
                    && !self.independent_of_finally(value)
                {
                    return None;
                }

                if !self.remove_trailing_copy(&mut output) {
                    let prev =
                        StructuredContinuation::previous_visible(&output, output.len() as i32);
                    if prev < 0 {
                        return None;
                    }
                    let branch = output[prev as usize].clone();
                    if !matches!(
                        &branch,
                        StructuredStatement::If {
                            otherwise: Some(_),
                            ..
                        }
                    ) {
                        return None;
                    }
                    let branch_block = StructuredStatementFactory::block(vec![branch]);
                    let stripped_branch = match self.tail(&branch_block) {
                        Some((tail_body, true)) => {
                            let tail_statements = block_statements(&tail_body);
                            if tail_statements.len() == 1 {
                                Some(tail_statements[0].clone())
                            } else {
                                None
                            }
                        }
                        _ => None,
                    };
                    let Some(stripped_branch) = stripped_branch else {
                        return None;
                    };
                    output[prev as usize] = stripped_branch;
                }

                self.copies += 1;
                output.push(statement);
                continue;
            }

            let next = self.nested(&statement, loops, switches)?;
            output.push(next);
        }

        Some(StructuredStatementFactory::block(output))
    }

    fn nested(
        &mut self,
        statement: &StructuredStatement,
        loops: i32,
        switches: i32,
    ) -> Option<StructuredStatement> {
        match statement {
            StructuredStatement::Block { .. } => self.block(statement, loops, switches),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => {
                let then_block = self.block(then, loops, switches)?;
                let else_block = match otherwise {
                    Some(else_block) => Some(self.block(else_block, loops, switches)?),
                    None => None,
                };
                Some(StructuredStatement::If {
                    condition: condition.clone(),
                    then: Box::new(then_block),
                    otherwise: else_block.map(Box::new),
                    evidence: evidence.clone(),
                })
            }
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => Some(StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(self.block(body, loops + 1, switches)?),
                evidence: evidence.clone(),
            }),
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => Some(StructuredStatement::DoWhile {
                body: Box::new(self.block(body, loops + 1, switches)?),
                condition: condition.clone(),
                evidence: evidence.clone(),
            }),
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                evidence,
                extra_initializers,
                extra_iterators,
            } => Some(StructuredStatement::For {
                initializer: initializer.clone(),
                condition: condition.clone(),
                iterator: iterator.clone(),
                body: Box::new(self.block(body, loops + 1, switches)?),
                evidence: evidence.clone(),
                extra_initializers: extra_initializers.clone(),
                extra_iterators: extra_iterators.clone(),
            }),
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => Some(StructuredStatement::ForEach {
                item: item.clone(),
                collection: collection.clone(),
                body: Box::new(self.block(body, loops + 1, switches)?),
                evidence: evidence.clone(),
                typed_item: *typed_item,
            }),
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                evidence,
                is_lock,
            } => Some(StructuredStatement::Using {
                resource: resource.clone(),
                initializer: initializer.clone(),
                body: Box::new(self.block(body, loops, switches)?),
                evidence: evidence.clone(),
                is_lock: *is_lock,
            }),
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => {
                let mut new_cases: Vec<StructuredStatement> = Vec::with_capacity(cases.len());
                for item in cases.iter() {
                    let case_body = self.block(switch_case_body(item), loops, switches + 1)?;
                    new_cases.push(switch_case_with_body(item, case_body));
                }
                let default_body = self.block(default, loops, switches + 1)?;
                Some(StructuredStatement::Switch {
                    selector: selector.clone(),
                    cases: Arc::from(new_cases),
                    default: Box::new(default_body),
                    evidence: evidence.clone(),
                })
            }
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
                } = statement
                else {
                    unreachable!("matched Try above")
                };
                let inner = self.block(body, loops, switches)?;
                if !catches.is_empty() {
                    let mut new_catches: Vec<CatchClause> = Vec::with_capacity(catches.len());
                    for clause in catches.iter() {
                        let clause_body = self.block(&clause.body, loops, switches)?;
                        new_catches.push(CatchClause {
                            body: Box::new(clause_body),
                            evidence: clause.evidence.clone(),
                            exception: clause.exception.clone(),
                            catch_type: clause.catch_type.clone(),
                            filter: clause.filter.clone(),
                        });
                    }
                    let fin_body = match finally {
                        Some(fin) => Some(Box::new(self.block(fin, loops, switches)?)),
                        None => None,
                    };
                    return Some(StructuredStatement::Try {
                        body: Box::new(inner),
                        handler: handler.clone(),
                        evidence: evidence.clone(),
                        exception: exception.clone(),
                        catch_type: catch_type.clone(),
                        is_finally: *is_finally,
                        catches: Arc::from(new_catches),
                        finally: fin_body,
                        is_fault: *is_fault,
                    });
                }

                let handler_block = self.block(handler, loops, switches)?;
                let extra_fin = match finally {
                    Some(extra) => Some(Box::new(self.block(extra, loops, switches)?)),
                    None => None,
                };
                Some(StructuredStatement::Try {
                    body: Box::new(inner),
                    handler: Box::new(handler_block),
                    evidence: evidence.clone(),
                    exception: exception.clone(),
                    catch_type: catch_type.clone(),
                    is_finally: *is_finally,
                    catches: catches.clone(),
                    finally: extra_fin,
                    is_fault: *is_fault,
                })
            }
            other => Some(other.clone()),
        }
    }

    /// 落出体尾的那条路：体尾是一份 F 就拿掉（Covered）；体尾是 if/else 时两臂各自落出，各自要有 F。
    /// 体尾一定转移走（return / throw / 跳转）时没有落出的路。两臂只有一臂带 F 的不是 finally。
    fn tail(&mut self, block: &StructuredStatement) -> Option<(StructuredStatement, bool)> {
        let mut statements = block_statements(block);
        let last = StructuredContinuation::previous_visible(&statements, statements.len() as i32);
        if last < 0 {
            return Some((block.clone(), false));
        }

        if !StructuredContinuation::can_complete_normally(&statements[last as usize]) {
            return Some((block.clone(), true));
        }

        let mut trimmed = statements.clone();
        if self.remove_trailing_copy(&mut trimmed) {
            self.copies += 1;
            return Some((StructuredStatementFactory::block(trimmed), true));
        }

        if let StructuredStatement::If {
            condition,
            then,
            otherwise: Some(otherwise),
            evidence,
        } = &statements[last as usize]
        {
            let condition = condition.clone();
            let then_clone = (**then).clone();
            let otherwise_clone = (**otherwise).clone();
            let evidence = evidence.clone();
            let (then_body, then_covered) = self.tail(&then_clone)?;
            let (else_body, else_covered) = self.tail(&otherwise_clone)?;
            if then_covered != else_covered {
                // 一臂自己转移走（出口前的 F 上面已经拿掉）：它没有落出的路，落出 try 体的只有另一臂，那一臂没带 F 就去 try 后面找。
                let transfer_block = if then_covered {
                    &then_clone
                } else {
                    &otherwise_clone
                };
                return if transfers(transfer_block) {
                    Some((block.clone(), false))
                } else {
                    None
                };
            }

            if !then_covered {
                return Some((block.clone(), false));
            }

            statements[last as usize] = StructuredStatement::If {
                condition,
                then: Box::new(then_body),
                otherwise: Some(Box::new(else_body)),
                evidence,
            };
            return Some((StructuredStatementFactory::block(statements), true));
        }

        Some((block.clone(), false))
    }

    /// 块末尾（跳过不可见语句）是不是任一等价变体 F：是就拿掉。
    fn remove_trailing_copy(&self, statements: &mut Vec<StructuredStatement>) -> bool {
        for expected in self.variants {
            if expected.is_empty() {
                continue;
            }

            let mut positions: Vec<usize> = Vec::with_capacity(expected.len());
            let mut cursor = statements.len() as i32;
            let mut matched = true;
            for index in (0..expected.len()).rev() {
                cursor = StructuredContinuation::previous_visible(statements, cursor);
                if cursor < 0
                    || !self
                        .owner
                        .same_shape(&statements[cursor as usize], &expected[index])
                {
                    matched = false;
                    break;
                }

                positions.push(cursor as usize);
            }

            if matched {
                for position in positions {
                    statements.remove(position);
                }

                return true;
            }
        }

        false
    }

    fn is_exit(&self, statement: &StructuredStatement, loops: i32, switches: i32) -> bool {
        match statement {
            StructuredStatement::Semantic { statement, .. } => {
                matches!(statement.kind, SemanticStatementKind::Return { .. })
            }
            StructuredStatement::Break { .. } => loops == 0 && switches == 0,
            StructuredStatement::Continue { .. } => loops == 0,
            StructuredStatement::Goto { target_label, .. } => {
                !self.inner_labels.contains(target_label.as_ref())
            }
            _ => false,
        }
    }

    /// 返回值在 F 前后都一样：只由常量、F 没赋值的形参和 F 没赋值的局部经无异常纯运算组成。
    fn independent_of_finally(&self, value: &SemanticExpression) -> bool {
        // 迭代器的 `yield break` 写成带标记值的 return：它不返回值。
        if matches!(
            &value.kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                if name.as_ref() == "yield.break" && arguments.is_empty()
        ) {
            return true;
        }
        let value_arc = Arc::new(value.clone());
        CoreWalk::all(Some(&value_arc))
            .iter()
            .all(|expression| match &expression.kind {
                SemanticExpressionKind::Local { id, .. } => !self.assigned_by_finally.contains(id),
                SemanticExpressionKind::Parameter { index, .. } => {
                    !self.assigned_params_by_finally.contains(index)
                }
                SemanticExpressionKind::Constant { .. } => true,
                SemanticExpressionKind::Unary { operator, .. } => !matches!(
                    operator.as_ref(),
                    "cast"
                        | "unbox"
                        | "++"
                        | "--"
                        | "pre_inc"
                        | "post_inc"
                        | "pre_dec"
                        | "post_dec"
                ),
                SemanticExpressionKind::Binary { operator, .. } => {
                    !matches!(operator.as_ref(), "/" | "%" | "/u" | "%u")
                }
                _ => false,
            })
    }
}

fn transfers(block: &StructuredStatement) -> bool {
    let statements = block_statements(block);
    let last = StructuredContinuation::previous_visible(&statements, statements.len() as i32);
    last >= 0 && !StructuredContinuation::can_complete_normally(&statements[last as usize])
}

pub(crate) fn labels(statement: &StructuredStatement) -> HashSet<String> {
    let mut labels: HashSet<String> = HashSet::new();
    visit_labels(statement, &mut labels);
    labels
}

fn visit_labels(node: &StructuredStatement, labels: &mut HashSet<String>) {
    match node {
        StructuredStatement::Label { name, .. } => {
            labels.insert(name.to_string());
        }
        StructuredStatement::Block { statements, .. } => {
            for child in statements.iter() {
                visit_labels(child, labels);
            }
        }
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            visit_labels(then, labels);
            if let Some(otherwise) = otherwise {
                visit_labels(otherwise, labels);
            }
        }
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::For { body, .. }
        | StructuredStatement::ForEach { body, .. }
        | StructuredStatement::Using { body, .. } => {
            visit_labels(body, labels);
        }
        StructuredStatement::Switch { cases, default, .. } => {
            for item in cases.iter() {
                visit_labels(switch_case_body(item), labels);
            }

            visit_labels(default, labels);
        }
        StructuredStatement::Try {
            body,
            handler,
            catches,
            finally,
            ..
        } => {
            visit_labels(body, labels);
            visit_labels(handler, labels);
            if !catches.is_empty() {
                for c in catches.iter() {
                    visit_labels(&c.body, labels);
                }
            }

            if let Some(fin) = finally {
                visit_labels(fin, labels);
            }
        }
        _ => {}
    }
}

fn assigned_locals(statement: &StructuredStatement) -> HashSet<i32> {
    let mut result: HashSet<i32> = HashSet::new();
    for sem in semantics(statement) {
        let writes = SemanticVariableWrites::of(&sem);
        result.extend(writes.locals.iter().copied());
    }

    result
}

fn assigned_parameters(statement: &StructuredStatement) -> HashSet<i32> {
    let mut result: HashSet<i32> = HashSet::new();
    for sem in semantics(statement) {
        let writes = SemanticVariableWrites::of(&sem);
        result.extend(writes.parameters.iter().copied());
    }

    result
}

/// 从 `start` 起连续几句不会抛异常的语句：给局部 / 静态字段 / this 的字段赋常量、局部或形参，
/// 没有调用、没有数组 / 对象访问（那些可能抛）。
fn non_throwing_run(statements: &[StructuredStatement], start: i32) -> i32 {
    let mut count: i32 = 0;
    while (start + count) >= 0
        && ((start + count) as usize) < statements.len()
        && is_non_throwing(&statements[(start + count) as usize])
    {
        count += 1;
    }

    count
}

/// 不会抛的一句：上面那种赋值；或条件只比较常量 / 局部 / 形参、两臂也都是这样的 if
/// （`if (value == -2) _isSupportedCache = false;` 落在 using 体末、最后一次调用之后）。
fn is_non_throwing(statement: &StructuredStatement) -> bool {
    match statement {
        StructuredStatement::Semantic { statement, .. } => match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                is_non_throwing_target(target) && is_non_throwing_value(value)
            }
            _ => false,
        },
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            ..
        } => {
            is_non_throwing_condition(condition)
                && block_statements(then).iter().all(is_non_throwing_arm)
                && (otherwise.is_none()
                    || otherwise.as_ref().is_some_and(|otherwise| {
                        block_statements(otherwise).iter().all(is_non_throwing_arm)
                    }))
        }
        _ => false,
    }
}

fn is_non_throwing_arm(statement: &StructuredStatement) -> bool {
    is_non_throwing(statement) || StructuredContinuation::is_invisible(statement)
}

fn is_non_throwing_condition(condition: &SemanticExpression) -> bool {
    match &condition.kind {
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(
            operator.as_ref(),
            "==" | "!=" | "<" | "<=" | ">" | ">=" | "&&" | "||"
        ) =>
        {
            is_non_throwing_condition(left) && is_non_throwing_condition(right)
        }
        SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => {
            is_non_throwing_condition(operand)
        }
        _ => is_non_throwing_value(condition),
    }
}

/// 常量 / 局部 / 形参、静态字段（类初始化早已做完）、任意接收者的实例字段与数组元素，以及其上的算术和数值转换：
/// 夹在 try 区间与正常路那份 F 之间时不会在这里抛。LSDA 只登记调用点；il2cpp 的空引用 / 越界检查失败时抛出的
/// 是调用（`NullCheck` / `IL2CPP_ARRAY_BOUNDS_CHECK`），那次调用落在 try 的区间里，源码里这次访问本就在
/// try 体里（AdnTokenAdsInfo 构造函数 `lock` 体末的 `adnAdsCount.RvCount = num;`）。
/// 调用、分配、运行时内建、引用转换都可能抛，不算。
fn is_non_throwing_value(value: &SemanticExpression) -> bool {
    let value_arc = Arc::new(value.clone());
    CoreWalk::all(Some(&value_arc))
        .iter()
        .all(|node| match &node.kind {
            SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Field { .. }
            | SemanticExpressionKind::ArrayElement { .. } => true,
            SemanticExpressionKind::Binary { operator, .. } => {
                !matches!(operator.as_ref(), "/" | "%" | "/u" | "%u")
            }
            // ECMA-335 §III.4.6：isinst（C# `as`）永不抛出异常，不匹配时只返回 null；
            // 但 ++/-- 会写状态，从引用/Unknown 拆箱转换可能抛 InvalidCastException/NRE。
            SemanticExpressionKind::Unary { operator, operand } => {
                !matches!(
                    operator.as_ref(),
                    "cast"
                        | "unbox"
                        | "box"
                        | "++"
                        | "--"
                        | "post++"
                        | "post--"
                        | "pre_inc"
                        | "post_inc"
                        | "pre_dec"
                        | "post_dec"
                ) || (operator.as_ref() == "cast"
                    && matches!(
                        node.ty,
                        TypeConstraint::Integer { .. }
                            | TypeConstraint::Float { .. }
                            | TypeConstraint::Enum { .. }
                    )
                    && matches!(
                        operand.ty,
                        TypeConstraint::Integer { .. }
                            | TypeConstraint::Float { .. }
                            | TypeConstraint::Enum { .. }
                    ))
            }
            _ => false,
        })
}

fn is_non_throwing_target(target: &SemanticExpression) -> bool {
    matches!(
        target.kind,
        SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Field { .. }
            | SemanticExpressionKind::ArrayElement { .. }
    ) && is_non_throwing_value(target)
}

impl TryFinallyPass {
    /// `try { …; x = E; } finally { F } return x;` 而 x 别处不用：就是源码 try 里的 `return E;`
    /// （C# 的 return 先求值、再跑 finally、再返回，次序一样）。返回改写后的 try 体，不成返回 null。
    fn try_fold_return(
        &self,
        body: &StructuredStatement,
        statements: &[StructuredStatement],
        next: i32,
    ) -> Option<StructuredStatement> {
        let body_statements = block_statements(body);
        let last = StructuredContinuation::previous_visible(
            &body_statements,
            body_statements.len() as i32,
        );
        if next < 0 || (next as usize) >= statements.len() || last < 0 {
            return None;
        }
        let returning_statement = match &statements[next as usize] {
            StructuredStatement::Semantic { statement, .. } => statement.clone(),
            _ => return None,
        };
        let returned_id = match &returning_statement.kind {
            SemanticStatementKind::Return { value: Some(value) } => local_id(value),
            _ => None,
        };
        let Some(returned_id) = returned_id else {
            return None;
        };
        let assign_statement = match &body_statements[last as usize] {
            StructuredStatement::Semantic { statement, .. } => statement.clone(),
            _ => return None,
        };
        let (assigned_id, value) = match &assign_statement.kind {
            SemanticStatementKind::Assign { target, value } => (local_id(target), value.clone()),
            _ => return None,
        };
        let Some(assigned_id) = assigned_id else {
            return None;
        };
        if assigned_id != returned_id {
            return None;
        }
        let uses = self.uses.as_ref()?;
        if uses.get(&returned_id).copied().unwrap_or(0) != 2 {
            return None;
        }

        let mut new_statements = body_statements.clone();
        new_statements[last as usize] = StructuredStatement::Semantic {
            statement: SemanticStatement {
                kind: SemanticStatementKind::Return { value: Some(value) },
                evidence: returning_statement
                    .evidence
                    .union(&assign_statement.evidence),
            },
            evidence: assign_statement.evidence.clone(),
        };
        Some(StructuredStatementFactory::block(new_statements))
    }

    /// try 后面紧跟的语句是不是 F 的一份副本：逐条按渲染文本比对（忽略 SSA 版本号），
    /// 返回吃掉的语句数，对不上返回 0。
    fn match_trailing_copy(
        &self,
        statements: &[StructuredStatement],
        start: i32,
        finally_body: &StructuredStatement,
        variants: Option<&[Vec<StructuredStatement>]>,
    ) -> i32 {
        let default_variant: Vec<Vec<StructuredStatement>> = vec![
            block_statements(finally_body)
                .into_iter()
                .filter(|item| !StructuredContinuation::is_invisible(item))
                .collect(),
        ];
        let effective_variants: &[Vec<StructuredStatement>] = match variants {
            Some(v) if !v.is_empty() => v,
            _ => &default_variant,
        };
        for expected in effective_variants {
            if expected.is_empty() {
                continue;
            }

            let mut cursor = start;
            let mut matched = true;
            for item in expected {
                while cursor >= 0
                    && (cursor as usize) < statements.len()
                    && StructuredContinuation::is_invisible(&statements[cursor as usize])
                {
                    cursor += 1;
                }

                if cursor < 0
                    || (cursor as usize) >= statements.len()
                    || !self.same_shape(&statements[cursor as usize], item)
                {
                    matched = false;
                    break;
                }

                cursor += 1;
            }

            if matched {
                return cursor - start;
            }
        }

        0
    }
}

impl TryFinallyPass {
    /// 按渲染文本比，忽略局部编号：异常路那份 F 常是同一个变量的另一个 SSA 版本。但寄存器名相同的两颗局部也可能是两个变量
    /// （嵌套 using 里先后放进 x0 的 activity 与 service）：同一位置上编号不同、且有证据是两颗不同的值时不算同一份——
    /// 否则内层 using 正常路上的 `service.Dispose()` 会被当成外层 F `activity.Dispose()` 的副本删掉。
    fn same_shape(&self, left: &StructuredStatement, right: &StructuredStatement) -> bool {
        let left_text = StructuredDump::key(left);
        let right_text = StructuredDump::key(right);
        // 局部按「名字#编号」渲染。同一颗局部（编号相同）在两处可以带着不同的名字——一处还挂着寄存器名 `x19#781`、另一处没有名字 `t#781`
        // （g4 JSONNode.DeepChildren：处理器里 `t#781.Dispose()`，正常路上 `x19#781.Dispose()`）：先连名字一起抹掉比骨架，再逐个比局部。
        if local_token_replace(&left_text) != local_token_replace(&right_text) {
            return false;
        }

        let left_locals = local_token_matches(&left_text);
        let right_locals = local_token_matches(&right_text);
        if left_locals.len() != right_locals.len() {
            return false;
        }

        for index in 0..left_locals.len() {
            let (left_id, right_id) = (left_locals[index].id, right_locals[index].id);
            if left_id != right_id
                && (left_locals[index].name != right_locals[index].name
                    || self.distinct_values(left_id, right_id))
            {
                return false;
            }
        }

        true
    }

    /// 两颗不同局部只有在能证明同源（拷贝链汇到同一根，或同为相同非分配纯表达式的单赋值，或均未在方法内赋值——测试/形参 SSA 副本）时才算同一值；
    /// 任一根存在多次赋值（`Count >= 2`，如不同作用域/循环里的独立局部变量 `t#12` 与 `t#45`）或各持不同表达式/分配时，
    /// 绝不混为一谈而误删活的清理调用。
    fn distinct_values(&self, left: i32, right: i32) -> bool {
        if left == right {
            return false;
        }
        let Some(definitions) = &self.definitions else {
            return false;
        };

        let left_root = self.copy_root(left);
        let right_root = self.copy_root(right);
        if left_root == right_root {
            return false;
        }

        let left_defs = definitions.get(&left_root);
        let right_defs = definitions.get(&right_root);
        let left_count = left_defs.map(|d| d.len()).unwrap_or(0);
        let right_count = right_defs.map(|d| d.len()).unwrap_or(0);
        if left_count >= 2 || right_count >= 2 {
            return true;
        }

        if left_count == 1 && right_count == 1 {
            let left_value = &left_defs.expect("count checked")[0];
            let right_value = &right_defs.expect("count checked")[0];
            return normalize(&render(left_value)) != normalize(&render(right_value))
                || is_allocation(left_value);
        }

        false
    }

    fn copy_root(&self, id_in: i32) -> i32 {
        let mut id = id_in;
        let mut seen: HashSet<i32> = HashSet::new();
        while seen.insert(id) {
            match self.single_definition(id) {
                Some(copied) => {
                    if let SemanticExpressionKind::Local { id: copied_id, .. } = &copied.kind {
                        id = *copied_id;
                    } else {
                        break;
                    }
                }
                None => break,
            }
        }

        id
    }

    fn single_definition(&self, id: i32) -> Option<Arc<SemanticExpression>> {
        let definitions = self.definitions.as_ref()?;
        let values = definitions.get(&id)?;
        if values.len() == 1 {
            Some(values[0].clone())
        } else {
            None
        }
    }
}

fn is_allocation(value: &SemanticExpression) -> bool {
    matches!(value.kind, SemanticExpressionKind::NewObject { .. })
        && matches!(value.ty, TypeConstraint::ManagedReference { .. })
        || matches!(value.kind, SemanticExpressionKind::NewArray { .. })
        || matches!(value.kind, SemanticExpressionKind::Call { .. })
}

fn render(value: &SemanticExpression) -> String {
    StructuredDump::key(&StructuredStatement::Semantic {
        statement: SemanticStatement {
            kind: SemanticStatementKind::Expression {
                value: Arc::new(value.clone()),
            },
            evidence: value.evidence.clone(),
        },
        evidence: value.evidence.clone(),
    })
}

fn normalize(rendered: &str) -> String {
    version_suffix_replace(rendered)
}

fn mentions(statement: &StructuredStatement, local_id_value: i32) -> bool {
    for semantic in semantics(statement) {
        for expression in CoreWalk::all_statement(&semantic) {
            if local_id(&expression) == Some(local_id_value) {
                return true;
            }
        }
    }

    false
}

/// 本文件-local `Semantics`：结构化树里的每一句语义语句（含合成的条件表达式语句）。
/// 与 Wave 0 `StructuredExpressionWalk::semantics` 不同：条件处合成 `SemanticStatement.Expression`，
/// `Try` 处先 `Body` 再 `Handler`（catches 非空时仍含 Handler），原样照 C# 本地函数。
fn semantics(statement: &StructuredStatement) -> Vec<SemanticStatement> {
    let mut output: Vec<SemanticStatement> = Vec::new();
    collect_semantics(statement, &mut output);
    output
}

fn expression_statement(
    value: Arc<SemanticExpression>,
    evidence: &EvidenceSet,
) -> SemanticStatement {
    SemanticStatement {
        kind: SemanticStatementKind::Expression { value },
        evidence: evidence.clone(),
    }
}

fn collect_semantics(statement: &StructuredStatement, output: &mut Vec<SemanticStatement>) {
    match statement {
        StructuredStatement::Semantic { statement, .. } => {
            output.push(statement.clone());
        }
        StructuredStatement::Block { statements, .. } => {
            for child in statements.iter() {
                collect_semantics(child, output);
            }
        }
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } => {
            output.push(expression_statement(condition.clone(), evidence));
            collect_semantics(then, output);
            if let Some(otherwise) = otherwise {
                collect_semantics(otherwise, output);
            }
        }
        StructuredStatement::While {
            condition,
            body,
            evidence,
            ..
        } => {
            output.push(expression_statement(condition.clone(), evidence));
            collect_semantics(body, output);
        }
        StructuredStatement::DoWhile {
            body,
            condition,
            evidence,
            ..
        } => {
            output.push(expression_statement(condition.clone(), evidence));
            collect_semantics(body, output);
        }
        StructuredStatement::For {
            initializer,
            extra_initializers,
            condition,
            iterator,
            extra_iterators,
            body,
            evidence,
        } => {
            output.push(initializer.clone());
            if !extra_initializers.is_empty() {
                for extra in extra_initializers.iter() {
                    output.push(extra.clone());
                }
            }
            output.push(expression_statement(condition.clone(), evidence));
            output.push(iterator.clone());
            if !extra_iterators.is_empty() {
                for extra in extra_iterators.iter() {
                    output.push(extra.clone());
                }
            }
            collect_semantics(body, output);
        }
        StructuredStatement::ForEach {
            collection,
            body,
            evidence,
            ..
        } => {
            output.push(expression_statement(collection.clone(), evidence));
            collect_semantics(body, output);
        }
        StructuredStatement::Using {
            initializer,
            body,
            evidence,
            ..
        } => {
            output.push(expression_statement(initializer.clone(), evidence));
            collect_semantics(body, output);
        }
        StructuredStatement::Switch {
            selector,
            cases,
            default,
            evidence,
        } => {
            output.push(expression_statement(selector.clone(), evidence));
            for item in cases.iter() {
                collect_semantics(switch_case_body(item), output);
            }
            collect_semantics(default, output);
        }
        StructuredStatement::Try {
            body,
            handler,
            catches,
            finally,
            ..
        } => {
            collect_semantics(body, output);
            collect_semantics(handler, output);
            if !catches.is_empty() {
                for clause in catches.iter() {
                    if let Some(filter) = &clause.filter {
                        output.push(expression_statement(filter.clone(), &clause.evidence));
                    }
                    collect_semantics(&clause.body, output);
                }
            }
            if let Some(fin) = finally {
                collect_semantics(fin, output);
            }
        }
        _ => {}
    }
}

// ---- 共享小助手（主文件声明，AsyncFinally 分文件同 crate 使用） ----

/// 块载荷：Block 变体取其语句，否则单元素。C# 各处 `*.Statements` 的 Rust 等价面
/// （Then/Body 等槽位在 Rust 为 `Box<StructuredStatement>`，恒为 Block 形状）。
pub(crate) fn block_statements(statement: &StructuredStatement) -> Vec<StructuredStatement> {
    match statement {
        StructuredStatement::Block { statements, .. } => statements.iter().cloned().collect(),
        other => vec![other.clone()],
    }
}

pub(crate) fn with_block_statements(
    statement: &StructuredStatement,
    statements: Vec<StructuredStatement>,
) -> StructuredStatement {
    match statement {
        StructuredStatement::Block { evidence, .. } => StructuredStatement::Block {
            statements: Arc::from(statements),
            evidence: evidence.clone(),
        },
        _ => StructuredStatementFactory::block(statements),
    }
}

pub(crate) fn local_id(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

pub(crate) fn try_body(guarded: &StructuredStatement) -> &StructuredStatement {
    match guarded {
        StructuredStatement::Try { body, .. } => body,
        other => other,
    }
}

pub(crate) fn try_exception_id(guarded: &StructuredStatement) -> Option<i32> {
    match guarded {
        StructuredStatement::Try {
            exception: Some(exception),
            ..
        } => local_id(exception),
        _ => None,
    }
}

pub(crate) fn try_with_body(
    statement: &StructuredStatement,
    body: StructuredStatement,
) -> StructuredStatement {
    let mut next = statement.clone();
    if let StructuredStatement::Try { body: slot, .. } = &mut next {
        *slot = Box::new(body);
    }
    next
}

pub(crate) fn try_with_handler(
    statement: &StructuredStatement,
    handler: StructuredStatement,
) -> StructuredStatement {
    let mut next = statement.clone();
    if let StructuredStatement::Try { handler: slot, .. } = &mut next {
        *slot = Box::new(handler);
    }
    next
}

pub(crate) fn make_finally_try(
    body: StructuredStatement,
    finally_handler: StructuredStatement,
    evidence: EvidenceSet,
) -> StructuredStatement {
    StructuredStatement::Try {
        body: Box::new(body),
        handler: Box::new(finally_handler),
        evidence,
        exception: None,
        catch_type: None,
        is_finally: true,
        catches: Arc::from(Vec::new()),
        finally: None,
        is_fault: false,
    }
}

pub(crate) fn switch_case_body(case: &StructuredStatement) -> &StructuredStatement {
    match case {
        StructuredStatement::SwitchCase { body, .. } => body,
        other => other,
    }
}

pub(crate) fn switch_case_with_body(
    case: &StructuredStatement,
    body: StructuredStatement,
) -> StructuredStatement {
    let mut next = case.clone();
    if let StructuredStatement::SwitchCase { body: slot, .. } = &mut next {
        *slot = Box::new(body);
    }
    next
}

pub(crate) fn bool_csharp(value: bool) -> &'static str {
    if value { "True" } else { "False" }
}

// ---- LocalToken / VersionSuffix 正则的手工等价（无 regex 依赖） ----

pub(crate) struct LocalTokenMatch {
    name: String,
    id: i32,
}

fn local_token_matches(text: &str) -> Vec<LocalTokenMatch> {
    let chars: Vec<char> = text.chars().collect();
    let mut matches: Vec<LocalTokenMatch> = Vec::new();
    let mut index: usize = 0;
    while index < chars.len() {
        let c = chars[index];
        if c.is_ascii_alphabetic() || c == '_' {
            let start = index;
            let mut end = index + 1;
            while end < chars.len() && (chars[end].is_ascii_alphanumeric() || chars[end] == '_') {
                end += 1;
            }
            if end < chars.len()
                && chars[end] == '#'
                && end + 1 < chars.len()
                && chars[end + 1].is_ascii_digit()
            {
                let mut id_end = end + 1;
                while id_end < chars.len() && chars[id_end].is_ascii_digit() {
                    id_end += 1;
                }
                let id_text: String = chars[end + 1..id_end].iter().collect();
                if let Ok(id) = id_text.parse::<i32>() {
                    matches.push(LocalTokenMatch {
                        name: chars[start..end].iter().collect(),
                        id,
                    });
                }
                index = id_end;
                continue;
            }
            index = start + 1;
            continue;
        }
        index += 1;
    }

    matches
}

fn local_token_replace(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut output = String::new();
    let mut index: usize = 0;
    while index < chars.len() {
        let c = chars[index];
        if c.is_ascii_alphabetic() || c == '_' {
            let start = index;
            let mut end = index + 1;
            while end < chars.len() && (chars[end].is_ascii_alphanumeric() || chars[end] == '_') {
                end += 1;
            }
            if end < chars.len()
                && chars[end] == '#'
                && end + 1 < chars.len()
                && chars[end + 1].is_ascii_digit()
            {
                let mut id_end = end + 1;
                while id_end < chars.len() && chars[id_end].is_ascii_digit() {
                    id_end += 1;
                }
                output.push('#');
                index = id_end;
                continue;
            }
            output.extend(&chars[start..start + 1]);
            index = start + 1;
            continue;
        }
        output.push(c);
        index += 1;
    }

    output
}

fn version_suffix_replace(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut output = String::new();
    let mut index: usize = 0;
    while index < chars.len() {
        if chars[index] == '#' && index + 1 < chars.len() && chars[index + 1].is_ascii_digit() {
            let mut end = index + 1;
            while end < chars.len() && chars[end].is_ascii_digit() {
                end += 1;
            }
            output.push('#');
            index = end;
            continue;
        }
        output.push(chars[index]);
        index += 1;
    }

    output
}
