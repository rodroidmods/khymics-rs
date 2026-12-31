//! Port of `Khymics.Decompiler/Structuring/StructuredLoopCounterPass.cs` (1226 lines):
//! LLVM 改写过的循环计数器写回一个计数器，后面的 do-while / for 识别才认得。循环旋转、LFTR、LSR 留下的都是同一件事的不同写法：
//! 每圈各走一个常数步长的几个局部（归纳变量）彼此是仿射关系，源码只有一个。这里按仿射式算，不按外形：
//! - 头部步进：`i = -1; while (true) { i++; if (i >= n) break; B }` 是 `for (i = 0; i < n; i++) B`。
//! - 第二计数器：`j = n; i = 0; do { B(i); i++; j--; } while (j != 0)`，条件里的 j 换成同一时刻的 i。
//! - 下一值拷贝：`do { t = i - 3; B; i++; } while (t < n)`，读 t 换成同一时刻的 i。
//! - 条件前的纯读：`do { B; m = this.count; i++; } while (i < m)`，读挪进条件。
//! - Max 上界：i 从 c 起往上走，`i < Max(c, n)` 恒等于 `i < n`（SCEV 算出来的圈数）。
//!
//! 不看名字、类型或方法。循环里有标签 / goto（别处带着别的值跳进来）或 lambda 读写这些局部时不动。
//!
//! NOTE(port): C# 的 `StructuredEntryTestedDoWhilePass.Children` / `WritesOf` 所在
//! pass 尚未移植到 Rust；此处按原式转写为本文件私有等价面 `entry_children_*` /
//! `writes_of`（含 `Writes` 记录面），待该 pass 落地后可归位。`ValueFunctionTemplates.IsMath`
//! 已有移植面（`value_function_templates::ValueFunctionTemplates::is_math`）。
//! NOTE(port): C# `ReferenceEquals(current, statement)` 的变更判定在 Rust 值语义下以
//! 结构相等（`current != *statement`）表达；重写产物与原句结构相同时输出本就相同。

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    ConstValue, ManagedArrayType, SemanticAbi, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap, SemanticExpressionWalk, SemanticStatement, SemanticStatementKind,
    Signedness, TypeConstraint,
};

use crate::semantics::inlined_accessors::InlinedAccessorPurity;
use crate::semantics::semantic_constants::SemanticConstants;

use super::flow_equivalence::StructuralEquality;
use super::structured_ast::StructuredStatement;
use super::structured_blocks::StructuredBlocks;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_liveness::StructuredLiveness;
use super::structured_local_writes::StructuredLocalWrites;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};
use super::value_function_templates::ValueFunctionTemplates;

/// C# `StructuredLoopCounterPass`（`IStructuredResugaringPass`，非 `IControlFlowRewrite`）。
pub struct StructuredLoopCounterPass;

impl IStructuredResugaringPass for StructuredLoopCounterPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let mut captured: HashSet<i32> = HashSet::new();
        for expression in StructuredExpressionWalk::all(&body) {
            if matches!(expression.kind, SemanticExpressionKind::Lambda { .. }) {
                for node in SemanticExpressionWalk::all(Some(&expression)) {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        captured.insert(*id);
                    }
                }
            }
        }
        // 异常处理块里提到的局部：调用抛出时它们的值要是机器码那一刻的（步进下沉不碰它们）。
        let in_handlers = handler_locals(&body);
        let counts = StructuredExpressionWalk::count_locals(&body);
        let liveness = StructuredLiveness::new(&body);
        let mut rewriter = Rewriter {
            liveness,
            captured,
            counts,
            in_handlers,
            after: Vec::new(),
        };
        Box::new(rewriter.block(&body))
    }
}

/// C# `HandlerLocals`。
fn handler_locals(body: &StructuredStatement) -> HashSet<i32> {
    fn walk(current: &StructuredStatement, found: &mut HashSet<i32>) {
        if let StructuredStatement::Try {
            handler,
            exception,
            ..
        } = current
        {
            if let Some(exception) = exception {
                for local in SemanticExpressionWalk::all(Some(exception)) {
                    if let SemanticExpressionKind::Local { id, .. } = &local.kind {
                        found.insert(*id);
                    }
                }
            }
            for clause in current.try_all_catches().iter() {
                if let Some(exception) = &clause.exception {
                    for local in SemanticExpressionWalk::all(Some(exception)) {
                        if let SemanticExpressionKind::Local { id, .. } = &local.kind {
                            found.insert(*id);
                        }
                    }
                }
                if let Some(filter) = &clause.filter {
                    for local in SemanticExpressionWalk::all(Some(filter)) {
                        if let SemanticExpressionKind::Local { id, .. } = &local.kind {
                            found.insert(*id);
                        }
                    }
                }
            }
            for handler_block in current
                .try_all_catches()
                .iter()
                .map(|clause| clause.body.as_ref())
                .chain(std::iter::once(handler.as_ref()))
                .chain(current.try_effective_finally().as_deref())
            {
                for local in StructuredExpressionWalk::all(handler_block) {
                    if let SemanticExpressionKind::Local { id, .. } = &local.kind {
                        found.insert(*id);
                    }
                }
            }
        }

        if let StructuredStatement::Block { .. } = current {
            for item in block_statements(current) {
                walk(item, found);
            }
            return;
        }

        for child in StructuredBlocks::children(current) {
            walk(&child, found);
        }
    }

    let mut found = HashSet::new();
    walk(body, &mut found);
    found
}

/// 块里每圈在循环体顶层走一次的局部：`x = x + Step`，体里别处不写它。
#[derive(Clone)]
struct Counter {
    local: Arc<SemanticExpression>,
    step: i64,
    index: usize,
}

const ROUNDS: usize = 8;

struct Rewriter<'a> {
    liveness: StructuredLiveness<'a>,
    captured: HashSet<i32>,
    counts: IndexMap<i32, i32>,
    in_handlers: HashSet<i32>,
    /// 循环改写挪到循环之后的语句：循环只从条件离开时，那一刻读到的值和循环后再算一次相同。
    after: Vec<StructuredStatement>,
}

impl<'a> Rewriter<'a> {
    fn block(&mut self, block: &StructuredStatement) -> StructuredStatement {
        let mut output: Vec<StructuredStatement> =
            Vec::with_capacity(block_statements(block).len());
        let mut changed = false;
        for statement in block_statements(block) {
            let nested = self.nested(statement);
            self.after.clear();
            let current = self.apply_loop(nested, statement, &mut output);
            // NOTE(port): C# `!ReferenceEquals(current, statement)`，见文件头 NOTE。
            changed |= current != *statement;
            output.push(current);
            if !self.after.is_empty() {
                let after: Vec<StructuredStatement> = self.after.clone();
                output.extend(after);
                changed = true;
            }
        }

        if changed || output.len() != block_statements(block).len() {
            with_block_statements(block, output)
        } else {
            block.clone()
        }
    }

    fn nested(&mut self, statement: &StructuredStatement) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => self.block(statement),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(self.block(then)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(self.block(otherwise))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition, body, ..
            } => {
                let rewritten_body = self.block(body);
                StructuredStatement::While {
                    condition: condition.clone(),
                    body: Box::new(rewritten_body),
                    evidence: statement.evidence().clone(),
                }
            }
            StructuredStatement::DoWhile {
                body, condition, ..
            } => {
                let rewritten_body = self.block(body);
                StructuredStatement::DoWhile {
                    body: Box::new(rewritten_body),
                    condition: condition.clone(),
                    evidence: statement.evidence().clone(),
                }
            }
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                extra_initializers,
                extra_iterators,
                ..
            } => {
                let rewritten_body = self.block(body);
                StructuredStatement::For {
                    initializer: initializer.clone(),
                    condition: condition.clone(),
                    iterator: iterator.clone(),
                    body: Box::new(rewritten_body),
                    evidence: statement.evidence().clone(),
                    extra_initializers: extra_initializers.clone(),
                    extra_iterators: extra_iterators.clone(),
                }
            }
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                typed_item,
                ..
            } => {
                let rewritten_body = self.block(body);
                StructuredStatement::ForEach {
                    item: item.clone(),
                    collection: collection.clone(),
                    body: Box::new(rewritten_body),
                    evidence: statement.evidence().clone(),
                    typed_item: *typed_item,
                }
            }
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                is_lock,
                ..
            } => {
                let rewritten_body = self.block(body);
                StructuredStatement::Using {
                    resource: resource.clone(),
                    initializer: initializer.clone(),
                    body: Box::new(rewritten_body),
                    evidence: statement.evidence().clone(),
                    is_lock: *is_lock,
                }
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                let rewritten_cases: Vec<StructuredStatement> = cases
                    .iter()
                    .map(|case| {
                        let StructuredStatement::SwitchCase {
                            matches,
                            body,
                            evidence,
                            includes_default,
                        } = case
                        else {
                            return case.clone();
                        };
                        let rewritten_body = self.block(body);
                        StructuredStatement::SwitchCase {
                            matches: matches.clone(),
                            body: Box::new(rewritten_body),
                            evidence: evidence.clone(),
                            includes_default: *includes_default,
                        }
                    })
                    .collect();
                let rewritten_default = self.block(default);
                StructuredStatement::Switch {
                    selector: selector.clone(),
                    cases: Arc::from(rewritten_cases),
                    default: Box::new(rewritten_default),
                    evidence: statement.evidence().clone(),
                }
            }
            StructuredStatement::Try {
                body,
                handler,
                exception,
                catch_type,
                is_finally,
                catches,
                finally,
                is_fault,
                ..
            } => {
                let rewritten_body = self.block(body);
                let rewritten_handler = self.block(handler);
                StructuredStatement::Try {
                    body: Box::new(rewritten_body),
                    handler: Box::new(rewritten_handler),
                    evidence: statement.evidence().clone(),
                    exception: exception.clone(),
                    catch_type: catch_type.clone(),
                    is_finally: *is_finally,
                    catches: catches.clone(),
                    finally: finally.clone(),
                    is_fault: *is_fault,
                }
            }
            _ => statement.clone(),
        }
    }

    fn apply_loop(
        &mut self,
        mut current: StructuredStatement,
        original: &StructuredStatement,
        output: &mut Vec<StructuredStatement>,
    ) -> StructuredStatement {
        for _round in 0..ROUNDS {
            let next: Option<StructuredStatement> = match &current {
                StructuredStatement::While { condition, .. } if is_true_constant(condition) => self
                    .redundant_restore(&current)
                    .or_else(|| self.sink_step(&current))
                    .or_else(|| self.head_step(&current, original, output))
                    .or_else(|| self.two_trip(&current, original, output)),
                StructuredStatement::While {
                    condition, body, ..
                } => {
                    let condition = condition.clone();
                    let body = (**body).clone();
                    self.redundant_restore(&current)
                        .or_else(|| self.sink_step(&current))
                        .or_else(|| {
                            self.second_counter(&current, &condition, &body, original, output)
                        })
                }
                StructuredStatement::DoWhile {
                    condition, body, ..
                } => {
                    let condition = condition.clone();
                    let body = (**body).clone();
                    self.redundant_restore(&current)
                        .or_else(|| self.sink_step(&current))
                        .or_else(|| self.copy_back(&current))
                        .or_else(|| self.next_value(&current, original))
                        .or_else(|| self.condition_read(&current, original))
                        .or_else(|| {
                            self.second_counter(&current, &condition, &body, original, output)
                        })
                }
                StructuredStatement::For { .. } => self
                    .max_bound(&current, output)
                    .or_else(|| self.for_second_counter(&current, original, output)),
                _ => None,
            };
            let Some(next) = next else {
                break;
            };
            current = next;
        }

        current
    }

    /// 离开循环之后还读得到这个局部：落出循环之后，或者循环里 goto 去的标签处。
    fn live_on_exit(&self, original: &StructuredStatement, id: i32) -> bool {
        self.liveness.live_after(original, id)
            || gotos(&entry_children_refs(original))
                .iter()
                .any(|target| self.liveness.live_at_label(target, id))
    }

    /// 循环只从条件离开（return 不算，局部在那条路上没人读）。
    fn leaves_only_by_condition(statements: &[StructuredStatement]) -> bool {
        let refs: Vec<&StructuredStatement> = statements.iter().collect();
        !has_own_break(&refs) && gotos(&refs).is_empty()
    }

    /// 头部步进：循环体以「步进 + 出口」开头，步进挪到 for 的迭代位，初值先走一步。
    fn head_step(
        &mut self,
        loop_stmt: &StructuredStatement,
        original: &StructuredStatement,
        output: &mut Vec<StructuredStatement>,
    ) -> Option<StructuredStatement> {
        let StructuredStatement::While { body, .. } = loop_stmt else {
            return None;
        };
        let statements: Vec<StructuredStatement> = block_statements(body).to_vec();
        let (counter, step_stmt) = match statements.first() {
            Some(StructuredStatement::Semantic {
                statement: semantic,
                ..
            }) => {
                let (target, _value) = assign_parts_semantic(semantic)?;
                let counter = local_of(&target)?;
                (counter, semantic.clone())
            }
            _ => return None,
        };
        if self.captured.contains(&local_id(&counter)?)
            || !is_integer(&counter)
            || step_of(
                assign_value(&step_stmt).expect("guard 已确认 Assign"),
                local_id(&counter)?,
            )
            .is_none()
        {
            return None;
        }
        let counter_id = local_id(&counter)?;
        let step_value = assign_value(&step_stmt)
            .expect("guard 已确认 Assign")
            .clone();
        let delta = step_of(&step_value, counter_id)?;

        // 步进和出口之间可以夹着条件要用的纯读（`i++; n = list.Count; if (i >= n) break;`）：读挪进条件，循环后要用时再读一次。
        let mut test_at = 1usize;
        while test_at < statements.len() {
            let is_pure_assign = matches!(
                &statements[test_at],
                StructuredStatement::Semantic { statement, .. }
                    if assign_parts_semantic(statement)
                        .is_some_and(|(target, value)| local_of(&target).is_some() && is_pure_read(&value))
            );
            if !is_pure_assign {
                break;
            }
            test_at += 1;
        }

        if test_at >= statements.len() {
            return None;
        }
        let exit_condition = match &statements[test_at] {
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } if otherwise.is_none()
                && block_statements(then).len() == 1
                && matches!(block_statements(then)[0], StructuredStatement::Break { .. }) =>
            {
                condition.clone()
            }
            _ => return None,
        };

        let rest: Vec<StructuredStatement> = statements[test_at + 1..].to_vec();
        if has_labels(&refs_of(&rest))
            || rest
                .iter()
                .any(|statement| StructuredLocalWrites::writes(statement, counter_id))
            || (test_at > 1 && has_side_effects(&exit_condition))
        {
            return None;
        }
        let (index, initial) = last_write(output, counter_id)?;
        let start = Affine::of(&initial)?;
        if !start.is_constant() && index != output.len() - 1 {
            return None;
        }

        let mut test = exit_condition;
        let mut after: Vec<StructuredStatement> = Vec::new();
        for position in (1..test_at).rev() {
            let (copy, value) = match &statements[position] {
                StructuredStatement::Semantic {
                    statement: semantic,
                    ..
                } => {
                    let (target, value) = assign_parts_semantic(semantic)?;
                    (local_of(&target)?, value)
                }
                _ => return None,
            };
            let copy_id = local_id(&copy)?;
            let intervening = StructuredStatementFactory::block(
                statements[position + 1..test_at].to_vec(),
            );
            let intervening_writes = writes_of(&intervening);
            if self.captured.contains(&copy_id)
                || rest
                    .iter()
                    .any(|statement| StructuredLiveness::mentions(statement, copy_id))
                || (self.live_on_exit(original, copy_id) && !Self::leaves_only_by_condition(&rest))
                || !in_unconditional_single_read(&test, copy_id)
                || (has_memory_read(&value)
                    && (intervening_writes.memory
                        || SemanticExpressionWalk::all(Some(&value))
                            .iter()
                            .filter_map(|node| local_id(node))
                            .any(|id| intervening_writes.locals.contains(&id))))
            {
                return None;
            }

            let replacement = value.clone();
            test = SemanticExpressionMap::map(test, &|node: Arc<SemanticExpression>| {
                if local_id(&node) == Some(copy_id) {
                    replacement.clone()
                } else {
                    node
                }
            });
            if self.live_on_exit(original, copy_id) {
                after.insert(0, statements[position].clone());
            }
        }

        let raw_first = start.try_plus(&Affine::constant(delta))?;
        self.after.extend(after);

        let evidence = loop_stmt.evidence().clone();
        let first = raw_first.wrapped_to(&counter.ty);
        let body_block = with_block_statements(body, rest.clone());
        output.remove(index);
        let zero_test = match &test.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "==" | "<=") => {
                peel(left).and_then(|peeled| local_id(peeled)) == Some(counter_id)
                    && SemanticConstants::try_int64(right) == Some(0)
            }
            _ => false,
        };
        // 计数器只用来数圈：从 0 往上数（源码的 for (int i = 0; i < 5; i++)，LSR 才把它倒过来）。
        if delta == -1
            && !matches!(
                counter.ty,
                TypeConstraint::Integer {
                    signedness: Signedness::Unsigned,
                    ..
                }
            )
            && first.is_constant()
            && first.offset > 0
            && zero_test
            && !rest
                .iter()
                .any(|statement| StructuredLiveness::mentions(statement, counter_id))
            && !self.live_on_exit(original, counter_id)
        {
            let zero_ty = test.ty.clone();
            return Some(StructuredStatement::For {
                initializer: with_assign_value(&step_stmt, const_expr(0, &counter.ty, &evidence)),
                condition: binary_expr(
                    "<",
                    counter.clone(),
                    const_expr(first.offset, &counter.ty, &evidence),
                    &zero_ty,
                    &evidence,
                ),
                iterator: with_assign_value(
                    &step_stmt,
                    binary_expr(
                        "+",
                        counter.clone(),
                        const_expr(1, &counter.ty, &evidence),
                        &counter.ty,
                        &evidence,
                    ),
                ),
                body: Box::new(body_block),
                evidence,
                extra_initializers: Arc::from(Vec::<SemanticStatement>::new()),
                extra_iterators: Arc::from(Vec::<SemanticStatement>::new()),
            });
        }

        Some(StructuredStatement::For {
            initializer: with_assign_value(&step_stmt, first.build(&counter.ty, &evidence)),
            condition: StructuredStatementFactory::negate(&test),
            iterator: step_stmt,
            body: Box::new(body_block),
            evidence,
            extra_initializers: Arc::from(Vec::<SemanticStatement>::new()),
            extra_iterators: Arc::from(Vec::<SemanticStatement>::new()),
        })
    }

    /// 两趟的计数循环：LLVM 把只取 c、c+1 两个值的计数器换成「是不是第一趟」的布尔标志
    /// 写回 `for (i = c; i < c + 2; i++) B`，f 的初值随之去掉。
    fn two_trip(
        &mut self,
        loop_stmt: &StructuredStatement,
        original: &StructuredStatement,
        output: &mut Vec<StructuredStatement>,
    ) -> Option<StructuredStatement> {
        let StructuredStatement::While { body, .. } = loop_stmt else {
            return None;
        };
        let statements: Vec<StructuredStatement> = block_statements(body).to_vec();
        // 回边也可能还是 `if (f) { 回边; continue; } else break;` 的形（体尾的 continue 还没收）。
        let mut parsed: Option<(
            Vec<StructuredStatement>,
            Arc<SemanticExpression>,
            StructuredStatement,
            StructuredStatement,
        )> = None;
        if statements.len() >= 3 {
            let exit = &statements[statements.len() - 3];
            if let StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } = exit
                && otherwise.is_none()
                && block_statements(then).len() == 1
                && matches!(block_statements(then)[0], StructuredStatement::Break { .. })
                && let Some(tested) = first_pass(condition)
            {
                parsed = Some((
                    statements[..statements.len() - 3].to_vec(),
                    tested,
                    statements[statements.len() - 2].clone(),
                    statements[statements.len() - 1].clone(),
                ));
            }
        }
        if parsed.is_none() && !statements.is_empty() {
            let tail = &statements[statements.len() - 1];
            if let StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } = tail
                && let Some(tested) = local_of(condition)
                && block_statements(then).len() == 3
                && matches!(
                    block_statements(then)[2],
                    StructuredStatement::Continue { .. }
                )
                && otherwise.as_ref().is_some_and(|otherwise| {
                    block_statements(otherwise).len() == 1
                        && matches!(
                            block_statements(otherwise)[0],
                            StructuredStatement::Break { .. }
                        )
                })
            {
                parsed = Some((
                    statements[..statements.len() - 1].to_vec(),
                    tested,
                    block_statements(then)[0].clone(),
                    block_statements(then)[1].clone(),
                ));
            }
        }
        let (head, flag, latch_a, latch_b) = parsed?;
        let flag_id = local_id(&flag)?;
        let (counter, second) = latch(&latch_a, &latch_b, flag_id)?;
        let counter_id = local_id(&counter)?;
        if self.captured.contains(&flag_id)
            || self.captured.contains(&counter_id)
            || !is_integer(&counter)
            || has_own_break(&refs_of(&head))
            || has_own_continue(&refs_of(&head))
            || has_labels(&refs_of(&head))
            || head.iter().any(|statement| {
                StructuredLocalWrites::writes(statement, flag_id)
                    || StructuredLocalWrites::writes(statement, counter_id)
                    || StructuredLiveness::mentions(statement, flag_id)
            })
            || self.live_on_exit(original, counter_id)
            || self.live_on_exit(original, flag_id)
            || self.counts.get(&flag_id).copied().unwrap_or(0) != 3
        {
            return None;
        }
        let (flag_index, flag_start) = last_write(output, flag_id)?;
        if !is_true_value(&flag_start) {
            return None;
        }
        let (counter_index, counter_start) = last_write(output, counter_id)?;
        let from = SemanticConstants::try_int64(&counter_start)?;
        if second != from.wrapping_add(1) {
            return None;
        }

        let evidence = loop_stmt.evidence().clone();
        let init = output[counter_index].clone();
        output.remove(flag_index.max(counter_index));
        output.remove(flag_index.min(counter_index));
        let initializer = match &init {
            StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign { .. },
                        ..
                    },
                ..
            } => semantic_of(&init).expect("guard 已确认 Semantic").clone(),
            _ => SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: counter.clone(),
                    value: counter_start,
                },
                evidence: evidence.clone(),
            },
        };
        let until_ty = TypeConstraint::Integer {
            width: 1,
            signedness: Signedness::Unsigned,
            evidence: evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        };
        Some(StructuredStatement::For {
            initializer,
            condition: binary_expr(
                "<",
                counter.clone(),
                const_expr(from.wrapping_add(2), &counter.ty, &evidence),
                &until_ty,
                &evidence,
            ),
            iterator: SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: counter.clone(),
                    value: binary_expr(
                        "+",
                        counter.clone(),
                        const_expr(1, &counter.ty, &evidence),
                        &counter.ty,
                        &evidence,
                    ),
                },
                evidence: evidence.clone(),
            },
            body: Box::new(with_block_statements(body, head)),
            evidence,
            extra_initializers: Arc::from(Vec::<SemanticStatement>::new()),
            extra_iterators: Arc::from(Vec::<SemanticStatement>::new()),
        })
    }

    /// 第二计数器：条件里的 j 换成同一时刻的 i。
    fn second_counter(
        &mut self,
        loop_stmt: &StructuredStatement,
        condition: &Arc<SemanticExpression>,
        body: &StructuredStatement,
        original: &StructuredStatement,
        output: &mut Vec<StructuredStatement>,
    ) -> Option<StructuredStatement> {
        let test = match &condition.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "!=" | "<" | "<=" | ">" | ">=") => {
                (operator.to_string(), left.clone(), right.clone())
            }
            _ => return None,
        };
        let body_statements: Vec<StructuredStatement> = block_statements(body).to_vec();
        if has_labels(&refs_of(&body_statements)) || has_own_continue(&refs_of(&body_statements)) {
            return None;
        }

        let counters = self.counters(body);
        if counters.len() < 2 {
            return None;
        }

        let candidates = [
            (test.1.clone(), test.2.clone(), test.0.clone()),
            (test.2.clone(), test.1.clone(), flip(&test.0)),
        ];
        for (side, bound, op) in candidates {
            let Some(tested) = peel_arc_local(&side) else {
                continue;
            };
            let tested_id = local_id(&tested).expect("guard 已确认 Local");
            let Some(second) = counters.get(&tested_id).cloned() else {
                continue;
            };
            if mentions_expr(&bound, tested_id)
                || body_statements
                    .iter()
                    .enumerate()
                    .filter(|(position, _)| *position != second.index)
                    .any(|(_, statement)| StructuredLiveness::mentions(statement, tested_id))
                || self.live_on_exit(original, tested_id)
            {
                continue;
            }
            let Some(limit) = Affine::of(&bound) else {
                continue;
            };
            let Some((second_index, second_start)) = last_write(output, tested_id) else {
                continue;
            };

            let mut firsts: Vec<Counter> = counters
                .values()
                .filter(|counter| local_id(&counter.local) != Some(tested_id))
                .cloned()
                .collect();
            // OrderBy(Math.Abs(counter.Step))：稳定排序保持字典插入序。
            firsts.sort_by_key(|counter| {
                if counter.step == i64::MIN {
                    u64::MAX
                } else {
                    counter.step.unsigned_abs()
                }
            });
            for first in firsts {
                let first_id = local_id(&first.local).expect("counters 恒为 Local");
                if second.step == 1
                    && matches!(
                        tested.ty,
                        TypeConstraint::Integer {
                            width: 32,
                            signedness,
                            ..
                        } if signedness != Signedness::Unsigned
                    )
                    && matches!(
                        first.local.ty,
                        TypeConstraint::Integer { width: 64, .. }
                    )
                    && (first.step == i64::MIN || first.step.unsigned_abs() > 1)
                {
                    continue;
                }
                if mentions_expr(&bound, first_id) || mentions_expr(&second_start, first_id) {
                    continue;
                }
                let Some((first_index, first_start)) = last_write(output, first_id) else {
                    continue;
                };
                let Some(from) = Affine::of(&first_start) else {
                    continue;
                };
                if !stable(&from, output, first_index, loop_stmt) {
                    continue;
                }

                // j0 读的东西到循环结束都不变：代入；否则 j 留作循环外读好的上界。
                let second_affine = Affine::of(&second_start);
                let inlined = second_affine
                    .as_ref()
                    .is_some_and(|value| stable(value, output, second_index, loop_stmt));
                let origin = if inlined {
                    second_affine.expect("inlined 时必有仿射式")
                } else {
                    Affine::atom(&tested)
                };
                let Some(steps) = limit
                    .clone()
                    .try_minus(&origin)
                    .and_then(|value| value.try_times(first.step))
                    .and_then(|value| value.divided_by(second.step))
                else {
                    continue;
                };
                let Some(new_bound) = from.try_plus(&steps) else {
                    continue;
                };
                if !fits_counter_bound(&first.local.ty, &new_bound) {
                    continue;
                }

                let mut relation = if second.step < 0 {
                    flip(&op)
                } else {
                    op.clone()
                };
                if first.step < 0 {
                    relation = flip(&relation);
                }
                let rewritten = Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: Arc::from(relation),
                        left: first.local.clone(),
                        right: new_bound.build(&first.local.ty, &condition.evidence),
                    },
                    ty: condition.ty.clone(),
                    evidence: condition.evidence.clone(),
                });
                let mut kept_statements = body_statements.clone();
                kept_statements.remove(second.index);
                let kept = with_block_statements(body, kept_statements);
                if inlined {
                    output.remove(second_index);
                    remove_declaration(output, tested_id);
                }

                return match loop_stmt {
                    StructuredStatement::DoWhile { .. } => {
                        let mut rewritten_loop = loop_stmt.clone();
                        if let StructuredStatement::DoWhile {
                            body: slot,
                            condition: cond_slot,
                            ..
                        } = &mut rewritten_loop
                        {
                            **slot = kept;
                            *cond_slot = rewritten;
                        }
                        Some(rewritten_loop)
                    }
                    StructuredStatement::While { .. } => {
                        let mut rewritten_loop = loop_stmt.clone();
                        if let StructuredStatement::While {
                            condition: cond_slot,
                            body: slot,
                            ..
                        } = &mut rewritten_loop
                        {
                            *cond_slot = rewritten;
                            **slot = kept;
                        }
                        Some(rewritten_loop)
                    }
                    _ => None,
                };
            }
        }

        None
    }

    /// 第二计数器已经被收成 for 的计数器：换成 i 当 for 的计数器。
    fn for_second_counter(
        &mut self,
        loop_stmt: &StructuredStatement,
        original: &StructuredStatement,
        output: &mut Vec<StructuredStatement>,
    ) -> Option<StructuredStatement> {
        let StructuredStatement::For {
            initializer,
            condition,
            iterator,
            body,
            ..
        } = loop_stmt
        else {
            return None;
        };
        let (tested, start) = assign_parts_semantic(initializer)?;
        let tested = local_of(&tested)?;
        let _ = start;
        let iterator_value = assign_value(iterator)?;
        let tested_id = local_id(&tested)?;
        if step_of(iterator_value, tested_id).is_none()
            || self.captured.contains(&tested_id)
            || StructuredLiveness::mentions(body, tested_id)
            || self.live_on_exit(original, tested_id)
        {
            return None;
        }

        // 把初值摊回块里、步进放回循环体末尾，就是 while 形的第二计数器；只有换得成才算数。
        let mut extended: Vec<StructuredStatement> = output.clone();
        extended.push(StructuredStatement::Semantic {
            statement: initializer.clone(),
            evidence: loop_stmt.evidence().clone(),
        });
        let mut extended_body_statements = block_statements(body).to_vec();
        extended_body_statements.push(StructuredStatement::Semantic {
            statement: iterator.clone(),
            evidence: loop_stmt.evidence().clone(),
        });
        let extended_body = with_block_statements(body, extended_body_statements);
        let synthetic_while = StructuredStatement::While {
            condition: condition.clone(),
            body: Box::new(extended_body.clone()),
            evidence: loop_stmt.evidence().clone(),
        };
        let result = self.second_counter(
            &synthetic_while,
            condition,
            &extended_body,
            original,
            &mut extended,
        )?;
        let (first, new_condition, kept) = match &result {
            StructuredStatement::While {
                condition: rewritten,
                body: kept_body,
                ..
            } => match &rewritten.kind {
                SemanticExpressionKind::Binary { left, .. } => {
                    (local_of(left)?, rewritten.clone(), (**kept_body).clone())
                }
                _ => return None,
            },
            _ => return None,
        };
        let first_id = local_id(&first)?;

        // 新计数器的步进从体里提到 for 的迭代位，初值也提上来。
        let kept_statements = block_statements(&kept);
        let position = kept_statements.iter().position(|statement| {
            assign_parts(statement).is_some_and(|(target, value)| {
                local_id(&target) == Some(first_id) && step_of(&value, first_id).is_some()
            })
        });
        let position = position?;
        if position != kept_statements.len() - 1 {
            return None;
        }
        let iterator_stmt = match semantic_of(&kept_statements[position]) {
            Some(semantic) if matches!(semantic.kind, SemanticStatementKind::Assign { .. }) => {
                semantic.clone()
            }
            _ => return None,
        };
        let (index, _initial) = last_write(&extended, first_id)?;
        let initializer_stmt = match semantic_of(&extended[index]) {
            Some(semantic) if matches!(semantic.kind, SemanticStatementKind::Assign { .. }) => {
                semantic.clone()
            }
            _ => return None,
        };

        extended.remove(index);
        *output = extended;
        let mut final_statements = kept_statements.to_vec();
        final_statements.remove(position);
        // j 的初值没有代入时它还留作上界：留在块里。
        Some(StructuredStatement::For {
            initializer: initializer_stmt,
            condition: new_condition,
            iterator: iterator_stmt,
            body: Box::new(with_block_statements(&kept, final_statements)),
            evidence: loop_stmt.evidence().clone(),
            extra_initializers: Arc::from(Vec::<SemanticStatement>::new()),
            extra_iterators: Arc::from(Vec::<SemanticStatement>::new()),
        })
    }

    /// `t = x + d; …; x = t + s;`：写回的就是一次步进 `x = x + (d + s)`（中间没有别的写 x、t）。
    fn copy_back(&mut self, loop_stmt: &StructuredStatement) -> Option<StructuredStatement> {
        let StructuredStatement::DoWhile { body, .. } = loop_stmt else {
            return None;
        };
        let mut statements: Vec<StructuredStatement> = block_statements(body).to_vec();
        for index in 0..statements.len() {
            let (counter, value, assign_stmt, semantic_stmt) = match &statements[index] {
                StructuredStatement::Semantic {
                    statement: semantic,
                    ..
                } => {
                    let Some((target, value)) = assign_parts_semantic(semantic) else {
                        continue;
                    };
                    let Some(counter) = local_of(&target) else {
                        continue;
                    };
                    (counter, value, semantic.clone(), statements[index].clone())
                }
                _ => continue,
            };
            if !is_integer(&counter) {
                continue;
            }
            let Some((copy, tail)) = copy_plus(&value) else {
                continue;
            };
            let counter_id = local_id(&counter)?;
            let copy_id = local_id(&copy)?;
            if copy_id == counter_id
                || self.captured.contains(&counter_id)
                || self.captured.contains(&copy_id)
            {
                continue;
            }

            let mut found: Option<SemanticStatement> = None;
            for earlier in (0..index).rev() {
                let earlier_assign = match &statements[earlier] {
                    StructuredStatement::Semantic {
                        statement: semantic,
                        ..
                    } => assign_parts_semantic(semantic),
                    _ => None,
                };
                if let Some((target, next)) = earlier_assign.clone()
                    && local_id(&target) == Some(copy_id)
                {
                    let head =
                        if peel(&next).and_then(|peeled| local_id(peeled)) == Some(counter_id) {
                            Some(0)
                        } else {
                            step_of(&next, counter_id)
                        };
                    if let Some(head) = head {
                        let delta = head.wrapping_add(tail);
                        if delta != 0
                            && !statements
                                .iter()
                                .enumerate()
                                .filter(|(position, _)| *position != index)
                                .any(|(_, statement)| {
                                    StructuredLocalWrites::writes(statement, counter_id)
                                })
                        {
                            found = Some(with_assign_value(
                                &assign_stmt,
                                binary_expr(
                                    "+",
                                    counter.clone(),
                                    const_expr(delta, &counter.ty, &assign_stmt.evidence),
                                    &counter.ty,
                                    &assign_stmt.evidence,
                                ),
                            ));
                            break;
                        }
                    }
                }

                if StructuredLocalWrites::writes(&statements[earlier], copy_id) {
                    break;
                }
            }
            if let Some(stepped) = found {
                let evidence = semantic_stmt.evidence().clone();
                statements[index] = StructuredStatement::Semantic {
                    statement: stepped,
                    evidence,
                };
                let mut rewritten = loop_stmt.clone();
                if let StructuredStatement::DoWhile { body: slot, .. } = &mut rewritten {
                    **slot = with_block_statements(body, statements);
                }
                return Some(rewritten);
            }
        }

        None
    }

    /// 值不变的重赋：`t = x + d; …; x = x + c; …; x = t + s;`，d + s = c，中间别处不写 x、t——最后一句删掉。
    fn redundant_restore(
        &mut self,
        loop_stmt: &StructuredStatement,
    ) -> Option<StructuredStatement> {
        let body = match loop_stmt {
            StructuredStatement::While { body, .. } | StructuredStatement::DoWhile { body, .. } => {
                body
            }
            _ => return None,
        };
        let statements: Vec<StructuredStatement> = block_statements(body).to_vec();
        if has_labels(&refs_of(&statements)) {
            return None;
        }

        for index in 1..statements.len() {
            let (target, value) = match &statements[index] {
                StructuredStatement::Semantic {
                    statement: semantic,
                    ..
                } => {
                    let Some((target, value)) = assign_parts_semantic(semantic) else {
                        continue;
                    };
                    let Some(local) = local_of(&target) else {
                        continue;
                    };
                    (local, value)
                }
                _ => continue,
            };
            if !is_integer(&target) {
                continue;
            }
            let target_id = local_id(&target).expect("guard 已确认 Local");
            let Some((copy, plus)) = copy_plus(&value) else {
                continue;
            };
            let copy_id = local_id(&copy).expect("guard 已确认 Local");
            if self.captured.contains(&target_id)
                || copy_id == target_id
                || self.captured.contains(&copy_id)
            {
                continue;
            }

            let mut step: Option<i64> = None;
            let mut remove_at: Option<usize> = None;
            for earlier in (0..index).rev() {
                let statement = &statements[earlier];
                let earlier_assign = match statement {
                    StructuredStatement::Semantic {
                        statement: semantic,
                        ..
                    } => assign_parts_semantic(semantic),
                    _ => None,
                };
                if let Some((copied_target, source)) = earlier_assign.clone()
                    && local_id(&copied_target) == Some(copy_id)
                {
                    // t 的定义：t = x + d（d 可为 0）。
                    let head =
                        if peel(&source).and_then(|peeled| local_id(peeled)) == Some(target_id) {
                            Some(0)
                        } else {
                            step_of(&source, target_id)
                        };
                    // 中间没有步进时 x 没变（c = 0）：`t = x; …; x = t;` 同样是原值。
                    if let Some(d) = head
                        && d.wrapping_add(plus) == step.unwrap_or(0)
                    {
                        remove_at = Some(index);
                    }
                    break;
                }

                if StructuredLocalWrites::writes(statement, copy_id) {
                    break;
                }

                if StructuredLocalWrites::writes(statement, target_id) {
                    // 中间只许有一次顶层步进 x = x + c。
                    let amount = match &earlier_assign {
                        Some((stepped_target, next))
                            if local_id(stepped_target) == Some(target_id) =>
                        {
                            step_of(next, target_id)
                        }
                        _ => None,
                    };
                    if step.is_some() || amount.is_none() {
                        break;
                    }
                    step = amount;
                }
            }

            if let Some(remove_index) = remove_at {
                let mut new_statements = statements.clone();
                new_statements.remove(remove_index);
                let new_body = with_block_statements(body, new_statements);
                return Some(match loop_stmt {
                    StructuredStatement::While { condition, .. } => StructuredStatement::While {
                        condition: condition.clone(),
                        body: Box::new(new_body),
                        evidence: loop_stmt.evidence().clone(),
                    },
                    StructuredStatement::DoWhile { condition, .. } => {
                        StructuredStatement::DoWhile {
                            body: Box::new(new_body),
                            condition: condition.clone(),
                            evidence: loop_stmt.evidence().clone(),
                        }
                    }
                    _ => return None,
                });
            }
        }

        None
    }

    /// 步进下沉：循环体顶层 `t = x; …; x = x + c; S…; F(t)`，步进挪到 F 之后，F 里读的 t 就是那一刻的 x。
    fn sink_step(&mut self, loop_stmt: &StructuredStatement) -> Option<StructuredStatement> {
        let body = match loop_stmt {
            StructuredStatement::While { body, .. } | StructuredStatement::DoWhile { body, .. } => {
                body
            }
            _ => return None,
        };
        let statements: Vec<StructuredStatement> = block_statements(body).to_vec();
        if has_labels(&refs_of(&statements)) {
            return None;
        }

        let in_body = StructuredExpressionWalk::count_locals(body);
        for position in 0..statements.len() {
            let (copy, value) = match &statements[position] {
                StructuredStatement::Semantic {
                    statement: semantic,
                    ..
                } => {
                    let Some((target, value)) = assign_parts_semantic(semantic) else {
                        continue;
                    };
                    let Some(local) = local_of(&target) else {
                        continue;
                    };
                    (local, value)
                }
                _ => continue,
            };
            let Some(counter) = peel(&value).and_then(|peeled| local_of(peeled)) else {
                continue;
            };
            let copy_id = local_id(&copy).expect("guard 已确认 Local");
            let counter_id = local_id(&counter).expect("guard 已确认 Local");
            // t 只在循环体里被提到，而且是在这句之后。
            if copy_id == counter_id
                || !is_integer(&counter)
                || self.captured.contains(&copy_id)
                || self.captured.contains(&counter_id)
                || self.in_handlers.contains(&counter_id)
                || self.counts.get(&copy_id).copied().unwrap_or(0)
                    != in_body.get(&copy_id).copied().unwrap_or(0)
                || statements[..position]
                    .iter()
                    .any(|statement| StructuredLiveness::mentions(statement, copy_id))
            {
                continue;
            }

            let mut step_at: Option<usize> = None;
            for index in position + 1..statements.len() {
                if StructuredLocalWrites::writes(&statements[index], copy_id) {
                    break;
                }

                if StructuredLocalWrites::writes(&statements[index], counter_id) {
                    if let Some((stepped_target, next)) = assign_parts(&statements[index])
                        && local_id(&stepped_target) == Some(counter_id)
                        && step_of(&next, counter_id).is_some()
                    {
                        step_at = Some(index);
                    }
                    break;
                }
            }
            let Some(at) = step_at else {
                continue;
            };

            let mut last: i64 = -1;
            for index in at + 1..statements.len() {
                if StructuredLiveness::mentions(&statements[index], copy_id) {
                    last = index as i64;
                }
            }
            let last_usize = last as usize;
            if last < 0
                || statements[at + 1..=last_usize].iter().any(|statement| {
                    StructuredLiveness::mentions(statement, counter_id)
                        || StructuredLocalWrites::writes(statement, copy_id)
                        || contains_exit(statement)
                })
            {
                continue;
            }

            let counter_arc = counter.clone();
            let mut rebuilt: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
            for index in 0..statements.len() {
                if index == at {
                    continue;
                }

                if index > at && index <= last_usize {
                    let source = statements[index].clone();
                    rebuilt.push(StructuredExpressionMap::map(
                        &source,
                        &|node: Arc<SemanticExpression>| {
                            if local_id(&node) == Some(copy_id) {
                                counter_arc.clone()
                            } else {
                                node
                            }
                        },
                        None::<&fn(&SemanticStatement) -> SemanticStatement>,
                    ));
                } else {
                    rebuilt.push(statements[index].clone());
                }
                if index == last_usize {
                    rebuilt.push(statements[at].clone());
                }
            }

            // 拷贝在步进之前也可能被读（`index2` 只在步进之后用时整句就没用了）。拷贝在步进之前，下标没变。
            if !rebuilt
                .iter()
                .enumerate()
                .filter(|(index, _)| *index != position)
                .any(|(_, item)| StructuredLiveness::mentions(item, copy_id))
            {
                rebuilt.remove(position);
            }

            let new_body = with_block_statements(body, rebuilt);
            return Some(match loop_stmt {
                StructuredStatement::While {
                    condition,
                    evidence,
                    ..
                } => StructuredStatement::While {
                    condition: condition.clone(),
                    body: Box::new(new_body),
                    evidence: evidence.clone(),
                },
                StructuredStatement::DoWhile {
                    condition,
                    evidence,
                    ..
                } => StructuredStatement::DoWhile {
                    body: Box::new(new_body),
                    condition: condition.clone(),
                    evidence: evidence.clone(),
                },
                _ => return None,
            });
        }

        None
    }

    /// 下一值拷贝：`t = x + d` 之后读 t 都换成同一时刻的 x。
    fn next_value(
        &mut self,
        loop_stmt: &StructuredStatement,
        original: &StructuredStatement,
    ) -> Option<StructuredStatement> {
        let StructuredStatement::DoWhile {
            body, condition, ..
        } = loop_stmt
        else {
            return None;
        };
        let statements: Vec<StructuredStatement> = block_statements(body).to_vec();
        if has_labels(&refs_of(&statements)) || has_own_continue(&refs_of(&statements)) {
            return None;
        }

        let counters = self.counters(body);
        for position in 0..statements.len() {
            let (copy, value) = match &statements[position] {
                StructuredStatement::Semantic {
                    statement: semantic,
                    ..
                } => {
                    let Some((target, value)) = assign_parts_semantic(semantic) else {
                        continue;
                    };
                    let Some(local) = local_of(&target) else {
                        continue;
                    };
                    (local, value)
                }
                _ => continue,
            };
            let copy_id = local_id(&copy).expect("guard 已确认 Local");
            let Some(affine) = Affine::of(&value) else {
                continue;
            };
            if affine.terms.len() != 1 || affine.terms[0].scale != 1 {
                continue;
            }
            let offset = affine.offset;
            let Some(atom) = local_id(&affine.terms[0].atom) else {
                continue;
            };
            if !is_integer(&copy)
                || self.captured.contains(&copy_id)
                || counters.contains_key(&copy_id)
            {
                continue;
            }
            let Some(counter) = counters.get(&atom).cloned() else {
                continue;
            };
            if (self.live_on_exit(original, copy_id)
                && !Self::leaves_only_by_condition(&statements))
                || statements
                    .iter()
                    .enumerate()
                    .filter(|(other, _)| *other != position)
                    .any(|(_, statement)| StructuredLocalWrites::writes(statement, copy_id))
                || statements[..position]
                    .iter()
                    .any(|statement| StructuredLiveness::mentions(statement, copy_id))
                || !mentions_expr(condition, copy_id)
            {
                continue;
            }

            let read = |bias: i64| -> Arc<SemanticExpression> {
                Affine::atom(&counter.local)
                    .plus(&Affine::constant(bias))
                    .build(&copy.ty, &copy.evidence)
            };
            let biased_read = |bias: i64| read(bias);

            let mut kept: Vec<StructuredStatement> = Vec::with_capacity(statements.len() - 1);
            for index in 0..statements.len() {
                if index == position {
                    continue;
                }

                // 这一句时 x 比取值时多走了一步没有。
                let bias = if position < counter.index && index > counter.index {
                    offset.wrapping_sub(counter.step)
                } else {
                    offset
                };
                if index > position {
                    let replacement = biased_read(bias);
                    let source = statements[index].clone();
                    kept.push(StructuredExpressionMap::map(
                        &source,
                        &|node: Arc<SemanticExpression>| {
                            if local_id(&node) == Some(copy_id) {
                                replacement.clone()
                            } else {
                                node
                            }
                        },
                        None::<&fn(&SemanticStatement) -> SemanticStatement>,
                    ));
                } else {
                    kept.push(statements[index].clone());
                }
            }

            let bias2 = if position < counter.index {
                offset.wrapping_sub(counter.step)
            } else {
                offset
            };
            if self.live_on_exit(original, copy_id) {
                let after_stmt = match &statements[position] {
                    StructuredStatement::Semantic {
                        statement: semantic,
                        ..
                    } if assign_parts_semantic(semantic).is_some() => {
                        StructuredStatement::Semantic {
                            statement: with_assign_value(semantic, biased_read(bias2)),
                            evidence: statements[position].evidence().clone(),
                        }
                    }
                    _ => statements[position].clone(),
                };
                self.after.push(after_stmt);
            }

            let replacement = biased_read(bias2);
            let new_condition =
                SemanticExpressionMap::map(condition.clone(), &|node: Arc<SemanticExpression>| {
                    if local_id(&node) == Some(copy_id) {
                        replacement.clone()
                    } else {
                        node
                    }
                });
            let mut rewritten = loop_stmt.clone();
            if let StructuredStatement::DoWhile {
                body: slot,
                condition: cond_slot,
                ..
            } = &mut rewritten
            {
                **slot = with_block_statements(body, kept);
                *cond_slot = new_condition;
            }
            return Some(rewritten);
        }

        None
    }

    /// 条件前的纯读：只给条件用的局部，读挪进条件（读到条件之间没有存储和调用）。
    fn condition_read(
        &mut self,
        loop_stmt: &StructuredStatement,
        original: &StructuredStatement,
    ) -> Option<StructuredStatement> {
        let StructuredStatement::DoWhile {
            body, condition, ..
        } = loop_stmt
        else {
            return None;
        };
        let statements: Vec<StructuredStatement> = block_statements(body).to_vec();
        for position in (0..statements.len()).rev() {
            let semantic = match &statements[position] {
                StructuredStatement::Semantic {
                    statement: semantic,
                    ..
                } => semantic,
                _ => return None,
            };
            if let Some((target, value)) = assign_parts_semantic(semantic)
                && let Some(copy) = local_of(&target)
            {
                let copy_id = local_id(&copy)?;
                if !self.captured.contains(&copy_id)
                    && is_pure_read(&value)
                    && mentions_expr(condition, copy_id)
                    && !mentions_expr(&value, copy_id)
                    && (!self.live_on_exit(original, copy_id)
                        || Self::leaves_only_by_condition(&statements))
                    && !statements
                        .iter()
                        .enumerate()
                        .filter(|(other, _)| *other != position)
                        .any(|(_, statement)| StructuredLiveness::mentions(statement, copy_id))
                    && !SemanticExpressionWalk::all(Some(&value))
                        .iter()
                        .filter_map(|node| local_id(node))
                        .any(|read_id| {
                            statements[position + 1..]
                                .iter()
                                .any(|statement| StructuredLocalWrites::writes(statement, read_id))
                        })
                {
                    if self.live_on_exit(original, copy_id) {
                        self.after.push(statements[position].clone());
                    }

                    let replacement = value.clone();
                    let new_condition =
                        SemanticExpressionMap::map(condition.clone(), &|node: Arc<
                            SemanticExpression,
                        >| {
                            if local_id(&node) == Some(copy_id) {
                                replacement.clone()
                            } else {
                                node
                            }
                        });
                    let mut new_statements = statements.clone();
                    new_statements.remove(position);
                    let mut rewritten = loop_stmt.clone();
                    if let StructuredStatement::DoWhile {
                        body: slot,
                        condition: cond_slot,
                        ..
                    } = &mut rewritten
                    {
                        **slot = with_block_statements(body, new_statements);
                        *cond_slot = new_condition;
                    }
                    return Some(rewritten);
                }
            }

            // 往回走只跨过局部算术：存储和调用之后的读不能挪到它们前面。
            let local_arithmetic = match assign_parts_semantic(semantic) {
                Some((target, value)) => local_of(&target).is_some() && is_local_arithmetic(&value),
                None => false,
            };
            if !local_arithmetic {
                return None;
            }
        }

        None
    }

    /// Max 上界：测试时 i ≥ c，`i < Max(c, n)` 就是 `i < n`；步长是 1 时 `i != Max(c, n)` 也是。
    fn max_bound(
        &mut self,
        loop_stmt: &StructuredStatement,
        output: &mut Vec<StructuredStatement>,
    ) -> Option<StructuredStatement> {
        let StructuredStatement::For {
            initializer,
            condition,
            iterator,
            body,
            ..
        } = loop_stmt
        else {
            return None;
        };
        let Some((target, start)) = assign_parts_semantic(initializer) else {
            return None;
        };
        let Some(counter) = local_of(&target) else {
            return None;
        };
        let counter_id = local_id(&counter)?;
        let iterator_value = assign_value(iterator)?;
        let step = step_of(iterator_value, counter_id)?;
        if step <= 0 {
            return None;
        }
        let test = match &condition.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "<" | "!=") => {
                (operator.to_string(), left.clone(), right.clone())
            }
            _ => return None,
        };
        if test.0 == "!=" && step != 1 {
            return None;
        }
        if StructuredLocalWrites::writes(body, counter_id) {
            return None;
        }

        let bound: Arc<SemanticExpression> =
            if peel(&test.1).and_then(|left| local_id(left)) == Some(counter_id) {
                test.2.clone()
            } else if test.0 == "!="
                && peel(&test.2).and_then(|right| local_id(right)) == Some(counter_id)
            {
                test.1.clone()
            } else {
                return None;
            };

        if let Some(direct) = tail(&bound, &start) {
            let mut rewritten = loop_stmt.clone();
            if let StructuredStatement::For {
                condition: cond_slot,
                ..
            } = &mut rewritten
            {
                *cond_slot = Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: Arc::from("<"),
                        left: counter.clone(),
                        right: direct,
                    },
                    ty: condition.ty.clone(),
                    evidence: condition.evidence.clone(),
                });
            }
            return Some(rewritten);
        }

        if let Some(kept) = peel(&bound).and_then(|peeled| local_of(peeled))
            && self.counts.get(&local_id(&kept)?).copied().unwrap_or(0) == 2
            && !self.captured.contains(&local_id(&kept)?)
            && let Some((index, value)) = last_write(output, local_id(&kept)?)
            && let Some(tail_value) = tail(&value, &start)
            && let Some(semantic) = semantic_of(&output[index]).cloned()
        {
            output[index] = StructuredStatement::Semantic {
                statement: with_assign_value(&semantic, tail_value),
                evidence: output[index].evidence().clone(),
            };
            let mut rewritten = loop_stmt.clone();
            if let StructuredStatement::For {
                condition: cond_slot,
                ..
            } = &mut rewritten
            {
                *cond_slot = Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: Arc::from("<"),
                        left: counter.clone(),
                        right: kept,
                    },
                    ty: condition.ty.clone(),
                    evidence: condition.evidence.clone(),
                });
            }
            return Some(rewritten);
        }

        None
    }

    fn counters(&self, body: &StructuredStatement) -> IndexMap<i32, Counter> {
        let mut found: IndexMap<i32, Counter> = IndexMap::new();
        let statements = block_statements(body);
        for (index, statement) in statements.iter().enumerate() {
            let (local, value) = match statement {
                StructuredStatement::Semantic {
                    statement: semantic,
                    ..
                } => match assign_parts_semantic(semantic) {
                    Some((target, value)) => match local_of(&target) {
                        Some(local) => (local, value),
                        None => continue,
                    },
                    None => continue,
                },
                _ => continue,
            };
            let id = local_id(&local).expect("guard 已确认 Local");
            if is_integer(&local)
                && !self.captured.contains(&id)
                && step_of(&value, id).is_some_and(|step| step != 0)
                && !statements
                    .iter()
                    .enumerate()
                    .filter(|(other, _)| *other != index)
                    .any(|(_, item)| StructuredLocalWrites::writes(item, id))
            {
                let step = step_of(&value, id).expect("guard 已确认步长");
                found.insert(id, Counter { local, step, index });
            }
        }

        found
    }
}

// ---- 表达式 / 语句面小助手 ----

fn block_statements(statement: &StructuredStatement) -> &[StructuredStatement] {
    match statement {
        StructuredStatement::Block { statements, .. } => statements,
        _ => &[],
    }
}

fn with_block_statements(
    block: &StructuredStatement,
    statements: Vec<StructuredStatement>,
) -> StructuredStatement {
    let mut rebuilt = block.clone();
    if let StructuredStatement::Block {
        statements: slot, ..
    } = &mut rebuilt
    {
        *slot = Arc::from(statements);
    }
    rebuilt
}

fn refs_of(statements: &[StructuredStatement]) -> Vec<&StructuredStatement> {
    statements.iter().collect()
}

fn semantic_of(statement: &StructuredStatement) -> Option<&SemanticStatement> {
    match statement {
        StructuredStatement::Semantic {
            statement: semantic,
            ..
        } => Some(semantic),
        _ => None,
    }
}

/// `(Local 目标或任意目标, Value)`，非 Assign 时为 None。
fn assign_parts_semantic(
    statement: &SemanticStatement,
) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
    match &statement.kind {
        SemanticStatementKind::Assign { target, value } => Some((target.clone(), value.clone())),
        _ => None,
    }
}

fn assign_parts(
    statement: &StructuredStatement,
) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
    semantic_of(statement).and_then(assign_parts_semantic)
}

fn assign_value(statement: &SemanticStatement) -> Option<&Arc<SemanticExpression>> {
    match &statement.kind {
        SemanticStatementKind::Assign { value, .. } => Some(value),
        _ => None,
    }
}

fn with_assign_value(
    statement: &SemanticStatement,
    value: Arc<SemanticExpression>,
) -> SemanticStatement {
    let mut rebuilt = statement.clone();
    if let SemanticStatementKind::Assign { value: slot, .. } = &mut rebuilt.kind {
        *slot = value;
    }
    rebuilt
}

fn local_id(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

fn local_of(expression: &SemanticExpression) -> Option<Arc<SemanticExpression>> {
    match &expression.kind {
        SemanticExpressionKind::Local { .. } => Some(Arc::new(expression.clone())),
        _ => None,
    }
}

fn const_expr(
    value: i64,
    ty: &TypeConstraint,
    evidence: &khymics_core::evidence::EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Constant {
            value: ConstValue::I64(value),
            written_to_register: false,
        },
        ty: ty.clone(),
        evidence: evidence.clone(),
    })
}

fn binary_expr(
    operator: &str,
    left: Arc<SemanticExpression>,
    right: Arc<SemanticExpression>,
    ty: &TypeConstraint,
    evidence: &khymics_core::evidence::EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Binary {
            operator: Arc::from(operator),
            left,
            right,
        },
        ty: ty.clone(),
        evidence: evidence.clone(),
    })
}

fn is_true_constant(expression: &SemanticExpression) -> bool {
    matches!(
        &expression.kind,
        SemanticExpressionKind::Constant {
            value: ConstValue::Bool(true),
            ..
        }
    )
}

fn is_true_value(expression: &SemanticExpression) -> bool {
    is_true_constant(expression) || SemanticConstants::try_int64(expression) == Some(1)
}

fn is_false_value(expression: &SemanticExpression) -> bool {
    matches!(
        &expression.kind,
        SemanticExpressionKind::Constant {
            value: ConstValue::Bool(false),
            ..
        }
    ) || SemanticConstants::try_int64(expression) == Some(0)
}

fn is_integer(expression: &SemanticExpression) -> bool {
    matches!(
        &expression.ty,
        TypeConstraint::Integer {
            width,
            is_character: false,
            ..
        } if *width >= 32
    )
}

/// 位宽转换不改计数器的值（只剥离非窄化、保持符号的转换）。
fn peel(expression: &SemanticExpression) -> Option<&SemanticExpression> {
    let mut current = expression;
    loop {
        let SemanticExpressionKind::Unary { operator, operand } = &current.kind else {
            return Some(current);
        };
        if !matches!(
            operator.as_ref(),
            "cast"
                | "int_convert"
                | "uint_convert"
                | "sign_extend"
                | "zero_extend"
                | "truncate"
        ) || matches!(operand.ty, TypeConstraint::Float { .. })
        {
            return Some(current);
        }
        let TypeConstraint::Integer {
            width: dst_width,
            signedness: dst_signedness,
            is_character: false,
            ..
        } = &current.ty
        else {
            return Some(current);
        };
        if *dst_width < 32
            || is_narrowing_or_sign_mismatch(
                operator,
                *dst_width,
                *dst_signedness,
                &operand.ty,
            )
        {
            return Some(current);
        }
        current = operand;
    }
}

fn is_narrowing_or_sign_mismatch(
    operator: &str,
    dst_width: i32,
    dst_signedness: Signedness,
    src: &TypeConstraint,
) -> bool {
    if let TypeConstraint::Integer {
        width: src_width,
        signedness: src_signedness,
        is_character: src_character,
        ..
    } = src
    {
        if *src_character || dst_width < *src_width {
            return true;
        }
        if dst_width == *src_width && dst_signedness != *src_signedness {
            return true;
        }
        if operator == "zero_extend" && *src_signedness != Signedness::Unsigned {
            return true;
        }
        if operator == "sign_extend" && *src_signedness == Signedness::Unsigned {
            return true;
        }
    }
    operator == "truncate"
        && matches!(src, TypeConstraint::Integer { width, .. } if *width > dst_width)
}

fn peel_arc_local(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
    peel(expression).and_then(|peeled| local_of(peeled))
}

/// `x + k` / `k + x` / `x - k`（可带位宽转换）里的 k。
fn step_of(value: &SemanticExpression, id: i32) -> Option<i64> {
    let peeled = peel(value)?;
    let (operator, left, right) = match &peeled.kind {
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(operator.as_ref(), "+" | "-") => (operator.as_ref(), left, right),
        _ => return None,
    };

    if peel(left).and_then(|l| local_id(l)) == Some(id)
        && let Some(amount) = SemanticConstants::try_int64(right)
    {
        if operator == "-" && amount == i64::MIN {
            return None;
        }
        return Some(if operator == "+" { amount } else { -amount });
    }

    if operator == "+"
        && peel(right).and_then(|r| local_id(r)) == Some(id)
        && let Some(amount) = SemanticConstants::try_int64(left)
    {
        return Some(amount);
    }

    None
}

fn flip(op: &str) -> String {
    match op {
        "<" => ">".to_string(),
        "<=" => ">=".to_string(),
        ">" => "<".to_string(),
        ">=" => "<=".to_string(),
        _ => op.to_string(),
    }
}

fn mentions_expr(expression: &SemanticExpression, id: i32) -> bool {
    SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
        .iter()
        .any(|node| local_id(node) == Some(id))
}

fn is_placeholder(value: &SemanticExpression) -> bool {
    matches!(
        &value.kind,
        SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if matches!(name.as_ref(), "Uninitialized" | "Default")
    ) || SemanticAbi::is_placeholder(value)
}

/// 读它没有副作用、读几次都一样：局部、形参、常量、实例字段链、内联 getter。
fn is_pure_read(value: &SemanticExpression) -> bool {
    SemanticExpressionWalk::all(Some(&Arc::new(value.clone())))
        .iter()
        .all(|node| match &node.kind {
            SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Constant { .. } => true,
            SemanticExpressionKind::Field {
                is_static: false,
                receiver: Some(_),
                ..
            } => true,
            SemanticExpressionKind::Call { .. } => InlinedAccessorPurity::is_pure_load(node),
            SemanticExpressionKind::Unary { operator, .. } => {
                matches!(
                    operator.as_ref(),
                    "-" | "~"
                        | "sign_extend"
                        | "zero_extend"
                        | "int_convert"
                        | "uint_convert"
                        | "truncate"
                        | "float_convert"
                ) || (operator.as_ref() == "cast"
                    && is_numeric_type(&node.ty)
                    && unary_operand_is_numeric(node))
            }
            _ => false,
        })
}

fn is_numeric_type(ty: &TypeConstraint) -> bool {
    matches!(
        ty,
        TypeConstraint::Integer { .. } | TypeConstraint::Float { .. }
    )
}

fn unary_operand_is_numeric(node: &SemanticExpression) -> bool {
    match &node.kind {
        SemanticExpressionKind::Unary { operand, .. } => is_numeric_type(&operand.ty),
        _ => false,
    }
}

fn is_local_arithmetic(value: &SemanticExpression) -> bool {
    SemanticExpressionWalk::all(Some(&Arc::new(value.clone())))
        .iter()
        .all(|node| match &node.kind {
            SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Constant { .. } => true,
            SemanticExpressionKind::Unary { operator, .. } => {
                !matches!(
                    operator.as_ref(),
                    "++" | "--"
                        | "post++"
                        | "post--"
                        | "pre_inc"
                        | "post_inc"
                        | "pre_dec"
                        | "post_dec"
                        | "&"
                        | "ref"
                        | "out"
                        | "byref"
                        | "*"
                        | "deref"
                        | "unbox"
                        | "unbox_any"
                        | "checked_cast"
                        | "box"
                ) && !operator.to_ascii_lowercase().contains("addr")
                    && (operator.as_ref() != "cast"
                        || (is_numeric_type(&node.ty) && unary_operand_is_numeric(node)))
            }
            SemanticExpressionKind::Binary { operator, .. } => !matches!(
                operator.as_ref(),
                "/" | "%"
                    | "/u"
                    | "%u"
                    | "sdiv"
                    | "udiv"
                    | "srem"
                    | "urem"
                    | "div.un"
                    | "rem.un"
            ),
            _ => false,
        })
}

/// `t` / `t + s` / `t - s` / `s + t`（可带位宽转换）：t 与 s。
fn copy_plus(value: &SemanticExpression) -> Option<(Arc<SemanticExpression>, i64)> {
    let peeled = peel(value)?;
    if let Some(bare) = local_of(peeled) {
        return Some((bare, 0));
    }

    if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &peeled.kind
        && matches!(operator.as_ref(), "+" | "-")
    {
        if let Some(left_local) = peel(left).and_then(|l| local_of(l)) {
            let id = local_id(&left_local)?;
            if let Some(plus) = step_of(value, id) {
                return Some((left_local, plus));
            }
        }

        if operator.as_ref() == "+"
            && let Some(right_local) = peel(right).and_then(|r| local_of(r))
        {
            let id = local_id(&right_local)?;
            if let Some(added) = step_of(value, id) {
                return Some((right_local, added));
            }
        }
    }

    None
}

fn contains_exit(statement: &StructuredStatement) -> bool {
    match statement {
        StructuredStatement::Break { .. }
        | StructuredStatement::Continue { .. }
        | StructuredStatement::Goto { .. } => true,
        StructuredStatement::Semantic { statement, .. } => matches!(
            statement.kind,
            SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. }
        ),
        StructuredStatement::Block { .. } => block_statements(statement).iter().any(contains_exit),
        _ => StructuredBlocks::children(statement)
            .iter()
            .any(contains_exit),
    }
}

fn first_pass(condition: &SemanticExpression) -> Option<Arc<SemanticExpression>> {
    match &condition.kind {
        SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => {
            local_of(operand)
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "==" && is_false_value(right) => local_of(left),
        _ => None,
    }
}

fn latch(
    a: &StructuredStatement,
    b: &StructuredStatement,
    flag_id: i32,
) -> Option<(Arc<SemanticExpression>, i64)> {
    for (cleared, stepped) in [(a, b), (b, a)] {
        let Some((cleared_target, off)) = assign_parts(cleared) else {
            continue;
        };
        if local_id(&cleared_target) != Some(flag_id) || !is_false_value(&off) {
            continue;
        }
        let Some((stepped_target, next)) = assign_parts(stepped) else {
            continue;
        };
        let Some(counter) = local_of(&stepped_target) else {
            continue;
        };
        if local_id(&counter) == Some(flag_id) {
            continue;
        }
        if let Some(value) = SemanticConstants::try_int64(&next) {
            return Some((counter, value));
        }
    }

    None
}

fn is_float_or_unsigned(ty: &TypeConstraint) -> bool {
    matches!(
        ty,
        TypeConstraint::Float { .. }
            | TypeConstraint::Integer {
                signedness: Signedness::Unsigned,
                ..
            }
    )
}

fn has_memory_read(value: &SemanticExpression) -> bool {
    SemanticExpressionWalk::all(Some(&Arc::new(value.clone())))
        .iter()
        .any(|node| {
            matches!(
                node.kind,
                SemanticExpressionKind::Field { .. } | SemanticExpressionKind::Call { .. }
            )
        })
}

fn has_side_effects(expression: &SemanticExpression) -> bool {
    SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
        .iter()
        .any(|node| match &node.kind {
            SemanticExpressionKind::Call { .. }
            | SemanticExpressionKind::NewObject { .. }
            | SemanticExpressionKind::NewArray { .. }
            | SemanticExpressionKind::Await { .. }
            | SemanticExpressionKind::Lambda { .. }
            | SemanticExpressionKind::Dereference { .. }
            | SemanticExpressionKind::AddressOf { .. }
            | SemanticExpressionKind::StackAlloc { .. } => true,
            SemanticExpressionKind::Unary { operator, .. } => {
                matches!(
                    operator.as_ref(),
                    "++" | "--"
                        | "post++"
                        | "post--"
                        | "pre_inc"
                        | "post_inc"
                        | "pre_dec"
                        | "post_dec"
                        | "&"
                        | "ref"
                        | "out"
                        | "byref"
                ) || operator.to_ascii_lowercase().contains("addr")
            }
            _ => false,
        })
}

fn prefix_nodes(expression: &SemanticExpression) -> Vec<Arc<SemanticExpression>> {
    match &expression.kind {
        SemanticExpressionKind::Binary { operator, left, .. }
            if matches!(operator.as_ref(), "&&" | "||" | "??") =>
        {
            prefix_nodes(left)
        }
        SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => {
            prefix_nodes(operand)
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if matches!(name.as_ref(), "ssa.select" | "select" | "cselect")
            && !arguments.is_empty() =>
        {
            prefix_nodes(&arguments[0])
        }
        _ => SemanticExpressionWalk::all(Some(&Arc::new(expression.clone()))),
    }
}

fn in_unconditional_single_read(condition: &SemanticExpression, id: i32) -> bool {
    let wrapped = Arc::new(condition.clone());
    if SemanticExpressionWalk::all(Some(&wrapped))
        .iter()
        .filter(|node| local_id(node) == Some(id))
        .count()
        != 1
    {
        return false;
    }
    prefix_nodes(condition)
        .iter()
        .any(|node| local_id(node) == Some(id))
}

fn fits_counter_bound(ty: &TypeConstraint, bound: &Affine) -> bool {
    if !bound.is_constant() {
        return true;
    }
    match ty {
        TypeConstraint::Integer {
            width: 32,
            signedness: Signedness::Unsigned,
            ..
        } => bound.offset >= 0 && bound.offset <= u32::MAX as i64,
        TypeConstraint::Integer { width: 32, .. } => {
            bound.offset >= i32::MIN as i64 && bound.offset <= i32::MAX as i64
        }
        _ => true,
    }
}

fn tail(
    expression: &SemanticExpression,
    floor: &SemanticExpression,
) -> Option<Arc<SemanticExpression>> {
    let peeled = peel(expression)?;
    let (left, right) = match &peeled.kind {
        SemanticExpressionKind::Call {
            method: Some(method),
            display_name,
            receiver: None,
            arguments,
            ..
        } if matches!(display_name.as_ref(), "Max" | "max")
            && arguments.len() == 2
            && matches!(method.declaring_type.name.as_ref(), "Math" | "Mathf") =>
        {
            (&arguments[0], &arguments[1])
        }
        _ => return None,
    };

    if is_float_or_unsigned(&peeled.ty)
        || is_float_or_unsigned(&left.ty)
        || is_float_or_unsigned(&right.ty)
    {
        return None;
    }
    if at_most(left, floor) {
        Some(Arc::new(right.clone()))
    } else if at_most(right, floor) {
        Some(Arc::new(left.clone()))
    } else {
        None
    }
}

fn at_most(value: &SemanticExpression, floor: &SemanticExpression) -> bool {
    match (
        SemanticConstants::try_int64(value),
        SemanticConstants::try_int64(floor),
    ) {
        (Some(a), Some(b)) => a <= b,
        _ => {
            let left = peel(value);
            let right = peel(floor);
            match (left, right) {
                (Some(l), Some(r)) => StructuralEquality::equal_expression(l, r),
                _ => false,
            }
        }
    }
}

/// 块里最近一次提到这个局部的就是整颗赋值时给出它的位置和值（提到的是别的、或者隔着标签都不算）。
fn last_write(output: &[StructuredStatement], id: i32) -> Option<(usize, Arc<SemanticExpression>)> {
    for index in (0..output.len()).rev() {
        let statement = &output[index];
        if matches!(statement, StructuredStatement::Label { .. }) {
            return None;
        }

        if !StructuredLiveness::mentions(statement, id) {
            continue;
        }

        return match assign_parts(statement) {
            Some((target, value))
                if local_id(&target) == Some(id)
                    && !mentions_expr(&value, id)
                    && !is_placeholder(&value) =>
            {
                Some((index, value))
            }
            _ => None,
        };
    }

    None
}

/// 赋值挪走之后剩下的声明占位（`int j;`）。别处还提到它时留着。
fn remove_declaration(output: &mut Vec<StructuredStatement>, id: i32) {
    for index in (0..output.len()).rev() {
        if !StructuredLiveness::mentions(&output[index], id) {
            continue;
        }

        if let Some((target, value)) = assign_parts(&output[index])
            && local_id(&target) == Some(id)
            && is_placeholder(&value)
        {
            output.remove(index);
        }

        return;
    }
}

// ---- NOTE(port): StructuredEntryTestedDoWhilePass.Children / WritesOf 等价转写 ----

/// C# `StructuredEntryTestedDoWhilePass.Children`（按引用版；原版返回语句引用序列）。
fn entry_children_refs<'x>(statement: &'x StructuredStatement) -> Vec<&'x StructuredStatement> {
    match statement {
        StructuredStatement::Block { statements, .. } => statements.iter().collect(),
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            let mut children = vec![then.as_ref()];
            if let Some(otherwise) = otherwise {
                children.push(otherwise.as_ref());
            }
            children
        }
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::For { body, .. }
        | StructuredStatement::ForEach { body, .. }
        | StructuredStatement::Using { body, .. } => vec![body.as_ref()],
        StructuredStatement::Switch { cases, default, .. } => {
            let mut children: Vec<&StructuredStatement> = cases
                .iter()
                .filter_map(|case| {
                    let StructuredStatement::SwitchCase { body, .. } = case else {
                        return None;
                    };
                    Some(body.as_ref())
                })
                .collect();
            children.push(default.as_ref());
            children
        }
        StructuredStatement::Try {
            body,
            handler,
            catches,
            finally,
            ..
        } => {
            let mut children = vec![body.as_ref()];
            if !catches.is_empty() {
                for clause in catches.iter() {
                    children.push(clause.body.as_ref());
                }
            } else if !block_statements(handler).is_empty() {
                children.push(handler.as_ref());
            }
            if let Some(fin) = finally {
                children.push(fin.as_ref());
            }
            children
        }
        _ => Vec::new(),
    }
}

/// 循环里有标签（别处带着别的值跳进来）。
fn has_labels(statements: &[&StructuredStatement]) -> bool {
    statements.iter().any(|statement| {
        matches!(statement, StructuredStatement::Label { .. })
            || has_labels(&entry_children_refs(statement))
    })
}

/// C# `Gotos`：递归收集 goto。
fn gotos(statements: &[&StructuredStatement]) -> Vec<String> {
    let mut output = Vec::new();
    for statement in statements {
        if let StructuredStatement::Goto { target_label, .. } = statement {
            output.push(target_label.to_string());
        } else {
            output.extend(gotos(&entry_children_refs(statement)));
        }
    }
    output
}

/// 属于这个循环的 continue（内层循环里的不算）。
fn has_own_continue(statements: &[&StructuredStatement]) -> bool {
    statements.iter().any(|statement| {
        matches!(statement, StructuredStatement::Continue { .. })
            || (!matches!(
                statement,
                StructuredStatement::While { .. }
                    | StructuredStatement::DoWhile { .. }
                    | StructuredStatement::For { .. }
                    | StructuredStatement::ForEach { .. }
            ) && has_own_continue(&entry_children_refs(statement)))
    })
}

/// 属于这个循环的 break（内层循环、switch 里的不算）。
fn has_own_break(statements: &[&StructuredStatement]) -> bool {
    statements.iter().any(|statement| {
        matches!(statement, StructuredStatement::Break { .. })
            || (!matches!(
                statement,
                StructuredStatement::While { .. }
                    | StructuredStatement::DoWhile { .. }
                    | StructuredStatement::For { .. }
                    | StructuredStatement::ForEach { .. }
                    | StructuredStatement::Switch { .. }
            ) && has_own_break(&entry_children_refs(statement)))
    })
}

/// C# `Writes` 记录的面（`StructuredEntryTestedDoWhilePass.Writes`）。
#[derive(Default)]
struct Writes {
    locals: HashSet<i32>,
    parameters: HashSet<i32>,
    memory: bool,
    unknown: bool,
    fields: HashSet<String>,
}

/// C# `StructuredEntryTestedDoWhilePass.WritesOf`。
fn writes_of(statement: &StructuredStatement) -> Writes {
    let mut written: HashSet<i32> = HashSet::new();
    let mut parameters: HashSet<i32> = HashSet::new();
    let mut fields: HashSet<String> = HashSet::new();
    let mut unknown = false;
    let mut elements = false;
    // 零值占位（Default / Uninitialized：作用域提升补的声明、结构体清零）只是个值，不碰内存；分配出来的新数组也碰不到已有的东西。
    for node in StructuredExpressionWalk::all(statement) {
        let is_call_unknown = matches!(&node.kind, SemanticExpressionKind::Call { .. })
            && !InlinedAccessorPurity::is_pure_load(&node)
            && !ValueFunctionTemplates::is_math(&node);
        let is_intrinsic_unknown = matches!(
            &node.kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if !name.starts_with("arm64.")
                    && !name.starts_with("ssa.")
                    && !matches!(name.as_ref(), "Default" | "Uninitialized")
        );
        unknown |= is_call_unknown
            || matches!(node.kind, SemanticExpressionKind::NewObject { .. })
            || is_intrinsic_unknown;
    }

    collect_writes(
        statement,
        &mut written,
        &mut parameters,
        &mut fields,
        &mut unknown,
        &mut elements,
    );
    Writes {
        memory: unknown || elements || !fields.is_empty(),
        locals: written,
        parameters,
        unknown,
        fields,
    }
}

/// C# `WritesOf.Collect`。
fn collect_writes(
    statement: &StructuredStatement,
    written: &mut HashSet<i32>,
    parameters: &mut HashSet<i32>,
    fields: &mut HashSet<String>,
    unknown: &mut bool,
    elements: &mut bool,
) {
    for node in StructuredExpressionWalk::all(statement) {
        match &node.kind {
            SemanticExpressionKind::Call {
                method,
                parameter_types,
                arguments,
                ..
            } => {
                let unresolved = method.is_none() && parameter_types.is_empty();
                for (index, argument) in arguments.iter().enumerate() {
                    if !unresolved
                        && (parameter_types.is_empty()
                            || index >= parameter_types.len()
                            || !matches!(
                                parameter_types[index],
                                TypeConstraint::ManagedByRef { .. }
                            ))
                    {
                        continue;
                    }

                    match StructuredLocalWrites::stack_root(argument) {
                        Some(root) => match local_id(&root) {
                            Some(id) => {
                                written.insert(id);
                            }
                            None => {
                                if let SemanticExpressionKind::Parameter { index, .. } = &root.kind
                                    && *index >= 0
                                {
                                    parameters.insert(*index);
                                }
                            }
                        },
                        None => {}
                    }
                }
            }
            SemanticExpressionKind::NewObject {
                parameter_types,
                arguments,
                ..
            } if !parameter_types.is_empty() => {
                for index in 0..arguments.len().min(parameter_types.len()) {
                    if !matches!(parameter_types[index], TypeConstraint::ManagedByRef { .. }) {
                        continue;
                    }

                    match StructuredLocalWrites::stack_root(&arguments[index]) {
                        Some(root) => match local_id(&root) {
                            Some(id) => {
                                written.insert(id);
                            }
                            None => {
                                if let SemanticExpressionKind::Parameter { index, .. } = &root.kind
                                    && *index >= 0
                                {
                                    parameters.insert(*index);
                                }
                            }
                        },
                        None => {}
                    }
                }
            }
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(
                    operator.as_ref(),
                    "pre_inc" | "post_inc" | "pre_dec" | "post_dec"
                ) =>
            {
                match StructuredLocalWrites::stack_root(operand) {
                    Some(root) => match local_id(&root) {
                        Some(id) => {
                            written.insert(id);
                        }
                        None => {
                            if let SemanticExpressionKind::Parameter { index, .. } = &root.kind
                                && *index >= 0
                            {
                                parameters.insert(*index);
                            }
                        }
                    },
                    None => {
                        *unknown = true;
                    }
                }
            }
            SemanticExpressionKind::AddressOf { target } => {
                match StructuredLocalWrites::stack_root(target) {
                    Some(root) => match local_id(&root) {
                        Some(id) => {
                            written.insert(id);
                        }
                        None => {
                            if let SemanticExpressionKind::Parameter { index, .. } = &root.kind
                                && *index >= 0
                            {
                                parameters.insert(*index);
                            }
                        }
                    },
                    None => {}
                }

                *unknown = true;
            }
            SemanticExpressionKind::Lambda { .. } => {
                for captured in SemanticExpressionWalk::all(Some(&node)) {
                    match local_id(&captured) {
                        Some(id) => {
                            written.insert(id);
                        }
                        None => {
                            if let SemanticExpressionKind::Parameter { index, .. } = &captured.kind
                                && *index >= 0
                            {
                                parameters.insert(*index);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    // Semantics(statement)：本句自己的语义赋值（For 含初值 / 步进与附加面）。
    let mut semantics: Vec<&SemanticStatement> = Vec::new();
    match statement {
        StructuredStatement::Semantic {
            statement: semantic,
            ..
        } => semantics.push(semantic),
        StructuredStatement::For {
            initializer,
            extra_initializers,
            iterator,
            extra_iterators,
            ..
        } => {
            semantics.push(initializer);
            for extra in extra_initializers.iter() {
                semantics.push(extra);
            }
            semantics.push(iterator);
            for extra in extra_iterators.iter() {
                semantics.push(extra);
            }
        }
        _ => {}
    }
    for semantic in semantics {
        match &semantic.kind {
            SemanticStatementKind::Assign { target, .. } => {
                if let Some(id) = local_id(target) {
                    written.insert(id);
                } else if let SemanticExpressionKind::Parameter { index, .. } = &target.kind
                    && *index >= 0
                {
                    parameters.insert(*index);
                } else {
                    let mut path: &SemanticExpression = target;
                    loop {
                        if matches!(path.kind, SemanticExpressionKind::ArrayElement { .. }) {
                            *elements = true;
                            break;
                        }

                        match &path.kind {
                            SemanticExpressionKind::Field {
                                key,
                                receiver: Some(receiver),
                                ..
                            } => {
                                fields.insert(key.name.to_string());
                                path = receiver;
                            }
                            SemanticExpressionKind::Field { key, .. } => {
                                fields.insert(key.name.to_string());
                                break;
                            }
                            SemanticExpressionKind::Local { .. }
                            | SemanticExpressionKind::Parameter { .. } => {
                                break;
                            }
                            _ => {
                                *unknown = true;
                                break;
                            }
                        }
                    }
                }
            }
            SemanticStatementKind::StoreIntrinsic { .. } => {
                *unknown = true;
            }
            _ => {}
        }
    }

    match statement {
        StructuredStatement::ForEach {
            item: Some(item), ..
        } => {
            if let Some(id) = local_id(item) {
                written.insert(id);
            }
        }
        StructuredStatement::Using { resource, .. } => {
            if let Some(id) = local_id(resource) {
                written.insert(id);
            }
        }
        StructuredStatement::Try {
            exception: Some(exception),
            catches,
            ..
        } => {
            if let Some(id) = local_id(exception) {
                written.insert(id);
            }
            for clause in catches.iter() {
                if let Some(clause_exception) = &clause.exception
                    && let Some(id) = local_id(clause_exception)
                {
                    written.insert(id);
                }
            }
        }
        _ => {}
    }

    for child in entry_children_refs(statement) {
        collect_writes(child, written, parameters, fields, unknown, elements);
    }
}

/// 式子读的东西从 `from` 那句之后到循环结束都不变（读内存的原子要求这段没有存储和调用）。
fn stable(
    value: &Affine,
    output: &[StructuredStatement],
    from: usize,
    loop_stmt: &StructuredStatement,
) -> bool {
    let mut block_statements: Vec<StructuredStatement> = output[from + 1..].to_vec();
    block_statements.push(loop_stmt.clone());
    let synthetic_block = StructuredStatement::Block {
        statements: Arc::from(block_statements),
        evidence: loop_stmt.evidence().clone(),
    };
    let writes = writes_of(&synthetic_block);
    value.terms.iter().all(|term| {
        SemanticExpressionWalk::all(Some(&Arc::new(term.atom.clone())))
            .iter()
            .all(|node| match &node.kind {
                SemanticExpressionKind::Local { id, .. } => !writes.locals.contains(id),
                SemanticExpressionKind::Parameter { index, .. } => {
                    !writes.parameters.contains(index)
                }
                SemanticExpressionKind::Constant { .. } => true,
                // 数组长度不会变，数组局部不变就行。
                SemanticExpressionKind::Call {
                    display_name,
                    receiver: Some(receiver),
                    ..
                } if matches!(display_name.as_ref(), "get_Length" | "Length")
                    && ManagedArrayType::is_array(&receiver.ty) =>
                {
                    true
                }
                SemanticExpressionKind::Field {
                    key,
                    receiver: Some(receiver),
                    ..
                } if matches!(key.name.as_ref(), "Length" | "max_length")
                    && ManagedArrayType::is_array(&receiver.ty) =>
                {
                    true
                }
                // 托管内存：写数组元素改不了字段，写字段 f 改不了别的字段；getter 不知道读哪个字段，有字段写就不算。
                SemanticExpressionKind::Field { key, .. } => {
                    !writes.unknown && !writes.fields.contains(key.name.as_ref())
                }
                SemanticExpressionKind::Call { .. } => !writes.unknown && writes.fields.is_empty(),
                _ => !writes.memory,
            })
    })
}

// ---- Σ 系数·原子 + 常数。原子是不再往下拆的纯表达式，按结构比。----

#[derive(Clone)]
struct AffineTerm {
    atom: SemanticExpression,
    scale: i64,
}

#[derive(Clone)]
struct Affine {
    terms: Vec<AffineTerm>,
    offset: i64,
}

impl Affine {
    fn is_constant(&self) -> bool {
        self.terms.is_empty()
    }

    fn constant(value: i64) -> Self {
        Self {
            terms: Vec::new(),
            offset: value,
        }
    }

    fn atom(expression: &SemanticExpression) -> Self {
        Self {
            terms: vec![AffineTerm {
                atom: expression.clone(),
                scale: 1,
            }],
            offset: 0,
        }
    }

    fn of(expression: &SemanticExpression) -> Option<Self> {
        Self::of_depth(expression, 0)
    }

    fn of_depth(expression: &SemanticExpression, depth: i32) -> Option<Self> {
        if depth > 8 || matches!(expression.ty, TypeConstraint::Float { .. }) {
            return None;
        }

        if let Some(constant) = SemanticConstants::try_int64(expression) {
            return Some(Self::constant(constant));
        }

        let peeled = peel(expression)?;
        if !std::ptr::eq(peeled, expression) {
            return Self::of_depth(peeled, depth + 1);
        }

        match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "-") => {
                let left_affine = Self::of_depth(left, depth + 1)?;
                let right_affine = Self::of_depth(right, depth + 1)?;
                if operator.as_ref() == "+" {
                    Some(left_affine.plus(&right_affine))
                } else {
                    Some(left_affine.minus(&right_affine))
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "*" => {
                if let Some(factor) = SemanticConstants::try_int64(right)
                    && let Some(scaled) = Self::of_depth(left, depth + 1)
                {
                    return Some(scaled.times(factor));
                }
                if let Some(factor) = SemanticConstants::try_int64(left)
                    && let Some(scaled) = Self::of_depth(right, depth + 1)
                {
                    return Some(scaled.times(factor));
                }
                None
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "<<" => {
                let amount = SemanticConstants::try_int64(right)?;
                if !(amount > 0 && amount < 32) {
                    return None;
                }
                let shifted = Self::of_depth(left, depth + 1)?;
                Some(shifted.times(1i64 << (amount as i32)))
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "arm64.add" && arguments.len() == 2 => {
                let left_affine = Self::of_depth(&arguments[0], depth + 1)?;
                let right_affine = Self::of_depth(&arguments[1], depth + 1)?;
                Some(left_affine.plus(&right_affine))
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "arm64.sub" && arguments.len() == 2 => {
                let left_affine = Self::of_depth(&arguments[0], depth + 1)?;
                let right_affine = Self::of_depth(&arguments[1], depth + 1)?;
                Some(left_affine.minus(&right_affine))
            }
            SemanticExpressionKind::Unary {
                operator, operand, ..
            } if matches!(operator.as_ref(), "-" | "neg") => {
                let inner = Self::of_depth(operand, depth + 1)?;
                Some(inner.times(-1))
            }
            SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Field { .. } => Some(Self::atom(expression)),
            SemanticExpressionKind::Call { .. }
                if InlinedAccessorPurity::is_pure_load(expression) =>
            {
                Some(Self::atom(expression))
            }
            _ => None,
        }
    }

    fn plus(&self, other: &Self) -> Self {
        let mut terms = self.terms.clone();
        for term in &other.terms {
            let at = terms
                .iter()
                .position(|item| StructuralEquality::equal_expression(&item.atom, &term.atom));
            match at {
                None => terms.push(term.clone()),
                Some(at) => {
                    if terms[at].scale.wrapping_add(term.scale) == 0 {
                        terms.remove(at);
                    } else {
                        terms[at].scale = terms[at].scale.wrapping_add(term.scale);
                    }
                }
            }
        }

        Self {
            terms,
            offset: self.offset.wrapping_add(other.offset),
        }
    }

    fn minus(&self, other: &Self) -> Self {
        self.plus(&other.times(-1))
    }

    fn try_plus(&self, other: &Self) -> Option<Self> {
        let next_offset = (self.offset as i128) + (other.offset as i128);
        if next_offset < i64::MIN as i128 || next_offset > i64::MAX as i128 {
            return None;
        }
        let mut terms = self.terms.clone();
        for term in &other.terms {
            let at = terms
                .iter()
                .position(|item| StructuralEquality::equal_expression(&item.atom, &term.atom));
            match at {
                None => terms.push(term.clone()),
                Some(at) => {
                    let next_scale = (terms[at].scale as i128) + (term.scale as i128);
                    if next_scale < i64::MIN as i128 || next_scale > i64::MAX as i128 {
                        return None;
                    }
                    if next_scale == 0 {
                        terms.remove(at);
                    } else {
                        terms[at].scale = next_scale as i64;
                    }
                }
            }
        }
        Some(Self {
            terms,
            offset: next_offset as i64,
        })
    }

    fn try_minus(&self, other: &Self) -> Option<Self> {
        self.try_plus(&other.try_times(-1)?)
    }

    fn try_times(&self, factor: i64) -> Option<Self> {
        if factor == 0 {
            return Some(Self::constant(0));
        }
        let next_offset = (self.offset as i128) * (factor as i128);
        if next_offset < i64::MIN as i128 || next_offset > i64::MAX as i128 {
            return None;
        }
        let mut terms = Vec::with_capacity(self.terms.len());
        for term in &self.terms {
            let next_scale = (term.scale as i128) * (factor as i128);
            if next_scale < i64::MIN as i128 || next_scale > i64::MAX as i128 {
                return None;
            }
            terms.push(AffineTerm {
                atom: term.atom.clone(),
                scale: next_scale as i64,
            });
        }
        Some(Self {
            terms,
            offset: next_offset as i64,
        })
    }

    /// 常数按类型的宽度回绕（32 位的 -1 可能记成 4294967295）。
    fn wrapped_to(&self, ty: &TypeConstraint) -> Self {
        match ty {
            TypeConstraint::Integer {
                width: 32,
                signedness,
                ..
            } if *signedness != Signedness::Unsigned => Self {
                terms: self.terms.clone(),
                offset: self.offset as i32 as i64,
            },
            _ => self.clone(),
        }
    }

    fn times(&self, factor: i64) -> Self {
        if factor == 0 {
            Self::constant(0)
        } else {
            Self {
                terms: self
                    .terms
                    .iter()
                    .map(|term| AffineTerm {
                        atom: term.atom.clone(),
                        scale: term.scale.wrapping_mul(factor),
                    })
                    .collect(),
                offset: self.offset.wrapping_mul(factor),
            }
        }
    }

    /// 每项都除得尽时的商；除不尽（圈数不是整数）为空。
    fn divided_by(&self, divisor: i64) -> Option<Self> {
        if divisor != 0
            && self.offset % divisor == 0
            && self.terms.iter().all(|term| term.scale % divisor == 0)
        {
            Some(Self {
                terms: self
                    .terms
                    .iter()
                    .map(|term| AffineTerm {
                        atom: term.atom.clone(),
                        scale: term.scale / divisor,
                    })
                    .collect(),
                offset: self.offset / divisor,
            })
        } else {
            None
        }
    }

    fn build(
        &self,
        ty: &TypeConstraint,
        evidence: &khymics_core::evidence::EvidenceSet,
    ) -> Arc<SemanticExpression> {
        let mut built: Option<Arc<SemanticExpression>> = None;
        let mut terms = self.terms.clone();
        // OrderBy(term => term.Scale < 0 ? 1 : 0)：稳定排序。
        terms.sort_by_key(|term| if term.scale < 0 { 1 } else { 0 });
        for term in &terms {
            let magnitude = term.scale.wrapping_abs();
            let factor = if magnitude == 1 {
                Arc::new(term.atom.clone())
            } else {
                binary_expr(
                    "*",
                    Arc::new(term.atom.clone()),
                    const_expr(magnitude, ty, evidence),
                    ty,
                    evidence,
                )
            };
            built = Some(match built {
                None => {
                    if term.scale < 0 {
                        Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Unary {
                                operator: Arc::from("-"),
                                operand: factor,
                            },
                            ty: ty.clone(),
                            evidence: evidence.clone(),
                        })
                    } else {
                        factor
                    }
                }
                Some(built_expr) => binary_expr(
                    if term.scale < 0 { "-" } else { "+" },
                    built_expr,
                    factor,
                    ty,
                    evidence,
                ),
            });
        }

        let Some(built) = built else {
            return const_expr(self.offset, ty, evidence);
        };

        if self.offset == 0 {
            built
        } else {
            binary_expr(
                if self.offset < 0 { "-" } else { "+" },
                built,
                const_expr(self.offset.wrapping_abs(), ty, evidence),
                ty,
                evidence,
            )
        }
    }
}
