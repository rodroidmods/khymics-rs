//! Port of `Khymics.Decompiler/Structuring/StructuredFlagLoopPass.cs` (317 lines):
//! 消 goto 时用来「回到循环头」的控制标志，能写成 `continue` 就写成 `continue`：
//! `do { f = false; …; f = true; …; if (!f) { R } } while (f);` 就是 `while (true) { …; continue; …; R; break; }`。
//! 标志只在「正在跳回去」时为真：置真之后到循环尾只剩被它跳过的守卫，所以那一句就是 continue，守卫就是守卫里的语句。
//! 跳转在 try / catch 里也一样（C# 只不许跳出 finally），消除时因此才要用标志的正是这种（BlockDefenders DownloadMgr 的版本比较循环）。
//! 只认这个循环自己专用的标志；置真的地方之后还有不受它守卫的语句（那句置真之后还要执行），或者在内层循环、switch、using 里（continue 改绑或要另算），就不动。
//! 消 goto 也会留下只走一圈的 `while (true)`（见 `OnePass`），一并去掉。

use std::cell::Cell;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk as CoreExpressionWalk, SemanticStatementKind, Signedness,
    TypeConstraint,
};

use crate::semantics::semantic_constants::SemanticConstants;

use super::structured_ast::StructuredStatement;
use super::structured_continuation::StructuredContinuation;
use super::structured_dump::StructuredDump;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredFlagLoopPass : IStructuredResugaringPass`。
pub struct StructuredFlagLoopPass;

impl Default for StructuredFlagLoopPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredFlagLoopPass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredFlagLoopPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let mut rewriter = Rewriter {
            total: StructuredExpressionWalk::count_locals(&body),
            changed: Cell::new(false),
        };
        // 去掉只走一圈的循环之后，外层的标志循环才看得全。
        let mut result = rewriter.visit(&body);
        let mut round = 0;
        while rewriter.changed.get() && round < 4 {
            rewriter.total = StructuredExpressionWalk::count_locals(&result);
            rewriter.changed.set(false);
            result = rewriter.visit(&result);
            round += 1;
        }
        if result == *body || StructuredDump::key(&result) == StructuredDump::key(&body) {
            body
        } else {
            Box::new(result)
        }
    }
}

struct Rewriter {
    total: IndexMap<i32, i32>,
    changed: Cell<bool>,
}

impl Rewriter {
    /// C# 局部函数 `Visit`（`changed` 用 Cell 表达闭包捕获的同一变量）。
    fn visit(&self, block: &StructuredStatement) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return block.clone();
        };
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        for statement in statements.iter() {
            if let StructuredStatement::While {
                condition, body, ..
            } = statement
                && matches!(
                    &condition.kind,
                    SemanticExpressionKind::Constant {
                        value: ConstValue::Bool(true),
                        ..
                    }
                )
                && let Some(straight) = one_pass(body, false)
            {
                self.changed.set(true);
                output.extend(statements_of(&self.visit(&straight)).iter().cloned());
                continue;
            }

            // C# `StructuredStatement.DoWhile loop when Dedicated(loop, total) is { } flag && Loop(loop, flag) is { } rewritten => Mark(rewritten)`。
            let flag_rewrite = match statement {
                StructuredStatement::DoWhile { .. } => candidate(statement, &self.total)
                    .and_then(|(flag, keep_reset)| loop_rewrite(statement, flag, keep_reset)),
                _ => None,
            };
            let next = if let Some(rewritten) = flag_rewrite {
                self.changed.set(true);
                rewritten
            } else {
                match statement {
                    StructuredStatement::Block { .. } => self.visit(statement),
                    StructuredStatement::If {
                        condition,
                        then,
                        otherwise,
                        evidence,
                    } => StructuredStatement::If {
                        condition: condition.clone(),
                        then: Box::new(self.visit(then)),
                        otherwise: otherwise
                            .as_ref()
                            .map(|otherwise| Box::new(self.visit(otherwise))),
                        evidence: evidence.clone(),
                    },
                    StructuredStatement::While {
                        condition,
                        body,
                        evidence,
                        ..
                    } => StructuredStatement::While {
                        condition: condition.clone(),
                        body: Box::new(self.visit(body)),
                        evidence: evidence.clone(),
                    },
                    StructuredStatement::DoWhile {
                        body,
                        condition,
                        evidence,
                    } => StructuredStatement::DoWhile {
                        body: Box::new(self.visit(body)),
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
                        body: Box::new(self.visit(body)),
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
                        body: Box::new(self.visit(body)),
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
                        body: Box::new(self.visit(body)),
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
                                .map(|item| match item {
                                    StructuredStatement::SwitchCase {
                                        matches,
                                        body,
                                        evidence,
                                        includes_default,
                                    } => StructuredStatement::SwitchCase {
                                        matches: matches.clone(),
                                        body: Box::new(self.visit(body)),
                                        evidence: evidence.clone(),
                                        includes_default: *includes_default,
                                    },
                                    other => other.clone(),
                                })
                                .collect::<Vec<_>>(),
                        ),
                        default: Box::new(self.visit(default)),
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
                        body: Box::new(self.visit(body)),
                        handler: Box::new(self.visit(handler)),
                        evidence: evidence.clone(),
                        exception: exception.clone(),
                        catch_type: catch_type.clone(),
                        is_finally: *is_finally,
                        catches: catches.clone(),
                        finally: finally.clone(),
                        is_fault: *is_fault,
                    },
                    other => other.clone(),
                }
            };
            output.push(next);
        }
        with_statements(block, output)
    }
}

/// <summary>
/// `while (true) { S; if (c) { x; break; } break; }` 其实只走一圈：体走到底一定离开循环，体里没有 `continue`，每个 `break` 都在尾位置（去掉之后正好落到循环后面）。
/// 返回去掉循环之后的语句；不是这样为 null。`leavesAtEnd`：落到这张表末尾就是离开循环。
/// </summary>
fn one_pass(block: &StructuredStatement, leaves_at_end: bool) -> Option<StructuredStatement> {
    let statements = statements_of(block);
    if statements.is_empty() {
        return if leaves_at_end {
            Some(block.clone())
        } else {
            None
        };
    }
    let last = statements[statements.len() - 1].clone();
    let prefix_statements: Vec<StructuredStatement> = statements[..statements.len() - 1].to_vec();
    let prefix = with_statements(block, prefix_statements);
    if matches!(last, StructuredStatement::Break { .. }) {
        return one_pass(&prefix, true);
    }
    if statements_of(&prefix).iter().any(jumps) {
        return None;
    }
    match &last {
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } => {
            let then_block = one_pass(then, leaves_at_end);
            let otherwise_block = otherwise
                .as_ref()
                .map(|alternative| one_pass(alternative, leaves_at_end));
            if then_block.is_none()
                || if otherwise.is_none() {
                    !leaves_at_end
                } else {
                    otherwise_block.as_ref().is_none_or(|item| item.is_none())
                }
            {
                return None;
            }
            let then_block = then_block.expect("checked above");
            let otherwise_flat = otherwise_block.flatten();
            let new_else = match &otherwise_flat {
                Some(block) if statements_of(block).is_empty() => None,
                Some(block) => Some(Box::new(block.clone())),
                None => None,
            };
            let mut new_statements: Vec<StructuredStatement> = statements.to_vec();
            let last_index = new_statements.len() - 1;
            new_statements[last_index] = StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(then_block),
                otherwise: new_else,
                evidence: evidence.clone(),
            };
            Some(with_statements(block, new_statements))
        }
        StructuredStatement::Semantic { statement, .. }
            if matches!(
                statement.kind,
                SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. }
            ) =>
        {
            Some(block.clone())
        }
        _ => {
            if leaves_at_end && !jumps(&last) {
                Some(block.clone())
            } else {
                None
            }
        }
    }
}

/// <summary>语句里有绑到外面这个循环的 `break` / `continue`，或者 goto、标签。内层循环自己的不算，switch 里只有 `continue` 算。</summary>
fn jumps(statement: &StructuredStatement) -> bool {
    jumps_out(statement, false)
}

fn jumps_out(statement: &StructuredStatement, inside_switch: bool) -> bool {
    match statement {
        StructuredStatement::Break { .. } => !inside_switch,
        StructuredStatement::Continue { .. }
        | StructuredStatement::Goto { .. }
        | StructuredStatement::Label { .. } => true,
        StructuredStatement::Block { statements, .. } => {
            statements.iter().any(|item| jumps_out(item, inside_switch))
        }
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            jumps_out(then, inside_switch)
                || otherwise
                    .as_ref()
                    .is_some_and(|otherwise| jumps_out(otherwise, inside_switch))
        }
        StructuredStatement::Switch { cases, default, .. } => {
            cases.iter().any(|item| match item {
                StructuredStatement::SwitchCase { body, .. } => jumps_out(body, true),
                _ => false,
            }) || jumps_out(default, true)
        }
        StructuredStatement::Using { body, .. } => jumps_out(body, inside_switch),
        StructuredStatement::Try { body, handler, .. } => {
            jumps_out(body, inside_switch) || jumps_out(handler, inside_switch)
        }
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::For { body, .. }
        | StructuredStatement::ForEach { body, .. } => has_label_or_goto(body),
        _ => false,
    }
}

fn has_label_or_goto(statement: &StructuredStatement) -> bool {
    match statement {
        StructuredStatement::Goto { .. } | StructuredStatement::Label { .. } => true,
        StructuredStatement::Block { statements, .. } => statements.iter().any(has_label_or_goto),
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            has_label_or_goto(then)
                || otherwise
                    .as_ref()
                    .is_some_and(|otherwise| has_label_or_goto(otherwise))
        }
        StructuredStatement::Switch { cases, default, .. } => {
            cases.iter().any(|item| match item {
                StructuredStatement::SwitchCase { body, .. } => has_label_or_goto(body),
                _ => false,
            }) || has_label_or_goto(default)
        }
        StructuredStatement::Using { body, .. } => has_label_or_goto(body),
        StructuredStatement::Try { body, handler, .. } => {
            has_label_or_goto(body) || has_label_or_goto(handler)
        }
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::For { body, .. }
        | StructuredStatement::ForEach { body, .. } => has_label_or_goto(body),
        _ => false,
    }
}

/// <summary>循环条件就是这个局部、体的第一句把它清零。标志若还在循环外出现，保留每圈清零以维持循环后的值。</summary>
fn candidate(statement: &StructuredStatement, total: &IndexMap<i32, i32>) -> Option<(i32, bool)> {
    let StructuredStatement::DoWhile {
        body, condition, ..
    } = statement
    else {
        return None;
    };
    let SemanticExpressionKind::Local { id: flag_id, .. } = &condition.kind else {
        return None;
    };
    let first = statements_of(body).first()?;
    let StructuredStatement::Semantic {
        statement: first_statement,
        ..
    } = first
    else {
        return None;
    };
    let SemanticStatementKind::Assign { target, value } = &first_statement.kind else {
        return None;
    };
    let SemanticExpressionKind::Local { id: first_id, .. } = &target.kind else {
        return None;
    };
    if *first_id != *flag_id || !is_false(value) {
        return None;
    }
    let inside = StructuredExpressionWalk::count_locals(statement)
        .get(flag_id)
        .copied()
        .unwrap_or(0);
    let keep_reset = inside != total.get(flag_id).copied().unwrap_or(0);
    Some((*flag_id, keep_reset))
}

fn loop_rewrite(
    statement: &StructuredStatement,
    flag: i32,
    keep_reset: bool,
) -> Option<StructuredStatement> {
    let StructuredStatement::DoWhile { body, evidence, .. } = statement else {
        return None;
    };
    let first_statement = statements_of(body).first()?.clone();
    let rest: Vec<StructuredStatement> = statements_of(body).iter().skip(1).cloned().collect();
    let rest_block = with_statements(body, rest);
    let mut raised = false;
    let body_block = walk(&rest_block, flag, &mut raised)?;
    if !raised {
        return None;
    }
    let mut new_statements: Vec<StructuredStatement> = statements_of(&body_block).to_vec();
    if keep_reset {
        new_statements.insert(0, first_statement);
    }
    new_statements.push(StructuredStatement::Break {
        evidence: evidence.clone(),
    });
    Some(StructuredStatement::While {
        condition: Arc::new(constant_true(evidence)),
        body: Box::new(with_statements(&body_block, new_statements)),
        evidence: evidence.clone(),
    })
}

/// <summary>改写一张语句表；`raised`：走完这张表时标志可能已经为真（后面的语句都得受它守卫）。认不了为 null。</summary>
fn walk(block: &StructuredStatement, flag: i32, raised: &mut bool) -> Option<StructuredStatement> {
    *raised = false;
    let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements_of(block).len());
    for statement in statements_of(block).iter() {
        // 标志为真时这一句不执行，为假时就是守卫里的语句。
        if let Some(when_clear) = guard(statement, flag) {
            let kept = match &when_clear {
                Some(clear) => {
                    let mut kept_raised = false;
                    walk(clear, flag, &mut kept_raised)?
                }
                None => StructuredStatementFactory::block(Vec::<StructuredStatement>::new()),
            };
            output.extend(statements_of(&kept).iter().cloned());
            continue;
        }

        if *raised {
            return None;
        }

        match statement {
            StructuredStatement::Semantic {
                statement: semantic,
                ..
            } if matches!(
                &semantic.kind,
                SemanticStatementKind::Assign { target, value }
                    if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == flag)
                        && is_true(value)
            ) =>
            {
                output.push(StructuredStatement::Continue {
                    evidence: statement.evidence().clone(),
                });
                *raised = true;
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } if mentions(statement, flag) => {
                if mentions_expression(condition, flag) {
                    return None;
                }
                let mut then_raised = false;
                let then_block = walk(then, flag, &mut then_raised)?;
                let mut else_raised = false;
                let otherwise_block = match otherwise {
                    Some(other) => Some(walk(other, flag, &mut else_raised)?),
                    None => None,
                };
                if otherwise.is_some() && otherwise_block.is_none() {
                    return None;
                }
                // then 臂自己转移走时 else 不用写：`if (c) { return false; } continue;`。
                let then_last_transfers = statements_of(&then_block)
                    .last()
                    .is_some_and(StructuredContinuation::always_transfers);
                if let Some(otherwise_block) = &otherwise_block
                    && then_last_transfers
                {
                    output.push(StructuredStatement::If {
                        condition: condition.clone(),
                        then: Box::new(then_block),
                        otherwise: None,
                        evidence: evidence.clone(),
                    });
                    output.extend(statements_of(otherwise_block).iter().cloned());
                } else {
                    output.push(StructuredStatement::If {
                        condition: condition.clone(),
                        then: Box::new(then_block),
                        otherwise: otherwise_block.map(|block| Box::new(block)),
                        evidence: evidence.clone(),
                    });
                }
                *raised = true;
            }
            StructuredStatement::Block { .. } if mentions(statement, flag) => {
                let mut nested_raised = false;
                let inner = walk(statement, flag, &mut nested_raised)?;
                output.push(inner);
                *raised = nested_raised;
            }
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
            } if mentions(statement, flag) => {
                if *is_finally && mentions(handler, flag) {
                    return None;
                }
                if catches.iter().any(|clause| {
                    mentions(&clause.body, flag)
                        || clause
                            .filter
                            .as_deref()
                            .is_some_and(|filter| mentions_expression(filter, flag))
                }) || finally
                    .as_deref()
                    .is_some_and(|finally| mentions(finally, flag))
                {
                    return None;
                }
                let mut body_raised = false;
                let Some(tried) = walk(body, flag, &mut body_raised) else {
                    return None;
                };
                let mut handler_raised = false;
                let Some(handled) = walk(handler, flag, &mut handler_raised) else {
                    return None;
                };
                output.push(StructuredStatement::Try {
                    body: Box::new(tried),
                    handler: Box::new(handled),
                    evidence: evidence.clone(),
                    exception: exception.clone(),
                    catch_type: catch_type.clone(),
                    is_finally: *is_finally,
                    catches: catches.clone(),
                    finally: finally.clone(),
                    is_fault: *is_fault,
                });
                *raised = true;
            }
            _ => {
                if matches!(statement, StructuredStatement::Continue { .. })
                    || mentions(statement, flag)
                {
                    return None;
                }
                output.push(statement.clone());
            }
        }
    }
    Some(with_statements(block, output))
}

/// <summary>`if (!f) { R }` / `if (f) { } else { R }` 的 R。条件里除了这个标志没有别的。then 臂有语句的 `if (f)`（标志为真时要做事）不是守卫。</summary>
/// 外层 `Some` 表示是守卫，内层是 `WhenClear`（可空的 else 块）。
fn guard(statement: &StructuredStatement, flag: i32) -> Option<Option<Box<StructuredStatement>>> {
    let StructuredStatement::If {
        condition,
        then,
        otherwise,
        ..
    } = statement
    else {
        return None;
    };
    match &condition.kind {
        SemanticExpressionKind::Unary { operator, operand }
            if operator.as_ref() == "!"
                && matches!(&operand.kind, SemanticExpressionKind::Local { id, .. } if *id == flag)
                && otherwise.is_none() =>
        {
            Some(Some(then.clone()))
        }
        SemanticExpressionKind::Local { id, .. }
            if *id == flag && statements_of(then).is_empty() =>
        {
            Some(otherwise.clone())
        }
        _ => None,
    }
}

fn mentions(statement: &StructuredStatement, flag: i32) -> bool {
    StructuredExpressionWalk::count_locals(statement).contains_key(&flag)
}

fn mentions_expression(expression: &SemanticExpression, flag: i32) -> bool {
    let wrapped = Arc::new(expression.clone());
    CoreExpressionWalk::all(Some(&wrapped))
        .iter()
        .any(|local| matches!(&local.kind, SemanticExpressionKind::Local { id, .. } if *id == flag))
}

fn is_true(value: &SemanticExpression) -> bool {
    matches!(
        &value.kind,
        SemanticExpressionKind::Constant {
            value: ConstValue::Bool(true),
            ..
        }
    ) || SemanticConstants::try_int64(value) == Some(1)
}

fn is_false(value: &SemanticExpression) -> bool {
    matches!(
        &value.kind,
        SemanticExpressionKind::Constant {
            value: ConstValue::Bool(false),
            ..
        }
    ) || SemanticConstants::try_int64(value) == Some(0)
}

fn constant_true(evidence: &EvidenceSet) -> SemanticExpression {
    SemanticExpression {
        kind: SemanticExpressionKind::Constant {
            value: ConstValue::Bool(true),
            written_to_register: false,
        },
        ty: TypeConstraint::Integer {
            width: 1,
            signedness: Signedness::Unsigned,
            evidence: evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        },
        evidence: evidence.clone(),
    }
}

fn statements_of(statement: &StructuredStatement) -> &[StructuredStatement] {
    match statement {
        StructuredStatement::Block { statements, .. } => statements,
        _ => &[],
    }
}

fn with_statements(
    block: &StructuredStatement,
    statements: Vec<StructuredStatement>,
) -> StructuredStatement {
    match block {
        StructuredStatement::Block { evidence, .. } => StructuredStatement::Block {
            statements: Arc::from(statements),
            evidence: evidence.clone(),
        },
        _ => StructuredStatement::Block {
            statements: Arc::from(statements),
            evidence: block.evidence().clone(),
        },
    }
}
