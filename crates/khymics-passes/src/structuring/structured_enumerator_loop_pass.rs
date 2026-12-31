//! Port of `Khymics.Decompiler/Structuring/StructuredEnumeratorLoopPass.cs` (580 lines):
//! 循环里提前离开的 `foreach`（`foreach (x in c) { if (p(x)) { 找到; break; } }`）归约出来不是 `while (e.MoveNext())`：
//! 跳出循环的那条路和取完的那条路在机器码里汇合，于是循环头的测试被包在循环体里：
//! - `do { f = e.MoveNext(); if (!f) break; 体 } while (条件);`（f 随后被测，区分两条路）；
//! - `do { if (!e.MoveNext()) { X; break; } 体 } while (条件);`；
//! - `while (true) { if (e.MoveNext()) { 体 } else { X } 尾 }`：体落下去就是跳出（体里的 continue 才是下一轮），尾只走一次。
//!
//! 这里按控制流等价地写回 `while (e.MoveNext())`，下一趟就能收成 foreach：取完才做的 X 留在循环后面，用一个标志和提前离开区分；
//! X 只是给局部赋常量时可以提到循环前面（那些局部在体里另用一个局部，离开时才写回）。体里有说不清的跳转（goto、标号、跳出这个循环的 break）就不动。
//!
//! NOTE(port): C# 的可变 `StructuredLocalNumbering numbering`（`ref` 穿越各层）在此以
//! `RefCell` 承载、函数取 `&RefCell<StructuredLocalNumbering>`，分配结果与 C# 一致。
//! `Leave` 的 `Func<LeaveParts, StructuredStatement> shape` 落为 `&dyn Fn(&LeaveParts) -> StructuredStatement`。

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionRewrite,
    SemanticExpressionWalk as CoreWalk, SemanticStatement, SemanticStatementKind, Signedness,
    TypeConstraint,
};

use crate::semantics::semantic_constants::SemanticConstants;

use super::structured_ast::StructuredStatement;
use super::structured_continuation::StructuredContinuation;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_for_each_pass::StructuredForEachPass;
use super::structured_jump_scopes::{JumpScope, StructuredRewrite};
use super::structured_labels::StructuredLabels;
use super::structured_local_numbering::StructuredLocalNumbering;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredEnumeratorLoopPass : IStructuredResugaringPass`。
pub struct StructuredEnumeratorLoopPass;

impl Default for StructuredEnumeratorLoopPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredEnumeratorLoopPass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredEnumeratorLoopPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let numbering = RefCell::new(StructuredLocalNumbering::new(&body));
        Box::new(Self::rewrite_block(
            &body,
            &numbering,
            Self::is_void(&context.semantic.return_type),
        ))
    }
}

fn block_items(statement: &StructuredStatement) -> Vec<StructuredStatement> {
    match statement {
        StructuredStatement::Block { statements, .. } => statements.iter().cloned().collect(),
        _ => vec![statement.clone()],
    }
}

fn local_id(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

fn make_block(items: Vec<StructuredStatement>) -> StructuredStatement {
    StructuredStatementFactory::block(items)
}

fn make_block_evidence(
    items: Vec<StructuredStatement>,
    evidence: EvidenceSet,
) -> StructuredStatement {
    StructuredStatement::Block {
        statements: Arc::from(items),
        evidence,
    }
}

impl StructuredEnumeratorLoopPass {
    fn is_void(ty: &TypeConstraint) -> bool {
        matches!(ty, TypeConstraint::ManagedValue { ty: key, .. }
            if key.namespace.as_ref() == "System" && key.name.as_ref() == "Void")
    }

    /// <summary>
    /// 循环走完之后接着的那一句，能代替循环里的 <c>break</c>：后面只有一句 <c>return 局部 / 常量</c>，或者后面什么都没有、这一层是 void 方法体。
    /// 整个尾巴都在循环里（<c>while (true) { if (e.MoveNext()) … else { …; if (k) break; } if (j) break; 尾; break; }</c>）的那种循环提前离开就是方法结束。
    /// </summary>
    fn exit_after(
        block: &StructuredStatement,
        index: usize,
        void_body: bool,
        evidence: &EvidenceSet,
    ) -> Option<StructuredStatement> {
        let items = block_items(block);
        let following = &items[index + 1..];
        if following.is_empty() && void_body {
            return Some(StructuredStatement::Semantic {
                statement: SemanticStatement {
                    kind: SemanticStatementKind::Return { value: None },
                    evidence: evidence.clone(),
                },
                evidence: evidence.clone(),
            });
        }
        if following.len() == 1 {
            if let StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Return { value },
                        ..
                    },
                ..
            } = &following[0]
            {
                let simple = match value {
                    None => true,
                    Some(expr) => matches!(
                        expr.kind,
                        SemanticExpressionKind::Local { .. }
                            | SemanticExpressionKind::Parameter { .. }
                            | SemanticExpressionKind::Constant { .. }
                    ),
                };
                if simple {
                    return Some(following[0].clone());
                }
            }
        }
        None
    }

    fn rewrite_block(
        block: &StructuredStatement,
        numbering: &RefCell<StructuredLocalNumbering>,
        void_body: bool,
    ) -> StructuredStatement {
        let items = block_items(block);
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(items.len());
        for index in 0..items.len() {
            let statement = &items[index];
            // 只有方法体这一层后面什么都没有才等于方法结束。
            let nested = StructuredRewrite::map_children(
                statement,
                JumpScope::root(None),
                &|child, _scope| Self::rewrite_block(child, numbering, false),
            );
            if let StructuredStatement::DoWhile { .. } = &nested
                && let Some(moved) = Self::returning_do_form(&nested, &items[index + 1..])
            {
                output.extend(moved);
                break;
            }
            let exit = Self::exit_after(block, index, void_body, statement.evidence());
            let replaced = match &nested {
                StructuredStatement::DoWhile { .. } => Self::do_form(&nested, numbering),
                StructuredStatement::While { condition, .. }
                    if matches!(
                        &condition.kind,
                        SemanticExpressionKind::Constant {
                            value: ConstValue::Bool(true),
                            ..
                        }
                    ) =>
                {
                    Self::forever_form(&nested, numbering, exit.as_ref())
                }
                StructuredStatement::While { condition, .. }
                    if SemanticConstants::try_int64(condition)
                        .is_some_and(|always| always != 0) =>
                {
                    Self::forever_form(&nested, numbering, exit.as_ref())
                }
                StructuredStatement::Try { .. } => Self::hoisted_constants(&nested),
                _ => None,
            };
            match replaced {
                None => output.push(nested),
                Some(replaced) => output.extend(replaced),
            }
        }
        make_block(output)
    }

    /// <summary>
    /// 提到循环前面的常量赋值落在 try 里（<c>try { v = null; while (e.MoveNext()) … } finally { … }</c>）：赋常量不会抛，处理器也不看那些局部，挪到 try 前面，try 里才是单独一个循环。
    /// </summary>
    fn hoisted_constants(guarded: &StructuredStatement) -> Option<Vec<StructuredStatement>> {
        let StructuredStatement::Try { body, handler, .. } = guarded else {
            return None;
        };
        let body_items = block_items(body);
        // 循环后面的常量赋值（调度器放进 try 的 `num = 0.0;`）同样不会抛：挪到 try 后面。
        let mut end = body_items.len();
        while end > 0 && Self::is_constant_assign(&body_items[end - 1]) {
            end -= 1;
        }
        if end < body_items.len()
            && end > 0
            && matches!(&body_items[end - 1], StructuredStatement::While { condition, .. } if StructuredForEachPass::is_any_move_next(condition))
            && !body_items[end..].iter().any(|statement| {
                StructuredForEachPass::mentions(
                    handler,
                    local_id_of_target(statement).unwrap_or(i32::MIN),
                )
            })
        {
            let kept = Self::try_with_body(guarded, make_block(body_items[..end].to_vec()));
            let mut recovered = Self::hoisted_constants(&kept).unwrap_or_else(|| vec![kept]);
            recovered.extend(body_items[end..].iter().cloned());
            return Some(recovered);
        }

        // 循环后面可以再跟一句 return（foreach 里 break 出来之后的 `return result;` 被抄进了 try）。
        let trailing = if matches!(
            body_items.last(),
            Some(StructuredStatement::Semantic {
                statement: SemanticStatement {
                    kind: SemanticStatementKind::Return { .. },
                    ..
                },
                ..
            })
        ) {
            1
        } else {
            0
        };
        let shortened = &body_items[..body_items.len() - trailing];
        if shortened.is_empty() {
            return None;
        }
        let (leading, loop_statement) = shortened.split_at(shortened.len() - 1);
        let loop_statement = &loop_statement[0];
        let StructuredStatement::While { condition, .. } = loop_statement else {
            return None;
        };
        if leading.is_empty() || !StructuredForEachPass::is_any_move_next(condition) {
            return None;
        }
        if !leading.iter().all(Self::is_constant_assign) {
            return None;
        }
        if leading.iter().any(|statement| {
            StructuredForEachPass::mentions(
                handler,
                local_id_of_target(statement).unwrap_or(i32::MIN),
            )
        }) {
            return None;
        }
        let mut new_body = vec![loop_statement.clone()];
        new_body.extend(body_items[body_items.len() - trailing..].iter().cloned());
        let rebuilt = Self::try_with_body(guarded, make_block(new_body));
        let mut output: Vec<StructuredStatement> = leading.to_vec();
        output.push(rebuilt);
        Some(output)
    }

    fn try_with_body(
        guarded: &StructuredStatement,
        body: StructuredStatement,
    ) -> StructuredStatement {
        let StructuredStatement::Try {
            handler,
            evidence,
            exception,
            catch_type,
            is_finally,
            catches,
            finally,
            is_fault,
            ..
        } = guarded
        else {
            return guarded.clone();
        };
        StructuredStatement::Try {
            body: Box::new(body),
            handler: handler.clone(),
            evidence: evidence.clone(),
            exception: exception.clone(),
            catch_type: catch_type.clone(),
            is_finally: *is_finally,
            catches: catches.clone(),
            finally: finally.clone(),
            is_fault: *is_fault,
        }
    }

    /// <summary>
    /// <c>do { if (!e.MoveNext()) { X; return; } 体 } while (条件); 后面;</c>，后面也不会落出去：源码是 <c>foreach (…) { 体; if (!条件) { 后面 } } X</c>，
    /// 提前离开的路本来就走不到 X，用不着标志。「后面」是挪进去，不是抄。
    /// </summary>
    fn returning_do_form(
        loop_statement: &StructuredStatement,
        following: &[StructuredStatement],
    ) -> Option<Vec<StructuredStatement>> {
        let StructuredStatement::DoWhile {
            body,
            condition,
            evidence,
        } = loop_statement
        else {
            return None;
        };
        let items = block_items(body);
        if items.is_empty() {
            return None;
        }
        let StructuredStatement::If {
            condition: test_condition,
            then,
            otherwise,
            ..
        } = &items[0]
        else {
            return None;
        };
        if otherwise.is_some() {
            return None;
        }
        let (enumerator, negated) = Self::try_move_next(test_condition)?;
        if !negated {
            return None;
        }
        let _ = enumerator;
        let then_items = block_items(then);
        if then_items.is_empty() {
            return None;
        }
        if matches!(then_items.last(), Some(StructuredStatement::Break { .. })) {
            return None;
        }
        if then_items
            .last()
            .is_some_and(StructuredContinuation::can_complete_normally)
        {
            return None;
        }
        let rest = &items[1..];
        if !Self::plain(&then_items, false) || !Self::plain(rest, false) {
            return None;
        }
        if following.is_empty() {
            return None;
        }
        if following
            .last()
            .is_some_and(StructuredContinuation::can_complete_normally)
        {
            return None;
        }
        if !Self::plain(following, false) {
            return None;
        }
        let iterate = match &test_condition.kind {
            SemanticExpressionKind::Unary { operand, .. } => operand.clone(),
            _ => return None,
        };
        let mut body_items: Vec<StructuredStatement> = rest.to_vec();
        body_items.push(StructuredStatement::If {
            condition: StructuredStatementFactory::negate(condition),
            then: Box::new(make_block(following.to_vec())),
            otherwise: None,
            evidence: evidence.clone(),
        });
        let mut output = vec![StructuredStatement::While {
            condition: iterate,
            body: Box::new(make_block(body_items)),
            evidence: evidence.clone(),
        }];
        output.extend(then_items);
        Some(output)
    }

    /// <summary><c>do { 取下一个; 取完就离开; 体 } while (条件);</c></summary>
    fn do_form(
        loop_statement: &StructuredStatement,
        numbering: &RefCell<StructuredLocalNumbering>,
    ) -> Option<Vec<StructuredStatement>> {
        let StructuredStatement::DoWhile {
            body,
            condition,
            evidence,
        } = loop_statement
        else {
            return None;
        };
        let statements = block_items(body);
        // 第一支：flag 赋值 + 出口 if。
        if statements.len() >= 2
            && let StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind:
                            SemanticStatementKind::Assign {
                                target: flag_target,
                                value: move_next,
                            },
                        ..
                    },
                ..
            } = &statements[0]
            && let Some(flag_id) = local_id(flag_target)
            && StructuredForEachPass::is_any_move_next(move_next)
            && let StructuredStatement::If {
                condition: exit_condition,
                then: exit_then,
                otherwise: exit_else,
                ..
            } = &statements[1]
        {
            let after_flag = &statements[2..];
            let mut matched = false;
            let mut exit_branch: Vec<StructuredStatement> = Vec::new();
            let mut body_stmts: Vec<StructuredStatement> = Vec::new();
            if exit_else.is_none() && StructuredForEachPass::is_negation_of(exit_condition, flag_id)
            {
                exit_branch = block_items(exit_then);
                body_stmts = after_flag.to_vec();
                matched = true;
            } else if let Some(positive_else) = exit_else
                && after_flag.is_empty()
                && local_id(exit_condition) == Some(flag_id)
            {
                exit_branch = block_items(positive_else);
                body_stmts = block_items(exit_then);
                matched = true;
            } else if let Some(negated_otherwise) = exit_else
                && after_flag.is_empty()
                && StructuredForEachPass::is_negation_of(exit_condition, flag_id)
            {
                exit_branch = block_items(exit_then);
                body_stmts = block_items(negated_otherwise);
                matched = true;
            }
            if matched {
                let exit_shape_ok = matches!(&exit_branch[..], [StructuredStatement::Break { .. }])
                    || matches!(
                        &exit_branch[..],
                        [
                            StructuredStatement::Semantic {
                                statement: SemanticStatement {
                                    kind: SemanticStatementKind::Assign { .. },
                                    ..
                                },
                                ..
                            },
                            StructuredStatement::Break { .. }
                        ]
                    );
                let extra_ok = exit_branch.len() == 1
                    || (exit_branch.len() == 2
                        && matches!(&exit_branch[0], StructuredStatement::Semantic {
                            statement: SemanticStatement { kind: SemanticStatementKind::Assign { target, value }, .. },
                            ..
                        } if local_id(target) == Some(flag_id)
                            && (matches!(&value.kind, SemanticExpressionKind::Constant { value: ConstValue::Bool(false), .. })
                                || SemanticConstants::try_int64(value) == Some(0))));
                if exit_shape_ok
                    && extra_ok
                    && Self::plain(&body_stmts, false)
                    && !body_stmts
                        .iter()
                        .any(|statement| StructuredForEachPass::mentions(statement, flag_id))
                    && !CoreWalk::all(Some(condition))
                        .iter()
                        .any(|local| local_id(local) == Some(flag_id))
                {
                    let flag_expr: Arc<SemanticExpression> = flag_target.clone();
                    let mut while_body: Vec<StructuredStatement> = body_stmts.clone();
                    while_body.push(StructuredStatement::If {
                        condition: StructuredStatementFactory::negate(condition),
                        then: Box::new(make_block(vec![
                            Self::assign(
                                &flag_expr,
                                &Self::true_expr(&flag_expr, evidence),
                                evidence,
                            ),
                            StructuredStatement::Break {
                                evidence: evidence.clone(),
                            },
                        ])),
                        otherwise: None,
                        evidence: evidence.clone(),
                    });
                    return Some(vec![
                        Self::assign(
                            &flag_expr,
                            &Self::false_expr(&flag_expr, evidence),
                            evidence,
                        ),
                        StructuredStatement::While {
                            condition: move_next.clone(),
                            body: Box::new(make_block(while_body)),
                            evidence: evidence.clone(),
                        },
                    ]);
                }
            }
        }

        // 第二支：单条 split if。
        if statements.len() == 1
            && let StructuredStatement::If {
                condition: split_condition,
                then: split_then,
                otherwise: Some(split_otherwise),
                ..
            } = &statements[0]
            && let Some((_enumerator, split_negated)) = Self::try_move_next(split_condition)
        {
            let split_body = if split_negated {
                block_items(split_otherwise)
            } else {
                block_items(split_then)
            };
            let split_exit = if split_negated {
                block_items(split_then)
            } else {
                block_items(split_otherwise)
            };
            if matches!(split_exit.last(), Some(StructuredStatement::Break { .. }))
                && Self::plain(&split_body, false)
                && Self::plain(&split_exit[..split_exit.len() - 1], false)
            {
                let split_iterate = if split_negated {
                    match &split_condition.kind {
                        SemanticExpressionKind::Unary { operand, .. } => operand.clone(),
                        _ => return None,
                    }
                } else {
                    split_condition.clone()
                };
                let shape_evidence = evidence.clone();
                return Self::leave(
                    split_iterate,
                    split_exit[..split_exit.len() - 1].to_vec(),
                    split_body,
                    &|parts: &LeaveParts| StructuredStatement::If {
                        condition: StructuredStatementFactory::negate(&parts.condition),
                        then: Box::new(parts.leave.clone()),
                        otherwise: None,
                        evidence: shape_evidence.clone(),
                    },
                    Some(condition.clone()),
                    Vec::new(),
                    evidence.clone(),
                    numbering,
                    0,
                );
            }
        }

        // 第三支：if (!MoveNext) { exhausted; break } rest。
        if statements.len() >= 1
            && let StructuredStatement::If {
                condition: test_condition,
                then: test_then,
                otherwise,
                ..
            } = &statements[0]
            && otherwise.is_none()
            && let Some((_enumerator, negated)) = Self::try_move_next(test_condition)
            && negated
        {
            let then_items = block_items(test_then);
            if matches!(then_items.last(), Some(StructuredStatement::Break { .. })) {
                let exhausted = then_items[..then_items.len() - 1].to_vec();
                let rest = statements[1..].to_vec();
                if Self::plain(&rest, false) && Self::plain(&exhausted, false) {
                    let iterate = match &test_condition.kind {
                        SemanticExpressionKind::Unary { operand, .. } => operand.clone(),
                        _ => return None,
                    };
                    let shape_evidence = evidence.clone();
                    return Self::leave(
                        iterate,
                        exhausted,
                        rest,
                        &|parts: &LeaveParts| StructuredStatement::If {
                            condition: StructuredStatementFactory::negate(&parts.condition),
                            then: Box::new(parts.leave.clone()),
                            otherwise: None,
                            evidence: shape_evidence.clone(),
                        },
                        Some(condition.clone()),
                        Vec::new(),
                        evidence.clone(),
                        numbering,
                        0,
                    );
                }
            }
        }
        None
    }

    fn try_move_next(
        condition: &Arc<SemanticExpression>,
    ) -> Option<(Arc<SemanticExpression>, bool)> {
        let mut enumerator = condition.clone();
        let mut negated = false;
        StructuredForEachPass::try_move_next_condition(condition, &mut enumerator, &mut negated)
            .then_some((enumerator, negated))
    }

    /// <summary><c>while (true) { 声明; if (e.MoveNext()) { 体 } else { X } 尾 }</c></summary>
    fn forever_form(
        loop_statement: &StructuredStatement,
        numbering: &RefCell<StructuredLocalNumbering>,
        exit: Option<&StructuredStatement>,
    ) -> Option<Vec<StructuredStatement>> {
        let StructuredStatement::While { body, evidence, .. } = loop_statement else {
            return None;
        };
        let statements = block_items(body);
        let mut at = 0usize;
        while at < statements.len() && Self::is_declaration(&statements[at]) {
            at += 1;
        }
        if at >= statements.len() {
            return None;
        }
        let StructuredStatement::If {
            condition: test_condition,
            then: test_then,
            otherwise: test_else,
            ..
        } = &statements[at]
        else {
            return None;
        };
        let (_enumerator, negated) = Self::try_move_next(test_condition)?;
        let iterate = if negated {
            match &test_condition.kind {
                SemanticExpressionKind::Unary { operand, .. } => operand.clone(),
                _ => return None,
            }
        } else {
            test_condition.clone()
        };
        let declarations = statements[..at].to_vec();
        let after = statements[at + 1..].to_vec();
        let body_stmts: Vec<StructuredStatement> = if negated {
            test_else
                .as_ref()
                .map(|else_block| block_items(else_block))
                .unwrap_or_default()
        } else {
            block_items(test_then)
        };
        let otherwise: Vec<StructuredStatement> = if negated {
            block_items(test_then)
        } else {
            test_else
                .as_ref()
                .map(|else_block| block_items(else_block))
                .unwrap_or_default()
        };

        // 取完那条路自己就离开（`else { X; break; }`、`if (!e.MoveNext()) { X; return; }`）：体接着尾就是一轮，循环结束才做 X。
        if !otherwise.is_empty()
            && !StructuredContinuation::can_complete_normally(otherwise.last().unwrap())
        {
            let leave: Vec<StructuredStatement> =
                if matches!(otherwise.last(), Some(StructuredStatement::Break { .. })) {
                    otherwise[..otherwise.len() - 1].to_vec()
                } else {
                    otherwise.clone()
                };
            if !Self::plain(&body_stmts, true)
                || !Self::plain(&after, true)
                || !Self::plain(&leave, false)
            {
                return None;
            }
            let mut body_items = body_stmts.clone();
            body_items.extend(after.iter().cloned());
            let mut output: Vec<StructuredStatement> = declarations.clone();
            output.push(StructuredStatement::While {
                condition: iterate,
                body: Box::new(make_block(body_items)),
                evidence: evidence.clone(),
            });
            output.extend(leave);
            return Some(output);
        }

        // 否则尾只走一次：它一定离开循环（结尾 break 或 return），循环回去只能是体里的 continue。
        if after.is_empty() || StructuredContinuation::can_complete_normally(after.last().unwrap())
        {
            return None;
        }
        let tail_initial = Self::inverted_tail_guards(&after);
        let (tail, otherwise) = match exit {
            Some(exit_statement) => {
                let tail = tail_initial
                    .iter()
                    .map(|statement| Self::breaks_to_exit(statement, exit_statement))
                    .collect::<Vec<_>>();
                let otherwise = otherwise
                    .iter()
                    .map(|statement| Self::breaks_to_exit(statement, exit_statement))
                    .collect::<Vec<_>>();
                (tail, otherwise)
            }
            None => (tail_initial, otherwise),
        };
        if !Self::plain(&tail, false)
            || !Self::plain(&body_stmts, true)
            || !Self::plain(&otherwise, false)
        {
            return None;
        }
        if !Self::can_fall_through(&body_stmts) {
            let mut output: Vec<StructuredStatement> = declarations.clone();
            output.push(StructuredStatement::While {
                condition: iterate,
                body: Box::new(make_block(body_stmts)),
                evidence: evidence.clone(),
            });
            output.extend(otherwise);
            output.extend(tail);
            return Some(output);
        }
        let mut surrounding: Vec<StructuredStatement> = declarations.clone();
        surrounding.extend(tail);
        Self::leave(
            iterate,
            otherwise,
            body_stmts,
            &|parts: &LeaveParts| parts.leave.clone(),
            None,
            surrounding,
            evidence.clone(),
            numbering,
            declarations.len(),
        )
    }

    /// <summary>
    /// 结尾是 <c>break</c> 的尾巴（去掉那句）：<c>if (c) break; 其余; break;</c> 就是 <c>if (!c) { 其余 }</c>，从后往前收。
    /// </summary>
    fn inverted_tail_guards(statements: &[StructuredStatement]) -> Vec<StructuredStatement> {
        if statements.is_empty() {
            return Vec::new();
        }
        let ends_with_break = matches!(statements.last(), Some(StructuredStatement::Break { .. }));
        let tail: Vec<StructuredStatement> = if ends_with_break {
            statements[..statements.len() - 1].to_vec()
        } else {
            statements.to_vec()
        };
        if !ends_with_break {
            return tail;
        }
        let mut result = tail;
        let mut index = result.len() as i32 - 1;
        while index >= 0 {
            let guard = match &result[index as usize] {
                StructuredStatement::If {
                    condition,
                    then,
                    otherwise,
                    evidence,
                } if otherwise.is_none()
                    && matches!(&**then, StructuredStatement::Block { statements: inner, .. } if inner.len() == 1 && matches!(inner[0], StructuredStatement::Break { .. })) =>
                {
                    Some((condition.clone(), evidence.clone()))
                }
                _ => None,
            };
            if let Some((condition, evidence)) = guard {
                let rest: Vec<StructuredStatement> = result[(index as usize) + 1..].to_vec();
                result.truncate(index as usize);
                if !rest.is_empty() {
                    result.push(StructuredStatement::If {
                        condition: StructuredStatementFactory::negate(&condition),
                        then: Box::new(make_block(rest)),
                        otherwise: None,
                        evidence,
                    });
                }
            }
            index -= 1;
        }
        result
    }

    /// <summary>这一层循环自己的 break（内层循环、switch 的不算）换成循环后面那一句。</summary>
    fn breaks_to_exit(
        statement: &StructuredStatement,
        exit: &StructuredStatement,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Break { .. } => exit.clone(),
            StructuredStatement::While { .. }
            | StructuredStatement::DoWhile { .. }
            | StructuredStatement::For { .. }
            | StructuredStatement::ForEach { .. }
            | StructuredStatement::Switch { .. } => statement.clone(),
            _ => StructuredRewrite::map_children(
                statement,
                JumpScope::root(None),
                &|child, _scope| match child {
                    StructuredStatement::Block { statements, .. } => make_block(
                        statements
                            .iter()
                            .map(|item| Self::breaks_to_exit(item, exit))
                            .collect(),
                    ),
                    other => other.clone(),
                },
            ),
        }
    }

    /// <summary>
    /// 体走到 <paramref name="condition"/> 不成立（没给条件就是走到体尾）算提前离开，取完才做 <paramref name="exhausted"/>。
    /// 结果是 <c>[surrounding 的前 split 句] X 或标志; while (iterate) { 体; 离开 } [取完才做] [surrounding 的其余]</c>。
    /// </summary>
    #[allow(clippy::too_many_arguments)]
    fn leave(
        iterate: Arc<SemanticExpression>,
        exhausted: Vec<StructuredStatement>,
        body: Vec<StructuredStatement>,
        shape: &dyn Fn(&LeaveParts) -> StructuredStatement,
        condition: Option<Arc<SemanticExpression>>,
        surrounding: Vec<StructuredStatement>,
        evidence: EvidenceSet,
        numbering: &RefCell<StructuredLocalNumbering>,
        split: usize,
    ) -> Option<Vec<StructuredStatement>> {
        let (before, following): (Vec<StructuredStatement>, Vec<StructuredStatement>) =
            if surrounding.is_empty() {
                (Vec::new(), Vec::new())
            } else {
                (surrounding[..split].to_vec(), surrounding[split..].to_vec())
            };
        let break_out = StructuredStatement::Break {
            evidence: evidence.clone(),
        };
        if exhausted.is_empty() {
            let leave_block = shape(&LeaveParts {
                condition: condition.clone().unwrap_or_else(|| Self::always(&evidence)),
                leave: make_block_evidence(vec![break_out], evidence.clone()),
            });
            let mut while_body = body.clone();
            while_body.push(leave_block);
            let mut output = before.clone();
            output.push(StructuredStatement::While {
                condition: iterate,
                body: Box::new(make_block(while_body)),
                evidence: evidence.clone(),
            });
            output.extend(following);
            return Some(output);
        }

        let mut renames: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        let mut written: Vec<StructuredStatement> = Vec::new();
        if exhausted.iter().all(Self::is_constant_assign) {
            let mut ok = true;
            for target in exhausted.iter().map(target_of) {
                // 体里没提到的局部提到循环前，提前离开的那条路上也被写了——它原来留着循环前的值（RTLFixerTool.ReturnTashkeel 的出口标志
                // `if (!e.MoveNext()) { flag = true; break; }`，提前之后 `if (flag) break;` 恒成立，找到之后那句写再也走不到）。
                // 只有体里先写后读的才能改名、离开时写回；别的用标志区分两条路。
                let target_id = local_id(&target).unwrap_or(i32::MIN);
                let fresh = numbering.borrow_mut().allocate(target_id);
                if !Self::first_mention_is_write(&body, target_id) || fresh.is_none() {
                    ok = false;
                    break;
                }
                let fresh_id = fresh.unwrap();
                let mut fresh_expr = (*target).clone();
                if let SemanticExpressionKind::Local { id, .. } = &mut fresh_expr.kind {
                    *id = fresh_id;
                }
                let fresh_arc = Arc::new(fresh_expr);
                renames.insert(target_id, fresh_arc.clone());
                written.push(Self::assign(&target, &fresh_arc, &evidence));
            }
            if ok {
                let renamed: Vec<StructuredStatement> = body
                    .iter()
                    .map(|statement| Self::renamed(statement, &renames))
                    .collect();
                let test = match &condition {
                    None => Self::always(&evidence),
                    Some(condition) => Self::renamed_expression(condition, &renames),
                };
                let mut leave_block_items = written.clone();
                leave_block_items.push(break_out.clone());
                let leave_block = shape(&LeaveParts {
                    condition: test,
                    leave: make_block_evidence(leave_block_items, evidence.clone()),
                });
                let mut while_body = renamed;
                while_body.push(leave_block);
                let mut output = before.clone();
                output.extend(exhausted.iter().cloned());
                output.push(StructuredStatement::While {
                    condition: iterate,
                    body: Box::new(make_block(while_body)),
                    evidence: evidence.clone(),
                });
                output.extend(following);
                return Some(output);
            }
        }

        let first_local_id = CoreWalk::all(Some(&iterate))
            .iter()
            .find_map(|node| local_id(node))
            .unwrap_or(0);
        let flag_id = numbering.borrow_mut().allocate(first_local_id)?;
        let boolean = TypeConstraint::Integer {
            width: 1,
            signedness: Signedness::Unsigned,
            evidence: evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        };
        let left: Arc<SemanticExpression> = Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Local {
                id: flag_id,
                preferred_name: Some(Arc::from("flag")),
                ssa_identity: 0,
            },
            boolean,
            evidence.clone(),
        ));
        let leave_block = shape(&LeaveParts {
            condition: condition.clone().unwrap_or_else(|| Self::always(&evidence)),
            leave: make_block_evidence(
                vec![
                    Self::assign(&left, &Self::true_expr(&left, &evidence), &evidence),
                    break_out,
                ],
                evidence.clone(),
            ),
        });
        let mut while_body = body.clone();
        while_body.push(leave_block);
        let mut output = before.clone();
        output.push(Self::assign(
            &left,
            &Self::false_expr(&left, &evidence),
            &evidence,
        ));
        output.push(StructuredStatement::While {
            condition: iterate,
            body: Box::new(make_block(while_body)),
            evidence: evidence.clone(),
        });
        output.push(StructuredStatement::If {
            condition: StructuredStatementFactory::negate(&left),
            then: Box::new(make_block(exhausted)),
            otherwise: None,
            evidence: evidence.clone(),
        });
        output.extend(following);
        Some(output)
    }

    fn always(evidence: &EvidenceSet) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Constant {
                value: ConstValue::I64(1),
                written_to_register: false,
            },
            TypeConstraint::Integer {
                width: 1,
                signedness: Signedness::Unsigned,
                evidence: evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
            evidence.clone(),
        ))
    }

    fn true_expr(
        flag: &Arc<SemanticExpression>,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Constant {
                value: ConstValue::I32(1),
                written_to_register: false,
            },
            flag.ty.clone(),
            evidence.clone(),
        ))
    }

    fn false_expr(
        flag: &Arc<SemanticExpression>,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Constant {
                value: ConstValue::I32(0),
                written_to_register: false,
            },
            flag.ty.clone(),
            evidence.clone(),
        ))
    }

    fn assign(
        target: &Arc<SemanticExpression>,
        value: &Arc<SemanticExpression>,
        evidence: &EvidenceSet,
    ) -> StructuredStatement {
        StructuredStatement::Semantic {
            statement: SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: value.clone(),
                },
                evidence: evidence.clone(),
            },
            evidence: evidence.clone(),
        }
    }

    fn is_declaration(statement: &StructuredStatement) -> bool {
        matches!(statement, StructuredStatement::Semantic {
            statement: SemanticStatement { kind: SemanticStatementKind::Assign { target, value }, .. },
            ..
        } if matches!(target.kind, SemanticExpressionKind::Local { .. })
            && matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(), "Default" | "Uninitialized")))
    }

    fn is_constant_assign(statement: &StructuredStatement) -> bool {
        matches!(statement, StructuredStatement::Semantic {
            statement: SemanticStatement { kind: SemanticStatementKind::Assign { target, value }, .. },
            ..
        } if matches!(target.kind, SemanticExpressionKind::Local { .. })
            && (matches!(value.kind, SemanticExpressionKind::Constant { .. })
                || matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "Default")))
    }

    fn mentioned_in(expression: &Arc<SemanticExpression>, id: i32) -> bool {
        CoreWalk::all(Some(expression))
            .iter()
            .any(|local| local_id(local) == Some(id))
    }

    /// <summary>顶层语句里第一次提到这个局部的是给它赋值（值里不读它）：体里不会读到上一轮留下的值。</summary>
    fn first_mention_is_write(body: &[StructuredStatement], id: i32) -> bool {
        for statement in body {
            if let StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign { target, value },
                        ..
                    },
                ..
            } = statement
                && local_id(target) == Some(id)
            {
                return !Self::mentioned_in(value, id);
            }
            if StructuredForEachPass::mentions(statement, id) {
                return false;
            }
        }
        false
    }

    fn renamed(
        statement: &StructuredStatement,
        renames: &HashMap<i32, Arc<SemanticExpression>>,
    ) -> StructuredStatement {
        if renames.is_empty() {
            return statement.clone();
        }
        StructuredExpressionMap::map(
            statement,
            &|expression: Arc<SemanticExpression>| {
                if let Some(id) = local_id(&expression)
                    && let Some(fresh) = renames.get(&id)
                {
                    fresh.clone()
                } else {
                    expression
                }
            },
            None::<&fn(&SemanticStatement) -> SemanticStatement>,
        )
    }

    fn renamed_expression(
        expression: &Arc<SemanticExpression>,
        renames: &HashMap<i32, Arc<SemanticExpression>>,
    ) -> Arc<SemanticExpression> {
        if renames.is_empty() {
            return expression.clone();
        }
        SemanticExpressionRewrite::expression(
            expression.clone(),
            &|item: Arc<SemanticExpression>| {
                if let Some(id) = local_id(&item)
                    && let Some(fresh) = renames.get(&id)
                {
                    fresh.clone()
                } else {
                    item
                }
            },
            false,
        )
    }

    /// <summary>没有 goto / 标号，也没有跳出这一层循环的 break（continue 只有明说才行）。</summary>
    fn plain(statements: &[StructuredStatement], allow_continue: bool) -> bool {
        statements.iter().all(|statement| {
            !StructuredLabels::contains_jump_or_label(statement)
                && !Self::own_jump(statement, allow_continue, false)
        })
    }

    fn own_jump(
        statement: &StructuredStatement,
        allow_continue: bool,
        inside_switch: bool,
    ) -> bool {
        match statement {
            StructuredStatement::Break { .. } => !inside_switch,
            StructuredStatement::Continue { .. } => !allow_continue,
            StructuredStatement::Block { statements, .. } => statements
                .iter()
                .any(|child| Self::own_jump(child, allow_continue, inside_switch)),
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::own_jump(then, allow_continue, inside_switch)
                    || otherwise.as_ref().is_some_and(|otherwise| {
                        Self::own_jump(otherwise, allow_continue, inside_switch)
                    })
            }
            StructuredStatement::Try { body, handler, .. } => {
                Self::own_jump(body, allow_continue, inside_switch)
                    || Self::own_jump(handler, allow_continue, inside_switch)
            }
            StructuredStatement::Using { body, .. } => {
                Self::own_jump(body, allow_continue, inside_switch)
            }
            StructuredStatement::Switch { cases, default, .. } => {
                cases.iter().any(|item| match item {
                    StructuredStatement::SwitchCase { body, .. } => {
                        Self::own_jump(body, allow_continue, true)
                    }
                    _ => false,
                }) || Self::own_jump(default, allow_continue, true)
            }
            _ => false,
        }
    }

    /// <summary>体能不能走到末尾（走到末尾就是跳出）。</summary>
    fn can_fall_through(body: &[StructuredStatement]) -> bool {
        body.is_empty() || StructuredContinuation::can_complete_normally(body.last().unwrap())
    }
}

/// C# `LeaveParts`（private readonly record struct）。
struct LeaveParts {
    condition: Arc<SemanticExpression>,
    leave: StructuredStatement,
}

fn target_of(statement: &StructuredStatement) -> Arc<SemanticExpression> {
    match statement {
        StructuredStatement::Semantic {
            statement:
                SemanticStatement {
                    kind: SemanticStatementKind::Assign { target, .. },
                    ..
                },
            ..
        } => target.clone(),
        _ => panic!("TargetOf 只用于常量赋值语句"),
    }
}

fn local_id_of_target(statement: &StructuredStatement) -> Option<i32> {
    match statement {
        StructuredStatement::Semantic {
            statement:
                SemanticStatement {
                    kind: SemanticStatementKind::Assign { target, .. },
                    ..
                },
            ..
        } => local_id(target),
        _ => None,
    }
}
