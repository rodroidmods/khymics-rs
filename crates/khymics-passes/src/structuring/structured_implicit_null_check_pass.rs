//! Port of `Khymics.Decompiler/Structuring/StructuredImplicitNullCheckPass.cs`
//! (317 lines): 结构化之后摊平 il2cpp 插入的空引用检查。
//!
//! codegen 在成员访问前写 `if (obj == null) raise_null_reference()`。结构化之后
//! 还剩 `if (obj != null) { obj.Foo(); … } else { throw }`。C# 的 `obj.Foo()`
//! 自己会抛 `NullReferenceException`，去掉这层 if 求值位置不变。
//!
//! 判据：条件是与 null / 0 比较的对象，失败边是编译器的失败路径（throw helper，外加 spill），
//! 另一臂里第一句非物化语句把同一对象当调用或字段接收者。失败边为空的不是检查。
//!
//! NOTE(port): C# `TryFlatten(guard, out body)` 落为返回 `Option<StructuredStatement>`；
//! `StructuredCompilerCheck::unwrap_not` 在 Rust 返回值（owned），故 `try_null_compare`
//! 内部先物化该值再取借用。

use std::sync::Arc;

use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};

use super::structured_ast::StructuredStatement;
use super::structured_compiler_check::StructuredCompilerCheck;
use super::structured_constant_condition_pass::evaluate;
use super::structured_continuation::StructuredContinuation;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredImplicitNullCheckPass : IStructuredResugaringPass`。
pub struct StructuredImplicitNullCheckPass;

impl Default for StructuredImplicitNullCheckPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredImplicitNullCheckPass {
    pub fn new() -> Self {
        Self
    }

    fn rewrite_core(
        body: &StructuredStatement,
        _context: &StructuredResugaringContext,
    ) -> StructuredStatement {
        Self::rewrite_block(body)
    }

    fn rewrite_block(block: &StructuredStatement) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return Self::rewrite_nested(block);
        };
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        for (index, statement) in statements.iter().enumerate() {
            let rewritten = Self::rewrite_nested(statement);
            if let StructuredStatement::If { .. } = &rewritten
                && let Some(flat) = Self::try_flatten(&rewritten)
            {
                if let StructuredStatement::Block {
                    statements: inner, ..
                } = &flat
                {
                    output.extend(inner.iter().cloned());
                }
                continue;
            }
            if matches!(rewritten, StructuredStatement::If { .. })
                && Self::try_drop_prefix_fail(&rewritten, statements, index + 1)
            {
                continue;
            }
            output.push(rewritten);
        }
        StructuredStatementFactory::block(output)
    }

    fn rewrite_nested(statement: &StructuredStatement) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => Self::rewrite_block(statement),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::rewrite_block(then)),
                otherwise: otherwise
                    .as_ref()
                    .map(|item| Box::new(Self::rewrite_block(item))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::rewrite_block(body)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::rewrite_block(body)),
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
                body: Box::new(Self::rewrite_block(body)),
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
                            if let StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence,
                                includes_default,
                            } = item
                            {
                                StructuredStatement::SwitchCase {
                                    matches: matches.clone(),
                                    body: Box::new(Self::rewrite_block(body)),
                                    evidence: evidence.clone(),
                                    includes_default: *includes_default,
                                }
                            } else {
                                item.clone()
                            }
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(Self::rewrite_block(default)),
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
                body: Box::new(Self::rewrite_block(body)),
                handler: Box::new(Self::rewrite_block(handler)),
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

    fn try_flatten(guard: &StructuredStatement) -> Option<StructuredStatement> {
        let StructuredStatement::If {
            condition,
            then,
            otherwise,
            ..
        } = guard
        else {
            return None;
        };
        if StructuredCompilerCheck::is_compiler_fail_path(otherwise.as_deref())
            && let Some(checked) = Self::try_null_compare(condition, true)
            && let Some(StructuredStatement::Semantic {
                statement: taken, ..
            }) = StructuredCompilerCheck::first_use(then)
            && Self::uses_as_receiver_statement(taken, &checked)
        {
            return Some((**then).clone());
        }
        // 失败边为真：if (obj == null) { spill; throw } else { obj.Foo(); }
        if let Some(otherwise) = otherwise
            && let Some(checked) = Self::try_null_compare(condition, false)
            && StructuredCompilerCheck::is_compiler_fail_path(Some(then))
            && let Some(StructuredStatement::Semantic {
                statement: safe, ..
            }) = StructuredCompilerCheck::first_use(otherwise)
            && Self::uses_as_receiver_statement(safe, &checked)
        {
            return Some((**otherwise).clone());
        }
        None
    }

    /// `if (obj == null) { throw; } obj.Foo();`：检查是前缀，使用在下一句。
    fn try_drop_prefix_fail(
        guard: &StructuredStatement,
        statements: &[StructuredStatement],
        start: usize,
    ) -> bool {
        let Some(checked) = Self::try_null_compare_guard(guard, false) else {
            return false;
        };
        if !Self::is_prefix_fail(guard) {
            return false;
        }
        Self::find_receiver_use(statements, start, &checked)
    }

    fn is_prefix_fail(guard: &StructuredStatement) -> bool {
        let StructuredStatement::If {
            then, otherwise, ..
        } = guard
        else {
            return false;
        };
        let then_throw = StructuredCompilerCheck::is_compiler_fail_path(Some(then));
        let else_throw = StructuredCompilerCheck::is_compiler_fail_path(otherwise.as_deref());
        let then_idle = StructuredCompilerCheck::is_empty(Some(then)) || Self::is_spill_only(then);
        let else_idle = StructuredCompilerCheck::is_empty(otherwise.as_deref())
            || otherwise
                .as_ref()
                .is_some_and(|item| Self::is_spill_only(item));
        // 两臂都空的 if 什么都不做，删掉无妨；只有 spill 没有 throw 的臂是用户的赋值，不算失败边。
        (then_throw && else_idle)
            || (else_throw && then_idle)
            || (StructuredCompilerCheck::is_empty(otherwise.as_deref())
                && StructuredCompilerCheck::is_empty(Some(then)))
    }

    fn find_receiver_use(
        statements: &[StructuredStatement],
        start: usize,
        checked_object: &SemanticExpression,
    ) -> bool {
        for statement in statements.iter().skip(start) {
            let next = Self::rewrite_nested(statement);
            if matches!(next, StructuredStatement::Label { .. })
                || StructuredCompilerCheck::is_materialization(&next)
                || StructuredContinuation::is_invisible(&next)
            {
                continue;
            }
            return Self::leads_with_receiver_use(&next, checked_object);
        }
        false
    }

    /// 去掉检查之后，对象为 null 时第一件可观察的事仍是在它上面调用 / 读字段。
    fn leads_with_receiver_use(
        statement: &StructuredStatement,
        receiver: &SemanticExpression,
    ) -> bool {
        match statement {
            StructuredStatement::Semantic { statement, .. } => {
                Self::uses_as_receiver_statement(statement, receiver)
            }
            StructuredStatement::Block { .. } => {
                Self::block_leads_with_receiver_use(statement, receiver)
            }
            StructuredStatement::If { condition, .. } => {
                Self::uses_as_receiver_expression(condition, receiver)
                    || Self::every_arm_leads_with_receiver_use(statement, receiver)
            }
            _ => false,
        }
    }

    /// 条件已定（常量）只看会走的那一臂；否则条件要纯、两臂都得先用它。
    fn every_arm_leads_with_receiver_use(
        inner: &StructuredStatement,
        receiver: &SemanticExpression,
    ) -> bool {
        let StructuredStatement::If {
            condition,
            then,
            otherwise,
            ..
        } = inner
        else {
            return false;
        };
        if let Some(taken) = evaluate(condition) {
            return if taken {
                Self::block_leads_with_receiver_use(then, receiver)
            } else {
                otherwise
                    .as_ref()
                    .is_some_and(|item| Self::block_leads_with_receiver_use(item, receiver))
            };
        }
        Self::is_quiet_condition(condition)
            && otherwise.as_ref().is_some_and(|else_arm| {
                Self::block_leads_with_receiver_use(then, receiver)
                    && Self::block_leads_with_receiver_use(else_arm, receiver)
            })
    }

    fn block_leads_with_receiver_use(
        block: &StructuredStatement,
        receiver: &SemanticExpression,
    ) -> bool {
        let StructuredStatement::Block { statements, .. } = block else {
            return Self::leads_with_receiver_use(block, receiver);
        };
        for statement in statements.iter() {
            if matches!(statement, StructuredStatement::Label { .. })
                || StructuredContinuation::is_invisible(statement)
                || StructuredCompilerCheck::is_materialization(statement)
            {
                continue;
            }
            return Self::leads_with_receiver_use(statement, receiver);
        }
        false
    }

    /// 求值不抛、不调用：只有局部、形参、常量、运算与 `as`。
    fn is_quiet_condition(condition: &Arc<SemanticExpression>) -> bool {
        SemanticExpressionWalk::all(Some(condition))
            .iter()
            .all(|node| match &node.kind {
                SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Constant { .. } => true,
                SemanticExpressionKind::Binary { operator, .. } => {
                    !matches!(operator.as_ref(), "/" | "%" | "/u" | "%u")
                }
                SemanticExpressionKind::Unary { .. } => true,
                _ => false,
            })
    }

    fn try_null_compare_guard(
        guard: &StructuredStatement,
        not_null: bool,
    ) -> Option<SemanticExpression> {
        let StructuredStatement::If { condition, .. } = guard else {
            return None;
        };
        Self::try_null_compare(condition, not_null)
    }

    fn try_null_compare(
        condition: &Arc<SemanticExpression>,
        not_null: bool,
    ) -> Option<SemanticExpression> {
        let unwrapped = StructuredCompilerCheck::unwrap_not(condition);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &unwrapped.kind
        else {
            return None;
        };
        let operator_ok = if not_null {
            matches!(operator.as_ref(), "!=" | "ne")
        } else {
            matches!(operator.as_ref(), "==" | "eq")
        };
        if !operator_ok {
            return None;
        }
        if StructuredCompilerCheck::is_null_like(right) && Self::is_object_like(left) {
            return Some((**left).clone());
        }
        if StructuredCompilerCheck::is_null_like(left) && Self::is_object_like(right) {
            return Some((**right).clone());
        }
        None
    }

    fn is_spill_only(block: &StructuredStatement) -> bool {
        let StructuredStatement::Block { statements, .. } = block else {
            return false;
        };
        for statement in statements.iter() {
            if matches!(statement, StructuredStatement::Label { .. })
                || StructuredContinuation::is_invisible(statement)
            {
                continue;
            }
            if matches!(statement, StructuredStatement::Block { .. }) {
                if !Self::is_spill_only(statement) {
                    return false;
                }
                continue;
            }
            let StructuredStatement::Semantic { statement: sem, .. } = statement else {
                return false;
            };
            if !matches!(sem.kind, SemanticStatementKind::Assign { .. })
                || StructuredCompilerCheck::has_call_or_element(sem)
            {
                return false;
            }
        }
        true
    }

    fn is_object_like(expression: &SemanticExpression) -> bool {
        matches!(
            StructuredCompilerCheck::peel_conversion(expression).ty,
            TypeConstraint::ManagedReference { .. }
                | TypeConstraint::Unknown { .. }
                | TypeConstraint::NativePointer { .. }
        )
    }

    fn uses_as_receiver_statement(
        statement: &SemanticStatement,
        receiver: &SemanticExpression,
    ) -> bool {
        Self::uses_as_receiver_nodes(SemanticExpressionWalk::all_statement(statement), receiver)
    }

    fn uses_as_receiver_expression(
        expression: &Arc<SemanticExpression>,
        receiver: &SemanticExpression,
    ) -> bool {
        Self::uses_as_receiver_nodes(SemanticExpressionWalk::all(Some(expression)), receiver)
    }

    fn uses_as_receiver_nodes(
        expressions: Vec<Arc<SemanticExpression>>,
        receiver: &SemanticExpression,
    ) -> bool {
        expressions.iter().any(|expression| match &expression.kind {
            SemanticExpressionKind::Call {
                receiver: Some(call_receiver),
                ..
            } => StructuredCompilerCheck::same_receiver(call_receiver, receiver),
            SemanticExpressionKind::Field {
                is_static: false,
                receiver: Some(field_receiver),
                ..
            } => StructuredCompilerCheck::same_receiver(field_receiver, receiver),
            _ => false,
        })
    }
}

impl IStructuredResugaringPass for StructuredImplicitNullCheckPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Box::new(Self::rewrite_core(&body, context))
    }
}
