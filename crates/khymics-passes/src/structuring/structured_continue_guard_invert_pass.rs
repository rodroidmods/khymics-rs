//! Port of `Khymics.Decompiler/Structuring/StructuredContinueGuardInvertPass.cs` (290 lines):
//! 把「额度还没满就继续」的包着走收成早退。
//!
//! il2cpp（2020–6000）把源码
//! `if (n > k) { 收尾; return; } 工作; n++;`
//! 和后面同一份收尾汇合成
//! `if (n <= k) { 工作; n++; } 收尾`。
//! 真支里对同一个存储做 +1、后面还有可复制的收尾时，折回早退。
//! 不绑计数器名、脚本或 Unity 版本。

use std::sync::Arc;

use khymics_core::ir::{SemanticExpression, SemanticExpressionKind, SemanticStatementKind};

use crate::semantics::semantic_constants::SemanticConstants;

use super::structured_ast::StructuredStatement;
use super::structured_equality::StructuredEquality as StructuredEqualityLocal;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{
    IControlFlowRewrite, IStructuredResugaringPass, StructuredResugaringContext,
};

/// C# `StructuredContinueGuardInvertPass : IControlFlowRewrite`。
pub struct StructuredContinueGuardInvertPass;

impl Default for StructuredContinueGuardInvertPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredContinueGuardInvertPass {
    pub fn new() -> Self {
        Self
    }

    const MAX_TAIL_STATEMENTS: usize = 8;
}

impl IStructuredResugaringPass for StructuredContinueGuardInvertPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let void_tail = StructuredStatementFactory::is_void(&context.semantic.return_type);
        Box::new(Self::rewrite_block(&body, void_tail))
    }
}

impl IControlFlowRewrite for StructuredContinueGuardInvertPass {}

impl StructuredContinueGuardInvertPass {
    fn rewrite_block(block: &StructuredStatement, void_tail: bool) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return block.clone();
        };
        let items: Vec<StructuredStatement> = statements
            .iter()
            .map(|s| Self::rewrite_nested(s, void_tail))
            .collect();
        for index in 0..items.len() {
            let StructuredStatement::If {
                condition,
                then,
                otherwise: None,
                evidence,
            } = &items[index]
            else {
                continue;
            };
            let Some((inverted, storage)) = Self::try_continue_guard(condition) else {
                continue;
            };
            if !Self::increments(then, &storage) {
                continue;
            }
            let Some(tail) = Self::try_duplicable_tail(&items, index + 1, void_tail) else {
                continue;
            };

            let mut early_statements: Vec<StructuredStatement> = tail.clone();
            early_statements.push(StructuredStatement::Semantic {
                statement: khymics_core::ir::SemanticStatement {
                    kind: SemanticStatementKind::Return { value: None },
                    evidence: evidence.clone(),
                },
                evidence: evidence.clone(),
            });
            let early = StructuredStatement::If {
                condition: inverted,
                then: Box::new(StructuredStatementFactory::block(early_statements)),
                otherwise: None,
                evidence: evidence.clone(),
            };
            let StructuredStatement::Block {
                statements: then_statements,
                ..
            } = &**then
            else {
                continue;
            };
            let mut rebuilt: Vec<StructuredStatement> = items[..index].to_vec();
            rebuilt.push(early);
            rebuilt.extend(then_statements.iter().cloned());
            rebuilt.extend(tail.iter().cloned());
            return Self::rewrite_block(&StructuredStatementFactory::block(rebuilt), void_tail);
        }

        StructuredStatementFactory::block(items)
    }

    fn rewrite_nested(statement: &StructuredStatement, void_tail: bool) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => Self::rewrite_block(statement, void_tail),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::rewrite_block(then, void_tail)),
                otherwise: otherwise
                    .as_ref()
                    .map(|other| Box::new(Self::rewrite_block(other, void_tail))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::rewrite_block(body, false)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::rewrite_block(body, false)),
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
                body: Box::new(Self::rewrite_block(body, false)),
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
                        .map(|item| match item {
                            StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence,
                                includes_default,
                            } => StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(Self::rewrite_block(body, false)),
                                evidence: evidence.clone(),
                                includes_default: *includes_default,
                            },
                            other => other.clone(),
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(Self::rewrite_block(default, false)),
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
                body: Box::new(Self::rewrite_block(body, void_tail)),
                handler: Box::new(Self::rewrite_block(handler, false)),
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
    }

    fn try_continue_guard(
        condition: &Arc<SemanticExpression>,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        let peeled = Self::peel(condition);
        let SemanticExpressionKind::Binary {
            operator,
            left: _left,
            right: _right,
        } = &peeled.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "<" | "<=" | ">" | ">=") {
            return None;
        }
        let (storage, toward) = Self::try_bound(&peeled)?;
        if !matches!(toward.as_ref(), "<" | "<=") {
            return None;
        }

        let SemanticExpressionKind::Binary { left, right, .. } = &peeled.kind else {
            unreachable!("checked Binary above")
        };
        let mut inverted = (*peeled).clone();
        if let SemanticExpressionKind::Binary {
            operator: inverted_op,
            left: inverted_left,
            right: inverted_right,
        } = &mut inverted.kind
        {
            *inverted_op = Arc::from(if toward.as_ref() == "<" { ">=" } else { ">" });
            *inverted_left = storage.clone();
            *inverted_right = if toward.as_ref() == operator.as_ref() {
                right.clone()
            } else {
                left.clone()
            };
        }
        Some((Arc::new(inverted), storage))
    }

    fn try_bound(compare: &Arc<SemanticExpression>) -> Option<(Arc<SemanticExpression>, Arc<str>)> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &compare.kind
        else {
            return None;
        };
        if Self::is_storage(&Self::peel(left)) && SemanticConstants::try_int64(right).is_some() {
            return Some((Self::peel(left), operator.clone()));
        }

        if Self::is_storage(&Self::peel(right)) && SemanticConstants::try_int64(left).is_some() {
            return Some((Self::peel(right), Self::flip(operator)));
        }

        None
    }

    fn flip(op: &Arc<str>) -> Arc<str> {
        match op.as_ref() {
            "<" => Arc::from(">"),
            "<=" => Arc::from(">="),
            ">" => Arc::from("<"),
            ">=" => Arc::from("<="),
            _ => op.clone(),
        }
    }

    fn try_duplicable_tail(
        statements: &[StructuredStatement],
        start: usize,
        void_tail: bool,
    ) -> Option<Vec<StructuredStatement>> {
        if !void_tail || start >= statements.len() {
            return None;
        }

        let items: Vec<StructuredStatement> = statements[start..].to_vec();
        if items.is_empty()
            || items.len() > Self::MAX_TAIL_STATEMENTS
            || items.iter().all(Self::is_bare_return)
            || items.iter().any(Self::has_loop_or_try)
        {
            return None;
        }

        Some(items)
    }

    fn increments(body: &StructuredStatement, storage: &Arc<SemanticExpression>) -> bool {
        for statement in Self::flatten(body) {
            if let StructuredStatement::Semantic {
                statement:
                    khymics_core::ir::SemanticStatement {
                        kind: SemanticStatementKind::Assign { target, value },
                        ..
                    },
                ..
            } = &statement
                && Self::same_storage(target, storage)
                && Self::is_plus_one(&Self::peel(value), storage)
            {
                return true;
            }
        }

        false
    }

    fn is_plus_one(
        expression: &Arc<SemanticExpression>,
        storage: &Arc<SemanticExpression>,
    ) -> bool {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return false;
        };
        if operator.as_ref() != "+" {
            return false;
        }

        (Self::is_one(left) && Self::same_storage(&Self::peel(right), storage))
            || (Self::is_one(right) && Self::same_storage(&Self::peel(left), storage))
    }

    fn is_one(expression: &Arc<SemanticExpression>) -> bool {
        SemanticConstants::try_int64(&Self::peel(expression)) == Some(1)
    }

    fn is_storage(expression: &Arc<SemanticExpression>) -> bool {
        matches!(
            expression.kind,
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Field { .. }
        )
    }

    fn same_storage(left: &Arc<SemanticExpression>, right: &Arc<SemanticExpression>) -> bool {
        let left = Self::peel(left);
        let right = Self::peel(right);
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Field {
                    key: a_key,
                    is_static: a_static,
                    receiver: a_receiver,
                },
                SemanticExpressionKind::Field {
                    key: b_key,
                    is_static: b_static,
                    receiver: b_receiver,
                },
            ) => {
                a_key == b_key
                    && a_static == b_static
                    && StructuredEqualityLocal::same_optional_expression(
                        a_receiver.as_ref(),
                        b_receiver.as_ref(),
                    )
            }
            _ => false,
        }
    }

    fn is_bare_return(statement: &StructuredStatement) -> bool {
        matches!(
            statement,
            StructuredStatement::Semantic {
                statement: khymics_core::ir::SemanticStatement {
                    kind: SemanticStatementKind::Return { value: None },
                    ..
                },
                ..
            }
        )
    }

    fn has_loop_or_try(statement: &StructuredStatement) -> bool {
        Self::flatten(statement).iter().any(|item| {
            matches!(
                item,
                StructuredStatement::While { .. }
                    | StructuredStatement::DoWhile { .. }
                    | StructuredStatement::For { .. }
                    | StructuredStatement::Try { .. }
                    | StructuredStatement::Switch { .. }
            )
        })
    }

    fn flatten(statement: &StructuredStatement) -> Vec<StructuredStatement> {
        let mut output = vec![statement.clone()];
        let children: Vec<StructuredStatement> = match statement {
            StructuredStatement::Block { statements, .. } => statements.iter().cloned().collect(),
            StructuredStatement::If {
                then,
                otherwise: Some(otherwise),
                ..
            } => vec![(**then).clone(), (**otherwise).clone()],
            StructuredStatement::If { then, .. } => vec![(**then).clone()],
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. } => vec![(**body).clone()],
            _ => Vec::new(),
        };
        for child in &children {
            output.extend(Self::flatten(child));
        }
        output
    }

    fn peel(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        match &expression.kind {
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(
                    operator.as_ref(),
                    "int_convert"
                        | "uint_convert"
                        | "cast"
                        | "sign_extend"
                        | "zero_extend"
                        | "truncate"
                ) =>
            {
                Self::peel(operand)
            }
            _ => expression.clone(),
        }
    }
}
