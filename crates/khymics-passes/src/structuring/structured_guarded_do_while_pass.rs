//! Port of `Khymics.Decompiler/Structuring/StructuredGuardedDoWhilePass.cs` (172 lines):
//! 把 `if (c) { do S while (c) }` 收成 `while (c) S`。
//!
//! il2cpp（2020–6000）把源码 `while (n < k)` 编成先测一次再
//! `do … while`。结构化之后就是包着 do-while 的同条件 if。
//! 整数上 `n <= k` 与 `n < k+1` 等价，也收。
//! 不绑循环变量名、脚本或 Unity 版本。

use std::sync::Arc;

use khymics_core::ir::{SemanticAbi, SemanticExpression, SemanticExpressionKind};

use crate::semantics::semantic_constants::SemanticConstants;

use super::structured_ast::StructuredStatement;
use super::structured_equality::StructuredEquality as StructuredEqualityLocal;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredGuardedDoWhilePass : IStructuredResugaringPass`。
pub struct StructuredGuardedDoWhilePass;

impl Default for StructuredGuardedDoWhilePass {
    fn default() -> Self {
        Self
    }
}

impl StructuredGuardedDoWhilePass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredGuardedDoWhilePass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        if matches!(&*body, StructuredStatement::Block { .. }) {
            Box::new(Self::rewrite_block(&body))
        } else {
            body
        }
    }
}

impl StructuredGuardedDoWhilePass {
    fn rewrite_block(block: &StructuredStatement) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return block.clone();
        };
        StructuredStatementFactory::block(
            statements.iter().map(|statement| Self::rewrite(statement)),
        )
    }

    fn rewrite(statement: &StructuredStatement) -> StructuredStatement {
        match statement {
            StructuredStatement::If {
                condition,
                then,
                otherwise: None,
                evidence,
            } if Self::try_single_do_while(then).is_some_and(|loop_stmt| {
                let StructuredStatement::DoWhile {
                    condition: loop_condition,
                    ..
                } = &loop_stmt
                else {
                    unreachable!("TrySingleDoWhile 只返回 DoWhile")
                };
                Self::same_guard(condition, loop_condition)
            }) =>
            {
                let loop_stmt = Self::try_single_do_while(then).expect("checked above");
                let StructuredStatement::DoWhile {
                    body: loop_body,
                    condition: loop_condition,
                    evidence: loop_evidence,
                } = &loop_stmt
                else {
                    unreachable!("TrySingleDoWhile 只返回 DoWhile")
                };
                StructuredStatement::While {
                    condition: loop_condition.clone(),
                    body: Box::new(Self::rewrite_block(loop_body)),
                    evidence: evidence.union(loop_evidence),
                }
            }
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
                    .map(|otherwise| Box::new(Self::rewrite_block(otherwise))),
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
                        .map(|item| match item {
                            StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence,
                                includes_default,
                            } => StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(Self::rewrite_block(body)),
                                evidence: evidence.clone(),
                                includes_default: *includes_default,
                            },
                            other => other.clone(),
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

    fn same_guard(left: &Arc<SemanticExpression>, right: &Arc<SemanticExpression>) -> bool {
        let left = Self::peel(left);
        let right = Self::peel(right);
        StructuredEqualityLocal::same(Some(&*left), Some(&*right))
            || Self::equivalent_integer_bound(&left, &right)
    }

    fn equivalent_integer_bound(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
    ) -> bool {
        let (
            SemanticExpressionKind::Binary {
                operator: first_op,
                left: first_left,
                right: first_right,
            },
            SemanticExpressionKind::Binary {
                operator: second_op,
                left: second_left,
                right: second_right,
            },
        ) = (&left.kind, &right.kind)
        else {
            return false;
        };
        if !Self::is_relational(first_op)
            || !Self::is_relational(second_op)
            || !StructuredEqualityLocal::same(
                Some(&*Self::peel(first_left)),
                Some(&*Self::peel(second_left)),
            )
        {
            return false;
        }
        let (Some(left_bound), Some(right_bound)) = (
            SemanticConstants::try_int64(first_right),
            SemanticConstants::try_int64(second_right),
        ) else {
            return false;
        };

        match (
            Self::bound(first_op, left_bound),
            Self::bound(second_op, right_bound),
        ) {
            (Some(first_bound), Some(second_bound)) => {
                first_bound.0 == second_bound.0 && first_bound.1 == second_bound.1
            }
            _ => false,
        }
    }

    /// then 里只能有这一句 do-while。嵌套 Block 摊平；ABI 占位句跳过。
    fn try_single_do_while(then: &StructuredStatement) -> Option<StructuredStatement> {
        let mut found: Option<StructuredStatement> = None;
        for statement in Self::flatten_top(then) {
            if let StructuredStatement::Semantic {
                statement: semantic,
                ..
            } = &statement
                && SemanticAbi::is_placeholder_statement(semantic)
            {
                continue;
            }

            if matches!(statement, StructuredStatement::DoWhile { .. }) && found.is_none() {
                found = Some(statement);
                continue;
            }

            return None;
        }

        found
    }

    fn flatten_top(block: &StructuredStatement) -> Vec<StructuredStatement> {
        let mut output = Vec::new();
        let StructuredStatement::Block { statements, .. } = block else {
            // C# `If.Statement` is a BlockSyntax; the Rust `If.then` is a bare
            // statement. A non-block then-arm is a one-statement sequence.
            output.push(block.clone());
            return output;
        };
        for statement in statements.iter() {
            if matches!(statement, StructuredStatement::Block { .. }) {
                output.extend(Self::flatten_top(statement));
            } else {
                output.push(statement.clone());
            }
        }
        output
    }

    fn bound(op: &str, value: i64) -> Option<(bool, i64)> {
        match op {
            "<" => Some((true, value)),
            "<=" if value < i64::MAX => Some((true, value + 1)),
            ">" => Some((false, value)),
            ">=" if value > i64::MIN => Some((false, value - 1)),
            _ => None,
        }
    }

    fn is_relational(op: &str) -> bool {
        matches!(op, "<" | "<=" | ">" | ">=")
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
            SemanticExpressionKind::Binary { .. } => {
                let SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } = &expression.kind
                else {
                    unreachable!("matched Binary above")
                };
                let mut peeled = (**expression).clone();
                if let SemanticExpressionKind::Binary {
                    operator: peeled_op,
                    left: peeled_left,
                    right: peeled_right,
                } = &mut peeled.kind
                {
                    *peeled_op = operator.clone();
                    *peeled_left = Self::peel(left);
                    *peeled_right = Self::peel(right);
                }
                Arc::new(peeled)
            }
            _ => expression.clone(),
        }
    }
}
