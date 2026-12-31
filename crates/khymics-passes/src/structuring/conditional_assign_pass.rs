//! Port of `Khymics.Decompiler/Structuring/ConditionalAssignPass.cs` (164 lines):
//! 把无分支的条件赋值写回 <c>if</c>。
//!
//! 源码里的 <c>if (c) n++;</c> 被编译器做成了 <c>cinc</c>——一条不跳转的指令，
//! 归约出来是 <c>n = c ? n + 1 : n</c>。两者语义相同，但后者读起来像在算什么，
//! 而它其实只是个条件自增；<c>n = c ? n + 1 : n</c> 这种"某一侧就是自己"的三元式，
//! 在源码里从来不会有人这么写。
//!
//! 判据是有一侧与赋值目标是同一处存储：那一侧什么也没做，整句就只在另一侧生效。

use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};

use super::condition_merge_pass::ConditionMergePass;
use super::flow_equivalence::StructuralEquality;
use super::structured_ast::StructuredStatement;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};
use crate::semantics::semantic_constants::SemanticConstants;

/// C# `ConditionalAssignPass : IStructuredResugaringPass`。
pub struct ConditionalAssignPass;

impl IStructuredResugaringPass for ConditionalAssignPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Box::new(Self::rewrite_block(&body))
    }
}

impl ConditionalAssignPass {
    /// C# `RewriteBlock`。
    fn rewrite_block(block: &StructuredStatement) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return block.clone();
        };
        StructuredStatementFactory::block(statements.iter().map(Self::rewrite_statement))
    }

    /// C# `RewriteStatement`。
    fn rewrite_statement(statement: &StructuredStatement) -> StructuredStatement {
        match statement {
            StructuredStatement::Semantic { .. } => Self::split(statement),
            StructuredStatement::Block { .. } => Self::rewrite_block(statement),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => Self::value_or_its_null(StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::rewrite_block(then)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::rewrite_block(otherwise))),
                evidence: evidence.clone(),
            }),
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
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => StructuredStatement::ForEach {
                item: item.clone(),
                collection: collection.clone(),
                body: Box::new(Self::rewrite_block(body)),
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
                body: Box::new(Self::rewrite_block(body)),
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
                        .map(|case| match case {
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
                catches: if catches.is_empty() {
                    catches.clone()
                } else {
                    Arc::from(
                        catches
                            .iter()
                            .map(|clause| super::structured_ast::CatchClause {
                                body: Box::new(Self::rewrite_block(&clause.body)),
                                evidence: clause.evidence.clone(),
                                exception: clause.exception.clone(),
                                catch_type: clause.catch_type.clone(),
                                filter: clause.filter.clone(),
                            })
                            .collect::<Vec<_>>(),
                    )
                },
                finally: finally
                    .as_ref()
                    .map(|fin| Box::new(Self::rewrite_block(fin))),
                is_fault: *is_fault,
            },
            _ => statement.clone(),
        }
    }

    /// <summary>
    /// <c>if (x != null) t = x; else t = null;</c> 就是 <c>t = x</c>：写进引用数组之前的类型检查只有非空才做，折掉之后两臂只差这一点（<c>array[1] = font</c>）。
    /// </summary>
    fn value_or_its_null(conditional: StructuredStatement) -> StructuredStatement {
        let StructuredStatement::If {
            condition,
            then,
            otherwise,
            ..
        } = &conditional
        else {
            return conditional;
        };
        let Some(otherwise) = otherwise else {
            return conditional;
        };
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return conditional;
        };
        if operator.as_ref() != "==" && operator.as_ref() != "!=" {
            return conditional;
        }
        if !Self::is_null_or_zero(right) {
            return conditional;
        }
        // 两臂各恰一句 Semantic-Assign。
        let single_assign = |block: &StructuredStatement| -> Option<(
            StructuredStatement,
            Arc<SemanticExpression>,
            Arc<SemanticExpression>,
        )> {
            let StructuredStatement::Block { statements, .. } = block else {
                return None;
            };
            if statements.len() != 1 {
                return None;
            }
            let StructuredStatement::Semantic { statement, .. } = &statements[0] else {
                return None;
            };
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                return None;
            };
            Some((statements[0].clone(), target.clone(), value.clone()))
        };
        let Some((kept, then_target, then_value)) = single_assign(then) else {
            return conditional;
        };
        let Some((other, other_target, other_value)) = single_assign(otherwise) else {
            return conditional;
        };
        if !StructuralEquality::equal_expression(&then_target, &other_target) {
            return conditional;
        }
        let (present_value, null_value) = if operator.as_ref() == "!=" {
            (then_value, other_value)
        } else {
            (other_value, then_value)
        };
        if StructuralEquality::equal_expression(&present_value, left)
            && matches!(left.ty, TypeConstraint::ManagedReference { .. })
            && Self::is_null_or_zero(&null_value)
        {
            if operator.as_ref() == "!=" {
                kept
            } else {
                other
            }
        } else {
            conditional
        }
    }

    /// C# `IsNullOrZero`（`Value: null or 0L or 0UL or 0`）。
    fn is_null_or_zero(expression: &SemanticExpression) -> bool {
        matches!(
            &expression.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::Null,
                ..
            }
        ) || SemanticConstants::try_int64(expression) == Some(0)
    }

    /// C# `Split`。
    fn split(semantic: &StructuredStatement) -> StructuredStatement {
        let StructuredStatement::Semantic { statement, .. } = semantic else {
            return semantic.clone();
        };
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return semantic.clone();
        };
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
        else {
            return semantic.clone();
        };
        if name.as_ref() != "ssa.select" || arguments.len() != 3 {
            return semantic.clone();
        }
        let condition = &arguments[0];
        let when_true = &arguments[1];
        let when_false = &arguments[2];
        if !ConditionMergePass::is_boolean_valued(condition)
            || !Self::target_is_non_throwing(target)
        {
            return semantic.clone();
        }

        if Self::same_storage(target, when_false) {
            return Self::guarded(semantic, target, condition, when_true);
        }
        if Self::same_storage(target, when_true) {
            let negated = SemanticExpression::new(
                SemanticExpressionKind::Unary {
                    operator: Arc::from("!"),
                    operand: Arc::new(condition.clone()),
                },
                condition.ty.clone(),
                condition.evidence.clone(),
            );
            return Self::guarded(semantic, target, &negated, when_false);
        }
        semantic.clone()
    }

    /// C# `Guarded`。
    fn guarded(
        semantic: &StructuredStatement,
        target: &Arc<SemanticExpression>,
        condition: &SemanticExpression,
        value: &SemanticExpression,
    ) -> StructuredStatement {
        let StructuredStatement::Semantic { statement, .. } = semantic else {
            unreachable!("checked by caller")
        };
        StructuredStatement::If {
            condition: Arc::new(condition.clone()),
            then: Box::new(StructuredStatementFactory::block(vec![
                StructuredStatement::Semantic {
                    statement: SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: Arc::new(value.clone()),
                        },
                        evidence: statement.evidence.clone(),
                    },
                    evidence: semantic.evidence().clone(),
                },
            ])),
            otherwise: None,
            evidence: semantic.evidence().clone(),
        }
    }

    /// <summary>
    /// 两个表达式指的是不是同一处存储。局部按编号认，字段按键与接收者认——同一个字段读回来
    /// 的表达式是两个不同的节点，但存储是一处。
    /// </summary>
    fn same_storage(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: first, .. },
                SemanticExpressionKind::Local { id: second, .. },
            ) => first == second,
            (
                SemanticExpressionKind::Field {
                    key: first_key,
                    receiver: first_receiver,
                    is_static: first_static,
                },
                SemanticExpressionKind::Field {
                    key: second_key,
                    receiver: second_receiver,
                    is_static: second_static,
                },
            ) => {
                first_key == second_key
                    && first_static == second_static
                    && match (first_receiver, second_receiver) {
                        (None, None) => true,
                        (Some(a), Some(b)) => Self::same_storage(a, b),
                        _ => false,
                    }
            }
            (
                SemanticExpressionKind::Parameter { index: first, .. },
                SemanticExpressionKind::Parameter { index: second, .. },
            ) => first == second,
            _ => false,
        }
    }

    /// <summary>
    /// 目标地址本身不可能抛异常（局部、形参、this 字段、值类型栈字段）：
    /// 否则 <c>obj.f = c ? v : obj.f</c> 改写成 <c>if (c) obj.f = v;</c> 会在 <c>obj == null && !c</c> 时吞掉 NRE。
    /// </summary>
    fn target_is_non_throwing(target: &SemanticExpression) -> bool {
        match &target.kind {
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. } => true,
            SemanticExpressionKind::Field {
                is_static: false,
                receiver: Some(receiver),
                ..
            } => {
                matches!(
                    &receiver.kind,
                    SemanticExpressionKind::Parameter { index: -1, .. }
                ) || (matches!(receiver.ty, TypeConstraint::ManagedValue { .. })
                    && Self::target_is_non_throwing(receiver))
            }
            _ => false,
        }
    }
}
