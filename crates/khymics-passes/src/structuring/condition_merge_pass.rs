//! Port of `Khymics.Decompiler/Structuring/ConditionMergePass.cs` (110 lines):
//! 把只嵌一层的 `if` 合回 `&&`。
//!
//! 源码里的 `if (a && b)` 编译成两次条件跳转，归约出来就是
//! `if (a) { if (b) { … } }`。两者语义完全一样——`&&` 的短路求值就是"a 为真才
//! 算 b"——但嵌套形态每多一个条件就多缩进一层，几个条件下来正文已经推到屏幕右边，
//! 也看不出这几个条件本属同一句。
//!
//! 只在两层都没有 `else` 时合：内层有 `else` 的话，那个 `else` 在合并后
//! 会落到外层条件为假的路径上，不再是原来的分支。

use std::sync::Arc;

use khymics_core::ir::{SemanticExpression, SemanticExpressionKind, TypeConstraint};

use super::structured_ast::{CatchClause, StructuredStatement};
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{
    IControlFlowRewrite, IStructuredResugaringPass, StructuredResugaringContext,
};

/// C# `ConditionMergePass : IControlFlowRewrite`。
pub struct ConditionMergePass;

impl IStructuredResugaringPass for ConditionMergePass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Box::new(Self::rewrite_block(&body))
    }
}

impl IControlFlowRewrite for ConditionMergePass {}

impl ConditionMergePass {
    /// C# `RewriteBlock`。
    fn rewrite_block(block: &StructuredStatement) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return block.clone();
        };
        StructuredStatementFactory::block(
            statements
                .iter()
                .map(|statement| Self::rewrite_statement(statement)),
        )
    }

    /// C# `RewriteStatement`。
    fn rewrite_statement(statement: &StructuredStatement) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => Self::rewrite_block(statement),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => Self::merge(StructuredStatement::If {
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
                            .map(|clause: &CatchClause| CatchClause {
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
                    .map(|finally_block| Box::new(Self::rewrite_block(finally_block))),
                is_fault: *is_fault,
            },
            _ => statement.clone(),
        }
    }

    /// C# `Merge`。
    fn merge(conditional: StructuredStatement) -> StructuredStatement {
        let StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } = &conditional
        else {
            return conditional;
        };
        if otherwise.is_some() {
            return conditional;
        }
        let Some(inner) = Self::sole(then) else {
            return conditional;
        };
        let StructuredStatement::If {
            condition: inner_condition,
            then: inner_then,
            otherwise: inner_otherwise,
            evidence: inner_evidence,
        } = inner
        else {
            return conditional;
        };
        if inner_otherwise.is_some()
            || !Self::is_boolean_valued(condition)
            || !Self::is_boolean_valued(inner_condition)
        {
            return conditional;
        }

        StructuredStatement::If {
            condition: Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from("&&"),
                    left: condition.clone(),
                    right: inner_condition.clone(),
                },
                ty: condition.ty.clone(),
                evidence: condition.evidence.union(&inner_condition.evidence),
            }),
            then: inner_then.clone(),
            otherwise: None,
            evidence: evidence.union(inner_evidence),
        }
    }

    /// C# `Sole`：块里唯一的那条语句，穿过只包一层的嵌套块；不止一条时为 `null`。
    fn sole(block: &StructuredStatement) -> Option<&StructuredStatement> {
        let StructuredStatement::Block { statements, .. } = block else {
            return None;
        };
        let statement = if statements.len() == 1 {
            Some(&statements[0])
        } else {
            None
        };
        match statement {
            Some(nested @ StructuredStatement::Block { .. }) => Self::sole(nested),
            other => other,
        }
    }

    /// C# `IsBooleanValued`：
    /// 这个条件写成 C# 是不是一个 `bool`。比较与逻辑运算一定是；别的要看定型
    /// ——寄存器宽度推出来的整数合成 `a && b` 编译不过，那种情况维持嵌套。
    pub fn is_boolean_valued(condition: &SemanticExpression) -> bool {
        match &condition.kind {
            SemanticExpressionKind::Binary { operator, .. } => matches!(
                operator.as_ref(),
                "==" | "!=" | "<" | "<=" | ">" | ">=" | "&&" | "||"
            ),
            SemanticExpressionKind::Unary { operator, .. } => operator.as_ref() == "!",
            _ => match &condition.ty {
                TypeConstraint::Integer { width, .. } => *width == 1,
                TypeConstraint::ManagedValue { ty, .. } => {
                    ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Boolean"
                }
                _ => false,
            },
        }
    }
}
