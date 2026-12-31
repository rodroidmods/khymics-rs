//! Port of `Khymics.Decompiler/Structuring/StructuredEmptyIfPass.cs` (90 lines):
//! 两臂都空了的 `if`（条件没有副作用）整句删掉；只剩 else 的翻成 `if (!c) { … }`。
//! 前面的趟把运行时检查（数组写入前的协变检查、越界 / 判空的助手块）从臂里拿掉之后，
//! 条件本身还留着，源码里没有这句。条件里有调用的不动——那可能是 `if (Try(...)) { }`。

use std::sync::Arc;

use khymics_core::ir::SemanticExpression;

use crate::semantics::evaluation_effects::EvaluationEffects;

use super::structured_ast::StructuredStatement;
use super::structured_continuation::StructuredContinuation;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{
    IControlFlowRewrite, IStructuredResugaringPass, StructuredResugaringContext,
};

/// C# `StructuredEmptyIfPass : IControlFlowRewrite`。
pub struct StructuredEmptyIfPass;

impl IStructuredResugaringPass for StructuredEmptyIfPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Box::new(Self::rewrite_block(&body))
    }
}

impl IControlFlowRewrite for StructuredEmptyIfPass {}

impl StructuredEmptyIfPass {
    /// C# `RewriteBlock`。
    fn rewrite_block(block: &StructuredStatement) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return block.clone();
        };
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        for statement in statements.iter() {
            let rewritten = Self::rewrite_nested(statement);
            if let StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } = &rewritten
                && Self::is_empty(then)
                && Self::is_pure(condition)
            {
                if otherwise.is_none()
                    || otherwise
                        .as_ref()
                        .is_some_and(|otherwise| Self::is_empty(otherwise))
                {
                    continue;
                }

                output.push(StructuredStatement::If {
                    condition: StructuredStatementFactory::negate(condition),
                    then: otherwise.clone().expect("checked above"),
                    otherwise: None,
                    evidence: evidence.clone(),
                });
                continue;
            }

            output.push(rewritten);
        }

        StructuredStatementFactory::block(output)
    }

    /// C# `RewriteNested`。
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
                catches: catches.clone(),
                finally: finally.clone(),
                is_fault: *is_fault,
            },
            _ => statement.clone(),
        }
    }

    /// C# `IsDead`：条件无副作用、两臂都空（或没有 else）的 if：什么也不做，整句可删。
    pub fn is_dead(statement: &StructuredStatement) -> bool {
        let StructuredStatement::If {
            condition,
            then,
            otherwise,
            ..
        } = statement
        else {
            return false;
        };
        Self::is_empty(then)
            && otherwise
                .as_ref()
                .is_none_or(|otherwise| Self::is_empty(otherwise))
            && Self::is_pure(condition)
    }

    /// C# `IsEmpty`。
    fn is_empty(block: &StructuredStatement) -> bool {
        let StructuredStatement::Block { statements, .. } = block else {
            return false;
        };
        statements.iter().all(|statement| {
            StructuredContinuation::is_invisible(statement) || Self::is_empty(statement)
        })
    }

    /// C# `IsPure`：条件里没有调用 / 分配（可能有副作用或被当成"调用了但没用结果"的源码）。
    fn is_pure(condition: &Arc<SemanticExpression>) -> bool {
        !EvaluationEffects::any_observable(condition)
    }
}
