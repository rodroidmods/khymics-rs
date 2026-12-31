//! Port of `Khymics.Decompiler/Structuring/StructuredTailContinuePass.cs` (115 lines):
//! 删掉落在循环体「尾位置」上的 `continue`：从那里往下落，走到的就是下一圈（while 回头测条件、
//! for 走步进、do-while 测条件、foreach 取下一个），与 continue 同一处。尾位置沿语句表末尾往外传：
//! 块的最后一句、if 两臂、try 体与 catch 体（落出去就是 try 之后）、finally 包着的 try 体（continue 也要先跑
//! finally）、using 体。switch 分支不传（C# 不许落出分支）。判据只看结构位置。
//!
//! NOTE(port): C# 以引用身份（`ReferenceEquals`）判「没变」；Rust 值语义下以
//! 结构相等（`PartialEq`）代之（与 `goto_cleanup_pass.rs` 的同类 NOTE 一致）。

use std::sync::Arc;

use super::structured_ast::StructuredStatement;
use super::structured_continuation::StructuredContinuation;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{
    IControlFlowRewrite, IStructuredResugaringPass, StructuredResugaringContext,
};

/// C# `StructuredTailContinuePass : IControlFlowRewrite`。
pub struct StructuredTailContinuePass;

impl Default for StructuredTailContinuePass {
    fn default() -> Self {
        Self
    }
}

impl StructuredTailContinuePass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredTailContinuePass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Box::new(Self::block(&body, false))
    }
}

impl IControlFlowRewrite for StructuredTailContinuePass {}

impl StructuredTailContinuePass {
    fn block(block: &StructuredStatement, tail: bool) -> StructuredStatement {
        let StructuredStatement::Block {
            statements,
            evidence,
        } = block
        else {
            return block.clone();
        };
        let original_len = statements.len();
        // 尾位置上的 `if (c) continue; break;` 就是 `if (!c) break;`：落下去正好是下一圈（do-while 这才认得出来）。
        let mut working: Vec<StructuredStatement> = statements.iter().cloned().collect();
        if tail && working.len() >= 2 {
            let exit = working[working.len() - 1].clone();
            let candidate = working[working.len() - 2].clone();
            if matches!(exit, StructuredStatement::Break { .. })
                && let StructuredStatement::If {
                    condition,
                    then,
                    otherwise: None,
                    evidence: test_evidence,
                } = &candidate
                && matches!(
                    &**then,
                    StructuredStatement::Block { statements: inner, .. }
                        if inner.len() == 1
                            && matches!(inner[0], StructuredStatement::Continue { .. })
                )
            {
                let condition = condition.clone();
                let test_evidence = test_evidence.clone();
                working.truncate(working.len() - 2);
                working.push(StructuredStatement::If {
                    condition: StructuredStatementFactory::negate(&condition),
                    then: Box::new(StructuredStatementFactory::block([exit])),
                    otherwise: None,
                    evidence: test_evidence,
                });
            }
        }

        let last = StructuredContinuation::previous_visible(&working, working.len() as i32);
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(working.len());
        let mut changed = false;
        for (index, statement) in working.iter().enumerate() {
            let at_tail = tail && last >= 0 && index as i32 == last;
            if at_tail && matches!(statement, StructuredStatement::Continue { .. }) {
                changed = true;
                continue;
            }

            let next = Self::statement(statement, at_tail);
            changed |= next != *statement;
            output.push(next);
        }

        if changed || output.len() != original_len {
            StructuredStatementFactory::block(output)
        } else {
            let _ = evidence;
            block.clone()
        }
    }

    fn statement(statement: &StructuredStatement, tail: bool) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => Self::block(statement, tail),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => {
                let new_then = Self::block(then, tail);
                let new_otherwise = otherwise
                    .as_ref()
                    .map(|else_block| Self::block(else_block, tail));
                let otherwise_unchanged = match (&new_otherwise, otherwise) {
                    (None, None) => true,
                    (Some(new_else), Some(old_else)) => new_else == &**old_else,
                    _ => false,
                };
                if new_then == **then && otherwise_unchanged {
                    statement.clone()
                } else {
                    StructuredStatement::If {
                        condition: condition.clone(),
                        then: Box::new(new_then),
                        otherwise: new_otherwise.map(Box::new),
                        evidence: evidence.clone(),
                    }
                }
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
            } => {
                let body = Self::block(body, tail);
                // finally 体里的 continue 是跳出 finally，C# 本来就不许；只看 catch 体。
                let handler = Self::block(handler, !*is_finally && tail);
                StructuredStatement::Try {
                    body: Box::new(body),
                    handler: Box::new(handler),
                    evidence: evidence.clone(),
                    exception: exception.clone(),
                    catch_type: catch_type.clone(),
                    is_finally: *is_finally,
                    catches: catches.clone(),
                    finally: finally.clone(),
                    is_fault: *is_fault,
                }
            }
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                evidence,
                is_lock,
            } => StructuredStatement::Using {
                resource: resource.clone(),
                initializer: initializer.clone(),
                body: Box::new(Self::block(body, tail)),
                evidence: evidence.clone(),
                is_lock: *is_lock,
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::block(body, true)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::rewrite_do_body(body)),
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
                body: Box::new(Self::block(body, true)),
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
                body: Box::new(Self::block(body, true)),
                evidence: evidence.clone(),
                typed_item: *typed_item,
            },
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => {
                // 分支末尾不是尾位置；分支里的循环照常处理。
                StructuredStatement::Switch {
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
                                    body: Box::new(Self::block(body, false)),
                                    evidence: evidence.clone(),
                                    includes_default: *includes_default,
                                },
                                other => other.clone(),
                            })
                            .collect::<Vec<_>>(),
                    ),
                    default: Box::new(Self::block(default, false)),
                    evidence: evidence.clone(),
                }
            }
            other => other.clone(),
        }
    }

    fn rewrite_do_body(body: &StructuredStatement) -> StructuredStatement {
        Self::block(body, true)
    }
}
