//! Port of `Khymics.Decompiler/Structuring/StructuredPrologueLoopPass.cs` (229 lines):
//! 空范围守卫编成 `if (n >= 1) { init; goto L; }`，循环头却落在
//! 后面某个 `if` 的 then 里、紧跟在 throw/return 之后。latch-for
//! 已经把 `L` 收成 for，但整方法仍是 `goto L`。
//!
//! 完整 `GotoCleanupPass` 的 skip-goto 反转会拆掉循环里的
//! 字符 switch，这里只搬这一处：then 以 `goto L` 结尾，且 L 后面
//! 是 for/while。il2cpp 2020–6000 的 counted for 入口都是这个形状，
//! 不绑脚本或类型名。

use std::sync::Arc;

use super::structured_ast::StructuredStatement;
use super::structured_blocks::StructuredBlocks;
use super::structured_continuation::StructuredContinuation;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{
    IControlFlowRewrite, IStructuredResugaringPass, StructuredResugaringContext,
};

/// C# `StructuredPrologueLoopPass : IControlFlowRewrite`。
pub struct StructuredPrologueLoopPass;

impl Default for StructuredPrologueLoopPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredPrologueLoopPass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredPrologueLoopPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Box::new(Self::rewrite_block(&body))
    }
}

impl IControlFlowRewrite for StructuredPrologueLoopPass {}

impl StructuredPrologueLoopPass {
    fn rewrite_block(block: &StructuredStatement) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return block.clone();
        };
        let flattened = StructuredBlocks::flatten(&StructuredStatementFactory::block(
            statements
                .iter()
                .map(|statement| Self::rewrite_nested(statement)),
        ));
        let StructuredStatement::Block {
            statements: flat_statements,
            ..
        } = &flattened
        else {
            return flattened;
        };
        let mut statements: Vec<StructuredStatement> = flat_statements.iter().cloned().collect();
        while Self::try_hoist_once(&mut statements) {}
        StructuredStatementFactory::block(statements)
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
            other => other.clone(),
        }
    }

    fn try_hoist_once(statements: &mut Vec<StructuredStatement>) -> bool {
        for index in 0..statements.len() {
            let StructuredStatement::If {
                then: prologue_then,
                ..
            } = &statements[index]
            else {
                continue;
            };
            let prologue_then = (**prologue_then).clone();
            let Some((label, setup)) = Self::then_ends_with_goto(&prologue_then) else {
                continue;
            };

            for later in (index + 1)..statements.len() {
                let StructuredStatement::If { .. } = &statements[later] else {
                    continue;
                };
                let host = statements[later].clone();
                let StructuredStatement::If {
                    condition: host_condition,
                    then: host_then,
                    otherwise: host_otherwise,
                    evidence: host_evidence,
                } = &host
                else {
                    unreachable!("checked If above")
                };
                let Some((reduced, suffix)) = Self::try_split_host(
                    host_condition,
                    host_then,
                    host_otherwise.as_deref(),
                    host_evidence,
                    &label,
                ) else {
                    continue;
                };
                if later - index > 8 {
                    continue;
                }

                let mut then_statements: Vec<StructuredStatement> = setup.clone();
                then_statements.extend(suffix.iter().cloned());
                let then = StructuredStatementFactory::block(then_statements);
                let mut skip: Vec<StructuredStatement> = statements[index + 1..later].to_vec();
                skip.push(reduced);
                let StructuredStatement::If {
                    condition: prologue_condition,
                    otherwise: prologue_otherwise,
                    evidence: prologue_evidence,
                    ..
                } = &statements[index]
                else {
                    unreachable!("checked If above")
                };
                let otherwise = match prologue_otherwise {
                    Some(existing) => {
                        let mut joined: Vec<StructuredStatement> = match &**existing {
                            StructuredStatement::Block { statements, .. } => {
                                statements.iter().cloned().collect()
                            }
                            other => vec![other.clone()],
                        };
                        joined.extend(skip);
                        StructuredStatementFactory::block(joined)
                    }
                    None => StructuredStatementFactory::block(skip),
                };
                statements[index] = StructuredStatement::If {
                    condition: prologue_condition.clone(),
                    then: Box::new(then),
                    otherwise: Some(Box::new(otherwise)),
                    evidence: prologue_evidence.clone(),
                };
                statements.drain(index + 1..=later);
                return true;
            }
        }

        false
    }

    /// C# `ThenEndsWithGoto`：返回 (label, setup)；setup 是去掉末尾 goto 的 then 语句。
    fn then_ends_with_goto(
        then: &StructuredStatement,
    ) -> Option<(Arc<str>, Vec<StructuredStatement>)> {
        let StructuredStatement::Block { statements, .. } = then else {
            return None;
        };
        let last = Self::last_visible(statements)?;
        let StructuredStatement::Goto { target_label, .. } = &statements[last] else {
            return None;
        };
        let label = target_label.clone();
        let mut setup: Vec<StructuredStatement> = statements.iter().cloned().collect();
        setup.remove(last);
        Some((label, setup))
    }

    /// 循环头常落在 then（源码 if 未反转）或 else（发射层把
    /// `QuoteMode` 检查翻过来）。两边都认。
    fn try_split_host(
        condition: &Arc<khymics_core::ir::SemanticExpression>,
        then: &StructuredStatement,
        otherwise: Option<&StructuredStatement>,
        evidence: &khymics_core::evidence::EvidenceSet,
        label: &Arc<str>,
    ) -> Option<(StructuredStatement, Vec<StructuredStatement>)> {
        if let Some((before, suffix)) = Self::try_split_at_label(then, label)
            && Self::prefix_ends_with_transfer(&before)
            && Self::suffix_starts_with_loop(&suffix)
        {
            return Some((
                StructuredStatement::If {
                    condition: condition.clone(),
                    then: Box::new(StructuredStatementFactory::block(before)),
                    otherwise: otherwise.map(|other| Box::new(other.clone())),
                    evidence: evidence.clone(),
                },
                suffix,
            ));
        }

        if let Some(other_block) = otherwise
            && let Some((before, suffix)) = Self::try_split_at_label(other_block, label)
            && Self::prefix_ends_with_transfer(&before)
            && Self::suffix_starts_with_loop(&suffix)
        {
            return Some((
                StructuredStatement::If {
                    condition: condition.clone(),
                    then: Box::new(then.clone()),
                    otherwise: Some(Box::new(StructuredStatementFactory::block(before))),
                    evidence: evidence.clone(),
                },
                suffix,
            ));
        }

        None
    }

    fn try_split_at_label(
        block: &StructuredStatement,
        label: &Arc<str>,
    ) -> Option<(Vec<StructuredStatement>, Vec<StructuredStatement>)> {
        let StructuredStatement::Block { statements, .. } = block else {
            return None;
        };
        for index in 0..statements.len() {
            let StructuredStatement::Label { name, .. } = &statements[index] else {
                continue;
            };
            if name.as_ref() != label.as_ref() {
                continue;
            }

            let before: Vec<StructuredStatement> = statements[..index].to_vec();
            let suffix: Vec<StructuredStatement> = statements[index + 1..].to_vec();
            return if suffix.is_empty() {
                None
            } else {
                Some((before, suffix))
            };
        }

        None
    }

    fn prefix_ends_with_transfer(prefix: &[StructuredStatement]) -> bool {
        Self::last_visible(prefix)
            .is_some_and(|last| StructuredContinuation::always_transfers(&prefix[last]))
    }

    fn suffix_starts_with_loop(suffix: &[StructuredStatement]) -> bool {
        let mut skipped = 0;
        for statement in suffix {
            if StructuredContinuation::is_invisible(statement) {
                continue;
            }

            if matches!(
                statement,
                StructuredStatement::For { .. } | StructuredStatement::While { .. }
            ) {
                return true;
            }

            if matches!(statement, StructuredStatement::Semantic { .. }) && skipped < 4 {
                skipped += 1;
                continue;
            }

            return false;
        }

        false
    }

    fn last_visible(statements: &[StructuredStatement]) -> Option<usize> {
        (0..statements.len())
            .rev()
            .find(|&index| !StructuredContinuation::is_invisible(&statements[index]))
    }
}
