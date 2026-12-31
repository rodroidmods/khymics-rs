//! Port of `Khymics.Decompiler/Structuring/StructuredDuplicatedCallPass.cs`
//! (257 lines): 去掉「同一条 void 调用被抄进臂里两次」的那份拷贝。
//!
//! 判据是 ISA 事实：两句来自同一条 `bl`（证据里的指令地址相同）才是拷贝。
//! 用户连写两次相同调用是两条 `bl`。中间可以是 ABI 占位、空语句，
//! 或两侧都终止的守卫。不绑方法名、脚本或 Unity 版本。

use std::collections::HashSet;

use khymics_core::evidence::EvidenceSourceKind;
use std::sync::Arc;

use khymics_core::ir::{
    SemanticAbi, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk as CoreWalk,
    SemanticStatementKind,
};

use crate::semantics::inlined_accessors::InlinedAccessorPurity;

use super::structured_ast::StructuredStatement;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredDuplicatedCallPass : IStructuredResugaringPass`。
pub struct StructuredDuplicatedCallPass;

impl Default for StructuredDuplicatedCallPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredDuplicatedCallPass {
    pub fn new() -> Self {
        Self
    }

    fn rewrite_core(body: StructuredStatement) -> StructuredStatement {
        Self::rewrite_block(&body)
    }

    fn rewrite_block(block: &StructuredStatement) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return block.clone();
        };
        let flattened = Self::flatten(statements);
        let statements: Vec<StructuredStatement> = flattened
            .iter()
            .map(|item| Self::rewrite_nested(item))
            .collect();

        let mut output: Vec<StructuredStatement> = Vec::new();
        let mut index: usize = 0;
        while index < statements.len() {
            // 结果被丢掉的内联访问器读只是一次字段读，不是要保住的调用。
            if let Some(load) = Self::try_call(&statements[index])
                && InlinedAccessorPurity::is_pure_load(load)
                && let Some(receiver) = Self::call_receiver(load)
                && !Self::contains_call(receiver)
            {
                index += 1;
                continue;
            }

            if let Some(call) = Self::try_call(&statements[index]).cloned()
                && let Some(copy_at) = Self::try_duplicated_copy(&statements, index, &call)
            {
                output.push(statements[index].clone());
                for between in index + 1..copy_at {
                    output.push(statements[between].clone());
                }
                index = copy_at + 1;
                continue;
            }

            // 有返回值的同一条调用：结果被丢掉的那次紧跟着「x = 同一调用」。
            if let Some(discarded) = Self::try_call(&statements[index]).cloned()
                && Self::is_assigned_same_call(&statements, index, &discarded)
            {
                index += 1;
                continue;
            }

            output.push(statements[index].clone());
            index += 1;
        }

        StructuredStatementFactory::block(output)
    }

    fn is_assigned_same_call(
        statements: &[StructuredStatement],
        call_at: usize,
        call: &SemanticExpression,
    ) -> bool {
        for statement in &statements[call_at + 1..] {
            let StructuredStatement::Semantic { statement: sem, .. } = statement else {
                return false;
            };
            if SemanticAbi::is_placeholder_statement(sem) {
                continue;
            }
            return matches!(&sem.kind, SemanticStatementKind::Assign { value, .. }
                if matches!(&value.kind, SemanticExpressionKind::Call { .. })
                    && Self::same_instruction(call, value));
        }
        false
    }

    fn try_duplicated_copy(
        statements: &[StructuredStatement],
        call_at: usize,
        call: &SemanticExpression,
    ) -> Option<usize> {
        for (index, statement) in statements.iter().enumerate().skip(call_at + 1) {
            if let StructuredStatement::If { .. } = statement
                && Self::is_transparent_guard(statement)
            {
                continue;
            }
            let StructuredStatement::Semantic { statement: sem, .. } = statement else {
                return None;
            };
            if SemanticAbi::is_placeholder_statement(sem) {
                continue;
            }
            let other = Self::try_call(statement)?;
            if !Self::same_instruction(call, other) {
                return None;
            }
            return Some(index);
        }
        None
    }

    /// 同一条机器指令发出的两份调用：指令证据地址相同且不空。
    fn same_instruction(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        let (
            SemanticExpressionKind::Call {
                display_name: left_name,
                ..
            },
            SemanticExpressionKind::Call {
                display_name: right_name,
                ..
            },
        ) = (&left.kind, &right.kind)
        else {
            return false;
        };
        left_name == right_name && {
            let sites = Self::sites(left);
            !sites.is_empty() && sites == Self::sites(right)
        }
    }

    fn sites(call: &SemanticExpression) -> Vec<u64> {
        let mut seen: HashSet<u64> = HashSet::new();
        let mut output: Vec<u64> = call
            .evidence
            .items()
            .iter()
            .filter(|item| item.source_kind == EvidenceSourceKind::Instruction)
            .filter_map(|item| item.address_start)
            .filter(|address| seen.insert(*address))
            .collect();
        output.sort_unstable();
        output
    }

    /// 提前退出的守卫：每个写出的臂都以 return / throw / break / continue 结束。
    fn is_transparent_guard(guard: &StructuredStatement) -> bool {
        let StructuredStatement::If {
            then, otherwise, ..
        } = guard
        else {
            return false;
        };
        Self::is_terminating(then)
            && otherwise
                .as_ref()
                .is_none_or(|item| Self::is_terminating(item))
    }

    fn is_terminating(block: &StructuredStatement) -> bool {
        let StructuredStatement::Block { statements, .. } = block else {
            return false;
        };
        let mut last: Option<StructuredStatement> = None;
        for statement in Self::flatten(statements) {
            if let StructuredStatement::Semantic { statement: sem, .. } = &statement
                && SemanticAbi::is_placeholder_statement(sem)
            {
                continue;
            }
            last = Some(statement);
        }
        match &last {
            Some(StructuredStatement::Semantic { statement: sem, .. }) => matches!(
                sem.kind,
                SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. }
            ),
            Some(StructuredStatement::Break { .. } | StructuredStatement::Continue { .. }) => true,
            Some(StructuredStatement::If { .. }) => {
                Self::is_transparent_guard(last.as_ref().expect("checked"))
            }
            _ => false,
        }
    }

    fn contains_call(expression: &SemanticExpression) -> bool {
        CoreWalk::all(Some(&Arc::new(expression.clone()))).iter().any(|node| {
            (matches!(&node.kind, SemanticExpressionKind::Call { .. })
                && !InlinedAccessorPurity::is_pure_load(node))
                || matches!(
                    node.kind,
                    SemanticExpressionKind::NewObject { .. }
                        | SemanticExpressionKind::NewArray { .. }
                        | SemanticExpressionKind::Await { .. }
                )
                || matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.starts_with("call."))
        })
    }

    fn try_call(statement: &StructuredStatement) -> Option<&SemanticExpression> {
        let StructuredStatement::Semantic { statement: sem, .. } = statement else {
            return None;
        };
        if let SemanticStatementKind::Expression { value } = &sem.kind
            && matches!(value.kind, SemanticExpressionKind::Call { .. })
        {
            Some(value)
        } else {
            None
        }
    }

    fn call_receiver(call: &SemanticExpression) -> Option<&SemanticExpression> {
        if let SemanticExpressionKind::Call { receiver, .. } = &call.kind {
            receiver.as_deref()
        } else {
            None
        }
    }

    fn flatten(statements: &[StructuredStatement]) -> Vec<StructuredStatement> {
        let mut output: Vec<StructuredStatement> = Vec::new();
        for statement in statements {
            if let StructuredStatement::Block {
                statements: nested, ..
            } = statement
            {
                output.extend(Self::flatten(nested));
            } else {
                output.push(statement.clone());
            }
        }
        output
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
                condition,
                body,
                evidence,
            } => StructuredStatement::DoWhile {
                condition: condition.clone(),
                body: Box::new(Self::rewrite_block(body)),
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
                cases: cases
                    .iter()
                    .map(|item| match item {
                        StructuredStatement::SwitchCase {
                            matches,
                            body,
                            evidence: case_evidence,
                            includes_default,
                        } => StructuredStatement::SwitchCase {
                            matches: matches.clone(),
                            body: Box::new(Self::rewrite_block(body)),
                            evidence: case_evidence.clone(),
                            includes_default: *includes_default,
                        },
                        other => other.clone(),
                    })
                    .collect(),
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
}

impl IStructuredResugaringPass for StructuredDuplicatedCallPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Box::new(Self::rewrite_core(*body))
    }
}
