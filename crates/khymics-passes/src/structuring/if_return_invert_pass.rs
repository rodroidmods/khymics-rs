//! Port of `Khymics.Decompiler/Structuring/IfReturnInvertPass.cs` (192 lines):
//! 把编译器为跳转方向取反的空 `return` 早退折回正条件。
//!
//! NOTE(port): C# 本类宣称 `: IControlFlowRewrite`；Rust 的 `IControlFlowRewrite`
//! 是 `IStructuredResugaringPass` 之上的标记 trait，`rewrite` 仍走后者中
//! （返回 `Box<StructuredStatement>`，内部即原 `RewriteBlock` 的 `Block` 结果）。

use std::sync::Arc;

use khymics_core::ir::{SemanticExpression, SemanticExpressionKind, SemanticStatementKind};

use super::structured_ast::StructuredStatement;
use super::structured_continuation::StructuredContinuation;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{
    IControlFlowRewrite, IStructuredResugaringPass, StructuredResugaringContext,
};

/// C# `IfReturnInvertPass : IControlFlowRewrite`（`CompilerInverted`/`Inverse` 为类内部静态表）。
pub struct IfReturnInvertPass;

impl Default for IfReturnInvertPass {
    fn default() -> Self {
        Self
    }
}

impl IfReturnInvertPass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for IfReturnInvertPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Box::new(rewrite_block(
            &body,
            StructuredStatementFactory::is_void(&context.semantic.return_type),
            false,
        ))
    }
}

impl IControlFlowRewrite for IfReturnInvertPass {}

/// C# 静态表 `CompilerInverted`。
fn compiler_inverted(operator: &str) -> bool {
    matches!(operator, "!=" | ">=" | ">")
}

/// C# 静态表 `Inverse`。
fn invert_operator(operator: &str) -> Option<&'static str> {
    match operator {
        "!=" => Some("=="),
        ">=" => Some("<"),
        ">" => Some("<="),
        _ => None,
    }
}

/// C# `RewriteBlock`（`voidTail`/`caseTail` 同名形参）。
fn rewrite_block(
    block: &StructuredStatement,
    void_tail: bool,
    case_tail: bool,
) -> StructuredStatement {
    let StructuredStatement::Block { statements, .. } = block else {
        return block.clone();
    };
    let mut rewritten: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
    for (index, statement) in statements.iter().enumerate() {
        // 后面只剩那个出口本身（void 方法末尾的 `return;`、switch 臂末尾的 `break;`）也还在尾部。
        let rest: Vec<&StructuredStatement> = statements[index + 1..]
            .iter()
            .filter(|next| !StructuredContinuation::is_invisible(next))
            .collect();
        let void_ok = void_tail
            && rest.iter().all(|next| {
                matches!(
                    next,
                    StructuredStatement::Semantic { statement: sem, .. }
                        if matches!(sem.kind, SemanticStatementKind::Return { value: None })
                )
            });
        let case_ok = case_tail
            && rest
                .iter()
                .all(|next| matches!(next, StructuredStatement::Break { .. }));
        rewritten.push(rewrite_statement(statement, void_ok, case_ok));
    }

    let mut output: Vec<StructuredStatement> = Vec::new();
    for index in 0..rewritten.len() {
        let guard_parts = if let StructuredStatement::If {
            condition,
            then,
            otherwise: None,
            evidence,
        } = &rewritten[index]
            && is_compiler_inverted(condition)
        {
            Some((condition.clone(), (**then).clone(), evidence.clone()))
        } else {
            None
        };
        if let Some((condition, then, evidence)) = guard_parts
            && ((void_tail && is_void_return_only(&then)) || (case_tail && is_break_only(&then)))
            && index + 1 < rewritten.len()
        {
            let mut rest = rewrite_block(
                &StructuredStatementFactory::block(rewritten[index + 1..].iter().cloned()),
                void_tail,
                case_tail,
            );
            if void_tail && is_void_return_only(&then) {
                rest = strip_trailing_void_return(&rest);
            }
            output.push(StructuredStatement::If {
                condition: invert(&condition),
                then: Box::new(rest),
                otherwise: None,
                evidence,
            });
            return StructuredStatementFactory::block(output);
        }
        output.push(rewritten[index].clone());
    }
    StructuredStatementFactory::block(output)
}

/// C# `RewriteStatement`。
fn rewrite_statement(
    statement: &StructuredStatement,
    void_tail: bool,
    case_tail: bool,
) -> StructuredStatement {
    match statement {
        StructuredStatement::Block { .. } => rewrite_block(statement, void_tail, case_tail),
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } => StructuredStatement::If {
            condition: condition.clone(),
            then: Box::new(rewrite_block(then, void_tail, case_tail)),
            otherwise: otherwise
                .as_ref()
                .map(|otherwise| Box::new(rewrite_block(otherwise, void_tail, case_tail))),
            evidence: evidence.clone(),
        },
        StructuredStatement::While {
            condition,
            body,
            evidence,
        } => StructuredStatement::While {
            condition: condition.clone(),
            body: Box::new(rewrite_block(body, false, false)),
            evidence: evidence.clone(),
        },
        StructuredStatement::DoWhile {
            body,
            condition,
            evidence,
        } => StructuredStatement::DoWhile {
            body: Box::new(rewrite_block(body, false, false)),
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
            body: Box::new(rewrite_block(body, false, false)),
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
                    .map(|case| match case {
                        StructuredStatement::SwitchCase {
                            matches,
                            body,
                            evidence: case_evidence,
                            includes_default,
                        } => StructuredStatement::SwitchCase {
                            matches: matches.clone(),
                            body: Box::new(rewrite_block(body, false, true)),
                            evidence: case_evidence.clone(),
                            includes_default: *includes_default,
                        },
                        other => other.clone(),
                    })
                    .collect::<Vec<_>>(),
            ),
            default: Box::new(rewrite_block(default, false, true)),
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
            body: Box::new(rewrite_block(body, void_tail, case_tail)),
            handler: Box::new(rewrite_block(handler, false, false)),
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

/// C# `StripTrailingVoidReturn`。
fn strip_trailing_void_return(block: &StructuredStatement) -> StructuredStatement {
    let StructuredStatement::Block { statements, .. } = block else {
        return block.clone();
    };
    let is_void_return = |s: &StructuredStatement| {
        matches!(
            s,
            StructuredStatement::Semantic { statement: sem, .. }
                if matches!(sem.kind, SemanticStatementKind::Return { value: None })
        )
    };
    if statements.is_empty() || !statements.last().is_some_and(is_void_return) {
        return block.clone();
    }
    StructuredStatementFactory::block(statements[..statements.len() - 1].iter().cloned())
}

/// C# `IsCompilerInverted`。
fn is_compiler_inverted(condition: &Arc<SemanticExpression>) -> bool {
    matches!(&condition.kind, SemanticExpressionKind::Binary { operator, .. } if compiler_inverted(operator))
}

/// C# `Invert`。
fn invert(condition: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
    if let SemanticExpressionKind::Binary { operator, .. } = &condition.kind
        && let Some(inverted) = invert_operator(operator)
    {
        let mut rebuilt = (**condition).clone();
        if let SemanticExpressionKind::Binary { operator: slot, .. } = &mut rebuilt.kind {
            *slot = Arc::from(inverted);
        }
        return Arc::new(rebuilt);
    }
    StructuredStatementFactory::negate(condition)
}

/// C# `IsVoidReturnOnly`。
fn is_void_return_only(then: &StructuredStatement) -> bool {
    let StructuredStatement::Block { statements, .. } = then else {
        return false;
    };
    let unwrapped = unwrap(statements);
    unwrapped.len() == 1
        && matches!(
            &unwrapped[0],
            StructuredStatement::Semantic { statement: sem, .. }
                if matches!(sem.kind, SemanticStatementKind::Return { value: None })
        )
}

/// C# `IsBreakOnly`。
fn is_break_only(then: &StructuredStatement) -> bool {
    let StructuredStatement::Block { statements, .. } = then else {
        return false;
    };
    let unwrapped = unwrap(statements);
    unwrapped.len() == 1 && matches!(unwrapped[0], StructuredStatement::Break { .. })
}

/// C# `Unwrap`。
fn unwrap(statements: &[StructuredStatement]) -> Vec<StructuredStatement> {
    if statements.len() == 1
        && let StructuredStatement::Block {
            statements: nested, ..
        } = &statements[0]
    {
        return unwrap(nested);
    }
    statements.to_vec()
}
