//! Port of `Khymics.Decompiler/Structuring/StructuredLoopReturnExitPass.cs` (188 lines):
//! 出口是 return 的无条件循环交给 break 形的循环识别。clang 把计数循环的早退与走完都编成 return
//! （g2 UINavbar.GetItemCenterX：`while (true) { …; if (index == i) break; …; i++; if (n != i) continue; return x; } return center;`，
//! 源码 `for (int i = 0; i < items.Length; i++) { …; if (i == index) return center; x = …; } return x;`）。
//! 体末是 `if (c) continue; return R;` 或 `if (!c) return R;`（走完的出口）时：
//! 1. 本循环还有一处 break（if 里的早退，不在内层循环 / switch / try 里）、循环后紧接 `return E;`（E 是局部 / 形参 / 常量，或不带值）：
//! break 落到的就是这句，原地写成 `return E;`——之间什么也不执行，E 求值的时刻不变；循环后那句从此走不到，删掉。
//! 几处 break 共用的续流不抄成几份。
//! 2. 本循环里没有 break 了：体末写成 `if (!c) break;`，`return R;` 挪到循环后面（出口只这一处，挪出去还是那一刻求值）。
//! 之后 `while (true) { S; if (!c) break; }` 由 do-while / for 识别收走（LFTR 的 `i != max(n, 0)` 与入口守卫也在那里收回）。
//! 体末不是这个形状的循环不动：它的 break 是循环本来的出口，换成 return 只会让循环识别认不出（`while (t < end) yield return null;`）。
//!
//! NOTE(port): C# 靠 `ReferenceEquals` 判「没改写」；Rust 侧改写函数在内容未变时原样
//! 返回克隆（Block 未变返回原块克隆、保留其证据），等价面以内容相等代替引用相等。

use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticStatement,
    SemanticStatementKind,
};

use super::structured_ast::StructuredStatement;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{
    IControlFlowRewrite, IStructuredResugaringPass, StructuredResugaringContext,
};

/// C# `StructuredLoopReturnExitPass : IControlFlowRewrite`。
pub struct StructuredLoopReturnExitPass;

impl IStructuredResugaringPass for StructuredLoopReturnExitPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Box::new(Self::block(&body))
    }
}

impl IControlFlowRewrite for StructuredLoopReturnExitPass {}

impl StructuredLoopReturnExitPass {
    fn block(block: &StructuredStatement) -> StructuredStatement {
        let statements = statements_of(block);
        let mut changed = false;
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        let mut index = 0;
        while index < statements.len() {
            let statement = Self::statement(&statements[index]);
            if statement != statements[index] {
                changed = true;
            }

            let tail = match &statement {
                StructuredStatement::While {
                    condition, body, ..
                } if is_true_constant(condition) => Self::tail_exit(body),
                _ => None,
            };
            let Some((leaving, exit, tail_count)) = tail else {
                output.push(statement);
                index += 1;
                continue;
            };

            // `loop` / `body` 均取自改写后的 `statement`（C# 模式变量）。
            let mut body = match &statement {
                StructuredStatement::While { body, .. } => (**body).clone(),
                _ => unreachable!("tail_exit 只在 While 上命中"),
            };

            let follow = statements.get(index + 1);
            if Self::breaks(&body) == Some(1)
                && let Some(follow) = follow
                && is_simple_return(follow)
            {
                body = Self::replace_breaks(&body, follow);
                index += 1;
            }

            if Self::breaks(&body) != Some(0) {
                output.push(statement);
                index += 1;
                continue;
            }

            let mut new_body: Vec<StructuredStatement> =
                statements_of(&body)[..statements_of(&body).len() - tail_count].to_vec();
            new_body.push(StructuredStatement::If {
                condition: leaving.clone(),
                then: Box::new(StructuredStatementFactory::block([
                    StructuredStatement::Break {
                        evidence: leaving.evidence.clone(),
                    },
                ])),
                otherwise: None,
                evidence: leaving.evidence.clone(),
            });
            output.push(match &statement {
                StructuredStatement::While {
                    condition,
                    evidence,
                    ..
                } => StructuredStatement::While {
                    condition: condition.clone(),
                    body: Box::new(StructuredStatementFactory::block(new_body)),
                    evidence: evidence.clone(),
                },
                _ => unreachable!("tail_exit 只在 While 上命中"),
            });
            output.push(exit);
            changed = true;
            index += 1;
        }

        if changed {
            StructuredStatementFactory::block(output)
        } else {
            block.clone()
        }
    }

    /// 体末走完循环的那个出口：`if (c) continue; return R;`，或回边就落在体末、写成 `if (!c) return R;`。
    /// 两种写法是同一次跳转，差的只是块图里回边有没有隔一个空块。
    fn tail_exit(
        body: &StructuredStatement,
    ) -> Option<(Arc<SemanticExpression>, StructuredStatement, usize)> {
        let statements = statements_of(body);
        // [.., If { Then.Statements: [Continue], Else: null } test, Semantic { Return } exit]
        if statements.len() >= 2 {
            let exit = &statements[statements.len() - 1];
            let test = &statements[statements.len() - 2];
            if matches!(
                exit,
                StructuredStatement::Semantic {
                    statement: SemanticStatement {
                        kind: SemanticStatementKind::Return { .. },
                        ..
                    },
                    ..
                }
            ) && let StructuredStatement::If {
                condition,
                then,
                otherwise: None,
                ..
            } = test
                && let StructuredStatement::Block {
                    statements: then_statements,
                    ..
                } = &**then
                && then_statements.len() == 1
                && matches!(then_statements[0], StructuredStatement::Continue { .. })
            {
                return Some((
                    StructuredStatementFactory::negate(condition),
                    exit.clone(),
                    2,
                ));
            }
        }

        // [.., If { Then.Statements: [Semantic { Return } exit], Else: null } test]
        let test = statements.last()?;
        if let StructuredStatement::If {
            condition,
            then,
            otherwise: None,
            ..
        } = test
            && let StructuredStatement::Block {
                statements: then_statements,
                ..
            } = &**then
            && then_statements.len() == 1
            && matches!(
                &then_statements[0],
                StructuredStatement::Semantic {
                    statement: SemanticStatement {
                        kind: SemanticStatementKind::Return { .. },
                        ..
                    },
                    ..
                }
            )
        {
            return Some((condition.clone(), then_statements[0].clone(), 1));
        }

        None
    }

    /// 里层先改；没改的语句原样返回（同一个实例）。
    fn statement(statement: &StructuredStatement) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => Self::block(statement),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => {
                let rewritten_then = Self::block(then);
                let rewritten_else = otherwise
                    .as_ref()
                    .map(|else_block| Box::new(Self::block(else_block)));
                if rewritten_then == **then && rewritten_else == *otherwise {
                    statement.clone()
                } else {
                    StructuredStatement::If {
                        condition: condition.clone(),
                        then: Box::new(rewritten_then),
                        otherwise: rewritten_else,
                        evidence: evidence.clone(),
                    }
                }
            }
            StructuredStatement::While {
                condition,
                body,
                evidence,
                ..
            } => match Self::rewritten_body(body) {
                Some(new_body) => StructuredStatement::While {
                    condition: condition.clone(),
                    body: Box::new(new_body),
                    evidence: evidence.clone(),
                },
                None => statement.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => match Self::rewritten_body(body) {
                Some(new_body) => StructuredStatement::DoWhile {
                    body: Box::new(new_body),
                    condition: condition.clone(),
                    evidence: evidence.clone(),
                },
                None => statement.clone(),
            },
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                evidence,
                extra_initializers,
                extra_iterators,
            } => match Self::rewritten_body(body) {
                Some(new_body) => StructuredStatement::For {
                    initializer: initializer.clone(),
                    condition: condition.clone(),
                    iterator: iterator.clone(),
                    body: Box::new(new_body),
                    evidence: evidence.clone(),
                    extra_initializers: extra_initializers.clone(),
                    extra_iterators: extra_iterators.clone(),
                },
                None => statement.clone(),
            },
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => match Self::rewritten_body(body) {
                Some(new_body) => StructuredStatement::ForEach {
                    item: item.clone(),
                    collection: collection.clone(),
                    body: Box::new(new_body),
                    evidence: evidence.clone(),
                    typed_item: *typed_item,
                },
                None => statement.clone(),
            },
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                evidence,
                is_lock,
            } => match Self::rewritten_body(body) {
                Some(new_body) => StructuredStatement::Using {
                    resource: resource.clone(),
                    initializer: initializer.clone(),
                    body: Box::new(new_body),
                    evidence: evidence.clone(),
                    is_lock: *is_lock,
                },
                None => statement.clone(),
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
            } => {
                let rewritten_body = Self::block(body);
                let rewritten_handler = Self::block(handler);
                if rewritten_body == **body && rewritten_handler == **handler {
                    statement.clone()
                } else {
                    StructuredStatement::Try {
                        body: Box::new(rewritten_body),
                        handler: Box::new(rewritten_handler),
                        evidence: evidence.clone(),
                        exception: exception.clone(),
                        catch_type: catch_type.clone(),
                        is_finally: *is_finally,
                        catches: catches.clone(),
                        finally: finally.clone(),
                        is_fault: *is_fault,
                    }
                }
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => {
                let rewritten_cases: Vec<StructuredStatement> = cases
                    .iter()
                    .map(|item| match item {
                        StructuredStatement::SwitchCase {
                            matches,
                            body,
                            evidence,
                            includes_default,
                        } => StructuredStatement::SwitchCase {
                            matches: matches.clone(),
                            body: Box::new(Self::block(body)),
                            evidence: evidence.clone(),
                            includes_default: *includes_default,
                        },
                        other => other.clone(),
                    })
                    .collect();
                let rewritten_default = Self::block(default);
                let same_cases = rewritten_cases.iter().zip(cases.iter()).all(|(new, old)| {
                    let StructuredStatement::SwitchCase { body: new_body, .. } = new else {
                        return true;
                    };
                    let StructuredStatement::SwitchCase { body: old_body, .. } = old else {
                        return true;
                    };
                    new_body == old_body
                });
                if same_cases && rewritten_default == **default {
                    statement.clone()
                } else {
                    StructuredStatement::Switch {
                        selector: selector.clone(),
                        cases: Arc::from(rewritten_cases),
                        default: Box::new(rewritten_default),
                        evidence: evidence.clone(),
                    }
                }
            }
            other => other.clone(),
        }
    }

    /// 改过的体；没改为 null。
    fn rewritten_body(body: &StructuredStatement) -> Option<StructuredStatement> {
        let rewritten = Self::block(body);
        if rewritten != *body {
            Some(rewritten)
        } else {
            None
        }
    }

    /// 落到本循环之后的 break 有几处（不算内层循环 / switch 里的）；有一处在 try / using 里（离开时先跑 finally）就是 null。
    fn breaks(statement: &StructuredStatement) -> Option<i32> {
        match statement {
            StructuredStatement::Break { .. } => Some(1),
            StructuredStatement::Block { statements, .. } => {
                Self::sum(statements.iter().map(Self::breaks))
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                let then_count = Self::breaks(then)?;
                let else_count = match otherwise {
                    Some(otherwise) => Self::breaks(otherwise)?,
                    None => 0,
                };
                Some(then_count + else_count)
            }
            StructuredStatement::Try { body, handler, .. } => {
                if Self::breaks(body) == Some(0) && Self::breaks(handler) == Some(0) {
                    Some(0)
                } else {
                    None
                }
            }
            StructuredStatement::Using { body, .. } => {
                if Self::breaks(body) == Some(0) {
                    Some(0)
                } else {
                    None
                }
            }
            _ => Some(0),
        }
    }

    fn sum(counts: impl Iterator<Item = Option<i32>>) -> Option<i32> {
        let mut total: i32 = 0;
        for count in counts {
            total += count?;
        }
        Some(total)
    }

    /// 本循环的 break 换成 `exit`（只走 Block / If；有 break 的 try / using 在 `Breaks` 里已经排除）。
    fn replace_breaks(
        block: &StructuredStatement,
        exit: &StructuredStatement,
    ) -> StructuredStatement {
        StructuredStatementFactory::block(
            statements_of(block)
                .iter()
                .map(|statement| Self::replace(statement, exit)),
        )
    }

    fn replace(statement: &StructuredStatement, exit: &StructuredStatement) -> StructuredStatement {
        match statement {
            StructuredStatement::Break { .. } => exit.clone(),
            StructuredStatement::Block { .. } => Self::replace_breaks(statement, exit),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::replace_breaks(then, exit)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::replace_breaks(otherwise, exit))),
                evidence: evidence.clone(),
            },
            other => other.clone(),
        }
    }
}

/// 块内语句切片；非 Block 按空片处理，本趟调用点恒为块。
fn statements_of(statement: &StructuredStatement) -> &[StructuredStatement] {
    match statement {
        StructuredStatement::Block { statements, .. } => statements,
        _ => &[],
    }
}

fn is_true_constant(expression: &SemanticExpression) -> bool {
    matches!(
        &expression.kind,
        SemanticExpressionKind::Constant {
            value: ConstValue::Bool(true),
            ..
        }
    )
}

/// `return E;`，E 是局部 / 形参 / 常量，或不带值。
fn is_simple_return(statement: &StructuredStatement) -> bool {
    let StructuredStatement::Semantic {
        statement:
            SemanticStatement {
                kind: SemanticStatementKind::Return { value },
                ..
            },
        ..
    } = statement
    else {
        return false;
    };
    match value {
        None => true,
        Some(value) => matches!(
            value.kind,
            SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Constant { .. }
        ),
    }
}
