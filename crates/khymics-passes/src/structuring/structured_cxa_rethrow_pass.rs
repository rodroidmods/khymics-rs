//! Port of `Khymics.Decompiler/Structuring/StructuredCxaRethrowPass.cs` (150 lines):
//! 结构化之后还留在可见代码里的 C++ 抛出：`__cxa_allocate_exception(8)` 分一块装 `Il2CppExceptionWrapper`（里面只有托管异常指针），
//! 把异常对象写进去，`__cxa_throw(包装, typeinfo, 析构)` 抛出——il2cpp 内联地重新抛出一个托管异常（finally 末尾重抛挂起的异常、
//! catch 里的 `throw;`）就是这一对。写进包装的值已由 `Semantics.StackSlotForwarding` 转发到 `__cxa_throw`
//! 的首个实参上，分配的结果没人再读（只剩一句调用）：首个实参就是抛出的托管异常，写成 `throw e;`。
//! 抛出若经过一层落地点（foreach 的 finally：`try { __cxa_throw(…) } catch { e.Dispose(); throw; }`），分配后紧跟的是那个 try，
//! 抛出在它体里的第一句。能收成 try/finally、catch 的那些已经由落地点与 finally 的趟剥掉（它们按 `__cxa_throw` 臂认），这里只收剩下的。
//! sanandreas VehicleDamage、game_3 PrivacyManager / Interstitial、game_4 AndroidTools 各一处。

use std::sync::Arc;

use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticStatement, SemanticStatementKind,
};

use super::structured_ast::{CatchClause, StructuredStatement};
use super::structured_continuation::StructuredContinuation;
use super::structured_cxx_personality::StructuredCxxPersonality;
use super::structured_jump_scopes::{JumpScope, StructuredRewrite};
use super::structured_local_writes::StructuredLocalWrites;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

const ALLOCATE: &str = "call.__cxa_allocate_exception";
const CXX_THROW: &str = "call.__cxa_throw";

/// C# `(bool InCatch, int? ExceptionId)`。
#[derive(Clone, Copy)]
struct ActiveCatch {
    in_catch: bool,
    exception_id: Option<i32>,
}

/// C# `StructuredCxaRethrowPass : IStructuredResugaringPass`。
pub struct StructuredCxaRethrowPass;

impl IStructuredResugaringPass for StructuredCxaRethrowPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Box::new(Self::rewrite_block(
            &body,
            ActiveCatch {
                in_catch: false,
                exception_id: None,
            },
        ))
    }
}

impl StructuredCxaRethrowPass {
    fn rewrite_block(
        block: &StructuredStatement,
        active_catch: ActiveCatch,
    ) -> StructuredStatement {
        let StructuredStatement::Block {
            statements: original_statements,
            ..
        } = block
        else {
            return block.clone();
        };
        let mut statements: Vec<StructuredStatement> = original_statements
            .iter()
            .map(|statement| Self::map_child(statement, active_catch))
            .collect();
        let mut index: usize = 0;
        while index < statements.len() {
            if !Self::is_allocation(&statements[index]) {
                index += 1;
                continue;
            }

            let mut next = index + 1;
            while next < statements.len() && StructuredContinuation::is_invisible(&statements[next])
            {
                next += 1;
            }

            if next < statements.len() {
                if let Some(rewritten) = Self::thrown(&statements[next], active_catch, 0) {
                    statements[next] = rewritten;
                    statements.remove(index);
                    // C# `index--` 后跟 for 的 `index++`，净效果停在原位看下一句。
                    continue;
                }
            }

            index += 1;
        }

        // NOTE(port): C# 以语句数未变且逐句 `ReferenceEquals` 判未变并原样返回；Rust 值语义以结构相等判。
        let unchanged = statements.len() == original_statements.len()
            && statements
                .iter()
                .zip(original_statements.iter())
                .all(|(a, b)| a == b);
        if unchanged {
            block.clone()
        } else {
            StructuredStatementFactory::block(statements)
        }
    }

    fn map_child(
        statement: &StructuredStatement,
        active_catch: ActiveCatch,
    ) -> StructuredStatement {
        let StructuredStatement::Try {
            body,
            handler,
            evidence,
            exception,
            catch_type,
            is_finally,
            catches,
            finally,
            is_fault,
        } = statement
        else {
            return StructuredRewrite::map_children(
                statement,
                JumpScope::root(None),
                &|child, _| Self::rewrite_block(child, active_catch),
            );
        };

        let rewritten_body = Self::rewrite_block(body, active_catch);
        if !catches.is_empty() {
            let rewritten_catches: Vec<CatchClause> = catches
                .iter()
                .map(|clause| {
                    // C# 裸 `throw;` 永远重抛最内层 catch 捕获的异常，不可沿用外层 catch 异常集把 `throw outerEx;` 改错；
                    // 若 catch 体内重新给异常变量赋了值（`ex = new Wrapped(ex); throw ex;`），也绝不能改成裸 `throw;`！
                    let ex_id = Self::local_id(clause.exception.as_ref())
                        .filter(|cid| !StructuredLocalWrites::writes(&clause.body, *cid));
                    let inner_catch = ActiveCatch {
                        in_catch: true,
                        exception_id: ex_id,
                    };
                    CatchClause {
                        body: Box::new(Self::rewrite_block(&clause.body, inner_catch)),
                        evidence: clause.evidence.clone(),
                        exception: clause.exception.clone(),
                        catch_type: clause.catch_type.clone(),
                        filter: clause.filter.clone(),
                    }
                })
                .collect();
            let rewritten_fin = finally.as_ref().map(|f| {
                Self::rewrite_block(
                    f,
                    ActiveCatch {
                        in_catch: false,
                        exception_id: None,
                    },
                )
            });
            return StructuredStatement::Try {
                body: Box::new(rewritten_body),
                handler: handler.clone(),
                evidence: evidence.clone(),
                exception: exception.clone(),
                catch_type: catch_type.clone(),
                is_finally: *is_finally,
                catches: Arc::from(rewritten_catches),
                finally: rewritten_fin.map(Box::new),
                is_fault: *is_fault,
            };
        }

        let handler_ex_id = if !*is_finally {
            Self::local_id(exception.as_ref())
                .filter(|hid| !StructuredLocalWrites::writes(handler, *hid))
        } else {
            None
        };
        let handler_catch = if *is_finally {
            ActiveCatch {
                in_catch: false,
                exception_id: None,
            }
        } else {
            ActiveCatch {
                in_catch: true,
                exception_id: handler_ex_id,
            }
        };
        let rewritten_handler = Self::rewrite_block(handler, handler_catch);
        let rewritten_fin = finally.as_ref().map(|f| {
            Self::rewrite_block(
                f,
                ActiveCatch {
                    in_catch: false,
                    exception_id: None,
                },
            )
        });
        StructuredStatement::Try {
            body: Box::new(rewritten_body),
            handler: Box::new(rewritten_handler),
            evidence: evidence.clone(),
            exception: exception.clone(),
            catch_type: catch_type.clone(),
            is_finally: *is_finally,
            catches: catches.clone(),
            finally: rewritten_fin.map(Box::new),
            is_fault: *is_fault,
        }
    }

    fn local_id(expression: Option<&Arc<SemanticExpression>>) -> Option<i32> {
        let expression = expression?;
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => None,
        }
    }

    fn is_allocation(statement: &StructuredStatement) -> bool {
        let StructuredStatement::Semantic { statement, .. } = statement else {
            return false;
        };
        let SemanticStatementKind::Expression { value } = &statement.kind else {
            return false;
        };
        matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if name.as_ref() == ALLOCATE)
    }

    /// 这句就是那次 `__cxa_throw`，或是首句为它的 try（抛出经过的落地点）：仅当重抛的是最内层 catch 捕获的异常时，发出 C# 裸重抛 `throw;` 以保留原始调用栈。
    fn thrown(
        statement: &StructuredStatement,
        active_catch: ActiveCatch,
        depth: i32,
    ) -> Option<StructuredStatement> {
        match statement {
            StructuredStatement::Semantic {
                statement: semantic,
                evidence,
            } => {
                let SemanticStatementKind::Expression { value } = &semantic.kind else {
                    return None;
                };
                let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &value.kind
                else {
                    return None;
                };
                if name.as_ref() != CXX_THROW || arguments.len() != 3 {
                    return None;
                }
                // `arguments` 的元素是 `SemanticExpression` 值（非 `Arc`）；
                // 首个实参即抛出的托管异常，归一为自有值再包 `Arc`。
                let thrown: &SemanticExpression = &arguments[0];
                if matches!(thrown.kind, SemanticExpressionKind::Constant { .. }) {
                    return None;
                }
                let thrown_local_id = match &thrown.kind {
                    SemanticExpressionKind::Local { id, .. } => Some(*id),
                    _ => None,
                };
                let is_bare_rethrow = active_catch.in_catch
                    && ((thrown_local_id.is_some()
                        && thrown_local_id == active_catch.exception_id)
                        || StructuredCxxPersonality::is_caught_exception(thrown));
                Some(StructuredStatement::Semantic {
                    statement: SemanticStatement {
                        kind: SemanticStatementKind::Throw {
                            value: Arc::new(thrown.clone()),
                            runtime_raised: false,
                            is_rethrow: is_bare_rethrow,
                        },
                        evidence: semantic.evidence.clone(),
                    },
                    evidence: evidence.clone(),
                })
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
            } if depth < 4 => {
                let StructuredStatement::Block {
                    statements: body_statements,
                    ..
                } = &**body
                else {
                    return None;
                };
                let mut first: usize = 0;
                while first < body_statements.len()
                    && StructuredContinuation::is_invisible(&body_statements[first])
                {
                    first += 1;
                }

                let inner = if first < body_statements.len() {
                    Self::thrown(&body_statements[first], active_catch, depth + 1)
                } else {
                    None
                }?;
                let mut new_body: Vec<StructuredStatement> =
                    body_statements.iter().cloned().collect();
                new_body[first] = inner;
                Some(StructuredStatement::Try {
                    body: Box::new(StructuredStatementFactory::block(new_body)),
                    handler: handler.clone(),
                    evidence: evidence.clone(),
                    exception: exception.clone(),
                    catch_type: catch_type.clone(),
                    is_finally: *is_finally,
                    catches: catches.clone(),
                    finally: finally.clone(),
                    is_fault: *is_fault,
                })
            }
            _ => None,
        }
    }
}
