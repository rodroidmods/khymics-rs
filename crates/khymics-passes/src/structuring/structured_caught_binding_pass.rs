//! Port of `Khymics.Decompiler/Structuring/StructuredCaughtBindingPass.cs` (301 lines):
//! 落地点读异常对象（`__cxa_begin_catch` 折成的 `caught.exception()`）没有绑到 catch 变量的，按它实际在哪绑：
//! - 在 handler 里，隔着一层内层 try（`catch { try { ex = caught; LogError(ex.Message); } finally-like … }`：LSDA 的调用点区间把这句读也圈进了内层 try）：是最内层那个 handler 的异常。
//! - 在 handler 外（handler 从循环里跳出去，落地点的代码接在循环后面：`try { Sleep(); again = true; } catch { } while (again); ex = caught;`）：是前面最近一个能走出来的 handler 接到的异常，
//!   在 handler 里存进局部，外面读这个局部。
//!
//! 以前这些读一律写成名字 `e`，指不到任何声明（CS0103），或者指到了后面另一个 catch 的变量。

use std::cell::{Cell, RefCell};
use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionMap as CoreExpressionMap,
    SemanticExpressionWalk as CoreWalk, SemanticStatement, SemanticStatementKind,
};

use super::structured_ast::{CatchClause, StructuredStatement};
use super::structured_cxx_personality::StructuredCxxPersonality;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_jump_scopes::{JumpScope, StructuredRewrite};
use super::structured_local_numbering::StructuredLocalNumbering;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// 新局部工厂：C# `Func<string, EvidenceSet, SemanticExpression.Local>`。
type FreshLocal<'a> = &'a dyn Fn(&str, &EvidenceSet) -> Arc<SemanticExpression>;

/// C# `StructuredCaughtBindingPass : IStructuredResugaringPass`。
pub struct StructuredCaughtBindingPass;

impl IStructuredResugaringPass for StructuredCaughtBindingPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let mut bound: StructuredStatement = *body;
        let next_id = Cell::new(StructuredLocalNumbering::next_outer_id(
            StructuredExpressionWalk::all(&bound)
                .iter()
                .filter_map(|node| match &node.kind {
                    SemanticExpressionKind::Local { id, .. } => Some(*id),
                    _ => None,
                }),
        ));
        // C# `Fresh(name, evidence)`：`new(nextId++, name, ManagedReference(TypeKey("mscorlib.dll", "System", "Exception"), evidence), evidence)`。
        // `next_outer_id` 的计数器经 `Cell` 穿闭包（C# 闭包捕获 `nextId` 的等价面）。
        let fresh = |name: &str, evidence: &EvidenceSet| -> Arc<SemanticExpression> {
            let id = next_id.get();
            next_id.set(id + 1);
            Arc::new(SemanticExpression::local(
                id,
                Some(Arc::from(name)),
                StructuredCxxPersonality::exception_reference(evidence),
                evidence.clone(),
            ))
        };
        let fresh_ref: FreshLocal = &fresh;

        // 只看这个体自己执行到的读：lambda 体里的落地点读的是它自己接到的异常，它的块图另行结构化、由它自己的这一趟来绑。
        // 以前连 lambda 体一起看：宿主前面有个能走出来的 catch 时，lambda 里的读被接到宿主的 `caught` 上——
        // `catch (Exception ex) { tcs.SetException(ex); }` 成了 `catch { tcs.SetException(caught); }`，交出去的是宿主的另一个异常（没有残留标记）。
        if StructuredExpressionWalk::evaluated(&bound)
            .iter()
            .any(|node| Self::is_caught(node))
        {
            bound = Self::bind_in_handlers(&bound, fresh_ref);
            if StructuredExpressionWalk::evaluated(&bound)
                .iter()
                .any(|node| Self::is_caught(node))
            {
                let targets: RefCell<HashSet<i32>> = RefCell::new(HashSet::new());
                {
                    let outside = Outside {
                        targets: &targets,
                        fresh: None,
                        next: Cell::new(0),
                        last: Cell::new(-1),
                        last_local: RefCell::new(None),
                    };
                    let _ = outside.visit(&bound);
                }
                if !targets.borrow().is_empty() {
                    let outside = Outside {
                        targets: &targets,
                        fresh: Some(fresh_ref),
                        next: Cell::new(0),
                        last: Cell::new(-1),
                        last_local: RefCell::new(None),
                    };
                    bound = outside.visit(&bound);
                }
            }
        }

        let mentions = StructuredExpressionWalk::count_locals(&bound);
        bound = Self::split_shared(&bound, &mentions, fresh_ref);

        Box::new(bound)
    }
}

impl StructuredCaughtBindingPass {
    /// catch 变量和外面共用一个局部（同一个寄存器接异常，分析把它们并成了一张网）：catch 子句的变量只在子句里有名字（外面的写 CS0103）。
    /// 子句自己换一个变量，进 handler 先存给那个局部。
    fn split_shared(
        statement: &StructuredStatement,
        mentions: &IndexMap<i32, i32>,
        fresh: FreshLocal,
    ) -> StructuredStatement {
        if let StructuredStatement::Block {
            statements,
            evidence,
        } = statement
        {
            return StructuredStatement::Block {
                statements: Arc::from(
                    statements
                        .iter()
                        .map(|item| Self::split_shared(item, mentions, fresh))
                        .collect::<Vec<_>>(),
                ),
                evidence: evidence.clone(),
            };
        }

        let mapped =
            StructuredRewrite::map_children(statement, JumpScope::root(None), &|child, _| {
                Self::split_shared(child, mentions, fresh)
            });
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
        } = &mapped
        else {
            return mapped;
        };

        if !catches.is_empty() {
            let mut changed = false;
            let mut new_catches: Vec<CatchClause> = Vec::with_capacity(catches.len());
            for clause in catches.iter() {
                if let Some(clause_shared) = clause.exception.as_ref() {
                    let Some(shared_id) = Self::local_id(clause_shared) else {
                        new_catches.push(clause.clone());
                        continue;
                    };
                    // 子句声明本身也算一次提及（`+ 1` 与 C# 同口径）。
                    let within_clause = StructuredExpressionWalk::count_locals(&clause.body)
                        .get(&shared_id)
                        .copied()
                        .unwrap_or(0)
                        + clause.filter.as_ref().map_or(0, |flt| {
                            CoreWalk::all(Some(flt))
                                .iter()
                                .filter(|node| Self::local_id(node) == Some(shared_id))
                                .count() as i32
                        })
                        + 1;
                    if mentions.get(&shared_id).copied().unwrap_or(0) > within_clause {
                        let mut own = (*fresh("e", &clause.evidence)).clone();
                        own.ty = clause_shared.ty.clone();
                        let own_clause: Arc<SemanticExpression> = Arc::new(own);
                        let rewritten_filter = clause.filter.as_ref().map(|f| {
                            CoreExpressionMap::map(f.clone(), &|node: Arc<SemanticExpression>| {
                                if Self::local_id(&node) == Some(shared_id) {
                                    own_clause.clone()
                                } else {
                                    node
                                }
                            })
                        });
                        let assign = Self::semantic_assign(
                            clause_shared.clone(),
                            own_clause.clone(),
                            &clause.evidence,
                        );
                        new_catches.push(CatchClause {
                            body: Box::new(Self::insert_first(&clause.body, assign)),
                            evidence: clause.evidence.clone(),
                            exception: Some(own_clause),
                            catch_type: clause.catch_type.clone(),
                            filter: rewritten_filter,
                        });
                        changed = true;
                        continue;
                    }
                }

                new_catches.push(clause.clone());
            }

            return if changed {
                StructuredStatement::Try {
                    body: body.clone(),
                    handler: handler.clone(),
                    evidence: evidence.clone(),
                    exception: exception.clone(),
                    catch_type: catch_type.clone(),
                    is_finally: *is_finally,
                    catches: Arc::from(new_catches),
                    finally: finally.clone(),
                    is_fault: *is_fault,
                }
            } else {
                mapped
            };
        }

        if *is_finally {
            return mapped;
        }
        let Some(shared) = exception.as_ref() else {
            return mapped;
        };
        let Some(shared_id) = Self::local_id(shared) else {
            return mapped;
        };

        // 子句声明本身也算一次提及。
        let within = StructuredExpressionWalk::count_locals(handler)
            .get(&shared_id)
            .copied()
            .unwrap_or(0)
            + 1;
        if mentions.get(&shared_id).copied().unwrap_or(0) <= within {
            return mapped;
        }

        let mut own = (*fresh("e", evidence)).clone();
        own.ty = shared.ty.clone();
        let own_local: Arc<SemanticExpression> = Arc::new(own);
        let assign = Self::semantic_assign(shared.clone(), own_local.clone(), evidence);
        StructuredStatement::Try {
            body: body.clone(),
            handler: Box::new(Self::insert_first(handler, assign)),
            evidence: evidence.clone(),
            exception: Some(own_local),
            catch_type: catch_type.clone(),
            is_finally: *is_finally,
            catches: catches.clone(),
            finally: finally.clone(),
            is_fault: *is_fault,
        }
    }

    fn is_caught(node: &SemanticExpression) -> bool {
        StructuredCxxPersonality::is_caught_exception(node)
            || StructuredCxxPersonality::is_begin_catch(node)
            || StructuredCxxPersonality::is_caught_wrapper(node)
    }

    /// 内层先绑，handler 里还剩下的（包括夹在内层 try 体里的）就是这一层的异常。
    fn bind_in_handlers(statement: &StructuredStatement, fresh: FreshLocal) -> StructuredStatement {
        if let StructuredStatement::Block {
            statements,
            evidence,
        } = statement
        {
            return StructuredStatement::Block {
                statements: Arc::from(
                    statements
                        .iter()
                        .map(|item| Self::bind_in_handlers(item, fresh))
                        .collect::<Vec<_>>(),
                ),
                evidence: evidence.clone(),
            };
        }

        let mapped =
            StructuredRewrite::map_children(statement, JumpScope::root(None), &|child, _| {
                Self::bind_in_handlers(child, fresh)
            });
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
        } = &mapped
        else {
            return mapped;
        };

        if !catches.is_empty() {
            let mut changed = false;
            let mut new_catches: Vec<CatchClause> = Vec::with_capacity(catches.len());
            for clause in catches.iter() {
                let filter_has_caught = clause.filter.as_ref().is_some_and(|f| {
                    CoreWalk::evaluated(Some(f))
                        .iter()
                        .any(|node| Self::is_caught(node))
                });
                if !filter_has_caught
                    && !StructuredExpressionWalk::evaluated(&clause.body)
                        .iter()
                        .any(|node| Self::is_caught(node))
                {
                    new_catches.push(clause.clone());
                    continue;
                }

                let clause_local: Arc<SemanticExpression> = clause
                    .exception
                    .clone()
                    .unwrap_or_else(|| fresh("e", &clause.evidence));
                let rewritten_filter = clause.filter.as_ref().map(|flt| {
                    CoreExpressionMap::map_evaluated(flt.clone(), &|node: Arc<
                        SemanticExpression,
                    >| {
                        if Self::is_caught(&node) {
                            clause_local.clone()
                        } else {
                            node
                        }
                    })
                });
                let rewritten_body = StructuredExpressionMap::map_evaluated_block(
                    &clause.body,
                    &|node: Arc<SemanticExpression>| {
                        if Self::is_caught(&node) {
                            clause_local.clone()
                        } else {
                            node
                        }
                    },
                );
                new_catches.push(CatchClause {
                    body: Box::new(rewritten_body),
                    evidence: clause.evidence.clone(),
                    exception: Some(clause_local),
                    catch_type: clause.catch_type.clone(),
                    filter: rewritten_filter,
                });
                changed = true;
            }

            return if changed {
                StructuredStatement::Try {
                    body: body.clone(),
                    handler: handler.clone(),
                    evidence: evidence.clone(),
                    exception: exception.clone(),
                    catch_type: catch_type.clone(),
                    is_finally: *is_finally,
                    catches: Arc::from(new_catches),
                    finally: finally.clone(),
                    is_fault: *is_fault,
                }
            } else {
                mapped
            };
        }

        if *is_finally
            || !StructuredExpressionWalk::evaluated(handler)
                .iter()
                .any(|node| Self::is_caught(node))
        {
            return mapped;
        }

        let local: Arc<SemanticExpression> =
            exception.clone().unwrap_or_else(|| fresh("e", evidence));
        let rewritten_handler =
            StructuredExpressionMap::map_evaluated_block(handler, &|node: Arc<
                SemanticExpression,
            >| {
                if Self::is_caught(&node) {
                    local.clone()
                } else {
                    node
                }
            });
        StructuredStatement::Try {
            body: body.clone(),
            handler: Box::new(rewritten_handler),
            evidence: evidence.clone(),
            exception: Some(local),
            catch_type: catch_type.clone(),
            is_finally: *is_finally,
            catches: catches.clone(),
            finally: finally.clone(),
            is_fault: *is_fault,
        }
    }

    fn local_id(expression: &SemanticExpression) -> Option<i32> {
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => None,
        }
    }

    /// `new StructuredStatement.Semantic(new SemanticStatement.Assign(target, value, evidence), evidence)`。
    fn semantic_assign(
        target: Arc<SemanticExpression>,
        value: Arc<SemanticExpression>,
        evidence: &EvidenceSet,
    ) -> StructuredStatement {
        StructuredStatement::Semantic {
            statement: SemanticStatement {
                kind: SemanticStatementKind::Assign { target, value },
                evidence: evidence.clone(),
            },
            evidence: evidence.clone(),
        }
    }

    /// `block with { Statements = block.Statements.Insert(0, statement) }`（块恒为 Block，非块原样）。
    fn insert_first(
        block: &StructuredStatement,
        statement: StructuredStatement,
    ) -> StructuredStatement {
        let StructuredStatement::Block {
            statements,
            evidence,
        } = block
        else {
            return block.clone();
        };
        let mut items: Vec<StructuredStatement> = Vec::with_capacity(statements.len() + 1);
        items.push(statement);
        items.extend(statements.iter().cloned());
        StructuredStatement::Block {
            statements: Arc::from(items),
            evidence: evidence.clone(),
        }
    }
}

/// 按文档顺序走，把 handler 外的读接到前面最近一个能走出来的 handler 上。
/// `fresh` 为空时只记下哪些 try（按完成顺序编号）被读到。
///
/// NOTE(port): C# `Outside` 以字段 `_next`/`_last`/`_lastLocal` 加 `HashSet` 引用态走树，
/// 而 `StructuredRewrite.MapChildren` 的映射是 `Fn`（不可变捕获）——故状态改走
/// `Cell`/`RefCell` 内在可变性，`targets` 由调用方以 `RefCell<HashSet>` 共享，语义不变。
struct Outside<'a> {
    targets: &'a RefCell<HashSet<i32>>,
    fresh: Option<FreshLocal<'a>>,
    next: Cell<i32>,
    last: Cell<i32>,
    last_local: RefCell<Option<Arc<SemanticExpression>>>,
}

impl Outside<'_> {
    fn visit(&self, statement: &StructuredStatement) -> StructuredStatement {
        if let StructuredStatement::Block {
            statements,
            evidence,
        } = statement
        {
            let mut items: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
            for item in statements.iter() {
                items.push(self.visit(item));
            }

            return StructuredStatement::Block {
                statements: Arc::from(items),
                evidence: evidence.clone(),
            };
        }

        if let StructuredStatement::Try {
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
        {
            let rewritten_body = self.visit(body);
            if !catches.is_empty() {
                let mut new_catches: Vec<CatchClause> = Vec::with_capacity(catches.len());
                for clause in catches.iter() {
                    let clause_body = self.visit(&clause.body);
                    let mut updated_clause = CatchClause {
                        body: Box::new(clause_body.clone()),
                        evidence: clause.evidence.clone(),
                        exception: clause.exception.clone(),
                        catch_type: clause.catch_type.clone(),
                        filter: clause.filter.clone(),
                    };
                    if !Self::exits(&clause_body) {
                        self.last.set(self.next.get());
                        self.next.set(self.next.get() + 1);
                        *self.last_local.borrow_mut() = None;
                        if self.fresh.is_some() && self.targets.borrow().contains(&self.last.get())
                        {
                            let fresh = self.fresh.expect("刚判非空");
                            let inner: Arc<SemanticExpression> = clause
                                .exception
                                .clone()
                                .unwrap_or_else(|| fresh("e", &clause.evidence));
                            let caught_local: Arc<SemanticExpression> =
                                fresh("caught", &clause.evidence);
                            *self.last_local.borrow_mut() = Some(caught_local.clone());
                            let assign = StructuredCaughtBindingPass::semantic_assign(
                                caught_local,
                                inner.clone(),
                                &clause.evidence,
                            );
                            updated_clause = CatchClause {
                                body: Box::new(StructuredCaughtBindingPass::insert_first(
                                    &clause_body,
                                    assign,
                                )),
                                evidence: clause.evidence.clone(),
                                exception: Some(inner),
                                catch_type: clause.catch_type.clone(),
                                filter: clause.filter.clone(),
                            };
                        }
                    }

                    new_catches.push(updated_clause);
                }

                let rewritten_fin = finally.as_ref().map(|f| Box::new(self.visit(f)));
                return StructuredStatement::Try {
                    body: Box::new(rewritten_body),
                    handler: handler.clone(),
                    evidence: evidence.clone(),
                    exception: exception.clone(),
                    catch_type: catch_type.clone(),
                    is_finally: *is_finally,
                    catches: Arc::from(new_catches),
                    finally: rewritten_fin,
                    is_fault: *is_fault,
                };
            }

            let rewritten_handler = self.visit(handler);
            let rewritten_fin = finally.as_ref().map(|f| Box::new(self.visit(f)));
            let mut rewritten = StructuredStatement::Try {
                body: Box::new(rewritten_body),
                handler: Box::new(rewritten_handler.clone()),
                evidence: evidence.clone(),
                exception: exception.clone(),
                catch_type: catch_type.clone(),
                is_finally: *is_finally,
                catches: catches.clone(),
                finally: rewritten_fin,
                is_fault: *is_fault,
            };
            if *is_finally || Self::exits(&rewritten_handler) {
                return rewritten;
            }

            self.last.set(self.next.get());
            self.next.set(self.next.get() + 1);
            *self.last_local.borrow_mut() = None;
            if self.fresh.is_some() && self.targets.borrow().contains(&self.last.get()) {
                let fresh = self.fresh.expect("刚判非空");
                let inner: Arc<SemanticExpression> =
                    exception.clone().unwrap_or_else(|| fresh("e", evidence));
                let caught_local: Arc<SemanticExpression> = fresh("caught", evidence);
                *self.last_local.borrow_mut() = Some(caught_local.clone());
                let assign = StructuredCaughtBindingPass::semantic_assign(
                    caught_local,
                    inner.clone(),
                    evidence,
                );
                let existing_body = match &rewritten {
                    StructuredStatement::Try { body, .. } => body.clone(),
                    _ => unreachable!("刚构造的恒为 Try"),
                };
                let existing_finally = match &rewritten {
                    StructuredStatement::Try { finally, .. } => finally.clone(),
                    _ => unreachable!("刚构造的恒为 Try"),
                };
                rewritten = StructuredStatement::Try {
                    body: existing_body,
                    handler: Box::new(StructuredCaughtBindingPass::insert_first(
                        &rewritten_handler,
                        assign,
                    )),
                    evidence: evidence.clone(),
                    exception: Some(inner),
                    catch_type: catch_type.clone(),
                    is_finally: *is_finally,
                    catches: catches.clone(),
                    finally: existing_finally,
                    is_fault: *is_fault,
                };
            }

            return rewritten;
        }

        let mapped =
            StructuredRewrite::map_children(statement, JumpScope::root(None), &|child, _| {
                self.visit(child)
            });
        match &mapped {
            StructuredStatement::Semantic {
                statement: semantic,
                ..
            } => {
                let uses = CoreWalk::evaluated_statement(semantic)
                    .iter()
                    .any(|node| StructuredCaughtBindingPass::is_caught(node));
                self.bound(&mapped, uses)
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } if CoreWalk::evaluated(Some(condition))
                .iter()
                .any(|node| StructuredCaughtBindingPass::is_caught(node)) =>
            {
                self.note();
                match &*self.last_local.borrow() {
                    Some(test) => {
                        let test = test.clone();
                        StructuredStatement::If {
                            condition: CoreExpressionMap::map_evaluated(
                                condition.clone(),
                                &|node: Arc<SemanticExpression>| {
                                    if StructuredCaughtBindingPass::is_caught(&node) {
                                        test.clone()
                                    } else {
                                        node
                                    }
                                },
                            ),
                            then: then.clone(),
                            otherwise: otherwise.clone(),
                            evidence: evidence.clone(),
                        }
                    }
                    None => mapped,
                }
            }
            _ => mapped,
        }
    }

    fn bound(&self, plain: &StructuredStatement, uses: bool) -> StructuredStatement {
        if !uses {
            return plain.clone();
        }

        self.note();
        match &*self.last_local.borrow() {
            Some(local) => {
                let local = local.clone();
                let StructuredStatement::Semantic {
                    statement: semantic,
                    evidence,
                } = plain
                else {
                    return plain.clone();
                };
                StructuredStatement::Semantic {
                    statement: CoreExpressionMap::map_statement_evaluated(
                        semantic,
                        &|node: Arc<SemanticExpression>| {
                            if StructuredCaughtBindingPass::is_caught(&node) {
                                local.clone()
                            } else {
                                node
                            }
                        },
                    ),
                    evidence: evidence.clone(),
                }
            }
            None => plain.clone(),
        }
    }

    fn note(&self) {
        if self.last.get() >= 0 && self.fresh.is_none() {
            self.targets.borrow_mut().insert(self.last.get());
        }
    }

    fn exits(handler: &StructuredStatement) -> bool {
        let StructuredStatement::Block { statements, .. } = handler else {
            return false;
        };
        matches!(
            statements.last(),
            Some(StructuredStatement::Semantic { statement, .. })
                if matches!(
                    statement.kind,
                    SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. }
                )
        )
    }
}
