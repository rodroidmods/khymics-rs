//! Port of `Khymics.Decompiler/Structuring/StructuredJumpScopes.cs` (299 lines):
//! 一处语句上 break / continue 的归属（JumpScope / FreeJumps）与子块映射
//! （StructuredRewrite.MapBlocks / MapChildren）。

use indexmap::IndexMap;
use std::sync::Arc;

use super::structured_ast::{CatchClause, StructuredStatement};

/// C# `JumpScope` 记录：`break` / `continue` 的归属——最内层可 break 的结构
/// （循环、switch、dispatcher）和最内层循环。
///
/// NOTE(port): C# 归属对象按引用身份比较（`ReferenceEquals`）；Rust 语句是值，
/// 归属标记用语句节点地址（`statement as *const _ as usize`）。只要两次求归属
/// 都从同一棵树（同一批节点引用）出发，比较结果与引用身份一致；克隆出的子树
/// 地址不同，跨克隆比较不成立。`children` 返回子块引用（不克隆），正是为了让
/// 一次遍历内的归属始终指向原树节点。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JumpScope {
    /// 最内层可 break 的结构节点地址（C# `Breakable`）。
    pub breakable: Option<usize>,
    /// 最内层循环节点地址（C# `Loop`）。
    pub loop_: Option<usize>,
}

impl JumpScope {
    /// 以 `marker` 为根：根上的 break / continue 都归它。
    pub fn root(marker: Option<usize>) -> Self {
        Self {
            breakable: marker,
            loop_: marker,
        }
    }

    fn marker_of(statement: &StructuredStatement) -> Option<usize> {
        Some(statement as *const StructuredStatement as usize)
    }

    /// 进入 `statement` 的子块 `child` 之后的归属。
    pub fn enter(&self, statement: &StructuredStatement, child: &StructuredStatement) -> Self {
        let marker = Self::marker_of(statement);
        match statement {
            StructuredStatement::While { .. }
            | StructuredStatement::DoWhile { .. }
            | StructuredStatement::For { .. }
            | StructuredStatement::ForEach { .. } => Self {
                breakable: marker,
                loop_: marker,
            },
            StructuredStatement::Switch { .. } => Self {
                breakable: marker,
                loop_: self.loop_,
            },
            StructuredStatement::Try { .. }
                if effective_finally_ref(statement)
                    .is_some_and(|finally_block| std::ptr::eq(finally_block, child)) =>
            {
                Self {
                    breakable: marker,
                    loop_: marker,
                }
            }
            _ => *self,
        }
    }

    /// 子块连同各自的归属（C# `Children`）。子块按引用给出（镜像
    /// `StructuredBlocks.Children` 的块序，含 Try 的 catches / finally 口径）。
    pub fn children<'a>(
        statement: &'a StructuredStatement,
        scope: JumpScope,
    ) -> Vec<(&'a StructuredStatement, JumpScope)> {
        child_refs(statement)
            .into_iter()
            .map(|child| (child, scope.enter(statement, child)))
            .collect()
    }

    /// 树里每个标签所在处的归属（先出现者胜，C# `TryAdd`）。
    pub fn labels(root: &StructuredStatement, scope: JumpScope) -> IndexMap<Arc<str>, JumpScope> {
        let mut labels: IndexMap<Arc<str>, JumpScope> = IndexMap::new();
        Self::collect_labels(root, scope, &mut labels);
        labels
    }

    /// 树里每处 `goto target` 的归属，按出现顺序。
    pub fn goto_sites(
        root: &StructuredStatement,
        scope: JumpScope,
        target: &str,
    ) -> Vec<JumpScope> {
        let mut sites = Vec::new();
        Self::collect_goto_sites(root, scope, target, &mut sites);
        sites
    }

    fn collect_labels(
        statement: &StructuredStatement,
        scope: JumpScope,
        labels: &mut IndexMap<Arc<str>, JumpScope>,
    ) {
        if let StructuredStatement::Label { name, .. } = statement {
            labels.entry(name.clone()).or_insert(scope);
            return;
        }

        if let StructuredStatement::Block { statements, .. } = statement {
            for item in statements.iter() {
                Self::collect_labels(item, scope, labels);
            }
            return;
        }

        for (child, inner) in Self::children(statement, scope) {
            Self::collect_labels(child, inner, labels);
        }
    }

    fn collect_goto_sites(
        statement: &StructuredStatement,
        scope: JumpScope,
        target: &str,
        sites: &mut Vec<JumpScope>,
    ) {
        if let StructuredStatement::Goto { target_label, .. } = statement {
            if &**target_label == target {
                sites.push(scope);
            }
            return;
        }

        if let StructuredStatement::Block { statements, .. } = statement {
            for item in statements.iter() {
                Self::collect_goto_sites(item, scope, target, sites);
            }
            return;
        }

        for (child, inner) in Self::children(statement, scope) {
            Self::collect_goto_sites(child, inner, target, sites);
        }
    }
}

/// 一段代码里没被它自己的循环 / switch 接住的 `break` / `continue`。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FreeJumps {
    pub break_: bool,
    pub continue_: bool,
}

impl FreeJumps {
    pub fn any(&self) -> bool {
        self.break_ || self.continue_
    }

    /// C# `Of(IEnumerable<StructuredStatement>)`。
    pub fn of_statements<'a>(
        statements: impl IntoIterator<Item = &'a StructuredStatement>,
    ) -> Self {
        let mut free = FreeJumps {
            break_: false,
            continue_: false,
        };
        for statement in statements {
            free = free.union(Self::of(statement));
        }
        free
    }

    pub fn of(statement: &StructuredStatement) -> Self {
        Self::scan(statement, JumpScope::root(None))
    }

    /// 原在 `origin` 处的这段代码搬到 `site` 处，自由跳转仍落到同一个结构。
    /// 没有自由跳转时总成立。
    pub fn same_meaning(&self, origin: JumpScope, site: JumpScope) -> bool {
        (!self.break_ || origin.breakable == site.breakable)
            && (!self.continue_ || origin.loop_ == site.loop_)
    }

    fn union(&self, other: FreeJumps) -> FreeJumps {
        FreeJumps {
            break_: self.break_ || other.break_,
            continue_: self.continue_ || other.continue_,
        }
    }

    // 根的归属是 (null, null)：扫到的跳转只要还归 null 就是自由的。
    fn scan(statement: &StructuredStatement, scope: JumpScope) -> FreeJumps {
        match statement {
            StructuredStatement::Break { .. } => FreeJumps {
                break_: scope.breakable.is_none(),
                continue_: false,
            },
            StructuredStatement::Continue { .. } => FreeJumps {
                break_: false,
                continue_: scope.loop_.is_none(),
            },
            StructuredStatement::Block { statements, .. } => {
                let mut free = FreeJumps {
                    break_: false,
                    continue_: false,
                };
                for item in statements.iter() {
                    free = free.union(Self::scan(item, scope));
                }
                free
            }
            _ => {
                let mut nested = FreeJumps {
                    break_: false,
                    continue_: false,
                };
                for (child, inner) in JumpScope::children(statement, scope) {
                    nested = nested.union(Self::scan(child, inner));
                }
                nested
            }
        }
    }
}

/// C# `StructuredRewrite`（internal static）：按子块映射重写语句。
pub struct StructuredRewrite;

impl StructuredRewrite {
    /// 规范子块映射：把语句的各个直接子块（含 `Try.Catches` 全部子句与
    /// `Try.Finally`、`Using`、`ForEach`）交给 `map`；全部子块按引用未变化时
    /// 原样返回 `statement`。
    ///
    /// NOTE(port): 「按引用未变化」在 Rust 值语义下以结构相等（`PartialEq`）判。
    pub fn map_blocks<F>(statement: &StructuredStatement, map: &F) -> StructuredStatement
    where
        F: Fn(&StructuredStatement) -> StructuredStatement,
    {
        match statement {
            StructuredStatement::Block { .. } => map(statement),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => {
                let then_mapped = map(then);
                let alt_mapped = otherwise.as_ref().map(|otherwise| map(otherwise));
                let alt_unchanged = match (&alt_mapped, otherwise) {
                    (Some(mapped), Some(original)) => *mapped == **original,
                    (None, None) => true,
                    _ => false,
                };
                if then_mapped == **then && alt_unchanged {
                    statement.clone()
                } else {
                    StructuredStatement::If {
                        condition: condition.clone(),
                        then: Box::new(then_mapped),
                        otherwise: alt_mapped.map(Box::new),
                        evidence: evidence.clone(),
                    }
                }
            }
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => {
                let mapped = map(body);
                if mapped == **body {
                    statement.clone()
                } else {
                    StructuredStatement::While {
                        condition: condition.clone(),
                        body: Box::new(mapped),
                        evidence: evidence.clone(),
                    }
                }
            }
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => {
                let mapped = map(body);
                if mapped == **body {
                    statement.clone()
                } else {
                    StructuredStatement::DoWhile {
                        body: Box::new(mapped),
                        condition: condition.clone(),
                        evidence: evidence.clone(),
                    }
                }
            }
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                evidence,
                extra_initializers,
                extra_iterators,
            } => {
                let mapped = map(body);
                if mapped == **body {
                    statement.clone()
                } else {
                    StructuredStatement::For {
                        initializer: initializer.clone(),
                        condition: condition.clone(),
                        iterator: iterator.clone(),
                        body: Box::new(mapped),
                        evidence: evidence.clone(),
                        extra_initializers: extra_initializers.clone(),
                        extra_iterators: extra_iterators.clone(),
                    }
                }
            }
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => {
                let mapped = map(body);
                if mapped == **body {
                    statement.clone()
                } else {
                    StructuredStatement::ForEach {
                        item: item.clone(),
                        collection: collection.clone(),
                        body: Box::new(mapped),
                        evidence: evidence.clone(),
                        typed_item: *typed_item,
                    }
                }
            }
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                evidence,
                is_lock,
            } => {
                let mapped = map(body);
                if mapped == **body {
                    statement.clone()
                } else {
                    StructuredStatement::Using {
                        resource: resource.clone(),
                        initializer: initializer.clone(),
                        body: Box::new(mapped),
                        evidence: evidence.clone(),
                        is_lock: *is_lock,
                    }
                }
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => {
                let mut changed = false;
                let mut mapped_cases: Vec<StructuredStatement> = Vec::with_capacity(cases.len());
                for item in cases.iter() {
                    let StructuredStatement::SwitchCase {
                        matches,
                        body,
                        evidence: case_evidence,
                        includes_default,
                    } = item
                    else {
                        mapped_cases.push(item.clone());
                        continue;
                    };
                    let mapped_body = map(body);
                    changed |= mapped_body != **body;
                    mapped_cases.push(if mapped_body == **body {
                        item.clone()
                    } else {
                        StructuredStatement::SwitchCase {
                            matches: matches.clone(),
                            body: Box::new(mapped_body),
                            evidence: case_evidence.clone(),
                            includes_default: *includes_default,
                        }
                    });
                }

                let mapped_default = map(default);
                changed |= mapped_default != **default;
                if changed {
                    StructuredStatement::Switch {
                        selector: selector.clone(),
                        cases: Arc::from(mapped_cases),
                        default: Box::new(mapped_default),
                        evidence: evidence.clone(),
                    }
                } else {
                    statement.clone()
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
                let mapped_body = map(body);
                let mapped_handler = map(handler);
                let mut changed = mapped_body != **body || mapped_handler != **handler;
                let mapped_catches = if catches.is_empty() {
                    catches.clone()
                } else {
                    let mut clauses: Vec<CatchClause> = Vec::with_capacity(catches.len());
                    for clause in catches.iter() {
                        let mapped_clause_body = map(&clause.body);
                        changed |= mapped_clause_body != *clause.body;
                        clauses.push(if mapped_clause_body == *clause.body {
                            clause.clone()
                        } else {
                            CatchClause {
                                body: Box::new(mapped_clause_body),
                                evidence: clause.evidence.clone(),
                                exception: clause.exception.clone(),
                                catch_type: clause.catch_type.clone(),
                                filter: clause.filter.clone(),
                            }
                        });
                    }
                    Arc::from(clauses)
                };

                let mapped_finally = finally.as_ref().map(|finally_block| map(finally_block));
                let finally_changed = match (&mapped_finally, finally) {
                    (Some(mapped), Some(original)) => *mapped != **original,
                    (None, None) => false,
                    _ => true,
                };
                changed |= finally_changed;
                if changed {
                    StructuredStatement::Try {
                        body: Box::new(mapped_body),
                        handler: Box::new(mapped_handler),
                        evidence: evidence.clone(),
                        exception: exception.clone(),
                        catch_type: catch_type.clone(),
                        is_finally: *is_finally,
                        catches: mapped_catches,
                        finally: mapped_finally.map(Box::new),
                        is_fault: *is_fault,
                    }
                } else {
                    statement.clone()
                }
            }
            _ => statement.clone(),
        }
    }

    /// 把语句的各个子块换成 `map`（子块，子块处的归属）的结果；没有子块的语句原样返回。
    pub fn map_children<F>(
        statement: &StructuredStatement,
        scope: JumpScope,
        map: &F,
    ) -> StructuredStatement
    where
        F: Fn(&StructuredStatement, JumpScope) -> StructuredStatement,
    {
        match statement {
            StructuredStatement::Block { .. } => map(statement, scope),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(map(then, scope.enter(statement, then))),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(map(otherwise, scope.enter(statement, otherwise)))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(map(body, scope.enter(statement, body))),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(map(body, scope.enter(statement, body))),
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
                body: Box::new(map(body, scope.enter(statement, body))),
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
                body: Box::new(map(body, scope.enter(statement, body))),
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
                body: Box::new(map(body, scope.enter(statement, body))),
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
                        .map(|item| {
                            let StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence: case_evidence,
                                includes_default,
                            } = item
                            else {
                                return item.clone();
                            };
                            StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(map(body, scope.enter(statement, body))),
                                evidence: case_evidence.clone(),
                                includes_default: *includes_default,
                            }
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(map(default, scope.enter(statement, default))),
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
                body: Box::new(map(body, scope.enter(statement, body))),
                handler: Box::new(map(handler, scope.enter(statement, handler))),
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
                                body: Box::new(map(
                                    &clause.body,
                                    scope.enter(statement, &clause.body),
                                )),
                                evidence: clause.evidence.clone(),
                                exception: clause.exception.clone(),
                                catch_type: clause.catch_type.clone(),
                                filter: clause.filter.clone(),
                            })
                            .collect::<Vec<_>>(),
                    )
                },
                finally: finally.as_ref().map(|finally_block| {
                    Box::new(map(finally_block, scope.enter(statement, finally_block)))
                }),
                is_fault: *is_fault,
            },
            _ => statement.clone(),
        }
    }
}

/// C# `Try.EffectiveFinally` 的引用面：显式 `Finally` 优先；旧口径下 `IsFinally` 时即 `Handler`。
fn effective_finally_ref(statement: &StructuredStatement) -> Option<&StructuredStatement> {
    let StructuredStatement::Try {
        handler,
        is_finally,
        finally,
        ..
    } = statement
    else {
        return None;
    };
    if let Some(finally_block) = finally {
        Some(finally_block.as_ref())
    } else if *is_finally {
        Some(handler.as_ref())
    } else {
        None
    }
}

/// `StructuredBlocks.Children` 的引用版（C# 子块按引用枚举的镜像；克隆版在
/// `structured_blocks.rs`）：块本身、if 两臂、循环 / using 体、switch 各臂与
/// default、try 体与处理块（含 catches / finally 口径），按出现顺序。
fn child_refs(statement: &StructuredStatement) -> Vec<&StructuredStatement> {
    match statement {
        StructuredStatement::Block { .. } => vec![statement],
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            let mut children = vec![then.as_ref()];
            if let Some(otherwise) = otherwise {
                children.push(otherwise.as_ref());
            }
            children
        }
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::For { body, .. }
        | StructuredStatement::ForEach { body, .. }
        | StructuredStatement::Using { body, .. } => vec![body.as_ref()],
        StructuredStatement::Switch { cases, default, .. } => {
            let mut children: Vec<&StructuredStatement> = cases
                .iter()
                .filter_map(|case| {
                    let StructuredStatement::SwitchCase { body, .. } = case else {
                        return None;
                    };
                    Some(body.as_ref())
                })
                .collect();
            children.push(default.as_ref());
            children
        }
        StructuredStatement::Try {
            body,
            handler,
            catches,
            finally,
            ..
        } => {
            let mut blocks = vec![body.as_ref()];
            if !catches.is_empty() {
                for clause in catches.iter() {
                    blocks.push(clause.body.as_ref());
                }
                if let Some(finally_block) = effective_finally_ref(statement) {
                    blocks.push(finally_block);
                }
                return blocks;
            }
            blocks.push(handler.as_ref());
            if let Some(finally_block) = finally
                && !std::ptr::eq(finally_block.as_ref(), handler.as_ref())
            {
                blocks.push(finally_block.as_ref());
            }
            blocks
        }
        _ => Vec::new(),
    }
}
