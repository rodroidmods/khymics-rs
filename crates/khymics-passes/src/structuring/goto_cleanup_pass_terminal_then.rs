//! Port of `Khymics.Decompiler/Structuring/GotoCleanupPass.TerminalThen.cs`
//! (284 lines): `if (c) { S } T; L:` 且 S 尾部 `goto L` 时收成
//! `if (c) { S' } else { T }`（`RestPush`）。

use std::cell::Cell;
use std::collections::HashSet;
use std::sync::Arc;

use super::goto_cleanup_pass::GotoCleanupPass;
use super::goto_cleanup_pass_duplication_budget::StructuredDuplicationBudget;
use super::structured_ast::StructuredStatement;
use super::structured_blocks::StructuredBlocks;
use super::structured_continuation::StructuredContinuation;
use super::structured_statement_factory::StructuredStatementFactory;

impl GotoCleanupPass {
    /// `if (c) { S } T; L:`，S 的尾位置上有 `goto L`：c 为假时执行 T 再到 L；S 里跳 L 的那几条路
    /// 跳过 T；S 能落到底的那几条路先 T 再 L。等价写法是 `if (c) { S' } else { T }`：S' 里尾位置的
    /// `goto L` 改成正常落出（块尾删掉，switch 分支尾改 `break`），S 原本落到底的出口后面补一份 T。
    /// 支配树结构化常把 switch 放进 then、把另一臂接在 if 后面，每个 case 都 goto 汇合点。
    /// T 要抄进 S 的落底出口，只在 T 小、抄的份数少时做。
    pub(crate) fn terminal_then_skip(
        guard: &StructuredStatement,
        statements: &[StructuredStatement],
        index: usize,
        following_labels: Option<&HashSet<Arc<str>>>,
        budget: Option<&StructuredDuplicationBudget>,
    ) -> Option<(StructuredStatement, usize)> {
        let StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } = guard
        else {
            return None;
        };
        if otherwise.is_some() {
            return None;
        }

        let mut labels: HashSet<Arc<str>> = HashSet::new();
        Self::collect_tail_gotos(then, &mut labels);
        let mut ordered_labels: Vec<Arc<str>> = labels.into_iter().collect();
        // Order(StringComparer.Ordinal)：按字符串序。
        ordered_labels.sort();
        for label in ordered_labels.iter() {
            // SkipRange 在本块剩下没有语句时给空：L 若正好是外层紧接着的标签，跳过的就是空段。
            let rest = Self::skip_range(statements, index, label, following_labels).or_else(|| {
                if index + 1 >= statements.len()
                    && following_labels.is_some_and(|following| following.contains(&**label))
                {
                    Some(Vec::new())
                } else {
                    None
                }
            });
            let Some(rest) = rest else {
                continue;
            };
            if rest
                .iter()
                .any(|item| matches!(item, StructuredStatement::Label { .. }))
                || rest.iter().any(Self::contains_jump_out)
            {
                continue;
            }

            let push = RestPush::new(label.clone(), rest.clone());
            let then_rewritten = push.rewrite(then, true);
            if !push.converted() {
                continue;
            }

            let rest_size: i32 = rest.iter().map(Self::count_statements).sum();
            let growth = push.copies() * rest_size;
            if growth > rest_size.max(8) || budget.is_some_and(|budget| !budget.try_spend(growth)) {
                continue;
            }

            return Some((
                StructuredStatement::If {
                    condition: condition.clone(),
                    then: Box::new(then_rewritten),
                    otherwise: if rest.is_empty() {
                        None
                    } else {
                        Some(Box::new(StructuredStatementFactory::block(
                            rest.iter().cloned(),
                        )))
                    },
                    evidence: evidence.clone(),
                },
                rest.len(),
            ));
        }

        None
    }

    /// T 里有指向外围循环 / switch 的 `break`：抄进 switch 分支后它改指那个 switch，不收。
    /// （`continue` 不受 switch 影响；T 自己的循环、switch 里的 break 归它们自己。）
    fn contains_jump_out(statement: &StructuredStatement) -> bool {
        match statement {
            StructuredStatement::Break { .. } => true,
            StructuredStatement::Block { statements, .. } => {
                statements.iter().any(Self::contains_jump_out)
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::contains_jump_out(then)
                    || otherwise
                        .as_ref()
                        .is_some_and(|otherwise| Self::contains_jump_out(otherwise))
            }
            StructuredStatement::Using { body, .. } => Self::contains_jump_out(body),
            StructuredStatement::Try { .. } => StructuredBlocks::children(statement)
                .iter()
                .any(Self::contains_jump_out),
            _ => false,
        }
    }

    /// 尾位置（块尾、if 两臂尾、switch 分支尾）上的 goto 目标。
    fn collect_tail_gotos(statement: &StructuredStatement, labels: &mut HashSet<Arc<str>>) {
        match statement {
            StructuredStatement::Goto { target_label, .. } => {
                labels.insert(target_label.clone());
            }
            StructuredStatement::Block { .. } if Self::last_visible(statement).is_some() => {
                // 克隆取最后可见语句（标签集纯收集，值等价即可）。
                let last = Self::last_visible(statement)
                    .expect("checked above")
                    .clone();
                Self::collect_tail_gotos(&last, labels);
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::collect_tail_gotos(then, labels);
                if let Some(otherwise) = otherwise {
                    Self::collect_tail_gotos(otherwise, labels);
                }
            }
            StructuredStatement::Switch { cases, default, .. } => {
                for item in cases.iter() {
                    if let StructuredStatement::SwitchCase { body, .. } = item {
                        Self::collect_tail_gotos(body, labels);
                    }
                }

                Self::collect_tail_gotos(default, labels);
            }
            _ => {}
        }
    }

    fn last_visible(block: &StructuredStatement) -> Option<&StructuredStatement> {
        let at = Self::last_visible_index(block);
        if at >= 0 {
            Some(&Self::block_statements(block)[at as usize])
        } else {
            None
        }
    }

    fn last_visible_index(block: &StructuredStatement) -> i32 {
        let statements = Self::block_statements(block);
        for index in (0..statements.len()).rev() {
            if !StructuredContinuation::is_invisible(&statements[index]) {
                return index as i32;
            }
        }

        -1
    }
}

/// 把 S 改写成 S'：尾位置上的 `goto L` 正常落出；S 原本正常落出（接着执行 T）的地方补上 T。
/// 只走尾位置（块尾、if 两臂、switch 各分支）；循环、try 等别的语句在尾位置且能落到底时，后面补 T。
/// C# `RestPush` 以实例字段记 `Converted`/`Copies`，Rust 以 `Cell` 承接 `&self` 计数。
struct RestPush {
    label: Arc<str>,
    rest: Vec<StructuredStatement>,
    converted: Cell<bool>,
    copies: Cell<i32>,
}

impl RestPush {
    fn new(label: Arc<str>, rest: Vec<StructuredStatement>) -> Self {
        Self {
            label,
            rest,
            converted: Cell::new(false),
            copies: Cell::new(0),
        }
    }

    fn converted(&self) -> bool {
        self.converted.get()
    }

    fn copies(&self) -> i32 {
        self.copies.get()
    }

    /// <paramref name="completes">这个位置正常落出之后是否到达 S 的末尾（于是接着执行 T）。</paramref>
    fn rewrite(&self, statement: &StructuredStatement, completes: bool) -> StructuredStatement {
        match statement {
            StructuredStatement::Goto { target_label, .. } if &**target_label == &*self.label => {
                self.converted.set(true);
                StructuredStatementFactory::block(Vec::<StructuredStatement>::new())
            }
            StructuredStatement::Block { .. } => {
                let at = GotoCleanupPass::last_visible_index(statement);
                if at < 0 {
                    return if completes {
                        self.with_rest(statement)
                    } else {
                        statement.clone()
                    };
                }

                let mut items = GotoCleanupPass::block_statements(statement).to_vec();
                let rewritten = self.rewrite(&items[at as usize].clone(), completes);
                items[at as usize] = rewritten;
                StructuredStatementFactory::block(items)
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(self.rewrite(then, completes)),
                otherwise: match otherwise {
                    Some(otherwise) => Some(Box::new(self.rewrite(otherwise, completes))),
                    None => {
                        if completes && !self.rest.is_empty() {
                            Some(Box::new(self.copy_rest()))
                        } else {
                            None
                        }
                    }
                },
                evidence: evidence.clone(),
            },
            StructuredStatement::Switch { cases, default, .. } => {
                // 若任何 case 分支的 break 位于 try/using 内部，不能把 rest 搬入 try/using 内部（改变清理顺序与异常捕获）。
                if !self.rest.is_empty()
                    && (cases.iter().any(|item| {
                        let StructuredStatement::SwitchCase { body, .. } = item else {
                            return false;
                        };
                        Self::has_break_inside_try_or_using(body, false)
                    }) || Self::has_break_inside_try_or_using(default, false))
                {
                    return statement.clone();
                }

                let StructuredStatement::Switch {
                    selector,
                    cases,
                    default,
                    evidence,
                } = statement
                else {
                    unreachable!("matched Switch above")
                };
                let mapped_cases: Vec<StructuredStatement> = cases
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
                            body: Box::new(self.case_body(body)),
                            evidence: case_evidence.clone(),
                            includes_default: *includes_default,
                        }
                    })
                    .collect();
                // 没有 default：一个 case 都不中时 switch 落到底，那条路也要先执行 T。
                let fallback = if GotoCleanupPass::block_statements(default).is_empty() {
                    if !self.rest.is_empty() {
                        let mut items =
                            GotoCleanupPass::block_statements(&self.copy_rest()).to_vec();
                        items.push(StructuredStatement::Break {
                            evidence: evidence.clone(),
                        });
                        StructuredStatementFactory::block(items)
                    } else {
                        (**default).clone()
                    }
                } else {
                    self.case_body(default)
                };
                StructuredStatement::Switch {
                    selector: selector.clone(),
                    cases: Arc::from(mapped_cases),
                    default: Box::new(fallback),
                    evidence: evidence.clone(),
                }
            }
            _ => {
                if completes && StructuredContinuation::can_complete_normally(statement) {
                    let mut items = vec![statement.clone()];
                    items.extend(
                        GotoCleanupPass::block_statements(&self.copy_rest())
                            .iter()
                            .cloned(),
                    );
                    StructuredStatementFactory::block(items)
                } else {
                    statement.clone()
                }
            }
        }
    }

    /// switch 分支：先在跳出这个 switch 的每个原有 `break` 之前补 T（break 之后就是 S 的末尾），
    /// 再把尾位置上的 `goto L` 改成 `break`（跳过 T，直接到 L）；改完还能落到底的补 T 和 `break`。
    fn case_body(&self, body: &StructuredStatement) -> StructuredStatement {
        let rewritten = self.case_tail(&self.before_breaks(body));
        if StructuredContinuation::can_complete_normally(&rewritten) {
            let mut items = GotoCleanupPass::block_statements(&rewritten).to_vec();
            if !self.rest.is_empty() {
                items.extend(
                    GotoCleanupPass::block_statements(&self.copy_rest())
                        .iter()
                        .cloned(),
                );
            }
            items.push(StructuredStatement::Break {
                evidence: body.evidence().clone(),
            });
            StructuredStatementFactory::block(items)
        } else {
            rewritten
        }
    }

    fn case_tail(&self, statement: &StructuredStatement) -> StructuredStatement {
        match statement {
            StructuredStatement::Goto {
                target_label,
                evidence,
            } if &**target_label == &*self.label => {
                self.converted.set(true);
                StructuredStatement::Break {
                    evidence: evidence.clone(),
                }
            }
            StructuredStatement::Block { .. } => {
                let at = GotoCleanupPass::last_visible_index(statement);
                if at < 0 {
                    return statement.clone();
                }

                let mut items = GotoCleanupPass::block_statements(statement).to_vec();
                let rewritten = self.case_tail(&items[at as usize].clone());
                items[at as usize] = rewritten;
                StructuredStatementFactory::block(items)
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(self.case_tail(then)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(self.case_tail(otherwise))),
                evidence: evidence.clone(),
            },
            _ => statement.clone(),
        }
    }

    fn has_break_inside_try_or_using(
        statement: &StructuredStatement,
        in_try_or_using: bool,
    ) -> bool {
        match statement {
            StructuredStatement::Break { .. } => in_try_or_using,
            StructuredStatement::Block { statements, .. } => statements
                .iter()
                .any(|item| Self::has_break_inside_try_or_using(item, in_try_or_using)),
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::has_break_inside_try_or_using(then, in_try_or_using)
                    || otherwise.as_ref().is_some_and(|otherwise| {
                        Self::has_break_inside_try_or_using(otherwise, in_try_or_using)
                    })
            }
            StructuredStatement::Using { body, .. } => {
                Self::has_break_inside_try_or_using(body, true)
            }
            StructuredStatement::Try { .. } => StructuredBlocks::children(statement)
                .iter()
                .any(|child| Self::has_break_inside_try_or_using(child, true)),
            _ => false,
        }
    }

    /// 跳出外围 switch 的 break 之前补 T（嵌套循环 / switch 里的 break 归它们自己）。
    fn before_breaks(&self, block: &StructuredStatement) -> StructuredStatement {
        StructuredStatementFactory::block(
            GotoCleanupPass::block_statements(block)
                .iter()
                .map(|statement| self.before_break(statement)),
        )
    }

    fn before_break(&self, statement: &StructuredStatement) -> StructuredStatement {
        match statement {
            StructuredStatement::Break { .. } if !self.rest.is_empty() => {
                let mut items = GotoCleanupPass::block_statements(&self.copy_rest()).to_vec();
                items.push(statement.clone());
                StructuredStatementFactory::block(items)
            }
            StructuredStatement::Block { .. } => self.before_breaks(statement),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(self.before_breaks(then)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(self.before_breaks(otherwise))),
                evidence: evidence.clone(),
            },
            StructuredStatement::Try { body, handler, .. } => {
                GotoCleanupPass::rebuild_try_body_handler(
                    statement,
                    self.before_breaks(body),
                    self.before_breaks(handler),
                )
            }
            _ => statement.clone(),
        }
    }

    fn with_rest(&self, block: &StructuredStatement) -> StructuredStatement {
        if self.rest.is_empty() {
            block.clone()
        } else {
            let mut items = GotoCleanupPass::block_statements(block).to_vec();
            items.extend(
                GotoCleanupPass::block_statements(&self.copy_rest())
                    .iter()
                    .cloned(),
            );
            StructuredStatementFactory::block(items)
        }
    }

    fn copy_rest(&self) -> StructuredStatement {
        if !self.rest.is_empty() {
            self.copies.set(self.copies.get() + 1);
        }

        StructuredStatementFactory::block(self.rest.iter().cloned())
    }
}
