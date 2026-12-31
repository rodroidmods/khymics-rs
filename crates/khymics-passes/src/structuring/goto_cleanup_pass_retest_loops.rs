//! Port of `Khymics.Decompiler/Structuring/GotoCleanupPass.RetestLoops.cs`
//! (507 lines): `L: if (c) { W; goto L; }` 收成 `while (c) { W }`（或证伪后收成
//! 单趟 `if (c) { W }`）。

use std::cell::RefCell;
use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticStatement, SemanticStatementKind, TypeConstraint,
};

use super::goto_cleanup_pass::GotoCleanupPass;
use super::structured_ast::{CatchClause, StructuredStatement};
use super::structured_blocks::StructuredBlocks;
use super::structured_continuation::StructuredContinuation;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_liveness::StructuredLiveness;
use super::structured_statement_factory::StructuredStatementFactory;

impl GotoCleanupPass {
    /// `L: if (c) { W; goto L; }`：跳回标签会重新求值 `c`，这是 `while (c) { W }`。
    /// 以前把它当「做完再测一次假出口」直接删掉回边，退回显式控制流的方法里计数循环就成了只跑一次的
    /// `if`（机器码里 `cbnz` 回边还在）。
    ///
    /// - W 能证明把 `c` 置假：`c` 只读一个局部，W 顶层最后一次给它存常量、之后不再提它，
    ///   W 里也没有能绕过这次存储的落点。再测必走假臂，回边可删，收成 `if (c) { W }`。
    /// - 否则收成 `while (c) { W }`。W 里其余跳回 L 的 goto 改成 `continue`（内层循环、finally 里的除外）；
    ///   L 还剩别的 goto 时标签留在 while 前，那些 goto 仍然先测 `c`。
    ///   跳到紧跟在守卫 if 后面那个标签 X 的 goto 就是出循环，改成 `break`（内层循环 / switch、finally 里的除外）；
    ///   留成 goto 的话，后面的 pass 把它换成以 break / continue 收尾的代码时会绑到这个新 while 上。
    /// - W 里有会被新 while 吃掉的 break/continue，或者有从 W 外面跳进来的标签时，保持 goto 原样。
    ///
    /// 判据只看语句结构与常量，跟 Unity / metadata 版本无关。
    pub(crate) fn recover_retest_loops(block: &StructuredStatement) -> StructuredStatement {
        let mut gotos: IndexMap<Arc<str>, i32> = IndexMap::new();
        Self::count_gotos(block, &mut gotos);
        let captured = StructuredLiveness::collect_captured(block);
        Self::recover_retest_loops_with(block, &mut gotos, &captured)
    }

    fn recover_retest_loops_with(
        block: &StructuredStatement,
        gotos: &mut IndexMap<Arc<str>, i32>,
        captured: &HashSet<i32>,
    ) -> StructuredStatement {
        let mut rewritten: Vec<StructuredStatement> =
            Vec::with_capacity(Self::block_statements(block).len());
        for statement in Self::block_statements(block).iter() {
            rewritten.push(Self::recover_retest_nested(statement, gotos, captured));
        }

        let flattened = StructuredBlocks::flatten(&StructuredStatementFactory::block(rewritten));
        let nested: Vec<StructuredStatement> = Self::block_statements(&flattened).to_vec();
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(nested.len());
        let mut index = 0usize;
        while index < nested.len() {
            if let StructuredStatement::Label { name, .. } = &nested[index] {
                let name = name.clone();
                let next = StructuredContinuation::next_visible(&nested, index as i32) as usize;
                let after = if next < nested.len() {
                    StructuredContinuation::next_visible(&nested, next as i32) as usize
                } else {
                    nested.len()
                };
                let follow = if after < nested.len()
                    && let StructuredStatement::Label {
                        name: exit_name, ..
                    } = &nested[after]
                {
                    Some(exit_name.clone())
                } else {
                    None
                };
                if next < nested.len()
                    && matches!(
                        &nested[next],
                        StructuredStatement::If {
                            otherwise: None,
                            ..
                        }
                    )
                    && let Some(loop_statement) = Self::try_rewrite_retest(
                        &name,
                        &nested[next],
                        follow.as_deref(),
                        gotos,
                        captured,
                    )
                {
                    // 标签再没人跳就不留：落在 skip 区间里的死标签会挡住后面的 skip-goto 反转。
                    if gotos.get(&*name).copied().unwrap_or(0) > 0 {
                        output.push(nested[index].clone());
                    }

                    for copy in (index + 1)..next {
                        output.push(nested[copy].clone());
                    }

                    output.push(loop_statement);
                    index = next;
                    index += 1;
                    continue;
                }
            }

            output.push(nested[index].clone());
            index += 1;
        }

        StructuredStatementFactory::block(output)
    }

    fn recover_retest_nested(
        statement: &StructuredStatement,
        gotos: &mut IndexMap<Arc<str>, i32>,
        captured: &HashSet<i32>,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => {
                Self::recover_retest_loops_with(statement, gotos, captured)
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::recover_retest_loops_with(then, gotos, captured)),
                otherwise: otherwise.as_ref().map(|otherwise| {
                    Box::new(Self::recover_retest_loops_with(otherwise, gotos, captured))
                }),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::recover_retest_loops_with(body, gotos, captured)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::recover_retest_loops_with(body, gotos, captured)),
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
                body: Box::new(Self::recover_retest_loops_with(body, gotos, captured)),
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
                body: Box::new(Self::recover_retest_loops_with(body, gotos, captured)),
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
                body: Box::new(Self::recover_retest_loops_with(body, gotos, captured)),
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
                                body: Box::new(Self::recover_retest_loops_with(
                                    body, gotos, captured,
                                )),
                                evidence: case_evidence.clone(),
                                includes_default: *includes_default,
                            }
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(Self::recover_retest_loops_with(default, gotos, captured)),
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
                body: Box::new(Self::recover_retest_loops_with(body, gotos, captured)),
                handler: Box::new(Self::recover_retest_loops_with(handler, gotos, captured)),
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
                                body: Box::new(Self::recover_retest_loops_with(
                                    &clause.body,
                                    gotos,
                                    captured,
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
                    Box::new(Self::recover_retest_loops_with(
                        finally_block,
                        gotos,
                        captured,
                    ))
                }),
                is_fault: *is_fault,
            },
            _ => statement.clone(),
        }
    }

    fn try_rewrite_retest(
        label: &str,
        guard: &StructuredStatement,
        follow: Option<&str>,
        gotos: &mut IndexMap<Arc<str>, i32>,
        captured: &HashSet<i32>,
    ) -> Option<StructuredStatement> {
        let StructuredStatement::If {
            condition,
            then,
            evidence: guard_evidence,
            ..
        } = guard
        else {
            return None;
        };
        let flattened = StructuredBlocks::flatten(then);
        let then_statements = Self::block_statements(&flattened);
        let last =
            StructuredContinuation::previous_visible(then_statements, then_statements.len() as i32);
        if last < 0 {
            return None;
        }
        let back_evidence = match &then_statements[last as usize] {
            StructuredStatement::Goto {
                target_label,
                evidence,
            } if &**target_label == label => evidence.clone(),
            _ => return None,
        };

        // goto 之后的语句（合成 noreturn 之类）走不到，跟回边一起去掉。
        let mut work =
            StructuredStatementFactory::block(then_statements[..last as usize].iter().cloned());
        if Self::retest_is_provably_false(condition, Self::block_statements(&work), captured) {
            *gotos.entry(Arc::from(label)).or_insert(0) -= 1;
            return Some(StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(work),
                otherwise: None,
                evidence: guard_evidence.clone(),
            });
        }

        if Self::block_statements(&work)
            .iter()
            .any(|item| Self::escapes_enclosing_loop(item, false, false))
            || Self::has_foreign_entry(&work, gotos)
        {
            return None;
        }

        // 体里其余跳回 L 的 goto 就是 continue：L 紧挨着 while，跳过去也是先测 c。
        // 落在内层循环（continue 会改跳内层）或 finally（不能 continue）里的留着 goto。
        let mut converted: i32 = 0;
        work = Self::continue_back_gotos_block(&work, label, &mut converted, false);
        *gotos.entry(Arc::from(label)).or_insert(0) -= 1 + converted;
        if let Some(follow) = follow
            && follow != label
        {
            let mut exits: i32 = 0;
            work = Self::break_follow_gotos_block(&work, follow, &mut exits);
            *gotos.entry(Arc::from(follow)).or_insert(0) -= exits;
        }

        Some(StructuredStatement::While {
            condition: condition.clone(),
            body: Box::new(work),
            evidence: guard_evidence.union(&back_evidence),
        })
    }

    fn continue_back_gotos_block(
        block: &StructuredStatement,
        label: &str,
        converted: &mut i32,
        nested: bool,
    ) -> StructuredStatement {
        let mut output: Vec<StructuredStatement> =
            Vec::with_capacity(Self::block_statements(block).len());
        for statement in Self::block_statements(block).iter() {
            output.push(Self::continue_back_gotos(
                statement, label, converted, nested,
            ));
        }

        // C# `block with { Statements = … }`：保留原块证据（不经 Factory 重算并集）。
        StructuredStatement::Block {
            statements: Arc::from(output),
            evidence: block.evidence().clone(),
        }
    }

    fn continue_back_gotos(
        statement: &StructuredStatement,
        label: &str,
        converted: &mut i32,
        nested: bool,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Goto {
                target_label,
                evidence,
            } if &**target_label == label && !nested => {
                *converted += 1;
                StructuredStatement::Continue {
                    evidence: evidence.clone(),
                }
            }
            StructuredStatement::Block { .. } => {
                Self::continue_back_gotos_block(statement, label, converted, nested)
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::continue_back_gotos(then, label, converted, nested)),
                otherwise: otherwise.as_ref().map(|otherwise| {
                    Box::new(Self::continue_back_gotos(
                        otherwise, label, converted, nested,
                    ))
                }),
                evidence: evidence.clone(),
            },
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => {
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
                            body: Box::new(Self::continue_back_gotos(
                                body, label, converted, nested,
                            )),
                            evidence: case_evidence.clone(),
                            includes_default: *includes_default,
                        }
                    })
                    .collect();
                StructuredStatement::Switch {
                    selector: selector.clone(),
                    cases: Arc::from(mapped_cases),
                    default: Box::new(Self::continue_back_gotos(default, label, converted, nested)),
                    evidence: evidence.clone(),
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
                body: Box::new(Self::continue_back_gotos(body, label, converted, nested)),
                evidence: evidence.clone(),
                is_lock: *is_lock,
            },
            StructuredStatement::Try {
                body,
                handler,
                is_finally,
                ..
            } => Self::rebuild_try_body_handler(
                statement,
                Self::continue_back_gotos(body, label, converted, nested),
                Self::continue_back_gotos(handler, label, converted, nested || *is_finally),
            ),
            // 内层循环 / dispatcher 里的 goto 不碰。
            _ => statement.clone(),
        }
    }

    /// `goto X`，X 紧跟在新 while 后面：就是 `break`。只改 break 仍绑这个 while 的位置——
    /// 内层循环 / switch / dispatcher 会接住 break，finally 里不能 break，那些 goto 留着。
    fn break_follow_gotos_block(
        block: &StructuredStatement,
        follow: &str,
        converted: &mut i32,
    ) -> StructuredStatement {
        let mut output: Vec<StructuredStatement> =
            Vec::with_capacity(Self::block_statements(block).len());
        for statement in Self::block_statements(block).iter() {
            output.push(Self::break_follow_gotos(statement, follow, converted));
        }

        // C# `block with { Statements = … }`：保留原块证据（不经 Factory 重算并集）。
        StructuredStatement::Block {
            statements: Arc::from(output),
            evidence: block.evidence().clone(),
        }
    }

    fn break_follow_gotos(
        statement: &StructuredStatement,
        follow: &str,
        converted: &mut i32,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Goto {
                target_label,
                evidence,
            } if &**target_label == follow => {
                *converted += 1;
                StructuredStatement::Break {
                    evidence: evidence.clone(),
                }
            }
            StructuredStatement::Block { .. } => {
                Self::break_follow_gotos_block(statement, follow, converted)
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::break_follow_gotos(then, follow, converted)),
                otherwise: otherwise.as_ref().map(|otherwise| {
                    Box::new(Self::break_follow_gotos(otherwise, follow, converted))
                }),
                evidence: evidence.clone(),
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
                body: Box::new(Self::break_follow_gotos(body, follow, converted)),
                evidence: evidence.clone(),
                is_lock: *is_lock,
            },
            StructuredStatement::Try {
                body,
                handler,
                is_finally,
                ..
            } => Self::rebuild_try_body_handler(
                statement,
                Self::break_follow_gotos(body, follow, converted),
                if *is_finally {
                    (**handler).clone()
                } else {
                    Self::break_follow_gotos(handler, follow, converted)
                },
            ),
            _ => statement.clone(),
        }
    }

    /// 包进新循环之后会改变目标的 break / continue：不在 W 自己的循环里（break 还算上 switch）。
    /// dispatcher 的发射形状里自带循环，保守地一律当逃逸。
    fn escapes_enclosing_loop(
        statement: &StructuredStatement,
        break_bound: bool,
        continue_bound: bool,
    ) -> bool {
        match statement {
            StructuredStatement::Break { .. } => !break_bound,
            StructuredStatement::Continue { .. } => !continue_bound,
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. }
            | StructuredStatement::ForEach { body, .. } => {
                Self::escapes_enclosing_loop(body, true, true)
            }
            StructuredStatement::Switch { cases, default, .. } => {
                cases.iter().any(|item| {
                    let StructuredStatement::SwitchCase { body, .. } = item else {
                        return false;
                    };
                    Self::escapes_enclosing_loop(body, true, continue_bound)
                }) || Self::escapes_enclosing_loop(default, true, continue_bound)
            }
            StructuredStatement::Block { statements, .. } => statements
                .iter()
                .any(|item| Self::escapes_enclosing_loop(item, break_bound, continue_bound)),
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::escapes_enclosing_loop(then, break_bound, continue_bound)
                    || otherwise.as_ref().is_some_and(|otherwise| {
                        Self::escapes_enclosing_loop(otherwise, break_bound, continue_bound)
                    })
            }
            StructuredStatement::Using { body, .. } => {
                Self::escapes_enclosing_loop(body, break_bound, continue_bound)
            }
            StructuredStatement::Try { .. } => StructuredBlocks::children(statement)
                .iter()
                .any(|child| Self::escapes_enclosing_loop(child, break_bound, continue_bound)),
            _ => false,
        }
    }

    /// W 里定义的标签有来自 W 外面的 goto：包进 while 之后那条 goto 就跳进了循环体。
    fn has_foreign_entry(work: &StructuredStatement, gotos: &IndexMap<Arc<str>, i32>) -> bool {
        let mut defined: Vec<Arc<str>> = Vec::new();
        Self::collect_defined_labels(work, &mut defined);
        if defined.is_empty() {
            return false;
        }

        let mut inside: IndexMap<Arc<str>, i32> = IndexMap::new();
        Self::count_gotos(work, &mut inside);
        defined.iter().any(|name| {
            inside.get(&**name).copied().unwrap_or(0) != gotos.get(&**name).copied().unwrap_or(0)
        })
    }

    fn collect_defined_labels(statement: &StructuredStatement, labels: &mut Vec<Arc<str>>) {
        if let StructuredStatement::Label { name, .. } = statement {
            labels.push(name.clone());
            return;
        }

        if let StructuredStatement::Block { statements, .. } = statement {
            for child in statements.iter() {
                Self::collect_defined_labels(child, labels);
            }

            return;
        }

        for child in StructuredBlocks::children(statement) {
            Self::collect_defined_labels(&child, labels);
        }
    }

    /// `c` 只读局部 `v`（外加常量与比较 / 取反），W 顶层最后一次给 `v` 存常量 `k`，
    /// 之后的语句不再提 `v`（排除按引用传出去再改），W 里没有标签（没有绕过存储的落点），
    /// 并且 `c[v := k]` 为假。满足时回到标签再测必走假臂。
    fn retest_is_provably_false(
        condition: &Arc<SemanticExpression>,
        work: &[StructuredStatement],
        captured: &HashSet<i32>,
    ) -> bool {
        let Some(sole) = Self::sole_local(condition) else {
            return false;
        };
        let TypeConstraint::Integer { width, .. } = &sole.ty else {
            return false;
        };
        if *width <= 0 {
            return false;
        }
        let SemanticExpressionKind::Local { id: local, .. } = &sole.kind else {
            return false;
        };
        let local = *local;
        if captured.contains(&local) {
            return false;
        }
        let width = *width;

        let mut labels: Vec<Arc<str>> = Vec::new();
        Self::collect_defined_labels(
            &StructuredStatementFactory::block(work.iter().cloned()),
            &mut labels,
        );
        if !labels.is_empty() {
            return false;
        }

        for index in (0..work.len()).rev() {
            if let StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind:
                            SemanticStatementKind::Assign {
                                target,
                                value: stored,
                            },
                        ..
                    },
                ..
            } = &work[index]
                && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
                && *target_id == local
                && Self::constant_value(stored).is_some_and(|value| Self::fits_width(value, width))
            {
                let value = Self::constant_value(stored).expect("checked above");
                return Self::evaluate_condition(condition, local, value, width) == Some(false);
            }

            if Self::mentions_local(&work[index], local) {
                return false;
            }
        }

        false
    }

    /// 条件里出现的唯一局部；混了参数、字段、调用或两个不同局部时为空。
    fn sole_local(condition: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        let mut local: Option<Arc<SemanticExpression>> = None;
        for node in SemanticExpressionWalk::all(Some(condition)).iter() {
            match &node.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    if let Some(seen) = &local
                        && let SemanticExpressionKind::Local { id: seen_id, .. } = &seen.kind
                        && seen_id != id
                    {
                        return None;
                    }

                    local = Some(node.clone());
                }
                SemanticExpressionKind::Constant { .. } => {}
                SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "!" => {}
                SemanticExpressionKind::Binary { operator, .. }
                    if matches!(
                        operator.as_ref(),
                        "==" | "!=" | "<" | "<=" | ">" | ">=" | "&&" | "||"
                    ) => {}
                _ => return None,
            }
        }

        local
    }

    fn mentions_local(statement: &StructuredStatement, local: i32) -> bool {
        // `StructuredExpressionMap::map` 的 map 是 `Fn`（不能捕获 &mut），用 RefCell 装结果镜像 C# 闭包副作用。
        let mentioned = RefCell::new(false);
        let none: Option<&fn(&SemanticStatement) -> SemanticStatement> = None;
        StructuredExpressionMap::map(
            statement,
            &|expression: Arc<SemanticExpression>| {
                if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                    && *id == local
                {
                    *mentioned.borrow_mut() = true;
                }
                expression
            },
            none,
        );
        mentioned.into_inner()
    }

    fn constant_value(constant: &SemanticExpression) -> Option<i64> {
        let SemanticExpressionKind::Constant { value, .. } = &constant.kind else {
            return None;
        };
        match value {
            ConstValue::Bool(flag) => Some(if *flag { 1 } else { 0 }),
            ConstValue::Char(character) => Some(*character as i64),
            // sbyte/byte/short/ushort/int/uint/long 走 Convert.ToInt64；
            // ulong > long.MaxValue 时为 None，与 C# 守卫一致。
            ConstValue::I8(_)
            | ConstValue::I16(_)
            | ConstValue::I32(_)
            | ConstValue::I64(_)
            | ConstValue::U8(_)
            | ConstValue::U16(_)
            | ConstValue::U32(_)
            | ConstValue::U64(_) => value.as_i64(),
            _ => None,
        }
    }

    /// 只在 `v := value` 下求条件。参与比较的值都必须落在 `v` 位宽的非负半区：
    /// 那样有无符号、截断与否解释都一致；别的情况返回空（不下结论）。
    fn evaluate_condition(
        expression: &SemanticExpression,
        local: i32,
        value: i64,
        width: i32,
    ) -> Option<bool> {
        match &expression.kind {
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => {
                Self::evaluate_condition(operand, local, value, width).map(|inner| !inner)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "&&" => {
                let left = Self::evaluate_condition(left, local, value, width)?;
                let right = Self::evaluate_condition(right, local, value, width)?;
                Some(left && right)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "||" => {
                let left = Self::evaluate_condition(left, local, value, width)?;
                let right = Self::evaluate_condition(right, local, value, width)?;
                Some(left || right)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                let left = Self::evaluate_operand(left, local, value, width)?;
                let right = Self::evaluate_operand(right, local, value, width)?;
                match operator.as_ref() {
                    "==" => Some(left == right),
                    "!=" => Some(left != right),
                    "<" => Some(left < right),
                    "<=" => Some(left <= right),
                    ">" => Some(left > right),
                    ">=" => Some(left >= right),
                    _ => None,
                }
            }
            _ => Self::evaluate_operand(expression, local, value, width).map(|truth| truth != 0),
        }
    }

    fn evaluate_operand(
        expression: &SemanticExpression,
        local: i32,
        value: i64,
        width: i32,
    ) -> Option<i64> {
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } if *id == local => Some(value),
            SemanticExpressionKind::Constant { .. }
                if Self::constant_value(expression)
                    .is_some_and(|literal| Self::fits_width(literal, width)) =>
            {
                Self::constant_value(expression)
            }
            _ => None,
        }
    }

    fn fits_width(value: i64, width: i32) -> bool {
        if width <= 1 {
            value == 0 || value == 1
        } else {
            value >= 0 && value < (1i64 << (width.min(32) - 1))
        }
    }
}
