//! Port of `Khymics.Decompiler/Structuring/StructuredExitHeadLoopPass.cs` (585 lines):
//! 循环头上的出口写回循环条件。查找循环 `for (int i = 0; i < arr.Length; i++) { …; if (bad) return false; } return true;`
//! 经尾巴复制之后成了 `int i = 0; while (true) { if (i >= arr.Length) { return true; } …; if (bad) break; i++; } return false;`
//! （StaticShadowMapCache.IsValid）：正常走完的出口被复制进了循环头，break 落到循环后面那段收尾。
//!
//! `while (true) { if (c) { A } S } T`：A 不会落出（以 return / throw 收尾，或以本循环的 break 收尾——那条路去的就是 T；
//! VoodooSauceCore.InstantiateChildClass 的 `if (!e.MoveNext()) { if (e == null) break; e.Dispose(); break; }` 是 foreach 正常走完时
//! 那份 finally 被放进了循环头）、不含本循环的 continue；S 与 A 里本循环的 break
//! （不算内层循环、switch 里的）一共只有一处，或者 T 很短；T 是块里循环之后的全部语句、以 return / throw 收尾、没有标签。
//! 写成 `while (!c) { S（break 换成 T） } A（break 换成 T）`：每圈先测 c 两边一样（S 里的 continue 也回到测 c），c 成立时执行 A，
//! break 时执行 T（A 里的 break 本来就是离开循环去 T，TaskCenterManager.AnyTasksReady 的 `if (type_id > 1) { num2 = 0; break; }`）。
//! 两边都没有 break 时循环只从 A 离开，不需要 T。
//! 循环里有标签 / goto 不动。之后的 for 识别会把 `i = 0; while (i < n) { …; i++; }` 收成 for。

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::SemanticExpressionWalk as CoreExpressionWalk;
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};

use super::structured_ast::StructuredStatement;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_labels::StructuredLabels;
use super::structured_local_numbering::StructuredLocalNumbering;
use super::structured_local_writes::StructuredLocalWrites;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// 收尾要「抄」时（break 不止一处，或收尾不全是同块后面的语句），收尾最多这么多句——连嵌套在里面的语句一起数：
/// 抄两句 return 是把出口写清楚，抄一整段带循环的 if-else（LocalizationManager.HasLanguage 循环后面的退路）就是把方法写了两遍。
const COPIED_TAIL: i32 = 2;

/// C# `StructuredExitHeadLoopPass : IStructuredResugaringPass`。
pub struct StructuredExitHeadLoopPass {
    /// 正在改写的方法里每个局部出现的次数（`SinkPastHeadGuard` 用来判「循环外没人提到它」）。
    pub(crate) occurrences: Option<IndexMap<i32, i32>>,
}

impl Default for StructuredExitHeadLoopPass {
    fn default() -> Self {
        Self { occurrences: None }
    }
}

impl StructuredExitHeadLoopPass {
    pub fn new() -> Self {
        Self::default()
    }
}

impl IStructuredResugaringPass for StructuredExitHeadLoopPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        // 方法体落出就是 return。
        let run = StructuredExitHeadLoopPass {
            occurrences: Some(StructuredExpressionWalk::count_locals(&body)),
        };
        let mut numbering = StructuredLocalNumbering::new(&body);
        let continuation = vec![StructuredStatement::Semantic {
            statement: SemanticStatement {
                kind: SemanticStatementKind::Return { value: None },
                evidence: body.evidence().clone(),
            },
            evidence: body.evidence().clone(),
        }];
        let rewritten = run.block(&body, Some(&continuation));
        Box::new(run.found_flags(&rewritten, &mut numbering))
    }
}

impl StructuredExitHeadLoopPass {
    /// 搜索循环的尾巴太长、抄不了（`SearchLoopWithExitHead` 放弃的那些）：源码就是一个旗标。
    /// `while (true) { if (c) { 找到的臂（含 continue） } else { 没找到的臂 } 尾 }` 写成
    /// `found = false; while (c) { 找到的臂; found = true; break; } if (!found) { 没找到的臂 } 尾`。两臂里不能有本循环的 break（那些路不走尾）。
    fn found_flags(
        &self,
        block: &StructuredStatement,
        numbering: &mut StructuredLocalNumbering,
    ) -> StructuredStatement {
        let mut statements: Vec<StructuredStatement> = Vec::new();
        for original in statements_of(block).iter() {
            let statement = self.found_flags_in(original, numbering);
            if let Some(replacement) = self.try_found_flag_loop(&statement, numbering) {
                statements.extend(replacement);
                continue;
            }

            statements.push(statement);
        }

        with_statements(block, statements)
    }

    /// `FoundFlags` 里对单句循环的匹配与改写（抽出以便先判条件、后分配局部编号，
    /// 与 C# `&&` 短路顺序一致：`numbering.Allocate` 在其余条件全真时才调用）。
    fn try_found_flag_loop(
        &self,
        statement: &StructuredStatement,
        numbering: &mut StructuredLocalNumbering,
    ) -> Option<Vec<StructuredStatement>> {
        let StructuredStatement::While {
            condition,
            body,
            evidence: loop_evidence,
        } = statement
        else {
            return None;
        };
        if !is_true_constant(condition) {
            return None;
        }

        let body_statements = statements_of(body);
        let fork = body_statements.first()?;
        let StructuredStatement::If {
            condition: fork_condition,
            then: fork_then,
            otherwise: Some(fork_else),
            ..
        } = fork
        else {
            return None;
        };
        let tail = &body_statements[1..];
        if tail.is_empty() {
            return None;
        }

        let last_is_exit = matches!(tail.last(), Some(StructuredStatement::Break { .. }))
            || matches!(
                tail.last(),
                Some(StructuredStatement::Semantic {
                    statement: SemanticStatement {
                        kind: SemanticStatementKind::Return { .. }
                            | SemanticStatementKind::Throw { .. },
                        ..
                    },
                    ..
                })
            );
        if !last_is_exit
            || (Self::continues_of_loop(fork_then) > 0) == (Self::continues_of_loop(fork_else) > 0)
            || Self::jumps(fork, false, true) != 0
            || tail.iter().any(|item| Self::continues_of_loop(item) > 0)
            || tail[..tail.len() - 1]
                .iter()
                .map(|item| Self::jumps(item, false, true))
                .sum::<i32>()
                != 0
            || StructuredLabels::contains_jump_or_label(body)
        {
            return None;
        }

        let first_local = StructuredExpressionWalk::all(body)
            .iter()
            .find_map(|node| match &node.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            })
            .unwrap_or(0);
        let id = numbering.allocate(first_local)?;

        let (exit, stay, test) = if Self::continues_of_loop(fork_then) > 0 {
            (fork_else.clone(), fork_then.clone(), fork_condition.clone())
        } else {
            (
                fork_then.clone(),
                fork_else.clone(),
                StructuredStatementFactory::negate(fork_condition),
            )
        };
        let evidence = loop_evidence.clone();
        let flag: Arc<SemanticExpression> = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Local {
                id,
                preferred_name: Some(Arc::from("found")),
                ssa_identity: 0,
            },
            ty: TypeConstraint::Integer {
                width: 1,
                signedness: Signedness::Unsigned,
                evidence: evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
            evidence: evidence.clone(),
        });
        let set = |value: bool| StructuredStatement::Semantic {
            statement: SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: flag.clone(),
                    value: Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::Bool(value),
                            written_to_register: false,
                        },
                        ty: flag.ty.clone(),
                        evidence: evidence.clone(),
                    }),
                },
                evidence: evidence.clone(),
            },
            evidence: evidence.clone(),
        };

        let mut output = vec![set(false)];
        let mut stay_body: Vec<StructuredStatement> = statements_of(&stay).to_vec();
        if Self::reaches_end(&stay) {
            stay_body.push(set(true));
            stay_body.push(StructuredStatement::Break {
                evidence: evidence.clone(),
            });
        }
        output.push(StructuredStatement::While {
            condition: test,
            body: Box::new(block_with(stay_body, stay.evidence())),
            evidence: evidence.clone(),
        });
        output.push(StructuredStatement::If {
            condition: StructuredStatementFactory::negate(&flag),
            then: exit,
            otherwise: None,
            evidence: evidence.clone(),
        });
        if matches!(tail.last(), Some(StructuredStatement::Break { .. })) {
            output.extend(tail[..tail.len() - 1].iter().cloned());
        } else {
            output.extend(tail.iter().cloned());
        }
        Some(output)
    }

    fn found_flags_in(
        &self,
        statement: &StructuredStatement,
        numbering: &mut StructuredLocalNumbering,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => self.found_flags(statement, numbering),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(self.found_flags(then, numbering)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(self.found_flags(otherwise, numbering))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
                ..
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(self.found_flags(body, numbering)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(self.found_flags(body, numbering)),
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
                body: Box::new(self.found_flags(body, numbering)),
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
                body: Box::new(self.found_flags(body, numbering)),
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
                body: Box::new(self.found_flags(body, numbering)),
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
                        .map(|item| match item {
                            StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence,
                                includes_default,
                            } => StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(self.found_flags(body, numbering)),
                                evidence: evidence.clone(),
                                includes_default: *includes_default,
                            },
                            other => other.clone(),
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(self.found_flags(default, numbering)),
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
                body: Box::new(self.found_flags(body, numbering)),
                handler: Box::new(self.found_flags(handler, numbering)),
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

    /// 搜索循环：`while (true) { if (c) { 接着找或找到 } else { 没找到 } 尾; break; }`——foreach 里找到就处理、找不到走另一臂（AddPackBuyTimes 的
    /// `foreach (x in list) if (x.id == id) { x.Num++; Save(); return; } list.Add(…); Save();`，clang 把两臂的尾巴并了）。
    /// 只有一臂有本循环的 continue，那一臂是留在循环里的；另一臂是头上的出口。写成 `if (出口条件) { 出口臂; 尾; break; } 留下的臂; 尾; break;`，
    /// 下面就是普通的头上出口。尾要抄一份，太长不动（落不到尾的臂不用抄）。
    fn search_loop_with_exit_head(
        &self,
        loop_stmt: &StructuredStatement,
    ) -> Option<StructuredStatement> {
        let StructuredStatement::While {
            condition,
            body,
            evidence,
        } = loop_stmt
        else {
            return None;
        };
        if !is_true_constant(condition) {
            return None;
        }

        let body_statements = statements_of(body);
        if body_statements.len() < 2 {
            return None;
        }

        let fork = &body_statements[0];
        let StructuredStatement::If {
            condition: fork_condition,
            then: fork_then,
            otherwise: Some(fork_else),
            evidence: fork_evidence,
        } = fork
        else {
            return None;
        };
        let last = body_statements.last().expect("checked above");
        if !matches!(last, StructuredStatement::Break { .. }) {
            return None;
        }

        let tail = &body_statements[1..body_statements.len() - 1];
        let then_continues = Self::continues_of_loop(fork_then) > 0;
        let else_continues = Self::continues_of_loop(fork_else) > 0;
        if then_continues == else_continues
            || tail
                .iter()
                .any(|statement| Self::continues_of_loop(statement) > 0)
        {
            return None;
        }

        let (exit, stay, test) = if then_continues {
            (
                fork_else.clone(),
                fork_then.clone(),
                StructuredStatementFactory::negate(fork_condition),
            )
        } else {
            (fork_then.clone(), fork_else.clone(), fork_condition.clone())
        };
        if Self::reaches_end(&exit)
            && Self::reaches_end(&stay)
            && tail.iter().map(Self::size).sum::<i32>() > COPIED_TAIL
        {
            return None;
        }

        let mut guard_body: Vec<StructuredStatement> = statements_of(&exit).to_vec();
        if Self::reaches_end(&exit) {
            guard_body.extend(tail.iter().cloned());
            guard_body.push(last.clone());
        }
        let guard = StructuredStatement::If {
            condition: test,
            then: Box::new(block_with(guard_body, exit.evidence())),
            otherwise: None,
            evidence: fork_evidence.clone(),
        };
        let mut new_statements = vec![guard];
        new_statements.extend(statements_of(&stay).iter().cloned());
        if Self::reaches_end(&stay) {
            new_statements.extend(tail.iter().cloned());
            new_statements.push(last.clone());
        }
        Some(StructuredStatement::While {
            condition: condition.clone(),
            body: Box::new(with_statements(body, new_statements)),
            evidence: evidence.clone(),
        })
    }

    /// 块走得到末尾之后：末句（if / else 两臂都）是 return / throw / break / continue / goto 就走不到。
    fn reaches_end(block: &StructuredStatement) -> bool {
        let statements = statements_of(block);
        if statements.is_empty() {
            return true;
        }

        match &statements[statements.len() - 1] {
            StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind:
                            SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. },
                        ..
                    },
                ..
            }
            | StructuredStatement::Break { .. }
            | StructuredStatement::Continue { .. }
            | StructuredStatement::Goto { .. } => false,
            StructuredStatement::Block { .. } => {
                Self::reaches_end(&statements[statements.len() - 1])
            }
            StructuredStatement::If {
                then,
                otherwise: Some(otherwise),
                ..
            } => Self::reaches_end(then) || Self::reaches_end(otherwise),
            _ => true,
        }
    }

    /// 体末是本循环唯一的 break、前面有 continue 的 `while (true)`：break 之前那几句（不含本循环的 continue）只在离开循环时执行一次，
    /// 是两个出口共用的收尾被放进了循环（查找循环：`while (true) { if (i < n) { if (!m) { i++; continue; } 找到; } 收尾; break; }`，
    /// colordots HeartsUI.InitializeFailPanel）。挪到循环后面：`while (true) { …; break; } 收尾`，break 只这一处，执行顺序不变。
    ///
    /// 收尾里还可以有顶层的 `if (c) break;`（g3 MenuProgressRewards.RefreshMenu：`收尾1; if (i < n) break; 收尾2; break;`）：同样只在离开时走，
    /// 挪出去之后写成 `收尾1; if (!c) { 收尾2 }`。本循环别的 break 只许是这些。
    fn tail_before_only_break(
        &self,
        loop_stmt: &StructuredStatement,
    ) -> Option<(StructuredStatement, Vec<StructuredStatement>)> {
        let StructuredStatement::While {
            condition,
            body,
            evidence: loop_evidence,
            ..
        } = loop_stmt
        else {
            return None;
        };
        if !is_true_constant(condition) {
            return None;
        }

        let body_statements = statements_of(body);
        if body_statements.is_empty()
            || !matches!(
                body_statements.last(),
                Some(StructuredStatement::Break { .. })
            )
            || Self::continues_of_loop(body) == 0
            || StructuredLabels::contains_jump_or_label(body)
        {
            return None;
        }

        let items = &body_statements[..body_statements.len() - 1];
        let mut start = items.len();
        while start > 0
            && Self::continues_of_loop(&items[start - 1]) == 0
            && !Self::has_goto(&items[start - 1])
        {
            start -= 1;
        }

        let tail = &items[start..];
        let guarded = tail
            .iter()
            .filter(|item| Self::is_break_guard(item))
            .count() as i32;
        // 收尾以 `if (c) break;` 结尾时两条路都离开，写出去就只剩求值 c：不改（c 里的调用不能丢）。
        if start == items.len()
            || start == 0
            || Self::is_break_guard(&tail[tail.len() - 1])
            || Self::jumps(body, false, true) != 1 + guarded
            || tail
                .iter()
                .any(|item| !Self::is_break_guard(item) && Self::jumps(item, false, true) > 0)
        {
            return None;
        }

        let mut kept_statements: Vec<StructuredStatement> = items[..start].to_vec();
        kept_statements.push(StructuredStatement::Break {
            evidence: loop_evidence.clone(),
        });
        let kept = block_with(kept_statements, body.evidence());
        Some((
            StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(kept),
                evidence: loop_evidence.clone(),
            },
            Self::guarded_tail(tail),
        ))
    }

    /// 给局部赋值、不含跳转的一句。
    fn is_local_definition(statement: &StructuredStatement) -> bool {
        matches!(
            statement,
            StructuredStatement::Semantic {
                statement: SemanticStatement { kind: SemanticStatementKind::Assign { target, .. }, .. },
                ..
            } if matches!(target.kind, SemanticExpressionKind::Local { .. })
        )
    }

    fn is_break_guard(statement: &StructuredStatement) -> bool {
        matches!(
            statement,
            StructuredStatement::If {
                otherwise: None,
                then,
                ..
            } if matches!(
                &**then,
                StructuredStatement::Block { statements, .. }
                if statements.len() == 1 && matches!(statements[0], StructuredStatement::Break { .. })
            )
        )
    }

    /// 挪出循环的收尾里 `if (c) break; 其余` 写成 `if (!c) { 其余 }`。
    fn guarded_tail(tail: &[StructuredStatement]) -> Vec<StructuredStatement> {
        let Some(at) = tail.iter().position(Self::is_break_guard) else {
            return tail.to_vec();
        };

        let StructuredStatement::If {
            condition,
            evidence: guard_evidence,
            ..
        } = &tail[at]
        else {
            return tail.to_vec();
        };
        let rest = Self::guarded_tail(&tail[at + 1..]);
        let mut output: Vec<StructuredStatement> = tail[..at].to_vec();
        output.push(StructuredStatement::If {
            condition: StructuredStatementFactory::negate(condition),
            then: Box::new(block_with(rest, guard_evidence)),
            otherwise: None,
            evidence: guard_evidence.clone(),
        });
        output
    }

    /// 体是 `if (c) { S; continue; } R; break;`（跳过这一项接着找，否则处理完离开）：对调成 `if (!c) { R; break; } S;`——
    /// 体落到底就是下一圈，与 continue 相同；步进 S 落到体尾，for 识别才认得出（查找循环 `for (…; i < n; i++) if (m) { …; break; }`）。
    fn skip_last(&self, body: &StructuredStatement) -> StructuredStatement {
        // 测试前可以有几句每圈都先算的局部定义（`index = i; item = arr[i];`）：留在前面，两种写法每圈都先算它们。
        let statements = statements_of(body);
        let mut lead = 0;
        while lead < statements.len() && Self::is_local_definition(&statements[lead]) {
            lead += 1;
        }

        match Self::swapped(&statements[lead..]) {
            Some(swapped) => {
                let mut output: Vec<StructuredStatement> = statements[..lead].to_vec();
                output.extend(swapped);
                with_statements(body, output)
            }
            None => body.clone(),
        }
    }

    fn swapped(statements: &[StructuredStatement]) -> Option<Vec<StructuredStatement>> {
        if statements.is_empty() {
            return None;
        }

        // if / else 两臂一臂接着找（以 continue 收尾）、一臂落到体末的 break：`if (m) { 找到 } else { i++; continue; } break;` 同上。
        if statements.len() == 2
            && let StructuredStatement::If {
                condition: fork_condition,
                then: fork_then,
                otherwise: Some(fork_else),
                evidence: fork_evidence,
            } = &statements[0]
            && matches!(statements[1], StructuredStatement::Break { .. })
            && Self::jumps(&statements[0], false, true) == 0
        {
            let ends_with_continue = |block: &StructuredStatement| {
                matches!(
                    statements_of(block).last(),
                    Some(StructuredStatement::Continue { .. })
                )
            };
            let chosen = if ends_with_continue(fork_else) && Self::reaches_end(fork_then) {
                Some((fork_else, fork_then, fork_condition.clone()))
            } else if ends_with_continue(fork_then) && Self::reaches_end(fork_else) {
                Some((
                    fork_then,
                    fork_else,
                    StructuredStatementFactory::negate(fork_condition),
                ))
            } else {
                None
            };
            if let Some((skip_arm, found_arm, found_test)) = chosen {
                let skip_statements = statements_of(skip_arm);
                let mut found_body: Vec<StructuredStatement> = statements_of(found_arm).to_vec();
                found_body.push(statements[1].clone());
                let mut output = vec![StructuredStatement::If {
                    condition: found_test,
                    then: Box::new(block_with(found_body, found_arm.evidence())),
                    otherwise: None,
                    evidence: fork_evidence.clone(),
                }];
                output.extend(skip_statements[..skip_statements.len() - 1].iter().cloned());
                return Some(output);
            }
        }

        // [If { Else: null, Then.Statements: [..skip, Continue] } test, ..rest, Break last]
        if statements.len() < 2 {
            return None;
        }

        let StructuredStatement::If {
            condition: test_condition,
            then: test_then,
            otherwise: None,
            evidence: test_evidence,
        } = &statements[0]
        else {
            return None;
        };
        if !matches!(statements.last(), Some(StructuredStatement::Break { .. })) {
            return None;
        }

        let then_statements = statements_of(test_then);
        if then_statements.is_empty()
            || !matches!(
                then_statements.last(),
                Some(StructuredStatement::Continue { .. })
            )
        {
            return None;
        }

        let skip = &then_statements[..then_statements.len() - 1];
        let rest = &statements[1..statements.len() - 1];
        if rest
            .iter()
            .any(|item| Self::continues_of_loop(item) > 0 || Self::jumps(item, false, true) > 0)
        {
            return None;
        }

        let mut new_then: Vec<StructuredStatement> = rest.to_vec();
        new_then.push(statements[statements.len() - 1].clone());
        let mut output = vec![StructuredStatement::If {
            condition: StructuredStatementFactory::negate(test_condition),
            then: Box::new(block_with(new_then, test_then.evidence())),
            otherwise: None,
            evidence: test_evidence.clone(),
        }];
        output.extend(skip.iter().cloned());
        Some(output)
    }

    fn has_goto(statement: &StructuredStatement) -> bool {
        matches!(statement, StructuredStatement::Goto { .. })
            || matches!(statement, StructuredStatement::Block { statements, .. } if statements.iter().any(Self::has_goto))
            || matches!(statement, StructuredStatement::If { then, otherwise, .. } if Self::has_goto(then) || otherwise.as_ref().is_some_and(|b| Self::has_goto(b)))
    }

    /// 本循环的 continue 个数：内层循环的不算，switch 里的算。
    fn continues_of_loop(statement: &StructuredStatement) -> i32 {
        Self::jumps(statement, false, false) - Self::jumps(statement, false, true)
    }

    /// `continuation`：块正常落出之后接着执行的语句（以 return / throw 收尾时才给，否则 null）。
    /// 循环体落出是下一圈，给 null。
    fn block(
        &self,
        block: &StructuredStatement,
        continuation: Option<&[StructuredStatement]>,
    ) -> StructuredStatement {
        let mut statements: Vec<StructuredStatement> = statements_of(block).to_vec();
        let mut index = 0;
        while index < statements.len() {
            let after = Self::continuation(&statements[index + 1..], continuation);
            statements[index] = self.statement(&statements[index], after.as_deref());

            if matches!(statements[index], StructuredStatement::While { .. })
                && let Some(normalized) = self.search_loop_with_exit_head(&statements[index])
            {
                statements[index] = normalized;
            }

            if matches!(statements[index], StructuredStatement::While { .. })
                && let Some(guarded) = self.sink_past_head_guard(&statements[index])
            {
                statements[index] = guarded;
            }

            if matches!(statements[index], StructuredStatement::While { .. })
                && let Some((shortened, sunk)) = self.tail_before_only_break(&statements[index])
            {
                statements[index] = shortened;
                let splice_at = index + 1;
                let _removed: Vec<StructuredStatement> =
                    statements.splice(splice_at..splice_at, sunk).collect();
            }

            // `while (true) { if (c) { A } break; }`：c 不成立就离开，A 落出也离开，A 里的 continue 回到测 c——就是 `while (c) { A; break; }`。
            // 先在作用域内算出改写结果再赋值，避免 `statements[index]` 的不可变借用与赋值冲突。
            let once_rewrite: Option<StructuredStatement> = match &statements[index] {
                StructuredStatement::While {
                    condition,
                    body,
                    evidence: once_evidence,
                } if is_true_constant(condition) => {
                    let body_statements = statements_of(body);
                    if body_statements.len() == 2
                        && matches!(body_statements[1], StructuredStatement::Break { .. })
                        && let StructuredStatement::If {
                            condition: entry_condition,
                            then: entry_then,
                            otherwise: None,
                            ..
                        } = &body_statements[0]
                        && Self::jumps(entry_then, false, true) == 0
                        && Self::continues_of_loop(entry_then) > 0
                        && !StructuredLabels::contains_jump_or_label(body)
                    {
                        let once_body_evidence = body.evidence().clone();
                        let mut inner: Vec<StructuredStatement> =
                            statements_of(entry_then).to_vec();
                        if Self::reaches_end(entry_then) {
                            inner.push(StructuredStatement::Break {
                                evidence: once_evidence.clone(),
                            });
                        }
                        let inner_block = block_with(inner, &once_body_evidence);
                        let skipped = self.skip_last(&inner_block);
                        Some(StructuredStatement::While {
                            condition: entry_condition.clone(),
                            body: Box::new(skipped),
                            evidence: once_evidence.clone(),
                        })
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some(once_rewritten) = once_rewrite {
                statements[index] = once_rewritten;
            }

            // 抽出本轮要用的守卫信息（所有权克隆，避免与 `statements` 的可变借用冲突）。
            let head_guard = match &statements[index] {
                StructuredStatement::While {
                    condition,
                    body,
                    evidence: loop_evidence,
                } if is_true_constant(condition) => {
                    let body_statements = statements_of(body);
                    match body_statements.first() {
                        Some(StructuredStatement::If {
                            condition: guard_condition,
                            then: guard_then,
                            otherwise: None,
                            ..
                        }) => Some((
                            guard_condition.clone(),
                            (**guard_then).clone(),
                            body_statements[1..].to_vec(),
                            body.evidence().clone(),
                            loop_evidence.clone(),
                            (**body).clone(),
                        )),
                        _ => None,
                    }
                }
                _ => None,
            };
            let Some((
                guard_condition,
                guard_then,
                raw_rest,
                loop_body_evidence,
                loop_evidence,
                loop_body,
            )) = head_guard
            else {
                index += 1;
                continue;
            };

            if (Self::falls_through(&guard_then) && !Self::ends_with_break(&guard_then))
                || Self::jumps(&guard_then, false, false) != Self::jumps(&guard_then, false, true)
                || StructuredLabels::contains_jump_or_label(&loop_body)
            {
                index += 1;
                continue;
            }

            // 循环之后接着执行的收尾（同块后面的语句，落出时再接外层续体）。只有同块后面的语句自己收尾、break 只有一处时是「挪」，
            // 否则是「抄」（收尾不能太长）。改写后同块后面的语句在 A 之后不可达，一并去掉。
            let following: Vec<StructuredStatement> = statements[index + 1..].to_vec();
            let tail = after.clone();
            let mut rest = raw_rest;
            if matches!(rest.last(), Some(StructuredStatement::Continue { .. })) {
                rest.pop();
            }

            let rest_block = StructuredStatement::Block {
                statements: Arc::from(rest.clone()),
                evidence: loop_evidence.clone(),
            };
            let breaks =
                Self::jumps(&rest_block, false, true) + Self::jumps(&guard_then, false, true);
            let moved = breaks == 1
                && !following.is_empty()
                && tail.is_some()
                && tail
                    .as_ref()
                    .is_some_and(|tail| tail.len() == following.len());
            let reject = breaks > 0
                && match &tail {
                    None => true,
                    Some(tail) if tail.is_empty() => true,
                    Some(tail) => {
                        let tail_block = block_with(tail.clone(), &loop_evidence);
                        Self::falls_through(&tail_block)
                            || tail.iter().any(StructuredLabels::contains_jump_or_label)
                            || (!moved && tail.iter().map(Self::size).sum::<i32>() > COPIED_TAIL)
                    }
                };
            if reject {
                index += 1;
                continue;
            }

            let exit: Vec<StructuredStatement> = tail.unwrap_or_default();
            let new_body = block_with(
                rest.iter()
                    .map(|statement| Self::replace_breaks(statement, &exit))
                    .collect(),
                &loop_body_evidence,
            );
            let rewritten = StructuredStatement::While {
                condition: StructuredStatementFactory::negate(&guard_condition),
                body: Box::new(new_body),
                evidence: loop_evidence.clone(),
            };
            let guard_then_statements: Vec<StructuredStatement> =
                guard_then_statements(&guard_then)
                    .iter()
                    .map(|statement| Self::replace_breaks(statement, &exit))
                    .collect();
            statements.truncate(index + 1);
            statements[index] = rewritten;
            let splice_at = index + 1;
            let _removed: Vec<StructuredStatement> = statements
                .splice(splice_at..splice_at, guard_then_statements)
                .collect();
            break;
        }

        with_statements(block, statements)
    }

    /// `while (true) { t = e; if (c) { A } S }`：e 只读局部 / 形参 / 常量，c、A 都不读 t、也不写 e 读到的局部，t 在循环外没人读——
    /// 出口那条路上 t 是死的，这句下沉到判断之后（只在留在循环里的那一侧执行）语义不变，头上的出口才露出来
    /// （g2 StaticShadowMap.BakeRoutine：迭代器恢复留下的 `int num = index;` 挡在 `if (index >= tileCenters.Count) { 收尾 }` 前面）。
    /// 下沉的只是不读内存的赋值：c 有副作用也不改它的值。
    fn sink_past_head_guard(&self, loop_stmt: &StructuredStatement) -> Option<StructuredStatement> {
        let StructuredStatement::While {
            condition,
            body,
            evidence,
        } = loop_stmt
        else {
            return None;
        };
        if !is_true_constant(condition) || StructuredLabels::contains_jump_or_label(body) {
            return None;
        }

        let body_statements = statements_of(body);
        let mut count = 0;
        while count < body_statements.len() {
            let StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign { value, .. },
                        ..
                    },
                ..
            } = &body_statements[count]
            else {
                break;
            };
            if !matches!(&body_statements[count], StructuredStatement::Semantic { statement: SemanticStatement { kind: SemanticStatementKind::Assign { target, .. }, .. }, .. } if matches!(target.kind, SemanticExpressionKind::Local { .. }))
            {
                break;
            }
            if !CoreExpressionWalk::all(Some(value)).iter().all(|node| {
                matches!(
                    node.kind,
                    SemanticExpressionKind::Local { .. }
                        | SemanticExpressionKind::Parameter { .. }
                        | SemanticExpressionKind::Constant { .. }
                        | SemanticExpressionKind::Binary { .. }
                        | SemanticExpressionKind::Unary { .. }
                )
            }) {
                break;
            }
            count += 1;
        }

        if count == 0 || count >= body_statements.len() {
            return None;
        }

        let StructuredStatement::If {
            condition: guard_condition,
            then: guard_then,
            otherwise: None,
            evidence: guard_evidence,
        } = &body_statements[count]
        else {
            return None;
        };

        let prefix = &body_statements[..count];
        let mut assigned: HashSet<i32> = HashSet::new();
        let mut operands: HashSet<i32> = HashSet::new();
        for item in prefix.iter() {
            let StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign { target, value },
                        ..
                    },
                ..
            } = item
            else {
                continue;
            };
            if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                assigned.insert(*id);
            }
            for node in CoreExpressionWalk::all(Some(value)) {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                    operands.insert(*id);
                }
            }
        }

        let reads = |statement: &StructuredStatement| {
            StructuredExpressionWalk::all(statement).iter().any(|node| {
                matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if assigned.contains(id))
            })
        };
        let writes_operand = |statement: &StructuredStatement| {
            operands
                .iter()
                .any(|id| StructuredLocalWrites::writes(statement, *id))
        };
        let test = StructuredStatement::Semantic {
            statement: SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: guard_condition.clone(),
                },
                evidence: guard_evidence.clone(),
            },
            evidence: guard_evidence.clone(),
        };
        if reads(&test)
            || reads(guard_then)
            || writes_operand(&test)
            || writes_operand(guard_then)
            // 前缀里后一句不读前一句赋的（各自独立，整段挪动次序不变也无妨，这里只认最简单的一种）。
            || prefix[1..].iter().any(|item| reads(item))
            // 循环外（同块其余语句、外层）没人提到这些局部：循环从出口离开时它们的值无关紧要。
            || self.occurrences.is_none()
            || {
                let occurrences = self.occurrences.as_ref().expect("checked above");
                let inside = StructuredExpressionWalk::count_locals(loop_stmt);
                assigned.iter().any(|id| {
                    occurrences.get(id).copied().unwrap_or(0)
                        != inside.get(id).copied().unwrap_or(0)
                })
            }
        {
            return None;
        }

        let mut new_statements: Vec<StructuredStatement> = vec![body_statements[count].clone()];
        new_statements.extend(prefix.iter().cloned());
        new_statements.extend(body_statements[count + 1..].iter().cloned());
        Some(StructuredStatement::While {
            condition: condition.clone(),
            body: Box::new(with_statements(body, new_statements)),
            evidence: evidence.clone(),
        })
    }

    /// 一句之后接着执行的语句：同块里后面的语句（落出时再接外面的续体）；以 return / throw 收尾才算数，否则 null。
    fn continuation(
        following: &[StructuredStatement],
        outer: Option<&[StructuredStatement]>,
    ) -> Option<Vec<StructuredStatement>> {
        if following.is_empty() {
            return outer.map(<[StructuredStatement]>::to_vec);
        }

        let block = block_with(following.to_vec(), following[0].evidence());
        if !Self::falls_through(&block) {
            return Some(following.to_vec());
        }

        outer.map(|outer| {
            let mut output: Vec<StructuredStatement> = following.to_vec();
            output.extend(outer.iter().cloned());
            output
        })
    }

    fn statement(
        &self,
        statement: &StructuredStatement,
        continuation: Option<&[StructuredStatement]>,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => self.block(statement, continuation),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(self.block(then, continuation)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(self.block(otherwise, continuation))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
                ..
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(self.block(body, None)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(self.block(body, None)),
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
                body: Box::new(self.block(body, None)),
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
                body: Box::new(self.block(body, None)),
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
                body: Box::new(self.block(body, None)),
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
                        .map(|item| match item {
                            StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence,
                                includes_default,
                            } => StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(self.block(body, None)),
                                evidence: evidence.clone(),
                                includes_default: *includes_default,
                            },
                            other => other.clone(),
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(self.block(default, None)),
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
                body: Box::new(self.block(body, None)),
                handler: Box::new(self.block(handler, None)),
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

    /// 本循环的 break（以及 continue，`breaksOnly` 为假时）的个数：内层循环、switch 里的不算。
    fn jumps(statement: &StructuredStatement, _inside_loop: bool, breaks_only: bool) -> i32 {
        match statement {
            StructuredStatement::Break { .. } => 1,
            StructuredStatement::Continue { .. } => {
                if breaks_only {
                    0
                } else {
                    1
                }
            }
            StructuredStatement::Block { statements, .. } => statements
                .iter()
                .map(|child| Self::jumps(child, _inside_loop, breaks_only))
                .sum(),
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::jumps(then, _inside_loop, breaks_only)
                    + otherwise.as_ref().map_or(0, |otherwise| {
                        Self::jumps(otherwise, _inside_loop, breaks_only)
                    })
            }
            StructuredStatement::Using { body, .. } => Self::jumps(body, _inside_loop, breaks_only),
            StructuredStatement::Try { body, handler, .. } => {
                Self::jumps(body, _inside_loop, breaks_only)
                    + Self::jumps(handler, _inside_loop, breaks_only)
            }
            // 内层循环与 switch 里的 break / continue 指向它们自己（switch 里的 continue 仍指向本循环）。
            StructuredStatement::Switch { cases, default, .. } => {
                if breaks_only {
                    0
                } else {
                    cases
                        .iter()
                        .map(|item| match item {
                            StructuredStatement::SwitchCase { body, .. } => Self::continues(body),
                            _ => 0,
                        })
                        .sum::<i32>()
                        + Self::continues(default)
                }
            }
            _ => 0,
        }
    }

    /// switch 里指向外层循环的 continue。
    fn continues(statement: &StructuredStatement) -> i32 {
        match statement {
            StructuredStatement::Continue { .. } => 1,
            StructuredStatement::Block { statements, .. } => {
                statements.iter().map(Self::continues).sum()
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::continues(then)
                    + otherwise
                        .as_ref()
                        .map_or(0, |otherwise| Self::continues(otherwise))
            }
            StructuredStatement::Using { body, .. } => Self::continues(body),
            StructuredStatement::Try { body, handler, .. } => {
                Self::continues(body) + Self::continues(handler)
            }
            StructuredStatement::Switch { cases, default, .. } => {
                cases
                    .iter()
                    .map(|item| match item {
                        StructuredStatement::SwitchCase { body, .. } => Self::continues(body),
                        _ => 0,
                    })
                    .sum::<i32>()
                    + Self::continues(default)
            }
            _ => 0,
        }
    }

    /// 本循环的 break 换成收尾（内层循环、switch 里的不动）。
    fn replace_breaks(
        statement: &StructuredStatement,
        tail: &[StructuredStatement],
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Break { evidence } => block_with(tail.to_vec(), evidence),
            StructuredStatement::Block { .. } => with_statements(
                statement,
                statements_of(statement)
                    .iter()
                    .map(|child| Self::replace_breaks(child, tail))
                    .collect(),
            ),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::replace_breaks(then, tail)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::replace_breaks(otherwise, tail))),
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
                body: Box::new(Self::replace_breaks(body, tail)),
                evidence: evidence.clone(),
                is_lock: *is_lock,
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
                body: Box::new(Self::replace_breaks(body, tail)),
                handler: Box::new(Self::replace_breaks(handler, tail)),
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

    /// 块的末句是本循环的 break：那条路离开循环去收尾，改写时 break 换成收尾，同样不落出。
    fn ends_with_break(block: &StructuredStatement) -> bool {
        let statements = statements_of(block);
        !statements.is_empty()
            && match &statements[statements.len() - 1] {
                StructuredStatement::Break { .. } => true,
                StructuredStatement::Block { .. } => {
                    Self::ends_with_break(&statements[statements.len() - 1])
                }
                _ => false,
            }
    }

    /// 块能不能正常落出：末句是 return / throw 就不能（break / continue / goto 在这里都算会落到别处，保守）。
    fn falls_through(block: &StructuredStatement) -> bool {
        let statements = statements_of(block);
        statements.is_empty()
            || match &statements[statements.len() - 1] {
                StructuredStatement::Semantic {
                    statement:
                        SemanticStatement {
                            kind:
                                SemanticStatementKind::Return { .. }
                                | SemanticStatementKind::Throw { .. },
                            ..
                        },
                    ..
                } => false,
                StructuredStatement::Block { .. } => {
                    Self::falls_through(&statements[statements.len() - 1])
                }
                _ => true,
            }
    }

    /// 语句数，嵌套的块里的语句一起算（复合语句自己算一句）。
    fn size(statement: &StructuredStatement) -> i32 {
        match statement {
            StructuredStatement::Block { statements, .. } => {
                statements.iter().map(Self::size).sum()
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                1 + Self::size(then)
                    + otherwise
                        .as_ref()
                        .map_or(0, |otherwise| Self::size(otherwise))
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. }
            | StructuredStatement::ForEach { body, .. }
            | StructuredStatement::Using { body, .. } => 1 + Self::size(body),
            StructuredStatement::Switch { cases, default, .. } => {
                1 + cases
                    .iter()
                    .map(|item| match item {
                        StructuredStatement::SwitchCase { body, .. } => Self::size(body),
                        _ => 0,
                    })
                    .sum::<i32>()
                    + Self::size(default)
            }
            StructuredStatement::Try { body, handler, .. } => {
                1 + Self::size(body) + Self::size(handler)
            }
            _ => 1,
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

fn guard_then_statements(statement: &StructuredStatement) -> &[StructuredStatement] {
    statements_of(statement)
}

/// C# `new StructuredStatement.Block(statements, evidence)`：证据显式指定。
fn block_with(statements: Vec<StructuredStatement>, evidence: &EvidenceSet) -> StructuredStatement {
    StructuredStatement::Block {
        statements: Arc::from(statements),
        evidence: evidence.clone(),
    }
}

/// C# `block with { Statements = ... }`：保留原块证据。
fn with_statements(
    block: &StructuredStatement,
    statements: Vec<StructuredStatement>,
) -> StructuredStatement {
    match block {
        StructuredStatement::Block { evidence, .. } => StructuredStatement::Block {
            statements: Arc::from(statements),
            evidence: evidence.clone(),
        },
        _ => StructuredStatementFactory::block(statements),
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
