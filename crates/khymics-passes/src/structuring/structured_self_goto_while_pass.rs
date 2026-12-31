//! Port of `Khymics.Decompiler/Structuring/StructuredSelfGotoWhilePass.cs` (1274 lines):
//! 循环体里的自回边：`L: 守卫; 步进; goto L`，出口只有
//! `continue/return/throw`。il2cpp（2020–6000）把源码
//! `while (i < n && c != '\n') i++;` 编成标签回边，
//! 命中结束条件时 `continue` 外层 for。
//!
//! 各条 continue 尾巴必须相同，才能改成 `break` 并提到 while
//! 后面——否则内层 while 的 continue 会吃掉外层 for 的步进。
//! 入口处的 `goto L` 抄进 while，不绑脚本、类型名或版本。
//!
//! 体里已经是循环、并且还有跳回本头的 `goto L`（内层 do-while
//! 先收掉之后，外层 `while (parsing)` 仍是标签回边）时，那些
//! goto 改成 continue，收成 `while (true)`。体里的 continue/break
//! 属于外层循环，不能包进来。

use std::collections::HashSet;
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticStatementKind, Signedness,
    TypeConstraint,
};

use super::region_structurer::trace_structure;
use super::structured_ast::StructuredStatement;
use super::structured_continuation::StructuredContinuation;
use super::structured_equality::StructuredEquality as StructuredEqualityLocal;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{
    IControlFlowRewrite, IStructuredResugaringPass, StructuredResugaringContext,
};

/// C# `MaximumHeaderCycleStatements`。
const MAXIMUM_HEADER_CYCLE_STATEMENTS: usize = 512;

/// C# `StructuredSelfGotoWhilePass : IControlFlowRewrite`。
pub struct StructuredSelfGotoWhilePass;

impl Default for StructuredSelfGotoWhilePass {
    fn default() -> Self {
        Self
    }
}

impl StructuredSelfGotoWhilePass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredSelfGotoWhilePass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        // A fallback body for an irreducible CFG is deliberately represented
        // with labels.  Reinterpreting one of its dispatcher cycles as
        // while(true) would erase a distinct entry edge and change control
        // flow; leave that form to the explicit-goto emitter.  Reducible
        // graphs (including large lowered iterator loops) remain eligible for
        // the structural recovery below.
        if context.original_irreducible {
            return body;
        }
        Box::new(Self::recover(&Self::rewrite_nested_block(&body)))
    }
}

impl IControlFlowRewrite for StructuredSelfGotoWhilePass {}

impl StructuredSelfGotoWhilePass {
    fn rewrite_nested_block(block: &StructuredStatement) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return block.clone();
        };
        StructuredStatementFactory::block(
            statements
                .iter()
                .map(|statement| Self::rewrite_nested(statement)),
        )
    }

    fn rewrite_nested(statement: &StructuredStatement) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => Self::rewrite_nested_block(statement),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::rewrite_nested_block(then)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::rewrite_nested_block(otherwise))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::rewrite_nested_block(body)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::rewrite_nested_block(body)),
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
                body: Box::new(Self::rewrite_nested_block(body)),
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
                body: Box::new(Self::rewrite_nested_block(body)),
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
                body: Box::new(Self::rewrite_nested_block(body)),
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
                                body: Box::new(Self::rewrite_nested_block(body)),
                                evidence: evidence.clone(),
                                includes_default: *includes_default,
                            },
                            other => other.clone(),
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(Self::rewrite_nested_block(default)),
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
                body: Box::new(Self::rewrite_nested_block(body)),
                handler: Box::new(Self::rewrite_nested_block(handler)),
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

    fn recover(body: &StructuredStatement) -> StructuredStatement {
        Self::recover_followed(body, false)
    }

    fn recover_followed(body: &StructuredStatement, followed: bool) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = body else {
            return body.clone();
        };
        let mut statements: Vec<StructuredStatement> = statements.iter().cloned().collect();
        Self::recover_list(&mut statements, followed);
        StructuredStatementFactory::block(statements)
    }

    fn recover_list(statements: &mut Vec<StructuredStatement>, followed: bool) {
        // **先在原始语句表上算一次"出口在区域外"的标签**：后面每一轮恢复都会把
        // goto/标签消化掉（实测第一轮之后区域里只剩两条语义语句），到那时再判就晚了。
        // 判据：该标签到它的回边之间**只有内部跳转、没有任何指向区域外的转移**，
        // 说明这个循环的出口留在了区域外面（实测形态：`B4: if (cond) goto B25 else goto B19;
        // B19: num = 0; goto B24; B24: body; goto B37; B37: num++; goto B24;`）
        // ⇒ 收成 `while (true)` 会让"每轮重判条件"消失。判据纯结构性，任意 Unity 版本一致。
        let unclosed = Self::unclosed_headers(statements);
        if trace_structure() && !unclosed.is_empty() {
            let joined: Vec<&str> = unclosed.iter().map(|name| name.as_str()).collect();
            eprintln!(
                "[selfgoto-unclosed] {} (共 {} 条语句)",
                joined.join(","),
                statements.len()
            );
        }
        let mut rounds = 0usize;
        let limit = std::cmp::max(8, statements.len() + 4);
        while Self::try_recover_once(statements, followed, &unclosed) {
            rounds += 1;
            if rounds >= limit {
                break;
            }
        }

        for index in 0..statements.len() {
            // 表内最后一个语句的"后面"= 这张表自己的后面。
            let followed_here = followed || index < statements.len() - 1;
            let current = statements[index].clone();
            statements[index] = Self::recover_nested(&current, followed_here);
        }
    }

    fn recover_nested(statement: &StructuredStatement, followed: bool) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => Self::recover_followed(statement, followed),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::recover_followed(then, followed)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::recover_followed(otherwise, followed))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::recover_followed(body, false)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::recover_followed(body, false)),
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
                body: Box::new(Self::recover_followed(body, false)),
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
                body: Box::new(Self::recover_followed(body, false)),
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
                body: Box::new(Self::recover_followed(body, followed)),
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
                                body: Box::new(Self::recover_followed(body, followed)),
                                evidence: evidence.clone(),
                                includes_default: *includes_default,
                            },
                            other => other.clone(),
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(Self::recover_followed(default, followed)),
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
                body: Box::new(Self::recover_followed(body, followed)),
                handler: Box::new(Self::recover_followed(handler, followed)),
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

    fn try_recover_once(
        statements: &mut Vec<StructuredStatement>,
        _followed: bool,
        unclosed: &HashSet<String>,
    ) -> bool {
        let mut label_index = 0usize;
        while label_index < statements.len() {
            let (header_name, header_evidence) = match &statements[label_index] {
                StructuredStatement::Label { name, evidence } => (name.clone(), evidence.clone()),
                _ => {
                    label_index += 1;
                    continue;
                }
            };
            let header_stmt = statements[label_index].clone();

            // Natural-loop reduction can leave the latch entirely inside the
            // final conditional (the common `if (work) continue;` shape), so
            // there is no top-level `goto B…` for TryFindBackEdge to see.  A
            // failed MoveNext guard is a stronger, compiler-independent proof
            // of a foreach/while header: it exits the method, while the body
            // must end in a transfer back to the same header.  Recover that
            // shape before falling back to labels; foreign transfers and
            // nested control constructs remain rejected by the same safety
            // predicate used by the ordinary header-cycle path.
            let mut goto_index: i32 = -1;
            if !Self::try_find_back_edge(statements, label_index, &header_name, &mut goto_index) {
                // A lowered counted/while loop often has no top-level goto:
                // the latch is the final conditional arm (`if (c) goto L`)
                // and the statements after that arm are the loop's exit
                // continuation.  This is the shape emitted for both Unity's
                // random-pick loops and iterator state machines.  Recover it
                // only when there is a concrete continuation after the last
                // header edge; without one, changing a terminal cycle into a
                // `while (true)` could turn an intentional fall-through into
                // a silent endless loop.
                let mut nested_end = label_index;
                let mut nested_replacement: Vec<StructuredStatement> = Vec::new();
                if Self::try_build_nested_header_cycle(
                    statements,
                    label_index,
                    &header_name,
                    &header_evidence,
                    &mut nested_end,
                    &mut nested_replacement,
                ) {
                    let has_external_entry = statements[..label_index]
                        .iter()
                        .chain(statements[nested_end..].iter())
                        .any(|statement| Self::contains_goto(statement, &header_name));
                    statements.drain(label_index..nested_end);
                    let mut insert_at = label_index;
                    if has_external_entry {
                        statements.insert(label_index, header_stmt);
                        label_index += 1;
                        insert_at = label_index;
                    }

                    for (offset, item) in nested_replacement.into_iter().enumerate() {
                        statements.insert(insert_at + offset, item);
                    }
                    return true;
                }

                let mut guarded_end = label_index;
                let mut guarded_replacement: Vec<StructuredStatement> = Vec::new();
                if Self::try_build_guarded_header_cycle(
                    statements,
                    label_index,
                    &header_name,
                    &header_evidence,
                    &mut guarded_end,
                    &mut guarded_replacement,
                ) {
                    let guarded_keep_at_label =
                        !Self::only_reached_by_goto(statements, label_index);
                    for index in 0..statements.len() {
                        if index >= label_index && index < guarded_end {
                            continue;
                        }

                        let current = statements[index].clone();
                        statements[index] =
                            Self::expand_gotos(&current, &header_name, &guarded_replacement);
                    }

                    statements.drain(label_index..guarded_end);
                    if guarded_keep_at_label {
                        for (offset, item) in guarded_replacement.into_iter().enumerate() {
                            statements.insert(label_index + offset, item);
                        }
                    }

                    return true;
                }

                label_index += 1;
                continue;
            }

            let goto_usize = goto_index as usize;
            let body: Vec<StructuredStatement> = statements[label_index + 1..goto_usize].to_vec();
            let mut replacement: Vec<StructuredStatement> = Vec::new();
            if !Self::try_build_while(&body, &header_evidence, &mut replacement)
                && !Self::try_build_header_cycle(
                    &body,
                    &header_name,
                    &header_evidence,
                    &mut replacement,
                )
            {
                label_index += 1;
                continue;
            }

            // **安全闸（语义正确性优先于形状）**：恢复出来的循环必须真能出去。
            // 自回边恢复成 `while (true)` 时，循环的出口判定有可能在兜底结构化里
            // 被提到了标签**外面**（实测的形态：`if (len >= 1) { …; num++; goto L; }`
            // 收成 `if (len >= 1) { while (true) { …; } }`），而这里只看"标签 + 回边"，
            // 于是产物变成**永不退出**的循环——那是错的代码。
            // 判据：恢复出的 `while (true)` 体里**没有任何离开循环的手段**（break / goto /
            // return / throw）⇒ 放弃这次恢复，保留 `label`/`goto`（形状差但语义对）。
            //
            // 为什么不再要求"后面还有语句"：goto 形态里**回边指向哪个标签**才是"每轮重判条件"
            // 的载体——`L24: if (cond) goto L37; else goto L25;  L37: …; goto L24;` 收成
            // `L37: …; goto L37` 这种 `while (true)` 时，回边到 L24 的语义就丢了，
            // 产物变成"只判首轮"。上面那条 is-unclosed 判据看不到这一步（体里确实没有出口），
            // 所以这里**只要体里没有出口就拒绝恢复**：源码级 `while (true)` 一定有出口
            // （break / return / throw / goto），真·无出口循环（`while(true) { yield … }`）
            // 退回 label + goto 只是难看，**语义是对的**。
            // 只看结构与出口存在性，与脚本、类型名、Unity 版本无关。
            let is_recovered_while_true = replacement.len() == 1
                && matches!(
                    &replacement[0],
                    StructuredStatement::While {
                        condition,
                        ..
                    } if matches!(condition.kind, SemanticExpressionKind::Constant { .. })
                );
            if is_recovered_while_true
                && !Self::has_exit(&replacement[0])
                && (unclosed.contains(header_name.as_ref())
                    || Self::has_entering_condition_pair(statements, label_index, &header_name)
                    || Self::moves_only_within_region(&body, &header_name)
                    || Self::trace_region(&body, &header_name))
            {
                label_index += 1;
                continue;
            }

            let replacement_snapshot = replacement.clone();
            for index in 0..statements.len() {
                if index >= label_index && index <= goto_usize {
                    continue;
                }

                let current = statements[index].clone();
                statements[index] =
                    Self::expand_gotos(&current, &header_name, &replacement_snapshot);
            }

            let keep_at_label = !Self::only_reached_by_goto(statements, label_index);
            statements.drain(label_index..=goto_usize);
            if keep_at_label {
                for (offset, item) in replacement.into_iter().enumerate() {
                    statements.insert(label_index + offset, item);
                }
            }

            return true;
        }

        false
    }

    /// Recover a header whose back-edge is nested in the final conditional and
    /// whose continuation follows that conditional:
    /// `L: body; if (keepGoing) goto L; exit;`.
    ///
    /// The ordinary header-cycle path intentionally requires a top-level
    /// back-edge so it cannot accidentally consume the code after a loop.  In
    /// this variant the boundary is explicit: the last statement containing a
    /// jump to `header` is the latch, and at least one
    /// non-label statement follows it.  Replacing the nested edges with
    /// `continue` and adding a conservative `break` for the
    /// fall-through path preserves the original CFG without guessing a loop
    /// condition.  The guard is purely structural and therefore applies to
    /// all Unity IL2CPP versions.
    fn try_build_nested_header_cycle(
        statements: &[StructuredStatement],
        label_index: usize,
        header: &str,
        evidence: &EvidenceSet,
        end: &mut usize,
        replacement: &mut Vec<StructuredStatement>,
    ) -> bool {
        *end = label_index;
        replacement.clear();
        let mut boundary = statements.len();
        for index in label_index + 1..statements.len() {
            if matches!(statements[index], StructuredStatement::Label { .. }) {
                boundary = index;
                break;
            }
        }

        let mut last_back_edge: i32 = -1;
        for index in label_index + 1..boundary {
            if Self::contains_goto(&statements[index], header) {
                last_back_edge = index as i32;
            }
        }

        // No continuation means this could be a deliberate terminal cycle;
        // leave it to the existing conservative paths.
        if last_back_edge < (label_index + 1) as i32 || last_back_edge >= boundary as i32 - 1 {
            return false;
        }

        let last_usize = last_back_edge as usize;
        let region: Vec<StructuredStatement> = statements[label_index + 1..last_usize].to_vec();
        if region.is_empty()
            || region.len() > MAXIMUM_HEADER_CYCLE_STATEMENTS
            || region
                .iter()
                .any(|statement| Self::rejects_header_cycle(statement, header))
            || !region
                .iter()
                .any(|statement| Self::targets_header(statement, header))
        {
            return false;
        }

        let mut rewritten: Vec<StructuredStatement> = region
            .iter()
            .map(|statement| Self::rewrite_header_goto(statement, header))
            .collect();
        let mut loop_body = StructuredStatementFactory::block(rewritten.clone());
        if !StructuredContinuation::always_transfers(&loop_body) {
            rewritten.push(StructuredStatement::Break {
                evidence: evidence.clone(),
            });
            loop_body = StructuredStatementFactory::block(rewritten);
        }

        *end = last_usize + 1;
        *replacement = vec![Self::while_true(loop_body, evidence)];
        true
    }

    /// Recovers a loop whose back edges are nested in the final conditional:
    /// `L: if (!MoveNext()) return; body; if (c) goto L;`.  The old
    /// top-level-only scan missed this very common enumerator lowering and
    /// left a bare label in otherwise valid C#.
    fn try_build_guarded_header_cycle(
        statements: &[StructuredStatement],
        label_index: usize,
        header: &str,
        evidence: &EvidenceSet,
        end: &mut usize,
        replacement: &mut Vec<StructuredStatement>,
    ) -> bool {
        *end = label_index;
        replacement.clear();
        if label_index + 2 >= statements.len() {
            return false;
        }
        let (guard_condition, guard_evidence, guard_exit) = match &statements[label_index + 1] {
            StructuredStatement::If {
                condition,
                then,
                otherwise: None,
                evidence,
            } => (condition.clone(), evidence.clone(), (**then).clone()),
            _ => return false,
        };
        if !Self::is_method_exit(&guard_exit) {
            return false;
        }

        let mut found_end = 0usize;
        for (index, statement) in statements.iter().enumerate().skip(label_index + 1) {
            if matches!(statement, StructuredStatement::Label { .. }) {
                found_end = index;
                break;
            }
        }
        *end = if found_end == 0 {
            statements.len()
        } else {
            found_end
        };

        let body: Vec<StructuredStatement> = statements[label_index + 2..*end].to_vec();
        if body.is_empty()
            || body.len() > MAXIMUM_HEADER_CYCLE_STATEMENTS
            || !body
                .iter()
                .any(|statement| Self::targets_header(statement, header))
            || !Self::targets_header(&body[body.len() - 1], header)
            || body
                .iter()
                .any(|statement| Self::rejects_header_cycle(statement, header))
        {
            return false;
        }

        let rewritten: Vec<StructuredStatement> = body
            .iter()
            .map(|statement| Self::rewrite_header_goto(statement, header))
            .collect();
        *replacement = vec![StructuredStatement::While {
            condition: StructuredStatementFactory::negate(&guard_condition),
            body: Box::new(StructuredStatementFactory::block(rewritten)),
            evidence: evidence.union(&guard_evidence),
        }];
        true
    }

    /// Guard arm must leave the method, not merely jump to another label.
    fn is_method_exit(statement: &StructuredStatement) -> bool {
        match statement {
            StructuredStatement::Semantic { statement, .. } => matches!(
                statement.kind,
                SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. }
            ),
            StructuredStatement::Block { statements, .. } => {
                !statements.is_empty()
                    && statements.iter().all(Self::is_method_exit_or_pure)
                    && Self::is_method_exit(&statements[statements.len() - 1])
            }
            _ => false,
        }
    }

    fn is_method_exit_or_pure(statement: &StructuredStatement) -> bool {
        (matches!(statement, StructuredStatement::Semantic { statement, .. }
        if !matches!(
            statement.kind,
            SemanticStatementKind::Branch { .. } | SemanticStatementKind::ConditionalBranch { .. }
        ))) || Self::is_method_exit(statement)
    }

    /// 循环体里有没有"离开循环"的手段（break / goto / return / throw）。
    fn has_exit(statement: &StructuredStatement) -> bool {
        match statement {
            StructuredStatement::Break { .. } | StructuredStatement::Goto { .. } => true,
            StructuredStatement::Semantic { statement, .. } => matches!(
                statement.kind,
                SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. }
            ),
            StructuredStatement::Block { statements, .. } => statements.iter().any(Self::has_exit),
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::has_exit(then)
                    || otherwise
                        .as_ref()
                        .is_some_and(|otherwise| Self::has_exit(otherwise))
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. }
            | StructuredStatement::ForEach { body, .. } => Self::has_exit(body),
            StructuredStatement::Using { body, .. } => Self::has_exit(body),
            StructuredStatement::Switch { cases, default, .. } => {
                cases.iter().any(|item| {
                    let StructuredStatement::SwitchCase { body, .. } = item else {
                        return false;
                    };
                    Self::has_exit(body)
                }) || Self::has_exit(default)
            }
            StructuredStatement::Try { body, handler, .. } => {
                Self::has_exit(body) || Self::has_exit(handler)
            }
            _ => false,
        }
    }

    /// 本区域的入口是否来自一个**条件块**（它体内有 `goto 本区域`，另一臂去别处）。
    ///
    /// 是的话，这个循环的"每轮重判条件"就落在那块上：收成 `while (true)` 会把重判丢掉，
    /// 语义从"每轮判条件"退化成"只判首轮"。判据只看标签/条件/目标，纯结构性，
    /// 与脚本、类型名、Unity 版本无关。
    fn has_entering_condition_pair(
        statements: &[StructuredStatement],
        label_index: usize,
        header: &str,
    ) -> bool {
        // 标签前 8 条内找条件块：它必须带 goto header。
        for index in label_index.saturating_sub(8)..label_index {
            if matches!(statements[index], StructuredStatement::Label { .. })
                && index + 1 < label_index
                && matches!(
                    &statements[index + 1],
                    StructuredStatement::If {
                        then,
                        otherwise,
                        ..
                    } if Self::contains_goto(then, header)
                        || otherwise.as_ref().is_some_and(|otherwise| Self::contains_goto(otherwise, header))
                )
            {
                return true;
            }
        }

        false
    }

    /// 区域里**只有内部跳转、没有任何离开区域的手段**（没有指向区域外标签的 goto，
    /// 也没有 break/return/throw）——但确实有 goto。
    ///
    /// 这是"循环出口判定被留在外面"的形态：实测 `B4: if (len < 1) goto B25 else goto B19;
    /// B19: num = 0; goto B24; B24: body; goto B37; B37: num++; goto B24;`——B24..B37 这一段
    /// 内部怎么跳都在段里，出口（B25）只在段外那个条件块上；收成 `while (true)` 就让
    /// "每轮重判条件"消失了。真正的 `while (true) { a(); b(); }`（无 goto）不受影响。
    /// 判据只看标签/跳转目标，与脚本、类型名、Unity 版本无关。
    fn moves_only_within_region(region: &[StructuredStatement], header: &str) -> bool {
        let mut labels: HashSet<String> = HashSet::new();
        for statement in region {
            Self::collect_labels(statement, &mut labels);
        }

        let mut moves = false;
        for statement in region {
            if Self::has_external_transfer(statement, &labels) {
                return false;
            }

            if Self::contains_goto_anywhere(statement) {
                moves = true;
            }
        }

        let _ = header;
        moves
    }

    fn collect_labels(statement: &StructuredStatement, labels: &mut HashSet<String>) {
        match statement {
            StructuredStatement::Label { name, .. } => {
                labels.insert(name.to_string());
            }
            StructuredStatement::Block { statements, .. } => {
                for item in statements.iter() {
                    Self::collect_labels(item, labels);
                }
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::collect_labels(then, labels);
                if let Some(otherwise) = otherwise {
                    Self::collect_labels(otherwise, labels);
                }
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. } => {
                Self::collect_labels(body, labels);
            }
            StructuredStatement::Try { body, handler, .. } => {
                Self::collect_labels(body, labels);
                Self::collect_labels(handler, labels);
            }
            _ => {}
        }
    }

    fn contains_goto_anywhere(statement: &StructuredStatement) -> bool {
        match statement {
            StructuredStatement::Goto { .. } => true,
            StructuredStatement::Block { statements, .. } => {
                statements.iter().any(Self::contains_goto_anywhere)
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::contains_goto_anywhere(then)
                    || otherwise
                        .as_ref()
                        .is_some_and(|otherwise| Self::contains_goto_anywhere(otherwise))
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. } => Self::contains_goto_anywhere(body),
            StructuredStatement::Try { body, handler, .. } => {
                Self::contains_goto_anywhere(body) || Self::contains_goto_anywhere(handler)
            }
            _ => false,
        }
    }

    /// 区域里有没有"离开区域"的手段：指向区域外标签的 goto / break / return / throw。
    fn has_external_transfer(
        statement: &StructuredStatement,
        region_labels: &HashSet<String>,
    ) -> bool {
        match statement {
            StructuredStatement::Goto { target_label, .. } => {
                !region_labels.contains(target_label.as_ref())
            }
            StructuredStatement::Break { .. } => true,
            StructuredStatement::Semantic { statement, .. } => matches!(
                statement.kind,
                SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. }
            ),
            StructuredStatement::Block { statements, .. } => statements
                .iter()
                .any(|item| Self::has_external_transfer(item, region_labels)),
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::has_external_transfer(then, region_labels)
                    || otherwise.as_ref().is_some_and(|otherwise| {
                        Self::has_external_transfer(otherwise, region_labels)
                    })
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. } => {
                Self::has_external_transfer(body, region_labels)
            }
            StructuredStatement::Try { body, handler, .. } => {
                Self::has_external_transfer(body, region_labels)
                    || Self::has_external_transfer(handler, region_labels)
            }
            _ => false,
        }
    }

    /// 诊断：打印被恢复的区域（标签与跳跃目标），看"外部转移"到底是哪一条。
    fn trace_region(region: &[StructuredStatement], header: &str) -> bool {
        if !trace_structure() {
            return false;
        }

        let mut labels: HashSet<String> = HashSet::new();
        for statement in region {
            Self::collect_labels(statement, &mut labels);
        }

        let label_list: Vec<&str> = labels.iter().map(|name| name.as_str()).collect();
        eprintln!(
            "[selfgoto-region] header={header} count={} labels=[{}]",
            region.len(),
            label_list.join(",")
        );
        for (index, statement) in region.iter().enumerate() {
            let text = match statement {
                StructuredStatement::Label { name, .. } => format!("Label {name}"),
                StructuredStatement::Goto { target_label, .. } => format!(
                    "Goto {target_label}{}",
                    if labels.contains(target_label.as_ref()) {
                        "(内部)"
                    } else {
                        "(外部!)"
                    }
                ),
                StructuredStatement::Semantic { .. } => "Semantic".to_string(),
                other => statement_type_name(other).to_string(),
            };
            eprintln!("    [{index}] {text}");
        }

        false
    }

    /// 诊断（IL2CPP_TRACE_STRUCTURE=1）：打印标签前 10 条语句的形状。
    #[allow(dead_code)] // C# env-trace 诊断移植，与 C# 一样未接线
    fn trace_pair(statements: &[StructuredStatement], label_index: usize, header: &str) -> bool {
        if !trace_structure() {
            return false;
        }

        eprintln!(
            "[selfgoto-pair] header={header} labelIndex={label_index}/{}",
            statements.len()
        );
        for index in label_index.saturating_sub(10)..label_index {
            let statement = &statements[index];
            let text = match statement {
                StructuredStatement::Label { name, .. } => format!("Label {name}"),
                StructuredStatement::If {
                    condition,
                    then,
                    otherwise,
                    ..
                } => format!(
                    "If({} …goto:{}/{})",
                    Self::describe_scalar(condition),
                    Self::describe_gotos(then),
                    otherwise
                        .as_ref()
                        .map(|otherwise| Self::describe_gotos(otherwise))
                        .unwrap_or_default()
                ),
                StructuredStatement::Goto { target_label, .. } => {
                    format!("Goto {target_label}")
                }
                StructuredStatement::Semantic { .. } => "Semantic".to_string(),
                other => statement_type_name(other).to_string(),
            };
            eprintln!("    [{index}] {text}");
        }

        false
    }

    #[allow(dead_code)] // C# env-trace 诊断移植，与 C# 一样未接线
    fn describe_scalar(expression: &SemanticExpression) -> String {
        match &expression.kind {
            SemanticExpressionKind::Binary { operator, .. } => operator.to_string(),
            other => expression_kind_name(other).to_string(),
        }
    }

    #[allow(dead_code)] // C# env-trace 诊断移植，与 C# 一样未接线
    fn describe_gotos(statement: &StructuredStatement) -> String {
        match statement {
            StructuredStatement::Goto { target_label, .. } => target_label.to_string(),
            StructuredStatement::Block { statements, .. } => statements
                .iter()
                .map(Self::describe_gotos)
                .collect::<Vec<_>>()
                .join(","),
            StructuredStatement::If {
                then, otherwise, ..
            } => format!(
                "{}|{}",
                Self::describe_gotos(then),
                otherwise
                    .as_ref()
                    .map(|otherwise| Self::describe_gotos(otherwise))
                    .unwrap_or_default()
            ),
            _ => "-".to_string(),
        }
    }

    fn contains_goto(statement: &StructuredStatement, target: &str) -> bool {
        match statement {
            StructuredStatement::Goto { target_label, .. } => &**target_label == target,
            StructuredStatement::Block { statements, .. } => statements
                .iter()
                .any(|item| Self::contains_goto(item, target)),
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::contains_goto(then, target)
                    || otherwise
                        .as_ref()
                        .is_some_and(|otherwise| Self::contains_goto(otherwise, target))
            }
            _ => false,
        }
    }

    /// 在**原始**语句表上找出"循环出口留在区域外"的标签：从标签到它的回边之间，
    /// 只有内部跳转、没有任何指向区域外的转移（也没 break/return/throw）。
    fn unclosed_headers(statements: &[StructuredStatement]) -> HashSet<String> {
        let mut result: HashSet<String> = HashSet::new();
        for label_index in 0..statements.len() {
            let header_name = match &statements[label_index] {
                StructuredStatement::Label { name, .. } => name.clone(),
                _ => continue,
            };
            let mut goto_index: i32 = -1;
            if !Self::try_find_back_edge(statements, label_index, &header_name, &mut goto_index) {
                continue;
            }

            let goto_usize = goto_index as usize;
            let body: Vec<StructuredStatement> = statements[label_index + 1..goto_usize].to_vec();
            let mut labels: HashSet<String> = HashSet::new();
            for statement in &body {
                Self::collect_labels(statement, &mut labels);
            }

            let mut moves = false;
            let mut escapes = false;
            for statement in &body {
                if Self::has_external_transfer(statement, &labels) {
                    escapes = true;
                    break;
                }

                if Self::contains_goto_anywhere(statement) {
                    moves = true;
                }
            }

            // 内部有跳转、却一步都出不去：出口在区域外，不能收成 while (true)。
            if moves && !escapes {
                result.insert(header_name.to_string());
            }
        }

        result
    }

    fn try_find_back_edge(
        statements: &[StructuredStatement],
        label_index: usize,
        header: &str,
        goto_index: &mut i32,
    ) -> bool {
        *goto_index = -1;
        for index in label_index + 1..statements.len() {
            if matches!(statements[index], StructuredStatement::Label { .. }) {
                return false;
            }

            if let StructuredStatement::Goto { target_label, .. } = &statements[index]
                && &**target_label == header
            {
                *goto_index = index as i32;
                return index > label_index + 1;
            }
        }

        false
    }

    fn try_build_while(
        body: &[StructuredStatement],
        evidence: &EvidenceSet,
        replacement: &mut Vec<StructuredStatement>,
    ) -> bool {
        replacement.clear();
        if body.is_empty() || body.len() > 24 || body.iter().any(Self::contains_disallowed) {
            return false;
        }

        let mut tails: Vec<Vec<StructuredStatement>> = Vec::new();
        if !Self::try_collect_continue_tails(body, &mut tails) {
            return false;
        }

        if tails.is_empty() {
            *replacement = vec![Self::while_true(
                StructuredStatementFactory::block(body.iter().cloned()),
                evidence,
            )];
            return true;
        }

        let shared = tails[0].clone();
        if shared.is_empty()
            || shared.len() > 16
            || tails.iter().any(|tail| !Self::same_tail(tail, &shared))
        {
            return false;
        }

        let mut rewritten: Vec<StructuredStatement> = body.to_vec();
        if !Self::try_replace_continue_tails(&mut rewritten, &shared, evidence)
            || Self::count_breaks_slice(&rewritten) < tails.len()
        {
            return false;
        }

        let loop_block = StructuredStatementFactory::block(rewritten.iter().cloned());
        if StructuredContinuation::always_transfers(&loop_block) {
            return false;
        }

        *replacement = vec![Self::while_true(loop_block, evidence)];
        replacement.extend(shared);
        true
    }

    fn try_collect_continue_tails(
        statements: &[StructuredStatement],
        tails: &mut Vec<Vec<StructuredStatement>>,
    ) -> bool {
        for index in 0..statements.len() {
            let statement = &statements[index];
            if StructuredContinuation::is_invisible(statement) {
                continue;
            }

            if matches!(statement, StructuredStatement::Continue { .. }) {
                tails.push(statements[..=index].to_vec());
                return true;
            }

            if matches!(
                statement,
                StructuredStatement::Semantic { statement, .. }
                    if matches!(
                        statement.kind,
                        SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. }
                    )
            ) {
                return true;
            }

            if let StructuredStatement::If {
                then, otherwise, ..
            } = statement
            {
                if !Self::try_collect_continue_tails(statements_of(then), tails)
                    || otherwise.as_ref().is_some_and(|otherwise| {
                        !Self::try_collect_continue_tails(statements_of(otherwise), tails)
                    })
                {
                    return false;
                }

                if StructuredContinuation::always_transfers(statement) {
                    return true;
                }

                continue;
            }

            if let StructuredStatement::Block { .. } = statement {
                if !Self::try_collect_continue_tails(statements_of(statement), tails) {
                    return false;
                }

                if StructuredContinuation::always_transfers(statement) {
                    return true;
                }
            }
        }

        true
    }

    fn try_replace_continue_tails(
        statements: &mut Vec<StructuredStatement>,
        tail: &[StructuredStatement],
        evidence: &EvidenceSet,
    ) -> bool {
        let mut changed = false;
        for index in 0..statements.len() {
            let current = statements[index].clone();
            match &current {
                StructuredStatement::If {
                    condition,
                    then,
                    otherwise,
                    evidence: if_evidence,
                } => {
                    let mut then_statements: Vec<StructuredStatement> =
                        statements_of(then).to_vec();
                    let then_changed =
                        Self::try_replace_continue_tails(&mut then_statements, tail, evidence);
                    let mut otherwise_owned = otherwise.clone();
                    let mut else_changed = false;
                    if let Some(else_block) = otherwise {
                        let mut else_statements: Vec<StructuredStatement> =
                            statements_of(else_block).to_vec();
                        else_changed =
                            Self::try_replace_continue_tails(&mut else_statements, tail, evidence);
                        otherwise_owned =
                            Some(Box::new(StructuredStatementFactory::block(else_statements)));
                    }

                    if then_changed || else_changed {
                        statements[index] = StructuredStatement::If {
                            condition: condition.clone(),
                            then: Box::new(StructuredStatementFactory::block(then_statements)),
                            otherwise: otherwise_owned,
                            evidence: if_evidence.clone(),
                        };
                        changed = true;
                    }
                }
                StructuredStatement::Block { .. } => {
                    let mut nested: Vec<StructuredStatement> = statements_of(&current).to_vec();
                    if Self::try_replace_continue_tails(&mut nested, tail, evidence) {
                        statements[index] = StructuredStatementFactory::block(nested);
                        changed = true;
                    }
                }
                _ => {}
            }
        }

        if statements.len() >= tail.len() && StructuredEqualityLocal::is_suffix(tail, statements) {
            statements.truncate(statements.len() - tail.len());
            statements.push(StructuredStatement::Break {
                evidence: evidence.clone(),
            });
            return true;
        }

        changed
    }

    fn expand_gotos(
        statement: &StructuredStatement,
        header: &str,
        replacement: &[StructuredStatement],
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Goto { target_label, .. } if &**target_label == header => {
                if replacement.len() == 1 {
                    replacement[0].clone()
                } else {
                    StructuredStatementFactory::block(replacement.iter().cloned())
                }
            }
            StructuredStatement::Block { .. } => StructuredStatementFactory::block(
                statements_of(statement)
                    .iter()
                    .map(|item| Self::expand_gotos(item, header, replacement)),
            ),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::expand_block(then, header, replacement)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::expand_block(otherwise, header, replacement))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::expand_block(body, header, replacement)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::expand_block(body, header, replacement)),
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
                body: Box::new(Self::expand_block(body, header, replacement)),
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
                body: Box::new(Self::expand_block(body, header, replacement)),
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
                body: Box::new(Self::expand_block(body, header, replacement)),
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
                                body: Box::new(Self::expand_block(body, header, replacement)),
                                evidence: evidence.clone(),
                                includes_default: *includes_default,
                            },
                            other => other.clone(),
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(Self::expand_block(default, header, replacement)),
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
                body: Box::new(Self::expand_block(body, header, replacement)),
                handler: Box::new(Self::expand_block(handler, header, replacement)),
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

    fn expand_block(
        block: &StructuredStatement,
        header: &str,
        replacement: &[StructuredStatement],
    ) -> StructuredStatement {
        StructuredStatementFactory::block(
            statements_of(block)
                .iter()
                .map(|item| Self::expand_gotos(item, header, replacement)),
        )
    }

    fn only_reached_by_goto(statements: &[StructuredStatement], label_index: usize) -> bool {
        let mut previous = label_index as i32 - 1;
        while previous >= 0 {
            let statement = &statements[previous as usize];
            if matches!(statement, StructuredStatement::Label { .. })
                || StructuredContinuation::is_invisible(statement)
            {
                previous -= 1;
                continue;
            }

            return StructuredContinuation::always_transfers(statement);
        }

        false
    }

    fn contains_disallowed(statement: &StructuredStatement) -> bool {
        match statement {
            StructuredStatement::Label { .. }
            | StructuredStatement::Goto { .. }
            | StructuredStatement::Switch { .. }
            | StructuredStatement::For { .. }
            | StructuredStatement::While { .. }
            | StructuredStatement::DoWhile { .. }
            | StructuredStatement::ForEach { .. }
            | StructuredStatement::Using { .. }
            | StructuredStatement::Try { .. } => true,
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::contains_disallowed(then)
                    || otherwise
                        .as_ref()
                        .is_some_and(|otherwise| Self::contains_disallowed(otherwise))
            }
            StructuredStatement::Block { statements, .. } => {
                statements.iter().any(Self::contains_disallowed)
            }
            _ => false,
        }
    }

    fn same_tail(left: &[StructuredStatement], right: &[StructuredStatement]) -> bool {
        if left.len() != right.len() {
            return false;
        }

        for index in 0..left.len() {
            if !StructuredEqualityLocal::same_statement(&left[index], &right[index]) {
                return false;
            }
        }

        true
    }

    fn count_breaks_slice(statements: &[StructuredStatement]) -> usize {
        statements.iter().map(Self::count_breaks).sum()
    }

    fn count_breaks(statement: &StructuredStatement) -> usize {
        match statement {
            StructuredStatement::Break { .. } => 1,
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::count_breaks(then)
                    + otherwise
                        .as_ref()
                        .map(|otherwise| Self::count_breaks(otherwise))
                        .unwrap_or(0)
            }
            StructuredStatement::Block { statements, .. } => Self::count_breaks_slice(statements),
            _ => 0,
        }
    }

    /// 列表级 `goto L` 已经是回边。体里还可以有跳回 L 的 goto，
    /// 以及已经收好的内层循环。那些 goto 变成 continue。
    /// 体里若有属于外层的 continue/break、别的标签或跳走的 goto，不包。
    fn try_build_header_cycle(
        body: &[StructuredStatement],
        header: &str,
        evidence: &EvidenceSet,
        replacement: &mut Vec<StructuredStatement>,
    ) -> bool {
        replacement.clear();
        if body.is_empty() || body.len() > MAXIMUM_HEADER_CYCLE_STATEMENTS {
            return false;
        }

        let has_header_goto = body
            .iter()
            .any(|statement| Self::targets_header(statement, header));
        let has_nested_loop = body.iter().any(Self::is_nested_loop);
        if !has_header_goto && !has_nested_loop && body.len() <= 24 {
            return false;
        }

        if body
            .iter()
            .any(|statement| Self::rejects_header_cycle(statement, header))
        {
            return false;
        }

        if !has_header_goto
            && StructuredContinuation::always_transfers(&StructuredStatementFactory::block(
                body.iter().cloned(),
            ))
        {
            return false;
        }

        let rewritten: Vec<StructuredStatement> = body
            .iter()
            .map(|statement| Self::rewrite_header_goto(statement, header))
            .collect();
        *replacement = vec![Self::while_true(
            StructuredStatementFactory::block(rewritten),
            evidence,
        )];
        true
    }

    fn is_nested_loop(statement: &StructuredStatement) -> bool {
        match statement {
            StructuredStatement::While { .. }
            | StructuredStatement::DoWhile { .. }
            | StructuredStatement::For { .. } => true,
            StructuredStatement::Block { statements, .. } => {
                statements.iter().any(Self::is_nested_loop)
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::is_nested_loop(then)
                    || otherwise
                        .as_ref()
                        .is_some_and(|otherwise| Self::is_nested_loop(otherwise))
            }
            _ => false,
        }
    }

    fn targets_header(statement: &StructuredStatement, header: &str) -> bool {
        let mut targets: HashSet<String> = HashSet::new();
        Self::collect_targets(statement, &mut targets);
        targets.contains(header)
    }

    fn rejects_header_cycle(statement: &StructuredStatement, header: &str) -> bool {
        match statement {
            StructuredStatement::Label { .. }
            | StructuredStatement::Switch { .. }
            | StructuredStatement::Try { .. }
            | StructuredStatement::Using { .. }
            | StructuredStatement::ForEach { .. }
            | StructuredStatement::Break { .. }
            | StructuredStatement::Continue { .. } => true,
            StructuredStatement::Goto { target_label, .. } => &**target_label != header,
            StructuredStatement::While { .. }
            | StructuredStatement::DoWhile { .. }
            | StructuredStatement::For { .. } => Self::targets_header(statement, header),
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::rejects_header_cycle(then, header)
                    || otherwise
                        .as_ref()
                        .is_some_and(|otherwise| Self::rejects_header_cycle(otherwise, header))
            }
            StructuredStatement::Block { statements, .. } => statements
                .iter()
                .any(|item| Self::rejects_header_cycle(item, header)),
            _ => false,
        }
    }

    fn rewrite_header_goto(statement: &StructuredStatement, header: &str) -> StructuredStatement {
        match statement {
            StructuredStatement::Goto {
                target_label,
                evidence,
            } if &**target_label == header => StructuredStatement::Continue {
                evidence: evidence.clone(),
            },
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::rewrite_header_block(then, header)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::rewrite_header_block(otherwise, header))),
                evidence: evidence.clone(),
            },
            StructuredStatement::Block { .. } => Self::rewrite_header_block(statement, header),
            _ => statement.clone(),
        }
    }

    fn rewrite_header_block(block: &StructuredStatement, header: &str) -> StructuredStatement {
        StructuredStatementFactory::block(
            statements_of(block)
                .iter()
                .map(|item| Self::rewrite_header_goto(item, header)),
        )
    }

    fn collect_targets(statement: &StructuredStatement, targets: &mut HashSet<String>) {
        match statement {
            StructuredStatement::Goto { target_label, .. } => {
                targets.insert(target_label.to_string());
            }
            StructuredStatement::Block { statements, .. } => {
                for item in statements.iter() {
                    Self::collect_targets(item, targets);
                }
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::collect_targets(then, targets);
                if let Some(otherwise) = otherwise {
                    Self::collect_targets(otherwise, targets);
                }
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. } => {
                Self::collect_targets(body, targets);
            }
            _ => {}
        }
    }

    fn while_true(body: StructuredStatement, evidence: &EvidenceSet) -> StructuredStatement {
        StructuredStatement::While {
            condition: Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::Bool(true),
                    written_to_register: false,
                },
                ty: TypeConstraint::Integer {
                    width: 1,
                    signedness: Signedness::Unsigned,
                    evidence: evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                },
                evidence: evidence.clone(),
            }),
            body: Box::new(body),
            evidence: evidence.clone(),
        }
    }
}

/// 块内语句切片；非 Block 按空片处理，本趟调用点恒为块（C# 强类型 Block 形参）。
fn statements_of(statement: &StructuredStatement) -> &[StructuredStatement] {
    match statement {
        StructuredStatement::Block { statements, .. } => statements,
        _ => &[],
    }
}

fn statement_type_name(statement: &StructuredStatement) -> &'static str {
    match statement {
        StructuredStatement::Semantic { .. } => "Semantic",
        StructuredStatement::Block { .. } => "Block",
        StructuredStatement::If { .. } => "If",
        StructuredStatement::While { .. } => "While",
        StructuredStatement::DoWhile { .. } => "DoWhile",
        StructuredStatement::For { .. } => "For",
        StructuredStatement::ForEach { .. } => "ForEach",
        StructuredStatement::Using { .. } => "Using",
        StructuredStatement::Break { .. } => "Break",
        StructuredStatement::Continue { .. } => "Continue",
        StructuredStatement::Label { .. } => "Label",
        StructuredStatement::Goto { .. } => "Goto",
        StructuredStatement::GotoCase { .. } => "GotoCase",
        StructuredStatement::SwitchCase { .. } => "SwitchCase",
        StructuredStatement::Switch { .. } => "Switch",
        StructuredStatement::Try { .. } => "Try",
    }
}

#[allow(dead_code)] // 同上：env 诊断移植未接线
fn expression_kind_name(kind: &SemanticExpressionKind) -> &'static str {
    match kind {
        SemanticExpressionKind::Constant { .. } => "Constant",
        SemanticExpressionKind::Parameter { .. } => "Parameter",
        SemanticExpressionKind::Local { .. } => "Local",
        SemanticExpressionKind::Binary { .. } => "Binary",
        SemanticExpressionKind::Unary { .. } => "Unary",
        SemanticExpressionKind::Call { .. } => "Call",
        SemanticExpressionKind::Field { .. } => "Field",
        SemanticExpressionKind::ArrayElement { .. } => "ArrayElement",
        SemanticExpressionKind::StackAlloc { .. } => "StackAlloc",
        SemanticExpressionKind::Dereference { .. } => "Dereference",
        SemanticExpressionKind::AddressOf { .. } => "AddressOf",
        SemanticExpressionKind::NewObject { .. } => "NewObject",
        SemanticExpressionKind::NewArray { .. } => "NewArray",
        SemanticExpressionKind::Lambda { .. } => "Lambda",
        SemanticExpressionKind::Await { .. } => "Await",
        SemanticExpressionKind::RuntimeIntrinsic { .. } => "RuntimeIntrinsic",
        SemanticExpressionKind::Unknown { .. } => "Unknown",
    }
}
