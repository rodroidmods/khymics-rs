//! Port of `Khymics.Decompiler/Structuring/SwitchArmInliningPass.cs` (1125 lines):
//! 把只被同一张 switch 引用的标签体收进 case。
//!
//! 归约失败退回显式控制流时，jump table 先发成 `case N: goto BN;`，
//! 真正的臂在后面单独一块标签里。源码形状是 C# 的多标签 case：
//! `case 0: case 1: 体`，不是每人一条 goto。
//!
//! 只在「所有 `goto L` 都来自这张 switch 的 case/default」时才收。
//! 循环 miss、switch 之后的共享收尾仍留在原处——那些标签还有表外入口。
//! 体若落到下一个标签，补 `goto` 保住贯穿；同一轮不收那个标签，
//! 下一轮再看——避免先删标签、case 里还留着悬空 goto。
//! 所有 goto 都在这张表里的标签（包括 `if (c) goto L`）也会被收进对应 case。
//!
//! 判据只看 goto 次数和是否落在同一 switch 里，跟 Unity / metadata / 脚本无关。

use std::cell::RefCell;
use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticStatement, SemanticStatementKind,
};

use super::structured_ast::{CatchClause, StructuredStatement};
use super::structured_blocks::StructuredBlocks;
use super::structured_continuation::StructuredContinuation;
use super::structured_jump_scopes::{FreeJumps, JumpScope, StructuredRewrite};
use super::structured_statement_factory::StructuredStatementFactory;
use super::structured_try_scope::StructuredTryScope;
use super::structuring_options::{
    IControlFlowRewrite, IStructuredResugaringPass, StructuredResugaringContext,
};

/// C# `SwitchArmInliningPass : IControlFlowRewrite`。
pub struct SwitchArmInliningPass;

/// 标签所在的块就是某个 case / default 的体：掉出块尾等于 `break`。
/// 标签在方法体最外层：掉出块尾等于方法结束（`return`）。别处掉出块尾的去向不明，不能内联。
/// 方法返回 void：最外层掉出块尾才能写成不带值的 `return;`。
#[derive(Clone)]
struct LabelSite {
    parent: StructuredStatement,
    index: usize,
    in_switch_case: bool,
    top_level: bool,
    returns_void: bool,
}

impl IStructuredResugaringPass for SwitchArmInliningPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        // NOTE(port): C# `StructuredDuplicationBudget.For(context, body)` 以
        // ConditionalWeakTable 按 context 缓存同一份预算（跨趟累计）；Rust
        // `StructuredResugaringContext` 无预算槽，此处每次 Rewrite 按入参体
        // 新建一份（基线/额度公式与 TrySpend 记账与 C# 一致）。补 context 槽后
        // 改回按 context 缓存。详见 `DuplicationBudgetLocal`。
        let mut budget = DuplicationBudgetLocal::for_context(context, &body);
        let mut current = StructuredBlocks::flatten(&body);
        for _step in 0..8 {
            let mut counts: IndexMap<Arc<str>, i32> = IndexMap::new();
            Self::collect_goto_counts(&current, &mut counts);
            let mut labels: IndexMap<Arc<str>, LabelSite> = IndexMap::new();
            Self::collect_labels(
                &current,
                &mut labels,
                false,
                true,
                StructuredStatementFactory::is_void(&context.semantic.return_type),
            );
            let mut inlined: HashSet<Arc<str>> = HashSet::new();
            let mut rewritten =
                Self::rewrite_block(&current, &counts, &labels, &mut inlined, &mut budget);
            rewritten =
                Self::inline_unique_gotos(rewritten, &counts, &labels, &mut inlined, &mut budget);
            if inlined.is_empty() {
                return Box::new(rewritten);
            }

            let mut leftover: IndexMap<Arc<str>, i32> = IndexMap::new();
            Self::collect_goto_counts(&rewritten, &mut leftover);
            inlined.retain(|name| !leftover.contains_key(name));
            if inlined.is_empty() {
                return Box::new(rewritten);
            }

            current = Self::drop_inlined_ranges(&rewritten, &inlined);
        }

        Box::new(current)
    }
}

impl IControlFlowRewrite for SwitchArmInliningPass {}

impl SwitchArmInliningPass {
    fn collect_goto_counts(statement: &StructuredStatement, counts: &mut IndexMap<Arc<str>, i32>) {
        if let StructuredStatement::Goto { target_label, .. } = statement {
            let entry = counts.entry(target_label.clone()).or_insert(0);
            *entry += 1;
            return;
        }

        if let StructuredStatement::Block { statements, .. } = statement {
            for child in statements.iter() {
                Self::collect_goto_counts(child, counts);
            }

            return;
        }

        for child in StructuredBlocks::children(statement) {
            Self::collect_goto_counts(&child, counts);
        }
    }

    fn collect_labels(
        block: &StructuredStatement,
        labels: &mut IndexMap<Arc<str>, LabelSite>,
        in_switch_case: bool,
        top_level: bool,
        returns_void: bool,
    ) {
        for (index, statement) in statements_of(block).iter().enumerate() {
            if let StructuredStatement::Label { name, .. } = statement {
                labels.insert(
                    name.clone(),
                    LabelSite {
                        parent: block.clone(),
                        index,
                        in_switch_case,
                        top_level,
                        returns_void,
                    },
                );
            }

            Self::collect_labels_nested(statement, labels);
        }
    }

    fn collect_labels_nested(
        statement: &StructuredStatement,
        labels: &mut IndexMap<Arc<str>, LabelSite>,
    ) {
        if matches!(statement, StructuredStatement::Switch { .. }) {
            for item in switch_cases_of(statement) {
                Self::collect_labels(case_body_of(item), labels, true, false, false);
            }

            Self::collect_labels(switch_default_of(statement), labels, true, false, false);
            return;
        }

        for child in StructuredBlocks::children(statement) {
            Self::collect_labels(&child, labels, false, false, false);
        }
    }

    fn rewrite_block(
        block: &StructuredStatement,
        counts: &IndexMap<Arc<str>, i32>,
        labels: &IndexMap<Arc<str>, LabelSite>,
        inlined: &mut HashSet<Arc<str>>,
        budget: &mut DuplicationBudgetLocal,
    ) -> StructuredStatement {
        let flattened = StructuredBlocks::flatten(block);
        let statements: Vec<StructuredStatement> = statements_of(&flattened).to_vec();
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        let scope = BlockJumpScope::new(&statements);
        let mut index: usize = 0;
        while index < statements.len() {
            let look = StructuredContinuation::next_visible(&statements, index as i32);
            let upcoming: Option<&StructuredStatement> =
                if look >= 0 && (look as usize) < statements.len() {
                    Some(&statements[look as usize])
                } else {
                    None
                };
            let join: Option<Arc<str>> = match upcoming {
                Some(StructuredStatement::Label { name, .. }) => Some(name.clone()),
                _ => None,
            };
            let trampoline: Option<Arc<str>> = match upcoming {
                Some(StructuredStatement::Goto { target_label, .. }) => Some(target_label.clone()),
                _ => None,
            };
            let rewritten = Self::rewrite_statement(
                &statements[index],
                counts,
                labels,
                inlined,
                budget,
                join.as_deref(),
                trampoline.as_deref(),
                Some(&scope),
            );
            if matches!(rewritten, StructuredStatement::Switch { .. })
                && let Some(target) = &trampoline
                && inlined.contains(&**target)
                && let Some(site) = labels.get(&**target)
                && let Some(exit) = Self::trampoline_exit(site)
                && scope.same_as_block(target, FreeJumps::of(&exit))
            {
                output.push(rewritten);
                output.push(exit);
                index += 2;
                continue;
            }

            output.push(rewritten);
            index += 1;
        }

        StructuredStatementFactory::block(output)
    }

    fn rewrite_statement(
        statement: &StructuredStatement,
        counts: &IndexMap<Arc<str>, i32>,
        labels: &IndexMap<Arc<str>, LabelSite>,
        inlined: &mut HashSet<Arc<str>>,
        budget: &mut DuplicationBudgetLocal,
        join_label: Option<&str>,
        trampoline: Option<&str>,
        container: Option<&BlockJumpScope>,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => {
                Self::rewrite_block(statement, counts, labels, inlined, budget)
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::rewrite_block(then, counts, labels, inlined, budget)),
                otherwise: otherwise.as_ref().map(|otherwise| {
                    Box::new(Self::rewrite_block(
                        otherwise, counts, labels, inlined, budget,
                    ))
                }),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::rewrite_block(body, counts, labels, inlined, budget)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::rewrite_block(body, counts, labels, inlined, budget)),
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
                body: Box::new(Self::rewrite_block(body, counts, labels, inlined, budget)),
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
                body: Box::new(Self::rewrite_block(body, counts, labels, inlined, budget)),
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
                body: Box::new(Self::rewrite_block(body, counts, labels, inlined, budget)),
                evidence: evidence.clone(),
                is_lock: *is_lock,
            },
            StructuredStatement::Switch { .. } => match container {
                Some(container) => Self::inline_switch(
                    statement, counts, labels, inlined, budget, join_label, trampoline, container,
                ),
                None => {
                    // C# `container ?? new BlockJumpScope([selection])`
                    let fallback_scope = BlockJumpScope::new(&[statement.clone()]);
                    Self::inline_switch(
                        statement,
                        counts,
                        labels,
                        inlined,
                        budget,
                        join_label,
                        trampoline,
                        &fallback_scope,
                    )
                }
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
                body: Box::new(Self::rewrite_block(body, counts, labels, inlined, budget)),
                handler: Box::new(Self::rewrite_block(
                    handler, counts, labels, inlined, budget,
                )),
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
                            .map(|clause| CatchClause {
                                body: Box::new(Self::rewrite_block(
                                    &clause.body,
                                    counts,
                                    labels,
                                    inlined,
                                    budget,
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
                    Box::new(Self::rewrite_block(
                        finally_block,
                        counts,
                        labels,
                        inlined,
                        budget,
                    ))
                }),
                is_fault: *is_fault,
            },
            _ => statement.clone(),
        }
    }

    fn inline_switch(
        selection: &StructuredStatement,
        counts: &IndexMap<Arc<str>, i32>,
        labels: &IndexMap<Arc<str>, LabelSite>,
        inlined: &mut HashSet<Arc<str>>,
        budget: &mut DuplicationBudgetLocal,
        join_label: Option<&str>,
        trampoline: Option<&str>,
        container: &BlockJumpScope,
    ) -> StructuredStatement {
        let mut cases: Vec<StructuredStatement> = switch_cases_of(selection)
            .iter()
            .map(|item| {
                make_case(
                    item,
                    Self::rewrite_block(case_body_of(item), counts, labels, inlined, budget),
                )
            })
            .collect();
        let mut default_body = Self::rewrite_block(
            switch_default_of(selection),
            counts,
            labels,
            inlined,
            budget,
        );
        let mut blocked: HashSet<Arc<str>> = HashSet::new();
        let arms = CaseJumpScope::new(selection, container);
        Self::merge_exclusive_goto_groups(
            &mut cases,
            &mut default_body,
            counts,
            labels,
            inlined,
            join_label,
            trampoline,
            &mut blocked,
            &arms,
        );
        Self::inline_switch_private_gotos(
            &mut cases,
            &mut default_body,
            counts,
            labels,
            inlined,
            budget,
            join_label,
            trampoline,
            &mut blocked,
            &arms,
        );
        make_switch(selection, cases, default_body)
    }

    fn merge_exclusive_goto_groups(
        cases: &mut Vec<StructuredStatement>,
        default_body: &mut StructuredStatement,
        counts: &IndexMap<Arc<str>, i32>,
        labels: &IndexMap<Arc<str>, LabelSite>,
        inlined: &mut HashSet<Arc<str>>,
        join_label: Option<&str>,
        trampoline: Option<&str>,
        blocked: &mut HashSet<Arc<str>>,
        arms: &CaseJumpScope,
    ) {
        let mut groups: IndexMap<Arc<str>, Vec<usize>> = IndexMap::new();
        for index in 0..cases.len() {
            if let Some(target) = Self::try_sole_goto(case_body_of(&cases[index])) {
                groups.entry(target).or_default().push(index);
            }
        }

        let default_goto = Self::try_sole_goto(default_body);
        if let Some(only_default) = &default_goto
            && !groups.contains_key(&**only_default)
        {
            groups.insert(only_default.clone(), Vec::new());
        }

        let mut remove: HashSet<usize> = HashSet::new();
        for (target, members) in groups.iter() {
            let default_extra: i32 = if default_goto.as_deref() == Some(&**target) {
                1
            } else {
                0
            };
            let extra: i32 = default_extra + if trampoline == Some(&**target) { 1 } else { 0 };
            if blocked.contains(&**target)
                || (members.len() as i32) + extra == 0
                || counts.get(&**target).is_none()
                || counts[&**target] != (members.len() as i32) + extra
            {
                continue;
            }

            if Self::is_switch_join(
                target,
                join_label,
                default_goto.as_deref(),
                default_body,
                trampoline,
            ) || Self::is_after_switch_join(
                target,
                join_label,
                default_goto.as_deref(),
                default_body,
                trampoline,
                labels,
            ) {
                if Self::is_switch_join(
                    target,
                    join_label,
                    default_goto.as_deref(),
                    default_body,
                    trampoline,
                ) {
                    Self::group_cases(
                        cases,
                        members,
                        default_extra == 1,
                        default_body,
                        &mut remove,
                        None,
                    );
                }

                continue;
            }

            let Some(site) = labels.get(&**target) else {
                continue;
            };
            if Self::is_orphaned_switch_tail(site) {
                continue;
            }

            let mut taken = Self::take_until_label(&site.parent, site.index + 1);
            if !Self::preserve_fallthrough(&mut taken, site)
                || taken.is_empty()
                || Self::contains_goto_to(&taken, target)
                || !arms.label_matches_case(target, FreeJumps::of_statements(taken.iter()))
            {
                continue;
            }

            if let StructuredStatement::Goto { target_label, .. } =
                taken.last().expect("checked Count == 0 above")
            {
                blocked.insert(target_label.clone());
            }

            inlined.insert(target.clone());
            let body = StructuredStatementFactory::block(taken);
            if members.is_empty() {
                *default_body = body;
                continue;
            }

            Self::group_cases(
                cases,
                members,
                default_extra == 1,
                default_body,
                &mut remove,
                Some(body),
            );
        }

        if remove.is_empty() {
            return;
        }

        let mut index: i32 = cases.len() as i32 - 1;
        while index >= 0 {
            if remove.contains(&(index as usize)) {
                cases.remove(index as usize);
            }
            index -= 1;
        }
    }

    /// 标签的所有 goto 都在这张 switch 里（包括 case 体中间的 `if (c) goto L`）
    /// 时，把 L 的体复制进每一处 goto。只跑一条 case，求值次数不变；
    /// 贯穿到下一个标签的 goto 本轮不收，留给下一轮，避免先删标签再留下悬空跳转。
    fn inline_switch_private_gotos(
        cases: &mut Vec<StructuredStatement>,
        default_body: &mut StructuredStatement,
        counts: &IndexMap<Arc<str>, i32>,
        labels: &IndexMap<Arc<str>, LabelSite>,
        inlined: &mut HashSet<Arc<str>>,
        budget: &mut DuplicationBudgetLocal,
        join_label: Option<&str>,
        trampoline: Option<&str>,
        blocked: &mut HashSet<Arc<str>>,
        arms: &CaseJumpScope,
    ) {
        for _step in 0..8 {
            let mut inside: IndexMap<Arc<str>, i32> = IndexMap::new();
            for item in cases.iter() {
                Self::collect_goto_counts(case_body_of(item), &mut inside);
            }

            Self::collect_goto_counts(default_body, &mut inside);
            if let Some(pad) = trampoline {
                let entry = inside.entry(Arc::from(pad)).or_insert(0);
                *entry += 1;
            }
            let default_goto = Self::try_sole_goto(default_body);
            let mut progressed = false;
            let targets: Vec<(Arc<str>, i32)> =
                inside.iter().map(|(k, v)| (k.clone(), *v)).collect();
            for (target, local) in targets {
                let Some(global) = counts.get(&*target).copied() else {
                    continue;
                };
                if inlined.contains(&*target)
                    || blocked.contains(&*target)
                    || Self::is_switch_join(
                        &target,
                        join_label,
                        default_goto.as_deref(),
                        default_body,
                        trampoline,
                    )
                    || Self::is_after_switch_join(
                        &target,
                        join_label,
                        default_goto.as_deref(),
                        default_body,
                        trampoline,
                        labels,
                    )
                    || local != global
                {
                    continue;
                }
                let Some(site) = labels.get(&*target) else {
                    continue;
                };
                if Self::is_orphaned_switch_tail(site) {
                    continue;
                }

                let mut taken = Self::take_until_label(&site.parent, site.index + 1);
                let free: FreeJumps;
                if !Self::preserve_fallthrough(&mut taken, site)
                    || taken.is_empty()
                    || Self::contains_goto_to(&taken, &target)
                {
                    continue;
                }
                free = FreeJumps::of_statements(taken.iter());
                if !arms.label_matches_case(&target, free) {
                    continue;
                }

                // 每处 goto 抄一份、原处随后删掉：净增长超出本方法的累计额度就留着 goto。
                let size: i32 = taken.iter().map(DuplicationBudgetLocal::count).sum();
                if !budget.try_spend((local - 1) * size - local - 1) {
                    continue;
                }

                if let StructuredStatement::Goto { target_label, .. } =
                    taken.last().expect("checked Count == 0 above")
                {
                    blocked.insert(target_label.clone());
                }

                // break / continue 只在 case 顶层（不在内层循环 / switch / finally 里）才跟标签处同义；
                // 别处的 goto 留着，标签随之保留。
                let replacement = StructuredStatementFactory::block(taken.clone());
                for case_index in 0..cases.len() {
                    let new_body = Self::replace_goto(
                        case_body_of(&cases[case_index]),
                        &target,
                        &replacement,
                        free,
                    );
                    cases[case_index] = make_case(&cases[case_index].clone(), new_body);
                }

                let new_default_body =
                    Self::replace_goto(default_body, &target, &replacement, free);
                *default_body = new_default_body;
                inlined.insert(target.clone());
                progressed = true;
                break;
            }

            if !progressed {
                return;
            }
        }
    }

    /// 把 `goto target` 换成 `replacement`。替换体里的自由 break / continue
    /// 只在 goto 跟 `block` 顶层同属一层时才换，否则留着 goto。
    fn replace_goto(
        block: &StructuredStatement,
        target: &str,
        replacement: &StructuredStatement,
        free: FreeJumps,
    ) -> StructuredStatement {
        let marker = fresh_marker();
        Self::replace_goto_scoped(
            block,
            target,
            replacement,
            free,
            JumpScope::root(Some(marker)),
            JumpScope::root(Some(marker)),
        )
    }

    fn replace_goto_scoped(
        block: &StructuredStatement,
        target: &str,
        replacement: &StructuredStatement,
        free: FreeJumps,
        origin: JumpScope,
        scope: JumpScope,
    ) -> StructuredStatement {
        let mut output: Vec<StructuredStatement> = Vec::new();
        for statement in statements_of(block).iter() {
            if let StructuredStatement::Goto { target_label, .. } = statement
                && &**target_label == target
            {
                if free.same_meaning(origin, scope) {
                    output.extend(statements_of(replacement).iter().cloned());
                } else {
                    output.push(statement.clone());
                }

                continue;
            }

            output.push(if matches!(statement, StructuredStatement::Block { .. }) {
                Self::replace_goto_scoped(statement, target, replacement, free, origin, scope)
            } else {
                StructuredRewrite::map_children(statement, scope, &|child, inner| {
                    Self::replace_goto_scoped(child, target, replacement, free, origin, inner)
                })
            });
        }

        StructuredStatementFactory::block(output)
    }

    /// 方法里只有一处 `goto L` 的标签：体复制到那一处。
    /// 这是表私有内联的退化——不要求 goto 在 switch 里。
    /// 紧跟 switch 的标签不收，避免把汇合收尾抄进唯一的 miss/default。
    fn inline_unique_gotos(
        body: StructuredStatement,
        counts: &IndexMap<Arc<str>, i32>,
        labels: &IndexMap<Arc<str>, LabelSite>,
        inlined: &mut HashSet<Arc<str>>,
        budget: &mut DuplicationBudgetLocal,
    ) -> StructuredStatement {
        let targets: Vec<(Arc<str>, i32)> = counts.iter().map(|(k, v)| (k.clone(), *v)).collect();
        for (target, refs) in targets {
            if refs != 1 || inlined.contains(&*target) {
                continue;
            }
            let Some(site) = labels.get(&*target) else {
                continue;
            };
            if Self::is_label_after_switch(site)
                || Self::is_after_a_switch_join(site)
                || Self::is_orphaned_switch_tail(site)
            {
                continue;
            }

            let mut taken = Self::take_until_label(&site.parent, site.index + 1);
            // 循环自己的出口不抄——除非标签体只是一句不会抛的 return：那句 goto 就是这句 return，换过去一句都不多，
            // 后面认「入口已测的 do-while」/ for 的几趟要的正是循环里的 `if (i <= 0) return;`（g2 CoinsScreen.StepGemParticles：
            // 循环裹在两层守卫里，出口留成 goto 之后倒着数的 for 收不回来，成了 `while (true) { …; if (index <= 0) break; count = index; }`）。
            if Self::is_loop_exit(site, &target) && !Self::is_trivial_return(&taken) {
                continue;
            }

            if !Self::preserve_fallthrough(&mut taken, site)
                || taken.is_empty()
                || Self::contains_goto_to(&taken, &target)
                || !Self::same_jumps_at_unique_goto(
                    &body,
                    &target,
                    FreeJumps::of_statements(taken.iter()),
                )
                || StructuredTryScope::copy_enters_try(&body, &target, &taken)
            {
                continue;
            }

            // 前一句会落进标签时原处删不掉（见 DropInlinedRanges），这是一份净增的拷贝，
            // 要占本方法的累计抄写额度。
            let kept = !Self::previous_transfers(&statements_of(&site.parent)[..site.index]);
            if kept {
                let growth: i32 = taken.iter().map(DuplicationBudgetLocal::count).sum::<i32>() - 1;
                if !budget.try_spend(growth) {
                    continue;
                }
            }

            inlined.insert(target.clone());
            let replacement = StructuredStatementFactory::block(taken);
            return Self::replace_goto(
                &body,
                &target,
                &replacement,
                FreeJumps {
                    break_: false,
                    continue_: false,
                },
            );
        }

        body
    }

    /// 标签体只有一句 return，返回的是空、局部、形参或常数：照抄一份不多一句、也不会抛。
    fn is_trivial_return(taken: &[StructuredStatement]) -> bool {
        if taken.len() != 1 {
            return false;
        }
        let StructuredStatement::Semantic { statement, .. } = &taken[0] else {
            return false;
        };
        match &statement.kind {
            SemanticStatementKind::Return { value: None } => true,
            SemanticStatementKind::Return { value: Some(value) } => matches!(
                value.kind,
                SemanticExpressionKind::Local { .. }
                    | SemanticExpressionKind::Parameter { .. }
                    | SemanticExpressionKind::Constant { .. }
            ),
            _ => false,
        }
    }

    /// 标签体里的自由 break / continue 搬到唯一那处 goto 仍落到同一个循环 / switch（同一棵树里比）。
    fn same_jumps_at_unique_goto(
        body: &StructuredStatement,
        target: &str,
        free: FreeJumps,
    ) -> bool {
        if !free.any() {
            return true;
        }

        let root = JumpScope::root(None);
        let labels = JumpScope::labels(body, root);
        let Some(origin) = labels.get(target) else {
            return false;
        };
        let sites = JumpScope::goto_sites(body, root, target);
        sites.len() == 1 && free.same_meaning(*origin, sites[0])
    }

    fn is_label_after_switch(site: &LabelSite) -> bool {
        let statements = statements_of(&site.parent);
        let previous = StructuredContinuation::previous_visible(statements, site.index as i32);
        previous >= 0
            && matches!(
                statements[previous as usize],
                StructuredStatement::Switch { .. }
            )
    }

    /// 标签紧跟在一个循环后面、goto 就在这个循环里：这处 goto 是循环出口（等同 break），标签体是循环后面的收尾，交给循环成形。
    /// 抄进循环里，收尾就成了循环里的一段 return，计数循环收不成 for（bdg BrickModel.RefreshBricks：前一句是只经 goto / return 离开的
    /// `while (true)`，标签只由 goto 到达，收尾被抄进了 `if (key == 3)` 里）。与 `IsLabelAfterSwitch` 同理。
    fn is_loop_exit(site: &LabelSite, target: &str) -> bool {
        let statements = statements_of(&site.parent);
        let previous = StructuredContinuation::previous_visible(statements, site.index as i32);
        previous >= 0 && Self::ends_in_loop_leaving_to(&statements[previous as usize], target, 0)
    }

    /// 这一句的末尾是一个里面有 `goto L` 的循环：循环本身，或者 if 的某一臂 / 块的最后一句是这样的——循环出了那一臂就到 if 后面，
    /// 落到的还是 L（g3 MenuShop.RefreshShop：守卫 `if (n >= 1) { …; while (true) { …; goto B55 } } B55:`，
    /// 循环裹在守卫里，标签前一句是那个 if。只认「前一句就是循环」时整个方法余下的八百句被抄进了循环体，计数循环收不成 for）。
    fn ends_in_loop_leaving_to(statement: &StructuredStatement, target: &str, depth: i32) -> bool {
        depth < 8
            && match statement {
                StructuredStatement::While { .. }
                | StructuredStatement::DoWhile { .. }
                | StructuredStatement::For { .. }
                | StructuredStatement::ForEach { .. } => {
                    Self::contains_goto_to(std::slice::from_ref(statement), target)
                }
                StructuredStatement::If {
                    then, otherwise, ..
                } => {
                    Self::ends_in_loop_leaving_to(then, target, depth + 1)
                        || otherwise.as_ref().is_some_and(|otherwise| {
                            Self::ends_in_loop_leaving_to(otherwise, target, depth + 1)
                        })
                }
                StructuredStatement::Block { statements, .. } => {
                    let last = StructuredContinuation::previous_visible(
                        statements,
                        statements.len() as i32,
                    );
                    last >= 0
                        && Self::ends_in_loop_leaving_to(
                            &statements[last as usize],
                            target,
                            depth + 1,
                        )
                }
                _ => false,
            }
    }

    fn trampoline_exit(site: &LabelSite) -> Option<StructuredStatement> {
        let mut taken = Self::take_until_label(&site.parent, site.index + 1);
        if Self::preserve_fallthrough(&mut taken, site)
            && !taken.is_empty()
            && Self::is_jump(&taken[taken.len() - 1])
        {
            Some(taken[taken.len() - 1].clone())
        } else {
            None
        }
    }

    /// 汇合后面的中途标签是同一份共享收尾的第二入口。表私有次数会变成
    /// 「所有 goto 都在 switch 里」，但不能整段抄进去——源码只有一份尾巴。
    fn is_after_switch_join(
        target: &str,
        join_label: Option<&str>,
        default_goto: Option<&str>,
        default_body: &StructuredStatement,
        trampoline: Option<&str>,
        labels: &IndexMap<Arc<str>, LabelSite>,
    ) -> bool {
        let Some(join_label) = join_label else {
            return false;
        };
        if !Self::is_switch_join(
            join_label,
            Some(join_label),
            default_goto,
            default_body,
            trampoline,
        ) {
            return false;
        }
        let (Some(site), Some(join)) = (labels.get(target), labels.get(join_label)) else {
            return false;
        };
        Self::is_fallthrough_from_join(join, site)
    }

    fn is_after_a_switch_join(site: &LabelSite) -> bool {
        let statements = statements_of(&site.parent);
        let mut last_switch: i32 = -1;
        let mut first_label: i32 = -1;
        for index in 0..site.index {
            let statement = &statements[index];
            if StructuredContinuation::is_invisible(statement) {
                continue;
            }

            if matches!(statement, StructuredStatement::Switch { .. }) {
                last_switch = index as i32;
                first_label = -1;
                continue;
            }

            if last_switch >= 0
                && matches!(statement, StructuredStatement::Label { .. })
                && first_label < 0
            {
                first_label = index as i32;
            }
        }

        first_label >= 0
            && (first_label as usize) < site.index
            && Self::is_fallthrough_from_join(
                &LabelSite {
                    parent: site.parent.clone(),
                    index: first_label as usize,
                    in_switch_case: false,
                    top_level: false,
                    returns_void: false,
                },
                site,
            )
    }

    /// 汇合标签被清掉之后，switch 和中途标签之间还留着未加标签的收尾。
    /// 那个中途标签看起来像「表后第一枚标签」，其实是第二入口，不能抄进 case。
    fn is_orphaned_switch_tail(site: &LabelSite) -> bool {
        let statements = statements_of(&site.parent);
        let mut saw_body = false;
        let mut index: i32 = site.index as i32 - 1;
        while index >= 0 {
            let statement = &statements[index as usize];
            if StructuredContinuation::is_invisible(statement) {
                index -= 1;
                continue;
            }

            if matches!(statement, StructuredStatement::Label { .. }) {
                return false;
            }

            if matches!(statement, StructuredStatement::Switch { .. }) {
                return saw_body;
            }

            if matches!(statement, StructuredStatement::If { .. })
                || matches!(statement, StructuredStatement::Try { .. })
                || matches!(statement, StructuredStatement::Goto { .. })
                || matches!(
                    statement,
                    StructuredStatement::Semantic { statement, .. }
                        if matches!(
                            statement.kind,
                            SemanticStatementKind::Return { .. }
                                | SemanticStatementKind::Throw { .. }
                        )
                )
            {
                saw_body = true;
            }
            index -= 1;
        }

        false
    }

    /// 汇合标签落到 L 之间没有必走的跳转时，L 是同一份收尾的中途入口。
    /// 汇合自己 `return` 之后的私有出口不是收尾，仍可内联。
    fn is_fallthrough_from_join(join: &LabelSite, target: &LabelSite) -> bool {
        // NOTE(port): C# `ReferenceEquals(join.Parent, target.Parent)`；Rust 侧
        // LabelSite.parent 是值克隆，同源块克隆后值相等。两块内容碰巧全等时
        // 会误判同源（C# 引用比较下不成立）——标签索引同块的要求下风险≈0，
        // 待 LabelSite.parent 改 Arc 身份（Arc::ptr_eq）后收紧。
        if join.parent != target.parent || target.index <= join.index {
            return false;
        }

        let statements = statements_of(&join.parent);
        for index in (join.index + 1)..target.index {
            let statement = &statements[index];
            if matches!(statement, StructuredStatement::Label { .. })
                || StructuredContinuation::is_invisible(statement)
            {
                continue;
            }

            if Self::is_jump(statement)
                || matches!(
                    statement,
                    StructuredStatement::Semantic { statement, .. }
                        if matches!(
                            statement.kind,
                            SemanticStatementKind::Return { .. }
                                | SemanticStatementKind::Throw { .. }
                        )
                )
            {
                return false;
            }
        }

        true
    }

    /// 下一句标签，或下一句 `goto L` 且 default 也落到 L，才是汇合。
    /// 空 default 顺序落入、以及 JoinBreak 已经写成的 `break` 同样算。
    /// 下一句只是某条 case 体（default 另有出口）时照常内联。
    /// 合成 noreturn 终结符发射层不写，认下一句时跳过。
    fn is_switch_join(
        target: &str,
        join_label: Option<&str>,
        _default_goto: Option<&str>,
        default_body: &StructuredStatement,
        trampoline: Option<&str>,
    ) -> bool {
        (join_label == Some(target) || trampoline == Some(target))
            && Self::reaches_join(default_body, target)
    }

    fn reaches_join(body: &StructuredStatement, join: &str) -> bool {
        let statements = statements_of(body);
        statements.is_empty()
            || matches!(
                statements[statements.len() - 1],
                StructuredStatement::Break { .. }
            )
            || matches!(
                &statements[statements.len() - 1],
                StructuredStatement::Goto { target_label, .. }
                    if &**target_label == join
            )
    }

    fn group_cases(
        cases: &mut Vec<StructuredStatement>,
        members: &[usize],
        includes_default: bool,
        default_body: &mut StructuredStatement,
        remove: &mut HashSet<usize>,
        body: Option<StructuredStatement>,
    ) {
        if members.is_empty() {
            return;
        }

        let mut matches: Vec<SemanticExpression> = Vec::new();
        for index in members {
            if let StructuredStatement::SwitchCase {
                matches: case_matches,
                ..
            } = &cases[*index]
            {
                matches.extend(case_matches.iter().cloned());
            }
        }
        let mut evidence = case_evidence_of(&cases[members[0]]);
        for index in members {
            evidence = evidence.union(&case_evidence_of(&cases[*index]));
        }
        let any_includes_default = members
            .iter()
            .any(|index| case_includes_default_of(&cases[*index]));
        let has_body = body.is_some();
        let new_body = body.unwrap_or_else(|| case_body_of(&cases[members[0]]).clone());
        let first = members[0];
        cases[first] = StructuredStatement::SwitchCase {
            matches: Arc::from(matches),
            body: Box::new(new_body),
            evidence,
            includes_default: includes_default || any_includes_default,
        };
        if includes_default && has_body {
            *default_body = StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
        }

        for index in 1..members.len() {
            remove.insert(members[index]);
        }
    }

    fn try_sole_goto(body: &StructuredStatement) -> Option<Arc<str>> {
        let statements = statements_of(body);
        if statements.len() == 1
            && let StructuredStatement::Goto { target_label, .. } = &statements[0]
        {
            Some(target_label.clone())
        } else {
            None
        }
    }

    /// 标签体搬走之后要保住它原来掉出块尾的去向：紧跟的标签补 goto；case 体的块尾是 break；方法体最外层的块尾是方法结束。
    /// 别处（if 臂、循环体）的块尾去向不在这里的视野内，返回 false 表示不能内联——硬补 break 会落在没有 switch 的地方。
    /// 方法结束只在 void 方法里写成 `return;`：非 void 方法里不带值的 return 是 CS0126，写成显式抛出。
    fn preserve_fallthrough(taken: &mut Vec<StructuredStatement>, site: &LabelSite) -> bool {
        if !taken.is_empty() && Self::is_jump(&taken[taken.len() - 1]) {
            return true;
        }

        let parent_statements = statements_of(&site.parent);
        let next = site.index + 1 + taken.len();
        if next < parent_statements.len()
            && let StructuredStatement::Label { name, evidence, .. } = &parent_statements[next]
        {
            taken.push(StructuredStatement::Goto {
                target_label: name.clone(),
                evidence: evidence.clone(),
            });
            return true;
        }

        if site.in_switch_case {
            taken.push(StructuredStatement::Break {
                evidence: site.parent.evidence().clone(),
            });
            return true;
        }

        if site.top_level && next >= parent_statements.len() {
            // 尾句看似走不完（各段都 goto 的 switch）也照补：后面的 JoinBreak 会把段里的 goto 改成
            // break，那时块尾就真能走到了。
            // 非 void 方法的每条路都以 return 值 / throw 收尾，走到这里说明这条路早先已经丢了去向。
            // 同 FallbackStructurer 对缺终结符的块：显式抛出，不编不带值的 return。
            taken.push(if site.returns_void {
                StructuredStatement::Semantic {
                    statement: SemanticStatement {
                        kind: SemanticStatementKind::Return { value: None },
                        evidence: site.parent.evidence().clone(),
                    },
                    evidence: site.parent.evidence().clone(),
                }
            } else {
                let StructuredStatement::Label { name, .. } = &parent_statements[site.index] else {
                    unreachable!("LabelSite.Index 恒指着标签");
                };
                StructuredStatementFactory::failure(
                    &format!("{} 的体落出非 void 方法末尾", &**name),
                    site.parent.evidence(),
                )
            });
            return true;
        }

        false
    }

    fn is_jump(statement: &StructuredStatement) -> bool {
        match statement {
            StructuredStatement::Break { .. }
            | StructuredStatement::Continue { .. }
            | StructuredStatement::Goto { .. } => true,
            StructuredStatement::Semantic { statement, .. } => matches!(
                statement.kind,
                SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. }
            ),
            StructuredStatement::If {
                then,
                otherwise: Some(otherwise),
                ..
            } => {
                let then_statements = statements_of(then);
                let else_statements = statements_of(otherwise);
                !then_statements.is_empty()
                    && Self::is_jump(&then_statements[then_statements.len() - 1])
                    && !else_statements.is_empty()
                    && Self::is_jump(&else_statements[else_statements.len() - 1])
            }
            _ => false,
        }
    }

    fn take_until_label(parent: &StructuredStatement, start: usize) -> Vec<StructuredStatement> {
        let mut taken: Vec<StructuredStatement> = Vec::new();
        let statements = statements_of(parent);
        let mut index = start;
        while index < statements.len() {
            if matches!(statements[index], StructuredStatement::Label { .. }) {
                break;
            }

            taken.push(statements[index].clone());
            index += 1;
        }

        taken
    }

    /// 标签体里（嵌在 if / switch 里）就有跳回它自己的 goto：那是回边，不是尾巴。
    /// 抄进去等于把环展开一圈——体自己套自己，每轮翻倍，而且抄本里的
    /// `goto L` 在标签删掉之后悬空。
    fn contains_goto_to(statements: &[StructuredStatement], target: &str) -> bool {
        let mut counts: IndexMap<Arc<str>, i32> = IndexMap::new();
        for statement in statements {
            Self::collect_goto_counts(statement, &mut counts);
        }

        counts.contains_key(target)
    }

    /// 已内联的标签：前一条若已经跳走，体只由 goto 到达、已复制，整段可删；
    /// 前一条落入这里，则只摘标签、留下体——否则落入点会接到再后面的
    /// 标签上，共享收尾被拧成环。
    /// 体若以回跳到更前面的标签结尾，这段是后置的独立块，不是顺序续流，
    /// 整段仍删，避免落入后再跳回去成环。
    fn drop_inlined_ranges(
        block: &StructuredStatement,
        inlined: &HashSet<Arc<str>>,
    ) -> StructuredStatement {
        let mut output: Vec<StructuredStatement> = Vec::new();
        let mut skip_body = false;
        for statement in statements_of(block).iter() {
            if let StructuredStatement::Label { name, .. } = statement {
                if inlined.contains(&**name) {
                    // 前一句会落进标签时，原处那份照样有人走（标签之前的直落），只去掉标签、体留着。
                    if !skip_body {
                        skip_body = Self::previous_transfers(&output);
                    }

                    continue;
                }

                skip_body = false;
            } else if skip_body {
                continue;
            }

            output.push(Self::drop_inlined_nested(statement, inlined));
        }

        StructuredStatementFactory::block(output)
    }

    /// 标签前最近一句（跳过别的标签）落不出（`StructuredContinuation.CanCompleteNormally`）：标签只能由 goto 进来。
    /// 前面没有语句时标签在块首，块的入口（方法入口、if 臂、case、循环体）会落进来，不算。switch 的臂以 break 收尾是落到 switch 后面，
    /// 不算转移走；只经 return / goto 离开的 `while (true)` 算。
    fn previous_transfers(output: &[StructuredStatement]) -> bool {
        let mut index: i32 = output.len() as i32 - 1;
        while index >= 0 {
            if matches!(output[index as usize], StructuredStatement::Label { .. }) {
                index -= 1;
                continue;
            }

            return !StructuredContinuation::can_complete_normally(&output[index as usize]);
        }

        false
    }

    fn drop_inlined_nested(
        statement: &StructuredStatement,
        inlined: &HashSet<Arc<str>>,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => Self::drop_inlined_ranges(statement, inlined),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::drop_inlined_ranges(then, inlined)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::drop_inlined_ranges(otherwise, inlined))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::drop_inlined_ranges(body, inlined)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::drop_inlined_ranges(body, inlined)),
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
                body: Box::new(Self::drop_inlined_ranges(body, inlined)),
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
                        .map(|item| {
                            make_case(item, Self::drop_inlined_ranges(case_body_of(item), inlined))
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(Self::drop_inlined_ranges(default, inlined)),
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
                body: Box::new(Self::drop_inlined_ranges(body, inlined)),
                handler: Box::new(Self::drop_inlined_ranges(handler, inlined)),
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
}

/// 一个块里各标签处的 break / continue 归属（相对块本身），用到时才算。
struct BlockJumpScope {
    // NOTE(port): C# `marker = new object()` 按引用身份；Rust 用唯一计数
    // token （高位基数避开真实语句地址，JumpScope 只作相等比较）。
    marker: usize,
    statements: Vec<StructuredStatement>,
    labels: RefCell<Option<IndexMap<Arc<str>, JumpScope>>>,
}

impl BlockJumpScope {
    fn new(statements: &[StructuredStatement]) -> Self {
        Self {
            marker: fresh_marker(),
            statements: statements.to_vec(),
            labels: RefCell::new(None),
        }
    }

    /// 原在标签处、带这些自由跳转的代码搬到块顶层（比如紧跟 switch 的位置）仍同义。
    fn same_as_block(&self, label: &str, free: FreeJumps) -> bool {
        if !free.any() {
            return true;
        }
        let mut slot = self.labels.borrow_mut();
        if slot.is_none() {
            *slot = Some(JumpScope::labels(
                &StructuredStatementFactory::block(self.statements.clone()),
                JumpScope::root(Some(self.marker)),
            ));
        }
        let labels = slot.as_ref().expect("filled above");
        labels
            .get(label)
            .is_some_and(|origin| free.same_meaning(*origin, JumpScope::root(Some(self.marker))))
    }
}

/// switch 各臂顶层的 break / continue 归属：break 绑这张 switch，continue 绑 switch 所在块的循环。
/// 标签处必须是同一个归属，标签体（含 PreserveFallthrough 补的 break）才能整段搬进 case。
struct CaseJumpScope<'a> {
    marker: usize,
    labels: RefCell<Option<IndexMap<Arc<str>, JumpScope>>>,
    case_bodies: Vec<StructuredStatement>,
    default_body: StructuredStatement,
    container: &'a BlockJumpScope,
}

impl<'a> CaseJumpScope<'a> {
    fn new(selection: &StructuredStatement, container: &'a BlockJumpScope) -> Self {
        Self {
            marker: fresh_marker(),
            labels: RefCell::new(None),
            case_bodies: switch_cases_of(selection)
                .iter()
                .map(|item| case_body_of(item).clone())
                .collect(),
            default_body: switch_default_of(selection).clone(),
            container,
        }
    }

    fn label_matches_case(&self, label: &str, free: FreeJumps) -> bool {
        if !free.any() {
            return true;
        }

        // break 只能来自这张 switch 自己的臂顶层；continue 还可以来自 switch 所在块（同一层循环）。
        {
            let mut slot = self.labels.borrow_mut();
            if slot.is_none() {
                let mut labels: IndexMap<Arc<str>, JumpScope> = IndexMap::new();
                let arms: Vec<&StructuredStatement> = self
                    .case_bodies
                    .iter()
                    .chain(std::iter::once(&self.default_body))
                    .collect();
                for arm in arms {
                    for (name, scope) in JumpScope::labels(arm, JumpScope::root(Some(self.marker)))
                    {
                        labels.entry(name).or_insert(scope);
                    }
                }
                *slot = Some(labels);
            }
            let labels = slot.as_ref().expect("filled above");
            if let Some(origin) = labels.get(label) {
                return free.same_meaning(*origin, JumpScope::root(Some(self.marker)));
            }
        }

        !free.break_ && self.container.same_as_block(label, free)
    }
}

// NOTE(port): C# `StructuredDuplicationBudget`（Structuring/StructuredDuplicationBudget.cs）
// 尚未落地为共享模块；此处按原文本地镜像 Count/try_spend（基线 = 入参体语句数，
// 额度 = max(baseline/4, 8)，净增长 ≤0 不占额度）。跨趟缓存面见 `rewrite` 处 NOTE。
struct DuplicationBudgetLocal {
    baseline: i32,
    allowance: i32,
    spent: i32,
    method: String,
}

impl DuplicationBudgetLocal {
    fn for_context(context: &StructuredResugaringContext, body: &StructuredStatement) -> Self {
        let baseline = Self::count(body);
        Self {
            baseline,
            allowance: (baseline / 4).max(8),
            spent: 0,
            method: context.semantic.method.to_string(),
        }
    }

    fn remaining(&self) -> i32 {
        self.allowance - self.spent
    }

    /// 净增长放得下就记账并返回真；不增长的改写（只有一个入口、原处删掉）不占额度。
    fn try_spend(&mut self, growth: i32) -> bool {
        if growth <= 0 {
            return true;
        }

        if growth > self.remaining() {
            self.deny(growth);
            return false;
        }

        self.spent += growth;
        true
    }

    /// 挑选阶段放弃一次抄写时调用，只用于追踪。
    fn deny(&self, growth: i32) {
        if crate::cached_env!("IL2CPP_TRACE_DUPBUDGET") == Some("1") {
            eprintln!(
                "[dupbudget] {} baseline={} spent={}/{} denied={}",
                self.method, self.baseline, self.spent, self.allowance, growth
            );
        }
    }

    fn count(statement: &StructuredStatement) -> i32 {
        match statement {
            StructuredStatement::Block { statements, .. } => {
                statements.iter().map(Self::count).sum()
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                1 + Self::count(then)
                    + otherwise
                        .as_ref()
                        .map(|otherwise| Self::count(otherwise))
                        .unwrap_or(0)
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. }
            | StructuredStatement::ForEach { body, .. }
            | StructuredStatement::Using { body, .. } => 1 + Self::count(body),
            StructuredStatement::Switch { cases, default, .. } => {
                1 + cases
                    .iter()
                    .map(|item| Self::count(case_body_of(item)))
                    .sum::<i32>()
                    + Self::count(default)
            }
            StructuredStatement::Try { body, .. } => {
                // C# `1 + AllBlocks().Sum(Count)`：Body + AllCatches 体 + EffectiveFinally。
                let mut total = 1 + Self::count(body);
                for clause in statement.try_all_catches().iter() {
                    total += Self::count(&clause.body);
                }
                if let Some(finally_block) = statement.try_effective_finally() {
                    total += Self::count(&finally_block);
                }
                total
            }
            _ => 1,
        }
    }
}

/// 块内语句切片（C# `Block.Statements`）；非 Block 按空片处理，本趟调用点恒为块。
fn statements_of(statement: &StructuredStatement) -> &[StructuredStatement] {
    match statement {
        StructuredStatement::Block { statements, .. } => statements,
        _ => &[],
    }
}

fn switch_cases_of(statement: &StructuredStatement) -> &[StructuredStatement] {
    match statement {
        StructuredStatement::Switch { cases, .. } => cases,
        _ => unreachable!("调用点恒为 Switch 变体"),
    }
}

fn switch_default_of(statement: &StructuredStatement) -> &StructuredStatement {
    match statement {
        StructuredStatement::Switch { default, .. } => default,
        _ => unreachable!("调用点恒为 Switch 变体"),
    }
}

fn case_body_of(case: &StructuredStatement) -> &StructuredStatement {
    match case {
        StructuredStatement::SwitchCase { body, .. } => body,
        _ => unreachable!("Switch.cases 恒为 SwitchCase 变体"),
    }
}

fn case_evidence_of(case: &StructuredStatement) -> EvidenceSet {
    case.evidence().clone()
}

fn case_includes_default_of(case: &StructuredStatement) -> bool {
    match case {
        StructuredStatement::SwitchCase {
            includes_default, ..
        } => *includes_default,
        _ => false,
    }
}

fn make_case(original: &StructuredStatement, body: StructuredStatement) -> StructuredStatement {
    match original {
        StructuredStatement::SwitchCase {
            matches,
            evidence,
            includes_default,
            ..
        } => StructuredStatement::SwitchCase {
            matches: matches.clone(),
            body: Box::new(body),
            evidence: evidence.clone(),
            includes_default: *includes_default,
        },
        other => other.clone(),
    }
}

fn make_switch(
    original: &StructuredStatement,
    cases: Vec<StructuredStatement>,
    default: StructuredStatement,
) -> StructuredStatement {
    match original {
        StructuredStatement::Switch {
            selector, evidence, ..
        } => StructuredStatement::Switch {
            selector: selector.clone(),
            cases: Arc::from(cases),
            default: Box::new(default),
            evidence: evidence.clone(),
        },
        other => other.clone(),
    }
}

/// C# 身份对象（`new object()`）的 Rust 形态：递增计数 token。
/// JumpScope 只作相等比较，token 高位基数避开真实语句节点地址。
fn fresh_marker() -> usize {
    static NEXT: AtomicUsize = AtomicUsize::new(1 << 60);
    NEXT.fetch_add(1, Ordering::Relaxed)
}
