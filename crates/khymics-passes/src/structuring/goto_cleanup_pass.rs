//! Port of `Khymics.Decompiler/Structuring/GotoCleanupPass.cs` (2003 lines）
//! 及三个 partial 文件（DuplicationBudget / RetestLoops / TerminalThen，
//! 见同目录 `goto_cleanup_pass_duplication_budget.rs` /
//! `goto_cleanup_pass_retest_loops.rs` / `goto_cleanup_pass_terminal_then.rs`）:
//! 去掉「跳到下一句」的 goto 和没人跳的标签。
//!
//! 结构化失败时回退出来的形态是一块一个标签、块末一条 goto，即使两块本来就是顺序执行：
//! `goto B2; B2: ;`。这在语义上等于什么都没写，却占掉回退方法里大半的行数，也让人看不出
//! 哪几段其实是一条直线。跳转目标紧跟在后面时删掉那条 goto，再删掉随之无人引用的标签，
//! 剩下的 goto 就都是真的控制流转移了。
//!
//! 落在分支尾部的同类 goto 一并处理：`if (c) { goto A; } else { goto B; } B: ;`
//! 收成 `if (c) { goto A; }`。循环体与 switch 分支不动——那里的块尾跳转
//! 承担着 break/continue 的位置，形状不同，另有 pass 负责。
//!
//! NOTE(port): C# 本类无实例状态（全部 static），Rust 为单元结构体；
//! `StructuredDuplicationBudget` 尚未移植，其等价面（额度记账 + Count）
//! 暂存于 `goto_cleanup_pass_duplication_budget.rs`（见该文件头 NOTE），
//! 待 `StructuredDuplicationBudget.cs` 移植落地后归位。
//! NOTE(port): C# `ConditionMergePass.IsBooleanValued` 尚未移植，
//! 等价实现在本文件 `is_boolean_valued`（ConditionMergePass.cs:97-108 原式照抄）。
//! NOTE(port): C# 按引用身份（`ReferenceEquals`）判定的两处——
//! `RewriteSharedTails` 循环的 `inlined` 与 `cleaned` 是否同一对象、
//! `RemoveContinueTails` 的 `skipUntil`、以及 `Without` 的剥层判定——
//! Rust 值语义下以结构相等（`PartialEq`）代之（见各处注释）。

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticStatement, SemanticStatementKind,
    SyntheticNoreturn,
};

use super::condition_merge_pass::ConditionMergePass;
use super::goto_cleanup_pass_duplication_budget::StructuredDuplicationBudget;
use super::structured_ast::{CatchClause, StructuredStatement};
use super::structured_blocks::StructuredBlocks;
use super::structured_continuation::StructuredContinuation;
use super::structured_jump_scopes::{FreeJumps, JumpScope, StructuredRewrite};
use super::structured_labels::StructuredLabels;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structured_try_scope::StructuredTryScope;
use super::structuring_options::{
    IControlFlowRewrite, IStructuredResugaringPass, StructuredResugaringContext,
};

/// C# `public sealed partial class GotoCleanupPass : IControlFlowRewrite`。
pub struct GotoCleanupPass;

impl IStructuredResugaringPass for GotoCleanupPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Box::new(Self::rewrite_block(&body, context))
    }
}

impl IControlFlowRewrite for GotoCleanupPass {}

impl GotoCleanupPass {
    /// C# `Rewrite(Block, StructuredResugaringContext)`。
    pub(crate) fn rewrite_block(
        body: &StructuredStatement,
        context: &StructuredResugaringContext,
    ) -> StructuredStatement {
        let body = StructuredBlocks::flatten(body);
        // 先删「跳到下一句」的 goto：那种中转点靠删 goto 就没了，抢先改跳终点反而会把
        // 本可删掉的一条 goto 变成真跳转。剩下的中转点才是从远处跳进来的，需要转发。
        let budget = StructuredDuplicationBudget::for_context(context, &body);
        let step = Self::drop_fallthrough_gotos(&body);
        let step = Self::drop_skip_gotos(&step, Some(&budget));
        let cleaned = Self::recover_retest_loops(&step);
        let step = Self::short_circuit_forwarding(&cleaned);
        let step = Self::drop_fallthrough_gotos(&step);
        let step = Self::drop_skip_gotos(&step, Some(&budget));
        let cleaned = Self::recover_retest_loops(&step);
        let step = Self::expand_dispatch_labels(&cleaned);
        let step = Self::drop_fallthrough_gotos(&step);
        let step = Self::drop_skip_gotos(&step, Some(&budget));
        let cleaned = Self::recover_retest_loops(&step);
        let step = Self::inline_shared_goto_tails(&cleaned, Some(&budget));
        let step = Self::drop_fallthrough_gotos(&step);
        let step = Self::drop_skip_gotos(&step, Some(&budget));
        let cleaned = Self::recover_retest_loops(&step);
        let cleaned = Self::drop_unreachable(&cleaned);
        let mut referenced: HashSet<Arc<str>> = HashSet::new();
        Self::collect_targets(&cleaned, &mut referenced);
        Self::drop_unused_labels(&cleaned, &referenced)
    }

    /// 只抄共享尾巴 / 空标签别名，不动 skip-goto 反转。latch-for 之后再跑
    /// 完整 `Rewrite` 会把 `if (c) goto case` 收成 else，毁掉刚收好的 counted for。
    pub fn rewrite_shared_tails(body: &StructuredStatement) -> StructuredStatement {
        Self::rewrite_shared_tails_with_budget(body, None)
    }

    /// <paramref name="budget">本方法的累计抄写额度；为空时不限（单测直接调用）。</paramref>
    pub(crate) fn rewrite_shared_tails_with_budget(
        body: &StructuredStatement,
        budget: Option<&StructuredDuplicationBudget>,
    ) -> StructuredStatement {
        let body = StructuredBlocks::flatten(body);
        let mut cleaned = Self::alias_stacked_labels(&body);
        for _pass in 0..8 {
            let inlined = Self::inline_continue_tails(&cleaned, budget);
            // NOTE(port): C# `ReferenceEquals(inlined, cleaned)`（对象同一）；
            // Rust 以结构相等代之——展开结果若与输入结构相等，下一趟结果不变，
            // 提前收敛与跑满 8 趟等价（上限本就是 8）。
            if inlined == cleaned {
                break;
            }

            cleaned = Self::alias_stacked_labels(&StructuredBlocks::flatten(&inlined));
        }

        let cleaned = Self::drop_unreachable(&cleaned);
        let mut referenced: HashSet<Arc<str>> = HashSet::new();
        Self::collect_targets(&cleaned, &mut referenced);
        Self::drop_unused_labels(&cleaned, &referenced)
    }

    /// 块的语句切片（非 Block 变体按空处理；各入口恒传 Block）。
    pub(crate) fn block_statements(block: &StructuredStatement) -> &[StructuredStatement] {
        match block {
            StructuredStatement::Block { statements, .. } => statements,
            _ => &[],
        }
    }

    /// 以「只改 Body/Handler」重建 Try，其余字段（Catches/Finally/Exception 等）原样保留
    /// （C# 各处 `guarded with { Body = …, Handler = … }` 的等价面）。
    pub(crate) fn rebuild_try_body_handler(
        statement: &StructuredStatement,
        body: StructuredStatement,
        handler: StructuredStatement,
    ) -> StructuredStatement {
        let StructuredStatement::Try {
            evidence,
            exception,
            catch_type,
            is_finally,
            catches,
            finally,
            is_fault,
            ..
        } = statement
        else {
            return statement.clone();
        };
        StructuredStatement::Try {
            body: Box::new(body),
            handler: Box::new(handler),
            evidence: evidence.clone(),
            exception: exception.clone(),
            catch_type: catch_type.clone(),
            is_finally: *is_finally,
            catches: catches.clone(),
            finally: finally.clone(),
            is_fault: *is_fault,
        }
    }

    /// C# `Try.MapBlocks(map)`：Body、Handler 与每个 CatchClause.Body、Finally 一并映射。
    pub(crate) fn try_map_blocks<F>(statement: &StructuredStatement, map: &F) -> StructuredStatement
    where
        F: Fn(&StructuredStatement) -> StructuredStatement,
    {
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
            return statement.clone();
        };
        StructuredStatement::Try {
            body: Box::new(map(body)),
            handler: Box::new(map(handler)),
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
                            body: Box::new(map(&clause.body)),
                            evidence: clause.evidence.clone(),
                            exception: clause.exception.clone(),
                            catch_type: clause.catch_type.clone(),
                            filter: clause.filter.clone(),
                        })
                        .collect::<Vec<_>>(),
                )
            },
            finally: finally
                .as_ref()
                .map(|finally_block| Box::new(map(finally_block))),
            is_fault: *is_fault,
        }
    }

    /// C# `Try.AllBlocks()`：Body、各 AllCatches 子句体、EffectiveFinally（按序，值克隆）。
    pub(crate) fn try_all_blocks(statement: &StructuredStatement) -> Vec<StructuredStatement> {
        let mut blocks = Vec::new();
        if let StructuredStatement::Try { body, .. } = statement {
            blocks.push((**body).clone());
        }
        for clause in statement.try_all_catches().iter() {
            blocks.push((*clause.body).clone());
        }
        if let Some(finally_block) = statement.try_effective_finally() {
            blocks.push(*finally_block);
        }
        blocks
    }

    /// NOTE(port): 已回接共享 ConditionMergePass::is_boolean_valued（P3-12）。
    pub(crate) fn is_boolean_valued(condition: &SemanticExpression) -> bool {
        ConditionMergePass::is_boolean_valued(condition)
    }

    fn alias_stacked_labels(block: &StructuredStatement) -> StructuredStatement {
        let mut aliases: IndexMap<Arc<str>, Arc<str>> = IndexMap::new();
        Self::collect_stacked_aliases(block, &mut aliases);
        if aliases.is_empty() {
            block.clone()
        } else {
            Self::redirect_gotos(block, &aliases)
        }
    }

    fn collect_stacked_aliases(
        block: &StructuredStatement,
        aliases: &mut IndexMap<Arc<str>, Arc<str>>,
    ) {
        let statements = Self::block_statements(block);
        for index in 0..statements.len() {
            let StructuredStatement::Label { name, .. } = &statements[index] else {
                continue;
            };
            let next = StructuredContinuation::next_visible(statements, index as i32) as usize;
            if next < statements.len()
                && let StructuredStatement::Label {
                    name: alias_name, ..
                } = &statements[next]
                && name != alias_name
            {
                aliases.insert(name.clone(), alias_name.clone());
            }
        }

        for statement in statements.iter() {
            for nested in StructuredBlocks::children(statement) {
                Self::collect_stacked_aliases(&nested, aliases);
            }
        }
    }

    /// <paramref name="Scope">标签处 break / continue 的归属：抄到 goto 处时自由跳转得落到同一个结构。</paramref>
    fn inline_continue_tails(
        block: &StructuredStatement,
        budget: Option<&StructuredDuplicationBudget>,
    ) -> StructuredStatement {
        let mut incoming: IndexMap<Arc<str>, i32> = IndexMap::new();
        Self::count_gotos(block, &mut incoming);
        let mut tails: IndexMap<Arc<str>, ContinueTail> = IndexMap::new();
        Self::collect_continue_tails(block, &incoming, &mut tails, false, JumpScope::root(None));
        // 抄进 try 体里会改变哪个 catch 接住异常的尾巴不抄（见 StructuredTryScope）。
        for name in tails.keys().cloned().collect::<Vec<_>>() {
            let tail = tails.get(&*name).expect("checked above");
            let copied: Vec<StructuredStatement> = tail
                .body
                .iter()
                .cloned()
                .chain(std::iter::once(tail.exit.clone()))
                .collect();
            if StructuredTryScope::copy_enters_try(block, &name, &copied) {
                tails.shift_remove(&name);
            }
        }

        if tails.is_empty() {
            return block.clone();
        }

        Self::within_cumulative_budget(
            block,
            &tails,
            &incoming,
            &|tail: &ContinueTail| {
                tail.body
                    .iter()
                    .map(StructuredDuplicationBudget::count)
                    .sum::<i32>()
                    + StructuredDuplicationBudget::count(&tail.exit)
            },
            &|tail: &ContinueTail| tail.remove_label,
            budget,
            &|selected: &IndexMap<Arc<str>, ContinueTail>| {
                Self::expand_continue_tails_once(block, selected)
            },
        )
    }

    fn expand_continue_tails_once(
        block: &StructuredStatement,
        tails: &IndexMap<Arc<str>, ContinueTail>,
    ) -> StructuredStatement {
        let expanded = Self::expand_continue_tails(block, tails, JumpScope::root(None));
        let mut remaining: IndexMap<Arc<str>, i32> = IndexMap::new();
        Self::count_gotos(&expanded, &mut remaining);
        let mut removable: IndexMap<Arc<str>, ContinueTail> = IndexMap::new();
        for (name, tail) in tails.iter() {
            removable.insert(
                name.clone(),
                ContinueTail {
                    body: tail.body.clone(),
                    exit: tail.exit.clone(),
                    remove_label: tail.remove_label
                        && remaining.get(&**name).copied().unwrap_or(0) == 0,
                    scope: tail.scope,
                    free: tail.free,
                },
            );
        }

        Self::remove_continue_tails(&expanded, &removable, &remaining)
    }

    fn collect_continue_tails(
        block: &StructuredStatement,
        incoming: &IndexMap<Arc<str>, i32>,
        tails: &mut IndexMap<Arc<str>, ContinueTail>,
        inside_loop: bool,
        scope: JumpScope,
    ) {
        let statements = Self::block_statements(block);
        for index in 0..statements.len() {
            let StructuredStatement::Label { name, .. } = &statements[index] else {
                continue;
            };
            if !incoming.contains_key(&**name)
                || incoming.get(&**name).copied().unwrap_or(0) < 1
                || tails.contains_key(&**name)
            {
                continue;
            }
            let Some((body, exit)) =
                Self::try_parse_continue_tail(statements, index, incoming, inside_loop)
            else {
                continue;
            };
            tails.insert(
                name.clone(),
                ContinueTail::new(
                    body,
                    exit,
                    Self::only_reached_by_goto(statements, index),
                    scope,
                ),
            );
        }

        for statement in statements.iter() {
            let nested_loop = inside_loop
                || matches!(
                    statement,
                    StructuredStatement::For { .. }
                        | StructuredStatement::While { .. }
                        | StructuredStatement::DoWhile { .. }
                        | StructuredStatement::ForEach { .. }
                );
            for (nested, inner) in JumpScope::children(statement, scope) {
                Self::collect_continue_tails(nested, incoming, tails, nested_loop, inner);
            }
        }
    }

    /// 只收以 `continue/return/throw` 结尾的共享尾巴。绝不以 `goto`
    /// 当出口，否则循环头 `B20: …; if (i<n) goto B20` 会被抄进每个入口，
    /// counted for 拆掉。
    ///
    /// 字符 / 枚举 switch 的 case 尾巴经常带 `if`（关括号、逃逸、空 token），
    /// 后面再落到另一枚同样以 continue 收尾的标签。这两种都是源码里的
    /// `break` / 共享收尾，不是循环 latch。
    ///
    /// 逃逸字符 / 枚举的二分残留会把「每臂都 continue/return/throw」的
    /// `switch` 单独铺在标签后。那种 switch 本身就是出口，整表收进
    /// 每个入口；带循环或 goto 的 switch / try / for 仍不收。
    ///
    /// 下一块若本身是别人的 `goto` 汇合（incoming≥1），不是这条尾巴的
    /// 顺序延续。clang 常把「QuoteMode 下 Append 再回 latch」和「关括号 Pop」
    /// 相邻排，CFG 上前者跳步进、并不落入后者；误接会把整段二分叶子吞进
    /// 尾巴，超限后连 Append 自己也抄不进去。循环里这种汇合当作
    /// `continue` 收口。
    /// 尾巴里若还有回到本标签的 goto，那是 while(true) 头，不能当共享收尾。
    fn try_parse_continue_tail(
        statements: &[StructuredStatement],
        label_index: usize,
        incoming: &IndexMap<Arc<str>, i32>,
        inside_loop: bool,
    ) -> Option<(Vec<StructuredStatement>, StructuredStatement)> {
        let StructuredStatement::Label { name: header, .. } = &statements[label_index] else {
            return None;
        };
        let header = header.clone();
        let mut collected: Vec<StructuredStatement> = Vec::new();
        for index in (label_index + 1)..statements.len() {
            let statement = &statements[index];
            if let StructuredStatement::Label { name: next, .. } = statement {
                let join = incoming.get(&**next).copied().unwrap_or(0) >= 1;
                // 仅当该汇合标签本身就位于循环块最末尾（或其后紧接无条件 continue），直落进 next 才等价于 continue；
                // 若 next 之后仍有循环体语句，写成 continue 会静默跳过标签后的整段循环体！
                let next_is_latch_end = index == statements.len() - 1
                    || (index + 1 < statements.len()
                        && matches!(&statements[index + 1], StructuredStatement::Continue { .. }));
                if join
                    && inside_loop
                    && next_is_latch_end
                    && !collected.is_empty()
                    && collected
                        .iter()
                        .all(|item| matches!(item, StructuredStatement::Semantic { .. }))
                {
                    let evidence = collected.last().expect("checked above").evidence().clone();
                    return Some((
                        collected.clone(),
                        StructuredStatement::Continue { evidence },
                    ));
                }

                let inner =
                    Self::try_parse_continue_tail(statements, index, incoming, inside_loop)?;
                if collected.len() + inner.0.len() > 16
                    || inner
                        .0
                        .iter()
                        .any(|item| Self::contains_goto_to(item, &header))
                {
                    return None;
                }

                collected.extend(inner.0);
                return Some((collected, inner.1));
            }

            if matches!(statement, StructuredStatement::Continue { .. })
                || Self::is_semantic_return_or_throw(statement)
                || Self::is_terminating_switch_tail(statement)
            {
                if collected.len() > 16
                    || collected
                        .iter()
                        .any(|item| Self::contains_goto_to(item, &header))
                {
                    return None;
                }

                return Some((collected.clone(), statement.clone()));
            }

            if matches!(statement, StructuredStatement::Semantic { .. })
                || Self::is_guarded_continue_tail_statement(statement)
            {
                if collected.len() >= 16 || Self::contains_goto_to(statement, &header) {
                    return None;
                }

                collected.push(statement.clone());
                continue;
            }

            return None;
        }

        None
    }

    /// 尾巴里的 `if` / 块可以带内部 `goto`（抄进去之后下一轮再展开），
    /// 但不能把整个 for / try 当尾巴搬走，也不能带回到本标签的回边——
    /// 那是 `while (true)` 头，抄进去会按 2^n 膨胀。
    /// 全臂都已终结的 switch 走 `IsTerminatingSwitchTail`，
    /// 当出口而不是中间句。
    fn is_guarded_continue_tail_statement(statement: &StructuredStatement) -> bool {
        matches!(
            statement,
            StructuredStatement::If { .. } | StructuredStatement::Block { .. }
        ) && !Self::contains_loop_like(statement)
    }

    /// 每条臂都以 `continue/return/throw` 收尾的 switch 就是共享尾巴的
    /// 出口。il2cpp（2020–6000）把源码 `switch (c)` 编成二分树，落在
    /// 区间里的那几臂常被单独铺成一张表，再 `goto` 过去。
    /// 臂里再套循环 / `goto` 的不收，避免把真循环抄散。
    fn is_terminating_switch_tail(statement: &StructuredStatement) -> bool {
        let StructuredStatement::Switch { cases, default, .. } = statement else {
            return false;
        };
        !cases.is_empty()
            && cases.len() <= 64
            && cases.iter().all(|item| {
                let StructuredStatement::SwitchCase { body, .. } = item else {
                    return false;
                };
                Self::is_terminating_continue_arm(body)
            })
            && Self::is_terminating_continue_arm(default)
    }

    fn is_terminating_continue_arm(block: &StructuredStatement) -> bool {
        !Self::block_statements(block)
            .iter()
            .any(Self::contains_loop_like)
            && !Self::contains_goto(block)
            && Self::ends_with_continue_like(block)
    }

    fn ends_with_continue_like(statement: &StructuredStatement) -> bool {
        match statement {
            StructuredStatement::Continue { .. } => true,
            _ if Self::is_semantic_return_or_throw(statement) => true,
            StructuredStatement::Block { .. } => Self::ends_with_continue_like_block(statement),
            StructuredStatement::If {
                then,
                otherwise: Some(otherwise),
                ..
            } => Self::ends_with_continue_like(then) && Self::ends_with_continue_like(otherwise),
            _ => false,
        }
    }

    fn ends_with_continue_like_block(block: &StructuredStatement) -> bool {
        let statements = Self::block_statements(block);
        for index in (0..statements.len()).rev() {
            if StructuredContinuation::is_invisible(&statements[index]) {
                continue;
            }

            return Self::ends_with_continue_like(&statements[index]);
        }

        false
    }

    fn contains_goto(statement: &StructuredStatement) -> bool {
        match statement {
            StructuredStatement::Goto { .. } => true,
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::contains_goto(then)
                    || otherwise
                        .as_ref()
                        .is_some_and(|otherwise| Self::contains_goto(otherwise))
            }
            StructuredStatement::Block { statements, .. } => {
                statements.iter().any(Self::contains_goto)
            }
            StructuredStatement::Switch { cases, default, .. } => {
                cases.iter().any(|item| {
                    let StructuredStatement::SwitchCase { body, .. } = item else {
                        return false;
                    };
                    Self::contains_goto(body)
                }) || Self::contains_goto(default)
            }
            StructuredStatement::For { body, .. }
            | StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::ForEach { body, .. }
            | StructuredStatement::Using { body, .. } => Self::contains_goto(body),
            StructuredStatement::Try { .. } => StructuredBlocks::children(statement)
                .iter()
                .any(Self::contains_goto),
            _ => false,
        }
    }

    fn contains_loop_like(statement: &StructuredStatement) -> bool {
        match statement {
            StructuredStatement::For { .. }
            | StructuredStatement::While { .. }
            | StructuredStatement::DoWhile { .. }
            | StructuredStatement::ForEach { .. }
            | StructuredStatement::Switch { .. }
            | StructuredStatement::Try { .. }
            | StructuredStatement::Using { .. } => true,
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::contains_loop_like(then)
                    || otherwise
                        .as_ref()
                        .is_some_and(|otherwise| Self::contains_loop_like(otherwise))
            }
            StructuredStatement::Block { statements, .. } => {
                statements.iter().any(Self::contains_loop_like)
            }
            _ => false,
        }
    }

    /// 每处 `goto L` 换成尾巴的一份拷贝。尾巴里的 break / continue 原本绑标签处的循环 / switch；
    /// goto 落在另一层（内层循环、switch、finally）时拷过去会改绑，那处留着 goto，标签也就留着。
    fn expand_continue_tails(
        block: &StructuredStatement,
        tails: &IndexMap<Arc<str>, ContinueTail>,
        scope: JumpScope,
    ) -> StructuredStatement {
        StructuredStatementFactory::block(
            Self::block_statements(block)
                .iter()
                .map(|statement| Self::expand_continue_tails_in(statement, tails, scope)),
        )
    }

    fn expand_continue_tails_in(
        statement: &StructuredStatement,
        tails: &IndexMap<Arc<str>, ContinueTail>,
        scope: JumpScope,
    ) -> StructuredStatement {
        if let StructuredStatement::Goto { target_label, .. } = statement {
            return match tails.get(&**target_label) {
                Some(tail) if tail.free.same_meaning(tail.scope, scope) => {
                    StructuredStatementFactory::block(
                        tail.body
                            .iter()
                            .cloned()
                            .chain(std::iter::once(tail.exit.clone())),
                    )
                }
                _ => statement.clone(),
            };
        }

        if matches!(statement, StructuredStatement::Block { .. }) {
            Self::expand_continue_tails(statement, tails, scope)
        } else {
            StructuredRewrite::map_children(statement, scope, &|child, child_scope| {
                Self::expand_continue_tails(child, tails, child_scope)
            })
        }
    }

    fn remove_continue_tails(
        block: &StructuredStatement,
        tails: &IndexMap<Arc<str>, ContinueTail>,
        remaining: &IndexMap<Arc<str>, i32>,
    ) -> StructuredStatement {
        let mut output: Vec<StructuredStatement> =
            Vec::with_capacity(Self::block_statements(block).len());
        // NOTE(port): C# `skipUntil` 按引用存 Exit 语句并以 ReferenceEquals 比对；
        // Rust 以结构相等代之（见文件头 NOTE）。
        let mut skip_until: Option<StructuredStatement> = None;
        for statement in Self::block_statements(block).iter() {
            if let Some(skip) = &skip_until {
                // 外层尾巴把中间标签的体抄进了自己，但中间标签仍有独立
                // goto。跳过区间不能把那枚标签抹掉，否则留下悬空 goto。
                if let StructuredStatement::Label { name, .. } = statement
                    && remaining.get(&**name).copied().unwrap_or(0) > 0
                {
                    skip_until = None;
                } else {
                    if statement == skip
                        || matches!(statement, StructuredStatement::Continue { .. })
                        || matches!(statement, StructuredStatement::Switch { .. })
                        || Self::is_semantic_return_or_throw(statement)
                    {
                        skip_until = None;
                    }

                    continue;
                }
            }

            if let StructuredStatement::Label { name, .. } = statement
                && let Some(tail) = tails.get(&**name)
                && tail.remove_label
            {
                skip_until = Some(tail.exit.clone());
                continue;
            }

            output.push(Self::remove_continue_tails_in(statement, tails, remaining));
        }

        StructuredStatementFactory::block(output)
    }

    fn remove_continue_tails_in(
        statement: &StructuredStatement,
        tails: &IndexMap<Arc<str>, ContinueTail>,
        remaining: &IndexMap<Arc<str>, i32>,
    ) -> StructuredStatement {
        StructuredRewrite::map_blocks(statement, &|inner| {
            Self::remove_continue_tails(inner, tails, remaining)
        })
    }
    pub(crate) fn is_semantic_return_or_throw(statement: &StructuredStatement) -> bool {
        matches!(
            statement,
            StructuredStatement::Semantic { statement, .. }
                if matches!(
                    statement.kind,
                    SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. }
                )
        )
    }

    /// 以新体（每个 case 体与 default 同一变换）重建 Switch。
    pub(crate) fn map_switch_bodies<F>(
        statement: &StructuredStatement,
        map: &F,
    ) -> StructuredStatement
    where
        F: Fn(&StructuredStatement) -> StructuredStatement,
    {
        let StructuredStatement::Switch {
            selector,
            cases,
            default,
            evidence,
        } = statement
        else {
            return statement.clone();
        };
        StructuredStatement::Switch {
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
                            body: Box::new(map(body)),
                            evidence: case_evidence.clone(),
                            includes_default: *includes_default,
                        }
                    })
                    .collect::<Vec<_>>(),
            ),
            default: Box::new(map(default)),
            evidence: evidence.clone(),
        }
    }

    /// 转发折叠：`goto L` 而 `L` 处只有一条 `goto M` 时，直接跳到 `M`。
    ///
    /// 归约失败退回显式控制流后，每个基本块都带标签、块末都有 goto，其中很多块本身
    /// 是空的——编译器发的空跳板、被折掉载荷的边块。`B80: ; goto B46;` 这种
    /// 中转点在真实产物里能占到标签总数的三分之一，每一个都让读者多跳一次。
    /// 改跳终点之后它们无人引用，由 `DropUnusedLabels` 一并清掉。
    ///
    /// 链式转发一次解析到底，成环则保持原样。
    fn short_circuit_forwarding(block: &StructuredStatement) -> StructuredStatement {
        let mut direct: IndexMap<Arc<str>, Arc<str>> = IndexMap::new();
        Self::collect_forwarding(block, &mut direct);
        if direct.is_empty() {
            return block.clone();
        }

        let mut resolved: IndexMap<Arc<str>, Arc<str>> = IndexMap::new();
        for from in direct.keys().cloned().collect::<Vec<_>>() {
            let mut seen: HashSet<Arc<str>> = HashSet::new();
            seen.insert(from.clone());
            let mut target = direct.get(&*from).expect("checked above").clone();
            loop {
                match direct.get(&*target) {
                    Some(next) => {
                        if !seen.insert(target.clone()) {
                            break;
                        }
                        target = next.clone();
                    }
                    None => break,
                }
            }

            if target != from {
                resolved.insert(from, target);
            }
        }

        if resolved.is_empty() {
            block.clone()
        } else {
            Self::redirect_gotos(block, &resolved)
        }
    }

    /// 标签体只是 `if (c) goto A; else goto B` 时，把每处 `goto L`
    /// 换成这道分发。il2cpp 常把共享收尾的入口收成这种跳板；展开之后
    /// 才看得出源码里的 `if`，也不再多跳一次。成环则不动。
    fn expand_dispatch_labels(block: &StructuredStatement) -> StructuredStatement {
        let mut dispatch: IndexMap<Arc<str>, DispatchTarget> = IndexMap::new();
        Self::collect_dispatch(block, &mut dispatch);
        for name in dispatch.keys().cloned().collect::<Vec<_>>() {
            let target = dispatch.get(&*name).expect("checked above").clone();
            let condition_statement = StructuredStatement::Semantic {
                statement: SemanticStatement {
                    kind: SemanticStatementKind::Expression {
                        value: target.condition.clone(),
                    },
                    evidence: target.evidence.clone(),
                },
                evidence: target.evidence.clone(),
            };
            if StructuredTryScope::copy_enters_try(block, &name, &[condition_statement]) {
                dispatch.shift_remove(&name);
            }
        }

        if dispatch.is_empty() {
            block.clone()
        } else {
            Self::replace_dispatch_gotos(block, &dispatch)
        }
    }

    fn collect_dispatch(
        block: &StructuredStatement,
        dispatch: &mut IndexMap<Arc<str>, DispatchTarget>,
    ) {
        let statements = Self::block_statements(block);
        for index in 0..statements.len() {
            let StructuredStatement::Label { name, .. } = &statements[index] else {
                continue;
            };
            let mut start = index + 1;
            while start < statements.len()
                && matches!(&statements[start], StructuredStatement::Label { .. })
            {
                start += 1;
            }

            if start >= statements.len() {
                continue;
            }
            let Some(target) = Self::try_dispatch(&statements[start]) else {
                continue;
            };
            if target.then_label == *name || target.else_label == *name {
                continue;
            }

            let next = start + 1;
            if next < statements.len()
                && !matches!(&statements[next], StructuredStatement::Label { .. })
            {
                continue;
            }

            dispatch.insert(name.clone(), target);
        }

        for statement in statements.iter() {
            for nested in StructuredBlocks::children(statement) {
                Self::collect_dispatch(&nested, dispatch);
            }
        }
    }

    fn try_dispatch(statement: &StructuredStatement) -> Option<DispatchTarget> {
        let StructuredStatement::If {
            condition,
            then,
            otherwise: Some(otherwise),
            evidence,
        } = statement
        else {
            return None;
        };
        let then_label = Self::sole_goto(then)?;
        let else_label = Self::sole_goto(otherwise)?;
        Some(DispatchTarget {
            condition: condition.clone(),
            then_label,
            else_label,
            evidence: evidence.clone(),
        })
    }

    fn replace_dispatch_gotos(
        block: &StructuredStatement,
        dispatch: &IndexMap<Arc<str>, DispatchTarget>,
    ) -> StructuredStatement {
        StructuredStatementFactory::block(
            Self::block_statements(block)
                .iter()
                .map(|statement| Self::replace_dispatch_goto(statement, dispatch)),
        )
    }

    fn replace_dispatch_goto(
        statement: &StructuredStatement,
        dispatch: &IndexMap<Arc<str>, DispatchTarget>,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Goto {
                target_label,
                evidence: jump_evidence,
            } => match dispatch.get(&**target_label) {
                Some(target) => StructuredStatement::If {
                    condition: target.condition.clone(),
                    then: Box::new(StructuredStatementFactory::block([
                        StructuredStatement::Goto {
                            target_label: target.then_label.clone(),
                            evidence: jump_evidence.clone(),
                        },
                    ])),
                    otherwise: Some(Box::new(StructuredStatementFactory::block([
                        StructuredStatement::Goto {
                            target_label: target.else_label.clone(),
                            evidence: jump_evidence.clone(),
                        },
                    ]))),
                    evidence: jump_evidence.union(&target.evidence),
                },
                None => statement.clone(),
            },
            StructuredStatement::Block { .. } => Self::replace_dispatch_gotos(statement, dispatch),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::replace_dispatch_gotos(then, dispatch)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::replace_dispatch_gotos(otherwise, dispatch))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::replace_dispatch_gotos(body, dispatch)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::replace_dispatch_gotos(body, dispatch)),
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
                body: Box::new(Self::replace_dispatch_gotos(body, dispatch)),
                evidence: evidence.clone(),
                extra_initializers: extra_initializers.clone(),
                extra_iterators: extra_iterators.clone(),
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
                body: Box::new(Self::replace_dispatch_gotos(body, dispatch)),
                evidence: evidence.clone(),
                is_lock: *is_lock,
            },
            StructuredStatement::Switch { .. } => Self::map_switch_bodies(statement, &|body| {
                Self::replace_dispatch_gotos(body, dispatch)
            }),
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
                body: Box::new(Self::replace_dispatch_gotos(body, dispatch)),
                handler: Box::new(Self::replace_dispatch_gotos(handler, dispatch)),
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
                                body: Box::new(Self::replace_dispatch_gotos(
                                    &clause.body,
                                    dispatch,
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
                    Box::new(Self::replace_dispatch_gotos(finally_block, dispatch))
                }),
                is_fault: *is_fault,
            },
            _ => statement.clone(),
        }
    }

    /// 无条件转移之后、下一个标签之前的语句删掉：没有任何路径能走到那里。
    ///
    /// 退回显式控制流时块尾的 goto 是照着 CFG 边发的，可前一段自己已经走光了所有出路
    /// ——`try` 体和 `catch` 各自跳走，或者干脆 return——后面那条边就再没人走。
    /// 留着它，读的人会以为 try 之后还接着往下执行。
    fn drop_unreachable(block: &StructuredStatement) -> StructuredStatement {
        let flattened = StructuredBlocks::flatten(block);
        let mut output: Vec<StructuredStatement> =
            Vec::with_capacity(Self::block_statements(&flattened).len());
        let mut reachable = true;
        for statement in Self::block_statements(&flattened).iter() {
            if matches!(statement, StructuredStatement::Label { .. }) {
                // 标签是别处 goto 的落点，从这里重新有路可走。
                reachable = true;
            } else if !reachable {
                continue;
            }

            if StructuredContinuation::is_invisible(statement) {
                // 留下这句当结构化终结符，但不当「已经走光」——发射层本来就不写它，
                // switch 的 break 落点在汇合标签被清掉之后必须还能走到收尾。
                output.push(statement.clone());
                continue;
            }

            let cleaned = Self::drop_unreachable_in(statement);
            reachable = !StructuredContinuation::always_transfers(&cleaned);
            output.push(cleaned);
        }

        StructuredStatementFactory::block(output)
    }

    fn drop_unreachable_in(statement: &StructuredStatement) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => Self::drop_unreachable(statement),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::drop_unreachable(then)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::drop_unreachable(otherwise))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::drop_unreachable(body)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::drop_unreachable(body)),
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
                body: Box::new(Self::drop_unreachable(body)),
                evidence: evidence.clone(),
                extra_initializers: extra_initializers.clone(),
                extra_iterators: extra_iterators.clone(),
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
                body: Box::new(Self::drop_unreachable(body)),
                evidence: evidence.clone(),
                is_lock: *is_lock,
            },
            StructuredStatement::Switch { .. } => {
                Self::map_switch_bodies(statement, &|body| Self::drop_unreachable(body))
            }
            StructuredStatement::Try { body, handler, .. } => Self::rebuild_try_body_handler(
                statement,
                Self::drop_unreachable(body),
                Self::drop_unreachable(handler),
            ),
            _ => statement.clone(),
        }
    }

    /// `if (c) goto L;` 而 L 只能从 goto 进来，体是若干赋值再以跳转结束：
    /// 把尾巴抄进每个入口。出口可以是一条 `goto`，也可以是两臂都跳走的
    /// `if`。il2cpp 把标志决策树的一支单独开块，2020–6000 同一形状。
    /// 抄完删掉原标签，避免留下死的 `goto B`。
    fn inline_shared_goto_tails(
        block: &StructuredStatement,
        budget: Option<&StructuredDuplicationBudget>,
    ) -> StructuredStatement {
        let mut incoming: IndexMap<Arc<str>, i32> = IndexMap::new();
        Self::count_gotos(block, &mut incoming);
        let mut tails: IndexMap<Arc<str>, SharedGotoTail> = IndexMap::new();
        Self::collect_shared_goto_tails(block, &incoming, &mut tails, JumpScope::root(None));
        if tails.is_empty() {
            return block.clone();
        }

        Self::within_cumulative_budget(
            block,
            &tails,
            &incoming,
            &|tail: &SharedGotoTail| {
                tail.body
                    .iter()
                    .map(StructuredDuplicationBudget::count)
                    .sum::<i32>()
                    + StructuredDuplicationBudget::count(&tail.exit)
            },
            &|_tail: &SharedGotoTail| true,
            budget,
            &|selected: &IndexMap<Arc<str>, SharedGotoTail>| {
                Self::expand_shared_goto_tails_once(block, selected)
            },
        )
    }

    fn expand_shared_goto_tails_once(
        block: &StructuredStatement,
        tails: &IndexMap<Arc<str>, SharedGotoTail>,
    ) -> StructuredStatement {
        let expanded = Self::expand_shared_goto_tails(block, tails, JumpScope::root(None));
        let mut remaining: IndexMap<Arc<str>, i32> = IndexMap::new();
        Self::count_gotos(&expanded, &mut remaining);
        let mut removable: IndexMap<Arc<str>, SharedGotoTail> = IndexMap::new();
        for (name, tail) in tails.iter() {
            if remaining.get(&**name).copied().unwrap_or(0) == 0 {
                removable.insert(name.clone(), tail.clone());
            }
        }

        if removable.is_empty() {
            expanded
        } else {
            Self::remove_shared_goto_tails(&expanded, &removable, &remaining)
        }
    }

    pub(crate) fn count_gotos(
        statement: &StructuredStatement,
        incoming: &mut IndexMap<Arc<str>, i32>,
    ) {
        match statement {
            StructuredStatement::Goto { target_label, .. } => {
                *incoming.entry(target_label.clone()).or_insert(0) += 1;
            }
            StructuredStatement::Block { statements, .. } => {
                for child in statements.iter() {
                    Self::count_gotos(child, incoming);
                }
            }
            _ => {
                for child in StructuredBlocks::children(statement) {
                    Self::count_gotos(&child, incoming);
                }
            }
        }
    }

    fn collect_shared_goto_tails(
        block: &StructuredStatement,
        incoming: &IndexMap<Arc<str>, i32>,
        tails: &mut IndexMap<Arc<str>, SharedGotoTail>,
        scope: JumpScope,
    ) {
        let statements = Self::block_statements(block);
        for index in 0..statements.len() {
            let StructuredStatement::Label { name, .. } = &statements[index] else {
                continue;
            };
            if !incoming.contains_key(&**name)
                || incoming.get(&**name).copied().unwrap_or(0) < 1
                || !Self::only_reached_by_goto(statements, index)
                || tails.contains_key(&**name)
            {
                continue;
            }
            let Some(mut tail) = Self::try_parse_shared_tail(statements, index, name) else {
                continue;
            };
            tail.scope = scope;
            tails.insert(name.clone(), tail);
        }

        for statement in statements.iter() {
            for (nested, inner) in JumpScope::children(statement, scope) {
                Self::collect_shared_goto_tails(nested, incoming, tails, inner);
            }
        }
    }

    fn only_reached_by_goto(statements: &[StructuredStatement], label_index: usize) -> bool {
        for previous in (0..label_index).rev() {
            if matches!(&statements[previous], StructuredStatement::Label { .. })
                || StructuredContinuation::is_invisible(&statements[previous])
            {
                continue;
            }

            return StructuredContinuation::always_transfers(&statements[previous]);
        }

        false
    }

    fn try_parse_shared_tail(
        statements: &[StructuredStatement],
        label_index: usize,
        label: &str,
    ) -> Option<SharedGotoTail> {
        let mut body: Vec<StructuredStatement> = Vec::new();
        for index in (label_index + 1)..statements.len() {
            match &statements[index] {
                StructuredStatement::Label { .. } => return None,
                StructuredStatement::Goto { target_label, .. } => {
                    if &**target_label == label || body.is_empty() || body.len() > 8 {
                        return None;
                    }

                    return Some(SharedGotoTail::new(body.clone(), statements[index].clone()));
                }
                StructuredStatement::If { .. }
                    if !body.is_empty()
                        && body.len() <= 8
                        && StructuredContinuation::always_transfers(&statements[index])
                        && !Self::jumps_to(&statements[index], label) =>
                {
                    return Some(SharedGotoTail::new(body.clone(), statements[index].clone()));
                }
                StructuredStatement::Semantic { .. }
                    if !StructuredContinuation::always_transfers(&statements[index]) =>
                {
                    body.push(statements[index].clone());
                }
                _ => return None,
            }
        }

        None
    }

    fn jumps_to(statement: &StructuredStatement, label: &str) -> bool {
        match statement {
            StructuredStatement::Goto { target_label, .. } => &**target_label == label,
            StructuredStatement::Block { statements, .. } => {
                statements.iter().any(|item| Self::jumps_to(item, label))
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::jumps_to(then, label)
                    || otherwise
                        .as_ref()
                        .is_some_and(|otherwise| Self::jumps_to(otherwise, label))
            }
            _ => false,
        }
    }

    fn expand_shared_goto_tails(
        block: &StructuredStatement,
        tails: &IndexMap<Arc<str>, SharedGotoTail>,
        scope: JumpScope,
    ) -> StructuredStatement {
        StructuredStatementFactory::block(
            Self::block_statements(block)
                .iter()
                .map(|statement| Self::expand_shared_goto_tails_in(statement, tails, scope)),
        )
    }

    fn expand_shared_goto_tails_in(
        statement: &StructuredStatement,
        tails: &IndexMap<Arc<str>, SharedGotoTail>,
        scope: JumpScope,
    ) -> StructuredStatement {
        if let StructuredStatement::Goto { target_label, .. } = statement {
            return match tails.get(&**target_label) {
                Some(tail) if tail.free.same_meaning(tail.scope, scope) => {
                    StructuredStatementFactory::block(
                        tail.body
                            .iter()
                            .cloned()
                            .chain(std::iter::once(tail.exit.clone())),
                    )
                }
                _ => statement.clone(),
            };
        }

        if matches!(statement, StructuredStatement::Block { .. }) {
            Self::expand_shared_goto_tails(statement, tails, scope)
        } else {
            StructuredRewrite::map_children(statement, scope, &|child, child_scope| {
                Self::expand_shared_goto_tails(child, tails, child_scope)
            })
        }
    }

    fn remove_shared_goto_tails(
        block: &StructuredStatement,
        tails: &IndexMap<Arc<str>, SharedGotoTail>,
        remaining: &IndexMap<Arc<str>, i32>,
    ) -> StructuredStatement {
        let mut output: Vec<StructuredStatement> =
            Vec::with_capacity(Self::block_statements(block).len());
        let mut skip_to_exit = false;
        for statement in Self::block_statements(block).iter() {
            if skip_to_exit {
                if let StructuredStatement::Label { name, .. } = statement
                    && remaining.get(&**name).copied().unwrap_or(0) > 0
                {
                    skip_to_exit = false;
                } else {
                    if StructuredContinuation::always_transfers(statement) {
                        skip_to_exit = false;
                    }

                    continue;
                }
            }

            if matches!(statement, StructuredStatement::Label { .. })
                && let StructuredStatement::Label { name, .. } = statement
                && tails.contains_key(&**name)
            {
                skip_to_exit = true;
                continue;
            }

            output.push(Self::remove_shared_goto_tails_in(
                statement, tails, remaining,
            ));
        }

        StructuredStatementFactory::block(output)
    }

    fn remove_shared_goto_tails_in(
        statement: &StructuredStatement,
        tails: &IndexMap<Arc<str>, SharedGotoTail>,
        remaining: &IndexMap<Arc<str>, i32>,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => {
                Self::remove_shared_goto_tails(statement, tails, remaining)
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::remove_shared_goto_tails(then, tails, remaining)),
                otherwise: otherwise.as_ref().map(|otherwise| {
                    Box::new(Self::remove_shared_goto_tails(otherwise, tails, remaining))
                }),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::remove_shared_goto_tails(body, tails, remaining)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::remove_shared_goto_tails(body, tails, remaining)),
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
                body: Box::new(Self::remove_shared_goto_tails(body, tails, remaining)),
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
                body: Box::new(Self::remove_shared_goto_tails(body, tails, remaining)),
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
                body: Box::new(Self::remove_shared_goto_tails(body, tails, remaining)),
                evidence: evidence.clone(),
                is_lock: *is_lock,
            },
            StructuredStatement::Switch { .. } => Self::map_switch_bodies(statement, &|body| {
                Self::remove_shared_goto_tails(body, tails, remaining)
            }),
            StructuredStatement::Try { body, handler, .. } => Self::rebuild_try_body_handler(
                statement,
                Self::remove_shared_goto_tails(body, tails, remaining),
                Self::remove_shared_goto_tails(handler, tails, remaining),
            ),
            _ => statement.clone(),
        }
    }

    /// 标签紧跟一条 goto，中间没有别的语句——那就是一个纯中转点。
    fn collect_forwarding(
        block: &StructuredStatement,
        forwarding: &mut IndexMap<Arc<str>, Arc<str>>,
    ) {
        let statements = Self::block_statements(block);
        for index in 0..statements.len().saturating_sub(1) {
            if let StructuredStatement::Label { name, .. } = &statements[index]
                && let StructuredStatement::Goto { target_label, .. } = &statements[index + 1]
                && name != target_label
            {
                forwarding.insert(name.clone(), target_label.clone());
            }
        }

        for statement in statements.iter() {
            for nested in StructuredBlocks::children(statement) {
                Self::collect_forwarding(&nested, forwarding);
            }
        }
    }

    fn redirect_gotos(
        block: &StructuredStatement,
        forwarding: &IndexMap<Arc<str>, Arc<str>>,
    ) -> StructuredStatement {
        StructuredStatementFactory::block(
            Self::block_statements(block)
                .iter()
                .map(|statement| Self::redirect_gotos_in(statement, forwarding)),
        )
    }

    fn redirect_gotos_in(
        statement: &StructuredStatement,
        forwarding: &IndexMap<Arc<str>, Arc<str>>,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Goto {
                target_label,
                evidence,
            } => match forwarding.get(&**target_label) {
                Some(target) => StructuredStatement::Goto {
                    target_label: target.clone(),
                    evidence: evidence.clone(),
                },
                None => statement.clone(),
            },
            StructuredStatement::Block { .. } => Self::redirect_gotos(statement, forwarding),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::redirect_gotos(then, forwarding)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::redirect_gotos(otherwise, forwarding))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::redirect_gotos(body, forwarding)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::redirect_gotos(body, forwarding)),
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
                body: Box::new(Self::redirect_gotos(body, forwarding)),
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
                body: Box::new(Self::redirect_gotos(body, forwarding)),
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
                body: Box::new(Self::redirect_gotos(body, forwarding)),
                evidence: evidence.clone(),
                is_lock: *is_lock,
            },
            StructuredStatement::Switch { .. } => {
                Self::map_switch_bodies(statement, &|body| Self::redirect_gotos(body, forwarding))
            }
            StructuredStatement::Try { body, handler, .. } => Self::rebuild_try_body_handler(
                statement,
                Self::redirect_gotos(body, forwarding),
                Self::redirect_gotos(handler, forwarding),
            ),
            _ => statement.clone(),
        }
    }

    fn drop_fallthrough_gotos(block: &StructuredStatement) -> StructuredStatement {
        let nested: Vec<StructuredStatement> = Self::block_statements(block)
            .iter()
            .map(Self::rewrite_nested)
            .collect();
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(nested.len());
        for index in 0..nested.len() {
            let mut current = nested[index].clone();
            if index + 1 < nested.len()
                && let StructuredStatement::Label { name, .. } = &nested[index + 1]
            {
                if let StructuredStatement::Goto { target_label, .. } = &current
                    && target_label == name
                {
                    continue;
                }

                current = Self::strip_trailing_goto(&current, name);
            }

            output.push(current);
        }

        StructuredStatementFactory::block(output)
    }
    /// `if (c) goto L; 工作; L:` 就是源码里的 `if (!c) 工作;`。
    /// `if (c) { 干活; goto L; } 另一臂; L:` 则是 `if (c) 干活; else 另一臂;`。
    /// 切汇合边时常留下这两种「跳过一段再汇合」；中间不能夹标签——那是别人的落点。
    ///
    /// 汇合标签在外层 if 之后、goto 落在内层 then 里时，同一条规则仍成立：
    /// `if (outer) { if (c) { 干活; goto L; } 另一臂; } L:`
    /// 收成 `if (outer) { if (c) 干活; else 另一臂; } L:`。
    pub(crate) fn drop_skip_gotos(
        block: &StructuredStatement,
        budget: Option<&StructuredDuplicationBudget>,
    ) -> StructuredStatement {
        Self::drop_skip_gotos_core(block, budget, None)
    }

    fn drop_skip_gotos_with_following(
        block: &StructuredStatement,
        budget: Option<&StructuredDuplicationBudget>,
        following_labels: Option<&HashSet<Arc<str>>>,
    ) -> StructuredStatement {
        Self::drop_skip_gotos_core(block, budget, following_labels)
    }

    fn drop_skip_gotos_core(
        block: &StructuredStatement,
        budget: Option<&StructuredDuplicationBudget>,
        following_labels: Option<&HashSet<Arc<str>>>,
    ) -> StructuredStatement {
        let statements = Self::block_statements(block);
        let mut nested: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        for index in 0..statements.len() {
            // 传给内层的"后续标签"只能是内层结束后**立刻**到达的：本块里紧跟着的标签，以及本语句已是块尾时
            // 外层传下来的那些。中间还隔着语句（`return`）的标签不能传——内层会把 `if (c) goto L; S` 改成
            // `if (!c) { S }`，让 goto 那条路掉进本该被跳过的中间语句里。那种情形由下面的
            // NearestEscapedSkip 把中间语句推进内层处理。
            let immediate = Self::immediate_labels_after(statements, index, following_labels);
            nested.push(Self::rewrite_skip_nested(
                &statements[index],
                budget,
                &immediate,
            ));
        }

        let mut output: Vec<StructuredStatement> = Vec::with_capacity(nested.len());
        let mut index = 0usize;
        while index < nested.len() {
            // `if (!a) { if (!b) goto L; } 工作; L:`：goto 走到当且仅当 !a && !b，工作就是 `if (a || b) 工作;`（条件求值次序不变）。
            // 交给下面的 TerminalThenSkip / escaped skip 会把工作抄进每条不跳的路径，写成 `if (!a) { if (b) 工作; } else 工作;`。
            if let StructuredStatement::If { evidence, .. } = &nested[index]
                && let Some(conjunction) = Self::conjunction_skip(&nested[index])
                && conjunction.conditions.len() > 1
                && let Some(guarded) =
                    Self::skip_range(&nested, index, &conjunction.label, following_labels)
                && !guarded.is_empty()
                && guarded
                    .iter()
                    .all(|item| !matches!(item, StructuredStatement::Label { .. }))
            {
                let consumed = guarded.len();
                output.push(StructuredStatement::If {
                    condition: Self::any_negated(&conjunction.conditions),
                    then: Box::new(StructuredStatementFactory::block(guarded)),
                    otherwise: None,
                    evidence: evidence.clone(),
                });
                index += consumed;
                index += 1;
                continue;
            }

            if let StructuredStatement::If { then, .. } = &nested[index]
                && Self::trailing_goto(then).is_none()
                && let Some(converted) = Self::terminal_then_skip(
                    &nested[index],
                    &nested,
                    index,
                    following_labels,
                    budget,
                )
            {
                let consumed = converted.1;
                output.push(converted.0);
                index += consumed;
                index += 1;
                continue;
            }

            // if (c) { …; goto L; } else { … } 工作; L: 之类（含 Else 的 guard 跳转）：
            // 无 Else 时翻转成 if (!c) 工作；Else 存在且 Then 只是那条 goto 时把工作接到 Else 后。
            let mut handled_by_guard_skip = false;
            if let StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } = &nested[index]
                && let Some(skip) = Self::trailing_goto(then)
                && let Some(skipped) =
                    Self::skip_range(&nested, index, &skip.label, following_labels)
                && skipped
                    .iter()
                    .all(|item| !matches!(item, StructuredStatement::Label { .. }))
            {
                if otherwise.is_none() {
                    let skipped_block = StructuredStatementFactory::block(skipped.clone());
                    let statement = if Self::block_statements(&skip.body).is_empty() {
                        StructuredStatement::If {
                            condition: StructuredStatementFactory::negate(condition),
                            then: Box::new(skipped_block),
                            otherwise: None,
                            evidence: evidence.clone(),
                        }
                    } else {
                        StructuredStatement::If {
                            condition: condition.clone(),
                            then: Box::new(skip.body.clone()),
                            otherwise: Some(Box::new(skipped_block)),
                            evidence: evidence.clone(),
                        }
                    };
                    output.push(statement);
                    index += skipped.len();
                    index += 1;
                    handled_by_guard_skip = true;
                } else if Self::sole_goto(then).as_deref() == Some(&*skip.label) {
                    let Some(otherwise_block) = otherwise else {
                        unreachable!("checked above")
                    };
                    let mut otherwise_statements = Self::block_statements(otherwise_block).to_vec();
                    otherwise_statements.extend(skipped.iter().cloned());
                    output.push(StructuredStatement::If {
                        condition: StructuredStatementFactory::negate(condition),
                        then: Box::new(StructuredStatementFactory::block(otherwise_statements)),
                        otherwise: None,
                        evidence: evidence.clone(),
                    });
                    index += skipped.len();
                    index += 1;
                    handled_by_guard_skip = true;
                }
            }
            if handled_by_guard_skip {
                continue;
            }

            if matches!(&nested[index], StructuredStatement::If { .. })
                && let Some(escaped) =
                    Self::nearest_escaped_skip(&nested[index], &nested, index, following_labels)
                && !escaped.rest.iter().any(StructuredLabels::contains_label)
            {
                let StructuredStatement::If {
                    condition,
                    then,
                    otherwise,
                    evidence,
                } = &nested[index]
                else {
                    unreachable!("checked above")
                };
                let pushed_then =
                    Self::push_rest_into_skips_block(then, &escaped.label, &escaped.rest);
                let pushed_else = match otherwise {
                    Some(otherwise_block) => Self::push_rest_into_skips_block(
                        otherwise_block,
                        &escaped.label,
                        &escaped.rest,
                    ),
                    None => Some(StructuredStatementFactory::block(
                        escaped.rest.iter().cloned(),
                    )),
                };
                if let (Some(pushed_then), Some(pushed_else)) = (pushed_then, pushed_else) {
                    let outer = nested[index].clone();
                    let pushed = Self::normalize(&StructuredStatement::If {
                        condition: condition.clone(),
                        then: Box::new(pushed_then),
                        otherwise: Some(Box::new(pushed_else)),
                        evidence: evidence.clone(),
                    });
                    if Self::within_duplication_budget(&outer, &escaped.rest, &pushed, budget) {
                        let consumed = escaped.rest.len();
                        output.push(pushed);
                        index += consumed;
                        index += 1;
                        continue;
                    }
                }
            }

            output.push(nested[index].clone());
            index += 1;
        }

        StructuredStatementFactory::block(output)
    }

    /// `if (c1) { if (c2) { … if (cn) goto L; } }`：每层只包着下一层、都没有 else，最里层只有那条 goto，
    /// 条件都是 bool。goto 走到当且仅当 c1 && … && cn。
    fn conjunction_skip(guard: &StructuredStatement) -> Option<ConjunctionSkip> {
        let StructuredStatement::If {
            condition,
            then,
            otherwise,
            ..
        } = guard
        else {
            return None;
        };
        if otherwise.is_some() || !Self::is_boolean_valued(condition) {
            return None;
        }

        let flattened = StructuredBlocks::flatten(then);
        let visible: Vec<StructuredStatement> = Self::block_statements(&flattened)
            .iter()
            .filter(|statement| !StructuredContinuation::is_invisible(statement))
            .cloned()
            .collect();
        if visible.len() != 1 {
            return None;
        }
        match &visible[0] {
            StructuredStatement::Goto { target_label, .. } => Some(ConjunctionSkip {
                conditions: vec![condition.clone()],
                label: target_label.clone(),
            }),
            StructuredStatement::If { .. } => {
                let rest = Self::conjunction_skip(&visible[0])?;
                let mut conditions = vec![condition.clone()];
                conditions.extend(rest.conditions);
                Some(ConjunctionSkip {
                    conditions,
                    label: rest.label,
                })
            }
            _ => None,
        }
    }

    /// `!(c1 && … && cn)` 按 De Morgan 写成 `!c1 || … || !cn`，从左到右求值、短路处不变。
    fn any_negated(conditions: &[Arc<SemanticExpression>]) -> Arc<SemanticExpression> {
        let mut result = StructuredStatementFactory::negate(&conditions[0]);
        for condition in conditions.iter().skip(1) {
            let negated = StructuredStatementFactory::negate(condition);
            let ty = result.ty.clone();
            let evidence = result.evidence.union(&negated.evidence);
            result = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from("||"),
                    left: result.clone(),
                    right: negated,
                },
                ty,
                evidence,
            });
        }

        result
    }

    /// rest 要抄进每一条不跳 L 的落地路径。路径多、rest 大时抄出来的代码呈指数增长——一个字符
    /// 分派的解析循环（每个 case 都 `goto` 下一轮）能把三百行的方法抄成三万行。只允许
    /// 「几乎不复制」：多出来的语句数不超过 rest 自身大小（相当于多抄一份），或者 rest 很小
    /// （`return;` 一类）时多抄几份也无妨。超出预算就把 goto 如实留下。
    fn within_duplication_budget(
        outer: &StructuredStatement,
        rest: &[StructuredStatement],
        pushed: &StructuredStatement,
        budget: Option<&StructuredDuplicationBudget>,
    ) -> bool {
        let rest_size: i32 = rest.iter().map(Self::count_statements).sum();
        let growth = Self::count_statements(pushed) - Self::count_statements(outer) - rest_size;
        // 单次改写的上限之外，还要放得进本方法的累计额度（见 StructuredDuplicationBudget）。
        growth <= rest_size.max(8) && budget.is_none_or(|budget| budget.try_spend(growth))
    }

    pub(crate) fn count_statements(statement: &StructuredStatement) -> i32 {
        match statement {
            StructuredStatement::Block { statements, .. } => {
                statements.iter().map(Self::count_statements).sum()
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                1 + Self::count_statements(then)
                    + otherwise
                        .as_ref()
                        .map_or(0, |otherwise| Self::count_statements(otherwise))
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. } => 1 + Self::count_statements(body),
            StructuredStatement::Switch { cases, default, .. } => {
                1 + cases
                    .iter()
                    .map(|item| {
                        let StructuredStatement::SwitchCase { body, .. } = item else {
                            return 0;
                        };
                        Self::count_statements(body)
                    })
                    .sum::<i32>()
                    + Self::count_statements(default)
            }
            StructuredStatement::Try { body, handler, .. } => {
                1 + Self::count_statements(body) + Self::count_statements(handler)
            }
            _ => 1,
        }
    }

    /// 内层还留着跳到外层标签的 goto。一棵 if 里可以同时跳两个汇合点
    /// （先汇合再往下走）；每次只收「到 L 的 rest 里没有别人的标签」的最近 L，
    /// 更远的那个留给后面的 pass。不要求整棵树只有一个逃逸目标。
    fn nearest_escaped_skip(
        statement: &StructuredStatement,
        statements: &[StructuredStatement],
        index: usize,
        following_labels: Option<&HashSet<Arc<str>>>,
    ) -> Option<EscapedSkip> {
        let following = Self::labels_after(statements, index, following_labels);
        if following.is_empty() {
            return None;
        }

        let mut escaped: HashSet<Arc<str>> = HashSet::new();
        Self::collect_escaped_skips(statement, &mut escaped, &following);
        let mut nearest: Option<EscapedSkip> = None;
        for label in escaped.iter() {
            let Some(rest) = Self::skip_range(statements, index, label, following_labels) else {
                continue;
            };
            if rest.is_empty()
                || rest
                    .iter()
                    .any(|item| matches!(item, StructuredStatement::Label { .. }))
            {
                continue;
            }

            if nearest
                .as_ref()
                .is_none_or(|current| rest.len() < current.rest.len())
            {
                nearest = Some(EscapedSkip {
                    label: label.clone(),
                    rest,
                });
            }
        }

        nearest
    }

    fn collect_escaped_skips(
        statement: &StructuredStatement,
        escaped: &mut HashSet<Arc<str>>,
        following_labels: &HashSet<Arc<str>>,
    ) {
        match statement {
            StructuredStatement::Goto { target_label, .. }
                if following_labels.contains(&**target_label) =>
            {
                escaped.insert(target_label.clone());
            }
            StructuredStatement::Block { statements, .. } => {
                for child in statements.iter() {
                    Self::collect_escaped_skips(child, escaped, following_labels);
                }
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::collect_escaped_skips(then, escaped, following_labels);
                if let Some(otherwise) = otherwise {
                    Self::collect_escaped_skips(otherwise, escaped, following_labels);
                }
            }
            _ => {}
        }
    }

    /// 把「if 与标签 L 之间的那段 rest」推进 if 里去：跳到 L 的路径跳过 rest，其它每一条
    /// 走到块尾的路径都必须先执行 rest 再落到 L。以前只在 `if (c) goto L` 那一处补 rest，
    /// 块尾不是这种形状的路径（`else { SetResult(); }` 之后本该 `return`）就把 rest 丢了——
    /// async MoveNext 的 state 1 会直接掉进下一段 await。现在块尾没被终结、也没被内层 if 接管时，
    /// 一律把 rest 接在块尾。
    ///
    /// 含 `goto L` 的语句不在块尾时（`if (p) { …goto L… } j++; goto Head;`），跳 L 的路径
    /// 推完之后会从这句落出来，不能再执行块里后面的语句：后面的语句连同 rest 一起推进这句的各条落出路径。
    /// 要抄的语句里有标签时返回空（抄两份就是两个同名落点），调用方保持原样。
    fn push_rest_into_skips_block(
        block: &StructuredStatement,
        label: &str,
        rest: &[StructuredStatement],
    ) -> Option<StructuredStatement> {
        let source = Self::block_statements(block);
        let mut statements: Vec<StructuredStatement> = Vec::with_capacity(source.len());
        let mut last_handled_rest = false;
        for index in 0..source.len() {
            // `if (c) goto L; S…`：goto 那条路跳过本块剩下的 S 和 rest；另一条路先 S 再 rest。
            // 剩下的 S 得一起搬进分支里，不能只把 rest 塞进去。
            if let StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } = &source[index]
                && let Some(skip) = Self::trailing_goto(then)
                && &*skip.label == label
                && (otherwise.is_none() || Self::block_statements(&skip.body).is_empty())
            {
                let following: Vec<StructuredStatement> = source[(index + 1)..].to_vec();
                if let Some(work) = otherwise
                    && Self::block_statements(&skip.body).is_empty()
                {
                    let mut combined = Self::block_statements(work).to_vec();
                    combined.extend(following.iter().cloned());
                    let inner = Self::push_rest_into_skips_block(
                        &StructuredStatementFactory::block(combined),
                        label,
                        rest,
                    )?;
                    statements.push(StructuredStatement::If {
                        condition: StructuredStatementFactory::negate(condition),
                        then: Box::new(inner),
                        otherwise: None,
                        evidence: evidence.clone(),
                    });
                } else {
                    let inner = Self::push_rest_into_skips_block(
                        &StructuredStatementFactory::block(following),
                        label,
                        rest,
                    )?;
                    statements.push(if Self::block_statements(&skip.body).is_empty() {
                        StructuredStatement::If {
                            condition: StructuredStatementFactory::negate(condition),
                            then: Box::new(inner),
                            otherwise: None,
                            evidence: evidence.clone(),
                        }
                    } else {
                        StructuredStatement::If {
                            condition: condition.clone(),
                            then: Box::new(skip.body.clone()),
                            otherwise: Some(Box::new(inner)),
                            evidence: evidence.clone(),
                        }
                    });
                }

                last_handled_rest = true;
                break;
            }

            if index < source.len() - 1 && Self::contains_goto_to(&source[index], label) {
                let following: Vec<StructuredStatement> = source[(index + 1)..].to_vec();
                if following.iter().any(StructuredLabels::contains_label) {
                    return None;
                }
                let mut combined_rest = following.clone();
                combined_rest.extend(rest.iter().cloned());
                let (pushed, _) =
                    Self::push_rest_into_skips_statement(&source[index], label, &combined_rest);
                let pushed = pushed?;
                statements.push(pushed);
                last_handled_rest = true;
                break;
            }

            let (rewritten, handled_rest) =
                Self::push_rest_into_skips_statement(&source[index], label, rest);
            let rewritten = rewritten?;
            statements.push(rewritten);
            last_handled_rest = handled_rest;
        }

        if statements.is_empty()
            || (!last_handled_rest && !Self::ends_control_flow(statements.last().expect("checked")))
        {
            statements.extend(rest.iter().cloned());
        }

        Some(StructuredStatementFactory::block(statements))
    }

    fn contains_goto_to(statement: &StructuredStatement, label: &str) -> bool {
        match statement {
            StructuredStatement::Goto { target_label, .. } => &**target_label == label,
            StructuredStatement::Block { statements, .. } => statements
                .iter()
                .any(|item| Self::contains_goto_to(item, label)),
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::contains_goto_to(then, label)
                    || otherwise
                        .as_ref()
                        .is_some_and(|otherwise| Self::contains_goto_to(otherwise, label))
            }
            _ => false,
        }
    }

    /// 块尾这句之后控制流不会往下走：goto / return / throw / break / continue / 已证不返回。
    fn ends_control_flow(statement: &StructuredStatement) -> bool {
        match statement {
            StructuredStatement::Goto { .. }
            | StructuredStatement::Break { .. }
            | StructuredStatement::Continue { .. } => true,
            StructuredStatement::Semantic { statement, .. }
                if matches!(
                    statement.kind,
                    SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. }
                ) =>
            {
                true
            }
            StructuredStatement::Semantic { statement, .. } => {
                SyntheticNoreturn::is_terminator(statement)
            }
            StructuredStatement::Block { statements, .. } => {
                !statements.is_empty()
                    && Self::ends_control_flow(statements.last().expect("checked"))
            }
            _ => false,
        }
    }

    /// 返回改写结果，以及这句是否已经自己安排好了 rest（两臂都以 rest 或跳转收尾）。
    /// 推不进去（要抄的语句里有标签）时结果为空。
    fn push_rest_into_skips_statement(
        statement: &StructuredStatement,
        label: &str,
        rest: &[StructuredStatement],
    ) -> (Option<StructuredStatement>, bool) {
        // 里面根本没有跳到 L 的 goto：不必往两臂里各抄一份 rest，让所在块在它后面接一次就够。
        if !Self::contains_goto_to(statement, label) {
            return (Some(statement.clone()), false);
        }

        match statement {
            StructuredStatement::Block { .. } => (
                Self::push_rest_into_skips_block(statement, label, rest),
                true,
            ),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => {
                // C# 此处解析到 Block 重载（Then/Else 均为 Block 类型），
                // 两臂都走块版 `PushRestIntoSkips(Block)`，判空亦为块判空。
                let then_block = Self::push_rest_into_skips_block(then, label, rest);
                let otherwise_owned = otherwise.as_ref().map_or_else(
                    || StructuredStatementFactory::block(Vec::<StructuredStatement>::new()),
                    |otherwise| (**otherwise).clone(),
                );
                let otherwise_block =
                    Self::push_rest_into_skips_block(&otherwise_owned, label, rest);
                match (then_block, otherwise_block) {
                    (Some(then_block), Some(otherwise_block)) => (
                        Some(Self::normalize(&StructuredStatement::If {
                            condition: condition.clone(),
                            then: Box::new(then_block),
                            otherwise: Some(Box::new(otherwise_block)),
                            evidence: evidence.clone(),
                        })),
                        true,
                    ),
                    _ => (None, true),
                }
            }
            _ => (Some(statement.clone()), false),
        }
    }

    fn rewrite_skip_nested(
        statement: &StructuredStatement,
        budget: Option<&StructuredDuplicationBudget>,
        following_labels: &HashSet<Arc<str>>,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => {
                Self::drop_skip_gotos_with_following(statement, budget, Some(following_labels))
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => Self::normalize(&StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::drop_skip_gotos_with_following(
                    then,
                    budget,
                    Some(following_labels),
                )),
                otherwise: otherwise.as_ref().map(|otherwise| {
                    Box::new(Self::drop_skip_gotos_with_following(
                        otherwise,
                        budget,
                        Some(following_labels),
                    ))
                }),
                evidence: evidence.clone(),
            }),
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::drop_skip_gotos(body, budget)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::drop_skip_gotos(body, budget)),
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
                body: Box::new(Self::drop_skip_gotos(body, budget)),
                evidence: evidence.clone(),
                extra_initializers: extra_initializers.clone(),
                extra_iterators: extra_iterators.clone(),
            },
            StructuredStatement::Switch { .. } => {
                Self::map_switch_bodies(statement, &|body| Self::drop_skip_gotos(body, budget))
            }
            StructuredStatement::Try { body, handler, .. } => Self::rebuild_try_body_handler(
                statement,
                Self::drop_skip_gotos(body, budget),
                Self::drop_skip_gotos(handler, budget),
            ),
            _ => statement.clone(),
        }
    }

    /// 本块里 `index` 之后会出现的标签，并上外层顺序续流上的标签。
    /// 循环/switch 体不往里传——那里的跳转是 break/continue，不是「跳过一段再汇合」。
    ///
    /// `index` 这句结束后不经任何别的语句就能到达的标签：紧跟其后的连续标签，
    /// 若这串标签一直排到块尾，再并上外层的续流标签。
    fn immediate_labels_after(
        statements: &[StructuredStatement],
        index: usize,
        inherited: Option<&HashSet<Arc<str>>>,
    ) -> HashSet<Arc<str>> {
        let mut labels: HashSet<Arc<str>> = HashSet::new();
        let mut next = index + 1;
        // ABI 占位赋值、合成 noreturn 这类不可见语句不算"中间隔着的语句"。
        while next < statements.len()
            && (matches!(&statements[next], StructuredStatement::Label { .. })
                || StructuredContinuation::is_invisible(&statements[next]))
        {
            if let StructuredStatement::Label { name, .. } = &statements[next] {
                labels.insert(name.clone());
            }

            next += 1;
        }

        if next >= statements.len()
            && let Some(inherited) = inherited
        {
            labels.extend(inherited.iter().cloned());
        }

        labels
    }

    fn labels_after(
        statements: &[StructuredStatement],
        index: usize,
        inherited: Option<&HashSet<Arc<str>>>,
    ) -> HashSet<Arc<str>> {
        let mut labels: HashSet<Arc<str>> = inherited.cloned().unwrap_or_default();
        for next in (index + 1)..statements.len() {
            if let StructuredStatement::Label { name, .. } = &statements[next] {
                labels.insert(name.clone());
            }
        }

        labels
    }

    /// 被 `goto L` 跳过的那段。L 在本块里就切到标签前；L 在外层续流上则吃掉本块剩余语句。
    pub(crate) fn skip_range(
        statements: &[StructuredStatement],
        index: usize,
        label: &str,
        following_labels: Option<&HashSet<Arc<str>>>,
    ) -> Option<Vec<StructuredStatement>> {
        if let Some(label_index) = Self::index_of_label(statements, index + 1, label)
            && label_index >= index + 1
        {
            return Some(statements[(index + 1)..label_index].to_vec());
        }

        if following_labels.is_some_and(|following| following.contains(label))
            && index + 1 < statements.len()
        {
            return Some(statements[(index + 1)..].to_vec());
        }

        None
    }

    fn trailing_goto(block: &StructuredStatement) -> Option<TrailingSkip> {
        let flattened = StructuredBlocks::flatten(block);
        let mut visible: Vec<StructuredStatement> = Self::block_statements(&flattened)
            .iter()
            .filter(|statement| !StructuredContinuation::is_invisible(statement))
            .cloned()
            .collect();
        let label = match visible.last() {
            Some(StructuredStatement::Goto { target_label, .. }) => target_label.clone(),
            _ => return None,
        };
        visible.pop();
        Some(TrailingSkip {
            body: StructuredStatementFactory::block(visible),
            label,
        })
    }

    fn sole_goto(block: &StructuredStatement) -> Option<Arc<str>> {
        let statements = Self::block_statements(block);
        if statements.len() != 1 {
            return None;
        }
        match &statements[0] {
            StructuredStatement::Block { .. } => Self::sole_goto(&statements[0]),
            StructuredStatement::Goto { target_label, .. } => Some(target_label.clone()),
            _ => None,
        }
    }

    fn index_of_label(
        statements: &[StructuredStatement],
        start: usize,
        name: &str,
    ) -> Option<usize> {
        for index in start..statements.len() {
            if let StructuredStatement::Label {
                name: label_name, ..
            } = &statements[index]
                && &**label_name == name
            {
                return Some(index);
            }
        }

        None
    }

    fn rewrite_nested(statement: &StructuredStatement) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => Self::drop_fallthrough_gotos(statement),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => Self::normalize(&StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::drop_fallthrough_gotos(then)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::drop_fallthrough_gotos(otherwise))),
                evidence: evidence.clone(),
            }),
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::drop_fallthrough_gotos(body)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::drop_fallthrough_gotos(body)),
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
                body: Box::new(Self::drop_fallthrough_gotos(body)),
                evidence: evidence.clone(),
                extra_initializers: extra_initializers.clone(),
                extra_iterators: extra_iterators.clone(),
            },
            StructuredStatement::Switch { .. } => {
                Self::map_switch_bodies(statement, &|body| Self::drop_fallthrough_gotos(body))
            }
            StructuredStatement::Try { body, handler, .. } => Self::rebuild_try_body_handler(
                statement,
                Self::drop_fallthrough_gotos(body),
                Self::drop_fallthrough_gotos(handler),
            ),
            _ => statement.clone(),
        }
    }

    /// 空分支归一。运行期检查被消掉、块尾 goto 被删掉之后，常剩下 `if (c) { } else { … }`：
    /// 真正要做的事全在 else 里，而 then 是空的。取反条件把它写成源码的样子。
    fn normalize(statement: &StructuredStatement) -> StructuredStatement {
        let StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } = statement
        else {
            return statement.clone();
        };
        let otherwise_block = match otherwise {
            Some(otherwise) if !Self::block_statements(otherwise).is_empty() => {
                Some((**otherwise).clone())
            }
            _ => None,
        };
        if !Self::block_statements(then).is_empty() {
            return StructuredStatement::If {
                condition: condition.clone(),
                then: then.clone(),
                otherwise: otherwise_block.map(Box::new),
                evidence: evidence.clone(),
            };
        }

        match otherwise_block {
            None => StructuredStatement::If {
                condition: condition.clone(),
                then: then.clone(),
                otherwise: None,
                evidence: evidence.clone(),
            },
            Some(otherwise_block) => StructuredStatement::If {
                condition: StructuredStatementFactory::negate(condition),
                then: Box::new(otherwise_block),
                otherwise: None,
                evidence: evidence.clone(),
            },
        }
    }

    /// 语句尾部那条「跳到紧接着的标签」的 goto。分支两侧都要看：源码里的 `if` 只写一侧，
    /// 另一侧本来就是落下来。
    fn strip_trailing_goto(statement: &StructuredStatement, label: &str) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { statements, .. } => {
                StructuredStatementFactory::block(Self::without(statements, label))
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => {
                let then_block = StructuredStatementFactory::block(Self::without(
                    Self::block_statements(then),
                    label,
                ));
                let mut otherwise_block = otherwise.as_ref().map(|otherwise| {
                    StructuredStatementFactory::block(Self::without(
                        Self::block_statements(otherwise),
                        label,
                    ))
                });
                if otherwise_block
                    .as_ref()
                    .is_some_and(|block| Self::block_statements(block).is_empty())
                {
                    otherwise_block = None;
                }

                // 条件为真那侧空了：把条件取反，让本来落下来的那一侧成为 then。
                if Self::block_statements(&then_block).is_empty()
                    && let Some(otherwise_block) = otherwise_block
                {
                    return StructuredStatement::If {
                        condition: StructuredStatementFactory::negate(condition),
                        then: Box::new(otherwise_block),
                        otherwise: None,
                        evidence: evidence.clone(),
                    };
                }

                StructuredStatement::If {
                    condition: condition.clone(),
                    then: Box::new(then_block),
                    otherwise: otherwise_block.map(Box::new),
                    evidence: evidence.clone(),
                }
            }
            // try 体（和 catch 臂）的尾巴落下去就是 try 之后：finally 照样执行。
            StructuredStatement::Try {
                body,
                handler,
                is_finally,
                ..
            } => Self::rebuild_try_body_handler(
                statement,
                StructuredStatementFactory::block(Self::without(
                    Self::block_statements(body),
                    label,
                )),
                if *is_finally {
                    (**handler).clone()
                } else {
                    StructuredStatementFactory::block(Self::without(
                        Self::block_statements(handler),
                        label,
                    ))
                },
            ),
            _ => statement.clone(),
        }
    }

    fn without(statements: &[StructuredStatement], label: &str) -> Vec<StructuredStatement> {
        if let Some(StructuredStatement::Goto { target_label, .. }) = statements.last()
            && &**target_label == label
        {
            return statements[..statements.len() - 1].to_vec();
        }

        // 尾部是分支时再往里剥一层：两侧都跳向同一个紧邻标签的形状很常见。
        // NOTE(port): C# 以 `!ReferenceEquals(stripped, last)` 判定是否剥动；
        // Rust 以结构不等代之——剥不动时返回等价的新节点，输出结构上无区别。
        if let Some(last) = statements.last()
            && matches!(
                last,
                StructuredStatement::If { .. }
                    | StructuredStatement::Block { .. }
                    | StructuredStatement::Try { .. }
            )
        {
            let stripped = Self::strip_trailing_goto(last, label);
            if stripped != *last {
                let mut result = statements[..statements.len() - 1].to_vec();
                result.push(stripped);
                return result;
            }
        }

        statements.to_vec()
    }

    fn collect_targets(statement: &StructuredStatement, targets: &mut HashSet<Arc<str>>) {
        match statement {
            StructuredStatement::Goto { target_label, .. } => {
                targets.insert(target_label.clone());
            }
            StructuredStatement::Block { statements, .. } => {
                for child in statements.iter() {
                    Self::collect_targets(child, targets);
                }
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::collect_targets(then, targets);
                if let Some(alternative) = otherwise {
                    Self::collect_targets(alternative, targets);
                }
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. }
            | StructuredStatement::ForEach { body, .. }
            | StructuredStatement::Using { body, .. } => {
                Self::collect_targets(body, targets);
            }
            StructuredStatement::Switch { cases, default, .. } => {
                for item in cases.iter() {
                    if let StructuredStatement::SwitchCase { body, .. } = item {
                        Self::collect_targets(body, targets);
                    }
                }

                Self::collect_targets(default, targets);
            }
            StructuredStatement::Try { .. } => {
                for child in Self::try_all_blocks(statement).iter() {
                    Self::collect_targets(child, targets);
                }
            }
            _ => {}
        }
    }

    fn drop_unused_labels(
        block: &StructuredStatement,
        referenced: &HashSet<Arc<str>>,
    ) -> StructuredStatement {
        StructuredStatementFactory::block(
            Self::block_statements(block)
                .iter()
                .filter(|statement| {
                    !(matches!(statement, StructuredStatement::Label { name, .. }
                        if !referenced.contains(&**name)))
                })
                .map(|statement| Self::drop_unused_labels_in(statement, referenced)),
        )
    }

    fn drop_unused_labels_in(
        statement: &StructuredStatement,
        referenced: &HashSet<Arc<str>>,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => Self::drop_unused_labels(statement, referenced),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::drop_unused_labels(then, referenced)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::drop_unused_labels(otherwise, referenced))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::drop_unused_labels(body, referenced)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::drop_unused_labels(body, referenced)),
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
                body: Box::new(Self::drop_unused_labels(body, referenced)),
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
                body: Box::new(Self::drop_unused_labels(body, referenced)),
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
                body: Box::new(Self::drop_unused_labels(body, referenced)),
                evidence: evidence.clone(),
                is_lock: *is_lock,
            },
            StructuredStatement::Switch { .. } => Self::map_switch_bodies(statement, &|body| {
                Self::drop_unused_labels(body, referenced)
            }),
            StructuredStatement::Try { .. } => Self::try_map_blocks(statement, &|block| {
                Self::drop_unused_labels(block, referenced)
            }),
            _ => statement.clone(),
        }
    }
}

/// C# `ContinueTail` 记录（Scope 为标签处 break / continue 的归属）。
#[derive(Clone)]
struct ContinueTail {
    body: Vec<StructuredStatement>,
    exit: StructuredStatement,
    remove_label: bool,
    scope: JumpScope,
    free: FreeJumps,
}

impl ContinueTail {
    fn new(
        body: Vec<StructuredStatement>,
        exit: StructuredStatement,
        remove_label: bool,
        scope: JumpScope,
    ) -> Self {
        let free = FreeJumps::of_statements(body.iter().chain(std::iter::once(&exit)));
        Self {
            body,
            exit,
            remove_label,
            scope,
            free,
        }
    }
}

/// C# `SharedGotoTail` 记录（Scope 为标签处 break / continue 的归属，见 `ContinueTail`）。
#[derive(Clone)]
struct SharedGotoTail {
    body: Vec<StructuredStatement>,
    exit: StructuredStatement,
    scope: JumpScope,
    free: FreeJumps,
}

impl SharedGotoTail {
    fn new(body: Vec<StructuredStatement>, exit: StructuredStatement) -> Self {
        let free = FreeJumps::of_statements(body.iter().chain(std::iter::once(&exit)));
        Self {
            body,
            exit,
            scope: JumpScope::root(None),
            free,
        }
    }
}

/// C# `DispatchTarget` 记录。
#[derive(Clone)]
struct DispatchTarget {
    condition: Arc<SemanticExpression>,
    then_label: Arc<str>,
    else_label: Arc<str>,
    evidence: EvidenceSet,
}

/// C# `EscapedSkip` 记录。
struct EscapedSkip {
    label: Arc<str>,
    rest: Vec<StructuredStatement>,
}

/// C# `ConjunctionSkip` 返回元组。
struct ConjunctionSkip {
    conditions: Vec<Arc<SemanticExpression>>,
    label: Arc<str>,
}

/// C# `TrailingGoto` 返回元组。
struct TrailingSkip {
    body: StructuredStatement,
    label: Arc<str>,
}
