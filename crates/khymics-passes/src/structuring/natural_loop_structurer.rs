//! Port of `Khymics.Decompiler/Structuring/NaturalLoopStructurer.cs` (3073 lines):
//! `RegionStructurer` 的自然循环归约 partial（while / do-while / for 尾巴 /
//! 无出口循环 / 多出口 `while (true)` + goto 出口 / 两出口循环等形状）。
//!
//! NOTE(port): 本文件是 `impl RegionStructurer` 的一部分（与
//! `region_structurer.rs` 同一类型），只依赖主文件公开面（`pub(crate)`）：
//! - 字段：`graph`、`analysis`、`coverage`、`visited`、`absorbed`、
//!   `cut_targets`、`jump_labels`、`failures`；
//! - 模块级函数（主文件）：`trace_structure() -> bool`、`multi_exit_loop() -> bool`；
//! - 关联函数：`falls_through(&StructuredStatement) -> bool`（static）、
//!   `goto_targets(&StructuredStatement) -> HashSet<i32>`（static）、
//!   `goto_arm(i32, &EvidenceSet) -> StructuredStatement`（static）、
//!   `exception_edge_of(&ControlFlowNode) -> Option<StructuredControlFlowEdge>`（static）；
//! - 方法：`failure_mark(&self) -> usize`、`rollback_failures(&mut self, usize)`、
//!   `note_failure(&mut self, &str)`、`snapshot_state(&self)` /
//!   `restore_state(&mut self, (Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>))`、
//!   `try_sequence(&mut self, i32, Option<i32>, &IndexSet<i32>, Option<&LoopContext>, Option<i32>, &mut StructuredStatement, &mut bool) -> bool`、
//!   `try_arm(&mut self, i32, i32, &IndexSet<i32>, Option<&LoopContext>, &mut StructuredStatement, &mut bool) -> bool`、
//!   `immediate_post_dominator(&self, i32) -> Option<i32>`、
//!   `reach_toward(&self, i32, Option<i32>, &IndexSet<i32>) -> IndexSet<i32>`、
//!   `unique_reach(&self, i32, i32, Option<i32>, &IndexSet<i32>) -> IndexSet<i32>`、
//!   `nearby_switch_targets(&self, i32, Option<i32>, &IndexSet<i32>) -> HashSet<i32>`、
//!   `first_reached(&self, i32, &HashSet<i32>, Option<i32>, &IndexSet<i32>) -> Option<i32>`、
//!   `first_shared_exit(&self, i32, &IndexSet<i32>, Option<i32>) -> Option<i32>`、
//!   `skip_to_join(&mut self, i32, Option<&LoopContext>, bool, &EvidenceSet) -> StructuredStatement`、
//!   `emit_goto_region(&mut self, &HashSet<i32>, &mut Vec<StructuredStatement>, Option<&LoopContext>, Option<i32>)`、
//!   `loop_exit_transfer(&mut self, &LoopContext, &EvidenceSet) -> StructuredStatement`、
//!   `is_shared_return_clause(&self, i32) -> bool`、
//!   `is_shared_terminating_tail(&mut self, i32) -> bool`（主文件实际为 `&mut self`，
//!   故 `try_breaking_clause_region`/`try_dead_end_region`/`breaking_clauses` 亦为 `&mut self`）、
//!   `throws_past_handler(&mut self, i32, i32) -> bool`、
//!   `fold_handler(&mut self, i32) -> i32`；
//! - 类型 `LoopContext`（主文件定义，字段 `pub(crate)`）：`nodes: IndexSet<i32>`、
//!   `continue_target: i32`、`exit: i32`、
//!   `continue_prelude: Arc<[StructuredStatement]>`、`header: i32`、
//!   `increment_target: Option<i32>`、
//!   `increment_prelude: Arc<[StructuredStatement]>`、
//!   `continue_trampolines: Option<IndexSet<i32>>`、
//!   `extra_exits: Option<IndexSet<i32>>`（用全字段字面量构造）。
//! NOTE(port): 本文件向主文件暴露的 `pub(crate)` 面（与主文件落盘调用点对齐，
//! 均为 out 参形态，内部另有 `Option` 形态的 `*_inner` 委托）：
//! `try_build_loop(&mut self, &NaturalLoop, &IndexSet<i32>, Option<&LoopContext>, &mut StructuredStatement, &mut Option<i32>) -> bool`、
//! `try_loop_conditional(&mut self, &SemanticStatement, &StructuredControlFlowEdge, &StructuredControlFlowEdge, Option<&LoopContext>, &IndexSet<i32>, Option<i32>, &mut Vec<StructuredStatement>, &mut Option<i32>, &mut bool) -> bool`、
//! `loop_action(&mut self, &StructuredControlFlowEdge, &LoopContext, Option<i32>) -> Option<StructuredStatement>`、
//! `absorb_continue_hop(&mut self, i32, &LoopContext)`。
//! NOTE(port): 本文件内部的 C# `bool + out` 方法落为 `Option<(StructuredStatement, Option<i32>)>`
//! （`None` = 失败；元组第二项 = `next`）；`TryLoopConditional` 内部落为
//! `(bool, Option<i32>, bool)` =（成功、`next`、`handled`），对外由 wrapper 转回 out 参。
//! `out List<int>? tail` 落为 `Option<Option<Vec<i32>>>`（外 `None` = 失败，
//! 内 `None` = 未摘尾巴）。`ImmutableHashSet<int>` 落为 `IndexSet<i32>`，
//! `ImmutableArray<StructuredStatement>` 落为 `Arc<[StructuredStatement]>`。
//! C# `StructuredStatement.Block` 在 Rust 是枚举变体；接受/返回块的方法
//! 一律用 `StructuredStatement`，块内语句经 `block_statements()` 取回。

use std::collections::{HashSet, VecDeque};
use std::sync::Arc;

use indexmap::IndexSet;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};

use super::control_flow_analysis::NaturalLoop;
use super::control_flow_graph::{ControlFlowNode, StructuredControlFlowEdge, StructuredEdgeKind};
use super::region_structurer::{LoopContext, RegionStructurer, multi_exit_loop, trace_structure};
use super::structured_ast::StructuredStatement;
use super::structured_blocks::StructuredBlocks;
use super::structured_continuation::StructuredContinuation;
use super::structured_dump::StructuredDump;
use super::structured_local_writes::StructuredLocalWrites;
use super::structured_statement_factory::StructuredStatementFactory;

impl RegionStructurer {
    /// 吸收死胡同出口时的规模上限。更大的区域更像循环之后的续流，别吞；
    /// 但整段只以 `return`/`throw` 收尾的提前退出可以更大——那是循环里的
    /// early-return，不是续流。
    const MAXIMUM_DEAD_END_BLOCKS: usize = 48;

    /// 主文件调用面（out 参形态，与主文件 `try_sequence` 同规）：
    /// 委托给 `try_build_loop_inner` 的 `Option` 结果。
    pub(crate) fn try_build_loop(
        &mut self,
        natural_loop: &NaturalLoop,
        allowed: &IndexSet<i32>,
        enclosing: Option<&LoopContext>,
        statement: &mut StructuredStatement,
        next: &mut Option<i32>,
    ) -> bool {
        *statement = empty_block();
        *next = None;
        match self.try_build_loop_inner(natural_loop, allowed, enclosing) {
            Some((built, following)) => {
                *statement = built;
                *next = following;
                true
            }
            None => false,
        }
    }

    fn try_build_loop_inner(
        &mut self,
        natural_loop_in: &NaturalLoop,
        allowed: &IndexSet<i32>,
        enclosing: Option<&LoopContext>,
    ) -> Option<(StructuredStatement, Option<i32>)> {
        let core_loop = self.absorb_dead_end_exits(natural_loop_in, allowed);
        let natural_loop = self.absorb_exception_handlers(&core_loop, allowed);
        let continuation = self.continuation_exits(&core_loop, &natural_loop);
        let exit_targets = self.collapse_switch_fanout_exits(&continuation, &natural_loop);
        if exit_targets.is_empty() {
            // 一条出口都没有：源码里的 `while (true) { …; yield return null; }`。
            // 这种循环之后没有续流，教科书的「出口唯一」前提对它不适用。
            let before_endless = self.snapshot_state();
            if let Some(result) = self.try_endless_loop(&natural_loop) {
                return Some(result);
            }

            self.restore_state(before_endless);
            self.note_failure(&format!(
                "B{} 是无出口循环，但循环体不能按 while (true) 归约。",
                natural_loop.header
            ));
            return None;
        }

        if exit_targets.len() == 2 {
            let before_two_exits = self.snapshot_state();
            let two_exit_mark = self.failure_mark();
            if let Some(result) = self.try_while_with_break(&natural_loop, &exit_targets, allowed) {
                self.rollback_failures(two_exit_mark);
                return Some(result);
            }

            self.restore_state(before_two_exits);
        }

        if exit_targets.len() > 2 {
            // 多条续流：`for` 的递增块、命中臂各自跳回同一段头链时就是这样。
            // while/do-while 的形状认不出来，但 `while (true) { … }` 加显式
            // goto 出口一样是结构化控制流，比整份方法摊成 label + goto 好得多。
            let before_many = self.snapshot_state();
            let many_mark = self.failure_mark();
            if multi_exit_loop()
                && let Some(result) = self.try_while_true_with_goto_exits(
                    &natural_loop,
                    &exit_targets,
                    allowed,
                    enclosing,
                )
            {
                self.rollback_failures(many_mark);
                return Some(result);
            }

            self.restore_state(before_many);
            let mut sorted = exit_targets.clone();
            sorted.sort_unstable();
            let list = sorted
                .iter()
                .map(|id| format!("B{id}"))
                .collect::<Vec<_>>()
                .join(", ");
            self.note_failure(&format!(
                "B{} 吸收死胡同后仍有 {} 个出口目标（{}），while/do-while 都要求唯一续流。",
                natural_loop.header,
                exit_targets.len(),
                list
            ));
            return None;
        }

        if trace_structure() {
            let mut nodes: Vec<i32> = natural_loop.nodes.iter().copied().collect();
            nodes.sort_unstable();
            let nodes_text = nodes
                .iter()
                .map(|id| id.to_string())
                .collect::<Vec<_>>()
                .join(",");
            let mut latches: Vec<i32> = natural_loop.latches.iter().copied().collect();
            latches.sort_unstable();
            let latches_text = latches
                .iter()
                .map(|id| id.to_string())
                .collect::<Vec<_>>()
                .join(",");
            let exits_text = exit_targets
                .iter()
                .map(|item| format!("B{item}"))
                .collect::<Vec<_>>()
                .join(",");
            let follow_text = if exit_targets.len() == 1 {
                format!("B{}", exit_targets[0])
            } else {
                "-".to_string()
            };
            eprintln!(
                "[structure loop] header=B{} nodes=[{}] latches=[{}] exits=[{}] follow={}",
                natural_loop.header, nodes_text, latches_text, exits_text, follow_text
            );
        }

        let follow = if exit_targets.len() == 1 {
            exit_targets[0]
        } else {
            self.prefer_header_exit(&natural_loop, &exit_targets)
        };
        let header_node = self.graph.nodes()[&natural_loop.header].clone();
        let header_terminator = StructuredStatementFactory::terminator(&header_node.block).cloned();
        let header_terminator_name = terminator_type_name(header_terminator.as_ref());
        if let Some(header_branch) = header_terminator.as_ref()
            && matches!(
                header_branch.kind,
                SemanticStatementKind::ConditionalBranch { .. }
            )
        {
            let inside: Vec<StructuredControlFlowEdge> = header_node
                .normal_successors()
                .iter()
                .filter(|edge| natural_loop.nodes.contains(&edge.target))
                .cloned()
                .collect();
            let outside: Vec<StructuredControlFlowEdge> = header_node
                .normal_successors()
                .iter()
                .filter(|edge| !natural_loop.nodes.contains(&edge.target))
                .cloned()
                .collect();
            if inside.len() == 1 && outside.len() == 1 {
                let before = self.snapshot_state();
                if let Some(result) = self.try_while(
                    &natural_loop,
                    header_branch,
                    &inside[0],
                    &outside[0],
                    follow,
                ) {
                    return Some(result);
                }

                self.restore_state(before);
            }
        }

        // 头不是条件并不等于不是循环：il2cpp 常把 `for` 旋成「无条件头 + 体末条件 +
        // 空 latch 回边」。那种先走 do-while，失败了再报形状。
        let before_do_while = self.snapshot_state();
        if let Some(result) = self.try_do_while(&natural_loop, follow) {
            return Some(result);
        }

        self.restore_state(before_do_while);

        // `while (Time.time < end) { …; yield return null; }`：头块先算 Time.time，
        // 条件在下一块，latch 是 yield 之后的 φ 拷贝回边。do-while 要条件贴在 latch 上，
        // 认不出；沿着头部那条只做赋值的直落链找到「一进一出」的条件才是 while。
        let before_header_chain = self.snapshot_state();
        if let Some(result) = self.try_while_from_header_chain(&natural_loop, follow) {
            return Some(result);
        }

        self.restore_state(before_header_chain);

        // 头链条件的两侧都还在环里：`while (Time.time < end || stillBusy) yield;`
        // 真正的出口在更后面的 if。1-in-1-out 的 while 认不出。
        let before_both_in = self.snapshot_state();
        if let Some(result) = self.try_while_true_from_header_if(&natural_loop, follow) {
            return Some(result);
        }

        self.restore_state(before_both_in);

        // 具名形状都不成立时，退到 `while (true) { … break; }`。仍是结构化控制流，
        // 比把整份方法摊成 label + goto 好得多。
        let before_while_true = self.snapshot_state();
        let failure_mark = self.failure_mark();
        if let Some(result) = self.try_while_true(&natural_loop, Some(follow)) {
            // 兜底成立，具名形状那几条不算数。
            self.rollback_failures(failure_mark);
            return Some(result);
        }

        self.restore_state(before_while_true);
        // 兜底也不成立时，它的原因比具名形状的更有诊断价值：具名形状本来就只覆盖
        // 特定写法，而 while (true) 失败说明循环体自身归约不掉。两条都留着。

        // 两个出口、头部又不带条件（`while (true) { try { if (!ok) …Throw; … if (t == End) break; … } catch { … } }` 里
        // 留在 try 外的两段收尾）：单出口的写法只认得一个，另一个写成 goto，和三个以上出口同一条路。
        if exit_targets.len() == 2 && multi_exit_loop() {
            let before_two_goto = self.snapshot_state();
            if let Some(result) = self.try_while_true_with_goto_exits(
                &natural_loop,
                &exit_targets,
                allowed,
                enclosing,
            ) {
                self.rollback_failures(failure_mark);
                return Some(result);
            }

            self.restore_state(before_two_goto);
        }

        let mut sorted_latches: Vec<i32> = natural_loop.latches.iter().copied().collect();
        sorted_latches.sort_unstable();
        let latch_list = sorted_latches
            .iter()
            .map(|id| format!("B{id}"))
            .collect::<Vec<_>>()
            .join(", ");
        self.note_failure(&format!(
            "B{} 的循环既非 while（头部终结符 {}）也非 do-while（latch {} 不满足「条件 latch 回边到 head、出口到 B{}」或「空 latch 回边、唯一前驱是到出口的条件」）。",
            natural_loop.header, header_terminator_name, latch_list, follow
        ));
        None
    }

    /// <summary>
    /// 无出口循环：<c>while (true) { …; yield return null; }</c>、消息泵、TMP 的
    /// EnvMapAnimator 那种每帧刷矩阵的协程。体内每条路径都回到头部，没有 break、
    /// return、也没有 throw 出口。
    ///
    /// 归约只要把体从头走到回边即可；循环之后没有续流，<c>next</c> 保持 null。
    /// 死胡同吸收会把体内的 throw 并进来，所以走到这里时出口集合真的是空的。
    /// </summary>
    fn try_endless_loop(
        &mut self,
        natural_loop: &NaturalLoop,
    ) -> Option<(StructuredStatement, Option<i32>)> {
        self.try_while_true(natural_loop, None)
    }

    /// <summary>循环体里有没有"离开循环"的手段（break / goto / return / throw）。</summary>
    /// <summary>体里有没有跳出这层循环的 break（switch 里的 break 只出 switch，内层循环的归内层）。</summary>
    fn breaks_out_of_loop(statement: &StructuredStatement) -> bool {
        match statement {
            StructuredStatement::Break { .. } => true,
            StructuredStatement::Block { .. } => block_statements(statement)
                .iter()
                .any(|item| Self::breaks_out_of_loop(item)),
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::breaks_out_of_loop(then)
                    || otherwise
                        .as_ref()
                        .is_some_and(|otherwise| Self::breaks_out_of_loop(otherwise))
            }
            StructuredStatement::Using { body, .. } => Self::breaks_out_of_loop(body),
            StructuredStatement::Try { .. } => StructuredBlocks::children(statement)
                .iter()
                .any(|item| Self::breaks_out_of_loop(item)),
            _ => false,
        }
    }

    fn try_while_true(
        &mut self,
        natural_loop: &NaturalLoop,
        exit: Option<i32>,
    ) -> Option<(StructuredStatement, Option<i32>)> {
        // 先试"体末有公共尾部"的写法。il2cpp 的 for 循环把 `i++` 放在所有 continue
        // 汇合之后，直接从头归约到回边会把那些 continue 边当成到不了汇合点的臂。
        let before_tail = self.snapshot_state();
        if let Some(result) = self.try_while_true_with_common_tail(natural_loop, exit) {
            return Some(result);
        }

        self.restore_state(before_tail);
        let header = natural_loop.header;
        let context = LoopContext {
            nodes: natural_loop.nodes.clone(),
            continue_target: header,
            exit: exit.unwrap_or(header),
            continue_prelude: Arc::from(Vec::<StructuredStatement>::new()),
            header,
            increment_target: None,
            increment_prelude: Arc::from(Vec::<StructuredStatement>::new()),
            continue_trampolines: None,
            extra_exits: None,
        };
        let mut body = empty_block();
        let mut reached_stop = false;
        if !self.try_sequence(
            header,
            None,
            &natural_loop.nodes,
            Some(&context),
            Some(header),
            &mut body,
            &mut reached_stop,
        ) {
            return None;
        }

        if !self.loop_nodes_consumed(natural_loop) {
            if trace_structure() {
                let mut left: Vec<i32> = natural_loop
                    .nodes
                    .iter()
                    .copied()
                    .filter(|id| {
                        !self.visited.contains(&id)
                            && !self.absorbed.contains(&id)
                            && self.graph.reachable().contains(id)
                    })
                    .collect();
                left.sort_unstable();
                let left_text = left
                    .iter()
                    .map(|id| format!("B{id}"))
                    .collect::<Vec<_>>()
                    .join(",");
                eprintln!(
                    "[structure loop-left] B{header} while (true) 体归约后环里仍有未消费的块：{left_text}"
                );
                if crate::cached_env!("IL2CPP_TRACE_LOOPBODY") == Some("1") {
                    eprintln!("{}", StructuredDump::render(&body));
                }
            }

            return None;
        }

        // **安全闸（语义正确性优先于形状）**：真出口必须**能从循环体里出去**。
        // 有一类首轮守卫形态（`if (len >= 1) { num = 0; …; num++; } while (num <= len-1)`）
        // 归约时会把出口判定整块吞掉，产物变成一个**永不退出**的 `while (true)`——
        // 那是错的代码，不是"不好看"。这里检查：有真出口、而体里没有任何离开循环的手段
        // （break / goto / return / throw）⇒ 放弃这条归约，让整份方法退回 label + goto
        // （形状差但**语义对**）。判据只看结构与出口存在性，与脚本、类型名、Unity 版本无关。
        if exit.is_some() && !StructuredStatementFactory::has_loop_exit(&body) {
            self.note_failure(&format!(
                "B{header} 的 while (true) 归约会让出口不可达（体里没有 break/goto/return/throw），放弃这条归约以免产出死循环。"
            ));
            return None;
        }

        let evidence = StructuredStatementFactory::node_evidence(&self.graph.nodes()[&header]);
        let statement = StructuredStatement::While {
            condition: true_constant(&evidence),
            body: Box::new(body),
            evidence,
        };
        Some((statement, exit))
    }

    /// <summary>
    /// 多出口循环：<c>while (true) { … }</c>，主续流写成 <c>break</c>，其余出口写成
    /// 显式 <c>goto</c>，标签由外层区域发。
    ///
    /// il2cpp 把 <c>for</c> 的递增编成挂在环外的跳板块，把「命中就跳回测试」编成另一条
    /// 回边：于是同一个源码循环在 CFG 上出现多个出口目标（递增块、命中臂、真正离开
    /// 循环的那条）。while/do-while 的形状都要求唯一续流，认不出就整份方法退回
    /// label + goto。这里按多出口归约，主续流取循环的直接后支配点，退一步取头部自己
    /// 那条假出口——判据只看出口集合与支配关系，不绑脚本、Unity 版本或 metadata 版本。
    /// </summary>
    fn try_while_true_with_goto_exits(
        &mut self,
        natural_loop: &NaturalLoop,
        exit_targets: &[i32],
        allowed: &IndexSet<i32>,
        enclosing: Option<&LoopContext>,
    ) -> Option<(StructuredStatement, Option<i32>)> {
        let follow = match self.immediate_post_dominator(natural_loop.header) {
            Some(post_dominator) if exit_targets.contains(&post_dominator) => post_dominator,
            _ => self.prefer_header_exit(natural_loop, exit_targets),
        };
        let extras: IndexSet<i32> = exit_targets
            .iter()
            .copied()
            .filter(|id| *id != follow)
            .collect();
        if trace_structure() {
            let mut sorted: Vec<i32> = extras.iter().copied().collect();
            sorted.sort_unstable();
            let extras_text = sorted
                .iter()
                .map(|id| format!("B{id}"))
                .collect::<Vec<_>>()
                .join(",");
            let inside = extras.iter().filter(|id| allowed.contains(*id)).count();
            eprintln!(
                "[structure loop-many] B{} follow=B{} extras={} inside={}/{}",
                natural_loop.header,
                follow,
                extras_text,
                inside,
                extras.len()
            );
        }

        // 标签得由外层区域发得出来：越出当前区域的出口走不了这条路，保持原来的失败。
        if !extras.iter().all(|id| allowed.contains(id)) {
            return None;
        }

        let before = self.snapshot_state();
        let header = natural_loop.header;
        let context = LoopContext {
            nodes: natural_loop.nodes.clone(),
            continue_target: header,
            exit: follow,
            continue_prelude: Arc::from(Vec::<StructuredStatement>::new()),
            header,
            increment_target: None,
            increment_prelude: Arc::from(Vec::<StructuredStatement>::new()),
            continue_trampolines: None,
            extra_exits: Some(extras.clone()),
        };
        let mut body = empty_block();
        let mut body_reached = false;
        let body_ok = self.try_sequence(
            header,
            None,
            &natural_loop.nodes,
            Some(&context),
            Some(header),
            &mut body,
            &mut body_reached,
        );
        let body = match body {
            body if body_ok && self.loop_nodes_consumed(natural_loop) => body,
            _ => {
                if trace_structure() {
                    let mark = self.failure_mark();
                    let skip = mark.saturating_sub(6);
                    let text = self.failures[skip..].join("；");
                    eprintln!(
                        "[structure loop-many] B{} 体归约失败：{}",
                        natural_loop.header, text
                    );
                }

                self.restore_state(before);
                return None;
            }
        };

        let evidence = StructuredStatementFactory::node_evidence(&self.graph.nodes()[&header]);
        let mut statements: Vec<StructuredStatement> = vec![StructuredStatement::While {
            condition: true_constant(&evidence),
            body: Box::new(body.clone()),
            evidence: evidence.clone(),
        }];
        let mut deferred: HashSet<i32> = HashSet::new();
        for extra in extras.iter().copied() {
            for id in self.reach_toward(extra, Some(follow), allowed) {
                if !self.visited.contains(&id) {
                    deferred.insert(id);
                }
            }
        }

        for extra in extras.iter().copied() {
            self.cut_targets.insert(extra);
        }

        // 次要出口的 goto 区域紧跟在循环后面：break 出来的主续流先越过它，不然顺着走进第一块。
        if !deferred.is_empty() && Self::breaks_out_of_loop(&body) {
            let skip = self.skip_to_join(follow, enclosing, false, &evidence);
            statements.push(skip);
        }

        self.emit_goto_region(&deferred, &mut statements, enclosing, Some(follow));
        let statement = StructuredStatementFactory::block(statements);
        Some((statement, Some(follow)))
    }

    /// <summary>
    /// 循环体末尾常有一段所有 continue 都要经过的公共尾部——源码里 <c>for</c> 的
    /// <c>i++</c>。把它从体里摘出来当汇合点，那些 <c>if (bad) continue;</c> 的边就自然
    /// 汇到那里（写成 if/else 链），尾部的载荷再追加到体末。
    ///
    /// 不摘的话，从头一路归约到回边，continue 边会被当成"到不了汇合点的臂"，
    /// 整个循环归约不掉。
    /// </summary>
    fn try_while_true_with_common_tail(
        &mut self,
        natural_loop: &NaturalLoop,
        exit: Option<i32>,
    ) -> Option<(StructuredStatement, Option<i32>)> {
        let tail = self.try_common_loop_tail(natural_loop)?;
        let header = natural_loop.header;
        let tail_entry = tail[0];
        for id in tail.iter().copied() {
            if !self.visited.insert(id) {
                return None;
            }
        }

        for id in tail.iter().copied() {
            let successors: Vec<StructuredControlFlowEdge> =
                self.graph.nodes()[&id].normal_successors().to_vec();
            for edge in &successors {
                self.coverage.cover(edge);
            }
        }

        // 尾巴载荷就是 continue 的前奏：体里跳到尾巴入口的 continue 也得先跑一遍它，体末落到尾巴时照样写一次。
        let mut payload: Vec<StructuredStatement> = Vec::new();
        for id in tail.iter().copied() {
            payload.extend(
                StructuredStatementFactory::payload(&self.graph.nodes()[&id])
                    .iter()
                    .cloned(),
            );
        }
        let context = LoopContext {
            nodes: natural_loop.nodes.clone(),
            continue_target: tail_entry,
            exit: exit.unwrap_or(header),
            continue_prelude: Arc::from(payload),
            header,
            increment_target: None,
            increment_prelude: Arc::from(Vec::<StructuredStatement>::new()),
            continue_trampolines: None,
            extra_exits: None,
        };
        let mut body = empty_block();
        let mut reached = false;
        if !self.try_sequence(
            header,
            Some(tail_entry),
            &natural_loop.nodes,
            Some(&context),
            Some(header),
            &mut body,
            &mut reached,
        ) {
            return None;
        }
        if !reached
            || !self.loop_nodes_consumed(natural_loop)
            || (exit.is_some() && !StructuredStatementFactory::has_loop_exit(&body))
        {
            return None;
        }

        let evidence = StructuredStatementFactory::node_evidence(&self.graph.nodes()[&header]);
        let statement = StructuredStatement::While {
            condition: true_constant(&evidence),
            body: Box::new(body),
            evidence,
        };
        Some((statement, exit))
    }

    /// <summary>
    /// 体末的公共尾巴（所有 continue 汇合后的 <c>i++</c> / 游标步进）：先摘出来当汇合点，
    /// 各条 <c>if (bad) continue;</c> 的边就自然汇到那里，尾巴载荷再追加到体末。
    /// 不摘的话每条 continue 边都得各抄一份递增，for 也就认不出来。
    /// 尾巴与体入口 / 头链重合时不摘。摘成功后尾巴已标记消费、边已覆盖、并从体里移除；
    /// 尾巴已被别处消费则整个形状作废（返回 <c>false</c>）。
    /// </summary>
    fn try_take_common_tail(
        &mut self,
        natural_loop: &NaturalLoop,
        body_entry: i32,
        prefix: &[i32],
        body_nodes: &mut IndexSet<i32>,
    ) -> Option<Option<Vec<i32>>> {
        let common_tail = match self.try_common_loop_tail(natural_loop) {
            Some(tail) => tail,
            None => return Some(None),
        };
        if common_tail[0] == body_entry || prefix.contains(&common_tail[0]) {
            return Some(None);
        }

        for id in common_tail.iter().copied() {
            if !self.visited.insert(id) {
                return None;
            }

            let successors: Vec<StructuredControlFlowEdge> =
                self.graph.nodes()[&id].normal_successors().to_vec();
            for edge in &successors {
                self.coverage.cover(edge);
            }

            body_nodes.shift_remove(&id);
        }

        Some(Some(common_tail))
    }

    /// <summary>公共尾巴的载荷：体末落到尾巴入口时写一次，跳到它的 continue 之前也写一次。</summary>
    fn tail_payload(&self, tail: Option<&Vec<i32>>) -> Arc<[StructuredStatement]> {
        match tail {
            None => Arc::from(Vec::<StructuredStatement>::new()),
            Some(tail) => {
                let mut payload: Vec<StructuredStatement> = Vec::new();
                for id in tail.iter().copied() {
                    payload.extend(
                        StructuredStatementFactory::payload(&self.graph.nodes()[&id])
                            .iter()
                            .cloned(),
                    );
                }
                Arc::from(payload)
            }
        }
    }

    fn append_tail_payload(
        &self,
        body: StructuredStatement,
        tail: Option<&Vec<i32>>,
    ) -> StructuredStatement {
        let Some(tail) = tail else {
            return body;
        };

        let mut tail_payload: Vec<StructuredStatement> = Vec::new();
        for id in tail.iter().copied() {
            tail_payload.extend(
                StructuredStatementFactory::payload(&self.graph.nodes()[&id])
                    .iter()
                    .cloned(),
            );
        }
        if tail_payload.is_empty() {
            return body;
        }
        let mut statements = block_statements(&body);
        statements.extend(tail_payload);
        StructuredStatementFactory::block(statements)
    }

    /// 从唯一回边的源往回走直线链，直到遇到多前驱块。那个多前驱块就是所有 continue
    /// 的汇合点；链上其余块是它到回边之间的直线尾巴。
    fn try_common_loop_tail(&self, natural_loop: &NaturalLoop) -> Option<Vec<i32>> {
        if natural_loop.latches.len() != 1 {
            return None;
        }

        // 尾巴是直线：回边源只能落回头部。回边源自己带条件（自环的头、内层循环的回边、
        // 条件出口）时，另一条边会被当成尾巴载荷一起吞掉，内层循环 / 出口就丢了。
        let latch = *natural_loop.latches.iter().next()?;
        if self.graph.nodes()[&latch]
            .normal_successors()
            .iter()
            .any(|edge| edge.target != natural_loop.header)
        {
            return None;
        }

        let mut chain: Vec<i32> = Vec::new();
        let mut current = latch;
        let mut seen: HashSet<i32> = HashSet::new();
        while seen.insert(current) {
            if current == natural_loop.header
                || !natural_loop.nodes.contains(&current)
                || self.visited.contains(&current)
                || !self.graph.nodes()[&current]
                    .block
                    .exception_successors
                    .is_empty()
            {
                return None;
            }

            chain.push(current);
            let reachable = self.graph.reachable();
            let mut predecessors: Vec<i32> = Vec::new();
            for edge in self.graph.nodes()[&current].predecessors() {
                if edge.kind != StructuredEdgeKind::Exception
                    && reachable.contains(&edge.source)
                    && !predecessors.contains(&edge.source)
                {
                    predecessors.push(edge.source);
                }
            }
            if predecessors.len() != 1 {
                break;
            }

            // 前驱还有别的出边，说明它是条件块，尾巴到此为止。
            let predecessor = predecessors[0];
            if predecessor == natural_loop.header
                || !natural_loop.nodes.contains(&predecessor)
                || self.graph.nodes()[&predecessor].normal_successors().len() != 1
            {
                break;
            }

            current = predecessor;
        }

        chain.reverse();
        // 尾巴必须真的是汇合点：单前驱的尾巴不需要摘出来，原路归约就能走通。
        if !chain.is_empty() {
            let reachable = self.graph.reachable();
            let mut first_preds: Vec<i32> = Vec::new();
            for edge in self.graph.nodes()[&chain[0]].predecessors() {
                if edge.kind != StructuredEdgeKind::Exception
                    && reachable.contains(&edge.source)
                    && !first_preds.contains(&edge.source)
                {
                    first_preds.push(edge.source);
                }
            }
            if first_preds.len() > 1 {
                return Some(chain);
            }
        }
        None
    }

    /// 把循环体抛出时到达的落地点并进循环。
    fn absorb_exception_handlers(
        &self,
        natural_loop: &NaturalLoop,
        allowed: &IndexSet<i32>,
    ) -> NaturalLoop {
        let mut nodes: IndexSet<i32> = natural_loop.nodes.clone();
        let mut pending: VecDeque<i32> = VecDeque::new();
        for id in natural_loop.nodes.iter().copied() {
            for edge in self.graph.nodes()[&id].successors() {
                if edge.kind == StructuredEdgeKind::Exception {
                    pending.push_back(edge.target);
                }
            }
        }

        // 环外也有块抛到的落地点不是这个循环的：那 try 比循环大，并进来它在环体里永远没人写。
        // 一个落地点的抛出前驱可能要等别的落地点并进来之后才算齐，所以转到不动为止。
        let mut waiting: HashSet<i32> = HashSet::new();
        while let Some(current) = pending.pop_front() {
            if nodes.contains(&current)
                || !allowed.contains(&current)
                || self.graph.reachable().contains(&current)
            {
                continue;
            }
            let Some(node) = self.graph.node(current) else {
                continue;
            };
            let node = node.clone();

            if node.predecessors().iter().any(|edge| {
                !nodes.contains(&edge.source)
                    && self
                        .graph
                        .reachable_with_exceptions()
                        .contains(&edge.source)
            }) {
                waiting.insert(current);
                continue;
            }

            nodes.insert(current);
            for edge in node.successors() {
                pending.push_back(edge.target);
            }

            // 刚并进来的这块可能正是别的候选等着的那个前驱：再看一遍。
            let deferred: Vec<i32> = waiting.iter().copied().collect();
            for deferred_id in deferred {
                pending.push_back(deferred_id);
            }

            waiting.clear();
        }

        if nodes.len() == natural_loop.nodes.len() {
            natural_loop.clone()
        } else {
            NaturalLoop {
                header: natural_loop.header,
                nodes,
                latches: natural_loop.latches.clone(),
                exits: natural_loop.exits.clone(),
            }
        }
    }

    fn leaves_inner_try(
        &mut self,
        header: i32,
        nodes: &IndexSet<i32>,
        entry: i32,
        region: &IndexSet<i32>,
    ) -> bool {
        let predecessors: Vec<StructuredControlFlowEdge> =
            self.graph.nodes()[&entry].predecessors().to_vec();
        for edge in &predecessors {
            if edge.kind == StructuredEdgeKind::Exception || !nodes.contains(&edge.source) {
                continue;
            }

            let handlers = self.guarding_handlers(edge.source, nodes);
            for handler in handlers {
                if self.handler_returns_to(handler, header)
                    && region
                        .iter()
                        .copied()
                        .any(|block| self.throws_past_handler(block, handler))
                {
                    return true;
                }
            }
        }

        false
    }

    /// 这块自己的落地点，以及环里支配它的受保护块的落地点（try 里不调用的缝隙块自己不挂落地点）。
    fn guarding_handlers(&mut self, block: i32, nodes: &IndexSet<i32>) -> Vec<i32> {
        let dominators: Vec<i32> = self
            .analysis
            .dominators()
            .get(&block)
            .map(|set| set.iter().copied().collect())
            .unwrap_or_default();
        let mut targets: Vec<i32> = Vec::new();
        for id in dominators {
            if id == block || nodes.contains(&id) {
                if let Some(guard) = Self::exception_edge_of(&self.graph.nodes()[&id])
                    && !targets.contains(&guard.target)
                {
                    targets.push(guard.target);
                }
            }
        }
        let mut handlers: Vec<i32> = Vec::new();
        for target in targets {
            let folded = self.fold_handler(target);
            if !handlers.contains(&folded) {
                handlers.push(folded);
            }
        }
        handlers
    }

    /// 处理器沿任意边走得回循环头：catch 在循环体里，处理完接着下一圈。
    fn handler_returns_to(&self, handler: i32, header: i32) -> bool {
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: VecDeque<i32> = VecDeque::new();
        pending.push_back(handler);
        while let Some(current) = pending.pop_front() {
            if current == header {
                return true;
            }

            if !seen.insert(current) || seen.len() > 256 {
                continue;
            }
            let Some(node) = self.graph.node(current) else {
                continue;
            };
            for edge in node.successors() {
                pending.push_back(edge.target);
            }
        }

        false
    }

    fn absorb_dead_end_exits(
        &mut self,
        natural_loop: &NaturalLoop,
        allowed: &IndexSet<i32>,
    ) -> NaturalLoop {
        let mut nodes: IndexSet<i32> = natural_loop.nodes.clone();
        loop {
            let targets = self.exit_targets(&nodes);
            if targets.len() <= 1 {
                break;
            }

            let mut dead_ends: Vec<(i32, IndexSet<i32>)> = Vec::new();
            for target in targets.iter().copied() {
                if let Some(region) = self.try_dead_end_region(&nodes, target, allowed) {
                    dead_ends.push((target, region));
                }
            }

            // 有两个以上出口不是死胡同：续流本身就不唯一——除非其余的都是做完就去同一个出口的子句。
            if dead_ends.len() < targets.len() - 1 {
                let Some(clauses) = self.breaking_clauses(&nodes, &targets, &dead_ends, allowed)
                else {
                    break;
                };

                for id in clauses.iter().copied() {
                    nodes.insert(id);
                }
                for (_, region) in dead_ends.iter() {
                    for id in region.iter().copied() {
                        nodes.insert(id);
                    }
                }
                continue;
            }

            // 出口全是死胡同、其中恰有一个从内层 try 里出来：它吸不进循环，只能留在循环之后当续流。
            let stuck: Vec<(i32, IndexSet<i32>)> = if dead_ends.len() == targets.len() {
                dead_ends
                    .iter()
                    .filter(|(target, region)| {
                        self.leaves_inner_try(natural_loop.header, &nodes, *target, region)
                    })
                    .cloned()
                    .collect()
            } else {
                Vec::new()
            };
            let follow = if stuck.len() == 1 {
                stuck[0].0
            } else {
                self.choose_follow(natural_loop.header, &nodes, &targets, &dead_ends)
            };
            let mut absorbed = nodes.clone();
            for (target, region) in dead_ends.iter() {
                if *target != follow
                    && !self.leaves_inner_try(natural_loop.header, &nodes, *target, region)
                {
                    for id in region.iter().copied() {
                        absorbed.insert(id);
                    }
                }
            }

            if absorbed.len() == nodes.len() {
                break;
            }

            nodes = absorbed;
        }

        if nodes.len() == natural_loop.nodes.len() {
            return natural_loop.clone();
        }

        let exits: Vec<StructuredControlFlowEdge> = nodes
            .iter()
            .copied()
            .flat_map(|id| self.graph.nodes()[&id].normal_successors().iter().cloned())
            .filter(|edge| !nodes.contains(&edge.target))
            .collect();
        NaturalLoop {
            header: natural_loop.header,
            nodes,
            latches: natural_loop.latches.clone(),
            exits: Arc::from(exits),
        }
    }

    /// 出口子句的规模上限：更大的一段更像循环之后的续流。
    const MAXIMUM_BREAKING_CLAUSE_BLOCKS: usize = 16;

    fn breaking_clauses(
        &mut self,
        nodes: &IndexSet<i32>,
        targets: &[i32],
        dead_ends: &[(i32, IndexSet<i32>)],
        allowed: &IndexSet<i32>,
    ) -> Option<IndexSet<i32>> {
        let dead: HashSet<i32> = dead_ends.iter().map(|(target, _)| *target).collect();
        let alive: Vec<i32> = targets
            .iter()
            .copied()
            .filter(|target| !dead.contains(&target))
            .collect();
        let mut found: Option<IndexSet<i32>> = None;
        for follow in alive.iter().copied() {
            let mut union: IndexSet<i32> = IndexSet::new();
            let mut all = true;
            for target in alive.iter().copied().filter(|target| *target != follow) {
                let Some(region) = self.try_breaking_clause_region(nodes, target, follow, allowed)
                else {
                    all = false;
                    break;
                };

                for id in region.iter().copied() {
                    union.insert(id);
                }
            }

            if !all || union.contains(&follow) {
                continue;
            }

            if found.is_some() {
                // 两个出口都能当续流：选哪个都说不清，不动。
                return None;
            }

            found = Some(union);
        }

        found
    }

    fn try_breaking_clause_region(
        &mut self,
        nodes: &IndexSet<i32>,
        entry: i32,
        follow: i32,
        allowed: &IndexSet<i32>,
    ) -> Option<IndexSet<i32>> {
        let mut members: HashSet<i32> = HashSet::new();
        let mut pending: Vec<i32> = vec![entry];
        let mut reaches_follow = false;
        while let Some(current) = pending.pop() {
            if !members.insert(current) {
                continue;
            }

            if members.len() > Self::MAXIMUM_BREAKING_CLAUSE_BLOCKS
                || nodes.contains(&current)
                || !allowed.contains(&current)
                || self.visited.contains(&current)
                || self.cut_targets.contains(&current)
                || self.graph.nodes()[&current].switch.is_some()
                || (current != entry
                    && (self.is_shared_return_clause(current)
                        || self.is_shared_terminating_tail(current)))
            {
                return None;
            }

            let successors: Vec<StructuredControlFlowEdge> =
                self.graph.nodes()[&current].normal_successors().to_vec();
            for edge in &successors {
                if edge.target == follow {
                    reaches_follow = true;
                    continue;
                }

                // 共享 return / throw 尾块是子句的出口，不是成员（与死胡同同规）。
                if self.is_shared_return_clause(edge.target)
                    || self.is_shared_terminating_tail(edge.target)
                {
                    continue;
                }

                pending.push(edge.target);
            }
        }

        // 独占：只从循环节点或子句自己进入。
        for member in members.iter().copied() {
            let predecessors: Vec<StructuredControlFlowEdge> =
                self.graph.nodes()[&member].predecessors().to_vec();
            for edge in &predecessors {
                if self.graph.reachable().contains(&edge.source)
                    && !nodes.contains(&edge.source)
                    && !members.contains(&edge.source)
                {
                    return None;
                }
            }
        }

        if !reaches_follow || !self.is_acyclic(&members) {
            return None;
        }

        Some(members.iter().copied().collect())
    }

    fn is_acyclic(&self, members: &HashSet<i32>) -> bool {
        fn visit(
            graph: &super::control_flow_graph::ControlFlowGraph,
            members: &HashSet<i32>,
            state: &mut std::collections::HashMap<i32, bool>,
            id: i32,
        ) -> bool {
            if let Some(done) = state.get(&id) {
                return *done;
            }

            state.insert(id, false);
            if let Some(node) = graph.node(id) {
                let successors: Vec<i32> = node
                    .normal_successors()
                    .iter()
                    .map(|edge| edge.target)
                    .collect();
                for target in successors {
                    if members.contains(&target) && !visit(graph, members, state, target) {
                        return false;
                    }
                }
            }

            state.insert(id, true);
            true
        }

        let mut state = std::collections::HashMap::new();
        members
            .iter()
            .copied()
            .all(|id| visit(&self.graph, members, &mut state, id))
    }

    fn exit_targets(&self, nodes: &IndexSet<i32>) -> Vec<i32> {
        let mut targets: Vec<i32> = Vec::new();
        for id in nodes.iter().copied() {
            for edge in self.graph.nodes()[&id].normal_successors() {
                if !nodes.contains(&edge.target) && !targets.contains(&edge.target) {
                    targets.push(edge.target);
                }
            }
        }
        targets.sort_unstable();
        targets
    }

    /// 循环的续流只看核心节点（自然循环 + 死胡同）。落地点是后面并进来给体内
    /// try 用的，它们再跳到共享 return / finally 尾巴，不能当成第二条续流。
    fn continuation_exits(&mut self, core: &NaturalLoop, full: &NaturalLoop) -> Vec<i32> {
        let core_nodes = core.nodes.clone();
        let core_exits =
            self.prefer_non_handler_exits(&core_nodes, &self.exit_targets(&core_nodes));
        if core_exits.len() == 1 {
            return core_exits;
        }

        let full_nodes = full.nodes.clone();
        self.prefer_non_handler_exits(&full_nodes, &self.exit_targets(&full_nodes))
    }

    /// 循环体里的普通 cleanup 边会让 handler 变成 Reachable 出口。它不是续流：
    /// 真正的续流是 foreach 的 Dispose / 循环之后的那一块。有其它出口时拿掉。
    fn prefer_non_handler_exits(&mut self, nodes: &IndexSet<i32>, exits: &[i32]) -> Vec<i32> {
        if exits.len() <= 1 {
            return exits.to_vec();
        }

        let mut handlers: HashSet<i32> = HashSet::new();
        let mut exception_targets: Vec<i32> = Vec::new();
        for id in nodes.iter().copied() {
            for edge in self.graph.nodes()[&id].successors() {
                if edge.kind != StructuredEdgeKind::Exception {
                    continue;
                }

                handlers.insert(edge.target);
                if !exception_targets.contains(&edge.target) {
                    exception_targets.push(edge.target);
                }
            }
        }
        for target in exception_targets {
            let folded = self.fold_handler(target);
            handlers.insert(folded);
        }

        let mut folded_exits: Vec<i32> = Vec::new();
        for id in exits.iter().copied() {
            folded_exits.push(self.fold_handler(id));
        }
        let kept: Vec<i32> = exits
            .iter()
            .copied()
            .zip(folded_exits.iter().copied())
            .filter(|(id, folded)| !handlers.contains(id) && !handlers.contains(folded))
            .map(|(id, _)| id)
            .collect();
        if kept.len() == 1 {
            kept
        } else {
            exits.to_vec()
        }
    }

    /// 循环 `break` 进 jump table 时，每个 case 都像一条独立出口。
    /// 那些出口其实是同一张表的扇出，真正的续流只有「表的分发块」本身。
    fn collapse_switch_fanout_exits(&self, exits: &[i32], natural_loop: &NaturalLoop) -> Vec<i32> {
        if exits.len() <= 1 {
            return exits.to_vec();
        }

        // 环内条件「一臂留在环里、一臂出去」的那条出边是循环自己的续流
        // （while 的假出口，或查找循环的 break），不是 switch 的 case。
        // default 碰巧和它同块时不能收进分发块，否则两出口被压成一条。
        let mut condition_exits: HashSet<i32> = HashSet::new();
        for id in natural_loop.nodes.iter().copied() {
            let successors: Vec<StructuredControlFlowEdge> =
                self.graph.nodes()[&id].normal_successors().to_vec();
            if successors
                .iter()
                .all(|edge| natural_loop.nodes.contains(&edge.target))
                || successors
                    .iter()
                    .all(|edge| !natural_loop.nodes.contains(&edge.target))
            {
                continue;
            }

            for edge in successors
                .iter()
                .filter(|item| !natural_loop.nodes.contains(&item.target))
            {
                condition_exits.insert(edge.target);
            }
        }
        let mut collapsed: HashSet<i32> = exits.iter().copied().collect();
        let nodes: Vec<ControlFlowNode> = self.graph.nodes().values().cloned().collect();
        for node in nodes.iter() {
            let Some(jump_table) = node.switch.clone() else {
                continue;
            };

            let mut covered: HashSet<i32> = jump_table
                .cases
                .iter()
                .map(|item| item.target_block)
                .collect();
            covered.insert(jump_table.default_block);
            let dispatch = node.block.id;
            if collapsed.contains(&dispatch) {
                covered.insert(dispatch);
            }

            let hit: Vec<i32> = collapsed
                .iter()
                .copied()
                .filter(|id| covered.contains(&id))
                .collect();
            if hit.len() < 2 {
                continue;
            }

            for id in hit {
                if condition_exits.contains(&id) && id != dispatch {
                    continue;
                }

                collapsed.remove(&id);
            }

            if !natural_loop.nodes.contains(&dispatch) {
                collapsed.insert(dispatch);
            }
        }

        if collapsed.is_empty() || collapsed.len() == exits.len() {
            exits.to_vec()
        } else {
            let mut out: Vec<i32> = collapsed.into_iter().collect();
            out.sort_unstable();
            out
        }
    }

    fn prefer_header_exit(&self, natural_loop: &NaturalLoop, exits: &[i32]) -> i32 {
        let from_header = self.graph.nodes()[&natural_loop.header]
            .normal_successors()
            .iter()
            .map(|edge| edge.target)
            .find(|target| exits.contains(target))
            .unwrap_or(-1);
        if from_header >= 0 {
            from_header
        } else {
            exits[0]
        }
    }

    fn try_while_with_break(
        &mut self,
        natural_loop: &NaturalLoop,
        exits: &[i32],
        allowed: &IndexSet<i32>,
    ) -> Option<(StructuredStatement, Option<i32>)> {
        let (prefix, branch, inside, outside) =
            self.try_resolve_two_exit_condition(natural_loop, exits)?;

        let header_exit = outside.target;
        let break_exit = *exits.iter().find(|id| **id != header_exit)?;
        let branch_condition_expr = branch_condition(&branch);
        if !Self::is_pure_loop_condition(&branch_condition_expr)
            || self.modifies_condition_before_break(
                natural_loop,
                inside.target,
                &prefix,
                break_exit,
                &branch_condition_expr,
            )
        {
            return None;
        }

        for id in prefix.iter().copied() {
            if !self.visited.insert(id) {
                return None;
            }
        }

        for index in 0..prefix.len().saturating_sub(1) {
            let successors: Vec<StructuredControlFlowEdge> = self.graph.nodes()[&prefix[index]]
                .normal_successors()
                .to_vec();
            for edge in &successors {
                self.coverage.cover(edge);
            }
        }

        self.coverage.cover(&inside);
        self.coverage.cover(&outside);
        let mut body_nodes: IndexSet<i32> = natural_loop.nodes.clone();
        for id in prefix.iter().copied() {
            body_nodes.shift_remove(&id);
        }

        let continue_hops = self.empty_header_continue_hops(natural_loop);
        let tail = match self.try_take_common_tail(
            natural_loop,
            inside.target,
            &prefix,
            &mut body_nodes,
        )? {
            Some(tail) => Some(tail),
            None => None,
        };

        let continue_target = match &tail {
            None => natural_loop.header,
            Some(tail) => tail[0],
        };
        let context = LoopContext {
            nodes: natural_loop.nodes.clone(),
            continue_target,
            exit: break_exit,
            continue_prelude: self.tail_payload(tail.as_ref()),
            header: natural_loop.header,
            increment_target: None,
            increment_prelude: Arc::from(Vec::<StructuredStatement>::new()),
            continue_trampolines: Some(continue_hops.clone()),
            extra_exits: None,
        };
        let body: StructuredStatement = if inside.target == natural_loop.header {
            self.append_tail_payload(empty_block(), tail.as_ref())
        } else {
            let mut seq_body = empty_block();
            let mut seq_reached = false;
            let seq_ok = self.try_sequence(
                inside.target,
                Some(continue_target),
                &body_nodes,
                Some(&context),
                None,
                &mut seq_body,
                &mut seq_reached,
            );
            if !seq_ok {
                self.note_failure(&format!(
                    "B{} 两出口循环的体（自 B{}）归约不出来。",
                    natural_loop.header, inside.target
                ));
                return None;
            }
            seq_body
        };
        self.consume_unvisited_header_hops(&continue_hops);
        if !self.loop_nodes_consumed(natural_loop) {
            return None;
        }

        let condition: Arc<SemanticExpression> = if inside.kind == StructuredEdgeKind::True {
            branch_condition(&branch)
        } else {
            StructuredStatementFactory::negate(&branch_condition(&branch))
        };
        let mut header_payload: Vec<StructuredStatement> = Vec::new();
        for id in prefix.iter().copied() {
            header_payload.extend(
                StructuredStatementFactory::payload(&self.graph.nodes()[&id])
                    .iter()
                    .cloned(),
            );
        }
        let evidence =
            StructuredStatementFactory::node_evidence(&self.graph.nodes()[&natural_loop.header]);
        let loop_statement: StructuredStatement = if header_payload.is_empty() {
            StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(body),
                evidence,
            }
        } else {
            let guard = StructuredStatement::If {
                condition: StructuredStatementFactory::negate(&condition),
                then: Box::new(StructuredStatementFactory::block([
                    StructuredStatement::Break {
                        evidence: branch.evidence.clone(),
                    },
                ])),
                otherwise: None,
                evidence: branch.evidence.clone(),
            };
            let mut loop_body_statements = header_payload;
            loop_body_statements.push(guard);
            loop_body_statements.extend(block_statements(&body));
            StructuredStatement::While {
                condition: true_constant(&branch.evidence),
                body: Box::new(StructuredStatementFactory::block(loop_body_statements)),
                evidence,
            }
        };

        let join = self
            .analysis
            .nearest_common_post_dominator(break_exit, header_exit);
        let unique_break = self.unique_reach(break_exit, header_exit, join, allowed);
        let unique_header = self.unique_reach(header_exit, break_exit, join, allowed);
        let shared = self
            .first_shared_exit(break_exit, &unique_break, join)
            .or_else(|| self.first_shared_exit(header_exit, &unique_header, join))
            .or(join);
        let mut parts: Vec<StructuredStatement> = vec![loop_statement];
        let mut deferred: HashSet<i32> = HashSet::new();
        let header_reach = self.reach_toward(header_exit, shared, allowed);
        let mut hoist: HashSet<i32> = self
            .nearby_switch_targets(break_exit, shared, allowed)
            .into_iter()
            .filter(|id| *id == header_exit || Some(*id) == shared || header_reach.contains(id))
            .collect();
        if header_reach.contains(&break_exit) {
            hoist.insert(break_exit);
        }

        for id in hoist.iter().copied() {
            deferred.insert(id);
            self.cut_targets.insert(id);
        }

        let mut unique_break_with = unique_break.clone();
        unique_break_with.insert(break_exit);
        let mut then_arm = self.reduce_two_exit_arm(
            break_exit,
            shared,
            &unique_break_with,
            &branch.evidence,
            &mut deferred,
        );
        let goto_hits: Vec<i32> = Self::goto_targets(&then_arm)
            .into_iter()
            .filter(|item| {
                *item == header_exit || Some(*item) == shared || header_reach.contains(item)
            })
            .collect();
        for id in goto_hits {
            hoist.insert(id);
            deferred.insert(id);
            self.cut_targets.insert(id);
        }

        let else_stop = if !hoist.is_empty() {
            self.first_reached(header_exit, &hoist, shared, allowed)
                .or(shared)
        } else {
            shared
        };
        let mut unique_header_with = unique_header.clone();
        unique_header_with.insert(header_exit);
        let mut else_arm = self.reduce_two_exit_arm(
            header_exit,
            else_stop,
            &unique_header_with,
            &branch.evidence,
            &mut deferred,
        );
        if hoist.is_empty()
            && Self::goto_targets(&else_arm).contains(&break_exit)
            && !self.visited.contains(&break_exit)
        {
            deferred.insert(break_exit);
            self.cut_targets.insert(break_exit);
            then_arm = Self::goto_arm(break_exit, &branch.evidence);
        }

        let mut extra: HashSet<i32> = HashSet::new();
        for target in deferred.iter().copied() {
            for id in self.reach_toward(target, shared, allowed) {
                if !self.visited.contains(&id) {
                    extra.insert(id);
                }
            }
        }

        // goto 区域紧跟在这颗 if 后面：落出 if 的臂会顺着走进区域的第一块。各臂落出去要到的地方
        // （then 到汇合、else 到它的 stop）写成显式 goto，谁也不靠布局直落。
        if !extra.is_empty() {
            then_arm = self.jump_at_end(then_arm, shared, &branch.evidence);
            else_arm = self.jump_at_end(else_arm, else_stop, &branch.evidence);
        }

        parts.push(StructuredStatement::If {
            condition,
            then: Box::new(then_arm),
            otherwise: Some(Box::new(else_arm)),
            evidence: branch.evidence.clone(),
        });
        if !extra.is_empty() {
            self.emit_goto_region(&extra, &mut parts, None, shared);
        }

        let statement = StructuredStatementFactory::block(parts);
        Some((statement, shared))
    }

    /// 检验循环体内是否存在从 `bodyEntry` 到达 `breakExit`（不经由循环头回边）的路径，
    /// 其上某条语句改写了 `condition` 读取的变量或内存。
    fn modifies_condition_before_break(
        &self,
        natural_loop: &NaturalLoop,
        _body_entry: i32,
        prefix: &[i32],
        break_exit: i32,
        condition: &SemanticExpression,
    ) -> bool {
        let mut read_locals: HashSet<i32> = HashSet::new();
        let mut read_params: HashSet<i32> = HashSet::new();
        let mut reads_memory = false;
        let wrapped = Arc::new(condition.clone());
        for node in SemanticExpressionWalk::all(Some(&wrapped)) {
            match &node.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    read_locals.insert(*id);
                }
                SemanticExpressionKind::Parameter { index, .. } => {
                    read_params.insert(*index);
                }
                SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::ArrayElement { .. }
                | SemanticExpressionKind::Dereference { .. } => {
                    reads_memory = true;
                }
                SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if name.starts_with("load.") =>
                {
                    reads_memory = true;
                }
                _ => {}
            }
        }

        if read_locals.is_empty() && read_params.is_empty() && !reads_memory {
            return false;
        }

        let prefix_set: HashSet<i32> = prefix.iter().copied().collect();
        // 从 breakExit 反向回溯循环体内部所有能到达 breakExit 的块（不含循环头/prefix，不跨回边）。
        let mut can_reach_break: HashSet<i32> = HashSet::new();
        let mut reverse_work: Vec<i32> = Vec::new();
        for id in natural_loop.nodes.iter().copied() {
            if prefix_set.contains(&id) {
                continue;
            }
            let Some(node) = self.graph.node(id) else {
                continue;
            };
            if node
                .normal_successors()
                .iter()
                .any(|edge| edge.target == break_exit)
                && can_reach_break.insert(id)
            {
                reverse_work.push(id);
            }
        }

        while let Some(current) = reverse_work.pop() {
            let Some(node) = self.graph.node(current) else {
                continue;
            };
            let predecessors: Vec<StructuredControlFlowEdge> = node.predecessors().to_vec();
            for edge in &predecessors {
                if edge.kind == StructuredEdgeKind::Exception {
                    continue;
                }

                let pred = edge.source;
                if natural_loop.nodes.contains(&pred)
                    && !prefix_set.contains(&pred)
                    && can_reach_break.insert(pred)
                {
                    reverse_work.push(pred);
                }
            }
        }

        for id in can_reach_break.iter().copied() {
            let Some(node) = self.graph.node(id) else {
                continue;
            };
            let node = node.clone();
            for stmt in node.block.statements.iter() {
                let same = |expr: &SemanticExpression| -> bool {
                    match &expr.kind {
                        SemanticExpressionKind::Local { id, .. } => read_locals.contains(id),
                        SemanticExpressionKind::Parameter { index, .. } => {
                            read_params.contains(index)
                        }
                        _ => false,
                    }
                };
                if StructuredLocalWrites::writes_statement_same(stmt, &same) {
                    return true;
                }

                if let SemanticStatementKind::Assign { target, .. } = &stmt.kind {
                    if reads_memory
                        && !matches!(
                            target.kind,
                            SemanticExpressionKind::Local { .. }
                                | SemanticExpressionKind::Parameter { .. }
                        )
                    {
                        return true;
                    }
                } else if reads_memory
                    && matches!(
                        stmt.kind,
                        SemanticStatementKind::StoreIntrinsic { .. }
                            | SemanticStatementKind::MemoryFence { .. }
                    )
                {
                    return true;
                }

                if reads_memory
                    && SemanticExpressionWalk::all_statement(stmt)
                        .iter()
                        .any(|expr| match &expr.kind {
                            SemanticExpressionKind::Call { .. }
                            | SemanticExpressionKind::NewObject { .. }
                            | SemanticExpressionKind::NewArray { .. } => true,
                            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                                name.starts_with("call.")
                            }
                            _ => false,
                        })
                {
                    return true;
                }
            }
        }

        false
    }

    fn try_resolve_two_exit_condition(
        &mut self,
        natural_loop: &NaturalLoop,
        exits: &[i32],
    ) -> Option<(
        Vec<i32>,
        SemanticStatement,
        StructuredControlFlowEdge,
        StructuredControlFlowEdge,
    )> {
        let header = self.graph.nodes()[&natural_loop.header].clone();
        if let Some(header_branch) = StructuredStatementFactory::terminator(&header.block)
            && matches!(
                header_branch.kind,
                SemanticStatementKind::ConditionalBranch { .. }
            )
        {
            let header_branch = header_branch.clone();
            return self.try_pick_two_exit_condition(
                natural_loop,
                exits,
                vec![natural_loop.header],
                natural_loop.header,
                header_branch,
            );
        }

        let (chain, condition_id) = self.try_walk_header_prefix(natural_loop)?;
        let node = self.graph.nodes()[&condition_id].clone();
        let found = StructuredStatementFactory::terminator(&node.block)?.clone();
        if !matches!(found.kind, SemanticStatementKind::ConditionalBranch { .. }) {
            return None;
        }

        let mut prefix = chain;
        prefix.push(condition_id);
        self.try_pick_two_exit_condition(natural_loop, exits, prefix, condition_id, found)
    }

    fn try_pick_two_exit_condition(
        &mut self,
        natural_loop: &NaturalLoop,
        exits: &[i32],
        candidate_prefix: Vec<i32>,
        node_id: i32,
        candidate: SemanticStatement,
    ) -> Option<(
        Vec<i32>,
        SemanticStatement,
        StructuredControlFlowEdge,
        StructuredControlFlowEdge,
    )> {
        let successors: Vec<StructuredControlFlowEdge> =
            self.graph.nodes()[&node_id].normal_successors().to_vec();
        let insides: Vec<StructuredControlFlowEdge> = successors
            .iter()
            .filter(|edge| natural_loop.nodes.contains(&edge.target))
            .cloned()
            .collect();
        let outsides: Vec<StructuredControlFlowEdge> = successors
            .iter()
            .filter(|edge| !natural_loop.nodes.contains(&edge.target))
            .cloned()
            .collect();
        if insides.len() != 1
            || outsides.len() != 1
            || successors.len() != 2
            || !exits.contains(&outsides[0].target)
            || self.is_thin_header_back_edge(natural_loop, insides[0].target)
        {
            let suffix = if outsides.len() == 1 && !exits.contains(&outsides[0].target) {
                format!("（出口 B{} 不在续流集合）", outsides[0].target)
            } else {
                String::new()
            };
            self.note_failure(&format!(
                "B{} 的两出口条件 B{} 不成一进一出：环内 {} 条、出口 {} 条{}。",
                natural_loop.header,
                node_id,
                insides.len(),
                outsides.len(),
                suffix
            ));
            return None;
        }

        Some((
            candidate_prefix,
            candidate,
            insides[0].clone(),
            outsides[0].clone(),
        ))
    }

    /// 臂能落到底时在末尾补一句到 `target` 的 goto（目标块随之带标签）。
    fn jump_at_end(
        &mut self,
        arm: StructuredStatement,
        target: Option<i32>,
        evidence: &EvidenceSet,
    ) -> StructuredStatement {
        let Some(label) = target else {
            return arm;
        };
        if !Self::falls_through(&arm) {
            return arm;
        }

        self.jump_labels.insert(label);
        let mut statements = block_statements(&arm);
        statements.push(StructuredStatement::Goto {
            target_label: Arc::from(format!("B{label}")),
            evidence: evidence.clone(),
        });
        StructuredStatementFactory::block(statements)
    }

    fn reduce_two_exit_arm(
        &mut self,
        start: i32,
        stop: Option<i32>,
        allowed: &IndexSet<i32>,
        evidence: &EvidenceSet,
        deferred: &mut HashSet<i32>,
    ) -> StructuredStatement {
        if let Some(join) = stop {
            let mark = self.snapshot_state();
            let mut allowed_with_join = allowed.clone();
            allowed_with_join.insert(join);
            let mut arm = empty_block();
            let mut sequence_failed = false;
            if self.try_arm(
                start,
                join,
                &allowed_with_join,
                None,
                &mut arm,
                &mut sequence_failed,
            ) {
                return arm;
            }

            self.restore_state(mark);
        }

        deferred.insert(start);
        self.cut_targets.insert(start);
        Self::goto_arm(start, evidence)
    }

    /// 循环条件要能在循环之后再写一次来区分两条出口。带调用的条件再求值会改变语义，
    /// 只认局部 / 形参 / 常量 / 字段上的比较。
    fn is_pure_loop_condition(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Constant { .. } => true,
            SemanticExpressionKind::Field { receiver, .. } => match receiver {
                None => true,
                Some(receiver) => Self::is_pure_loop_condition(receiver),
            },
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => {
                Self::is_pure_loop_condition(array)
                    && Self::is_pure_loop_condition(index)
                    && second
                        .as_ref()
                        .is_none_or(|second| Self::is_pure_loop_condition(second))
                    && extra_indices
                        .iter()
                        .all(|item| Self::is_pure_loop_condition(item))
            }
            SemanticExpressionKind::Unary { operator, operand } => {
                !matches!(
                    operator.as_ref(),
                    "++" | "--"
                        | "post++"
                        | "post--"
                        | "pre_inc"
                        | "post_inc"
                        | "pre_dec"
                        | "post_dec"
                        | "cast"
                        | "unbox"
                        | "box"
                ) && Self::is_pure_loop_condition(operand)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "/" | "%" | "/u" | "%u") => {
                matches!(operator.as_ref(), "/" | "%")
                    && matches!(expression.ty, TypeConstraint::Float { .. })
                    && Self::is_pure_loop_condition(left)
                    && Self::is_pure_loop_condition(right)
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::is_pure_loop_condition(left) && Self::is_pure_loop_condition(right)
            }
            _ => false,
        }
    }

    /// 全是死胡同时得留一个当续流，否则循环体里到处是 `return`、读起来更差。
    fn choose_follow(
        &self,
        header: i32,
        nodes: &IndexSet<i32>,
        targets: &[i32],
        dead_ends: &[(i32, IndexSet<i32>)],
    ) -> i32 {
        let candidates: HashSet<i32> = dead_ends.iter().map(|(target, _)| *target).collect();
        let alive: Vec<i32> = targets
            .iter()
            .copied()
            .filter(|target| !candidates.contains(&target))
            .collect();
        if alive.len() == 1 {
            return alive[0];
        }

        // 循环的守卫（循环外、支配循环头）自己也分到某个出口：取离循环最近的那道守卫——支配树里最深的。
        // 只抛异常的不算：循环前的 null 检查也支配循环头，那块 throw 不是续流。
        if let Some(dominators) = self.analysis.dominators().get(&header) {
            let dominators = dominators.clone();
            let mut guards: Vec<(i32, i32)> = Vec::new();
            for (target, region) in dead_ends.iter() {
                if self.region_is_throw_only(region) {
                    continue;
                }
                let mut depth = -1;
                for edge in self.graph.nodes()[target].predecessors() {
                    if !nodes.contains(&edge.source) && dominators.contains(&edge.source) {
                        let above = self
                            .analysis
                            .dominators()
                            .get(&edge.source)
                            .map(|set| set.len() as i32)
                            .unwrap_or(0);
                        depth = depth.max(above);
                    }
                }
                if depth >= 0 {
                    guards.push((*target, depth));
                }
            }
            guards.sort_by(|a, b| b.1.cmp(&a.1));
            if guards.len() == 1 || (guards.len() > 1 && guards[0].1 > guards[1].1) {
                return guards[0].0;
            }
        }

        let returning: Vec<(i32, IndexSet<i32>)> = dead_ends
            .iter()
            .filter(|(_, region)| self.region_has_return(region))
            .cloned()
            .collect();
        if returning.len() == 1 {
            return returning[0].0;
        }

        let from_header = self.graph.nodes()[&header]
            .normal_successors()
            .iter()
            .map(|edge| edge.target)
            .find(|target| candidates.contains(target))
            .unwrap_or(-1);
        if from_header >= 0 {
            let header_region = &dead_ends
                .iter()
                .find(|(target, _)| *target == from_header)
                .expect("from_header in candidates")
                .1;
            if !self.region_is_throw_only(header_region) || returning.is_empty() {
                return from_header;
            }
        }

        if !returning.is_empty() {
            return returning[0].0;
        }

        if from_header >= 0 {
            from_header
        } else {
            targets[0]
        }
    }

    fn region_has_return(&self, region: &IndexSet<i32>) -> bool {
        region.iter().copied().any(|id| {
            matches!(
                StructuredStatementFactory::terminator(&self.graph.nodes()[&id].block)
                    .map(|stmt| &stmt.kind),
                Some(SemanticStatementKind::Return { .. })
            )
        })
    }

    fn region_is_throw_only(&self, region: &IndexSet<i32>) -> bool {
        let mut has_throw = false;
        for id in region.iter().copied() {
            match StructuredStatementFactory::terminator(&self.graph.nodes()[&id].block)
                .map(|stmt| &stmt.kind)
            {
                Some(SemanticStatementKind::Return { .. }) => return false,
                Some(SemanticStatementKind::Throw { .. }) => has_throw = true,
                _ => {}
            }
        }

        has_throw
    }

    /// 只能从 `nodes` 进入、且进去就出不来的封闭区域。
    fn try_dead_end_region(
        &mut self,
        nodes: &IndexSet<i32>,
        entry: i32,
        allowed: &IndexSet<i32>,
    ) -> Option<IndexSet<i32>> {
        if !allowed.contains(&entry) || self.visited.contains(&entry) {
            return None;
        }

        // il2cpp 把方法里所有 return/throw 并到同一块。那一块一定有循环外的前驱，
        // 「只能从循环内进入」这条对它不成立；它也不是续流。吸收进来，体内写成 return。
        if self.is_shared_return_clause(entry) || self.is_shared_terminating_tail(entry) {
            return Some(IndexSet::from([entry]));
        }

        let mut members: HashSet<i32> = HashSet::new();
        let mut pending: Vec<i32> = vec![entry];
        while let Some(current) = pending.pop() {
            if !members.insert(current) {
                continue;
            }

            if nodes.contains(&current)
                || !allowed.contains(&current)
                || self.visited.contains(&current)
                || self.cut_targets.contains(&current)
                || self.graph.nodes()[&current].switch.is_some()
            {
                return None;
            }

            // 只跟普通边。异常边指向 LSDA 的 landing pad，那些块从普通入口不可达。
            let successors: Vec<StructuredControlFlowEdge> =
                self.graph.nodes()[&current].normal_successors().to_vec();
            for edge in &successors {
                // 共享 return/throw 尾块是死胡同的出口，不是成员。
                if edge.target != entry
                    && (self.is_shared_return_clause(edge.target)
                        || self.is_shared_terminating_tail(edge.target))
                {
                    continue;
                }

                pending.push(edge.target);
            }
        }

        for member in members.iter().copied() {
            let predecessors: Vec<StructuredControlFlowEdge> =
                self.graph.nodes()[&member].predecessors().to_vec();
            for edge in &predecessors {
                if self.graph.reachable().contains(&edge.source)
                    && !nodes.contains(&edge.source)
                    && !members.contains(&edge.source)
                {
                    return None;
                }
            }
        }

        if members.len() > Self::MAXIMUM_DEAD_END_BLOCKS && !self.is_return_or_throw_only(&members)
        {
            return None;
        }

        Some(members.iter().copied().collect())
    }

    /// 每个叶子都是 `return`/`throw` 时，这段只能从循环里走进去、进去就结束。
    fn is_return_or_throw_only(&self, members: &HashSet<i32>) -> bool {
        if members.is_empty() {
            return false;
        }

        for id in members.iter().copied() {
            let node = &self.graph.nodes()[&id];
            if node
                .normal_successors()
                .iter()
                .any(|edge| !members.contains(&edge.target))
            {
                return false;
            }

            if !node.normal_successors().is_empty() {
                continue;
            }

            if !matches!(
                StructuredStatementFactory::terminator(&node.block).map(|stmt| &stmt.kind),
                Some(SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. })
            ) {
                return false;
            }
        }

        true
    }

    fn try_while(
        &mut self,
        natural_loop: &NaturalLoop,
        branch: &SemanticStatement,
        inside: &StructuredControlFlowEdge,
        outside: &StructuredControlFlowEdge,
        exit: i32,
    ) -> Option<(StructuredStatement, Option<i32>)> {
        if outside.target != exit || !self.visited.insert(natural_loop.header) {
            return None;
        }

        self.coverage.cover(inside);
        self.coverage.cover(outside);
        let continue_hops = self.empty_header_continue_hops(natural_loop);
        let context = LoopContext {
            nodes: natural_loop.nodes.clone(),
            continue_target: natural_loop.header,
            exit,
            continue_prelude: Arc::from(Vec::<StructuredStatement>::new()),
            header: natural_loop.header,
            increment_target: None,
            increment_prelude: Arc::from(Vec::<StructuredStatement>::new()),
            continue_trampolines: Some(continue_hops.clone()),
            extra_exits: None,
        };
        let mut body_nodes = natural_loop.nodes.clone();
        body_nodes.shift_remove(&natural_loop.header);
        let body: StructuredStatement = if inside.target == natural_loop.header {
            empty_block()
        } else {
            let mut seq_body = empty_block();
            let mut seq_reached = false;
            if !self.try_sequence(
                inside.target,
                Some(natural_loop.header),
                &body_nodes,
                Some(&context),
                None,
                &mut seq_body,
                &mut seq_reached,
            ) {
                return None;
            }
            seq_body
        };

        self.consume_unvisited_header_hops(&continue_hops);
        if !self.loop_nodes_consumed(natural_loop) {
            return None;
        }

        let condition: Arc<SemanticExpression> = if inside.kind == StructuredEdgeKind::True {
            branch_condition(branch)
        } else {
            StructuredStatementFactory::negate(&branch_condition(branch))
        };
        let header_node = self.graph.nodes()[&natural_loop.header].clone();
        let header_payload = StructuredStatementFactory::payload(&header_node);
        let statement = if header_payload.is_empty() {
            StructuredStatement::While {
                condition,
                body: Box::new(body),
                evidence: StructuredStatementFactory::node_evidence(&header_node),
            }
        } else {
            let guard = StructuredStatement::If {
                condition: StructuredStatementFactory::negate(&condition),
                then: Box::new(StructuredStatementFactory::block([
                    StructuredStatement::Break {
                        evidence: branch.evidence.clone(),
                    },
                ])),
                otherwise: None,
                evidence: branch.evidence.clone(),
            };
            let mut loop_body_statements: Vec<StructuredStatement> =
                header_payload.iter().cloned().collect();
            loop_body_statements.push(guard);
            loop_body_statements.extend(block_statements(&body));
            StructuredStatement::While {
                condition: true_constant(&branch.evidence),
                body: Box::new(StructuredStatementFactory::block(loop_body_statements)),
                evidence: StructuredStatementFactory::node_evidence(&header_node),
            }
        };

        Some((statement, Some(exit)))
    }

    fn try_while_from_header_chain(
        &mut self,
        natural_loop: &NaturalLoop,
        exit: i32,
    ) -> Option<(StructuredStatement, Option<i32>)> {
        let (prefix, branch, inside, outside) =
            self.try_find_header_condition_chain(natural_loop, exit)?;

        for id in prefix.iter().copied() {
            if !self.visited.insert(id) {
                self.note_failure(&format!(
                    "B{} 头链的 B{} 已被别处消费，前测循环这条路作废。",
                    natural_loop.header, id
                ));
                return None;
            }
        }

        for index in 0..prefix.len().saturating_sub(1) {
            let successors: Vec<StructuredControlFlowEdge> = self.graph.nodes()[&prefix[index]]
                .normal_successors()
                .to_vec();
            for edge in &successors {
                self.coverage.cover(edge);
            }
        }

        self.coverage.cover(&inside);
        self.coverage.cover(&outside);

        let header = natural_loop.header;
        let continue_hops = self.empty_header_continue_hops(natural_loop);
        let mut body_nodes = natural_loop.nodes.clone();
        for id in prefix.iter().copied() {
            body_nodes.shift_remove(&id);
        }

        let tail = match self.try_take_common_tail(
            natural_loop,
            inside.target,
            &prefix,
            &mut body_nodes,
        )? {
            Some(tail) => Some(tail),
            None => None,
        };

        let continue_target = match &tail {
            None => header,
            Some(tail) => tail[0],
        };
        let context = LoopContext {
            nodes: natural_loop.nodes.clone(),
            continue_target,
            exit,
            continue_prelude: self.tail_payload(tail.as_ref()),
            header,
            increment_target: None,
            increment_prelude: Arc::from(Vec::<StructuredStatement>::new()),
            continue_trampolines: Some(continue_hops.clone()),
            extra_exits: None,
        };

        let body: StructuredStatement = if inside.target == header {
            self.append_tail_payload(empty_block(), tail.as_ref())
        } else {
            let mut seq_body = empty_block();
            let mut seq_reached = false;
            let seq_ok = self.try_sequence(
                inside.target,
                Some(continue_target),
                &body_nodes,
                Some(&context),
                None,
                &mut seq_body,
                &mut seq_reached,
            );
            if !seq_ok {
                self.note_failure(&format!(
                    "B{} 前测循环的体（自 B{}）归约不出来。",
                    natural_loop.header, inside.target
                ));
                return None;
            }
            seq_body
        };
        self.consume_unvisited_header_hops(&continue_hops);
        if !self.loop_nodes_consumed(natural_loop) {
            let mut left: Vec<i32> = natural_loop
                .nodes
                .iter()
                .copied()
                .filter(|id| !self.visited.contains(&id) && !self.absorbed.contains(&id))
                .collect();
            left.sort_unstable();
            let left_text = left
                .iter()
                .map(|id| format!("B{id}"))
                .collect::<Vec<_>>()
                .join(", ");
            self.note_failure(&format!(
                "B{} 前测循环归约后仍有环内块没消费：{}。",
                natural_loop.header, left_text
            ));
            return None;
        }

        let condition: Arc<SemanticExpression> = if inside.kind == StructuredEdgeKind::True {
            branch_condition(&branch)
        } else {
            StructuredStatementFactory::negate(&branch_condition(&branch))
        };
        let mut header_payload: Vec<StructuredStatement> = Vec::new();
        for id in prefix.iter().copied() {
            header_payload.extend(
                StructuredStatementFactory::payload(&self.graph.nodes()[&id])
                    .iter()
                    .cloned(),
            );
        }
        let evidence = StructuredStatementFactory::node_evidence(&self.graph.nodes()[&header]);
        let statement = if header_payload.is_empty() {
            StructuredStatement::While {
                condition,
                body: Box::new(body),
                evidence,
            }
        } else {
            let guard = StructuredStatement::If {
                condition: StructuredStatementFactory::negate(&condition),
                then: Box::new(StructuredStatementFactory::block([
                    StructuredStatement::Break {
                        evidence: branch.evidence.clone(),
                    },
                ])),
                otherwise: None,
                evidence: branch.evidence.clone(),
            };
            let mut loop_body_statements = header_payload;
            loop_body_statements.push(guard);
            loop_body_statements.extend(block_statements(&body));
            StructuredStatement::While {
                condition: true_constant(&branch.evidence),
                body: Box::new(StructuredStatementFactory::block(loop_body_statements)),
                evidence,
            }
        };

        Some((statement, Some(exit)))
    }

    fn try_while_true_from_header_if(
        &mut self,
        natural_loop: &NaturalLoop,
        exit: i32,
    ) -> Option<(StructuredStatement, Option<i32>)> {
        let (prefix, condition_id) = self.try_walk_header_prefix(natural_loop)?;

        let condition_node = self.graph.nodes()[&condition_id].clone();
        if condition_node.normal_successors().len() != 2
            || condition_node
                .normal_successors()
                .iter()
                .any(|edge| !natural_loop.nodes.contains(&edge.target))
        {
            return None;
        }

        for id in prefix.iter().copied() {
            if !self.visited.insert(id) {
                return None;
            }
        }

        for id in prefix.iter().copied() {
            let successors: Vec<StructuredControlFlowEdge> =
                self.graph.nodes()[&id].normal_successors().to_vec();
            for edge in &successors {
                self.coverage.cover(edge);
            }
        }

        let header = natural_loop.header;
        let context = LoopContext {
            nodes: natural_loop.nodes.clone(),
            continue_target: header,
            exit,
            continue_prelude: Arc::from(Vec::<StructuredStatement>::new()),
            header,
            increment_target: None,
            increment_prelude: Arc::from(Vec::<StructuredStatement>::new()),
            continue_trampolines: None,
            extra_exits: None,
        };
        let mut body_nodes = natural_loop.nodes.clone();
        for id in prefix.iter().copied() {
            body_nodes.shift_remove(&id);
        }

        let mut body = empty_block();
        let mut reached = false;
        if !self.try_sequence(
            condition_id,
            Some(header),
            &body_nodes,
            Some(&context),
            None,
            &mut body,
            &mut reached,
        ) {
            return None;
        }
        if !reached
            || !self.loop_nodes_consumed(natural_loop)
            || !StructuredStatementFactory::has_loop_exit(&body)
        {
            return None;
        }

        let mut header_payload: Vec<StructuredStatement> = Vec::new();
        for id in prefix.iter().copied() {
            header_payload.extend(
                StructuredStatementFactory::payload(&self.graph.nodes()[&id])
                    .iter()
                    .cloned(),
            );
        }
        let evidence = StructuredStatementFactory::node_evidence(&self.graph.nodes()[&header]);
        let loop_body = if header_payload.is_empty() {
            body
        } else {
            let mut statements = header_payload;
            statements.extend(block_statements(&body));
            StructuredStatementFactory::block(statements)
        };
        let statement = StructuredStatement::While {
            condition: true_constant(&evidence),
            body: Box::new(loop_body),
            evidence: evidence.clone(),
        };
        Some((statement, Some(exit)))
    }

    fn try_walk_header_prefix(&mut self, natural_loop: &NaturalLoop) -> Option<(Vec<i32>, i32)> {
        let mut chain: Vec<i32> = Vec::new();
        let mut current = natural_loop.header;
        let mut seen: HashSet<i32> = HashSet::new();
        loop {
            if !natural_loop.nodes.contains(&current) || !seen.insert(current) {
                self.note_failure(&format!(
                    "B{} 头链走到 B{} 出了环（环内 {} 块）或已回环。",
                    natural_loop.header,
                    current,
                    natural_loop.nodes.len()
                ));
                return None;
            }

            let node = self.graph.nodes()[&current].clone();
            let terminator = StructuredStatementFactory::terminator(&node.block).cloned();
            if terminator.as_ref().is_some_and(|stmt| {
                matches!(stmt.kind, SemanticStatementKind::ConditionalBranch { .. })
            }) {
                if chain.is_empty() {
                    self.note_failure(&format!(
                        "B{} 自己就是条件块，头链前缀是空的。",
                        natural_loop.header
                    ));
                    return None;
                }

                return Some((chain, current));
            }

            let successor_in = node.normal_successors().len() == 1
                && natural_loop
                    .nodes
                    .contains(&node.normal_successors()[0].target);
            if !matches!(
                terminator.as_ref().map(|stmt| &stmt.kind),
                Some(SemanticStatementKind::Branch { .. })
            ) || node.normal_successors().len() != 1
                || !Self::is_header_prefix_payload(&node)
                || !successor_in
            {
                let payload_bool = if Self::is_header_prefix_payload(&node) {
                    "True"
                } else {
                    "False"
                };
                let successor_bool = if successor_in { "True" } else { "False" };
                self.note_failure(&format!(
                    "B{} 头链在 B{} 断开：终结符 {}、正常后继 {} 条、载荷纯赋值 {}、后继在环内 {}。",
                    natural_loop.header,
                    current,
                    terminator_type_name(terminator.as_ref()),
                    node.normal_successors().len(),
                    payload_bool,
                    successor_bool
                ));
                return None;
            }

            chain.push(current);
            current = node.normal_successors()[0].target;
        }
    }

    fn try_find_header_condition_chain(
        &mut self,
        natural_loop: &NaturalLoop,
        exit: i32,
    ) -> Option<(
        Vec<i32>,
        SemanticStatement,
        StructuredControlFlowEdge,
        StructuredControlFlowEdge,
    )> {
        let (payload, condition_id) = self.try_walk_header_prefix(natural_loop)?;

        let node = self.graph.nodes()[&condition_id].clone();
        let found = StructuredStatementFactory::terminator(&node.block)?.clone();
        if !matches!(found.kind, SemanticStatementKind::ConditionalBranch { .. }) {
            return None;
        }

        let successors: Vec<StructuredControlFlowEdge> = node.normal_successors().to_vec();
        let insides: Vec<StructuredControlFlowEdge> = successors
            .iter()
            .filter(|edge| natural_loop.nodes.contains(&edge.target))
            .cloned()
            .collect();
        let outsides: Vec<StructuredControlFlowEdge> = successors
            .iter()
            .filter(|edge| !natural_loop.nodes.contains(&edge.target) && edge.target == exit)
            .cloned()
            .collect();
        if insides.len() != 1
            || outsides.len() != 1
            || successors.len() != 2
            || self.is_thin_header_back_edge(natural_loop, insides[0].target)
        {
            // 记下是哪一项不成立：这条路管的是「头块只算条件、条件在下一块」那种 while。
            let suffix = if insides.len() == 1
                && self.is_thin_header_back_edge(natural_loop, insides[0].target)
            {
                "，环内那条是薄回边"
            } else {
                ""
            };
            self.note_failure(&format!(
                "B{} 头链条件 B{} 不成一进一出：环内 {} 条、出口 {} 条、正常后继 {} 条{}。",
                natural_loop.header,
                condition_id,
                insides.len(),
                outsides.len(),
                successors.len(),
                suffix
            ));
            return None;
        }

        let mut prefix = payload;
        prefix.push(condition_id);
        Some((prefix, found, insides[0].clone(), outsides[0].clone()))
    }

    fn try_do_while(
        &mut self,
        natural_loop: &NaturalLoop,
        exit: i32,
    ) -> Option<(StructuredStatement, Option<i32>)> {
        if natural_loop.latches.len() == 1 {
            let latch_id = *natural_loop.latches.iter().next()?;
            if let Some(result) =
                self.try_do_while_from_condition(natural_loop, latch_id, exit, None, None, None)
            {
                return Some(result);
            }

            // 头/latch 都是无条件跳、条件在体末尾：`goto head` 那块只是 SSA 回边的空壳。
            // 把它剥掉，真正的 latch 是它唯一的条件前驱。continue 会再给这块加前驱。
            if let Some((condition_id, thin_back)) =
                self.try_resolve_thin_latch(natural_loop, latch_id, exit)
                && let Some(result) = self.try_do_while_from_condition(
                    natural_loop,
                    condition_id,
                    exit,
                    Some(latch_id),
                    Some(thin_back),
                    None,
                )
            {
                return Some(result);
            }
        } else if let Some(result) = self
            .try_do_while_from_continue_latches(natural_loop, exit)
            .or_else(|| self.try_do_while_from_thin_latches(natural_loop, exit))
        {
            return Some(result);
        }

        let mut sorted_latches: Vec<i32> = natural_loop.latches.iter().copied().collect();
        sorted_latches.sort_unstable();
        let latch_list = sorted_latches
            .iter()
            .map(|id| format!("B{id}"))
            .collect::<Vec<_>>()
            .join(", ");
        self.note_failure(&format!(
            "B{} do-while 需要能识别的条件 latch，实际 {} 个（{}）。",
            natural_loop.header,
            natural_loop.latches.len(),
            latch_list
        ));
        None
    }

    /// 循环里的 `continue` 是第二条回边，教科书「唯一 latch」会把整段打成 goto。
    /// 仍要求恰好一个带出口的条件 latch，其余回边只能是跳回头的 continue。
    fn try_do_while_from_continue_latches(
        &mut self,
        natural_loop: &NaturalLoop,
        exit: i32,
    ) -> Option<(StructuredStatement, Option<i32>)> {
        let condition_latches: Vec<i32> = natural_loop
            .latches
            .iter()
            .copied()
            .filter(|id| self.is_exiting_condition_latch(*id, exit, natural_loop))
            .collect();
        if condition_latches.len() != 1 {
            return None;
        }

        let latch_id = condition_latches[0];
        for other in natural_loop
            .latches
            .iter()
            .copied()
            .filter(|id| *id != latch_id)
        {
            // 直接跳回头部的回边不是 do-while 的 continue：C# 的 continue 在 do-while 里先求底部条件。
            if !self.is_continue_latch(other, natural_loop.header, &natural_loop.nodes)
                || other != latch_id
            {
                return None;
            }
        }

        self.try_do_while_from_condition(natural_loop, latch_id, exit, None, None, None)
    }

    /// continue 跳到空块再回 head，增量也是空回边：两条 latch 都是 `b header`。
    /// 条件在增量的前驱上。把空 continue 块当成 continue 跳板，增量仍是 IncrementTarget。
    fn try_do_while_from_thin_latches(
        &mut self,
        natural_loop: &NaturalLoop,
        exit: i32,
    ) -> Option<(StructuredStatement, Option<i32>)> {
        if natural_loop.latches.len() < 2
            || natural_loop
                .latches
                .iter()
                .any(|id| !self.is_thin_header_back_edge(natural_loop, *id))
        {
            return None;
        }

        let mut increment_id: Option<i32> = None;
        let mut condition_id = -1;
        let mut thin_back: Option<StructuredControlFlowEdge> = None;
        for latch_id in natural_loop.latches.iter().copied() {
            let Some((cond, back)) = self.try_resolve_thin_latch(natural_loop, latch_id, exit)
            else {
                continue;
            };

            if increment_id.is_some() {
                return None;
            }

            increment_id = Some(latch_id);
            condition_id = cond;
            thin_back = Some(back);
        }

        let Some(increment) = increment_id else {
            return None;
        };
        if thin_back.is_none() {
            return None;
        }

        let mut trampolines: IndexSet<i32> = natural_loop
            .latches
            .iter()
            .copied()
            .filter(|id| *id != increment)
            .collect();
        for id in self.empty_header_continue_hops(natural_loop) {
            if id != increment {
                trampolines.insert(id);
            }
        }
        self.try_do_while_from_condition(
            natural_loop,
            condition_id,
            exit,
            Some(increment),
            thin_back,
            Some(trampolines),
        )
    }

    fn is_thin_header_back_edge(&self, natural_loop: &NaturalLoop, latch_id: i32) -> bool {
        let latch = &self.graph.nodes()[&latch_id];
        let target_matches = matches!(
            StructuredStatementFactory::terminator(&latch.block).map(|stmt| &stmt.kind),
            Some(SemanticStatementKind::Branch { target_block }) if *target_block == natural_loop.header
        );
        target_matches
            && latch.normal_successors().len() == 1
            && latch.normal_successors()[0].target == natural_loop.header
            && Self::is_back_edge_payload(latch)
    }

    /// clang 在回边路径上插的空块：从该块沿「空、单后继、环内」走到循环头。
    const MAXIMUM_HEADER_HOP_LENGTH: usize = 8;

    fn empty_header_continue_hops(&self, natural_loop: &NaturalLoop) -> IndexSet<i32> {
        let mut hops: IndexSet<i32> = IndexSet::new();
        for id in natural_loop.nodes.iter().copied() {
            if id != natural_loop.header && self.is_empty_path_to_header(id, natural_loop) {
                hops.insert(id);
            }
        }

        hops
    }

    fn is_empty_path_to_header(&self, start: i32, natural_loop: &NaturalLoop) -> bool {
        let mut seen: HashSet<i32> = HashSet::new();
        let mut current = start;
        for _ in 0..Self::MAXIMUM_HEADER_HOP_LENGTH {
            if current == natural_loop.header
                || !seen.insert(current)
                || !natural_loop.nodes.contains(&current)
            {
                return false;
            }
            let Some(node) = self.graph.node(current) else {
                return false;
            };
            if node.normal_successors().len() != 1 || !Self::is_empty_hop_payload(node) {
                return false;
            }

            let dest = node.normal_successors()[0].target;
            if dest == natural_loop.header {
                return true;
            }

            current = dest;
        }

        false
    }

    fn is_empty_hop_payload(node: &ControlFlowNode) -> bool {
        StructuredStatementFactory::payload(node).is_empty()
    }

    fn consume_unvisited_header_hops(&mut self, hops: &IndexSet<i32>) {
        for id in hops.iter().copied() {
            if self.visited.contains(&id) || self.absorbed.contains(&id) {
                continue;
            }

            self.absorbed.insert(id);
            let Some(node) = self.graph.node(id) else {
                continue;
            };
            let successors: Vec<StructuredControlFlowEdge> = node.normal_successors().to_vec();
            for edge in &successors {
                self.coverage.cover(edge);
            }
        }
    }

    fn is_empty_header_hop_edge(
        edge: &StructuredControlFlowEdge,
        loop_context: &LoopContext,
    ) -> bool {
        loop_context
            .continue_trampolines
            .as_ref()
            .is_some_and(|hops| hops.contains(&edge.target))
            || edge.target == loop_context.header
    }

    fn is_break_action(action: Option<&StructuredStatement>) -> bool {
        match action {
            Some(StructuredStatement::Break { .. }) => true,
            Some(StructuredStatement::Block { .. }) => {
                let statements = block_statements(action.expect("checked"));
                statements.len() == 1 && matches!(statements[0], StructuredStatement::Break { .. })
            }
            _ => false,
        }
    }

    fn is_bare_continue_action(action: Option<&StructuredStatement>) -> bool {
        match action {
            Some(StructuredStatement::Continue { .. }) => true,
            Some(StructuredStatement::Block { .. }) => {
                let statements = block_statements(action.expect("checked"));
                statements.len() == 1
                    && matches!(statements[0], StructuredStatement::Continue { .. })
            }
            _ => false,
        }
    }

    fn is_exiting_condition_latch(
        &self,
        latch_id: i32,
        exit: i32,
        natural_loop: &NaturalLoop,
    ) -> bool {
        let node = &self.graph.nodes()[&latch_id];
        matches!(
            StructuredStatementFactory::terminator(&node.block).map(|stmt| &stmt.kind),
            Some(SemanticStatementKind::ConditionalBranch { .. })
        ) && node.normal_successors().len() == 2
            && node
                .normal_successors()
                .iter()
                .any(|edge| edge.target == natural_loop.header)
            && node
                .normal_successors()
                .iter()
                .any(|edge| edge.target == exit)
    }

    fn is_continue_latch(&self, latch_id: i32, header: i32, loop_nodes: &IndexSet<i32>) -> bool {
        let node = self.graph.nodes()[&latch_id].clone();
        let terminator = StructuredStatementFactory::terminator(&node.block).cloned();
        if matches!(
            terminator.as_ref().map(|stmt| &stmt.kind),
            Some(SemanticStatementKind::Branch { target_block }) if *target_block == header
        ) {
            return true;
        }

        matches!(
            terminator.as_ref().map(|stmt| &stmt.kind),
            Some(SemanticStatementKind::ConditionalBranch { .. })
        ) && node
            .normal_successors()
            .iter()
            .any(|edge| edge.target == header)
            && node
                .normal_successors()
                .iter()
                .all(|edge| edge.target == header || loop_nodes.contains(&edge.target))
    }

    /// 回边块：终结符是回 head 的直落。循环内带出口的那条前驱才是条件。
    fn try_resolve_thin_latch(
        &self,
        natural_loop: &NaturalLoop,
        latch_id: i32,
        exit: i32,
    ) -> Option<(i32, StructuredControlFlowEdge)> {
        let latch = self.graph.nodes()[&latch_id].clone();
        if !matches!(
            StructuredStatementFactory::terminator(&latch.block).map(|stmt| &stmt.kind),
            Some(SemanticStatementKind::Branch { target_block }) if *target_block == natural_loop.header
        ) || latch.normal_successors().len() != 1
            || latch.normal_successors()[0].target != natural_loop.header
            || !Self::is_back_edge_payload(&latch)
        {
            return None;
        }

        let mut predecessors: Vec<i32> = Vec::new();
        for edge in latch.predecessors() {
            if natural_loop.nodes.contains(&edge.source)
                && edge.source != latch_id
                && !predecessors.contains(&edge.source)
            {
                predecessors.push(edge.source);
            }
        }
        // continue 会再跳到这块增量上，前驱就不止条件那一个。带出口的那条才是循环条件。
        let exiting: Vec<i32> = predecessors
            .into_iter()
            .filter(|id| self.predecessor_exits_loop(*id, exit, natural_loop))
            .collect();
        if exiting.len() != 1 {
            return None;
        }

        let candidate = self.graph.nodes()[&exiting[0]].clone();
        if !matches!(
            StructuredStatementFactory::terminator(&candidate.block).map(|stmt| &stmt.kind),
            Some(SemanticStatementKind::ConditionalBranch { .. })
        ) || candidate.normal_successors().len() != 2
            || candidate
                .normal_successors()
                .iter()
                .filter(|edge| edge.target == latch_id)
                .count()
                != 1
        {
            return None;
        }

        let outside = candidate
            .normal_successors()
            .iter()
            .find(|edge| edge.target != latch_id)?;
        if outside.target != exit {
            return None;
        }

        Some((exiting[0], latch.normal_successors()[0].clone()))
    }

    fn predecessor_exits_loop(
        &self,
        predecessor: i32,
        exit: i32,
        _natural_loop: &NaturalLoop,
    ) -> bool {
        self.graph.nodes()[&predecessor]
            .normal_successors()
            .iter()
            .any(|edge| edge.target == exit)
    }

    /// 环里的块都写出来了。落地点和 catch 体只经异常边可达，也算在内。
    fn loop_nodes_consumed(&self, natural_loop: &NaturalLoop) -> bool {
        natural_loop.nodes.iter().all(|id| {
            self.visited.contains(id)
                || self.absorbed.contains(id)
                || !self.graph.reachable_with_exceptions().contains(id)
        })
    }

    /// φ 拷贝跳板只能是纯搬运（`x = y`、`x = 常量`）。
    fn is_phi_copy_payload(node: &ControlFlowNode) -> bool {
        StructuredStatementFactory::payload(node)
            .iter()
            .all(|statement| {
                let StructuredStatement::Semantic { statement, .. } = statement else {
                    return false;
                };
                match &statement.kind {
                    SemanticStatementKind::StoreIntrinsic { .. } => true,
                    SemanticStatementKind::Assign { value, .. } => match &value.kind {
                        SemanticExpressionKind::Local { .. }
                        | SemanticExpressionKind::Parameter { .. }
                        | SemanticExpressionKind::Constant { .. } => true,
                        SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                            matches!(name.as_ref(), "Default" | "Uninitialized")
                        }
                        _ => false,
                    },
                    _ => false,
                }
            })
    }

    /// 头部链的载荷原样进 `while (true)` 体，不会丢，所以比 φ 跳板宽。
    fn is_header_prefix_payload(node: &ControlFlowNode) -> bool {
        StructuredStatementFactory::payload(node)
            .iter()
            .all(|statement| {
                let StructuredStatement::Semantic { statement, .. } = statement else {
                    return false;
                };
                matches!(
                    statement.kind,
                    SemanticStatementKind::Assign { .. }
                        | SemanticStatementKind::StoreIntrinsic { .. }
                )
            })
    }

    /// 回边可以比头部链更肥：只要求「做完就跳回头」。受异常处理器保护的块不算。
    fn is_back_edge_payload(node: &ControlFlowNode) -> bool {
        node.block.exception_successors.is_empty()
            && StructuredStatementFactory::payload(node)
                .iter()
                .all(|statement| {
                    let StructuredStatement::Semantic { statement, .. } = statement else {
                        return false;
                    };
                    matches!(
                        statement.kind,
                        SemanticStatementKind::Assign { .. }
                            | SemanticStatementKind::StoreIntrinsic { .. }
                            | SemanticStatementKind::Expression { .. }
                    )
                })
    }

    fn try_do_while_from_condition(
        &mut self,
        natural_loop: &NaturalLoop,
        latch_id: i32,
        exit: i32,
        thin_latch_id: Option<i32>,
        thin_back_edge: Option<StructuredControlFlowEdge>,
        continue_trampolines: Option<IndexSet<i32>>,
    ) -> Option<(StructuredStatement, Option<i32>)> {
        let latch = self.graph.nodes()[&latch_id].clone();
        let branch = StructuredStatementFactory::terminator(&latch.block)?.clone();
        if !matches!(branch.kind, SemanticStatementKind::ConditionalBranch { .. }) {
            return None;
        }

        let continue_target = thin_latch_id.unwrap_or(natural_loop.header);
        let successors: Vec<StructuredControlFlowEdge> = latch.normal_successors().to_vec();
        let back_edges: Vec<StructuredControlFlowEdge> = successors
            .iter()
            .filter(|edge| edge.target == continue_target)
            .cloned()
            .collect();
        let outside_edges: Vec<StructuredControlFlowEdge> = successors
            .iter()
            .filter(|edge| edge.target == exit)
            .cloned()
            .collect();
        if back_edges.len() != 1 || outside_edges.len() != 1 || successors.len() != 2 {
            return None;
        }

        let back = back_edges[0].clone();
        let outside = outside_edges[0].clone();
        // 薄 latch 上的载荷会被拼到体末、条件之前：带载荷的薄 latch 不收成 do-while。
        if let Some(thin_latch) = thin_latch_id {
            let thin_payload =
                StructuredStatementFactory::payload(&self.graph.nodes()[&thin_latch]);
            if thin_payload
                .iter()
                .any(|item| !StructuredContinuation::is_invisible(item))
            {
                return None;
            }
        }

        let mut body_nodes = natural_loop.nodes.clone();
        body_nodes.shift_remove(&latch_id);
        if let Some(thin_id) = thin_latch_id {
            body_nodes.shift_remove(&thin_id);
        }

        if let Some(extra_latches) = continue_trampolines.as_ref() {
            for trampoline in extra_latches.iter().copied() {
                body_nodes.shift_remove(&trampoline);
            }
        }

        let body: StructuredStatement = if latch_id == natural_loop.header {
            if natural_loop.nodes.len() != 1
                || thin_latch_id.is_some()
                || !self.visited.insert(latch_id)
            {
                return None;
            }

            StructuredStatementFactory::block(
                StructuredStatementFactory::payload(&latch).iter().cloned(),
            )
        } else {
            let latch_payload = StructuredStatementFactory::payload(&latch);
            let increment_payload: Arc<[StructuredStatement]> = match thin_latch_id {
                Some(copy_id) => StructuredStatementFactory::payload(&self.graph.nodes()[&copy_id]),
                None => Arc::from(Vec::<StructuredStatement>::new()),
            };
            let context = LoopContext {
                nodes: natural_loop.nodes.clone(),
                continue_target: latch_id,
                exit,
                continue_prelude: latch_payload,
                header: natural_loop.header,
                increment_target: thin_latch_id,
                increment_prelude: increment_payload,
                continue_trampolines: continue_trampolines.clone(),
                extra_exits: None,
            };
            let mut seq_body = empty_block();
            let mut seq_reached = false;
            if !self.try_sequence(
                natural_loop.header,
                Some(latch_id),
                &body_nodes,
                Some(&context),
                Some(natural_loop.header),
                &mut seq_body,
                &mut seq_reached,
            ) {
                return None;
            }
            if !self.visited.insert(latch_id) {
                return None;
            }
            seq_body
        };

        if let Some(visited_thin) = thin_latch_id
            && !self.visited.insert(visited_thin)
        {
            return None;
        }

        if let Some(visited_trampolines) = continue_trampolines.as_ref() {
            for trampoline in visited_trampolines.iter().copied() {
                if !self.visited.insert(trampoline) {
                    return None;
                }

                let successors: Vec<StructuredControlFlowEdge> =
                    self.graph.nodes()[&trampoline].normal_successors().to_vec();
                for edge in &successors {
                    self.coverage.cover(edge);
                }
            }
        }

        self.coverage.cover(&back);
        self.coverage.cover(&outside);
        if let Some(thin_back) = thin_back_edge.as_ref() {
            self.coverage.cover(thin_back);
        }

        if !self.loop_nodes_consumed(natural_loop) {
            return None;
        }

        // 条件块载荷已经作为 ContinuePrelude 写进体末。这里只补薄 latch 上回边的 SSA 拷贝。
        let copies: Arc<[StructuredStatement]> = match thin_latch_id {
            Some(thin_copy) => StructuredStatementFactory::payload(&self.graph.nodes()[&thin_copy]),
            None => Arc::from(Vec::<StructuredStatement>::new()),
        };
        let body = if copies.is_empty() {
            body
        } else {
            let mut statements = block_statements(&body);
            statements.extend(copies.iter().cloned());
            StructuredStatementFactory::block(statements)
        };

        let condition: Arc<SemanticExpression> = if back.kind == StructuredEdgeKind::True {
            branch_condition(&branch)
        } else {
            StructuredStatementFactory::negate(&branch_condition(&branch))
        };
        let statement = StructuredStatement::DoWhile {
            body: Box::new(body),
            condition,
            evidence: StructuredStatementFactory::node_evidence(&latch),
        };
        Some((statement, Some(exit)))
    }

    /// 主文件调用面（out 参形态）：委托给 `try_loop_conditional_inner` 的三元组结果
    /// （成功、`next`、`handled`）。
    pub(crate) fn try_loop_conditional(
        &mut self,
        branch: &SemanticStatement,
        true_edge: &StructuredControlFlowEdge,
        false_edge: &StructuredControlFlowEdge,
        loop_context: Option<&LoopContext>,
        allowed: &IndexSet<i32>,
        stop: Option<i32>,
        statements: &mut Vec<StructuredStatement>,
        next: &mut Option<i32>,
        handled: &mut bool,
    ) -> bool {
        let (success, following, was_handled) = self.try_loop_conditional_inner(
            branch,
            true_edge,
            false_edge,
            loop_context,
            allowed,
            stop,
            statements,
        );
        *next = following;
        *handled = was_handled;
        success
    }

    fn try_loop_conditional_inner(
        &mut self,
        branch: &SemanticStatement,
        true_edge: &StructuredControlFlowEdge,
        false_edge: &StructuredControlFlowEdge,
        loop_context: Option<&LoopContext>,
        allowed: &IndexSet<i32>,
        stop: Option<i32>,
        statements: &mut Vec<StructuredStatement>,
    ) -> (bool, Option<i32>, bool) {
        let Some(loop_context) = loop_context else {
            return (true, None, false);
        };

        // 菱形 `if (c) x = a; else x = b;` 汇在本区域的 stop（do-while 的条件块）上：
        // 那就是普通的 if / else，交给汇合点归约，载荷只在体末写一次。
        if stop.is_some_and(|join_at_stop| {
            (self.is_phi_copy_continue_hop(true_edge.target, loop_context)
                || self.is_phi_copy_continue_hop(false_edge.target, loop_context))
                && self.is_arm_into_stop(true_edge.target, join_at_stop, allowed)
                && self.is_arm_into_stop(false_edge.target, join_at_stop, allowed)
        }) {
            return (true, None, false);
        }

        // 一臂落到 φ 拷贝跳板，而那块正是这颗 if 两臂的汇合点：它是普通汇合，不是 continue。
        if (self.is_phi_copy_continue_hop(true_edge.target, loop_context)
            || self.is_phi_copy_continue_hop(false_edge.target, loop_context))
            && let Some(hop_join) = self
                .analysis
                .nearest_common_post_dominator(true_edge.target, false_edge.target)
            && (hop_join == true_edge.target || hop_join == false_edge.target)
            && allowed.contains(&hop_join)
            && !self.visited.contains(&hop_join)
            && !self.absorbed.contains(&hop_join)
        {
            return (true, None, false);
        }

        let mut true_action = self.loop_action(true_edge, loop_context, stop);
        let mut false_action = self.loop_action(false_edge, loop_context, stop);
        if true_action.is_none() && false_action.is_none() {
            return (
                loop_context.nodes.contains(&true_edge.target)
                    && loop_context.nodes.contains(&false_edge.target),
                None,
                false,
            );
        }

        if (true_action.is_none() && !Self::is_fallthrough(true_edge.target, stop, allowed))
            || (false_action.is_none() && !Self::is_fallthrough(false_edge.target, stop, allowed))
        {
            return (false, None, false);
        }

        self.coverage.cover(true_edge);
        self.coverage.cover(false_edge);
        // `if (c) break;` 之后落到回边：回边是隐式 continue，不能收成 `if (c) break; else continue;`。
        // 带增量载荷的 continue 不是隐式回边，仍走 if/else。
        if Self::is_break_action(true_action.as_ref())
            && Self::is_bare_continue_action(false_action.as_ref())
            && Self::is_empty_header_hop_edge(false_edge, loop_context)
        {
            false_action = None;
        } else if Self::is_break_action(false_action.as_ref())
            && Self::is_bare_continue_action(true_action.as_ref())
            && Self::is_empty_header_hop_edge(true_edge, loop_context)
        {
            true_action = None;
        }

        if let (Some(true_stmt), Some(false_stmt)) = (true_action.clone(), false_action.clone()) {
            statements.push(StructuredStatement::If {
                condition: branch_condition(branch),
                then: Box::new(StructuredStatementFactory::block([true_stmt])),
                otherwise: Some(Box::new(StructuredStatementFactory::block([false_stmt]))),
                evidence: branch.evidence.clone(),
            });
            return (true, None, true);
        }

        if let Some(true_stmt) = true_action {
            statements.push(StructuredStatement::If {
                condition: branch_condition(branch),
                then: Box::new(StructuredStatementFactory::block([true_stmt])),
                otherwise: None,
                evidence: branch.evidence.clone(),
            });
            return (true, Some(false_edge.target), true);
        }

        statements.push(StructuredStatement::If {
            condition: StructuredStatementFactory::negate(&branch_condition(branch)),
            then: Box::new(StructuredStatementFactory::block([
                false_action.expect("falseAction present here")
            ])),
            otherwise: None,
            evidence: branch.evidence.clone(),
        });
        (true, Some(true_edge.target), true)
    }

    fn is_fallthrough(target: i32, stop: Option<i32>, allowed: &IndexSet<i32>) -> bool {
        Some(target) == stop || allowed.contains(&target)
    }

    /// 菱形的一臂：区域内、只有一条普通后继且就是 stop、没有异常边的单块。
    fn is_arm_into_stop(&self, target: i32, stop: i32, allowed: &IndexSet<i32>) -> bool {
        target != stop
            && allowed.contains(&target)
            && !self.visited.contains(&target)
            && self.graph.node(target).is_some_and(|node| {
                node.normal_successors().len() == 1
                    && node.normal_successors()[0].target == stop
                    && node.block.exception_successors.is_empty()
                    && node.predecessors().len() == 1
            })
    }

    pub(crate) fn loop_action(
        &mut self,
        edge: &StructuredControlFlowEdge,
        loop_context: &LoopContext,
        stop: Option<i32>,
    ) -> Option<StructuredStatement> {
        if stop.is_some_and(|stop_id| edge.target == stop_id) {
            return None;
        }

        // 多出口循环的次要续流：写成显式 goto，标签由外层区域在走到那块时发。
        if loop_context
            .extra_exits
            .as_ref()
            .is_some_and(|extra_exits| extra_exits.contains(&edge.target))
        {
            return Some(StructuredStatement::Goto {
                target_label: Arc::from(format!("B{}", edge.target)),
                evidence: edge.evidence.clone(),
            });
        }

        if loop_context.increment_target == Some(edge.target) {
            return Some(if loop_context.increment_prelude.is_empty() {
                StructuredStatement::Continue {
                    evidence: edge.evidence.clone(),
                }
            } else {
                let mut statements: Vec<StructuredStatement> =
                    loop_context.increment_prelude.iter().cloned().collect();
                statements.push(StructuredStatement::Continue {
                    evidence: edge.evidence.clone(),
                });
                StructuredStatementFactory::block(statements)
            });
        }

        if loop_context
            .continue_trampolines
            .as_ref()
            .is_some_and(|trampolines| trampolines.contains(&edge.target))
        {
            return Some(StructuredStatement::Continue {
                evidence: edge.evidence.clone(),
            });
        }

        if edge.target == loop_context.continue_target {
            return Some(if loop_context.continue_prelude.is_empty() {
                StructuredStatement::Continue {
                    evidence: edge.evidence.clone(),
                }
            } else {
                let mut statements: Vec<StructuredStatement> =
                    loop_context.continue_prelude.iter().cloned().collect();
                statements.push(StructuredStatement::Continue {
                    evidence: edge.evidence.clone(),
                });
                StructuredStatementFactory::block(statements)
            });
        }

        if edge.target == loop_context.header && edge.target != loop_context.continue_target {
            return Some(StructuredStatement::Continue {
                evidence: edge.evidence.clone(),
            });
        }

        if self.is_phi_copy_continue_hop(edge.target, loop_context) {
            // 跳板上的 φ 拷贝 / 常量赋值要跟着 continue 走；跳板落到条件块或增量块时，
            // 那边的载荷同样要先写，否则 do-while 的 continue 会跳过它。
            let hop = self.graph.nodes()[&edge.target].clone();
            let next = hop.normal_successors()[0].target;
            let prelude: Arc<[StructuredStatement]> = if next == loop_context.continue_target {
                loop_context.continue_prelude.clone()
            } else if loop_context.increment_target == Some(next)
                && !loop_context.increment_prelude.is_empty()
            {
                loop_context.increment_prelude.clone()
            } else {
                Arc::from(Vec::<StructuredStatement>::new())
            };
            let mut statements: Vec<StructuredStatement> =
                StructuredStatementFactory::payload(&hop)
                    .iter()
                    .cloned()
                    .collect();
            statements.extend(prelude.iter().cloned());
            statements.push(StructuredStatement::Continue {
                evidence: edge.evidence.clone(),
            });
            return Some(StructuredStatementFactory::block(statements));
        }

        // 多层空跳板不在这里沿链走、也不在这里记账，由 EmptyHeaderContinueHops 登记。
        if edge.target == loop_context.exit {
            Some(self.loop_exit_transfer(loop_context, &edge.evidence))
        } else {
            None
        }
    }

    /// continue 常先落到 SSA φ 拷贝再进增量 / 条件块，不是空跳板也不是增量本身。
    fn is_phi_copy_continue_hop(&self, target: i32, loop_context: &LoopContext) -> bool {
        if target == loop_context.continue_target
            || target == loop_context.header
            || loop_context.increment_target == Some(target)
            || loop_context
                .continue_trampolines
                .as_ref()
                .is_some_and(|known| known.contains(&target))
        {
            return false;
        }
        let Some(node) = self.graph.node(target) else {
            return false;
        };
        if node.normal_successors().len() != 1
            || !Self::is_phi_copy_payload(node)
            || StructuredStatementFactory::payload(node).is_empty()
        {
            return false;
        }

        let next = node.normal_successors()[0].target;
        next == loop_context.continue_target
            || loop_context.increment_target == Some(next)
            || next == loop_context.header
            || loop_context
                .continue_trampolines
                .as_ref()
                .is_some_and(|hops| hops.contains(&next))
    }

    pub(crate) fn absorb_continue_hop(&mut self, target: i32, loop_context: &LoopContext) {
        if !self.is_phi_copy_continue_hop(target, loop_context) {
            return;
        }
        let Some(node) = self.graph.node(target).cloned() else {
            return;
        };

        self.visited.insert(target);
        self.absorbed.insert(target);
        for edge in node.normal_successors() {
            self.coverage.cover(edge);
        }
    }
}

/// C# `StructuredStatementFactory.Block([])`。
fn empty_block() -> StructuredStatement {
    StructuredStatementFactory::block(Vec::<StructuredStatement>::new())
}

/// C# `block.Statements`（块变体内的语句）；非块入参按单语句对待（仅防御，
/// 本文件各调用点入参恒为块）。
fn block_statements(statement: &StructuredStatement) -> Vec<StructuredStatement> {
    match statement {
        StructuredStatement::Block { statements, .. } => statements.iter().cloned().collect(),
        other => vec![other.clone()],
    }
}

/// C# `new SemanticExpression.Constant(true, Integer(1, Unsigned, evidence), evidence)`。
fn true_constant(evidence: &EvidenceSet) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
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
    })
}

/// C# `branch.Condition`（`SemanticStatement.ConditionalBranch` 记录的字段）。
fn branch_condition(branch: &SemanticStatement) -> Arc<SemanticExpression> {
    match &branch.kind {
        SemanticStatementKind::ConditionalBranch { condition, .. } => condition.clone(),
        other => panic!("expected ConditionalBranch terminator, got {other:?}"),
    }
}

/// C# `terminator?.GetType().Name ?? "无"`：语句变体名。
fn terminator_type_name(statement: Option<&SemanticStatement>) -> &'static str {
    match statement.map(|stmt| &stmt.kind) {
        None => "无",
        Some(SemanticStatementKind::MemoryFence { .. }) => "MemoryFence",
        Some(SemanticStatementKind::Assign { .. }) => "Assign",
        Some(SemanticStatementKind::Expression { .. }) => "Expression",
        Some(SemanticStatementKind::Return { .. }) => "Return",
        Some(SemanticStatementKind::Throw { .. }) => "Throw",
        Some(SemanticStatementKind::StoreIntrinsic { .. }) => "StoreIntrinsic",
        Some(SemanticStatementKind::Branch { .. }) => "Branch",
        Some(SemanticStatementKind::ConditionalBranch { .. }) => "ConditionalBranch",
        Some(SemanticStatementKind::IndirectBranch { .. }) => "IndirectBranch",
    }
}
