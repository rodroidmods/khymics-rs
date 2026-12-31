//! Port of `Khymics.Decompiler/Structuring/RegionStructurer.cs` (6328 lines,
//! main partial): 区域归约器，把语义 CFG 归约成结构化语句。
//!
//! 本文件是该类的主 partial；`NaturalLoopStructurer.cs` 的另一 partial
//! （自然循环归约）在兄弟文件 `natural_loop_structurer.rs` 中以第二个
//! `impl RegionStructurer` 落地。为此本文件全部字段与固有方法均为
//! `pub(crate)`，内部辅助结构（`LoopContext`）字段亦为 `pub(crate)`。
//!
//! NOTE(port): C# `RegionWorkExhaustedException` 与
//! `CancellationToken.ThrowIfCancellationRequested()` 的抛出语义在 Rust 侧
//! 用 `panic_any` 表达（工作量耗尽抛 `RegionWorkExhaustedException`，取消抛
//! `khymics_core::model::CancellationError`），由 `try_build` 按 C# 的
//! catch 位置 `catch_unwind` 接住前者；后者继续向上传播，与 C# 异常上抛一致。
//!
//! NOTE(port): `StructuredCxxPersonality`（Structuring 波次，尚未落地）以
//! 本地精确签名桩表达，见文件末 `structured_cxx_personality_contains_begin_catch`
//! 等 NOTE(port) 桩；桩体按 C# 原始语义返回恒假/恒空，落地后由 lead 接线。

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use smallvec::SmallVec;

use indexmap::{IndexMap, IndexSet};
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticExpressionKind, SemanticStatement, SemanticStatementKind,
};
use khymics_core::model::CancellationToken;

use super::block_set::BlockSet;
use super::control_flow_analysis::{ControlFlowAnalysis, NaturalLoop};
use super::control_flow_coverage_verifier::{ControlFlowEdgeIdentity, EdgeCoverageTracker};
use super::control_flow_graph::{
    ControlFlowGraph, ControlFlowNode, StructuredControlFlowEdge, StructuredEdgeKind,
};
use super::sese_region::SeseRegion;
use super::structured_ast::StructuredStatement;
use super::structured_blocks::StructuredBlocks;
use super::structured_continuation::StructuredContinuation;
use super::structured_cxx_personality::{
    structured_cxx_personality_contains_begin_catch,
    structured_cxx_personality_is_personality_residue,
};
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::SwitchStructure;

/// C# `LoopContext` 记录（`RegionStructurer.cs:6318-6327`，类末尾的 sealed
/// record）：正在归约的循环的上下文。字段名与 C# 逐字对应（snake_case）。
/// 构造走 `new(...)` 或直接字面量（字段 `pub(crate)`）。
#[derive(Clone, Debug)]
pub struct LoopContext {
    pub(crate) nodes: IndexSet<i32>,
    pub(crate) continue_target: i32,
    pub(crate) exit: i32,
    pub(crate) continue_prelude: Arc<[StructuredStatement]>,
    pub(crate) header: i32,
    pub(crate) increment_target: Option<i32>,
    pub(crate) increment_prelude: Arc<[StructuredStatement]>,
    pub(crate) continue_trampolines: Option<IndexSet<i32>>,
    pub(crate) extra_exits: Option<IndexSet<i32>>,
}

impl LoopContext {
    /// C# 记录位置构造（`new LoopContext(Nodes, ContinueTarget, Exit,
    /// ContinuePrelude, Header, IncrementTarget?, IncrementPrelude,
    /// ContinueTrampolines?, ExtraExits?)`）。
    #[allow(dead_code)] // natural-loop partial 用结构字面量构造；此构造器保留为 C# 记录面镜像
    pub(crate) fn new(
        nodes: IndexSet<i32>,
        continue_target: i32,
        exit: i32,
        continue_prelude: Arc<[StructuredStatement]>,
        header: i32,
        increment_target: Option<i32>,
        increment_prelude: Arc<[StructuredStatement]>,
        continue_trampolines: Option<IndexSet<i32>>,
        extra_exits: Option<IndexSet<i32>>,
    ) -> Self {
        Self {
            nodes,
            continue_target,
            exit,
            continue_prelude,
            header,
            increment_target,
            increment_prelude,
            continue_trampolines,
            extra_exits,
        }
    }
}

/// C# `RegionWorkExhaustedException`（sealed 类，类内私有）。
#[derive(Clone, Copy, Debug)]
pub(crate) struct RegionWorkExhaustedException;

/// C# `RegionStructurer`（主 partial；自然循环部分在兄弟文件）。
pub struct RegionStructurer {
    pub(crate) graph: ControlFlowGraph,
    pub(crate) analysis: ControlFlowAnalysis,
    pub(crate) coverage: EdgeCoverageTracker,
    pub(crate) visited: BlockSet,
    pub(crate) absorbed: BlockSet,
    /// C# `ILookup<int, StructuredControlFlowEdge>`（按源分组的切边）。
    pub(crate) cuts_by_source: IndexMap<i32, Vec<StructuredControlFlowEdge>>,
    pub(crate) cut_targets: BlockSet,
    /// 有 goto 跳过来、发块时要带标签的块。不同于切点：走进去照常归约，不会被写成 goto。
    pub(crate) jump_labels: BlockSet,
    pub(crate) failures: Vec<String>,
    pub(crate) guard_failures: Vec<String>,
    /// 没有块走到入口那步时的兜底说明，仅在没有真正的受阻原因时才拿来用。
    pub(crate) guard_not_entry: Option<String>,
    /// 正在归约的 try 体已经表达掉的异常边，体内查覆盖时与已覆盖同等看待。
    pub(crate) guards_in_flight: HashSet<ControlFlowEdgeIdentity>,
    /// 正在归约的源码 try 的处理器。体内再碰同一 handler 不是未决 guard。
    pub(crate) in_flight_handlers: BlockSet,
    /// 正在归约的 try 体由外到内的处理器：抄进体里的收尾只能有归最内层那个 catch 管的调用。
    pub(crate) handler_stack: Vec<i32>,
    /// 多前驱的出口 / 收尾段最多抄多少条可见语句进各臂；空为不限。超出的段当成普通汇合块，只发一次。
    pub(crate) exit_copy_budget: Option<i32>,
    /// 单方法时间预算。区域归约带回溯，病态的嵌套循环一次就能跑几分钟（juice TipsManager 的协程 MoveNext）。
    pub(crate) cancellation: CancellationToken,
    pub(crate) work_limit: Option<i64>,
    pub(crate) work: i64,
    pub(crate) effort: i64,
    /// 正在归约的语句序列嵌了几层。`stop` 为空不等于在方法顶层：无出口子句、终结臂也以空 stop 归约，
    /// 而它们后面还跟着续流——走到共享的光秃 return 时那里不能「直落」，得照抄一句 return。
    pub(crate) sequence_depth: i32,
    pub(crate) exception_targets: Option<HashSet<i32>>,
    pub(crate) landing_pads: Option<HashSet<i32>>,
    pub(crate) handler_blocks: Option<HashSet<i32>>,
    pub(crate) weak_join_covers: bool,
    pub(crate) guarded_entries: Option<IndexMap<i32, i32>>,
    pub(crate) cleanup_handlers: HashMap<i32, bool>,
    pub(crate) folded_handlers: HashMap<i32, i32>,
    /// C# `Dictionary<LoopContext, int>` 按引用相等计数。Rust 侧以
    /// `LoopContext` 的地址（`as *const LoopContext as usize`）为键，等价于
    /// C# 的 `ReferenceEqualityComparer`，前提是同一上下文对象被穿线传递
    /// （调用方不得中途克隆出新对象再查）。
    pub(crate) switch_arm_loops: HashMap<usize, i32>,
    /// `can_reach` / `reach_arm` 的复用访问标记（按 `graph.nodes()` 的稠密下标）。
    pub(crate) reach_seen: Vec<u32>,
    pub(crate) reach_generation: u32,
}

pub(crate) fn trace_structure() -> bool {
    crate::cached_env!("IL2CPP_TRACE_STRUCTURE") == Some("1")
}

pub(crate) fn trace_region_work() -> bool {
    crate::cached_env!("IL2CPP_TRACE_REGIONWORK") == Some("1")
}

/// C# `RegionStructurer<TraceRegionWork>` 的模块级等价（环境变量直读）。
pub(crate) fn multi_exit_loop() -> bool {
    crate::cached_env!("IL2CPP_MULTIEXIT_LOOP") != Some("0")
}

impl RegionStructurer {
    /// C# `HasUnresolvedGuard`。
    pub fn has_unresolved_guard(&self) -> bool {
        !self.guard_failures.is_empty()
    }

    /// C# `FailureReason`。
    pub fn failure_reason(&self) -> Option<String> {
        // 取前 24 条而不是 6：归约有五六条并列路径，每条失败各记一笔，6 条只够装下最先
        // 试的那两三条。后面那些恰恰是"具名形状为什么都不成立"的答案，被截掉的话读诊断
        // 的人会把"没记录"当成"没执行到"，照着错的方向查。
        let mut reasons: Vec<String> = self.failures.iter().take(24).cloned().collect();
        if let Some(guard) = self.guard_failure() {
            reasons.push(format!("try reduction blocked: {guard}"));
        }
        if reasons.is_empty() {
            None
        } else {
            Some(reasons.join("；"))
        }
    }

    /// 已记下的原因条数，配合 `rollback_failures` 撤销一次失败尝试。
    pub(crate) fn failure_mark(&self) -> usize {
        self.failures.len()
    }

    /// 回滚到某个记号：那次尝试最终成功了，途中记的原因不该留下。
    pub(crate) fn rollback_failures(&mut self, mark: usize) {
        if self.failures.len() > mark {
            self.failures.truncate(mark);
        }
    }

    pub(crate) fn note_failure(&mut self, why: &str) {
        if trace_structure() {
            eprintln!("[structure fail] {why}");
        }
        if !self.failures.iter().any(|item| item == why) {
            self.failures.push(why.to_string());
        }
    }

    pub(crate) fn note_guard_failure(&mut self, why: &str) {
        if trace_structure() {
            eprintln!("[structure guard-fail] {why}");
        }
        if !self.guard_failures.iter().any(|item| item == why) {
            self.guard_failures.push(why.to_string());
        }
    }

    pub(crate) fn guard_failure(&self) -> Option<String> {
        if self.guard_failures.is_empty() {
            None
        } else {
            Some(self.guard_failures.join("；"))
        }
    }

    pub fn new(
        graph: ControlFlowGraph,
        analysis: ControlFlowAnalysis,
        coverage: EdgeCoverageTracker,
        exit_copy_budget: Option<i32>,
        cancellation: CancellationToken,
        work_limit: Option<i64>,
    ) -> Self {
        let mut cuts_by_source: IndexMap<i32, Vec<StructuredControlFlowEdge>> = IndexMap::new();
        let mut cut_targets: BlockSet = BlockSet::new();
        for edge in graph.cut_edges() {
            cuts_by_source
                .entry(edge.source)
                .or_default()
                .push(edge.clone());
            cut_targets.insert(edge.target);
        }
        Self {
            graph,
            analysis,
            coverage,
            visited: BlockSet::new(),
            absorbed: BlockSet::new(),
            cuts_by_source,
            cut_targets,
            jump_labels: BlockSet::new(),
            failures: Vec::new(),
            guard_failures: Vec::new(),
            guard_not_entry: None,
            guards_in_flight: HashSet::new(),
            in_flight_handlers: BlockSet::new(),
            handler_stack: Vec::new(),
            exit_copy_budget,
            cancellation,
            work_limit,
            work: 0,
            effort: 0,
            sequence_depth: 0,
            exception_targets: None,
            landing_pads: None,
            handler_blocks: None,
            weak_join_covers: false,
            guarded_entries: None,
            cleanup_handlers: HashMap::new(),
            folded_handlers: HashMap::new(),
            switch_arm_loops: HashMap::new(),
            reach_seen: Vec::new(),
            reach_generation: 0,
        }
    }

    pub(crate) fn within_copy_budget(&self, region: &[i32]) -> bool {
        let Some(budget) = self.exit_copy_budget else {
            return true;
        };
        let mut total: i32 = 0;
        for id in region {
            if let Some(node) = self.graph.node(*id) {
                for item in StructuredStatementFactory::payload(node).iter() {
                    if StructuredContinuation::is_invisible(item) {
                        continue;
                    }
                    let skip = matches!(
                        item,
                        StructuredStatement::Semantic { statement, .. }
                            if StructuredStatementFactory::is_renaming_copy(statement)
                                || (budget == 0
                                    && !StructuredStatementFactory::has_effect(statement))
                    );
                    if !skip {
                        total += 1;
                    }
                }
            }
        }
        total <= budget
    }

    /// 抄这块出口不会多出一份代码（只有一条前驱），或者在抄写预算之内。
    pub(crate) fn may_copy_exit(&mut self, id: i32) -> bool {
        let mut distinct_preds: SmallVec<[i32; 8]> = SmallVec::new();
        if let Some(node) = self.graph.node(id) {
            for edge in node.predecessors().iter() {
                if !distinct_preds.contains(&edge.source) {
                    distinct_preds.push(edge.source);
                    if distinct_preds.len() > 1 {
                        break;
                    }
                }
            }
        }
        if distinct_preds.len() <= 1 {
            return true;
        }
        let mut exit_id = id;
        let trampoline = self.try_return_trampoline(id, &mut exit_id);
        if trampoline {
            self.within_copy_budget(&[id, exit_id])
        } else {
            self.within_copy_budget(&[id])
        }
    }

    /// C# `TryBuild(out Block)` → `Some(Block)`。
    pub fn try_build(&mut self) -> Option<StructuredStatement> {
        let mut body = StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
        if !self.graph.is_valid() {
            self.note_failure("CFG has error diagnostics.");
            return None;
        }

        // 落地点只由抛出到达，正常可达集里没有它们；TryGuarded 要把它们收成
        // catch 体，所以区域里必须允许。消费不掉就整份退回 goto 形态。
        let universe: IndexSet<i32> = self.graph.reachable_with_exceptions().clone();
        let mut reached_stop = false;
        let entry = self.graph.entry_block();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.try_sequence(
                entry,
                None,
                &universe,
                None,
                None,
                &mut body,
                &mut reached_stop,
            )
        }));
        let success = match result {
            Ok(success) => success,
            Err(payload) => {
                if payload
                    .downcast_ref::<RegionWorkExhaustedException>()
                    .is_some()
                {
                    self.note_failure(&format!(
                        "Region reduction backtracking exceeded the work limit (work {}, {} sequence reductions, {} blocks).",
                        self.effort,
                        self.work,
                        self.graph.reachable().len()
                    ));
                    if trace_region_work() {
                        eprintln!(
                            "[region-work] {} sequence reductions / {} blocks / limit {} / work {}",
                            self.work,
                            self.graph.reachable().len(),
                            self.work_limit(),
                            self.effort
                        );
                    }
                    return None;
                }
                std::panic::resume_unwind(payload);
            }
        };
        if trace_region_work() {
            eprintln!(
                "[region-work] {} sequence reductions / {} blocks / limit {} / work {}",
                self.work,
                self.graph.reachable().len(),
                self.work_limit(),
                self.effort
            );
        }

        if !success {
            return None;
        }

        let mut consumed: HashSet<i32> = self.visited.iter().collect();
        consumed.extend(self.absorbed.iter());
        if !universe.iter().all(|id| consumed.contains(id)) {
            // 子句把 return/throw 尾块抄进 if 之后，那块不再有人走进去。
            // 它仍在 CFG 里可达，但不能因此整份退回 goto——源码里本来就是提前 return。
            let leftovers: Vec<i32> = universe
                .iter()
                .copied()
                .filter(|id| !consumed.contains(id))
                .collect();
            for leftover in leftovers {
                if self.can_absorb_copied_exit(leftover) {
                    self.absorbed.insert(leftover);
                }
            }
            consumed = self.visited.iter().collect();
            consumed.extend(self.absorbed.iter());
        }

        if !universe.iter().all(|id| consumed.contains(id)) {
            // 未消费块是最直接的因，摆在已经记下的那些原因前面。
            let mut missing: Vec<i32> = universe
                .iter()
                .copied()
                .filter(|id| !consumed.contains(id))
                .collect();
            missing.sort_unstable();
            let why = self
                .guard_failure()
                .or_else(|| self.guard_not_entry.clone());
            let suffix = match &why {
                Some(why) => format!("(try reduction blocked: {why})"),
                None => String::new(),
            };
            let names: Vec<String> = missing.iter().map(|id| format!("B{id}")).collect();
            self.failures.insert(
                0,
                format!("Reachable blocks remain unconsumed after reduction: {}{}.", names.join(", "), suffix),
            );
            return None;
        }

        Some(self.ensure_trailing_return(body))
    }

    /// 共享 return 被抄进各条臂之后原块记成已消费；主路径若正好落在那个块上，方法体
    /// 就少了一条 `return`——发射出的 C# 是 CS0161「并非所有代码路径都返回值」。
    /// 把那条 return 补回体末。
    ///
    /// 只补带值的 return：`void` 方法直落到末尾本来就合法，补一条空 return 只是噪音。
    pub(crate) fn ensure_trailing_return(&self, body: StructuredStatement) -> StructuredStatement {
        if !Self::falls_through(&body) {
            return body;
        }
        let candidates: Vec<i32> = self
            .graph
            .reachable()
            .iter()
            .copied()
            .filter(|id| {
                self.absorbed.contains(id)
                    && matches!(
                        StructuredStatementFactory::terminator(&self.graph.nodes()[id].block)
                            .map(|term| &term.kind),
                        Some(SemanticStatementKind::Return { value: Some(_) })
                    )
            })
            .collect();
        if candidates.len() != 1 {
            return body;
        }
        let StructuredStatement::Block { statements, .. } = &body else {
            return body;
        };
        let mut items: Vec<StructuredStatement> = statements.iter().cloned().collect();
        items.extend(
            StructuredStatementFactory::payload(&self.graph.nodes()[&candidates[0]])
                .iter()
                .cloned(),
        );
        StructuredStatementFactory::block(items)
    }

    /// 这段语句是否可能直落到末尾。以 return/throw/goto/continue/break 收尾、或以体内没有 break 的
    /// `while (true)` 收尾时都不会。
    pub(crate) fn falls_through(statement: &StructuredStatement) -> bool {
        match statement {
            StructuredStatement::Semantic { statement, .. } => !matches!(
                statement.kind,
                SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. }
            ),
            StructuredStatement::Goto { .. } => false,
            StructuredStatement::Continue { .. } | StructuredStatement::Break { .. } => false,
            StructuredStatement::Block { statements, .. } => {
                statements.is_empty() || Self::falls_through(&statements[statements.len() - 1])
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => match otherwise {
                Some(otherwise) => Self::falls_through(then) || Self::falls_through(otherwise),
                None => true,
            },
            StructuredStatement::While {
                condition, body, ..
            } => {
                !matches!(
                    &condition.kind,
                    SemanticExpressionKind::Constant {
                        value: ConstValue::Bool(true),
                        ..
                    }
                ) || Self::contains_break(body)
            }
            _ => true,
        }
    }

    pub(crate) fn contains_break(statement: &StructuredStatement) -> bool {
        match statement {
            StructuredStatement::Break { .. } => true,
            StructuredStatement::Block { statements, .. } => {
                statements.iter().any(|item| Self::contains_break(item))
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::contains_break(then)
                    || otherwise
                        .as_ref()
                        .is_some_and(|otherwise| Self::contains_break(otherwise))
            }
            StructuredStatement::Using { body, .. } => Self::contains_break(body),
            StructuredStatement::Try { .. } => StructuredBlocks::children(statement)
                .iter()
                .any(|child| Self::contains_break(child)),
            // 内层循环与内层 switch 自己的 break 跳不出外层。
            _ => false,
        }
    }

    /// 区域归约里各处遇到对不上的形状会退回去换一种切法（候选汇合点、无出口子句、按两臂切开……），每层又按区域走一遍查询（BFS 距离、可达、出口），
    /// 嵌套一深代价就按层相乘：juice-fresh-match3 TipsManager.CheckPossibleCombines 一次尝试最多花了 1764 万（正常方法每次最多几万），
    /// 整个方法被 5 分钟时间预算取消、只剩 NotImplementedException。单次尝试按工作量（`Effort`）封顶，到顶就判这次归约失败；
    /// 外层的切边搜索同样按实际工作量计费。按工作量不按墙钟，同一份输入在忙闲不同的机器上得到同一份输出。
    pub(crate) fn work_limit(&self) -> i64 {
        self.work_limit.unwrap_or_else(|| {
            let count = self.graph.reachable().len() as i64;
            std::cmp::max(4_000_000, count * count * 64)
        })
    }

    /// 这次归约实际花的工作量：序列归约的次数，加上各处按区域走一遍的查询（BFS 距离、可达、区域出口、两臂覆盖）访问的结点数。
    /// 外层的切边搜索按它计费（`ControlFlowStructurer` 的 ReductionSearch）：每次尝试的代价随图的形状差很多，按块数估会低估。
    pub fn effort(&self) -> i64 {
        self.effort
    }

    pub(crate) fn try_sequence(
        &mut self,
        start: i32,
        stop: Option<i32>,
        allowed: &IndexSet<i32>,
        loop_ctx: Option<&LoopContext>,
        suppressed_loop: Option<i32>,
        body: &mut StructuredStatement,
        reached_stop: &mut bool,
    ) -> bool {
        // NOTE(port): C# 此处还调用 `RuntimeHelpers.EnsureSufficientExecutionStack()`
        // 防深递归栈溢出；Rust 无等价设施，深度由工作量上限的 panic 兜底。
        if let Err(err) = self.cancellation.throw_if_cancellation_requested() {
            std::panic::panic_any(err);
        }
        self.work += 1;
        self.effort += 1;
        if self.effort > self.work_limit() {
            std::panic::panic_any(RegionWorkExhaustedException);
        }
        self.sequence_depth += 1;
        let result = self.try_sequence_core(
            start,
            stop,
            allowed,
            loop_ctx,
            suppressed_loop,
            body,
            reached_stop,
        );
        self.sequence_depth -= 1;
        result
    }

    pub(crate) fn try_sequence_core(
        &mut self,
        start: i32,
        stop: Option<i32>,
        allowed: &IndexSet<i32>,
        loop_ctx: Option<&LoopContext>,
        suppressed_loop: Option<i32>,
        body: &mut StructuredStatement,
        reached_stop: &mut bool,
    ) -> bool {
        let mut statements: Vec<StructuredStatement> = Vec::new();
        let mut current: Option<i32> = Some(start);
        *reached_stop = false;
        while let Some(id) = current {
            if Some(id) == stop {
                Self::ensure_continue_prelude(stop, loop_ctx, &mut statements);
                *reached_stop = true;
                break;
            }

            // 外层两出口预先标成切点的共享中途块：臂内只许 goto，标签由外层发。
            // 顶层 stop 为空，会走进去发标签和体。
            if stop.is_some()
                && id != start
                && self.cut_targets.contains(&id)
                && !self.visited.contains(&id)
            {
                statements.push(StructuredStatement::Goto {
                    target_label: Arc::from(format!("B{id}")),
                    evidence: StructuredStatementFactory::node_evidence(&self.graph.nodes()[&id]),
                });
                *reached_stop = false;
                break;
            }

            if self.absorbed.contains(&id) {
                // 共享「做事 + return」尾巴已经抄进各 case 臂。再走进去只会把
                // 已经归约好的 if 打回 goto。
                //
                // 但这条路径同样得执行那段尾巴：当成「到了 stop」会让本该退出的路径接着跑汇合之后的代码
                // （`if (!busted) { … } else { 旋转; return; }` 的 else 臂变成空臂）。顶层的光秃 void return
                // 直落方法末尾等价，照旧收尾；其余照抄一份出口，抄不了判失败。
                if stop.is_none() && self.sequence_depth == 1 && self.is_bare_void_return(id) {
                    *reached_stop = true;
                    break;
                }

                if self.try_emit_shared_exit(id, &mut statements)
                    || self.try_emit_exit(id, &mut statements)
                    || self.try_emit_exit_region(id, loop_ctx, &mut statements)
                {
                    current = None;
                    continue;
                }

                self.note_failure(&format!(
                    "B{id} exit tail was copied into another arm; this path reaches it again but it cannot be copied."
                ));
                *body = StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
                return false;
            }

            if self.visited.contains(&id) {
                // catch 分派器两臂常汇到同一块 return：clang 给嵌套 invoke 的落地点
                // 再跳进另一臂的收尾。那块只经异常边到达，第一臂已经发出过 return，
                // 第二臂再走进去不是「抢块」，是同一条 catch 尾巴。
                if !self.graph.reachable().contains(&id)
                    && (self.is_terminal_exit(id) || self.is_shared_return_clause(id))
                {
                    *reached_stop = true;
                    break;
                }

                // Itanium LSDA 的类型选择子两臂还会共享一段多块 cleanup
                // （Dispose + resume unwind）。单块 return 不够；落地点走进
                // 已经发出的那一段时，把尾巴再抄一份，不能当成抢块。
                if (self.is_shared_exception_cleanup(id)
                    || self.is_finally_shared_cleanup(start, id))
                    && (self.try_emit_shared_exit(id, &mut statements)
                        || self.try_emit_exit(id, &mut statements)
                        || self.try_emit_exit_region(id, loop_ctx, &mut statements))
                {
                    current = None;
                    continue;
                }

                if stop.is_none() && loop_ctx.is_some() && {
                    let lp = loop_ctx.expect("checked");
                    start == lp.header
                        && suppressed_loop == Some(lp.header)
                        && id == lp.header
                        && lp.continue_target == lp.header
                        && lp.continue_prelude.is_empty()
                } {
                    // `while (true)` 体本身那一段（从头起）的续流走回环头（多半是内层循环的出口就是外层环头）：
                    // 体末直落回头就是这条回边，不是抢块，照旧收尾。
                    *reached_stop = true;
                    current = None;
                    continue;
                }

                if stop.is_none() {
                    // 顶层续流走进已经发出的共享尾巴（查找循环 miss 和
                    // 某条 switch 臂的中途汇合）。再走一遍是抢块；写成 goto
                    // 需要标签已在外层。
                    //
                    // 不能「当作这段已经结束」：那块是在别的臂里发出的，这条路径还没执行它。
                    // `if (a) { …; if (c) goto J; … } J: …` 里 J 被内层臂吃掉之后，外层 if 的另一臂
                    // 直接落到方法末尾，J 那段代码在这条路上凭空消失。以 return/throw 收尾的短尾巴
                    // 照抄一份（抄出口语义等价）；抄不了就判失败，交给切边或显式控制流。
                    if self.cut_targets.contains(&id) {
                        statements.push(StructuredStatement::Goto {
                            target_label: Arc::from(format!("B{id}")),
                            evidence: StructuredStatementFactory::node_evidence(
                                &self.graph.nodes()[&id],
                            ),
                        });
                    } else if !self.try_emit_shared_exit(id, &mut statements)
                        && !self.try_emit_exit(id, &mut statements)
                        && !self.try_emit_exit_region(id, loop_ctx, &mut statements)
                        && !(loop_ctx.is_some()
                            && self.try_emit_thin_loop_transfer(
                                id,
                                loop_ctx.expect("checked"),
                                &mut statements,
                            ))
                    {
                        self.note_failure(&format!(
                            "B{id} was already emitted in another region and continuation reaches it again (stop=<exit>)."
                        ));
                        *body =
                            StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
                        return false;
                    }

                    *reached_stop = true;
                    current = None;
                    continue;
                }

                // 已经发出过的薄跳板（几句局部赋值、直跳到本段 stop）：几条臂共用的 `x = 0; break;` 尾巴。
                // 再抄一份赋值、当作走到 stop——和尾巴复制拆薄汇合是同一回事，只是在这里按需做。
                if let Some(thin_stop) = stop
                    && self.try_emit_thin_trampoline(id, thin_stop, &mut statements)
                {
                    Self::ensure_continue_prelude(stop, loop_ctx, &mut statements);
                    *reached_stop = true;
                    break;
                }

                if let Some(clause_stop) = stop
                    && loop_ctx.is_some()
                {
                    let mut clause_reaches_stop = false;
                    if self.try_emit_thin_loop_clause(
                        id,
                        clause_stop,
                        loop_ctx.expect("checked"),
                        &mut statements,
                        &mut clause_reaches_stop,
                    ) {
                        if clause_reaches_stop {
                            Self::ensure_continue_prelude(stop, loop_ctx, &mut statements);
                            *reached_stop = true;
                            break;
                        }
                        current = None;
                        continue;
                    }
                }

                // 上一个复合结构（内层循环、try、switch、if 的汇合）的续流落在外层循环的 continue 落点上：和一条直线边跳过去是一回事，
                // 写成 continue。例：foreach 里字符串 switch 的某个 case 体是一段 for 循环，跑完回到 MoveNext——这条臂的汇合点
                // 取的是 default 块时，循环的续流（环头）不是本段的 stop，以前到这里就判「被别的区域消费」，整棵判定树归约不了，
                // 整个方法退回显式控制流（g3 firstpass ES3Type_Mesh.ReadUnityObject：四百多行标志位）。
                if loop_ctx.is_some()
                    && self.try_loop_follow_transfer(
                        id,
                        loop_ctx.expect("checked"),
                        &mut statements,
                    )
                {
                    current = None;
                    continue;
                }

                let stop_text = match stop {
                    Some(stop_id) => format!("B{stop_id}"),
                    None => "<exit>".to_string(),
                };
                self.note_failure(&format!(
                    "B{id} was already consumed by another region (stop={stop_text}, allowed={}).",
                    allowed.len()
                ));
                *body = StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
                return false;
            }

            if !allowed.contains(&id) {
                // 上一个结构（try 之后 / if 的汇合）的续流落在区域外的收尾段上：区域故意不圈共享的 return / throw 尾巴，
                // 走到它就是这段的出口，照抄一份出口——与直线边走出区域同规。正在归约的 try 体里不抄：
                // 那段收尾本不受这个 try 保护，抄进来它抛的异常就会落进 catch。只有一句返回局部 / 常数的不会抛，照抄。
                // 迭代器的 `yield break` 同样是一句不会抛的返回（折回 yield 之后的 return false）。
                let bare_return_only = {
                    let node = &self.graph.nodes()[&id];
                    node.block.statements.len() == 1
                        && matches!(
                            &node.block.statements[0].kind,
                            SemanticStatementKind::Return { value } if matches!(
                                value.as_deref().map(|expr| &expr.kind),
                                None | Some(
                                    SemanticExpressionKind::Local { .. }
                                        | SemanticExpressionKind::Parameter { .. }
                                        | SemanticExpressionKind::Constant { .. }
                                )
                            ) || matches!(
                                value.as_deref().map(|expr| &expr.kind),
                                Some(SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. })
                                    if name.as_ref() == "yield.break" && arguments.is_empty()
                            )
                        )
                };
                if (self.in_flight_handlers.is_empty() || bare_return_only)
                    && (self.try_emit_shared_exit(id, &mut statements)
                        || self.try_emit_exit(id, &mut statements)
                        || self.try_emit_exit_region(id, loop_ctx, &mut statements))
                {
                    current = None;
                    continue;
                }

                let stop_text = match stop {
                    Some(stop_id) => format!("B{stop_id}"),
                    None => "<exit>".to_string(),
                };
                self.note_failure(&format!(
                    "B{id} is outside the current region (stop={stop_text}, allowed={}).",
                    allowed.len()
                ));
                *body = StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
                return false;
            }

            // 循环头同时也是 try 入口：源码 `try { while (…) {…} } catch`，或头块自己
            // 就是受保护调用（il2cpp 的 MoveNext / Dispose 常编成这样）。先收 try，
            // 体内再归约 while；先收循环会把入口消费掉，handler 永远拼不进去。
            // foreach 的 try 在体里、入口不是头，走下面原来的循环优先，不受影响。
            // 循环头也可能是 goto 的落点（切点 / 越过 goto 区域的跳转）：标签发在循环语句之前，跳过去就是从头进循环。
            let header_label = id != suppressed_loop.unwrap_or(i32::MIN)
                && self.analysis.loops().contains_key(&id)
                && (self.cut_targets.contains(&id) || self.jump_labels.contains(&id));
            let before_guard = statements.len();
            let is_loop_head =
                suppressed_loop != Some(id) && self.analysis.loops().contains_key(&id);
            let guarded_contains = self.guarded_entries_contains(id);
            if suppressed_loop != Some(id)
                && guarded_contains
                && self.analysis.loops().contains_key(&id)
            {
                let mut after_outer_guard: Option<i32> = None;
                if self.try_guarded_before_loop(
                    id,
                    allowed,
                    loop_ctx,
                    &mut statements,
                    &mut after_outer_guard,
                ) {
                    if header_label {
                        statements.insert(
                            before_guard,
                            StructuredStatement::Label {
                                name: Arc::from(format!("B{id}")),
                                evidence: StructuredStatementFactory::node_evidence(
                                    &self.graph.nodes()[&id],
                                ),
                            },
                        );
                    }
                    current = after_outer_guard;
                    continue;
                }
            }

            if suppressed_loop != Some(id)
                && self.analysis.loops().contains_key(&id)
                && self.analysis.loops()[&id]
                    .nodes
                    .iter()
                    .all(|node_id| allowed.contains(node_id))
            {
                let natural_loop = self.analysis.loops()[&id].clone();
                if header_label {
                    statements.push(StructuredStatement::Label {
                        name: Arc::from(format!("B{id}")),
                        evidence: StructuredStatementFactory::node_evidence(
                            &self.graph.nodes()[&id],
                        ),
                    });
                }

                let mut loop_statement =
                    StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
                let mut next_current: Option<i32> = None;
                if !self.try_build_loop(
                    &natural_loop,
                    allowed,
                    loop_ctx,
                    &mut loop_statement,
                    &mut next_current,
                ) {
                    self.note_failure(&format!("B{id} natural loop cannot be reduced as while/do-while."));
                    *body = StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
                    return false;
                }

                statements.push(loop_statement);
                current = next_current;
                continue;
            }

            if trace_structure() && self.analysis.loops().contains_key(&id) {
                // 诊断：环头走到这里却**没进**循环归约时，把三件事一次打全——
                // 是不是被 suppressedLoop 抑制、allowed 集合多大、环节点是否超出区域。
                let traced = &self.analysis.loops()[&id];
                let mut nodes_sorted: Vec<i32> = traced.nodes.iter().copied().collect();
                nodes_sorted.sort_unstable();
                let mut allowed_sorted: Vec<i32> = allowed.iter().copied().collect();
                allowed_sorted.sort_unstable();
                eprintln!(
                    "[structure loop-skip] header=B{id} suppressed={} nodes=[{}] subset={} allowed={}",
                    id == suppressed_loop.unwrap_or(i32::MIN),
                    nodes_sorted
                        .iter()
                        .map(|node| node.to_string())
                        .collect::<Vec<_>>()
                        .join(","),
                    traced.nodes.iter().all(|node| allowed.contains(node)),
                    allowed_sorted
                        .iter()
                        .map(|item| format!("B{item}"))
                        .collect::<Vec<_>>()
                        .join(",")
                );
            }

            if suppressed_loop != Some(id)
                && self.analysis.loops().contains_key(&id)
                && !self.analysis.loops()[&id]
                    .nodes
                    .iter()
                    .all(|node| allowed.contains(node))
            {
                // 循环节点超出当前区域：嵌套循环的父区域没把它整个圈进来。这本身是明确的
                // 形状问题，记下来，免得在外层被误判成普通的「不是单后继」。
                self.note_failure(&format!(
                    "B{id} natural-loop node is outside the current region (allowed={}); cannot reduce as a whole.",
                    allowed.len()
                ));
            }
            let _ = is_loop_head;

            let node_id = id;
            self.visited.insert(node_id);
            if self.cut_targets.contains(&node_id) || self.jump_labels.contains(&node_id) {
                statements.push(StructuredStatement::Label {
                    name: Arc::from(format!("B{node_id}")),
                    evidence: StructuredStatementFactory::node_evidence(
                        &self.graph.nodes()[&node_id],
                    ),
                });
            }

            let payload_start = statements.len();
            let payload = StructuredStatementFactory::payload(&self.graph.nodes()[&node_id]);
            statements.extend(payload.iter().cloned());

            // 受 LSDA 保护的块：本块载荷收进 try，落地点归约成 catch 体。
            // 收不成就原样往下走，让正常控制流规则处理。
            let mut after_guard: Option<i32> = None;
            // 取节点克隆以便后续借用（C# 的 node 为引用）。
            let node_clone = self.graph.nodes()[&node_id].clone();
            if self.try_guarded(
                &node_clone,
                payload_start,
                allowed,
                loop_ctx,
                &mut statements,
                &mut after_guard,
            ) {
                current = after_guard;
                continue;
            }

            if let Some(jump_table) = node_clone.switch.clone() {
                let mut switch_next: Option<i32> = None;
                if !self.try_switch(
                    &node_clone,
                    &jump_table,
                    stop,
                    allowed,
                    loop_ctx,
                    &mut statements,
                    &mut switch_next,
                    None,
                ) {
                    self.note_failure(&format!("B{node_id} switch cannot be reduced at the join point."));
                    *body = StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
                    return false;
                }
                current = switch_next;
                continue;
            }

            let cuts: Vec<StructuredControlFlowEdge> = self
                .cuts_by_source
                .get(&node_id)
                .cloned()
                .unwrap_or_default();
            if !cuts.is_empty() {
                let mut cut_next: Option<i32> = None;
                if !self.try_emit_cut_transfer(&node_clone, &cuts, &mut statements, &mut cut_next) {
                    self.note_failure(&format!("B{node_id} explicit goto transfer cannot be expressed."));
                    *body = StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
                    return false;
                }
                current = cut_next;
                continue;
            }

            let normal: Vec<StructuredControlFlowEdge> = node_clone.normal_successors().to_vec();
            if normal.is_empty() {
                current = None;
                continue;
            }

            if normal.len() == 1 && normal[0].kind == StructuredEdgeKind::Direct {
                let direct = normal[0].clone();
                self.coverage.cover(&direct);
                // 落到本段 stop 就是自然收尾。do-while 的 stop 正是条件块（也是
                // ContinueTarget），这里若先发 continue，体末会多一条无意义的
                // `continue;`。但条件块上的载荷（i++、重读 Count）仍要写进体末，
                // 否则后判断用的是循环开始时的旧值。
                if Some(direct.target) == stop {
                    Self::append_continue_prelude(stop, loop_ctx, &mut statements);
                    current = stop;
                } else if self.try_loop_transfer(&direct, loop_ctx, &mut statements) {
                    current = None;
                } else if !allowed.contains(&direct.target)
                    || self.is_shared_terminating_tail(direct.target)
                    || self.is_shared_return_clause(direct.target)
                {
                    // 子句区域故意不把共享 return/throw 尾块圈进来：那是
                    // `if (!cond) return;` 的出口，不是这个区域的成员。
                    // 枚举 switch 降成 if 链时，StartCoroutine+赋值+return 这类尾巴
                    // 仍在 allowed 里，但有 3+ 条 case 臂汇入；走进去会把 B19 消费两次。
                    if self.try_emit_shared_exit(direct.target, &mut statements)
                        || self.try_emit_exit(direct.target, &mut statements)
                        || self.try_emit_exit_region(direct.target, loop_ctx, &mut statements)
                    {
                        current = None;
                    } else if !allowed.contains(&direct.target) {
                        self.note_failure(&format!(
                            "B{node_id} direct edge to B{} leaves the current region and is not break/continue/return.",
                            direct.target
                        ));
                        *body =
                            StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
                        return false;
                    } else {
                        current = Some(direct.target);
                    }
                } else {
                    current = Some(direct.target);
                }

                continue;
            }

            let true_edges: Vec<&StructuredControlFlowEdge> = normal
                .iter()
                .filter(|edge| edge.kind == StructuredEdgeKind::True)
                .collect();
            let false_edges: Vec<&StructuredControlFlowEdge> = normal
                .iter()
                .filter(|edge| edge.kind == StructuredEdgeKind::False)
                .collect();
            let true_edge_opt: Option<StructuredControlFlowEdge> = if true_edges.len() == 1 {
                Some(true_edges[0].clone())
            } else {
                None
            };
            let false_edge_opt: Option<StructuredControlFlowEdge> = if false_edges.len() == 1 {
                Some(false_edges[0].clone())
            } else {
                None
            };
            let terminator = StructuredStatementFactory::terminator(&node_clone.block).cloned();
            let branch_owned: Option<SemanticStatement> = terminator
                .as_ref()
                .filter(|term| matches!(term.kind, SemanticStatementKind::ConditionalBranch { .. }))
                .cloned();
            if true_edge_opt.is_none() || false_edge_opt.is_none() || branch_owned.is_none() {
                let successors_text: Vec<String> = normal
                    .iter()
                    .map(|edge| format!("{:?}→B{}", edge.kind, edge.target))
                    .collect();
                let terminator_name = match &terminator {
                    Some(term) => match &term.kind {
                        SemanticStatementKind::Branch { .. } => "Branch",
                        SemanticStatementKind::ConditionalBranch { .. } => "ConditionalBranch",
                        SemanticStatementKind::IndirectBranch { .. } => "IndirectBranch",
                        SemanticStatementKind::Return { .. } => "Return",
                        SemanticStatementKind::Throw { .. } => "Throw",
                        _ => "SemanticStatement",
                    },
                    None => "无",
                };
                self.note_failure(&format!(
                    "B{node_id} is not a recognized single-successor or two-way conditional block ({} successors: [{}], terminator {}).",
                    normal.len(),
                    successors_text.join(", "),
                    terminator_name
                ));
                *body = StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
                return false;
            }
            let true_edge = true_edge_opt.expect("checked above");
            let false_edge = false_edge_opt.expect("checked above");
            let branch = branch_owned.expect("checked above");

            let mut next_current: Option<i32> = None;
            let mut handled = false;
            if self.try_loop_conditional(
                &branch,
                &true_edge,
                &false_edge,
                loop_ctx,
                allowed,
                stop,
                &mut statements,
                &mut next_current,
                &mut handled,
            ) {
                if handled {
                    if let Some(lp) = loop_ctx {
                        self.absorb_continue_hop(true_edge.target, lp);
                        self.absorb_continue_hop(false_edge.target, lp);
                    }
                    // `if (c) break;` 的另一臂直接落到 do-while 的条件块：那条边和
                    // 直线边一样是真的走进 latch，条件块上的载荷（attempts++）要写进体末。
                    if next_current == stop {
                        Self::append_continue_prelude(stop, loop_ctx, &mut statements);
                    }
                    current = next_current;
                    continue;
                }
            } else {
                self.note_failure(&format!(
                    "B{node_id} conditional edge cannot be interpreted as break/continue of the current loop."
                ));
                *body = StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
                return false;
            }

            let mut guarded_next: Option<i32> = None;
            if self.try_guarded_switch(
                &node_clone,
                &true_edge,
                &false_edge,
                stop,
                allowed,
                loop_ctx,
                &mut statements,
                &mut guarded_next,
            ) {
                current = guarded_next;
                continue;
            }

            let mut cond_next: Option<i32> = None;
            if !self.try_conditional(
                &branch,
                &true_edge,
                &false_edge,
                stop,
                allowed,
                loop_ctx,
                &mut statements,
                &mut cond_next,
            ) {
                self.note_failure(&format!("B{node_id} branches cannot be reduced at the post-dominator join."));
                *body = StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
                return false;
            }
            current = cond_next;
        }

        *body = StructuredStatementFactory::block(statements);
        true
    }

    /// 跳转表前的上界守卫 `if (idx > N) goto default; else goto br块`：守卫和 `br` 是同一个
    /// switch，源码里只有一条 `switch`。分开归约时结构化图上 `br` 块有一条 SwitchDefault 边
    /// 指向 default 块，守卫这颗 if 的弱汇合点就算成了 default 块本身（从 `br` 一步可达），
    /// switch 于是以 default 块为 stop——可各条 case 臂去的是 switch 之后的真汇合，一条都到不了，
    /// 全部退成 goto。这里把守卫吃掉，直接按 switch 归约：default 边就是守卫越界那一侧，
    /// 汇合点由守卫块支配。`br` 块自己不能带载荷（那些语句只在走表时执行），
    /// 也只能有守卫这一个前驱。
    pub(crate) fn try_guarded_switch(
        &mut self,
        guard: &ControlFlowNode,
        true_edge: &StructuredControlFlowEdge,
        false_edge: &StructuredControlFlowEdge,
        stop: Option<i32>,
        allowed: &IndexSet<i32>,
        loop_ctx: Option<&LoopContext>,
        statements: &mut Vec<StructuredStatement>,
        next: &mut Option<i32>,
    ) -> bool {
        *next = None;
        let pairs = [(false_edge, true_edge), (true_edge, false_edge)];
        for (dispatch_edge, default_edge) in pairs {
            let Some(dispatch) = self.graph.node(dispatch_edge.target).cloned() else {
                continue;
            };
            let Some(table) = dispatch.switch.clone() else {
                continue;
            };
            if table.default_block != default_edge.target
                || dispatch.block.id == guard.block.id
                || self.visited.contains(&dispatch.block.id)
                || !allowed.contains(&dispatch.block.id)
                || self.cut_targets.contains(&dispatch.block.id)
                || self
                    .cuts_by_source
                    .get(&dispatch.block.id)
                    .is_some_and(|cuts| !cuts.is_empty())
                || self.analysis.loops().contains_key(&dispatch.block.id)
                || self.guarded_entries_contains(dispatch.block.id)
                || dispatch
                    .predecessors()
                    .iter()
                    .filter(|edge| edge.kind != StructuredEdgeKind::Exception)
                    .count()
                    != 1
                || !StructuredStatementFactory::payload(&dispatch).is_empty()
            {
                continue;
            }

            let before = self.snapshot_state();
            let mark = self.failure_mark();
            self.visited.insert(dispatch.block.id);
            let mut inner: Vec<StructuredStatement> = Vec::new();
            if self.try_switch(
                &dispatch,
                &table,
                stop,
                allowed,
                loop_ctx,
                &mut inner,
                next,
                Some(guard.block.id),
            ) {
                self.coverage.cover(true_edge);
                self.coverage.cover(false_edge);
                statements.extend(inner);
                self.rollback_failures(mark);
                return true;
            }

            self.restore_state(before);
            *next = None;
        }
        false
    }

    /// 把被摘掉的边发成显式 goto。摘边只影响形状匹配，控制流本身必须原样保留。
    pub(crate) fn try_emit_cut_transfer(
        &mut self,
        node: &ControlFlowNode,
        cuts: &[StructuredControlFlowEdge],
        statements: &mut Vec<StructuredStatement>,
        next: &mut Option<i32>,
    ) -> bool {
        *next = None;
        if node.switch.is_some() {
            return false;
        }
        let terminator = StructuredStatementFactory::terminator(&node.block).cloned();
        if matches!(
            terminator.as_ref().map(|term| &term.kind),
            Some(SemanticStatementKind::Branch { .. })
        ) && cuts.len() == 1
        {
            let jump = self.jump(&cuts[0]);
            statements.push(jump);
            return true;
        }

        let Some(branch) = terminator
            .as_ref()
            .filter(|term| matches!(term.kind, SemanticStatementKind::ConditionalBranch { .. }))
            .cloned()
        else {
            return false;
        };
        let (condition, branch_evidence) = match &branch.kind {
            SemanticStatementKind::ConditionalBranch { condition, .. } => {
                (condition.clone(), branch.evidence.clone())
            }
            _ => unreachable!("checked above"),
        };

        let cut_true = cuts
            .iter()
            .find(|edge| edge.kind == StructuredEdgeKind::True)
            .cloned();
        let cut_false = cuts
            .iter()
            .find(|edge| edge.kind == StructuredEdgeKind::False)
            .cloned();
        if cut_true.is_some() && cut_false.is_some() {
            let jump_true = self.jump(cut_true.as_ref().expect("checked"));
            let jump_false = self.jump(cut_false.as_ref().expect("checked"));
            statements.push(StructuredStatement::If {
                condition,
                then: Box::new(StructuredStatementFactory::block([jump_true])),
                otherwise: Some(Box::new(StructuredStatementFactory::block([jump_false]))),
                evidence: branch_evidence,
            });
            return true;
        }

        let remaining: Vec<StructuredControlFlowEdge> = node
            .normal_successors()
            .iter()
            .filter(|edge| {
                cuts.iter()
                    .all(|cut| cut.target != edge.target || cut.kind != edge.kind)
            })
            .cloned()
            .collect();
        if remaining.len() != 1 {
            return false;
        }
        let remaining = remaining[0].clone();
        let taken = cut_true.or(cut_false).expect("one cut present");
        let taken_jump = self.jump(&taken);
        statements.push(StructuredStatement::If {
            condition: if taken.kind == StructuredEdgeKind::True {
                condition
            } else {
                StructuredStatementFactory::negate(&condition)
            },
            then: Box::new(StructuredStatementFactory::block([taken_jump])),
            otherwise: None,
            evidence: branch_evidence,
        });
        self.coverage.cover(&remaining);
        *next = Some(remaining.target);
        true
    }

    pub(crate) fn jump(&mut self, edge: &StructuredControlFlowEdge) -> StructuredStatement {
        self.coverage.cover(edge);
        StructuredStatement::Goto {
            target_label: Arc::from(format!("B{}", edge.target)),
            evidence: edge.evidence.clone(),
        }
    }

    pub(crate) fn try_conditional(
        &mut self,
        branch: &SemanticStatement,
        true_edge: &StructuredControlFlowEdge,
        false_edge: &StructuredControlFlowEdge,
        outer_stop: Option<i32>,
        allowed: &IndexSet<i32>,
        loop_ctx: Option<&LoopContext>,
        statements: &mut Vec<StructuredStatement>,
        next: &mut Option<i32>,
    ) -> bool {
        *next = None;
        let source_id = true_edge.source;
        let (branch_condition, branch_evidence) = match &branch.kind {
            SemanticStatementKind::ConditionalBranch { condition, .. } => {
                (condition.clone(), branch.evidence.clone())
            }
            _ => unreachable!("branch is ConditionalBranch"),
        };
        // 外层 if 已经有续流（outerStop），本侧却跳进共享 return：这是源码里的
        // `if (!cond) return;`。必须先按无出口子句收，否则死后支配点落到函数出口，
        // TryArm 会把外层续流（`holdTime +=`）吞进这个 if。
        // 方法末尾的 `if (x != null) { 工作; }` 两侧都回到同一个 return，没有外层续流，
        // 走汇合点才能保持对照源码的形状，不能先收成 `if (x == null) return;`。
        if let Some(continuation) = outer_stop
            && self.is_early_return_against(
                true_edge.target,
                false_edge.target,
                continuation,
                allowed,
            )
        {
            let before_clause = self.snapshot_state();
            if self.try_no_exit_clause(
                branch, true_edge, false_edge, allowed, loop_ctx, statements, next, None, None,
            ) {
                return true;
            }
            self.restore_state(before_clause);
        }

        let post_dominator = self
            .analysis
            .nearest_common_post_dominator(true_edge.target, false_edge.target);
        let weak_join = self.find_weak_join(
            source_id,
            true_edge.target,
            false_edge.target,
            allowed,
            outer_stop,
        );
        // 提前 return 把死后支配点拖到函数出口。更近、且仍受此 if 支配的弱汇合
        // 才是源码里的 if 结束处（`holdTime +=` 而不是最后那个 `return`）。
        let mut join: Option<i32> = match post_dominator {
            Some(pd) if self.is_terminal_exit(pd) => match weak_join {
                Some(closer) if closer != pd => Some(closer),
                _ => Some(pd),
            },
            other => other.or(weak_join),
        };
        // 外层 arm 的 stop 是共享续流（读字段、null 检查），不是函数出口。
        // 内层 `if (c) goto 续流;` 并不支配那块——外层另一臂也会走进去——
        // FindWeakJoin 要求支配，死后支配点又被提前 return 拖到出口。
        // 两侧都能到达（或本身就是）这块续流时，它才是这个 if 的汇合点。
        // 后支配点是所在循环的下一圈（头 / continue 目标）或循环出口（break 目标）也一样：两臂只在
        // continue / break 之后才重新汇合，走不到那块续流的路就是 continue / break。这时只要有一臂在本圈内
        // 走得到续流就够了：另一臂本圈内走不到，它的每条路都离开这一圈（continue / break / return / throw），
        // 臂末不直落，汇合块由走得到的那臂承载。可达性不许绕过下一圈再回来。
        let continues_loop = match (join, loop_ctx) {
            (Some(joined), Some(enclosing)) => {
                joined == enclosing.header
                    || joined == enclosing.continue_target
                    || joined == enclosing.exit
            }
            _ => false,
        };
        let within_iteration: IndexSet<i32> = if continues_loop {
            let lp = loop_ctx.expect("checked");
            allowed
                .iter()
                .copied()
                .filter(|id| *id != lp.header && *id != lp.continue_target)
                .collect()
        } else {
            allowed.clone()
        };
        let weak_covers = self.weak_join_covers;
        // 抄不得的出口（多前驱、超出抄写预算）不当出口看：各臂不会各写一份 return，它就是外层留下的汇合块。
        if let Some(arm_join) = outer_stop
            && (!self.is_exit_like(arm_join) || !self.may_copy_exit(arm_join))
        {
            let applies = if continues_loop {
                self.can_reach(true_edge.target, arm_join, &within_iteration)
                    || self.can_reach(false_edge.target, arm_join, &within_iteration)
            } else {
                (join.is_none()
                    || join.is_some_and(|j| self.is_terminal_exit(j))
                    || (post_dominator.is_none() && join == weak_join && !weak_covers))
                    && self.can_reach(true_edge.target, arm_join, allowed)
                    && self.can_reach(false_edge.target, arm_join, allowed)
            };
            if applies {
                join = Some(arm_join);
            }
        }

        // 死后支配点落在外层 arm 的 stop 上，两侧其实更早就汇合了。
        // 仍用更近、且受此 if 支配的弱汇合，避免 TryArm 把共享后缀消费两次。
        // 弱汇合是 return / throw 块时不算：两侧只是都有提前退出，真正接着走的是外层 stop。
        // 有路绕得过去的弱汇合也不算：它只是几条臂共用的中途块（`case A: x = 0; break;`），两侧真正汇合在外层 stop。
        if let Some(parent_stop) = outer_stop
            && join == Some(parent_stop)
            && let Some(nearer) = weak_join
            && nearer != parent_stop
            && !self.is_terminal_exit(nearer)
            && weak_covers
        {
            join = Some(nearer);
        }

        if trace_structure() {
            let pdom_text = match post_dominator {
                Some(p) => format!("B{p}"),
                None => "none".to_string(),
            };
            let weak_text = match weak_join {
                Some(w) => format!("B{w}"),
                None => "none".to_string(),
            };
            let join_text = match join {
                Some(j) => format!("B{j}"),
                None => "none".to_string(),
            };
            let outer_text = match outer_stop {
                Some(o) => format!("B{o}"),
                None => "none".to_string(),
            };
            let mut line = format!(
                "[structure if] B{source_id} true=B{} false=B{} pdom={pdom_text} weak={weak_text} join={join_text} outerStop={outer_text} allowed={}",
                true_edge.target,
                false_edge.target,
                allowed.len()
            );
            if post_dominator.is_none() {
                let fmt_set = |target: i32, this: &Self| -> String {
                    let mut ids: Vec<i32> = this
                        .analysis
                        .post_dominators()
                        .get(&target)
                        .map(|set| set.iter().copied().collect())
                        .unwrap_or_default();
                    ids.sort_unstable();
                    ids.iter()
                        .map(|id| format!("B{id}"))
                        .collect::<Vec<_>>()
                        .join(",")
                };
                let succ_text: Vec<String> = self.graph.nodes()[&false_edge.target]
                    .normal_successors()
                    .iter()
                    .map(|edge| {
                        format!(
                            "B{}:{:?}:{}",
                            edge.target,
                            edge.kind,
                            self.graph
                                .reachable_with_exceptions()
                                .contains(&edge.target)
                        )
                    })
                    .collect();
                line.push_str(&format!(
                    " pdomT=[{}] pdomF=[{}] succF=[{}]",
                    fmt_set(true_edge.target, self),
                    fmt_set(false_edge.target, self),
                    succ_text.join(",")
                ));
            }
            eprintln!("{line}");
        }

        if join.is_none() {
            // 异常侧类型分派：两臂都要留下。无出口子句会先把 cleanup 臂收成
            // `if (selector != 1) { unwind }`，匹配的 catch 臂变成 leftover。
            // 必须先按两臂切开；失败再退回无出口子句。
            // 只有一臂走得到外层续流时不是分派：`catch (E) { x = null; }` 的 as 判断，判不中的那臂再抛，判中的那臂汇回 try 之后。
            // 按两臂切开会把续流连同后面的整段方法都圈进判中的那臂。
            let dispatch_mark = self.failure_mark();
            let one_arm_only = match outer_stop {
                Some(handler_stop) => {
                    self.can_reach(true_edge.target, handler_stop, allowed)
                        != self.can_reach(false_edge.target, handler_stop, allowed)
                }
                None => false,
            };
            if !self.graph.reachable().contains(&source_id)
                && !one_arm_only
                && self.try_catch_dispatch_arms(
                    branch, true_edge, false_edge, allowed, loop_ctx, statements, next,
                )
            {
                return true;
            }

            if self.try_no_exit_clause(
                branch, true_edge, false_edge, allowed, loop_ctx, statements, next, None, None,
            ) {
                self.rollback_failures(dispatch_mark);
                return true;
            }

            // 无出口的循环（`while (true) { …; yield return …; }`，出口占位就是头）里没有后支配点：每条路都只在
            // 下一圈才汇合。循环头就是这个 if 的汇合点，按 continue 子句两臂各收到头为止——和后支配点恰好落在
            // 循环头的情形同一条路。有出口的循环里后支配点总有定义，不走这里。
            if let Some(endless) = loop_ctx
                && endless.exit == endless.header
                && self.try_continue_clause(
                    branch,
                    true_edge,
                    false_edge,
                    endless.continue_target,
                    allowed,
                    loop_ctx,
                    statements,
                    next,
                )
            {
                self.rollback_failures(dispatch_mark);
                return true;
            }

            let describe = self.describe_no_exit_failure(
                source_id,
                true_edge.target,
                false_edge.target,
                allowed,
            );
            self.note_failure(&format!(
                "B{source_id} has no post-dominator join (B{}/B{}), {describe}",
                true_edge.target, false_edge.target
            ));
        }
        if let Some(join_id) = join
            && Some(join_id) != outer_stop
            && !allowed.contains(&join_id)
        {
            // 当全局后支配汇合点 joinId 落在当前区域外、且位于当前区域出口边界 outerStop 之后
            // （即 joinId 后支配 outerStop，例如 try 体内的 if 一条臂正常出到 finally/continuation，另一条臂提前返回/退出到公共尾声），
            // 在当前区域内部的真实汇合边界是 outerStop（双臂均达）或由后续 outerStop 分裂处理单臂早退（仅一臂达）。
            if let Some(stop_bound) = outer_stop
                && self
                    .analysis
                    .post_dominators()
                    .get(&stop_bound)
                    .is_some_and(|doms| doms.contains(&join_id))
            {
                let true_to_stop = self.can_reach(true_edge.target, stop_bound, allowed);
                let false_to_stop = self.can_reach(false_edge.target, stop_bound, allowed);
                if true_to_stop && false_to_stop {
                    join = Some(stop_bound);
                } else if true_to_stop != false_to_stop {
                    join = None;
                }
            }
        }

        if let Some(outside_join) = join
            && Some(outside_join) != outer_stop
            && !allowed.contains(&outside_join)
        {
            // 封闭子句故意不把共享 return 圈进来（见 TryClosedExclusiveRegion）。
            // 子句里再来一个 if，死后支配点就是那块共享 return——它不在 allowed 里，
            // 但不能因此整份 Fallback。这正是源码里的 `if (b) return; work; return;`。
            // 汇合点是所在循环的头或 continue 落点：两臂各自 continue 回去，不需要在区域内汇合。
            if let Some(enclosing) = loop_ctx
                && (outside_join == enclosing.header || outside_join == enclosing.continue_target)
                && self.try_continue_clause(
                    branch,
                    true_edge,
                    false_edge,
                    outside_join,
                    allowed,
                    loop_ctx,
                    statements,
                    next,
                )
            {
                return true;
            }

            if self.is_shared_return_clause(outside_join) || self.is_terminal_exit(outside_join) {
                let before_exit = self.snapshot_state();
                if self.try_no_exit_clause(
                    branch, true_edge, false_edge, allowed, loop_ctx, statements, next, None, None,
                ) {
                    return true;
                }
                self.restore_state(before_exit);
            }

            self.note_failure(&format!(
                "B{source_id} join B{outside_join} is outside the current region."
            ));
            return false;
        }

        self.coverage.cover(true_edge);
        self.coverage.cover(false_edge);
        if join.is_none() {
            if let Some(stop) = outer_stop {
                let true_reaches_stop = self.can_reach(true_edge.target, stop, allowed);
                let false_reaches_stop = self.can_reach(false_edge.target, stop, allowed);
                if true_reaches_stop != false_reaches_stop {
                    let terminal_edge = if true_reaches_stop {
                        false_edge.clone()
                    } else {
                        true_edge.clone()
                    };
                    let continuation_edge = if true_reaches_stop {
                        true_edge.clone()
                    } else {
                        false_edge.clone()
                    };
                    let terminal_region = self.reach_arm(terminal_edge.target, allowed);
                    let mut terminal_block =
                        StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
                    let mut reached = false;
                    if !self.try_sequence(
                        terminal_edge.target,
                        None,
                        &terminal_region,
                        loop_ctx,
                        None,
                        &mut terminal_block,
                        &mut reached,
                    ) {
                        return false;
                    }

                    statements.push(StructuredStatement::If {
                        condition: if true_reaches_stop {
                            StructuredStatementFactory::negate(&branch_condition)
                        } else {
                            branch_condition.clone()
                        },
                        then: Box::new(terminal_block),
                        otherwise: None,
                        evidence: branch_evidence.clone(),
                    });
                    *next = Some(continuation_edge.target);
                    return true;
                }
            }

            return self.try_catch_dispatch_arms(
                branch, true_edge, false_edge, allowed, loop_ctx, statements, next,
            );
        }

        let join_value = join.expect("checked above");
        let before_arms = self.snapshot_state();
        let mut then_block = StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
        let mut true_sequence_failed = false;
        let true_arm_ok = self.try_arm(
            true_edge.target,
            join_value,
            allowed,
            loop_ctx,
            &mut then_block,
            &mut true_sequence_failed,
        );
        let mut false_sequence_failed = false;
        let mut else_block = StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
        let false_arm_ok = true_arm_ok
            && self.try_arm(
                false_edge.target,
                join_value,
                allowed,
                loop_ctx,
                &mut else_block,
                &mut false_sequence_failed,
            );
        if !true_arm_ok || !false_arm_ok {
            self.restore_state(before_arms.clone());
            // 死后支配点太远时，换更近的弱汇合。tail-duplication 把共享 continue
            // 尾巴拆成两条 latch 时，死后支配点会落在其中一条 latch 上，另一臂到不了；
            // 两侧都能回到循环头时，头才是这个 if 的汇合点。
            let mut fallback_ok = false;
            if let Some(fallback_join) = weak_join
                && fallback_join != join_value
            {
                let mut then_tmp =
                    StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
                let mut else_tmp =
                    StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
                let mut dummy = false;
                if self.try_arm(
                    true_edge.target,
                    fallback_join,
                    allowed,
                    loop_ctx,
                    &mut then_tmp,
                    &mut dummy,
                ) && self.try_arm(
                    false_edge.target,
                    fallback_join,
                    allowed,
                    loop_ctx,
                    &mut else_tmp,
                    &mut dummy,
                ) {
                    then_block = then_tmp;
                    else_block = else_tmp;
                    join = Some(fallback_join);
                    fallback_ok = true;
                }
            }
            if !fallback_ok {
                self.restore_state(before_arms.clone());
                if let Some(lp) = loop_ctx
                    && outer_stop == Some(lp.header)
                    && lp.header != join_value
                    && self.can_reach(true_edge.target, lp.header, allowed)
                    && self.can_reach(false_edge.target, lp.header, allowed)
                {
                    let mut then_tmp =
                        StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
                    let mut else_tmp =
                        StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
                    let mut dummy = false;
                    if self.try_arm(
                        true_edge.target,
                        lp.header,
                        allowed,
                        loop_ctx,
                        &mut then_tmp,
                        &mut dummy,
                    ) && self.try_arm(
                        false_edge.target,
                        lp.header,
                        allowed,
                        loop_ctx,
                        &mut else_tmp,
                        &mut dummy,
                    ) {
                        then_block = then_tmp;
                        else_block = else_tmp;
                        join = Some(lp.header);
                        fallback_ok = true;
                    }
                }
            }
            if !fallback_ok {
                self.restore_state(before_arms);
                // 剪枝 O(2^D) 指数回溯：若 join == outerStop 且 TrySequence(trueEdge.Target, outerStop, ...) 已在未消费任何 false 块时失败，
                // 则 TryNoExitClause 发出 false 侧后把 next 设为 trueEdge.Target 继续跑同一段 (trueEdge.Target -> outerStop) 必然再次失败；
                // 对称地，若 true 臂成功后 TrySequence(falseEdge.Target, outerStop, ...) 失败，仅允许 TryEmitSharedExit（不消费共享出口），
                // 跳过与 trueArm 消费等价的 TryClosedExclusiveRegion(trueEdge) → continuation=falseEdge。
                let skip_all_continuation = if true_sequence_failed && join == outer_stop {
                    Some(true_edge.target)
                } else {
                    None
                };
                let skip_exclusive_continuation = if false_sequence_failed && join == outer_stop {
                    Some(false_edge.target)
                } else {
                    None
                };
                return self.try_no_exit_clause(
                    branch,
                    true_edge,
                    false_edge,
                    allowed,
                    loop_ctx,
                    statements,
                    next,
                    skip_all_continuation,
                    skip_exclusive_continuation,
                );
            }
        }

        let join_value = join.expect("fallback set join");
        // 汇合点就是 do-while 的条件块：两臂里落到它的那条尾巴各自带上了条件块载荷（i++、重读 Count），
        // 而直接跳到汇合点的空臂什么都没有——载荷只会出现在一侧。把它从臂尾摘下来，在 if 之后写一次。
        let hoist_prelude = match loop_ctx {
            Some(latch_loop) => {
                join_value == latch_loop.continue_target && !latch_loop.continue_prelude.is_empty()
            }
            None => false,
        };
        if hoist_prelude {
            let prelude = loop_ctx.expect("checked").continue_prelude.clone();
            then_block = Self::strip_trailing_prelude(then_block, &prelude);
            else_block = Self::strip_trailing_prelude(else_block, &prelude);
        }

        if true_edge.target == join_value && false_edge.target != join_value {
            statements.push(StructuredStatement::If {
                condition: StructuredStatementFactory::negate(&branch_condition),
                then: Box::new(else_block),
                otherwise: None,
                evidence: branch_evidence.clone(),
            });
        } else {
            statements.push(StructuredStatement::If {
                condition: branch_condition.clone(),
                then: Box::new(then_block),
                otherwise: if false_edge.target == join_value {
                    None
                } else {
                    Some(Box::new(else_block))
                },
                evidence: branch_evidence.clone(),
            });
        }

        if hoist_prelude {
            Self::append_continue_prelude(Some(join_value), loop_ctx, statements);
        }

        *next = Some(join_value);
        true
    }

    pub(crate) const MAXIMUM_THIN_TRAMPOLINE_STATEMENTS: usize = 3;

    /// 从 `start` 沿单后继的薄块（只有局部 / 字段赋值，不调用、不抛）走到 `stop`：
    /// 把这些赋值抄进当前段。走不到、块太厚或带异常边都不抄。
    pub(crate) fn try_emit_thin_trampoline(
        &self,
        start: i32,
        stop: i32,
        statements: &mut Vec<StructuredStatement>,
    ) -> bool {
        let mut payload: Vec<StructuredStatement> = Vec::new();
        let mut seen: HashSet<i32> = HashSet::new();
        let mut current = start;
        while current != stop {
            if !seen.insert(current) {
                return false;
            }
            let Some(node) = self.graph.node(current) else {
                return false;
            };
            if node.normal_successors().len() != 1
                || node
                    .successors()
                    .iter()
                    .any(|edge| edge.kind == StructuredEdgeKind::Exception)
            {
                return false;
            }

            for item in StructuredStatementFactory::payload(node).iter() {
                if StructuredContinuation::is_invisible(item) {
                    continue;
                }
                if !Self::is_thin_assignment(item)
                    || payload.len() >= Self::MAXIMUM_THIN_TRAMPOLINE_STATEMENTS
                {
                    return false;
                }
                payload.push(item.clone());
            }

            current = node.normal_successors()[0].target;
        }

        statements.extend(payload);
        true
    }

    /// 没有 stop 的段（各臂自行收尾的 switch）走到已经发出过的薄跳板，而它的去向是所在循环的 continue / break：
    /// 抄一份赋值、接上那句转移。几条 case 臂共用的 `pos++; continue;`（`case ' ': case '\t':` 的体和
    /// `case '\0':` 里的 else 支被尾部合并成一块）——和 `try_emit_thin_trampoline` 同理，只是终点是循环转移而不是 stop。
    pub(crate) fn try_emit_thin_loop_transfer(
        &mut self,
        id: i32,
        loop_ctx: &LoopContext,
        statements: &mut Vec<StructuredStatement>,
    ) -> bool {
        let Some(mut copied) = self.thin_loop_transfer(id, loop_ctx) else {
            return false;
        };
        let edge = self.graph.nodes()[&id].normal_successors()[0].clone();
        if !self.try_loop_transfer(&edge, Some(loop_ctx), &mut copied) {
            return false;
        }
        statements.extend(copied);
        true
    }

    /// 这一块是薄跳板（几句不调用的局部 / 字段赋值、不抛、单后继）且去向是所在循环的转移落点（与 `try_loop_transfer` 认的那几种一致）时，
    /// 给出要抄的赋值；转移那一句由调用方接。只看图，不动归约状态。
    pub(crate) fn thin_loop_transfer(
        &self,
        id: i32,
        loop_ctx: &LoopContext,
    ) -> Option<Vec<StructuredStatement>> {
        let node = self.graph.node(id)?;
        if node.normal_successors().len() != 1
            || node
                .successors()
                .iter()
                .any(|edge| edge.kind == StructuredEdgeKind::Exception)
            || !Self::loop_transfer_targets(loop_ctx).contains(&node.normal_successors()[0].target)
        {
            return None;
        }

        let mut copied: Vec<StructuredStatement> = Vec::new();
        for item in StructuredStatementFactory::payload(node).iter() {
            if StructuredContinuation::is_invisible(item) {
                continue;
            }
            if !Self::is_thin_assignment(item)
                || copied.len() >= Self::MAXIMUM_THIN_TRAMPOLINE_STATEMENTS
            {
                return None;
            }
            copied.push(item.clone());
        }
        Some(copied)
    }

    /// 跳到这些块就是所在循环的 continue / break（`try_loop_transfer` 认的那几种落点）。
    pub(crate) fn loop_transfer_targets(loop_ctx: &LoopContext) -> IndexSet<i32> {
        let mut targets: IndexSet<i32> =
            IndexSet::from([loop_ctx.header, loop_ctx.continue_target, loop_ctx.exit]);
        if let Some(increment) = loop_ctx.increment_target {
            targets.insert(increment);
        }
        if let Some(trampolines) = &loop_ctx.continue_trampolines {
            targets.extend(trampolines.iter().copied());
        }
        if let Some(extra) = &loop_ctx.extra_exits {
            targets.extend(extra.iter().copied());
        }
        targets
    }

    /// 薄跳板里容得下的语句：给局部 / 字段赋值，右边不调用、不分配、不取数组元素（不会抛）。
    pub(crate) fn is_thin_assignment(item: &StructuredStatement) -> bool {
        let StructuredStatement::Semantic { statement, .. } = item else {
            return false;
        };
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return false;
        };
        if !matches!(
            target.kind,
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Field { .. }
        ) {
            return false;
        }
        !khymics_core::ir::SemanticExpressionWalk::all(Some(value))
            .iter()
            .any(|expression| {
                matches!(
                    expression.kind,
                    SemanticExpressionKind::Call { .. }
                        | SemanticExpressionKind::NewObject { .. }
                        | SemanticExpressionKind::RuntimeIntrinsic { .. }
                        | SemanticExpressionKind::ArrayElement { .. }
                )
            })
    }

    /// 已经发出过的薄子句又被别的臂走到：几句局部 / 字段赋值（不调用、不抛）加一条条件跳转，一个去向是当前循环的 break / continue，
    /// 另一个是本段的 stop 或同样是 break / continue——循环体里两个 case 共用的 `nesting--; if (nesting < 1) 出环;`
    /// （`case '}': case ']':` 编成两处比较跳到同一块）。照抄一份：与薄跳板同理，只是收尾带一次判断；抄的是同样的语句、同样的去向。
    pub(crate) fn try_emit_thin_loop_clause(
        &mut self,
        id: i32,
        stop: i32,
        loop_ctx: &LoopContext,
        statements: &mut Vec<StructuredStatement>,
        reaches_stop: &mut bool,
    ) -> bool {
        *reaches_stop = false;
        let Some(node) = self.graph.node(id).cloned() else {
            return false;
        };
        if node
            .successors()
            .iter()
            .any(|edge| edge.kind == StructuredEdgeKind::Exception)
        {
            return false;
        }
        let terminator = StructuredStatementFactory::terminator(&node.block).cloned();
        let Some(branch) = terminator
            .as_ref()
            .filter(|term| matches!(term.kind, SemanticStatementKind::ConditionalBranch { .. }))
            .cloned()
        else {
            return false;
        };
        let when_true: Vec<StructuredControlFlowEdge> = node
            .normal_successors()
            .iter()
            .filter(|edge| edge.kind == StructuredEdgeKind::True)
            .cloned()
            .collect();
        let when_false: Vec<StructuredControlFlowEdge> = node
            .normal_successors()
            .iter()
            .filter(|edge| edge.kind == StructuredEdgeKind::False)
            .cloned()
            .collect();
        if when_true.len() != 1 || when_false.len() != 1 {
            return false;
        }
        let when_true = when_true[0].clone();
        let when_false = when_false[0].clone();
        if when_true.target == when_false.target {
            return false;
        }

        let mut payload: Vec<StructuredStatement> = Vec::new();
        for item in StructuredStatementFactory::payload(&node).iter() {
            if StructuredContinuation::is_invisible(item) {
                continue;
            }
            if !Self::is_thin_assignment(item)
                || payload.len() >= Self::MAXIMUM_THIN_TRAMPOLINE_STATEMENTS
            {
                return false;
            }
            payload.push(item.clone());
        }

        let (branch_condition, branch_evidence) = match &branch.kind {
            SemanticStatementKind::ConditionalBranch { condition, .. } => {
                (condition.clone(), branch.evidence.clone())
            }
            _ => unreachable!("checked above"),
        };
        if khymics_core::ir::SemanticExpressionWalk::all(Some(&branch_condition))
            .iter()
            .any(|expression| {
                matches!(
                    expression.kind,
                    SemanticExpressionKind::Call { .. }
                        | SemanticExpressionKind::NewObject { .. }
                        | SemanticExpressionKind::RuntimeIntrinsic { .. }
                )
            })
        {
            return false;
        }

        let true_action = self.loop_action(&when_true, loop_ctx, Some(stop));
        let false_action = self.loop_action(&when_false, loop_ctx, Some(stop));
        let is_goto = |action: &Option<StructuredStatement>| {
            matches!(action, Some(StructuredStatement::Goto { .. }))
        };
        if (true_action.is_none() && when_true.target != stop)
            || (false_action.is_none() && when_false.target != stop)
            || (true_action.is_none() && false_action.is_none())
            || is_goto(&true_action)
            || is_goto(&false_action)
        {
            return false;
        }

        statements.extend(payload);
        if true_action.is_some() && false_action.is_some() {
            statements.push(StructuredStatement::If {
                condition: branch_condition.clone(),
                then: Box::new(StructuredStatementFactory::block([
                    true_action.expect("checked")
                ])),
                otherwise: Some(Box::new(StructuredStatementFactory::block([
                    false_action.expect("checked")
                ]))),
                evidence: branch_evidence.clone(),
            });
            return true;
        }

        if let Some(true_action) = true_action {
            statements.push(StructuredStatement::If {
                condition: branch_condition.clone(),
                then: Box::new(StructuredStatementFactory::block([true_action])),
                otherwise: None,
                evidence: branch_evidence,
            });
        } else {
            statements.push(StructuredStatement::If {
                condition: StructuredStatementFactory::negate(&branch_condition),
                then: Box::new(StructuredStatementFactory::block([
                    false_action.expect("checked")
                ])),
                otherwise: None,
                evidence: branch_evidence,
            });
        }
        *reaches_stop = true;
        true
    }

    /// 这段直落进 do-while 的条件块（ContinueTarget）收尾：条件块载荷（i++、重读 Count）要写在体末。
    /// 直线边和 if / switch 的汇合已经各自写过（体末正是那批对象），无出口子句等其余形状走到 stop 时在这里补；
    /// 体末以跳转收尾（return / break / continue）就不会落到条件块，不补。
    pub(crate) fn ensure_continue_prelude(
        stop: Option<i32>,
        loop_ctx: Option<&LoopContext>,
        statements: &mut Vec<StructuredStatement>,
    ) {
        let Some(loop_ctx) = loop_ctx else {
            return;
        };
        if stop != Some(loop_ctx.continue_target)
            || loop_ctx.continue_prelude.is_empty()
            || statements.is_empty()
            || !Self::falls_through(&statements[statements.len() - 1])
            || Self::ends_with_ref(statements, &loop_ctx.continue_prelude)
        {
            return;
        }
        statements.extend(loop_ctx.continue_prelude.iter().cloned());
    }

    /// NOTE(port): C# `EndsWith` 用 `ReferenceEquals` 逐条比对（同一批对象）。
    /// Rust 侧语句在克隆时不保持对象身份，此处以值相等比对（`PartialEq`），
    /// 语义等价于「尾巴正是载荷那批语句」，但对值巧合相等而非同源的尾巴也会命中。
    pub(crate) fn ends_with_ref(
        statements: &[StructuredStatement],
        tail: &[StructuredStatement],
    ) -> bool {
        if statements.len() < tail.len() {
            return false;
        }
        let start = statements.len() - tail.len();
        for index in 0..tail.len() {
            if statements[start + index] != tail[index] {
                return false;
            }
        }
        true
    }

    /// 臂尾若正是（同一批对象的）条件块载荷，摘掉；臂以 continue/break/return 收尾的不动。
    /// NOTE(port): 同 `ends_with_ref`，`ReferenceEquals` 改为值相等比对。
    pub(crate) fn strip_trailing_prelude(
        arm: StructuredStatement,
        prelude: &[StructuredStatement],
    ) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = &arm else {
            return arm;
        };
        if statements.len() < prelude.len() {
            return arm;
        }
        let start = statements.len() - prelude.len();
        for index in 0..prelude.len() {
            if statements[start + index] != prelude[index] {
                return arm;
            }
        }
        StructuredStatementFactory::block(statements[..start].iter().cloned().collect::<Vec<_>>())
    }

    /// 把「受保护块 + 落地点」归约成 `try { } catch { }`。
    ///
    /// il2cpp 把托管 `try/catch` 编译成 C++ 的
    /// `try { } catch (Il2CppExceptionWrapper&)`（该结构 2020.3–6000.3 未变），
    /// 落到 ARM64 就是 Itanium ABI 的 `.gcc_except_table`：调用点区间加落地点。
    /// 判据因此在平台 ABI 层面，与 Unity 版本无关。
    ///
    /// 只收最规整的一种：受保护块有唯一正常出口（或自身以 return/throw 收尾），
    /// 落地点自成区域且不与正常续流重叠。再复杂就交回 goto 形态。
    pub(crate) fn try_guarded_before_loop(
        &mut self,
        id: i32,
        allowed: &IndexSet<i32>,
        loop_ctx: Option<&LoopContext>,
        statements: &mut Vec<StructuredStatement>,
        next: &mut Option<i32>,
    ) -> bool {
        *next = None;
        let node = self.graph.nodes()[&id].clone();
        let payload_start = statements.len();
        statements.extend(StructuredStatementFactory::payload(&node).iter().cloned());
        if self.try_guarded(&node, payload_start, allowed, loop_ctx, statements, next) {
            return true;
        }
        statements.truncate(payload_start);
        false
    }

    pub(crate) fn try_guarded(
        &mut self,
        node: &ControlFlowNode,
        payload_start: usize,
        allowed: &IndexSet<i32>,
        loop_ctx: Option<&LoopContext>,
        statements: &mut Vec<StructuredStatement>,
        next: &mut Option<i32>,
    ) -> bool {
        *next = None;
        // 入口不一定自己受保护：源码 `try { switch(x){…} } catch {…}` 里，登记调用点的
        // 是各 case 臂里的调用块，而 try 的入口是那个 switch 块。所以按「支配所有受
        // 同一处理器保护的块」来定入口，而不是从受保护块自己出发。
        let entries = self.guarded_entries();
        if trace_structure() && !entries.is_empty() {
            let parts: Vec<String> = entries
                .iter()
                .map(|(key, value)| format!("B{key}->B{value}"))
                .collect();
            eprintln!(
                "[structure guard] at=B{} entries=[{}] allowed={}",
                node.block.id,
                parts.join(","),
                allowed.len()
            );
        }

        let Some(handler) = entries.get(&node.block.id).copied() else {
            if !entries.is_empty() && self.guard_not_entry.is_none() {
                // 不是入口只说明这条规则不适用，别占掉入口块真正卡住的那个原因。
                let parts: Vec<String> = entries
                    .iter()
                    .map(|(key, value)| format!("B{key}→handler B{value}"))
                    .collect();
                self.guard_not_entry = Some(format!(
                    "Protected region entries are {}; current block B{} is not one of them",
                    parts.join("、"),
                    node.block.id
                ));
            }
            return false;
        };

        // clang 给 catch 体里的 invoke 再登记调用点。落地点只有
        // end_catch / resume 时，那不是源码嵌套 try。当成 personality
        // 吃掉，否则两出口（用户 catch 成功 vs 再抛）没有公共后支配点，
        // 整段退回 goto。using 的 Dispose 落地点有用户调用，不会走进这里。
        if self.is_personality_only_handler(handler) {
            if trace_structure() {
                eprintln!(
                    "[structure guard] B{} handler B{handler} 只有 personality，当脚手架吃掉",
                    node.block.id
                );
            }
            self.absorb_personality_guard(handler, allowed);
            if let Some(self_edge) = Self::exception_edge_of(node) {
                self.coverage.cover(&self_edge);
                self.absorb_trampolines(self_edge.target, handler);
            }
            return false;
        }

        if !allowed.contains(&handler) {
            if trace_structure() {
                eprintln!(
                    "[structure guard] B{} handler B{handler} 不在区域里（在办={}）",
                    node.block.id,
                    self.in_flight_handlers.contains(&handler)
                );
            }
            if !self.in_flight_handlers.contains(&handler) {
                self.note_guard_failure(&format!(
                    "handler B{handler} is outside the current region (allowed={})",
                    allowed.len()
                ));
            }
            return false;
        }

        let mut region: IndexSet<i32> = IndexSet::new();
        let mut continuation: Option<i32> = None;
        let mut guard_edges: Vec<StructuredControlFlowEdge> = Vec::new();
        if !self.try_collect_guarded_region(
            node.block.id,
            handler,
            allowed,
            loop_ctx,
            &mut region,
            &mut continuation,
            &mut guard_edges,
        ) {
            self.note_guard_failure(&format!(
                "B{}(handler B{handler}) protected region collection failed",
                node.block.id
            ));
            return false;
        }

        // 收出来的段还要过一遍 SESE 边界：不许外面的转移跳进段中间，也不许有第二个
        // 出口。只有指向落地点的异常边可以离开——try/catch 就是要表达那几条。
        //
        // 部分路径直跳进 landing / catch（clang cleanup）时，续流并不后支配入口，
        // 教科书 SESE 会判否。收集器已经保证单入口和唯一正常续流；多出来的出口
        // 若全是本 try 的 handler / 落地点，那就是 catch，不是第二续流。
        if let Some(sese) = continuation {
            let exempt = self.exception_targets();
            let sese_ok = SeseRegion::try_find(
                &self.graph,
                &self.analysis,
                node.block.id,
                sese,
                allowed,
                Some(&exempt),
            )
            .is_some();
            if !sese_ok
                && !self.region_leaves_only_via_exit_or_catch(&region, sese, handler, loop_ctx)
            {
                self.note_guard_failure(&format!(
                    "B{}->B{sese}(handler B{handler}) is not a single-entry single-exit region",
                    node.block.id
                ));
                return false;
            }
        }

        if region.contains(&handler) {
            // 下面三处都是认出了入口却没收成 try：必须记下，否则未覆盖的异常边会被当成
            // invoke 落地点放过，catch 被静默丢掉。
            self.note_guard_failure(&format!(
                "B{}(handler B{handler}) protected region also includes the handler",
                node.block.id
            ));
            return false;
        }

        let before = self.snapshot_state();
        // try 体整段重新归约：首块的载荷已经进过 statements，这里连它一起收。
        for id in region.iter().copied().collect::<Vec<_>>() {
            self.visited.remove(&id);
        }

        // 归约体内会再碰到这些异常边——它们正是这个 try 要表达的东西。覆盖标记要等
        // 整个 try 拼成才打，中途查「这条边表达了吗」只会看到没有，于是体内的 switch
        // 判定自己会丢 catch 而放弃，连带整个 try 拼不成。先记成在办，归约完撤回，
        // 免得半途而废的尝试把「打算表达」留给别处当成「已经表达」。
        let mut in_flight: Vec<ControlFlowEdgeIdentity> = Vec::new();
        for edge in &guard_edges {
            let identity = ControlFlowEdgeIdentity::from_edge(edge);
            if self.guards_in_flight.insert(identity) {
                in_flight.push(identity);
            }
        }
        self.in_flight_handlers.insert(handler);
        self.handler_stack.push(handler);
        let mut try_body = StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
        let mut reached = false;
        let reduced = self.try_sequence(
            node.block.id,
            continuation,
            &region,
            loop_ctx,
            None,
            &mut try_body,
            &mut reached,
        );
        self.in_flight_handlers.remove(&handler);
        self.handler_stack.pop();
        for edge in &in_flight {
            self.guards_in_flight.remove(edge);
        }

        if !reduced {
            self.restore_state(before);
            self.note_guard_failure(&format!(
                "B{}(handler B{handler}) try body reduction failed",
                node.block.id
            ));
            return false;
        }

        // catch 体有三种收尾：汇回 try 之后接着走（和 if/else 的两臂一样）、
        // 落地点直跳进 try 体已经在走的清理（clang 给 catch / finally 里的
        // invoke 再登记调用点，落地点常并进同一段 Dispose）、或者自己
        // return/throw/rethrow 收掉。先试前两种，不成再试自终结。
        let after_arm = self.snapshot_state();
        let mut catch_body: Option<StructuredStatement> = None;
        let mut joined = StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
        let mut dummy = false;
        if let Some(join) = continuation
            && self.try_arm(handler, join, allowed, loop_ctx, &mut joined, &mut dummy)
        {
            catch_body = Some(joined);
        } else {
            // 汇回续流那条路没走通，它半路标记的块要先撤干净：不撤的话第二条路会
            // 撞上「B… 已被其他区域消费」，明明只是上一次没成的尝试留下的痕迹。
            self.restore_state(after_arm.clone());
            let shared = self.handler_join_into_region(handler, &region);
            let mut mid_arm = StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
            if shared.is_some()
                && self.try_arm(
                    handler,
                    shared.expect("checked"),
                    allowed,
                    loop_ctx,
                    &mut mid_arm,
                    &mut dummy,
                )
            {
                catch_body = Some(mid_arm);
            } else {
                self.restore_state(after_arm.clone());
                let handler_region = self.reach_arm(handler, allowed);
                let overlaps_region = handler_region.iter().any(|id| region.contains(id));
                let mut terminal =
                    StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
                let mut terminal_reached = false;
                if !handler_region.is_empty()
                    && !overlaps_region
                    && self.try_sequence(
                        handler,
                        None,
                        &handler_region,
                        loop_ctx,
                        None,
                        &mut terminal,
                        &mut terminal_reached,
                    )
                {
                    catch_body = Some(terminal);
                } else {
                    self.restore_state(after_arm);
                }
            }
        }

        let Some(mut catch_body) = catch_body else {
            self.restore_state(before);
            self.note_guard_failure(&format!(
                "B{}(handler B{handler}) catch arm reduction failed",
                node.block.id
            ));
            return false;
        };

        // 首块载荷已经收进 try 体，从外层语句里撤掉。
        statements.truncate(payload_start);

        // 续流就是所在循环的 latch：try 体、catch 体流到它时各自写过 latch 上的那段（步进），try 之后外层还要写一份。留外层那一份。
        if let Some(lp) = loop_ctx
            && !lp.continue_prelude.is_empty()
            && continuation == Some(lp.continue_target)
        {
            let prelude = lp.continue_prelude.clone();
            try_body = Self::strip_trailing_prelude(try_body, &prelude);
            catch_body = Self::strip_trailing_prelude(catch_body, &prelude);
        }

        let mut evidence = StructuredStatementFactory::node_evidence(node);
        for edge in &guard_edges {
            evidence = evidence.union(&edge.evidence);
        }
        statements.push(StructuredStatement::Try {
            body: Box::new(try_body),
            handler: Box::new(catch_body),
            evidence,
            exception: None,
            catch_type: None,
            is_finally: false,
            catches: Arc::from(Vec::new()),
            finally: None,
            is_fault: false,
        });
        if trace_structure() {
            let after_text = match continuation {
                Some(after) => format!("B{after}"),
                None => "无".to_string(),
            };
            eprintln!(
                "[structure guard] B{}(handler B{handler}) 收成 try，续流 {after_text}",
                node.block.id
            );
        }

        self.visited.insert(node.block.id);
        for edge in guard_edges.clone() {
            self.coverage.cover(&edge);
            self.absorb_trampolines(edge.target, handler);
        }

        *next = continuation;
        true
    }

    /// 折叠掉的蹦床块记成已吸收，连它们那条通往真处理器的边一起记账。
    ///
    /// 蹦床只有一条跳往公共处理器的分支，`catch` 一发出来就没人再走进去。
    /// 块不记账会被当成"归约后仍有块未消费"，边不记账则会留成覆盖缺口——
    /// 两种都会让整份退回 goto。
    pub(crate) fn absorb_trampolines(&mut self, landing_pad: i32, handler: i32) {
        let mut visited: HashSet<i32> = HashSet::new();
        let mut current = landing_pad;
        while current != handler && visited.insert(current) {
            let Some(node) = self.graph.node(current) else {
                break;
            };
            let branch_target =
                match StructuredStatementFactory::terminator(&node.block).map(|term| &term.kind) {
                    Some(SemanticStatementKind::Branch { target_block }) => *target_block,
                    _ => break,
                };
            let edges: Vec<StructuredControlFlowEdge> = node
                .successors()
                .iter()
                .filter(|item| item.target == branch_target)
                .cloned()
                .collect();
            self.absorbed.insert(current);
            for edge in edges {
                self.coverage.cover(&edge);
            }
            current = branch_target;
        }
    }

    /// 落地点独占段里的语句是否全是 end_catch / resume。
    /// 出现 `__cxa_begin_catch` 就是源码 catch 入口；出现其它调用
    /// （Dispose、用户代码）就是真正的嵌套 try。
    ///
    /// 选择子 miss 与 catch 内 invoke 的 landing 常共享同一段 resume
    /// 尾巴。那段尾巴有来自选择子的普通前驱，不是这段 handler 的独占
    /// 体——算进去会把「只是 personality」判否，或把 miss 臂吸掉、
    /// 外层 if 归约失败。只看独占前缀。2020–6000 都是这个 Itanium 形状。
    pub(crate) fn is_personality_only_handler(&mut self, handler: i32) -> bool {
        if self.graph.reachable().contains(&handler) {
            return false;
        }

        let exclusive = self.exclusive_personality_blocks(handler, false);
        if exclusive.is_empty() {
            return false;
        }

        let mut saw_residue = false;
        let mut saw_user_statement = false;
        for id in &exclusive {
            let Some(node) = self.graph.node(*id) else {
                return false;
            };
            for statement in StructuredStatementFactory::payload(node).iter() {
                let StructuredStatement::Semantic { statement, .. } = statement else {
                    return false;
                };
                if structured_cxx_personality_contains_begin_catch(statement) {
                    return false;
                }
                if !structured_cxx_personality_is_personality_residue(statement) {
                    saw_user_statement = true;
                    continue;
                }
                saw_residue = true;
            }
        }

        // 空落地点并进共享 return 也是 landing pad，但那是源码空 catch，
        // 不是 personality。必须真看到 end_catch / resume，不能只凭
        // 「是异常边目标」就吸掉。
        if !saw_residue {
            return false;
        }

        // 仅当包含用户语句的清理区明确终结于 __clang_call_terminate / std::terminate（即 catch 内 __cxa_end_catch 的异常二次展开兜底）时才视作纯 personality；
        // 普通以 _Unwind_Resume / throw 结尾的处理器是真实的 finally / using / lock 清理区，绝不可删掉！
        !saw_user_statement || self.is_terminate_only_cleanup_region(&exclusive)
    }

    pub(crate) fn is_terminate_only_cleanup_region(&self, exclusive: &HashSet<i32>) -> bool {
        if !self.is_terminating_cleanup_region(exclusive) {
            return false;
        }

        for id in exclusive {
            let node = &self.graph.nodes()[id];
            for stmt in node.block.statements.iter() {
                for expr in khymics_core::ir::SemanticExpressionWalk::all_statement(stmt) {
                    // NOTE(port): C# 还查 `RuntimeIntrinsic.Operation == Terminate`；
                    // Rust 核心 `RuntimeIntrinsic` 无 operation 字段（见 semantic_ir），
                    // 该判据以恒假略去，仅按名字判定。
                    let hit = match &expr.kind {
                        SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                            Self::is_cxx_terminate_symbol(name)
                        }
                        SemanticExpressionKind::Call { display_name, .. } => {
                            Self::is_cxx_terminate_symbol(display_name)
                        }
                        _ => false,
                    };
                    if hit {
                        return true;
                    }
                }
            }
        }
        false
    }

    pub(crate) fn is_cxx_terminate_symbol(name: &str) -> bool {
        matches!(
            name,
            "__clang_call_terminate"
                | "call.__clang_call_terminate"
                | "_ZSt9terminatev"
                | "call._ZSt9terminatev"
                | "std::terminate"
                | "call.std::terminate"
        ) || name.ends_with(".__clang_call_terminate")
            || name.ends_with("._ZSt9terminatev")
    }

    /// 真正接住异常的 catch（不是每条路都再抛的清理）。为它放宽的出口规则（try 体直接 break 到循环出口、并进区域外自终结的收尾）
    /// 不用于 finally / using / foreach / lock：那些 try 的每个正常出口都先经过 finally 体在正常路径上的副本，
    /// 放宽之后副本被并进 try 体，就认不回 finally / lock 了（GameInit TimerHeap.Tick）。
    pub(crate) fn is_catch_handler(&mut self, handler: i32) -> bool {
        !self.is_cleanup_handler(handler)
    }

    pub(crate) fn is_cleanup_handler(&mut self, handler: i32) -> bool {
        if let Some(cleanup) = self.cleanup_handlers.get(&handler).copied() {
            return cleanup;
        }
        let exclusive = self.exclusive_personality_blocks(handler, false);
        let cleanup = self.is_terminating_cleanup_region(&exclusive);
        self.cleanup_handlers.insert(handler, cleanup);
        cleanup
    }

    pub(crate) fn is_terminating_cleanup_region(&self, exclusive: &HashSet<i32>) -> bool {
        let mut saw_terminate = false;
        for id in exclusive {
            let node = &self.graph.nodes()[id];
            let terminator = StructuredStatementFactory::terminator(&node.block);
            match terminator.map(|term| &term.kind) {
                Some(
                    SemanticStatementKind::Branch { .. }
                    | SemanticStatementKind::ConditionalBranch { .. },
                ) => {
                    if node
                        .normal_successors()
                        .iter()
                        .any(|edge| !exclusive.contains(&edge.target))
                    {
                        return false;
                    }
                }
                Some(SemanticStatementKind::Throw { .. }) => {
                    saw_terminate = true;
                }
                _ => return false,
            }
        }
        saw_terminate
    }

    /// 从 personality handler 出发、尚未被选择子 miss 等外来普通前驱
    /// 共享的那些块。共享 resume 尾巴停在边界上，留给类型分派那条 if。
    pub(crate) fn exclusive_personality_blocks(
        &self,
        handler: i32,
        include_exception_edges: bool,
    ) -> HashSet<i32> {
        let mut exclusive: HashSet<i32> = HashSet::new();
        if self.graph.reachable().contains(&handler)
            || !self.graph.reachable_with_exceptions().contains(&handler)
        {
            return exclusive;
        }

        let mut pending: VecDeque<i32> = VecDeque::new();
        exclusive.insert(handler);
        pending.push_back(handler);
        while let Some(current) = pending.pop_front() {
            let Some(node) = self.graph.node(current) else {
                continue;
            };

            // 判定是否为真实 finally 时仅沿普通出边收集，绝不把嵌套 __clang_call_terminate 卷进真实 finally 导致误判；
            // 已确认是纯 personality 处理器（如 __cxa_end_catch）并准备吸收时，一并吸收其独占的嵌套异常落地点（如 terminate pad）。
            let outgoing: Vec<StructuredControlFlowEdge> = if include_exception_edges {
                node.successors().to_vec()
            } else {
                node.normal_successors().to_vec()
            };
            for edge in outgoing {
                let target = edge.target;
                if exclusive.contains(&target)
                    || self.graph.reachable().contains(&target)
                    || !self.graph.reachable_with_exceptions().contains(&target)
                {
                    continue;
                }
                let Some(target_node) = self.graph.node(target) else {
                    continue;
                };

                // 选择子 miss 也会走进这段 resume：有外来普通前驱（或外来异常前驱，当沿异常边吸收时）就停。
                let has_outside_pred = target_node.predecessors().iter().any(|item| {
                    (include_exception_edges || item.kind != StructuredEdgeKind::Exception)
                        && self
                            .graph
                            .reachable_with_exceptions()
                            .contains(&item.source)
                        && !exclusive.contains(&item.source)
                });
                if has_outside_pred {
                    continue;
                }

                exclusive.insert(target);
                pending.push_back(target);
            }
        }

        exclusive
    }

    pub(crate) fn absorb_personality_guard(&mut self, handler: i32, allowed: &IndexSet<i32>) {
        for id in allowed.iter().copied().collect::<Vec<_>>() {
            if self.graph.reachable().contains(&id) {
                continue;
            }
            let Some(node) = self.graph.node(id).cloned() else {
                continue;
            };
            let Some(guard) = Self::exception_edge_of(&node) else {
                continue;
            };
            if self.fold_handler(guard.target) != handler {
                continue;
            }
            self.coverage.cover(&guard);
            self.absorb_trampolines(guard.target, handler);
        }

        for id in self
            .exclusive_personality_blocks(handler, true)
            .into_iter()
            .collect::<Vec<_>>()
        {
            self.absorbed.insert(id);
            let Some(absorbed) = self.graph.node(id).cloned() else {
                continue;
            };

            // 独占段走到共享 resume / 续流的普通边也要记账：块被吸收
            // 之后没人再走这条边，不标就会被覆盖核对当成缺口，
            // 空落地点并进共享 return 的 using / 循环会整份退回 goto。
            for edge in absorbed.successors().iter().cloned().collect::<Vec<_>>() {
                self.coverage.cover(&edge);
            }
        }
    }

    /// 落地点、蹦床与处理器：这些块允许被异常边从区域内指到。
    ///
    /// 归约会反复回溯重试，每次重算要对每条异常边跑一遍 `FoldHandler`，
    /// 在块多的方法上累积成明显开销。图在归约期间不变，算一次存下来。
    pub(crate) fn exception_targets(&mut self) -> IndexSet<i32> {
        if let Some(cached) = &self.exception_targets {
            return cached.iter().copied().collect();
        }

        let mut result: HashSet<i32> = self.handler_blocks();
        for item in self.graph.nodes().values() {
            for edge in item.successors() {
                if edge.kind == StructuredEdgeKind::Exception {
                    result.insert(edge.target);
                }
            }
        }
        self.exception_targets = Some(result.clone());
        result.into_iter().collect()
    }

    /// 从受保护块出发，沿正常控制流收出「受同一处理器保护」的那一段。
    ///
    /// 段里允许夹缝隙块（LSDA 没给它登记调用点，因为它不会抛）——源码里它本来就在
    /// try 内。受别的处理器保护的块、处理器自身、落地点都不收，那是另一个 try。
    ///
    /// 段必须单入口（除首块外每个块的入边都在段内，否则外面的转移要跳进 try，
    /// C# 编不过）、单出口（try 正常结束后只有一个去处，或整段自终结）。
    pub(crate) fn try_collect_guarded_region(
        &mut self,
        entry: i32,
        handler: i32,
        allowed: &IndexSet<i32>,
        loop_ctx: Option<&LoopContext>,
        region: &mut IndexSet<i32>,
        continuation: &mut Option<i32>,
        guard_edges: &mut Vec<StructuredControlFlowEdge>,
    ) -> bool {
        *region = IndexSet::new();
        *continuation = None;
        *guard_edges = Vec::new();

        let handlers = self.handler_blocks();
        // 嵌在这个 try 里的内层 try：受它们保护的块和它们的 catch 臂都在段内（见 NestedHandlers）。
        let nested = self.nested_handlers(handler, allowed);
        // 入口就是循环头、循环里会抛的块全落到这个处理器（或嵌在里面的 try）、处理器不回到循环：这个 try 包着整个循环。
        // NOTE(port): 先克隆 NaturalLoop 再过滤，避免 `filter` 闭包同时借 `&self.analysis`
        // 与 `&mut self.fold_handler` 的双重借用冲突（语义与 C# 一致）。
        let whole_loop_candidate: Option<NaturalLoop> = self.analysis.loops().get(&entry).cloned();
        let whole_loop: Option<NaturalLoop> = whole_loop_candidate.filter(|natural| {
            !natural.nodes.contains(&handler) && natural.nodes.iter().all(|id| allowed.contains(id))
        });
        let whole_loop: Option<NaturalLoop> = match whole_loop {
            Some(natural) => {
                let nodes: Vec<i32> = natural.nodes.iter().copied().collect();
                let all_guarded = nodes.iter().all(|id| {
                    let node = &self.graph.nodes()[id];
                    match Self::exception_edge_of(node) {
                        None => true,
                        Some(thrown) => {
                            let folded = self.fold_handler(thrown.target);
                            folded == handler || nested.contains(&folded)
                        }
                    }
                });
                if all_guarded { Some(natural) } else { None }
            }
            None => None,
        };
        let mut members: HashSet<i32> = HashSet::new();
        let mut guards: Vec<StructuredControlFlowEdge> = Vec::new();
        let mut exits: HashSet<i32> = HashSet::new();
        let mut pending: VecDeque<i32> = VecDeque::new();
        pending.push_back(entry);
        while let Some(current) = pending.pop_front() {
            if !members.insert(current) {
                continue;
            }

            let node = self.graph.nodes()[&current].clone();
            let guard = Self::exception_edge_of(&node);
            if let Some(guard) = &guard {
                if self.fold_handler(guard.target) == handler {
                    guards.push(guard.clone());
                } else if nested.contains(&self.fold_handler(guard.target))
                    && allowed.contains(&guard.target)
                {
                    // 内层 try 的落地点：它的 catch 臂随段一起收，由内层 try 自己归约。
                    pending.push_back(guard.target);
                }
            }

            for edge in node.normal_successors().iter().cloned().collect::<Vec<_>>() {
                if !matches!(
                    edge.kind,
                    StructuredEdgeKind::Direct
                        | StructuredEdgeKind::True
                        | StructuredEdgeKind::False
                        | StructuredEdgeKind::SwitchCase
                        | StructuredEdgeKind::SwitchDefault
                ) {
                    return false;
                }

                let target = edge.target;
                // try 包住整个循环：循环里的块不管受不受保护都在段内，走到不会抛的体尾也还在 try 里。
                if let Some(whole) = &whole_loop
                    && whole.nodes.contains(&target)
                {
                    pending.push_back(target);
                    continue;
                }

                let target_other_handler = match self
                    .graph
                    .nodes()
                    .get(&target)
                    .and_then(|target_node| Self::exception_edge_of(target_node))
                {
                    Some(other) => {
                        let folded = self.fold_handler(other.target);
                        folded != handler && !nested.contains(&folded)
                    }
                    None => false,
                };
                if !allowed.contains(&target)
                    || (handlers.contains(&target)
                        && !nested.contains(&self.fold_handler(target)))
                    || target_other_handler
                    // 回到段外的循环头：这个 try 在循环体里，回边是离开 try，不是段的延续。
                    || (!members.contains(&target) && self.is_back_edge(current, target))
                {
                    // 出段：要么是 try 之后的续流，要么属于别的（并列的）try。
                    exits.insert(target);
                    continue;
                }

                // 段内允许三类块：受同一处理器保护的，受嵌在里面的 try 保护的，以及不会抛但去处仍在段内的
                // 缝隙块（源码里它们本来就在 try 内）。
                let target_has_guard = self
                    .graph
                    .nodes()
                    .get(&target)
                    .is_some_and(|target_node| Self::exception_edge_of(target_node).is_some());
                if !target_has_guard
                    && !self.leads_into_guarded(
                        target,
                        handler,
                        allowed,
                        &handlers,
                        &members,
                        Some(&nested),
                    )
                {
                    exits.insert(target);
                    continue;
                }

                pending.push_back(target);
            }
        }

        if guards.is_empty() {
            self.note_guard_failure(&format!("B{entry}(handler B{handler}) has no protected block"));
            return false;
        }

        if trace_structure() {
            let mut members_sorted: Vec<i32> = members.iter().copied().collect();
            members_sorted.sort_unstable();
            let mut exits_sorted: Vec<i32> = exits.iter().copied().collect();
            exits_sorted.sort_unstable();
            let mut nested_sorted: Vec<i32> = nested.iter().copied().collect();
            nested_sorted.sort_unstable();
            eprintln!(
                "[structure guard-collect] B{entry}(handler B{handler}) wholeLoop={} members=[{}] exits=[{}] nested=[{}]",
                whole_loop.is_some(),
                members_sorted
                    .iter()
                    .map(|id| id.to_string())
                    .collect::<Vec<_>>()
                    .join(","),
                exits_sorted
                    .iter()
                    .map(|id| id.to_string())
                    .collect::<Vec<_>>()
                    .join(","),
                nested_sorted
                    .iter()
                    .map(|id| id.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            );
        }

        // 出口不唯一时按公共后支配点收：`try { switch(x){ case…: work(); break; } }`
        // 里每个 case 做完事各自往外走，那些尾块都不受保护，但它们在 try 内——
        // try 真正的出口是它们汇合之后的那一点。
        // handler / 落地点不是 try 的续流。clang 常给 cleanup 再挂一条普通边，
        // 于是 handler 也在 Reachable 里；若留在出口里，多出口合并会把 catch
        // 分派臂并进 try，报「来自段外的入边」。
        // 唯一出口就是 handler 时不能拿掉——那是落地点和正常续流同一块，
        // 必须拒绝收成 try，见 HandlerSharedWithContinuation。
        let handler_exits: Vec<i32> = exits
            .iter()
            .copied()
            .filter(|id| *id == handler || self.fold_handler(*id) == handler)
            .collect();
        if !handler_exits.is_empty() && exits.len() > handler_exits.len() {
            for catch_block in handler_exits {
                exits.remove(&catch_block);
            }
        }

        if exits.len() > 1 {
            // 自己 return/throw 收尾、再也走不出去的出口不参与汇合。
            // `catch { if (c) { Debug.Log(…); return; } … }` 里那条提前返回和另一条
            // 继续往下的路当然没有公共后支配点，可它并不妨碍这段是单出口——
            // 它压根不出去。要求它跟别人汇到一处，整段就白白退回 goto。
            let mut flowing: Vec<i32> = exits
                .iter()
                .copied()
                .filter(|id| {
                    !self.exit_terminates(*id, handler, allowed, &members)
                        && !(self.is_catch_handler(handler)
                            && Self::is_loop_exit_transfer(*id, loop_ctx))
                })
                .collect();
            // 几个出口各自 return，却共用一段尾巴（foreach 里 `return true` 和走完之后的 `return false` 共用 Dispose）：单看一个有别人跳进来，合起来是封闭的，都不流出去。
            if flowing.len() > 1
                && self.exits_terminate_together(&flowing, handler, allowed, &members)
            {
                flowing.clear();
            }

            let mut merged: Option<i32> = None;
            for exit in &flowing {
                merged = match merged {
                    None => Some(*exit),
                    Some(prev) => self.analysis.nearest_common_post_dominator(prev, *exit),
                };
                if merged.is_none() {
                    let names: Vec<String> = flowing.iter().map(|id| format!("B{id}")).collect();
                    self.note_guard_failure(&format!(
                        "B{entry}(handler B{handler}) exits {} have no common post-dominator",
                        names.join("、")
                    ));
                    return false;
                }
            }

            // 只有一条路流出去时它就是续流，和单出口一样，可以正好是当前区域的边界（循环体里的 try 流到 latch）。
            // 汇合点是大家共用的那段收尾（ReachArm 不把它算进任何一臂）也一样：try 之后接着写它。
            // 几条路都回到所在循环的 continue 落点（try/catch 之后接着下一轮：`do { … try { … } catch { … } } while (!finished)` 穿线后
            // 各 case 直接跳回头）：汇合点就是这段的边界，和单出口流到 latch 同规。
            if flowing.len() > 1
                && let Some(join) = merged
                && !allowed.contains(&join)
                && !self.is_shared_terminating_tail(join)
                && !(loop_ctx.is_some_and(|lp| join == lp.continue_target || join == lp.header))
            {
                self.note_guard_failure(&format!(
                    "B{entry}(handler B{handler}) exit join B{join} is outside the current region"
                ));
                return false;
            }

            // 汇合点之前那些尾块并进段里；它们不受保护，套进 try 不改变行为。
            // BFS 必须在 merged（汇合点）和 handler 处截断，否则会穿过 merged 把续流之后的块一并卷进段内，
            // 随后因「有来自段外 merged 的入边」整段归约失败。
            let mut tail_allowed: IndexSet<i32> = allowed.clone();
            if let Some(stop_at) = merged {
                tail_allowed.shift_remove(&stop_at);
            }
            tail_allowed.shift_remove(&handler);
            let exits_snapshot: Vec<i32> = exits.iter().copied().collect();
            for exit in exits_snapshot {
                let loop_exit =
                    self.is_catch_handler(handler) && Self::is_loop_exit_transfer(exit, loop_ctx);
                if Some(exit) == merged || loop_exit {
                    continue;
                }
                // 自己收尾的臂不带大家共用的那段（别处也跳它），写的时候抄进来。
                let arm = self.reach_arm(exit, &tail_allowed);
                let part: IndexSet<i32> = if flowing.contains(&exit) {
                    arm
                } else {
                    self.private_part(&arm, &members)
                };
                for id in part {
                    if Some(id) == merged || id == handler || self.fold_handler(id) == handler {
                        continue;
                    }
                    members.insert(id);
                }
            }

            if let Some(joined) = merged
                && members.contains(&joined)
            {
                self.note_guard_failure(&format!(
                    "B{entry}(handler B{handler}) join B{joined} lies inside the region"
                ));
                return false;
            }

            if members.contains(&handler) {
                self.note_guard_failure(&format!("B{entry}(handler B{handler}) handler lies inside the region"));
                return false;
            }

            exits.clear();
            if let Some(exit2) = merged {
                exits.insert(exit2);
            }
        }

        *continuation = if exits.len() == 1 {
            exits.iter().copied().next()
        } else {
            None
        };
        if *continuation == Some(handler) || members.contains(&handler) {
            self.note_guard_failure(&format!(
                "B{entry}(handler B{handler}) continuation is the handler itself"
            ));
            return false;
        }

        // using / finally 的短收尾：`if (obj != null) Dispose(); return`。
        // catch 常不走进这颗 if，而是按对象是否为空分别汇入 Dispose 或
        // return 跳板。收集若停在 if 上，终端 catch 会先吞掉共享收尾。
        // 只在「两臂直线汇到出口、且延长后仍单入口」时并进；否则保持
        // 原续流。绝不能因为延长失败而把已经收好的 try 整段作废——
        // 那会把 `try { work(); } if (c) …` 这种后面还有第二入口的 if
        // 打回 goto。2020.3–6000.3 的 using 都是这个形状。
        if let Some(epilogue_exit) = *continuation {
            let mut finally_join: i32 = 0;
            if self.try_absorb_finally_epilogue(
                handler,
                epilogue_exit,
                allowed,
                &mut members,
                &mut finally_join,
            ) {
                *continuation = Some(finally_join);
            }
        }

        // 单入口：除首块外，每个成员来自普通可达集的入边都必须来自段内。
        //
        // 只经异常边到达的前驱是同一 catch 的另一份落地点跳进来——clang 给
        // catch 里的 invoke 再登记调用点，落地点常直跳进已经在段里的清理臂。
        // TryClosedExclusiveRegion 已经按这个认「不是第二入口」；这里对齐，
        // 否则 foreach 的 finally / catch 里 Dispose 永远拼不成内层 try。
        // 那些跳板并进段里，避免 leftover 把整份打回 goto。
        self.absorb_exception_side_entrances(&mut members, handler, entry);

        for member in members.iter().copied().collect::<Vec<_>>() {
            if member == entry || member == handler {
                continue;
            }
            let incoming: Vec<StructuredControlFlowEdge> = self.graph.nodes()[&member]
                .predecessors()
                .iter()
                .filter(|edge| {
                    self.graph
                        .reachable_with_exceptions()
                        .contains(&edge.source)
                })
                .cloned()
                .collect();
            let from_normal: Vec<StructuredControlFlowEdge> = incoming
                .iter()
                .filter(|edge| self.graph.reachable().contains(&edge.source))
                .cloned()
                .collect();
            if incoming.is_empty() {
                self.note_guard_failure(&format!(
                    "B{entry}(handler B{handler}) B{member} has no incoming edges"
                ));
                return false;
            }

            let outside: Vec<&StructuredControlFlowEdge> = from_normal
                .iter()
                .filter(|edge| !members.contains(&edge.source))
                .collect();
            if !outside.is_empty() {
                let texts: Vec<String> = outside
                    .iter()
                    .map(|edge| format!("B{}({:?})", edge.source, edge.kind))
                    .collect();
                self.note_guard_failure(&format!(
                    "B{entry}(handler B{handler}) B{member} has incoming edges from outside the region {}",
                    texts.join("、")
                ));
                return false;
            }
        }

        *region = members.iter().copied().collect();
        *guard_edges = guards;
        true
    }

    /// using / finally 的短收尾：`if (obj != null) Dispose(); return;`。
    /// 一臂可以是空跳过。catch 走进某一臂或 return 跳板，但不一定走进
    /// 这颗 if。if 上若已有段外普通前驱，那是 try 之后的真汇合，不能并。
    /// 延长后仍会引入段外入边时放弃延长，不把整段 try 作废。
    pub(crate) fn try_absorb_finally_epilogue(
        &mut self,
        handler: i32,
        exit: i32,
        allowed: &IndexSet<i32>,
        members: &mut HashSet<i32>,
        join: &mut i32,
    ) -> bool {
        *join = 0;
        // 清理/finally 处理器保护的 try 绝不可把正常路径上的 Dispose() 收尾吸进 try 体：
        // 否则 Dispose() 抛异常时会再次进入 finally 处理器，导致 Dispose() 重复执行两次！
        if self.is_cleanup_handler(handler) {
            return false;
        }

        let if_block = self.follow_empty_payload_hops(exit, allowed);
        let Some(node) = self.graph.node(if_block).cloned() else {
            return false;
        };
        let terminator = StructuredStatementFactory::terminator(&node.block).cloned();
        let branch = match terminator.as_ref().map(|term| &term.kind) {
            Some(SemanticStatementKind::ConditionalBranch {
                true_block,
                false_block,
                ..
            }) => (*true_block, *false_block),
            _ => return false,
        };
        if self.has_reachable_predecessor_outside(if_block, members) {
            return false;
        }

        let left = branch.0;
        let right = branch.1;
        let mut candidate: i32 = 0;
        if !self.try_straight_join(left, right, allowed, &mut candidate)
            || candidate == if_block
            || candidate == handler
            || members.contains(&candidate)
            || (!self.is_exit_like(candidate) && !self.is_terminal_exit(candidate))
            || !self.handler_reaches_any(handler, &[candidate, left, right], allowed)
        {
            return false;
        }

        let mut extra: HashSet<i32> = HashSet::from([exit, if_block]);
        for hop in self.empty_payload_hop_path(exit, if_block, allowed) {
            extra.insert(hop);
        }

        for arm in [left, right] {
            if arm == candidate {
                continue;
            }

            for id in self.straight_path_to(arm, candidate, allowed) {
                if id == candidate || members.contains(&id) || self.handler_blocks().contains(&id) {
                    continue;
                }

                if let Some(other_node) = self.graph.node(id).cloned()
                    && let Some(other) = Self::exception_edge_of(&other_node)
                    && self.fold_handler(other.target) != handler
                {
                    return false;
                }

                extra.insert(id);
            }
        }

        if extra.is_empty() || extra.len() > 12 {
            return false;
        }

        let mut proposed: HashSet<i32> = members.clone();
        proposed.extend(extra.iter().copied());
        if extra
            .iter()
            .any(|id| self.has_reachable_predecessor_outside(*id, &proposed))
        {
            return false;
        }

        for id in extra {
            members.insert(id);
        }

        *join = candidate;
        true
    }

    pub(crate) fn follow_empty_payload_hops(&self, start: i32, allowed: &IndexSet<i32>) -> i32 {
        let mut seen: HashSet<i32> = HashSet::new();
        let mut current = start;
        while seen.insert(current)
            && allowed.contains(&current)
            && self.graph.node(current).is_some()
        {
            let node = &self.graph.nodes()[&current];
            if Self::exception_edge_of(node).is_some()
                || node.normal_successors().len() != 1
                || !StructuredStatementFactory::payload(node).is_empty()
            {
                break;
            }
            current = node.normal_successors()[0].target;
        }
        current
    }

    pub(crate) fn empty_payload_hop_path(
        &self,
        start: i32,
        end: i32,
        allowed: &IndexSet<i32>,
    ) -> Vec<i32> {
        let mut path: Vec<i32> = Vec::new();
        let mut current = start;
        let mut seen: HashSet<i32> = HashSet::new();
        while current != end && seen.insert(current) && allowed.contains(&current) {
            path.push(current);
            let Some(node) = self.graph.node(current) else {
                break;
            };
            if node.normal_successors().len() != 1 {
                break;
            }
            current = node.normal_successors()[0].target;
        }
        path
    }

    pub(crate) fn try_straight_join(
        &self,
        left: i32,
        right: i32,
        allowed: &IndexSet<i32>,
        join: &mut i32,
    ) -> bool {
        *join = 0;
        if left == right {
            *join = left;
            return allowed.contains(join);
        }

        let left_exit = self.unique_straight_exit(left, allowed);
        let right_exit = self.unique_straight_exit(right, allowed);
        if left_exit == Some(right) {
            *join = right;
            return true;
        }

        if right_exit == Some(left) {
            *join = left;
            return true;
        }

        if let Some(shared) = left_exit
            && left_exit == right_exit
            && allowed.contains(&shared)
        {
            *join = shared;
            return true;
        }

        false
    }

    pub(crate) fn unique_straight_exit(&self, start: i32, allowed: &IndexSet<i32>) -> Option<i32> {
        let mut seen: HashSet<i32> = HashSet::new();
        let mut current = start;
        while allowed.contains(&current)
            && self.graph.node(current).is_some()
            && seen.insert(current)
        {
            let node = &self.graph.nodes()[&current];
            let mut forwards: Vec<i32> = Vec::new();
            for edge in node.normal_successors() {
                let target = edge.target;
                let dominated = self
                    .analysis
                    .dominators()
                    .get(&current)
                    .is_some_and(|doms| doms.contains(&target));
                if allowed.contains(&target) && !dominated && !forwards.contains(&target) {
                    forwards.push(target);
                }
            }
            if forwards.len() != 1 {
                return if forwards.is_empty() {
                    Some(current)
                } else {
                    None
                };
            }
            current = forwards[0];
        }

        if seen.contains(&current) {
            None
        } else {
            Some(current)
        }
    }

    pub(crate) fn straight_path_to(
        &self,
        start: i32,
        stop: i32,
        allowed: &IndexSet<i32>,
    ) -> Vec<i32> {
        let mut path: Vec<i32> = Vec::new();
        let mut current = start;
        let mut seen: HashSet<i32> = HashSet::new();
        while current != stop && seen.insert(current) && allowed.contains(&current) {
            path.push(current);
            let Some(node) = self.graph.node(current) else {
                break;
            };
            let mut forwards: Vec<i32> = Vec::new();
            for edge in node.normal_successors() {
                if allowed.contains(&edge.target) && !forwards.contains(&edge.target) {
                    forwards.push(edge.target);
                }
            }
            if forwards.len() != 1 {
                break;
            }
            current = forwards[0];
        }
        path
    }

    pub(crate) fn handler_reaches_any(
        &self,
        handler: i32,
        targets: &[i32],
        allowed: &IndexSet<i32>,
    ) -> bool {
        let want: HashSet<i32> = targets.iter().copied().collect();
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: VecDeque<i32> = VecDeque::new();
        pending.push_back(handler);
        while let Some(current) = pending.pop_front() {
            if !seen.insert(current) || !allowed.contains(&current) {
                continue;
            }

            if want.contains(&current) {
                return true;
            }

            let Some(node) = self.graph.node(current) else {
                continue;
            };

            for edge in node.normal_successors() {
                pending.push_back(edge.target);
            }
        }

        false
    }

    /// 把只经异常边到达、并且只走进本段的落地点并进段。
    /// 它们不是第二入口；不并的话会变成 leftover，整份退回 goto。
    /// 处理器本身不能并进来。
    ///
    /// 只跟异常边或空转发蹦床。选择子另一臂也是异常侧，但沿普通边走进
    /// 共享 cleanup；并进去会把整条分派臂吞进内层 try，从副本入口起跳，
    /// 臂前缀 leftover。2020.3–6000.3 的 personality 选择子都是这个形状。
    pub(crate) fn absorb_exception_side_entrances(
        &mut self,
        members: &mut HashSet<i32>,
        handler: i32,
        entry: i32,
    ) {
        let mut changed = true;
        while changed {
            changed = false;
            for member in members.iter().copied().collect::<Vec<_>>() {
                let Some(node) = self.graph.node(member).cloned() else {
                    continue;
                };
                for edge in node.predecessors().iter().cloned().collect::<Vec<_>>() {
                    let pred = edge.source;
                    if pred == handler
                        || pred == entry
                        || members.contains(&pred)
                        || !self.graph.reachable_with_exceptions().contains(&pred)
                        || self.graph.reachable().contains(&pred)
                        || (edge.kind != StructuredEdgeKind::Exception
                            && !self.is_empty_landing_hop(pred))
                        || self.is_normal_predecessor_of(pred, entry)
                        || self.has_reachable_predecessor_outside(pred, members)
                        || !self.enters_only_into_region(pred, members, handler)
                    {
                        continue;
                    }

                    members.insert(pred);
                    changed = true;
                }
            }
        }
    }

    /// catch 臂里内层 try 的入口常有普通前驱（begin_catch、选择子之后的第一块）。
    /// 那是臂的前缀，不是落地点。并进体内后归约从入口起跳，前缀变成 leftover。
    pub(crate) fn is_normal_predecessor_of(&self, pred: i32, entry: i32) -> bool {
        self.graph.node(entry).is_some_and(|node| {
            node.predecessors()
                .iter()
                .any(|edge| edge.source == pred && edge.kind != StructuredEdgeKind::Exception)
        })
    }

    /// 落地点若有来自普通可达、且不在本段里的前驱，那是外层 try 体的 landing，
    /// 不能并进内层 catch。本段里的 invoke（含 catch 内又登记的调用点）指向
    /// 这块 landing 则正好相反：它属于本段，前驱在 members 里。
    pub(crate) fn has_reachable_predecessor_outside(
        &self,
        id: i32,
        members: &HashSet<i32>,
    ) -> bool {
        self.graph.node(id).is_some_and(|node| {
            node.predecessors().iter().any(|edge| {
                self.graph.reachable().contains(&edge.source) && !members.contains(&edge.source)
            })
        })
    }

    /// 落地点沿普通边走进已经收进 try 体的那一块。那是同一段 cleanup，不是
    /// 第二条续流；catch 臂收到汇入点为止即可。
    pub(crate) fn handler_join_into_region(
        &self,
        handler: i32,
        region: &IndexSet<i32>,
    ) -> Option<i32> {
        if !self.graph.node(handler).is_some() {
            return None;
        }

        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: VecDeque<i32> = VecDeque::new();
        let mut hits: HashSet<i32> = HashSet::new();
        pending.push_back(handler);
        while let Some(id) = pending.pop_front() {
            if !seen.insert(id) {
                continue;
            }

            if id != handler && region.contains(&id) {
                hits.insert(id);
                continue;
            }

            // 走出异常侧进到普通可达、且不在本段里的块：那是 try 之后的续流，
            // 由前面 TryArm(handler, continuation) 负责，这里不再当中段汇入。
            if id != handler && self.graph.reachable().contains(&id) {
                return None;
            }

            let Some(node) = self.graph.node(id) else {
                continue;
            };

            for edge in node.normal_successors() {
                pending.push_back(edge.target);
            }
        }

        if hits.len() == 1 {
            return hits.iter().copied().next();
        }

        if hits.len() < 2 {
            return None;
        }

        let mut join: Option<i32> = None;
        for hit in hits {
            join = match join {
                None => Some(hit),
                Some(prev) => self.analysis.nearest_common_post_dominator(prev, hit),
            };
            if join.is_none() || !join.is_some_and(|j| region.contains(&j)) {
                return None;
            }
        }

        join
    }

    pub(crate) fn enters_only_into_region(
        &self,
        id: i32,
        members: &HashSet<i32>,
        handler: i32,
    ) -> bool {
        let Some(node) = self.graph.node(id) else {
            return false;
        };

        let successors = node.normal_successors();
        !successors.is_empty()
            && successors
                .iter()
                .all(|edge| members.contains(&edge.target) || edge.target == handler)
    }

    /// 这条边去的是所在循环的出口（主出口或多出口循环的次要出口）：try 体里写成 break / goto，
    /// 出口那段代码在循环之后写，不并进 try，也不必和 try 的其他出口汇合。
    pub(crate) fn is_loop_exit_transfer(target: i32, loop_ctx: Option<&LoopContext>) -> bool {
        match loop_ctx {
            Some(lp) => {
                target == lp.continue_target
                    || (lp.exit != lp.header
                        && (target == lp.exit
                            || lp
                                .extra_exits
                                .as_ref()
                                .is_some_and(|extra| extra.contains(&target))))
            }
            None => false,
        }
    }

    /// 段的正常出口只有续流，其余离开都进本 try 的 catch / 落地点。
    /// clang 把一臂收尾做成直跳 landing 时，续流后支配不了入口，但形状仍是一个 try。
    pub(crate) fn region_leaves_only_via_exit_or_catch(
        &mut self,
        region: &IndexSet<i32>,
        exit: i32,
        handler: i32,
        loop_ctx: Option<&LoopContext>,
    ) -> bool {
        for id in region.iter().copied().collect::<Vec<_>>() {
            let Some(node) = self.graph.node(id).cloned() else {
                return false;
            };

            for edge in node.successors().iter().cloned().collect::<Vec<_>>() {
                let target = edge.target;
                let terminating_tail_ok = if edge.kind != StructuredEdgeKind::Exception {
                    if self.is_catch_handler(handler) {
                        let mut tail: HashSet<i32> = HashSet::new();
                        self.try_collect_terminating_region(target, &mut tail)
                            && !tail
                                .iter()
                                .any(|block| self.throws_past_handler(*block, handler))
                    } else {
                        self.is_terminal_exit(target)
                    }
                } else {
                    false
                };
                if region.contains(&target)
                    || target == exit
                    || target == handler
                    || self.fold_handler(target) == handler
                    // 收进来的提前出口上那份 finally 体还在外层 try 里：它抛出来落到外层的处理器，不是这一段的第二个出口。
                    || (edge.kind == StructuredEdgeKind::Exception
                        && self.is_enclosing_guard_of_cleanup(&edge, handler))
                    // 去所在循环的出口：try 体里写成 break / goto，代码在循环之后，不是第二条续流。
                    || (self.is_catch_handler(handler)
                        && Self::is_loop_exit_transfer(target, loop_ctx))
                    // 段里自己 return 收尾：try 里的 return 不是第二条续流。收尾可以是一小段（读出返回值、写回字段再 return）；
                    // 里面不能有不受这个处理器保护却会抛的调用——那段在源码里在 try 外，抛出来不归这个 catch。
                    || terminating_tail_ok
                {
                    continue;
                }

                return false;
            }
        }

        true
    }

    /// 这个出口自己 return/throw 收尾：从它出发能走到的块全留在这一段里，没有一条边
    /// 通向别处。这样的分支不需要和 try 的其他出口汇合，直接并进受保护段即可。
    ///
    /// 段里若混进受别的处理器保护的块，那是另一个 try 的地盘，不能一并收走。
    pub(crate) fn exit_terminates(
        &mut self,
        id: i32,
        handler: i32,
        allowed: &IndexSet<i32>,
        members: &HashSet<i32>,
    ) -> bool {
        let reach = self.reach_arm(id, allowed);
        if reach.is_empty() {
            // 出口在当前区域之外（try 在循环体里，`return` / 不返回的抛出在循环外）：它自己只以 return / throw 收尾、
            // 不回到任何地方时，也是自己收尾，写的时候抄进来。以前一律算流出去，和回到环头那条凑不出公共后支配点，
            // `do { try { … if (t == EndArray) return list; … } catch { … } } while (…)` 整段退回显式控制流（Newtonsoft PopulateList）。
            if self.is_catch_handler(handler) {
                let mut tail: HashSet<i32> = HashSet::new();
                if self.try_collect_terminating_region(id, &mut tail)
                    && !tail
                        .iter()
                        .any(|block| self.throws_past_handler(*block, handler))
                {
                    return true;
                }
            }

            Self::trace_exit(id, "arm is empty (outside current region)");
            return false;
        }

        let region = self.private_part(&reach, members);
        for block in region.iter().copied().collect::<Vec<_>>() {
            let node = self.graph.nodes()[&block].clone();
            if let Some(guard) = Self::exception_edge_of(&node) {
                let folded = self.fold_handler(guard.target);
                if folded != handler && !self.is_enclosing_guard_of_cleanup(&guard, handler) {
                    Self::trace_exit(id, &format!("B{block} is protected by another handler B{}", guard.target));
                    return false;
                }
            }

            if self.throws_past_handler(block, handler) {
                Self::trace_exit(id, &format!("B{block} has a throwing call not protected by this handler"));
                return false;
            }

            // 出到当前区域之外的 return（try 在循环体里，return 块在循环外）也是自己收尾；大家共用的那段收尾同样抄得进来。
            let flows_out = node.normal_successors().iter().any(|edge| {
                !region.contains(&edge.target)
                    && !self.is_terminal_exit(edge.target)
                    && !self.is_shared_terminating_tail(edge.target)
                    && !self.is_shared_return_clause(edge.target)
            });
            if flows_out {
                let targets: Vec<String> = node
                    .normal_successors()
                    .iter()
                    .filter(|edge| !region.contains(&edge.target))
                    .map(|edge| format!("B{}", edge.target))
                    .collect();
                Self::trace_exit(id, &format!("B{block} flows to {}", targets.join(",")));
                return false;
            }

            // 段外还有人跳进来，那它是大家共用的出口，不是这个 try 的私有尾巴。
            // il2cpp 把方法里所有 return 并到同一块，那块就长这样。
            let has_outside_pred = node.predecessors().iter().any(|edge| {
                !region.contains(&edge.source)
                    && !members.contains(&edge.source)
                    && self
                        .graph
                        .reachable_with_exceptions()
                        .contains(&edge.source)
            });
            if has_outside_pred {
                Self::trace_exit(id, &format!("B{block} has an edge from outside the region"));
                return false;
            }
        }

        true
    }

    pub(crate) fn trace_exit(exit: i32, why: &str) {
        if trace_structure() {
            eprintln!("[structure exit] B{exit} is not self-closing: {why}");
        }
    }

    /// 这块抛出来不会落到 `handler`：受别的处理器保护，或者不受任何保护却有调用 / throw。
    /// LSDA 按调用点精确登记，源码 try 里每个会抛的调用都挂着它的落地点；不挂的那些在源码里就在 try 外
    /// （clang 把 `finished = true; break;` 之后的 `OnDeserialized(…); return list;`、`if (!finished) Throw…()` 直接穿到了 try 里的条件后面）。
    /// 把它们写进 try 体，它们抛的异常就会被这个 catch 接住——行为变了。只读字段 / 局部、赋值、return 不会抛，可以写进去。
    pub(crate) fn throws_past_handler(&mut self, block: i32, handler: i32) -> bool {
        let node = self.graph.nodes()[&block].clone();
        if let Some(guard) = Self::exception_edge_of(&node) {
            return self.fold_handler(guard.target) != handler
                && !self.is_enclosing_guard_of_cleanup(&guard, handler);
        }

        // 处理器独占的那段每条路都以再抛收尾：finally / using / foreach / lock 的清理（跑完自己那份 finally 体再抛）。
        // 出口路上不挂落地点的调用正是 finally 体在正常路径上的那份（`Dispose(); return y;`），随出口收进来，
        // 之后按 finally 认回；拒掉它，带提前 return 的 foreach / lock 就整段退回显式控制流。
        if self.is_cleanup_handler(handler) {
            return false;
        }

        node.block.statements.iter().any(|statement| {
            matches!(statement.kind, SemanticStatementKind::Throw { .. })
                || khymics_core::ir::SemanticExpressionWalk::roots(statement)
                    .iter()
                    .flat_map(|root| khymics_core::ir::SemanticExpressionWalk::all(Some(root)))
                    .any(|expression| {
                        matches!(
                            expression.kind,
                            SemanticExpressionKind::Call { .. }
                                | SemanticExpressionKind::NewObject { .. }
                                | SemanticExpressionKind::NewArray { .. }
                        ) || matches!(
                            &expression.kind,
                            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                                if name.starts_with("call.")
                        )
                    })
        })
    }

    /// 嵌在外层 try 里的 finally（using / foreach / lock 的清理）：它的提前出口上那份 finally 体还在外层 try 里，
    /// 挂的是外层的落地点（`foreach (a) foreach (b) if (x) return;` 的 `b.Dispose()` 受 a 的处理器保护）。
    /// 这不是「别的 try 的地盘」——外层正在归约、这个 try 整个在它的体里，出口臂随这个 try 收进去，仍然在外层 try 里面。
    /// 只对清理处理器放宽：真 catch 的出口上受别处保护的调用写进 try 体会被这个 catch 接住。
    pub(crate) fn is_enclosing_guard_of_cleanup(
        &mut self,
        guard: &StructuredControlFlowEdge,
        handler: i32,
    ) -> bool {
        if !self.is_cleanup_handler(handler) {
            return false;
        }
        let folded = self.fold_handler(guard.target);
        self.in_flight_handlers.contains(&folded)
    }

    /// 出口臂里这个 try 私有的部分：去掉段外也跳的那段共用收尾（return / 小尾巴，写的时候抄）。
    pub(crate) fn private_part(
        &mut self,
        reach: &IndexSet<i32>,
        members: &HashSet<i32>,
    ) -> IndexSet<i32> {
        let mut shared: HashSet<i32> = HashSet::new();
        for id in reach.iter().copied().collect::<Vec<_>>() {
            let has_outside_pred = self.graph.nodes()[&id].predecessors().iter().any(|edge| {
                !reach.contains(&edge.source)
                    && !members.contains(&edge.source)
                    && self
                        .graph
                        .reachable_with_exceptions()
                        .contains(&edge.source)
            });
            let exit_like_ok = (self.is_exit_like(id) && self.may_copy_exit(id))
                || self.is_shared_terminating_tail(id)
                || self.is_shared_return_clause(id);
            if has_outside_pred && exit_like_ok {
                let mut tail: HashSet<i32> = HashSet::new();
                if self.try_collect_terminating_region(id, &mut tail) {
                    shared.extend(tail);
                }
            }
        }

        if shared.is_empty() {
            reach.clone()
        } else {
            reach
                .iter()
                .copied()
                .filter(|id| !shared.contains(id))
                .collect()
        }
    }

    pub(crate) fn exits_terminate_together(
        &mut self,
        exits: &[i32],
        handler: i32,
        allowed: &IndexSet<i32>,
        members: &HashSet<i32>,
    ) -> bool {
        let mut region: HashSet<i32> = HashSet::new();
        for exit in exits {
            let arm = self.reach_arm(*exit, allowed);
            if arm.is_empty() {
                return false;
            }

            region.extend(arm);
        }

        for block in &region {
            let guard_edge = Self::exception_edge_of(&self.graph.nodes()[block]);
            let guard_bad =
                guard_edge.is_some_and(|guard| self.fold_handler(guard.target) != handler);
            let node = &self.graph.nodes()[block];
            if guard_bad
                || node.normal_successors().iter().any(|edge| {
                    !region.contains(&edge.target) && !self.is_terminal_exit(edge.target)
                })
                || node.predecessors().iter().any(|edge| {
                    !region.contains(&edge.source)
                        && !members.contains(&edge.source)
                        && self
                            .graph
                            .reachable_with_exceptions()
                            .contains(&edge.source)
                })
            {
                return false;
            }
        }

        true
    }

    /// 缝隙块：自己不受保护（LSDA 没给它登记调用点，因为它不会抛），但顺着正常控制流
    /// 还能走到受同一处理器保护的块。把它收进 try 不改变行为，源码里它本来也在 try 内。
    ///
    /// 沿链往下找而不是只看一跳：`try { switch(x){ case 0: goto L; } }` 里
    /// case 臂可能先经过几个空跳板才到真正的调用块。
    pub(crate) fn leads_into_guarded(
        &mut self,
        id: i32,
        handler: i32,
        allowed: &IndexSet<i32>,
        handlers: &HashSet<i32>,
        members: &HashSet<i32>,
        nested: Option<&HashSet<i32>>,
    ) -> bool {
        // 内层 try 的处理器自己就在段里：它的 catch 臂开头常是一颗不会抛的判空（`if (e != null) e.Dispose(); throw;`，
        // 判空那块没有异常边），顺着它走到受外层保护的 Dispose / 再抛，和别的缝隙块一样。
        let foreign = |this: &mut Self, block: i32| -> bool {
            handlers.contains(&block)
                && !nested.is_some_and(|set| set.contains(&this.fold_handler(block)))
        };
        if foreign(self, id) || !allowed.contains(&id) {
            return false;
        }

        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: VecDeque<i32> = VecDeque::new();
        pending.push_back(id);
        while let Some(current) = pending.pop_front() {
            if !seen.insert(current)
                || seen.len() > Self::MAXIMUM_GAP_LOOKAHEAD
                || !allowed.contains(&current)
                || foreign(self, current)
            {
                continue;
            }

            if let Some(node) = self.graph.node(current).cloned()
                && let Some(guard) = Self::exception_edge_of(&node)
            {
                let folded = self.fold_handler(guard.target);
                if folded == handler || nested.is_some_and(|set| set.contains(&folded)) {
                    return true;
                }
            }

            let Some(node) = self.graph.node(current) else {
                continue;
            };
            for edge in node.normal_successors().iter().cloned().collect::<Vec<_>>() {
                // 顺着回边绕到下一圈的 try 不算「还在这个 try 里」：循环体里的两段 lock 落地点并在同一处时，尾块会被当成缝隙块一路收到循环头。
                // 循环头已经在段里时循环整个在 try 里（using 里的 for），回边就是段内的路。
                if !self.is_back_edge(current, edge.target) || members.contains(&edge.target) {
                    pending.push_back(edge.target);
                }
            }
        }

        false
    }

    pub(crate) fn is_back_edge(&self, source: i32, target: i32) -> bool {
        self.analysis
            .loops()
            .get(&target)
            .is_some_and(|natural| natural.nodes.contains(&source))
    }

    pub(crate) const MAXIMUM_GAP_LOOKAHEAD: usize = 24;

    /// 嵌在 `handler` 那个 try 里的内层处理器：它自己的 catch 臂（只经异常边可达的那部分）里有块受
    /// handler、或受已认定嵌在里面的处理器保护——内层 catch 的清理 / 再抛还在外层 try 里。2021+ 的 FinallyHelper
    /// （using / foreach 的 Dispose：catch 里存下异常、跑自己那份 finally、再抛）与源码的嵌套 try/catch 都是这个形状：
    /// 内层 catch 的调用登记给外层落地点。只看 catch 臂自己的块：catch 汇回正常流以后碰到的受保护块（循环里先后两个 try）
    /// 不算——那是并列的 try。
    pub(crate) fn nested_handlers(
        &mut self,
        handler: i32,
        allowed: &IndexSet<i32>,
    ) -> HashSet<i32> {
        // NOTE(port): 命令式展开 C# 的 Select/Where 链，避免 map/filter 闭包
        // 对 self 的可变/不可变双重借用。
        let mut candidates: HashSet<i32> = HashSet::new();
        for block in self.handler_blocks() {
            let folded = self.fold_handler(block);
            if folded != handler
                && allowed.contains(&folded)
                && !self.graph.reachable().contains(&folded)
            {
                candidates.insert(folded);
            }
        }
        let mut nested: HashSet<i32> = HashSet::new();
        let mut changed = true;
        while changed {
            changed = false;
            for inner in candidates.iter().copied().collect::<Vec<_>>() {
                if !nested.contains(&inner)
                    && self.catch_arm_guarded_by(inner, allowed, handler, &nested)
                {
                    nested.insert(inner);
                    changed = true;
                }
            }
        }

        nested
    }

    /// C# `CatchArmGuardedBy(start, allowed, Func<int,bool> outer)`：`outer` 在 Rust 侧
    /// 展开为「== handler 或在 nested 里」的内联判据（见 `nested_handlers`）。
    pub(crate) fn catch_arm_guarded_by(
        &self,
        start: i32,
        allowed: &IndexSet<i32>,
        handler: i32,
        nested: &HashSet<i32>,
    ) -> bool {
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: VecDeque<i32> = VecDeque::new();
        pending.push_back(start);
        while let Some(current) = pending.pop_front() {
            if !seen.insert(current)
                || seen.len() > Self::MAXIMUM_GAP_LOOKAHEAD
                || !allowed.contains(&current)
                || self.graph.reachable().contains(&current)
            {
                continue;
            }

            let node = &self.graph.nodes()[&current];
            if let Some(guard) = Self::exception_edge_of(node) {
                // FoldHandler 需可变借用：在此直接内联缓存读取（见 fold_handler）。
                let folded = self.fold_handler_cached(guard.target);
                if folded == handler || nested.contains(&folded) {
                    return true;
                }
            }

            for edge in node.normal_successors() {
                pending.push_back(edge.target);
            }
        }

        false
    }

    pub(crate) fn exception_edge_of(node: &ControlFlowNode) -> Option<StructuredControlFlowEdge> {
        node.successors()
            .iter()
            .find(|edge| edge.kind == StructuredEdgeKind::Exception)
            .cloned()
    }

    /// `FoldHandler` 的只读缓存面：`catch_arm_guarded_by` 以 `&self` 穿线调用时用；
    /// 未命中时现算现存需要 `&mut`，故此处只读缓存、未命中退化为直接目标
    /// （NOTE(port)：与 C# 在闭包里调用 FoldHandler 的独占性差异——缓存未建立
    /// 的处理器可能漏判；`nested_handlers` 调用前已大致预热，代价仅限嵌套判定）。
    pub(crate) fn fold_handler_cached(&self, handler: i32) -> i32 {
        self.folded_handlers
            .get(&handler)
            .copied()
            .unwrap_or(handler)
    }

    pub(crate) fn guarded_entries_contains(&mut self, id: i32) -> bool {
        self.guarded_entries().contains_key(&id)
    }

    /// 受保护区域的入口块到它的处理器。
    ///
    /// 一个源码 `try` 里的每次调用都会在 LSDA 里登记一个调用点，落地点各是一个
    /// 蹦床，折叠后指向同一个处理器。所以「受同一处理器保护的那组块」就是一个 try 的
    /// 范围，而 try 的入口是支配这组块的那个块——它自己往往并不受保护
    /// （`try { switch(x){…} }` 里就是那个 switch 块）。
    ///
    /// 取交集里最深的支配者：那是离这组块最近、仍支配它们全部的块。
    pub(crate) fn guarded_entries(&mut self) -> IndexMap<i32, i32> {
        if let Some(cached) = &self.guarded_entries {
            return cached.clone();
        }

        let mut by_handler: IndexMap<i32, Vec<i32>> = IndexMap::new();
        for node in self.graph.nodes().values().cloned().collect::<Vec<_>>() {
            let Some(edge) = Self::exception_edge_of(&node) else {
                continue;
            };

            let handler = self.fold_handler(edge.target);
            by_handler.entry(handler).or_default().push(node.block.id);
        }

        let mut entries: IndexMap<i32, i32> = IndexMap::new();
        for (handler, sources) in by_handler {
            // 只用正常可达的受保护块来定入口。catch 内部的调用也会登记调用点，
            // 那些块只经异常边到达、没有支配信息，而且本来就属于 catch 不属于 try——
            // 跳过它们，不能因此把整组作废。
            let mut common: Option<IndexSet<i32>> = None;
            for source in &sources {
                let Some(dominators) = self.analysis.dominators().get(source) else {
                    continue;
                };

                common = Some(match common {
                    None => dominators.clone(),
                    Some(existing) => existing.intersection(dominators).copied().collect(),
                });
            }

            let Some(common) = common else {
                continue;
            };
            if common.is_empty() {
                continue;
            }

            // 支配集越大的块位置越深：它被更多块支配。
            let mut entry = common
                .iter()
                .copied()
                .max_by_key(|id| self.analysis.dominators()[id].len())
                .expect("common non-empty");
            entry = self.lift_guarded_entry_along_empty_hops(entry, handler, &common);
            if entry == handler {
                continue;
            }

            // 支配分析若把异常侧也算进去，公共支配者会落到外层 LSDA
            // 选择子上。那是 catch 入口，不是这段 nested invoke 的 try。
            // 用它当入口会把选择子收成 try，匹配臂被排除，分派切不开。
            // 2020.3–6000.3 都是 catch (Il2CppExceptionWrapper&)，clang
            // 给 catch 里的 Dispose / end_catch 再登记调用点，形状与版本无关。
            let landing = self.landing_pads();
            if !self.graph.reachable().contains(&entry) && landing.contains(&entry) {
                for source in &sources {
                    if *source != handler && !landing.contains(source) {
                        entries.insert(*source, handler);
                    }
                }
                continue;
            }

            entries.insert(entry, handler);
        }

        self.guarded_entries = Some(entries.clone());
        entries
    }

    pub(crate) const MAXIMUM_GUARDED_ENTRY_HOPS: usize = 8;

    /// foreach / while 的 try 常包住整个循环，但第一处受保护调用在头后面：
    /// 循环头是空跳板，continue 也跳到这块。入口若停在调用块，空跳板变成
    /// 「段外 Direct 入边」，整段 try 作废。沿仍支配所有调用点的空跳板往前抬。
    pub(crate) fn lift_guarded_entry_along_empty_hops(
        &mut self,
        mut entry: i32,
        handler: i32,
        common: &IndexSet<i32>,
    ) -> i32 {
        for _hops in 0..Self::MAXIMUM_GUARDED_ENTRY_HOPS {
            let Some(node) = self.graph.node(entry).cloned() else {
                break;
            };

            let mut predecessors: Vec<i32> = Vec::new();
            for edge in node.predecessors() {
                if edge.kind != StructuredEdgeKind::Exception
                    && self.graph.reachable().contains(&edge.source)
                    && !predecessors.contains(&edge.source)
                {
                    predecessors.push(edge.source);
                }
            }
            if predecessors.len() != 1 {
                break;
            }

            let pred = predecessors[0];
            if pred == handler || pred == entry || !common.contains(&pred) {
                break;
            }
            let Some(pred_node) = self.graph.node(pred).cloned() else {
                break;
            };
            if pred_node.normal_successors().len() != 1
                || pred_node.normal_successors()[0].target != entry
                || Self::exception_edge_of(&pred_node).is_some()
                || (!StructuredStatementFactory::payload(&pred_node).is_empty()
                    && !self.is_copy_only_loop_head_of(pred, &pred_node, handler))
            {
                break;
            }

            entry = pred;
        }

        entry
    }

    /// 循环头只有寄存器拷贝（`x19 = enumerator`，不会抛，LSDA 不给它登记调用点）、紧接着才是受保护的调用：
    /// 循环里会抛的块全落到这个处理器、处理器不回到循环时，try 包着整个循环，入口就是这个循环头——停在调用块上
    /// try 就被拆进循环体里，循环后面那份 F 对不上，留成 catch + 再抛。循环头里是别的语句、或处理器回到循环（体里的 try/catch）的不抬。
    pub(crate) fn is_copy_only_loop_head_of(
        &mut self,
        head: i32,
        node: &ControlFlowNode,
        handler: i32,
    ) -> bool {
        let Some(natural) = self.analysis.loops().get(&head).cloned() else {
            return false;
        };
        if natural.nodes.contains(&handler) {
            return false;
        }
        let all_guarded = natural.nodes.iter().all(|id| {
            let Some(member) = self.graph.node(*id) else {
                return true;
            };
            match Self::exception_edge_of(member) {
                None => true,
                Some(thrown) => self.fold_handler(thrown.target) == handler,
            }
        });
        all_guarded
            && StructuredStatementFactory::payload(node)
                .iter()
                .all(|statement| {
                    matches!(
                        statement,
                        StructuredStatement::Semantic { statement, .. }
                            if matches!(
                                &statement.kind,
                                SemanticStatementKind::Assign { target, value }
                                    if matches!(target.kind, SemanticExpressionKind::Local { .. })
                                        && matches!(
                                            value.kind,
                                            SemanticExpressionKind::Local { .. }
                                                | SemanticExpressionKind::Constant { .. }
                                                | SemanticExpressionKind::Parameter { .. }
                                        )
                            )
                    )
                })
    }

    /// 落地点沿「纯转发块」折到真正的处理器：编译器逐 invoke 发的蹦床往往只有一条
    /// 跳往公共处理器的分支。不折，同一个源码 try 的各块就永远合不成一段。
    pub(crate) fn fold_handler(&mut self, handler: i32) -> i32 {
        if let Some(cached) = self.folded_handlers.get(&handler).copied() {
            return cached;
        }

        let folded = self.fold_handler_core(handler);
        self.folded_handlers.insert(handler, folded);
        folded
    }

    pub(crate) fn fold_handler_core(&mut self, handler: i32) -> i32 {
        let mut visited: HashSet<i32> = HashSet::new();
        let mut current = handler;
        while visited.insert(current) {
            let Some(node) = self.graph.node(current).cloned() else {
                break;
            };
            if Self::exception_edge_of(&node).is_some() {
                break;
            }
            let branch_target =
                match StructuredStatementFactory::terminator(&node.block).map(|term| &term.kind) {
                    Some(SemanticStatementKind::Branch { target_block }) => *target_block,
                    _ => break,
                };

            // catch 体里的调用抛出时的落地点常只做一句 __cxa_end_catch 就转给外层落地点：也是转发。
            let payload = StructuredStatementFactory::payload(&node);
            if !payload.is_empty()
                && !self.is_shared_catch_prologue(current, branch_target)
                && !(
                    self.landing_pads().contains(&branch_target)
                        && payload.iter().all(|statement| {
                            matches!(statement, StructuredStatement::Semantic { statement, .. } if structured_cxx_personality_is_personality_residue(statement) && !structured_cxx_personality_contains_begin_catch(statement))
                        })
                )
            {
                break;
            }

            // 空落地点常直跳到 try 之后的续流（方法共享 return、循环假边）。
            // 那是正常控制流上的汇合，不是 catch 体。折过去的话 handler 变成续流，
            // TryCollectGuardedRegion 会报「段的续流就是 handler」，整段 try 作废。
            // 只沿异常侧的纯转发走；判据看可达性，跟 Unity / metadata 版本无关。
            if self.graph.reachable().contains(&branch_target)
                && !self.landing_pads().contains(&branch_target)
            {
                break;
            }

            current = branch_target;
        }

        current
    }

    /// 异常边直接指向的块。
    pub(crate) fn landing_pads(&mut self) -> HashSet<i32> {
        if let Some(cached) = &self.landing_pads {
            return cached.clone();
        }
        let mut result: HashSet<i32> = HashSet::new();
        for node in self.graph.nodes().values() {
            for edge in node.successors() {
                if edge.kind == StructuredEdgeKind::Exception {
                    result.insert(edge.target);
                }
            }
        }
        self.landing_pads = Some(result.clone());
        result
    }

    /// 源码里的一个 `catch` 在机器码里有几份落地点：clang 给每条 invoke 各发一个，
    /// 各自把异常对象解包到同一个位置，再汇到公共的类型匹配块。
    ///
    /// 两种序言都要折到类型匹配：
    /// 多调用点时，几份落地点的普通前驱全是 pad，汇到同一块；
    /// 单调用点（foreach 里 MoveNext / Current 各登记一次，其中一次先空跳再拷选择子）
    /// 是 `pad → 只从 pad 进来的赋值块 → if (type)`。原先只认第一种，
    /// 第二种会把同一个 try 拆成两个 handler，段外入边把整份打回 goto。
    ///
    /// 只沿异常侧走：序言和目标都不能普通可达，免得折进续流。
    /// 判据看边和可达性，跟 Unity / metadata 版本无关。
    pub(crate) fn is_shared_catch_prologue(&mut self, from: i32, target: i32) -> bool {
        if self.graph.reachable().contains(&from) || self.graph.reachable().contains(&target) {
            return false;
        }
        let Some(target_node) = self.graph.node(target).cloned() else {
            return false;
        };

        let mut target_incoming: Vec<i32> = Vec::new();
        for edge in target_node.predecessors() {
            if edge.kind != StructuredEdgeKind::Exception && !target_incoming.contains(&edge.source)
            {
                target_incoming.push(edge.source);
            }
        }
        let landing = self.landing_pads();
        if target_incoming.len() > 1
            && target_incoming
                .iter()
                .all(|source| landing.contains(source))
        {
            return true;
        }

        self.is_landing_side_prologue(from) && Self::is_catch_type_dispatch(&target_node)
    }

    pub(crate) fn is_landing_side_prologue(&mut self, id: i32) -> bool {
        if self.graph.reachable().contains(&id) {
            return false;
        }
        let Some(node) = self.graph.node(id).cloned() else {
            return false;
        };

        let landing = self.landing_pads();
        if landing.contains(&id) {
            return true;
        }

        let mut incoming: Vec<i32> = Vec::new();
        for edge in node.predecessors() {
            if edge.kind != StructuredEdgeKind::Exception
                && self
                    .graph
                    .reachable_with_exceptions()
                    .contains(&edge.source)
                && !incoming.contains(&edge.source)
            {
                incoming.push(edge.source);
            }
        }
        !incoming.is_empty()
            && incoming
                .iter()
                .all(|source| landing.contains(source) || self.is_empty_landing_hop(*source))
    }

    pub(crate) fn is_empty_landing_hop(&mut self, id: i32) -> bool {
        if self.graph.reachable().contains(&id) || !self.landing_pads().contains(&id) {
            return false;
        }
        let Some(node) = self.graph.node(id) else {
            return false;
        };

        node.normal_successors().len() == 1
            && Self::exception_edge_of(node).is_none()
            && StructuredStatementFactory::payload(node).is_empty()
    }

    pub(crate) fn is_catch_type_dispatch(node: &ControlFlowNode) -> bool {
        matches!(
            StructuredStatementFactory::terminator(&node.block).map(|term| &term.kind),
            Some(SemanticStatementKind::ConditionalBranch { .. })
        )
    }

    /// 落地点与它们折叠后的处理器：这些块不能被吸收进受保护段。
    pub(crate) fn handler_blocks(&mut self) -> HashSet<i32> {
        if let Some(cached) = &self.handler_blocks {
            return cached.clone();
        }

        let mut result: HashSet<i32> = HashSet::new();
        for node in self.graph.nodes().values().cloned().collect::<Vec<_>>() {
            for edge in node.successors() {
                if edge.kind == StructuredEdgeKind::Exception {
                    result.insert(edge.target);
                    let folded = self.fold_handler(edge.target);
                    result.insert(folded);
                }
            }
        }

        self.handler_blocks = Some(result.clone());
        result
    }

    /// 把 jump table 归约成一条 C# `switch`。
    ///
    /// 和 `try_conditional` 是同一套规则，只是从二路推广到 N 路：所有出口
    /// （各 case 加 default）的公共后支配点就是 switch 的收尾处，每个出口按
    /// `try_arm` 归约成 case 体，体末隐含 `break`。
    ///
    /// 几个 case 指向同一块是常态（源码里的多标签 case）。C# 只允许空 case 往下贯穿，
    /// 所以除最后一个标签外都发空体，语义与源码一致。目标就是汇合点的 case 是空 case。
    ///
    /// jump table 槽还可能指向汇合之后的共享收尾中段。源码里那也是空 case：
    /// `break` 之后走完整收尾，不能 `try_arm` 把收尾切片抄进去。
    /// 算汇合点时把「能从其它 case 目标走到的块」排除，以免 NCD 被中途入口拖后。
    pub(crate) fn try_switch(
        &mut self,
        node: &ControlFlowNode,
        jump_table: &SwitchStructure,
        outer_stop: Option<i32>,
        allowed: &IndexSet<i32>,
        loop_ctx: Option<&LoopContext>,
        statements: &mut Vec<StructuredStatement>,
        next: &mut Option<i32>,
        guard: Option<i32>,
    ) -> bool {
        *next = None;
        let mut targets: Vec<i32> = Vec::new();
        for item in jump_table.cases.iter() {
            if !targets.contains(&item.target_block) {
                targets.push(item.target_block);
            }
        }
        if !targets.contains(&jump_table.default_block) {
            targets.push(jump_table.default_block);
        }
        // 区域的续流本身是合法去处：`try { switch(x){ … } } catch` 归约 try 体时，
        // 落在 try 之后那一点的 case（多半是 default）指的正是续流，它按定义在体外。
        //
        // 共享尾巴上的 case（查找循环 break 进 switch 后，若干臂直接跳进公共收尾）
        // 也不在当前 allowed 里。那不是归约失败：写成 `goto` 标签，由外层发出那个
        // 收尾。整份方法为此退回 goto 形态才是错的。
        let escaped: Vec<i32> = targets
            .iter()
            .copied()
            .filter(|target| !allowed.contains(target) && Some(*target) != outer_stop)
            .collect();
        let inside: Vec<i32> = targets
            .iter()
            .copied()
            .filter(|target| allowed.contains(target) || Some(*target) == outer_stop)
            .collect();
        let switch_block = node.block.id;
        let exclusive_inside: Vec<i32> = inside
            .iter()
            .copied()
            .filter(|target| {
                !self.reached_from_other_switch_target(*target, &targets, switch_block)
            })
            .collect();

        let before = self.snapshot_state();
        let mut bodies: HashMap<i32, StructuredStatement> = HashMap::new();
        let mut deferred: HashSet<i32> = HashSet::new();
        let join_candidates: &[i32] = if !exclusive_inside.is_empty() {
            &exclusive_inside
        } else if !inside.is_empty() {
            &inside
        } else {
            &targets
        };
        let mut join = self.find_switch_join(
            join_candidates,
            outer_stop,
            allowed,
            guard.unwrap_or(switch_block),
            &targets,
        );
        join = self.lift_sole_exclusive_join(
            join,
            &exclusive_inside,
            &targets,
            switch_block,
            outer_stop,
            allowed,
        );
        let shared_tail = self.shared_tail_targets(&targets, join, switch_block);
        if trace_structure() {
            let join_text = match join {
                Some(j) => format!("B{j}"),
                None => "none".to_string(),
            };
            let outer_text = match outer_stop {
                Some(s) => format!("B{s}"),
                None => "none".to_string(),
            };
            let shared_sorted: Vec<i32> = shared_tail.iter().copied().collect();
            eprintln!(
                "[structure switch] B{switch_block} join={join_text} outerStop={outer_text} inside={} exclusive={} escaped={} sharedTail={}",
                inside.len(),
                exclusive_inside.len(),
                escaped.len(),
                shared_sorted
                    .iter()
                    .map(|id| format!("B{id}"))
                    .collect::<Vec<_>>()
                    .join(",")
            );
        }

        let mut escaped_cuts: HashSet<i32> = HashSet::new();
        for target in &escaped {
            // 区域外的共享收尾同样写成 goto：只有正好是 switch 汇合点的那一块才能用 break 落过去
            //（循环里的 switch 跳到循环出口时 break 只跳出 switch）。
            bodies.insert(*target, Self::goto_arm(*target, &jump_table.evidence));
            if self.cut_targets.insert(*target) {
                escaped_cuts.insert(*target);
            }
        }

        let mut tail_gotos: HashSet<i32> = HashSet::new();
        self.enter_switch_arms(loop_ctx);
        // 直接跳到所在循环的头 / 下一圈 / 出口的 case 是循环转移：continue（带条件块 / 增量载荷）或到出口的 goto。
        // 它们常常也是别的 case 走得到的「共享尾巴」，按尾巴写成 break 就只是跳出 switch。正好是汇合点的不算。
        let mut transfers: HashSet<i32> = HashSet::new();
        if let Some(lp) = loop_ctx {
            for target in &targets {
                let is_transfer_target = *target == lp.header
                    || *target == lp.continue_target
                    || *target == lp.exit
                    || lp.increment_target == Some(*target)
                    || lp
                        .continue_trampolines
                        .as_ref()
                        .is_some_and(|hops| hops.contains(target))
                    || lp
                        .extra_exits
                        .as_ref()
                        .is_some_and(|extra| extra.contains(target));
                if Some(*target) == join || !is_transfer_target {
                    continue;
                }
                let Some(case_edge) = node
                    .successors()
                    .iter()
                    .find(|edge| {
                        edge.target == *target
                            && matches!(
                                edge.kind,
                                StructuredEdgeKind::SwitchCase | StructuredEdgeKind::SwitchDefault
                            )
                    })
                    .cloned()
                else {
                    continue;
                };

                let mut transfer: Vec<StructuredStatement> = Vec::new();
                if self.try_loop_transfer(&case_edge, Some(lp), &mut transfer) {
                    bodies.insert(*target, StructuredStatementFactory::block(transfer));
                    transfers.insert(*target);
                }
            }
        }

        // 区域外的出口（各臂各抄一份的 return / throw，见 StripSharedExits）：case 直接指到它、又不是循环转移时同样抄一份
        // （与直线边走出区域同规：先看是不是 break / continue，再抄出口）。它被从区域里摘掉的前提正是「每条走到它的边各写一份」——
        // if 的两臂都这样做；这里留成 goto 的话，标签落在别的臂抄的那一份里（作用域外），整份归约作废、退回支配树。
        for target in &escaped {
            let mut copied: Vec<StructuredStatement> = Vec::new();
            if !transfers.contains(target)
                && (self.try_emit_shared_exit(*target, &mut copied)
                    || self.try_emit_exit(*target, &mut copied))
            {
                bodies.insert(*target, StructuredStatementFactory::block(copied));
                if escaped_cuts.contains(target) {
                    self.cut_targets.remove(target);
                }
            }
        }

        // 汇合点之后的收尾中段：break 先走汇合点再走到那里，只有中间什么都不做时才等价，
        // 否则写成 goto，标签由走到那里的外层发。
        if let Some(tail_join) = join {
            for target in &inside {
                if Some(*target) != join
                    && shared_tail.contains(target)
                    && !transfers.contains(target)
                    && !self.passes_silently(tail_join, *target)
                {
                    bodies.insert(*target, Self::goto_arm(*target, &jump_table.evidence));
                    self.cut_targets.insert(*target);
                    tail_gotos.insert(*target);
                }
            }
        }

        if let Some(join_id) = join {
            for target in &inside {
                if shared_tail.contains(target) || transfers.contains(target) {
                    continue;
                }

                let arm_mark = self.snapshot_state();
                let failure_mark = self.failure_mark();
                let mut arm = StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
                let mut dummy = false;
                if self.try_arm(*target, join_id, allowed, loop_ctx, &mut arm, &mut dummy) {
                    bodies.insert(*target, arm);
                    continue;
                }

                if trace_structure() {
                    eprintln!(
                        "[structure switch] B{switch_block} arm B{target} -> B{join_id} deferred: {}",
                        self.failures[failure_mark..].join("；")
                    );
                }

                self.restore_state(arm_mark);
                bodies.insert(*target, Self::goto_arm(*target, &jump_table.evidence));
                self.cut_targets.insert(*target);
                deferred.insert(*target);
            }
        } else if !inside.is_empty() && inside.iter().any(|target| !transfers.contains(target)) {
            let terminal_targets: Vec<i32> = inside
                .iter()
                .copied()
                .filter(|target| !transfers.contains(target))
                .collect();
            if !self.try_terminal_arms(&terminal_targets, allowed, loop_ctx, &mut bodies) {
                self.restore_state(before.clone());
                for target in &inside {
                    bodies.insert(*target, Self::goto_arm(*target, &jump_table.evidence));
                    self.cut_targets.insert(*target);
                    deferred.insert(*target);
                }
            }
        }
        self.leave_switch_arms(loop_ctx);

        let checked_arms: Vec<i32> = inside
            .iter()
            .copied()
            .filter(|target| {
                !tail_gotos.contains(target)
                    && (bodies.contains_key(target) || deferred.contains(target))
            })
            .collect();
        if !checked_arms.is_empty() && !self.exception_edges_expressed(&checked_arms, join, allowed)
        {
            self.restore_state(before);
            let suffix = match self
                .guard_failure()
                .or_else(|| self.guard_not_entry.clone())
            {
                Some(why) => format!("(try reduction blocked: {why})"),
                None => String::new(),
            };
            self.note_failure(&format!(
                "B{} switch arm still has unexpressed exception edges; reduction would lose catch{}.",
                node.block.id, suffix
            ));
            return false;
        }

        for edge in node
            .successors()
            .iter()
            .filter(|edge| {
                matches!(
                    edge.kind,
                    StructuredEdgeKind::SwitchCase | StructuredEdgeKind::SwitchDefault
                )
            })
            .cloned()
            .collect::<Vec<_>>()
        {
            self.coverage.cover(&edge);
        }

        // 汇合点就是 do-while 的条件块：落到它的臂尾各自带着条件块载荷（i++、重读 Count），直接以 break
        // 落过去的 case 什么都没有。与 if 同规：从臂尾摘下，在 switch 之后写一次。
        // 若存在延迟臂（EmitGotoRegion 排在 switch 之后），绝不能提前提升 ContinuePrelude，否则延迟臂落向 join 时会跳过循环步进！
        let hoist_prelude = deferred.is_empty()
            && match (loop_ctx, join) {
                (Some(lp), Some(switch_join)) => {
                    switch_join == lp.continue_target && !lp.continue_prelude.is_empty()
                }
                _ => false,
            };
        if hoist_prelude {
            let prelude = loop_ctx.expect("checked").continue_prelude.clone();
            let keys: Vec<i32> = bodies.keys().copied().collect();
            for target in keys {
                let body = bodies.remove(&target).expect("checked");
                bodies.insert(target, Self::strip_trailing_prelude(body, &prelude));
            }
        }

        let built = Self::build_switch(jump_table, join, &bodies, &shared_tail);
        let built_is_switch = matches!(built, StructuredStatement::Switch { .. });
        statements.push(built.clone());
        if hoist_prelude {
            Self::append_continue_prelude(join, loop_ctx, statements);
        }

        if !deferred.is_empty() {
            let mut extra: HashSet<i32> = HashSet::new();
            for target in &deferred {
                for id in self.reach_toward(*target, join, allowed) {
                    if !self.visited.contains(&id) {
                        extra.insert(id);
                    }
                }
            }

            // 臂的 goto 区域就排在 switch 后面：switch 能落出去（break / 落到底的分支 / 空 default）时，
            // 先越过这段直接去汇合点，否则落出 switch 的路径会顺着走进第一块。
            if !extra.is_empty()
                && let Some(skip_to) = join
                && built_is_switch
                && Self::switch_falls_out(&built)
            {
                let skip =
                    self.skip_to_join(skip_to, loop_ctx, hoist_prelude, &jump_table.evidence);
                statements.push(skip);
            }

            self.emit_goto_region(&extra, statements, loop_ctx, join);
        }

        *next = join.or(outer_stop);
        true
    }

    /// switch 语句能不能落到下一句：有跳出它的 break、某个分支能落到底，或者没有 default。
    pub(crate) fn switch_falls_out(selection: &StructuredStatement) -> bool {
        let StructuredStatement::Switch { cases, default, .. } = selection else {
            return false;
        };
        let default_empty = matches!(
            &**default,
            StructuredStatement::Block { statements, .. } if statements.is_empty()
        );
        let has_includes_default = cases.iter().any(|item| {
            matches!(
                item,
                StructuredStatement::SwitchCase {
                    includes_default: true,
                    ..
                }
            )
        });
        (!has_includes_default && default_empty)
            || cases.iter().any(|item| {
                let StructuredStatement::SwitchCase { body, .. } = item else {
                    return false;
                };
                Self::falls_through(body) || Self::contains_break(body)
            })
            || (!default_empty && (Self::falls_through(default) || Self::contains_break(default)))
    }

    /// 越过排在后面的 goto 区域去汇合点：所在循环的下一圈 / 出口用 continue / break，其余写 goto 并给汇合块记标签。
    pub(crate) fn skip_to_join(
        &mut self,
        join: i32,
        loop_ctx: Option<&LoopContext>,
        prelude_emitted: bool,
        evidence: &EvidenceSet,
    ) -> StructuredStatement {
        if let Some(lp) = loop_ctx
            && join == lp.exit
        {
            return self.loop_exit_transfer(lp, evidence);
        }

        if let Some(lp) = loop_ctx
            && join == lp.continue_target
            && (prelude_emitted || lp.continue_prelude.is_empty())
        {
            return StructuredStatement::Continue {
                evidence: evidence.clone(),
            };
        }

        self.jump_labels.insert(join);
        StructuredStatement::Goto {
            target_label: Arc::from(format!("B{join}")),
            evidence: evidence.clone(),
        }
    }

    /// 从 `from` 只经无载荷的直跳块走到 `to`：break 落到前者和直接去后者一回事。
    pub(crate) fn passes_silently(&self, from: i32, to: i32) -> bool {
        let mut seen: HashSet<i32> = HashSet::new();
        let mut current = from;
        while current != to {
            let node = &self.graph.nodes()[&current];
            if !seen.insert(current)
                || node.normal_successors().len() != 1
                || node
                    .successors()
                    .iter()
                    .any(|edge| edge.kind == StructuredEdgeKind::Exception)
                || StructuredStatementFactory::payload(node)
                    .iter()
                    .any(|item| !StructuredContinuation::is_invisible(item))
            {
                return false;
            }

            current = node.normal_successors()[0].target;
        }

        true
    }

    /// 其它 case 目标已经能走到 T：T 不是独有臂入口，而是共享收尾上的中途块。
    /// 不穿过 switch 分发块，避免环绕回表头把所有 case 互相标成中途入口。
    pub(crate) fn reached_from_other_switch_target(
        &self,
        target: i32,
        targets: &[i32],
        switch_block: i32,
    ) -> bool {
        targets
            .iter()
            .any(|other| *other != target && self.can_reach_avoiding(*other, target, switch_block))
    }

    /// 只剩一条独有臂时，NCD 就是臂入口本身，不是汇合点。若后继已经能走到
    /// 其它 case 目标（收尾中段），把汇合点抬到那个后继，独有臂才归约得到入口。
    pub(crate) fn lift_sole_exclusive_join(
        &mut self,
        join: Option<i32>,
        exclusive: &[i32],
        targets: &[i32],
        switch_block: i32,
        outer_stop: Option<i32>,
        allowed: &IndexSet<i32>,
    ) -> Option<i32> {
        let Some(join_id) = join else {
            return join;
        };
        if exclusive.len() != 1 || exclusive[0] != join_id {
            return join;
        }

        let lifted_ok = match self.immediate_post_dominator(join_id) {
            Some(lifted) => {
                (Some(lifted) == outer_stop || allowed.contains(&lifted))
                    && targets.iter().any(|target| {
                        *target != join_id && self.can_reach_avoiding(lifted, *target, switch_block)
                    })
            }
            None => false,
        };
        if !lifted_ok {
            // 后支配点被独有臂里的提前 return 拖到出口：所有 case 目标都走得到、离它们最近的那块（多半就是中途入口本身）
            // 才是 switch 收尾的地方，独有臂归约到那里，提前 return 照抄出口。
            return match self.find_switch_weak_join(targets, allowed, switch_block) {
                Some(weak)
                    if weak != join_id && self.can_reach_avoiding(join_id, weak, switch_block) =>
                {
                    Some(weak)
                }
                _ => join,
            };
        }

        self.immediate_post_dominator(join_id)
    }

    pub(crate) fn immediate_post_dominator(&self, id: i32) -> Option<i32> {
        let set = self.analysis.post_dominators().get(&id)?;
        let mut candidates: Vec<i32> = set.iter().copied().filter(|item| *item != id).collect();
        candidates.sort_by(|a, b| {
            let count_a = self
                .analysis
                .post_dominators()
                .get(a)
                .map_or(0, |s| s.len());
            let count_b = self
                .analysis
                .post_dominators()
                .get(b)
                .map_or(0, |s| s.len());
            count_b.cmp(&count_a).then(a.cmp(b))
        });
        candidates.into_iter().next()
    }

    pub(crate) fn shared_tail_targets(
        &self,
        targets: &[i32],
        join: Option<i32>,
        switch_block: i32,
    ) -> HashSet<i32> {
        let mut shared: HashSet<i32> = HashSet::new();
        let Some(join_id) = join else {
            return shared;
        };

        for target in targets {
            if self.can_reach_avoiding(join_id, *target, switch_block) {
                shared.insert(*target);
            }
        }

        shared
    }

    /// 从 `start` 沿普通边走到 `target`，
    /// 不走进 `avoid`（通常是 switch 分发块），也不走回边——绕循环一圈谁都走得到谁，
    /// 循环里的 switch 会把各 case 都当成汇合之后的收尾。
    pub(crate) fn can_reach_avoiding(&self, start: i32, target: i32, avoid: i32) -> bool {
        if start == target {
            return true;
        }

        let mut seen: SmallVec<[i32; 16]> = SmallVec::new();
        let mut pending: SmallVec<[i32; 16]> = SmallVec::new();
        pending.push(start);
        while let Some(current) = pending.pop() {
            if current == avoid || seen.contains(&current) {
                continue;
            }
            seen.push(current);
            if self.graph.node(current).is_none() {
                continue;
            }

            for successor in self.forward_successors(current) {
                if successor == target {
                    return true;
                }

                if successor != avoid && !seen.contains(&successor) {
                    pending.push(successor);
                }
            }
        }

        false
    }

    pub(crate) fn goto_arm(target: i32, evidence: &EvidenceSet) -> StructuredStatement {
        StructuredStatementFactory::block([StructuredStatement::Goto {
            target_label: Arc::from(format!("B{target}")),
            evidence: evidence.clone(),
        }])
    }

    /// 结构化语句里的 `goto BN` 目标。两出口 if 的一臂若跳到另一臂入口，
    /// 标签必须提到 if 外面，否则 C# 作用域不合法。
    pub(crate) fn goto_targets(statement: &StructuredStatement) -> HashSet<i32> {
        let mut targets: HashSet<i32> = HashSet::new();
        Self::collect_goto_targets(statement, &mut targets);
        targets
    }

    pub(crate) fn collect_goto_targets(
        statement: &StructuredStatement,
        targets: &mut HashSet<i32>,
    ) {
        match statement {
            StructuredStatement::Goto { target_label, .. } => {
                if let Some(rest) = target_label.strip_prefix('B')
                    && let Ok(id) = rest.parse::<i32>()
                {
                    targets.insert(id);
                }
            }
            StructuredStatement::Block { statements, .. } => {
                for child in statements.iter() {
                    Self::collect_goto_targets(child, targets);
                }
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::collect_goto_targets(then, targets);
                if let Some(otherwise) = otherwise {
                    Self::collect_goto_targets(otherwise, targets);
                }
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. }
            | StructuredStatement::ForEach { body, .. }
            | StructuredStatement::Using { body, .. } => {
                Self::collect_goto_targets(body, targets);
            }
            StructuredStatement::Switch { cases, default, .. } => {
                for item in cases.iter() {
                    let StructuredStatement::SwitchCase { body, .. } = item else {
                        continue;
                    };
                    Self::collect_goto_targets(body, targets);
                }
                Self::collect_goto_targets(default, targets);
            }
            StructuredStatement::Try { body, handler, .. } => {
                Self::collect_goto_targets(body, targets);
                Self::collect_goto_targets(handler, targets);
            }
            _ => {}
        }
    }

    /// 从 `start` 沿普通边走到 `stop`（不含）的节点。
    pub(crate) fn reach_toward(
        &self,
        start: i32,
        stop: Option<i32>,
        allowed: &IndexSet<i32>,
    ) -> IndexSet<i32> {
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: VecDeque<i32> = VecDeque::new();
        if Some(start) != stop && allowed.contains(&start) {
            pending.push_back(start);
        }

        while let Some(current) = pending.pop_front() {
            if !seen.insert(current) {
                continue;
            }
            let Some(node) = self.graph.node(current) else {
                continue;
            };

            for edge in node.normal_successors() {
                if Some(edge.target) != stop
                    && allowed.contains(&edge.target)
                    && !seen.contains(&edge.target)
                {
                    pending.push_back(edge.target);
                }
            }
        }

        seen.into_iter().collect()
    }

    /// `start` 能走到、而 `other` 走不到的节点。
    /// 两臂共享的收尾不在这里，留给汇合点之后的续流。
    pub(crate) fn unique_reach(
        &self,
        start: i32,
        other: i32,
        stop: Option<i32>,
        allowed: &IndexSet<i32>,
    ) -> IndexSet<i32> {
        let mine = self.reach_toward(start, stop, allowed);
        let theirs = self.reach_toward(other, stop, allowed);
        mine.into_iter().filter(|id| !theirs.contains(id)).collect()
    }

    /// 从 `start` 沿很短的前缀找到 jump table，收集 case / default。
    /// 查找循环 break 之后常先有 `cmp; b.hi` 守卫，表在下一块。
    /// 只认表本身，不走进 case 体，免得把嵌套 switch 算进来。
    pub(crate) fn nearby_switch_targets(
        &self,
        start: i32,
        stop: Option<i32>,
        allowed: &IndexSet<i32>,
    ) -> HashSet<i32> {
        let mut targets: HashSet<i32> = HashSet::new();
        let mut seen: HashSet<i32> = HashSet::new();
        self.collect_nearby_switch_targets(start, stop, allowed, 4, &mut targets, &mut seen);
        targets
    }

    pub(crate) fn collect_nearby_switch_targets(
        &self,
        start: i32,
        stop: Option<i32>,
        allowed: &IndexSet<i32>,
        depth: i32,
        targets: &mut HashSet<i32>,
        seen: &mut HashSet<i32>,
    ) {
        if depth < 0 || Some(start) == stop || !seen.insert(start) || !allowed.contains(&start) {
            return;
        }
        let Some(node) = self.graph.node(start) else {
            return;
        };

        if let Some(table) = &node.switch {
            for item in table.cases.iter() {
                targets.insert(item.target_block);
            }
            targets.insert(table.default_block);
            return;
        }

        for edge in node.normal_successors().iter().cloned().collect::<Vec<_>>() {
            self.collect_nearby_switch_targets(
                edge.target,
                stop,
                allowed,
                depth - 1,
                targets,
                seen,
            );
        }
    }

    /// 从 `start` 沿普通边走到的第一个 `targets` 节点。
    /// 两出口 if 要把「switch 臂跳进另一臂中途」的块提到 if 外时，停在最先碰到的那个。
    pub(crate) fn first_reached(
        &self,
        start: i32,
        targets: &HashSet<i32>,
        stop: Option<i32>,
        allowed: &IndexSet<i32>,
    ) -> Option<i32> {
        if targets.is_empty() {
            return None;
        }

        if targets.contains(&start) {
            return Some(start);
        }

        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: VecDeque<i32> = VecDeque::new();
        pending.push_back(start);
        while let Some(current) = pending.pop_front() {
            if !seen.insert(current) || Some(current) == stop || !allowed.contains(&current) {
                continue;
            }
            let Some(node) = self.graph.node(current) else {
                continue;
            };

            for edge in node.normal_successors() {
                if targets.contains(&edge.target) {
                    return Some(edge.target);
                }

                if Some(edge.target) != stop && allowed.contains(&edge.target) {
                    pending.push_back(edge.target);
                }
            }
        }

        None
    }

    /// 独有前缀走完之后第一条共享后继。没有独有节点时，起点本身就是共享入口。
    pub(crate) fn first_shared_exit(
        &self,
        start: i32,
        unique: &IndexSet<i32>,
        join: Option<i32>,
    ) -> Option<i32> {
        if unique.is_empty() {
            return Some(start);
        }

        let mut exits: HashSet<i32> = HashSet::new();
        for id in unique {
            let Some(node) = self.graph.node(*id) else {
                continue;
            };

            for edge in node.normal_successors() {
                if !unique.contains(&edge.target) {
                    exits.insert(edge.target);
                }
            }
        }

        if exits.is_empty() {
            return join;
        }

        if let Some(join_id) = join
            && exits.contains(&join_id)
        {
            return Some(join_id);
        }

        if exits.len() == 1 {
            exits.iter().copied().next()
        } else {
            Some(join.unwrap_or_else(|| *exits.iter().min().expect("non-empty")))
        }
    }

    pub(crate) fn emit_goto_region(
        &mut self,
        ids: &HashSet<i32>,
        statements: &mut Vec<StructuredStatement>,
        loop_ctx: Option<&LoopContext>,
        fallthrough: Option<i32>,
    ) {
        let remaining: HashSet<i32> = ids
            .iter()
            .copied()
            .filter(|id| !self.visited.contains(id))
            .collect();
        if remaining.is_empty() {
            return;
        }

        // 只有布局里的最后一块落出去才到得了汇合点（区域之后由外层接着发）；其余块后面紧跟着别的块，
        // 到汇合点要写成 goto，汇合块随之带标签。
        let layout = self.layout_goto_region(&remaining);
        for index in 0..layout.len() {
            let id = layout[index];
            if !self.visited.insert(id) {
                continue;
            }
            let Some(node) = self.graph.node(id).cloned() else {
                continue;
            };

            statements.push(StructuredStatement::Label {
                name: Arc::from(format!("B{id}")),
                evidence: StructuredStatementFactory::node_evidence(&node),
            });
            for payload in StructuredStatementFactory::payload(&node).iter() {
                statements.push(payload.clone());
            }

            let last = index + 1 == layout.len();
            let mut transfer: Vec<StructuredStatement> = Vec::new();
            self.emit_explicit_transfer(
                &node,
                &mut transfer,
                loop_ctx,
                if last { fallthrough } else { None },
            );
            if !last
                && let Some(join) = fallthrough
                && transfer
                    .iter()
                    .any(|item| Self::jumps_to(item, &format!("B{join}")))
            {
                self.jump_labels.insert(join);
            }

            statements.extend(transfer);
        }
    }

    /// 语句里有没有跳到 `label` 的 goto（不进嵌套的循环体）。
    pub(crate) fn jumps_to(statement: &StructuredStatement, label: &str) -> bool {
        match statement {
            StructuredStatement::Goto { target_label, .. } => target_label.as_ref() == label,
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
            StructuredStatement::Switch { cases, default, .. } => {
                cases.iter().any(|item| {
                    let StructuredStatement::SwitchCase { body, .. } = item else {
                        return false;
                    };
                    Self::jumps_to(body, label)
                }) || Self::jumps_to(default, label)
            }
            _ => false,
        }
    }

    pub(crate) fn layout_goto_region(&self, ids: &HashSet<i32>) -> Vec<i32> {
        let mut order: Vec<i32> = Vec::new();
        let mut seen: HashSet<i32> = HashSet::new();
        let mut roots: Vec<i32> = ids.iter().copied().collect();
        roots.sort_unstable();
        for root in roots {
            let mut pending: Vec<i32> = vec![root];
            while let Some(id) = pending.pop() {
                if !ids.contains(&id) || !seen.insert(id) {
                    continue;
                }

                order.push(id);
                let Some(node) = self.graph.node(id) else {
                    continue;
                };

                for edge in node.normal_successors().iter().rev() {
                    if ids.contains(&edge.target) && !seen.contains(&edge.target) {
                        pending.push(edge.target);
                    }
                }
            }
        }

        order
    }

    pub(crate) fn emit_explicit_transfer(
        &mut self,
        node: &ControlFlowNode,
        statements: &mut Vec<StructuredStatement>,
        loop_ctx: Option<&LoopContext>,
        fallthrough: Option<i32>,
    ) {
        if let Some(jump_table) = &node.switch {
            let transfer = StructuredStatementFactory::switch_transfer(
                jump_table,
                |target, evidence| {
                    if Some(target) == fallthrough {
                        StructuredStatement::Break {
                            evidence: evidence.clone(),
                        }
                    } else {
                        StructuredStatement::Goto {
                            target_label: Arc::from(format!("B{target}")),
                            evidence: evidence.clone(),
                        }
                    }
                },
                None,
            );
            statements.push(transfer);
            for edge in node
                .successors()
                .iter()
                .filter(|edge| {
                    matches!(
                        edge.kind,
                        StructuredEdgeKind::SwitchCase | StructuredEdgeKind::SwitchDefault
                    )
                })
                .cloned()
                .collect::<Vec<_>>()
            {
                self.coverage.cover(&edge);
            }

            return;
        }

        // 切边从归约图里摘掉了，NormalSuccessors 看不见它们；goto 区域里的块照样要把它们写成显式 goto，
        // 否则只有一条（被切的）出边的块什么都不写，直接落进布局里的下一块。
        let cuts: Vec<StructuredControlFlowEdge> = self
            .graph
            .cut_edges()
            .iter()
            .filter(|edge| {
                edge.source == node.block.id && edge.kind != StructuredEdgeKind::Exception
            })
            .cloned()
            .collect();
        let mut normal: Vec<StructuredControlFlowEdge> = node.normal_successors().to_vec();
        normal.extend(cuts.clone());
        if normal.len() == 1 {
            let only = normal[0].clone();
            if cuts.contains(&only) {
                let jump = self.jump(&only);
                statements.push(jump);
                return;
            }

            let mut transfer: Vec<StructuredStatement> = Vec::new();
            if self.try_loop_transfer(&only, loop_ctx, &mut transfer) {
                statements.extend(transfer);
                self.coverage.cover(&only);
                return;
            }

            if Some(only.target) == fallthrough {
                self.coverage.cover(&only);
                return;
            }

            statements.push(StructuredStatement::Goto {
                target_label: Arc::from(format!("B{}", only.target)),
                evidence: only.evidence.clone(),
            });
            self.coverage.cover(&only);
            return;
        }

        if normal.len() == 2
            && matches!(
                StructuredStatementFactory::terminator(&node.block).map(|term| &term.kind),
                Some(SemanticStatementKind::ConditionalBranch { .. })
            )
        {
            let branch = StructuredStatementFactory::terminator(&node.block)
                .expect("checked above")
                .clone();
            let (branch_condition, branch_evidence) = match &branch.kind {
                SemanticStatementKind::ConditionalBranch { condition, .. } => {
                    (condition.clone(), branch.evidence.clone())
                }
                _ => unreachable!("checked above"),
            };
            let true_edge = normal
                .iter()
                .find(|edge| edge.kind == StructuredEdgeKind::True)
                .expect("exactly one true edge")
                .clone();
            let false_edge = normal
                .iter()
                .find(|edge| edge.kind == StructuredEdgeKind::False)
                .expect("exactly one false edge")
                .clone();
            let true_arm = if cuts.contains(&true_edge) {
                let jump = self.jump(&true_edge);
                StructuredStatementFactory::block([jump])
            } else {
                self.transfer_block(&true_edge, loop_ctx, fallthrough)
            };
            let false_arm = if cuts.contains(&false_edge) {
                let jump = self.jump(&false_edge);
                StructuredStatementFactory::block([jump])
            } else {
                self.transfer_block(&false_edge, loop_ctx, fallthrough)
            };
            let false_statements_empty = matches!(
                &false_arm,
                StructuredStatement::Block { statements, .. } if statements.is_empty()
            );
            statements.push(StructuredStatement::If {
                condition: branch_condition,
                then: Box::new(true_arm),
                otherwise: if false_statements_empty {
                    None
                } else {
                    Some(Box::new(false_arm))
                },
                evidence: branch_evidence,
            });
            self.coverage.cover(&true_edge);
            self.coverage.cover(&false_edge);
        }
    }

    pub(crate) fn transfer_block(
        &mut self,
        edge: &StructuredControlFlowEdge,
        loop_ctx: Option<&LoopContext>,
        fallthrough: Option<i32>,
    ) -> StructuredStatement {
        if Some(edge.target) == fallthrough {
            return StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
        }

        let mut statements: Vec<StructuredStatement> = Vec::new();
        if self.try_loop_transfer(edge, loop_ctx, &mut statements) {
            return StructuredStatementFactory::block(statements);
        }

        StructuredStatementFactory::block([StructuredStatement::Goto {
            target_label: Arc::from(format!("B{}", edge.target)),
            evidence: edge.evidence.clone(),
        }])
    }

    /// 各臂区域内的异常边是否都已经表达成 `try/catch`。
    ///
    /// 没表达就意味着落地点没进输出——那是丢代码，比退回 goto 严重得多。
    /// 汇合点本身不算进区域：它在 switch 之后由外层发出。
    pub(crate) fn exception_edges_expressed(
        &self,
        targets: &[i32],
        join: Option<i32>,
        allowed: &IndexSet<i32>,
    ) -> bool {
        let mut covered: HashSet<ControlFlowEdgeIdentity> =
            self.coverage.covered().iter().copied().collect();
        covered.extend(self.guards_in_flight.iter().copied());
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: VecDeque<i32> = VecDeque::new();
        for target in targets.iter().copied().filter(|id| Some(*id) != join) {
            pending.push_back(target);
        }

        while let Some(current) = pending.pop_front() {
            if Some(current) == join || !seen.insert(current) || !allowed.contains(&current) {
                continue;
            }

            let node = &self.graph.nodes()[&current];
            for edge in node.successors() {
                if edge.kind == StructuredEdgeKind::Exception
                    && !covered.contains(&ControlFlowEdgeIdentity::from_edge(edge))
                {
                    return false;
                }

                pending.push_back(edge.target);
            }
        }

        true
    }

    /// 每个 case 各自 `return` / `throw`：没有汇合点，switch 之后也没有续流。
    /// 各臂的区域必须互不相交，否则是共享尾巴，得按汇合点收。
    pub(crate) fn try_terminal_arms(
        &mut self,
        targets: &[i32],
        allowed: &IndexSet<i32>,
        loop_ctx: Option<&LoopContext>,
        bodies: &mut HashMap<i32, StructuredStatement>,
    ) -> bool {
        // 这里不剥共享出口：各 case 自己的 return 块只有一条前驱，剥掉臂就空了。
        // 真正共享的尾巴会让两臂区域相交，下面的判据会挡住。两臂只共用照抄得了的小块时不算相交：
        // 循环里的 switch，几条臂共用一句 `pos++; continue;` 的薄跳板或同一句 return（尾部合并），后到的那条臂抄一份。
        // 臂的区域不含所在循环的转移落点（环头、continue 落点、出口）：走到那里是 continue / break，不是臂的一部分。
        // switch 就在 `while (true)` 的环头上时 allowed 里还有环头，不排除的话每条臂都绕回环头、圈进整个循环。
        let arm_allowed: IndexSet<i32> = if let Some(lp) = loop_ctx {
            let transfers = Self::loop_transfer_targets(lp);
            allowed
                .iter()
                .copied()
                .filter(|id| !transfers.contains(id))
                .collect()
        } else {
            allowed.clone()
        };

        let mut regions: IndexMap<i32, IndexSet<i32>> = IndexMap::new();
        for target in targets {
            let region = self.reach_arm(*target, &arm_allowed);
            let intersects_bad = regions.values().any(|other| {
                other.iter().any(|shared| {
                    region.contains(shared) && !self.is_copied_when_revisited(*shared, loop_ctx)
                })
            });
            if region.is_empty() || intersects_bad {
                if trace_structure() {
                    let mut shared_sorted: Vec<i32> = regions
                        .values()
                        .flat_map(|other| other.iter().copied())
                        .filter(|id| region.contains(id))
                        .collect();
                    shared_sorted.sort_unstable();
                    shared_sorted.dedup();
                    let texts: Vec<String> = shared_sorted
                        .iter()
                        .map(|id| {
                            format!(
                                "B{}{}",
                                id,
                                if self.is_copied_when_revisited(*id, loop_ctx) {
                                    "(copyable)"
                                } else {
                                    ""
                                }
                            )
                        })
                        .collect();
                    eprintln!(
                        "[structure switch] self-closing arm B{target} intersects another arm: {}",
                        texts.join(",")
                    );
                }

                return false;
            }

            regions.insert(*target, region);
        }

        for target in targets {
            let region = regions[target].clone();
            let mut arm = StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
            let mut reached = false;
            if !self.try_sequence(
                *target,
                None,
                &region,
                loop_ctx,
                None,
                &mut arm,
                &mut reached,
            ) {
                return false;
            }

            bodies.insert(*target, arm);
        }

        true
    }

    /// 没有 stop 的段第二次走到这一块时会照抄一份（见 `try_sequence_core` 里已发出的块那一支）：
    /// 抄写预算之内的 return / throw 出口块，或去向是所在循环转移的薄跳板。
    pub(crate) fn is_copied_when_revisited(
        &mut self,
        id: i32,
        loop_ctx: Option<&LoopContext>,
    ) -> bool {
        (self.is_terminal_exit(id) && self.may_copy_exit(id) && !self.escapes_innermost_try(&[id]))
            || (loop_ctx.is_some()
                && self
                    .thin_loop_transfer(id, loop_ctx.expect("checked"))
                    .is_some())
    }

    /// switch 的收尾处：所有出口的公共后支配点。死后支配点被提前 return 拖到函数出口
    /// 时，退回外层续流——和 if 的处理一致。
    pub(crate) fn find_switch_join(
        &mut self,
        targets: &[i32],
        outer_stop: Option<i32>,
        allowed: &IndexSet<i32>,
        dominator: i32,
        all_targets: &[i32],
    ) -> Option<i32> {
        let mut join: Option<i32> = None;
        for target in targets {
            join = match join {
                None => Some(*target),
                Some(prev) => self.analysis.nearest_common_post_dominator(prev, *target),
            };
            if join.is_none() {
                break;
            }
        }

        // 共享的 return/throw 也可以当汇合点——`switch` 各 case 做完事一起落到方法
        // 尾部那个 return 是最常见的形状。但这会让各臂被归约到那个 return 为止，
        // 臂内受保护块的异常边有可能没人表达、catch 整段静默消失。所以
        // `try_switch` 在组装前会核对臂内异常边是否都已表达，
        // 没表达就退回显式控制流。
        if let Some(found) = join
            && (allowed.contains(&found) || Some(found) == outer_stop)
        {
            return Some(found);
        }

        // 臂里的提前 return 把死后支配点拖到函数出口。与 if 的 FindWeakJoin 同理：所有目标
        // （含 default）都能走到、且受 switch（或它的守卫）支配的最近一块，才是源码里 switch
        // 结束的地方。
        if let Some(weak) = self.find_switch_weak_join(all_targets, allowed, dominator)
            && (join.is_none()
                || join.is_some_and(|j| self.is_terminal_exit(j))
                || !allowed.contains(&join.expect("checked")))
        {
            return Some(weak);
        }

        // 死后支配点被各臂的 return 拖到了函数出口。外层续流两侧都能到达时，
        // 那才是这条 switch 的收尾处；否则就是各臂自终结，没有汇合点。
        if let Some(stop) = outer_stop
            && !self.is_exit_like(stop)
            && targets
                .iter()
                .all(|target| *target == stop || self.can_reach(*target, stop, allowed))
        {
            return Some(stop);
        }

        // 外层两出口把某一 case 定成收尾（循环 miss 和该 case 共享的中途块）。
        // 其它 case 走不到那里，NCD 又在 allowed 外。若这里返回 null，
        // TryTerminalArms 会按「各臂自终结」把那一块吃掉，外层再走进去就抢块。
        // 用外层收尾当 join：命中的 case 发空体，其余臂走不到就改成 goto。
        if let Some(shared_stop) = outer_stop
            && targets.iter().any(|target| *target == shared_stop)
        {
            return Some(shared_stop);
        }

        // 有的 case 自己 return / throw（源码里的 `case B: return x;`），其余各臂才在后面汇合：全体目标的后支配点
        // 落到方法出口，弱汇合又要求每个目标都走得到，两样都落空，整张表只能写成一串 goto。
        // 走得到汇合的那几臂按它收，自终结的臂（无环、叶子都是 return / throw 的封闭段）原样收尾。
        self.find_partial_switch_join(all_targets, allowed, dominator)
    }

    pub(crate) fn find_partial_switch_join(
        &mut self,
        targets: &[i32],
        allowed: &IndexSet<i32>,
        dominator: i32,
    ) -> Option<i32> {
        let mut distinct: Vec<i32> = Vec::new();
        for target in targets {
            if !distinct.contains(target) {
                distinct.push(*target);
            }
        }
        if distinct.len() < 3 {
            return None;
        }

        let mut tables: IndexMap<i32, IndexMap<i32, i32>> = IndexMap::new();
        for target in &distinct {
            tables.insert(*target, self.distances(*target, allowed));
        }
        let mut candidates: Vec<i32> = Vec::new();
        for table in tables.values() {
            for key in table.keys() {
                if !candidates.contains(key) {
                    candidates.push(*key);
                }
            }
        }
        let mut best: Option<(i32, Vec<i32>, i32, i32, i32)> = None;
        for candidate in candidates {
            if candidate == dominator
                || self.visited.contains(&candidate)
                || !self.is_dominated_by(candidate, dominator)
            {
                continue;
            }
            let reaching: Vec<i32> = distinct
                .iter()
                .copied()
                .filter(|target| tables[target].contains_key(&candidate))
                .collect();
            if reaching.len() < 2 {
                continue;
            }
            let others_terminate = distinct
                .iter()
                .filter(|target| !reaching.contains(target))
                .all(|target| {
                    let mut region: HashSet<i32> = HashSet::new();
                    self.try_collect_terminating_region(*target, &mut region)
                        && !region.contains(&candidate)
                });
            if !others_terminate {
                continue;
            }
            let max_dist = reaching
                .iter()
                .map(|target| tables[target][&candidate])
                .max()
                .unwrap_or(0);
            let sum_dist: i32 = reaching
                .iter()
                .map(|target| tables[target][&candidate])
                .sum();
            // Ordering: exit-like asc, reaching desc, max-dist asc, sum-dist asc, candidate asc。
            let rank = (
                if self.is_exit_like(candidate) { 1 } else { 0 },
                std::cmp::Reverse(reaching.len() as i32),
                max_dist,
                sum_dist,
                candidate,
            );
            let better = match &best {
                None => true,
                Some((best_candidate, best_reaching, best_max, best_sum, _)) => {
                    let best_rank = (
                        if self.is_exit_like(*best_candidate) {
                            1
                        } else {
                            0
                        },
                        std::cmp::Reverse(best_reaching.len() as i32),
                        *best_max,
                        *best_sum,
                        *best_candidate,
                    );
                    rank.cmp(&best_rank) == std::cmp::Ordering::Less
                }
            };
            if better {
                best = Some((candidate, reaching, max_dist, sum_dist, candidate));
            }
        }
        best.map(|(candidate, _, _, _, _)| candidate)
    }

    /// 每个目标都能在区域内走到、受 `dominator` 支配、离各目标都最近的块。
    /// 目标自己也可以是汇合（空 case 直接落到 switch 之后）。
    pub(crate) fn find_switch_weak_join(
        &mut self,
        targets: &[i32],
        allowed: &IndexSet<i32>,
        dominator: i32,
    ) -> Option<i32> {
        if targets.is_empty() {
            return None;
        }

        let mut distinct: Vec<i32> = Vec::new();
        for target in targets {
            if !distinct.contains(target) {
                distinct.push(*target);
            }
        }
        let distances: Vec<IndexMap<i32, i32>> = distinct
            .iter()
            .map(|target| self.distances(*target, allowed))
            .collect();
        let mut candidates: Vec<i32> = distances[0].keys().copied().collect();
        for table in distances.iter().skip(1) {
            candidates.retain(|candidate| table.contains_key(candidate));
        }

        let mut filtered: Vec<i32> = candidates
            .into_iter()
            .filter(|candidate| {
                *candidate != dominator
                    && !self.visited.contains(candidate)
                    && self.is_dominated_by(*candidate, dominator)
            })
            .collect();
        filtered.sort_by(|a, b| {
            let exit_a = if self.is_exit_like(*a) { 1 } else { 0 };
            let exit_b = if self.is_exit_like(*b) { 1 } else { 0 };
            exit_a
                .cmp(&exit_b)
                .then_with(|| {
                    let max_a = distances.iter().map(|table| table[a]).max().unwrap_or(0);
                    let max_b = distances.iter().map(|table| table[b]).max().unwrap_or(0);
                    max_a.cmp(&max_b)
                })
                .then_with(|| {
                    let sum_a: i32 = distances.iter().map(|table| table[a]).sum();
                    let sum_b: i32 = distances.iter().map(|table| table[b]).sum();
                    sum_a.cmp(&sum_b)
                })
                .then(a.cmp(b))
        });
        filtered.into_iter().next()
    }

    pub(crate) fn build_switch(
        jump_table: &SwitchStructure,
        join: Option<i32>,
        bodies: &HashMap<i32, StructuredStatement>,
        shared_tail: &HashSet<i32>,
    ) -> StructuredStatement {
        let empty = StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
        let mut cases: Vec<StructuredStatement> = Vec::new();
        let mut default_attached = false;
        for (target, items) in StructuredStatementFactory::group_cases_by_target(&jump_table.cases)
        {
            let mut evidence = jump_table.evidence.clone();
            let mut matches: Vec<khymics_core::ir::SemanticExpression> = Vec::new();
            for item in &items {
                evidence = evidence.union(&item.evidence).union(&item.matched.evidence);
                matches.push((*item.matched).clone());
            }

            let on_shared_tail = Some(target) == join
                || (shared_tail.contains(&target) && !bodies.contains_key(&target));
            let includes_default = jump_table.default_block == target && !on_shared_tail;
            default_attached |= includes_default;
            let body: StructuredStatement = if on_shared_tail {
                StructuredStatementFactory::block([StructuredStatement::Break {
                    evidence: jump_table.evidence.clone(),
                }])
            } else if let Some(found) = bodies.get(&target) {
                Self::terminated(found.clone(), &jump_table.evidence)
            } else {
                empty.clone()
            };

            cases.push(StructuredStatement::SwitchCase {
                matches: Arc::from(matches),
                body: Box::new(body),
                evidence,
                includes_default,
            });
        }

        let default_body: StructuredStatement = if default_attached
            || Some(jump_table.default_block) == join
            || (shared_tail.contains(&jump_table.default_block)
                && !bodies.contains_key(&jump_table.default_block))
        {
            empty.clone()
        } else {
            Self::terminated(
                bodies
                    .get(&jump_table.default_block)
                    .cloned()
                    .unwrap_or_else(|| empty.clone()),
                &jump_table.evidence,
            )
        };
        StructuredStatement::Switch {
            selector: jump_table.selector.clone(),
            cases: Arc::from(cases),
            default: Box::new(default_body),
            evidence: jump_table.evidence.clone(),
        }
    }

    /// C# 不许非空 case 往下贯穿，每个分支都得以跳转语句收尾。归约出来的臂末尾
    /// 若不是 return/throw/goto/break/continue，就补一条 `break`——臂本来
    /// 就是归约到 switch 的汇合点为止，落出去正是 break 的语义。
    pub(crate) fn terminated(
        body: StructuredStatement,
        evidence: &EvidenceSet,
    ) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = &body else {
            return body;
        };
        if statements.is_empty() {
            return body;
        }

        if Self::is_jump(&statements[statements.len() - 1]) {
            return body;
        }

        let mut items: Vec<StructuredStatement> = statements.iter().cloned().collect();
        items.push(StructuredStatement::Break {
            evidence: evidence.clone(),
        });
        StructuredStatementFactory::block(items)
    }

    pub(crate) fn is_jump(statement: &StructuredStatement) -> bool {
        match statement {
            StructuredStatement::Break { .. }
            | StructuredStatement::Continue { .. }
            | StructuredStatement::Goto { .. } => true,
            StructuredStatement::Semantic { statement, .. } => matches!(
                statement.kind,
                SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. }
            ),
            // 两臂都收尾的 if 整体也算收尾（`if (c) return; else return;`）。
            StructuredStatement::If {
                then, otherwise, ..
            } => match otherwise {
                Some(otherwise) => {
                    Self::block_ends_with_jump(then) && Self::block_ends_with_jump(otherwise)
                }
                None => false,
            },
            StructuredStatement::Switch { default, .. } => Self::block_ends_with_jump(default),
            _ => false,
        }
    }

    /// C# `IsJump` 对 if 臂 / switch default 直接读 `.Statements[^1]`（臂恒为 Block）；
    /// Rust 侧臂为任意 `StructuredStatement`，非 Block 时退化为对该语句本身判 `IsJump`。
    pub(crate) fn block_ends_with_jump(statement: &StructuredStatement) -> bool {
        match statement {
            StructuredStatement::Block { statements, .. } => {
                !statements.is_empty() && Self::is_jump(&statements[statements.len() - 1])
            }
            other => Self::is_jump(other),
        }
    }

    pub(crate) fn try_arm(
        &mut self,
        start: i32,
        stop: i32,
        allowed: &IndexSet<i32>,
        loop_ctx: Option<&LoopContext>,
        block: &mut StructuredStatement,
        sequence_failed: &mut bool,
    ) -> bool {
        *sequence_failed = false;
        if start == stop {
            *block = StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
            return true;
        }

        let mut reached = false;
        let success = self.try_sequence(
            start,
            Some(stop),
            allowed,
            loop_ctx,
            None,
            block,
            &mut reached,
        );
        if !success {
            *sequence_failed = true;
            return false;
        }

        if !reached {
            // 切边把这条臂的汇合边改成了显式 goto（或臂本身以 return/throw 收尾）：
            // 臂不直落就是合法终止，汇合块由另一臂或 goto 的 label 承载。
            if !Self::falls_through(block) {
                return true;
            }

            self.note_failure(&format!(
                "The branch starting at B{start} terminates before reaching join block B{stop}."
            ));
        }

        reached
    }

    /// 两臂各自 `continue` 回循环头的分支。源码里是
    /// `if (c) { …; continue; } else { …; continue; }`，或者更常见的
    /// `if (bad) continue;` 后面接着一段——il2cpp 的循环体里每次边界检查、空检查失败
    /// 都走这个形状，一个循环里能有好几处。
    ///
    /// 循环头按定义不在子区域的 `allowed` 里（它是区域边界），所以后支配
    /// 汇合点落在它身上时，「汇合点不在当前区域」那条判据会把整个分支判死，连带循环退回
    /// goto。可这里根本不需要在区域内汇合：两臂各自跳回头，`try_loop_transfer` 会把那条
    /// 边收成 `continue`。
    ///
    /// 跟 `try_no_exit_clause` 是一对：那条管两臂各自 `return`/`throw`
    /// 收尾，这条管各自 `continue` 收尾。判据只看 CFG 与循环上下文，与 Unity 版本、
    /// metadata 版本无关。
    pub(crate) fn try_continue_clause(
        &mut self,
        branch: &SemanticStatement,
        true_edge: &StructuredControlFlowEdge,
        false_edge: &StructuredControlFlowEdge,
        header: i32,
        allowed: &IndexSet<i32>,
        loop_ctx: Option<&LoopContext>,
        statements: &mut Vec<StructuredStatement>,
        next: &mut Option<i32>,
    ) -> bool {
        *next = None;
        // 两臂都归约成了才打覆盖标记：RestoreState 能撤 _visited/_absorbed，但撤不了边覆盖，
        // 提前打上的话这次没成的尝试会让别处误以为那两条边已经表达过了。
        // 把覆盖接进 RestoreState 试过：单元测试全绿，但 game_4 从 145 涨到 495——
        // AesFileDecryption / GameLevelMgr 的成功路径在吃失败尝试留下的覆盖
        //（CanAbsorbCopiedExit）。不能整份撤回。
        let before = self.snapshot_state();
        let (branch_condition, branch_evidence) = match &branch.kind {
            SemanticStatementKind::ConditionalBranch { condition, .. } => {
                (condition.clone(), branch.evidence.clone())
            }
            _ => unreachable!("branch is ConditionalBranch"),
        };
        let mut then_body = StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
        let mut else_body = StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
        let mut dummy = false;
        if self.try_arm(
            true_edge.target,
            header,
            allowed,
            loop_ctx,
            &mut then_body,
            &mut dummy,
        ) && self.try_arm(
            false_edge.target,
            header,
            allowed,
            loop_ctx,
            &mut else_body,
            &mut dummy,
        ) {
            self.coverage.cover(true_edge);
            self.coverage.cover(false_edge);
            statements.push(StructuredStatement::If {
                condition: branch_condition,
                then: Box::new(then_body),
                otherwise: Some(Box::new(else_body)),
                evidence: branch_evidence,
            });
            return true;
        }

        self.restore_state(before);
        false
    }

    /// Ghidra `ruleBlockIfNoExit` 的等价规则：一条分支进入的区域自己就把控制流吃掉了
    /// （里面没有任何一条边离开该区域），另一条分支就是这个 if 之后的续流。
    ///
    /// 在不做块折叠的区域归约里，"clause 单入单出" 要换成两条可证条件：
    /// 该区域对后继封闭（不会绕回续流），且只能经这条分支边进入（区域内每个块的前驱
    /// 都在区域内或就是分支块本身）。少了后者就会把别处也要走的块吞掉。
    pub(crate) fn try_no_exit_clause(
        &mut self,
        branch: &SemanticStatement,
        true_edge: &StructuredControlFlowEdge,
        false_edge: &StructuredControlFlowEdge,
        allowed: &IndexSet<i32>,
        loop_ctx: Option<&LoopContext>,
        statements: &mut Vec<StructuredStatement>,
        next: &mut Option<i32>,
        skip_all_continuation: Option<i32>,
        skip_exclusive_continuation: Option<i32>,
    ) -> bool {
        *next = None;
        let (branch_condition, branch_evidence) = match &branch.kind {
            SemanticStatementKind::ConditionalBranch { condition, .. } => {
                (condition.clone(), branch.evidence.clone())
            }
            _ => unreachable!("branch is ConditionalBranch"),
        };
        for take_true in [true, false] {
            let clause_edge = if take_true { true_edge } else { false_edge };
            let continuation_edge = if take_true { false_edge } else { true_edge };
            if Some(continuation_edge.target) == skip_all_continuation {
                continue;
            }

            let mut exit_body =
                StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
            if clause_edge.target != continuation_edge.target
                && self.try_emit_shared_exit_out(clause_edge.target, &mut exit_body)
            {
                // 检查边跳进共享 return/throw，或跳进通向它的空跳板。
                // 不能把那块圈进区域（会标成已消费），只把尾块上的语句抄进这个 if。
                self.coverage.cover(true_edge);
                self.coverage.cover(false_edge);
                statements.push(StructuredStatement::If {
                    condition: if take_true {
                        branch_condition.clone()
                    } else {
                        StructuredStatementFactory::negate(&branch_condition)
                    },
                    then: Box::new(exit_body),
                    otherwise: None,
                    evidence: branch_evidence.clone(),
                });
                *next = Some(continuation_edge.target);
                return true;
            }

            if Some(continuation_edge.target) == skip_exclusive_continuation {
                continue;
            }
            let mut region: IndexSet<i32> = IndexSet::new();
            if !self.try_closed_exclusive_region(
                clause_edge.source,
                clause_edge.target,
                continuation_edge.target,
                allowed,
                &mut region,
            ) {
                continue;
            }

            let mut clause = StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
            let mut reached = false;
            if !self.try_sequence(
                clause_edge.target,
                None,
                &region,
                loop_ctx,
                None,
                &mut clause,
                &mut reached,
            ) {
                return false;
            }

            self.coverage.cover(true_edge);
            self.coverage.cover(false_edge);
            statements.push(StructuredStatement::If {
                condition: if take_true {
                    branch_condition.clone()
                } else {
                    StructuredStatementFactory::negate(&branch_condition)
                },
                then: Box::new(clause),
                otherwise: None,
                evidence: branch_evidence.clone(),
            });
            *next = Some(continuation_edge.target);
            return true;
        }

        false
    }

    pub(crate) fn try_closed_exclusive_region(
        &mut self,
        source: i32,
        start: i32,
        continuation: i32,
        allowed: &IndexSet<i32>,
        region: &mut IndexSet<i32>,
    ) -> bool {
        *region = IndexSet::new();
        if start == continuation
            || start == source
            || !allowed.contains(&start)
            || self.visited.contains(&start)
        {
            return false;
        }

        let mut members: HashSet<i32> = HashSet::new();
        let mut pending: VecDeque<i32> = VecDeque::new();
        pending.push_back(start);
        while let Some(current) = pending.pop_front() {
            if !members.insert(current) {
                continue;
            }

            if current == source
                || current == continuation
                || !allowed.contains(&current)
                || self.visited.contains(&current)
            {
                return false;
            }

            // 异常边也走，与 ReachArm 同规：受保护块的落地点属于同一段区域——源码里
            // catch 就写在 try 旁边。只走普通边的话落地点进不来，区域里的 try/catch 就
            // 没有处理器可归约，那条异常边留成覆盖缺口，整份退回 goto。
            //
            // 独占性不受影响：落地点只经异常边进入，除了这段区域没人走得到；几个落地点
            // 共用的那个真处理器，前驱也全在区域内。
            let Some(node) = self.graph.node(current).cloned() else {
                continue;
            };
            for edge in node.successors().iter() {
                // 共享 return/throw 尾块有许多前驱，圈进去会让"独占区域"直接失败。
                // 它是子句的出口，不是成员；发射时按越出区域的 return/throw 写。
                //
                // 但这条只对正常控制流上的块成立。几个落地点汇聚到的那个真处理器也是
                // 「多前驱 + return 收尾」，长得一样，可它是 catch 体本身——排在区域外
                // try 就没处理器可归约了。普通可达集合里没有它，正好用来区分。
                if edge.target != start
                    && self.graph.reachable().contains(&edge.target)
                    && (self.is_shared_return_clause(edge.target)
                        || self.is_shared_terminating_tail(edge.target))
                {
                    continue;
                }

                pending.push_back(edge.target);
            }
        }

        for member in members.iter().copied().collect::<Vec<_>>() {
            let Some(node) = self.graph.node(member) else {
                continue;
            };
            for edge in node.predecessors() {
                if edge.source == source || members.contains(&edge.source) {
                    continue;
                }

                // 只经异常边到达的前驱是其他落地点跳进同一 catch 体，不是第二入口。
                // 认成「不独占」会让 catch 里的 if 两臂永远收不成无出口子句。
                if !self.graph.reachable().contains(&edge.source) {
                    continue;
                }

                return false;
            }
        }

        *region = members.into_iter().collect();
        true
    }

    /// 「无出口子句」被否掉时给出一个能指认形状的原因：多数情况是子句区域把控制流绕回了
    /// 后续块（比如接口派发快路径里，慢路径结束后又跳回快路径出口继续），而不是真的封闭。
    pub(crate) fn describe_no_exit_failure(
        &mut self,
        source: i32,
        true_target: i32,
        false_target: i32,
        allowed: &IndexSet<i32>,
    ) -> String {
        for candidate in [true_target, false_target] {
            if candidate == source || (candidate == true_target && false_target == true_target) {
                continue;
            }

            let other = if candidate == true_target {
                false_target
            } else {
                true_target
            };
            if allowed.contains(&candidate) && self.can_reach(candidate, other, allowed) {
                return format!("Clause B{candidate} loops back to continuation B{other} (non-closed region)");
            }
        }

        "Clause region is not closed or has more than one entry".to_string()
    }

    pub(crate) fn find_weak_join(
        &mut self,
        source: i32,
        left: i32,
        right: i32,
        allowed: &IndexSet<i32>,
        outer_stop: Option<i32>,
    ) -> Option<i32> {
        let left_distances = self.distances(left, allowed);
        let right_distances = self.distances(right, allowed);
        let exception_join = self.immediate_exception_side_join(
            source,
            left,
            right,
            &left_distances,
            &right_distances,
        );
        let mut ordered: Vec<i32> = left_distances
            .keys()
            .copied()
            .filter(|candidate| {
                right_distances.contains_key(candidate)
                    && *candidate != source
                    && !self.visited.contains(candidate)
                    && (self.is_dominated_by(*candidate, source)
                        || Some(*candidate) == exception_join)
            })
            .collect();
        ordered.sort_by(|a, b| {
            let exit_a = if self.is_exit_like(*a) { 1 } else { 0 };
            let exit_b = if self.is_exit_like(*b) { 1 } else { 0 };
            exit_a
                .cmp(&exit_b)
                .then_with(|| {
                    let max_a = std::cmp::max(left_distances[a], right_distances[a]);
                    let max_b = std::cmp::max(left_distances[b], right_distances[b]);
                    max_a.cmp(&max_b)
                })
                .then_with(|| {
                    let sum_a = left_distances[a] + right_distances[a];
                    let sum_b = left_distances[b] + right_distances[b];
                    sum_a.cmp(&sum_b)
                })
                .then(a.cmp(b))
        });
        // 最近的那块若有路绕得过去（只是几条臂共用的中途块），记下来：外层续流两臂都走得到时由续流当汇合点。
        self.weak_join_covers =
            ordered.is_empty() || self.covers_arms(ordered[0], left, right, allowed, outer_stop);
        ordered.into_iter().next()
    }

    /// 从两臂出发、不经 `candidate` 的正向路径（不走回边）碰不到它后面的块：
    /// 每条路要么经过它，要么自己收尾（return / throw / 离开区域）。
    pub(crate) fn covers_arms(
        &mut self,
        candidate: i32,
        left: i32,
        right: i32,
        allowed: &IndexSet<i32>,
        outer_stop: Option<i32>,
    ) -> bool {
        let inside = |id: i32| allowed.contains(&id) || Some(id) == outer_stop;
        let mut beyond: HashSet<i32> = HashSet::new();
        let mut pending: Vec<i32> = Vec::new();
        for next in self.forward_successors(candidate) {
            if inside(next) {
                pending.push(next);
            }
        }

        while let Some(id) = pending.pop() {
            self.effort += 1;
            if id == candidate || !beyond.insert(id) {
                continue;
            }

            for next in self.forward_successors(id) {
                if inside(next) {
                    pending.push(next);
                }
            }
        }

        if beyond.is_empty() {
            return true;
        }

        let mut seen: HashSet<i32> = HashSet::new();
        pending.push(left);
        pending.push(right);
        while let Some(id) = pending.pop() {
            self.effort += 1;
            if id == candidate || !seen.insert(id) || !inside(id) {
                continue;
            }

            if beyond.contains(&id) {
                return false;
            }

            for next in self.forward_successors(id) {
                pending.push(next);
            }
        }

        true
    }

    /// 普通后继里不是回边（指向自己支配者）的那些。
    pub(crate) fn forward_successors(&self, id: i32) -> Vec<i32> {
        let Some(node) = self.graph.node(id) else {
            return Vec::new();
        };
        node.normal_successors()
            .iter()
            .map(|edge| edge.target)
            .filter(|target| {
                !self
                    .analysis
                    .dominators()
                    .get(&id)
                    .is_some_and(|dominating| dominating.contains(target))
            })
            .collect()
    }

    pub(crate) fn is_dominated_by(&self, candidate: i32, source: i32) -> bool {
        self.analysis
            .dominators()
            .get(&candidate)
            .is_some_and(|dominators| dominators.contains(&source))
    }

    /// 嵌套 `using` / `finally`：`end_catch` 的 landing
    /// 也会走进同一段 `if (obj != null) Dispose()`。选择子或
    /// 正常路径上的 null 检查因此不支配汇合点——catch 同样汇到 return。
    /// 不能改成「两臂都能到达的任意块」——多层选择子会误认到更外层
    /// 的续流。只认两臂独占前缀沿普通边共同走出去的那一块。
    /// 2020.3–6000.3 都是 `catch (Il2CppExceptionWrapper&)`，clang
    /// 给 finally 里的 Dispose 再登记调用点，形状与版本无关。
    pub(crate) fn immediate_exception_side_join(
        &mut self,
        source: i32,
        left: i32,
        right: i32,
        left_distances: &IndexMap<i32, i32>,
        right_distances: &IndexMap<i32, i32>,
    ) -> Option<i32> {
        let mut left_exclusive: IndexSet<i32> = left_distances.keys().copied().collect();
        for key in right_distances.keys() {
            left_exclusive.shift_remove(key);
        }
        left_exclusive.insert(left);
        let mut right_exclusive: IndexSet<i32> = right_distances.keys().copied().collect();
        for key in left_distances.keys() {
            right_exclusive.shift_remove(key);
        }
        right_exclusive.insert(right);
        let left_exits = self.normal_exits_of(&left_exclusive);
        let right_exits = self.normal_exits_of(&right_exclusive);
        let common: Vec<i32> = left_exits
            .iter()
            .copied()
            .filter(|id| right_exits.contains(id) && *id != source && !self.visited.contains(id))
            .collect();
        if common.len() != 1 {
            return None;
        }

        let candidate = common[0];
        let Some(node) = self.graph.node(candidate) else {
            return None;
        };

        let mut from_arms: HashSet<i32> = left_exclusive.iter().copied().collect();
        from_arms.extend(right_exclusive.iter().copied());
        from_arms.insert(source);
        if node.predecessors().iter().all(|edge| {
            edge.kind == StructuredEdgeKind::Exception
                || from_arms.contains(&edge.source)
                || !self.graph.reachable().contains(&edge.source)
        }) {
            Some(candidate)
        } else {
            None
        }
    }

    pub(crate) fn normal_exits_of(&mut self, region: &IndexSet<i32>) -> HashSet<i32> {
        self.effort += region.len() as i64;
        let mut exits: HashSet<i32> = HashSet::new();
        for id in region {
            let Some(node) = self.graph.node(*id) else {
                continue;
            };

            for target in node.normal_successors().iter().map(|edge| edge.target) {
                if !region.contains(&target) {
                    exits.insert(target);
                }
            }
        }

        exits
    }

    /// 这个块本身就是 return/throw。il2cpp 把方法里所有提前退出都跳到同一块，
    /// 复制它会把干净的 if/else 拆碎，所以尾巴去重故意不碰它；归约时把它当成
    /// 出口而不是区域成员。
    pub(crate) fn is_terminal_exit(&self, id: i32) -> bool {
        self.graph.node(id).is_some_and(|node| {
            matches!(
                StructuredStatementFactory::terminator(&node.block).map(|term| &term.kind),
                Some(SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. })
            )
        })
    }

    /// 块里只有一条不带值的 `return`。
    pub(crate) fn is_bare_void_return(&self, id: i32) -> bool {
        self.graph.node(id).is_some_and(|node| {
            node.block.statements.len() == 1
                && matches!(
                    &node.block.statements[0].kind,
                    SemanticStatementKind::Return { value: None }
                )
        })
    }

    pub(crate) fn is_shared_terminal_exit(&self, id: i32) -> bool {
        self.is_terminal_exit(id)
            && self.graph.nodes()[&id].predecessors().len() > 1
            && self.within_copy_budget(&[id])
    }

    /// 空跳板或块本身就是 return/throw。用于决定要不要先走无出口子句。
    pub(crate) fn is_return_clause(&self, id: i32) -> bool {
        if self.is_terminal_exit(id) {
            return true;
        }

        let mut exit = 0;
        self.try_return_trampoline(id, &mut exit)
    }

    pub(crate) fn is_exit_like(&self, id: i32) -> bool {
        let mut exit = 0;
        self.is_terminal_exit(id) || self.try_return_trampoline(id, &mut exit)
    }

    pub(crate) fn is_early_return_against(
        &mut self,
        true_target: i32,
        false_target: i32,
        continuation: i32,
        allowed: &IndexSet<i32>,
    ) -> bool {
        (self.is_return_clause(true_target)
            && self.can_reach(false_target, continuation, allowed)
            && !self.can_reach(true_target, continuation, allowed))
            || (self.is_return_clause(false_target)
                && self.can_reach(true_target, continuation, allowed)
                && !self.can_reach(false_target, continuation, allowed))
    }

    pub(crate) fn is_shared_return_clause(&self, id: i32) -> bool {
        let mut exit = 0;
        self.is_shared_terminal_exit(id)
            || (self.try_return_trampoline(id, &mut exit)
                && self.graph.nodes()[&id].predecessors().len() > 1
                && self.within_copy_budget(&[exit]))
    }

    pub(crate) fn try_return_trampoline(&self, id: i32, exit: &mut i32) -> bool {
        *exit = 0;
        let Some(node) = self.graph.node(id) else {
            return false;
        };
        if node.normal_successors().len() != 1
            || !self.is_terminal_exit(node.normal_successors()[0].target)
            || !StructuredStatementFactory::payload(node).is_empty()
        {
            return false;
        }

        *exit = node.normal_successors()[0].target;
        true
    }

    /// 正在归约某个 try 的体时，这几块抄进体里会有不归最内层那个 catch 管的调用 / throw（见 `throws_past_handler`）。
    /// 那样的收尾在源码里在 try 外：抄进来，它抛的异常就会被这个 catch 接住（PopulateList 的 `OnDeserialized(…); return list;`）。
    /// 不抄，那条边留给循环转移（break / goto）或别的写法。
    pub(crate) fn escapes_innermost_try(&mut self, blocks: &[i32]) -> bool {
        !self.handler_stack.is_empty()
            && blocks.iter().any(|block| {
                self.throws_past_handler(*block, *self.handler_stack.last().expect("non-empty"))
            })
    }

    /// 把共享尾块（或通向它的空跳板）上的 return/throw 抄进当前子句。
    /// 跳板和真正的出口块都记成已消费；主路径若还要走到同一块，仍可再 visit。
    pub(crate) fn try_emit_shared_exit(
        &mut self,
        target: i32,
        statements: &mut Vec<StructuredStatement>,
    ) -> bool {
        let mut body = StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
        if !self.try_emit_shared_exit_out(target, &mut body) {
            return false;
        }

        let StructuredStatement::Block {
            statements: items, ..
        } = &body
        else {
            return false;
        };
        statements.extend(items.iter().cloned());
        true
    }

    pub(crate) fn try_emit_shared_exit_out(
        &mut self,
        target: i32,
        body: &mut StructuredStatement,
    ) -> bool {
        *body = StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
        if self.is_shared_terminal_exit(target) {
            if self.escapes_innermost_try(&[target]) {
                return false;
            }

            self.absorbed.insert(target);
            *body = StructuredStatementFactory::block(
                StructuredStatementFactory::payload(&self.graph.nodes()[&target])
                    .iter()
                    .cloned()
                    .collect::<Vec<_>>(),
            );
            return true;
        }

        let mut exit = 0;
        if !self.try_return_trampoline(target, &mut exit)
            || !self.may_copy_exit(exit)
            || self.escapes_innermost_try(&[target, exit])
        {
            return false;
        }

        self.absorbed.insert(target);
        let edge = self.graph.nodes()[&target].normal_successors()[0].clone();
        self.coverage.cover(&edge);
        // 抄的是出口块的语句。空跳板折叠故意不吃「指向 return」的跳板，
        // 出口块因此永远没人走进去，必须一起记成已消费。
        self.absorbed.insert(exit);
        *body = StructuredStatementFactory::block(
            StructuredStatementFactory::payload(&self.graph.nodes()[&exit])
                .iter()
                .cloned()
                .collect::<Vec<_>>(),
        );
        true
    }

    /// 把独占或共享尾块上的 return/throw 抄进当前子句。
    /// 单前驱的尾块抄走之后不会再有人走进去，必须记成已消费，否则
    /// `TryBuild` 会把整份方法打回 goto。
    pub(crate) fn try_emit_exit(
        &mut self,
        target: i32,
        statements: &mut Vec<StructuredStatement>,
    ) -> bool {
        if !self.is_terminal_exit(target)
            || !self.may_copy_exit(target)
            || self.escapes_innermost_try(&[target])
        {
            return false;
        }

        statements.extend(
            StructuredStatementFactory::payload(&self.graph.nodes()[&target])
                .iter()
                .cloned(),
        );

        let predecessors = self.graph.nodes()[&target].predecessors().to_vec();
        if predecessors.len() <= 1
            || predecessors.iter().all(|edge| {
                self.visited.contains(&edge.source) || self.absorbed.contains(&edge.source)
            })
        {
            self.absorbed.insert(target);
        }

        true
    }

    /// 编译器把若干 case / 提前 return 的「做事 + return」尾巴并到同一段。
    /// 它不是某个 if 的真汇合点（光秃 return 才是），圈进任一臂都会让两臂重叠，
    /// 整份方法只能摊成 goto。当出口抄进各自的 if。
    pub(crate) const MAXIMUM_EXIT_REGION_BLOCKS: usize = 8;

    pub(crate) const MAXIMUM_EXIT_REGION_STATEMENTS: usize = 24;

    // 两条前驱经常是真汇合：if/else 的汇合，或 Update 里两条守卫共享的 cancel。
    // 那种尾巴必须留在原处，ConditionMerge 才能收成 `if (a && b)`。
    // 三条及以上才是编译器把多个 case 并到同一段「做事 + return」。
    pub(crate) fn is_shared_terminating_tail(&mut self, id: i32) -> bool {
        let Some(node) = self.graph.node(id) else {
            return false;
        };
        if node.predecessors().len() <= 2 {
            return false;
        }
        let mut region: HashSet<i32> = HashSet::new();
        if !self.try_collect_terminating_region(id, &mut region) {
            return false;
        }
        region.len() > 1 && {
            let region_vec: Vec<i32> = region.iter().copied().collect();
            self.within_copy_budget(&region_vec)
        }
    }

    pub(crate) fn strip_shared_exits(&mut self, region: &IndexSet<i32>) -> IndexSet<i32> {
        let mut exits: HashSet<i32> = HashSet::new();
        for id in region.iter().copied().collect::<Vec<_>>() {
            if self.is_exit_like(id)
                && !self.is_exclusive_conditional_exit(id)
                && self.may_copy_exit(id)
            {
                exits.insert(id);
                continue;
            }

            if self.is_shared_terminating_tail(id) || self.is_shared_return_clause(id) {
                let mut tail: HashSet<i32> = HashSet::new();
                if self.try_collect_terminating_region(id, &mut tail) {
                    exits.extend(tail);
                }
            }
        }

        region
            .iter()
            .copied()
            .filter(|id| !exits.contains(id))
            .collect()
    }

    /// 嵌套 using 的 `if (exc == null) 继续 finally else 再抛`：再抛
    /// 是这个 if 的独占臂，常常是单块 throw。按共享出口剥掉之后，父层
    /// 选择子的 allowed 里没有它，内层 if 分派 `剥空`。
    ///
    /// 真正的共享 return 有多条普通前驱（多个 case 并到同一段）。
    /// 只有一个普通前驱、且那是二路条件、另一臂还要继续走时，这是臂，
    /// 不是共享尾巴。判据只看边，与 Unity / metadata 版本无关。
    pub(crate) fn is_exclusive_conditional_exit(&self, id: i32) -> bool {
        let Some(node) = self.graph.node(id) else {
            return false;
        };

        // 内层分派按臂单独剥离时，if 本身不在 {throw} 里。
        // 只认全局唯一普通前驱：再抛只有那一个 if 走进来。
        let mut predecessors: Vec<i32> = Vec::new();
        for edge in node.predecessors() {
            if edge.kind != StructuredEdgeKind::Exception && !predecessors.contains(&edge.source) {
                predecessors.push(edge.source);
            }
        }
        if predecessors.len() != 1 {
            return false;
        }
        let Some(pred) = self.graph.node(predecessors[0]) else {
            return false;
        };

        let mut arms: Vec<i32> = Vec::new();
        for edge in pred.normal_successors() {
            if !arms.contains(&edge.target) {
                arms.push(edge.target);
            }
        }
        if arms.len() != 2 || !arms.contains(&id) {
            return false;
        }

        let other = if arms[0] == id { arms[1] } else { arms[0] };
        // 两臂都是 return/throw：那是 catch 匹配臂末尾的
        // `if (exc == null) return; else throw;`，应继续当共享出口剥掉，
        // 让外层选择子走无出口子句，landing 才不会 leftover。
        // 另一臂还要继续清理（跳进 finally / 下一层选择子）时，再抛才是
        // 必须留在区域内的独占臂。
        !self.is_exit_like(other)
    }

    /// 共享 return 可以剥，但受 LSDA 保护的收尾块不行：它的落地点还在臂里，
    /// 剥掉之后 catch 里的 invoke 没有处理器，落地点变成 leftover。
    pub(crate) fn strip_shared_exits_keeping_guards(
        &mut self,
        region: &IndexSet<i32>,
    ) -> IndexSet<i32> {
        let mut stripped = self.strip_shared_exits(region);
        let removed: Vec<i32> = region
            .iter()
            .copied()
            .filter(|id| !stripped.contains(id))
            .collect();
        for id in removed {
            let Some(node) = self.graph.node(id).cloned() else {
                continue;
            };
            let Some(guard) = Self::exception_edge_of(&node) else {
                continue;
            };

            let handler = self.fold_handler(guard.target);
            if region.contains(&guard.target) || region.contains(&handler) {
                stripped.insert(id);
            }
        }

        stripped
    }

    /// Itanium LSDA 落地点按选择子分派：一臂是匹配的 catch，另一臂继续
    /// unwind，两臂常在同一段 cleanup 汇合。clang 给 catch 里的 invoke 再
    /// 登记调用点，落地点也跳进这段 cleanup。
    ///
    /// 普通 ReachArm 会把这段尾巴算进两臂，if 因重叠退回 goto。按「谁沿
    /// 普通边先走到」切开：只有异常边能到的那一侧不拥有这块，走进去时
    /// 再抄一份尾巴。判据看边和可达性，跟 Unity / metadata 版本无关——
    /// 2020.3–6000.3 都是 `catch (Il2CppExceptionWrapper&)`。
    /// 只处理异常侧分派（源块本身普通不可达），不动普通 if/else。
    pub(crate) fn try_partition_catch_dispatch_arms(
        &mut self,
        source: i32,
        true_start: i32,
        false_start: i32,
        allowed: &IndexSet<i32>,
        true_region: &mut IndexSet<i32>,
        false_region: &mut IndexSet<i32>,
    ) -> bool {
        *true_region = IndexSet::new();
        *false_region = IndexSet::new();
        if self.graph.reachable().contains(&source) {
            return false;
        }

        let true_all = self.reach_arm(true_start, allowed);
        let false_all = self.reach_arm(false_start, allowed);
        let overlaps = true_all.iter().any(|id| false_all.contains(id));
        if true_all.is_empty() || false_all.is_empty() || !overlaps {
            return false;
        }

        let mut true_owned: HashSet<i32> = true_all
            .iter()
            .copied()
            .filter(|id| !false_all.contains(id))
            .collect();
        let mut false_owned: HashSet<i32> = false_all
            .iter()
            .copied()
            .filter(|id| !true_all.contains(id))
            .collect();
        let overlap: Vec<i32> = true_all
            .iter()
            .copied()
            .filter(|id| false_all.contains(id))
            .collect();
        for id in &overlap {
            let via_true = self.can_reach(true_start, *id, allowed);
            let via_false = self.can_reach(false_start, *id, allowed);
            if via_true && !via_false {
                true_owned.insert(*id);
            } else if via_false && !via_true {
                false_owned.insert(*id);
            }
        }

        let mut changed = true;
        while changed {
            changed = false;
            for id in &overlap {
                if true_owned.contains(id) || false_owned.contains(id) {
                    continue;
                }
                let Some(node) = self.graph.node(*id) else {
                    continue;
                };

                let from_true = node
                    .predecessors()
                    .iter()
                    .any(|edge| true_owned.contains(&edge.source));
                let from_false = node
                    .predecessors()
                    .iter()
                    .any(|edge| false_owned.contains(&edge.source));
                if from_true == from_false {
                    continue;
                }

                if from_true {
                    true_owned.insert(*id);
                } else {
                    false_owned.insert(*id);
                }
                changed = true;
            }
        }

        // 剩下的重叠只经异常边到达：嵌套 landing 和「不是我的异常」臂
        // 共用的 cleanup。不归任何一侧——走进去的臂各抄一份。
        // 以前这里整段放弃，personality 选择子永远切不开。
        let true_owned_set: IndexSet<i32> = true_owned.into_iter().collect();
        let false_owned_set: IndexSet<i32> = false_owned.into_iter().collect();
        *true_region = self.strip_shared_exits_keeping_guards(&true_owned_set);
        *false_region = self.strip_shared_exits_keeping_guards(&false_owned_set);
        let disjoint = !true_region.iter().any(|id| false_region.contains(id));
        !true_region.is_empty() && !false_region.is_empty() && disjoint
    }

    pub(crate) fn try_catch_dispatch_arms(
        &mut self,
        branch: &SemanticStatement,
        true_edge: &StructuredControlFlowEdge,
        false_edge: &StructuredControlFlowEdge,
        allowed: &IndexSet<i32>,
        loop_ctx: Option<&LoopContext>,
        statements: &mut Vec<StructuredStatement>,
        next: &mut Option<i32>,
    ) -> bool {
        *next = None;
        let (branch_condition, branch_evidence) = match &branch.kind {
            SemanticStatementKind::ConditionalBranch { condition, .. } => {
                (condition.clone(), branch.evidence.clone())
            }
            _ => unreachable!("branch is ConditionalBranch"),
        };
        let true_arm_region = self.reach_arm(true_edge.target, allowed);
        let mut true_region = self.strip_shared_exits_keeping_guards(&true_arm_region);
        let false_arm_region = self.reach_arm(false_edge.target, allowed);
        let mut false_region = self.strip_shared_exits_keeping_guards(&false_arm_region);
        if true_region.is_empty() || false_region.is_empty() {
            self.note_failure(&format!(
                "B{} catch dispatch arm is empty (true={} false={})",
                true_edge.source,
                true_region.len(),
                false_region.len()
            ));
            return false;
        }

        let regions_overlap = true_region.iter().any(|id| false_region.contains(id));
        if regions_overlap
            && !self.try_partition_catch_dispatch_arms(
                true_edge.source,
                true_edge.target,
                false_edge.target,
                allowed,
                &mut true_region,
                &mut false_region,
            )
        {
            self.note_failure(&format!(
                "B{} catch dispatch arms overlap and cannot be split (B{}/B{})",
                true_edge.source, true_edge.target, false_edge.target
            ));
            return false;
        }

        let before = self.snapshot_state();
        if true_region.iter().any(|id| false_region.contains(id)) {
            self.note_failure(&format!(
                "B{} catch dispatch arm reduction failed (true={} false={})",
                true_edge.source,
                true_region.len(),
                false_region.len()
            ));
            return false;
        }

        let true_reach = self.reach_arm(true_edge.target, allowed);
        let false_reach = self.reach_arm(false_edge.target, allowed);
        let shared: HashSet<i32> = true_reach
            .iter()
            .copied()
            .filter(|id| false_reach.contains(id))
            .collect();
        let false_owns_shared = false_region.iter().any(|id| shared.contains(id));
        let true_owns_shared = true_region.iter().any(|id| shared.contains(id));
        let mut then_terminal =
            StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
        let mut else_terminal =
            StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
        let false_first = false_owns_shared && !true_owns_shared;
        let mut reached = false;
        let sequences_ok = if false_first {
            self.try_sequence(
                false_edge.target,
                None,
                &false_region.clone(),
                loop_ctx,
                None,
                &mut else_terminal,
                &mut reached,
            ) && self.try_sequence(
                true_edge.target,
                None,
                &true_region.clone(),
                loop_ctx,
                None,
                &mut then_terminal,
                &mut reached,
            )
        } else {
            self.try_sequence(
                true_edge.target,
                None,
                &true_region.clone(),
                loop_ctx,
                None,
                &mut then_terminal,
                &mut reached,
            ) && self.try_sequence(
                false_edge.target,
                None,
                &false_region.clone(),
                loop_ctx,
                None,
                &mut else_terminal,
                &mut reached,
            )
        };
        if !sequences_ok {
            self.note_failure(&format!(
                "B{} catch dispatch arm reduction failed (true={} false={})",
                true_edge.source,
                true_region.len(),
                false_region.len()
            ));
            self.restore_state(before);
            return false;
        }

        self.coverage.cover(true_edge);
        self.coverage.cover(false_edge);
        statements.push(StructuredStatement::If {
            condition: branch_condition,
            then: Box::new(then_terminal),
            otherwise: Some(Box::new(else_terminal)),
            evidence: branch_evidence,
        });
        true
    }

    /// 只经异常边到达、且有两条以上异常侧前驱的收尾段：catch 分派两臂
    /// 共享的 cleanup，或嵌套落地点并进另一臂的尾巴。
    pub(crate) fn is_shared_exception_cleanup(&mut self, id: i32) -> bool {
        if self.graph.reachable().contains(&id) {
            return false;
        }
        let Some(node) = self.graph.node(id) else {
            return false;
        };

        let exception_side_preds = node
            .predecessors()
            .iter()
            .filter(|edge| {
                self.graph
                    .reachable_with_exceptions()
                    .contains(&edge.source)
                    && !self.graph.reachable().contains(&edge.source)
            })
            .count();
        if exception_side_preds < 2 {
            return false;
        }

        let mut tail: HashSet<i32> = HashSet::new();
        self.is_terminal_exit(id)
            || self.is_shared_return_clause(id)
            || self.try_collect_terminating_region(id, &mut tail)
    }

    /// catch 走进 using / finally 已经发出的 Dispose / return。
    /// 只在从异常侧出发的归约里认：正常路径上的二次访问仍是抢块。
    /// 块必须同时有正常前驱和异常侧前驱，并且是一小段自终结尾巴。
    pub(crate) fn is_finally_shared_cleanup(&mut self, walk_start: i32, id: i32) -> bool {
        if self.graph.reachable().contains(&walk_start) || !self.graph.reachable().contains(&id) {
            return false;
        }
        let Some(node) = self.graph.node(id) else {
            return false;
        };
        if node
            .predecessors()
            .iter()
            .all(|edge| self.graph.reachable().contains(&edge.source))
        {
            return false;
        }

        let mut tail: HashSet<i32> = HashSet::new();
        self.is_terminal_exit(id)
            || self.is_shared_return_clause(id)
            || self.try_collect_terminating_region(id, &mut tail)
    }

    /// 从 `start` 出发的一小段闭包：无环、叶子全是 return/throw。
    /// 这就是编译器合并出来的 case 尾巴，可以整段抄进 if。
    pub(crate) fn try_collect_terminating_region(
        &self,
        start: i32,
        region: &mut HashSet<i32>,
    ) -> bool {
        *region = HashSet::new();
        if !self.graph.node(start).is_some() {
            return false;
        }

        let mut pending: Vec<i32> = vec![start];
        let mut statements_count: usize = 0;
        while let Some(current) = pending.pop() {
            if !region.insert(current) {
                continue;
            }

            if region.len() > Self::MAXIMUM_EXIT_REGION_BLOCKS {
                return false;
            }
            let Some(node) = self.graph.node(current) else {
                return false;
            };

            statements_count += node.block.statements.len();
            if statements_count > Self::MAXIMUM_EXIT_REGION_STATEMENTS {
                return false;
            }

            let terminator = StructuredStatementFactory::terminator(&node.block);
            if matches!(
                terminator.map(|term| &term.kind),
                Some(SemanticStatementKind::IndirectBranch { .. })
            ) {
                return false;
            }

            if matches!(
                terminator.map(|term| &term.kind),
                Some(SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. })
            ) {
                continue;
            }

            if !matches!(
                terminator.map(|term| &term.kind),
                Some(
                    SemanticStatementKind::Branch { .. }
                        | SemanticStatementKind::ConditionalBranch { .. }
                )
            ) {
                return false;
            }

            for target in node.normal_successors().iter().map(|edge| edge.target) {
                if target == start {
                    return false;
                }

                pending.push(target);
            }
        }

        if region.is_empty()
            || self.region_has_cycle(region)
            || !region.iter().any(|id| self.is_terminal_exit(*id))
        {
            return false;
        }

        for id in region.iter().copied().collect::<Vec<_>>() {
            for edge in self.graph.nodes()[&id].normal_successors() {
                if !region.contains(&edge.target) {
                    return false;
                }
            }
        }

        true
    }

    pub(crate) fn absorb_exception_cleanup_handlers(&self, region: &mut HashSet<i32>) {
        let mut pending: VecDeque<i32> = VecDeque::new();
        for id in region.iter().copied().collect::<Vec<_>>() {
            let Some(node) = self.graph.node(id) else {
                continue;
            };

            for edge in node.successors() {
                if edge.kind == StructuredEdgeKind::Exception
                    && !self.graph.reachable().contains(&edge.target)
                {
                    pending.push_back(edge.target);
                }
            }
        }

        while let Some(id) = pending.pop_front() {
            if region.len() >= Self::MAXIMUM_EXIT_REGION_BLOCKS
                || !region.insert(id)
                || self.graph.reachable().contains(&id)
            {
                continue;
            }
            let Some(node) = self.graph.node(id) else {
                continue;
            };

            if self.is_terminal_exit(id) {
                continue;
            }

            for edge in node.successors() {
                if !self.graph.reachable().contains(&edge.target) {
                    pending.push_back(edge.target);
                }
            }
        }
    }

    pub(crate) fn region_has_cycle(&self, region: &HashSet<i32>) -> bool {
        for id in region.iter().copied().collect::<Vec<_>>() {
            let mut seen: HashSet<i32> = HashSet::new();
            let mut pending: VecDeque<i32> = VecDeque::new();
            for next in self.graph.nodes()[&id]
                .normal_successors()
                .iter()
                .map(|edge| edge.target)
                .filter(|target| region.contains(target))
            {
                pending.push_back(next);
            }

            while let Some(current) = pending.pop_front() {
                if current == id {
                    return true;
                }

                if !seen.insert(current) {
                    continue;
                }

                for next in self.graph.nodes()[&current]
                    .normal_successors()
                    .iter()
                    .map(|edge| edge.target)
                    .filter(|target| region.contains(target))
                {
                    pending.push_back(next);
                }
            }
        }

        false
    }

    pub(crate) fn try_emit_exit_region(
        &mut self,
        target: i32,
        loop_ctx: Option<&LoopContext>,
        statements: &mut Vec<StructuredStatement>,
    ) -> bool {
        // 区域里有 goto 的落点（切点 / 跳转标签）时不抄：标签只能发一次，抄出来的那份要么重复标签、要么让 goto 落空。
        let mut region: HashSet<i32> = HashSet::new();
        let collect_ok = self.try_collect_terminating_region(target, &mut region);
        if !collect_ok
            || region.len() <= 1
            || {
                let region_vec: Vec<i32> = region.iter().copied().collect();
                !self.within_copy_budget(&region_vec)
            }
            || region
                .iter()
                .any(|id| self.cut_targets.contains(id) || self.jump_labels.contains(id))
            || self.escapes_innermost_try(&region.iter().copied().collect::<Vec<_>>())
        {
            return false;
        }

        // 异常侧共享 cleanup 自己也受 LSDA 保护：抄尾巴时把只经异常边
        // 到达的 handler 一并带上，否则体内 try 报「处理器不在区域」。
        self.absorb_exception_cleanup_handlers(&mut region);
        if region.len() > Self::MAXIMUM_EXIT_REGION_BLOCKS {
            return false;
        }

        let allowed: IndexSet<i32> = region.iter().copied().collect();
        let before = self.snapshot_state();
        // 已经抄进别的臂（记成 absorbed）的尾巴再抄一份：照样从头走一遍，否则一进门就被当成「已到 stop」，
        // 这一份抄出来是空的。
        for id in region.iter().copied().collect::<Vec<_>>() {
            self.visited.remove(&id);
            self.absorbed.remove(&id);
        }

        let mut body = StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
        let mut reached = false;
        if !self.try_sequence(
            target,
            None,
            &allowed,
            loop_ctx,
            None,
            &mut body,
            &mut reached,
        ) {
            self.restore_state(before);
            return false;
        }

        for id in region.iter().copied().collect::<Vec<_>>() {
            self.absorbed.insert(id);
        }

        let StructuredStatement::Block {
            statements: items, ..
        } = &body
        else {
            return false;
        };
        statements.extend(items.iter().cloned());

        true
    }

    /// 尾块上的语句已经被某条 `if` 抄走过，且所有进来的边都记过账。
    /// 再要求走进这个块，只会把已经归约好的 if/return 链整份作废。
    pub(crate) fn can_absorb_copied_exit(&mut self, id: i32) -> bool {
        if !self.is_terminal_exit(id)
            && !self.is_return_clause(id)
            && !self.is_shared_terminating_tail(id)
        {
            return false;
        }

        let incoming: Vec<StructuredControlFlowEdge> = self.graph.nodes()[&id]
            .predecessors()
            .iter()
            .filter(|edge| self.graph.reachable().contains(&edge.source))
            .cloned()
            .collect();
        !incoming.is_empty()
            && incoming.iter().all(|edge| {
                self.coverage
                    .covered()
                    .contains(&ControlFlowEdgeIdentity::from_edge(edge))
            })
    }

    /// 正在归约 switch 分支的循环上下文（按引用计数）：在这些分支里，到该循环出口的边不能写成 `break`——
    /// C# 的 `break` 在 switch 里只跳出 switch。分支里的循环自己另有上下文，不受影响。
    pub(crate) fn enter_switch_arms(&mut self, loop_ctx: Option<&LoopContext>) {
        if let Some(lp) = loop_ctx {
            let key = lp as *const LoopContext as usize;
            *self.switch_arm_loops.entry(key).or_insert(0) += 1;
        }
    }

    pub(crate) fn leave_switch_arms(&mut self, loop_ctx: Option<&LoopContext>) {
        if let Some(lp) = loop_ctx {
            let key = lp as *const LoopContext as usize;
            if let Some(depth) = self.switch_arm_loops.get(&key).copied() {
                if depth <= 1 {
                    self.switch_arm_loops.remove(&key);
                } else {
                    self.switch_arm_loops.insert(key, depth - 1);
                }
            }
        }
    }

    /// 离开循环：平常是 `break`；在这个循环里的 switch 分支中写成到循环出口的 goto，标签在出口块上发出。
    pub(crate) fn loop_exit_transfer(
        &mut self,
        loop_ctx: &LoopContext,
        evidence: &EvidenceSet,
    ) -> StructuredStatement {
        let key = loop_ctx as *const LoopContext as usize;
        if self.switch_arm_loops.get(&key).copied().unwrap_or(0) > 0 {
            self.cut_targets.insert(loop_ctx.exit);
            return StructuredStatement::Goto {
                target_label: Arc::from(format!("B{}", loop_ctx.exit)),
                evidence: evidence.clone(),
            };
        }

        StructuredStatement::Break {
            evidence: evidence.clone(),
        }
    }

    pub(crate) fn snapshot_state(&self) -> (Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>) {
        (
            self.visited.iter().collect(),
            self.absorbed.iter().collect(),
            self.cut_targets.iter().collect(),
            self.jump_labels.iter().collect(),
        )
    }

    pub(crate) fn restore_state(&mut self, snapshot: (Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>)) {
        Self::replace_set(&mut self.visited, &snapshot.0);
        Self::replace_set(&mut self.absorbed, &snapshot.1);
        Self::replace_set(&mut self.cut_targets, &snapshot.2);
        Self::replace_set(&mut self.jump_labels, &snapshot.3);
    }

    pub(crate) fn replace_set(target: &mut BlockSet, items: &[i32]) {
        target.clear();
        for id in items {
            target.insert(*id);
        }
    }

    /// 到各块的前向距离，只供 `find_weak_join` 用。
    ///
    /// 刻意不走回边：循环里绕一圈几乎能"到达"任何块，把那种块当成弱汇合会让
    /// `if (bad) continue;` 的 continue 臂被要求走到它跳过的那段代码去。
    /// 与 tail duplication 的 ReachesForward 同规。
    pub(crate) fn distances(&mut self, start: i32, allowed: &IndexSet<i32>) -> IndexMap<i32, i32> {
        let mut distances: IndexMap<i32, i32> = IndexMap::new();
        let mut pending: VecDeque<(i32, i32)> = VecDeque::new();
        if allowed.contains(&start) {
            pending.push_back((start, 0));
        }

        while let Some((block, distance)) = pending.pop_front() {
            self.effort += 1;
            if distances.contains_key(&block) {
                continue;
            }
            distances.insert(block, distance);

            let Some(node) = self.graph.node(block) else {
                continue;
            };
            for target in node
                .normal_successors()
                .iter()
                .map(|edge| edge.target)
                .filter(|target| allowed.contains(target))
            {
                if self
                    .analysis
                    .dominators()
                    .get(&block)
                    .is_some_and(|dominating| dominating.contains(&target))
                {
                    continue;
                }

                pending.push_back((target, distance + 1));
            }
        }

        distances
    }

    pub(crate) fn can_reach(&mut self, start: i32, target: i32, allowed: &IndexSet<i32>) -> bool {
        if start == target {
            return true;
        }

        let generation = self.next_reach_generation();
        let mut pending: SmallVec<[i32; 16]> = SmallVec::new();
        if allowed.contains(&start) {
            pending.push(start);
        }

        while let Some(current) = pending.pop() {
            self.effort += 1;
            let Some(index) = self.graph.node_index(current) else {
                continue;
            };
            if self.reach_seen[index] == generation {
                continue;
            }
            self.reach_seen[index] = generation;

            let successors: SmallVec<[i32; 8]> = self
                .graph
                .nodes()
                .get(&current)
                .map(|node| {
                    node.normal_successors()
                        .iter()
                        .map(|edge| edge.target)
                        .collect()
                })
                .unwrap_or_default();
            for successor in successors {
                if successor == target {
                    return true;
                }

                if allowed.contains(&successor) {
                    if let Some(next_index) = self.graph.node_index(successor) {
                        if self.reach_seen[next_index] != generation {
                            pending.push(successor);
                        }
                    }
                }
            }
        }

        false
    }

    /// 取一个新的访问代号（`reach_seen` 按稠密下标记代号，省掉每次调用的集合分配）。
    fn next_reach_generation(&mut self) -> u32 {
        let node_count = self.graph.nodes().len();
        if self.reach_seen.len() < node_count {
            self.reach_seen.resize(node_count, 0);
        }
        self.reach_generation = self.reach_generation.wrapping_add(1);
        if self.reach_generation == 0 {
            for slot in self.reach_seen.iter_mut() {
                *slot = 0;
            }
            self.reach_generation = 1;
        }
        self.reach_generation
    }

    pub(crate) fn reach_arm(&self, start: i32, allowed: &IndexSet<i32>) -> IndexSet<i32> {
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: SmallVec<[i32; 16]> = SmallVec::new();
        if allowed.contains(&start) {
            pending.push(start);
        }

        while let Some(current) = pending.pop() {
            if !seen.insert(current) {
                continue;
            }

            // 异常边也走：受保护块的落地点属于同一个臂——源码里 catch 就写在
            // try 旁边。不纳进来，臂内的 try/catch 就没有落地点可归约，
            // 那条异常边会留成覆盖缺口，整份退回 goto。
            let Some(node) = self.graph.node(current) else {
                continue;
            };
            for target in node.successors().iter().map(|edge| edge.target) {
                if allowed.contains(&target) && !seen.contains(&target) {
                    pending.push(target);
                }
            }
        }

        seen.into_iter().collect()
    }

    /// 这段直落进 do-while 的条件块（ContinueTarget）收尾：条件块载荷（i++、重读 Count）要写在体末。
    /// 直线边和 if / switch 的汇合已经各自写过（体末正是那批对象），无出口子句等其余形状走到 stop 时在这里补；
    /// 体末以跳转收尾（return / break / continue）就不会落到条件块，不补。
    pub(crate) fn append_continue_prelude(
        stop: Option<i32>,
        loop_ctx: Option<&LoopContext>,
        statements: &mut Vec<StructuredStatement>,
    ) {
        let Some(lp) = loop_ctx else {
            return;
        };
        if stop != Some(lp.continue_target) {
            return;
        }

        for statement in lp.continue_prelude.iter() {
            statements.push(statement.clone());
        }
    }

    pub(crate) fn try_loop_transfer(
        &mut self,
        edge: &StructuredControlFlowEdge,
        loop_ctx: Option<&LoopContext>,
        statements: &mut Vec<StructuredStatement>,
    ) -> bool {
        let Some(lp) = loop_ctx else {
            return false;
        };

        if edge.target == lp.continue_target {
            Self::append_continue_prelude(Some(edge.target), Some(lp), statements);
            statements.push(StructuredStatement::Continue {
                evidence: edge.evidence.clone(),
            });
            return true;
        }

        if let Some(increment) = lp.increment_target
            && edge.target == increment
        {
            if !lp.increment_prelude.is_empty() {
                for statement in lp.increment_prelude.iter() {
                    statements.push(statement.clone());
                }
            }

            statements.push(StructuredStatement::Continue {
                evidence: edge.evidence.clone(),
            });
            return true;
        }

        if lp
            .continue_trampolines
            .as_ref()
            .is_some_and(|trampolines| trampolines.contains(&edge.target))
        {
            statements.push(StructuredStatement::Continue {
                evidence: edge.evidence.clone(),
            });
            return true;
        }

        if edge.target == lp.header && edge.target != lp.continue_target {
            statements.push(StructuredStatement::Continue {
                evidence: edge.evidence.clone(),
            });
            return true;
        }

        if edge.target == lp.exit {
            let transfer = self.loop_exit_transfer(lp, &edge.evidence);
            statements.push(transfer);
            return true;
        }

        // 多出口循环的次要续流：while/do-while 只允许唯一续流，但 `for` 的递增块、
        // 「命中就跳回测试」这类出口会各自跳回同一段循环头链。它们写成显式 goto，
        // 标签由外层区域在走到那块时发出——比把整份方法摊平好得多。
        if lp
            .extra_exits
            .as_ref()
            .is_some_and(|extra| extra.contains(&edge.target))
        {
            statements.push(StructuredStatement::Goto {
                target_label: Arc::from(format!("B{}", edge.target)),
                evidence: edge.evidence.clone(),
            });
            return true;
        }

        false
    }

    /// 复合结构的续流 `target` 就是当前循环的 continue 落点（环头、公共尾、递增块、空跳板）：写成 `continue`。
    /// 与 `try_loop_transfer` 对直线边的规则一致，只是这里没有边——那条边已经在复合结构里（内层循环的出口边等）覆盖过了。
    pub(crate) fn try_loop_follow_transfer(
        &mut self,
        target: i32,
        loop_ctx: &LoopContext,
        statements: &mut Vec<StructuredStatement>,
    ) -> bool {
        let evidence = StructuredStatementFactory::node_evidence(&self.graph.nodes()[&target]);
        if target == loop_ctx.continue_target {
            Self::append_continue_prelude(Some(target), Some(loop_ctx), statements);
            statements.push(StructuredStatement::Continue { evidence });
            return true;
        }

        if let Some(increment) = loop_ctx.increment_target
            && target == increment
        {
            if !loop_ctx.increment_prelude.is_empty() {
                for statement in loop_ctx.increment_prelude.iter() {
                    statements.push(statement.clone());
                }
            }

            statements.push(StructuredStatement::Continue { evidence });
            return true;
        }

        if (loop_ctx
            .continue_trampolines
            .as_ref()
            .is_some_and(|trampolines| trampolines.contains(&target)))
            || target == loop_ctx.header
        {
            statements.push(StructuredStatement::Continue { evidence });
            return true;
        }

        false
    }
}

// StructuredCxxPersonality 已落地（structured_cxx_personality.rs），桩删除、改走原函数。
