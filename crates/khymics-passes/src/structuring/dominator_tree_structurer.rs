//! Port of `Khymics.Decompiler/Structuring/DominatorTreeStructurer.cs` (1855 lines):
//! 可约 CFG 的支配树结构化（Ramsey, "Beyond Relooper", ICFP 2022），区域归约失败后、
//! 摊平成「每块一个标签 + goto」之前的回退。
//!
//! NOTE(port): C# 发射途中的 `StructureFailure` 异常在 Rust 以 `Result<_, String>`
//! 沿 `DoTree`/`Translate` 递归回传（`Emit` 同口径转成 reason 后返回 `None`）；
//! C# 的 `RuntimeHelpers.EnsureSufficientExecutionStack`（`InsufficientExecutionStackException`
//! → "支配树过深"）在 Rust 无对应可捕获面，深支配树递归溢出即中止，此面未镜像。

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk, SemanticMethod,
    SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};

use super::control_flow_analysis::ControlFlowAnalysis;
use super::control_flow_coverage_verifier::EdgeCoverageTracker;
use super::control_flow_graph::{
    ControlFlowGraph, ControlFlowNode, StructuredControlFlowEdge, StructuredEdgeKind,
};
use super::goto_label_scope::GotoLabelScope;
use super::semantic_local_collector::SemanticLocalCollector;
use super::structured_ast::StructuredStatement;
use super::structured_local_numbering::StructuredLocalNumbering;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::SwitchStructure;

/// C# `DominatorTreeStructurer`（internal sealed class）。
/// NOTE(port): C# 持 `SemanticMethod`/`ControlFlowGraph` 引用并在构造时收下
/// `EdgeCoverageTracker` 引用；Rust 三者皆存引用（`SemanticMethod` 不可 Clone），
/// 生命周期绑到溯源对象上，`coverage` 的写入对调用方可见，与 C# 同口径。
pub struct DominatorTreeStructurer<'a> {
    method: &'a SemanticMethod,
    graph: &'a ControlFlowGraph,
    coverage: &'a mut EdgeCoverageTracker,

    rpo: Vec<i32>,
    order: HashMap<i32, i32>,
    idom: HashMap<i32, i32>,
    dom_children: HashMap<i32, Vec<i32>>,
    pre: HashMap<i32, i32>,
    post: HashMap<i32, i32>,

    // 自然循环：头 → 节点集；节点 → 最内层循环头；头 → 外层循环头。
    loops: HashMap<i32, HashSet<i32>>,
    innermost: HashMap<i32, i32>,
    parent_loop: HashMap<i32, i32>,

    labelled: HashSet<i32>,
    exit_of: HashMap<i32, i32>,
    children: HashMap<i32, Vec<i32>>,
    first_exit: HashMap<i32, i32>,

    // switch 块 → 紧跟 switch 语句的那个合流子（case 里跳过去就是 break）。
    switch_join: HashMap<i32, i32>,
    join_targets: HashSet<i32>,

    // 发射状态。每轮重置；cross_loop / cross_break 跨轮只增不减。
    emitted: HashSet<i32>,
    open_loops: Vec<i32>,
    cross_loop: HashSet<i32>,
    cross_break: HashSet<i32>,

    // 有入口不能写成 break 的 switch 合流子：它的所有入口都用 goto（跨轮只增不减）。
    join_needs_goto: HashSet<i32>,
    open_switch_joins: HashMap<i64, i32>,
    join_grew: bool,
    breakable: i64,
    next_switch: i32,

    // 异常保护映射：受保护块 → (折叠后处理器块, 异常边)；纯转发落地点蹦床不单独发射，覆盖其边后计入已覆盖集合。
    exception_guards: HashMap<i32, (i32, StructuredControlFlowEdge)>,
    exception_handlers: HashSet<i32>,
    folded_trampolines: HashSet<i32>,
    trampoline_edges: HashMap<i32, Vec<StructuredControlFlowEdge>>,
    next_synthetic_local: i32,
}

/// <summary>
/// 正在写的一张语句表。表里此前（或外层表里、直到最内层 while 体为止）已有跨位置标签时，
/// 下游可能把这之后的代码当共享尾巴抄进别处：`NoContinue` 表示可能抄进别的循环，
/// 这里的 <c>continue</c> 写成 goto 循环头；`NoBreak` 表示可能抄进别的
/// 循环或 switch，这里的 <c>break</c> 写成 goto 出口。抄到哪里都指同一处。
/// </summary>
struct Sink {
    items: Vec<StructuredStatement>,
    no_continue: bool,
    no_break: bool,
}

impl Sink {
    fn new(no_continue: bool, no_break: bool) -> Self {
        Self {
            items: Vec::new(),
            no_continue,
            no_break,
        }
    }

    /// <summary>嵌在本表某句里的子表（if 臂、case 体）：继承本表此刻的限制。</summary>
    fn nested(&self) -> Sink {
        Sink::new(self.no_continue, self.no_break)
    }

    /// <summary>接在本表后面的一段（if 之后的另一臂）：它里面的跨位置标签同样限制本表其后的代码。</summary>
    fn append(&mut self, continuation: Sink) {
        self.items.extend(continuation.items);
        self.no_continue |= continuation.no_continue;
        self.no_break |= continuation.no_break;
    }
}

impl<'a> DominatorTreeStructurer<'a> {
    fn new_internal(
        method: &'a SemanticMethod,
        graph: &'a ControlFlowGraph,
        coverage: &'a mut EdgeCoverageTracker,
    ) -> Self {
        Self {
            next_synthetic_local: StructuredLocalNumbering::next_outer_id(
                SemanticLocalCollector::collect(method),
            ),
            method,
            graph,
            coverage,
            rpo: Vec::new(),
            order: HashMap::new(),
            idom: HashMap::new(),
            dom_children: HashMap::new(),
            pre: HashMap::new(),
            post: HashMap::new(),
            loops: HashMap::new(),
            innermost: HashMap::new(),
            parent_loop: HashMap::new(),
            labelled: HashSet::new(),
            exit_of: HashMap::new(),
            children: HashMap::new(),
            first_exit: HashMap::new(),
            switch_join: HashMap::new(),
            join_targets: HashSet::new(),
            emitted: HashSet::new(),
            open_loops: Vec::new(),
            cross_loop: HashSet::new(),
            cross_break: HashSet::new(),
            join_needs_goto: HashSet::new(),
            open_switch_joins: HashMap::new(),
            join_grew: false,
            breakable: 0,
            next_switch: 0,
            exception_guards: HashMap::new(),
            exception_handlers: HashSet::new(),
            folded_trampolines: HashSet::new(),
            trampoline_edges: HashMap::new(),
        }
    }

    /// <summary>
    /// 不适用（无效图、不可约、未解析间接分支、带异常边）或自检不过时返回 null，
    /// `reason` 说明原因；调用方照旧走 `FallbackStructurer`。
    /// </summary>
    pub fn try_build(
        method: &'a SemanticMethod,
        graph: &'a ControlFlowGraph,
        analysis: &ControlFlowAnalysis,
        coverage: &'a mut EdgeCoverageTracker,
    ) -> (Option<StructuredStatement>, Arc<str>) {
        if let Some(skip) = Self::inapplicable(graph, analysis) {
            return (None, Arc::from(skip.as_str()));
        }

        let mut structurer = Self::new_internal(method, graph, coverage);
        if let Some(invalid) = structurer.analyze() {
            return (None, Arc::from(invalid.as_str()));
        }

        let (body, reason) = structurer.emit();
        (body, Arc::from(reason.as_str()))
    }

    /// <summary>适用前提。不满足的各项（无效图 / 不可约 / 未解析间接分支 / 带异常边）都列出来，便于统计。</summary>
    pub(crate) fn inapplicable(
        graph: &ControlFlowGraph,
        analysis: &ControlFlowAnalysis,
    ) -> Option<String> {
        let mut reasons: Vec<String> = Vec::new();
        if !graph.is_valid() {
            reasons.push("CFG has error diagnostics".to_string());
        }

        if analysis.is_irreducible() {
            reasons.push("CFG is irreducible".to_string());
        }

        if graph.reachable_with_exceptions().iter().any(|id| {
            graph.node(*id).is_some_and(|node| {
                node.switch.is_none()
                    && matches!(
                        StructuredStatementFactory::terminator(&node.block).map(|item| &item.kind),
                        Some(SemanticStatementKind::IndirectBranch { .. })
                    )
            })
        }) {
            reasons.push("Indirect branch without an attached switch".to_string());
        }

        if graph.reachable_with_exceptions().iter().any(|id| {
            graph.node(*id).is_some_and(|node| {
                node.successors()
                    .iter()
                    .filter(|edge| edge.kind == StructuredEdgeKind::Exception)
                    .count()
                    > 1
                    || node.successors().iter().any(|edge| {
                        edge.kind == StructuredEdgeKind::Exception
                            && edge.target == graph.entry_block()
                    })
            })
        }) {
            reasons.push("Multiple exception edges or exception edge back to entry".to_string());
        }

        if reasons.is_empty() {
            None
        } else {
            Some(reasons.join("、"))
        }
    }

    fn analyze(&mut self) -> Option<String> {
        if let Some(eh_invalid) = self.collect_exception_guards() {
            return Some(eh_invalid);
        }

        self.compute_reverse_post_order();
        self.finalize_trampolines();
        self.compute_dominators();
        if let Some(loops) = self.find_loops() {
            return Some(loops);
        }

        self.place();
        None
    }

    fn collect_exception_guards(&mut self) -> Option<String> {
        let reachable: Vec<i32> = self
            .graph
            .reachable_with_exceptions()
            .iter()
            .copied()
            .collect();
        for id in reachable {
            let Some(node) = self.graph.node(id).cloned() else {
                continue;
            };
            let mut guard: Option<StructuredControlFlowEdge> = None;
            for edge in node.successors() {
                if edge.kind == StructuredEdgeKind::Exception {
                    if guard.is_some() {
                        return Some(format!("B{id} has multiple exception edges"));
                    }

                    guard = Some(edge.clone());
                }
            }

            let Some(guard) = guard else {
                continue;
            };

            if StructuredStatementFactory::payload(&node).is_empty() {
                // 块内无任何载荷语句且终结符本身不可抛（如空跳转/无值返回）：该异常边已不可触发，跳过而不逼迫整个方法退回平铺 FallbackStructurer。
                let term = StructuredStatementFactory::terminator(&node.block);
                let non_throwing_terminator = match term.map(|item| &item.kind) {
                    None => true,
                    Some(SemanticStatementKind::Branch { .. }) => true,
                    Some(SemanticStatementKind::Return { value: None }) => true,
                    _ => false,
                };
                if non_throwing_terminator {
                    continue;
                }

                return Some(format!("Protected block B{id} has an empty payload"));
            }

            let (handler, chain_edges) = self.fold_handler(guard.target);
            if handler == id {
                return Some(format!("B{id} exception handler points to itself"));
            }

            self.exception_guards.insert(id, (handler, guard));
            self.exception_handlers.insert(handler);
            if !chain_edges.is_empty() {
                self.trampoline_edges.insert(id, chain_edges);
            }
        }

        None
    }

    fn fold_handler(&self, target: i32) -> (i32, Vec<StructuredControlFlowEdge>) {
        let mut visited: HashSet<i32> = HashSet::new();
        let mut edges: Vec<StructuredControlFlowEdge> = Vec::new();
        let mut current = target;
        while visited.insert(current) {
            let Some(node) = self.graph.node(current) else {
                break;
            };
            if !StructuredStatementFactory::payload(node).is_empty()
                || node
                    .successors()
                    .iter()
                    .any(|edge| edge.kind == StructuredEdgeKind::Exception)
            {
                break;
            }
            let Some(terminator) = StructuredStatementFactory::terminator(&node.block) else {
                break;
            };
            let SemanticStatementKind::Branch { target_block } = terminator.kind else {
                break;
            };
            let Some(out_edge) = node
                .successors()
                .iter()
                .find(|edge| {
                    edge.kind != StructuredEdgeKind::Exception && edge.target == target_block
                })
                .cloned()
            else {
                break;
            };

            edges.push(out_edge);
            current = target_block;
        }

        (current, edges)
    }

    fn finalize_trampolines(&mut self) {
        if self.trampoline_edges.is_empty() {
            return;
        }

        let in_rpo: HashSet<i32> = self.rpo.iter().copied().collect();
        let chains: Vec<Vec<StructuredControlFlowEdge>> =
            self.trampoline_edges.values().cloned().collect();
        for chain in chains.iter() {
            for edge in chain {
                if !in_rpo.contains(&edge.source) {
                    self.folded_trampolines.insert(edge.source);
                }
            }
        }
    }

    fn successors(&self, block: i32) -> Vec<i32> {
        let Some(node) = self.graph.node(block) else {
            return Vec::new();
        };
        node.successors()
            .iter()
            .filter(|edge| edge.kind != StructuredEdgeKind::Exception)
            .map(|edge| edge.target)
            .collect()
    }

    fn all_successors(&self, block: i32) -> Vec<i32> {
        let mut result = self.successors(block);
        if let Some(guard) = self.exception_guards.get(&block) {
            result.push(guard.0);
        }
        result
    }

    fn distinct_targets(targets: &[i32]) -> Vec<i32> {
        let mut result: Vec<i32> = Vec::new();
        for target in targets {
            if !result.contains(target) {
                result.push(*target);
            }
        }
        result
    }

    fn compute_reverse_post_order(&mut self) {
        let mut post_order: Vec<i32> = Vec::new();
        let mut visited: HashSet<i32> = HashSet::new();
        visited.insert(self.graph.entry_block());
        let entry_successors =
            Self::distinct_targets(&self.all_successors(self.graph.entry_block()));
        let mut stack: Vec<(i32, Vec<i32>, usize)> =
            vec![(self.graph.entry_block(), entry_successors, 0)];
        while let Some((block, successors, index)) = stack.pop() {
            if index < successors.len() {
                stack.push((block, successors.clone(), index + 1));
                let next = successors[index];
                if visited.insert(next) {
                    let next_successors = Self::distinct_targets(&self.all_successors(next));
                    stack.push((next, next_successors, 0));
                }

                continue;
            }

            post_order.push(block);
        }

        for index in (0..post_order.len()).rev() {
            let block = post_order[index];
            self.order.insert(block, self.rpo.len() as i32);
            self.rpo.push(block);
        }
    }

    /// <summary>
    /// Cooper–Harvey–Kennedy 迭代支配算法，沿普通边与折叠后异常边共同求支配树：
    /// 异常处理器与异常后汇合点的放置父保证支配全部抛出块与处理器，goto 天然在作用域内。
    /// </summary>
    fn compute_dominators(&mut self) {
        let mut predecessors: HashMap<i32, Vec<i32>> = HashMap::new();
        for id in self.rpo.iter() {
            predecessors.insert(*id, Vec::new());
        }
        let rpo = self.rpo.clone();
        for source in rpo.iter() {
            for target in Self::distinct_targets(&self.all_successors(*source)) {
                predecessors.entry(target).or_default().push(*source);
            }
        }

        let entry = self.graph.entry_block();
        self.idom.insert(entry, entry);
        loop {
            let mut changed = false;
            for block in rpo.iter().skip(1).copied().collect::<Vec<_>>() {
                let mut next: Option<i32> = None;
                let preds = predecessors.get(&block).cloned().unwrap_or_default();
                for predecessor in preds {
                    if !self.idom.contains_key(&predecessor) {
                        continue;
                    }

                    next = Some(match next {
                        Some(current) => self.intersect(predecessor, current),
                        None => predecessor,
                    });
                }

                if let Some(found) = next
                    && self.idom.get(&block).copied() != Some(found)
                {
                    self.idom.insert(block, found);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        for block in rpo.iter() {
            self.dom_children.insert(*block, Vec::new());
        }

        for block in rpo.iter().skip(1).copied().collect::<Vec<_>>() {
            let dominator = self.idom[&block];
            self.dom_children.entry(dominator).or_default().push(block);
        }

        // 支配树先序/后序区间：Dominates 查询 O(1)。
        let mut clock: i32 = 0;
        let mut stack: Vec<(i32, usize)> = vec![(entry, 0)];
        self.pre.insert(entry, clock);
        clock += 1;
        while let Some((block, index)) = stack.pop() {
            let children = self.dom_children.get(&block).cloned().unwrap_or_default();
            if index < children.len() {
                stack.push((block, index + 1));
                self.pre.insert(children[index], clock);
                clock += 1;
                stack.push((children[index], 0));
                continue;
            }

            self.post.insert(block, clock);
            clock += 1;
        }
    }

    fn intersect(&self, left_in: i32, right_in: i32) -> i32 {
        let mut left = left_in;
        let mut right = right_in;
        while left != right {
            while self.order[&left] > self.order[&right] {
                left = self.idom[&left];
            }

            while self.order[&right] > self.order[&left] {
                right = self.idom[&right];
            }
        }

        left
    }

    fn dominates(&self, dominator: i32, block: i32) -> bool {
        self.pre[&dominator] <= self.pre[&block] && self.post[&block] <= self.post[&dominator]
    }

    fn is_back_edge(&self, source: i32, target: i32) -> bool {
        self.dominates(target, source)
    }

    /// <summary>
    /// 回边 = 目标支配源；循环体 = 自然循环。可约图上任何逆 RPO 的边都必须是回边，
    /// 自然循环之间要么嵌套要么不相交——不满足就说明前提判错了，交回旧回退。
    /// </summary>
    fn find_loops(&mut self) -> Option<String> {
        let mut normal_predecessors: HashMap<i32, Vec<i32>> = HashMap::new();
        for id in self.rpo.iter() {
            normal_predecessors.insert(*id, Vec::new());
        }
        let mut latches: HashMap<i32, Vec<i32>> = HashMap::new();
        let rpo = self.rpo.clone();
        for source in rpo.iter() {
            if let Some(guard) = self.exception_guards.get(source).cloned()
                && self.is_back_edge(*source, guard.0)
            {
                return Some(format!("Exception edge B{}->B{} forms an irreducible back edge", source, guard.0));
            }

            for target in Self::distinct_targets(&self.successors(*source)) {
                normal_predecessors.entry(target).or_default().push(*source);
                if !self.is_back_edge(*source, target) {
                    if self.order[&target] <= self.order[source] {
                        return Some(format!("B{}->B{} is reverse-ordered but not a back edge", source, target));
                    }

                    continue;
                }

                latches.entry(target).or_default().push(*source);
            }
        }

        for (header, sources) in latches {
            let mut nodes: HashSet<i32> = HashSet::new();
            nodes.insert(header);
            let mut pending: Vec<i32> = sources;
            while let Some(current) = pending.pop() {
                if !nodes.insert(current) {
                    continue;
                }

                if let Some(preds) = normal_predecessors.get(&current).cloned() {
                    pending.extend(preds);
                }
            }

            self.loops.insert(header, nodes);
        }

        // 从大到小登记最内层循环：一个循环的所有节点此刻必须同属它的外层循环。
        let mut headers: Vec<i32> = self.loops.keys().copied().collect();
        headers.sort_by(|left, right| {
            self.loops[right]
                .len()
                .cmp(&self.loops[left].len())
                .then_with(|| self.order[left].cmp(&self.order[right]))
        });
        for header in headers {
            let outer = self.innermost.get(&header).copied();
            let members: Vec<i32> = self.loops[&header].iter().copied().collect();
            for node in members {
                let current = self.innermost.get(&node).copied();
                if current != outer {
                    return Some(format!("B{} natural loop is not nested within the outer loop", header));
                }

                self.innermost.insert(node, header);
            }

            if let Some(parent) = outer {
                self.parent_loop.insert(header, parent);
            }
        }

        None
    }

    /// <summary>
    /// 每块的转移位点，顺序与发射时一致：同一目标的多个 case（含挂在 case 上的 default）只算一处，
    /// 条件分支的两臂各算一处（两臂同目标也是两处）。
    /// </summary>
    fn sites(node: &ControlFlowNode) -> Vec<i32> {
        if let Some(table) = &node.switch {
            let mut targets: Vec<i32> =
                StructuredStatementFactory::group_cases_by_target(&table.cases)
                    .iter()
                    .map(|group| group.0)
                    .collect();
            if !targets.contains(&table.default_block) {
                targets.push(table.default_block);
            }
            return targets;
        }

        match StructuredStatementFactory::terminator(&node.block).map(|item| &item.kind) {
            Some(SemanticStatementKind::Branch { target_block }) => vec![*target_block],
            Some(SemanticStatementKind::ConditionalBranch {
                true_block,
                false_block,
                ..
            }) => vec![*true_block, *false_block],
            _ => Vec::new(),
        }
    }

    /// <summary>
    /// 合流点、出口子与放置父。放置父 P(t) = idom(t)；若有循环含 idom(t) 而不含 t，
    /// P(t) 取其中最外层那个的头，t 是它的出口子（发在 while 之后）。
    /// </summary>
    fn place(&mut self) {
        let mut forward: HashMap<i32, i32> = HashMap::new();
        let rpo = self.rpo.clone();
        for source in rpo.iter() {
            let Some(node) = self.graph.node(*source).cloned() else {
                continue;
            };
            for target in Self::sites(&node) {
                if !self.is_back_edge(*source, target) {
                    *forward.entry(target).or_insert(0) += 1;
                }
            }
        }

        let handlers: Vec<i32> = self.exception_handlers.iter().copied().collect();
        for handler in handlers {
            *forward.entry(handler).or_insert(0) += 2;
        }

        for block in rpo.iter().skip(1).copied().collect::<Vec<_>>() {
            let dominator = self.idom[&block];
            let mut exit_of: Option<i32> = None;
            let mut loop_header = self.innermost.get(&dominator).copied();
            while let Some(header) = loop_header
                && !self.loops[&header].contains(&block)
            {
                exit_of = Some(header);
                loop_header = self.parent_loop.get(&header).copied();
            }

            let merge = forward.get(&block).copied().unwrap_or(0) >= 2;
            // 唯一入口：在那处转移里就地内联。循环体中段的提前 return/throw 也内联，
            // 不挪到循环后面。
            let early_exit = if exit_of.is_none() {
                false
            } else {
                self.is_early_exit(dominator, block)
            };
            if !merge && (exit_of.is_none() || early_exit) {
                continue;
            }

            self.labelled.insert(block);
            let parent_block = exit_of.unwrap_or(dominator);
            if let Some(loop_header) = exit_of {
                self.exit_of.insert(block, loop_header);
            }

            self.children.entry(parent_block).or_default().push(block);
        }

        let order = self.order.clone();
        for children in self.children.values_mut() {
            children.sort_by_key(|child| order[child]);
        }

        // 紧跟 while 之后的出口子用 break 进入：选能直接 break 过去的入口最多的那个，平手取 RPO 靠前。
        // 只在不被别的出口子前向到达的候选里挑——这样它排第一位，其余按 RPO，
        // 所有前向 goto 仍然只往后跳。
        let children_snapshot = self.children.clone();
        for (header, children) in children_snapshot.iter() {
            if !self.loops.contains_key(header) {
                continue;
            }

            let exits: Vec<i32> = children
                .iter()
                .copied()
                .filter(|child| self.exit_of.get(child) == Some(header))
                .collect();
            if exits.is_empty() {
                continue;
            }

            let mut reached: HashSet<i32> = HashSet::new();
            if exits.len() > 1 {
                for exit in exits.iter() {
                    reached.extend(self.forward_reach(*exit));
                }
            }

            let candidates: Vec<i32> = exits
                .iter()
                .copied()
                .filter(|exit| !reached.contains(exit))
                .collect();
            let pool = if candidates.is_empty() {
                exits.clone()
            } else {
                candidates
            };
            let mut pool_scored: Vec<i32> = pool;
            pool_scored.sort_by(|left, right| {
                self.breakable_entries(*header, *right)
                    .cmp(&self.breakable_entries(*header, *left))
                    .then_with(|| self.order[left].cmp(&self.order[right]))
            });
            if let Some(first) = pool_scored.first() {
                self.first_exit.insert(*header, *first);
            }
        }

        // switch 之后紧跟的是它第一个留在本层的合流子（循环头的出口子发在 while 之后，不算）。
        for block in rpo.iter() {
            let Some(node) = self.graph.node(*block) else {
                continue;
            };
            if node.switch.is_some() {
                let join = self.children.get(block).and_then(|children| {
                    children
                        .iter()
                        .copied()
                        .find(|child| self.exit_of.get(child).copied() != Some(*block))
                });
                if let Some(join) = join {
                    self.switch_join.insert(*block, join);
                    self.join_targets.insert(join);
                }
            }
        }
    }

    /// <summary>从 <paramref name="start"/> 只走前向边能到的块（不含它自己）。</summary>
    fn forward_reach(&self, start: i32) -> HashSet<i32> {
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: Vec<i32> = vec![start];
        while let Some(block) = pending.pop() {
            for target in self.all_successors(block) {
                if !self.is_back_edge(block, target) && seen.insert(target) {
                    pending.push(target);
                }
            }
        }

        seen
    }

    fn breakable_entries(&self, header: i32, exit: i32) -> i32 {
        let mut count: i32 = 0;
        for source in self.rpo.iter() {
            if self.innermost.get(source) == Some(&header)
                && self
                    .graph
                    .nodes()
                    .get(source)
                    .is_some_and(|node| node.switch.is_none() && Self::sites(node).contains(&exit))
            {
                count += 1;
            }
        }
        count
    }

    /// <summary>
    /// 循环体中段的提前退出：整棵支配子树终止于 return/throw，且不是从最内层循环的头或 latch
    /// 出去的（那是循环条件本身，出口应该写在循环后面）。
    /// </summary>
    fn is_early_exit(&self, source: i32, exit: i32) -> bool {
        let loop_header = self.innermost[&source];
        source != loop_header
            && !self.successors(source).contains(&loop_header)
            && self.is_terminal_region(exit)
    }

    /// <summary>整棵支配子树的每条普通边都留在子树里：只能以 return/throw 结束（或子树内的循环）。</summary>
    fn is_terminal_region(&self, root: i32) -> bool {
        let mut pending: Vec<i32> = vec![root];
        while let Some(block) = pending.pop() {
            if self
                .all_successors(block)
                .iter()
                .any(|target| !self.dominates(root, *target))
            {
                return false;
            }

            if let Some(children) = self.dom_children.get(&block).cloned() {
                pending.extend(children);
            }
        }

        true
    }

    fn emit(&mut self) -> (Option<StructuredStatement>, String) {
        // 跨位置标签要等整份 goto 的位置都出来才知道；改写成 goto 又会给别的标签添入口，
        // 所以迭代到不动点（集合只增不减）。
        for _round in 0..=(self.labelled.len() + 1) {
            self.coverage.clear();
            self.emitted.clear();
            self.open_loops.clear();
            self.breakable = i64::MIN;
            self.next_switch = 0;
            self.open_switch_joins.clear();
            self.join_grew = false;
            let mut root = Sink::new(false, false);
            // NOTE(port): C# 的 InsufficientExecutionStackException（"支配树过深"）无 Rust 对应，未镜像。
            if let Err(reason) = self.do_tree(self.graph.entry_block(), &mut root) {
                return (None, reason);
            }

            let mut built = StructuredStatementFactory::block(root.items);
            if !self.exception_guards.is_empty() {
                built = Self::coalesce_try_scopes(&built);
            }

            let body = Self::drop_unused_labels(&built);
            if !self.grow_cross(&body) && !self.join_grew {
                return self.finish(&body);
            }
        }

        (None, "continue/break guard did not converge".to_string())
    }

    fn finish(&self, body: &StructuredStatement) -> (Option<StructuredStatement>, String) {
        let reachable = self.graph.reachable_with_exceptions();
        if self.emitted.len() + self.folded_trampolines.len() != reachable.len()
            || !reachable
                .iter()
                .all(|id| self.emitted.contains(id) || self.folded_trampolines.contains(id))
        {
            let missing: Vec<i32> = reachable
                .iter()
                .copied()
                .filter(|id| !self.emitted.contains(id) && !self.folded_trampolines.contains(id))
                .take(8)
                .collect();
            let extra: Vec<i32> = self
                .emitted
                .iter()
                .copied()
                .filter(|id| !reachable.contains(id))
                .take(8)
                .collect();
            let missing_text: Vec<String> = missing.iter().map(|item| item.to_string()).collect();
            let extra_text: Vec<String> = extra.iter().map(|item| item.to_string()).collect();
            return (
                None,
                format!(
                    "Reachable blocks were not each emitted exactly once (emitted={}, folded={}, reachable={}, missing=[{}], extra=[{}])",
                    self.emitted.len(),
                    self.folded_trampolines.len(),
                    reachable.len(),
                    missing_text.join(","),
                    extra_text.join(",")
                ),
            );
        }

        if !self.coverage.verify_reachable(self.graph).is_complete() {
            return (None, "Incomplete edge coverage".to_string());
        }

        // NOTE(port): C# `ControlFlowStructurer.GotoLabelsAreInScope(body)` 即
        // `GotoLabelScope.CountViolations(body) == 0`（ControlFlowStructurer.cs:2186）；
        // 前者尚未移植，此处按其定义展开。
        if GotoLabelScope::count_violations(body) != 0 {
            return (None, "Output contains an out-of-scope goto".to_string());
        }

        (Some(body.clone()), String::new())
    }

    /// <summary>
    /// 跨位置标签，分两种：有 goto 来自别的最内层循环（下游把它那段抄过去，段里的 continue
    /// 就指错了循环），或来自别的最内层可 break 结构（段里的 break 指错）。跨位置标签那段里
    /// goto 到的标签也算同一种——那段被抄走时，段里的 goto 跟着到了别处。纯循环头标签
    /// （只有回边 goto）不算：那段以 while 开头、里面跳回自己，没有哪趟会抄它。
    /// 有新增时返回 true，需要重发一轮。
    /// </summary>
    fn grow_cross(&mut self, body: &StructuredStatement) -> bool {
        // NOTE(port): C# 以 `object` 引用同一性（循环/switch 语句对象）判最内层结构；
        // Rust 以被遍历语句的地址作 token（树在遍历期间不动），None 记 0。
        type ScopeToken = usize;
        let mut label_scope: HashMap<String, (ScopeToken, ScopeToken)> = HashMap::new();
        let mut gotos: Vec<(String, (ScopeToken, ScopeToken))> = Vec::new();
        let mut regions: HashMap<String, HashSet<String>> = HashMap::new();

        Self::grow_walk_list(
            Self::block_statements(body),
            0,
            0,
            &[],
            &mut label_scope,
            &mut gotos,
            &mut regions,
        );

        // continue 只看最内层循环（switch 不截 continue）；break 看最内层循环或 switch。
        let mut grew = Self::grow_close(
            &mut self.cross_loop,
            &|own: &(usize, usize), scope: &(usize, usize)| own.0 != scope.0,
            &label_scope,
            &gotos,
            &regions,
            &self.loops,
            &self.labelled,
        );
        grew |= Self::grow_close(
            &mut self.cross_break,
            &|own: &(usize, usize), scope: &(usize, usize)| own.1 != scope.1,
            &label_scope,
            &gotos,
            &regions,
            &self.loops,
            &self.labelled,
        );
        grew
    }

    fn grow_walk_list(
        statements: &[StructuredStatement],
        loop_token: usize,
        breakable_token: usize,
        enclosing: &[String],
        label_scope: &mut HashMap<String, (usize, usize)>,
        gotos: &mut Vec<(String, (usize, usize))>,
        regions: &mut HashMap<String, HashSet<String>>,
    ) {
        let mut active: Vec<String> = enclosing.to_vec();
        for statement in statements {
            if let StructuredStatement::Label { name, .. } = statement {
                let name = name.to_string();
                label_scope.insert(name.clone(), (loop_token, breakable_token));
                regions.insert(name.clone(), HashSet::new());
                active.push(name);
                continue;
            }

            Self::grow_walk(
                statement,
                loop_token,
                breakable_token,
                &active,
                label_scope,
                gotos,
                regions,
            );
        }
    }

    fn grow_walk(
        statement: &StructuredStatement,
        loop_token: usize,
        breakable_token: usize,
        enclosing: &[String],
        label_scope: &mut HashMap<String, (usize, usize)>,
        gotos: &mut Vec<(String, (usize, usize))>,
        regions: &mut HashMap<String, HashSet<String>>,
    ) {
        match statement {
            StructuredStatement::Goto { target_label, .. } => {
                let target = target_label.to_string();
                gotos.push((target.clone(), (loop_token, breakable_token)));
                for region in enclosing {
                    regions
                        .entry(region.clone())
                        .or_default()
                        .insert(target.clone());
                }
            }
            StructuredStatement::Block { statements, .. } => {
                Self::grow_walk_list(
                    statements,
                    loop_token,
                    breakable_token,
                    enclosing,
                    label_scope,
                    gotos,
                    regions,
                );
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::grow_walk_list(
                    Self::block_statements(then),
                    loop_token,
                    breakable_token,
                    enclosing,
                    label_scope,
                    gotos,
                    regions,
                );
                if let Some(otherwise) = otherwise {
                    Self::grow_walk_list(
                        Self::block_statements(otherwise),
                        loop_token,
                        breakable_token,
                        enclosing,
                        label_scope,
                        gotos,
                        regions,
                    );
                }
            }
            StructuredStatement::While { body, .. } => {
                let token = statement as *const StructuredStatement as usize;
                Self::grow_walk_list(
                    Self::block_statements(body),
                    token,
                    token,
                    enclosing,
                    label_scope,
                    gotos,
                    regions,
                );
            }
            StructuredStatement::Switch { cases, default, .. } => {
                let token = statement as *const StructuredStatement as usize;
                for case in cases.iter() {
                    if let StructuredStatement::SwitchCase { body, .. } = case {
                        Self::grow_walk_list(
                            Self::block_statements(body),
                            loop_token,
                            token,
                            enclosing,
                            label_scope,
                            gotos,
                            regions,
                        );
                    }
                }
                Self::grow_walk_list(
                    Self::block_statements(default),
                    loop_token,
                    token,
                    enclosing,
                    label_scope,
                    gotos,
                    regions,
                );
            }
            StructuredStatement::Try { body, handler, .. } => {
                Self::grow_walk_list(
                    Self::block_statements(body),
                    loop_token,
                    breakable_token,
                    enclosing,
                    label_scope,
                    gotos,
                    regions,
                );
                Self::grow_walk_list(
                    Self::block_statements(handler),
                    loop_token,
                    breakable_token,
                    enclosing,
                    label_scope,
                    gotos,
                    regions,
                );
            }
            _ => {}
        }
    }

    fn grow_close(
        cross: &mut HashSet<i32>,
        differs: &dyn Fn(&(usize, usize), &(usize, usize)) -> bool,
        label_scope: &HashMap<String, (usize, usize)>,
        gotos: &[(String, (usize, usize))],
        regions: &HashMap<String, HashSet<String>>,
        loops: &HashMap<i32, HashSet<i32>>,
        labelled: &HashSet<i32>,
    ) -> bool {
        let mut added = false;
        let mut pending: VecDeque<String> = VecDeque::new();

        for (target, scope) in gotos {
            if let Some(own) = label_scope.get(target)
                && differs(own, scope)
            {
                Self::grow_mark(target, cross, &mut pending, &mut added, loops, labelled);
            }
        }

        for block in cross.iter().copied().collect::<Vec<_>>() {
            pending.push_back(format!("B{block}"));
        }

        let mut visited: HashSet<String> = HashSet::new();
        while let Some(label) = pending.pop_front() {
            if !visited.insert(label.clone()) {
                continue;
            }
            let Some(targets) = regions.get(&label).cloned() else {
                continue;
            };

            for target in targets.iter() {
                Self::grow_mark(target, cross, &mut pending, &mut added, loops, labelled);
            }
        }

        added
    }

    fn grow_mark(
        label: &str,
        cross: &mut HashSet<i32>,
        pending: &mut VecDeque<String>,
        added: &mut bool,
        loops: &HashMap<i32, HashSet<i32>>,
        labelled: &HashSet<i32>,
    ) {
        let Some(rest) = label.get(1..) else {
            return;
        };
        let Ok(block) = rest.parse::<i32>() else {
            return;
        };
        if loops.contains_key(&block) && !labelled.contains(&block) {
            return;
        }

        *added |= cross.insert(block);
        pending.push_back(label.to_string());
    }

    /// <summary>构造前提在发射途中被证伪（理论上不会发生）：整份交回旧回退。</summary>
    /// NOTE(port): C# 的 `StructureFailure` 异常以 `Err(String)` 回传（见文件头）。
    fn failure(message: String) -> String {
        message
    }

    fn do_tree(&mut self, block: i32, sink: &mut Sink) -> Result<(), String> {
        if !self.emitted.insert(block) {
            return Err(Self::failure(format!("B{block} was emitted twice")));
        }

        let node = self
            .graph
            .nodes()
            .get(&block)
            .cloned()
            .expect("block in graph nodes");
        if !self.loops.contains_key(&block) {
            self.node_within(&node, sink)?;
            return Ok(());
        }

        if !self.labelled.contains(&block) {
            // 外层循环的回边要 goto 到这里；没人用的标签最后统一删掉。
            sink.items.push(Self::label_of(&node));
        }

        let saved = self.breakable;
        self.open_loops.push(block);
        self.breakable = block as i64;
        let mut body = Sink::new(false, false);
        let condition_result = self.node_within(&node, &mut body);
        self.open_loops.pop();
        self.breakable = saved;
        let condition = condition_result?;

        // 循环体末尾的 continue 就是落出循环体，省掉。
        if body.items.len() > 1
            && matches!(
                body.items.last(),
                Some(StructuredStatement::Continue { .. })
            )
        {
            body.items.pop();
        }

        let evidence = StructuredStatementFactory::node_evidence(&node);
        sink.items.push(StructuredStatement::While {
            condition: condition.unwrap_or_else(|| {
                Arc::new(SemanticExpression::constant(
                    ConstValue::Bool(true),
                    TypeConstraint::Integer {
                        width: 1,
                        signedness: Signedness::Unsigned,
                        evidence: evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    },
                    evidence.clone(),
                ))
            }),
            body: Box::new(StructuredStatementFactory::block(body.items)),
            evidence,
        });

        // 出口子：能 break 进入的那个紧跟 while，其余按 RPO。
        let first = self.first_exit.get(&block).copied();
        if let Some(break_target) = first {
            self.emit_labelled(break_target, sink)?;
        }

        for child in self.children.get(&block).cloned().unwrap_or_default() {
            if Some(child) != first && self.exit_of.get(&child) == Some(&block) {
                self.emit_labelled(child, sink)?;
            }
        }
        Ok(())
    }

    /// <summary>
    /// 块的载荷 + 终结转移，随后在同一语句表里按序发它放置在循环体内的合流子。
    /// 循环头若是空载荷的条件块、一臂正好 break 出去，返回另一臂（留在循环里那臂）的条件：
    /// 调用方写成 <c>while (cond)</c>，这条转移不再发出。
    /// </summary>
    fn node_within(
        &mut self,
        node: &ControlFlowNode,
        sink: &mut Sink,
    ) -> Result<Option<Arc<SemanticExpression>>, String> {
        let block = node.block.id;
        let payload = StructuredStatementFactory::payload(node);
        let mut materialized_switch_selector: Option<Arc<SemanticExpression>> = None;
        let mut materialized_condition: Option<Arc<SemanticExpression>> = None;
        if let Some((handler, edge)) = self.exception_guards.get(&block).cloned() {
            let mut guarded_body: Vec<StructuredStatement> = payload.iter().cloned().collect();
            // 若受保护块的终结符条件或 switch 选择子本身可能抛异常（如 if (obj.Prop > 0)），
            // 必须在 try 体内先求值到临时局部，再在 try 外分支，防止异常绕过 catch 处理器。
            if let Some(table) = node.switch.clone()
                && !Self::is_non_throwing_expression(&table.selector)
            {
                let local = Arc::new(SemanticExpression::local(
                    self.next_synthetic_local,
                    None,
                    table.selector.ty.clone(),
                    table.selector.evidence.clone(),
                ));
                self.next_synthetic_local = self.next_synthetic_local.wrapping_add(1);
                guarded_body.push(StructuredStatement::Semantic {
                    statement: SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: local.clone(),
                            value: table.selector.clone(),
                        },
                        evidence: table.selector.evidence.clone(),
                    },
                    evidence: table.selector.evidence.clone(),
                });
                materialized_switch_selector = Some(local);
            } else if node.switch.is_none()
                && let Some(terminator) =
                    StructuredStatementFactory::terminator(&node.block).cloned()
                && let SemanticStatementKind::ConditionalBranch { condition, .. } = &terminator.kind
                && !Self::is_non_throwing_expression(condition)
            {
                let local = Arc::new(SemanticExpression::local(
                    self.next_synthetic_local,
                    None,
                    condition.ty.clone(),
                    condition.evidence.clone(),
                ));
                self.next_synthetic_local = self.next_synthetic_local.wrapping_add(1);
                guarded_body.push(StructuredStatement::Semantic {
                    statement: SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: local.clone(),
                            value: condition.clone(),
                        },
                        evidence: condition.evidence.clone(),
                    },
                    evidence: condition.evidence.clone(),
                });
                materialized_condition = Some(local);
            }

            sink.items.push(StructuredStatement::Try {
                body: Box::new(StructuredStatementFactory::block(guarded_body)),
                handler: Box::new(StructuredStatementFactory::block([
                    StructuredStatement::Goto {
                        target_label: Arc::from(format!("B{handler}")),
                        evidence: edge.evidence.clone(),
                    },
                ])),
                evidence: edge.evidence.clone(),
                exception: None,
                catch_type: None,
                is_finally: false,
                catches: Arc::from(Vec::new()),
                finally: None,
                is_fault: false,
            });
            self.coverage.cover(&edge);
            if let Some(chain_edges) = self.trampoline_edges.get(&block).cloned() {
                for chain_edge in chain_edges.iter() {
                    self.coverage.cover(chain_edge);
                }
            }
        } else {
            sink.items.extend(payload.iter().cloned());
        }

        let mut condition: Option<Arc<SemanticExpression>> = None;
        let head_guard = if payload.is_empty()
            && !self.exception_guards.contains_key(&block)
            && self.loops.contains_key(&block)
            && node.switch.is_none()
        {
            match StructuredStatementFactory::terminator(&node.block).cloned() {
                Some(
                    terminator @ SemanticStatement {
                        kind:
                            SemanticStatementKind::ConditionalBranch {
                                true_block,
                                false_block,
                                ..
                            },
                        ..
                    },
                ) if true_block != false_block
                    && (self.can_break_to(block, false_block, sink)
                        || self.can_break_to(block, true_block, sink)) =>
                {
                    Some(terminator)
                }
                _ => None,
            }
        } else {
            None
        };
        if let Some(guard_statement) = head_guard {
            let SemanticStatementKind::ConditionalBranch {
                condition: guard_condition,
                true_block,
                false_block,
            } = guard_statement.kind
            else {
                unreachable!("checked above")
            };
            // 头上就判出口：while (stay) { 另一臂 }，条件为假时落到紧跟其后的出口子。
            let exit_on_false = self.can_break_to(block, false_block, sink);
            condition = Some(if exit_on_false {
                guard_condition.clone()
            } else {
                StructuredStatementFactory::negate(&guard_condition)
            });
            let translated = self.translate(
                block,
                if exit_on_false {
                    true_block
                } else {
                    false_block
                },
                &guard_statement.evidence,
                sink,
            )?;
            sink.append(translated);
            let successors = node.successors().to_vec();
            self.coverage.cover_many(&successors);
        } else if let Some(materialized) = materialized_switch_selector.clone()
            && let Some(table) = node.switch.clone()
        {
            let mut rewritten_table = table;
            rewritten_table.selector = materialized;
            let statement = self.switch_of(block, &rewritten_table, sink)?;
            sink.items.push(statement);
            let successors = node.successors().to_vec();
            self.coverage.cover_many(&successors);
        } else if let Some(materialized) = materialized_condition.clone()
            && let Some(terminator) = StructuredStatementFactory::terminator(&node.block).cloned()
            && let SemanticStatementKind::ConditionalBranch {
                true_block,
                false_block,
                ..
            } = terminator.kind
        {
            self.emit_conditional(
                block,
                &materialized,
                true_block,
                false_block,
                &terminator.evidence,
                sink,
            )?;
            let successors = node.successors().to_vec();
            self.coverage.cover_many(&successors);
        } else {
            self.emit_transfer(node, sink)?;
        }

        for child in self.children.get(&block).cloned().unwrap_or_default() {
            if self.exit_of.get(&child).copied() != Some(block) {
                self.emit_labelled(child, sink)?;
            }
        }

        Ok(condition)
    }

    fn emit_labelled(&mut self, block: i32, sink: &mut Sink) -> Result<(), String> {
        let node = self
            .graph
            .nodes()
            .get(&block)
            .cloned()
            .expect("block in graph nodes");
        sink.items.push(Self::label_of(&node));
        sink.no_continue |= self.cross_loop.contains(&block);
        sink.no_break |= self.cross_break.contains(&block);

        self.do_tree(block, sink)
    }

    fn emit_transfer(&mut self, node: &ControlFlowNode, sink: &mut Sink) -> Result<(), String> {
        let block = node.block.id;
        if let Some(table) = node.switch.clone() {
            let statement = self.switch_of(block, &table, sink)?;
            sink.items.push(statement);
            let successors = node.successors().to_vec();
            self.coverage.cover_many(&successors);
            return Ok(());
        }

        let terminator = StructuredStatementFactory::terminator(&node.block).cloned();
        if let Some(terminator) = terminator {
            let evidence = terminator.evidence.clone();
            match terminator.kind {
                SemanticStatementKind::Branch { target_block } => {
                    let translated = self.translate(block, target_block, &evidence, sink)?;
                    sink.append(translated);
                    let successors = node.successors().to_vec();
                    self.coverage.cover_many(&successors);
                    return Ok(());
                }
                SemanticStatementKind::ConditionalBranch {
                    condition,
                    true_block,
                    false_block,
                } => {
                    self.emit_conditional(
                        block,
                        &condition,
                        true_block,
                        false_block,
                        &evidence,
                        sink,
                    )?;
                    let successors = node.successors().to_vec();
                    self.coverage.cover_many(&successors);
                    return Ok(());
                }
                SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. } => {
                    return Ok(());
                }
                SemanticStatementKind::IndirectBranch { .. } => {
                    return Err(Self::failure(format!("B{block} indirect branch target is unresolved")));
                }
                _ => {}
            }
        }

        // 缺终结符：同 FallbackStructurer（void 补 return，否则显式失败）。
        let evidence = StructuredStatementFactory::node_evidence(node);
        sink.items.push(
            if StructuredStatementFactory::is_void(&self.method.return_type) {
                StructuredStatement::Semantic {
                    statement: SemanticStatement {
                        kind: SemanticStatementKind::Return { value: None },
                        evidence: evidence.clone(),
                    },
                    evidence: evidence.clone(),
                }
            } else {
                StructuredStatementFactory::failure(&format!("B{block} is missing an explicit terminator"), &evidence)
            },
        );
        Ok(())
    }

    /// <summary>
    /// 两臂都只是一条跳转时写成 if/else。否则把一臂放进 if、另一臂接在 if 后面——放进 if 的那臂
    /// 必以显式转移收尾，接在后面与 else 等价，嵌套却不加深。放进 if 的优先是唯一的跳转臂，
    /// 其次是较小的一臂；但臂里（不进循环 / switch）若有 goto 就不放进 if：
    /// <c>if (c) { … goto L; … } 后续; L:</c> 会被下游当成「跳过后续」改写，
    /// 那条改写在 goto 不在臂尾时会让跳转改落到后续里。两臂都不行就写 if/else。
    /// </summary>
    fn emit_conditional(
        &mut self,
        block: i32,
        condition: &Arc<SemanticExpression>,
        true_block: i32,
        false_block: i32,
        evidence: &EvidenceSet,
        sink: &mut Sink,
    ) -> Result<(), String> {
        let when_true = self.translate(block, true_block, evidence, sink)?;
        let when_false = self.translate(block, false_block, evidence, sink)?;
        let true_jump = Self::is_single_jump(&when_true.items);
        let false_jump = Self::is_single_jump(&when_false.items);
        let true_inside: Option<bool> = match (true_jump, false_jump) {
            (true, true) => None,
            (true, false) => Some(true),
            (false, true) => Some(false),
            _ => match (
                Self::has_shallow_goto(&when_true.items),
                Self::has_shallow_goto(&when_false.items),
            ) {
                (false, false) => Some(
                    Self::size_of_statements(&when_true.items)
                        <= Self::size_of_statements(&when_false.items),
                ),
                (false, true) => Some(true),
                (true, false) => Some(false),
                _ => None,
            },
        };
        let Some(inside) = true_inside else {
            sink.items.push(StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(StructuredStatementFactory::block(when_true.items)),
                otherwise: Some(Box::new(StructuredStatementFactory::block(
                    when_false.items,
                ))),
                evidence: evidence.clone(),
            });
            return Ok(());
        };

        let (inside_sink, rest_sink) = if inside {
            (when_true, when_false)
        } else {
            (when_false, when_true)
        };
        sink.items.push(StructuredStatement::If {
            condition: if inside {
                condition.clone()
            } else {
                StructuredStatementFactory::negate(condition)
            },
            then: Box::new(StructuredStatementFactory::block(inside_sink.items)),
            otherwise: None,
            evidence: evidence.clone(),
        });
        sink.append(rest_sink);
        Ok(())
    }

    /// <summary>
    /// jump table → switch，每个 case 体里放这条边的翻译。case 里的 break 只用来去紧跟 switch
    /// 的那个合流子，而且只在它的入口全都能写成 break 时（否则留着 goto：一个既有 break 又有
    /// goto 进来的标签会被下游的 case 内联当成「只有 goto 入口」删掉）。
    /// case 体从 switch 自己的 break 看是新的一层：外面的限制管不到它（整个 switch 被抄走时
    /// break 仍指抄过去的 switch）。
    /// </summary>
    fn switch_of(
        &mut self,
        block: i32,
        table: &SwitchStructure,
        sink: &Sink,
    ) -> Result<StructuredStatement, String> {
        let saved = self.breakable;
        // switch 截住 break：给它一个不会与块号相撞的身份。
        self.breakable = i64::MIN + 1 + self.next_switch as i64;
        self.next_switch += 1;
        if let Some(join) = self.switch_join.get(&block).copied()
            && !self.join_needs_goto.contains(&join)
        {
            self.open_switch_joins.insert(self.breakable, join);
        }

        let arms = Sink::new(sink.no_continue, false);
        let mut cases: Vec<StructuredStatement> = Vec::new();
        let mut attached_default = false;
        for (target, items) in StructuredStatementFactory::group_cases_by_target(&table.cases) {
            let mut evidence = table.evidence.clone();
            let mut matches: Vec<SemanticExpression> = Vec::new();
            for item in items.iter() {
                evidence = evidence.union(&item.evidence).union(&item.matched.evidence);
                matches.push((*item.matched).clone());
            }

            let includes_default = table.default_block == target;
            attached_default |= includes_default;
            let case_body = self.translate(block, target, &items[0].evidence, &arms)?;
            cases.push(StructuredStatement::SwitchCase {
                matches: Arc::from(matches),
                body: Box::new(StructuredStatementFactory::block(case_body.items)),
                evidence,
                includes_default,
            });
        }

        let fallback = if attached_default {
            StructuredStatementFactory::block([])
        } else {
            let translated = self.translate(block, table.default_block, &table.evidence, &arms)?;
            StructuredStatementFactory::block(translated.items)
        };
        self.breakable = saved;
        Ok(StructuredStatement::Switch {
            selector: table.selector.clone(),
            cases: Arc::from(cases),
            default: Box::new(fallback),
            evidence: table.evidence.clone(),
        })
    }

    /// <summary>
    /// 一条普通边的翻译：回到最内层循环头 → continue；回到外层循环头 → goto 它 while 前的标签；
    /// 紧跟当前循环之后的出口子、或紧跟当前 switch 之后的合流子 → break；其余带标签的块 → goto；
    /// 唯一入口的块 → 就地内联。
    /// 位于跨位置标签之后的代码里，continue / break 也写成 goto（见 <see cref="Sink"/>）。
    /// </summary>
    fn translate(
        &mut self,
        source: i32,
        target: i32,
        evidence: &EvidenceSet,
        at: &Sink,
    ) -> Result<Sink, String> {
        let mut arm = at.nested();
        if self.is_back_edge(source, target) {
            if !self.open_loops.contains(&target) {
                return Err(Self::failure(format!(
                    "Back edge B{source}->B{target} is not in its loop"
                )));
            }

            arm.items.push(
                if self.open_loops.last() == Some(&target) && !at.no_continue {
                    StructuredStatement::Continue {
                        evidence: evidence.clone(),
                    }
                } else {
                    StructuredStatement::Goto {
                        target_label: Arc::from(format!("B{target}")),
                        evidence: evidence.clone(),
                    }
                },
            );
            return Ok(arm);
        }

        if self.labelled.contains(&target) {
            let exit_break = self
                .exit_of
                .get(&target)
                .copied()
                .is_some_and(|loop_header| self.can_break_to(loop_header, target, at));
            let join_break =
                self.open_switch_joins.get(&self.breakable) == Some(&target) && !at.no_break;
            if !exit_break && !join_break && self.join_targets.contains(&target) {
                // 这个合流子有一处入口写不成 break：下一轮它的入口全用 goto。
                self.join_grew |= self.join_needs_goto.insert(target);
            }

            arm.items.push(if exit_break || join_break {
                StructuredStatement::Break {
                    evidence: evidence.clone(),
                }
            } else {
                StructuredStatement::Goto {
                    target_label: Arc::from(format!("B{target}")),
                    evidence: evidence.clone(),
                }
            });
            return Ok(arm);
        }

        self.do_tree(target, &mut arm)?;
        Ok(arm)
    }

    /// <summary>当前位置能否用 break 到达 <paramref name="target"/>：它紧跟 loop 的 while，且最内层可 break 的结构就是这个 while。</summary>
    fn can_break_to(&self, loop_header: i32, target: i32, at: &Sink) -> bool {
        self.first_exit.get(&loop_header) == Some(&target)
            && self.breakable == loop_header as i64
            && self.open_loops.last() == Some(&loop_header)
            && !at.no_break
    }

    fn is_single_jump(statements: &[StructuredStatement]) -> bool {
        statements.len() == 1
            && matches!(
                statements[0],
                StructuredStatement::Goto { .. }
                    | StructuredStatement::Continue { .. }
                    | StructuredStatement::Break { .. }
            )
    }

    /// <summary>不进循环 / switch 能看到的 goto。</summary>
    fn has_shallow_goto(statements: &[StructuredStatement]) -> bool {
        statements.iter().any(|statement| match statement {
            StructuredStatement::Goto { .. } => true,
            StructuredStatement::Block { statements, .. } => Self::has_shallow_goto(statements),
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::has_shallow_goto(Self::block_statements(then))
                    || otherwise.as_ref().is_some_and(|otherwise| {
                        Self::has_shallow_goto(Self::block_statements(otherwise))
                    })
            }
            StructuredStatement::Try { body, handler, .. } => {
                Self::has_shallow_goto(Self::block_statements(body))
                    || Self::has_shallow_goto(Self::block_statements(handler))
            }
            _ => false,
        })
    }

    fn size_of_statements(statements: &[StructuredStatement]) -> i32 {
        statements.iter().map(Self::size_of_statement).sum()
    }

    fn size_of_statement(statement: &StructuredStatement) -> i32 {
        match statement {
            StructuredStatement::Block { statements, .. } => Self::size_of_statements(statements),
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                1 + Self::size_of_statement(then)
                    + otherwise
                        .as_ref()
                        .map(|otherwise| Self::size_of_statement(otherwise))
                        .unwrap_or(0)
            }
            StructuredStatement::While { body, .. } => 1 + Self::size_of_statement(body),
            StructuredStatement::Switch { cases, default, .. } => {
                1 + cases
                    .iter()
                    .map(|case| match case {
                        StructuredStatement::SwitchCase { body, .. } => {
                            Self::size_of_statement(body)
                        }
                        other => Self::size_of_statement(other),
                    })
                    .sum::<i32>()
                    + Self::size_of_statement(default)
            }
            StructuredStatement::Try { body, handler, .. } => {
                1 + Self::size_of_statement(body) + Self::size_of_statement(handler)
            }
            StructuredStatement::Label { .. } => 0,
            _ => 1,
        }
    }

    fn label_of(node: &ControlFlowNode) -> StructuredStatement {
        StructuredStatement::Label {
            name: Arc::from(format!("B{}", node.block.id)),
            evidence: StructuredStatementFactory::node_evidence(node),
        }
    }

    fn block_statements(statement: &StructuredStatement) -> &[StructuredStatement] {
        match statement {
            StructuredStatement::Block { statements, .. } => statements,
            _ => &[],
        }
    }

    /// <summary>
    /// 自底向上合并共享同一异常处理器标签 <c>catch { goto B_h; }</c> 的受保护作用域：
    /// <list type="bullet">
    /// <item>若 <c>if</c> / <c>while</c> / <c>switch</c> 内所有可抛语句均指向同一处理器 <c>B_h</c>、条件/选择子本身不抛、且内部标签未被外部 goto 引用，则将 <c>try</c> 外提到整个控制流结构外；</item>
    /// <item>若同一块内相邻语句段由若干同处理器 <c>try</c> 与中间保证不抛且无外部跳入标签的缝隙语句组成，则合并为单个 <c>try</c>。</item>
    /// </list>
    /// </summary>
    fn coalesce_try_scopes(body: &StructuredStatement) -> StructuredStatement {
        let mut global_goto_counts: HashMap<String, i32> = HashMap::new();
        Self::count_gotos(body, &mut global_goto_counts);
        Self::coalesce_block(body, &global_goto_counts)
    }

    fn count_gotos(statement: &StructuredStatement, counts: &mut HashMap<String, i32>) {
        match statement {
            StructuredStatement::Goto { target_label, .. } => {
                *counts.entry(target_label.to_string()).or_insert(0) += 1;
            }
            StructuredStatement::Block { statements, .. } => {
                for child in statements.iter() {
                    Self::count_gotos(child, counts);
                }
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::count_gotos(then, counts);
                if let Some(otherwise) = otherwise {
                    Self::count_gotos(otherwise, counts);
                }
            }
            StructuredStatement::While { body, .. } => {
                Self::count_gotos(body, counts);
            }
            StructuredStatement::Switch { cases, default, .. } => {
                for case in cases.iter() {
                    Self::count_gotos(case, counts);
                }
                Self::count_gotos(default, counts);
            }
            StructuredStatement::SwitchCase { body, .. } => {
                Self::count_gotos(body, counts);
            }
            StructuredStatement::Try { body, handler, .. } => {
                Self::count_gotos(body, counts);
                Self::count_gotos(handler, counts);
            }
            _ => {}
        }
    }

    fn labels_contained_within(
        statements: &[StructuredStatement],
        global_goto_counts: &HashMap<String, i32>,
    ) -> bool {
        let mut defined: HashSet<String> = HashSet::new();
        let mut internal_gotos: HashMap<String, i32> = HashMap::new();
        for stmt in statements {
            Self::collect_labels_and_gotos(stmt, &mut defined, &mut internal_gotos);
        }

        for label in defined.iter() {
            if global_goto_counts.get(label).copied().unwrap_or(0)
                != internal_gotos.get(label).copied().unwrap_or(0)
            {
                return false;
            }
        }

        true
    }

    fn collect_labels_and_gotos(
        statement: &StructuredStatement,
        labels: &mut HashSet<String>,
        gotos: &mut HashMap<String, i32>,
    ) {
        match statement {
            StructuredStatement::Label { name, .. } => {
                labels.insert(name.to_string());
            }
            StructuredStatement::Goto { target_label, .. } => {
                *gotos.entry(target_label.to_string()).or_insert(0) += 1;
            }
            StructuredStatement::Block { statements, .. } => {
                for child in statements.iter() {
                    Self::collect_labels_and_gotos(child, labels, gotos);
                }
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::collect_labels_and_gotos(then, labels, gotos);
                if let Some(otherwise) = otherwise {
                    Self::collect_labels_and_gotos(otherwise, labels, gotos);
                }
            }
            StructuredStatement::While { body, .. } => {
                Self::collect_labels_and_gotos(body, labels, gotos);
            }
            StructuredStatement::Switch { cases, default, .. } => {
                for case in cases.iter() {
                    Self::collect_labels_and_gotos(case, labels, gotos);
                }
                Self::collect_labels_and_gotos(default, labels, gotos);
            }
            StructuredStatement::SwitchCase { body, .. } => {
                Self::collect_labels_and_gotos(body, labels, gotos);
            }
            StructuredStatement::Try { body, handler, .. } => {
                Self::collect_labels_and_gotos(body, labels, gotos);
                Self::collect_labels_and_gotos(handler, labels, gotos);
            }
            _ => {}
        }
    }

    fn coalesce_block(
        block: &StructuredStatement,
        global_goto_counts: &HashMap<String, i32>,
    ) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return block.clone();
        };
        let mut items: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        for stmt in statements.iter() {
            let rewritten = match stmt {
                StructuredStatement::Block { .. } => Self::coalesce_block(stmt, global_goto_counts),
                StructuredStatement::If {
                    condition,
                    then,
                    otherwise,
                    evidence,
                } => {
                    let rebuilt = StructuredStatement::If {
                        condition: condition.clone(),
                        then: Box::new(Self::coalesce_block(then, global_goto_counts)),
                        otherwise: otherwise.as_ref().map(|otherwise| {
                            Box::new(Self::coalesce_block(otherwise, global_goto_counts))
                        }),
                        evidence: evidence.clone(),
                    };
                    Self::try_lift_try_from_if(&rebuilt, global_goto_counts)
                }
                StructuredStatement::While {
                    condition,
                    body,
                    evidence,
                } => {
                    let rebuilt = StructuredStatement::While {
                        condition: condition.clone(),
                        body: Box::new(Self::coalesce_block(body, global_goto_counts)),
                        evidence: evidence.clone(),
                    };
                    Self::try_lift_try_from_while(&rebuilt, global_goto_counts)
                }
                StructuredStatement::Switch {
                    selector,
                    cases,
                    default,
                    evidence,
                } => {
                    let rebuilt_cases: Vec<StructuredStatement> = cases
                        .iter()
                        .map(|case| match case {
                            StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence: case_evidence,
                                includes_default,
                            } => StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(Self::coalesce_block(body, global_goto_counts)),
                                evidence: case_evidence.clone(),
                                includes_default: *includes_default,
                            },
                            other => other.clone(),
                        })
                        .collect();
                    let rebuilt = StructuredStatement::Switch {
                        selector: selector.clone(),
                        cases: Arc::from(rebuilt_cases),
                        default: Box::new(Self::coalesce_block(default, global_goto_counts)),
                        evidence: evidence.clone(),
                    };
                    Self::try_lift_try_from_switch(&rebuilt, global_goto_counts)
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
                } => StructuredStatement::Try {
                    body: Box::new(Self::coalesce_block(body, global_goto_counts)),
                    handler: Box::new(Self::coalesce_block(handler, global_goto_counts)),
                    evidence: evidence.clone(),
                    exception: exception.clone(),
                    catch_type: catch_type.clone(),
                    is_finally: *is_finally,
                    catches: catches.clone(),
                    finally: finally.clone(),
                    is_fault: *is_fault,
                },
                _ => stmt.clone(),
            };
            items.push(rewritten);
        }

        // 合并同块内连续共享同一 catch-goto 处理器的受保护段。
        let mut merged: Vec<StructuredStatement> = Vec::with_capacity(items.len());
        let mut i = 0usize;
        while i < items.len() {
            let Some((target, mut merged_evidence)) = Self::try_get_landing_pad_target(&items[i])
            else {
                merged.push(items[i].clone());
                i += 1;
                continue;
            };

            let mut last_match = i;
            for j in i + 1..items.len() {
                if let Some((next_target, next_ev)) = Self::try_get_landing_pad_target(&items[j]) {
                    if next_target != target {
                        break;
                    }

                    last_match = j;
                    merged_evidence = merged_evidence.union(&next_ev);
                    continue;
                }

                if !Self::is_guaranteed_non_throwing(&items[j]) {
                    break;
                }
            }

            // 确认合并段内若有标签，绝不被段外 goto 跳入（否则缩回之前的合法位置）。
            while last_match > i {
                if Self::labels_contained_within(&items[i..=last_match], global_goto_counts) {
                    break;
                }

                last_match -= 1;
                while last_match > i
                    && Self::try_get_landing_pad_target(&items[last_match]).is_none()
                {
                    last_match -= 1;
                }
            }

            if last_match == i {
                merged.push(items[i].clone());
                i += 1;
                continue;
            }

            let mut combined_body: Vec<StructuredStatement> = Vec::new();
            for k in i..=last_match {
                if let StructuredStatement::Try { body, .. } = &items[k]
                    && let Some((t, _)) = Self::try_get_landing_pad_target(&items[k])
                    && t == target
                {
                    combined_body.extend(Self::block_statements(body).iter().cloned());
                } else {
                    combined_body.push(items[k].clone());
                }
            }

            merged.push(StructuredStatement::Try {
                body: Box::new(StructuredStatementFactory::block(combined_body)),
                handler: Box::new(StructuredStatementFactory::block([
                    StructuredStatement::Goto {
                        target_label: target.clone(),
                        evidence: merged_evidence.clone(),
                    },
                ])),
                evidence: merged_evidence,
                exception: None,
                catch_type: None,
                is_finally: false,
                catches: Arc::from(Vec::new()),
                finally: None,
                is_fault: false,
            });
            i = last_match + 1;
        }

        StructuredStatementFactory::block(merged)
    }

    fn try_lift_try_from_if(
        conditional: &StructuredStatement,
        global_goto_counts: &HashMap<String, i32>,
    ) -> StructuredStatement {
        let StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } = conditional
        else {
            return conditional.clone();
        };
        if !Self::is_non_throwing_expression(condition)
            || !Self::labels_contained_within(std::slice::from_ref(conditional), global_goto_counts)
        {
            return conditional.clone();
        }

        let mut shared_target: Option<Arc<str>> = None;
        let mut ev = evidence.clone();
        if !Self::collect_single_handler(Self::block_statements(then), &mut shared_target, &mut ev)
            || (otherwise.is_some()
                && !Self::collect_single_handler(
                    Self::block_statements(otherwise.as_ref().expect("checked")),
                    &mut shared_target,
                    &mut ev,
                ))
            || shared_target.is_none()
        {
            return conditional.clone();
        }
        let shared_target = shared_target.expect("checked above");

        let unwrapped = StructuredStatement::If {
            condition: condition.clone(),
            then: Box::new(Self::unwrap_handler(then, &shared_target)),
            otherwise: otherwise
                .as_ref()
                .map(|otherwise| Box::new(Self::unwrap_handler(otherwise, &shared_target))),
            evidence: evidence.clone(),
        };
        StructuredStatement::Try {
            body: Box::new(StructuredStatementFactory::block([unwrapped])),
            handler: Box::new(StructuredStatementFactory::block([
                StructuredStatement::Goto {
                    target_label: shared_target.clone(),
                    evidence: ev.clone(),
                },
            ])),
            evidence: ev,
            exception: None,
            catch_type: None,
            is_finally: false,
            catches: Arc::from(Vec::new()),
            finally: None,
            is_fault: false,
        }
    }

    fn try_lift_try_from_while(
        loop_statement: &StructuredStatement,
        global_goto_counts: &HashMap<String, i32>,
    ) -> StructuredStatement {
        let StructuredStatement::While {
            condition,
            body,
            evidence,
        } = loop_statement
        else {
            return loop_statement.clone();
        };
        if !Self::is_non_throwing_expression(condition)
            || !Self::labels_contained_within(
                std::slice::from_ref(loop_statement),
                global_goto_counts,
            )
        {
            return loop_statement.clone();
        }

        let mut shared_target: Option<Arc<str>> = None;
        let mut ev = evidence.clone();
        if !Self::collect_single_handler(Self::block_statements(body), &mut shared_target, &mut ev)
            || shared_target.is_none()
        {
            return loop_statement.clone();
        }
        let shared_target = shared_target.expect("checked above");

        let unwrapped = StructuredStatement::While {
            condition: condition.clone(),
            body: Box::new(Self::unwrap_handler(body, &shared_target)),
            evidence: evidence.clone(),
        };
        StructuredStatement::Try {
            body: Box::new(StructuredStatementFactory::block([unwrapped])),
            handler: Box::new(StructuredStatementFactory::block([
                StructuredStatement::Goto {
                    target_label: shared_target.clone(),
                    evidence: ev.clone(),
                },
            ])),
            evidence: ev,
            exception: None,
            catch_type: None,
            is_finally: false,
            catches: Arc::from(Vec::new()),
            finally: None,
            is_fault: false,
        }
    }

    fn try_lift_try_from_switch(
        selection: &StructuredStatement,
        global_goto_counts: &HashMap<String, i32>,
    ) -> StructuredStatement {
        let StructuredStatement::Switch {
            selector,
            cases,
            default,
            evidence,
        } = selection
        else {
            return selection.clone();
        };
        if !Self::is_non_throwing_expression(selector)
            || !Self::labels_contained_within(std::slice::from_ref(selection), global_goto_counts)
        {
            return selection.clone();
        }

        let mut shared_target: Option<Arc<str>> = None;
        let mut ev = evidence.clone();
        for case in cases.iter() {
            let StructuredStatement::SwitchCase { body, .. } = case else {
                return selection.clone();
            };
            if !Self::collect_single_handler(
                Self::block_statements(body),
                &mut shared_target,
                &mut ev,
            ) {
                return selection.clone();
            }
        }

        if !Self::collect_single_handler(
            Self::block_statements(default),
            &mut shared_target,
            &mut ev,
        ) || shared_target.is_none()
        {
            return selection.clone();
        }
        let shared_target = shared_target.expect("checked above");

        let unwrapped_cases: Vec<StructuredStatement> = cases
            .iter()
            .map(|case| match case {
                StructuredStatement::SwitchCase {
                    matches,
                    body,
                    evidence: case_evidence,
                    includes_default,
                } => StructuredStatement::SwitchCase {
                    matches: matches.clone(),
                    body: Box::new(Self::unwrap_handler(body, &shared_target)),
                    evidence: case_evidence.clone(),
                    includes_default: *includes_default,
                },
                other => other.clone(),
            })
            .collect();
        let unwrapped = StructuredStatement::Switch {
            selector: selector.clone(),
            cases: Arc::from(unwrapped_cases),
            default: Box::new(Self::unwrap_handler(default, &shared_target)),
            evidence: evidence.clone(),
        };
        StructuredStatement::Try {
            body: Box::new(StructuredStatementFactory::block([unwrapped])),
            handler: Box::new(StructuredStatementFactory::block([
                StructuredStatement::Goto {
                    target_label: shared_target.clone(),
                    evidence: ev.clone(),
                },
            ])),
            evidence: ev,
            exception: None,
            catch_type: None,
            is_finally: false,
            catches: Arc::from(Vec::new()),
            finally: None,
            is_fault: false,
        }
    }

    fn collect_single_handler(
        statements: &[StructuredStatement],
        shared_target: &mut Option<Arc<str>>,
        evidence: &mut EvidenceSet,
    ) -> bool {
        for stmt in statements {
            if let Some((target, ev)) = Self::try_get_landing_pad_target(stmt) {
                if shared_target
                    .as_ref()
                    .is_some_and(|shared| *shared != target)
                {
                    return false;
                }

                *shared_target = Some(target);
                *evidence = evidence.union(&ev);
                continue;
            }

            if !Self::is_guaranteed_non_throwing(stmt) {
                return false;
            }
        }

        true
    }

    fn unwrap_handler(block: &StructuredStatement, target: &str) -> StructuredStatement {
        let mut output: Vec<StructuredStatement> =
            Vec::with_capacity(Self::block_statements(block).len());
        for stmt in Self::block_statements(block) {
            if let StructuredStatement::Try { body, .. } = stmt
                && let Some((t, _)) = Self::try_get_landing_pad_target(stmt)
                && &*t == target
            {
                output.extend(Self::block_statements(body).iter().cloned());
            } else {
                output.push(stmt.clone());
            }
        }

        StructuredStatementFactory::block(output)
    }

    fn try_get_landing_pad_target(
        statement: &StructuredStatement,
    ) -> Option<(Arc<str>, EvidenceSet)> {
        let StructuredStatement::Try {
            handler,
            evidence,
            exception,
            catch_type,
            is_finally,
            ..
        } = statement
        else {
            return None;
        };
        if *is_finally || exception.is_some() || catch_type.is_some() {
            return None;
        }
        let handler_statements = Self::block_statements(handler);
        if handler_statements.len() != 1 {
            return None;
        }
        let StructuredStatement::Goto { target_label, .. } = &handler_statements[0] else {
            return None;
        };
        Some((target_label.clone(), evidence.clone()))
    }

    fn is_guaranteed_non_throwing(statement: &StructuredStatement) -> bool {
        match statement {
            StructuredStatement::Label { .. }
            | StructuredStatement::Goto { .. }
            | StructuredStatement::Break { .. }
            | StructuredStatement::Continue { .. } => true,
            StructuredStatement::Semantic { statement, .. } => match &statement.kind {
                SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                {
                    Self::is_non_throwing_expression(value)
                }
                SemanticStatementKind::Return { value } => value
                    .as_ref()
                    .is_none_or(|rv| Self::is_non_throwing_expression(rv)),
                _ => false,
            },
            StructuredStatement::Block { statements, .. } => {
                statements.iter().all(Self::is_guaranteed_non_throwing)
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                Self::is_non_throwing_expression(condition)
                    && Self::block_statements(then)
                        .iter()
                        .all(Self::is_guaranteed_non_throwing)
                    && otherwise.as_ref().is_none_or(|otherwise| {
                        Self::block_statements(otherwise)
                            .iter()
                            .all(Self::is_guaranteed_non_throwing)
                    })
            }
            _ => false,
        }
    }

    fn is_non_throwing_expression(expression: &Arc<SemanticExpression>) -> bool {
        SemanticExpressionWalk::all(Some(expression))
            .iter()
            .all(|node| match &node.kind {
                SemanticExpressionKind::Constant { .. }
                | SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. } => true,
                SemanticExpressionKind::Unary { operator, .. }
                    if !matches!(
                        operator.as_ref(),
                        "cast"
                            | "unbox"
                            | "box"
                            | "deref"
                            | "++"
                            | "--"
                            | "post++"
                            | "post--"
                            | "pre_inc"
                            | "post_inc"
                            | "pre_dec"
                            | "post_dec"
                    ) =>
                {
                    true
                }
                // 仅已知源与目标均为基元数值/枚举的转换绝不抛异常；从 object/Unknown 拆箱或强转可能抛 InvalidCastException / NullReferenceException。
                SemanticExpressionKind::Unary { operator, operand }
                    if operator.as_ref() == "cast"
                        && matches!(
                            node.ty,
                            TypeConstraint::Integer { .. }
                                | TypeConstraint::Float { .. }
                                | TypeConstraint::Enum { .. }
                        )
                        && matches!(
                            operand.ty,
                            TypeConstraint::Integer { .. }
                                | TypeConstraint::Float { .. }
                                | TypeConstraint::Enum { .. }
                        ) =>
                {
                    true
                }
                SemanticExpressionKind::Binary { operator, .. }
                    if !matches!(operator.as_ref(), "/" | "%" | "/u" | "%u" | "sdiv" | "udiv") =>
                {
                    true
                }
                SemanticExpressionKind::Binary { operator, .. }
                    if matches!(operator.as_ref(), "/" | "%")
                        && matches!(node.ty, TypeConstraint::Float { .. }) =>
                {
                    true
                }
                _ => false,
            })
    }

    fn drop_unused_labels(body: &StructuredStatement) -> StructuredStatement {
        let mut targets: HashSet<String> = HashSet::new();
        Self::collect_goto_targets(body, &mut targets);
        Self::without(body, &targets)
    }

    fn collect_goto_targets(statement: &StructuredStatement, targets: &mut HashSet<String>) {
        match statement {
            StructuredStatement::Goto { target_label, .. } => {
                targets.insert(target_label.to_string());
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
            StructuredStatement::While { body, .. } => {
                Self::collect_goto_targets(body, targets);
            }
            StructuredStatement::Switch { cases, default, .. } => {
                for case in cases.iter() {
                    Self::collect_goto_targets(case, targets);
                }
                Self::collect_goto_targets(default, targets);
            }
            StructuredStatement::SwitchCase { body, .. } => {
                Self::collect_goto_targets(body, targets);
            }
            StructuredStatement::Try { body, handler, .. } => {
                Self::collect_goto_targets(body, targets);
                Self::collect_goto_targets(handler, targets);
            }
            _ => {}
        }
    }

    fn without(statement: &StructuredStatement, targets: &HashSet<String>) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { statements, .. } => StructuredStatementFactory::block(
                statements
                    .iter()
                    .filter(|item| match item {
                        StructuredStatement::Label { name, .. } => targets.contains(&**name),
                        _ => true,
                    })
                    .map(|item| Self::without(item, targets))
                    .collect::<Vec<_>>(),
            ),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::without(then, targets)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::without(otherwise, targets))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::without(body, targets)),
                evidence: evidence.clone(),
            },
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => {
                let rewritten_cases: Vec<StructuredStatement> = cases
                    .iter()
                    .map(|case| match case {
                        StructuredStatement::SwitchCase {
                            matches,
                            body,
                            evidence: case_evidence,
                            includes_default,
                        } => StructuredStatement::SwitchCase {
                            matches: matches.clone(),
                            body: Box::new(Self::without(body, targets)),
                            evidence: case_evidence.clone(),
                            includes_default: *includes_default,
                        },
                        other => other.clone(),
                    })
                    .collect();
                StructuredStatement::Switch {
                    selector: selector.clone(),
                    cases: Arc::from(rewritten_cases),
                    default: Box::new(Self::without(default, targets)),
                    evidence: evidence.clone(),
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
            } => StructuredStatement::Try {
                body: Box::new(Self::without(body, targets)),
                handler: Box::new(Self::without(handler, targets)),
                evidence: evidence.clone(),
                exception: exception.clone(),
                catch_type: catch_type.clone(),
                is_finally: *is_finally,
                catches: catches.clone(),
                finally: finally.clone(),
                is_fault: *is_fault,
            },
            StructuredStatement::SwitchCase {
                matches,
                body,
                evidence,
                includes_default,
            } => StructuredStatement::SwitchCase {
                matches: matches.clone(),
                body: Box::new(Self::without(body, targets)),
                evidence: evidence.clone(),
                includes_default: *includes_default,
            },
            _ => statement.clone(),
        }
    }
}
