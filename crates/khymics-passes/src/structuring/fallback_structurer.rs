//! Port of `Khymics.Decompiler/Structuring/FallbackStructurer.cs` (513 lines):
//! 每块一个标签的 goto 形态回退结构化：带 try 的连续受保护块合并发成单个 try。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk, SemanticMethod,
    SemanticStatement, SemanticStatementKind,
};
use khymics_core::model::DiagnosticSeverity;

use super::control_flow_coverage_verifier::EdgeCoverageTracker;
use super::control_flow_graph::{
    ControlFlowGraph, ControlFlowNode, StructuredControlFlowEdge, StructuredEdgeKind,
};
use super::semantic_local_collector::SemanticLocalCollector;
use super::structured_ast::{StructuredStatement, StructuringFallback};
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::SwitchStructure;

/// C# `FallbackBuild` 记录。
pub struct FallbackBuild {
    pub body: StructuredStatement,
    pub kind: StructuringFallback,
}

/// C# `FallbackStructurer`（internal sealed class）。
/// NOTE(port): C# 持 `SemanticMethod` 引用；Rust `SemanticMethod` 不可 Clone，
/// 故存共享引用（生命周期参数绑到溯源方法上）。
pub struct FallbackStructurer<'a> {
    method: &'a SemanticMethod,
    graph: ControlFlowGraph,
    pub(crate) coverage: EdgeCoverageTracker,
    local_ids: HashSet<i32>,
    next_synthetic_local: i32,
}

/// <summary>能并进同一个 <c>try</c> 的一段连续块。</summary>
struct GuardedRun {
    length: usize,
    handler: i32,
    guards: Arc<[StructuredControlFlowEdge]>,
    evidence: EvidenceSet,
}

impl<'a> FallbackStructurer<'a> {
    /// <summary>
    /// 往后找合法段尾的步数上限。封闭性要逐块复查，不设限的话大方法上是平方级开销；
    /// 一个源码级 try 不会横跨这么多块，够用。
    /// </summary>
    const MAXIMUM_RUN_LOOKAHEAD: usize = 256;

    pub fn new(
        method: &'a SemanticMethod,
        graph: ControlFlowGraph,
        coverage: EdgeCoverageTracker,
    ) -> Self {
        Self {
            local_ids: SemanticLocalCollector::collect(method),
            method,
            graph,
            coverage,
            next_synthetic_local: i32::MIN,
        }
    }

    /// <summary>
    /// 每块一个标签的 goto 形态：带 jump table 的块由 <see cref="AppendTransfer"/> 发成一条 <c>switch</c>，每个 case 里是 <c>goto B…</c>。
    /// 目标未解析的间接分支在结构化入口已经换成 throw（<see cref="TerminatorNormalization"/>），这里不再有去向不明的边。
    /// 只有 CFG 本身坏了（入口不存在、跳到不存在的块）才没法发，整个方法体写成一句显式失败，错误诊断照报。
    /// </summary>
    pub fn build(&mut self) -> FallbackBuild {
        if self.graph.is_valid() {
            FallbackBuild {
                body: self.build_goto(),
                kind: StructuringFallback::Goto,
            }
        } else {
            let reason = format!(
                "控制流图无效：{}",
                self.graph
                    .diagnostics()
                    .iter()
                    .filter(|item| item.severity == DiagnosticSeverity::Error)
                    .map(|item| item.code.as_ref())
                    .collect::<Vec<_>>()
                    .join("；")
            );
            FallbackBuild {
                body: StructuredStatementFactory::block([StructuredStatementFactory::failure(
                    &reason,
                    &EvidenceSet::empty(),
                )]),
                kind: StructuringFallback::Goto,
            }
        }
    }

    fn build_goto(&mut self) -> StructuredStatement {
        let mut statements: Vec<StructuredStatement> = Vec::new();
        let layout = Self::layout(&self.method, &self.graph);
        let predecessors = self.predecessors();
        let handlers = self.handler_blocks();
        let mut index = 0usize;
        while index < layout.len() {
            statements.push(Self::label_of(&layout[index]));
            let Some(run) = self.take_guarded_run(&layout, &predecessors, &handlers, index) else {
                statements.extend(self.body_of(&layout[index]));
                index += 1;
                continue;
            };
            // 第一个块的标签留在 try 外面，其余块的标签进 try：C# 不许从 try 外面 goto 进来，
            // 所以只有"入口全在段内"的块才允许并进去，这一条由 TakeGuardedRun 把住。
            let mut body: Vec<StructuredStatement> = Vec::new();
            for offset in 0..run.length {
                let node = &layout[index + offset];
                if offset > 0 {
                    body.push(Self::label_of(node));
                }
                body.extend(self.body_of(node));
            }

            statements.push(StructuredStatement::Try {
                body: Box::new(StructuredStatementFactory::block(body)),
                handler: Box::new(StructuredStatementFactory::block([
                    StructuredStatement::Goto {
                        target_label: Arc::from(format!("B{}", run.handler)),
                        evidence: run.evidence.clone(),
                    },
                ])),
                evidence: run.evidence.clone(),
                exception: None,
                catch_type: None,
                is_finally: false,
                catches: Arc::from(Vec::new()),
                finally: None,
                is_fault: false,
            });
            for guard in run.guards.iter() {
                let guard = guard.clone();
                self.coverage.cover(&guard);
            }

            index += run.length;
        }

        StructuredStatementFactory::block(statements)
    }

    fn label_of(node: &ControlFlowNode) -> StructuredStatement {
        StructuredStatement::Label {
            name: Arc::from(format!("B{}", node.block.id)),
            evidence: StructuredStatementFactory::node_evidence(node),
        }
    }

    fn body_of(&mut self, node: &ControlFlowNode) -> Vec<StructuredStatement> {
        let mut body: Vec<StructuredStatement> = StructuredStatementFactory::payload(node)
            .iter()
            .cloned()
            .collect();
        self.append_transfer(node, &mut body, |target, evidence| {
            StructuredStatement::Goto {
                target_label: Arc::from(format!("B{target}")),
                evidence: evidence.clone(),
            }
        });
        body
    }

    /// <summary>
    /// 从 <paramref name="start"/> 起，往后收拢能并进同一个 <c>try</c> 的块。
    ///
    /// 源码里的一个 <c>try</c> 会被编译成一串调用点区间：能抛的指令逐段登记，中间夹着"证明
    /// 不会抛"因而没有登记的缝隙。逐块各发一个 <c>try</c> 就把一个 try 拆成了几十个，所以这里
    /// 把落地点折叠到同一处理器的相邻块收成一段，缝隙块一并吸收——它们不会抛，套进 try 不改变
    /// 行为，而在源码里它们本来就在 try 内。
    ///
    /// 三条底线：段尾必须停在受保护块上，不把 try 之后的代码卷进来；处理器与蹦床块自身绝不
    /// 吸收，否则处理器会落进它自己保护的范围；除首块外每个块的入口必须全在段内，否则外面的
    /// <c>goto</c> 就得跳进 try，那是编不过的。
    /// </summary>
    fn take_guarded_run(
        &self,
        layout: &[ControlFlowNode],
        predecessors: &HashMap<i32, HashSet<i32>>,
        handlers: &HashSet<i32>,
        start: usize,
    ) -> Option<GuardedRun> {
        let first = Self::exception_edge(&layout[start])?;

        let handler = self.fold_handler(first.target);
        let mut guards: Vec<StructuredControlFlowEdge> = Vec::new();
        guards.push(first.clone());
        let mut evidence = first.evidence.clone();

        // 只有一个受保护块时就是原先"逐块一个 try"的形状，段长为 1；往后每找到一个更长的
        // 合法段就替换掉它。
        let mut best = GuardedRun {
            length: 1,
            handler,
            guards: Arc::from(guards.clone()),
            evidence: evidence.clone(),
        };
        let mut window: HashSet<i32> = HashSet::new();
        window.insert(layout[start].block.id);
        let limit = usize::min(layout.len() - start, Self::MAXIMUM_RUN_LOOKAHEAD);
        for offset in 1..limit {
            let candidate = &layout[start + offset];
            let guard = Self::exception_edge(candidate);

            // 处理器与落地点绝不吸收，否则处理器会落进它自己保护的范围；受保护给别的处理器的
            // 块也不能并进来，那是另一个 try。
            if handlers.contains(&candidate.block.id)
                || guard
                    .as_ref()
                    .is_some_and(|guard| self.fold_handler(guard.target) != handler)
            {
                break;
            }

            window.insert(candidate.block.id);
            if guard.is_none() {
                // 缝隙块：仅当块内所有语句确定不会抛出异常时才允许吸收进 try；
                // 含 throw / 调用 / 访存 / 除法 / 转型等可抛语句的无保护块绝不能被吸进无关 try，否则未捕获异常会被错捕。
                if !Self::is_provably_non_throwing_block(candidate) {
                    break;
                }

                continue;
            }
            let guard = guard.expect("checked above");

            guards.push(guard.clone());
            evidence = evidence.union(&guard.evidence);

            // 段尾必须停在受保护块上，且段内除首块外每个块的入口都要在段内——否则外面的
            // goto 就得跳进 try，那是编不过的。窗口越长内部入口越多，所以不能一见违规就停：
            // 接着往后找，取最后一个两条同时成立的位置。
            if Self::closed(predecessors, &window, layout, start, offset) {
                best = GuardedRun {
                    length: offset + 1,
                    handler,
                    guards: Arc::from(guards.clone()),
                    evidence: evidence.clone(),
                };
            }
        }

        Some(best)
    }

    /// <summary>
    /// 把落地点沿"纯转发块"折叠到真正的处理器。
    ///
    /// 编译器给每个 <c>invoke</c> 各发一个落地点，内容往往只有一条跳往公共处理器的分支。
    /// 不折叠，同一个源码级 <c>try</c> 的各块就会指向各不相同的落地点，永远合不成一段。
    /// 只跟"没有语句、终结符是无条件跳转、自己不受保护"的块，遇到别的立刻停。
    /// </summary>
    fn fold_handler(&self, handler: i32) -> i32 {
        let mut visited: HashSet<i32> = HashSet::new();
        let mut current = handler;
        while visited.insert(current) {
            let Some(node) = self.graph.node(current) else {
                break;
            };
            if !StructuredStatementFactory::payload(node).is_empty()
                || Self::exception_edge(node).is_some()
            {
                break;
            }
            let Some(terminator) = StructuredStatementFactory::terminator(&node.block) else {
                break;
            };
            let SemanticStatementKind::Branch { target_block } = terminator.kind else {
                break;
            };
            current = target_block;
        }

        current
    }

    /// <summary>落地点与它们折叠后的处理器。这些块不能被吸收进受保护段。</summary>
    fn handler_blocks(&self) -> HashSet<i32> {
        let mut result: HashSet<i32> = HashSet::new();
        for edge in self
            .graph
            .nodes()
            .values()
            .flat_map(|node| node.successors().iter())
            .filter(|edge| edge.kind == StructuredEdgeKind::Exception)
            .cloned()
            .collect::<Vec<_>>()
        {
            result.insert(edge.target);
            result.insert(self.fold_handler(edge.target));
        }

        result
    }

    /// <summary>
    /// 段内除首块外，每个块的入口是否都来自段内。异常边也算入口：别的块的处理器若指向段内，
    /// 那条 <c>goto</c> 同样得跳进 try。首块不查——它的标签留在 try 外面。
    /// </summary>
    fn closed(
        predecessors: &HashMap<i32, HashSet<i32>>,
        window: &HashSet<i32>,
        layout: &[ControlFlowNode],
        start: usize,
        offset: usize,
    ) -> bool {
        for index in start + 1..=(start + offset) {
            let Some(sources) = predecessors.get(&layout[index].block.id) else {
                return false;
            };
            if sources.is_empty() || !sources.iter().all(|source| window.contains(source)) {
                return false;
            }
        }

        true
    }

    fn predecessors(&self) -> HashMap<i32, HashSet<i32>> {
        let mut result: HashMap<i32, HashSet<i32>> = HashMap::new();
        for edge in self
            .graph
            .nodes()
            .values()
            .flat_map(|node| node.successors().iter())
        {
            result.entry(edge.target).or_default().insert(edge.source);
        }

        result
    }

    /// <summary>
    /// 取本块唯一的异常后继。块粒度已按 LSDA 调用点区间切开，正常情况下至多一条；
    /// 万一出现多条，说明区间切分与预期不符，宁可一条都不发，让覆盖校验如实报缺。
    /// </summary>
    fn exception_edge(node: &ControlFlowNode) -> Option<StructuredControlFlowEdge> {
        let mut single: Option<StructuredControlFlowEdge> = None;
        for edge in node.successors() {
            if edge.kind != StructuredEdgeKind::Exception {
                continue;
            }

            if single.is_some() {
                return None;
            }

            single = Some(edge.clone());
        }

        single
    }

    fn append_transfer<F>(
        &mut self,
        node: &ControlFlowNode,
        statements: &mut Vec<StructuredStatement>,
        transfer: F,
    ) where
        F: Fn(i32, &EvidenceSet) -> StructuredStatement,
    {
        if let Some(jump_table) = &node.switch {
            let selector = self.materialize_selector(node, jump_table, statements);
            statements.push(StructuredStatementFactory::switch_transfer(
                jump_table,
                transfer,
                Some(&selector),
            ));
            let successors = node.successors().to_vec();
            self.coverage.cover_many(&successors);
            return;
        }

        let terminator = StructuredStatementFactory::terminator(&node.block).cloned();
        if let Some(terminator) = &terminator
            && let SemanticStatementKind::Branch { target_block } = terminator.kind
        {
            statements.push(transfer(target_block, &terminator.evidence));
            let successors = node.successors().to_vec();
            self.coverage.cover_many(&successors);
            return;
        }

        if let Some(terminator) = &terminator
            && let SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } = &terminator.kind
        {
            if crate::cached_env!("IL2CPP_TRACE_FALLBACK") == Some("1") {
                eprintln!(
                    "[fallback-transfer] B{} cond={} true=B{} false=B{}",
                    node.block.id,
                    Self::expression_kind_name(condition),
                    true_block,
                    false_block
                );
            }

            statements.push(StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(StructuredStatementFactory::block([transfer(
                    *true_block,
                    &terminator.evidence,
                )])),
                otherwise: Some(Box::new(StructuredStatementFactory::block([transfer(
                    *false_block,
                    &terminator.evidence,
                )]))),
                evidence: terminator.evidence.clone(),
            });

            let successors = node.successors().to_vec();
            self.coverage.cover_many(&successors);
            return;
        }

        if matches!(
            terminator.as_ref().map(|item| &item.kind),
            Some(SemanticStatementKind::Return { .. }) | Some(SemanticStatementKind::Throw { .. })
        ) {
            return;
        }

        let evidence = StructuredStatementFactory::node_evidence(node);
        if let Some(terminator) = &terminator
            && let SemanticStatementKind::IndirectBranch { target } = &terminator.kind
        {
            statements.push(StructuredStatementFactory::failure(
                &format!("B{} 的间接分支目标未解析", node.block.id),
                &evidence.union(&target.evidence),
            ));
            return;
        }

        statements.push(
            if StructuredStatementFactory::is_void(&self.method.return_type) {
                StructuredStatement::Semantic {
                    statement: SemanticStatement {
                        kind: SemanticStatementKind::Return { value: None },
                        evidence: evidence.clone(),
                    },
                    evidence: evidence.clone(),
                }
            } else {
                StructuredStatementFactory::failure(
                    &format!("B{} 缺少显式终结符", node.block.id),
                    &evidence,
                )
            },
        );
    }

    fn materialize_selector(
        &mut self,
        node: &ControlFlowNode,
        jump_table: &SwitchStructure,
        statements: &mut Vec<StructuredStatement>,
    ) -> Arc<SemanticExpression> {
        while self.local_ids.contains(&self.next_synthetic_local) {
            self.next_synthetic_local = self.next_synthetic_local.wrapping_add(1);
        }

        let id = self.next_synthetic_local;
        self.next_synthetic_local = self.next_synthetic_local.wrapping_add(1);
        self.local_ids.insert(id);
        let evidence = jump_table.evidence.union(&jump_table.selector.evidence);
        let local = Arc::new(SemanticExpression::local(
            id,
            Some(Arc::from(format!("__switch_{}", node.block.id))),
            jump_table.selector.ty.clone(),
            evidence.clone(),
        ));
        let assign = SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: local.clone(),
                value: jump_table.selector.clone(),
            },
            evidence: evidence.clone(),
        };
        statements.push(StructuredStatement::Semantic {
            statement: assign,
            evidence,
        });
        local
    }

    /// <summary>
    /// 按控制流线性化，不按块号。Goto 形态里每个块都有标签、每次转移都是显式 <c>goto</c>，
    /// 所以顺序不改变语义，只影响两件事：读起来顺不顺，以及一段受保护区间能不能连成一片。
    ///
    /// 块号顺序会把 φ 边块这类合成块（号都在真块之后）全甩到末尾，控制流上首尾相接的一串块
    /// 因此被隔开；中间那些块的入口来自远处，就不能并进同一个 <c>try</c>。
    ///
    /// 异常边不参与排序：落地点与处理器只能由异常边到达，于是自然留在末尾，不会插进受保护段
    /// 中间把它劈开。
    /// </summary>
    fn layout(method: &SemanticMethod, graph: &ControlFlowGraph) -> Vec<ControlFlowNode> {
        let mut result: Vec<ControlFlowNode> = Vec::new();
        let mut visited: HashSet<i32> = HashSet::new();
        let mut pending: Vec<i32> = Vec::new();
        pending.push(graph.entry_block());
        while let Some(id) = pending.pop() {
            if !visited.insert(id) {
                continue;
            }
            let Some(node) = graph.node(id) else {
                continue;
            };

            result.push(node.clone());
            for target in Self::normal_successors(node).into_iter().rev() {
                if !visited.contains(&target) {
                    pending.push(target);
                }
            }
        }

        // 正常路径走不到的块补在最后：落地点、处理器，以及万一有的孤块。宁可顺序不佳，
        // 也不能漏块——漏一个就是整段逻辑没出现在输出里。
        //
        // 正常和异常两条路都到不了的除外。那不是漏掉的逻辑，是永远不会执行的字节：
        // 数据被当成指令解析出来的残片、整段重复的副本。发出来只能是一串没人跳的标签
        // 和跟在 goto 后面读不到的语句，把真正要读的代码埋掉。
        for block in &method.blocks {
            if graph.reachable_with_exceptions().contains(&block.id)
                && visited.insert(block.id)
                && let Some(node) = graph.node(block.id)
            {
                result.push(node.clone());
            }
        }

        result
    }

    fn is_provably_non_throwing_block(node: &ControlFlowNode) -> bool {
        for structured in StructuredStatementFactory::payload(node).iter() {
            let StructuredStatement::Semantic { statement, .. } = structured else {
                continue;
            };

            if matches!(
                statement.kind,
                SemanticStatementKind::Throw { .. } | SemanticStatementKind::StoreIntrinsic { .. }
            ) {
                return false;
            }

            if Self::may_throw_expression(&SemanticExpressionWalk::evaluated_statement(statement)) {
                return false;
            }
        }

        // 终结符里的条件表达式或 switch 选择子同样可能抛异常（如 if (obj.Prop > 0)），必须纳入判断。
        let terminator = StructuredStatementFactory::terminator(&node.block);
        if let Some(terminator) = terminator
            && let SemanticStatementKind::ConditionalBranch { condition, .. } = &terminator.kind
            && Self::may_throw_expression(&SemanticExpressionWalk::all(Some(condition)))
        {
            return false;
        }

        if let Some(table) = &node.switch
            && Self::may_throw_expression(&SemanticExpressionWalk::all(Some(&table.selector)))
        {
            return false;
        }

        true
    }

    fn may_throw_expression(expressions: &[Arc<SemanticExpression>]) -> bool {
        expressions.iter().any(|expr| {
            matches!(&expr.kind,
                SemanticExpressionKind::Call { .. }
                | SemanticExpressionKind::NewObject { .. }
                | SemanticExpressionKind::NewArray { .. }
                | SemanticExpressionKind::Await { .. }
                | SemanticExpressionKind::Dereference { .. }
                | SemanticExpressionKind::StackAlloc { .. }
                | SemanticExpressionKind::ArrayElement { .. }
                | SemanticExpressionKind::RuntimeIntrinsic { .. }
            ) || matches!(&expr.kind, SemanticExpressionKind::Field { is_static: true, .. })
                || matches!(&expr.kind, SemanticExpressionKind::Field { receiver: Some(receiver), .. }
                    if !matches!(receiver.kind, SemanticExpressionKind::Parameter { index: -1, .. }))
                || matches!(&expr.kind, SemanticExpressionKind::Binary { operator, .. }
                    if matches!(operator.as_ref(), "/" | "%" | "/u" | "%u"))
                || matches!(&expr.kind, SemanticExpressionKind::Unary { operator, .. }
                    if matches!(operator.as_ref(), "cast" | "unbox" | "box" | "++" | "--" | "post++" | "post--" | "pre_inc" | "post_inc" | "pre_dec" | "post_dec"))
        })
    }

    fn normal_successors(node: &ControlFlowNode) -> Vec<i32> {
        let mut result: Vec<i32> = Vec::new();
        for edge in node
            .successors()
            .iter()
            .filter(|edge| edge.kind != StructuredEdgeKind::Exception)
        {
            if !result.contains(&edge.target) {
                result.push(edge.target);
            }
        }
        result
    }

    /// NOTE(port): C# 打 `conditional.Condition.GetType().Name`（嵌套记录名）；
    /// Rust 按 kind 变体名对应输出，仅影响该 trace 文本。
    fn expression_kind_name(expression: &SemanticExpression) -> &'static str {
        match &expression.kind {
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
}
