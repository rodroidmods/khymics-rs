//! Port of `Khymics.Decompiler/Structuring/FlowEquivalence.cs` (2080 lines):
//! 控制流等价性检查——把 CFG 与结构化体、或改写前后的两份结构化体各自降成
//! 同一种小图（`FlowModel`），同步走两张图，路径上执行的语句、条件极性、
//! switch 取值去向对不上就判不等价。归约 / 支配树 / 显式 goto 产物与
//! 只改控制流形状的 resugaring 趟的闸门都靠它。
//!
//! NOTE(port): C# 的 `DecompilerCancellation.ThrowIfCancellationRequested()`
//! 是环境式取消（AsyncLocal）；Rust 侧口径是显式 `CancellationToken` 形参
//! （结构化器经 `StructuringOptions.cancellation_token` 传入），同步探索在
//! `seen.len() & 1023 == 0` 处同频检查（C# 约 1216-1219 与 1569-1572 行），
//! 取消时以 `CancellationError` panic 穿出（由管线按方法折叠，与结构化器
//! 其余检查点一致）。
//! NOTE(port): C# `StructuralEquality.Equal` 靠反射枚举属性比较；Rust 侧在
//! 本文件末尾按同样的排除表（Evidence / Type / ParameterTypes / PreferredName /
//! SsaIdentity / DeclaringInstance）与特判（字段键 / 方法键声明类型、转换目标、
//! `Default` 目标、二元运算符号性、装箱整数、浮点位模式）手写递归相等。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticConversions, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk, SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::{CancellationToken, FieldKey, MethodKey, TypeKey};

use crate::semantics::semantic_constants::SemanticConstants;
use crate::semantics::semantic_variable_writes::SemanticVariableWrites;

use super::control_flow_graph::ControlFlowGraph;
use super::structured_ast::StructuredStatement;
use super::structured_labels::StructuredLabels;
use super::structured_statement_factory::StructuredStatementFactory;

/// 等价性检查的结论。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlowVerdict {
    Equivalent,
    Mismatch,
    /// 含无法建模的结构（异常边、try 等），或搜索规模超限。
    Unknown,
}

/// C# `FlowResult` 记录。
#[derive(Clone, Debug, PartialEq)]
pub struct FlowResult {
    pub verdict: FlowVerdict,
    pub reason: Option<String>,
}

impl FlowResult {
    /// C# `FlowResult.Equivalent`。
    pub fn equivalent() -> Self {
        Self {
            verdict: FlowVerdict::Equivalent,
            reason: None,
        }
    }

    pub fn mismatch(reason: impl Into<String>) -> Self {
        Self {
            verdict: FlowVerdict::Mismatch,
            reason: Some(reason.into()),
        }
    }

    pub fn unknown(reason: impl Into<String>) -> Self {
        Self {
            verdict: FlowVerdict::Unknown,
            reason: Some(reason.into()),
        }
    }

    /// C# `IsMismatch`。
    pub fn is_mismatch(&self) -> bool {
        self.verdict == FlowVerdict::Mismatch
    }
}

/// C# `FlowKind` 枚举。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlowKind {
    /// 执行一条语句；Return / Throw 是终点。
    Statement,
    /// 原子条件分叉（&& / || / ! 已展开）。
    Condition,
    Switch,
    /// 不执行任何东西的转移（标签、块头、空跳板）。
    Jump,
    /// 直落方法末尾，等于不带值的 return。
    End,
    /// CFG 里没有终结符也没有后继的块（noreturn 调用之后）：路径到此为止，后面接什么都执行不到。
    Stop,
}

/// C# `FlowNode` 类。
#[derive(Clone, Debug)]
pub struct FlowNode {
    pub kind: FlowKind,
    /// 诊断用：CFG 侧是 `B12:3`，结构化体侧是语句种类。
    pub origin: String,
    pub statement: Option<SemanticStatement>,
    pub condition: Option<Arc<SemanticExpression>>,
    pub selector: Option<Arc<SemanticExpression>>,
    /// 顺序后继；条件节点的真分支。
    pub next: i32,
    pub false_next: i32,
    /// 每个取值一项（同一目标的多个 case 已摊开）。
    pub cases: Vec<(Arc<SemanticExpression>, i32)>,
    pub default: i32,
    /// 分发块的 default 走不到：能到分发块的索引都过了前面的越界守卫。结构化体把守卫和分发
    /// 收成同一条 switch 或保留守卫 + switch 两种写法，这里都接受。
    pub default_unreachable: bool,
    /// 条件节点是跳转表的越界守卫时，它的分发块节点；结构化体把两者合成一条 switch 时用它去比。
    pub guard_dispatch: i32,
}

impl FlowNode {
    pub fn new(kind: FlowKind, origin: impl Into<String>) -> Self {
        Self {
            kind,
            origin: origin.into(),
            statement: None,
            condition: None,
            selector: None,
            next: -1,
            false_next: -1,
            cases: Vec::new(),
            default: -1,
            default_unreachable: false,
            guard_dispatch: -1,
        }
    }
}

/// 建模失败：前者是「无法判定」，后者是「结构化体本身不合法，直接判不等价」。
enum FlowBuildError {
    /// C# `UnsupportedException`：调用方给出“无法判定”。
    Unsupported(String),
    /// C# `InvalidBodyException`。
    Invalid(String),
}

type FlowBuildResult<T> = Result<T, FlowBuildError>;

/// C# `FlowModel` 类。
#[derive(Clone, Debug)]
pub struct FlowModel {
    pub nodes: Vec<FlowNode>,
    pub entry: i32,
    /// 该模型是否来自 CFG（决定“Stop”与“End”的语义）。
    pub from_graph: bool,
    /// 含异常边方法的正常执行路径投影：仅比对所有非异常路径（try 体 + finally + 正常分支/循环）。
    pub normal_only_for_eh: bool,
    /// 合成的控制标志（goto 消除引入的布尔局部）：只在这份模型里出现，比较时按具体取值跟踪，
    /// 给它们赋常量、按它们分叉都不算“执行的东西”。
    pub flags: HashSet<i32>,
}

impl Default for FlowModel {
    fn default() -> Self {
        Self {
            nodes: Vec::new(),
            entry: 0,
            from_graph: false,
            normal_only_for_eh: false,
            flags: HashSet::new(),
        }
    }
}

impl FlowModel {
    pub fn add(&mut self, node: FlowNode) -> i32 {
        self.nodes.push(node);
        (self.nodes.len() - 1) as i32
    }

    fn node_at(&self, index: i32) -> &FlowNode {
        &self.nodes[index as usize]
    }

    fn node_at_mut(&mut self, index: i32) -> &mut FlowNode {
        &mut self.nodes[index as usize]
    }

    /// switch 的选择子是局部、而整张图里只有一句给它赋值（`x = e; … switch (x)`）：选择子物化成局部
    /// 与直接 switch 那个表达式等价，两种写法（含越界守卫夹在赋值和 switch 之间）都可能出现。
    /// 把选择子换成 `e`、赋值那句当成不存在，两边就用同一个写法比。
    /// 控制流闸门不管数据流：这句赋值的目标之后若还有人读，丢没丢在这里看不出来。
    fn canonicalize_selectors(&mut self) {
        let mut selectors: HashSet<i32> = HashSet::new();
        for node in self.nodes.iter() {
            if node.kind == FlowKind::Switch
                && let Some(selector) = &node.selector
                && let SemanticExpressionKind::Local { id, .. } = &selector.kind
            {
                selectors.insert(*id);
            }
        }

        if selectors.is_empty() {
            return;
        }

        let mut definitions: HashMap<i32, Vec<usize>> = HashMap::new();
        for (index, node) in self.nodes.iter().enumerate() {
            if node.kind == FlowKind::Statement
                && let Some(statement) = &node.statement
                && let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && selectors.contains(id)
            {
                definitions.entry(*id).or_default().push(index);
            }
        }

        let mut values: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        for (id, list) in &definitions {
            if list.len() == 1 {
                let def_node = list[0];
                let value = match &self.nodes[def_node].statement {
                    Some(SemanticStatement {
                        kind: SemanticStatementKind::Assign { value, .. },
                        ..
                    }) => value.clone(),
                    _ => continue,
                };
                if Self::mentions_local(&value, *id)
                    || !FlowEquivalence::is_pure(&value)
                    || self.read_outside_switch_selector(*id, def_node)
                {
                    continue;
                }
                values.insert(*id, value);
                self.nodes[def_node].kind = FlowKind::Jump;
            }
        }

        for node in self.nodes.iter_mut() {
            if node.kind == FlowKind::Switch
                && let Some(selector) = &node.selector
                && let SemanticExpressionKind::Local { id, .. } = &selector.kind
                && let Some(replacement) = values.get(id)
            {
                node.selector = Some(replacement.clone());
            }
        }
    }

    fn read_outside_switch_selector(&self, id: i32, def_node: usize) -> bool {
        for (index, node) in self.nodes.iter().enumerate() {
            if index == def_node {
                continue;
            }

            match node.kind {
                FlowKind::Statement => {
                    if let Some(statement) = &node.statement
                        && SemanticExpressionWalk::all_statement(statement)
                            .iter()
                            .any(|expr| {
                                matches!(&expr.kind, SemanticExpressionKind::Local { id: lid, .. } if *lid == id)
                            })
                    {
                        return true;
                    }
                }
                FlowKind::Condition => {
                    if let Some(condition) = &node.condition
                        && Self::mentions_local(condition, id)
                    {
                        return true;
                    }
                }
                FlowKind::Switch => {
                    let selector_is_this_local = matches!(
                        &node.selector,
                        Some(selector)
                            if matches!(&selector.kind, SemanticExpressionKind::Local { id: sid, .. } if *sid == id)
                    );
                    if !selector_is_this_local
                        && let Some(selector) = &node.selector
                        && Self::mentions_local(selector, id)
                    {
                        return true;
                    }

                    if node
                        .cases
                        .iter()
                        .any(|(matched, _)| Self::mentions_local(matched, id))
                    {
                        return true;
                    }
                }
                _ => {}
            }
        }

        false
    }

    fn mentions_local(expression: &Arc<SemanticExpression>, id: i32) -> bool {
        SemanticExpressionWalk::all(Some(expression))
            .iter()
            .any(|node| matches!(&node.kind, SemanticExpressionKind::Local { id: lid, .. } if *lid == id))
    }

    // ------------------------------------------------------------------ 条件展开

    /// 条件 `expression` 为真去 `when_true`、为假去 `when_false`，
    /// 返回入口节点。`a && b` / `a || b` / `!a` 按短路语义展开成原子分叉，
    /// 常量条件直接折成转移；两边都按同一规则展开，所以 `if (a && b)` 与嵌套 if 等价。
    fn add_condition(
        &mut self,
        expression: &Arc<SemanticExpression>,
        when_true: i32,
        when_false: i32,
        origin: &str,
        guard_dispatch: i32,
    ) -> i32 {
        match &expression.kind {
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => {
                return self.add_condition(operand, when_false, when_true, origin, guard_dispatch);
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "&&" => {
                let right_entry = self.add_condition(right, when_true, when_false, origin, -1);
                return self.add_condition(left, right_entry, when_false, origin, guard_dispatch);
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "||" => {
                let right_entry = self.add_condition(right, when_true, when_false, origin, -1);
                return self.add_condition(left, when_true, right_entry, origin, guard_dispatch);
            }
            _ => {}
        }

        if let Some(constant) = Self::constant_value(expression) {
            let mut node = FlowNode::new(FlowKind::Jump, origin.to_string());
            node.next = if constant { when_true } else { when_false };
            return self.add(node);
        }

        let mut node = FlowNode::new(FlowKind::Condition, origin.to_string());
        node.condition = Some(expression.clone());
        node.next = when_true;
        node.false_next = when_false;
        node.guard_dispatch = guard_dispatch;
        self.add(node)
    }

    // 常量条件的真值按 64 位整数的位看（SemanticConstants.TryInt64，ulong 不经可能溢出的转换）；不是整数的常量说不清。
    // 以前用 IConvertible.ToInt64：超过 long 上限的 ulong、NaN / 超范围的 double 在这里抛 OverflowException，整个方法没反编译。
    fn constant_value(condition: &SemanticExpression) -> Option<bool> {
        let SemanticExpressionKind::Constant { value, .. } = &condition.kind else {
            return None;
        };
        match value {
            ConstValue::Bool(boolean) => Some(*boolean),
            _ => SemanticConstants::try_int64_value(value).map(|integer| integer != 0),
        }
    }

    /// 局部到局部的拷贝（SSA φ 拷贝、寄存器搬运）两边都不计。
    pub fn is_register_move(statement: &SemanticStatement) -> bool {
        matches!(&statement.kind, SemanticStatementKind::Assign { target, value }
            if matches!(target.kind, SemanticExpressionKind::Local { .. })
                && matches!(value.kind, SemanticExpressionKind::Local { .. }))
    }

    // ------------------------------------------------------------------ CFG → 模型

    /// 从 CFG 建模。只看块里的语句和终结符 / 跳转表（切掉的边照样是真实转移），所以同一份尾复制结果上
    /// 所有切边变体共用一个模型。含异常边、间接分支未解析时返回 `None` 并给出原因。
    pub fn of_graph(graph: &ControlFlowGraph) -> (Option<FlowModel>, Option<String>) {
        let nodes = graph.nodes();
        let has_exceptions = graph
            .reachable_with_exceptions()
            .iter()
            .any(|id| !nodes[id].block.exception_successors.is_empty());
        let mut normal_only_for_eh = false;
        if has_exceptions {
            let mut exception_targets: HashSet<i32> = HashSet::new();
            for id in graph.reachable_with_exceptions() {
                for target in nodes[id].block.exception_successors.iter() {
                    exception_targets.insert(*target);
                }
            }

            // 仅当正常执行路径不直接落入异常处理器（非共享 cleanup 入口）时，CFG 正常图与结构化体的正常执行路径（try 体 + finally）严格同构。
            if graph
                .reachable()
                .iter()
                .any(|id| exception_targets.contains(id))
            {
                return (None, Some("含正常可达异常处理器".to_string()));
            }

            normal_only_for_eh = true;
        }

        let mut model = FlowModel {
            from_graph: true,
            normal_only_for_eh,
            ..FlowModel::default()
        };
        let mut ordered: Vec<i32> = graph.reachable().iter().copied().collect();
        ordered.sort_unstable();
        let mut heads: HashMap<i32, i32> = HashMap::new();
        for id in &ordered {
            let head = model.add(FlowNode::new(FlowKind::Jump, format!("B{id}")));
            heads.insert(*id, head);
        }

        let Some(entry) = heads.get(&graph.entry_block()).copied() else {
            return (None, Some("入口块不可达".to_string()));
        };

        for id in &ordered {
            match model.add_block(graph, *id, &heads) {
                Ok(()) => {}
                Err(FlowBuildError::Unsupported(message))
                | Err(FlowBuildError::Invalid(message)) => {
                    return (None, Some(message));
                }
            }
        }

        model.entry = entry;
        model.canonicalize_selectors();
        (Some(model), None)
    }

    fn head_of(heads: &HashMap<i32, i32>, id: i32) -> FlowBuildResult<i32> {
        heads
            .get(&id)
            .copied()
            .ok_or_else(|| FlowBuildError::Unsupported(format!("B{id} 不在可达块里")))
    }

    fn add_block(
        &mut self,
        graph: &ControlFlowGraph,
        id: i32,
        heads: &HashMap<i32, i32>,
    ) -> FlowBuildResult<()> {
        let node = &graph.nodes()[&id];
        let payload: Vec<SemanticStatement> = StructuredStatementFactory::payload(node)
            .iter()
            .filter_map(|item| match item {
                StructuredStatement::Semantic { statement, .. } => Some(statement.clone()),
                _ => None,
            })
            .filter(|statement| !Self::is_register_move(statement))
            .collect();

        // 先造转移，再从后往前把载荷串起来。
        let terminal = payload
            .last()
            .is_some_and(|statement| is_return_or_throw(statement));
        let mut tail: i32;
        if terminal {
            tail = -1;
        } else if let Some(table) = &node.switch {
            tail = self.add_graph_switch(table, heads, id)?;
        } else {
            tail = match StructuredStatementFactory::terminator(&node.block).map(|t| &t.kind) {
                Some(SemanticStatementKind::Branch { target_block }) => {
                    let target = Self::head_of(heads, *target_block)?;
                    let mut jump = FlowNode::new(FlowKind::Jump, format!("B{id}->B{target_block}"));
                    jump.next = target;
                    self.add(jump)
                }
                Some(SemanticStatementKind::ConditionalBranch {
                    condition,
                    true_block,
                    false_block,
                }) => {
                    let when_true = Self::head_of(heads, *true_block)?;
                    let when_false = Self::head_of(heads, *false_block)?;
                    let guard =
                        Self::guard_dispatch_of(graph, id, *true_block, *false_block, heads)?;
                    self.add_condition(condition, when_true, when_false, &format!("B{id}?"), guard)
                }
                Some(SemanticStatementKind::IndirectBranch { .. }) => {
                    return Err(FlowBuildError::Unsupported(format!(
                        "B{id} 的间接分支目标未解析"
                    )));
                }
                None if node.normal_successors().is_empty() => {
                    // 没有终结符也没有后继：noreturn 调用之后，路径到此为止。
                    self.add(FlowNode::new(FlowKind::Stop, format!("B{id}$")))
                }
                _ => {
                    return Err(FlowBuildError::Unsupported(format!(
                        "B{id} 缺少终结符却有后继"
                    )));
                }
            };
        }

        let mut next = tail;
        for index in (0..payload.len()).rev() {
            let mut statement_node = FlowNode::new(FlowKind::Statement, format!("B{id}:{index}"));
            statement_node.next = if is_return_or_throw(&payload[index]) {
                -1
            } else {
                next
            };
            statement_node.statement = Some(payload[index].clone());
            next = self.add(statement_node);
        }
        tail = next;

        let head_index = heads[&id];
        self.node_at_mut(head_index).next = tail;
        Ok(())
    }

    fn add_graph_switch(
        &mut self,
        table: &super::structuring_options::SwitchStructure,
        heads: &HashMap<i32, i32>,
        id: i32,
    ) -> FlowBuildResult<i32> {
        let mut result = FlowNode::new(FlowKind::Switch, format!("B{id}#"));
        result.selector = Some(table.selector.clone());
        result.default_unreachable = table.guard_block.is_some();
        result.default = -1;
        for item in table.cases.iter() {
            let target = Self::head_of(heads, item.target_block)?;
            result.cases.push((item.matched.clone(), target));
        }
        result.default = Self::head_of(heads, table.default_block)?;
        Ok(self.add(result))
    }

    /// 块尾条件是提供者核实过的跳转表越界守卫（`SwitchStructure.GuardBlock`）：一侧是没有载荷的分发块、
    /// 另一侧正是那张表的 default。clang 的稠密 switch 先有一个 `idx > N` 去 default 的守卫，
    /// 归约常把守卫和分发收成同一条 switch。
    fn guard_dispatch_of(
        graph: &ControlFlowGraph,
        guard_id: i32,
        true_block: i32,
        false_block: i32,
        heads: &HashMap<i32, i32>,
    ) -> FlowBuildResult<i32> {
        for (dispatch, other) in [(false_block, true_block), (true_block, false_block)] {
            if let Some(target) = graph.node(dispatch)
                && let Some(table) = &target.switch
                && table.guard_block == Some(guard_id)
                && table.default_block == other
                && StructuredStatementFactory::payload(target)
                    .iter()
                    .all(|item| match item {
                        StructuredStatement::Semantic { statement, .. } => {
                            Self::is_register_move(statement)
                        }
                        _ => false,
                    })
            {
                return Self::head_of(heads, dispatch);
            }
        }

        Ok(-1)
    }

    // ------------------------------------------------------------------ 结构化体 → 模型

    /// 从结构化体建模。体里有 try / foreach / using / dispatcher 时返回 `None`（无法判定）；
    /// 体本身不合法（goto 目标不存在、重复标签、break / continue 无目标）时 `invalid` 给出原因。
    ///
    /// `model_regions` 为真时 try / foreach / using 也建模：try 的处理器与体之间是一处按位置编号的不透明分叉，finally 体正常路径跟在
    /// 体后面、异常路径之后到此为止；foreach 是带不透明条件的循环；using 是资源赋值加体。只适合比较同一棵树改写前后
    /// （两边这些结构一一对应、先序次序不变）。
    pub fn of_body(
        body: &StructuredStatement,
        model_regions: bool,
        normal_only_try: bool,
    ) -> (Option<FlowModel>, Option<String>, Option<String>) {
        let mut builder = BodyBuilder::new(model_regions, normal_only_try);
        let collected = builder.collect_labels(body);
        if let Err(error) = collected {
            return match error {
                FlowBuildError::Unsupported(message) => (None, Some(message), None),
                FlowBuildError::Invalid(message) => (None, None, Some(message)),
            };
        }
        let end = builder.model.add(FlowNode::new(FlowKind::End, "end"));
        match builder.lower(body, end, None, None) {
            Ok(entry) => {
                builder.model.entry = entry;
                builder.model.canonicalize_selectors();
                (Some(builder.model), None, None)
            }
            Err(FlowBuildError::Unsupported(message)) => (None, Some(message), None),
            Err(FlowBuildError::Invalid(message)) => (None, None, Some(message)),
        }
    }

    fn add_condition_simple(
        &mut self,
        condition: &Arc<SemanticExpression>,
        when_true: i32,
        when_false: i32,
        origin: &str,
    ) -> i32 {
        self.add_condition(condition, when_true, when_false, origin, -1)
    }
}

fn is_return_or_throw(statement: &SemanticStatement) -> bool {
    matches!(
        statement.kind,
        SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. }
    )
}

/// 当前外层 `using` / `try..finally` 的清理帧（从内向外）。
#[derive(Clone)]
enum CleanupFrame {
    Using {
        inner_labels: HashSet<String>,
        dispose: SemanticStatement,
    },
    Finally {
        inner_labels: HashSet<String>,
        fin: Box<StructuredStatement>,
    },
}

impl CleanupFrame {
    fn inner_labels(&self) -> &HashSet<String> {
        match self {
            CleanupFrame::Using { inner_labels, .. } => inner_labels,
            CleanupFrame::Finally { inner_labels, .. } => inner_labels,
        }
    }
}

/// C# `BodyBuilder`：结构化体 → 模型。`_ordinals` 按语句节点身份（指针地址）
/// 编号，`try` / `foreach` 按先序编号（两边同一棵树改写前后次序不变）。
struct BodyBuilder {
    model: FlowModel,
    model_regions: bool,
    normal_only_try: bool,
    labels: HashMap<Arc<str>, i32>,
    ordinals: HashMap<usize, i32>,
    current_switch: Option<(Vec<(Arc<SemanticExpression>, i32)>, i32)>,
    cleanup_stack: Vec<CleanupFrame>,
}

impl BodyBuilder {
    fn new(model_regions: bool, normal_only_try: bool) -> Self {
        Self {
            model: FlowModel::default(),
            model_regions,
            normal_only_try,
            labels: HashMap::new(),
            ordinals: HashMap::new(),
            current_switch: None,
            cleanup_stack: Vec::new(),
        }
    }

    fn collect_direct_labels(statement: &StructuredStatement) -> HashSet<String> {
        fn walk(node: &StructuredStatement, labels: &mut HashSet<String>) {
            match node {
                StructuredStatement::Label { name, .. } => {
                    labels.insert(name.to_string());
                }
                StructuredStatement::Block { statements, .. } => {
                    for child in statements.iter() {
                        walk(child, labels);
                    }
                }
                StructuredStatement::If {
                    then, otherwise, ..
                } => {
                    walk(then, labels);
                    if let Some(otherwise) = otherwise {
                        walk(otherwise, labels);
                    }
                }
                StructuredStatement::While { body, .. }
                | StructuredStatement::DoWhile { body, .. }
                | StructuredStatement::For { body, .. }
                | StructuredStatement::ForEach { body, .. }
                | StructuredStatement::Using { body, .. } => walk(body, labels),
                StructuredStatement::Switch { cases, default, .. } => {
                    for item in cases.iter() {
                        if let StructuredStatement::SwitchCase { body, .. } = item {
                            walk(body, labels);
                        }
                    }
                    walk(default, labels);
                }
                StructuredStatement::Try { body, .. } => {
                    walk(body, labels);
                    for clause in node.try_all_catches().iter() {
                        walk(&clause.body, labels);
                    }
                    if let Some(fin) = node.try_effective_finally() {
                        walk(&fin, labels);
                    }
                }
                _ => {}
            }
        }

        let mut labels = HashSet::new();
        walk(statement, &mut labels);
        labels
    }

    fn route_through_exited_cleanups(
        &mut self,
        target_label: &Arc<str>,
        destination: i32,
    ) -> FlowBuildResult<i32> {
        if self.cleanup_stack.is_empty() {
            return Ok(destination);
        }

        // 栈迭代顺序为由外向内（Vec 下标 0 是最外层）：依次为每一个被跳出的清理区域套上清理节点（最后进入的最先执行）。
        let frames = self.cleanup_stack.clone();
        let mut entry = destination;
        for frame in &frames {
            if !frame.inner_labels().contains(&**target_label) {
                entry = match frame {
                    CleanupFrame::Using { dispose, .. } => {
                        let mut node = FlowNode::new(FlowKind::Statement, "using dispose");
                        node.statement = Some(dispose.clone());
                        node.next = entry;
                        self.model.add(node)
                    }
                    CleanupFrame::Finally { fin, .. } => self.lower(fin, entry, None, None)?,
                };
            }
        }

        Ok(entry)
    }

    fn collect_labels(&mut self, statement: &StructuredStatement) -> FlowBuildResult<()> {
        match statement {
            StructuredStatement::Label { name, .. } => {
                let index = self
                    .model
                    .add(FlowNode::new(FlowKind::Jump, format!("label {name}")));
                if self.labels.insert(name.clone(), index).is_some() {
                    return Err(FlowBuildError::Invalid(format!("重复标签 {name}")));
                }
            }
            StructuredStatement::Block { statements, .. } => {
                for child in statements.iter() {
                    self.collect_labels(child)?;
                }
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                self.collect_labels(then)?;
                if let Some(otherwise) = otherwise {
                    self.collect_labels(otherwise)?;
                }
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. } => {
                self.collect_labels(body)?;
            }
            StructuredStatement::Switch { cases, default, .. } => {
                for item in cases.iter() {
                    if let StructuredStatement::SwitchCase { body, .. } = item {
                        self.collect_labels(body)?;
                    }
                }
                self.collect_labels(default)?;
            }
            StructuredStatement::ForEach { body, .. } if self.model_regions => {
                let ordinal = self.ordinals.len() as i32;
                self.ordinals
                    .insert(statement as *const StructuredStatement as usize, ordinal);
                self.collect_labels(body)?;
            }
            StructuredStatement::Using { body, .. } if self.model_regions => {
                self.collect_labels(body)?;
            }
            StructuredStatement::Try { .. } if self.model_regions => {
                let ordinal = self.ordinals.len() as i32;
                self.ordinals
                    .insert(statement as *const StructuredStatement as usize, ordinal);
                let StructuredStatement::Try { body, .. } = statement else {
                    unreachable!("checked above")
                };
                self.collect_labels(body)?;
                if !self.normal_only_try {
                    for clause in statement.try_all_catches().iter() {
                        self.collect_labels(&clause.body)?;
                    }
                }
                if let Some(finally_block) = statement.try_effective_finally() {
                    if StructuredLabels::contains_label(&finally_block) {
                        // finally 体要按正常 / 异常两条路各降一次，里面的标签没法同时落在两处。
                        return Err(FlowBuildError::Unsupported("finally 里有标签".to_string()));
                    }
                    self.collect_labels(&finally_block)?;
                }
            }
            StructuredStatement::ForEach { .. }
            | StructuredStatement::Using { .. }
            | StructuredStatement::Try { .. } => {
                return Err(FlowBuildError::Unsupported(
                    structured_type_name(statement).to_string(),
                ));
            }
            _ => {}
        }

        Ok(())
    }

    fn opaque(name: &str, ordinal: i32) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from(name),
                arguments: Arc::from(vec![SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: ConstValue::I32(ordinal),
                        written_to_register: false,
                    },
                    ty: TypeConstraint::Integer {
                        width: 32,
                        signedness: Signedness::Signed,
                        evidence: EvidenceSet::empty(),
                        is_character: false,
                        is_zero_literal: false,
                    },
                    evidence: EvidenceSet::empty(),
                }]),
                access: None,
                is_slot_address: false,
                access_width: 0,
                structure_return: None,
                calls_resolved_method: false,
                float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                usage_method: None,
                usage_field: None,
            },
            ty: TypeConstraint::Integer {
                width: 1,
                signedness: Signedness::Unsigned,
                evidence: EvidenceSet::empty(),
                is_character: false,
                is_zero_literal: false,
            },
            evidence: EvidenceSet::empty(),
        })
    }

    fn opaque_flag() -> TypeConstraint {
        TypeConstraint::Integer {
            width: 1,
            signedness: Signedness::Unsigned,
            evidence: EvidenceSet::empty(),
            is_character: false,
            is_zero_literal: false,
        }
    }

    /// 从后往前降：`next` 是这条语句执行完之后的去处。
    fn lower(
        &mut self,
        statement: &StructuredStatement,
        next: i32,
        break_target: Option<i32>,
        continue_target: Option<i32>,
    ) -> FlowBuildResult<i32> {
        match statement {
            StructuredStatement::Block { statements, .. } => {
                let mut entry = next;
                for index in (0..statements.len()).rev() {
                    entry = self.lower(&statements[index], entry, break_target, continue_target)?;
                }
                Ok(entry)
            }
            StructuredStatement::Label { name, .. } => {
                let index = self.labels[&**name];
                self.model.node_at_mut(index).next = next;
                Ok(index)
            }
            StructuredStatement::Goto { target_label, .. } => {
                if let Some(target) = self.labels.get(&**target_label).copied() {
                    return self.route_through_exited_cleanups(target_label, target);
                }

                if self.model_regions {
                    // 改写前后对照时，体外的落点（没发出的处理器块）两边一样：当成按标签名区分的终点，同样穿过已离开的清理帧。
                    let mut outside =
                        FlowNode::new(FlowKind::Statement, format!("goto {target_label}（体外）"));
                    let intrinsic = Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                            name: Arc::from("flow.outside"),
                            arguments: Arc::from(vec![SemanticExpression {
                                kind: SemanticExpressionKind::Constant {
                                    value: ConstValue::Str(target_label.clone()),
                                    written_to_register: false,
                                },
                                ty: Self::opaque_flag(),
                                evidence: EvidenceSet::empty(),
                            }]),
                            access: None,
                            is_slot_address: false,
                            access_width: 0,
                            structure_return: None,
                            calls_resolved_method: false,
                            float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                            argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                            usage_method: None,
                            usage_field: None,
                        },
                        ty: Self::opaque_flag(),
                        evidence: EvidenceSet::empty(),
                    });
                    outside.statement = Some(SemanticStatement {
                        kind: SemanticStatementKind::Throw {
                            value: intrinsic,
                            runtime_raised: false,
                            is_rethrow: false,
                        },
                        evidence: EvidenceSet::empty(),
                    });
                    let outside_index = self.model.add(outside);
                    return self.route_through_exited_cleanups(target_label, outside_index);
                }

                Err(FlowBuildError::Invalid(format!(
                    "goto {target_label} 的目标不在体内"
                )))
            }
            StructuredStatement::Break { .. } => break_target.ok_or_else(|| {
                FlowBuildError::Invalid("break 没有可跳出的循环或 switch".to_string())
            }),
            StructuredStatement::Continue { .. } => continue_target
                .ok_or_else(|| FlowBuildError::Invalid("continue 没有可继续的循环".to_string())),
            StructuredStatement::Semantic {
                statement: semantic,
                ..
            } => {
                if FlowModel::is_register_move(semantic) {
                    return Ok(next);
                }

                let mut node = FlowNode::new(FlowKind::Statement, statement_type_name(semantic));
                node.next = if is_return_or_throw(semantic) {
                    -1
                } else {
                    next
                };
                node.statement = Some(semantic.clone());
                Ok(self.model.add(node))
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                let when_true = self.lower(then, next, break_target, continue_target)?;
                let when_false = match otherwise {
                    Some(otherwise) => {
                        self.lower(otherwise, next, break_target, continue_target)?
                    }
                    None => next,
                };
                Ok(self
                    .model
                    .add_condition_simple(condition, when_true, when_false, "if"))
            }
            StructuredStatement::While {
                condition, body, ..
            } => {
                let header = self.model.add(FlowNode::new(FlowKind::Jump, "while"));
                let body_entry = self.lower(body, header, Some(next), Some(header))?;
                let condition_entry = self
                    .model
                    .add_condition_simple(condition, body_entry, next, "while");
                self.model.node_at_mut(header).next = condition_entry;
                Ok(header)
            }
            StructuredStatement::DoWhile {
                body, condition, ..
            } => {
                let latch = self
                    .model
                    .add(FlowNode::new(FlowKind::Jump, "do-while latch"));
                let body_entry = self.lower(body, latch, Some(next), Some(latch))?;
                let condition_entry = self
                    .model
                    .add_condition_simple(condition, body_entry, next, "do-while");
                self.model.node_at_mut(latch).next = condition_entry;
                Ok(body_entry)
            }
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                extra_initializers,
                extra_iterators,
                ..
            } => {
                let header = self.model.add(FlowNode::new(FlowKind::Jump, "for"));
                let mut step = header;
                if !extra_iterators.is_empty() {
                    for extra in extra_iterators.iter().rev() {
                        if !FlowModel::is_register_move(extra) {
                            let mut node = FlowNode::new(FlowKind::Statement, "for extra step");
                            node.statement = Some(extra.clone());
                            node.next = step;
                            step = self.model.add(node);
                        }
                    }
                }

                if !FlowModel::is_register_move(iterator) {
                    let mut node = FlowNode::new(FlowKind::Statement, "for step");
                    node.statement = Some(iterator.clone());
                    node.next = step;
                    step = self.model.add(node);
                }

                let body_entry = self.lower(body, step, Some(next), Some(step))?;
                let condition_entry = self
                    .model
                    .add_condition_simple(condition, body_entry, next, "for");
                self.model.node_at_mut(header).next = condition_entry;
                let mut init_entry = header;
                if !extra_initializers.is_empty() {
                    for extra in extra_initializers.iter().rev() {
                        if !FlowModel::is_register_move(extra) {
                            let mut node = FlowNode::new(FlowKind::Statement, "for extra init");
                            node.statement = Some(extra.clone());
                            node.next = init_entry;
                            init_entry = self.model.add(node);
                        }
                    }
                }

                if FlowModel::is_register_move(initializer) {
                    Ok(init_entry)
                } else {
                    let mut node = FlowNode::new(FlowKind::Statement, "for init");
                    node.statement = Some(initializer.clone());
                    node.next = init_entry;
                    Ok(self.model.add(node))
                }
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                let mut node = FlowNode::new(FlowKind::Switch, "switch");
                node.selector = Some(selector.clone());
                let mut attached = -1;
                let saved_switch = self.current_switch.take();
                // 先为各 case 预留入口跳板，以便 switch 内部 goto case / goto default 解析到真实目标。
                let mut case_entries: Vec<(Arc<SemanticExpression>, i32)> = Vec::new();
                let mut arm_heads: Vec<i32> = Vec::new();
                let default_head = self
                    .model
                    .add(FlowNode::new(FlowKind::Jump, "switch default"));
                for (i, item) in cases.iter().enumerate() {
                    let head = self
                        .model
                        .add(FlowNode::new(FlowKind::Jump, format!("switch case {i}")));
                    arm_heads.push(head);
                    if let StructuredStatement::SwitchCase { matches, .. } = item {
                        for matched in matches.iter() {
                            case_entries.push((Arc::new(matched.clone()), head));
                        }
                    }
                }

                self.current_switch = Some((case_entries, default_head));
                let lowered = (|| {
                    let default_entry = self.lower(default, next, Some(next), continue_target)?;
                    self.model.node_at_mut(default_head).next = default_entry;
                    for (i, item) in cases.iter().enumerate() {
                        let StructuredStatement::SwitchCase {
                            matches,
                            body,
                            includes_default,
                            ..
                        } = item
                        else {
                            continue;
                        };
                        let entry = self.lower(body, next, Some(next), continue_target)?;
                        self.model.node_at_mut(arm_heads[i]).next = entry;
                        for matched in matches.iter() {
                            node.cases.push((Arc::new(matched.clone()), arm_heads[i]));
                        }
                        if *includes_default && attached < 0 {
                            attached = arm_heads[i];
                        }
                    }
                    Ok::<(), FlowBuildError>(())
                })();
                self.current_switch = saved_switch;
                lowered?;
                node.default = if attached >= 0 {
                    attached
                } else {
                    default_head
                };
                Ok(self.model.add(node))
            }
            StructuredStatement::GotoCase { case_value, .. } => {
                let Some((active_cases, active_default)) = &self.current_switch else {
                    return Err(FlowBuildError::Invalid(
                        "goto case 没有外层 switch".to_string(),
                    ));
                };
                let Some(wanted) = case_value else {
                    return Ok(*active_default);
                };
                for (matched, case_target) in active_cases.iter() {
                    if FlowEquivalence::same_case(matched, wanted) {
                        return Ok(*case_target);
                    }
                }
                Err(FlowBuildError::Invalid(
                    "goto case 找不到匹配的 case 分支".to_string(),
                ))
            }
            StructuredStatement::ForEach {
                collection,
                body,
                evidence,
                ..
            } if self.model_regions => {
                let ordinal = self.ordinals[&(statement as *const StructuredStatement as usize)];
                let header = self.model.add(FlowNode::new(FlowKind::Jump, "foreach"));
                let body_entry = self.lower(body, header, Some(next), Some(header))?;
                let condition_entry = self.model.add_condition_simple(
                    &Self::opaque("flow.foreach", ordinal),
                    body_entry,
                    next,
                    "foreach",
                );
                self.model.node_at_mut(header).next = condition_entry;
                let mut node = FlowNode::new(FlowKind::Statement, "foreach collection");
                node.statement = Some(SemanticStatement {
                    kind: SemanticStatementKind::Expression {
                        value: collection.clone(),
                    },
                    evidence: evidence.clone(),
                });
                node.next = header;
                Ok(self.model.add(node))
            }
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                evidence,
                ..
            } if self.model_regions => {
                // using 退出时（含正常、break、continue、跳出区域的 goto）必执行 Dispose 清理动作：建模合成 Dispose 节点以防止跨越 using 搬运代码。
                let dispose_stmt = SemanticStatement {
                    kind: SemanticStatementKind::Expression {
                        value: Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                                name: Arc::from("flow.using.dispose"),
                                arguments: Arc::from(vec![(**resource).clone()]),
                                access: None,
                                is_slot_address: false,
                                access_width: 0,
                                structure_return: None,
                                calls_resolved_method: false,
                                float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                                argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                                usage_method: None,
                                usage_field: None,
                            },
                            ty: Self::opaque_flag(),
                            evidence: evidence.clone(),
                        }),
                    },
                    evidence: evidence.clone(),
                };
                let with_dispose =
                    |model: &mut FlowModel, stmt: &SemanticStatement, target: i32| {
                        let mut dispose_node = FlowNode::new(FlowKind::Statement, "using dispose");
                        dispose_node.statement = Some(stmt.clone());
                        dispose_node.next = target;
                        model.add(dispose_node)
                    };
                let after_using = with_dispose(&mut self.model, &dispose_stmt, next);
                let using_break =
                    break_target.map(|bt| with_dispose(&mut self.model, &dispose_stmt, bt));
                let using_continue =
                    continue_target.map(|ct| with_dispose(&mut self.model, &dispose_stmt, ct));
                self.cleanup_stack.push(CleanupFrame::Using {
                    inner_labels: Self::collect_direct_labels(body),
                    dispose: dispose_stmt,
                });
                let lowered = self.lower(body, after_using, using_break, using_continue);
                self.cleanup_stack.pop();
                let body_entry = lowered?;
                let mut node = FlowNode::new(FlowKind::Statement, "using");
                node.statement = Some(SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: resource.clone(),
                        value: initializer.clone(),
                    },
                    evidence: evidence.clone(),
                });
                node.next = body_entry;
                Ok(self.model.add(node))
            }
            StructuredStatement::Try { .. } if self.model_regions => {
                self.lower_try(statement, next, break_target, continue_target)
            }
            _ => Err(FlowBuildError::Unsupported(
                structured_type_name(statement).to_string(),
            )),
        }
    }

    fn lower_try(
        &mut self,
        statement: &StructuredStatement,
        next: i32,
        break_target: Option<i32>,
        continue_target: Option<i32>,
    ) -> FlowBuildResult<i32> {
        let ordinal = self.ordinals[&(statement as *const StructuredStatement as usize)];
        let exception = Self::opaque("flow.try", ordinal);
        let catches = statement.try_all_catches();
        let fin = statement.try_effective_finally();

        let after_body = match &fin {
            Some(finally_block) => {
                self.lower(finally_block, next, break_target, continue_target)?
            }
            None => next,
        };
        // try/finally（以及带 finally 的 catch）内执行 break / continue / 跳出区域的 goto 之前必须先运行 finally！
        let body_break = match (&fin, break_target) {
            (Some(finally_block), Some(bt)) => Some(self.lower(finally_block, bt, None, None)?),
            _ => break_target,
        };
        let body_continue = match (&fin, continue_target) {
            (Some(finally_block), Some(ct)) => Some(self.lower(finally_block, ct, None, None)?),
            _ => continue_target,
        };

        let StructuredStatement::Try { body, .. } = statement else {
            unreachable!("checked by caller")
        };
        let body_entry = if let Some(finally_block) = &fin {
            self.cleanup_stack.push(CleanupFrame::Finally {
                inner_labels: Self::collect_direct_labels(body),
                fin: finally_block.clone(),
            });
            let lowered = self.lower(body, after_body, body_break, body_continue);
            self.cleanup_stack.pop();
            lowered?
        } else {
            self.lower(body, after_body, body_break, body_continue)?
        };

        if self.normal_only_try {
            return Ok(body_entry);
        }

        if catches.is_empty() && fin.is_some() {
            let finally_block = fin.as_ref().expect("checked above");
            let rethrow = self
                .model
                .add(FlowNode::new(FlowKind::Stop, "finally rethrow"));
            let on_throw = self.lower(finally_block, rethrow, None, None)?;
            return Ok(self
                .model
                .add_condition_simple(&exception, on_throw, body_entry, "try"));
        }

        // 多 catch（以及可选 finally）串联为异常选择链：每条 catch 完成后进入 finally（或 next），break/continue/goto 同样先过 finally。
        let mut handler_chain = match &fin {
            Some(finally_block) => {
                let rethrow = self
                    .model
                    .add(FlowNode::new(FlowKind::Stop, "finally rethrow"));
                self.lower(finally_block, rethrow, None, None)?
            }
            None => self.model.add(FlowNode::new(FlowKind::Stop, "uncaught")),
        };
        for index in (0..catches.len()).rev() {
            let clause = &catches[index];
            let mut catch_entry = if let Some(finally_block) = &fin {
                self.cleanup_stack.push(CleanupFrame::Finally {
                    inner_labels: Self::collect_direct_labels(&clause.body),
                    fin: finally_block.clone(),
                });
                let lowered = self.lower(&clause.body, after_body, body_break, body_continue);
                self.cleanup_stack.pop();
                lowered?
            } else {
                self.lower(&clause.body, after_body, body_break, body_continue)?
            };

            if let Some(filter) = &clause.filter {
                catch_entry = self.model.add_condition_simple(
                    filter,
                    catch_entry,
                    handler_chain,
                    &format!("catch.filter.{index}"),
                );
            }

            handler_chain =
                if index == 0 && catches.len() == 1 && fin.is_none() && clause.filter.is_none() {
                    catch_entry
                } else {
                    self.model.add_condition_simple(
                        &Self::opaque(&format!("flow.catch.{index}"), ordinal),
                        catch_entry,
                        handler_chain,
                        &format!("catch.{index}"),
                    )
                };
        }

        Ok(self
            .model
            .add_condition_simple(&exception, handler_chain, body_entry, "try"))
    }
}

/// 控制流等价性检查：把两份“会执行语句、会做分叉”的东西各自降成同一种小图（`FlowModel`），
/// 同步地走两张图，任何一处对不上就判不等价。
///
/// 两张图可以是 CFG（`FlowModel::of_graph`）和结构化体（`FlowModel::of_body`），
/// 也可以是 resugaring 一趟之前和之后的两份结构化体。判据只有一条：
/// 从入口出发，每条路径上依次执行的语句（同一批语句对象，或结构上相等的语句）、
/// 每次条件分叉的极性、switch 每个取值的去向，两边一致。
///
/// 这比“边都被认领了”强：汇合块被内层臂吃掉后外层另一臂落到方法末尾、break 绑到了错误的循环、
/// do-while 的 continue 绕过 latch 条件、switch 臂接反、条件反向——边覆盖照样记全，这里都会认出来。
/// 尾复制出的副本因为共享同一批语句对象、各自带着自己的后继，天然按“同一份语句”合并比较。
///
/// 有几件事不在检查范围内，遇到时给出“无法判定”而不是“不等价”：
/// 带异常边的方法（try/catch/finally 的语义不是一张纯转移图）、结构化体里的 try / foreach / using /
/// dispatcher。局部到局部的拷贝（SSA φ 拷贝、寄存器搬运）两边都不计：循环归约会把回边上的 φ 拷贝
/// 提到 latch 条件之前，退出那一轮多做一遍拷贝，被拷的是环内变量，出环后没人读。
/// 判据只看语句 / 条件结构，跟脚本、类型名、Unity / metadata 版本无关。
pub struct FlowEquivalence;

const SPIN: i32 = -2;
/// 同步探索的状态数上限。超出按“无法判定”处理。
const MAXIMUM_PAIRS: usize = 2_000_000;
const MAXIMUM_REMEMBERED: usize = 4;
/// 同一对（期望节点，实际节点）最多在这么多种不同的条件记忆下各探索一次。
const MAXIMUM_MEMORIES_PER_PAIR: i32 = 64;

impl FlowEquivalence {
    /// 结构化体 `body` 是否实现了 `graph`（模型）的控制流。
    /// C# `CheckBody(FlowModel, Block)`。
    pub fn check_body(
        graph: &FlowModel,
        body: &StructuredStatement,
        token: &CancellationToken,
    ) -> FlowResult {
        let (actual, unsupported, invalid) =
            FlowModel::of_body(body, graph.normal_only_for_eh, graph.normal_only_for_eh);
        if let Some(invalid) = invalid {
            return FlowResult::mismatch(invalid);
        }

        match actual {
            None => FlowResult::unknown(unsupported.unwrap_or_else(|| "无法建模".to_string())),
            Some(actual) => Self::compare(graph, &actual, token),
        }
    }

    /// 便利重载：CFG 建不了模型时无法判定。C# `CheckBody(ControlFlowGraph, Block)`。
    pub fn check_body_graph(
        graph: &ControlFlowGraph,
        body: &StructuredStatement,
        token: &CancellationToken,
    ) -> FlowResult {
        let (expected, unsupported) = FlowModel::of_graph(graph);
        match expected {
            None => FlowResult::unknown(unsupported.unwrap_or_else(|| "无法建模".to_string())),
            Some(expected) => Self::check_body(&expected, body, token),
        }
    }

    /// 改写之后的结构化体 `after` 是否与改写之前的 `before` 控制流相同。
    /// C# `CheckRewrite(Block, Block)`。两棵树是同一对象（Rust 侧同一引用）时直接等价。
    pub fn check_rewrite(
        before: &StructuredStatement,
        after: &StructuredStatement,
        token: &CancellationToken,
    ) -> FlowResult {
        if std::ptr::eq(before, after) {
            return FlowResult::equivalent();
        }

        let (expected, unsupported_before, invalid_before) =
            FlowModel::of_body(before, false, false);
        let Some(expected) = expected else {
            // 改写之前就不合法或无法建模：没有可比对的基准。
            return FlowResult::unknown(
                invalid_before
                    .or(unsupported_before)
                    .unwrap_or_else(|| "改写前无法建模".to_string()),
            );
        };

        let (actual, unsupported_after, invalid_after) = FlowModel::of_body(after, false, false);
        if let Some(invalid_after) = invalid_after {
            return FlowResult::mismatch(invalid_after);
        }

        match actual {
            None => FlowResult::unknown(
                unsupported_after.unwrap_or_else(|| "改写后无法建模".to_string()),
            ),
            Some(actual) => Self::compare(&expected, &actual, token),
        }
    }

    /// 带合成控制标志的改写核对：`after` 里 `flags` 这些布尔局部只用于控制，
    /// 比较时按具体取值跟踪。两边都建不了模型时判“无法判定”。
    /// C# `CheckRewrite(Block, Block, IReadOnlySet<int>, bool)` —— `ControlFlowStructurer`
    /// 的闸门以 `modelRegions: true` 与空标志集调用。
    pub fn check_rewrite_flags(
        before: &StructuredStatement,
        after: &StructuredStatement,
        flags: &HashSet<i32>,
        model_regions: bool,
        token: &CancellationToken,
    ) -> FlowResult {
        let (expected, unsupported_before, invalid_before) =
            FlowModel::of_body(before, model_regions, false);
        let Some(expected) = expected else {
            return FlowResult::unknown(
                invalid_before
                    .or(unsupported_before)
                    .unwrap_or_else(|| "改写前无法建模".to_string()),
            );
        };

        let (actual, unsupported_after, invalid_after) =
            FlowModel::of_body(after, model_regions, false);
        if let Some(invalid_after) = invalid_after {
            return FlowResult::mismatch(invalid_after);
        }

        let Some(mut actual) = actual else {
            return FlowResult::unknown(
                unsupported_after.unwrap_or_else(|| "改写后无法建模".to_string()),
            );
        };

        actual.flags = flags.clone();
        Self::compare(&expected, &actual, token)
    }

    /// 带标志一侧的 `Settle`：跳转、给标志赋常量、按标志分叉都按当前取值直接走掉。
    /// 同一（节点，取值）再次出现就是不做事的环。
    fn settle_flags(
        model: &FlowModel,
        node_in: i32,
        flags_in: i64,
        bits: &HashMap<i32, i32>,
    ) -> (i32, i64) {
        let mut visited: Option<HashSet<(i32, i64)>> = None;
        let mut node = node_in;
        let mut flags = flags_in;
        let mut hops = 0usize;
        loop {
            if hops > model.nodes.len() {
                let visited = visited.get_or_insert_with(HashSet::new);
                if !visited.insert((node, flags)) {
                    return (SPIN, flags);
                }
            }
            hops += 1;

            let current = model.node_at(node);
            match current.kind {
                FlowKind::Jump => {
                    node = current.next;
                    continue;
                }
                FlowKind::Statement => {
                    let settled = match &current.statement {
                        Some(SemanticStatement {
                            kind: SemanticStatementKind::Assign { target, value },
                            ..
                        }) => match &target.kind {
                            SemanticExpressionKind::Local { id, .. } => bits
                                .get(id)
                                .copied()
                                .zip(FlowModel::constant_value(value))
                                .map(|(bit, constant)| {
                                    if constant {
                                        flags |= 1i64 << bit;
                                    } else {
                                        flags &= !(1i64 << bit);
                                    }
                                    current.next
                                }),
                            _ => None,
                        },
                        _ => None,
                    };
                    match settled {
                        Some(next_node) => {
                            node = next_node;
                            continue;
                        }
                        None => return (node, flags),
                    }
                }
                FlowKind::Condition => {
                    let tested_bit = match &current.condition {
                        Some(condition) => match &condition.kind {
                            SemanticExpressionKind::Local { id, .. } => bits.get(id).copied(),
                            _ => None,
                        },
                        None => None,
                    };
                    match tested_bit {
                        Some(bit) => {
                            node = if flags & (1i64 << bit) != 0 {
                                current.next
                            } else {
                                current.false_next
                            };
                            continue;
                        }
                        None => return (node, flags),
                    }
                }
                _ => return (node, flags),
            }
        }
    }

    /// `Compare` 的带标志版本：状态是（期望侧节点，实际侧节点，实际侧标志取值）。
    fn compare_with_flags(
        expected: &FlowModel,
        actual: &FlowModel,
        token: &CancellationToken,
    ) -> FlowResult {
        let mut ordered_flags: Vec<i32> = actual.flags.iter().copied().collect();
        ordered_flags.sort_unstable();
        let mut bits: HashMap<i32, i32> = HashMap::new();
        for id in ordered_flags {
            if bits.len() >= 62 {
                return FlowResult::unknown("合成标志过多");
            }
            let bit = bits.len() as i32;
            bits.insert(id, bit);
        }

        let mut seen: HashSet<(i32, i32, i64)> = HashSet::new();
        let mut pending: Vec<(i32, i32, i64)> = vec![(expected.entry, actual.entry, 0)];
        while let Some((expected_node, actual_node, state_flags)) = pending.pop() {
            // C# `if ((seen.Count & 1023) == 0) ThrowIfCancellationRequested();`
            if seen.len() & 1023 == 0
                && let Err(err) = token.throw_if_cancellation_requested()
            {
                std::panic::panic_any(err);
            }
            let x = Self::settle(expected, expected_node, 0);
            let (y, flags) = Self::settle_flags(actual, actual_node, state_flags, &bits);
            if x == SPIN || y == SPIN {
                if x == SPIN && y == SPIN {
                    continue;
                }

                return FlowResult::mismatch("一侧是不做事的死循环，另一侧不是");
            }

            if !seen.insert((x, y, flags)) {
                continue;
            }

            if seen.len() > MAXIMUM_PAIRS {
                return FlowResult::unknown("同步探索规模超限");
            }

            let left = expected.node_at(x);
            let right = actual.node_at(y);
            if left.kind == FlowKind::Stop && (expected.from_graph || right.kind == FlowKind::Stop)
            {
                continue;
            }

            if left.kind == FlowKind::Condition
                && left.guard_dispatch >= 0
                && right.kind == FlowKind::Switch
            {
                let dispatch = Self::settle(expected, left.guard_dispatch, 0);
                if dispatch == SPIN {
                    return FlowResult::mismatch("分发块是死循环");
                }

                pending.push((dispatch, y, flags));
                continue;
            }

            if is_void_return(left) && right.kind == FlowKind::End
                || left.kind == FlowKind::End && is_void_return(right)
                || left.kind == FlowKind::End && right.kind == FlowKind::End
            {
                continue;
            }

            if left.kind == FlowKind::Condition
                && left.condition.as_ref().is_some_and(|c| Self::is_pure(c))
                && (right.kind != FlowKind::Condition
                    || right
                        .condition
                        .as_ref()
                        .and_then(|rc| left.condition.as_ref().map(|lc| Self::polarity(rc, lc)))
                        .unwrap_or_default()
                        .is_none())
            {
                pending.push((left.next, y, flags));
                pending.push((left.false_next, y, flags));
                continue;
            }

            if right.kind == FlowKind::Condition
                && right.condition.as_ref().is_some_and(|c| Self::is_pure(c))
                && (left.kind != FlowKind::Condition
                    || left
                        .condition
                        .as_ref()
                        .and_then(|lc| right.condition.as_ref().map(|rc| Self::polarity(rc, lc)))
                        .unwrap_or_default()
                        .is_none())
            {
                pending.push((x, right.next, flags));
                pending.push((x, right.false_next, flags));
                continue;
            }

            if left.kind != right.kind {
                return FlowResult::mismatch(format!(
                    "{} 对 {}：路径上执行的东西不同",
                    describe_node(left),
                    describe_node(right)
                ));
            }

            match left.kind {
                FlowKind::Statement => {
                    let left_statement = left.statement.as_ref().expect("Statement node");
                    let right_statement = right.statement.as_ref().expect("Statement node");
                    if !Self::same_statement(left_statement, right_statement) {
                        return FlowResult::mismatch(format!(
                            "{} 的语句 {} 与另一侧的 {} 不是同一句",
                            left.origin,
                            brief_statement(left_statement),
                            brief_statement(right_statement)
                        ));
                    }

                    if !is_return_or_throw(left_statement) {
                        pending.push((left.next, right.next, flags));
                    }
                }
                FlowKind::Condition => {
                    let left_condition = left.condition.as_ref().expect("Condition node");
                    let right_condition = right.condition.as_ref().expect("Condition node");
                    match Self::polarity(right_condition, left_condition) {
                        Some(true) => {
                            pending.push((left.next, right.next, flags));
                            pending.push((left.false_next, right.false_next, flags));
                        }
                        Some(false) => {
                            pending.push((left.next, right.false_next, flags));
                            pending.push((left.false_next, right.next, flags));
                        }
                        None => {
                            return FlowResult::mismatch(format!(
                                "{} 的条件与另一侧的条件不是同一个（或不是它的反面）",
                                left.origin
                            ));
                        }
                    }
                }
                FlowKind::Switch => {
                    let mut pairs: Vec<(i32, i32)> = Vec::new();
                    if let Some(failure) = Self::switch_pairs(left, right, &mut pairs) {
                        return failure;
                    }
                    for (a, b) in pairs {
                        pending.push((a, b, flags));
                    }
                }
                FlowKind::End => {}
                _ => {}
            }
        }

        FlowResult::equivalent()
    }

    fn settle(model: &FlowModel, node_in: i32, depth: i32) -> i32 {
        let mut node = node_in;
        for _ in 0..=model.nodes.len() {
            let current = model.node_at(node);
            if current.kind == FlowKind::Jump {
                node = current.next;
                continue;
            }

            // 两臂去同一处且条件没有副作用：求不求值都一样，等于一次跳转。
            if current.kind == FlowKind::Condition
                && depth < 8
                && current
                    .condition
                    .as_ref()
                    .is_some_and(|condition| Self::is_pure(condition))
            {
                let when_true = Self::settle(model, current.next, depth + 1);
                if when_true != SPIN
                    && when_true == Self::settle(model, current.false_next, depth + 1)
                {
                    return when_true;
                }
            }

            return node;
        }

        SPIN
    }

    /// 条件表达式没有副作用且不会抛异常（不含调用、分配、await、整除/取模、可抛强转/自增、可空字段读与数组访问）。
    pub fn is_pure(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Local { .. } => true,
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                if matches!(operator.as_ref(), "/" | "%" | "/u" | "%u") {
                    matches!(operator.as_ref(), "/" | "%")
                        && matches!(expression.ty, TypeConstraint::Float { .. })
                        && Self::is_pure(left)
                        && Self::is_pure(right)
                } else {
                    Self::is_pure(left) && Self::is_pure(right)
                }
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
                ) && Self::is_pure(operand)
            }
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => matches!(
                &receiver.kind,
                SemanticExpressionKind::Parameter { index: -1, .. }
            ),
            _ => false,
        }
    }

    /// 两张图从入口同步走，每一对状态检查一次。
    pub fn compare(
        expected: &FlowModel,
        actual: &FlowModel,
        token: &CancellationToken,
    ) -> FlowResult {
        if !actual.flags.is_empty() {
            return Self::compare_with_flags(expected, actual, token);
        }

        let mut memory = ConditionMemory::new();
        let mut seen: HashSet<(i32, i32, i32)> = HashSet::new();
        let mut pending: Vec<(i32, i32, i32)> = vec![(expected.entry, actual.entry, 0)];

        // 记忆只在结构化一侧重测一个纯条件时读（Recall）。那一侧根本不测的条件记下来什么也不决定，只会让状态按
        // 记忆的组合翻倍：循环里十几个 case 各测一次自己的条件（TMP_PhoneNumberValidator.Validate）时有两万多种记忆、
        // 一百多万个状态，一次核对要几分钟。只记结构化一侧还测得到（同一个或它的反面）的条件：
        // 这一侧此刻没在测的，它有一处测就算；它正在测的这一处不算，得另有一处（elsewhere）——
        // 每个 case 的条件两侧各只测一处、又是同步测的，记下来没有谁会来读，却让每一对节点的记忆按「最近走过哪几个 case」
        // 翻出上千种，核对整趟判不出（g3 ES3Type_SkinnedMeshRenderer.ReadComponent：二十几个 case 的字符串 switch，
        // 一趟把 case 跳错了地方的改写因此被放行）。
        let recallable: Vec<Arc<SemanticExpression>> = actual
            .nodes
            .iter()
            .filter(|node| {
                node.kind == FlowKind::Condition
                    && node
                        .condition
                        .as_ref()
                        .is_some_and(|condition| Self::is_pure(condition))
            })
            .map(|node| node.condition.clone().expect("checked above"))
            .collect();
        let mut tests: HashMap<usize, i32> = HashMap::new();

        // 同一对节点在不同记忆下各走一遍：循环每一圈记下不同的条件时，记忆的组合会爆炸（十几个 case 各测自己的条件，
        // 四条记忆就是几万种组合、一百多万个状态）。一对节点出现的记忆超过上限就判「无法判定」——跑满状态上限也是这个结论，
        // 只是要几分钟。
        let mut memories_per_pair: HashMap<(i32, i32), i32> = HashMap::new();

        while let Some((expected_node, actual_node, state_memory)) = pending.pop() {
            // C# `if ((seen.Count & 1023) == 0) ThrowIfCancellationRequested();`
            if seen.len() & 1023 == 0
                && let Err(err) = token.throw_if_cancellation_requested()
            {
                std::panic::panic_any(err);
            }
            let x = Self::settle(expected, expected_node, 0);
            let y = Self::settle(actual, actual_node, 0);
            let known = state_memory;
            if x == SPIN || y == SPIN {
                if x == SPIN && y == SPIN {
                    continue;
                }

                return FlowResult::mismatch("一侧是不做事的死循环，另一侧不是");
            }

            if !seen.insert((x, y, known)) {
                continue;
            }

            if seen.len() > MAXIMUM_PAIRS {
                return FlowResult::unknown("同步探索规模超限");
            }

            let variants = {
                let entry = memories_per_pair.entry((x, y)).or_insert(0);
                *entry += 1;
                *entry
            };
            if variants > MAXIMUM_MEMORIES_PER_PAIR {
                return FlowResult::unknown("同一对节点的条件记忆组合超限");
            }

            let left = expected.node_at(x);
            let right = actual.node_at(y);
            if left.kind == FlowKind::Stop && (expected.from_graph || right.kind == FlowKind::Stop)
            {
                continue;
            }

            // 越界守卫：CFG 的条件节点是跳转表的守卫，结构化体把守卫和分发合成了 switch。
            if left.kind == FlowKind::Condition
                && left.guard_dispatch >= 0
                && right.kind == FlowKind::Switch
            {
                let dispatch = Self::settle(expected, left.guard_dispatch, 0);
                if dispatch == SPIN {
                    return FlowResult::mismatch("分发块是死循环");
                }

                pending.push((dispatch, y, known));
                continue;
            }

            if is_void_return(left) && right.kind == FlowKind::End
                || left.kind == FlowKind::End && is_void_return(right)
                || left.kind == FlowKind::End && right.kind == FlowKind::End
            {
                continue;
            }

            // 结构化一侧重测一个沿路判定过、操作数没变的纯条件：结果已定，只走那一臂。
            if right.kind == FlowKind::Condition
                && right.condition.as_ref().is_some_and(|c| Self::is_pure(c))
                && (left.kind != FlowKind::Condition
                    || left
                        .condition
                        .as_ref()
                        .and_then(|lc| right.condition.as_ref().map(|rc| Self::polarity(rc, lc)))
                        .unwrap_or_default()
                        .is_none())
                && let Some(decided) =
                    memory.recall(known, right.condition.as_ref().expect("checked above"))
            {
                let next_node = if decided {
                    right.next
                } else {
                    right.false_next
                };
                pending.push((x, next_node, known));
                continue;
            }

            // 没有副作用的条件：两臂都和对面那一侧等价，这次测试就是多余的（if (c) W else W 与 W 相同）。
            // 两侧走到这里执行过的语句一一相同、状态相同：这一臂上 c 的真假同样记下，对面之后（操作数没被改写时）再测 c
            // 只走一致的那一臂——相同的首句提到 if 之前（先做 S 再测 c）就是这样的先后。
            if left.kind == FlowKind::Condition
                && left.condition.as_ref().is_some_and(|c| Self::is_pure(c))
                && (right.kind != FlowKind::Condition
                    || right
                        .condition
                        .as_ref()
                        .and_then(|rc| left.condition.as_ref().map(|lc| Self::polarity(rc, lc)))
                        .unwrap_or_default()
                        .is_none())
            {
                let left_condition = left.condition.clone().expect("checked above");
                pending.push((
                    left.next,
                    y,
                    remember_condition(
                        &mut memory,
                        &mut tests,
                        &recallable,
                        known,
                        &left_condition,
                        true,
                        false,
                    ),
                ));
                pending.push((
                    left.false_next,
                    y,
                    remember_condition(
                        &mut memory,
                        &mut tests,
                        &recallable,
                        known,
                        &left_condition,
                        false,
                        false,
                    ),
                ));
                continue;
            }

            if right.kind == FlowKind::Condition
                && right.condition.as_ref().is_some_and(|c| Self::is_pure(c))
                && (left.kind != FlowKind::Condition
                    || left
                        .condition
                        .as_ref()
                        .and_then(|lc| right.condition.as_ref().map(|rc| Self::polarity(rc, lc)))
                        .unwrap_or_default()
                        .is_none())
            {
                let right_condition = right.condition.clone().expect("checked above");
                pending.push((
                    x,
                    right.next,
                    remember_condition(
                        &mut memory,
                        &mut tests,
                        &recallable,
                        known,
                        &right_condition,
                        true,
                        true,
                    ),
                ));
                pending.push((
                    x,
                    right.false_next,
                    remember_condition(
                        &mut memory,
                        &mut tests,
                        &recallable,
                        known,
                        &right_condition,
                        false,
                        true,
                    ),
                ));
                continue;
            }

            if left.kind != right.kind {
                return FlowResult::mismatch(format!(
                    "{} 对 {}：路径上执行的东西不同",
                    describe_node(left),
                    describe_node(right)
                ));
            }

            match left.kind {
                FlowKind::Statement => {
                    let left_statement = left.statement.as_ref().expect("Statement node");
                    let right_statement = right.statement.as_ref().expect("Statement node");
                    if !Self::same_statement(left_statement, right_statement) {
                        return FlowResult::mismatch(format!(
                            "{} 的语句 {} 与另一侧的 {} 不是同一句",
                            left.origin,
                            brief_statement(left_statement),
                            brief_statement(right_statement)
                        ));
                    }

                    if !is_return_or_throw(left_statement) {
                        let after = memory.after(known, right_statement);
                        pending.push((left.next, right.next, after));
                    }
                }
                FlowKind::Condition => {
                    let left_condition = left.condition.as_ref().expect("Condition node");
                    let right_condition = right.condition.as_ref().expect("Condition node");
                    let pure = Self::is_pure(right_condition);
                    let right_condition = right_condition.clone();
                    match Self::polarity(&right_condition, left_condition) {
                        Some(true) => {
                            let remembered_true = if pure {
                                remember_condition(
                                    &mut memory,
                                    &mut tests,
                                    &recallable,
                                    known,
                                    &right_condition,
                                    true,
                                    true,
                                )
                            } else {
                                known
                            };
                            let remembered_false = if pure {
                                remember_condition(
                                    &mut memory,
                                    &mut tests,
                                    &recallable,
                                    known,
                                    &right_condition,
                                    false,
                                    true,
                                )
                            } else {
                                known
                            };
                            pending.push((left.next, right.next, remembered_true));
                            pending.push((left.false_next, right.false_next, remembered_false));
                        }
                        Some(false) => {
                            let remembered_false = if pure {
                                remember_condition(
                                    &mut memory,
                                    &mut tests,
                                    &recallable,
                                    known,
                                    &right_condition,
                                    false,
                                    true,
                                )
                            } else {
                                known
                            };
                            let remembered_true = if pure {
                                remember_condition(
                                    &mut memory,
                                    &mut tests,
                                    &recallable,
                                    known,
                                    &right_condition,
                                    true,
                                    true,
                                )
                            } else {
                                known
                            };
                            pending.push((left.next, right.false_next, remembered_false));
                            pending.push((left.false_next, right.next, remembered_true));
                        }
                        None => {
                            return FlowResult::mismatch(format!(
                                "{} 的条件与另一侧的条件不是同一个（或不是它的反面）",
                                left.origin
                            ));
                        }
                    }
                }
                FlowKind::Switch => {
                    let mut pairs: Vec<(i32, i32)> = Vec::new();
                    if let Some(failure) = Self::switch_pairs(left, right, &mut pairs) {
                        return failure;
                    }

                    for (next_expected, next_actual) in pairs {
                        pending.push((next_expected, next_actual, known));
                    }
                }
                FlowKind::End => {}
                _ => {}
            }
        }

        FlowResult::equivalent()
    }

    fn switch_pairs(
        left: &FlowNode,
        right: &FlowNode,
        pending: &mut Vec<(i32, i32)>,
    ) -> Option<FlowResult> {
        if !StructuralEquality::equal_expression(
            left.selector.as_ref().expect("Switch node"),
            right.selector.as_ref().expect("Switch node"),
        ) {
            return Some(FlowResult::mismatch(format!(
                "{} 的 switch 选择子与另一侧不同",
                left.origin
            )));
        }

        // 取值全集：两边出现过的所有取值。每个取值在两边去向必须一致，没出现的取值走 default。
        let mut values: Vec<Arc<SemanticExpression>> = Vec::new();
        for (matched, _) in left.cases.iter().chain(right.cases.iter()) {
            if !values.iter().any(|value| Self::same_case(value, matched)) {
                values.push(matched.clone());
            }
        }

        fn target_of(node: &FlowNode, value: &SemanticExpression) -> i32 {
            for (matched, target) in node.cases.iter() {
                if FlowEquivalence::same_case(matched, value) {
                    return *target;
                }
            }
            node.default
        }

        for value in &values {
            pending.push((target_of(left, value), target_of(right, value)));
        }

        if !left.default_unreachable {
            pending.push((left.default, right.default));
        }

        None
    }

    fn same_statement(left: &SemanticStatement, right: &SemanticStatement) -> bool {
        if std::ptr::eq(left, right) {
            return true;
        }

        match (&left.kind, &right.kind) {
            (
                SemanticStatementKind::Return { value: a },
                SemanticStatementKind::Return { value: b },
            ) => same_optional(a, b),
            (
                SemanticStatementKind::Throw {
                    value: a,
                    runtime_raised: a_raised,
                    is_rethrow: a_rethrow,
                },
                SemanticStatementKind::Throw {
                    value: b,
                    runtime_raised: b_raised,
                    is_rethrow: b_rethrow,
                },
            ) => {
                a_rethrow == b_rethrow
                    && a_raised == b_raised
                    && StructuralEquality::equal_expression(a, b)
            }
            (
                SemanticStatementKind::Assign {
                    target: a_target,
                    value: a_value,
                },
                SemanticStatementKind::Assign {
                    target: b_target,
                    value: b_value,
                },
            ) => {
                StructuralEquality::equal_expression(a_target, b_target)
                    && StructuralEquality::equal_expression(a_value, b_value)
            }
            (
                SemanticStatementKind::Expression { value: a },
                SemanticStatementKind::Expression { value: b },
            ) => StructuralEquality::equal_expression(a, b),
            _ => StructuralEquality::equal_statement(left, right),
        }
    }

    /// case 值按 64 位整数的位比（Mono.Security BigInteger.op_Subtraction 的 0xFFFFFFFF_FFFFFFFF 曾在 IConvertible.ToInt64 里溢出，整个方法没反编译）。
    pub fn same_case(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        if StructuralEquality::equal_expression(left, right) {
            return true;
        }

        match (
            SemanticConstants::try_int64(left),
            SemanticConstants::try_int64(right),
        ) {
            (Some(a), Some(b)) => a == b,
            _ => false,
        }
    }

    /// 结构化体的条件是块尾条件本身（`true`）还是它的反面（`false`），都不是时为 `None`。
    /// `StructuredStatementFactory::Negate` 剥 `!`、翻关系运算符、换 op_Equality / op_Inequality，
    /// 新包的 `!` 节点类型和证据可能与原节点不同，所以先把两边都化成“去掉所有 ! 之后的核 + 极性”再比。
    pub fn polarity(
        structured: &SemanticExpression,
        original: &SemanticExpression,
    ) -> Option<bool> {
        if StructuralEquality::equal_expression(structured, original) {
            return Some(true);
        }

        let original_arc = Arc::new(original.clone());
        if StructuralEquality::equal_expression(
            structured,
            &StructuredStatementFactory::negate(&original_arc),
        ) {
            return Some(false);
        }

        let (left, left_positive) = strip_not(&Arc::new(structured.clone()));
        let (right, right_positive) = strip_not(&original_arc);
        if StructuralEquality::equal_expression(&left, &right) {
            return Some(left_positive == right_positive);
        }

        // Negate(核) 化简后是“核的反面”：结构化条件若等于它，极性要再翻一次。
        let right_core = Arc::new((*right).clone());
        let (negated_core, negated_positive) =
            strip_not(&StructuredStatementFactory::negate(&right_core));
        if StructuralEquality::equal_expression(&left, &negated_core) {
            Some(left_positive == (negated_positive ^ right_positive))
        } else {
            None
        }
    }
}

fn is_void_return(node: &FlowNode) -> bool {
    node.kind == FlowKind::Statement
        && matches!(
            &node.statement,
            Some(SemanticStatement {
                kind: SemanticStatementKind::Return { value: None },
                ..
            })
        )
}

fn same_optional(
    left: &Option<Arc<SemanticExpression>>,
    right: &Option<Arc<SemanticExpression>>,
) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(a), Some(b)) => StructuralEquality::equal_expression(a, b),
        _ => false,
    }
}

fn strip_not(expression: &Arc<SemanticExpression>) -> (Arc<SemanticExpression>, bool) {
    let mut positive = true;
    let mut current = expression.clone();
    while let SemanticExpressionKind::Unary { operator, operand } = &current.kind {
        if operator.as_ref() != "!" {
            break;
        }
        current = operand.clone();
        positive = !positive;
    }
    (current, positive)
}

fn remember_condition(
    memory: &mut ConditionMemory,
    tests: &mut HashMap<usize, i32>,
    recallable: &[Arc<SemanticExpression>],
    known: i32,
    condition: &Arc<SemanticExpression>,
    value: bool,
    elsewhere: bool,
) -> i32 {
    let key = Arc::as_ptr(condition) as usize;
    let count = *tests.entry(key).or_insert_with(|| {
        recallable
            .iter()
            .filter(|item| FlowEquivalence::polarity(item, condition).is_some())
            .count() as i32
    });

    if count > if elsewhere { 1 } else { 0 } {
        memory.remember(known, condition, value)
    } else {
        known
    }
}

/// 结构化一侧沿路判定过的纯条件（最多记 `MAXIMUM_REMEMBERED` 条）。同一个纯条件、操作数在两次判定之间
/// 没被改写时，再测一次只能得到同一个结果——两出口循环出环后按头部条件分「找到 / 走完」就是这样的重测。
/// 记进状态里，重测时只走一致的那一臂；CFG 那侧没有这次测试，否则两臂都试会把不可能的那条路当成不等价。
///
/// NOTE(port): C# 用 `RuntimeHelpers.GetHashCode(condition)`（引用哈希）分桶再按引用相等
/// 验桶；Rust 侧以 `Arc` 指针地址做同样的分桶键（`DefaultHasher` 不可复现 C# 哈希，
/// 但分桶只影响性能、等价判定走 `SameSet` 的引用相等，与 C# 一致）。
struct ConditionMemory {
    sets: Vec<Vec<(Arc<SemanticExpression>, bool)>>,
    by_hash: HashMap<u64, Vec<usize>>,
}

impl ConditionMemory {
    fn new() -> Self {
        let mut by_hash: HashMap<u64, Vec<usize>> = HashMap::new();
        by_hash.insert(Self::hash_set_key(&[]), vec![0]);
        Self {
            sets: vec![Vec::new()],
            by_hash,
        }
    }

    fn get(&self, id: i32) -> &Vec<(Arc<SemanticExpression>, bool)> {
        &self.sets[id as usize]
    }

    fn intern(&mut self, set: Vec<(Arc<SemanticExpression>, bool)>) -> i32 {
        let hash = Self::hash_set_key(&set);
        if let Some(bucket) = self.by_hash.get(&hash) {
            for index in bucket {
                if Self::same_set(&self.sets[*index], &set) {
                    return *index as i32;
                }
            }
        }
        let id = self.sets.len() as i32;
        self.by_hash.entry(hash).or_default().push(self.sets.len());
        self.sets.push(set);
        id
    }

    fn hash_set_key(set: &[(Arc<SemanticExpression>, bool)]) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        set.len().hash(&mut hasher);
        for (condition, value) in set {
            (Arc::as_ptr(condition) as usize).hash(&mut hasher);
            value.hash(&mut hasher);
        }
        hasher.finish()
    }

    fn same_set(
        left: &[(Arc<SemanticExpression>, bool)],
        right: &[(Arc<SemanticExpression>, bool)],
    ) -> bool {
        left.len() == right.len()
            && left
                .iter()
                .zip(right.iter())
                .all(|((cond_a, value_a), (cond_b, value_b))| {
                    Arc::ptr_eq(cond_a, cond_b) && value_a == value_b
                })
    }

    fn remember(&mut self, id: i32, condition: &Arc<SemanticExpression>, value: bool) -> i32 {
        let mut set: Vec<(Arc<SemanticExpression>, bool)> = self
            .get(id)
            .iter()
            .filter(|(entry, _)| !Arc::ptr_eq(entry, condition))
            .cloned()
            .collect();
        set.push((condition.clone(), value));
        if set.len() > MAXIMUM_REMEMBERED {
            set = set[set.len() - MAXIMUM_REMEMBERED..].to_vec();
        }
        self.intern(set)
    }

    /// 执行 `statement` 之后还成立的那些记忆：改写了条件操作数（局部 / 形参，见
    /// `SemanticVariableWrites`）的忘掉。字段 / 数组元素：任何调用、构造、运行时原语、await、写内存之后都可能变。
    fn after(&mut self, id: i32, statement: &SemanticStatement) -> i32 {
        if self.get(id).is_empty() {
            return id;
        }

        let writes = SemanticVariableWrites::of(statement);
        if writes.anything {
            return self.intern(Vec::new());
        }

        let touches_memory = matches!(
            &statement.kind,
            SemanticStatementKind::Assign { target, .. }
                if matches!(
                    target.kind,
                    SemanticExpressionKind::Field { .. }
                        | SemanticExpressionKind::ArrayElement { .. }
                        | SemanticExpressionKind::Dereference { .. }
                )
        ) || matches!(
            statement.kind,
            SemanticStatementKind::StoreIntrinsic { .. }
                | SemanticStatementKind::MemoryFence { .. }
        ) || SemanticExpressionWalk::all_statement(statement).iter().any(
            |node| {
                matches!(
                    node.kind,
                    SemanticExpressionKind::Call { .. }
                        | SemanticExpressionKind::NewObject { .. }
                        | SemanticExpressionKind::RuntimeIntrinsic { .. }
                        | SemanticExpressionKind::Await { .. }
                ) || matches!(
                    &node.kind,
                    SemanticExpressionKind::Unary { operator, .. }
                        if matches!(
                            operator.as_ref(),
                            "++" | "--" | "post++" | "post--" | "pre_inc" | "post_inc"
                                | "pre_dec" | "post_dec"
                        )
                )
            },
        );
        let kept: Vec<(Arc<SemanticExpression>, bool)> = self
            .get(id)
            .iter()
            .filter(|(condition, _)| {
                !writes.touches(condition)
                    && !(touches_memory
                        && SemanticExpressionWalk::all(Some(condition))
                            .iter()
                            .any(|node| {
                                matches!(
                                    node.kind,
                                    SemanticExpressionKind::Field { .. }
                                        | SemanticExpressionKind::ArrayElement { .. }
                                        | SemanticExpressionKind::Dereference { .. }
                                )
                            }))
            })
            .cloned()
            .collect();
        if kept.len() == self.get(id).len() {
            id
        } else {
            self.intern(kept)
        }
    }

    /// 记忆里有同一个条件（或它的反面）：返回它此刻的真假。
    fn recall(&self, id: i32, condition: &Arc<SemanticExpression>) -> Option<bool> {
        for (remembered, value) in self.get(id).iter() {
            if let Some(same) = FlowEquivalence::polarity(condition, remembered) {
                return Some(if same { *value } else { !value });
            }
        }

        None
    }
}

fn describe_node(node: &FlowNode) -> String {
    match node.kind {
        FlowKind::Statement => format!(
            "{}（{}）",
            node.origin,
            node.statement
                .as_ref()
                .map(|statement| statement_type_name(statement))
                .unwrap_or("")
        ),
        FlowKind::Condition => format!("{}（条件分叉）", node.origin),
        FlowKind::Switch => format!("{}（switch）", node.origin),
        FlowKind::End => "方法末尾直落".to_string(),
        _ => node.origin.clone(),
    }
}

/// 诊断用的语句简述：种类 + 赋值目标 / 调用名。
fn brief_statement(statement: &SemanticStatement) -> String {
    match &statement.kind {
        SemanticStatementKind::Assign { target, value } => format!(
            "Assign({} = {})",
            brief_expression(target),
            brief_expression(value)
        ),
        SemanticStatementKind::Expression { value } => {
            format!("Expression({})", brief_expression(value))
        }
        SemanticStatementKind::Return { value: Some(value) } => {
            format!("Return({})", brief_expression(value))
        }
        _ => statement_type_name(statement).to_string(),
    }
}

fn brief_expression(expression: &SemanticExpression) -> String {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => format!("L{id}"),
        SemanticExpressionKind::Parameter { index, .. } => format!("P{index}"),
        SemanticExpressionKind::Constant { value, .. } => const_display(value),
        SemanticExpressionKind::Call { display_name, .. } => format!("{display_name}(…)"),
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } => format!(
            "({} {} {})",
            brief_expression(left),
            operator,
            brief_expression(right)
        ),
        _ => expression_type_name(expression).to_string(),
    }
}

/// `Convert.ToString(value, InvariantCulture)` 的等价面。
fn const_display(value: &ConstValue) -> String {
    match value {
        ConstValue::Null | ConstValue::Undef => String::new(),
        ConstValue::Bool(boolean) => {
            if *boolean {
                "True".to_string()
            } else {
                "False".to_string()
            }
        }
        ConstValue::Char(character) => character.to_string(),
        ConstValue::I8(v) => v.to_string(),
        ConstValue::I16(v) => v.to_string(),
        ConstValue::I32(v) => v.to_string(),
        ConstValue::I64(v) => v.to_string(),
        ConstValue::U8(v) => v.to_string(),
        ConstValue::U16(v) => v.to_string(),
        ConstValue::U32(v) => v.to_string(),
        ConstValue::U64(v) => v.to_string(),
        ConstValue::F32(v) => format_float_invariant_f64(*v as f64),
        ConstValue::F64(v) => format_float_invariant_f64(*v),
        ConstValue::Str(text) => text.to_string(),
        ConstValue::Type(key) => format!("{key}"),
        ConstValue::Other(text) => text.clone(),
    }
}

fn format_float_invariant_f64(value: f64) -> String {
    if value.is_nan() {
        return "NaN".to_string();
    }
    if value.is_infinite() {
        return if value > 0.0 {
            "∞".to_string()
        } else {
            "-∞".to_string()
        };
    }
    let text = format!("{value}");
    text
}

fn statement_type_name(statement: &SemanticStatement) -> &'static str {
    match &statement.kind {
        SemanticStatementKind::Assign { .. } => "Assign",
        SemanticStatementKind::Expression { .. } => "Expression",
        SemanticStatementKind::Return { .. } => "Return",
        SemanticStatementKind::Throw { .. } => "Throw",
        SemanticStatementKind::StoreIntrinsic { .. } => "StoreIntrinsic",
        SemanticStatementKind::Branch { .. } => "Branch",
        SemanticStatementKind::ConditionalBranch { .. } => "ConditionalBranch",
        SemanticStatementKind::IndirectBranch { .. } => "IndirectBranch",
        SemanticStatementKind::MemoryFence { .. } => "MemoryFence",
    }
}

fn expression_type_name(expression: &SemanticExpression) -> &'static str {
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

fn structured_type_name(statement: &StructuredStatement) -> &'static str {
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

/// 语句 / 表达式的结构相等：忽略证据（`Evidence`），集合按元素比。记录类型自带的 `Equals`
/// 比的是数组引用，resugaring 重建一份内容相同的调用实参就“不等”了；
/// 控制流闸门要问的是“还是不是同一句”，不是“是不是同一个对象”。
///
/// NOTE(port): C# 靠反射枚举公开可读属性并排除 `Evidence` / `EqualityContract` /
/// `Type` / `ParameterTypes` / `PreferredName` / `SsaIdentity` /
/// `DeclaringInstance`；下方按变体逐字段手写同样的排除面（含字段键 / 方法键的
/// 声明类型特判、转换目标特判、`Default` 目标特判、二元运算符号性特判）。
pub struct StructuralEquality;

impl StructuralEquality {
    /// C# `Equal(object?, object?)` 在表达式面上的等价面。
    pub fn equal_expression(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        if std::ptr::eq(left, right) {
            return true;
        }

        // 结点的 Type 一律不比（同一颗值在两处可以定成不一样的型），转换除外：转成什么、截到多宽就是这次运算本身。
        // `x as A` 与 `x as B`、截到 8 位与截到 16 位以前算同一个值，两个只差在这里的出口块会被并成一块。
        if let (
            SemanticExpressionKind::Unary {
                operator: left_op, ..
            },
            SemanticExpressionKind::Unary {
                operator: right_op, ..
            },
        ) = (&left.kind, &right.kind)
            && SemanticConversions::is_conversion(left_op)
            && (left_op != right_op
                || !SemanticConversions::same_target(Some(&left.ty), Some(&right.ty)))
        {
            return false;
        }

        // `default(A)` 与 `default(B)` 同理：内建没有操作数，是哪个类型的零值只写在 Type 上。
        if let (
            SemanticExpressionKind::RuntimeIntrinsic {
                name: left_name, ..
            },
            SemanticExpressionKind::RuntimeIntrinsic {
                name: right_name, ..
            },
        ) = (&left.kind, &right.kind)
            && left_name.as_ref() == "Default"
            && right_name.as_ref() == "Default"
            && !SemanticConversions::same_target(Some(&left.ty), Some(&right.ty))
        {
            return false;
        }

        // 涉及有符号/无符号差异的二元运算（序比较、右移、除模），两侧已知整数符号性相反时绝不等价。
        if let (
            SemanticExpressionKind::Binary {
                operator: left_op,
                left: left_left,
                right: left_right,
            },
            SemanticExpressionKind::Binary {
                operator: right_op,
                left: right_left,
                right: right_right,
            },
        ) = (&left.kind, &right.kind)
            && left_op == right_op
            && matches!(
                left_op.as_ref(),
                "<" | "<=" | ">" | ">=" | ">>" | "/" | "%" | "/u" | "%u"
            )
            && (opposite_signedness(&left_left.ty, &right_left.ty)
                || opposite_signedness(&left_right.ty, &right_right.ty))
        {
            return false;
        }

        equal_kinds(&left.kind, &right.kind, left, right)
    }

    /// C# `Equal` 在语句面上的等价面。
    pub fn equal_statement(left: &SemanticStatement, right: &SemanticStatement) -> bool {
        if std::ptr::eq(left, right) {
            return true;
        }

        match (&left.kind, &right.kind) {
            (
                SemanticStatementKind::Assign {
                    target: a_target,
                    value: a_value,
                },
                SemanticStatementKind::Assign {
                    target: b_target,
                    value: b_value,
                },
            ) => {
                Self::equal_expression(a_target, b_target)
                    && Self::equal_expression(a_value, b_value)
            }
            (
                SemanticStatementKind::Expression { value: a },
                SemanticStatementKind::Expression { value: b },
            ) => Self::equal_expression(a, b),
            (
                SemanticStatementKind::Return { value: a },
                SemanticStatementKind::Return { value: b },
            ) => same_optional(a, b),
            (
                SemanticStatementKind::Throw {
                    value: a,
                    runtime_raised: a_raised,
                    is_rethrow: a_rethrow,
                },
                SemanticStatementKind::Throw {
                    value: b,
                    runtime_raised: b_raised,
                    is_rethrow: b_rethrow,
                },
            ) => a_raised == b_raised && a_rethrow == b_rethrow && Self::equal_expression(a, b),
            (
                SemanticStatementKind::StoreIntrinsic {
                    name: a_name,
                    arguments: a_args,
                    access_width: a_width,
                    value_count: a_count,
                    zero_from: a_zero,
                },
                SemanticStatementKind::StoreIntrinsic {
                    name: b_name,
                    arguments: b_args,
                    access_width: b_width,
                    value_count: b_count,
                    zero_from: b_zero,
                },
            ) => {
                a_name == b_name
                    && a_width == b_width
                    && a_count == b_count
                    && a_zero == b_zero
                    && equal_expression_slices(a_args, b_args)
            }
            (
                SemanticStatementKind::Branch { target_block: a },
                SemanticStatementKind::Branch { target_block: b },
            ) => a == b,
            (
                SemanticStatementKind::ConditionalBranch {
                    condition: a_condition,
                    true_block: a_true,
                    false_block: a_false,
                },
                SemanticStatementKind::ConditionalBranch {
                    condition: b_condition,
                    true_block: b_true,
                    false_block: b_false,
                },
            ) => {
                a_true == b_true
                    && a_false == b_false
                    && Self::equal_expression(a_condition, b_condition)
            }
            (
                SemanticStatementKind::IndirectBranch { target: a },
                SemanticStatementKind::IndirectBranch { target: b },
            ) => Self::equal_expression(a, b),
            (
                SemanticStatementKind::MemoryFence { kind: a },
                SemanticStatementKind::MemoryFence { kind: b },
            ) => a == b,
            _ => false,
        }
    }

    /// C# `Equal` 在结构化语句面上的等价面（证据不比）。
    pub fn equal_structured(left: &StructuredStatement, right: &StructuredStatement) -> bool {
        if std::ptr::eq(left, right) {
            return true;
        }

        match (left, right) {
            (
                StructuredStatement::Semantic { statement: a, .. },
                StructuredStatement::Semantic { statement: b, .. },
            ) => Self::equal_statement(a, b),
            (
                StructuredStatement::Block { statements: a, .. },
                StructuredStatement::Block { statements: b, .. },
            ) => {
                a.len() == b.len()
                    && a.iter()
                        .zip(b.iter())
                        .all(|(x, y)| Self::equal_structured(x, y))
            }
            (
                StructuredStatement::If {
                    condition: a_condition,
                    then: a_then,
                    otherwise: a_else,
                    ..
                },
                StructuredStatement::If {
                    condition: b_condition,
                    then: b_then,
                    otherwise: b_else,
                    ..
                },
            ) => {
                Self::equal_expression(a_condition, b_condition)
                    && Self::equal_structured(a_then, b_then)
                    && match (a_else, b_else) {
                        (None, None) => true,
                        (Some(x), Some(y)) => Self::equal_structured(x, y),
                        _ => false,
                    }
            }
            (
                StructuredStatement::While {
                    condition: a_condition,
                    body: a_body,
                    ..
                },
                StructuredStatement::While {
                    condition: b_condition,
                    body: b_body,
                    ..
                },
            ) => {
                Self::equal_expression(a_condition, b_condition)
                    && Self::equal_structured(a_body, b_body)
            }
            (
                StructuredStatement::DoWhile {
                    body: a_body,
                    condition: a_condition,
                    ..
                },
                StructuredStatement::DoWhile {
                    body: b_body,
                    condition: b_condition,
                    ..
                },
            ) => {
                Self::equal_structured(a_body, b_body)
                    && Self::equal_expression(a_condition, b_condition)
            }
            (
                StructuredStatement::For {
                    initializer: a_init,
                    condition: a_condition,
                    iterator: a_iter,
                    body: a_body,
                    extra_initializers: a_extra_init,
                    extra_iterators: a_extra_iter,
                    ..
                },
                StructuredStatement::For {
                    initializer: b_init,
                    condition: b_condition,
                    iterator: b_iter,
                    body: b_body,
                    extra_initializers: b_extra_init,
                    extra_iterators: b_extra_iter,
                    ..
                },
            ) => {
                Self::equal_statement(a_init, b_init)
                    && Self::equal_expression(a_condition, b_condition)
                    && Self::equal_statement(a_iter, b_iter)
                    && Self::equal_structured(a_body, b_body)
                    && a_extra_init.len() == b_extra_init.len()
                    && a_extra_init
                        .iter()
                        .zip(b_extra_init.iter())
                        .all(|(x, y)| Self::equal_statement(x, y))
                    && a_extra_iter.len() == b_extra_iter.len()
                    && a_extra_iter
                        .iter()
                        .zip(b_extra_iter.iter())
                        .all(|(x, y)| Self::equal_statement(x, y))
            }
            (
                StructuredStatement::ForEach {
                    item: a_item,
                    collection: a_collection,
                    body: a_body,
                    typed_item: a_typed,
                    ..
                },
                StructuredStatement::ForEach {
                    item: b_item,
                    collection: b_collection,
                    body: b_body,
                    typed_item: b_typed,
                    ..
                },
            ) => {
                same_optional(a_item, b_item)
                    && Self::equal_expression(a_collection, b_collection)
                    && Self::equal_structured(a_body, b_body)
                    && a_typed == b_typed
            }
            (
                StructuredStatement::Using {
                    resource: a_resource,
                    initializer: a_init,
                    body: a_body,
                    is_lock: a_lock,
                    ..
                },
                StructuredStatement::Using {
                    resource: b_resource,
                    initializer: b_init,
                    body: b_body,
                    is_lock: b_lock,
                    ..
                },
            ) => {
                Self::equal_expression(a_resource, b_resource)
                    && Self::equal_expression(a_init, b_init)
                    && Self::equal_structured(a_body, b_body)
                    && a_lock == b_lock
            }
            (StructuredStatement::Break { .. }, StructuredStatement::Break { .. })
            | (StructuredStatement::Continue { .. }, StructuredStatement::Continue { .. }) => true,
            (
                StructuredStatement::Label { name: a, .. },
                StructuredStatement::Label { name: b, .. },
            ) => a == b,
            (
                StructuredStatement::Goto {
                    target_label: a, ..
                },
                StructuredStatement::Goto {
                    target_label: b, ..
                },
            ) => a == b,
            (
                StructuredStatement::GotoCase { case_value: a, .. },
                StructuredStatement::GotoCase { case_value: b, .. },
            ) => same_optional(a, b),
            (
                StructuredStatement::SwitchCase {
                    matches: a_matches,
                    body: a_body,
                    includes_default: a_default,
                    ..
                },
                StructuredStatement::SwitchCase {
                    matches: b_matches,
                    body: b_body,
                    includes_default: b_default,
                    ..
                },
            ) => {
                equal_expression_slices(a_matches, b_matches)
                    && Self::equal_structured(a_body, b_body)
                    && a_default == b_default
            }
            (
                StructuredStatement::Switch {
                    selector: a_selector,
                    cases: a_cases,
                    default: a_default,
                    ..
                },
                StructuredStatement::Switch {
                    selector: b_selector,
                    cases: b_cases,
                    default: b_default,
                    ..
                },
            ) => {
                Self::equal_expression(a_selector, b_selector)
                    && a_cases.len() == b_cases.len()
                    && a_cases
                        .iter()
                        .zip(b_cases.iter())
                        .all(|(x, y)| Self::equal_structured(x, y))
                    && Self::equal_structured(a_default, b_default)
            }
            (
                StructuredStatement::Try {
                    body: a_body,
                    handler: a_handler,
                    exception: a_exception,
                    catch_type: a_catch_type,
                    is_finally: a_finally,
                    catches: a_catches,
                    finally: a_finally_block,
                    is_fault: a_fault,
                    ..
                },
                StructuredStatement::Try {
                    body: b_body,
                    handler: b_handler,
                    exception: b_exception,
                    catch_type: b_catch_type,
                    is_finally: b_finally,
                    catches: b_catches,
                    finally: b_finally_block,
                    is_fault: b_fault,
                    ..
                },
            ) => {
                Self::equal_structured(a_body, b_body)
                    && Self::equal_structured(a_handler, b_handler)
                    && same_optional(a_exception, b_exception)
                    && a_catch_type == b_catch_type
                    && a_finally == b_finally
                    && a_catches.len() == b_catches.len()
                    && a_catches.iter().zip(b_catches.iter()).all(|(x, y)| {
                        Self::equal_structured(&x.body, &y.body)
                            && same_optional(&x.exception, &y.exception)
                            && x.catch_type == y.catch_type
                            && same_optional(&x.filter, &y.filter)
                    })
                    && match (a_finally_block, b_finally_block) {
                        (None, None) => true,
                        (Some(x), Some(y)) => Self::equal_structured(x, y),
                        _ => false,
                    }
                    && a_fault == b_fault
            }
            _ => false,
        }
    }
}

fn equal_expression_slices(left: &[SemanticExpression], right: &[SemanticExpression]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right.iter())
            .all(|(a, b)| StructuralEquality::equal_expression(a, b))
}

fn opposite_signedness(left: &TypeConstraint, right: &TypeConstraint) -> bool {
    fn known_sign(ty: &TypeConstraint) -> Option<Signedness> {
        match ty {
            TypeConstraint::Integer { signedness, .. } if *signedness != Signedness::Unknown => {
                Some(*signedness)
            }
            _ => None,
        }
    }

    match (known_sign(left), known_sign(right)) {
        (Some(a), Some(b)) => a != b,
        _ => false,
    }
}

fn same_declaring_type(left: &TypeKey, right: &TypeKey) -> bool {
    // 同一个声明类型：一样，或一边是光定义（不带类型实参，结构化的、写在名字里的都没有）、另一边是它的实例。
    left == right
        || (is_bare_definition(left) || is_bare_definition(right))
            && TypeKey::same_definition(left, right)
}

fn is_bare_definition(ty: &TypeKey) -> bool {
    !ty.is_constructed() && !ty.name.contains('<')
}

fn field_key_equal(left: &FieldKey, right: &FieldKey) -> bool {
    left.name == right.name
        && (left.token.is_none() || right.token.is_none() || left.token == right.token)
        && same_declaring_type(&left.declaring_type, &right.declaring_type)
}

fn method_key_equal(left: &MethodKey, right: &MethodKey) -> bool {
    if left == right {
        return true;
    }
    let mut right_with_left_declaring = right.clone();
    right_with_left_declaring.declaring_type = left.declaring_type.clone();
    left == &right_with_left_declaring
        && same_declaring_type(&left.declaring_type, &right.declaring_type)
}

fn method_key_option_equal(left: &Option<MethodKey>, right: &Option<MethodKey>) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(a), Some(b)) => method_key_equal(a, b),
        _ => false,
    }
}

fn field_key_option_equal(left: &Option<FieldKey>, right: &Option<FieldKey>) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(a), Some(b)) => field_key_equal(a, b),
        _ => false,
    }
}

fn optional_expression_equal(
    left: &Option<Arc<SemanticExpression>>,
    right: &Option<Arc<SemanticExpression>>,
) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(a), Some(b)) => StructuralEquality::equal_expression(a, b),
        _ => false,
    }
}

fn boxed_integer_value(value: &ConstValue) -> Option<i64> {
    match value {
        ConstValue::I8(v) => Some(*v as i64),
        ConstValue::I16(v) => Some(*v as i64),
        ConstValue::I32(v) => Some(*v as i64),
        ConstValue::I64(v) => Some(*v),
        ConstValue::U8(v) => Some(*v as i64),
        ConstValue::U16(v) => Some(*v as i64),
        ConstValue::U32(v) => Some(*v as i64),
        ConstValue::U64(v) => Some(*v as i64),
        _ => None,
    }
}

fn const_equal(left: &ConstValue, right: &ConstValue) -> bool {
    match (left, right) {
        (ConstValue::F32(a), ConstValue::F32(b)) => {
            (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits()
        }
        (ConstValue::F64(a), ConstValue::F64(b)) => {
            (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits()
        }
        _ => {
            // 常数的装箱类型只是立即数从哪种寄存器、哪一趟来的痕迹（宽度记在 Type 上，Type 本来就不比）：
            // 同一个 `a[7]`，下标一处装成 int、一处装成 long，仍是同一个元素。整数按 64 位补码值比。
            match (boxed_integer_value(left), boxed_integer_value(right)) {
                (Some(a), Some(b)) => a == b,
                (Some(_), None) | (None, Some(_)) => false,
                (None, None) => left == right,
            }
        }
    }
}

fn equal_kinds(
    left_kind: &SemanticExpressionKind,
    right_kind: &SemanticExpressionKind,
    left: &SemanticExpression,
    right: &SemanticExpression,
) -> bool {
    match (left_kind, right_kind) {
        (
            SemanticExpressionKind::Constant { value: a, .. },
            SemanticExpressionKind::Constant { value: b, .. },
        ) => const_equal(a, b),
        (
            SemanticExpressionKind::Parameter {
                index: a_index,
                name: a_name,
            },
            SemanticExpressionKind::Parameter {
                index: b_index,
                name: b_name,
            },
        ) => a_index == b_index && a_name == b_name,
        (
            SemanticExpressionKind::Local { id: a, .. },
            SemanticExpressionKind::Local { id: b, .. },
        ) => a == b,
        (
            SemanticExpressionKind::Binary {
                operator: a_op,
                left: a_left,
                right: a_right,
            },
            SemanticExpressionKind::Binary {
                operator: b_op,
                left: b_left,
                right: b_right,
            },
        ) => {
            a_op == b_op
                && StructuralEquality::equal_expression(a_left, b_left)
                && StructuralEquality::equal_expression(a_right, b_right)
        }
        (
            SemanticExpressionKind::Unary {
                operator: a_op,
                operand: a_operand,
            },
            SemanticExpressionKind::Unary {
                operator: b_op,
                operand: b_operand,
            },
        ) => a_op == b_op && StructuralEquality::equal_expression(a_operand, b_operand),
        (
            SemanticExpressionKind::Call {
                method: a_method,
                display_name: a_display,
                receiver: a_receiver,
                arguments: a_args,
                dispatch: a_dispatch,
                structure_return: a_structure_return,
                inlined_accessor: a_accessor,
                inlined_field: a_inlined_field,
                hidden_method_info: a_hidden,
                runtime_method_stack_offset: a_offset,
                generic_arguments_proven: a_proven,
                instance_value_return: a_instance,
                usage_instance: a_usage,
                receiver_read: a_receiver_read,
                limited_argument: a_limited,
                is_fully_shared_callee: a_shared,
                shared_generic_pointer_param_mask: a_mask,
                ..
            },
            SemanticExpressionKind::Call {
                method: b_method,
                display_name: b_display,
                receiver: b_receiver,
                arguments: b_args,
                dispatch: b_dispatch,
                structure_return: b_structure_return,
                inlined_accessor: b_accessor,
                inlined_field: b_inlined_field,
                hidden_method_info: b_hidden,
                runtime_method_stack_offset: b_offset,
                generic_arguments_proven: b_proven,
                instance_value_return: b_instance,
                usage_instance: b_usage,
                receiver_read: b_receiver_read,
                limited_argument: b_limited,
                is_fully_shared_callee: b_shared,
                shared_generic_pointer_param_mask: b_mask,
                ..
            },
        ) => {
            method_key_option_equal(a_method, b_method)
                && a_display == b_display
                && optional_expression_equal(a_receiver, b_receiver)
                && equal_expression_slices(a_args, b_args)
                && a_dispatch == b_dispatch
                && optional_expression_equal(a_structure_return, b_structure_return)
                && a_accessor == b_accessor
                && field_key_option_equal(a_inlined_field, b_inlined_field)
                && optional_expression_equal(a_hidden, b_hidden)
                && a_offset == b_offset
                && a_proven == b_proven
                && a_instance == b_instance
                && method_key_option_equal(a_usage, b_usage)
                && a_receiver_read == b_receiver_read
                && a_limited == b_limited
                && a_shared == b_shared
                && a_mask == b_mask
        }
        (
            SemanticExpressionKind::Field {
                key: a_key,
                receiver: a_receiver,
                is_static: a_static,
            },
            SemanticExpressionKind::Field {
                key: b_key,
                receiver: b_receiver,
                is_static: b_static,
            },
        ) => {
            field_key_equal(a_key, b_key)
                && optional_expression_equal(a_receiver, b_receiver)
                && a_static == b_static
        }
        (
            SemanticExpressionKind::ArrayElement {
                array: a_array,
                index: a_index,
                second: a_second,
                extra_indices: a_extra,
            },
            SemanticExpressionKind::ArrayElement {
                array: b_array,
                index: b_index,
                second: b_second,
                extra_indices: b_extra,
            },
        ) => {
            StructuralEquality::equal_expression(a_array, b_array)
                && StructuralEquality::equal_expression(a_index, b_index)
                && optional_expression_equal(a_second, b_second)
                && equal_expression_slices(a_extra, b_extra)
        }
        (
            SemanticExpressionKind::StackAlloc {
                element_type: a_type,
                count: a_count,
            },
            SemanticExpressionKind::StackAlloc {
                element_type: b_type,
                count: b_count,
            },
        ) => a_type == b_type && StructuralEquality::equal_expression(a_count, b_count),
        (
            SemanticExpressionKind::Dereference { pointer: a },
            SemanticExpressionKind::Dereference { pointer: b },
        ) => StructuralEquality::equal_expression(a, b),
        (
            SemanticExpressionKind::AddressOf { target: a },
            SemanticExpressionKind::AddressOf { target: b },
        ) => StructuralEquality::equal_expression(a, b),
        (
            SemanticExpressionKind::NewObject {
                object_type: a_type,
                arguments: a_args,
                members: a_members,
                collection_items: a_items,
                ..
            },
            SemanticExpressionKind::NewObject {
                object_type: b_type,
                arguments: b_args,
                members: b_members,
                collection_items: b_items,
                ..
            },
        ) => {
            a_type == b_type
                && equal_expression_slices(a_args, b_args)
                && a_members.len() == b_members.len()
                && a_members
                    .iter()
                    .zip(b_members.iter())
                    .all(|(x, y)| field_key_equal(x, y))
                && a_items == b_items
        }
        (
            SemanticExpressionKind::NewArray {
                element_type: a_type,
                length: a_length,
                extra_lengths: a_extra_lengths,
                elements: a_elements,
                raw_byte_elements: a_raw,
            },
            SemanticExpressionKind::NewArray {
                element_type: b_type,
                length: b_length,
                extra_lengths: b_extra_lengths,
                elements: b_elements,
                raw_byte_elements: b_raw,
            },
        ) => {
            a_type == b_type
                && StructuralEquality::equal_expression(a_length, b_length)
                && equal_expression_slices(a_extra_lengths, b_extra_lengths)
                && equal_expression_slices(a_elements, b_elements)
                && a_raw == b_raw
        }
        // lambda 体自己是一棵树，按自带相等比（通常是同一个对象）。
        (SemanticExpressionKind::Lambda { .. }, SemanticExpressionKind::Lambda { .. }) => {
            left == right
        }
        (
            SemanticExpressionKind::Await { expression: a },
            SemanticExpressionKind::Await { expression: b },
        ) => StructuralEquality::equal_expression(a, b),
        (
            SemanticExpressionKind::RuntimeIntrinsic { operation: _,
                name: a_name,
                arguments: a_args,
                access: a_access,
                is_slot_address: a_slot,
                access_width: a_width,
                structure_return: a_structure_return,
                calls_resolved_method: a_calls,
                float_registers: a_float_registers,
                argument_registers: a_argument_registers,
                usage_method: a_usage_method,
                usage_field: a_usage_field,
            },
            SemanticExpressionKind::RuntimeIntrinsic { operation: _,
                name: b_name,
                arguments: b_args,
                access: b_access,
                is_slot_address: b_slot,
                access_width: b_width,
                structure_return: b_structure_return,
                calls_resolved_method: b_calls,
                float_registers: b_float_registers,
                argument_registers: b_argument_registers,
                usage_method: b_usage_method,
                usage_field: b_usage_field,
            },
        ) => {
            a_name == b_name
                && equal_expression_slices(a_args, b_args)
                && a_access == b_access
                && a_slot == b_slot
                && a_width == b_width
                && optional_expression_equal(a_structure_return, b_structure_return)
                && a_calls == b_calls
                && equal_expression_slices(a_float_registers, b_float_registers)
                && a_argument_registers == b_argument_registers
                && method_key_option_equal(a_usage_method, b_usage_method)
                && field_key_option_equal(a_usage_field, b_usage_field)
        }
        (
            SemanticExpressionKind::Unknown {
                reason: a_reason,
                address: a_address,
            },
            SemanticExpressionKind::Unknown {
                reason: b_reason,
                address: b_address,
            },
        ) => a_reason == b_reason && a_address == b_address,
        _ => false,
    }
}
