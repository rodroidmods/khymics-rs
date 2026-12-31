//! Port of `Khymics.Decompiler/Structuring/StructuredDefiniteAssignment.cs` (422 lines):
//! C# 明确赋值（ECMA-334 §9.4）在结构化树上的保守近似：给定的局部里，哪些在某次读的时候 C# 证不出每条路径都写过。
//! `<c>x = Uninitialized()</c>`（φ 的占位，发射成不带初值的声明）不算写。循环按 C# 的规则：循环体的写不带到循环之后
//! （`<c>while (true)</c>` 只认各个 break 处），`<c>try</c>` 体的写不带进 catch。遇到 goto / 标签 / dispatcher 就整份不判（返回空）。
//! 「证不出」只会让调用方多写一个 `<c>= default</c>`，不会改语义。
//! 局部函数按 C# 的规则：声明处不算读；每个调用点上它读到的外层局部（`LocalFunctionPlacement::captures`）算读。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    ByRefDirection, CallDispatch, ConstValue, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk as CoreWalk, SemanticStatement, SemanticStatementKind, TypeConstraint,
};

use super::local_function_placement::LocalFunctionCaptures;
use super::structured_ast::StructuredStatement;
use super::structured_continuation::StructuredContinuation;

/// C# `StructuredDefiniteAssignment`（internal static class）：`Unproven` 两个重载。
pub struct StructuredDefiniteAssignment;

/// C# `Emit.CSharpStatementEmitter.LocalFunctionPrefix`（`local.function:`）。
const LOCAL_FUNCTION_PREFIX: &str = "local.function:";

impl StructuredDefiniteAssignment {
    /// C# `Unproven(Block, IReadOnlySet<int>)`。
    pub fn unproven(body: &StructuredStatement, candidates: &HashSet<i32>) -> HashSet<i32> {
        Self::unproven_supported(body, candidates, None).0
    }

    /// 同上；`supported` 为假表示遇到了不判的结构（返回空不等于都证得）。
    /// `local_functions`：判的是方法体的一段时，传整个体里的局部函数
    /// （C# 默认从 `body` 里收，见 `LocalFunctionPlacement::captures`）。
    /// 返回 `(violations, supported)`，对应 C# 的返回值与 `out bool supported`。
    pub fn unproven_supported(
        body: &StructuredStatement,
        candidates: &HashSet<i32>,
        local_functions: Option<&HashMap<String, LocalFunctionCaptures>>,
    ) -> (HashSet<i32>, bool) {
        let functions = match local_functions {
            Some(functions) => functions.clone(),
            None => super::local_function_placement::LocalFunctionPlacement::captures(body),
        };
        let mut walker = Walker {
            candidates: candidates.clone(),
            local_functions: functions,
            targets: Vec::new(),
            violations: HashSet::new(),
            unsupported: false,
        };
        walker.block(body, Some(HashSet::new()));
        let supported = !walker.unsupported;
        if walker.unsupported {
            (HashSet::new(), supported)
        } else {
            (walker.violations, supported)
        }
    }
}

/// 可达时是已赋值的局部集合；不可达（return / throw / break 之后）为 null。
type State = Option<HashSet<i32>>;

struct Walker {
    candidates: HashSet<i32>,
    local_functions: HashMap<String, LocalFunctionCaptures>,
    /// C# 栈 `(List<Breaks>, List<Continues>, IsLoop)`：栈顶在 Vec 末尾。
    targets: Vec<(Vec<State>, Vec<State>, bool)>,
    violations: HashSet<i32>,
    unsupported: bool,
}

impl Walker {
    fn block(&mut self, block: &StructuredStatement, mut state: State) -> State {
        if let StructuredStatement::Block { statements, .. } = block {
            for statement in statements.iter() {
                state = self.statement(statement, state);
            }
        }
        state
    }

    fn statement(&mut self, statement: &StructuredStatement, state: State) -> State {
        match statement {
            // 发射时不写出来的语句（ABI 占位 `v0 = unknown(调用破坏了 caller-saved 寄存器)`、合成的 noreturn 终结符）：
            // C# 里看不到这次写，不能算赋过值。
            StructuredStatement::Semantic { .. }
                if StructuredContinuation::is_invisible(statement) =>
            {
                state
            }
            StructuredStatement::Semantic {
                statement: semantic,
                ..
            } => self.semantic(semantic, state),
            StructuredStatement::Block { .. } => self.block(statement, state),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                let (when_true, when_false) = self.condition(condition, state);
                let then_state = self.block(then, when_true);
                let otherwise_state = match otherwise {
                    Some(other) => self.block(other, when_false),
                    None => when_false,
                };
                Self::merge(then_state, otherwise_state)
            }
            StructuredStatement::While {
                condition, body, ..
            } => {
                let (when_true, when_false) = self.condition(condition, state);
                let breaks = self.loop_(body, when_true);
                if Self::is_true(condition) {
                    Self::merge_all(breaks)
                } else {
                    let mut states = vec![when_false];
                    states.extend(breaks);
                    Self::merge_all(states)
                }
            }
            StructuredStatement::DoWhile {
                body, condition, ..
            } => {
                let (breaks, end, latches) = self.loop_full(body, Self::copy(&state));
                let mut latch_states = vec![end];
                latch_states.extend(latches);
                let (_, when_false) = self.condition(condition, Self::merge_all(latch_states));
                if Self::is_true(condition) {
                    Self::merge_all(breaks)
                } else {
                    let mut states = vec![when_false];
                    states.extend(breaks);
                    Self::merge_all(states)
                }
            }
            StructuredStatement::For {
                initializer,
                extra_initializers,
                condition,
                iterator,
                extra_iterators,
                body,
                ..
            } => {
                let mut state = self.semantic(initializer, state);
                for extra_init in extra_initializers.iter() {
                    state = self.semantic(extra_init, state);
                }
                let (when_true, when_false) = self.condition(condition, state);
                let (breaks, end, latches) = self.loop_full(body, when_true);
                let mut latch_states = vec![end];
                latch_states.extend(latches);
                let mut iter_state = self.semantic(iterator, Self::merge_all(latch_states));
                for extra_iter in extra_iterators.iter() {
                    iter_state = self.semantic(extra_iter, iter_state);
                }
                if Self::is_true(condition) {
                    Self::merge_all(breaks)
                } else {
                    let mut states = vec![when_false];
                    states.extend(breaks);
                    Self::merge_all(states)
                }
            }
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                ..
            } => {
                let state = self.evaluate(collection, state);
                let mut inside = Self::copy(&state);
                if let Some(item) = item
                    && let SemanticExpressionKind::Local { id, .. } = &item.kind
                {
                    if let Some(inside) = inside.as_mut() {
                        inside.insert(*id);
                    }
                }
                self.loop_(body, inside);
                state
            }
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                ..
            } => {
                let state = self.evaluate(initializer, state);
                let mut inside = Self::copy(&state);
                if let SemanticExpressionKind::Local { id, .. } = &resource.kind
                    && let Some(inside) = inside.as_mut()
                {
                    inside.insert(*id);
                }
                self.block(body, inside)
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                let state = self.evaluate(selector, state);
                self.targets.push((Vec::new(), Vec::new(), false));
                let mut ends: Vec<State> = Vec::new();
                for item in cases.iter() {
                    if let StructuredStatement::SwitchCase { body, .. } = item {
                        ends.push(self.block(body, Self::copy(&state)));
                    }
                }
                ends.push(self.block(default, Self::copy(&state)));
                let (breaks, _, _) = self.targets.pop().expect("刚压入的 switch 目标");
                ends.extend(breaks);
                Self::merge_all(ends)
            }
            StructuredStatement::Try { body, .. } => {
                let body_state = self.block(body, Self::copy(&state));
                let mut exits: Vec<State> = vec![body_state];
                for clause in statement.try_all_catches().iter() {
                    let mut entry = Self::copy(&state);
                    if let Some(caught) = &clause.exception
                        && let SemanticExpressionKind::Local { id, .. } = &caught.kind
                        && let Some(entry) = entry.as_mut()
                    {
                        entry.insert(*id);
                    }
                    if let Some(filter) = &clause.filter {
                        entry = self.evaluate(filter, entry);
                    }
                    exits.push(self.block(&clause.body, entry));
                }
                let after_try_catch = Self::merge_all(exits);
                if let Some(finally_block) = statement.try_effective_finally() {
                    let fin = self.block(&finally_block, Self::copy(&state));
                    if fin.is_none() || after_try_catch.is_none() {
                        return None;
                    }
                    let mut combined = Self::copy(&after_try_catch).expect("非空");
                    combined.extend(fin.expect("非空"));
                    return Some(combined);
                }
                after_try_catch
            }
            StructuredStatement::GotoCase { .. } => {
                self.unsupported = true;
                None
            }
            StructuredStatement::Break { .. } => {
                if self.targets.is_empty() {
                    self.unsupported = true;
                } else {
                    let copied = Self::copy(&state);
                    self.targets.last_mut().expect("非空栈").0.push(copied);
                }
                None
            }
            StructuredStatement::Continue { .. } => {
                if let Some(target) = self.targets.iter_mut().rev().find(|target| target.2) {
                    let copied = Self::copy(&state);
                    target.1.push(copied);
                } else {
                    self.unsupported = true;
                }
                None
            }
            StructuredStatement::Goto { .. } | StructuredStatement::Label { .. } => {
                self.unsupported = true;
                state
            }
            _ => state,
        }
    }

    /// C# `Loop(body, entry, out end, out continues) -> breaks`。
    fn loop_full(
        &mut self,
        body: &StructuredStatement,
        entry: State,
    ) -> (Vec<State>, State, Vec<State>) {
        self.targets.push((Vec::new(), Vec::new(), true));
        let end = self.block(body, entry);
        let (breaks, continues, _) = self.targets.pop().expect("刚压入的循环目标");
        (breaks, end, continues)
    }

    fn loop_(&mut self, body: &StructuredStatement, entry: State) -> Vec<State> {
        self.loop_full(body, entry).0
    }

    fn semantic(&mut self, statement: &SemanticStatement, mut state: State) -> State {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                    let target_id = *id;
                    state = self.evaluate(value, state);
                    let uninitialized = matches!(
                        &value.kind,
                        SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                            if name.as_ref() == "Uninitialized"
                    );
                    if !uninitialized && let Some(state) = state.as_mut() {
                        state.insert(target_id);
                    }
                    return state;
                }
                for root in CoreWalk::roots(statement) {
                    state = self.evaluate(&root, state);
                }
                state
            }
            SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. } => {
                for root in CoreWalk::roots(statement) {
                    state = self.evaluate(&root, state);
                }
                None
            }
            SemanticStatementKind::Branch { .. }
            | SemanticStatementKind::ConditionalBranch { .. }
            | SemanticStatementKind::IndirectBranch { .. } => {
                self.unsupported = true;
                state
            }
            _ => {
                for root in CoreWalk::roots(statement) {
                    state = self.evaluate(&root, state);
                }
                state
            }
        }
    }

    /// 按 C# 的求值次序走一个表达式，返回走完后的已赋值集（ECMA-334 §9.4.4）：`out` 实参在调用返回后算赋值、
    /// 实参位上不算读；`?:`（`cselect` / `ssa.select`）两臂各走各的再取交；lambda 体里的读按创建点的
    /// 已赋值集判、里面的写不带出来；`&&` / `||` / `!` 按为真 / 为假两套集合（见 `condition`）。
    fn evaluate(&mut self, expression: &SemanticExpression, mut state: State) -> State {
        match &expression.kind {
            SemanticExpressionKind::Local { .. } => {
                self.read(expression, &state);
                state
            }
            SemanticExpressionKind::Lambda { .. } => {
                self.read(expression, &state);
                state
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.starts_with(LOCAL_FUNCTION_PREFIX) =>
            {
                state
            }
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                parameter_types,
                structure_return,
                dispatch,
                display_name,
                ..
            } => {
                if let Some(receiver) = receiver {
                    state = self.evaluate(receiver, state);
                }
                let mut assigned: Vec<i32> = Vec::new();
                for index in 0..arguments.len() {
                    if let SemanticExpressionKind::Local { id, .. } = &arguments[index].kind
                        && Self::is_out(parameter_types, index)
                    {
                        assigned.push(*id);
                        continue;
                    }
                    state = self.evaluate(&arguments[index], state);
                }
                if let Some(structure) = structure_return {
                    state = self.evaluate(structure, state);
                }
                if *dispatch == CallDispatch::LocalFunction
                    && let Some(state_set) = state.as_ref()
                    && let Some(captures) = self.local_functions.get(display_name.as_ref())
                {
                    for id in captures.reads.keys() {
                        if self.candidates.contains(id) && !state_set.contains(id) {
                            self.violations.insert(*id);
                        }
                    }
                }
                if let Some(state) = state.as_mut() {
                    state.extend(assigned);
                }
                state
            }
            SemanticExpressionKind::Binary { operator, .. }
                if operator.as_ref() == "&&" || operator.as_ref() == "||" =>
            {
                let (when_true, when_false) = self.condition(expression, state);
                Self::merge(when_true, when_false)
            }
            SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "!" => {
                let (when_true, when_false) = self.condition(expression, state);
                Self::merge(when_true, when_false)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if (name.as_ref() == "cselect" || name.as_ref() == "ssa.select")
                && arguments.len() == 3 =>
            {
                let (when_true, when_false) = self.condition(&arguments[0], state);
                let left = self.evaluate(&arguments[1], when_true);
                let right = self.evaluate(&arguments[2], when_false);
                Self::merge(left, right)
            }
            _ => {
                for child in CoreWalk::children(expression) {
                    state = self.evaluate(&child, state);
                }
                state
            }
        }
    }

    /// 条件求值后「为真时 / 为假时」的已赋值集；不可达的那一侧（常量条件）为 null。
    fn condition(&mut self, condition: &SemanticExpression, state: State) -> (State, State) {
        match &condition.kind {
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => {
                let (when_true, when_false) = self.condition(operand, state);
                (when_false, when_true)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "&&" => {
                let (left_true, left_false) = self.condition(left, state);
                let (right_true, right_false) = self.condition(right, Self::copy(&left_true));
                (right_true, Self::merge(left_false, right_false))
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "||" => {
                let (left_true, left_false) = self.condition(left, state);
                let (right_true, right_false) = self.condition(right, Self::copy(&left_false));
                (Self::merge(left_true, right_true), right_false)
            }
            SemanticExpressionKind::Constant { value, .. } if *value == ConstValue::Bool(true) => {
                (state, None)
            }
            SemanticExpressionKind::Constant { value, .. } if *value == ConstValue::Bool(false) => {
                (None, state)
            }
            _ => {
                let after = self.evaluate(condition, state);
                let copy = Self::copy(&after);
                (after, copy)
            }
        }
    }

    fn is_out(parameter_types: &[TypeConstraint], index: usize) -> bool {
        !parameter_types.is_empty()
            && index < parameter_types.len()
            && matches!(
                &parameter_types[index],
                TypeConstraint::ManagedByRef {
                    direction: ByRefDirection::Out,
                    ..
                }
            )
    }

    fn read(&mut self, expression: &SemanticExpression, state: &State) {
        let Some(state) = state else {
            return;
        };
        let root: Arc<SemanticExpression> = Arc::new(expression.clone());
        for item in CoreWalk::all(Some(&root)) {
            if let SemanticExpressionKind::Local { id, .. } = &item.kind
                && self.candidates.contains(id)
                && !state.contains(id)
            {
                self.violations.insert(*id);
            }
        }
    }

    fn is_true(condition: &SemanticExpression) -> bool {
        matches!(
            &condition.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::Bool(true),
                ..
            }
        )
    }

    fn copy(state: &State) -> State {
        state.clone()
    }

    fn merge(left: State, right: State) -> State {
        match (left, right) {
            (None, right) => right,
            (left, None) => left,
            (Some(left), Some(right)) => {
                let result: HashSet<i32> = left.intersection(&right).copied().collect();
                Some(result)
            }
        }
    }

    fn merge_all(states: Vec<State>) -> State {
        let mut merged: State = None;
        for next in states {
            merged = match merged {
                None => Self::copy(&next),
                Some(_) => {
                    let current = merged.take().expect("刚匹配");
                    Self::merge(Some(current), next)
                }
            };
        }
        merged
    }
}
