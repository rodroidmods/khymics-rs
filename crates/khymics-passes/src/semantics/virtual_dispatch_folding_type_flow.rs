//! Port of `Khymics.Decompiler/Semantics/VirtualDispatchFolding.TypeFlow.cs`
//! (partial sibling of `virtual_dispatch_folding.rs`, 933 lines).
//!
//! 类型流：在 CFG 上传播 `as` / castclass / IsInst 测试收窄出的接收者类型，
//! 把窄化后的类型写回局部读点。
//!
//! C# 用静态 `ConditionalWeakTable<SemanticExpression.RuntimeIntrinsic,
//! NarrowedReceiver>`（TypeFlow.cs 76–81）按结点对象身份记收窄接收者类型，
//! 供主文件 `NarrowedReceiverOf` 读。Rust 等价物是 `NarrowedReceiverTable`：
//! 键为 intrinsic 的 `Arc` 指针（`Arc::as_ptr` 转 `usize`），值携带原 `Arc`
//! 本身（钉住分配、防止指针被回收复用造成 ABA 误命中，查找时再以 `Arc::ptr_eq`
//! 复核）与收窄 `TypeKey`；`retype` 命中 `call.indirect` 收窄分支时写入，
//! `apply_type_flow_with_narrowed` 把表随改写后的方法一并交出。
//! 近似（与 C# 对象身份的差异）：
//! - C# 弱表随结点被回收自动淘汰；此处表随单次 `VirtualDispatchFolding` 运行
//!   存活（`fold_direct_virtual_calls` 每次跑类型流后整体替换），不跨运行残留。
//! - 生活在 `Arc<[SemanticExpression]>` 切片元素里的 intrinsic 结点没有稳定的
//!   `Arc` 身份：`SemanticExpressionRewrite::rewrite_arguments` 为每个元素新建
//!   临时 `Arc::new(element.clone())` 再调 `retype`，记下的指针指向临时分配，
//!   与最终方法里切片元素的地址无关——这类嵌套 `call.indirect` 的收窄记不下来
//!   （语句根部、以及 `Arc<SemanticExpression>` 子字段（Unary/Binary/Call
//!   receiver 等）下的结点保留真实 `Arc` 身份，可命中）。
//! `TryTypeTest` / `TryHierarchyBranch` / `TryHierarchyTest` /
//! `TryAsTypeOperand` / `ClassLiteral` / `SameReceiver` / `ReceiverObject` /
//! `ReceiverKey` / `IsZero` 在 C# 主文件（VirtualDispatchFolding.cs:1951–2120、
//! 2709–2763、5131–5163、8079）定义，此处按原文在此自包含落地。

use std::collections::{HashMap, HashSet};
use rustc_hash::FxHashMap;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionRewrite, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::access_path_folding::AccessPathFolding;
use super::allocation_ctor_folding::{try_parse_type_usage_name, type_key_from_full_name};
use super::il2cpp_class_facts::Il2CppClassFacts;
use super::semantic_constants::SemanticConstants;
use super::semantic_resolvers::IInstanceFieldLookup;
use super::virtual_dispatch_folding::VirtualDispatchFolding;

type Definitions = IndexMap<i32, Arc<SemanticExpression>>;
type ExprRef = Arc<SemanticExpression>;

/// C# `s_narrowedReceivers`（TypeFlow.cs 78）的 Rust 等价表：键 =
/// intrinsic 的 `Arc` 指针（`Arc::as_ptr` 转 `usize`）；值 = (原 `Arc`,
/// 收窄 `TypeKey`)，`Arc` 仅用于钉住该分配直到表被丢弃（防指针回收复用
/// 的 ABA 误命中），查找侧必须以 `Arc::ptr_eq` 复核键。见文件头近似说明。
pub(crate) type NarrowedReceiverTable = FxHashMap<usize, (ExprRef, TypeKey)>;

const MAX_ROUNDS: i32 = 64;

/// C# `FlowVar`（69）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FlowVar {
    pub is_parameter: bool,
    pub id: i32,
}

/// C# `FlowFact`（92–99）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlowFact {
    pub ty: Option<TypeKey>,
    pub is_null: bool,
    pub tested: bool,
    pub also: Option<TypeKey>,
}

impl FlowFact {
    pub fn null() -> Self {
        Self {
            ty: None,
            is_null: true,
            tested: false,
            also: None,
        }
    }

    pub fn unknown() -> Self {
        Self {
            ty: None,
            is_null: false,
            tested: false,
            also: None,
        }
    }

    pub fn of(ty: TypeKey, tested: bool) -> Self {
        Self {
            ty: Some(ty),
            is_null: false,
            tested,
            also: None,
        }
    }
}

/// C# `FlowAlias`（102）：`t = x as T` 时 t 与 x 的别名。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlowAlias {
    pub source: FlowVar,
    pub ty: TypeKey,
}

/// C# `FlowState`（104–142）。
#[derive(Clone, Debug, Default)]
pub struct FlowState {
    pub facts: IndexMap<FlowVar, FlowFact>,
    pub aliases: IndexMap<FlowVar, FlowAlias>,
}

impl FlowState {
    pub fn same_as(&self, other: &FlowState) -> bool {
        self.facts.len() == other.facts.len()
            && self.aliases.len() == other.aliases.len()
            && self
                .facts
                .iter()
                .all(|(key, fact)| other.facts.get(key).is_some_and(|f| f == fact))
            && self
                .aliases
                .iter()
                .all(|(key, alias)| other.aliases.get(key).is_some_and(|a| a == alias))
    }

    pub fn kill(&mut self, variable: FlowVar) {
        self.facts.shift_remove(&variable);
        self.aliases.shift_remove(&variable);
        let doomed: Vec<FlowVar> = self
            .aliases
            .iter()
            .filter(|(_, alias)| alias.source == variable)
            .map(|(key, _)| *key)
            .collect();
        for key in doomed {
            self.aliases.shift_remove(&key);
        }
    }
}

impl VirtualDispatchFolding {
    /// C# `ApplyTypeFlow`（35–67）：无块或解不出时原样返回。
    /// 收窄接收者表随返回值丢弃（见 `apply_type_flow_with_narrowed`）。
    pub fn apply_type_flow(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
        hierarchy: Option<(i64, i64)>,
    ) -> SemanticMethod {
        Self::apply_type_flow_with_narrowed(method, lookup, hierarchy).0
    }

    /// `ApplyTypeFlow` 加带出收窄接收者身份表（C# 的静态
    /// `s_narrowedReceivers`，见文件头）：表键为改写后方法里存活的
    /// intrinsic `Arc` 指针，供主文件 `FoldDirectVirtualCalls` 接线读取；
    /// 无块 / 无类型测试 / 不收敛时原样返回方法并给出空表。
    pub fn apply_type_flow_with_narrowed(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
        hierarchy: Option<(i64, i64)>,
    ) -> (SemanticMethod, NarrowedReceiverTable) {
        if method.blocks.is_empty() {
            return (method, FxHashMap::default());
        }
        let mut flow = TypeFlow::new(&method, lookup, hierarchy);
        if !flow.has_type_tests() {
            return (method, FxHashMap::default());
        }
        if !flow.solve() {
            return (method, FxHashMap::default());
        }
        let rewritten = flow.rewrite(method.clone());
        let table = std::mem::take(&mut *flow.narrowed_receivers.borrow_mut());
        (rewritten, table)
    }
}

struct TypeFlow<'a> {
    blocks: HashMap<i32, SemanticBlock>,
    orphans: Vec<i32>,
    entry: HashMap<i32, FlowState>,
    definitions: Definitions,
    context: TypeKey,
    pinned: HashSet<i32>,
    relevant: Option<HashSet<FlowVar>>,
    assigned_parameters: Option<HashSet<i32>>,
    narrowed: std::cell::Cell<i32>,
    narrowed_receivers: std::cell::RefCell<NarrowedReceiverTable>,
    lookup: Option<&'a dyn IInstanceFieldLookup>,
    hierarchy: Option<(i64, i64)>,
    method: &'a SemanticMethod,
}

impl<'a> TypeFlow<'a> {
    fn new(
        method: &'a SemanticMethod,
        lookup: Option<&'a dyn IInstanceFieldLookup>,
        hierarchy: Option<(i64, i64)>,
    ) -> Self {
        Self {
            blocks: method.blocks.iter().map(|b| (b.id, b.clone())).collect(),
            orphans: Self::orphans(method),
            entry: HashMap::new(),
            definitions: VirtualDispatchFolding::single_assignments(method),
            context: method.method.declaring_type.clone(),
            pinned: Self::pinned_locals(method),
            relevant: None,
            assigned_parameters: None,
            narrowed: std::cell::Cell::new(0),
            narrowed_receivers: std::cell::RefCell::new(FxHashMap::default()),
            lookup,
            hierarchy,
            method,
        }
    }

    fn has_type_tests(&mut self) -> bool {
        !self.relevant().is_empty()
    }

    fn relevant(&mut self) -> &HashSet<FlowVar> {
        if self.relevant.is_none() {
            let relevant = self.relevant_variables();
            self.relevant = Some(relevant);
        }
        self.relevant.as_ref().unwrap()
    }

    fn relevant_variables(&self) -> HashSet<FlowVar> {
        let mut seeds: HashSet<FlowVar> = HashSet::new();
        let mut copies: HashMap<FlowVar, Vec<FlowVar>> = HashMap::new();
        let link = |copies: &mut HashMap<FlowVar, Vec<FlowVar>>, left: FlowVar, right: FlowVar| {
            if left == right {
                return;
            }
            copies.entry(left).or_default().push(right);
            copies.entry(right).or_default().push(left);
        };
        for statement in self.method.blocks.iter().flat_map(|b| b.statements.iter()) {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let Some(assigned) = var_of(target)
            {
                match &value.kind {
                    SemanticExpressionKind::Unary { operator, .. }
                        if matches!(operator.as_ref(), "as" | "cast") =>
                    {
                        if let Some((source, _)) = try_as_type_operand(value) {
                            seeds.insert(assigned);
                            if let Some(operand) = var_of(&source) {
                                seeds.insert(operand);
                            }
                        }
                    }
                    SemanticExpressionKind::Local { .. }
                    | SemanticExpressionKind::Parameter { .. } => {
                        if let Some(copied) = var_of(value) {
                            link(&mut copies, assigned, copied);
                        }
                    }
                    SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } if name.as_ref() == "ssa.select" && arguments.len() == 3 => {
                        if self.hierarchy.is_some()
                            && is_zero(&arguments[2])
                            && try_hierarchy_test(
                                &arguments[0],
                                &self.definitions,
                                self.hierarchy.unwrap(),
                            )
                            .is_some()
                        {
                            seeds.insert(assigned);
                        }
                        if let Some(true_arm) = var_of(&arguments[1]) {
                            link(&mut copies, assigned, true_arm);
                        }
                        if let Some(false_arm) = var_of(&arguments[2]) {
                            link(&mut copies, assigned, false_arm);
                        }
                    }
                    _ => {}
                }
            } else if let SemanticStatementKind::ConditionalBranch { condition, .. } =
                &statement.kind
                && let Some(tested_var) = self
                    .type_test_condition(condition)
                    .and_then(|(operand, _, _)| var_of(&operand))
            {
                seeds.insert(tested_var);
            }
        }
        let mut relevant: HashSet<FlowVar> = HashSet::new();
        let mut pending: Vec<FlowVar> = seeds.into_iter().collect();
        while let Some(variable) = pending.pop() {
            if relevant.insert(variable)
                && let Some(linked) = copies.get(&variable)
            {
                pending.extend(linked.iter().copied());
            }
        }
        relevant
    }

    /// 条件是不是类型测试；是则 (operand, type, successWhenTrue)。
    fn type_test_condition(
        &self,
        condition: &SemanticExpression,
    ) -> Option<(SemanticExpression, TypeKey, bool)> {
        if let Some(result) = try_type_test(condition) {
            return Some(result);
        }
        if let Some(layout) = self.hierarchy
            && let Some(result) = try_hierarchy_branch(condition, &self.definitions, layout)
        {
            return Some(result);
        }
        self.try_exact_type_branch(condition)
    }

    fn solve(&mut self) -> bool {
        let entry_block = self.method.entry_block_id;
        self.entry.insert(entry_block, self.entry_state());
        let mut work: std::collections::VecDeque<i32> = std::collections::VecDeque::new();
        let mut queued: HashSet<i32> = HashSet::new();
        work.push_back(entry_block);
        queued.insert(entry_block);
        let mut visits = 0i32;
        let limit = MAX_ROUNDS * (self.blocks.len() as i32).max(1);
        while let Some(id) = work.pop_front() {
            visits += 1;
            if visits > limit {
                return false;
            }
            queued.remove(&id);
            let Some(block) = self.blocks.get(&id).cloned() else {
                continue;
            };
            let Some(entry_state) = self.entry.get(&id).cloned() else {
                continue;
            };
            let mut state = entry_state.clone();
            let has_handlers = !block.exception_successors.is_empty();
            let mut exceptional = if has_handlers {
                Some(entry_state.clone())
            } else {
                None
            };
            for statement in block.statements.iter() {
                self.transfer(statement, &mut state);
                if let Some(exceptional_state) = exceptional.as_mut() {
                    self.join_into(exceptional_state, &state.clone());
                }
            }
            for (target, edge) in self.successors(&block, &state) {
                if self.merge(target, edge) && queued.insert(target) {
                    work.push_back(target);
                }
            }
            if let Some(exceptional_state) = exceptional {
                for handler in block.exception_successors.iter() {
                    if self.merge(*handler, exceptional_state.clone()) && queued.insert(*handler) {
                        work.push_back(*handler);
                    }
                }
            }
        }
        true
    }

    fn entry_state(&self) -> FlowState {
        let mut state = FlowState::default();
        for variable in self.relevant_variables().iter().filter(|v| v.is_parameter) {
            let fact = self
                .method
                .parameters
                .iter()
                .find(|parameter| {
                    matches!(&parameter.kind, SemanticExpressionKind::Parameter { index, .. } if *index == variable.id)
                })
                .and_then(|declared| self.reference_fact(&declared.ty))
                .unwrap_or_else(FlowFact::unknown);
            state.facts.insert(*variable, fact);
        }
        state
    }

    fn rewrite(&mut self, method: SemanticMethod) -> SemanticMethod {
        let mut blocks: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let Some(entry) = self.entry.get(&block.id).cloned() else {
                continue;
            };
            let mut state = entry;
            let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            let mut changed = false;
            for statement in block.statements.iter() {
                let rewritten = self.rewrite_uses(statement, &state);
                self.transfer(statement, &mut state);
                changed |= rewritten != *statement;
                statements.push(rewritten);
            }
            if changed {
                blocks.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(statements),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }
        if blocks.is_empty() {
            method
        } else {
            let all: Vec<SemanticBlock> = method
                .blocks
                .iter()
                .map(|block| {
                    blocks
                        .get(&block.id)
                        .cloned()
                        .unwrap_or_else(|| block.clone())
                })
                .collect();
            AccessPathFolding::with_blocks(&method, all)
        }
    }

    fn merge(&mut self, target: i32, incoming: FlowState) -> bool {
        match self.entry.get(&target).cloned() {
            None => {
                self.entry.insert(target, incoming);
                true
            }
            Some(existing) => {
                let joined = self.join(&existing, &incoming);
                if joined.same_as(&existing) {
                    false
                } else {
                    self.entry.insert(target, joined);
                    true
                }
            }
        }
    }

    fn join(&self, left: &FlowState, right: &FlowState) -> FlowState {
        let mut result = FlowState::default();
        for (variable, fact) in &left.facts {
            let joined = match right.facts.get(variable) {
                Some(other) => self
                    .join_facts(fact, other)
                    .unwrap_or_else(FlowFact::unknown),
                None => fact.clone(),
            };
            result.facts.insert(*variable, joined);
        }
        for (variable, fact) in &right.facts {
            result
                .facts
                .entry(*variable)
                .or_insert_with(|| fact.clone());
        }
        for (variable, alias) in &left.aliases {
            let keep = match right.aliases.get(variable) {
                Some(other) => other == alias,
                None => !right.facts.contains_key(variable),
            };
            if keep {
                result.aliases.insert(*variable, alias.clone());
            }
        }
        for (variable, alias) in &right.aliases {
            if !left.facts.contains_key(variable) {
                result
                    .aliases
                    .entry(*variable)
                    .or_insert_with(|| alias.clone());
            }
        }
        result
    }

    fn join_into(&self, accumulated: &mut FlowState, current: &FlowState) {
        let joined = self.join(accumulated, current);
        accumulated.facts = joined.facts;
        accumulated.aliases = joined.aliases;
    }

    fn join_facts(&self, left: &FlowFact, right: &FlowFact) -> Option<FlowFact> {
        if left.is_null {
            return Some(right.clone());
        }
        if right.is_null {
            return Some(left.clone());
        }
        let also = match (&left.also, &right.also) {
            (Some(a), Some(b)) if a == b => Some(a.clone()),
            _ => None,
        };
        self.join_primary(left, right).map(|mut joined| {
            joined.also = also;
            joined
        })
    }

    fn join_primary(&self, left: &FlowFact, right: &FlowFact) -> Option<FlowFact> {
        let (Some(a), Some(b)) = (&left.ty, &right.ty) else {
            return Some(FlowFact::unknown());
        };
        let tested = left.tested && right.tested;
        if a == b || self.lookup_is_assignable(a, b) {
            return Some(FlowFact::of(b.clone(), tested));
        }
        if self.lookup_is_assignable(b, a) {
            return Some(FlowFact::of(a.clone(), tested));
        }
        self.lookup
            .and_then(|lookup| {
                lookup.common_supertype(&[a.clone(), b.clone()], Some(&self.context))
            })
            .map(|common| FlowFact::of(common, tested))
    }

    fn lookup_is_assignable(&self, from: &TypeKey, target: &TypeKey) -> bool {
        self.lookup
            .and_then(|lookup| lookup.is_assignable_to(from, target, Some(&self.context)))
            == Some(true)
    }

    fn narrow(&self, current: Option<&FlowFact>, tested: &TypeKey) -> FlowFact {
        let Some(current) = current.filter(|f| !f.is_null && f.ty.is_some()) else {
            return FlowFact::of(tested.clone(), true);
        };
        let known = current.ty.clone().unwrap();
        if self.prefer(tested, &known) {
            return FlowFact::of(tested.clone(), true);
        }
        if self.lookup_is_assignable(&known, tested) || TypeKey::same_definition(&known, tested) {
            current.clone()
        } else {
            let mut widened = current.clone();
            widened.also = Some(tested.clone());
            widened
        }
    }

    fn prefer(&self, candidate: &TypeKey, current: &TypeKey) -> bool {
        if TypeKey::same_definition(candidate, current)
            && candidate.generic_arguments.len() <= current.generic_arguments.len()
        {
            return false;
        }
        if is_weak_key(current) {
            return true;
        }
        let down = self
            .lookup
            .and_then(|lookup| lookup.is_assignable_to(candidate, current, Some(&self.context)));
        if down == Some(true) {
            return true;
        }
        let reverse = self
            .lookup
            .and_then(|lookup| lookup.is_assignable_to(current, candidate, Some(&self.context)));
        down.is_none() && reverse.is_none()
    }

    fn tracked(&self, variable: FlowVar) -> bool {
        // NOTE(port): C# 读缓存的 Relevant；此处现算（solve/rewrite 前已缓存）。
        let relevant = self
            .relevant
            .as_ref()
            .is_some_and(|r| r.contains(&variable));
        (variable.is_parameter || !self.pinned.contains(&variable.id)) && relevant
    }

    fn transfer(&mut self, statement: &SemanticStatement, state: &mut FlowState) {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return;
        };
        let Some(assigned) = var_of(target) else {
            return;
        };
        if !self.tracked(assigned) {
            return;
        }
        let fact = self.fact_of(value, state);
        let alias = match &value.kind {
            SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "as" => {
                try_as_type_operand(value).and_then(|(source, as_type)| {
                    let source_var = var_of(&source)?;
                    (source_var != assigned && self.tracked(source_var)).then(|| FlowAlias {
                        source: source_var,
                        ty: as_type,
                    })
                })
            }
            _ => None,
        };
        let cast_operand = match &value.kind {
            SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "cast" => {
                try_as_type_operand(value).and_then(|(source, cast_type)| {
                    var_of(&source).map(|cast_var| (cast_var, cast_type))
                })
            }
            _ => None,
        };
        state.kill(assigned);
        state
            .facts
            .insert(assigned, fact.unwrap_or_else(FlowFact::unknown));
        if let Some(kept) = alias {
            state.aliases.insert(assigned, kept);
        }
        if let Some((operand, ty)) = cast_operand
            && operand != assigned
            && self.tracked(operand)
        {
            let before = state.facts.get(&operand).cloned();
            let narrowed = self.narrow(before.as_ref(), &ty);
            state.facts.insert(operand, narrowed);
        }
    }

    fn successors(&self, block: &SemanticBlock, state: &FlowState) -> Vec<(i32, FlowState)> {
        let mut result = Vec::new();
        let Some(last) = block.statements.last() else {
            return result;
        };
        match &last.kind {
            SemanticStatementKind::Branch { target_block } => {
                result.push((*target_block, state.clone()));
            }
            SemanticStatementKind::IndirectBranch { .. } => {
                for orphan in &self.orphans {
                    result.push((*orphan, state.clone()));
                }
            }
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => {
                if true_block == false_block {
                    result.push((*true_block, state.clone()));
                    return result;
                }
                let mut on_true = state.clone();
                let mut on_false = state.clone();
                for (variable, ty, when_true) in self.tests(condition, state) {
                    let side = if when_true {
                        &mut on_true
                    } else {
                        &mut on_false
                    };
                    let before = side.facts.get(&variable).cloned();
                    let narrowed = self.narrow(before.as_ref(), &ty);
                    side.facts.insert(variable, narrowed);
                }
                result.push((*true_block, on_true));
                result.push((*false_block, on_false));
            }
            _ => {}
        }
        result
    }

    fn tests(
        &self,
        condition: &SemanticExpression,
        state: &FlowState,
    ) -> Vec<(FlowVar, TypeKey, bool)> {
        if let Some((operand, ty, success)) = self.type_test_condition(condition) {
            return match var_of(&operand) {
                Some(variable) if self.tracked(variable) => vec![(variable, ty, success)],
                _ => Vec::new(),
            };
        }
        // `t = x as T; if (t != null)`：x 收窄为 T。
        let (inverted, current) = peel_negations(condition);
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
            && matches!(operator.as_ref(), "==" | "!=")
            && (is_zero(left) || is_zero(right))
        {
            let checked_expr = if is_zero(left) { right } else { left };
            if let Some(checked_var) = var_of(checked_expr)
                && let Some(alias) = state.aliases.get(&checked_var).cloned()
            {
                let non_null_when_true = (operator.as_ref() == "!=") != inverted;
                return vec![(alias.source, alias.ty, non_null_when_true)];
            }
        }
        Vec::new()
    }

    fn try_exact_type_branch(
        &self,
        condition: &SemanticExpression,
    ) -> Option<(SemanticExpression, TypeKey, bool)> {
        let (inverted, current) = peel_negations(condition);
        let (left, right, equal_operator) = match &current.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "==" | "!=") => {
                (left.clone(), right.clone(), operator.as_ref() == "==")
            }
            SemanticExpressionKind::Call {
                method: Some(key),
                receiver: None,
                arguments,
                ..
            } if key.declaring_type.namespace.as_ref() == "System"
                && key.declaring_type.name.as_ref() == "Type"
                && key.declaring_type.generic_arguments.is_empty()
                && matches!(key.name.as_ref(), "op_Equality" | "op_Inequality")
                && arguments.len() == 2 =>
            {
                (
                    Arc::new(arguments[0].clone()),
                    Arc::new(arguments[1].clone()),
                    key.name.as_ref() == "op_Equality",
                )
            }
            _ => return None,
        };
        for (header, literal) in [(&left, &right), (&right, &left)] {
            if let Some(owner) = self.exact_type_owner(header)
                && let Some(literal_type) = self.exact_type_literal(literal)
                && self
                    .lookup
                    .and_then(|lookup| lookup.is_value_type(&literal_type, Some(&self.context)))
                    == Some(false)
            {
                return Some((owner, literal_type, equal_operator != inverted));
            }
        }
        None
    }

    fn exact_type_owner(&self, expression: &SemanticExpression) -> Option<SemanticExpression> {
        let mut current = Self::peel_pointer_conversions(expression);
        let mut through_local = false;
        if let SemanticExpressionKind::Local { id, .. } = &current.kind
            && let Some(definition) = self.definitions.get(id)
        {
            current = Self::peel_pointer_conversions(definition);
            through_local = true;
        }
        if let SemanticExpressionKind::Call {
            method: Some(key),
            receiver: Some(receiver),
            arguments,
            ..
        } = &current.kind
            && key.name.as_ref() == "GetType"
            && key.declaring_type.namespace.as_ref() == "System"
            && key.declaring_type.name.as_ref() == "Object"
            && key.declaring_type.generic_arguments.is_empty()
            && arguments.is_empty()
        {
            return (!through_local || self.unchanged_since_read(receiver))
                .then(|| (**receiver).clone());
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &current.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "load.unknown" | "load.compound")
            || !matches!(access_width, 0 | 8)
        {
            return None;
        }
        let owner = match arguments.len() {
            1 => Some(arguments[0].clone()),
            2 if SemanticConstants::try_int64(&arguments[1]) == Some(0) => {
                Some(arguments[0].clone())
            }
            _ => None,
        }?;
        match &owner.ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. }
                if !key.name.is_empty()
                    && self
                        .lookup
                        .and_then(|lookup| lookup.is_value_type(key, Some(&self.context)))
                        != Some(true)
                    && (!through_local || self.unchanged_since_read(&owner)) =>
            {
                Some(owner)
            }
            _ => None,
        }
    }

    fn exact_type_literal(&self, expression: &SemanticExpression) -> Option<TypeKey> {
        let mut current = Self::peel_pointer_conversions(expression);
        if let SemanticExpressionKind::Local { id, .. } = &current.kind
            && let Some(definition) = self.definitions.get(id)
        {
            current = Self::peel_pointer_conversions(definition);
        }
        if let SemanticExpressionKind::Call {
            method: Some(key),
            arguments,
            ..
        } = &current.kind
            && key.name.as_ref() == "GetTypeFromHandle"
            && arguments.len() == 1
        {
            current = Self::peel_pointer_conversions(&arguments[0]);
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && let Some(handle_def) = self.definitions.get(id)
            {
                current = Self::peel_pointer_conversions(handle_def);
            }
        }
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &current.kind else {
            return None;
        };
        if !name.starts_with("metadata.type:") && !name.starts_with("typeof:") {
            return None;
        }
        if let TypeConstraint::ManagedReference { ty: Some(key), .. } = &current.ty
            && !key.name.is_empty()
            && !(key.namespace.as_ref() == "System"
                && key.name.as_ref() == "Type"
                && key.generic_arguments.is_empty())
        {
            return Some(key.clone());
        }
        let (assembly, full_name) = try_parse_type_usage_name(name)?;
        type_key_from_full_name(&assembly, &full_name)
    }

    fn peel_pointer_conversions(expression: &SemanticExpression) -> SemanticExpression {
        let mut current = expression.clone();
        loop {
            match &current.kind {
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(
                        operator.as_ref(),
                        "cast" | "zero_extend" | "sign_extend" | "truncate"
                    ) =>
                {
                    current = (**operand).clone();
                }
                _ => return current,
            }
        }
    }

    fn unchanged_since_read(&self, owner: &SemanticExpression) -> bool {
        match &owner.kind {
            SemanticExpressionKind::Local { id, .. } => {
                self.definitions.contains_key(id) && !self.pinned.contains(id)
            }
            SemanticExpressionKind::Parameter { index, .. } => {
                !self.assigned_parameters().contains(index)
            }
            _ => false,
        }
    }

    fn assigned_parameters(&self) -> HashSet<i32> {
        if let Some(cached) = &self.assigned_parameters {
            return cached.clone();
        }
        let mut result = HashSet::new();
        for statement in self.method.blocks.iter().flat_map(|b| b.statements.iter()) {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let SemanticExpressionKind::Parameter { index, .. } = &target.kind
            {
                result.insert(*index);
            }
        }
        result
    }

    fn fact_of(&self, value: &SemanticExpression, state: &FlowState) -> Option<FlowFact> {
        match &value.kind {
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. } => {
                if let Some(source) = var_of(value)
                    && let Some(copied) = state.facts.get(&source)
                {
                    return Some(copied.clone());
                }
                if let SemanticExpressionKind::Parameter { .. } = &value.kind {
                    return self.reference_fact(&value.ty);
                }
                None
            }
            SemanticExpressionKind::Constant {
                value: ConstValue::Null,
                ..
            } => Some(FlowFact::null()),
            SemanticExpressionKind::Constant { .. } if is_zero(value) => Some(FlowFact::null()),
            SemanticExpressionKind::Unary {
                operator,
                operand: _,
            } if matches!(operator.as_ref(), "as" | "cast") => {
                try_as_type_operand(value).map(|(_, as_type)| FlowFact::of(as_type, true))
            }
            SemanticExpressionKind::NewObject { object_type, .. } => {
                if self
                    .lookup
                    .and_then(|lookup| lookup.is_value_type(object_type, Some(&self.context)))
                    == Some(true)
                {
                    None
                } else {
                    Some(FlowFact::of(object_type.clone(), false))
                }
            }
            SemanticExpressionKind::Call { .. }
            | SemanticExpressionKind::Field { .. }
            | SemanticExpressionKind::ArrayElement { .. }
            | SemanticExpressionKind::NewArray { .. }
            | SemanticExpressionKind::Constant { .. } => self.reference_fact(&value.ty),
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "ssa.select" && arguments.len() == 3 => {
                if let Some(layout) = self.hierarchy
                    && is_zero(&arguments[2])
                    && let Some((instance, instance_type)) =
                        try_hierarchy_test(&arguments[0], &self.definitions, layout)
                    && same_receiver(&arguments[1], &instance, &self.definitions)
                {
                    return Some(FlowFact::of(instance_type, true));
                }
                let left = self.fact_of(&arguments[1], state);
                let right = self.fact_of(&arguments[2], state);
                match (left, right) {
                    (Some(left), Some(right)) => self.join_facts(&left, &right),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn reference_fact(&self, ty: &TypeConstraint) -> Option<FlowFact> {
        match ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. }
                if !is_weak_key(key)
                    && self
                        .lookup
                        .and_then(|lookup| lookup.is_value_type(key, Some(&self.context)))
                        != Some(true) =>
            {
                Some(FlowFact::of(key.clone(), false))
            }
            _ => None,
        }
    }

    fn rewrite_uses(
        &mut self,
        statement: &SemanticStatement,
        state: &FlowState,
    ) -> SemanticStatement {
        fn retype(
            expression: ExprRef,
            state: &FlowState,
            pinned: &HashSet<i32>,
            narrowed: &std::cell::Cell<i32>,
            narrowed_receivers: &std::cell::RefCell<NarrowedReceiverTable>,
            lookup: Option<&dyn IInstanceFieldLookup>,
            context: &TypeKey,
        ) -> ExprRef {
            let _ = pinned;
            // C# 记 NarrowedReceiver（按结点 Arc 身份）后原样返回（TypeFlow.cs 903、913）。
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &expression.kind
                && name.as_ref() == "call.indirect"
                && !arguments.is_empty()
                && let SemanticExpressionKind::Parameter { index, .. } = &arguments[0].kind
                && let Some(fact) = state.facts.get(&FlowVar {
                    is_parameter: true,
                    id: *index,
                })
                && !fact.is_null
                && fact.tested
                && let Some(receiver_type) = &fact.ty
                && retypable_with(&arguments[0].ty, receiver_type, lookup, context)
            {
                narrowed_receivers.borrow_mut().insert(
                    Arc::as_ptr(&expression) as usize,
                    (expression.clone(), receiver_type.clone()),
                );
                return expression;
            }
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &expression.kind
                && name.as_ref() == "call.indirect"
                && !arguments.is_empty()
                && let Some(tested_var) = var_of(&arguments[0])
                && let Some(fact) = state.facts.get(&tested_var)
                && !fact.is_null
                && let Some(also) = &fact.also
            {
                narrowed_receivers.borrow_mut().insert(
                    Arc::as_ptr(&expression) as usize,
                    (expression.clone(), also.clone()),
                );
                return expression;
            }
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &expression.kind
                && matches!(name.as_ref(), "load.unknown" | "load.compound")
                && !arguments.is_empty()
                && let SemanticExpressionKind::Parameter { index, .. } = &arguments[0].kind
                && let Some(fact) = state.facts.get(&FlowVar {
                    is_parameter: true,
                    id: *index,
                })
                && !fact.is_null
                && fact.tested
                && let Some(ty) = &fact.ty
                && retypable_with(&arguments[0].ty, ty, lookup, context)
            {
                narrowed.set(narrowed.get() + 1);
                let narrowed_base = SemanticExpression {
                    kind: SemanticExpressionKind::Unary {
                        operator: Arc::from("cast"),
                        operand: Arc::new(arguments[0].clone()),
                    },
                    ty: TypeConstraint::ManagedReference {
                        ty: Some(ty.clone()),
                        evidence: arguments[0].evidence.clone(),
                    },
                    evidence: arguments[0].evidence.clone(),
                };
                let mut new_arguments: Vec<SemanticExpression> = arguments.to_vec();
                new_arguments[0] = narrowed_base;
                return with_intrinsic_arguments(&expression, Arc::from(new_arguments));
            }
            if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                && let Some(fact) = state.facts.get(&FlowVar {
                    is_parameter: false,
                    id: *id,
                })
                && !fact.is_null
                && fact.tested
                && let Some(ty) = &fact.ty
                && retypable_with(&expression.ty, ty, lookup, context)
            {
                narrowed.set(narrowed.get() + 1);
                return Arc::new(SemanticExpression {
                    kind: expression.kind.clone(),
                    ty: TypeConstraint::ManagedReference {
                        ty: Some(ty.clone()),
                        evidence: expression.evidence.clone(),
                    },
                    evidence: expression.evidence.clone(),
                });
            }
            expression
        }

        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let Some(assigned) = var_of(target)
        {
            let rewritten_value = SemanticExpressionRewrite::expression(
                value.clone(),
                &|expression: ExprRef| {
                    retype(
                        expression,
                        state,
                        &self.pinned,
                        &self.narrowed,
                        &self.narrowed_receivers,
                        self.lookup,
                        &self.context,
                    )
                },
                false,
            );
            let mut new_target = target.clone();
            if let SemanticExpressionKind::Local { .. } = &target.kind
                && self.tracked(assigned)
                && let Some(fact) = self.fact_of(value, state)
                && !fact.is_null
                && fact.tested
                && let Some(ty) = &fact.ty
                && retypable_with(&target.ty, ty, self.lookup, &self.context)
            {
                self.narrowed.set(self.narrowed.get() + 1);
                new_target = Arc::new(SemanticExpression {
                    kind: target.kind.clone(),
                    ty: TypeConstraint::ManagedReference {
                        ty: Some(ty.clone()),
                        evidence: target.evidence.clone(),
                    },
                    evidence: target.evidence.clone(),
                });
            }
            if Arc::ptr_eq(&rewritten_value, value) && Arc::ptr_eq(&new_target, target) {
                return statement.clone();
            }
            return SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: new_target,
                    value: rewritten_value,
                },
                evidence: statement.evidence.clone(),
            };
        }

        let mut mapped_statement = statement.clone();
        if let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            value_count,
            zero_from,
        } = &statement.kind
            && matches!(name.as_ref(), "store.unknown" | "store.compound")
            && arguments.len() >= 2
            && let SemanticExpressionKind::Parameter { index, .. } = &arguments[1].kind
            && let Some(fact) = state.facts.get(&FlowVar {
                is_parameter: true,
                id: *index,
            })
            && !fact.is_null
            && fact.tested
            && let Some(ty) = &fact.ty
            && retypable_with(&arguments[1].ty, ty, self.lookup, &self.context)
        {
            self.narrowed.set(self.narrowed.get() + 1);
            let narrowed_base = SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: Arc::from("cast"),
                    operand: Arc::new(arguments[1].clone()),
                },
                ty: TypeConstraint::ManagedReference {
                    ty: Some(ty.clone()),
                    evidence: arguments[1].evidence.clone(),
                },
                evidence: arguments[1].evidence.clone(),
            };
            let mut new_arguments: Vec<SemanticExpression> = arguments.to_vec();
            new_arguments[1] = narrowed_base;
            mapped_statement = SemanticStatement {
                kind: SemanticStatementKind::StoreIntrinsic {
                    name: name.clone(),
                    arguments: Arc::from(new_arguments),
                    access_width: *access_width,
                    value_count: *value_count,
                    zero_from: *zero_from,
                },
                evidence: statement.evidence.clone(),
            };
        }

        SemanticExpressionRewrite::statement(
            &mapped_statement,
            &|expression: ExprRef| {
                retype(
                    expression,
                    state,
                    &self.pinned,
                    &self.narrowed,
                    &self.narrowed_receivers,
                    self.lookup,
                    &self.context,
                )
            },
            false,
        )
    }

    fn orphans(method: &SemanticMethod) -> Vec<i32> {
        let mut reached: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            match block.statements.last().map(|s| &s.kind) {
                Some(SemanticStatementKind::Branch { target_block }) => {
                    reached.insert(*target_block);
                }
                Some(SemanticStatementKind::ConditionalBranch {
                    true_block,
                    false_block,
                    ..
                }) => {
                    reached.insert(*true_block);
                    reached.insert(*false_block);
                }
                _ => {}
            }
            reached.extend(block.exception_successors.iter().copied());
        }
        method
            .blocks
            .iter()
            .filter(|block| block.id != method.entry_block_id && !reached.contains(&block.id))
            .map(|block| block.id)
            .collect()
    }

    fn pinned_locals(method: &SemanticMethod) -> HashSet<i32> {
        let mut pinned: HashSet<i32> = HashSet::new();
        for node in method
            .blocks
            .iter()
            .flat_map(|b| b.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
        {
            match &node.kind {
                SemanticExpressionKind::Lambda { .. } => {
                    for inner in SemanticExpressionWalk::all(Some(&node)) {
                        if let SemanticExpressionKind::Local { id, .. } = &inner.kind {
                            pinned.insert(*id);
                        }
                    }
                }
                SemanticExpressionKind::Unary { operator, operand } => {
                    let lower = operator.to_ascii_lowercase();
                    if lower.contains("addr") || matches!(operator.as_ref(), "&" | "ref" | "out") {
                        if let SemanticExpressionKind::Local { id, .. } = &operand.kind {
                            pinned.insert(*id);
                        }
                    }
                }
                SemanticExpressionKind::Call {
                    structure_return,
                    arguments,
                    parameter_types,
                    ..
                } => {
                    if let Some(sret) = structure_return
                        && let SemanticExpressionKind::Local { id, .. } = &sret.kind
                    {
                        pinned.insert(*id);
                    }
                    for (index, argument) in arguments.iter().enumerate() {
                        if let SemanticExpressionKind::Local { id, .. } = &argument.kind {
                            let by_ref = if !parameter_types.is_empty() {
                                parameter_types.get(index).is_some_and(|ty| {
                                    matches!(ty, TypeConstraint::ManagedByRef { .. })
                                })
                            } else {
                                matches!(argument.ty, TypeConstraint::ManagedByRef { .. })
                            };
                            if by_ref {
                                pinned.insert(*id);
                            }
                        }
                    }
                }
                SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                    for argument in arguments.iter() {
                        if let SemanticExpressionKind::Local { id, .. } = &argument.kind
                            && matches!(argument.ty, TypeConstraint::ManagedByRef { .. })
                        {
                            pinned.insert(*id);
                        }
                    }
                }
                _ => {}
            }
        }
        pinned
    }
}

/// C# `VarOf`（1072–1076）。
fn var_of(expression: &SemanticExpression) -> Option<FlowVar> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(FlowVar {
            is_parameter: false,
            id: *id,
        }),
        SemanticExpressionKind::Parameter { index, .. } => Some(FlowVar {
            is_parameter: true,
            id: *index,
        }),
        _ => None,
    }
}

/// C# `IsWeakKey`（993–996）。
fn is_weak_key(key: &TypeKey) -> bool {
    (key.namespace.as_ref() == "System"
        && matches!(key.name.as_ref(), "Object" | "Array")
        && key.generic_arguments.is_empty())
        || is_generic_parameter(key)
        || (key.name.contains('`') && key.generic_arguments.is_empty())
}

/// C# `IsGenericParameter`（VirtualDispatchFolding.cs:1951–1956）。
fn is_generic_parameter(key: &TypeKey) -> bool {
    key.assembly.is_empty()
        && key.namespace.is_empty()
        && key.generic_arguments.is_empty()
        && !key.name.contains('.')
        && !key.name.contains('`')
}

fn retypable_with(
    current: &TypeConstraint,
    ty: &TypeKey,
    lookup: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
) -> bool {
    match current {
        TypeConstraint::Unknown { .. } => true,
        TypeConstraint::ManagedReference { ty: None, .. } => true,
        TypeConstraint::ManagedReference { ty: Some(key), .. } => {
            prefer_with(ty, key, lookup, context)
        }
        TypeConstraint::Integer {
            width: 64,
            signedness: Signedness::Unknown,
            ..
        } => true,
        _ => false,
    }
}

fn prefer_with(
    candidate: &TypeKey,
    current: &TypeKey,
    lookup: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
) -> bool {
    if TypeKey::same_definition(candidate, current)
        && candidate.generic_arguments.len() <= current.generic_arguments.len()
    {
        return false;
    }
    if is_weak_key(current) {
        return true;
    }
    let down = lookup.and_then(|lookup| lookup.is_assignable_to(candidate, current, Some(context)));
    if down == Some(true) {
        return true;
    }
    let reverse =
        lookup.and_then(|lookup| lookup.is_assignable_to(current, candidate, Some(context)));
    down.is_none() && reverse.is_none()
}

/// C# `IsZero`（VirtualDispatchFolding.cs:8079）：常量 null/0。
fn is_zero(expression: &SemanticExpression) -> bool {
    matches!(&expression.kind, SemanticExpressionKind::Constant { value, .. }
        if matches!(value, ConstValue::Null | ConstValue::I64(0) | ConstValue::U64(0)))
}

/// C# `TryAsTypeOperand`（2103–2120）。
fn try_as_type_operand(expression: &SemanticExpression) -> Option<(SemanticExpression, TypeKey)> {
    let SemanticExpressionKind::Unary { operator, operand } = &expression.kind else {
        return None;
    };
    if !matches!(operator.as_ref(), "as" | "cast") {
        return None;
    }
    match &expression.ty {
        TypeConstraint::ManagedReference { ty: Some(key), .. } if !key.name.is_empty() => {
            Some(((**operand).clone(), key.clone()))
        }
        _ => None,
    }
}

fn peel_negations(condition: &SemanticExpression) -> (bool, SemanticExpression) {
    let mut inverted = false;
    let mut current = condition.clone();
    loop {
        match &current.kind {
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => {
                inverted = !inverted;
                current = (**operand).clone();
            }
            _ => return (inverted, current),
        }
    }
}

/// C# `TryTypeTest`（1968–2004，主文件）。
fn try_type_test(condition: &SemanticExpression) -> Option<(SemanticExpression, TypeKey, bool)> {
    let (inverted, current) = peel_negations(condition);
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &current.kind
    else {
        return None;
    };
    if !matches!(operator.as_ref(), "==" | "!=") {
        return None;
    }
    let (tested, ty) = try_as_type_operand(left).or_else(|| try_as_type_operand(right))?;
    if !is_zero(left) && !is_zero(right) {
        return None;
    }
    Some((tested, ty, (operator.as_ref() == "!=") != inverted))
}

/// C# `TryHierarchyBranch`（2006–2033，主文件）。
fn try_hierarchy_branch(
    condition: &SemanticExpression,
    definitions: &Definitions,
    layout: (i64, i64),
) -> Option<(SemanticExpression, TypeKey, bool)> {
    let (mut inverted, mut current) = peel_negations(condition);
    let mut success_when_true = !inverted;
    if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &current.kind
        && matches!(operator.as_ref(), "!=" | "ne")
    {
        success_when_true = inverted;
        inverted = success_when_true;
        let _ = inverted;
        current = SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from("=="),
                left: left.clone(),
                right: right.clone(),
            },
            ty: current.ty.clone(),
            evidence: current.evidence.clone(),
        };
    }
    try_hierarchy_test(&current, definitions, layout)
        .map(|(operand, ty)| (operand, ty, success_when_true))
}

/// C# `TryHierarchyTest`（2040–2085，主文件）。
fn try_hierarchy_test(
    condition: &SemanticExpression,
    definitions: &Definitions,
    layout: (i64, i64),
) -> Option<(SemanticExpression, TypeKey)> {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &condition.kind
    else {
        return None;
    };
    if operator.as_ref() != "==" {
        return None;
    }
    for (entry, expected) in [(left, right), (right, left)] {
        let Some(tested) = class_literal(expected, definitions) else {
            continue;
        };
        let Some((table_read, depth_read)) =
            Il2CppClassFacts::try_hierarchy_slot(&entry, definitions)
        else {
            continue;
        };
        let table_unwrapped = unwrap_expr(&table_read, definitions);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name: table_name,
            arguments: table_args,
            ..
        } = &table_unwrapped.kind
        else {
            continue;
        };
        if table_name.as_ref() != "load.unknown" || table_args.len() < 2 {
            continue;
        }
        if SemanticConstants::try_int64(&table_args[1]) != Some(layout.0) {
            continue;
        }
        let depth_unwrapped = unwrap_expr(&depth_read, definitions);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name: depth_name,
            arguments: depth_args,
            ..
        } = &depth_unwrapped.kind
        else {
            continue;
        };
        if depth_name.as_ref() != "load.unknown" || depth_args.len() < 2 {
            continue;
        }
        if SemanticConstants::try_int64(&depth_args[1]) != Some(layout.1) {
            continue;
        }
        let depth_owner = unwrap_expr(&Arc::new(depth_args[0].clone()), definitions);
        let Some(depth_type) = class_literal(&depth_owner, definitions) else {
            continue;
        };
        if !TypeKey::same_definition(&depth_type, &tested) {
            continue;
        }
        let klass = unwrap_expr(&Arc::new(table_args[0].clone()), definitions);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name: klass_name,
            arguments: klass_args,
            ..
        } = &klass.kind
        else {
            continue;
        };
        if klass_name.as_ref() != "load.unknown" {
            continue;
        }
        let klass_ok = klass_args.len() == 1
            || (klass_args.len() == 2 && SemanticConstants::try_int64(&klass_args[1]) == Some(0));
        if !klass_ok || klass_args.is_empty() {
            continue;
        }
        return Some((klass_args[0].clone(), tested));
    }
    None
}

/// C# `ClassLiteral`（2087–2093，主文件）。
fn class_literal(expression: &SemanticExpression, definitions: &Definitions) -> Option<TypeKey> {
    let unwrapped = unwrap_expr(&Arc::new(expression.clone()), definitions);
    let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &unwrapped.kind else {
        return None;
    };
    if !name.starts_with("metadata.type:") {
        return None;
    }
    match &unwrapped.ty {
        TypeConstraint::ManagedReference { ty: Some(key), .. } if !key.name.is_empty() => {
            Some(key.clone())
        }
        _ => None,
    }
}

/// C# `Unwrap`（6599–6617，主文件）。
fn with_intrinsic_arguments(intrinsic: &ExprRef, arguments: Arc<[SemanticExpression]>) -> ExprRef {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name,
        access,
        is_slot_address,
        access_width,
        structure_return,
        calls_resolved_method,
        float_registers,
        argument_registers,
        usage_method,
        usage_field,
        ..
    } = &intrinsic.kind
    else {
        return intrinsic.clone();
    };
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
            name: name.clone(),
            arguments,
            access: access.clone(),
            is_slot_address: *is_slot_address,
            access_width: *access_width,
            structure_return: structure_return.clone(),
            calls_resolved_method: *calls_resolved_method,
            float_registers: float_registers.clone(),
            argument_registers: argument_registers.clone(),
            usage_method: usage_method.clone(),
            usage_field: usage_field.clone(),
        },
        ty: intrinsic.ty.clone(),
        evidence: intrinsic.evidence.clone(),
    })
}

fn unwrap_expr(
    expression: &Arc<SemanticExpression>,
    definitions: &Definitions,
) -> SemanticExpression {
    let mut current = (**expression).clone();
    for _ in 0..8 {
        match &current.kind {
            SemanticExpressionKind::Local { id, .. } => match definitions.get(id) {
                Some(definition) => current = (**definition).clone(),
                None => return current,
            },
            _ => return current,
        }
    }
    current
}

/// C# `SameReceiver`（2709–2723，主文件）。
fn same_receiver(
    left: &SemanticExpression,
    right: &SemanticExpression,
    definitions: &Definitions,
) -> bool {
    let left_obj = receiver_object(left, definitions);
    let right_obj = receiver_object(right, definitions);
    if let (Some(a), Some(b)) = (receiver_key(&left_obj), receiver_key(&right_obj)) {
        return a == b;
    }
    left_obj == right_obj
}

/// C# `ReceiverObject`（2730–2763，主文件）。
fn receiver_object(
    expression: &SemanticExpression,
    definitions: &Definitions,
) -> SemanticExpression {
    let mut current = unwrap_expr(&Arc::new(expression.clone()), definitions);
    for _ in 0..4 {
        if let Some((operand, _)) = try_as_type_operand(&current) {
            current = unwrap_expr(&Arc::new(operand), definitions);
            continue;
        }
        if let SemanticExpressionKind::Call {
            inlined_accessor: khymics_core::ir::InlinedAccessorKind::Getter,
            inlined_field: Some(field),
            receiver,
            arguments,
            ..
        } = &current.kind
            && arguments.is_empty()
        {
            current = SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: field.clone(),
                    receiver: receiver.clone(),
                    is_static: receiver.is_none(),
                },
                ty: current.ty.clone(),
                evidence: current.evidence.clone(),
            };
            continue;
        }
        break;
    }
    current
}

/// C# `ReceiverKey`（5131–5138，主文件）。
fn receiver_key(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        SemanticExpressionKind::Parameter { index, .. } => Some(-1 - *index),
        SemanticExpressionKind::Field { .. } if is_stable_field_receiver(expression) => {
            Some(-1_000_000 - (field_receiver_hash(expression) as u64 & 0x3FFF_FFFF) as i32)
        }
        _ => None,
    }
}

fn is_stable_field_receiver(expression: &SemanticExpression) -> bool {
    let SemanticExpressionKind::Field { receiver, .. } = &expression.kind else {
        return false;
    };
    match receiver {
        None => true,
        Some(inner) => match &inner.kind {
            SemanticExpressionKind::Parameter { .. } | SemanticExpressionKind::Local { .. } => true,
            SemanticExpressionKind::Field { .. } => is_stable_field_receiver(inner),
            _ => false,
        },
    }
}

fn field_receiver_hash(expression: &SemanticExpression) -> u32 {
    // NOTE(port): C# 用 `HashCode.Combine`（进程随机种子），两键只需同源同值；
    // 此处用确定性 FNV 风格混入，相等性契约一致。
    fn mix(mut hash: u64, value: u64) -> u64 {
        hash ^= value.wrapping_add(0x9e37_79b9_7f4a_7c15);
        hash = hash.wrapping_mul(0x100_0000_01b3);
        hash
    }
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    if let SemanticExpressionKind::Field {
        key,
        receiver,
        is_static,
    } = &expression.kind
    {
        for part in [
            key.declaring_type.namespace.as_ref(),
            key.declaring_type.name.as_ref(),
            key.name.as_ref(),
        ] {
            for byte in part.bytes() {
                hash = mix(hash, byte as u64);
            }
            hash = mix(hash, 0);
        }
        hash = mix(hash, u64::from(*is_static));
        hash = match receiver {
            None => hash,
            Some(inner) => match &inner.kind {
                SemanticExpressionKind::Parameter { index, .. } => {
                    mix(mix(hash, b'p' as u64), (*index as u64).wrapping_add(1))
                }
                SemanticExpressionKind::Local { id, .. } => {
                    mix(mix(hash, b'l' as u64), (*id as u64).wrapping_add(1))
                }
                SemanticExpressionKind::Field { .. } => {
                    mix(mix(hash, b'f' as u64), field_receiver_hash(inner) as u64)
                }
                _ => hash,
            },
        };
    }
    hash as u32
}
