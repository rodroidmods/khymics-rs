//! Port of `Khymics.Decompiler/Semantics/FieldCopyPropagation.cs` (1054 lines).
//!
//! 把「局部 = 实例/静态字段」在字段仍然有效时代回使用点。
//!
//! il2cpp 把字段打进寄存器，源码写的是 `pressLocalPos`、`glowOrbitRadius`。
//! 身份拷贝只收局部/形参；单次字段转发又要求根是值类型。中间没有对该字段的写入、
//! 也没有以 `this` 为接收者的调用时，再读一次字段和使用那份拷贝等价。
//! `t = flag; flag = false; use(t)` 中间覆写了字段，拷贝必须留下。
//!
//! 静态字段的拷贝过了一次调用就失效：被调方可以写任何静态字段，clang 也不会把调用两侧的两次读并成一次——
//! 机器码里一次读在调用之后还被用，源码就只读了一次（显式局部或 `lock` / `using` 的临时量）。
//! 一颗拷贝要么所有使用点都代回字段（拷贝随之消失），要么一个都不代：只代一部分会让同一个值一半写成字段、
//! 一半写成局部（`Monitor.Enter(Queue)` 配 `Monitor.Exit(queue)`），既不像源码，finally 的两份也对不上。
//!
//! NOTE(port): `IsImmutableStaticRoot` 尾部 C# 是 `lookup as IInitOnlyFieldLookup` 向下转型；Rust 的
//! `IInstanceFieldLookup` 与 `IInitOnlyFieldLookup` 是两个独立 trait、无向下转型，故此处改读 ambient 的
//! init-only 字段事实（`semantic_value_stability::current_init_only_fields`，与 `SemanticValueStability`
//! 内部同一来源）。ambient 未安装时该尾项为 false（C# 的 null 结果）。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::evidence::EvidenceSourceKind;
use khymics_core::ir::{
    ByRefDirection, InlinedAccessorKind, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness,
    TypeConstraint, TypeConstraintShape,
};
use khymics_core::model::{FieldKey, TypeKey};

use super::by_ref_parameter_access_folding::ByRefParameterAccessFolding;
use super::evaluation_effects::EvaluationEffects;
use super::known_pure_calls::KnownPureCalls;
use super::known_vector_constants::KnownVectorConstants;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;
use super::semantic_value_stability::{
    SemanticValueStability, current_init_only_fields, current_instance_fields,
};

/// C# `record FieldCopyPropagationResult(SemanticMethod Method, int Folded)`.
#[derive(Debug)]
pub struct FieldCopyPropagationResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

const MAXIMUM_ROUNDS: i32 = 8;

/// C# `private sealed class PropagationState`。
struct PropagationState<'a> {
    replaced: Option<HashMap<i32, i32>>,
    allowed: Option<HashSet<i32>>,
    lookup: Option<&'a dyn IInstanceFieldLookup>,
    context: TypeKey,
    escaped_locals: HashSet<i32>,
}

pub struct FieldCopyPropagation;

fn field_parts(
    expression: &SemanticExpression,
) -> Option<(FieldKey, Option<Arc<SemanticExpression>>, bool)> {
    match &expression.kind {
        SemanticExpressionKind::Field {
            key,
            receiver,
            is_static,
        } => Some((key.clone(), receiver.clone(), *is_static)),
        _ => None,
    }
}

fn same_receiver(left: Option<&SemanticExpression>, right: Option<&SemanticExpression>) -> bool {
    match (left, right) {
        (None, None) => true,
        (
            Some(SemanticExpression {
                kind:
                    SemanticExpressionKind::Parameter {
                        index: first_index, ..
                    },
                ..
            }),
            Some(SemanticExpression {
                kind:
                    SemanticExpressionKind::Parameter {
                        index: second_index,
                        ..
                    },
                ..
            }),
        ) => first_index == second_index,
        (
            Some(SemanticExpression {
                kind: SemanticExpressionKind::Local { id: first_id, .. },
                ..
            }),
            Some(SemanticExpression {
                kind: SemanticExpressionKind::Local { id: second_id, .. },
                ..
            }),
        ) => first_id == second_id,
        _ => false,
    }
}

fn same_field(left: &SemanticExpression, right: &SemanticExpression) -> bool {
    let (
        Some((left_key, left_receiver, left_static)),
        Some((right_key, right_receiver, right_static)),
    ) = (field_parts(left), field_parts(right))
    else {
        return false;
    };
    left_key == right_key
        && left_static == right_static
        && same_receiver(left_receiver.as_deref(), right_receiver.as_deref())
}

impl FieldCopyPropagation {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> FieldCopyPropagationResult {
        let context = method.method.declaring_type.clone();
        let escaped = Self::collect_escaped_locals(&method, lookup);
        // 第一遍只数：每颗拷贝有几处使用代得回字段。
        let mut probe_state = PropagationState {
            replaced: Some(HashMap::new()),
            allowed: None,
            lookup,
            context: context.clone(),
            escaped_locals: escaped.clone(),
        };
        let probe = Self::propagate(&method, &mut probe_state);
        if probe.folded == 0 {
            return probe;
        }

        let reads = Self::read_counts(&method);
        let allowed: HashSet<i32> = probe_state
            .replaced
            .as_ref()
            .expect("probe state carries replaced counts")
            .iter()
            .filter(|(id, count)| reads.get(id).is_some_and(|read_count| read_count == *count))
            .map(|(id, _)| *id)
            .collect();
        if allowed.is_empty() {
            return FieldCopyPropagationResult { method, folded: 0 };
        }

        let mut state = PropagationState {
            replaced: None,
            allowed: Some(allowed),
            lookup,
            context,
            escaped_locals: escaped,
        };
        Self::propagate(&method, &mut state)
    }

    fn add_root_local(expression: &SemanticExpression, set: &mut HashSet<i32>) {
        let mut current = expression.clone();
        while let SemanticExpressionKind::Field {
            receiver: Some(receiver),
            is_static: false,
            ..
        } = &current.kind
        {
            current = (**receiver).clone();
        }
        if let SemanticExpressionKind::Local { id, .. } = &current.kind {
            set.insert(*id);
        }
    }

    fn collect_escaped_locals(
        method: &SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> HashSet<i32> {
        let mut escaped: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for node in SemanticExpressionWalk::all_statement(statement) {
                    match &node.kind {
                        SemanticExpressionKind::AddressOf { target } => {
                            Self::add_root_local(target, &mut escaped);
                        }
                        SemanticExpressionKind::Unary { operator, operand }
                            if matches!(operator.as_ref(), "&" | "ref" | "out" | "addr") =>
                        {
                            Self::add_root_local(operand, &mut escaped);
                        }
                        SemanticExpressionKind::Call {
                            arguments,
                            structure_return,
                            ..
                        } => {
                            if let Some(parameter_types) =
                                Self::resolved_parameter_types(node.as_ref(), lookup)
                            {
                                let count = arguments.len().min(parameter_types.len());
                                for i in 0..count {
                                    if matches!(
                                        parameter_types[i],
                                        TypeConstraint::ManagedByRef { .. }
                                    ) {
                                        Self::add_root_local(&arguments[i], &mut escaped);
                                    }
                                }
                            }
                            if let Some(sret) = structure_return {
                                Self::add_root_local(sret, &mut escaped);
                            }
                        }
                        SemanticExpressionKind::NewObject {
                            arguments,
                            parameter_types,
                            ..
                        } if !parameter_types.is_empty() => {
                            let count = arguments.len().min(parameter_types.len());
                            for i in 0..count {
                                if matches!(parameter_types[i], TypeConstraint::ManagedByRef { .. })
                                {
                                    Self::add_root_local(&arguments[i], &mut escaped);
                                }
                            }
                        }
                        SemanticExpressionKind::Lambda { .. } => {
                            for inner in node.body_statements() {
                                for captured in SemanticExpressionWalk::all_statement(inner) {
                                    if let SemanticExpressionKind::Local { id, .. } = &captured.kind
                                    {
                                        escaped.insert(*id);
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }

                if let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind {
                    for argument in arguments.iter().skip(1) {
                        let wrapped = Arc::new(argument.clone());
                        for local in SemanticExpressionWalk::all(Some(&wrapped)) {
                            if let SemanticExpressionKind::Local { id, .. } = &local.kind {
                                escaped.insert(*id);
                            }
                        }
                    }
                }
            }
        }
        escaped
    }

    /// 每个局部被读的次数（赋值目标不算）。lambda 体里的读也算：代换不进 lambda，那颗拷贝就留着。
    fn read_counts(method: &SemanticMethod) -> HashMap<i32, i32> {
        let mut reads: HashMap<i32, i32> = HashMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let roots: Vec<Arc<SemanticExpression>> = match &statement.kind {
                    SemanticStatementKind::Assign { target, value }
                        if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                    {
                        vec![value.clone()]
                    }
                    _ => SemanticExpressionWalk::roots(statement),
                };
                for root in &roots {
                    for local in SemanticExpressionWalk::all(Some(root)) {
                        if let SemanticExpressionKind::Local { id, .. } = &local.kind {
                            *reads.entry(*id).or_insert(0) += 1;
                        }
                    }
                }
            }
        }
        reads
    }

    /// 可用拷贝按逆后序走一遍时，循环头的回边前驱还没算过：只用已算的前驱会让环里一处都代不回去
    /// （latch 上 `arr = this.breaks` 重读、体里 `arr[i]`）。回边前驱取上一轮的出口再算，直到出口不再变。
    /// 交汇取交集，任何满足方程的解都只声称每条路径上都成立的可用性，所以收敛到哪个不动点都可靠。
    fn propagate(
        method: &SemanticMethod,
        state: &mut PropagationState<'_>,
    ) -> FieldCopyPropagationResult {
        let mut previous: Option<HashMap<i32, HashMap<i32, SemanticExpression>>> = None;
        let mut result: Option<FieldCopyPropagationResult> = None;
        for _round in 0..MAXIMUM_ROUNDS {
            if let Some(replaced) = &mut state.replaced {
                replaced.clear();
            }
            let (once, exits, used_previous) =
                Self::propagate_once(method, previous.as_ref(), state);
            if previous.is_some()
                && (!used_previous
                    || Self::same_exits(previous.as_ref().expect("previous checked"), &exits))
            {
                result = Some(once);
                break;
            }

            result = Some(once);
            if previous.is_none() && !used_previous && !Self::has_back_edges(method) {
                break;
            }

            previous = Some(exits);
        }

        result.expect("at least one round runs")
    }

    fn has_back_edges(method: &SemanticMethod) -> bool {
        let blocks: HashMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let order = Self::reverse_post_order(method, &blocks);
        let rank: HashMap<i32, i32> = order
            .iter()
            .enumerate()
            .map(|(index, id)| (*id, index as i32))
            .collect();
        method.blocks.iter().any(|block| {
            rank.get(&block.id).is_some_and(|from| {
                SemanticReachability::statement_successors(block)
                    .iter()
                    .any(|target| rank.get(target).is_some_and(|to| to <= from))
            })
        })
    }

    fn same_exits(
        left: &HashMap<i32, HashMap<i32, SemanticExpression>>,
        right: &HashMap<i32, HashMap<i32, SemanticExpression>>,
    ) -> bool {
        left.len() == right.len()
            && left.iter().all(|(key, value)| {
                right.get(key).is_some_and(|other| {
                    value.len() == other.len()
                        && value.iter().all(|(entry_key, entry_value)| {
                            other
                                .get(entry_key)
                                .is_some_and(|field| same_field(entry_value, field))
                        })
                })
            })
    }

    fn propagate_once(
        method: &SemanticMethod,
        previous: Option<&HashMap<i32, HashMap<i32, SemanticExpression>>>,
        state: &mut PropagationState<'_>,
    ) -> (
        FieldCopyPropagationResult,
        HashMap<i32, HashMap<i32, SemanticExpression>>,
        bool,
    ) {
        let blocks: HashMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let predecessors = Self::predecessors(method);
        let order = Self::reverse_post_order(method, &blocks);
        let mut available_at_exit: HashMap<i32, HashMap<i32, SemanticExpression>> = HashMap::new();
        let mut rewritten: indexmap::IndexMap<i32, SemanticBlock> = indexmap::IndexMap::new();
        let mut folded = 0i32;
        let mut used_previous = false;
        let is_instance = !method.is_static;
        for id in order {
            let Some(block) = blocks.get(&id) else {
                continue;
            };
            let mut available = Self::incoming(
                id,
                &predecessors,
                &available_at_exit,
                previous,
                &mut used_previous,
            );
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                let next = Self::rewrite_statement(statement, &available, state, &mut folded);
                changed |= next != *statement;
                let lookup = state.lookup;
                Self::kill(
                    &next,
                    &mut available,
                    is_instance,
                    lookup,
                    &state.escaped_locals,
                );
                Self::record(&next, &mut available);
                statements.push(next);
            }

            available_at_exit.insert(id, available);
            if changed {
                rewritten.insert(
                    id,
                    SemanticBlock::with_exception_successors(
                        id,
                        statements,
                        block.exception_successors.clone(),
                    ),
                );
            }
        }

        if folded == 0 {
            return (
                FieldCopyPropagationResult {
                    method: method.clone(),
                    folded: 0,
                },
                available_at_exit,
                used_previous,
            );
        }

        let result = SemanticReachability::keep_reachable(method, &rewritten);
        (
            FieldCopyPropagationResult {
                method: result,
                folded,
            },
            available_at_exit,
            used_previous,
        )
    }

    fn incoming(
        block: i32,
        predecessors: &HashMap<i32, Vec<(i32, bool)>>,
        exits: &HashMap<i32, HashMap<i32, SemanticExpression>>,
        previous: Option<&HashMap<i32, HashMap<i32, SemanticExpression>>>,
        used_previous: &mut bool,
    ) -> HashMap<i32, SemanticExpression> {
        let Some(incoming) = predecessors.get(&block) else {
            return HashMap::new();
        };
        if incoming.is_empty() {
            return HashMap::new();
        }

        let mut merged: Option<HashMap<i32, SemanticExpression>> = None;
        let mut first_predecessor = true;
        for (predecessor, is_exception) in incoming.iter().copied() {
            // 绝不可将 try 块出口的字段拷贝状态经异常边带入 catch/finally 落地点：
            // `int x = 1; try { MayThrow(); x = this.f; } catch { Use(x); }` 抛出时 x 仍为 1，不是 this.f！
            if is_exception {
                return HashMap::new();
            }

            let available_owned: HashMap<i32, SemanticExpression> = match exits.get(&predecessor) {
                Some(available) => available.clone(),
                None => {
                    // 回边前驱本轮还没算：用上一轮的出口；第一轮没有就保守地什么都不认。
                    match previous.and_then(|prev| prev.get(&predecessor)) {
                        Some(available) => {
                            *used_previous = true;
                            available.clone()
                        }
                        None => return HashMap::new(),
                    }
                }
            };

            if first_predecessor {
                first_predecessor = false;
                merged = Some(available_owned);
                continue;
            }
            let merged_map = merged.as_mut().expect("first predecessor seeded merged");
            let keys: Vec<i32> = merged_map.keys().copied().collect();
            for id in keys {
                let remove = match (merged_map.get(&id), available_owned.get(&id)) {
                    (Some(current), Some(other)) => !same_field(current, other),
                    _ => true,
                };
                if remove {
                    merged_map.remove(&id);
                }
            }
        }

        merged.unwrap_or_default()
    }

    fn rewrite_statement(
        statement: &SemanticStatement,
        available: &HashMap<i32, SemanticExpression>,
        state: &mut PropagationState<'_>,
        folded: &mut i32,
    ) -> SemanticStatement {
        let kind = match &statement.kind {
            SemanticStatementKind::Assign { target, value } => SemanticStatementKind::Assign {
                target: Arc::new(Self::rewrite_write_target(target, available, state, folded)),
                value: Arc::new(Self::rewrite_expression(value, available, state, folded)),
            },
            SemanticStatementKind::Expression { value } => SemanticStatementKind::Expression {
                value: Arc::new(Self::rewrite_expression(value, available, state, folded)),
            },
            SemanticStatementKind::Return { value: Some(value) } => SemanticStatementKind::Return {
                value: Some(Arc::new(Self::rewrite_expression(
                    value, available, state, folded,
                ))),
            },
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => SemanticStatementKind::Throw {
                value: Arc::new(Self::rewrite_expression(value, available, state, folded)),
                runtime_raised: *runtime_raised,
                is_rethrow: *is_rethrow,
            },
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => SemanticStatementKind::ConditionalBranch {
                condition: Arc::new(Self::rewrite_expression(
                    condition, available, state, folded,
                )),
                true_block: *true_block,
                false_block: *false_block,
            },
            SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                value_count,
                zero_from,
            } => SemanticStatementKind::StoreIntrinsic {
                name: name.clone(),
                arguments: Self::rewrite_slice(arguments, available, state, folded),
                access_width: *access_width,
                value_count: *value_count,
                zero_from: *zero_from,
            },
            _ => return statement.clone(),
        };
        SemanticStatement {
            kind,
            evidence: statement.evidence.clone(),
        }
    }

    fn rewrite_write_target(
        expression: &SemanticExpression,
        available: &HashMap<i32, SemanticExpression>,
        state: &mut PropagationState<'_>,
        folded: &mut i32,
    ) -> SemanticExpression {
        match &expression.kind {
            SemanticExpressionKind::Local { .. } => expression.clone(),
            SemanticExpressionKind::Field {
                key,
                receiver,
                is_static,
            } => {
                let new_receiver = Self::rewrite_write_through_receiver(
                    receiver.as_deref(),
                    available,
                    state,
                    folded,
                );
                SemanticExpression::new(
                    SemanticExpressionKind::Field {
                        key: key.clone(),
                        receiver: new_receiver,
                        is_static: *is_static,
                    },
                    expression.ty.clone(),
                    expression.evidence.clone(),
                )
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => SemanticExpression::new(
                SemanticExpressionKind::ArrayElement {
                    array: Arc::new(Self::rewrite_expression(array, available, state, folded)),
                    index: Arc::new(Self::rewrite_expression(index, available, state, folded)),
                    second: second.as_ref().map(|trailing| {
                        Arc::new(Self::rewrite_expression(trailing, available, state, folded))
                    }),
                    extra_indices: Self::rewrite_slice(extra_indices, available, state, folded),
                },
                expression.ty.clone(),
                expression.evidence.clone(),
            ),
            _ => Self::rewrite_expression(expression, available, state, folded),
        }
    }

    fn rewrite_slice(
        expressions: &Arc<[SemanticExpression]>,
        available: &HashMap<i32, SemanticExpression>,
        state: &mut PropagationState<'_>,
        folded: &mut i32,
    ) -> Arc<[SemanticExpression]> {
        if expressions.is_empty() {
            return expressions.clone();
        }
        let rewritten: Vec<SemanticExpression> = expressions
            .iter()
            .map(|expression| Self::rewrite_expression(expression, available, state, folded))
            .collect();
        Arc::from(rewritten)
    }

    fn rewrite_expression(
        expression: &SemanticExpression,
        available: &HashMap<i32, SemanticExpression>,
        state: &mut PropagationState<'_>,
        folded: &mut i32,
    ) -> SemanticExpression {
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && (state.allowed.is_none() || state.allowed.as_ref().expect("checked").contains(id))
            && let Some(field) = available.get(id).cloned()
        {
            *folded += 1;
            if let Some(replaced) = &mut state.replaced {
                *replaced.entry(*id).or_insert(0) += 1;
            }

            // 局部只是寄存器宽度（整数、符号未定）时留字段自己的类型：`x8 = arr.Length`（ldrsw 进 x，局部是 i64）
            // 或 `x8 = prop.DefaultValueHandling`（ldr 进 x，字段是 Nullable<T> 等值类型 / 枚举 / 引用 / 浮点）
            // 代回去仍是字段本身的元数据声明类型，不能被未定符号的原始寄存器宽度覆盖（否则 Nullable/Color32 的移位切片折叠看不见值类型）。
            // 局部带着无符号（无符号比较给的）时照旧随局部：比较的有无符号靠操作数类型表达。
            // 局部没定型（Unknown）时它什么也没说，字段的声明类型才是事实：bool 字段 `toggle` 代回去成了 Unknown，
            // `!lTDescr.toggle` 就写不出来（LeanTween.isTweening）。
            let held_unknown_width: Option<i32> = match &expression.ty {
                TypeConstraint::Integer {
                    width,
                    signedness: Signedness::Unknown,
                    ..
                } => Some(*width),
                _ => None,
            };
            let keep_field_type = matches!(expression.ty, TypeConstraint::Unknown { .. })
                || held_unknown_width.is_some_and(|held| {
                    matches!(&field.ty, TypeConstraint::Integer { width: stored, .. } if *stored != held)
                        || matches!(
                            field.ty,
                            TypeConstraint::ManagedValue { .. }
                                | TypeConstraint::Enum { .. }
                                | TypeConstraint::ManagedReference { .. }
                                | TypeConstraint::Float { .. }
                        )
                })
                || matches!(
                    (&expression.ty, &field.ty),
                    (
                        TypeConstraint::ManagedValue { ty: local_value, .. },
                        TypeConstraint::ManagedValue { ty: field_value, .. },
                    ) if !TypeKey::same_definition(local_value, field_value)
                );
            let mut rewritten = field;
            rewritten.ty = if keep_field_type {
                rewritten.ty.clone()
            } else {
                expression.ty.clone()
            };
            rewritten.evidence = expression.evidence.union(&rewritten.evidence.clone());
            // 注：上面 union 的右项在覆写前求值，语义同 C# 的 `local.Evidence.Union(field.Evidence)`。
            return rewritten;
        }

        match &expression.kind {
            SemanticExpressionKind::Call { .. } => {
                let mut owned = expression.clone();
                let (receiver, structure_return) = match &owned.kind {
                    SemanticExpressionKind::Call {
                        receiver,
                        structure_return,
                        ..
                    } => (receiver.clone(), structure_return.clone()),
                    _ => unreachable!("matched Call above"),
                };
                let new_receiver =
                    Self::rewrite_call_receiver(receiver.as_deref(), available, state, folded);
                let new_arguments =
                    Self::rewrite_call_arguments(expression, available, state, folded);
                let new_structure = structure_return
                    .as_ref()
                    .map(|sret| Arc::new(Self::rewrite_expression(sret, available, state, folded)));
                if let SemanticExpressionKind::Call {
                    receiver,
                    arguments,
                    structure_return,
                    ..
                } = &mut owned.kind
                {
                    *receiver = new_receiver;
                    *arguments = new_arguments;
                    *structure_return = new_structure;
                }
                owned
            }
            SemanticExpressionKind::Field { .. } => {
                Self::rewrite_field_access(expression, available, state, folded)
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                let new_left = Self::rewrite_operand(left, expression, available, state, folded);
                let new_right = Self::rewrite_operand(right, expression, available, state, folded);
                let mut owned = expression.clone();
                if let SemanticExpressionKind::Binary { left, right, .. } = &mut owned.kind {
                    *left = Arc::new(new_left);
                    *right = Arc::new(new_right);
                }
                owned
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                let new_operand = Self::rewrite_expression(operand, available, state, folded);
                let mut owned = expression.clone();
                if let SemanticExpressionKind::Unary { operand, .. } = &mut owned.kind {
                    *operand = Arc::new(new_operand);
                }
                owned
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                let new_arguments = Self::rewrite_slice(arguments, available, state, folded);
                let mut owned = expression.clone();
                if let SemanticExpressionKind::NewObject { arguments, .. } = &mut owned.kind {
                    *arguments = new_arguments;
                }
                owned
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                let new_arguments = Self::rewrite_slice(arguments, available, state, folded);
                let mut owned = expression.clone();
                if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &mut owned.kind
                {
                    *arguments = new_arguments;
                }
                owned
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => {
                let new_array = Self::rewrite_expression(array, available, state, folded);
                let new_index = Self::rewrite_expression(index, available, state, folded);
                let new_second = second.as_ref().map(|trailing| {
                    Arc::new(Self::rewrite_expression(trailing, available, state, folded))
                });
                let new_extra = Self::rewrite_slice(extra_indices, available, state, folded);
                let mut owned = expression.clone();
                if let SemanticExpressionKind::ArrayElement {
                    array,
                    index,
                    second,
                    extra_indices,
                } = &mut owned.kind
                {
                    *array = Arc::new(new_array);
                    *index = Arc::new(new_index);
                    *second = new_second;
                    *extra_indices = new_extra;
                }
                owned
            }
            _ => expression.clone(),
        }
    }

    /// 改写成员读 `nested.Receiver.F`：若接收者局部带着寄存器复用残留的旧结构体类型（如 `v1:Vector2 = sample.color:Color`），
    /// 早先按旧类型投出的成员（`Vector2.y`@4）在代回真实字段 `sample.color:Color` 时必须按同一字节偏移重投影到真实宿主
    /// （`Color.g`@4）；若真实宿主上该偏移没有同型成员则不代换，绝不生成不存在的 `Color.y`。
    fn rewrite_field_access(
        nested: &SemanticExpression,
        available: &HashMap<i32, SemanticExpression>,
        state: &mut PropagationState<'_>,
        folded: &mut i32,
    ) -> SemanticExpression {
        let (key, receiver, is_static) = match field_parts(nested) {
            Some(parts) => parts,
            None => return nested.clone(),
        };
        let Some(receiver_expr) = receiver.as_ref() else {
            return nested.clone();
        };

        let reprojection: Option<Option<SemanticExpression>> = if !is_static
            && let SemanticExpressionKind::Local { id, .. } = &receiver_expr.kind
            && (state.allowed.is_none() || state.allowed.as_ref().expect("checked").contains(id))
            && let Some(replacement) = available.get(id).cloned()
            && let TypeConstraint::ManagedValue {
                ty: actual_owner, ..
            } = &replacement.ty
            && !TypeKey::same_definition(actual_owner, &key.declaring_type)
        {
            let actual_owner = actual_owner.clone();
            let lookup = state.lookup;
            let context = state.context.clone();
            let member = lookup
                .and_then(|lookup_ref| lookup_ref.instance_field_offset(&key))
                .and_then(|byte_offset| {
                    lookup.and_then(|lookup_ref| {
                        lookup_ref.find_instance_field(&actual_owner, byte_offset, Some(&context))
                    })
                })
                .filter(|actual_member| {
                    TypeConstraintShape::same(Some(&actual_member.ty), Some(&nested.ty))
                });
            match member {
                Some(actual_member) => {
                    let rewritten_receiver =
                        Self::rewrite_expression(receiver_expr, available, state, folded);
                    Some(Some(field_expr_owned(
                        actual_member.key.clone(),
                        Some(Arc::new(rewritten_receiver)),
                        false,
                        actual_member.ty.clone(),
                        nested.evidence.clone(),
                    )))
                }
                None => Some(None),
            }
        } else {
            None
        };
        if let Some(outcome) = reprojection {
            return outcome.unwrap_or_else(|| nested.clone());
        }

        let _ = key;
        let new_receiver = Self::rewrite_expression(receiver_expr, available, state, folded);
        let mut owned = nested.clone();
        if let SemanticExpressionKind::Field { receiver, .. } = &mut owned.kind {
            *receiver = Some(Arc::new(new_receiver));
        }
        owned
    }

    /// 64 位整数运算的操作数上，代回的字段读随局部的寄存器宽度：那次 ldrsw 加载本来就是 64 位操作数，运算仍是同宽的 64 位；
    /// 留字段的 int 类型就成了「int 操作数、long 结果」的混合节点，写出来是 `array[(long)(array.Length - 1)]`。
    /// 比较、截断、直接使用的位置照旧留字段自己的类型。
    fn rewrite_operand(
        operand: &SemanticExpression,
        parent: &SemanticExpression,
        available: &HashMap<i32, SemanticExpression>,
        state: &mut PropagationState<'_>,
        folded: &mut i32,
    ) -> SemanticExpression {
        let rewritten = Self::rewrite_expression(operand, available, state, folded);
        let is_wide_parent = matches!(&parent.ty, TypeConstraint::Integer { width: 64, .. });
        let operand_is_wide_local = matches!(&operand.kind, SemanticExpressionKind::Local { .. })
            && matches!(&operand.ty, TypeConstraint::Integer { width: 64, .. });
        let rewritten_is_narrow_field =
            matches!(&rewritten.kind, SemanticExpressionKind::Field { .. })
                && matches!(
                    &rewritten.ty,
                    TypeConstraint::Integer { width, .. } if *width < 64
                );
        if is_wide_parent && operand_is_wide_local && rewritten_is_narrow_field {
            let mut widened = rewritten;
            widened.ty = operand.ty.clone();
            widened
        } else {
            rewritten
        }
    }

    fn record(statement: &SemanticStatement, available: &mut HashMap<i32, SemanticExpression>) {
        // `e = e.NextInAEL` 之后 e 已经不是读字段时的那颗接收者，这份拷贝不成立。
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return;
        };
        let SemanticExpressionKind::Local { id: local_id, .. } = &target.kind else {
            return;
        };
        let Some((_, field_receiver, _)) = field_parts(value) else {
            return;
        };
        if !Self::is_pure_receiver(field_receiver.as_deref())
            || same_receiver(field_receiver.as_deref(), Some(&**target))
        {
            return;
        }
        available.insert(*local_id, (**value).clone());
    }

    fn rewrite_call_receiver(
        receiver: Option<&SemanticExpression>,
        available: &HashMap<i32, SemanticExpression>,
        state: &mut PropagationState<'_>,
        folded: &mut i32,
    ) -> Option<Arc<SemanticExpression>> {
        if let Some(local) = receiver
            && let SemanticExpressionKind::Local { id, .. } = &local.kind
            && let Some(field) = available.get(id)
            && !Self::is_reference_copy(field)
        {
            return Some(Arc::new(local.clone()));
        }
        receiver.map(|expr| Arc::new(Self::rewrite_expression(expr, available, state, folded)))
    }

    fn rewrite_call_arguments(
        call: &SemanticExpression,
        available: &HashMap<i32, SemanticExpression>,
        state: &mut PropagationState<'_>,
        folded: &mut i32,
    ) -> Arc<[SemanticExpression]> {
        let SemanticExpressionKind::Call { arguments, .. } = &call.kind else {
            return Arc::from(Vec::<SemanticExpression>::new());
        };
        if arguments.is_empty() {
            return arguments.clone();
        }
        let resolved = Self::resolved_parameter_types(call, state.lookup);
        let mut builder: Vec<SemanticExpression> = Vec::with_capacity(arguments.len());
        for (index, argument) in arguments.iter().enumerate() {
            if let Some(direction) = Self::by_ref_direction(index, resolved.as_deref())
                && let SemanticExpressionKind::Local { id, .. } = &argument.kind
                && let Some(field) = available.get(id)
                && (matches!(direction, ByRefDirection::Out)
                    || !Self::is_reference_copy(field))
            {
                builder.push(argument.clone());
                continue;
            }
            builder.push(Self::rewrite_expression(argument, available, state, folded));
        }
        Arc::from(builder)
    }

    fn rewrite_write_through_receiver(
        receiver: Option<&SemanticExpression>,
        available: &HashMap<i32, SemanticExpression>,
        state: &mut PropagationState<'_>,
        folded: &mut i32,
    ) -> Option<Arc<SemanticExpression>> {
        if let Some(root) = Self::storage_root(receiver)
            && let SemanticExpressionKind::Local { id, .. } = &root.kind
            && let Some(field) = available.get(id)
            && !Self::is_reference_copy(field)
        {
            return receiver.map(|expr| Arc::new(expr.clone()));
        }
        receiver.map(|expr| Arc::new(Self::rewrite_expression(expr, available, state, folded)))
    }

    /// 写入落在哪颗值的存储里：沿值类型字段链往上找到根；引用字段指向别的对象，到它为止。
    /// 只看直接接收者时 `t.m_Extents.y = …` 的根 t 不算被写：t 是 `shard.bnd` 的值类型拷贝，写被代成了
    /// `shard.bnd.m_Extents.y = …`，写拷贝成了写原对象（g3 RFCluster.GetClusterBound）。根留着，这颗拷贝就有一处读代不回字段，
    /// 按全代或全不代整颗留下。
    fn storage_root(receiver: Option<&SemanticExpression>) -> Option<SemanticExpression> {
        let mut current = receiver.cloned();
        while let Some(expr) = &current {
            match &expr.kind {
                SemanticExpressionKind::Field {
                    receiver: Some(owner),
                    ..
                } if matches!(expr.ty, TypeConstraint::ManagedValue { .. }) => {
                    current = Some((**owner).clone());
                }
                _ => break,
            }
        }
        current
    }

    /// 调用还没带上形参表时（具名调用的签名要到后面的趟才补），按方法键向 lookup 问一次：
    /// `out`/`ref` 实参必须认出来，否则 `t = String.Empty; TryGetValue(key, out t)` 会把局部代成
    /// `out string.Empty`（写不出来的码）。
    fn resolved_parameter_types(
        call: &SemanticExpression,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<Arc<[TypeConstraint]>> {
        let SemanticExpressionKind::Call {
            method,
            parameter_types,
            usage_instance,
            ..
        } = &call.kind
        else {
            return None;
        };
        if !parameter_types.is_empty() {
            return Some(parameter_types.clone());
        }
        let lookup = lookup?;
        let instance = usage_instance.clone().or_else(|| method.clone())?;
        lookup
            .method_parameter_types(&instance)
            .or_else(|| lookup.method_parameter_types_in_scope(&instance))
    }

    fn by_ref_direction(
        index: usize,
        resolved: Option<&[TypeConstraint]>,
    ) -> Option<ByRefDirection> {
        let types = resolved?;
        match types.get(index) {
            Some(TypeConstraint::ManagedByRef { direction, .. }) => Some(*direction),
            _ => None,
        }
    }

    /// 引用类型拷贝和字段指向同一对象，经它写入/调用就是在写那个字段。
    /// 值类型拷贝是一份独立的值，`t.x = …` / `t.Normalize()` 不能换成字段。
    fn is_reference_copy(field: &SemanticExpression) -> bool {
        matches!(field.ty, TypeConstraint::ManagedReference { .. })
    }

    fn is_pure_receiver(receiver: Option<&SemanticExpression>) -> bool {
        match receiver {
            None => true,
            Some(expr) => matches!(
                expr.kind,
                SemanticExpressionKind::Parameter { .. } | SemanticExpressionKind::Local { .. }
            ),
        }
    }

    #[allow(dead_code)]
    fn is_machine_call(call: &SemanticExpression) -> bool {
        call.evidence.items().iter().any(|item| {
            item.source_kind == EvidenceSourceKind::Instruction
                && item.rule_id.as_ref() == "arm64.lift.call"
        })
    }

    fn kill(
        statement: &SemanticStatement,
        available: &mut HashMap<i32, SemanticExpression>,
        is_instance: bool,
        lookup: Option<&dyn IInstanceFieldLookup>,
        escaped_locals: &HashSet<i32>,
    ) {
        // yield return / await 是挂起点：挂起期间别的代码照常运行，任何字段都可能被改。
        let has_suspension = SemanticExpressionWalk::all_statement(statement)
            .iter()
            .any(|item| {
                matches!(item.kind, SemanticExpressionKind::Await { .. })
                    || matches!(
                        &item.kind,
                        SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                            if name.as_ref() == "yield.return"
                    )
            });
        if has_suspension {
            available.clear();
            return;
        }

        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                if matches!(target.kind, SemanticExpressionKind::Local { .. }) {
                    if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                        available.remove(id);
                    }
                    Self::kill_receiver(available, target);
                } else if matches!(target.kind, SemanticExpressionKind::Parameter { .. }) {
                    Self::kill_receiver(available, target);
                } else if matches!(target.kind, SemanticExpressionKind::Field { .. }) {
                    Self::kill_field(available, target, value, lookup, escaped_locals);
                    if let Some(receiver) =
                        field_parts(target).and_then(|(_, receiver, _)| receiver)
                    {
                        Self::kill_value_copy_receiver(available, Some(&*receiver));
                    }
                } else if matches!(target.kind, SemanticExpressionKind::Dereference { .. }) {
                    // 经非托管指针写内存（*ptr = v）可能别名任意堆字段、静态字段、结构体 this 或取过地址的栈值。
                    available.clear();
                    return;
                }
            }
            SemanticStatementKind::StoreIntrinsic { .. } => {
                available.clear();
                return;
            }
            SemanticStatementKind::MemoryFence { .. } => {
                // 内存屏障之后其他线程可能已改写任何堆/静态字段，只保留独占栈值与只读不可变静态常量。
                Self::kill_non_stack_fields(available, lookup, escaped_locals);
                return;
            }
            _ => {}
        }

        // 遍历语句内所有被求值的子表达式（含嵌套在二元运算、条件分支、参数列表、返回值中的调用）：
        // 旧版仅检查顶层 assign.Value / Expression.Value，完全漏掉 `x = 1 + Foo()` 或 `if (Foo() != 0)` 的副作用！
        for node in SemanticExpressionWalk::evaluated_statement(statement) {
            if matches!(node.kind, SemanticExpressionKind::Call { .. }) {
                Self::kill_call(available, &node, is_instance, lookup, escaped_locals);
            } else if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &node.kind
                && name.starts_with("call.")
                && EvaluationEffects::writes_memory(&node)
            {
                // call.unknown / call.indirect 可能修改任意堆对象实例字段和静态字段，不能只作废静态字段！
                Self::kill_non_stack_fields(available, lookup, escaped_locals);
            }
        }
    }

    fn is_immutable_static_root(
        field: &SemanticExpression,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> bool {
        let _ = lookup;
        let mut current = field.clone();
        while let SemanticExpressionKind::Field {
            receiver: Some(receiver),
            is_static: false,
            ..
        } = &current.kind
        {
            current = (**receiver).clone();
        }

        let Some((root_key, _, true)) = field_parts(&current) else {
            return false;
        };

        if KnownVectorConstants::component(&root_key.declaring_type.name, &root_key.name, "x")
            .is_some()
        {
            return true;
        }

        if root_key.declaring_type.namespace.as_ref() == "UnityEngine"
            && matches!(
                root_key.declaring_type.name.as_ref(),
                "Quaternion" | "Color" | "Matrix4x4" | "Vector2Int" | "Vector3Int"
            )
            && matches!(
                root_key.name.as_ref(),
                "identity"
                    | "zero"
                    | "one"
                    | "white"
                    | "black"
                    | "red"
                    | "green"
                    | "blue"
                    | "clear"
                    | "gray"
                    | "grey"
                    | "yellow"
                    | "cyan"
                    | "magenta"
                    | "up"
                    | "down"
                    | "left"
                    | "right"
                    | "forward"
                    | "back"
            )
        {
            return true;
        }

        // NOTE(port): C# `lookup is IInitOnlyFieldLookup` 的向下转型在 Rust 无对应；改读 ambient 事实（见文件头注）。
        match current_init_only_fields() {
            Some(init_only) => init_only.is_init_only(&root_key) == Some(true),
            None => false,
        }
    }

    fn kill_non_stack_fields(
        available: &mut HashMap<i32, SemanticExpression>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        escaped_locals: &HashSet<i32>,
    ) {
        let ids: Vec<i32> = available.keys().copied().collect();
        for id in ids {
            let Some(entry) = available.get(&id).cloned() else {
                continue;
            };
            if Self::is_immutable_static_root(&entry, lookup) {
                continue;
            }
            let is_static = field_parts(&entry).is_some_and(|(_, _, is_static)| is_static);
            let receiver = field_parts(&entry).and_then(|(_, receiver, _)| receiver);
            if is_static || !Self::is_non_escaped_stack_value(receiver.as_deref(), escaped_locals) {
                available.remove(&id);
            }
        }
    }

    fn kill_static_fields(
        available: &mut HashMap<i32, SemanticExpression>,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) {
        let ids: Vec<i32> = available.keys().copied().collect();
        for id in ids {
            let Some(entry) = available.get(&id).cloned() else {
                continue;
            };
            let is_static = field_parts(&entry).is_some_and(|(_, _, is_static)| is_static);
            if is_static && !Self::is_immutable_static_root(&entry, lookup) {
                available.remove(&id);
            }
        }
    }

    fn kill_call(
        available: &mut HashMap<i32, SemanticExpression>,
        call: &SemanticExpression,
        is_instance: bool,
        lookup: Option<&dyn IInstanceFieldLookup>,
        escaped_locals: &HashSet<i32>,
    ) {
        // 纯数学库调用、只读引擎/列表取值器和内联字段取值器不会修改任何托管字段，绝不作废可用字段拷贝。
        let inlined_getter = matches!(
            &call.kind,
            SemanticExpressionKind::Call {
                inlined_accessor: InlinedAccessorKind::Getter,
                ..
            }
        );
        if KnownPureCalls::is_pure(call)
            || KnownPureCalls::is_pure_value_getter(call)
            || KnownPureCalls::is_read_only(call)
            || inlined_getter
        {
            return;
        }

        let (receiver, arguments) = match &call.kind {
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => (receiver.clone(), arguments.clone()),
            _ => return,
        };
        if Self::is_this(receiver.as_deref(), is_instance)
            || arguments
                .iter()
                .any(|argument| Self::is_this(Some(argument), is_instance))
        {
            Self::kill_this_fields(available);
        }

        Self::kill_static_fields(available, lookup);

        // 任意非纯调用（含虚派发、接口调用与合成调用，不限于带 arm64.lift.call 标签的直接 bl）：
        // 被调方能经任何别名引用修改堆对象实例字段，只保留独占且未逃逸的栈值类型局部/按值形参字段拷贝与不可变静态常量。
        Self::kill_non_stack_fields(available, lookup, escaped_locals);

        Self::kill_value_copy_receiver(available, receiver.as_deref());
        if let Some(parameter_types) = Self::resolved_parameter_types(call, lookup) {
            for (index, argument) in arguments.iter().enumerate() {
                if matches!(
                    parameter_types.get(index),
                    Some(TypeConstraint::ManagedByRef { .. })
                ) {
                    Self::kill_value_copy_receiver(available, Some(argument));
                    Self::kill_receiver(available, argument);
                }
            }
        }
    }

    /// 接收者局部 / 形参被重新赋值（或按引用交给被调方）：经它读出的字段拷贝不再是「它的那个字段」。拆网之后局部可以多次赋值，
    /// `t = e.WindDelta; e = e.NextInAEL; s += t` 把 t 代回去就读成了下一条边的字段（Cinemachine ClipperLib.SetWindingCount）。
    fn kill_receiver(
        available: &mut HashMap<i32, SemanticExpression>,
        overwritten: &SemanticExpression,
    ) {
        let ids: Vec<i32> = available.keys().copied().collect();
        for id in ids {
            let Some(entry_receiver) = available
                .get(&id)
                .and_then(|entry| field_parts(entry))
                .and_then(|(_, receiver, _)| receiver)
            else {
                continue;
            };
            if same_receiver(Some(&*entry_receiver), Some(overwritten)) {
                available.remove(&id);
            }
        }
    }

    fn kill_value_copy_receiver(
        available: &mut HashMap<i32, SemanticExpression>,
        receiver: Option<&SemanticExpression>,
    ) {
        if let Some(local) = receiver
            && let SemanticExpressionKind::Local { id, .. } = &local.kind
            && let Some(field) = available.get(id).cloned()
            && !Self::is_reference_copy(&field)
        {
            available.remove(id);
        }
    }

    /// 字段所在的那颗值在独占且未逃逸的栈上：接收者沿字段链往上都是值类型，根是未取地址的局部或按值传的形参。
    fn is_non_escaped_stack_value(
        receiver: Option<&SemanticExpression>,
        escaped_locals: &HashSet<i32>,
    ) -> bool {
        Self::non_escaped_stack_root(receiver, escaped_locals).is_some()
    }

    fn non_escaped_stack_root(
        receiver: Option<&SemanticExpression>,
        escaped_locals: &HashSet<i32>,
    ) -> Option<(bool, i32)> {
        let mut current = receiver;
        while let Some(expr) = current {
            match &expr.kind {
                SemanticExpressionKind::Field {
                    receiver: Some(owner),
                    ..
                } if matches!(expr.ty, TypeConstraint::ManagedValue { .. }) => {
                    current = Some(&**owner);
                }
                _ => break,
            }
        }

        let Some(root) = current else {
            return None;
        };
        if let SemanticExpressionKind::Local { id, .. } = &root.kind
            && matches!(root.ty, TypeConstraint::ManagedValue { .. })
            && !escaped_locals.contains(id)
        {
            return Some((true, *id));
        }

        if let SemanticExpressionKind::Parameter { index, .. } = &root.kind
            && matches!(root.ty, TypeConstraint::ManagedValue { .. })
            && *index >= 0
            && !ByRefParameterAccessFolding::is_by_ref(root)
        {
            return Some((false, *index));
        }

        None
    }

    fn is_this(expression: Option<&SemanticExpression>, is_instance: bool) -> bool {
        is_instance
            && matches!(
                expression,
                Some(SemanticExpression {
                    kind: SemanticExpressionKind::Parameter { index: -1, .. },
                    ..
                })
            )
    }

    fn kill_this_fields(available: &mut HashMap<i32, SemanticExpression>) {
        let ids: Vec<i32> = available.keys().copied().collect();
        for id in ids {
            let is_this_receiver = available
                .get(&id)
                .and_then(|entry| field_parts(entry))
                .is_some_and(|(_, receiver, _)| {
                    matches!(
                        receiver.as_deref(),
                        Some(SemanticExpression {
                            kind: SemanticExpressionKind::Parameter { index: -1, .. },
                            ..
                        })
                    )
                });
            if is_this_receiver {
                available.remove(&id);
            }
        }
    }

    /// 写一次字段：同名字段的拷贝不论接收者是谁都作废——两个不同的引用局部可能指着同一个对象
    /// （MultiplyCoinsScreen.HandleShowRV 的两次 `GameManager.Instance`：一份读 coinReward 存起来，
    /// 另一份把 coinReward 改掉，存起来的那份不能再代回字段读）。存进去的就是那个字段的当前值（它的一份还有效的拷贝，或直接读它）时不作废：
    /// 就算两边是同一个对象，写进去的也是它原来的值（SplineMesh.Channel.CopyTo：`v0 = this._clipFrom; target._clipFrom = v0;`
    /// 之后 v0 仍是 `this._clipFrom`）。
    /// 未逃逸的独占栈值类型局部/按值形参上的写与堆字段或其他不同栈值互不相交，不会互相别名。
    fn kill_field(
        available: &mut HashMap<i32, SemanticExpression>,
        stored: &SemanticExpression,
        value: &SemanticExpression,
        lookup: Option<&dyn IInstanceFieldLookup>,
        escaped_locals: &HashSet<i32>,
    ) {
        let source: Option<SemanticExpression> = match &value.kind {
            SemanticExpressionKind::Local { id, .. } => available.get(id).cloned(),
            SemanticExpressionKind::Field { .. } => Some(value.clone()),
            _ => None,
        };
        let (_, stored_receiver, stored_is_static) =
            field_parts(stored).expect("kill_field called on a Field target");
        let stored_stack_root = if stored_is_static {
            None
        } else {
            Self::non_escaped_stack_root(stored_receiver.as_deref(), escaped_locals)
        };
        let ids: Vec<i32> = available.keys().copied().collect();
        for id in ids {
            let Some(entry) = available.get(&id).cloned() else {
                continue;
            };
            let (_, entry_receiver, entry_is_static) =
                field_parts(&entry).expect("available entries are fields");
            let entry_stack_root = if entry_is_static {
                None
            } else {
                Self::non_escaped_stack_root(entry_receiver.as_deref(), escaped_locals)
            };
            if (stored_stack_root.is_some() || entry_stack_root.is_some())
                && stored_stack_root != entry_stack_root
            {
                continue;
            }

            if Self::overlaps(&entry, stored, lookup)
                && !source
                    .as_ref()
                    .is_some_and(|source_field| same_field(source_field, &entry))
            {
                available.remove(&id);
            }
        }
    }

    /// 这次写碰到这份拷贝的存储：同一个字段，或者一个是另一个的一部分。写 `this.position.x` 之后，先前读出来的整颗 `this.position` 也不能再代回去读
    /// （SplinePoint.SetPosition：`v = position; position.x = pos.x; delta = v - pos`），反过来写整颗也一样。
    /// 「同一个字段」按定义认，不按键相等：泛型实例的方法里同一个字段有两种拼法——降层按方法自己的写法记声明类型
    /// （`<Run>d__5<object>`），后面几趟按 metadata 的写法（`<Run>d__5`1`）。按键比的话这次写就「碰不到」那份拷贝，
    /// `awaiter = this.u__1; this.u__1 = default;` 的读被代到清零之后。
    fn overlaps(
        copy: &SemanticExpression,
        stored: &SemanticExpression,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> bool {
        // NOTE(port): C# `lookup ??= SemanticValueStability.CurrentInitOnlyFields.Value as IInstanceFieldLookup`；
        // Rust ambient 槽用 `current_instance_fields()`，本地持有 Arc 保证借用存活于本函数内。
        let ambient = if lookup.is_none() {
            current_instance_fields()
        } else {
            None
        };
        let effective: Option<&dyn IInstanceFieldLookup> = lookup.or_else(|| ambient.as_deref());

        fn containing_fields(field: &SemanticExpression) -> Vec<SemanticExpression> {
            // 这个字段，以及沿值类型接收者往上的外层字段（引用类型的接收者是另一个对象，写它的字段碰不到接收者那格）。
            let mut result = vec![field.clone()];
            let mut current = field.clone();
            while let SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } = &current.kind
            {
                if !matches!(receiver.ty, TypeConstraint::ManagedValue { .. }) {
                    break;
                }
                result.push((**receiver).clone());
                current = (**receiver).clone();
            }
            result
        }
        for left in containing_fields(copy) {
            let Some((left_key, _, left_static)) = field_parts(&left) else {
                continue;
            };
            for right in containing_fields(stored) {
                let Some((right_key, _, right_static)) = field_parts(&right) else {
                    continue;
                };
                if left_static != right_static {
                    continue;
                }

                if FieldKey::same_definition(&left_key, &right_key) {
                    return true;
                }

                // 显式布局联合体（[StructLayout(Explicit)] + [FieldOffset]）：不同字段名若字节区间重叠即互为别名。
                if !left_static
                    && let Some(lookup_ref) = effective
                    && TypeKey::same_definition(&left_key.declaring_type, &right_key.declaring_type)
                    && SemanticValueStability::fields_overlap_explicitly(
                        &left_key,
                        &right_key,
                        lookup_ref,
                        &left_key.declaring_type,
                    )
                {
                    return true;
                }
            }
        }

        false
    }

    fn predecessors(method: &SemanticMethod) -> HashMap<i32, Vec<(i32, bool)>> {
        let mut predecessors: HashMap<i32, Vec<(i32, bool)>> = method
            .blocks
            .iter()
            .map(|block| (block.id, Vec::new()))
            .collect();
        for block in &method.blocks {
            for successor in SemanticReachability::statement_successors(block) {
                if let Some(list) = predecessors.get_mut(&successor) {
                    list.push((block.id, false));
                }
            }
            for handler in block.exception_successors.iter().copied() {
                if let Some(list) = predecessors.get_mut(&handler) {
                    list.push((block.id, true));
                }
            }
        }
        predecessors
    }

    fn reverse_post_order(
        method: &SemanticMethod,
        blocks: &HashMap<i32, SemanticBlock>,
    ) -> Vec<i32> {
        let mut seen: HashSet<i32> = HashSet::new();
        let mut post: Vec<i32> = Vec::new();
        Self::rpo_walk(method.entry_block_id, blocks, &mut seen, &mut post);
        post.reverse();
        for block in &method.blocks {
            if seen.insert(block.id) {
                post.push(block.id);
            }
        }
        post
    }

    fn rpo_walk(
        id: i32,
        blocks: &HashMap<i32, SemanticBlock>,
        seen: &mut HashSet<i32>,
        post: &mut Vec<i32>,
    ) {
        if !seen.insert(id) {
            return;
        }
        let Some(block) = blocks.get(&id) else {
            return;
        };
        for successor in SemanticReachability::successors(block) {
            Self::rpo_walk(successor, blocks, seen, post);
        }
        post.push(id);
    }
}

fn field_expr_owned(
    key: FieldKey,
    receiver: Option<Arc<SemanticExpression>>,
    is_static: bool,
    ty: TypeConstraint,
    evidence: khymics_core::evidence::EvidenceSet,
) -> SemanticExpression {
    SemanticExpression::new(
        SemanticExpressionKind::Field {
            key,
            receiver,
            is_static,
        },
        ty,
        evidence,
    )
}
