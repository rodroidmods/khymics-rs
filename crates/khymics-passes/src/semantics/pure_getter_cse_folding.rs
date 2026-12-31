//! Port of `Khymics.Decompiler/Semantics/PureGetterCseFolding.cs`.

use std::cell::Cell;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::evidence::EvidenceSourceKind;
use khymics_core::ir::{
    InlinedAccessorKind, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::inlined_accessors::InlinedAccessorPurity;
use super::semantic_reachability::SemanticReachability;

#[derive(Clone, Debug)]
pub struct PureGetterCseFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// 冗余的纯 getter / 字段读的公共子表达式消除。
pub struct PureGetterCseFolding;

type ExprRef = Arc<SemanticExpression>;
type Available = IndexMap<AccessKey, SemanticExpression>;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ReceiverRef {
    kind: char,
    id: i32,
}

/// `site`：这次读出自哪几条机器指令。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct AccessKey {
    receiver: Option<ReceiverRef>,
    kind: Arc<str>,
    name: Arc<str>,
    site: Arc<str>,
}

impl PureGetterCseFolding {
    pub fn apply(method: SemanticMethod) -> PureGetterCseFoldingResult {
        let blocks: IndexMap<i32, SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b.clone())).collect();
        let predecessors = Self::predecessors(&method);
        let order = Self::reverse_post_order(&method);
        let mut available_at_exit: IndexMap<i32, Available> = IndexMap::new();
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let folded = Cell::new(0i32);
        for id in &order {
            let Some(block) = blocks.get(id) else {
                continue;
            };
            let mut available = Self::incoming(*id, &predecessors, &available_at_exit);
            let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            let mut changed = false;
            for statement in block.statements.iter() {
                let next = Self::rewrite_statement(statement, &available, &folded);
                changed |= next != *statement;
                Self::kill(&next, &mut available);
                Self::record(&next, &mut available);
                statements.push(next);
            }
            available_at_exit.insert(*id, available);
            if changed {
                rewritten.insert(
                    *id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        statements,
                        block.exception_successors.clone(),
                    ),
                );
            }
        }
        let folded = folded.get();
        if folded == 0 {
            PureGetterCseFoldingResult { method, folded: 0 }
        } else {
            PureGetterCseFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded,
            }
        }
    }

    /// 表达式出自哪几条机器指令；没有指令证据无从判断，不并。
    fn site_of(expression: &SemanticExpression) -> Option<String> {
        let mut sites: Vec<u64> = expression
            .evidence
            .items()
            .iter()
            .filter(|item| item.source_kind == EvidenceSourceKind::Instruction)
            .filter_map(|item| item.address_start)
            .collect();
        sites.sort();
        sites.dedup();
        if sites.is_empty() {
            None
        } else {
            Some(
                sites
                    .iter()
                    .map(|site| site.to_string())
                    .collect::<Vec<_>>()
                    .join(","),
            )
        }
    }

    fn incoming(
        block: i32,
        predecessors: &IndexMap<i32, Vec<i32>>,
        exits: &IndexMap<i32, Available>,
    ) -> Available {
        let Some(incoming) = predecessors.get(&block) else {
            return Available::new();
        };
        if incoming.is_empty() {
            return Available::new();
        }
        let mut merged: Option<Available> = None;
        for predecessor in incoming {
            let Some(available) = exits.get(predecessor) else {
                return Available::new();
            };
            if let Some(merged) = &mut merged {
                let keys: Vec<AccessKey> = merged.keys().cloned().collect();
                for key in keys {
                    let same = available.get(&key).is_some_and(|other| {
                        Self::local_id(other) == Self::local_id(&merged[&key])
                    });
                    if !same {
                        merged.shift_remove(&key);
                    }
                }
            } else {
                merged = Some(available.clone());
            }
        }
        merged.unwrap_or_default()
    }

    fn local_id(expression: &SemanticExpression) -> Option<i32> {
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => None,
        }
    }

    fn rewrite_statement(
        statement: &SemanticStatement,
        available: &Available,
        folded: &Cell<i32>,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    // 赋值目标是写入：字段/元素本身不能收成读出来的局部，接收者那侧仍可 CSE。
                    target: Self::rewrite_write_target(target, available, folded),
                    value: Self::rewrite(value, available, folded),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Expression { value } => SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: Self::rewrite(value, available, folded),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Return { value: Some(value) } => SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: Some(Self::rewrite(value, available, folded)),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => SemanticStatement {
                kind: SemanticStatementKind::Throw {
                    value: Self::rewrite(value, available, folded),
                    runtime_raised: *runtime_raised,
                    is_rethrow: *is_rethrow,
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => SemanticStatement {
                kind: SemanticStatementKind::ConditionalBranch {
                    condition: Self::rewrite(condition, available, folded),
                    true_block: *true_block,
                    false_block: *false_block,
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                value_count,
                zero_from,
            } => SemanticStatement {
                kind: SemanticStatementKind::StoreIntrinsic {
                    name: name.clone(),
                    arguments: Self::rewrite_arguments(arguments, available, folded),
                    access_width: *access_width,
                    value_count: *value_count,
                    zero_from: *zero_from,
                },
                evidence: statement.evidence.clone(),
            },
            _ => statement.clone(),
        }
    }

    fn rewrite_write_target(
        expression: &ExprRef,
        available: &Available,
        folded: &Cell<i32>,
    ) -> ExprRef {
        match &expression.kind {
            SemanticExpressionKind::Field {
                key,
                receiver,
                is_static,
            } => {
                let next_receiver = receiver.as_ref().map(|receiver| {
                    if matches!(receiver.ty, TypeConstraint::ManagedValue { .. }) {
                        // 值类型字段写目标的接收者本身也是左值，绝不能替换成读出的副本。
                        Self::rewrite_write_target(receiver, available, folded)
                    } else {
                        Self::rewrite(receiver, available, folded)
                    }
                });
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Field {
                        key: key.clone(),
                        receiver: next_receiver,
                        is_static: *is_static,
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::ArrayElement {
                    array: Self::rewrite(array, available, folded),
                    index: Self::rewrite(index, available, folded),
                    second: second.as_ref().map(|s| Self::rewrite(s, available, folded)),
                    extra_indices: extra_indices.clone(),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            _ => expression.clone(),
        }
    }

    fn rewrite_arguments(
        expressions: &Arc<[SemanticExpression]>,
        available: &Available,
        folded: &Cell<i32>,
    ) -> Arc<[SemanticExpression]> {
        if expressions.is_empty() {
            return expressions.clone();
        }
        Arc::from(
            expressions
                .iter()
                .map(|e| (*Self::rewrite(&Arc::new(e.clone()), available, folded)).clone())
                .collect::<Vec<_>>(),
        )
    }

    fn rewrite(expression: &ExprRef, available: &Available, folded: &Cell<i32>) -> ExprRef {
        let current = match &expression.kind {
            SemanticExpressionKind::Call { .. } => Self::with_call_children(
                expression,
                Self::rewrite_receiver(expression, available, folded),
                Self::rewrite_call_arguments(expression, available, folded),
            ),
            SemanticExpressionKind::Field {
                key,
                receiver,
                is_static,
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: key.clone(),
                    receiver: receiver
                        .as_ref()
                        .map(|r| Self::rewrite(r, available, folded)),
                    is_static: *is_static,
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: Self::rewrite(left, available, folded),
                    right: Self::rewrite(right, available, folded),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            SemanticExpressionKind::Unary { operator, operand } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: operator.clone(),
                    operand: Self::rewrite(operand, available, folded),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            SemanticExpressionKind::RuntimeIntrinsic { operation: _,
                name,
                arguments,
                access,
                is_slot_address,
                access_width,
                structure_return,
                calls_resolved_method,
                float_registers,
                argument_registers,
                usage_method,
                usage_field,
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: name.clone(),
                    arguments: Self::rewrite_arguments(arguments, available, folded),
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
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::ArrayElement {
                    array: Self::rewrite(array, available, folded),
                    index: Self::rewrite(index, available, folded),
                    second: second.as_ref().map(|s| Self::rewrite(s, available, folded)),
                    extra_indices: extra_indices.clone(),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                parameter_types,
                members,
                collection_items,
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::NewObject {
                    object_type: object_type.clone(),
                    arguments: Self::rewrite_arguments(arguments, available, folded),
                    parameter_types: parameter_types.clone(),
                    members: members.clone(),
                    collection_items: collection_items.clone(),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            _ => expression.clone(),
        };

        let Some(key) = Self::try_key(&current, false) else {
            return current;
        };
        let Some(reused) = available.get(&key) else {
            return current;
        };
        folded.set(folded.get() + 1);
        Arc::new(SemanticExpression {
            kind: reused.kind.clone(),
            ty: current.ty.clone(),
            evidence: current.evidence.union(&reused.evidence),
        })
    }

    fn rewrite_receiver(
        expression: &ExprRef,
        available: &Available,
        folded: &Cell<i32>,
    ) -> Option<ExprRef> {
        match &expression.kind {
            SemanticExpressionKind::Call { receiver, .. } => receiver
                .as_ref()
                .map(|r| Self::rewrite(r, available, folded)),
            _ => None,
        }
    }

    fn rewrite_call_arguments(
        expression: &ExprRef,
        available: &Available,
        folded: &Cell<i32>,
    ) -> Arc<[SemanticExpression]> {
        match &expression.kind {
            SemanticExpressionKind::Call { arguments, .. } => {
                Self::rewrite_arguments(arguments, available, folded)
            }
            _ => Arc::from(Vec::<SemanticExpression>::new()),
        }
    }

    fn record(statement: &SemanticStatement, available: &mut Available) {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return;
        };
        let SemanticExpressionKind::Local { id: local_id, .. } = &target.kind else {
            return;
        };
        let Some(key) = Self::try_key(value, false) else {
            return;
        };
        // `x0 = x0.level` 之后 x0 已经不是原来那个接收者。
        if matches!(&key.receiver, Some(ReceiverRef { kind: 'l', id }) if *id == *local_id) {
            return;
        }
        available.entry(key).or_insert_with(|| (**target).clone());
    }

    fn kill(statement: &SemanticStatement, available: &mut Available) {
        // await 是挂起点：之前读过的 getter / 字段都可能换了值。
        if SemanticExpressionWalk::all_statement(statement)
            .iter()
            .any(|node| matches!(node.kind, SemanticExpressionKind::Await { .. }))
        {
            available.clear();
            return;
        }
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                match &target.kind {
                    SemanticExpressionKind::Local { id, .. } => Self::kill_local(available, *id),
                    SemanticExpressionKind::Parameter { index, .. } => {
                        Self::kill_parameter(available, *index)
                    }
                    SemanticExpressionKind::Field { receiver, .. } => {
                        if let Some(stored) = Self::try_key_field(target, true) {
                            Self::kill_access(available, &stored);
                        }
                        // 写值类型子字段同步改变整颗外层结构体字段，沿接收者链一并作废。
                        let mut parent_receiver = receiver.clone();
                        while let Some(parent) = parent_receiver.clone() {
                            let SemanticExpressionKind::Field {
                                receiver: next,
                                ..
                            } = &parent.kind
                            else {
                                break;
                            };
                            if !matches!(parent.ty, TypeConstraint::ManagedValue { .. }) {
                                break;
                            }
                            if let Some(parent_key) = Self::try_key_field(&parent, true) {
                                Self::kill_access(available, &parent_key);
                            }
                            parent_receiver = next.clone();
                        }
                        if let Some(parent) = &parent_receiver
                            && matches!(parent.ty, TypeConstraint::ManagedValue { .. })
                            && let SemanticExpressionKind::Local { id, .. } = &parent.kind
                        {
                            Self::kill_local(available, *id);
                        }
                    }
                    _ => {}
                }
                // 扫描右值中所有嵌套调用，防止 `x = 1 + Mutate()` 逃过失效。
                let nodes = SemanticExpressionWalk::all(Some(value));
                if nodes.iter().any(|n| {
                    matches!(&n.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.starts_with("call."))
                        || matches!(n.kind, SemanticExpressionKind::NewObject { .. } | SemanticExpressionKind::NewArray { .. })
                }) {
                    available.clear();
                    return;
                }
                for nested_call in nodes.iter().filter(|n| matches!(n.kind, SemanticExpressionKind::Call { .. })) {
                    if !Self::is_known_side_effect_free_getter(nested_call) {
                        Self::kill_call(available);
                    }
                }
                if matches!(target.kind, SemanticExpressionKind::Dereference { .. } | SemanticExpressionKind::ArrayElement { .. }) {
                    available.clear();
                }
            }
            SemanticStatementKind::MemoryFence { .. } => available.clear(),
            SemanticStatementKind::StoreIntrinsic { .. } => available.clear(),
            SemanticStatementKind::Expression { value }
                if matches!(value.kind, SemanticExpressionKind::Call { .. })
                    && !Self::is_known_side_effect_free_getter(value) =>
            {
                // 内联访问器写就是一次字段写：先作废字段键，再按普通调用收一遍。
                if let SemanticExpressionKind::Call {
                    inlined_accessor: InlinedAccessorKind::Setter,
                    inlined_field: Some(written),
                    receiver,
                    ..
                } = &value.kind
                    && let Some(owner) = Self::receiver_of(receiver.as_deref())
                {
                    Self::kill_access(
                        available,
                        &AccessKey {
                            receiver: Some(owner),
                            kind: Arc::from("field"),
                            name: written.name.clone(),
                            site: Arc::from(""),
                        },
                    );
                }
                Self::kill_call(available);
            }
            _ => {
                if SemanticExpressionWalk::all_statement(statement).iter().any(|n| {
                    matches!(&n.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.starts_with("call."))
                        || (matches!(n.kind, SemanticExpressionKind::Call { .. })
                            && !Self::is_known_side_effect_free_getter(n))
                }) {
                    available.clear();
                }
            }
        }
    }

    fn kill_access(available: &mut Available, written: &AccessKey) {
        let keys: Vec<AccessKey> = available.keys().cloned().collect();
        for key in keys {
            if (key.kind == written.kind && key.name == written.name) || key.kind.as_ref() == "get"
            {
                available.shift_remove(&key);
            }
        }
    }

    fn kill_call(available: &mut Available) {
        // 非纯调用可能经由任何别名修改任意托管堆状态。
        available.clear();
    }

    fn kill_parameter(available: &mut Available, index: i32) {
        let keys: Vec<AccessKey> = available.keys().cloned().collect();
        for key in keys {
            if matches!(&key.receiver, Some(ReceiverRef { kind: 'p', id }) if *id == index) {
                available.shift_remove(&key);
            }
        }
    }

    fn kill_local(available: &mut Available, local: i32) {
        let keys: Vec<AccessKey> = available.keys().cloned().collect();
        for key in keys {
            let value_local = Self::local_id(&available[&key]);
            if matches!(&key.receiver, Some(ReceiverRef { kind: 'l', id }) if *id == local)
                || value_local == Some(local)
            {
                available.shift_remove(&key);
            }
        }
    }

    fn try_key(expression: &SemanticExpression, written: bool) -> Option<AccessKey> {
        // 写入目标只用来作废同名的读，不看出处。
        let site = if written {
            Some(String::new())
        } else {
            Self::site_of(expression)
        }?;
        Self::try_key_at_site(expression, &site)
    }

    fn try_key_field(expression: &SemanticExpression, written: bool) -> Option<AccessKey> {
        let _ = written;
        // Field-target keys carry an empty site (written reads don't check provenance)
        // when used for kills; provenance-checked keys come from `try_key`.
        let site = String::new();
        Self::try_key_at_site(expression, &site)
    }

    fn try_key_at_site(expression: &SemanticExpression, site: &str) -> Option<AccessKey> {
        match &expression.kind {
            // 内联访问器读就是那次字段读：和同一字段的 Field 读共用一把键。
            SemanticExpressionKind::Call {
                inlined_field: Some(field),
                receiver,
                ..
            } if InlinedAccessorPurity::is_pure_load(expression) => {
                Self::receiver_of(receiver.as_deref()).map(|receiver| AccessKey {
                    receiver: Some(receiver),
                    kind: Arc::from("field"),
                    name: field.name.clone(),
                    site: Arc::from(site),
                })
            }
            SemanticExpressionKind::Call { receiver, .. } if Self::is_pure_getter(expression) => {
                if receiver.is_none() {
                    Some(AccessKey {
                        receiver: None,
                        kind: Arc::from("get"),
                        name: Arc::from(Self::static_getter_key(expression).as_str()),
                        site: Arc::from(site),
                    })
                } else {
                    Self::receiver_of(receiver.as_deref()).map(|receiver| AccessKey {
                        receiver: Some(receiver),
                        kind: Arc::from("get"),
                        name: Arc::from(Self::getter_name(expression).as_str()),
                        site: Arc::from(site),
                    })
                }
            }
            SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                ..
            } => Self::receiver_of(Some(receiver)).map(|id| AccessKey {
                receiver: Some(id),
                kind: Arc::from("field"),
                name: key.name.clone(),
                site: Arc::from(site),
            }),
            SemanticExpressionKind::Field {
                key,
                receiver: None,
                ..
            } => Some(AccessKey {
                receiver: None,
                kind: Arc::from("field"),
                name: Arc::from(format!("{}.{}", key.declaring_type.name, key.name).as_str()),
                site: Arc::from(site),
            }),
            _ => None,
        }
    }

    fn is_pure_getter(call: &SemanticExpression) -> bool {
        InlinedAccessorPurity::is_pure_load(call)
            || (matches!(&call.kind, SemanticExpressionKind::Call { arguments, .. } if arguments.is_empty())
                && Self::getter_name(call).starts_with("get_"))
    }

    /// 已知绝无写入副作用的只读属性（Kill 判断调用是否可能破坏先前缓存）。
    fn is_known_side_effect_free_getter(call: &SemanticExpression) -> bool {
        if InlinedAccessorPurity::is_pure_load(call)
            || InlinedAccessorPurity::is_pure_static_load(call)
        {
            return true;
        }
        let SemanticExpressionKind::Call {
            method, arguments, ..
        } = &call.kind
        else {
            return false;
        };
        if !arguments.is_empty() {
            return false;
        }
        let name = Self::getter_name(call);
        if !name.starts_with("get_") {
            return false;
        }
        let Some(owner) = method.as_ref().map(|m| &m.declaring_type) else {
            return false;
        };
        if owner.namespace.as_ref() == "UnityEngine"
            && matches!(
                owner.name.as_ref(),
                "Transform"
                    | "RectTransform"
                    | "Vector2"
                    | "Vector3"
                    | "Vector4"
                    | "Quaternion"
                    | "Color"
                    | "Color32"
                    | "Rect"
                    | "Bounds"
                    | "Ray"
                    | "Ray2D"
                    | "Matrix4x4"
            )
        {
            return true;
        }
        (owner.namespace.as_ref() == "System" || owner.namespace.starts_with("System.Collections"))
            && matches!(
                name.as_str(),
                "get_Count"
                    | "get_Length"
                    | "get_Capacity"
                    | "get_IsReadOnly"
                    | "get_HasValue"
                    | "get_Key"
            )
    }

    fn getter_name(call: &SemanticExpression) -> String {
        match &call.kind {
            SemanticExpressionKind::Call {
                method: Some(method),
                ..
            } => method.name.to_string(),
            SemanticExpressionKind::Call { display_name, .. } => display_name.to_string(),
            _ => String::new(),
        }
    }

    fn static_getter_key(call: &SemanticExpression) -> String {
        let SemanticExpressionKind::Call { method, .. } = &call.kind else {
            return String::new();
        };
        let declaring = method
            .as_ref()
            .map(|m| Self::type_identity(&m.declaring_type))
            .unwrap_or_default();
        let constructed = method
            .as_ref()
            .filter(|m| !m.generic_arguments.is_empty())
            .map(|m| {
                m.generic_arguments
                    .iter()
                    .map(Self::type_identity)
                    .collect::<Vec<_>>()
                    .join(",")
            })
            .unwrap_or_default();
        format!(
            "{}[{}].{}:{}",
            declaring,
            constructed,
            Self::getter_name(call),
            Self::result_identity(&call.ty)
        )
    }

    fn type_identity(ty: &TypeKey) -> String {
        if ty.generic_arguments.is_empty() {
            ty.full_name()
        } else {
            format!(
                "{}<{}>",
                ty.name,
                ty.generic_arguments
                    .iter()
                    .map(Self::type_identity)
                    .collect::<Vec<_>>()
                    .join(",")
            )
        }
    }

    fn result_identity(ty: &TypeConstraint) -> String {
        match ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => Self::type_identity(key),
            TypeConstraint::ManagedValue { ty: key, .. } => Self::type_identity(key),
            TypeConstraint::Integer { width, .. } => format!("i{}", width),
            TypeConstraint::Float { width, .. } => format!("f{}", width),
            _ => ty.variant_name().to_string(),
        }
    }

    fn receiver_of(receiver: Option<&SemanticExpression>) -> Option<ReceiverRef> {
        match receiver.map(|r| &r.kind) {
            Some(SemanticExpressionKind::Local { id, .. }) => {
                Some(ReceiverRef { kind: 'l', id: *id })
            }
            Some(SemanticExpressionKind::Parameter { index, .. }) => Some(ReceiverRef {
                kind: 'p',
                id: *index,
            }),
            _ => None,
        }
    }

    fn predecessors(method: &SemanticMethod) -> IndexMap<i32, Vec<i32>> {
        let mut predecessors: IndexMap<i32, Vec<i32>> = method
            .blocks
            .iter()
            .map(|block| (block.id, Vec::new()))
            .collect();
        for block in &method.blocks {
            for successor in SemanticReachability::successors(block) {
                if let Some(list) = predecessors.get_mut(&successor)
                    && !list.contains(&block.id)
                {
                    list.push(block.id);
                }
            }
        }
        predecessors
    }

    fn reverse_post_order(method: &SemanticMethod) -> Vec<i32> {
        fn walk(
            id: i32,
            blocks: &IndexMap<i32, SemanticBlock>,
            seen: &mut IndexSet<i32>,
            post: &mut Vec<i32>,
        ) {
            if !seen.insert(id) {
                return;
            }
            let Some(block) = blocks.get(&id) else {
                return;
            };
            for successor in SemanticReachability::successors(block) {
                walk(successor, blocks, seen, post);
            }
            post.push(id);
        }
        let blocks: IndexMap<i32, SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b.clone())).collect();
        let mut seen: IndexSet<i32> = IndexSet::new();
        let mut post: Vec<i32> = Vec::new();
        walk(method.entry_block_id, &blocks, &mut seen, &mut post);
        post.reverse();
        for block in &method.blocks {
            if seen.insert(block.id) {
                post.push(block.id);
            }
        }
        post
    }

    fn with_call_children(
        expression: &ExprRef,
        receiver: Option<ExprRef>,
        arguments: Arc<[SemanticExpression]>,
    ) -> ExprRef {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            dispatch,
            parameter_types,
            structure_return,
            inlined_accessor,
            inlined_field,
            hidden_method_info,
            runtime_method_stack_offset,
            generic_arguments_proven,
            instance_value_return,
            usage_instance,
            receiver_read,
            limited_argument,
            is_fully_shared_callee,
            shared_generic_pointer_param_mask,
            ..
        } = &expression.kind
        else {
            return expression.clone();
        };
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: method.clone(),
                display_name: display_name.clone(),
                receiver,
                arguments,
                dispatch: *dispatch,
                parameter_types: parameter_types.clone(),
                structure_return: structure_return.clone(),
                inlined_accessor: *inlined_accessor,
                inlined_field: inlined_field.clone(),
                hidden_method_info: hidden_method_info.clone(),
                runtime_method_stack_offset: *runtime_method_stack_offset,
                generic_arguments_proven: *generic_arguments_proven,
                instance_value_return: instance_value_return.clone(),
                usage_instance: usage_instance.clone(),
                receiver_read: *receiver_read,
                limited_argument: *limited_argument,
                is_fully_shared_callee: *is_fully_shared_callee,
                shared_generic_pointer_param_mask: *shared_generic_pointer_param_mask,
            },
            ty: expression.ty.clone(),
            evidence: expression.evidence.clone(),
        })
    }
}
