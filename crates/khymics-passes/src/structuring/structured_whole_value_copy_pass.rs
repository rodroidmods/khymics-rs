//! Port of `Khymics.Decompiler/Structuring/StructuredWholeValueCopyPass.cs`
//! (1469 lines): 逐字段的整颗拷贝写回一次赋值——`q.x = r.x; q.y = r.y; …` 是
//! `q = r;`。il2cpp / LLVM 把结构体赋值拆成按字段（或按寄存器对）的搬运，
//! 栈槽和 SSA 收完之后只剩这一串字段写。连续几句写同一目标、读同一来源、
//! 两边是同一个字段，抄到的字段正好是这个值类型的全部实例字段时，就是整颗
//! 赋值；来源要纯。夹在中间的不读写这颗值、不改来源、也抛不了异常的语句照样
//! 收，整颗赋值放在串首。嵌套结构体字段一层层收到不动点（4 轮）。
//!
//! NOTE(port): C# `lookup is ITrivialConstructorLookup` 在 Rust 无 trait 对象
//! 向下转型：该面由本趟结构体槽位持有（`with_lookups` 接线，默认 `None`，
//! 同级 `structured_componentwise_vector_pass.rs` 的惯例）；`None` 时走 C#
//! 的全标量布局顺序回落判据。`Rewriter` 的可变状态用内部可变性（`Cell`/`RefCell`）承载，全部方法取
//! `&self`，以便表达式映射回调（`Fn` 闭包）能回到 `Block`/`Statement` 上——
//! C# 靠对象引用直接这么写。

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    InlinedAccessorKind, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::{FieldKey, TypeKey};

use crate::semantics::known_pure_calls::KnownPureCalls;
use crate::semantics::semantic_constants::SemanticConstants;
use crate::semantics::semantic_resolvers::{
    IInstanceFieldLookup, ITrivialConstructorLookup, ValueTypeField,
};

use super::flow_equivalence::StructuralEquality;
use super::scalarized_value_merge::ScalarizedValueMerge;
use super::structured_ast::StructuredStatement;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_local_writes::StructuredLocalWrites;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// owned 值（`&Arc<SemanticExpression>` → `SemanticExpression`）。
fn owned(expression: &Arc<SemanticExpression>) -> SemanticExpression {
    (**expression).clone()
}

fn block_items(statement: &StructuredStatement) -> Vec<StructuredStatement> {
    match statement {
        StructuredStatement::Block { statements, .. } => statements.iter().cloned().collect(),
        _ => vec![statement.clone()],
    }
}

fn make_block(
    items: Vec<StructuredStatement>,
    evidence: khymics_core::evidence::EvidenceSet,
) -> StructuredStatement {
    StructuredStatement::Block {
        statements: Arc::from(items),
        evidence,
    }
}

fn semantic_of(statement: &StructuredStatement) -> Option<SemanticStatement> {
    match statement {
        StructuredStatement::Semantic { statement, .. } => Some(statement.clone()),
        _ => None,
    }
}

/// 语句的 (目标, 值)，限 `Assign` 的 Semantic 语句。
fn assign_parts(
    statement: &StructuredStatement,
) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
    let semantic = semantic_of(statement)?;
    match semantic.kind {
        SemanticStatementKind::Assign { target, value } => Some((target, value)),
        _ => None,
    }
}

fn managed_value_type(ty: &TypeConstraint) -> Option<TypeKey> {
    match ty {
        TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
        _ => None,
    }
}

fn walk_all(expression: &Arc<SemanticExpression>) -> Vec<Arc<SemanticExpression>> {
    SemanticExpressionWalk::all(Some(expression))
}

fn local_id_of(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

/// C# `FieldKey` 供给面：一次实例字段读 `(字段, 接收者)`。
fn field_read(value: &SemanticExpression) -> Option<(FieldKey, Arc<SemanticExpression>)> {
    match &value.kind {
        SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            is_static: false,
        } => Some((key.clone(), receiver.clone())),
        SemanticExpressionKind::Call {
            inlined_accessor: InlinedAccessorKind::Getter,
            inlined_field: Some(field),
            receiver: Some(receiver),
            arguments,
            ..
        } if arguments.is_empty() => Some((field.clone(), receiver.clone())),
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if matches!(name.as_ref(), "ssa.select" | "cselect") && arguments.len() == 3 => {
            let (cond, when_true, when_false) = (&arguments[0], &arguments[1], &arguments[2]);
            let (tf, tr) = field_read(when_true)?;
            let (ff, fr) = field_read(when_false)?;
            if !FieldKey::same_definition(&tf, &ff) {
                return None;
            }
            let tt = managed_value_type(&tr.ty)?;
            let ft = managed_value_type(&fr.ty)?;
            if !TypeKey::same_definition(&tt, &ft) {
                return None;
            }
            let select = SemanticExpression {
                kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: Arc::from("ssa.select"),
                    arguments: Arc::from(vec![cond.clone(), owned(&tr), owned(&fr)]),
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
                ty: tr.ty.clone(),
                evidence: value.evidence.clone(),
            };
            Some((tf, Arc::new(select)))
        }
        _ => None,
    }
}

/// C# `Rewriter.IsFieldRead`。
fn is_field_read(value: &SemanticExpression) -> bool {
    field_read(value).is_some()
}

/// C# `Backing`：折回去的内联取值器就是它的后备字段。
fn backing(value: &SemanticExpression) -> SemanticExpression {
    match &value.kind {
        SemanticExpressionKind::Call {
            inlined_accessor: InlinedAccessorKind::Getter,
            inlined_field: Some(field),
            receiver: Some(receiver),
            ..
        } => SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: field.clone(),
                receiver: Some(receiver.clone()),
                is_static: false,
            },
            ty: value.ty.clone(),
            evidence: value.evidence.clone(),
        },
        _ => value.clone(),
    }
}

fn backing_arc(value: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
    Arc::new(backing(value))
}

/// C# `WithoutWidening`：下标外面的位宽转换不算。
fn without_widening(value: &SemanticExpression) -> SemanticExpression {
    match &value.kind {
        SemanticExpressionKind::Unary { operator, operand }
            if matches!(
                operator.as_ref(),
                "sign_extend" | "int_convert" | "zero_extend"
            ) =>
        {
            without_widening(operand)
        }
        _ => value.clone(),
    }
}

/// C# `SameStorage`。
fn same_storage(left: &SemanticExpression, right: &SemanticExpression) -> bool {
    let left = backing(&without_widening(left));
    let right = backing(&without_widening(right));
    match (&left.kind, &right.kind) {
        (
            SemanticExpressionKind::Local { id: a, .. },
            SemanticExpressionKind::Local { id: b, .. },
        ) => a == b,
        (
            SemanticExpressionKind::Parameter { index: a, .. },
            SemanticExpressionKind::Parameter { index: b, .. },
        ) => a == b,
        (
            SemanticExpressionKind::Field {
                key: ka,
                receiver: ra,
                is_static: sa,
            },
            SemanticExpressionKind::Field {
                key: kb,
                receiver: rb,
                is_static: sb,
            },
        ) => {
            sa == sb
                && FieldKey::same_definition(ka, kb)
                && match (ra, rb) {
                    (None, None) => true,
                    (Some(a), Some(b)) => same_storage(a, b),
                    _ => false,
                }
        }
        (
            SemanticExpressionKind::ArrayElement {
                array: aa,
                index: ia,
                second: sa,
                ..
            },
            SemanticExpressionKind::ArrayElement {
                array: ab,
                index: ib,
                second: sb,
                ..
            },
        ) => {
            same_storage(aa, ab)
                && same_storage(ia, ib)
                && match (sa, sb) {
                    (None, None) => true,
                    (Some(a), Some(b)) => same_storage(a, b),
                    _ => false,
                }
        }
        (
            SemanticExpressionKind::Binary {
                operator: oa,
                left: la,
                right: ra,
            },
            SemanticExpressionKind::Binary {
                operator: ob,
                left: lb,
                right: rb,
            },
        ) => {
            oa == ob
                && ((same_storage(la, lb) && same_storage(ra, rb))
                    || (oa.as_ref() == "+" && same_storage(la, rb) && same_storage(ra, lb)))
        }
        (
            SemanticExpressionKind::RuntimeIntrinsic {
                name: na,
                arguments: aa,
                ..
            },
            SemanticExpressionKind::RuntimeIntrinsic {
                name: nb,
                arguments: ab,
                ..
            },
        ) if matches!(na.as_ref(), "ssa.select" | "cselect")
            && matches!(nb.as_ref(), "ssa.select" | "cselect")
            && aa.len() == 3
            && ab.len() == 3 =>
        {
            StructuralEquality::equal_expression(&aa[0], &ab[0])
                && same_storage(&aa[1], &ab[1])
                && same_storage(&aa[2], &ab[2])
        }
        _ => StructuralEquality::equal_expression(&left, &right),
    }
}

/// C# `IsPure`（Rewriter 私有版，结构判据）。
fn is_pure(expression: &SemanticExpression) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. } => true,
        SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "cast" => {
            is_pure(operand)
        }
        SemanticExpressionKind::Field { receiver: None, .. } => true,
        SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } => is_pure(receiver),
        SemanticExpressionKind::Call {
            inlined_accessor: InlinedAccessorKind::Getter,
            arguments,
            receiver,
            ..
        } if arguments.is_empty() => receiver
            .as_ref()
            .is_none_or(|owner| is_pure(owner.as_ref())),
        SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            ..
        } => {
            is_pure(array)
                && (matches!(index.kind, SemanticExpressionKind::Constant { .. }) || is_pure(index))
                && match second {
                    None => true,
                    Some(second) => {
                        matches!(second.kind, SemanticExpressionKind::Constant { .. })
                            || is_pure(second)
                    }
                }
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if matches!(name.as_ref(), "ssa.select" | "cselect") && arguments.len() == 3 => {
            is_pure_condition(&arguments[0]) && is_pure(&arguments[1]) && is_pure(&arguments[2])
        }
        _ => false,
    }
}

/// C# `IsPureCondition`。
fn is_pure_condition(expression: &SemanticExpression) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Constant { .. }
        | SemanticExpressionKind::Local { .. }
        | SemanticExpressionKind::Parameter { .. } => true,
        SemanticExpressionKind::Unary { operand, .. } => is_pure_condition(operand),
        SemanticExpressionKind::Binary { left, right, .. } => {
            is_pure_condition(left) && is_pure_condition(right)
        }
        SemanticExpressionKind::Field { receiver: None, .. } => true,
        SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } => is_pure_condition(receiver),
        SemanticExpressionKind::Call {
            inlined_accessor: InlinedAccessorKind::Getter,
            arguments,
            receiver,
            ..
        } if arguments.is_empty() => receiver
            .as_ref()
            .is_none_or(|owner| is_pure_condition(owner.as_ref())),
        _ => false,
    }
}

/// C# `IsPureInterleavedValue`。
fn is_pure_interleaved_value(expression: &SemanticExpression) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Constant { .. }
        | SemanticExpressionKind::Local { .. }
        | SemanticExpressionKind::Parameter { .. } => true,
        SemanticExpressionKind::Unary { operand, .. } => is_pure_interleaved_value(operand),
        SemanticExpressionKind::Binary { left, right, .. } => {
            is_pure_interleaved_value(left) && is_pure_interleaved_value(right)
        }
        SemanticExpressionKind::Field { receiver: None, .. } => true,
        SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } => is_pure_interleaved_value(receiver),
        SemanticExpressionKind::Call { .. } => {
            (KnownPureCalls::is_pure(expression)
                && match &expression.kind {
                    SemanticExpressionKind::Call { arguments, .. } => {
                        arguments.iter().all(is_pure_interleaved_value)
                    }
                    _ => false,
                })
                || (match &expression.kind {
                    SemanticExpressionKind::Call {
                        inlined_accessor: InlinedAccessorKind::Getter,
                        arguments,
                        receiver,
                        ..
                    } if arguments.is_empty() => receiver
                        .as_ref()
                        .is_none_or(|owner| is_pure_interleaved_value(owner.as_ref())),
                    _ => false,
                })
        }
        SemanticExpressionKind::NewObject { arguments, .. } => {
            KnownPureCalls::is_pure_new_object(expression)
                && arguments.iter().all(is_pure_interleaved_value)
        }
        _ => is_pure(expression),
    }
}

/// C# `StoredValueType`。
fn stored_value_type(ty: &TypeConstraint) -> Option<TypeKey> {
    match ty {
        TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
        TypeConstraint::ManagedByRef {
            ty: Some(referenced),
            ..
        } => Some(referenced.clone()),
        _ => None,
    }
}

/// C# `ZeroedField`：把值类型成员写成 0 的那句（接收者、字段、值）。
fn zeroed_field(
    statement: &StructuredStatement,
) -> Option<(Arc<SemanticExpression>, FieldKey, Arc<SemanticExpression>)> {
    let (target, value) = assign_parts(statement)?;
    let (key, receiver) = match &target.kind {
        SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            is_static: false,
        } => (key.clone(), receiver.clone()),
        _ => return None,
    };
    let zeroed = match &value.kind {
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } => name.as_ref() == "Default" && arguments.is_empty(),
        SemanticExpressionKind::Constant {
            value: constant, ..
        } => {
            matches!(constant, khymics_core::ir::ConstValue::Null)
                || SemanticConstants::try_int64(&value) == Some(0)
        }
        _ => false,
    };
    zeroed.then_some((receiver, key, value))
}

/// C# `WholeAssign` 的前半：普通的整颗赋值。
fn whole_direct_assign(
    statement: &StructuredStatement,
) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
    let (target, value) = assign_parts(statement)?;
    let to = managed_value_type(&target.ty)?;
    let from = managed_value_type(&value.ty)?;
    let value_shape_ok = matches!(
        value.kind,
        SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Field { .. }
            | SemanticExpressionKind::ArrayElement { .. }
    );
    (value_shape_ok && TypeKey::same_definition(&to, &from)).then_some((target, value))
}

/// C# `InitializedMember`。
fn initialized_member(
    statement: &StructuredStatement,
) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
    let (target, value) = assign_parts(statement)?;
    let SemanticExpressionKind::NewObject {
        members, arguments, ..
    } = &value.kind
    else {
        return None;
    };
    if members.is_empty() {
        return None;
    }
    let mut found: Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> = None;
    for index in 0..members.len().min(arguments.len()) {
        let candidate = &arguments[index];
        let shape_ok = matches!(
            candidate.kind,
            SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::ArrayElement { .. }
        );
        if managed_value_type(&candidate.ty).is_some() && shape_ok {
            if found.is_some() {
                return None;
            }
            let field = SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: members[index].clone(),
                    receiver: Some(target.clone()),
                    is_static: false,
                },
                ty: candidate.ty.clone(),
                evidence: candidate.evidence.clone(),
            };
            found = Some((Arc::new(field), Arc::new(candidate.clone())));
        }
    }
    found
}

/// C# `WholeAssign`。
fn whole_assign(
    statement: &StructuredStatement,
) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
    whole_direct_assign(statement).or_else(|| initialized_member(statement))
}

/// C# `Within`。
fn within(
    target: &SemanticExpression,
    source: &SemanticExpression,
    whole: &SemanticExpression,
    from: &SemanticExpression,
) -> bool {
    if same_storage(target, whole) && same_storage(source, from) {
        return true;
    }
    let backed = backing(target);
    let SemanticExpressionKind::Field {
        key,
        receiver: Some(outer),
        is_static: false,
    } = &backed.kind
    else {
        return false;
    };
    let Some((read, receiver)) = field_read(source) else {
        return false;
    };
    FieldKey::same_definition(key, &read) && within(outer, &receiver, whole, from)
}

/// C# `TryProjectCorrespondingSource`。
fn try_project_corresponding_source(
    target: &SemanticExpression,
    whole_target: &SemanticExpression,
    whole_source: &SemanticExpression,
) -> Option<SemanticExpression> {
    if same_storage(target, whole_target) {
        return Some(whole_source.clone());
    }
    let backed = backing(target);
    let SemanticExpressionKind::Field {
        key,
        receiver: Some(outer),
        is_static: false,
        ..
    } = &backed.kind
    else {
        return None;
    };
    if managed_value_type(&outer.ty).is_none() {
        return None;
    }
    let outer_source = try_project_corresponding_source(outer, whole_target, whole_source)?;
    Some(SemanticExpression {
        kind: SemanticExpressionKind::Field {
            key: key.clone(),
            receiver: Some(Arc::new(outer_source)),
            is_static: false,
        },
        ty: backed.ty.clone(),
        evidence: backed.evidence.clone(),
    })
}

/// C# `PreservesWholeCopy`。
fn preserves_whole_copy(
    statement: &StructuredStatement,
    whole_target: &SemanticExpression,
    whole_source: &SemanticExpression,
) -> bool {
    let Some((target, value)) = assign_parts(statement) else {
        return false;
    };
    let Some(local) = local_id_of(&target) else {
        return false;
    };
    if !is_pure_interleaved_value(&value) {
        return false;
    }
    let target_arc = Arc::new(whole_target.clone());
    let source_arc = Arc::new(whole_source.clone());
    !walk_all(&target_arc)
        .iter()
        .any(|node| local_id_of(node) == Some(local))
        && !walk_all(&source_arc)
            .iter()
            .any(|node| local_id_of(node) == Some(local))
}

/// C# `WritesAnywhere`。
fn writes_anywhere(node: &SemanticExpression) -> bool {
    match &node.kind {
        SemanticExpressionKind::Call {
            inlined_accessor, ..
        } => !matches!(
            inlined_accessor,
            InlinedAccessorKind::Getter | InlinedAccessorKind::Setter
        ),
        SemanticExpressionKind::NewObject { .. }
        | SemanticExpressionKind::NewArray { .. }
        | SemanticExpressionKind::Await { .. } => true,
        SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
            !matches!(name.as_ref(), "Default" | "ssa.select" | "cselect")
        }
        _ => false,
    }
}

/// 「局部即字段」表类型（C# `Dictionary<int, (FieldKey, SemanticExpression)>`；
/// 接收者以 `Arc` 持有）。
type HeldMap = HashMap<i32, (FieldKey, Arc<SemanticExpression>)>;

/// C# `Hold`：记下 `L = S.f`。
fn hold(held: &mut HeldMap, statement: &StructuredStatement) {
    let Some((target, value)) = assign_parts(statement) else {
        return;
    };
    if let (Some(id), Some((field, receiver))) = (local_id_of(&target), field_read(&value)) {
        held.insert(id, (field, receiver));
    }
}

/// C# `ForgetCopies`。
fn forget_copies(
    copies: &mut IndexMap<i32, Arc<SemanticExpression>>,
    statement: &StructuredStatement,
) {
    if copies.is_empty() {
        return;
    }
    let Some(semantic) = semantic_of(statement) else {
        copies.clear();
        return;
    };
    let shape_clears = match &semantic.kind {
        SemanticStatementKind::StoreIntrinsic { .. } => true,
        SemanticStatementKind::Assign { target, .. }
            if matches!(target.kind, SemanticExpressionKind::ArrayElement { .. }) =>
        {
            true
        }
        SemanticStatementKind::Assign { target, .. }
            if matches!(target.kind, SemanticExpressionKind::Field { .. }) =>
        {
            StructuredLocalWrites::stack_root(target).is_none()
        }
        _ => false,
    };
    let clears = shape_clears
        || SemanticExpressionWalk::all_statement(&semantic)
            .iter()
            .any(|node| writes_anywhere(node));
    if clears {
        copies.clear();
        return;
    }
    let snapshot: Vec<(i32, Arc<SemanticExpression>)> = copies
        .iter()
        .map(|(id, value)| (*id, value.clone()))
        .collect();
    for (id, value) in snapshot {
        let value_nodes = walk_all(&value);
        let value_locals: Vec<i32> = value_nodes.iter().filter_map(|n| local_id_of(n)).collect();
        let value_params: Vec<i32> = value_nodes
            .iter()
            .filter_map(|node| match &node.kind {
                SemanticExpressionKind::Parameter { index, .. } => Some(*index),
                _ => None,
            })
            .collect();
        let remove = StructuredLocalWrites::writes_statement(&semantic, id)
            || value_locals
                .iter()
                .any(|local| StructuredLocalWrites::writes_statement(&semantic, *local))
            || value_params.iter().any(|index| {
                let index = *index;
                StructuredLocalWrites::writes_statement_same(
                    &semantic,
                    &|node: &SemanticExpression| {
                        matches!(&node.kind, SemanticExpressionKind::Parameter { index: found, .. } if *found == index)
                    },
                )
            });
        if remove {
            copies.shift_remove(&id);
        }
    }
}

/// C# `Canonical(value, copies, depth)`。
fn canonical_expr(
    value: &Arc<SemanticExpression>,
    copies: &IndexMap<i32, Arc<SemanticExpression>>,
    depth: i32,
) -> Arc<SemanticExpression> {
    if depth > 8 {
        return value.clone();
    }
    SemanticExpressionMap::map(value.clone(), &|node: Arc<SemanticExpression>| {
        if let Some(id) = local_id_of(&node)
            && let Some(held) = copies.get(&id)
        {
            return canonical_expr(held, copies, depth + 1);
        }
        node
    })
}

/// C# `ReanchorPrefix`。
fn reanchor_prefix(
    receiver: &SemanticExpression,
    source: &SemanticExpression,
    replacement: &Arc<SemanticExpression>,
) -> Option<SemanticExpression> {
    if same_storage(receiver, source) {
        return Some(owned(replacement));
    }
    match &receiver.kind {
        SemanticExpressionKind::Field {
            key,
            receiver: Some(owner),
            is_static: false,
        } if managed_value_type(&owner.ty).is_some() => {
            let reanchored_owner = reanchor_prefix(owner, source, replacement)?;
            Some(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: key.clone(),
                    receiver: Some(Arc::new(reanchored_owner)),
                    is_static: false,
                },
                ty: receiver.ty.clone(),
                evidence: receiver.evidence.clone(),
            })
        }
        SemanticExpressionKind::Call {
            inlined_accessor: InlinedAccessorKind::Getter,
            inlined_field: Some(_),
            arguments,
            receiver: Some(owner),
            ..
        } if arguments.is_empty() && managed_value_type(&owner.ty).is_some() => {
            let reanchored_owner = reanchor_prefix(owner, source, replacement)?;
            let mut getter = receiver.clone();
            if let SemanticExpressionKind::Call { receiver: slot, .. } = &mut getter.kind {
                *slot = Some(Arc::new(reanchored_owner));
            }
            Some(getter)
        }
        _ => None,
    }
}

/// 一次字段拷贝（C# `FieldCopy` 记录）。
#[derive(Clone)]
struct FieldCopy {
    target: Arc<SemanticExpression>,
    source: Arc<SemanticExpression>,
    field: FieldKey,
    statement: StructuredStatement,
}

/// C# `Canonical(FieldCopy?, copies)`。
fn canonical_copy(
    copy: Option<FieldCopy>,
    copies: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Option<FieldCopy> {
    let copy = copy?;
    if copies.is_empty() {
        return Some(copy);
    }
    let source = canonical_expr(&copy.source, copies, 0);
    Some(FieldCopy { source, ..copy })
}

/// C# `Copy`：`T.f(目标) = T.f(来源)` 的那一句。
fn copy_fn(statement: &StructuredStatement, held: &HeldMap) -> Option<FieldCopy> {
    let semantic = semantic_of(statement)?;
    let (written, target, value): (
        Option<FieldKey>,
        Option<Arc<SemanticExpression>>,
        Option<Arc<SemanticExpression>>,
    ) = match &semantic.kind {
        SemanticStatementKind::Assign { target, value } => match &target.kind {
            SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static: false,
            } => (
                Some(key.clone()),
                Some(receiver.clone()),
                Some(value.clone()),
            ),
            SemanticExpressionKind::Call {
                inlined_accessor: InlinedAccessorKind::Getter,
                inlined_field: Some(property),
                receiver: Some(receiver),
                ..
            } => (
                Some(property.clone()),
                Some(receiver.clone()),
                Some(value.clone()),
            ),
            _ => (None, None, None),
        },
        SemanticStatementKind::Expression { value: call } => match &call.kind {
            SemanticExpressionKind::Call {
                inlined_accessor: InlinedAccessorKind::Setter,
                inlined_field: Some(set_field),
                receiver: Some(receiver),
                arguments,
                ..
            } if arguments.len() == 1 => (
                Some(set_field.clone()),
                Some(receiver.clone()),
                Some(Arc::new(arguments[0].clone())),
            ),
            _ => (None, None, None),
        },
        _ => (None, None, None),
    };
    let key = written?;
    let target = target?;
    let value = value?;
    let read = field_read(&value).or_else(|| {
        let id = local_id_of(&value)?;
        held.get(&id).cloned()
    })?;
    let (read_field, source) = read;
    FieldKey::same_definition(&key, &read_field).then(|| FieldCopy {
        target,
        source,
        field: read_field,
        statement: statement.clone(),
    })
}

/// C# `HeldRead`。
fn held_read(statement: &StructuredStatement, held: &HeldMap) -> Option<i32> {
    let semantic = semantic_of(statement)?;
    match &semantic.kind {
        SemanticStatementKind::Assign { value, .. } => {
            let id = local_id_of(value)?;
            held.contains_key(&id).then_some(id)
        }
        SemanticStatementKind::Expression { value: call } => match &call.kind {
            SemanticExpressionKind::Call {
                inlined_accessor: InlinedAccessorKind::Setter,
                arguments,
                ..
            } if arguments.len() == 1 => {
                let id = local_id_of(&arguments[0])?;
                held.contains_key(&id).then_some(id)
            }
            _ => None,
        },
        _ => None,
    }
}

/// C# `Outermost`：目标所在存储上直接挂着的那一层字段。
fn outermost(target: &SemanticExpression) -> Option<SemanticExpression> {
    let mut current = match &target.kind {
        SemanticExpressionKind::Field { .. } => target.clone(),
        _ => return None,
    };
    while let SemanticExpressionKind::Field {
        receiver: Some(inner),
        ..
    } = &current.kind
    {
        if !matches!(inner.kind, SemanticExpressionKind::Field { .. })
            || managed_value_type(&inner.ty).is_none()
        {
            break;
        }
        current = owned(inner);
    }
    Some(current)
}

/// C# `Unrelated`：夹在逐字段拷贝中间、可以挪到整颗赋值之后的语句。
fn unrelated(statement: &StructuredStatement, copy: &FieldCopy, held: &HeldMap) -> bool {
    let semantic = match semantic_of(statement) {
        Some(semantic) => semantic,
        None => return false,
    };
    let (target, value): (Arc<SemanticExpression>, Arc<SemanticExpression>) = match &semantic.kind {
        SemanticStatementKind::Assign { target, value } => (target.clone(), value.clone()),
        SemanticStatementKind::Expression { value: call } => match &call.kind {
            SemanticExpressionKind::Call {
                inlined_accessor: InlinedAccessorKind::Setter,
                inlined_field: Some(written),
                receiver: Some(receiver),
                arguments,
                ..
            } if arguments.len() == 1 => {
                let stored = &arguments[0];
                let field = SemanticExpression {
                    kind: SemanticExpressionKind::Field {
                        key: written.clone(),
                        receiver: Some(receiver.clone()),
                        is_static: false,
                    },
                    ty: stored.ty.clone(),
                    evidence: stored.evidence.clone(),
                };
                (Arc::new(field), Arc::new(stored.clone()))
            }
            _ => return false,
        },
        _ => return false,
    };
    if !walk_all(&value).iter().all(|node| {
        matches!(
            node.kind,
            SemanticExpressionKind::Constant { .. }
                | SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Binary { .. }
                | SemanticExpressionKind::Unary { .. }
        )
    }) {
        return false;
    }
    let copied: Vec<Arc<SemanticExpression>> = walk_all(&copy.target)
        .into_iter()
        .chain(walk_all(&copy.source))
        .collect();
    let mut involved: HashSet<i32> = copied.iter().filter_map(|n| local_id_of(n)).collect();
    involved.extend(held.keys().copied());
    match &target.kind {
        SemanticExpressionKind::Local { id, .. } => !involved.contains(id),
        SemanticExpressionKind::Parameter { index, .. } => !copied.iter().any(|node| {
            matches!(&node.kind, SemanticExpressionKind::Parameter { index: found, .. } if found == index)
        }),
        SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            ..
        } => {
            let Some(outer) = outermost(&copy.target) else {
                return false;
            };
            let SemanticExpressionKind::Field {
                key: outer_key,
                receiver: Some(root),
                ..
            } = &outer.kind
            else {
                return false;
            };
            if !is_pure(root)
                || !StructuralEquality::equal_expression(receiver, root)
                || key.name == outer_key.name
            {
                return false;
            }
            if let Some(source_outer) = outermost(&copy.source)
                && let SemanticExpressionKind::Field {
                    key: source_key,
                    receiver: Some(source_root),
                    ..
                } = &source_outer.kind
                && StructuralEquality::equal_expression(receiver, source_root)
                && key.name == source_key.name
            {
                return false;
            }
            true
        }
        _ => false,
    }
}

/// C# `CollectEscapedLocals`。
fn collect_escaped_locals(body: &StructuredStatement) -> HashSet<i32> {
    fn add_root_local(expression: &Arc<SemanticExpression>, escaped: &mut HashSet<i32>) {
        let mut current = expression.clone();
        loop {
            match &current.kind {
                SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    is_static: false,
                    ..
                } => current = receiver.clone(),
                SemanticExpressionKind::Call {
                    inlined_accessor: InlinedAccessorKind::Getter,
                    receiver: Some(receiver),
                    arguments,
                    ..
                } if arguments.is_empty() => current = receiver.clone(),
                _ => break,
            }
        }
        if let Some(id) = local_id_of(&current) {
            escaped.insert(id);
        }
    }

    fn visit(statement: &StructuredStatement, escaped: &mut HashSet<i32>) {
        if let StructuredStatement::Semantic {
            statement: semantic,
            ..
        } = statement
        {
            for node in SemanticExpressionWalk::all_statement(semantic) {
                match &node.kind {
                    SemanticExpressionKind::AddressOf { target } => {
                        add_root_local(target, escaped);
                    }
                    SemanticExpressionKind::Unary { operator, operand }
                        if matches!(operator.as_ref(), "&" | "ref" | "out" | "addr") =>
                    {
                        add_root_local(operand, escaped);
                    }
                    SemanticExpressionKind::Call {
                        parameter_types,
                        arguments,
                        structure_return,
                        ..
                    } => {
                        if !parameter_types.is_empty() {
                            let count = arguments.len().min(parameter_types.len());
                            for index in 0..count {
                                if matches!(
                                    parameter_types[index],
                                    TypeConstraint::ManagedByRef { .. }
                                ) {
                                    let argument = Arc::new(arguments[index].clone());
                                    add_root_local(&argument, escaped);
                                }
                            }
                        }
                        if let Some(sret) = structure_return {
                            add_root_local(sret, escaped);
                        }
                    }
                    SemanticExpressionKind::NewObject {
                        parameter_types,
                        arguments,
                        ..
                    } if !parameter_types.is_empty() => {
                        let count = arguments.len().min(parameter_types.len());
                        for index in 0..count {
                            if matches!(parameter_types[index], TypeConstraint::ManagedByRef { .. })
                            {
                                let argument = Arc::new(arguments[index].clone());
                                add_root_local(&argument, escaped);
                            }
                        }
                    }
                    SemanticExpressionKind::Lambda { .. } => {
                        for inner in node.body_statements() {
                            for captured in SemanticExpressionWalk::all_statement(inner) {
                                if let Some(id) = local_id_of(&captured) {
                                    escaped.insert(id);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            if let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &semantic.kind {
                for argument in arguments.iter().skip(1) {
                    let wrapped = Arc::new(argument.clone());
                    for found in walk_all(&wrapped) {
                        if let Some(id) = local_id_of(&found) {
                            escaped.insert(id);
                        }
                    }
                }
            }
            return;
        }
        for child in ScalarizedValueMerge::children(statement) {
            visit(&child, escaped);
        }
    }

    let mut escaped: HashSet<i32> = HashSet::new();
    visit(body, &mut escaped);
    escaped
}

/// C# `Without(Block, drop)` + `Without(Statement, drop)`。
fn without_statement<F>(statement: &StructuredStatement, drop: &F) -> StructuredStatement
where
    F: Fn(&StructuredStatement) -> bool,
{
    match statement {
        StructuredStatement::Semantic { .. } => rewrite_without_lambdas(statement, drop),
        StructuredStatement::Block { evidence, .. } => make_block(
            block_items(statement)
                .iter()
                .filter(|item| !drop(item))
                .map(|item| without_statement(item, drop))
                .collect(),
            evidence.clone(),
        ),
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } => StructuredStatement::If {
            condition: condition.clone(),
            then: Box::new(without_statement(then, drop)),
            otherwise: otherwise
                .as_ref()
                .map(|otherwise| Box::new(without_statement(otherwise, drop))),
            evidence: evidence.clone(),
        },
        StructuredStatement::While {
            condition,
            body,
            evidence,
        } => StructuredStatement::While {
            condition: condition.clone(),
            body: Box::new(without_statement(body, drop)),
            evidence: evidence.clone(),
        },
        StructuredStatement::DoWhile {
            body,
            condition,
            evidence,
        } => StructuredStatement::DoWhile {
            body: Box::new(without_statement(body, drop)),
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
            body: Box::new(without_statement(body, drop)),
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
            body: Box::new(without_statement(body, drop)),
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
            body: Box::new(without_statement(body, drop)),
            evidence: evidence.clone(),
            is_lock: *is_lock,
        },
        StructuredStatement::Switch {
            selector,
            cases,
            default,
            evidence,
        } => {
            let new_cases: Vec<StructuredStatement> = cases
                .iter()
                .map(|item| match item {
                    StructuredStatement::SwitchCase {
                        matches,
                        body,
                        evidence: case_evidence,
                        includes_default,
                    } => StructuredStatement::SwitchCase {
                        matches: matches.clone(),
                        body: Box::new(without_statement(body, drop)),
                        evidence: case_evidence.clone(),
                        includes_default: *includes_default,
                    },
                    other => without_statement(other, drop),
                })
                .collect();
            StructuredStatement::Switch {
                selector: selector.clone(),
                cases: Arc::from(new_cases),
                default: Box::new(without_statement(default, drop)),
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
            body: Box::new(without_statement(body, drop)),
            handler: Box::new(without_statement(handler, drop)),
            evidence: evidence.clone(),
            exception: exception.clone(),
            catch_type: catch_type.clone(),
            is_finally: *is_finally,
            catches: catches.clone(),
            finally: finally.clone(),
            is_fault: *is_fault,
        },
        other => other.clone(),
    }
}

/// C# `RewriteWithoutLambdas`。
fn rewrite_without_lambdas<F>(statement: &StructuredStatement, drop: &F) -> StructuredStatement
where
    F: Fn(&StructuredStatement) -> bool,
{
    let Some(semantic) = semantic_of(statement) else {
        return statement.clone();
    };
    if !SemanticExpressionWalk::all_statement(&semantic)
        .iter()
        .any(|node| matches!(node.kind, SemanticExpressionKind::Lambda { .. }))
    {
        return statement.clone();
    }
    let rewritten =
        SemanticExpressionMap::map_statement(&semantic, &|node: Arc<SemanticExpression>| {
            let SemanticExpressionKind::Lambda {
                body,
                structured_body,
                ..
            } = &node.kind
            else {
                return node;
            };
            if let Some(structured) = structured_body.as_deref() {
                let updated = without_statement(structured, drop);
                if updated == *structured {
                    return node;
                }
                let mut updated_expr = owned(&node);
                if let SemanticExpressionKind::Lambda {
                    structured_body: slot,
                    ..
                } = &mut updated_expr.kind
                {
                    *slot = Some(Box::new(updated));
                }
                return Arc::new(updated_expr);
            }
            if body.is_empty() {
                return node;
            }
            let kept: Vec<SemanticStatement> = body
                .iter()
                .filter(|item| {
                    !drop(&StructuredStatement::Semantic {
                        statement: (*item).clone(),
                        evidence: item.evidence.clone(),
                    })
                })
                .cloned()
                .collect();
            if kept.len() == body.len() {
                return node;
            }
            let mut updated = owned(&node);
            if let SemanticExpressionKind::Lambda { body: slot, .. } = &mut updated.kind {
                *slot = Arc::from(kept);
            }
            Arc::new(updated)
        });
    if rewritten == semantic {
        statement.clone()
    } else {
        StructuredStatement::Semantic {
            statement: rewritten,
            evidence: statement.evidence().clone(),
        }
    }
}

/// C# `WithoutAbsorbed`。
fn without_absorbed(
    block: &StructuredStatement,
    absorbed: &HashSet<i32>,
    counts: &IndexMap<i32, i32>,
) -> StructuredStatement {
    without_statement(block, &|statement: &StructuredStatement| {
        let Some((target, value)) = assign_parts(statement) else {
            return false;
        };
        let Some(id) = local_id_of(&target) else {
            return false;
        };
        absorbed.contains(&id)
            && counts.get(&id).copied().unwrap_or(0) == 1
            && is_field_read(&value)
    })
}

/// C# `Rewriter`。
struct Rewriter {
    lookup: Arc<dyn IInstanceFieldLookup>,
    declaring: TypeKey,
    escaped_locals: HashSet<i32>,
    constructors: Option<Arc<dyn ITrivialConstructorLookup + Send + Sync>>,
    fields_cache: RefCell<HashMap<TypeKey, Option<Arc<[ValueTypeField]>>>>,
    copy_locals: RefCell<HashMap<i32, Arc<SemanticExpression>>>,
    changed: Cell<bool>,
    absorbed: RefCell<HashSet<i32>>,
}

impl Rewriter {
    fn new(
        lookup: Arc<dyn IInstanceFieldLookup>,
        declaring: TypeKey,
        escaped_locals: HashSet<i32>,
        constructors: Option<Arc<dyn ITrivialConstructorLookup + Send + Sync>>,
    ) -> Self {
        Self {
            lookup,
            declaring,
            escaped_locals,
            constructors,
            fields_cache: RefCell::new(HashMap::new()),
            copy_locals: RefCell::new(HashMap::new()),
            changed: Cell::new(false),
            absorbed: RefCell::new(HashSet::new()),
        }
    }

    /// C# `Fields(owner)`（带缓存；嵌套类型的名字按当前方法的声明类型解）。
    fn fields(&self, owner: &TypeKey) -> Option<Arc<[ValueTypeField]>> {
        if let Some(cached) = self.fields_cache.borrow().get(owner) {
            return cached.clone();
        }
        let fields = self
            .lookup
            .value_type_instance_fields(owner, Some(&self.declaring));
        self.fields_cache
            .borrow_mut()
            .insert(owner.clone(), fields.clone());
        fields
    }

    /// C# `Forget`。
    fn forget(&self, held: &mut HeldMap, statement: &StructuredStatement) {
        if held.is_empty() {
            return;
        }
        let Some(semantic) = semantic_of(statement) else {
            held.clear();
            return;
        };
        let writes_heap = matches!(semantic.kind, SemanticStatementKind::StoreIntrinsic { .. })
            || SemanticExpressionWalk::all_statement(&semantic)
                .iter()
                .any(|node| writes_anywhere(node))
            || matches!(
                &semantic.kind,
                SemanticStatementKind::Assign { target, .. }
                    if matches!(target.kind, SemanticExpressionKind::ArrayElement { .. })
                        || (matches!(target.kind, SemanticExpressionKind::Field { .. })
                            && managed_value_type(&target.ty).is_some())
            );
        let is_store = matches!(semantic.kind, SemanticStatementKind::StoreIntrinsic { .. });
        let snapshot: Vec<(i32, (FieldKey, Arc<SemanticExpression>))> = held
            .iter()
            .map(|(id, entry)| (*id, entry.clone()))
            .collect();
        for (id, (field, receiver)) in snapshot {
            let mut roots: HashSet<i32> = walk_all(&receiver)
                .iter()
                .filter_map(|node| local_id_of(node))
                .collect();
            roots.insert(id);
            let receiver_is_exclusive_stack_value =
                self.non_escaped_stack_value_root(&receiver).is_some() && !is_store;
            let same_name_field_write = match &semantic.kind {
                SemanticStatementKind::Assign { target, .. } => match &target.kind {
                    SemanticExpressionKind::Field { key, .. } => key.name == field.name,
                    _ => false,
                },
                _ => false,
            };
            let assigns_parameter = match &semantic.kind {
                SemanticStatementKind::Assign { target, .. } => {
                    matches!(target.kind, SemanticExpressionKind::Parameter { .. })
                }
                _ => false,
            };
            let parameter_write = assigns_parameter
                && walk_all(&receiver)
                    .iter()
                    .any(|node| matches!(node.kind, SemanticExpressionKind::Parameter { .. }));
            if (!receiver_is_exclusive_stack_value && writes_heap)
                || (!receiver_is_exclusive_stack_value && same_name_field_write)
                || roots
                    .iter()
                    .any(|root| StructuredLocalWrites::writes_statement(&semantic, *root))
                || parameter_write
            {
                held.remove(&id);
            }
        }
    }

    /// C# `NonEscapedStackValueRoot`。
    fn non_escaped_stack_value_root(
        &self,
        expression: &SemanticExpression,
    ) -> Option<SemanticExpression> {
        let mut current = expression.clone();
        loop {
            match &current.kind {
                SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    is_static: false,
                    ..
                } if managed_value_type(&receiver.ty).is_some() => {
                    current = owned(receiver);
                }
                SemanticExpressionKind::Call {
                    inlined_accessor: InlinedAccessorKind::Getter,
                    inlined_field: Some(_),
                    arguments,
                    receiver: Some(receiver),
                    ..
                } if arguments.is_empty() && managed_value_type(&receiver.ty).is_some() => {
                    current = owned(receiver);
                }
                _ => break,
            }
        }
        match &current.kind {
            SemanticExpressionKind::Local { id, .. }
                if managed_value_type(&current.ty).is_some()
                    && !self.escaped_locals.contains(id) =>
            {
                Some(current)
            }
            _ => None,
        }
    }

    /// C# `HoldCopy`。
    fn hold_copy(
        &self,
        copies: &mut IndexMap<i32, Arc<SemanticExpression>>,
        held: Option<&mut HeldMap>,
        statement: &StructuredStatement,
    ) {
        let Some((target, value)) = assign_parts(statement) else {
            return;
        };
        let Some(id) = local_id_of(&target) else {
            return;
        };
        if managed_value_type(&value.ty).is_none() && managed_value_type(&target.ty).is_none() {
            return;
        }
        let shape_ok = match &value.kind {
            SemanticExpressionKind::Field { .. }
            | SemanticExpressionKind::ArrayElement { .. }
            | SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. } => true,
            SemanticExpressionKind::Unary { operator, .. } => operator.as_ref() == "cast",
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } => matches!(name.as_ref(), "ssa.select" | "cselect") && arguments.len() == 3,
            _ => false,
        };
        if !shape_ok || !is_pure(&value) {
            return;
        }
        let value_is_local = matches!(value.kind, SemanticExpressionKind::Local { .. });
        copies.insert(id, value.clone());
        self.copy_locals.borrow_mut().insert(id, target.clone());
        if let Some(held) = held
            && !value_is_local
        {
            let snapshot: Vec<(i32, (FieldKey, Arc<SemanticExpression>))> = held
                .iter()
                .map(|(held_id, entry)| (*held_id, entry.clone()))
                .collect();
            for (held_id, (held_field, held_receiver)) in snapshot {
                if let Some(reanchored) = reanchor_prefix(&held_receiver, &value, &target) {
                    held.insert(held_id, (held_field, Arc::new(reanchored)));
                }
            }
        }
    }

    /// C# `StackHeldAcrossCondition`。
    fn stack_held_across_condition(
        &self,
        held: &HeldMap,
        condition: &Arc<SemanticExpression>,
    ) -> Option<HeldMap> {
        if held.is_empty() {
            return None;
        }
        let condition_nodes = walk_all(condition);
        let mut kept: Option<HeldMap> = None;
        for (id, entry) in held.iter() {
            let Some(stack_local) = self.non_escaped_stack_value_root(&entry.1) else {
                continue;
            };
            let Some(stack_id) = local_id_of(&stack_local) else {
                continue;
            };
            let mutates_local = condition_nodes.iter().any(|node| match &node.kind {
                SemanticExpressionKind::Call {
                    parameter_types,
                    arguments,
                    ..
                } if !parameter_types.is_empty() => {
                    let count = arguments.len().min(parameter_types.len());
                    (0..count).any(|index| {
                        matches!(parameter_types[index], TypeConstraint::ManagedByRef { .. })
                            && matches!(
                                &arguments[index].kind,
                                SemanticExpressionKind::Local { id: arg_id, .. }
                                    if *arg_id == stack_id || *arg_id == *id
                            )
                    })
                }
                _ => false,
            });
            if mutates_local {
                continue;
            }
            kept.get_or_insert_with(HashMap::new)
                .insert(*id, entry.clone());
        }
        kept
    }

    /// C# `Holder`。
    fn holder(
        &self,
        source: &Arc<SemanticExpression>,
        target: &Arc<SemanticExpression>,
        copies: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Arc<SemanticExpression>> {
        if matches!(
            source.kind,
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
        ) {
            return None;
        }
        let written = local_id_of(target);
        for (key, value) in copies.iter() {
            if written == Some(*key) {
                continue;
            }
            if !same_storage(value, source) {
                continue;
            }
            let found = self.copy_locals.borrow().get(key).cloned();
            if found.is_some() {
                return found;
            }
        }
        None
    }

    /// C# `DuplicateCopies`。
    fn duplicate_copies(
        &self,
        body: &StructuredStatement,
    ) -> IndexMap<i32, Arc<SemanticExpression>> {
        fn visit(
            rewriter: &Rewriter,
            statement: &StructuredStatement,
            root: &StructuredStatement,
            aliases: &mut IndexMap<i32, Arc<SemanticExpression>>,
        ) {
            if !matches!(statement, StructuredStatement::Block { .. }) {
                for child in ScalarizedValueMerge::children(statement) {
                    visit(rewriter, &child, root, aliases);
                }
                return;
            }
            let mut copies: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
            for item in block_items(statement) {
                let mut matched_key: Option<i32> = None;
                if let Some((target, value)) = assign_parts(&item)
                    && let Some(second_id) = local_id_of(&target)
                    && managed_value_type(&value.ty).is_some()
                    && matches!(
                        value.kind,
                        SemanticExpressionKind::Field { .. }
                            | SemanticExpressionKind::ArrayElement { .. }
                            | SemanticExpressionKind::Local { .. }
                            | SemanticExpressionKind::Parameter { .. }
                    )
                    && is_pure(&value)
                {
                    for (key, held_value) in copies.iter() {
                        if *key != second_id
                            && same_storage(held_value, &value)
                            && rewriter.copy_locals.borrow().contains_key(key)
                        {
                            matched_key = Some(*key);
                            break;
                        }
                    }
                    if !matches!(matched_key, Some(key) if !aliases.contains_key(&key)
                        && ScalarizedValueMerge::writes(root, key) == 1
                        && ScalarizedValueMerge::writes(root, second_id) == 1)
                    {
                        matched_key = None;
                    }
                }
                if let Some(key) = matched_key
                    && let Some(first) = rewriter.copy_locals.borrow().get(&key).cloned()
                {
                    aliases.insert(
                        local_id_of_from_parts(&item).expect("已判 Local 目标"),
                        first,
                    );
                    continue;
                }
                forget_copies(&mut copies, &item);
                rewriter.hold_copy(&mut copies, None, &item);
                visit(rewriter, &item, root, aliases);
            }
        }

        fn local_id_of_from_parts(statement: &StructuredStatement) -> Option<i32> {
            let (target, _) = assign_parts(statement)?;
            local_id_of(&target)
        }

        let mut aliases: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
        visit(self, body, body, &mut aliases);
        aliases
    }

    /// C# `ZeroRun`。
    fn zero_run(
        &self,
        items: &[StructuredStatement],
        start: usize,
    ) -> Option<(StructuredStatement, usize)> {
        let (target, first, _) = zeroed_field(&items[start])?;
        let owner = stored_value_type(&target.ty)?;
        if !TypeKey::same_definition(&first.declaring_type, &owner) {
            return None;
        }
        let fields = self.fields(&owner)?;
        if fields.is_empty() {
            return None;
        }
        let mut seen: HashSet<String> = HashSet::new();
        let mut end = start;
        while end < items.len() && seen.len() < fields.len() {
            let Some((next, field, _)) = zeroed_field(&items[end]) else {
                break;
            };
            if !(same_storage(&next, &target)
                && TypeKey::same_definition(&field.declaring_type, &owner))
            {
                break;
            }
            seen.insert(field.name.to_string());
            end += 1;
        }
        if !fields
            .iter()
            .all(|item| seen.contains(item.key.name.as_ref()))
        {
            return None;
        }
        let head = semantic_of(&items[start])?;
        let value_ty = if matches!(target.ty, TypeConstraint::ManagedByRef { .. }) {
            TypeConstraint::ManagedValue {
                ty: owner.clone(),
                evidence: head.evidence.clone(),
            }
        } else {
            target.ty.clone()
        };
        let default_value = SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from("Default"),
                arguments: Arc::from(Vec::<SemanticExpression>::new()),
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
            ty: value_ty,
            evidence: head.evidence.clone(),
        };
        let statement = StructuredStatement::Semantic {
            statement: SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: Arc::new(default_value),
                },
                evidence: head.evidence.clone(),
            },
            evidence: items[start].evidence().clone(),
        };
        Some((statement, end - start))
    }

    /// C# `WholeIntoSoleField`。
    fn whole_into_sole_field(
        &self,
        statement: &StructuredStatement,
    ) -> Option<StructuredStatement> {
        let semantic = semantic_of(statement)?;
        let (target, value) = match &semantic.kind {
            SemanticStatementKind::Assign { target, value } => (target.clone(), value.clone()),
            _ => return None,
        };
        let (key, receiver) = match &target.kind {
            SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static: false,
            } => (key.clone(), receiver.clone()),
            _ => return None,
        };
        let holder_ty = managed_value_type(&receiver.ty)?;
        let value_ty = managed_value_type(&value.ty)?;
        if !TypeKey::same_definition(&value_ty, &key.declaring_type)
            || !TypeKey::same_definition(&holder_ty, &key.declaring_type)
        {
            return None;
        }
        if !self
            .fields(&key.declaring_type)
            .is_some_and(|fields| fields.len() == 1)
        {
            return None;
        }
        Some(StructuredStatement::Semantic {
            statement: SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: receiver,
                    value,
                },
                evidence: semantic.evidence.clone(),
            },
            evidence: statement.evidence().clone(),
        })
    }

    /// C# `IsIdentitySubfieldReconstruction`。
    fn is_identity_subfield_reconstruction(
        &self,
        statement: &StructuredStatement,
        whole_target: &Arc<SemanticExpression>,
        whole_source: &Arc<SemanticExpression>,
        held: &HeldMap,
        copies: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let semantic = match semantic_of(statement) {
            Some(semantic) => semantic,
            None => return false,
        };
        let (written_target, assigned_value): (
            Option<Arc<SemanticExpression>>,
            Option<Arc<SemanticExpression>>,
        ) = match &semantic.kind {
            SemanticStatementKind::Assign { target, value } => {
                (Some(backing_arc(target)), Some(value.clone()))
            }
            SemanticStatementKind::Expression { value: call } => match &call.kind {
                SemanticExpressionKind::Call {
                    inlined_accessor: InlinedAccessorKind::Setter,
                    inlined_field: Some(set_field),
                    receiver: Some(set_receiver),
                    arguments,
                    ..
                } if arguments.len() == 1 => {
                    let field = SemanticExpression {
                        kind: SemanticExpressionKind::Field {
                            key: set_field.clone(),
                            receiver: Some(set_receiver.clone()),
                            is_static: false,
                        },
                        ty: arguments[0].ty.clone(),
                        evidence: call.evidence.clone(),
                    };
                    (Some(Arc::new(field)), Some(Arc::new(arguments[0].clone())))
                }
                _ => (None, None),
            },
            _ => (None, None),
        };
        let (Some(written_target), Some(assigned_value)) = (written_target, assigned_value) else {
            return false;
        };
        let SemanticExpressionKind::NewObject {
            members,
            arguments,
            collection_items,
            ..
        } = &assigned_value.kind
        else {
            return false;
        };
        if !collection_items.is_empty() {
            return false;
        }
        let Some(value_type) = managed_value_type(&assigned_value.ty) else {
            return false;
        };
        let Some(layout) = self.fields(&value_type) else {
            return false;
        };
        if layout.is_empty() {
            return false;
        }
        let Some(corresponding_source) =
            try_project_corresponding_source(&written_target, whole_target, whole_source)
        else {
            return false;
        };

        let pairs: Vec<(FieldKey, SemanticExpression)>;
        if !members.is_empty() {
            if members.len() != arguments.len() || members.len() != layout.len() {
                return false;
            }
            let mut seen: HashSet<String> = HashSet::new();
            let mut collected: Vec<(FieldKey, SemanticExpression)> = Vec::new();
            for index in 0..members.len() {
                if !seen.insert(members[index].name.to_string()) {
                    return false;
                }
                collected.push((members[index].clone(), arguments[index].clone()));
            }
            if !layout
                .iter()
                .all(|item| seen.contains(item.key.name.as_ref()))
            {
                return false;
            }
            pairs = collected;
        } else {
            if arguments.len() != layout.len() {
                return false;
            }
            // NOTE(port): C# 此处回落只按布局顺序对应（注释说全标量，但代码
            // 不查标量型——照抄）。唯一性与全字段覆盖仍照查。
            let ctor_fields: Vec<FieldKey> = self
                .constructors
                .as_ref()
                .and_then(|trivial| {
                    trivial.trivial_constructor_fields(&value_type, arguments.len() as i32)
                })
                .filter(|verified| !verified.is_empty() && verified.len() == layout.len())
                .map(|verified| verified.iter().cloned().collect())
                .unwrap_or_else(|| {
                    let mut ordered: Vec<&ValueTypeField> = layout.iter().collect();
                    ordered.sort_by_key(|item| item.offset);
                    ordered.iter().map(|item| item.key.clone()).collect()
                });
            let mut seen: HashSet<String> = HashSet::new();
            let mut collected: Vec<(FieldKey, SemanticExpression)> = Vec::new();
            for (index, field) in ctor_fields.iter().enumerate() {
                if !seen.insert(field.name.to_string()) {
                    return false;
                }
                collected.push((field.clone(), arguments[index].clone()));
            }
            if !layout
                .iter()
                .all(|item| seen.contains(item.key.name.as_ref()))
            {
                return false;
            }
            pairs = collected;
        }

        for (field, raw_arg) in &pairs {
            let read = field_read(raw_arg).or_else(|| {
                let id = local_id_of(raw_arg)?;
                held.get(&id).cloned()
            });
            let Some((read_field, raw_owner)) = read else {
                return false;
            };
            if !FieldKey::same_definition(field, &read_field) {
                return false;
            }
            let owner = if copies.is_empty() {
                raw_owner
            } else {
                canonical_expr(&raw_owner, copies, 0)
            };
            if !same_storage(&owner, &written_target)
                && !same_storage(&owner, &corresponding_source)
            {
                return false;
            }
        }
        true
    }

    /// C# `CollapseIdentityInitializers`。
    fn collapse_identity_initializers(
        &self,
        statement: &StructuredStatement,
        held: &HeldMap,
        copies: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> StructuredStatement {
        let Some(semantic) = semantic_of(statement) else {
            return statement.clone();
        };
        let assigned_target: Option<Arc<SemanticExpression>> = match &semantic.kind {
            SemanticStatementKind::Assign { target, .. } => Some(target.clone()),
            _ => None,
        };
        let rewritten = SemanticExpressionMap::map_statement(&semantic, &|expr: Arc<
            SemanticExpression,
        >|
         -> Arc<
            SemanticExpression,
        > {
            let created_type = managed_value_type(&expr.ty);
            let SemanticExpressionKind::NewObject {
                members,
                arguments,
                collection_items,
                ..
            } = &expr.kind
            else {
                return expr;
            };
            if !collection_items.is_empty() {
                return expr;
            }
            let Some(created_type) = created_type else {
                return expr;
            };
            let Some(fields) = self.fields(&created_type) else {
                return expr;
            };
            if fields.is_empty() {
                return expr;
            }

            let target_members: Vec<FieldKey>;
            if !members.is_empty() {
                if members.len() != arguments.len() || members.len() < fields.len() {
                    return expr;
                }
                target_members = members.iter().cloned().collect();
            } else {
                if arguments.len() != fields.len() {
                    return expr;
                }
                let verified = self
                    .constructors
                    .as_ref()
                    .and_then(|trivial| {
                        trivial.trivial_constructor_fields(&created_type, arguments.len() as i32)
                    })
                    .filter(|verified| !verified.is_empty() && verified.len() == fields.len());
                if let Some(verified) = verified {
                    target_members = verified.iter().cloned().collect();
                } else {
                    // 无体可验时仅对全部同类型标量字段按布局顺序对应。
                    let mut ordered: Vec<&ValueTypeField> = fields.iter().collect();
                    ordered.sort_by_key(|item| item.offset);
                    if !ordered.iter().all(|item| {
                        matches!(
                            item.ty,
                            TypeConstraint::Float { .. } | TypeConstraint::Integer { .. }
                        )
                    }) {
                        return expr;
                    }
                    target_members = ordered.iter().map(|item| item.key.clone()).collect();
                }
            }

            let mut common_source: Option<Arc<SemanticExpression>> = None;
            let mut seen: HashSet<String> = HashSet::new();
            let mut used_held: Vec<i32> = Vec::new();
            for index in 0..target_members.len() {
                let arg = &arguments[index];
                let mut read = field_read(arg);
                if read.is_none()
                    && let Some(id) = local_id_of(arg)
                    && let Some(held_info) = held.get(&id)
                {
                    read = Some(held_info.clone());
                    used_held.push(id);
                }
                let Some((read_field, raw_source)) = read else {
                    return expr;
                };
                if !FieldKey::same_definition(&target_members[index], &read_field) {
                    return expr;
                }
                let source = if copies.is_empty() {
                    raw_source
                } else {
                    canonical_expr(&raw_source, copies, 0)
                };
                if !is_pure(&source) {
                    return expr;
                }
                let Some(src_type) = managed_value_type(&source.ty) else {
                    return expr;
                };
                if !TypeKey::same_definition(&src_type, &created_type) {
                    return expr;
                }
                match &common_source {
                    None => common_source = Some(source),
                    Some(existing) => {
                        if !same_storage(existing, &source) {
                            return expr;
                        }
                    }
                }
                seen.insert(read_field.name.to_string());
            }

            let Some(common_source) = common_source else {
                return expr;
            };
            if !fields
                .iter()
                .all(|item| seen.contains(item.key.name.as_ref()))
            {
                return expr;
            }

            self.absorbed.borrow_mut().extend(used_held);
            self.changed.set(true);
            assigned_target
                .as_ref()
                .and_then(|target| self.holder(&common_source, target, copies))
                .unwrap_or(common_source)
        });
        if rewritten == semantic {
            statement.clone()
        } else {
            StructuredStatement::Semantic {
                statement: rewritten,
                evidence: statement.evidence().clone(),
            }
        }
    }

    /// C# `Run`。
    fn run(
        &self,
        items: &[StructuredStatement],
        start: usize,
        held: &HeldMap,
        copies: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(Vec<StructuredStatement>, usize)> {
        let first = canonical_copy(copy_fn(&items[start], held), copies)?;
        let fields = self.fields(&first.field.declaring_type)?;
        if fields.is_empty() || !is_pure(&first.source) {
            return None;
        }
        if StructuralEquality::equal_expression(&first.source, &first.target) {
            return None;
        }
        let mut seen: HashSet<String> = HashSet::new();
        let mut skipped: Vec<StructuredStatement> = Vec::new();
        let mut through: Vec<i32> = Vec::new();
        let mut end = start;
        while end < items.len() && seen.len() < fields.len() {
            let next = canonical_copy(copy_fn(&items[end], held), copies);
            if let Some(next) = next.filter(|next| {
                TypeKey::same_definition(&next.field.declaring_type, &first.field.declaring_type)
                    && same_storage(&next.target, &first.target)
                    && same_storage(&next.source, &first.source)
            }) {
                seen.insert(next.field.name.to_string());
                if let Some(read) = held_read(&items[end], held) {
                    through.push(read);
                }
            } else if unrelated(&items[end], &first, held) {
                skipped.push(items[end].clone());
            } else {
                break;
            }
            end += 1;
        }
        if seen.len() != fields.len()
            || !fields
                .iter()
                .all(|item| seen.contains(item.key.name.as_ref()))
        {
            return None;
        }
        self.absorbed.borrow_mut().extend(through.iter().copied());
        let value = self
            .holder(&first.source, &first.target, copies)
            .unwrap_or_else(|| first.source.clone());
        let copy_statement = StructuredStatement::Semantic {
            statement: SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: first.target.clone(),
                    value,
                },
                evidence: first.statement.evidence().clone(),
            },
            evidence: first.statement.evidence().clone(),
        };
        let mut result = vec![copy_statement];
        result.extend(skipped);
        Some((result, end - start))
    }

    /// C# `Block`。
    fn block(
        &self,
        block: &StructuredStatement,
        initial_held: Option<HeldMap>,
    ) -> StructuredStatement {
        let items = block_items(block);
        let mut statements: Vec<StructuredStatement> = Vec::with_capacity(items.len());
        let mut held: HeldMap = initial_held.unwrap_or_default();
        let mut copies: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
        let mut whole: Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> = None;
        let mut index = 0usize;
        while index < items.len() {
            if let Some((whole_target, whole_source)) = whole.clone()
                && (copy_fn(&items[index], &held).is_some_and(|member| {
                    within(&member.target, &member.source, &whole_target, &whole_source)
                }) || self.is_identity_subfield_reconstruction(
                    &items[index],
                    &whole_target,
                    &whole_source,
                    &held,
                    &copies,
                ))
            {
                index += 1;
                self.changed.set(true);
                continue;
            }

            if let Some((cleared, cleared_length)) = self.zero_run(&items, index) {
                statements.push(cleared);
                for offset in 0..cleared_length {
                    self.forget(&mut held, &items[index + offset]);
                    forget_copies(&mut copies, &items[index + offset]);
                }
                index += cleared_length;
                self.changed.set(true);
                continue;
            }

            if let Some(assigned) = self.whole_into_sole_field(&items[index]) {
                statements.push(assigned);
                self.forget(&mut held, &items[index]);
                forget_copies(&mut copies, &items[index]);
                index += 1;
                self.changed.set(true);
                continue;
            }

            if index + 1 < items.len()
                && let Some(overwritten) = copy_fn(&items[index], &held)
                && let Some((next_whole, next_source)) = whole_assign(&items[index + 1])
                && within(
                    &overwritten.target,
                    &overwritten.source,
                    &next_whole,
                    &next_source,
                )
            {
                index += 1;
                self.changed.set(true);
                continue;
            }

            whole = match whole_assign(&items[index]) {
                Some(assigned) => Some(assigned),
                None => match whole.clone() {
                    Some((active_target, active_source))
                        if preserves_whole_copy(&items[index], &active_target, &active_source) =>
                    {
                        Some((active_target, active_source))
                    }
                    _ => None,
                },
            };

            if let Some((copy, length)) = self.run(&items, index, &held, &copies) {
                statements.extend(copy);
                for offset in 0..length {
                    self.forget(&mut held, &items[index + offset]);
                    forget_copies(&mut copies, &items[index + offset]);
                }
                index += length;
                self.changed.set(true);
                continue;
            }

            let current_item = self.collapse_identity_initializers(&items[index], &held, &copies);
            let propagated_held = match &current_item {
                StructuredStatement::If { condition, .. } => {
                    self.stack_held_across_condition(&held, condition)
                }
                _ => None,
            };
            self.forget(&mut held, &current_item);
            forget_copies(&mut copies, &current_item);
            hold(&mut held, &current_item);
            self.hold_copy(&mut copies, Some(&mut held), &current_item);
            statements.push(self.statement(&current_item, propagated_held));
            index += 1;
        }
        make_block(statements, block.evidence().clone())
    }

    /// C# `Statement`。
    fn statement(
        &self,
        statement: &StructuredStatement,
        propagated_held: Option<HeldMap>,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Semantic { .. } => self.rewrite_lambdas(statement),
            StructuredStatement::Block { .. } => self.block(statement, propagated_held),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: self.rewrite_expression_lambdas(condition.clone()),
                then: Box::new(self.block(then, propagated_held.clone())),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(self.block(otherwise, propagated_held.clone()))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(self.block(body, None)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(self.block(body, None)),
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
                body: Box::new(self.block(body, None)),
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
                body: Box::new(self.block(body, None)),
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
                body: Box::new(self.block(body, None)),
                evidence: evidence.clone(),
                is_lock: *is_lock,
            },
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => {
                let new_cases: Vec<StructuredStatement> = cases
                    .iter()
                    .map(|item| match item {
                        StructuredStatement::SwitchCase {
                            matches,
                            body,
                            evidence: case_evidence,
                            includes_default,
                        } => StructuredStatement::SwitchCase {
                            matches: matches.clone(),
                            body: Box::new(self.block(body, None)),
                            evidence: case_evidence.clone(),
                            includes_default: *includes_default,
                        },
                        other => other.clone(),
                    })
                    .collect();
                StructuredStatement::Switch {
                    selector: selector.clone(),
                    cases: Arc::from(new_cases),
                    default: Box::new(self.block(default, None)),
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
                body: Box::new(self.block(body, None)),
                handler: Box::new(self.block(handler, None)),
                evidence: evidence.clone(),
                exception: exception.clone(),
                catch_type: catch_type.clone(),
                is_finally: *is_finally,
                catches: catches.clone(),
                finally: finally.clone(),
                is_fault: *is_fault,
            },
            other => other.clone(),
        }
    }

    /// C# `RewriteLambdas`。
    fn rewrite_lambdas(&self, statement: &StructuredStatement) -> StructuredStatement {
        let Some(semantic) = semantic_of(statement) else {
            return statement.clone();
        };
        if !SemanticExpressionWalk::all_statement(&semantic)
            .iter()
            .any(|node| matches!(node.kind, SemanticExpressionKind::Lambda { .. }))
        {
            return statement.clone();
        }
        let rewritten =
            SemanticExpressionMap::map_statement(&semantic, &|node: Arc<SemanticExpression>| {
                self.rewrite_expression_lambdas(node)
            });
        if rewritten == semantic {
            statement.clone()
        } else {
            StructuredStatement::Semantic {
                statement: rewritten,
                evidence: statement.evidence().clone(),
            }
        }
    }

    /// C# `RewriteExpressionLambdas`。
    fn rewrite_expression_lambdas(
        &self,
        expression: Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Lambda {
            body,
            structured_body,
            ..
        } = &expression.kind
        else {
            return expression;
        };
        if let Some(lambda_body) = structured_body.as_deref() {
            let updated = self.block(lambda_body, None);
            if updated == *lambda_body {
                return expression;
            }
            let mut updated_expr = owned(&expression);
            if let SemanticExpressionKind::Lambda {
                structured_body: slot,
                ..
            } = &mut updated_expr.kind
            {
                *slot = Some(Box::new(updated));
            }
            return Arc::new(updated_expr);
        }
        if body.is_empty() {
            return expression;
        }
        let wrapped = make_block(
            body.iter()
                .map(|item| StructuredStatement::Semantic {
                    statement: item.clone(),
                    evidence: item.evidence.clone(),
                })
                .collect(),
            expression.evidence.clone(),
        );
        let updated = self.block(&wrapped, None);
        let updated_items = block_items(&updated);
        if updated != wrapped
            && updated_items
                .iter()
                .all(|item| matches!(item, StructuredStatement::Semantic { .. }))
        {
            let flat: Vec<SemanticStatement> = updated_items
                .iter()
                .filter_map(|item| match item {
                    StructuredStatement::Semantic { statement, .. } => Some(statement.clone()),
                    _ => None,
                })
                .collect();
            let mut updated_expr = owned(&expression);
            if let SemanticExpressionKind::Lambda { body: slot, .. } = &mut updated_expr.kind {
                *slot = Arc::from(flat);
            }
            return Arc::new(updated_expr);
        }
        expression
    }
}

/// C# `Deduplicated`。
fn deduplicated(body: &StructuredStatement, rewriter: &Rewriter) -> StructuredStatement {
    let aliases = rewriter.duplicate_copies(body);
    if aliases.is_empty() {
        return body.clone();
    }
    let kept = without_statement(body, &|statement: &StructuredStatement| {
        let Some((target, _)) = assign_parts(statement) else {
            return false;
        };
        local_id_of(&target).is_some_and(|id| aliases.contains_key(&id))
    });
    let none: Option<&fn(&SemanticStatement) -> SemanticStatement> = None;
    StructuredExpressionMap::map_block(
        &kept,
        &|node: Arc<SemanticExpression>| {
            if let Some(id) = local_id_of(&node)
                && let Some(first) = aliases.get(&id)
            {
                return first.clone();
            }
            node
        },
        none,
    )
}

/// C# `StructuredWholeValueCopyPass : IStructuredResugaringPass`。
pub struct StructuredWholeValueCopyPass {
    /// 见文件头 NOTE(port)：平凡构造器查找面槽位（默认 `None`）。
    constructors: Option<Arc<dyn ITrivialConstructorLookup + Send + Sync>>,
}

impl Default for StructuredWholeValueCopyPass {
    fn default() -> Self {
        Self { constructors: None }
    }
}

impl StructuredWholeValueCopyPass {
    pub fn new() -> Self {
        Self::default()
    }

    /// NOTE(port): 槽位接线面（C# 无对应构造——C# 经 `context.FieldLookup`
    /// 向下转型取该面；Rust 侧由装配点把同一适配器的这一面单独传入）。
    pub fn with_lookups(
        constructors: Option<Arc<dyn ITrivialConstructorLookup + Send + Sync>>,
    ) -> Self {
        Self { constructors }
    }
}

impl IStructuredResugaringPass for StructuredWholeValueCopyPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let Some(lookup) = context.field_lookup.clone() else {
            return body;
        };
        let rewriter = Rewriter::new(
            lookup,
            context.semantic.method.declaring_type.clone(),
            collect_escaped_locals(&body),
            self.constructors
                .clone()
                .or_else(|| context.trivial_constructors.clone()),
        );
        let mut current = ScalarizedValueMerge::merge(&body, &|ty: &TypeKey| rewriter.fields(ty));
        current = ScalarizedValueMerge::drop_restored_fields(&current, &|ty: &TypeKey| {
            rewriter.fields(ty)
        });
        current = deduplicated(&current, &rewriter);
        for _ in 0..4 {
            rewriter.changed.set(false);
            current = rewriter.block(&current, None);
            if !rewriter.changed.get() {
                break;
            }
        }
        let absorbed = rewriter.absorbed.borrow().clone();
        if !absorbed.is_empty() {
            let counts = StructuredExpressionWalk::count_locals(&current);
            current = without_absorbed(&current, &absorbed, &counts);
        }
        Box::new(current)
    }
}
