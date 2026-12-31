//! Port of `Khymics.Decompiler/Structuring/StructuredFieldOwnerPass.cs`
//! (280 lines): 局部的声明类型和挂在它上面的字段对不上。
//!
//! - 局部声明是值类型 S、字段属于别的值类型 V：V 里的位移就是 S 里的位移，
//!   按 S 的布局重新解出字段（`ray.m_Direction`）。
//! - 局部声明是标量、有字段读写、赋进来的值都是同一个值类型：局部就是那个值类型。
//!
//! NOTE(port): C# 两处外部面在 Rust 侧未落地，按既有兄弟文件惯例处理：
//! 1. Emit 层 `DeclaredMemberCollector.LocalTypes(body)` 尚未移植到 Rust；此处复刻
//!    `structured_word_projection_pass.rs` 的本地近似（观察全部局部出现、Conflict 时用
//!    方法符号表种子、Unknown 时以符号表声明升级），`local_types` 即该桩。
//! 2. Emit 层 `CSharpTypeRenderer::render_name(ty)` 尚未落地；`render_name` 桩暂以
//!    `crate::semantics::semantic_dump::type_name` 近似（同 `pass_hits.rs` /
//!    `structured_guard_constant_pass.rs` 的既有做法，仅做两臂渲染名相等比较）。
//! Emit 落地后换为 `DeclaredMemberCollector::local_types` / `CSharpTypeRenderer::render_name`。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    InlinedAccessorKind, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap as CoreExprMap, SemanticExpressionRewrite, SemanticMethod,
    SemanticStatement, SemanticStatementKind, TypeConstraint, TypeConstraintShape,
};
use khymics_core::model::{FieldKey, TypeKey};

use crate::semantics::callee_outlining_facts::ICalleeOutliningFacts;
use crate::semantics::instance_offset_fields::InstanceOffsetFields;
use crate::semantics::semantic_constants::SemanticConstants;
use crate::semantics::semantic_dump;
use crate::semantics::semantic_resolvers::IInstanceFieldLookup;

use super::scalarized_value_merge::ScalarizedValueMerge;
use super::structured_ast::StructuredStatement;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredFieldOwnerPass : IStructuredResugaringPass`。
pub struct StructuredFieldOwnerPass;

impl Default for StructuredFieldOwnerPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredFieldOwnerPass {
    pub fn new() -> Self {
        Self
    }

    fn rewrite_core(
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let Some(lookup) = context.field_lookup.as_deref() else {
            return body;
        };
        let declaring = context.semantic.method.declaring_type.clone();
        let mut locals = Self::local_types(&body, &context.semantic);

        // 标量局部上的字段 + 赋进来的都是那个值类型。
        let mut field_owners: HashMap<i32, TypeKey> = HashMap::new();
        for node in StructuredExpressionWalk::all(&body) {
            if let SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static: false,
            } = &node.kind
                && let SemanticExpressionKind::Local { id, .. } = &receiver.kind
                && let Some(ty) = locals.get(id)
                && matches!(
                    ty,
                    TypeConstraint::Float { .. } | TypeConstraint::Integer { .. }
                )
                && lookup.is_value_type(&key.declaring_type, Some(&declaring)) == Some(true)
            {
                field_owners.insert(*id, key.declaring_type.clone());
            }
        }

        let owner_ids: Vec<i32> = field_owners.keys().copied().collect();
        for id in owner_ids {
            let owner = field_owners.get(&id).expect("checked").clone();
            let values: Vec<Arc<SemanticExpression>> = StructuredExpressionWalk::semantics(&body)
                .iter()
                .filter_map(|statement| {
                    if let SemanticStatementKind::Assign { target, value } = &statement.kind
                        && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
                        && *target_id == id
                    {
                        Some(value.clone())
                    } else {
                        None
                    }
                })
                .collect();
            // 有的赋值右值定型还停在寄存器宽度上（`Vector3.zero` 读成 f128），只要没有别的托管类型。
            let any_owner_value = values.iter().any(|value| {
                matches!(
                    &Self::unwrapped(value).ty,
                    TypeConstraint::ManagedValue { ty: held, .. }
                        if TypeKey::same_definition(held, &owner)
                )
            });
            let any_other = values.iter().any(|value| {
                let ty = &Self::unwrapped(value).ty;
                matches!(ty, TypeConstraint::ManagedReference { .. })
                    || matches!(
                        ty,
                        TypeConstraint::ManagedValue { ty: other, .. }
                            if !TypeKey::same_definition(other, &owner)
                    )
            });
            if !any_owner_value || any_other {
                field_owners.remove(&id);
            }
        }

        let mut retyped = if field_owners.is_empty() {
            (*body).clone()
        } else {
            StructuredExpressionMap::map_block(
                &body,
                &|node: Arc<SemanticExpression>| {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind
                        && let Some(owner) = field_owners.get(id)
                    {
                        let mut rewritten = (*node).clone();
                        rewritten.ty = TypeConstraint::ManagedValue {
                            ty: owner.clone(),
                            evidence: node.evidence.clone(),
                        };
                        Arc::new(rewritten)
                    } else {
                        node
                    }
                },
                None::<&fn(&SemanticStatement) -> SemanticStatement>,
            )
        };
        if !field_owners.is_empty() {
            retyped = StructuredExpressionMap::map_block(
                &retyped,
                &|node: Arc<SemanticExpression>| node,
                Some(&|statement: &SemanticStatement| -> SemanticStatement {
                    if let SemanticStatementKind::Assign { target, value } = &statement.kind
                        && let SemanticExpressionKind::Local { id, .. } = &target.kind
                        && field_owners.contains_key(id)
                    {
                        let mut rewritten = statement.clone();
                        if let SemanticStatementKind::Assign { value: slot, .. } =
                            &mut rewritten.kind
                        {
                            *slot = Arc::new(Self::unwrapped(value).clone());
                        }
                        return rewritten;
                    }
                    statement.clone()
                }),
            );
            locals = Self::local_types(&retyped, &context.semantic);
        }

        // 局部唯一的定义是一次调用，结果是引用类型 C；局部却定成了与 C 没有继承关系的 D：
        // 以定义为准，挂在 D 上的字段按位移在 C 里重解。
        let mut defined_as: HashMap<i32, TypeKey> = HashMap::new();
        if let Some(hierarchy) = context.callees.as_deref() {
            for assign in StructuredExpressionWalk::semantics(&retyped) {
                let SemanticStatementKind::Assign { target, value } = &assign.kind else {
                    continue;
                };
                let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                    continue;
                };
                let TypeConstraint::ManagedReference {
                    ty: Some(declared), ..
                } = &target.ty
                else {
                    continue;
                };
                let SemanticExpressionKind::Call { .. } = &value.kind else {
                    continue;
                };
                let TypeConstraint::ManagedReference {
                    ty: Some(result), ..
                } = &value.ty
                else {
                    continue;
                };
                let (declared, result, id) = (declared.clone(), result.clone(), *id);
                if !TypeKey::same_definition(&declared, &result)
                    && !Self::related(&declared, &result, hierarchy)
                    && ScalarizedValueMerge::writes(&retyped, id) == 1
                {
                    defined_as.insert(id, result);
                }
            }
        }

        let repaired = |node: Arc<SemanticExpression>| -> Arc<SemanticExpression> {
            Self::repaired(
                node,
                &defined_as,
                &locals,
                lookup,
                &declaring,
                &context.semantic,
            )
        };
        let mapped = StructuredExpressionMap::map_block(
            &retyped,
            &repaired,
            Some(&|statement: &SemanticStatement| -> SemanticStatement {
                let mapped_stmt = CoreExprMap::map_statement(statement, &repaired);
                if let SemanticStatementKind::Assign {
                    target: written, ..
                } = &mapped_stmt.kind
                {
                    let written = written.clone();
                    let mut rewritten = mapped_stmt.clone();
                    if let SemanticStatementKind::Assign { target: slot, .. } = &mut rewritten.kind
                    {
                        *slot = SemanticExpressionRewrite::expression(written, &repaired, true);
                    }
                    return rewritten;
                }
                // 折回成内联设值器的字段写。
                if let SemanticStatementKind::Expression { value } = &mapped_stmt.kind
                    && let SemanticExpressionKind::Call {
                        inlined_accessor: InlinedAccessorKind::Setter,
                        inlined_field: Some(backing),
                        receiver: Some(holder),
                        arguments,
                        ..
                    } = &value.kind
                    && arguments.len() == 1
                {
                    let stored = Arc::new(arguments[0].clone());
                    let field = Arc::new(SemanticExpression::new(
                        SemanticExpressionKind::Field {
                            key: backing.clone(),
                            receiver: Some(holder.clone()),
                            is_static: false,
                        },
                        stored.ty.clone(),
                        value.evidence.clone(),
                    ));
                    let fixed = repaired(field.clone());
                    if !Arc::ptr_eq(&fixed, &field) {
                        return SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: fixed,
                                value: stored,
                            },
                            evidence: mapped_stmt.evidence.clone(),
                        };
                    }
                }
                mapped_stmt
            }),
        );
        Box::new(mapped)
    }

    /// NOTE(port): `DeclaredMemberCollector::local_types` 桩（见文件头）。
    fn local_types(
        body: &StructuredStatement,
        method: &SemanticMethod,
    ) -> HashMap<i32, TypeConstraint> {
        fn observe(
            joined: &mut HashMap<i32, TypeConstraint>,
            conflicting: &mut HashSet<i32>,
            id: i32,
            ty: &TypeConstraint,
        ) {
            if conflicting.contains(&id) {
                return;
            }
            match joined.get(&id) {
                None => {
                    joined.insert(id, ty.clone());
                }
                Some(existing) if existing == ty => {}
                Some(existing) => {
                    let conflict = TypeConstraint::Conflict {
                        left: Box::new(existing.clone()),
                        right: Box::new(ty.clone()),
                        evidence: ty.evidence().clone(),
                    };
                    joined.insert(id, conflict);
                    conflicting.insert(id);
                }
            }
        }

        let mut joined: HashMap<i32, TypeConstraint> = HashMap::new();
        let mut conflicting: HashSet<i32> = HashSet::new();
        for node in StructuredExpressionWalk::all(body) {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                let id = *id;
                if matches!(node.ty, TypeConstraint::Conflict { .. }) {
                    if let Some(symbol) = method.locals.try_get(id)
                        && !matches!(
                            symbol.declared_type,
                            TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
                        )
                    {
                        let seeded = symbol.declared_type.clone();
                        observe(&mut joined, &mut conflicting, id, &seeded);
                    }
                } else {
                    observe(&mut joined, &mut conflicting, id, &node.ty.clone());
                }
            }
        }
        for (id, symbol) in method.locals.symbols().iter() {
            if !matches!(
                symbol.declared_type,
                TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
            ) && matches!(joined.get(id), Some(TypeConstraint::Unknown { .. }))
            {
                joined.insert(*id, symbol.declared_type.clone());
            }
        }
        joined
    }

    /// NOTE(port): `CSharpTypeRenderer::render_name` 桩（见文件头）。
    fn render_name(ty: &TypeConstraint) -> String {
        semantic_dump::type_name(ty)
    }

    fn getter_fold(node: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::Call {
            inlined_accessor: InlinedAccessorKind::Getter,
            inlined_field: Some(backing),
            receiver: Some(holder),
            ..
        } = &node.kind
        {
            return Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Field {
                    key: backing.clone(),
                    receiver: Some(holder.clone()),
                    is_static: false,
                },
                node.ty.clone(),
                node.evidence.clone(),
            ));
        }
        node.clone()
    }

    fn defined(
        node: &Arc<SemanticExpression>,
        defined_as: &HashMap<i32, TypeKey>,
        lookup: &dyn IInstanceFieldLookup,
        declaring: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        let read = Self::getter_fold(node);
        let SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            is_static: false,
            ..
        } = &read.kind
        else {
            return None;
        };
        let SemanticExpressionKind::Local { id, .. } = &receiver.kind else {
            return None;
        };
        let result = defined_as.get(id)?;
        if TypeKey::same_definition(&key.declaring_type, result) {
            return None;
        }
        let offset = lookup.instance_field_offset(key)?;
        let binding = lookup.find_instance_field(result, offset, Some(declaring))?;
        let mut new_receiver = (**receiver).clone();
        new_receiver.ty = TypeConstraint::ManagedReference {
            ty: Some(result.clone()),
            evidence: receiver.evidence.clone(),
        };
        Some(Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Field {
                key: binding.key.clone(),
                receiver: Some(Arc::new(new_receiver)),
                is_static: false,
            },
            binding.ty.clone(),
            read.evidence.clone(),
        )))
    }

    fn repaired(
        node: Arc<SemanticExpression>,
        defined_as: &HashMap<i32, TypeKey>,
        locals: &HashMap<i32, TypeConstraint>,
        lookup: &dyn IInstanceFieldLookup,
        declaring: &TypeKey,
        method: &SemanticMethod,
    ) -> Arc<SemanticExpression> {
        if !defined_as.is_empty()
            && let Some(defined) = Self::defined(&node, defined_as, lookup, declaring)
        {
            return defined;
        }

        // 尾合并的字段写/读：`(baseExpr + constOffset).field` 恒等于 `baseExpr.<fOff + constOffset>`。
        if let SemanticExpressionKind::Field {
            key: shifted_key,
            receiver: Some(shifted_receiver),
            is_static: false,
            ..
        } = &node.kind
            && let Some((base_expr, delta)) = Self::try_split_base_plus_offset(shifted_receiver)
            && delta > 0
            && let Some(base_type) = Self::receiver_type_of(&base_expr, locals, method)
            && TypeKey::same_definition(&base_type, &shifted_key.declaring_type)
            && let Some(base_field_offset) =
                Self::field_offset_of(shifted_key, &base_type, lookup, declaring)
            && let Some(rebased) = InstanceOffsetFields::resolve(
                &base_type,
                base_field_offset + delta,
                &base_expr,
                lookup,
                Some(declaring),
                &node.evidence,
                None,
            )
            && TypeConstraintShape::same(Some(&rebased.ty), Some(&node.ty))
        {
            return Arc::new(rebased);
        }

        // 字段读落在两臂的选择上，一臂是这个类型、另一臂已经是字段的类型。
        if let SemanticExpressionKind::Field {
            key: selected,
            receiver: Some(receiver),
            is_static: false,
            ..
        } = &node.kind
            && let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &receiver.kind
            && name.as_ref() == "ssa.select"
            && arguments.len() == 3
        {
            let (chosen, when_true, when_false) = (
                arguments[0].clone(),
                arguments[1].clone(),
                arguments[2].clone(),
            );
            let holds = |arm: &SemanticExpression| -> bool {
                matches!(&arm.ty, TypeConstraint::ManagedValue { ty: arm_type, .. } if TypeKey::same_definition(arm_type, &selected.declaring_type))
            };
            let is_same_render = |arm: &SemanticExpression| -> bool {
                Self::render_name(&arm.ty) == Self::render_name(&node.ty)
            };
            let field_on = |arm: &SemanticExpression| -> SemanticExpression {
                let mut field = (*node).clone();
                if let SemanticExpressionKind::Field { receiver: slot, .. } = &mut field.kind {
                    *slot = Some(Arc::new(arm.clone()));
                }
                field
            };
            if holds(&when_true) && !holds(&when_false) && is_same_render(&when_false) {
                let mut rewritten = (**receiver).clone();
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    arguments: args, ..
                } = &mut rewritten.kind
                {
                    *args = Arc::from(vec![chosen, field_on(&when_true), when_false]);
                }
                rewritten.ty = node.ty.clone();
                return Arc::new(rewritten);
            }
            if holds(&when_false) && !holds(&when_true) && is_same_render(&when_true) {
                let mut rewritten = (**receiver).clone();
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    arguments: args, ..
                } = &mut rewritten.kind
                {
                    *args = Arc::from(vec![chosen, when_true, field_on(&when_false)]);
                }
                rewritten.ty = node.ty.clone();
                return Arc::new(rewritten);
            }
        }

        // 折回成内联取值器的字段读一样按它的后备字段算。
        let read = Self::getter_fold(&node);
        let SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            is_static: false,
            ..
        } = &read.kind
        else {
            return node;
        };
        let SemanticExpressionKind::Local { id, .. } = &receiver.kind else {
            return node;
        };
        let Some(ty) = locals.get(id) else {
            return node;
        };
        let TypeConstraint::ManagedValue { ty: held, .. } = ty else {
            return node;
        };
        if TypeKey::same_definition(held, &key.declaring_type) {
            return node;
        }
        if lookup.is_value_type(&key.declaring_type, Some(declaring)) != Some(true) {
            return node;
        }
        let Some(layout) = lookup.value_type_instance_fields(&key.declaring_type, Some(declaring))
        else {
            return node;
        };
        let Some(member) = layout.iter().find(|item| item.key.name == key.name) else {
            return node;
        };
        let member_offset = member.offset;
        let Some(own) = lookup.value_type_instance_fields(held, Some(declaring)) else {
            return node;
        };
        if own.is_empty() || own.iter().any(|item| item.key.name == key.name) {
            return node;
        }
        match InstanceOffsetFields::resolve(
            held,
            member_offset as i64,
            receiver,
            lookup,
            Some(declaring),
            &read.evidence,
            None,
        ) {
            Some(resolved) if TypeConstraintShape::same(Some(&resolved.ty), Some(&read.ty)) => {
                Arc::new(resolved)
            }
            _ => node,
        }
    }

    fn try_split_base_plus_offset(
        expression: &Arc<SemanticExpression>,
    ) -> Option<(Arc<SemanticExpression>, i64)> {
        match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add") => {
                if let Some(offset) = SemanticConstants::try_int64(right) {
                    return Some((left.clone(), offset));
                }
                if let Some(offset) = SemanticConstants::try_int64(left) {
                    return Some((right.clone(), offset));
                }
                None
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ptr.add" | "arm64.add") && arguments.len() == 2 => {
                if let Some(offset) = SemanticConstants::try_int64(&arguments[1]) {
                    return Some((Arc::new(arguments[0].clone()), offset));
                }
                if let Some(offset) = SemanticConstants::try_int64(&arguments[0]) {
                    return Some((Arc::new(arguments[1].clone()), offset));
                }
                None
            }
            _ => None,
        }
    }

    /// C# `ReceiverTypeOf(expression, locals, method)`。
    fn receiver_type_of(
        expression: &Arc<SemanticExpression>,
        locals: &HashMap<i32, TypeConstraint>,
        method: &SemanticMethod,
    ) -> Option<TypeKey> {
        let owned_ty: TypeConstraint;
        let ty: &TypeConstraint = match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => locals.get(id).unwrap_or(&expression.ty),
            SemanticExpressionKind::Parameter { index, .. } => {
                match method.parameters.iter().find(|parameter| {
                    matches!(&parameter.kind, SemanticExpressionKind::Parameter { index: parameter_index, .. } if parameter_index == index)
                }) {
                    Some(parameter) => &parameter.ty,
                    None => {
                        owned_ty = expression.ty.clone();
                        &owned_ty
                    }
                }
            }
            _ => &expression.ty,
        };
        match ty {
            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
            TypeConstraint::ManagedReference {
                ty: Some(reference),
                ..
            } => Some(reference.clone()),
            TypeConstraint::ManagedByRef {
                ty: Some(by_ref), ..
            } => Some(by_ref.clone()),
            _ => None,
        }
    }

    fn field_offset_of(
        field: &FieldKey,
        owner: &TypeKey,
        lookup: &dyn IInstanceFieldLookup,
        declaring: &TypeKey,
    ) -> Option<i64> {
        if let Some(value_fields) = lookup.value_type_instance_fields(owner, Some(declaring))
            && !value_fields.is_empty()
            && let Some(found) = value_fields.iter().find(|item| item.key.name == field.name)
        {
            return Some(found.offset as i64);
        }
        lookup.instance_field_offset(field)
    }

    /// 两个类型沿基类链能走到对方（派生 / 基类关系，向上转型或向下转型）。
    fn related(
        left: &TypeKey,
        right: &TypeKey,
        hierarchy: &(dyn ICalleeOutliningFacts + Send + Sync),
    ) -> bool {
        fn reaches(
            from: &TypeKey,
            to: &TypeKey,
            hierarchy: &(dyn ICalleeOutliningFacts + Send + Sync),
        ) -> bool {
            let mut current: Option<TypeKey> = Some(from.clone());
            for _depth in 0..16 {
                let Some(ty) = current else { break };
                if TypeKey::same_definition(&ty, to) {
                    return true;
                }
                current = hierarchy.base_type(&ty);
            }
            false
        }
        reaches(left, right, hierarchy)
            || reaches(right, left, hierarchy)
            || hierarchy.base_type(left).is_none()
            || hierarchy.base_type(right).is_none()
    }

    fn unwrapped(value: &SemanticExpression) -> &SemanticExpression {
        let mut current = value;
        loop {
            match &current.kind {
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(operator.as_ref(), "cast" | "reinterpret") =>
                {
                    current = operand.as_ref();
                }
                _ => return current,
            }
        }
    }
}

impl IStructuredResugaringPass for StructuredFieldOwnerPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Self::rewrite_core(body, context)
    }
}
