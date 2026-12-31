//! Port of `Khymics.Decompiler/Semantics/ValueTypeReinterpretation.cs`.
//!
//! 把布局相容的源值 S 按字段重建为目标值类型 T（`ldr q0 / str q0` 的整颗搬运）：
//! 来源只认纯读、目标与来源都不是泛型、字段逐一对应时按 `new T(...)` 重建。
//! 存在显式重叠联合字段或叶子对不上就不动。

use std::cell::Cell;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionRewrite,
    SemanticMethod, SemanticStatement, SemanticStatementKind, TypeConstraint, TypeConstraintShape,
};
use khymics_core::model::{FieldKey, TypeKey};

use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{IInstanceFieldLookup, ValueTypeField, is_primitive_value_type};
use super::value_image_decoding::ValueImageDecoding;

pub struct ValueTypeReinterpretation;

impl ValueTypeReinterpretation {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
        method_lookup: Option<&dyn super::float_bit_pattern_folding::IMethodDeclarationLookup>,
    ) -> SemanticMethod {
        let Some(lookup) = lookup else {
            return method;
        };
        let context = method.method.declaring_type.clone();
        let changed = Cell::new(false);

        let coerce =
            |value: &Arc<SemanticExpression>, wanted: &TypeConstraint| -> Arc<SemanticExpression> {
                let TypeConstraint::ManagedValue { ty: target, .. } = wanted else {
                    return value.clone();
                };
                let TypeConstraint::ManagedValue { ty: source, .. } = &value.ty else {
                    return value.clone();
                };
                // 来源里同一位移上就有一颗同种值类型的字段才整颗取；泛型实例不按字段重建（metadata 事实不足）。
                if TypeKey::same_definition(target, source)
                    || Self::is_generic(target)
                    || Self::is_generic(source)
                {
                    return value.clone();
                }
                if !Self::is_pure_read(value) {
                    return value.clone();
                }
                match Self::rebuild(value, target, source, lookup, method_lookup, &context) {
                    Some(rebuilt) => rebuilt,
                    None => value.clone(),
                }
            };

        let arguments_rewrite = |expression: Arc<SemanticExpression>| -> Arc<SemanticExpression> {
            match &expression.kind {
                SemanticExpressionKind::Call {
                    method,
                    display_name,
                    receiver,
                    arguments,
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
                } if !parameter_types.is_empty() && arguments.len() == parameter_types.len() => {
                    let new_arguments: Vec<SemanticExpression> = arguments
                        .iter()
                        .enumerate()
                        .map(|(index, argument)| {
                            let arg = Arc::new(argument.clone());
                            (*coerce(&arg, &parameter_types[index])).clone()
                        })
                        .collect();
                    if new_arguments == arguments.as_ref() {
                        return expression;
                    }
                    changed.set(true);
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Call {
                            method: method.clone(),
                            display_name: display_name.clone(),
                            receiver: receiver.clone(),
                            arguments: Arc::from(new_arguments),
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
                SemanticExpressionKind::NewObject {
                    object_type,
                    arguments,
                    parameter_types,
                    members,
                    collection_items,
                } if !parameter_types.is_empty() && arguments.len() == parameter_types.len() => {
                    let new_arguments: Vec<SemanticExpression> = arguments
                        .iter()
                        .enumerate()
                        .map(|(index, argument)| {
                            let arg = Arc::new(argument.clone());
                            (*coerce(&arg, &parameter_types[index])).clone()
                        })
                        .collect();
                    if new_arguments == arguments.as_ref() {
                        return expression;
                    }
                    changed.set(true);
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::NewObject {
                            object_type: object_type.clone(),
                            arguments: Arc::from(new_arguments),
                            parameter_types: parameter_types.clone(),
                            members: members.clone(),
                            collection_items: collection_items.clone(),
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
                _ => expression,
            }
        };

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            let mut block_changed = false;
            for statement in block.statements.iter() {
                let mut next =
                    SemanticExpressionRewrite::statement(statement, &arguments_rewrite, false);
                if let SemanticStatementKind::Assign { target, value } = &next.kind {
                    let coerced = coerce(value, &target.ty);
                    if !Arc::ptr_eq(&coerced, value) {
                        changed.set(true);
                        next = SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: target.clone(),
                                value: coerced,
                            },
                            evidence: next.evidence.clone(),
                        };
                    }
                }
                if next != *statement {
                    block_changed = true;
                }
                statements.push(next);
            }
            if block_changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        Arc::from(statements),
                        block.exception_successors.clone(),
                    ),
                );
            }
        }

        if rewritten.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }

    fn is_generic(ty: &TypeKey) -> bool {
        ty.is_constructed() || ty.name.contains('<') || ty.name.contains('`')
    }

    /// 可以重复取的读：局部、形参、它们（和 this）上的字段链、下标是常量或局部的数组元素。
    fn is_pure_read(value: &SemanticExpression) -> bool {
        match &value.kind {
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. } => true,
            SemanticExpressionKind::Field {
                is_static: true, ..
            } => true,
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => Self::is_pure_read(receiver),
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second: None,
                ..
            } => {
                Self::is_pure_read(array)
                    && matches!(
                        index.kind,
                        SemanticExpressionKind::Local { .. }
                            | SemanticExpressionKind::Parameter { .. }
                            | SemanticExpressionKind::Constant { .. }
                    )
            }
            _ => false,
        }
    }

    /// 按 T 的字段次序、从 S 的同位移同类型叶子构造一颗 T；存在显式重叠联合字段或叶子对不上就是 null。
    fn rebuild(
        value: &Arc<SemanticExpression>,
        target: &TypeKey,
        source: &TypeKey,
        lookup: &dyn IInstanceFieldLookup,
        method_lookup: Option<&dyn super::float_bit_pattern_folding::IMethodDeclarationLookup>,
        context: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        // 基元与枚举是标量本身（Int64 的 m_value、枚举的 value__ 不是能逐个写的字段），不按字段重建。
        if is_primitive_value_type(target) || is_primitive_value_type(source) {
            return None;
        }
        if let Some(layout) = lookup.value_type_instance_fields(target, Some(context))
            && (ValueImageDecoding::is_enum_layout(&layout)
                || Self::has_overlapping_fields(&layout, lookup, context))
        {
            return None;
        }
        if let Some(layout) = lookup.value_type_instance_fields(source, Some(context))
            && (ValueImageDecoding::is_enum_layout(&layout)
                || Self::has_overlapping_fields(&layout, lookup, context))
        {
            return None;
        }
        let size = lookup.unboxed_instance_size(target, Some(context))?;
        if lookup.unboxed_instance_size(source, Some(context)) != Some(size) {
            return None;
        }
        let source_leaves = Self::leaves(source, 0, lookup, context, 0)?;
        if source_leaves.is_empty() {
            return None;
        }

        let mut by_offset: IndexMap<i64, (Arc<[FieldKey]>, TypeConstraint)> = IndexMap::new();
        for (path, offset, leaf_type) in &source_leaves {
            // 若同偏移存在多个叶子（嵌套联合重叠），不能安全重建。
            if by_offset.contains_key(offset) {
                return None;
            }
            by_offset.insert(*offset, (path.clone(), leaf_type.clone()));
        }

        // 来源里同一位移上就有一颗同种值类型的字段（两边都有 Vector3 position）：整颗取它，不往里拆。
        let mut wholes: IndexMap<(i64, String), Arc<[FieldKey]>> = IndexMap::new();
        Self::collect_wholes(source, 0, &[], 0, lookup, context, &mut wholes);

        Self::build(
            target,
            0,
            0,
            value,
            lookup,
            method_lookup,
            context,
            &by_offset,
            &wholes,
        )
    }

    fn collect_wholes(
        ty: &TypeKey,
        start: i64,
        path: &[FieldKey],
        depth: i32,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        wholes: &mut IndexMap<(i64, String), Arc<[FieldKey]>>,
    ) {
        if depth > 4 {
            return;
        }
        let Some(fields) = lookup.value_type_instance_fields(ty, Some(context)) else {
            return;
        };
        if fields.is_empty() {
            return;
        }
        for field in fields.iter() {
            if let TypeConstraint::ManagedValue { ty: nested, .. } = &field.ty {
                let at = start + field.offset as i64;
                let mut nested_path: Vec<FieldKey> = path.to_vec();
                nested_path.push(field.key.clone());
                wholes
                    .entry((at, nested.full_name()))
                    .or_insert_with(|| Arc::from(nested_path.clone()));
                Self::collect_wholes(nested, at, &nested_path, depth + 1, lookup, context, wholes);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        ty: &TypeKey,
        start: i64,
        depth: i32,
        value: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        method_lookup: Option<&dyn super::float_bit_pattern_folding::IMethodDeclarationLookup>,
        context: &TypeKey,
        by_offset: &IndexMap<i64, (Arc<[FieldKey]>, TypeConstraint)>,
        wholes: &IndexMap<(i64, String), Arc<[FieldKey]>>,
    ) -> Option<Arc<SemanticExpression>> {
        if depth > 4 {
            return None;
        }
        let fields = lookup.value_type_instance_fields(ty, Some(context))?;
        if fields.is_empty() || Self::has_overlapping_fields(&fields, lookup, context) {
            return None;
        }

        let mut ordered: Vec<&ValueTypeField> = fields.iter().collect();
        ordered.sort_by_key(|field| field.offset);

        let mut arguments: Vec<SemanticExpression> = Vec::with_capacity(ordered.len());
        let mut parameters: Vec<TypeConstraint> = Vec::with_capacity(ordered.len());
        let mut members: Vec<FieldKey> = Vec::with_capacity(ordered.len());
        for field in &ordered {
            let at = start + field.offset as i64;
            let argument: Arc<SemanticExpression> = match &field.ty {
                TypeConstraint::ManagedValue { ty: whole, .. }
                    if wholes.contains_key(&(at, whole.full_name())) =>
                {
                    let whole_path = wholes.get(&(at, whole.full_name())).unwrap();
                    Self::aggregate(value, whole_path, |key| {
                        Self::node_type(key, lookup, context, value)
                    })
                }
                TypeConstraint::ManagedValue { ty: nested, .. }
                    if !Self::is_value_layout(nested, lookup, context) =>
                {
                    Self::build(
                        nested,
                        at,
                        depth + 1,
                        value,
                        lookup,
                        method_lookup,
                        context,
                        by_offset,
                        wholes,
                    )?
                }
                _ => {
                    let (leaf_path, leaf_type) = by_offset.get(&at)?;
                    if !TypeConstraintShape::same(Some(leaf_type), Some(&field.ty)) {
                        return None;
                    }
                    let leaf_path = leaf_path.clone();
                    let leaf_type = leaf_type.clone();
                    Self::aggregate(value, &leaf_path, |key| {
                        Self::field_type(key, &leaf_path, &leaf_type, lookup, context, value)
                    })
                }
            };
            arguments.push((*argument).clone());
            parameters.push(field.ty.clone());
            members.push(field.key.clone());
        }

        let constraint = TypeConstraint::ManagedValue {
            ty: ty.clone(),
            evidence: value.evidence.clone(),
        };
        // 仅当元数据确认存在同签名位置构造函数时才发位置构造，否则发成员对象初始化器。
        let param_options: Vec<Option<TypeConstraint>> =
            parameters.iter().map(|param| Some(param.clone())).collect();
        let has_matching_ctor = method_lookup.is_none()
            || method_lookup.is_some_and(|m| m.declares_method(ty, ".ctor", false, &param_options));
        Some(Arc::new(SemanticExpression::new(
            SemanticExpressionKind::NewObject {
                object_type: ty.clone(),
                arguments: Arc::from(arguments),
                parameter_types: Arc::from(parameters),
                members: if has_matching_ctor {
                    Arc::from(Vec::new())
                } else {
                    Arc::from(members)
                },
                collection_items: Arc::from(Vec::new()),
            },
            constraint,
            value.evidence.clone(),
        )))
    }

    fn is_value_layout(ty: &TypeKey, lookup: &dyn IInstanceFieldLookup, context: &TypeKey) -> bool {
        lookup
            .value_type_instance_fields(ty, Some(context))
            .is_some_and(|fields| ValueImageDecoding::is_enum_layout(&fields))
    }

    fn aggregate<F>(
        value: &Arc<SemanticExpression>,
        path: &[FieldKey],
        mut node_type: F,
    ) -> Arc<SemanticExpression>
    where
        F: FnMut(&FieldKey) -> TypeConstraint,
    {
        let mut receiver = value.clone();
        for key in path {
            let ty = node_type(key);
            receiver = Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Field {
                    key: key.clone(),
                    receiver: Some(receiver),
                    is_static: false,
                },
                ty,
                value.evidence.clone(),
            ));
        }
        receiver
    }

    // 整颗取的那一层（值类型字段）：类型按 metadata 查。
    fn node_type(
        key: &FieldKey,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        value: &SemanticExpression,
    ) -> TypeConstraint {
        lookup
            .value_type_instance_fields(&key.declaring_type, Some(context))
            .and_then(|fields| {
                fields
                    .iter()
                    .find(|field| field.key.name == key.name)
                    .map(|field| field.ty.clone())
            })
            .unwrap_or_else(|| TypeConstraint::unknown(value.evidence.clone()))
    }

    // 叶子路径上中间几层的类型按 metadata 查；最后一层就是叶子的类型。
    fn field_type(
        key: &FieldKey,
        leaf_path: &[FieldKey],
        leaf_type: &TypeConstraint,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        value: &SemanticExpression,
    ) -> TypeConstraint {
        if leaf_path.last() == Some(key) {
            return leaf_type.clone();
        }
        Self::node_type(key, lookup, context, value)
    }

    /// 检查值类型是否存在 [StructLayout(Explicit)] 字段区间重叠。
    fn has_overlapping_fields(
        fields: &[ValueTypeField],
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> bool {
        if fields.len() <= 1 {
            return false;
        }
        let mut ordered: Vec<&ValueTypeField> = fields.iter().collect();
        ordered.sort_by_key(|field| field.offset);
        for pair in ordered.windows(2) {
            let current_width = Self::field_span_bytes(&pair[0].ty, lookup, context);
            if pair[1].offset < pair[0].offset + current_width {
                return true;
            }
        }
        false
    }

    fn field_span_bytes(
        ty: &TypeConstraint,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> i32 {
        match ty {
            TypeConstraint::Integer { width: 1, .. } => 1,
            TypeConstraint::Integer { width, .. } if *width > 0 => (*width / 8).max(1),
            TypeConstraint::Float { width, .. } if *width > 0 => (*width / 8).max(1),
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } => (*width / 8).max(1),
                _ => 1,
            },
            TypeConstraint::ManagedReference { .. }
            | TypeConstraint::ManagedByRef { .. }
            | TypeConstraint::NativePointer { .. } => 8,
            TypeConstraint::ManagedValue { ty: nested, .. } => lookup
                .unboxed_instance_size(nested, Some(context))
                .filter(|size| *size > 0)
                .unwrap_or(1),
            _ => 1,
        }
    }

    /// 值类型摊平成叶子（不再是结构体的字段；枚举是叶子）：路径、相对起点的位移、类型。量不出就是 null。
    fn leaves(
        ty: &TypeKey,
        start: i64,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        depth: i32,
    ) -> Option<Vec<(Arc<[FieldKey]>, i64, TypeConstraint)>> {
        if depth > 4 {
            return None;
        }
        let fields = lookup.value_type_instance_fields(ty, Some(context))?;
        if fields.is_empty() {
            return None;
        }

        let mut result: Vec<(Arc<[FieldKey]>, i64, TypeConstraint)> = Vec::new();
        for field in fields.iter() {
            if let TypeConstraint::ManagedValue { ty: nested, .. } = &field.ty
                && !Self::is_value_layout(nested, lookup, context)
            {
                let inner = Self::leaves(
                    nested,
                    start + field.offset as i64,
                    lookup,
                    context,
                    depth + 1,
                )?;
                for (path, offset, leaf_type) in inner {
                    let mut next_path: Vec<FieldKey> = vec![field.key.clone()];
                    next_path.extend(path.iter().cloned());
                    result.push((Arc::from(next_path), offset, leaf_type));
                }
                continue;
            }
            result.push((
                Arc::from(vec![field.key.clone()]),
                start + field.offset as i64,
                field.ty.clone(),
            ));
        }
        Some(result)
    }
}
