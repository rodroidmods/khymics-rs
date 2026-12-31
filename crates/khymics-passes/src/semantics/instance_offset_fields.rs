//! Port of `Khymics.Decompiler/Semantics/InstanceOffsetFields.cs` (774 lines).
//!
//! 按「对象 + 常量位移」找回实例字段。
//!
//! NOTE(port): C# `lookup is IValueTypePartLookup parts; parts.FindInstanceFieldByLayoutIndex(…)`
//! 循环在 Rust 里以 `value_type_instance_fields(…)` 的布局数组等价表达（数组下标即布局序号）；
//! 数组取不到时走 C# 的另一分支（`FindInstanceField(owner, 0, …)` / HFA 返回 null）。

use std::collections::HashSet;
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk, SemanticMethod,
    SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::{FieldKey, TypeKey};

use super::semantic_constants::SemanticConstants;
use super::semantic_resolvers::{IInstanceFieldLookup, IStaticFieldLookup};
use super::shared_generic_use_folding::SharedGenericUseFolding;
use super::unknown_memory_proof::UnknownMemoryProof;

pub struct InstanceOffsetFields;

impl InstanceOffsetFields {
    pub const FLOAT32_STRIDE: i32 = 4;
    pub const MAX_HFA_COMPONENTS: i32 = 4;
    pub const OBJECT_HEADER: i64 = 16;

    /// AAPCS64 把相邻同宽整数收进 `ldp w,w` / `ldr q` 时的字节步长。
    pub fn integer_byte_stride(width_bits: i32) -> i32 {
        if width_bits <= 8 { 1 } else { width_bits / 8 }
    }

    /// 栈上值类型局部有时带着假 `Il2CppObject` 头：按装箱布局查的局部集合。
    pub fn boxed_stack_locals(
        method: &SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
    ) -> HashSet<i32> {
        let mut boxed: HashSet<i32> = HashSet::new();
        let mut header_evidence: HashSet<i32> = HashSet::new();
        let mut stores: Vec<(i32, TypeKey, i64)> = Vec::new();
        let mut field_writes: Vec<(i32, FieldKey)> = Vec::new();
        let mut produced_unboxed: HashSet<i32> = HashSet::new();
        let mut produced_elsewhere: HashSet<i32> = HashSet::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            // 局部的定义本身就说明它是不是装箱的。
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && matches!(target.ty, TypeConstraint::ManagedValue { .. })
            {
                if Self::is_unboxed_producer(value) {
                    produced_unboxed.insert(*id);
                } else {
                    produced_elsewhere.insert(*id);
                }
            }

            // 经 sret 写进局部的结构体返回值。
            if let SemanticStatementKind::Expression { value } = &statement.kind
                && let SemanticExpressionKind::Call {
                    structure_return: Some(buffer),
                    ..
                } = &value.kind
                && let SemanticExpressionKind::Local { id, .. } = &buffer.kind
                && matches!(buffer.ty, TypeConstraint::ManagedValue { .. })
            {
                produced_unboxed.insert(*id);
            }

            // 按值返回的值类型局部。
            if let SemanticStatementKind::Return {
                value: Some(returned),
                ..
            } = &statement.kind
                && let Some(local_id) = Self::returned_value_local(returned)
            {
                produced_unboxed.insert(local_id);
            }

            for expression in SemanticExpressionWalk::all_statement(statement) {
                // 直接当值类型实例方法接收者用的局部。
                if let SemanticExpressionKind::Call {
                    receiver: Some(receiver),
                    ..
                } = &expression.kind
                    && let SemanticExpressionKind::Local { id, .. } = &receiver.kind
                    && matches!(receiver.ty, TypeConstraint::ManagedValue { .. })
                {
                    produced_unboxed.insert(*id);
                }
                // 按值交给调用的实参。
                if let SemanticExpressionKind::Call { arguments, .. } = &expression.kind {
                    for argument in arguments.iter() {
                        if let SemanticExpressionKind::Local { id, .. } = &argument.kind
                            && matches!(argument.ty, TypeConstraint::ManagedValue { .. })
                        {
                            produced_unboxed.insert(*id);
                        }
                    }
                }
            }

            if let Some((stored_id, stored_ty, offset, value)) =
                Self::try_stack_local_store(statement)
                && let Some(stored_type_key) = Self::value_type_key(&stored_ty)
            {
                stores.push((stored_id, stored_type_key.clone(), offset));
                if offset == Self::OBJECT_HEADER
                    && Self::is_boxed_header_write(&value)
                    && (matches!(stored_ty, TypeConstraint::ManagedValue { .. })
                        || lookup.is_some_and(|l| {
                            l.find_instance_field(&stored_type_key, 0, context)
                                .is_some()
                        }))
                    && !lookup.is_some_and(|l| {
                        Self::unboxed_field_at(
                            stored_type_key.clone(),
                            Self::OBJECT_HEADER,
                            l,
                            context,
                        )
                    })
                {
                    boxed.insert(stored_id);
                    header_evidence.insert(stored_id);
                }
            }

            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let SemanticExpressionKind::Field {
                    key,
                    receiver: Some(receiver),
                    ..
                } = &target.kind
                && let SemanticExpressionKind::Local { id, .. } = &receiver.kind
            {
                field_writes.push((*id, key.clone()));
            }

            for expression in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                    && let TypeConstraint::ManagedValue { ty: type_key, .. } = &expression.ty
                    && Self::has_managed_references(type_key, lookup, context, 0)
                    && !context
                        .is_some_and(|declaring| TypeKey::same_definition(type_key, declaring))
                {
                    boxed.insert(*id);
                }

                if let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &expression.kind
                    && name.starts_with("load.")
                    && arguments.len() >= 2
                    && let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
                    && let TypeConstraint::ManagedValue { ty: read_type, .. } = &arguments[0].ty
                    && let Some(read_offset) = SemanticConstants::try_int64(&arguments[1])
                {
                    stores.push((*id, read_type.clone(), read_offset));
                }
            }
        }

        // 定义全是未装箱来源、又没有 @16 写引用这种硬证据的局部，不按装箱查。
        for id in &produced_unboxed {
            if !produced_elsewhere.contains(id) && !header_evidence.contains(id) {
                boxed.remove(id);
            }
        }

        if let Some(lookup) = lookup {
            let mut group_ids: Vec<i32> = Vec::new();
            for (id, _, _) in &stores {
                if !group_ids.contains(id) {
                    group_ids.push(*id);
                }
            }
            for group_key in group_ids {
                if !boxed.contains(&group_key) || header_evidence.contains(&group_key) {
                    continue;
                }
                let Some(type_key) = stores
                    .iter()
                    .find(|(id, _, _)| *id == group_key)
                    .map(|s| s.1.clone())
                else {
                    continue;
                };
                let mut unboxed_hits = 0;
                let mut boxed_hits = 0;
                for (_, _, offset) in stores.iter().filter(|(id, _, _)| *id == group_key) {
                    if lookup
                        .find_instance_field(&type_key, *offset, context)
                        .is_some()
                    {
                        unboxed_hits += 1;
                    }
                    if *offset >= Self::OBJECT_HEADER
                        && lookup
                            .find_instance_field(&type_key, offset - Self::OBJECT_HEADER, context)
                            .is_some()
                    {
                        boxed_hits += 1;
                    }
                }
                for (write_id, write_key) in &field_writes {
                    if *write_id == group_key
                        && Self::field_matches_layout(&type_key, write_key, lookup, context)
                    {
                        unboxed_hits += 1;
                    }
                }
                if unboxed_hits > boxed_hits {
                    boxed.remove(&group_key);
                }
            }
        }

        boxed
    }

    /// 按值返回的值类型局部：`return t`，或整颗读出来再返回。
    fn returned_value_local(value: &SemanticExpression) -> Option<i32> {
        match &value.kind {
            SemanticExpressionKind::Local { id, .. }
                if matches!(value.ty, TypeConstraint::ManagedValue { .. }) =>
            {
                Some(*id)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "load.compound" | "load.unknown")
                && arguments.len() == 1 =>
            {
                match &arguments[0].kind {
                    SemanticExpressionKind::Local { id, .. }
                        if matches!(arguments[0].ty, TypeConstraint::ManagedValue { .. }) =>
                    {
                        Some(*id)
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// 产出一颗未装箱 T 的定义。
    fn is_unboxed_producer(value: &SemanticExpression) -> bool {
        match &value.kind {
            SemanticExpressionKind::Call { .. } | SemanticExpressionKind::NewObject { .. } => true,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => matches!(
                name.as_ref(),
                "Default" | "Uninitialized" | "insert.register_lane" | "insert.compound_part"
            ),
            SemanticExpressionKind::Field { .. }
            | SemanticExpressionKind::ArrayElement { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Local { .. } => {
                matches!(value.ty, TypeConstraint::ManagedValue { .. })
            }
            _ => false,
        }
    }

    /// 未装箱布局在 `offset` 处有字段起点（顺着嵌套的值类型字段往里找）。
    fn unboxed_field_at(
        mut ty: TypeKey,
        mut offset: i64,
        lookup: &dyn IInstanceFieldLookup,
        context: Option<&TypeKey>,
    ) -> bool {
        for _depth in 0..8 {
            if lookup.find_instance_field(&ty, offset, context).is_some() {
                return true;
            }
            let Some((binding, start)) = lookup.find_enclosing_value_field(&ty, offset, context)
            else {
                return false;
            };
            let TypeConstraint::ManagedValue { ty: nested, .. } = &binding.ty else {
                return false;
            };
            ty = nested.clone();
            offset -= start;
        }
        false
    }

    /// 装箱槽在 +16 写下第一字段：引用、空指针，或把这一格清零。
    fn is_boxed_header_write(value: &SemanticExpression) -> bool {
        if matches!(
            value.ty,
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. }
        ) || matches!(
            &value.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::Null,
                ..
            }
        ) {
            return true;
        }
        SemanticConstants::try_int64(value) == Some(0)
    }

    fn try_stack_local_store(
        statement: &khymics_core::ir::SemanticStatement,
    ) -> Option<(i32, TypeConstraint, i64, SemanticExpression)> {
        let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &statement.kind
        else {
            return None;
        };
        if arguments.len() < 3 {
            return None;
        }
        let offset = SemanticConstants::try_int64(&arguments[arguments.len() - 1])?;
        let value = arguments[0].clone();
        let target = if name.as_ref() == "store.compound" && arguments.len() >= 4 {
            &arguments[2]
        } else {
            &arguments[1]
        };
        let SemanticExpressionKind::Local { id, .. } = &target.kind else {
            return None;
        };
        Some((*id, target.ty.clone(), offset, value))
    }

    fn value_type_key(ty: &TypeConstraint) -> Option<TypeKey> {
        match ty {
            TypeConstraint::ManagedValue { ty: value, .. } => Some(value.clone()),
            TypeConstraint::ManagedReference {
                ty: Some(reference),
                ..
            } => Some(reference.clone()),
            _ => None,
        }
    }

    fn field_matches_layout(
        owner: &TypeKey,
        key: &FieldKey,
        lookup: &dyn IInstanceFieldLookup,
        context: Option<&TypeKey>,
    ) -> bool {
        if let Some(layout) = lookup.value_type_instance_fields(owner, context) {
            for index in 0..32 {
                let Some(field) = layout.get(index) else {
                    return false;
                };
                if field.key.name == key.name
                    && TypeKey::same_definition(&field.key.declaring_type, &key.declaring_type)
                {
                    return true;
                }
            }
            return false;
        }
        lookup
            .find_instance_field(owner, 0, context)
            .is_some_and(|first| {
                first.key.name == key.name
                    && TypeKey::same_definition(&first.key.declaring_type, &key.declaring_type)
            })
    }

    /// 值类型是否含托管引用。
    pub fn has_managed_references(
        ty: &TypeKey,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
        depth: i32,
    ) -> bool {
        let Some(lookup) = lookup else {
            return false;
        };
        if depth >= 4 {
            return false;
        }
        let Some(layout) = lookup.value_type_instance_fields(ty, context) else {
            return false;
        };
        for index in 0..32 {
            let Some(field) = layout.get(index) else {
                return false;
            };
            if matches!(field.ty, TypeConstraint::ManagedReference { .. }) {
                return true;
            }
            if let TypeConstraint::ManagedValue { ty: nested, .. } = &field.ty
                && Self::has_managed_references(nested, Some(lookup), context, depth + 1)
            {
                return true;
            }
        }
        false
    }

    pub fn unbox_stack_offset(
        destination: &SemanticExpression,
        offset: i64,
        boxed_locals: &HashSet<i32>,
    ) -> i64 {
        if offset < Self::OBJECT_HEADER
            || boxed_locals.is_empty()
            || !matches!(&destination.kind, SemanticExpressionKind::Local { id, .. } if boxed_locals.contains(id))
        {
            return offset;
        }
        offset - Self::OBJECT_HEADER
    }

    /// 按「对象 + 位移」找回实例字段（精确命中 / used-as / 嵌套值类型 / HFA 分量）。
    pub fn resolve(
        owner: &TypeKey,
        offset: i64,
        receiver: &SemanticExpression,
        lookup: &dyn IInstanceFieldLookup,
        context: Option<&TypeKey>,
        evidence: &EvidenceSet,
        used_as: Option<&TypeKey>,
    ) -> Option<SemanticExpression> {
        if let Some(exact) = lookup.find_instance_field(owner, offset, context)
            && !Self::conflicts_with_use(&exact.ty, used_as)
        {
            if crate::cached_env!("IL2CPP_TRACE_LANE") == Some("1")
                && exact.key.name.as_ref() == "hasValue"
            {
                eprintln!("[has] exact owner={} off={offset}", owner.name);
            }
            return Some(Self::field_expr(
                exact.key.clone(),
                Some(Arc::new(receiver.clone())),
                false,
                exact.ty.clone(),
                UnknownMemoryProof::for_field(
                    evidence,
                    receiver,
                    owner,
                    offset,
                    &exact.ty,
                    lookup,
                    context,
                    0,
                    Some(&exact.key.name),
                ),
            ));
        }

        if let Some(use_ty) = used_as.filter(|t| !t.name.is_empty())
            && let Some(typed) = lookup.find_instance_field_used_as(owner, offset, use_ty, context)
        {
            return Some(Self::field_expr(
                typed.key.clone(),
                Some(Arc::new(receiver.clone())),
                false,
                typed.ty.clone(),
                UnknownMemoryProof::for_field(
                    evidence,
                    receiver,
                    owner,
                    offset,
                    &typed.ty,
                    lookup,
                    context,
                    0,
                    Some(&typed.key.name),
                ),
            ));
        }

        if let Some(nested) = Self::try_nested_value_field(
            owner, offset, receiver, lookup, context, evidence, used_as, 0,
        ) {
            return Some(nested);
        }

        // HFA 分量：4 字节步长回退到聚合字段的第 index 个分量。
        for index in 1..Self::MAX_HFA_COMPONENTS {
            let start = offset - index as i64 * Self::FLOAT32_STRIDE as i64;
            if start < 0 {
                break;
            }
            let Some(aggregate) = lookup.find_instance_field(owner, start, context) else {
                continue;
            };
            let TypeConstraint::ManagedValue { ty: value_type, .. } = &aggregate.ty else {
                continue;
            };
            let Some(layout) = lookup.value_type_instance_fields(value_type, context) else {
                return None;
            };
            let Some(component) = layout.get(index as usize) else {
                continue;
            };
            if Self::conflicts_with_use(&component.ty, used_as) {
                continue;
            }
            if let Some(use_ty) = used_as.filter(|t| !t.name.is_empty())
                && let Some(concrete) = SharedGenericUseFolding::concrete_witness(Some(use_ty))
                && !TypeKey::same_definition(&concrete, value_type)
            {
                continue;
            }
            let parent = Self::field_expr(
                aggregate.key.clone(),
                Some(Arc::new(receiver.clone())),
                false,
                aggregate.ty.clone(),
                evidence.clone(),
            );
            return Some(Self::field_expr(
                component.key.clone(),
                Some(Arc::new(parent)),
                false,
                component.ty.clone(),
                evidence.clone(),
            ));
        }
        None
    }

    /// `klass->static_fields + off` 的静态字段解析（与实例 `resolve` 同一套布局）。
    pub fn resolve_static(
        statics: &dyn IStaticFieldLookup,
        instances: &dyn IInstanceFieldLookup,
        owner: &TypeKey,
        offset: i64,
        context: Option<&TypeKey>,
        evidence: &EvidenceSet,
        used_as: Option<&TypeKey>,
    ) -> Option<SemanticExpression> {
        if let Some(exact) = statics.find_static_field_ctx(owner, offset, context)
            && !Self::conflicts_with_use(&exact.ty, used_as)
        {
            let self_field = Self::field_expr(
                exact.key.clone(),
                None,
                true,
                exact.ty.clone(),
                evidence.clone(),
            );
            return Some(Self::field_expr(
                exact.key.clone(),
                None,
                true,
                exact.ty.clone(),
                UnknownMemoryProof::for_field(
                    evidence,
                    &self_field,
                    owner,
                    offset,
                    &exact.ty,
                    instances,
                    context,
                    0,
                    Some(&exact.key.name),
                ),
            ));
        }

        if let Some(nested) = Self::try_nested_static_value_field(
            statics, instances, owner, offset, context, evidence, used_as,
        ) {
            return Some(nested);
        }

        for index in 1..Self::MAX_HFA_COMPONENTS {
            let start = offset - index as i64 * Self::FLOAT32_STRIDE as i64;
            if start < 0 {
                break;
            }
            let Some(aggregate) = statics.find_static_field_ctx(owner, start, context) else {
                continue;
            };
            let TypeConstraint::ManagedValue { ty: value_type, .. } = &aggregate.ty else {
                continue;
            };
            let Some(layout) = instances.value_type_instance_fields(value_type, context) else {
                return None;
            };
            let Some(component) = layout.get(index as usize) else {
                continue;
            };
            if Self::conflicts_with_use(&component.ty, used_as) {
                continue;
            }
            let parent = Self::field_expr(
                aggregate.key.clone(),
                None,
                true,
                aggregate.ty.clone(),
                evidence.clone(),
            );
            return Some(Self::field_expr(
                component.key.clone(),
                Some(Arc::new(parent)),
                false,
                component.ty.clone(),
                evidence.clone(),
            ));
        }
        None
    }

    fn try_nested_static_value_field(
        statics: &dyn IStaticFieldLookup,
        instances: &dyn IInstanceFieldLookup,
        owner: &TypeKey,
        offset: i64,
        context: Option<&TypeKey>,
        evidence: &EvidenceSet,
        used_as: Option<&TypeKey>,
    ) -> Option<SemanticExpression> {
        let mut probe = offset - 1;
        while probe >= 0 && offset - probe <= 512 {
            if let Some(outer) = statics.find_static_field_ctx(owner, probe, context) {
                let TypeConstraint::ManagedValue { ty: value_type, .. } = &outer.ty else {
                    return None;
                };
                let Some(size) = instances.unboxed_instance_size(value_type, context) else {
                    return None;
                };
                if offset >= probe + size as i64 {
                    return None;
                }
                if let Some(inner) =
                    instances.find_instance_field(value_type, offset - probe, context)
                {
                    if Self::conflicts_with_use(&inner.ty, used_as) {
                        return Some(Self::field_expr(
                            outer.key.clone(),
                            None,
                            true,
                            outer.ty.clone(),
                            evidence.clone(),
                        ));
                    }
                    let parent = Self::field_expr(
                        outer.key.clone(),
                        None,
                        true,
                        outer.ty.clone(),
                        evidence.clone(),
                    );
                    return Some(Self::field_expr(
                        inner.key.clone(),
                        Some(Arc::new(parent)),
                        false,
                        inner.ty.clone(),
                        evidence.clone(),
                    ));
                }
                // 落在更深一层的值类型字段里：按实例同一条布局往里钻。
                let outer_expr = Self::field_expr(
                    outer.key.clone(),
                    None,
                    true,
                    outer.ty.clone(),
                    evidence.clone(),
                );
                return Self::try_nested_value_field(
                    value_type,
                    offset - probe,
                    &outer_expr,
                    instances,
                    context,
                    evidence,
                    used_as,
                    0,
                );
            }
            probe -= 1;
        }
        None
    }

    /// 位移落在内嵌值类型字段里时往里钻。
    fn try_nested_value_field(
        owner: &TypeKey,
        offset: i64,
        receiver: &SemanticExpression,
        lookup: &dyn IInstanceFieldLookup,
        context: Option<&TypeKey>,
        evidence: &EvidenceSet,
        used_as: Option<&TypeKey>,
        depth: i32,
    ) -> Option<SemanticExpression> {
        if depth >= 4 {
            return None;
        }
        let mut probe = offset - 1;
        while probe >= 0 && offset - probe <= 512 {
            if let Some(outer) = lookup.find_instance_field(owner, probe, context) {
                if let TypeConstraint::ManagedValue { ty: value_type, .. } = &outer.ty
                    && let Some(size) = lookup.unboxed_instance_size(value_type, context)
                    && offset < probe + size as i64
                {
                    let inner_offset = offset - probe;
                    let parent = Self::field_expr(
                        outer.key.clone(),
                        Some(Arc::new(receiver.clone())),
                        false,
                        outer.ty.clone(),
                        evidence.clone(),
                    );
                    if let Some(inner) =
                        lookup.find_instance_field(value_type, inner_offset, context)
                        && !Self::conflicts_with_use(&inner.ty, used_as)
                    {
                        return Some(Self::field_expr(
                            inner.key.clone(),
                            Some(Arc::new(parent.clone())),
                            false,
                            inner.ty.clone(),
                            evidence.clone(),
                        ));
                    }
                    if let Some(deeper) = Self::try_nested_value_field(
                        value_type,
                        inner_offset,
                        &parent,
                        lookup,
                        context,
                        evidence,
                        used_as,
                        depth + 1,
                    ) {
                        return Some(deeper);
                    }
                }
            }
            probe -= 1;
        }
        None
    }

    /// 使用点已经是引用类型时，同偏移上的 float 不是这次 load。
    fn conflicts_with_use(field_type: &TypeConstraint, used_as: Option<&TypeKey>) -> bool {
        let Some(used_as) = used_as else {
            return false;
        };
        let Some(concrete) = SharedGenericUseFolding::concrete_witness(Some(used_as)) else {
            return false;
        };
        match field_type {
            TypeConstraint::Float { .. }
            | TypeConstraint::Integer { .. }
            | TypeConstraint::Enum { .. } => true,
            TypeConstraint::ManagedValue { ty: value, .. } => {
                !TypeKey::same_definition(value, &concrete)
            }
            TypeConstraint::ManagedReference {
                ty: Some(reference),
                ..
            } => {
                if TypeKey::same_definition(reference, &concrete) {
                    false
                } else {
                    Self::is_value_like_use(&concrete)
                }
            }
            TypeConstraint::ManagedReference { ty: None, .. } => Self::is_value_like_use(&concrete),
            _ => false,
        }
    }

    fn is_value_like_use(ty: &TypeKey) -> bool {
        (ty.namespace.as_ref() == "System"
            && matches!(
                ty.name.as_ref(),
                "Single"
                    | "Double"
                    | "Byte"
                    | "SByte"
                    | "Int16"
                    | "Int32"
                    | "Int64"
                    | "UInt16"
                    | "UInt32"
                    | "UInt64"
                    | "Boolean"
                    | "Char"
                    | "IntPtr"
                    | "UIntPtr"
                    | "Decimal"
            ))
            || matches!(
                ty.name.as_ref(),
                "Vector2" | "Vector3" | "Vector4" | "Quaternion" | "Color"
            )
    }

    fn field_expr(
        key: FieldKey,
        receiver: Option<Arc<SemanticExpression>>,
        is_static: bool,
        ty: TypeConstraint,
        evidence: EvidenceSet,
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
}
