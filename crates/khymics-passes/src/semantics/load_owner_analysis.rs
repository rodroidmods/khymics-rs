//! Port of `Khymics.Decompiler/Semantics/LoadOwnerAnalysis.cs`（含 `LoadMethodAnalysis`）。
//!
//! 单趟方法分析结果快照：统一收集 `UnknownLoadFolding` 所需的局部角色、使用点类型、
//! 不可靠宿主、同址负载共享与 klass 位移例外，避免多次全方法遍历。
//!
//! NOTE(port): 签名偏离两处，lead 接线时对齐：
//! - `LoadMethodAnalysis::analyze` 额外收 `layout: Option<&(dyn IStaticFieldLookup + Send + Sync)>`：
//!   C# 里 `lookup as IStaticFieldLookup` 是向下转型，Rust trait object 无法转型，
//!   调用方把同一适配器的两个 trait object 分别传进来。
//! - `RuntimeStructureQueries` 的 Rust 移植缺 `TypeInfoOwner`/`IsTypeInfoOperand`/
//!   `IsRegisterPassedValue`/`StructHeadOwner`/`IsUnboundTypeParameter`/`StringTypeOf`/
//!   `TryStaticStorageOwner` 等成员（F8 文件未补完），本文件以本地私有镜像承担
//!   （逻辑逐行对应 C# `RuntimeStructureQueries.cs`，`IL2CPP_TRACE_STATICS` 的
//!   环境变量诊断输出省略）；`SharedGenericUseFolding` 缺的 `ShareJoinedUses`/
//!   `RecoverCollectionElement`/`CollectionElement` 同样本地镜像。
//! - `ArrayAddressing::is_array_typed` 按 C# 签名引用（F2 deferred，见调用点）。
//! - `try_parse_type_usage_name`/`type_key_from_full_name` 引
//!   `allocation_ctor_folding` 的 `pub(crate)` 本地镜像（与 `FactDbVirtualDispatchResolver` 等价）。

use std::collections::{HashSet, VecDeque};
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ManagedArrayType, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::{FieldKey, TypeKey, WellKnownBclMembers};

use super::allocation_ctor_folding::{try_parse_type_usage_name, type_key_from_full_name};
use super::by_ref_parameter_access_folding::ByRefParameterAccessFolding;
use super::object_header_load::ObjectHeaderLoad;
use super::runtime_structure_queries::RuntimeStructureQueries;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_resolvers::{IInstanceFieldLookup, IStaticFieldLookup};
use super::shared_generic_use_folding::SharedGenericUseFolding;
use super::unknown_load_folding::UnknownLoadFolding;

const ADDRESS_WRITEBACK: &str = "arm64.address_writeback";
const STORE_WRITEBACK: &str = "arm64.store_writeback";

/// 单趟方法分析结果快照。
pub struct LoadMethodAnalysis {
    pub method_definitions: IndexMap<i32, Arc<SemanticExpression>>,
    pub receiver_uses: IndexMap<i32, TypeKey>,
    pub unreliable_owners: IndexSet<i32>,
    pub equivalent_load_owners: Option<IndexMap<(String, i64), TypeKey>>,
    pub data_load_bases: IndexSet<i32>,
    pub store_bases: IndexSet<i32>,
    pub address_bases: IndexSet<i32>,
    pub merged_load_bases: IndexSet<i32>,
    pub merged_receivers: IndexSet<i32>,
    pub instance_loads_at_klass_offsets: IndexSet<(i32, i64)>,
    pub klass_loads: IndexSet<i32>,
    pub lane_extracted: IndexSet<i32>,
}

type Definitions = IndexMap<i32, Arc<SemanticExpression>>;
type SlotKey = (String, i64);

impl LoadMethodAnalysis {
    pub fn analyze(
        method: &SemanticMethod,
        definitions: &Definitions,
        reaching: Option<&Definitions>,
        lookup: &dyn IInstanceFieldLookup,
        layout: Option<&(dyn IStaticFieldLookup + Send + Sync)>,
    ) -> Self {
        let context = &method.method.declaring_type;

        let mut unreliable: IndexSet<i32> = IndexSet::new();
        let mut reference_locals: IndexSet<i32> = IndexSet::new();
        let mut from_locals: IndexMap<i32, Option<TypeKey>> = IndexMap::new();
        let mut from_fields: IndexMap<i32, Option<TypeKey>> = IndexMap::new();
        let mut from_calls: IndexMap<i32, Option<TypeKey>> = IndexMap::new();
        let mut collection_owners: IndexMap<i32, Option<TypeKey>> = IndexMap::new();
        let mut slot_types: IndexMap<SlotKey, Option<TypeKey>> = IndexMap::new();

        let mut data_load_bases: IndexSet<i32> = IndexSet::new();
        let mut store_bases: IndexSet<i32> = IndexSet::new();
        let mut address_bases: IndexSet<i32> = IndexSet::new();
        let mut assign_counts: IndexMap<i32, i32> = IndexMap::new();
        let mut copy_sources: IndexMap<i32, Vec<i32>> = IndexMap::new();
        let mut call_receivers: IndexSet<i32> = IndexSet::new();
        let mut lane_extracted: IndexSet<i32> = IndexSet::new();

        let mut object_uses: IndexSet<i32> = IndexSet::new();
        let mut instance_loads_at_klass_offsets: IndexSet<(i32, i64)> = IndexSet::new();
        let mut load_assigns: Vec<(i32, Arc<SemanticExpression>)> = Vec::new();
        let mut klass_offset_loads: Vec<(i32, i64)> = Vec::new();
        let mut klass_compared_locals: IndexSet<i32> = IndexSet::new();

        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
            {
                let target_id = *target_id;
                *assign_counts.entry(target_id).or_insert(0) += 1;
                if matches!(target.ty, TypeConstraint::ManagedReference { .. }) {
                    reference_locals.insert(target_id);
                }

                if LoadOwnerAnalysis::is_unreliable_owner_assignment(
                    target,
                    value,
                    definitions,
                    lookup,
                    context,
                ) {
                    unreliable.insert(target_id);
                }

                {
                    let derefed = SemanticDefinitions::deref(value, definitions);
                    if matches!(
                        derefed.kind,
                        SemanticExpressionKind::Call { .. }
                            | SemanticExpressionKind::ArrayElement { .. }
                    ) && let Some(element) =
                        LoadOwnerAnalysis::collection_element_type(value, definitions)
                    {
                        LoadOwnerAnalysis::record_use(&mut collection_owners, target_id, element);
                    }
                }

                if let SemanticExpressionKind::Local { id: src_id, .. } = &value.kind
                    && *src_id != target_id
                {
                    copy_sources.entry(target_id).or_default().push(*src_id);
                } else if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "load.unknown" | "load.compound"))
                {
                    load_assigns.push((target_id, value.clone()));
                }
            } else if let SemanticStatementKind::StoreIntrinsic { .. } = &statement.kind
                && let Some(basis_index) = UnknownLoadFolding::store_base_index(statement)
                && let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind
                && let Some(SemanticExpressionKind::Local { id: store_base, .. }) =
                    arguments.get(basis_index).map(|argument| &argument.kind)
            {
                store_bases.insert(*store_base);
            }

            for expression in SemanticExpressionWalk::all_statement(statement) {
                match &expression.kind {
                    SemanticExpressionKind::Local { id, .. } => {
                        if let Some(local_type) =
                            LoadOwnerAnalysis::concrete_managed(&expression.ty)
                        {
                            LoadOwnerAnalysis::record_use(&mut from_locals, *id, local_type);
                        }
                    }
                    SemanticExpressionKind::Call {
                        method: call_method,
                        receiver,
                        arguments,
                        ..
                    } => {
                        if let Some(receiver_expr) = receiver
                            && let SemanticExpressionKind::Local {
                                id: receiver_id, ..
                            } = &receiver_expr.kind
                        {
                            call_receivers.insert(*receiver_id);
                            object_uses.insert(*receiver_id);
                            if let Some(callee) = call_method
                                && let Some(callee_owner) =
                                    SharedGenericUseFolding::concrete_witness(Some(
                                        &callee.declaring_type,
                                    ))
                            {
                                LoadOwnerAnalysis::record_use(
                                    &mut from_calls,
                                    *receiver_id,
                                    callee_owner,
                                );
                            }
                        } else if let Some(receiver_expr) = receiver {
                            Self::remember_inline_load_if_object(
                                receiver_expr,
                                definitions,
                                lookup,
                                layout,
                                &mut instance_loads_at_klass_offsets,
                            );
                        }

                        let operator_type = LoadOwnerAnalysis::operator_use_type(&expression);
                        for argument in arguments.iter() {
                            if let SemanticExpressionKind::Local { id: arg_id, .. } = &argument.kind
                            {
                                object_uses.insert(*arg_id);
                                if let Some(operand) = operator_type
                                    .as_ref()
                                    .filter(|operand| !operand.name.is_empty())
                                {
                                    LoadOwnerAnalysis::record_use(
                                        &mut from_calls,
                                        *arg_id,
                                        operand.clone(),
                                    );
                                }
                            } else {
                                Self::remember_inline_load_if_object(
                                    argument,
                                    definitions,
                                    lookup,
                                    layout,
                                    &mut instance_loads_at_klass_offsets,
                                );
                            }
                        }
                    }
                    SemanticExpressionKind::Field {
                        key,
                        receiver: Some(field_receiver),
                        is_static: false,
                    } => {
                        if let SemanticExpressionKind::Local {
                            id: field_local, ..
                        } = &field_receiver.kind
                        {
                            object_uses.insert(*field_local);
                            if let Some(field_owner) =
                                SharedGenericUseFolding::concrete_witness(Some(&key.declaring_type))
                            {
                                LoadOwnerAnalysis::record_use(
                                    &mut from_fields,
                                    *field_local,
                                    field_owner,
                                );
                            }
                        } else {
                            Self::remember_inline_load_if_object(
                                field_receiver,
                                definitions,
                                lookup,
                                layout,
                                &mut instance_loads_at_klass_offsets,
                            );
                        }

                        if let Some(slot_owner) =
                            SharedGenericUseFolding::concrete_witness(Some(&key.declaring_type))
                        {
                            let slot = LoadOwnerAnalysis::try_equivalent_load_slot(
                                field_receiver,
                                definitions,
                            )
                            .or_else(|| {
                                if let SemanticExpressionKind::Local {
                                    id: receiver_local, ..
                                } = &field_receiver.kind
                                    && let Some(receiver_def) = definitions.get(receiver_local)
                                {
                                    LoadOwnerAnalysis::try_equivalent_load_slot(
                                        receiver_def,
                                        definitions,
                                    )
                                } else {
                                    None
                                }
                            });
                            if let Some(slot_key) = slot {
                                Self::record_slot_use(&mut slot_types, slot_key, slot_owner);
                            }
                        }
                    }
                    SemanticExpressionKind::Unary { operator, operand }
                        if matches!(operator.as_ref(), "as" | "cast") =>
                    {
                        if let SemanticExpressionKind::Local { id: cast_local, .. } = &operand.kind
                        {
                            object_uses.insert(*cast_local);
                        } else {
                            Self::remember_inline_load_if_object(
                                operand,
                                definitions,
                                lookup,
                                layout,
                                &mut instance_loads_at_klass_offsets,
                            );
                        }
                    }
                    SemanticExpressionKind::Binary {
                        operator,
                        left,
                        right,
                    } if matches!(operator.as_ref(), "==" | "!=" | "eq" | "ne") => {
                        if let SemanticExpressionKind::Local { id: left_local, .. } = &left.kind
                            && Self::is_klass_type_info(right, layout)
                        {
                            klass_compared_locals.insert(*left_local);
                        } else if let SemanticExpressionKind::Local {
                            id: right_local, ..
                        } = &right.kind
                            && Self::is_klass_type_info(left, layout)
                        {
                            klass_compared_locals.insert(*right_local);
                        }
                    }
                    SemanticExpressionKind::Binary {
                        operator,
                        left,
                        right,
                    } if operator.as_ref() == "+" => {
                        Self::record_address_base(left, right, &mut address_bases);
                        Self::record_address_base(right, left, &mut address_bases);
                    }
                    SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } => {
                        if matches!(name.as_ref(), "load.unknown" | "load.compound") {
                            if let Some(SemanticExpressionKind::Local { id: load_base, .. }) =
                                arguments.first().map(|argument| &argument.kind)
                            {
                                data_load_bases.insert(*load_base);
                                if name.as_ref() == "load.unknown" && arguments.len() == 1 {
                                    object_uses.insert(*load_base);
                                }

                                if arguments.len() == 2 {
                                    Self::record_address_base(
                                        &Arc::new(arguments[0].clone()),
                                        &arguments[1],
                                        &mut address_bases,
                                    );
                                    if name.as_ref() == "load.unknown"
                                        && SemanticConstants::try_int64(&arguments[1]).is_some_and(
                                            |klass_disp| {
                                                Self::is_candidate_klass_offset(
                                                    lookup, layout, klass_disp,
                                                )
                                            },
                                        )
                                        && let Some(klass_disp) =
                                            SemanticConstants::try_int64(&arguments[1])
                                    {
                                        klass_offset_loads.push((*load_base, klass_disp));
                                    }
                                }
                            }
                        } else if name.as_ref() == "load.compound_part"
                            && arguments.len() == 2
                            && let SemanticExpressionKind::Local { id: wide_id, .. } =
                                &arguments[0].kind
                            && SemanticConstants::try_int64(&arguments[1])
                                .is_some_and(|lane_index| lane_index >= 1)
                        {
                            lane_extracted.insert(*wide_id);
                        } else if name.as_ref() == "ptr.add" && arguments.len() == 2 {
                            if matches!(arguments[0].kind, SemanticExpressionKind::Constant { .. })
                                && matches!(arguments[1].kind, SemanticExpressionKind::Local { .. })
                            {
                                Self::record_address_base(
                                    &Arc::new(arguments[1].clone()),
                                    &arguments[0],
                                    &mut address_bases,
                                );
                            } else {
                                Self::record_address_base(
                                    &Arc::new(arguments[0].clone()),
                                    &arguments[1],
                                    &mut address_bases,
                                );
                            }
                        } else if matches!(name.as_ref(), ADDRESS_WRITEBACK | STORE_WRITEBACK)
                            && arguments.len() == 2
                        {
                            Self::record_address_base(
                                &Arc::new(arguments[0].clone()),
                                &arguments[1],
                                &mut address_bases,
                            );
                        }
                    }
                    _ => {}
                }
            }
        }

        if let Some(reaching) = reaching {
            for (id, value) in reaching.iter() {
                if reference_locals.contains(id)
                    && LoadOwnerAnalysis::is_null_literal(value, definitions)
                {
                    continue;
                }

                if LoadOwnerAnalysis::is_count_like(value, definitions)
                    || LoadOwnerAnalysis::is_count_like(
                        &SemanticDefinitions::deref(value, definitions),
                        definitions,
                    )
                {
                    unreliable.insert(*id);
                }
            }
        }

        // 1. 传播 storeBases / mergedLoadBases / objectUses 的局部拷贝链。
        Self::propagate_copy_sources(&mut store_bases, &copy_sources);
        let mut merged_load_bases: IndexSet<i32> = data_load_bases
            .iter()
            .copied()
            .filter(|id| assign_counts.get(id).copied().unwrap_or(0) > 1)
            .collect();
        Self::propagate_copy_sources(&mut merged_load_bases, &copy_sources);
        let merged_receivers: IndexSet<i32> = call_receivers
            .iter()
            .copied()
            .filter(|id| {
                assign_counts.get(id).copied().unwrap_or(0) > 1 && !definitions.contains_key(id)
            })
            .collect();

        // 单步反向传播 copy = source（保持与原实现严格一致的传递范围）。
        for (copy, sources) in copy_sources.iter() {
            if object_uses.contains(copy) {
                for src in sources {
                    object_uses.insert(*src);
                }
            }
        }

        // 2. klass 位移上的实例字段例外 + klass 指针加载目标。
        for (loaded_id, load) in load_assigns.iter() {
            if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &load.kind
                && object_uses.contains(loaded_id)
                && arguments.len() == 2
                && SemanticConstants::try_int64(&arguments[1]).is_some_and(|offset| {
                    RuntimeStructureQueries::is_klass_pointer_displacement(offset, layout)
                })
                && LoadOwnerAnalysis::receiver_key(&arguments[0]) != i32::MIN
                && !is_klass_pointer(&arguments[0], definitions)
            {
                let offset = SemanticConstants::try_int64(&arguments[1]).expect("checked above");
                instance_loads_at_klass_offsets
                    .insert((LoadOwnerAnalysis::receiver_key(&arguments[0]), offset));
            }
        }

        let mut klass_objects_used: IndexSet<i32> = klass_compared_locals.clone();
        for (basis_id, offset) in klass_offset_loads.iter() {
            if !instance_loads_at_klass_offsets.contains(&(*basis_id, *offset)) {
                klass_objects_used.insert(*basis_id);
            }
        }

        let mut klass_loads: IndexSet<i32> = IndexSet::new();
        if !klass_objects_used.is_empty() {
            for (target_id, load) in load_assigns.iter() {
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &load.kind
                    && name.as_ref() == "load.unknown"
                    && arguments.len() == 1
                    && klass_objects_used.contains(target_id)
                    && !(layout.is_some()
                        && try_static_storage_owner(
                            &Arc::new(arguments[0].clone()),
                            definitions,
                            layout,
                            Some(context),
                        )
                        .is_some())
                {
                    klass_loads.insert(*target_id);
                }
            }
        }

        // 3. 合成 receiverUses、剔除不可靠宿主、合并集合元素类型并共享同址 load 宿主。
        let mut receiver_uses =
            Self::merge_receiver_uses(&from_locals, &from_fields, &from_calls, definitions);
        for id in unreliable.iter() {
            receiver_uses.shift_remove(id);
        }

        for (id, maybe_element) in collection_owners.iter() {
            if let Some(element) = maybe_element
                && (receiver_uses.get(id).is_none()
                    || SharedGenericUseFolding::concrete_witness(receiver_uses.get(id)).is_none())
            {
                receiver_uses.insert(*id, element.clone());
            }
        }

        LoadOwnerAnalysis::share_identity_copies(definitions, &mut receiver_uses);
        let equivalent_load_owners =
            Self::build_equivalent_load_owners(definitions, &slot_types, &mut receiver_uses);

        Self {
            method_definitions: definitions.clone(),
            receiver_uses,
            unreliable_owners: unreliable,
            equivalent_load_owners,
            data_load_bases,
            store_bases,
            address_bases,
            merged_load_bases,
            merged_receivers,
            instance_loads_at_klass_offsets,
            klass_loads,
            lane_extracted,
        }
    }

    fn record_address_base(
        basis: &Arc<SemanticExpression>,
        step: &SemanticExpression,
        address_bases: &mut IndexSet<i32>,
    ) {
        if let SemanticExpressionKind::Local { id, .. } = &basis.kind
            && SemanticConstants::try_int64(step).is_some_and(|offset| offset != 0)
        {
            address_bases.insert(*id);
        }
    }

    fn is_candidate_klass_offset(
        _lookup: &dyn IInstanceFieldLookup,
        layout: Option<&(dyn IStaticFieldLookup + Send + Sync)>,
        offset: i64,
    ) -> bool {
        RuntimeStructureQueries::is_klass_pointer_displacement(offset, layout)
            || layout
                .is_some_and(|layout| layout.type_hierarchy_depth_displacement() == Some(offset))
            || layout
                .is_some_and(|layout| layout.interface_offsets_count_displacement() == Some(offset))
            || layout.is_some_and(|layout| layout.interface_offsets_displacement() == Some(offset))
            || layout.is_some_and(|layout| {
                layout
                    .vtable_displacement()
                    .is_some_and(|vtable| offset >= vtable)
            })
    }

    fn is_klass_type_info(
        expression: &SemanticExpression,
        layout: Option<&(dyn IStaticFieldLookup + Send + Sync)>,
    ) -> bool {
        if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind
            && (name.starts_with("metadata.type:") || name.starts_with("typeof:"))
        {
            return true;
        }

        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
        if name.as_ref() == "load.unknown"
            && arguments.len() == 2
            && SemanticConstants::try_int64(&arguments[1]).is_some_and(|offset| {
                layout.is_some_and(|layout| layout.defaults_class_at(offset).is_some())
            }))
    }

    fn remember_inline_load_if_object(
        expression: &SemanticExpression,
        definitions: &Definitions,
        _lookup: &dyn IInstanceFieldLookup,
        layout: Option<&(dyn IStaticFieldLookup + Send + Sync)>,
        allowed: &mut IndexSet<(i32, i64)>,
    ) {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return;
        };
        if !matches!(name.as_ref(), "load.unknown" | "load.compound") || arguments.len() != 2 {
            return;
        }
        let Some(offset) = SemanticConstants::try_int64(&arguments[1]) else {
            return;
        };
        if !RuntimeStructureQueries::is_klass_pointer_displacement(offset, layout)
            || LoadOwnerAnalysis::receiver_key(&arguments[0]) == i32::MIN
            || is_klass_pointer(&arguments[0], definitions)
        {
            return;
        }

        allowed.insert((LoadOwnerAnalysis::receiver_key(&arguments[0]), offset));
    }

    fn propagate_copy_sources(set: &mut IndexSet<i32>, copy_sources: &IndexMap<i32, Vec<i32>>) {
        if set.is_empty() || copy_sources.is_empty() {
            return;
        }

        let mut work: VecDeque<i32> = set.iter().copied().collect();
        while let Some(id) = work.pop_front() {
            let Some(sources) = copy_sources.get(&id) else {
                continue;
            };
            for src in sources.iter() {
                if set.insert(*src) {
                    work.push_back(*src);
                }
            }
        }
    }

    fn merge_receiver_uses(
        from_locals: &IndexMap<i32, Option<TypeKey>>,
        from_fields: &IndexMap<i32, Option<TypeKey>>,
        from_calls: &IndexMap<i32, Option<TypeKey>>,
        definitions: &Definitions,
    ) -> IndexMap<i32, TypeKey> {
        let mut merged: IndexMap<i32, TypeKey> = IndexMap::new();
        let mut ids: IndexSet<i32> = IndexSet::new();
        ids.extend(from_locals.keys().copied());
        ids.extend(from_fields.keys().copied());
        ids.extend(from_calls.keys().copied());
        for id in ids {
            if let Some(local_type) = from_locals.get(&id).cloned().flatten()
                && SharedGenericUseFolding::concrete_witness(Some(&local_type)).is_some()
            {
                merged.insert(id, local_type);
            } else if let Some(field_type) = from_fields.get(&id).cloned().flatten() {
                merged.insert(id, field_type);
            } else if let Some(call_type) = from_calls.get(&id).cloned().flatten() {
                merged.insert(id, call_type);
            }
        }

        LoadOwnerAnalysis::share_identity_copies(definitions, &mut merged);
        merged
    }

    fn build_equivalent_load_owners(
        definitions: &Definitions,
        slot_types: &IndexMap<SlotKey, Option<TypeKey>>,
        uses: &mut IndexMap<i32, TypeKey>,
    ) -> Option<IndexMap<SlotKey, TypeKey>> {
        let mut groups: IndexMap<SlotKey, Vec<i32>> = IndexMap::new();
        for (id, value) in definitions.iter() {
            if let Some(key) = LoadOwnerAnalysis::try_equivalent_load_slot(value, definitions) {
                groups.entry(key).or_default().push(*id);
            }
        }

        for (key, ids) in groups.iter() {
            share_joined_uses(ids, uses);
            let Some(owner) = slot_types.get(key).cloned().flatten() else {
                continue;
            };
            for id in ids.iter() {
                if uses.get(id).is_none()
                    || SharedGenericUseFolding::concrete_witness(uses.get(id)).is_none()
                {
                    uses.insert(*id, owner.clone());
                }
            }
        }

        let mut owners: IndexMap<SlotKey, TypeKey> = IndexMap::new();
        for (key, ids) in groups.iter() {
            let mut joined: Option<TypeKey> = slot_types.get(key).cloned().flatten();
            for id in ids.iter() {
                let Some(ty) = uses.get(id) else {
                    continue;
                };
                match &joined {
                    None => joined = Some(ty.clone()),
                    Some(current) => {
                        if !TypeKey::same_definition(current, ty) {
                            joined = None;
                            break;
                        }
                    }
                }
            }
            if let Some(unique) = joined {
                owners.insert(key.clone(), unique);
            }
        }

        for (key, typed) in slot_types.iter() {
            if let Some(owner) = typed {
                owners.entry(key.clone()).or_insert_with(|| owner.clone());
            }
        }

        if owners.is_empty() {
            None
        } else {
            Some(owners)
        }
    }

    fn record_slot_use(found: &mut IndexMap<SlotKey, Option<TypeKey>>, key: SlotKey, ty: TypeKey) {
        match found.get(&key) {
            None => {
                found.insert(key, Some(ty));
            }
            Some(Some(current)) => {
                if !TypeKey::same_definition(current, &ty) {
                    found.insert(key, None);
                }
            }
            Some(None) => {}
        }
    }
}

/// 负载宿主类型推断、计数型假宿主剔除与同址/拷贝等价传播辅助。
pub struct LoadOwnerAnalysis;

impl LoadOwnerAnalysis {
    /// 比这大的整数常量不当计数：那是页地址或只读表基址。
    const MAX_COUNT_LIKE_CONSTANT: i64 = 1 << 20;

    pub fn collect_data_load_bases(statements: &[SemanticStatement]) -> IndexSet<i32> {
        let mut bases: IndexSet<i32> = IndexSet::new();
        for statement in statements {
            for expression in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &expression.kind
                    && matches!(name.as_ref(), "load.unknown" | "load.compound")
                    && let Some(SemanticExpressionKind::Local { id, .. }) =
                        arguments.first().map(|argument| &argument.kind)
                {
                    bases.insert(*id);
                }
            }
        }

        bases
    }

    pub fn receiver_key(receiver: &SemanticExpression) -> i32 {
        match &receiver.kind {
            SemanticExpressionKind::Local { id, .. } => *id,
            SemanticExpressionKind::Parameter { index, .. } => 0x4000_0000_i32.wrapping_add(*index),
            _ => i32::MIN,
        }
    }

    pub fn is_null_literal(value: &Arc<SemanticExpression>, definitions: &Definitions) -> bool {
        Self::is_zero_constant(value)
            || Self::is_zero_constant(&SemanticDefinitions::deref(value, definitions))
    }

    pub fn is_zero_constant(expression: &SemanticExpression) -> bool {
        SemanticConstants::try_int64(expression) == Some(0)
    }

    pub fn is_unreliable_owner_assignment(
        local: &Arc<SemanticExpression>,
        value: &Arc<SemanticExpression>,
        definitions: &Definitions,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> bool {
        let bound = SemanticDefinitions::deref(value, definitions);
        if matches!(local.ty, TypeConstraint::ManagedReference { .. })
            && Self::is_null_literal(value, definitions)
        {
            return false;
        }

        if Self::is_count_like(value, definitions) || Self::is_count_like(&bound, definitions) {
            return true;
        }

        match (
            Self::concrete_managed(&local.ty),
            Self::concrete_managed(&bound.ty),
        ) {
            (Some(declared), Some(assigned)) => {
                !TypeKey::same_definition(&declared, &assigned)
                    && lookup.is_assignable_to(&assigned, &declared, Some(context)) != Some(true)
                    && lookup.is_assignable_to(&declared, &assigned, Some(context)) != Some(true)
            }
            _ => false,
        }
    }

    pub fn collection_element_type(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<TypeKey> {
        let current = SemanticDefinitions::deref(expression, definitions);
        if let SemanticExpressionKind::Call { .. } = &current.kind
            && let Some(from_call) = recover_collection_element(&current, definitions)
        {
            return Some(from_call);
        }

        if let SemanticExpressionKind::ArrayElement { array, .. } = &current.kind
            && let Some(from_array) = collection_element(Self::concrete_managed(&array.ty).as_ref())
        {
            return Some(from_array);
        }

        if matches!(
            current.kind,
            SemanticExpressionKind::Call { .. } | SemanticExpressionKind::ArrayElement { .. }
        ) {
            return None;
        }

        collection_element(Self::concrete_managed(&current.ty).as_ref())
    }

    pub fn concrete_managed(ty: &TypeConstraint) -> Option<TypeKey> {
        match ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                SharedGenericUseFolding::concrete_witness(Some(key))
            }
            TypeConstraint::ManagedValue { ty: key, .. } => {
                SharedGenericUseFolding::concrete_witness(Some(key))
            }
            _ => None,
        }
    }

    pub fn share_identity_copies(definitions: &Definitions, uses: &mut IndexMap<i32, TypeKey>) {
        let mut parent: IndexMap<i32, i32> = IndexMap::new();
        for (id, value) in definitions.iter() {
            if let SemanticExpressionKind::Local { id: source_id, .. } = &value.kind {
                union(&mut parent, *id, *source_id);
            }
        }

        let mut members: IndexMap<i32, Vec<i32>> = IndexMap::new();
        let parent_ids: Vec<i32> = parent.keys().copied().collect();
        for id in parent_ids {
            let root = find(&mut parent, id);
            members.entry(root).or_default().push(id);
        }

        for ids in members.values() {
            share_joined_uses(ids, uses);
        }
    }

    pub fn try_equivalent_load_slot(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<SlotKey> {
        let current = SemanticDefinitions::deref(expression, definitions);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "load.unknown" | "load.compound") || arguments.len() != 2 {
            return None;
        }
        let offset = SemanticConstants::try_int64(&arguments[1])?;
        if offset < 0 {
            return None;
        }

        let address = Arc::new(arguments[0].clone());
        let basis: Arc<SemanticExpression> = if matches!(
            address.kind,
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
        ) {
            let peeled = SemanticDefinitions::deref(&address, definitions);
            if matches!(
                peeled.kind,
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
            ) {
                peeled
            } else {
                address.clone()
            }
        } else {
            SemanticDefinitions::deref(&address, definitions)
        };

        let token = load_slot_token(&basis);
        if token.is_empty() {
            None
        } else {
            Some((token, offset))
        }
    }

    pub fn assigned_use_type(
        target: &Arc<SemanticExpression>,
        receiver_uses: &IndexMap<i32, TypeKey>,
    ) -> Option<TypeKey> {
        match &target.kind {
            SemanticExpressionKind::Local { id, .. } => {
                if let TypeConstraint::ManagedValue { ty, .. } = &target.ty
                    && !ty.name.is_empty()
                {
                    return Some(ty.clone());
                }
                receiver_uses.get(id).cloned()
            }
            SemanticExpressionKind::Field { .. } => {
                if let TypeConstraint::ManagedValue { ty, .. } = &target.ty {
                    if ty.name.is_empty() {
                        None
                    } else {
                        Some(ty.clone())
                    }
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    pub fn operator_use_type(call: &Arc<SemanticExpression>) -> Option<TypeKey> {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            ..
        } = &call.kind
        else {
            return None;
        };
        if matches!(
            display_name.as_ref(),
            "op_Multiply" | "op_Addition" | "op_Subtraction" | "op_Division"
        ) {
            method.as_ref().map(|method| method.declaring_type.clone())
        } else {
            None
        }
    }

    pub fn record_use(found: &mut IndexMap<i32, Option<TypeKey>>, id: i32, ty: TypeKey) {
        match found.get(&id) {
            None => {
                found.insert(id, Some(ty));
            }
            Some(Some(current)) => {
                if !TypeKey::same_definition(current, &ty) {
                    found.insert(id, None);
                }
            }
            Some(None) => {}
        }
    }

    pub fn closed_owner_type(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        context: Option<&TypeKey>,
        lookup: &dyn IInstanceFieldLookup,
        receiver_uses: Option<&IndexMap<i32, TypeKey>>,
        unreliable_owners: Option<&IndexSet<i32>>,
        equivalent_load_owners: Option<&IndexMap<SlotKey, TypeKey>>,
    ) -> Option<TypeKey> {
        if let Some(owner) = Self::owner_type(
            expression,
            definitions,
            context,
            receiver_uses,
            unreliable_owners,
            Some(lookup),
            equivalent_load_owners,
        ) && !is_unbound_type_parameter(&owner)
        {
            return Some(owner);
        }

        Self::closed_field_owner(
            expression,
            definitions,
            context,
            lookup,
            receiver_uses,
            unreliable_owners,
            equivalent_load_owners,
        )
    }

    fn closed_field_owner(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        context: Option<&TypeKey>,
        lookup: &dyn IInstanceFieldLookup,
        receiver_uses: Option<&IndexMap<i32, TypeKey>>,
        unreliable_owners: Option<&IndexSet<i32>>,
        equivalent_load_owners: Option<&IndexMap<SlotKey, TypeKey>>,
    ) -> Option<TypeKey> {
        let current = SemanticDefinitions::deref(expression, definitions);
        if let SemanticExpressionKind::Field {
            key,
            receiver: Some(field_receiver),
            ..
        } = &current.kind
            && let Some(field_owner) = Self::owner_type(
                field_receiver,
                definitions,
                context,
                receiver_uses,
                unreliable_owners,
                Some(lookup),
                equivalent_load_owners,
            )
            && !is_unbound_type_parameter(&field_owner)
            && let Some(named) =
                lookup.find_instance_field_by_name(&field_owner, &key.name, context)
            && let Some(from_field) = field_owner_key(&named.ty)
            && !is_unbound_type_parameter(&from_field)
        {
            return Some(from_field);
        }

        if let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver: Some(call_receiver),
            ..
        } = &current.kind
            && let Some(stem) = property_stem(
                method
                    .as_ref()
                    .map(|method| method.name.as_ref())
                    .unwrap_or_else(|| display_name.as_ref()),
            )
            && let Some(call_owner) = Self::owner_type(
                call_receiver,
                definitions,
                context,
                receiver_uses,
                unreliable_owners,
                Some(lookup),
                equivalent_load_owners,
            )
            && !is_unbound_type_parameter(&call_owner)
            && let Some(property) = lookup.find_instance_field_by_name(&call_owner, &stem, context)
            && let Some(from_property) = field_owner_key(&property.ty)
            && !is_unbound_type_parameter(&from_property)
        {
            return Some(from_property);
        }

        None
    }

    pub fn owner_type(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        context: Option<&TypeKey>,
        receiver_uses: Option<&IndexMap<i32, TypeKey>>,
        unreliable_owners: Option<&IndexSet<i32>>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        equivalent_load_owners: Option<&IndexMap<SlotKey, TypeKey>>,
    ) -> Option<TypeKey> {
        let current = SemanticDefinitions::deref(expression, definitions);
        if Self::is_count_like(&current, definitions) {
            return None;
        }

        if let Some(type_info_owner) = type_info_owner(&current, definitions) {
            return Some(type_info_owner);
        }

        if is_register_passed_value(&current, lookup, context) {
            return None;
        }

        let mut unreliable = false;
        if let SemanticExpressionKind::Local { id: local_id, .. } = &expression.kind {
            let local_id = *local_id;
            unreliable = unreliable_owners.is_some_and(|owners| owners.contains(&local_id));
            if !unreliable
                && let Some(lookup) = lookup
                && let Some(struct_context) = context
                && matches!(expression.ty, TypeConstraint::ManagedValue { .. })
                && let Some(head_owner) =
                    struct_head_owner(expression, definitions, lookup, struct_context)
            {
                return Some(head_owner);
            }

            if matches!(expression.ty, TypeConstraint::ManagedReference { .. })
                && let SemanticExpressionKind::Field { .. } = &current.kind
                && let TypeConstraint::ManagedValue { ty: held, .. } = &current.ty
                && !Arc::ptr_eq(&current, expression)
                && !is_unbound_type_parameter(held)
            {
                return Some(held.clone());
            }

            if !unreliable
                && let Some(uses) = receiver_uses
                && let Some(from_use) = uses.get(&local_id)
                && let Some(used_owner) = SharedGenericUseFolding::concrete_witness(Some(from_use))
            {
                return Some(used_owner);
            }

            if !unreliable
                && let Some(local_owner) = Self::concrete_managed(&expression.ty)
                && !is_unbound_type_parameter(&local_owner)
            {
                return Some(local_owner);
            }
        }

        let typed: Option<TypeKey> = match &current.kind {
            SemanticExpressionKind::NewObject { object_type, .. } => Some(object_type.clone()),
            SemanticExpressionKind::Field { .. } => match &current.ty {
                TypeConstraint::ManagedValue { ty, .. } if !is_unbound_type_parameter(ty) => {
                    Some(ty.clone())
                }
                TypeConstraint::ManagedReference {
                    ty: Some(reference),
                    ..
                } if !is_unbound_type_parameter(reference) => Some(reference.clone()),
                _ => None,
            },
            SemanticExpressionKind::Call { .. } if is_current_getter(&current) => {
                let SemanticExpressionKind::Call { receiver, .. } = &current.kind else {
                    unreachable!()
                };
                enumerator_current_element(receiver.as_deref(), definitions)
            }
            _ => {
                if unreliable {
                    None
                } else {
                    match &current.ty {
                        TypeConstraint::ManagedReference { ty: Some(ty), .. }
                            if SharedGenericUseFolding::concrete_witness(Some(ty)).is_some()
                                && !is_unbound_type_parameter(ty) =>
                        {
                            Some(ty.clone())
                        }
                        TypeConstraint::ManagedValue { ty, .. }
                            if SharedGenericUseFolding::concrete_witness(Some(ty)).is_some()
                                && !is_unbound_type_parameter(ty) =>
                        {
                            Some(ty.clone())
                        }
                        _ => None,
                    }
                }
            }
        };
        if let Some(typed) = typed {
            return Some(typed);
        }

        if matches!(
            current.kind,
            SemanticExpressionKind::Call { .. } | SemanticExpressionKind::ArrayElement { .. }
        ) && let Some(element_owner) = Self::collection_element_type(&current, definitions)
            && !is_unbound_type_parameter(&element_owner)
        {
            return Some(element_owner);
        }

        if let Some(load_owner) =
            equivalent_load_owner(&current, definitions, equivalent_load_owners)
        {
            return Some(load_owner);
        }

        // 值类型实例方法的 this 经常还是 NativePointer；宿主类型就是声明类型。
        if matches!(
            current.kind,
            SemanticExpressionKind::Parameter { index: -1, .. }
        ) && context.is_some_and(|context| !context.name.is_empty())
        {
            context.cloned()
        } else {
            None
        }
    }

    pub fn is_count_like(expression: &SemanticExpression, definitions: &Definitions) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Field { .. } => Self::is_count_field(expression),
            SemanticExpressionKind::ArrayElement { .. } => {
                matches!(
                    expression.ty,
                    TypeConstraint::Integer { .. } | TypeConstraint::Float { .. }
                )
            }
            SemanticExpressionKind::Constant { .. } => {
                matches!(
                    expression.ty,
                    TypeConstraint::Integer { .. } | TypeConstraint::Float { .. }
                ) && match SemanticConstants::try_int64(expression) {
                    None => true,
                    Some(magnitude) => {
                        magnitude > -Self::MAX_COUNT_LIKE_CONSTANT
                            && magnitude < Self::MAX_COUNT_LIKE_CONSTANT
                    }
                }
            }
            SemanticExpressionKind::Call { .. } => matches!(
                expression.ty,
                TypeConstraint::Integer { .. } | TypeConstraint::Float { .. }
            ),
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                if arguments.len() != 2 {
                    return false;
                }
                let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind else {
                    return false;
                };
                if !matches!(name.as_ref(), "load.unknown" | "load.compound") {
                    return false;
                }
                let Some(displacement) = SemanticConstants::try_int64(&arguments[1]) else {
                    return false;
                };
                if displacement == ManagedArrayType::LENGTH_OFFSET as i64
                    && is_array_typed(&arguments[0], definitions)
                {
                    return true;
                }
                displacement == RuntimeStructureQueries::STRING_LENGTH_OFFSET as i64
                    && string_type_of(&arguments[0], definitions).is_some()
            }
            _ => false,
        }
    }

    fn is_count_field(field: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Field { key, .. } = &field.kind else {
            return false;
        };
        (key.name.as_ref() == "Length"
            && ManagedArrayType::rank_of_name(&key.declaring_type.name) >= 1)
            || (key.name.as_ref() == "_stringLength"
                && key.declaring_type.namespace.as_ref() == "System"
                && key.declaring_type.name.as_ref() == "String")
            || (WellKnownBclMembers::property_name(key).as_deref() == Some("Count")
                && matches!(field.ty, TypeConstraint::Integer { .. }))
    }

    pub fn peel_integer_compare(
        binary: &Arc<SemanticExpression>,
        definitions: &Definitions,
        folded: &mut i32,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &binary.kind
        else {
            return binary.clone();
        };
        if !matches!(operator.as_ref(), "==" | "!=" | "eq" | "ne") {
            return binary.clone();
        }

        if Self::is_zero_constant(right)
            && let Some(left_bound) = Self::try_count_like_bound(left, definitions)
        {
            *folded += 1;
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: left_bound,
                    right: right.clone(),
                },
                ty: binary.ty.clone(),
                evidence: binary.evidence.clone(),
            });
        }

        if Self::is_zero_constant(left)
            && let Some(right_bound) = Self::try_count_like_bound(right, definitions)
        {
            *folded += 1;
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: left.clone(),
                    right: right_bound,
                },
                ty: binary.ty.clone(),
                evidence: binary.evidence.clone(),
            });
        }

        binary.clone()
    }

    fn try_count_like_bound(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let bound = SemanticDefinitions::deref(expression, definitions);
        (!Arc::ptr_eq(&bound, expression)
            && !matches!(bound.kind, SemanticExpressionKind::Constant { .. })
            && !(matches!(expression.kind, SemanticExpressionKind::Local { .. })
                && !matches!(expression.ty, TypeConstraint::ManagedValue { .. })
                && matches!(bound.kind, SemanticExpressionKind::Call { .. }))
            && Self::is_count_like(&bound, definitions))
        .then_some(bound)
    }

    fn is_later_member(field: &SemanticExpression, lookup: &dyn IInstanceFieldLookup) -> bool {
        let SemanticExpressionKind::Field { key, .. } = &field.kind else {
            return false;
        };
        lookup
            .value_type_instance_fields(&key.declaring_type, Some(&key.declaring_type))
            .is_some_and(|layout| {
                !layout.is_empty()
                    && layout
                        .iter()
                        .find(|member| member.key.name == key.name)
                        .is_some_and(|member| member.offset > 0)
            })
    }

    fn is_homogeneous_float_lane(
        field: &SemanticExpression,
        receiver: &SemanticExpression,
        lookup: &dyn IInstanceFieldLookup,
    ) -> bool {
        let SemanticExpressionKind::Field { key, .. } = &field.kind else {
            return false;
        };
        let TypeConstraint::Float { width, .. } = &field.ty else {
            return false;
        };
        let TypeConstraint::ManagedValue { ty: owner, .. } = &receiver.ty else {
            return false;
        };
        lookup.value_type_instance_fields(owner, None).is_some_and(|fields| {
            fields.len() >= 2
                && fields.iter().all(|candidate| {
                    matches!(&candidate.ty, TypeConstraint::Float { width: each, .. } if each == width)
                })
                && fields.iter().any(|candidate| candidate.key.name == key.name)
        })
    }

    pub fn try_peel_count_host(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        unreliable_owners: Option<&IndexSet<i32>>,
        lookup: &dyn IInstanceFieldLookup,
    ) -> Option<Arc<SemanticExpression>> {
        match &expression.kind {
            SemanticExpressionKind::Field {
                key: _,
                receiver: Some(receiver),
                is_static: false,
            } => {
                if Self::is_count_field(expression) {
                    return None;
                }

                let bound = SemanticDefinitions::deref(receiver, definitions);
                if Self::is_count_like(&bound, definitions) {
                    return Some(bound);
                }

                if let SemanticExpressionKind::Local { id, .. } = &receiver.kind
                    && unreliable_owners.is_some_and(|owners| owners.contains(id))
                    && !matches!(receiver.ty, TypeConstraint::ManagedReference { .. })
                    && !Self::is_homogeneous_float_lane(expression, receiver, lookup)
                    && !matches!(expression.ty, TypeConstraint::ManagedValue { .. })
                    && !Self::is_later_member(expression, lookup)
                {
                    return Some(receiver.clone());
                }
                None
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "load.unknown" | "load.compound")
                && !arguments.is_empty() =>
            {
                let bound =
                    SemanticDefinitions::deref(&Arc::new(arguments[0].clone()), definitions);
                if Self::is_load_from_count(&arguments[0], &bound, definitions) {
                    Some(bound)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    pub fn is_load_from_count(
        basis: &SemanticExpression,
        bound: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> bool {
        (!matches!(bound.kind, SemanticExpressionKind::Call { .. })
            || matches!(basis.ty, TypeConstraint::ManagedValue { .. }))
            && Self::is_count_like(bound, definitions)
    }

    pub fn is_resolved_object_copy(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> bool {
        Self::is_resolved_object_copy_inner(expression, definitions, &mut HashSet::new())
    }

    fn is_resolved_object_copy_inner(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        visiting: &mut HashSet<i32>,
    ) -> bool {
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && !visiting.insert(*id)
        {
            return false;
        }

        let current = SemanticDefinitions::deref(expression, definitions);
        if matches!(
            &current.kind,
            SemanticExpressionKind::Constant {
                value: khymics_core::ir::ConstValue::Str(_),
                ..
            }
        ) {
            return true;
        }

        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && name.as_ref() == "ssa.select"
            && arguments.len() == 3
        {
            return Self::is_resolved_object_copy_inner(
                &Arc::new(arguments[1].clone()),
                definitions,
                visiting,
            ) && Self::is_resolved_object_copy_inner(
                &Arc::new(arguments[2].clone()),
                definitions,
                visiting,
            );
        }

        false
    }

    pub fn holds_referenced_object(load_receiver: &SemanticExpression) -> bool {
        matches!(load_receiver.kind, SemanticExpressionKind::Local { .. })
            && matches!(load_receiver.ty, TypeConstraint::ManagedReference { .. })
    }
}

fn load_slot_token(basis: &SemanticExpression) -> String {
    match &basis.kind {
        SemanticExpressionKind::Local { id, .. } => format!("l{id}"),
        SemanticExpressionKind::Parameter { index, .. } => format!("p{index}"),
        SemanticExpressionKind::Field { key, .. } => format!(
            "f:{}:{}:{}:{}",
            key.declaring_type.assembly,
            key.declaring_type.namespace,
            key.declaring_type.name,
            key.name
        ),
        _ => String::new(),
    }
}

fn find(parent: &mut IndexMap<i32, i32>, id: i32) -> i32 {
    match parent.get(&id).copied() {
        None => {
            parent.insert(id, id);
            id
        }
        Some(current) if current == id => current,
        Some(current) => {
            let root = find(parent, current);
            parent.insert(id, root);
            root
        }
    }
}

fn union(parent: &mut IndexMap<i32, i32>, left: i32, right: i32) {
    let left_root = find(parent, left);
    let right_root = find(parent, right);
    if left_root != right_root {
        parent.insert(left_root, right_root);
    }
}

fn property_stem(name: &str) -> Option<String> {
    if let Some(stripped) = name.strip_prefix("get_") {
        if name.len() > 4 {
            return Some(stripped.to_string());
        }
        return None;
    }
    if name.is_empty() {
        None
    } else {
        Some(name.to_string())
    }
}

fn field_owner_key(ty: &TypeConstraint) -> Option<TypeKey> {
    match ty {
        TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
        TypeConstraint::ManagedValue { ty: key, .. } => Some(key.clone()),
        TypeConstraint::ManagedByRef { ty: Some(key), .. } => Some(key.clone()),
        _ => None,
    }
}

fn is_current_getter(call: &SemanticExpression) -> bool {
    let SemanticExpressionKind::Call {
        method,
        display_name,
        ..
    } = &call.kind
    else {
        return false;
    };
    matches!(display_name.as_ref(), "get_Current" | "Current")
        || method
            .as_ref()
            .is_some_and(|method| matches!(method.name.as_ref(), "get_Current" | "Current"))
}

fn enumerator_current_element(
    enumerator: Option<&SemanticExpression>,
    definitions: &Definitions,
) -> Option<TypeKey> {
    let key: Option<TypeKey> = enumerator.and_then(|enumerator| match &enumerator.ty {
        TypeConstraint::ManagedReference {
            ty: Some(named), ..
        } => Some(named.clone()),
        TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
        _ => None,
    });
    if let Some(typed) = &key
        && typed.arguments().len() == 1
        && typed.name.contains("Enumerator")
    {
        return SharedGenericUseFolding::concrete_witness(Some(&typed.arguments()[0]))
            .map(|_| typed.arguments()[0].clone());
    }

    let source = enumerator
        .map(|enumerator| SemanticDefinitions::deref(&Arc::new(enumerator.clone()), definitions));
    if let Some(source) = source
        && let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver: Some(getter_receiver),
            ..
        } = &source.kind
        && (display_name.as_ref() == "GetEnumerator"
            || method
                .as_ref()
                .is_some_and(|method| method.name.as_ref() == "GetEnumerator"))
        && let TypeConstraint::ManagedReference {
            ty: Some(collection),
            ..
        } = &getter_receiver.ty
        && collection.arguments().len() == 1
    {
        return Some(collection.arguments()[0].clone());
    }

    None
}

fn equivalent_load_owner(
    expression: &Arc<SemanticExpression>,
    definitions: &Definitions,
    equivalent_load_owners: Option<&IndexMap<SlotKey, TypeKey>>,
) -> Option<TypeKey> {
    let owners = equivalent_load_owners?;
    if owners.is_empty() {
        return None;
    }
    let slot = LoadOwnerAnalysis::try_equivalent_load_slot(expression, definitions)?;
    let owner = owners.get(&slot)?;
    SharedGenericUseFolding::concrete_witness(Some(owner)).map(|_| owner.clone())
}

/// NOTE(port): `ArrayAddressing.IsArrayTyped` 按 C# 签名引用（F2 deferred）。
fn is_array_typed(expression: &SemanticExpression, definitions: &Definitions) -> bool {
    super::array_addressing::ArrayAddressing::is_array_typed(expression, definitions)
}

// ---- RuntimeStructureQueries 本地镜像（该文件 Rust 移植未补完的成员） ----

fn is_unbound_type_parameter(key: &TypeKey) -> bool {
    if !key.assembly.is_empty()
        || !key.namespace.is_empty()
        || key.is_constructed()
        || key.name.is_empty()
        || !key.name.starts_with('T')
    {
        return false;
    }

    key.name[1..]
        .bytes()
        .all(|character| character.is_ascii_digit())
}

fn string_type_of(expression: &SemanticExpression, definitions: &Definitions) -> Option<TypeKey> {
    let current = SemanticDefinitions::deref(&Arc::new(expression.clone()), definitions);
    fn system_string_key(ty: &TypeConstraint) -> Option<TypeKey> {
        match ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. }
                if key.namespace.as_ref() == "System" && key.name.as_ref() == "String" =>
            {
                Some(key.clone())
            }
            _ => None,
        }
    }
    system_string_key(&current.ty).or_else(|| system_string_key(&expression.ty))
}

fn is_klass_pointer(expression: &SemanticExpression, definitions: &Definitions) -> bool {
    let current = SemanticDefinitions::deref(&Arc::new(expression.clone()), definitions);
    ObjectHeaderLoad::is(&current) || is_type_info_operand(&current, definitions)
}

fn is_type_info_operand(expression: &SemanticExpression, definitions: &Definitions) -> bool {
    let mut current = SemanticDefinitions::deref(&Arc::new(expression.clone()), definitions);
    for _ in 0..4 {
        let peeled = match &current.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "load.unknown" | "load.compound")
                && arguments.len() == 1 =>
            {
                SemanticDefinitions::deref(&Arc::new(arguments[0].clone()), definitions)
            }
            _ => break,
        };
        current = peeled;
    }

    matches!(&current.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
        if name.starts_with("metadata.type:")
            || name.starts_with("typeof:")
            || try_parse_type_usage_name(name).is_some())
}

fn peel_type_info_slot(
    expression: &Arc<SemanticExpression>,
    definitions: &Definitions,
) -> Arc<SemanticExpression> {
    let mut current = SemanticDefinitions::deref(expression, definitions);
    for _ in 0..4 {
        let inner = match &current.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "load.unknown" | "load.compound")
                && arguments.len() == 1
                && is_type_info_operand(&arguments[0], definitions) =>
            {
                arguments[0].clone()
            }
            _ => break,
        };
        current = SemanticDefinitions::deref(&Arc::new(inner.clone()), definitions);
    }
    current
}

fn type_info_owner(
    expression: &Arc<SemanticExpression>,
    definitions: &Definitions,
) -> Option<TypeKey> {
    if !is_type_info_operand(expression, definitions) {
        return None;
    }

    let current = peel_type_info_slot(expression, definitions);
    let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &current.kind else {
        return None;
    };

    if let Some((assembly, full_name)) = try_parse_type_usage_name(name) {
        let named = type_key_from_full_name(&assembly, &full_name);
        return match (named, &current.ty) {
            (
                Some(definition),
                TypeConstraint::ManagedReference {
                    ty: Some(instance), ..
                },
            ) if instance.is_constructed() && TypeKey::same_definition(instance, &definition) => {
                Some(instance.clone())
            }
            (named, _) => named,
        };
    }

    name.strip_prefix("typeof:")
        .and_then(|rest| type_key_from_full_name("", rest))
}

fn is_register_passed_value(
    expression: &SemanticExpression,
    lookup: Option<&dyn IInstanceFieldLookup>,
    context: Option<&TypeKey>,
) -> bool {
    let SemanticExpressionKind::Parameter { index, .. } = &expression.kind else {
        return false;
    };
    let TypeConstraint::ManagedValue { ty: passed, .. } = &expression.ty else {
        return false;
    };
    *index >= 0
        && !ByRefParameterAccessFolding::is_by_ref(expression)
        && lookup.is_some_and(|lookup| {
            lookup.is_value_type(passed, context) == Some(true)
                && lookup
                    .unboxed_instance_size(passed, context)
                    .is_some_and(|size| size > 0 && size <= 16)
        })
}

fn struct_head_owner(
    expression: &Arc<SemanticExpression>,
    definitions: &Definitions,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> Option<TypeKey> {
    let mut current: Arc<SemanticExpression> = expression.clone();
    let mut peeled_load = false;
    for _ in 0..4 {
        current = SemanticDefinitions::deref(&current, definitions);
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && name.as_ref() == "load.unknown"
            && arguments.len() == 1
            && matches!(arguments[0].kind, SemanticExpressionKind::Field { .. })
        {
            peeled_load = true;
            current = Arc::new(arguments[0].clone());
            continue;
        }
        break;
    }

    if !peeled_load {
        return None;
    }

    let head = struct_head_binding(&current, lookup, context)?;
    match &head.ty {
        TypeConstraint::ManagedReference {
            ty: Some(head_key), ..
        } => Some(head_key.clone()),
        _ => None,
    }
}

fn struct_head_binding(
    receiver: &Arc<SemanticExpression>,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> Option<super::semantic_resolvers::InstanceFieldBinding> {
    let TypeConstraint::ManagedValue {
        ty: struct_type, ..
    } = &receiver.ty
    else {
        return None;
    };
    let head = lookup.find_instance_field(struct_type, 0, Some(context))?;
    if !matches!(head.ty, TypeConstraint::ManagedReference { .. }) {
        return None;
    }
    let continues = lookup
        .find_instance_field(struct_type, 8, Some(context))
        .is_some()
        || lookup
            .find_adjacent_instance_field(struct_type, &head.key.name, 1, Some(context))
            .is_some();
    if continues { Some(head) } else { None }
}

fn try_static_storage_owner(
    expression: &Arc<SemanticExpression>,
    definitions: &Definitions,
    layout: Option<&(dyn IStaticFieldLookup + Send + Sync)>,
    context: Option<&TypeKey>,
) -> Option<TypeKey> {
    let layout = layout?;
    let static_fields = layout.static_fields_displacement()?;

    let current = SemanticDefinitions::deref(expression, definitions);
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &current.kind
    else {
        return None;
    };
    if !matches!(name.as_ref(), "load.unknown" | "load.compound") || arguments.len() < 2 {
        return None;
    }
    if SemanticConstants::try_int64(&arguments[1]) != Some(static_fields) {
        return None;
    }

    let klass = peel_type_info_slot(&Arc::new(arguments[0].clone()), definitions);
    try_rgctx_slot_static_owner(&klass, definitions, layout, context)
        .or_else(|| {
            LoadOwnerAnalysis::owner_type(&klass, definitions, context, None, None, None, None)
        })
        .or_else(|| try_method_info_klass_owner(&klass, definitions, layout, context))
}

fn try_rgctx_slot_static_owner(
    expression: &Arc<SemanticExpression>,
    definitions: &Definitions,
    layout: &dyn IStaticFieldLookup,
    context: Option<&TypeKey>,
) -> Option<TypeKey> {
    let owner = context.filter(|context| !context.name.is_empty())?;
    let (slot_index, class_table) = try_peel_rgctx_slot(
        &SemanticDefinitions::deref(expression, definitions),
        definitions,
        layout,
    )?;
    if !class_table {
        return None;
    }
    layout
        .find_class_rgctx_slot(owner, slot_index)
        .and_then(|binding| binding.ty)
}

fn try_method_info_klass_owner(
    expression: &Arc<SemanticExpression>,
    definitions: &Definitions,
    layout: &dyn IStaticFieldLookup,
    context: Option<&TypeKey>,
) -> Option<TypeKey> {
    let owner = context.filter(|context| !context.name.is_empty())?;
    let method_info_klass = layout.method_info_klass_displacement()?;

    let mut current = SemanticDefinitions::deref(expression, definitions);
    if let Some(method_info) = match_load_displacement(&current, definitions, method_info_klass) {
        current = method_info;
    }

    if is_runtime_method_info(&current, definitions) {
        Some(owner.clone())
    } else {
        None
    }
}

fn try_peel_rgctx_slot(
    expression: &Arc<SemanticExpression>,
    definitions: &Definitions,
    layout: &dyn IStaticFieldLookup,
) -> Option<(i32, bool)> {
    let pointer = layout.pointer_size()?;
    if pointer <= 0 {
        return None;
    }
    let (table, slot) = match_load(expression, definitions)?;
    if slot < 0 || slot % pointer != 0 || slot / pointer >= 4096 {
        return None;
    }

    let (inner, rgctx) = match_load(&table, definitions)?;
    if Some(rgctx) != layout.class_rgctx_data_displacement()
        && Some(rgctx) != layout.method_info_rgctx_data_displacement()
    {
        return None;
    }

    let slot_index = (slot / pointer) as i32;
    let mut class_table = layout.class_rgctx_data_displacement() == Some(rgctx);
    let method_table = layout.method_info_rgctx_data_displacement() == Some(rgctx);
    if class_table && method_table {
        class_table = layout
            .method_info_klass_displacement()
            .is_some_and(|klass| match_load_displacement(&inner, definitions, klass).is_some());
    }
    let _ = SemanticDefinitions::deref(&inner, definitions);
    Some((slot_index, class_table))
}

fn match_load_displacement(
    expression: &Arc<SemanticExpression>,
    definitions: &Definitions,
    displacement: i64,
) -> Option<Arc<SemanticExpression>> {
    let (inner, found) = match_load(expression, definitions)?;
    if found == displacement {
        Some(inner)
    } else {
        None
    }
}

fn match_load(
    expression: &Arc<SemanticExpression>,
    definitions: &Definitions,
) -> Option<(Arc<SemanticExpression>, i64)> {
    let current = SemanticDefinitions::deref(expression, definitions);
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &current.kind
    else {
        return None;
    };
    if !matches!(name.as_ref(), "load.unknown" | "load.compound") || arguments.is_empty() {
        return None;
    }

    let mut displacement: i64 = 0;
    if arguments.len() >= 2 {
        displacement = SemanticConstants::try_int64(&arguments[1])?;
    }

    // `load(address_writeback(method, klassOff))` 就是 `method->klass`。
    if let Some((method_info, added)) =
        try_method_info_klass_address(&Arc::new(arguments[0].clone()), definitions)
    {
        return Some((method_info, displacement + added));
    }

    if arguments.len() < 2 {
        return None;
    }

    Some((Arc::new(arguments[0].clone()), displacement))
}

fn try_method_info_klass_address(
    expression: &Arc<SemanticExpression>,
    definitions: &Definitions,
) -> Option<(Arc<SemanticExpression>, i64)> {
    let current = SemanticDefinitions::deref(expression, definitions);
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &current.kind
    else {
        return None;
    };
    if name.as_ref() != ADDRESS_WRITEBACK || arguments.len() < 2 {
        return None;
    }
    let displacement = SemanticConstants::try_int64(&arguments[1])?;
    if !is_runtime_method_info(&Arc::new(arguments[0].clone()), definitions) {
        return None;
    }
    Some((Arc::new(arguments[0].clone()), displacement))
}

fn is_runtime_method_info(expression: &Arc<SemanticExpression>, definitions: &Definitions) -> bool {
    let current = SemanticDefinitions::deref(expression, definitions);
    matches!(&current.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.starts_with("runtime.methodinfo"))
}

// ---- SharedGenericUseFolding 本地镜像（该文件 Rust 移植缺的三个成员） ----

fn share_joined_uses(ids: &[i32], uses: &mut IndexMap<i32, TypeKey>) {
    let mut joined: Option<TypeKey> = None;
    for id in ids {
        let Some(ty) = uses.get(id) else {
            continue;
        };
        match &joined {
            None => joined = Some(ty.clone()),
            Some(current) => {
                if !TypeKey::same_definition(current, ty) {
                    return;
                }
            }
        }
    }

    let Some(joined) = joined else {
        return;
    };
    for id in ids {
        if let Some(existing) = uses.get(id)
            && !TypeKey::same_definition(existing, &joined)
        {
            continue;
        }
        uses.insert(*id, joined.clone());
    }
}

fn managed_type_of(ty: &TypeConstraint) -> Option<TypeKey> {
    match ty {
        TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
        TypeConstraint::ManagedValue { ty: key, .. } => Some(key.clone()),
        _ => None,
    }
}

fn collection_element(ty: Option<&TypeKey>) -> Option<TypeKey> {
    let key = ty?;
    if key.name.ends_with("[]") && key.name.len() > 2 {
        let element = TypeKey::with_generic_arguments(
            key.assembly.clone(),
            key.namespace.clone(),
            &key.name[..key.name.len() - 2],
            Arc::from(Vec::<TypeKey>::new()),
        );
        return SharedGenericUseFolding::concrete_witness(Some(&element));
    }

    if key.arguments().len() == 1 && SharedGenericUseFolding::is_enumerable_like(key) {
        return SharedGenericUseFolding::concrete_witness(Some(&key.arguments()[0]));
    }

    None
}

fn recover_collection_element(
    call: &Arc<SemanticExpression>,
    definitions: &Definitions,
) -> Option<TypeKey> {
    let SemanticExpressionKind::Call {
        method,
        display_name,
        receiver: Some(receiver_expr),
        arguments,
        ..
    } = &call.kind
    else {
        return None;
    };
    let call_name = method
        .as_ref()
        .map(|method| method.name.as_ref())
        .unwrap_or_else(|| display_name.as_ref());
    if !SharedGenericUseFolding::is_collection_element_method(call_name) {
        return None;
    }

    let receiver = SemanticDefinitions::deref(receiver_expr, definitions);
    collection_element(managed_type_of(&receiver.ty).as_ref())
        .or_else(|| collection_element(managed_type_of(&receiver_expr.ty).as_ref()))
        .or_else(|| type_argument_of(&receiver))
        .or_else(|| type_argument_of(call))
        .or_else(|| predicate_element(call, arguments, definitions))
}

fn type_argument_of(expression: &SemanticExpression) -> Option<TypeKey> {
    let SemanticExpressionKind::Call {
        method,
        display_name,
        ..
    } = &expression.kind
    else {
        return None;
    };

    if let Some(method) = method
        && method.arguments().len() == 1
        && let Some(from_method) =
            SharedGenericUseFolding::concrete_witness(Some(&method.arguments()[0]))
    {
        return Some(from_method);
    }

    let method_name: Option<&str> = method.as_ref().map(|method| method.name.as_ref());
    try_parse_single_type_argument_local(method_name)
        .or_else(|| try_parse_single_type_argument_local(Some(display_name)))
        .or_else(|| collection_element(managed_type_of(&expression.ty).as_ref()))
}

fn predicate_element(
    _call: &Arc<SemanticExpression>,
    arguments: &Arc<[SemanticExpression]>,
    definitions: &Definitions,
) -> Option<TypeKey> {
    let first = arguments.first()?;
    let argument = SemanticDefinitions::deref(&Arc::new(first.clone()), definitions);
    if let SemanticExpressionKind::Lambda { parameters, .. } = &argument.kind
        && parameters.len() == 1
        && let Some(from_lambda) =
            SharedGenericUseFolding::concrete_witness(managed_type_of(&parameters[0].ty).as_ref())
    {
        return Some(from_lambda);
    }

    collection_element(managed_type_of(&argument.ty).as_ref()).or_else(|| {
        if let TypeConstraint::ManagedReference {
            ty: Some(predicate),
            ..
        } = &argument.ty
            && predicate.arguments().len() == 1
        {
            SharedGenericUseFolding::concrete_witness(Some(&predicate.arguments()[0]))
        } else {
            None
        }
    })
}

/// NOTE(port): `SharedGenericUseFolding.TryParseSingleTypeArgument` 本地镜像
/// （landed 版 `try_parse_single_type_argument` 是返回 None 的 stub）。
fn try_parse_single_type_argument_local(name: Option<&str>) -> Option<TypeKey> {
    let name = name.filter(|name| !name.is_empty())?;
    let open = name.rfind('<')?;
    let close = name.rfind('>')?;
    if close <= open + 1 {
        return None;
    }

    let inner = &name[open + 1..close];
    if inner.contains(',') || matches!(inner, "object" | "Object" | "T" | "T1" | "T2") {
        return None;
    }

    let (ns, type_name) = match inner.rfind('.') {
        Some(dot) => (&inner[..dot], &inner[dot + 1..]),
        None => ("", inner),
    };
    if type_name.is_empty() {
        return None;
    }

    SharedGenericUseFolding::concrete_witness(Some(&TypeKey::new("", ns, type_name)))
}

#[allow(dead_code)]
fn _evidence_marker(_: &EvidenceSet) {}

#[allow(dead_code)]
fn _fieldkey_marker(_: &FieldKey) {}
