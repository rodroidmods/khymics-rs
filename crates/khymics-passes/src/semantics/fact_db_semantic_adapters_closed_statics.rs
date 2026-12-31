//! Port of `Khymics.Decompiler/Semantics/FactDbSemanticAdapters.ClosedStatics.cs`
//! (additional `impl FactDbSemanticAdapters` block) plus the static-storage owner
//! family from `FactDbSemanticAdapters.cs` (StorageOwner / KlassOwner / MergeWeb /
//! MethodInfoKlassOwner / RgctxKlassOwner / ResolveStaticField /
//! TryMethodRgctxNestedStaticField / RgctxClassStaticField / StaticAccessName /
//! FieldOwner / SelfDeclaringType / OccupiesStaticStorage / FieldStoredWidth).
//!
//! 泛型类静态字段按实例化各有一份存储；`ClosedKlass` 沿三条 klass 来路把实例化带上：
//! TypeInfo 槽（GENERICINST）、usage 里膨胀方法的 `MethodInfo*`（methodSpec 的 class_inst），
//! 以及 `klass->rgctx_data[i]`（表按定义记、项按表所在类实例化代换）。类初始化守卫两侧
//! 各读一次 klass 汇成 φ、调用原样返回 x0 转手时，按相等网 `PhiWeb` 各来源一致才算。

use std::sync::Arc;

use khymics_core::evidence::{EvidenceConfidence, EvidenceSet, ProvenFact};
use khymics_core::ir::{
    MachineOpcode, ManagedArrayType, PhiWeb, PhiWebStep, SsaMethod, SsaOperation, SsaValueId,
    TypeConstraint,
};
use khymics_core::model::{FieldKey, MethodKey, TypeKey};
use khymics_frontend::metadata::fact_models::il2cpp_rgctx_data_type;
use khymics_frontend::metadata::fact_models::FieldDefinition;
use khymics_frontend::metadata::metadata_usage::MetadataUsageKind as NativeUsageKind;

use super::compiler_generated_names::CompilerGeneratedNames;
use super::fact_db_semantic_adapters::{
    FactDbSemanticAdapters, FIELD_ATTRIBUTE_LITERAL, address_input_of, attribute_int,
    candidate_slots,
};
use super::fact_db_semantic_adapters_generic_layout::GenericLayoutField;
use super::semantic_resolvers::FieldOffsetBinding;

impl FactDbSemanticAdapters {
    /// C# `ResolveStaticField`（FactDbSemanticAdapters.cs 4552–4652 行）。
    /// 先从 `TypeInfo` 槽拿到 `Il2CppClass*`，读它的 `static_fields` 得到该类型的静态存储基址，
    /// 再按字段偏移访存；认不出静态存储时退回泛型方法 RGCTX 嵌套静态字段。
    pub(crate) fn resolve_static_field(
        &self,
        method: &SsaMethod,
        operation: &SsaOperation,
        offset: i64,
        receiver_index: i64,
        value_index: Option<i32>,
    ) -> Option<ProvenFact<FieldOffsetBinding>> {
        let layout = self.runtime_layout()?;
        if receiver_index < 0 || receiver_index as usize >= operation.inputs.len() {
            return None;
        }
        let storage = operation.inputs[receiver_index as usize];
        let Some(klass) = self.storage_owner(method, storage, layout.static_fields, 0) else {
            return self.try_method_rgctx_nested_static_field(
                method,
                operation,
                offset,
                receiver_index,
                value_index,
            );
        };
        let Some(named) = self.type_key_for(klass.value) else {
            return self.try_method_rgctx_nested_static_field(
                method,
                operation,
                offset,
                receiver_index,
                value_index,
            );
        };

        // 同一个类型在两条来路上拼法不同：本方法自己的类按定义视图写（占位实参换回
        // 位置形参 T/T1…），和类 RGCTX 膨胀出来的类型是同一套写法。
        let named_owner = if self.self_declaring_type(method) == Some(klass.value) {
            self.own_class_view_value(&method.method.declaring_type)
                .unwrap_or_else(|| method.method.declaring_type.clone())
        } else {
            named
        };

        let closed = self.closed_storage_instance(method, storage, layout.static_fields, klass.value);
        let matched_candidate: ProvenFact<FieldDefinition>;
        let mut matched_generic_field: Option<GenericLayoutField> = None;
        if let Some(klass_definition) = self.facts().types().get(&klass.value).cloned()
            && let Some(static_layout) = self.generic_static_layout(
                &klass_definition.value,
                closed.as_ref().unwrap_or(&named_owner),
                Some(&method.method.declaring_type),
            )
        {
            let layout_matches: Vec<&GenericLayoutField> = static_layout
                .fields
                .iter()
                .filter(|field| field.offset == offset)
                .collect();
            if layout_matches.len() == 1
                && let Some(field_fact) = self
                    .facts()
                    .fields()
                    .get(&layout_matches[0].field.index)
                    .cloned()
            {
                matched_candidate = field_fact;
                matched_generic_field = Some(layout_matches[0].clone());
            } else {
                return self.try_method_rgctx_nested_static_field(
                    method,
                    operation,
                    offset,
                    receiver_index,
                    value_index,
                );
            }
        } else {
            let candidates: Vec<ProvenFact<FieldDefinition>> = self
                .facts()
                .fields()
                .values()
                .filter(|field| {
                    field.value.offset.is_some_and(|o| o as i64 == offset)
                        && field.value.declaring_type_index == klass.value
                        && self.occupies_static_storage(&field.value)
                })
                .cloned()
                .collect();
            if candidates.len() != 1 {
                return self.try_method_rgctx_nested_static_field(
                    method,
                    operation,
                    offset,
                    receiver_index,
                    value_index,
                );
            }
            matched_candidate = candidates[0].clone();
        }

        let candidate = matched_candidate;
        let access_name = Self::static_access_name(&candidate.value.name, &named_owner);
        let owner = Self::field_owner(&named_owner, closed.as_ref(), &access_name);
        let field_type = self
            .closed_static_field_type(closed.as_ref(), &candidate)
            .or_else(|| {
                if let Some(generic_field) = matched_generic_field.as_ref()
                    && closed.is_none()
                    && !Self::contains_type_parameter(&named_owner, 0)
                    && named_owner.is_constructed()
                {
                    Some(generic_field.ty.clone())
                } else {
                    None
                }
            })
            .or_else(|| {
                candidate
                    .value
                    .type_index
                    .map(|type_index| self.resolve_type(type_index, &candidate.evidence, 0))
            })
            .unwrap_or_else(|| TypeConstraint::unknown(candidate.evidence.clone()));
        let stored_width = match matched_generic_field.as_ref() {
            Some(generic_field) => generic_field.size as i32,
            None => self.field_stored_width(&candidate.value).unwrap_or(0),
        };
        let mut field_key = FieldKey::new(owner, access_name);
        if let Some(token) = candidate.value.token {
            field_key = field_key.with_token(token);
        }
        Some(ProvenFact::new(
            FieldOffsetBinding {
                field: field_key,
                offset,
                is_static: true,
                receiver_input_index: None,
                value_input_index: value_index,
                field_type: Some(field_type),
                base_receiver: None,
                stored_width,
            },
            std::cmp::min(candidate.confidence, klass.confidence),
            candidate
                .evidence
                .union(&klass.evidence)
                .union(&operation.evidence),
        ))
    }

    /// C# `StorageOwner`（FactDbSemanticAdapters.cs 4658–4683 行）：顺着这个值查出它是
    /// 哪个类型的静态存储基址（`klass->static_fields`）。类初始化守卫会让两侧各读一次
    /// 汇成 φ，φ 各路一致时也认。
    fn storage_owner(
        &self,
        method: &SsaMethod,
        value: SsaValueId,
        static_fields: i64,
        depth: i32,
    ) -> Option<ProvenFact<i32>> {
        if depth > 4 {
            return None;
        }
        let definition = self.producer_op(method, value)?;
        if definition.opcode == MachineOpcode::Phi {
            return self.merge_web(
                method,
                value,
                |source, _| self.storage_owner(method, source, static_fields, depth + 1),
                None::<fn(&SsaOperation) -> Option<SsaValueId>>,
            );
        }
        if definition.opcode != MachineOpcode::Load
            || attribute_int(definition, "displacement") != Some(static_fields)
        {
            return None;
        }
        let klass = address_input_of(definition)?;
        self.klass_owner(method, klass, 0, true)
    }

    /// C# `KlassOwner`（4717–4728 行）：顺着这个值查出它装的是哪个类型的 `Il2CppClass*`。
    /// 类指针经 φ 与类初始化助手转手时按相等网各来源一致才算；`follow_calls=false` 时
    /// 不穿过调用（`object_new(klass)` 返回新对象不是 klass）。
    pub(crate) fn klass_owner(
        &self,
        method: &SsaMethod,
        value: SsaValueId,
        depth: i32,
        follow_calls: bool,
    ) -> Option<ProvenFact<i32>> {
        if depth > 6 {
            return None;
        }
        let resolve = |_source: SsaValueId, definition: Option<&SsaOperation>| {
            let definition = definition?;
            self.klass_owner_of(method, definition, depth)
        };
        if follow_calls {
            self.merge_web(
                method,
                value,
                resolve,
                Some(|definition: &SsaOperation| {
                    if definition.opcode == MachineOpcode::Call {
                        self.passed_first_argument(method, definition)
                    } else {
                        None
                    }
                }),
            )
        } else {
            self.merge_web(
                method,
                value,
                resolve,
                None::<fn(&SsaOperation) -> Option<SsaValueId>>,
            )
        }
    }

    /// C# `KlassOwnerOf`（4730–4761 行）。
    fn klass_owner_of(
        &self,
        method: &SsaMethod,
        definition: &SsaOperation,
        depth: i32,
    ) -> Option<ProvenFact<i32>> {
        if definition.opcode != MachineOpcode::Load {
            return None;
        }
        let mut slot = self.type_info_slot_definition_index(method, definition);
        // `adrp; add; ldr [x,#0]`：槽地址算在了另一条指令上，位移为 0 时那条指令算出的就是槽地址。
        if slot.is_none()
            && attribute_int(definition, "displacement") == Some(0)
            && let Some(address) = address_input_of(definition)
            && let Some(producer) = self.producer_op(method, address)
        {
            slot = self.type_info_slot_definition_index(method, producer);
        }
        if let Some(slot) = slot {
            return Some(slot);
        }
        self.method_info_klass_owner(method, definition)
            .or_else(|| self.rgctx_klass_owner(method, definition, depth))
    }

    /// C# `MergeWeb`（4767–4788 行）：类型下标按相等网合并——各来源都得认出且指向
    /// 同一个类型；`same` 给出原样转手的那一步。
    fn merge_web<R, S>(
        &self,
        method: &SsaMethod,
        value: SsaValueId,
        resolve: R,
        same: Option<S>,
    ) -> Option<ProvenFact<i32>>
    where
        R: Fn(SsaValueId, Option<&SsaOperation>) -> Option<ProvenFact<i32>>,
        S: Fn(&SsaOperation) -> Option<SsaValueId>,
    {
        let same_ref = same.as_ref();
        PhiWeb::try_agree::<ProvenFact<i32>, _, _, _, _>(
            value,
            |id| self.producer_op(method, id).cloned(),
            |source, definition| {
                if let Some(same) = same_ref
                    && let Some(def) = definition
                    && let Some(passed) = same(def)
                {
                    return PhiWebStep::same_as(passed);
                }
                match resolve(source, definition) {
                    Some(found) => PhiWebStep::known(found),
                    None => PhiWebStep::unknown(),
                }
            },
            |left, right| left.value == right.value,
            Some(|left: &ProvenFact<i32>, right: &ProvenFact<i32>| {
                ProvenFact::new(
                    left.value,
                    std::cmp::min(left.confidence, right.confidence),
                    left.evidence.union(&right.evidence),
                )
            }),
        )
    }

    /// C# `MethodInfoKlassOwner`（4796–4819 行）：`ldr klass,[method,#klass]`。
    /// 当前方法自己的隐藏 `MethodInfo*` 就是本方法的声明类型；GOT 那条必须是
    /// GenericMethod 且 class_inst 解得出 T。
    fn method_info_klass_owner(
        &self,
        method: &SsaMethod,
        definition: &SsaOperation,
    ) -> Option<ProvenFact<i32>> {
        let klass_offset = self
            .runtime_layout()
            .and_then(|layout| layout.method_info_klass)?;
        if attribute_int(definition, "displacement") != Some(klass_offset) {
            return None;
        }
        let method_info = address_input_of(definition)?;
        if self.is_current_method_info(method, method_info)
            && let Some(self_type) = self.self_declaring_type(method)
        {
            return Some(ProvenFact::new(
                self_type,
                EvidenceConfidence::Fact,
                definition.evidence.clone(),
            ));
        }
        let usage = self.method_usage_of(method, method_info)?;
        let (declaring, _) = self.try_inflated_generic_method_parts(&usage)?;
        Some(ProvenFact::new(
            declaring,
            usage.confidence,
            usage.evidence,
        ))
    }

    /// C# `RgctxKlassOwner`（4826–4858 行）：`klass->rgctx_data[i]` 槽里第 i 项的类型定义。
    fn rgctx_klass_owner(
        &self,
        method: &SsaMethod,
        definition: &SsaOperation,
        depth: i32,
    ) -> Option<ProvenFact<i32>> {
        let pointer = self.runtime_layout()?.pointer_size;
        if pointer <= 0 {
            return None;
        }
        let displacement = attribute_int(definition, "displacement")?;
        if displacement < 0 || displacement % pointer != 0 || displacement / pointer >= 4096 {
            return None;
        }
        let table = address_input_of(definition)?;
        let klass = self.try_class_rgctx_table(method, table)?;
        let table_owner = self.klass_owner(method, klass, depth + 1, true)?;
        let slot_index = i32::try_from(displacement / pointer).ok()?;
        let owner_key = if self.self_declaring_type(method) == Some(table_owner.value) {
            method.method.declaring_type.clone()
        } else {
            self.type_key_for(table_owner.value)?
        };
        let slot_type = self.type_definition_index_from_class_rgctx(&owner_key, slot_index)?;
        Some(ProvenFact::new(
            slot_type,
            table_owner.confidence,
            table_owner.evidence.union(&definition.evidence),
        ))
    }

    /// C# `TypeDefinitionIndexFromClassRgctx`（4863–4885 行）：类 RGCTX 槽的
    /// Type/Class/Array 项落到 typeDef 下标。Method 槽不是类指针。
    fn type_definition_index_from_class_rgctx(
        &self,
        owner: &TypeKey,
        slot_index: i32,
    ) -> Option<i32> {
        let definition = self.match_unique_type(owner)?;
        let token = definition.value.token?;
        let module = if definition.value.assembly_name.trim().is_empty() {
            owner.assembly.to_string()
        } else {
            definition.value.assembly_name.to_string()
        };
        if module.trim().is_empty() {
            return None;
        }
        let entry = self.facts().try_get_rgctx(Some(&module), token, slot_index)?;
        if !matches!(
            entry.value.kind,
            il2cpp_rgctx_data_type::TYPE
                | il2cpp_rgctx_data_type::CLASS
                | il2cpp_rgctx_data_type::ARRAY
        ) {
            return None;
        }
        let model = self.type_model(entry.value.data_index)?;
        model
            .value
            .type_definition_index
            .or(model.value.generic_definition_index)
    }

    /// C# `TryMethodRgctxNestedStaticField`（4950–4986 行）：泛型方法的 RGCTX 在
    /// `method->rgctx_data` 上，槽按 CodeGenModule 的 RGCTX 表查；查不到就不认。
    fn try_method_rgctx_nested_static_field(
        &self,
        method: &SsaMethod,
        operation: &SsaOperation,
        offset: i64,
        receiver_index: i64,
        value_index: Option<i32>,
    ) -> Option<ProvenFact<FieldOffsetBinding>> {
        self.runtime_layout()?;
        if receiver_index < 0 || receiver_index as usize >= operation.inputs.len() {
            return None;
        }
        let storage = operation.inputs[receiver_index as usize];
        let klass = self.try_static_storage_klass(method, storage)?;
        let (rgctx, slot_offset) = self.try_rgctx_slot_load(method, klass)?;
        let found =
            self.rgctx_class_static_field(method, operation, offset, rgctx, slot_offset, value_index);
        if trace_rgctx_statics() {
            match found.as_ref() {
                Some(tabled) => eprintln!(
                    "[rgctx-static] table {} +{} -> {} current={}",
                    method.method,
                    offset,
                    tabled.value.field,
                    self.is_current_method_rgctx(method, rgctx)
                ),
                None => eprintln!(
                    "[rgctx-static] 表里不是类 / 类型，不认 {} +{} current={}",
                    method.method,
                    offset,
                    self.is_current_method_rgctx(method, rgctx)
                ),
            }
        }
        found
    }

    /// C# `RgctxClassStaticField`（4995–5091 行）：槽是 CLASS / TYPE 时，那个类型的定义上
    /// 该偏移的静态字段唯一就是它。
    fn rgctx_class_static_field(
        &self,
        method: &SsaMethod,
        operation: &SsaOperation,
        offset: i64,
        rgctx: SsaValueId,
        slot_offset: i64,
        value_index: Option<i32>,
    ) -> Option<ProvenFact<FieldOffsetBinding>> {
        let pointer = self.runtime_layout()?.pointer_size;
        if pointer <= 0 || slot_offset < 0 || slot_offset % pointer != 0 {
            return None;
        }
        let (module, token) = self.rgctx_owner_token(method, rgctx)?;
        let slot_index = i32::try_from(slot_offset / pointer).ok()?;
        let entry = self.facts().try_get_rgctx(Some(&module), token, slot_index)?;
        if !matches!(
            entry.value.kind,
            il2cpp_rgctx_data_type::CLASS | il2cpp_rgctx_data_type::TYPE
        ) {
            return None;
        }
        let model = self.type_model(entry.value.data_index)?;
        let declaring = model
            .value
            .type_definition_index
            .or(model.value.generic_definition_index)?;
        let mut named = self.type_key_for(declaring)?;

        let inflated = if model.value.kind != 0x15 {
            None
        } else if self.is_current_method_rgctx(method, rgctx) {
            Some(self.resolve_type(entry.value.data_index, &entry.evidence, 0))
        } else if let Some(owned) = self.usage_rgctx_instance(method, rgctx) {
            self.substituted_type(
                entry.value.data_index,
                &model.value,
                &owned,
                &model.evidence,
                true,
            )
        } else {
            None
        };
        let inflated_instance = match inflated {
            Some(TypeConstraint::ManagedReference {
                ty: Some(reference),
                ..
            }) => Some(reference),
            Some(TypeConstraint::ManagedValue { ty: value, .. }) => Some(value),
            _ => None,
        };
        if let Some(concrete_instance) = inflated_instance.as_ref()
            && concrete_instance.is_constructed()
            && TypeKey::same_definition(concrete_instance, &named)
            && concrete_instance.arguments().iter().all(|argument| {
                !super::fully_shared_generic_abi::FullySharedGenericAbi::is_fully_shared_generic_type(
                    argument,
                ) && !Self::is_bare_type_parameter(argument)
            })
            && let Some(generic_static) =
                self.find_static_field_at_offset(concrete_instance, offset)
        {
            // 仅对闭合具体实例（如 Cache<Vector3>）走 GenericStaticLayout 查膨胀后的偏移，
            // 并保留 concreteInstance 作为声明类型（不丢泛型实参）。
            let access = Self::static_access_name(&generic_static.key.name, concrete_instance);
            let mut field_key = FieldKey::new(concrete_instance.clone(), access);
            if let Some(token) = generic_static.key.token {
                field_key = field_key.with_token(token);
            }
            return Some(ProvenFact::new(
                FieldOffsetBinding {
                    field: field_key,
                    offset,
                    is_static: true,
                    receiver_input_index: None,
                    value_input_index: value_index,
                    field_type: Some(generic_static.ty.clone()),
                    base_receiver: None,
                    stored_width: 0,
                },
                entry.confidence,
                entry.evidence.union(&operation.evidence),
            ));
        }

        let candidates: Vec<ProvenFact<FieldDefinition>> = self
            .facts()
            .fields()
            .values()
            .filter(|field| {
                field.value.offset.is_some_and(|o| o as i64 == offset)
                    && field.value.declaring_type_index == declaring
                    && self.occupies_static_storage(&field.value)
            })
            .cloned()
            .collect();
        if candidates.len() != 1 {
            return None;
        }
        let candidate = candidates[0].clone();
        let mut field_type = match candidate.value.type_index {
            Some(type_index) => self.resolve_type(type_index, &candidate.evidence, 0),
            None => TypeConstraint::unknown(candidate.evidence.clone()),
        };
        if let Some(instance) = inflated_instance.as_ref()
            && instance.is_constructed()
            && TypeKey::same_definition(instance, &named)
            && instance.arguments().iter().all(|argument| {
                !super::fully_shared_generic_abi::FullySharedGenericAbi::is_fully_shared_generic_type(
                    argument,
                )
            })
        {
            named = instance.clone();
            if let Some(declared_type) = candidate.value.type_index
                && let Some(declared_model) = self.type_model(declared_type)
                && let Some(substituted) = self.substituted_type(
                    declared_type,
                    &declared_model.value,
                    &MethodKey::new(instance.clone(), ".cctor"),
                    &declared_model.evidence,
                    true,
                )
            {
                field_type = substituted;
            }
        }

        let access_name = Self::static_access_name(&candidate.value.name, &named);
        let mut field_key = FieldKey::new(named, access_name);
        if let Some(token) = candidate.value.token {
            field_key = field_key.with_token(token);
        }
        Some(ProvenFact::new(
            FieldOffsetBinding {
                field: field_key,
                offset,
                is_static: true,
                receiver_input_index: None,
                value_input_index: value_index,
                field_type: Some(field_type),
                base_receiver: None,
                stored_width: self.field_stored_width(&candidate.value).unwrap_or(0),
            },
            std::cmp::min(candidate.confidence, entry.confidence),
            candidate
                .evidence
                .union(&entry.evidence)
                .union(&operation.evidence),
        ))
    }

    /// C# `RgctxOwnerToken`（5097–5132 行）：RGCTX 属于哪个方法定义（当前方法本身，
    /// 或 usage 认得出的被调方法）。
    fn rgctx_owner_token(&self, method: &SsaMethod, rgctx: SsaValueId) -> Option<(String, u32)> {
        let rgctx_offset = self
            .runtime_layout()?
            .method_info_rgctx_data?;
        self.agreed(method, rgctx, |definition| {
            if definition.opcode != MachineOpcode::Load
                || attribute_int(definition, "displacement") != Some(rgctx_offset)
            {
                return None;
            }
            let method_info = address_input_of(definition)?;
            if self.is_current_method_info(method, method_info) {
                let token = method.method.token?;
                let module = method.method.declaring_type.assembly.to_string();
                return Some((module, token));
            }
            let usage = self.method_usage_of(method, method_info)?;
            let definition_index = match usage.value.kind {
                NativeUsageKind::GenericMethod => {
                    let spec_index = i32::try_from(usage.value.index).ok()?;
                    let spec = self.facts().method_specs().get(&spec_index)?;
                    spec.value.method_definition_index
                }
                NativeUsageKind::Method => i32::try_from(usage.value.index).ok()?,
                _ => return None,
            };
            let callee = self.facts().methods().get(&definition_index)?;
            let token = callee.value.token?;
            let owner = self
                .facts()
                .types()
                .get(&callee.value.declaring_type_index)?;
            Some((owner.value.assembly_name.to_string(), token))
        })
    }

    /// C# `TryStaticStorageKlass`（5138–5152 行）：`storage = load(klass, static_fields)`，
    /// 类初始化守卫让 klass 经 φ / Init 调用汇合。
    fn try_static_storage_klass(&self, method: &SsaMethod, storage: SsaValueId) -> Option<SsaValueId> {
        let static_fields = self.runtime_layout()?.static_fields;
        self.agreed(method, storage, |definition| {
            if definition.opcode == MachineOpcode::Load
                && attribute_int(definition, "displacement") == Some(static_fields)
            {
                address_input_of(definition)
            } else {
                None
            }
        })
    }

    /// C# `TryRgctxSlotLoad`（5303–5323 行）：`load(rgctx, i * pointer)`。
    fn try_rgctx_slot_load(
        &self,
        method: &SsaMethod,
        value: SsaValueId,
    ) -> Option<(SsaValueId, i64)> {
        let pointer = self.runtime_layout()?.pointer_size;
        if pointer <= 0 {
            return None;
        }
        self.agreed(method, value, |definition| {
            if definition.opcode != MachineOpcode::Load {
                return None;
            }
            let displacement = attribute_int(definition, "displacement")?;
            if displacement < 0 || displacement % pointer != 0 || displacement / pointer >= 4096 {
                return None;
            }
            let address = address_input_of(definition)?;
            Some((address, displacement))
        })
    }

    /// C# `Agreed<T>`（5338–5356 行）：按相等网求值——φ、拷贝与被调方机器码证明原样
    /// 返回 x0 的调用转手的都是同一个值。
    fn agreed<T, R>(&self, method: &SsaMethod, value: SsaValueId, resolve: R) -> Option<T>
    where
        T: Clone + PartialEq,
        R: Fn(&SsaOperation) -> Option<T>,
    {
        PhiWeb::try_agree::<T, _, _, _, fn(&T, &T) -> T>(
            value,
            |id| self.producer_op(method, id).cloned(),
            |_source, definition| {
                let Some(definition) = definition else {
                    return PhiWebStep::unknown();
                };
                if definition.opcode == MachineOpcode::Call
                    && let Some(passed) = self.passed_first_argument(method, definition)
                {
                    return PhiWebStep::same_as(passed);
                }
                match resolve(definition) {
                    Some(found) => PhiWebStep::known(found),
                    None => PhiWebStep::unknown(),
                }
            },
            |left, right| left == right,
            None,
        )
    }

    /// C# `SelfDeclaringType`（6708–6735 行）：本方法所属类型的定义下标。先按方法键找，
    /// 找不到时按入口地址找唯一声明类型。
    pub(crate) fn self_declaring_type(&self, method: &SsaMethod) -> Option<i32> {
        if let Some(by_key) = self.find_method(&method.method)
            && by_key.can_rewrite()
        {
            return Some(by_key.value.declaring_type_index);
        }
        let address = method.entry_address?;
        let mut matched: Vec<i32> = self
            .methods_at_address(address)
            .into_iter()
            .map(|candidate| candidate.value.declaring_type_index)
            .collect();
        matched.sort_unstable();
        matched.dedup();
        (matched.len() == 1).then(|| matched[0])
    }

    /// C# `OccupiesStaticStorage`（6759–6760 行）：真正占 `klass->static_fields` 的字段。
    pub(crate) fn occupies_static_storage(&self, field: &FieldDefinition) -> bool {
        self.is_static_field(field) && !self.is_literal_field(field)
    }

    /// C# `IsLiteralField`（6768–6771 行）。
    pub(crate) fn is_literal_field(&self, field: &FieldDefinition) -> bool {
        field.type_index.is_some_and(|type_index| {
            self.type_model(type_index)
                .is_some_and(|model| model.value.attributes & FIELD_ATTRIBUTE_LITERAL != 0)
        })
    }

    /// C# `StaticAccessName`（6777–6788 行）：Unity 把 `Vector3.zero` 编成私有静态字段
    /// `zeroVector`，按「字段名 = 属性 + 类型词尾」收回来。
    pub(crate) fn static_access_name(field_name: &str, owner: &TypeKey) -> String {
        if owner.namespace.as_ref() != "UnityEngine" || field_name.is_empty() {
            return field_name.to_string();
        }
        Self::try_unity_static_property(field_name, &owner.name)
            .unwrap_or_else(|| field_name.to_string())
    }

    /// C# `TryUnityStaticProperty`（6790–6822 行）。
    fn try_unity_static_property(field_name: &str, type_name: &str) -> Option<String> {
        for (suffix, type_prefix) in [
            ("Vector", "Vector"),
            ("Color", "Color"),
            ("Quaternion", "Quaternion"),
        ] {
            if field_name.len() <= suffix.len()
                || !field_name.ends_with(suffix)
                || !type_name.starts_with(type_prefix)
            {
                continue;
            }
            let stem = &field_name[..field_name.len() - suffix.len()];
            if stem.is_empty() || !stem.chars().next().is_some_and(|c| c.is_lowercase()) {
                continue;
            }
            return Some(stem.to_string());
        }
        None
    }

    /// C# `FieldOwner`（5500–5514 行）：膨胀出来的实例作为字段宿主，但嵌套 `<>c` 这类
    /// 同名不是同类型时仍用命名宿主。
    fn field_owner(named: &TypeKey, inflated: Option<&TypeKey>, _field_name: &str) -> TypeKey {
        let Some(ty) = inflated else {
            return named.clone();
        };
        if CompilerGeneratedNames::same_type_name(named.name.as_ref(), ty.name.as_ref()) {
            ty.clone()
        } else {
            named.clone()
        }
    }

    /// C# `FieldStoredWidth`（6508–6524 行）：字段在实例里的存储宽度（字节）。
    pub(crate) fn field_stored_width(&self, field: &FieldDefinition) -> Option<i32> {
        let index = field.type_index?;
        match self.resolve_type(index, &EvidenceSet::empty(), 0) {
            TypeConstraint::ManagedReference { .. } => Some(8),
            TypeConstraint::ManagedValue { ty, .. } => self.unboxed_instance_size_of(&ty),
            TypeConstraint::Integer { width, .. } if width > 0 => Some((width + 7) / 8),
            TypeConstraint::Float { width, .. } if width > 0 => Some((width + 7) / 8),
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } | TypeConstraint::Float { width, .. }
                    if *width > 0 =>
                {
                    Some((*width + 7) / 8)
                }
                _ => None,
            },
            _ => None,
        }
    }

    /// 静态存储基址所属类的实例化；说不清、或不是 storage_owner 这个定义时为空。
    pub fn closed_storage_instance(
        &self,
        method: &SsaMethod,
        storage: SsaValueId,
        static_fields: i64,
        storage_owner: i32,
    ) -> Option<TypeKey> {
        let closed = self.closed_storage_klass(method, storage, static_fields)?;
        if !closed.is_constructed() {
            return None;
        }
        let owner = self.type_key_for(storage_owner)?;
        TypeKey::same_definition(&owner, &closed).then_some(closed)
    }

    /// C# `ClosedStaticFieldType`（28–33 行）：静态字段的类型按存储所属类的实例化代换；
    /// 代换不完整时为空（调用方照旧按声明解析）。
    pub fn closed_static_field_type(
        &self,
        closed: Option<&TypeKey>,
        field: &ProvenFact<FieldDefinition>,
    ) -> Option<TypeConstraint> {
        let instance = closed?;
        let type_index = field.value.type_index?;
        let model = self.type_model(type_index)?;
        self.substituted_type(
            type_index,
            &model.value,
            &MethodKey::new(instance.clone(), ".cctor"),
            &field.evidence,
            false,
        )
    }

    /// 类 RGCTX 第 index 项（TYPE / CLASS）按表所在类的实例化膨胀后的类型键
    /// （C# `RgctxClassInstance`：项里的类型形参按表所在类的实例化代换，参数在作用域内照收）。
    pub fn rgctx_class_instance(&self, owner: &TypeKey, index: i32) -> Option<TypeKey> {
        if !owner.is_constructed() {
            return None;
        }
        let definition = self.match_unique_type(owner)?;
        let token = definition.value.token?;
        let module = if definition.value.assembly_name.trim().is_empty() {
            owner.assembly.to_string()
        } else {
            definition.value.assembly_name.to_string()
        };
        if module.trim().is_empty() {
            return None;
        }
        let entry = self.facts().try_get_rgctx(Some(&module), token, index)?;
        if !matches!(
            entry.value.kind,
            il2cpp_rgctx_data_type::TYPE | il2cpp_rgctx_data_type::CLASS
        ) {
            return None;
        }
        let model = self.type_model(entry.value.data_index)?;
        let substituted = self.substituted_type(
            entry.value.data_index,
            &model.value,
            &MethodKey::new(owner.clone(), ".rgctx"),
            &model.evidence,
            true,
        )?;
        match substituted {
            TypeConstraint::ManagedReference {
                ty: Some(reference),
                ..
            } => Some(reference),
            TypeConstraint::ManagedValue { ty: value, .. } => Some(value),
            TypeConstraint::Enum {
                ty: enumeration, ..
            } => Some(enumeration),
            _ => None,
        }
    }

    fn closed_storage_klass(
        &self,
        method: &SsaMethod,
        storage: SsaValueId,
        static_fields: i64,
    ) -> Option<TypeKey> {
        let definition = self.producer_op(method, storage)?;
        if definition.opcode != MachineOpcode::Load {
            return None;
        }
        let displacement = attribute_int(definition, "displacement")?;
        if displacement != static_fields {
            return None;
        }
        let klass = address_input_of(definition)?;
        self.closed_klass(method, klass, 0)
    }

    /// C# `ClosedKlass`（47–65 行）：按相等网（`PhiWeb.TryAgree`）看各来源——
    /// 类初始化守卫两侧的 φ、被调方机器码证明原样返回 x0 的调用；各来源一致才算。
    fn closed_klass(&self, method: &SsaMethod, value: SsaValueId, depth: i32) -> Option<TypeKey> {
        if depth > 6 {
            return None;
        }
        PhiWeb::try_agree::<TypeKey, _, _, _, fn(&TypeKey, &TypeKey) -> TypeKey>(
            value,
            |id| self.producer_op(method, id).cloned(),
            |_id, definition| match definition {
                None => PhiWebStep::unknown(),
                Some(def) if def.opcode == MachineOpcode::Call => {
                    match self.passed_first_argument(method, def) {
                        Some(passed) => PhiWebStep::same_as(passed),
                        None => PhiWebStep::unknown(),
                    }
                }
                Some(def) => match self.closed_klass_of(method, def, depth) {
                    Some(found) => PhiWebStep::known(found),
                    None => PhiWebStep::unknown(),
                },
            },
            |left, right| left == right,
            None,
        )
    }

    /// C# `ClosedKlassOf`（67–112 行）。
    fn closed_klass_of(
        &self,
        method: &SsaMethod,
        definition: &SsaOperation,
        depth: i32,
    ) -> Option<TypeKey> {
        if definition.opcode != MachineOpcode::Load {
            return None;
        }
        let displacement = attribute_int(definition, "displacement")?;
        let mut slot_key = self.type_info_slot_key(method, definition);
        // `adrp; add; ldr [x,#0]`：槽地址算在了另一条指令上，位移为 0 时那条指令算出的就是槽地址。
        if slot_key.is_none()
            && displacement == 0
            && let Some(address) = address_input_of(definition)
            && let Some(producer) = self.producer_op(method, address)
        {
            slot_key = self.type_info_slot_key(method, producer);
        }
        if let Some(found) = slot_key {
            return Some(found);
        }
        let input = address_input_of(definition)?;
        // MethodInfo* 路：GOT usage 里的膨胀方法（GenericMethod + class_inst 解得出 T）。
        if let Some(klass_offset) = self.runtime_layout().and_then(|l| l.method_info_klass)
            && displacement == klass_offset
        {
            let usage = self.method_usage_of(method, input)?;
            return self.try_inflated_generic_method(&usage);
        }
        // RGCTX 表路：`klass->rgctx_data[i]`，表按定义记、项按表所在类实例化膨胀。
        let layout = self.runtime_layout()?;
        let pointer = layout.pointer_size;
        if pointer <= 0 || displacement < 0 || displacement % pointer != 0 {
            return None;
        }
        let table_owner_id = self.try_class_rgctx_table(method, input)?;
        let table_owner = self.closed_klass(method, table_owner_id, depth + 1)?;
        let index = i32::try_from(displacement / pointer).ok()?;
        self.rgctx_class_instance(&table_owner, index)
    }

    /// C# `TypeInfoSlot`（5516–5529 行）：这条访存落在哪个 TypeInfo 槽上（类型键）。
    fn type_info_slot_key(&self, method: &SsaMethod, definition: &SsaOperation) -> Option<TypeKey> {
        let usage = self.type_info_slot(method, definition)?;
        self.type_key_for_type_index(i32::try_from(usage.value.index).ok()?)
    }

    /// C# `TypeInfoSlot` + `KlassOwnerOf` 的类型定义下标支（4751–4757 行）：
    /// 槽位 usage 指向的 `TypeModel` 的 `TypeDefinitionIndex ?? GenericDefinitionIndex`。
    fn type_info_slot_definition_index(
        &self,
        method: &SsaMethod,
        definition: &SsaOperation,
    ) -> Option<ProvenFact<i32>> {
        let usage = self.type_info_slot(method, definition)?;
        let type_index = i32::try_from(usage.value.index).ok()?;
        let model = self.type_model(type_index)?;
        let declaring = model
            .value
            .type_definition_index
            .or(model.value.generic_definition_index)?;
        Some(ProvenFact::new(
            declaring,
            usage.confidence,
            usage.evidence,
        ))
    }

    /// C# `MethodUsageOf`（4918–4941 行）：这个值是一个膨胀方法的 `MethodInfo*` 时的 usage：
    /// 生产者访存直接落在 Method/GenericMethod 槽上，或槽地址在另一条指令上算出（`SlotBehindAddress`）。
    fn method_usage_of(
        &self,
        method: &SsaMethod,
        value: SsaValueId,
    ) -> Option<ProvenFact<khymics_frontend::metadata::metadata_usage::MetadataUsage>> {
        let definition = self.producer_op(method, value)?;
        let mut evidence = definition.evidence.clone();
        for slot in candidate_slots(method, definition) {
            if let Some((found, _)) = self.try_resolve_usage_at(slot, &mut evidence)
                && matches!(
                    found.value.kind,
                    NativeUsageKind::Method | NativeUsageKind::GenericMethod
                )
            {
                return Some(found);
            }
        }
        let behind = self.slot_behind_address(method, definition, &mut evidence)?;
        matches!(
            behind.value.kind,
            NativeUsageKind::Method | NativeUsageKind::GenericMethod
        )
        .then_some(behind)
    }

    /// C# `TryInflatedGenericMethod`（5422–5444 行）：GenericMethod usage 的 class_inst
    /// 膨胀出带实参的声明类型键。返回 `(声明类型定义下标, 膨胀类型键)`。
    fn try_inflated_generic_method_parts(
        &self,
        usage: &ProvenFact<khymics_frontend::metadata::metadata_usage::MetadataUsage>,
    ) -> Option<(i32, TypeKey)> {
        if usage.value.kind != NativeUsageKind::GenericMethod {
            return None;
        }
        let spec_index = i32::try_from(usage.value.index).ok()?;
        let spec = self.facts().method_specs().get(&spec_index)?;
        if spec.value.class_inst_index < 0 {
            return None;
        }
        let inst = self
            .facts()
            .generic_insts()
            .get(&spec.value.class_inst_index)?;
        if inst.value.type_indices.is_empty() {
            return None;
        }
        let method = self.method_definition(spec.value.method_definition_index)?;
        let owner = self.type_key_for(method.value.declaring_type_index)?;
        let mut arguments: Vec<TypeKey> = Vec::new();
        for type_index in &inst.value.type_indices {
            let resolved = self.resolve_type(*type_index, &usage.evidence, 0);
            arguments.push(ManagedArrayType::key_of(&resolved)?);
        }
        let mut inflated = owner;
        inflated.generic_arguments = Arc::from(arguments);
        Some((method.value.declaring_type_index, inflated))
    }

    /// C# `TryInflatedGenericMethod` 的膨胀类型键支（供 `ClosedKlassOf` 使用）。
    fn try_inflated_generic_method(
        &self,
        usage: &ProvenFact<khymics_frontend::metadata::metadata_usage::MetadataUsage>,
    ) -> Option<TypeKey> {
        self.try_inflated_generic_method_parts(usage)
            .map(|(_, inflated)| inflated)
    }

    /// C# `TryClassRgctxTable`（4892–4916 行）：表指针是 `load(klass, Il2CppClass.rgctx_data)`，
    /// 经 φ/拷贝/原样返回调用转手时按相等网各来源一致才算，给出 klass 值。
    fn try_class_rgctx_table(&self, method: &SsaMethod, table: SsaValueId) -> Option<SsaValueId> {
        let rgctx_offset = self.runtime_layout().and_then(|l| l.class_rgctx_data)?;
        PhiWeb::try_agree::<SsaValueId, _, _, _, fn(&SsaValueId, &SsaValueId) -> SsaValueId>(
            table,
            |id| self.producer_op(method, id).cloned(),
            |_id, definition| match definition {
                Some(def) if def.opcode == MachineOpcode::Call => {
                    match self.passed_first_argument(method, def) {
                        Some(passed) => PhiWebStep::same_as(passed),
                        None => PhiWebStep::unknown(),
                    }
                }
                Some(def)
                    if def.opcode == MachineOpcode::Load
                        && attribute_int(def, "displacement") == Some(rgctx_offset) =>
                {
                    match address_input_of(def) {
                        Some(address) => PhiWebStep::known(address),
                        None => PhiWebStep::unknown(),
                    }
                }
                _ => PhiWebStep::unknown(),
            },
            |left, right| left == right,
            None,
        )
    }
}

fn trace_rgctx_statics() -> bool {
    static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *TRACE.get_or_init(|| crate::cached_env!("IL2CPP_TRACE_RGCTXSTATIC") == Some("1"))
}
