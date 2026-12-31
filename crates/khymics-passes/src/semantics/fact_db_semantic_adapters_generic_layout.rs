//! Port of `Khymics.Decompiler/Semantics/FactDbSemanticAdapters.GenericLayout.cs`
//! （`FactDbSemanticAdapters` partial 的泛型布局部分）。
//!
//! 已移植：`GenericValueLayout`/`GenericValueLayoutCore`（50–120 行，含 depth==0
//! `BodyInstanceOf` 特化视图与经中心真实缓存槽的缓存/防环/incomplete 语义，见
//! `generic_value_layout_core` 注），`InstanceViewLayout`/`OpenFieldType`
//! （BodyInstance.cs 182–216 行，中心 `substituted_type` 已移植，见中心文件）、
//! `ComputeGenericValueLayout`（847–863 行）、`ValueInstanceLayout`（866–938 行）、
//! `UniqueValueTypeDefinition` 的可用支（944–969 行，精确拼法退到 `match_unique_type`）、
//! `SizeAlignOfType`（1061–1172 行）、`SubstitutedArrayType`/`SubstitutedPointerType`/
//! `InstantiatedTypeKeyWithSubstitution`/`SubstitutedKey`（1178–1344 行）、
//! `ContainsTypeParameter`（1347–1352 行）、`SizeAlignOfKey` 的数组/共享枚举占位/
//! 基元/引用支（1355–1482 行的可用支）、`SizeAlignOfValueDefinition`/`IsEnumDefinition`
//! （1597–1675 行）、`GenericParameterCount`/`GenericArity`/`AlignUp`（391–410、
//! 1050–1058 行，原有实现保留）。`generic_value_type_instance_fields` 现走真实计算
//! （不再恒 `None`），把 `GenericLayoutField` 转成 `ValueTypeField`（偏移/类型）。
//!
//! 类路径家族已移植（128–813 行，C# 顺序）：`GenericClassLayout`/`GenericClassLayoutCore`/
//! `ComputeGenericClassLayout`/`GenericStaticLayout`/`ClosedArgumentsForStatic`/
//! `StaticInstanceLayout`/`ParentInstance`（含 GENERICINST 父类 spec）/
//! `ClassInstanceExtent`/`ClassInstanceLayout`/`ComputeClassInstanceLayout`/
//! `ActualInstanceSize`/`ReferenceInstanceOffsets`/`ArgumentDependentLayout`/
//! `ArgumentDependentAncestors`/`ArgumentDependentAncestorField`，及 `UniqueClassDefinition`
//! （815–845 行，值型对应支的镜像）。中心文件中仅有缓存槽而无访问器的助手
//! （`TypeChainIndices`/`NextParentTypeIndex`/`InstanceSizeOf`/`ClosedGenericArguments`/
//! `CloseArgumentIndices`/`TryParentGenericInst`/`ParentSpecIndices`/`AreClosed`，
//! 以及 `GenericLayout.cs` 外的 `ValueTypeOffsetsAreBoxed`/`DeclaringTypeKey`/
//! `OccupiesStaticStorage`/`IsLiteralField`）由本文件以 `_layout` 后缀名本地移植
//! （事实图可达：`parent_type_spec_index`/`instance_size`/`generic_constraints` 均在前端）。
//! `HasValueTypeConstraintOnDefinition`（BodyInstance.cs 241–267 行）同样本地移植，
//! 值型 `ValueInstanceLayout` 的 allowOpen 门也随之接上。
//!
//! NOTE(port): 仍未移植支（精确缺口签名见各函数注）：
//! - StaticInstanceLayout ThreadStatic exclusion: Il2CppFieldOffsets.IsThreadLocalStatic and CustomAttributes.IsThreadStatic have no frontend tables; the static bit itself is read via the central `is_static_field` (field type's TypeModel.Attributes & FIELD_ATTRIBUTE_STATIC — frontend `TypeModel::new` currently leaves attributes 0, so it reads false until field attrs are populated). ClosedArgumentsForStatic direct _bodyInstance.Class branch missing signature: current_body_instance_arguments() -> Option<Arc<[TypeKey]>> (current_body_instance in body_instance.rs is a private fn). TraceReferenceLayouts census (diagnostics only) not ported.
//! - 缓存槽已由中心换型为真实类型并经本文件接线：`generic_layouts`/`generic_class_layouts`/
//!   `class_instance_layouts`/`generic_static_layouts`/`argument_dependent_ancestors`/
//!   `type_chain_indices`（含 `_layoutDepthOrCycleHit` 的 incomplete 不缓存语义）、
//!   `generic_parameter_counts` 与 `_instanceViewLayouts`；`actual_instance_sizes` 与
//!   `reference_instance_offsets` 原即真实类型、直接使用。
//! - `WithInstantiatedArguments`（1490–1518 行）、`TypesNamedLike`（`types_named_like`）、
//!   `SizeAlignOfShortName`/`SizeAlignOfShortGenericName`（1524–1591 行）、
//!   `TraceReferenceLayouts` 普查（诊断输出）均已移植接线。
//! - `MethodReturnType` 泛型代换（1681–1745 行）在中心 `IMethodReturnTypeLookup`
//!   实现里（`method_return_type` 等）。

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;

use khymics_core::evidence::{EvidenceSet, ProvenFact};
use khymics_core::ir::{ManagedArrayType, MemoryRegion, Signedness, TypeConstraint};
use khymics_core::model::{MethodKey, TypeKey};
use khymics_frontend::metadata::fact_models::{FieldDefinition, TypeDefinition, TypeModel};

use super::fact_db_semantic_adapters::{
    FIELD_ATTRIBUTE_LITERAL, FactDbSemanticAdapters, wrap_by_ref,
};
use super::fully_shared_generic_abi::FullySharedGenericAbi;
use super::semantic_resolvers::ValueTypeField;

/// C# `GenericValueLayoutInfo`（27–32 行）+ `GenericLayoutField`（22 行）。
#[derive(Clone, Debug)]
pub struct GenericLayoutField {
    pub field: FieldDefinition,
    pub offset: i64,
    pub size: i64,
    pub ty: TypeConstraint,
}

#[derive(Clone, Debug)]
pub struct GenericValueLayoutInfo {
    pub definition: TypeDefinition,
    pub fields: Arc<[GenericLayoutField]>,
    pub size: i64,
    pub alignment: i64,
    pub actual_size: i64,
}

/// C# `MaximumLayoutDepth`（48 行）。
const MAXIMUM_LAYOUT_DEPTH: i32 = 16;

pub(crate) type SizeAlign = (i64, i64, TypeConstraint);

thread_local! {
    /// C# `_activeGenericValueLayouts` / `_activeGenericClassLayouts`：算布局时的防环集。
    /// 并行 worker 共用一个适配器，共享一张集会把别的 worker 正在算的同一个类型当成环
    /// （拿不到布局），按线程记。
    static ACTIVE_GENERIC_VALUE_LAYOUTS: std::cell::RefCell<indexmap::IndexSet<TypeKey>> =
        std::cell::RefCell::new(indexmap::IndexSet::new());
    static ACTIVE_GENERIC_CLASS_LAYOUTS: std::cell::RefCell<indexmap::IndexSet<TypeKey>> =
        std::cell::RefCell::new(indexmap::IndexSet::new());
    /// C# `_layoutDepthOrCycleHit`：本轮深算是否触及深度上限或环。同上，按线程记。
    static LAYOUT_DEPTH_OR_CYCLE_HIT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// 静态布局 / 类实例布局 / 实际实例大小 / 引用共享布局的防环集。原来是把占位 `None`
    /// 先塞进共享缓存：别的 worker 在这段窗口里读到占位 `None`，就把「正在算」当成
    /// 「算不出」（布局/大小拿不到），输出随调度变。防环只对同一条递归链成立，按线程记。
    static ACTIVE_STATIC_LAYOUTS: std::cell::RefCell<indexmap::IndexSet<(i32, TypeKey)>> =
        std::cell::RefCell::new(indexmap::IndexSet::new());
    static ACTIVE_CLASS_INSTANCE_LAYOUTS: std::cell::RefCell<indexmap::IndexSet<(i32, TypeKey)>> =
        std::cell::RefCell::new(indexmap::IndexSet::new());
    static ACTIVE_ACTUAL_INSTANCE_SIZES: std::cell::RefCell<indexmap::IndexSet<i32>> =
        std::cell::RefCell::new(indexmap::IndexSet::new());
    static ACTIVE_REFERENCE_OFFSETS: std::cell::RefCell<indexmap::IndexSet<i32>> =
        std::cell::RefCell::new(indexmap::IndexSet::new());
}

impl FactDbSemanticAdapters {
    // ---- 已有成员保留：layout_varies / generic_parameter_count / generic_arity / align_up ----

    /// C# `LayoutVariesWithGenericParameter`（FactDbSemanticAdapters.cs:9558–9560）：
    /// 入口包装，实际判定在 `layout_varies_with_generic_parameter_core`。
    pub fn layout_varies_with_generic_parameter(
        &self,
        ty: &TypeKey,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<bool> {
        self.layout_varies_with_generic_parameter_core(ty, context_declaring_type, 0)
    }

    /// C# `_layoutDepthOrCycleHit` 的置位（深度上限/环触及）。按线程记（见 `LAYOUT_DEPTH_OR_CYCLE_HIT`），
    /// `saved`/恢复的配对见各缓存核心。
    fn note_layout_depth_or_cycle_hit(&self) {
        LAYOUT_DEPTH_OR_CYCLE_HIT.with(|slot| slot.set(true));
    }

    /// 清零并返回先前值（C# 核心入口的 `savedHit` 取得）。
    fn take_layout_depth_or_cycle_hit(&self) -> bool {
        LAYOUT_DEPTH_OR_CYCLE_HIT.with(|slot| slot.replace(false))
    }

    /// 当前值（C# 的 `incomplete = _layoutDepthOrCycleHit`）。
    fn layout_depth_or_cycle_hit(&self) -> bool {
        LAYOUT_DEPTH_OR_CYCLE_HIT.with(|slot| slot.get())
    }

    /// 恢复先前值（C# `finally` 的 `savedHit || _layoutDepthOrCycleHit`）。
    fn restore_layout_depth_or_cycle_hit(&self, saved_hit: bool) {
        LAYOUT_DEPTH_OR_CYCLE_HIT.with(|slot| slot.set(saved_hit || slot.get()));
    }

    /// 类定义带的类型形参个数，含从外层抄来的（`Dictionary`2.Enumerator` 是 2，`Outer`1.Inner`2` 是 3）。
    /// C# `GenericParameterCount`（391–410 行）过中心 `generic_parameter_counts` 缓存槽。
    pub fn generic_parameter_count(&self, definition_index: i32) -> i32 {
        let cache = self.generic_parameter_counts_cache();
        if let Some(cached) = cache
            .lock()
            .expect("generic_parameter_counts poisoned")
            .get(&definition_index)
            .copied()
        {
            return cached;
        }
        let mut count = 0i32;
        let mut current = self
            .facts()
            .types()
            .get(&definition_index)
            .map(|fact| fact.value.clone());
        let mut hops = 0;
        while let Some(definition) = current {
            count += Self::generic_arity(&definition.name);
            hops += 1;
            if hops >= 16 {
                break;
            }
            current = definition
                .declaring_type_index
                .and_then(|outer| self.facts().types().get(&outer))
                .map(|fact| fact.value.clone());
        }
        cache
            .lock()
            .expect("generic_parameter_counts poisoned")
            .insert(definition_index, count);
        count
    }

    fn generic_parameter_count_of(&self, definition: &TypeDefinition) -> i32 {
        self.generic_parameter_count(definition.index)
    }

    /// 名字里的反引号元数（`List`1` → 1）；没有反引号为 0。
    pub fn generic_arity(name: &str) -> i32 {
        match name.rfind('`') {
            Some(tick) if tick > 0 => name[tick + 1..].parse::<i32>().unwrap_or(0),
            _ => 0,
        }
    }

    pub fn align_up(value: i64, alignment: i64) -> i64 {
        if alignment <= 1 {
            value
        } else {
            (value + alignment - 1) / alignment * alignment
        }
    }

    // ---- 公开入口：泛型值类型实例字段（真实计算） ----

    /// 泛型实例化类型的实例字段布局（值类型部分）。
    /// 现走 `generic_value_layout` 真算；算不出返回 `None`（不伪造）。
    pub fn generic_value_type_instance_fields(
        &self,
        constructed: &TypeKey,
    ) -> Option<Arc<[ValueTypeField]>> {
        let layout = self.generic_value_layout(constructed, 0, false)?;
        let declaring = self
            .type_key_for(layout.definition.index)
            .unwrap_or_else(|| constructed.definition());
        let fields: Vec<ValueTypeField> = layout
            .fields
            .iter()
            .map(|field| ValueTypeField {
                key: khymics_core::model::FieldKey::new(
                    declaring.clone(),
                    field.field.name.clone(),
                ),
                offset: i32::try_from(field.offset).unwrap_or(i32::MAX),
                ty: field.ty.clone(),
            })
            .collect();
        Some(Arc::from(fields))
    }

    // ---- GenericValueLayout（50–120 行） ----

    /// C# `GenericValueLayout`（50–76 行）：深度门、打印形拆解、depth==0 的
    /// `BodyInstanceOf` 特化视图（66–69 行，`instance_view_layout`）、scoped 双试。
    pub(crate) fn generic_value_layout(
        &self,
        constructed: &TypeKey,
        depth: i32,
        allow_open: bool,
    ) -> Option<GenericValueLayoutInfo> {
        let found = self.generic_value_layout_impl(constructed, depth, allow_open);
        found
    }

    fn generic_value_layout_impl(
        &self,
        constructed: &TypeKey,
        depth: i32,
        allow_open: bool,
    ) -> Option<GenericValueLayoutInfo> {
        if depth >= MAXIMUM_LAYOUT_DEPTH {
            self.note_layout_depth_or_cycle_hit();
            return None;
        }
        let mut constructed = constructed.clone();
        if !constructed.is_constructed() {
            match super::printed_generic_type_keys::PrintedGenericTypeKeys::try_parse(&constructed)
            {
                Some(parsed) => constructed = parsed,
                None => return None,
            }
        }
        if depth == 0
            && let Some(closed) = self.body_instance_of(&constructed)
        {
            return self.instance_view_layout(&constructed, &closed, true);
        }
        let scoped = self.canonical_printed(&constructed, true);
        self.generic_value_layout_core(&scoped, depth, allow_open)
            .or_else(|| {
                let canonical = self.canonical_printed(&scoped, false);
                if canonical != scoped {
                    self.generic_value_layout_core(&canonical, depth, allow_open)
                } else {
                    None
                }
            })
    }

    /// C# `GenericValueLayoutCore`（78–120 行）：含裸形参且 allowOpen 时直算不缓存；
    /// 否则查中心 `generic_layouts` 缓存、active 集合防环，触及深度/环（incomplete）
    /// 时不缓存 null（C# 112–117 行注释：防截断污染会话级缓存）。
    fn generic_value_layout_core(
        &self,
        constructed: &TypeKey,
        depth: i32,
        allow_open: bool,
    ) -> Option<GenericValueLayoutInfo> {
        if allow_open && Self::contains_type_parameter(constructed, 0) {
            return self.compute_generic_value_layout(constructed, depth, true);
        }
        let cache = self.generic_layouts_cache();
        if let Some(cached) = cache
            .lock()
            .expect("generic_layouts poisoned")
            .get(constructed)
        {
            return cached.clone().map(|layout| (*layout).clone());
        }
        let inserted = ACTIVE_GENERIC_VALUE_LAYOUTS
            .with(|active| active.borrow_mut().insert(constructed.clone()));
        if !inserted {
            self.note_layout_depth_or_cycle_hit();
            return None;
        }
        let saved_hit = self.take_layout_depth_or_cycle_hit();
        let computed = self.compute_generic_value_layout(constructed, depth, false);
        let incomplete = self.layout_depth_or_cycle_hit();
        self.restore_layout_depth_or_cycle_hit(saved_hit);
        ACTIVE_GENERIC_VALUE_LAYOUTS.with(|active| {
            active.borrow_mut().shift_remove(constructed);
        });
        if computed.is_some() || !incomplete {
            cache
                .lock()
                .expect("generic_layouts poisoned")
                .insert(constructed.clone(), computed.clone().map(Arc::new));
        }
        computed
    }

    /// C# `InstanceViewLayout`（BodyInstance.cs 182–210）：偏移/体积取闭合实例
    /// `closed` 的布局，字段类型取定义视图 `open` 里声明的（`open_field_type`）；
    /// 有任一字段的开放类型说不出就整份放弃。结果过中心 `_instanceViewLayouts` 缓存槽。
    fn instance_view_layout(
        &self,
        open: &TypeKey,
        closed: &TypeKey,
        value: bool,
    ) -> Option<GenericValueLayoutInfo> {
        let cache = self.instance_view_layouts_cache();
        let cache_key = (open.clone(), closed.clone(), value);
        if let Some(cached) = cache
            .lock()
            .expect("instance_view_layouts poisoned")
            .get(&cache_key)
        {
            return cached.clone().map(|layout| (*layout).clone());
        }
        let closed_layout = if value {
            self.generic_value_layout_core(closed, 0, false)
        } else {
            self.generic_class_layout_core(closed, 0, false)
        };
        let merged = closed_layout.and_then(|closed_layout| {
            let mut fields: Vec<GenericLayoutField> =
                Vec::with_capacity(closed_layout.fields.len());
            for field in closed_layout.fields.iter() {
                let Some(ty) = self.open_field_type(&field.field, open) else {
                    break;
                };
                fields.push(GenericLayoutField {
                    field: field.field.clone(),
                    offset: field.offset,
                    size: field.size,
                    ty,
                });
            }
            (fields.len() == closed_layout.fields.len()).then(|| GenericValueLayoutInfo {
                definition: closed_layout.definition.clone(),
                fields: Arc::from(fields),
                size: closed_layout.size,
                alignment: closed_layout.alignment,
                actual_size: closed_layout.actual_size,
            })
        });
        cache
            .lock()
            .expect("instance_view_layouts poisoned")
            .insert(cache_key, merged.clone().map(Arc::new));
        merged
    }

    /// C# `OpenFieldType`（BodyInstance.cs 212–216）：字段声明的类型，类型形参按
    /// `open` 的实参代换（`parameters_in_scope: true`，方法键为 `MethodKey(open, "")`）。
    fn open_field_type(&self, field: &FieldDefinition, open: &TypeKey) -> Option<TypeConstraint> {
        let type_index = field.type_index?;
        let model = self.type_model(type_index)?;
        let method = MethodKey::new(open.clone(), "");
        self.substituted_type(type_index, &model.value, &method, &model.evidence, true)
    }

    /// C# `ComputeGenericValueLayout`（847–863 行）+ `UniqueValueTypeDefinition`（944–969 行）。
    fn compute_generic_value_layout(
        &self,
        constructed: &TypeKey,
        depth: i32,
        allow_open: bool,
    ) -> Option<GenericValueLayoutInfo> {
        let definition_key = constructed.definition();
        let arity = constructed.arguments().len() as i32;
        let definition = self.unique_value_type_definition(&definition_key, arity)?;
        if arity > 0 && self.generic_parameter_count_of(&definition) == 0 {
            return None;
        }
        let name_arity = Self::generic_arity(&definition.name);
        if name_arity > 0
            && name_arity != arity
            && self.generic_parameter_count_of(&definition) != arity
        {
            return None;
        }
        // `WithInstantiatedArguments`（1490–1518 行）：打印形短名实参按 metadata 里该泛型定义
        // 实际出现过的实例回填。
        let instantiated = self.with_instantiated_arguments(constructed, &definition);
        self.value_instance_layout(&definition, instantiated.arguments(), depth, allow_open)
    }

    /// C# `WithInstantiatedArguments`（GenericLayout.cs:1490–1518）。
    fn with_instantiated_arguments(
        &self,
        constructed: &TypeKey,
        definition: &TypeDefinition,
    ) -> TypeKey {
        let slot = self.instantiations_slot();
        let map = {
            let mut guard = slot.lock().expect("instantiations poisoned");
            if guard.is_none() {
                let mut map: IndexMap<i32, Vec<Vec<i32>>> = IndexMap::new();
                for model in self.facts().type_models().values() {
                    if let Some(generic_definition) = model.value.generic_definition_index
                        && !model.value.generic_argument_type_indices.is_empty()
                    {
                        map.entry(generic_definition)
                            .or_default()
                            .push(model.value.generic_argument_type_indices.clone());
                    }
                }
                *guard = Some(Arc::new(map));
            }
            guard
                .as_ref()
                .cloned()
                .expect("instantiations populated above")
        };
        let arguments = constructed.arguments();
        let mut updated: Option<Vec<TypeKey>> = None;
        for position in 0..arguments.len() {
            let argument = &arguments[position];
            if argument.is_constructed() || !argument.namespace.is_empty() {
                continue;
            }
            let named = self.types_named_like(argument);
            if named.len() <= 1 {
                continue;
            }
            let Some(instances) = map.get(&definition.index) else {
                continue;
            };
            let mut used: Vec<i32> = instances
                .iter()
                .filter_map(|instance| {
                    let argument_index = *instance.get(position)?;
                    self.facts()
                        .type_models()
                        .get(&argument_index)
                        .and_then(|model| model.value.type_definition_index)
                })
                .filter(|index| named.iter().any(|candidate| candidate.value.index == *index))
                .collect();
            used.sort_unstable();
            used.dedup();
            if let [exact] = used[..]
                && let Some(fact) = self.facts().types().get(&exact)
            {
                let replacement = self.declaring_type_key_of(&fact.value);
                updated.get_or_insert_with(|| arguments.to_vec())[position] = replacement;
            }
        }
        match updated {
            Some(arguments) => TypeKey::with_generic_arguments(
                constructed.assembly.clone(),
                constructed.namespace.clone(),
                constructed.name.clone(),
                arguments,
            ),
            None => constructed.clone(),
        }
    }

    /// C# `SizeAlignOfShortName`（GenericLayout.cs:1524–1549）：打印形短名在多个同名定义间
    /// 一致时给出体积/对齐，不一致或量不出返回 None。
    fn size_align_of_short_name(
        &self,
        key: &TypeKey,
        evidence: &EvidenceSet,
        depth: i32,
    ) -> Option<SizeAlign> {
        let ptr = self.pointer_size();
        let mut agreed: Option<SizeAlign> = None;
        for candidate in self.types_named_like(key) {
            let measured: Option<SizeAlign> = if self.is_value_type_definition(&candidate.value) {
                self.size_align_of_value_definition(
                    candidate.value.index,
                    TypeConstraint::ManagedValue {
                        ty: key.clone(),
                        evidence: evidence.clone(),
                    },
                    depth,
                )
            } else {
                Some((
                    ptr,
                    ptr,
                    TypeConstraint::ManagedReference {
                        ty: Some(key.clone()),
                        evidence: evidence.clone(),
                    },
                ))
            };
            let Some(size) = measured else {
                return None;
            };
            if let Some(earlier) = &agreed
                && (earlier.0 != size.0
                    || earlier.1 != size.1
                    || std::mem::discriminant(&earlier.2) != std::mem::discriminant(&size.2))
            {
                return None;
            }
            agreed = Some(size);
        }
        agreed
    }

    /// C# `SizeAlignOfShortGenericName`（GenericLayout.cs:1551–1595）：返回 false 表示没有
    /// 候选定义；返回 true 时 `out` 为一致量出的结果（不一致/量不出为 None）。
    fn size_align_of_short_generic_name(
        &self,
        key: &TypeKey,
        evidence: &EvidenceSet,
        depth: i32,
        allow_open: bool,
    ) -> Option<Option<SizeAlign>> {
        let ptr = self.pointer_size();
        let definition = key.definition();
        let spelled: Vec<ProvenFact<TypeDefinition>> = if definition.name.contains('`') {
                Vec::new()
            } else {
                let spelled_key = TypeKey::new(
                    definition.assembly.clone(),
                    definition.namespace.clone(),
                    format!("{}`{}", definition.name, key.arguments().len()),
                );
                self.types_named_like(&spelled_key)
            };
        // 嵌套在泛型外层里的类型自己的名字上没有元数（`Dictionary.Enumerator<…>`）：按连同外层的形参个数对。
        let candidates: Vec<ProvenFact<TypeDefinition>> = if !spelled.is_empty() {
                spelled
            } else {
                self.types_named_like(&definition)
                    .into_iter()
                    .filter(|candidate| {
                        self.generic_parameter_count_of(&candidate.value)
                            == key.arguments().len() as i32
                    })
                    .collect()
            };
        if candidates.is_empty() {
            return None;
        }
        let mut measured: Option<SizeAlign> = None;
        for candidate in candidates {
            let size: Option<SizeAlign> = if !self.is_value_type_definition(&candidate.value) {
                Some((
                    ptr,
                    ptr,
                    TypeConstraint::ManagedReference {
                        ty: Some(key.clone()),
                        evidence: evidence.clone(),
                    },
                ))
            } else {
                self.value_instance_layout(&candidate.value, key.arguments(), depth + 1, allow_open)
                    .map(|layout| {
                        (
                            layout.size,
                            layout.alignment,
                            TypeConstraint::ManagedValue {
                                ty: key.clone(),
                                evidence: evidence.clone(),
                            },
                        )
                    })
            };
            let Some(found) = size else {
                return Some(None);
            };
            if let Some(earlier) = &measured
                && (earlier.0 != found.0
                    || earlier.1 != found.1
                    || std::mem::discriminant(&earlier.2) != std::mem::discriminant(&found.2))
            {
                return Some(None);
            }
            measured = Some(found);
        }
        Some(measured)
    }

    /// C# `UniqueValueTypeDefinition`（944–969 行）的可用支：精确拼法（`TypeDefinitionFor`
    /// + `IsAmbiguousTypeName`）在 Rust 无对应，以 `match_unique_type`（唯一全名匹配）-init
    /// 承担；`DefinitionOfArity` 的元数再筛以名字元数核对承担。
    /// NOTE(port): 精确拼法缺口签名 `type_definition_for(key: &TypeKey) -> Option<i32>`、
    /// `is_ambiguous_type_name(key: &TypeKey) -> bool`（中心文件）。
    fn unique_value_type_definition(
        &self,
        definition_key: &TypeKey,
        arity: i32,
    ) -> Option<TypeDefinition> {
        if arity > 0 && !definition_key.name.contains('`') {
            let spelled = TypeKey::new(
                definition_key.assembly.clone(),
                definition_key.namespace.clone(),
                format!("{}`{}", definition_key.name, arity),
            );
            if let Some(found) = self.match_unique_type(&spelled)
                && found.value.name == *spelled.name
            {
                return self
                    .is_value_type_definition(&found.value)
                    .then_some(found.value);
            }
        }
        let mut definition: Option<TypeDefinition> = None;
        if let Some(index) = self.type_definition_for(definition_key)
            && !self.is_ambiguous_type_name(definition_key)
            && let Some(fact) = self.type_definition(index)
        {
            definition = Some(fact.value);
        }
        if definition.is_none() {
            definition = self
                .match_unique_type(definition_key)
                .map(|fact| fact.value);
        }
        if let Some(found) = definition.clone() {
            let found_arity = Self::generic_arity(&found.name);
            if found_arity > 0 && found_arity != arity {
                // `OfArity` 再筛：元数不符时按拼法重找一次。
                if arity > 0 {
                    let spelled = TypeKey::new(
                        found.assembly_name.clone(),
                        found.namespace.clone(),
                        format!(
                            "{}`{}",
                            found
                                .name
                                .trim_end_matches(|c: char| c.is_ascii_digit() || c == '`'),
                            arity
                        ),
                    );
                    definition = self.match_unique_type(&spelled).map(|fact| fact.value);
                }
            }
        }
        definition.filter(|found| self.is_value_type_definition(found))
    }

    /// C# `ValueInstanceLayout`（866–938 行）。
    /// `allowOpen` 门已接 `has_value_type_constraint_on_definition`（BodyInstance.cs
    /// 872 行同款）；`IsStaticField` 走中心实现（字段类型 TypeModel.Attributes
    /// & FIELD_ATTRIBUTE_STATIC；前端 `TypeModel::new` 暂把 attributes 置 0，
    /// 字段 attrs 落库后自动生效）。
    fn value_instance_layout(
        &self,
        definition: &TypeDefinition,
        arguments: &[TypeKey],
        depth: i32,
        allow_open: bool,
    ) -> Option<GenericValueLayoutInfo> {
        let allow_open = allow_open && !self.has_value_type_constraint_on_definition(definition);
        let pack = definition.packing_size as i64;
        let is_explicit = definition.is_explicit_layout;
        let header_bytes = self.object_header_bytes();
        let mut fields: Vec<GenericLayoutField> = Vec::new();
        let mut offset: i64 = 0;
        let mut max_end: i64 = 0;
        let mut alignment: i64 = 1;
        let mut index = definition.fields.start;
        let end = definition.fields.start + definition.fields.count;
        while index < end {
            let Some(field_fact) = self.field_definition(index) else {
                index += 1;
                continue;
            };
            let field = field_fact.value.clone();
            if self.is_static_field(&field) {
                index += 1;
                continue;
            }
            let Some(type_index) = field.type_index else {
                return None;
            };
            let Some((size, align, ty)) =
                self.size_align_of_type(type_index, arguments, depth, allow_open)
            else {
                return None;
            };
            let field_align = if pack > 0 { align.min(pack) } else { align };
            let field_offset = if is_explicit
                && let Some(raw_off) = field.offset
                && raw_off >= 0
            {
                let raw = raw_off as i64;
                if raw >= header_bytes {
                    raw - header_bytes
                } else {
                    raw
                }
            } else {
                Self::align_up(offset, field_align)
            };
            let field_end = field_offset + size.max(1);
            if !is_explicit {
                offset = field_end;
            }
            max_end = max_end.max(field_end);
            alignment = alignment.max(field_align);
            fields.push(GenericLayoutField {
                field,
                offset: field_offset,
                size,
                ty,
            });
            index += 1;
        }
        if fields.is_empty() {
            return Some(GenericValueLayoutInfo {
                definition: definition.clone(),
                fields: Arc::from(Vec::new()),
                size: 1,
                alignment: 1,
                actual_size: 1,
            });
        }
        let mut final_offset = if is_explicit { max_end } else { offset };
        if let Some(inline_len) = definition.inline_array_length
            && inline_len > 1
            && fields.len() == 1
        {
            let stride = Self::align_up(final_offset, alignment).max(1);
            final_offset = stride.checked_mul(inline_len as i64)?;
        }
        Some(GenericValueLayoutInfo {
            definition: definition.clone(),
            fields: Arc::from(fields),
            size: Self::align_up(final_offset, alignment).max(1),
            alignment,
            actual_size: final_offset,
        })
    }

    // ---- SizeAlign 家族 ----

    pub(crate) fn pointer_size(&self) -> i64 {
        self.runtime_layout()
            .map(|layout| layout.pointer_size)
            .filter(|size| *size > 0)
            .unwrap_or(8)
    }

    pub(crate) fn object_header_bytes(&self) -> i64 {
        self.runtime_layout()
            .and_then(|layout| layout.object_header_size)
            .filter(|size| *size > 0)
            .unwrap_or(16)
    }

    // C# `IsStaticField` 的唯一实现在中心 `fact_db_semantic_adapters.rs`
    // （字段类型 TypeModel.Attributes & FIELD_ATTRIBUTE_STATIC）；本文件的
    // `self.is_static_field(...)` 调用点直接解析到它。

    /// C# `SizeAlignOfType`（1061–1172 行；深度门置 `_layoutDepthOrCycleHit`，1069 行）。
    pub(crate) fn size_align_of_type(
        &self,
        type_index: i32,
        arguments: &[TypeKey],
        depth: i32,
        allow_open: bool,
    ) -> Option<SizeAlign> {
        if depth >= MAXIMUM_LAYOUT_DEPTH {
            self.note_layout_depth_or_cycle_hit();
            return None;
        }
        let fact = self.type_model(type_index).filter(|f| f.can_rewrite())?;
        let model = fact.value.clone();
        let evidence = fact.evidence.clone();
        let ptr = self.pointer_size();

        // ref 字段（ByRef 且非 BYREF kind 本体）：恒占一枚指针宽。
        if model.by_ref && model.kind != 0x10 {
            let target_type = if model.kind == 0x13
                && let Some(param) = model.generic_parameter_index
                && let Some(pos) = self
                    .facts()
                    .generic_parameter_positions()
                    .get(&param)
                    .copied()
                && pos >= 0
                && (pos as usize) < arguments.len()
            {
                let arg_key = arguments[pos as usize].clone();
                self.size_align_of_key(&arg_key, &evidence, depth + 1, allow_open)
                    .map(|(_, _, ty)| ty)
                    .unwrap_or_else(|| TypeConstraint::ManagedReference {
                        ty: Some(arg_key),
                        evidence: evidence.clone(),
                    })
            } else if model.kind == 0x15
                && let Some(nested) = self.instantiated_type_key_with_substitution(
                    &model,
                    arguments,
                    &evidence,
                    depth,
                    &[],
                )
            {
                let is_value = model.generic_definition_index.is_some_and(|gd| {
                    self.type_definition(gd)
                        .is_some_and(|def| self.is_value_type_definition(&def.value))
                });
                if is_value {
                    TypeConstraint::ManagedValue {
                        ty: nested,
                        evidence: evidence.clone(),
                    }
                } else {
                    TypeConstraint::ManagedReference {
                        ty: Some(nested),
                        evidence: evidence.clone(),
                    }
                }
            } else {
                self.resolve_type(type_index, &evidence, 0)
            };
            return Some((
                ptr,
                ptr,
                wrap_by_ref(target_type, model.attributes, &evidence),
            ));
        }

        match model.kind {
            0x02 | 0x04 | 0x05 => Some((1, 1, self.resolve_type(type_index, &evidence, 0))),
            0x03 | 0x06 | 0x07 => Some((2, 2, self.resolve_type(type_index, &evidence, 0))),
            0x08 | 0x09 | 0x0C => Some((4, 4, self.resolve_type(type_index, &evidence, 0))),
            0x0A | 0x0B | 0x0D | 0x18 | 0x19 => {
                Some((8, 8, self.resolve_type(type_index, &evidence, 0)))
            }
            0x16 => Some((ptr * 3, ptr, self.resolve_type(type_index, &evidence, 0))),
            0x14 | 0x1D => Some((
                ptr,
                ptr,
                self.substituted_array_type(&model, arguments, &evidence, depth)
                    .unwrap_or_else(|| self.resolve_type(type_index, &evidence, 0)),
            )),
            0x0F => Some((
                ptr,
                ptr,
                self.substituted_pointer_type(&model, arguments, &evidence, depth, &[])
                    .unwrap_or_else(|| self.resolve_type(type_index, &evidence, 0)),
            )),
            0x1F | 0x20 => model
                .element_type_index
                .and_then(|elem| self.size_align_of_type(elem, arguments, depth + 1, allow_open)),
            0x0E | 0x10 | 0x12 | 0x1B | 0x1C => {
                Some((ptr, ptr, self.resolve_type(type_index, &evidence, 0)))
            }
            0x11 => model.type_definition_index.and_then(|def_index| {
                self.size_align_of_value_definition(
                    def_index,
                    self.resolve_type(type_index, &evidence, 0),
                    depth,
                )
            }),
            0x13 => {
                let param = model.generic_parameter_index?;
                let position = *self.facts().generic_parameter_positions().get(&param)?;
                if position < 0 || (position as usize) >= arguments.len() {
                    return None;
                }
                let arg = arguments[position as usize].clone();
                self.size_align_of_key(&arg, &evidence, depth + 1, allow_open)
            }
            0x15 => {
                let nested = self.instantiated_type_key_with_substitution(
                    &model,
                    arguments,
                    &evidence,
                    depth,
                    &[],
                )?;
                let is_value = model.generic_definition_index.is_some_and(|gd| {
                    self.type_definition(gd)
                        .is_some_and(|def| self.is_value_type_definition(&def.value))
                });
                if is_value {
                    let layout = self.generic_value_layout(&nested, depth + 1, allow_open)?;
                    Some((
                        layout.size,
                        layout.alignment,
                        TypeConstraint::ManagedValue {
                            ty: nested,
                            evidence: evidence.clone(),
                        },
                    ))
                } else {
                    Some((
                        ptr,
                        ptr,
                        TypeConstraint::ManagedReference {
                            ty: Some(nested),
                            evidence,
                        },
                    ))
                }
            }
            _ => None,
        }
    }

    /// C# `SubstitutedArrayType`（1178–1199 行）。
    fn substituted_array_type(
        &self,
        model: &TypeModel,
        arguments: &[TypeKey],
        evidence: &EvidenceSet,
        depth: i32,
    ) -> Option<TypeConstraint> {
        let element_index = model.element_type_index?;
        let element = self.type_model(element_index)?;
        let key = match element.value.kind {
            0x13 => {
                let param = element.value.generic_parameter_index?;
                let position = *self.facts().generic_parameter_positions().get(&param)?;
                if position < 0 || (position as usize) >= arguments.len() {
                    return None;
                }
                arguments[position as usize].clone()
            }
            0x15 => self.instantiated_type_key_with_substitution(
                &element.value,
                arguments,
                evidence,
                depth + 1,
                &[],
            )?,
            _ => return None,
        };
        let rank = if model.kind == 0x1D {
            1
        } else {
            model.array_rank.max(2)
        };
        let mut named = key.clone();
        named.name = Arc::from(format!(
            "{}{}",
            key.name,
            ManagedArrayType::rank_suffix(rank)
        ));
        Some(TypeConstraint::ManagedReference {
            ty: Some(named),
            evidence: evidence.clone(),
        })
    }

    /// C# `SubstitutedPointerType`（1202–1241 行）。
    pub(crate) fn substituted_pointer_type(
        &self,
        model: &TypeModel,
        arguments: &[TypeKey],
        evidence: &EvidenceSet,
        depth: i32,
        method_arguments: &[TypeKey],
    ) -> Option<TypeConstraint> {
        let element_index = model.element_type_index?;
        let element_fact = self.type_model(element_index)?;
        let element = element_fact.value.clone();
        if matches!(element.kind, 0x1F | 0x20)
            && let Some(inner) = element.element_type_index
        {
            let inner_model = self.type_model(inner)?.value.clone();
            return self.substituted_pointer_type(
                &inner_model,
                arguments,
                evidence,
                depth + 1,
                method_arguments,
            );
        }
        let target: Option<TypeConstraint> = match element.kind {
            0x13 => {
                let param = element.generic_parameter_index?;
                let position = *self.facts().generic_parameter_positions().get(&param)?;
                if position < 0 || (position as usize) >= arguments.len() {
                    return None;
                }
                let arg = arguments[position as usize].clone();
                Some(
                    self.size_align_of_key(&arg, evidence, depth + 1, false)
                        .map(|(_, _, ty)| ty)
                        .unwrap_or(TypeConstraint::ManagedValue {
                            ty: arg,
                            evidence: evidence.clone(),
                        }),
                )
            }
            0x1E if !method_arguments.is_empty() => {
                let param = element.generic_parameter_index?;
                let position = *self.facts().generic_parameter_positions().get(&param)?;
                if position < 0 || (position as usize) >= method_arguments.len() {
                    return None;
                }
                let arg = method_arguments[position as usize].clone();
                Some(
                    self.size_align_of_key(&arg, evidence, depth + 1, false)
                        .map(|(_, _, ty)| ty)
                        .unwrap_or(TypeConstraint::ManagedValue {
                            ty: arg,
                            evidence: evidence.clone(),
                        }),
                )
            }
            0x15 => self
                .instantiated_type_key_with_substitution(
                    &element,
                    arguments,
                    evidence,
                    depth + 1,
                    method_arguments,
                )
                .map(|nested| TypeConstraint::ManagedValue {
                    ty: nested,
                    evidence: evidence.clone(),
                }),
            0x0F => self.substituted_pointer_type(
                &element,
                arguments,
                evidence,
                depth + 1,
                method_arguments,
            ),
            _ => None,
        };
        target.map(|inner| TypeConstraint::NativePointer {
            pointee: Some(Box::new(inner)),
            address_space: MemoryRegion::UnknownHeap,
            evidence: evidence.clone(),
        })
    }

    /// C# `InstantiatedTypeKeyWithSubstitution`（1243–1299 行）。
    pub(crate) fn instantiated_type_key_with_substitution(
        &self,
        model: &TypeModel,
        arguments: &[TypeKey],
        evidence: &EvidenceSet,
        depth: i32,
        method_arguments: &[TypeKey],
    ) -> Option<TypeKey> {
        let definition_index = model
            .generic_definition_index
            .or(model.type_definition_index)?;
        let definition = self.type_key_for(definition_index)?;
        if model.generic_argument_type_indices.is_empty() {
            return None;
        }
        let mut substituted: Vec<TypeKey> =
            Vec::with_capacity(model.generic_argument_type_indices.len());
        for argument_index in &model.generic_argument_type_indices {
            let argument = self.type_model(*argument_index)?;
            let kind = argument.value.kind;
            if kind == 0x13 || (kind == 0x1E && !method_arguments.is_empty()) {
                let scope = if kind == 0x13 {
                    arguments
                } else {
                    method_arguments
                };
                let param = argument.value.generic_parameter_index?;
                let position = *self.facts().generic_parameter_positions().get(&param)?;
                if position < 0 || (position as usize) >= scope.len() {
                    return None;
                }
                substituted.push(scope[position as usize].clone());
                continue;
            }
            if matches!(kind, 0x15 | 0x14 | 0x1D)
                && let Some(nested) = self.substituted_key(
                    *argument_index,
                    arguments,
                    evidence,
                    depth + 1,
                    method_arguments,
                )
            {
                substituted.push(nested);
                continue;
            }
            let resolved = self.resolve_type(*argument_index, evidence, (depth + 1) as usize);
            let key = ManagedArrayType::key_of(&resolved)?;
            substituted.push(key);
        }
        Some(TypeKey::with_generic_arguments(
            definition.assembly.clone(),
            definition.namespace.clone(),
            definition.name.clone(),
            substituted,
        ))
    }

    /// C# `SubstitutedKey`（1305–1344 行）。
    pub(crate) fn substituted_key(
        &self,
        type_index: i32,
        arguments: &[TypeKey],
        evidence: &EvidenceSet,
        depth: i32,
        method_arguments: &[TypeKey],
    ) -> Option<TypeKey> {
        if depth > 8 {
            return None;
        }
        let model = self.type_model(type_index)?.value.clone();
        match model.kind {
            0x13 | 0x1E => {
                let scope = if model.kind == 0x13 {
                    arguments
                } else {
                    method_arguments
                };
                if scope.is_empty() {
                    return None;
                }
                let param = model.generic_parameter_index?;
                let position = *self.facts().generic_parameter_positions().get(&param)?;
                if position < 0 || (position as usize) >= scope.len() {
                    return None;
                }
                Some(scope[position as usize].clone())
            }
            0x15 => self.instantiated_type_key_with_substitution(
                &model,
                arguments,
                evidence,
                depth,
                method_arguments,
            ),
            0x14 | 0x1D => {
                let element = model.element_type_index?;
                let closed = self.substituted_key(
                    element,
                    arguments,
                    evidence,
                    depth + 1,
                    method_arguments,
                )?;
                let rank = if model.kind == 0x1D {
                    1
                } else {
                    model.array_rank.max(2)
                };
                let mut named = closed.clone();
                named.name = Arc::from(format!(
                    "{}{}",
                    closed.name,
                    ManagedArrayType::rank_suffix(rank)
                ));
                Some(named)
            }
            _ => {
                let resolved = self.resolve_type(type_index, evidence, (depth + 1) as usize);
                ManagedArrayType::key_of(&resolved)
            }
        }
    }

    /// C# `ContainsTypeParameter`（1347–1352 行）+ `IsBareTypeParameter` 的键级近似。
    pub(crate) fn contains_type_parameter(key: &TypeKey, depth: i32) -> bool {
        if Self::is_bare_type_parameter(key) {
            return true;
        }
        if depth >= 8 {
            return false;
        }
        let rank = ManagedArrayType::rank_of_name(&key.name);
        if rank >= 1 {
            let suffix = ManagedArrayType::rank_suffix(rank);
            let stripped = key.name.strip_suffix(&suffix).unwrap_or(&key.name);
            let elem = TypeKey::with_generic_arguments(
                key.assembly.clone(),
                key.namespace.clone(),
                stripped.to_string(),
                key.generic_arguments.clone(),
            );
            if Self::contains_type_parameter(&elem, depth + 1) {
                return true;
            }
        }
        key.arguments()
            .iter()
            .any(|arg| Self::contains_type_parameter(arg, depth + 1))
    }

    /// `IsReferenceLayoutTypeParameter` 的键级近似（1402 行门）：裸形参且名字不对应
    /// 已知定义。NOTE(port): C# 还查作用域与 struct 约束，见 `size_align_of_key` 注。
    fn is_reference_layout_type_parameter(&self, key: &TypeKey) -> bool {
        Self::is_bare_type_parameter(key) && self.match_unique_type(key).is_none()
    }

    /// C# `SizeAlignOfKey`（1355–1482 行）的可用支。
    /// NOTE(port): 打印形两支（`SizeAlignOfShortName`/`SizeAlignOfShortGenericName`）
    /// 与 `TypeDefinitionFor`/`IsAmbiguousTypeName` 缺口见文件头；对应位置回退 `None`
    /// （短名认不出 → 整份放弃），构造键走 `generic_value_layout` 直算。
    pub(crate) fn size_align_of_key(
        &self,
        key: &TypeKey,
        evidence: &EvidenceSet,
        depth: i32,
        allow_open: bool,
    ) -> Option<SizeAlign> {
        if depth >= MAXIMUM_LAYOUT_DEPTH {
            self.note_layout_depth_or_cycle_hit();
            return None;
        }
        let ptr = self.pointer_size();
        if ManagedArrayType::rank_of_name(&key.name) > 0 {
            return Some((
                ptr,
                ptr,
                TypeConstraint::ManagedReference {
                    ty: Some(key.clone()),
                    evidence: evidence.clone(),
                },
            ));
        }
        if !key.is_constructed() {
            match key.name.as_ref() {
                "ByteEnum" => {
                    return Some((1, 1, Self::int_ty(8, Signedness::Unsigned, evidence, false)));
                }
                "SByteEnum" => {
                    return Some((1, 1, Self::int_ty(8, Signedness::Signed, evidence, false)));
                }
                "Int16Enum" => {
                    return Some((2, 2, Self::int_ty(16, Signedness::Signed, evidence, false)));
                }
                "UInt16Enum" => {
                    return Some((
                        2,
                        2,
                        Self::int_ty(16, Signedness::Unsigned, evidence, false),
                    ));
                }
                "Int32Enum" => {
                    return Some((4, 4, Self::int_ty(32, Signedness::Signed, evidence, false)));
                }
                "UInt32Enum" => {
                    return Some((
                        4,
                        4,
                        Self::int_ty(32, Signedness::Unsigned, evidence, false),
                    ));
                }
                "Int64Enum" => {
                    return Some((8, 8, Self::int_ty(64, Signedness::Signed, evidence, false)));
                }
                "UInt64Enum" => {
                    return Some((
                        8,
                        8,
                        Self::int_ty(64, Signedness::Unsigned, evidence, false),
                    ));
                }
                _ => {}
            }
        }
        if allow_open && self.is_reference_layout_type_parameter(key) {
            return Some((
                ptr,
                ptr,
                TypeConstraint::ManagedReference {
                    ty: Some(key.clone()),
                    evidence: evidence.clone(),
                },
            ));
        }
        if key.namespace.as_ref() == "System" && !key.is_constructed() {
            let prim: Option<SizeAlign> = match key.name.as_ref() {
                "Boolean" => Some((1, 1, Self::int_ty(1, Signedness::Unsigned, evidence, false))),
                "Byte" => Some((1, 1, Self::int_ty(8, Signedness::Unsigned, evidence, false))),
                "SByte" => Some((1, 1, Self::int_ty(8, Signedness::Signed, evidence, false))),
                "Char" => Some((2, 2, Self::int_ty(16, Signedness::Unsigned, evidence, true))),
                "Int16" => Some((2, 2, Self::int_ty(16, Signedness::Signed, evidence, false))),
                "UInt16" => Some((
                    2,
                    2,
                    Self::int_ty(16, Signedness::Unsigned, evidence, false),
                )),
                "Int32" => Some((4, 4, Self::int_ty(32, Signedness::Signed, evidence, false))),
                "UInt32" => Some((
                    4,
                    4,
                    Self::int_ty(32, Signedness::Unsigned, evidence, false),
                )),
                "Int64" => Some((8, 8, Self::int_ty(64, Signedness::Signed, evidence, false))),
                "UInt64" => Some((
                    8,
                    8,
                    Self::int_ty(64, Signedness::Unsigned, evidence, false),
                )),
                "Single" => Some((
                    4,
                    4,
                    TypeConstraint::Float {
                        width: 32,
                        evidence: evidence.clone(),
                    },
                )),
                "Double" => Some((
                    8,
                    8,
                    TypeConstraint::Float {
                        width: 64,
                        evidence: evidence.clone(),
                    },
                )),
                "IntPtr" => Some((8, 8, Self::int_ty(64, Signedness::Signed, evidence, false))),
                "UIntPtr" => Some((
                    8,
                    8,
                    Self::int_ty(64, Signedness::Unsigned, evidence, false),
                )),
                "String" | "Object" => Some((
                    ptr,
                    ptr,
                    TypeConstraint::ManagedReference {
                        ty: Some(key.clone()),
                        evidence: evidence.clone(),
                    },
                )),
                _ => None,
            };
            if prim.is_some() {
                return prim;
            }
        }
        if key.is_constructed() {
            let definition_key = key.definition();
            // script.json 打印形拆出来的实参（`List.Enumerator<KeyValuePair<object, object>>` 里的 KeyValuePair）没有命名空间、
            // 也没有反引号 arity：精确拼法找不到时按 arity 拼写 / 唯一匹配再找一次值类型定义。
            let value_definition = self
                .type_definition_for(key)
                .filter(|_| !self.is_ambiguous_type_name(&definition_key))
                .and_then(|index| self.type_definition(index))
                .is_some_and(|fact| self.is_value_type_definition(&fact.value))
                || self
                    .unique_value_type_definition(&definition_key, key.arguments().len() as i32)
                    .is_some();
            if value_definition
                && let Some(layout) = self.generic_value_layout(key, depth + 1, allow_open)
            {
                return Some((
                    layout.size,
                    layout.alignment,
                    TypeConstraint::ManagedValue {
                        ty: key.clone(),
                        evidence: evidence.clone(),
                    },
                ));
            }
            // 唯一匹配没给出布局（找不到定义，或找到的是同名的非泛型类型）：看叫这个名字、带这个元数的全部定义。
            if let Some(named) = self.size_align_of_short_generic_name(key, evidence, depth, allow_open)
            {
                return named;
            }
            return if value_definition {
                None
            } else {
                Some((
                    ptr,
                    ptr,
                    TypeConstraint::ManagedReference {
                        ty: Some(key.clone()),
                        evidence: evidence.clone(),
                    },
                ))
            };
        }
        let definition = self
            .type_definition_for(key)
            .filter(|_| !self.is_ambiguous_type_name(key))
            .and_then(|index| self.type_definition(index))
            .map(|fact| fact.value);
        let Some(definition) = definition else {
            return self.size_align_of_short_name(key, evidence, depth);
        };
        if !self.is_value_type_definition(&definition) {
            return Some((
                ptr,
                ptr,
                TypeConstraint::ManagedReference {
                    ty: Some(key.clone()),
                    evidence: evidence.clone(),
                },
            ));
        }
        self.size_align_of_value_definition(
            definition.index,
            TypeConstraint::ManagedValue {
                ty: key.clone(),
                evidence: evidence.clone(),
            },
            depth,
        )
    }

    fn int_ty(
        width: i32,
        signedness: Signedness,
        evidence: &EvidenceSet,
        is_character: bool,
    ) -> TypeConstraint {
        TypeConstraint::Integer {
            width,
            signedness,
            evidence: evidence.clone(),
            is_character,
            is_zero_literal: false,
        }
    }

    /// C# `SizeAlignOfValueDefinition`（1597–1669 行）+ `IsEnumDefinition`（1671–1675 行）。
    fn size_align_of_value_definition(
        &self,
        definition_index: i32,
        ty: TypeConstraint,
        depth: i32,
    ) -> Option<SizeAlign> {
        if depth >= MAXIMUM_LAYOUT_DEPTH {
            self.note_layout_depth_or_cycle_hit();
            return None;
        }
        let definition = self.type_definition(definition_index)?.value;
        if let TypeConstraint::Enum { underlying, .. } = &ty {
            let width = match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } => (*width / 8).max(1) as i64,
                _ => 1,
            };
            return Some((width, width, ty));
        }
        if self.is_enum_definition(&definition) {
            let mut index = definition.fields.start;
            let end = definition.fields.start + definition.fields.count;
            while index < end {
                if let Some(field_fact) = self.field_definition(index) {
                    let field = &field_fact.value;
                    if !self.is_static_field(field)
                        && let Some(value_type) = field.type_index
                        && let Some((size, align, _)) =
                            self.size_align_of_type(value_type, &[], depth + 1, false)
                    {
                        return Some((size, align, ty));
                    }
                }
                index += 1;
            }
            return None;
        }
        let key = self.type_key_for(definition.index)?;
        let unboxed = self.unboxed_instance_size_of(&key)?;
        if unboxed <= 0 {
            return None;
        }
        let pack = definition.packing_size as i64;
        let mut alignment: i64 = 1;
        let mut any = false;
        let mut index = definition.fields.start;
        let end = definition.fields.start + definition.fields.count;
        while index < end {
            let Some(field_fact) = self.field_definition(index) else {
                index += 1;
                continue;
            };
            let field = &field_fact.value;
            if self.is_static_field(field) {
                index += 1;
                continue;
            }
            let Some(field_type_index) = field.type_index else {
                return None;
            };
            let Some((_, field_align, _)) =
                self.size_align_of_type(field_type_index, &[], depth + 1, false)
            else {
                return None;
            };
            let capped = if pack > 0 {
                field_align.min(pack)
            } else {
                field_align
            };
            alignment = alignment.max(capped);
            any = true;
            index += 1;
        }
        if !any {
            let cap = if pack > 0 { pack } else { 8 };
            return Some(((unboxed as i64), (unboxed as i64).min(cap), ty));
        }
        Some((unboxed as i64, alignment, ty))
    }

    fn is_enum_definition(&self, definition: &TypeDefinition) -> bool {
        definition.parent_type_index.is_some_and(|parent| {
            self.type_definition(parent)
                .is_some_and(|fact| fact.value.namespace == "System" && fact.value.name == "Enum")
        })
    }

    // ---- GenericClassLayout family (C# 128-813, in C# order) ----

    /// C# `HasValueTypeConstraintOnDefinition` (BodyInstance.cs 241-267): walk the
    /// declaring-type chain (depth < 8); if any own type-level generic constraint
    /// resolves to a bare `System.ValueType`/`System.Enum` reference, true.
    pub(crate) fn has_value_type_constraint_on_definition(&self, definition: &TypeDefinition) -> bool {
        let mut level = Some(definition.clone());
        let mut depth = 0;
        while let Some(current) = level {
            if depth >= 8 {
                break;
            }
            if let Some(own_constraints) = self.facts().generic_constraints(false, current.index) {
                for constraints in own_constraints.values() {
                    for &type_index in constraints {
                        if let TypeConstraint::ManagedReference { ty: Some(key), .. } =
                            self.resolve_type(type_index, &EvidenceSet::empty(), 0)
                            && key.namespace.as_ref() == "System"
                            && matches!(key.name.as_ref(), "ValueType" | "Enum")
                            && key.arguments().is_empty()
                        {
                            return true;
                        }
                    }
                }
            }
            level = current
                .declaring_type_index
                .and_then(|outer| self.facts().types().get(&outer))
                .map(|fact| fact.value.clone());
            depth += 1;
        }
        false
    }

    /// C# `GenericClassLayout` (128–150): depth==0 `BodyInstanceOf` branch, then the
    /// core on the original key, then the `Canonical` fallback through
    /// `instance_view_layout(value: false)` (149 行；位移/体积按认回来的键，字段类型仍按原键）。
    pub fn generic_class_layout(
        &self,
        constructed: &TypeKey,
        depth: i32,
        allow_open: bool,
    ) -> Option<GenericValueLayoutInfo> {
        let found = self.generic_class_layout_impl(constructed, depth, allow_open);
        found
    }

    fn generic_class_layout_impl(
        &self,
        constructed: &TypeKey,
        depth: i32,
        allow_open: bool,
    ) -> Option<GenericValueLayoutInfo> {
        if depth >= MAXIMUM_LAYOUT_DEPTH {
            self.note_layout_depth_or_cycle_hit();
            return None;
        }
        let mut constructed = constructed.clone();
        if !constructed.is_constructed() {
            match super::printed_generic_type_keys::PrintedGenericTypeKeys::try_parse(&constructed)
            {
                Some(parsed) => constructed = parsed,
                None => return None,
            }
        }
        if depth == 0
            && let Some(closed) = self.body_instance_of(&constructed)
        {
            return self.instance_view_layout(&constructed, &closed, false);
        }
        self.generic_class_layout_core(&constructed, depth, allow_open)
            .or_else(|| {
                let canonical = self.canonical_printed(&constructed, false);
                if canonical != constructed {
                    self.instance_view_layout(&constructed, &canonical, false)
                } else {
                    None
                }
            })
    }

    /// C# `GenericClassLayoutCore` (152–191)：与 `generic_value_layout_core` 同形——
    /// allowOpen 含裸形参直算不缓存；否则查中心 `generic_class_layouts` 缓存、
    /// active 防环，incomplete 时不缓存 null。
    fn generic_class_layout_core(
        &self,
        constructed: &TypeKey,
        depth: i32,
        allow_open: bool,
    ) -> Option<GenericValueLayoutInfo> {
        if allow_open && Self::contains_type_parameter(constructed, 0) {
            return self.compute_generic_class_layout(constructed, depth, true);
        }
        let cache = self.generic_class_layouts_cache();
        if let Some(cached) = cache
            .lock()
            .expect("generic_class_layouts poisoned")
            .get(constructed)
        {
            return cached.clone().map(|layout| (*layout).clone());
        }
        let inserted = ACTIVE_GENERIC_CLASS_LAYOUTS
            .with(|active| active.borrow_mut().insert(constructed.clone()));
        if !inserted {
            self.note_layout_depth_or_cycle_hit();
            return None;
        }
        let saved_hit = self.take_layout_depth_or_cycle_hit();
        let computed = self.compute_generic_class_layout(constructed, depth, false);
        let incomplete = self.layout_depth_or_cycle_hit();
        self.restore_layout_depth_or_cycle_hit(saved_hit);
        ACTIVE_GENERIC_CLASS_LAYOUTS.with(|active| {
            active.borrow_mut().shift_remove(constructed);
        });
        if computed.is_some() || !incomplete {
            cache
                .lock()
                .expect("generic_class_layouts poisoned")
                .insert(constructed.clone(), computed.clone().map(Arc::new));
        }
        computed
    }

    /// C# `ComputeGenericClassLayout` (193-207).
    fn compute_generic_class_layout(
        &self,
        constructed: &TypeKey,
        depth: i32,
        allow_open: bool,
    ) -> Option<GenericValueLayoutInfo> {
        let definition_key = constructed.definition();
        let arity = constructed.arguments().len() as i32;
        let definition = self.unique_class_definition(&definition_key, arity)?;
        let name_arity = Self::generic_arity(&definition.name);
        if name_arity > 0
            && name_arity != arity
            && self.generic_parameter_count_of(&definition) != arity
        {
            return None;
        }
        match self.class_instance_layout(&definition, constructed.arguments(), depth, 0, allow_open)
        {
            Some(layout) if !layout.fields.is_empty() => Some(layout),
            _ => None,
        }
    }

    /// C# `UniqueClassDefinition` (815-839) + `OfArity` (842-845); mirror of
    /// `unique_value_type_definition` with the value-type filter inverted.
    /// NOTE(port): exact spelling (`TypeDefinitionFor` + `IsAmbiguousTypeName`) has no
    /// center counterpart; `match_unique_type` stands in, as in the value branch.
    /// Missing signatures: `type_definition_for(key: &TypeKey) -> Option<i32>`,
    /// `is_ambiguous_type_name(key: &TypeKey) -> bool`.
    fn unique_class_definition(
        &self,
        definition_key: &TypeKey,
        arity: i32,
    ) -> Option<TypeDefinition> {
        if arity > 0 && !definition_key.name.contains('`') {
            let spelled = TypeKey::new(
                definition_key.assembly.clone(),
                definition_key.namespace.clone(),
                format!("{}`{}", definition_key.name, arity),
            );
            if let Some(found) = self.match_unique_type(&spelled)
                && found.value.name == *spelled.name
            {
                return (!self.is_value_type_definition(&found.value)).then_some(found.value);
            }
        }
        let mut definition: Option<TypeDefinition> = None;
        if let Some(index) = self.type_definition_for(definition_key)
            && !self.is_ambiguous_type_name(definition_key)
            && let Some(fact) = self.type_definition(index)
        {
            definition = Some(fact.value);
        }
        if definition.is_none() {
            definition = self
                .match_unique_type(definition_key)
                .map(|fact| fact.value);
        }
        if let Some(found) = definition.clone() {
            let found_arity = Self::generic_arity(&found.name);
            if found_arity > 0 && found_arity != arity && arity > 0 {
                let spelled = TypeKey::new(
                    found.assembly_name.clone(),
                    found.namespace.clone(),
                    format!(
                        "{}`{}",
                        found
                            .name
                            .trim_end_matches(|c: char| c.is_ascii_digit() || c == '`'),
                        arity
                    ),
                );
                definition = self.match_unique_type(&spelled).map(|fact| fact.value);
            }
        }
        definition.filter(|found| !self.is_value_type_definition(found))
    }

    /// C# `GenericStaticLayout` (216-229).
    pub fn generic_static_layout(
        &self,
        definition: &TypeDefinition,
        owner: &TypeKey,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<GenericValueLayoutInfo> {
        let arity = self.generic_parameter_count_of(definition);
        if arity <= 0 {
            return None;
        }
        let arguments =
            self.closed_arguments_for_static(definition, arity, owner, context_declaring_type)?;
        self.static_instance_layout(definition, &arguments, 0)
    }

    /// C# `ClosedArgumentsForStatic` (231-299) minus the `_bodyInstance.Class` direct
    /// branch (278-283).
    /// NOTE(port): `_bodyInstance` raw class arguments are unreachable from here;
    /// missing signature `current_body_instance_arguments() -> Option<Arc<[TypeKey]>>`
    /// (`current_body_instance` in the body-instance file is a private fn).
    fn closed_arguments_for_static(
        &self,
        definition: &TypeDefinition,
        arity: i32,
        owner: &TypeKey,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<Arc<[TypeKey]>> {
        if let Some(from_owner) = self.try_extract_closed_for_static(owner, arity) {
            return Some(from_owner);
        }
        let def_key = self.layout_declaring_type_key(definition);
        if let Some(ctx) = context_declaring_type {
            let parsed_ctx = if ctx.is_constructed() {
                ctx.clone()
            } else {
                super::printed_generic_type_keys::PrintedGenericTypeKeys::try_parse(ctx)
                    .unwrap_or_else(|| ctx.clone())
            };
            if parsed_ctx.is_constructed() && TypeKey::same_definition(&def_key, &parsed_ctx) {
                return self.try_extract_closed_for_static(&parsed_ctx, arity);
            }
        }
        None
    }

    /// `TryExtractClosed` local fn of C# `ClosedArgumentsForStatic` (237-269).
    fn try_extract_closed_for_static(
        &self,
        candidate: &TypeKey,
        arity: i32,
    ) -> Option<Arc<[TypeKey]>> {
        let mut normalized = if candidate.is_constructed() {
            candidate.clone()
        } else {
            super::printed_generic_type_keys::PrintedGenericTypeKeys::try_parse(candidate)
                .unwrap_or_else(|| candidate.clone())
        };
        if !normalized.is_constructed() {
            return None;
        }
        if let Some(closed_body) = self.body_instance_of(&normalized) {
            normalized = closed_body;
        }
        let is_closed = |key: &TypeKey| {
            key.arguments().len() as i32 == arity
                && !key.arguments().iter().any(|arg| {
                    Self::contains_type_parameter(arg, 0)
                        || FullySharedGenericAbi::is_fully_shared_generic_type(arg)
                })
        };
        let scoped = self.canonical_printed(&normalized, true);
        if is_closed(&scoped) {
            return Some(Arc::from(scoped.arguments().to_vec()));
        }
        let canonical = self.canonical_printed(&scoped, false);
        if is_closed(&canonical) {
            return Some(Arc::from(canonical.arguments().to_vec()));
        }
        None
    }

    /// C# `StaticInstanceLayout` (301–384)：查/占位/写中心 `generic_static_layouts`
    /// 缓存（键 `(definition.Index, TypeKey("", "", "", arguments))`，317–325、374–381 行；
    /// incomplete 的 null 撤下不缓存）。
    /// NOTE(port): the ThreadStatic exclusions cannot run — missing signatures
    /// `Il2CppFieldOffsets::is_thread_local_static(offset: i32) -> bool` and
    /// `CustomAttributes::is_thread_static(definition_index: i32, token: u32) -> bool`
    /// (no frontend tables; center `custom_attributes` slot is now typed but
    /// no host has wired a catalog in yet), and
    /// `occupies_static_storage_layout` rests on the missing `FieldDefinition::attrs`
    /// (see `is_static_field`), so under the current reading this always yields no
    /// fields and returns `None` instead of fabricating a static layout.
    fn static_instance_layout(
        &self,
        definition: &TypeDefinition,
        arguments: &[TypeKey],
        depth: i32,
    ) -> Option<GenericValueLayoutInfo> {
        if depth >= MAXIMUM_LAYOUT_DEPTH {
            self.note_layout_depth_or_cycle_hit();
            return None;
        }
        if arguments.is_empty() {
            return None;
        }
        let cache = self.generic_static_layouts_cache();
        let cache_key = (
            definition.index,
            TypeKey::with_generic_arguments("", "", "", arguments.to_vec()),
        );
        if let Some(cached) = cache
            .lock()
            .expect("generic_static_layouts poisoned")
            .get(&cache_key)
        {
            return cached.clone().map(|layout| (*layout).clone());
        }
        let saved_hit = self.take_layout_depth_or_cycle_hit();
        if !ACTIVE_STATIC_LAYOUTS.with(|active| active.borrow_mut().insert(cache_key.clone())) {
            self.note_layout_depth_or_cycle_hit();
            self.restore_layout_depth_or_cycle_hit(saved_hit);
            return None;
        }
        let mut fields: Vec<GenericLayoutField> = Vec::new();
        let mut offset: i64 = 0;
        let mut alignment: i64 = 1;
        let mut valid = true;
        let mut index = definition.fields.start;
        let end = definition.fields.start + definition.fields.count;
        while index < end {
            let Some(field_fact) = self.field_definition(index) else {
                index += 1;
                continue;
            };
            let field = field_fact.value.clone();
            if !self.occupies_static_storage_layout(&field) {
                index += 1;
                continue;
            }
            let Some(type_index) = field.type_index else {
                valid = false;
                break;
            };
            let Some((size, align, ty)) =
                self.size_align_of_type(type_index, arguments, depth, false)
            else {
                valid = false;
                break;
            };
            offset = Self::align_up(offset, align);
            fields.push(GenericLayoutField {
                field,
                offset,
                size,
                ty,
            });
            offset += size.max(1);
            alignment = alignment.max(align);
            index += 1;
        }
        let incomplete = self.layout_depth_or_cycle_hit();
        self.restore_layout_depth_or_cycle_hit(saved_hit);
        let computed = if valid && !fields.is_empty() {
            Some(GenericValueLayoutInfo {
                definition: definition.clone(),
                fields: Arc::from(fields),
                size: Self::align_up(offset, alignment),
                alignment,
                actual_size: offset,
            })
        } else {
            None
        };
        ACTIVE_STATIC_LAYOUTS.with(|active| {
            active.borrow_mut().shift_remove(&cache_key);
        });
        if computed.is_none() && incomplete {
            cache
                .lock()
                .expect("generic_static_layouts poisoned")
                .shift_remove(&cache_key);
        } else {
            cache
                .lock()
                .expect("generic_static_layouts poisoned")
                .insert(cache_key, computed.clone().map(Arc::new));
        }
        computed
    }

    /// C# `OccupiesStaticStorage` (center 6759-6760): static and not a literal.
    /// NOTE(port): the static half rests on missing `FieldDefinition::attrs`
    /// (`Option<i32>`), see `is_static_field`.
    fn occupies_static_storage_layout(&self, field: &FieldDefinition) -> bool {
        self.is_static_field(field) && !self.is_literal_field_layout(field)
    }

    /// C# `IsLiteralField` (center 6768-6771): field type model carries
    /// `FIELD_ATTRIBUTE_LITERAL`.
    fn is_literal_field_layout(&self, field: &FieldDefinition) -> bool {
        field.type_index.is_some_and(|type_index| {
            self.type_model(type_index)
                .is_some_and(|model| model.value.attributes & FIELD_ATTRIBUTE_LITERAL != 0)
        })
    }

    /// C# `ParentInstance` (417-441). Returns `(definition, arguments, known)`:
    /// `known == false` = has a parent but arguments do not close;
    /// `definition == None && known` = no parent (System.Object, interfaces).
    fn parent_instance(
        &self,
        definition: &TypeDefinition,
        arguments: &[TypeKey],
    ) -> (Option<TypeDefinition>, Arc<[TypeKey]>, bool) {
        let empty: Arc<[TypeKey]> = Arc::from(Vec::<TypeKey>::new());
        if let Some(spec) = definition.parent_type_spec_index
            && let Some(model) = self.type_model(spec)
            && model.value.kind == 0x15
        {
            let generic_index = model
                .value
                .generic_definition_index
                .or(model.value.type_definition_index);
            let closed = generic_index
                .filter(|index| self.type_definition(*index).is_some())
                .filter(|_| !model.value.generic_argument_type_indices.is_empty())
                .and_then(|_| {
                    self.close_argument_indices_layout(
                        &model.value.generic_argument_type_indices,
                        arguments,
                    )
                });
            return match (
                generic_index.and_then(|index| self.type_definition(index)),
                closed,
            ) {
                (Some(generic), Some(closed)) => (Some(generic.value), Arc::from(closed), true),
                _ => (None, empty, false),
            };
        }
        let Some(parent_index) = self.next_parent_type_index_layout(definition) else {
            return (None, empty, true);
        };
        match self.type_definition(parent_index) {
            Some(parent) => {
                let known = self.generic_parameter_count_of(&parent.value) == 0;
                (Some(parent.value), empty, known)
            }
            None => (None, empty, false),
        }
    }

    /// C# `ClassInstanceExtent` (447-475).
    fn class_instance_extent(
        &self,
        definition: &TypeDefinition,
        arguments: &[TypeKey],
        depth: i32,
        chain: i32,
        allow_open: bool,
    ) -> Option<(i64, i64)> {
        if chain >= 32 {
            self.note_layout_depth_or_cycle_hit();
            return None;
        }
        if self.is_value_type_definition(definition) {
            return None;
        }
        if self.generic_parameter_count_of(definition) > 0 {
            let layout =
                self.class_instance_layout(definition, arguments, depth, chain, allow_open)?;
            return Some((layout.size, layout.actual_size));
        }
        let size = self.instance_size_of_layout(definition)?;
        Some((
            size,
            self.actual_instance_size(definition, chain).unwrap_or(size),
        ))
    }

    /// C# `ClassInstanceLayout` (483–538)：查中心 `class_instance_layouts` 缓存
    /// （键 `(definition.Index, TypeKey("", "", "", arguments))`，506–509 行）；
    /// placeholder-null 预填作重入守卫（512–515 行），incomplete 的 null 撤下不缓存。
    fn class_instance_layout(
        &self,
        definition: &TypeDefinition,
        arguments: &[TypeKey],
        depth: i32,
        chain: i32,
        allow_open: bool,
    ) -> Option<GenericValueLayoutInfo> {
        if depth >= MAXIMUM_LAYOUT_DEPTH || chain >= 32 {
            self.note_layout_depth_or_cycle_hit();
            return None;
        }
        if arguments.is_empty() {
            return None;
        }
        if allow_open
            && arguments
                .iter()
                .any(|argument| Self::contains_type_parameter(argument, 0))
        {
            return self.compute_class_instance_layout(definition, arguments, depth, chain, true);
        }
        let cache = self.class_instance_layouts_cache();
        let cache_key = (
            definition.index,
            TypeKey::with_generic_arguments("", "", "", arguments.to_vec()),
        );
        if let Some(cached) = cache
            .lock()
            .expect("class_instance_layouts poisoned")
            .get(&cache_key)
        {
            return cached.clone().map(|layout| (*layout).clone());
        }
        let saved_hit = self.take_layout_depth_or_cycle_hit();
        if !ACTIVE_CLASS_INSTANCE_LAYOUTS.with(|active| active.borrow_mut().insert(cache_key.clone()))
        {
            self.note_layout_depth_or_cycle_hit();
            self.restore_layout_depth_or_cycle_hit(saved_hit);
            return None;
        }
        let computed =
            self.compute_class_instance_layout(definition, arguments, depth, chain, false);
        let incomplete = self.layout_depth_or_cycle_hit();
        self.restore_layout_depth_or_cycle_hit(saved_hit);
        ACTIVE_CLASS_INSTANCE_LAYOUTS.with(|active| {
            active.borrow_mut().shift_remove(&cache_key);
        });
        if computed.is_none() && incomplete {
            cache
                .lock()
                .expect("class_instance_layouts poisoned")
                .shift_remove(&cache_key);
        } else {
            cache
                .lock()
                .expect("class_instance_layouts poisoned")
                .insert(cache_key, computed.clone().map(Arc::new));
        }
        computed
    }

    /// C# `ComputeClassInstanceLayout` (540-602). The `IL2CPP_TRACE_GLAYOUT`
    /// diagnostic print (591-594) is not ported (diagnostics only).
    fn compute_class_instance_layout(
        &self,
        definition: &TypeDefinition,
        arguments: &[TypeKey],
        depth: i32,
        chain: i32,
        allow_open: bool,
    ) -> Option<GenericValueLayoutInfo> {
        let allow_open = allow_open && !self.has_value_type_constraint_on_definition(definition);
        let mut parent_size = self.object_header_bytes();
        let mut parent_actual = parent_size;
        let (parent_definition, parent_arguments, known) =
            self.parent_instance(definition, arguments);
        if !known {
            return None;
        }
        if let Some(parent_definition) = parent_definition {
            let (size, actual) = self.class_instance_extent(
                &parent_definition,
                &parent_arguments,
                depth,
                chain + 1,
                allow_open,
            )?;
            parent_size = size;
            parent_actual = actual;
        }
        let mut fields: Vec<GenericLayoutField> = Vec::new();
        let mut offset = parent_actual;
        let mut alignment = self.pointer_size();
        let mut index = definition.fields.start;
        let end = definition.fields.start + definition.fields.count;
        while index < end {
            let Some(field_fact) = self.field_definition(index) else {
                index += 1;
                continue;
            };
            let field = field_fact.value.clone();
            if self.is_static_field(&field) {
                index += 1;
                continue;
            }
            let Some(type_index) = field.type_index else {
                return None;
            };
            let Some((size, align, ty)) =
                self.size_align_of_type(type_index, arguments, depth, allow_open)
            else {
                return None;
            };
            offset = Self::align_up(offset, align);
            fields.push(GenericLayoutField {
                field,
                offset,
                size,
                ty,
            });
            offset += size.max(1);
            alignment = alignment.max(align);
            index += 1;
        }
        Some(GenericValueLayoutInfo {
            definition: definition.clone(),
            fields: Arc::from(fields),
            size: parent_size.max(Self::align_up(offset, alignment)),
            alignment,
            actual_size: offset,
        })
    }

    /// C# `ActualInstanceSize` (609-620) over the real-typed center cache slot
    /// `actual_instance_sizes` (placeholder `None` pre-fill guards re-entry, as in C#).
    fn actual_instance_size(&self, definition: &TypeDefinition, chain: i32) -> Option<i64> {
        let cache = self.actual_instance_sizes_cache();
        {
            let guard = cache.lock().expect("actual_instance_sizes poisoned");
            if let Some(cached) = guard.get(&definition.index) {
                return *cached;
            }
        }
        if !ACTIVE_ACTUAL_INSTANCE_SIZES.with(|active| active.borrow_mut().insert(definition.index)) {
            return None;
        }
        let computed = self.compute_actual_instance_size(definition, chain);
        ACTIVE_ACTUAL_INSTANCE_SIZES.with(|active| {
            active.borrow_mut().shift_remove(&definition.index);
        });
        cache
            .lock()
            .expect("actual_instance_sizes poisoned")
            .insert(definition.index, computed);
        computed
    }

    /// C# `ComputeActualInstanceSize` (622-660).
    fn compute_actual_instance_size(&self, definition: &TypeDefinition, chain: i32) -> Option<i64> {
        let mut actual = self.object_header_bytes();
        let (parent_definition, parent_arguments, known) = self.parent_instance(definition, &[]);
        if !known {
            return None;
        }
        if let Some(parent_definition) = parent_definition {
            let (_, parent_actual) = self.class_instance_extent(
                &parent_definition,
                &parent_arguments,
                0,
                chain + 1,
                false,
            )?;
            actual = parent_actual;
        }
        let mut index = definition.fields.start;
        let end = definition.fields.start + definition.fields.count;
        while index < end {
            let Some(field_fact) = self.field_definition(index) else {
                index += 1;
                continue;
            };
            let field = &field_fact.value;
            if self.is_static_field(field) {
                index += 1;
                continue;
            }
            let stored = field.offset?;
            if stored < 0 {
                return None;
            }
            let field_type = field.type_index?;
            let (size, _, _) = self.size_align_of_type(field_type, &[], 0, false)?;
            actual = actual.max(stored as i64 + size.max(1));
            index += 1;
        }
        Some(actual)
    }

    /// C# `ReferenceInstanceOffsets` (667-701) at the center-specified signature
    /// `reference_instance_offsets(definition_index: i32) -> Option<IndexMap<i32, i64>>`,
    /// over the real-typed center cache slot (placeholder `None` pre-fill, as in C#).
    /// NOTE(port): the `IL2CPP_TRACE_GLAYOUT=census` trace (674-678,
    /// `TraceReferenceLayouts`, 727-755) is diagnostics only and not ported.
    pub fn reference_instance_offsets(&self, definition_index: i32) -> Option<IndexMap<i32, i64>> {
        let cache = self.reference_instance_offsets_cache();
        {
            let guard = cache.lock().expect("reference_instance_offsets poisoned");
            if let Some(cached) = guard.get(&definition_index) {
                return cached.clone();
            }
        }
        if crate::cached_env!("IL2CPP_TRACE_GLAYOUT") == Some("census") {
            static TRACED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
            if TRACED.set(()).is_ok() {
                self.trace_reference_layouts();
            }
        }
        let definition = self.type_definition(definition_index)?.value;
        if !ACTIVE_REFERENCE_OFFSETS.with(|active| active.borrow_mut().insert(definition_index)) {
            return None;
        }
        let mut offsets: Option<IndexMap<i32, i64>> = None;
        let count = self.generic_parameter_count_of(&definition);
        if count > 0 {
            let arguments: Vec<TypeKey> = (0..count)
                .map(|_| TypeKey::new("mscorlib", "System", "Object"))
                .collect();
            if !self.is_value_type_definition(&definition) {
                offsets = self
                    .class_instance_layout(&definition, &arguments, 0, 0, false)
                    .map(|layout| {
                        layout
                            .fields
                            .iter()
                            .map(|field| (field.field.index, field.offset))
                            .collect()
                    });
            } else if let Some(layout) =
                self.value_instance_layout(&definition, &arguments, 0, false)
            {
                // Value-type table offsets may be recorded boxed (with object header);
                // keep that convention here, callers adjust by the same header.
                let header = self.object_header_bytes();
                let shift = if self.type_offsets_are_boxed(definition.index, header) {
                    header
                } else {
                    0
                };
                offsets = Some(
                    layout
                        .fields
                        .iter()
                        .map(|field| (field.field.index, field.offset + shift))
                        .collect(),
                );
            }
        }
        ACTIVE_REFERENCE_OFFSETS.with(|active| {
            active.borrow_mut().shift_remove(&definition_index);
        });
        cache
            .lock()
            .expect("reference_instance_offsets poisoned")
            .insert(definition_index, offsets.clone());
        offsets
    }

    /// C# `TraceReferenceLayouts`（GenericLayout.cs:727–755）：
    /// `IL2CPP_TRACE_GLAYOUT=census` 时把每个泛型类定义的引用共享实例布局打到 stderr。
    fn trace_reference_layouts(&self) {
        let mut indices: Vec<i32> = self.facts().types().keys().copied().collect();
        indices.sort_unstable();
        for index in indices {
            let Some(fact) = self.facts().types().get(&index) else {
                continue;
            };
            let definition = fact.value.clone();
            let count = self.generic_parameter_count_of(&definition);
            if count <= 0 {
                continue;
            }
            let start = definition.fields.start;
            let end = start + definition.fields.count;
            let instance_fields = (start..end)
                .filter(|field_index| {
                    self.facts()
                        .fields()
                        .get(field_index)
                        .is_some_and(|field| !self.is_static_field(&field.value))
                })
                .count();
            if instance_fields == 0 {
                continue;
            }
            let value = self.is_value_type_definition(&definition);
            let header = self.object_header_bytes();
            let shift = if value && self.value_type_offsets_are_boxed(&definition, header) {
                header
            } else {
                0
            };
            let arguments: Vec<TypeKey> = (0..count)
                .map(|_| TypeKey::new("mscorlib", "System", "Object"))
                .collect();
            let layout = if value {
                self.value_instance_layout(&definition, &arguments, 0, false)
            } else {
                self.class_instance_layout(&definition, &arguments, 0, 0, false)
            };
            let rendered = match layout {
                None => "?".to_string(),
                Some(layout) => layout
                    .fields
                    .iter()
                    .map(|field| {
                        let coarse = match field.field.offset {
                            Some(offset) => (offset as i64 - shift).to_string(),
                            None => "-".to_string(),
                        };
                        format!(
                            "{}@{}/{}({})",
                            field.field.name, field.offset, field.size, coarse
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(" "),
            };
            eprintln!(
                "[glcensus]\t{}\t{}\t{}\t{}",
                definition.assembly_name,
                self.declaring_type_key_of(&definition).full_name(),
                count,
                rendered
            );
        }
    }

    /// C# `ValueTypeOffsetsAreBoxed` (center 554-573): true when every non-static
    /// stored field offset is at or past the header (boxed recording convention).
    pub(crate) fn value_type_offsets_are_boxed(&self, definition: &TypeDefinition, header: i64) -> bool {
        let mut index = definition.fields.start;
        let end = definition.fields.start + definition.fields.count;
        while index < end {
            if let Some(field_fact) = self.field_definition(index) {
                let field = &field_fact.value;
                if !self.is_static_field(field)
                    && let Some(stored) = field.offset
                    && stored >= 0
                    && (stored as i64) < header
                {
                    return false;
                }
            }
            index += 1;
        }
        true
    }

    /// C# `ArgumentDependentLayout` (708-721).
    pub fn argument_dependent_layout(&self, key: &TypeKey) -> Option<GenericValueLayoutInfo> {
        let constructed = if key.is_constructed() {
            key.clone()
        } else {
            super::printed_generic_type_keys::PrintedGenericTypeKeys::try_parse(key)?
        };
        if self.are_reference_arguments(constructed.arguments()) {
            return None;
        }
        match self
            .generic_class_layout(&constructed, 0, false)
            .or_else(|| self.generic_value_layout(&constructed, 0, false))
        {
            Some(layout) if !layout.fields.is_empty() => Some(layout),
            _ => None,
        }
    }

    /// C# `AreReferenceArguments` (758-759).
    pub(crate) fn are_reference_arguments(&self, arguments: &[TypeKey]) -> bool {
        arguments.iter().all(|argument| {
            matches!(
                self.size_align_of_key(argument, &EvidenceSet::empty(), 0, false),
                Some((_, _, TypeConstraint::ManagedReference { .. }))
            )
        })
    }

    /// C# `ArgumentDependentAncestors` (765–790)：查/写中心 `argument_dependent_ancestors`
    /// 缓存（键 `(queried.Index, owner.IsConstructed ? owner : default)`，768–772、788 行）。
    pub fn argument_dependent_ancestors(
        &self,
        queried: &TypeDefinition,
        owner: &TypeKey,
    ) -> Arc<[GenericValueLayoutInfo]> {
        let owner =
            super::printed_generic_type_keys::PrintedGenericTypeKeys::normalize(owner.clone());
        let cache = self.argument_dependent_ancestors_cache();
        let cache_key = (
            queried.index,
            if owner.is_constructed() {
                owner.clone()
            } else {
                TypeKey::new("", "", "")
            },
        );
        if let Some(cached) = cache
            .lock()
            .expect("argument_dependent_ancestors poisoned")
            .get(&cache_key)
        {
            return cached.clone();
        }
        let mut found: Vec<GenericValueLayoutInfo> = Vec::new();
        for link in self
            .type_chain_indices_layout(queried.index)
            .into_iter()
            .skip(1)
        {
            let Some(ancestor) = self.type_definition(link) else {
                continue;
            };
            if self.generic_parameter_count_of(&ancestor.value) <= 0 {
                continue;
            }
            let Some(closed) =
                self.closed_generic_arguments_layout(queried, &ancestor.value, &owner)
            else {
                continue;
            };
            if closed.is_empty() || self.are_reference_arguments(&closed) {
                continue;
            }
            if let Some(layout) = self.class_instance_layout(&ancestor.value, &closed, 0, 0, false)
                && !layout.fields.is_empty()
            {
                found.push(layout);
            }
        }
        let result: Arc<[GenericValueLayoutInfo]> = Arc::from(found);
        cache
            .lock()
            .expect("argument_dependent_ancestors poisoned")
            .insert(cache_key, result.clone());
        result
    }

    /// C# `ArgumentDependentAncestorField` (796-813): returns
    /// `(field_at_offset, owning_layout)`; both `None` when the offset falls in no
    /// argument-dependent ancestor.
    pub fn argument_dependent_ancestor_field(
        &self,
        queried: &TypeDefinition,
        owner: &TypeKey,
        offset: i64,
    ) -> (Option<GenericLayoutField>, Option<GenericValueLayoutInfo>) {
        for ancestor in self.argument_dependent_ancestors(queried, owner).iter() {
            if !ancestor.fields.is_empty()
                && offset >= ancestor.fields[0].offset
                && offset < ancestor.actual_size
            {
                let field = ancestor
                    .fields
                    .iter()
                    .find(|field| field.offset == offset)
                    .cloned();
                return (field, Some(ancestor.clone()));
            }
        }
        (None, None)
    }

    /// C# `DeclaringTypeKey` (center 551-552). Local name: the generic-constraints
    /// file already carries a private `declaring_type_key`, and inherent method
    /// names cannot repeat.
    pub(crate) fn layout_declaring_type_key(&self, definition: &TypeDefinition) -> TypeKey {
        self.type_key_for(definition.index).unwrap_or_else(|| {
            TypeKey::new(
                definition.assembly_name.clone(),
                definition.namespace.clone(),
                definition.name.clone(),
            )
        })
    }

    /// C# `TypeChainIndices` (center 5737–5758)：查/写中心 `type_chain_indices` 缓存槽。
    pub(crate) fn type_chain_indices_layout(&self, index: i32) -> Vec<i32> {
        let cache = self.type_chain_indices_cache();
        if let Some(cached) = cache
            .lock()
            .expect("type_chain_indices poisoned")
            .get(&index)
        {
            return cached.to_vec();
        }
        let mut chain: Vec<i32> = Vec::new();
        let mut seen: HashSet<i32> = HashSet::new();
        let mut current = Some(index);
        while let Some(link) = current {
            if !seen.insert(link) {
                break;
            }
            chain.push(link);
            current = self
                .type_definition(link)
                .and_then(|definition| self.next_parent_type_index_layout(&definition.value));
        }
        cache
            .lock()
            .expect("type_chain_indices poisoned")
            .insert(index, Arc::from(chain.clone()));
        chain
    }

    /// C# `NextParentTypeIndex` (center 5765-5774).
    pub(crate) fn next_parent_type_index_layout(&self, definition: &TypeDefinition) -> Option<i32> {
        if let Some(parent) = definition.parent_type_index
            && self.facts().types().contains_key(&parent)
        {
            return Some(parent);
        }
        self.type_definition_index_from_spec_layout(definition.parent_type_spec_index)
            .or_else(|| self.type_definition_index_from_spec_layout(definition.parent_type_index))
    }

    /// C# `TypeDefinitionIndexFromSpec` (center 5776-5787).
    fn type_definition_index_from_spec_layout(&self, spec: Option<i32>) -> Option<i32> {
        let index = spec?;
        let model = self.type_model(index)?;
        let definition = model
            .value
            .type_definition_index
            .or(model.value.generic_definition_index)?;
        self.facts()
            .types()
            .contains_key(&definition)
            .then_some(definition)
    }

    /// C# `InstanceSizeOf` (center 6576-6611): recorded size if present, else max of
    /// header, this level's field ends (stored + 8), and the parent's size.
    fn instance_size_of_layout(&self, definition: &TypeDefinition) -> Option<i64> {
        let mut visited: HashSet<i32> = HashSet::new();
        self.instance_size_of_layout_inner(definition, &mut visited)
    }

    fn instance_size_of_layout_inner(
        &self,
        definition: &TypeDefinition,
        visited: &mut HashSet<i32>,
    ) -> Option<i64> {
        if let Some(sized) = definition.instance_size.filter(|size| *size > 0) {
            return Some(sized as i64);
        }
        if !visited.insert(definition.index) {
            return None;
        }
        let mut max = self.object_header_bytes();
        let mut index = definition.fields.start;
        let end = definition.fields.start + definition.fields.count;
        while index < end {
            if let Some(field_fact) = self.field_definition(index) {
                let field = &field_fact.value;
                if !self.is_static_field(field)
                    && let Some(stored) = field.offset
                    && stored >= 0
                {
                    max = max.max(stored as i64 + 8);
                }
            }
            index += 1;
        }
        if let Some(parent) = self
            .next_parent_type_index_layout(definition)
            .and_then(|parent| self.type_definition(parent))
            && let Some(parent_size) = self.instance_size_of_layout_inner(&parent.value, visited)
            && parent_size > max
        {
            max = parent_size;
        }
        Some(max)
    }

    /// C# `ClosedGenericArguments` (center 939-1011): carry closed arguments down the
    /// parent chain (`Derived : Mid<Closed> : Base<T>`), closing each GENERICINST
    /// parent spec on the way.
    pub(crate) fn closed_generic_arguments_layout(
        &self,
        queried: &TypeDefinition,
        field_owner: &TypeDefinition,
        owner: &TypeKey,
    ) -> Option<Arc<[TypeKey]>> {
        if owner.is_constructed()
            && let Some(definition_key) = self.type_key_for(field_owner.index)
            && TypeKey::same_definition(owner, &definition_key)
        {
            return Some(Arc::from(owner.arguments().to_vec()));
        }
        let mut environment: Option<Vec<TypeKey>> = None;
        let mut environment_owner = -1;
        if owner.is_constructed()
            && let Some(queried_key) = self.type_key_for(queried.index)
            && TypeKey::same_definition(owner, &queried_key)
        {
            environment = Some(owner.arguments().to_vec());
            environment_owner = queried.index;
        }
        for index in self.type_chain_indices_layout(queried.index) {
            let Some(type_fact) = self.type_definition(index) else {
                continue;
            };
            let type_value = type_fact.value.clone();
            if type_value.index == field_owner.index {
                return match environment {
                    Some(ready) if !ready.is_empty() && Self::are_closed_layout(&ready) => {
                        Some(Arc::from(ready))
                    }
                    _ => None,
                };
            }
            let Some((generic_definition, argument_indices)) =
                self.try_parent_generic_inst_layout(&type_value)
            else {
                continue;
            };
            let closed = if let Some(current) = &environment
                && type_value.index == environment_owner
            {
                self.close_argument_indices_layout(&argument_indices, current)
            } else if let Some(raw) = self.close_argument_indices_layout(&argument_indices, &[])
                && Self::are_closed_layout(&raw)
            {
                Some(raw)
            } else {
                None
            };
            let Some(next) = closed.filter(|closed| !closed.is_empty()) else {
                continue;
            };
            environment = Some(next.clone());
            environment_owner = generic_definition;
            if generic_definition == field_owner.index {
                return Some(Arc::from(next));
            }
        }
        match environment {
            Some(leftover)
                if !leftover.is_empty()
                    && environment_owner == field_owner.index
                    && Self::are_closed_layout(&leftover) =>
            {
                Some(Arc::from(leftover))
            }
            _ => None,
        }
    }

    /// C# `TryParentGenericInst` (center 1013-1042).
    fn try_parent_generic_inst_layout(
        &self,
        definition: &TypeDefinition,
    ) -> Option<(i32, Vec<i32>)> {
        for spec in self.parent_spec_indices_layout(definition) {
            let Some(model) = self.type_model(spec).filter(|fact| fact.can_rewrite()) else {
                continue;
            };
            if model.value.kind != 0x15 || model.value.generic_argument_type_indices.is_empty() {
                continue;
            }
            let Some(found) = model
                .value
                .generic_definition_index
                .or(model.value.type_definition_index)
            else {
                continue;
            };
            if !self.facts().types().contains_key(&found) {
                continue;
            }
            return Some((found, model.value.generic_argument_type_indices.clone()));
        }
        None
    }

    /// C# `ParentSpecIndices` (center 1125-1136).
    fn parent_spec_indices_layout(&self, definition: &TypeDefinition) -> Vec<i32> {
        let mut specs: Vec<i32> = Vec::new();
        if let Some(spec) = definition.parent_type_spec_index {
            specs.push(spec);
        }
        if let Some(parent) = definition.parent_type_index
            && Some(parent) != definition.parent_type_spec_index
        {
            specs.push(parent);
        }
        specs
    }

    /// C# `CloseArgumentIndices` (center 1044-1100): close generic-argument type
    /// indices against an environment of already-closed arguments.
    fn close_argument_indices_layout(
        &self,
        indices: &[i32],
        environment: &[TypeKey],
    ) -> Option<Vec<TypeKey>> {
        let mut closed: Vec<TypeKey> = Vec::with_capacity(indices.len());
        for &index in indices {
            let model = self.type_model(index).filter(|fact| fact.can_rewrite())?;
            if matches!(model.value.kind, 0x13 | 0x1E) {
                let position = self.type_parameter_position(&model.value)?;
                if position < 0 || (position as usize) >= environment.len() {
                    return None;
                }
                closed.push(environment[position as usize].clone());
                continue;
            }
            if model.value.kind == 0x15 {
                if let Some(nested) = self.instantiated_type_key_with_substitution(
                    &model.value,
                    environment,
                    &model.evidence,
                    0,
                    &[],
                ) {
                    closed.push(nested);
                    continue;
                }
                if let Some(raw) = self.instantiated_type_key(&model.value, &model.evidence, 0)
                    && raw.is_constructed()
                    && Self::are_closed_layout(raw.arguments())
                {
                    closed.push(raw);
                    continue;
                }
                return None;
            }
            let resolved = self.resolve_type(index, &EvidenceSet::empty(), 0);
            closed.push(ManagedArrayType::key_of(&resolved)?);
        }
        Some(closed)
    }

    /// C# `AreClosed` (center 1102-1122): non-empty, no type-parameter slot anywhere
    /// (position names `T`/`T1`/… and `TM`/`TM1`/… via the body-instance positional
    /// helpers), recursing into constructed arguments.
    pub(crate) fn are_closed_layout(arguments: &[TypeKey]) -> bool {
        if arguments.is_empty() {
            return false;
        }
        arguments.iter().all(|argument| {
            if Self::positional_type_parameter(argument).is_some()
                || Self::positional_method_type_parameter(argument).is_some()
            {
                return false;
            }
            !argument.is_constructed() || Self::are_closed_layout(argument.arguments())
        })
    }
}

/// 供同族文件（如 `fact_db_semantic_adapters_value_fields` 的 `bind_field` 上下文）
/// 读取字段定义范围时复用；本文件内不另行导出。
#[allow(dead_code)]
fn _definition_range(_definition: &TypeDefinition) -> (i32, i32) {
    (
        _definition.fields.start,
        _definition.fields.start + _definition.fields.count,
    )
}
