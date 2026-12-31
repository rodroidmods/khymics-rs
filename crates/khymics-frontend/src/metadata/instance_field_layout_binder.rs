//! Port of `Khymics.Decompiler/Metadata/InstanceFieldLayoutBinder.cs` (886 lines).
//!
//! Sibling seams 已落盘并与调用处逐字对齐（无本地镜像）：
//! - `crate::metadata::custom_attribute_reader::CustomAttributeCatalog::get_struct_layout(&self, type_definition_index: i32) -> Option<DecodedStructLayout>`
//! - `crate::metadata::custom_attribute_reader::CustomAttributeCatalog::get_field_offset(&self, declaring_type_index: i32, field_token: u32) -> Option<i32>`
//! - `crate::metadata::custom_attribute_reader::CustomAttributeCatalog::is_thread_static(&self, declaring_type_index: i32, field_token: u32) -> bool`
//!   with `DecodedStructLayout { layout_kind: i32, pack: i32, size: i32, char_set: i32 }`.
//! - `crate::metadata::value_type_abi_layout::ValueTypeAbiLayout::try_measure_sequential_layout(facts: &FactDb, type_definition_index: i32, depth: i32, generic_parameters_as_references: bool, generic_arguments: &[i32]) -> Option<(i32, i32)>`
//!   (C# `(int Size, int Alignment)?`; every call site here passes
//!   `generic_parameters_as_references: false`, funnelled through
//!   `measure_sequential_layout` below.)

use std::collections::{HashMap, HashSet};

use khymics_core::evidence::{EvidenceConfidence, EvidenceRef, EvidenceSet, EvidenceSourceKind};

use crate::metadata::custom_attribute_reader::{CustomAttributeCatalog, DecodedStructLayout};
use crate::metadata::fact_db::FactDb;
use crate::metadata::fact_models::{FieldDefinition, TypeDefinition, TypeModel};
use crate::metadata::il2cpp_field_offsets;
use crate::metadata::value_type_abi_layout::ValueTypeAbiLayout;

/// <summary>
/// 按 libil2cpp <c>metadata/FieldLayout.cpp</c> 的顺序布局，补上 registration
/// 表里仍是占位 0 的实例/静态字段位移。
///
/// 泛型类型定义的 <c>fieldOffsets[typeDefIndex]</c> 在 2022.3 一类构建里整列写 0；
/// 运行时 <c>LayoutFieldsLocked</c> 对非 <c>IsGeneric</c> 的实例化类重算位移。
/// 恢复侧查的是定义名（<c>ObjectPool`1</c>），必须用同一套对齐规则把 16/24/…
/// 填回去，<c>load.unknown(this, 16)</c> 才能对上 <c>m_Stack</c>。
///
/// 静态字段同理：<c>LayoutStaticFields</c> 从 0 起排。类实例字段的表项 0 会被
/// registration 绑定跳过（头占 0..15），静态字段的 0 是合法第一槽。
/// 后面的 8/16 一旦已经从 registration 绑上，整表就不再重算，这时只把缺的
/// 开头 0 补回去。
///
/// 表里已经有正数位移的类型不动：那是非泛型定义的事实，不能用推算覆盖。
/// </summary>
pub struct InstanceFieldLayoutBinder;

const FIELD_ATTRIBUTE_STATIC: i32 = 0x10;
const FIELD_ATTRIBUTE_LITERAL: i32 = 0x40;
const BOOLEAN_KIND: u8 = 0x02;
const CHAR_KIND: u8 = 0x03;
const INT8_KIND: u8 = 0x04;
const UINT8_KIND: u8 = 0x05;
const INT16_KIND: u8 = 0x06;
const UINT16_KIND: u8 = 0x07;
const INT32_KIND: u8 = 0x08;
const UINT32_KIND: u8 = 0x09;
const INT64_KIND: u8 = 0x0A;
const UINT64_KIND: u8 = 0x0B;
const FLOAT32_KIND: u8 = 0x0C;
const FLOAT64_KIND: u8 = 0x0D;
const STRING_KIND: u8 = 0x0E;
const POINTER_KIND: u8 = 0x0F;
const BY_REF_KIND: u8 = 0x10;
const VALUE_TYPE_KIND: u8 = 0x11;
const CLASS_KIND: u8 = 0x12;
const VAR_KIND: u8 = 0x13;
const ARRAY_KIND: u8 = 0x14;
const GENERIC_INSTANCE_KIND: u8 = 0x15;
const TYPED_BY_REF_KIND: u8 = 0x16;
const INT_PTR_KIND: u8 = 0x18;
const UINT_PTR_KIND: u8 = 0x19;
const FUNCTION_POINTER_KIND: u8 = 0x1B;
const OBJECT_KIND: u8 = 0x1C;
const SZ_ARRAY_KIND: u8 = 0x1D;
const M_VAR_KIND: u8 = 0x1E;
const MAXIMUM_DEPTH: i32 = 32;

impl InstanceFieldLayoutBinder {
    pub fn bind(
        facts: &mut FactDb,
        pointer_size: i32,
        object_header_size: i32,
        attributes: Option<&CustomAttributeCatalog>,
    ) -> i32 {
        if !matches!(pointer_size, 4 | 8) || object_header_size < pointer_size {
            return 0;
        }

        let mut bound = 0;
        let mut visiting: HashSet<i32> = HashSet::new();
        let mut actual_sizes: HashMap<i32, i32> = HashMap::new();
        let evidence = EvidenceSet::new([EvidenceRef::new(
            EvidenceSourceKind::Derived,
            EvidenceConfidence::Fact,
            "field-layout.sequential",
            "libil2cpp FieldLayout::LayoutFields：顺序布局补泛型定义占位偏移",
        )]);
        let mut order: Vec<i32> = facts
            .types()
            .values()
            .filter(|fact| fact.can_rewrite())
            .map(|fact| fact.value.index)
            .collect();
        order.sort_unstable();
        for type_index in order {
            bound += Self::layout_type(
                facts,
                type_index,
                pointer_size,
                object_header_size,
                &mut visiting,
                &mut actual_sizes,
                attributes,
                &evidence,
            );
        }

        bound
    }

    pub fn is_system_value_type_or_enum(facts: &FactDb, ty: &TypeDefinition) -> bool {
        if ty.is_value_type_flag == Some(true) {
            return true;
        }

        ty.parent_type_index.is_some_and(|parent| {
            facts.types().get(&parent).is_some_and(|fact| {
                fact.value.namespace == "System"
                    && (fact.value.name == "ValueType" || fact.value.name == "Enum")
            })
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn layout_type(
        facts: &mut FactDb,
        type_index: i32,
        pointer_size: i32,
        object_header_size: i32,
        visiting: &mut HashSet<i32>,
        actual_sizes: &mut HashMap<i32, i32>,
        attributes: Option<&CustomAttributeCatalog>,
        evidence: &EvidenceSet,
    ) -> i32 {
        let Some(type_fact) = facts.types().get(&type_index).cloned() else {
            return 0;
        };
        if !type_fact.can_rewrite() {
            return 0;
        }
        let ty = type_fact.value;

        let needs_instance = Self::needs_computed_layout(facts, &ty);
        let needs_static = Self::needs_computed_static_layout(facts, &ty, attributes);
        if !needs_instance && !needs_static {
            Self::record_existing_actual_size(
                facts,
                &ty,
                pointer_size,
                object_header_size,
                actual_sizes,
            );
            return Self::fill_leading_static_zero_if_missing(facts, &ty, attributes, evidence);
        }

        if !visiting.insert(type_index) {
            return 0;
        }

        // C# try/finally: `visiting.Remove(typeIndex)` on every exit.
        let bound = Self::layout_type_inner(
            facts,
            &ty,
            type_index,
            pointer_size,
            object_header_size,
            visiting,
            actual_sizes,
            attributes,
            evidence,
            needs_instance,
            needs_static,
        );
        visiting.remove(&type_index);
        bound
    }

    #[allow(clippy::too_many_arguments)]
    fn layout_type_inner(
        facts: &mut FactDb,
        ty: &TypeDefinition,
        type_index: i32,
        pointer_size: i32,
        object_header_size: i32,
        visiting: &mut HashSet<i32>,
        actual_sizes: &mut HashMap<i32, i32>,
        attributes: Option<&CustomAttributeCatalog>,
        evidence: &EvidenceSet,
        needs_instance: bool,
        needs_static: bool,
    ) -> i32 {
        let _ = type_index;
        if needs_instance {
            if let Some(parent) = Self::resolve_parent_definition_index(facts, ty) {
                let _ = Self::layout_type(
                    facts,
                    parent,
                    pointer_size,
                    object_header_size,
                    visiting,
                    actual_sizes,
                    attributes,
                    evidence,
                );
            }
        }

        let mut bound = 0;
        if needs_instance {
            bound += Self::layout_instance_fields(
                facts,
                ty,
                pointer_size,
                object_header_size,
                visiting,
                actual_sizes,
                attributes,
                evidence,
            );
        } else {
            Self::record_existing_actual_size(
                facts,
                ty,
                pointer_size,
                object_header_size,
                actual_sizes,
            );
        }

        if needs_static {
            bound += Self::layout_static_fields(
                facts,
                ty,
                pointer_size,
                object_header_size,
                visiting,
                actual_sizes,
                attributes,
                evidence,
            );
        } else {
            bound += Self::fill_leading_static_zero_if_missing(facts, ty, attributes, evidence);
        }

        bound
    }

    #[allow(clippy::too_many_arguments)]
    fn layout_instance_fields(
        facts: &mut FactDb,
        ty: &TypeDefinition,
        pointer_size: i32,
        object_header_size: i32,
        visiting: &mut HashSet<i32>,
        actual_sizes: &mut HashMap<i32, i32>,
        attributes: Option<&CustomAttributeCatalog>,
        evidence: &EvidenceSet,
    ) -> i32 {
        let instance = Self::instance_fields(facts, ty);
        Self::recurse_nested_value_types(
            facts,
            &instance,
            pointer_size,
            object_header_size,
            visiting,
            actual_sizes,
            attributes,
            evidence,
        );

        let is_value_type = Self::is_system_value_type_or_enum(facts, ty);
        if instance.is_empty() {
            if is_value_type {
                let empty_boxed = object_header_size + 1;
                actual_sizes.insert(ty.index, empty_boxed);
                let _ = facts.bind_instance_size(ty.index, empty_boxed, evidence);
            }

            return 0;
        }

        let struct_layout: Option<DecodedStructLayout> =
            attributes.and_then(|catalog| catalog.get_struct_layout(ty.index));
        let is_explicit = struct_layout
            .as_ref()
            .map(|layout| layout.layout_kind == 2)
            .unwrap_or(false)
            || ty.is_explicit_layout;
        let pack = struct_layout
            .as_ref()
            .filter(|layout| layout.pack > 0)
            .map(|layout| layout.pack)
            .unwrap_or(ty.packing_size);
        let declared_size = struct_layout
            .as_ref()
            .filter(|layout| layout.size > 0)
            .map(|layout| layout.size)
            .unwrap_or(0);

        let start_cursor =
            Self::starting_offset(facts, ty, pointer_size, object_header_size, actual_sizes, 0);
        let mut cursor = start_cursor;
        let mut alignment = if is_value_type { 1 } else { pointer_size };
        let mut bound = 0;
        let mut max_end = start_cursor;
        for field in &instance {
            let Some(layout) = Self::field_size_and_alignment(
                facts,
                field,
                pointer_size,
                object_header_size,
                attributes,
                0,
            ) else {
                return bound;
            };

            let field_alignment = if pack > 0 {
                std::cmp::min(layout.1, pack)
            } else {
                layout.1
            };
            let offset = if is_explicit {
                match (
                    field.token,
                    attributes.and_then(|catalog| {
                        field
                            .token
                            .and_then(|token| catalog.get_field_offset(ty.index, token))
                    }),
                ) {
                    (Some(_), Some(explicit_field_offset)) if explicit_field_offset >= 0 => {
                        start_cursor + explicit_field_offset
                    }
                    _ => Self::align_up(cursor, field_alignment),
                }
            } else {
                Self::align_up(cursor, field_alignment)
            };

            if facts.bind_field_offset(field.index, offset, evidence) {
                bound += 1;
            }

            let field_end = offset + std::cmp::max(layout.0, 1);
            if !is_explicit {
                cursor = field_end;
            }

            max_end = std::cmp::max(max_end, field_end);
            alignment = std::cmp::max(alignment, field_alignment);
        }

        let mut unaligned_end = if is_explicit { max_end } else { cursor };
        if is_value_type && instance.len() == 1 {
            if let Some(inline_len) = ty.inline_array_length.filter(|len| *len > 1) {
                let elem_span =
                    std::cmp::max(1, Self::align_up(unaligned_end - start_cursor, alignment));
                let total_span = (elem_span as i64) * (inline_len as i64);
                if total_span > (i32::MAX as i64) - (start_cursor as i64) {
                    return bound;
                }

                unaligned_end = start_cursor + (total_span as i32);
            }
        }

        if declared_size > 0 {
            unaligned_end = std::cmp::max(unaligned_end, start_cursor + declared_size);
        }

        // Clang ARM64 C++ ABI：派生类复用父类尾部对齐填充，因此记录不补尾对齐的 actualSize 供子类接着排。
        actual_sizes.insert(ty.index, unaligned_end);
        let instance_size = if is_value_type {
            object_header_size
                + Self::align_up(
                    std::cmp::max(1, unaligned_end - object_header_size),
                    alignment,
                )
        } else {
            Self::align_up(unaligned_end, alignment)
        };
        if instance_size > 0 {
            let _ = facts.bind_instance_size(ty.index, instance_size, evidence);
        }

        bound
    }

    fn record_existing_actual_size(
        facts: &FactDb,
        ty: &TypeDefinition,
        pointer_size: i32,
        object_header_size: i32,
        actual_sizes: &mut HashMap<i32, i32>,
    ) {
        if actual_sizes.contains_key(&ty.index) || Self::is_system_value_type_or_enum(facts, ty) {
            return;
        }

        let mut actual =
            Self::starting_offset(facts, ty, pointer_size, object_header_size, actual_sizes, 0);
        let mut complete = true;
        for field in Self::instance_fields(facts, ty) {
            let stored = field.offset.filter(|offset| *offset >= 0);
            let layout = Self::field_size_and_alignment(
                facts,
                &field,
                pointer_size,
                object_header_size,
                None,
                0,
            );
            match (stored, layout) {
                (Some(stored), Some(layout)) => {
                    actual = std::cmp::max(actual, stored + std::cmp::max(layout.0, 1));
                }
                _ => {
                    complete = false;
                    break;
                }
            }
        }

        if complete {
            actual_sizes.insert(ty.index, actual);
        } else if let Some(fallback) = ty.instance_size.filter(|size| *size > 0) {
            actual_sizes.insert(ty.index, fallback);
        }
    }

    /// <summary>
    /// 对照 <c>FieldLayout::LayoutStaticFields</c>：从 0 起、packing 0、
    /// parentAlignment 1，只排 <c>IsNormalStatic</c>（static 且非 literal 且非 <c>[ThreadStatic]</c>）。
    /// </summary>
    #[allow(clippy::too_many_arguments)]
    fn layout_static_fields(
        facts: &mut FactDb,
        ty: &TypeDefinition,
        pointer_size: i32,
        object_header_size: i32,
        visiting: &mut HashSet<i32>,
        actual_sizes: &mut HashMap<i32, i32>,
        attributes: Option<&CustomAttributeCatalog>,
        evidence: &EvidenceSet,
    ) -> i32 {
        let stored = Self::static_fields(facts, ty, attributes);
        Self::recurse_nested_value_types(
            facts,
            &stored,
            pointer_size,
            object_header_size,
            visiting,
            actual_sizes,
            attributes,
            evidence,
        );

        let mut cursor = 0;
        let mut bound = 0;
        for field in &stored {
            let Some(layout) = Self::field_size_and_alignment(
                facts,
                field,
                pointer_size,
                object_header_size,
                attributes,
                0,
            ) else {
                return bound;
            };

            let offset = Self::align_up(cursor, layout.1);
            if facts.bind_field_offset(field.index, offset, evidence) {
                bound += 1;
            }

            cursor = offset + std::cmp::max(layout.0, 1);
        }

        bound
    }

    /// <summary>
    /// registration 读 <c>fieldOffsets</c> 时把所有 0 当成实例头跳过。静态存储的
    /// 第一槽就是 0（libil2cpp <c>LayoutStaticFields</c> 从 0 起排），后面 8/16
    /// 已经是表里的事实。只补缺的这一颗，不重算整张表，避免和已绑定的位移打架。
    /// </summary>
    fn fill_leading_static_zero_if_missing(
        facts: &mut FactDb,
        ty: &TypeDefinition,
        attributes: Option<&CustomAttributeCatalog>,
        evidence: &EvidenceSet,
    ) -> i32 {
        let stored = Self::static_fields(facts, ty, attributes);
        if stored.is_empty() || stored[0].offset.is_some() {
            return 0;
        }

        if facts.bind_field_offset(stored[0].index, 0, evidence) {
            1
        } else {
            0
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn recurse_nested_value_types(
        facts: &mut FactDb,
        fields: &[FieldDefinition],
        pointer_size: i32,
        object_header_size: i32,
        visiting: &mut HashSet<i32>,
        actual_sizes: &mut HashMap<i32, i32>,
        attributes: Option<&CustomAttributeCatalog>,
        evidence: &EvidenceSet,
    ) {
        for field in fields {
            if let Some(field_type) = field.type_index {
                let nested = facts
                    .type_models()
                    .get(&field_type)
                    .filter(|model| model.can_rewrite())
                    .and_then(|model| Self::nested_value_type_definition(facts, &model.value));
                if let Some(nested) = nested {
                    let _ = Self::layout_type(
                        facts,
                        nested,
                        pointer_size,
                        object_header_size,
                        visiting,
                        actual_sizes,
                        attributes,
                        evidence,
                    );
                }
            }
        }
    }

    fn needs_computed_layout(facts: &FactDb, ty: &TypeDefinition) -> bool {
        if ty.instance_size.is_some_and(|size| size > 0) {
            return false;
        }

        let instance = Self::instance_fields(facts, ty);
        if instance.is_empty() {
            // 空泛型结构体在 registration 里 InstanceSize 为空，按 IL2CPP 规则补齐未装箱 1B（装箱 objectHeader+1）。
            return Self::is_system_value_type_or_enum(facts, ty);
        }

        instance
            .iter()
            .all(|field| matches!(field.offset, None | Some(0)))
    }

    fn needs_computed_static_layout(
        facts: &FactDb,
        ty: &TypeDefinition,
        attributes: Option<&CustomAttributeCatalog>,
    ) -> bool {
        let stored = Self::static_fields(facts, ty, attributes);
        !stored.is_empty()
            && stored
                .iter()
                .all(|field| matches!(field.offset, None | Some(0)))
    }

    fn instance_fields(facts: &FactDb, ty: &TypeDefinition) -> Vec<FieldDefinition> {
        let end = ty.fields.start.saturating_add(ty.fields.count);
        let mut out = Vec::new();
        let mut index = ty.fields.start;
        while index < end {
            if let Some(field) = facts.fields().get(&index) {
                if field.can_rewrite() && !Self::is_static_or_literal(facts, &field.value) {
                    out.push(field.value.clone());
                }
            }
            index += 1;
        }
        out
    }

    fn static_fields(
        facts: &FactDb,
        ty: &TypeDefinition,
        attributes: Option<&CustomAttributeCatalog>,
    ) -> Vec<FieldDefinition> {
        let end = ty.fields.start.saturating_add(ty.fields.count);
        let mut out = Vec::new();
        let mut index = ty.fields.start;
        while index < end {
            if let Some(field) = facts.fields().get(&index) {
                if field.can_rewrite()
                    && Self::occupies_normal_static_storage(facts, ty, &field.value, attributes)
                {
                    out.push(field.value.clone());
                }
            }
            index += 1;
        }
        out
    }

    fn is_static_or_literal(facts: &FactDb, field: &FieldDefinition) -> bool {
        field.type_index.is_some_and(|type_index| {
            facts.type_models().get(&type_index).is_some_and(|model| {
                (model.value.attributes & (FIELD_ATTRIBUTE_STATIC | FIELD_ATTRIBUTE_LITERAL)) != 0
            })
        })
    }

    fn occupies_static_storage(facts: &FactDb, field: &FieldDefinition) -> bool {
        field.type_index.is_some_and(|type_index| {
            facts.type_models().get(&type_index).is_some_and(|model| {
                (model.value.attributes & FIELD_ATTRIBUTE_STATIC) != 0
                    && (model.value.attributes & FIELD_ATTRIBUTE_LITERAL) == 0
            })
        })
    }

    /// <summary>
    /// <c>FieldLayout::LayoutStaticFields</c> 只排 <c>IsNormalStatic</c>。
    /// ThreadStatic 另走 <c>LayoutThreadStaticFields</c>，不进 <c>klass-&gt;static_fields</c>；
    /// 泛型定义偏移未绑定时，通过 <c>[ThreadStaticAttribute]</c> 精准剔除，避免错位后续所有普通静态字段。
    /// </summary>
    fn occupies_normal_static_storage(
        facts: &FactDb,
        declaring: &TypeDefinition,
        field: &FieldDefinition,
        attributes: Option<&CustomAttributeCatalog>,
    ) -> bool {
        Self::occupies_static_storage(facts, field)
            && field.offset.map_or(true, |offset| {
                !il2cpp_field_offsets::is_thread_local_static(offset)
            })
            && !attributes.is_some_and(|catalog| {
                field.token.is_some_and(|token| {
                    token != 0 && catalog.is_thread_static(declaring.index, token)
                })
            })
    }

    fn resolve_parent_definition_index(facts: &FactDb, ty: &TypeDefinition) -> Option<i32> {
        if let Some(direct) = ty.parent_type_index {
            return Some(direct);
        }

        let spec = ty.parent_type_spec_index?;
        let model = facts.type_models().get(&spec)?;
        let generic_parent = model
            .value
            .generic_definition_index
            .or(model.value.type_definition_index)?;
        if generic_parent != ty.index {
            Some(generic_parent)
        } else {
            None
        }
    }

    fn starting_offset(
        facts: &FactDb,
        ty: &TypeDefinition,
        pointer_size: i32,
        object_header_size: i32,
        actual_sizes: &HashMap<i32, i32>,
        depth: i32,
    ) -> i32 {
        if depth > MAXIMUM_DEPTH || Self::is_system_value_type_or_enum(facts, ty) {
            return object_header_size;
        }

        if let Some(parent) = ty.parent_type_index {
            if let Some(actual_parent) = actual_sizes.get(&parent).filter(|actual| **actual > 0) {
                return *actual_parent;
            }

            if let Some(fact) = facts.types().get(&parent) {
                if let Some(size) = fact.value.instance_size.filter(|size| *size > 0) {
                    return size;
                }
            }
        }

        // 泛型基类（class Derived : Base<T> / IntList : List<int>）：ParentTypeIndex 为 null，
        // 真实基类记在 ParentTypeSpecIndex（GENERICINST）里。按容器内局部形参序代换，并复用父类 Clang 尾部填充（ActualSize）。
        if let Some(spec) = ty.parent_type_spec_index {
            if let Some(parent_model) = facts.type_models().get(&spec) {
                if let Some(parent_def) = parent_model
                    .value
                    .generic_definition_index
                    .or(parent_model.value.type_definition_index)
                {
                    if parent_def != ty.index {
                        if let Some(parent_fact) = facts.types().get(&parent_def) {
                            if parent_model.value.generic_argument_type_indices.is_empty() {
                                if let Some(direct_actual) =
                                    actual_sizes.get(&parent_def).filter(|actual| **actual > 0)
                                {
                                    return *direct_actual;
                                }

                                if let Some(direct_size) =
                                    parent_fact.value.instance_size.filter(|size| *size > 0)
                                {
                                    return direct_size;
                                }
                            } else if let Some(instantiated_actual) =
                                Self::compute_instantiated_class_actual_size(
                                    facts,
                                    &parent_fact.value,
                                    &parent_model.value.generic_argument_type_indices,
                                    pointer_size,
                                    object_header_size,
                                    actual_sizes,
                                    depth + 1,
                                )
                            {
                                return instantiated_actual;
                            } else if let Some(fallback_actual) =
                                actual_sizes.get(&parent_def).filter(|actual| **actual > 0)
                            {
                                return *fallback_actual;
                            } else if let Some(fallback_size) =
                                parent_fact.value.instance_size.filter(|size| *size > 0)
                            {
                                return fallback_size;
                            }
                        }
                    }
                }
            }
        }

        object_header_size
    }

    fn compute_instantiated_class_actual_size(
        facts: &FactDb,
        definition: &TypeDefinition,
        generic_arguments: &[i32],
        pointer_size: i32,
        object_header_size: i32,
        actual_sizes: &HashMap<i32, i32>,
        depth: i32,
    ) -> Option<i32> {
        if depth > MAXIMUM_DEPTH {
            return None;
        }

        let mut cursor = Self::starting_offset(
            facts,
            definition,
            pointer_size,
            object_header_size,
            actual_sizes,
            depth + 1,
        );
        for field in Self::instance_fields(facts, definition) {
            let type_index = field.type_index?;
            let model = facts.type_models().get(&type_index)?;
            if !model.can_rewrite() {
                return None;
            }
            let mut resolved_model = model.value.clone();
            // ref 字段（ByRef）恒为指针宽，不能把 T 代换成值类型体积；
            // 非 ByRef 的 VAR / MVAR 必须按 GenericParameterPositions 查容器内局部序（不是全局 GenericParameterIndex）。
            if !resolved_model.by_ref
                && (resolved_model.kind == VAR_KIND || resolved_model.kind == M_VAR_KIND)
            {
                if let Some(gp_global) = resolved_model.generic_parameter_index {
                    let pos = match facts.generic_parameter_positions().get(&gp_global) {
                        Some(mapped) => *mapped,
                        None => {
                            if facts.generic_parameter_positions().is_empty()
                                && (0..16).contains(&gp_global)
                            {
                                gp_global
                            } else {
                                -1
                            }
                        }
                    };
                    if pos >= 0 && (pos as usize) < generic_arguments.len() {
                        if let Some(arg_model) =
                            facts.type_models().get(&generic_arguments[pos as usize])
                        {
                            if arg_model.can_rewrite() {
                                resolved_model = arg_model.value.clone();
                            }
                        }
                    }
                }
            }

            let layout = Self::type_size_and_alignment(
                facts,
                &resolved_model,
                pointer_size,
                object_header_size,
                depth + 1,
                None,
            )?;
            let offset = Self::align_up(cursor, layout.1);
            cursor = offset + std::cmp::max(layout.0, 1);
        }

        Some(cursor)
    }

    fn field_size_and_alignment(
        facts: &FactDb,
        field: &FieldDefinition,
        pointer_size: i32,
        object_header_size: i32,
        attributes: Option<&CustomAttributeCatalog>,
        depth: i32,
    ) -> Option<(i32, i32)> {
        if depth > MAXIMUM_DEPTH {
            return None;
        }
        let type_index = field.type_index?;
        let model = facts.type_models().get(&type_index)?;
        if !model.can_rewrite() {
            return None;
        }

        Self::type_size_and_alignment(
            facts,
            &model.value,
            pointer_size,
            object_header_size,
            depth,
            attributes,
        )
    }

    fn type_size_and_alignment(
        facts: &FactDb,
        ty: &TypeModel,
        pointer_size: i32,
        object_header_size: i32,
        depth: i32,
        attributes: Option<&CustomAttributeCatalog>,
    ) -> Option<(i32, i32)> {
        if depth > MAXIMUM_DEPTH {
            return None;
        }

        if ty.by_ref {
            return Some((pointer_size, pointer_size));
        }

        if let Some(primitive) = Self::primitive(ty.kind, pointer_size) {
            return Some(primitive);
        }

        if ty.kind == GENERIC_INSTANCE_KIND {
            if let Some(definition) = ty.generic_definition_index {
                if let Some(generic) = facts.types().get(&definition) {
                    if Self::is_system_value_type_or_enum(facts, &generic.value) {
                        if !ty.generic_argument_type_indices.is_empty() {
                            if let Some(instantiated) = Self::measure_sequential_layout(
                                facts,
                                definition,
                                depth + 1,
                                &ty.generic_argument_type_indices,
                            ) {
                                return Some((
                                    instantiated.0,
                                    std::cmp::min(instantiated.1, pointer_size),
                                ));
                            }
                        }

                        let real_alignment =
                            Self::measure_sequential_layout(facts, definition, depth + 1, &[])
                                .map(|measured| measured.1);
                        return Self::value_type_unboxed_size(
                            facts,
                            &generic.value,
                            object_header_size,
                            attributes,
                            depth + 1,
                        )
                        .map(|size| {
                            (
                                size,
                                std::cmp::min(
                                    real_alignment
                                        .unwrap_or_else(|| Self::alignment_of(size, pointer_size)),
                                    pointer_size,
                                ),
                            )
                        });
                    }
                }
            }

            return Some((pointer_size, pointer_size));
        }

        if ty.kind == VALUE_TYPE_KIND {
            if let Some(nested) = ty.type_definition_index {
                let nested_type = facts.types().get(&nested)?;
                if let Some(parent) = nested_type.value.parent_type_index {
                    if let Some(parent_fact) = facts.types().get(&parent) {
                        if parent_fact.value.namespace == "System"
                            && parent_fact.value.name == "Enum"
                        {
                            if let Some(enum_size) =
                                Self::enum_underlying_size(facts, &nested_type.value, pointer_size)
                            {
                                return Some((enum_size, enum_size));
                            }
                        }
                    }
                }

                let measured = Self::measure_sequential_layout(facts, nested, depth + 1, &[]);
                let unboxed_size = Self::value_type_unboxed_size(
                    facts,
                    &nested_type.value,
                    object_header_size,
                    attributes,
                    depth + 1,
                )
                .or_else(|| measured.map(|layout| layout.0));
                return unboxed_size.map(|size| {
                    (
                        size,
                        std::cmp::min(
                            measured
                                .map(|layout| layout.1)
                                .unwrap_or_else(|| Self::alignment_of(size, pointer_size)),
                            pointer_size,
                        ),
                    )
                });
            }
        }

        None
    }

    fn nested_value_type_definition(facts: &FactDb, ty: &TypeModel) -> Option<i32> {
        if ty.kind == VALUE_TYPE_KIND {
            return ty.type_definition_index;
        }

        if ty.kind == GENERIC_INSTANCE_KIND {
            if let Some(definition) = ty.generic_definition_index {
                if let Some(generic) = facts.types().get(&definition) {
                    if Self::is_system_value_type_or_enum(facts, &generic.value) {
                        return Some(definition);
                    }
                }
            }
        }

        None
    }

    fn value_type_unboxed_size(
        facts: &FactDb,
        ty: &TypeDefinition,
        object_header_size: i32,
        attributes: Option<&CustomAttributeCatalog>,
        depth: i32,
    ) -> Option<i32> {
        if depth > MAXIMUM_DEPTH {
            return None;
        }

        let struct_layout: Option<DecodedStructLayout> =
            attributes.and_then(|catalog| catalog.get_struct_layout(ty.index));
        if let Some(boxed) = ty.instance_size.filter(|size| *size > 0) {
            let from_boxed = std::cmp::max(1, boxed - object_header_size);
            return Some(match &struct_layout {
                Some(layout) if layout.size > 0 && layout.size > from_boxed => layout.size,
                _ => from_boxed,
            });
        }

        let pointer_size = std::cmp::max(object_header_size / 2, 4);
        let mut measured = 0;
        let mut max_align = 1;
        let pack = struct_layout
            .as_ref()
            .filter(|layout| layout.pack > 0)
            .map(|layout| layout.pack)
            .unwrap_or(ty.packing_size);
        for field in Self::instance_fields(facts, ty) {
            let offset = field.offset.filter(|offset| *offset >= 0)?;
            let rel = if offset >= object_header_size {
                offset - object_header_size
            } else {
                offset
            };
            let mut field_size = 1;
            let mut field_align = 1;
            if let Some(layout) = Self::field_size_and_alignment(
                facts,
                &field,
                pointer_size,
                object_header_size,
                attributes,
                depth + 1,
            ) {
                field_size = std::cmp::max(layout.0, 1);
                field_align = if pack > 0 {
                    std::cmp::min(layout.1, pack)
                } else {
                    layout.1
                };
            }

            max_align = std::cmp::max(max_align, field_align);
            measured = std::cmp::max(measured, rel + field_size);
        }

        if measured <= 0 {
            return struct_layout
                .as_ref()
                .filter(|layout| layout.size > 0)
                .map(|layout| layout.size);
        }

        let aligned = Self::align_up(measured, max_align);
        Some(match &struct_layout {
            Some(layout) if layout.size > 0 && layout.size > aligned => layout.size,
            _ => aligned,
        })
    }

    fn enum_underlying_size(facts: &FactDb, ty: &TypeDefinition, pointer_size: i32) -> Option<i32> {
        for field in Self::instance_fields(facts, ty) {
            let Some(type_index) = field.type_index else {
                continue;
            };
            let Some(model) = facts.type_models().get(&type_index) else {
                continue;
            };
            let Some(primitive) = Self::primitive(model.value.kind, pointer_size) else {
                continue;
            };

            return Some(primitive.0);
        }

        Some(4)
    }

    fn measure_sequential_layout(
        facts: &FactDb,
        type_definition_index: i32,
        depth: i32,
        generic_arguments: &[i32],
    ) -> Option<(i32, i32)> {
        ValueTypeAbiLayout::try_measure_sequential_layout(
            facts,
            type_definition_index,
            depth,
            false,
            generic_arguments,
        )
    }

    fn primitive(kind: u8, pointer_size: i32) -> Option<(i32, i32)> {
        match kind {
            BOOLEAN_KIND | INT8_KIND | UINT8_KIND => Some((1, 1)),
            CHAR_KIND | INT16_KIND | UINT16_KIND => Some((2, 2)),
            INT32_KIND | UINT32_KIND | FLOAT32_KIND => Some((4, 4)),
            INT64_KIND | UINT64_KIND | FLOAT64_KIND => Some((8, 8)),
            TYPED_BY_REF_KIND => Some((pointer_size * 3, pointer_size)),
            STRING_KIND
            | POINTER_KIND
            | BY_REF_KIND
            | CLASS_KIND
            | VAR_KIND
            | ARRAY_KIND
            | INT_PTR_KIND
            | UINT_PTR_KIND
            | FUNCTION_POINTER_KIND
            | OBJECT_KIND
            | SZ_ARRAY_KIND
            | M_VAR_KIND => Some((pointer_size, pointer_size)),
            _ => None,
        }
    }

    fn alignment_of(size: i32, pointer_size: i32) -> i32 {
        if size <= 1 {
            1
        } else if size <= 2 {
            2
        } else if size <= 4 {
            4
        } else {
            std::cmp::min(8, pointer_size)
        }
    }

    fn align_up(value: i32, alignment: i32) -> i32 {
        if alignment <= 1 {
            value
        } else {
            (value + alignment - 1) / alignment * alignment
        }
    }
}
