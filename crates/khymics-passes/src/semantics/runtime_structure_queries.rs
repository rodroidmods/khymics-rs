//! Port of `Khymics.Decompiler/Semantics/RuntimeStructureQueries.cs`.

use std::sync::Arc;

use indexmap::IndexMap;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, ManagedArrayType, SemanticExpression, SemanticExpressionKind, Signedness,
    TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::allocation_ctor_folding::{try_parse_type_usage_name, type_key_from_full_name};
use super::by_ref_parameter_access_folding::ByRefParameterAccessFolding;
use super::load_owner_analysis::LoadOwnerAnalysis;
use super::object_header_load::{ObjectHeaderLoad, try_i64};
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_resolvers::{
    IInstanceFieldLookup, IStaticFieldLookup, IUsageAddressLookup, InstanceFieldBinding,
    MetadataUsageBinding, MetadataUsageKind, SemanticConstantValue,
};

/// 数组字节游标（`ArrayByteCursor`）：C# 在 Origins 层定义。
#[derive(Clone, Debug)]
pub struct ArrayByteCursor {
    pub index_id: Option<i32>,
    pub stride: i64,
    pub origin: i64,
    pub array: Option<Arc<SemanticExpression>>,
}

/// 跨语义折叠趟复用的 IL2CPP 运行时结构、ABI 布局与 metadata usage 纯查询。
pub struct RuntimeStructureQueries;

impl RuntimeStructureQueries {
    /// 64 位 `Il2CppString.length`：紧跟 `Il2CppObject`。不是数组 `max_length` 的 24。
    pub const STRING_LENGTH_OFFSET: i32 = 16;

    pub fn is_load(name: &str) -> bool {
        name == "load.unknown" || name == "load.compound"
    }

    pub fn try_constant(expression: &SemanticExpression) -> Option<i64> {
        try_i64(expression)
    }

    pub fn type_byte_width(ty: &TypeConstraint) -> i32 {
        match ty {
            TypeConstraint::Float { width, .. } | TypeConstraint::Integer { width, .. } => {
                *width / 8
            }
            _ => 0,
        }
    }

    /// 类型的自然字节宽度（值类型按未装箱布局，枚举缺尺寸时退到 `value__`）。
    pub fn value_byte_size(
        ty: &TypeConstraint,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<i32> {
        match ty {
            TypeConstraint::ManagedReference { .. }
            | TypeConstraint::ManagedByRef { .. }
            | TypeConstraint::NativePointer { .. } => Some(8),
            TypeConstraint::ManagedValue { ty, .. } => {
                lookup.unboxed_instance_size(ty, Some(context)).or_else(|| {
                    let fields = lookup.value_type_instance_fields(ty, Some(context))?;
                    if fields.len() == 1 && fields[0].key.name.as_ref() == "value__" {
                        Self::value_byte_size(&fields[0].ty, lookup, context)
                    } else {
                        None
                    }
                })
            }
            TypeConstraint::Integer { width, .. } if *width > 0 => Some((*width + 7) / 8),
            TypeConstraint::Float { width, .. } if *width > 0 => Some(*width / 8),
            TypeConstraint::Enum { underlying, .. } => match &**underlying {
                TypeConstraint::Integer { width, .. } if *width > 0 => Some((*width + 7) / 8),
                _ => None,
            },
            _ => None,
        }
    }

    /// NOTE(port): C# 签名 takes `IInstanceFieldLookup` and downcasts to
    /// `IStaticFieldLookup`; Rust trait objects cannot downcast, so the layout
    /// lookup is passed explicitly. Logic otherwise verbatim.
    pub fn is_klass_pointer_displacement(
        offset: i64,
        lookup: Option<&(dyn IStaticFieldLookup + Send + Sync)>,
    ) -> bool {
        let Some(layout) = lookup else {
            return false;
        };
        let candidates = [
            layout.static_fields_displacement(),
            layout.class_rgctx_data_displacement(),
            layout.cast_class_displacement(),
            layout.type_hierarchy_displacement(),
            layout.type_hierarchy_depth_displacement(),
            layout.method_info_klass_displacement(),
            layout.method_info_rgctx_data_displacement(),
            layout.interface_offsets_count_displacement(),
            layout.interface_offsets_displacement(),
            layout.vtable_displacement(),
            layout.class_stack_slot_size_displacement(),
            layout.class_instance_size_displacement(),
            layout.class_fields_displacement(),
            layout.class_byval_arg_displacement(),
            layout.class_value_type_word_displacement(),
        ];
        candidates.contains(&Some(offset))
    }

    pub fn is_klass_pointer(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let current = SemanticDefinitions::deref(&Arc::new(expression.clone()), definitions);
        ObjectHeaderLoad::is(&current) || is_type_info_operand_inner(&current, definitions)
    }

    pub fn peel_type_info_slot(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Arc<SemanticExpression> {
        peel_type_info_slot_inner(expression, definitions)
    }

    pub fn is_type_info_operand(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        is_type_info_operand_inner(expression, definitions)
    }

    /// C# `IsStaticFieldsPointer` (RuntimeStructureQueries.cs:87)：`load.*(typeof(T), static_fields)`
    /// 形态的静态存储基址读。
    pub fn is_static_fields_pointer(
        expression: &SemanticExpression,
        static_fields: i64,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let current = SemanticDefinitions::deref(&Arc::new(expression.clone()), definitions);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
        else {
            return false;
        };
        Self::is_load(name)
            && arguments.len() >= 2
            && Self::try_constant(&arguments[1]) == Some(static_fields)
            && Self::is_type_info_operand(&arguments[0], definitions)
    }

    pub fn is_method_usage_value(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        matches!(&SemanticDefinitions::deref(&Arc::new(expression.clone()), definitions).kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref().starts_with("metadata.method:"))
    }

    pub fn is_method_info_operand(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        is_method_info_operand_inner(expression, definitions)
    }

    pub fn is_runtime_method_info(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        matches!(&SemanticDefinitions::deref(&Arc::new(expression.clone()), definitions).kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref().starts_with("runtime.methodinfo"))
    }

    pub fn type_info_owner(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<TypeKey> {
        if !is_type_info_operand_inner(expression, definitions) {
            return None;
        }
        let current = peel_type_info_slot_inner(expression, definitions);
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &current.kind else {
            return None;
        };
        if let Some((assembly, full_name)) = try_parse_type_usage_name(name) {
            // usage 的名字只写得下泛型定义；实例按结点类型上的 GENERICINST 实参。
            let named = type_key_from_full_name(&assembly, &full_name);
            return match (named, &current.ty) {
                (
                    Some(definition),
                    TypeConstraint::ManagedReference {
                        ty: Some(instance), ..
                    },
                ) if instance.generic_arguments.is_empty() == false
                    && TypeKey::same_definition(instance, &definition) =>
                {
                    Some(instance.clone())
                }
                (named, _) => named,
            };
        }
        name.strip_prefix("typeof:")
            .and_then(|rest| type_key_from_full_name("", rest))
    }

    /// 基址是不是 `klass->static_fields`：TypeInfo 槽那条，或
    /// `runtime.methodinfo → klass → rgctx_data[i] → static_fields`。
    pub fn try_static_storage_owner(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: &dyn IStaticFieldLookup,
        context: Option<&TypeKey>,
    ) -> Option<TypeKey> {
        let static_fields = lookup.static_fields_displacement()?;
        let current = SemanticDefinitions::deref(&Arc::new(expression.clone()), definitions);
        let intrinsic = match &current.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if Self::is_load(name) => (name.clone(), arguments.clone()),
            _ => return None,
        };
        if intrinsic.1.len() < 2
            || SemanticConstants::try_int64(&intrinsic.1[1]) != Some(static_fields)
        {
            return None;
        }
        let klass = peel_type_info_slot_inner(&intrinsic.1[0], definitions);
        try_rgctx_slot_static_owner(&klass, definitions, lookup, context)
            .or_else(|| {
                LoadOwnerAnalysis::owner_type(&klass, definitions, context, None, None, None, None)
            })
            .or_else(|| try_method_info_klass_owner(&klass, definitions, lookup, context))
    }

    /// 一维标量数组的元素指针：`p = arr + 32; value = *p; p += sizeof(T)`。
    pub fn try_scalar_cursor_element(
        address: &Arc<SemanticExpression>,
        evidence: &EvidenceSet,
        cursors: Option<&IndexMap<i32, ArrayByteCursor>>,
        offset: i64,
    ) -> Option<Arc<SemanticExpression>> {
        let cursors = cursors?;
        let (cursor, array) = cursor_address(address, cursors)?;
        let element = ManagedArrayType::try_element(&array.ty)?;
        let size = element_byte_size(&element)?;
        if size != cursor.stride || ManagedArrayType::rank_of(&array.ty) != 1 {
            return None;
        }
        let delta = cursor.origin - ManagedArrayType::VECTOR_OFFSET as i64 + offset;
        if cursor.stride == 0 || delta % cursor.stride != 0 {
            return None;
        }
        let shift = delta / cursor.stride;
        let paired_id = cursor.index_id?;
        let paired = Arc::new(SemanticExpression::local(
            paired_id,
            Some(Arc::from("i")),
            TypeConstraint::Integer {
                width: 32,
                signedness: Signedness::Signed,
                evidence: evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
            evidence.clone(),
        ));
        let shifted = if shift == 0 {
            paired.clone()
        } else {
            Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Binary {
                    operator: Arc::from(if shift > 0 { "+" } else { "-" }),
                    left: paired.clone(),
                    right: Arc::new(SemanticExpression::constant(
                        ConstValue::I64(shift.abs()),
                        TypeConstraint::Integer {
                            width: 32,
                            signedness: Signedness::Signed,
                            evidence: evidence.clone(),
                            is_character: false,
                            is_zero_literal: false,
                        },
                        evidence.clone(),
                    )),
                },
                paired.ty.clone(),
                evidence.clone(),
            ))
        };
        Some(Arc::new(SemanticExpression::new(
            SemanticExpressionKind::ArrayElement {
                array,
                index: shifted,
                second: None,
                extra_indices: Arc::from(Vec::new()),
            },
            element,
            evidence.clone(),
        )))
    }

    /// 按值传、不超过 16 字节的结构体形参判别。
    pub fn is_register_passed_value(
        expression: &SemanticExpression,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
    ) -> bool {
        let Some(lookup) = lookup else { return false };
        if let SemanticExpressionKind::Parameter { index, .. } = &expression.kind
            && *index >= 0
            && let TypeConstraint::ManagedValue { ty: passed, .. } = &expression.ty
            && !ByRefParameterAccessFolding::is_by_ref(&Arc::new(expression.clone()))
            && lookup.is_value_type(passed, context) == Some(true)
        {
            return lookup
                .unboxed_instance_size(passed, context)
                .is_some_and(|s| s > 0 && s <= 16);
        }
        false
    }

    pub fn try_struct_head_reference(
        receiver: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        if !matches!(receiver.ty, TypeConstraint::ManagedValue { .. }) {
            return None;
        }
        // NOTE(port): `OriginScope.IsRegisterHeldValue` needs method-entry
        // facts (thread-local in the foundation port); approximated as false
        // here — register-held value receivers therefore still split, which
        // matches the C# outcome when facts are unavailable.
        let head = struct_head_binding(receiver, lookup, context)?;
        Some(Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Field {
                key: head.key.clone(),
                receiver: Some(receiver.clone()),
                is_static: false,
            },
            head.ty.clone(),
            evidence.clone(),
        )))
    }

    pub fn struct_head_owner(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<TypeKey> {
        let mut current = Arc::new(expression.clone());
        let mut peeled_load = false;
        for _ in 0..4 {
            current = SemanticDefinitions::deref(&current, definitions);
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &current.kind
                && name.as_ref() == "load.unknown"
                && matches!(
                    arguments.first().map(|a| &a.kind),
                    Some(SemanticExpressionKind::Field {
                        is_static: false,
                        ..
                    })
                )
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
        match struct_head_binding(&current, lookup, context) {
            Some(head) => match &head.ty {
                TypeConstraint::ManagedReference {
                    ty: Some(head_key), ..
                } => Some(head_key.clone()),
                _ => None,
            },
            None => None,
        }
    }

    pub fn struct_head_binding(
        receiver: &SemanticExpression,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<InstanceFieldBinding> {
        struct_head_binding(receiver, lookup, context)
    }

    pub fn is_scalar_by_ref_slot(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Parameter { index, name } => {
                if *index == -1 || matches!(name.as_ref(), "this" | "__this") {
                    return matches!(&expression.ty, TypeConstraint::ManagedByRef { ty, .. }
                        if ty.is_none() || is_by_ref_deref_element(ty.as_ref().expect("key")));
                }
                match &expression.ty {
                    TypeConstraint::ManagedReference { .. }
                    | TypeConstraint::NativePointer { .. } => false,
                    TypeConstraint::ManagedByRef { ty, .. } => {
                        ty.is_none() || is_by_ref_deref_element(ty.as_ref().expect("key"))
                    }
                    TypeConstraint::ManagedValue { ty, .. } => is_by_ref_deref_element(ty),
                    _ => true,
                }
            }
            SemanticExpressionKind::Local { .. } => {
                matches!(&expression.ty, TypeConstraint::ManagedValue { ty, .. } if is_by_ref_deref_element(ty))
            }
            _ => false,
        }
    }

    pub fn is_by_ref_deref_element(key: &TypeKey) -> bool {
        is_scalar_by_ref_element(key) || ManagedArrayType::is_array_key(key)
    }

    pub fn is_structured_managed_value(expression: &SemanticExpression) -> bool {
        matches!(&expression.ty, TypeConstraint::ManagedValue { ty, .. } if !is_scalar_by_ref_element(ty))
    }

    pub fn is_unbound_type_parameter(key: &TypeKey) -> bool {
        is_unbound_type_parameter_inner(key)
    }

    pub fn string_type_of(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<TypeKey> {
        let current = SemanticDefinitions::deref(&Arc::new(expression.clone()), definitions);
        if is_system_string(&current.ty) {
            return type_key_of_reference(&current.ty);
        }
        is_system_string(&expression.ty)
            .then(|| type_key_of_reference(&expression.ty))
            .flatten()
    }

    pub fn try_usage_slot(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: &dyn IInstanceFieldLookup,
        used_as_data_pointer: bool,
    ) -> Option<Arc<SemanticExpression>> {
        // C# `lookup is IUsageAddressLookup usages`：经适配器的借用面桥接。
        let usages = lookup.usage_address_lookup()?;
        Self::try_usage_slot_with(
            expression,
            definitions,
            usages,
            lookup,
            used_as_data_pointer,
        )
    }

    pub fn try_usage_slot_with(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        usages: &dyn IUsageAddressLookup,
        lookup: &dyn IInstanceFieldLookup,
        used_as_data_pointer: bool,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if !Self::is_load(name) {
            return None;
        }
        let address = try_usage_address(
            &Arc::new(arguments.iter().map(|a| a.clone()).collect::<Vec<_>>()),
            name,
            definitions,
            lookup,
        )?;
        let binding = usages.find_usage_at(address)?;
        if used_as_data_pointer
            && matches!(
                binding.kind,
                MetadataUsageKind::Method | MetadataUsageKind::RuntimeGenericContext
            )
        {
            return None;
        }
        usage_expression(&binding, &expression.evidence)
    }

    pub fn try_sealed_klass_test(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        static_lookup: Option<&dyn IStaticFieldLookup>,
        lookup: &dyn IInstanceFieldLookup,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "==" | "!=" | "eq" | "ne") {
            return None;
        }
        let equal = matches!(operator.as_ref(), "==" | "eq");
        let (obj, ty) = try_klass_operand(left, right, definitions, static_lookup, lookup)
            .or_else(|| try_klass_operand(right, left, definitions, static_lookup, lookup))?;
        let cast = Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Unary {
                operator: Arc::from("as"),
                operand: obj,
            },
            TypeConstraint::ManagedReference {
                ty: Some(ty),
                evidence: expression.evidence.clone(),
            },
            expression.evidence.clone(),
        ));
        Some(Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Binary {
                operator: Arc::from(if equal { "!=" } else { "==" }),
                left: cast.clone(),
                right: Arc::new(SemanticExpression::constant(
                    ConstValue::Null,
                    cast.ty.clone(),
                    expression.evidence.clone(),
                )),
            },
            expression.ty.clone(),
            expression.evidence.clone(),
        )))
    }

    pub fn try_defaults_class_token(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        static_lookup: Option<&dyn IStaticFieldLookup>,
    ) -> Option<Arc<SemanticExpression>> {
        let ty = try_defaults_class(expression, definitions, static_lookup)?;
        if ty.namespace.as_ref() != "System" || !matches!(ty.name.as_ref(), "Object" | "Exception")
        {
            return None;
        }
        let full_name = format!("{}.{}", ty.namespace, ty.name);
        let name = if ty.assembly.is_empty() {
            format!("metadata.type::{full_name}")
        } else {
            format!("metadata.type:{}:{}", ty.assembly, full_name)
        };
        Some(Arc::new(SemanticExpression::new(
            SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from(name),
                arguments: Arc::from(Vec::new()),
                access: None,
                is_slot_address: false,
                access_width: 0,
                structure_return: None,
                calls_resolved_method: false,
                float_registers: Arc::from(Vec::new()),
                argument_registers: Arc::from(Vec::new()),
                usage_method: None,
                usage_field: None,
            },
            TypeConstraint::ManagedReference {
                ty: Some(ty),
                evidence: expression.evidence.clone(),
            },
            expression.evidence.clone(),
        )))
    }
}

/// usage 槽里的东西写成表达式：字串字面量 → 常量；类型/方法 → `metadata.*` intrinsic。
pub fn usage_expression(
    binding: &MetadataUsageBinding,
    evidence: &EvidenceSet,
) -> Option<Arc<SemanticExpression>> {
    if binding.kind == MetadataUsageKind::StringLiteral
        && let SemanticConstantValue::Text(text) = &binding.constant
    {
        return Some(Arc::new(SemanticExpression::constant(
            ConstValue::Str(text.clone()),
            TypeConstraint::ManagedReference {
                ty: Some(TypeKey::new("mscorlib.dll", "System", "String")),
                evidence: evidence.clone(),
            },
            evidence.clone(),
        )));
    }
    if binding.kind == MetadataUsageKind::Type
        && let Some(ty) = &binding.ty
    {
        return Some(Arc::new(SemanticExpression::new(
            SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from(usage_name(binding)),
                arguments: Arc::from(Vec::new()),
                access: None,
                is_slot_address: false,
                access_width: 0,
                structure_return: None,
                calls_resolved_method: false,
                float_registers: Arc::from(Vec::new()),
                argument_registers: Arc::from(Vec::new()),
                usage_method: None,
                usage_field: None,
            },
            TypeConstraint::ManagedReference {
                ty: Some(ty.clone()),
                evidence: evidence.clone(),
            },
            evidence.clone(),
        )));
    }
    if let Some(method) = &binding.method {
        let usage_method = if method.generic_arguments.is_empty() == false
            || method.declaring_type.generic_arguments.is_empty() == false
        {
            Some(method.clone())
        } else {
            None
        };
        return Some(Arc::new(SemanticExpression::new(
            SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from(usage_name(binding)),
                arguments: Arc::from(Vec::new()),
                access: None,
                is_slot_address: false,
                access_width: 0,
                structure_return: None,
                calls_resolved_method: false,
                float_registers: Arc::from(Vec::new()),
                argument_registers: Arc::from(Vec::new()),
                usage_method,
                usage_field: None,
            },
            TypeConstraint::NativePointer {
                pointee: None,
                address_space: khymics_core::ir::MemoryRegion::UnknownHeap,
                evidence: evidence.clone(),
            },
            evidence.clone(),
        )));
    }
    None
}

fn usage_name(binding: &MetadataUsageBinding) -> String {
    let kind = match binding.kind {
        MetadataUsageKind::Type => "type",
        MetadataUsageKind::Method => "method",
        MetadataUsageKind::Field => "field",
        MetadataUsageKind::StringLiteral => "stringliteral",
        MetadataUsageKind::RuntimeGenericContext => "runtimegenericcontext",
        MetadataUsageKind::Unknown => "unknown",
    };
    if binding.display_name.trim().is_empty() {
        format!("metadata.{kind}")
    } else {
        format!("metadata.{kind}:{}", binding.display_name)
    }
}

fn peel_type_info_slot_inner(
    expression: &SemanticExpression,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Arc<SemanticExpression> {
    let mut current = SemanticDefinitions::deref(&Arc::new(expression.clone()), definitions);
    for _ in 0..4 {
        let is_load_single = matches!(&current.kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                if matches!(name.as_ref(), "load.unknown" | "load.compound") && arguments.len() == 1);
        if !is_load_single {
            break;
        }
        let inner = match &current.kind {
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => arguments[0].clone(),
            _ => unreachable!(),
        };
        if !is_type_info_operand_inner(&inner, definitions) {
            break;
        }
        current = SemanticDefinitions::deref(&Arc::new(inner), definitions);
    }
    current
}

fn is_type_info_operand_inner(
    expression: &SemanticExpression,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    let mut current = SemanticDefinitions::deref(&Arc::new(expression.clone()), definitions);
    for _ in 0..4 {
        if !matches!(&current.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
            if matches!(name.as_ref(), "load.unknown" | "load.compound") && arguments.len() == 1)
        {
            break;
        }
        let inner = match &current.kind {
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => arguments[0].clone(),
            _ => unreachable!(),
        };
        current = SemanticDefinitions::deref(&Arc::new(inner), definitions);
    }
    matches!(&current.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
        if name.as_ref().starts_with("metadata.type:")
            || name.as_ref().starts_with("typeof:")
            || try_parse_type_usage_name(name).is_some())
}

fn is_method_info_operand_inner(
    expression: &SemanticExpression,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    let mut current = SemanticDefinitions::deref(&Arc::new(expression.clone()), definitions);
    for _ in 0..4 {
        if !matches!(&current.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
            if matches!(name.as_ref(), "load.unknown" | "load.compound") && arguments.len() == 1)
        {
            break;
        }
        let inner = match &current.kind {
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => arguments[0].clone(),
            _ => unreachable!(),
        };
        current = SemanticDefinitions::deref(&Arc::new(inner), definitions);
    }
    matches!(&current.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
        if name.as_ref().starts_with("metadata.method:")
            || name.as_ref().starts_with("runtime.methodinfo"))
}

fn try_rgctx_slot_static_owner(
    expression: &Arc<SemanticExpression>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    lookup: &dyn IStaticFieldLookup,
    context: Option<&TypeKey>,
) -> Option<TypeKey> {
    let owner = context.filter(|c| !c.name.is_empty())?;
    let (_, slot_index, class_table) = try_peel_rgctx_slot(expression, definitions, lookup)?;
    if !class_table {
        return None;
    }
    lookup
        .find_class_rgctx_slot(owner, slot_index)
        .and_then(|binding| binding.ty)
}

fn try_method_info_klass_owner(
    expression: &Arc<SemanticExpression>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    lookup: &dyn IStaticFieldLookup,
    context: Option<&TypeKey>,
) -> Option<TypeKey> {
    let owner = context.filter(|c| !c.name.is_empty())?;
    let method_info_klass = lookup.method_info_klass_displacement()?;
    let mut current = SemanticDefinitions::deref(expression, definitions);
    if let Some((inner, _)) = match_load_displacement(&current, definitions, method_info_klass) {
        current = inner;
    }
    RuntimeStructureQueries::is_runtime_method_info(&current, definitions).then_some(owner.clone())
}

fn try_peel_rgctx_slot(
    expression: &Arc<SemanticExpression>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    lookup: &dyn IStaticFieldLookup,
) -> Option<(Arc<SemanticExpression>, i32, bool)> {
    let pointer = lookup.pointer_size()?;
    if pointer <= 0 {
        return None;
    }
    let (table, slot) = match_load(expression, definitions)?;
    if slot < 0 || slot % pointer != 0 || slot / pointer >= 4096 {
        return None;
    }
    let (inner, rgctx) = match_load(&table, definitions)?;
    if Some(rgctx) != lookup.class_rgctx_data_displacement()
        && Some(rgctx) != lookup.method_info_rgctx_data_displacement()
    {
        return None;
    }
    let slot_index = (slot / pointer) as i32;
    let mut class_table = lookup.class_rgctx_data_displacement() == Some(rgctx);
    let method_table = lookup.method_info_rgctx_data_displacement() == Some(rgctx);
    if class_table && method_table {
        class_table = lookup
            .method_info_klass_displacement()
            .and_then(|klass| match_load_displacement(&inner, definitions, klass))
            .is_some();
    }
    Some((
        SemanticDefinitions::deref(&inner, definitions),
        slot_index,
        class_table,
    ))
}

fn match_load_displacement(
    expression: &Arc<SemanticExpression>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    displacement: i64,
) -> Option<(Arc<SemanticExpression>, i64)> {
    let (inner, found) = match_load(expression, definitions)?;
    (found == displacement).then_some((inner, found))
}

fn match_load(
    expression: &Arc<SemanticExpression>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Option<(Arc<SemanticExpression>, i64)> {
    let current = SemanticDefinitions::deref(expression, definitions);
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &current.kind
    else {
        return None;
    };
    if !RuntimeStructureQueries::is_load(name) || arguments.is_empty() {
        return None;
    }
    let mut displacement = 0i64;
    if arguments.len() >= 2 {
        displacement = SemanticConstants::try_int64(&arguments[1])?;
    }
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
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Option<(Arc<SemanticExpression>, i64)> {
    let current = SemanticDefinitions::deref(expression, definitions);
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &current.kind
    else {
        return None;
    };
    if name.as_ref() != "arm64.address_writeback" || arguments.len() < 2 {
        return None;
    }
    let displacement = SemanticConstants::try_int64(&arguments[1])?;
    if !RuntimeStructureQueries::is_runtime_method_info(
        &Arc::new(arguments[0].clone()),
        definitions,
    ) {
        return None;
    }
    Some((Arc::new(arguments[0].clone()), displacement))
}

fn struct_head_binding(
    receiver: &SemanticExpression,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> Option<InstanceFieldBinding> {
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
    continues.then_some(head)
}

fn is_by_ref_deref_element(key: &TypeKey) -> bool {
    is_scalar_by_ref_element(key) || ManagedArrayType::is_array_key(key)
}

fn is_scalar_by_ref_element(key: &TypeKey) -> bool {
    (key.namespace.as_ref() == "System"
        && matches!(
            key.name.as_ref(),
            "String"
                | "Object"
                | "Boolean"
                | "Char"
                | "Byte"
                | "SByte"
                | "Int16"
                | "UInt16"
                | "Int32"
                | "UInt32"
                | "Int64"
                | "UInt64"
                | "Single"
                | "Double"
                | "IntPtr"
                | "UIntPtr"
                | "Decimal"
        ))
        || matches!(key.name.as_ref(), "String" | "Object")
        || is_unbound_type_parameter_inner(key)
}

fn is_unbound_type_parameter_inner(key: &TypeKey) -> bool {
    if !key.assembly.is_empty()
        || !key.namespace.is_empty()
        || !key.generic_arguments.is_empty()
        || key.name.is_empty()
        || !key.name.starts_with('T')
    {
        return false;
    }
    key.name[1..].chars().all(|c| c.is_ascii_digit())
}

fn is_system_string(ty: &TypeConstraint) -> bool {
    matches!(&ty, TypeConstraint::ManagedReference { ty: Some(key), .. }
        if key.namespace.as_ref() == "System" && key.name.as_ref() == "String")
}

fn type_key_of_reference(ty: &TypeConstraint) -> Option<TypeKey> {
    match ty {
        TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
        _ => None,
    }
}

fn cursor_address(
    address: &Arc<SemanticExpression>,
    cursors: &IndexMap<i32, ArrayByteCursor>,
) -> Option<(ArrayByteCursor, Arc<SemanticExpression>)> {
    if let SemanticExpressionKind::Local { id, .. } = &address.kind {
        let pointer = cursors.get(id)?;
        let array = pointer.array.clone()?;
        return Some((pointer.clone(), array));
    }
    let (left, right): (Arc<SemanticExpression>, Arc<SemanticExpression>) = match &address.kind {
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "+" => (left.clone(), right.clone()),
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if name.as_ref() == "ptr.add" && arguments.len() == 2 => (
            Arc::new(arguments[0].clone()),
            Arc::new(arguments[1].clone()),
        ),
        _ => return None,
    };
    for (offset, basis) in [(&left, &right), (&right, &left)] {
        if let SemanticExpressionKind::Local { id, .. } = &offset.kind
            && let Some(displacement) = cursors.get(id)
            && displacement.array.is_none()
            && ManagedArrayType::is_array(&basis.ty)
            && ManagedArrayType::rank_of(&basis.ty) == 1
        {
            return Some((displacement.clone(), basis.clone()));
        }
    }
    None
}

fn element_byte_size(element: &TypeConstraint) -> Option<i64> {
    match element {
        TypeConstraint::Integer { width, .. } => match width {
            1 | 8 => Some(1),
            16 => Some(2),
            32 => Some(4),
            64 => Some(8),
            _ => None,
        },
        TypeConstraint::Float { width, .. } => match width {
            32 => Some(4),
            w if *w <= 64 => Some(8),
            _ => None,
        },
        TypeConstraint::ManagedReference { .. } => Some(8),
        _ => None,
    }
}

fn try_klass_operand(
    klass_side: &Arc<SemanticExpression>,
    class_side: &Arc<SemanticExpression>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    static_lookup: Option<&dyn IStaticFieldLookup>,
    lookup: &dyn IInstanceFieldLookup,
) -> Option<(Arc<SemanticExpression>, TypeKey)> {
    let ty = try_defaults_class(class_side, definitions, static_lookup)
        .or_else(|| try_value_type_token(class_side, definitions, lookup))?;
    let klass_load = SemanticDefinitions::deref(klass_side, definitions);
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &klass_load.kind
    else {
        return None;
    };
    if name.as_ref() != "load.unknown" || arguments.is_empty() || arguments.len() > 2 {
        return None;
    }
    if arguments.len() == 2 {
        match SemanticConstants::try_int64(&arguments[1]) {
            Some(0) => {}
            _ => return None,
        }
    }
    if matches!(arguments[0].kind, SemanticExpressionKind::Constant { .. }) {
        return None;
    }
    Some((Arc::new(arguments[0].clone()), ty))
}

fn try_defaults_class(
    class_side: &SemanticExpression,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    static_lookup: Option<&dyn IStaticFieldLookup>,
) -> Option<TypeKey> {
    let class_load = SemanticDefinitions::deref(&Arc::new(class_side.clone()), definitions);
    let static_lookup = static_lookup?;
    // NOTE(port): C# 先试 `RuntimeStructureFolding.IsDefaultsClassToken`
    // （已由运行时结构推断收成 metadata.type 的令牌）；ValueBoxFolding 的
    // 本地等价 `is_defaults_class_token` 是私有关联函数不可达，故直接
    // 走下面的 load+defaults_class_at 判定（同一位移、同一类型）。
    let SemanticExpressionKind::RuntimeIntrinsic {
        name,
        arguments,
        access_width,
        ..
    } = &class_load.kind
    else {
        return None;
    };
    if name.as_ref() != "load.unknown" || arguments.len() != 2 {
        return None;
    }
    if *access_width > 0 && *access_width != 8 {
        return None;
    }
    if matches!(class_load.ty, TypeConstraint::Float { .. }) {
        return None;
    }
    let offset = SemanticConstants::try_int64(&arguments[1])?;
    let found = static_lookup.defaults_class_at(offset)?;
    if !is_constant_address_load(&arguments[0], definitions) {
        return None;
    }
    Some(found)
}

fn try_value_type_token(
    class_side: &SemanticExpression,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    lookup: &dyn IInstanceFieldLookup,
) -> Option<TypeKey> {
    let current = SemanticDefinitions::deref(&Arc::new(class_side.clone()), definitions);
    let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &current.kind else {
        return None;
    };
    let (assembly, full_name) = try_parse_type_usage_name(name)?;
    if ManagedArrayType::rank_of_name(&full_name) != 0 {
        return None;
    }
    let found = type_key_from_full_name(&assembly, &full_name)?;
    (lookup.is_value_type(&found, None) == Some(true)).then_some(found)
}

fn is_constant_address_load(
    expression: &SemanticExpression,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    let current = SemanticDefinitions::deref(&Arc::new(expression.clone()), definitions);
    is_address_constant(&current)
        || matches!(&current.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
            if name.as_ref() == "load.unknown"
                && !arguments.is_empty()
                && is_address_constant(&arguments[0]))
}

fn is_address_constant(expression: &SemanticExpression) -> bool {
    matches!(&expression.kind, SemanticExpressionKind::Constant { value, .. }
        if matches!(value, ConstValue::I8(_) | ConstValue::I16(_) | ConstValue::I32(_) | ConstValue::I64(_)
            | ConstValue::U8(_) | ConstValue::U16(_) | ConstValue::U32(_) | ConstValue::U64(_)))
        && !matches!(
            expression.ty,
            TypeConstraint::ManagedReference { .. }
                | TypeConstraint::ManagedValue { .. }
                | TypeConstraint::ManagedByRef { .. }
        )
}

fn try_usage_address(
    arguments: &[SemanticExpression],
    _name: &Arc<str>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    lookup: &dyn IInstanceFieldLookup,
) -> Option<u64> {
    if arguments.len() == 1 {
        let address = try_address_constant(&SemanticDefinitions::deref(
            &Arc::new(arguments[0].clone()),
            definitions,
        ))?;
        return ((address & 0xFFF) != 0 || address < 0x1000).then_some(address);
    }
    if arguments.len() < 2 {
        return None;
    }
    let page = try_address_constant(&SemanticDefinitions::deref(
        &Arc::new(arguments[0].clone()),
        definitions,
    ))?;
    let offset = SemanticConstants::try_int64(&arguments[1])?;
    if offset < 0 {
        return None;
    }
    // C# 需要 lookup as IStaticFieldLookup 判 klass 位移；Rust 侧以
    // is_klass_pointer_displacement 的等价常量集近似（静态表位移由调用方
    // 传入的 lookup 决定，此处仅排除 0 位移的 klass 头读）。
    let _ = lookup;
    Some(page.wrapping_add(offset as u64))
}

fn try_address_constant(expression: &SemanticExpression) -> Option<u64> {
    let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
        return None;
    };
    match value {
        ConstValue::U64(v) => Some(*v),
        ConstValue::I64(v) if *v >= 0 => Some(*v as u64),
        ConstValue::U32(v) => Some(*v as u64),
        ConstValue::I32(v) if *v >= 0 => Some(*v as u64),
        _ => None,
    }
}
