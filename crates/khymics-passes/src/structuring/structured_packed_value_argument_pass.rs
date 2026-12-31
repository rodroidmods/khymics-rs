//! Port of `Khymics.Decompiler/Structuring/StructuredPackedValueArgumentPass.cs` (189 lines):
//! 拼进一个寄存器的值类型实参按布局拆成对象初始化器。

use std::collections::HashMap;
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{ConstValue, SemanticExpression, SemanticExpressionKind, TypeConstraint};
use khymics_core::model::{FieldKey, TypeKey};

use crate::semantics::semantic_constants::SemanticConstants;
use crate::semantics::semantic_resolvers::{IInstanceFieldLookup, ValueTypeField};
use crate::semantics::wide_access_evidence::WideAccessEvidence;

use super::structured_ast::StructuredStatement;
use super::structured_expression_map::StructuredExpressionMap;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredPackedValueArgumentPass : IStructuredResugaringPass`。
pub struct StructuredPackedValueArgumentPass;

impl Default for StructuredPackedValueArgumentPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredPackedValueArgumentPass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredPackedValueArgumentPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let Some(lookup) = context.field_lookup.as_ref() else {
            return body;
        };
        let caller = context.semantic.method.declaring_type.clone();
        let lookup_ref: &dyn IInstanceFieldLookup = lookup.as_ref();
        Box::new(StructuredExpressionMap::map(
            &body,
            &|node: Arc<SemanticExpression>| {
                let arguments_of = |arguments: &[SemanticExpression],
                                    types: &[TypeConstraint]|
                 -> Option<Arc<[SemanticExpression]>> {
                    if types.is_empty() {
                        return None;
                    }
                    let mut result: Vec<SemanticExpression> = arguments.to_vec();
                    let mut changed = false;
                    for index in 0..arguments.len().min(types.len()) {
                        // 基元类型（System.Int32 的 m_value）的值就是寄存器里的数，不按布局拆。
                        if let TypeConstraint::ManagedValue { ty: primitive, .. } = &types[index]
                            && primitive.namespace.as_ref() == "System"
                            && is_primitive(&primitive.name)
                        {
                            continue;
                        }
                        let replaced = if let TypeConstraint::ManagedValue { ty: type_key, .. } =
                            &types[index]
                            && matches!(&arguments[index].kind, SemanticExpressionKind::Binary { operator, .. } if matches!(operator.as_ref(), "|" | "+"))
                        {
                            built(
                                &arguments[index],
                                type_key,
                                &types[index],
                                lookup_ref,
                                &caller,
                            )
                        } else {
                            None
                        };
                        let replaced = replaced.or_else(|| {
                            if let TypeConstraint::ManagedValue {
                                ty: literal_type, ..
                            } = &types[index]
                                && matches!(
                                    arguments[index].kind,
                                    SemanticExpressionKind::Constant { .. }
                                )
                                && matches!(arguments[index].ty, TypeConstraint::Integer { .. })
                            {
                                unpacked(
                                    &arguments[index],
                                    literal_type,
                                    &types[index],
                                    lookup_ref,
                                    &caller,
                                )
                            } else {
                                None
                            }
                        });
                        let replaced = replaced.or_else(|| {
                            if let TypeConstraint::ManagedValue { ty: word_type, .. } =
                                &types[index]
                            {
                                whole(&arguments[index], word_type, lookup_ref, &caller)
                            } else {
                                None
                            }
                        });
                        if let Some(new_value) = replaced {
                            result[index] = (*new_value).clone();
                            changed = true;
                        }
                    }
                    if changed {
                        Some(Arc::from(result))
                    } else {
                        None
                    }
                };
                match &node.kind {
                    SemanticExpressionKind::Call {
                        arguments,
                        parameter_types,
                        ..
                    } => match arguments_of(arguments, parameter_types) {
                        Some(new_arguments) => {
                            let mut rebuilt = (*node).clone();
                            if let SemanticExpressionKind::Call {
                                arguments: slot, ..
                            } = &mut rebuilt.kind
                            {
                                *slot = new_arguments;
                            }
                            Arc::new(rebuilt)
                        }
                        None => node,
                    },
                    SemanticExpressionKind::NewObject {
                        arguments,
                        parameter_types,
                        members,
                        ..
                    } if members.is_empty() => match arguments_of(arguments, parameter_types) {
                        Some(new_arguments) => {
                            let mut rebuilt = (*node).clone();
                            if let SemanticExpressionKind::NewObject {
                                arguments: slot, ..
                            } = &mut rebuilt.kind
                            {
                                *slot = new_arguments;
                            }
                            Arc::new(rebuilt)
                        }
                        None => node,
                    },
                    _ => node,
                }
            },
            None::<&fn(&khymics_core::ir::SemanticStatement) -> khymics_core::ir::SemanticStatement>,
        ))
    }
}

/// C# `IsPrimitive`。
fn is_primitive(name: &str) -> bool {
    matches!(
        name,
        "Boolean"
            | "Char"
            | "SByte"
            | "Byte"
            | "Int16"
            | "UInt16"
            | "Int32"
            | "UInt32"
            | "Int64"
            | "UInt64"
            | "IntPtr"
            | "UIntPtr"
            | "Single"
            | "Double"
    )
}

/// C# `Built`。
fn built(
    packed: &SemanticExpression,
    type_key: &TypeKey,
    declared: &TypeConstraint,
    lookup: &dyn IInstanceFieldLookup,
    caller: &TypeKey,
) -> Option<Arc<SemanticExpression>> {
    let layout = lookup.value_type_instance_fields(type_key, Some(caller))?;
    if layout.is_empty() {
        return None;
    }
    let size = lookup.unboxed_instance_size(type_key, Some(caller))?;
    if !(size > 0 && size <= 8) {
        return None;
    }
    let mut parts: HashMap<i32, SemanticExpression> = HashMap::new();
    if !split(packed, 0, &mut parts) {
        return None;
    }
    let mut ordered: Vec<ValueTypeField> = layout.iter().cloned().collect();
    ordered.sort_by_key(|field| field.offset);
    if parts
        .keys()
        .any(|shift| shift % 8 != 0 || ordered.iter().all(|field| field.offset * 8 != *shift))
    {
        return None;
    }
    let kept: Vec<&ValueTypeField> = ordered
        .iter()
        .filter(|field| parts.contains_key(&(field.offset * 8)))
        .collect();
    let arguments: Vec<SemanticExpression> = kept
        .iter()
        .map(|field| parts[&(field.offset * 8)].clone())
        .collect();
    let parameter_types: Vec<TypeConstraint> = kept.iter().map(|field| field.ty.clone()).collect();
    let members: Vec<FieldKey> = kept.iter().map(|field| field.key.clone()).collect();
    Some(Arc::new(SemanticExpression::new(
        SemanticExpressionKind::NewObject {
            object_type: type_key.clone(),
            arguments: Arc::from(arguments),
            parameter_types: Arc::from(parameter_types),
            members: Arc::from(members),
            collection_items: Arc::from(Vec::new()),
        },
        declared.clone(),
        packed.evidence.clone(),
    )))
}

/// C# `Whole`。
fn whole(
    argument: &SemanticExpression,
    type_key: &TypeKey,
    lookup: &dyn IInstanceFieldLookup,
    caller: &TypeKey,
) -> Option<Arc<SemanticExpression>> {
    let SemanticExpressionKind::Field {
        key: read_key,
        receiver: Some(receiver),
        is_static: false,
        ..
    } = &argument.kind
    else {
        return None;
    };
    let TypeConstraint::ManagedValue { ty: holder, .. } = &receiver.ty else {
        return None;
    };
    if !TypeKey::same_definition(holder, type_key) {
        return None;
    }
    let (width, _) = WideAccessEvidence::read(&argument.evidence)?;
    let layout = lookup.value_type_instance_fields(type_key, Some(caller))?;
    if layout.is_empty() {
        return None;
    }
    if !layout
        .iter()
        .any(|field| field.offset == 0 && FieldKey::same_definition(&field.key, read_key))
    {
        return None;
    }
    let size = lookup.unboxed_instance_size(type_key, Some(caller))?;
    if size <= 0 || width < size {
        return None;
    }
    Some(receiver.clone())
}

/// C# `Unpacked`。
fn unpacked(
    constant: &SemanticExpression,
    type_key: &TypeKey,
    declared: &TypeConstraint,
    lookup: &dyn IInstanceFieldLookup,
    caller: &TypeKey,
) -> Option<Arc<SemanticExpression>> {
    let bits = SemanticConstants::try_int64(constant)?;
    let layout = lookup.value_type_instance_fields(type_key, Some(caller))?;
    if layout.is_empty()
        || layout
            .iter()
            .any(|field| field.key.name.as_ref() == "value__")
    {
        return None;
    }
    let size = lookup.unboxed_instance_size(type_key, Some(caller))?;
    if !(size > 0 && size <= 8) {
        return None;
    }
    // 同一位移上有几个字段（联合）取最窄的。
    let is_int_or_enum = |field: &ValueTypeField| {
        matches!(
            field.ty,
            TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. }
        )
    };
    let width_key = |field: &ValueTypeField| -> i32 {
        match &field.ty {
            TypeConstraint::Integer { width, .. } => *width,
            _ => 32,
        }
    };
    let mut by_offset: HashMap<i32, Vec<&ValueTypeField>> = HashMap::new();
    for field in layout.iter().filter(|f| is_int_or_enum(f)) {
        by_offset.entry(field.offset).or_default().push(field);
    }
    let mut narrowest: Vec<&ValueTypeField> = by_offset
        .values()
        .map(|group| *group.iter().min_by_key(|field| width_key(field)).unwrap())
        .collect();
    narrowest.sort_by_key(|field| field.offset);
    let distinct_offsets: std::collections::HashSet<i32> =
        layout.iter().map(|field| field.offset).collect();
    if narrowest.len() != distinct_offsets.len() {
        return None;
    }

    let mut kept: Vec<(&ValueTypeField, i64)> = Vec::new();
    let mut covered: u64 = 0;
    for field in &narrowest {
        let width = match &field.ty {
            TypeConstraint::Integer { width, .. } => {
                if *width == 1 {
                    8
                } else {
                    *width
                }
            }
            _ => 32,
        };
        let mask: u64 = if width >= 64 {
            u64::MAX
        } else {
            (1u64 << width) - 1
        };
        covered |= mask << (field.offset * 8);
        let part = ((bits as u64) >> (field.offset * 8)) & mask;
        if part != 0 {
            kept.push((field, part as i64));
        }
    }
    if ((bits as u64) & !covered) != 0 {
        return None;
    }
    if kept.is_empty() {
        return Some(Arc::new(SemanticExpression::new(
            SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from("Default"),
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
            declared.clone(),
            constant.evidence.clone(),
        )));
    }
    let zero_evidence: &EvidenceSet = &constant.evidence;
    let arguments: Vec<SemanticExpression> = kept
        .iter()
        .map(|(field, value)| {
            SemanticExpression::new(
                SemanticExpressionKind::Constant {
                    value: ConstValue::I64(*value),
                    written_to_register: false,
                },
                field.ty.clone(),
                zero_evidence.clone(),
            )
        })
        .collect();
    let members: Vec<FieldKey> = kept.iter().map(|(field, _)| field.key.clone()).collect();
    Some(Arc::new(SemanticExpression::new(
        SemanticExpressionKind::NewObject {
            object_type: type_key.clone(),
            arguments: Arc::from(arguments),
            parameter_types: Arc::from(
                kept.iter()
                    .map(|(field, _)| field.ty.clone())
                    .collect::<Vec<_>>(),
            ),
            members: Arc::from(members),
            collection_items: Arc::from(Vec::new()),
        },
        declared.clone(),
        constant.evidence.clone(),
    )))
}

/// C# `Split`。
fn split(
    value: &SemanticExpression,
    shift: i32,
    parts: &mut HashMap<i32, SemanticExpression>,
) -> bool {
    match &value.kind {
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(operator.as_ref(), "|" | "+") => {
            split(left, shift, parts) && split(right, shift, parts)
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "<<" => match SemanticConstants::try_int64(right) {
            Some(bits) if bits > 0 && bits < 64 => split(left, shift + bits as i32, parts),
            _ => false,
        },
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "&" => match SemanticConstants::try_int64(right) {
            Some(low) if low > 0 && (low & (low + 1)) == 0 => split(left, shift, parts),
            _ => false,
        },
        SemanticExpressionKind::Unary { operator, operand }
            if matches!(
                operator.as_ref(),
                "cast" | "int_convert" | "zero_extend" | "sign_extend" | "uint_convert"
            ) && matches!(&value.ty, TypeConstraint::Integer { width: 64, .. }) =>
        {
            split(operand, shift, parts)
        }
        _ => {
            if parts.contains_key(&shift) {
                false
            } else {
                parts.insert(shift, value.clone());
                true
            }
        }
    }
}
