//! Port of `Khymics.Decompiler/Semantics/AccessPaths/AccessPathFolding.Aggregate.cs`.
//!
//! `WideAccessEvidence::read` / `tag`（F6 `WideAccessEvidence.cs`）已落地，按 C# 签名引用。

use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::access_path_facts::{AccessPathFacts, same_type};
use super::access_path_folding::AccessPathFolding;
use super::access_path_resolver::AccessPathResolver;
use super::linear_address::AddressEvaluator;
use crate::analysis::origins::OriginScope;

impl AccessPathFolding {
    /// `ldr q, [A, #off]`（load.compound 单地址形式）读的是一整颗 ≤16 字节值类型。
    pub(crate) fn try_aggregate_load(
        expression: &Arc<SemanticExpression>,
        evaluator: &mut AddressEvaluator,
        resolver: &mut AccessPathResolver,
        assign_target_type: Option<&TypeConstraint>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() != "load.compound" || arguments.is_empty() || arguments.len() > 2 {
            return None;
        }
        let mut offset: i64 = 0;
        if arguments.len() == 2 {
            offset = AccessPathFacts::try_integer(&arguments[1])?;
        }
        let base_expr = Arc::new(arguments[0].clone());
        let (address, _) = evaluator.evaluate_with_displacement(&base_expr, offset);
        let address = address?;

        // 位移 0、读的类型就是接收者这颗值类型本身时，读的就是整颗槽本身，绝不向内钻进首成员。
        let assigned_value_type: Option<TypeConstraint> = if let Some(t) = assign_target_type {
            Some(t.clone())
        } else if let Some(SemanticStatementKind::Assign { target, value }) =
            evaluator.statement.as_ref().map(|s| &s.kind)
            && matches!(target.ty, TypeConstraint::ManagedValue { .. })
            && Arc::ptr_eq(value, expression)
        {
            Some(target.ty.clone())
        } else {
            None
        };
        if address.terms.is_empty()
            && address.offset == 0
            && let Some(whole_base) = &address.base
            && matches!(
                whole_base.kind,
                SemanticExpressionKind::Local { .. }
                    | SemanticExpressionKind::Parameter { .. }
                    | SemanticExpressionKind::Field { .. }
                    | SemanticExpressionKind::ArrayElement { .. }
            )
            && let TypeConstraint::ManagedValue { ty: held_key, .. } = &whole_base.ty
            && !OriginScope::is_register_held_value(whole_base)
            && ((matches!(&expression.ty, TypeConstraint::ManagedValue { ty: read_key, .. } if TypeKey::same_definition(read_key, held_key))
                && (*access_width == 0 || resolver.value_size(held_key) == Some(*access_width)))
                || (matches!(&assigned_value_type, Some(TypeConstraint::ManagedValue { ty: assigned_key, .. }) if TypeKey::same_definition(assigned_key, held_key))))
        {
            return Some(whole_base.clone());
        }

        resolver.aggregate = true;
        let result = (|| {
            let slot = resolver.resolve(&address, &expression.ty, &expression.evidence)?;
            let TypeConstraint::ManagedValue { ty: key, .. } = &slot.ty else {
                return None;
            };
            if matches!(&expression.ty, TypeConstraint::ManagedValue { ty: want, .. } if !TypeKey::same_definition(want, key))
            {
                return None;
            }
            if matches!(&assigned_value_type, Some(TypeConstraint::ManagedValue { ty: want, .. }) if !TypeKey::same_definition(want, key))
            {
                return None;
            }
            if let Some(SemanticStatementKind::Assign { target, .. }) =
                evaluator.statement.as_ref().map(|s| &s.kind)
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && evaluator.chunk_copied.contains(id)
                && resolver.value_size(key).is_some_and(|s| s < *access_width)
            {
                return None;
            }
            // 宽读落在较窄字段上时保留 WideAccessEvidence。
            if *access_width >= 8
                && let SemanticExpressionKind::Field {
                    is_static: false, ..
                } = &slot.kind
                && super::wide_access_evidence::WideAccessEvidence::read(&slot.evidence).is_none()
                && let Some(slot_bytes) = resolver.slot_width(&slot.ty)
                && slot_bytes > 0
                && slot_bytes < *access_width
            {
                let wide_offset = Self::wide_field_offset(&slot, address.offset, resolver);
                let mut tagged = (*slot).clone();
                tagged.evidence = super::wide_access_evidence::WideAccessEvidence::tag(
                    &slot.evidence,
                    *access_width,
                    wide_offset,
                );
                return Some(Arc::new(tagged));
            }
            Some(slot)
        })();
        resolver.aggregate = false;
        result
    }

    /// 值类型放在寄存器里按 lane 取：lane i 就是 T 里偏移 i·宽 的字段。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_lane_read(
        expression: &Arc<SemanticExpression>,
        evaluator: &mut AddressEvaluator,
        resolver: &mut AccessPathResolver,
        narrowed: Option<(i32, TypeConstraint)>,
        expected_target_type: Option<&TypeConstraint>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &expression.kind
        else {
            return None;
        };
        if !(name.as_ref() == "load.compound_part" || name.as_ref() == "load.register_lane")
            || arguments.len() != 2
        {
            return None;
        }
        let index = AccessPathFacts::try_integer(&arguments[1])?;
        if !(0..=3).contains(&index) {
            return None;
        }
        let value = Arc::new(arguments[0].clone());
        let value_type: Option<TypeConstraint> =
            if let TypeConstraint::ManagedValue { .. } = &value.ty {
                Some(value.ty.clone())
            } else if let SemanticExpressionKind::Local { .. } = &value.kind {
                Self::lane_value_type(&value, evaluator)
            } else {
                None
            };
        let value_type = value_type?;
        let TypeConstraint::ManagedValue { ty: owner_key, .. } = &value_type else {
            return None;
        };
        if Self::is_primitive_value_aggregate(owner_key) {
            return None;
        }
        let receiver = if matches!(value.ty, TypeConstraint::ManagedValue { .. }) {
            value.clone()
        } else {
            Arc::new(SemanticExpression {
                kind: value.kind.clone(),
                ty: value_type.clone(),
                evidence: value.evidence.clone(),
            })
        };
        // ECMA-335 §II.10.7：值类型 T 不能包含类型为 T 自身的字段。
        if index == 0
            && name.as_ref() == "load.compound_part"
            && (matches!(&expression.ty, TypeConstraint::ManagedValue { ty: lane_key, .. } if same_type(Some(lane_key), Some(owner_key)))
                || matches!(expected_target_type, Some(TypeConstraint::ManagedValue { ty: exp_key, .. }) if same_type(Some(exp_key), Some(owner_key))))
        {
            return Some(receiver);
        }
        let width = if matches!(*access_width, 4 | 8 | 16) {
            *access_width
        } else if name.as_ref() == "load.register_lane" {
            8
        } else {
            Self::lane_width(&expression.ty)
        };
        // Unknown 会让任意窄整数字段都算配上。8 字节 lane 不能收成 1 字节的 bool。
        let _unused_access =
            if matches!(expression.ty, TypeConstraint::Unknown { .. }) && width >= 8 {
                TypeConstraint::Integer {
                    width: width * 8,
                    signedness: Signedness::Unknown,
                    evidence: expression.evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                }
            } else {
                expression.ty.clone()
            };
        let mut narrowed = narrowed;
        if narrowed.is_none()
            && name.as_ref() == "load.register_lane"
            && matches!(&expression.ty, TypeConstraint::Integer { width: narrow_bits, .. } if matches!(*narrow_bits, 8 | 16 | 32))
        {
            let narrow_bits = match &expression.ty {
                TypeConstraint::Integer { width, .. } => *width,
                _ => unreachable!(),
            };
            narrowed = Some((narrow_bits / 8, expression.ty.clone()));
        }
        if let Some((bytes, ty)) = narrowed {
            return if bytes < width {
                Self::lane_field(
                    resolver,
                    &receiver,
                    owner_key,
                    index * width as i64,
                    &ty,
                    &expression.evidence,
                    width,
                )
            } else {
                None
            };
        }
        if let Some(direct) = Self::lane_field(
            resolver,
            &receiver,
            owner_key,
            index * width as i64,
            &expression.ty,
            &expression.evidence,
            width,
        ) {
            return Some(direct);
        }
        // clang 常经整数通用寄存器搬运结构体中的 float/double 字段。
        if name.as_ref() == "load.compound_part"
            && matches!(width, 4 | 8)
            && matches!(&expression.ty, TypeConstraint::Integer { width: raw_bits, signedness: Signedness::Unknown, .. } if *raw_bits == width * 8)
        {
            let raw_bits = width * 8;
            if let Some(float_lane) = Self::lane_field(
                resolver,
                &receiver,
                owner_key,
                index * width as i64,
                &TypeConstraint::Float {
                    width: raw_bits,
                    evidence: expression.evidence.clone(),
                },
                &expression.evidence,
                width,
            ) {
                return Some(float_lane);
            }
        }
        let register_word = name.as_ref() == "load.register_lane"
            && (matches!(&expression.ty, TypeConstraint::Integer { width, .. } if *width > 32)
                || (matches!(expression.ty, TypeConstraint::Unknown { .. })
                    && !resolver.has_value_field_within(
                        owner_key,
                        index * width as i64 + 4,
                        index * width as i64 + width as i64,
                    )));
        let pair_word = name.as_ref() == "load.compound_part"
            && width == 8
            && (matches!(expression.ty, TypeConstraint::Unknown { .. })
                || matches!(&expression.ty, TypeConstraint::Integer { width, .. } if *width > 32))
            && !resolver.has_value_field_within(
                owner_key,
                index * width as i64 + 4,
                index * width as i64 + width as i64,
            );
        if !register_word && !pair_word {
            return None;
        }
        // 成对写要的正是这条 lane 读：折成字段就把证据毁了。保持原样。
        if let Some(SemanticStatementKind::StoreIntrinsic {
            name: sname,
            arguments: sargs,
            ..
        }) = evaluator.statement.as_ref().map(|s| &s.kind)
            && sname.as_ref() == "store.compound"
            && sargs.len() >= 2
            && Arc::ptr_eq(&Arc::new(sargs[1].clone()), expression)
            && AccessPathFacts::same_value(&Arc::new(sargs[0].clone()), &value)
        {
            return None;
        }
        Self::lane_field(
            resolver,
            &receiver,
            owner_key,
            index * width as i64,
            &TypeConstraint::Integer {
                width: 32,
                signedness: Signedness::Unknown,
                evidence: expression.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
            &expression.evidence,
            width,
        )
        .or_else(|| {
            if !resolver.has_value_field_within(
                owner_key,
                index * width as i64 + 4,
                index * width as i64 + width as i64,
            ) {
                Self::lane_field(
                    resolver,
                    &receiver,
                    owner_key,
                    index * width as i64,
                    &TypeConstraint::Float {
                        width: 32,
                        evidence: expression.evidence.clone(),
                    },
                    &expression.evidence,
                    width,
                )
            } else {
                None
            }
        })
    }

    fn lane_field(
        resolver: &mut AccessPathResolver,
        receiver: &Arc<SemanticExpression>,
        owner: &TypeKey,
        offset: i64,
        access: &TypeConstraint,
        evidence: &EvidenceSet,
        width: i32,
    ) -> Option<Arc<SemanticExpression>> {
        let (outer_bytes, outer_exact) = (resolver.access_bytes, resolver.exact_width);
        resolver.access_bytes = width;
        resolver.exact_width = true;
        let result = resolver.resolve_value_field(receiver, owner, offset, access, evidence);
        resolver.access_bytes = outer_bytes;
        resolver.exact_width = outer_exact;
        result
    }

    /// 一条 lane 的字节宽度。
    pub(crate) fn lane_width(lane: &TypeConstraint) -> i32 {
        match lane {
            TypeConstraint::Float { width: 32, .. } => 4,
            TypeConstraint::Integer { width, .. } if *width <= 32 => 4,
            _ => 8,
        }
    }

    /// lane 操作数局部的值类型。
    pub(crate) fn lane_value_type(
        local: &Arc<SemanticExpression>,
        evaluator: &mut AddressEvaluator,
    ) -> Option<TypeConstraint> {
        let SemanticExpressionKind::Local { id, .. } = &local.kind else {
            return None;
        };
        if let Some(single) = evaluator.facts().single_definition(*id)
            && matches!(single.ty, TypeConstraint::ManagedValue { .. })
        {
            return Some(single.ty.clone());
        }
        if let Some(use_site) = evaluator.use_site
            && let Some(definition) = evaluator.facts().reaching().try_resolve(*id, use_site)
            && matches!(definition.ty, TypeConstraint::ManagedValue { .. })
        {
            return Some(definition.ty.clone());
        }
        None
    }

    fn is_primitive_value_aggregate(key: &TypeKey) -> bool {
        key.namespace.as_ref() == "System"
            && matches!(
                key.name.as_ref(),
                "Single"
                    | "Double"
                    | "Int32"
                    | "Int64"
                    | "UInt32"
                    | "UInt64"
                    | "Int16"
                    | "UInt16"
                    | "Byte"
                    | "SByte"
                    | "Boolean"
                    | "Char"
                    | "IntPtr"
                    | "UIntPtr"
            )
    }
}
