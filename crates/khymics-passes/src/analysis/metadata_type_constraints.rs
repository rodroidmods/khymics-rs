//! Port of `Khymics.Decompiler/Analysis/MetadataTypeConstraints.cs`.

use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{Signedness, TypeConstraint, TypeConstraintShape};

use super::ssa_pass_infrastructure::SsaPassContext;

pub struct MetadataTypeConstraints;

impl MetadataTypeConstraints {
    pub fn apply(
        context: &mut SsaPassContext,
        constraints: &IndexMap<Arc<str>, TypeConstraint>,
    ) -> bool {
        let mut updates: IndexMap<khymics_core::ir::SsaValueId, TypeConstraint> = IndexMap::new();
        for value in context
            .method()
            .values
            .values()
            .cloned()
            .collect::<Vec<_>>()
        {
            let Some(constraint) = constraints.get(value.variable.as_ref()) else {
                continue;
            };

            let merged = Self::merge_hard(&value.ty, constraint);
            updates.insert(value.id, merged.clone());
            if matches!(merged, TypeConstraint::Conflict { .. })
                && !matches!(value.ty, TypeConstraint::Conflict { .. })
            {
                context.method().diagnostics.warn(
                    "TYPE002",
                    Arc::from(format!(
                        "{} 的 metadata 硬约束与数据流类型冲突。",
                        value.variable
                    )),
                    None,
                );
            }
        }

        context.update_types(&updates)
    }

    fn merge_hard(inferred: &TypeConstraint, hard: &TypeConstraint) -> TypeConstraint {
        match (inferred, hard) {
            (TypeConstraint::Unknown { .. }, _) => hard.clone(),
            (
                TypeConstraint::Conflict { .. }
                | TypeConstraint::Integer { .. }
                | TypeConstraint::Float { .. }
                | TypeConstraint::NativePointer { .. }
                | TypeConstraint::ManagedReference { .. }
                | TypeConstraint::ManagedByRef { .. }
                | TypeConstraint::ManagedValue { .. }
                | TypeConstraint::Enum { .. }
                | TypeConstraint::FunctionPointer { .. },
                _,
            ) => {
                // The specific same-kind merges below take precedence; the
                // catch-all conflict arm (first C# pattern) is handled by
                // falling through the typed matches via the guard structure.
                Self::merge_hard_typed(inferred, hard)
            }
        }
    }

    fn merge_hard_typed(inferred: &TypeConstraint, hard: &TypeConstraint) -> TypeConstraint {
        // (Conflict, _) => conflict
        if let TypeConstraint::Conflict { .. } = inferred {
            return inferred.clone();
        }
        match (inferred, hard) {
            (
                TypeConstraint::Integer {
                    width: a_width,
                    signedness: a_signedness,
                    evidence: a_evidence,
                    is_character: a_character,
                    ..
                },
                TypeConstraint::Integer {
                    width: b_width,
                    signedness: b_signedness,
                    evidence: b_evidence,
                    is_character: b_character,
                    is_zero_literal: b_zero,
                },
            ) if a_width == b_width => TypeConstraint::Integer {
                width: *b_width,
                signedness: if *b_signedness == Signedness::Unknown {
                    *a_signedness
                } else {
                    *b_signedness
                },
                evidence: a_evidence.union(b_evidence),
                is_character: *b_character
                    || (*b_width == 16 && *b_signedness == Signedness::Unknown && *a_character),
                is_zero_literal: *b_zero,
            },
            (
                TypeConstraint::Float {
                    width: a_width,
                    evidence: a_evidence,
                },
                TypeConstraint::Float {
                    width: b_width,
                    evidence: b_evidence,
                },
            ) if a_width == b_width => TypeConstraint::Float {
                width: *b_width,
                evidence: a_evidence.union(b_evidence),
            },
            (
                TypeConstraint::NativePointer {
                    pointee: a_pointee,
                    address_space: a_space,
                    evidence: a_evidence,
                },
                TypeConstraint::NativePointer {
                    pointee: b_pointee,
                    address_space: b_space,
                    evidence: b_evidence,
                },
            ) if a_space == b_space
                && TypeConstraintShape::same(a_pointee.as_deref(), b_pointee.as_deref()) =>
            {
                TypeConstraint::NativePointer {
                    pointee: b_pointee.clone(),
                    address_space: *b_space,
                    evidence: a_evidence.union(b_evidence),
                }
            }
            (
                TypeConstraint::ManagedReference {
                    ty: a_ty,
                    evidence: a_evidence,
                },
                TypeConstraint::ManagedReference {
                    ty: b_ty,
                    evidence: b_evidence,
                },
            ) if a_ty == b_ty => TypeConstraint::ManagedReference {
                ty: b_ty.clone(),
                evidence: a_evidence.union(b_evidence),
            },
            (
                TypeConstraint::ManagedByRef {
                    ty: a_ty,
                    direction: a_direction,
                    erased_reference: a_erased,
                    evidence: a_evidence,
                },
                TypeConstraint::ManagedByRef {
                    ty: b_ty,
                    direction: b_direction,
                    erased_reference: b_erased,
                    evidence: b_evidence,
                },
            ) if a_ty == b_ty && a_direction == b_direction && a_erased == b_erased => {
                TypeConstraint::ManagedByRef {
                    ty: b_ty.clone(),
                    direction: *b_direction,
                    erased_reference: *b_erased,
                    evidence: a_evidence.union(b_evidence),
                }
            }
            (
                TypeConstraint::ManagedValue {
                    ty: a_ty,
                    evidence: a_evidence,
                },
                TypeConstraint::ManagedValue {
                    ty: b_ty,
                    evidence: b_evidence,
                },
            ) if a_ty == b_ty => TypeConstraint::ManagedValue {
                ty: b_ty.clone(),
                evidence: a_evidence.union(b_evidence),
            },
            (
                TypeConstraint::Enum {
                    ty: a_ty,
                    underlying: a_under,
                    evidence: a_evidence,
                },
                TypeConstraint::Enum {
                    ty: b_ty,
                    underlying: b_under,
                    evidence: b_evidence,
                },
            ) if a_ty == b_ty
                && Self::constraint_width(a_under) == Self::constraint_width(b_under) =>
            {
                TypeConstraint::Enum {
                    ty: b_ty.clone(),
                    underlying: b_under.clone(),
                    evidence: a_evidence.union(b_evidence),
                }
            }
            (TypeConstraint::FunctionPointer { .. }, TypeConstraint::FunctionPointer { .. })
                if TypeConstraintShape::same(Some(inferred), Some(hard)) =>
            {
                Self::with_evidence_union(hard, inferred)
            }
            _ if TypeConstraintShape::same(Some(inferred), Some(hard)) => {
                Self::with_evidence_union(hard, inferred)
            }
            _ => TypeConstraint::Conflict {
                left: Box::new(inferred.clone()),
                right: Box::new(hard.clone()),
                evidence: inferred.evidence().union(hard.evidence()),
            },
        }
    }

    fn constraint_width(constraint: &TypeConstraint) -> i32 {
        match constraint {
            TypeConstraint::Integer { width, .. } => *width,
            TypeConstraint::Float { width, .. } => *width,
            _ => 0,
        }
    }

    fn with_evidence_union(hard: &TypeConstraint, inferred: &TypeConstraint) -> TypeConstraint {
        let evidence = inferred.evidence().union(hard.evidence());
        match hard.clone() {
            TypeConstraint::Unknown { .. } => TypeConstraint::Unknown { evidence },
            TypeConstraint::Integer {
                width,
                signedness,
                is_character,
                is_zero_literal,
                ..
            } => TypeConstraint::Integer {
                width,
                signedness,
                evidence,
                is_character,
                is_zero_literal,
            },
            TypeConstraint::Float { width, .. } => TypeConstraint::Float { width, evidence },
            TypeConstraint::NativePointer {
                pointee,
                address_space,
                ..
            } => TypeConstraint::NativePointer {
                pointee,
                address_space,
                evidence,
            },
            TypeConstraint::ManagedReference { ty, .. } => {
                TypeConstraint::ManagedReference { ty, evidence }
            }
            TypeConstraint::ManagedByRef {
                ty,
                direction,
                erased_reference,
                ..
            } => TypeConstraint::ManagedByRef {
                ty,
                direction,
                erased_reference,
                evidence,
            },
            TypeConstraint::ManagedValue { ty, .. } => {
                TypeConstraint::ManagedValue { ty, evidence }
            }
            TypeConstraint::Enum { ty, underlying, .. } => TypeConstraint::Enum {
                ty,
                underlying,
                evidence,
            },
            TypeConstraint::FunctionPointer {
                return_type,
                parameter_types,
                calling_convention,
                is_unmanaged,
                ..
            } => TypeConstraint::FunctionPointer {
                return_type,
                parameter_types,
                calling_convention,
                is_unmanaged,
                evidence,
            },
            TypeConstraint::Conflict { left, right, .. } => TypeConstraint::Conflict {
                left,
                right,
                evidence,
            },
        }
    }
}
