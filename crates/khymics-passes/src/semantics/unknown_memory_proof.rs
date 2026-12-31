//! Port of `Khymics.Decompiler/Semantics/UnknownMemoryProof.cs`.
//!
//! A small, machine-readable proof attached to a recovered memory access.
//!
//! Unknown loads/stores used to lose the information that made a field recovery
//! safe at the point where the intrinsic was lowered.  Keep that information in
//! the evidence stream: the pointer origin, effective displacement, metadata
//! field width, access width and a conservative lifetime class.  This is
//! deliberately proof-only; it never invents a field when metadata is absent.
//! The same evidence is useful to residual-audit and to the local analyst, while
//! remaining valid for Unity 2020 through 6000 (all values come from the active
//! metadata lookup and the IR expression shape).

use khymics_core::evidence::{EvidenceConfidence, EvidenceRef, EvidenceSet, EvidenceSourceKind};
use khymics_core::ir::{ConstValue, SemanticExpression, SemanticExpressionKind, TypeConstraint};
use khymics_core::model::TypeKey;

use super::semantic_resolvers::IInstanceFieldLookup;

pub struct UnknownMemoryProof;

impl UnknownMemoryProof {
    #[allow(clippy::too_many_arguments)]
    pub fn for_field(
        evidence: &EvidenceSet,
        pointer: &SemanticExpression,
        owner: &TypeKey,
        offset: i64,
        field_type: &TypeConstraint,
        lookup: &dyn IInstanceFieldLookup,
        context: Option<&TypeKey>,
        access_width: i32,
        field_name: Option<&str>,
    ) -> EvidenceSet {
        let field_width = Self::field_width(field_type, lookup, context);
        let width_state = if access_width > 0 && field_width.is_some_and(|width| width > 0) {
            if access_width as i64 == field_width.unwrap() {
                "exact"
            } else {
                "partial"
            }
        } else {
            "unknown"
        };
        let layout_state = if field_width.is_some_and(|width| width > 0) {
            "metadata"
        } else {
            "type-only"
        };
        let origin = Self::pointer_origin(pointer);
        let (lifetime_label, lifetime_proven) = Self::lifetime(pointer);
        let note = format!(
            "pointer={};owner={};field={};offset={};access_width={};field_width={};width={};layout={};lifetime={}",
            origin,
            owner,
            field_name.unwrap_or("?"),
            offset,
            access_width,
            field_width
                .map(|width| width.to_string())
                .unwrap_or_else(|| "?".to_string()),
            width_state,
            layout_state,
            lifetime_label
        );
        evidence.add(EvidenceRef::new(
            EvidenceSourceKind::Derived,
            if lifetime_proven
                && field_width.is_some_and(|width| width > 0)
                && (access_width <= 0 || width_state == "exact")
            {
                EvidenceConfidence::Fact
            } else {
                EvidenceConfidence::Candidate
            },
            "memory.access-proof",
            note,
        ))
    }

    fn pointer_origin(expression: &SemanticExpression) -> String {
        match &expression.kind {
            SemanticExpressionKind::Parameter { index, .. } => format!("parameter[{}]", index),
            SemanticExpressionKind::Local { id, .. } => format!("local[{}]", id),
            SemanticExpressionKind::Field { is_static, .. } => {
                if *is_static {
                    "static-field".to_string()
                } else {
                    "field".to_string()
                }
            }
            SemanticExpressionKind::ArrayElement { .. } => "array-element".to_string(),
            SemanticExpressionKind::NewObject { .. } => "new-object".to_string(),
            SemanticExpressionKind::NewArray { .. } => "new-array".to_string(),
            SemanticExpressionKind::Call { .. } => "call-result".to_string(),
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                format!("intrinsic:{}", name)
            }
            SemanticExpressionKind::Binary { .. } => "address-arithmetic".to_string(),
            SemanticExpressionKind::Unary { .. } => "address-conversion".to_string(),
            SemanticExpressionKind::Constant { value, .. }
                if matches!(
                    value,
                    ConstValue::Null | ConstValue::I32(0) | ConstValue::I64(0) | ConstValue::U64(0)
                ) =>
            {
                "null".to_string()
            }
            SemanticExpressionKind::Unknown { .. } => "unknown".to_string(),
            _ => "expression".to_string(),
        }
    }

    fn lifetime(expression: &SemanticExpression) -> (&'static str, bool) {
        match &expression.kind {
            SemanticExpressionKind::Parameter { .. } => ("entry-live", true),
            SemanticExpressionKind::Local { .. } => ("flow-local", false),
            SemanticExpressionKind::Field { .. } | SemanticExpressionKind::ArrayElement { .. } => {
                ("owner-live", true)
            }
            SemanticExpressionKind::NewObject { .. } | SemanticExpressionKind::NewArray { .. } => {
                ("temporary-live", true)
            }
            SemanticExpressionKind::Call { .. } => ("call-result-live", true),
            SemanticExpressionKind::RuntimeIntrinsic { .. } => ("runtime-derived", false),
            SemanticExpressionKind::Constant { .. } => ("constant", true),
            _ => ("unproven", false),
        }
    }

    fn field_width(
        ty: &TypeConstraint,
        lookup: &dyn IInstanceFieldLookup,
        context: Option<&TypeKey>,
    ) -> Option<i64> {
        match ty {
            TypeConstraint::ManagedValue { ty: key, .. } => {
                lookup.unboxed_instance_size(key, context).map(i64::from)
            }
            TypeConstraint::ManagedReference { .. }
            | TypeConstraint::ManagedByRef { .. }
            | TypeConstraint::NativePointer { .. } => Some(8),
            TypeConstraint::Float { width, .. } if *width > 0 => Some(i64::from((*width + 7) / 8)),
            TypeConstraint::Integer { width, .. } if *width > 0 => {
                Some(i64::from((*width + 7) / 8))
            }
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } if *width > 0 => {
                    Some(i64::from((*width + 7) / 8))
                }
                _ => None,
            },
            _ => None,
        }
    }
}
