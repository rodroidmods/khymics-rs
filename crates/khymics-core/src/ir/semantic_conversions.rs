//! Port of `Khymics.Decompiler/Ir/SemanticConversions.cs`.

use crate::model::TypeKey;

use super::type_constraints::{ByRefDirection, Signedness, TypeConstraint};

/// Conversion unary operators: the result is determined by the node's own
/// `Type` (which type, truncated/extended to what width). Two nodes with the
/// same operator and operand but different targets are different values.
pub struct SemanticConversions;

impl SemanticConversions {
    pub fn is_conversion(op: &str) -> bool {
        matches!(
            op,
            "cast"
                | "as"
                | "box"
                | "truncate"
                | "sign_extend"
                | "zero_extend"
                | "int_convert"
                | "uint_convert"
                | "float_convert"
                | "float_truncate"
                | "float_extend"
                | "conv"
                | "reinterpret"
                | "bit_cast"
                | "to_pointer"
        )
    }

    /// Whether two conversion targets are the same. Integers compare only by
    /// width: signedness lives on the operator; the type's sign / character
    /// marks are just typing traces. Enums and same-width integers are the same
    /// bit group. Managed types compare by type key.
    pub fn same_target(left: Option<&TypeConstraint>, right: Option<&TypeConstraint>) -> bool {
        match (left, right) {
            (
                Some(TypeConstraint::Integer { width: aw, .. }),
                Some(TypeConstraint::Integer { width: bw, .. }),
            ) => aw == bw,
            (
                Some(TypeConstraint::Float { width: aw, .. }),
                Some(TypeConstraint::Float { width: bw, .. }),
            ) => aw == bw,
            (
                Some(TypeConstraint::Enum { ty: at, .. }),
                Some(TypeConstraint::Enum { ty: bt, .. }),
            ) => at == bt,
            (
                Some(TypeConstraint::Enum { underlying: au, .. }),
                Some(TypeConstraint::Integer { width: bw, .. }),
            ) => integer_width(au) == Some(*bw),
            (
                Some(TypeConstraint::Integer { width: aw, .. }),
                Some(TypeConstraint::Enum { underlying: bu, .. }),
            ) => Some(*aw) == integer_width(bu),
            (
                Some(TypeConstraint::ManagedReference { ty: at, .. }),
                Some(TypeConstraint::ManagedReference { ty: bt, .. }),
            ) => at == bt,
            (
                Some(TypeConstraint::ManagedValue { ty: at, .. }),
                Some(TypeConstraint::ManagedValue { ty: bt, .. }),
            ) => at == bt,
            (
                Some(TypeConstraint::ManagedByRef {
                    ty: at,
                    direction: ad,
                    erased_reference: ar,
                    ..
                }),
                Some(TypeConstraint::ManagedByRef {
                    ty: bt,
                    direction: bd,
                    erased_reference: br,
                    ..
                }),
            ) => at == bt && ad == bd && ar == br,
            (
                Some(TypeConstraint::NativePointer {
                    pointee: ap,
                    address_space: aa,
                    ..
                }),
                Some(TypeConstraint::NativePointer {
                    pointee: bp,
                    address_space: ba,
                    ..
                }),
            ) => aa == ba && Self::same_target(ap.as_deref(), bp.as_deref()),
            (
                Some(TypeConstraint::FunctionPointer {
                    return_type: ar,
                    parameter_types: ap,
                    calling_convention: ac,
                    is_unmanaged: au,
                    ..
                }),
                Some(TypeConstraint::FunctionPointer {
                    return_type: br,
                    parameter_types: bp,
                    calling_convention: bc,
                    is_unmanaged: bu,
                    ..
                }),
            ) => {
                au == bu
                    && ac == bc
                    && Self::same_target(Some(ar.as_ref()), Some(br.as_ref()))
                    && ap.len() == bp.len()
                    && ap
                        .iter()
                        .zip(bp.iter())
                        .all(|(a, b)| Self::same_target(Some(a), Some(b)))
            }
            (None, None) => true,
            (Some(TypeConstraint::Unknown { .. }), Some(TypeConstraint::Unknown { .. })) => true,
            (None, Some(TypeConstraint::Unknown { .. }))
            | (Some(TypeConstraint::Unknown { .. }), None) => true,
            _ => false,
        }
    }

    /// Nominal conversions: which class the result belongs to is determined by
    /// the target type itself, not just the width. Unboxing (`cast` on an
    /// object) compares `klass->element_class` at runtime, so `(char)o` and
    /// `(ushort)o` are distinct; boxing allocates by class; `as` tests by class.
    pub fn is_nominal(op: &str) -> bool {
        matches!(op, "cast" | "as" | "box")
    }

    fn distinguishes_signedness(op: &str) -> bool {
        Self::is_nominal(op) || op == "conv"
    }

    /// Operator-aware target comparison. Nominal conversions and generic `conv`
    /// compare integer sign / character marks too, and nominal conversions do
    /// not equate an enum with an integer; other conversions compare only by
    /// width (see `same_target`).
    pub fn same_target_with_op(
        op: &str,
        left: Option<&TypeConstraint>,
        right: Option<&TypeConstraint>,
    ) -> bool {
        if !Self::distinguishes_signedness(op) {
            return Self::same_target(left, right);
        }

        match (left, right) {
            (
                Some(TypeConstraint::Integer {
                    width: aw,
                    signedness: asg,
                    is_character: ac,
                    ..
                }),
                Some(TypeConstraint::Integer {
                    width: bw,
                    signedness: bsg,
                    is_character: bc,
                    ..
                }),
            ) => aw == bw && asg == bsg && ac == bc,
            (Some(TypeConstraint::Enum { .. }), Some(TypeConstraint::Integer { .. }))
            | (Some(TypeConstraint::Integer { .. }), Some(TypeConstraint::Enum { .. }))
                if Self::is_nominal(op) =>
            {
                false
            }
            (
                Some(TypeConstraint::Enum { underlying: au, .. }),
                Some(TypeConstraint::Integer {
                    width: bw,
                    signedness: bsg,
                    is_character: bc,
                    ..
                }),
            ) => integer_parts(au)
                .map(|(aw, asg, ac)| aw == *bw && asg == *bsg && ac == *bc)
                .unwrap_or(false),
            (
                Some(TypeConstraint::Integer {
                    width: aw,
                    signedness: asg,
                    is_character: ac,
                    ..
                }),
                Some(TypeConstraint::Enum { underlying: bu, .. }),
            ) => integer_parts(bu)
                .map(|(bw, bsg, bc)| *aw == bw && *asg == bsg && *ac == bc)
                .unwrap_or(false),
            _ => Self::same_target(left, right),
        }
    }

    /// Compact target spelling with the operator's comparison rules.
    pub fn target_text_with_op(op: &str, target: Option<&TypeConstraint>) -> String {
        if Self::distinguishes_signedness(op) {
            if let Some(TypeConstraint::Integer {
                width,
                signedness,
                is_character,
                ..
            }) = target
            {
                return signed_integer_text(*width, *signedness, *is_character);
            }
        }

        if Self::is_nominal(op) {
            if let Some(TypeConstraint::Enum { ty, .. }) = target {
                return format!("enum {}", key_text(ty));
            }
        }

        if op == "conv" {
            if let Some(TypeConstraint::Enum { underlying, .. }) = target {
                if let Some((width, signedness, is_character)) = integer_parts(underlying) {
                    return signed_integer_text(width, signedness, is_character);
                }
            }
        }

        Self::target_text(target)
    }

    /// Compact target spelling: equal targets print identically, different ones
    /// do not.
    pub fn target_text(target: Option<&TypeConstraint>) -> String {
        match target {
            Some(TypeConstraint::Integer { width, .. }) => format!("i{}", width),
            Some(TypeConstraint::Float { width, .. }) => format!("f{}", width),
            Some(TypeConstraint::Enum { underlying, .. }) => {
                format!("i{}", integer_width(underlying).unwrap_or(0))
            }
            Some(TypeConstraint::ManagedReference { ty: Some(key), .. }) => {
                format!("ref {}", key_text(key))
            }
            Some(TypeConstraint::ManagedReference { ty: None, .. }) => "ref".to_string(),
            Some(TypeConstraint::ManagedValue { ty, .. }) => format!("val {}", key_text(ty)),
            Some(TypeConstraint::ManagedByRef {
                ty: Some(key),
                direction,
                erased_reference,
                ..
            }) => format!(
                "byref:{}{} {}",
                direction.as_str(),
                if *erased_reference { ":erased" } else { "" },
                key_text(key)
            ),
            Some(TypeConstraint::ManagedByRef {
                ty: None,
                direction,
                erased_reference,
                ..
            }) => format!(
                "byref:{}{}",
                direction.as_str(),
                if *erased_reference { ":erased" } else { "" }
            ),
            Some(TypeConstraint::NativePointer {
                pointee: Some(pointee),
                address_space,
                ..
            }) => format!(
                "ptr:{}<{}>",
                address_space.as_str(),
                Self::target_text(Some(pointee.as_ref()))
            ),
            Some(TypeConstraint::NativePointer {
                pointee: None,
                address_space,
                ..
            }) => format!("ptr:{}", address_space.as_str()),
            Some(TypeConstraint::FunctionPointer {
                return_type,
                parameter_types,
                calling_convention,
                is_unmanaged,
                ..
            }) => {
                let mut parts: Vec<String> = parameter_types
                    .iter()
                    .map(|parameter| Self::target_text(Some(parameter)))
                    .collect();
                parts.push(Self::target_text(Some(return_type.as_ref())));
                format!(
                    "fnptr:{}:{}<{}>",
                    if *is_unmanaged {
                        "unmanaged"
                    } else {
                        "managed"
                    },
                    calling_convention.as_deref().unwrap_or(""),
                    parts.join(",")
                )
            }
            _ => "?".to_string(),
        }
    }
}

fn integer_width(constraint: &TypeConstraint) -> Option<i32> {
    match constraint {
        TypeConstraint::Integer { width, .. } => Some(*width),
        _ => None,
    }
}

fn integer_parts(constraint: &TypeConstraint) -> Option<(i32, Signedness, bool)> {
    match constraint {
        TypeConstraint::Integer {
            width,
            signedness,
            is_character,
            ..
        } => Some((*width, *signedness, *is_character)),
        _ => None,
    }
}

fn signed_integer_text(width: i32, signedness: Signedness, is_character: bool) -> String {
    let prefix = if is_character {
        "c"
    } else {
        match signedness {
            Signedness::Signed => "s",
            Signedness::Unsigned => "u",
            Signedness::Unknown => "i",
        }
    };
    format!("{}{}", prefix, width)
}

fn key_text(key: &TypeKey) -> String {
    if key.is_constructed() {
        format!(
            "{}<{}>",
            key.full_name(),
            key.arguments()
                .iter()
                .map(key_text)
                .collect::<Vec<_>>()
                .join(",")
        )
    } else {
        key.full_name()
    }
}

/// Re-export for callers that spell the direction in `TargetText`.
pub fn direction_text(direction: ByRefDirection) -> &'static str {
    direction.as_str()
}
