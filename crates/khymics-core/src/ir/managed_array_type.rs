//! Port of `Khymics.Decompiler/Ir/ManagedArrayType.cs`.

use std::sync::Arc;

use crate::evidence::EvidenceSet;
use crate::model::TypeKey;

use super::type_constraints::{Signedness, TypeConstraint};

/// A single-dimensional array is "a managed reference whose name ends in `[]`".
/// il2cpp gives each `T[]` its own `Il2CppClass`; the only questions arrays need
/// to answer are "is it an array" and "what is the element", which the name
/// carries, and the emitter can write `Transform[]` directly.
pub struct ManagedArrayType;

impl ManagedArrayType {
    const SUFFIX: &'static str = "[]";
    const CORE_LIB: &'static str = "System.Private.CoreLib";

    /// 64-bit `Il2CppArray`: `max_length` follows `bounds`@16.
    pub const LENGTH_OFFSET: i32 = 24;

    /// 64-bit element-area start (`Il2CppArraySize.vector[]`).
    pub const VECTOR_OFFSET: i32 = 32;

    /// `Il2CppArray.bounds`, right after `Il2CppObject` (16 bytes on 64-bit).
    pub const BOUNDS_OFFSET: i32 = 16;

    /// Size of `Il2CppArrayBounds` (8-byte length + 4-byte lower bound, padded
    /// to 16). `length` is first, so dimension k is at `bounds + k * 16`.
    pub const BOUNDS_STRIDE: i32 = 16;

    pub fn try_create(element: &TypeConstraint) -> Option<TypeKey> {
        Self::try_create_rank(element, 1)
    }

    /// `rank > 1` builds a multi-dimensional name (`T[,]`). C# and metadata both
    /// record rank by comma count.
    pub fn try_create_rank(element: &TypeConstraint, rank: i32) -> Option<TypeKey> {
        if rank >= 1 {
            if let Some(key) = Self::element_key(element) {
                if !key.name.is_empty() {
                    let name = format!("{}{}", key.name, Self::rank_suffix(rank));
                    return Some(Self::with_name(&key, name));
                }
            }
        }

        None
    }

    /// The type of an allocated 1D array: use the declared array type when it is
    /// already an array; otherwise (a runtime helper declares `Il2CppArray*`,
    /// which lowers to object or a keyless reference) build `T[]` from the
    /// element type. Falls back to the declared type when the element name
    /// cannot be written.
    pub fn allocated(
        element: &TypeKey,
        declared: Option<&TypeConstraint>,
        evidence: &EvidenceSet,
    ) -> TypeConstraint {
        if let Some(known) = declared {
            if Self::is_array(known) {
                return known.clone();
            }
        }

        let managed_reference = TypeConstraint::ManagedReference {
            ty: Some(element.clone()),
            evidence: evidence.clone(),
        };
        match Self::try_create(&managed_reference) {
            Some(array) => TypeConstraint::ManagedReference {
                ty: Some(array),
                evidence: evidence.clone(),
            },
            None => declared
                .cloned()
                .unwrap_or(TypeConstraint::ManagedReference {
                    ty: None,
                    evidence: evidence.clone(),
                }),
        }
    }

    /// `[]` / `[,]` / `[,,]` …
    pub fn rank_suffix(rank: i32) -> String {
        if rank <= 1 {
            Self::SUFFIX.to_string()
        } else {
            format!("[{}]", ",".repeat((rank - 1) as usize))
        }
    }

    fn array_type_key(ty: &TypeConstraint) -> Option<&TypeKey> {
        match ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key),
            TypeConstraint::ManagedByRef {
                ty: Some(byref), ..
            } => Some(byref),
            _ => None,
        }
    }

    pub fn is_array(ty: &TypeConstraint) -> bool {
        Self::array_type_key(ty)
            .map(|key| Self::is_array_name(&key.name))
            .unwrap_or(false)
    }

    pub fn is_array_key(ty: &TypeKey) -> bool {
        Self::is_array_name(&ty.name)
    }

    /// An array object can only be `this` for `System.Array` / `System.Object`
    /// instance methods. A user-type virtual method on an array pointer is
    /// AAPCS64 residue left in x0 while computing an element address.
    pub fn is_array_api(ty: &TypeKey) -> bool {
        Self::is_array_key(ty)
            || (&*ty.namespace == "System" && (&*ty.name == "Array" || &*ty.name == "Object"))
    }

    pub fn is_leftover_array_this(receiver: &TypeConstraint, declaring: &TypeKey) -> bool {
        Self::is_array(receiver) && !Self::is_array_api(declaring)
    }

    /// Single-dimensional array name. Multi-dimensional (`T[,]`) element
    /// addressing goes through `bounds`, a different protocol from szarray's
    /// `vector + i * stride`, so callers that only handle 1D must exclude it.
    pub fn is_single_dimensional(ty: &TypeConstraint) -> bool {
        Self::array_type_key(ty)
            .map(|key| key.name.ends_with(Self::SUFFIX))
            .unwrap_or(false)
    }

    /// Array rank; 0 when not an array.
    pub fn rank_of(ty: &TypeConstraint) -> i32 {
        Self::array_type_key(ty)
            .map(|key| Self::rank_of_name(&key.name))
            .unwrap_or(0)
    }

    pub fn rank_of_name(name: &str) -> i32 {
        if name.is_empty() || !name.ends_with(']') {
            return 0;
        }

        let Some(open) = name.rfind('[') else {
            return 0;
        };

        let bytes = name.as_bytes();
        let mut rank = 1;
        let mut index = open + 1;
        while index < bytes.len() - 1 {
            if bytes[index] != b',' {
                return 0;
            }
            rank += 1;
            index += 1;
        }

        rank
    }

    fn is_array_name(name: &str) -> bool {
        Self::rank_of_name(name) >= 1
    }

    /// Element type of an array; `None` when not an array. Multi-dimensional
    /// works too.
    pub fn try_element(ty: &TypeConstraint) -> Option<TypeConstraint> {
        Self::try_element_with(ty, None)
    }

    /// Element type with a metadata value-type query: primitives fall back to
    /// scalars, value-type structs (`Vector3[]`) become `ManagedValue`, the rest
    /// `ManagedReference`.
    pub fn try_element_with(
        ty: &TypeConstraint,
        is_value_type: Option<&dyn Fn(&TypeKey) -> Option<bool>>,
    ) -> Option<TypeConstraint> {
        let key = Self::array_type_key(ty)?;
        let rank = Self::rank_of_name(&key.name);
        if rank < 1 {
            return None;
        }

        let suffix_len = Self::rank_suffix(rank).len();
        let full: &str = &key.name;
        let name = &full[..full.len() - suffix_len];
        let element_key = Self::with_name(key, name.to_string());
        Some(Self::constraint_of_with(
            &element_key,
            ty.evidence(),
            is_value_type,
        ))
    }

    pub fn key_of(ty: &TypeConstraint) -> Option<TypeKey> {
        Self::element_key(ty)
    }

    /// Constraint for a type key: primitives become scalars, everything else a
    /// reference (value-type-ness requires metadata). Reverse of `key_of`.
    pub fn constraint_of(key: &TypeKey, evidence: &EvidenceSet) -> TypeConstraint {
        Self::primitive(key, evidence).unwrap_or_else(|| TypeConstraint::ManagedReference {
            ty: Some(key.clone()),
            evidence: evidence.clone(),
        })
    }

    /// Constraint with a value-type query: primitives become scalars; when
    /// metadata confirms a value type (and it is not an array), `ManagedValue`;
    /// otherwise `ManagedReference`.
    pub fn constraint_of_with(
        key: &TypeKey,
        evidence: &EvidenceSet,
        is_value_type: Option<&dyn Fn(&TypeKey) -> Option<bool>>,
    ) -> TypeConstraint {
        if let Some(primitive) = Self::primitive(key, evidence) {
            return primitive;
        }

        if !Self::is_array_key(key)
            && is_value_type
                .map(|query| query(key) == Some(true))
                .unwrap_or(false)
        {
            return TypeConstraint::ManagedValue {
                ty: key.clone(),
                evidence: evidence.clone(),
            };
        }

        TypeConstraint::ManagedReference {
            ty: Some(key.clone()),
            evidence: evidence.clone(),
        }
    }

    /// Constraint for a known value type: primitives (`System.Byte`,
    /// `System.Single`…) become scalars, the rest `ManagedValue`.
    pub fn value_constraint_of(key: &TypeKey, evidence: &EvidenceSet) -> TypeConstraint {
        Self::primitive(key, evidence).unwrap_or_else(|| TypeConstraint::ManagedValue {
            ty: key.clone(),
            evidence: evidence.clone(),
        })
    }

    fn element_key(element: &TypeConstraint) -> Option<TypeKey> {
        match element {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
            TypeConstraint::Enum { ty, .. } => Some(ty.clone()),
            TypeConstraint::Integer {
                width,
                signedness,
                is_character,
                ..
            } => Some(TypeKey::new(
                Self::CORE_LIB,
                "System",
                match *width {
                    1 => "Boolean",
                    8 => {
                        if *signedness == Signedness::Unsigned {
                            "Byte"
                        } else {
                            "SByte"
                        }
                    }
                    16 => {
                        if *is_character {
                            "Char"
                        } else if *signedness == Signedness::Unsigned {
                            "UInt16"
                        } else {
                            "Int16"
                        }
                    }
                    32 => {
                        if *signedness == Signedness::Unsigned {
                            "UInt32"
                        } else {
                            "Int32"
                        }
                    }
                    64 => {
                        if *signedness == Signedness::Unsigned {
                            "UInt64"
                        } else {
                            "Int64"
                        }
                    }
                    _ => "IntPtr",
                },
            )),
            TypeConstraint::Float { width: 32, .. } => {
                Some(TypeKey::new(Self::CORE_LIB, "System", "Single"))
            }
            TypeConstraint::Float { .. } => Some(TypeKey::new(Self::CORE_LIB, "System", "Double")),
            _ => None,
        }
    }

    /// Element name falls back to a primitive constraint: `int[]` elements must
    /// participate in arithmetic, and a managed reference cannot.
    fn primitive(key: &TypeKey, evidence: &EvidenceSet) -> Option<TypeConstraint> {
        let full_name = key.full_name();
        let integer =
            |width: i32, signedness: Signedness, is_character: bool| TypeConstraint::Integer {
                width,
                signedness,
                evidence: evidence.clone(),
                is_character,
                is_zero_literal: false,
            };

        match full_name.as_str() {
            "System.Boolean" => Some(integer(1, Signedness::Unsigned, false)),
            "System.Byte" => Some(integer(8, Signedness::Unsigned, false)),
            "System.SByte" => Some(integer(8, Signedness::Signed, false)),
            "System.Char" => Some(integer(16, Signedness::Unsigned, true)),
            "System.UInt16" => Some(integer(16, Signedness::Unsigned, false)),
            "System.Int16" => Some(integer(16, Signedness::Signed, false)),
            "System.UInt32" => Some(integer(32, Signedness::Unsigned, false)),
            "System.Int32" => Some(integer(32, Signedness::Signed, false)),
            "System.UInt64" => Some(integer(64, Signedness::Unsigned, false)),
            "System.Int64" => Some(integer(64, Signedness::Signed, false)),
            "System.Single" => Some(TypeConstraint::Float {
                width: 32,
                evidence: evidence.clone(),
            }),
            "System.Double" => Some(TypeConstraint::Float {
                width: 64,
                evidence: evidence.clone(),
            }),
            "System.Decimal" => Some(TypeConstraint::ManagedValue {
                ty: key.clone(),
                evidence: evidence.clone(),
            }),
            "System.IntPtr" => Some(TypeConstraint::ManagedValue {
                ty: key.clone(),
                evidence: evidence.clone(),
            }),
            "System.UIntPtr" => Some(TypeConstraint::ManagedValue {
                ty: key.clone(),
                evidence: evidence.clone(),
            }),
            _ => None,
        }
    }

    fn with_name(key: &TypeKey, name: String) -> TypeKey {
        TypeKey {
            assembly: key.assembly.clone(),
            namespace: key.namespace.clone(),
            name: Arc::from(name),
            generic_arguments: key.generic_arguments.clone(),
        }
    }
}
