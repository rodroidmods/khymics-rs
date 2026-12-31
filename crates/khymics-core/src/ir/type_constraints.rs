//! Port of `Khymics.Decompiler/Ir/TypeConstraints.cs`.

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use crate::evidence::EvidenceSet;
use crate::model::TypeKey;

use super::machine_ir::MemoryRegion;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Signedness {
    Unknown,
    Signed,
    Unsigned,
}

/// C# `ref` / `out` / `in`. IL2CPP's `Il2CppType.attrs` carries
/// `PARAM_ATTRIBUTE_IN/OUT`, and the call site has to spell the matching keyword
/// or it will not line up with the declaration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ByRefDirection {
    Ref,
    Out,
    In,
}

impl ByRefDirection {
    /// C# enum `ToString()` spelling, used by `SemanticConversions.TargetText`.
    pub fn as_str(self) -> &'static str {
        match self {
            ByRefDirection::Ref => "Ref",
            ByRefDirection::Out => "Out",
            ByRefDirection::In => "In",
        }
    }
}

/// Abstract type lattice element.
///
/// C# is an abstract record with a shared `EvidenceSet Evidence` plus nested
/// sealed record variants. Rust flattens that into one enum; every variant keeps
/// its own `evidence` field so construction sites stay equivalent to the C#
/// positional records.
#[derive(Clone, Debug)]
pub enum TypeConstraint {
    Unknown {
        evidence: EvidenceSet,
    },
    Integer {
        width: i32,
        signedness: Signedness,
        evidence: EvidenceSet,
        is_character: bool,
        is_zero_literal: bool,
    },
    Float {
        width: i32,
        evidence: EvidenceSet,
    },
    NativePointer {
        pointee: Option<Box<TypeConstraint>>,
        address_space: MemoryRegion,
        evidence: EvidenceSet,
    },
    ManagedReference {
        ty: Option<TypeKey>,
        evidence: EvidenceSet,
    },
    /// `Type` empty has two meanings: the pointee cannot be named, or the
    /// pointee is "some reference type" (the shared instance's `out T`, a C++
    /// `Il2CppObject**` with the class erased). `erased_reference` marks the
    /// latter: the cell's size and reference-ness are known.
    ManagedByRef {
        ty: Option<TypeKey>,
        evidence: EvidenceSet,
        direction: ByRefDirection,
        erased_reference: bool,
    },
    ManagedValue {
        ty: TypeKey,
        evidence: EvidenceSet,
    },
    Enum {
        ty: TypeKey,
        underlying: Box<TypeConstraint>,
        evidence: EvidenceSet,
    },
    /// ECMA-335 `ELEMENT_TYPE_FNPTR`.
    FunctionPointer {
        return_type: Box<TypeConstraint>,
        parameter_types: Arc<[TypeConstraint]>,
        calling_convention: Option<Arc<str>>,
        is_unmanaged: bool,
        evidence: EvidenceSet,
    },
    Conflict {
        left: Box<TypeConstraint>,
        right: Box<TypeConstraint>,
        evidence: EvidenceSet,
    },
}

impl TypeConstraint {
    pub fn unknown(evidence: EvidenceSet) -> Self {
        TypeConstraint::Unknown { evidence }
    }

    pub fn evidence(&self) -> &EvidenceSet {
        match self {
            TypeConstraint::Unknown { evidence }
            | TypeConstraint::Integer { evidence, .. }
            | TypeConstraint::Float { evidence, .. }
            | TypeConstraint::NativePointer { evidence, .. }
            | TypeConstraint::ManagedReference { evidence, .. }
            | TypeConstraint::ManagedByRef { evidence, .. }
            | TypeConstraint::ManagedValue { evidence, .. }
            | TypeConstraint::Enum { evidence, .. }
            | TypeConstraint::FunctionPointer { evidence, .. }
            | TypeConstraint::Conflict { evidence, .. } => evidence,
        }
    }

    pub fn with_evidence(self, evidence: EvidenceSet) -> Self {
        match self {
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
                evidence,
                direction,
                erased_reference,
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

    pub fn is_unknown(&self) -> bool {
        matches!(self, TypeConstraint::Unknown { .. })
    }

    pub fn is_conflict(&self) -> bool {
        matches!(self, TypeConstraint::Conflict { .. })
    }

    /// C# `GetType().Name` for the nested record, used by diagnostics.
    pub fn variant_name(&self) -> &'static str {
        match self {
            TypeConstraint::Unknown { .. } => "Unknown",
            TypeConstraint::Integer { .. } => "Integer",
            TypeConstraint::Float { .. } => "Float",
            TypeConstraint::NativePointer { .. } => "NativePointer",
            TypeConstraint::ManagedReference { .. } => "ManagedReference",
            TypeConstraint::ManagedByRef { .. } => "ManagedByRef",
            TypeConstraint::ManagedValue { .. } => "ManagedValue",
            TypeConstraint::Enum { .. } => "Enum",
            TypeConstraint::FunctionPointer { .. } => "FunctionPointer",
            TypeConstraint::Conflict { .. } => "Conflict",
        }
    }

    /// `FunctionPointer.Parameters` in C# (empty array when the source array is
    /// default). Empty for every other variant.
    pub fn parameters(&self) -> &[TypeConstraint] {
        match self {
            TypeConstraint::FunctionPointer {
                parameter_types, ..
            } => parameter_types,
            _ => &[],
        }
    }
}

impl PartialEq for TypeConstraint {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (TypeConstraint::Unknown { evidence: a }, TypeConstraint::Unknown { evidence: b }) => {
                a == b
            }
            (
                TypeConstraint::Integer {
                    width: aw,
                    signedness: asg,
                    evidence: ae,
                    is_character: ac,
                    is_zero_literal: az,
                },
                TypeConstraint::Integer {
                    width: bw,
                    signedness: bsg,
                    evidence: be,
                    is_character: bc,
                    is_zero_literal: bz,
                },
            ) => aw == bw && asg == bsg && ae == be && ac == bc && az == bz,
            (
                TypeConstraint::Float {
                    width: aw,
                    evidence: ae,
                },
                TypeConstraint::Float {
                    width: bw,
                    evidence: be,
                },
            ) => aw == bw && ae == be,
            (
                TypeConstraint::NativePointer {
                    pointee: ap,
                    address_space: aa,
                    evidence: ae,
                },
                TypeConstraint::NativePointer {
                    pointee: bp,
                    address_space: ba,
                    evidence: be,
                },
            ) => ap == bp && aa == ba && ae == be,
            (
                TypeConstraint::ManagedReference {
                    ty: at,
                    evidence: ae,
                },
                TypeConstraint::ManagedReference {
                    ty: bt,
                    evidence: be,
                },
            ) => at == bt && ae == be,
            (
                TypeConstraint::ManagedByRef {
                    ty: at,
                    evidence: ae,
                    direction: ad,
                    erased_reference: ar,
                },
                TypeConstraint::ManagedByRef {
                    ty: bt,
                    evidence: be,
                    direction: bd,
                    erased_reference: br,
                },
            ) => at == bt && ae == be && ad == bd && ar == br,
            (
                TypeConstraint::ManagedValue {
                    ty: at,
                    evidence: ae,
                },
                TypeConstraint::ManagedValue {
                    ty: bt,
                    evidence: be,
                },
            ) => at == bt && ae == be,
            (
                TypeConstraint::Enum {
                    ty: at,
                    underlying: au,
                    evidence: ae,
                },
                TypeConstraint::Enum {
                    ty: bt,
                    underlying: bu,
                    evidence: be,
                },
            ) => at == bt && au == bu && ae == be,
            // C# `FunctionPointer` hand-writes equality: content equality over
            // the normalized `Parameters` array (an ImmutableArray field would
            // otherwise compare by backing-array reference).
            (
                TypeConstraint::FunctionPointer {
                    return_type: ar,
                    parameter_types: ap,
                    calling_convention: ac,
                    is_unmanaged: au,
                    evidence: ae,
                },
                TypeConstraint::FunctionPointer {
                    return_type: br,
                    parameter_types: bp,
                    calling_convention: bc,
                    is_unmanaged: bu,
                    evidence: be,
                },
            ) => ar == br && ac == bc && au == bu && ae == be && ap[..] == bp[..],
            (
                TypeConstraint::Conflict {
                    left: al,
                    right: ar,
                    evidence: ae,
                },
                TypeConstraint::Conflict {
                    left: bl,
                    right: br,
                    evidence: be,
                },
            ) => al == bl && ar == br && ae == be,
            _ => false,
        }
    }
}

impl Eq for TypeConstraint {}

impl Hash for TypeConstraint {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match self {
            TypeConstraint::Unknown { evidence } => {
                0u8.hash(state);
                evidence.hash(state);
            }
            TypeConstraint::Integer {
                width,
                signedness,
                evidence,
                is_character,
                is_zero_literal,
            } => {
                1u8.hash(state);
                width.hash(state);
                signedness.hash(state);
                evidence.hash(state);
                is_character.hash(state);
                is_zero_literal.hash(state);
            }
            TypeConstraint::Float { width, evidence } => {
                2u8.hash(state);
                width.hash(state);
                evidence.hash(state);
            }
            TypeConstraint::NativePointer {
                pointee,
                address_space,
                evidence,
            } => {
                3u8.hash(state);
                pointee.hash(state);
                address_space.hash(state);
                evidence.hash(state);
            }
            TypeConstraint::ManagedReference { ty, evidence } => {
                4u8.hash(state);
                ty.hash(state);
                evidence.hash(state);
            }
            TypeConstraint::ManagedByRef {
                ty,
                evidence,
                direction,
                erased_reference,
            } => {
                5u8.hash(state);
                ty.hash(state);
                evidence.hash(state);
                direction.hash(state);
                erased_reference.hash(state);
            }
            TypeConstraint::ManagedValue { ty, evidence } => {
                6u8.hash(state);
                ty.hash(state);
                evidence.hash(state);
            }
            TypeConstraint::Enum {
                ty,
                underlying,
                evidence,
            } => {
                7u8.hash(state);
                ty.hash(state);
                underlying.hash(state);
                evidence.hash(state);
            }
            TypeConstraint::FunctionPointer {
                return_type,
                parameter_types,
                calling_convention,
                is_unmanaged,
                evidence,
            } => {
                // C# custom hash covers the parameter count, not the contents.
                8u8.hash(state);
                return_type.hash(state);
                calling_convention.hash(state);
                is_unmanaged.hash(state);
                evidence.hash(state);
                parameter_types.len().hash(state);
            }
            TypeConstraint::Conflict {
                left,
                right,
                evidence,
            } => {
                9u8.hash(state);
                left.hash(state);
                right.hash(state);
                evidence.hash(state);
            }
        }
    }
}

/// Compares only the type structure, ignoring `Evidence`. Type-lattice
/// convergence must use this: evidence is metadata, so two structurally equal
/// constraints with different evidence are the same type. Comparing evidence
/// makes every merge produce a new object and the propagation pass never
/// reaches a fixed point.
pub struct TypeConstraintShape;

impl TypeConstraintShape {
    pub fn same(left: Option<&TypeConstraint>, right: Option<&TypeConstraint>) -> bool {
        match (left, right) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                if std::ptr::eq(a, b) {
                    true
                } else {
                    Self::same_inner(a, b)
                }
            }
            _ => false,
        }
    }

    fn same_inner(left: &TypeConstraint, right: &TypeConstraint) -> bool {
        match (left, right) {
            (TypeConstraint::Unknown { .. }, TypeConstraint::Unknown { .. }) => true,
            (
                TypeConstraint::Integer {
                    width: aw,
                    signedness: asg,
                    is_character: ac,
                    is_zero_literal: az,
                    ..
                },
                TypeConstraint::Integer {
                    width: bw,
                    signedness: bsg,
                    is_character: bc,
                    is_zero_literal: bz,
                    ..
                },
            ) => aw == bw && asg == bsg && ac == bc && az == bz,
            (TypeConstraint::Float { width: aw, .. }, TypeConstraint::Float { width: bw, .. }) => {
                aw == bw
            }
            (
                TypeConstraint::NativePointer {
                    pointee: ap,
                    address_space: aa,
                    ..
                },
                TypeConstraint::NativePointer {
                    pointee: bp,
                    address_space: ba,
                    ..
                },
            ) => aa == ba && Self::same(ap.as_deref(), bp.as_deref()),
            (
                TypeConstraint::ManagedReference { ty: at, .. },
                TypeConstraint::ManagedReference { ty: bt, .. },
            ) => at == bt,
            (
                TypeConstraint::ManagedByRef {
                    ty: at,
                    direction: ad,
                    erased_reference: ar,
                    ..
                },
                TypeConstraint::ManagedByRef {
                    ty: bt,
                    direction: bd,
                    erased_reference: br,
                    ..
                },
            ) => at == bt && ad == bd && ar == br,
            (
                TypeConstraint::ManagedValue { ty: at, .. },
                TypeConstraint::ManagedValue { ty: bt, .. },
            ) => at == bt,
            (
                TypeConstraint::Enum {
                    ty: at,
                    underlying: au,
                    ..
                },
                TypeConstraint::Enum {
                    ty: bt,
                    underlying: bu,
                    ..
                },
            ) => at == bt && Self::same(Some(au.as_ref()), Some(bu.as_ref())),
            (
                TypeConstraint::FunctionPointer {
                    return_type: ar,
                    parameter_types: ap,
                    calling_convention: ac,
                    is_unmanaged: au,
                    ..
                },
                TypeConstraint::FunctionPointer {
                    return_type: br,
                    parameter_types: bp,
                    calling_convention: bc,
                    is_unmanaged: bu,
                    ..
                },
            ) => {
                au == bu
                    && ac == bc
                    && Self::same(Some(ar.as_ref()), Some(br.as_ref()))
                    && Self::same_list(ap, bp)
            }
            (
                TypeConstraint::Conflict {
                    left: al,
                    right: ar,
                    ..
                },
                TypeConstraint::Conflict {
                    left: bl,
                    right: br,
                    ..
                },
            ) => {
                Self::same(Some(al.as_ref()), Some(bl.as_ref()))
                    && Self::same(Some(ar.as_ref()), Some(br.as_ref()))
            }
            _ => false,
        }
    }

    fn same_list(left: &[TypeConstraint], right: &[TypeConstraint]) -> bool {
        if left.len() != right.len() {
            return false;
        }

        for index in 0..left.len() {
            if !Self::same(Some(&left[index]), Some(&right[index])) {
                return false;
            }
        }

        true
    }
}

pub struct TypeConstraintMerger;

impl TypeConstraintMerger {
    pub fn merge(left: &TypeConstraint, right: &TypeConstraint) -> TypeConstraint {
        if left.is_unknown() {
            return right.clone();
        }

        if right.is_unknown() {
            return left.clone();
        }

        if TypeConstraintShape::same(Some(left), Some(right)) {
            let merged_evidence = left.evidence().union(right.evidence());
            return if left.evidence() == &merged_evidence {
                left.clone()
            } else {
                left.clone().with_evidence(merged_evidence)
            };
        }

        // Two integers always widen to the wider one: AArch64's `w` view is the
        // low half of the same 64-bit register, and writing `w` clears the high
        // half; the value itself does not become another type. Calling it a
        // Conflict is very visible: a loop variable that starts with
        // `mov w20, #4` and steps with `add x20, x20, #1` renders as `object`,
        // and every add/subtract it participates in degrades to an intrinsic.
        // Two bottom lines:
        // 1) bool (`Width == 1`) never silently widens with an explicit non-bool
        //    integer; but on AArch64 bools live in 32-bit W registers with
        //    `Signedness.Unknown` and `Width <= 32`, and those machine-width
        //    constraints keep bool instead of polluting to Conflict;
        // 2) char (`Width == 16 && IsCharacter`) never produces an illegal 32/64
        //    bit char when merged with a wider integer; it widens to a
        //    non-character integer.
        if let (
            TypeConstraint::Integer {
                width: aw,
                signedness: asg,
                is_character: ac,
                is_zero_literal: az,
                ..
            },
            TypeConstraint::Integer {
                width: bw,
                signedness: bsg,
                is_character: bc,
                is_zero_literal: bz,
                ..
            },
        ) = (left, right)
        {
            let aw = *aw;
            let bw = *bw;
            if (aw == 1) != (bw == 1) {
                let bool_side = if aw == 1 { left } else { right };
                let other_side = if aw == 1 { right } else { left };
                if let TypeConstraint::Integer {
                    signedness,
                    width,
                    is_character,
                    ..
                } = other_side
                {
                    if *signedness == Signedness::Unknown && *width <= 32 && !*is_character {
                        return bool_side
                            .clone()
                            .with_evidence(left.evidence().union(right.evidence()));
                    }
                }

                return TypeConstraint::Conflict {
                    left: Box::new(left.clone()),
                    right: Box::new(right.clone()),
                    evidence: left.evidence().union(right.evidence()),
                };
            }

            let width = aw.max(bw);
            // Signedness.Unknown is the lattice bottom, never an absorbing top:
            // Unknown ⊔ Unsigned = Unsigned, Unknown ⊔ Signed = Signed; only a
            // genuine Signed/Unsigned clash falls back to Unknown.
            let signedness = if asg == bsg {
                *asg
            } else if *asg == Signedness::Unknown {
                *bsg
            } else if *bsg == Signedness::Unknown {
                *asg
            } else {
                Signedness::Unknown
            };
            // A signed short (Int16) merged with a char (UInt16) must never
            // become char (negatives would turn into 0..65535).
            let is_character = width == 16
                && ((*ac && *bc)
                    || (*ac && *bsg != Signedness::Signed)
                    || (*bc && *asg != Signedness::Signed));
            return TypeConstraint::Integer {
                width,
                signedness,
                evidence: left.evidence().union(right.evidence()),
                is_character,
                is_zero_literal: *az && *bz,
            };
        }

        if let (
            TypeConstraint::Float {
                width: aw,
                evidence: ae,
            },
            TypeConstraint::Float {
                width: bw,
                evidence: be,
            },
        ) = (left, right)
        {
            // On AArch64 s(32)/d(64)/q(128) are low views of the same physical
            // NEON v register; widen and let `AtOwnWidth` project back.
            return TypeConstraint::Float {
                width: (*aw).max(*bw),
                evidence: ae.union(be),
            };
        }

        // Integer and float on the same SSA value are the two machine shapes of
        // `float x = 0` (`fmov s0, #0` vs `mov wzr`), not object. Width-1
        // integers are bool, and explicitly signed integers are not silently
        // rewritten to float.
        if let Some(real) = Self::merge_integer_with_float(left, right) {
            return real;
        }

        // A Conflict that is only numeric leaves (`float x = 0`) merges to the
        // widest float instead of stopping at object. Conflicts containing
        // managed references, pointers, bool or explicit signed integers do not.
        if let Some(numeric) = Self::merge_numeric_conflict(left, right) {
            return numeric;
        }

        // Conflict is the absorbing top (⊤): never nest a Conflict inside a new
        // Conflict, or fixed-point iteration on φ/copy cycles blows the Conflict
        // tree up exponentially until OOM.
        if let TypeConstraint::Conflict { evidence: le, .. } = left {
            let merged_evidence = le.union(right.evidence());
            return if le == &merged_evidence {
                left.clone()
            } else {
                left.clone().with_evidence(merged_evidence)
            };
        }

        if let TypeConstraint::Conflict { evidence: re, .. } = right {
            let merged_evidence = left.evidence().union(re);
            return if re == &merged_evidence {
                right.clone()
            } else {
                right.clone().with_evidence(merged_evidence)
            };
        }

        TypeConstraint::Conflict {
            left: Box::new(left.clone()),
            right: Box::new(right.clone()),
            evidence: left.evidence().union(right.evidence()),
        }
    }

    fn merge_integer_with_float(
        left: &TypeConstraint,
        right: &TypeConstraint,
    ) -> Option<TypeConstraint> {
        // Only an explicitly marked literal 0 (`float x = 0`) may merge with a
        // float; never silently pollute arbitrary non-zero integer arithmetic.
        if let TypeConstraint::Float {
            width,
            evidence: re,
        } = left
        {
            if let TypeConstraint::Integer {
                width: iw,
                signedness,
                is_character,
                is_zero_literal,
                evidence: ie,
            } = right
            {
                if *iw != 1
                    && *signedness != Signedness::Signed
                    && !*is_character
                    && *is_zero_literal
                {
                    return Some(TypeConstraint::Float {
                        width: *width,
                        evidence: re.union(ie),
                    });
                }
            }
        }

        if let TypeConstraint::Float {
            width,
            evidence: re,
        } = right
        {
            if let TypeConstraint::Integer {
                width: iw,
                signedness,
                is_character,
                is_zero_literal,
                evidence: ie,
            } = left
            {
                if *iw != 1
                    && *signedness != Signedness::Signed
                    && !*is_character
                    && *is_zero_literal
                {
                    return Some(TypeConstraint::Float {
                        width: *width,
                        evidence: ie.union(re),
                    });
                }
            }
        }

        None
    }

    fn merge_numeric_conflict(
        left: &TypeConstraint,
        right: &TypeConstraint,
    ) -> Option<TypeConstraint> {
        let mut leaves = Vec::new();
        if !Self::try_collect_numeric_leaves(left, &mut leaves)
            || !Self::try_collect_numeric_leaves(right, &mut leaves)
        {
            return None;
        }

        let mut widest: Option<i32> = None;
        let mut evidence = left.evidence().union(right.evidence());
        for leaf in &leaves {
            evidence = evidence.union(leaf.evidence());
            if let TypeConstraint::Float { width, .. } = leaf {
                if widest.is_none() || *width > widest.unwrap() {
                    widest = Some(*width);
                }
            }
        }

        widest.map(|width| TypeConstraint::Float { width, evidence })
    }

    fn try_collect_numeric_leaves(ty: &TypeConstraint, leaves: &mut Vec<TypeConstraint>) -> bool {
        match ty {
            TypeConstraint::Unknown { .. } => true,
            TypeConstraint::Integer {
                width,
                signedness,
                is_character,
                is_zero_literal,
                ..
            } if *width != 1
                && *signedness != Signedness::Signed
                && !*is_character
                && *is_zero_literal =>
            {
                leaves.push(ty.clone());
                true
            }
            TypeConstraint::Float { .. } => {
                leaves.push(ty.clone());
                true
            }
            TypeConstraint::Conflict { left, right, .. } => {
                Self::try_collect_numeric_leaves(left, leaves)
                    && Self::try_collect_numeric_leaves(right, leaves)
            }
            _ => false,
        }
    }
}
