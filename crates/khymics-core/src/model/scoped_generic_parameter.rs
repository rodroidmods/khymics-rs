//! Port of `Khymics.Decompiler/Model/ScopedGenericParameter.cs`.

use std::ops::{BitAnd, BitOr, BitOrAssign};
use std::sync::Arc;

use super::symbol_keys::{MethodKey, TypeKey};

/// Lexical scope owner of a generic type parameter (ECMA-335 II.9.1 / II.22.20).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GenericParameterOwnerKind {
    Unknown = 0,
    EnclosingType = 1,
    EnclosingMethod = 2,
    CalleeMethod = 3,
}

impl Default for GenericParameterOwnerKind {
    fn default() -> Self {
        Self::Unknown
    }
}

/// ECMA-335 II.23.1.7 `GenericParamAttributes` flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct GenericParameterConstraintFlags(pub u16);

impl GenericParameterConstraintFlags {
    pub const NONE: Self = Self(0x0000);
    pub const COVARIANT: Self = Self(0x0001);
    pub const CONTRAVARIANT: Self = Self(0x0002);
    pub const VARIANCE_MASK: Self = Self(0x0003);
    pub const REFERENCE_TYPE_CONSTRAINT: Self = Self(0x0004);
    pub const NOT_NULLABLE_VALUE_TYPE_CONSTRAINT: Self = Self(0x0008);
    pub const DEFAULT_CONSTRUCTOR_CONSTRAINT: Self = Self(0x0010);
    pub const SPECIAL_CONSTRAINT_MASK: Self = Self(0x001C);

    pub fn contains(self, flag: Self) -> bool {
        self.0 & flag.0 != 0
    }
}

impl BitOr for GenericParameterConstraintFlags {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for GenericParameterConstraintFlags {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for GenericParameterConstraintFlags {
    type Output = Self;

    fn bitand(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
}

/// Generic parameter with full lexical scope, slot, special-constraint flags and
/// base/interface constraints.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ScopedGenericParameter {
    pub owner_kind: GenericParameterOwnerKind,
    pub position: i32,
    pub name: Arc<str>,
    pub global_parameter_index: Option<i32>,
    pub owner_type: Option<TypeKey>,
    pub owner_method: Option<MethodKey>,
    pub flags: GenericParameterConstraintFlags,
    pub type_constraints: Arc<[TypeKey]>,
}

impl ScopedGenericParameter {
    pub fn new(
        owner_kind: GenericParameterOwnerKind,
        position: i32,
        name: impl Into<Arc<str>>,
    ) -> Self {
        Self {
            owner_kind,
            position,
            name: name.into(),
            global_parameter_index: None,
            owner_type: None,
            owner_method: None,
            flags: GenericParameterConstraintFlags::NONE,
            type_constraints: Arc::from(Vec::<TypeKey>::new()),
        }
    }

    pub fn constraints(&self) -> &[TypeKey] {
        &self.type_constraints
    }

    pub fn is_covariant(&self) -> bool {
        self.flags
            .contains(GenericParameterConstraintFlags::COVARIANT)
    }

    pub fn is_contravariant(&self) -> bool {
        self.flags
            .contains(GenericParameterConstraintFlags::CONTRAVARIANT)
    }

    pub fn has_reference_type_constraint(&self) -> bool {
        self.flags
            .contains(GenericParameterConstraintFlags::REFERENCE_TYPE_CONSTRAINT)
    }

    pub fn has_value_type_constraint(&self) -> bool {
        self.flags
            .contains(GenericParameterConstraintFlags::NOT_NULLABLE_VALUE_TYPE_CONSTRAINT)
    }

    pub fn has_default_constructor_constraint(&self) -> bool {
        self.flags
            .contains(GenericParameterConstraintFlags::DEFAULT_CONSTRUCTOR_CONSTRAINT)
    }

    /// Whether both parameters point at the same slot of the same declaration
    /// container (strictly distinguishing enclosing-type and method parameters).
    pub fn same_definition(&self, other: &Self) -> bool {
        if let (Some(left), Some(right)) =
            (self.global_parameter_index, other.global_parameter_index)
        {
            return left == right;
        }

        if self.owner_kind != other.owner_kind || self.position != other.position {
            return false;
        }

        match self.owner_kind {
            GenericParameterOwnerKind::EnclosingType => match (&self.owner_type, &other.owner_type)
            {
                (Some(left), Some(right)) => TypeKey::same_definition(left, right),
                _ => false,
            },
            GenericParameterOwnerKind::EnclosingMethod
            | GenericParameterOwnerKind::CalleeMethod => {
                match (&self.owner_method, &other.owner_method) {
                    (Some(left), Some(right)) => left == right,
                    _ => false,
                }
            }
            _ => self.name == other.name,
        }
    }

    pub fn to_bare_type_key(&self) -> TypeKey {
        TypeKey::new("", "", self.name.clone())
    }
}

impl Default for ScopedGenericParameter {
    fn default() -> Self {
        Self {
            owner_kind: GenericParameterOwnerKind::Unknown,
            position: 0,
            name: Arc::from(""),
            global_parameter_index: None,
            owner_type: None,
            owner_method: None,
            flags: GenericParameterConstraintFlags::NONE,
            type_constraints: Arc::from(Vec::<TypeKey>::new()),
        }
    }
}
