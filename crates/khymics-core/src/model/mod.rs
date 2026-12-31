//! Port of `Khymics.Decompiler/Model`.

pub mod activity;
pub mod canonical_symbol_table;
pub mod decompiler_cancellation;
pub mod diagnostics;
pub mod managed_type_parser;
pub mod method_unit;
pub mod safe_numerics;
pub mod scoped_generic_parameter;
pub mod symbol_keys;
pub mod target_abi;
pub mod well_known_bcl_members;

pub use canonical_symbol_table::{CanonicalSymbolTable, FieldId, MethodId, TypeId};
pub use decompiler_cancellation::{
    CancellationError, CancellationScope, CancellationToken, DecompilerCancellation,
};
pub use diagnostics::{DecompilerDiagnostic, DiagnosticBag, DiagnosticSeverity};
pub use managed_type_parser::ManagedTypeParser;
pub use method_unit::MethodUnit;
pub use safe_numerics::{
    SafeNumericValue, format_signed_hex, try_add_int32, try_add_int64, try_add_uint64,
    try_as_bits_int64, try_as_bits_uint64, try_as_exact_int64, try_mul_uint64,
    try_parse_ascii_int32, try_sub_int32, unsigned_abs,
};
pub use scoped_generic_parameter::{
    GenericParameterConstraintFlags, GenericParameterOwnerKind, ScopedGenericParameter,
};
pub use symbol_keys::{DeclaringAndNameComparer, FieldKey, MethodKey, TypeKey};
pub use target_abi::{TargetAbi, TargetArchitecture, TargetEndianness};
pub use well_known_bcl_members::WellKnownBclMembers;
