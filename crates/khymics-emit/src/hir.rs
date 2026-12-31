//! Port of `Khymics.Decompiler/Emit/Hir/CSharpHir.cs` (453 lines) and
//! `Khymics.Decompiler/Emit/Hir/HirLegalizer.cs` (2223 lines).
//! 合并成单个文件：C# 侧 `CSharpHir.cs` 定义 HIR 类型视图与
//! `HirVerifier.LowerAndVerify`，`HirLegalizer.cs` 定义发射前的合法化引擎。
//!
//! Preserved API (the E1 mirror's call-site contract, verified by grep):
//! - `HirLegalizer::legalize(method, enum_members, parameter_names) ->
//!   StructuredMethod` — called from `csharp_emitter.rs` (EmitCore /
//!   EmitBodyCore heads) exactly as C# calls
//!   `HirLegalizer.Legalize(method, enumMembers, parameterNames)`. Signature
//!   and ownership are unchanged; the body is now the real port instead of
//!   the identity stub.
//! - `super::parameter_default_lookup::IParameterNameLookup` — the third
//!   argument type, re-exported from the parameter-default wave.
//!
//! The rest of the C# surface is ported faithfully and marked
//! `#[allow(dead_code)]` where no Rust caller exists yet (the same
//! NOTE(port) convention sibling files use for not-yet-consumed faces):
//! `HirType` / `HirTypeKind` / `HirConversionKind` / `HirDiagnostic` /
//! `HirExpression` / `HirStatement` / `HirMethodBody` / `HirVerifier`.
//!
//! Mapping notes (Roslyn / C# → Rust):
//! - C# `abstract record` hierarchies become closed enums with the same
//!   variant fields. `HirExpression` carries `HirType` + `EvidenceSet` as
//!   the record's positional members on every variant (base-record shape).
//! - `SemanticExpression` is a `(kind, ty, evidence)` struct in Rust (not a
//!   record hierarchy), so pattern matches go through
//!   `SemanticExpressionKind::…` while `ty`/`evidence` stay field reads.
//!   Field accesses keep the C# spelling (`expr.ty` ≙ C# `expr.Type`).
//! - `StructuredStatement` children are `Box<StructuredStatement>` and
//!   blocks are `Arc<[StructuredStatement]>`; the C# `with {}` expressions
//!   become struct-variant reconstructions that clone untouched fields.
//!   In particular `Try` keeps its `handler`/`catches`/`finally` shapes:
//!   C# `t with { Body, Handler, Catches, Finally }` maps field-for-field.
//! - `SemanticExpressionRewrite.Expression(e, rewrite)` (bottom-up,
//!   children first) is `SemanticExpressionRewrite::expression(e, &rewrite,
//!   false)` — wait, see below: the C# rewrite does **not** descend into
//!   lambdas (`SemanticExpressionRewrite` stops at `Lambda` when
//!   `descendIntoLambdas` is false, which is the default the legalizer
//!   uses), so `false` is passed. The one exception: `ApplyRefinedLocalTypes`
//!   also goes through the same `RewriteAllExpressions` path, so it shares
//!   the flag. (If a future caller needs lambda descent, flip the flag in
//!   `rewrite_all_expressions` only.)
//! - `DeclaredMemberCollector.LocalTypes(body, locals)` is
//!   `DeclaredMemberCollector::local_types(body, locals)` returning
//!   `HashMap<i32, TypeConstraint>` — same as the legalizer uses.
//! - `CSharpTypeRenderer.RenderName(constraint)` is
//!   `CSharpTypeRenderer::render_name(&constraint)`.
//! - `SemanticConstants.TryInt64` is
//!   `khymics_passes::semantics::semantic_constants::SemanticConstants::try_int64`
//!   returning `Option<i64>`.
//! - `CollectionAddFolding.IsList(owner)` is
//!   `khymics_passes::semantics::collection_add_folding::CollectionAddFolding::is_list`.
//! - `AsyncStateMachineFolding.IsFolded(diagnostics)` reads the structured
//!   method's `DecompilerDiagnostic` slice (the Rust `StructuredMethod`
//!   carries diagnostics the same way `method.Diagnostics` does).
//! - `IGenericConstraintLookup.ResolveScopedParameter(key, enclosing)` is
//!   `khymics_passes::semantics::i_generic_constraint_lookup::IGenericConstraintLookup::resolve_scoped_parameter`.
//! - `IEnumMemberNamer.IsEnum` is
//!   `khymics_passes::structuring::structuring_options::IEnumMemberNamer::is_enum`.
//! - Reference-identity change detection (`ReferenceEquals(a, b)`) becomes
//!   `Arc::ptr_eq` at the `Arc<SemanticExpression>` seams the rewrite
//!   produces, and value equality (`==`) elsewhere. Where the C# compares
//!   `StructuredStatement` blocks by reference, the port tracks the
//!   `changed` flag the C# also maintains (the C# code sets `changed`
//!   alongside every reference check; the flag is the observable part).
//! - `TypeConstraint.ManagedValue(Type)` / `ManagedReference(Type?)` carry
//!   `ty: TypeKey` / `ty: Option<TypeKey>` in Rust; `ManagedByRef.Type` in
//!   C# is itself a `TypeConstraint` (`ManagedValue` in practice) while the
//!   Rust shape is the bare `TypeKey` — see `HirType::from_constraint`.
//! - C# `EvidenceSet.Empty` is `EvidenceSet::empty()` (khymics-core
//!   `EvidenceSet` also derives `Default`, but the sibling port
//!   convention spells the empty set explicitly).
//! - `FullySharedGenericAbi.AnyTypeName` / `StructTypeName` are the
//!   constants in `khymics_passes::semantics::fully_shared_generic_abi`.
//! - `CSharpNames.OpenGenericArity(key)` →
//!   `CSharpNames::open_generic_arity_type(&key)`.

#![allow(dead_code)] // NOTE(port): HirVerifier / HirType surface has no Rust caller yet (the legalizer is the live path); kept faithful for the E6 verifier wave.

use std::collections::HashMap;
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::{FieldKey, MethodKey, TargetAbi, TypeKey};

use khymics_passes::semantics::async_state_machine_folding::AsyncStateMachineFolding;
use khymics_passes::semantics::collection_add_folding::CollectionAddFolding;
#[allow(unused_imports)]
use khymics_passes::semantics::fully_shared_generic_abi::{ANY_TYPE_NAME, STRUCT_TYPE_NAME};
use khymics_passes::semantics::i_generic_constraint_lookup::IGenericConstraintLookup;
use khymics_passes::semantics::semantic_constants::SemanticConstants;
use khymics_passes::semantics::semantic_resolvers::IInstanceFieldLookup;
use khymics_passes::structuring::structured_ast::{StructuredMethod, StructuredStatement};
use khymics_passes::structuring::structuring_options::IEnumMemberNamer;

#[allow(unused_imports)]
use super::csharp_names::CSharpNames;
use super::csharp_type_renderer::CSharpTypeRenderer;
use super::declared_member_collector::DeclaredMemberCollector;
use super::method_signature_lookup::IMethodSignatureLookup;
use super::parameter_default_lookup::IParameterNameLookup;

#[path = "hir_helpers.rs"]
mod hir_helpers;

use hir_helpers::*;

// ===========================================================================
// CSharpHir.cs — type view
// ===========================================================================

/// C# `HirTypeKind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HirTypeKind {
    Unknown,
    Void,
    Boolean,
    Character,
    SignedInteger,
    UnsignedInteger,
    Float,
    Reference,
    ValueStruct,
    Enum,
    Pointer,
    FunctionPointer,
    GenericParameter,
}

/// C# `HirConversionKind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HirConversionKind {
    Identity,
    Implicit,
    Explicit,
    As,
    BitReinterpret,
    AddressOf,
    PointerCast,
}

/// 不可变且与 C# 编译面一致的 HIR 类型视图：携带基础种类、规范名、位宽与泛型/引用/值语义属性，
/// 使合法化与预发射校验不再依赖对已打印语法树的字符串猜测。
#[derive(Clone, Debug, PartialEq)]
pub struct HirType {
    pub kind: HirTypeKind,
    pub full_name: String,
    pub source_constraint: TypeConstraint,
    pub bit_width: i32,
    pub is_nullable_value_type: bool,
    pub is_generic_class_constrained: bool,
    pub is_generic_struct_constrained: bool,
    pub is_signed: bool,
}

impl HirType {
    pub fn new(
        kind: HirTypeKind,
        full_name: impl Into<String>,
        source_constraint: TypeConstraint,
    ) -> Self {
        Self {
            kind,
            full_name: full_name.into(),
            source_constraint,
            bit_width: 0,
            is_nullable_value_type: false,
            is_generic_class_constrained: false,
            is_generic_struct_constrained: false,
            is_signed: true,
        }
    }

    pub fn with_bit_width(mut self, bit_width: i32) -> Self {
        self.bit_width = bit_width;
        self
    }

    pub fn with_signed(mut self, is_signed: bool) -> Self {
        self.is_signed = is_signed;
        self
    }

    pub fn with_nullable(mut self, is_nullable_value_type: bool) -> Self {
        self.is_nullable_value_type = is_nullable_value_type;
        self
    }

    pub fn with_generic_constraints(
        mut self,
        is_generic_class_constrained: bool,
        is_generic_struct_constrained: bool,
    ) -> Self {
        self.is_generic_class_constrained = is_generic_class_constrained;
        self.is_generic_struct_constrained = is_generic_struct_constrained;
        self
    }

    /// C# `IsManagedReferenceLike`.
    pub fn is_managed_reference_like(&self) -> bool {
        self.kind == HirTypeKind::Reference || self.is_generic_class_constrained
    }

    /// C# `IsValueTypeLike`.
    pub fn is_value_type_like(&self) -> bool {
        matches!(
            self.kind,
            HirTypeKind::Boolean
                | HirTypeKind::Character
                | HirTypeKind::SignedInteger
                | HirTypeKind::UnsignedInteger
                | HirTypeKind::Float
                | HirTypeKind::ValueStruct
                | HirTypeKind::Enum
        ) || self.is_generic_struct_constrained
    }

    /// C# `IsNumeric`.
    pub fn is_numeric(&self) -> bool {
        matches!(
            self.kind,
            HirTypeKind::SignedInteger
                | HirTypeKind::UnsignedInteger
                | HirTypeKind::Float
                | HirTypeKind::Character
        )
    }

    /// C# `IsPointerLike`.
    pub fn is_pointer_like(&self) -> bool {
        matches!(
            self.kind,
            HirTypeKind::Pointer | HirTypeKind::FunctionPointer
        )
    }

    /// C# `HirType.FromConstraint`.
    ///
    /// NOTE(port) on `ManagedByRef`: C# `byRef.Type` is a `TypeConstraint`
    /// (in practice `ManagedValue(key)`), and the port spells it
    /// `key.FullName + "&"`. The Rust `ManagedByRef.ty` is the bare
    /// `Option<TypeKey>`, so the full name is `key.full_name() + "&"`.
    /// `declaring_type` / `enclosing_method` are accepted exactly as C#
    /// accepts them (the C# body does not currently read `declaringType`;
    /// `enclosingMethod` feeds `ResolveScopedParameter`).
    pub fn from_constraint(
        constraint: &TypeConstraint,
        enums: Option<&dyn IEnumMemberNamer>,
        generic_constraints: Option<&dyn IGenericConstraintLookup>,
        declaring_type: Option<&TypeKey>,
        enclosing_method: Option<&MethodKey>,
    ) -> HirType {
        Self::from_constraint_with_pointer_width(
            constraint,
            enums,
            generic_constraints,
            declaring_type,
            enclosing_method,
            64,
        )
    }

    pub fn from_constraint_with_pointer_width(
        constraint: &TypeConstraint,
        enums: Option<&dyn IEnumMemberNamer>,
        generic_constraints: Option<&dyn IGenericConstraintLookup>,
        _declaring_type: Option<&TypeKey>,
        enclosing_method: Option<&MethodKey>,
        pointer_bit_width: i32,
    ) -> HirType {
        if matches!(
            constraint,
            TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
        ) {
            return HirType::new(
                HirTypeKind::Unknown,
                "object",
                TypeConstraint::Unknown {
                    evidence: constraint.evidence().clone(),
                },
            );
        }

        let ptr_width = if pointer_bit_width == 32 || pointer_bit_width == 64 {
            pointer_bit_width
        } else {
            64
        };

        match constraint {
            TypeConstraint::Integer {
                is_character: true, ..
            } => HirType::new(HirTypeKind::Character, "System.Char", constraint.clone())
                .with_bit_width(16)
                .with_signed(false),
            TypeConstraint::Integer { width: 1, .. } => {
                HirType::new(HirTypeKind::Boolean, "System.Boolean", constraint.clone())
                    .with_bit_width(1)
                    .with_signed(false)
            }
            TypeConstraint::Integer {
                signedness, width, ..
            } => HirType::new(
                if *signedness == Signedness::Unsigned {
                    HirTypeKind::UnsignedInteger
                } else {
                    HirTypeKind::SignedInteger
                },
                CSharpTypeRenderer::render_name(constraint),
                constraint.clone(),
            )
            .with_bit_width(*width)
            .with_signed(*signedness != Signedness::Unsigned),
            TypeConstraint::Float { width, .. } => HirType::new(
                HirTypeKind::Float,
                if *width == 32 {
                    "System.Single"
                } else {
                    "System.Double"
                },
                constraint.clone(),
            )
            .with_bit_width(*width)
            .with_signed(true),
            TypeConstraint::NativePointer { .. } => HirType::new(
                HirTypeKind::Pointer,
                CSharpTypeRenderer::render_name(constraint),
                constraint.clone(),
            )
            .with_bit_width(ptr_width)
            .with_signed(false),
            TypeConstraint::FunctionPointer { .. } => HirType::new(
                HirTypeKind::FunctionPointer,
                CSharpTypeRenderer::render_name(constraint),
                constraint.clone(),
            )
            .with_bit_width(ptr_width)
            .with_signed(false),
            TypeConstraint::ManagedByRef { ty, .. } => HirType::new(
                HirTypeKind::Pointer,
                match ty {
                    Some(key) => format!("{}&", key.full_name()),
                    None => "nint".to_string(),
                },
                constraint.clone(),
            )
            .with_bit_width(ptr_width)
            .with_signed(false),
            TypeConstraint::Enum {
                ty, underlying, ..
            } => {
                let fallback = match &**underlying {
                    TypeConstraint::Integer {
                        width, signedness, ..
                    } if *width > 0 => Some((*width, *signedness != Signedness::Unsigned)),
                    _ => None,
                };
                Self::make_enum_type(ty, constraint, enums, fallback)
            }
            TypeConstraint::ManagedValue { ty, .. } => {
                let full = ty.full_name();
                if full == "System.Void" {
                    return HirType::new(HirTypeKind::Void, full, constraint.clone());
                }
                if enums.is_some_and(|e| e.is_enum(ty)) {
                    return Self::make_enum_type(ty, constraint, enums, None);
                }
                if let Some((is_class, is_struct)) = Self::try_resolve_generic_parameter(
                    ty,
                    generic_constraints,
                    enclosing_method,
                ) {
                    return HirType::new(
                        HirTypeKind::GenericParameter,
                        ty.name.to_string(),
                        constraint.clone(),
                    )
                    .with_generic_constraints(is_class, is_struct);
                }
                let is_nullable = ty.namespace.as_ref() == "System"
                    && (ty.name.as_ref() == "Nullable`1" || ty.name.as_ref() == "Nullable");
                HirType::new(HirTypeKind::ValueStruct, full, constraint.clone())
                    .with_nullable(is_nullable)
            }
            TypeConstraint::ManagedReference { ty, .. } => {
                let Some(key) = ty else {
                    return HirType::new(
                        HirTypeKind::Reference,
                        "System.Object",
                        constraint.clone(),
                    );
                };
                if enums.is_some_and(|e| e.is_enum(key)) {
                    return Self::make_enum_type(key, constraint, enums, None);
                }
                if let Some((is_class, is_struct)) = Self::try_resolve_generic_parameter(
                    key,
                    generic_constraints,
                    enclosing_method,
                ) {
                    return HirType::new(
                        HirTypeKind::GenericParameter,
                        key.name.to_string(),
                        constraint.clone(),
                    )
                    .with_generic_constraints(is_class, is_struct);
                }
                HirType::new(HirTypeKind::Reference, key.full_name(), constraint.clone())
            }
            _ => HirType::new(
                HirTypeKind::Unknown,
                CSharpTypeRenderer::render_name(constraint),
                constraint.clone(),
            ),
        }
    }

    fn make_enum_type(
        enum_key: &TypeKey,
        constraint: &TypeConstraint,
        enums: Option<&dyn IEnumMemberNamer>,
        fallback_underlying: Option<(i32, bool)>,
    ) -> HirType {
        let meta = enums.and_then(|e| e.underlying(enum_key));
        let (width, signed) = match meta {
            Some((width, signed)) if width > 0 => (width, signed),
            _ => match fallback_underlying {
                Some((width, signed)) if width > 0 => (width, signed),
                _ => (32, true),
            },
        };
        HirType::new(HirTypeKind::Enum, enum_key.full_name(), constraint.clone())
            .with_bit_width(width)
            .with_signed(signed)
    }

    fn try_resolve_generic_parameter(
        key: &TypeKey,
        generic_constraints: Option<&dyn IGenericConstraintLookup>,
        enclosing_method: Option<&MethodKey>,
    ) -> Option<(bool, bool)> {
        if key.name.as_ref() == ANY_TYPE_NAME || key.name.as_ref() == STRUCT_TYPE_NAME {
            return Some((false, key.name.as_ref() == STRUCT_TYPE_NAME));
        }

        if let Some(generic) = generic_constraints {
            if key.namespace.is_empty()
                && key.assembly.is_empty()
                && key.generic_arguments.is_empty()
            {
                if let Some(scoped) = generic.resolve_scoped_parameter(key, enclosing_method) {
                    return Some((
                        scoped.has_reference_type_constraint(),
                        scoped.has_value_type_constraint(),
                    ));
                }
            }
        }

        None
    }
}

/// C# `HirDiagnostic(string Code, string Message, string? Context = null)`.
#[derive(Clone, Debug, PartialEq)]
pub struct HirDiagnostic {
    pub code: String,
    pub message: String,
    pub context: Option<String>,
}

impl HirDiagnostic {
    pub fn new(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            context: None,
        }
    }

    pub fn with_context(mut self, context: impl Into<String>) -> Self {
        self.context = Some(context.into());
        self
    }
}

/// C# `abstract record HirExpression(HirType Type, EvidenceSet Evidence)` —
/// closed-enum spelling; every variant carries the base record's `Type` and
/// `Evidence` members.
#[derive(Clone, Debug)]
pub enum HirExpression {
    Literal {
        value: Option<ConstValue>,
        ty: HirType,
        evidence: EvidenceSet,
    },
    Local {
        id: i32,
        name: String,
        ty: HirType,
        evidence: EvidenceSet,
    },
    Parameter {
        index: i32,
        name: String,
        ty: HirType,
        evidence: EvidenceSet,
    },
    FieldAccess {
        key: FieldKey,
        receiver: Option<Box<HirExpression>>,
        is_static: bool,
        ty: HirType,
        evidence: EvidenceSet,
    },
    MethodCall {
        key: MethodKey,
        display_name: String,
        receiver: Option<Box<HirExpression>>,
        arguments: Vec<HirExpression>,
        ty: HirType,
        evidence: EvidenceSet,
    },
    ObjectCreation {
        created_type: TypeKey,
        arguments: Vec<HirExpression>,
        ty: HirType,
        evidence: EvidenceSet,
    },
    Conversion {
        operand: Box<HirExpression>,
        kind: HirConversionKind,
        target_type: HirType,
        evidence: EvidenceSet,
    },
    Binary {
        operator: String,
        left: Box<HirExpression>,
        right: Box<HirExpression>,
        ty: HirType,
        evidence: EvidenceSet,
    },
    Unary {
        operator: String,
        operand: Box<HirExpression>,
        ty: HirType,
        evidence: EvidenceSet,
    },
    ReferenceNullTest {
        operands: Vec<HirExpression>,
        is_any_not_null: bool,
        ty: HirType,
        evidence: EvidenceSet,
    },
    Opaque {
        raw: SemanticExpression,
        ty: HirType,
        evidence: EvidenceSet,
    },
}

impl HirExpression {
    /// C# base-record `Type`.
    pub fn ty(&self) -> &HirType {
        match self {
            HirExpression::Literal { ty, .. }
            | HirExpression::Local { ty, .. }
            | HirExpression::Parameter { ty, .. }
            | HirExpression::FieldAccess { ty, .. }
            | HirExpression::MethodCall { ty, .. }
            | HirExpression::ObjectCreation { ty, .. }
            | HirExpression::Binary { ty, .. }
            | HirExpression::Unary { ty, .. }
            | HirExpression::ReferenceNullTest { ty, .. }
            | HirExpression::Opaque { ty, .. } => ty,
            HirExpression::Conversion { target_type, .. } => target_type,
        }
    }

    /// C# base-record `Evidence`.
    pub fn evidence(&self) -> &EvidenceSet {
        match self {
            HirExpression::Literal { evidence, .. }
            | HirExpression::Local { evidence, .. }
            | HirExpression::Parameter { evidence, .. }
            | HirExpression::FieldAccess { evidence, .. }
            | HirExpression::MethodCall { evidence, .. }
            | HirExpression::ObjectCreation { evidence, .. }
            | HirExpression::Conversion { evidence, .. }
            | HirExpression::Binary { evidence, .. }
            | HirExpression::Unary { evidence, .. }
            | HirExpression::ReferenceNullTest { evidence, .. }
            | HirExpression::Opaque { evidence, .. } => evidence,
        }
    }
}

/// C# `abstract record HirStatement(EvidenceSet Evidence)` — closed-enum
/// spelling.
#[derive(Clone, Debug)]
pub enum HirStatement {
    Block {
        statements: Vec<HirStatement>,
        evidence: EvidenceSet,
    },
    Assign {
        target: HirExpression,
        value: HirExpression,
        evidence: EvidenceSet,
    },
    Eval {
        expression: HirExpression,
        evidence: EvidenceSet,
    },
    Return {
        value: Option<HirExpression>,
        evidence: EvidenceSet,
    },
    Throw {
        value: Option<HirExpression>,
        evidence: EvidenceSet,
    },
    If {
        condition: HirExpression,
        then_block: Box<HirStatement>,
        else_block: Option<Box<HirStatement>>,
        evidence: EvidenceSet,
    },
    While {
        condition: HirExpression,
        body: Box<HirStatement>,
        evidence: EvidenceSet,
    },
    DoWhile {
        body: Box<HirStatement>,
        condition: HirExpression,
        evidence: EvidenceSet,
    },
    For {
        initializer: Box<HirStatement>,
        extra_initializers: Vec<HirStatement>,
        condition: HirExpression,
        iterator: Box<HirStatement>,
        extra_iterators: Vec<HirStatement>,
        body: Box<HirStatement>,
        evidence: EvidenceSet,
    },
    ForEach {
        item: Option<HirExpression>,
        collection: HirExpression,
        body: Box<HirStatement>,
        evidence: EvidenceSet,
        typed_item: bool,
    },
    Using {
        resource: HirExpression,
        initializer: HirExpression,
        body: Box<HirStatement>,
        evidence: EvidenceSet,
        is_lock: bool,
    },
    Switch {
        selector: HirExpression,
        cases: Vec<HirSwitchCase>,
        default: Box<HirStatement>,
        evidence: EvidenceSet,
    },
    Try {
        body: Box<HirStatement>,
        catches: Vec<HirCatchClause>,
        finally: Option<Box<HirStatement>>,
        evidence: EvidenceSet,
        is_fault: bool,
    },
    Break {
        evidence: EvidenceSet,
    },
    Continue {
        evidence: EvidenceSet,
    },
    Label {
        name: String,
        evidence: EvidenceSet,
    },
    Goto {
        target_label: String,
        evidence: EvidenceSet,
    },
    GotoCase {
        case_value: Option<HirExpression>,
        evidence: EvidenceSet,
    },
    Opaque {
        raw: StructuredStatement,
        evidence: EvidenceSet,
    },
}

#[derive(Clone, Debug)]
pub struct HirSwitchCase {
    pub matches: Vec<HirExpression>,
    pub body: HirStatement,
    pub evidence: EvidenceSet,
    pub includes_default: bool,
}

#[derive(Clone, Debug)]
pub struct HirCatchClause {
    pub body: HirStatement,
    pub evidence: EvidenceSet,
    pub exception: Option<HirExpression>,
    pub catch_type: Option<HirType>,
    pub filter: Option<HirExpression>,
}

impl HirStatement {
    /// C# base-record `Evidence`.
    pub fn evidence(&self) -> &EvidenceSet {
        match self {
            HirStatement::Block { evidence, .. }
            | HirStatement::Assign { evidence, .. }
            | HirStatement::Eval { evidence, .. }
            | HirStatement::Return { evidence, .. }
            | HirStatement::Throw { evidence, .. }
            | HirStatement::If { evidence, .. }
            | HirStatement::While { evidence, .. }
            | HirStatement::DoWhile { evidence, .. }
            | HirStatement::For { evidence, .. }
            | HirStatement::ForEach { evidence, .. }
            | HirStatement::Using { evidence, .. }
            | HirStatement::Switch { evidence, .. }
            | HirStatement::Try { evidence, .. }
            | HirStatement::Break { evidence }
            | HirStatement::Continue { evidence }
            | HirStatement::Label { evidence, .. }
            | HirStatement::Goto { evidence, .. }
            | HirStatement::GotoCase { evidence, .. }
            | HirStatement::Opaque { evidence, .. } => evidence,
        }
    }

    /// Unwrap a `Block` statement (C# `HirStatement.Block` typed property).
    pub fn as_block(&self) -> Option<&[HirStatement]> {
        match self {
            HirStatement::Block { statements, .. } => Some(statements),
            _ => None,
        }
    }
}

/// C# `HirMethodBody(MethodKey Method, HirType ReturnType, bool IsAsync,
/// HirStatement.Block Body, ImmutableArray<HirDiagnostic> Diagnostics)`.
#[derive(Clone, Debug)]
pub struct HirMethodBody {
    pub method: MethodKey,
    pub return_type: HirType,
    pub is_async: bool,
    pub body: HirStatement,
    pub diagnostics: Vec<HirDiagnostic>,
}

// ===========================================================================
// CSharpHir.cs — HirVerifier
// ===========================================================================

/// 将 `StructuredMethod` 降低为带不可变 `HirType` 的强类型 `HirMethodBody`，
/// 并在发射 C# 语法树前执行确定性静态合法性校验（HIR001–HIR007）。
pub struct HirVerifier;

impl HirVerifier {
    /// C# `HirVerifier.LowerAndVerify(method, localTypes?, enums?,
    /// genericConstraints?)`.
    pub fn lower_and_verify(
        method: &StructuredMethod,
        local_types: Option<&HashMap<i32, TypeConstraint>>,
        enums: Option<&dyn IEnumMemberNamer>,
        generic_constraints: Option<&dyn IGenericConstraintLookup>,
    ) -> HirMethodBody {
        Self::lower_and_verify_with_abi(
            method,
            local_types,
            enums,
            generic_constraints,
            None,
        )
    }

    /// C# `HirVerifier.LowerAndVerify(..., TargetAbi? targetAbi = null)`.
    pub fn lower_and_verify_with_abi(
        method: &StructuredMethod,
        local_types: Option<&HashMap<i32, TypeConstraint>>,
        enums: Option<&dyn IEnumMemberNamer>,
        generic_constraints: Option<&dyn IGenericConstraintLookup>,
        target_abi: Option<&TargetAbi>,
    ) -> HirMethodBody {
        let locals = match local_types {
            Some(types) => types.clone(),
            None => DeclaredMemberCollector::local_types(&method.body, method.locals.as_ref()),
        };
        let declaring = &method.method.declaring_type;
        let enclosing = &method.method;
        let pointer_bit_width = target_abi.map(|abi| abi.pointer_size).unwrap_or(8) * 8;
        let return_type = HirType::from_constraint_with_pointer_width(
            &method.return_type,
            enums,
            generic_constraints,
            Some(declaring),
            Some(enclosing),
            pointer_bit_width,
        );
        let is_async = AsyncStateMachineFolding::is_folded(&method.diagnostics);
        let mut diagnostics: Vec<HirDiagnostic> = Vec::new();

        if is_async && !is_legal_async_return_type(&return_type) {
            diagnostics.push(
                HirDiagnostic::new(
                    "HIR007",
                    format!(
                        "async 方法返回类型 {} 不是 void 或可等待任务类型",
                        return_type.full_name
                    ),
                )
                .with_context(method.method.to_string()),
            );
        }

        // `typeOf(expr)` local function.
        let mut type_of = |expr: &SemanticExpression| -> HirType {
            let raw = match &expr.kind {
                SemanticExpressionKind::Local { id, .. } => match locals.get(id) {
                    Some(unified) => unified.clone(),
                    None => expr.ty.clone(),
                },
                _ => expr.ty.clone(),
            };
            HirType::from_constraint_with_pointer_width(
                &raw,
                enums,
                generic_constraints,
                Some(declaring),
                Some(enclosing),
                pointer_bit_width,
            )
        };

        fn lower_expr(
            expr: &SemanticExpression,
            type_of: &mut dyn FnMut(&SemanticExpression) -> HirType,
            diagnostics: &mut Vec<HirDiagnostic>,
            method_name: &str,
            enums: Option<&dyn IEnumMemberNamer>,
            generic_constraints: Option<&dyn IGenericConstraintLookup>,
            declaring: &TypeKey,
            enclosing: &MethodKey,
            pointer_bit_width: i32,
        ) -> HirExpression {
            let t = type_of(expr);
            match &expr.kind {
                SemanticExpressionKind::Constant { value, .. } => HirExpression::Literal {
                    value: Some(value.clone()),
                    ty: t,
                    evidence: expr.evidence.clone(),
                },
                SemanticExpressionKind::Local {
                    id, preferred_name, ..
                } => HirExpression::Local {
                    id: *id,
                    name: match preferred_name {
                        Some(name) => name.to_string(),
                        None => format!("v{id}"),
                    },
                    ty: t,
                    evidence: expr.evidence.clone(),
                },
                SemanticExpressionKind::Parameter { index, name } => HirExpression::Parameter {
                    index: *index,
                    name: name.to_string(),
                    ty: t,
                    evidence: expr.evidence.clone(),
                },
                SemanticExpressionKind::Field {
                    key,
                    receiver,
                    is_static,
                } => {
                    let recv = receiver.as_ref().map(|r| {
                        Box::new(lower_expr(
                            r,
                            type_of,
                            diagnostics,
                            method_name,
                            enums,
                            generic_constraints,
                            declaring,
                            enclosing,
                            pointer_bit_width,
                        ))
                    });
                    if matches!(key.name.as_ref(), "_items" | "_size" | "_version")
                        && CollectionAddFolding::is_list(&key.declaring_type)
                    {
                        diagnostics.push(
                            HirDiagnostic::new(
                                "HIR003",
                                format!(
                                    "残留私有 BCL 字段访问 {}.{}",
                                    key.declaring_type.name, key.name
                                ),
                            )
                            .with_context(method_name.to_string()),
                        );
                    }
                    HirExpression::FieldAccess {
                        key: key.clone(),
                        receiver: recv,
                        is_static: *is_static,
                        ty: t,
                        evidence: expr.evidence.clone(),
                    }
                }
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } => {
                    let left_hir = lower_expr(
                        left,
                        type_of,
                        diagnostics,
                        method_name,
                        enums,
                        generic_constraints,
                        declaring,
                        enclosing,
                        pointer_bit_width,
                    );
                    let right_hir = lower_expr(
                        right,
                        type_of,
                        diagnostics,
                        method_name,
                        enums,
                        generic_constraints,
                        declaring,
                        enclosing,
                        pointer_bit_width,
                    );
                    if matches!(operator.as_ref(), "&" | "|" | "^")
                        && (left_hir.ty().is_managed_reference_like()
                            || right_hir.ty().is_managed_reference_like()
                            || left_hir.ty().kind == HirTypeKind::GenericParameter
                            || right_hir.ty().kind == HirTypeKind::GenericParameter)
                    {
                        diagnostics.push(
                            HirDiagnostic::new(
                                "HIR001",
                                format!(
                                    "对托管引用/泛型形参执行位运算 {}（{}, {}）",
                                    operator,
                                    left_hir.ty().full_name,
                                    right_hir.ty().full_name
                                ),
                            )
                            .with_context(method_name.to_string()),
                        );
                    }
                    HirExpression::Binary {
                        operator: operator.to_string(),
                        left: Box::new(left_hir),
                        right: Box::new(right_hir),
                        ty: t,
                        evidence: expr.evidence.clone(),
                    }
                }
                SemanticExpressionKind::Unary { operator, operand } => {
                    let op = lower_expr(
                        operand,
                        type_of,
                        diagnostics,
                        method_name,
                        enums,
                        generic_constraints,
                        declaring,
                        enclosing,
                        pointer_bit_width,
                    );
                    if matches!(
                        operator.as_ref(),
                        "cast" | "bitcast" | "zext" | "sext" | "trunc"
                    ) {
                        let kind = if operator.as_ref() == "bitcast" {
                            HirConversionKind::BitReinterpret
                        } else {
                            HirConversionKind::Explicit
                        };
                        if t.is_pointer_like()
                            && matches!(
                                op.ty().kind,
                                HirTypeKind::ValueStruct
                                    | HirTypeKind::Reference
                                    | HirTypeKind::GenericParameter
                            )
                        {
                            diagnostics.push(
                                HirDiagnostic::new(
                                    "HIR002",
                                    format!(
                                        "非法直接指针强转 ({})({})",
                                        t.full_name,
                                        op.ty().full_name
                                    ),
                                )
                                .with_context(method_name.to_string()),
                            );
                        }
                        return HirExpression::Conversion {
                            operand: Box::new(op),
                            kind,
                            target_type: t,
                            evidence: expr.evidence.clone(),
                        };
                    }
                    HirExpression::Unary {
                        operator: operator.to_string(),
                        operand: Box::new(op),
                        ty: t,
                        evidence: expr.evidence.clone(),
                    }
                }
                SemanticExpressionKind::Call {
                    method,
                    display_name,
                    receiver,
                    arguments,
                    ..
                } => {
                    let recv = receiver.as_ref().map(|r| {
                        Box::new(lower_expr(
                            r,
                            type_of,
                            diagnostics,
                            method_name,
                            enums,
                            generic_constraints,
                            declaring,
                            enclosing,
                            pointer_bit_width,
                        ))
                    });
                    let args: Vec<HirExpression> = arguments
                        .iter()
                        .map(|a| {
                            lower_expr(
                                a,
                                type_of,
                                diagnostics,
                                method_name,
                                enums,
                                generic_constraints,
                                declaring,
                                enclosing,
                                pointer_bit_width,
                            )
                        })
                        .collect();
                    if let Some(key) = method {
                        let dt = &key.declaring_type;
                        if matches!(dt.name.as_ref(), "Nullable`1" | "Nullable")
                            && dt.generic_arguments.len() == 1
                            && dt.generic_arguments[0].namespace.as_ref() == "System"
                            && dt.generic_arguments[0].name.as_ref() == "Object"
                        {
                            diagnostics.push(
                                HirDiagnostic::new(
                                    "HIR006",
                                    format!(
                                        "泛型值类型约束冲突 Nullable<{}>",
                                        dt.generic_arguments[0].full_name()
                                    ),
                                )
                                .with_context(method_name.to_string()),
                            );
                        }
                    }
                    HirExpression::MethodCall {
                        key: method.clone().unwrap_or_else(|| {
                            MethodKey::new(TypeKey::new("", "", "Unknown"), display_name.clone())
                        }),
                        display_name: display_name.to_string(),
                        receiver: recv,
                        arguments: args,
                        ty: t,
                        evidence: expr.evidence.clone(),
                    }
                }
                SemanticExpressionKind::NewObject {
                    object_type,
                    arguments,
                    ..
                } => {
                    let args: Vec<HirExpression> = arguments
                        .iter()
                        .map(|a| {
                            lower_expr(
                                a,
                                type_of,
                                diagnostics,
                                method_name,
                                enums,
                                generic_constraints,
                                declaring,
                                enclosing,
                                pointer_bit_width,
                            )
                        })
                        .collect();
                    if matches!(object_type.name.as_ref(), "Nullable`1" | "Nullable")
                        && object_type.generic_arguments.len() == 1
                        && object_type.generic_arguments[0].namespace.as_ref() == "System"
                        && object_type.generic_arguments[0].name.as_ref() == "Object"
                    {
                        diagnostics.push(
                            HirDiagnostic::new(
                                "HIR006",
                                format!(
                                    "泛型值类型约束冲突 Nullable<{}>",
                                    object_type.generic_arguments[0].full_name()
                                ),
                            )
                            .with_context(method_name.to_string()),
                        );
                    }
                    HirExpression::ObjectCreation {
                        created_type: object_type.clone(),
                        arguments: args,
                        ty: t,
                        evidence: expr.evidence.clone(),
                    }
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if name.starts_with("metadata.method:") => {
                    diagnostics.push(
                        HirDiagnostic::new("HIR004", format!("未折叠的方法元数据句柄 {name}"))
                            .with_context(method_name.to_string()),
                    );
                    for arg in arguments.iter() {
                        let _ = lower_expr(
                            arg,
                            type_of,
                            diagnostics,
                            method_name,
                            enums,
                            generic_constraints,
                            declaring,
                            enclosing,
                            pointer_bit_width,
                        );
                    }
                    HirExpression::Opaque {
                        raw: expr.clone(),
                        ty: t,
                        evidence: expr.evidence.clone(),
                    }
                }
                SemanticExpressionKind::Lambda {
                    body,
                    structured_body,
                    ..
                } => {
                    if let Some(structured_lambda) = structured_body {
                        let _ = lower_block(
                            structured_lambda,
                            type_of,
                            diagnostics,
                            method_name,
                            enums,
                            generic_constraints,
                            declaring,
                            enclosing,
                            pointer_bit_width,
                        );
                    } else {
                        for body_stmt in body.iter() {
                            let _ = lower_semantic_stmt(
                                body_stmt,
                                type_of,
                                diagnostics,
                                method_name,
                                enums,
                                generic_constraints,
                                declaring,
                                enclosing,
                                pointer_bit_width,
                            );
                        }
                    }
                    HirExpression::Opaque {
                        raw: expr.clone(),
                        ty: t,
                        evidence: expr.evidence.clone(),
                    }
                }
                _ => {
                    for child in SemanticExpressionWalk::children(expr) {
                        let _ = lower_expr(
                            &child,
                            type_of,
                            diagnostics,
                            method_name,
                            enums,
                            generic_constraints,
                            declaring,
                            enclosing,
                            pointer_bit_width,
                        );
                    }
                    HirExpression::Opaque {
                        raw: expr.clone(),
                        ty: t,
                        evidence: expr.evidence.clone(),
                    }
                }
            }
        }

        fn lower_local(
            local: &SemanticExpression,
            type_of: &mut dyn FnMut(&SemanticExpression) -> HirType,
        ) -> Option<HirExpression> {
            let SemanticExpressionKind::Local {
                id, preferred_name, ..
            } = &local.kind
            else {
                return None;
            };
            Some(HirExpression::Local {
                id: *id,
                name: match preferred_name {
                    Some(name) => name.to_string(),
                    None => format!("v{id}"),
                },
                ty: type_of(local),
                evidence: local.evidence.clone(),
            })
        }

        fn lower_assign(
            assign: &SemanticStatement,
            type_of: &mut dyn FnMut(&SemanticExpression) -> HirType,
            diagnostics: &mut Vec<HirDiagnostic>,
            method_name: &str,
            enums: Option<&dyn IEnumMemberNamer>,
            generic_constraints: Option<&dyn IGenericConstraintLookup>,
            declaring: &TypeKey,
            enclosing: &MethodKey,
            pointer_bit_width: i32,
        ) -> HirStatement {
            if let SemanticStatementKind::Assign { target, value } = &assign.kind {
                HirStatement::Assign {
                    target: lower_expr(
                        target,
                        type_of,
                        diagnostics,
                        method_name,
                        enums,
                        generic_constraints,
                        declaring,
                        enclosing,
                        pointer_bit_width,
                    ),
                    value: lower_expr(
                        value,
                        type_of,
                        diagnostics,
                        method_name,
                        enums,
                        generic_constraints,
                        declaring,
                        enclosing,
                        pointer_bit_width,
                    ),
                    evidence: assign.evidence.clone(),
                }
            } else {
                lower_semantic_stmt(
                    assign,
                    type_of,
                    diagnostics,
                    method_name,
                    enums,
                    generic_constraints,
                    declaring,
                    enclosing,
                    pointer_bit_width,
                )
            }
        }

        fn lower_semantic_stmt(
            semantic: &SemanticStatement,
            type_of: &mut dyn FnMut(&SemanticExpression) -> HirType,
            diagnostics: &mut Vec<HirDiagnostic>,
            method_name: &str,
            enums: Option<&dyn IEnumMemberNamer>,
            generic_constraints: Option<&dyn IGenericConstraintLookup>,
            declaring: &TypeKey,
            enclosing: &MethodKey,
            pointer_bit_width: i32,
        ) -> HirStatement {
            match &semantic.kind {
                SemanticStatementKind::Assign { target, value } => HirStatement::Assign {
                    target: lower_expr(
                        target,
                        type_of,
                        diagnostics,
                        method_name,
                        enums,
                        generic_constraints,
                        declaring,
                        enclosing,
                        pointer_bit_width,
                    ),
                    value: lower_expr(
                        value,
                        type_of,
                        diagnostics,
                        method_name,
                        enums,
                        generic_constraints,
                        declaring,
                        enclosing,
                        pointer_bit_width,
                    ),
                    evidence: semantic.evidence.clone(),
                },
                SemanticStatementKind::Expression { value } => HirStatement::Eval {
                    expression: lower_expr(
                        value,
                        type_of,
                        diagnostics,
                        method_name,
                        enums,
                        generic_constraints,
                        declaring,
                        enclosing,
                        pointer_bit_width,
                    ),
                    evidence: semantic.evidence.clone(),
                },
                SemanticStatementKind::Return { value } => HirStatement::Return {
                    value: value.as_ref().map(|v| {
                        lower_expr(
                            v,
                            type_of,
                            diagnostics,
                            method_name,
                            enums,
                            generic_constraints,
                            declaring,
                            enclosing,
                            pointer_bit_width,
                        )
                    }),
                    evidence: semantic.evidence.clone(),
                },
                SemanticStatementKind::Throw {
                    value, is_rethrow, ..
                } => HirStatement::Throw {
                    value: if *is_rethrow {
                        None
                    } else {
                        Some(lower_expr(
                            value,
                            type_of,
                            diagnostics,
                            method_name,
                            enums,
                            generic_constraints,
                            declaring,
                            enclosing,
                            pointer_bit_width,
                        ))
                    },
                    evidence: semantic.evidence.clone(),
                },
                _ => {
                    for root in SemanticExpressionWalk::roots(semantic) {
                        let _ = lower_expr(
                            &root,
                            type_of,
                            diagnostics,
                            method_name,
                            enums,
                            generic_constraints,
                            declaring,
                            enclosing,
                            pointer_bit_width,
                        );
                    }
                    HirStatement::Opaque {
                        raw: StructuredStatement::Semantic {
                            statement: semantic.clone(),
                            evidence: semantic.evidence.clone(),
                        },
                        evidence: semantic.evidence.clone(),
                    }
                }
            }
        }

        fn lower_block(
            block: &StructuredStatement,
            type_of: &mut dyn FnMut(&SemanticExpression) -> HirType,
            diagnostics: &mut Vec<HirDiagnostic>,
            method_name: &str,
            enums: Option<&dyn IEnumMemberNamer>,
            generic_constraints: Option<&dyn IGenericConstraintLookup>,
            declaring: &TypeKey,
            enclosing: &MethodKey,
            pointer_bit_width: i32,
        ) -> HirStatement {
            let StructuredStatement::Block {
                statements,
                evidence,
            } = block
            else {
                return HirStatement::Opaque {
                    raw: block.clone(),
                    evidence: block.evidence().clone(),
                };
            };
            let lowered: Vec<HirStatement> = statements
                .iter()
                .map(|s| {
                    lower_stmt(
                        s,
                        type_of,
                        diagnostics,
                        method_name,
                        enums,
                        generic_constraints,
                        declaring,
                        enclosing,
                        pointer_bit_width,
                    )
                })
                .collect();
            HirStatement::Block {
                statements: lowered,
                evidence: evidence.clone(),
            }
        }

        fn lower_stmt(
            stmt: &StructuredStatement,
            type_of: &mut dyn FnMut(&SemanticExpression) -> HirType,
            diagnostics: &mut Vec<HirDiagnostic>,
            method_name: &str,
            enums: Option<&dyn IEnumMemberNamer>,
            generic_constraints: Option<&dyn IGenericConstraintLookup>,
            declaring: &TypeKey,
            enclosing: &MethodKey,
            pointer_bit_width: i32,
        ) -> HirStatement {
            match stmt {
                StructuredStatement::Block { .. } => lower_block(
                    stmt,
                    type_of,
                    diagnostics,
                    method_name,
                    enums,
                    generic_constraints,
                    declaring,
                    enclosing,
                    pointer_bit_width,
                ),
                StructuredStatement::Semantic { statement, .. } => lower_semantic_stmt(
                    statement,
                    type_of,
                    diagnostics,
                    method_name,
                    enums,
                    generic_constraints,
                    declaring,
                    enclosing,
                    pointer_bit_width,
                ),
                StructuredStatement::If {
                    condition,
                    then,
                    otherwise,
                    evidence,
                } => HirStatement::If {
                    condition: lower_expr(
                        condition,
                        type_of,
                        diagnostics,
                        method_name,
                        enums,
                        generic_constraints,
                        declaring,
                        enclosing,
                        pointer_bit_width,
                    ),
                    then_block: Box::new(lower_block(
                        then,
                        type_of,
                        diagnostics,
                        method_name,
                        enums,
                        generic_constraints,
                        declaring,
                        enclosing,
                        pointer_bit_width,
                    )),
                    else_block: otherwise.as_ref().map(|e| {
                        Box::new(lower_block(
                            e,
                            type_of,
                            diagnostics,
                            method_name,
                            enums,
                            generic_constraints,
                            declaring,
                            enclosing,
                            pointer_bit_width,
                        ))
                    }),
                    evidence: evidence.clone(),
                },
                StructuredStatement::While {
                    condition,
                    body,
                    evidence,
                } => HirStatement::While {
                    condition: lower_expr(
                        condition,
                        type_of,
                        diagnostics,
                        method_name,
                        enums,
                        generic_constraints,
                        declaring,
                        enclosing,
                        pointer_bit_width,
                    ),
                    body: Box::new(lower_block(
                        body,
                        type_of,
                        diagnostics,
                        method_name,
                        enums,
                        generic_constraints,
                        declaring,
                        enclosing,
                        pointer_bit_width,
                    )),
                    evidence: evidence.clone(),
                },
                StructuredStatement::DoWhile {
                    body,
                    condition,
                    evidence,
                } => HirStatement::DoWhile {
                    body: Box::new(lower_block(
                        body,
                        type_of,
                        diagnostics,
                        method_name,
                        enums,
                        generic_constraints,
                        declaring,
                        enclosing,
                        pointer_bit_width,
                    )),
                    condition: lower_expr(
                        condition,
                        type_of,
                        diagnostics,
                        method_name,
                        enums,
                        generic_constraints,
                        declaring,
                        enclosing,
                        pointer_bit_width,
                    ),
                    evidence: evidence.clone(),
                },
                StructuredStatement::For {
                    initializer,
                    extra_initializers,
                    condition,
                    iterator,
                    extra_iterators,
                    body,
                    evidence,
                } => HirStatement::For {
                    initializer: Box::new(lower_assign(
                        initializer,
                        type_of,
                        diagnostics,
                        method_name,
                        enums,
                        generic_constraints,
                        declaring,
                        enclosing,
                        pointer_bit_width,
                    )),
                    extra_initializers: extra_initializers
                        .iter()
                        .map(|extra| {
                            lower_assign(
                                extra,
                                type_of,
                                diagnostics,
                                method_name,
                                enums,
                                generic_constraints,
                                declaring,
                                enclosing,
                                pointer_bit_width,
                            )
                        })
                        .collect(),
                    condition: lower_expr(
                        condition,
                        type_of,
                        diagnostics,
                        method_name,
                        enums,
                        generic_constraints,
                        declaring,
                        enclosing,
                        pointer_bit_width,
                    ),
                    iterator: Box::new(lower_assign(
                        iterator,
                        type_of,
                        diagnostics,
                        method_name,
                        enums,
                        generic_constraints,
                        declaring,
                        enclosing,
                        pointer_bit_width,
                    )),
                    extra_iterators: extra_iterators
                        .iter()
                        .map(|extra| {
                            lower_assign(
                                extra,
                                type_of,
                                diagnostics,
                                method_name,
                                enums,
                                generic_constraints,
                                declaring,
                                enclosing,
                                pointer_bit_width,
                            )
                        })
                        .collect(),
                    body: Box::new(lower_block(
                        body,
                        type_of,
                        diagnostics,
                        method_name,
                        enums,
                        generic_constraints,
                        declaring,
                        enclosing,
                        pointer_bit_width,
                    )),
                    evidence: evidence.clone(),
                },
                StructuredStatement::ForEach {
                    item,
                    collection,
                    body,
                    evidence,
                    typed_item,
                } => HirStatement::ForEach {
                    item: item.as_ref().and_then(|it| lower_local(it, type_of)),
                    collection: lower_expr(
                        collection,
                        type_of,
                        diagnostics,
                        method_name,
                        enums,
                        generic_constraints,
                        declaring,
                        enclosing,
                        pointer_bit_width,
                    ),
                    body: Box::new(lower_block(
                        body,
                        type_of,
                        diagnostics,
                        method_name,
                        enums,
                        generic_constraints,
                        declaring,
                        enclosing,
                        pointer_bit_width,
                    )),
                    evidence: evidence.clone(),
                    typed_item: *typed_item,
                },
                StructuredStatement::Using {
                    resource,
                    initializer,
                    body,
                    evidence,
                    is_lock,
                } => HirStatement::Using {
                    resource: lower_local(resource, type_of).unwrap_or_else(|| {
                        HirExpression::Opaque {
                            raw: (**resource).clone(),
                            ty: type_of(resource),
                            evidence: resource.evidence.clone(),
                        }
                    }),
                    initializer: lower_expr(
                        initializer,
                        type_of,
                        diagnostics,
                        method_name,
                        enums,
                        generic_constraints,
                        declaring,
                        enclosing,
                        pointer_bit_width,
                    ),
                    body: Box::new(lower_block(
                        body,
                        type_of,
                        diagnostics,
                        method_name,
                        enums,
                        generic_constraints,
                        declaring,
                        enclosing,
                        pointer_bit_width,
                    )),
                    evidence: evidence.clone(),
                    is_lock: *is_lock,
                },
                StructuredStatement::Switch {
                    selector,
                    cases,
                    default,
                    evidence,
                } => HirStatement::Switch {
                    selector: lower_expr(
                        selector,
                        type_of,
                        diagnostics,
                        method_name,
                        enums,
                        generic_constraints,
                        declaring,
                        enclosing,
                        pointer_bit_width,
                    ),
                    cases: cases
                        .iter()
                        .filter_map(|case| {
                            let StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence,
                                includes_default,
                            } = case
                            else {
                                return None;
                            };
                            Some(HirSwitchCase {
                                matches: matches
                                    .iter()
                                    .map(|m| {
                                        lower_expr(
                                            m,
                                            type_of,
                                            diagnostics,
                                            method_name,
                                            enums,
                                            generic_constraints,
                                            declaring,
                                            enclosing,
                                            pointer_bit_width,
                                        )
                                    })
                                    .collect(),
                                body: lower_block(
                                    body,
                                    type_of,
                                    diagnostics,
                                    method_name,
                                    enums,
                                    generic_constraints,
                                    declaring,
                                    enclosing,
                                    pointer_bit_width,
                                ),
                                evidence: evidence.clone(),
                                includes_default: *includes_default,
                            })
                        })
                        .collect(),
                    default: Box::new(lower_block(
                        default,
                        type_of,
                        diagnostics,
                        method_name,
                        enums,
                        generic_constraints,
                        declaring,
                        enclosing,
                        pointer_bit_width,
                    )),
                    evidence: evidence.clone(),
                },
                StructuredStatement::Try {
                    evidence, is_fault, ..
                } => HirStatement::Try {
                    body: {
                        let StructuredStatement::Try { body, .. } = stmt else {
                            unreachable!()
                        };
                        Box::new(lower_block(
                            body,
                            type_of,
                            diagnostics,
                            method_name,
                            enums,
                            generic_constraints,
                            declaring,
                            enclosing,
                            pointer_bit_width,
                        ))
                    },
                    catches: stmt
                        .try_all_catches()
                        .into_iter()
                        .map(|c| HirCatchClause {
                            body: lower_block(
                                &c.body,
                                type_of,
                                diagnostics,
                                method_name,
                                enums,
                                generic_constraints,
                                declaring,
                                enclosing,
                                pointer_bit_width,
                            ),
                            evidence: c.evidence.clone(),
                            exception: c
                                .exception
                                .as_ref()
                                .and_then(|ex| lower_local(ex, type_of)),
                            catch_type: c.catch_type.as_ref().map(|ct| {
                                HirType::from_constraint_with_pointer_width(
                                    ct,
                                    enums,
                                    generic_constraints,
                                    Some(declaring),
                                    Some(enclosing),
                                    pointer_bit_width,
                                )
                            }),
                            filter: c.filter.as_ref().map(|flt| {
                                lower_expr(
                                    flt,
                                    type_of,
                                    diagnostics,
                                    method_name,
                                    enums,
                                    generic_constraints,
                                    declaring,
                                    enclosing,
                                    pointer_bit_width,
                                )
                            }),
                        })
                        .collect(),
                    finally: stmt.try_effective_finally().map(|fin| {
                        Box::new(lower_block(
                            &fin,
                            type_of,
                            diagnostics,
                            method_name,
                            enums,
                            generic_constraints,
                            declaring,
                            enclosing,
                            pointer_bit_width,
                        ))
                    }),
                    evidence: evidence.clone(),
                    is_fault: *is_fault,
                },
                StructuredStatement::Break { evidence } => HirStatement::Break {
                    evidence: evidence.clone(),
                },
                StructuredStatement::Continue { evidence } => HirStatement::Continue {
                    evidence: evidence.clone(),
                },
                StructuredStatement::Label { name, evidence } => HirStatement::Label {
                    name: name.to_string(),
                    evidence: evidence.clone(),
                },
                StructuredStatement::Goto {
                    target_label,
                    evidence,
                } => HirStatement::Goto {
                    target_label: target_label.to_string(),
                    evidence: evidence.clone(),
                },
                StructuredStatement::GotoCase {
                    case_value,
                    evidence,
                } => HirStatement::GotoCase {
                    case_value: case_value.as_ref().map(|cv| {
                        lower_expr(
                            cv,
                            type_of,
                            diagnostics,
                            method_name,
                            enums,
                            generic_constraints,
                            declaring,
                            enclosing,
                            pointer_bit_width,
                        )
                    }),
                    evidence: evidence.clone(),
                },
                _ => HirStatement::Opaque {
                    raw: stmt.clone(),
                    evidence: stmt.evidence().clone(),
                },
            }
        }

        let method_name = method.method.to_string();
        let lowered = lower_block(
            &method.body,
            &mut type_of,
            &mut diagnostics,
            &method_name,
            enums,
            generic_constraints,
            declaring,
            enclosing,
            pointer_bit_width,
        );
        HirMethodBody {
            method: method.method.clone(),
            return_type,
            is_async,
            body: lowered,
            diagnostics,
        }
    }
}

/// C# `HirVerifier.IsLegalAsyncReturnType`.
fn is_legal_async_return_type(ty: &HirType) -> bool {
    if ty.kind == HirTypeKind::Void {
        return true;
    }
    let full = &ty.full_name;
    let core = match full.find('`') {
        Some(tick) => &full[..tick],
        None => full.as_str(),
    };
    matches!(
        core,
        "System.Threading.Tasks.Task"
            | "System.Threading.Tasks.ValueTask"
            | "Cysharp.Threading.Tasks.UniTask"
            | "Cysharp.Threading.Tasks.UniTaskVoid"
            | "UnityEngine.Awaitable"
    ) || core.ends_with("Task")
        || core.ends_with("TaskVoid")
        || core.ends_with("Awaitable")
}

// ===========================================================================
// HirLegalizer.cs — unified pre-emission legalization engine (Phase 4B)
// ===========================================================================

/// 统一发射前 HIR 合法化与 BCL 语义还原引擎（Phase 4B）：
/// 在 `CSharpStatementEmitter` / `CSharpExpressionEmitter` 打印任何语法树前，
/// 对结构化方法执行确定性、通用、严格保语义的 C# 合法化变换，从根源消灭常见编译错误与内联残留。
pub struct HirLegalizer;

impl HirLegalizer {
    /// C# `HirLegalizer.Legalize(StructuredMethod, IEnumMemberNamer?,
    /// IParameterNameLookup?)` — preserved E1 signature; body is the real port.
    pub fn legalize(
        method: &StructuredMethod,
        enum_members: Option<&dyn IEnumMemberNamer>,
        parameter_names: Option<&dyn IParameterNameLookup>,
    ) -> StructuredMethod {
        Self::legalize_with_context(
            method,
            enum_members,
            parameter_names,
            None,
            None,
            None,
            None,
            None,
        )
    }

    /// C# `HirLegalizer.Legalize(..., TargetAbi? targetAbi = null,
    /// IInstanceFieldLookup? instanceFields = null,
    /// IMethodSignatureLookup? signatures = null,
    /// Func<TypeKey, bool?>? isValueType = null,
    /// Func<MethodKey, int, string, bool>? ctorParamMapsDirectlyToField = null)`.
    pub fn legalize_with_context(
        method: &StructuredMethod,
        enum_members: Option<&dyn IEnumMemberNamer>,
        parameter_names: Option<&dyn IParameterNameLookup>,
        target_abi: Option<&TargetAbi>,
        instance_fields: Option<&dyn IInstanceFieldLookup>,
        signatures: Option<&dyn IMethodSignatureLookup>,
        is_value_type: Option<&dyn Fn(&TypeKey) -> Option<bool>>,
        ctor_param_maps_directly_to_field: Option<&dyn Fn(&MethodKey, i32, &str) -> bool>,
    ) -> StructuredMethod {
        let abi = TargetAbiSpecInfo::from_abi(target_abi);
        let mut local_types: HashMap<i32, TypeConstraint> =
            DeclaredMemberCollector::local_types(&method.body, method.locals.as_ref());
        let mut body = (*method.body).clone();
        let mut result = StructuredMethod {
            method: method.method.clone(),
            is_static: method.is_static,
            return_type: method.return_type.clone(),
            parameters: method.parameters.clone(),
            body: Box::new(StructuredStatement::Block {
                statements: Arc::from(Vec::<StructuredStatement>::new()),
                evidence: khymics_core::evidence::EvidenceSet::empty(),
            }),
            fallback: method.fallback,
            diagnostics: method.diagnostics.clone(),
            edge_coverage: method.edge_coverage.clone(),
            locals: method.locals.clone(),
        };

        // 1. 完整 BCL List<T>.Clear() 还原（双分支 IsReferenceOrContainsReferences 与顺序特化单分支）
        body = fold_list_clear_block(&body);

        // 2. FGS 泛型值类型 InitBlockUnaligned / CopyBlockUnaligned 链折叠 + 局部类型细化 + 死动态栈槽清理
        let mut refined_types: HashMap<i32, TypeConstraint> = HashMap::new();
        body = fold_fgs_copy_chains(
            &body,
            &mut local_types,
            &mut refined_types,
            enum_members,
            abi,
            instance_fields,
            signatures,
            is_value_type,
        );
        if !refined_types.is_empty() {
            for (id, refined) in &refined_types {
                local_types.insert(*id, refined.clone());
            }
            body = apply_refined_local_types(&body, &refined_types);
        }

        // 3. 构造器后紧邻的值类型字段/自动属性冗余写与占位实参回填（防止 CS1612 / CS8341 并恢复真实构造参数）
        body = fold_post_ctor_struct_writes(
            &body,
            &local_types,
            parameter_names,
            ctor_param_maps_directly_to_field,
        );

        // 4. 表达式级合法化：ARM64 位或空引用判等、(long)ref != 0、new Enum { value__ = k } 等
        body = rewrite_all_expressions(&body, &|expr| {
            legalize_expression(expr, &local_types, enum_members, is_value_type)
        });

        // 5. 若局部类型被 FGS 细化，同步更新 method.Locals（权威局部符号表）
        if !refined_types.is_empty() {
            if let Some(locals) = &result.locals {
                let mut cloned = khymics_core::ir::SemanticLocalTable::new();
                cloned.copy_from(locals);
                for (id, refined) in &refined_types {
                    if let Some(existing) = cloned.try_get(*id).cloned() {
                        let mut updated = existing;
                        updated.declared_type = refined.clone();
                        cloned.declare(updated);
                    }
                }
                result.locals = Some(cloned);
            }
        }

        result.body = Box::new(body);
        result
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// 1. Complete BCL List<T>.Clear() Refolding
// ═══════════════════════════════════════════════════════════════════════════

fn block_statements(stmt: &StructuredStatement) -> Option<&[StructuredStatement]> {
    match stmt {
        StructuredStatement::Block { statements, .. } => Some(statements),
        _ => None,
    }
}

fn block_with_statements(
    stmt: &StructuredStatement,
    statements: Vec<StructuredStatement>,
) -> StructuredStatement {
    match stmt {
        StructuredStatement::Block { evidence, .. } => StructuredStatement::Block {
            statements: Arc::from(statements),
            evidence: evidence.clone(),
        },
        _ => stmt.clone(),
    }
}

fn fold_list_clear_block(block: &StructuredStatement) -> StructuredStatement {
    let Some(raw_statements) = block_statements(block) else {
        return block.clone();
    };
    let mut changed = false;
    let mut stmts: Vec<StructuredStatement> = Vec::with_capacity(raw_statements.len());
    for raw in raw_statements.iter() {
        let mapped = map_child_blocks(raw, &mut |child| fold_list_clear_block(child));
        if !structured_same(&mapped, raw) {
            changed = true;
        }

        // 形态 A：if (RuntimeHelpers.IsReferenceOrContainsReferences<T>()) { ... list.Clear() ... } else { list.Clear(); }
        if let StructuredStatement::If {
            condition,
            then,
            otherwise: Some(else_block),
            ..
        } = &mapped
        {
            if let Some(negated) = is_runtime_helpers_ref_check(condition) {
                let (ref_branch, val_branch) = if negated {
                    (else_block.as_ref(), then.as_ref())
                } else {
                    (then.as_ref(), else_block.as_ref())
                };
                if let Some((list_receiver, list_type, ref_evidence)) =
                    match_ref_list_clear_branch(ref_branch)
                        .or_else(|| match_single_list_clear_branch(ref_branch))
                {
                    if match_simple_list_clear_branch(val_branch, &list_receiver) {
                        stmts.push(make_list_clear_statement(
                            &list_type,
                            list_receiver,
                            &ref_evidence,
                        ));
                        changed = true;
                        continue;
                    }
                }
            }
        }

        stmts.push(mapped);
    }

    // 形态 B：顺序特化形态（RuntimeHelpers.IsReferenceOrContainsReferences<ConcreteRef>() 已常量折叠为 true）
    let (folded, seq_changed) = fold_sequential_list_clear(stmts);
    if seq_changed {
        return block_with_statements(block, folded);
    }
    if changed {
        block_with_statements(block, folded)
    } else {
        block.clone()
    }
}

fn fold_sequential_list_clear(input: Vec<StructuredStatement>) -> (Vec<StructuredStatement>, bool) {
    if input.len() < 2 {
        return (input, false);
    }
    let mut changed = false;
    let mut output: Vec<StructuredStatement> = Vec::with_capacity(input.len());
    let mut i = 0usize;
    while i < input.len() {
        // 模式 B1：3 条语句：count = list.Count/_size; list.Clear()/_size=0; if (count > 0) Array.Clear(list._items, 0, count);
        if i + 2 < input.len() {
            if let (Some((count_local, cap_list)), Some((clr_list, clr_type, clr_ev))) = (
                try_match_list_count_capture(&input[i]),
                try_match_list_clear_or_size_zero(&input[i + 1]),
            ) {
                if same_expression(&cap_list, &clr_list)
                    && try_match_array_clear_guard(&input[i + 2], &clr_list, Some(&count_local))
                    && !local_used_in_range(&input, i + 3, local_id(&count_local).unwrap_or(-1))
                {
                    output.push(make_list_clear_statement(&clr_type, clr_list, &clr_ev));
                    changed = true;
                    i += 3;
                    continue;
                }
                if same_expression(&cap_list, &clr_list)
                    && try_match_array_clear_guard(&input[i + 2], &clr_list, Some(&count_local))
                {
                    // 确保 countLocal 在后续语句里不再被读（否则仍保留 count 捕获）
                    output.push(input[i].clone());
                    output.push(make_list_clear_statement(&clr_type, clr_list, &clr_ev));
                    changed = true;
                    i += 3;
                    continue;
                }
            }
        }

        // 模式 B2：2 条语句：list.Clear(); if (count >= 1) Array.Clear(list._items, 0, count);
        if i + 1 < input.len() {
            if let Some((clr_list, clr_type, clr_ev)) = try_match_list_clear_or_size_zero(&input[i])
            {
                if try_match_array_clear_guard(&input[i + 1], &clr_list, None) {
                    output.push(make_list_clear_statement(&clr_type, clr_list, &clr_ev));
                    changed = true;
                    i += 2;
                    continue;
                }
            }
        }

        // 模式 B3：2 条语句：int count = list.Count; if (count >= 1) { list.Clear(); Array.Clear(list._items, 0, count); }
        if i + 1 < input.len() {
            if let Some((count_local3, cap_list3)) = try_match_list_count_capture(&input[i]) {
                if let StructuredStatement::If {
                    condition,
                    then,
                    otherwise: None,
                    ..
                } = &input[i + 1]
                {
                    if is_positive_count_condition(condition, &count_local3) {
                        if let Some((clr_type3, clr_ev3)) =
                            try_match_clear_and_array_clear_pair(then, &cap_list3, &count_local3)
                        {
                            if local_used_in_range(
                                &input,
                                i + 2,
                                local_id(&count_local3).unwrap_or(-1),
                            ) {
                                output.push(input[i].clone());
                            }
                            output.push(make_list_clear_statement(
                                &clr_type3,
                                cap_list3.clone(),
                                &clr_ev3,
                            ));
                            changed = true;
                            i += 2;
                            continue;
                        }
                    }
                }
            }
        }

        // 模式 B4：单条 if (list.Count >= 1) { list.Clear(); Array.Clear(list._items, 0, ...); }
        if let StructuredStatement::If {
            condition,
            then,
            otherwise: None,
            ..
        } = &input[i]
        {
            if let Some((clr_list4, clr_type4, clr_ev4)) = try_match_direct_array_clear_block(then)
            {
                if mentions_receiver(condition, &clr_list4) {
                    output.push(make_list_clear_statement(
                        &clr_type4,
                        clr_list4.clone(),
                        &clr_ev4,
                    ));
                    changed = true;
                    i += 1;
                    continue;
                }
            }
        }

        // 模式 B5：早退形态：if ([!]RuntimeHelpers.IsReferenceOrContainsReferences<T>()) { list.Clear(); return; } list.Clear();
        if i + 1 < input.len() && i + 2 == input.len() {
            if let StructuredStatement::If {
                condition,
                then,
                otherwise: None,
                ..
            } = &input[i]
            {
                if is_runtime_helpers_ref_check(condition).is_some()
                    && match_list_clear_and_return(then).is_some()
                {
                    let (early_list, early_type, early_ev) =
                        match_list_clear_and_return(then).unwrap();
                    if let Some((tail_list, _, _)) =
                        try_match_list_clear_or_size_zero(&input[i + 1])
                    {
                        if same_expression(&early_list, &tail_list) {
                            output.push(make_list_clear_statement(
                                &early_type,
                                early_list.clone(),
                                &early_ev,
                            ));
                            changed = true;
                            i += 2;
                            continue;
                        }
                    }
                }
            }
        }

        output.push(input[i].clone());
        i += 1;
    }
    (output, changed)
}

fn is_runtime_helpers_ref_check(condition: &SemanticExpression) -> Option<bool> {
    let mut negated = false;
    let mut current: &SemanticExpression = condition;
    while let SemanticExpressionKind::Unary { operator, operand } = &current.kind {
        if operator.as_ref() != "!" {
            break;
        }
        negated = !negated;
        current = operand;
    }
    if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &current.kind
    {
        if let Some(rv) = SemanticConstants::try_int64(right) {
            if rv == 0 {
                if operator.as_ref() == "==" {
                    negated = !negated;
                }
                current = left;
            }
        } else if let Some(lv) = SemanticConstants::try_int64(left) {
            if lv == 0 {
                if operator.as_ref() == "==" {
                    negated = !negated;
                }
                current = right;
            }
        }
    }
    if let SemanticExpressionKind::Call {
        display_name,
        method,
        ..
    } = &current.kind
    {
        if display_name.as_ref() == "IsReferenceOrContainsReferences"
            || display_name.as_ref()
                == "System.Runtime.CompilerServices.RuntimeHelpers.IsReferenceOrContainsReferences"
        {
            return Some(negated);
        }
        if let Some(key) = method {
            if key.name.as_ref() == "IsReferenceOrContainsReferences" {
                return Some(negated);
            }
        }
    }
    None
}

fn core_without_version_writes(block: &StructuredStatement) -> Vec<StructuredStatement> {
    match block_statements(block) {
        Some(stmts) => stmts
            .iter()
            .filter(|s| !is_list_version_write(s))
            .cloned()
            .collect(),
        None => Vec::new(),
    }
}

fn match_ref_list_clear_branch(
    branch: &StructuredStatement,
) -> Option<(SemanticExpression, TypeKey, EvidenceSet)> {
    // 跳过可能残留的 _version 写
    let core = core_without_version_writes(branch);
    if core.len() == 3 {
        if let (Some((count_local, cap_list)), Some((clr_list, clr_type, clr_ev))) = (
            try_match_list_count_capture(&core[0]),
            try_match_list_clear_or_size_zero(&core[1]),
        ) {
            if same_expression(&cap_list, &clr_list)
                && try_match_array_clear_guard(&core[2], &clr_list, Some(&count_local))
            {
                return Some((clr_list, clr_type, clr_ev));
            }
        }
    }
    if core.len() == 2 {
        if let Some((clr_list, clr_type, clr_ev)) = try_match_list_clear_or_size_zero(&core[0]) {
            if try_match_array_clear_guard(&core[1], &clr_list, None) {
                return Some((clr_list, clr_type, clr_ev));
            }
        }
        if let Some((count_local3, cap_list3)) = try_match_list_count_capture(&core[0]) {
            if let StructuredStatement::If {
                condition,
                then,
                otherwise: None,
                ..
            } = &core[1]
            {
                if is_positive_count_condition(condition, &count_local3) {
                    if let Some((clr_type3, clr_ev3)) =
                        try_match_clear_and_array_clear_pair(then, &cap_list3, &count_local3)
                    {
                        return Some((cap_list3, clr_type3, clr_ev3));
                    }
                }
            }
        }
    }
    None
}

fn match_list_clear_and_return(
    block: &StructuredStatement,
) -> Option<(SemanticExpression, TypeKey, EvidenceSet)> {
    let core = core_without_version_writes(block);
    if core.len() != 2 {
        return None;
    }
    let (receiver, list_type, evidence) = try_match_list_clear_or_size_zero(&core[0])?;
    let is_bare_return = matches!(
        &core[1],
        StructuredStatement::Semantic {
            statement: SemanticStatement {
                kind: SemanticStatementKind::Return { value: None },
                ..
            },
            ..
        }
    );
    if is_bare_return {
        Some((receiver, list_type, evidence))
    } else {
        None
    }
}

fn match_single_list_clear_branch(
    branch: &StructuredStatement,
) -> Option<(SemanticExpression, TypeKey, EvidenceSet)> {
    let core = core_without_version_writes(branch);
    if core.len() == 1 {
        try_match_list_clear_or_size_zero(&core[0])
    } else {
        None
    }
}

fn match_simple_list_clear_branch(
    branch: &StructuredStatement,
    expected_receiver: &SemanticExpression,
) -> bool {
    let core = core_without_version_writes(branch);
    core.len() == 1
        && try_match_list_clear_or_size_zero(&core[0])
            .is_some_and(|(actual, _, _)| same_expression(&actual, expected_receiver))
}

fn is_list_version_write(statement: &StructuredStatement) -> bool {
    if let StructuredStatement::Semantic {
        statement:
            SemanticStatement {
                kind: SemanticStatementKind::Assign { target, .. },
                ..
            },
        ..
    } = statement
    {
        if let SemanticExpressionKind::Field { key, .. } = &target.kind {
            return key.name.as_ref() == "_version"
                && CollectionAddFolding::is_list(&key.declaring_type);
        }
    }
    false
}

fn try_match_list_count_capture(
    statement: &StructuredStatement,
) -> Option<(Arc<SemanticExpression>, SemanticExpression)> {
    let SemanticStatementKind::Assign { target, value } = semantic_kind_of(statement)? else {
        return None;
    };
    if !matches!(&target.kind, SemanticExpressionKind::Local { .. }) {
        return None;
    }
    // _size field form
    if let SemanticExpressionKind::Field {
        key,
        receiver: Some(field_recv),
        ..
    } = &value.kind
    {
        if key.name.as_ref() == "_size" && CollectionAddFolding::is_list(&key.declaring_type) {
            return Some((target.clone(), (**field_recv).clone()));
        }
    }
    // Count property/call form
    if let SemanticExpressionKind::Call {
        display_name,
        receiver: Some(call_recv),
        arguments,
        method,
        ..
    } = &value.kind
    {
        if (display_name.as_ref() == "get_Count" || display_name.as_ref() == "Count")
            && arguments.is_empty()
        {
            let method_ok = method
                .as_ref()
                .is_some_and(|k| CollectionAddFolding::is_list(&k.declaring_type));
            let recv_ok = matches!(&call_recv.ty, TypeConstraint::ManagedReference { ty: Some(t), .. } if CollectionAddFolding::is_list(t));
            if method_ok || recv_ok {
                return Some((target.clone(), (**call_recv).clone()));
            }
        }
    }
    None
}

fn try_match_list_clear_or_size_zero(
    statement: &StructuredStatement,
) -> Option<(SemanticExpression, TypeKey, EvidenceSet)> {
    // `list.Clear();` expression form
    if let StructuredStatement::Semantic {
        statement:
            SemanticStatement {
                kind: SemanticStatementKind::Expression { value },
                evidence,
            },
        ..
    } = statement
    {
        if let SemanticExpressionKind::Call {
            display_name,
            receiver: Some(call_recv),
            arguments,
            method,
            ..
        } = &value.kind
        {
            if display_name.as_ref() == "Clear" && arguments.is_empty() {
                if let Some(key) = method {
                    if CollectionAddFolding::is_list(&key.declaring_type) {
                        return Some((
                            (**call_recv).clone(),
                            key.declaring_type.clone(),
                            evidence.clone(),
                        ));
                    }
                }
                if let TypeConstraint::ManagedReference { ty: Some(t), .. } = &call_recv.ty {
                    if CollectionAddFolding::is_list(t) {
                        return Some(((**call_recv).clone(), t.clone(), evidence.clone()));
                    }
                }
            }
        }
    }
    // `_size = 0;` assign form
    if let SemanticStatementKind::Assign { target, value } = semantic_kind_of(statement)? {
        if let SemanticExpressionKind::Field {
            key,
            receiver: Some(field_recv),
            ..
        } = &target.kind
        {
            if key.name.as_ref() == "_size"
                && CollectionAddFolding::is_list(&key.declaring_type)
                && SemanticConstants::try_int64(value).is_some_and(|z| z == 0)
            {
                let evidence = semantic_evidence_of(statement);
                return Some(((**field_recv).clone(), key.declaring_type.clone(), evidence));
            }
        }
    }
    None
}

fn try_match_array_clear_guard(
    statement: &StructuredStatement,
    list_receiver: &SemanticExpression,
    expected_count_local: Option<&Arc<SemanticExpression>>,
) -> bool {
    let StructuredStatement::If {
        condition,
        then,
        otherwise: None,
        ..
    } = statement
    else {
        return false;
    };
    if let Some(count_local) = expected_count_local {
        if !is_positive_count_condition(condition, count_local) {
            return false;
        }
    }
    let inner = core_without_version_writes(then);
    inner.len() == 1 && is_array_clear_list_items(&inner[0], list_receiver, expected_count_local)
}

fn try_match_clear_and_array_clear_pair(
    block: &StructuredStatement,
    list_receiver: &SemanticExpression,
    count_local: &Arc<SemanticExpression>,
) -> Option<(TypeKey, EvidenceSet)> {
    let inner = core_without_version_writes(block);
    if inner.len() == 2 {
        if let Some((r1, lt1, ev1)) = try_match_list_clear_or_size_zero(&inner[0]) {
            if same_expression(&r1, list_receiver)
                && is_array_clear_list_items(&inner[1], list_receiver, Some(count_local))
            {
                return Some((lt1, ev1));
            }
        }
        if is_array_clear_list_items(&inner[0], list_receiver, Some(count_local)) {
            if let Some((r2, lt2, ev2)) = try_match_list_clear_or_size_zero(&inner[1]) {
                if same_expression(&r2, list_receiver) {
                    return Some((lt2, ev2));
                }
            }
        }
    }
    None
}

fn try_match_direct_array_clear_block(
    block: &StructuredStatement,
) -> Option<(SemanticExpression, TypeKey, EvidenceSet)> {
    let inner = core_without_version_writes(block);
    if inner.len() == 2 {
        if let Some((r1, lt1, ev1)) = try_match_list_clear_or_size_zero(&inner[0]) {
            if is_array_clear_list_items(&inner[1], &r1, None) {
                return Some((r1, lt1, ev1));
            }
        }
    }
    None
}

fn is_array_clear_list_items(
    statement: &StructuredStatement,
    list_receiver: &SemanticExpression,
    expected_count_local: Option<&Arc<SemanticExpression>>,
) -> bool {
    let SemanticStatementKind::Expression { value } = (match semantic_kind_of(statement) {
        Some(kind) => kind,
        None => return false,
    }) else {
        return false;
    };
    // NOTE(port): guard the refutable Call destructuring — non-Call values
    // are simply not array-clear calls.
    let SemanticExpressionKind::Call {
        method,
        display_name,
        arguments,
        ..
    } = &value.kind
    else {
        return false;
    };
    if arguments.len() != 3 {
        return false;
    }
    let is_array_clear = method.as_ref().is_some_and(|k| {
        k.name.as_ref() == "Clear"
            && k.declaring_type.namespace.as_ref() == "System"
            && k.declaring_type.name.as_ref() == "Array"
    }) || matches!(
        display_name.as_ref(),
        "Clear" | "Array.Clear" | "System.Array.Clear"
    );
    if !is_array_clear {
        return false;
    }
    let SemanticExpressionKind::Field {
        key,
        receiver: Some(items_recv),
        ..
    } = &arguments[0].kind
    else {
        return false;
    };
    if key.name.as_ref() != "_items"
        || !CollectionAddFolding::is_list(&key.declaring_type)
        || !same_expression(items_recv, list_receiver)
    {
        return false;
    }
    if !SemanticConstants::try_int64(&arguments[1]).is_some_and(|v| v == 0) {
        return false;
    }
    if let Some(count_local) = expected_count_local {
        let len_expr = unwrap_trivial_cast(&arguments[2]);
        return matches!(&len_expr.kind, SemanticExpressionKind::Local { id, .. } if Some(*id) == local_id_of(count_local));
    }
    true
}

fn is_positive_count_condition(
    condition: &SemanticExpression,
    count_local: &Arc<SemanticExpression>,
) -> bool {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &condition.kind
    else {
        return false;
    };
    let Some(count_id) = local_id_of(count_local) else {
        return false;
    };
    let left_unwrapped = unwrap_trivial_cast(left);
    let right_unwrapped = unwrap_trivial_cast(right);
    if let SemanticExpressionKind::Local { id, .. } = &left_unwrapped.kind {
        if *id == count_id {
            if let Some(rv) = SemanticConstants::try_int64(&right_unwrapped) {
                return (matches!(operator.as_ref(), ">=" | ">=u") && rv == 1)
                    || (matches!(operator.as_ref(), ">" | ">u" | "!=") && rv == 0);
            }
        }
    }
    if let SemanticExpressionKind::Local { id, .. } = &right_unwrapped.kind {
        if *id == count_id {
            if let Some(lv) = SemanticConstants::try_int64(&left_unwrapped) {
                return (matches!(operator.as_ref(), "<=" | "<=u") && lv == 1)
                    || (matches!(operator.as_ref(), "<" | "<u" | "!=") && lv == 0);
            }
        }
    }
    false
}

fn make_list_clear_statement(
    list_type: &TypeKey,
    receiver: SemanticExpression,
    evidence: &EvidenceSet,
) -> StructuredStatement {
    let void_type = TypeConstraint::ManagedValue {
        ty: TypeKey::new("", "System", "Void"),
        evidence: evidence.clone(),
    };
    let call = SemanticExpression::new(
        SemanticExpressionKind::Call {
            method: Some(MethodKey::new(list_type.clone(), "Clear")),
            display_name: Arc::from("Clear"),
            receiver: Some(Arc::new(receiver)),
            arguments: Arc::from(Vec::<SemanticExpression>::new()),
            dispatch: CallDispatch::Direct,
            parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
            structure_return: None,
            inlined_accessor: Default::default(),
            inlined_field: None,
            hidden_method_info: None,
            runtime_method_stack_offset: None,
            generic_arguments_proven: false,
            instance_value_return: None,
            usage_instance: None,
            receiver_read: None,
            limited_argument: None,
            is_fully_shared_callee: false,
            shared_generic_pointer_param_mask: 0,
        },
        void_type,
        evidence.clone(),
    );
    StructuredStatement::Semantic {
        statement: SemanticStatement {
            kind: SemanticStatementKind::Expression {
                value: Arc::new(call),
            },
            evidence: evidence.clone(),
        },
        evidence: evidence.clone(),
    }
}
