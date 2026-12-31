//! Port of `Khymics.Decompiler/Emit/CSharpExpressionPrimitives.cs` (591 lines).
//!
//! Contract (existing call sites in `csharp_expression_emitter.rs` and
//! `csharp_statement_emitter.rs`):
//! `CSharpExpressionPrimitives::constant(&SemanticExpression,
//! Option<&dyn IEnumMemberNamer>) -> TokenStream`.
//! C# takes a `SemanticExpression.Constant` record; Rust takes the whole
//! expression and matches the `Constant` kind (a non-constant input —
//! unreachable at the C# call sites — falls back to `default(T)`, the C#
//! switch's `_` arm).
//!
//! Roslyn mapping: every `ExpressionSyntax` the C# builds becomes its
//! source text, tokenized once at the end via
//! `csharp_type_renderer::token_stream_from_text` (the sidecar re-parses).
//! `SyntaxFactory.Literal(...)` values become their Roslyn literal text;
//! `ParseExpression`/`ParseName`/`CastExpression`/`MemberAccessExpression`/
//! `BinaryExpression`/`PrefixUnaryExpression` become the equivalent text.
//! `BinaryKind`/`UnaryKind` (C# `SyntaxKind` returns) become
//! `Option<&'static str>` operator tokens — the token text the existing
//! mirrors in `csharp_expression_emitter.rs` already use.
//!
//! Deviations:
//! - `decimal` constants: `ConstValue` has no Decimal variant in Rust, so
//!   the C# `decimal` arms of the value switch are unreachable (documented
//!   at the switch).
//! - `HasUnityMathf`: C# consults the `CSharpCoercion.IsValueType` session
//!   hook (`null` hook ⇒ true; hook present ⇒ `UnityEngine.Mathf` must exist).
//!   Wired through `CSharpCoercion::is_value_type_hook_present` / `is_value_type`.
//! - Float `R`-format text: Rust `Display` is also shortest round-trip
//!   (never exponent form); inside the `TryNiceFloat` magnitude gate the
//!   spellings agree (same documented caveat as the existing mirrors in
//!   `csharp_expression_emitter.rs`).
//! - `ConstantPoolFolding.TryIntegerBitsForEmit/TryNiceFloat` are not
//!   exported from `khymics-passes`; the local mirrors below are copies of
//!   the established mirrors in `csharp_expression_emitter.rs` /
//!   `csharp_statement_emitter.rs`.

use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, Signedness, TypeConstraint,
};
use khymics_core::model::TypeKey;
use khymics_cst::TokenStream;
use khymics_passes::semantics::semantic_constants::SemanticConstants;
use khymics_passes::semantics::shared_generic_placeholders;
use khymics_passes::structuring::structuring_options::IEnumMemberNamer;

use super::csharp_names::CSharpNames;
use super::csharp_type_renderer::{CSharpTypeRenderer, token_stream_from_text};
use super::enum_member_namer::EnumMemberNamer;

pub struct CSharpExpressionPrimitives;

impl CSharpExpressionPrimitives {
    /// C# `Constant(SemanticExpression.Constant, IEnumMemberNamer?)`.
    pub fn constant(
        expression: &SemanticExpression,
        enums: Option<&dyn IEnumMemberNamer>,
    ) -> TokenStream {
        let (value, ty) = match &expression.kind {
            SemanticExpressionKind::Constant { value, .. } => (value, &expression.ty),
            // C# cannot receive a non-Constant here; `_ => DefaultExpression`.
            _ => {
                return token_stream_from_text(&format!(
                    "default({})",
                    storage_name(&expression.ty)
                ));
            }
        };
        token_stream_from_text(&Self::constant_text(value, ty, expression, enums))
    }

    fn constant_text(
        value: &ConstValue,
        ty: &TypeConstraint,
        expression: &SemanticExpression,
        enums: Option<&dyn IEnumMemberNamer>,
    ) -> String {
        // Reference-position integer 0 is the null reference.
        if matches!(ty, TypeConstraint::ManagedReference { .. })
            && is_integer_value(value)
            && SemanticConstants::try_int64(expression) == Some(0)
        {
            return "null".to_string();
        }

        if CSharpTypeRenderer::is_character(ty) {
            if let Some(code) = character_code(value) {
                return char_literal(code);
            }
        }

        // Float-typed bit-pattern constants are written as IEEE literals —
        // by typing only, never by value shape.
        if !matches!(value, ConstValue::F32(_) | ConstValue::F64(_)) {
            if let TypeConstraint::Float { width, .. } = ty {
                if let Some(float_bits) = try_integer_bits_for_emit(value) {
                    if *width == 64 {
                        let as_double = f64::from_bits(float_bits as u64);
                        if !as_double.is_nan() {
                            return double_text(as_double);
                        }
                    } else if let Some(nice) = try_nice_float(float_bits) {
                        return float_text(nice);
                    } else if float_bits <= u32::MAX {
                        let as_single = f32::from_bits(float_bits);
                        if !as_single.is_nan() {
                            return float_text(as_single);
                        }
                    }
                }
            }
        }

        if should_emit_enum_bits(ty, enums) && is_integer_value(value) {
            return unsigned_bits(integer_bits(value), ty, enums);
        }

        if let TypeConstraint::ManagedValue { ty: key, .. } = ty {
            if key.namespace.as_ref() == "System"
                && matches!(key.name.as_ref(), "IntPtr" | "UIntPtr")
                && is_integer_value(value)
            {
                return unsigned_bits(integer_bits(value), ty, enums);
            }
        }

        if let ConstValue::U64(bits) = value {
            return unsigned_bits(*bits, ty, enums);
        }

        if let Some(typed) = reinterpreted(value, ty) {
            return unsigned_bits(typed, ty, enums);
        }

        if let ConstValue::F64(wide) = value {
            if (*wide as f32) as f64 == *wide && CSharpTypeRenderer::render_name(ty) == "float" {
                return float_text(*wide as f32);
            }
        }

        match value {
            ConstValue::Null => "null".to_string(),
            ConstValue::Bool(truth) => {
                if *truth {
                    "true".to_string()
                } else {
                    "false".to_string()
                }
            }
            ConstValue::Char(character) => char_literal(*character),
            ConstValue::Str(text) => string_literal(text),
            ConstValue::F32(number) => float_text(*number),
            ConstValue::F64(number) => double_text(*number),
            // C# `decimal` arm: unreachable — ConstValue has no Decimal.
            ConstValue::I8(number) => number.to_string(),
            ConstValue::U8(number) => number.to_string(),
            ConstValue::I16(number) => number.to_string(),
            ConstValue::U16(number) => number.to_string(),
            ConstValue::I32(number) => {
                well_known_integer(*number as i64, 32, true).unwrap_or_else(|| number.to_string())
            }
            ConstValue::U32(number) => well_known_integer(*number as i64, 32, false)
                .unwrap_or_else(|| format!("{number}U")),
            ConstValue::I64(number) => {
                well_known_integer(*number, 64, true).unwrap_or_else(|| format!("{number}L"))
            }
            ConstValue::U64(number) => well_known_integer(*number as i64, 64, false)
                .unwrap_or_else(|| format!("{number}UL")),
            // C# `_ => DefaultExpression(RenderStorage(type))`.
            ConstValue::Type(_) | ConstValue::Undef | ConstValue::Other(_) => {
                format!("default({})", storage_name(ty))
            }
        }
    }

    /// C# `BinaryKind(string) -> SyntaxKind`: the C# operator token.
    pub fn binary_kind(operation: &str) -> Option<&'static str> {
        Some(match operation {
            "+" | "+f" => "+",
            "-" | "-f" => "-",
            "*" | "*f" => "*",
            "/" | "/f" => "/",
            "%" => "%",
            "&" => "&",
            "|" => "|",
            "^" => "^",
            "&&" => "&&",
            "||" => "||",
            "??" => "??",
            "<<" => "<<",
            ">>" => ">>",
            ">>>" => ">>>",
            "==" => "==",
            "!=" => "!=",
            "<" => "<",
            "<=" => "<=",
            ">" => ">",
            ">=" => ">=",
            _ => return None,
        })
    }

    /// C# `UnaryKind(string) -> SyntaxKind`: the C# operator token.
    pub fn unary_kind(operation: &str) -> Option<&'static str> {
        Some(match operation {
            "-" => "-",
            "+" => "+",
            "!" => "!",
            "~" => "~",
            "++" => "++",
            "--" => "--",
            _ => return None,
        })
    }

    /// C# `Numeric(string) -> ParseExpression(text)`.
    pub fn numeric(text: &str) -> TokenStream {
        token_stream_from_text(text)
    }
}

// ---------------------------------------------------------------------------
// Helpers (C# private statics).
// ---------------------------------------------------------------------------

fn storage_name(ty: &TypeConstraint) -> String {
    let name = CSharpTypeRenderer::render_name(ty);
    if name == "void" {
        "object".to_string()
    } else {
        name
    }
}

fn is_integer_value(value: &ConstValue) -> bool {
    matches!(
        value,
        ConstValue::I8(_)
            | ConstValue::I16(_)
            | ConstValue::I32(_)
            | ConstValue::I64(_)
            | ConstValue::U8(_)
            | ConstValue::U16(_)
            | ConstValue::U32(_)
            | ConstValue::U64(_)
    )
}

/// C# `ShouldEmitEnumBits`.
fn should_emit_enum_bits(ty: &TypeConstraint, enums: Option<&dyn IEnumMemberNamer>) -> bool {
    match ty {
        TypeConstraint::Enum { .. } => true,
        TypeConstraint::ManagedValue { ty: key, .. } => {
            enums.is_some_and(|enums| enums.is_enum(key))
        }
        _ => false,
    }
}

/// C# `EnumMemberNamer.Bits(value)` with the `TryInt64` fallback.
fn integer_bits(value: &ConstValue) -> u64 {
    EnumMemberNamer::bits_const_value(value).unwrap_or_else(|| {
        SemanticConstants::try_int64_value(value)
            .map(|signed| signed as u64)
            .unwrap_or(0)
    })
}

/// C# `Reinterpreted(constant)`: the value's bits at its typing's width,
/// `None` when the value does not fit that width (no silent truncation).
fn reinterpreted(value: &ConstValue, ty: &TypeConstraint) -> Option<u64> {
    let TypeConstraint::Integer {
        width, signedness, ..
    } = ty
    else {
        return None;
    };
    let signed_value = match value {
        ConstValue::I8(v) => *v as i64,
        ConstValue::I16(v) => *v as i64,
        ConstValue::I32(v) => *v as i64,
        ConstValue::I64(v) => *v,
        ConstValue::U8(v) => *v as i64,
        ConstValue::U16(v) => *v as i64,
        ConstValue::U32(v) => *v as i64,
        _ => return None,
    };
    if fits(signed_value, *width, *signedness) {
        Some(signed_value as u64)
    } else {
        None
    }
}

fn fits(value: i64, width: i32, _signedness: Signedness) -> bool {
    if width == 1 {
        value == 0 || value == 1
    } else if width >= 64 {
        true
    } else if width > 1 {
        value >= -(1i64 << (width - 1)) && value <= ((1u64 << width) - 1) as i64
    } else {
        false
    }
}

fn character_code(value: &ConstValue) -> Option<char> {
    if let ConstValue::Char(character) = value {
        return Some(*character);
    }
    let code = SemanticConstants::try_int64_value(value)?;
    if (0..=char::MAX as i64).contains(&code) {
        char::from_u32(code as u32)
    } else {
        None
    }
}

/// C# `UnsignedBits(ulong, TypeConstraint, IEnumMemberNamer?)` — pattern
/// order preserved exactly.
fn unsigned_bits(value: u64, ty: &TypeConstraint, enums: Option<&dyn IEnumMemberNamer>) -> String {
    match ty {
        TypeConstraint::Integer {
            width,
            signedness,
            is_character,
            ..
        } => {
            if *is_character {
                char_literal(char::from_u32((value & 0xFFFF) as u32).unwrap_or('\0'))
            } else if *width == 1 {
                if value == 0 {
                    "false".to_string()
                } else {
                    "true".to_string()
                }
            } else if *width <= 8 && *signedness == Signedness::Unsigned {
                (value as u8).to_string()
            } else if *width <= 8 {
                (value as i8).to_string()
            } else if *width <= 16 && *signedness == Signedness::Unsigned {
                (value as u16).to_string()
            } else if *width <= 16 {
                (value as i16).to_string()
            } else if *width <= 32 && *signedness == Signedness::Unsigned {
                let v = value as u32;
                well_known_integer(v as i64, 32, false).unwrap_or_else(|| format!("{v}U"))
            } else if *width <= 32 {
                let v = value as i32;
                well_known_integer(v as i64, 32, true).unwrap_or_else(|| v.to_string())
            } else if *signedness == Signedness::Unsigned {
                let v = value as i64;
                well_known_integer(v, 64, false).unwrap_or_else(|| format!("{value}UL"))
            } else {
                let v = value as i64;
                well_known_integer(v, 64, true).unwrap_or_else(|| format!("{v}L"))
            }
        }
        TypeConstraint::Float { width, .. } => {
            if *width == 32 {
                float_text(f32::from_bits(value as u32))
            } else {
                double_text(f64::from_bits(value))
            }
        }
        TypeConstraint::NativePointer { .. } if CSharpTypeRenderer::is_pointer(ty) => {
            if value == 0 {
                "null".to_string()
            } else {
                format!("({})0x{value:X}UL", CSharpTypeRenderer::render_name(ty))
            }
        }
        TypeConstraint::NativePointer { .. } => {
            if value == 0 {
                "0".to_string()
            } else {
                format!("unchecked((nint)0x{value:X}UL)")
            }
        }
        TypeConstraint::ManagedReference {
            ty: Some(enum_type),
            ..
        } if enums.is_some_and(|e| e.is_enum(enum_type)) => enum_constant(enum_type, value, enums),
        TypeConstraint::ManagedReference { .. } if value == 0 => "null".to_string(),
        TypeConstraint::ManagedReference { .. } | TypeConstraint::ManagedByRef { .. } => {
            unknown_bits(value, ty)
        }
        TypeConstraint::ManagedValue { ty: key, .. } if key.full_name() == "System.Boolean" => {
            if value == 0 {
                "false".to_string()
            } else {
                "true".to_string()
            }
        }
        TypeConstraint::ManagedValue { ty: key, .. } if key.full_name() == "System.Single" => {
            float_text(f32::from_bits(value as u32))
        }
        TypeConstraint::ManagedValue { ty: key, .. } if key.full_name() == "System.Double" => {
            double_text(f64::from_bits(value))
        }
        TypeConstraint::ManagedValue { ty: key, .. }
            if key.namespace.as_ref() == "System"
                && matches!(key.name.as_ref(), "IntPtr" | "UIntPtr") =>
        {
            let keyword = if key.name.as_ref() == "IntPtr" {
                "nint"
            } else {
                "nuint"
            };
            format!("unchecked(({keyword})0x{value:X}UL)")
        }
        TypeConstraint::ManagedValue { ty: key, .. }
            if key.namespace.as_ref() == "System"
                && matches!(
                    key.name.as_ref(),
                    "SByte"
                        | "Byte"
                        | "Int16"
                        | "UInt16"
                        | "Int32"
                        | "UInt32"
                        | "Int64"
                        | "UInt64"
                        | "Char"
                ) =>
        {
            format!(
                "unchecked(({})0x{value:X}UL)",
                CSharpTypeRenderer::render_name(ty)
            )
        }
        TypeConstraint::Enum { ty: key, .. } => enum_constant(key, value, enums),
        TypeConstraint::ManagedValue { ty: key, evidence } => {
            if let Some((placeholder_width, placeholder_sign)) =
                shared_generic_placeholders::enum_underlying(key)
            {
                let integer_ty = TypeConstraint::Integer {
                    width: placeholder_width,
                    signedness: placeholder_sign,
                    evidence: evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                };
                unsigned_bits(value, &integer_ty, enums)
            } else if enums.is_some_and(|e| e.is_enum(key)) {
                enum_constant(key, value, enums)
            } else if value == 0 && CSharpTypeRenderer::is_nullable(key) {
                "null".to_string()
            } else if value == 0 {
                format!("default({})", storage_name(ty))
            } else if enums.is_none()
                && key.namespace.as_ref() != "System"
                && key.namespace.as_ref() != "UnityEngine"
            {
                format!("({}){}", storage_name(ty), value as i64)
            } else {
                unknown_bits(value, ty)
            }
        }
        _ => format!("{value}UL"),
    }
}

/// C# `UnknownBits`.
fn unknown_bits(value: u64, ty: &TypeConstraint) -> String {
    let mut rendered = CSharpTypeRenderer::render_name(ty);
    if rendered == "void" {
        rendered = "object".to_string();
    }
    format!("Il2CppIntrinsics.Unknown<{rendered}>(\"非零托管位模式\", 0x{value:X}UL)")
}

/// C# `EnumConstant(TypeKey, ulong, IEnumMemberNamer?)`.
fn enum_constant(ty: &TypeKey, value: u64, enums: Option<&dyn IEnumMemberNamer>) -> String {
    let type_name = CSharpTypeRenderer::render_name_key(ty);
    let member = |name: &str| -> String {
        format!(
            "{type_name}.{}",
            CSharpNames::identifier(Some(name), "Value")
        )
    };
    let underlying = enums.and_then(|e| e.underlying(ty));
    let mut bits = value;
    if let Some((width, _)) = underlying {
        if width < 64 {
            bits &= (1u64 << width) - 1;
        }
    }
    // Named(bits) -> (text, is_combination)
    let named = |candidate: u64| -> Option<(String, bool)> {
        if let Some(name) = enums.and_then(|e| e.try_name(ty, candidate)) {
            return Some((member(&name), false));
        }
        if let Some(names) = enums.and_then(|e| e.try_combination(ty, candidate)) {
            if names.is_empty() {
                return None;
            }
            let mut combined = member(&names[0]);
            for name in &names[1..] {
                combined = format!("{combined} | {}", member(name));
            }
            return Some((combined, true));
        }
        None
    };
    if let Some((text, _)) = named(bits) {
        return text;
    }
    if let Some((width, _)) = underlying {
        let complement = if width >= 64 {
            !bits
        } else {
            !bits & ((1u64 << width) - 1)
        };
        if complement != 0 {
            if let Some((cleared, is_combination)) = named(complement) {
                return if is_combination {
                    format!("~({cleared})")
                } else {
                    format!("~{cleared}")
                };
            }
        }
    }
    let number = match underlying {
        Some((width, true)) if width < 64 && width >= 1 && (bits >> (width - 1)) & 1 != 0 => {
            (bits as i64 - (1i64 << width)).to_string()
        }
        Some((_, false)) => bits.to_string(),
        _ => (bits as i64).to_string(),
    };
    if number.starts_with('-') {
        format!("({type_name})({number})")
    } else {
        format!("({type_name}){number}")
    }
}

/// C# `WellKnownInteger(long, int, bool)`.
fn well_known_integer(value: i64, width: i32, signed: bool) -> Option<String> {
    let keyword = match (width, signed) {
        (32, true) => "int",
        (32, false) => "uint",
        (64, true) => "long",
        _ => "ulong",
    };
    let member = match (width, signed, value) {
        (32, true, v) if v == i32::MAX as i64 => "MaxValue",
        (32, false, v) if v == u32::MAX as i64 => "MaxValue",
        (64, true, i64::MAX) => "MaxValue",
        (64, false, -1) => "MaxValue",
        (32, true, v) if v == i32::MIN as i64 => "MinValue",
        (64, true, i64::MIN) => "MinValue",
        _ => return None,
    };
    Some(format!("{keyword}.{member}"))
}

/// C# `HasUnityMathf`: hook absent (standalone) or metadata knows `UnityEngine.Mathf`.
fn has_unity_mathf() -> bool {
    if !crate::csharp_coercion::CSharpCoercion::is_value_type_hook_present() {
        return true;
    }
    let key = khymics_core::model::TypeKey::new("", "UnityEngine", "Mathf");
    crate::csharp_coercion::CSharpCoercion::is_value_type(&key).is_some()
}

/// C# `Float(float)`.
fn float_text(value: f32) -> String {
    if value.is_nan() {
        return "float.NaN".to_string();
    }
    if value == f32::INFINITY {
        return "float.PositiveInfinity".to_string();
    }
    if value == f32::NEG_INFINITY {
        return "float.NegativeInfinity".to_string();
    }
    if let Some(named) = bcl_single_name(value.to_bits()) {
        return named;
    }
    // HasUnityMathf: 钩子未装（独立单测）或元数据里确有 UnityEngine.Mathf 时才写回。
    if has_unity_mathf()
        && let Some(named) = unity_single_name(value)
    {
        return named;
    }
    if value.is_sign_negative() {
        format!("-{}f", float_body(value.abs()))
    } else {
        format!("{}f", float_body(value))
    }
}

/// C# `Double(double)`.
fn double_text(value: f64) -> String {
    if value.is_nan() {
        return "double.NaN".to_string();
    }
    if value == f64::INFINITY {
        return "double.PositiveInfinity".to_string();
    }
    if value == f64::NEG_INFINITY {
        return "double.NegativeInfinity".to_string();
    }
    if let Some(named) = double_name(value.to_bits()) {
        return named;
    }
    if value.is_sign_negative() {
        format!("-{}", double_body(value.abs()))
    } else {
        double_body(value)
    }
}

/// Round-trip body of a non-negative float (no `f` suffix).
fn float_body(value: f32) -> String {
    // C# `ToString("R")` short forms: `0`, `1`, `0.1`, `1E-06`; the `f` suffix comes from
    // the caller. Forcing `.0` produced `0.0f`/`1.0f` where C# prints `0f`/`1f`.
    dotnet_shortest(&format!("{value:e}"), 9)
}

/// C# `DoubleText`.
fn double_body(value: f64) -> String {
    let text = dotnet_shortest(&format!("{value:e}"), 17);
    if text.contains(['.', 'e', 'E']) {
        text
    } else {
        format!("{text}.0")
    }
}

/// .NET `ToString("R")` (shortest round-trip, general notation) from Rust's
/// shortest `{:e}` form `d[.ddd]e±x`: fixed notation for exponents in
/// `[-4, max_fixed_exponent)`, scientific (`1E-06`, `1E+07`) otherwise.
/// `Single.ToString("R")` uses the G9 exponent rule (fixed below 1E+09),
/// `Double.ToString("R")` the G17 one (fixed below 1E+17).
pub(crate) fn dotnet_shortest(scientific: &str, max_fixed_exponent: i32) -> String {
    let (mantissa, exponent) = scientific.split_once('e').expect("exponent form");
    let exponent: i32 = exponent.parse().expect("exponent digits");
    let negative = mantissa.starts_with('-');
    let mantissa = mantissa.strip_prefix('-').unwrap_or(mantissa);
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    let digits = digits.trim_end_matches('0');
    let digits = if digits.is_empty() { "0" } else { digits };

    let body = if exponent >= -4 && exponent < max_fixed_exponent {
        if exponent >= 0 {
            let integer = exponent as usize + 1;
            if integer >= digits.len() {
                format!("{digits}{}", "0".repeat(integer - digits.len()))
            } else {
                format!("{}.{}", &digits[..integer], &digits[integer..])
            }
        } else {
            format!("0.{}{digits}", "0".repeat((-exponent - 1) as usize))
        }
    } else {
        let mut text = String::new();
        text.push_str(&digits[..1]);
        if digits.len() > 1 {
            text.push('.');
            text.push_str(&digits[1..]);
        }
        let sign = if exponent < 0 { '-' } else { '+' };
        format!("{text}E{sign}{:02}", exponent.abs())
    };

    if negative { format!("-{body}") } else { body }
}

fn signed_text(sign: f64, text: String) -> String {
    if sign < 0.0 { format!("-{text}") } else { text }
}

/// C# `BuildBclSingleNames`: float.MaxValue/MinValue by bits.
fn bcl_single_name(bits: u32) -> Option<String> {
    if bits == f32::MAX.to_bits() {
        Some("float.MaxValue".to_string())
    } else if bits == f32::MIN.to_bits() {
        Some("float.MinValue".to_string())
    } else {
        None
    }
}

/// C# `BuildUnitySingleNames` (π-family `UnityEngine.Mathf.*` names).
fn unity_single_name(value: f32) -> Option<String> {
    let pi = std::f32::consts::PI;
    let deg2rad = pi * 2.0 / 360.0;
    let rad2deg = 1.0 / deg2rad;
    for sign in [1.0f32, -1.0] {
        let signed = |text: &str| -> String {
            if sign < 0.0 {
                format!("-{text}")
            } else {
                text.to_string()
            }
        };
        if value == sign * pi {
            return Some(signed("UnityEngine.Mathf.PI"));
        }
        if value == deg2rad * sign || value == sign * deg2rad {
            return Some(signed("UnityEngine.Mathf.Deg2Rad"));
        }
        if value == sign * rad2deg {
            return Some(signed("UnityEngine.Mathf.Rad2Deg"));
        }
        if value == pi * (sign * 2.0) {
            return Some(format!("UnityEngine.Mathf.PI * {}", float_text(sign * 2.0)));
        }
        if value == pi * (sign * 0.5) {
            return Some(format!("UnityEngine.Mathf.PI * {}", float_text(sign * 0.5)));
        }
    }
    None
}

/// C# `BuildDoubleNames`.
fn double_name(bits: u64) -> Option<String> {
    if bits == f64::MAX.to_bits() {
        return Some("double.MaxValue".to_string());
    }
    if bits == f64::MIN.to_bits() {
        return Some("double.MinValue".to_string());
    }
    let value = f64::from_bits(bits);
    for sign in [1.0f64, -1.0] {
        if value == sign * std::f64::consts::PI {
            return Some(signed_text(sign, "System.Math.PI".to_string()));
        }
        if value == sign * std::f64::consts::E {
            return Some(signed_text(sign, "System.Math.E".to_string()));
        }
        if value == std::f64::consts::PI * (sign * 2.0) {
            return Some(format!("System.Math.PI * {}", double_text(sign * 2.0)));
        }
        if value == std::f64::consts::PI * (sign * 0.5) {
            return Some(format!("System.Math.PI * {}", double_text(sign * 0.5)));
        }
    }
    None
}

fn char_literal(character: char) -> String {
    let mut out = String::new();
    out.push('\'');
    push_escaped(&mut out, character, '\'');
    out.push('\'');
    out
}

fn string_literal(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for character in text.chars() {
        push_escaped(&mut out, character, '"');
    }
    out.push('"');
    out
}

fn push_escaped(out: &mut String, character: char, quote: char) {
    match character {
        '\\' => out.push_str("\\\\"),
        '\n' => out.push_str("\\n"),
        '\r' => out.push_str("\\r"),
        '\t' => out.push_str("\\t"),
        '\0' => out.push_str("\\0"),
        c if c == quote => {
            out.push('\\');
            out.push(c);
        }
        c if c.is_control() => {
            out.push_str(&format!("\\u{:04x}", c as u32));
        }
        c => out.push(c),
    }
}

// ---------------------------------------------------------------------------
// Local mirrors of ConstantPoolFolding (same copies as in
// csharp_expression_emitter.rs / csharp_statement_emitter.rs).
// ---------------------------------------------------------------------------

fn try_integer_bits_for_emit(value: &ConstValue) -> Option<u32> {
    match value {
        ConstValue::I32(v) => Some(*v as u32),
        ConstValue::U32(v) => Some(*v),
        ConstValue::I64(v) if *v >= i32::MIN as i64 && *v <= u32::MAX as i64 => Some(*v as u32),
        ConstValue::U64(v) if *v <= u32::MAX as u64 => Some(*v as u32),
        // C# `TryIntegerBits` has no byte/sbyte/short/ushort arms.
        _ => None,
    }
}

fn try_nice_float(bits: u32) -> Option<f32> {
    if bits == 0x7F80_0000 {
        return Some(f32::INFINITY);
    }
    if bits == 0xFF80_0000 {
        return Some(f32::NEG_INFINITY);
    }
    let exponent = (bits >> 23) & 0xFF;
    if exponent == 0 || exponent == 255 {
        return None;
    }
    let value = f32::from_bits(bits);
    if !value.is_finite() {
        return None;
    }
    if is_well_known_float_local(value) {
        return Some(value);
    }
    let magnitude = value.abs();
    if magnitude < 1e-8 || magnitude > 1e7 {
        return None;
    }
    if significant_digits_local(&format!("{value}")) <= 6 {
        return Some(value);
    }
    if is_well_known_float_local(value) || is_simple_ratio_local(value) {
        Some(value)
    } else {
        None
    }
}

fn significant_digits_local(text: &str) -> usize {
    let mantissa = text
        .split(['E', 'e'])
        .next()
        .unwrap_or(text)
        .trim_start_matches(['-', '+'])
        .replace('.', "");
    mantissa.trim_matches('0').len()
}

fn bits_near_local(left: i32, right: i32, slack: i32) -> bool {
    // i32 inputs widened to i64: right +- slack is at most 2^32, far from
    // the i64 bounds, so there is nothing to guard against (the old
    // `i64::MAX - slack` guard itself overflowed for negative slack).
    // A negative slack yields an empty interval, i.e. false.
    let left = left as i64;
    let right = right as i64;
    let slack = slack as i64;
    let max = right + slack;
    let min = right - slack;
    left >= min && left <= max
}

fn is_well_known_float_local(value: f32) -> bool {
    let bits = value.to_bits() as i32;
    for known in well_known_floats_local() {
        if bits_near_local(bits, known.to_bits() as i32, 2)
            || bits_near_local(bits, (-known).to_bits() as i32, 2)
        {
            return true;
        }
    }
    false
}

fn is_simple_ratio_local(value: f32) -> bool {
    let bits = value.to_bits() as i32;
    let same = |candidate: f32| bits_near_local(bits, candidate.to_bits() as i32, 1);
    for denominator in 2..=360i32 {
        for numerator in 1..=16i32 {
            if same(numerator as f32 / denominator as f32)
                || same(-(numerator as f32) / denominator as f32)
            {
                return true;
            }
        }
    }
    for denominator in [512i32, 1000, 1024] {
        for numerator in 1..=16i32 {
            if same(numerator as f32 / denominator as f32)
                || same(-(numerator as f32) / denominator as f32)
            {
                return true;
            }
        }
    }
    false
}

fn well_known_floats_local() -> [f32; 18] {
    [
        std::f32::consts::PI,
        -std::f32::consts::PI,
        std::f32::consts::FRAC_PI_2,
        -std::f32::consts::FRAC_PI_2,
        std::f32::consts::PI * 1.5,
        -(std::f32::consts::PI * 1.5),
        std::f32::consts::PI * 2.0,
        -(std::f32::consts::PI * 2.0),
        std::f32::consts::PI / 180.0,
        180.0 / std::f32::consts::PI,
        2.0f32.sqrt() - 1.0,
        2.0f32.sqrt(),
        2.0f32.sqrt() / 2.0,
        4.0 * (2.0f32.sqrt() - 1.0) / 3.0,
        f32::MAX,
        1e-5,
        1e-6,
        1e-7,
    ]
}
