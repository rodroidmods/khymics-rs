//! Port of `Khymics.Decompiler/Emit/CSharpConstants.cs` (51 lines).
//!
//! C# `Literal(object?) -> ExpressionSyntax?` becomes a `TokenStream` with
//! the same text (Roslyn `SyntaxFactory.Literal` spelling: `U`/`L`/`UL`
//! suffixes, `m` suffix for decimal, non-finite floats as
//! `float.NaN`/`double.PositiveInfinity`/… member accesses).
//!
//! Contract adaptation (no existing Rust consumer — lead wires): C# takes a
//! boxed `object?`; Rust has two closed constant shapes in the workspace, so
//! the port exposes all three faithfully-shaped entry points:
//! [`CSharpConstants::literal`] over the explicit [`ConstantInput`] mirror of
//! the C# switch arms (the only one that can carry `decimal`, which neither
//! `ConstValue` nor `BlobValue` has — see deviations), plus
//! [`CSharpConstants::literal_const_value`] (`khymics_core::ir::ConstValue`)
//! and [`CSharpConstants::literal_blob`] (`BlobValue` from metadata readers).
//! `literal`/`literal_const_value`/`literal_blob` return `None` exactly where
//! C# returns `null` (unmodelled runtime types).
//!
//! Deviations:
//! - `decimal`: `ConstValue`/`BlobValue` have no Decimal variant in Rust, so
//!   the C# `decimal` arm is reachable only via `ConstantInput::Decimal`
//!   (caller supplies the invariant-culture text; `m` is appended here).
//! - Roslyn float literal text ends in `F`; the token text produced here
//!   does the same (`1.5f`, `2.0f`). Negative literals are single negative
//!   number tokens in Roslyn; the token-stream lexer re-splits the sign as
//!   its own token when re-parsed by the sidecar (same value, same parse).

use khymics_core::ir::ConstValue;
use khymics_cst::TokenStream;
use khymics_frontend::metadata::metadata_blob_reader::BlobValue;

use super::csharp_type_renderer::token_stream_from_text;

/// Mirror of the C# `object?` switch arms in `CSharpConstants.Literal`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ConstantInput<'a> {
    Null,
    Bool(bool),
    Char(char),
    Str(&'a str),
    SByte(i8),
    Byte(u8),
    Int16(i16),
    UInt16(u16),
    Int32(i32),
    UInt32(u32),
    Int64(i64),
    UInt64(u64),
    /// Invariant-culture decimal text (e.g. `"1.5"`); `m` appended here.
    Decimal(&'a str),
    Float(f32),
    Double(f64),
}

pub struct CSharpConstants;

impl CSharpConstants {
    /// C# `Literal(object?)`.
    pub fn literal(value: &ConstantInput) -> Option<TokenStream> {
        let text = match value {
            ConstantInput::Null => "null".to_string(),
            ConstantInput::Bool(truth) => {
                if *truth {
                    "true".to_string()
                } else {
                    "false".to_string()
                }
            }
            ConstantInput::Char(character) => char_literal(*character),
            ConstantInput::Str(text) => string_literal(text),
            ConstantInput::SByte(number) => number.to_string(),
            ConstantInput::Byte(number) => number.to_string(),
            ConstantInput::Int16(number) => number.to_string(),
            ConstantInput::UInt16(number) => number.to_string(),
            ConstantInput::Int32(number) => number.to_string(),
            ConstantInput::UInt32(number) => format!("{number}U"),
            ConstantInput::Int64(number) => format!("{number}L"),
            ConstantInput::UInt64(number) => format!("{number}UL"),
            ConstantInput::Decimal(text) => format!("{text}m"),
            ConstantInput::Float(number) if number.is_finite() => float_literal(*number),
            ConstantInput::Double(number) if number.is_finite() => double_literal(*number),
            // C# `NonFinite(FloatKeyword/DoubleKeyword, IsNaN, > 0)`.
            ConstantInput::Float(number) => non_finite(false, number.is_nan(), *number > 0.0),
            ConstantInput::Double(number) => non_finite(true, number.is_nan(), *number > 0.0),
        };
        Some(token_stream_from_text(&text))
    }

    /// `Literal` over the IR constant shape. `ConstValue::Type`/`Undef`/`Other`
    /// have no C# arm (the C# switch falls to `_ => null` for a boxed
    /// `Type`/unknown object), so they return `None`.
    pub fn literal_const_value(value: &ConstValue) -> Option<TokenStream> {
        Self::literal(&match value {
            ConstValue::Null => ConstantInput::Null,
            ConstValue::Bool(v) => ConstantInput::Bool(*v),
            ConstValue::Char(v) => ConstantInput::Char(*v),
            ConstValue::I8(v) => ConstantInput::SByte(*v),
            ConstValue::I16(v) => ConstantInput::Int16(*v),
            ConstValue::I32(v) => ConstantInput::Int32(*v),
            ConstValue::I64(v) => ConstantInput::Int64(*v),
            ConstValue::U8(v) => ConstantInput::Byte(*v),
            ConstValue::U16(v) => ConstantInput::UInt16(*v),
            ConstValue::U32(v) => ConstantInput::UInt32(*v),
            ConstValue::U64(v) => ConstantInput::UInt64(*v),
            ConstValue::F32(v) => ConstantInput::Float(*v),
            ConstValue::F64(v) => ConstantInput::Double(*v),
            ConstValue::Str(text) => ConstantInput::Str(text),
            ConstValue::Type(_) | ConstValue::Undef | ConstValue::Other(_) => return None,
        })
    }

    /// `Literal` over a metadata default-value blob. Every `BlobValue`
    /// variant has a C# arm (boxed blob values are bool/char/int/float/
    /// string), so this never returns `None` today; the `Option` keeps the
    /// C# signature shape.
    pub fn literal_blob(value: &BlobValue) -> Option<TokenStream> {
        Self::literal(&match value {
            BlobValue::Bool(v) => ConstantInput::Bool(*v),
            BlobValue::Char(v) => ConstantInput::Char(*v),
            BlobValue::SByte(v) => ConstantInput::SByte(*v),
            BlobValue::Byte(v) => ConstantInput::Byte(*v),
            BlobValue::Int16(v) => ConstantInput::Int16(*v),
            BlobValue::UInt16(v) => ConstantInput::UInt16(*v),
            BlobValue::Int32(v) => ConstantInput::Int32(*v),
            BlobValue::UInt32(v) => ConstantInput::UInt32(*v),
            BlobValue::Int64(v) => ConstantInput::Int64(*v),
            BlobValue::UInt64(v) => ConstantInput::UInt64(*v),
            BlobValue::Single(v) => ConstantInput::Float(*v),
            BlobValue::Double(v) => ConstantInput::Double(*v),
            BlobValue::String(v) => ConstantInput::Str(v),
        })
    }
}

/// C# `NonFinite`: `float.NaN` / `float.PositiveInfinity` / … member access
/// over the predefined keyword type.
fn non_finite(is_double: bool, nan: bool, positive: bool) -> String {
    let type_name = if is_double { "double" } else { "float" };
    let member = if nan {
        "NaN"
    } else if positive {
        "PositiveInfinity"
    } else {
        "NegativeInfinity"
    };
    format!("{type_name}.{member}")
}

/// Roslyn `SyntaxFactory.Literal(float)` text: round-trip digits + `f`.
fn float_literal(value: f32) -> String {
    let mut text = format!("{value}");
    if !text.contains(['.', 'e', 'E']) {
        text.push_str(".0");
    }
    text.push('f');
    text
}

/// Roslyn `SyntaxFactory.Literal(double)` text: a double literal must read
/// as floating point (`.0` appended when the round-trip text is integral).
fn double_literal(value: f64) -> String {
    let mut text = format!("{value}");
    if !text.contains(['.', 'e', 'E']) {
        text.push_str(".0");
    }
    text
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

fn char_literal(character: char) -> String {
    let mut out = String::new();
    out.push('\'');
    push_escaped(&mut out, character, '\'');
    out.push('\'');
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
