//! Port of `Khymics/Khymics.Decompiler/Emit/CSharpExpressionEmitter.cs` — PART 1.
//!
//! C# range ported: lines 1..=4793 (through the end of `EmitAppended`).
//! Boundary chosen: the next member is `ConstantText` (C# line 4799), so
//! part 1 ends cleanly inside the `impl` block at the PART2 marker with no
//! closing brace; the part-2 agent appends the remaining methods
//! (C# 4795..9416) and the closing brace.
//!
//! Roslyn → token-stream mapping (established E1, applies file-wide):
//! - Every `*Syntax` value becomes a `khymics_cst::TokenStream` with the same
//!   token texts. `SyntaxFactory.BinaryExpression(kind, l, r)` becomes the
//!   flat token sequence `l ++ [op] ++ r`; `PrefixUnaryExpression` becomes
//!   `[op] ++ operand`; `ParenthesizedExpression(e)` becomes `paren(e)`
//!   (unconditional, as in C#); casts become `(` type `)` operand with the
//!   operand parenthesized exactly where C# writes `Parenthesized(...)`.
//! - `SyntaxKind` values are carried as the C# operator token text
//!   (`binary_kind_token` / `unary_kind_token` below, mirroring
//!   `CSharpExpressionPrimitives.BinaryKind`/`UnaryKind`, which the E1 stub
//!   of `csharp_expression_primitives` does not yet expose — see gaps).
//!   `Precedence(kind)` / `Precedence(expression)` / `OperandOf` /
//!   `NeedsParentheses` / `IsArithmetic` / `EmitOperand(expr, kind, isRight)`
//!   (C# lines 6856..6949, i.e. part-2 range) are already defined in part 1
//!   as `precedence_of_op` / `precedence_of_stream` / `operand_of_stream` /
//!   `needs_parentheses_stream` / `is_arithmetic_op` / the `emit_operand`
//!   method — part 2 must NOT redefine them. Node-kind tests on
//!   already-emitted syntax (`CastExpressionSyntax`,
//!   `BinaryExpressionSyntax`, …) are token tests (`split_cast_binary`,
//!   `top_level_binary_op`, …).
//! - Records-with (`binary with { Left = … }`) become clones with the named
//!   `SemanticExpressionKind` fields / `ty` replaced (`binary_with` etc.).
//! - `object?` constant payloads become `ConstValue`; `SemanticConstants`
//!   goes through `khymics_passes::semantics::semantic_constants`.
//!
//! PART-2 SURFACES this part calls (defined by the part-2 agent, same impl):
//!   emit_storage, emit_residue_argument, try_emit_variable,
//!   try_emit_boolean_as, converts_implicitly, is_enum_value_field,
//!   retype_enum_tree, whole_of_sole_field, as_closed_instance,
//!   trace_dropped_placeholder_assign, trace_invoke (optional),
//!   statics: try_by_ref_call_value_type(&SemanticExpression),
//!   string_result_type, is_abi_placeholder, is_managed_string,
//!   can_emit_field_directly;
//!   emit_field(&SemanticExpression, bool), emit_new_object,
//!   emit_new_array, emit_lambda, emit_await, emit_intrinsic, emit_unknown
//!   (each `(&self, &SemanticExpression) -> TokenStream` except emit_field),
//!   emit_generic_intrinsic(&TypeConstraint, &str, Vec<TokenStream>)
//!   (associated), splat_float(&SemanticExpression) -> Option<SemanticExpression>
//!   (associated), collection_element_result(&self, &SemanticExpression),
//!   try_peel_boolean_conversion(&SemanticExpression, &SemanticExpression)
//!   -> Option<SemanticExpression> (associated),
//!   member_receiver(&self, &SemanticExpression),
//!   receiver_as(&self, &SemanticExpression, &TypeKey),
//!   member_name(&self, &str, &SemanticExpression) -> TokenStream,
//!   can_emit_method_directly(&MethodKey) -> bool (associated),
//!   has_inferable_type_arguments(&SemanticExpression) -> bool (associated),
//!   can_invoke_directly(&self, &SemanticExpression) -> bool,
//!   needs_receiver_cast, is_nameable_here, narrowed_declaring_type
//!   (associated), needs_declaring_type_cast, needs_hiding_cast,
//!   needs_enum_integer_cast, needs_primitive_cast,
//!   visible_arguments(&self, &SemanticExpression) -> Vec<SemanticExpression>,
//!   emit_argument(&self, &SemanticExpression, &SemanticExpression, usize),
//!   as_declared(&self, &SemanticExpression, &SemanticExpression, usize),
//!   emit_base_call, try_emit_delegate_invoke, try_emit_type_from_handle,
//!   try_emit_unbound_named_call (each `(&self, &SemanticExpression) ->
//!   Option<TokenStream>`), try_emit_float_modulo(&self, &Call),
//!   constant_text(&SemanticExpression) -> SemanticExpression (associated),
//!   is_string_concat(&SemanticExpression) -> bool (associated).
//!   `CSharpTypeArgumentElision.Annotate` is the identity on a TokenStream
//!   (Roslyn annotations have no token-stream carrier), so part 1 does not
//!   call it.
//!
//! Sibling-surface gaps (E1 stubs lack these C# members; local mirrors
//! below, to be re-pointed when the sibling waves land):
//! - `CSharpNames.{AccessorProperty, IndexerArity, EventAccessor(tuple)}`
//!   → local `accessor_property_of` / `indexer_arity_of` /
//!   `event_accessor_of` (CSharpNames.cs:336/237/261) built on the stub
//!   `identifier`.
//! - `CSharpExpressionPrimitives.{BinaryKind, UnaryKind}` → local
//!   `binary_kind_token` / `unary_kind_token`.
//! - `CSharpSymbolNames.{AllowThis, TryParameter, IsDefined,
//!   DeclaredParameterType}` are absent from the E3 stub contract, so
//!   `EmitParameter`/`EmitLocal`/`DeclaredType` approximate: `-1` parameter
//!   is `this`, otherwise `parameter()`/`local()` name lookup is used
//!   unconditionally (no Unknown-intrinsic fallback), and
//!   `DeclaredParameterType` returns `None`. Re-point when E3 lands.
//! - `CSharpCoercion.TypeHierarchy` hook face (`type_hierarchy_answers`)
//!   is private in `csharp_coercion.rs` → local `type_hierarchy` stub
//!   never answers (the C# behaviour with no hook installed); see the
//!   NOTE(port) on the stub. `SoleField` goes through the public
//!   `CSharpCoercion::sole_field_key` hook face.
//! - `sig_is_assignable_to` has no C# `IMethodSignatureLookup` counterpart
//!   (no `IsAssignableTo` member); the two `needs_declaring_type_cast`
//!   call sites keep the interface-default `false` — see NOTE(port) there.
//! - `ConstantPoolFolding.TryIntegerBitsForEmit/TryNiceFloat`:
//!   `khymics-passes` `ConstantPoolFolding` exposes neither (only the
//!   folding pass's private `is_nice_float`, different semantics), so the
//!   statement-emitter mirrors are duplicated locally as
//!   `try_integer_bits_for_emit` / `try_nice_float` (roadmap item 8 NOT
//!   re-homed; no shared equivalent exists). Float spelling itself is
//!   delegated to `CSharpExpressionPrimitives::constant` (E2 sibling);
//!   the digit-count test inside `try_nice_float` uses Rust `Display`
//!   instead of C# `"R"` — inside the 1e-8..1e7 magnitude gate the
//!   significant-digit counts agree (same note as csharp_statement_emitter).

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use khymics_core::evidence::{EvidenceSet, EvidenceSourceKind};
use khymics_core::ir::inlined_accessor_kind::InlinedAccessorKind;
use khymics_core::ir::typeof_name::TypeofName;
use khymics_core::ir::{
    ByRefDirection, CallDispatch, ConstValue, ManagedArrayType, SemanticAbi, SemanticConversions,
    SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk, SemanticLocalRenumbering,
    SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint, TypeConstraintShape,
};
use khymics_core::model::{FieldKey, MethodKey, TypeKey, WellKnownBclMembers};
use khymics_cst::TokenStream;
use khymics_frontend::disasm::tail_unmerging::TailUnmerging;
use khymics_passes::analysis::origins::origin_trace::OriginTrace;
use khymics_passes::semantics::arm64_bitfield_semantics::Arm64BitfieldSemantics;
use khymics_passes::semantics::array_addressing::ArrayAddressing;
use khymics_passes::semantics::by_ref_parameter_access_folding::ByRefParameterAccessFolding;
use khymics_passes::semantics::delegate_invoke_folding::DelegateInvokeFolding;
use khymics_passes::semantics::delegate_types::DelegateTypes;
use khymics_passes::semantics::float_to_int_sentinel::FloatToIntSentinel;
use khymics_passes::semantics::float_to_int_sentinel_fold::FloatToIntSentinelFold;
use khymics_passes::semantics::method_info_call_folding::MethodInfoCallFolding;
use khymics_passes::semantics::named_call_intrinsic_folding::NamedCallIntrinsicFolding;
use khymics_passes::semantics::printed_generic_type_keys::PrintedGenericTypeKeys;
use khymics_passes::semantics::semantic_constants::SemanticConstants;
use khymics_passes::semantics::semantic_dump::SemanticDump;
use khymics_passes::semantics::semantic_substitution::SemanticSubstitution;
use khymics_passes::semantics::shared_generic_placeholders;
use khymics_passes::semantics::shared_generic_use_folding::SharedGenericUseFolding;
use khymics_passes::semantics::unknown_call_census::UnknownCallCensus;
use khymics_passes::structuring::flow_equivalence::{FlowEquivalence, StructuralEquality};
use khymics_passes::structuring::ref_local_binding::RefLocalBinding;
use khymics_passes::structuring::structured_ast::StructuredStatement;
use khymics_passes::structuring::structured_cxx_personality::StructuredCxxPersonality;
use khymics_passes::structuring::structuring_options::IEnumMemberNamer;

use super::csharp_coercion::CSharpCoercion;
use super::csharp_emitter::CSharpEmitter;
use super::csharp_expression_primitives::CSharpExpressionPrimitives;
use super::csharp_literal_suffix::CSharpLiteralSuffix;
use super::csharp_literal_typing::CSharpLiteralTyping;
use super::csharp_names::CSharpNames;
use super::csharp_null_conditional::CSharpNullConditional;
use super::csharp_operators::{CSharpOperatorKind, CSharpOperators};
use super::csharp_raw_byte_arrays::CSharpRawByteArrays;
use super::csharp_statement_emitter::{
    extend_stream, is_invocation_like, is_parenthesized, parenthesize_if_needed, slice_stream,
    top_level_index, ts,
};
use super::csharp_symbol_names::CSharpSymbolNames;
use super::csharp_type_argument_elision::{
    CallAnnotation, CallAnnotationSink, CSharpTypeArgumentElision, generic_name_arity,
    new_call_annotation_sink, normalize_type_text,
};
use super::csharp_type_renderer::{CSharpTypeRenderer, concat_text, token_stream_from_text};
use super::declared_member_collector::DeclaredMemberCollector;
use super::enum_member_namer::EnumMemberNamer;
use super::method_signature_lookup::{IMethodSignatureLookup, InferenceSlot};
use super::parameter_default_lookup::IParameterDefaultLookup;

// ---------------------------------------------------------------------------
// Token-stream construction helpers (SyntaxFactory equivalents).
// ---------------------------------------------------------------------------

pub(crate) fn paren(stream: TokenStream) -> TokenStream {
    let mut out = ts(&["("]);
    extend_stream(&mut out, stream);
    out.token(")");
    out
}

fn member_access(receiver: TokenStream, name: &str) -> TokenStream {
    let mut out = receiver;
    out.token(".");
    out.token(name.to_string());
    out
}

/// `SyntaxFactory.CastExpression(type, operand)`; callers pass the operand
/// already parenthesized where C# writes `Parenthesized(...)`.
fn cast_to(ty: &TypeConstraint, operand: TokenStream) -> TokenStream {
    let mut out = ts(&["("]);
    extend_stream(&mut out, CSharpTypeRenderer::render(ty));
    out.token(")");
    extend_stream(&mut out, operand);
    out
}

fn cast_to_name(name: &str, operand: TokenStream) -> TokenStream {
    // Tokenize the type name (not one glued token): C# builds these with
    // `SyntaxFactory.ParseTypeName`, and `CSharpShellUsings` shortens per token.
    let mut out = ts(&["("]);
    extend_stream(&mut out, token_stream_from_text(name));
    out.token(")");
    extend_stream(&mut out, operand);
    out
}

fn binary_tokens(op_token: &str, left: TokenStream, right: TokenStream) -> TokenStream {
    let mut out = left;
    out.token(op_token.to_string());
    extend_stream(&mut out, right);
    out
}

fn prefix_tokens(op_token: &str, operand: TokenStream) -> TokenStream {
    let mut out = ts(&[op_token]);
    extend_stream(&mut out, operand);
    out
}

fn call_tokens(target: TokenStream, args: Vec<TokenStream>) -> TokenStream {
    let mut out = target;
    out.token("(");
    let mut first = true;
    for arg in args {
        if !first {
            out.token(",");
        }
        first = false;
        extend_stream(&mut out, arg);
    }
    out.token(")");
    out
}

fn join_parts(parts: Vec<TokenStream>) -> TokenStream {
    let mut out = TokenStream::new();
    for part in parts {
        extend_stream(&mut out, part);
    }
    out
}

/// C# string literal token text (`SyntaxFactory.Literal(string)`):
/// double-quoted with the usual escapes.
fn csharp_string_literal(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\0' => out.push_str("\\0"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn string_literal_stream(text: &str) -> TokenStream {
    ts(&[&csharp_string_literal(text)])
}

// ---------------------------------------------------------------------------
// SyntaxKind equivalents: operator token + precedence (C# lines 6856-6894).
// ---------------------------------------------------------------------------

/// C# `CSharpExpressionPrimitives.BinaryKind(operator)`: the C# token for an
/// IR operator, `None` where C# has no `SyntaxKind` (`>>u`, `/u`, `%u`, …).
fn binary_kind_token(operator: &str) -> Option<&'static str> {
    CSharpExpressionPrimitives::binary_kind(operator)
}

/// C# `CSharpExpressionPrimitives.UnaryKind(operator)`.
fn unary_kind_token(operator: &str) -> Option<&'static str> {
    CSharpExpressionPrimitives::unary_kind(operator)
}

/// C# `Precedence(SyntaxKind)`; the argument is the operator token text,
/// with `"cast"` standing for `SyntaxKind.CastExpression`, `"is"`/`"as"`
/// for the pattern/type-test kinds, and `"?"` for conditional.
fn precedence_of_op(op: &str) -> i32 {
    match op {
        "*" | "/" | "%" => 12,
        "+" | "-" => 11,
        "<<" | ">>" => 10,
        "<" | "<=" | ">" | ">=" | "as" | "is" => 9,
        "==" | "!=" => 8,
        "&" => 7,
        "^" => 6,
        "|" => 5,
        "&&" => 4,
        "||" => 3,
        "??" => 2,
        "?" => 1,
        "=" | "+=" | "-=" | "*=" | "/=" | "%=" | "&=" | "|=" | "^=" | "<<=" | ">>=" | "=>" => 0,
        "cast" => 13,
        _ => 14,
    }
}

const BINARY_OP_TOKENS: &[&str] = &[
    "??", "||", "&&", "|", "^", "&", "==", "!=", "<", "<=", ">", ">=", "<<", ">>", "+", "-", "*",
    "/", "%",
];

/// Top-level (depth-0) operator token of a flat binary token stream: the
/// lowest-precedence one, which is the tree's root operator. Mirrors the
/// C# `expression is BinaryExpressionSyntax` + `.Kind()` test.
fn top_level_binary_op(stream: &TokenStream) -> Option<(usize, String)> {
    let mut best: Option<(usize, String, i32)> = None;
    for op in BINARY_OP_TOKENS {
        if let Some(idx) = top_level_binary_index(stream, op) {
            let prec = precedence_of_op(op);
            if best.as_ref().map(|(_, _, p)| prec < *p).unwrap_or(true) {
                best = Some((idx, op.to_string(), prec));
            }
        }
    }
    best.map(|(idx, op, _)| (idx, op))
}

/// `Name<...>` 的 `<` 若是泛型实参表（匹配的 `>` 后面紧跟 `(`、`.`、`)` 等），
/// 返回匹配 `>` 的下标。`a < b > c` 这种比较不会命中。
fn generic_argument_close(tokens: &[khymics_cst::Token], open: usize) -> Option<usize> {
    if tokens[open].text != "<" || open == 0 {
        return None;
    }
    let prev = tokens[open - 1].text.as_str();
    if !prev
        .chars()
        .next()
        .map(|c| c.is_alphabetic() || c == '_')
        .unwrap_or(false)
    {
        return None;
    }
    let mut angle = 0i32;
    let mut depth = 0i32;
    let mut close = None;
    for (i, token) in tokens.iter().enumerate().skip(open) {
        let text = token.text.as_str();
        match text {
            "<" => angle += 1,
            ">" => {
                angle -= 1;
                if angle == 0 {
                    close = Some(i);
                    break;
                }
            }
            "(" | "[" => depth += 1,
            ")" | "]" => {
                depth -= 1;
                if depth < 0 {
                    return None;
                }
            }
            "," | "." | "?" | "*" | "::" => {}
            _ => {
                if !text
                    .chars()
                    .next()
                    .map(|c| c.is_alphanumeric() || c == '_')
                    .unwrap_or(false)
                {
                    return None;
                }
            }
        }
    }
    let close = close?;
    if close == open + 1 {
        return None;
    }
    match tokens.get(close + 1).map(|t| t.text.as_str()) {
        None | Some("(") | Some(".") | Some(")") | Some(",") | Some(";") | Some("]") | Some(">")
        | Some("?") | Some(":") | Some("[") => Some(close),
        _ => None,
    }
}

/// First depth-0 occurrence of `op` that is a binary operator (not a prefix
/// unary `-`/`+`/`*`/`&`/`!`/`~` at the start of the stream or after another
/// operator/opening bracket).
fn top_level_binary_index(stream: &TokenStream, op: &str) -> Option<usize> {
    let tokens = &stream.tokens;
    let mut brace = 0i32;
    let mut paren = 0i32;
    let mut bracket = 0i32;
    let mut i = 0;
    while i < tokens.len() {
        let text = tokens[i].text.as_str();
        if text == "<" && brace == 0 && paren == 0 && bracket == 0 {
            if let Some(close) = generic_argument_close(tokens, i) {
                i = close + 1;
                continue;
            }
        }
        match text {
            "{" => brace += 1,
            "}" if !(brace == 0 && paren == 0 && bracket == 0) => brace -= 1,
            "(" => paren += 1,
            ")" => paren -= 1,
            "[" => bracket += 1,
            "]" => bracket -= 1,
            text if brace == 0 && paren == 0 && bracket == 0 && text == op => {
                if !is_unary_position(stream, i) {
                    return Some(i);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn is_unary_position(stream: &TokenStream, index: usize) -> bool {
    if index == 0 {
        return true;
    }
    let prev = stream.tokens[index - 1].text.as_str();
    matches!(
        prev,
        "(" | "[" | "{" | "," | ";" | "?" | ":" | "=" | "+=" | "-=" | "*=" | "/=" | "%=" | "&="
            | "|=" | "^=" | "<<=" | ">>=" | "=>" | "&&" | "||" | "??" | "+" | "-" | "*" | "/"
            | "%" | "&" | "|" | "^" | "!" | "~" | "<" | ">" | "<=" | ">=" | "==" | "!=" | "<<"
            | ">>" | "return" | "throw" | "case" | "await" | "in" | "is" | "as" | "new" | "else"
            | "do" | "yield" | "typeof" | "sizeof" | "default" | "checked" | "unchecked" | "ref"
            | "out" | "params"
    )
}

/// C# `Precedence(ExpressionSyntax)` over tokens.
fn precedence_of_stream(stream: &TokenStream) -> i32 {
    if stream.tokens.is_empty() {
        return 14;
    }
    if is_parenthesized(stream) {
        return 14; // C# falls through to `_ => 14` for parenthesized
    }
    // conditional `?` at top level (the `??` token is a single token here)
    if top_level_index(stream, &["?"]).is_some() {
        return 1;
    }
    if top_level_index(
        stream,
        &[
            "=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>=", "=>",
        ],
    )
    .is_some()
    {
        return 0;
    }
    // cast `(T)operand`: '(' whose match is not the last token and whose
    // operand is not a wider binary expression (`(int)x + 6` is a
    // BinaryExpressionSyntax, `(a - b) * c` is a MultiplyExpression).
    if stream.tokens[0].text == "(" {
        let mut depth = 0i32;
        let mut close = None;
        for (i, token) in stream.tokens.iter().enumerate() {
            match token.text.as_str() {
                "(" => depth += 1,
                ")" => {
                    depth -= 1;
                    if depth == 0 {
                        close = Some(i);
                        break;
                    }
                }
                _ => {}
            }
        }
        if let Some(close) = close {
            // `(a + b).ToString()` / `(a + b)[i]` / `(a + b)(…)` is a member
            // access, element access or invocation on a parenthesized
            // expression — precedence 14, not a cast.
            if close < stream.tokens.len() - 1
                && !matches!(
                    stream.tokens[close + 1].text.as_str(),
                    "." | "?." | "[" | "("
                )
            {
                let operand = TokenStream {
                    tokens: stream.tokens[close + 1..].to_vec(),
                };
                if top_level_index(
                    &operand,
                    &[
                        "??", "||", "&&", "|", "^", "&", "==", "!=", "<", "<=", ">", ">=",
                        "<<", ">>", "+", "-", "*", "/", "%", "=", "+=", "-=", "*=", "/=",
                        "%=", "&=", "|=", "^=", "<<=", ">>=", "?",
                    ],
                )
                .is_none()
                {
                    return 13;
                }
            }
        }
    }
    // 顶层二元运算才是根：`!a || b` 是 `||`（3），不是前缀 `!`（13）。
    if let Some((_, op)) = top_level_binary_op(stream) {
        return precedence_of_op(&op);
    }
    // prefix unary / await
    if matches!(
        stream.tokens[0].text.as_str(),
        "!" | "-" | "+" | "~" | "++" | "--" | "*" | "&" | "await"
    ) {
        return 13;
    }
    if top_level_index(stream, &["is", "as"]).is_some() {
        9
    } else {
        14
    }
}

fn is_associative_op(op: &str) -> bool {
    matches!(op, "&&" | "||")
}

/// C# `IsArithmetic(SyntaxKind)`.
fn is_arithmetic_op(op: &str) -> bool {
    matches!(
        op,
        "+" | "-" | "*" | "/" | "%" | "<<" | ">>" | "&" | "|" | "^"
    )
}

/// C# `NeedsParentheses(emitted, parent, isRight)` over tokens; `parent` is
/// the parent operator token (`"cast"` for `SyntaxKind.CastExpression`).
fn needs_parentheses_stream(stream: &TokenStream, parent: &str, is_right: bool) -> bool {
    let required = precedence_of_op(parent);
    let actual = precedence_of_stream(stream);
    if actual < required {
        return true;
    }
    if actual == required && is_right && !is_associative_op(parent) {
        return true;
    }
    if matches!(parent, "&" | "|" | "^") {
        if let Some((_, inner)) = top_level_binary_op(stream) {
            if inner != parent && matches!(inner.as_str(), "&" | "|" | "^" | "<<" | ">>") {
                return true;
            }
        }
    }
    false
}

/// C# `OperandOf(emitted, parent, isRight)`.
fn operand_of_stream(stream: TokenStream, parent: &str, is_right: bool) -> TokenStream {
    if needs_parentheses_stream(&stream, parent, is_right) {
        paren(stream)
    } else {
        stream
    }
}

/// Matching-close index for the bracket at `open_at` (token helper).
fn matching_close_idx(stream: &TokenStream, open_at: usize) -> Option<usize> {
    let open = stream.tokens[open_at].text.as_str();
    let close = match open {
        "(" => ")",
        "[" => "]",
        "{" => "}",
        _ => return None,
    };
    let mut depth = 0i32;
    for (i, token) in stream.tokens.iter().enumerate().skip(open_at) {
        if token.text == open {
            depth += 1;
        } else if token.text == close {
            depth -= 1;
            if depth == 0 {
                return Some(i);
            }
        }
    }
    None
}

/// Does this stream start with a cast wrapper `(T)( … )` covering the whole
/// stream? Returns (cast prefix tokens, inner stream). Token equivalent of
/// the C# pattern `CastExpressionSyntax { Expression:
/// ParenthesizedExpressionSyntax { Expression: BinaryExpressionSyntax } }`
/// (the inner/binary check is the caller's).
fn split_cast_binary(stream: &TokenStream) -> Option<(Vec<khymics_cst::Token>, TokenStream)> {
    if stream.tokens.first().map(|t| t.text.as_str()) != Some("(") {
        return None;
    }
    let close = matching_close_idx(stream, 0)?;
    if close + 1 >= stream.tokens.len()
        || stream.tokens[close + 1].text != "("
        || stream.tokens.last().map(|t| t.text.as_str()) != Some(")")
    {
        return None;
    }
    let inner_close = matching_close_idx(stream, close + 1)?;
    if inner_close != stream.tokens.len() - 1 {
        return None;
    }
    let inner = slice_stream(stream, close + 2, inner_close);
    Some((stream.tokens[..=close].to_vec(), inner))
}

// ---------------------------------------------------------------------------
// Semantic-expression helpers.
// ---------------------------------------------------------------------------

fn const_value_of(expr: &SemanticExpression) -> Option<&ConstValue> {
    match &expr.kind {
        SemanticExpressionKind::Constant { value, .. } => Some(value),
        _ => None,
    }
}

fn is_integer_const_value(value: &ConstValue) -> bool {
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

/// C# pattern `Value: not (null or bool or char or float or double or string)`.
fn is_plain_int_const_value(value: &ConstValue) -> bool {
    is_integer_const_value(value)
}

fn try_int64(expr: &SemanticExpression) -> Option<i64> {
    SemanticConstants::try_int64(expr)
}

fn try_int64_value(value: &ConstValue) -> Option<i64> {
    SemanticConstants::try_int64_value(value)
}

fn int_type(width: i32, signedness: Signedness, evidence: &EvidenceSet) -> TypeConstraint {
    TypeConstraint::Integer {
        width,
        signedness,
        evidence: evidence.clone(),
        is_character: false,
        is_zero_literal: false,
    }
}

fn make_constant(
    value: ConstValue,
    ty: TypeConstraint,
    evidence: &EvidenceSet,
) -> SemanticExpression {
    SemanticExpression::constant(value, ty, evidence.clone())
}

fn make_unary(
    operator: &str,
    operand: SemanticExpression,
    ty: TypeConstraint,
    evidence: &EvidenceSet,
) -> SemanticExpression {
    SemanticExpression::new(
        SemanticExpressionKind::Unary {
            operator: Arc::from(operator),
            operand: Arc::new(operand),
        },
        ty,
        evidence.clone(),
    )
}

fn make_binary(
    operator: &str,
    left: SemanticExpression,
    right: SemanticExpression,
    ty: TypeConstraint,
    evidence: &EvidenceSet,
) -> SemanticExpression {
    SemanticExpression::new(
        SemanticExpressionKind::Binary {
            operator: Arc::from(operator),
            left: Arc::new(left),
            right: Arc::new(right),
        },
        ty,
        evidence.clone(),
    )
}

fn with_type(expr: &SemanticExpression, ty: TypeConstraint) -> SemanticExpression {
    SemanticExpression::new(expr.kind.clone(), ty, expr.evidence.clone())
}

fn with_const_type(expr: &SemanticExpression, ty: TypeConstraint) -> SemanticExpression {
    let mut cloned = expr.clone();
    cloned.ty = ty;
    cloned
}

fn with_const_value(expr: &SemanticExpression, value: ConstValue) -> SemanticExpression {
    let mut cloned = expr.clone();
    if let SemanticExpressionKind::Constant { value: slot, .. } = &mut cloned.kind {
        *slot = value;
    }
    cloned
}

/// C# `binary with { Left/Right/Type/Operator = … }` (all optional).
fn binary_with(
    expr: &SemanticExpression,
    operator: Option<&str>,
    left: Option<SemanticExpression>,
    right: Option<SemanticExpression>,
    ty: Option<TypeConstraint>,
) -> SemanticExpression {
    let mut cloned = expr.clone();
    if let SemanticExpressionKind::Binary {
        operator: op,
        left: l,
        right: r,
    } = &mut cloned.kind
    {
        if let Some(op_text) = operator {
            *op = Arc::from(op_text);
        }
        if let Some(left_expr) = left {
            *l = Arc::new(left_expr);
        }
        if let Some(right_expr) = right {
            *r = Arc::new(right_expr);
        }
    }
    if let Some(new_ty) = ty {
        cloned.ty = new_ty;
    }
    cloned
}

fn unary_parts(expr: &SemanticExpression) -> Option<(&str, &Arc<SemanticExpression>)> {
    match &expr.kind {
        SemanticExpressionKind::Unary { operator, operand } => Some((operator.as_ref(), operand)),
        _ => None,
    }
}

fn binary_parts(
    expr: &SemanticExpression,
) -> Option<(&str, &Arc<SemanticExpression>, &Arc<SemanticExpression>)> {
    match &expr.kind {
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } => Some((operator.as_ref(), left, right)),
        _ => None,
    }
}

fn type_key_of(ty: &TypeConstraint) -> Option<TypeKey> {
    match ty {
        TypeConstraint::ManagedValue { ty: key, .. } => Some(key.clone()),
        TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
        _ => None,
    }
}

fn tail_name(name: &str) -> &str {
    match name.rfind("::") {
        Some(idx) => &name[idx + 2..],
        None => name,
    }
}

/// C# `IsLiteral(expression, value)` (defined in the part-2 tail; used here).
fn is_literal_expr(expr: &SemanticExpression, value: i64) -> bool {
    matches!(const_value_of(expr), Some(v) if try_int64_value(v) == Some(value))
}

/// C# `CSharpCoercion.TypeHierarchy` hook — the faithful answer face
/// (`pub(crate)` since the E4 rewire; the stub that never answered was
/// deleted by the lead).
fn type_hierarchy(a: &TypeKey, b: &TypeKey) -> Option<bool> {
    CSharpCoercion::type_hierarchy_answers(a, b)
}

/// `CSharpNames.AccessorProperty` — E3-A landed the real face
/// (`CSharpNames::accessor_property`, csharp_names.rs:383); the mirror now
/// delegates to it (switch reported in the part-2 handoff).
fn accessor_property_of(owner_method: Option<&str>) -> Option<String> {
    CSharpNames::accessor_property(owner_method)
}

/// `CSharpNames.IndexerArity` — E3-A real face
/// (`CSharpNames::indexer_arity`, csharp_names.rs:285); delegates.
/// NOTE(E2/E3): no call sites in emitter yet — kept as #[allow(dead_code)]
/// mirror for the later waves that need it (ported faithfully from C#).
#[allow(dead_code)]
fn indexer_arity_of(method: &str, argument_count: i32) -> Option<i32> {
    CSharpNames::indexer_arity(Some(method), argument_count)
}

/// `CSharpNames.EventAccessor` (tuple face) — E3-A real face
/// (`CSharpNames::event_accessor_full`, csharp_names.rs:321); delegates.
/// NOTE(E2/E3): no call sites in emitter yet — kept as #[allow(dead_code)]
/// mirror for the later waves that need it (ported faithfully from C#).
#[allow(dead_code)]
fn event_accessor_of(method: &str, argument_count: i32) -> Option<(String, bool)> {
    CSharpNames::event_accessor_full(Some(method), argument_count)
}

// Local mirrors of `ConstantPoolFolding.TryIntegerBitsForEmit` /
// `TryNiceFloat` (Semantics wave owns the C# originals; khymics-passes
// exposes no equivalents — same mirrors as csharp_statement_emitter).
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
    // NOTE(float spelling): C# counts significant digits of the "R" text;
    // Rust Display is also shortest round-trip (never exponent form), so
    // inside this magnitude gate the counts agree.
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
    let left = left as i64;
    let right = right as i64;
    let max = if right > i64::MAX - slack as i64 {
        i64::MAX
    } else {
        right + slack as i64
    };
    let min = if right < i64::MIN + slack as i64 {
        i64::MIN
    } else {
        right - slack as i64
    };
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
    // Same table as csharp_statement_emitter::well_known_floats
    // (ConstantPoolFolding angles / sqrt constants).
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

// ---------------------------------------------------------------------------
// CSharpExpressionEmitter (C# `internal sealed class`, primary fields).
// ---------------------------------------------------------------------------

pub struct CSharpExpressionEmitter {
    names: Arc<CSharpSymbolNames>,
    local_types: HashMap<i32, TypeConstraint>,
    declaring_type: Option<TypeKey>,
    #[allow(dead_code)] // C# `_ownerProperty`; read by part-2 members
    owner_property: Option<String>,
    owner_method: Option<String>,
    enums: Option<Arc<dyn IEnumMemberNamer>>,
    parameter_defaults: Option<Arc<dyn IParameterDefaultLookup>>,
    /// C# `DeclaredLocals` (HashSet): the statement emitter's
    /// snapshot/restore surface (stub contract).
    declared_locals: Mutex<HashSet<i32>>,
    /// C# `LambdaDepth`.
    lambda_depth: Mutex<i32>,
    /// C# `LocalAliases` dictionary.
    local_aliases: Mutex<HashMap<i32, TokenStream>>,
    /// C# `_promotedConversion` (a reference in C#; an owned clone here —
    /// compared by expression equality where C# uses `ReferenceEquals`
    /// against the very node being emitted).
    promoted_conversion: Mutex<Option<SemanticExpression>>,
    lambda_block_emitter: Mutex<
        Option<
            Arc<dyn Fn(&StructuredStatement, Option<TypeConstraint>) -> TokenStream + Send + Sync>,
        >,
    >,
    /// C# `IsProbe { get; init; }` (C# line 9356, trailing part-2 member):
    /// the residue probe borrows this emitter for a trial emit — probe
    /// output is not product output, so trace lines stay silent.
    is_probe: bool,
    /// C# `SyntaxAnnotation`（`il2cpp.call-returns` / `il2cpp.call-infer`）在
    /// `TokenStream` 管线里的替身：发射静态调用时记录，整块方法体发完后交给
    /// `CSharpTypeArgumentElision::elide`。
    type_argument_annotations: CallAnnotationSink,
}

impl CSharpExpressionEmitter {
    pub const CONSTRUCTOR_CHAIN_ANNOTATION: &'static str = "il2cpp.ctor-chain";

    pub fn new(
        names: Arc<CSharpSymbolNames>,
        local_types: Option<HashMap<i32, TypeConstraint>>,
        declaring_type: Option<TypeKey>,
        owner_method: Option<String>,
        enums: Option<Arc<dyn IEnumMemberNamer>>,
        parameter_defaults: Option<Arc<dyn IParameterDefaultLookup>>,
    ) -> Self {
        let owner_property = accessor_property_of(owner_method.as_deref());
        Self {
            names,
            local_types: local_types.unwrap_or_default(),
            declaring_type,
            owner_property,
            owner_method,
            enums,
            parameter_defaults,
            declared_locals: Mutex::new(HashSet::new()),
            lambda_depth: Mutex::new(0),
            local_aliases: Mutex::new(HashMap::new()),
            promoted_conversion: Mutex::new(None),
            lambda_block_emitter: Mutex::new(None),
            is_probe: false,
            type_argument_annotations: new_call_annotation_sink(),
        }
    }

    /// 取出本发射器记录的调用注解（整块方法体发完之后调用一次）。
    pub fn take_type_argument_annotations(&self) -> Vec<CallAnnotation> {
        std::mem::take(&mut *self.type_argument_annotations.lock().unwrap())
    }

    /// C# `IsProbe { get; init; }` setter (init-only in C#; a builder-style
    /// setter here because Rust fields cannot be init-only post-construction).
    pub fn set_is_probe(&mut self, is_probe: bool) {
        self.is_probe = is_probe;
    }

    /// C# `IsProbe` getter.
    pub fn is_probe(&self) -> bool {
        self.is_probe
    }

    pub fn set_lambda_block_emitter(
        &self,
        cb: Arc<dyn Fn(&StructuredStatement, Option<TypeConstraint>) -> TokenStream + Send + Sync>,
    ) {
        *self.lambda_block_emitter.lock().unwrap() = Some(cb);
    }

    /// C# `LambdaBlockEmitter` getter (part-2 lambda emission reads it).
    #[allow(dead_code)]
    fn lambda_block_emitter(
        &self,
    ) -> Option<
        Arc<dyn Fn(&StructuredStatement, Option<TypeConstraint>) -> TokenStream + Send + Sync>,
    > {
        self.lambda_block_emitter.lock().unwrap().clone()
    }

    pub fn declared_locals_snapshot(&self) -> HashSet<i32> {
        self.declared_locals.lock().unwrap().clone()
    }

    pub fn restore_declared_locals(&self, snapshot: HashSet<i32>) {
        *self.declared_locals.lock().unwrap() = snapshot;
    }

    pub fn add_declared_local(&self, id: i32) {
        self.declared_locals.lock().unwrap().insert(id);
    }

    pub fn remove_declared_local(&self, id: i32) {
        self.declared_locals.lock().unwrap().remove(&id);
    }

    /// C# `Declares(Local)`: inside a lambda body an outer local
    /// (id < NestedBase) is not re-declared; otherwise record + report
    /// first declaration.
    pub fn declares(&self, e: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Local { id, .. } = &e.kind else {
            return false;
        };
        let depth = *self.lambda_depth.lock().unwrap();
        if depth > 0 && *id < SemanticLocalRenumbering::NESTED_BASE {
            return false;
        }
        self.declared_locals.lock().unwrap().insert(*id)
    }

    pub fn add_lambda_depth(&self, delta: i32) {
        *self.lambda_depth.lock().unwrap() += delta;
    }

    pub fn set_local_alias(&self, id: i32, alias: TokenStream) {
        self.local_aliases.lock().unwrap().insert(id, alias);
    }

    pub fn remove_local_alias(&self, id: i32) {
        self.local_aliases.lock().unwrap().remove(&id);
    }

    pub fn local_alias(&self, id: i32) -> Option<TokenStream> {
        self.local_aliases.lock().unwrap().get(&id).cloned()
    }

    fn enums_ref(&self) -> Option<&dyn IEnumMemberNamer> {
        self.enums.as_deref()
    }

    /// <summary>
    /// 局部的定型分散在各个使用点上，赋值点持有的往往还是最初的 <c>Unknown</c>。判断能不能
    /// 直接写成成员调用要看全方法统一后的类型，否则会对着已经声明成具体类型的局部再补一次
    /// 多余的转换。
    /// </summary>
    pub(crate) fn type_of(&self, expression: &SemanticExpression) -> TypeConstraint {
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
            if let Some(unified) = self.local_types.get(id) {
                return unified.clone();
            }
        }

        if let SemanticExpressionKind::Call { .. } = &expression.kind {
            if let Some(dereferenced) = Self::try_by_ref_call_value_type(expression) {
                return dereferenced;
            }
            if self.call_emits_bare_generic_name(expression) {
                return TypeConstraint::ManagedReference {
                    ty: Some(TypeKey::new("mscorlib.dll", "System", "Object")),
                    evidence: expression.evidence.clone(),
                };
            }
        }

        if let SemanticExpressionKind::Field { key, receiver: Some(_), is_static: false } = &expression.kind {
            if key.name.as_ref() == "Length"
                && ManagedArrayType::rank_of_name(&key.declaring_type.name) >= 1
            {
                return int_type(32, Signedness::Signed, &expression.evidence);
            }
        }

        if let Some(splat) = Self::splat_float(expression) {
            return splat.ty.clone();
        }

        if let SemanticExpressionKind::NewObject { object_type, .. } = &expression.kind {
            if CSharpTypeRenderer::render_name(&expression.ty) == "object"
                && CSharpTypeRenderer::is_direct_type_name(object_type)
            {
                return TypeConstraint::ManagedReference {
                    ty: Some(object_type.clone()),
                    evidence: expression.evidence.clone(),
                };
            }
        }

        if Self::is_string_char_access(expression) {
            return TypeConstraint::Integer {
                width: 16,
                signedness: Signedness::Unsigned,
                evidence: expression.evidence.clone(),
                is_character: true,
                is_zero_literal: false,
            };
        }

        if let Some(text) = Self::string_result_type(expression) {
            return text;
        }

        if let Some(element) = self.collection_element_result(expression) {
            return element;
        }

        if let Some((op, _, _)) = binary_parts(expression) {
            if matches!(op, "&" | "|" | "^") {
                return self.align_bitwise_literal(expression).ty.clone();
            }
        }

        if let Some((op, left, right)) = binary_parts(expression) {
            if matches!(op, "+" | "-" | "*" | "/" | "%")
                && (self.is_enum_like(&left.ty)
                    || self.is_enum_like(&right.ty)
                    || self.is_enum_like(&expression.ty))
            {
                return self.enum_underlying_arithmetic_type(
                    &left.ty,
                    &right.ty,
                    &expression.ty,
                    &expression.evidence,
                );
            }
        }

        if let Some(arm) = Self::select_arm_type(expression, &|e| self.type_of(e)) {
            return arm;
        }

        if let SemanticExpressionKind::Binary { .. } = &expression.kind {
            let is_enum_like = |ty: &TypeConstraint| self.is_enum_like(ty);
            if let Some(vector) =
                Self::vector_operand_type(expression, &|e| self.type_of(e), &is_enum_like)
            {
                return vector;
            }
        }

        expression.ty.clone()
    }

    /// <summary>
    /// 两臂是同一个托管类型的选择（sa Weapon 的 Aggregate lambda：<c>h1.distance &lt;= h2.distance ? h1 : h2</c>）：csel 选的是两颗值的地址，
    /// 选择本身按寄存器定型；C# 条件表达式的类型就是两臂的类型，再按目标转一次是多余的 <c>(RaycastHit)(…)</c>。不是这种选择时为 null。
    /// </summary>
    pub fn select_arm_type(
        expression: &SemanticExpression,
        type_of: &dyn Fn(&SemanticExpression) -> TypeConstraint,
    ) -> Option<TypeConstraint> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if arguments.len() != 3 || !SemanticSubstitution::is_select(name.as_ref()) {
            return None;
        }
        let when_true = &arguments[1];
        let when_false = &arguments[2];

        let arm = type_of(when_true);
        let other = type_of(when_false);
        if matches!(
            arm,
            TypeConstraint::ManagedValue { .. }
                | TypeConstraint::ManagedReference { .. }
                | TypeConstraint::Enum { .. }
        ) && CSharpTypeRenderer::render_name(&other) == CSharpTypeRenderer::render_name(&arm)
        {
            return Some(arm);
        }

        // ECMA-334 §12.18 / §12.14：两臂存在隐式引用继承关系时静态类型为基类；
        // 若两臂为互不继承的不同引用类型，发射层会显式写 `(object)a : b`，静态类型为 `object`。
        if let (
            TypeConstraint::ManagedReference {
                ty: Some(true_ref), ..
            },
            TypeConstraint::ManagedReference {
                ty: Some(false_ref),
                ..
            },
        ) = (&arm, &other)
        {
            if type_hierarchy(true_ref, false_ref) == Some(true) {
                return Some(other);
            }
            if type_hierarchy(false_ref, true_ref) == Some(true) {
                return Some(arm);
            }
            return Some(TypeConstraint::ManagedReference {
                ty: Some(TypeKey::new("mscorlib.dll", "System", "Object")),
                evidence: expression.evidence.clone(),
            });
        }

        // 一臂是托管引用、另一臂是空指针常量（null 或整数 0）时，发射层生成 `cond ? refExpr : null`，其 C# 静态类型即该托管引用类型。
        let is_null_or_zero_constant = |candidate: &SemanticExpression| -> bool {
            match &candidate.kind {
                SemanticExpressionKind::Constant { value, .. } => {
                    matches!(value, ConstValue::Null)
                        || (!matches!(candidate.ty, TypeConstraint::Float { .. })
                            && try_int64(candidate) == Some(0))
                }
                _ => false,
            }
        };
        if (matches!(arm, TypeConstraint::ManagedReference { .. })
            && is_null_or_zero_constant(when_false))
            || (matches!(other, TypeConstraint::ManagedReference { .. })
                && is_null_or_zero_constant(when_true))
        {
            return Some(if matches!(arm, TypeConstraint::ManagedReference { .. }) {
                arm
            } else {
                other
            });
        }

        // 选择自己没定型时按 C# 条件表达式的规则定：字面量臂在另一臂的类型里放得下，
        // 整条就是另一臂的类型；两臂同型就是那个类型。
        if !matches!(
            expression.ty,
            TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
        ) {
            return None;
        }

        let (literal, typed) = if matches!(when_true.kind, SemanticExpressionKind::Constant { .. })
            && !matches!(when_false.kind, SemanticExpressionKind::Constant { .. })
        {
            (Some(when_true.clone()), other.clone())
        } else if matches!(when_false.kind, SemanticExpressionKind::Constant { .. })
            && !matches!(when_true.kind, SemanticExpressionKind::Constant { .. })
        {
            (Some(when_false.clone()), arm.clone())
        } else {
            (None, arm.clone())
        };
        if !matches!(
            typed,
            TypeConstraint::Integer { width, .. } if width > 1
        ) && !matches!(
            typed,
            TypeConstraint::Float { .. } | TypeConstraint::Enum { .. }
        ) {
            return None;
        }

        match literal {
            None => {
                if CSharpTypeRenderer::render_name(&other)
                    == CSharpTypeRenderer::render_name(&typed)
                {
                    Some(typed)
                } else {
                    None
                }
            }
            Some(lit) => {
                if CSharpTypeRenderer::render_name(&lit.ty)
                    == CSharpTypeRenderer::render_name(&typed)
                    || CSharpLiteralTyping::retpe(&lit, &typed, None).is_some()
                {
                    Some(typed)
                } else {
                    None
                }
            }
        }
    }

    /// <summary>
    /// <c>Vector3 * float</c> 在机器层是 <c>*f</c>，定型跟着浮点走；C# 里这是一次
    /// 重载运算，结果仍是向量。不把类型收回去，赋值/实参就会走数值→引用的
    /// <c>FromPointer</c>，源码里的 <c>forward * throwForce</c> 就没了。
    /// </summary>
    pub fn vector_operand_type(
        expression: &SemanticExpression,
        type_of: &dyn Fn(&SemanticExpression) -> TypeConstraint,
        is_enum_like: &dyn Fn(&TypeConstraint) -> bool,
    ) -> Option<TypeConstraint> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(
            operator.as_ref(),
            "+" | "+f" | "-" | "-f" | "*" | "*f" | "/" | "/f"
        ) {
            return None;
        }

        let left_ty = type_of(left);
        let right_ty = type_of(right);
        // 枚举的加减是底层整数运算，不是 Vector3 那种重载。
        if matches!(left_ty, TypeConstraint::Enum { .. })
            || matches!(right_ty, TypeConstraint::Enum { .. })
            || is_enum_like(&left_ty)
            || is_enum_like(&right_ty)
        {
            return None;
        }

        let left_key = type_key_of(&left_ty);
        let right_key = type_key_of(&right_ty);
        // Quaternion * Vector3 返回 Vector3，Matrix4x4 * Vector4 返回 Vector4
        if matches!(operator.as_ref(), "*" | "*f") {
            if let (Some(lk), Some(rk)) = (&left_key, &right_key) {
                if lk.name.as_ref() == "Quaternion" && rk.name.as_ref() == "Vector3" {
                    return Some(right_ty.clone());
                }
                if lk.name.as_ref() == "Matrix4x4" && rk.name.as_ref() == "Vector4" {
                    return Some(right_ty.clone());
                }
            }
        }

        if Self::is_operator_overload_type(&left_ty) && Self::is_operator_overload_type(&right_ty) {
            let left_name = CSharpTypeRenderer::render_name(&left_ty);
            let right_name = CSharpTypeRenderer::render_name(&right_ty);
            if left_name == right_name {
                return Some(left_ty.clone());
            }
            if Self::is_operator_overload_type(&expression.ty) {
                let result_name = CSharpTypeRenderer::render_name(&expression.ty);
                if result_name == left_name || result_name == right_name {
                    return Some(expression.ty.clone());
                }
            }
            return None;
        }

        if Self::is_operator_overload_type(&left_ty)
            && matches!(
                right_ty,
                TypeConstraint::Float { .. } | TypeConstraint::Integer { .. }
            )
        {
            return Some(left_ty.clone());
        }

        if Self::is_operator_overload_type(&right_ty)
            && matches!(
                left_ty,
                TypeConstraint::Float { .. } | TypeConstraint::Integer { .. }
            )
        {
            return Some(right_ty.clone());
        }

        None
    }

    fn is_operator_overload_type(ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::ManagedValue { ty: key, .. } => key.namespace.as_ref() != "System",
            TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                key.namespace.as_ref() != "System"
            }
            _ => false,
        }
    }

    pub fn emit(&self, expression: &SemanticExpression) -> TokenStream {
        // C# RuntimeHelpers.EnsureSufficientExecutionStack() — no Rust analogue.
        match &expression.kind {
            SemanticExpressionKind::Constant { .. } => {
                CSharpExpressionPrimitives::constant(expression, self.enums_ref())
            }
            SemanticExpressionKind::Parameter { .. } => self.emit_parameter(expression),
            SemanticExpressionKind::Local { .. } => self.emit_local(expression),
            SemanticExpressionKind::Binary { .. } => self.emit_binary(expression),
            SemanticExpressionKind::Unary { .. } => self.emit_unary(expression),
            SemanticExpressionKind::Call { .. } => self.emit_call(expression),
            SemanticExpressionKind::Field { .. } => self.emit_field(expression, false),
            SemanticExpressionKind::ArrayElement { .. } => self.emit_array_element(expression),
            SemanticExpressionKind::NewObject { .. } => self.emit_new_object(expression),
            SemanticExpressionKind::NewArray { .. } => self.emit_new_array(expression),
            SemanticExpressionKind::Lambda { .. } => self.emit_lambda(expression, false),
            SemanticExpressionKind::Await { .. } => self.emit_await(expression),
            SemanticExpressionKind::StackAlloc { .. } => self.emit_stack_alloc(expression),
            SemanticExpressionKind::Dereference { pointer } => {
                prefix_tokens("*", paren(self.emit(pointer)))
            }
            SemanticExpressionKind::AddressOf { target } => {
                prefix_tokens("&", paren(self.emit(target)))
            }
            SemanticExpressionKind::RuntimeIntrinsic { .. } => self.emit_intrinsic(expression),
            SemanticExpressionKind::Unknown { .. } => self.emit_unknown(expression),
        }
    }

    /// C# `EmitOperand(expression)` / `EmitOperand(expression, kind, isRight)`
    /// (C# lines 6897/6923 — defined in part 1; part 2 must not redefine).
    /// `parent` is the parent operator token (`"cast"` = cast expression),
    /// `None` = `SyntaxKind.None`.
    fn emit_operand(
        &self,
        expression: &SemanticExpression,
        parent: Option<&str>,
        is_right: bool,
    ) -> TokenStream {
        // 算术里的 `!x`（x 不是 bool）取的是 0/1 这个整数，写成比较式会变成 int 加 bool。
        let emitted = if let Some(parent_op) = parent {
            if is_arithmetic_op(parent_op) {
                if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind {
                    if operator.as_ref() == "!"
                        && !self.is_boolean_valued(operand)
                        && matches!(
                            self.type_of(expression),
                            TypeConstraint::Integer { width, .. } if width > 1
                        )
                    {
                        let cond = self.emit(expression);
                        let mut ternary = cond;
                        ternary.token("?");
                        ternary.token("1");
                        ternary.token(":");
                        ternary.token("0");
                        paren(ternary)
                    } else {
                        self.emit(expression)
                    }
                } else {
                    self.emit(expression)
                }
            } else {
                self.emit(expression)
            }
        } else {
            self.emit(expression)
        };
        match parent {
            Some(parent_op) => operand_of_stream(emitted, parent_op, is_right),
            // C# `EmitOperand(expression)` passes `SyntaxKind.None`, whose
            // precedence is 14: a binary operand gets parenthesized.
            None => operand_of_stream(emitted, "None", is_right),
        }
    }

    fn emit_stack_alloc(&self, expr: &SemanticExpression) -> TokenStream {
        let SemanticExpressionKind::StackAlloc {
            element_type,
            count,
        } = &expr.kind
        else {
            unreachable!("emit_stack_alloc on non-StackAlloc")
        };
        let mut out = ts(&["stackalloc"]);
        extend_stream(&mut out, CSharpTypeRenderer::render_storage(element_type));
        out.token("[");
        extend_stream(&mut out, self.emit_array_index(count));
        out.token("]");
        out
    }

    fn emit_parameter(&self, expr: &SemanticExpression) -> TokenStream {
        let SemanticExpressionKind::Parameter { index, .. } = &expr.kind else {
            unreachable!("emit_parameter on non-Parameter")
        };
        // C# `parameter.Index == -1 && _names.AllowThis` — the E3 stub has no
        // AllowThis; `-1` is the `this` parameter by construction.
        if *index == -1 {
            return ts(&["this"]);
        }
        // C# `_names.TryParameter(parameter, out var name) ? IdentifierName(name)
        // : EmitGenericIntrinsic(parameter.Type, "Unknown", [Literal($"未声明参数索引 {parameter.Index}")])`
        match self.names.try_parameter(expr) {
            Some(name) => ts(&[&name]),
            None => Self::emit_generic_intrinsic(
                &expr.ty,
                "Unknown",
                vec![string_literal_stream(&format!("未声明参数索引 {index}"))],
            ),
        }
    }

    /// <summary>
    /// 发射时代表别的表达式的局部：源码只求值一次、IR 里用了两次名字的临时变量（<c>T t = E; t.n++</c>，见语句发射器的 TryEmitThroughTemp）。
    /// </summary>
    fn emit_local(&self, expr: &SemanticExpression) -> TokenStream {
        let SemanticExpressionKind::Local { id, .. } = &expr.kind else {
            unreachable!("emit_local on non-Local")
        };
        if let Some(alias) = self.local_aliases.lock().unwrap().get(id).cloned() {
            return alias;
        }
        // C# `IsDefined` fallback unaddressable against the E3 stub (header).
        let name = self.names.local(expr);
        ts(&[&name])
    }

    /// <summary>
    /// 数组元素访问。基址带上了数组类型才写成 <c>arr[i]</c>——那时下标一定能转成
    /// <c>int</c>，索引器也一定存在；类型不确定时仍走 intrinsic，不写出编译不过的下标。
    /// </summary>
    fn emit_array_element(&self, element: &SemanticExpression) -> TokenStream {
        let SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            extra_indices,
        } = &element.kind
        else {
            unreachable!("emit_array_element on non-ArrayElement")
        };
        let Some(array_stream) = self.emit_array_receiver(element) else {
            let mut unknown: Vec<TokenStream> = vec![
                string_literal_stream("array.get"),
                self.emit(array),
                self.emit(&Self::peel_index_widening(index)),
            ];
            if let Some(missing) = second {
                // `array.trailing_indices` packs the trailing indices into
                // Arguments; C# adds Second as-is in that case too (it is
                // not special-cased on this fallback path).
                unknown.push(self.emit(&Self::peel_index_widening(missing)));
            }
            for extra in extra_indices.iter() {
                unknown.push(self.emit(&Self::peel_index_widening(extra)));
            }
            return Self::emit_generic_intrinsic(&element.ty, "Invoke", unknown);
        };

        // 指针的第 0 个元素就是解引用：`*p`（ECMA-334 §23.6.2）。
        if second.is_none()
            && extra_indices.is_empty()
            && (CSharpTypeRenderer::is_pointer(&array.ty)
                || CSharpTypeRenderer::is_pointer(&self.type_of(array)))
            && is_literal_expr(index, 0)
        {
            return prefix_tokens("*", paren(array_stream));
        }

        let mut indices: Vec<TokenStream> = vec![self.emit_array_index(index)];
        if let Some(second_expr) = second {
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &second_expr.kind
            {
                if name.as_ref() == ArrayAddressing::TRAILING_INDICES {
                    for trailing in arguments.iter() {
                        indices.push(self.emit_array_index(trailing));
                    }
                } else {
                    indices.push(self.emit_array_index(second_expr));
                }
            } else {
                indices.push(self.emit_array_index(second_expr));
            }
        }
        for extra in extra_indices.iter() {
            indices.push(self.emit_array_index(extra));
        }

        let mut out = array_stream;
        out.token("[");
        let mut first = true;
        for idx_stream in indices {
            if !first {
                out.token(",");
            }
            first = false;
            extend_stream(&mut out, idx_stream);
        }
        out.token("]");
        out
    }

    fn emit_array_index(&self, index: &SemanticExpression) -> TokenStream {
        let narrowed = Self::narrow_index_arithmetic(&Self::peel_index_widening(index));
        // 常数下标放得进 int 就按 int 写
        if let SemanticExpressionKind::Constant { .. } = &narrowed.kind {
            if !matches!(
                narrowed.ty,
                TypeConstraint::Integer {
                    is_character: true,
                    ..
                }
            ) {
                if let Some(position) = try_int64(&narrowed) {
                    if (0..=i32::MAX as i64).contains(&position) {
                        let lit = make_constant(
                            ConstValue::I32(position as i32),
                            int_type(32, Signedness::Signed, &narrowed.evidence),
                            &narrowed.evidence,
                        );
                        return self.emit(&lit);
                    }
                }
            }
        }

        // 用户 op_Implicit→整数：C# 下标位会做这次隐式转换
        if let Some(converted) = Self::try_peel_implicit_numeric(&narrowed) {
            if matches!(
                CSharpTypeRenderer::render_name(&narrowed.ty).as_str(),
                "int" | "uint" | "long" | "ulong"
            ) {
                return self.emit(&converted);
            }
        }

        // cset 出来的 0 / 1 直接当下标：写成 `c ? 1 : 0`
        let int32 = int_type(32, Signedness::Signed, &narrowed.evidence);
        if let Some(chosen) = self.try_emit_boolean_as(&narrowed, &int32) {
            return chosen;
        }

        let emitted = self.emit(&narrowed);
        if matches!(
            CSharpTypeRenderer::render_name(&narrowed.ty).as_str(),
            "int" | "uint" | "long" | "ulong"
        ) {
            emitted
        } else {
            cast_to_name("int", parenthesize_if_needed(&(emitted)))
        }
    }

    /// <summary>
    /// il2cpp 的下标就是 C# 的 int：操作数都是 32 位以内的整数（或放得进 int 的常量）的加减乘，
    /// 在下标位按 int 写回；有一个操作数本身就是 64 位的不动。
    /// </summary>
    fn narrow_index_arithmetic(index: &SemanticExpression) -> SemanticExpression {
        let Some((op, left, right)) = binary_parts(index) else {
            return index.clone();
        };
        if !matches!(op, "+" | "-" | "*") {
            return index.clone();
        }
        let SemanticExpressionKind::Binary { .. } = &index.kind else {
            unreachable!()
        };
        let TypeConstraint::Integer {
            width: 64,
            evidence,
            ..
        } = &index.ty
        else {
            return index.clone();
        };
        let Some(narrowed_left) = Self::narrow_index_operand(left) else {
            return index.clone();
        };
        let Some(narrowed_right) = Self::narrow_index_operand(right) else {
            return index.clone();
        };
        binary_with(
            index,
            None,
            Some(narrowed_left),
            Some(narrowed_right),
            Some(int_type(32, Signedness::Signed, evidence)),
        )
    }

    fn narrow_index_operand(operand: &SemanticExpression) -> Option<SemanticExpression> {
        let narrowed = Self::narrow_index_arithmetic(&Self::peel_index_widening(operand));
        match &narrowed.kind {
            SemanticExpressionKind::Constant { .. } => {
                let value = try_int64(&narrowed)?;
                if (i32::MIN as i64..=i32::MAX as i64).contains(&value) {
                    Some(make_constant(
                        ConstValue::I32(value as i32),
                        int_type(32, Signedness::Signed, &narrowed.evidence),
                        &narrowed.evidence,
                    ))
                } else {
                    None
                }
            }
            _ => {
                if matches!(
                    narrowed.ty,
                    TypeConstraint::Integer { width, .. } if width <= 32
                ) {
                    Some(narrowed)
                } else {
                    None
                }
            }
        }
    }

    /// <summary>
    /// 寻址用的抬宽（<c>sign_extend</c> / <c>zero_extend</c> / 整型 convert）在
    /// C# 下标里没有对应物。只剥操作数已经是整数的那一层，避免把指针抬宽收成下标。
    /// 不剥 <c>truncate</c>：那会改值。
    /// </summary>
    fn peel_index_widening(index: &SemanticExpression) -> SemanticExpression {
        let mut current = index.clone();
        loop {
            let Some((op, inner)) = unary_parts(&current) else {
                break;
            };
            if !matches!(
                op,
                "sign_extend" | "zero_extend" | "int_convert" | "uint_convert" | "cast"
            ) {
                break;
            }
            if !matches!(inner.ty, TypeConstraint::Integer { .. }) {
                break;
            }
            current = (**inner).clone();
        }
        current
    }

    /// Local mirror of C# `CanCastArrayElementType` (C# line 6709, part-2
    /// region): the element type is castable unless undetermined.
    #[allow(dead_code)]
    /// C# `CanCastArrayElementType` (C# line 6709, part-2 range) — replaces
    /// the part-1 one-line mirror with the faithful port.
    fn can_cast_array_element_type(ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::Integer { .. }
            | TypeConstraint::Float { .. }
            | TypeConstraint::Enum { .. } => true,
            TypeConstraint::ManagedReference { ty: Some(key), .. }
            | TypeConstraint::ManagedValue { ty: key, .. } => {
                !key.assembly.is_empty() && CSharpTypeRenderer::is_direct_type_name(key)
            }
            _ => false,
        }
    }

    fn emit_array_receiver(&self, element: &SemanticExpression) -> Option<TokenStream> {
        let SemanticExpressionKind::ArrayElement { array, .. } = &element.kind else {
            unreachable!()
        };
        // `ref T[] array` 形参在语义层按值视图走，类型落成数组名的 ManagedValue
        let array_is_view = matches!(
            &array.ty,
            TypeConstraint::ManagedValue { ty: view, .. } if ManagedArrayType::is_array_key(view)
        );
        if ManagedArrayType::is_array(&self.type_of(array))
            || ManagedArrayType::is_array(&array.ty)
            || array_is_view
            || ArrayAddressing::is_native_array_value(&self.type_of(array))
            || ArrayAddressing::is_native_array_value(&array.ty)
            || Self::is_span_value(&self.type_of(array))
            || Self::is_span_value(&array.ty)
            // metadata 声明成 T* 的形参 / 字段 … 指针元素访问 p[i] / *p
            || CSharpTypeRenderer::is_pointer(&array.ty)
            || CSharpTypeRenderer::is_pointer(&self.type_of(array))
        {
            return Some(self.emit_operand(array, None, false));
        }

        let array_key = ManagedArrayType::try_create(&element.ty)?;
        if !Self::can_cast_array_element_type(&element.ty) {
            return None;
        }
        let array_type = TypeConstraint::ManagedReference {
            ty: Some(array_key),
            evidence: element.evidence.clone(),
        };
        if CSharpTypeRenderer::render_name(&array_type) == "object" {
            return None;
        }
        Some(paren(cast_to(
            &array_type,
            self.emit_operand(array, None, false),
        )))
    }

    /// <summary>可交换的运算：常量摆在右边才像人写的（<c>i + 1</c> 而不是 <c>1 + i</c>）。</summary>
    const COMMUTATIVE: [&'static str; 9] = ["+", "+f", "*", "*f", "&", "|", "^", "==", "!="];

    /// <summary>
    /// clang（LLVM）把 <c>x - c</c> 规范成 <c>x + (-c)</c>：源码多半是减法。
    /// 只认小于 0 的浮点常数（-0、NaN 照旧）；常数按位串存的按宽度解读。
    /// </summary>
    fn subtraction_view(binary: &SemanticExpression) -> SemanticExpression {
        let Some((op, _, right)) = binary_parts(binary) else {
            return binary.clone();
        };
        if op != "+f" {
            return binary.clone();
        }
        let SemanticExpressionKind::Constant { .. } = &right.kind else {
            return binary.clone();
        };
        let TypeConstraint::Float { width, .. } = &right.ty else {
            return binary.clone();
        };
        let Some(value) = const_value_of(right) else {
            return binary.clone();
        };
        let Some(float_value) = Self::float_value(value, *width) else {
            return binary.clone();
        };
        if float_value < 0.0 {
            let negated = with_const_value(right, ConstValue::F64(-float_value));
            binary_with(binary, Some("-f"), None, Some(negated), None)
        } else {
            binary.clone()
        }
    }

    /// <summary>
    /// 整数加一个负字面量写成减它的绝对值：<c>artifact.OrderID + -1000000000</c> → <c>artifact.OrderID - 1000000000</c>。
    /// 绝对值在这个宽度里写不出来（int.MinValue）、无符号、字符的不动。
    /// </summary>
    fn negative_addend(binary: &SemanticExpression) -> SemanticExpression {
        let Some((op, _, right)) = binary_parts(binary) else {
            return binary.clone();
        };
        if op != "+" {
            return binary.clone();
        }
        let Some(value) = const_value_of(right) else {
            return binary.clone();
        };
        if !matches!(
            value,
            ConstValue::I8(_) | ConstValue::I16(_) | ConstValue::I32(_) | ConstValue::I64(_)
        ) {
            return binary.clone();
        }
        let TypeConstraint::Integer {
            width,
            signedness,
            is_character,
            ..
        } = &right.ty
        else {
            return binary.clone();
        };
        if *is_character || *signedness == Signedness::Unsigned || *width <= 1 {
            return binary.clone();
        }
        let Some(bits) = try_int64(right) else {
            return binary.clone();
        };
        if bits >= 0 {
            return binary.clone();
        }
        let floor = if *width >= 64 {
            i64::MIN
        } else {
            -(1i64 << (*width - 1))
        };
        if bits <= floor {
            return binary.clone();
        }
        let magnitude = -bits;
        let new_value = match value {
            ConstValue::I8(_) => ConstValue::I8(magnitude as i8),
            ConstValue::I16(_) => ConstValue::I16(magnitude as i16),
            ConstValue::I32(_) => ConstValue::I32(magnitude as i32),
            _ => ConstValue::I64(magnitude),
        };
        let negated = with_const_value(right, new_value);
        binary_with(binary, Some("-"), None, Some(negated), None)
    }

    fn float_value(raw: &ConstValue, width: i32) -> Option<f64> {
        match raw {
            ConstValue::F32(v) => Some(*v as f64),
            ConstValue::F64(v) => Some(*v),
            _ => {
                let bits = try_int64_value(raw)?;
                Some(if width == 32 {
                    f32::from_bits(bits as u32) as f64
                } else {
                    f64::from_bits(bits as u64)
                })
            }
        }
    }

    /// <summary>
    /// 一侧是 0 / 1 的值（比较的结果、bool）、另一侧是整数常量的整数运算，值只有两种：<c>c ? f(1) : f(0)</c>。
    /// 两个值按运算结果的宽度回绕着算（补码），与机器码逐位相同。结果不是 32 / 64 位整数、常量读不出的不动。
    /// </summary>
    fn two_valued(binary: &SemanticExpression) -> Option<SemanticExpression> {
        let (op, left, right) = binary_parts(binary)?;
        if !matches!(op, "<<" | "*" | "+" | "-" | "|" | "&" | "^") {
            return None;
        }
        let TypeConstraint::Integer {
            width: result_width,
            signedness: result_signedness,
            is_character,
            evidence: result_evidence,
            ..
        } = &binary.ty
        else {
            return None;
        };
        if !matches!(*result_width, 32 | 64) || *is_character {
            return None;
        }
        let result_width = *result_width;
        let result_signedness = *result_signedness;
        let result_evidence = result_evidence.clone();

        // (flag, constant, flagOnLeft)
        let (flag, constant, flag_on_left): (SemanticExpression, SemanticExpression, bool) =
            if matches!(right.kind, SemanticExpressionKind::Constant { .. })
                && Self::is_boolean(&left.ty)
                && !matches!(left.kind, SemanticExpressionKind::Constant { .. })
            {
                ((**left).clone(), (**right).clone(), true)
            } else if matches!(left.kind, SemanticExpressionKind::Constant { .. })
                && Self::is_boolean(&right.ty)
                && !matches!(right.kind, SemanticExpressionKind::Constant { .. })
                && op != "<<"
            {
                ((**right).clone(), (**left).clone(), false)
            } else {
                return None;
            };

        let constant_value = const_value_of(&constant)?;
        if matches!(
            constant_value,
            ConstValue::Null
                | ConstValue::Bool(_)
                | ConstValue::Char(_)
                | ConstValue::F32(_)
                | ConstValue::F64(_)
                | ConstValue::Str(_)
        ) {
            return None;
        }
        let other = try_int64(&constant)?;

        let apply = |bit: i64| -> Option<i64> {
            let (l, r) = if flag_on_left {
                (bit, other)
            } else {
                (other, bit)
            };
            let value: i64 = match op {
                "<<" => {
                    if (0..64).contains(&r) && r < result_width as i64 {
                        l.wrapping_shl(r as u32)
                    } else {
                        return None;
                    }
                }
                "*" => l.wrapping_mul(r),
                "+" => l.wrapping_add(r),
                "-" => l.wrapping_sub(r),
                "|" => l | r,
                "&" => l & r,
                "^" => l ^ r,
                _ => return None,
            };
            if result_width == 64 {
                Some(value)
            } else if result_signedness == Signedness::Unsigned {
                Some((value as u32) as i64)
            } else {
                Some((value as i32) as i64)
            }
        };

        // (1, 0) 就是这颗 0 / 1 的值本身：没有可折的
        let when_true = apply(1)?;
        let when_false = apply(0)?;
        if (when_true, when_false) == (1, 0) {
            return None;
        }

        // 两个值都放得进 int 时按 int 写；放不下的按运算结果的类型写。
        let plain = |value: i64| -> bool {
            if result_width == 64 && result_signedness == Signedness::Unsigned {
                (value as u64) <= i32::MAX as u64
            } else {
                (i32::MIN as i64..=i32::MAX as i64).contains(&value)
            }
        };
        let arms_ty = if plain(when_true) && plain(when_false) {
            int_type(32, Signedness::Signed, &result_evidence)
        } else {
            binary.ty.clone()
        };
        let literal = |value: i64| -> SemanticExpression {
            let arms_width = match &arms_ty {
                TypeConstraint::Integer { width, .. } => *width,
                _ => 32,
            };
            let arms_signed = !matches!(
                arms_ty,
                TypeConstraint::Integer {
                    signedness: Signedness::Unsigned,
                    ..
                }
            );
            let v = if arms_width == 64 {
                if arms_signed {
                    ConstValue::I64(value)
                } else {
                    ConstValue::U64(value as u64)
                }
            } else if arms_signed {
                ConstValue::I32(value as i32)
            } else {
                ConstValue::U32(value as u32)
            };
            make_constant(v, arms_ty.clone(), &constant.evidence)
        };

        Some(SemanticExpression::new(
            SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from("ssa.select"),
                arguments: Arc::from(vec![flag, literal(when_true), literal(when_false)]),
                access: None,
                is_slot_address: false,
                access_width: 0,
                structure_return: None,
                calls_resolved_method: false,
                float_registers: Arc::from(Vec::new()),
                argument_registers: Arc::from(Vec::new()),
                usage_method: None,
                usage_field: None,
            },
            arms_ty,
            binary.evidence.clone(),
        ))
    }

    fn emit_binary(&self, binary: &SemanticExpression) -> TokenStream {
        if let Some(chosen) = Self::two_valued(binary) {
            return self.emit(&chosen);
        }
        if let Some(zero_extended) = self.low_word_zero_extension(binary) {
            return self.emit(&zero_extended);
        }
        let emitted = self.emit_binary_written(binary);
        self.plain_in_emitted(emitted, binary)
    }

    /// C# `EmitBinary` 的 `PlainIn` 收尾：直接二进制式、或 `(long)(<binary>)`
    /// 形态时把字面量后缀去掉（`CSharpLiteralSuffix.PlainIn`）。
    fn plain_in_emitted(&self, emitted: TokenStream, binary: &SemanticExpression) -> TokenStream {
        if let Some((cast_prefix, inner)) = split_cast_binary(&emitted) {
            if let Some((op_idx, op)) = top_level_binary_op(&inner) {
                let left = slice_stream(&inner, 0, op_idx);
                let right = slice_stream(&inner, op_idx + 1, inner.tokens.len());
                let (new_left, new_right) =
                    CSharpLiteralSuffix::plain_in(&op, &left, &right, &|other| {
                        self.written_type_name(other, binary)
                    });
                if new_left.tokens == left.tokens && new_right.tokens == right.tokens {
                    return emitted;
                }
                let mut new_inner = new_left;
                new_inner.token(op.clone());
                extend_stream(&mut new_inner, new_right);
                let mut out = TokenStream {
                    tokens: cast_prefix,
                };
                extend_stream(&mut out, paren(new_inner));
                return out;
            }
            return emitted;
        }
        match top_level_binary_op(&emitted) {
            Some((op_idx, op)) => {
                // direct binary only when the whole stream is the binary
                // (not a parenthesized / conditional / assignment stream)
                if is_parenthesized(&emitted) {
                    return emitted;
                }
                let left = slice_stream(&emitted, 0, op_idx);
                let right = slice_stream(&emitted, op_idx + 1, emitted.tokens.len());
                let (new_left, new_right) =
                    CSharpLiteralSuffix::plain_in(&op, &left, &right, &|other| {
                        self.written_type_name(other, binary)
                    });
                let mut out = new_left;
                out.token(op);
                extend_stream(&mut out, new_right);
                out
            }
            None => emitted,
        }
    }

    /// <summary>运算里不是字面量的那一侧在 C# 里的类型名：写出了转换的就是转换到的类型，否则按语义类型。</summary>
    fn written_type_name(
        &self,
        written: &TokenStream,
        binary: &SemanticExpression,
    ) -> Option<String> {
        let mut current = written.clone();
        while is_parenthesized(&current) && current.tokens.len() >= 2 {
            // CastExpressionSyntax check happens before peeling further:
            // `(T)x` is not parenthesized at its top (matching close is not last)
            break;
        }
        let _ = &mut current;
        // unwrap outer parens that wrap the whole stream
        let mut inner = written.clone();
        while is_parenthesized(&inner) && inner.tokens.len() >= 2 {
            inner = slice_stream(&inner, 1, inner.tokens.len() - 1);
        }
        // cast `(T)operand`
        if inner.tokens.first().map(|t| t.text.as_str()) == Some("(") {
            if let Some(close) = matching_close_idx(&inner, 0) {
                if close < inner.tokens.len() - 1
                    && is_cast_like_stream(&inner)
                    && !matches!(
                        inner.tokens[close + 1].text.as_str(),
                        "&" | "|"
                            | "^"
                            | "+"
                            | "-"
                            | "*"
                            | "/"
                            | "%"
                            | "<<"
                            | ">>"
                            | "=="
                            | "!="
                            | "<"
                            | ">"
                            | "<="
                            | ">="
                            | "&&"
                            | "||"
                            | "?"
                            | ":"
                            | "??"
                            | "="
                            | "."
                    )
                {
                    let type_text: String = inner.tokens[1..close]
                        .iter()
                        .map(|t| t.text.clone())
                        .collect::<Vec<_>>()
                        .join(" ");
                    // `cast.Type.ToString()` — normalized single name here
                    let compact: String =
                        type_text.split_whitespace().collect::<Vec<_>>().join(" ");
                    return Some(compact);
                }
            }
        }
        let (_, left, right) = binary_parts(binary)?;
        let operand = if matches!(left.kind, SemanticExpressionKind::Constant { .. }) {
            right.as_ref()
        } else {
            left.as_ref()
        };
        if matches!(operand.kind, SemanticExpressionKind::Constant { .. }) {
            None
        } else {
            Some(CSharpTypeRenderer::render_name(&self.type_of(operand)))
        }
    }

    /// C# `IsBoolean(TypeConstraint)` (internal static).
    pub(crate) fn is_boolean(ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::Integer { width: 1, .. } => true,
            TypeConstraint::ManagedValue { ty: key, .. } => {
                key.namespace.as_ref() == "System" && key.name.as_ref() == "Boolean"
            }
            _ => false,
        }
    }

    fn is_boolean_valued(&self, expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Binary { operator, .. } => {
                Self::produces_boolean(operator) || Self::is_boolean(&self.type_of(expression))
            }
            SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "!" => true,
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "cselect" && arguments.len() == 3 => {
                Self::is_boolean(&self.type_of(expression))
                    || (self.boolean_arm(&arguments[1], &arguments[2])
                        && self.boolean_arm(&arguments[2], &arguments[1]))
            }
            _ => Self::is_boolean(&self.type_of(expression)),
        }
    }

    fn boolean_arm(&self, arm: &SemanticExpression, other: &SemanticExpression) -> bool {
        if matches!(arm.kind, SemanticExpressionKind::Constant { .. }) {
            (is_literal_expr(arm, 0) || is_literal_expr(arm, 1))
                && !matches!(other.kind, SemanticExpressionKind::Constant { .. })
                && self.is_boolean_valued(other)
        } else {
            self.is_boolean_valued(arm)
        }
    }

    fn is_enum_like(&self, ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::Enum { .. } => true,
            TypeConstraint::ManagedValue { ty: key, .. } => {
                self.enums_ref().map(|e| e.is_enum(key)).unwrap_or(false)
            }
            TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                self.enums_ref().map(|e| e.is_enum(key)).unwrap_or(false)
            }
            _ => false,
        }
    }

    pub(crate) fn is_span_type(key: &TypeKey) -> bool {
        if key.namespace.as_ref() != "System" {
            return false;
        }
        match key.name.as_ref() {
            "Span`1" | "ReadOnlySpan`1" => true,
            "Span" | "ReadOnlySpan" if key.generic_arguments.len() == 1 => true,
            _ => PrintedGenericTypeKeys::try_parse(key).is_some_and(|parsed| {
                matches!(parsed.name.as_ref(), "Span" | "ReadOnlySpan")
                    && parsed.generic_arguments.len() == 1
            }),
        }
    }

    pub(crate) fn is_span_value(ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::ManagedValue { ty, .. }
            | TypeConstraint::ManagedReference { ty: Some(ty), .. }
            | TypeConstraint::ManagedByRef { ty: Some(ty), .. } => Self::is_span_type(ty),
            _ => false,
        }
    }

    pub(crate) fn is_by_reference_type(key: &TypeKey) -> bool {
        if !matches!(key.namespace.as_ref(), "System" | "System.Runtime.CompilerServices") {
            return false;
        }
        match key.name.as_ref() {
            "ByReference`1" | "ByReference" => true,
            _ => PrintedGenericTypeKeys::try_parse(key).is_some_and(|parsed| {
                parsed.name.as_ref() == "ByReference" && parsed.generic_arguments.len() == 1
            }),
        }
    }

    fn enum_key(&self, ty: &TypeConstraint) -> Option<TypeKey> {
        match ty {
            TypeConstraint::Enum { ty: key, .. } => Some(key.clone()),
            TypeConstraint::ManagedValue { ty: key, .. }
                if self.enums_ref().map(|e| e.is_enum(key)).unwrap_or(false) =>
            {
                Some(key.clone())
            }
            _ => None,
        }
    }

    fn is_numeric(ty: &TypeConstraint) -> bool {
        matches!(
            ty,
            TypeConstraint::Integer { width, .. } if *width > 1
        ) || matches!(
            ty,
            TypeConstraint::Float { .. } | TypeConstraint::Enum { .. }
        )
    }

    fn is_untyped(ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. } => true,
            TypeConstraint::ManagedReference { ty: None, .. } => true,
            TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                key.namespace.as_ref() == "System" && key.name.as_ref() == "Object"
            }
            _ => false,
        }
    }

    fn is_unsigned_word(ty: &TypeConstraint) -> bool {
        matches!(
            ty,
            TypeConstraint::Integer {
                signedness: Signedness::Unsigned,
                width,
                ..
            } if *width > 1
        )
    }

    fn is_reference_storage(ty: &TypeConstraint) -> bool {
        matches!(
            ty,
            TypeConstraint::ManagedReference { .. }
                | TypeConstraint::Unknown { .. }
                | TypeConstraint::Conflict { .. }
        )
    }

    fn is_zero_constant(expression: &SemanticExpression) -> bool {
        match const_value_of(expression) {
            Some(
                ConstValue::I8(0)
                | ConstValue::I16(0)
                | ConstValue::I32(0)
                | ConstValue::I64(0)
                | ConstValue::U8(0)
                | ConstValue::U16(0)
                | ConstValue::U32(0)
                | ConstValue::U64(0),
            ) => true,
            _ => false,
        }
    }

    fn is_integer_literal(expression: &SemanticExpression) -> bool {
        matches!(
            const_value_of(expression),
            Some(
                ConstValue::I8(_)
                    | ConstValue::I16(_)
                    | ConstValue::I32(_)
                    | ConstValue::I64(_)
                    | ConstValue::U8(_)
                    | ConstValue::U16(_)
                    | ConstValue::U32(_)
                    | ConstValue::U64(_)
            )
        )
    }

    fn produces_boolean(operation: &str) -> bool {
        matches!(
            operation,
            "==" | "!=" | "<" | "<=" | ">" | ">=" | "&&" | "||"
        )
    }

    /// C# `AlignBitwiseLiteral`: 枚举按位运算的立即数收成枚举成员名；与非负常量相与后高位为零时结果沿用操作数宽度。
    fn align_bitwise_literal(&self, binary: &SemanticExpression) -> SemanticExpression {
        let Some((op, left, right)) = binary_parts(binary) else {
            return binary.clone();
        };
        if !matches!(op, "&" | "|" | "^") {
            return binary.clone();
        }

        let on_right = matches!(right.kind, SemanticExpressionKind::Constant { .. });
        let literal = if on_right { right } else { left };
        if !matches!(literal.kind, SemanticExpressionKind::Constant { .. }) {
            return binary.clone();
        }
        let Some(bits) = try_int64(literal) else {
            return binary.clone();
        };
        let operand = if on_right { left } else { right };
        let ty = self.type_of(operand);
        if let Some(key) = self.enum_key(&ty) {
            if self
                .enums_ref()
                .map(|e| e.try_name(&key, bits as u64).is_some())
                .unwrap_or(false)
            {
                let mut member = (**literal).clone();
                member.ty = ty.clone();
                return if on_right {
                    binary_with(binary, None, None, Some(member), Some(ty))
                } else {
                    binary_with(binary, None, Some(member), None, Some(ty))
                };
            }
        }

        let literal_is_int = match &literal.kind {
            SemanticExpressionKind::Constant { value, .. } => matches!(
                value,
                ConstValue::I8(_)
                    | ConstValue::I16(_)
                    | ConstValue::I32(_)
                    | ConstValue::I64(_)
                    | ConstValue::U8(_)
                    | ConstValue::U16(_)
                    | ConstValue::U32(_)
                    | ConstValue::U64(_)
            ),
            _ => false,
        };
        if op == "&"
            && matches!(&binary.ty, TypeConstraint::Integer { width: 64, .. })
            && literal_is_int
            && !self.is_enum_like(&operand.ty)
        {
            if let TypeConstraint::Integer {
                width: 32,
                signedness,
                is_character: false,
                ..
            } = &ty
            {
                let fits = bits >= 0
                    && bits
                        <= if *signedness == Signedness::Unsigned {
                            u32::MAX as i64
                        } else {
                            i32::MAX as i64
                        };
                if fits {
                    return binary_with(binary, None, None, None, Some(ty));
                }
            }
        }
        binary.clone()
    }

    fn signed_or_unsigned_view(
        &self,
        operand: &SemanticExpression,
        compare: &SemanticExpression,
    ) -> SemanticExpression {
        let unsigned = self.unsigned_view(operand);
        if !matches!(unsigned.kind, SemanticExpressionKind::Unary { .. }) || unsigned != *operand {
            // C# ReferenceEquals check: unsigned_view returns the same node
            // unchanged when it does not wrap; our clone-equality is the
            // structural stand-in.
            if unsigned != *operand {
                return unsigned;
            }
        }
        let Some((_, compare_left, compare_right)) = binary_parts(compare) else {
            return operand.clone();
        };
        let unsigned_side = |ty: &TypeConstraint| {
            matches!(
                ty,
                TypeConstraint::Integer {
                    signedness: Signedness::Unsigned,
                    width: 32 | 64,
                    is_character: false,
                    ..
                }
            )
        };
        if !unsigned_side(&compare_left.ty)
            && !unsigned_side(&compare_right.ty)
            && matches!(
                operand.ty,
                TypeConstraint::Integer {
                    signedness: Signedness::Signed,
                    width: 32 | 64,
                    is_character: false,
                    ..
                }
            )
        {
            let signed_view_ty = operand.ty.clone();
            return self.signed_view(operand, &signed_view_ty);
        }
        operand.clone()
    }

    fn signed_view(
        &self,
        operand: &SemanticExpression,
        signed_view_ty: &TypeConstraint,
    ) -> SemanticExpression {
        let TypeConstraint::Integer {
            width: view_width, ..
        } = signed_view_ty
        else {
            return operand.clone();
        };
        if let SemanticExpressionKind::Local { .. } = &operand.kind {
            if let TypeConstraint::Integer {
                signedness: Signedness::Unsigned,
                width,
                is_character: false,
                ..
            } = self.type_of(operand)
            {
                if width == *view_width {
                    return make_unary(
                        "cast",
                        operand.clone(),
                        signed_view_ty.clone(),
                        &operand.evidence,
                    );
                }
            }
            return operand.clone();
        }
        if let Some(declared) = self.declared_type(operand) {
            if let TypeConstraint::Integer {
                signedness: Signedness::Unsigned,
                width,
                is_character: false,
                ..
            } = declared
            {
                if width == *view_width {
                    let mut retyped = operand.clone();
                    retyped.ty = declared.clone();
                    return make_unary("cast", retyped, signed_view_ty.clone(), &operand.evidence);
                }
            }
        }
        operand.clone()
    }

    fn unsigned_view(&self, operand: &SemanticExpression) -> SemanticExpression {
        let TypeConstraint::Integer {
            signedness: Signedness::Unsigned,
            width: 32 | 64,
            is_character: false,
            ..
        } = &operand.ty
        else {
            return operand.clone();
        };
        let view = operand.ty.clone();
        if let SemanticExpressionKind::Local { .. } = &operand.kind {
            return if matches!(self.type_of(operand), TypeConstraint::Integer { .. }) {
                make_unary("cast", operand.clone(), view, &operand.evidence)
            } else {
                operand.clone()
            };
        }
        match self.declared_type(operand) {
            Some(TypeConstraint::Integer {
                width,
                signedness,
                is_character: false,
                ..
            }) if width > 1 && signedness != Signedness::Unsigned => {
                let mut retyped = operand.clone();
                retyped.ty = TypeConstraint::Integer {
                    width,
                    signedness,
                    evidence: operand.evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                };
                make_unary("cast", retyped, view, &operand.evidence)
            }
            _ => operand.clone(),
        }
    }

    /// C# `DeclaredType` — parameter/field/call arms need sibling hooks
    /// absent from the E4 stubs (`DeclaredParameterType`,
    /// `CSharpCoercion.FieldType`/`ReturnType`); those arms yield None.
    /// The parameter arm is wired to E3-A
    /// `CSharpSymbolNames::declared_parameter_type` (csharp_symbol_names.rs:93),
    /// whose signature matches C# `DeclaredParameterType(index)` exactly.
    fn declared_type(&self, operand: &SemanticExpression) -> Option<TypeConstraint> {
        match &operand.kind {
            SemanticExpressionKind::Parameter { index, .. } => {
                self.names.declared_parameter_type(*index)
            }
            SemanticExpressionKind::Binary { .. } => self.declared_binary_type(operand),
            SemanticExpressionKind::Unary { operator, .. }
                if matches!(
                    operator.as_ref(),
                    "cast"
                        | "truncate"
                        | "sign_extend"
                        | "zero_extend"
                        | "int_convert"
                        | "uint_convert"
                ) =>
            {
                Some(operand.ty.clone())
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if SemanticSubstitution::is_select(name.as_ref()) && arguments.len() == 3 => {
                Self::select_arm_type(operand, &|e| self.type_of(e))
                    .or_else(|| Some(self.type_of(&arguments[1])))
            }
            _ => None,
        }
    }

    fn declared_binary_type(&self, binary: &SemanticExpression) -> Option<TypeConstraint> {
        let (op, left, right) = binary_parts(binary)?;
        if matches!(
            op,
            "+" | "-" | "*" | "/" | "%" | "&" | "|" | "^" | "<<" | ">>"
        ) {
            let left_ty = self.type_of(left);
            let right_ty = self.type_of(right);
            let shift = matches!(op, "<<" | ">>");
            if let TypeConstraint::Integer {
                width: lw,
                signedness: Signedness::Signed,
                is_character: false,
                ..
            } = &left_ty
            {
                if *lw <= 32
                    && (shift
                        || matches!(
                            &right_ty,
                            TypeConstraint::Integer {
                                width: rw,
                                signedness: Signedness::Signed,
                                is_character: false,
                                ..
                            } if *rw <= 32
                        ))
                {
                    return Some(int_type(32, Signedness::Signed, &binary.evidence));
                }
                if *lw == 64
                    && (shift
                        || matches!(
                            &right_ty,
                            TypeConstraint::Integer {
                                signedness: Signedness::Signed,
                                is_character: false,
                                ..
                            }
                        ))
                {
                    return Some(int_type(64, Signedness::Signed, &binary.evidence));
                }
            }
        }
        None
    }

    fn effective_mask_width(ty: &TypeConstraint) -> i32 {
        match ty {
            TypeConstraint::Integer {
                is_character: true, ..
            } => 16,
            TypeConstraint::Integer { width, .. } => *width,
            _ => 0,
        }
    }

    fn mask_value(value: &ConstValue) -> Option<u64> {
        match value {
            ConstValue::Char(c) => Some(*c as u64),
            ConstValue::U8(v) => Some(*v as u64),
            ConstValue::U16(v) => Some(*v as u64),
            ConstValue::U32(v) => Some(*v as u64),
            ConstValue::U64(v) => Some(*v),
            ConstValue::I8(v) if *v >= 0 => Some(*v as u64),
            ConstValue::I16(v) if *v >= 0 => Some(*v as u64),
            ConstValue::I32(v) if *v >= 0 => Some(*v as u64),
            ConstValue::I64(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }

    fn is_width_mask(&self, binary: &SemanticExpression) -> bool {
        let Some((op, left, right)) = binary_parts(binary) else {
            return false;
        };
        if op != "&" || !matches!(right.kind, SemanticExpressionKind::Constant { .. }) {
            return false;
        }
        let Some(mask_ty) = const_value_of(right) else {
            return false;
        };
        let left_ty = self.type_of(left);
        let TypeConstraint::Integer {
            signedness: Signedness::Unsigned,
            ..
        } = &left_ty
        else {
            return false;
        };
        let width = Self::effective_mask_width(&left_ty);
        width > 1 && width < 64 && Self::mask_value(mask_ty) == Some((1u64 << width) - 1)
    }

    fn peel_character_compare(&self, binary: &SemanticExpression) -> SemanticExpression {
        let Some((op, _, _)) = binary_parts(binary) else {
            return binary.clone();
        };
        if !matches!(op, "==" | "!=" | "<" | "<=" | ">" | ">=") {
            return binary.clone();
        }
        let (_, left, right) = binary_parts(binary).unwrap();
        if let Some(peeled) = self.peel_character_widening(left) {
            if matches!(right.kind, SemanticExpressionKind::Constant { .. }) {
                return binary_with(binary, None, Some(peeled), None, None);
            }
        }
        if let Some(peeled) = self.peel_character_widening(right) {
            if matches!(left.kind, SemanticExpressionKind::Constant { .. }) {
                return binary_with(binary, None, None, Some(peeled), None);
            }
        }
        binary.clone()
    }

    fn peel_character_widening(
        &self,
        expression: &SemanticExpression,
    ) -> Option<SemanticExpression> {
        if let Some((op, inner)) = unary_parts(expression) {
            if Self::is_integer_widening(op) {
                let deepest = self
                    .peel_character_widening(inner)
                    .unwrap_or_else(|| (**inner).clone());
                if CSharpTypeRenderer::is_character(&self.type_of(&deepest)) {
                    return Some(deepest);
                }
            }
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        {
            if Self::is_integer_widening(name.as_ref()) && arguments.len() == 1 {
                let deepest = self
                    .peel_character_widening(&arguments[0])
                    .unwrap_or_else(|| arguments[0].clone());
                if CSharpTypeRenderer::is_character(&self.type_of(&deepest)) {
                    return Some(deepest);
                }
            }
        }
        if let Some((op, left, right)) = binary_parts(expression) {
            if op == "&" {
                if CSharpTypeRenderer::is_character(&self.type_of(left)) {
                    if let SemanticExpressionKind::Constant { .. } = &right.kind {
                        if let Some(v) = const_value_of(right) {
                            if Self::mask_value(v) == Some(0xFFFF) {
                                return Some((**left).clone());
                            }
                        }
                    }
                }
                if CSharpTypeRenderer::is_character(&self.type_of(right)) {
                    if let SemanticExpressionKind::Constant { .. } = &left.kind {
                        if let Some(v) = const_value_of(left) {
                            if Self::mask_value(v) == Some(0xFFFF) {
                                return Some((**right).clone());
                            }
                        }
                    }
                }
            }
        }
        None
    }

    fn is_integer_widening(name: &str) -> bool {
        matches!(
            name,
            "int_convert"
                | "uint_convert"
                | "cast"
                | "zero_extend"
                | "sign_extend"
                | "truncate"
                | "op_Implicit"
                | "op_Explicit"
        )
    }

    fn emit_shift_count(&self, count: &SemanticExpression) -> TokenStream {
        let int32 = int_type(32, Signedness::Signed, &count.evidence);
        if let SemanticExpressionKind::Constant { .. } = &count.kind {
            if let Some(typed) = CSharpLiteralTyping::retpe(count, &int32, self.enums_ref()) {
                return self.emit(&typed);
            }
        }
        if CSharpTypeRenderer::render_name(&self.type_of(count)) == "int" {
            return self.emit_operand(count, None, false);
        }
        if Self::is_boolean(&self.type_of(count)) {
            return CSharpCoercion::apply(
                self.emit_operand(count, None, false),
                &self.type_of(count),
                &int32,
            );
        }
        cast_to_name("int", self.emit_operand(count, Some("cast"), false))
    }

    fn with_typed_literal(&self, binary: &SemanticExpression) -> SemanticExpression {
        let Some((op, _, _)) = binary_parts(binary) else {
            return binary.clone();
        };
        if matches!(op, "<<" | ">>" | ">>u") {
            return self.in_long_context(binary);
        }
        let (_, left, right) = binary_parts(binary).unwrap();
        if Self::is_boolean(&self.type_of(left)) || Self::is_boolean(&self.type_of(right)) {
            return binary.clone();
        }
        if self.is_enum_like(&self.type_of(left)) || self.is_enum_like(&self.type_of(right)) {
            return binary.clone();
        }
        let preserves64_bit_arithmetic = matches!(
            &binary.ty,
            TypeConstraint::Integer {
                width: 64,
                is_character: false,
                ..
            }
        ) && matches!(op, "+" | "-" | "*" | "/" | "%" | "<<" | ">>" | ">>u");
        if matches!(right.kind, SemanticExpressionKind::Constant { .. })
            && !matches!(left.kind, SemanticExpressionKind::Constant { .. })
            && !(preserves64_bit_arithmetic
                && matches!(
                    self.type_of(right),
                    TypeConstraint::Integer { width: 64, .. }
                )
                && matches!(
                    self.type_of(left),
                    TypeConstraint::Integer { width, .. } if width < 64
                ))
        {
            if let Some(typed) =
                CSharpLiteralTyping::retpe(right, &self.type_of(left), self.enums_ref())
            {
                return self.in_long_context(&binary_with(binary, None, None, Some(typed), None));
            }
        }
        if matches!(left.kind, SemanticExpressionKind::Constant { .. })
            && !matches!(right.kind, SemanticExpressionKind::Constant { .. })
            && !(preserves64_bit_arithmetic
                && matches!(
                    self.type_of(left),
                    TypeConstraint::Integer { width: 64, .. }
                )
                && matches!(
                    self.type_of(right),
                    TypeConstraint::Integer { width, .. } if width < 64
                ))
        {
            if let Some(typed) =
                CSharpLiteralTyping::retpe(left, &self.type_of(right), self.enums_ref())
            {
                return self.in_long_context(&binary_with(binary, None, Some(typed), None, None));
            }
        }
        self.in_long_context(binary)
    }

    fn in_long_context(&self, binary: &SemanticExpression) -> SemanticExpression {
        let Some((op, left, right)) = binary_parts(binary) else {
            return binary.clone();
        };
        if matches!(right.kind, SemanticExpressionKind::Constant { .. })
            && !matches!(left.kind, SemanticExpressionKind::Constant { .. })
            && CSharpTypeRenderer::render_name(&self.type_of(left)) == "long"
            && !self.emits_as_narrower_than_64(left)
        {
            if let Some(plain) = CSharpLiteralTyping::in_long_context(right) {
                return binary_with(binary, None, None, Some(plain), None);
            }
        }
        if Self::produces_boolean(op)
            && matches!(left.kind, SemanticExpressionKind::Constant { .. })
            && !matches!(right.kind, SemanticExpressionKind::Constant { .. })
            && CSharpTypeRenderer::render_name(&self.type_of(right)) == "long"
            && !self.emits_as_narrower_than_64(right)
        {
            if let Some(plain) = CSharpLiteralTyping::in_long_context(left) {
                return binary_with(binary, None, Some(plain), None, None);
            }
        }
        binary.clone()
    }

    fn emits_as_narrower_than_64(&self, operand: &SemanticExpression) -> bool {
        if matches!(self.type_of(operand), TypeConstraint::Integer { width, .. } if width < 64) {
            return true;
        }
        if let SemanticExpressionKind::Unary { operator, operand: inner } = &operand.kind {
            if matches!(operator.as_ref(), "sign_extend" | "zero_extend" | "cast")
                && matches!(self.type_of(inner), TypeConstraint::Integer { width, .. } if width < 64)
                && matches!(self.type_of(operand), TypeConstraint::Integer { width: 64, .. })
            {
                let from_name = CSharpTypeRenderer::render_name(&self.type_of(inner));
                let to_name = CSharpTypeRenderer::render_name(&self.type_of(operand));
                return from_name == to_name
                    || CSharpCoercion::is_implicit_numeric(&from_name, &to_name);
            }
        }
        false
    }

    fn try_emit_null_comparison(&self, binary: &SemanticExpression) -> Option<TokenStream> {
        let (op, left, right) = binary_parts(binary)?;
        if !matches!(op, "==" | "!=") {
            return None;
        }
        let op_token = binary_kind_token(op)?;
        if Self::is_reference_storage(&self.type_of(left)) && Self::is_zero_constant(right) {
            let mut out = self.emit_operand(left, Some(op_token), false);
            out.token(op_token);
            out.token("null");
            return Some(out);
        }
        if Self::is_zero_constant(left) && Self::is_reference_storage(&self.type_of(right)) {
            let mut out = ts(&["null"]);
            out.token(op_token);
            extend_stream(&mut out, self.emit_operand(right, Some(op_token), true));
            return Some(out);
        }
        None
    }

    /// C# `IsNonInvertibleRelationType` (private static in C#; part-1 helper).
    #[allow(dead_code)]
    fn is_non_invertible_relation_type(ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::Float { .. } => true,
            TypeConstraint::ManagedValue { ty: key, .. } => CSharpTypeRenderer::is_nullable(key),
            TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                CSharpTypeRenderer::is_nullable(key)
            }
            _ => false,
        }
    }

    /// C# `Invert` (public static; operator token here).
    pub fn invert(
        condition: &SemanticExpression,
        type_of: Option<&dyn Fn(&SemanticExpression) -> TypeConstraint>,
    ) -> Option<SemanticExpression> {
        match &condition.kind {
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => {
                Some((**operand).clone())
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "<" | "<=" | ">" | ">=") => {
                let left_ty = type_of.map(|f| f(left)).unwrap_or_else(|| left.ty.clone());
                let right_ty = type_of
                    .map(|f| f(right))
                    .unwrap_or_else(|| right.ty.clone());
                if Self::is_non_invertible_relation_type(&left_ty)
                    || Self::is_non_invertible_relation_type(&right_ty)
                {
                    None
                } else {
                    Self::invert_binary_op(condition)
                }
            }
            SemanticExpressionKind::Binary { .. } => Self::invert_binary_op(condition),
            SemanticExpressionKind::Call { .. } => CSharpOperators::invert_equality(condition),
            _ => None,
        }
    }

    fn invert_binary_op(condition: &SemanticExpression) -> Option<SemanticExpression> {
        let (op, _, _) = binary_parts(condition)?;
        let flipped = match op {
            "==" => "!=",
            "!=" => "==",
            "<" => ">=",
            "<=" => ">",
            ">" => "<=",
            ">=" => "<",
            _ => return None,
        };
        Some(binary_with(condition, Some(flipped), None, None, None))
    }

    pub fn invert_here(&self, condition: &SemanticExpression) -> Option<SemanticExpression> {
        let flipped = Self::invert(condition, Some(&|e| self.type_of(e)))?;
        if let SemanticExpressionKind::Call { method, .. } = &condition.kind {
            if let (
                SemanticExpressionKind::Call {
                    method: Some(flipped_method),
                    ..
                },
                Some(owner),
            ) = (&flipped.kind, &self.declaring_type)
            {
                if self.owner_method.as_deref() == Some(flipped_method.name.as_ref())
                    && TypeKey::same_definition(&flipped_method.declaring_type, owner)
                {
                    let _ = method;
                    return None;
                }
            }
        }
        Some(flipped)
    }

    fn emittable_inversion(&self, operand: &SemanticExpression) -> Option<SemanticExpression> {
        let flipped = self.invert_here(operand)?;
        let aligned = if matches!(flipped.kind, SemanticExpressionKind::Binary { .. }) {
            self.align_enum_comparison(&flipped)
        } else {
            flipped
        };
        if let SemanticExpressionKind::Binary { .. } = &aligned.kind {
            let op = match binary_parts(&aligned) {
                Some((op, _, _)) => op.to_string(),
                None => return Some(aligned),
            };
            if !self.can_emit_binary_directly(&aligned)
                && self
                    .try_emit_value_integer_compare(&aligned, &binary_kind_token(&op)?)
                    .is_none()
            {
                return None;
            }
        }
        Some(aligned)
    }

    const CONVERSIONS: [&'static str; 8] = [
        "float_convert",
        "int_convert",
        "uint_convert",
        "cast",
        "sign_extend",
        "zero_extend",
        "truncate",
        "bit_cast",
    ];

    fn is_type_parameter(ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. }
            | TypeConstraint::ManagedValue { ty: key, .. } => {
                !key.name.is_empty() && CSharpCoercion::is_unbound_type_parameter(key)
            }
            _ => false,
        }
    }

    fn emit_unary(&self, unary: &SemanticExpression) -> TokenStream {
        let (op, operand) = unary_parts(unary).unwrap();
        let op = op.to_string();
        let operand = (**operand).clone();

        if op == "-" {
            if let SemanticExpressionKind::Constant { .. } = &operand.kind {
                if let TypeConstraint::Integer {
                    width,
                    is_character: false,
                    ..
                } = &unary.ty
                {
                    if matches!(*width, 32 | 64) {
                        if let Some(bits) = try_int64(&operand) {
                            let signed_bits = SemanticConstants::low_bits(bits, *width, true);
                            let floor = if *width == 32 {
                                i32::MIN as i64
                            } else {
                                i64::MIN
                            };
                            if signed_bits != floor {
                                let negated = make_constant(
                                    if *width == 32 {
                                        ConstValue::I32((-signed_bits) as i32)
                                    } else {
                                        ConstValue::I64(-signed_bits)
                                    },
                                    int_type(*width, Signedness::Signed, &unary.evidence),
                                    &unary.evidence,
                                );
                                return self.emit(&negated);
                            }
                        }
                    }
                }
            }
        }

        if op == "box" {
            return cast_to_name("object", parenthesize_if_needed(&(self.emit(&operand))));
        }

        if op == "as" {
            let mut out = self.emit_operand(&operand, Some("as"), false);
            out.token("as");
            extend_stream(&mut out, CSharpTypeRenderer::render(&unary.ty));
            return out;
        }

        if op == "!" {
            if let SemanticExpressionKind::Binary { operator: lop, .. } = &operand.kind {
                if matches!(lop.as_ref(), "&&" | "||") {
                    let (_, left, right) = binary_parts(&operand).unwrap();
                    if let (Some(inv_left), Some(inv_right)) = (
                        self.emittable_inversion(left),
                        self.emittable_inversion(right),
                    ) {
                        let flipped = if lop.as_ref() == "&&" { "||" } else { "&&" };
                        let de_morganed = binary_with(
                            &operand,
                            Some(flipped),
                            Some(inv_left),
                            Some(inv_right),
                            None,
                        );
                        return self.emit(&de_morganed);
                    }
                }
            }
        }

        if op == "!" {
            if let Some(aligned) = self.emittable_inversion(&operand) {
                return self.emit(&aligned);
            }
        }

        if Self::CONVERSIONS.contains(&op.as_str()) {
            if let Some(converted) = self.try_emit_conversion(unary) {
                return converted;
            }
        }

        if op == "!" && !self.is_boolean_valued(&operand) {
            let operand_ty = self.type_of(&operand);
            if matches!(
                operand_ty,
                TypeConstraint::Integer { width, .. } if width > 1
            ) || matches!(operand_ty, TypeConstraint::Enum { .. })
            {
                let mut inner = self.emit_operand(&operand, None, false);
                inner.token("==");
                inner.token("0");
                return paren(inner);
            }
            if matches!(operand_ty, TypeConstraint::ManagedReference { .. }) {
                let mut inner = self.emit_operand(&operand, None, false);
                inner.token("==");
                inner.token("null");
                return paren(inner);
            }
        }

        if op == "~" {
            if let Some(complemented) = self.try_emit_bitwise_not(unary) {
                return complemented;
            }
        }

        let directly =
            self.can_emit_unary_directly(unary) || (op == "!" && self.is_boolean_valued(&operand));
        match unary_kind_token(&op) {
            Some(kind) if directly => {
                if op == "!" || self.naturally_typed(unary) {
                    prefix_tokens(kind, self.emit_operand(&operand, Some("unary"), false))
                } else {
                    cast_to(
                        &unary.ty,
                        paren(prefix_tokens(
                            kind,
                            self.emit_operand(&operand, Some("unary"), false),
                        )),
                    )
                }
            }
            _ => Self::emit_generic_intrinsic(
                &unary.ty,
                "Unary",
                vec![string_literal_stream(&op), self.emit_residue_argument(&operand)],
            ),
        }
    }

    fn try_emit_bitwise_not(&self, unary: &SemanticExpression) -> Option<TokenStream> {
        let (_, operand) = unary_parts(unary)?;
        let operand_ty = self.type_of(operand);
        if matches!(operand_ty, TypeConstraint::Enum { .. })
            || matches!(&operand_ty, TypeConstraint::ManagedValue { ty: key, .. } if self.enums_ref().map(|e| e.is_enum(key)).unwrap_or(false))
        {
            let inverted = prefix_tokens("~", self.emit_operand(operand, Some("~"), false));
            return if CSharpTypeRenderer::render_name(&unary.ty)
                == CSharpTypeRenderer::render_name(&operand_ty)
            {
                Some(inverted)
            } else {
                Some(cast_to(&unary.ty, parenthesize_if_needed(&(inverted))))
            };
        }
        if Self::is_boolean(&operand_ty) && Self::is_boolean(&unary.ty) {
            return Some(prefix_tokens(
                "!",
                self.emit_operand(operand, Some("!"), false),
            ));
        }
        if Self::is_boolean(&operand_ty) {
            if let TypeConstraint::Integer { width, .. } = &unary.ty {
                if *width > 1 {
                    let mut cond = self.emit_operand(operand, None, false);
                    cond.token("?");
                    cond.token("1");
                    cond.token(":");
                    cond.token("0");
                    let inverted = prefix_tokens("~", paren(cond));
                    return Some(if CSharpTypeRenderer::render_name(&unary.ty) == "int" {
                        inverted
                    } else {
                        cast_to(&unary.ty, parenthesize_if_needed(&(inverted)))
                    });
                }
            }
        }
        None
    }

    fn naturally_typed(&self, unary: &SemanticExpression) -> bool {
        let (op, operand) = unary_parts(unary).unwrap();
        let operand_ty = self.type_of(operand);
        let natural = match op {
            "-" => {
                if matches!(operand_ty, TypeConstraint::Float { .. })
                    || matches!(
                        operand_ty,
                        TypeConstraint::Integer {
                            width: 32 | 64,
                            signedness,
                            is_character: false,
                            ..
                        } if signedness != Signedness::Unsigned
                    )
                {
                    Some(operand_ty.clone())
                } else {
                    None
                }
            }
            "~" => {
                if matches!(
                    operand_ty,
                    TypeConstraint::Integer {
                        width: 32 | 64,
                        is_character: false,
                        ..
                    }
                ) {
                    Some(operand_ty.clone())
                } else {
                    None
                }
            }
            _ => None,
        };
        match natural {
            Some(natural_ty) => {
                CSharpTypeRenderer::render_name(&natural_ty)
                    == CSharpTypeRenderer::render_name(&unary.ty)
            }
            None => false,
        }
    }

    pub fn try_emit_conversion(&self, unary: &SemanticExpression) -> Option<TokenStream> {
        let (op, operand_ref) = unary_parts(unary)?;
        let op = op.to_string();
        let target = unary.ty.clone();
        let operand = (**operand_ref).clone();

        if op == "bit_cast" {
            return self.try_emit_bit_cast(unary);
        }

        // 外层标量强转包着未定型 bit_cast：直接把外层目标标量类型推入 bit_cast。
        if matches!(
            op.as_str(),
            "cast" | "float_convert" | "int_convert" | "uint_convert"
        ) {
            if let Some(bit_cast_emitted) =
                self.try_emit_bit_cast_for_target(&operand, &target)
            {
                return Some(bit_cast_emitted);
            }
        }

        if op == "truncate" {
            if let TypeConstraint::Float { width, .. } = &target {
                if matches!(*width, 32 | 64) {
                    if let TypeConstraint::Integer {
                        width: source_width,
                        ..
                    } = self.type_of(&operand)
                    {
                        if source_width >= *width {
                            let (method, bits_name) = if *width == 64 {
                                ("Int64BitsToDouble", "long")
                            } else {
                                ("Int32BitsToSingle", "int")
                            };
                            let arg = cast_to_name(bits_name, parenthesize_if_needed(&(self.emit(&operand))));
                            return Some(call_tokens(
                                join_parts(vec![ts(&["BitConverter"]), ts(&["."]), ts(&[method])]),
                                vec![arg],
                            ));
                        }
                    }
                }
            }
        }

        // `(int)(long)x`: drop the middle conversion when neither narrows.
        if matches!(
            op.as_str(),
            "truncate" | "sign_extend" | "zero_extend" | "int_convert" | "uint_convert" | "cast"
        ) {
            if let Some((between_op, between_inner)) = unary_parts(&operand) {
                if matches!(
                    between_op,
                    "truncate"
                        | "sign_extend"
                        | "zero_extend"
                        | "int_convert"
                        | "uint_convert"
                        | "cast"
                ) {
                    if let (
                        TypeConstraint::Integer {
                            width: target_width,
                            ..
                        },
                        TypeConstraint::Integer {
                            width: between_width,
                            ..
                        },
                        Some(TypeConstraint::Integer {
                            width: inner_width, ..
                        }),
                    ) = (
                        &target,
                        self.type_of(&operand),
                        match self.type_of(between_inner) {
                            t @ TypeConstraint::Integer { .. } => Some(t),
                            _ => None,
                        },
                    ) {
                        if *target_width > 1
                            && between_width >= *target_width
                            && inner_width >= *target_width
                        {
                            let collapsed = make_unary(
                                &op,
                                (**between_inner).clone(),
                                target.clone(),
                                &unary.evidence,
                            );
                            return Some(self.emit(&collapsed));
                        }
                    }
                }
            }
        }

        if op == "truncate" {
            if let Some(narrowed) = self.narrow_modular(&operand, &target) {
                return Some(self.emit(&narrowed));
            }
        }

        if matches!(
            op.as_str(),
            "truncate" | "int_convert" | "uint_convert" | "cast"
        ) {
            if let Some(shortened) = self.try_narrowed_binary(&operand, &target) {
                return Some(shortened);
            }
        }

        if matches!(
            op.as_str(),
            "cast" | "truncate" | "sign_extend" | "zero_extend"
        ) && Self::is_boolean(&target)
            && Self::is_boolean(&self.type_of(&operand))
        {
            return Some(self.emit(&operand));
        }

        // 整数截断到 1 字节布尔：发射 `(byte)expr != 0`（已是 8 位整型则直接 `expr != 0`）。
        if op == "truncate"
            && Self::is_boolean(&target)
            && matches!(
                self.type_of(&operand),
                TypeConstraint::Integer { width, .. } if width > 1
            )
        {
            let trunc_width = match self.type_of(&operand) {
                TypeConstraint::Integer { width, .. } => width,
                _ => 0,
            };
            let raw_operand = self.emit(&operand);
            let low_byte = if trunc_width == 8 {
                raw_operand
            } else {
                cast_to_name("byte", paren(raw_operand))
            };
            return Some(binary_tokens("!=", low_byte, ts(&["0"])));
        }

        if matches!(
            op.as_str(),
            "cast" | "truncate" | "sign_extend" | "zero_extend"
        ) && matches!(
            target,
            TypeConstraint::ManagedReference { .. }
                | TypeConstraint::ManagedValue { .. }
                | TypeConstraint::Integer { .. }
                | TypeConstraint::Float { .. }
        ) && matches!(
            self.type_of(&operand),
            TypeConstraint::ManagedReference { .. }
                | TypeConstraint::ManagedValue { .. }
                | TypeConstraint::Integer { .. }
                | TypeConstraint::Float { .. }
        ) {
            let same_name = CSharpTypeRenderer::render_name(&target);
            if (op == "cast" || same_name != "object")
                && same_name == CSharpTypeRenderer::render_name(&self.type_of(&operand))
            {
                return Some(self.emit(&operand));
            }
        }

        if op == "cast"
            && (Self::is_type_parameter(&self.type_of(&operand))
                || Self::closes_generic_reference(&self.type_of(&operand), &target))
            && !Self::is_type_parameter(&target)
        {
            let concrete = CSharpTypeRenderer::render_name(&target);
            if concrete != "object"
                && concrete != CSharpTypeRenderer::render_name(&self.type_of(&operand))
            {
                let inner_cast = cast_to_name("object", parenthesize_if_needed(&(self.emit(&operand))));
                return Some(cast_to(&target, parenthesize_if_needed(&(inner_cast))));
            }
        }

        if op == "cast"
            && Self::is_type_parameter(&target)
            && matches!(
                self.type_of(&operand),
                TypeConstraint::ManagedReference { .. }
                    | TypeConstraint::ManagedValue { .. }
                    | TypeConstraint::Integer { .. }
                    | TypeConstraint::Float { .. }
                    | TypeConstraint::Enum { .. }
            )
        {
            let target_param_name = CSharpTypeRenderer::render_name(&target);
            if target_param_name != "object" {
                let source_name = CSharpTypeRenderer::render_name(&self.type_of(&operand));
                let mut operand_stream = self.emit(&operand);
                if source_name != "object" {
                    operand_stream =
                        cast_to_name("object", parenthesize_if_needed(&(operand_stream)));
                }
                return Some(cast_to(&target, parenthesize_if_needed(&(operand_stream))));
            }
        }

        if op == "cast"
            && matches!(
                self.type_of(&operand),
                TypeConstraint::ManagedReference { .. }
            )
        {
            let unboxed = CSharpTypeRenderer::render_name(&target);
            if unboxed != "object" {
                let source_ref = self.type_of(&operand);
                let source_name = CSharpTypeRenderer::render_name(&source_ref);
                let operand_stream = self.emit(&operand);
                if source_name == "object" {
                    return Some(cast_to(
                        &target,
                        parenthesize_if_needed(&(operand_stream)),
                    ));
                }
                return Some(CSharpCoercion::apply(operand_stream, &source_ref, &target));
            }
        }

        if !CSharpCoercion::is_numeric_name(&CSharpTypeRenderer::render_name(&target)) {
            let operand_type = self.type_of(&operand);
            if op == "cast" && CSharpTypeRenderer::render_name(&target) != "object" {
                if matches!(operand_type, TypeConstraint::ManagedValue { .. })
                    && matches!(target, TypeConstraint::ManagedValue { .. })
                    && CSharpTypeRenderer::render_name(&operand_type)
                        != CSharpTypeRenderer::render_name(&target)
                    && !self.is_enum_like(&operand_type)
                    && !self.is_enum_like(&target)
                    && !Self::is_vector3_to_vector2(&operand_type, &target)
                    && !self.has_explicit_or_implicit_user_conversion(&operand_type, &target)
                {
                    return None;
                }
                return Some(CSharpCoercion::apply(
                    self.emit(&operand),
                    &operand_type,
                    &target,
                ));
            }

            if let SemanticExpressionKind::Constant { .. } = &operand.kind {
                if matches!(
                    operand.ty,
                    TypeConstraint::Integer { width, .. } if width <= 32
                ) && CSharpTypeRenderer::render_name(&target) == "object"
                {
                    let int_literal = with_const_type(
                        &operand,
                        int_type(32, Signedness::Signed, &operand.evidence),
                    );
                    let int_stream = self.emit(&int_literal);
                    if try_int64(&operand) == Some(0) {
                        return Some(cast_to_name("object", int_stream));
                    }
                    return Some(int_stream);
                }
            }

            if matches!(op.as_str(), "int_convert" | "uint_convert") {
                let wide_target = matches!(target, TypeConstraint::Integer { width: 64, .. });
                let target_int = TypeConstraint::Integer {
                    width: if wide_target { 64 } else { 32 },
                    signedness: if op == "uint_convert" {
                        Signedness::Unsigned
                    } else {
                        Signedness::Signed
                    },
                    evidence: unary.evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                };
                if Self::is_numeric(&operand_type)
                    || Self::is_boolean(&operand_type)
                    || self.is_enum_like(&operand_type)
                    || CSharpTypeRenderer::is_pointer(&operand_type)
                    || Self::is_object_declared(&operand_type)
                {
                    return Some(cast_to(
                        &target_int,
                        parenthesize_if_needed(&(self.emit(&operand))),
                    ));
                }
                return Some(CSharpCoercion::apply(
                    self.emit(&operand),
                    &operand_type,
                    &target_int,
                ));
            }

            if op == "float_convert" {
                if matches!(operand_type, TypeConstraint::Float { .. }) {
                    return Some(self.emit(&operand));
                }
                if let TypeConstraint::Integer { width, .. } = &operand_type {
                    let float_kind = if *width >= 64 { "double" } else { "float" };
                    return Some(cast_to_name(
                        float_kind,
                        parenthesize_if_needed(&(self.emit(&operand))),
                    ));
                }
                if self.is_enum_like(&operand_type) || Self::is_object_declared(&operand_type) {
                    return Some(cast_to_name(
                        "float",
                        parenthesize_if_needed(&(self.emit(&operand))),
                    ));
                }
                return Some(CSharpCoercion::apply(
                    self.emit(&operand),
                    &operand_type,
                    &TypeConstraint::Float {
                        width: 32,
                        evidence: unary.evidence.clone(),
                    },
                ));
            }

            if op == "cast" && CSharpTypeRenderer::render_name(&target) == "object" {
                return Some(cast_to_name("object", parenthesize_if_needed(&(self.emit(&operand)))));
            }

            return None;
        }

        if matches!(op.as_str(), "float_convert" | "cast") {
            let operand_ty = self.type_of(&operand);
            let enum_source = matches!(operand_ty, TypeConstraint::Enum { .. })
                || matches!(&operand_ty, TypeConstraint::ManagedValue { ty: key, .. } if self.enums_ref().map(|e| e.is_enum(key)).unwrap_or(false))
                || matches!(&operand_ty, TypeConstraint::ManagedReference { ty: Some(key), .. } if self.enums_ref().map(|e| e.is_enum(key)).unwrap_or(false));
            if enum_source {
                return Some(cast_to(&target, parenthesize_if_needed(&(self.emit(&operand)))));
            }
        }

        if op == "float_convert" {
            if let Some((_, arithmetic_left, _)) = binary_parts(&operand) {
                if matches!(
                    operand.ty,
                    TypeConstraint::Conflict { .. } | TypeConstraint::Unknown { .. }
                ) {
                    let arithmetic_ty = self.type_of(arithmetic_left);
                    if matches!(arithmetic_ty, TypeConstraint::Integer { .. }) {
                        let retyped = with_type(&operand, arithmetic_ty);
                        return Some(cast_to(&target, parenthesize_if_needed(&(self.emit(&retyped)))));
                    }
                }
            }
        }

        if !Self::is_numeric(&self.type_of(&operand)) && !Self::is_boolean(&self.type_of(&operand))
        {
            let src_numeric_operand = self.type_of(&operand);
            if matches!(
                op.as_str(),
                "truncate" | "sign_extend" | "zero_extend"
            ) || (matches!(op.as_str(), "int_convert" | "uint_convert")
                && (self.is_enum_like(&src_numeric_operand)
                    || CSharpTypeRenderer::is_pointer(&src_numeric_operand)
                    || Self::is_object_declared(&src_numeric_operand)
                    || self.has_explicit_or_implicit_user_conversion(
                        &src_numeric_operand,
                        &target,
                    )))
                || (op == "cast"
                    && (CSharpTypeRenderer::is_pointer(&src_numeric_operand)
                        || Self::is_object_declared(&src_numeric_operand)
                        || self.has_explicit_or_implicit_user_conversion(
                            &src_numeric_operand,
                            &target,
                        )))
            {
                return Some(cast_to(&target, parenthesize_if_needed(&(self.emit(&operand)))));
            }
            return Some(CSharpCoercion::apply(
                self.emit(&operand),
                &src_numeric_operand,
                &target,
            ));
        }

        if let SemanticExpressionKind::Constant { .. } = &operand.kind {
            if CSharpTypeRenderer::render_name(&target) == "float" {
                if let Some(value) = const_value_of(&operand) {
                    if !matches!(
                        value,
                        ConstValue::F32(_) | ConstValue::F64(_) | ConstValue::Null
                    ) {
                        if let Some(bits) = try_integer_bits_for_emit(value) {
                            if let Some(nice) = try_nice_float(bits) {
                                let float_ty = if matches!(target, TypeConstraint::Float { .. }) {
                                    target.clone()
                                } else {
                                    TypeConstraint::Float {
                                        width: 32,
                                        evidence: operand.evidence.clone(),
                                    }
                                };
                                let lit = make_constant(
                                    ConstValue::F32(nice),
                                    float_ty,
                                    &operand.evidence,
                                );
                                return Some(self.emit(&lit));
                            }
                        }
                    }
                }
            }

            if let Some(typed) = CSharpLiteralTyping::retpe(&operand, &target, self.enums_ref()) {
                return Some(self.emit(&typed));
            }

            if op == "cast" {
                if let Some(low) = self.low_bits_literal_expr(&operand, &target) {
                    return Some(self.emit(&low));
                }
            }

            if matches!(
                op.as_str(),
                "truncate"
                    | "sign_extend"
                    | "zero_extend"
                    | "int_convert"
                    | "uint_convert"
            ) {
                if let TypeConstraint::Integer {
                    width, signedness, ..
                } = &target
                {
                    if let Some(raw) = try_int64(&operand) {
                        let signed = match op.as_str() {
                            "zero_extend" | "uint_convert" => false,
                            "sign_extend" | "int_convert" => true,
                            _ => *signedness != Signedness::Unsigned,
                        };
                        let low = SemanticConstants::low_bits(raw, *width, signed);
                        let lit = make_constant(
                            match width {
                                8 if signed => ConstValue::I8(low as i8),
                                8 => ConstValue::U8(low as u8),
                                16 if signed => ConstValue::I16(low as i16),
                                16 => ConstValue::U16(low as u16),
                                64 if signed => ConstValue::I64(low),
                                64 => ConstValue::U64(low as u64),
                                _ if signed => ConstValue::I32(low as i32),
                                _ => ConstValue::U32(low as u32),
                            },
                            target.clone(),
                            &operand.evidence,
                        );
                        return Some(self.emit(&lit));
                    }
                }
            }

            return None;
        }

        if op == "truncate" {
            if let Some(narrowed) = self.narrow_modular(&operand, &target) {
                return Some(self.emit(&narrowed));
            }
        }

        let from_name = CSharpTypeRenderer::render_name(&self.type_of(&operand));
        let to_name = CSharpTypeRenderer::render_name(&target);
        let promoted = self
            .promoted_conversion
            .lock()
            .unwrap()
            .as_ref()
            .map(|p| StructuralEquality::equal_expression(p, unary))
            .unwrap_or(false);
        if from_name == to_name
            || (CSharpCoercion::is_implicit_numeric(&from_name, &to_name)
                && (Self::is_floating_name(&from_name) == Self::is_floating_name(&to_name)
                    || promoted))
        {
            let extended = self.extension_operand(unary);
            return Some(self.emit(&extended));
        }

        if CSharpCoercion::is_implicit_numeric(&from_name, &to_name) {
            Some(cast_to(&target, parenthesize_if_needed(&(self.emit(&operand)))))
        } else {
            Some(CSharpCoercion::apply(
                self.emit(&operand),
                &self.type_of(&operand),
                &target,
            ))
        }
    }

    pub(crate) fn closes_generic_reference(
        source: &TypeConstraint,
        target: &TypeConstraint,
    ) -> bool {
        let (
            TypeConstraint::ManagedReference {
                ty: Some(open), ..
            },
            TypeConstraint::ManagedReference {
                ty: Some(closed),
                ..
            },
        ) = (source, target)
        else {
            return false;
        };
        if !open.is_constructed() || !closed.is_constructed() {
            return false;
        }
        fn mentions_type_parameter(key: &TypeKey) -> bool {
            CSharpCoercion::is_unbound_type_parameter(key)
                || SharedGenericUseFolding::is_type_parameter(key)
                || key
                    .generic_arguments
                    .iter()
                    .any(mentions_type_parameter)
        }
        if !mentions_type_parameter(open) || mentions_type_parameter(closed) {
            return false;
        }
        fn matches_template(
            template: &TypeKey,
            concrete: &TypeKey,
            substitutions: &mut HashMap<TypeKey, TypeKey>,
        ) -> bool {
            if CSharpCoercion::is_unbound_type_parameter(template) {
                return match substitutions.get(template) {
                    Some(existing) => existing == concrete,
                    None => {
                        substitutions.insert(template.clone(), concrete.clone());
                        true
                    }
                };
            }
            if !TypeKey::same_assembly_or_core_lib(
                template.assembly.as_ref(),
                concrete.assembly.as_ref(),
            ) || !TypeKey::same_definition(template, concrete)
                || template.generic_arguments.len() != concrete.generic_arguments.len()
            {
                return false;
            }
            template
                .generic_arguments
                .iter()
                .zip(concrete.generic_arguments.iter())
                .all(|(t, c)| matches_template(t, c, substitutions))
        }
        let mut substitutions: HashMap<TypeKey, TypeKey> = HashMap::new();
        matches_template(open, closed, &mut substitutions) && !substitutions.is_empty()
    }

    fn is_floating_name(name: &str) -> bool {
        matches!(name, "float" | "double" | "decimal")
    }

    pub fn extension_operand(&self, unary: &SemanticExpression) -> SemanticExpression {
        let Some((operator, operand)) = unary_parts(unary) else {
            return unary.clone();
        };
        if !matches!(operator, "sign_extend" | "zero_extend") {
            return (**operand).clone();
        }
        let TypeConstraint::Integer { width, .. } = self.type_of(operand) else {
            return (**operand).clone();
        };
        if !matches!(width, 8 | 16 | 32) || self.is_enum_like(&self.type_of(operand)) {
            return (**operand).clone();
        }
        let signed = operator == "sign_extend";
        let written = CSharpTypeRenderer::render_name(&self.type_of(operand));
        let matches_extension = if signed {
            matches!(written.as_str(), "sbyte" | "short" | "int")
        } else {
            matches!(written.as_str(), "byte" | "ushort" | "uint" | "char")
        };
        if matches_extension {
            return (**operand).clone();
        }
        make_unary(
            "cast",
            (**operand).clone(),
            int_type(
                width,
                if signed {
                    Signedness::Signed
                } else {
                    Signedness::Unsigned
                },
                &unary.evidence,
            ),
            &unary.evidence,
        )
    }

    fn unsigned_word(&self, operand: &SemanticExpression) -> Option<SemanticExpression> {
        if let SemanticExpressionKind::Constant { .. } = &operand.kind {
            let value = const_value_of(operand)?;
            return if is_plain_int_const_value(value) {
                match try_int64(operand) {
                    Some(v) if (0..=u32::MAX as i64).contains(&v) => Some(operand.clone()),
                    _ => None,
                }
            } else {
                None
            };
        }
        if let Some((op, inner)) = unary_parts(operand) {
            if op == "zero_extend"
                && matches!(
                    self.type_of(inner),
                    TypeConstraint::Integer {
                        width: 32,
                        is_character: false,
                        ..
                    }
                )
                && !self.is_enum_like(&self.type_of(inner))
            {
                let extension = operand.clone();
                return Some(self.extension_operand(&extension));
            }
        }
        if let Some(masked) = self.low_word_zero_extension(operand) {
            return Some(self.extension_operand(&masked));
        }
        let is_extension = matches!(
            unary_parts(operand),
            Some((op, _)) if matches!(op, "sign_extend" | "zero_extend")
        );
        if !is_extension
            && matches!(
                self.type_of(operand),
                TypeConstraint::Integer {
                    width: 32,
                    signedness: Signedness::Unsigned,
                    is_character: false,
                    ..
                }
            )
            && !self.is_enum_like(&self.type_of(operand))
        {
            Some(operand.clone())
        } else {
            None
        }
    }

    fn widened_word(&self, operand: &SemanticExpression) -> Option<SemanticExpression> {
        if let Some((op, inner)) = unary_parts(operand) {
            if matches!(op, "sign_extend" | "zero_extend")
                && matches!(
                    self.type_of(inner),
                    TypeConstraint::Integer {
                        width: 8 | 16 | 32,
                        ..
                    }
                )
                && !self.is_enum_like(&self.type_of(inner))
            {
                return Some(self.extension_operand(operand));
            }
            if op == "cast"
                && matches!(
                    operand.ty,
                    TypeConstraint::Integer { width: 64, .. }
                )
                && matches!(
                    self.type_of(inner),
                    TypeConstraint::Integer {
                        width: 8 | 16 | 32,
                        ..
                    }
                )
                && !self.is_enum_like(&self.type_of(inner))
            {
                return Some((**inner).clone());
            }
        }
        self.low_word_zero_extension(operand)
            .map(|extended| self.extension_operand(&extended))
    }

    fn low_word_zero_extension(&self, operand: &SemanticExpression) -> Option<SemanticExpression> {
        let (op, left, right) = binary_parts(operand)?;
        if op != "&" {
            return None;
        }
        let TypeConstraint::Integer {
            width: 64,
            is_character: false,
            ..
        } = &operand.ty
        else {
            return None;
        };
        let wide = operand.ty.clone();
        let (mask, value) = if matches!(right.kind, SemanticExpressionKind::Constant { .. }) {
            (right.as_ref(), left.as_ref())
        } else {
            (left.as_ref(), right.as_ref())
        };
        if !matches!(mask.kind, SemanticExpressionKind::Constant { .. })
            || matches!(value.kind, SemanticExpressionKind::Constant { .. })
            || !is_plain_int_const_value(const_value_of(mask)?)
            || try_int64(mask) != Some(0xFFFF_FFFF)
        {
            return None;
        }
        let word = if let Some((uop, extended)) = unary_parts(value) {
            if matches!(uop, "sign_extend" | "zero_extend")
                && matches!(
                    self.type_of(extended),
                    TypeConstraint::Integer { width: 32, .. }
                )
            {
                (**extended).clone()
            } else {
                value.clone()
            }
        } else {
            value.clone()
        };
        let TypeConstraint::Integer {
            is_character: false,
            width: word_width,
            ..
        } = self.type_of(&word)
        else {
            return None;
        };
        if self.is_enum_like(&self.type_of(&word)) {
            return None;
        }
        match word_width {
            32 => Some(make_unary("zero_extend", word, wide, &operand.evidence)),
            64 => Some(make_unary(
                "zero_extend",
                make_unary(
                    "truncate",
                    word,
                    int_type(32, Signedness::Unsigned, &operand.evidence),
                    &operand.evidence,
                ),
                wide,
                &operand.evidence,
            )),
            _ => None,
        }
    }

    pub fn narrow_modular(
        &self,
        value: &SemanticExpression,
        target: &TypeConstraint,
    ) -> Option<SemanticExpression> {
        if let TypeConstraint::Integer { width, .. } = target {
            if matches!(*width, 8 | 16) {
                let in_int = int_type(32, Signedness::Signed, &value.evidence);
                if let Some(narrowed) = self.narrow_modular(value, &in_int) {
                    if self.narrows_wholly(&narrowed) {
                        return Some(make_unary(
                            "cast",
                            narrowed,
                            target.clone(),
                            &value.evidence,
                        ));
                    }
                }
            }
        }

        if let TypeConstraint::Integer { width: 32, .. } = target {
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &value.kind
            {
                if SemanticSubstitution::is_select(name.as_ref())
                    && arguments.len() == 3
                    && matches!(value.ty, TypeConstraint::Integer { width: 64, .. })
                {
                    let left_narrowed = self.narrow_operand(&arguments[1], target);
                    let right_narrowed = self.narrow_operand(&arguments[2], target);
                    if CSharpTypeRenderer::render_name(&self.type_of(&left_narrowed))
                        == CSharpTypeRenderer::render_name(target)
                        && CSharpTypeRenderer::render_name(&self.type_of(&right_narrowed))
                            == CSharpTypeRenderer::render_name(target)
                    {
                        let mut cloned = value.clone();
                        if let SemanticExpressionKind::RuntimeIntrinsic {
                            arguments: args, ..
                        } = &mut cloned.kind
                        {
                            *args = Arc::from(vec![
                                arguments[0].clone(),
                                left_narrowed,
                                right_narrowed,
                            ]);
                        }
                        cloned.ty = target.clone();
                        return Some(cloned);
                    }
                    return None;
                }
            }
        }

        let TypeConstraint::Integer { width: 32, .. } = target else {
            return None;
        };
        let Some((op, _, _)) = binary_parts(value) else {
            return None;
        };
        if !matches!(op, "+" | "-" | "*" | "&" | "|" | "^") {
            return None;
        }
        if CSharpTypeRenderer::render_name(&value.ty) == CSharpTypeRenderer::render_name(target) {
            return None;
        }
        if op == "&" {
            let (_, left, right) = binary_parts(value).unwrap();
            if Self::is_low32_mask(right) || Self::is_low32_mask(left) {
                let kept_source = if Self::is_low32_mask(right) {
                    left.as_ref()
                } else {
                    right.as_ref()
                };
                let kept = self.narrow_operand(kept_source, target);
                return Some(
                    if CSharpTypeRenderer::render_name(&kept.ty)
                        == CSharpTypeRenderer::render_name(target)
                    {
                        kept
                    } else {
                        make_unary("truncate", kept, target.clone(), &value.evidence)
                    },
                );
            }
        }
        let (_, left, right) = binary_parts(value).unwrap();
        Some(binary_with(
            value,
            None,
            Some(self.narrow_operand(left, target)),
            Some(self.narrow_operand(right, target)),
            Some(target.clone()),
        ))
    }

    fn narrow_operand(
        &self,
        operand: &SemanticExpression,
        target: &TypeConstraint,
    ) -> SemanticExpression {
        if matches!(operand.kind, SemanticExpressionKind::Constant { .. })
            && is_plain_int_const_value(
                &const_value_of(operand).clone().unwrap_or(&ConstValue::Null),
            )
        {
            if let Some(bits) = try_int64(operand) {
                let unsigned = matches!(
                    target,
                    TypeConstraint::Integer {
                        signedness: Signedness::Unsigned,
                        ..
                    }
                );
                let new_value = if unsigned {
                    ConstValue::U32(bits as u32)
                } else {
                    ConstValue::I32(bits as i32)
                };
                return make_constant(new_value, target.clone(), &operand.evidence);
            }
        }
        if let Some((op, inner)) = unary_parts(operand) {
            if matches!(op, "sign_extend" | "zero_extend")
                && matches!(
                    self.type_of(inner),
                    TypeConstraint::Integer {
                        width: 32,
                        is_character: false,
                        ..
                    }
                )
            {
                return (**inner).clone();
            }
        }
        self.narrow_modular(operand, target)
            .unwrap_or_else(|| operand.clone())
    }

    fn narrows_wholly(&self, expression: &SemanticExpression) -> bool {
        if let Some((op, left, right)) = binary_parts(expression) {
            if matches!(op, "+" | "-" | "*" | "&" | "|" | "^") {
                return self.narrows_wholly(left) && self.narrows_wholly(right);
            }
        }
        match self.type_of(expression) {
            TypeConstraint::Integer { width, .. } => (2..=32).contains(&width),
            TypeConstraint::Enum { underlying, .. } => {
                matches!(underlying.as_ref(), TypeConstraint::Integer { width, .. } if *width <= 32)
            }
            _ => false,
        }
    }

    fn is_low32_mask(operand: &SemanticExpression) -> bool {
        matches!(operand.kind, SemanticExpressionKind::Constant { .. })
            && is_plain_int_const_value(const_value_of(operand).unwrap_or(&ConstValue::Null))
            && try_int64(operand)
                .map(|bits| (bits as u32) == u32::MAX)
                .unwrap_or(false)
    }

    fn result_needs_no_cast(&self, binary: &SemanticExpression) -> bool {
        if Self::vector_operand_type(binary, &|e| self.type_of(e), &|t| self.is_enum_like(t))
            .is_some()
        {
            return true;
        }
        let result = CSharpTypeRenderer::render_name(&binary.ty);
        let (op, left, right) = binary_parts(binary).unwrap();

        if matches!(op, "&" | "|" | "^")
            && result == "bool"
            && CSharpTypeRenderer::render_name(&self.type_of(left)) == "bool"
        {
            return true;
        }

        if matches!(op, "&" | "|" | "^")
            && self.is_enum_like(&self.type_of(left))
            && CSharpTypeRenderer::render_name(&self.type_of(left)) == result
            && CSharpTypeRenderer::render_name(&self.type_of(right)) == result
        {
            return true;
        }

        if result == "int"
            && matches!(
                CSharpTypeRenderer::render_name(&self.type_of(left)).as_str(),
                "byte" | "sbyte" | "short" | "ushort" | "char" | "int"
            )
            && (matches!(op, "<<" | ">>")
                || matches!(
                    CSharpTypeRenderer::render_name(&self.type_of(right)).as_str(),
                    "byte" | "sbyte" | "short" | "ushort" | "char" | "int"
                ))
        {
            return true;
        }

        const SELF_PROMOTING: [&str; 7] =
            ["int", "uint", "long", "ulong", "nint", "float", "double"];
        if !SELF_PROMOTING.contains(&result.as_str()) {
            return false;
        }
        let left_name = CSharpTypeRenderer::render_name(&self.type_of(left));
        let right_name = CSharpTypeRenderer::render_name(&self.type_of(right));
        if matches!(op, "<<" | ">>") {
            return left_name == result;
        }
        if left_name != result {
            return false;
        }
        right_name == result
            || matches!(
                (result.as_str(), right_name.as_str()),
                ("long", "int") | ("ulong", "uint") | ("double", "float")
            )
    }

    pub fn try_narrowed_binary(
        &self,
        value: &SemanticExpression,
        target: &TypeConstraint,
    ) -> Option<TokenStream> {
        let TypeConstraint::Integer {
            width: narrow_width,
            ..
        } = target
        else {
            return None;
        };
        if !matches!(*narrow_width, 8 | 16 | 32) {
            return None;
        }
        let Some((op, left, right)) = binary_parts(value) else {
            return None;
        };
        if !matches!(value.ty, TypeConstraint::Integer { width: 64, .. }) {
            return None;
        }
        let (
            TypeConstraint::Integer {
                width: left_width, ..
            },
            TypeConstraint::Integer {
                width: right_width, ..
            },
        ) = (self.type_of(left), self.type_of(right))
        else {
            return None;
        };
        if left_width <= *narrow_width
            && right_width <= *narrow_width
            && matches!(op, "+" | "-" | "*" | "&" | "|" | "^")
        {
            let retyped = binary_with(value, None, None, None, Some(target.clone()));
            return Some(self.emit(&retyped));
        }
        let emitted = self.emit(value);
        // `(long)(<binary>)` / `(ulong)(<binary>)` -> `(target)(<binary>)`
        if let Some((cast_prefix, inner)) = split_cast_binary(&emitted) {
            let cast_type: String = cast_prefix
                .iter()
                .map(|t| t.text.clone())
                .collect::<Vec<_>>()
                .join("");
            // cast_prefix includes "(" + type + ")" tokens concatenated
            let type_name = cast_type.trim_matches(|c| c == '(' || c == ')');
            if matches!(type_name, "long" | "ulong") {
                let mut out = CSharpTypeRenderer::render(target);
                extend_stream(&mut out, inner);
                return Some(out);
            }
        }
        None
    }

    fn try_emit_bit_cast(&self, unary: &SemanticExpression) -> Option<TokenStream> {
        let (_, operand) = unary_parts(unary)?;
        let target = match &unary.ty {
            TypeConstraint::ManagedValue { ty, .. } => {
                Self::value_of(ty, unary.ty.evidence())
            }
            _ => unary.ty.clone(),
        };
        let raw_source = self.type_of(operand);
        let source = match &raw_source {
            TypeConstraint::ManagedValue { ty, .. } => {
                Self::value_of(ty, raw_source.evidence())
            }
            _ => raw_source.clone(),
        };
        let target_name = CSharpTypeRenderer::render_name(&target);
        let source_name = CSharpTypeRenderer::render_name(&source);
        if target_name != "object" && target_name == source_name {
            return Some(self.emit(operand));
        }

        let bit_converter_call = |method: &str, arg: TokenStream| -> TokenStream {
            call_tokens(
                join_parts(vec![ts(&["BitConverter"]), ts(&["."]), ts(&[method])]),
                vec![arg],
            )
        };

        if let (
            TypeConstraint::Float { width: 32, .. },
            TypeConstraint::Integer {
                width: int_bits,
                signedness: tsigned,
                is_character: tchar,
                ..
            },
        ) = (&source, &target)
        {
            let single_bits = bit_converter_call("SingleToInt32Bits", self.emit(operand));
            if *int_bits == 32 && *tsigned != Signedness::Unsigned && !tchar {
                return Some(single_bits);
            }
            if *int_bits == 64 {
                let unsigned32 = cast_to_name("uint", single_bits);
                return Some(cast_to(&target, unsigned32));
            }
            return Some(cast_to(&target, single_bits));
        }

        if let (
            TypeConstraint::Float { width: 64, .. },
            TypeConstraint::Integer {
                width: long_bits,
                signedness: tsigned,
                is_character: tchar,
                ..
            },
        ) = (&source, &target)
        {
            let double_bits = bit_converter_call("DoubleToInt64Bits", self.emit(operand));
            return Some(
                if *long_bits == 64 && *tsigned != Signedness::Unsigned && !*tchar {
                    double_bits
                } else {
                    cast_to(&target, double_bits)
                },
            );
        }

        if matches!(target, TypeConstraint::Float { width: 32, .. })
            && matches!(source, TypeConstraint::Integer { .. })
        {
            let arg = if source_name == "int" {
                self.emit(operand)
            } else {
                cast_to_name("int", parenthesize_if_needed(&(self.emit(operand))))
            };
            return Some(bit_converter_call("Int32BitsToSingle", arg));
        }

        if matches!(target, TypeConstraint::Float { width: 64, .. })
            && matches!(source, TypeConstraint::Integer { width, .. } if width >= 64)
        {
            let arg = if source_name == "long" {
                self.emit(operand)
            } else {
                cast_to_name("long", parenthesize_if_needed(&(self.emit(operand))))
            };
            return Some(bit_converter_call("Int64BitsToDouble", arg));
        }

        if Self::is_boolean(&source) {
            if let TypeConstraint::Integer { width, .. } = &target {
                if *width > 1 {
                    let mut cond = self.emit_operand(operand, None, false);
                    cond.token("?");
                    cond.token("1");
                    cond.token(":");
                    cond.token("0");
                    let ternary = paren(cond);
                    return Some(if target_name == "int" {
                        ternary
                    } else {
                        cast_to(&target, ternary)
                    });
                }
            }
        }

        if matches!(
            source,
            TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. }
        ) && matches!(
            target,
            TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. }
        ) && target_name != "object"
        {
            return Some(cast_to(&target, parenthesize_if_needed(&(self.emit(operand)))));
        }

        None
    }

    pub(crate) fn try_emit_bit_cast_for_target(
        &self,
        value: &SemanticExpression,
        target: &TypeConstraint,
    ) -> Option<TokenStream> {
        let normalized_target = match target {
            TypeConstraint::ManagedValue { ty, .. } => Self::value_of(ty, target.evidence()),
            _ => target.clone(),
        };
        if !matches!(
            normalized_target,
            TypeConstraint::Float { width: 32 | 64, .. }
                | TypeConstraint::Integer {
                    width: 8 | 16 | 32 | 64,
                    ..
                }
                | TypeConstraint::Enum { .. }
        ) {
            return None;
        }

        let mut inner = value.clone();
        for _depth in 0..4 {
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &inner.kind
            {
                if name.as_ref() == "abi.return_cast" && arguments.len() == 1 {
                    inner = arguments[0].clone();
                    continue;
                }
            }
            if let SemanticExpressionKind::Unary { operator, operand } = &inner.kind {
                if operator.as_ref() == "copy" {
                    inner = (**operand).clone();
                    continue;
                }
            }
            break;
        }

        let SemanticExpressionKind::Unary { operator, .. } = &inner.kind else {
            return None;
        };
        if operator.as_ref() != "bit_cast" {
            return None;
        }
        let target_unknown = matches!(&inner.ty, TypeConstraint::Unknown { .. });
        let target_object_ref = matches!(
            &inner.ty,
            TypeConstraint::ManagedReference { ty: Some(key), .. }
                if key.namespace.as_ref() == "System" && key.name.as_ref() == "Object"
        );
        if !target_unknown && !target_object_ref {
            return None;
        }

        let mut retyped = inner;
        retyped.ty = normalized_target;
        self.try_emit_bit_cast(&retyped)
    }

    fn as_condition(&self, operand: &SemanticExpression) -> Option<TokenStream> {
        if self.is_boolean_valued(operand) {
            return Some(paren(self.emit(operand)));
        }
        let ty = self.type_of(operand);
        if matches!(
            ty,
            TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. }
        ) {
            let mut inner = self.emit(operand);
            inner.token("!=");
            inner.token("0");
            return Some(paren(inner));
        }
        if matches!(ty, TypeConstraint::ManagedReference { .. }) {
            let mut inner = self.emit(operand);
            inner.token("!=");
            inner.token("null");
            return Some(paren(inner));
        }
        None
    }

    fn written_as_word(&self, operand: &SemanticExpression) -> bool {
        match &operand.kind {
            SemanticExpressionKind::Constant { .. } => {
                matches!(try_int64(operand), Some(v) if (i32::MIN as i64..=i32::MAX as i64).contains(&v))
            }
            SemanticExpressionKind::Unary {
                operator,
                operand: inner,
            } if matches!(operator.as_ref(), "sign_extend" | "zero_extend") => {
                matches!(
                    self.type_of(inner),
                    TypeConstraint::Integer { width, .. } if width <= 32
                )
            }
            _ => matches!(
                self.type_of(operand),
                TypeConstraint::Integer { width, .. } if width <= 32
            ),
        }
    }

    fn emit_binary_written(&self, binary: &SemanticExpression) -> TokenStream {
        let mut binary_owned = binary.clone();
        let (op, _, _) = binary_parts(&binary_owned).unwrap();
        let op = op.to_string();

        if matches!(op.as_str(), "&&" | "||") {
            if let Some(lifted) = self.lifted_nullable_comparison(&binary_owned) {
                return lifted;
            }
        }

        if let Some(pointer_binary) = self.emit_pointer_binary(&binary_owned) {
            return pointer_binary;
        }

        // `neg x9, x8` (x8 zero-extended uint): `-(long)x` semantics.
        if op == "-" {
            if let TypeConstraint::Integer {
                width: 64,
                is_character: false,
                ..
            } = &binary_owned.ty
            {
                let (_, left, right) = binary_parts(&binary_owned).unwrap();
                if Self::is_zero_constant(left) {
                    if let Some((uop, extended)) = unary_parts(right) {
                        if uop == "zero_extend"
                            && matches!(
                                self.type_of(extended),
                                TypeConstraint::Integer {
                                    width: 32,
                                    signedness: Signedness::Signed,
                                    is_character: false,
                                    ..
                                } if true
                            )
                        {
                            // C# requires the extended operand to be an
                            // unsigned 32-bit integer type.
                            let ext_ty = self.type_of(extended);
                            if matches!(
                                ext_ty,
                                TypeConstraint::Integer {
                                    width: 32,
                                    signedness: Signedness::Unsigned,
                                    is_character: false,
                                    ..
                                }
                            ) {
                                return prefix_tokens("-", paren(self.emit(extended)));
                            }
                        }
                    }
                }
            }
        }

        // `neg w8, w8` lowered to `0 - x` == `-x` when widths match.
        if op == "-" {
            if let TypeConstraint::Integer {
                width: neg_width,
                is_character: false,
                ..
            } = &binary_owned.ty
            {
                if matches!(*neg_width, 32 | 64) {
                    let (_, left, right) = binary_parts(&binary_owned).unwrap();
                    if Self::is_zero_constant(left)
                        && !matches!(right.kind, SemanticExpressionKind::Constant { .. })
                    {
                        if let TypeConstraint::Integer {
                            width: right_width,
                            signedness,
                            is_character: false,
                            ..
                        } = self.type_of(right)
                        {
                            // C# `Signedness: not Unsigned`: unsigned right operands stay `0 - x`.
                            if signedness != Signedness::Unsigned {
                                if right_width == *neg_width {
                                    return prefix_tokens(
                                        "-",
                                        parenthesize_if_needed(&self.emit(right)),
                                    );
                                }
                                if *neg_width == 64 && right_width == 32 {
                                    let casted = cast_to(
                                        &binary_owned.ty,
                                        parenthesize_if_needed(&self.emit(right)),
                                    );
                                    return prefix_tokens("-", parenthesize_if_needed(&casted));
                                }
                            }
                        }
                    }
                }
            }
        }

        // Commutative: constant moves to the right.
        if Self::COMMUTATIVE.contains(&op.as_str()) {
            let (_, left, right) = binary_parts(&binary_owned).unwrap();
            if matches!(left.kind, SemanticExpressionKind::Constant { .. })
                && !matches!(right.kind, SemanticExpressionKind::Constant { .. })
            {
                binary_owned = binary_with(
                    &binary_owned,
                    None,
                    Some((**right).clone()),
                    Some((**left).clone()),
                    None,
                );
            }
        }

        binary_owned = self.align_bitwise_literal(&binary_owned);
        binary_owned = Self::subtraction_view(&binary_owned);
        {
            let (current_op, _, _) = binary_parts(&binary_owned).unwrap();
            if matches!(current_op, "<" | "<=" | ">" | ">=") {
                let (_, left, right) = binary_parts(&binary_owned).unwrap();
                let new_left = self.signed_or_unsigned_view(left, &binary_owned);
                let new_right = self.signed_or_unsigned_view(right, &binary_owned);
                binary_owned =
                    binary_with(&binary_owned, None, Some(new_left), Some(new_right), None);
            } else if matches!(current_op, ">>" | "/" | "%") {
                if let TypeConstraint::Integer {
                    signedness: Signedness::Signed,
                    width: 32 | 64,
                    ..
                } = &binary_owned.ty
                {
                    let signed_ty = binary_owned.ty.clone();
                    let (_, left, right) = binary_parts(&binary_owned).unwrap();
                    let is_shift = current_op == ">>";
                    let new_left = self.signed_view(left, &signed_ty);
                    let new_right = if is_shift {
                        (**right).clone()
                    } else {
                        self.signed_view(right, &signed_ty)
                    };
                    binary_owned =
                        binary_with(&binary_owned, None, Some(new_left), Some(new_right), None);
                }
            }
        }

        binary_owned = self.peel_character_compare(&binary_owned);

        if self.is_width_mask(&binary_owned) {
            let (_, left, _) = binary_parts(&binary_owned).unwrap();
            return self.emit(left);
        }

        {
            let (current_op, _, _) = binary_parts(&binary_owned).unwrap();
            if matches!(current_op, "+" | "-" | "*" | "&" | "|" | "^")
                && matches!(
                    binary_owned.ty,
                    TypeConstraint::Integer {
                        width: 32,
                        is_character: false,
                        ..
                    }
                )
            {
                let (_, left, right) = binary_parts(&binary_owned).unwrap();
                if !self.is_enum_like(&self.type_of(left))
                    && !self.is_enum_like(&self.type_of(right))
                {
                    let word = binary_owned.ty.clone();
                    let new_left = Self::narrow_wide_operand(left, &word);
                    let new_right = Self::narrow_wide_operand(right, &word);
                    binary_owned =
                        binary_with(&binary_owned, None, Some(new_left), Some(new_right), None);
                }
            }
        }

        binary_owned = Self::negative_addend(&binary_owned);
        // `SubtractionView` / `NegativeAddend` may have rewritten `+` into `-`.
        let op = binary_parts(&binary_owned).unwrap().0.to_string();

        // 64-bit shift with a narrow literal on the left: retype to 64-bit.
        {
            let (current_op, left, _) = binary_parts(&binary_owned).unwrap();
            if matches!(current_op, "<<" | ">>")
                && matches!(
                    binary_owned.ty,
                    TypeConstraint::Integer {
                        width: 64,
                        is_character: false,
                        ..
                    }
                )
                && matches!(left.kind, SemanticExpressionKind::Constant { .. })
                && is_plain_int_const_value(const_value_of(left).unwrap())
                && matches!(
                    self.type_of(left),
                    TypeConstraint::Integer { width, .. } if width < 64
                )
                && try_int64(left).is_some()
            {
                let retyped = with_const_type(left, binary_owned.ty.clone());
                binary_owned = binary_with(&binary_owned, None, Some(retyped), None, None);
            }
        }

        // Non-literal 32-bit left operand in a 64-bit shift: widen explicitly.
        {
            let (current_op, left, right) = binary_parts(&binary_owned).unwrap();
            if matches!(current_op, "<<" | ">>")
                && matches!(
                    binary_owned.ty,
                    TypeConstraint::Integer {
                        width: 64,
                        is_character: false,
                        ..
                    }
                )
                && !matches!(left.kind, SemanticExpressionKind::Constant { .. })
                && matches!(
                    self.type_of(left),
                    TypeConstraint::Integer {
                        width: 32,
                        is_character: false,
                        ..
                    }
                )
            {
                let needs_widen = match try_int64(right) {
                    Some(shift) => (32..64).contains(&shift),
                    None => true,
                };
                if needs_widen {
                    let op_token = binary_kind_token(current_op).unwrap().to_string();
                    let left_stream = cast_to(&binary_owned.ty, parenthesize_if_needed(&(self.emit(left))));
                    let mut out = left_stream;
                    out.token(op_token);
                    extend_stream(&mut out, self.emit_shift_count(right));
                    return out;
                }
            }
        }

        // Narrow (8/16-bit) left operand in a 64-bit left shift.
        {
            let (current_op, left, right) = binary_parts(&binary_owned).unwrap();
            if current_op == "<<"
                && matches!(
                    binary_owned.ty,
                    TypeConstraint::Integer {
                        width: 64,
                        is_character: false,
                        ..
                    }
                )
                && !matches!(left.kind, SemanticExpressionKind::Constant { .. })
            {
                if let TypeConstraint::Integer {
                    width: narrow_width,
                    signedness: narrow_signedness,
                    ..
                } = self.type_of(left)
                {
                    if matches!(narrow_width, 8 | 16 | 32) {
                        let limit = if narrow_signedness == Signedness::Signed {
                            32
                        } else {
                            31
                        };
                        let needs_widen = if matches!(narrow_width, 8 | 16) {
                            match try_int64(right) {
                                Some(amount) => amount + narrow_width as i64 > limit as i64,
                                None => true,
                            }
                        } else {
                            match try_int64(right) {
                                Some(amount) => amount >= 32,
                                None => true,
                            }
                        };
                        if needs_widen {
                            let left_stream = cast_to(&binary_owned.ty, parenthesize_if_needed(&(self.emit(left))));
                            let mut out = left_stream;
                            out.token("<<");
                            extend_stream(&mut out, self.emit_shift_count(right));
                            return out;
                        }
                    }
                }
            }
        }

        // 64-bit *, /, %, <<, >> with both sides written <= 32 bits.
        {
            let (current_op, left, right) = binary_parts(&binary_owned).unwrap();
            if matches!(current_op, "*" | "/" | "%" | "<<" | ">>")
                && matches!(
                    binary_owned.ty,
                    TypeConstraint::Integer {
                        width: 64,
                        is_character: false,
                        ..
                    }
                )
            {
                if let Some(op_token) = binary_kind_token(current_op) {
                    let shift = matches!(current_op, "<<" | ">>");
                    if let Some(mut left_word) = self.widened_word(left) {
                        if shift || self.written_as_word(right) {
                            if current_op == "<<" {
                                if let Some(count) = try_int64(right) {
                                    if (32..64).contains(&count) {
                                        if let Some((uop, unextended)) = unary_parts(&left_word) {
                                            if uop == "cast"
                                                && matches!(
                                                    self.type_of(unextended),
                                                    TypeConstraint::Integer { width: 32, .. }
                                                )
                                            {
                                                left_word = (**unextended).clone();
                                            }
                                        }
                                    }
                                }
                            }
                            let left_stream =
                                cast_to(&binary_owned.ty, parenthesize_if_needed(&(self.emit(&left_word))));
                            let mut out = left_stream;
                            out.token(op_token.to_string());
                            if shift {
                                extend_stream(&mut out, self.emit_shift_count(right));
                            } else {
                                extend_stream(
                                    &mut out,
                                    self.emit_operand(right, Some(op_token), true),
                                );
                            }
                            return out;
                        }
                    }
                    if !shift {
                        if let Some(right_word) = self.widened_word(right) {
                            if self.written_as_word(left) {
                                let mut out = self.emit_operand(left, Some(op_token), false);
                                out.token(op_token.to_string());
                                extend_stream(
                                    &mut out,
                                    cast_to(&binary_owned.ty, parenthesize_if_needed(&(self.emit(&right_word)))),
                                );
                                return out;
                            }
                        }
                    }
                }
            }
        }

        // 64-bit + / - with both sides unsigned 32-bit words.
        {
            let (current_op, left, right) = binary_parts(&binary_owned).unwrap();
            if matches!(current_op, "+" | "-")
                && matches!(
                    binary_owned.ty,
                    TypeConstraint::Integer {
                        width: 64,
                        is_character: false,
                        ..
                    }
                )
            {
                if let Some(op_token) = binary_kind_token(current_op) {
                    if let (Some(left_word), Some(right_word)) =
                        (self.unsigned_word(left), self.unsigned_word(right))
                    {
                        let both_const =
                            matches!(left.kind, SemanticExpressionKind::Constant { .. })
                                && matches!(right.kind, SemanticExpressionKind::Constant { .. });
                        if !both_const {
                            if matches!(left.kind, SemanticExpressionKind::Constant { .. }) {
                                let mut out = self.emit_operand(&left_word, Some(op_token), false);
                                out.token(op_token.to_string());
                                extend_stream(
                                    &mut out,
                                    cast_to(&binary_owned.ty, parenthesize_if_needed(&(self.emit(&right_word)))),
                                );
                                return out;
                            } else {
                                let mut out =
                                    cast_to(&binary_owned.ty, parenthesize_if_needed(&(self.emit(&left_word))));
                                out.token(op_token.to_string());
                                extend_stream(
                                    &mut out,
                                    self.emit_operand(&right_word, Some(op_token), true),
                                );
                                return out;
                            }
                        }
                    }
                }
            }
        }

        binary_owned = self.with_typed_literal(&binary_owned);

        {
            let (current_op, left, right) = binary_parts(&binary_owned).unwrap();
            if current_op == "??" {
                let mut left_stream = self.emit(left);
                let coalesce_prec = precedence_of_op("??");
                if precedence_of_stream(&left_stream) <= coalesce_prec {
                    left_stream = paren(left_stream);
                }
                // C# 允许 throw 直接作为 ?? 的右操作数，不能给它单独加一层括号。
                let is_throw_right = matches!(
                    &right.kind,
                    SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "throw"
                );
                let mut right_stream = if is_throw_right {
                    let (_, operand) = unary_parts(right).unwrap();
                    let mut out = ts(&["throw"]);
                    extend_stream(&mut out, self.emit(operand));
                    out
                } else {
                    self.emit(right)
                };
                if !is_throw_right && precedence_of_stream(&right_stream) < coalesce_prec {
                    right_stream = paren(right_stream);
                }
                let mut out = left_stream;
                out.token("??");
                extend_stream(&mut out, right_stream);
                return out;
            }
        }

        if let Some(type_test) = self.try_emit_type_test(&binary_owned) {
            return type_test;
        }

        // Native pointer equality must not dispatch Delegate.op_Equality (invocation list equality).
        {
            let (current_op, left, right) = binary_parts(&binary_owned).unwrap();
            if matches!(current_op, "==" | "!=")
                && !matches!(left.kind, SemanticExpressionKind::Constant { .. })
                && !matches!(right.kind, SemanticExpressionKind::Constant { .. })
            {
                if let (
                    TypeConstraint::ManagedReference { ty: Some(lhs), .. },
                    TypeConstraint::ManagedReference { ty: Some(rhs), .. },
                ) = (self.type_of(left), self.type_of(right))
                {
                    let is_delegate_reference = |ty: &TypeKey| -> bool {
                        (ty.namespace.as_ref() == "System"
                            && matches!(ty.name.as_ref(), "Delegate" | "MulticastDelegate"))
                            || DelegateTypes::is_delegate(ty, None)
                    };
                    if is_delegate_reference(&lhs) && is_delegate_reference(&rhs) {
                        let mut equality = ts(&["object", ".", "ReferenceEquals", "("]);
                        extend_stream(&mut equality, self.emit(left));
                        equality.token(",");
                        extend_stream(&mut equality, self.emit(right));
                        equality.token(")");
                        return if current_op == "==" {
                            equality
                        } else {
                            prefix_tokens("!", paren(equality))
                        };
                    }
                }
            }
        }

        {
            let (current_op, left, right) = binary_parts(&binary_owned).unwrap();
            if matches!(current_op, "==" | "!=") {
                let left_ty = self.type_of(left);
                let right_ty = self.type_of(right);
                if let (
                    TypeConstraint::ManagedValue { ty: left_key, .. },
                    TypeConstraint::ManagedValue { ty: right_key, .. },
                ) = (&left_ty, &right_ty)
                {
                    if TypeKey::same_definition(left_key, right_key) {
                        let known = self
                            .enums_ref()
                            .map(|e| !e.is_enum(left_key))
                            .unwrap_or(false);
                        let has_operator = self
                            .parameter_defaults
                            .as_ref()
                            .and_then(|lookup| {
                                lookup.try_get_return_type(
                                    &MethodKey::new(left_key.clone(), Arc::from("op_Equality")),
                                    2,
                                )
                            })
                            .is_some();
                        if known
                            && self.parameter_defaults.is_some()
                            && !CSharpTypeRenderer::is_nullable(left_key)
                            && !has_operator
                        {
                            let mut equals = self.member_receiver(left);
                            equals.token(".");
                            equals.token("Equals");
                            equals.token("(");
                            extend_stream(&mut equals, self.emit(right));
                            equals.token(")");
                            return if current_op == "==" {
                                equals
                            } else {
                                prefix_tokens("!", equals)
                            };
                        }
                    }
                }
            }
        }

        {
            let (current_op, left, right) = binary_parts(&binary_owned).unwrap();
            if matches!(current_op, "==" | "!=")
                && !matches!(left.kind, SemanticExpressionKind::Constant { .. })
                && !matches!(right.kind, SemanticExpressionKind::Constant { .. })
                && Self::is_type_parameter(&self.type_of(left))
                && Self::is_type_parameter(&self.type_of(right))
            {
                let mut out = cast_to_name("object", parenthesize_if_needed(&(self.emit(left))));
                out.token(if current_op == "==" { "==" } else { "!=" });
                extend_stream(&mut out, cast_to_name("object", parenthesize_if_needed(&(self.emit(right)))));
                return out;
            }
        }

        if let Some(test) = self.try_emit_boolean_test(&binary_owned) {
            return test;
        }

        if let Some(inverted) = self.try_emit_boolean_invert(&binary_owned) {
            return inverted;
        }

        let kind_token = binary_kind_token(&op).map(|s| s.to_string());
        if let Some(kind) = &kind_token {
            if matches!(op.as_str(), "==" | "!=") {
                if let Some(null_comp) = self.try_emit_null_comparison(&binary_owned) {
                    let _ = kind;
                    return null_comp;
                }
            }
        }

        binary_owned = self.align_enum_comparison(&binary_owned);

        // float arithmetic with integer operands: keep one explicit float cast on the left.
        if kind_token.is_some() {
            if matches!(op.as_str(), "+f" | "-f" | "*f" | "/f")
                && matches!(binary_owned.ty, TypeConstraint::Float { .. })
            {
                let (_, left, right) = binary_parts(&binary_owned).unwrap();
                let left_int: Option<SemanticExpression> =
                    if let Some((uop, converted)) = unary_parts(left) {
                        if matches!(uop, "float_convert" | "cast")
                            && matches!(self.type_of(converted), TypeConstraint::Integer { .. })
                        {
                            Some((**converted).clone())
                        } else if matches!(self.type_of(left), TypeConstraint::Integer { .. }) {
                            Some((**left).clone())
                        } else {
                            None
                        }
                    } else if matches!(self.type_of(left), TypeConstraint::Integer { .. }) {
                        Some((**left).clone())
                    } else {
                        None
                    };
                let right_is_int = (matches!(right.kind, SemanticExpressionKind::Unary { .. })
                    && unary_parts(right)
                        .map(|(uop, converted)| {
                            matches!(uop, "float_convert" | "cast")
                                && matches!(self.type_of(converted), TypeConstraint::Integer { .. })
                        })
                        .unwrap_or(false))
                    || matches!(self.type_of(right), TypeConstraint::Integer { .. });
                if let Some(left_int_expr) = left_int {
                    if right_is_int {
                        let kind = kind_token.clone().unwrap();
                        let mut out = cast_to(&binary_owned.ty, parenthesize_if_needed(&(self.emit(&left_int_expr))));
                        out.token(kind.clone());
                        extend_stream(&mut out, self.emit_comparable(right, left, &kind, true));
                        return out;
                    }
                }
            }
        }

        if let Some(kind) = &kind_token {
            if self.can_emit_binary_directly(&binary_owned) {
                let (current_op, left, right) = binary_parts(&binary_owned).unwrap();
                let mut left_stream = self.emit_comparable(left, right, kind, false);
                let mut right_stream = if matches!(current_op, "<<" | ">>") {
                    self.emit_shift_count(right)
                } else {
                    self.emit_comparable(right, left, kind, true)
                };
                let left_ty = self.type_of(left);
                let right_ty = self.type_of(right);
                if let (
                    TypeConstraint::ManagedValue { ty: result_key, .. },
                    TypeConstraint::ManagedValue { ty: left_key, .. },
                    TypeConstraint::ManagedValue { ty: right_key, .. },
                ) = (&binary_owned.ty, &left_ty, &right_ty)
                {
                    if !TypeKey::same_definition(left_key, right_key) {
                        if TypeKey::same_definition(left_key, result_key) {
                            right_stream = cast_to(&binary_owned.ty, parenthesize_if_needed(&(right_stream)));
                        } else if TypeKey::same_definition(right_key, result_key) {
                            left_stream = cast_to(&binary_owned.ty, parenthesize_if_needed(&(left_stream)));
                        }
                    }
                }
                let mut expression = left_stream;
                expression.token(kind.clone());
                extend_stream(&mut expression, right_stream);
                return if Self::produces_boolean(&op) || self.result_needs_no_cast(&binary_owned) {
                    expression
                } else {
                    cast_to(&binary_owned.ty, parenthesize_if_needed(&(expression)))
                };
            }
        }

        if let Some(kind) = &kind_token {
            if let Some(coerced) = self.try_emit_coerced_binary(&binary_owned, kind) {
                return coerced;
            }
        }

        if op == ">>u" {
            if let Some(logical) = self.try_emit_logical_shift(&binary_owned) {
                return logical;
            }
        }

        if matches!(op.as_str(), "/u" | "%u") {
            if let Some(quotient) = self.try_emit_unsigned_division(&binary_owned) {
                return quotient;
            }
        }

        if matches!(op.as_str(), "&&" | "||") && kind_token.is_some() {
            let (_, left, right) = binary_parts(&binary_owned).unwrap();
            if let (Some(left_cond), Some(right_cond)) =
                (self.as_condition(left), self.as_condition(right))
            {
                let mut out = left_cond;
                out.token(kind_token.unwrap());
                extend_stream(&mut out, right_cond);
                return out;
            }
        }

        Self::emit_generic_intrinsic(
            &binary_owned.ty,
            "Binary",
            vec![
                string_literal_stream(&op),
                self.emit(binary_parts(&binary_owned).unwrap().1),
                self.emit(binary_parts(&binary_owned).unwrap().2),
            ],
        )
    }

    fn try_emit_type_test(&self, binary: &SemanticExpression) -> Option<TokenStream> {
        let (op, left, right) = binary_parts(binary)?;
        if !matches!(op, "==" | "!=") {
            return None;
        }
        let (uop, cast_operand) = unary_parts(left)?;
        if uop != "as" {
            return None;
        }
        if !matches!(const_value_of(right), Some(ConstValue::Null)) {
            return None;
        }
        let mut test = self.emit_operand(cast_operand, Some("is"), false);
        test.token("is");
        extend_stream(&mut test, CSharpTypeRenderer::render(&left.ty));
        if op == "!=" {
            Some(test)
        } else {
            Some(prefix_tokens("!", paren(test)))
        }
    }

    // 从寄存器高半取 value 时，移位补上的高位又被全部截去。等宽整数判等只看原来的位，
    // 仅在两侧恢复成同一整数类型时省去符号转换，避免 C# 把 int 与 uint 一起提升到 long。
    fn original_word(
        &self,
        word: &SemanticExpression,
        peer: &SemanticExpression,
    ) -> SemanticExpression {
        let Some((outer_op, outer_operand)) = unary_parts(word) else {
            return word.clone();
        };
        if outer_op != "truncate"
            || !matches!(
                word.ty,
                TypeConstraint::Integer { width: 32, .. }
            )
        {
            return word.clone();
        }
        let Some((extend_op, extend_operand)) = unary_parts(outer_operand) else {
            return word.clone();
        };
        if !matches!(extend_op, "zero_extend" | "sign_extend")
            || !matches!(
                outer_operand.ty,
                TypeConstraint::Integer { width: 64, .. }
            )
        {
            return word.clone();
        }
        let Some((cast_op, value)) = unary_parts(extend_operand) else {
            return word.clone();
        };
        if cast_op != "cast"
            || !matches!(
                extend_operand.ty,
                TypeConstraint::Integer { width: 32, .. }
            )
        {
            return word.clone();
        }
        let TypeConstraint::Integer {
            width: value_width,
            signedness: original_signedness,
            ..
        } = self.type_of(value)
        else {
            return word.clone();
        };
        let TypeConstraint::Integer {
            width: peer_width,
            signedness: peer_signedness,
            ..
        } = self.type_of(peer)
        else {
            return word.clone();
        };
        if value_width == 32
            && original_signedness != Signedness::Unknown
            && peer_width == 32
            && original_signedness == peer_signedness
        {
            (**value).clone()
        } else {
            word.clone()
        }
    }

    fn lifted_nullable_comparison(&self, binary: &SemanticExpression) -> Option<TokenStream> {
        fn value_of(expression: &SemanticExpression) -> Option<SemanticExpression> {
            match &expression.kind {
                SemanticExpressionKind::Call {
                    method: Some(method),
                    receiver: Some(receiver),
                    arguments,
                    ..
                } if method.name.as_ref() == "GetValueOrDefault"
                    && arguments.is_empty()
                    && CSharpTypeRenderer::is_nullable(&method.declaring_type) =>
                {
                    Some((**receiver).clone())
                }
                SemanticExpressionKind::Field {
                    key,
                    receiver: Some(receiver),
                    is_static: false,
                } if key.name.as_ref() == "value"
                    && CSharpTypeRenderer::is_nullable(&key.declaring_type) =>
                {
                    Some((**receiver).clone())
                }
                _ => None,
            }
        }

        fn tests(flag: &SemanticExpression, nullable: &SemanticExpression, negated: bool) -> bool {
            let flag = if negated {
                match unary_parts(flag) {
                    Some(("!", operand)) => operand.as_ref(),
                    _ => return false,
                }
            } else {
                flag
            };
            match &flag.kind {
                SemanticExpressionKind::Call {
                    method: Some(method),
                    receiver: Some(receiver),
                    arguments,
                    ..
                } if method.name.as_ref() == "get_HasValue"
                    && arguments.is_empty()
                    && CSharpTypeRenderer::is_nullable(&method.declaring_type) =>
                {
                    StructuralEquality::equal_expression(receiver, nullable)
                }
                SemanticExpressionKind::Field {
                    key,
                    receiver: Some(receiver),
                    is_static: false,
                } if key.name.as_ref() == "hasValue"
                    && CSharpTypeRenderer::is_nullable(&key.declaring_type) =>
                {
                    StructuralEquality::equal_expression(receiver, nullable)
                }
                _ => false,
            }
        }

        let (binary_op, left, right) = binary_parts(binary)?;
        let pairs: [(Arc<SemanticExpression>, Arc<SemanticExpression>); 2] =
            [(left.clone(), right.clone()), (right.clone(), left.clone())];
        for (test_expr, flag) in pairs.iter() {
            let Some((raw_op, _, _)) = binary_parts(test_expr) else {
                continue;
            };
            if !matches!(raw_op, "==" | "!=" | "<" | "<=" | ">" | ">=") {
                continue;
            }
            let mut compare = self.align_enum_comparison(test_expr);
            if let Some((compare_op, compare_left, compare_right)) = binary_parts(&compare) {
                if matches!(compare_op, "==" | "!=") {
                    let new_left = self.original_word(compare_left, compare_right);
                    let new_right = self.original_word(compare_right, compare_left);
                    compare = binary_with(
                        &compare,
                        None,
                        Some(new_left),
                        Some(new_right),
                        None,
                    );
                }
            }
            let (_, compare_left, compare_right) = binary_parts(&compare).unwrap();
            let (nullable, other, relation): (
                Option<SemanticExpression>,
                Option<SemanticExpression>,
                Option<String>,
            ) = if let Some(left_value) = value_of(compare_left) {
                (
                    Some(left_value),
                    Some((**compare_right).clone()),
                    Some(raw_op.to_string()),
                )
            } else if let Some(right_value) = value_of(compare_right) {
                let mirrored = match raw_op {
                    "<" => ">",
                    "<=" => ">=",
                    ">" => "<",
                    ">=" => "<=",
                    same => same,
                };
                (
                    Some(right_value),
                    Some((**compare_left).clone()),
                    Some(mirrored.to_string()),
                )
            } else {
                (None, None, None)
            };
            let (Some(nullable), Some(other), Some(relation)) = (nullable, other, relation) else {
                continue;
            };
            if !FlowEquivalence::is_pure(&nullable) || !FlowEquivalence::is_pure(&other) {
                continue;
            }
            let contains_nullable = SemanticExpressionWalk::all(Some(&Arc::new(other.clone())))
                .iter()
                .any(|node| StructuralEquality::equal_expression(node, &nullable));
            if contains_nullable {
                continue;
            }
            let lifts = if binary_op == "&&" {
                relation != "!=" && tests(flag, &nullable, false)
            } else {
                relation == "!=" && tests(flag, &nullable, true)
            };
            if lifts {
                let op_token = binary_kind_token(&relation)?;
                let mut out = self.emit_operand(&nullable, Some(op_token), false);
                out.token(op_token.to_string());
                extend_stream(&mut out, self.emit_operand(&other, Some(op_token), true));
                return Some(out);
            }
        }
        None
    }

    fn emit_pointer_binary(&self, binary: &SemanticExpression) -> Option<TokenStream> {
        let (op, left, right) = binary_parts(binary)?;
        let left_type = self.type_of(left);
        let right_type = self.type_of(right);
        let left_pointer = CSharpTypeRenderer::is_pointer(&left_type);
        let right_pointer = CSharpTypeRenderer::is_pointer(&right_type);
        if !left_pointer && !right_pointer {
            return None;
        }

        if matches!(op, "+" | "-")
            && left_pointer != right_pointer
            && (left_pointer || op == "+")
            && CSharpTypeRenderer::is_pointer(&binary.ty)
        {
            let (basis, offset, pointer_ty) = if left_pointer {
                (left.as_ref(), right.as_ref(), left_type.clone())
            } else {
                (right.as_ref(), left.as_ref(), right_type.clone())
            };
            let op_token = binary_kind_token(op)?;
            let pointee = match &pointer_ty {
                TypeConstraint::NativePointer { pointee, .. } => pointee.as_deref().cloned(),
                _ => None,
            };
            let count = pointee
                .as_ref()
                .and_then(Self::pointer_element_size)
                .and_then(|size| self.element_count(offset, size));
            let written = match count {
                Some(count_stream) => {
                    let mut out = paren(self.emit(basis));
                    out.token(op_token.to_string());
                    extend_stream(&mut out, paren(count_stream));
                    out
                }
                None => {
                    let mut out = cast_to_name("byte*", parenthesize_if_needed(&(self.emit(basis))));
                    out.token(op_token.to_string());
                    extend_stream(&mut out, paren(self.emit(offset)));
                    out
                }
            };
            let has_count = pointee
                .as_ref()
                .and_then(Self::pointer_element_size)
                .map(|size| self.element_count(offset, size).is_some())
                .unwrap_or(false);
            return Some(
                if has_count
                    && CSharpTypeRenderer::render_name(&pointer_ty)
                        == CSharpTypeRenderer::render_name(&binary.ty)
                {
                    written
                } else {
                    cast_to(&binary.ty, parenthesize_if_needed(&(written)))
                },
            );
        }

        if matches!(op, "==" | "!=" | "<" | "<=" | ">" | ">=")
            && left_pointer
            && right_pointer
            && CSharpTypeRenderer::render_name(&left_type)
                == CSharpTypeRenderer::render_name(&right_type)
        {
            let op_token = binary_kind_token(op)?;
            let mut out = paren(self.emit(left));
            out.token(op_token.to_string());
            extend_stream(&mut out, paren(self.emit(right)));
            return Some(out);
        }

        if matches!(op, "==" | "!=")
            && ((left_pointer && Self::is_zero_constant(right))
                || (right_pointer && Self::is_zero_constant(left)))
        {
            let op_token = binary_kind_token(op)?;
            let pointer_operand = if left_pointer {
                left.as_ref()
            } else {
                right.as_ref()
            };
            let mut out = paren(self.emit(pointer_operand));
            out.token(op_token.to_string());
            out.token("null");
            return Some(out);
        }

        let address = |operand: &SemanticExpression, pointer: bool| -> SemanticExpression {
            if pointer {
                make_unary(
                    "cast",
                    operand.clone(),
                    int_type(64, Signedness::Unsigned, &operand.evidence),
                    &operand.evidence,
                )
            } else {
                operand.clone()
            }
        };
        let adjusted = binary_with(
            binary,
            None,
            Some(address(left, left_pointer)),
            Some(address(right, right_pointer)),
            None,
        );
        Some(self.emit_binary_written(&adjusted))
    }

    fn pointer_element_size(pointee: &TypeConstraint) -> Option<i32> {
        match pointee {
            TypeConstraint::Integer { width: 1, .. } => Some(1),
            TypeConstraint::Integer { width, .. } => Some(width / 8),
            TypeConstraint::Float { width, .. } => Some(width / 8),
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } => Some(width / 8),
                _ => None,
            },
            TypeConstraint::NativePointer { .. } => Some(8),
            _ => None,
        }
    }

    fn element_count(&self, offset: &SemanticExpression, size: i32) -> Option<TokenStream> {
        if size == 1 {
            return Some(self.emit(offset));
        }
        if matches!(offset.kind, SemanticExpressionKind::Constant { .. }) {
            let bytes = try_int64(offset)?;
            if bytes % size as i64 != 0 {
                return None;
            }
            let count = bytes / size as i64;
            return Some(if (i32::MIN as i64..=i32::MAX as i64).contains(&count) {
                ts(&[&count.to_string()])
            } else {
                ts(&[&count.to_string()])
            });
        }
        let scaled: Option<SemanticExpression> = match &offset.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "<<" => {
                let shift = try_int64(right)?;
                if (1..8).contains(&shift) && (1i64 << shift) == size as i64 {
                    Some((**left).clone())
                } else {
                    None
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "*" => {
                if try_int64(right) == Some(size as i64) {
                    Some((**left).clone())
                } else if try_int64(left) == Some(size as i64) {
                    Some((**right).clone())
                } else {
                    None
                }
            }
            _ => None,
        };
        let scaled = scaled?;
        let TypeConstraint::Integer {
            width: 64,
            signedness: wide_signedness,
            ..
        } = &offset.ty
        else {
            return None;
        };
        match self.type_of(&scaled) {
            TypeConstraint::Integer { width: 64, .. } => Some(self.emit(&scaled)),
            TypeConstraint::Integer {
                width: 32,
                signedness: Signedness::Signed,
                ..
            } if *wide_signedness == Signedness::Signed => Some(self.emit(&scaled)),
            TypeConstraint::Integer { width: 32, .. }
                if *wide_signedness == Signedness::Unsigned =>
            {
                Some(cast_to_name("uint", parenthesize_if_needed(&(self.emit(&scaled)))))
            }
            _ => None,
        }
    }

    fn can_emit_binary_directly(&self, binary: &SemanticExpression) -> bool {
        let (op, left, right) = binary_parts(binary).unwrap();
        let left_type = self.type_of(left);
        let right_type = self.type_of(right);
        let same_type = CSharpTypeRenderer::render_name(&left_type)
            == CSharpTypeRenderer::render_name(&right_type);

        if matches!(op, "==" | "!=") {
            if let (Some(left_enum), Some(right_enum)) =
                (self.enum_key(&left_type), self.enum_key(&right_type))
            {
                if !TypeKey::same_definition(&left_enum, &right_enum) {
                    return false;
                }
            }
            if Self::is_signed32_unsigned32_mismatch(left, &left_type, right, &right_type)
                || Self::is_signed32_unsigned32_mismatch(right, &right_type, left, &left_type)
            {
                return false;
            }
            if Self::promotable(&left_type, &right_type)
                || Self::is_nullable_lifted(&left_type, &right_type)
            {
                return true;
            }
            if Self::is_reference_storage(&left_type) && Self::is_reference_storage(&right_type)
            {
                if same_type
                    || Self::is_object_declared(&left_type)
                    || Self::is_object_declared(&right_type)
                    || matches!(
                        left_type,
                        TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
                    )
                    || matches!(
                        right_type,
                        TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
                    )
                {
                    return true;
                }
                if let (Some(lk), Some(rk)) =
                    (type_key_of(&left_type), type_key_of(&right_type))
                {
                    if CSharpCoercion::type_hierarchy().is_none()
                        && self.parameter_defaults.is_none()
                    {
                        return true;
                    }
                    return type_hierarchy(&lk, &rk) == Some(true)
                        || type_hierarchy(&rk, &lk) == Some(true);
                }
                return false;
            }
            if same_type
                && (Self::is_numeric(&left_type)
                    || Self::is_boolean(&left_type)
                    || self.is_enum_like(&left_type)
                    || CSharpTypeRenderer::is_pointer(&left_type)
                    || type_key_of(&left_type).is_some_and(|same_key| {
                        CSharpTypeRenderer::is_nullable(&same_key)
                            || (same_key.namespace.as_ref() == "System"
                                && matches!(same_key.name.as_ref(), "IntPtr" | "UIntPtr"))
                    }))
            {
                return true;
            }
            return false;
        }

        if matches!(op, "&&" | "||") {
            return self.is_boolean_valued(left) && self.is_boolean_valued(right);
        }

        if matches!(op, "<" | "<=" | ">" | ">=") {
            if self.is_enum_like(&left_type) || self.is_enum_like(&right_type) {
                return same_type;
            }
            if (Self::is_unsigned_word(&left_type) || Self::is_unsigned_word(&right_type))
                && (!Self::promotes_to_non_negative_int(&left_type)
                    || !Self::promotes_to_non_negative_int(&right_type))
            {
                return false;
            }
            return (same_type && Self::is_numeric(&left_type))
                || Self::promotable(&left_type, &right_type)
                || self.can_compare_value_to_numeric(&left_type, &right_type)
                || self.can_compare_value_to_numeric(&right_type, &left_type);
        }

        if matches!(op, "<<" | ">>") {
            return matches!(left_type, TypeConstraint::Integer { width, .. } if width > 1)
                && matches!(right_type, TypeConstraint::Integer { .. });
        }

        if matches!(op, "&" | "|" | "^") {
            return same_type
                && (Self::is_boolean(&left_type)
                    || matches!(left_type, TypeConstraint::Integer { width, .. } if width > 1)
                    || self.is_enum_like(&left_type));
        }

        if matches!(op, "+" | "-" | "*" | "/" | "%" | "+f" | "-f" | "*f" | "/f")
            && (self.is_enum_like(&left_type) != self.is_enum_like(&right_type))
        {
            return false;
        }

        if matches!(op, "+" | "-" | "*" | "/" | "%" | "+f" | "-f" | "*f" | "/f")
            && (Self::is_reference_arithmetic(&left_type)
                || Self::is_reference_arithmetic(&right_type))
        {
            return false;
        }

        same_type && Self::is_numeric(&left_type)
            || Self::promotable(&left_type, &right_type)
            || Self::vector_operand_type(binary, &|e| self.type_of(e), &|t| self.is_enum_like(t))
                .is_some()
    }

    fn is_reference_arithmetic(ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                !(key.namespace.as_ref() == "System" && key.name.as_ref() == "String")
            }
            TypeConstraint::ManagedReference { ty: None, .. } => true,
            _ => false,
        }
    }

    fn is_nullable_lifted(left: &TypeConstraint, right: &TypeConstraint) -> bool {
        Self::is_nullable_of(left, right) || Self::is_nullable_of(right, left)
    }

    fn is_nullable_of(nullable: &TypeConstraint, inner: &TypeConstraint) -> bool {
        let Some(key) = type_key_of(nullable) else {
            return false;
        };
        if !CSharpTypeRenderer::is_nullable(&key) {
            return false;
        }
        let arguments = key.arguments();
        if arguments.len() == 1 {
            return CSharpTypeRenderer::render_name_key(&arguments[0])
                == CSharpTypeRenderer::render_name(inner);
        }
        let name = CSharpTypeRenderer::render_name(nullable);
        name.ends_with('?') && &name[..name.len() - 1] == CSharpTypeRenderer::render_name(inner)
    }

    fn try_emit_value_integer_compare(
        &self,
        binary: &SemanticExpression,
        kind: &str,
    ) -> Option<TokenStream> {
        let (op, left, right) = binary_parts(binary)?;
        if !matches!(op, "==" | "!=" | "<" | "<=" | ">" | ">=") {
            return None;
        }
        let left_type = self.type_of(left);
        let right_type = self.type_of(right);
        let (value, number, numeric): (SemanticExpression, SemanticExpression, TypeConstraint) =
            if matches!(left_type, TypeConstraint::ManagedValue { .. })
                && matches!(right.kind, SemanticExpressionKind::Constant { .. })
                && (Self::is_numeric(&right_type) || Self::is_integer_literal(right))
            {
                let numeric = if Self::is_numeric(&right_type) {
                    right_type.clone()
                } else {
                    int_type(32, Signedness::Signed, &binary.evidence)
                };
                ((**left).clone(), (**right).clone(), numeric)
            } else if matches!(right_type, TypeConstraint::ManagedValue { .. })
                && matches!(left.kind, SemanticExpressionKind::Constant { .. })
                && (Self::is_numeric(&left_type) || Self::is_integer_literal(left))
            {
                let numeric = if Self::is_numeric(&left_type) {
                    left_type.clone()
                } else {
                    int_type(32, Signedness::Signed, &binary.evidence)
                };
                ((**right).clone(), (**left).clone(), numeric)
            } else {
                return None;
            };

        if matches!(kind, "==" | "!=")
            && Self::is_type_parameter(&self.type_of(&value))
            && matches!(number.ty, TypeConstraint::ManagedReference { .. })
            && Self::is_zero_constant(&number)
        {
            return Some(binary_tokens(
                kind,
                cast_to_name("object", paren(self.emit(&value))),
                ts(&["null"]),
            ));
        }
        if let TypeConstraint::ManagedValue { ty: carrier, .. } = self.type_of(&value) {
            if CSharpTypeRenderer::is_nullable(&carrier) && try_int64(&number) == Some(0) {
                let mut has_value = paren(self.emit(&value));
                has_value.token(".");
                has_value.token("HasValue");
                return Some(if kind == "!=" {
                    has_value
                } else {
                    prefix_tokens("!", has_value)
                });
            }
        }

        let mut out = TokenStream::default();
        extend_stream(&mut out, cast_to(&numeric, parenthesize_if_needed(&(self.emit(&value)))));
        out.token(kind.to_string());
        extend_stream(&mut out, self.emit(&number));
        Some(out)
    }

    fn try_emit_integer_equality(
        &self,
        binary: &SemanticExpression,
        kind: &str,
    ) -> Option<TokenStream> {
        let (op, left, right) = binary_parts(binary)?;
        if !matches!(op, "==" | "!=") {
            return None;
        }
        let left_type = self.type_of(left);
        let right_type = self.type_of(right);
        if !self.is_integer_view(&left_type) || !self.is_integer_view(&right_type) {
            return None;
        }

        if Self::is_boolean(&left_type) {
            if let Some(right_condition) = self.bits_condition(right) {
                let mut out = self.emit_operand(left, Some(kind), false);
                out.token(kind.to_string());
                extend_stream(&mut out, operand_of_stream(right_condition, kind, true));
                return Some(out);
            }
        }
        if Self::is_boolean(&right_type) {
            if let Some(left_condition) = self.bits_condition(left) {
                let mut out = operand_of_stream(left_condition, kind, false);
                out.token(kind.to_string());
                extend_stream(&mut out, self.emit_operand(right, Some(kind), true));
                return Some(out);
            }
        }

        let width = i32::max(
            32,
            i32::max(Self::view_width(&left_type), Self::view_width(&right_type)),
        );
        let signed32 = |ty: &TypeConstraint| -> bool {
            matches!(
                ty,
                TypeConstraint::Integer {
                    width,
                    signedness: Signedness::Signed,
                    is_character: false,
                    ..
                } if *width <= 32
            )
        };
        let cast_unwrap = |expr: &SemanticExpression| -> Option<SemanticExpression> {
            let (uop, inner) = unary_parts(expr)?;
            if uop == "cast"
                && matches!(
                    self.type_of(inner),
                    TypeConstraint::Integer { width, signedness: Signedness::Signed, is_character: false, .. } if width <= 32
                )
            {
                Some((**inner).clone())
            } else {
                None
            }
        };
        let prefer_signed32 = width == 32
            && ((signed32(&left_type) && cast_unwrap(right).is_some())
                || (signed32(&right_type) && cast_unwrap(left).is_some()));
        let unsigned_view = |ty: &TypeConstraint| -> bool {
            Self::is_unsigned_word(ty)
                || matches!(ty, TypeConstraint::Enum { underlying, .. } if Self::is_unsigned_word(underlying))
        };
        let compared = int_type(
            width,
            if !prefer_signed32
                && ((unsigned_view(&left_type) && Self::view_width(&left_type) == width)
                    || (unsigned_view(&right_type) && Self::view_width(&right_type) == width))
            {
                Signedness::Unsigned
            } else {
                Signedness::Signed
            },
            &binary.evidence,
        );
        let left_expr = if prefer_signed32 {
            cast_unwrap(left).unwrap_or_else(|| (**left).clone())
        } else {
            (**left).clone()
        };
        let right_expr = if prefer_signed32 {
            cast_unwrap(right).unwrap_or_else(|| (**right).clone())
        } else {
            (**right).clone()
        };
        let mut out = operand_of_stream(self.coerced_operand(&left_expr, &compared), kind, false);
        out.token(kind.to_string());
        extend_stream(
            &mut out,
            operand_of_stream(self.coerced_operand(&right_expr, &compared), kind, true),
        );
        Some(out)
    }

    fn is_signed32_unsigned32_mismatch(
        signed_side: &SemanticExpression,
        signed_type: &TypeConstraint,
        _unsigned_side: &SemanticExpression,
        unsigned_type: &TypeConstraint,
    ) -> bool {
        matches!(
            signed_type,
            TypeConstraint::Integer {
                width,
                signedness: Signedness::Signed,
                is_character: false,
                ..
            } if *width <= 32 && *width > 1
        ) && matches!(
            unsigned_type,
            TypeConstraint::Integer {
                width: 32,
                signedness: Signedness::Unsigned,
                is_character: false,
                ..
            }
        ) && !matches!(signed_side.kind, SemanticExpressionKind::Constant { .. })
            || (matches!(
                signed_type,
                TypeConstraint::Integer {
                    width,
                    signedness: Signedness::Signed,
                    is_character: false,
                    ..
                } if *width <= 32 && *width > 1
            ) && matches!(
                unsigned_type,
                TypeConstraint::Integer {
                    width: 32,
                    signedness: Signedness::Unsigned,
                    is_character: false,
                    ..
                }
            ) && matches!(signed_side.kind, SemanticExpressionKind::Constant { .. })
                && !matches!(try_int64(signed_side), Some(v) if v >= 0))
    }

    fn is_integer_view(&self, ty: &TypeConstraint) -> bool {
        matches!(ty, TypeConstraint::Integer { width, .. } if *width > 0)
            || matches!(ty, TypeConstraint::Enum { .. })
            || Self::is_boolean(ty)
            || (matches!(ty, TypeConstraint::ManagedValue { .. }) && self.is_enum_like(ty))
    }

    fn view_width(ty: &TypeConstraint) -> i32 {
        match ty {
            TypeConstraint::Integer { width, .. } => *width,
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } => *width,
                _ => 32,
            },
            _ => 32,
        }
    }

    fn bits_condition(&self, expression: &SemanticExpression) -> Option<TokenStream> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() != "ssa.select" || arguments.len() != 3 {
            return None;
        }
        let (condition, when_true, when_false) = (&arguments[0], &arguments[1], &arguments[2]);
        if !self.is_boolean_valued(condition) {
            return None;
        }
        if is_literal_expr(when_true, 1) && is_literal_expr(when_false, 0) {
            return Some(self.emit(condition));
        }
        if is_literal_expr(when_true, 0) && is_literal_expr(when_false, 1) {
            let inverted = self.invert_here(condition).unwrap_or_else(|| {
                make_unary(
                    "!",
                    condition.clone(),
                    condition.ty.clone(),
                    &condition.evidence,
                )
            });
            return Some(self.emit(&inverted));
        }
        None
    }

    fn try_emit_coerced_binary(
        &self,
        binary: &SemanticExpression,
        kind: &str,
    ) -> Option<TokenStream> {
        let (op, left, right) = binary_parts(binary)?;

        if matches!(op, "==" | "!=") {
            if let Some(value_compare) = self.try_emit_value_integer_compare(binary, kind) {
                return Some(value_compare);
            }
            if let Some(integer_equality) = self.try_emit_integer_equality(binary, kind) {
                return Some(integer_equality);
            }
            let mut out = cast_to_name("object", self.emit_operand(left, Some(kind), false));
            out.token(kind.to_string());
            extend_stream(
                &mut out,
                cast_to_name("object", self.emit_operand(right, Some(kind), true)),
            );
            return Some(out);
        }

        let left_type = self.type_of(left);
        let right_type = self.type_of(right);
        let enum_arithmetic = self.is_enum_like(&left_type) || self.is_enum_like(&right_type);
        if !Self::is_numeric(&binary.ty)
            && !Self::is_boolean(&binary.ty)
            && !Self::is_untyped(&binary.ty)
            && !enum_arithmetic
        {
            return None;
        }

        if matches!(op, "<" | "<=" | ">" | ">=") {
            if matches!(left_type, TypeConstraint::Float { .. })
                || matches!(right_type, TypeConstraint::Float { .. })
            {
                let float_width = if matches!(left_type, TypeConstraint::Float { width: 64, .. })
                    || matches!(right_type, TypeConstraint::Float { width: 64, .. })
                {
                    64
                } else {
                    32
                };
                let float_target = TypeConstraint::Float {
                    width: float_width,
                    evidence: binary.evidence.clone(),
                };
                let mut out = self.coerced_operand(left, &float_target);
                out.token(kind.to_string());
                extend_stream(&mut out, self.coerced_operand(right, &float_target));
                return Some(out);
            }

            let left_width = Self::integer_width(&left_type);
            let right_width = Self::integer_width(&right_type);
            let any64 = left_width == 64 || right_width == 64;
            let any64_unsigned = (left_width == 64 && Self::is_unsigned_word(&left_type))
                || (right_width == 64 && Self::is_unsigned_word(&right_type));
            let any32_unsigned = !any64
                && (Self::is_unsigned_word(&left_type) || Self::is_unsigned_word(&right_type));
            let compared = int_type(
                if any64 { 64 } else { 32 },
                if any64_unsigned || any32_unsigned {
                    Signedness::Unsigned
                } else {
                    Signedness::Signed
                },
                &binary.evidence,
            );
            let mut out = self.coerced_operand(left, &compared);
            out.token(kind.to_string());
            extend_stream(&mut out, self.coerced_operand(right, &compared));
            return Some(out);
        }

        if matches!(op, "<<" | ">>") {
            if !self.is_shift_operand_coercible(&left_type)
                || !self.is_shift_count_coercible(&right_type)
                || Self::is_boolean(&binary.ty)
            {
                return None;
            }
            let left_target = Self::shift_left_type(binary);
            let mut shifted = self.coerced_operand(left, &left_target);
            shifted.token(kind.to_string());
            extend_stream(&mut shifted, self.emit_shift_count(right));
            return Some(
                if CSharpTypeRenderer::render_name(&binary.ty)
                    == CSharpTypeRenderer::render_name(&left_target)
                {
                    shifted
                } else {
                    cast_to(&binary.ty, parenthesize_if_needed(&(shifted)))
                },
            );
        }

        if !matches!(
            op,
            "+" | "-" | "*" | "/" | "%" | "&" | "|" | "^" | "+f" | "-f" | "*f" | "/f"
        ) {
            return None;
        }

        let target = if enum_arithmetic {
            self.enum_underlying_arithmetic_type(
                &left_type,
                &right_type,
                &binary.ty,
                &binary.evidence,
            )
        } else if Self::is_boolean(&binary.ty) {
            int_type(32, Signedness::Signed, &binary.evidence)
        } else if Self::is_untyped(&binary.ty) {
            int_type(64, Signedness::Signed, &binary.evidence)
        } else {
            binary.ty.clone()
        };
        let mut expression = self.coerced_operand(left, &target);
        expression.token(kind.to_string());
        extend_stream(&mut expression, self.coerced_operand(right, &target));

        if Self::produces_boolean(op) || (enum_arithmetic && !Self::is_unsigned_word(&binary.ty)) {
            return Some(expression);
        }
        let result_type = if Self::is_untyped(&binary.ty) {
            target.clone()
        } else {
            binary.ty.clone()
        };
        let rendered = CSharpTypeRenderer::render_name(&result_type);
        if matches!(rendered.as_str(), "int" | "long" | "float" | "double")
            && rendered == CSharpTypeRenderer::render_name(&target)
        {
            return Some(expression);
        }
        Some(cast_to(&result_type, parenthesize_if_needed(&(expression))))
    }

    fn try_emit_logical_shift(&self, binary: &SemanticExpression) -> Option<TokenStream> {
        let (_, left, right) = binary_parts(binary)?;
        if !self.is_shift_operand_coercible(&self.type_of(left))
            || !self.is_shift_count_coercible(&self.type_of(right))
            || Self::is_boolean(&binary.ty)
        {
            return None;
        }
        let width = if Self::integer_width(&binary.ty) == 64
            || Self::integer_width(&self.type_of(left)) == 64
        {
            64
        } else {
            32
        };
        let unsigned = int_type(width, Signedness::Unsigned, &binary.evidence);
        let mut shifted = self.coerced_operand(left, &unsigned);
        shifted.token(">>");
        extend_stream(&mut shifted, self.emit_shift_count(right));
        if matches!(
            binary.ty,
            TypeConstraint::Integer {
                signedness: Signedness::Unsigned,
                ..
            }
        ) && Self::integer_width(&binary.ty) == width
        {
            return Some(shifted);
        }
        let shown = if matches!(binary.ty, TypeConstraint::Integer { width, .. } if width > 1) {
            binary.ty.clone()
        } else {
            int_type(width, Signedness::Signed, &binary.evidence)
        };
        Some(cast_to(&shown, parenthesize_if_needed(&(shifted))))
    }

    fn try_emit_unsigned_division(&self, binary: &SemanticExpression) -> Option<TokenStream> {
        let (op, left, right) = binary_parts(binary)?;
        if (!Self::is_numeric(&self.type_of(left)) && !Self::is_untyped(&self.type_of(left)))
            || (!Self::is_numeric(&self.type_of(right)) && !Self::is_untyped(&self.type_of(right)))
            || matches!(binary.ty, TypeConstraint::Float { .. })
            || Self::is_boolean(&binary.ty)
        {
            return None;
        }
        let width = if Self::integer_width(&self.type_of(left)) == 32
            && matches!(right.kind, SemanticExpressionKind::Constant { .. })
            && matches!(try_int64(right), Some(bits) if bits > 0 && bits <= u32::MAX as i64)
        {
            32
        } else if Self::integer_width(&binary.ty) == 64
            || Self::integer_width(&self.type_of(left)) == 64
            || Self::integer_width(&self.type_of(right)) == 64
        {
            64
        } else {
            32
        };
        let unsigned = int_type(width, Signedness::Unsigned, &binary.evidence);
        let mut divided = self.coerced_operand(left, &unsigned);
        divided.token(if op == "/u" { "/" } else { "%" });
        extend_stream(&mut divided, self.coerced_operand(right, &unsigned));
        if matches!(
            binary.ty,
            TypeConstraint::Integer {
                signedness: Signedness::Unsigned,
                ..
            }
        ) && Self::integer_width(&binary.ty) == width
        {
            return Some(divided);
        }
        let shown = if matches!(binary.ty, TypeConstraint::Integer { width, .. } if width > 1) {
            binary.ty.clone()
        } else {
            int_type(width, Signedness::Signed, &binary.evidence)
        };
        Some(cast_to(&shown, parenthesize_if_needed(&(divided))))
    }

    fn is_shift_operand_coercible(&self, ty: &TypeConstraint) -> bool {
        Self::is_numeric(ty)
            || Self::is_untyped(ty)
            || Self::is_boolean(ty)
            || self.is_enum_like(ty)
            || matches!(ty, TypeConstraint::ManagedValue { .. })
    }

    fn is_shift_count_coercible(&self, ty: &TypeConstraint) -> bool {
        Self::is_numeric(ty)
            || Self::is_untyped(ty)
            || Self::is_boolean(ty)
            || self.is_enum_like(ty)
    }

    fn shift_left_type(binary: &SemanticExpression) -> TypeConstraint {
        match &binary.ty {
            TypeConstraint::Integer {
                width, signedness, ..
            } if *width >= 64 => {
                if *width == 64 {
                    binary.ty.clone()
                } else {
                    int_type(64, *signedness, &binary.evidence)
                }
            }
            TypeConstraint::Integer {
                width, signedness, ..
            } if *width > 1 => {
                if *width >= 32 {
                    binary.ty.clone()
                } else {
                    int_type(32, *signedness, &binary.evidence)
                }
            }
            _ => int_type(32, Signedness::Signed, &binary.evidence),
        }
    }

    fn coerced_operand(
        &self,
        operand: &SemanticExpression,
        target: &TypeConstraint,
    ) -> TokenStream {
        if matches!(operand.kind, SemanticExpressionKind::Constant { .. })
            && !self.is_enum_like(&self.type_of(operand))
        {
            let typed = CSharpLiteralTyping::retpe(operand, target, self.enums_ref())
                .or_else(|| self.low_bits_literal_expr(operand, target));
            if let Some(typed) = typed {
                return self.emit_operand(&typed, Some("cast"), false);
            }
        }
        CSharpCoercion::apply(
            self.emit_operand(operand, Some("cast"), false),
            &self.written_type(operand),
            &target.clone(),
        )
    }

    fn written_type(&self, operand: &SemanticExpression) -> TypeConstraint {
        let viewed = self.type_of(operand);
        if matches!(viewed, TypeConstraint::Integer { .. }) && !self.is_enum_like(&viewed) {
            if let Some(declared) = self.declared_type(operand) {
                if self.is_enum_like(&declared) {
                    return declared;
                }
            }
        }
        viewed
    }

    fn enum_underlying_arithmetic_type(
        &self,
        left: &TypeConstraint,
        right: &TypeConstraint,
        result_type: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> TypeConstraint {
        let try_underlying = |ty: &TypeConstraint| -> Option<(i32, bool)> {
            match ty {
                TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                    TypeConstraint::Integer {
                        width, signedness, ..
                    } => Some((*width, *signedness != Signedness::Unsigned)),
                    _ => None,
                },
                TypeConstraint::ManagedValue { ty: key, .. } => self
                    .enums_ref()
                    .and_then(|e| {
                        if e.is_enum(key) {
                            e.underlying(key)
                                .or_else(|| e.underlying(&key.definition()))
                        } else {
                            None
                        }
                    })
                    .map(|u| u),
                TypeConstraint::ManagedReference { ty: Some(key), .. } => self
                    .enums_ref()
                    .and_then(|e| {
                        if e.is_enum(key) {
                            e.underlying(key)
                                .or_else(|| e.underlying(&key.definition()))
                        } else {
                            None
                        }
                    })
                    .map(|u| u),
                _ => None,
            }
        };
        let underlying = try_underlying(left)
            .or_else(|| try_underlying(right))
            .or_else(|| try_underlying(result_type));
        if let Some((width, signed)) = underlying {
            if width >= 64 {
                return int_type(
                    64,
                    if signed {
                        Signedness::Signed
                    } else {
                        Signedness::Unsigned
                    },
                    evidence,
                );
            }
            if width == 32 && !signed {
                return int_type(32, Signedness::Unsigned, evidence);
            }
        }
        int_type(32, Signedness::Signed, evidence)
    }

    fn narrow_wide_operand(
        operand: &SemanticExpression,
        word: &TypeConstraint,
    ) -> SemanticExpression {
        if matches!(operand.kind, SemanticExpressionKind::Constant { .. })
            && matches!(operand.ty, TypeConstraint::Integer { .. })
            && is_plain_int_const_value(const_value_of(operand).unwrap())
        {
            if let Some(bits) = try_int64(operand) {
                let signed = !matches!(
                    word,
                    TypeConstraint::Integer {
                        signedness: Signedness::Unsigned,
                        ..
                    }
                );
                let low = SemanticConstants::low_bits(bits, 32, signed);
                if low != bits {
                    return make_constant(
                        if signed {
                            ConstValue::I32(low as i32)
                        } else {
                            ConstValue::U32(low as u32)
                        },
                        word.clone(),
                        &operand.evidence,
                    );
                }
            }
            return operand.clone();
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &operand.kind
        {
            if SemanticSubstitution::is_select(name.as_ref())
                && arguments.len() == 3
                && matches!(arguments[1].kind, SemanticExpressionKind::Constant { .. })
                && matches!(arguments[2].kind, SemanticExpressionKind::Constant { .. })
                && matches!(operand.ty, TypeConstraint::Integer { .. })
            {
                let mut cloned = operand.clone();
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    arguments: args, ..
                } = &mut cloned.kind
                {
                    *args = Arc::from(vec![
                        arguments[0].clone(),
                        Self::narrow_wide_operand(&arguments[1], word),
                        Self::narrow_wide_operand(&arguments[2], word),
                    ]);
                }
                cloned.ty = word.clone();
                return cloned;
            }
        }
        operand.clone()
    }

    /// C# `LowBitsLiteral` (internal static; returns the low-bits constant).
    pub(crate) fn low_bits_literal_expr(
        &self,
        constant: &SemanticExpression,
        target: &TypeConstraint,
    ) -> Option<SemanticExpression> {
        let TypeConstraint::Integer {
            width,
            signedness,
            is_character: false,
            ..
        } = target
        else {
            return None;
        };
        if !matches!(*width, 8 | 16 | 32) {
            return None;
        }
        let value = const_value_of(constant)?;
        if matches!(
            value,
            ConstValue::Null
                | ConstValue::Bool(_)
                | ConstValue::Char(_)
                | ConstValue::F32(_)
                | ConstValue::F64(_)
                | ConstValue::Str(_)
        ) {
            return None;
        }
        let raw = try_int64(constant)?;
        let signed = *signedness != Signedness::Unsigned;
        let low = SemanticConstants::low_bits(raw, *width, signed);
        Some(make_constant(
            match width {
                8 if signed => ConstValue::I8(low as i8),
                8 => ConstValue::U8(low as u8),
                16 if signed => ConstValue::I16(low as i16),
                16 => ConstValue::U16(low as u16),
                _ if signed => ConstValue::I32(low as i32),
                _ => ConstValue::U32(low as u32),
            },
            target.clone(),
            &constant.evidence,
        ))
    }

    fn promotable(left: &TypeConstraint, right: &TypeConstraint) -> bool {
        Self::is_numeric(left)
            && Self::is_numeric(right)
            && !(Self::is_unsigned64(left) ^ Self::is_unsigned64(right))
    }

    fn is_unsigned64(ty: &TypeConstraint) -> bool {
        matches!(
            ty,
            TypeConstraint::Integer {
                width: 64,
                signedness: Signedness::Unsigned,
                ..
            }
        )
    }

    fn is_managed_nameable(ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::ManagedValue { ty: key, .. } => {
                CSharpTypeRenderer::is_direct_type_name(key)
            }
            TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                CSharpTypeRenderer::is_direct_type_name(key)
            }
            _ => false,
        }
    }

    fn is_comparable_value_type(ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::ManagedValue { ty: key, .. } => {
                key.namespace.as_ref() != "System" && key.namespace.as_ref() != "UnityEngine"
            }
            _ => false,
        }
    }

    fn can_emit_unary_directly(&self, unary: &SemanticExpression) -> bool {
        let (_, operand) = unary_parts(unary).unwrap();
        let operand_ty = if matches!(
            self.type_of(operand),
            TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
        ) {
            operand.ty.clone()
        } else {
            self.type_of(operand)
        };
        match unary_parts(unary).unwrap().0 {
            "!" => Self::is_boolean(&operand_ty),
            "~" => matches!(operand_ty, TypeConstraint::Integer { width, .. } if width > 1),
            "+" | "-" => {
                Self::is_numeric(&operand_ty)
                    && !matches!(
                        operand_ty,
                        TypeConstraint::Integer {
                            width: 64,
                            signedness: Signedness::Unsigned,
                            ..
                        }
                    )
            }
            _ => false,
        }
    }

    fn try_emit_boolean_test(&self, binary: &SemanticExpression) -> Option<TokenStream> {
        let (op, left, right) = binary_parts(binary)?;
        if !matches!(right.kind, SemanticExpressionKind::Constant { .. }) {
            return None;
        }
        let constant = const_value_of(right)?.clone();
        let mut operand_expr = (**left).clone();
        if let Some((mask_op, mask_left, mask_right)) = binary_parts(left) {
            if mask_op == "&" && matches!(mask_right.kind, SemanticExpressionKind::Constant { .. })
            {
                if let Some(mask_value) = const_value_of(mask_right) {
                    if Self::is_integer_value(mask_value, 1) {
                        operand_expr = (**mask_left).clone();
                    }
                }
            }
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &operand_expr.kind
        {
            if name.as_ref() == "ssa.select"
                && arguments.len() == 3
                && is_literal_expr(&arguments[1], 1)
                && is_literal_expr(&arguments[2], 0)
            {
                operand_expr = arguments[0].clone();
            }
        }
        if !Self::is_boolean(&self.type_of(&operand_expr)) && !self.is_boolean_valued(&operand_expr)
        {
            match Self::try_peel_boolean_conversion(&operand_expr, binary) {
                Some(peeled) => operand_expr = peeled,
                None => return None,
            }
        }
        let zero = Self::is_integer_value(&constant, 0);
        let one = Self::is_integer_value(&constant, 1);
        let truth = match (op, zero, one) {
            ("!=", true, _) | ("==", _, true) => Some(true),
            ("==", true, _) | ("!=", _, true) => Some(false),
            _ => None,
        };
        match truth {
            Some(true) => Some(self.emit(&operand_expr)),
            Some(false) => Some(prefix_tokens(
                "!",
                self.emit_operand(&operand_expr, Some("!"), false),
            )),
            None => None,
        }
    }

    fn is_integer_value(value: &ConstValue, expected: i64) -> bool {
        match value {
            ConstValue::Bool(truth) => (*truth as i64) == expected,
            _ => try_int64_value(value) == Some(expected),
        }
    }

    fn try_emit_boolean_invert(&self, binary: &SemanticExpression) -> Option<TokenStream> {
        let (op, left, right) = binary_parts(binary)?;
        if op != "&" {
            return None;
        }
        let flag = self
            .try_one_and_not_boolean(left, right)
            .or_else(|| self.try_one_and_not_boolean(right, left))?;
        Some(prefix_tokens(
            "!",
            self.emit_operand(flag, Some("!"), false),
        ))
    }

    fn try_one_and_not_boolean<'a>(
        &self,
        maybe_one: &'a SemanticExpression,
        maybe_not: &'a SemanticExpression,
    ) -> Option<&'a SemanticExpression> {
        if !Self::is_constant_one(maybe_one) {
            return None;
        }
        let (op, inner) = unary_parts(maybe_not)?;
        if op != "~" {
            return None;
        }
        if !Self::is_boolean(&self.type_of(inner)) && !self.is_boolean_valued(inner) {
            return None;
        }
        Some(inner.as_ref())
    }

    fn is_constant_one(expression: &SemanticExpression) -> bool {
        match const_value_of(expression) {
            Some(value) => Self::is_integer_value(value, 1),
            None => false,
        }
    }

    fn promotes_to_non_negative_int(ty: &TypeConstraint) -> bool {
        CSharpTypeRenderer::is_character(ty)
            || matches!(ty, TypeConstraint::Integer { width, .. } if *width > 0 && *width <= 16)
            || (!Self::is_unsigned_word(ty) && Self::is_numeric(ty))
    }

    fn integer_width(ty: &TypeConstraint) -> i32 {
        match ty {
            TypeConstraint::Integer { width, .. } if *width > 1 => *width,
            _ => 0,
        }
    }

    fn align_enum_bitwise(&self, binary: &SemanticExpression) -> SemanticExpression {
        let Some((op, _, _)) = binary_parts(binary) else {
            return binary.clone();
        };
        if !matches!(op, "&" | "|" | "^") {
            return binary.clone();
        }
        let (_, left, right) = binary_parts(binary).unwrap();
        if self.is_member_of(right, &self.type_of(left)) {
            let left_ty = self.type_of(left);
            let mut new_right = (**right).clone();
            new_right.ty = left_ty.clone();
            return binary_with(binary, None, None, Some(new_right), Some(left_ty));
        }
        if self.is_member_of(left, &self.type_of(right)) {
            let right_ty = self.type_of(right);
            let mut new_left = (**left).clone();
            new_left.ty = right_ty.clone();
            return binary_with(binary, None, Some(new_left), None, Some(right_ty));
        }
        binary.clone()
    }

    fn align_enum_bitwise_expr(&self, expression: &SemanticExpression) -> SemanticExpression {
        if matches!(expression.kind, SemanticExpressionKind::Binary { .. }) {
            self.align_enum_bitwise(expression)
        } else {
            expression.clone()
        }
    }

    fn is_enum_bitwise(&self, expression: &SemanticExpression) -> bool {
        let Some((op, left, right)) = binary_parts(expression) else {
            return false;
        };
        if !matches!(op, "&" | "|" | "^") {
            return false;
        }
        let (Some(key), Some(left_key), Some(right_key)) = (
            self.enum_key(&expression.ty),
            self.enum_key(&self.type_of(left)),
            self.enum_key(&self.type_of(right)),
        ) else {
            return false;
        };
        TypeKey::same_definition(&key, &left_key) && TypeKey::same_definition(&key, &right_key)
    }

    fn is_member_of(&self, operand: &SemanticExpression, ty: &TypeConstraint) -> bool {
        if !matches!(operand.kind, SemanticExpressionKind::Constant { .. })
            || !self.is_enum_like(ty)
        {
            return false;
        }
        let Some(key) = self.enum_key(ty) else {
            return false;
        };
        let Some(value) = try_int64(operand) else {
            return false;
        };
        self.enums_ref()
            .map(|e| e.try_name(&key, value as u64).is_some())
            .unwrap_or(false)
    }

    fn align_enum_comparison(&self, binary: &SemanticExpression) -> SemanticExpression {
        let Some((op, _, _)) = binary_parts(binary) else {
            return binary.clone();
        };
        if !matches!(op, "==" | "!=" | "<" | "<=" | ">" | ">=") {
            return binary.clone();
        }
        let mut current = binary.clone();
        {
            let left_new = binary_parts(&current).and_then(|(_, left, _)| {
                if matches!(left.kind, SemanticExpressionKind::Binary { .. }) {
                    Some(self.align_bitwise_literal(left))
                } else {
                    None
                }
            });
            if let Some(new_left) = left_new {
                current = binary_with(&current, None, Some(new_left), None, None);
            }
        }
        {
            let right_new = binary_parts(&current).and_then(|(_, _, right)| {
                if matches!(right.kind, SemanticExpressionKind::Binary { .. }) {
                    Some(self.align_bitwise_literal(right))
                } else {
                    None
                }
            });
            if let Some(new_right) = right_new {
                current = binary_with(&current, None, None, Some(new_right), None);
            }
        }
        let peel_chain = |emitter: &Self, expr: &SemanticExpression| -> SemanticExpression {
            let mut value = expr.clone();
            if let Some(peeled) = emitter.peel_enum_value_field(&value) {
                value = peeled;
            }
            if let Some(peeled) = emitter.peel_enum_mask(&value) {
                value = peeled;
            }
            if let Some(peeled) = emitter.peel_enum_register_width(&value) {
                value = peeled;
            }
            value
        };
        {
            let (_, left, right) = binary_parts(&current).unwrap();
            let new_left = peel_chain(self, left);
            let new_right = peel_chain(self, right);
            current = binary_with(&current, None, Some(new_left), Some(new_right), None);
        }
        {
            let (_, left, right) = binary_parts(&current).unwrap();
            let right_clone = (**right).clone();
            let left_clone = (**left).clone();
            let new_left = self
                .peel_enum_conversion(left, &right_clone)
                .unwrap_or_else(|| left_clone);
            let new_right = self
                .peel_enum_conversion(right, &new_left)
                .unwrap_or_else(|| right_clone);
            current = binary_with(&current, None, Some(new_left), Some(new_right), None);
        }

        let (op_now, left, right) = binary_parts(&current).unwrap();
        let op_now = op_now.to_string();
        if self.is_enum_like(&left.ty)
            && matches!(right.kind, SemanticExpressionKind::Constant { .. })
            && (!matches!(left.kind, SemanticExpressionKind::Binary { .. })
                || self.is_enum_bitwise(left))
        {
            let mut new_right = (**right).clone();
            new_right.evidence = new_right.evidence.union(&left.ty.evidence());
            new_right.ty = left.ty.clone();
            return binary_with(&current, None, None, Some(new_right), None);
        }
        if self.is_enum_like(&right.ty)
            && matches!(left.kind, SemanticExpressionKind::Constant { .. })
            && (!matches!(right.kind, SemanticExpressionKind::Binary { .. })
                || self.is_enum_bitwise(right))
        {
            let mut new_left = (**left).clone();
            new_left.evidence = new_left.evidence.union(&right.ty.evidence());
            new_left.ty = right.ty.clone();
            return binary_with(&current, None, Some(new_left), None, None);
        }

        if matches!(op_now.as_str(), "==" | "!=") {
            if self.is_enum_like(&left.ty)
                && !matches!(left.kind, SemanticExpressionKind::Binary { .. })
            {
                if let Some(right_arms) = Self::enum_arms(right, &left.ty) {
                    return binary_with(&current, None, None, Some(right_arms), None);
                }
            }
            if self.is_enum_like(&right.ty)
                && !matches!(right.kind, SemanticExpressionKind::Binary { .. })
            {
                if let Some(left_arms) = Self::enum_arms(left, &right.ty) {
                    return binary_with(&current, None, Some(left_arms), None, None);
                }
            }
        }
        current
    }

    fn peel_enum_mask(&self, expression: &SemanticExpression) -> Option<SemanticExpression> {
        let (op, inner, mask) = binary_parts(expression)?;
        if op != "&" || !matches!(mask.kind, SemanticExpressionKind::Constant { .. }) {
            return None;
        }
        let TypeConstraint::Enum { underlying, .. } = self.type_of(inner) else {
            return None;
        };
        let TypeConstraint::Integer {
            signedness: Signedness::Unsigned,
            width,
            ..
        } = underlying.as_ref()
        else {
            return None;
        };
        if !matches!(*width, 2..=63) {
            return None;
        }
        if try_int64(mask)
            .map(|bits| (bits as u64) == (1u64 << width) - 1)
            .unwrap_or(false)
        {
            Some((**inner).clone())
        } else {
            None
        }
    }

    fn enum_arms(
        expression: &SemanticExpression,
        ty: &TypeConstraint,
    ) -> Option<SemanticExpression> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if !SemanticSubstitution::is_select(name.as_ref()) || arguments.len() != 3 {
            return None;
        }
        let (when_true, when_false) = (&arguments[1], &arguments[2]);
        if !matches!(when_true.kind, SemanticExpressionKind::Constant { .. })
            || !matches!(when_false.kind, SemanticExpressionKind::Constant { .. })
            || try_int64(when_true).is_none()
            || try_int64(when_false).is_none()
        {
            return None;
        }
        let retype = |arm: &SemanticExpression| -> SemanticExpression {
            let mut cloned = arm.clone();
            cloned.evidence = cloned.evidence.union(&ty.evidence());
            cloned.ty = ty.clone();
            cloned
        };
        let mut result = expression.clone();
        result.ty = ty.clone();
        if let SemanticExpressionKind::RuntimeIntrinsic {
            arguments: args, ..
        } = &mut result.kind
        {
            *args = Arc::from(vec![
                arguments[0].clone(),
                retype(when_true),
                retype(when_false),
            ]);
        }
        Some(result)
    }

    fn peel_enum_value_field(&self, expression: &SemanticExpression) -> Option<SemanticExpression> {
        if let SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            is_static: false,
        } = &expression.kind
        {
            if key.name.as_ref() == "value__" && self.is_enum_like(&self.type_of(receiver)) {
                return Some((**receiver).clone());
            }
        }
        None
    }

    fn peel_enum_register_width(
        &self,
        expression: &SemanticExpression,
    ) -> Option<SemanticExpression> {
        let (op, inner) = unary_parts(expression)?;
        if !matches!(op, "truncate" | "zero_extend" | "sign_extend") {
            return None;
        }
        let TypeConstraint::Integer {
            width: target_width,
            ..
        } = &expression.ty
        else {
            return None;
        };
        let enum_key = self.enum_key(&self.type_of(inner))?;
        let (underlying_width, signed): (i32, Option<bool>) = match self.type_of(inner) {
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer {
                    width, signedness, ..
                } => (
                    *width,
                    match signedness {
                        Signedness::Signed => Some(true),
                        Signedness::Unsigned => Some(false),
                        Signedness::Unknown => None,
                    },
                ),
                _ => (32, None),
            },
            _ => match self.enums_ref().and_then(|e| e.underlying(&enum_key)) {
                Some((width, signed_flag)) => (width, Some(signed_flag)),
                None => (32, None),
            },
        };
        if *target_width < underlying_width {
            return None;
        }
        if op == "zero_extend" && signed == Some(true) {
            return None;
        }
        if op == "sign_extend" && signed == Some(false) {
            return None;
        }
        Some((**inner).clone())
    }

    fn peel_enum_conversion(
        &self,
        expression: &SemanticExpression,
        other: &SemanticExpression,
    ) -> Option<SemanticExpression> {
        let (op, inner) = unary_parts(expression)?;
        if !matches!(
            op,
            "truncate" | "zero_extend" | "sign_extend" | "int_convert" | "cast"
        ) {
            return None;
        }
        let inner_key = self.enum_key(&self.type_of(inner))?;
        let other_key = self.enum_key(&self.type_of(other))?;
        if TypeKey::same_definition(&inner_key, &other_key) {
            Some((**inner).clone())
        } else {
            None
        }
    }

    fn is_identity_property(&self, property: &str, receiver: &SemanticExpression) -> bool {
        if property != "transform" {
            return false;
        }
        let ty = self.type_of(receiver);
        match &ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. }
            | TypeConstraint::ManagedValue { ty: key, .. } => {
                key.namespace.as_ref() == "UnityEngine" && key.name.as_ref() == "Transform"
            }
            _ => false,
        }
    }

    fn try_peel_declared_implicit(
        &self,
        value: &SemanticExpression,
        declared: &TypeConstraint,
    ) -> Option<SemanticExpression> {
        if let Some(enum_value) = self.try_peel_lossless_enum_round_trip(value, declared) {
            return Some(enum_value);
        }
        let mut current = value.clone();
        let mut changed = false;
        loop {
            let Some((op, inner)) = unary_parts(&current) else {
                break;
            };
            if !matches!(
                op,
                "float_convert"
                    | "int_convert"
                    | "uint_convert"
                    | "cast"
                    | "sign_extend"
                    | "zero_extend"
            ) {
                break;
            }
            let conversion = current.clone();
            let inner_clone = (**inner).clone();
            let peelable = (Self::accepts_declared_implicit(&self.type_of(&inner_clone), declared)
                && self.keeps_value(&conversion))
                || self.is_user_implicit_to(&inner_clone, declared).is_some();
            if !peelable {
                break;
            }
            current = inner_clone;
            changed = true;
        }
        if let Some(converted) = self.is_user_implicit_to(&current, declared) {
            current = converted;
            changed = true;
        }
        if changed { Some(current) } else { None }
    }

    pub fn try_peel_lossless_enum_round_trip(
        &self,
        value: &SemanticExpression,
        target: &TypeConstraint,
    ) -> Option<SemanticExpression> {
        let mut current = value.clone();
        let mut min_width = i32::MAX;
        let mut steps = 0;
        loop {
            let Some((op, inner)) = unary_parts(&current) else {
                break;
            };
            if !matches!(op, "zero_extend" | "sign_extend" | "truncate" | "cast") {
                break;
            }
            let TypeConstraint::Integer { width, .. } = &current.ty else {
                break;
            };
            min_width = i32::min(min_width, *width);
            current = (**inner).clone();
            steps += 1;
        }
        if steps == 0 {
            return None;
        }
        let inner_type = self.type_of(&current);
        let underlying_width: Option<i32> = match &inner_type {
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } => Some(*width),
                _ => None,
            },
            TypeConstraint::ManagedValue { ty: key, .. } => self
                .enums_ref()
                .and_then(|e| {
                    e.underlying(key)
                        .or_else(|| e.underlying(&key.definition()))
                })
                .map(|(width, _)| width),
            _ => None,
        };
        let bits = underlying_width?;
        if min_width < bits {
            return None;
        }
        if CSharpTypeRenderer::render_name(&inner_type) == CSharpTypeRenderer::render_name(target) {
            return Some(current);
        }
        if let (Some(source_key), Some(target_key)) =
            (type_key_of(&inner_type), type_key_of(target))
        {
            if TypeKey::same_definition(&source_key, &target_key) {
                return Some(current);
            }
        }
        None
    }

    fn is_user_implicit_to(
        &self,
        expression: &SemanticExpression,
        declared: &TypeConstraint,
    ) -> Option<SemanticExpression> {
        let SemanticExpressionKind::Call {
            method: Some(method),
            display_name,
            arguments,
            ..
        } = &expression.kind
        else {
            return None;
        };
        if display_name.as_ref() != "op_Implicit"
            || method.name.as_ref() != "op_Implicit"
            || arguments.len() != 1
        {
            return None;
        }
        if !Self::accepts_declared_implicit(&self.type_of(expression), declared) {
            return None;
        }
        if !self.can_peel_implicit_conversion(expression, &arguments[0]) {
            return None;
        }
        Some(Self::as_operator_operand_with_type_of(
            &arguments[0],
            expression,
            self.enums_ref(),
            Some(&|e: &SemanticExpression| self.type_of(e)),
        ))
    }

    fn as_enum_operand(
        converted: &SemanticExpression,
        declared: &TypeConstraint,
        enums: Option<&dyn IEnumMemberNamer>,
    ) -> SemanticExpression {
        fn member(
            value: &SemanticExpression,
            declared: &TypeConstraint,
            enums: Option<&dyn IEnumMemberNamer>,
        ) -> SemanticExpression {
            if matches!(value.kind, SemanticExpressionKind::Constant { .. }) {
                if let Some(named) = CSharpLiteralTyping::retpe(value, declared, enums) {
                    return named;
                }
            }
            make_unary("cast", value.clone(), declared.clone(), &value.evidence)
        }
        if Self::is_boolean(&converted.ty)
            && !matches!(converted.kind, SemanticExpressionKind::Constant { .. })
        {
            return SemanticExpression::new(
                SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: Arc::from("ssa.select"),
                    arguments: Arc::from(vec![
                        converted.clone(),
                        make_constant(ConstValue::I64(1), declared.clone(), &converted.evidence),
                        make_constant(ConstValue::I64(0), declared.clone(), &converted.evidence),
                    ]),
                    access: None,
                    is_slot_address: false,
                    access_width: 0,
                    structure_return: None,
                    calls_resolved_method: false,
                    float_registers: Arc::from(Vec::new()),
                    argument_registers: Arc::from(Vec::new()),
                    usage_method: None,
                    usage_field: None,
                },
                declared.clone(),
                converted.evidence.clone(),
            );
        }
        if let Some((_, _, _)) = binary_parts(converted) {
            if let Some(chosen) = Self::two_valued(converted) {
                if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &chosen.kind {
                    if arguments.len() == 3 {
                        let mut result = chosen.clone();
                        result.ty = declared.clone();
                        if let SemanticExpressionKind::RuntimeIntrinsic {
                            arguments: args, ..
                        } = &mut result.kind
                        {
                            *args = Arc::from(vec![
                                arguments[0].clone(),
                                member(&arguments[1], declared, enums),
                                member(&arguments[2], declared, enums),
                            ]);
                        }
                        return result;
                    }
                }
            }
        }
        if matches!(converted.kind, SemanticExpressionKind::Constant { .. })
            || CSharpTypeRenderer::render_name(&converted.ty)
                != CSharpTypeRenderer::render_name(declared)
        {
            member(converted, declared, enums)
        } else {
            converted.clone()
        }
    }

    pub fn as_operator_operand(
        converted: &SemanticExpression,
        conversion: &SemanticExpression,
        enums: Option<&dyn IEnumMemberNamer>,
    ) -> SemanticExpression {
        Self::as_operator_operand_with_type_of(converted, conversion, enums, None)
    }

    pub fn as_operator_operand_with_type_of(
        converted: &SemanticExpression,
        conversion: &SemanticExpression,
        enums: Option<&dyn IEnumMemberNamer>,
        type_of: Option<&dyn Fn(&SemanticExpression) -> TypeConstraint>,
    ) -> SemanticExpression {
        let SemanticExpressionKind::Call {
            parameter_types, ..
        } = &conversion.kind
        else {
            return converted.clone();
        };
        if !parameter_types.is_empty() {
            let declared = &parameter_types[0];
            if CSharpLiteralTyping::is_enum_target(declared, enums) {
                return Self::as_enum_operand(converted, declared, enums);
            }
        }
        if parameter_types.is_empty()
            || (!matches!(parameter_types[0], TypeConstraint::Integer { width, .. } if width > 1)
                && !matches!(parameter_types[0], TypeConstraint::Float { .. }))
        {
            return converted.clone();
        }
        let numeric = &parameter_types[0];
        let actual_type = type_of
            .map(|f| f(converted))
            .unwrap_or_else(|| converted.ty.clone());
        if Self::is_boolean(&actual_type) {
            return SemanticExpression::new(
                SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: Arc::from("ssa.select"),
                    arguments: Arc::from(vec![
                        converted.clone(),
                        make_constant(ConstValue::I64(1), numeric.clone(), &converted.evidence),
                        make_constant(ConstValue::I64(0), numeric.clone(), &converted.evidence),
                    ]),
                    access: None,
                    is_slot_address: false,
                    access_width: 0,
                    structure_return: None,
                    calls_resolved_method: false,
                    float_registers: Arc::from(Vec::new()),
                    argument_registers: Arc::from(Vec::new()),
                    usage_method: None,
                    usage_field: None,
                },
                numeric.clone(),
                converted.evidence.clone(),
            );
        }
        if matches!(converted.kind, SemanticExpressionKind::Constant { .. })
            && matches!(
                numeric,
                TypeConstraint::Integer {
                    width: 64,
                    signedness: Signedness::Signed,
                    ..
                }
            )
        {
            if let Some(plain) = CSharpLiteralTyping::in_long_context(converted) {
                return plain;
            }
        }
        if matches!(actual_type, TypeConstraint::Enum { .. }) {
            return make_unary(
                "cast",
                converted.clone(),
                numeric.clone(),
                &converted.evidence,
            );
        }

        // ECMA-334 §10.5.3：用户定义 op_Implicit(P) 仅当实参静态类型存在到 P 的标准隐式转换时才能直接隐式触发。
        // ARM64 ABI 常对 int 局部分配 32→64 零扩展（如 `(uint)instanceId` 交给 `InstanceId.op_Implicit(int)`），
        // 直接剥离 op_Implicit 会留下 CS1503（cannot convert from 'uint' to 'InstanceId'）。
        let from_name = CSharpTypeRenderer::render_name(&actual_type);
        let to_name = CSharpTypeRenderer::render_name(numeric);
        if CSharpCoercion::is_numeric_name(&from_name)
            && CSharpCoercion::is_numeric_name(&to_name)
            && from_name != to_name
            && !CSharpCoercion::is_implicit_numeric(&from_name, &to_name)
        {
            if let SemanticExpressionKind::Unary { operator, operand } = &converted.kind {
                if matches!(
                    operator.as_ref(),
                    "zero_extend" | "sign_extend" | "cast" | "int_convert" | "uint_convert"
                ) {
                    let inner_type = type_of
                        .map(|f| f(operand))
                        .unwrap_or_else(|| operand.ty.clone());
                    let inner_name = CSharpTypeRenderer::render_name(&inner_type);
                    if inner_name == to_name
                        || (CSharpCoercion::is_numeric_name(&inner_name)
                            && CSharpCoercion::is_implicit_numeric(&inner_name, &to_name))
                    {
                        return (**operand).clone();
                    }
                }
            }

            return make_unary(
                "cast",
                converted.clone(),
                numeric.clone(),
                &converted.evidence,
            );
        }

        converted.clone()
    }

    fn keeps_value(&self, conversion: &SemanticExpression) -> bool {
        let Some((_, operand)) = unary_parts(conversion) else {
            return true;
        };
        let source = self.type_of(operand);
        let target = self.type_of(conversion);
        let from = CSharpTypeRenderer::render_name(&source);
        let to = CSharpTypeRenderer::render_name(&target);
        if !CSharpCoercion::is_numeric_name(&to)
            || (!CSharpCoercion::is_numeric_name(&from)
                && !matches!(source, TypeConstraint::Enum { .. }))
        {
            return true;
        }
        from == to
            || (CSharpCoercion::is_numeric_name(&from)
                && CSharpCoercion::is_implicit_numeric(&from, &to))
            || (matches!(&source, TypeConstraint::Enum { underlying, .. } if matches!(underlying.as_ref(), TypeConstraint::Integer { .. }))
                && matches!(&target, TypeConstraint::Integer { width, .. } if *width >= Self::view_width(&source)))
    }

    fn accepts_declared_implicit(source: &TypeConstraint, target: &TypeConstraint) -> bool {
        let from = CSharpTypeRenderer::render_name(source);
        let to = CSharpTypeRenderer::render_name(target);
        from == to
            || (CSharpCoercion::is_numeric_name(&from)
                && CSharpCoercion::is_numeric_name(&to)
                && CSharpCoercion::is_implicit_numeric(&from, &to))
    }

    fn is_object_declared(ty: &TypeConstraint) -> bool {
        let name = CSharpTypeRenderer::render_name(ty);
        name == "object"
            || name == "Object"
            || matches!(
                ty,
                TypeConstraint::ManagedReference { ty: Some(key), .. }
                    if key.namespace.as_ref() == "System" && key.name.as_ref() == "Object"
            )
    }

    fn try_peel_implicit_numeric(expression: &SemanticExpression) -> Option<SemanticExpression> {
        let SemanticExpressionKind::Call {
            method: Some(method),
            display_name,
            arguments,
            ..
        } = &expression.kind
        else {
            return None;
        };
        if display_name.as_ref() != "op_Implicit"
            || method.name.as_ref() != "op_Implicit"
            || arguments.len() != 1
            || !Self::is_numeric(&expression.ty)
        {
            return None;
        }
        Some(arguments[0].clone())
    }

    fn can_compare_value_to_numeric(
        &self,
        value_type: &TypeConstraint,
        numeric_type: &TypeConstraint,
    ) -> bool {
        if !Self::is_numeric(numeric_type) {
            return false;
        }
        let TypeConstraint::ManagedValue { ty: value_key, .. } = value_type else {
            return false;
        };
        if !Self::is_comparable_value_type(value_type) {
            return false;
        }
        let has_metadata = self.parameter_defaults.is_some()
            || CSharpCoercion::has_user_numeric_conversion(value_key).is_some();
        if !has_metadata {
            return true;
        }
        if self.has_explicit_or_implicit_user_conversion(value_type, numeric_type) {
            return true;
        }
        false
    }

    fn has_explicit_or_implicit_user_conversion(
        &self,
        source: &TypeConstraint,
        target: &TypeConstraint,
    ) -> bool {
        if self.sig_has_implicit_conversion(source, target) {
            return true;
        }
        if let TypeConstraint::ManagedValue { ty: source_value, .. } = source {
            if CSharpCoercion::has_user_numeric_conversion(source_value) == Some(true)
                && Self::is_numeric(target)
            {
                return true;
            }
        }
        false
    }

    fn is_vector3_to_vector2(source: &TypeConstraint, target: &TypeConstraint) -> bool {
        matches!(
            source,
            TypeConstraint::ManagedValue { ty: key, .. }
                if key.namespace.as_ref() == "UnityEngine" && key.name.as_ref() == "Vector3"
        ) && matches!(
            target,
            TypeConstraint::ManagedValue { ty: key, .. }
                if key.namespace.as_ref() == "UnityEngine" && key.name.as_ref() == "Vector2"
        )
    }

    fn emit_comparable(
        &self,
        operand: &SemanticExpression,
        other: &SemanticExpression,
        kind: &str,
        is_right: bool,
    ) -> TokenStream {
        let ty = self.type_of(operand);
        let counterpart = self.type_of(other);

        if matches!(kind, "==" | "!=")
            && CSharpTypeRenderer::render_name(&counterpart) == "object"
            && CSharpTypeRenderer::render_name(&ty) == "object"
        {
            if let Some((uop, boxed)) = unary_parts(operand) {
                if uop == "cast"
                    && matches!(boxed.kind, SemanticExpressionKind::Constant { .. })
                    && matches!(boxed.ty, TypeConstraint::Integer { width, .. } if width <= 32)
                {
                    let int_literal =
                        with_const_type(&boxed, int_type(32, Signedness::Signed, &boxed.evidence));
                    return cast_to_name("object", parenthesize_if_needed(&(self.emit(&int_literal))));
                }
            }
        }

        if let Some(peeled) = Self::try_peel_implicit_numeric(operand) {
            let other_peeled = Self::try_peel_implicit_numeric(other).is_some();
            if Self::is_numeric(&counterpart) || other_peeled {
                return self.emit_operand(&peeled, Some(kind), is_right);
            }
        }

        let same_enum = match (self.enum_key(&ty), self.enum_key(&counterpart)) {
            (Some(a), Some(b)) => TypeKey::same_definition(&a, &b),
            _ => false,
        };
        if Self::is_comparable_value_type(&ty)
            && Self::is_numeric(&counterpart)
            && !same_enum
            && self.can_compare_value_to_numeric(&ty, &counterpart)
        {
            return cast_to(&counterpart, parenthesize_if_needed(&(self.emit(operand))));
        }

        if let Some((uop, converted)) = unary_parts(operand) {
            if matches!(uop, "float_convert" | "cast")
                && matches!(operand.ty, TypeConstraint::Float { .. })
                && matches!(self.type_of(converted), TypeConstraint::Integer { .. })
                && matches!(counterpart, TypeConstraint::Float { .. })
            {
                let other_is_int_conversion = match unary_parts(other) {
                    Some((oop, oconverted)) => {
                        matches!(oop, "float_convert" | "cast")
                            && matches!(self.type_of(oconverted), TypeConstraint::Integer { .. })
                    }
                    None => false,
                };
                if !other_is_int_conversion {
                    let saved = self.promoted_conversion.lock().unwrap().clone();
                    *self.promoted_conversion.lock().unwrap() = Some(operand.clone());
                    let result = self.emit_operand(operand, Some(kind), is_right);
                    *self.promoted_conversion.lock().unwrap() = saved;
                    return result;
                }
            }
        }

        self.emit_operand(operand, Some(kind), is_right)
    }

    fn emit_call(&self, call: &SemanticExpression) -> TokenStream {
        let folded =
            MethodInfoCallFolding::without_compiler_hidden_method_info(Arc::new(call.clone()));
        let base_call = folded.as_ref();
        let raw_receiver = match &base_call.kind {
            SemanticExpressionKind::Call { receiver, .. } => receiver.as_ref(),
            _ => None,
        };
        let call_with_peeled_receiver;
        let call: &SemanticExpression = if let Some(raw_receiver) = raw_receiver {
            let peeled = self.unwrap_typed_pointer_receiver(raw_receiver);
            if !StructuralEquality::equal_expression(&peeled, raw_receiver) {
                let mut rebuilt = base_call.clone();
                if let SemanticExpressionKind::Call {
                    receiver: receiver_slot,
                    ..
                } = &mut rebuilt.kind
                {
                    *receiver_slot = Some(Arc::new(peeled));
                }
                call_with_peeled_receiver = rebuilt;
                &call_with_peeled_receiver
            } else {
                base_call
            }
        } else {
            base_call
        };
        let (
            method_opt,
            display_name,
            receiver_opt,
            arguments,
            parameter_types,
            dispatch,
            declaring_instance,
        ) = match &call.kind {
            SemanticExpressionKind::Call {
                method,
                display_name,
                receiver,
                arguments,
                parameter_types,
                dispatch,
                usage_instance,
                ..
            } => (
                method.as_ref(),
                display_name.as_ref(),
                receiver.as_ref(),
                arguments,
                parameter_types,
                dispatch,
                usage_instance.as_ref(),
            ),
            _ => unreachable!("emit_call on non-Call"),
        };

        if StructuredCxxPersonality::is_begin_catch(call)
            || StructuredCxxPersonality::is_caught_wrapper(call)
            || StructuredCxxPersonality::is_caught_exception(call)
        {
            return ts(&["e"]);
        }

        if let Some(split) = self.try_split_incompatible_select_receiver_call(call) {
            return split;
        }

        if let Some(method_key) = method_opt {
            if receiver_opt.is_none()
                && method_key.declaring_type.namespace.as_ref()
                    == "System.Runtime.InteropServices"
                && method_key.declaring_type.name.as_ref() == "GCHandle"
                && method_key.name.as_ref() == "GetTarget"
                && arguments.len() == 1
            {
                let handle_arg = cast_to_name("nint", paren(self.emit(&arguments[0])));
                let from_int_ptr = call_tokens(
                    member_access(
                        token_stream_from_text("System.Runtime.InteropServices.GCHandle"),
                        "FromIntPtr",
                    ),
                    vec![handle_arg],
                );
                return member_access(from_int_ptr, "Target");
            }
        }

        if receiver_opt.is_none() {
            if let Some(unsafe_method) = method_opt {
                let unsafe_owner = declaring_instance
                    .map(|usage| &usage.declaring_type)
                    .unwrap_or(&unsafe_method.declaring_type);
                if matches!(
                    unsafe_owner.namespace.as_ref(),
                    "System.Runtime.CompilerServices" | "Internal.Runtime.CompilerServices"
                ) && unsafe_owner.name.as_ref() == "Unsafe"
                {
                    let unsafe_name = unsafe_method.name.as_ref();
                    let is_add_like = unsafe_name == "Add"
                        || unsafe_name.starts_with("Add`")
                        || unsafe_name.starts_with("Add<");
                    if is_add_like {
                        let visible = self.visible_arguments(call);
                        if visible.len() == 2 {
                            let explicit_key =
                                Self::resolve_unsafe_generic_key(declaring_instance, unsafe_method);
                            let unwrapped_ptr = Self::unwrap_address_of(&visible[0]);
                            let is_eligible_ref = if !parameter_types.is_empty() {
                                if let TypeConstraint::ManagedByRef {
                                    ty: ref_elem, ..
                                } = &parameter_types[0]
                                {
                                    ref_elem.as_ref().is_none_or(|key| {
                                        !khymics_passes::semantics::fully_shared_generic_abi::FullySharedGenericAbi::contains_marker(
                                            Some(key.name.as_ref()),
                                        )
                                    }) && {
                                        let adjusted = if let Some(resolved) = &explicit_key {
                                            let mut param = parameter_types[0].clone();
                                            if let TypeConstraint::ManagedByRef {
                                                ty: slot, ..
                                            } = &mut param
                                            {
                                                *slot = Some(resolved.clone());
                                            }
                                            param
                                        } else {
                                            parameter_types[0].clone()
                                        };
                                        self.is_eligible_by_ref_target(&unwrapped_ptr, &adjusted)
                                    }
                                } else {
                                    false
                                }
                            } else {
                                false
                            };
                            let mut unwrapped_ptr = unwrapped_ptr;
                            while let SemanticExpressionKind::Unary {
                                operator,
                                operand,
                            } = &unwrapped_ptr.kind
                            {
                                if matches!(operator.as_ref(), "address_of" | "byref" | "&") {
                                    unwrapped_ptr = Self::unwrap_address_of(operand);
                                } else {
                                    break;
                                }
                            }
                            if !is_eligible_ref {
                                let type_arg = explicit_key
                                    .as_ref()
                                    .filter(|key| Self::can_emit_type_argument(key))
                                    .map(|key| {
                                        CSharpTypeRenderer::render_type_argument(
                                            &TypeConstraint::ManagedReference {
                                                ty: Some(key.clone()),
                                                evidence: call.evidence.clone(),
                                            },
                                        )
                                    })
                                    .unwrap_or_else(|| token_stream_from_text("byte"));
                                let mut ptr_syntax = ts(&["("]);
                                extend_stream(&mut ptr_syntax, token_stream_from_text("void*"));
                                ptr_syntax.token(")");
                                let inner_nint = cast_to_name(
                                    "nint",
                                    paren(self.emit_residue_argument(&unwrapped_ptr)),
                                );
                                extend_stream(&mut ptr_syntax, paren(inner_nint));
                                let offset_syntax = cast_to_name(
                                    "int",
                                    paren(self.emit_residue_argument(&visible[1])),
                                );
                                let add_call = call_tokens(
                                    member_access_stream(
                                        token_stream_from_text(
                                            "System.Runtime.CompilerServices.Unsafe",
                                        ),
                                        generic_name_stream("Add", vec![type_arg]),
                                    ),
                                    vec![ptr_syntax, offset_syntax],
                                );
                                return cast_to_name("nint", add_call);
                            }
                        }
                    }
                    let is_as_ref = unsafe_name == "AsRef"
                        || unsafe_name.starts_with("AsRef`")
                        || unsafe_name.starts_with("AsRef<");
                    if is_as_ref
                        && arguments.len() == 1
                        && parameter_types.first().is_some_and(|param| {
                            matches!(param, TypeConstraint::NativePointer { .. })
                        })
                    {
                        if let Some(valid_key) =
                            Self::resolve_unsafe_generic_key(declaring_instance, unsafe_method)
                        {
                            if Self::can_emit_type_argument(&valid_key)
                                || Self::is_object(&valid_key)
                            {
                                let elem_arg_syntax = CSharpTypeRenderer::render_type_argument(
                                    &TypeConstraint::ManagedReference {
                                        ty: Some(valid_key),
                                        evidence: call.evidence.clone(),
                                    },
                                );
                                let mut ptr_arg = ts(&["("]);
                                extend_stream(&mut ptr_arg, token_stream_from_text("void*"));
                                ptr_arg.token(")");
                                let unwrapped =
                                    Self::unwrap_address_of(&arguments[0]);
                                let inner_nint = cast_to_name(
                                    "nint",
                                    paren(self.emit_residue_argument(&unwrapped)),
                                );
                                extend_stream(&mut ptr_arg, paren(inner_nint));
                                return call_tokens(
                                    member_access_stream(
                                        token_stream_from_text(
                                            "System.Runtime.CompilerServices.Unsafe",
                                        ),
                                        generic_name_stream("AsRef", vec![elem_arg_syntax]),
                                    ),
                                    vec![ptr_arg],
                                );
                            }
                        }
                    }
                }
            }
        }

        if matches!(dispatch, &CallDispatch::Base) {
            // C# `EmitBaseCall(call)` (part-2 surface).
            return self.emit_base_call(call);
        }

        if let Some(subscribed) = self.try_emit_event_accessor(call) {
            return subscribed;
        }

        if let Some(concatenated) = self.try_emit_string_concat(call) {
            return concatenated;
        }

        if let Some(remainder) = self.try_emit_float_modulo(call) {
            return remainder;
        }

        if let Some(delegated) = self.try_emit_delegate_invoke(call) {
            return delegated;
        }

        if let Some(type_of) = self.try_emit_type_from_handle(call) {
            return type_of;
        }

        if matches!(dispatch, &CallDispatch::LocalFunction) {
            let local_name = CSharpNames::method_identifier(Some(display_name), "LocalFunction");
            let callee: TokenStream = match declaring_instance {
                Some(spec) if !spec.arguments().is_empty() => {
                    let mut generic = ts(&[&local_name]);
                    generic.token("<");
                    for (i, arg_key) in spec.arguments().iter().enumerate() {
                        if i > 0 {
                            generic.token(",");
                        }
                        extend_stream(
                            &mut generic,
                            CSharpTypeRenderer::render_type_argument(
                                &TypeConstraint::ManagedReference {
                                    ty: Some(arg_key.clone()),
                                    evidence: call.evidence.clone(),
                                },
                            ),
                        );
                    }
                    generic.token(">");
                    generic
                }
                _ => ts(&[&local_name]),
            };
            let args: Vec<TokenStream> = arguments
                .iter()
                .enumerate()
                .map(|(index, argument)| {
                    if !parameter_types.is_empty() && index < parameter_types.len() {
                        self.emit_argument(call, argument, index)
                    } else {
                        self.emit(argument)
                    }
                })
                .collect();
            return call_tokens(join_parts(vec![callee]), args);
        }

        // C# `PublicWrapper(wrapped, Arguments.Length)`: only for a static
        // call whose declaring type is not the type being decompiled.
        let public_wrapper: Option<String> = if receiver_opt.is_none() {
            method_opt.and_then(|wrapped| {
                let is_owner = self
                    .declaring_type
                    .as_ref()
                    .is_some_and(|owner| TypeKey::same_definition(&wrapped.declaring_type, owner));
                if is_owner {
                    None
                } else {
                    self.parameter_defaults
                        .as_ref()
                        .and_then(|lookup| lookup.public_wrapper(wrapped, arguments.len() as i32))
                }
            })
        } else {
            None
        };
        // C# renames the callee to the public wrapper and drops the
        // wrapper's `[In]` ref markers from the declared parameter types
        // (CS1615) — but only when parameter types are known. The known
        // half needs the owned copy below, because the rest of `emit_call`
        // reads the borrowed `parameter_types`; it is threaded through
        // `as_declared`/`emit_argument`/`visible_arguments` by value below.
        let owned_parameter_types: Option<Arc<[TypeConstraint]>> =
            if public_wrapper.is_some() && !parameter_types.is_empty() {
                let stripped: Vec<TypeConstraint> = parameter_types
                    .iter()
                    .map(|param| match param {
                        TypeConstraint::ManagedByRef {
                            ty: Some(inner),
                            evidence,
                            ..
                        } => TypeConstraint::ManagedValue {
                            ty: inner.clone(),
                            evidence: evidence.clone(),
                        },
                        other => other.clone(),
                    })
                    .collect();
                Some(Arc::from(stripped))
            } else {
                None
            };
        let method_name = CSharpNames::method_identifier(
            Some(
                public_wrapper
                    .as_deref()
                    .or_else(|| method_opt.map(|m| m.name.as_ref()))
                    .unwrap_or(display_name),
            ),
            "UnknownCall",
        );

        // From here on a public-wrapper hit reads arguments against the
        // stripped parameter types (C# `call with { ParameterTypes = … }`);
        // rebuild the owned call so `as_declared`/`emit_argument` see them.
        let owned_call;
        let call: &SemanticExpression = match &owned_parameter_types {
            Some(stripped) => {
                let mut rebuilt = call.clone();
                if let SemanticExpressionKind::Call {
                    parameter_types: slot,
                    ..
                } = &mut rebuilt.kind
                {
                    *slot = stripped.clone();
                }
                owned_call = rebuilt;
                &owned_call
            }
            None => call,
        };
        let _ = &owned_parameter_types;

        if let Some(unbound) = self.try_emit_unbound_named_call(call) {
            return unbound;
        }

        let cannot_emit_directly = method_opt.is_none()
            || (!Self::can_emit_method_directly(method_opt.unwrap())
                && !Self::has_inferable_type_arguments(call))
            || (receiver_opt.is_some()
                && !self.can_invoke_directly(receiver_opt.unwrap())
                && !(self.needs_receiver_cast(receiver_opt.unwrap())
                    && self.is_nameable_here(&method_opt.unwrap().declaring_type)));
        if cannot_emit_directly {
            let is_ctor_chain = method_opt.map(|m| m.name.as_ref()) == Some(".ctor")
                && matches!(
                    receiver_opt.map(|r| &r.kind),
                    Some(SemanticExpressionKind::Parameter { index: -1, .. })
                )
                && self.declaring_type.is_some();
            let mut unknown_args: Vec<TokenStream> = vec![string_literal_stream(display_name)];
            if let Some(chained) = receiver_opt {
                unknown_args.push(self.emit(chained));
            }
            if is_ctor_chain {
                for (index, argument) in arguments.iter().enumerate() {
                    unknown_args.push(self.emit_argument(call, argument, index));
                }
            } else {
                for (index, argument) in arguments.iter().enumerate() {
                    unknown_args.push(self.emit_call_unknown_argument(
                        parameter_types,
                        argument,
                        index,
                    ));
                }
            }
            // C# additionally annotates ctor chains (`this`/`base`); token
            // streams carry no annotations, so the annotation is dropped.
            return Self::emit_generic_intrinsic(&call.ty, "CallUnknown", unknown_args);
        }

        if let Some(sugar) = self.try_emit_operator(call) {
            return sugar;
        }

        if let Some(indexed) = self.try_emit_indexer(call) {
            return indexed;
        }

        // C# `IsSpecialNameAccessor(accessorMethod, Arguments.Length) != false`;
        // a missing lookup (`None`) or no method is treated as special.
        let is_special_accessor = match method_opt {
            None => true,
            Some(accessor_method) => self
                .parameter_defaults
                .as_ref()
                .and_then(|lookup| {
                    lookup.is_special_name_accessor(accessor_method, arguments.len() as i32)
                })
                .unwrap_or(true),
        };
        let property = if is_special_accessor {
            CSharpNames::property_of(
                Some(method_opt.map(|m| m.name.as_ref()).unwrap_or(display_name)),
                arguments.len() as i32,
            )
        } else {
            None
        };
        let member = property.clone().unwrap_or_else(|| method_name.clone());
        let member_name = self.member_name(&member, call);

        if let Some(property_name) = &property {
            if arguments.is_empty() {
                if let Some(identity) = receiver_opt {
                    if self.is_identity_property(property_name, identity) {
                        let method = method_opt.unwrap();
                        return if self.can_invoke_directly(identity)
                            && !self.needs_declaring_type_cast(identity, &method.declaring_type)
                        {
                            self.member_receiver(identity)
                        } else {
                            self.receiver_as(identity, &method.declaring_type)
                        };
                    }
                }
            }
        }

        let member_arity = generic_name_arity(&member_name);
        let target: TokenStream = if let Some(receiver) = receiver_opt {
            let method = method_opt.unwrap();
            let cast_declaring = Self::narrowed_declaring_type(receiver, &method.declaring_type);
            let direct = self.can_invoke_directly(receiver)
                && !self.needs_declaring_type_cast(receiver, &cast_declaring)
                && !self.needs_enum_integer_cast(receiver, Some(method))
                && !self.needs_primitive_cast(receiver, Some(method))
                && !self.needs_hiding_cast(receiver, call);
            let mut out = if direct {
                self.member_receiver(receiver)
            } else {
                self.receiver_as(receiver, &cast_declaring)
            };
            out.token(".");
            extend_stream(&mut out, member_name);
            out
        } else {
            let method = method_opt.unwrap();
            let static_owner = match declaring_instance {
                Some(usage) => &usage.declaring_type,
                None => &method.declaring_type,
            };
            let mut out =
                token_stream_from_text(&CSharpTypeRenderer::render_name_key(static_owner));
            out.token(".");
            extend_stream(&mut out, member_name);
            out
        };

        if property.is_none() {
            let args: Vec<TokenStream> = self
                .visible_arguments(call)
                .iter()
                .enumerate()
                .map(|(index, argument)| self.emit_argument(call, argument, index))
                .collect();
            // C# `CSharpTypeArgumentElision.Annotate(invocation, call, _parameterDefaults)`：
            // 静态调用（`Type.Member<…>(…)`）把静态返回类型与推断形态记到发射器上，
            // 整块方法体发完后由 `elide` 按 token 流候选消费。
            if !self.is_probe && receiver_opt.is_none() {
                if let Some(method) = method_opt {
                    if let Some(signatures) = self
                        .parameter_defaults
                        .as_deref()
                        .map(|lookup| lookup as &dyn IMethodSignatureLookup)
                    {
                        let visible = self.visible_arguments(call);
                        let member_text = member.strip_prefix('@').unwrap_or(member.as_str());
                        let payload = CSharpTypeArgumentElision::annotate_payload(
                            call,
                            Some(signatures),
                            member_text,
                            visible.len() as i32,
                            member_arity,                        );
                        if payload.returns_data.is_some() || payload.infer_data.is_some() {
                            let owner = match declaring_instance {
                                Some(usage) => &usage.declaring_type,
                                None => &method.declaring_type,
                            };
                            let owner_text = normalize_type_text(
                                &CSharpTypeRenderer::render_name_key(owner),
                            );
                            self.type_argument_annotations
                                .lock()
                                .unwrap()
                                .push(CallAnnotation {
                                    member: member_text.to_string(),
                                    owner_text,
                                    argument_count: visible.len(),
                                    returns_data: payload.returns_data,
                                    infer_data: payload.infer_data,
                                });
                        }
                    }
                }
            }
            return call_tokens(join_parts(vec![target]), args);
        }

        if arguments.is_empty() {
            target
        } else {
            let mut out = target;
            out.token("=");
            extend_stream(&mut out, self.as_declared(call, &arguments[0], 0));
            out
        }
    }

    fn try_emit_event_accessor(&self, call: &SemanticExpression) -> Option<TokenStream> {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver,
            arguments,
            ..
        } = &call.kind
        else {
            return None;
        };
        let name: &str = method
            .as_ref()
            .map(|m| m.name.as_ref())
            .unwrap_or_else(|| display_name.as_ref());
        // C# bails only when the lookup answers `false`; a missing lookup
        // (`None`) or no method never bails.
        if let Some(method_key) = method {
            if self.parameter_defaults.as_ref().and_then(|lookup| {
                lookup.is_special_name_accessor(method_key, arguments.len() as i32)
            }) == Some(false)
            {
                return None;
            }
        }
        let (event_name, is_add) =
            CSharpNames::event_accessor_full(Some(name), arguments.len() as i32)?;
        if arguments.is_empty() {
            return None;
        }
        let mut left = TokenStream::default();
        if let Some(receiver_expr) = receiver {
            let base = if self.can_invoke_directly(receiver_expr) {
                self.member_receiver(receiver_expr)
            } else if let Some(method_key) = method {
                self.receiver_as(receiver_expr, &method_key.declaring_type)
            } else {
                self.member_receiver(receiver_expr)
            };
            left = base;
            left.token(".");
            left.token(event_name);
        } else if let Some(method_key) = method {
            extend_stream(
                &mut left,
                token_stream_from_text(&CSharpTypeRenderer::render_name_key(
                    &method_key.declaring_type,
                )),
            );
            left.token(".");
            left.token(event_name);
        } else {
            left.token(event_name);
        }
        left.token(if is_add { "+=" } else { "-=" });
        extend_stream(&mut left, self.as_declared(call, &arguments[0], 0));
        Some(left)
    }

    fn try_emit_indexer(&self, call: &SemanticExpression) -> Option<TokenStream> {
        let SemanticExpressionKind::Call {
            method: Some(method),
            receiver: Some(receiver),
            arguments,
            ..
        } = &call.kind
        else {
            return None;
        };
        // C# bails only when the lookup answers `false`; a missing lookup
        // (`None`) never bails.
        if self
            .parameter_defaults
            .as_ref()
            .and_then(|lookup| lookup.is_special_name_accessor(method, arguments.len() as i32))
            == Some(false)
        {
            return None;
        }
        let arity = CSharpNames::indexer_arity(Some(method.name.as_ref()), arguments.len() as i32)?;
        let arity = arity as usize;
        if arguments.len() < arity {
            return None;
        }
        let cast_declaring = Self::narrowed_declaring_type(receiver, &method.declaring_type);
        let mut access = if self.can_invoke_directly(receiver)
            && !self.needs_declaring_type_cast(receiver, &cast_declaring)
        {
            self.member_receiver(receiver)
        } else {
            self.receiver_as(receiver, &cast_declaring)
        };
        access.token("[");
        for index in 0..arity {
            if index > 0 {
                access.token(",");
            }
            extend_stream(
                &mut access,
                self.emit_argument(call, &arguments[index], index),
            );
        }
        access.token("]");
        if CSharpNames::is_setter(method.name.as_ref()) {
            if arguments.len() <= arity {
                return None;
            }
            access.token("=");
            extend_stream(
                &mut access,
                self.as_declared(call, &arguments[arity], arity),
            );
        }
        Some(access)
    }

    fn try_emit_operator(&self, call: &SemanticExpression) -> Option<TokenStream> {
        let SemanticExpressionKind::Call {
            method: Some(method),
            receiver,
            arguments,
            ..
        } = &call.kind
        else {
            return None;
        };
        let parameter_types = CSharpOperators::parameter_types(call);
        let sugar = CSharpOperators::classify(
            method,
            arguments.len() as i32,
            receiver.is_some(),
            &parameter_types,
            &call.ty,
        )?;
        let is_checked = CSharpOperators::is_checked(method.name.as_ref());
        let maybe_checked = |stream: TokenStream| -> TokenStream {
            if is_checked {
                let mut out = ts(&["checked"]);
                extend_stream(&mut out, paren(stream));
                out
            } else {
                stream
            }
        };

        match sugar.kind {
            CSharpOperatorKind::Conversion => {
                if !is_checked
                    && Self::is_boolean(&call.ty)
                    && !arguments.is_empty()
                    && self.is_assignable_to_operator_declaring_type(
                        &arguments[0],
                        &method.declaring_type,
                    )
                    && (matches!(
                        self.type_of(&arguments[0]),
                        TypeConstraint::ManagedReference { .. }
                    ) || (matches!(
                        self.type_of(&arguments[0]),
                        TypeConstraint::ManagedValue { .. }
                    ) && !parameter_types.is_empty()
                        && matches!(parameter_types[0], TypeConstraint::ManagedReference { .. })))
                {
                    return Some(self.emit(&arguments[0]));
                }
                let conversion_operand = if let SemanticExpressionKind::Call {
                    method: Some(inner_method),
                    display_name: inner_display,
                    ..
                } = &arguments[0].kind
                {
                    if inner_display.as_ref() == "op_Implicit"
                        && inner_method.name.as_ref() == "op_Implicit"
                    {
                        self.emit(&arguments[0])
                    } else {
                        self.as_operator_declared_operand(
                            call,
                            &arguments[0],
                            0,
                            &method.declaring_type,
                            type_key_of(&call.ty)
                                .map(|ret| !TypeKey::same_definition(&ret, &method.declaring_type))
                                .unwrap_or(true),
                        )
                    }
                } else {
                    self.as_operator_declared_operand(
                        call,
                        &arguments[0],
                        0,
                        &method.declaring_type,
                        type_key_of(&call.ty)
                            .map(|ret| !TypeKey::same_definition(&ret, &method.declaring_type))
                            .unwrap_or(true),
                    )
                };
                if !is_checked
                    && CSharpTypeRenderer::render_name(&self.type_of(&arguments[0]))
                        == CSharpTypeRenderer::render_name(&call.ty)
                {
                    Some(self.emit(&arguments[0]))
                } else {
                    Some(maybe_checked(cast_to(&call.ty, parenthesize_if_needed(&(conversion_operand)))))
                }
            }
            CSharpOperatorKind::Unary => {
                if matches!(sugar.token.as_str(), "++" | "--") {
                    let operand_expr = self.as_declared(call, &arguments[0], 0);
                    let value_type = CSharpTypeRenderer::render_storage(&call.ty);
                    let mut func_type = ts(&["System.Func"]);
                    func_type.token("<");
                    extend_stream(&mut func_type, value_type.clone());
                    func_type.token(",");
                    extend_stream(&mut func_type, value_type);
                    func_type.token(">");
                    let mut inc_body = prefix_tokens(&sugar.token, ts(&["v"]));
                    if is_checked {
                        let mut checked = ts(&["checked"]);
                        extend_stream(&mut checked, paren(inc_body));
                        inc_body = checked;
                    }
                    let mut lambda = ts(&["v"]);
                    lambda.token("=>");
                    extend_stream(&mut lambda, inc_body);
                    let mut casted = ts(&["("]);
                    extend_stream(&mut casted, func_type);
                    casted.token(")");
                    extend_stream(&mut casted, paren(lambda));
                    let callee = paren(casted);
                    return Some(call_tokens(join_parts(vec![callee]), vec![operand_expr]));
                }
                if matches!(sugar.token.as_str(), "true" | "false") {
                    return None;
                }
                Some(maybe_checked(prefix_tokens(
                    &sugar.token,
                    paren(self.as_declared(call, &arguments[0], 0)),
                )))
            }
            CSharpOperatorKind::Binary => {
                let kind = binary_kind_token(&sugar.token)?;
                if matches!(sugar.token.as_str(), "==" | "!=") {
                    if let Some(other) = CSharpOperators::null_comparison(call) {
                        let other_index =
                            if StructuralEquality::equal_expression(&other, &arguments[0]) {
                                0
                            } else {
                                1
                            };
                        let left_syntax = if self.is_assignable_to_operator_declaring_type(
                            &other,
                            &method.declaring_type,
                        ) {
                            self.emit_operand(&other, Some(kind), false)
                        } else {
                            operand_of_stream(
                                self.as_operator_declared_operand(
                                    call,
                                    &other,
                                    other_index,
                                    &method.declaring_type,
                                    true,
                                ),
                                kind,
                                false,
                            )
                        };
                        let mut out = left_syntax;
                        out.token(kind.to_string());
                        out.token("null");
                        return Some(out);
                    }
                }
                let mut written =
                    operand_of_stream(self.as_declared(call, &arguments[0], 0), kind, false);
                written.token(kind.to_string());
                extend_stream(
                    &mut written,
                    operand_of_stream(self.as_declared(call, &arguments[1], 1), kind, true),
                );
                Some(maybe_checked(
                    if CSharpOperators::is_native_integer_comparison(method) {
                        self.plain_in_stream(written)
                    } else {
                        written
                    },
                ))
            }
        }
    }

    fn plain_in_stream(&self, stream: TokenStream) -> TokenStream {
        match top_level_binary_op(&stream) {
            Some((op_idx, op)) => {
                let left = slice_stream(&stream, 0, op_idx);
                let right = slice_stream(&stream, op_idx + 1, stream.tokens.len());
                let (new_left, new_right) =
                    CSharpLiteralSuffix::plain_in(&op, &left, &right, &|_| None);
                let mut out = new_left;
                out.token(op);
                extend_stream(&mut out, new_right);
                out
            }
            None => stream,
        }
    }

    fn is_add_stream(stream: &TokenStream) -> bool {
        matches!(top_level_binary_op(stream), Some((_, ref op)) if op == "+")
    }

    fn try_emit_string_concat(&self, call: &SemanticExpression) -> Option<TokenStream> {
        if !Self::is_string_concat(call) {
            return None;
        }
        let SemanticExpressionKind::Call { arguments, .. } = &call.kind else {
            return None;
        };
        let mut operands: Vec<SemanticExpression> = arguments.to_vec();
        let initializer_operands =
            |args: &[SemanticExpression]| -> Option<Vec<SemanticExpression>> {
                if args.len() == 1 {
                    if let SemanticExpressionKind::NewArray {
                        element_type,
                        extra_lengths,
                        elements,
                        ..
                    } = &args[0].kind
                    {
                        if elements.len() >= 2
                            && extra_lengths.is_empty()
                            && element_type.namespace.as_ref() == "System"
                            && matches!(element_type.name.as_ref(), "String" | "Object")
                        {
                            return Some(elements.to_vec());
                        }
                    }
                }
                None
            };
        if let Some(init) = initializer_operands(&operands) {
            operands = init;
        } else if !(2..=4).contains(&operands.len()) {
            return None;
        }
        if operands.iter().any(|argument| {
            ManagedArrayType::is_array(&argument.ty)
                || matches!(argument.kind, SemanticExpressionKind::NewArray { .. })
        }) {
            return None;
        }
        let is_concrete_string = |expr: &SemanticExpression| -> bool {
            matches!(const_value_of(expr), Some(ConstValue::Str(_)))
                || (!matches!(const_value_of(expr), Some(ConstValue::Null))
                    && !Self::is_zero_constant(expr)
                    && Self::is_managed_string(&self.type_of(expr)))
        };
        let first_is_string = is_concrete_string(&operands[0]);
        let second_is_string = is_concrete_string(&operands[1]);
        if !first_is_string && !second_is_string {
            return None;
        }

        let mut expression = self.emit_operand(&operands[0], None, false);
        let mut anchored = first_is_string;
        for index in 1..operands.len() {
            let left = if Self::is_add_stream(&expression) {
                expression.clone()
            } else {
                parenthesize_if_needed(&expression)
            };
            let operand_expr = if anchored {
                Self::constant_text(&operands[index])
            } else {
                operands[index].clone()
            };
            let mut operand = self.emit_operand(&operand_expr, None, false);
            if anchored && !self.has_custom_addition(&operands[index]) {
                // `x?.ToString()` -> `x` (token-level form of the C# pattern)
                let suffix = ["?", ".", "ToString", "(", ")"];
                let texts: Vec<&str> = operand.tokens.iter().map(|t| t.text.as_str()).collect();
                if texts.len() >= suffix.len() && texts[texts.len() - suffix.len()..] == suffix[..]
                {
                    operand = slice_stream(&operand, 0, operand.tokens.len() - suffix.len());
                }
            }
            expression = {
                let mut out = left;
                out.token("+");
                extend_stream(&mut out, parenthesize_if_needed(&operand));
                out
            };
            anchored = true;
        }
        Some(expression)
    }

    fn has_custom_addition(&self, expr: &SemanticExpression) -> bool {
        let Some(signatures) = self.parameter_defaults.as_ref() else {
            return false;
        };
        let unwrapped: &SemanticExpression =
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &expr.kind
            {
                if SemanticSubstitution::is_select(name.as_ref()) && arguments.len() == 3 {
                    if matches!(const_value_of(&arguments[1]), Some(ConstValue::Null)) {
                        &arguments[2]
                    } else {
                        &arguments[1]
                    }
                } else {
                    expr
                }
            } else {
                expr
            };
        if let SemanticExpressionKind::Call {
            display_name,
            receiver: Some(target),
            ..
        } = &unwrapped.kind
        {
            if display_name.as_ref() == "ToString" {
                if let Some(receiver_key) = type_key_of(&self.type_of(target)) {
                    return signatures
                        .try_get_return_type(
                            &MethodKey::new(receiver_key, Arc::from("op_Addition")),
                            2,
                        )
                        .is_some();
                }
            }
        }
        false
    }

    pub fn can_peel_implicit_conversion(
        &self,
        call: &SemanticExpression,
        converted: &SemanticExpression,
    ) -> bool {
        let SemanticExpressionKind::Call {
            method: Some(method),
            ..
        } = &call.kind
        else {
            return true;
        };
        let declaring = &method.declaring_type;
        if let Some(result_key) = type_key_of(&call.ty) {
            if TypeKey::same_definition(&result_key, declaring) {
                return true;
            }
        }
        self.is_assignable_to_operator_declaring_type(converted, declaring)
    }

    fn as_operator_declared_operand(
        &self,
        call: &SemanticExpression,
        operand: &SemanticExpression,
        index: usize,
        declaring_type: &TypeKey,
        force_declaring_cast: bool,
    ) -> TokenStream {
        let parameter_types = match &call.kind {
            SemanticExpressionKind::Call {
                parameter_types, ..
            } => parameter_types,
            _ => return self.as_declared(call, operand, index),
        };
        if !parameter_types.is_empty() && index < parameter_types.len() {
            return self.as_declared(call, operand, index);
        }
        if force_declaring_cast
            && !self.is_assignable_to_operator_declaring_type(operand, declaring_type)
        {
            return cast_to_name(
                &CSharpTypeRenderer::render_name_key(declaring_type),
                paren(self.emit(operand)),
            );
        }
        self.as_declared(call, operand, index)
    }

    fn is_assignable_to_operator_declaring_type(
        &self,
        operand: &SemanticExpression,
        declaring_type: &TypeKey,
    ) -> bool {
        let Some(operand_key) = type_key_of(&self.type_of(operand)) else {
            return false;
        };
        if TypeKey::same_definition(&operand_key, declaring_type) {
            return true;
        }
        if operand_key.namespace.as_ref() == "System"
            && matches!(operand_key.name.as_ref(), "Object" | "ValueType")
        {
            return false;
        }
        if let Some(hierarchy) = CSharpCoercion::type_hierarchy() {
            return hierarchy(&operand_key, declaring_type) == Some(true);
        }
        !(operand_key.name.len() >= 2
            && operand_key.name.starts_with('I')
            && operand_key.name[1..2]
                .chars()
                .next()
                .is_some_and(|c| c.is_uppercase()))
    }

    pub fn concat_operands(expression: &SemanticExpression) -> Option<Vec<SemanticExpression>> {
        let SemanticExpressionKind::Call { arguments, .. } = &expression.kind else {
            return None;
        };
        if !Self::is_string_concat(expression) {
            return None;
        }
        let mut operands: Vec<SemanticExpression> = arguments.to_vec();
        if operands.len() == 1 {
            if let SemanticExpressionKind::NewArray {
                element_type,
                extra_lengths,
                elements,
                ..
            } = &operands[0].kind
            {
                if !elements.is_empty()
                    && extra_lengths.is_empty()
                    && element_type.namespace.as_ref() == "System"
                    && matches!(element_type.name.as_ref(), "String" | "Object")
                {
                    operands = elements.to_vec();
                }
            }
        }
        if operands.len() < 2 {
            return None;
        }
        if let SemanticExpressionKind::Call { .. } = &operands[0].kind {
            if let Some(mut nested) = Self::concat_operands(&operands[0].clone()) {
                nested.extend(operands.into_iter().skip(1));
                return Some(nested);
            }
        }
        Some(operands)
    }

    pub fn emit_appended(&self, operands: &[SemanticExpression]) -> Option<TokenStream> {
        if operands.len() == 1 {
            return Some(self.emit_operand(&Self::constant_text(&operands[0]), None, false));
        }
        if operands.is_empty() {
            return None;
        }
        let first_is_string = Self::is_managed_string(&operands[0].ty)
            || matches!(const_value_of(&operands[0]), Some(ConstValue::Str(_)));
        if !first_is_string {
            return None;
        }
        let mut expression = self.emit_operand(&operands[0], None, false);
        for operand in &operands[1..] {
            let left = if Self::is_add_stream(&expression) {
                expression.clone()
            } else {
                parenthesize_if_needed(&expression)
            };
            let mut out = left;
            out.token("+");
            extend_stream(
                &mut out,
                parenthesize_if_needed(&self.emit_operand(&Self::constant_text(operand), None, false)),
            );
            expression = out;
        }
        Some(expression)
    }

    // -------------------------------------------------------------------
    // Part 2 (C# lines 4795..9416). Annotations (`WithAdditionalAnnotations`)
    // have no token-stream carrier and are dropped (identity), as in part 1.
    // -------------------------------------------------------------------

    /// <summary>字符串 + 基元常量：按基元常量本身发射。</summary>
    fn constant_text(operand: &SemanticExpression) -> SemanticExpression {
        if let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver: Some(receiver),
            arguments,
            ..
        } = &operand.kind
        {
            if let SemanticExpressionKind::Constant { value, .. } = &receiver.kind {
                if !matches!(value, ConstValue::Null | ConstValue::Str(_))
                    && matches!(
                        receiver.ty,
                        TypeConstraint::Integer { .. } | TypeConstraint::Float { .. }
                    )
                    && arguments.is_empty()
                {
                    let name = method
                        .as_ref()
                        .map(|m| m.name.as_ref())
                        .unwrap_or_else(|| display_name.as_ref());
                    if name == "ToString" {
                        return (**receiver).clone();
                    }
                }
            }
        }
        operand.clone()
    }

    fn try_emit_float_modulo(&self, call: &SemanticExpression) -> Option<TokenStream> {
        let SemanticExpressionKind::Call { arguments, .. } = &call.kind else {
            return None;
        };
        if !Self::is_float_modulo(call) || arguments.len() != 2 {
            return None;
        }
        Some(binary_tokens(
            "%",
            parenthesized_arm(&self.emit_operand(&arguments[0], None, false)),
            parenthesized_arm(&self.emit_operand(&arguments[1], None, false)),
        ))
    }

    fn is_float_modulo(call: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            ..
        } = &call.kind
        else {
            return false;
        };
        let mut name: &str = method
            .as_ref()
            .map(|m| m.name.as_ref())
            .unwrap_or_else(|| tail_name(display_name));
        if let Some(separator) = name.rfind("::") {
            name = &name[separator + 2..];
        }
        if let Some(dollar) = name.rfind("$$") {
            name = &name[dollar + 2..];
        }
        matches!(name, "fmod" | "fmodf")
    }

    /// <summary>共享泛型把返回值标成 object 时，构造后的集合接收者决定元素类型。</summary>
    fn collection_element_result(&self, expression: &SemanticExpression) -> Option<TypeConstraint> {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver,
            ..
        } = &expression.kind
        else {
            return None;
        };
        if !Self::is_untyped(&expression.ty) {
            return None;
        }
        let name: &str = method
            .as_ref()
            .map(|m| m.name.as_ref())
            .unwrap_or_else(|| display_name.as_ref());
        let collection = self
            .receiver_collection_type(receiver.as_deref())
            .or_else(|| method.as_ref().map(|m| m.declaring_type.clone()))?;
        let element = WellKnownBclMembers::element_type(&collection, name)?;
        Some(TypeConstraint::ManagedReference {
            ty: Some(element),
            evidence: expression.evidence.clone(),
        })
    }

    fn receiver_collection_type(&self, receiver: Option<&SemanticExpression>) -> Option<TypeKey> {
        let receiver = receiver?;
        match self.type_of(receiver) {
            TypeConstraint::ManagedReference { ty: Some(t), .. }
                if WellKnownBclMembers::is_bcl_collection(&t) =>
            {
                Some(t)
            }
            _ => None,
        }
    }

    /// <summary>ToString / Concat / Format 在源码里就是 string。</summary>
    pub(crate) fn string_result_type(expression: &SemanticExpression) -> Option<TypeConstraint> {
        if let SemanticExpressionKind::Constant {
            value: ConstValue::Str(_),
            ..
        } = &expression.kind
        {
            return Some(Self::string_reference(&expression.evidence));
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        {
            if name.as_ref() == "ssa.select"
                && arguments.len() == 3
                && (Self::looks_like_string(&arguments[1])
                    || Self::looks_like_string(&arguments[2]))
            {
                return Some(Self::string_reference(&expression.evidence));
            }
        }
        if !matches!(expression.kind, SemanticExpressionKind::Call { .. }) {
            return None;
        }
        if !Self::is_string_concat(expression) && !Self::is_string_producer(expression) {
            return None;
        }
        Some(Self::string_reference(&expression.evidence))
    }

    fn string_reference(evidence: &EvidenceSet) -> TypeConstraint {
        TypeConstraint::ManagedReference {
            ty: Some(TypeKey::new("mscorlib.dll", "System", "String")),
            evidence: evidence.clone(),
        }
    }

    fn looks_like_string(expression: &SemanticExpression) -> bool {
        matches!(
            &expression.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::Str(_),
                ..
            }
        ) || Self::is_managed_string(&expression.ty)
            || (matches!(expression.kind, SemanticExpressionKind::Call { .. })
                && (Self::is_string_concat(expression) || Self::is_string_producer(expression)))
    }

    fn is_string_producer(call: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            ..
        } = &call.kind
        else {
            return false;
        };
        let name: &str = method
            .as_ref()
            .map(|m| m.name.as_ref())
            .unwrap_or_else(|| display_name.as_ref());
        if !Self::is_string_producer_name(name) {
            return false;
        }
        // C# `CSharpCoercion.ReturnType?.Invoke(method)`: the E4 stub exposes no
        // ReturnType hook, so (exactly like C# with no hook) `declared` is null
        // and the name alone decides.
        match method {
            None => true,
            Some(_) => {
                let declared: Option<TypeConstraint> = None;
                declared.is_none() || declared.as_ref().is_some_and(Self::is_managed_string)
            }
        }
    }

    fn is_string_producer_name(name: &str) -> bool {
        let tail = match name.rfind("::") {
            Some(separator) => &name[separator + 2..],
            None => match name.rfind('.') {
                Some(dot) => &name[dot + 1..],
                None => name,
            },
        };
        matches!(tail, "ToString" | "Concat" | "Format" | "Join" | "Intern")
    }

    fn is_string_concat(call: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            arguments,
            ..
        } = &call.kind
        else {
            return false;
        };
        let name: &str = method
            .as_ref()
            .map(|m| m.name.as_ref())
            .unwrap_or_else(|| tail_name(display_name));
        if name != "Concat" {
            return false;
        }
        if let Some(method) = method {
            return method.declaring_type.namespace.as_ref() == "System"
                && method.declaring_type.name.as_ref() == "String";
        }
        arguments.iter().all(|argument| {
            Self::is_managed_string(&argument.ty)
                || matches!(
                    &argument.kind,
                    SemanticExpressionKind::Constant {
                        value: ConstValue::Str(_),
                        ..
                    }
                )
        })
    }

    /// <summary>C# 只允许从尾部省略与默认值相同的实参。</summary>
    fn visible_arguments(&self, call: &SemanticExpression) -> Vec<SemanticExpression> {
        let SemanticExpressionKind::Call {
            method, arguments, ..
        } = &call.kind
        else {
            return Vec::new();
        };
        let (Some(method), Some(defaults_lookup)) = (method, &self.parameter_defaults) else {
            return arguments.to_vec();
        };
        let Some((defaults, optional)) =
            defaults_lookup.try_get_defaults(method, arguments.len() as i32)
        else {
            return arguments.to_vec();
        };
        let mut count = arguments.len();
        // C# `HasOverloadWithArity(method, count - 1, prefixTypes)` with
        // `prefixTypes = EffectiveArgumentTypes(call)` on first use: the
        // overload test sees the effective argument types, not just arity.
        let mut prefix_types: Option<Vec<TypeConstraint>> = None;
        while count > 0
            && optional.get(count - 1).copied().unwrap_or(false)
            && Self::matches_default(
                &arguments[count - 1],
                defaults.get(count - 1).and_then(|d| d.as_ref()),
            )
        {
            let prefix = prefix_types.get_or_insert_with(|| self.effective_argument_types(call));
            if defaults_lookup.has_overload_with_arity_for(method, (count - 1) as i32, prefix) {
                break;
            }
            count -= 1;
        }
        arguments[..count].to_vec()
    }

    pub(crate) fn matches_default(
        argument: &SemanticExpression,
        expected: Option<&ConstValue>,
    ) -> bool {
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &argument.kind
        {
            if name.as_ref() == "Default" && arguments.is_empty() {
                return expected.is_none();
            }
        }
        let Some(value) = const_value_of(argument) else {
            return false;
        };
        match expected {
            None => {
                matches!(value, ConstValue::Null)
                    || (Self::is_nullish(value)
                        && (matches!(argument.ty, TypeConstraint::ManagedReference { .. })
                            || matches!(
                                &argument.ty,
                                TypeConstraint::ManagedValue { ty: v_key, .. }
                                    if CSharpTypeRenderer::is_nullable(v_key)
                            )
                            || matches!(argument.ty, TypeConstraint::Unknown { .. })))
            }
            Some(expected) => Self::values_equal(value, expected),
        }
    }

    fn values_equal(actual: &ConstValue, expected: &ConstValue) -> bool {
        if matches!(expected, ConstValue::Null) {
            return Self::is_nullish(actual);
        }
        if matches!(actual, ConstValue::Null) {
            return false;
        }
        if let ConstValue::Bool(truth) = expected {
            return Self::as_boolean(actual) == *truth;
        }
        if let ConstValue::F32(wanted) = expected {
            if let Some(got) = Self::as_single(actual) {
                return (wanted.is_nan() && got.is_nan()) || wanted.to_bits() == got.to_bits();
            }
        }
        if let ConstValue::F64(wanted) = expected {
            if let Some(got) = Self::as_double(actual) {
                return (wanted.is_nan() && got.is_nan()) || wanted.to_bits() == got.to_bits();
            }
        }
        if let (ConstValue::Str(wanted_text), ConstValue::Str(got_text)) = (expected, actual) {
            if wanted_text == got_text {
                return true;
            }
            return false;
        }
        match (
            EnumMemberNamer::bits_const_value(actual),
            EnumMemberNamer::bits_const_value(expected),
        ) {
            (Some(left), Some(right)) => left == right,
            _ => false,
        }
    }

    fn is_nullish(value: &ConstValue) -> bool {
        matches!(
            value,
            ConstValue::Null
                | ConstValue::U8(0)
                | ConstValue::U16(0)
                | ConstValue::U32(0)
                | ConstValue::U64(0)
                | ConstValue::I8(0)
                | ConstValue::I16(0)
                | ConstValue::I32(0)
                | ConstValue::I64(0)
        )
    }

    fn as_boolean(value: &ConstValue) -> bool {
        match value {
            ConstValue::Bool(truth) => *truth,
            _ => match EnumMemberNamer::bits_const_value(value) {
                Some(bits) => bits != 0,
                None => false,
            },
        }
    }

    fn as_single(value: &ConstValue) -> Option<f32> {
        match value {
            ConstValue::F32(number) => Some(*number),
            ConstValue::F64(number) => Some(*number as f32),
            _ => None,
        }
    }

    fn as_double(value: &ConstValue) -> Option<f64> {
        match value {
            ConstValue::F64(number) => Some(*number),
            ConstValue::F32(number) => Some(*number as f64),
            _ => None,
        }
    }

    /// <summary>实参按被调方法声明的形参类型写。</summary>
    fn as_declared(
        &self,
        call: &SemanticExpression,
        argument: &SemanticExpression,
        index: usize,
    ) -> TokenStream {
        let SemanticExpressionKind::Call {
            method,
            parameter_types,
            ..
        } = &call.kind
        else {
            return self.emit(argument);
        };
        let owned: SemanticExpression;
        let argument: &SemanticExpression =
            if !parameter_types.is_empty() && index < parameter_types.len() {
                owned = self
                    .as_closed_instance(argument, &parameter_types[index])
                    .unwrap_or_else(|| argument.clone());
                &owned
            } else {
                argument
            };
        if let Some(literal) = self.long_literal_at(call, argument, index) {
            return self.emit(&literal);
        }
        if self.implicit_at(call, argument, index) {
            return self.emit(argument);
        }
        if let Some(contested) = self.contested_at(call, index) {
            if let Some(method) = method.clone() {
                let visible_count = self.visible_arguments(call).len();
                let argument_types = self.effective_argument_types(call);
                if let Some(pinned) = self.contested_argument(
                    &method,
                    index,
                    visible_count,
                    argument,
                    &contested,
                    &argument_types,
                ) {
                    return pinned;
                }
            }
        }
        self.as_declared_params(parameter_types, argument, index)
    }

    fn effective_argument_types(&self, call: &SemanticExpression) -> Vec<TypeConstraint> {
        let SemanticExpressionKind::Call {
            arguments,
            parameter_types,
            ..
        } = &call.kind
        else {
            return Vec::new();
        };
        arguments
            .iter()
            .enumerate()
            .map(|(i, arg)| {
                let actual = self.type_of(arg);
                if !parameter_types.is_empty()
                    && i < parameter_types.len()
                    && matches!(
                        parameter_types[i],
                        TypeConstraint::Enum { .. } | TypeConstraint::ManagedValue { .. }
                    )
                    && matches!(
                        actual,
                        TypeConstraint::Unknown { .. }
                            | TypeConstraint::Conflict { .. }
                            | TypeConstraint::Integer { .. }
                    )
                {
                    parameter_types[i].clone()
                } else {
                    actual
                }
            })
            .collect()
    }

    fn contested_at(&self, call: &SemanticExpression, index: usize) -> Option<TypeConstraint> {
        let SemanticExpressionKind::Call {
            method,
            parameter_types,
            ..
        } = &call.kind
        else {
            return None;
        };
        let method = method.as_ref()?;
        if parameter_types.is_empty() || index >= parameter_types.len() {
            return None;
        }
        let has_overload = self.sig_has_overload_at(method, index);
        let uniform = self.sig_is_uniform_parameter(method, index, &parameter_types[index]);
        if has_overload && !uniform {
            Some(parameter_types[index].clone())
        } else {
            None
        }
    }

    fn contested_argument(
        &self,
        method: &MethodKey,
        index: usize,
        visible_count: usize,
        argument: &SemanticExpression,
        parameter: &TypeConstraint,
        all_argument_types: &[TypeConstraint],
    ) -> Option<TokenStream> {
        match &argument.kind {
            SemanticExpressionKind::Lambda { parameters, .. }
                if !parameters.is_empty()
                    && parameters.iter().all(|item| {
                        !matches!(
                            item.ty,
                            TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
                        )
                    }) =>
            {
                return Some(self.emit_lambda(argument, true));
            }
            _ => {}
        }
        if matches!(parameter, TypeConstraint::ManagedReference { .. })
            && Self::is_null_constant(argument)
        {
            return Some(cast_to(parameter, ts(&["null"])));
        }
        if matches!(argument.kind, SemanticExpressionKind::NewObject { .. })
            && matches!(parameter, TypeConstraint::ManagedReference { .. })
        {
            if let Some(group) = self.try_emit_delegate_method_group_created(argument) {
                return Some(cast_to(parameter, group));
            }
        }
        if CSharpTypeRenderer::is_open_definition(parameter) || Self::is_type_parameter(parameter) {
            return None;
        }
        let param_name = CSharpTypeRenderer::render_name(parameter);
        if param_name.is_empty() || param_name == "void" {
            return None;
        }
        let probe_type = match &argument.kind {
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(
                    operator.as_ref(),
                    "cast" | "sign_extend" | "zero_extend" | "float_convert"
                ) =>
            {
                self.type_of(operand)
            }
            _ => self.type_of(argument),
        };
        if !self.sig_has_competing_overload_for_argument(
            method,
            index,
            visible_count,
            parameter,
            &probe_type,
            all_argument_types,
            matches!(argument.kind, SemanticExpressionKind::Constant { .. }),
        ) {
            return None;
        }
        // 1) 数值重载相争位。
        if CSharpCoercion::is_numeric_name(&param_name) {
            let storage = CSharpTypeRenderer::render_storage(parameter);
            if matches!(argument.kind, SemanticExpressionKind::Constant { .. }) {
                if let Some(typed) =
                    CSharpLiteralTyping::retpe(argument, parameter, self.enums_ref())
                {
                    let literal_syntax = self.emit(&typed);
                    return Some(
                        if matches!(param_name.as_str(), "byte" | "sbyte" | "short" | "ushort") {
                            cast_stream(storage, parenthesized_stream(literal_syntax))
                        } else {
                            literal_syntax
                        },
                    );
                }
            }
            if let SemanticExpressionKind::Unary { operator, operand } = &argument.kind {
                if matches!(
                    operator.as_ref(),
                    "cast" | "sign_extend" | "zero_extend" | "float_convert"
                ) {
                    let operand_name = CSharpTypeRenderer::render_name(&self.type_of(operand));
                    if CSharpCoercion::is_numeric_name(&operand_name) && operand_name != param_name
                    {
                        return Some(cast_stream(
                            storage,
                            CSharpCoercion::wrap(self.emit(operand)),
                        ));
                    }
                }
            }
            let arg_type = self.type_of(argument);
            let arg_name = CSharpTypeRenderer::render_name(&arg_type);
            if CSharpCoercion::is_numeric_name(&arg_name) && arg_name != param_name {
                return Some(cast_stream(
                    storage,
                    CSharpCoercion::wrap(self.emit(argument)),
                ));
            }
            return None;
        }
        // 2) object 形参相争位。
        if param_name == "object"
            && !matches!(argument.kind, SemanticExpressionKind::Lambda { .. })
            && !Self::is_null_constant(argument)
        {
            let arg_type = self.type_of(argument);
            let arg_name = CSharpTypeRenderer::render_name(&arg_type);
            if arg_name != "object" {
                return Some(cast_to_name(
                    "object",
                    CSharpCoercion::wrap(self.emit(argument)),
                ));
            }
            return None;
        }
        // 3) 引用上行/接口消歧与值类型隐式转换消歧。
        if !matches!(argument.kind, SemanticExpressionKind::Lambda { .. })
            && !Self::is_null_constant(argument)
        {
            let arg_type = self.type_of(argument);
            let arg_name = CSharpTypeRenderer::render_name(&arg_type);
            if arg_name != param_name
                && !matches!(
                    arg_type,
                    TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
                )
                && !Self::is_type_parameter(&arg_type)
            {
                if let (
                    TypeConstraint::ManagedReference {
                        ty: Some(param_ref),
                        ..
                    },
                    TypeConstraint::ManagedReference {
                        ty: Some(arg_ref), ..
                    },
                ) = (parameter, &arg_type)
                {
                    if !Self::is_type_parameter(&arg_type)
                        && (type_hierarchy(arg_ref, param_ref) == Some(true)
                            || ManagedArrayType::is_array_key(arg_ref))
                    {
                        return Some(cast_stream(
                            CSharpTypeRenderer::render_storage(parameter),
                            CSharpCoercion::wrap(self.emit(argument)),
                        ));
                    }
                }
                if matches!(parameter, TypeConstraint::ManagedValue { .. })
                    && matches!(arg_type, TypeConstraint::ManagedValue { .. })
                    && self.converts_implicitly(argument, parameter)
                {
                    return Some(cast_stream(
                        CSharpTypeRenderer::render_storage(parameter),
                        CSharpCoercion::wrap(self.emit(argument)),
                    ));
                }
            }
        }
        None
    }

    fn long_literal_at(
        &self,
        call: &SemanticExpression,
        argument: &SemanticExpression,
        index: usize,
    ) -> Option<SemanticExpression> {
        if !matches!(argument.kind, SemanticExpressionKind::Constant { .. }) {
            return None;
        }
        let SemanticExpressionKind::Call {
            method,
            receiver,
            arguments,
            parameter_types,
            ..
        } = &call.kind
        else {
            return None;
        };
        if parameter_types.is_empty()
            || index >= parameter_types.len()
            || !matches!(
                CSharpTypeRenderer::render_name(&parameter_types[index]).as_str(),
                "long" | "ulong" | "uint"
            )
        {
            return None;
        }
        let method = method.as_ref()?;
        if let Some(receiver) = receiver {
            if type_key_of(&self.type_of(receiver)).is_none() {
                return None;
            }
        }
        let candidates = match receiver {
            Some(receiver) => match type_key_of(&self.type_of(receiver)) {
                Some(host) => MethodKey {
                    declaring_type: host,
                    ..method.clone()
                },
                None => method.clone(),
            },
            None => method.clone(),
        };
        self.long_literal_in(
            &candidates,
            &parameter_types[index],
            argument,
            index,
            arguments.len(),
        )
    }

    fn long_literal_in(
        &self,
        candidates: &MethodKey,
        parameter: &TypeConstraint,
        argument: &SemanticExpression,
        index: usize,
        count: usize,
    ) -> Option<SemanticExpression> {
        if !matches!(argument.kind, SemanticExpressionKind::Constant { .. }) {
            return None;
        }
        if !matches!(
            CSharpTypeRenderer::render_name(parameter).as_str(),
            "long" | "ulong" | "uint"
        ) {
            return None;
        }
        let typed = CSharpLiteralTyping::retpe(argument, parameter, self.enums_ref())
            .unwrap_or_else(|| argument.clone());
        let narrow = CSharpLiteralTyping::in_long_context(&typed)?;
        let written = SemanticConstants::try_int64(&narrow)?;
        if self.sig_int_literal_keeps_binding(candidates, index, count, parameter, written) {
            Some(narrow)
        } else {
            None
        }
    }

    pub(crate) fn converts_implicitly(
        &self,
        value: &SemanticExpression,
        target: &TypeConstraint,
    ) -> bool {
        let source = self.type_of(value);
        matches!(
            source,
            TypeConstraint::ManagedValue { .. }
                | TypeConstraint::ManagedReference { .. }
                | TypeConstraint::Enum { .. }
        ) && CSharpTypeRenderer::render_name(&source) != CSharpTypeRenderer::render_name(target)
            && self.sig_has_implicit_conversion(&source, target)
    }

    fn implicit_at(
        &self,
        call: &SemanticExpression,
        argument: &SemanticExpression,
        index: usize,
    ) -> bool {
        let SemanticExpressionKind::Call {
            method,
            receiver,
            parameter_types,
            ..
        } = &call.kind
        else {
            return false;
        };
        if parameter_types.is_empty() || index >= parameter_types.len() {
            return false;
        }
        let Some(method) = method else {
            return false;
        };
        let receiver_ok = match receiver {
            None => true,
            Some(receiver) => match type_key_of(&self.type_of(receiver)) {
                Some(receiver_key) => {
                    TypeKey::same_definition(&receiver_key, &method.declaring_type)
                }
                None => false,
            },
        };
        receiver_ok
            && self.converts_implicitly(argument, &parameter_types[index])
            && self.sig_is_uniform_parameter(method, index, &parameter_types[index])
    }

    fn as_declared_params(
        &self,
        parameter_types: &[TypeConstraint],
        argument: &SemanticExpression,
        index: usize,
    ) -> TokenStream {
        if parameter_types.is_empty() || index >= parameter_types.len() {
            return self.emit(argument);
        }
        let declared = &parameter_types[index];
        if let SemanticExpressionKind::Lambda { delegate_type, .. } = &argument.kind {
            if let TypeConstraint::ManagedReference { ty: Some(key), .. } = declared {
                if key.namespace.as_ref() == "System"
                    && matches!(
                        key.name.as_ref(),
                        "Delegate" | "MulticastDelegate" | "Object"
                    )
                {
                    return self.emit_typed_delegate_lambda(argument, delegate_type.as_ref());
                }
            }
        }
        if let Some(method_group) = self.try_delegate_method_group(argument) {
            return self.emit_method_group_for_target(argument, method_group, declared);
        }
        let owned1 = self.narrow_modular(argument, declared);
        let argument: &SemanticExpression = owned1.as_ref().unwrap_or(argument);
        let owned2 = self.as_closed_instance(argument, declared);
        let argument: &SemanticExpression = owned2.as_ref().unwrap_or(argument);
        let owned3 = self.whole_of_sole_field(argument, declared);
        let argument: &SemanticExpression = &owned3;
        if !Self::is_object_declared(declared) {
            if let Some(peeled) = self.try_peel_declared_implicit(argument, declared) {
                return self.emit(&peeled);
            }
        }
        if matches!(argument.kind, SemanticExpressionKind::Constant { .. }) {
            if let Some(typed) = CSharpLiteralTyping::retpe(argument, declared, self.enums_ref()) {
                return self.emit(&typed);
            }
        }
        if let Some(retyped) = self.retype_enum_tree(argument, declared) {
            return self.emit(&retyped);
        }
        if Self::is_zero_constant(argument) {
            let bare = match declared {
                TypeConstraint::ManagedValue { ty: k, .. }
                | TypeConstraint::ManagedReference { ty: Some(k), .. } => {
                    k.assembly.is_empty() && k.namespace.is_empty() && !k.name.is_empty()
                }
                _ => false,
            };
            if bare {
                return ts(&["default"]);
            }
        }
        if CSharpTypeRenderer::is_open_definition(declared) {
            return self.emit(argument);
        }
        if let Some(stream) = self.try_emit_boolean_as(argument, declared) {
            return stream;
        }
        if let Some(stream) = self.try_narrowed_binary(argument, declared) {
            return stream;
        }
        CSharpCoercion::apply(self.emit(argument), &self.type_of(argument), declared)
    }

    fn is_shared_enum_placeholder(ty: &TypeConstraint) -> bool {
        matches!(
            ty,
            TypeConstraint::ManagedValue { ty: key, .. }
                if shared_generic_placeholders::enum_underlying(key).is_some()
        )
    }

    pub(crate) fn as_closed_instance(
        &self,
        value: &SemanticExpression,
        declared: &TypeConstraint,
    ) -> Option<SemanticExpression> {
        let TypeConstraint::ManagedValue { ty: closed, .. } = declared else {
            return None;
        };
        if !shared_generic_placeholders::is_shared_instance_of(&self.type_of(value), declared) {
            return None;
        }
        match &value.kind {
            SemanticExpressionKind::NewObject { members, .. } if members.is_empty() => {
                let mut cloned = value.clone();
                if let SemanticExpressionKind::NewObject { object_type, .. } = &mut cloned.kind {
                    *object_type = closed.clone();
                }
                cloned.ty = declared.clone();
                Some(cloned)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "Default" && arguments.is_empty() => {
                Some(with_type(value, declared.clone()))
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ssa.select" | "cselect") && arguments.len() == 3 => {
                let left = self.as_closed_instance_arm(&arguments[1], declared)?;
                let right = self.as_closed_instance_arm(&arguments[2], declared)?;
                let mut cloned = value.clone();
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    arguments: args, ..
                } = &mut cloned.kind
                {
                    *args = Arc::from([arguments[0].clone(), left, right]);
                }
                cloned.ty = declared.clone();
                Some(cloned)
            }
            _ => None,
        }
    }

    fn as_closed_instance_arm(
        &self,
        arm: &SemanticExpression,
        declared: &TypeConstraint,
    ) -> Option<SemanticExpression> {
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &arm.kind
        {
            if name.as_ref() == "Default" && arguments.is_empty() {
                return Some(with_type(arm, declared.clone()));
            }
        }
        self.as_closed_instance(arm, declared)
    }

    fn nullable_inner(nullable: &TypeKey, evidence: &EvidenceSet) -> Option<TypeConstraint> {
        if nullable.generic_arguments.len() == 1 {
            return Some(Self::value_of(&nullable.generic_arguments[0], evidence));
        }
        let name: &str = nullable.name.as_ref();
        let open = name.find('<')?;
        if open > 0 && name.ends_with('>') {
            let inner = &name[open + 1..name.len() - 1];
            let key_name = match inner {
                "sbyte" => "SByte",
                "byte" => "Byte",
                "short" => "Int16",
                "ushort" => "UInt16",
                "int" => "Int32",
                "uint" => "UInt32",
                "long" => "Int64",
                "ulong" => "UInt64",
                "float" => "Single",
                "double" => "Double",
                _ => return None,
            };
            return Some(Self::value_of(
                &TypeKey::new(nullable.assembly.clone(), "System", key_name),
                evidence,
            ));
        }
        None
    }

    pub(crate) fn value_of(ty: &TypeKey, evidence: &EvidenceSet) -> TypeConstraint {
        Self::try_by_ref_referent_value_type(ty, evidence).unwrap_or_else(|| {
            TypeConstraint::ManagedValue {
                ty: ty.clone(),
                evidence: evidence.clone(),
            }
        })
    }

    pub(crate) fn try_by_ref_call_value_type(
        expression: &SemanticExpression,
    ) -> Option<TypeConstraint> {
        let SemanticExpressionKind::Call {
            method,
            arguments,
            parameter_types,
            ..
        } = &expression.kind
        else {
            return None;
        };
        let TypeConstraint::ManagedByRef {
            ty: Some(referent),
            evidence,
            ..
        } = &expression.ty
        else {
            return None;
        };
        if let Some(method) = method {
            let declaring = method.declaring_type.clone();
            let is_unsafe = matches!(
                declaring.namespace.as_ref(),
                "System.Runtime.CompilerServices" | "Internal.Runtime.CompilerServices"
            ) && declaring.name.as_ref() == "Unsafe";
            if is_unsafe {
                let unsafe_name = method.name.as_ref();
                let is_add_like = unsafe_name == "Add"
                    || unsafe_name.starts_with("Add`")
                    || unsafe_name.starts_with("Add<");
                if is_add_like && arguments.len() == 2 {
                    let first_arg = Self::unwrap_address_of(&arguments[0]);
                    let mut first_arg = first_arg;
                    loop {
                        if let Some((op, operand)) = unary_parts(&first_arg) {
                            if matches!(op, "address_of" | "byref" | "&") {
                                first_arg = Self::unwrap_address_of(operand);
                                continue;
                            }
                        }
                        break;
                    }
                    let has_by_ref_first_param = !parameter_types.is_empty()
                        && matches!(
                            &parameter_types[0],
                            TypeConstraint::ManagedByRef { ty, .. }
                                if ty.as_ref().is_none_or(|key| {
                                    !khymics_passes::semantics::fully_shared_generic_abi::FullySharedGenericAbi::contains_marker(
                                        Some(key.name.as_ref()),
                                    )
                                })
                        );
                    let is_ref_lvalue = has_by_ref_first_param
                        && match &first_arg.kind {
                            SemanticExpressionKind::Local { .. }
                            | SemanticExpressionKind::Parameter { .. }
                            | SemanticExpressionKind::ArrayElement { .. }
                            | SemanticExpressionKind::Field { .. } => true,
                            SemanticExpressionKind::Call { .. } => {
                                matches!(&first_arg.ty, TypeConstraint::ManagedByRef { .. })
                            }
                            _ => false,
                        };
                    if !is_ref_lvalue {
                        // 非左值首参在 EmitCall 中统一走 `(nint)Unsafe.Add<T>((void*)(nint)ptr, offset)` 重载，C# 返回类型为 nint 而非解引用后的 T！
                        return Some(TypeConstraint::Integer {
                            width: 64,
                            signedness: Signedness::Signed,
                            evidence: evidence.clone(),
                            is_character: false,
                            is_zero_literal: false,
                        });
                    }
                }

                return Some(Self::value_of(referent, evidence));
            }
        }
        Self::try_by_ref_referent_value_type(referent, evidence)
    }

    fn try_by_ref_referent_value_type(
        referent: &TypeKey,
        evidence: &EvidenceSet,
    ) -> Option<TypeConstraint> {
        if (referent.namespace.as_ref() == "System"
            && matches!(referent.name.as_ref(), "IntPtr" | "UIntPtr"))
            || (!referent.generic_arguments.is_empty() && !referent.name.ends_with('*'))
        {
            return None;
        }
        ByRefParameterAccessFolding::try_primitive_view(referent, evidence)
    }

    fn unwrap_typed_pointer_receiver(
        &self,
        receiver: &SemanticExpression,
    ) -> SemanticExpression {
        let mut current = receiver.clone();
        for _depth in 0..4 {
            let ty = self.type_of(&current);
            if matches!(
                &ty,
                TypeConstraint::NativePointer { pointee: Some(pointee), .. }
                    if matches!(pointee.as_ref(), TypeConstraint::ManagedValue { .. })
            ) && CSharpTypeRenderer::is_pointer(&ty)
            {
                return current;
            }
            if let SemanticExpressionKind::Unary { operator, operand } = &current.kind {
                if matches!(
                    operator.as_ref(),
                    "cast"
                        | "copy"
                        | "zero_extend"
                        | "sign_extend"
                        | "pointer_to_int"
                        | "int_to_pointer"
                ) {
                    current = (**operand).clone();
                    continue;
                }
            }
            break;
        }
        let ty = self.type_of(&current);
        if matches!(
            &ty,
            TypeConstraint::NativePointer { pointee: Some(pointee), .. }
                if matches!(pointee.as_ref(), TypeConstraint::ManagedValue { .. })
        ) && CSharpTypeRenderer::is_pointer(&ty)
        {
            current
        } else {
            receiver.clone()
        }
    }

    fn try_split_incompatible_select_receiver_call(
        &self,
        call: &SemanticExpression,
    ) -> Option<TokenStream> {
        let SemanticExpressionKind::Call {
            method: Some(method),
            receiver: Some(receiver),
            dispatch,
            ..
        } = &call.kind
        else {
            return None;
        };
        if matches!(dispatch, CallDispatch::Base) || method.name.as_ref() == ".ctor" {
            return None;
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &receiver.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "ssa.select" | "cselect") || arguments.len() != 3 {
            return None;
        }
        let peel_arm_cast = |arm: &SemanticExpression| -> SemanticExpression {
            let mut current = arm.clone();
            while let SemanticExpressionKind::Unary { operator, operand } = &current.kind {
                if !matches!(operator.as_ref(), "cast" | "as") {
                    break;
                }
                let inner_ty = self.type_of(operand);
                let peelable = matches!(
                    &inner_ty,
                    TypeConstraint::ManagedReference { ty: Some(key), .. }
                        if !key.name.is_empty() && !Self::is_system_object_type(key)
                );
                if !peelable {
                    break;
                }
                current = (**operand).clone();
            }
            current
        };
        let arm_true = peel_arm_cast(&arguments[1]);
        let arm_false = peel_arm_cast(&arguments[2]);
        let incompatible = |arm: &SemanticExpression| -> Option<TypeKey> {
            let key = type_key_of(&self.type_of(arm))?;
            if key.name.is_empty() || Self::is_system_object_type(&key) {
                return None;
            }
            if TypeKey::same_definition(&key, &method.declaring_type) {
                return None;
            }
            let arm_to_decl = type_hierarchy(&key, &method.declaring_type);
            let decl_to_arm = type_hierarchy(&method.declaring_type, &key);
            (arm_to_decl == Some(false) && decl_to_arm == Some(false)).then_some(key)
        };
        let true_incompat = incompatible(&arm_true);
        let false_incompat = incompatible(&arm_false);
        if true_incompat.is_none() && false_incompat.is_none() {
            return None;
        }
        let true_method = true_incompat.map(|key| {
            let mut overridden = method.clone();
            overridden.declaring_type = key;
            overridden.token = None;
            overridden
        });
        let false_method = false_incompat.map(|key| {
            let mut overridden = method.clone();
            overridden.declaring_type = key;
            overridden.token = None;
            overridden
        });
        let build_call =
            |arm: &SemanticExpression, method_override: Option<MethodKey>| -> SemanticExpression {
                let mut rebuilt = call.clone();
                if let SemanticExpressionKind::Call {
                    receiver: receiver_slot,
                    method: method_slot,
                    ..
                } = &mut rebuilt.kind
                {
                    *receiver_slot = Some(Arc::new(arm.clone()));
                    if let Some(overridden) = method_override {
                        *method_slot = Some(overridden);
                    }
                }
                rebuilt
            };
        let true_call = build_call(&arm_true, true_method);
        let false_call = build_call(&arm_false, false_method);
        let condition = &arguments[0];
        let cond_syntax = self.coerced(
            condition,
            &int_type(1, Signedness::Unsigned, &condition.evidence),
        );
        Some(paren(conditional_stream(
            paren(cond_syntax),
            self.emit_call(&true_call),
            self.emit_call(&false_call),
        )))
    }

    fn resolve_unsafe_generic_key(
        usage: Option<&MethodKey>,
        method: &MethodKey,
    ) -> Option<TypeKey> {
        let pick = |key: &TypeKey| -> Option<TypeKey> {
            if khymics_passes::semantics::fully_shared_generic_abi::FullySharedGenericAbi::contains_marker(
                Some(key.name.as_ref()),
            ) {
                None
            } else {
                Some(key.clone())
            }
        };
        if let Some(key) = usage
            .and_then(|usage| usage.generic_arguments.first())
            .and_then(pick)
        {
            return Some(key);
        }
        if let Some(key) = method.generic_arguments.first().and_then(pick) {
            return Some(key);
        }
        CSharpTypeRenderer::parse_printed_method_arguments(
            method.name.as_ref(),
            method.declaring_type.assembly.as_ref(),
        )
        .first()
        .and_then(pick)
    }

    fn unwrap_address_of(expression: &SemanticExpression) -> SemanticExpression {
        let mut current = expression.clone();
        while let SemanticExpressionKind::AddressOf { target } = &current.kind {
            current = (**target).clone();
        }
        current
    }

    fn type_keys_match_exactly(left: &TypeKey, right: &TypeKey) -> bool {
        if left.namespace != right.namespace
            || left.name != right.name
            || left.generic_arguments.len() != right.generic_arguments.len()
        {
            return false;
        }
        left.generic_arguments
            .iter()
            .zip(right.generic_arguments.iter())
            .all(|(a, b)| Self::type_keys_match_exactly(a, b))
    }

    fn is_direct_writable_by_ref_storage(&self, target: &SemanticExpression) -> bool {
        match &target.kind {
            SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::ArrayElement { .. } => true,
            SemanticExpressionKind::Field {
                key,
                is_static,
                ..
            } => {
                Self::can_emit_field_directly(target)
                    && !(CSharpNames::backing_property(Some(key.name.as_ref())).is_some()
                        && !self.own_accessor_field(target))
                    && self
                        .try_project_external_private_field(&key.declaring_type, key.name.as_ref())
                        .is_none()
                    && !(!*is_static
                        && CSharpTypeRenderer::is_nullable(&key.declaring_type)
                        && matches!(key.name.as_ref(), "hasValue" | "has_value" | "value"))
                    && !(!*is_static
                        && Self::is_span_type(&key.declaring_type)
                        && matches!(key.name.as_ref(), "_pointer" | "_length"))
                    && !(!*is_static
                        && key.name.as_ref() == "_value"
                        && Self::is_by_reference_type(&key.declaring_type))
            }
            _ => false,
        }
    }

    fn is_eligible_by_ref_target(
        &self,
        target: &SemanticExpression,
        by_ref: &TypeConstraint,
    ) -> bool {
        let TypeConstraint::ManagedByRef {
            ty: expected_key,
            evidence,
            ..
        } = by_ref
        else {
            return false;
        };
        let is_variable = match &target.kind {
            SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::ArrayElement { .. } => true,
            SemanticExpressionKind::Field {
                key,
                is_static,
                ..
            } => {
                Self::can_emit_field_directly(target)
                    && !(CSharpNames::backing_property(Some(key.name.as_ref())).is_some()
                        && !self.own_accessor_field(target))
                    && self
                        .try_project_external_private_field(&key.declaring_type, key.name.as_ref())
                        .is_none()
                    && !(!*is_static
                        && CSharpTypeRenderer::is_nullable(&key.declaring_type)
                        && matches!(key.name.as_ref(), "hasValue" | "has_value" | "value"))
                    && !(!*is_static
                        && Self::is_span_type(&key.declaring_type)
                        && matches!(key.name.as_ref(), "_pointer" | "_length"))
                    && !(!*is_static
                        && key.name.as_ref() == "_value"
                        && Self::is_by_reference_type(&key.declaring_type))
                    && !(*is_static
                        && key.name.as_ref() == "Instance"
                        && key.declaring_type.namespace.as_ref() == "System.Linq"
                        && key.declaring_type.name.starts_with("EmptyEnumerable"))
            }
            SemanticExpressionKind::Call { .. }
                if matches!(target.ty, TypeConstraint::ManagedByRef { .. }) =>
            {
                true
            }
            _ => false,
        };
        if !is_variable {
            return false;
        }
        let Some(expected_key) = expected_key else {
            return true;
        };
        let actual_type = self.type_of(target);
        if matches!(
            target.kind,
            SemanticExpressionKind::Parameter { index: -1, .. }
        ) {
            if let Some(this_key) = type_key_of(&actual_type) {
                if TypeKey::same_definition(&this_key, expected_key)
                    || (TypeKey::same_assembly_or_core_lib(
                        this_key.assembly.as_ref(),
                        expected_key.assembly.as_ref(),
                    ) && this_key.arity() == expected_key.arity()
                        && khymics_passes::semantics::compiler_generated_names::CompilerGeneratedNames::same(
                            &this_key.full_name(),
                            &expected_key.full_name(),
                        ))
                {
                    return true;
                }
            }
        }
        let expected_name = if expected_key.name.is_empty() {
            None
        } else {
            Some(CSharpTypeRenderer::render_name_key(expected_key))
        };
        let actual_name = match &actual_type {
            TypeConstraint::ManagedByRef { ty: Some(key), .. } => {
                if key.name.is_empty() {
                    None
                } else {
                    Some(CSharpTypeRenderer::render_name_key(key))
                }
            }
            _ => {
                if matches!(&actual_type, TypeConstraint::ManagedByRef { ty: None, .. }) {
                    None
                } else {
                    Some(CSharpTypeRenderer::render_name(&actual_type))
                }
            }
        };
        if actual_name != expected_name {
            return false;
        }
        let _ = evidence;
        if let Some(actual_key) = type_key_of(&actual_type) {
            return Self::type_keys_match_exactly(&actual_key, expected_key);
        }
        true
    }

    pub(crate) fn retype_enum_tree(
        &self,
        value: &SemanticExpression,
        target: &TypeConstraint,
    ) -> Option<SemanticExpression> {
        if !CSharpLiteralTyping::is_enum_target(target, self.enums_ref()) {
            return None;
        }
        let owned: SemanticExpression;
        let unwrapped: &SemanticExpression =
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &value.kind
            {
                if name.as_ref() == "abi.return_cast" && arguments.len() == 1 {
                    owned = arguments[0].clone();
                    &owned
                } else {
                    value
                }
            } else {
                value
            };
        if matches!(unwrapped.kind, SemanticExpressionKind::Constant { .. }) {
            return None;
        }
        let target_name = CSharpTypeRenderer::render_name(target);
        self.retype_enum_node(unwrapped, target, &target_name)
    }

    fn retype_enum_node(
        &self,
        expr: &SemanticExpression,
        target: &TypeConstraint,
        target_name: &str,
    ) -> Option<SemanticExpression> {
        match &expr.kind {
            SemanticExpressionKind::Constant { .. } => {
                CSharpLiteralTyping::retpe(expr, target, self.enums_ref())
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ssa.select" | "cselect") && arguments.len() == 3 => {
                let left = self.retype_enum_node(&arguments[1], target, target_name);
                let right = self.retype_enum_node(&arguments[2], target, target_name);
                let mut cloned = expr.clone();
                let replace = |cloned: &mut SemanticExpression,
                               new_args: [SemanticExpression; 3]| {
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        arguments: args, ..
                    } = &mut cloned.kind
                    {
                        *args = Arc::from(new_args);
                    }
                    cloned.ty = target.clone();
                };
                if let (Some(left), Some(right)) = (left.clone(), right.clone()) {
                    replace(&mut cloned, [arguments[0].clone(), left, right]);
                    return Some(cloned);
                }
                if let Some(left) = left {
                    if CSharpTypeRenderer::render_name(&self.type_of(&arguments[2])) == target_name
                    {
                        replace(
                            &mut cloned,
                            [arguments[0].clone(), left, arguments[2].clone()],
                        );
                        return Some(cloned);
                    }
                }
                if let Some(right) = right {
                    if CSharpTypeRenderer::render_name(&self.type_of(&arguments[1])) == target_name
                    {
                        replace(
                            &mut cloned,
                            [arguments[0].clone(), arguments[1].clone(), right],
                        );
                        return Some(cloned);
                    }
                }
                None
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "const.lookup" && arguments.len() >= 3 => {
                let mut new_args: Vec<SemanticExpression> = arguments.to_vec();
                for slot in new_args.iter_mut().skip(1) {
                    let retyped = self.retype_enum_node(slot, target, target_name)?;
                    *slot = retyped;
                }
                let mut cloned = expr.clone();
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    arguments: args, ..
                } = &mut cloned.kind
                {
                    *args = Arc::from(new_args);
                }
                cloned.ty = target.clone();
                Some(cloned)
            }
            _ => None,
        }
    }

    fn emits_as_boolean(&self, value: &SemanticExpression) -> bool {
        CSharpTypeRenderer::render_name(&self.type_of(value)) == "bool"
            || matches!(
                &value.kind,
                SemanticExpressionKind::Binary { operator, .. }
                    if matches!(operator.as_ref(), "<" | "<=" | ">" | ">=" | "==" | "!=" | "&&" | "||")
            )
            || matches!(
                &value.kind,
                SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "!"
            )
    }

    pub(crate) fn try_emit_boolean_as(
        &self,
        value: &SemanticExpression,
        target: &TypeConstraint,
    ) -> Option<TokenStream> {
        let owned: SemanticExpression;
        let core: &SemanticExpression =
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &value.kind
            {
                if name.as_ref() == "abi.return_cast" && arguments.len() == 1 {
                    owned = arguments[0].clone();
                    &owned
                } else {
                    value
                }
            } else {
                value
            };
        if !self.emits_as_boolean(core) || CSharpTypeRenderer::render_name(target) == "bool" {
            return None;
        }
        let arm: TypeConstraint = match target {
            TypeConstraint::Enum { ty: key, .. }
                if self.enums_ref().is_none()
                    || self.enums_ref().is_some_and(|e| e.is_enum(key)) =>
            {
                target.clone()
            }
            TypeConstraint::ManagedValue { ty: key, .. }
                if self.enums_ref().is_some_and(|e| e.is_enum(key)) =>
            {
                target.clone()
            }
            TypeConstraint::Integer {
                width: 32 | 64,
                signedness,
                is_character: false,
                ..
            } if !matches!(signedness, Signedness::Unsigned) => {
                int_type(32, Signedness::Signed, target.evidence())
            }
            TypeConstraint::Float { .. } => target.clone(),
            _ => return None,
        };
        let arm_stream = |bit: i32| {
            let constant = make_constant(
                ConstValue::I32(bit),
                int_type(32, Signedness::Signed, &core.evidence),
                &core.evidence,
            );
            let typed =
                CSharpLiteralTyping::retpe(&constant, &arm, self.enums_ref()).unwrap_or(constant);
            self.emit(&typed)
        };
        let condition = self.emit(core);
        let condition = if condition_needs_paren(&condition) {
            paren(condition)
        } else {
            condition
        };
        Some(conditional_stream(condition, arm_stream(1), arm_stream(0)))
    }

    /// <summary>byref 形参写成 <c>out x</c> / <c>ref x</c>。</summary>
    fn emit_argument(
        &self,
        call: &SemanticExpression,
        argument: &SemanticExpression,
        index: usize,
    ) -> TokenStream {
        let SemanticExpressionKind::Call {
            parameter_types, ..
        } = &call.kind
        else {
            return self.as_declared(call, argument, index);
        };
        if let Some(handled) =
            self.emit_call_or_ctor_argument(parameter_types, argument, index)
        {
            return handled;
        }
        self.as_declared(call, argument, index)
    }

    fn emit_call_or_ctor_argument(
        &self,
        parameter_types: &[TypeConstraint],
        argument: &SemanticExpression,
        index: usize,
    ) -> Option<TokenStream> {
        // in 形参在调用点可以不写 in：按形参的值类型写，不加关键字。
        if !parameter_types.is_empty() && index < parameter_types.len() {
            if let TypeConstraint::ManagedByRef {
                ty: in_ty,
                direction: ByRefDirection::In,
                evidence: read_only_evidence,
                ..
            } = &parameter_types[index]
            {
                let argument = Self::unwrap_address_of(argument);
                let in_target: TypeConstraint = match in_ty {
                    None => argument.ty.clone(),
                    Some(key) => {
                        let argument_type = self.type_of(&argument);
                        let same_definition = matches!(
                            &argument_type,
                            TypeConstraint::ManagedReference { ty: Some(arg_ref), .. }
                                | TypeConstraint::ManagedValue { ty: arg_ref, .. }
                                if TypeKey::same_definition(arg_ref, key)
                        );
                        if same_definition {
                            argument_type
                        } else {
                            ManagedArrayType::constraint_of_with(
                                key,
                                read_only_evidence,
                                Some(&|key| CSharpCoercion::is_value_type(key)),
                            )
                        }
                    }
                };
                let mut copy: Vec<TypeConstraint> = parameter_types.to_vec();
                copy[index] = in_target;
                return Some(self.as_declared_params(&copy, &argument, index));
            }
        }
        // 枚举局部的 value__ 交给整数形参：交出的是这个变量本身。
        let enum_storage_owned: SemanticExpression;
        let mut argument_owned: &SemanticExpression = argument;
        if !parameter_types.is_empty() && index < parameter_types.len() {
            if let TypeConstraint::ManagedByRef {
                ty: Some(integer_referent),
                ..
            } = &parameter_types[index]
            {
                if let SemanticExpressionKind::Field { key, .. } = &argument.kind {
                    if key.name.as_ref() == "value__" {
                        if let Some(enum_storage) =
                            DeclaredMemberCollector::by_ref_local(argument, integer_referent)
                        {
                            if matches!(self.type_of(&enum_storage), TypeConstraint::Integer { .. })
                            {
                                enum_storage_owned = enum_storage;
                                argument_owned = &enum_storage_owned;
                            }
                        }
                    }
                }
            }
        }
        let argument = argument_owned;
        if !parameter_types.is_empty() && index < parameter_types.len() {
            if let TypeConstraint::ManagedByRef {
                direction,
                ty: by_ref_ty,
                evidence,
                ..
            } = &parameter_types[index]
            {
                let unwrapped = Self::unwrap_address_of(argument);
                if matches!(unwrapped.kind, SemanticExpressionKind::Local { .. })
                    && matches!(direction, ByRefDirection::Out)
                    && self.declares(&unwrapped)
                {
                    let out_decl_type = match by_ref_ty {
                        Some(out_key) => CSharpTypeRenderer::render_storage(
                            &ManagedArrayType::constraint_of_with(
                                out_key,
                                evidence,
                                Some(&|key| CSharpCoercion::is_value_type(key)),
                            ),
                        ),
                        None => CSharpTypeRenderer::render_storage(&self.type_of(&unwrapped)),
                    };
                    let mut declaration = out_decl_type;
                    declaration.token(self.names.local(&unwrapped));
                    return Some(with_ref_kind(declaration, "out"));
                }
                if self.is_eligible_by_ref_target(&unwrapped, &parameter_types[index]) {
                    let value = if matches!(unwrapped.kind, SemanticExpressionKind::Field { .. }) {
                        self.emit_field(&unwrapped, true)
                    } else {
                        self.emit(&unwrapped)
                    };
                    return Some(with_ref_kind(value, Self::by_ref_keyword(*direction)));
                }
                // Unity `[In] ref T` 绑定以及单字段值类型闭包：
                // C# 12+ 标准 `Unsafe.As<TActual, TExpected>(ref lvalue)` / `Unsafe.AsRef<TExpected>(rvalue)`。
                if matches!(direction, ByRefDirection::Ref) {
                    if let Some(expected_key) = by_ref_ty {
                        if !CSharpTypeRenderer::is_open_definition(&parameter_types[index])
                            && !CSharpCoercion::is_unbound_type_parameter(expected_key)
                            && CSharpTypeRenderer::is_direct_type_name(expected_key)
                            && self.is_nameable_here(expected_key)
                        {
                            let target_constraint = ManagedArrayType::constraint_of_with(
                                expected_key,
                                evidence,
                                Some(&|key| CSharpCoercion::is_value_type(key)),
                            );
                            let expected_type_syntax =
                                CSharpTypeRenderer::render_storage(&target_constraint);
                            let actual_type = self.type_of(&unwrapped);
                            if self.is_direct_writable_by_ref_storage(&unwrapped)
                                && !CSharpTypeRenderer::is_open_definition(&actual_type)
                                && !type_key_of(&actual_type).is_some_and(|unbound| {
                                    CSharpCoercion::is_unbound_type_parameter(&unbound)
                                })
                            {
                                if let Some((_, sole_field_type)) =
                                    CSharpCoercion::sole_field_key(expected_key)
                                {
                                    if CSharpTypeRenderer::render_name(&actual_type)
                                        == CSharpTypeRenderer::render_name(&sole_field_type)
                                    {
                                        let actual_type_syntax =
                                            CSharpTypeRenderer::render_storage(&actual_type);
                                        let lvalue = if matches!(
                                            unwrapped.kind,
                                            SemanticExpressionKind::Field { .. }
                                        ) {
                                            self.emit_field(&unwrapped, true)
                                        } else {
                                            self.emit(&unwrapped)
                                        };
                                        let as_call = call_tokens(
                                            member_access_stream(
                                                token_stream_from_text(
                                                    "System.Runtime.CompilerServices.Unsafe",
                                                ),
                                                generic_name_stream(
                                                    "As",
                                                    vec![actual_type_syntax, expected_type_syntax],
                                                ),
                                            ),
                                            vec![with_ref_kind(lvalue, "ref")],
                                        );
                                        return Some(with_ref_kind(as_call, "ref"));
                                    }
                                }
                            }
                            let mut copy: Vec<TypeConstraint> = parameter_types.to_vec();
                            copy[index] = target_constraint;
                            let coerced_value =
                                self.as_declared_params(&copy, &unwrapped, index);
                            let as_ref_call = call_tokens(
                                member_access_stream(
                                    token_stream_from_text(
                                        "System.Runtime.CompilerServices.Unsafe",
                                    ),
                                    generic_name_stream("AsRef", vec![expected_type_syntax]),
                                ),
                                vec![coerced_value],
                            );
                            return Some(with_ref_kind(as_ref_call, "ref"));
                        }
                    }
                }
            }
        }
        None
    }

    fn by_ref_keyword(direction: ByRefDirection) -> &'static str {
        match direction {
            ByRefDirection::Out => "out",
            ByRefDirection::In => "in",
            _ => "ref",
        }
    }

    /// <summary>委托 Invoke 按种类写回源码写法。</summary>
    fn try_emit_delegate_invoke(&self, call: &SemanticExpression) -> Option<TokenStream> {
        let SemanticExpressionKind::Call {
            method,
            receiver,
            arguments,
            ..
        } = &call.kind
        else {
            return None;
        };
        let receiver = receiver.as_ref()?;
        if !self.looks_like_delegate_invoke(call, receiver) {
            return None;
        }
        let ty: Option<TypeKey> = type_key_of(&self.type_of(receiver))
            .or_else(|| method.as_ref().map(|m| m.declaring_type.clone()));
        let trimmed = self.trim_delegate_arguments(arguments, ty.as_ref());
        let target = self.emit_delegate_receiver(receiver, ty.as_ref());
        let mut trimmed_call = call.clone();
        if let SemanticExpressionKind::Call {
            arguments: args, ..
        } = &mut trimmed_call.kind
        {
            *args = Arc::from(trimmed.clone());
        }
        let call_args: Vec<TokenStream> = trimmed
            .iter()
            .enumerate()
            .map(|(i, argument)| self.emit_argument(&trimmed_call, argument, i))
            .collect();
        if ty
            .as_ref()
            .is_some_and(|key| DelegateInvokeFolding::prefer_callable_syntax(key, None))
        {
            return Some(call_tokens(target, call_args));
        }
        Some(call_tokens(member_access(target, "Invoke"), call_args))
    }

    fn looks_like_delegate_invoke(
        &self,
        call: &SemanticExpression,
        receiver: &SemanticExpression,
    ) -> bool {
        if self.is_reflection_or_component_invoke(call, receiver) {
            return false;
        }
        let SemanticExpressionKind::Call {
            method,
            display_name,
            dispatch,
            ..
        } = &call.kind
        else {
            return false;
        };
        let name: &str = method
            .as_ref()
            .map(|m| m.name.as_ref())
            .unwrap_or_else(|| tail_name(display_name));
        if name != "Invoke" {
            return false;
        }
        if matches!(dispatch, CallDispatch::Delegate) {
            return true;
        }
        let receiver_type = type_key_of(&self.type_of(receiver));
        match method {
            None => {
                receiver_type.is_none()
                    || receiver_type
                        .as_ref()
                        .is_some_and(|t| DelegateTypes::is_delegate(t, None))
            }
            Some(method) => {
                receiver_type
                    .as_ref()
                    .is_some_and(|t| DelegateTypes::is_delegate(t, None))
                    || DelegateTypes::is_delegate(&method.declaring_type, None)
            }
        }
    }

    /// <summary><c>MethodInfo.Invoke</c> 和 <c>MonoBehaviour.Invoke(string, float)</c> 不是委托调用。</summary>
    fn is_reflection_or_component_invoke(
        &self,
        call: &SemanticExpression,
        receiver: &SemanticExpression,
    ) -> bool {
        let receiver_type =
            type_key_of(&self.type_of(receiver)).or_else(|| type_key_of(&receiver.ty));
        if let Some(typed) = &receiver_type {
            if DelegateTypes::is_delegate(typed, None) {
                return false;
            }
        }
        if Self::is_method_info_name(receiver_type.as_ref().map(|t| t.name.as_ref())) {
            return true;
        }
        let SemanticExpressionKind::Call { method, .. } = &call.kind else {
            return false;
        };
        let declaring = method.as_ref().map(|m| m.declaring_type.name.as_ref());
        Self::is_method_info_name(declaring)
            || matches!(
                declaring,
                Some("MonoBehaviour" | "UnityEngine.MonoBehaviour")
            )
    }

    fn is_method_info_name(name: Option<&str>) -> bool {
        matches!(
            DelegateInvokeFolding::simple_type_name(name).as_deref(),
            Some("MethodInfo" | "RuntimeMethodInfo")
        )
    }

    fn emit_delegate_receiver(
        &self,
        receiver: &SemanticExpression,
        ty: Option<&TypeKey>,
    ) -> TokenStream {
        if let SemanticExpressionKind::Lambda { delegate_type, .. } = &receiver.kind {
            return paren(self.emit_typed_delegate_lambda(receiver, delegate_type.as_ref().or(ty)));
        }
        if self.can_invoke_directly(receiver) {
            return self.member_receiver(receiver);
        }
        if let Some(key) = ty {
            if CSharpTypeRenderer::is_direct_type_name(key)
                && self.is_nameable_here(key)
                && self.needs_receiver_cast(receiver)
            {
                return self.receiver_as(receiver, key);
            }
        }
        self.member_receiver(receiver)
    }

    fn emit_typed_delegate_lambda(
        &self,
        lambda: &SemanticExpression,
        delegate_key: Option<&TypeKey>,
    ) -> TokenStream {
        let delegate_type_syntax: TokenStream = match delegate_key {
            Some(dk)
                if CSharpTypeRenderer::is_direct_type_name(dk)
                    && self.is_nameable_here(dk)
                    && !(dk.namespace.as_ref() == "System"
                        && matches!(
                            dk.name.as_ref(),
                            "Delegate" | "MulticastDelegate" | "Object"
                        )) =>
            {
                CSharpTypeRenderer::render(&TypeConstraint::ManagedReference {
                    ty: Some(dk.clone()),
                    evidence: lambda.evidence.clone(),
                })
            }
            _ => {
                let SemanticExpressionKind::Lambda { parameters, .. } = &lambda.kind else {
                    return self.emit(lambda);
                };
                let has_return = !Self::is_void_like_lambda(lambda);
                let mut param_types: Vec<TokenStream> = parameters
                    .iter()
                    .map(|p| CSharpTypeRenderer::render_storage(&p.ty))
                    .collect();
                if has_return {
                    let return_type = Self::try_lambda_return_type(lambda)
                        .map(|rt| CSharpTypeRenderer::render_storage(&rt))
                        .unwrap_or_else(|| ts(&["object"]));
                    param_types.push(return_type);
                    qualified_generic_name_stream("System", "Func", param_types)
                } else if param_types.is_empty() {
                    token_stream_from_text("System.Action")
                } else {
                    qualified_generic_name_stream("System", "Action", param_types)
                }
            }
        };
        let typed_params = match &lambda.kind {
            SemanticExpressionKind::Lambda { parameters, .. } => {
                !parameters.is_empty()
                    && parameters.iter().all(|p| {
                        !matches!(
                            p.ty,
                            TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
                        )
                    })
            }
            _ => false,
        };
        cast_stream(
            delegate_type_syntax,
            paren(self.emit_lambda(lambda, typed_params)),
        )
    }

    fn is_void_like_lambda(lambda: &SemanticExpression) -> bool {
        Self::try_lambda_return_type(lambda).is_none()
    }

    fn try_lambda_return_type(lambda: &SemanticExpression) -> Option<TypeConstraint> {
        let SemanticExpressionKind::Lambda {
            body,
            structured_body,
            ..
        } = &lambda.kind
        else {
            return None;
        };
        if let Some(structured) = structured_body.as_deref() {
            if let Some(return_type) = Self::find_structured_return_type(structured) {
                return Some(return_type);
            }
        }
        for statement in body.iter() {
            if let SemanticStatementKind::Return {
                value: Some(value), ..
            } = &statement.kind
            {
                return Some(value.ty.clone());
            }
        }
        None
    }

    fn find_structured_return_type(statement: &StructuredStatement) -> Option<TypeConstraint> {
        match statement {
            StructuredStatement::Semantic { statement, .. } => match &statement.kind {
                SemanticStatementKind::Return {
                    value: Some(value), ..
                } => Some(value.ty.clone()),
                _ => None,
            },
            StructuredStatement::Block { statements, .. } => statements
                .iter()
                .find_map(Self::find_structured_return_type),
            StructuredStatement::If {
                then, otherwise, ..
            } => Self::find_structured_return_type(then).or_else(|| {
                otherwise
                    .as_deref()
                    .and_then(Self::find_structured_return_type)
            }),
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. }
            | StructuredStatement::ForEach { body, .. }
            | StructuredStatement::Using { body, .. }
            | StructuredStatement::SwitchCase { body, .. } => {
                Self::find_structured_return_type(body)
            }
            StructuredStatement::Switch {
                cases, default, ..
            } => cases
                .iter()
                .find_map(Self::find_structured_return_type)
                .or_else(|| Self::find_structured_return_type(default)),
            StructuredStatement::Try {
                body,
                handler,
                catches,
                finally,
                ..
            } => Self::find_structured_return_type(body)
                .or_else(|| Self::find_structured_return_type(handler))
                .or_else(|| {
                    catches
                        .iter()
                        .find_map(|clause| Self::find_structured_return_type(&clause.body))
                })
                .or_else(|| {
                    finally
                        .as_deref()
                        .and_then(Self::find_structured_return_type)
                }),
            _ => None,
        }
    }

    fn trim_delegate_arguments(
        &self,
        arguments: &[SemanticExpression],
        ty: Option<&TypeKey>,
    ) -> Vec<SemanticExpression> {
        let Some(ty) = ty else {
            return arguments.to_vec();
        };
        let Some(count) = DelegateInvokeFolding::user_argument_count(ty, None) else {
            return arguments.to_vec();
        };
        let count = count as usize;
        if arguments.len() <= count {
            arguments.to_vec()
        } else {
            arguments[..count].to_vec()
        }
    }

    /// <summary>非虚基类调用。</summary>
    fn emit_base_call(&self, call: &SemanticExpression) -> TokenStream {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            arguments,
            ..
        } = &call.kind
        else {
            return self.emit(call);
        };
        let raw_name: &str = method
            .as_ref()
            .map(|m| m.name.as_ref())
            .unwrap_or_else(|| tail_name(display_name));
        // 基类事件访问器（`base.Ev += h` / `base.Ev -= h`）。
        if let Some((name, is_add)) =
            CSharpNames::event_accessor_full(Some(raw_name), arguments.len() as i32)
        {
            return binary_tokens(
                if is_add { "+=" } else { "-=" },
                member_access(ts(&["base"]), &name),
                self.as_declared(call, &arguments[0], 0),
            );
        }
        // 基类索引器访问器（`base[i]` / `base[i] = v`）。
        if let Some(arity) = CSharpNames::indexer_arity(Some(raw_name), arguments.len() as i32) {
            let arity = arity as usize;
            let indices: Vec<TokenStream> = (0..arity)
                .map(|i| self.as_declared(call, &arguments[i], i))
                .collect();
            let element = element_access_stream(ts(&["base"]), indices);
            return if raw_name.starts_with("set_") {
                binary_tokens(
                    "=",
                    element,
                    self.as_declared(call, &arguments[arguments.len() - 1], arguments.len() - 1),
                )
            } else {
                element
            };
        }
        // 基类属性访问器（`base.Prop` / `base.Prop = v`）。
        if raw_name.starts_with("get_") && raw_name.len() > 4 && arguments.is_empty() {
            return member_access(
                ts(&["base"]),
                &CSharpNames::identifier(Some(&raw_name[4..]), "unknown"),
            );
        }
        if raw_name.starts_with("set_") && raw_name.len() > 4 && arguments.len() == 1 {
            return binary_tokens(
                "=",
                member_access(
                    ts(&["base"]),
                    &CSharpNames::identifier(Some(&raw_name[4..]), "unknown"),
                ),
                self.as_declared(call, &arguments[0], 0),
            );
        }
        let method_name = CSharpNames::method_identifier(Some(raw_name), "UnknownCall");
        let target = member_access_stream(ts(&["base"]), self.member_name(&method_name, call));
        let visible = self.visible_arguments(call);
        call_tokens(
            target,
            visible
                .iter()
                .enumerate()
                .map(|(i, argument)| self.emit_argument(call, argument, i))
                .collect(),
        )
    }

    fn needs_hiding_cast(&self, receiver: &SemanticExpression, call: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Call {
            method,
            arguments,
            dispatch,
            ..
        } = &call.kind
        else {
            return false;
        };
        let Some(method) = method else {
            return false;
        };
        if matches!(dispatch, CallDispatch::Base) {
            return false;
        }
        let Some(held) = type_key_of(&self.type_of(receiver)) else {
            return false;
        };
        !(held.namespace == method.declaring_type.namespace
            && held.name == method.declaring_type.name)
            && (self.sig_hidden_below(&held, method, arguments.len())
                || self.sig_only_explicitly_implemented(&held, method, arguments.len()))
    }

    fn narrowed_declaring_type(receiver: &SemanticExpression, declaring: &TypeKey) -> TypeKey {
        if declaring.name.contains('`') && declaring.generic_arguments.is_empty() {
            if let Some(narrowed) = type_key_of(&receiver.ty) {
                if !narrowed.generic_arguments.is_empty()
                    && narrowed.namespace == declaring.namespace
                    && narrowed.name == declaring.name
                {
                    return narrowed;
                }
            }
            if let Some(array_key) = type_key_of(&receiver.ty) {
                if ManagedArrayType::rank_of_name(array_key.name.as_ref()) == 1
                    && declaring.namespace.as_ref() == "System.Collections.Generic"
                    && matches!(
                        declaring.name.as_ref(),
                        "ICollection`1"
                            | "IList`1"
                            | "IReadOnlyCollection`1"
                            | "IReadOnlyList`1"
                            | "IEnumerable`1"
                    )
                {
                    let elem_name = &array_key.name.as_ref()[..array_key.name.len() - 2];
                    let elem_key = TypeKey {
                        name: Arc::from(elem_name),
                        ..array_key.clone()
                    };
                    return TypeKey {
                        generic_arguments: Arc::from([elem_key]),
                        ..declaring.clone()
                    };
                }
            }
        }
        declaring.clone()
    }

    fn needs_declaring_type_cast(
        &self,
        receiver: &SemanticExpression,
        declaring: &TypeKey,
    ) -> bool {
        if Self::is_system_object_type(declaring) {
            return false;
        }
        if !matches!(receiver.kind, SemanticExpressionKind::Field { .. })
            && self.needs_receiver_cast(receiver)
        {
            return true;
        }
        if let Some(array_held) = type_key_of(&self.type_of(receiver)) {
            if ManagedArrayType::is_array_key(&array_held)
                && matches!(
                    declaring.namespace.as_ref(),
                    "System.Collections" | "System.Collections.Generic"
                )
                && declaring.name.len() >= 2
                && declaring.name.starts_with('I')
                && declaring.name.as_bytes()[1].is_ascii_uppercase()
                && !(declaring.name.contains('`') && declaring.generic_arguments.is_empty())
                && self.is_nameable_here(declaring)
            {
                return true;
            }
        }
        // 写出来的字段访问静态类型是字段的声明类型（metadata），不是 IR 里被类型测试收窄过的类型：
        // `WorldInfo.UISystemController` 声明成接口，收窄成 `UGUISystemController` 后直接点派生成员编不过。
        let held = match &receiver.kind {
            SemanticExpressionKind::Field { key, .. } => CSharpCoercion::field_type()
                .and_then(|lookup| lookup(key))
                .and_then(|ty| type_key_of(&ty))
                .or_else(|| type_key_of(&self.type_of(receiver))),
            _ => type_key_of(&self.type_of(receiver)),
        };
        let Some(held) = held else {
            return false;
        };
        let answer = !TypeKey::same_definition(&held, declaring)
            && !(held.namespace == declaring.namespace && held.name == declaring.name)
            && !(declaring.name.contains('`') && declaring.generic_arguments.is_empty())
            && self.is_nameable_here(declaring)
            && !self.sig_is_assignable_to(&held, declaring)
            && type_hierarchy(&held, declaring) != Some(true)
            && (self.sig_is_assignable_to(declaring, &held)
                || type_hierarchy(declaring, &held) == Some(true));
        answer
    }

    fn needs_enum_integer_cast(
        &self,
        receiver: &SemanticExpression,
        method: Option<&MethodKey>,
    ) -> bool {
        match method {
            Some(method) => {
                self.enums_ref()
                    .is_some_and(|enums| enums.is_enum(&method.declaring_type))
                    && matches!(
                        self.type_of(receiver),
                        TypeConstraint::Integer { width, .. } if width != 1
                    )
            }
            None => false,
        }
    }

    fn needs_primitive_cast(
        &self,
        receiver: &SemanticExpression,
        method: Option<&MethodKey>,
    ) -> bool {
        let Some(method) = method else {
            return false;
        };
        if method.declaring_type.namespace.as_ref() != "System" {
            return false;
        }
        let declared: &str = method.declaring_type.name.as_ref();
        let bits: i32 = match declared {
            "Byte" | "SByte" => 8,
            "Int16" | "UInt16" | "Char" => 16,
            "Int32" | "UInt32" => 32,
            "Int64" | "UInt64" => 64,
            _ => 0,
        };
        if bits == 0 {
            return false;
        }
        let receiver_type = self.type_of(receiver);
        if matches!(receiver_type, TypeConstraint::Enum { .. })
            || match &receiver_type {
                TypeConstraint::ManagedValue { ty: held, .. } => {
                    self.enums_ref().is_some_and(|enums| enums.is_enum(held))
                }
                _ => false,
            }
        {
            return true;
        }
        match receiver_type {
            TypeConstraint::Integer {
                width,
                signedness,
                is_character,
                ..
            } => {
                width > 1
                    && (is_character != (declared == "Char")
                        || width != bits
                        || (signedness == Signedness::Unsigned
                            && !declared.starts_with('U')
                            && !matches!(declared, "Byte" | "Char"))
                        || (signedness == Signedness::Signed
                            && (declared.starts_with('U') || matches!(declared, "Byte" | "Char"))))
            }
            _ => false,
        }
    }

    fn is_system_object_type(ty: &TypeKey) -> bool {
        ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Object"
    }

    fn can_invoke_directly(&self, receiver: &SemanticExpression) -> bool {
        if matches!(receiver.kind, SemanticExpressionKind::Field { .. })
            && CSharpExpressionEmitter::can_emit_field_directly(receiver)
        {
            return true;
        }
        let ty = self.type_of(receiver);
        if matches!(ty, TypeConstraint::Float { .. })
            || matches!(&ty, TypeConstraint::Integer { width, .. } if *width > 1)
        {
            return true;
        }
        if matches!(&ty, TypeConstraint::Integer { width: 1, .. })
            && (matches!(
                receiver.kind,
                SemanticExpressionKind::Parameter { .. }
                    | SemanticExpressionKind::Local { .. }
                    | SemanticExpressionKind::Field { .. }
            ) || matches!(
                &receiver.kind,
                SemanticExpressionKind::Call {
                    method: Some(_),
                    ..
                }
            ))
        {
            return true;
        }
        if let TypeConstraint::ManagedByRef {
            ty: Some(referent), ..
        } = &ty
        {
            if (matches!(
                &receiver.kind,
                SemanticExpressionKind::Call {
                    method: Some(_),
                    ..
                } | SemanticExpressionKind::Parameter { .. }
                    | SemanticExpressionKind::Local { .. }
                    | SemanticExpressionKind::Field { .. }
            )) && CSharpTypeRenderer::is_direct_type_name(referent)
            {
                return true;
            }
        }
        matches!(&ty, TypeConstraint::ManagedValue { ty: key, .. } if CSharpTypeRenderer::is_direct_type_name(key))
            || matches!(&ty, TypeConstraint::Enum { ty: key, .. } if CSharpTypeRenderer::is_direct_type_name(key))
            || matches!(&ty, TypeConstraint::ManagedReference { ty: Some(key), .. } if CSharpTypeRenderer::is_direct_type_name(key))
    }

    fn needs_receiver_cast(&self, receiver: &SemanticExpression) -> bool {
        matches!(
            CSharpTypeRenderer::render_name(&self.type_of(receiver)).as_str(),
            "object" | "void"
        )
    }

    fn is_nameable_here(&self, ty: &TypeKey) -> bool {
        let Some(enclosing) = &self.declaring_type else {
            return true;
        };
        let enclosing_ns: &str = enclosing.namespace.as_ref();
        if enclosing_ns.is_empty() {
            return true;
        }
        let full_name = ty.full_name();
        enclosing_ns != full_name && !enclosing_ns.starts_with(&format!("{full_name}."))
    }

    fn receiver_as(&self, receiver: &SemanticExpression, ty: &TypeKey) -> TokenStream {
        let mut rendered_receiver = self.member_receiver(receiver);
        let mut unwrapped = rendered_receiver.clone();
        while is_parenthesized(&unwrapped) {
            unwrapped = slice_stream(&unwrapped, 1, unwrapped.tokens.len() - 1);
        }
        // C# 9+ 目标定型条件表达式：对 `(TargetType)(cond ? a : b)` 先锚定到接收者静态类型（或 object）。
        if top_level_index(&unwrapped, &["?"]).is_some() {
            let anchor = match self.type_of(receiver) {
                TypeConstraint::ManagedReference {
                    ty: Some(held), ..
                } if self.is_nameable_here(&held) => CSharpTypeRenderer::render(
                    &TypeConstraint::ManagedReference {
                        ty: Some(held),
                        evidence: receiver.evidence.clone(),
                    },
                ),
                _ => token_stream_from_text("object"),
            };
            rendered_receiver = paren(cast_stream(anchor, rendered_receiver));
        }
        paren(cast_to(
            &TypeConstraint::ManagedReference {
                ty: Some(ty.clone()),
                evidence: receiver.evidence.clone(),
            },
            rendered_receiver,
        ))
    }

    fn has_inferable_type_arguments(call: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Call {
            method,
            parameter_types,
            usage_instance,
            ..
        } = &call.kind
        else {
            return false;
        };
        let Some(method) = method else {
            return false;
        };
        method.generic_arity > 0
            && !method.is_constructed()
            && !matches!(method.name.as_ref(), ".ctor" | ".cctor")
            && CSharpTypeRenderer::is_direct_type_name(&method.declaring_type)
            && !parameter_types.is_empty()
            && (parameter_types.iter().any(Self::mentions_type_parameter)
                || usage_instance.as_ref().is_some_and(|u| u.is_constructed()))
    }

    fn mentions_type_parameter(ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                Self::mentions_type_parameter_key(key)
            }
            TypeConstraint::ManagedValue { ty: key, .. } => Self::mentions_type_parameter_key(key),
            TypeConstraint::ManagedByRef { ty: Some(key), .. } => {
                Self::mentions_type_parameter_key(key)
            }
            _ => false,
        }
    }

    fn mentions_type_parameter_key(key: &TypeKey) -> bool {
        SharedGenericUseFolding::is_type_parameter(key)
            || key
                .generic_arguments
                .iter()
                .any(|k| Self::mentions_type_parameter_key(k))
    }

    fn can_emit_method_directly(method: &MethodKey) -> bool {
        (method.generic_arity == 0 || method.is_constructed())
            && !matches!(method.name.as_ref(), ".ctor" | ".cctor")
            && CSharpTypeRenderer::is_direct_type_name(&method.declaring_type)
    }

    /// 构造过的泛型方法调用在 `member_name` 里退成裸名（`Resources.Load(path)` 而不是
    /// `Resources.Load<GameObject>(path)`）：绑到的是非泛型重载，静态类型是 `object`。
    pub(crate) fn call_emits_bare_generic_name(&self, call: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Call {
            method: Some(method),
            arguments,
            ..
        } = &call.kind
        else {
            return false;
        };
        if !method.is_constructed() {
            return false;
        }
        // Only `UnityEngine.Resources.Load`: the lowering resolves it to the
        // generic `Load<T>` overload while the source used the non-generic
        // `Load(string)` returning `Object`, so the coercion must insert the
        // downcast. Other generic methods with a non-generic overload
        // (`Object.Instantiate(Object)`, `GameObjectHelper.CreateObjectFromPrefab`)
        // keep their substituted return type and must not be cast.
        if method.declaring_type.namespace.as_ref() != "UnityEngine"
            || method.declaring_type.name.as_ref() != "Resources"
            || method.name.as_ref() != "Load"
        {
            return false;
        }
        let declared_arity = self.sig_declared_generic_arity(method, arguments.len());
        declared_arity == Some(0)
            || (declared_arity.is_none() && method.token.is_some() && method.generic_arity == 0)
    }

    fn member_name(&self, member: &str, call: &SemanticExpression) -> TokenStream {
        let SemanticExpressionKind::Call {
            method,
            receiver,
            arguments,
            generic_arguments_proven,
            ..
        } = &call.kind
        else {
            return ts(&[member]);
        };
        let Some(method) = method else {
            return ts(&[member]);
        };
        if method.is_constructed() {
            let type_arguments: Vec<TypeKey> = method
                .generic_arguments
                .iter()
                .map(|argument| Self::query_type_argument(member, argument))
                .collect();
            let has_proven_method_arity = *generic_arguments_proven
                && method.generic_arity > 0
                && method.generic_arity as usize == arguments.len();
            let declared_arity = if has_proven_method_arity {
                Some(method.generic_arity)
            } else {
                self.sig_declared_generic_arity(method, arguments.len())
            };
            if !has_proven_method_arity
                && (declared_arity == Some(0)
                    || (declared_arity.is_none()
                        && method.generic_arity == 0
                        && (method.token.is_some() || method.declaring_type.is_constructed())))
            {
                return ts(&[member]);
            }
            let expected_arity = declared_arity.unwrap_or(method.generic_arity);
            if expected_arity > 0 && type_arguments.len() != expected_arity as usize {
                return ts(&[member]);
            }
            let visible_count = self.visible_arguments(call).len();
            let cannot_infer_from_args = arguments.is_empty()
                || visible_count == 0
                || type_arguments.len() > visible_count
                // C# `TryGetInferenceSlots(...) == false` ≙ `None` here.
                || self
                    .sig_try_get_inference_slots(method, arguments.len(), visible_count)
                    .is_none();
            if !type_arguments.iter().all(|argument| {
                Self::can_emit_type_argument(argument)
                    || (*generic_arguments_proven || cannot_infer_from_args)
                        && Self::is_object(argument)
            }) {
                return ts(&[member]);
            }
            if receiver.is_none()
                && visible_count > 0
                && type_arguments
                    .iter()
                    .all(SharedGenericUseFolding::is_type_parameter)
                && (!cannot_infer_from_args
                    || self.sig_can_infer_open_type_arguments(
                        method,
                        arguments.len(),
                        visible_count,
                    ))
                && !self.visible_arguments(call).iter().any(|arg| {
                    matches!(
                        &arg.kind,
                        SemanticExpressionKind::Constant {
                            value: ConstValue::Null,
                            ..
                        }
                    ) || matches!(
                        &arg.kind,
                        SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                            if name.as_ref() == "Default" && arguments.is_empty()
                    )
                })
            {
                return ts(&[member]);
            }
            return generic_name_stream(
                member,
                type_arguments
                    .iter()
                    .map(|argument| {
                        CSharpTypeRenderer::render(&TypeConstraint::ManagedReference {
                            ty: Some(argument.clone()),
                            evidence: call.evidence.clone(),
                        })
                    })
                    .collect(),
            );
        }
        let printed = CSharpTypeRenderer::parse_printed_method_arguments(
            method.name.as_ref(),
            method.declaring_type.assembly.as_ref(),
        );
        if printed.is_empty() {
            return ts(&[member]);
        }
        let printed_args: Vec<TypeKey> = printed
            .iter()
            .map(|argument| Self::query_type_argument(member, argument))
            .collect();
        if !printed_args.iter().all(|argument| {
            Self::can_emit_type_argument(argument)
                && !matches!(
                    argument.name.as_ref(),
                    khymics_passes::semantics::fully_shared_generic_abi::ANY_TYPE_NAME
                        | khymics_passes::semantics::fully_shared_generic_abi::STRUCT_TYPE_NAME
                )
        }) {
            return ts(&[member]);
        }
        // 所有类型形参都能从调用实参推断出来的静态调用保持惯用裸名。
        let constructed = MethodKey {
            name: Arc::from(member),
            generic_arguments: Arc::from(printed_args.clone()),
            ..method.clone()
        };
        let visible_count = self.visible_arguments(call).len();
        if receiver.is_none()
            && visible_count > 0
            // C# `TryGetInferenceSlots(...) == true` ≙ `Some(_)` here.
            && self
                .sig_try_get_inference_slots(&constructed, arguments.len(), visible_count)
                .is_some()
        {
            return ts(&[member]);
        }
        generic_name_stream(
            member,
            printed_args
                .iter()
                .map(|argument| {
                    CSharpTypeRenderer::render(&TypeConstraint::ManagedReference {
                        ty: Some(argument.clone()),
                        evidence: call.evidence.clone(),
                    })
                })
                .collect(),
        )
    }

    fn query_type_argument(member: &str, argument: &TypeKey) -> TypeKey {
        if !SharedGenericUseFolding::is_array_returning_query(Some(member))
            || !argument.name.ends_with("[]")
            || argument.name.len() <= 2
        {
            return argument.clone();
        }
        TypeKey {
            name: Arc::from(&argument.name.as_ref()[..argument.name.len() - 2]),
            ..argument.clone()
        }
    }

    fn is_object(argument: &TypeKey) -> bool {
        argument.namespace.as_ref() == "System"
            && argument.name.as_ref() == "Object"
            && argument.generic_arguments.is_empty()
    }

    fn can_emit_type_argument(argument: &TypeKey) -> bool {
        if argument.namespace.as_ref() == "System" && argument.name.as_ref() == "Object" {
            return false;
        }
        let rendered = CSharpTypeRenderer::render_name(&TypeConstraint::ManagedReference {
            ty: Some(argument.clone()),
            evidence: EvidenceSet::empty(),
        });
        rendered != "object" || argument.name.as_ref() == "Object"
    }

    /// <summary>赋值目标（含 <c>++</c> / 复合赋值的左侧）。</summary>
    pub fn emit_storage(&self, target: &SemanticExpression) -> TokenStream {
        if matches!(target.kind, SemanticExpressionKind::Field { .. }) {
            self.emit_field(target, true)
        } else {
            self.emit(target)
        }
    }

    /// <summary>按引用的位置上的表达式写成 C# 的变量；不是变量时为 null。</summary>
    pub(crate) fn try_emit_variable(&self, expression: &SemanticExpression) -> Option<TokenStream> {
        match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "abi.return_cast" && arguments.len() == 1 => {
                self.try_emit_variable(&arguments[0])
            }
            SemanticExpressionKind::Field { .. } if Self::can_emit_field_directly(expression) => {
                Some(self.emit_field(expression, true))
            }
            SemanticExpressionKind::ArrayElement { .. } => {
                let emitted = self.emit(expression);
                if is_element_access_stream(&emitted) {
                    Some(emitted)
                } else {
                    None
                }
            }
            SemanticExpressionKind::Parameter { .. }
                if ByRefParameterAccessFolding::is_by_ref(expression) =>
            {
                Some(self.emit(expression))
            }
            SemanticExpressionKind::Local { .. } if RefLocalBinding::is_ref_local(expression) => {
                Some(self.emit(expression))
            }
            SemanticExpressionKind::Call { .. }
                if RefLocalBinding::is_by_ref_call(expression).is_some() =>
            {
                Some(self.emit(expression))
            }
            _ => None,
        }
    }

    fn emit_field(&self, field: &SemanticExpression, is_write: bool) -> TokenStream {
        if let Some(length) = self.try_emit_array_length(field) {
            return length;
        }
        if !is_write {
            if let Some(underlying) = self.try_emit_enum_value(field) {
                return underlying;
            }
            if Self::is_primitive_value_field(field) {
                if let SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    ..
                } = &field.kind
                {
                    let inner = self.emit(receiver);
                    return CSharpCoercion::apply(inner, &self.type_of(receiver), &field.ty);
                }
            }
        }
        let SemanticExpressionKind::Field {
            key,
            receiver,
            is_static,
        } = &field.kind
        else {
            return self.emit(field);
        };
        if !Self::can_emit_field_directly(field) {
            let receiver_stream = match receiver {
                None => ts(&["null"]),
                Some(receiver) => self.emit(receiver),
            };
            return Self::emit_generic_intrinsic(
                &field.ty,
                "Invoke",
                vec![
                    string_literal_stream(&format!("field.get:{}", key)),
                    receiver_stream,
                ],
            );
        }
        // System.Linq.EmptyEnumerable<T>.Instance → System.Linq.Enumerable.Empty<T>()。
        if *is_static
            && key.name.as_ref() == "Instance"
            && key.declaring_type.namespace.as_ref() == "System.Linq"
            && key.declaring_type.name.starts_with("EmptyEnumerable")
            && key.declaring_type.generic_arguments.len() == 1
        {
            let element = &key.declaring_type.generic_arguments[0];
            let mut target = ts(&["System.Linq"]);
            target.token(".");
            target.token("Enumerable");
            target.token(".");
            extend_stream(
                &mut target,
                generic_name_stream(
                    "Empty",
                    vec![CSharpTypeRenderer::render_type_argument(
                        &TypeConstraint::ManagedReference {
                            ty: Some(element.clone()),
                            evidence: field.evidence.clone(),
                        },
                    )],
                ),
            );
            return call_tokens(target, Vec::new());
        }
        let type_info_static = Self::is_type_info_static_receiver(field);
        let mut receiver_stream: TokenStream = if *is_static || type_info_static {
            token_stream_from_text(&CSharpTypeRenderer::render_name_key(
                &self.static_field_declaring_type(&key.declaring_type),
            ))
        } else {
            match receiver {
                Some(receiver) => self.member_receiver(receiver),
                None => ts(&["this"]),
            }
        };
        // Nullable<T> 的两个字段访问不到，读它们就是公开的那两个成员。
        if !is_write && !*is_static && CSharpTypeRenderer::is_nullable(&key.declaring_type) {
            if matches!(key.name.as_ref(), "hasValue" | "has_value") {
                return member_access(receiver_stream, "HasValue");
            }
            if key.name.as_ref() == "value" {
                return call_tokens(
                    member_access(receiver_stream, "GetValueOrDefault"),
                    Vec::new(),
                );
            }
        }
        // Span<T> / ReadOnlySpan<T> 的私有字段 _length / _pointer 及 ByReference<T>._value 只读投影回公开成员。
        if !is_write
            && !*is_static
            && key.name.as_ref() == "_length"
            && Self::is_span_type(&key.declaring_type)
        {
            return member_access(receiver_stream, "Length");
        }
        if !is_write
            && !*is_static
            && key.name.as_ref() == "_pointer"
            && Self::is_span_type(&key.declaring_type)
        {
            let ptr_expr = Self::emit_span_raw_pointer_as_int64(&receiver_stream);
            if matches!(
                &field.ty,
                TypeConstraint::ManagedValue { ty: ft, .. }
                    if Self::is_by_reference_type(ft)
            ) {
                return ptr_expr;
            }
            return CSharpCoercion::apply(
                ptr_expr,
                &TypeConstraint::Integer {
                    width: 64,
                    signedness: Signedness::Signed,
                    evidence: field.evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                },
                &field.ty,
            );
        }
        if !is_write
            && !*is_static
            && matches!(key.name.as_ref(), "_value" | "Value")
            && Self::is_by_reference_type(&key.declaring_type)
        {
            if let Some(receiver) = receiver.as_ref() {
                let span_receiver: Option<TokenStream> = match &receiver.kind {
                    SemanticExpressionKind::Field {
                        key: ptr_key,
                        is_static: false,
                        receiver: Some(span_owner),
                    } if Self::is_span_type(&ptr_key.declaring_type) => {
                        Some(self.member_receiver(span_owner))
                    }
                    _ if Self::is_span_value(&self.type_of(receiver))
                        || Self::is_span_value(&receiver.ty) =>
                    {
                        Some(receiver_stream.clone())
                    }
                    _ => None,
                };
                if key.name.as_ref() == "Value" {
                    if let Some(span) = span_receiver.as_ref() {
                        return call_tokens(
                            member_access(
                                token_stream_from_text(
                                    "System.Runtime.InteropServices.MemoryMarshal",
                                ),
                                "GetReference",
                            ),
                            vec![span.clone()],
                        );
                    }
                    if let [by_ref_arg] = key.declaring_type.generic_arguments.as_ref() {
                        if Self::can_emit_type_argument(by_ref_arg) {
                            let elem_syntax = CSharpTypeRenderer::render_type_argument(
                                &TypeConstraint::ManagedReference {
                                    ty: Some(by_ref_arg.clone()),
                                    evidence: field.evidence.clone(),
                                },
                            );
                            let mut void_ptr_arg = ts(&["("]);
                            extend_stream(&mut void_ptr_arg, token_stream_from_text("void*"));
                            void_ptr_arg.token(")");
                            extend_stream(
                                &mut void_ptr_arg,
                                paren(cast_to_name("nint", paren(receiver_stream.clone()))),
                            );
                            return call_tokens(
                                member_access_stream(
                                    token_stream_from_text("System.Runtime.CompilerServices.Unsafe"),
                                    generic_name_stream("AsRef", vec![elem_syntax]),
                                ),
                                vec![void_ptr_arg],
                            );
                        }
                    }
                }
                if let Some(span) = span_receiver {
                    let ptr_expr = Self::emit_span_raw_pointer_as_int64(&span);
                    return CSharpCoercion::apply(
                        ptr_expr,
                        &TypeConstraint::Integer {
                            width: 64,
                            signedness: Signedness::Signed,
                            evidence: field.evidence.clone(),
                            is_character: false,
                            is_zero_literal: false,
                        },
                        &field.ty,
                    );
                }
            }
        }
        // 外部 Unity 结构体的私有后备字段写回对应的公开读写属性。
        if !*is_static {
            if let Some(projected) =
                self.try_project_external_private_field(&key.declaring_type, key.name.as_ref())
            {
                return member_access(receiver_stream, projected);
            }
        }
        // C# 值类型不可继承：读取属于另一兼容值类型字段时补出目标值类型转换。
        if !is_write && !*is_static && !type_info_static && receiver.is_some() {
            if let TypeConstraint::ManagedValue {
                ty: receiver_struct,
                ..
            } = self.type_of(receiver.as_ref().unwrap())
            {
                if !TypeKey::same_definition(&receiver_struct, &key.declaring_type)
                    && receiver_struct.namespace == key.declaring_type.namespace
                    && matches!(
                        receiver_struct.name.as_ref(),
                        "Vector2" | "Vector3" | "Vector4"
                    )
                    && matches!(
                        key.declaring_type.name.as_ref(),
                        "Vector2" | "Vector3" | "Vector4"
                    )
                {
                    receiver_stream = paren(cast_stream(
                        ts(&[&CSharpTypeRenderer::render_name(
                            &TypeConstraint::ManagedValue {
                                ty: key.declaring_type.clone(),
                                evidence: field.evidence.clone(),
                            },
                        )]),
                        paren(receiver_stream),
                    ));
                }
            }
        }
        // 引用类型 / object / 未定型接收者访问实例字段：补出转换避免 CS1061。
        else if !is_write
            && !*is_static
            && !type_info_static
            && receiver.is_some()
            && !matches!(
                self.type_of(receiver.as_ref().unwrap()),
                TypeConstraint::NativePointer { .. }
            )
            && self.is_nameable_here(&key.declaring_type)
            && CSharpTypeRenderer::is_direct_type_name(&key.declaring_type)
        {
            let receiver_type = self.type_of(receiver.as_ref().unwrap());
            match &receiver_type {
                TypeConstraint::ManagedReference {
                    ty: Some(receiver_ref),
                    ..
                } => {
                    let is_unbound = CSharpCoercion::is_unbound_type_parameter(receiver_ref);
                    let hierarchy_match = type_hierarchy(receiver_ref, &key.declaring_type);
                    let field_hidden = self.sig_field_hidden_below(receiver_ref, key);
                    let proven_via_constraint =
                        is_unbound && hierarchy_match == Some(true) && !field_hidden;
                    if !TypeKey::same_definition(receiver_ref, &key.declaring_type)
                        && CSharpCoercion::is_value_type(&key.declaring_type) != Some(true)
                        && !proven_via_constraint
                        && (Self::is_system_object_type(receiver_ref)
                            || is_unbound
                            || hierarchy_match == Some(false)
                            || field_hidden)
                    {
                        let cast_operand = if is_unbound {
                            paren(cast_to_name("object", paren(receiver_stream)))
                        } else {
                            paren(receiver_stream)
                        };
                        receiver_stream = paren(cast_to(
                            &TypeConstraint::ManagedReference {
                                ty: Some(key.declaring_type.clone()),
                                evidence: field.evidence.clone(),
                            },
                            cast_operand,
                        ));
                    }
                }
                TypeConstraint::Unknown { .. }
                | TypeConstraint::Conflict { .. }
                | TypeConstraint::ManagedReference { ty: None, .. }
                    if !matches!(
                        &receiver.as_ref().unwrap().kind,
                        SemanticExpressionKind::Field { .. }
                    ) || self.parameter_defaults.is_some() =>
                {
                    receiver_stream = paren(cast_to(
                        &TypeConstraint::ManagedReference {
                            ty: Some(key.declaring_type.clone()),
                            evidence: field.evidence.clone(),
                        },
                        paren(receiver_stream),
                    ));
                }
                TypeConstraint::Integer { .. } if !self.is_enum_like(&receiver_type) => {
                    receiver_stream = paren(CSharpCoercion::apply(
                        receiver_stream,
                        &receiver_type,
                        &TypeConstraint::ManagedReference {
                            ty: Some(key.declaring_type.clone()),
                            evidence: field.evidence.clone(),
                        },
                    ));
                }
                _ => {}
            }
        }
        let pointer_access = !*is_static
            && !type_info_static
            && receiver
                .as_ref()
                .is_some_and(|r| matches!(self.type_of(r), TypeConstraint::NativePointer { .. }))
            && receiver
                .as_ref()
                .is_some_and(|r| CSharpTypeRenderer::is_pointer(&self.type_of(r)));
        let owner_property: Option<&str> = if self.own_accessor_field(field) {
            self.owner_property.as_deref()
        } else {
            None
        };
        let member = CSharpNames::field_member(
            Some(key.name.as_ref()),
            owner_property,
            Some(&key.declaring_type),
            is_write,
        );
        if pointer_access {
            let mut out = receiver_stream;
            out.token("->");
            out.token(member);
            out
        } else {
            member_access(receiver_stream, &member)
        }
    }

    fn is_clr_primitive_struct(key: &TypeKey) -> bool {
        key.namespace.as_ref() == "System"
            && matches!(
                key.name.as_ref(),
                "Boolean"
                    | "Byte"
                    | "SByte"
                    | "Int16"
                    | "UInt16"
                    | "Int32"
                    | "UInt32"
                    | "Int64"
                    | "UInt64"
                    | "Single"
                    | "Double"
                    | "Char"
                    | "IntPtr"
                    | "UIntPtr"
            )
    }

    fn is_primitive_value_field(field: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Field {
            key,
            receiver,
            is_static,
        } = &field.kind
        else {
            return false;
        };
        !*is_static
            && receiver.is_some()
            && key.name.as_ref() == "m_value"
            && Self::is_clr_primitive_struct(&key.declaring_type)
    }

    fn emit_span_raw_pointer_as_int64(span_expr: &TokenStream) -> TokenStream {
        let get_ref = call_tokens(
            member_access(
                token_stream_from_text("System.Runtime.InteropServices.MemoryMarshal"),
                "GetReference",
            ),
            vec![span_expr.clone()],
        );
        let as_ptr = call_tokens(
            member_access(
                token_stream_from_text("System.Runtime.CompilerServices.Unsafe"),
                "AsPointer",
            ),
            vec![with_ref_kind(get_ref, "ref")],
        );
        let mut void_ptr_cast = ts(&["("]);
        extend_stream(&mut void_ptr_cast, token_stream_from_text("void*"));
        void_ptr_cast.token(")");
        extend_stream(&mut void_ptr_cast, as_ptr);
        let nint_cast = cast_to_name("nint", void_ptr_cast);
        cast_to_name("long", nint_cast)
    }

    fn try_project_external_private_field(
        &self,
        declaring_type: &TypeKey,
        field_name: &str,
    ) -> Option<&'static str> {
        if declaring_type.namespace.as_ref() != "UnityEngine" {
            return None;
        }
        if let Some(current) = &self.declaring_type {
            if TypeKey::same_definition(current, declaring_type) {
                return None;
            }
        }
        match (declaring_type.name.as_ref(), field_name) {
            ("Plane", "m_Normal") => Some("normal"),
            ("Plane", "m_Distance") => Some("distance"),
            ("Ray", "m_Origin") => Some("origin"),
            ("Ray", "m_Direction") => Some("direction"),
            _ => None,
        }
    }

    fn own_accessor_field(&self, field: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Field {
            key,
            receiver,
            is_static,
        } = &field.kind
        else {
            return false;
        };
        if *is_static {
            match &self.declaring_type {
                Some(declaring) => TypeKey::same_definition(&key.declaring_type, declaring),
                None => false,
            }
        } else {
            match receiver {
                None => true,
                Some(receiver) => matches!(
                    &receiver.kind,
                    SemanticExpressionKind::Parameter { index: -1, .. }
                ),
            }
        }
    }

    fn static_field_declaring_type(&self, declaring: &TypeKey) -> TypeKey {
        if let Some(owner) = &self.declaring_type {
            if TypeKey::same_definition(declaring, owner)
                && (!declaring.is_constructed()
                    || khymics_passes::semantics::fully_shared_generic_abi::FullySharedGenericAbi::is_fully_shared_generic_type(declaring))
            {
                let arity = CSharpNames::open_generic_arity_type(owner);
                if arity > 0 {
                    let parameters: Vec<TypeKey> = (0..arity)
                        .map(|i| {
                            TypeKey::new("", "", if i == 0 { "T".to_string() } else { format!("T{i}") })
                        })
                        .collect();
                    return TypeKey {
                        generic_arguments: Arc::from(parameters),
                        ..declaring.definition()
                    };
                }
            }
        }
        declaring.clone()
    }

    /// <summary>注解：这次 <c>(int)e</c> 读的是枚举 <c>e</c> 的底层值（无载体，丢弃）。</summary>
    // NOTE(E2/E3): no call sites yet — kept as #[allow(dead_code)] (faithful to C#).
    #[allow(dead_code)]
    pub(crate) const ENUM_VALUE_ANNOTATION: &'static str = "il2cpp.enum-value";

    pub(crate) fn is_enum_value_field(&self, field: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Field {
            key,
            receiver,
            is_static,
        } = &field.kind
        else {
            return false;
        };
        !*is_static
            && key.name.as_ref() == "value__"
            && receiver.is_some()
            && matches!(field.ty, TypeConstraint::Integer { .. })
    }

    fn try_emit_enum_value(&self, field: &SemanticExpression) -> Option<TokenStream> {
        let SemanticExpressionKind::Field {
            key,
            receiver,
            is_static,
        } = &field.kind
        else {
            return None;
        };
        if !*is_static
            && key.name.as_ref() == "value__"
            && !matches!(field.ty, TypeConstraint::Integer { .. })
        {
            if let Some(owner) = receiver {
                return Some(self.member_receiver(owner));
            }
        }
        if *is_static || key.name.as_ref() != "value__" {
            return None;
        }
        if !matches!(
            CSharpTypeRenderer::render_name(&field.ty).as_str(),
            "int" | "uint" | "long" | "ulong" | "short" | "ushort" | "byte" | "sbyte"
        ) {
            return None;
        }
        let receiver = receiver.as_ref()?;
        Some(cast_to(&field.ty, parenthesize_if_needed(&(self.member_receiver(receiver)))))
    }

    fn is_managed_array_length(field: &SemanticExpression) -> bool {
        matches!(
            &field.kind,
            SemanticExpressionKind::Field { key, is_static: false, .. }
                if key.name.as_ref() == "Length"
                    && ManagedArrayType::rank_of_name(key.declaring_type.name.as_ref()) >= 1
        )
    }

    fn try_emit_array_length(&self, field: &SemanticExpression) -> Option<TokenStream> {
        let SemanticExpressionKind::Field { key, receiver, .. } = &field.kind else {
            return None;
        };
        let receiver = receiver.as_ref()?;
        if !Self::is_managed_array_length(field) {
            return None;
        }
        let emitted: TokenStream = if ManagedArrayType::is_array(&self.type_of(receiver))
            || ManagedArrayType::is_array(&receiver.ty)
            || matches!(
                self.type_of(receiver),
                TypeConstraint::ManagedValue { ty: held, .. }
                    if ManagedArrayType::rank_of_name(held.name.as_ref()) >= 1
            ) {
            self.member_receiver(receiver)
        } else {
            let array_type = TypeConstraint::ManagedReference {
                ty: Some(key.declaring_type.clone()),
                evidence: field.evidence.clone(),
            };
            if CSharpTypeRenderer::render_name(&array_type) == "object" {
                return None;
            }
            paren(cast_to(
                &array_type,
                self.emit_operand(receiver, None, false),
            ))
        };
        Some(member_access(emitted, "Length"))
    }

    pub fn can_emit_field_directly(field: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Field {
            key,
            receiver,
            is_static,
        } = &field.kind
        else {
            return false;
        };
        CSharpTypeRenderer::is_direct_type_name(&key.declaring_type)
            && (*is_static
                || receiver.is_none()
                || Self::is_type_info_static_receiver(field)
                || receiver
                    .as_ref()
                    .is_some_and(|r| Self::can_emit_field_receiver(r)))
    }

    fn is_type_info_static_receiver(field: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Field { key, receiver, .. } = &field.kind else {
            return false;
        };
        let Some(receiver) = receiver else {
            return false;
        };
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &receiver.kind else {
            return false;
        };
        let Some((assembly, full_name)) = try_parse_type_usage_name(name.as_ref()) else {
            return false;
        };
        let Some(ty) = type_key_from_full_name(&assembly, &full_name) else {
            return false;
        };
        TypeKey::same_definition(&ty, &key.declaring_type)
    }

    fn can_emit_field_receiver(receiver: &SemanticExpression) -> bool {
        matches!(
            receiver.kind,
            SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::NewObject { .. }
                | SemanticExpressionKind::Call { .. }
                | SemanticExpressionKind::ArrayElement { .. }
                | SemanticExpressionKind::Unknown { .. }
                | SemanticExpressionKind::RuntimeIntrinsic { .. }
        ) || (matches!(receiver.kind, SemanticExpressionKind::Field { .. })
            && Self::can_emit_field_directly(receiver))
            || matches!(
                &receiver.ty,
                TypeConstraint::ManagedValue { ty: key, .. }
                    if CSharpTypeRenderer::is_direct_type_name(key)
            )
            || matches!(
                &receiver.ty,
                TypeConstraint::ManagedReference { ty: Some(key), .. }
                    if CSharpTypeRenderer::is_direct_type_name(key)
            )
    }

    fn member_receiver(&self, expression: &SemanticExpression) -> TokenStream {
        if let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            ..
        } = &expression.kind
        {
            if arguments.len() == 1 && CSharpTypeRenderer::is_nullable(object_type) {
                return paren(cast_to(
                    &TypeConstraint::ManagedValue {
                        ty: object_type.clone(),
                        evidence: expression.evidence.clone(),
                    },
                    paren(self.emit(expression)),
                ));
            }
        }
        let emitted = self.emit(expression);
        if receiver_is_bare(&emitted) {
            emitted
        } else {
            paren(emitted)
        }
    }

    fn method_exposes_anonymous_type(&self, anonymous_type: &TypeKey) -> bool {
        if *self.lambda_depth.lock().unwrap() > 0 {
            return true;
        }
        self.local_types
            .values()
            .any(|local_type| Self::constraint_mentions_type_definition(local_type, anonymous_type))
    }

    fn constraint_mentions_type_definition(ty: &TypeConstraint, target: &TypeKey) -> bool {
        match ty {
            TypeConstraint::ManagedReference { ty: Some(r), .. } => {
                Self::type_key_mentions_definition(r, target)
            }
            TypeConstraint::ManagedValue { ty: v, .. } => {
                Self::type_key_mentions_definition(v, target)
            }
            TypeConstraint::ManagedByRef { ty: Some(b), .. } => {
                Self::type_key_mentions_definition(b, target)
            }
            _ => false,
        }
    }

    fn type_key_mentions_definition(key: &TypeKey, target: &TypeKey) -> bool {
        TypeKey::same_definition(key, target)
            || key
                .generic_arguments
                .iter()
                .any(|arg| Self::type_key_mentions_definition(arg, target))
    }

    fn emit_new_object(&self, creation: &SemanticExpression) -> TokenStream {
        if let Some(method_group) = self.try_emit_delegate_method_group_created(creation) {
            return method_group;
        }
        if let Some(collection) = self.try_emit_collection_initializer(creation) {
            return collection;
        }
        let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            parameter_types,
            members,
            collection_items,
        } = &creation.kind
        else {
            return self.emit(creation);
        };
        // C# 匿名类型：仅当方法内部签名未按具名外壳类引用它时才还原为 `new { ... }`。
        if members.is_empty()
            && collection_items.is_empty()
            && CSharpNames::is_anonymous_type_name(Some(object_type.name.as_ref()))
            && !self.method_exposes_anonymous_type(object_type)
        {
            let anon_props = super::csharp_names::anonymous_type_properties()
                .and_then(|hook| hook(object_type, arguments.len() as i32))
                .filter(|props| !props.is_empty() && props.len() == arguments.len());
            if let Some(anon_props) = anon_props {
                let mut declarators: Vec<TokenStream> = Vec::new();
                let mut can_use_anonymous = true;
                for (i, prop) in anon_props.iter().enumerate() {
                    let arg = &arguments[i];
                    if matches!(arg.kind, SemanticExpressionKind::Lambda { .. }) {
                        can_use_anonymous = false;
                        break;
                    }
                    let mut arg_expr = self.emit(arg);
                    if is_null_literal_stream(&arg_expr) {
                        let null_target: TypeConstraint =
                            if !parameter_types.is_empty() && i < parameter_types.len() {
                                parameter_types[i].clone()
                            } else if !object_type.generic_arguments.is_empty()
                                && i < object_type.generic_arguments.len()
                            {
                                TypeConstraint::ManagedReference {
                                    ty: Some(object_type.generic_arguments[i].clone()),
                                    evidence: creation.evidence.clone(),
                                }
                            } else {
                                TypeConstraint::ManagedReference {
                                    ty: Some(TypeKey::new("mscorlib.dll", "System", "Object")),
                                    evidence: creation.evidence.clone(),
                                }
                            };
                        arg_expr =
                            cast_stream(CSharpTypeRenderer::render_storage(&null_target), arg_expr);
                    }
                    let prop_ident =
                        CSharpNames::identifier(Some(prop.as_str()), &format!("item{i}"));
                    let mut declarator = ts(&[&prop_ident]);
                    declarator.token("=");
                    extend_stream(&mut declarator, arg_expr);
                    declarators.push(declarator);
                }
                if can_use_anonymous {
                    let mut out = ts(&["new", "{"]);
                    join_streams(&mut out, declarators, ",");
                    out.token("}");
                    return out;
                }
            }
        }
        // 枚举对象初始化器 `new EnumType { value__ = k }`；CLR 基元结构体单成员 `{ m_value = x }`；单字段值类型位复刻。
        if members.len() == 1 && arguments.len() == 1 {
            if members[0].name.as_ref() == "value__" {
                if let Some(enum_literal) = self.try_emit_boxed_enum(creation) {
                    return enum_literal;
                }
            }
            if members[0].name.as_ref() == "m_value" && Self::is_clr_primitive_struct(object_type)
            {
                return CSharpCoercion::apply(
                    self.emit(&arguments[0]),
                    &self.type_of(&arguments[0]),
                    &creation.ty,
                );
            }
            let mut peeled_single_arg = arguments[0].clone();
            while let SemanticExpressionKind::Unary { operator, operand } =
                &peeled_single_arg.kind
            {
                if !matches!(operator.as_ref(), "cast" | "deref" | "*") {
                    break;
                }
                peeled_single_arg = (**operand).clone();
            }
            if let SemanticExpressionKind::Call {
                method: Some(unsafe_method),
                arguments: unsafe_arguments,
                ..
            } = &peeled_single_arg.kind
            {
                if unsafe_method.declaring_type.namespace.as_ref()
                    == "System.Runtime.CompilerServices"
                    && unsafe_method.declaring_type.name.as_ref() == "Unsafe"
                    && (unsafe_method.name.as_ref() == "As"
                        || unsafe_method.name.starts_with("As`"))
                    && unsafe_arguments.len() == 1
                {
                    let unsafe_arg = &unsafe_arguments[0];
                    let unwrapped_src = if let SemanticExpressionKind::Unary {
                        operator,
                        operand,
                    } = &unsafe_arg.kind
                    {
                        if matches!(operator.as_ref(), "address_of" | "byref" | "&") {
                            (**operand).clone()
                        } else {
                            unsafe_arg.clone()
                        }
                    } else {
                        unsafe_arg.clone()
                    };
                    let src_type = if let TypeConstraint::ManagedByRef {
                        ty: Some(ref_key),
                        ..
                    } = &unwrapped_src.ty
                    {
                        TypeConstraint::ManagedValue {
                            ty: ref_key.clone(),
                            evidence: unwrapped_src.evidence.clone(),
                        }
                    } else {
                        unwrapped_src.ty.clone()
                    };
                    if let Some(src_key) = type_key_of(&src_type) {
                        if TypeKey::same_definition(&src_key, object_type) {
                            return CSharpCoercion::apply(
                                self.emit(&unwrapped_src),
                                &self.type_of(&unwrapped_src),
                                &creation.ty,
                            );
                        }
                    }
                }
            }
        }
        // 对象初始化器 new T { a = x, b = y }：按成员类型写字面量。
        if !members.is_empty()
            && members.len() == arguments.len()
            && CSharpTypeRenderer::is_direct_type_name(object_type)
        {
            let member_streams: Vec<TokenStream> = members
                .iter()
                .enumerate()
                .map(|(index, member)| {
                    let name = self
                        .try_project_external_private_field(
                            &member.declaring_type,
                            member.name.as_ref(),
                        )
                        .map(|projected| projected.to_string())
                        .unwrap_or_else(|| {
                            CSharpNames::field_member(
                                Some(member.name.as_ref()),
                                self.owner_property.as_deref(),
                                Some(&member.declaring_type),
                                true,
                            )
                        });
                    let value = if parameter_types.is_empty() || index >= parameter_types.len() {
                        self.emit(&arguments[index])
                    } else {
                        self.initializer_member(
                            &parameter_types[index],
                            &arguments[index],
                            index,
                            parameter_types,
                        )
                    };
                    binary_tokens("=", ts(&[&name]), value)
                })
                .collect();
            let mut created = ts(&["new"]);
            extend_stream(
                &mut created,
                CSharpTypeRenderer::render(&TypeConstraint::ManagedReference {
                    ty: Some(object_type.clone()),
                    evidence: creation.evidence.clone(),
                }),
            );
            if members.is_empty() {
                created.token("(");
                created.token(")");
                return created;
            }
            created.token("{");
            join_streams(&mut created, member_streams, ",");
            created.token("}");
            return created;
        }
        // 实参已经是 T 且其余实参均为占位/未知残渣时才是拼包残渣，写那颗实参。
        if matches!(creation.ty, TypeConstraint::ManagedValue { .. }) && !arguments.is_empty() {
            if let Some(actual) = type_key_of(&arguments[0].ty) {
                if TypeKey::same_definition(&actual, object_type)
                    && arguments[1..]
                        .iter()
                        .all(|arg| matches!(arg.kind, SemanticExpressionKind::Unknown { .. }))
                    && !(members.is_empty()
                        && !parameter_types.is_empty()
                        && type_key_of(&parameter_types[0]).is_some_and(|declared| {
                            TypeKey::same_definition(&declared, object_type)
                        }))
                {
                    return self.emit(&arguments[0]);
                }
            }
        }
        // new Nullable<T>(x) 在 C# 里就是隐式的 T → T?。
        if arguments.len() == 1 && CSharpTypeRenderer::is_nullable(object_type) {
            if let Some(enumeration) = Self::nullable_inner(object_type, &creation.evidence) {
                if self.is_enum_like(&enumeration)
                    && matches!(arguments[0].kind, SemanticExpressionKind::Constant { .. })
                    && (matches!(arguments[0].ty, TypeConstraint::Integer { .. })
                        || Self::is_shared_enum_placeholder(&arguments[0].ty))
                {
                    return self.emit(&with_type(&arguments[0], enumeration));
                }
            }
            if let Some(element) = Self::nullable_inner(object_type, &creation.evidence) {
                if self.is_enum_like(&element) {
                    return self.as_declared_params(
                        std::slice::from_ref(&element),
                        &arguments[0],
                        0,
                    );
                }
            }
            if let Some(inner) = Self::nullable_inner(object_type, &creation.evidence) {
                if let Some(chosen) = self.try_emit_boolean_as(&arguments[0], &inner) {
                    return chosen;
                }
                let arg_type = self.type_of(&arguments[0]);
                let arg_name = CSharpTypeRenderer::render_name(&arg_type);
                let inner_name = CSharpTypeRenderer::render_name(&inner);
                if arg_name != inner_name
                    && !CSharpCoercion::is_implicit_numeric(&arg_name, &inner_name)
                {
                    return self.as_declared_params(std::slice::from_ref(&inner), &arguments[0], 0);
                }
            }
            return self.emit(&arguments[0]);
        }
        if let Some(boxed) = self.try_emit_boxed_enum(creation) {
            return boxed;
        }
        if !CSharpTypeRenderer::is_direct_type_name(object_type) {
            let mut intrinsic_args: Vec<TokenStream> = vec![string_literal_stream(&format!(
                "object.new:{}",
                object_type
            ))];
            intrinsic_args.extend(arguments.iter().map(|arg| self.emit(arg)));
            return Self::emit_generic_intrinsic(&creation.ty, "Invoke", intrinsic_args);
        }
        let mut created = ts(&["new"]);
        extend_stream(
            &mut created,
            CSharpTypeRenderer::render(&TypeConstraint::ManagedReference {
                ty: Some(object_type.clone()),
                evidence: creation.evidence.clone(),
            }),
        );
        let args: Vec<TokenStream> =
            if !parameter_types.is_empty() && parameter_types.len() == arguments.len() {
                let closed = self.closed_parameters(creation);
                self.constructor_arguments(creation, &closed)
            } else {
                arguments.iter().map(|arg| self.emit(arg)).collect()
            };
        call_tokens(created, args)
    }

    fn constructor_arguments(
        &self,
        creation: &SemanticExpression,
        parameters: &[TypeConstraint],
    ) -> Vec<TokenStream> {
        let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            ..
        } = &creation.kind
        else {
            return Vec::new();
        };
        let ctor_key = MethodKey::new(object_type.clone(), ".ctor");
        let argument_types: Vec<TypeConstraint> =
            arguments.iter().map(|arg| self.type_of(arg)).collect();
        arguments
            .iter()
            .enumerate()
            .map(|(index, argument)| {
                if let Some(handled) =
                    self.emit_call_or_ctor_argument(parameters, argument, index)
                {
                    return handled;
                }
                if self.sig_has_overload_at(&ctor_key, index)
                    && !self.sig_is_uniform_parameter(&ctor_key, index, &parameters[index])
                {
                    if let Some(disambiguated) = self.contested_argument(
                        &ctor_key,
                        index,
                        arguments.len(),
                        argument,
                        &parameters[index],
                        &argument_types,
                    ) {
                        return disambiguated;
                    }
                }
                if let Some(narrow) = self.long_literal_in(
                    &ctor_key,
                    &parameters[index],
                    argument,
                    index,
                    arguments.len(),
                ) {
                    return self.emit(&narrow);
                }
                self.as_declared_params(parameters, argument, index)
            })
            .collect()
    }

    fn closed_parameters(&self, creation: &SemanticExpression) -> Vec<TypeConstraint> {
        let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            parameter_types,
            ..
        } = &creation.kind
        else {
            return Vec::new();
        };
        let closed: Vec<TypeConstraint> = parameter_types
            .iter()
            .map(|parameter| self.closed_parameter(parameter, object_type, &creation.evidence))
            .collect();
        if object_type.is_constructed() && self.parameter_defaults.is_some() {
            let ctor = MethodKey::new(object_type.clone(), ".ctor");
            let mut declared = true;
            let mut instantiated = true;
            for i in 0..closed.len() {
                if TypeConstraintShape::same(Some(&parameter_types[i]), Some(&closed[i])) {
                    continue;
                }
                let matches_written =
                    self.sig_is_uniform_parameter(&ctor, i, &parameter_types[i]);
                let matches_closed = self.sig_is_uniform_parameter(&ctor, i, &closed[i]);
                if !matches_written && !matches_closed {
                    continue;
                }
                declared &= matches_written;
                instantiated &= matches_closed;
            }
            if declared != instantiated {
                return if declared {
                    parameter_types.to_vec()
                } else {
                    closed
                };
            }
        }
        let mut in_scope = false;
        for index in 0..parameter_types.len() {
            let Some(written) = type_key_of(&parameter_types[index]) else {
                continue;
            };
            if TypeConstraintShape::same(Some(&parameter_types[index]), Some(&closed[index])) {
                continue;
            }
            let arg_type = &arguments[index].ty;
            match type_key_of(&closed[index]) {
                Some(replaced) => {
                    if let Some(actual) = type_key_of(arg_type) {
                        if actual == replaced {
                            return closed;
                        }
                        in_scope |= actual == written;
                    }
                }
                None => {
                    if TypeConstraintShape::same(Some(arg_type), Some(&closed[index])) {
                        return closed;
                    }
                    if let Some(actual) = type_key_of(arg_type) {
                        if actual == written {
                            in_scope = true;
                        }
                    }
                }
            }
        }
        if in_scope {
            parameter_types.to_vec()
        } else {
            closed
        }
    }

    fn closed_parameter(
        &self,
        parameter: &TypeConstraint,
        owner: &TypeKey,
        evidence: &EvidenceSet,
    ) -> TypeConstraint {
        if let TypeConstraint::ManagedValue { ty: shared, .. } = parameter {
            if shared.namespace.as_ref() == "System"
                && shared.name.ends_with("Enum")
                && !owner.generic_arguments.is_empty()
            {
                let only_enums: Vec<&TypeKey> = owner
                    .generic_arguments
                    .iter()
                    .filter(|argument| {
                        self.enums_ref()
                            .is_some_and(|enums| enums.is_enum(argument))
                    })
                    .collect();
                if only_enums.len() == 1 {
                    return TypeConstraint::ManagedValue {
                        ty: only_enums[0].clone(),
                        evidence: evidence.clone(),
                    };
                }
            }
        }
        let placeholder: Option<&str> = match parameter {
            TypeConstraint::ManagedReference { ty: Some(key), .. }
                if key.assembly.is_empty() && key.namespace.is_empty() =>
            {
                Some(key.name.as_ref())
            }
            TypeConstraint::ManagedValue { ty: key, .. }
                if key.assembly.is_empty() && key.namespace.is_empty() =>
            {
                Some(key.name.as_ref())
            }
            _ => None,
        };
        let Some(placeholder) = placeholder else {
            return parameter.clone();
        };
        if placeholder.is_empty()
            || !placeholder.starts_with('T')
            || owner.generic_arguments.is_empty()
        {
            return parameter.clone();
        }
        let slot: i32 = if placeholder.len() == 1 {
            0
        } else {
            placeholder[1..].parse::<i32>().unwrap_or(-1)
        };
        if slot >= 0 && (slot as usize) < owner.generic_arguments.len() {
            Self::value_of(&owner.generic_arguments[slot as usize], evidence)
        } else {
            parameter.clone()
        }
    }

    fn try_emit_collection_initializer(
        &self,
        creation: &SemanticExpression,
    ) -> Option<TokenStream> {
        let SemanticExpressionKind::NewObject {
            arguments,
            parameter_types,
            collection_items,
            ..
        } = &creation.kind
        else {
            return None;
        };
        if collection_items.is_empty() {
            return None;
        }
        let item_arguments: usize = collection_items
            .iter()
            .map(|item| item.arity.max(0) as usize)
            .sum();
        if item_arguments > arguments.len() {
            return None;
        }
        let constructor_arguments = arguments.len() - item_arguments;
        let mut trimmed = creation.clone();
        if let SemanticExpressionKind::NewObject {
            arguments: args,
            parameter_types: params,
            collection_items: items,
            ..
        } = &mut trimmed.kind
        {
            *args = Arc::from_iter(arguments[..constructor_arguments].iter().cloned());
            *params = if parameter_types.len() >= constructor_arguments {
                Arc::from_iter(parameter_types[..constructor_arguments].iter().cloned())
            } else {
                Arc::default()
            };
            *items = Arc::default();
        }
        let created = self.emit_new_object(&trimmed);
        if !is_object_creation_stream(&created) {
            return None;
        }
        let mut items: Vec<TokenStream> = Vec::new();
        let mut at = constructor_arguments;
        for item in collection_items.iter() {
            let arity = item.arity.max(0) as usize;
            let add_arguments: Arc<[SemanticExpression]> =
                Arc::from_iter(arguments[at..at + arity].iter().cloned());
            let add_params: Arc<[TypeConstraint]> = if parameter_types.len() >= at + arity {
                Arc::from_iter(parameter_types[at..at + arity].iter().cloned())
            } else {
                Arc::default()
            };
            let add = SemanticExpression {
                kind: SemanticExpressionKind::Call {
                    method: item.method.clone(),
                    display_name: Arc::from("Add"),
                    receiver: None,
                    arguments: add_arguments,
                    dispatch: CallDispatch::Virtual,
                    parameter_types: add_params,
                    structure_return: None,
                    inlined_accessor: InlinedAccessorKind::None,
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
                ty: TypeConstraint::Unknown {
                    evidence: creation.evidence.clone(),
                },
                evidence: creation.evidence.clone(),
            };
            let add_args: Vec<SemanticExpression> = {
                if let SemanticExpressionKind::Call {
                    arguments: args, ..
                } = &add.kind
                {
                    args.to_vec()
                } else {
                    Vec::new()
                }
            };
            let values: Vec<TokenStream> = add_args
                .iter()
                .enumerate()
                .map(|(index, argument)| self.emit_argument(&add, argument, index))
                .collect();
            if values.len() == 1 {
                items.push(values.into_iter().next().unwrap());
            } else {
                let mut complex = ts(&["{"]);
                join_streams(&mut complex, values, ",");
                complex.token("}");
                items.push(complex);
            }
            at += arity;
        }
        let mut created = if constructor_arguments == 0 {
            strip_empty_argument_list(created)
        } else {
            created
        };
        created.token("{");
        join_streams(&mut created, items, ",");
        created.token("}");
        Some(created)
    }

    fn is_scalar_parameter(&self, parameter: &TypeConstraint) -> bool {
        matches!(
            parameter,
            TypeConstraint::Integer { .. }
                | TypeConstraint::Float { .. }
                | TypeConstraint::Enum { .. }
        ) || (matches!(parameter, TypeConstraint::ManagedValue { ty: key, .. } if self.enums_ref().is_some_and(|enums| enums.is_enum(key))))
    }

    fn try_emit_boxed_enum(&self, creation: &SemanticExpression) -> Option<TokenStream> {
        let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            members,
            ..
        } = &creation.kind
        else {
            return None;
        };
        let has_value_member =
            members.len() == 1 && members[0].name.as_ref() == "value__";
        if !self
            .enums_ref()
            .is_some_and(|enums| enums.is_enum(object_type))
            && !has_value_member
        {
            return None;
        }
        if object_type.namespace.as_ref() == "System"
            && matches!(object_type.name.as_ref(), "Enum" | "ValueType")
        {
            return None;
        }
        let mut payload: Option<SemanticExpression> = None;
        for argument in arguments.iter() {
            if SemanticAbi::is_placeholder(argument)
                || matches!(argument.kind, SemanticExpressionKind::Unknown { .. })
                || matches!(
                    argument.ty,
                    TypeConstraint::Unknown { .. }
                        | TypeConstraint::Conflict { .. }
                        | TypeConstraint::Float { .. }
                )
                || matches!(
                    &argument.kind,
                    SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                        if matches!(name.as_ref(), "Default" | "Uninitialized")
                )
                || (SemanticConstants::try_int64(argument).is_none() && arguments.len() > 1)
            {
                continue;
            }
            if payload.is_some() {
                payload = None;
                break;
            }
            payload = Some(argument.clone());
        }
        let enum_type = TypeConstraint::Enum {
            ty: object_type.clone(),
            underlying: Box::new(TypeConstraint::Integer {
                width: 32,
                signedness: Signedness::Signed,
                evidence: creation.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            }),
            evidence: creation.evidence.clone(),
        };
        let Some(payload) = payload else {
            return Some(self.emit(&make_constant(
                ConstValue::I64(0),
                enum_type,
                &creation.evidence,
            )));
        };
        if matches!(payload.kind, SemanticExpressionKind::Constant { .. }) {
            if let Some(typed) = CSharpLiteralTyping::retpe(&payload, &enum_type, self.enums_ref())
            {
                return Some(self.emit(&typed));
            }
        }
        Some(CSharpCoercion::apply(
            self.emit(&payload),
            &self.type_of(&payload),
            &enum_type,
        ))
    }

    fn try_emit_delegate_method_group_created(
        &self,
        creation: &SemanticExpression,
    ) -> Option<TokenStream> {
        let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            members,
            ..
        } = &creation.kind
        else {
            return None;
        };
        if matches!(creation.ty, TypeConstraint::ManagedValue { .. })
            || !members.is_empty()
            || !matches!(arguments.len(), 2 | 3)
            || (arguments.len() == 3 && !Self::is_null_target(&arguments[2]))
            || !CSharpTypeRenderer::is_direct_type_name(object_type)
        {
            return None;
        }
        let (type_full_name, method_name, type_arguments) =
            Self::try_method_group_member(&arguments[1])?;
        if matches!(arguments[1].kind, SemanticExpressionKind::Call { .. })
            && !DelegateTypes::is_delegate(object_type, None)
        {
            return None;
        }
        let method_stream: TokenStream =
            if !type_arguments.is_empty()
                && type_arguments.iter().all(|arg| {
                    CSharpTypeRenderer::is_direct_type_name(arg)
                        && !khymics_passes::semantics::fully_shared_generic_abi::FullySharedGenericAbi::is_fully_shared_generic_type(arg)
                })
            {
                generic_name_stream(
                    &CSharpNames::identifier(Some(&method_name), "Method"),
                    type_arguments
                        .iter()
                        .map(|arg| ts(&[&CSharpTypeRenderer::render_name(&TypeConstraint::ManagedReference {
                            ty: Some(arg.clone()),
                            evidence: creation.evidence.clone(),
                        })]))
                        .collect(),
                )
            } else {
                ts(&[&CSharpNames::identifier(Some(&method_name), "Method")])
            };
        let target = &arguments[0];
        if matches!(
            &target.kind,
            SemanticExpressionKind::Parameter { index: -1, .. }
        ) {
            return Some(member_access_stream(ts(&["this"]), method_stream));
        }
        if Self::is_null_target(target) {
            return Some(member_access_stream(
                ts(&[&CSharpNames::type_name(&type_full_name)]),
                method_stream,
            ));
        }
        Some(member_access_stream(
            self.emit_operand(target, None, false),
            method_stream,
        ))
    }

    fn try_method_group_member(
        expression: &SemanticExpression,
    ) -> Option<(String, String, Vec<TypeKey>)> {
        if let Some((_assembly, mut type_full_name, method_name)) = Self::try_method_usage(expression)
        {
            let mut type_arguments: Vec<TypeKey> = Vec::new();
            if let SemanticExpressionKind::RuntimeIntrinsic {
                usage_method: Some(usage_method),
                ..
            } = &expression.kind
            {
                if usage_method.is_constructed() {
                    type_arguments = usage_method.generic_arguments.to_vec();
                }
                if usage_method.declaring_type.is_constructed() {
                    type_full_name =
                        CSharpTypeRenderer::render_name(&TypeConstraint::ManagedReference {
                            ty: Some(usage_method.declaring_type.clone()),
                            evidence: expression.evidence.clone(),
                        });
                }
            }
            return Some((type_full_name, method_name, type_arguments));
        }
        if let SemanticExpressionKind::Call {
            method,
            display_name,
            arguments,
            ..
        } = &expression.kind
        {
            if !matches!(
                &expression.ty,
                TypeConstraint::Float { .. } | TypeConstraint::ManagedValue { .. }
            ) && (arguments.is_empty() || arguments.len() <= 1)
            {
                let name: &str = method
                    .as_ref()
                    .map(|m| m.name.as_ref())
                    .unwrap_or_else(|| tail_name(display_name));
                if matches!(
                    name,
                    ".ctor" | "ctor" | "_ctor" | "Invoke" | "BeginInvoke" | "EndInvoke"
                ) || name.trim().is_empty()
                {
                    return None;
                }
                let type_full_name = method.as_ref().map_or_else(String::new, |key| {
                    CSharpTypeRenderer::render_name(&TypeConstraint::ManagedReference {
                        ty: Some(key.declaring_type.clone()),
                        evidence: expression.evidence.clone(),
                    })
                });
                let type_arguments: Vec<TypeKey> = method
                    .as_ref()
                    .filter(|constructed| constructed.is_constructed())
                    .map(|constructed| constructed.generic_arguments.to_vec())
                    .unwrap_or_default();
                return Some((type_full_name, name.to_string(), type_arguments));
            }
        }
        None
    }

    fn try_method_usage(expression: &SemanticExpression) -> Option<(String, String, String)> {
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind else {
            return None;
        };
        try_parse_usage_name(name.as_ref())
    }

    fn is_null_target(expression: &SemanticExpression) -> bool {
        matches!(
            &expression.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::Null
                    | ConstValue::I32(0)
                    | ConstValue::I64(0)
                    | ConstValue::U32(0)
                    | ConstValue::U64(0),
                ..
            }
        )
    }

    fn emit_lambda(&self, lambda: &SemanticExpression, typed: bool) -> TokenStream {
        let emitted = self.emit_lambda_core(lambda, typed);
        if lambda_contains_own_await(lambda) && is_parenthesized_lambda_stream(&emitted) {
            let mut out = ts(&["async"]);
            extend_stream(&mut out, emitted);
            out
        } else {
            emitted
        }
    }

    fn emit_lambda_core(&self, lambda: &SemanticExpression, typed: bool) -> TokenStream {
        khymics_core::model::activity::check_cancelled();
        let SemanticExpressionKind::Lambda {
            parameters,
            body,
            graph,
            structured_body,
            ..
        } = &lambda.kind
        else {
            return self.emit(lambda);
        };
        // 先进入参数作用域再构建形参表。
        let _scope = self.names.enter_parameters(parameters);
        let typed = typed
            || parameters
                .iter()
                .any(|p| matches!(p.ty, TypeConstraint::ManagedByRef { .. }));
        let param_streams: Vec<TokenStream> = parameters
            .iter()
            .map(|parameter| {
                let name = self.names.parameter(parameter);
                if typed {
                    if let TypeConstraint::ManagedByRef {
                        ty: by_ref_ty,
                        direction,
                        evidence: by_ref_evidence,
                        ..
                    } = &parameter.ty
                    {
                        let referent: TypeConstraint = match by_ref_ty {
                            Some(key) => TypeConstraint::ManagedValue {
                                ty: key.clone(),
                                evidence: by_ref_evidence.clone(),
                            },
                            None => TypeConstraint::Unknown {
                                evidence: by_ref_evidence.clone(),
                            },
                        };
                        let mut out = ts(&[Self::by_ref_keyword(*direction)]);
                        extend_stream(&mut out, CSharpTypeRenderer::render_storage(&referent));
                        out.token(name);
                        out
                    } else {
                        let mut out = CSharpTypeRenderer::render_storage(&parameter.ty);
                        out.token(name);
                        out
                    }
                } else {
                    ts(&[&name])
                }
            })
            .collect();
        let mut parameters_stream = ts(&["("]);
        join_streams(&mut parameters_stream, param_streams, ",");
        parameters_stream.token(")");
        // C# `lambda.StructuredBody is { } structured && LambdaBlockEmitter is { } emitBlock`
        // (CSharpExpressionEmitter.cs:7573)：结构化体优先整棵交给块发射回调。结构化体尚未
        // 挂上（语义阶段的 lambda，结构化之前）时回退旧形状：CFG 图的语句打平成 Semantic
        // 块再交给同一回调（发射端的 statement-emitter 结构面）。
        let emit_block = self.lambda_block_emitter.lock().unwrap().clone();
        if let Some(emit_block) = emit_block {
            let structured_opt: Option<StructuredStatement> =
                if let Some(structured) = structured_body {
                    Some((**structured).clone())
                } else {
                    graph.as_ref().map(|graph| {
                        let mut statements: Vec<StructuredStatement> = Vec::new();
                        for block in graph.blocks.iter() {
                            for statement in block.statements.iter() {
                                statements.push(StructuredStatement::Semantic {
                                    statement: statement.clone(),
                                    evidence: statement.evidence.clone(),
                                });
                            }
                        }
                        StructuredStatement::Block {
                            statements: statements.into(),
                            evidence: lambda.evidence.clone(),
                        }
                    })
                };
            if let Some(structured) = structured_opt {
                let enclosing = self.declared_locals_snapshot();
                // C# `CSharpEmitter.BodyReturnType(lambda)`（CSharpExpressionEmitter.cs:7578）：
                // 仅 async（折叠或正文含 await）才解包 Task 返回类型。
                let return_type =
                    CSharpEmitter::body_return_type_of_lambda(lambda, self.enums_ref());
                let emitted_block = emit_block(&structured, return_type);
                {
                    let mut locals = self.declared_locals.lock().unwrap();
                    locals.retain(|id| enclosing.contains(id));
                }
                // 单语句快捷形状：`return x;` → `=> x`，`x;` → `=> x`。
                let inner = single_statement_expression(&emitted_block);
                let mut out = parameters_stream;
                out.token("=>");
                extend_stream(&mut out, inner.unwrap_or(emitted_block));
                return out;
            }
        }
        if body.len() == 1 {
            match &body[0].kind {
                SemanticStatementKind::Expression { value } => {
                    let mut out = parameters_stream;
                    out.token("=>");
                    extend_stream(&mut out, self.emit(value));
                    return out;
                }
                SemanticStatementKind::Return {
                    value: Some(value), ..
                } => {
                    let mut out = parameters_stream;
                    out.token("=>");
                    extend_stream(&mut out, self.emit(value));
                    return out;
                }
                _ => {}
            }
        }
        // 直线体也是独立作用域：恢复 DeclaredLocals 防止局部泄漏到兄弟 lambda。
        let saved_locals = self.declared_locals_snapshot();
        let mut block_stream = ts(&["{"]);
        for statement in body.iter() {
            khymics_core::model::activity::check_cancelled();
            extend_stream(&mut block_stream, self.emit_lambda_statement(statement));
        }
        block_stream.token("}");
        let trimmed = CSharpEmitter::trim_trailing_return(&block_stream, false);
        {
            let mut locals = self.declared_locals.lock().unwrap();
            locals.retain(|id| saved_locals.contains(id));
        }
        let mut out = parameters_stream;
        out.token("=>");
        extend_stream(&mut out, trimmed);
        out
    }

    fn emit_lambda_statement(&self, statement: &SemanticStatement) -> TokenStream {
        match &statement.kind {
            SemanticStatementKind::Expression { value } => {
                let mut out = self.emit(value);
                out.token(";");
                out
            }
            SemanticStatementKind::Return { value: None, .. } => ts(&["return", ";"]),
            SemanticStatementKind::Return {
                value: Some(value), ..
            } => {
                let mut out = ts(&["return"]);
                extend_stream(&mut out, self.emit(value));
                out.token(";");
                out
            }
            SemanticStatementKind::Assign { target, value }
                if matches!(target.kind, SemanticExpressionKind::Local { .. })
                    && self.declares(target) =>
            {
                let target_type = self.type_of(target);
                let mut out = CSharpTypeRenderer::render_storage(&target_type);
                out.token(self.names.local(target));
                out.token("=");
                extend_stream(&mut out, self.coerced(value, &target_type));
                out.token(";");
                out
            }
            SemanticStatementKind::Assign { target, value } => {
                let mut out = self.emit_storage(target);
                out.token("=");
                extend_stream(&mut out, self.coerced(value, &self.type_of(target)));
                out.token(";");
                out
            }
            SemanticStatementKind::Throw { value, .. } => {
                let mut out = ts(&["throw"]);
                extend_stream(&mut out, self.emit(value));
                out.token(";");
                out
            }
            SemanticStatementKind::StoreIntrinsic {
                name, arguments, ..
            } => {
                let mut out = self.emit_invoke_void(name.as_ref(), arguments);
                out.token(";");
                out
            }
            _ => ts(&[";"]),
        }
    }

    fn emit_invoke_void(&self, name: &str, arguments: &[SemanticExpression]) -> TokenStream {
        let mut args: Vec<TokenStream> = vec![string_literal_stream(name)];
        args.extend(
            arguments
                .iter()
                .map(|argument| self.emit_residue_argument(argument)),
        );
        call_tokens(member_access(ts(&["Il2CppIntrinsics"]), "InvokeVoid"), args)
    }

    fn try_dimension_extents(array: &SemanticExpression) -> Option<Vec<i64>> {
        let SemanticExpressionKind::NewArray {
            length,
            extra_lengths,
            elements,
            ..
        } = &array.kind
        else {
            return None;
        };
        let mut lengths: Vec<&SemanticExpression> = vec![length.as_ref()];
        lengths.extend(extra_lengths.iter());
        let mut dimensions: Vec<i64> = Vec::new();
        let mut product: i64 = 1;
        for dim in lengths {
            let value = SemanticConstants::try_int64(dim)?;
            if value <= 0 || value > i32::MAX as i64 {
                return None;
            }
            dimensions.push(value);
            product = product.checked_mul(value)?;
            if product > elements.len() as i64 {
                return None;
            }
        }
        if product != elements.len() as i64 {
            return None;
        }
        Some(dimensions)
    }

    fn build_multi_dimensional_initializer(
        &self,
        elements: &[SemanticExpression],
        element_type: &TypeKey,
        extents: &[i64],
        dimension: usize,
        offset: usize,
    ) -> TokenStream {
        let count = extents[dimension] as usize;
        let mut out = ts(&["{"]);
        if dimension == extents.len() - 1 {
            let leaves: Vec<TokenStream> = (0..count)
                .map(|i| self.initializer_element(&elements[offset + i], element_type))
                .collect();
            join_streams(&mut out, leaves, ",");
        } else {
            let stride: usize = extents[dimension + 1..].iter().product::<i64>() as usize;
            let groups: Vec<TokenStream> = (0..count)
                .map(|i| {
                    self.build_multi_dimensional_initializer(
                        elements,
                        element_type,
                        extents,
                        dimension + 1,
                        offset + i * stride,
                    )
                })
                .collect();
            join_streams(&mut out, groups, ",");
        }
        out.token("}");
        out
    }

    fn emit_new_array(&self, array: &SemanticExpression) -> TokenStream {
        let SemanticExpressionKind::NewArray {
            element_type,
            length,
            extra_lengths,
            elements,
            raw_byte_elements,
        } = &array.kind
        else {
            return self.emit(array);
        };
        if !CSharpTypeRenderer::is_direct_type_name(element_type) {
            return Self::emit_generic_intrinsic(
                &array.ty,
                "Invoke",
                vec![
                    string_literal_stream(&format!("array.new:{}", element_type)),
                    self.emit(length),
                ],
            );
        }
        let rank = 1 + extra_lengths.len();
        let element_name = CSharpTypeRenderer::render_name(&TypeConstraint::ManagedValue {
            ty: element_type.clone(),
            evidence: array.evidence.clone(),
        });
        let has_initializer = !elements.is_empty() || !raw_byte_elements.is_empty();
        if has_initializer {
            let initializer: TokenStream = if !raw_byte_elements.is_empty() {
                let mut init = ts(&["{"]);
                extend_stream(
                    &mut init,
                    CSharpRawByteArrays::pack_marker(raw_byte_elements),
                );
                init.token("}");
                init
            } else if rank >= 2 {
                match Self::try_dimension_extents(array) {
                    Some(extents) => self.build_multi_dimensional_initializer(
                        elements,
                        element_type,
                        &extents,
                        0,
                        0,
                    ),
                    None => brace_initializer(
                        elements
                            .iter()
                            .map(|item| self.initializer_element(item, element_type))
                            .collect(),
                    ),
                }
            } else {
                brace_initializer(
                    elements
                        .iter()
                        .map(|item| self.initializer_element(item, element_type))
                        .collect(),
                )
            };
            let omitted_rank = format!("[{}", ",".repeat(rank - 1)) + "]";
            let mut out = ts(&["new"]);
            out.token(insert_rank_text(&element_name, &omitted_rank));
            extend_stream(&mut out, initializer);
            return out;
        }
        let mut lengths: Vec<&SemanticExpression> = vec![length.as_ref()];
        lengths.extend(extra_lengths.iter());
        let length_streams: Vec<TokenStream> = lengths.iter().map(|dim| self.emit(dim)).collect();
        // 长度按 token 流写出来（不压成一个字符串 token）：`this.` 省略等纯语法收尾
        // 要在 token 流上认得出 `this.x`，压成一颗 token 就漏掉了。
        let mut out = ts(&["new"]);
        let (head, tail) = match element_name.find('[') {
            Some(pos) => (&element_name[..pos], &element_name[pos..]),
            None => (element_name.as_str(), ""),
        };
        out.token(head);
        out.token("[");
        join_streams(&mut out, length_streams, ",");
        out.token("]");
        if !tail.is_empty() {
            out.token(tail);
        }
        out
    }

    fn emit_intrinsic(&self, intrinsic: &SemanticExpression) -> TokenStream {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            usage_field,
            ..
        } = &intrinsic.kind
        else {
            return self.emit(intrinsic);
        };
        if name.as_ref() == "Default" {
            let zero: Option<SemanticExpression> =
                match CSharpTypeRenderer::render_name(&intrinsic.ty).as_str() {
                    "float" => Some(make_constant(
                        ConstValue::F32(0.0),
                        intrinsic.ty.clone(),
                        &intrinsic.evidence,
                    )),
                    "double" => Some(make_constant(
                        ConstValue::F64(0.0),
                        intrinsic.ty.clone(),
                        &intrinsic.evidence,
                    )),
                    "int" => Some(make_constant(
                        ConstValue::I32(0),
                        intrinsic.ty.clone(),
                        &intrinsic.evidence,
                    )),
                    "long" => Some(make_constant(
                        ConstValue::I64(0),
                        intrinsic.ty.clone(),
                        &intrinsic.evidence,
                    )),
                    "uint" => Some(make_constant(
                        ConstValue::U32(0),
                        intrinsic.ty.clone(),
                        &intrinsic.evidence,
                    )),
                    "ulong" => Some(make_constant(
                        ConstValue::U64(0),
                        intrinsic.ty.clone(),
                        &intrinsic.evidence,
                    )),
                    "bool" => Some(make_constant(
                        ConstValue::Bool(false),
                        intrinsic.ty.clone(),
                        &intrinsic.evidence,
                    )),
                    _ => None,
                };
            if zero.is_none() {
                if let TypeConstraint::ManagedReference {
                    ty: Some(reference),
                    ..
                } = &intrinsic.ty
                {
                    if !CSharpCoercion::is_unbound_type_parameter(reference)
                        && CSharpCoercion::is_value_type(reference) == Some(false)
                    {
                        return ts(&["null"]);
                    }
                }
            }
            return match zero {
                Some(zero) => CSharpExpressionPrimitives::constant(&zero, self.enums_ref()),
                None => {
                    let mut out = ts(&["default", "("]);
                    extend_stream(&mut out, CSharpTypeRenderer::render_storage(&intrinsic.ty));
                    out.token(")");
                    out
                }
            };
        }
        if name.as_ref() == "metadata.field_data" {
            if let Some(rva_field) = usage_field {
                let field_expr = member_access_stream(
                    CSharpTypeRenderer::render(&TypeConstraint::ManagedReference {
                        ty: Some(rva_field.declaring_type.clone()),
                        evidence: intrinsic.evidence.clone(),
                    }),
                    ts(&[&CSharpNames::identifier(
                        Some(rva_field.name.as_ref()),
                        "unknown",
                    )]),
                );
                let unsafe_name = "System.Runtime.CompilerServices.Unsafe";
                let in_arg = with_ref_kind(field_expr, "in");
                let as_ref_call =
                    call_tokens(member_access(ts(&[unsafe_name]), "AsRef"), vec![in_arg]);
                let ref_arg = with_ref_kind(as_ref_call, "ref");
                return call_tokens(
                    member_access(ts(&[unsafe_name]), "AsPointer"),
                    vec![ref_arg],
                );
            }
        }
        if name.as_ref() == "stackalloc" && arguments.len() == 1 {
            let stack_length = &arguments[0];
            if let TypeConstraint::NativePointer {
                pointee: Some(pointee),
                ..
            } = &intrinsic.ty
            {
                let elem_size = Self::pointer_element_size(pointee);
                if elem_size == Some(1) {
                    let mut out = ts(&["stackalloc"]);
                    extend_stream(&mut out, CSharpTypeRenderer::render_storage(pointee));
                    out.token("[");
                    extend_stream(&mut out, self.emit_array_index(stack_length));
                    out.token("]");
                    return out;
                }
                if let Some(size) = elem_size.filter(|size| *size > 1) {
                    if let Some(element_count) = self.element_count(stack_length, size) {
                        let mut out = ts(&["stackalloc"]);
                        extend_stream(&mut out, CSharpTypeRenderer::render_storage(pointee));
                        out.token("[");
                        extend_stream(&mut out, element_count);
                        out.token("]");
                        return out;
                    }
                }
                let mut raw = ts(&["stackalloc", "byte", "["]);
                extend_stream(&mut raw, self.emit_array_index(stack_length));
                raw.token("]");
                return cast_stream(
                    CSharpTypeRenderer::render_storage(&intrinsic.ty),
                    paren(raw),
                );
            }
            let mut out = ts(&["stackalloc", "byte", "["]);
            extend_stream(&mut out, self.emit_array_index(stack_length));
            out.token("]");
            return out;
        }
        if let Some(sentinel_arm) = FloatToIntSentinelFold::try_fold_select(intrinsic, None) {
            return self.emit(&sentinel_arm);
        }
        if let Some(selected) = self.try_emit_select(intrinsic) {
            return selected;
        }
        if let Some(rounded) = self.try_emit_math_round_intrinsic(intrinsic) {
            return rounded;
        }
        if let Some(loaded) = self.try_emit_identity_load(intrinsic) {
            return loaded;
        }
        if let Some(caught) = self.try_emit_caught_load(intrinsic) {
            return caught;
        }
        if let Some(arm) = self.try_emit_arm64_operator(intrinsic) {
            return arm;
        }
        if let Some(named) = NamedCallIntrinsicFolding::try_bind(
            name.as_ref(),
            arguments.clone(),
            intrinsic.ty.clone(),
            intrinsic.evidence.clone(),
            None,
            None,
        ) {
            return self.emit(&named);
        }
        if name.as_ref() == "abi.return_cast" && arguments.len() == 1 {
            return CSharpCoercion::apply(
                self.emit(&arguments[0]),
                &self.type_of(&arguments[0]),
                &intrinsic.ty,
            );
        }
        if let Some(type_of) = Self::try_emit_typeof(intrinsic) {
            return type_of;
        }
        if let Some(size_of) = self.try_emit_sizeof(intrinsic) {
            return size_of;
        }
        if let Some(converted) = self.try_emit_leftover_convert(intrinsic) {
            return converted;
        }
        if let Some(lookup) = self.try_emit_const_lookup(intrinsic) {
            return lookup;
        }
        if let Some(method_info) = Self::try_emit_method_info(intrinsic) {
            return method_info;
        }
        if let Some(field_info) = Self::try_emit_field_info(intrinsic) {
            return field_info;
        }
        if StructuredCxxPersonality::is_begin_catch(intrinsic)
            || StructuredCxxPersonality::is_caught_wrapper(intrinsic)
            || StructuredCxxPersonality::is_caught_exception(intrinsic)
        {
            return ts(&["e"]);
        }
        if name.as_ref() == "cselect" && arguments.len() == 3 {
            let (test, when_true, when_false): (
                &SemanticExpression,
                &SemanticExpression,
                &SemanticExpression,
            ) = match &arguments[0].kind {
                SemanticExpressionKind::Unary { operator, operand }
                    if operator.as_ref() == "!" && self.is_boolean_valued(operand) =>
                {
                    (operand, &arguments[2], &arguments[1])
                }
                _ => (&arguments[0], &arguments[1], &arguments[2]),
            };
            let int1 = TypeConstraint::Integer {
                width: 1,
                signedness: Signedness::Unsigned,
                evidence: test.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            };
            let condition_stream = if self.is_boolean_valued(test) {
                self.emit(test)
            } else {
                CSharpCoercion::apply(self.emit(test), &self.type_of(test), &int1)
            };
            let condition = parenthesize_if_needed(&condition_stream);
            if let Some(common) = self.unrelated_integer_arms(when_true, when_false, intrinsic) {
                return conditional_stream(
                    condition,
                    parenthesized_arm(&self.coerced(when_true, &common)),
                    parenthesized_arm(&self.coerced(when_false, &common)),
                );
            }
            let c_true_type = self.type_of(when_true);
            let c_false_type = self.type_of(when_false);
            if let (
                TypeConstraint::ManagedReference {
                    ty: Some(ctk), ..
                },
                TypeConstraint::ManagedReference {
                    ty: Some(cfk), ..
                },
            ) = (&c_true_type, &c_false_type)
            {
                if CSharpTypeRenderer::render_name(&c_true_type)
                    != CSharpTypeRenderer::render_name(&c_false_type)
                    && type_hierarchy(ctk, cfk) != Some(true)
                    && type_hierarchy(cfk, ctk) != Some(true)
                {
                    let common_ref = CSharpCoercion::common_supertype()
                        .and_then(|hook| hook(&[ctk.clone(), cfk.clone()]))
                        .filter(|lub| {
                            !Self::is_system_object_type(lub)
                                && self.is_nameable_here(lub)
                                && CSharpTypeRenderer::is_direct_type_name(lub)
                        })
                        .map(|lub| {
                            CSharpTypeRenderer::render(&TypeConstraint::ManagedReference {
                                ty: Some(lub),
                                evidence: intrinsic.evidence.clone(),
                            })
                        })
                        .unwrap_or_else(|| token_stream_from_text("object"));
                    let boxed_true = cast_stream(common_ref, paren(self.emit(when_true)));
                    return conditional_stream(
                        condition,
                        parenthesized_arm(&paren(boxed_true)),
                        parenthesized_arm(&self.emit(when_false)),
                    );
                }
            }
            let selected = self.type_of(intrinsic);
            return conditional_stream(
                condition,
                parenthesized_arm(&self.emit_select_arm(when_true, when_false, Some(&selected))),
                parenthesized_arm(&self.emit_select_arm(when_false, when_true, Some(&selected))),
            );
        }
        if let Some(span_construction) = self.try_emit_span_construction(intrinsic) {
            return span_construction;
        }
        if name.as_ref() == "call.unknown" {
            if let Some(census) = UnknownCallCensus::current() {
                census.record_residual(&intrinsic.evidence);
            }
        }
        self.trace_invoke(name.as_ref(), arguments, &intrinsic.evidence);
        let mut intrinsic_args: Vec<TokenStream> = vec![string_literal_stream(name.as_ref())];
        intrinsic_args.extend(
            arguments
                .iter()
                .map(|argument| self.emit_residue_argument(argument)),
        );
        Self::emit_generic_intrinsic(&intrinsic.ty, "Invoke", intrinsic_args)
    }

    pub(crate) fn emit_residue_argument(&self, argument: &SemanticExpression) -> TokenStream {
        let ty = self.type_of(argument);
        if matches!(&ty, TypeConstraint::NativePointer { .. }) && Self::is_null_constant(argument) {
            return ts(&["0L"]);
        }
        if CSharpTypeRenderer::is_pointer(&ty) {
            return cast_stream(ts(&["long"]), parenthesize_if_needed(&(self.emit(argument))));
        }
        if Self::is_span_value(&ty) || Self::is_span_value(&argument.ty) {
            return call_tokens(
                member_access(
                    token_stream_from_text("Il2CppIntrinsics"),
                    "ToPointer",
                ),
                vec![self.emit(argument)],
            );
        }
        self.emit(argument)
    }

    fn emit_await(&self, await_expression: &SemanticExpression) -> TokenStream {
        let SemanticExpressionKind::Await { expression } = &await_expression.kind else {
            return self.emit(await_expression);
        };
        let mut out = ts(&["await"]);
        extend_stream(&mut out, self.emit_operand(expression, None, false));
        out
    }

    fn try_emit_arm64_operator(&self, intrinsic: &SemanticExpression) -> Option<TokenStream> {
        if let Some(bitfield) = Arm64BitfieldSemantics::lower(intrinsic) {
            return Some(self.emit(&bitfield));
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &intrinsic.kind
        else {
            return None;
        };
        let binary = |op: &str| {
            self.emit(&make_binary(
                op,
                arguments[0].clone(),
                arguments[1].clone(),
                intrinsic.ty.clone(),
                &intrinsic.evidence,
            ))
        };
        match (name.as_ref(), arguments.len()) {
            ("arm64.add" | "ptr.add", 2) => Some(binary("+")),
            ("arm64.sub" | "ptr.subtract", 2) => Some(binary("-")),
            ("arm64.mul", 2) => Some(binary("*")),
            ("arm64.and", 2) => Some(binary("&")),
            ("arm64.orr", 2) => Some(binary("|")),
            ("arm64.eor", 2) => Some(binary("^")),
            ("arm64.neg" | "arm64.fneg", 1) => Some(self.emit(&make_unary(
                "-",
                arguments[0].clone(),
                intrinsic.ty.clone(),
                &intrinsic.evidence,
            ))),
            ("arm64.dup" | "arm64.lane_splat", 1) => Some(match Self::splat_float(intrinsic) {
                Some(splat) => self.emit(&splat),
                None => self.emit(&arguments[0]),
            }),
            _ => None,
        }
    }

    fn initializer_element(
        &self,
        element: &SemanticExpression,
        element_type: &TypeKey,
    ) -> TokenStream {
        if let SemanticExpressionKind::Call {
            method,
            display_name,
            arguments,
            parameter_types,
            ..
        } = &element.kind
        {
            let method_ok = match method {
                None => true,
                Some(m) => m.name.as_ref() == "op_Implicit",
            };
            if display_name.as_ref() == "op_Implicit"
                && method_ok
                && arguments.len() == 1
                && type_key_of(&element.ty)
                    .is_some_and(|produced| TypeKey::same_definition(&produced, element_type))
                && !parameter_types.is_empty()
            {
                let operand = &arguments[0];
                if matches!(operand.kind, SemanticExpressionKind::Constant { .. })
                    || CSharpTypeRenderer::render_name(&self.type_of(operand))
                        == CSharpTypeRenderer::render_name(&parameter_types[0])
                {
                    return self.as_declared_params(parameter_types, operand, 0);
                }
            }
        }
        if matches!(element.kind, SemanticExpressionKind::Constant { .. }) {
            let target = ManagedArrayType::constraint_of(element_type, &element.evidence);
            if let Some(typed) = CSharpLiteralTyping::retpe(element, &target, self.enums_ref()) {
                return self.emit(&typed);
            }
        }
        // `new object[] { e.Collected }`：元素位置本来就按 `object` 收，装箱是隐式的，不写 `(object)`。
        if let SemanticExpressionKind::Unary { operator, operand } = &element.kind
            && operator.as_ref() == "box"
            && Self::is_system_object_type(element_type)
        {
            return self.emit(operand);
        }
        let narrow_element = ManagedArrayType::constraint_of(element_type, &element.evidence);
        if !matches!(element.kind, SemanticExpressionKind::Constant { .. })
            && matches!(&narrow_element, TypeConstraint::Integer { width, .. } if *width < 32)
            && matches!(
                self.type_of(element),
                TypeConstraint::Integer { .. } | TypeConstraint::Unknown { .. }
            )
        {
            return CSharpCoercion::apply(
                self.emit(element),
                &self.type_of(element),
                &narrow_element,
            );
        }
        self.emit(element)
    }

    fn initializer_member(
        &self,
        member: &TypeConstraint,
        value: &SemanticExpression,
        index: usize,
        types: &[TypeConstraint],
    ) -> TokenStream {
        if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &value.kind {
            if name.as_ref() == "Default"
                && !matches!(
                    member,
                    TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
                )
                && !CSharpCoercion::boxes_type_parameter_zero(&value.ty, member)
            {
                return self.emit(&with_type(value, member.clone()));
            }
        }
        if self.is_scalar_parameter(member) {
            CSharpLiteralSuffix::plain_for(
                self.as_declared_params(types, value, index),
                &CSharpTypeRenderer::render_name(member),
            )
        } else {
            CSharpCoercion::apply(self.emit(value), &self.type_of(value), member)
        }
    }

    pub fn splat_float(expression: &SemanticExpression) -> Option<SemanticExpression> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "arm64.dup" | "arm64.lane_splat") || arguments.len() != 1 {
            return None;
        }
        if !matches!(expression.ty, TypeConstraint::Float { .. }) {
            return None;
        }
        let constant = &arguments[0];
        if !matches!(constant.ty, TypeConstraint::Integer { .. }) {
            return None;
        }
        let raw = SemanticConstants::try_int64(constant)?;
        let lane = lane_float(raw)?;
        Some(make_constant(
            ConstValue::F32(lane),
            TypeConstraint::Float {
                width: 32,
                evidence: constant.evidence.clone(),
            },
            &constant.evidence,
        ))
    }

    fn try_emit_unbound_named_call(&self, call: &SemanticExpression) -> Option<TokenStream> {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver,
            arguments,
            ..
        } = &call.kind
        else {
            return None;
        };
        if method.is_some() {
            return None;
        }
        let display = display_name.as_ref();
        let prefixed = if display.starts_with("call.") {
            display.to_string()
        } else {
            format!("call.{}", display)
        };
        let name = NamedCallIntrinsicFolding::try_bare_name(&prefixed)?;
        let property = CSharpNames::property_of(Some(&name), arguments.len() as i32);
        let member_name = property
            .clone()
            .unwrap_or_else(|| CSharpNames::method_identifier(Some(&name), "UnknownCall"));
        let target: TokenStream = match receiver {
            Some(receiver)
                if self.can_emit_named_receiver(
                    receiver,
                    &name,
                    property.is_some(),
                    arguments.len() as i32,
                ) =>
            {
                let disposable_type = TypeKey::new("mscorlib.dll", "System", "IDisposable");
                let receiver_syntax = if property.is_none()
                    && name == "Dispose"
                    && arguments.is_empty()
                    && self.needs_declaring_type_cast(receiver, &disposable_type)
                {
                    self.receiver_as(receiver, &disposable_type)
                } else {
                    self.member_receiver(receiver)
                };
                member_access(receiver_syntax, &member_name)
            }
            None => ts(&[&member_name]),
            Some(_) => return None,
        };
        if let Some(_) = property {
            return Some(if arguments.is_empty() {
                target
            } else {
                binary_tokens("=", target, self.emit(&arguments[0]))
            });
        }
        Some(call_tokens(
            target,
            arguments
                .iter()
                .map(|argument| self.emit(argument))
                .collect(),
        ))
    }

    fn can_emit_named_receiver(
        &self,
        receiver: &SemanticExpression,
        bare_name: &str,
        is_property: bool,
        argument_count: i32,
    ) -> bool {
        if self.needs_receiver_cast(receiver) {
            return !is_property
                && ((matches!(bare_name, "ToString" | "GetHashCode" | "GetType")
                    && argument_count == 0)
                    || (bare_name == "Equals" && argument_count == 1));
        }
        self.can_invoke_directly(receiver)
            || matches!(
                receiver.kind,
                SemanticExpressionKind::Parameter { .. }
                    | SemanticExpressionKind::Local { .. }
                    | SemanticExpressionKind::Field { .. }
                    | SemanticExpressionKind::NewObject { .. }
                    | SemanticExpressionKind::Call { .. }
            )
    }

    fn try_emit_math_round_intrinsic(&self, intrinsic: &SemanticExpression) -> Option<TokenStream> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &intrinsic.kind
        else {
            return None;
        };
        if arguments.len() != 1 {
            return None;
        }
        let (method, to_integer, away_from_zero, unsigned): (&str, bool, bool, bool) =
            match name.as_ref() {
                "arm64.frintp" => ("Ceiling", false, false, false),
                "arm64.frintm" => ("Floor", false, false, false),
                "arm64.frintn" | "arm64.frintx" | "arm64.frinti" | "arm64.frint32x"
                | "arm64.frint64x" => ("Round", false, false, false),
                "arm64.frinta" => ("Round", false, true, false),
                "arm64.frintz" | "arm64.frint32z" | "arm64.frint64z" => {
                    ("Truncate", false, false, false)
                }
                "arm64.fcvtps" => ("Ceiling", true, false, false),
                "arm64.fcvtpu" => ("Ceiling", true, false, true),
                "arm64.fcvtms" => ("Floor", true, false, false),
                "arm64.fcvtmu" => ("Floor", true, false, true),
                "arm64.fcvtns" => ("Round", true, false, false),
                "arm64.fcvtnu" => ("Round", true, false, true),
                "arm64.fcvtas" => ("Round", true, true, false),
                "arm64.fcvtau" => ("Round", true, true, true),
                _ => return None,
            };
        let mut args: Vec<TokenStream> = vec![self.emit(&arguments[0])];
        if away_from_zero {
            args.push(ts(&["System.MidpointRounding.AwayFromZero"]));
        }
        let rounded = call_tokens(member_access(ts(&["System.Math"]), method), args);
        if !to_integer {
            if matches!(intrinsic.ty, TypeConstraint::Float { width: 32, .. })
                || (matches!(
                    self.type_of(&arguments[0]),
                    TypeConstraint::Float { width: 32, .. }
                ) && !matches!(intrinsic.ty, TypeConstraint::Float { width: 64, .. }))
            {
                return Some(cast_stream(ts(&["float"]), rounded));
            }
            return Some(rounded);
        }
        let is_unsigned = unsigned
            || matches!(
                intrinsic.ty,
                TypeConstraint::Integer {
                    signedness: Signedness::Unsigned,
                    ..
                }
            );
        let is_wide = matches!(intrinsic.ty, TypeConstraint::Integer { width: 64, .. });
        let integer_word = match (is_wide, is_unsigned) {
            (true, true) => "ulong",
            (true, false) => "long",
            (false, true) => "uint",
            (false, false) => "int",
        };
        Some(cast_stream(ts(&[integer_word]), rounded))
    }

    fn try_emit_float_to_int_sentinel(
        &self,
        condition: &SemanticExpression,
        when_true: &SemanticExpression,
        when_false: &SemanticExpression,
    ) -> Option<TokenStream> {
        let value = FloatToIntSentinel::try_unwrap(
            condition,
            &Arc::new(when_true.clone()),
            &Arc::new(when_false.clone()),
        )?;
        Some(cast_stream(ts(&["int"]), parenthesize_if_needed(&(self.emit(&value)))))
    }

    fn try_emit_caught_load(&self, intrinsic: &SemanticExpression) -> Option<TokenStream> {
        let source = StructuredCxxPersonality::try_offset_zero_load(intrinsic)?;
        if StructuredCxxPersonality::is_begin_catch(source)
            || StructuredCxxPersonality::is_caught_wrapper(source)
            || StructuredCxxPersonality::is_caught_exception(source)
        {
            Some(ts(&["e"]))
        } else {
            None
        }
    }

    fn try_emit_identity_load(&self, intrinsic: &SemanticExpression) -> Option<TokenStream> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &intrinsic.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "load.unknown" | "load.compound") || arguments.len() != 1 {
            return None;
        }
        let source = &arguments[0];
        if !Self::is_managed_string(&self.type_of(source)) {
            return None;
        }
        if !Self::is_managed_string(&intrinsic.ty)
            && !matches!(intrinsic.ty, TypeConstraint::Unknown { .. })
        {
            return None;
        }
        Some(self.emit(source))
    }

    fn try_emit_type_from_handle(&self, call: &SemanticExpression) -> Option<TokenStream> {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            arguments,
            ..
        } = &call.kind
        else {
            return None;
        };
        let name: &str = method
            .as_ref()
            .map(|m| m.name.as_ref())
            .unwrap_or_else(|| tail_name(display_name));
        if !name.ends_with("GetTypeFromHandle") || arguments.len() != 1 {
            return None;
        }
        let mut inner = self.emit(&arguments[0]);
        loop {
            if is_parenthesized_stream(&inner) {
                inner = strip_outer_parens(inner);
                continue;
            }
            if let Some(operand) = strip_cast_prefix(&inner) {
                inner = operand;
                continue;
            }
            break;
        }
        if is_typeof_stream(&inner) {
            Some(inner)
        } else {
            None
        }
    }

    fn try_emit_typeof(intrinsic: &SemanticExpression) -> Option<TokenStream> {
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &intrinsic.kind else {
            return None;
        };
        let (_, full_name) = try_parse_type_usage_name(name.as_ref())?;
        if full_name == "System.Void" {
            return Some(ts(&["typeof", "(", "void", ")"]));
        }
        let rank = ManagedArrayType::rank_of_name(&full_name);
        if rank >= 1 {
            let suffix = ManagedArrayType::rank_suffix(rank);
            let base = &full_name[..full_name.len() - suffix.len()];
            let text = format!("{}{}", CSharpNames::type_name(base), suffix);
            return Some(ts(&["typeof", "(", &text, ")"]));
        }
        if TypeofName::try_split(&full_name).is_some() {
            let text = Self::typeof_argument(&full_name);
            return Some(ts(&["typeof", "(", &text, ")"]));
        }
        Some(ts(&[
            "typeof",
            "(",
            &CSharpNames::type_name(&full_name),
            ")",
        ]))
    }

    fn typeof_argument(name: &str) -> String {
        if name.is_empty() {
            return String::new();
        }
        let rank = ManagedArrayType::rank_of_name(name);
        if rank >= 1 {
            let suffix = ManagedArrayType::rank_suffix(rank);
            let head = &name[..name.len() - suffix.len()];
            return format!("{}{}", Self::typeof_argument(head), suffix);
        }
        match TypeofName::try_split(name) {
            Some((head, arguments)) => {
                let rendered: Vec<String> = arguments
                    .iter()
                    .map(|arg| Self::typeof_argument(arg))
                    .collect();
                CSharpNames::generic_type_name("", &head, Some(&rendered))
            }
            None => CSharpTypeRenderer::managed_name(name),
        }
    }

    fn try_emit_sizeof(&self, intrinsic: &SemanticExpression) -> Option<TokenStream> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &intrinsic.kind
        else {
            return None;
        };
        if name.as_ref() != "sizeof" || arguments.is_empty() {
            return None;
        }
        let mut type_stream: TokenStream = CSharpTypeRenderer::render_storage(&arguments[0].ty);
        if let SemanticExpressionKind::RuntimeIntrinsic { .. } = &arguments[0].kind {
            if let Some(type_of) = Self::try_emit_typeof(&arguments[0]) {
                if let Some(inner) = strip_typeof(&type_of) {
                    type_stream = inner;
                }
            }
        }
        let mut out = ts(&["sizeof", "("]);
        extend_stream(&mut out, type_stream);
        out.token(")");
        Some(out)
    }

    fn try_emit_leftover_convert(&self, intrinsic: &SemanticExpression) -> Option<TokenStream> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &intrinsic.kind
        else {
            return None;
        };
        if arguments.is_empty() {
            return None;
        }
        let bare = name.as_ref().strip_prefix("ssa.").unwrap_or(name.as_ref());
        if !matches!(
            bare,
            "float_convert"
                | "int_convert"
                | "uint_convert"
                | "cast"
                | "sign_extend"
                | "zero_extend"
                | "truncate"
                | "bit_cast"
        ) {
            return None;
        }
        Some(self.emit(&make_unary(
            bare,
            arguments[0].clone(),
            intrinsic.ty.clone(),
            &intrinsic.evidence,
        )))
    }

    fn try_emit_guarded_const_lookup_select(
        &self,
        condition: &SemanticExpression,
        when_true: &SemanticExpression,
        when_false: &SemanticExpression,
    ) -> Option<TokenStream> {
        let peeled_true = Self::peel_non_narrowing_int_cast(when_true);
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &peeled_true.kind
        {
            if name.as_ref() == "const.lookup"
                && arguments.len() >= 3
                && self.is_exact_const_lookup_bounds_guard(condition, true, &peeled_true)
            {
                return self.try_emit_const_lookup_with_fallback(&peeled_true, Some(when_false));
            }
        }
        let peeled_false = Self::peel_non_narrowing_int_cast(when_false);
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &peeled_false.kind
        {
            if name.as_ref() == "const.lookup"
                && arguments.len() >= 3
                && self.is_exact_const_lookup_bounds_guard(condition, false, &peeled_false)
            {
                return self.try_emit_const_lookup_with_fallback(&peeled_false, Some(when_true));
            }
        }
        None
    }

    fn is_exact_const_lookup_bounds_guard(
        &self,
        condition: &SemanticExpression,
        on_true_branch: bool,
        lookup: &SemanticExpression,
    ) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &lookup.kind else {
            return false;
        };
        if arguments.len() < 3 {
            return false;
        }
        let target_idx = self.peel_enum_index_cast(&arguments[0]);
        if matches!(
            &Self::peel_non_narrowing_int_cast(&target_idx).kind,
            SemanticExpressionKind::Binary { operator, .. }
                if matches!(operator.as_ref(), "+" | "-")
        ) {
            return false;
        }
        if let SemanticExpressionKind::Unary { operator, operand } = &condition.kind {
            if operator.as_ref() == "!" {
                return self.is_exact_const_lookup_bounds_guard(
                    operand,
                    !on_true_branch,
                    lookup,
                );
            }
        }
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
            ..
        } = &condition.kind
        else {
            return false;
        };
        if (on_true_branch && operator.as_ref() == "&&")
            || (!on_true_branch && operator.as_ref() == "||")
        {
            return (self.is_zero_lower_bound(left, on_true_branch, &target_idx)
                && self.is_exact_upper_bound_guard(right, on_true_branch, lookup, true))
                || (self.is_zero_lower_bound(right, on_true_branch, &target_idx)
                    && self.is_exact_upper_bound_guard(left, on_true_branch, lookup, true));
        }
        self.is_exact_upper_bound_guard(condition, on_true_branch, lookup, false)
    }

    fn is_zero_lower_bound(
        &self,
        bound_expr: &SemanticExpression,
        on_true_branch: bool,
        target_idx: &SemanticExpression,
    ) -> bool {
        if let SemanticExpressionKind::Unary { operator, operand } = &bound_expr.kind {
            if operator.as_ref() == "!" {
                return self.is_zero_lower_bound(operand, !on_true_branch, target_idx);
            }
        }
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
            ..
        } = &bound_expr.kind
        else {
            return false;
        };
        let effective = if on_true_branch {
            Some(operator.as_ref())
        } else {
            match operator.as_ref() {
                ">" => Some("<="),
                ">u" => Some("<=u"),
                ">=" => Some("<"),
                ">=u" => Some("<u"),
                "<" => Some(">="),
                "<u" => Some(">=u"),
                "<=" => Some(">"),
                "<=u" => Some(">u"),
                _ => None,
            }
        };
        match effective {
            Some(op) if matches!(op, ">=" | ">=u") => {
                SemanticConstants::try_int64(right) == Some(0)
                    && StructuralEquality::equal_expression(
                        &self.peel_enum_index_cast(left),
                        target_idx,
                    )
            }
            Some(op) if matches!(op, "<=" | "<=u") => {
                SemanticConstants::try_int64(left) == Some(0)
                    && StructuralEquality::equal_expression(
                        &self.peel_enum_index_cast(right),
                        target_idx,
                    )
            }
            Some(op) if matches!(op, ">" | ">u") => {
                SemanticConstants::try_int64(right) == Some(-1)
                    && StructuralEquality::equal_expression(
                        &self.peel_enum_index_cast(left),
                        target_idx,
                    )
            }
            _ => false,
        }
    }

    fn is_exact_upper_bound_guard(
        &self,
        condition: &SemanticExpression,
        on_true_branch: bool,
        lookup: &SemanticExpression,
        allow_signed_with_proven_lower: bool,
    ) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &lookup.kind else {
            return false;
        };
        if arguments.len() < 3 {
            return false;
        }
        let count = arguments.len() as i64 - 1;
        let target_idx = self.peel_enum_index_cast(&arguments[0]);
        if let SemanticExpressionKind::Unary { operator, operand } = &condition.kind {
            if operator.as_ref() == "!" {
                return self.is_exact_upper_bound_guard(
                    operand,
                    !on_true_branch,
                    lookup,
                    allow_signed_with_proven_lower,
                );
            }
        }
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
            ..
        } = &condition.kind
        else {
            return false;
        };
        let effective_op = if on_true_branch {
            Some(operator.as_ref())
        } else {
            match operator.as_ref() {
                ">" => Some("<="),
                ">u" => Some("<=u"),
                ">=" => Some("<"),
                ">=u" => Some("<u"),
                "<" => Some(">="),
                "<u" => Some(">=u"),
                "<=" => Some(">"),
                "<=u" => Some(">u"),
                _ => None,
            }
        };
        let Some(effective_op) = effective_op else {
            return false;
        };
        let (limit, cmp_idx, inclusive, is_unsigned) =
            if let Some(limit) = SemanticConstants::try_int64(right) {
                let is_unsigned = allow_signed_with_proven_lower
                    || matches!(effective_op, "<u" | "<=u")
                    || matches!(
                        self.type_of(left),
                        TypeConstraint::Integer {
                            signedness: Signedness::Unsigned,
                            ..
                        }
                    )
                    || matches!(
                        self.type_of(right),
                        TypeConstraint::Integer {
                            signedness: Signedness::Unsigned,
                            ..
                        }
                    );
                let inclusive = if matches!(effective_op, "<" | "<u") {
                    false
                } else if matches!(effective_op, "<=" | "<=u") {
                    true
                } else {
                    return false;
                };
                (limit, left, inclusive, is_unsigned)
            } else if let Some(limit) = SemanticConstants::try_int64(left) {
                let is_unsigned = allow_signed_with_proven_lower
                    || matches!(effective_op, ">u" | ">=u")
                    || matches!(
                        self.type_of(right),
                        TypeConstraint::Integer {
                            signedness: Signedness::Unsigned,
                            ..
                        }
                    )
                    || matches!(
                        self.type_of(left),
                        TypeConstraint::Integer {
                            signedness: Signedness::Unsigned,
                            ..
                        }
                    );
                let inclusive = if matches!(effective_op, ">" | ">u") {
                    false
                } else if matches!(effective_op, ">=" | ">=u") {
                    true
                } else {
                    return false;
                };
                (limit, right, inclusive, is_unsigned)
            } else {
                return false;
            };
        if !is_unsigned {
            return false;
        }
        let max_val = if inclusive { limit } else { limit - 1 };
        max_val == count - 1
            && StructuralEquality::equal_expression(
                &self.peel_enum_index_cast(cmp_idx),
                &target_idx,
            )
    }

    fn try_emit_const_lookup(&self, intrinsic: &SemanticExpression) -> Option<TokenStream> {
        self.try_emit_const_lookup_with_fallback(intrinsic, None)
    }

    fn try_emit_const_lookup_with_fallback(
        &self,
        intrinsic: &SemanticExpression,
        fallback: Option<&SemanticExpression>,
    ) -> Option<TokenStream> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &intrinsic.kind
        else {
            return None;
        };
        if name.as_ref() != "const.lookup" || arguments.len() < 3 {
            return None;
        }
        let mut index = self.peel_enum_index_cast(&arguments[0]);
        let mut bias: i64 = 0;
        let unwrapped_index = Self::peel_non_narrowing_int_cast(&index);
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
            ..
        } = &unwrapped_index.kind
        {
            if matches!(operator.as_ref(), "-" | "+")
                && matches!(right.kind, SemanticExpressionKind::Constant { .. })
            {
                let peeled_minuend = self.peel_enum_index_cast(left);
                if self.enum_key(&self.type_of(&peeled_minuend)).is_some() {
                    if let Some(first) = SemanticConstants::try_int64(right) {
                        bias = if operator.as_ref() == "-" {
                            first
                        } else {
                            -first
                        };
                        index = peeled_minuend;
                    }
                }
            }
        }
        let index_type = self.type_of(&index);
        let enum_target = CSharpLiteralTyping::is_enum_target(&intrinsic.ty, self.enums_ref());
        let mut arms: Vec<TokenStream> = Vec::new();
        for slot in 1..arguments.len() {
            let pattern_constant = make_constant(
                ConstValue::I64(slot as i64 - 1 + bias),
                index_type.clone(),
                &index.evidence,
            );
            let pattern = CSharpLiteralSuffix::plain(CSharpExpressionPrimitives::constant(
                &pattern_constant,
                self.enums_ref(),
            ));
            let mut arm_expr = arguments[slot].clone();
            if enum_target && matches!(arm_expr.kind, SemanticExpressionKind::Constant { .. }) {
                if let Some(retyped) =
                    CSharpLiteralTyping::retpe(&arm_expr, &intrinsic.ty, self.enums_ref())
                {
                    arm_expr = retyped;
                }
            }
            let mut arm = pattern;
            arm.token("=>");
            extend_stream(&mut arm, self.emit(&arm_expr));
            arms.push(arm);
        }
        // 外层 `ssa.select` 已给出越界默认分支时直接作为 `_ => fallback` 发射；否则补 throw。
        let discard = if let Some(fallback) = fallback {
            let mut arm = ts(&["_", "=>"]);
            extend_stream(&mut arm, self.emit(fallback));
            arm
        } else {
            ts(&[
                "_",
                "=>",
                "throw",
                "new",
                "System.ArgumentOutOfRangeException",
                "(",
                ")",
            ])
        };
        arms.push(discard);
        let mut out = parenthesize_if_needed(&self.emit(&index));
        out.token("switch");
        out.token("{");
        join_streams(&mut out, arms, ",");
        out.token(",");
        out.token("}");
        Some(out)
    }

    fn peel_enum_index_cast(&self, expression: &SemanticExpression) -> SemanticExpression {
        fn narrowing(current: &SemanticExpression, inner: &SemanticExpression) -> bool {
            matches!(
                (&current.ty, &inner.ty),
                (TypeConstraint::Integer { width: dst, .. }, TypeConstraint::Integer { width: src, .. })
                    if *dst > 0 && *src > 0 && dst < src
            )
        }
        let mut current = expression.clone();
        loop {
            let SemanticExpressionKind::Unary { operator, operand } = &current.kind else {
                break;
            };
            if !matches!(
                operator.as_ref(),
                "cast"
                    | "zero_extend"
                    | "sign_extend"
                    | "int_convert"
                    | "uint_convert"
                    | "truncate"
            ) || narrowing(&current, operand)
            {
                break;
            }
            if self.enum_key(&self.type_of(operand)).is_some() {
                return (**operand).clone();
            }
            current = (**operand).clone();
        }
        expression.clone()
    }

    fn peel_non_narrowing_int_cast(expression: &SemanticExpression) -> SemanticExpression {
        let mut current = expression.clone();
        loop {
            let SemanticExpressionKind::Unary { operator, operand } = &current.kind else {
                break;
            };
            if !matches!(
                operator.as_ref(),
                "cast"
                    | "zero_extend"
                    | "sign_extend"
                    | "int_convert"
                    | "uint_convert"
                    | "truncate"
            ) {
                break;
            }
            let narrowing = matches!(
                (&current.ty, &operand.ty),
                (TypeConstraint::Integer { width: dst, .. }, TypeConstraint::Integer { width: src, .. })
                    if *dst > 0 && *src > 0 && dst < src
            );
            if narrowing {
                break;
            }
            current = (**operand).clone();
        }
        current
    }

    fn try_emit_method_info(intrinsic: &SemanticExpression) -> Option<TokenStream> {
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &intrinsic.kind else {
            return None;
        };
        let (_, full_name, method_name) = try_parse_usage_name(name.as_ref())?;
        let mut stem = CSharpNames::strip_shared_generic_suffix(Some(&method_name))
            .unwrap_or_else(|| method_name.clone());
        if let Some(tick) = stem.find('`') {
            if tick > 0 {
                stem.truncate(tick);
            }
        }
        if let Some(angle) = stem.find('<') {
            if angle > 0 {
                stem.truncate(angle);
            }
        }
        let display_member = CSharpNames::property_of(Some(&method_name), 0)
            .unwrap_or_else(|| CSharpNames::method_identifier(Some(&method_name), "Method"));
        let owner_name = CSharpNames::type_name(&full_name);
        let display = format!("{owner_name}.{display_member}");
        let owner_type_syntax = token_stream_from_text(&owner_name);
        let get_method =
            Self::build_reflection_member_lookup(owner_type_syntax, "GetMethod", &stem, Some(&display));
        if matches!(
            &intrinsic.ty,
            TypeConstraint::ManagedReference { ty: Some(key), .. }
                if key.namespace.as_ref() == "System.Reflection"
                    && matches!(key.name.as_ref(), "MethodInfo" | "MethodBase")
        ) {
            return Some(get_method);
        }
        let method_handle = member_access(get_method, "MethodHandle");
        if matches!(
            &intrinsic.ty,
            TypeConstraint::ManagedValue { ty: key, .. }
                if key.namespace.as_ref() == "System"
                    && key.name.as_ref() == "RuntimeMethodHandle"
        ) {
            return Some(method_handle);
        }
        Some(call_tokens(
            member_access(method_handle, "GetFunctionPointer"),
            Vec::new(),
        ))
    }

    fn try_emit_field_info(intrinsic: &SemanticExpression) -> Option<TokenStream> {
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &intrinsic.kind else {
            return None;
        };
        let prefix = "metadata.field:";
        let raw_name = name.as_ref().strip_prefix(prefix)?;
        let mut raw = raw_name.trim();
        if let Some(at_tag) = raw.rfind("@fieldRef[") {
            if raw.ends_with(']') {
                raw = &raw[..at_tag];
            }
        }
        let sep = raw.find("::");
        let valid = sep.is_some_and(|sep| sep > 0 && sep + 2 < raw.len());
        let Some(sep) = sep.filter(|_| valid) else {
            let target = if matches!(
                &intrinsic.ty,
                TypeConstraint::ManagedValue { ty: key, .. }
                    if key.namespace.as_ref() == "System"
                        && key.name.as_ref() == "RuntimeFieldHandle"
            ) {
                "global::System.RuntimeFieldHandle"
            } else {
                "global::System.IntPtr"
            };
            let mut out = ts(&["default", "("]);
            extend_stream(&mut out, token_stream_from_text(target));
            out.token(")");
            return Some(out);
        };
        let owner_full_name = &raw[..sep];
        let field_name = &raw[sep + 2..];
        let owner_type_syntax = token_stream_from_text(&CSharpNames::type_name(owner_full_name));
        let get_field =
            Self::build_reflection_member_lookup(owner_type_syntax, "GetField", field_name, None);
        if matches!(
            &intrinsic.ty,
            TypeConstraint::ManagedReference { ty: Some(key), .. }
                if key.namespace.as_ref() == "System.Reflection"
                    && matches!(key.name.as_ref(), "FieldInfo" | "MemberInfo")
        ) {
            return Some(get_field);
        }
        let field_handle = member_access(get_field, "FieldHandle");
        if matches!(
            &intrinsic.ty,
            TypeConstraint::Integer { .. } | TypeConstraint::NativePointer { .. }
        ) {
            return Some(member_access(field_handle, "Value"));
        }
        Some(field_handle)
    }

    fn try_emit_span_construction(&self, intrinsic: &SemanticExpression) -> Option<TokenStream> {
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &intrinsic.kind else {
            return None;
        };
        if name.as_ref() != "insert.register_lane" || !Self::is_span_value(&intrinsic.ty) {
            return None;
        }
        let TypeConstraint::ManagedValue { ty: span_key, .. } = &intrinsic.ty else {
            return None;
        };
        if span_key.generic_arguments.is_empty() {
            return None;
        }
        let mut ptr: Option<SemanticExpression> = None;
        let mut len: Option<SemanticExpression> = None;
        let mut current = intrinsic.clone();
        let mut guard = 0;
        while guard < 8 {
            let SemanticExpressionKind::RuntimeIntrinsic {
                name: inner_name,
                arguments,
                ..
            } = &current.kind
            else {
                break;
            };
            if inner_name.as_ref() != "insert.register_lane" || arguments.len() != 3 {
                break;
            }
            guard += 1;
            let canonical = SemanticConstants::try_int64(&arguments[1]);
            let (lane, lane_val): (i64, SemanticExpression) =
                if matches!(canonical, Some(0 | 1)) {
                    (canonical.unwrap(), arguments[2].clone())
                } else if let Some(swapped) = SemanticConstants::try_int64(&arguments[2])
                    .filter(|value| matches!(value, 0 | 1))
                {
                    (swapped, arguments[1].clone())
                } else {
                    (-1, arguments[2].clone())
                };
            if lane == 0 && ptr.is_none() {
                ptr = Some(lane_val);
            } else if lane == 1 && len.is_none() {
                len = Some(lane_val);
            }
            current = arguments[0].clone();
        }
        let (Some(ptr), Some(len)) = (ptr, len) else {
            return None;
        };
        let mut elem_key = span_key.generic_arguments[0].clone();
        if elem_key.namespace.as_ref() == "System" && elem_key.name.as_ref() == "Object" {
            let ptr_type = self.type_of(&ptr);
            if let TypeConstraint::ManagedByRef {
                ty: Some(by_ref_elem),
                ..
            } = &ptr_type
            {
                if !(by_ref_elem.namespace.as_ref() == "System"
                    && by_ref_elem.name.as_ref() == "Object")
                    && !CSharpCoercion::is_unbound_type_parameter(by_ref_elem)
                {
                    elem_key = by_ref_elem.clone();
                }
            } else if let TypeConstraint::ManagedValue { ty: by_ref, .. } = &ptr_type {
                if matches!(
                    by_ref.namespace.as_ref(),
                    "System" | "System.Runtime.CompilerServices"
                ) && by_ref.name.as_ref() == "ByReference`1"
                    && by_ref.generic_arguments.len() == 1
                {
                    let br_elem = &by_ref.generic_arguments[0];
                    if !(br_elem.namespace.as_ref() == "System"
                        && br_elem.name.as_ref() == "Object")
                        && !CSharpCoercion::is_unbound_type_parameter(br_elem)
                    {
                        elem_key = br_elem.clone();
                    }
                }
            }
        }
        let elem_type_syntax = CSharpTypeRenderer::render_type_argument(
            &TypeConstraint::ManagedReference {
                ty: Some(elem_key),
                evidence: intrinsic.evidence.clone(),
            },
        );
        let mut ptr_arg = ts(&["("]);
        extend_stream(&mut ptr_arg, token_stream_from_text("void*"));
        ptr_arg.token(")");
        let inner_nint = cast_to_name("nint", paren(self.emit_residue_argument(&ptr)));
        extend_stream(&mut ptr_arg, paren(inner_nint));
        let as_ref_call = call_tokens(
            member_access_stream(
                token_stream_from_text("System.Runtime.CompilerServices.Unsafe"),
                generic_name_stream("AsRef", vec![elem_type_syntax.clone()]),
            ),
            vec![ptr_arg],
        );
        let len_arg = cast_to_name("int", paren(self.emit_residue_argument(&len)));
        let helper_name = if matches!(
            span_key.name.as_ref(),
            "ReadOnlySpan`1" | "ReadOnlySpan"
        ) {
            "CreateReadOnlySpan"
        } else {
            "CreateSpan"
        };
        Some(call_tokens(
            member_access_stream(
                token_stream_from_text("System.Runtime.InteropServices.MemoryMarshal"),
                generic_name_stream(helper_name, vec![elem_type_syntax]),
            ),
            vec![with_ref_kind(as_ref_call, "ref"), len_arg],
        ))
    }

    fn usage_generic_arity(usage: &str) -> i32 {
        let Some(tick) = usage.rfind('`') else {
            return 0;
        };
        let rest = &usage[tick + 1..];
        let digits = match rest.find('[') {
            Some(bracket) => &rest[..bracket],
            None => rest,
        };
        digits.parse::<i32>().unwrap_or(0)
    }

    pub(crate) fn is_managed_string(ty: &TypeConstraint) -> bool {
        matches!(
            ty,
            TypeConstraint::ManagedReference { ty: Some(named), .. }
                if named.namespace.as_ref() == "System" && named.name.as_ref() == "String"
        )
    }

    fn try_emit_null_coalesce(
        &self,
        condition: &SemanticExpression,
        when_true: &SemanticExpression,
        when_false: &SemanticExpression,
    ) -> Option<TokenStream> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
            ..
        } = &condition.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "==" | "!=") {
            return None;
        }
        let tested: &SemanticExpression = if Self::is_null_constant(right) {
            left
        } else if Self::is_null_constant(left) {
            right
        } else {
            return None;
        };
        if !matches!(
            self.type_of(tested),
            TypeConstraint::ManagedReference { .. }
        ) {
            return None;
        }
        let (same, fallback) = if operator.as_ref() == "==" {
            (when_false, when_true)
        } else {
            (when_true, when_false)
        };
        if !Self::same_reference(tested, same) {
            return None;
        }
        Some(binary_tokens("??", self.emit(tested), self.emit(fallback)))
    }

    fn is_null_constant(expression: &SemanticExpression) -> bool {
        matches!(
            &expression.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::Null,
                ..
            }
        ) || SemanticConstants::try_int64(expression).is_some_and(|zero| zero == 0)
    }

    fn same_reference(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Parameter { index: a, .. },
                SemanticExpressionKind::Parameter { index: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Field {
                    key: ka,
                    receiver: ra,
                    ..
                },
                SemanticExpressionKind::Field {
                    key: kb,
                    receiver: rb,
                    ..
                },
            ) => {
                FieldKey::same_definition(ka, kb)
                    && match (ra, rb) {
                        (None, None) => true,
                        (Some(a), Some(b)) => Self::same_reference(a, b),
                        _ => false,
                    }
            }
            _ => false,
        }
    }

    fn try_emit_select(&self, intrinsic: &SemanticExpression) -> Option<TokenStream> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &intrinsic.kind
        else {
            return None;
        };
        if name.as_ref() != "ssa.select" || arguments.len() != 3 {
            return None;
        }
        let condition = &arguments[0];
        let when_true = &arguments[1];
        let when_false = &arguments[2];
        // 条件是常量：只有一臂会被选，写那一臂。
        if let SemanticExpressionKind::Constant {
            value: ConstValue::Bool(decided),
            ..
        } = &condition.kind
        {
            let chosen = if *decided { when_true } else { when_false };
            if CSharpTypeRenderer::render_name(&self.type_of(chosen))
                == CSharpTypeRenderer::render_name(&self.type_of(intrinsic))
                || matches!(
                    intrinsic.ty,
                    TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
                )
            {
                return Some(self.emit(chosen));
            }
            return Some(self.emit(&make_unary(
                "cast",
                chosen.clone(),
                intrinsic.ty.clone(),
                &intrinsic.evidence,
            )));
        }
        if let Some(coalesced) = self.try_emit_null_coalesce(condition, when_true, when_false) {
            return Some(coalesced);
        }
        if let Some(guarded_switch) =
            self.try_emit_guarded_const_lookup_select(condition, when_true, when_false)
        {
            return Some(guarded_switch);
        }
        // `x == null ? null : x.a` 就是 `x?.a`。
        if let Some((tested, not_null)) =
            CSharpNullConditional::null_test(condition, &|e: &SemanticExpression| {
                self.type_of(e).clone()
            })
        {
            let (null_arm, access) = if not_null {
                (when_false, when_true)
            } else {
                (when_true, when_false)
            };
            let null_arm_is_null = matches!(
                &null_arm.kind,
                SemanticExpressionKind::Constant {
                    value: ConstValue::Null
                        | ConstValue::I32(0)
                        | ConstValue::I64(0)
                        | ConstValue::U64(0),
                    ..
                }
            );
            if null_arm_is_null {
                if let TypeConstraint::ManagedReference { ty: accessed, .. } = self.type_of(access)
                {
                    let unbound = accessed
                        .as_ref()
                        .is_some_and(CSharpCoercion::is_unbound_type_parameter);
                    if !unbound {
                        if let Some(conditional_access) =
                            CSharpNullConditional::bind(self.emit(&tested), self.emit(access))
                        {
                            return Some(conditional_access);
                        }
                    }
                }
            }
        }
        let mut test_source: &SemanticExpression = condition;
        let mut true_arm: &SemanticExpression = when_true;
        let mut false_arm: &SemanticExpression = when_false;
        let test: TokenStream = if let Some((conversion_operand, negated)) =
            Self::try_user_conversion_boolean_compare(condition)
        {
            if negated {
                true_arm = when_false;
                false_arm = when_true;
            }
            self.emit(&conversion_operand)
        } else {
            let inner_owned = Self::try_negated_select_condition(condition);
            if inner_owned.is_some() {
                // try_negated_select_condition returns Option<SemanticExpression>
                // owned here; borrow from the owned value for the rest of this
                // else-block.
                // SAFETY-of-lifetime: inner_owned outlives this block.
                let inner = inner_owned.as_ref();
                test_source = inner.unwrap();
                true_arm = when_false;
                false_arm = when_true;
            }
            if self.is_boolean_valued(test_source) {
                self.emit(test_source)
            } else {
                CSharpCoercion::apply(
                    self.emit(test_source),
                    &self.type_of(test_source),
                    &int_type(1, Signedness::Unsigned, &test_source.evidence),
                )
            }
        };
        if Self::is_boolean(&self.type_of(intrinsic))
            && is_literal_expr(when_true, 1)
            && is_literal_expr(when_false, 0)
        {
            return Some(if self.is_boolean_valued(condition) {
                self.emit(condition)
            } else {
                CSharpCoercion::apply(
                    self.emit(condition),
                    &self.type_of(condition),
                    &int_type(1, Signedness::Unsigned, &condition.evidence),
                )
            });
        }
        if let Some(converted) =
            self.try_emit_float_to_int_sentinel(condition, when_true, when_false)
        {
            return Some(converted);
        }
        if !self.selects_whole_value(true_arm, false_arm, intrinsic) {
            if let Some(float_type) = self.prefer_float(true_arm, false_arm, intrinsic) {
                return Some(conditional_stream(
                    parenthesize_if_needed(&test),
                    parenthesized_arm(&self.coerced(true_arm, &float_type)),
                    parenthesized_arm(&self.coerced(false_arm, &float_type)),
                ));
            }
        }
        let mut select_type = self.type_of(intrinsic);
        if matches!(
            select_type,
            TypeConstraint::Integer { .. }
                | TypeConstraint::Unknown { .. }
                | TypeConstraint::Conflict { .. }
        ) {
            let true_type = self.type_of(true_arm);
            let false_type = self.type_of(false_arm);
            let true_ref_or_null = matches!(true_type, TypeConstraint::ManagedReference { .. })
                || matches!(
                    &true_arm.kind,
                    SemanticExpressionKind::Constant {
                        value: ConstValue::Null,
                        ..
                    }
                );
            let false_ref_or_null = matches!(false_type, TypeConstraint::ManagedReference { .. })
                || matches!(
                    &false_arm.kind,
                    SemanticExpressionKind::Constant {
                        value: ConstValue::Null,
                        ..
                    }
                );
            if true_ref_or_null
                && false_ref_or_null
                && (matches!(true_type, TypeConstraint::ManagedReference { .. })
                    || matches!(false_type, TypeConstraint::ManagedReference { .. }))
            {
                if let (
                    TypeConstraint::ManagedReference { ty: Some(tk), .. },
                    TypeConstraint::ManagedReference { ty: Some(fk), .. },
                ) = (&true_type, &false_type)
                {
                    if CSharpTypeRenderer::render_name(&true_type)
                        != CSharpTypeRenderer::render_name(&false_type)
                    {
                        if type_hierarchy(tk, fk) == Some(true) {
                            select_type = false_type.clone();
                        } else if type_hierarchy(fk, tk) == Some(true) {
                            select_type = true_type.clone();
                        } else if let Some(lub_key) = CSharpCoercion::common_supertype()
                            .and_then(|hook| hook(&[tk.clone(), fk.clone()]))
                            .filter(|lub| {
                                !Self::is_system_object_type(lub)
                                    && self.is_nameable_here(lub)
                                    && CSharpTypeRenderer::is_direct_type_name(lub)
                            })
                        {
                            select_type = TypeConstraint::ManagedReference {
                                ty: Some(lub_key),
                                evidence: intrinsic.evidence.clone(),
                            };
                        } else {
                            let cast_true =
                                cast_to_name("object", paren(self.emit(true_arm)));
                            return Some(conditional_stream(
                                parenthesize_if_needed(&test),
                                parenthesized_arm(&paren(cast_true)),
                                parenthesized_arm(&self.emit(false_arm)),
                            ));
                        }
                    } else {
                        select_type = true_type.clone();
                    }
                } else {
                    select_type = if matches!(true_type, TypeConstraint::ManagedReference { .. }) {
                        true_type.clone()
                    } else {
                        false_type.clone()
                    };
                }
            } else if matches!(
                select_type,
                TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
            ) && ((self.is_enum_like(&true_type)
                && matches!(false_type, TypeConstraint::Integer { width, .. } if width >= 8))
                || (self.is_enum_like(&false_type)
                    && matches!(true_type, TypeConstraint::Integer { width, .. } if width >= 8))
                || (self.enum_key(&true_type).is_some_and(|e1| {
                    self.enum_key(&false_type)
                        .is_some_and(|e2| !TypeKey::same_definition(&e1, &e2))
                })))
            {
                select_type = self.enum_underlying_arithmetic_type(
                    &true_type,
                    &false_type,
                    &select_type,
                    &intrinsic.evidence,
                );
            }
        }
        Some(conditional_stream(
            parenthesize_if_needed(&test),
            parenthesized_arm(&self.coerced_arm(true_arm, false_arm, &select_type)),
            parenthesized_arm(&self.coerced_arm(false_arm, true_arm, &select_type)),
        ))
    }

    fn coerced_arm(
        &self,
        arm: &SemanticExpression,
        other: &SemanticExpression,
        ty: &TypeConstraint,
    ) -> TokenStream {
        if matches!(arm.kind, SemanticExpressionKind::Constant { .. })
            && !matches!(other.kind, SemanticExpressionKind::Constant { .. })
        {
            let other_type = self.type_of(other);
            if CSharpTypeRenderer::is_pointer(&other_type)
                && (matches!(
                    &arm.kind,
                    SemanticExpressionKind::Constant {
                        value: ConstValue::Null,
                        ..
                    }
                ) || SemanticConstants::try_int64(arm).is_some_and(|zero| zero == 0))
            {
                return CSharpCoercion::apply(self.emit(arm), &arm.ty, &other_type);
            }
            let other_name = CSharpTypeRenderer::render_name(&other_type);
            if (other_name == "long"
                || (other_name == "ulong"
                    && SemanticConstants::try_int64(arm).is_some_and(|bits| bits >= 0)))
                && CSharpLiteralTyping::in_long_context(arm).is_some()
            {
                let plain = CSharpLiteralTyping::in_long_context(arm).unwrap();
                return self.emit(&plain);
            }
        }
        self.coerced(arm, ty)
    }

    fn emit_select_arm(
        &self,
        arm: &SemanticExpression,
        other: &SemanticExpression,
        selected_type: Option<&TypeConstraint>,
    ) -> TokenStream {
        if !matches!(arm.kind, SemanticExpressionKind::Constant { .. })
            && self.is_boolean_valued(arm)
        {
            let mut numeric_target: Option<TypeConstraint> = None;
            if let SemanticExpressionKind::Constant {
                value: other_value, ..
            } = &other.kind
            {
                if let Some(other_bits) = enum_bits_of(other_value) {
                    if other_bits != 0 && other_bits != 1 {
                        numeric_target = Some(match selected_type {
                            Some(t)
                                if matches!(t, TypeConstraint::Integer { width, .. } if *width >= 8)
                                    || matches!(
                                        t,
                                        TypeConstraint::Enum { .. } | TypeConstraint::Float { .. }
                                    ) =>
                            {
                                t.clone()
                            }
                            _ => int_type(32, Signedness::Signed, &arm.evidence),
                        });
                    }
                }
            } else if !self.is_boolean_valued(other) {
                let other_type = self.type_of(other);
                let integer_like = |t: &TypeConstraint| {
                    matches!(t, TypeConstraint::Integer { width, .. } if *width >= 8)
                        || matches!(
                            t,
                            TypeConstraint::Enum { .. } | TypeConstraint::Float { .. }
                        )
                };
                if integer_like(&other_type) {
                    numeric_target = Some(other_type);
                } else if selected_type.is_some_and(integer_like) {
                    numeric_target = selected_type.cloned();
                }
            }
            if let Some(numeric_target) = numeric_target {
                return CSharpCoercion::apply(
                    self.emit(arm),
                    &int_type(1, Signedness::Unsigned, &arm.evidence),
                    &numeric_target,
                );
            }
        }
        if !matches!(arm.kind, SemanticExpressionKind::Constant { .. })
            || matches!(other.kind, SemanticExpressionKind::Constant { .. })
        {
            return self.emit(arm);
        }
        let SemanticExpressionKind::Constant {
            value: arm_value, ..
        } = &arm.kind
        else {
            return self.emit(arm);
        };
        if let Some(arm_bits) = enum_bits_of(arm_value) {
            if arm_bits != 0 && arm_bits != 1 && self.is_boolean_valued(other) {
                return self.emit(arm);
            }
        }
        let target = self.type_of(other);
        if let Some(retyped) = CSharpLiteralTyping::retpe(arm, &target, self.enums_ref()) {
            return self.emit(&retyped);
        }
        let null_or_zero = matches!(arm_value, ConstValue::Null)
            || SemanticConstants::try_int64(arm).is_some_and(|bits| bits == 0);
        if (matches!(target, TypeConstraint::ManagedReference { .. })
            || CSharpTypeRenderer::is_pointer(&target)
            || type_key_of(&target)
                .as_ref()
                .is_some_and(CSharpCoercion::is_unbound_type_parameter))
            && null_or_zero
        {
            CSharpCoercion::apply(self.emit(arm), &arm.ty, &target)
        } else {
            CSharpLiteralSuffix::plain_for(
                self.emit(arm),
                &CSharpTypeRenderer::render_name(&target),
            )
        }
    }

    fn unrelated_integer_arms(
        &self,
        when_true: &SemanticExpression,
        when_false: &SemanticExpression,
        select: &SemanticExpression,
    ) -> Option<TypeConstraint> {
        fn is_integer_name(name: &str) -> bool {
            matches!(
                name,
                "byte" | "sbyte" | "short" | "ushort" | "int" | "uint" | "long" | "ulong" | "char"
            )
        }
        let true_type = self.type_of(when_true);
        let false_type = self.type_of(when_false);
        if (self.is_enum_like(&true_type)
            && matches!(false_type, TypeConstraint::Integer { width, .. } if width >= 8)
            && !matches!(when_false.kind, SemanticExpressionKind::Constant { .. }))
            || (self.is_enum_like(&false_type)
                && matches!(true_type, TypeConstraint::Integer { width, .. } if width >= 8)
                && !matches!(when_true.kind, SemanticExpressionKind::Constant { .. }))
            || (self.enum_key(&true_type).is_some_and(|e1| {
                self.enum_key(&false_type)
                    .is_some_and(|e2| !TypeKey::same_definition(&e1, &e2))
            }))
        {
            return match self.type_of(select) {
                TypeConstraint::Integer { width, .. } if width >= 8 => Some(self.type_of(select)),
                _ => Some(self.enum_underlying_arithmetic_type(
                    &true_type,
                    &false_type,
                    &self.type_of(select),
                    &select.evidence,
                )),
            };
        }
        if matches!(when_true.kind, SemanticExpressionKind::Constant { .. })
            || matches!(when_false.kind, SemanticExpressionKind::Constant { .. })
        {
            return None;
        }
        let (
            TypeConstraint::Integer {
                width: left_width,
                signedness: left_signedness,
                ..
            },
            TypeConstraint::Integer {
                width: right_width,
                signedness: right_signedness,
                ..
            },
        ) = (&true_type, &false_type)
        else {
            return None;
        };
        if *left_width < 8 || *right_width < 8 {
            return None;
        }
        let left_name = CSharpTypeRenderer::render_name(&true_type);
        let right_name = CSharpTypeRenderer::render_name(&false_type);
        if !is_integer_name(&left_name)
            || !is_integer_name(&right_name)
            || CSharpCoercion::is_implicit_numeric(&left_name, &right_name)
            || CSharpCoercion::is_implicit_numeric(&right_name, &left_name)
        {
            return None;
        }
        if let TypeConstraint::Integer { width, .. } = self.type_of(select) {
            if width >= 8
                && is_integer_name(&CSharpTypeRenderer::render_name(&self.type_of(select)))
            {
                return Some(self.type_of(select));
            }
        }
        if left_width != right_width {
            return Some(if *left_width > *right_width {
                true_type
            } else {
                false_type
            });
        }
        if left_signedness != right_signedness && *left_width <= 32 {
            return Some(TypeConstraint::Integer {
                width: if *left_width < 32 { 32 } else { 64 },
                signedness: Signedness::Signed,
                evidence: select.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            });
        }
        Some(if *left_signedness == Signedness::Signed {
            true_type
        } else {
            false_type
        })
    }

    fn selects_whole_value(
        &self,
        when_true: &SemanticExpression,
        when_false: &SemanticExpression,
        intrinsic: &SemanticExpression,
    ) -> bool {
        matches!(
            self.type_of(intrinsic),
            TypeConstraint::ManagedValue { .. } | TypeConstraint::ManagedReference { .. }
        ) && [when_true, when_false].iter().any(|arm| {
            !matches!(arm.kind, SemanticExpressionKind::Constant { .. })
                && CSharpTypeRenderer::render_name(&self.type_of(arm))
                    == CSharpTypeRenderer::render_name(&self.type_of(intrinsic))
        })
    }

    fn prefer_float(
        &self,
        when_true: &SemanticExpression,
        when_false: &SemanticExpression,
        intrinsic: &SemanticExpression,
    ) -> Option<TypeConstraint> {
        let mut max_width: Option<i32> = None;
        for arm in [when_true, when_false] {
            if !matches!(arm.kind, SemanticExpressionKind::Constant { .. }) {
                if let TypeConstraint::Float { width, .. } = self.type_of(arm) {
                    max_width = Some(max_width.map_or(width, |m: i32| m.max(width)));
                }
            }
        }
        if let Some(width) = max_width {
            return Some(TypeConstraint::Float {
                width,
                evidence: intrinsic.evidence.clone(),
            });
        }
        if Self::is_float_type(&self.type_of(intrinsic)) {
            return Some(self.type_of(intrinsic));
        }
        let float_const = |arm: &SemanticExpression| {
            matches!(
                &arm.kind,
                SemanticExpressionKind::Constant {
                    value: ConstValue::F32(_) | ConstValue::F64(_),
                    ..
                }
            )
        };
        let true_float = Self::is_float_type(&self.type_of(when_true)) || float_const(when_true);
        let false_float = Self::is_float_type(&self.type_of(when_false)) || float_const(when_false);
        if !true_float && !false_float {
            return None;
        }
        let width = if matches!(
            self.type_of(when_true),
            TypeConstraint::Float { width: 64, .. }
        ) || matches!(
            self.type_of(when_false),
            TypeConstraint::Float { width: 64, .. }
        ) || matches!(
            when_true.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::F64(_),
                ..
            }
        ) || matches!(
            when_false.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::F64(_),
                ..
            }
        ) {
            64
        } else {
            32
        };
        Some(TypeConstraint::Float {
            width,
            evidence: intrinsic.evidence.clone(),
        })
    }

    fn is_float_type(ty: &TypeConstraint) -> bool {
        matches!(ty, TypeConstraint::Float { .. })
    }

    fn try_delegate_method_group(&self, expression: &SemanticExpression) -> Option<TokenStream> {
        match &expression.kind {
            SemanticExpressionKind::NewObject { .. } => {
                self.try_emit_delegate_method_group_created(expression)
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                self.try_delegate_method_group(operand)
            }
            _ => None,
        }
    }

    fn emit_call_unknown_argument(
        &self,
        parameter_types: &[TypeConstraint],
        argument: &SemanticExpression,
        index: usize,
    ) -> TokenStream {
        if let Some(method_group) = self.try_delegate_method_group(argument) {
            return self.wrap_method_group_as_object(argument, method_group);
        }
        self.as_declared_params(parameter_types, argument, index)
    }

    fn emit_method_group_for_target(
        &self,
        argument: &SemanticExpression,
        method_group: TokenStream,
        declared: &TypeConstraint,
    ) -> TokenStream {
        if let TypeConstraint::ManagedReference {
            ty: Some(target_type),
            ..
        } = declared
        {
            if target_type.namespace.as_ref() == "System"
                && matches!(
                    target_type.name.as_ref(),
                    "Delegate" | "MulticastDelegate" | "Object"
                )
            {
                return self.wrap_method_group_as_object(argument, method_group);
            }
            return method_group;
        }
        self.wrap_method_group_as_object(argument, method_group)
    }

    fn unwrap_delegate_new_object(expression: &SemanticExpression) -> Option<&SemanticExpression> {
        let mut current = expression;
        while let SemanticExpressionKind::Unary { operand, .. } = &current.kind {
            current = operand;
        }
        matches!(current.kind, SemanticExpressionKind::NewObject { .. }).then_some(current)
    }

    fn wrap_method_group_as_object(
        &self,
        argument: &SemanticExpression,
        method_group: TokenStream,
    ) -> TokenStream {
        if let Some(new_object) = Self::unwrap_delegate_new_object(argument) {
            if let SemanticExpressionKind::NewObject { object_type, .. } = &new_object.kind {
                let is_abstract_delegate = object_type.namespace.as_ref() == "System"
                    && matches!(
                        object_type.name.as_ref(),
                        "Delegate" | "MulticastDelegate" | "Object"
                    );
                if !is_abstract_delegate
                    && (object_type.arity() == 0 || object_type.is_constructed())
                    && self.is_nameable_here(object_type)
                {
                    return cast_stream(
                        token_stream_from_text(&CSharpTypeRenderer::render_name_key(object_type)),
                        paren(method_group),
                    );
                }
            }
        }
        if let Some(dot) = top_level_index(&method_group, &["."]) {
            let owner_tokens = slice_stream(&method_group, 0, dot);
            let owner_text = concat_text(&owner_tokens);
            let member_text = method_group
                .tokens
                .get(dot + 1)
                .map(|token| token.text.clone())
                .unwrap_or_default();
            if !member_text.is_empty() {
                let get_method = Self::build_reflection_member_lookup(
                    token_stream_from_text(&owner_text),
                    "GetMethod",
                    &member_text,
                    None,
                );
                let method_handle = member_access(get_method, "MethodHandle");
                return call_tokens(member_access(method_handle, "GetFunctionPointer"), Vec::new());
            }
        }
        let mut out = ts(&["default", "("]);
        extend_stream(&mut out, token_stream_from_text("global::System.IntPtr"));
        out.token(")");
        out
    }

    fn build_reflection_member_lookup(
        owner_type_syntax: TokenStream,
        lookup_method_name: &str,
        raw_member_name: &str,
        provenance_comment: Option<&str>,
    ) -> TokenStream {
        let mut name_arg = string_literal_stream(raw_member_name);
        if let Some(comment) = provenance_comment {
            if !comment.is_empty() && !comment.contains("*/") {
                if let Some(last) = name_arg.tokens.last_mut() {
                    last.trailing
                        .push(khymics_cst::Trivia::comment(format!("/* {comment} */")));
                }
            }
        }
        let mut typeof_expr = ts(&["typeof", "("]);
        extend_stream(&mut typeof_expr, owner_type_syntax);
        typeof_expr.token(")");
        let lookup = member_access(typeof_expr, lookup_method_name);
        let flags = cast_to_name("global::System.Reflection.BindingFlags", ts(&["60"]));
        call_tokens(lookup, vec![name_arg, flags])
    }

    pub(crate) fn whole_of_sole_field(
        &self,
        value: &SemanticExpression,
        target: &TypeConstraint,
    ) -> SemanticExpression {
        self.sole_field_receiver(value, target)
            .unwrap_or_else(|| value.clone())
    }

    fn sole_field_receiver(
        &self,
        value: &SemanticExpression,
        target: &TypeConstraint,
    ) -> Option<SemanticExpression> {
        let SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            is_static: false,
        } = &value.kind
        else {
            return None;
        };
        let TypeConstraint::ManagedValue { ty: wanted, .. } = target else {
            return None;
        };
        let held: Option<TypeKey> = match self.type_of(receiver) {
            TypeConstraint::ManagedValue { ty: direct, .. } => Some(direct),
            TypeConstraint::ManagedByRef {
                ty: Some(referenced),
                ..
            } => Some(referenced),
            _ => None,
        };
        let held = held?;
        if !TypeKey::same_definition(wanted, &held) {
            return None;
        }
        // C# `CSharpCoercion.SoleField?.Invoke(wanted)`: the public hook
        // face `sole_field_key` — with no hook installed it never answers,
        // exactly like C# (the field type half of the pair is unused here).
        let (sole_name, _) = CSharpCoercion::sole_field_key(wanted)?;
        if sole_name == key.name.as_ref() {
            Some((**receiver).clone())
        } else {
            None
        }
    }

    fn coerced(&self, value: &SemanticExpression, target: &TypeConstraint) -> TokenStream {
        if let Some(whole) = self.sole_field_receiver(value, target) {
            return self.emit(&whole);
        }
        if let Some(method_group) = self.try_delegate_method_group(value) {
            return method_group;
        }
        if matches!(value.kind, SemanticExpressionKind::Constant { .. }) {
            if let Some(retyped) = CSharpLiteralTyping::retpe(value, target, self.enums_ref()) {
                return self.emit(&retyped);
            }
        }
        self.try_narrowed_binary(value, target).unwrap_or_else(|| {
            CSharpCoercion::apply(self.emit(value), &self.type_of(value), target)
        })
    }

    fn try_negated_select_condition(condition: &SemanticExpression) -> Option<SemanticExpression> {
        if let SemanticExpressionKind::Unary { operator, operand } = &condition.kind {
            if operator.as_ref() == "!" {
                return Some((**operand).clone());
            }
        }
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
            ..
        } = &condition.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "==" | "!=") {
            return None;
        }
        let literal_on_right = is_literal_expr(right, 0) || is_literal_expr(right, 1);
        let literal_on_left = is_literal_expr(left, 0) || is_literal_expr(left, 1);
        if !literal_on_right && !literal_on_left {
            return None;
        }
        let (literal, value) = if literal_on_right {
            (right.as_ref(), left.as_ref())
        } else {
            (left.as_ref(), right.as_ref())
        };
        let compared_zero = is_literal_expr(literal, 0);
        let inverted = if operator.as_ref() == "==" {
            compared_zero
        } else {
            !compared_zero
        };
        if !inverted {
            return None;
        }
        if matches!(value.ty, TypeConstraint::Float { .. })
            || matches!(&value.ty, TypeConstraint::Integer { width, .. } if *width > 1)
            || (!compared_zero && !Self::is_boolean(&value.ty))
        {
            return None;
        }
        if Self::is_user_conversion(value).is_some() {
            return None;
        }
        if !Self::is_boolean(&value.ty) && !Self::is_numeric(&value.ty) {
            return None;
        }
        Some(value.clone())
    }

    fn try_user_conversion_boolean_compare(
        condition: &SemanticExpression,
    ) -> Option<(SemanticExpression, bool)> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
            ..
        } = &condition.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "==" | "!=") {
            return None;
        }
        let (operand, literal) = if let Some(operand) = Self::is_user_conversion(left) {
            if !Self::is_boolean_zero_or_one(right) {
                return None;
            }
            (operand, right.as_ref())
        } else if let Some(operand) = Self::is_user_conversion(right) {
            if !Self::is_boolean_zero_or_one(left) {
                return None;
            }
            (operand, left.as_ref())
        } else {
            return None;
        };
        let compared_zero = is_literal_expr(literal, 0);
        let negated = if operator.as_ref() == "==" {
            compared_zero
        } else {
            !compared_zero
        };
        Some((operand, negated))
    }

    pub fn try_peel_boolean_conversion(
        operand: &SemanticExpression,
        binary: &SemanticExpression,
    ) -> Option<SemanticExpression> {
        let SemanticExpressionKind::Binary { left, right, .. } = &binary.kind else {
            return None;
        };
        let inner = Self::is_user_conversion(operand)?;
        if Self::is_boolean_zero_or_one(left) || Self::is_boolean_zero_or_one(right) {
            Some(inner)
        } else {
            None
        }
    }

    fn is_user_conversion(expression: &SemanticExpression) -> Option<SemanticExpression> {
        match &expression.kind {
            SemanticExpressionKind::Call {
                method,
                display_name,
                receiver: None,
                arguments,
                ..
            } if arguments.len() == 1 => {
                let name: &str = method
                    .as_ref()
                    .map(|m| m.name.as_ref())
                    .unwrap_or_else(|| display_name.as_ref());
                if Self::is_user_conversion_name(name) {
                    Some(arguments[0].clone())
                } else {
                    None
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if arguments.len() == 1 && Self::is_user_conversion_name(name.as_ref()) => {
                Some(arguments[0].clone())
            }
            _ => None,
        }
    }

    fn is_user_conversion_name(name: &str) -> bool {
        let mut simple = name;
        if let Some(separator) = simple.rfind("::") {
            simple = &simple[separator + 2..];
        }
        if let Some(dot) = simple.rfind('.') {
            simple = &simple[dot + 1..];
        }
        matches!(
            simple,
            "op_Implicit" | "op_Explicit" | "op_CheckedExplicit" | "op_UncheckedExplicit"
        )
    }

    fn is_boolean_zero_or_one(expression: &SemanticExpression) -> bool {
        matches!(expression.kind, SemanticExpressionKind::Constant { .. })
            && Self::is_boolean(&expression.ty)
            && (is_literal_expr(expression, 0) || is_literal_expr(expression, 1))
    }

    pub(crate) fn is_string_char_access(expression: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Call {
            method, arguments, ..
        } = &expression.kind
        else {
            return false;
        };
        let Some(method) = method else {
            return false;
        };
        arguments.len() == 1
            && matches!(method.name.as_ref(), "get_Chars" | "get_Item")
            && method.declaring_type.name.as_ref() == "String"
            && (method.declaring_type.namespace.is_empty()
                || method.declaring_type.namespace.as_ref() == "System")
    }

    pub fn is_abi_placeholder(expression: &SemanticExpression) -> bool {
        SemanticAbi::is_placeholder(expression)
    }

    pub(crate) fn trace_dropped_placeholder_assign(
        &self,
        local: &SemanticExpression,
        value: &SemanticExpression,
    ) {
        if !trace_invoke_enabled() || self.is_probe {
            return;
        }
        let SemanticExpressionKind::Unknown { reason, address } = &value.kind else {
            return;
        };
        if !self.names.is_defined(local) {
            return;
        }
        let (preferred, id) = match &local.kind {
            SemanticExpressionKind::Local {
                id, preferred_name, ..
            } => (preferred_name.as_deref().unwrap_or(""), *id),
            _ => ("", 0),
        };
        let declaring = self
            .declaring_type
            .as_ref()
            .map(|ty| ty.full_name())
            .unwrap_or_default();
        let owner = self.owner_method.as_deref().unwrap_or("");
        eprintln!(
            "[placeholder-assign]\t{declaring}::{owner}\t{reason}\t0x{:X}\t{preferred}#{id}",
            TailUnmerging::original_address(address.unwrap_or(0))
        );
    }

    fn emit_unknown(&self, unknown: &SemanticExpression) -> TokenStream {
        let SemanticExpressionKind::Unknown { reason, address } = &unknown.kind else {
            return self.emit(unknown);
        };
        if trace_invoke_enabled() && !self.is_probe && Self::is_abi_placeholder(unknown) {
            let declaring = self
                .declaring_type
                .as_ref()
                .map(|ty| ty.full_name())
                .unwrap_or_default();
            let owner = self.owner_method.as_deref().unwrap_or("");
            eprintln!(
                "[placeholder]\t{declaring}::{owner}\t{reason}\t0x{:X}\t{}",
                TailUnmerging::original_address(address.unwrap_or(0)),
                SemanticConversions::target_text(Some(&unknown.ty))
            );
        }
        if reason.as_ref() == "调用点没有给接收者赋值（被调方不读 this）"
            && matches!(
                &unknown.ty,
                TypeConstraint::ManagedReference { .. } | TypeConstraint::ManagedValue { .. }
            )
        {
            let target_syntax = CSharpTypeRenderer::render_storage(&unknown.ty);
            let target_text = concat_text(&target_syntax);
            if target_text != "object" && target_text != "void" {
                if matches!(&unknown.ty, TypeConstraint::ManagedValue { .. }) {
                    let mut out = ts(&["default"]);
                    out.token("(");
                    extend_stream(&mut out, target_syntax);
                    out.token(")");
                    return out;
                }
                return paren(cast_to(&unknown.ty, ts(&["null"])));
            }
        }
        let mut args: Vec<TokenStream> = vec![string_literal_stream(reason.as_ref())];
        if let Some(address) = address {
            args.push(ts(&[&format!(
                "0x{:X}UL",
                TailUnmerging::original_address(*address)
            )]));
        }
        Self::emit_generic_intrinsic(&unknown.ty, "Unknown", args)
    }

    fn is_unbound_type_parameter(ty: &TypeConstraint) -> bool {
        matches!(
            ty,
            TypeConstraint::ManagedReference { ty: Some(key), .. }
                if CSharpCoercion::is_unbound_type_parameter(key)
        )
    }

    pub(crate) fn trace_invoke(
        &self,
        name: &str,
        arguments: &[SemanticExpression],
        evidence: &EvidenceSet,
    ) {
        if !trace_invoke_enabled() || self.is_probe {
            return;
        }
        let address = evidence
            .items()
            .iter()
            .filter(|item| {
                item.source_kind == EvidenceSourceKind::Instruction && item.address_start.is_some()
            })
            .filter_map(|item| item.address_start)
            .min()
            .unwrap_or(0);
        let origin = if OriginTrace::enabled() {
            format!(
                "\t{}",
                OriginTrace::describe_at(address, name.starts_with("store"))
                    .unwrap_or_else(|| "no-site\t\t".to_string())
            )
        } else {
            String::new()
        };
        let declaring = self
            .declaring_type
            .as_ref()
            .map(|ty| ty.full_name())
            .unwrap_or_default();
        let owner = self.owner_method.as_deref().unwrap_or("");
        let rendered_args: Vec<String> = arguments.iter().map(SemanticDump::expression).collect();
        eprintln!(
            "[invoke]\t{declaring}::{owner}\t{name}\t0x{:X}\t{}{}",
            TailUnmerging::original_address(address),
            rendered_args.join(" | "),
            origin
        );
    }

    pub fn emit_generic_intrinsic(
        ty: &TypeConstraint,
        method: &str,
        arguments: Vec<TokenStream>,
    ) -> TokenStream {
        let type_argument: TokenStream = if CSharpTypeRenderer::render_name(ty) == "void"
            || Self::is_unbound_type_parameter(ty)
        {
            ts(&["object"])
        } else {
            CSharpTypeRenderer::render_type_argument(ty)
        };
        let generic = generic_name_stream(
            &CSharpNames::identifier(Some(method), "unknown"),
            vec![type_argument],
        );
        let target = member_access_stream(ts(&["Il2CppIntrinsics"]), generic);
        call_tokens(target, arguments)
    }

    // -------------------------------------------------------------------
    // `IMethodSignatureLookup` forwards (real trait in
    // `method_signature_lookup.rs`, reached through `parameter_defaults`,
    // whose `IParameterDefaultLookup` supertrait shape is the combined
    // face). With no lookup installed every forward returns the C#
    // interface default (false/None) — the old stub behaviour.
    // -------------------------------------------------------------------
    fn sig_has_overload_at(&self, method: &MethodKey, index: usize) -> bool {
        self.parameter_defaults
            .as_ref()
            .is_some_and(|lookup| lookup.has_overload_at(method, index as i32))
    }

    fn sig_is_uniform_parameter(
        &self,
        method: &MethodKey,
        index: usize,
        parameter: &TypeConstraint,
    ) -> bool {
        self.parameter_defaults
            .as_ref()
            .is_some_and(|lookup| lookup.is_uniform_parameter(method, index as i32, parameter))
    }

    // NOTE(port): retained only because it is the arity-only sibling of
    // `has_overload_with_arity_for`; `visible_arguments` now calls the
    // `_for` face directly with the effective argument types (C#
    // `prefixTypes`), so this has no call sites.
    #[allow(dead_code)]
    fn sig_has_overload_with_arity(&self, method: &MethodKey, arity: usize) -> bool {
        self.parameter_defaults
            .as_ref()
            .is_some_and(|lookup| lookup.has_overload_with_arity(method, arity as i32))
    }

    fn sig_int_literal_keeps_binding(
        &self,
        candidates: &MethodKey,
        index: usize,
        count: usize,
        parameter: &TypeConstraint,
        written: i64,
    ) -> bool {
        self.parameter_defaults.as_ref().is_some_and(|lookup| {
            lookup.int_literal_keeps_binding(
                candidates,
                index as i32,
                count as i32,
                parameter,
                written,
            )
        })
    }

    fn sig_has_implicit_conversion(
        &self,
        source: &TypeConstraint,
        target: &TypeConstraint,
    ) -> bool {
        self.parameter_defaults
            .as_ref()
            .is_some_and(|lookup| lookup.has_implicit_conversion(source, target))
    }

    fn sig_has_competing_overload_for_argument(
        &self,
        method: &MethodKey,
        index: usize,
        visible_count: usize,
        parameter: &TypeConstraint,
        probe: &TypeConstraint,
        all_argument_types: &[TypeConstraint],
        is_constant: bool,
    ) -> bool {
        self.parameter_defaults.as_ref().is_some_and(|lookup| {
            lookup.has_competing_overload_for_argument(
                method,
                index as i32,
                visible_count as i32,
                parameter,
                probe,
                all_argument_types,
                is_constant,
            )
        })
    }

    fn sig_declared_generic_arity(&self, method: &MethodKey, argument_count: usize) -> Option<i32> {
        self.parameter_defaults
            .as_ref()
            .and_then(|lookup| lookup.declared_generic_arity(method, argument_count as i32))
    }

    /// C# `TryGetInferenceSlots(method, parameterCount, argumentCount, out _)`:
    /// `None` ≙ `false` (slots untrusted), `Some(_)` ≙ `true`.
    fn sig_try_get_inference_slots(
        &self,
        method: &MethodKey,
        argument_count: usize,
        visible_count: usize,
    ) -> Option<Vec<InferenceSlot>> {
        self.parameter_defaults.as_ref().and_then(|lookup| {
            lookup.try_get_inference_slots(method, argument_count as i32, visible_count as i32)
        })
    }

    fn sig_can_infer_open_type_arguments(
        &self,
        method: &MethodKey,
        argument_count: usize,
        visible_count: usize,
    ) -> bool {
        self.parameter_defaults.as_ref().is_some_and(|lookup| {
            lookup.can_infer_open_type_arguments(
                method,
                argument_count as i32,
                visible_count as i32,
            )
        })
    }

    fn sig_hidden_below(&self, held: &TypeKey, method: &MethodKey, parameter_count: usize) -> bool {
        self.parameter_defaults
            .as_ref()
            .is_some_and(|lookup| lookup.hidden_below(held, method, parameter_count as i32))
    }

    fn sig_only_explicitly_implemented(
        &self,
        held: &TypeKey,
        method: &MethodKey,
        argument_count: usize,
    ) -> bool {
        self.parameter_defaults.as_ref().is_some_and(|lookup| {
            lookup.only_explicitly_implemented(held, method, argument_count as i32)
        })
    }

    fn sig_field_hidden_below(&self, held: &TypeKey, field: &FieldKey) -> bool {
        self.parameter_defaults
            .as_ref()
            .is_some_and(|lookup| lookup.field_hidden_below(held, field))
    }

    // C# `(_parameterDefaults as IInstanceFieldLookup)?.IsAssignableTo(from, to)`:
    // `ParameterDefaultLookup` does not implement `IInstanceFieldLookup` in C#
    // either, so the cast is always null there (`null != true` / `null == true`
    // ≙ `false`). Keep `false`; the `type_hierarchy` hook beside the two call
    // sites carries the real hierarchy answers.
    fn sig_is_assignable_to(&self, _from: &TypeKey, _to: &TypeKey) -> bool {
        false
    }
}

// -----------------------------------------------------------------------
// Free helpers (C# private statics / node-shape predicates over the
// emitted token stream; annotations have no carrier and are dropped).
// -----------------------------------------------------------------------

fn parenthesized_stream(stream: TokenStream) -> TokenStream {
    paren(stream)
}

fn join_streams(out: &mut TokenStream, parts: Vec<TokenStream>, separator: &str) {
    for (i, part) in parts.into_iter().enumerate() {
        if i > 0 {
            out.token(separator.to_string());
        }
        extend_stream(out, part);
    }
}

fn brace_initializer(items: Vec<TokenStream>) -> TokenStream {
    let mut out = ts(&["{"]);
    join_streams(&mut out, items, ",");
    out.token("}");
    out
}

fn generic_name_stream(name: &str, arguments: Vec<TokenStream>) -> TokenStream {
    let mut out = ts(&[name]);
    out.token("<");
    join_streams(&mut out, arguments, ",");
    out.token(">");
    out
}

fn qualified_generic_name_stream(
    qualifier: &str,
    name: &str,
    arguments: Vec<TokenStream>,
) -> TokenStream {
    let mut out = token_stream_from_text(qualifier);
    out.token(".");
    out.token(name);
    out.token("<");
    join_streams(&mut out, arguments, ",");
    out.token(">");
    out
}

fn cast_stream(type_stream: TokenStream, operand: TokenStream) -> TokenStream {
    let mut out = ts(&["("]);
    extend_stream(&mut out, type_stream);
    out.token(")");
    extend_stream(&mut out, operand);
    out
}

fn conditional_stream(
    condition: TokenStream,
    when_true: TokenStream,
    when_false: TokenStream,
) -> TokenStream {
    let mut out = condition;
    out.token("?");
    extend_stream(&mut out, when_true);
    out.token(":");
    extend_stream(&mut out, when_false);
    out
}

/// C# `Parenthesized` (CSharpExpressionEmitter.cs:4980): wrap anything that is
/// not an identifier / this / member access / invocation / element access /
/// object creation / literal / parenthesized / cast / default. Switch
/// expressions and array creations end with `}` and are wrapped.
fn parenthesized_arm(stream: &TokenStream) -> TokenStream {
    let toks = &stream.tokens;
    if toks.is_empty() {
        return stream.clone();
    }
    let last = toks.last().map(|t| t.text.as_str());
    if last == Some("}") {
        let is_object_creation = toks[0].text == "new"
            && toks.len() > 1
            && toks[1].text != "{"
            && toks[1].text != "["
            && !toks[1].text.contains('[')
            && !(toks.len() > 2 && toks[2].text == "[");
        if is_object_creation {
            return stream.clone();
        }
        return paren(stream.clone());
    }
    if crate::csharp_statement_emitter::needs_no_paren(stream) {
        stream.clone()
    } else {
        paren(stream.clone())
    }
}

fn with_ref_kind(stream: TokenStream, keyword: &str) -> TokenStream {
    let mut out = ts(&[keyword]);
    extend_stream(&mut out, stream);
    out
}

fn member_access_stream(receiver: TokenStream, name: TokenStream) -> TokenStream {
    let mut out = receiver;
    out.token(".");
    extend_stream(&mut out, name);
    out
}

fn element_access_stream(receiver: TokenStream, indices: Vec<TokenStream>) -> TokenStream {
    let mut out = receiver;
    out.token("[");
    join_streams(&mut out, indices, ",");
    out.token("]");
    out
}

fn matching_close(tokens: &[khymics_cst::Token], open_index: usize) -> Option<usize> {
    let mut depth = 0i32;
    for (i, token) in tokens.iter().enumerate().skip(open_index) {
        match token.text.as_str() {
            "(" => depth += 1,
            ")" => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}

pub(crate) fn is_parenthesized_stream(stream: &TokenStream) -> bool {
    let toks = &stream.tokens;
    toks.len() >= 2
        && toks[0].text == "("
        && matching_close(toks, 0).is_some_and(|close| close == toks.len() - 1)
}

fn strip_outer_parens(stream: TokenStream) -> TokenStream {
    TokenStream {
        tokens: stream.tokens[1..stream.tokens.len() - 1].to_vec(),
    }
}

pub(crate) fn is_cast_like_stream(stream: &TokenStream) -> bool {
    let toks = &stream.tokens;
    if toks.len() < 4 || toks[0].text != "(" {
        return false;
    }
    let Some(close) = matching_close(toks, 0) else {
        return false;
    };
    if close + 1 >= toks.len() {
        return false;
    }
    toks[1..close].iter().all(|t| {
        !matches!(
            t.text.as_str(),
            "+" | "-"
                | "/"
                | "%"
                | "&&"
                | "||"
                | "=="
                | "!="
                | "<="
                | ">="
                | "&"
                | "|"
                | "^"
                | "="
                | "+="
                | "-="
                | "*="
                | "/="
                | "=>"
                | "!"
                | "~"
                | "<<"
                | ">>"
        )
    })
}

fn strip_cast_prefix(stream: &TokenStream) -> Option<TokenStream> {
    if !is_cast_like_stream(stream) {
        return None;
    }
    let close = matching_close(&stream.tokens, 0)?;
    Some(TokenStream {
        tokens: stream.tokens[close + 1..].to_vec(),
    })
}

fn is_typeof_stream(stream: &TokenStream) -> bool {
    let toks = &stream.tokens;
    toks.len() >= 4
        && toks[0].text == "typeof"
        && toks[1].text == "("
        && toks[toks.len() - 1].text == ")"
}

fn strip_typeof(stream: &TokenStream) -> Option<TokenStream> {
    if !is_typeof_stream(stream) {
        return None;
    }
    Some(TokenStream {
        tokens: stream.tokens[2..stream.tokens.len() - 1].to_vec(),
    })
}

fn is_element_access_stream(stream: &TokenStream) -> bool {
    stream.tokens.last().is_some_and(|t| t.text == "]")
        && stream.tokens.iter().any(|t| t.text == "[")
}

fn is_object_creation_stream(stream: &TokenStream) -> bool {
    stream.tokens.len() >= 2 && stream.tokens[0].text == "new" && stream.tokens[1].text != "{"
}

fn strip_empty_argument_list(stream: TokenStream) -> TokenStream {
    let len = stream.tokens.len();
    if len >= 2 && stream.tokens[len - 2].text == "(" && stream.tokens[len - 1].text == ")" {
        TokenStream {
            tokens: stream.tokens[..len - 2].to_vec(),
        }
    } else {
        stream
    }
}

fn is_null_literal_stream(stream: &TokenStream) -> bool {
    stream.tokens.len() == 1 && stream.tokens[0].text == "null"
}

fn is_parenthesized_lambda_stream(stream: &TokenStream) -> bool {
    is_parenthesized_stream(stream) && top_level_token(stream, "=>")
}

pub(crate) fn top_level_token(stream: &TokenStream, wanted: &str) -> bool {
    let mut depth = 0i32;
    for token in stream.tokens.iter() {
        match token.text.as_str() {
            "(" | "[" | "{" => depth += 1,
            ")" | "]" | "}" => depth -= 1,
            text if depth == 0 => {
                if text == wanted {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

pub(crate) fn condition_needs_paren(stream: &TokenStream) -> bool {
    if is_parenthesized_stream(stream) {
        return false;
    }
    let is_binary = |text: &str| {
        matches!(
            text,
            "+" | "-"
                | "*"
                | "/"
                | "%"
                | "&&"
                | "||"
                | "=="
                | "!="
                | "<"
                | "<="
                | ">"
                | ">="
                | "&"
                | "|"
                | "^"
                | "<<"
                | ">>"
                | "??"
                | "is"
                | "as"
        ) || matches!(
            text,
            "=" | "+=" | "-=" | "*=" | "/=" | "%=" | "&=" | "|=" | "^=" | "<<=" | ">>="
        )
    };
    let tokens = &stream.tokens;
    let mut depth = 0i32;
    let mut prev_operand = false;
    let mut i = 0;
    while i < tokens.len() {
        let text = tokens[i].text.as_str();
        if text == "<" && depth == 0 && prev_operand {
            if let Some(close) = generic_argument_close(tokens, i) {
                i = close + 1;
                prev_operand = true;
                continue;
            }
        }
        match text {
            "(" | "[" | "{" => {
                depth += 1;
                prev_operand = false;
            }
            ")" | "]" | "}" => {
                depth -= 1;
                prev_operand = true;
            }
            _ => {
                if depth == 0 && prev_operand && (is_binary(text) || text == "?") {
                    return true;
                }
                prev_operand = !is_binary(text) && !matches!(text, "." | "?");
            }
        }
        i += 1;
    }
    false
}

/// <summary>C# `MemberReceiver` 的裸接收者名单（节点种类 → token 形状）。</summary>
fn receiver_is_bare(stream: &TokenStream) -> bool {
    let toks = &stream.tokens;
    if toks.is_empty() {
        return false;
    }
    if is_parenthesized_stream(stream) {
        return true;
    }
    if toks.len() == 1 {
        let text = toks[0].text.as_str();
        if text.starts_with('-') {
            return false;
        }
        return !matches!(text, "-" | "+" | "!" | "~" | "++" | "--" | "*" | "&");
    }
    if toks[0].text == "(" {
        if let Some(close) = matching_close(toks, 0) {
            if close + 1 < toks.len()
                && matches!(toks[close + 1].text.as_str(), "." | "?." | "[")
            {
                return true;
            }
        }
    }
    if is_cast_like_stream(stream) {
        return false;
    }
    if matches!(toks[0].text.as_str(), "!" | "-" | "~" | "++" | "--") {
        return false;
    }
    // 泛型方法调用 `GetComponentInChildren<T>()` 的 `<`/`>` 是类型实参，不是比较运算。
    if is_invocation_like(stream) {
        return true;
    }
    if condition_needs_paren(stream) || top_level_token(stream, "=>") {
        return false;
    }
    toks[0].text == "new"
        || toks
            .iter()
            .any(|t| matches!(t.text.as_str(), "." | "(" | "["))
}

fn single_statement_expression(block: &TokenStream) -> Option<TokenStream> {
    let toks = &block.tokens;
    if toks.len() < 3 || toks[0].text != "{" || toks[toks.len() - 1].text != "}" {
        return None;
    }
    let inner = &toks[1..toks.len() - 1];
    if inner.is_empty() || inner[inner.len() - 1].text != ";" {
        return None;
    }
    let mut depth = 0i32;
    for (i, token) in inner.iter().enumerate() {
        match token.text.as_str() {
            "(" | "[" => depth += 1,
            "{" if depth == 0 => return None,
            "{" => depth += 1,
            ")" | "]" | "}" => depth -= 1,
            ";" if depth == 0 && i != inner.len() - 1 => return None,
            _ => {}
        }
    }
    let mut statement: Vec<khymics_cst::Token> = inner[..inner.len() - 1].to_vec();
    if !statement.is_empty() && statement[0].text == "return" {
        statement.remove(0);
    }
    if statement.is_empty() {
        return None;
    }
    Some(TokenStream { tokens: statement })
}

fn lambda_contains_own_await(lambda: &SemanticExpression) -> bool {
    let SemanticExpressionKind::Lambda { body, .. } = &lambda.kind else {
        return false;
    };
    body.iter().any(|statement| {
        SemanticExpressionWalk::roots(statement)
            .iter()
            .any(|root| expression_contains_own_await(root))
    })
}

fn expression_contains_own_await(expression: &SemanticExpression) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Await { .. } => true,
        SemanticExpressionKind::Lambda { .. } => false,
        _ => SemanticExpressionWalk::children(expression)
            .iter()
            .any(|child| expression_contains_own_await(child)),
    }
}

fn insert_rank_text(element_name: &str, rank_text: &str) -> String {
    match element_name.find('[') {
        Some(pos) => format!(
            "{}{}{}",
            &element_name[..pos],
            rank_text,
            &element_name[pos..]
        ),
        None => format!("{}{}", element_name, rank_text),
    }
}

fn trace_invoke_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| khymics_passes::cached_env!("IL2CPP_TRACE_INVOKE") == Some("1"))
}

fn lane_float(raw: i64) -> Option<f32> {
    if raw < i32::MIN as i64 || raw > u32::MAX as i64 {
        return None;
    }
    let bits = raw as u32;
    let exponent = (bits >> 23) & 0xFF;
    let mantissa = bits & 0x7FFFFF;
    if (exponent == 0 && mantissa != 0) || (exponent == 0xFF && mantissa != 0) {
        None
    } else {
        Some(f32::from_bits(bits))
    }
}

fn enum_bits_of(value: &ConstValue) -> Option<i64> {
    match value {
        ConstValue::I8(v) => Some(*v as i64),
        ConstValue::I16(v) => Some(*v as i64),
        ConstValue::I32(v) => Some(*v as i64),
        ConstValue::I64(v) => Some(*v),
        ConstValue::U8(v) => Some(*v as i64),
        ConstValue::U16(v) => Some(*v as i64),
        ConstValue::U32(v) => Some(*v as i64),
        ConstValue::U64(v) => Some(*v as i64),
        ConstValue::Char(c) => Some(*c as i64),
        _ => None,
    }
}

/// <summary>`FactDbVirtualDispatchResolver.TryParseUsageName` 的本地镜像。</summary>
fn try_parse_usage_name(name: &str) -> Option<(String, String, String)> {
    // Delegates to the canonical frontend port (see khymics-frontend).
    khymics_frontend::metadata::fact_db_virtual_dispatch_resolver::try_parse_usage_name(name)
}

/// <summary>`FactDbVirtualDispatchResolver.TryParseTypeUsageName` 的本地镜像。</summary>
fn try_parse_type_usage_name(name: &str) -> Option<(String, String)> {
    // Delegates to the canonical frontend port (see khymics-frontend).
    khymics_frontend::metadata::fact_db_virtual_dispatch_resolver::try_parse_type_usage_name(name)
}

/// <summary>`FactDbVirtualDispatchResolver.TypeKeyFromFullName` 的本地镜像。</summary>
fn type_key_from_full_name(assembly: &str, full_name: &str) -> Option<TypeKey> {
    // Delegates to the canonical frontend port (see khymics-frontend).
    khymics_frontend::metadata::fact_db_virtual_dispatch_resolver::type_key_from_full_name(
        assembly, full_name,
    )
}
