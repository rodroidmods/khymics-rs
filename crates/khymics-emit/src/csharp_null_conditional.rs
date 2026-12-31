//! Port of `Khymics.Decompiler/Emit/CSharpNullConditional.cs` — adapted to
//! `khymics_cst::TokenStream` (the established `*Syntax -> TokenStream`
//! mapping; the sidecar re-parses the text).
//!
//! - `NullTest` is a pure `SemanticExpression` decision and ports 1:1
//!   (`TypeOf` becomes the `type_of` closure the stub contract asks for;
//!   C# `CSharpCoercion.IsValueType` is
//!   `CSharpCoercion::is_value_type`, whose `Option<bool>` shape matches
//!   the C# `bool?` hook exactly).
//! - `Bind` is a Roslyn tree rewrite; at token level the receiver and the
//!   access are already-emitted token streams and the binding is decided
//!   by token shape: a leading dotted chain (possibly parenthesised, or a
//!   qualified suffix chained onto it) that textually equals the receiver
//!   becomes `receiver?.<rest>`, and a direct invocation of the receiver
//!   becomes `receiver?.Invoke(...)`. The receiver itself is emitted
//!   exactly as given (the C# `NeedsParentheses` wraps the *shared* node;
//!   on a token stream the caller already emitted the shape it needs —
//!   see the emitter's casts/binary arms — so no extra parenthesisation
//!   is inserted here).
//! - The C# `null_test` returns `Arc<SemanticExpression>` children by
//!   reference identity (`tested` is the very node inside `condition`);
//!   the Rust shape returns the cloned `Arc`, which is the same node.

use khymics_core::ir::{ConstValue, SemanticExpression, SemanticExpressionKind, TypeConstraint};
use khymics_cst::TokenStream;
use khymics_passes::semantics::inlined_accessors::InlinedAccessorPurity;
use khymics_passes::semantics::known_pure_calls::KnownPureCalls;

use super::csharp_coercion::CSharpCoercion;
use super::csharp_type_renderer::concat_text;

pub struct CSharpNullConditional;

impl CSharpNullConditional {
    /// <summary><paramref name="condition"/> 是对纯读的裸判空：返回被判的值和判的方向（<c>!=</c> 为真）。</summary>
    ///
    /// C# `NullTest`: `Binary { Operator: "=="|"!=", Left: tested,
    /// Right: Constant zero }` where the zero arm is a null constant or an
    /// int64-zero, `typeOf(tested)` is a (non-value-type) managed
    /// reference, and `tested` is a stable read.
    pub fn null_test(
        cond: &SemanticExpression,
        type_of: &dyn Fn(&SemanticExpression) -> TypeConstraint,
    ) -> Option<(SemanticExpression, bool)> {
        let SemanticExpressionKind::Binary {
            operator,
            left: tested,
            right,
        } = &cond.kind
        else {
            return None;
        };
        if operator.as_ref() != "==" && operator.as_ref() != "!=" {
            return None;
        }
        let zero = match &right.kind {
            SemanticExpressionKind::Constant { value, .. } => value,
            _ => return None,
        };
        let is_zero = matches!(zero, ConstValue::Null) || try_int64(zero) == Some(0);
        if !is_zero {
            return None;
        }
        let TypeConstraint::ManagedReference { ty: ref_key, .. } = type_of(tested) else {
            return None;
        };
        // C#: `(refKey is null || CSharpCoercion.IsValueType?.Invoke(refKey.Value) != true)`
        let ok_ref = match &ref_key {
            None => true,
            Some(key) => CSharpCoercion::is_value_type(key) != Some(true),
        };
        if !ok_ref || !is_stable_read(tested) {
            return None;
        }
        Some(((**tested).clone(), operator.as_ref() == "!="))
    }

    /// <summary><paramref name="access"/> 是从 <paramref name="receiver"/> 起的成员访问链时，写成 <c>receiver?.…</c>；否则 null。</summary>
    pub fn bind(tested: TokenStream, call: TokenStream) -> Option<TokenStream> {
        // `receiver` / `access` in C# are `ExpressionSyntax`s; here they are
        // the emitted shapes, compared by full text (C# `ToString()`).
        let receiver_text = concat_text(&tested);
        let bound = if needs_parentheses(&tested) {
            let mut out = TokenStream::new();
            out.token("(");
            out.tokens.extend(tested.tokens.iter().cloned());
            out.token(")");
            out
        } else {
            tested
        };
        bind_access(&bound, &call, &receiver_text)
    }
}

/// C# `NeedsParentheses`：`x as T`、`a + b`、`(T)x`、`!x`、`a ? b : c` 这类接收者
/// 直接接 `?.` 会改变结合（`x as T?.M()` 编不过），要套一层括号。
fn needs_parentheses(stream: &TokenStream) -> bool {
    use super::csharp_expression_emitter::{
        condition_needs_paren, is_cast_like_stream, is_parenthesized_stream, top_level_token,
    };
    let toks = &stream.tokens;
    if toks.is_empty() || is_parenthesized_stream(stream) {
        return false;
    }
    if is_cast_like_stream(stream) {
        return true;
    }
    if matches!(
        toks[0].text.as_str(),
        "!" | "-" | "+" | "~" | "++" | "--" | "await"
    ) {
        return true;
    }
    condition_needs_paren(stream)
        || top_level_token(stream, "=>")
        || top_level_token(stream, "switch")
}

fn try_int64(value: &ConstValue) -> Option<i64> {
    // C# `SemanticConstants.TryInt64`: integer constant arms only.
    match value {
        ConstValue::I8(v) => Some(*v as i64),
        ConstValue::I16(v) => Some(*v as i64),
        ConstValue::I32(v) => Some(*v as i64),
        ConstValue::I64(v) => Some(*v),
        ConstValue::U8(v) => Some(*v as i64),
        ConstValue::U16(v) => Some(*v as i64),
        ConstValue::U32(v) => Some(*v as i64),
        ConstValue::U64(v) => Some(*v as i64),
        _ => None,
    }
}

fn is_stable_read(expression: &SemanticExpression) -> bool {
    // C# `IsStableRead`, verbatim arms.
    match &expression.kind {
        SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. } => true,
        SemanticExpressionKind::Field {
            is_static: true, ..
        } => true,
        SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } => is_stable_read(receiver),
        SemanticExpressionKind::Call {
            receiver: Some(receiver),
            ..
        } if KnownPureCalls::is_pure(expression)
            || InlinedAccessorPurity::is_pure_load(expression) =>
        {
            is_stable_read(receiver)
        }
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// `Bind` token analogue
// ---------------------------------------------------------------------------

/// Decides whether `access` starts with `receiver`: a member-access chain
/// whose head textually equals the receiver, or a direct invocation of the
/// receiver (a delegate call, rebound as `?.Invoke(...)`). Returns
/// `receiver?.<rest>` with the receiver's trivia preserved.
fn bind_access(
    receiver: &TokenStream,
    access: &TokenStream,
    receiver_text: &str,
) -> Option<TokenStream> {
    let cells = &access.tokens;

    // Delegate direct call: `<receiver>(args)` (a parenthesised receiver
    // matches too, C# `MatchesReceiver`).
    if let Some(paren) = invocation_paren(cells) {
        let callee: String = cells[..paren].iter().map(|t| t.text.as_str()).collect();
        if matches_receiver(&callee, receiver_text) {
            let args: Vec<khymics_cst::Token> = cells[paren..].to_vec();
            let mut out = TokenStream::new();
            out.tokens.extend(receiver.tokens.iter().cloned());
            out.token("?.");
            out.token("Invoke");
            out.tokens.extend(args);
            return Some(out);
        }
    }

    // Member chain: C# `Rebound` recurses through member accesses,
    // invocations and element accesses until it reaches the receiver, and
    // rewrites exactly that node into a binding expression
    // (`x?.M()`, `x?.a.b`, `x?[i]`).
    let rebound = rebound_access(cells, receiver_text)?;
    let mut out = TokenStream::new();
    out.tokens.extend(receiver.tokens.iter().cloned());
    out.tokens.extend(rebound);
    Some(out)
}

/// C# `Rebound(node, receiver)` over tokens: the returned tokens start with
/// `?.…` (or `?[…]`) and replace the innermost `<receiver>` of the access.
fn rebound_access(cells: &[khymics_cst::Token], receiver_text: &str) -> Option<Vec<khymics_cst::Token>> {
    if cells.is_empty() {
        return None;
    }

    // Invocation suffix: `<callee>(…)` at the end.
    if cells.last().is_some_and(|t| t.text == ")") {
        let open = matching_open(cells, cells.len() - 1, "(", ")")?;
        if open > 0 {
            let mut inner = rebound_access(&cells[..open], receiver_text)?;
            inner.extend(cells[open..].iter().cloned());
            return Some(inner);
        }
        return None;
    }

    // Element access suffix: `<expr>[ … ]` at the end.
    if cells.last().is_some_and(|t| t.text == "]") {
        let open = matching_open(cells, cells.len() - 1, "[", "]")?;
        if open == 0 {
            return None;
        }
        if matches_receiver(&text_of(&cells[..open]), receiver_text) {
            let mut out = vec![khymics_cst::Token::new("?")];
            out.extend(cells[open..].iter().cloned());
            return Some(out);
        }
        let mut inner = rebound_access(&cells[..open], receiver_text)?;
        inner.extend(cells[open..].iter().cloned());
        return Some(inner);
    }

    // Dotted chain: split at the last top-level dot.
    let dot = last_top_level_dot(cells)?;
    let (left, name) = (&cells[..dot], &cells[dot + 1..]);
    if matches_receiver(&text_of(left), receiver_text) {
        let mut out = vec![khymics_cst::Token::new("?.")];
        out.extend(name.iter().cloned());
        return Some(out);
    }
    let mut inner = rebound_access(left, receiver_text)?;
    inner.push(khymics_cst::Token::new("."));
    inner.extend(name.iter().cloned());
    Some(inner)
}

fn text_of(cells: &[khymics_cst::Token]) -> String {
    cells.iter().map(|t| t.text.as_str()).collect()
}

fn matching_open(
    cells: &[khymics_cst::Token],
    close: usize,
    open_text: &str,
    close_text: &str,
) -> Option<usize> {
    let mut depth = 0i32;
    for index in (0..=close).rev() {
        let text = cells[index].text.as_str();
        if text == close_text {
            depth += 1;
        } else if text == open_text {
            depth -= 1;
            if depth == 0 {
                return Some(index);
            }
        }
    }
    None
}

fn last_top_level_dot(cells: &[khymics_cst::Token]) -> Option<usize> {
    let (mut paren, mut bracket, mut brace, mut angle) = (0i32, 0i32, 0i32, 0i32);
    let mut found = None;
    for (index, token) in cells.iter().enumerate() {
        match token.text.as_str() {
            "(" => paren += 1,
            ")" => paren -= 1,
            "[" => bracket += 1,
            "]" => bracket -= 1,
            "{" => brace += 1,
            "}" => brace -= 1,
            "<" => angle += 1,
            ">" => angle -= 1,
            "." if paren == 0 && bracket == 0 && brace == 0 && angle == 0 => found = Some(index),
            _ => {}
        }
    }
    found
}

/// `candidate` equals the receiver text, or is the receiver parenthesised
/// once (C# `MatchesReceiver`).
fn matches_receiver(candidate: &str, receiver_text: &str) -> bool {
    candidate == receiver_text
        || (candidate
            .strip_prefix('(')
            .and_then(|s| s.strip_suffix(')'))
            == Some(receiver_text))
}

/// The index of the `(` of a direct invocation whose argument list is not
/// closed inside the head — i.e. the callee ends at the first top-level
/// `(`. Returns None when the stream's first `(` is preceded by something
/// that is not a call callee (a cast `(` starts the stream, index 0).
fn invocation_paren(cells: &[khymics_cst::Token]) -> Option<usize> {
    if cells.is_empty() {
        return None;
    }
    // Skip one leading `(` (parenthesised callee) so `(` at 0 alone is not
    // read as an invocation head.
    let start = if cells[0].text == "(" { 1 } else { 0 };
    let mut angle = 0i32;
    let mut bracket = 0i32;
    for i in start..cells.len() {
        match cells[i].text.as_str() {
            "<" => angle += 1,
            ">" => angle -= 1,
            "[" => bracket += 1,
            "]" => bracket -= 1,
            "(" if angle == 0 && bracket == 0 => {
                return Some(if start == 1 && i == start { 0 } else { i });
            }
            "(" => return None,
            ")" => return None,
            _ => {}
        }
    }
    None
}

