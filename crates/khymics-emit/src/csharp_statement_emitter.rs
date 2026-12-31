//! Port of `Khymics.Decompiler/Emit/CSharpStatementEmitter.cs` (3202 lines).
//!
//! Roslyn → token-stream mapping (applies file-wide; see also the report):
//! - Every `*Syntax` value the C# builds/returns (`BlockSyntax`,
//!   `StatementSyntax`, `ExpressionSyntax`, `TypeSyntax`) becomes a
//!   `khymics_cst::TokenStream` producing the same source text. Statement
//!   sequences inside this file are carried as `Vec<TokenStream>` (one stream
//!   per statement) and joined into a `{ … }` block only at block boundaries —
//!   the C# `SyntaxList<StatementSyntax>` shape, flattened.
//! - Where C# inspects an already-emitted syntax node (`is
//!   InvocationExpressionSyntax`, `IsBooleanSyntax`, `.Kind()`,
//!   `DescendantNodesAndSelf().OfType<…>()`, "last statement is a jump", …),
//!   Rust inspects the token text instead (`is_invocation_like`,
//!   `is_boolean_syntax_tokens`, `is_jump_statement_tokens`, …). Each such
//!   predicate is a documented token-level equivalent of the node-kind test;
//!   the decision logic around it is unchanged. No `SyntaxRewriter`/visitor
//!   is used by the C# original in this file, so there is no rewriter
//!   transform to map.
//! - `CSharpExpressionEmitter` (expression emission proper, 9416-line C# file)
//!   is not part of this wave. This file declares the calls it needs against
//!   its expected Rust home `super::csharp_expression_emitter` (see the
//!   assumed-surface NOTE below the imports); the lead reconciles signatures
//!   when that port lands. The same applies to `CSharpSymbolNames`,
//!   `CSharpNames`, `CSharpCoercion`, `CSharpOperators`,
//!   `CSharpNullConditional`, `CSharpLiteralTyping`, `CSharpLiteralSuffix`
//!   and `CSharpExpressionPrimitives`. Everything that already has a Rust
//!   home in `khymics-core`/`khymics-passes` is called there directly
//!   (walks, `SemanticAbi`, `SyntheticNoreturn`, …).
//! - The C# re-entrant delegate `_expressions.LambdaBlockEmitter ??=
//!   EmitLambdaBlock` becomes a shared callback registered on the expression
//!   emitter at construction (`Arc<dyn Fn(&StructuredStatement,
//!   Option<TypeConstraint>) -> TokenStream>` capturing a `Weak` back to this
//!   emitter). C# obtains the same re-entrancy through two heap objects that
//!   reference each other; Rust needs the `Arc`/`Weak` pair because the
//!   callback is invoked from inside expression emission.
//! - `SemanticExpression.Lambda.StructuredBody` maps to the core IR carrier
//!   `Lambda.structured_body` (filled by the structurer); `emit_local_function`
//!   emits the structured body when present and scans it for `await`.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::{Arc, Weak};

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, ManagedArrayType, SemanticAbi, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk, SemanticStatement, SemanticStatementKind, Signedness,
    SyntheticNoreturn, TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};
use khymics_cst::{Token, TokenStream};
use khymics_passes::semantics::array_addressing::ArrayAddressing;
use khymics_passes::semantics::known_pure_calls::KnownPureCalls;
use khymics_passes::semantics::semantic_constants::SemanticConstants;
use khymics_passes::structuring::flow_equivalence::StructuralEquality;
use khymics_passes::structuring::local_function_placement::LocalFunctionPlacement;
use khymics_passes::structuring::ref_local_binding::RefLocalBinding;
use khymics_passes::structuring::structured_ast::{CatchClause, StructuredStatement};
use khymics_passes::structuring::structured_continuation::StructuredContinuation;
use khymics_passes::structuring::structured_cxx_personality::StructuredCxxPersonality;
use khymics_passes::structuring::structured_else_if_chain_pass::StructuredElseIfChainPass;
use khymics_passes::structuring::structured_expression_walk::StructuredExpressionWalk;
use khymics_passes::structuring::structured_for_initializers::StructuredForInitializers;
use khymics_passes::structuring::structured_statement_factory::StructuredStatementFactory;
use khymics_passes::structuring::structuring_options::IEnumMemberNamer;

// NOTE(E1-A assumed sibling surface — lead reconciles): the Emit-layer
// collaborators below are ported in other Emit waves and do not exist in the
// crate yet. Each import is used exactly at the C# call sites of the
// same-named C# type; return types are the TokenStream equivalents of the
// C# `*Syntax` returns:
//   CSharpExpressionEmitter::{new, emit, emit_storage, emit_residue_argument,
//     try_emit_variable, declares, whole_of_sole_field, narrow_modular,
//     as_closed_instance, retype_enum_tree, try_peel_lossless_enum_round_trip,
//     extension_operand, can_peel_implicit_conversion, invert_here,
//     try_narrowed_binary, try_emit_boolean_as, converts_implicitly,
//     emit_appended, is_enum_value_field, trace_dropped_placeholder_assign,
//     trace_invoke, set_local_alias, remove_local_alias,
//     add_declared_local, remove_declared_local, declared_locals_snapshot,
//     restore_declared_locals, add_lambda_depth, set_lambda_block_emitter}
//     plus statics {try_by_ref_call_value_type, string_result_type,
//     is_string_char_access, is_abi_placeholder, select_arm_type,
//     vector_operand_type, can_emit_field_directly, is_managed_string,
//     concat_operands, as_operator_operand, low_bits_literal}.
//   (C# reaches into `_expressions.DeclaredLocals` (a HashSet) and
//   `_expressions.LocalAliases` (a dictionary) directly; the Rust mirror is
//   assumed to expose the small accessor set above instead of public fields.)
//   CSharpSymbolNames::{new, parameter, local, allocate_synthetic_local,
//     enter_parameters} — methods on &self with interior state; `new` takes
//     the parameters/body/suggestions and the table is Arc-shared with the
//     expression emitter.
//   CSharpNames::{identifier, method_identifier, type_name, property_of,
//     is_setter, event_accessor}.
//   CSharpCoercion::{is_value_type, is_unbound_type_parameter,
//     is_numeric_name, is_implicit_numeric, boxes_type_parameter_zero,
//     boxes_value_type_zero, apply}.
//   CSharpOperators::{classify, parameter_types}, CSharpOperator,
//     CSharpOperatorKind.
//   CSharpNullConditional::{null_test, bind}.
//   CSharpLiteralTyping::{retpe, in_long_context}.
//   CSharpLiteralSuffix::{plain, plain_for}.
//   CSharpExpressionPrimitives::constant.
//   IParameterDefaultLookup: combined Rust face of the C#
//     IParameterDefaultLookup + IParameterNameLookup +
//     IMethodSignatureLookup interfaces (in C# one class implements all
//     three and the code casts between them; Rust trait objects cannot
//     downcast, so the parameter lookup is assumed to be one trait
//     extending the other two).
use super::csharp_coercion::CSharpCoercion;
use super::csharp_expression_emitter::CSharpExpressionEmitter;
use super::csharp_expression_primitives::CSharpExpressionPrimitives;
use super::csharp_literal_suffix::CSharpLiteralSuffix;
use super::csharp_literal_typing::CSharpLiteralTyping;
use super::csharp_names::CSharpNames;
use super::csharp_null_conditional::CSharpNullConditional;
use super::csharp_operators::{CSharpOperatorKind, CSharpOperators};
use super::csharp_symbol_names::CSharpSymbolNames;
use super::csharp_type_renderer::{CSharpTypeRenderer, token_stream_from_text};
use super::parameter_default_lookup::IParameterDefaultLookup;

// ---------------------------------------------------------------------------
// Token-stream helpers (Roslyn node-kind predicates over token text).
// ---------------------------------------------------------------------------

pub(crate) fn ts(texts: &[&str]) -> TokenStream {
    let mut stream = TokenStream::new();
    for text in texts {
        stream.token(*text);
    }
    stream
}

pub(crate) fn extend_stream(into: &mut TokenStream, from: TokenStream) {
    into.tokens.extend(from.tokens);
}

pub(crate) fn wrap_block(statements: &[TokenStream]) -> TokenStream {
    let mut stream = ts(&["{"]);
    for statement in statements {
        extend_stream(&mut stream, statement.clone());
    }
    stream.token("}");
    stream
}

pub(crate) fn slice_stream(stream: &TokenStream, start: usize, end: usize) -> TokenStream {
    let end = end.min(stream.tokens.len());
    let start = start.min(end);
    TokenStream {
        tokens: stream.tokens[start..end].to_vec(),
    }
}

pub(crate) fn token_texts(stream: &TokenStream) -> Vec<&str> {
    stream.tokens.iter().map(|t| t.text.as_str()).collect()
}

/// Index of the token matching the opener at `open_at`, or the stream length
/// when unbalanced.
pub(crate) fn matching_close(stream: &TokenStream, open_at: usize) -> usize {
    let open = stream.tokens[open_at].text.as_str();
    let close = match open {
        "(" => ")",
        "[" => "]",
        "{" => "}",
        _ => return open_at,
    };
    let mut depth = 0i32;
    for (i, token) in stream.tokens.iter().enumerate().skip(open_at) {
        if token.text == open {
            depth += 1;
        } else if token.text == close {
            depth -= 1;
            if depth == 0 {
                return i;
            }
        }
    }
    stream.tokens.len()
}

/// Split a block's inner tokens into top-level statement streams. A statement
/// ends at a `;` at depth 0, or at a `}` that returns depth to 0 unless the
/// next token continues the statement (`else`/`catch`/`finally`/`while` for
/// do-while) or belongs to the enclosing expression (`;`, `)`, `,`, `.`, … —
/// e.g. a lambda body `=> { … }` inside a declaration).
pub(crate) fn split_block_statements(block: &TokenStream) -> Vec<TokenStream> {
    let inner: &[Token] = if block.tokens.len() >= 2
        && block.tokens.first().map(|t| t.text.as_str()) == Some("{")
        && block.tokens.last().map(|t| t.text.as_str()) == Some("}")
    {
        &block.tokens[1..block.tokens.len() - 1]
    } else {
        &block.tokens[..]
    };
    let mut statements = Vec::new();
    let mut brace = 0i32;
    let mut paren = 0i32;
    let mut bracket = 0i32;
    let mut start = 0usize;
    for i in 0..inner.len() {
        let text = inner[i].text.as_str();
        match text {
            "{" => brace += 1,
            "}" => {
                if brace > 0 {
                    brace -= 1;
                }
                // The brace returning to depth 0 ends the statement (a
                // block-terminated if/while/for…), unless the next token
                // continues it: `else`/`catch`/`finally`, punctuation that
                // continues an enclosing expression, or the `while` of a
                // do-while (only when the statement itself started with `do`).
                if brace == 0 && paren == 0 && bracket == 0 {
                    let next = inner.get(i + 1).map(|t| t.text.as_str());
                    let starts_with_do =
                        inner.get(start).map(|t| t.text.as_str()) == Some("do");
                    let continues = matches!(
                        next,
                        Some(
                            "else"
                                | "catch"
                                | "finally"
                                | ";"
                                | ")"
                                | ","
                                | "."
                                | "?."
                                | "?"
                                | ":"
                                | "["
                        )
                    ) || (next == Some("while") && starts_with_do);
                    if !continues {
                        statements.push(TokenStream {
                            tokens: inner[start..=i].to_vec(),
                        });
                        start = i + 1;
                    }
                }
            }
            "(" => paren += 1,
            ")" => paren -= 1,
            "[" => bracket += 1,
            "]" => bracket -= 1,
            ";" if brace == 0 && paren == 0 && bracket == 0 => {
                statements.push(TokenStream {
                    tokens: inner[start..=i].to_vec(),
                });
                start = i + 1;
            }
            _ => {}
        }
    }
    if start < inner.len() {
        statements.push(TokenStream {
            tokens: inner[start..].to_vec(),
        });
    }
    statements
}

/// First index at depth 0 (all bracket kinds) whose text is in `ops`.
pub(crate) fn top_level_index(stream: &TokenStream, ops: &[&str]) -> Option<usize> {
    let mut brace = 0i32;
    let mut paren = 0i32;
    let mut bracket = 0i32;
    for (i, token) in stream.tokens.iter().enumerate() {
        match token.text.as_str() {
            "{" => brace += 1,
            "}" if !(brace == 0 && paren == 0 && bracket == 0) => brace -= 1,
            "(" => paren += 1,
            ")" => paren -= 1,
            "[" => bracket += 1,
            "]" => bracket -= 1,
            text if brace == 0 && paren == 0 && bracket == 0 && ops.contains(&text) => {
                return Some(i);
            }
            _ => {}
        }
    }
    None
}

/// Split at every `sep` token at depth 0 (the separators are dropped).
pub(crate) fn split_top_level(stream: &TokenStream, sep: &str) -> Vec<TokenStream> {
    let mut parts = Vec::new();
    let mut brace = 0i32;
    let mut paren = 0i32;
    let mut bracket = 0i32;
    let mut start = 0usize;
    for (i, token) in stream.tokens.iter().enumerate() {
        match token.text.as_str() {
            "{" => brace += 1,
            "}" if !(brace == 0 && paren == 0 && bracket == 0) => brace -= 1,
            "(" => paren += 1,
            ")" => paren -= 1,
            "[" => bracket += 1,
            "]" => bracket -= 1,
            text if text == sep && brace == 0 && paren == 0 && bracket == 0 => {
                parts.push(slice_stream(stream, start, i));
                start = i + 1;
            }
            _ => {}
        }
    }
    parts.push(slice_stream(stream, start, stream.tokens.len()));
    parts
}

pub(crate) fn is_parenthesized(stream: &TokenStream) -> bool {
    stream.tokens.len() >= 2
        && stream.tokens[0].text == "("
        && matching_close(stream, 0) == stream.tokens.len() - 1
}

/// C# `ParenthesizeIfNeeded` / `ParenthesizeSwitchOperand` shape test over
/// tokens: identifier, literal, member access, invocation, element access,
/// object creation, cast, already-parenthesized.
pub(crate) fn needs_no_paren(stream: &TokenStream) -> bool {
    if stream.tokens.is_empty() || stream.tokens.len() == 1 {
        return true;
    }
    if is_parenthesized(stream) {
        return true;
    }
    let first = stream.tokens[0].text.as_str();
    if first == "new" {
        return true;
    }
    if first == "(" && matching_close(stream, 0) < stream.tokens.len() - 1 {
        // cast `(Type)operand` - only when the operand is not a wider
        // binary expression (`(int)x + 6` is a BinaryExpressionSyntax).
        let operand = TokenStream {
            tokens: stream.tokens[matching_close(stream, 0) + 1..].to_vec(),
        };
        if top_level_index(
            &operand,
            &[
                "??", "||", "&&", "|", "^", "&", "==", "!=", "<", "<=", ">", ">=", "<<", ">>", "+",
                "-", "*", "/", "%", "=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=",
                ">>=", "?",
            ],
        )
        .is_none()
        {
            return true;
        }
    }
    if is_member_access_chain(stream) {
        return true;
    }
    if stream.tokens.last().map(|t| t.text.as_str()) == Some(")") && is_invocation_like(stream) {
        return true;
    }
    if stream.tokens.last().map(|t| t.text.as_str()) == Some("]") {
        return true;
    }
    if stream.tokens.last().map(|t| t.text.as_str()) == Some("}") {
        return true; // object/array initializer creation
    }
    false
}

/// A pure member-access chain (`a.b`, `this.a.b<T>`, `Foo(x).Bar[y]`): dotted,
/// with no top-level operator anywhere. `this.x * y` is a binary expression
/// (C# root kind), so it must not count as a member access just because a dot
/// appears inside its left operand.
pub(crate) fn is_member_access_chain(stream: &TokenStream) -> bool {
    let mut depth = 0i32;
    let mut angle = 0i32;
    let mut saw_dot = false;
    for token in &stream.tokens {
        let text = token.text.as_str();
        if depth > 0 {
            match text {
                "(" | "[" => depth += 1,
                ")" | "]" => depth -= 1,
                _ => {}
            }
            continue;
        }
        if angle > 0 {
            match text {
                "<" => angle += 1,
                ">" => angle -= 1,
                _ => {}
            }
            continue;
        }
        match text {
            "(" | "[" => depth += 1,
            "<" => angle += 1,
            "." | "?." | "::" => saw_dot = true,
            // `a.b is T` / `a.b as T` 是 IsPatternExpression / BinaryExpression，
            // 不是 MemberAccessExpressionSyntax：`is`/`as` 这些关键字不能当链上的一段。
            "is" | "as" | "await" | "new" | "typeof" | "default" | "switch" | "with" | "not"
            | "and" | "or" | "when" | "throw" | "ref" | "out" | "in" | "stackalloc"
            | "checked" | "unchecked" | "sizeof" | "nameof" | "true" | "false" | "null"
            | "void" | "delegate" => return false,
            _ if !text.is_empty()
                && text
                    .trim_start_matches(['@', '$'])
                    .chars()
                    .next()
                    .is_some_and(|c| c == '_' || c.is_alphabetic())
                && text
                    .trim_start_matches(['@', '$'])
                    .chars()
                    .all(|c| c == '_' || c.is_alphanumeric()) => {}
            _ => return false,
        }
    }
    saw_dot && depth == 0 && angle == 0
}

pub(crate) fn parenthesize_if_needed(stream: &TokenStream) -> TokenStream {
    if needs_no_paren(stream) {
        stream.clone()
    } else {
        let mut out = ts(&["("]);
        extend_stream(&mut out, stream.clone());
        out.token(")");
        out
    }
}

/// C# `is InvocationExpressionSyntax` over tokens: ends with the `)` closing
/// the top-level argument list, and that `(` is preceded by a callable
/// (identifier, `]`, `)`) rather than being a parenthesized prefix; no
/// top-level assignment operator before it.
pub(crate) fn is_invocation_like(stream: &TokenStream) -> bool {
    let n = stream.tokens.len();
    if n < 3 || stream.tokens[n - 1].text != ")" {
        return false;
    }
    let mut depth = 0i32;
    let mut open_at = None;
    for i in (0..n).rev() {
        match stream.tokens[i].text.as_str() {
            ")" => depth += 1,
            "(" => {
                depth -= 1;
                if depth == 0 {
                    open_at = Some(i);
                    break;
                }
            }
            _ => {}
        }
    }
    let Some(open_at) = open_at else {
        return false;
    };
    if open_at == 0 {
        return false;
    }
    let prev = stream.tokens[open_at - 1].text.as_str();
    // The callee must be callable; `a * (b)` ends with `)` too but is a
    // binary expression, not an invocation.
    let callable = prev == "]" || prev == ")" || prev == ">" || prev == "?" || {
        let mut chars = prev.trim_start_matches('@').chars();
        chars.next().is_some_and(|c| c == '_' || c.is_alphanumeric())
            && chars.all(|c| c == '_' || c.is_alphanumeric())
    };
    if !callable {
        return false;
    }
    // No top-level operator may precede the argument list: `a < b()` and
    // `a ? b() : c` end with a call but are comparisons/conditionals.
    prefix_is_callee(&stream.tokens, open_at)
}

/// `tokens[..end]` is a callee shape (name chain, possibly generic, with
/// closed argument/index lists) and not a wider expression.
fn prefix_is_callee(tokens: &[khymics_cst::Token], end: usize) -> bool {
    let mut depth = 0i32;
    let mut angle = 0i32;
    for (index, token) in tokens[..end].iter().enumerate() {
        let text = token.text.as_str();
        match text {
            "(" | "[" => depth += 1,
            ")" | "]" => {
                if depth == 0 {
                    return false;
                }
                depth -= 1;
            }
            "<" if depth == 0 => {
                if tokens[index + 1..end].iter().any(|later| later.text == ">") {
                    angle += 1;
                } else {
                    return false;
                }
            }
            ">" if depth == 0 => {
                if angle == 0 {
                    return false;
                }
                angle -= 1;
            }
            _ if depth == 0 && angle == 0 => {
                if matches!(
                    text,
                    "=" | "+="
                        | "-="
                        | "*="
                        | "/="
                        | "%="
                        | "&="
                        | "|="
                        | "^="
                        | "<<="
                        | ">>="
                        | "=>"
                        | "+"
                        | "-"
                        | "*"
                        | "/"
                        | "%"
                        | "=="
                        | "!="
                        | "&&"
                        | "||"
                        | "&"
                        | "|"
                        | "^"
                        | "??"
                        | "?"
                        | "!"
                        | "~"
                ) {
                    return false;
                }
            }
            _ => {}
        }
    }
    depth == 0 && angle == 0
}

pub(crate) fn is_assignment_like(stream: &TokenStream) -> bool {
    top_level_index(
        stream,
        &[
            "=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>=",
        ],
    )
    .is_some()
}

pub(crate) fn is_object_creation_like(stream: &TokenStream) -> bool {
    stream.tokens.first().map(|t| t.text.as_str()) == Some("new")
}

pub(crate) fn is_await_like(stream: &TokenStream) -> bool {
    stream.tokens.first().map(|t| t.text.as_str()) == Some("await")
}

/// C# `IsBooleanSyntax`: parenthesized → recurse; `!` prefix; binary
/// comparison/logical operator at top level; `true`/`false` literal; pattern
/// expression (top-level `is`).
pub(crate) fn is_boolean_syntax_tokens(stream: &TokenStream) -> bool {
    if stream.tokens.is_empty() {
        return false;
    }
    if is_parenthesized(stream) {
        return is_boolean_syntax_tokens(&slice_stream(stream, 1, stream.tokens.len() - 1));
    }
    if stream.tokens.len() == 1 {
        return matches!(stream.tokens[0].text.as_str(), "true" | "false");
    }
    if stream.tokens[0].text == "!" {
        return true;
    }
    top_level_index(
        stream,
        &["==", "!=", "<", ">", "<=", ">=", "&&", "||", "is"],
    )
    .is_some()
}

/// C# `IsValidExpressionStatement` over tokens.
pub(crate) fn is_valid_expression_statement_tokens(stream: &TokenStream) -> bool {
    if stream.tokens.is_empty() {
        return false;
    }
    if is_assignment_like(stream) || is_object_creation_like(stream) || is_await_like(stream) {
        return true;
    }
    let texts = token_texts(stream);
    if matches!(texts.last(), Some(&"++") | Some(&"--"))
        || matches!(texts.first(), Some(&"++") | Some(&"--"))
    {
        return true;
    }
    if texts.contains(&"?.") {
        return true;
    }
    is_invocation_like(stream)
}

/// C# `statement is Break/Continue/Goto/Return/ThrowStatementSyntax`.
pub(crate) fn is_jump_statement_tokens(stream: &TokenStream) -> bool {
    matches!(
        stream.tokens.first().map(|t| t.text.as_str()),
        Some("break" | "continue" | "goto" | "return" | "throw")
    )
}

pub(crate) fn is_empty_statement_tokens(stream: &TokenStream) -> bool {
    stream.tokens.len() == 1 && stream.tokens[0].text == ";"
}

// ---------------------------------------------------------------------------
// Semantic-expression accessors / constructors (Rust shape helpers).
// ---------------------------------------------------------------------------

pub(crate) fn local_id(expr: &SemanticExpression) -> Option<i32> {
    match &expr.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

pub(crate) fn is_local(expr: &SemanticExpression, id: i32) -> bool {
    local_id(expr) == Some(id)
}

pub(crate) fn const_value(expr: &SemanticExpression) -> Option<&ConstValue> {
    match &expr.kind {
        SemanticExpressionKind::Constant { value, .. } => Some(value),
        _ => None,
    }
}

pub(crate) fn is_zero_const_value(value: &ConstValue) -> bool {
    matches!(
        value,
        ConstValue::Null
            | ConstValue::Bool(false)
            | ConstValue::I8(0)
            | ConstValue::I16(0)
            | ConstValue::I32(0)
            | ConstValue::I64(0)
            | ConstValue::U8(0)
            | ConstValue::U16(0)
            | ConstValue::U32(0)
            | ConstValue::U64(0)
    )
}

/// `SemanticExpression.Constant(0L, Integer(64, Unknown), evidence)` shape.
#[allow(dead_code)] // NOTE(E1): used once E2 expression emitter lands
pub(crate) fn const_zero_long(evidence: &EvidenceSet) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression::new(
        SemanticExpressionKind::Constant {
            value: ConstValue::I64(0),
            written_to_register: false,
        },
        TypeConstraint::Integer {
            width: 64,
            signedness: Signedness::Unknown,
            evidence: evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        },
        evidence.clone(),
    ))
}

pub(crate) fn make_constant(
    value: ConstValue,
    ty: TypeConstraint,
    evidence: &EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression::new(
        SemanticExpressionKind::Constant {
            value,
            written_to_register: false,
        },
        ty,
        evidence.clone(),
    ))
}

pub(crate) fn make_unary(
    operator: &str,
    operand: Arc<SemanticExpression>,
    ty: TypeConstraint,
    evidence: &EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression::new(
        SemanticExpressionKind::Unary {
            operator: Arc::from(operator),
            operand,
        },
        ty,
        evidence.clone(),
    ))
}

pub(crate) fn assign_statement(
    target: Arc<SemanticExpression>,
    value: Arc<SemanticExpression>,
    evidence: &EvidenceSet,
) -> SemanticStatement {
    SemanticStatement::new(
        SemanticStatementKind::Assign { target, value },
        evidence.clone(),
    )
}

pub(crate) fn expression_statement_semantic(
    value: Arc<SemanticExpression>,
    evidence: &EvidenceSet,
) -> SemanticStatement {
    SemanticStatement::new(
        SemanticStatementKind::Expression { value },
        evidence.clone(),
    )
}

/// Clone `expr` with its call receiver replaced (C# `call with { Receiver = … }`).
pub(crate) fn with_call_receiver(
    expr: &SemanticExpression,
    receiver: Arc<SemanticExpression>,
) -> SemanticExpression {
    let mut cloned = expr.clone();
    if let SemanticExpressionKind::Call { receiver: slot, .. } = &mut cloned.kind {
        *slot = Some(receiver);
    }
    cloned
}

/// Clone `expr` with its field receiver replaced (C# `field with { Receiver = … }`).
pub(crate) fn with_field_receiver(
    expr: &SemanticExpression,
    receiver: Arc<SemanticExpression>,
) -> SemanticExpression {
    let mut cloned = expr.clone();
    if let SemanticExpressionKind::Field { receiver: slot, .. } = &mut cloned.kind {
        *slot = Some(receiver);
    }
    cloned
}

/// Clone `expr` with a different result type (C# `expr with { Type = … }`).
pub(crate) fn with_type(expr: &SemanticExpression, ty: TypeConstraint) -> SemanticExpression {
    SemanticExpression::new(expr.kind.clone(), ty, expr.evidence.clone())
}

/// Clone `expr` with a different constant value (C# `constant with { Value = … }`).
pub(crate) fn with_const_value(expr: &SemanticExpression, value: ConstValue) -> SemanticExpression {
    let mut cloned = expr.clone();
    if let SemanticExpressionKind::Constant { value: slot, .. } = &mut cloned.kind {
        *slot = value;
    }
    cloned
}

// ---------------------------------------------------------------------------
// CSharpStatementEmitter (C# `internal sealed class`, primary constructor).
// ---------------------------------------------------------------------------

// SAFETY NOTE(E1): emission is single-threaded per method (mirrors C#); the
// RefCell/Cell interiors are only mutated from &self during one emit call.
// Required so Weak<Self> can ride in the Send+Sync lambda-block callback.
unsafe impl Send for CSharpStatementEmitter {}
unsafe impl Sync for CSharpStatementEmitter {}

pub struct CSharpStatementEmitter {
    names: Arc<CSharpSymbolNames>,
    expressions: Arc<CSharpExpressionEmitter>,
    return_type: RefCell<Option<TypeConstraint>>,
    local_types: HashMap<i32, TypeConstraint>,
    enums: Option<Arc<dyn IEnumMemberNamer>>,
    parameter_defaults: Option<Arc<dyn IParameterDefaultLookup>>,
    catch_depth: Cell<i32>,
    /// C# `_mentions`：整块局部出现次数（`StructuredExpressionWalk.CountLocals`）。
    mentions: RefCell<Option<HashMap<i32, i32>>>,
}

impl CSharpStatementEmitter {
    /// C# `new CSharpStatementEmitter(names, returnType, localTypes,
    /// declaringType, ownerMethod, enums, parameterDefaults)`.
    ///
    /// Returns `Arc<Self>` because the expression emitter's lambda-block
    /// callback (`LambdaBlockEmitter ??= EmitLambdaBlock`) needs a shared
    /// back-reference; see the file header.
    pub fn new(
        names: Arc<CSharpSymbolNames>,
        return_type: Option<TypeConstraint>,
        local_types: Option<HashMap<i32, TypeConstraint>>,
        declaring_type: Option<TypeKey>,
        owner_method: Option<String>,
        enums: Option<Arc<dyn IEnumMemberNamer>>,
        parameter_defaults: Option<Arc<dyn IParameterDefaultLookup>>,
    ) -> Arc<Self> {
        // C# field initializer:
        //   new CSharpExpressionEmitter(names, localTypes, declaringType,
        //                                ownerMethod, enums, parameterDefaults)
        let expressions = Arc::new(CSharpExpressionEmitter::new(
            names.clone(),
            local_types.clone(),
            declaring_type,
            owner_method,
            enums.clone(),
            parameter_defaults.clone(),
        ));
        let emitter = Arc::new(Self {
            names,
            expressions,
            return_type: RefCell::new(return_type),
            local_types: local_types.unwrap_or_default(),
            enums,
            parameter_defaults,
            catch_depth: Cell::new(0),
            mentions: RefCell::new(None),
        });
        // C# `EmitBlock` does `_expressions.LambdaBlockEmitter ??= EmitLambdaBlock`
        // on first entry; registering eagerly at construction is the same
        // observable behaviour (the callback is only invoked during emission).
        let weak: Weak<CSharpStatementEmitter> = Arc::downgrade(&emitter);
        emitter.expressions.set_lambda_block_emitter(Arc::new(
            move |block: &StructuredStatement, rt: Option<TypeConstraint>| match weak.upgrade() {
                Some(rc) => rc.emit_lambda_block(block, rt),
                None => wrap_block(&[]),
            },
        ));
        emitter
    }

    /// 取出表达式发射器记录的调用注解（整块方法体发完后交给类型实参省略）。
    pub fn take_type_argument_annotations(
        &self,
    ) -> Vec<super::csharp_type_argument_elision::CallAnnotation> {
        self.expressions.take_type_argument_annotations()
    }

    /// 局部的定型分散在各个使用点上，赋值点拿到的往往还是最初的 `Unknown`。
    /// 声明和转换都以全方法统一后的类型为准，否则会凭空造出声明与使用不同型的错误。
    fn type_of(&self, expression: &SemanticExpression) -> TypeConstraint {
        self.expressions.type_of(expression)
    }

    /// 整个方法体里每个局部出现的次数；第一次发射块（方法体本身）时数一遍。
    pub fn emit_block(&self, block: &StructuredStatement) -> TokenStream {
        // C# DecompilerCancellation.ThrowIfCancellationRequested() — Rust
        // side cancellation tokens are not part of the Emit surface here.
        // (Structured methods carry no token into the emitter in this port.)
        // C# RuntimeHelpers.EnsureSufficientExecutionStack() — no Rust analogue;
        // deep recursion risk is inherited unchanged from the C# shape.
        let statements: &[StructuredStatement] = match block {
            StructuredStatement::Block { statements, .. } => statements,
            other => {
                // C# EmitBlock takes a Block; other shapes are emitted as a
                // one-statement block (the Rust StructuredStatement enum has
                // no separate Block record type).
                let single = vec![other.clone()];
                let emitted = self.emit_reachable(&single);
                return wrap_block(&emitted);
            }
        };
        if self.mentions.borrow().is_none() {
            let counts = StructuredExpressionWalk::count_locals(block);
            *self.mentions.borrow_mut() = Some(counts.into_iter().collect());
        }
        let saved_locals = self.expressions.declared_locals_snapshot();
        let emitted = self.emit_reachable(statements);
        self.expressions.restore_declared_locals(saved_locals);
        wrap_block(&emitted)
    }

    fn mentions_count(&self, id: i32) -> i32 {
        self.mentions
            .borrow()
            .as_ref()
            .and_then(|m| m.get(&id).copied())
            .unwrap_or(0)
    }
}

impl CSharpStatementEmitter {
    /// C# 的 `lock (e) body` 由编译器展开成
    /// `temp = e; taken = false; try { Monitor.Enter(temp, ref taken); body }
    /// finally { if (taken) Monitor.Exit(temp); }`（ECMA-334 §13.13…）。
    /// temp 与 taken 在方法里别处都不出现时写回 `lock`；对象局部若不是 temp
    /// （被拷贝传播并掉了），体里不能再给它赋值——否则 Exit 用的不是 Enter 那一颗。
    fn try_emit_lock(
        &self,
        statements: &[StructuredStatement],
        index: usize,
    ) -> Option<(TokenStream, usize)> {
        let mut cursor = index;
        // (temp local expr, target value expr)
        let mut temp: Option<(i32, Arc<SemanticExpression>)> = None;
        if let StructuredStatement::Semantic { statement, .. } = &statements[cursor] {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                    temp = Some((*id, value.clone()));
                    cursor += 1;
                }
            }
        }

        let mut initialized: Option<i32> = None;
        if cursor < statements.len() {
            if let StructuredStatement::Semantic { statement, .. } = &statements[cursor] {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                    if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                        if is_zero_init_value(value) {
                            initialized = Some(*id);
                            cursor += 1;
                        }
                    }
                }
            }
        }

        if cursor >= statements.len() {
            return None;
        }
        // StructuredStatement.Try { IsFinally: true,
        //   Body.Statements: [Semantic { Expression(Call enter) }, ..body],
        //   Handler.Statements: [If { Condition: Local taken,
        //     Then.Statements: [Semantic { Expression(Call exit) }], Else: null }] }
        let (enter, exit, rest_body) = match &statements[cursor] {
            StructuredStatement::Try {
                is_finally: true,
                body,
                handler,
                ..
            } => {
                let body_stmts = match &**body {
                    StructuredStatement::Block { statements, .. } => statements,
                    _ => return None,
                };
                if body_stmts.is_empty() {
                    return None;
                }
                let enter_call = match &body_stmts[0] {
                    StructuredStatement::Semantic { statement, .. } => match &statement.kind {
                        SemanticStatementKind::Expression { value } => value.clone(),
                        _ => return None,
                    },
                    _ => return None,
                };
                let handler_stmts = match &**handler {
                    StructuredStatement::Block { statements, .. } => statements,
                    _ => return None,
                };
                if handler_stmts.len() != 1 {
                    return None;
                }
                let (taken_id, exit_call) = match &handler_stmts[0] {
                    StructuredStatement::If {
                        condition,
                        then,
                        otherwise,
                        ..
                    } if otherwise.is_none() => {
                        let taken_id = match &condition.kind {
                            SemanticExpressionKind::Local { id, .. } => *id,
                            _ => return None,
                        };
                        let then_stmts = match &**then {
                            StructuredStatement::Block { statements, .. } => statements,
                            _ => return None,
                        };
                        if then_stmts.len() != 1 {
                            return None;
                        }
                        let exit_call = match &then_stmts[0] {
                            StructuredStatement::Semantic { statement, .. } => {
                                match &statement.kind {
                                    SemanticStatementKind::Expression { value } => value.clone(),
                                    _ => return None,
                                }
                            }
                            _ => return None,
                        };
                        (taken_id, exit_call)
                    }
                    _ => return None,
                };
                (enter_call, (taken_id, exit_call), body_stmts[1..].to_vec())
            }
            _ => return None,
        };
        let (taken_id, exit_call) = exit;

        if !is_monitor_call(&enter, "Enter")
            || !is_monitor_call(&exit_call, "Exit")
            || self.mentions.borrow().is_none()
        {
            return None;
        }
        // enter.Arguments is [Local locked, Local flag]
        let enter_args = match &enter.kind {
            SemanticExpressionKind::Call { arguments, .. } => arguments,
            _ => return None,
        };
        if enter_args.len() != 2 {
            return None;
        }
        let locked_id = match &enter_args[0].kind {
            SemanticExpressionKind::Local { id, .. } => *id,
            _ => return None,
        };
        let flag_id = match &enter_args[1].kind {
            SemanticExpressionKind::Local { id, .. } => *id,
            _ => return None,
        };
        let exit_args = match &exit_call.kind {
            SemanticExpressionKind::Call { arguments, .. } => arguments,
            _ => return None,
        };
        if exit_args.len() != 1 {
            return None;
        }
        let released_id = match &exit_args[0].kind {
            SemanticExpressionKind::Local { id, .. } => *id,
            _ => return None,
        };
        if released_id != locked_id
            || taken_id != flag_id
            || matches!(initialized, Some(init) if init != flag_id)
            || self.mentions_count(flag_id) != if initialized.is_none() { 2 } else { 3 }
        {
            return None;
        }

        let rest = StructuredStatementFactory::block(rest_body);
        let lock_target: Arc<SemanticExpression>;
        if let Some((temp_id, target)) = &temp {
            if *temp_id == locked_id && self.mentions_count(*temp_id) == 3 {
                lock_target = target.clone();
            } else if initialized.is_some()
                && cursor == index + 1
                && !Self::assigns(&rest, locked_id)
            {
                // 对象局部是别处的变量：前面那句是 taken 的初值，不是 temp。
                lock_target = enter_args[0].clone().into();
            } else {
                return None;
            }
        } else if initialized.is_some() && cursor == index + 1 && !Self::assigns(&rest, locked_id) {
            lock_target = enter_args[0].clone().into();
        } else {
            return None;
        }

        let mut out = ts(&["lock", "("]);
        extend_stream(&mut out, self.expressions.emit(&lock_target));
        out.token(")");
        extend_stream(&mut out, self.emit_block(&rest));
        Some((out, cursor))
    }

    /// `lock` 展开里 taken 的初值不一定紧挨着 try：…把初值挪到紧挨 try 之前。
    fn gather_lock_flags(statements: &[StructuredStatement]) -> Vec<StructuredStatement> {
        let mut reordered: Option<Vec<StructuredStatement>> = None;
        for index in 0..statements.len() {
            // current = reordered ?? statements (viewed immutably this round)
            let current_len = reordered
                .as_ref()
                .map(|v| v.len())
                .unwrap_or(statements.len());
            let _ = current_len;
            let (is_try_enter, flag_id) = {
                let stmt = reordered
                    .as_ref()
                    .map(|v| &v[index])
                    .unwrap_or(&statements[index]);
                match stmt {
                    StructuredStatement::Try {
                        is_finally: true,
                        body,
                        ..
                    } => {
                        let body_stmts = match &**body {
                            StructuredStatement::Block { statements, .. } => statements.clone(),
                            _ => Arc::from(Vec::<StructuredStatement>::new()),
                        };
                        if body_stmts.is_empty() {
                            (false, 0)
                        } else if let StructuredStatement::Semantic { statement, .. } =
                            &body_stmts[0]
                        {
                            if let SemanticStatementKind::Expression { value } = &statement.kind {
                                if is_monitor_call(value, "Enter") {
                                    if let SemanticExpressionKind::Call { arguments, .. } =
                                        &value.kind
                                    {
                                        if arguments.len() == 2 {
                                            if let SemanticExpressionKind::Local { id, .. } =
                                                &arguments[1].kind
                                            {
                                                (true, *id)
                                            } else {
                                                (false, 0)
                                            }
                                        } else {
                                            (false, 0)
                                        }
                                    } else {
                                        (false, 0)
                                    }
                                } else {
                                    (false, 0)
                                }
                            } else {
                                (false, 0)
                            }
                        } else {
                            (false, 0)
                        }
                    }
                    _ => (false, 0),
                }
            };
            if !is_try_enter {
                continue;
            }
            for earlier in (0..index).rev() {
                let stmt = reordered
                    .as_ref()
                    .map(|v| &v[earlier])
                    .unwrap_or(&statements[earlier])
                    .clone();
                if is_zero_init_statement(&stmt, flag_id) {
                    if earlier != index - 1 {
                        reordered.get_or_insert_with(|| statements.to_vec());
                        let list = reordered.as_mut().unwrap();
                        let init = list.remove(earlier);
                        list.insert(index - 1, init);
                    }
                    break;
                }
                if StructuredExpressionWalk::count_locals(&stmt).contains_key(&flag_id) {
                    break;
                }
            }
        }
        reordered.unwrap_or_else(|| statements.to_vec())
    }

    fn assigns(statement: &StructuredStatement, want_id: i32) -> bool {
        match statement {
            StructuredStatement::Semantic { statement, .. } => match &statement.kind {
                SemanticStatementKind::Assign { target, .. } => local_id(target) == Some(want_id),
                _ => false,
            },
            StructuredStatement::Block { statements, .. } => {
                statements.iter().any(|s| Self::assigns(s, want_id))
            }
            StructuredStatement::If {
                then,
                otherwise,
                ..
            } => {
                Self::assigns(then, want_id)
                    || otherwise
                        .as_ref()
                        .map(|o| Self::assigns(o, want_id))
                        .unwrap_or(false)
            }
            StructuredStatement::While { body, .. } => Self::assigns(body, want_id),
            StructuredStatement::DoWhile { body, .. } => Self::assigns(body, want_id),
            StructuredStatement::For {
                body,
                initializer,
                ..
            } => {
                Self::assigns(body, want_id)
                    || match &initializer.kind {
                        SemanticStatementKind::Assign { target, .. } => {
                            local_id(target) == Some(want_id)
                        }
                        _ => false,
                    }
            }
            StructuredStatement::ForEach {
                item, body, ..
            } => {
                item.as_ref()
                    .map(|i| local_id(i) == Some(want_id))
                    .unwrap_or(false)
                    || Self::assigns(body, want_id)
            }
            StructuredStatement::Using {
                resource, body, ..
            } => local_id(resource) == Some(want_id) || Self::assigns(body, want_id),
            StructuredStatement::Switch {
                cases, default, ..
            } => {
                cases.iter().any(|c| {
                    matches!(c, StructuredStatement::SwitchCase { body, .. } if Self::assigns(body, want_id))
                }) || Self::assigns(default, want_id)
            }
            StructuredStatement::Try {
                body,
                handler,
                exception,
                catches,
                finally,
                ..
            } => {
                Self::assigns(body, want_id)
                    || Self::assigns(handler, want_id)
                    || exception
                        .as_ref()
                        .map(|e| local_id(e) == Some(want_id))
                        .unwrap_or(false)
                    || (!catches.is_empty()
                        && catches.iter().any(|c| {
                            c.exception
                                .as_ref()
                                .map(|e| local_id(e) == Some(want_id))
                                .unwrap_or(false)
                                || Self::assigns(&c.body, want_id)
                        }))
                    || finally
                        .as_ref()
                        .map(|f| Self::assigns(f, want_id))
                        .unwrap_or(false)
            }
            _ => false,
        }
    }
}

fn is_zero_init_value(value: &SemanticExpression) -> bool {
    match &value.kind {
        SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.as_ref() == "Default",
        SemanticExpressionKind::Constant { value, .. } => is_zero_const_value(value),
        _ => false,
    }
}

fn is_zero_init_statement(statement: &StructuredStatement, want_id: i32) -> bool {
    if let StructuredStatement::Semantic { statement, .. } = statement {
        if let SemanticStatementKind::Assign { target, value } = &statement.kind {
            return crate_is_local(target, want_id) && is_zero_init_value(value);
        }
    }
    false
}

fn crate_is_local(expr: &SemanticExpression, id: i32) -> bool {
    local_id(expr) == Some(id)
}

fn is_monitor_call(expr: &SemanticExpression, name: &str) -> bool {
    if let SemanticExpressionKind::Call { method, .. } = &expr.kind {
        if let Some(m) = method {
            return m.declaring_type.namespace.as_ref() == "System.Threading"
                && m.declaring_type.name.as_ref() == "Monitor"
                && m.name.as_ref() == name;
        }
    }
    false
}

impl CSharpStatementEmitter {
    pub(crate) const LOCAL_FUNCTION_PREFIX: &'static str = "local.function:";

    /// 没有块图的直线体：与带块图的体一样去掉末尾落出的 `return;` /
    /// 迭代器的 `yield break;`。
    fn straight_body(&self, body: &SemanticExpression) -> TokenStream {
        // body is the Lambda expression; Body is its straight-line statements.
        let statements: Vec<TokenStream> = match &body.kind {
            SemanticExpressionKind::Lambda { body, .. } => body
                .iter()
                .flat_map(|s| self.emit_semantic_items(s))
                .collect(),
            _ => Vec::new(),
        };
        let emitted = wrap_block(&statements);
        let iterator = super::csharp_emitter::CSharpEmitter::has_yield_return(&emitted);
        super::csharp_emitter::CSharpEmitter::trim_trailing_return(&emitted, iterator)
    }

    /// 带块图的 lambda 的体…（见 C# 注释）。Returns the emitted block tokens.
    pub(crate) fn emit_lambda_block(
        &self,
        block: &StructuredStatement,
        return_type: Option<TypeConstraint>,
    ) -> TokenStream {
        let outer = self.return_type.borrow_mut().take();
        let outer_catch_depth = self.catch_depth.get();
        let declared = self.expressions.declared_locals_snapshot();
        *self.return_type.borrow_mut() = return_type;
        self.catch_depth.set(0);
        self.expressions.add_lambda_depth(1);
        let result = (|| {
            let emitted = match block {
                StructuredStatement::Block { statements, .. } => {
                    wrap_block(&self.emit_reachable(statements))
                }
                other => wrap_block(&self.emit_reachable(&[other.clone()])),
            };
            let iterator = super::csharp_emitter::CSharpEmitter::has_yield_return(&emitted);
            super::csharp_emitter::CSharpEmitter::trim_trailing_return(&emitted, iterator)
        })();
        *self.return_type.borrow_mut() = outer;
        self.catch_depth.set(outer_catch_depth);
        self.expressions.add_lambda_depth(-1);
        let mut restored = self.expressions.declared_locals_snapshot();
        restored.retain(|id| declared.contains(id));
        // C# DeclaredLocals.IntersectWith(saved)
        self.expressions.restore_declared_locals(restored);
        result
    }

    /// 同一块里无条件转移之后的语句写不出来也走不到。
    fn emit_reachable(&self, statements: &[StructuredStatement]) -> Vec<TokenStream> {
        let statements = Self::gather_lock_flags(statements);
        let mut out: Vec<TokenStream> = Vec::new();
        let mut reachable = true;
        let mut index = 0usize;
        while index < statements.len() {
            khymics_core::model::activity::check_cancelled();
            let statement = &statements[index];
            if matches!(statement, StructuredStatement::Label { .. }) {
                reachable = true;
            } else if !reachable && LocalFunctionPlacement::is_declaration(statement).is_none() {
                index += 1;
                continue;
            }

            if let Some((locked, last)) = self.try_emit_lock(&statements, index) {
                out.push(locked);
                reachable = !StructuredContinuation::always_transfers(&statements[last]);
                index = last + 1;
                continue;
            }

            if let Some(through) = self.try_emit_through_temp(&statements, index) {
                out.push(through);
                reachable = !StructuredContinuation::always_transfers(&statements[index + 1]);
                index += 2;
                continue;
            }

            let emitted: Vec<TokenStream> = if let StructuredStatement::For { .. } = statement {
                match statement {
                    StructuredStatement::For {
                        initializer,
                        condition,
                        iterator,
                        body,
                        evidence,
                        extra_initializers,
                        extra_iterators,
                    } => self.emit_for(
                        initializer,
                        condition,
                        iterator,
                        body,
                        evidence,
                        extra_initializers,
                        extra_iterators,
                        StructuredForInitializers::restates(&statements, index),
                    ),
                    _ => unreachable!(),
                }
            } else {
                self.emit(statement)
            };
            for syntax in emitted {
                if is_empty_statement_tokens(&syntax) {
                    continue;
                }
                out.push(syntax);
            }

            reachable = !StructuredContinuation::always_transfers(statement);
            index += 1;
        }
        out
    }

    /// `T t = E; t.n += 1;` …：t 只在下一句里出现、一共两次，它就是 E 的名字。
    fn try_emit_through_temp(
        &self,
        statements: &[StructuredStatement],
        index: usize,
    ) -> Option<TokenStream> {
        if index + 1 >= statements.len() {
            return None;
        }
        let (temp_expr, value) = match &statements[index] {
            StructuredStatement::Semantic { statement, .. } => match &statement.kind {
                SemanticStatementKind::Assign { target, value }
                    if matches!(&target.kind, SemanticExpressionKind::Local { .. }) =>
                {
                    (target.clone(), value.clone())
                }
                _ => return None,
            },
            _ => return None,
        };
        let temp_id = local_id(&temp_expr)?;
        if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "Uninitialized")
            || self.mentions_count(temp_id) != 3
            || StructuredExpressionWalk::count_locals(&statements[index + 1])
                .get(&temp_id)
                .copied()
                .unwrap_or(0)
                != 2
            || !matches!(
                self.type_of(&temp_expr),
                TypeConstraint::ManagedReference { .. }
            )
        {
            return None;
        }

        let next = &statements[index + 1];
        let shape_ok = match next {
            StructuredStatement::If { condition, .. } => {
                CSharpNullConditional::null_test(condition, &|e| self.type_of(e))
                    .map(|(tested, not_null)| not_null && is_local(&tested, temp_id))
                    .unwrap_or(false)
            }
            StructuredStatement::Semantic { statement, .. } => match &statement.kind {
                SemanticStatementKind::Assign { target, .. } => {
                    Self::is_local_opt(Self::storage_root(Some(target)), temp_id)
                }
                SemanticStatementKind::Expression { value } => {
                    Self::is_local_opt(Self::storage_root(Some(value)), temp_id)
                }
                _ => false,
            },
            _ => false,
        };
        // 这一句可能不合要求、值还要照常再发一遍：体只能发一次（发体时登记局部的声明）。
        if !shape_ok
            || SemanticExpressionWalk::all(Some(&value))
                .iter()
                .any(|e| matches!(&e.kind, SemanticExpressionKind::Lambda { .. }))
        {
            return None;
        }

        let locals_snapshot = self.expressions.declared_locals_snapshot();
        let receiver = self.coerce(&value, &self.type_of(&temp_expr));
        let alias = if needs_no_paren(&receiver)
            && (receiver.tokens.len() == 1
                || receiver.tokens.first().map(|t| t.text.as_str()) == Some("new")
                || is_invocation_like(&receiver)
                || top_level_index(&receiver, &["."]).is_some()
                || receiver.tokens.last().map(|t| t.text.as_str()) == Some("]")
                || receiver.tokens.first().map(|t| t.text.as_str()) == Some("("))
        {
            receiver
        } else {
            parenthesize_if_needed(&receiver)
        };
        self.expressions.set_local_alias(temp_id, alias);
        let result = match next {
            StructuredStatement::If { .. } => match next {
                StructuredStatement::If {
                    condition,
                    then,
                    otherwise,
                    evidence,
                } => self.try_emit_null_conditional_call_parts(
                    condition,
                    then,
                    otherwise.as_deref(),
                    evidence,
                ),
                _ => None,
            },
            StructuredStatement::Semantic { statement, .. } => match &statement.kind {
                SemanticStatementKind::Assign { .. } => match statement.kind.clone() {
                    SemanticStatementKind::Assign { target, value } => {
                        let assign = SemanticStatement::new(
                            SemanticStatementKind::Assign { target, value },
                            statement.evidence.clone(),
                        );
                        self.try_emit_delegate_combine(&assign)
                            .or_else(|| self.try_emit_self_update(&assign))
                    }
                    _ => None,
                },
                SemanticStatementKind::Expression { value } => match &value.kind {
                    SemanticExpressionKind::Call { .. } => self.try_emit_accessor_update(value),
                    _ => None,
                },
                _ => None,
            },
            _ => None,
        };
        self.expressions.remove_local_alias(temp_id);
        if result.is_none() {
            self.expressions.restore_declared_locals(locals_snapshot);
        }
        result
    }

    fn is_local_opt(expr: Option<&Arc<SemanticExpression>>, id: i32) -> bool {
        expr.map(|e| is_local(e, id)).unwrap_or(false)
    }

    /// 一处存储最里面的那个值：字段、属性、下标一路往接收者走。
    pub(crate) fn storage_root(
        storage: Option<&Arc<SemanticExpression>>,
    ) -> Option<&Arc<SemanticExpression>> {
        let expr = storage?;
        match &expr.kind {
            SemanticExpressionKind::Field {
                receiver: Some(r), ..
            } => Self::storage_root(Some(r)),
            SemanticExpressionKind::Call {
                receiver: Some(r), ..
            } => Self::storage_root(Some(r)),
            SemanticExpressionKind::ArrayElement { array, .. } => Self::storage_root(Some(array)),
            _ => Some(expr),
        }
    }

    fn emit(&self, statement: &StructuredStatement) -> Vec<TokenStream> {
        match statement {
            StructuredStatement::Semantic { statement, .. } => self.emit_semantic_items(statement),
            StructuredStatement::Block { .. } => vec![self.emit_block(statement)],
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => self.emit_if_statements(condition, then, otherwise.as_deref(), evidence),
            StructuredStatement::While {
                condition, body, ..
            } => {
                let mut out = ts(&["while", "("]);
                extend_stream(&mut out, self.emit_condition(condition));
                out.token(")");
                extend_stream(&mut out, self.emit_block(body));
                vec![out]
            }
            StructuredStatement::DoWhile {
                body, condition, ..
            } => {
                let mut out = ts(&["do"]);
                extend_stream(&mut out, self.emit_block(body));
                out.token("while");
                out.token("(");
                extend_stream(&mut out, self.emit_condition(condition));
                extend_stream(&mut out, ts(&[")", ";"]));
                vec![out]
            }
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                evidence,
                extra_initializers,
                extra_iterators,
            } => self.emit_for(
                initializer,
                condition,
                iterator,
                body,
                evidence,
                extra_initializers,
                extra_iterators,
                false,
            ),
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                typed_item,
                ..
            } => vec![self.emit_for_each(item, collection, body, *typed_item)],
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                is_lock,
                ..
            } => vec![self.emit_using(resource, initializer, body, *is_lock)],
            StructuredStatement::Break { .. } => vec![ts(&["break", ";"])],
            StructuredStatement::Continue { .. } => vec![ts(&["continue", ";"])],
            StructuredStatement::Label { name, .. } => {
                let mut out = ts(&[&CSharpNames::identifier(Some(name), "label"), ":"]);
                extend_stream(&mut out, ts(&[";"]));
                vec![out]
            }
            StructuredStatement::Goto { target_label, .. } => vec![{
                let mut out = ts(&["goto"]);
                out.token(CSharpNames::identifier(Some(target_label), "label"));
                out.token(";");
                out
            }],
            StructuredStatement::GotoCase { case_value, .. } => match case_value {
                Some(case_label) => {
                    let mut out = ts(&["goto", "case"]);
                    extend_stream(&mut out, self.expressions.emit(case_label));
                    out.token(";");
                    vec![out]
                }
                None => vec![ts(&["goto", "default", ";"])],
            },
            StructuredStatement::Try { .. } => vec![self.emit_try(statement)],
            StructuredStatement::Switch { .. } => vec![self.emit_switch(statement)],
            _ => {
                // C# throws NotSupportedException($"不支持的结构化语句：{statement.GetType().Name}")
                panic!("不支持的结构化语句：{}", statement_variant_name(statement))
            }
        }
    }
}

pub(crate) fn statement_variant_name(statement: &StructuredStatement) -> &'static str {
    match statement {
        StructuredStatement::Semantic { .. } => "Semantic",
        StructuredStatement::Block { .. } => "Block",
        StructuredStatement::If { .. } => "If",
        StructuredStatement::While { .. } => "While",
        StructuredStatement::DoWhile { .. } => "DoWhile",
        StructuredStatement::For { .. } => "For",
        StructuredStatement::ForEach { .. } => "ForEach",
        StructuredStatement::Using { .. } => "Using",
        StructuredStatement::Break { .. } => "Break",
        StructuredStatement::Continue { .. } => "Continue",
        StructuredStatement::Label { .. } => "Label",
        StructuredStatement::Goto { .. } => "Goto",
        StructuredStatement::GotoCase { .. } => "GotoCase",
        StructuredStatement::SwitchCase { .. } => "SwitchCase",
        StructuredStatement::Switch { .. } => "Switch",
        StructuredStatement::Try { .. } => "Try",
    }
}

impl CSharpStatementEmitter {
    fn emit_try(&self, guarded: &StructuredStatement) -> TokenStream {
        let StructuredStatement::Try {
            body,
            handler,
            evidence,
            exception,
            catch_type,
            is_finally,
            catches,
            finally,
            ..
        } = guarded
        else {
            return ts(&[";"]);
        };
        // 支持一等多 catch / when 过滤器 / finally 组合（含旧单处理器形式与嵌套 try-catch-finally 合并）。
        if !catches.is_empty() || finally.is_some() {
            let mut out = ts(&["try"]);
            extend_stream(&mut out, self.emit_block(body));
            let all = StructuredStatement::try_all_catches(guarded);
            for clause in &all {
                extend_stream(&mut out, self.emit_catch_clause(clause));
            }
            if let Some(fin) = StructuredStatement::try_effective_finally(guarded) {
                out.token("finally");
                extend_stream(&mut out, self.emit_block_outside_catch(&fin));
            }
            return out;
        }

        if *is_finally {
            // ECMA-334 §13.11：`try { try { A } catch (...) { C } } finally { F }`
            // 等价于单个 `try { A } catch (...) { C } finally { F }`。
            if let Some(inner_try) = Self::single_try_catch(body) {
                if let StructuredStatement::Try {
                    body: inner_body, ..
                } = &inner_try
                {
                    let mut out = ts(&["try"]);
                    extend_stream(&mut out, self.emit_block(inner_body));
                    for clause in &StructuredStatement::try_all_catches(&inner_try) {
                        extend_stream(&mut out, self.emit_catch_clause(clause));
                    }
                    out.token("finally");
                    extend_stream(&mut out, self.emit_block_outside_catch(handler));
                    return out;
                }
            }
            let mut out = ts(&["try"]);
            extend_stream(&mut out, self.emit_block(body));
            out.token("finally");
            extend_stream(&mut out, self.emit_block_outside_catch(handler));
            return out;
        }

        let clause = CatchClause {
            body: handler.clone(),
            evidence: evidence.clone(),
            exception: exception.clone(),
            catch_type: catch_type.clone(),
            filter: None,
        };
        let mut out = ts(&["try"]);
        extend_stream(&mut out, self.emit_block(body));
        extend_stream(&mut out, self.emit_catch_clause(&clause));
        out
    }

    fn emit_block_outside_catch(&self, block: &StructuredStatement) -> TokenStream {
        let saved = self.catch_depth.get();
        self.catch_depth.set(0);
        let result = self.emit_block(block);
        self.catch_depth.set(saved);
        result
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

    fn try_emit_throw_helper(call: &SemanticExpression) -> Option<TokenStream> {
        let SemanticExpressionKind::Call {
            receiver: None,
            method: Some(method),
            ..
        } = &call.kind
        else {
            return None;
        };
        if method.declaring_type.namespace.as_ref() != "System"
            || method.declaring_type.name.as_ref() != "ThrowHelper"
        {
            return None;
        }
        let name = method.name.as_ref();
        if !name.starts_with("Throw") {
            return None;
        }
        let exception_type = match name {
            "ThrowArgumentOutOfRangeException" => "System.ArgumentOutOfRangeException",
            "ThrowArgumentNullException" => "System.ArgumentNullException",
            "ThrowArgumentException" | "ThrowInvalidTypeWithPointersNotSupported" => {
                "System.ArgumentException"
            }
            "ThrowIndexOutOfRangeException" => "System.IndexOutOfRangeException",
            "ThrowInvalidOperationException" => "System.InvalidOperationException",
            "ThrowNotSupportedException" => "System.NotSupportedException",
            "ThrowKeyNotFoundException" => "System.Collections.Generic.KeyNotFoundException",
            "ThrowFormatException" => "System.FormatException",
            "ThrowOverflowException" => "System.OverflowException",
            "ThrowUnauthorizedAccessException" => "System.UnauthorizedAccessException",
            _ => "System.Exception",
        };
        let mut out = ts(&["throw", "new"]);
        extend_stream(&mut out, token_stream_from_text(exception_type));
        out.token("(");
        out.token(")");
        out.token(";");
        Some(out)
    }

    fn resolve_catch_type_name(catch_type: &TypeConstraint) -> String {
        let system_exception = TypeKey::new("mscorlib.dll", "System", "Exception");
        let TypeConstraint::ManagedReference {
            ty: Some(key), ..
        } = catch_type
        else {
            return "Exception".to_string();
        };
        if ManagedArrayType::is_array_key(key)
            || (key.namespace.as_ref() == "System"
                && matches!(
                    key.name.as_ref(),
                    "Object" | "String" | "ValueType" | "Enum"
                ))
        {
            return "Exception".to_string();
        }
        if key.namespace.as_ref() == "System" && key.name.as_ref() == "Exception" {
            return "Exception".to_string();
        }
        if CSharpCoercion::type_hierarchy().is_some() {
            return if TypeKey::same_definition(key, &system_exception)
                || CSharpCoercion::type_hierarchy_answers(key, &system_exception) == Some(true)
            {
                CSharpTypeRenderer::render_name(catch_type)
            } else {
                "Exception".to_string()
            };
        }
        if key.name.as_ref() == "Exception" || key.name.ends_with("Exception") {
            CSharpTypeRenderer::render_name(catch_type)
        } else {
            "Exception".to_string()
        }
    }

    fn is_read_only_by_ref_source(&self, expression: &SemanticExpression) -> bool {
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        {
            if name.as_ref() == "abi.return_cast" && arguments.len() == 1 {
                return self.is_read_only_by_ref_source(&arguments[0]);
            }
        }
        if matches!(
            self.type_of(expression),
            TypeConstraint::ManagedByRef {
                direction: khymics_core::ir::ByRefDirection::In,
                ..
            }
        ) {
            return true;
        }
        if matches!(
            &expression.kind,
            SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Call { .. }
        ) && matches!(
            &expression.ty,
            TypeConstraint::ManagedByRef {
                direction: khymics_core::ir::ByRefDirection::In,
                ..
            }
        ) {
            return true;
        }
        if let SemanticExpressionKind::Field {
            is_static: false,
            receiver: Some(receiver),
            ..
        } = &expression.kind
        {
            if self.is_value_type_receiver(receiver) {
                return self.is_read_only_by_ref_source(receiver);
            }
        }
        false
    }

    fn is_value_type_receiver(&self, candidate: &SemanticExpression) -> bool {
        match self.type_of(candidate) {
            TypeConstraint::ManagedValue { ty: value_key, .. } => {
                CSharpCoercion::is_value_type(&value_key) != Some(false)
            }
            TypeConstraint::ManagedByRef {
                erased_reference: true,
                ..
            } => false,
            TypeConstraint::ManagedByRef {
                ty: Some(ref_key),
                direction,
                evidence,
                ..
            } => match CSharpCoercion::is_value_type(&ref_key) {
                Some(true) => true,
                Some(false) => false,
                None => {
                    CSharpCoercion::is_enum_type(&ref_key)
                        || (!ManagedArrayType::is_array_key(&ref_key)
                            && ref_key.full_name() != "System.String"
                            && ref_key.full_name() != "System.Object"
                            && (matches!(
                                direction,
                                khymics_core::ir::ByRefDirection::In
                            ) || matches!(
                                ManagedArrayType::constraint_of(&ref_key, &evidence),
                                TypeConstraint::Integer { .. }
                                    | TypeConstraint::Float { .. }
                                    | TypeConstraint::ManagedValue { .. }
                            )))
                }
            },
            TypeConstraint::ManagedByRef {
                ty: None,
                direction: khymics_core::ir::ByRefDirection::In,
                erased_reference: false,
                ..
            } => true,
            _ => false,
        }
    }

    fn emit_by_ref_return(
        &self,
        value: &SemanticExpression,
        by_ref_return: &TypeConstraint,
    ) -> TokenStream {
        let mut unwrapped = value.clone();
        while let SemanticExpressionKind::AddressOf { target } = &unwrapped.kind {
            unwrapped = (**target).clone();
        }
        let not_read_only = match by_ref_return {
            TypeConstraint::ManagedByRef { direction, .. }
                if !matches!(direction, khymics_core::ir::ByRefDirection::In) =>
            {
                !self.is_read_only_by_ref_source(&unwrapped)
            }
            _ => true,
        };
        if not_read_only {
            if let Some(variable) = self.expressions.try_emit_variable(&unwrapped) {
                let unwrapped_type = self.type_of(&unwrapped);
                let actual_name = if matches!(unwrapped_type, TypeConstraint::ManagedByRef { .. })
                {
                    CSharpTypeRenderer::render_by_ref_element_name(&unwrapped_type)
                } else {
                    Some(CSharpTypeRenderer::render_name(&unwrapped_type))
                };
                let expected_name = CSharpTypeRenderer::render_by_ref_element_name(by_ref_return);
                if expected_name.is_none() || actual_name == expected_name {
                    let mut out = ts(&["return", "ref"]);
                    extend_stream(&mut out, variable);
                    out.token(";");
                    return out;
                }
            }
        }
        ts(&[
            "throw",
            "Il2CppIntrinsics",
            ".",
            "Unknown",
            "<",
            "System",
            ".",
            "Exception",
            ">",
            "(",
            "\"无法按引用返回的表达式\"",
            ")",
            ";",
        ])
    }

    fn emit_catch_clause(&self, clause_model: &CatchClause) -> TokenStream {
        let added_catch_local = match &clause_model.exception {
            Some(caught) => {
                let id = local_id(caught);
                match id {
                    Some(id) => {
                        let before = self.expressions.declared_locals_snapshot();
                        self.expressions.add_declared_local(id);
                        !before.contains(&id)
                    }
                    None => false,
                }
            }
            None => false,
        };
        let mut filter: Option<TokenStream> = None;
        self.catch_depth.set(self.catch_depth.get() + 1);
        if let Some(filter_expr) = &clause_model.filter {
            let mut f = ts(&["when", "("]);
            extend_stream(&mut f, self.expressions.emit(filter_expr));
            f.token(")");
            filter = Some(f);
        }
        let body = self.emit_block(&clause_model.body);
        self.catch_depth.set(self.catch_depth.get() - 1);
        if added_catch_local {
            if let Some(caught) = &clause_model.exception {
                if let Some(id) = local_id(caught) {
                    self.expressions.remove_declared_local(id);
                }
            }
        }

        let mut out = TokenStream::new();
        out.token("catch");
        if let Some(caught) = &clause_model.exception {
            let ty = clause_model
                .catch_type
                .clone()
                .unwrap_or_else(|| caught.ty.clone());
            let written = Self::resolve_catch_type_name(&ty);
            out.token("(");
            extend_stream(&mut out, type_name_stream(&written));
            out.token(self.names.local(caught));
            out.token(")");
        } else if let Some(filtered) = &clause_model.catch_type {
            let written = Self::resolve_catch_type_name(filtered);
            if !matches!(written.as_str(), "Exception" | "System.Exception") {
                out.token("(");
                extend_stream(&mut out, type_name_stream(&written));
                out.token(")");
            }
        }
        if let Some(filter) = filter {
            extend_stream(&mut out, filter);
        }
        extend_stream(&mut out, body);
        out
    }

    fn single_try_catch(body: &StructuredStatement) -> Option<StructuredStatement> {
        let statements: &[StructuredStatement] = match body {
            StructuredStatement::Block { statements, .. } => statements,
            _ => return None,
        };
        let mut found: Option<StructuredStatement> = None;
        for statement in statements {
            if StructuredContinuation::is_invisible(statement) {
                continue;
            }
            if found.is_some() {
                return None;
            }
            match statement {
                StructuredStatement::Try {
                    is_finally: false, ..
                } => {
                    found = Some(statement.clone());
                }
                _ => return None,
            }
        }
        found
    }
}

/// C# `SyntaxFactory.ParseTypeName(written)` → the name's tokens (the sidecar
/// re-parses; a dotted name arrives as a single token exactly as written).
fn type_name_stream(written: &str) -> TokenStream {
    let mut stream = TokenStream::new();
    stream.token(written.to_string());
    stream
}

impl CSharpStatementEmitter {
    /// ABI 占位（caller-saved 被破坏、从未写入的 live-in）不是程序值。单独成句或写回局部
    /// 时直接丢掉，也不再预声明 `T x = default`。源码里没有这些寄存器账。
    fn emit_semantic_items(&self, statement: &SemanticStatement) -> Vec<TokenStream> {
        if let SemanticStatementKind::Expression { value } = &statement.kind {
            if CSharpExpressionEmitter::is_abi_placeholder(value) {
                return Vec::new();
            }
        }

        if Self::is_synthetic_noreturn_tail(statement) {
            return Vec::new();
        }

        if let SemanticStatementKind::Assign { target, value } = &statement.kind {
            if matches!(&target.kind, SemanticExpressionKind::Local { .. })
                && CSharpExpressionEmitter::is_abi_placeholder(value)
            {
                self.expressions
                    .trace_dropped_placeholder_assign(target, value);
                return Vec::new();
            }
        }

        if let SemanticStatementKind::Expression { value } = &statement.kind {
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &value.kind
            {
                if name.starts_with(Self::LOCAL_FUNCTION_PREFIX) && arguments.len() == 1 {
                    if matches!(&arguments[0].kind, SemanticExpressionKind::Lambda { .. }) {
                        let key = &name[Self::LOCAL_FUNCTION_PREFIX.len()..];
                        return vec![self.emit_local_function(
                            key,
                            &arguments[0],
                            value.ty.clone(),
                        )];
                    }
                }
            }
        }

        if let SemanticStatementKind::Expression { value } = &statement.kind {
            if StructuredCxxPersonality::is_end_catch(value)
                || StructuredCxxPersonality::is_begin_catch(value)
            {
                return Vec::new();
            }
        }

        // Nullable<T> 私有字段直接写…还原为公开赋值（避免 CS0122 / CS1061）。
        if let Some(rewritten) = self.try_rewrite_nullable_field_write(statement) {
            return rewritten;
        }

        // ECMA-334 §12.7.6 / CS1612：修改非变量值类型右值…（见 C# 注释）
        if let Some((receiver_decl, rewritten_statement, writeback)) =
            self.try_lift_value_type_receiver(statement)
        {
            let mut out = vec![receiver_decl, self.emit_semantic(&rewritten_statement)];
            if let Some(writeback) = writeback {
                out.push(writeback);
            }
            return out;
        }

        vec![self.emit_semantic(statement)]
    }

    fn try_rewrite_nullable_field_write(
        &self,
        statement: &SemanticStatement,
    ) -> Option<Vec<TokenStream>> {
        let (field, assign_value, assign_evidence) = match &statement.kind {
            SemanticStatementKind::Assign { target, value } => match &target.kind {
                SemanticExpressionKind::Field {
                    key,
                    receiver: Some(nullable_receiver),
                    is_static: false,
                } => {
                    if !CSharpTypeRenderer::is_nullable(&key.declaring_type)
                        || !Self::is_assignable_storage(nullable_receiver)
                    {
                        return None;
                    }
                    (target.clone(), value.clone(), statement.evidence.clone())
                }
                _ => return None,
            },
            _ => return None,
        };
        let (field_name, receiver) = match &field.kind {
            SemanticExpressionKind::Field {
                key,
                receiver: Some(r),
                ..
            } => (key.name.clone(), r.clone()),
            _ => return None,
        };

        if field_name.as_ref() == "hasValue" || field_name.as_ref() == "has_value" {
            let is_false = matches!(const_value(&assign_value), Some(ConstValue::Bool(false)))
                || SemanticConstants::try_int64(&assign_value) == Some(0);
            let is_true = matches!(const_value(&assign_value), Some(ConstValue::Bool(true)))
                || SemanticConstants::try_int64(&assign_value)
                    .map(|b| b != 0)
                    .unwrap_or(false)
                    && matches!(const_value(&assign_value), Some(_));
            if is_false {
                let rewritten = assign_statement(
                    receiver.clone(),
                    make_constant(ConstValue::Null, self.type_of(&receiver), &assign_evidence),
                    &assign_evidence,
                );
                return Some(vec![self.emit_semantic(&rewritten)]);
            }
            if is_true {
                let mut has_value = self.expressions.emit(&receiver);
                extend_stream(&mut has_value, ts(&[".", "HasValue"]));
                let inner_type = Self::nullable_inner_type(
                    &self.type_of(&receiver),
                    &field_declaring_type(&field),
                    &assign_evidence,
                );
                let mut assign = self.expressions.emit(&receiver);
                assign.token("=");
                extend_stream(&mut assign, ts(&["default", "("]));
                extend_stream(&mut assign, CSharpTypeRenderer::render_storage(&inner_type));
                extend_stream(&mut assign, ts(&[")", ";"]));
                let mut out = ts(&["if", "(", "!"]);
                extend_stream(&mut out, has_value);
                extend_stream(&mut out, ts(&[")"]));
                extend_stream(&mut out, wrap_block(&[assign]));
                return Some(vec![out]);
            }

            // 动态 bool 赋值 `n.hasValue = flag`: `if (!flag) { n = null; }`
            let cond_expr = self.emit_condition(&assign_value);
            let rewritten = assign_statement(
                receiver.clone(),
                make_constant(ConstValue::Null, self.type_of(&receiver), &assign_evidence),
                &assign_evidence,
            );
            let inner = self.emit_semantic(&rewritten);
            let mut out = ts(&["if", "(", "!"]);
            extend_stream(&mut out, parenthesize_if_needed(&cond_expr));
            // C# wraps the condition in ParenthesizedExpression once; the
            // `if (...)` parens are syntax, not a parenthesized node.
            extend_stream(&mut out, ts(&[")"]));
            extend_stream(&mut out, wrap_block(&[inner]));
            return Some(vec![out]);
        }

        if field_name.as_ref() == "value" {
            let rewritten = assign_statement(receiver, assign_value, &assign_evidence);
            return Some(vec![self.emit_semantic(&rewritten)]);
        }

        None
    }

    fn nullable_inner_type(
        nullable_type: &TypeConstraint,
        declaring: &TypeKey,
        evidence: &EvidenceSet,
    ) -> TypeConstraint {
        let key = match nullable_type {
            TypeConstraint::ManagedValue { ty, .. } => ty.clone(),
            TypeConstraint::ManagedReference { ty: Some(r), .. } => r.clone(),
            _ => declaring.clone(),
        };
        if key.generic_arguments.len() == 1 {
            return ManagedArrayType::constraint_of(&key.generic_arguments[0], evidence);
        }
        TypeConstraint::unknown(evidence.clone())
    }

    fn is_assignable_storage(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Field { .. }
            | SemanticExpressionKind::ArrayElement { .. } => true,
            SemanticExpressionKind::Parameter { index, .. } => *index >= 0,
            _ => false,
        }
    }

    fn try_lift_value_type_receiver(
        &self,
        statement: &SemanticStatement,
    ) -> Option<(TokenStream, SemanticStatement, Option<TokenStream>)> {
        // Setter call on a non-variable value-type receiver.
        if let SemanticStatementKind::Expression { value } = &statement.kind {
            if let SemanticExpressionKind::Call {
                method: Some(setter_method),
                receiver: Some(setter_receiver),
                arguments,
                dispatch,
                ..
            } = &value.kind
            {
                let is_setter_shape = CSharpNames::is_setter(&setter_method.name)
                    || CSharpNames::event_accessor(&setter_method.name, arguments.len()).is_some();
                // C# pattern also requires Dispatch != Base.
                let not_base = !matches!(
                    &value.kind,
                    SemanticExpressionKind::Call {
                        dispatch: khymics_core::ir::CallDispatch::Base,
                        ..
                    }
                );
                let _ = dispatch;
                if is_setter_shape
                    && not_base
                    && self.is_non_variable_value_type(
                        setter_receiver,
                        Some(&setter_method.declaring_type),
                    )
                {
                    let mut receiver_type = self.type_of(setter_receiver);
                    if matches!(
                        receiver_type,
                        TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
                    ) {
                        receiver_type = TypeConstraint::ManagedValue {
                            ty: setter_method.declaring_type.clone(),
                            evidence: setter_receiver.evidence.clone(),
                        };
                    }
                    let temp = self.names.allocate_synthetic_local(
                        &Self::preferred_receiver_temp_name(setter_receiver, &receiver_type),
                        &receiver_type,
                        &setter_receiver.evidence.clone(),
                    );
                    if let Some(id) = local_id(&temp) {
                        self.expressions.add_declared_local(id);
                    }
                    let decl = self.emit_temp_declaration(&temp, &receiver_type, setter_receiver);
                    let writeback =
                        self.try_build_writeback(setter_receiver, &temp, &statement.evidence);
                    let rewritten_value = with_call_receiver(value, temp.into());
                    let rewritten = expression_statement_semantic(
                        Arc::new(rewritten_value),
                        &statement.evidence,
                    );
                    return Some((decl, rewritten, writeback));
                }
            }
        }

        // Direct field write on a non-variable value-type receiver.
        if let SemanticStatementKind::Assign { target, value } = &statement.kind {
            if let SemanticExpressionKind::Field {
                key: field_key,
                receiver: Some(field_receiver),
                is_static: false,
            } = &target.kind
            {
                if self.is_non_variable_value_type(field_receiver, Some(&field_key.declaring_type))
                {
                    let mut receiver_type = self.type_of(field_receiver);
                    if matches!(
                        receiver_type,
                        TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
                    ) {
                        receiver_type = TypeConstraint::ManagedValue {
                            ty: field_key.declaring_type.clone(),
                            evidence: field_receiver.evidence.clone(),
                        };
                    }
                    // 直接修改非变量结构体字段：必须存在合法的写回目标…拒绝静默吞掉。
                    if !self.has_writeback_target(field_receiver) {
                        return None;
                    }
                    let temp = self.names.allocate_synthetic_local(
                        &Self::preferred_receiver_temp_name(field_receiver, &receiver_type),
                        &receiver_type,
                        &field_receiver.evidence.clone(),
                    );
                    if let Some(id) = local_id(&temp) {
                        self.expressions.add_declared_local(id);
                    }
                    let decl = self.emit_temp_declaration(&temp, &receiver_type, field_receiver);
                    let writeback =
                        self.try_build_writeback(field_receiver, &temp, &statement.evidence);
                    let rewritten_target = with_field_receiver(target, temp.into());
                    let rewritten = assign_statement(
                        Arc::new(rewritten_target),
                        value.clone(),
                        &statement.evidence,
                    );
                    return Some((decl, rewritten, writeback));
                }
            }
        }

        None
    }

    fn has_writeback_target(&self, receiver: &SemanticExpression) -> bool {
        if let SemanticExpressionKind::Field {
            key,
            receiver: Some(nullable_host),
            is_static: false,
        } = &receiver.kind
        {
            if key.name.as_ref() == "value"
                && CSharpTypeRenderer::is_nullable(&key.declaring_type)
                && Self::is_assignable_storage(nullable_host)
            {
                return true;
            }
        }
        if let SemanticExpressionKind::Call {
            method: Some(getter),
            receiver,
            arguments,
            ..
        } = &receiver.kind
        {
            if arguments.is_empty()
                && getter.name.starts_with("get_")
                && getter.name.len() > 4
                && (receiver.is_none()
                    || receiver
                        .as_ref()
                        .map(|r| Self::is_pure_writeback_host(r))
                        .unwrap_or(false))
            {
                if let Some(signatures) = &self.parameter_defaults {
                    let setter_key = MethodKey {
                        name: Arc::from(format!("set_{}", &getter.name[4..])),
                        ..getter.clone()
                    };
                    if signatures.try_get_return_type(&setter_key, 1).is_some() {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn try_build_writeback(
        &self,
        receiver: &SemanticExpression,
        temp: &SemanticExpression,
        evidence: &EvidenceSet,
    ) -> Option<TokenStream> {
        if let SemanticExpressionKind::Field {
            key,
            receiver: Some(nullable_host),
            is_static: false,
        } = &receiver.kind
        {
            if key.name.as_ref() == "value"
                && CSharpTypeRenderer::is_nullable(&key.declaring_type)
                && Self::is_assignable_storage(nullable_host)
            {
                let stmt =
                    assign_statement(nullable_host.clone(), Arc::new(temp.clone()), evidence);
                return Some(self.emit_semantic(&stmt));
            }
        }
        if let SemanticExpressionKind::Call {
            method: Some(getter),
            receiver: getter_receiver,
            arguments,
            dispatch,
            ..
        } = &receiver.kind
        {
            if arguments.is_empty()
                && getter.name.starts_with("get_")
                && getter.name.len() > 4
                && (getter_receiver.is_none()
                    || getter_receiver
                        .as_ref()
                        .map(|r| Self::is_pure_writeback_host(r))
                        .unwrap_or(false))
            {
                if let Some(signatures) = &self.parameter_defaults {
                    let setter_key = MethodKey {
                        name: Arc::from(format!("set_{}", &getter.name[4..])),
                        ..getter.clone()
                    };
                    if signatures.try_get_return_type(&setter_key, 1).is_some() {
                        // C# builds a SemanticExpression.Call(setterKey, …, [temp],
                        // dispatch, ManagedValue(Void), evidence, [temp.Type])
                        let call = SemanticExpression::new(
                            SemanticExpressionKind::Call {
                                method: Some(setter_key.clone()),
                                display_name: setter_key.name.clone(),
                                receiver: getter_receiver.clone(),
                                arguments: Arc::from(vec![temp.clone()]),
                                dispatch: dispatch.clone(),
                                parameter_types: Arc::from(vec![temp.ty.clone()]),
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
                            TypeConstraint::ManagedValue {
                                ty: TypeKey::new("mscorlib.dll", "System", "Void"),
                                evidence: evidence.clone(),
                            },
                            evidence.clone(),
                        );
                        let stmt = expression_statement_semantic(Arc::new(call), evidence);
                        return Some(self.emit_semantic(&stmt));
                    }
                }
            }
        }
        None
    }

    fn is_pure_writeback_host(host: &SemanticExpression) -> bool {
        match &host.kind {
            SemanticExpressionKind::Parameter { .. } | SemanticExpressionKind::Local { .. } => true,
            SemanticExpressionKind::Field {
                is_static: true, ..
            } => true,
            SemanticExpressionKind::Field {
                is_static: false,
                receiver: Some(inner),
                ..
            } => Self::is_pure_writeback_host(inner),
            _ => false,
        }
    }

    fn emit_temp_declaration(
        &self,
        temp: &SemanticExpression,
        receiver_type: &TypeConstraint,
        initializer: &SemanticExpression,
    ) -> TokenStream {
        let mut out = TokenStream::new();
        if matches!(
            receiver_type,
            TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
        ) {
            out.token("var");
        } else {
            extend_stream(&mut out, CSharpTypeRenderer::render_storage(receiver_type));
        }
        out.token(self.names.local(temp));
        out.token("=");
        extend_stream(&mut out, self.expressions.emit(initializer));
        out.token(";");
        out
    }

    fn is_non_variable_value_type(
        &self,
        expression: &SemanticExpression,
        declaring_type: Option<&TypeKey>,
    ) -> bool {
        let is_non_variable = match &expression.kind {
            SemanticExpressionKind::Call { .. } => {
                !matches!(expression.ty, TypeConstraint::ManagedByRef { .. })
                    && CSharpExpressionEmitter::try_by_ref_call_value_type(expression).is_none()
            }
            SemanticExpressionKind::NewObject { .. } => true,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                name.as_ref() == "ssa.select" || name.as_ref() == "cselect"
            }
            SemanticExpressionKind::Field {
                key,
                is_static: false,
                ..
            } if key.name.as_ref() == "value"
                && CSharpTypeRenderer::is_nullable(&key.declaring_type) =>
            {
                true
            }
            SemanticExpressionKind::Field {
                is_static: false,
                receiver: Some(inner),
                ..
            } => self.is_non_variable_value_type(inner, None),
            _ => false,
        };
        if !is_non_variable {
            return false;
        }
        let receiver_type = self.type_of(expression);
        if let TypeConstraint::ManagedValue { ty: value_key, .. } = &receiver_type {
            return CSharpCoercion::is_value_type(value_key) != Some(false)
                && !self
                    .enums
                    .as_ref()
                    .map(|e| e.is_enum(value_key))
                    .unwrap_or(false);
        }
        if let TypeConstraint::ManagedReference {
            ty: Some(ref_key), ..
        } = &receiver_type
        {
            return CSharpCoercion::is_value_type(ref_key) == Some(true)
                && !self
                    .enums
                    .as_ref()
                    .map(|e| e.is_enum(ref_key))
                    .unwrap_or(false);
        }
        if let Some(declared) = declaring_type {
            return CSharpCoercion::is_value_type(declared) == Some(true)
                && !self
                    .enums
                    .as_ref()
                    .map(|e| e.is_enum(declared))
                    .unwrap_or(false);
        }
        false
    }

    fn preferred_receiver_temp_name(receiver: &SemanticExpression, ty: &TypeConstraint) -> String {
        fn lower_first(name: &str) -> String {
            if name.is_empty() {
                return "value".to_string();
            }
            let first = name.chars().next().unwrap();
            let mut out: String = first.to_lowercase().collect();
            out.push_str(&name[first.len_utf8()..]);
            out
        }
        if let SemanticExpressionKind::Call {
            method: Some(m), ..
        } = &receiver.kind
        {
            let method_name = m.name.as_ref();
            if let Some(rest) = method_name.strip_prefix("get_") {
                if !rest.is_empty() {
                    return lower_first(rest);
                }
            }
            if !method_name.is_empty() {
                return lower_first(method_name);
            }
        }
        if let SemanticExpressionKind::Field { key, .. } = &receiver.kind {
            if !key.name.is_empty() {
                return lower_first(&key.name);
            }
        }
        if let TypeConstraint::ManagedValue { ty, .. } = ty {
            if !ty.name.is_empty() {
                let tick = ty.name.find('`').unwrap_or(ty.name.len());
                let stem = &ty.name[..tick];
                let stem = match stem.rfind('+') {
                    Some(plus) if plus + 1 < stem.len() => &stem[plus + 1..],
                    _ => stem,
                };
                return lower_first(stem);
            }
        }
        "value".to_string()
    }
}

fn field_declaring_type(field_expr: &Arc<SemanticExpression>) -> TypeKey {
    match &field_expr.kind {
        SemanticExpressionKind::Field { key, .. } => key.declaring_type.clone(),
        _ => TypeKey::default(),
    }
}

impl CSharpStatementEmitter {
    /// `display.<M>g__Name|k_0` 折回来的局部函数：签名来自闭包方法（返回类型、
    /// 形参名与类型），体与带块图的 lambda 同一条路。
    fn emit_local_function(
        &self,
        name: &str,
        body: &SemanticExpression,
        declared_return_type: TypeConstraint,
    ) -> TokenStream {
        let (parameters, body_statements, graph, structured_body, type_parameters) =
            match &body.kind {
                SemanticExpressionKind::Lambda {
                    parameters,
                    body,
                    graph,
                    structured_body,
                    type_parameters,
                    ..
                } => (
                    parameters.clone(),
                    body.clone(),
                    graph.clone(),
                    structured_body.clone(),
                    type_parameters.clone(),
                ),
                _ => return ts(&[";"]),
            };
        let return_type: Option<TypeConstraint> =
            if matches!(declared_return_type, TypeConstraint::Unknown { .. }) {
                graph.as_ref().map(|g| g.return_type.clone())
            } else {
                Some(declared_return_type)
            };
        // 返回类型没定（Unknown / 没名字的引用）且体里没有带值的 return：就是 void。
        let returns_value = body_statements
            .iter()
            .any(|s| matches!(&s.kind, SemanticStatementKind::Return { value: Some(_) }));

        let mut return_syntax = TokenStream::new();
        let is_voidish = match &return_type {
            None => true,
            Some(t) => {
                matches!(
                    t,
                    TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
                ) || (matches!(t, TypeConstraint::ManagedReference { ty: None, .. })
                    && !returns_value)
                    || (matches!(
                        t,
                        TypeConstraint::ManagedReference { ty: Some(k), .. } if k.name.as_ref() == "Object"
                    ) && !returns_value)
            }
        };
        if let Some(rt) = &return_type {
            if let TypeConstraint::ManagedByRef {
                ty: Some(ref_key),
                evidence,
                direction,
                ..
            } = rt
            {
                let referent = TypeConstraint::ManagedValue {
                    ty: ref_key.clone(),
                    evidence: evidence.clone(),
                };
                return_syntax.token("ref");
                if matches!(direction, khymics_core::ir::ByRefDirection::In) {
                    return_syntax.token("readonly");
                }
                extend_stream(
                    &mut return_syntax,
                    CSharpTypeRenderer::render_storage(&referent),
                );
            } else if is_voidish {
                return_syntax.token("void");
            } else {
                // 返回类型位置 void 是合法的，不能走 RenderStorage（那会把 void 写成 object）。
                extend_stream(&mut return_syntax, CSharpTypeRenderer::render(rt));
            }
        } else {
            return_syntax.token("void");
        }

        let _scope = self.names.enter_parameters(&parameters);
        let mut param_list = ts(&["("]);
        for (i, parameter) in parameters.iter().enumerate() {
            if i > 0 {
                param_list.token(",");
            }
            if let TypeConstraint::ManagedByRef {
                ty: ref_key,
                evidence,
                direction,
                ..
            } = &parameter.ty
            {
                let referent = match ref_key {
                    Some(k) => TypeConstraint::ManagedValue {
                        ty: k.clone(),
                        evidence: evidence.clone(),
                    },
                    None => TypeConstraint::unknown(evidence.clone()),
                };
                param_list.token(match direction {
                    khymics_core::ir::ByRefDirection::Out => "out",
                    khymics_core::ir::ByRefDirection::In => "in",
                    _ => "ref",
                });
                extend_stream(
                    &mut param_list,
                    CSharpTypeRenderer::render_storage(&referent),
                );
                param_list.token(self.names.parameter(parameter));
            } else {
                extend_stream(
                    &mut param_list,
                    CSharpTypeRenderer::render_storage(&parameter.ty),
                );
                param_list.token(self.names.parameter(parameter));
            }
            // C# Parameter(identifier).WithType(...).AddModifiers(token): the
            // modifier token above precedes the type token stream; token text
            // is identical either way after re-parse.
        }
        param_list.token(")");

        // 若体里含本层 await 且返回类型是 Task<T>/…，体里的 return 语句需按解包后的 T 做转换。
        // C# 读 `body.StructuredBody`（`StructuredExpressionWalk.All` 找 Await）；结构化体
        // 尚未挂上时回退扫直线语句与块图（不进入嵌套 lambda）。
        let has_own_await = match structured_body.as_deref() {
            Some(structured) => super::csharp_emitter::CSharpEmitter::awaits_in_body(structured),
            None => {
                body_statements
                    .iter()
                    .flat_map(|s| SemanticExpressionWalk::roots(s))
                    .any(|root| expression_has_own_await(&root))
                    || graph.as_ref().is_some_and(|g| {
                        g.blocks.iter().any(|b| {
                            b.statements
                                .iter()
                                .flat_map(|s| SemanticExpressionWalk::roots(s))
                                .any(|root| expression_has_own_await(&root))
                        })
                    })
            }
        };
        let effective_return = if has_own_await {
            return_type
                .as_ref()
                .and_then(|rt| {
                    super::csharp_emitter::CSharpEmitter::unwrap_task_return_type(rt, None)
                })
                .or_else(|| return_type.clone())
        } else {
            return_type.clone()
        };
        // C# `body.StructuredBody is { } structured ? EmitLambdaBlock(structured, effectiveReturn)
        // : StraightBody(body)`。
        let block = match structured_body.as_deref() {
            Some(structured) => self.emit_lambda_block(structured, effective_return),
            None => self.straight_body(body),
        };

        let mut out = TokenStream::new();
        // 体里有本层的 await 就是 async 局部函数（不进嵌套的 lambda / 局部函数）。
        let is_async = match structured_body.as_deref() {
            Some(structured) => super::csharp_emitter::CSharpEmitter::awaits_in_body(structured),
            None => has_own_await,
        };
        if is_async {
            out.token("async");
        }
        extend_stream(&mut out, return_syntax);
        out.token(CSharpNames::method_identifier(Some(name), "LocalFunction"));
        if !type_parameters.is_empty() {
            out.token("<");
            for (i, tp) in type_parameters.iter().enumerate() {
                if i > 0 {
                    out.token(",");
                }
                out.token(tp.to_string());
            }
            out.token(">");
        }
        extend_stream(&mut out, param_list);
        extend_stream(&mut out, block);
        out
    }

    /// 块以 noreturn 调用收尾时…源码里没有这句，调用本身就是终点。
    fn is_synthetic_noreturn_tail(statement: &SemanticStatement) -> bool {
        SyntheticNoreturn::is_terminator(statement)
    }

    fn emit_semantic(&self, statement: &SemanticStatement) -> TokenStream {
        match &statement.kind {
            SemanticStatementKind::Assign { .. } => self.emit_assign(statement),
            SemanticStatementKind::Expression { value } => {
                if is_intrinsic_named(value, "yield.return") {
                    let yielded = intrinsic_first_arg(value);
                    let mut out = ts(&["yield", "return"]);
                    if let Some(y) = yielded {
                        extend_stream(&mut out, self.yielded_value(&y));
                    }
                    out.token(";");
                    out
                } else if is_intrinsic_named(value, "yield.break") {
                    ts(&["yield", "break", ";"])
                } else {
                    self.emit_value_expression(value)
                }
            }
            SemanticStatementKind::Return { value } => match value {
                Some(v) if is_intrinsic_named(v, "yield.break") => ts(&["yield", "break", ";"]),
                Some(v) if is_intrinsic_named(v, "yield.return") => {
                    let yielded = intrinsic_first_arg(v);
                    let mut out = ts(&["yield", "return"]);
                    if let Some(y) = yielded {
                        extend_stream(&mut out, self.yielded_value(&y));
                    }
                    out.token(";");
                    out
                }
                None => ts(&["return", ";"]),
                Some(v) => {
                    // 按引用返回的方法返回的是一处存储…`return ref x;`。
                    let by_ref_return = self.return_type.borrow().clone();
                    if matches!(
                        by_ref_return.as_ref(),
                        Some(TypeConstraint::ManagedByRef { .. })
                    ) {
                        return self.emit_by_ref_return(
                            v,
                            by_ref_return.as_ref().unwrap(),
                        );
                    }
                    let mut out = ts(&["return"]);
                    if let Some(declared) = by_ref_return {
                        extend_stream(&mut out, self.coerce(v, &declared));
                    } else {
                        extend_stream(&mut out, self.expressions.emit(v));
                    }
                    out.token(";");
                    out
                }
            },
            SemanticStatementKind::Throw {
                value,
                is_rethrow: true,
                ..
            } if self.catch_depth.get() > 0 => ts(&["throw", ";"]),
            SemanticStatementKind::Throw { value, .. } => {
                let mut out = ts(&["throw"]);
                extend_stream(&mut out, self.expressions.emit(value));
                out.token(";");
                out
            }
            SemanticStatementKind::MemoryFence { .. } => {
                let mut out = ts(&["System.Threading.Thread", ".", "MemoryBarrier", "(", ")"]);
                out.token(";");
                out
            }
            SemanticStatementKind::StoreIntrinsic {
                name, arguments, ..
            } => {
                let mut out = self.emit_intrinsic_void(name, arguments, Some(&statement.evidence));
                out.token(";");
                out
            }
            SemanticStatementKind::Branch { target_block } => {
                ts(&["goto", &format!("B{target_block}"), ";"])
            }
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => {
                let mut out = ts(&["if", "("]);
                extend_stream(&mut out, self.emit_condition(condition));
                extend_stream(
                    &mut out,
                    ts(&[
                        ")",
                        "goto",
                        &format!("B{true_block}"),
                        ";",
                        "else",
                        "goto",
                        &format!("B{false_block}"),
                        ";",
                    ]),
                );
                out
            }
            SemanticStatementKind::IndirectBranch { .. } => {
                // C# throws by constructing the ThrowStatement with an
                // InvalidOperationException object creation ("未解析的间接分支").
                let mut out = ts(&["throw", "new", "System.InvalidOperationException", "("]);
                out.token("\"未解析的间接分支\"");
                extend_stream(&mut out, ts(&[")", ";"]));
                out
            }
        }
    }
}

/// 表达式自己（不进入嵌套 lambda）有没有 `await`。
fn expression_has_own_await(expression: &SemanticExpression) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Await { .. } => true,
        SemanticExpressionKind::Lambda { .. } => false,
        _ => SemanticExpressionWalk::children(expression)
            .iter()
            .any(|child| expression_has_own_await(child)),
    }
}

fn is_intrinsic_named(expr: &SemanticExpression, name: &str) -> bool {
    matches!(&expr.kind, SemanticExpressionKind::RuntimeIntrinsic { name: n, .. } if n.as_ref() == name)
}

fn intrinsic_first_arg(expr: &SemanticExpression) -> Option<SemanticExpression> {
    match &expr.kind {
        SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => arguments.first().cloned(),
        _ => None,
    }
}

impl CSharpStatementEmitter {
    fn emit_assign(&self, statement: &SemanticStatement) -> TokenStream {
        let (target, value) = match &statement.kind {
            SemanticStatementKind::Assign { target, value } => (target.clone(), value.clone()),
            _ => return ts(&[";"]),
        };

        // 常量不是左值。
        if matches!(&target.kind, SemanticExpressionKind::Constant { .. }) {
            if matches!(&value.kind, SemanticExpressionKind::Call { .. }) {
                let mut out = self.expressions.emit(&value);
                out.token(";");
                return out;
            }
            return ts(&[";"]);
        }

        // void 虚调用被收成 ssa.select 时…写成 if/else。
        if let Some(selected) = self.try_emit_void_select(&value) {
            return selected;
        }

        // Span<T> / ReadOnlySpan<T> 的私有只读字段 _length 不可写入，直接跳过。
        if let SemanticExpressionKind::Field {
            key: field_key,
            is_static: false,
            receiver: Some(_),
        } = &target.kind
        {
            if field_key.name.as_ref() == "_length"
                && CSharpExpressionEmitter::is_span_type(&field_key.declaring_type)
            {
                return ts(&[";"]);
            }
        }

        // ArrayElement on a managed/native array.
        if let SemanticExpressionKind::ArrayElement { array, .. } = &target.kind {
            let managed = ManagedArrayType::is_array(&self.type_of(array))
                || ManagedArrayType::is_array(&array.ty)
                || ArrayAddressing::is_native_array_value(&self.type_of(array))
                || ArrayAddressing::is_native_array_value(&array.ty)
                || CSharpExpressionEmitter::is_span_value(&self.type_of(array))
                || CSharpExpressionEmitter::is_span_value(&array.ty);
            if managed {
                let assign = assign_statement(target.clone(), value.clone(), &statement.evidence);
                if let Some(step) = self.try_emit_self_update(&assign) {
                    return step;
                }
                let mut out = self.expressions.emit(&target);
                out.token("=");
                extend_stream(&mut out, self.coerce(&value, &self.type_of(&target)));
                out.token(";");
                return out;
            }
        }
        if let SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            extra_indices,
        } = &target.kind
        {
            let written = self.expressions.emit(&target);
            // written is ElementAccess or PointerIndirection (`*p` starts with `*`)
            let is_slot = written.tokens.last().map(|t| t.text.as_str()) == Some("]")
                || written.tokens.first().map(|t| t.text.as_str()) == Some("*");
            if is_slot {
                let mut out = written;
                out.token("=");
                extend_stream(&mut out, self.coerce(&value, &self.type_of(&target)));
                out.token(";");
                return out;
            }
            let _ = extra_indices;
            let mut args: Vec<SemanticExpression> = vec![(**array).clone(), (**index).clone()];
            if let Some(trailing) = second {
                args.push((**trailing).clone());
            }
            args.push((*value).clone());
            let mut out = self.emit_intrinsic_void("array.set", &args, None);
            out.token(";");
            return out;
        }

        // 写 CLR 基元值类型的 `m_value` 就是给该存储整体赋值。
        if let SemanticExpressionKind::Field {
            key: field_key,
            receiver: Some(primitive_storage),
            ..
        } = &target.kind
        {
            if field_key.name.as_ref() == "m_value"
                && Self::is_clr_primitive_struct(&field_key.declaring_type)
            {
                let storage_type = self.type_of(primitive_storage);
                let mut out = self.expressions.emit_storage(primitive_storage);
                out.token("=");
                extend_stream(&mut out, self.coerce(&value, &storage_type));
                out.token(";");
                return out;
            }
        }

        // 写枚举的 value__ 就是给这颗枚举整体赋值…
        if let SemanticExpressionKind::Field {
            key: field_key,
            receiver: Some(enum_storage),
            ..
        } = &target.kind
        {
            if self.expressions.is_enum_value_field(&target) {
                let underlying = if let TypeConstraint::Integer { .. } = &target.ty {
                    target.ty.clone()
                } else {
                    TypeConstraint::Integer {
                        width: 32,
                        signedness: Signedness::Signed,
                        evidence: target.evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    }
                };
                let enum_type = TypeConstraint::Enum {
                    ty: field_key.declaring_type.clone(),
                    underlying: Box::new(underlying),
                    evidence: target.evidence.clone(),
                };
                let written = self.coerce(&value, &enum_type);
                let needs_cast = written.tokens.len() == 1
                    && is_numeric_literal_token(&written.tokens[0].text)
                    && !is_zero_numeric_token(&written.tokens[0].text);
                let mut out = self.expressions.emit_storage(enum_storage);
                out.token("=");
                if needs_cast {
                    // C# `CastExpression(RenderStorage(enumType), written)`
                    extend_stream(&mut out, ts(&["("]));
                    extend_stream(&mut out, CSharpTypeRenderer::render_storage(&enum_type));
                    extend_stream(&mut out, ts(&[")"]));
                    extend_stream(&mut out, written);
                } else {
                    extend_stream(&mut out, written);
                }
                out.token(";");
                return out;
            }
        }

        if let SemanticExpressionKind::Field {
            key: field_key,
            receiver,
            ..
        } = &target.kind
        {
            if !CSharpExpressionEmitter::can_emit_field_directly(&target) {
                let mut args: Vec<SemanticExpression> = Vec::new();
                if let Some(r) = receiver {
                    args.push((**r).clone());
                }
                args.push((*value).clone());
                let mut out = self.emit_intrinsic_void(
                    &format!("field.set:{}", field_key_name(field_key)),
                    &args,
                    None,
                );
                out.token(";");
                return out;
            }
        }

        // ref 局部：`ref T x = ref M();` / `ref readonly T x = ref M();`。
        if let SemanticExpressionKind::Local { .. } = &target.kind {
            if RefLocalBinding::is_ref_local(&target)
                && matches!(&value.kind, SemanticExpressionKind::Call { .. })
            {
                let mut reference = ts(&["ref"]);
                extend_stream(&mut reference, self.expressions.emit(&value));
                if self.expressions.declares(&target) {
                    let mut out = ts(&["ref"]);
                    if let TypeConstraint::ManagedByRef { direction, .. } = &target.ty {
                        if matches!(direction, khymics_core::ir::ByRefDirection::In) {
                            out.token("readonly");
                        }
                        extend_stream(
                            &mut out,
                            CSharpTypeRenderer::render_by_ref_element(&target.ty),
                        );
                    } else {
                        extend_stream(&mut out, CSharpTypeRenderer::render_storage(&target.ty));
                    }
                    out.token(self.names.local(&target));
                    extend_stream(&mut out, ts(&["="]));
                    extend_stream(&mut out, reference);
                    out.token(";");
                    return out;
                }
                let mut out = ts_string(&self.names.local(&target));
                out.token("=");
                extend_stream(&mut out, reference);
                out.token(";");
                return out;
            }
        }

        if let SemanticExpressionKind::Local { .. } = &target.kind {
            if self.expressions.declares(&target) {
                let declared = self.type_of(&target);
                let mut out = TokenStream::new();
                extend_stream(&mut out, CSharpTypeRenderer::render_storage(&declared));
                out.token(self.names.local(&target));
                let is_uninitialized = matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "Uninitialized");
                if !is_uninitialized {
                    out.token("=");
                    extend_stream(&mut out, self.coerce(&value, &declared));
                }
                out.token(";");
                return out;
            }
        }

        // `x = Uninitialized()` 只是 φ 的占位…
        if matches!(&target.kind, SemanticExpressionKind::Local { .. })
            && matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "Uninitialized")
        {
            return ts(&[";"]);
        }

        if let Some(subscription) = self.try_emit_delegate_combine(statement) {
            return subscription;
        }

        if let Some(compact) = self.try_emit_self_update(statement) {
            return compact;
        }

        let mut out = self.expressions.emit_storage(&target);
        out.token("=");
        let target_type = self.type_of(&target);
        extend_stream(&mut out, self.coerce(&value, &target_type));
        out.token(";");
        out
    }

    /// 委托字段的订阅：`f = (D)Delegate.Combine(f, x)` 是 `f += x`…
    fn try_emit_delegate_combine(&self, statement: &SemanticStatement) -> Option<TokenStream> {
        let (target, mut value) = match &statement.kind {
            SemanticStatementKind::Assign { target, value } => (target.clone(), value.clone()),
            _ => return None,
        };
        if !matches!(&target.kind, SemanticExpressionKind::Field { .. }) {
            return None;
        }
        while let SemanticExpressionKind::Unary { operator, operand } = &value.kind {
            if matches!(operator.as_ref(), "cast" | "as" | "float_convert") {
                value = (**operand).clone().into();
            } else {
                break;
            }
        }
        if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. } if name.as_ref() == "abi.return_cast" && arguments.len() == 1)
        {
            if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &value.kind {
                value = arguments[0].clone().into();
            }
        }
        let (method_name, current, handler) = match &value.kind {
            SemanticExpressionKind::Call {
                method: Some(m),
                arguments,
                ..
            } if (m.name.as_ref() == "Combine" || m.name.as_ref() == "Remove")
                && m.declaring_type.name.as_ref() == "Delegate"
                && m.declaring_type.namespace.as_ref() == "System"
                && arguments.len() == 2 =>
            {
                (m.name.clone(), arguments[0].clone(), arguments[1].clone())
            }
            _ => return None,
        };
        let mut first = current;
        while let SemanticExpressionKind::Unary { operator, operand } = &first.kind {
            if matches!(operator.as_ref(), "cast" | "as") {
                first = (**operand).clone();
            } else {
                break;
            }
        }
        if !Self::same_storage(&first, &target) {
            return None;
        }
        let mut out = self.expressions.emit(&target);
        out.token(if method_name.as_ref() == "Combine" {
            "+="
        } else {
            "-="
        });
        let target_type = self.type_of(&target);
        extend_stream(&mut out, self.coerce(&handler, &target_type));
        out.token(";");
        Some(out)
    }
}

fn is_numeric_literal_token(text: &str) -> bool {
    // Roslyn NumericLiteralExpression tokens as emitted by the expression
    // emitter are single token texts starting with a digit (or `0x`).
    text.chars()
        .next()
        .map(|c| c.is_ascii_digit())
        .unwrap_or(false)
}

fn is_zero_numeric_token(text: &str) -> bool {
    matches!(
        text,
        "0" | "0L" | "0U" | "0UL" | "0l" | "0u" | "0ul" | "0f" | "0.0"
    )
}

fn field_key_name(key: &khymics_core::model::FieldKey) -> String {
    // C# `$"field.set:{field.Key}"` uses FieldKey.ToString(); the Rust key's
    // Display is the equivalent rendering.
    format!("{key}")
}

impl CSharpStatementEmitter {
    /// `i = i + 1` 写回 `i++`、`i = i + n` 写回 `i += n`。…
    fn try_emit_self_update(&self, statement: &SemanticStatement) -> Option<TokenStream> {
        let (target, assign_value) = match &statement.kind {
            SemanticStatementKind::Assign { target, value } => (target.clone(), value.clone()),
            _ => return None,
        };
        // 形参（含 ref / out 形参）也是存储；`this` 不是。
        let target_ok = match &target.kind {
            SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Field { .. }
            | SemanticExpressionKind::ArrayElement { .. }
            | SemanticExpressionKind::Call { .. } => true,
            SemanticExpressionKind::Parameter { index, name } => {
                *index >= 0 && name.as_ref() != "this"
            }
            _ => false,
        };
        if !target_ok {
            return None;
        }

        if let Some(stepped) = self.try_emit_operator_step(statement) {
            return Some(stepped);
        }

        if let Some(appended) = self.try_emit_string_append(statement) {
            return Some(appended);
        }

        let target_type = self.type_of(&target);
        let stored = CSharpTypeRenderer::render_name(&target_type);
        let peeled_binary = Self::peel_for_self_update(&assign_value, &stored);
        // C# `binary.Type`: the type of the peeled binary node itself.
        let binary_type = peeled_binary.ty.clone();
        let binary = match &peeled_binary.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => (operator.clone(), left.clone(), right.clone()),
            _ => return None,
        };
        let (binary_operator, binary_left, binary_right) = binary;
        let computed_source = if matches!(
            binary_type,
            TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
        ) {
            target_type.clone()
        } else {
            binary_type
        };
        let computed = CSharpTypeRenderer::render_name(&computed_source);
        let user_storage = Self::is_user_value_storage(&target_type, self.enums.as_deref());

        // 结果比存储宽是常态…（见 C# 注释）
        let enum_storage = self.enum_underlying(&target_type);
        let stored_width = match &enum_storage {
            Some(underlying) => CSharpTypeRenderer::render_name(underlying),
            None => stored.clone(),
        };
        if stored != computed
            && stored_width != computed
            && !Self::is_widening(&stored_width, &computed)
            && !(user_storage && CSharpCoercion::is_numeric_name(&computed))
        {
            return None;
        }

        let mut operation = Self::compound_operator(&binary_operator);
        // `>>u`（无符号逻辑右移）在有符号目标上不可写回…
        if binary_operator.as_ref() == ">>u"
            && matches!(&target_type, TypeConstraint::Integer { signedness, .. } if !matches!(signedness, Signedness::Unsigned))
        {
            return None;
        }

        // float 精度在 double 上计算后再截回 float：不能折叠。
        if stored == "float" && computed == "double" {
            return None;
        }

        // 64 位右移/除法/取模折进 32 位复合赋值会改语义…
        if matches!(operation.as_str(), ">>" | "/" | "%")
            && matches!(computed.as_str(), "long" | "ulong")
            && matches!(
                stored_width.as_str(),
                "int" | "uint" | "short" | "ushort" | "sbyte" | "byte" | "char"
            )
        {
            return None;
        }

        let peeled_left = Self::peel_for_self_update(&binary_left, &stored);
        let peeled_right = Self::peel_for_self_update(&binary_right, &stored);
        let operand: Option<SemanticExpression> = match operation.as_str() {
            "+" | "-" | "*" | "/" | "%" | "&" | "|" | "^" | "<<" | ">>"
                if Self::same_storage(&peeled_left, &target) =>
            {
                Some((*binary_right).clone())
            }
            // 加法与位运算的两个操作数编译器摆成什么顺序都有，减法与移位不能交换。
            "+" | "*" | "&" | "|" | "^"
                if Self::same_storage(&peeled_right, &target)
                    && Self::leaves_storage_alone(&binary_left, &target) =>
            {
                Some((*binary_left).clone())
            }
            _ => None,
        };
        let mut operand = operand?;

        // 不对右操作数剥离截断/强转…仅允许剥离与存储同宽或加宽的寄存器扩展。
        operand = Self::peel_widening_integer_conversion(&operand, &stored);

        // 枚举上能写复合赋值的只有 &、|、^ …和 +、-（另一侧是底层整数）。
        if enum_storage.is_some() && !matches!(operation.as_str(), "&" | "|" | "^" | "+" | "-") {
            return None;
        }

        // 移位计数在 C# 里总是 int…字面量改写成 int。
        if matches!(operation.as_str(), "<<" | ">>") {
            if user_storage {
                return None;
            }
            let count: Option<SemanticExpression> =
                if matches!(&operand.kind, SemanticExpressionKind::Constant { .. }) {
                    CSharpLiteralTyping::retpe(
                        &operand,
                        &TypeConstraint::Integer {
                            width: 32,
                            signedness: Signedness::Signed,
                            evidence: operand.evidence.clone(),
                            is_character: false,
                            is_zero_literal: false,
                        },
                        self.enums.as_deref(),
                    )
                } else if matches!(
                    CSharpTypeRenderer::render_name(&self.type_of(&operand)).as_str(),
                    "int" | "short" | "sbyte" | "byte" | "ushort" | "char"
                ) {
                    Some(operand.clone())
                } else {
                    None
                };
            let count = count?;
            let mut out = self.expressions.emit_storage(&target);
            out.token(Self::compound_assignment_token(&operation)?);
            extend_stream(&mut out, self.expressions.emit(&count));
            out.token(";");
            return Some(out);
        }

        // bool 操作数写出来就是 `b ? 1 : 0`…
        if matches!(operation.as_str(), "+" | "-") && !user_storage {
            if let Some(flagged) = self.expressions.try_emit_boolean_as(&operand, &target_type) {
                let mut out = self.expressions.emit_storage(&target);
                out.token(Self::compound_assignment_token(&operation)?);
                extend_stream(&mut out, flagged);
                out.token(";");
                return Some(out);
            }
        }

        // 右操作数得能隐式落到存储类型上…
        let from = CSharpTypeRenderer::render_name(&self.type_of(&operand));
        let retyped: Option<SemanticExpression> =
            if matches!(&operand.kind, SemanticExpressionKind::Constant { .. }) {
                let constant = operand.clone();
                let enum_arg: Option<&dyn IEnumMemberNamer> =
                    if matches!(operation.as_str(), "&" | "|" | "^") {
                        self.enums.as_deref()
                    } else {
                        None
                    };
                let by_enum = if let Some(underlying) = &enum_storage {
                    if matches!(operation.as_str(), "+" | "-") {
                        CSharpLiteralTyping::retpe(&constant, underlying, None).or_else(|| {
                            if CSharpTypeRenderer::render_name(&constant.ty)
                                == CSharpTypeRenderer::render_name(underlying)
                            {
                                Some(constant.clone())
                            } else {
                                None
                            }
                        })
                    } else {
                        None
                    }
                } else {
                    None
                };
                by_enum
                    .or_else(|| CSharpLiteralTyping::retpe(&constant, &target_type, enum_arg))
                    .or_else(|| {
                        // 用户值类型…`3L` 转回 int
                        if user_storage {
                            if let Some(small) = SemanticConstants::try_int64(&constant) {
                                if (i32::MIN as i64..=i32::MAX as i64).contains(&small) {
                                    return CSharpLiteralTyping::retpe(
                                        &constant,
                                        &TypeConstraint::Integer {
                                            width: 32,
                                            signedness: Signedness::Signed,
                                            evidence: constant.evidence.clone(),
                                            is_character: false,
                                            is_zero_literal: false,
                                        },
                                        None,
                                    );
                                }
                            }
                        }
                        None
                    })
            } else {
                None
            };
        let enum_ok = if let Some(enum_underlying) = &enum_storage {
            matches!(operation.as_str(), "+" | "-")
                && (from == CSharpTypeRenderer::render_name(enum_underlying)
                    || Self::is_widening(&from, &CSharpTypeRenderer::render_name(enum_underlying)))
        } else {
            false
        };
        if retyped.is_none()
            && from != stored
            && !Self::is_widening(&from, &stored)
            && !enum_ok
            && !(user_storage && CSharpCoercion::is_numeric_name(&from))
        {
            return None;
        }

        operand = retyped.unwrap_or(operand);
        // `num += 12`：存储是 long，字面量按 int 写就行。
        if stored == "long" && matches!(&operand.kind, SemanticExpressionKind::Constant { .. }) {
            if let Some(plain) = CSharpLiteralTyping::in_long_context(&operand) {
                operand = plain;
            }
        }

        // 加一个负常数就是减它的绝对值…
        if matches!(operation.as_str(), "+" | "-")
            && matches!(&operand.kind, SemanticExpressionKind::Constant { .. })
        {
            if let Some(magnitude) = Self::magnitude(&operand) {
                operation = if operation == "+" {
                    "-".to_string()
                } else {
                    "+".to_string()
                };
                operand = magnitude;
            }
        }

        let name_stream = self.expressions.emit_storage(&target);
        // 用户值类型的 `++` 必须有 op_Increment…这里只写 `+=`。
        if !user_storage && matches!(operation.as_str(), "+" | "-") && Self::is_one(&operand) {
            let mut out = name_stream;
            out.token(if operation == "+" { "++" } else { "--" });
            out.token(";");
            return Some(out);
        }

        let token = Self::compound_assignment_token(&operation)?;
        let mut out = name_stream;
        out.token(token);
        extend_stream(&mut out, self.expressions.emit(&operand));
        out.token(";");
        Some(out)
    }

    fn compound_assignment_token(operation: &str) -> Option<&'static str> {
        Some(match operation {
            "+" => "+=",
            "-" => "-=",
            "*" => "*=",
            "/" => "/=",
            "%" => "%=",
            "&" => "&=",
            "|" => "|=",
            "^" => "^=",
            "<<" => "<<=",
            ">>" => ">>=",
            _ => return None,
        })
    }
}

impl CSharpStatementEmitter {
    /// `n = ObscuredInt.op_Increment(n)` 写回 `n++`…
    fn try_emit_operator_step(&self, statement: &SemanticStatement) -> Option<TokenStream> {
        let (target, value) = match &statement.kind {
            SemanticStatementKind::Assign { target, value } => (target.clone(), value.clone()),
            _ => return None,
        };
        // 用户定义的二元运算符写回左操作数…存储在右边只认引擎数学类型的 `+`。
        if let SemanticExpressionKind::Call {
            method: Some(binary_method),
            receiver: None,
            arguments,
            ..
        } = &value.kind
        {
            if arguments.len() == 2 {
                let param_types = CSharpOperators::parameter_types(&value);
                if let Some(sugar) =
                    CSharpOperators::classify(binary_method, 2, false, &param_types, &value.ty)
                {
                    if matches!(sugar.kind, CSharpOperatorKind::Binary) {
                        let compound = match sugar.token.as_str() {
                            "+" => Some("+="),
                            "-" => Some("-="),
                            "*" => Some("*="),
                            "/" => Some("/="),
                            _ => None,
                        };
                        if let Some(compound) = compound {
                            let added: Option<SemanticExpression> =
                                if Self::same_storage(&arguments[0], &target) {
                                    Some(arguments[1].clone())
                                } else if sugar.token == "+"
                                    && KnownPureCalls::is_pure(&value)
                                    && Self::same_storage(&arguments[1], &target)
                                    && Self::leaves_storage_alone(&arguments[0], &target)
                                {
                                    Some(arguments[0].clone())
                                } else {
                                    None
                                };
                            if let Some(added) = added {
                                let mut out = self.expressions.emit_storage(&target);
                                out.token(compound);
                                extend_stream(&mut out, self.expressions.emit(&added));
                                out.token(";");
                                return Some(out);
                            }
                        }
                    }
                }
            }
        }

        let (method, arguments) = match &value.kind {
            SemanticExpressionKind::Call {
                method: Some(m),
                receiver: None,
                arguments,
                ..
            } => (m.clone(), arguments.clone()),
            _ => return None,
        };
        if arguments.len() != 1 || !Self::same_storage(&arguments[0], &target) {
            return None;
        }
        let param_types = CSharpOperators::parameter_types(&value);
        let sugar = CSharpOperators::classify(&method, 1, false, &param_types, &value.ty)?;
        if !matches!(sugar.kind, CSharpOperatorKind::Unary) {
            return None;
        }
        let token = match sugar.token.as_str() {
            "++" => "++",
            "--" => "--",
            _ => return None,
        };
        let mut out = self.expressions.emit_storage(&target);
        out.token(token);
        out.token(";");
        Some(out)
    }

    /// 字符串的读改写：`s = s + a + b` 是 `s += a + b`…
    fn try_emit_string_append(&self, statement: &SemanticStatement) -> Option<TokenStream> {
        let (target, value) = match &statement.kind {
            SemanticStatementKind::Assign { target, value } => (target.clone(), value.clone()),
            _ => return None,
        };
        if !CSharpExpressionEmitter::is_managed_string(&self.type_of(&target)) {
            return None;
        }
        let mut operands = CSharpExpressionEmitter::concat_operands(&value)?;
        if operands.is_empty() || !Self::same_storage(&operands[0], &target) {
            return None;
        }
        let rest = operands.split_off(1);
        let appended = self.expressions.emit_appended(&rest)?;
        let mut out = self.expressions.emit_storage(&target);
        out.token("+=");
        extend_stream(&mut out, appended);
        out.token(";");
        Some(out)
    }

    /// 属性和索引器的读改写：`R.set_P(R.get_P() op Y)` 是 `R.P op= Y`…
    fn try_emit_accessor_update(&self, setter: &SemanticExpression) -> Option<TokenStream> {
        let (method, arguments) = match &setter.kind {
            SemanticExpressionKind::Call {
                method: Some(m),
                arguments,
                ..
            } => (m.clone(), arguments.clone()),
            _ => return None,
        };
        if !CSharpNames::is_setter(&method.name) || arguments.is_empty() {
            return None;
        }
        let value = arguments[arguments.len() - 1].clone();
        let getter_name = format!("get_{}", &method.name["set_".len()..]);
        let read = Self::accessor_read(&value, &getter_name)?;
        let (read_method, read_receiver, read_args, read_dispatch) = match &read.kind {
            SemanticExpressionKind::Call {
                method,
                receiver,
                arguments,
                dispatch,
                ..
            } => (
                method.clone(),
                receiver.clone(),
                arguments.clone(),
                dispatch.clone(),
            ),
            _ => return None,
        };
        let setter_receiver = match &setter.kind {
            SemanticExpressionKind::Call { receiver, .. } => receiver.clone(),
            _ => None,
        };
        let setter_dispatch = match &setter.kind {
            SemanticExpressionKind::Call { dispatch, .. } => dispatch.clone(),
            _ => return None,
        };
        if read_dispatch != setter_dispatch
            || read_args.len() != arguments.len() - 1
            || !read_method
                .as_ref()
                .map(|m| TypeKey::same_definition(&m.declaring_type, &method.declaring_type))
                .unwrap_or(false)
            || !Self::same_instance(read_receiver.as_deref(), setter_receiver.as_deref())
            || !Self::same_indices(&read_args, &arguments[..arguments.len() - 1])
        {
            return None;
        }
        let assign = assign_statement(
            Arc::new(read.clone()),
            Arc::new(value.clone()),
            &setter.evidence,
        );
        self.try_emit_self_update(&assign)
    }

    /// 值里对这个取值器的那次读：运算的操作数、转换的里面。
    fn accessor_read(value: &SemanticExpression, getter: &str) -> Option<SemanticExpression> {
        match &value.kind {
            SemanticExpressionKind::Call {
                method: Some(m),
                receiver: None,
                arguments,
                ..
            } => {
                if m.name.as_ref() == getter {
                    return Some(value.clone());
                }
                for arg in arguments.iter() {
                    if let Some(found) = Self::accessor_read(arg, getter) {
                        return Some(found);
                    }
                }
                None
            }
            SemanticExpressionKind::Call {
                method: Some(m), ..
            } if m.name.as_ref() == getter => Some(value.clone()),
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::accessor_read(left, getter).or_else(|| Self::accessor_read(right, getter))
            }
            SemanticExpressionKind::Unary { operand, .. } => Self::accessor_read(operand, getter),
            _ => None,
        }
    }

    /// 换到存储前面求值（`x = y + x` 写成 `x += y`）看不出差别…
    fn leaves_storage_alone(operand: &SemanticExpression, storage: &SemanticExpression) -> bool {
        matches!(&storage.kind, SemanticExpressionKind::Local { .. }) || Self::is_quiet(operand)
    }

    fn is_quiet(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Constant { .. } => true,
            SemanticExpressionKind::Field { receiver, .. } => match receiver {
                None => true,
                Some(r) => Self::is_quiet(r),
            },
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => {
                Self::is_quiet(array)
                    && Self::is_quiet(index)
                    && second.as_ref().map(|s| Self::is_quiet(s)).unwrap_or(true)
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::is_quiet(left) && Self::is_quiet(right)
            }
            SemanticExpressionKind::Unary { operand, .. } => Self::is_quiet(operand),
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                (KnownPureCalls::is_pure(expression)
                    || KnownPureCalls::is_pure_value_getter(expression)
                    || KnownPureCalls::is_read_only(expression))
                    && receiver.as_ref().map(|r| Self::is_quiet(r)).unwrap_or(true)
                    && arguments.iter().all(Self::is_quiet)
            }
            _ => false,
        }
    }

    /// 两个表达式指的是不是同一个存储位置。
    fn same_storage(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Field {
                    key: ka,
                    receiver: ra,
                    is_static: sa,
                },
                SemanticExpressionKind::Field {
                    key: kb,
                    receiver: rb,
                    is_static: sb,
                },
            ) => {
                khymics_core::model::FieldKey::same_definition(ka, kb)
                    && sa == sb
                    && (*sa || Self::same_instance(ra.as_deref(), rb.as_deref()))
            }
            (
                SemanticExpressionKind::ArrayElement {
                    array: aa,
                    index: ia,
                    second: sa,
                    ..
                },
                SemanticExpressionKind::ArrayElement {
                    array: ab,
                    index: ib,
                    second: sb,
                    ..
                },
            ) => {
                Self::is_pure_receiver(aa)
                    && Self::is_pure_index(ia)
                    && sa.as_ref().map(|s| Self::is_pure_index(s)).unwrap_or(true)
                    && Self::same_storage(aa, ab)
                    && Self::same_storage(ia, ib)
                    && Self::same_optional_index(sa.as_deref(), sb.as_deref())
            }
            (
                SemanticExpressionKind::Parameter { index: a, .. },
                SemanticExpressionKind::Parameter { index: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Constant { value: a, .. },
                SemanticExpressionKind::Constant { value: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Call {
                    method: Some(ma),
                    receiver: ra,
                    arguments: aa,
                    ..
                },
                SemanticExpressionKind::Call {
                    method: Some(mb),
                    receiver: rb,
                    arguments: ab,
                    ..
                },
            ) => {
                ma.name == mb.name
                    && ma.name.starts_with("get_")
                    && TypeKey::same_definition(&ma.declaring_type, &mb.declaring_type)
                    && Self::same_instance(ra.as_deref(), rb.as_deref())
                    && Self::same_indices(aa, ab)
            }
            (
                SemanticExpressionKind::Binary {
                    operator: oa,
                    left: la,
                    right: ra,
                },
                SemanticExpressionKind::Binary {
                    operator: ob,
                    left: lb,
                    right: rb,
                },
            ) => oa == ob && Self::same_storage(la, lb) && Self::same_storage(ra, rb),
            (
                SemanticExpressionKind::Unary {
                    operator: oa,
                    operand: pa,
                },
                SemanticExpressionKind::Unary {
                    operator: ob,
                    operand: pb,
                },
            ) => oa == ob && Self::same_storage(pa, pb),
            _ => false,
        }
    }

    fn same_indices(left: &[SemanticExpression], right: &[SemanticExpression]) -> bool {
        if left.is_empty() {
            return right.is_empty();
        }
        left.len() == right.len()
            && left
                .iter()
                .zip(right.iter())
                .all(|(a, b)| Self::is_pure_index(a) && Self::same_storage(a, b))
    }

    fn same_optional_index(
        left: Option<&SemanticExpression>,
        right: Option<&SemanticExpression>,
    ) -> bool {
        match (left, right) {
            (None, None) => true,
            (Some(a), Some(b)) => Self::same_storage(a, b),
            _ => false,
        }
    }

    fn same_instance(
        left: Option<&SemanticExpression>,
        right: Option<&SemanticExpression>,
    ) -> bool {
        if Self::is_this_receiver(left) && Self::is_this_receiver(right) {
            return match (left, right) {
                (None, _) | (_, None) => true,
                (Some(l), Some(_)) => Self::is_pure_receiver(l),
            };
        }
        match (left, right) {
            (Some(l), Some(r)) => Self::is_pure_receiver(l) && Self::same_storage(l, r),
            _ => false,
        }
    }

    fn is_this_receiver(expression: Option<&SemanticExpression>) -> bool {
        match expression {
            None => true,
            Some(e) => match &e.kind {
                SemanticExpressionKind::Parameter { name, index, .. } => {
                    name.as_ref() == "this" || *index < 0
                }
                SemanticExpressionKind::Local { preferred_name, .. } => preferred_name
                    .as_ref()
                    .map(|n| n.as_ref() == "this")
                    .unwrap_or(false),
                _ => false,
            },
        }
    }

    /// 接收者本身不能带副作用…只读的引擎取值读几次都一样。
    fn is_pure_receiver(receiver: &SemanticExpression) -> bool {
        match &receiver.kind {
            SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Constant { .. } => true,
            SemanticExpressionKind::Field { receiver, .. } => match receiver {
                None => true,
                Some(owner) => Self::is_pure_receiver(owner),
            },
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => {
                Self::is_pure_receiver(array)
                    && Self::is_pure_index(index)
                    && second
                        .as_ref()
                        .map(|s| Self::is_pure_index(s))
                        .unwrap_or(true)
            }
            SemanticExpressionKind::Call {
                receiver: owner,
                arguments,
                ..
            } if arguments.is_empty() && KnownPureCalls::is_read_only(receiver) => owner
                .as_ref()
                .map(|o| Self::is_pure_receiver(o))
                .unwrap_or(true),
            _ => false,
        }
    }

    fn is_pure_index(index: &SemanticExpression) -> bool {
        match &index.kind {
            SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Constant { .. } => true,
            SemanticExpressionKind::Field { .. } => Self::is_pure_receiver(index),
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::is_pure_index(left) && Self::is_pure_index(right)
            }
            SemanticExpressionKind::Unary { operand, .. } => Self::is_pure_index(operand),
            _ => false,
        }
    }

    fn is_one(expression: &SemanticExpression) -> bool {
        let peeled = Self::peel_integer_conversion(expression);
        SemanticConstants::try_int64(&peeled) == Some(1)
    }

    /// 负常数的绝对值（装箱种类不变）…
    fn magnitude(constant: &SemanticExpression) -> Option<SemanticExpression> {
        match const_value(constant)? {
            ConstValue::F32(v) if *v < 0.0 => {
                Some(with_const_value(constant, ConstValue::F32(-*v)))
            }
            ConstValue::F64(v) if *v < 0.0 => {
                Some(with_const_value(constant, ConstValue::F64(-*v)))
            }
            ConstValue::I8(_)
            | ConstValue::I16(_)
            | ConstValue::I32(_)
            | ConstValue::I64(_)
            | ConstValue::U8(_)
            | ConstValue::U16(_)
            | ConstValue::U32(_)
            | ConstValue::U64(_) => {
                if let TypeConstraint::Integer {
                    width,
                    signedness,
                    is_character: false,
                    ..
                } = &constant.ty
                {
                    if *width > 1 && !matches!(signedness, Signedness::Unsigned) {
                        let bits = SemanticConstants::try_int64(constant)?;
                        let min = if *width >= 64 {
                            i64::MIN
                        } else {
                            -(1i64 << (*width - 1))
                        };
                        if bits < 0 && bits > min {
                            let flipped = -bits;
                            let value = match const_value(constant)? {
                                ConstValue::I8(_) => ConstValue::I8(flipped as i8),
                                ConstValue::I16(_) => ConstValue::I16(flipped as i16),
                                ConstValue::I32(_) => ConstValue::I32(flipped as i32),
                                ConstValue::I64(_) => ConstValue::I64(flipped),
                                ConstValue::U8(_) => ConstValue::U8(flipped as u8),
                                ConstValue::U16(_) => ConstValue::U16(flipped as u16),
                                ConstValue::U32(_) => ConstValue::U32(flipped as u32),
                                ConstValue::U64(_) => ConstValue::U64(flipped as u64),
                                _ => return None,
                            };
                            return Some(with_const_value(constant, value));
                        }
                    }
                }
                None
            }
            _ => None,
        }
    }

    /// 机器层的浮点四则是 `+f`/`*f`…复合赋值必须认这套操作码。
    fn compound_operator(operation: &str) -> String {
        match operation {
            "+" | "+f" | "fadd" | "add" => "+".to_string(),
            "-" | "-f" | "fsub" | "sub" => "-".to_string(),
            "*" | "*f" | "fmul" | "mul" => "*".to_string(),
            "/" | "/f" | "fdiv" | "div" => "/".to_string(),
            other => other.to_string(),
        }
    }

    /// 复合赋值自带回写…不是另一次计算。
    fn peel_for_self_update(expression: &SemanticExpression, stored: &str) -> SemanticExpression {
        if let SemanticExpressionKind::Call {
            display_name,
            method,
            arguments,
            ..
        } = &expression.kind
        {
            if display_name.as_ref() == "op_Implicit"
                && arguments.len() == 1
                && (method.is_none()
                    || method
                        .as_ref()
                        .map(|m| m.name.as_ref() == "op_Implicit")
                        .unwrap_or(false))
                && CSharpTypeRenderer::render_name(&expression.ty) == stored
            {
                return Self::peel_for_self_update(&arguments[0], stored);
            }
        }
        let peeled = Self::peel_integer_conversion(expression);
        if let SemanticExpressionKind::Unary {
            operator, operand, ..
        } = &peeled.kind
        {
            if matches!(operator.as_ref(), "float_convert" | "cast")
                && CSharpTypeRenderer::render_name(&peeled.ty) == stored
            {
                return Self::peel_for_self_update(operand, stored);
            }
        }
        peeled
    }

    /// 枚举存储的底层整数类型…；不是枚举、或不知道底层类型时为 None。
    fn enum_underlying(&self, ty: &TypeConstraint) -> Option<TypeConstraint> {
        match ty {
            TypeConstraint::Enum { underlying, .. } => Some((**underlying).clone()),
            TypeConstraint::ManagedValue { ty: key, .. } => {
                let enums = self.enums.as_ref()?;
                if enums.is_enum(key) {
                    if let Some((width, signed)) = enums.underlying(key) {
                        return Some(TypeConstraint::Integer {
                            width,
                            signedness: if signed {
                                Signedness::Signed
                            } else {
                                Signedness::Unsigned
                            },
                            evidence: ty.evidence().clone(),
                            is_character: false,
                            is_zero_literal: false,
                        });
                    }
                }
                None
            }
            _ => None,
        }
    }

    /// 自己定义了到数值的隐式转换的值类型…（C# 双 doc 注释合成于原位）
    fn is_user_value_storage(ty: &TypeConstraint, enums: Option<&dyn IEnumMemberNamer>) -> bool {
        if let TypeConstraint::ManagedValue { ty: key, .. } = ty {
            let ns = key.namespace.as_ref();
            ns != "System"
                && ns != "UnityEngine"
                && !enums.map(|e| e.is_enum(key)).unwrap_or(false)
                && !CSharpCoercion::is_numeric_name(&CSharpTypeRenderer::render_name(ty))
        } else {
            false
        }
    }

    /// 寄存器宽度转换不是另一次计算…
    fn peel_integer_conversion(expression: &SemanticExpression) -> SemanticExpression {
        if let SemanticExpressionKind::Unary {
            operator, operand, ..
        } = &expression.kind
        {
            if matches!(
                operator.as_ref(),
                "zero_extend"
                    | "sign_extend"
                    | "int_convert"
                    | "uint_convert"
                    | "cast"
                    | "truncate"
            ) {
                // 绝不剥离浮点到整数的截断转换
                if matches!(operand.ty, TypeConstraint::Float { .. }) {
                    return expression.clone();
                }
                // 绝不剥离比操作数更窄的截断…或改变符号性的转换
                if let (
                    TypeConstraint::Integer {
                        width: tw,
                        signedness: ts,
                        ..
                    },
                    TypeConstraint::Integer {
                        width: sw,
                        signedness: ss,
                        ..
                    },
                ) = (&expression.ty, &operand.ty)
                {
                    if *tw < *sw
                        && matches!(
                            operator.as_ref(),
                            "truncate" | "cast" | "int_convert" | "uint_convert"
                        )
                        && !(*tw == 32
                            && *sw == 64
                            && matches!(&operand.kind, SemanticExpressionKind::Binary { .. }))
                    {
                        return expression.clone();
                    }
                    if ts != ss
                        && !matches!(ts, Signedness::Unknown)
                        && !matches!(ss, Signedness::Unknown)
                        && *tw >= 32
                    {
                        return expression.clone();
                    }
                }
                return Self::peel_integer_conversion(operand);
            }
        }

        if let SemanticExpressionKind::Call {
            display_name,
            arguments,
            ..
        } = &expression.kind
        {
            if display_name.as_ref() == "op_Implicit"
                && arguments.len() == 1
                && matches!(
                    expression.ty,
                    TypeConstraint::Integer { .. }
                        | TypeConstraint::Unknown { .. }
                        | TypeConstraint::Conflict { .. }
                )
            {
                return Self::peel_integer_conversion(&arguments[0]);
            }
        }

        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        {
            if matches!(name.as_ref(), "op_Implicit" | "abi.return_cast") && arguments.len() == 1 {
                return Self::peel_integer_conversion(&arguments[0]);
            }
        }

        expression.clone()
    }

    fn peel_widening_integer_conversion(
        expression: &SemanticExpression,
        stored: &str,
    ) -> SemanticExpression {
        if let SemanticExpressionKind::Unary {
            operator, operand, ..
        } = &expression.kind
        {
            if matches!(
                operator.as_ref(),
                "zero_extend" | "sign_extend" | "int_convert" | "uint_convert" | "cast"
            ) {
                if let (
                    TypeConstraint::Integer {
                        width: ow,
                        signedness: os,
                        ..
                    },
                    TypeConstraint::Integer {
                        width: iw,
                        signedness: isg,
                        ..
                    },
                ) = (&expression.ty, &operand.ty)
                {
                    if *ow >= *iw
                        && !(*os == Signedness::Unsigned && *isg == Signedness::Signed && *ow >= 32)
                        && CSharpTypeRenderer::render_name(&expression.ty) == stored
                    {
                        return Self::peel_widening_integer_conversion(operand, stored);
                    }
                }
            }
        }
        expression.clone()
    }

    /// 复合运算符自带一次到左侧类型的隐式回转，所以右操作数比结果窄没问题；反过来不行。
    fn is_widening(from: &str, to: &str) -> bool {
        matches!(
            (to, from),
            (
                "long",
                "int" | "short" | "sbyte" | "byte" | "ushort" | "char"
            ) | ("ulong", "uint" | "ushort" | "byte" | "char")
                | ("int", "short" | "sbyte" | "byte" | "ushort" | "char")
                | ("uint", "ushort" | "byte" | "char")
                | ("double", "float" | "int" | "long" | "uint" | "ulong")
                | ("float", "int" | "long" | "uint" | "ulong")
        )
    }

    /// 引用类型的目标：字符串、数组，或 metadata 说不是值类型的类型。
    fn is_known_reference(target: &TypeConstraint) -> bool {
        if let TypeConstraint::ManagedReference { ty: Some(key), .. } = target {
            if !key.assembly.is_empty()
                && ((key.namespace.as_ref() == "System"
                    && matches!(key.name.as_ref(), "String" | "Object"))
                    || key.name.ends_with("[]")
                    || CSharpCoercion::is_value_type(key) == Some(false))
            {
                return true;
            }
        }
        false
    }

    /// 零值接到引用上写 null…
    fn is_null_reference(zero: &SemanticExpression, target: &TypeConstraint) -> bool {
        if Self::is_known_reference(target) {
            return true;
        }
        if let TypeConstraint::ManagedReference { ty: Some(key), .. } = target {
            if !key.assembly.is_empty()
                && matches!(
                    zero.ty,
                    TypeConstraint::Integer { .. } | TypeConstraint::Float { .. }
                )
                && CSharpCoercion::is_value_type(key) != Some(true)
            {
                return true;
            }
        }
        false
    }
}

impl CSharpStatementEmitter {
    /// `yield return v` …按迭代器的元素类型写。
    fn yielded_value(&self, yielded: &SemanticExpression) -> TokenStream {
        match self.yield_element_type() {
            Some(element) => self.coerce(yielded, &element),
            None => self.expressions.emit(yielded),
        }
    }

    fn yield_element_type(&self) -> Option<TypeConstraint> {
        // IL2CPP_NO_YIELD_TYPE_PARAMETER_ELEMENT=1 对照开关（C# static readonly）
        let raw_type_parameter_element =
            khymics_passes::cached_env!("IL2CPP_NO_YIELD_TYPE_PARAMETER_ELEMENT") == Some("1");
        let iterator = match self.return_type.borrow().clone() {
            Some(TypeConstraint::ManagedReference {
                ty: Some(key),
                evidence,
                ..
            }) => (key, evidence),
            _ => return None,
        };
        let (key, evidence) = iterator;
        if key.namespace.as_ref() == "System.Collections"
            && matches!(key.name.as_ref(), "IEnumerator" | "IEnumerable")
            && !key.is_constructed()
        {
            return Some(TypeConstraint::ManagedReference {
                ty: Some(TypeKey::new("mscorlib.dll", "System", "Object")),
                evidence,
            });
        }
        if key.namespace.as_ref() == "System.Collections.Generic"
            && matches!(
                key.name.as_ref(),
                "IEnumerator`1"
                    | "IEnumerable`1"
                    | "IEnumerator"
                    | "IEnumerable"
                    | "IAsyncEnumerator`1"
                    | "IAsyncEnumerable`1"
                    | "IAsyncEnumerator"
                    | "IAsyncEnumerable"
            )
            && key.generic_arguments.len() == 1
        {
            let argument = &key.generic_arguments[0];
            if !raw_type_parameter_element || !CSharpCoercion::is_unbound_type_parameter(argument) {
                return Self::constraint_of_type_key(argument, &evidence);
            }
        }
        None
    }

    fn constraint_of_type_key(key: &TypeKey, evidence: &EvidenceSet) -> Option<TypeConstraint> {
        if key.namespace.as_ref() == "System" {
            let int_ty =
                |width: i32, signedness: Signedness, is_character: bool| TypeConstraint::Integer {
                    width,
                    signedness,
                    evidence: evidence.clone(),
                    is_character,
                    is_zero_literal: false,
                };
            match key.name.as_ref() {
                "Boolean" => return Some(int_ty(1, Signedness::Unsigned, false)),
                "SByte" => return Some(int_ty(8, Signedness::Signed, false)),
                "Byte" => return Some(int_ty(8, Signedness::Unsigned, false)),
                "Int16" => return Some(int_ty(16, Signedness::Signed, false)),
                "UInt16" => return Some(int_ty(16, Signedness::Unsigned, false)),
                "Char" => return Some(int_ty(16, Signedness::Unsigned, true)),
                "Int32" => return Some(int_ty(32, Signedness::Signed, false)),
                "UInt32" => return Some(int_ty(32, Signedness::Unsigned, false)),
                "Int64" => return Some(int_ty(64, Signedness::Signed, false)),
                "UInt64" => return Some(int_ty(64, Signedness::Unsigned, false)),
                "Single" => {
                    return Some(TypeConstraint::Float {
                        width: 32,
                        evidence: evidence.clone(),
                    });
                }
                "Double" => {
                    return Some(TypeConstraint::Float {
                        width: 64,
                        evidence: evidence.clone(),
                    });
                }
                "String" | "Object" => {
                    return Some(TypeConstraint::ManagedReference {
                        ty: Some(key.clone()),
                        evidence: evidence.clone(),
                    });
                }
                _ => {}
            }
        }
        if CSharpCoercion::is_unbound_type_parameter(key) || ManagedArrayType::is_array_key(key) {
            return Some(TypeConstraint::ManagedReference {
                ty: Some(key.clone()),
                evidence: evidence.clone(),
            });
        }
        match CSharpCoercion::is_value_type(key) {
            Some(true) => Some(TypeConstraint::ManagedValue {
                ty: key.clone(),
                evidence: evidence.clone(),
            }),
            Some(false) => Some(TypeConstraint::ManagedReference {
                ty: Some(key.clone()),
                evidence: evidence.clone(),
            }),
            None => None,
        }
        .or_else(|| {
            // NOTE: C# `constraint_of_type_key` is this file's own helper
            // (ConstraintOfTypeKey); the or_else keeps the None arm explicit.
            None
        })
    }

    fn coerce(&self, value: &SemanticExpression, target: &TypeConstraint) -> TokenStream {
        let written = self.coerce_written(value.clone(), target);
        CSharpLiteralSuffix::plain_for(written, &CSharpTypeRenderer::render_name(target))
    }

    fn coerce_written(
        &self,
        mut value: SemanticExpression,
        target: &TypeConstraint,
    ) -> TokenStream {
        // 单字段值类型的那个字段接到要这个值类型的位置上…
        value = self.expressions.whole_of_sole_field(&value, target);

        // 返回位上的 abi.return_cast…里面是字面量时直接按目标类型写
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
        {
            if name.as_ref() == "abi.return_cast"
                && arguments.len() == 1
                && (matches!(&arguments[0].kind, SemanticExpressionKind::Constant { .. })
                    || matches!(&arguments[0].kind,
                        SemanticExpressionKind::RuntimeIntrinsic { name: n, arguments: a, .. }
                            if n.as_ref() == "Default" && a.is_empty()))
            {
                value = arguments[0].clone();
            }
        }

        // 显式装箱…写进 object 的去处：C# 本来就隐式装箱
        if let SemanticExpressionKind::Unary { operator, operand } = &value.kind {
            if operator.as_ref() == "box"
                && matches!(operand.ty, TypeConstraint::ManagedValue { .. })
                && CSharpTypeRenderer::render_name(target) == "object"
            {
                return self.expressions.emit(operand);
            }
        }

        value = self
            .expressions
            .narrow_modular(&value, target)
            .unwrap_or(value);
        value = self
            .expressions
            .as_closed_instance(&value, target)
            .unwrap_or(value);

        // 零值…按被赋的一侧定型
        let is_default = matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "Default");
        if is_default
            && !matches!(
                target,
                TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
            )
            && !CSharpCoercion::boxes_type_parameter_zero(&value.ty, target)
            && !CSharpCoercion::boxes_value_type_zero(&value.ty, target)
        {
            if Self::is_null_reference(&value, target) {
                return ts(&["null"]);
            }
            let retyped = with_type(&value, target.clone());
            return self.expressions.emit(&retyped);
        }

        // 常量选择树…接到枚举上：逐臂按枚举写
        if let Some(retyped_enum) = self.expressions.retype_enum_tree(&value, target) {
            return self.expressions.emit(&retyped_enum);
        }

        // 字面量不必转换，直接按目标类型写出来
        if matches!(&value.kind, SemanticExpressionKind::Constant { .. }) {
            let constant = value.clone();
            if Self::is_float_target(target)
                && !matches!(
                    const_value(&constant),
                    Some(ConstValue::F32(_)) | Some(ConstValue::F64(_)) | Some(ConstValue::Null)
                )
            {
                if let Some(bits) = try_integer_bits_for_emit(const_value(&constant)) {
                    if let Some(nice) = try_nice_float(bits) {
                        let ty = if matches!(target, TypeConstraint::Float { .. }) {
                            target.clone()
                        } else {
                            TypeConstraint::Float {
                                width: 32,
                                evidence: constant.evidence.clone(),
                            }
                        };
                        let nice_expr =
                            make_constant(ConstValue::F32(nice), ty, &constant.evidence.clone());
                        return self.expressions.emit(&nice_expr);
                    }
                }
            }

            // 零常量接到结构体…全零位就是 default(T)
            if let TypeConstraint::ManagedValue { ty: structure, .. } = target {
                let is_primitive_name = structure.namespace.as_ref() == "System"
                    && structure.generic_arguments.is_empty()
                    && matches!(
                        structure.name.as_ref(),
                        "Boolean"
                            | "Char"
                            | "SByte"
                            | "Byte"
                            | "Int16"
                            | "UInt16"
                            | "Int32"
                            | "UInt32"
                            | "Int64"
                            | "UInt64"
                            | "IntPtr"
                            | "UIntPtr"
                            | "Single"
                            | "Double"
                    );
                if CSharpCoercion::is_value_type(structure) != Some(false)
                    && !self
                        .enums
                        .as_ref()
                        .map(|e| e.is_enum(structure))
                        .unwrap_or(false)
                    && !CSharpTypeRenderer::is_nullable(structure)
                    && !is_primitive_name
                    && SemanticConstants::try_int64(&constant) == Some(0)
                {
                    let default_expr = SemanticExpression::new(
                        SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                            name: Arc::from("Default"),
                            arguments: Arc::from(Vec::<SemanticExpression>::new()),
                            access: None,
                            is_slot_address: false,
                            access_width: 0,
                            structure_return: None,
                            calls_resolved_method: false,
                            float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                            argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                            usage_method: None,
                            usage_field: None,
                        },
                        target.clone(),
                        constant.evidence.clone(),
                    );
                    return self.expressions.emit(&default_expr);
                }
            }

            if let Some(typed) =
                CSharpLiteralTyping::retpe(&constant, target, self.enums.as_deref())
            {
                let plain = CSharpLiteralTyping::in_long_context(&typed).unwrap_or(typed);
                return self.expressions.emit(&plain);
            }

            // 放不进更窄整数目标的字面量：只留低位
            if let Some(low) = self.expressions.low_bits_literal_expr(&constant, target) {
                return self.expressions.emit(&low);
            }

            // 赋给 long 的字面量：`long num = 0;`，不写 `0L`。
            if CSharpTypeRenderer::render_name(target) == "long" {
                if let Some(plain) = CSharpLiteralTyping::in_long_context(&constant) {
                    return self.expressions.emit(&plain);
                }
            }
        }

        // 赋值 / 返回位上，C# 会走用户 op_Implicit…
        if let Some(peeled) = self.try_peel_assignment_implicit(&value, target) {
            return self.expressions.emit(&peeled);
        }

        // bool / 比较式接到数值 / 枚举上…
        if let Some(chosen) = self.expressions.try_emit_boolean_as(&value, target) {
            return chosen;
        }

        // 赋值 / 返回位目标标量类型已明确时，把内层未定型 bit_cast 直接按目标类型位重解释。
        if let Some(bit_cast) = self.expressions.try_emit_bit_cast_for_target(&value, target) {
            return bit_cast;
        }

        // op_Implicit 被内联掉…赋值 / 返回位上 C# 自己转，不补强转。
        if self.expressions.converts_implicitly(&value, target) {
            return self.expressions.emit(&value);
        }

        self.expressions
            .try_narrowed_binary(&value, target)
            .unwrap_or_else(|| {
                CSharpCoercion::apply(self.expressions.emit(&value), &self.type_of(&value), target)
            })
    }

    /// 剥掉接到目标类型时 C# 本来就会做的隐式转换。只剥一层用户 `op_Implicit`…
    fn try_peel_assignment_implicit(
        &self,
        value: &SemanticExpression,
        target: &TypeConstraint,
    ) -> Option<SemanticExpression> {
        if let Some(enum_value) = self
            .expressions
            .try_peel_lossless_enum_round_trip(value, target)
        {
            return Some(enum_value);
        }

        let mut current = value.clone();
        let mut changed = false;
        loop {
            let (operator, inner) = match &current.kind {
                SemanticExpressionKind::Unary { operator, operand } => {
                    (operator.clone(), (**operand).clone())
                }
                _ => break,
            };
            if !matches!(
                operator.as_ref(),
                "float_convert"
                    | "int_convert"
                    | "uint_convert"
                    | "cast"
                    | "sign_extend"
                    | "zero_extend"
            ) {
                break;
            }
            let inner_type = self.type_of(&inner);
            let accepts = (Self::accepts_implicitly(&inner_type, target)
                && Self::accepts_implicitly(&inner_type, &current.ty))
                || self.is_user_implicit(&inner, target).is_some();
            if !accepts {
                break;
            }
            changed = true;
            if matches!(operator.as_ref(), "sign_extend" | "zero_extend") {
                // C# ExtensionOperand may return a different node than
                // `inner` (the masked/shifted source); when it does, stop.
                let extended = self.expressions.extension_operand(&current);
                if !std::ptr::eq(&extended, &inner) {
                    current = extended;
                    break;
                }
            }
            current = inner;
        }

        if let Some(converted) = self.is_user_implicit(&current, target) {
            current = converted;
            changed = true;
        }

        if changed { Some(current) } else { None }
    }

    fn is_user_implicit(
        &self,
        expression: &SemanticExpression,
        target: &TypeConstraint,
    ) -> Option<SemanticExpression> {
        let (display_name, method, arguments) = match &expression.kind {
            SemanticExpressionKind::Call {
                display_name,
                method,
                arguments,
                ..
            } => (display_name.clone(), method.clone(), arguments.clone()),
            _ => return None,
        };
        if display_name.as_ref() != "op_Implicit" || arguments.len() != 1 {
            return None;
        }
        if let Some(m) = &method {
            if m.name.as_ref() != "op_Implicit" {
                return None;
            }
        }
        if !Self::accepts_implicitly(&self.type_of(expression), target) {
            return None;
        }
        let converted = &arguments[0];
        if !self
            .expressions
            .can_peel_implicit_conversion(expression, converted)
        {
            return None;
        }
        // 运算符吃的是数值、交进去的是比较结果…交给运算符的是 `c ? 1 : 0`。
        Some(CSharpExpressionEmitter::as_operator_operand(
            converted,
            expression,
            self.enums.as_deref(),
        ))
    }

    fn accepts_implicitly(source: &TypeConstraint, target: &TypeConstraint) -> bool {
        let from = CSharpTypeRenderer::render_name(source);
        let to = CSharpTypeRenderer::render_name(target);
        from == to
            || (CSharpCoercion::is_numeric_name(&from)
                && CSharpCoercion::is_numeric_name(&to)
                && CSharpCoercion::is_implicit_numeric(&from, &to))
    }

    fn is_float_target(target: &TypeConstraint) -> bool {
        matches!(target, TypeConstraint::Float { .. })
            || matches!(target, TypeConstraint::ManagedValue { ty, .. } if ty.name.as_ref() == "Single")
            || matches!(
                CSharpTypeRenderer::render_name(target).as_str(),
                "float" | "Single" | "double"
            )
    }

    fn emit_value_expression(&self, value: &SemanticExpression) -> TokenStream {
        if let Some(selected) = self.try_emit_void_select(value) {
            return selected;
        }
        if let SemanticExpressionKind::Call { .. } = &value.kind {
            if let Some(thrown) = Self::try_emit_throw_helper(value) {
                return thrown;
            }
            if let Some(update) = self.try_emit_accessor_update(value) {
                return update;
            }
        }
        let expression = self.expressions.emit(value);

        // 调用本身就是一条合法的语句，返回值不要就直接不接…
        let is_void = CSharpTypeRenderer::render_name(&value.ty) == "void";
        if is_void
            || is_invocation_like(&expression)
            || is_object_creation_like(&expression)
            || is_await_like(&expression)
            || is_assignment_like(&expression)
        {
            let mut out = expression;
            out.token(";");
            out
        } else {
            let mut out = ts_string("_");
            out.token("=");
            extend_stream(&mut out, expression);
            out.token(";");
            out
        }
    }

    /// 两个 void 调用的 `ssa.select` 不是合法的三元表达式…源码是 if/else。
    fn try_emit_void_select(&self, value: &SemanticExpression) -> Option<TokenStream> {
        let (mut condition, mut when_true, mut when_false) = match &value.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ssa.select" | "cselect") && arguments.len() == 3 => (
                arguments[0].clone(),
                arguments[1].clone(),
                arguments[2].clone(),
            ),
            _ => return None,
        };
        let arm_is_call = matches!(&when_true.kind, SemanticExpressionKind::Call { .. })
            && matches!(&when_false.kind, SemanticExpressionKind::Call { .. });
        if !arm_is_call {
            return None;
        }
        if CSharpTypeRenderer::render_name(&value.ty) != "void"
            && CSharpTypeRenderer::render_name(&when_true.ty) != "void"
        {
            return None;
        }
        // csel 按条件码的哪一面选只是寄存器分配的结果。
        if let SemanticExpressionKind::Unary { operator, operand } = &condition.kind {
            if operator.as_ref() == "!" {
                condition = (**operand).clone();
                std::mem::swap(&mut when_true, &mut when_false);
            }
        }
        let mut true_stmt = self.expressions.emit(&when_true);
        true_stmt.token(";");
        let mut false_stmt = self.expressions.emit(&when_false);
        false_stmt.token(";");
        let mut out = ts(&["if", "("]);
        extend_stream(&mut out, self.emit_condition(&condition));
        extend_stream(&mut out, ts(&[")"]));
        extend_stream(&mut out, wrap_block(&[true_stmt]));
        extend_stream(&mut out, ts(&["else"]));
        extend_stream(&mut out, wrap_block(&[false_stmt]));
        Some(out)
    }

    /// 条件位置要的是 `bool`…
    fn emit_condition(&self, condition: &SemanticExpression) -> TokenStream {
        let emitted = self.expressions.emit(condition);
        // 发射出来已经是布尔式子的就别再补。
        if is_boolean_syntax_tokens(&emitted) {
            return emitted;
        }
        CSharpCoercion::apply(
            emitted,
            &self.type_of(condition),
            &TypeConstraint::Integer {
                width: 1,
                signedness: Signedness::Unsigned,
                evidence: condition.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
        )
    }
}

impl CSharpStatementEmitter {
    fn emit_if_statements(
        &self,
        condition: &Arc<SemanticExpression>,
        then: &StructuredStatement,
        otherwise: Option<&StructuredStatement>,
        _evidence: &EvidenceSet,
    ) -> Vec<TokenStream> {
        // 两支都在：归约器照 CFG 摆，then 是跳转目标，条件是跳转的条件。clang 把源码的 then 排在落空路径上，
        // 所以跳转条件是源码条件取反、跳转目标是源码的 else：对调才回到源码的写法。
        // else 臂是 else-if 链的一环（then 臂不是单个 if，或链比 then 臂深）：对调会把链挤进 then，一层层嵌下去，不对调。
        let mut condition = (**condition).clone();
        let mut then = then.clone();
        let mut otherwise = otherwise.cloned();
        if let Some(other) = &otherwise {
            if !StructuredElseIfChainPass::keeps_chain_in_else(&then, other) {
                if let Some(positive) = self.expressions.invert_here(&condition) {
                    condition = positive;
                    let swapped = std::mem::replace(&mut then, other.clone());
                    otherwise = Some(swapped);
                }
            }
        }

        if let Some(then_body) = self.try_null_checked_return(&condition, &then, otherwise.as_ref())
        {
            let mut out = ts(&["if", "("]);
            extend_stream(&mut out, self.emit_condition(&condition));
            extend_stream(&mut out, ts(&[")"]));
            extend_stream(&mut out, then_body);
            return vec![out];
        }

        let then_abi = Self::is_abi_only(&then);
        let else_abi = otherwise
            .as_ref()
            .map(|o| Self::is_abi_only(o))
            .unwrap_or(true);
        if then_abi && else_abi {
            // 查找失败边上只剩 caller-saved / 未绑定 live-in。源码没有这个空 if。
            // 真正空的 then（测试里用来看条件）不含 ABI 占位，会走下面照常发射。
            if Self::has_observable_effect(&condition) {
                let emitted_cond = self.emit_condition(&condition);
                if is_valid_expression_statement_tokens(&emitted_cond) {
                    let mut stmt = emitted_cond;
                    stmt.token(";");
                    return vec![stmt];
                }
                return vec![self.unwrap_effect_statement(&condition, emitted_cond)];
            }
            return Vec::new();
        }

        if then_abi {
            if let Some(work) = otherwise.clone() {
                let inverted = self.expressions.invert_here(&condition);
                condition = inverted.unwrap_or_else(|| {
                    (*make_unary(
                        "!",
                        Arc::new(condition.clone()),
                        condition.ty.clone(),
                        &condition.evidence.clone(),
                    ))
                    .clone()
                });
                then = work;
                otherwise = None;
            }
        } else if let Some(leftover) = &otherwise {
            if Self::is_abi_only(leftover) {
                otherwise = None;
            }
        }

        if let Some(guarded) = self.try_emit_null_conditional_call_parts(
            &condition,
            &then,
            otherwise.as_ref(),
            otherwise_evidence(&otherwise),
        ) {
            return vec![guarded];
        }

        vec![self.emit_if(&condition, &then, otherwise.as_ref())]
    }

    /// <summary><c>if (x != null) { x.M(a); }</c> 就是 <c>x?.M(a);</c>。</summary>
    fn try_emit_null_conditional_call_parts(
        &self,
        condition: &SemanticExpression,
        then: &StructuredStatement,
        otherwise: Option<&StructuredStatement>,
        _evidence: &EvidenceSet,
    ) -> Option<TokenStream> {
        if otherwise.is_some() {
            return None;
        }
        let call = sole_call_of(then)?;
        let (tested, not_null) = CSharpNullConditional::null_test(condition, &|e| self.type_of(e))?;
        if !not_null {
            return None;
        }

        // ECMA-334 §12.8.8：`box?.structField.Mutate()` 会对值类型字段产生防御性拷贝，静默丢失结构体修改！
        if self.traverses_value_type_receiver(call_receiver(&call), &tested) {
            return None;
        }

        let locals_snapshot = self.expressions.declared_locals_snapshot();
        let emitted_call = self.expressions.emit(&call);
        // 仅允许本身能作合法语句的调用/赋值改写为 `x?.M()`，绝不发射 `x?.Prop;`（CS0201）。
        if !is_invocation_like(&emitted_call) && !is_assignment_like(&emitted_call) {
            self.expressions.restore_declared_locals(locals_snapshot);
            return None;
        }

        let tested_syntax = if let SemanticExpressionKind::Local { id, .. } = &tested.kind {
            self.expressions
                .local_alias(*id)
                .unwrap_or_else(|| self.expressions.emit(&tested))
        } else {
            self.expressions.emit(&tested)
        };
        if let Some(access) = CSharpNullConditional::bind(tested_syntax, emitted_call) {
            let mut stmt = access;
            stmt.token(";");
            return Some(stmt);
        }
        self.expressions.restore_declared_locals(locals_snapshot);
        None
    }

    fn traverses_value_type_receiver(
        &self,
        receiver: Option<&SemanticExpression>,
        tested: &SemanticExpression,
    ) -> bool {
        let mut current = receiver;
        while let Some(node) = current {
            if StructuralEquality::equal_expression(node, tested) {
                break;
            }
            let ty = self.type_of(node);
            let is_value_receiver = matches!(ty, TypeConstraint::ManagedValue { .. })
                || matches!(&ty, TypeConstraint::ManagedReference { ty: Some(key), .. } if CSharpCoercion::is_value_type(key) == Some(true));
            if is_value_receiver {
                return true;
            }
            current = match &node.kind {
                SemanticExpressionKind::Field {
                    receiver: Some(r), ..
                } => Some(r.as_ref()),
                SemanticExpressionKind::Call {
                    receiver: Some(r), ..
                } => Some(r.as_ref()),
                SemanticExpressionKind::ArrayElement { array, .. } => Some(array.as_ref()),
                SemanticExpressionKind::Unary { operand, .. } => Some(operand.as_ref()),
                _ => None,
            };
        }
        false
    }

    fn unwrap_effect_statement(
        &self,
        condition: &SemanticExpression,
        emitted_cond: TokenStream,
    ) -> TokenStream {
        let mut unwrapped = condition.clone();
        while let SemanticExpressionKind::Unary { operator, operand } = &unwrapped.kind {
            if operator.as_ref() == "!" {
                unwrapped = (**operand).clone();
            } else {
                break;
            }
        }

        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &unwrapped.kind
        {
            if matches!(operator.as_ref(), "==" | "!=") {
                if matches!(&right.kind, SemanticExpressionKind::Constant { .. })
                    && !Self::has_observable_effect(right)
                {
                    unwrapped = (**left).clone();
                } else if matches!(&left.kind, SemanticExpressionKind::Constant { .. })
                    && !Self::has_observable_effect(left)
                {
                    unwrapped = (**right).clone();
                }
            }
        }

        if !std::ptr::eq(&unwrapped, condition) {
            let inner_expr = self.expressions.emit(&unwrapped);
            if is_valid_expression_statement_tokens(&inner_expr) {
                let mut stmt = inner_expr;
                stmt.token(";");
                return stmt;
            }
        }

        let mut stmt = ts_string("_");
        stmt.token("=");
        extend_stream(&mut stmt, emitted_cond);
        stmt.token(";");
        stmt
    }

    fn emit_if(
        &self,
        condition: &SemanticExpression,
        then: &StructuredStatement,
        otherwise: Option<&StructuredStatement>,
    ) -> TokenStream {
        let mut statement = ts(&["if", "("]);
        extend_stream(&mut statement, self.emit_condition(condition));
        extend_stream(&mut statement, ts(&[")"]));
        extend_stream(&mut statement, self.emit_block(then));
        let Some(other) = otherwise else {
            return statement;
        };

        // 假支只剩一个 if 时写成 else if，不要再套一层花括号。
        // il2cpp 2020–6000 的 if/else-if 链编译后都是这个形状。
        if let Some(inner) = Self::try_sole_if(other) {
            extend_stream(&mut statement, ts(&["else"]));
            match inner {
                SoleIf::If {
                    condition,
                    then,
                    otherwise,
                } => {
                    extend_stream(
                        &mut statement,
                        self.emit_if(&condition, &then, otherwise.as_ref()),
                    );
                }
            }
            return statement;
        }

        // 臂里的语句都被前面的趟删光了（死赋值、空守卫）：空 else 什么也不做，不写。
        let else_block = self.emit_block(other);
        let inner = split_block_statements(&else_block);
        if inner.iter().all(|s| is_empty_statement_tokens(s)) {
            statement
        } else {
            extend_stream(&mut statement, ts(&["else"]));
            extend_stream(&mut statement, else_block);
            statement
        }
    }

    fn try_sole_if(block: &StructuredStatement) -> Option<SoleIf> {
        let mut found: Option<SoleIf> = None;
        let statements: &[StructuredStatement] = match block {
            StructuredStatement::Block { statements, .. } => statements,
            other => {
                return match other {
                    StructuredStatement::If {
                        condition,
                        then,
                        otherwise,
                        ..
                    } => Some(SoleIf::If {
                        condition: (**condition).clone(),
                        then: (**then).clone(),
                        otherwise: otherwise.as_ref().map(|o| (**o).clone()),
                    }),
                    _ => None,
                };
            }
        };
        for statement in statements.iter() {
            if StructuredContinuation::is_invisible(statement) {
                continue;
            }
            if let StructuredStatement::Block { .. } = statement {
                return if found.is_none() {
                    Self::try_sole_if(statement)
                } else {
                    None
                };
            }
            if !matches!(statement, StructuredStatement::If { .. }) || found.is_some() {
                return None;
            }
            found = match statement {
                StructuredStatement::If {
                    condition,
                    then,
                    otherwise,
                    ..
                } => Some(SoleIf::If {
                    condition: (**condition).clone(),
                    then: (**then).clone(),
                    otherwise: otherwise.as_ref().map(|o| (**o).clone()),
                }),
                _ => unreachable!(),
            };
        }
        found
    }

    /// <summary>
    /// then/else 里只剩 ABI 占位时，发射层本来就会把这些赋值丢掉，留下空 if。
    /// 空块本身（用户或测试写的 <c>if (c) { }</c>）不是 ABI，不要删。
    /// </summary>
    fn is_abi_only(block: &StructuredStatement) -> bool {
        match block {
            StructuredStatement::Block { statements, .. } => {
                !statements.is_empty() && statements.iter().all(Self::is_abi_only_statement)
            }
            other => Self::is_abi_only_statement(other),
        }
    }

    fn is_abi_only_statement(statement: &StructuredStatement) -> bool {
        match statement {
            StructuredStatement::Semantic { statement, .. } => {
                SemanticAbi::is_placeholder_statement(statement)
            }
            StructuredStatement::Block { .. } => Self::is_abi_only(statement),
            _ => false,
        }
    }

    fn has_observable_effect(expression: &SemanticExpression) -> bool {
        let root = Arc::new(expression.clone());
        for node in SemanticExpressionWalk::all(Some(&root)) {
            match &node.kind {
                SemanticExpressionKind::Call { .. }
                | SemanticExpressionKind::NewObject { .. }
                | SemanticExpressionKind::NewArray { .. } => return true,
                SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if !matches!(
                        name.as_ref(),
                        "ssa.select"
                            | "compare"
                            | "compare.f"
                            | "ssa.floatcompare"
                            | "arm64.cmp"
                            | "arm64.fcmp"
                            | "truncate"
                            | "zero_extend"
                            | "sign_extend"
                            | "int_convert"
                            | "uint_convert"
                            | "float_convert"
                            | "cast"
                            | "op_Implicit"
                            | "op_Explicit"
                    ) =>
                {
                    return true;
                }
                _ => {}
            }
        }
        false
    }

    /// <summary>
    /// <c>if (x == null) return x;</c> 在机器码里就是把刚比过的同一个寄存器送回。
    /// 源码写的是 <c>return null</c>。送回的是零，按返回类型写（引用类型就是 null）：方法返回枚举、整数时是那个零值
    /// （ProgressRewardsManager.GetRewardItemState 的 <c>if (state == 0) return ProgressRewardState.locked;</c>，
    /// 原来写成 <c>return null;</c>，CS0037）。
    /// </summary>
    /// Returns the then-block (`BlockSyntax`) as tokens.
    fn try_null_checked_return(
        &self,
        condition: &SemanticExpression,
        then: &StructuredStatement,
        otherwise: Option<&StructuredStatement>,
    ) -> Option<TokenStream> {
        if otherwise.is_some() {
            return None;
        }
        let mut local: Option<SemanticExpression> = None;
        if !Self::is_null_comparison(condition, &mut local) {
            return None;
        }
        let local = local?;
        if !Self::is_return_of(then, &local) {
            return None;
        }

        let mut returned = ts(&["return"]);
        let declared_return = self.return_type.borrow().clone();
        match declared_return {
            Some(declared) => {
                let zero = SemanticExpression::new(
                    SemanticExpressionKind::Constant {
                        value: ConstValue::I64(0),
                        written_to_register: false,
                    },
                    TypeConstraint::Integer {
                        width: 64,
                        signedness: Signedness::Unknown,
                        evidence: local.evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    },
                    local.evidence.clone(),
                );
                extend_stream(&mut returned, self.coerce(&zero, &declared));
            }
            None => extend_stream(&mut returned, ts(&["null"])),
        }
        returned.token(";");
        Some(wrap_block(&[returned]))
    }

    fn is_null_comparison(
        expression: &SemanticExpression,
        local: &mut Option<SemanticExpression>,
    ) -> bool {
        let (operator, left, right) = match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => (operator, left, right),
            _ => return false,
        };
        if operator.as_ref() != "==" {
            return false;
        }
        if matches!(&left.kind, SemanticExpressionKind::Local { .. })
            && Self::is_null_literal(right)
        {
            *local = Some((**left).clone());
            return true;
        }
        if matches!(&right.kind, SemanticExpressionKind::Local { .. })
            && Self::is_null_literal(left)
        {
            *local = Some((**right).clone());
            return true;
        }
        false
    }

    /// C# `EmitIntrinsicVoid` (CSharpStatementEmitter.cs:3180): trace the
    /// invoke, then emit `Il2CppIntrinsics.InvokeVoid("name", args…)` with
    /// residue-argument emission per argument.
    fn emit_intrinsic_void(
        &self,
        name: &str,
        arguments: &[SemanticExpression],
        evidence: Option<&khymics_core::evidence::EvidenceSet>,
    ) -> TokenStream {
        self.expressions.trace_invoke(
            name,
            arguments,
            evidence.unwrap_or(&khymics_core::evidence::EvidenceSet::empty()),
        );
        let mut out = ts(&[
            "Il2CppIntrinsics",
            ".",
            "InvokeVoid",
            "(",
            &Self::string_literal_token(name),
        ]);
        for argument in arguments {
            out.token(",");
            extend_stream(&mut out, self.expressions.emit_residue_argument(argument));
        }
        out.token(")");
        out
    }

    /// C# `SyntaxFactory.Literal(name)` equivalent: quoted, escaped string literal.
    fn string_literal_token(value: &str) -> String {
        let mut out = String::with_capacity(value.len() + 2);
        out.push('"');
        for ch in value.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if c.is_control() => out.push_str(&format!("\\u{:04x}", c as u32)),
                c => out.push(c),
            }
        }
        out.push('"');
        out
    }

    fn is_null_literal(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Constant { value, .. } => matches!(
                value,
                ConstValue::Null
                    | ConstValue::I64(0)
                    | ConstValue::I32(0)
                    | ConstValue::I16(0)
                    | ConstValue::I8(0)
                    | ConstValue::U8(0)
                    | ConstValue::U16(0)
                    | ConstValue::U32(0)
                    | ConstValue::U64(0)
            ),
            _ => false,
        }
    }

    fn is_return_of(block: &StructuredStatement, local: &SemanticExpression) -> bool {
        let statements = match block {
            StructuredStatement::Block { statements, .. } => statements,
            StructuredStatement::Semantic { .. } => {
                return Self::is_return_of_semantic(block, local);
            }
            _ => return false,
        };
        if statements.len() != 1 {
            return false;
        }
        Self::is_return_of_semantic(&statements[0], local)
    }

    fn is_return_of_semantic(statement: &StructuredStatement, local: &SemanticExpression) -> bool {
        let value = match statement {
            StructuredStatement::Semantic { statement, .. } => match &statement.kind {
                SemanticStatementKind::Return { value: Some(v) } => (**v).clone(),
                _ => return false,
            },
            _ => return false,
        };
        let returned = match &value.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "abi.return_cast" && arguments.len() == 1 => arguments[0].clone(),
            _ => value,
        };
        match (&returned.kind, &local.kind) {
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) => a == b,
            _ => false,
        }
    }
}

enum SoleIf {
    If {
        condition: SemanticExpression,
        then: StructuredStatement,
        otherwise: Option<StructuredStatement>,
    },
}

fn otherwise_evidence(otherwise: &Option<StructuredStatement>) -> &'static EvidenceSet {
    // Evidence is only threaded for parity with the C# signatures here;
    // emission reads it from the nodes themselves.
    static EMPTY: std::sync::OnceLock<EvidenceSet> = std::sync::OnceLock::new();
    let _ = otherwise;
    EMPTY.get_or_init(EvidenceSet::empty)
}

fn sole_call_of(block: &StructuredStatement) -> Option<SemanticExpression> {
    let statements = match block {
        StructuredStatement::Block { statements, .. } => statements.as_ref(),
        other => {
            return match other {
                StructuredStatement::Semantic { statement, .. } => match &statement.kind {
                    SemanticStatementKind::Expression { value } => match &value.kind {
                        SemanticExpressionKind::Call { .. } => Some((**value).clone()),
                        _ => None,
                    },
                    _ => None,
                },
                _ => None,
            };
        }
    };
    if statements.len() != 1 {
        return None;
    }
    match &statements[0] {
        StructuredStatement::Semantic { statement, .. } => match &statement.kind {
            SemanticStatementKind::Expression { value } => match &value.kind {
                SemanticExpressionKind::Call { .. } => Some((**value).clone()),
                _ => None,
            },
            _ => None,
        },
        _ => None,
    }
}

fn call_receiver(call: &SemanticExpression) -> Option<&SemanticExpression> {
    match &call.kind {
        SemanticExpressionKind::Call { receiver, .. } => receiver.as_deref(),
        _ => None,
    }
}

impl CSharpStatementEmitter {
    fn emit_switch(&self, statement: &StructuredStatement) -> TokenStream {
        let (selector, cases, default) = match statement {
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => (selector.as_ref(), cases.as_ref(), default.as_ref()),
            _ => return TokenStream::new(),
        };
        let enum_type = self.switch_enum_type(selector, cases);
        let mut sections: Vec<TokenStream> = Vec::new();
        let mut any_includes_default = false;
        for item in cases.iter() {
            let (matches, body, includes_default) = match item {
                StructuredStatement::SwitchCase {
                    matches,
                    body,
                    includes_default,
                    ..
                } => (matches.as_ref(), body.as_ref(), *includes_default),
                _ => continue,
            };
            if includes_default {
                any_includes_default = true;
            }
            let mut section = TokenStream::new();
            for m in matches.iter() {
                section.token("case");
                let mut label = self.emit_switch_match(m, enum_type.as_ref(), selector);
                label = CSharpLiteralSuffix::plain(label);
                extend_stream(&mut section, label);
                section.token(":");
            }
            if includes_default {
                section.token("default");
                section.token(":");
            }
            let body_lines = split_block_statements(&self.emit_block(body));
            extend_stream(&mut section, terminated_section(body_lines));
            sections.push(section);
        }

        // 空的 default 不发。C# 不许控制流从最后一个 case 标签落出去（CS8070），
        // 而没有 default 的 switch 对未匹配值本来就是什么都不做——语义一样，
        // 也更接近源码：越界那一路是编译器给稠密 switch 加的，源码里没写。
        let fallback = terminated_section(split_block_statements(&self.emit_block(default)));
        let fallback_nonempty = !fallback.tokens.is_empty();
        if fallback_nonempty && !any_includes_default {
            let mut section = ts(&["default", ":"]);
            extend_stream(&mut section, fallback);
            sections.push(section);
        }

        let mut out = ts(&["switch", "("]);
        extend_stream(
            &mut out,
            self.emit_switch_selector(selector, enum_type.as_ref()),
        );
        extend_stream(&mut out, ts(&[")", "{"]));
        for section in sections {
            extend_stream(&mut out, section);
        }
        out.token("}");
        out
    }

    /// <summary>
    /// 选择子或 case 已经是枚举定型时，按那个类型发成员名，并把整数选择子
    /// 写成 <c>switch ((E)i)</c>。类型来自结构化层的 GetValues 查找循环或
    /// 选择子自己的枚举定型，不按「哪个枚举碰巧有这些数」猜。
    /// </summary>
    fn switch_enum_type(
        &self,
        selector: &SemanticExpression,
        cases: &[StructuredStatement],
    ) -> Option<TypeKey> {
        if let Some(found) = self.enum_type_of(selector) {
            return Some(found);
        }
        for item in cases.iter() {
            if let StructuredStatement::SwitchCase { matches, .. } = item {
                for m in matches.iter() {
                    if let Some(key) = self.enum_type_of(m) {
                        return Some(key);
                    }
                }
            }
        }
        None
    }

    fn enum_type_of(&self, expression: &SemanticExpression) -> Option<TypeKey> {
        let ty = self.type_of(expression);
        match &ty {
            TypeConstraint::Enum { ty, .. } => Some(ty.clone()),
            TypeConstraint::ManagedValue { ty, .. }
                if self.enums.as_ref().map(|e| e.is_enum(ty)).unwrap_or(false) =>
            {
                Some(ty.clone())
            }
            TypeConstraint::ManagedReference { ty: Some(key), .. }
                if self.enums.as_ref().map(|e| e.is_enum(key)).unwrap_or(false) =>
            {
                Some(key.clone())
            }
            _ => None,
        }
    }

    fn emit_switch_selector(
        &self,
        selector: &SemanticExpression,
        enum_type: Option<&TypeKey>,
    ) -> TokenStream {
        let emitted = self.expressions.emit(selector);
        // 用选择子自己的定型，不用全方法统一后的 TypeOf：查找循环的 i
        // 声明仍是整数，case 被收成枚举之后统一层可能把 i 也并成枚举，
        // 源码写的是 switch ((E)i)。枚举字段 / 返回值按 metadata 定成的是值类型 E（ManagedValue），
        // 和 TypeConstraint.Enum 是同一个类型的两种写法：`switch (GameData.data.BonusType)` 不必再转。
        let Some(enum_key) = enum_type else {
            return emitted;
        };
        if let Some(already) = Self::declared_enum_of(&selector.ty) {
            if TypeKey::same_definition(&already, enum_key) {
                return emitted;
            }
        }
        let mut out = ts(&["("]);
        extend_stream(
            &mut out,
            CSharpTypeRenderer::render(&TypeConstraint::Enum {
                ty: enum_key.clone(),
                underlying: Box::new(TypeConstraint::Integer {
                    width: 32,
                    signedness: Signedness::Signed,
                    evidence: selector.evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                }),
                evidence: selector.evidence.clone(),
            }),
        );
        extend_stream(&mut out, ts(&[")"]));
        extend_stream(&mut out, parenthesize_switch_operand(emitted));
        out
    }

    fn declared_enum_of(ty: &TypeConstraint) -> Option<TypeKey> {
        match ty {
            TypeConstraint::Enum { ty, .. } => Some(ty.clone()),
            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
            _ => None,
        }
    }

    fn peel_widening_selector(expression: &SemanticExpression) -> SemanticExpression {
        let mut current = expression.clone();
        loop {
            let (operator, operand) = match &current.kind {
                SemanticExpressionKind::Unary { operator, operand } => {
                    (operator.clone(), (**operand).clone())
                }
                _ => break,
            };
            if !matches!(
                operator.as_ref(),
                "zero_extend" | "sign_extend" | "int_convert" | "uint_convert" | "cast"
            ) {
                break;
            }
            // !(dst < src) 时才剥：窄于源的截断不是拓宽。
            let narrowing = match (&current.ty, &operand.ty) {
                (
                    TypeConstraint::Integer { width: dst, .. },
                    TypeConstraint::Integer { width: src, .. },
                ) => *dst > 0 && *src > 0 && dst < src,
                _ => false,
            };
            if narrowing {
                break;
            }
            current = operand;
        }
        current
    }

    fn emit_switch_match(
        &self,
        m: &SemanticExpression,
        enum_type: Option<&TypeKey>,
        selector: &SemanticExpression,
    ) -> TokenStream {
        if let (Some(key), SemanticExpressionKind::Constant { .. }) = (enum_type, &m.kind) {
            if let Some(bits) = enum_member_bits(const_value(m)) {
                let _ = bits;
                let underlying = match &m.ty {
                    TypeConstraint::Integer { .. } => m.ty.clone(),
                    _ => TypeConstraint::Integer {
                        width: 32,
                        signedness: Signedness::Signed,
                        evidence: m.evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    },
                };
                let enum_typed = with_type(
                    m,
                    TypeConstraint::Enum {
                        ty: key.clone(),
                        underlying: Box::new(underlying),
                        evidence: m.evidence.clone(),
                    },
                );
                return CSharpExpressionPrimitives::constant(&enum_typed, self.enums.as_deref());
            }
        }

        // 选择子已经是 char（或经无损拓宽转换包装的 char）时，case 立即数按字符写。编译器把
        // switch (c) 编成整数比较，IR 里 case 常是 91 / 125，源码是 '[' / '}'。
        let effective_selector = Self::peel_widening_selector(selector);
        if CSharpTypeRenderer::is_character(&self.type_of(&effective_selector))
            && matches!(&m.kind, SemanticExpressionKind::Constant { .. })
        {
            let char_typed = with_type(
                m,
                TypeConstraint::Integer {
                    width: 16,
                    signedness: Signedness::Unsigned,
                    evidence: m.evidence.clone(),
                    is_character: true,
                    is_zero_literal: false,
                },
            );
            return CSharpExpressionPrimitives::constant(&char_typed, self.enums.as_deref());
        }

        // case 常量的类型是选择子的类型（C# 要求能隐式转换过去）：选择子定成 int 之后，
        // 寄存器宽度留下的 `case 1L:` 编不过（CS0266）。值放不进选择子类型时保持原样。
        if matches!(&m.kind, SemanticExpressionKind::Constant { .. })
            && !matches!(&selector.kind, SemanticExpressionKind::Constant { .. })
        {
            let selector_type = self.type_of(selector);
            if let TypeConstraint::Integer {
                is_character: false,
                ..
            } = &selector_type
            {
                if matches!(m.ty, TypeConstraint::Integer { .. }) {
                    if let Some(typed) =
                        CSharpLiteralTyping::retpe(m, &selector_type, self.enums.as_deref())
                    {
                        return self.expressions.emit(&typed);
                    }
                }
            }
        }

        self.expressions.emit(m)
    }
}

fn parenthesize_switch_operand(expression: TokenStream) -> TokenStream {
    // IdentifierName / Literal / MemberAccess / Invocation / ElementAccess /
    // Cast / Parenthesized / This stay bare; anything else is parenthesized.
    if is_parenthesized(&expression)
        || needs_no_paren(&expression)
        || expression.tokens.first().map(|t| t.text.as_str()) == Some("this")
    {
        expression
    } else {
        parenthesize_if_needed(&expression)
    }
}

/// <summary>
/// C# 禁止非空 case 贯穿到下一节（CS0163）。结构化层漏了 break/goto 时，
/// 这里补 <c>break</c>——语义是离开 switch 落到后面的汇合，不是掉进下一个 case。
/// </summary>
fn terminated_section(statements: Vec<TokenStream>) -> TokenStream {
    let mut out = TokenStream::new();
    let last_is_jump = statements
        .last()
        .map(is_jump_statement_tokens)
        .unwrap_or(false);
    for stmt in statements {
        extend_stream(&mut out, stmt);
    }
    if !last_is_jump {
        extend_stream(&mut out, ts(&["break", ";"]));
    }
    out
}

fn enum_member_bits(value: Option<&ConstValue>) -> Option<u64> {
    // C# `EnumMemberNamer.Bits(constant.Value)` — integer bits of the
    // constant; None for non-integer constants.
    match value {
        Some(ConstValue::I8(v)) => Some(*v as i64 as u64),
        Some(ConstValue::I16(v)) => Some(*v as i64 as u64),
        Some(ConstValue::I32(v)) => Some(*v as i64 as u64),
        Some(ConstValue::I64(v)) => Some(*v as u64),
        Some(ConstValue::U8(v)) => Some(*v as u64),
        Some(ConstValue::U16(v)) => Some(*v as u64),
        Some(ConstValue::U32(v)) => Some(*v as u64),
        Some(ConstValue::U64(v)) => Some(*v),
        Some(ConstValue::Bool(v)) => Some(if *v { 1 } else { 0 }),
        _ => None,
    }
}

impl CSharpStatementEmitter {
    fn emit_for_each(
        &self,
        item: &Option<Arc<SemanticExpression>>,
        collection: &Arc<SemanticExpression>,
        body: &StructuredStatement,
        typed_item: bool,
    ) -> TokenStream {
        let saved_locals = self.expressions.declared_locals_snapshot();
        let result = (|| {
            // 循环变量由 foreach 自己声明；体里没读 Current 时用丢弃名。
            let name: String = match item {
                Some(item_expr) => {
                    if let Some(id) = local_id(item_expr) {
                        self.expressions.add_declared_local(id);
                    }
                    self.names.local(item_expr)
                }
                None => "_".to_string(),
            };

            // 若集合局部因方法内 `is T` / `as T` 类型测试保持为 `object`，但当前 foreach 节点在分支收窄后已带有具体集合类型
            // （如 `if (value is Dictionary<string, object>) foreach (var item in (Dictionary<string, object>)value)`），按节点类型补强转避免 CS1579。
            let collection_stream = {
                let narrowed = match (&collection.kind, &collection.ty) {
                    (
                        SemanticExpressionKind::Local { id, .. },
                        TypeConstraint::ManagedReference {
                            ty: Some(narrowed_key),
                            ..
                        },
                    ) => self
                        .local_types
                        .get(id)
                        .map(|declared| (declared.clone(), narrowed_key.clone())),
                    _ => None,
                };
                match narrowed {
                    Some((declared_collection, narrowed_coll))
                        if CSharpTypeRenderer::render_name(&declared_collection) == "object"
                            && narrowed_coll.full_name() != "System.Object" =>
                    {
                        self.coerce(collection, &collection.ty)
                    }
                    _ => self.expressions.emit(collection),
                }
            };

            let mut out = ts(&["foreach", "("]);
            if typed_item {
                if let Some(item_expr) = item {
                    extend_stream(
                        &mut out,
                        CSharpTypeRenderer::render_storage(&self.type_of(item_expr)),
                    );
                } else {
                    out.token("var");
                }
            } else {
                out.token("var");
            }
            out.token(name);
            extend_stream(&mut out, ts(&["in"]));
            extend_stream(&mut out, collection_stream);
            extend_stream(&mut out, ts(&[")"]));
            extend_stream(&mut out, self.emit_block(body));
            out
        })();
        self.expressions.restore_declared_locals(saved_locals);
        result
    }

    fn emit_using(
        &self,
        resource: &Arc<SemanticExpression>,
        initializer: &Arc<SemanticExpression>,
        body: &StructuredStatement,
        is_lock: bool,
    ) -> TokenStream {
        if is_lock {
            let mut out = ts(&["lock", "("]);
            extend_stream(&mut out, self.expressions.emit(initializer));
            extend_stream(&mut out, ts(&[")"]));
            extend_stream(&mut out, self.emit_block(body));
            return out;
        }

        let saved_locals = self.expressions.declared_locals_snapshot();
        let result = (|| {
            if let Some(id) = local_id(resource) {
                self.expressions.add_declared_local(id);
            }
            let mut out = ts(&["using", "("]);
            extend_stream(
                &mut out,
                CSharpTypeRenderer::render_storage(&self.type_of(resource)),
            );
            out.token(self.names.local(resource));
            extend_stream(&mut out, ts(&["="]));
            extend_stream(&mut out, self.expressions.emit(initializer));
            extend_stream(&mut out, ts(&[")"]));
            extend_stream(&mut out, self.emit_block(body));
            out
        })();
        self.expressions.restore_declared_locals(saved_locals);
        result
    }

    fn emit_for(
        &self,
        initializer: &SemanticStatement,
        condition: &Arc<SemanticExpression>,
        iterator: &SemanticStatement,
        body: &StructuredStatement,
        _evidence: &EvidenceSet,
        extra_initializers: &[SemanticStatement],
        extra_iterators: &[SemanticStatement],
        restated: bool,
    ) -> Vec<TokenStream> {
        let saved_locals = self.expressions.declared_locals_snapshot();
        let mut preceding: Vec<TokenStream> = Vec::new();
        let result = (|| {
            let (init_target, init_value) = match &initializer.kind {
                SemanticStatementKind::Assign { target, value } => {
                    (Some((**target).clone()), Some((**value).clone()))
                }
                _ => (None, None),
            };

            // 先占住循环变量再发射体。体里的 `i = f(i)`（for + continue）若先发射，
            // 会把 `int i` 写进臂里，头部变成非法的 `for (; i < n; i++)`。
            let mut declared_type: Option<TypeConstraint> = None;
            let mut declared_name: Option<String> = None;
            let mut iterator_local: Option<SemanticExpression> = None;
            if let Some(target) = &init_target {
                if matches!(&target.kind, SemanticExpressionKind::Local { .. })
                    && self.expressions.declares(target)
                {
                    iterator_local = Some(target.clone());
                    declared_type = Some(self.type_of(target));
                    declared_name = Some(self.names.local(target));
                }
            }

            let mut extra_declarators: Vec<(String, TokenStream)> = Vec::new();
            let mut extra_init_expressions: Vec<TokenStream> = Vec::new();
            for extra in extra_initializers.iter() {
                let (extra_target, extra_value) = match &extra.kind {
                    SemanticStatementKind::Assign { target, value } => {
                        ((**target).clone(), (**value).clone())
                    }
                    _ => continue,
                };
                if declared_type.is_some()
                    && matches!(&extra_target.kind, SemanticExpressionKind::Local { .. })
                    && self.expressions.declares(&extra_target)
                {
                    let extra_type = self.type_of(&extra_target);
                    let extra_type_text = CSharpTypeRenderer::render_name(&extra_type);
                    let declared_text =
                        CSharpTypeRenderer::render_name(declared_type.as_ref().unwrap());
                    if extra_type_text == declared_text {
                        let init_expr = CSharpLiteralSuffix::plain_for(
                            self.coerce(
                                &self.for_initializer(&extra_value, &extra_target),
                                &extra_type,
                            ),
                            &extra_type_text,
                        );
                        extra_declarators.push((self.names.local(&extra_target), init_expr));
                        continue;
                    }

                    // 不同类型无法放入同一 for 头部声明：提升为紧邻 for 之前的声明语句。
                    let extra_init = CSharpLiteralSuffix::plain_for(
                        self.coerce(
                            &self.for_initializer(&extra_value, &extra_target),
                            &extra_type,
                        ),
                        &extra_type_text,
                    );
                    let mut stmt = TokenStream::new();
                    extend_stream(&mut stmt, CSharpTypeRenderer::render_storage(&extra_type));
                    stmt.token(self.names.local(&extra_target));
                    stmt.token("=");
                    extend_stream(&mut stmt, extra_init);
                    stmt.token(";");
                    preceding.push(stmt);
                    continue;
                }

                if declared_type.is_some() {
                    // 主初值是 Declaration，C# 语法不允许同头部混写普通赋值：提升到 for 之前。
                    let mut stmt = self.assignment(extra);
                    stmt.token(";");
                    preceding.push(stmt);
                } else if matches!(&extra_target.kind, SemanticExpressionKind::Local { .. })
                    && self.expressions.declares(&extra_target)
                {
                    let extra_type = self.type_of(&extra_target);
                    let extra_type_text = CSharpTypeRenderer::render_name(&extra_type);
                    let extra_init = CSharpLiteralSuffix::plain_for(
                        self.coerce(
                            &self.for_initializer(&extra_value, &extra_target),
                            &extra_type,
                        ),
                        &extra_type_text,
                    );
                    let mut stmt = TokenStream::new();
                    extend_stream(&mut stmt, CSharpTypeRenderer::render_storage(&extra_type));
                    stmt.token(self.names.local(&extra_target));
                    stmt.token("=");
                    extend_stream(&mut stmt, extra_init);
                    stmt.token(";");
                    preceding.push(stmt);
                } else {
                    extra_init_expressions.push(self.assignment(extra));
                }
            }

            let mut incrementors: Vec<TokenStream> = vec![self.iterator(iterator)];
            for extra in extra_iterators.iter() {
                incrementors.push(self.iterator(extra));
            }

            let mut for_stream = ts(&["for", "("]);
            if let (Some(declared_ty), Some(declared_nm), Some(it)) =
                (&declared_type, &declared_name, &iterator_local)
            {
                let declared_text = CSharpTypeRenderer::render_name(declared_ty);
                let initializer_expr = CSharpLiteralSuffix::plain_for(
                    self.coerce(
                        &self.for_initializer(&init_value.clone().unwrap(), it),
                        declared_ty,
                    ),
                    &declared_text,
                );
                extend_stream(
                    &mut for_stream,
                    CSharpTypeRenderer::render_storage(declared_ty),
                );
                for_stream.token(declared_nm.clone());
                for_stream.token("=");
                extend_stream(&mut for_stream, initializer_expr);
                for (extra_name, extra_init) in extra_declarators.into_iter() {
                    for_stream.token(",");
                    for_stream.token(extra_name);
                    for_stream.token("=");
                    extend_stream(&mut for_stream, extra_init);
                }
            } else if restated {
                // 循环变量在 for 之前已经是这个值（StructuredForInitializers）：查找循环在表后还要用下标，
                // 初值留在前面，头部不再写。不是重述的照写赋值——变量在前面声明过不等于值已经在了。
                for (i, expr) in extra_init_expressions.into_iter().enumerate() {
                    if i > 0 {
                        for_stream.token(",");
                    }
                    extend_stream(&mut for_stream, expr);
                }
            } else {
                let mut first = true;
                let mut head = self.assignment(initializer);
                if !first {
                    let _ = &mut head;
                }
                first = false;
                let _ = first;
                extend_stream(&mut for_stream, head);
                for expr in extra_init_expressions.into_iter() {
                    for_stream.token(",");
                    extend_stream(&mut for_stream, expr);
                }
            }
            for_stream.token(";");
            extend_stream(&mut for_stream, self.emit_condition(condition));
            for_stream.token(";");
            for (i, inc) in incrementors.into_iter().enumerate() {
                if i > 0 {
                    for_stream.token(",");
                }
                extend_stream(&mut for_stream, inc);
            }
            extend_stream(&mut for_stream, ts(&[")"]));
            extend_stream(&mut for_stream, self.emit_block(body));
            preceding.push(for_stream);
            preceding.clone()
        })();
        self.expressions.restore_declared_locals(saved_locals);
        let _ = &mut preceding;
        result
    }

    /// <summary>
    /// <c>for (int i = 1L; …)</c> 编不过。ARM64 初值是 64 位立即数，循环变量已经
    /// 收成 int 时按存储类型重写字面量。
    /// </summary>
    fn for_initializer(
        &self,
        value: &SemanticExpression,
        iterator: &SemanticExpression,
    ) -> SemanticExpression {
        if matches!(&value.kind, SemanticExpressionKind::Constant { .. }) {
            if let Some(retyped) =
                CSharpLiteralTyping::retpe(value, &self.type_of(iterator), self.enums.as_deref())
            {
                return retyped;
            }
        }
        value.clone()
    }

    fn assignment(&self, assign: &SemanticStatement) -> TokenStream {
        // C#: AssignmentExpression(SimpleAssignment, EmitStorage(target), Coerce(value, TypeOf(target)))
        let (target, value) = match &assign.kind {
            SemanticStatementKind::Assign { target, value } => {
                ((**target).clone(), (**value).clone())
            }
            _ => return ts(&[";"]),
        };
        let mut out = self.expressions.emit_storage(&target);
        out.token("=");
        extend_stream(&mut out, self.coerce(&value, &self.type_of(&target)));
        out
    }

    /// <summary>
    /// 步进位上同样把 <c>i = i + 1</c> 收成 <c>i++</c>；那里只能放表达式，所以复用
    /// <see cref="TryEmitSelfUpdate"/> 生成的语句再把表达式取回来。
    /// </summary>
    fn iterator(&self, iterator: &SemanticStatement) -> TokenStream {
        if let Some(compact) = self.try_emit_self_update(iterator) {
            return trim_trailing_semicolon(compact);
        }
        self.assignment(iterator)
    }
}

fn trim_trailing_semicolon(mut stream: TokenStream) -> TokenStream {
    if stream.tokens.last().map(|t| t.text.as_str()) == Some(";") {
        stream.tokens.pop();
    }
    stream
}

// ---------------------------------------------------------------------------
// Local mirrors of `ConstantPoolFolding.TryIntegerBitsForEmit` /
// `TryNiceFloat` (Semantics wave owns the full port; the statement emitter
// only needs the emit-side float-literal decode used by `Coerce`).
// ---------------------------------------------------------------------------

pub(crate) fn ts_string(text: &str) -> TokenStream {
    let mut stream = TokenStream::new();
    stream.token(text.to_string());
    stream
}

fn try_integer_bits_for_emit(value: Option<&ConstValue>) -> Option<u32> {
    // C# TryIntegerBitsForEmit: null -> null, else TryIntegerBits.
    match value {
        None => None,
        Some(ConstValue::I32(v)) => Some(*v as u32),
        Some(ConstValue::U32(v)) => Some(*v),
        Some(ConstValue::I64(v)) if *v >= i32::MIN as i64 && *v <= u32::MAX as i64 => {
            Some(*v as u32)
        }
        Some(ConstValue::U64(v)) if *v <= u32::MAX as u64 => Some(*v as u32),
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
    // MaxValue 超出下面的幅度门，但位型是编译器写出来的哨兵，不是指针。
    if is_well_known_float(value) {
        return Some(value);
    }
    let magnitude = value.abs();
    if magnitude < 1e-8 || magnitude > 1e7 {
        return None;
    }
    // 用最短往返有效数字上限（<= 6 位）兜底…
    // NOTE: Rust `Display` for f32 is the shortest round-trip decimal
    // (no exponent form), unlike C# "R"; inside the 1e-8..1e7 magnitude
    // gate the significant-digit count agrees.
    if significant_digits(&format!("{value}")) <= 6 {
        return Some(value);
    }
    if is_well_known_float(value) || is_simple_ratio(value) {
        Some(value)
    } else {
        None
    }
}

fn significant_digits(text: &str) -> usize {
    let mantissa = text
        .split(['E', 'e'])
        .next()
        .unwrap_or(text)
        .trim_start_matches(['-', '+'])
        .replace('.', "");
    mantissa.trim_matches('0').len()
}

fn bits_near(left: i32, right: i32, slack: i32) -> bool {
    // 比较 IEEE 位型时不能用 `Math.Abs(long)`：差正好是 `long.MinValue` 时会抛 OverflowException…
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

fn is_well_known_float(value: f32) -> bool {
    let bits = value.to_bits() as i32;
    for known in well_known_floats() {
        if bits_near(bits, known.to_bits() as i32, 2)
            || bits_near(bits, (-known).to_bits() as i32, 2)
        {
            return true;
        }
    }
    false
}

fn is_simple_ratio(value: f32) -> bool {
    let bits = value.to_bits() as i32;
    for denominator in 2..=360i32 {
        for numerator in 1..=16i32 {
            if same_float_bits(bits, numerator as f32 / denominator as f32)
                || same_float_bits(bits, -(numerator as f32) / denominator as f32)
            {
                return true;
            }
        }
    }
    for denominator in [512i32, 1000, 1024] {
        for numerator in 1..=16i32 {
            if same_float_bits(bits, numerator as f32 / denominator as f32)
                || same_float_bits(bits, -(numerator as f32) / denominator as f32)
            {
                return true;
            }
        }
    }
    false
}

fn same_float_bits(bits: i32, candidate: f32) -> bool {
    bits_near(bits, candidate.to_bits() as i32, 1)
}

/// C# / Unity 会写进常量表的角常量：π、π/2、2π，以及度↔弧度。
fn well_known_floats() -> [f32; 18] {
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
        // Roslyn 会把 Mathf.Sqrt(2f) 折进 rodata…
        (2.0f32.sqrt() - 1.0),
        2.0f32.sqrt(),
        2.0f32.sqrt() / 2.0,
        4.0 * (2.0f32.sqrt() - 1.0) / 3.0,
        f32::MAX,
        1e-5,
        1e-6,
        1e-7,
    ]
}
