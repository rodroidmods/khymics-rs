//! Port of `Khymics.Decompiler/Emit/CSharpLiteralSuffix.cs`.
//!
//! Roslyn mapping: every `ExpressionSyntax` becomes a `khymics_cst::
//! TokenStream` carrying identical text (a negated literal is the two
//! tokens `-` + literal; a fresh `SyntaxFactory.Literal(written)` is the
//! single token carrying `written`'s Roslyn text). `written_type` in C#
//! is `Func<ExpressionSyntax, string?>`; here it is
//! `&dyn Fn(&TokenStream) -> Option<String>` — the operand-stream form
//! the expression emitter's own mirrors already use. C# preserves trivia
//! on reused nodes (`WithOperand`, `WithLeft/Right`); token streams carry
//! trivia on the tokens and are cloned wholesale here, so it comes along.
//!
//! 整数字面量的后缀（<c>4UL</c>、<c>0L</c>、<c>8U</c>）。C# 里 int 常量在范围内能隐式转到 uint / long / ulong，
//! 目标类型已经定了的位置上（同类型的另一个操作数、声明的类型、形参）后缀不改变任何东西，源码也不这么写。
//! 这里只改写法，值和类型都由调用方保证：调用方判定「这个位置的类型与后缀说的相同」才来要 <see cref="Plain"/>。

use khymics_cst::{Token, TokenStream};

use super::csharp_coercion::CSharpCoercion;

pub struct CSharpLiteralSuffix;

impl CSharpLiteralSuffix {
    /// 字面量后缀说的类型（<c>uint</c> / <c>long</c> / <c>ulong</c>）；不是带后缀的整数字面量为 null。负数（<c>-1L</c>）是取负套着字面量，一样认。
    pub fn type_name(expression: &TokenStream) -> Option<&'static str> {
        let owned;
        let literal: &TokenStream = match negated(expression) {
            Some((_, magnitude)) => {
                owned = magnitude;
                &owned
            }
            None => expression,
        };
        match numeric_value_kind(single_token_text(literal)?) {
            Some(NumericKind::UInt(_)) => Some("uint"),
            Some(NumericKind::Long(_)) => Some("long"),
            Some(NumericKind::ULong(_)) => Some("ulong"),
            _ => None,
        }
    }

    /// 同一个数不带后缀的写法；写成 int 放不下（<c>4294967295L</c>）时原样返回。
    ///
    /// By-value per the stub contract (callers in the statement/expression
    /// emitters move the stream in); `plain_ref` is the borrowing core.
    pub fn plain(expression: TokenStream) -> TokenStream {
        Self::plain_ref(&expression)
    }

    fn plain_ref(expression: &TokenStream) -> TokenStream {
        // `-1L` → `-1`：里面的字面量去掉后缀，取负留着（int.MinValue 的绝对值写不成 int 字面量，不动）。
        if let Some((minus, magnitude)) = negated(expression) {
            let plain_magnitude = Self::plain_ref(&magnitude);
            return if plain_magnitude.tokens.len() == 1
                && plain_magnitude.tokens[0]
                    .text
                    .parse::<i64>()
                    .is_ok_and(|value| value >= 0)
            {
                // C# `negative.WithOperand(plainMagnitude)`: the `-` token
                // (trivia included) stays, the magnitude stream is swapped in.
                let mut out = TokenStream::new();
                out.tokens.push(minus.clone());
                out.tokens.extend(plain_magnitude.tokens);
                out
            } else {
                expression.clone()
            };
        }

        let Some(text) = single_token_text(expression) else {
            return expression.clone();
        };
        // `SyntaxFactory.Literal(written)`: the plain int is written from
        // its value, so any source spelling (hex, separators) collapses to
        // the decimal text exactly as Roslyn's `Literal(int)` does.
        let plain_value = match numeric_value_kind(text) {
            Some(NumericKind::UInt(number)) if number <= i32::MAX as u32 => number as i32,
            Some(NumericKind::Long(number))
                if (i32::MIN as i64..=i32::MAX as i64).contains(&number) =>
            {
                number as i32
            }
            Some(NumericKind::ULong(number)) if number <= i32::MAX as u64 => number as i32,
            _ => return expression.clone(),
        };
        let mut stream = TokenStream::new();
        stream.token(plain_value.to_string());
        stream
    }

    /// 值赋给 <paramref name="target"/> 类型的那一侧：后缀说的正是这个类型时不写。
    ///
    /// By-value per the stub contract; `plain_for_ref` is the borrowing core
    /// `plain_in` uses.
    pub fn plain_for(expression: TokenStream, target: &str) -> TokenStream {
        Self::plain_for_ref(&expression, target)
    }

    fn plain_for_ref(expression: &TokenStream, target: &str) -> TokenStream {
        if matches!(target, "double" | "float") {
            return as_floating(expression, target);
        }

        if Self::type_name(expression) != Some(target) {
            return expression.clone();
        }

        // 写成 int 放不下、uint 放得下的（`long x = 4294967295;`）：不带后缀的字面量本身就能隐式转到 long / ulong。
        let plain = Self::plain_ref(expression);
        if is_same_stream(&plain, expression)
            && matches!(target, "long" | "ulong")
            && let Some(text) = single_token_text(expression)
            && matches!(
                numeric_value_kind(text),
                Some(NumericKind::Long(_)) | Some(NumericKind::ULong(_))
            )
            && let Some(magnitude) = integer_literal_magnitude(text)
            && magnitude <= u32::MAX as u64
        {
            // C# `Convert.ToDecimal(value)` gated to `[0, uint.MaxValue]`
            // (a non-negative long literal, or any ulong literal in that
            // range), then `Literal(Convert.ToString(value, Invariant),
            // (uint)value)` — same decimal text, uint value.
            let mut stream = TokenStream::new();
            stream.token(magnitude.to_string());
            return stream;
        }
        plain
    }

    /// 二元运算里的字面量。比较（<c>==</c>、<c>&lt;</c> 这些）两侧按数值比，非负的常量写成 int 结果不变；
    /// 算术和位运算的结果类型跟着操作数走，只有另一侧正好是后缀说的类型时才不写。移位不动：左操作数定宽度（<c>1L &lt;&lt; n</c>）。
    ///
    /// Token form of `PlainIn(BinaryExpressionSyntax, Func<…>)`: the
    /// caller (the expression emitter) supplies the operator token and
    /// the two operand streams plus the `written_type` probe, and gets
    /// the rewritten operand pair back — the C# `WithLeft`/`WithRight`
    /// result. This is the face the emitter's local `plain_in_binary`
    /// mirror re-points to.
    pub fn plain_in(
        operator: &str,
        left: &TokenStream,
        right: &TokenStream,
        written_type: &dyn Fn(&TokenStream) -> Option<String>,
    ) -> (TokenStream, TokenStream) {
        if matches!(operator, "<<" | ">>" | ">>>") {
            return (left.clone(), right.clone());
        }

        let left_type = Self::type_name(left);
        let right_type = Self::type_name(right);
        if left_type.is_none() == right_type.is_none() {
            return (left.clone(), right.clone());
        }

        let (literal, other, literal_is_left) = if left_type.is_some() {
            (left, right, true)
        } else {
            (right, left, false)
        };
        let comparison = matches!(operator, "==" | "!=" | "<" | "<=" | ">" | ">=");
        let other_type = written_type(other);
        if comparison {
            if is_negative(literal)
                || other_type
                    .as_deref()
                    .is_some_and(|name| !CSharpCoercion::is_numeric_name(name))
            {
                return (left.clone(), right.clone());
            }
        } else if other_type.as_deref() != Self::type_name(literal) {
            return (left.clone(), right.clone());
        }

        let plain = Self::plain_ref(literal);
        if literal_is_left {
            (plain, right.clone())
        } else {
            (left.clone(), plain)
        }
    }

    /// 显式数值转换下的字面量（<c>(nint)0L</c>、<c>(short)2L</c>）：常量转换只看值（ECMA-334 §10.3.2），<c>(T)0L</c> 与 <c>(T)0</c> 是同一个常量，
    /// 溢出检查也按值做；后缀只是立即数从 64 位寄存器里取出来的痕迹。目标只限数值类型（含 nint / nuint）：
    /// 转到 object、接口、类型形参是装箱，装进去的类型就是字面量的类型，后缀不能去。
    ///
    /// Token form of `PlainUnderNumericCasts<TNode>(TNode)`: scans the
    /// whole stream for cast-shaped prefixes `(T)operand` whose `T` is a
    /// numeric type and rewrites the operand via `Plain`, to any depth
    /// (the C# `NumericCastOperands` rewriter visits children first).
    /// Parenthesized operands keep their parentheses, as in C#.
    pub fn plain_under_numeric_casts(root: TokenStream) -> TokenStream {
        let tokens = root.tokens;
        let mut out: Vec<Token> = Vec::with_capacity(tokens.len());
        let mut index = 0usize;
        while index < tokens.len() {
            if tokens[index].text == "("
                && let Some(close) = matching_close(&tokens, index)
                && close + 1 < tokens.len()
                && is_numeric_type_text(&concat(&tokens[index + 1..close]))
            {
                // The cast operand: a parenthesized expression or a single
                // unary expression (the casts the emitter writes always
                // bind one unary expression; wider shapes are untouched).
                let operand_start = close + 1;
                let (operand_end, parenthesized) = if tokens[operand_start].text == "("
                    && let Some(inner_close) = matching_close(&tokens, operand_start)
                {
                    (inner_close + 1, true)
                } else {
                    (cast_operand_end(&tokens, operand_start), false)
                };
                if operand_end > operand_start {
                    let operand = TokenStream {
                        tokens: tokens[operand_start..operand_end].to_vec(),
                    };
                    let plain = if parenthesized {
                        let inner = TokenStream {
                            tokens: operand.tokens[1..operand.tokens.len() - 1].to_vec(),
                        };
                        let plain_inner = Self::plain_ref(&inner);
                        if is_same_stream(&plain_inner, &inner) {
                            operand.clone()
                        } else {
                            let mut wrapped = TokenStream::new();
                            wrapped.tokens.push(operand.tokens[0].clone());
                            wrapped.tokens.extend(plain_inner.tokens);
                            wrapped
                                .tokens
                                .push(operand.tokens[operand.tokens.len() - 1].clone());
                            wrapped
                        }
                    } else {
                        Self::plain_ref(&operand)
                    };
                    if !is_same_stream(&plain, &operand) {
                        out.extend_from_slice(&tokens[index..operand_start]);
                        out.extend(plain.tokens);
                        index = operand_end;
                        continue;
                    }
                }
            }
            out.push(tokens[index].clone());
            index += 1;
        }
        TokenStream { tokens: out }
    }
}

// ---------------------------------------------------------------------------
// Helpers.
// ---------------------------------------------------------------------------

/// Splits `-<literal>` into the `-` token and the magnitude stream. The
/// C# pattern requires the operand to be a `LiteralExpressionSyntax`, so
/// a `-` in front of anything wider (two or more tokens, or a
/// parenthesized operand) does not qualify.
fn negated(expression: &TokenStream) -> Option<(&Token, TokenStream)> {
    if expression.tokens.len() == 2 && expression.tokens[0].text == "-" {
        Some((
            &expression.tokens[0],
            TokenStream {
                tokens: expression.tokens[1..].to_vec(),
            },
        ))
    } else {
        None
    }
}

fn is_negative(literal: &TokenStream) -> bool {
    // C#: `literal is LiteralExpressionSyntax { Token.Value: long and < 0 }
    // || !ReferenceEquals(Unsigned(literal), literal)` — the second clause
    // is "the literal was negated". The first clause (a negative long
    // literal token, which Roslyn source text never produces) has one
    // token-text equivalent: a single token parsing as a negative long.
    if negated(literal).is_some() {
        return true;
    }
    single_token_text(literal)
        .and_then(|text| text.parse::<i64>().ok())
        .is_some_and(|value| value < 0)
}

fn single_token_text(stream: &TokenStream) -> Option<&str> {
    if stream.tokens.len() == 1 {
        Some(stream.tokens[0].text.as_str())
    } else {
        None
    }
}

fn is_same_stream(left: &TokenStream, right: &TokenStream) -> bool {
    left.tokens == right.tokens
}

fn concat(tokens: &[Token]) -> String {
    let mut out = String::new();
    for token in tokens {
        out.push_str(&token.text);
    }
    out
}

/// The typed value `SyntaxFactory.Literal(...)` would have put in
/// `Token.Value` for this numeric literal text, reduced to the four
/// integer shapes the C# switches distinguish. `None` for anything else
/// (float/double literals, identifiers, member names) — those never
/// match the C# `uint`/`long`/`ulong` arms.
///
/// Roslyn's typing ladder for a C# integer literal: no suffix → the
/// first of int/uint/long/ulong that fits; `U` → uint/ulong; `L` →
/// long/ulong; `UL` → ulong. Hex literals follow the same ladder on the
/// unsigned magnitude.
#[derive(Clone, Copy, Debug)]
enum NumericKind {
    Int,
    UInt(u32),
    Long(i64),
    ULong(u64),
}

fn numeric_value_kind(text: &str) -> Option<NumericKind> {
    let suffix = split_suffix(text)?.1;
    let magnitude = integer_literal_magnitude(text)?;
    Some(match suffix.to_ascii_lowercase().as_str() {
        "" => {
            if magnitude <= i32::MAX as u64 {
                NumericKind::Int
            } else if magnitude <= u32::MAX as u64 {
                NumericKind::UInt(magnitude as u32)
            } else if magnitude <= i64::MAX as u64 {
                NumericKind::Long(magnitude as i64)
            } else {
                NumericKind::ULong(magnitude)
            }
        }
        "u" => {
            if magnitude <= u32::MAX as u64 {
                NumericKind::UInt(magnitude as u32)
            } else {
                NumericKind::ULong(magnitude)
            }
        }
        "l" => {
            if magnitude <= i64::MAX as u64 {
                NumericKind::Long(magnitude as i64)
            } else {
                NumericKind::ULong(magnitude)
            }
        }
        "ul" | "lu" => NumericKind::ULong(magnitude),
        _ => return None,
    })
}

/// The unsigned magnitude of an integer literal token (separators
/// removed, hex decoded); `None` for non-integer text.
fn integer_literal_magnitude(text: &str) -> Option<u64> {
    let (core, _) = split_suffix(text)?;
    let cleaned: String = core.chars().filter(|c| *c != '_').collect();
    match cleaned
        .strip_prefix("0b")
        .or_else(|| cleaned.strip_prefix("0B"))
    {
        Some(binary) => {
            if binary.is_empty() {
                None
            } else {
                u64::from_str_radix(binary, 2).ok()
            }
        }
        None => match cleaned
            .strip_prefix("0x")
            .or_else(|| cleaned.strip_prefix("0X"))
        {
            Some(hex) => {
                if hex.is_empty() {
                    None
                } else {
                    u64::from_str_radix(hex, 16).ok()
                }
            }
            None => {
                if cleaned.is_empty() || !cleaned.bytes().all(|b| b.is_ascii_digit()) {
                    None
                } else {
                    cleaned.parse::<u64>().ok()
                }
            }
        },
    }
}

/// Splits a numeric-literal token into its digit core and suffix.
/// Returns `None` for tokens that are not integer literals at all
/// (float text, identifiers, `int.MaxValue`).
fn split_suffix(text: &str) -> Option<(&str, &str)> {
    let rest = text.strip_prefix("0x").or_else(|| text.strip_prefix("0X"));
    // C# binary literals (`0b1010L`): the same typing ladder as decimal.
    if let Some(binary) = text.strip_prefix("0b").or_else(|| text.strip_prefix("0B")) {
        let end = binary
            .chars()
            .take_while(|c| *c == '0' || *c == '1' || *c == '_')
            .map(|c| c.len_utf8())
            .sum::<usize>();
        if end == 0 {
            return None;
        }
        let core_end = 2 + end;
        let suffix = &text[core_end..];
        if !suffix.is_empty()
            && !matches!(
                suffix.to_ascii_lowercase().as_str(),
                "u" | "l" | "ul" | "lu"
            )
        {
            return None;
        }
        return Some((&text[..core_end], suffix));
    }
    let core_end = match rest {
        Some(hex) => {
            let end = hex
                .chars()
                .take_while(|c| c.is_ascii_hexdigit() || *c == '_')
                .map(|c| c.len_utf8())
                .sum::<usize>();
            if end == 0 {
                return None;
            }
            2 + end
        }
        None => {
            let end = text
                .chars()
                .take_while(|c| c.is_ascii_digit() || *c == '_')
                .map(|c| c.len_utf8())
                .sum::<usize>();
            if end == 0 {
                return None;
            }
            end
        }
    };
    let suffix = &text[core_end..];
    // A float-ish or malformed token ("1.5", "1e3", "1f", "12abc") is not
    // an integer literal for the C# `switch` — its `Token.Value` type
    // would be double/float, or it would not lex as one token at all.
    if !suffix.is_empty()
        && !matches!(
            suffix.to_ascii_lowercase().as_str(),
            "u" | "l" | "ul" | "lu"
        )
    {
        return None;
    }
    Some((&text[..core_end], suffix))
}

/// Token version of the cast operand extent: one unary expression — a
/// primary plus its postfix chain (member access, invocation, indexing,
/// generic angle list) — stopping at the first token that cannot
/// continue it at this level.
fn cast_operand_end(tokens: &[Token], start: usize) -> usize {
    let mut index = start;
    let mut expect_operand = true;
    while index < tokens.len() {
        let text = tokens[index].text.as_str();
        if expect_operand {
            if text == "(" {
                match matching_close(tokens, index) {
                    Some(close) => index = close + 1,
                    None => return tokens.len(),
                }
                expect_operand = false;
            } else if matches!(text, "-" | "+" | "!" | "~") {
                index += 1;
            } else {
                // A primary token (literal / identifier / keyword type).
                index += 1;
                expect_operand = false;
            }
            continue;
        }
        match text {
            "." => {
                index += 1;
                expect_operand = true;
            }
            "(" | "[" => match matching_close(tokens, index) {
                Some(close) => index = close + 1,
                None => return tokens.len(),
            },
            "<" => match matching_close_generic(tokens, index) {
                Some(close) => index = close + 1,
                None => break,
            },
            _ => break,
        }
    }
    index
}

/// Index of the token matching the opener at `open_at` (`(`/`[`/`{`), or
/// `None` when unbalanced. (The emitter's own mirror lives in
/// `csharp_statement_emitter::matching_close`; duplicated here so this
/// module stays free of the statement emitter's surface.)
fn matching_close(tokens: &[Token], open_at: usize) -> Option<usize> {
    let open = tokens[open_at].text.as_str();
    let close = match open {
        "(" => ")",
        "[" => "]",
        "{" => "}",
        _ => return None,
    };
    let mut depth = 0i32;
    for (index, token) in tokens.iter().enumerate().skip(open_at) {
        if token.text == open {
            depth += 1;
        } else if token.text == close {
            depth -= 1;
            if depth == 0 {
                return Some(index);
            }
        }
    }
    None
}

/// Matching `>` for a generic angle bracket opened at `open_at`, counting
/// nested `<`/`>` (the token stream keeps them single — see
/// `token_stream_from_text`).
fn matching_close_generic(tokens: &[Token], open_at: usize) -> Option<usize> {
    let mut depth = 0i32;
    for (index, token) in tokens.iter().enumerate().skip(open_at) {
        match token.text.as_str() {
            "<" => depth += 1,
            ">" => {
                depth -= 1;
                if depth == 0 {
                    return Some(index);
                }
            }
            _ => {}
        }
    }
    None
}

/// C# `IsNumericType`: a predefined numeric keyword type, or the
/// identifiers `nint` / `nuint`.
fn is_numeric_type_text(text: &str) -> bool {
    matches!(
        text,
        "sbyte"
            | "byte"
            | "short"
            | "ushort"
            | "int"
            | "uint"
            | "long"
            | "ulong"
            | "char"
            | "float"
            | "double"
            | "decimal"
            | "nint"
            | "nuint"
    )
}

// ---------------------------------------------------------------------------
// `AsFloating` — the float arm of `PlainFor`.
// ---------------------------------------------------------------------------

/// 浮点位置上的小整数字面量（<c>double bombCount = 50L</c>）就是那个数：写成浮点。大的留给按位串解释的那一层，这里不猜。
fn as_floating(expression: &TokenStream, target: &str) -> TokenStream {
    if let Some((minus, magnitude)) = negated(expression) {
        let converted = as_floating(&magnitude, target);
        // C#: keep the negation only when the conversion produced a
        // float/double literal. `as_floating` only ever rewrites integer
        // literals, so "changed" is exactly that test.
        return if is_same_stream(&converted, &magnitude) {
            expression.clone()
        } else {
            let mut out = TokenStream::new();
            out.tokens.push(minus.clone());
            out.tokens.extend(converted.tokens);
            out
        };
    }

    let Some(text) = single_token_text(expression) else {
        return expression.clone();
    };
    // C# `Convert.ToDecimal(Token.Value)` for int/uint/long/ulong values,
    // gated to [-2^24, 2^24]; a magnitude beyond i64 is out of range (and
    // out of `decimal`'s exact integer reach for the gate's purpose).
    let Some(value) = integer_literal_magnitude(text).and_then(|m| i64::try_from(m).ok()) else {
        return expression.clone();
    };
    if !(-16_777_216..=16_777_216).contains(&value) {
        return expression.clone();
    }

    // `value.ToString(InvariantCulture)` where value is the decimal, then
    // `Literal(text + ".0", (double)value)` /
    // `Literal(text + "f", (float)value)`.
    //
    // Float-spelling note (PORT_ROADMAP item 6): the spelling here comes
    // from the integer's own decimal text, never from a float `Display`,
    // so Rust and C# agree byte-for-byte ("50.0", "-3f", "16777216.0").
    // No float formatting is involved on this path at all; the one place
    // a float value's text is consulted anywhere in these three files is
    // the `TryNiceFloat` digit count in `csharp_literal_typing`, whose
    // 1e-8..1e7 gate keeps Rust `Display` and C# `"R"` in agreement.
    let text = value.to_string();
    let mut stream = TokenStream::new();
    stream.token(if target == "double" {
        format!("{text}.0")
    } else {
        format!("{text}f")
    });
    stream
}
