//! Port of `Khymics.Decompiler/Emit/CSharpRankSpacing.cs` — adapted to the
//! `khymics_cst::TokenStream` pipeline.
//!
//! The C# pass runs on the *rendered source text* (`SyntaxFactory.ParseTokens`)
//! because it must never touch string/char literal or comment contents.
//! The Rust caller feeds this pass the rendered unit text (the E1 stub
//! contract is `tighten(_text: &str) -> String`), so the same discipline
//! is kept here, with one deliberate adaptation:
//!
//! - The text is re-lexed with the type renderer's lexer
//!   (`token_stream_from_text`), which keeps a whole literal — quotes
//!   included — as one token and comments as trivia. Whitespace between
//!   cells is *dropped* by that lexer, so Roslyn's
//!   `TrailingTrivia == [" "]` test is recovered as a *position* test on
//!   the original text: each cell's span is found by scanning for its
//!   text in order, and "exactly one trailing space" is checked against
//!   the gap between this cell's end and the trivia/next cell that
//!   follows it. A cell with a comment after it never counts (the gap
//!   holds the comment, not a bare space) — exactly like Roslyn, whose
//!   trailing trivia list would hold the comment instead of the space.
//! - The rewrite itself is done on the *original text*: the planned
//!   single spaces are deleted by offset, so every other byte —
//!   newlines, indentation, comment trivia — survives untouched. This
//!   is the faithful analogue of the C# `StringBuilder` rebuild.

use super::csharp_type_renderer::token_stream_from_text;

pub struct CSharpRankSpacing;

impl CSharpRankSpacing {
    /// C# `Tighten(string source)`.
    pub fn tighten(source: &str) -> String {
        // C#: `string.IsNullOrEmpty(source) || (!source.Contains(", ") && !source.Contains("? )"))`
        // — the ordinal `Contains` is over the whole text, literals included
        // (it is only a fast-path gate; the token scan below is what decides).
        if source.is_empty() || (!source.contains(", ") && !source.contains("? )")) {
            return source.to_string();
        }

        let stream = token_stream_from_text(source);
        let tokens = &stream.tokens;
        if tokens.is_empty() {
            return source.to_string();
        }

        // Byte span of each cell in `source`, found in order. Cells whose
        // text cannot be located in order (an empty trailing-comment cell)
        // get the zero span and simply never participate.
        let spans = cell_spans(source, tokens);

        // Byte offsets of the single spaces to delete.
        let mut delete: Vec<usize> = Vec::new();
        let mut i = 0usize;
        while i < tokens.len() {
            // 1) 数组秩说明符 `[ , ... , ]`：只含连续逗号且直接以 `]` 闭合，去掉逗号后的空白。
            if tokens[i].text == "[" {
                let mut j = i + 1;
                while j < tokens.len() && tokens[j].text == "," {
                    j += 1;
                }
                if j > i + 1 && j < tokens.len() && tokens[j].text == "]" {
                    for k in (i + 1)..j {
                        if let Some(at) = single_trailing_space(source, &spans, k, tokens) {
                            delete.push(at);
                        }
                    }
                    i = j;
                    continue;
                }
            }

            // 2) 可空类型末尾 `? )`（如 `default(DateTime? )`、`typeof(int? )`、`(int? )x`）：
            // 在合法 C# 中 `?` 紧跟 `)` 只可能出现在可空类型说明符上，绝不会是三元运算符。
            if tokens[i].text == "?" && i + 1 < tokens.len() && tokens[i + 1].text == ")" {
                if let Some(at) = single_trailing_space(source, &spans, i, tokens) {
                    delete.push(at);
                }
            }
            i += 1;
        }

        if delete.is_empty() {
            return source.to_string();
        }

        delete.sort_unstable();
        let mut out = String::with_capacity(source.len() - delete.len());
        let mut cursor = 0usize;
        for at in delete {
            out.push_str(&source[cursor..at]);
            cursor = at + 1;
        }
        out.push_str(&source[cursor..]);
        out
    }
}

/// `(byte_start, byte_end)` of every cell, located left-to-right in
/// `source`. An empty cell (trailing comments with no following token)
/// spans nothing at the scan position.
fn cell_spans(source: &str, tokens: &[khymics_cst::Token]) -> Vec<(usize, usize)> {
    let mut spans = Vec::with_capacity(tokens.len());
    let mut cursor = 0usize;
    for token in tokens {
        if token.text.is_empty() {
            spans.push((cursor, cursor));
            continue;
        }
        match source[cursor..].find(&token.text) {
            Some(rel) => {
                let start = cursor + rel;
                spans.push((start, start + token.text.len()));
                cursor = start + token.text.len();
            }
            None => spans.push((cursor, cursor)),
        }
    }
    spans
}

/// The byte offset of the single space in cell `index`'s trailing trivia,
/// if it is exactly one space (C# `HasSingleTrailingSpace`): the gap
/// between this cell's end and the next cell's start holds nothing but
/// that one space — no comment, no newline. A cell with any trailing
/// trivia in the token stream never qualifies (Roslyn would list the
/// comment in its trailing trivia, not the space).
fn single_trailing_space(
    source: &str,
    spans: &[(usize, usize)],
    index: usize,
    tokens: &[khymics_cst::Token],
) -> Option<usize> {
    if !tokens[index].trailing.is_empty() {
        return None;
    }
    let end = spans[index].1;
    let next_start = if index + 1 < tokens.len() {
        spans[index + 1].0
    } else {
        source.len()
    };
    if &source[end..next_start] == " " {
        Some(end)
    } else {
        None
    }
}
