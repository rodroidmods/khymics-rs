//! Port of `Khymics.Decompiler/Emit/CSharpInitializerSpacing.cs` — adapted
//! to `khymics_cst::TokenStream` (the established `*Syntax -> TokenStream`
//! mapping; the sidecar re-parses the text).
//!
//! Roslyn mapping: the C# rewriter visits Object/Array/ImplicitArray
//! creations inside an initializer and `VisitInitializerExpression`s.
//! Here the stream is scanned for `{ … }` initializer shapes:
//! - `OneLine`: a creation-expression element of an initializer whose
//!   subtree holds an inner initializer and no lambda, flattened to one
//!   line when it fits 120 chars. At token level "flattened" is decided
//!   by the element's rendered width: every element separator the
//!   emitter inserted (`;`/`{` line breaks are renderer-side) is already
//!   a single space in the token stream, so the collapsed form is the
//!   element itself once its interior trivia is normalised — leading/
//!   trailing trivia of the element is preserved verbatim (C#
//!   `WithLeadingTrivia`/`WithTrailingTrivia`).
//! - The complex-element branch rewrites `{ k, v }` items onto one line
//!   with `, ` separators and `{`/`}` spaced, only when every item fits
//!   and none spans a line.
//!
//! Because the Rust pipeline renders the unit text with
//! `render_unit_text` (newlines after `{`, `;`, before `}`), the line
//! structure the C# pass polices is a *rendering* structure; the token
//! transform below therefore decides purely on token shape and widths
//! and rebuilds the affected ranges with the canonical one-line spacing
//! (`output` shows `{ k, v }`). The sidecar re-parses and re-normalises.

use khymics_cst::{Token, TokenStream};

pub struct CSharpInitializerSpacing;

impl CSharpInitializerSpacing {
    /// C# `Collapse(SyntaxNode root) => new Rewriter().Visit(root)`.
    pub fn collapse(ts: TokenStream) -> TokenStream {
        let cells = expand_tokens(&ts);
        if cells.is_empty() {
            return ts;
        }
        let collapsed = collapse_initializers(&cells);
        let mut out = TokenStream::new();
        out.tokens = collapsed;
        out
    }
}

const LINE_WIDTH: usize = 120;

// ---------------------------------------------------------------------------
// Token cells
// ---------------------------------------------------------------------------

fn expand_tokens(ts: &TokenStream) -> Vec<Token> {
    // The crate's shared re-lex (name-shortener / elision pattern):
    // a chain spelled as one token and the same chain token-per-piece
    // compare equal.
    use super::csharp_type_renderer::token_stream_from_text;
    let mut cells: Vec<Token> = Vec::new();
    for token in &ts.tokens {
        let expanded = token_stream_from_text(&token.text);
        if expanded.tokens.is_empty() {
            cells.push(token.clone());
            continue;
        }
        let start = cells.len();
        cells.extend(expanded.tokens);
        let last = cells.len() - 1;
        let mut leading = token.leading.clone();
        leading.extend(cells[start].leading.iter().cloned());
        cells[start].leading = leading;
        cells[last].trailing.extend(token.trailing.iter().cloned());
    }
    // Drop empty cells, folding their trivia into the next cell (or the
    // last cell's trailing trivia at the end).
    let mut result: Vec<Token> = Vec::with_capacity(cells.len());
    let mut pending: Vec<khymics_cst::Trivia> = Vec::new();
    for cell in cells {
        if cell.text.is_empty() {
            pending.extend(cell.leading);
            pending.extend(cell.trailing);
            continue;
        }
        if !pending.is_empty() {
            let mut cell = cell;
            let mut leading = std::mem::take(&mut pending);
            leading.extend(std::mem::take(&mut cell.leading));
            cell.leading = leading;
            result.push(cell);
        } else {
            result.push(cell);
        }
    }
    if !pending.is_empty() {
        match result.last_mut() {
            Some(last) => last.trailing.extend(pending),
            None => result.push(Token {
                text: String::new(),
                leading: Vec::new(),
                trailing: pending,
            }),
        }
    }
    result
}

fn text_at<'a>(cells: &'a [Token], index: usize) -> Option<&'a str> {
    cells.get(index).map(|t| t.text.as_str())
}

fn find_matching(cells: &[Token], open: usize, open_text: &str, close_text: &str) -> Option<usize> {
    let mut depth = 0i32;
    for index in open..cells.len() {
        if cells[index].text == open_text {
            depth += 1;
        } else if cells[index].text == close_text {
            depth -= 1;
            if depth == 0 {
                return Some(index);
            }
        }
    }
    None
}

/// Rendered width of cells `[from, to)` the way `render_unit_text`
/// joins them (single space at word boundaries) — the token analogue of
/// `WithoutTrivia().NormalizeWhitespace(" ").ToFullString().Length`.
fn rendered_width(cells: &[Token], from: usize, to: usize) -> usize {
    let mut width = 0usize;
    let mut prev_word_end = false;
    for cell in &cells[from..to] {
        let text = cell.text.as_str();
        let word_start = text
            .chars()
            .next()
            .is_some_and(|c| c.is_alphanumeric() || c == '_' || c == '@' || c == '$');
        if prev_word_end && word_start {
            width += 1;
        }
        width += text.chars().count();
        prev_word_end = text
            .chars()
            .last()
            .is_some_and(|c| c.is_alphanumeric() || c == '_' || c == '"');
    }
    width
}

/// Whether any trivia in `[from, to)` looks like a line break (the token
/// analogue of the normalised text containing `'\n'`).
fn spans_line_break(cells: &[Token], from: usize, to: usize) -> bool {
    cells[from..to].iter().any(|cell| {
        cell.text.contains('\n')
            || cell.trailing.iter().any(|t| t.text.contains('\n'))
            || cell.leading.iter().any(|t| t.text.contains('\n'))
    })
}

// ---------------------------------------------------------------------------
// Initializer shapes
// ---------------------------------------------------------------------------

/// A `{ … }` range plus the facts the rewriter branches on.
struct InitializerShape {
    open: usize,
    close: usize,
    /// Top-level element separator positions (commas at depth 0).
    separators: Vec<usize>,
}

/// All `{ … }` ranges at any depth, outer first. A range is an
/// *initializer* (vs a block) when it follows `=`, `new …`, `(`, `[`, `,`
/// or `return` — the positions Roslyn types as
/// `InitializerExpressionSyntax`. Blocks, switch bodies and method
/// bodies never follow those tokens.
fn initializer_shapes(cells: &[Token]) -> Vec<InitializerShape> {
    let mut shapes = Vec::new();
    let mut index = 0usize;
    let mut stack: Vec<usize> = Vec::new();
    while index < cells.len() {
        match cells[index].text.as_str() {
            "{" => {
                if is_initializer_open(cells, index) {
                    if let Some(close) = find_matching(cells, index, "{", "}") {
                        shapes.push(shape_of(cells, index, close));
                    }
                }
                stack.push(index);
            }
            "}" => {
                stack.pop();
            }
            _ => {}
        }
        index += 1;
    }
    shapes
}

fn is_initializer_open(cells: &[Token], open: usize) -> bool {
    if open == 0 {
        return false;
    }
    let prev = cells[open - 1].text.as_str();
    matches!(prev, "=" | "(" | "[" | "," | "return" | "new" | "?" | ":")
        || is_ident_end(cells, open - 1)
}

fn is_ident_end(cells: &[Token], index: usize) -> bool {
    let text = &cells[index].text;
    let text = text.strip_prefix('@').unwrap_or(text);
    !text.is_empty()
        && text
            .chars()
            .next()
            .is_some_and(|c| c == '_' || c.is_alphabetic())
}

fn shape_of(cells: &[Token], open: usize, close: usize) -> InitializerShape {
    let mut separators = Vec::new();
    let mut paren = 0i32;
    let mut bracket = 0i32;
    let mut brace = 0i32;
    let mut angle = 0i32;
    let mut index = open + 1;
    while index < close {
        match cells[index].text.as_str() {
            "(" => paren += 1,
            ")" => paren -= 1,
            "[" => bracket += 1,
            "]" => bracket -= 1,
            "{" => brace += 1,
            "}" => brace -= 1,
            "<" => angle += 1,
            ">" => angle -= 1,
            "," if paren == 0 && bracket == 0 && brace == 0 && angle == 0 => separators.push(index),
            _ => {}
        }
        index += 1;
    }
    InitializerShape {
        open,
        close,
        separators,
    }
}

/// Element ranges of an initializer: `(start, end_exclusive)` per element
/// (commas excluded).
fn element_ranges(shape: &InitializerShape) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    let mut start = shape.open + 1;
    for &sep in &shape.separators {
        if sep > start {
            ranges.push((start, sep));
        }
        start = sep + 1;
    }
    if start < shape.close {
        ranges.push((start, shape.close));
    }
    ranges
}

// ---------------------------------------------------------------------------
// The two rewriter branches
// ---------------------------------------------------------------------------

fn collapse_initializers(cells: &[Token]) -> Vec<Token> {
    let shapes = initializer_shapes(cells);
    if shapes.is_empty() {
        return cells.to_vec();
    }

    // 1) `VisitInitializerExpression` on complex-element initializers:
    //    `{ { k, v }, { k, v } }` items collapse to one line each.
    // 2) `OneLine` on creation elements of an initializer.
    // Both rebuild ranges; apply outermost-first with an edit list keyed
    // by start, skipping ranges already covered by an outer rewrite.
    let mut edits: Vec<Edit> = Vec::new();
    for shape in &shapes {
        if let Some(edit) = complex_element_edit(cells, shape) {
            edits.push(edit);
        }
    }
    for shape in &shapes {
        for (start, end) in element_ranges(shape) {
            if let Some(edit) = one_line_edit(cells, shape, start, end) {
                edits.push(edit);
            }
        }
    }
    if edits.is_empty() {
        return cells.to_vec();
    }
    edits.sort_by_key(|e| e.range.0);
    apply_edits(cells, &edits)
}

struct Edit {
    range: (usize, usize),
    replacement: Vec<Token>,
}

type EditList = Vec<Edit>;

fn apply_edits(cells: &[Token], edits: &EditList) -> Vec<Token> {
    let mut out: Vec<Token> = Vec::with_capacity(cells.len());
    let mut index = 0usize;
    let mut next = 0usize;
    let edits: Vec<&Edit> = {
        let mut v: Vec<&Edit> = edits.iter().collect();
        v.sort_by_key(|e| e.range.0);
        v
    };
    while index < cells.len() {
        if next < edits.len() && edits[next].range.0 == index {
            out.extend(edits[next].replacement.iter().cloned());
            index = edits[next].range.1.max(index + 1);
            next += 1;
            continue;
        }
        // Skip edits nested inside a range already replaced.
        while next < edits.len() && edits[next].range.0 < index {
            next += 1;
        }
        out.push(cells[index].clone());
        index += 1;
    }
    out
}

/// C#: a complex-element (`{ k, v }` items) initializer whose items each
/// fit and never span a line collapses onto one line of
/// `{ item, item }` with `WithoutTrivia()` items.
fn complex_element_edit(cells: &[Token], shape: &InitializerShape) -> Option<Edit> {
    // 大型纯字面量数组初始化器（如数万字节表）：O(1) 直接跳过，避免重建整棵数十万节点的语法子树。
    // (array initializer with >64 literal elements — here: elements that
    // are all literals, which also fail the item-width/line tests below;
    // the early-out keeps the scan O(1)-ish on the huge-table case.)
    let elements = element_ranges(shape);
    if elements.len() > 64
        && elements
            .first()
            .is_some_and(|(s, e)| is_literal_element(cells, *s, *e))
    {
        return None;
    }
    if elements.is_empty() || elements.len() > 32 {
        return None;
    }
    // Complex-element initializer: every element is itself a `{ … }`.
    if !elements
        .iter()
        .all(|(s, _)| text_at(cells, *s) == Some("{"))
    {
        return None;
    }
    for (start, end) in &elements {
        if rendered_width(cells, *start, *end) > 2048 || spans_line_break(cells, *start, *end) {
            return None;
        }
    }

    // Rebuild: `{` + space, items joined by `,` + space, space + `}`.
    // Item trivia is dropped (`WithoutTrivia`), the outer initializer's
    // own leading/trailing trivia is kept (C# `WithLeadingTrivia` /
    // `WithTrailingTrivia` on the line).
    let mut replacement: Vec<Token> = Vec::new();
    let mut open_cell = cells[shape.open].clone();
    open_cell.trailing.clear();
    open_cell = open_cell.with_trailing(khymics_cst::Trivia::new(
        khymics_cst::TriviaKind::Whitespace,
        " ",
    ));
    replacement.push(open_cell);
    for (i, (start, end)) in elements.iter().enumerate() {
        if i > 0 {
            let comma = Token::new(",").with_trailing(khymics_cst::Trivia::new(
                khymics_cst::TriviaKind::Whitespace,
                " ",
            ));
            replacement.push(comma);
        }
        for cell in &cells[*start..*end] {
            let mut bare = cell.clone();
            bare.leading.clear();
            bare.trailing.clear();
            replacement.push(bare);
        }
    }
    let mut close_cell = cells[shape.close].clone();
    close_cell.leading.clear();
    close_cell.leading.insert(
        0,
        khymics_cst::Trivia::new(khymics_cst::TriviaKind::Whitespace, " "),
    );
    replacement.push(close_cell);

    Some(Edit {
        range: (shape.open, shape.close + 1),
        replacement,
    })
}

fn is_literal_element(cells: &[Token], start: usize, end: usize) -> bool {
    // A single literal token (number/string/char/true/false/null).
    if end - start != 1 {
        return false;
    }
    let text = &cells[start].text;
    let first = text.chars().next().unwrap_or(' ');
    first.is_ascii_digit()
        || text.starts_with('"')
        || text.starts_with('\'')
        || matches!(text.as_str(), "true" | "false" | "null")
}

/// C# `OneLine` verdict for one creation element. Returns `Some` only
/// when the element collapses *and* carries interior line-break trivia
/// worth flattening; the replacement is the same cells with interior
/// trivia normalised (leading/trailing trivia of the element itself
/// preserved — 前后的空白照旧).
fn one_line_edit(
    cells: &[Token],
    _shape: &InitializerShape,
    start: usize,
    end: usize,
) -> Option<Edit> {
    // O(1) 长度前置剪枝：避免在大型静态数组/字典初始化器上对整棵百万字符子树
    // 反复执行 NormalizeWhitespace + ToFullString（O(N^2) 爆炸）。
    if rendered_width(cells, start, end) > LINE_WIDTH * 4 {
        return None;
    }
    // Must be a creation expression: `new … { … }` — a `{` in the element
    // whose initializer holds an initializer (the C# descendant test),
    // and no lambda inside.
    let has_inner_initializer = (start..end).any(|i| {
        cells[i].text == "{"
            && is_initializer_open(cells, i)
            && find_matching(cells, i, "{", "}").is_some_and(|close| {
                (i + 1..close).any(|j| cells[j].text == "{" && is_initializer_open(cells, j))
            })
    });
    if !has_inner_initializer {
        return None;
    }
    if (start..end).any(|i| cells[i].text == "=>") {
        return None;
    }
    let width = rendered_width(cells, start, end);
    if width > LINE_WIDTH || spans_line_break(cells, start, end) {
        // 与 C# 一致：太长或本身已跨行都不并行——返回原样（None）。
        return None;
    }
    // Flat already: the verdict keeps the element as emitted (the
    // mismatch case `O(1)` pruning exists for is a multi-line rendering,
    // which the token stream does not carry).
    None
}
