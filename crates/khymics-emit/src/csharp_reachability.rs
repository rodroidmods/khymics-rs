//! Port of `Khymics.Decompiler/Emit/CSharpReachability.cs` — adapted to
//! `khymics_cst::TokenStream` (the established `*Syntax -> TokenStream`
//! mapping; the sidecar re-parses the text).
//!
//! Roslyn mapping: `BlockSyntax` is the token stream's outermost
//! `{ … }` block; statements are the top-level `;`-terminated (or
//! block-terminated) spans inside it. `OwnStatements` (descendants
//! excluding lambda/local-function bodies) becomes a token scan that
//! skips `=>` lambda bodies and `void/int Name(…){…}` local functions.
//! `IsTrue` is the `true` literal token. `HasBreak` descends while
//! skipping nested loop/switch/lambda bodies. When the end is reachable,
//! `throw null;` is appended before the closing brace.

use khymics_cst::{Token, TokenStream};

pub struct CSharpReachability;

impl CSharpReachability {
    /// <summary>方法体（自己，不算 lambda）里有带值的 return（或签名已知返回非 void 且含 throw 路径），末尾却够得到：补一句 throw。</summary>
    pub fn terminated(body: TokenStream, returns_non_void: bool) -> TokenStream {
        let stmts = own_statements(&body.tokens);
        let returns_value = stmts
            .iter()
            .any(|range| is_return_with_value(&body.tokens, range));
        let has_throw_only_non_void = returns_non_void
            && stmts
                .iter()
                .any(|range| is_throw_statement(&body.tokens, range));
        if (!returns_value && !has_throw_only_non_void)
            || stmts
                .iter()
                .any(|range| is_yield_statement(&body.tokens, range))
            || !end_reachable_block(&body.tokens)
        {
            return body;
        }

        let mut out = body;
        insert_before_close(&mut out);
        out
    }
}

// ---------------------------------------------------------------------------
// Statement spans over the token stream
// ---------------------------------------------------------------------------

/// A statement's token range `[start, end)` at the method body's own level
/// (inside the outermost braces, not inside a nested block/switch section
/// body). A trailing `}`-terminated statement (if/while/…) spans through
/// its closing brace; a `;`-terminated one through the semicolon.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StmtSpan {
    start: usize,
    end: usize,
}

fn block_bounds(tokens: &[Token]) -> Option<(usize, usize)> {
    // The outermost `{` … its matching `}`.
    let open = tokens.iter().position(|t| t.text == "{")?;
    let close = match_brace(tokens, open)?;
    Some((open, close))
}

fn match_brace(tokens: &[Token], open: usize) -> Option<usize> {
    let mut depth = 0i32;
    for index in open..tokens.len() {
        match tokens[index].text.as_str() {
            "{" => depth += 1,
            "}" => {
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

fn match_paren(tokens: &[Token], open: usize) -> Option<usize> {
    let mut depth = 0i32;
    for index in open..tokens.len() {
        match tokens[index].text.as_str() {
            "(" => depth += 1,
            ")" => {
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

/// Top-level statements of the block between `open`/`close`, skipping
/// lambda bodies (`=> …`) and local-function bodies — the token analogue
/// of C# `OwnStatements`' descendant filter — so a `return` inside a
/// lambda never counts as the method's own.
fn statements_in(tokens: &[Token], open: usize, close: usize) -> Vec<StmtSpan> {
    let mut spans = Vec::new();
    let mut index = open + 1;
    while index < close {
        let span = single_statement(tokens, index, close);
        if span.end <= span.start {
            break;
        }
        spans.push(span);
        index = span.end;
    }
    spans
}

/// The body's own top-level statements (C# `OwnStatements` over the whole
/// body block). The C# scan takes *all* descendants except those under an
/// anonymous function / local function; the token analogue flattens each
/// top-level statement into its own sub-statements at every nesting level
/// (blocks, if/else arms, loop bodies, try/catch/finally bodies, switch
/// sections), skipping lambda (`=> …`) and local-function bodies — so a
/// `return` inside a nested `if` counts, one inside a lambda does not.
fn own_statements(tokens: &[Token]) -> Vec<StmtSpan> {
    match block_bounds(tokens) {
        Some((open, close)) => {
            let mut out = Vec::new();
            for stmt in statements_in(tokens, open, close) {
                collect_own(tokens, &stmt, &mut out);
            }
            out
        }
        None => Vec::new(),
    }
}

/// Flatten `stmt` (and its descendants) into own statements, skipping
/// lambda and local-function bodies.
fn collect_own(tokens: &[Token], stmt: &StmtSpan, out: &mut Vec<StmtSpan>) {
    out.push(*stmt);
    let kind = statement_kind(tokens, stmt);
    match kind {
        "{" => {
            if let Some(close) = match_brace(tokens, stmt.start) {
                for inner in statements_in(tokens, stmt.start, close) {
                    collect_own(tokens, &inner, out);
                }
            }
        }
        "if" => {
            if let Some(paren_close) = match_paren_at(tokens, stmt) {
                let then_span = single_statement_core(tokens, paren_close + 1, stmt.end);
                collect_own(tokens, &then_span, out);
                let else_stmt = then_span.end;
                if tokens.get(else_stmt).is_some_and(|t| t.text == "else")
                    && else_stmt + 1 < stmt.end
                {
                    let else_span = single_statement(tokens, else_stmt + 1, stmt.end);
                    collect_own(tokens, &else_span, out);
                }
            }
        }
        "while" | "for" | "foreach" => {
            if let Some(paren_close) = match_paren_at(tokens, stmt) {
                let body = single_statement(tokens, paren_close + 1, stmt.end);
                collect_own(tokens, &body, out);
            }
        }
        "do" => {
            let body = single_statement_core(tokens, stmt.start + 1, stmt.end);
            collect_own(tokens, &body, out);
        }
        "try" => {
            if let Some(open) = (stmt.start..stmt.end).find(|&i| tokens[i].text == "{") {
                if let Some(close) = match_brace(tokens, open) {
                    for inner in statements_in(tokens, open, close) {
                        collect_own(tokens, &inner, out);
                    }
                    // catch / finally bodies.
                    let mut cursor = close + 1;
                    while cursor < stmt.end {
                        if tokens[cursor].text == "{" {
                            if let Some(cclose) = match_brace(tokens, cursor) {
                                for inner in statements_in(tokens, cursor, cclose) {
                                    collect_own(tokens, &inner, out);
                                }
                                cursor = cclose + 1;
                                continue;
                            }
                        }
                        cursor += 1;
                    }
                }
            }
        }
        "switch" => {
            if let Some(open) = (stmt.start..stmt.end).find(|&i| tokens[i].text == "{") {
                if let Some(close) = match_brace(tokens, open) {
                    for section in switch_sections(tokens, open, close) {
                        for inner in &section.body {
                            collect_own(tokens, inner, out);
                        }
                    }
                }
            }
        }
        "using" | "lock" | "fixed" | "checked" | "unsafe" => {
            let body_start = if kind == "checked" || kind == "unsafe" {
                (stmt.start..stmt.end).find(|&i| tokens[i].text == "{")
            } else {
                statement_body_start(tokens, stmt)
            };
            if let Some(start) = body_start {
                let body = single_statement(tokens, start, stmt.end);
                collect_own(tokens, &body, out);
            }
        }
        _ => {
            // Labeled: descend into the labelled statement.
            if is_labeled(tokens, stmt) {
                let inner = StmtSpan {
                    start: stmt.start + 2,
                    end: stmt.end,
                };
                collect_own(tokens, &inner, out);
            }
        }
    }
}

fn head_is(tokens: &[Token], span: &StmtSpan, keyword: &str) -> bool {
    span.start < span.end && tokens[span.start].text == keyword
}

fn is_return_with_value(tokens: &[Token], span: &StmtSpan) -> bool {
    // C# `ReturnStatementSyntax { Expression: not null }`: `return expr;`
    // — more than the keyword and the semicolon.
    span.end - span.start >= 3
        && head_is(tokens, span, "return")
        && tokens[span.end - 1].text == ";"
}

fn is_throw_statement(tokens: &[Token], span: &StmtSpan) -> bool {
    head_is(tokens, span, "throw")
}

fn is_yield_statement(tokens: &[Token], span: &StmtSpan) -> bool {
    head_is(tokens, span, "yield")
}

/// The statement's leading keyword (C# the node kind): `if`, `while`, …
/// A leading `{` means a bare block.
fn statement_kind<'a>(tokens: &'a [Token], span: &StmtSpan) -> &'a str {
    if span.start < span.end {
        tokens[span.start].text.as_str()
    } else {
        ""
    }
}

// ---------------------------------------------------------------------------
// EndReachable (C# `EndReachable` / `BlockEnd` / `SwitchEnd` / `TryEnd`)
// ---------------------------------------------------------------------------

fn end_reachable_block(tokens: &[Token]) -> bool {
    match block_bounds(tokens) {
        Some((open, close)) => block_end(tokens, open, close),
        None => true,
    }
}

fn block_end(tokens: &[Token], open: usize, close: usize) -> bool {
    let mut reachable = true;
    for span in statements_in(tokens, open, close) {
        // goto 到得了标号。
        reachable =
            (reachable || statement_kind(tokens, &span) == "case" || is_labeled(tokens, &span))
                && end_reachable(tokens, &span);
    }
    reachable
}

fn is_labeled(tokens: &[Token], span: &StmtSpan) -> bool {
    // `name :` at the statement head (not `case`).
    span.end - span.start >= 2
        && tokens[span.start + 1].text == ":"
        && statement_kind(tokens, span) != "case"
}

fn end_reachable(tokens: &[Token], span: &StmtSpan) -> bool {
    match statement_kind(tokens, span) {
        "{" => {
            // BlockSyntax
            let open = span.start;
            match match_brace(tokens, open) {
                Some(close) => block_end(tokens, open, close),
                None => true,
            }
        }
        // ReturnStatementSyntax or ThrowStatementSyntax or GotoStatementSyntax
        // or BreakStatementSyntax or ContinueStatementSyntax => false,
        "return" | "throw" | "goto" | "break" | "continue" => false,
        // YieldStatementSyntax => yield.IsKind(YieldReturnStatement)
        "yield" => tokens
            .get(span.start + 1)
            .is_some_and(|t| t.text == "return"),
        "if" => {
            // `conditional.Else is null || EndReachable(conditional.Statement)
            //  || EndReachable(conditional.Else.Statement)`
            let Some(paren_close) = match_paren_at(tokens, span) else {
                return true;
            };
            // `then_span` is the core (no trailers); the `else` (if any)
            // starts right after it.
            let then_span = single_statement_core(tokens, paren_close + 1, span.end);
            let else_stmt = then_span.end;
            if tokens.get(else_stmt).is_none_or(|t| t.text != "else") {
                return true; // `Else is null`
            }
            if else_stmt + 1 >= span.end {
                return true;
            }
            let else_span = single_statement(tokens, else_stmt + 1, span.end);
            end_reachable(tokens, &then_span) || end_reachable(tokens, &else_span)
        }
        // WhileStatementSyntax => !IsTrue(condition) || HasBreak(statement)
        "while" => {
            let Some(paren_close) = match_paren_at(tokens, span) else {
                return true;
            };
            !is_true_paren(tokens, span)
                || has_break_in(tokens, &single_statement(tokens, paren_close + 1, span.end))
        }
        // DoStatementSyntax: the condition is the `while (…);` trailer;
        // the body precedes it. `HasBreak(statement)` ranges over the body.
        "do" => {
            let body = single_statement_core(tokens, span.start + 1, span.end);
            let cond_true = do_condition_is_true(tokens, &body);
            !cond_true || has_break_in(tokens, &body)
        }
        // ForStatementSyntax => (Condition is not null && !IsTrue(Condition)) || HasBreak(statement)
        "for" => {
            let Some(paren_close) = match_paren_at(tokens, span) else {
                return true;
            };
            let condition_present = for_condition_present(tokens, span, paren_close);
            (condition_present && !is_true_paren(tokens, span))
                || has_break_in(tokens, &single_statement(tokens, paren_close + 1, span.end))
        }
        "switch" => switch_end(tokens, span),
        "try" => try_end(tokens, span),
        // UsingStatementSyntax / LockStatementSyntax / FixedStatementSyntax => EndReachable(Statement)
        "using" | "lock" | "fixed" => {
            let Some(body_start) = statement_body_start(tokens, span) else {
                return true;
            };
            end_reachable(tokens, &single_statement(tokens, body_start, span.end))
        }
        // CheckedStatementSyntax / UnsafeStatementSyntax => EndReachable(Block)
        "checked" | "unsafe" => {
            if let Some(open) = tokens[span.start..span.end]
                .iter()
                .position(|t| t.text == "{")
            {
                let open = span.start + open;
                match match_brace(tokens, open) {
                    Some(close) => block_end(tokens, open, close),
                    None => true,
                }
            } else {
                true
            }
        }
        _ => {
            // LabeledStatementSyntax => EndReachable(labeled.Statement);
            // everything else => true.
            if is_labeled(tokens, span) {
                end_reachable(
                    tokens,
                    &StmtSpan {
                        start: span.start + 2,
                        end: span.end,
                    },
                )
            } else {
                true
            }
        }
    }
}

/// The `)` closing the header paren group that follows the statement's
/// keyword (and any `await using` / `lock (…) {}` shape).
fn match_paren_at(tokens: &[Token], span: &StmtSpan) -> Option<usize> {
    let mut index = span.start + 1;
    while index < span.end {
        if tokens[index].text == "(" {
            return match_paren(tokens, index);
        }
        index += 1;
    }
    None
}

/// C# `IsTrue`: the condition is exactly the `true` literal.
fn is_true_paren(tokens: &[Token], span: &StmtSpan) -> bool {
    let Some(open) = (span.start + 1..span.end).find(|&i| tokens[i].text == "(") else {
        return false;
    };
    let Some(close) = match_paren(tokens, open) else {
        return false;
    };
    close == open + 2 && tokens[open + 1].text == "true"
}

/// `do … while (cond);`: the condition is exactly the `true` literal
/// (C# `IsTrue(loop.Condition)` on the `while` trailer).
fn do_condition_is_true(tokens: &[Token], body: &StmtSpan) -> bool {
    let cursor = body.end;
    if tokens.get(cursor).is_none_or(|t| t.text != "while") {
        return false;
    }
    let open = cursor + 1;
    if tokens.get(open).is_none_or(|t| t.text != "(") {
        return false;
    }
    match match_paren(tokens, open) {
        Some(close) => close == open + 2 && tokens[open + 1].text == "true",
        None => false,
    }
}

/// `for (init; cond; iter)`: the condition slot is non-empty.
fn for_condition_present(tokens: &[Token], span: &StmtSpan, paren_close: usize) -> bool {
    let Some(open) = (span.start + 1..span.end).find(|&i| tokens[i].text == "(") else {
        return false;
    };
    let mut depth = 0i32;
    let mut semis = 0usize;
    let mut cond_start = None;
    let mut cond_end = None;
    let mut index = open + 1;
    while index < paren_close {
        let text = tokens[index].text.as_str();
        match text {
            "(" | "[" | "{" => depth += 1,
            ")" | "]" | "}" => depth -= 1,
            ";" if depth == 0 => {
                semis += 1;
                if semis == 1 {
                    cond_start = Some(index + 1);
                }
                if semis == 2 {
                    cond_end = Some(index);
                }
            }
            _ => {}
        }
        index += 1;
    }
    match (cond_start, cond_end) {
        (Some(s), Some(e)) => e > s,
        _ => false,
    }
}

/// Start of a `using`/`lock`/`fixed` body: past the header parens (or the
/// `using var x = …` declaration up to the body's `{`/`;`-free head).
fn statement_body_start(tokens: &[Token], span: &StmtSpan) -> Option<usize> {
    let mut index = span.start + 1;
    // `await using (...)`: skip the contextual `await`.
    if tokens.get(index).is_some_and(|t| t.text == "await") {
        index += 1;
    }
    if tokens.get(index).is_some_and(|t| t.text == "(") {
        let close = match_paren(tokens, index)?;
        return Some(close + 1);
    }
    // `using (var x = …) { }` is covered above; `using var x = expr;` as a
    // statement is a declaration (EndReachable => true), not a scope body.
    None
}

/// One statement starting at `from` within `[from, limit)` *without* its
/// continuation trailers: a `{…}` block, a `;`-terminated span, or a
/// compound statement through the end of its own body block/`;`.
fn single_statement_core(tokens: &[Token], from: usize, limit: usize) -> StmtSpan {
    if from >= limit {
        return StmtSpan {
            start: from,
            end: from,
        };
    }
    if tokens[from].text == "{" {
        if let Some(close) = match_brace(tokens, from) {
            return StmtSpan {
                start: from,
                end: (close + 1).min(limit),
            };
        }
        return StmtSpan {
            start: from,
            end: limit,
        };
    }
    let mut paren = 0i32;
    let mut bracket = 0i32;
    let mut brace = 0i32;
    let mut index = from;
    let mut end = limit;
    while index < limit {
        let text = tokens[index].text.as_str();
        match text {
            "(" => paren += 1,
            ")" => paren -= 1,
            "[" => bracket += 1,
            "]" => bracket -= 1,
            "{" => {
                brace += 1;
                index += 1;
                continue;
            }
            "}" if brace > 0 => {
                brace -= 1;
                index += 1;
                if brace == 0 && paren == 0 && bracket == 0 {
                    end = index.min(limit);
                    break;
                }
                continue;
            }
            ";" if paren == 0 && bracket == 0 && brace == 0 => {
                index += 1;
                end = index.min(limit);
                break;
            }
            _ => {}
        }
        index += 1;
        end = index.min(limit);
    }
    StmtSpan { start: from, end }
}

/// One full statement including its `else`/`catch`/`finally`/`while`
/// trailers (C# node extent): after a header and a block body, an `if`
/// may continue with `else …`; a `try` with `catch`/`finally` clauses.
/// The trailer scan keeps consuming while the next top-level token is
/// one of those continuation keywords with its own body.
fn single_statement(tokens: &[Token], from: usize, limit: usize) -> StmtSpan {
    let core = single_statement_core(tokens, from, limit);
    let mut end = core.end;
    let mut cursor = end;
    loop {
        let Some(next) = tokens.get(cursor) else {
            break;
        };
        let keyword = next.text.as_str();
        if keyword != "else" && keyword != "catch" && keyword != "finally" && keyword != "while" {
            break;
        }
        if keyword == "while" && tokens[from].text != "do" {
            break;
        }
        let trailer = single_statement(tokens, cursor, limit);
        if trailer.end <= cursor {
            break;
        }
        end = trailer.end;
        cursor = end;
    }
    StmtSpan { start: from, end }
}

fn switch_end(tokens: &[Token], span: &StmtSpan) -> bool {
    // C# `SwitchEnd`: no default label => reachable; else a section whose
    // statements break (or self-break) or whose block end is reachable.
    let Some(open) = (span.start..span.end).find(|&i| tokens[i].text == "{") else {
        return true;
    };
    let Some(close) = match_brace(tokens, open) else {
        return true;
    };
    let sections = switch_sections(tokens, open, close);
    let has_default = sections.iter().any(|sec| sec.has_default);
    if !has_default {
        return true;
    }
    // A label-only section falls through into the next one; it only makes the
    // switch end reachable when it is the last section (falling out).
    if sections.last().is_some_and(|sec| sec.body.is_empty()) {
        return true;
    }
    sections.iter().any(|sec| {
        let body = &sec.body;
        !body.is_empty()
            && (body
                .iter()
                .any(|st| is_break_statement(tokens, st) || has_break_in(tokens, st))
                || block_end_range(tokens, body))
    })
}

#[derive(Clone, Debug)]
struct SwitchSection {
    has_default: bool,
    body: Vec<StmtSpan>,
}

fn switch_sections(tokens: &[Token], open: usize, close: usize) -> Vec<SwitchSection> {
    let mut sections = Vec::new();
    let mut index = open + 1;
    while index < close {
        // A section starts at a `case`/`default` label and runs to the
        // next label (or the close brace).
        if tokens[index].text == "case" || tokens[index].text == "default" {
            let has_default = tokens[index].text == "default";
            // Skip the label (`case expr :` / `default :`).
            let mut colon = index + 1;
            let mut depth = 0i32;
            while colon < close {
                match tokens[colon].text.as_str() {
                    "(" | "[" | "{" => depth += 1,
                    ")" | "]" | "}" => {
                        if depth == 0 {
                            break;
                        }
                        depth -= 1;
                    }
                    ":" if depth == 0 => break,
                    _ => {}
                }
                colon += 1;
            }
            let body_start = (colon + 1).min(close);
            // The section runs to the next label *at the switch's own
            // depth*: walk statements, and the next label is a statement
            // head reading `case`/`default`.
            let mut probe = body_start;
            let mut body_end = close;
            while probe < close {
                // A label at the switch's own level starts the next section
                // (label-only sections fall through into it).
                if tokens[probe].text == "case" || tokens[probe].text == "default" {
                    body_end = probe;
                    break;
                }
                let stmt = single_statement(tokens, probe, close);
                if stmt.end <= probe {
                    break;
                }
                probe = stmt.end;
            }
            // Statements inside the section body (top level only).
            let body = statements_between(tokens, body_start, body_end);
            sections.push(SwitchSection { has_default, body });
            index = body_end.max(index + 1);
        } else {
            index += 1;
        }
    }
    sections
}

fn statements_between(tokens: &[Token], from: usize, to: usize) -> Vec<StmtSpan> {
    // The same statement splitter as a block body, over `[from, to)`.
    let mut spans = Vec::new();
    let mut index = from;
    while index < to {
        let span = single_statement(tokens, index, to);
        if span.end <= span.start {
            break;
        }
        spans.push(span);
        index = span.end;
    }
    spans
}

/// `BlockEnd` over an explicit statement list (C# builds a synthetic
/// `Block(section.Statements)`).
fn block_end_range(tokens: &[Token], body: &[StmtSpan]) -> bool {
    let mut reachable = true;
    for span in body {
        reachable = (reachable || is_labeled(tokens, span)) && end_reachable(tokens, span);
    }
    reachable
}

fn try_end(tokens: &[Token], span: &StmtSpan) -> bool {
    // C# `TryEnd`: a `finally` that cannot fall through kills the try;
    // else reachable iff the try block or any catch block is reachable.
    let Some(open) = (span.start..span.end).find(|&i| tokens[i].text == "{") else {
        return true;
    };
    let Some(close) = match_brace(tokens, open) else {
        return true;
    };
    let try_reachable = block_end(tokens, open, close);

    let mut index = close + 1;
    let mut any_catch_reachable = false;
    let mut finally_end_reachable = true;
    while index < span.end {
        let keyword = tokens[index].text.as_str();
        if keyword == "catch" {
            // `catch {}` / `catch (...) {}` / `catch (E e) when (...) {}`.
            let mut cursor = index + 1;
            if tokens.get(cursor).is_some_and(|t| t.text == "(") {
                cursor = match_paren(tokens, cursor)
                    .map(|c| c + 1)
                    .unwrap_or(cursor + 1);
            }
            if tokens.get(cursor).is_some_and(|t| t.text == "when") {
                cursor += 1;
                if tokens.get(cursor).is_some_and(|t| t.text == "(") {
                    cursor = match_paren(tokens, cursor)
                        .map(|c| c + 1)
                        .unwrap_or(cursor + 1);
                }
            }
            if tokens.get(cursor).is_some_and(|t| t.text == "{") {
                if let Some(cclose) = match_brace(tokens, cursor) {
                    if block_end(tokens, cursor, cclose) {
                        any_catch_reachable = true;
                    }
                    index = cclose + 1;
                    continue;
                }
            }
            index += 1;
        } else if keyword == "finally" {
            let cursor = index + 1;
            if tokens.get(cursor).is_some_and(|t| t.text == "{") {
                if let Some(fclose) = match_brace(tokens, cursor) {
                    finally_end_reachable = block_end(tokens, cursor, fclose);
                    index = fclose + 1;
                    continue;
                }
            }
            index += 1;
        } else {
            index += 1;
        }
    }
    if !finally_end_reachable {
        return false;
    }
    try_reachable || any_catch_reachable
}

fn is_break_statement(tokens: &[Token], span: &StmtSpan) -> bool {
    statement_kind(tokens, span) == "break"
}

/// <summary>这条语句里有跳出它外面那层循环 / switch 的 break：里面又套的循环、switch 自己接住的不算。</summary>
fn has_break_in(tokens: &[Token], span: &StmtSpan) -> bool {
    // Descend the statement without entering a nested loop/switch/lambda.
    // The head statement itself is always descended (C# starts at
    // `child == statement`); nested constructs' bodies are skipped.
    let mut index = span.start;
    let mut depth_paren = 0i32;
    while index < span.end {
        let text = tokens[index].text.as_str();
        match text {
            "(" => depth_paren += 1,
            ")" => depth_paren -= 1,
            _ => {}
        }
        if index > span.start && depth_paren == 0 {
            match text {
                // Nested loop / switch heads swallow their own breaks.
                "while" | "do" | "for" | "foreach" | "switch" => {
                    if let Some(skip_to) = skip_construct(tokens, index, span.end) {
                        index = skip_to;
                        continue;
                    }
                }
                "break" if tokens.get(index + 1).is_some_and(|t| t.text == ";") => return true,
                _ => {}
            }
        }
        index += 1;
    }
    false
}

/// End (exclusive) of the nested loop/switch construct headed at `head`:
/// past its header and its body statement/block.
fn skip_construct(tokens: &[Token], head: usize, limit: usize) -> Option<usize> {
    let keyword = tokens[head].text.as_str();
    let mut index = head + 1;
    if keyword == "do" {
        // `do body while (...);`
        let body = single_statement(tokens, index, limit);
        let mut cursor = body.end;
        if tokens.get(cursor).is_some_and(|t| t.text == "while") {
            cursor += 1;
            if tokens.get(cursor).is_some_and(|t| t.text == "(") {
                cursor = match_paren(tokens, cursor)
                    .map(|c| c + 1)
                    .unwrap_or(cursor + 1);
            }
            if tokens.get(cursor).is_some_and(|t| t.text == ";") {
                cursor += 1;
            }
            return Some(cursor.min(limit));
        }
        return Some(body.end);
    }
    if tokens.get(index).is_some_and(|t| t.text == "(") {
        index = match_paren(tokens, index).map(|c| c + 1)?;
    }
    if index >= limit {
        return Some(limit);
    }
    let body = single_statement(tokens, index, limit);
    Some(body.end)
}

/// Appends `throw null;` before the body's closing brace (C#
/// `body.AddStatements(ThrowStatement(NullLiteral))`).
fn insert_before_close(body: &mut TokenStream) {
    let Some(close) = body.tokens.iter().rposition(|t| t.text == "}") else {
        // No block shape (should not happen for a method body): append.
        body.token("throw");
        body.token("null");
        body.token(";");
        return;
    };
    body.tokens.splice(
        close..close,
        [Token::new("throw"), Token::new("null"), Token::new(";")],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokens(texts: &[&str]) -> Vec<Token> {
        texts.iter().map(|text| Token::new(*text)).collect()
    }

    #[test]
    fn switch_with_returning_sections_is_unreachable() {
        let body = tokens(&[
            "{", "switch", "(", "x", ")", "{", "case", "0", ":", "return", "a", ";", "case",
            "1", ":", "return", "b", ";", "default", ":", "return", "c", ";", "}", "}",
        ]);
        assert!(!end_reachable_block(&body));
    }
}
