//! Port of `Khymics.Decompiler/Emit/CSharpThisQualifier.cs`.
//!
//! 去掉多余的 <c>this.</c>。表达式发射对实例成员一律写 <c>this.x</c>，源码里没被遮挡时写的是裸名字。
//!
//! Roslyn mapping: C# is a `SyntaxNode` rewriter (`DescendantNodes`,
//! ancestors, node kinds). The Rust pipeline has no Roslyn tree —
//! `*Syntax → khymics_cst::TokenStream` (identical text/trivia) — so the
//! same decisions are taken over the flat token stream:
//! - `DescendantNodesAndSelf` / `DescendantNodes` → a linear scan;
//! - node kinds (declaration shapes) → token patterns (the established
//!   `csharp_name_shortener.rs` precedent: maximal dotted chains and
//!   declaration shapes over re-lexed cells);
//! - ancestor scopes (`BlockSyntax`, `SwitchSectionSyntax`, …) → token
//!   index intervals `[lo, hi)` computed from brace/paren matching.
//!   局部的作用域按"至少覆盖 C# 真实作用域"的那一层算，宁宽勿窄：宽了只是多留一个
//!   <c>this.</c>，窄了会静悄悄把字段换成局部。Where a scope cannot be
//!   resolved token-wise it falls back to the whole stream (the C#
//!   `root` fallback), which is the same conservative direction.
//! - annotations do not exist on token streams; none are needed here.
//!
//! One deliberate deviation from the C# shape: `csharp_name_shortener`
//! currently carries its own whole-stream `omit_redundant_this` token
//! analogue (see its file header). This port is the scoped, faithful
//! one; the shortener should delegate here in a later wave (lead-owned
//! wiring, not done in this file).

use std::collections::{HashMap, HashSet};

use khymics_cst::TokenStream;

use super::csharp_type_renderer::token_stream_from_text;

pub struct CSharpThisQualifier;

impl CSharpThisQualifier {
    /// <summary>
    /// <paramref name="outerNames"/> 是树里看不到、但在方法体内可见的名字：按类型导出时方法体
    /// 单独成块，形参与泛型形参的声明在外壳里。
    /// <paramref name="keepThisForInvocation"/>：返回 true 时表示该名称对当前宿主不是实例成员（例如扩展方法），
    /// 作为 <c>this.M(...)</c> 调用时绝不可省略 <c>this.</c>。
    /// </summary>
    pub fn omit_redundant(
        root: TokenStream,
        outer_names: Option<&[String]>,
        keep_this_for_invocation: Option<&dyn Fn(&str) -> bool>,
    ) -> TokenStream {
        let cells = expand_tokens(&root);
        if cells.is_empty() {
            return root;
        }
        let facts = collect_facts(&cells);

        // name → scope intervals (C# `Dictionary<string, HashSet<SyntaxNode>>`).
        let mut scopes: HashMap<String, Vec<(usize, usize)>> = HashMap::new();
        for (name, lo, hi) in &facts.declarations {
            scopes.entry(name.clone()).or_default().push((*lo, *hi));
        }

        // `blocked`: outer names + type-position names
        // (`blocked.UnionWith(TypeNames(root, scopes.Keys))`).
        let mut blocked: HashSet<String> = outer_names
            .map(|names| names.iter().cloned().collect())
            .unwrap_or_default();
        blocked.extend(type_names(&cells, &facts, scopes.keys()));

        let mut out: Vec<khymics_cst::Token> = Vec::with_capacity(cells.len());
        let mut index = 0usize;
        while index < cells.len() {
            if is_this_access(&cells, index) {
                let member_index = index + 2;
                let member = name_at(&cells, member_index);
                if can_omit(
                    &cells,
                    index,
                    member_index,
                    &member,
                    &blocked,
                    &scopes,
                    &facts,
                    keep_this_for_invocation,
                ) {
                    // C#: `original.Name.WithTriviaFrom(original)` — the
                    // member cell carries the whole access's trivia.
                    let mut cell = cells[member_index].clone();
                    let mut leading = cells[index].leading.clone();
                    leading.extend(cells[index].trailing.iter().cloned());
                    leading.extend(cells[index + 1].leading.iter().cloned());
                    leading.extend(cells[index + 1].trailing.iter().cloned());
                    leading.extend(cell.leading);
                    cell.leading = leading;
                    out.push(cell);
                    index += 3;
                    continue;
                }
            }
            out.push(cells[index].clone());
            index += 1;
        }

        let mut stream = TokenStream::new();
        stream.tokens = out;
        stream
    }

    /// <summary>树里声明的全部局部类名字（不含字段），不分作用域。</summary>
    pub fn declared_names(root: &TokenStream) -> Vec<String> {
        let cells = expand_tokens(root);
        collect_facts(&cells)
            .declarations
            .iter()
            .map(|(name, _, _)| name.clone())
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Token cells (same re-lexing as csharp_name_shortener::expand_tokens)
// ---------------------------------------------------------------------------

fn expand_tokens(ts: &TokenStream) -> Vec<khymics_cst::Token> {
    let mut cells: Vec<khymics_cst::Token> = Vec::new();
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
    // previous cell's trailing trivia at the end of the stream).
    let mut result: Vec<khymics_cst::Token> = Vec::with_capacity(cells.len());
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
            None => result.push(khymics_cst::Token {
                text: String::new(),
                leading: Vec::new(),
                trailing: pending,
            }),
        }
    }
    result
}

fn is_identifier_text(text: &str) -> bool {
    let text = text.strip_prefix('@').unwrap_or(text);
    let mut chars = text.chars();
    match chars.next() {
        Some(first) => {
            (first == '_' || first.is_alphabetic())
                && chars.all(|c| c == '_' || c.is_alphanumeric())
        }
        None => false,
    }
}

fn value_text(text: &str) -> &str {
    text.strip_prefix('@').unwrap_or(text)
}

fn is_ident(cells: &[khymics_cst::Token], index: usize) -> bool {
    cells
        .get(index)
        .is_some_and(|t| is_identifier_text(&t.text))
}

fn text_at<'a>(cells: &'a [khymics_cst::Token], index: usize) -> Option<&'a str> {
    cells.get(index).map(|t| t.text.as_str())
}

fn name_at(cells: &[khymics_cst::Token], index: usize) -> String {
    value_text(&cells[index].text).to_string()
}

fn find_matching(
    cells: &[khymics_cst::Token],
    open: usize,
    open_text: &str,
    close_text: &str,
) -> Option<usize> {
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

/// Matching-delimiter map for one bracket pair, by stack scan.
fn matching_map(
    cells: &[khymics_cst::Token],
    open_text: &str,
    close_text: &str,
) -> Vec<Option<usize>> {
    let mut result = vec![None; cells.len()];
    let mut stack: Vec<usize> = Vec::new();
    for (index, cell) in cells.iter().enumerate() {
        if cell.text == open_text {
            stack.push(index);
        } else if cell.text == close_text {
            if let Some(open) = stack.pop() {
                result[open] = Some(index);
                result[index] = Some(open);
            }
        }
    }
    result
}

// ---------------------------------------------------------------------------
// Structure facts: depths, type bodies, spans
// ---------------------------------------------------------------------------

const STATEMENT_KEYWORDS: &[&str] = &[
    "return",
    "throw",
    "case",
    "yield",
    "goto",
    "new",
    "typeof",
    "sizeof",
    "nameof",
    "checked",
    "unchecked",
    "default",
    "else",
    "do",
    "lock",
    "using",
    "fixed",
];
const MODIFIER_KEYWORDS: &[&str] = &[
    "public",
    "private",
    "protected",
    "internal",
    "static",
    "virtual",
    "override",
    "sealed",
    "abstract",
    "async",
    "partial",
    "readonly",
    "extern",
    "unsafe",
    "const",
    "volatile",
    "ref",
];
const TYPE_KEYWORDS: &[&str] = &["class", "struct", "interface", "enum", "record", "delegate"];

#[derive(Clone, Debug)]
struct TypeBodyInfo {
    /// Brace depth of the body contents (the type's own `{` depth + 1).
    body_depth: i32,
    has_base_list: bool,
    is_partial: bool,
    /// Member names declared directly in this body (methods, properties,
    /// events, fields) — `TypeDeclaresMember`.
    members: HashSet<String>,
}

#[derive(Default)]
struct Facts {
    /// (name, scope_lo, scope_hi) per declaration site, in stream order.
    declarations: Vec<(String, usize, usize)>,
    extension_methods: HashSet<String>,
    type_bodies: Vec<TypeBodyInfo>,
}

fn depths(cells: &[khymics_cst::Token]) -> Vec<(i32, i32)> {
    // (brace depth, paren depth) *before* each cell.
    let mut result = Vec::with_capacity(cells.len());
    let (mut brace, mut paren) = (0i32, 0i32);
    for cell in cells {
        result.push((brace, paren));
        match cell.text.as_str() {
            "{" => brace += 1,
            "}" => brace -= 1,
            "(" => paren += 1,
            ")" => paren -= 1,
            _ => {}
        }
    }
    result
}

/// The `{` of a switch block: `<` directly before it is `switch (...)`.
fn is_switch_block(
    cells: &[khymics_cst::Token],
    brace_match: &[Option<usize>],
    open: usize,
) -> bool {
    if text_at(cells, open.wrapping_sub(1)) != Some(")") || open == 0 {
        return false;
    }
    let paren_match = paren_match_map(cells);
    let _ = brace_match;
    match paren_match[open - 1] {
        Some(paren_open) => {
            paren_open > 0
                && is_ident(cells, paren_open - 1)
                && name_at(cells, paren_open - 1) == "switch"
        }
        None => false,
    }
}

fn paren_match_map(cells: &[khymics_cst::Token]) -> Vec<Option<usize>> {
    matching_map(cells, "(", ")")
}

/// Innermost `{...}` block containing `pos`: (open, close) with
/// open < pos <= close. `None` outside every block.
fn innermost_block(
    cells: &[khymics_cst::Token],
    brace_match: &[Option<usize>],
    pos: usize,
) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    for (open, close) in brace_match.iter().enumerate() {
        if let Some(close) = close {
            if open < pos && pos <= *close && best.is_none_or(|(b, _)| open > b) {
                best = Some((open, *close));
            }
        }
    }
    let _ = cells;
    best
}

/// End (exclusive) of a statement whose header parens open at `paren_open`:
/// the body block when `{` follows, else up to and including the first `;`
/// at the header's own depths, else end of stream.
fn statement_end(
    cells: &[khymics_cst::Token],
    paren_match: &[Option<usize>],
    brace_match: &[Option<usize>],
    paren_open: usize,
) -> usize {
    let Some(paren_close) = paren_match.get(paren_open).copied().flatten() else {
        return cells.len();
    };
    let next = paren_close + 1;
    if text_at(cells, next) == Some("{") {
        if let Some(block_close) = brace_match.get(next).copied().flatten() {
            return block_close + 1;
        }
    }
    // Single-statement body: scan to `;` at relative depth zero.
    let mut depth = 0i32;
    let mut index = next;
    while index < cells.len() {
        match cells[index].text.as_str() {
            "{" | "(" | "[" => depth += 1,
            "}" | ")" | "]" => {
                if depth == 0 {
                    return index;
                }
                depth -= 1;
            }
            ";" if depth == 0 => return index + 1,
            _ => {}
        }
        index += 1;
    }
    cells.len()
}

/// End (exclusive) of an expression starting at `start` (lambda body,
/// arrow clause): stops before a top-level `;`, `,`, `)`, `]` or `}`.
fn expression_end(cells: &[khymics_cst::Token], start: usize) -> usize {
    let mut depth = 0i32;
    let mut index = start;
    while index < cells.len() {
        match cells[index].text.as_str() {
            "{" | "(" | "[" | "<" => {
                // `{` opens a block body (already handled by callers when
                // present); here it is an initializer/anonymous-function
                // body — track it so its inner `;`/`}` don't terminate.
                depth += 1;
            }
            "}" | ")" | "]" => {
                if depth == 0 {
                    return index;
                }
                depth -= 1;
            }
            ">" => {
                if depth > 0 {
                    depth -= 1;
                }
            }
            ";" | "," if depth == 0 => return index,
            _ => {}
        }
        index += 1;
    }
    cells.len()
}

/// `LocalScope` token analogue: the interval of the nearest enclosing
/// block / catch clause / switch block around `pos`.
fn local_scope(
    cells: &[khymics_cst::Token],
    brace_match: &[Option<usize>],
    pos: usize,
) -> (usize, usize) {
    let Some((open, close)) = innermost_block(cells, brace_match, pos) else {
        return (0, cells.len());
    };
    if is_switch_block(cells, brace_match, open) {
        // C#: `SwitchSectionSyntax => section.Parent` (整个 switch 块).
        return (open, close + 1);
    }
    // Catch clause: `catch (...)` directly before the block.
    if text_at(cells, open.wrapping_sub(1)) == Some(")") && open > 0 {
        let paren_match = paren_match_map(cells);
        if let Some(paren_open) = paren_match[open - 1] {
            if paren_open > 0
                && is_ident(cells, paren_open - 1)
                && name_at(cells, paren_open - 1) == "catch"
            {
                return (paren_open - 1, close + 1);
            }
        }
    }
    (open, close + 1)
}

// ---------------------------------------------------------------------------
// Declaration collection (`Declarations` + `DeclaredExtensionMethods`
// + enclosing-type facts)
// ---------------------------------------------------------------------------

fn collect_facts(cells: &[khymics_cst::Token]) -> Facts {
    let depth = depths(cells);
    let brace_match = matching_map(cells, "{", "}");
    let paren_match = paren_match_map(cells);
    let whole = (0, cells.len());
    let mut facts = Facts::default();

    // --- type bodies (enclosing-type facts for the invocation guard) ---
    let mut type_body_depths: HashSet<i32> = HashSet::new();
    for index in 0..cells.len() {
        if !TYPE_KEYWORDS.contains(&value_text(&cells[index].text)) || !is_ident(cells, index + 1) {
            continue;
        }
        let own_depth = depth[index].0;
        let mut has_base_list = false;
        let mut cursor = index + 2;
        // Skip a generic parameter list / record parameter list.
        if text_at(cells, cursor) == Some("<") {
            if let Some(close) = find_matching(cells, cursor, "<", ">") {
                cursor = close + 1;
            }
        }
        if text_at(cells, cursor) == Some("(") {
            if let Some(close) = paren_match.get(cursor).copied().flatten() {
                cursor = close + 1;
            }
        }
        while cursor < cells.len() && depth[cursor].0 == own_depth {
            match cells[cursor].text.as_str() {
                ":" => {
                    has_base_list = true;
                    break;
                }
                "{" | ";" => break,
                _ => cursor += 1,
            }
        }
        // The type body's `{` is the first `{` at this declaration's depth.
        let mut body_depth = None;
        for next in cursor..cells.len() {
            if cells[next].text == "{" && depth[next].0 == own_depth {
                body_depth = Some(own_depth + 1);
                break;
            }
            if cells[next].text == ";" && depth[next].0 == own_depth {
                break;
            }
        }
        // Modifiers immediately before the type keyword (`partial`).
        let mut is_partial = false;
        let mut back = index;
        while back > 0 {
            let prev = &cells[back - 1].text;
            if [";", "{", "}"].contains(&prev.as_str()) {
                break;
            }
            if prev == "partial" {
                is_partial = true;
            }
            if !is_identifier_text(prev) {
                break;
            }
            back -= 1;
        }
        if let Some(body_depth) = body_depth {
            type_body_depths.insert(body_depth);
            facts.type_bodies.push(TypeBodyInfo {
                body_depth,
                has_base_list,
                is_partial,
                members: HashSet::new(),
            });
        }
    }

    let at_type_body = |index: usize| -> bool {
        depth[index].1 == 0 && type_body_depths.contains(&depth[index].0)
    };

    // Record a declaration site. `name_index` is the identifier cell.
    // `kind` decides the scope rule:
    //   "local"    — VariableDeclarator / SingleVariableDesignation / local function (LocalScope)
    //   "param"    — ParameterSyntax (ParameterOwner)
    //   "foreach"  — ForEachStatementSyntax (the loop itself)
    //   "catch"    — CatchDeclarationSyntax (the catch clause)
    //   "query"    — query clauses (root)
    //   "typepar"  — TypeParameterSyntax (TypeParameterOwner)
    //   "loopstmt" — for/using/fixed declarator (the statement)
    let record = |facts: &mut Facts,
                  name: String,
                  name_index: usize,
                  kind: &str,
                  header_paren: Option<usize>,
                  depth: &[(i32, i32)],
                  type_body_depths: &HashSet<i32>| {
        let (lo, hi) = match kind {
            "query" => whole,
            "foreach" | "loopstmt" | "catch" => match header_paren {
                Some(open) => {
                    let start = open.wrapping_sub(1);
                    (
                        start,
                        statement_end(cells, &paren_match, &brace_match, open),
                    )
                }
                None => whole,
            },
            "param" => parameter_scope(cells, &paren_match, &brace_match, header_paren, name_index),
            "typepar" => type_parameter_scope(cells, depth, type_body_depths, name_index),
            _ => local_scope(cells, &brace_match, name_index),
        };
        facts.declarations.push((name, lo, hi));
    };

    // --- paired `Type name` declarations ---------------------------------
    for index in 0..cells.len() {
        if !is_ident(cells, index) || !is_ident(cells, index + 1) {
            continue;
        }
        let first = name_at(cells, index);
        if STATEMENT_KEYWORDS.contains(&first.as_str())
            || MODIFIER_KEYWORDS.contains(&first.as_str())
        {
            continue;
        }
        let follow = text_at(cells, index + 2);
        // A `.`/`::`/`>` follow would be a member access, not a declaration.
        let candidate_ok = match follow {
            None => true,
            Some(f) => f != "." && f != ">" && f != "::",
        };
        if !candidate_ok {
            continue;
        }
        let name_index = index + 1;
        let name = name_at(cells, name_index);

        // Member of a type body (field/method/property name): not a
        // `Declarations` entry (字段正是要访问的成员，不是遮挡), but it
        // feeds `TypeDeclaresMember`.
        if at_type_body(name_index) {
            if let Some(body) = facts
                .type_bodies
                .iter_mut()
                .find(|b| b.body_depth == depth[name_index].0)
            {
                body.members.insert(name.clone());
            }
            if follow == Some("(") && text_at(cells, index + 3) == Some("this") {
                facts.extension_methods.insert(name);
            }
            continue;
        }

        if depth[name_index].1 > 0 {
            // Inside some `(...)`: parameter / catch / foreach / for-init.
            let header = enclosing_paren(&paren_match, name_index);
            let owner = header.and_then(|open| {
                if open > 0 && is_ident(cells, open - 1) {
                    Some(name_at(cells, open - 1))
                } else {
                    None
                }
            });
            match owner.as_deref() {
                Some("catch") => record(
                    &mut facts,
                    name,
                    name_index,
                    "catch",
                    header,
                    &depth,
                    &type_body_depths,
                ),
                Some("foreach") => record(
                    &mut facts,
                    name,
                    name_index,
                    "foreach",
                    header,
                    &depth,
                    &type_body_depths,
                ),
                Some("for") | Some("using") | Some("fixed") => record(
                    &mut facts,
                    name,
                    name_index,
                    "loopstmt",
                    header,
                    &depth,
                    &type_body_depths,
                ),
                _ => record(
                    &mut facts,
                    name,
                    name_index,
                    "param",
                    header,
                    &depth,
                    &type_body_depths,
                ),
            }
        } else {
            // Local declarator / pattern variable / local function name.
            record(
                &mut facts,
                name,
                name_index,
                "local",
                None,
                &depth,
                &type_body_depths,
            );
        }
    }

    // --- `Type<...> name` / `Type[] name` / `Type? name` declarations ----
    for index in 0..cells.len() {
        if !["<", "]", "?"].contains(&cells[index].text.as_str()) || !is_ident(cells, index + 1) {
            continue;
        }
        let close = if cells[index].text == "<" {
            find_matching(cells, index, "<", ">")
        } else {
            Some(index)
        };
        let Some(close) = close else { continue };
        let name_index = close + 1;
        if !is_ident(cells, name_index) {
            continue;
        }
        let follow = text_at(cells, name_index + 1);
        if !matches!(follow, Some("=" | ";" | "," | ")" | ":" | "{")) {
            continue;
        }
        // A `?` candidate followed by `:` is a conditional branch, not a
        // declaration (`a ? b : c`).
        if cells[index].text == "?" && follow == Some(":") {
            continue;
        }
        let name = name_at(cells, name_index);
        if at_type_body(name_index) {
            if let Some(body) = facts
                .type_bodies
                .iter_mut()
                .find(|b| b.body_depth == depth[name_index].0)
            {
                body.members.insert(name);
            }
            continue;
        }
        if depth[name_index].1 > 0 {
            let header = enclosing_paren(&paren_match, name_index);
            let owner = header.and_then(|open| {
                if open > 0 && is_ident(cells, open - 1) {
                    Some(name_at(cells, open - 1))
                } else {
                    None
                }
            });
            match owner.as_deref() {
                Some("catch") => record(
                    &mut facts,
                    name,
                    name_index,
                    "catch",
                    header,
                    &depth,
                    &type_body_depths,
                ),
                Some("foreach") => record(
                    &mut facts,
                    name,
                    name_index,
                    "foreach",
                    header,
                    &depth,
                    &type_body_depths,
                ),
                Some("for") | Some("using") | Some("fixed") => record(
                    &mut facts,
                    name,
                    name_index,
                    "loopstmt",
                    header,
                    &depth,
                    &type_body_depths,
                ),
                _ => record(
                    &mut facts,
                    name,
                    name_index,
                    "param",
                    header,
                    &depth,
                    &type_body_depths,
                ),
            }
        } else {
            record(
                &mut facts,
                name,
                name_index,
                "local",
                None,
                &depth,
                &type_body_depths,
            );
        }
    }

    // --- bare lambda parameters: `x => ...`, `(x, y) => ...` --------------
    for index in 0..cells.len() {
        if cells[index].text != "=>" {
            continue;
        }
        let body_start = index + 1;
        let lambda_end = if text_at(cells, body_start) == Some("{") {
            brace_match
                .get(body_start)
                .copied()
                .flatten()
                .map(|close| close + 1)
                .unwrap_or(cells.len())
        } else {
            expression_end(cells, body_start)
        };
        if index >= 1 && text_at(cells, index - 1) == Some(")") {
            // Find the matching `(` backwards.
            let mut depth_paren = 0i32;
            let mut cursor = index - 1;
            let mut open = None;
            loop {
                match cells[cursor].text.as_str() {
                    ")" => depth_paren += 1,
                    "(" => {
                        depth_paren -= 1;
                        if depth_paren == 0 {
                            open = Some(cursor);
                            break;
                        }
                    }
                    _ => {}
                }
                if cursor == 0 {
                    break;
                }
                cursor -= 1;
            }
            if let Some(open) = open {
                for inside in open + 1..index - 1 {
                    if is_ident(cells, inside)
                        && text_at(cells, inside - 1) != Some(".")
                        && matches!(text_at(cells, inside + 1), Some("," | ")"))
                        && !already_recorded(&facts.declarations, &name_at(cells, inside), inside)
                    {
                        facts
                            .declarations
                            .push((name_at(cells, inside), open, lambda_end));
                    }
                }
            }
        } else if index >= 1 && is_ident(cells, index - 1) {
            let name_index = index - 1;
            if !already_recorded(&facts.declarations, &name_at(cells, name_index), name_index) {
                facts
                    .declarations
                    .push((name_at(cells, name_index), name_index, lambda_end));
            }
        }
    }

    // --- `out (x, y)` deconstruction ------------------------------------
    for index in 0..cells.len() {
        if cells[index].text != "(" || !is_ident(cells, index.wrapping_sub(1)) || index == 0 {
            continue;
        }
        if name_at(cells, index - 1) != "out" {
            continue;
        }
        let Some(close) = paren_match.get(index).copied().flatten() else {
            continue;
        };
        for inside in index + 1..close {
            if is_ident(cells, inside)
                && matches!(text_at(cells, inside - 1), Some("(" | ","))
                && matches!(text_at(cells, inside + 1), Some("," | ")"))
            {
                let name = name_at(cells, inside);
                if !already_recorded(&facts.declarations, &name, inside) {
                    let (lo, hi) = local_scope(cells, &brace_match, inside);
                    facts.declarations.push((name, lo, hi));
                }
            }
        }
    }

    // --- type parameters `<T, ...>` on declarations ----------------------
    for index in 0..cells.len() {
        if cells[index].text != "<" || index == 0 || !is_ident(cells, index - 1) {
            continue;
        }
        let prev = index - 1;
        // Declaration site: `class Name<` / `Type Name<` — an identifier
        // directly before the name means the `<` opens a declaration
        // parameter list rather than a comparison/call type argument.
        // (A call `M<T>(...)` also matches this shape; its arguments are
        // recorded as type parameters, which only ever *keeps* a `this.`
        // — the safe direction.)
        let declaration_site = prev > 0 && is_ident(cells, prev - 1);
        if !declaration_site {
            continue;
        }
        let Some(close) = find_matching(cells, index, "<", ">") else {
            continue;
        };
        for inside in index + 1..close {
            if is_ident(cells, inside)
                && matches!(text_at(cells, inside - 1), Some("<" | ","))
                && matches!(text_at(cells, inside + 1), Some("," | ">" | ":"))
            {
                let name = name_at(cells, inside);
                if !already_recorded(&facts.declarations, &name, inside) {
                    let (lo, hi) = type_parameter_scope(cells, &depth, &type_body_depths, inside);
                    facts.declarations.push((name, lo, hi));
                }
            }
        }
    }

    // --- query clauses: `from x in`, `let x =`, `join x in`, `into x` ----
    for index in 0..cells.len() {
        if !is_ident(cells, index) {
            continue;
        }
        let keyword = name_at(cells, index);
        let is_clause = matches!(keyword.as_str(), "from" | "let" | "join" | "into")
            && is_ident(cells, index + 1)
            && matches!(text_at(cells, index + 2), Some("in" | "="));
        if is_clause {
            let name_index = index + 1;
            let name = name_at(cells, name_index);
            if !already_recorded(&facts.declarations, &name, name_index) {
                facts.declarations.push((name, whole.0, whole.1));
            }
        }
    }

    facts
}

fn already_recorded(declarations: &[(String, usize, usize)], name: &str, _site: usize) -> bool {
    // Sites are not retained; a name already collected anywhere is not
    // re-added by the heuristic passes (the paired-pattern passes run
    // first and own the precise scopes).
    declarations.iter().any(|(n, _, _)| n == name)
}

/// The `(` enclosing `pos` (smallest paren pair containing it).
fn enclosing_paren(paren_match: &[Option<usize>], pos: usize) -> Option<usize> {
    let mut best: Option<usize> = None;
    for (open, close) in paren_match.iter().enumerate() {
        if let Some(close) = close {
            if open < pos && pos <= *close && best.is_none_or(|b| open > b) {
                best = Some(open);
            }
        }
    }
    best
}

/// `ParameterOwner`: anonymous function / local function / member
/// declaration ancestor. Token analogue: a lambda parameter list scopes
/// to the lambda; a local-function parameter list to the local function;
/// anything else (member parameters in this stream) to the whole stream.
fn parameter_scope(
    cells: &[khymics_cst::Token],
    paren_match: &[Option<usize>],
    brace_match: &[Option<usize>],
    header_paren: Option<usize>,
    _name_index: usize,
) -> (usize, usize) {
    let whole = (0, cells.len());
    let Some(open) = header_paren else {
        return whole;
    };
    let Some(close) = paren_match.get(open).copied().flatten() else {
        return whole;
    };
    // Lambda: `(...) => body`.
    if text_at(cells, close + 1) == Some("=>") {
        let body_start = close + 2;
        let end = if text_at(cells, body_start) == Some("{") {
            brace_match
                .get(body_start)
                .copied()
                .flatten()
                .map(|c| c + 1)
                .unwrap_or(cells.len())
        } else {
            expression_end(cells, body_start)
        };
        return (open, end);
    }
    // Local function: `Type Name(...) { ... }` inside a block. The
    // header's owner identifier; the body `{` after `)` decides.
    if text_at(cells, close + 1) == Some("{") && open > 0 && is_ident(cells, open - 1) {
        let depth = depths(cells);
        let in_block = depth[open - 1].0 > 0;
        if in_block {
            let body_open = close + 1;
            let end = brace_match
                .get(body_open)
                .copied()
                .flatten()
                .map(|c| c + 1)
                .unwrap_or(cells.len());
            let start = open - 1;
            return (start, end);
        }
    }
    whole
}

/// `TypeParameterOwner`: local function / member declaration ancestor.
fn type_parameter_scope(
    cells: &[khymics_cst::Token],
    depth: &[(i32, i32)],
    type_body_depths: &HashSet<i32>,
    name_index: usize,
) -> (usize, usize) {
    // At a type-body depth this is a member/type declaration: the C#
    // owner is that member declaration, which for a whole-stream pass is
    // approximated by the whole stream (wider = conservative). Inside a
    // block it is a local function's type parameter.
    if depth[name_index].1 == 0 && type_body_depths.contains(&depth[name_index].0) {
        return (0, cells.len());
    }
    if depth[name_index].0 > 0 {
        let (lo, hi) = local_scope(cells, &matching_map(cells, "{", "}"), name_index);
        return (lo, hi);
    }
    (0, cells.len())
}

// ---------------------------------------------------------------------------
// `TypeNames`: names written in type position
// ---------------------------------------------------------------------------

/// 方法体里写在类型位上的名字，以及点连名字最左边那一段里不是局部的（类型或命名空间）。
fn type_names<'a>(
    cells: &[khymics_cst::Token],
    facts: &Facts,
    local_names: impl Iterator<Item = &'a String> + Clone,
) -> HashSet<String> {
    let locals: HashSet<String> = local_names.cloned().collect();
    let mut names: HashSet<String> = HashSet::new();

    // Chain heads: maximal dotted chains whose head is not a declared
    // local (the shortener's `TypeNames` analogue). A chain head in
    // expression position is a receiver/namespace/type — all of these
    // block per C# ("成员查找本来就先于外层类型，这里多挡一层").
    let mut index = 0usize;
    while index < cells.len() {
        if is_ident(cells, index) && text_at(cells, index.wrapping_sub(1)) != Some(".") {
            // Parse a chain: Seg ('.' Seg)*, Seg optionally generic.
            let mut end = index + 1;
            let mut segments = 1usize;
            let mut has_generic = false;
            if text_at(cells, end) == Some("<") {
                if let Some(close) = find_matching(cells, end, "<", ">") {
                    has_generic = true;
                    end = close + 1;
                }
            }
            loop {
                if text_at(cells, end) == Some(".") && is_ident(cells, end + 1) {
                    segments += 1;
                    end += 2;
                    if text_at(cells, end) == Some("<") {
                        if let Some(close) = find_matching(cells, end, "<", ">") {
                            has_generic = true;
                            end = close + 1;
                        }
                    }
                } else {
                    break;
                }
            }
            if (segments > 1 || has_generic) && !locals.contains(&name_at(cells, index)) {
                names.insert(name_at(cells, index));
            }
            index = end.max(index + 1);
            continue;
        }
        index += 1;
    }

    // Identifiers in obvious type positions:
    // - after `new` (`new Foo(...)`, `new Foo { ... }`)
    // - the type of a declaration whose name is declared/member
    //   (`Color c;` — the first of a `Type name` pair)
    // - generic argument heads (`M<Color>(...)`)
    // Over-blocking only ever keeps an extra `this.` (safe direction).
    for idx in 0..cells.len() {
        if is_ident(cells, idx) && idx > 0 && is_ident(cells, idx - 1) {
            let prev_name = name_at(cells, idx - 1);
            if prev_name == "new" {
                names.insert(name_at(cells, idx));
            }
        }
        if is_ident(cells, idx) && is_ident(cells, idx + 1) {
            // `Type name`: the type token is in type position.
            names.insert(name_at(cells, idx));
        }
        if cells[idx].text == "<" {
            // Argument heads inside `<...>`: ident right after `<` or `,`
            // at the top angle level.
            if let Some(close) = find_matching(cells, idx, "<", ">") {
                let mut angle = 0i32;
                for inside in idx + 1..close {
                    match cells[inside].text.as_str() {
                        "<" => angle += 1,
                        ">" => angle -= 1,
                        _ => {
                            if angle == 0
                                && is_ident(cells, inside)
                                && matches!(cells[inside - 1].text.as_str(), "<" | ",")
                            {
                                names.insert(name_at(cells, inside));
                            }
                        }
                    }
                }
            }
        }
    }

    // Declared member names are not type-position blockers by themselves;
    // but a member name that is also a declared local's type is already
    // covered above. Nothing extra: `facts` is used for the locals set
    // the caller computed from scopes.
    let _ = facts;
    names
}

// ---------------------------------------------------------------------------
// `CanOmit`
// ---------------------------------------------------------------------------

/// `this` `.` `name` at `index` (simple member access only; `this?.x`
/// is a conditional access and never matches).
fn is_this_access(cells: &[khymics_cst::Token], index: usize) -> bool {
    is_ident(cells, index)
        && name_at(cells, index) == "this"
        && text_at(cells, index + 1) == Some(".")
        && is_ident(cells, index + 2)
}

#[allow(clippy::too_many_arguments)]
fn can_omit(
    cells: &[khymics_cst::Token],
    this_index: usize,
    member_index: usize,
    name: &str,
    blocked: &HashSet<String>,
    scopes: &HashMap<String, Vec<(usize, usize)>>,
    facts: &Facts,
    keep_this_for_invocation: Option<&dyn Fn(&str) -> bool>,
) -> bool {
    if name.is_empty()
        || blocked.contains(name)
        || is_contextual(name)
        || name.ends_with("k__BackingField")
    {
        return false;
    }

    // 扩展方法调用在 C# 中必须显式写出 `this.` 接收者（去掉会 CS0103 或误绑同名静态/基类方法）。
    let mut member_end = member_index + 1;
    if text_at(cells, member_end) == Some("<") {
        if let Some(close) = find_matching(cells, member_end, "<", ">") {
            member_end = close + 1;
        }
    }
    if text_at(cells, member_end) == Some("(") {
        if keep_this_for_invocation.is_some_and(|keep| keep(name)) {
            return false;
        }

        let enclosing = enclosing_type(facts, cells, this_index);
        let is_declared_on_enclosing = enclosing.is_some_and(|body| body.members.contains(name));
        if !is_declared_on_enclosing {
            if facts.extension_methods.contains(name) {
                return false;
            }

            if let Some(body) = enclosing {
                if !body.has_base_list && !body.is_partial && !is_system_object_method(name) {
                    return false;
                }
            }
        }
    }

    let Some(declared) = scopes.get(name) else {
        return true;
    };
    !declared
        .iter()
        .any(|(lo, hi)| *lo <= this_index && this_index < *hi)
}

/// The innermost type body containing `pos` (`access.Ancestors().OfType<TypeDeclarationSyntax>().FirstOrDefault()`).
fn enclosing_type<'a>(
    facts: &'a Facts,
    cells: &[khymics_cst::Token],
    pos: usize,
) -> Option<&'a TypeBodyInfo> {
    let depth = depths(cells);
    let brace = depth[pos].0;
    facts
        .type_bodies
        .iter()
        .filter(|body| body.body_depth <= brace)
        .max_by_key(|body| body.body_depth)
}

fn is_system_object_method(name: &str) -> bool {
    matches!(
        name,
        "ToString" | "Equals" | "GetHashCode" | "GetType" | "MemberwiseClone"
    )
}

/// <summary>
/// 上下文关键字收成裸名字后可能换了含义：<c>value</c>（set/add/remove 的隐式形参）、
/// <c>await</c>、<c>nameof</c>、<c>field</c>（C# 14 访问器里的后备字段）、<c>var</c>、
/// <c>from</c>（查询表达式开头）……一律保留 <c>this.</c>。<c>_</c> 可能是弃元。
/// </summary>
fn is_contextual(name: &str) -> bool {
    // The C# predicate is `_`/`value`/`field` plus
    // `SyntaxFacts.GetContextualKeywordKind(name) != None`. The keyword
    // list below is the established token-level equivalent already used
    // by csharp_name_shortener.
    matches!(name, "_" | "value" | "field") || CONTEXTUAL_NAMES.contains(&name)
}

const CONTEXTUAL_NAMES: &[&str] = &[
    "await",
    "nameof",
    "var",
    "from",
    "select",
    "where",
    "group",
    "join",
    "let",
    "on",
    "equals",
    "by",
    "ascending",
    "descending",
    "into",
    "orderby",
    "when",
    "alias",
    "async",
    "dynamic",
    "get",
    "set",
    "add",
    "remove",
    "init",
    "record",
    "with",
    "yield",
    "partial",
    "managed",
    "unmanaged",
    "scoped",
    "file",
    "required",
    "nint",
    "nuint",
    "extension",
    "global",
];
