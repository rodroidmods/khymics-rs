//! Port of `Khymics.Decompiler/Emit/CSharpNameShortener.cs` — adapted to
//! `khymics_cst::TokenStream` (the established `*Syntax -> TokenStream`
//! mapping; the sidecar re-parses the text).
//!
//! C# is a `CSharpSyntaxRewriter` over Roslyn nodes whose decisions turn on
//! node kinds (a `QualifiedNameSyntax` in type position vs a
//! `MemberAccessExpressionSyntax` in expression position, generic names,
//! own-instance receivers). A flat token stream has no node kinds, so the
//! same decisions are taken over maximal dotted identifier chains:
//! - `VisitQualifiedName` + the prefix half of `VisitMemberAccessExpression`
//!   share `Shortened(text)` — one prefix-stripping step over the chain.
//! - The member-access extras (shadowed receiver, host-type bare member,
//!   generic-receiver guard, `OwnInstance`) are token-context checks around
//!   the chain, documented at each site.
//! - `LocalNames(node)` (C# `CSharpThisQualifier.DeclaredNames`) becomes a
//!   token-pattern scan for declaration shapes (see `collect_declared_names`);
//!   it over-collects rather than under-collects, which only ever *reduces*
//!   shortening (the safe direction).
//! - The closing `CSharpThisQualifier.OmitRedundant` pass delegates to
//!   `CSharpThisQualifier::omit_redundant` (scoped version, default args),
//!   exactly as C# `Shorten` calls `CSharpThisQualifier.OmitRedundant`.
//!   `DeclaredNames` likewise delegates to
//!   `CSharpThisQualifier::declared_names` (superset of the old local scan:
//!   also covers deconstruction, query clauses and type parameters, which
//!   only ever *reduces* shortening — the safe direction).
//!
//! Token texts are first re-lexed with the type renderer's lexer so a chain
//! spelled as one token (`"System.Collections.Generic.List"`) and the same
//! chain spelled token-per-piece compare equal; trivia rides on the first /
//! last cell of the original token.

use std::collections::HashSet;

use khymics_cst::{Token, TokenStream};

use super::csharp_this_qualifier::CSharpThisQualifier;
use super::csharp_type_renderer::token_stream_from_text;

pub struct CSharpNameShortener;

impl CSharpNameShortener {
    /// NOTE(contract): the fourth parameter is the file's declared
    /// *namespaces* (the E1 stub called it `declared_members`; the sole
    /// caller passes `(types, namespaces)` from `declared_names`).
    pub fn shorten(
        ts: TokenStream,
        namespace: &str,
        declared_types: &[String],
        declared_namespaces: &[String],
        declaring_name: &str,
    ) -> TokenStream {
        let cells = expand_tokens(&ts);
        let types: HashSet<&str> = declared_types.iter().map(|s| s.as_str()).collect();
        let namespaces: HashSet<&str> = declared_namespaces.iter().map(|s| s.as_str()).collect();
        let enclosing = chain(namespace);
        let self_type = if declaring_name.is_empty() {
            None
        } else {
            Some(declaring_name)
        };
        let self_parameters = self_type
            .map(|self_name| self_type_parameters(&cells, self_name))
            .unwrap_or_default();
        let scan = scan_declarations(&cells, self_type);

        let shortener = Shortener {
            enclosing: &enclosing,
            types: &types,
            namespaces: &namespaces,
            shadowing: &scan.declared_names,
            self_type,
            self_parameters: &self_parameters,
        };
        let shortened = shortener.rewrite_chains(&cells);
        // C# `Shorten` ends with `CSharpThisQualifier.OmitRedundant` (default
        // outerNames / keepThisForInvocation). The scoped qualifier supersedes
        // the old whole-stream analogue: scoped declarations are strictly
        // narrower than the whole-stream union, so it can only omit more
        // `this.` that the scope analysis proves safe.
        let mut shortened_stream = TokenStream::new();
        shortened_stream.tokens = shortened;
        let omitted_stream = CSharpThisQualifier::omit_redundant(shortened_stream, None, None);
        let omitted = omitted_stream.tokens;

        let mut out = TokenStream::new();
        out.tokens = omitted;
        out
    }
}

// ---------------------------------------------------------------------------
// Token cells
// ---------------------------------------------------------------------------

fn expand_tokens(ts: &TokenStream) -> Vec<Token> {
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
    // previous cell's trailing trivia at the end of the stream).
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

fn is_ident(cells: &[Token], index: usize) -> bool {
    cells
        .get(index)
        .is_some_and(|t| is_identifier_text(&t.text))
}

fn text_at<'a>(cells: &'a [Token], index: usize) -> Option<&'a str> {
    cells.get(index).map(|t| t.text.as_str())
}

fn name_at(cells: &[Token], index: usize) -> String {
    value_text(&cells[index].text).to_string()
}

/// 当前命名空间及其各级外层，由内到外；最后一项是全局命名空间。
fn chain(current: &str) -> Vec<String> {
    let mut result = Vec::new();
    let mut value = current.to_string();
    while !value.is_empty() {
        result.push(value.clone());
        value = match value.rfind('.') {
            Some(dot) => value[..dot].to_string(),
            None => String::new(),
        };
    }
    result.push(String::new());
    result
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

// ---------------------------------------------------------------------------
// Chain parsing (the token-level `Dotted`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct Segment {
    /// Index of the identifier cell.
    ident: usize,
    /// Exclusive end of the segment (past `>` when generic).
    end: usize,
    /// Identifier value text (no `@`).
    name: String,
    has_generic: bool,
    /// Top-level generic argument plain identifier names; `None` for an
    /// argument that is not a bare identifier.
    generic_args: Vec<Option<String>>,
}

fn parse_segment(cells: &[Token], start: usize) -> Option<Segment> {
    if !is_ident(cells, start) {
        return None;
    }
    let name = name_at(cells, start);
    let mut end = start + 1;
    let mut generic_args = Vec::new();
    let mut has_generic = false;
    if text_at(cells, end) == Some("<") {
        if let Some(close) = find_matching(cells, end, "<", ">") {
            has_generic = true;
            generic_args = split_generic_args(cells, end + 1, close);
            end = close + 1;
        }
    }
    Some(Segment {
        ident: start,
        end,
        name,
        has_generic,
        generic_args,
    })
}

fn split_generic_args(cells: &[Token], from: usize, to: usize) -> Vec<Option<String>> {
    let mut args = Vec::new();
    let mut angle = 0i32;
    let mut paren = 0i32;
    let mut bracket = 0i32;
    let mut arg_start = from;
    let mut index = from;
    while index <= to {
        let at_end = index == to;
        let text = if at_end {
            ","
        } else {
            cells[index].text.as_str()
        };
        if at_end || (text == "," && angle == 0 && paren == 0 && bracket == 0) {
            args.push(plain_identifier_in(cells, arg_start, index));
            arg_start = index + 1;
        } else {
            match text {
                "<" => angle += 1,
                ">" => angle -= 1,
                "(" => paren += 1,
                ")" => paren -= 1,
                "[" => bracket += 1,
                "]" => bracket -= 1,
                _ => {}
            }
        }
        index += 1;
    }
    args
}

fn plain_identifier_in(cells: &[Token], from: usize, to: usize) -> Option<String> {
    if to - from == 1 && is_ident(cells, from) {
        Some(name_at(cells, from))
    } else {
        None
    }
}

/// A maximal dotted chain starting at `start`: `Seg ('.' Seg)*`.
fn parse_chain(cells: &[Token], start: usize) -> Option<(Vec<Segment>, usize)> {
    let first = parse_segment(cells, start)?;
    let mut segments = vec![first];
    loop {
        let tail = segments.last().expect("non-empty").end;
        if text_at(cells, tail) != Some(".") || !is_ident(cells, tail + 1) {
            break;
        }
        let segment = parse_segment(cells, tail + 1)?;
        segments.push(segment);
    }
    let end = segments.last().expect("non-empty").end;
    Some((segments, end))
}

// ---------------------------------------------------------------------------
// Declaration scan (`DeclaredNames` token analogue + ThisQualifier inputs)
// ---------------------------------------------------------------------------

struct DeclarationScan {
    /// Every local/parameter/out/catch/foreach/lambda/type-parameter name
    /// found anywhere in the stream, regardless of scope.
    declared_names: HashSet<String>,
    // NOTE(port): earlier scaffolding fields (declared-on-type members,
    // extension-method names, host partial/base-list facts for a `this.`
    // invocation guard) were deleted as dead state — the C# shortener's
    // guard inputs come from `CSharpThisQualifier.DeclaredNames` (see
    // `csharp_this_qualifier.rs`), which this scan delegates to below.
}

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

fn depths(cells: &[Token]) -> Vec<(i32, i32)> {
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

fn type_body_depths(cells: &[Token], depths: &[(i32, i32)]) -> HashSet<i32> {
    let mut result = HashSet::new();
    for index in 0..cells.len() {
        if TYPE_KEYWORDS.contains(&value_text(&cells[index].text)) && is_ident(cells, index + 1) {
            // The type body's `{` is the first `{` at the declaration's own
            // brace depth after the name (skipping a record parameter list).
            let own_depth = depths[index].0;
            for next in index + 1..cells.len() {
                if cells[next].text == "{" && depths[next].0 == own_depth {
                    result.insert(own_depth + 1);
                    break;
                }
                if cells[next].text == ";" && depths[next].0 == own_depth {
                    break;
                }
            }
        }
    }
    result
}

/// 宿主类型按自己类型形参写出的实例的参数名。类型声明不在流里（或宿主
/// 没有形参）时为空。
fn self_type_parameters(cells: &[Token], self_type: &str) -> Vec<String> {
    for index in 0..cells.len() {
        if TYPE_KEYWORDS.contains(&value_text(&cells[index].text))
            && is_ident(cells, index + 1)
            && name_at(cells, index + 1) == self_type
            && text_at(cells, index + 2) == Some("<")
        {
            let open = index + 2;
            let Some(close) = find_matching(cells, open, "<", ">") else {
                return Vec::new();
            };
            let mut params = Vec::new();
            let mut depth = 0i32;
            for cursor in open + 1..close {
                match cells[cursor].text.as_str() {
                    "<" => depth += 1,
                    ">" => depth -= 1,
                    _ => {
                        if depth == 0
                            && is_ident(cells, cursor)
                            && matches!(cells[cursor - 1].text.as_str(), "<" | ",")
                            && matches!(cells[cursor + 1].text.as_str(), "," | ">")
                        {
                            params.push(name_at(cells, cursor));
                        }
                    }
                }
            }
            return params;
        }
    }
    Vec::new()
}

fn scan_declarations(cells: &[Token], _self_type: Option<&str>) -> DeclarationScan {
    let depths = depths(cells);
    let type_depths = type_body_depths(cells, &depths);
    // `DeclaredNames` delegates to the scoped qualifier's collector (see file
    // header); type-body members are intentionally excluded from the local
    // scan below (they are the things being accessed, not shadowing locals).
    let mut cells_stream = TokenStream::new();
    cells_stream.tokens = cells.to_vec();
    let mut declared_names: HashSet<String> = CSharpThisQualifier::declared_names(&cells_stream)
        .into_iter()
        .collect();

    // A declaration candidate found at cell `name_index`; at a type body's
    // own depth outside any parameter list it is a member, not a local.
    let note_candidate = |name_index: usize, declared_names: &mut HashSet<String>| {
        let (brace, paren) = depths[name_index];
        if paren == 0 && type_depths.contains(&brace) {
            // type-body member declaration: not a shadowing local
        } else {
            declared_names.insert(name_at(cells, name_index));
        }
    };

    for index in 0..cells.len() {
        // `Type name` adjacent pair (local declarations, parameters, pattern
        // variables, method/property/field names, local functions).
        if is_ident(cells, index) && is_ident(cells, index + 1) {
            let first = name_at(cells, index);
            if !STATEMENT_KEYWORDS.contains(&first.as_str())
                && !MODIFIER_KEYWORDS.contains(&first.as_str())
            {
                let follow = text_at(cells, index + 2);
                // `Name<T>(...)` method declarations take `<` as a follow;
                // a `.`/`::` follow would be a member access, not a declaration.
                let candidate_ok = match follow {
                    None => true,
                    Some(f) => f != "." && f != ">" && f != "::",
                };
                if candidate_ok {
                    note_candidate(index + 1, &mut declared_names);
                }
            }
        }

        // `Type<...> name` / `Type[] name` / `Type? name` declarations.
        if ["<", "]", "?"].contains(&cells[index].text.as_str()) && is_ident(cells, index + 1) {
            let close = if cells[index].text == "<" {
                find_matching(cells, index, "<", ">")
            } else {
                Some(index)
            };
            if let Some(close) = close {
                let name_index = close + 1;
                if is_ident(cells, name_index) {
                    let follow = text_at(cells, name_index + 1);
                    if matches!(follow, Some("=" | ";" | "," | ")" | ":" | "{")) {
                        // Don't read a conditional branch (`a ? b : c` has
                        // `:` as the follow, which is also a declaration
                        // follow after `foreach (Type name :` never occurs;
                        // a `?` candidate followed by `:` is a branch).
                        if !(cells[index].text == "?" && follow == Some(":")) {
                            note_candidate(name_index, &mut declared_names);
                        }
                    }
                }
            }
        }

        // Bare lambda parameters: `x => ...`, `(x, y) => ...`.
        if cells[index].text == "=>" {
            if index >= 1 && text_at(cells, index - 1) == Some(")") {
                // Find the matching `(` backwards.
                let mut depth = 0i32;
                let mut cursor = index - 1;
                let mut open = None;
                loop {
                    match cells[cursor].text.as_str() {
                        ")" => depth += 1,
                        "(" => {
                            depth -= 1;
                            if depth == 0 {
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
                        {
                            declared_names.insert(name_at(cells, inside));
                        }
                    }
                }
            } else if index >= 1 && is_ident(cells, index - 1) {
                declared_names.insert(name_at(cells, index - 1));
            }
        }
    }

    DeclarationScan { declared_names }
}

// ---------------------------------------------------------------------------
// The shortener proper
// ---------------------------------------------------------------------------

struct Shortener<'a> {
    enclosing: &'a [String],
    types: &'a HashSet<&'a str>,
    namespaces: &'a HashSet<&'a str>,
    shadowing: &'a HashSet<String>,
    self_type: Option<&'a str>,
    self_parameters: &'a [String],
}

impl Shortener<'_> {
    fn rewrite_chains(&self, cells: &[Token]) -> Vec<Token> {
        let mut out: Vec<Token> = Vec::with_capacity(cells.len());
        let mut index = 0usize;
        while index < cells.len() {
            if !is_ident(cells, index)
                || text_at(cells, index.wrapping_sub(1)) == Some(".") && index > 0
                || index > 0 && text_at(cells, index - 1) == Some("::")
            {
                out.push(cells[index].clone());
                index += 1;
                continue;
            }
            let Some((segments, end)) = parse_chain(cells, index) else {
                out.push(cells[index].clone());
                index += 1;
                continue;
            };
            if segments.len() == 1 && !segments[0].has_generic {
                out.push(cells[index].clone());
                index += 1;
                continue;
            }
            match self.rewrite_chain(cells, index, &segments, end) {
                Some(replacement) => {
                    out.extend(replacement);
                    index = end;
                }
                None => {
                    // No shortening: emit the head cell only, so chains
                    // inside generic arguments still get their visit
                    // (C# visits children under the generic-receiver guard
                    // failure).
                    out.push(cells[index].clone());
                    index += 1;
                }
            }
        }
        out
    }

    fn rewrite_chain(
        &self,
        cells: &[Token],
        start: usize,
        segments: &[Segment],
        end: usize,
    ) -> Option<Vec<Token>> {
        let has_generic = segments.iter().any(|s| s.has_generic);
        if has_generic {
            // OwnInstance path only; anything else with a generic receiver
            // must not be shortened (the C# guard).
            let _generic_index = self.own_instance_index(segments)?;
            let names: Vec<String> = segments.iter().map(|s| s.name.clone()).collect();
            let shortened = self.shortened_names(&names, cells, start, end);
            let kept = shortened.as_ref().unwrap_or(&names);
            if !self.try_bare(kept, cells, start, end) {
                return None;
            }
            let kept = self.bare_result(kept);
            let skip = names.len() - kept.len();
            return Some(emit_segment_suffix(cells, segments, skip, start));
        }

        let names: Vec<String> = segments.iter().map(|s| s.name.clone()).collect();
        // 局部和类型同名时，接收者是局部就不能按类型前缀省。
        if self.shadowing.contains(&names[0]) {
            return Some(cells[start..end].to_vec());
        }
        let shortened = self.shortened_names(&names, cells, start, end);
        let kept: &[String] = match &shortened {
            Some(kept) => kept,
            None => &names,
        };
        let kept_vec;
        let kept: &[String] = if self.try_bare(kept, cells, start, end) {
            kept_vec = self.bare_result(kept);
            &kept_vec
        } else {
            kept
        };
        if kept.len() == names.len() && shortened.is_none() {
            return Some(cells[start..end].to_vec());
        }
        let skip = names.len() - kept.len();
        Some(emit_segment_suffix(cells, segments, skip, start))
    }

    /// `OwnInstance`: the segment that is the host type written with its own
    /// type parameters (`MonoSingleton<T>`), with plain segments before it.
    fn own_instance_index(&self, segments: &[Segment]) -> Option<usize> {
        let self_type = self.self_type?;
        if self.self_parameters.is_empty() {
            return None;
        }
        for (index, segment) in segments.iter().enumerate() {
            if !segment.has_generic || segment.name != self_type {
                continue;
            }
            if segments[..index].iter().any(|s| s.has_generic)
                || segments[index + 1..].iter().any(|s| s.has_generic)
            {
                continue;
            }
            if segment.generic_args.len() != self.self_parameters.len() {
                continue;
            }
            let matches = segment
                .generic_args
                .iter()
                .zip(self.self_parameters.iter())
                .all(|(arg, param)| arg.as_ref() == Some(param));
            if matches {
                return Some(index);
            }
        }
        None
    }

    /// `Dotted` + `Shortened`: the names after stripping the longest
    /// resolvable enclosing-namespace prefix, or `None` when nothing can be
    /// stripped. Also returns the FULL name list unchanged when the
    /// declared-type prefix itself fails to resolve — the caller then only
    /// gets the bare-member treatment, exactly like C#'s
    /// `Shortened(text) ?? text`.
    fn shortened_names(
        &self,
        names: &[String],
        _cells: &[Token],
        _start: usize,
        _end: usize,
    ) -> Option<Vec<String>> {
        let type_len = self.declared_type_prefix_len(names)?;
        let type_names = &names[..type_len];
        let type_text = type_names.join(".");
        for (level, prefix) in self.enclosing.iter().enumerate() {
            if prefix.is_empty() || !type_text.starts_with(&format!("{prefix}.")) {
                continue;
            }
            let prefix_segments = prefix.split('.').count();
            let rest = &type_names[prefix_segments..];
            let head = &rest[0];
            if self.resolvable(head, level) {
                let mut kept: Vec<String> = rest.to_vec();
                kept.extend(names[type_len..].iter().cloned());
                return Some(kept);
            }
            return None;
        }
        None
    }

    /// 这串点连名字里最长的、本文件声明过的类型全名前缀。
    fn declared_type_prefix_len(&self, names: &[String]) -> Option<usize> {
        let mut len = names.len();
        while len >= 1 {
            let candidate = names[..len].join(".");
            if self.types.contains(candidate.as_str()) {
                return Some(len);
            }
            len -= 1;
        }
        None
    }

    /// 从当前命名空间往外找 `head`，会不会在到达 `level` 级之前先撞上同名的东西。
    fn resolvable(&self, head: &str, level: usize) -> bool {
        for inner in 0..level {
            let scope = &self.enclosing[inner];
            let candidate = if scope.is_empty() {
                head.to_string()
            } else {
                format!("{scope}.{head}")
            };
            if self.types.contains(candidate.as_str())
                || self.namespaces.contains(candidate.as_str())
            {
                return false;
            }
        }
        !self.shadowing.contains(head)
    }

    /// The host-type bare-member step (`SelfType.member` -> `member`), gated
    /// on the member not being shadowed and on expression context.
    fn try_bare(&self, names: &[String], cells: &[Token], start: usize, end: usize) -> bool {
        let Some(self_type) = self.self_type else {
            return false;
        };
        names.len() > 1
            && names[0] == self_type
            && !self.shadowing.contains(&names[1])
            && self.is_member_access_context(cells, start, end)
    }

    fn bare_result(&self, names: &[String]) -> Vec<String> {
        names[1..].to_vec()
    }

    /// Token-context approximation of "this chain is a member access, not a
    /// type name in a declaration / cast / typeof". Conservative: when in
    /// doubt, no bare stripping (the qualified spelling stays).
    fn is_member_access_context(&self, cells: &[Token], start: usize, end: usize) -> bool {
        let prev = if start > 0 {
            Some(cells[start - 1].text.as_str())
        } else {
            None
        };
        let prev_name = if start > 0 && is_ident(cells, start - 1) {
            Some(name_at(cells, start - 1))
        } else {
            None
        };
        // `new Host.Member` is a type position.
        if prev == Some("new") {
            return false;
        }
        // A declaration name follows the chain: `Host.Nested x;`.
        if is_ident(cells, end) {
            return false;
        }
        if let Some(name) = &prev_name {
            // Expression-introducing keywords keep member-access context.
            if ["return", "throw", "yield", "await", "case", "else", "do"].contains(&name.as_str())
            {
                return true;
            }
            // Any other identifier directly before the chain (modifiers,
            // type keywords, `typeof`, another name) means type position.
            return false;
        }
        // `(Host.queue)` is an expression; `(Host)expr` and `typeof(Host)`
        // are not member accesses. A cast's closing paren is followed by
        // the start of an operand.
        if prev == Some("(") {
            if start >= 2 && is_ident(cells, start - 2) {
                let before = name_at(cells, start - 2);
                if ["typeof", "sizeof", "nameof"].contains(&before.as_str()) {
                    return false;
                }
            }
            if text_at(cells, end) == Some(")") {
                let after = end + 1;
                if is_ident(cells, after) || text_at(cells, after) == Some("(") {
                    return false;
                }
                if let Some(token) = cells.get(after) {
                    let first = token.text.chars().next().unwrap_or(' ');
                    if first.is_ascii_digit() || token.text.starts_with('"') {
                        return false;
                    }
                }
            }
        }
        true
    }
}

/// Emit the retained suffix segments (`segments[skip..]`), reusing the
/// original identifier and dot cells (a retained generic segment emits only
/// its identifier cell — the own-instance spelling).
fn emit_segment_suffix(
    cells: &[Token],
    segments: &[Segment],
    skip: usize,
    _start: usize,
) -> Vec<Token> {
    let mut out: Vec<Token> = Vec::new();
    // Trivia of dropped prefix cells rides on the first emitted cell
    // (C# `WithTriviaFrom(node)` keeps the node's trivia on the result).
    let first_ident = segments[skip].ident;
    let mut dropped_trivia: Vec<khymics_cst::Trivia> = Vec::new();
    for cell in &cells[segments[0].ident.min(first_ident)..first_ident] {
        dropped_trivia.extend(cell.leading.iter().cloned());
        dropped_trivia.extend(cell.trailing.iter().cloned());
    }
    for (offset, segment) in segments[skip..].iter().enumerate() {
        if offset > 0 {
            // The dot cell directly before this segment's identifier.
            out.push(cells[segment.ident - 1].clone());
        }
        let mut cell = cells[segment.ident].clone();
        if offset == 0 && !dropped_trivia.is_empty() {
            let mut leading = std::mem::take(&mut dropped_trivia);
            leading.extend(cell.leading);
            cell.leading = leading;
        }
        out.push(cell);
    }
    out
}
