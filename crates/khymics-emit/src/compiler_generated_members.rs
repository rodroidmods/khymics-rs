//! Port of `Khymics.Decompiler/Emit/CompilerGeneratedMembers.cs` (121 lines).
//!
//! Roslyn mapping (documented): C# marks member-declaration nodes with the
//! `SyntaxAnnotation("il2cpp.compilerGenerated")` and prunes unreferenced
//! marked members from a declaration tree (`Prune`), keeping a marked member
//! (and its marked ancestors) iff its declared name is referenced by
//! unmarked code, externally-referenced identifiers, or an already-kept
//! marked member — iterated to a fixed point. `khymics_cst::TokenStream`
//! has no annotation/tree-ancestor surface, so the port operates at the
//! member-fragment level (the same level the existing
//! `csharp_type_shell_emitter.rs::prune_marked_members` already uses):
//! callers carry one [`MarkedFragment`] per member declaration (token
//! stream + the declared names the C# switch reads off the node kind +
//! whether the fragment was marked), and [`CompilerGeneratedMembers::prune`]
//! applies the identical fixed-point rule.
//!
//! Deviations:
//! - `Mark<TNode>(node)` (annotation attach) has no token-stream surface;
//!   the equivalent is constructing a fragment with `marked: true` (or
//!   [`MarkedFragment::mark`]). The annotation name is kept as
//!   [`GENERATED_ANNOTATION`] for parity/debugging.
//! - `IsReachable` (every marked ancestor must be kept first) collapses to
//!   the flat sibling level: a fragment is a whole member declaration, so a
//!   marked nested type and its marked members are separate fragments only
//!   if the caller splits them that way (the shell emitter does not). Nested
//!   ancestor gating is therefore the caller's responsibility, as in the
//!   existing shell-emitter port.
//! - `DeclaredNames`/`Collect` read Roslyn node kinds / identifier tokens.
//!   Here `collect_identifiers` reads identifier *tokens* (text starting
//!   alphabetic/`_`/`@`, `@` stripped, keywords-as-identifiers included —
//!   token text cannot distinguish them, and a keyword token never equals a
//!   declared name the prune looks for). `declared_names` is a token-scan
//!   heuristic for the C# switch (type/delegate/method/property/event name,
//!   or every field variable); callers that already know declared names
//!   from metadata should set them explicitly.

use std::collections::HashSet;

use khymics_cst::TokenStream;

/// C# `SyntaxAnnotation("il2cpp.compilerGenerated")` id.
pub const GENERATED_ANNOTATION: &str = "il2cpp.compilerGenerated";

/// One member-declaration fragment (C# `MemberDeclarationSyntax`).
#[derive(Clone, Debug)]
pub struct MarkedFragment {
    pub stream: TokenStream,
    pub marked: bool,
    /// C# `DeclaredNames(member)`: the name(s) this member declares.
    pub declared_names: Vec<String>,
}

impl MarkedFragment {
    pub fn new(stream: TokenStream, marked: bool) -> Self {
        let declared_names = CompilerGeneratedMembers::declared_names(&stream);
        Self {
            stream,
            marked,
            declared_names,
        }
    }

    /// C# `Mark(node)`: attach the compiler-generated annotation.
    pub fn mark(mut self) -> Self {
        self.marked = true;
        self
    }
}

pub struct CompilerGeneratedMembers;

impl CompilerGeneratedMembers {
    /// C# `Mark<TNode>(node) -> node` free-function equivalent.
    pub fn mark(fragment: MarkedFragment) -> MarkedFragment {
        fragment.mark()
    }

    /// C# `Prune<TDeclaration>(root, externallyReferenced)`.
    ///
    /// Fragments are the marked/unmarked members of one declaration, in
    /// order; the surviving fragments are returned in the same order.
    /// `externally_referenced` is the caller-collected identifier set from
    /// outside the declaration (sibling/derived-type code, headers).
    pub fn prune(
        fragments: Vec<MarkedFragment>,
        externally_referenced: Option<&HashSet<String>>,
    ) -> Vec<MarkedFragment> {
        if !fragments.iter().any(|fragment| fragment.marked) {
            return fragments;
        }
        let mut referenced: HashSet<String> = externally_referenced.cloned().unwrap_or_default();
        // C# Collect(root, markedSet, referenced): identifiers anywhere in
        // unmarked code, never descending into marked members.
        for fragment in &fragments {
            if !fragment.marked {
                referenced.extend(Self::collect_identifiers(&fragment.stream));
            }
        }
        let mut kept: HashSet<usize> = HashSet::new();
        loop {
            let mut changed = false;
            for (index, fragment) in fragments.iter().enumerate() {
                if fragment.marked
                    && !kept.contains(&index)
                    && fragment
                        .declared_names
                        .iter()
                        .any(|name| referenced.contains(name))
                {
                    kept.insert(index);
                    // Keeping a member collects its own identifiers (but not
                    // those of still-unkept marked members — fragments are
                    // whole members here, so this is the member's full scan).
                    referenced.extend(Self::collect_identifiers(&fragment.stream));
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let mut index = 0;
        fragments
            .into_iter()
            .filter(|fragment| {
                let keep = !fragment.marked || kept.contains(&index);
                index += 1;
                keep
            })
            .collect()
    }

    /// C# `Collect`: identifier tokens in a fragment (`ValueText`, `@` gone).
    pub fn collect_identifiers(stream: &TokenStream) -> HashSet<String> {
        let mut out = HashSet::new();
        for token in &stream.tokens {
            if is_identifier_token(&token.text) {
                let name = token.text.strip_prefix('@').unwrap_or(&token.text);
                out.insert(name.to_string());
            }
        }
        out
    }

    /// C# `DeclaredNames` switch, token-scan equivalent:
    /// - `class|struct|interface|enum|record|delegate NAME` → NAME
    ///   (delegate declarations land here too; C# has a separate arm with
    ///   the same reading);
    /// - method/property/event: identifier immediately before `(`, `{`
    ///   (accessor/property body) or `=>` at paren depth 0 in the header;
    /// - field declaration (no `(` before the first `=`/`;` at depth 0):
    ///   every identifier at depth 0 that starts a declarator segment
    ///   (after the type, and after each top-level `,`).
    /// Returns empty when nothing is recognised (C# `_ => []`).
    pub fn declared_names(stream: &TokenStream) -> Vec<String> {
        let texts: Vec<&str> = stream.tokens.iter().map(|t| t.text.as_str()).collect();
        // Type / delegate declaration.
        for (i, text) in texts.iter().enumerate() {
            if matches!(
                *text,
                "class" | "struct" | "interface" | "enum" | "record" | "delegate"
            ) {
                // `record` may be followed by class/struct keyword.
                let mut j = i + 1;
                if *text == "record" && matches!(texts.get(j), Some(&"class") | Some(&"struct")) {
                    j += 1;
                }
                if let Some(name) = texts.get(j).copied().filter(|t| is_identifier_token(t)) {
                    return vec![strip_at(name).to_string()];
                }
                return Vec::new();
            }
        }
        // Header scan (up to the first depth-0 `{`).
        let mut paren = 0i32;
        let mut bracket = 0i32;
        let mut angle = 0i32;
        let mut header_end = texts.len();
        let mut saw_paren = false;
        let mut first_paren_at: Option<usize> = None;
        for (i, text) in texts.iter().enumerate() {
            match *text {
                "(" => {
                    if paren == 0 && bracket == 0 {
                        saw_paren = true;
                        let _ = first_paren_at.get_or_insert(i);
                    }
                    paren += 1;
                }
                ")" => paren -= 1,
                "[" => bracket += 1,
                "]" => bracket -= 1,
                "<" => angle += 1,
                ">" if angle > 0 => angle -= 1,
                "{" if paren == 0 && bracket == 0 && angle <= 0 => {
                    header_end = i;
                    break;
                }
                _ => {}
            }
        }
        if let Some(paren_at) = first_paren_at {
            // Method/event name: identifier just before the first `(`,
            // skipping generic `<…>` argument lists.
            let mut j = paren_at;
            if texts.get(j.wrapping_sub(1)) == Some(&">") {
                let mut depth = 0i32;
                while j > 0 {
                    j -= 1;
                    match texts[j] {
                        ">" => depth += 1,
                        "<" => {
                            depth -= 1;
                            if depth == 0 {
                                break;
                            }
                        }
                        _ => {}
                    }
                }
            }
            if j > 0 {
                if let Some(name) = texts.get(j - 1).copied().filter(|t| is_identifier_token(t)) {
                    return vec![strip_at(name).to_string()];
                }
            }
            let _ = saw_paren;
            return Vec::new();
        }
        // Property/event/field: scan the header up to `{` / `=>` / `=...;`.
        // Field declarators: identifiers after the type (skip until we have
        // seen at least one type token) — approximation: collect the last
        // identifier before each top-level `=`, `,` or `;` outside brackets.
        let _ = header_end;
        let mut names = Vec::new();
        let mut last_identifier: Option<usize> = None;
        let mut depth_paren = 0i32;
        let mut depth_bracket = 0i32;
        let mut depth_brace = 0i32;
        for (i, text) in texts.iter().enumerate() {
            match *text {
                "(" => depth_paren += 1,
                ")" => depth_paren -= 1,
                "[" => depth_bracket += 1,
                "]" => depth_bracket -= 1,
                "{" => {
                    if depth_paren == 0 && depth_bracket == 0 && depth_brace == 0 {
                        // Property/event declared name is the identifier
                        // right before the body.
                        if names.is_empty() {
                            if let Some(at) = last_identifier {
                                names.push(strip_at(texts[at]).to_string());
                            }
                        }
                        break;
                    }
                    depth_brace += 1;
                }
                "}" => depth_brace -= 1,
                "=>" if depth_paren == 0 && depth_bracket == 0 && depth_brace == 0 => {
                    if names.is_empty() {
                        if let Some(at) = last_identifier {
                            names.push(strip_at(texts[at]).to_string());
                        }
                    }
                    break;
                }
                "=" | "," | ";" if depth_paren == 0 && depth_bracket == 0 && depth_brace == 0 => {
                    if let Some(at) = last_identifier {
                        // For `,`/`=` the declarator name is the last
                        // identifier seen; for `;` the same (field) — but a
                        // lone `;` after a property header won't reach here.
                        let name = strip_at(texts[at]).to_string();
                        if !names.contains(&name) {
                            names.push(name);
                        }
                        last_identifier = None;
                        if *text == ";" {
                            break;
                        }
                    }
                }
                _ => {
                    if is_identifier_token(text) {
                        last_identifier = Some(i);
                    }
                }
            }
        }
        names
    }
}

fn strip_at(text: &str) -> &str {
    text.strip_prefix('@').unwrap_or(text)
}

fn is_identifier_token(text: &str) -> bool {
    let text = text.strip_prefix('@').unwrap_or(text);
    !text.is_empty()
        && text
            .chars()
            .next()
            .is_some_and(|c| c == '_' || c.is_alphabetic())
        && text.chars().all(|c| c == '_' || c.is_alphanumeric())
}
