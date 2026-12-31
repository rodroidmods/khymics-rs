//! Port of `Khymics.Decompiler/Emit/SemanticNameSimplifier.cs` (150 lines).
//!
//! Roslyn mapping (documented in the file header of the C# original):
//! the C# builds a `CSharpCompilation` over the emitted trees + references,
//! then a `CSharpSyntaxRewriter` strips a redundant leading `global::`
//! from alias-qualified / qualified names **only when**
//! `SemanticModel.GetSpeculativeSymbolInfo` proves the stripped name binds
//! to exactly the same symbol (no shadowing, no ambiguity, no new
//! diagnostics). It never touches `namespace` declaration heads
//! (CS7000 guard) or `using` directives, and skips companion trees
//! (`ExportStubReferences.IsCompanion`, i.e. `FilePath` starting
//! `<companion>/`).
//!
//! Rust has no `SemanticModel` and no compilation on this side of the
//! sidecar boundary (the `.NET` sidecar re-parses the token stream), so
//! the speculative-binding proof is **not mappable** here. The token-stream
//! equivalent ported below keeps the structural half of the C# rules:
//! a `global` `::` token pair at the head of a qualified name is removed,
//! except inside a `namespace` header or a `using` directive (tracked over
//! token text), and companion streams are skipped by the caller-supplied
//! predicate (the token stream carries no `FilePath`). Binding equivalence
//! of the stripped name is deferred to the sidecar's re-parse/compile
//! audit — see the module-level deviation note the lead should wire the
//! call site through (companion check + post-simplify compile check live
//! sidecar-side). This is the one deliberate semantic weakening vs C#;
//! everything else (counts, `onModified` callback, untouched namespace/
//! using heads) is preserved.

use std::collections::HashSet;

use khymics_cst::TokenStream;

pub struct SemanticNameSimplifier;

impl SemanticNameSimplifier {
    /// C# `Simplify(List<SyntaxTree>, IReadOnlyList<MetadataReference>,
    /// Action<SyntaxTree>) -> int`.
    ///
    /// Rust adaptation: `streams` are the per-tree token streams (mutated in
    /// place where simplified); `is_companion` replaces
    /// `ExportStubReferences.IsCompanion(tree)` (index into `streams`);
    /// `on_modified` receives each updated stream, as C# calls it with the
    /// updated tree. The `references` parameter has no Rust equivalent
    /// (references live with the sidecar compilation) and is dropped.
    /// Returns the total number of `global::` prefixes removed (C#
    /// `totalSimplified`).
    pub fn simplify(
        streams: &mut [TokenStream],
        is_companion: &dyn Fn(usize) -> bool,
        mut on_modified: impl FnMut(&TokenStream),
    ) -> usize {
        let mut total = 0usize;
        for (index, stream) in streams.iter_mut().enumerate() {
            if is_companion(index) {
                continue;
            }
            let (rewritten, count) = Self::simplify_stream(stream);
            if count > 0 {
                total += count;
                *stream = rewritten;
                on_modified(stream);
            }
        }
        total
    }

    /// Single-stream equivalent of the `VerifiedAliasSimplifier` pass:
    /// returns the rewritten stream and how many `global::` heads were
    /// stripped. Companion/namespace/using exclusion is structural (see
    /// module docs); the C# speculative-proof step is not reproduced.
    pub fn simplify_stream(stream: &TokenStream) -> (TokenStream, usize) {
        let tokens: Vec<&khymics_cst::Token> = stream.tokens.iter().collect();
        let mut out: Vec<khymics_cst::Token> = Vec::with_capacity(tokens.len());
        let mut count = 0usize;
        // Structural exclusion contexts:
        // - `in_namespace_head`: after a `namespace` keyword until the
        //   header ends (`{` for block namespaces, `;` for file-scoped).
        // - `in_using`: after a statement-initial `using` until its `;`.
        // Statement-initial is approximated as: previous significant token
        // is start-of-stream, `{`, `}` or `;`.
        let mut in_namespace_head = false;
        let mut in_using = false;
        let mut at_statement_start = true;
        let mut i = 0usize;
        while i < tokens.len() {
            let text = tokens[i].text.as_str();
            if in_namespace_head {
                out.push(tokens[i].clone());
                if text == "{" || text == ";" {
                    in_namespace_head = false;
                    at_statement_start = text == ";";
                }
                i += 1;
                continue;
            }
            if in_using {
                out.push(tokens[i].clone());
                if text == ";" {
                    in_using = false;
                    at_statement_start = true;
                }
                i += 1;
                continue;
            }
            if at_statement_start && text == "namespace" {
                in_namespace_head = true;
                out.push(tokens[i].clone());
                at_statement_start = false;
                i += 1;
                continue;
            }
            if at_statement_start && text == "using" {
                in_using = true;
                out.push(tokens[i].clone());
                at_statement_start = false;
                i += 1;
                continue;
            }
            // `global::` head (AliasQualifiedName / outermost QualifiedName
            // whose left spine starts with the global alias). `global` as a
            // plain identifier (not followed by `::`) is left alone.
            if contains_global_alias(&stream.tokens[i..])
                && tokens
                    .get(i + 2)
                    .is_some_and(|t| is_identifier_token(&t.text))
            {
                // Carry any leading trivia of `global` onto the next kept
                // token (C# `WithTriviaFrom` keeps the node's trivia).
                let stripped = strip_global_alias(&stream.tokens[i..]);
                let mut next = stripped[0].clone();
                let trivia: Vec<_> = tokens[i].leading.iter().cloned().collect();
                let mut merged = trivia;
                merged.extend(next.leading.iter().cloned());
                next.leading = merged;
                out.push(next);
                count += 1;
                at_statement_start = false;
                i += 3;
                continue;
            }
            at_statement_start = matches!(text, "{" | "}" | ";");
            out.push(tokens[i].clone());
            i += 1;
        }
        (TokenStream { tokens: out }, count)
    }

    /// Convenience: simplify every stream (no companions).
    pub fn simplify_all(
        streams: &mut [TokenStream],
        on_modified: impl FnMut(&TokenStream),
    ) -> usize {
        Self::simplify(streams, &|_| false, on_modified)
    }
}

/// C# `ContainsGlobalAlias(NameSyntax)`: does this name chain start with
/// `global::`? Token equivalent over a token slice: first two tokens are
/// `global`, `::`.
pub fn contains_global_alias(tokens: &[khymics_cst::Token]) -> bool {
    tokens.first().is_some_and(|t| t.text == "global")
        && tokens.get(1).is_some_and(|t| t.text == "::")
}

/// C# `StripGlobalAlias(NameSyntax)`: drop the leading `global::` pair.
pub fn strip_global_alias(tokens: &[khymics_cst::Token]) -> Vec<khymics_cst::Token> {
    if contains_global_alias(tokens) {
        tokens[2..].to_vec()
    } else {
        tokens.to_vec()
    }
}

/// Set of stream indexes the caller should treat as companions (parity
/// helper for lead wiring: C# `tree.FilePath.StartsWith("<companion>/")`).
pub fn companion_indexes(paths: &[&str]) -> HashSet<usize> {
    paths
        .iter()
        .enumerate()
        .filter(|(_, path)| path.starts_with("<companion>/"))
        .map(|(index, _)| index)
        .collect()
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
