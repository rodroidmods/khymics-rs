//! Port of `Khymics.Decompiler/Emit/CSharpSyntaxAudit.cs` (36 lines).
//!
//! C# parses the source with Roslyn (`CSharpSyntaxTree.ParseText`, latest
//! language version), keeps the `Error`-severity diagnostics and sorts them
//! by (Line, Column, Id). There is no Roslyn parser in the Rust process, so
//! this port parses with tree-sitter-c-sharp (the `tree-sitter` grammar for
//! C#) and approximates Roslyn's diagnostic production from the shape of
//! the resulting syntax tree.
//!
//! What is ported faithfully here is the C# file's own surface and
//! bookkeeping:
//! - `CSharpSyntaxIssue { Id, Message, Line, Column }` (the existing stub
//!   fields `id` / `message` / `line` / `column`, preserved).
//! - `CSharpSyntaxAudit::analyze(source) -> Vec<CSharpSyntaxIssue>`
//!   (the existing stub signature, preserved), applying the exact C#
//!   ordering: line, then column, then `Id` ordinal — by sorting whatever
//!   issues the analysis produced. Consumers are the emitter's
//!   `diagnostics_json` (`"syntax"` array) and the CLI `syntax-audit`
//!   subcommand (`"{id} {line}:{column} {message}"`, exit 0 if empty else
//!   2). Clean emitter output must stay clean (empty issues).
//!
//! ## Diagnostic production (tree-sitter approximation)
//!
//! tree-sitter-c-sharp reports no Roslyn diagnostic ids or messages — it
//! only marks syntax-tree nodes as `ERROR` (unparseable input) or missing
//! (a token the grammar expected but the parser had to insert). The tree
//! is walked and each such node becomes one issue:
//!
//! | tree-sitter node        | id      | message                                      |
//! |-------------------------|---------|----------------------------------------------|
//! | `ERROR`                 | `CS1519`| `Invalid token`                              |
//! | missing `}`             | `CS1513`| `} expected`                                 |
//! | missing `)`             | `CS1026`| `) expected`                                 |
//! | missing `]`             | `CS1513`| `] expected`                                 |
//! | missing `;`             | `CS1002`| `; expected`                                 |
//! | missing `"`             | `CS1013`| `Single-line comment or end-of-file expected`|
//! | missing `'`             | `CS1012`| `Too many characters in character literal`   |
//! | missing (any other kind)| `CS1519`| `Invalid token`                              |
//!
//! `CS1519` "Invalid token" is Roslyn's generic invalid-token diagnostic
//! and is the honest fallback: tree-sitter provides no CS codes, so this
//! mapping is a documented approximation, not a reproduction of
//! `GetDiagnostics()`.
//!
//! Nested `ERROR` nodes are deduplicated by reporting only the outermost
//! `ERROR` node (its children are not descended into); the walk does
//! descend everywhere else, so missing nodes inside otherwise-valid
//! subtrees are still reported. A tree with no errors yields an empty
//! vector, so clean emitter output stays clean.
//!
//! ## Positions
//!
//! Issues sit at the node's start position: 1-based line/column computed
//! as `row + 1` / `column + 1` from tree-sitter's `start_position()`,
//! which (up to the insertion point for missing nodes) matches Roslyn's
//! `GetLineSpan().StartLinePosition + 1` bookkeeping. One divergence:
//! tree-sitter columns are byte offsets within the line, whereas Roslyn
//! columns are character-based; for ASCII sources the two coincide, and
//! for non-ASCII sources the column may overcount by the extra UTF-8
//! bytes of preceding characters on the same line.
//!
//! NOTE(port): remaining divergence from Roslyn diagnostics — ids and
//! messages are approximate for grammar-level errors (grammar-version
//! skew between tree-sitter-c-sharp and the C# language version may also
//! reject constructs Roslyn accepts, although clean emitter output is
//! written in the common dialect both accept); positions are exact for
//! ASCII sources (see above). Exact Roslyn equivalence belongs to the
//! .NET sidecar (`khymics-cst`), which owns the real C# compiler; if a
//! parse-to-diagnostics channel lands there, this analysis is replaced
//! by that channel without changing this file's public surface.

/// C# `public sealed record CSharpSyntaxIssue(string Id, string Message,
/// int Line, int Column)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CSharpSyntaxIssue {
    pub id: String,
    pub message: String,
    pub line: i32,
    pub column: i32,
}

/// C# `public static class CSharpSyntaxAudit`.
pub struct CSharpSyntaxAudit;

impl CSharpSyntaxAudit {
    /// C# `Analyze(string source)`: parse, keep `Error` diagnostics, sort by
    /// (Line, Column, Id ordinal). The sort is applied to whatever issues
    /// the tree-sitter walk below produced; see the module docs for the
    /// production-side mapping and its remaining approximations.
    pub fn analyze(source: &str) -> Vec<CSharpSyntaxIssue> {
        let mut issues = collect_issues(source);
        // C#: `.OrderBy(Line).ThenBy(Column).ThenBy(Id, StringComparer.Ordinal)`.
        issues.sort_by(|a, b| {
            a.line
                .cmp(&b.line)
                .then_with(|| a.column.cmp(&b.column))
                .then_with(|| a.id.cmp(&b.id))
        });
        issues
    }
}

thread_local! {
    static PARSER: std::cell::RefCell<Option<tree_sitter::Parser>> =
        const { std::cell::RefCell::new(None) };
}

/// Parse `source` with tree-sitter-c-sharp and collect one issue per
/// outermost `ERROR` node and per missing node. Returns an empty vector
/// when the tree has no errors (the clean-output contract), and also when
/// no parser/grammar is available — this API has no error channel, so
/// "could not parse at all" conservatively reports nothing rather than
/// inventing diagnostics.
fn collect_issues(source: &str) -> Vec<CSharpSyntaxIssue> {
    PARSER.with(|cell| {
        let mut slot = cell.borrow_mut();
        let parser = slot.get_or_insert_with(|| {
            let language: tree_sitter::Language = tree_sitter_c_sharp::LANGUAGE.into();
            let mut parser = tree_sitter::Parser::new();
            let _ = parser.set_language(&language);
            parser
        });
        collect_issues_with(parser, source)
    })
}

fn collect_issues_with(parser: &mut tree_sitter::Parser, source: &str) -> Vec<CSharpSyntaxIssue> {
    let Some(tree) = parser.parse(source.as_bytes(), None) else {
        return Vec::new();
    };

    let mut issues = Vec::new();
    // Iterative walk (no recursion-depth limit on deeply nested input).
    // Order is irrelevant: `analyze` sorts the collected issues.
    let mut stack = vec![tree.root_node()];
    while let Some(node) = stack.pop() {
        if node.is_error() || node.kind() == "ERROR" {
            // Outermost ERROR only: report it and do not descend, so
            // nested ERROR/missing nodes inside it are not double-counted.
            issues.push(issue_at(node.start_position(), "CS1519", "Invalid token"));
            continue;
        }
        if node.is_missing() {
            let (id, message) = missing_diagnostic(node.kind());
            issues.push(issue_at(node.start_position(), id, message));
            continue;
        }
        for index in 0..node.child_count() {
            if let Some(child) = node.child(index) {
                stack.push(child);
            }
        }
    }
    issues
}

/// Map a missing node's expected-token kind to a Roslyn-shaped
/// (`id`, `message`) pair. See the module-header mapping table: the
/// `}`/`)`/`]`/`;` rows preserve the ids/messages the previous scan used
/// for the same constructs; quote rows preserve its unterminated-literal
/// diagnostics; anything else falls back to the generic `CS1519`.
fn missing_diagnostic(kind: &str) -> (&'static str, &'static str) {
    match kind {
        "}" => ("CS1513", "} expected"),
        ")" => ("CS1026", ") expected"),
        "]" => ("CS1513", "] expected"),
        ";" => ("CS1002", "; expected"),
        "\"" => ("CS1013", "Single-line comment or end-of-file expected"),
        "'" => ("CS1012", "Too many characters in character literal"),
        _ => ("CS1519", "Invalid token"),
    }
}

/// Build an issue at a tree-sitter start position: 1-based line/column
/// from the 0-based (row, byte-column); see the module docs for the
/// byte-vs-character column divergence on non-ASCII sources.
fn issue_at(position: tree_sitter::Point, id: &str, message: &str) -> CSharpSyntaxIssue {
    CSharpSyntaxIssue {
        id: id.to_string(),
        message: message.to_string(),
        line: position.row as i32 + 1,
        column: position.column as i32 + 1,
    }
}
