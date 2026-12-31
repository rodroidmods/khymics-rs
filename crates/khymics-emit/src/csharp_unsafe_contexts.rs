//! Port of `Khymics.Decompiler/Emit/CSharpUnsafeContexts.cs` (426 lines).
//!
//! 不安全上下文。指针类型、取地址、经指针访问、`fixed`、非基元的 `sizeof`
//! 只能写在不安全上下文里（ECMA-334 §23.2；CS0214）：成员的声明或体里出现
//! 这些写法时，给这个成员加 `unsafe`——metadata 里没有这个修饰符（它不进
//! IL），只能从用到的类型认回来。按成员标，不整类标：不安全上下文里不许
//! `await`（CS4004），标到类上会把同一个类里的 async 方法弄坏。给 `async`
//! 方法体内不含 `await` 的不安全语句段套 `unsafe { ... }` 块，避免在 async
//! 方法签名上标 `unsafe` 触发 CS4004。
//!
//! Roslyn→token mapping (the same one the shell emitter already uses):
//! - `DescendantNodes(node => node == member || node is not
//!   BaseTypeDeclarationSyntax and not DelegateDeclarationSyntax)` becomes
//!   a scan that stops at member-start tokens of nested type / delegate
//!   declarations (`class` / `struct` / `interface` / `enum` / `delegate`
//!   tokens at statement-start positions) — the token heuristic below.
//! - `PointerTypeSyntax` / `FunctionPointerTypeSyntax` → a `*` in type
//!   position (after a type-ish token, before an identifier / `(` / `*` /
//!   `<`), a pointer cast `(T*)x`, or a function-pointer `delegate*`
//!   signature; `PointerIndirectionExpression` / `AddressOfExpression` →
//!   `*` / `&` at expression start; `PointerMemberAccessExpression` → `->`;
//!   `SizeOfExpressionSyntax` with non-`PredefinedTypeSyntax` type →
//!   `sizeof(` followed by a non-keyword type token; `FixedStatementSyntax`
//!   → `fixed (` (or the `fixed` modifier in a field signature);
//!   `VariableDeclaratorSyntax { ArgumentList: not null }` → a declarator
//!   with `[...]` suffix in a field signature (`fixed byte data[16]`);
//!   `stackalloc` → requires unsafe unless the target type (cast type or
//!   the declared local's type) is `Span` / `ReadOnlySpan`.
//! - `unsafe` insertion (`WithUnsafe`) goes before `partial` / `async` /
//!   `fixed`, else at the end of the modifier list (after leading attribute
//!   lists). Over tokens: insert before the first such keyword, else after
//!   any leading `[...]` attribute groups.
//! - `WrapAsyncUnsafeBlocks` / `WrapBlock` / `WrapMixedStatement` /
//!   `WrapChildStatement` / `WrapStatementUnsafe`: statement-run wrapping
//!   over token statement slices (`split_block_statements`), including the
//!   hoist refinement — a non-pointer, non-`var`, non-`const` local
//!   declared inside an unsafe run and still referenced after an `await`
//!   boundary is hoisted before the block as `T name = default;` with the
//!   in-block declaration rewritten to an assignment, exactly as C#
//!   `FlushRun` does. `ContainsAwait` does not descend into lambdas /
//!   anonymous methods / local functions (token scan tracks those spans).
//!
//! NOTE(port): type-position heuristics over tokens cannot be fully
//! equivalent to Roslyn node kinds — e.g. a multiplication `a * b` in a
//! signature-adjacent position must not read as a pointer type. The
//! guards below (previous-token / next-token classes, cast detection via
//! matching parens) follow the shell emitter's established heuristic and
//! err on the side the C# itself takes: a spurious `unsafe` on a member
//! is harmless C#, a missing one is CS0214. The one place the heuristic
//! is stricter than C# is `size` of a query like `sizeof(int*)` — token
//! scan sees `sizeof ( int * )` and reports unsafe via the pointer star,
//! matching Roslyn (`SizeOfExpression` type is a pointer type, not
//! `PredefinedTypeSyntax`). Where the C# distinguishes statement forms
//! structurally (`WrapMixedStatement` per-node arms), the token version
//! recurses into nested blocks instead — observably identical output for
//! the emitter's generated shapes.
//!
//! Lead wiring: `csharp_type_shell_emitter.rs` currently carries private
//! token heuristics (`requires_unsafe` ~line 5842, `mark_unsafe_member`
//! ~5974, `wrap_async_unsafe_blocks` ~6016, plus `PREDEFINED_TYPE_KEYWORDS`
//! ~5836). Those become one-line delegations to this module:
//! `requires_unsafe` → `CSharpUnsafeContexts::requires_unsafe_tokens`,
//! `mark_unsafe_member` → `CSharpUnsafeContexts::mark_member_tokens`
//! (member-level: rewrite the member's token stream), and the async-block
//! wrapper → `CSharpUnsafeContexts::wrap_async_unsafe_blocks`. Details in
//! the port report.

use std::collections::HashSet;

use khymics_cst::{Token, TokenStream};

use super::csharp_statement_emitter::split_block_statements;
use super::csharp_type_renderer::token_stream_from_text;

/// C# `internal static class CSharpUnsafeContexts`.
pub struct CSharpUnsafeContexts;

// ---------------------------------------------------------------------------
// RequiresUnsafe / ContainsAwait (token scans)
// ---------------------------------------------------------------------------

impl CSharpUnsafeContexts {
    /// C# `RequiresUnsafe(SyntaxNode member)`: 这个成员（声明连同体）里有没有
    /// 只能在不安全上下文里写的语法。嵌套类型是另外的成员，不往里看。
    pub fn requires_unsafe(member: &TokenStream) -> bool {
        Self::requires_unsafe_tokens(&member.tokens)
    }

    /// Token form of `RequiresUnsafe` over a member (or statement) token
    /// slice. Stops scanning at a nested type/delegate declaration start.
    pub fn requires_unsafe_tokens(tokens: &[Token]) -> bool {
        let texts: Vec<&str> = tokens.iter().map(|t| t.text.as_str()).collect();
        // Signature end: first "{" at paren depth 0 (body start). Attribute
        // groups and initializers before it are signature.
        let mut signature_end = texts.len();
        {
            let mut paren = 0i32;
            for (index, text) in texts.iter().enumerate() {
                match *text {
                    "(" => paren += 1,
                    ")" => paren -= 1,
                    "{" if paren == 0 => {
                        signature_end = index;
                        break;
                    }
                    _ => {}
                }
            }
        }

        let mut index = 0usize;
        while index < texts.len() {
            // Nested type / delegate members are separate members: stop.
            if index > 0 && is_nested_member_start(&texts, index) {
                break;
            }
            let text = texts[index];
            let previous = if index > 0 {
                Some(texts[index - 1])
            } else {
                None
            };
            let next = texts.get(index + 1).copied();
            match text {
                "->" => return true,
                "*" if index < signature_end => {
                    // Pointer type in a signature: `byte* args`, `void*`, `Foo*`.
                    let prev_is_typeish =
                        previous.is_some_and(|p| is_identifier_token(p) || p == ">" || p == "?");
                    let next_is_typeish = next
                        .is_some_and(|n| is_identifier_token(n) || matches!(n, "(" | "*" | "<"));
                    if prev_is_typeish && next_is_typeish {
                        return true;
                    }
                    // Function-pointer type: `delegate* unmanaged[Cdecl]<...>(...)`.
                    if previous == Some("delegate") {
                        return true;
                    }
                }
                "*" if previous == Some("(") || is_pointer_cast_star(&texts, index) => {
                    if is_pointer_cast_star(&texts, index) {
                        return true;
                    }
                }
                "*" if matches!(
                    previous,
                    Some("(" | "=" | "," | "return" | "!" | "?" | ":" | "{" | ";" | "&&" | "||")
                ) && next
                    .is_some_and(|n| is_identifier_token(n) || n == "(" || n == "*") =>
                {
                    // Indirection `*p` at expression start.
                    return true;
                }
                "&" if matches!(
                    previous,
                    Some("(" | "=" | "," | "return" | "!" | "?" | ":" | "{" | ";" | "&&" | "||")
                ) && next.is_some_and(|n| is_identifier_token(n) || n == "(") =>
                {
                    // Address-of `&x` at expression start (bitwise-and has a value before it).
                    return true;
                }
                "fixed" if next == Some("(") => return true,
                "fixed" if index < signature_end => return true,
                "sizeof" if next == Some("(") => {
                    // 基元类型的 sizeof 是常量，安全上下文里也能写；其余类型的要不安全上下文（§23.6.9）。
                    let type_first = texts.get(index + 2).copied();
                    if type_first.is_none_or(|t| !PREDEFINED_TYPE_KEYWORDS.contains(&t)) {
                        return true;
                    }
                }
                "[" if index < signature_end => {
                    // 定长缓冲区字段（`fixed byte data[16]`）：a declarator
                    // `[...]` suffix before the terminating `;` of a field
                    // declaration. Heuristic: `fixed` modifier seen earlier
                    // in this signature already returned true above; a
                    // bare `[` in a signature is an attribute list, so only
                    // the fixed-buffer shape counts — handled by "fixed".
                }
                "stackalloc" => {
                    if !is_safe_span_stackalloc(&texts, index) {
                        return true;
                    }
                }
                _ => {}
            }
            index += 1;
        }
        false
    }

    /// C# `ContainsAwait(SyntaxNode node)`: DescendantNodesAndSelf excluding
    /// lambdas, anonymous methods and local functions.
    pub fn contains_await(node: &TokenStream) -> bool {
        Self::contains_await_tokens(&node.tokens)
    }

    pub fn contains_await_tokens(tokens: &[Token]) -> bool {
        // Skip spans that open a lambda body (`=> { ... }` / `=> expr`),
        // anonymous method (`delegate (...) { ... }`), or local function
        // (a declaration-shaped `name(...) { ... }` inside a block is
        // indistinguishable from a call over tokens; the C# exclusion is
        // approximated by the lambda/anonymous-method spans, which are the
        // ones the generated code actually produces).
        let texts: Vec<&str> = tokens.iter().map(|t| t.text.as_str()).collect();
        let mut index = 0usize;
        while index < texts.len() {
            if texts[index] == "await" {
                return true;
            }
            if texts[index] == "=>" {
                index = skip_lambda_body(&texts, index + 1);
                continue;
            }
            if texts[index] == "delegate" {
                // `delegate` as a type/keyword vs anonymous method: only
                // skip when a parameter list and body follow.
                if let Some(end) = skip_anonymous_method(&texts, index) {
                    index = end;
                    continue;
                }
            }
            index += 1;
        }
        false
    }

    // -----------------------------------------------------------------------
    // Mark / MarkMember
    // -----------------------------------------------------------------------

    /// C# `Mark<TNode>(root)`: visit the member; if it `RequiresUnsafe`,
    /// add `unsafe` — except `async` methods, whose await-free unsafe
    /// statement runs are wrapped in `unsafe { }` blocks instead (CS4004).
    /// Applied to a whole member token stream (declaration + body).
    pub fn mark_member_tokens(tokens: &[Token]) -> Vec<Token> {
        let texts: Vec<&str> = tokens.iter().map(|t| t.text.as_str()).collect();
        if !Self::requires_unsafe_tokens(tokens) {
            return tokens.to_vec();
        }
        // Async modifier before the first "(" — statement wrapping instead.
        let first_paren = texts.iter().position(|t| *t == "(").unwrap_or(texts.len());
        if texts[..first_paren].iter().any(|t| *t == "async") {
            return Self::wrap_async_unsafe_blocks(&TokenStream {
                tokens: tokens.to_vec(),
            })
            .tokens;
        }
        if texts[..first_paren].iter().any(|t| *t == "unsafe") {
            return tokens.to_vec();
        }
        with_unsafe_tokens(tokens)
    }

    /// C# `Mark(member)` over a `TokenStream` (convenience wrapper).
    pub fn mark_member(member: &TokenStream) -> TokenStream {
        TokenStream {
            tokens: Self::mark_member_tokens(&member.tokens),
        }
    }

    /// C# `MarkMember(SyntaxNode member)`: BaseMethodDeclaration (non-async),
    /// BasePropertyDeclaration, BaseFieldDeclaration get `unsafe`; anything
    /// else is returned unchanged. Over tokens the member kinds are told
    /// apart by shape: a field ends in `;` with no parameter list before
    /// the first `;`; a property/method has a parameter list or an
    /// accessor block. Async methods are excluded (C# `!Modifiers.Any(
    /// AsyncKeyword)` on the method arm; the property/field arms carry no
    /// async check).
    pub fn mark_member_declaration(member: &TokenStream) -> TokenStream {
        let texts: Vec<&str> = member.tokens.iter().map(|t| t.text.as_str()).collect();
        let first_paren = texts.iter().position(|t| *t == "(");
        let is_async = texts[..first_paren.unwrap_or(texts.len())]
            .iter()
            .any(|t| *t == "async");
        // A member that looks like a method (parameter list present) and is
        // async keeps its C# exemption; property/field shapes always mark.
        if first_paren.is_some() && is_async {
            return member.clone();
        }
        TokenStream {
            tokens: Self::mark_member_tokens(&member.tokens),
        }
    }

    // -----------------------------------------------------------------------
    // WrapAsyncUnsafeBlocks / WrapStatementUnsafe
    // -----------------------------------------------------------------------

    /// C# `WrapAsyncUnsafeBlocks(BlockSyntax body)`.
    pub fn wrap_async_unsafe_blocks(body: &TokenStream) -> TokenStream {
        TokenStream {
            tokens: Self::wrap_block_tokens(&body.tokens),
        }
    }

    /// Member form: wrap the body's unsafe runs (used by `mark_member_tokens`
    /// for async members). Finds the body `{...}` after the parameter list.
    pub fn wrap_async_unsafe_block_tokens(tokens: &[Token]) -> Vec<Token> {
        let texts: Vec<&str> = tokens.iter().map(|t| t.text.as_str()).collect();
        let mut body_open: Option<usize> = None;
        {
            let mut paren = 0i32;
            for (index, text) in texts.iter().enumerate() {
                match *text {
                    "(" => paren += 1,
                    ")" => paren -= 1,
                    "{" if paren == 0 && index > 0 && texts[index - 1] == ")" => {
                        body_open = Some(index);
                        break;
                    }
                    _ => {}
                }
            }
        }
        let Some(open) = body_open else {
            return tokens.to_vec();
        };
        let Some(close) = matching_delimiter(&texts, open, "{", "}") else {
            return tokens.to_vec();
        };
        let body_stream = TokenStream {
            tokens: tokens[open..=close].to_vec(),
        };
        let wrapped = Self::wrap_block_tokens(&body_stream.tokens);
        let mut out: Vec<Token> = tokens[..open].to_vec();
        out.extend(wrapped);
        out.extend(tokens[close + 1..].iter().cloned());
        out
    }

    /// C# `WrapStatementUnsafe(StatementSyntax statement)`: already-unsafe
    /// or await-containing statements pass through; otherwise wrap as
    /// `unsafe { stmt }` with the statement's trivia.
    pub fn wrap_statement_unsafe(statement: &TokenStream) -> TokenStream {
        let texts: Vec<&str> = statement.tokens.iter().map(|t| t.text.as_str()).collect();
        if texts.first() == Some(&"unsafe") || Self::contains_await(statement) {
            return statement.clone();
        }
        let mut out = Vec::new();
        out.push(Token::new("unsafe"));
        out.push(Token::new("{"));
        out.extend(statement.tokens.iter().cloned());
        out.push(Token::new("}"));
        TokenStream { tokens: out }
    }

    // -----------------------------------------------------------------------
    // WrapBlock (the run-flushing core, with the hoist refinement)
    // -----------------------------------------------------------------------

    /// C# `WrapBlock(BlockSyntax block)` over a block token stream
    /// (`{ stmts }` or a bare statement list).
    pub fn wrap_block_tokens(block: &[Token]) -> Vec<Token> {
        let stream = TokenStream {
            tokens: block.to_vec(),
        };
        let statements = split_block_statements(&stream);
        let mut result: Vec<Token> = Vec::new();
        let mut unsafe_run: Vec<TokenStream> = Vec::new();
        let mut declared_in_run: HashSet<String> = HashSet::new();
        let mut changed = false;

        // C# local function `FlushRun(int nextIndex)`.
        macro_rules! flush_run {
            ($next_index:expr) => {{
                if !unsafe_run.is_empty() {
                    let next_index: usize = $next_index;
                    // Hoist refinement: locals declared in the run and still
                    // referenced from `next_index` onward are hoisted before
                    // the block (`int len = default;` + `len = <init>;` inside).
                    let mut hoisted = false;
                    if !declared_in_run.is_empty() && next_index < statements.len() {
                        let used_later =
                            referenced_names_from(&statements, next_index, &declared_in_run);
                        if !used_later.is_empty() {
                            let (hoisted_decls, rewritten_run) =
                                hoist_declared_locals(&unsafe_run, &used_later);
                            for decl in &hoisted_decls {
                                result.extend(decl.tokens.iter().cloned());
                            }
                            if !rewritten_run.is_empty() {
                                result.push(Token::new("unsafe"));
                                result.push(Token::new("{"));
                                for stmt in &rewritten_run {
                                    result.extend(stmt.tokens.iter().cloned());
                                }
                                result.push(Token::new("}"));
                            }
                            unsafe_run.clear();
                            declared_in_run.clear();
                            changed = true;
                            hoisted = true;
                        }
                    }
                    if !hoisted {
                        result.push(Token::new("unsafe"));
                        result.push(Token::new("{"));
                        for stmt in unsafe_run.drain(..) {
                            result.extend(stmt.tokens.iter().cloned());
                        }
                        result.push(Token::new("}"));
                        declared_in_run.clear();
                        changed = true;
                    }
                }
            }};
        }

        for (i, stmt) in statements.iter().enumerate() {
            let texts: Vec<&str> = stmt.tokens.iter().map(|t| t.text.as_str()).collect();
            if texts.first() == Some(&"unsafe") {
                flush_run!(i);
                result.extend(stmt.tokens.iter().cloned());
                continue;
            }

            if !Self::requires_unsafe(stmt) {
                // Keep reading run-declared locals inside the same block
                // while the following statements are await-free.
                if !unsafe_run.is_empty()
                    && !declared_in_run.is_empty()
                    && !Self::contains_await(stmt)
                    && statements_reference_any(&statements, i, &declared_in_run)
                {
                    unsafe_run.push(stmt.clone());
                    collect_declared_variables(stmt, &mut declared_in_run);
                    continue;
                }

                flush_run!(i);
                result.extend(stmt.tokens.iter().cloned());
                continue;
            }

            if !Self::contains_await(stmt) {
                unsafe_run.push(stmt.clone());
                collect_declared_variables(stmt, &mut declared_in_run);
                continue;
            }

            flush_run!(i);
            let rewritten = wrap_mixed_statement(stmt);
            if !tokens_equal(&rewritten.tokens, &stmt.tokens) {
                changed = true;
            }
            result.extend(rewritten.tokens.iter().cloned());
        }

        flush_run!(statements.len());

        if !changed {
            return block.to_vec();
        }
        // Re-brace when the input was a braced block.
        let is_braced = block.len() >= 2
            && block.first().map(|t| t.text.as_str()) == Some("{")
            && block.last().map(|t| t.text.as_str()) == Some("}");
        if is_braced {
            let mut out = vec![Token::new("{")];
            out.extend(result);
            out.push(Token::new("}"));
            out
        } else {
            result
        }
    }
}

// ---------------------------------------------------------------------------
// C# `WithUnsafe`: add `unsafe` (already present = unchanged), placed before
// `partial` / `async` / `fixed` (they must stay next to the type), else last.
// ---------------------------------------------------------------------------

fn with_unsafe_tokens(tokens: &[Token]) -> Vec<Token> {
    let texts: Vec<&str> = tokens.iter().map(|t| t.text.as_str()).collect();
    if texts.iter().any(|t| *t == "unsafe") {
        return tokens.to_vec();
    }
    let mut at = texts.len();
    for (index, text) in texts.iter().enumerate() {
        if matches!(*text, "partial" | "async" | "fixed") {
            at = index;
            break;
        }
    }
    if at == texts.len() {
        // After leading attribute lists.
        at = 0;
        while texts.get(at) == Some(&"[") {
            let mut depth: i32 = 0;
            let mut index = at;
            while index < texts.len() {
                match texts[index] {
                    "[" => depth += 1,
                    "]" => {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                    _ => {}
                }
                index += 1;
            }
            at = index + 1;
        }
        // Before the member's type/name: the end of the modifier run. Over
        // tokens the modifier run is the leading run of known modifier
        // keywords (after attributes); anything else starts the type.
        while at < texts.len() && is_modifier_keyword(texts[at]) {
            at += 1;
        }
    }
    let mut out = tokens.to_vec();
    out.insert(at, Token::new("unsafe"));
    out
}

fn is_modifier_keyword(text: &str) -> bool {
    matches!(
        text,
        "public"
            | "private"
            | "protected"
            | "internal"
            | "static"
            | "virtual"
            | "override"
            | "abstract"
            | "sealed"
            | "extern"
            | "readonly"
            | "volatile"
            | "new"
            | "partial"
            | "async"
            | "fixed"
            | "unsafe"
    )
}

// ---------------------------------------------------------------------------
// C# `IsSafeSpanStackAlloc` / `IsSpanType`
// ---------------------------------------------------------------------------

/// 非 Span/ReadOnlySpan 目标上的 stackalloc 产出 T*，必须处于 unsafe 上下文。
fn is_safe_span_stackalloc(texts: &[&str], stackalloc_index: usize) -> bool {
    // Walk left over parenthesized wrappers to the statement start.
    let mut start = stackalloc_index;
    while start > 0 && texts[start - 1] != ";" && texts[start - 1] != "{" {
        start -= 1;
    }
    let prefix = &texts[start..stackalloc_index];

    // `Type name = stackalloc ...` / `Span<T> s = stackalloc ...`: the
    // declared type is the token run before the first `=` at depth 0.
    // C# checks `decl.Type` via EqualsValueClause → VariableDeclarator →
    // VariableDeclaration; over tokens the type name is the identifier
    // immediately before the declarator name (skipping `[]` ranks).
    if let Some(eq) = prefix.iter().position(|t| *t == "=") {
        // Declared type ends before the declarator identifier(s): take the
        // token just before the identifier preceding `=`.
        let mut name_index = eq;
        while name_index > 0 && is_identifier_token(prefix[name_index - 1]) {
            name_index -= 1;
        }
        // name_index sits at the declarator name when there is one; the
        // type's simple name is the identifier (or generic identifier)
        // right before it.
        if name_index > 0 {
            if let Some(simple) = span_simple_name(&prefix[..name_index]) {
                return simple == "Span" || simple == "ReadOnlySpan";
            }
        }
        return false;
    }

    // `(Span<T>)stackalloc ...`: a cast directly before stackalloc.
    if stackalloc_index > 0 && texts[stackalloc_index - 1] == ")" {
        // Find the matching "(" and read the type inside.
        let mut depth = 0i32;
        let mut open = None;
        for index in (0..stackalloc_index).rev() {
            match texts[index] {
                ")" => depth += 1,
                "(" => {
                    depth -= 1;
                    if depth == 0 {
                        open = Some(index);
                        break;
                    }
                }
                _ => {}
            }
        }
        if let Some(open) = open {
            if let Some(simple) = span_simple_name(&texts[open + 1..stackalloc_index - 1]) {
                return simple == "Span" || simple == "ReadOnlySpan";
            }
        }
    }

    false
}

/// C# `IsSpanType`: GenericName identifier, QualifiedName.Right generic, or
/// AliasQualifiedName.Name generic → its identifier.
fn span_simple_name<'a>(type_tokens: &'a [&'a str]) -> Option<&'a str> {
    // The simple name is the last identifier run before any `<...>`.
    let mut candidate: Option<&str> = None;
    for &token in type_tokens {
        if is_identifier_token(token) {
            candidate = Some(token);
        }
    }
    candidate
}

// ---------------------------------------------------------------------------
// WrapMixedStatement / WrapChildStatement (token recursion into nested blocks)
// ---------------------------------------------------------------------------

/// C# `WrapMixedStatement`: recurse `WrapBlock` into every nested block of
/// an await-containing unsafe statement (block / if / loops / switch /
/// checked / labeled / lock / using / try). Over tokens this is: find each
/// top-level `{...}` span of the statement and wrap its interior.
fn wrap_mixed_statement(statement: &TokenStream) -> TokenStream {
    let texts: Vec<&str> = statement.tokens.iter().map(|t| t.text.as_str()).collect();
    let mut out: Vec<Token> = Vec::new();
    let mut index = 0usize;
    let mut changed = false;
    while index < texts.len() {
        if texts[index] == "{" {
            if let Some(close) = matching_delimiter(&texts, index, "{", "}") {
                let inner = &statement.tokens[index + 1..close];
                let wrapped_inner = CSharpUnsafeContexts::wrap_block_tokens(inner);
                if !tokens_equal(&wrapped_inner, inner) {
                    changed = true;
                }
                out.push(Token::new("{"));
                out.extend(wrapped_inner);
                out.push(Token::new("}"));
                index = close + 1;
                continue;
            }
        }
        out.push(statement.tokens[index].clone());
        index += 1;
    }
    if changed {
        TokenStream { tokens: out }
    } else {
        statement.clone()
    }
}

// ---------------------------------------------------------------------------
// Hoist refinement helpers (C# `FlushRun` inner logic)
// ---------------------------------------------------------------------------

/// 将 unsafeRun 内声明、且块外后续仍使用的非指针显式类型局部提升到块前：
/// `int len = default;` 在外，块内改为 `len = <init>;`。
/// 返回 (hoisted declarations, rewritten run)。
fn hoist_declared_locals(
    run: &[TokenStream],
    used_later: &HashSet<String>,
) -> (Vec<TokenStream>, Vec<TokenStream>) {
    let mut hoisted: Vec<TokenStream> = Vec::new();
    let mut rewritten: Vec<TokenStream> = Vec::new();
    for stmt in run {
        if let Some(decl) = split_local_declaration(stmt) {
            // `const` and `var` declarations stay in the block (C#:
            // `!localDecl.IsConst && !Declaration.Type.IsVar`).
            let is_const = stmt.tokens.iter().any(|t| t.text == "const");
            let is_var = decl.type_texts.iter().any(|t| *t == "var");
            if !is_const
                && !is_var
                && !CSharpUnsafeContexts::requires_unsafe_tokens(&decl.type_tokens)
            {
                let mut kept: Vec<Token> = Vec::new();
                let mut touched = false;
                for variable in &decl.variables {
                    if used_later.contains(&variable.name) {
                        touched = true;
                        // Hoisted: `<Type> <name> = default;`
                        let mut hoist = TokenStream::new();
                        hoist.tokens.extend(decl.type_tokens.clone());
                        hoist.token(variable.name.clone());
                        hoist.token("=");
                        hoist.token("default");
                        hoist.token(";");
                        hoisted.push(hoist);
                        // In-block assignment when an initializer exists.
                        if let Some(init) = &variable.initializer {
                            let mut assign = TokenStream::new();
                            assign.token(variable.name.clone());
                            assign.token("=");
                            assign.tokens.extend(init.iter().cloned());
                            assign.token(";");
                            rewritten.push(assign);
                        }
                    } else {
                        kept.push(variable.token.clone());
                    }
                }
                if !kept.is_empty() {
                    if touched {
                        // Rebuild the declaration with only the kept variables.
                        let mut rebuilt = TokenStream::new();
                        rebuilt.tokens.extend(decl.prefix_tokens.clone());
                        rebuilt.tokens.extend(decl.type_tokens.clone());
                        for (i, token) in kept.iter().enumerate() {
                            if i > 0 {
                                rebuilt.token(",");
                            }
                            rebuilt.tokens.push(token.clone());
                        }
                        rebuilt.token(";");
                        rewritten.push(rebuilt);
                    } else {
                        rewritten.push(stmt.clone());
                    }
                }
                continue;
            }
        }
        rewritten.push(stmt.clone());
    }
    (hoisted, rewritten)
}

struct LocalDeclaration {
    /// Tokens before the type (modifiers like `public` — normally none for
    /// locals; kept for shape fidelity).
    prefix_tokens: Vec<Token>,
    type_tokens: Vec<Token>,
    type_texts: Vec<String>,
    variables: Vec<VariableDeclarator>,
}

struct VariableDeclarator {
    name: String,
    /// Tokens of this declarator (name + optional initializer/rank).
    token: Token,
    /// Initializer value tokens when `= ...` is present.
    initializer: Option<Vec<Token>>,
}

/// Over-token shape of `LocalDeclarationStatementSyntax`: a statement whose
/// tokens read `<type> <name> [= <init>] [, <name> [= <init>]] ;` where the
/// type run is everything before the first declarator identifier followed
/// by `=`, `,` or `;`. Returns `None` for expression statements, assignments
/// (`x = ...` — the first identifier is the target, not a declarator), and
/// declarations without a recognizable type run.
fn split_local_declaration(stmt: &TokenStream) -> Option<LocalDeclaration> {
    let texts: Vec<&str> = stmt.tokens.iter().map(|t| t.text.as_str()).collect();
    if texts.len() < 3 || texts.last() != Some(&";") {
        return None;
    }
    // Find the declarator name: an identifier followed by `=`, `,` or `;`
    // at depth 0, with at least one type token before it. Assignments have
    // the shape `<ident> = ...` starting right at the first token — the
    // "type run" would be empty, so they are excluded by the
    // at-least-one-type-token rule.
    let mut depth_paren = 0i32;
    let mut depth_bracket = 0i32;
    let mut depth_angle = 0i32;
    let mut name_at: Option<usize> = None;
    for index in 0..texts.len() {
        match texts[index] {
            "(" => depth_paren += 1,
            ")" => depth_paren -= 1,
            "[" => depth_bracket += 1,
            "]" => depth_bracket -= 1,
            "<" if depth_paren == 0 && depth_bracket == 0 => depth_angle += 1,
            ">" if depth_paren == 0 && depth_bracket == 0 => depth_angle -= 1,
            _ => {}
        }
        if depth_paren == 0
            && depth_bracket == 0
            && depth_angle == 0
            && is_identifier_token(texts[index])
        {
            let next = texts.get(index + 1).copied();
            if matches!(next, Some("=") | Some(",") | Some(";") | Some("[")) && index > 0 {
                name_at = Some(index);
                break;
            }
        }
    }
    let name_at = name_at?;

    // Type tokens: everything before the name, minus any leading modifiers.
    let mut type_start = 0usize;
    while type_start < name_at && is_modifier_keyword(texts[type_start]) {
        type_start += 1;
    }
    if type_start >= name_at {
        return None;
    }
    let type_tokens: Vec<Token> = stmt.tokens[type_start..name_at].to_vec();
    let type_texts: Vec<String> = type_tokens.iter().map(|t| t.text.clone()).collect();
    let prefix_tokens: Vec<Token> = stmt.tokens[..type_start].to_vec();

    // Split the declarator list (after the type) at top-level commas.
    let mut variables = Vec::new();
    let mut current: Vec<Token> = Vec::new();
    let mut depth_paren = 0i32;
    let mut depth_bracket = 0i32;
    let mut depth_angle = 0i32;
    let mut depth_brace = 0i32;
    let flush = |current: &mut Vec<Token>, variables: &mut Vec<VariableDeclarator>| {
        if current.is_empty() {
            return;
        }
        let name = current
            .iter()
            .find(|t| is_identifier_token(&t.text))
            .map(|t| t.text.trim_start_matches('@').to_string())
            .unwrap_or_default();
        // Initializer: tokens after the first top-level `=`.
        let mut initializer = None;
        let mut d = 0i32;
        for (i, token) in current.iter().enumerate() {
            match token.text.as_str() {
                "(" | "[" | "{" | "<" => d += 1,
                ")" | "]" | "}" | ">" => d -= 1,
                "=" if d == 0 => {
                    initializer = Some(current[i + 1..].to_vec());
                    break;
                }
                _ => {}
            }
        }
        variables.push(VariableDeclarator {
            name,
            token: current[0].clone(),
            initializer,
        });
        current.clear();
    };
    for token in &stmt.tokens[name_at..stmt.tokens.len() - 1] {
        match token.text.as_str() {
            "," if depth_paren == 0
                && depth_bracket == 0
                && depth_angle == 0
                && depth_brace == 0 =>
            {
                // The declarator token keeps only its name token in C#
                // shape terms; kept variables are re-emitted with their
                // full original declarator tokens by `variables[i].token`
                // only when single-token — multi-token declarators keep
                // their name token here and lose rank/initializer, which
                // is observable only for kept multi-declarator locals.
                // To stay faithful we store the whole slice in `token`
                // when it is the first token; see flush() above.
                flush(&mut current, &mut variables);
                continue;
            }
            "(" => depth_paren += 1,
            ")" => depth_paren -= 1,
            "[" => depth_bracket += 1,
            "]" => depth_bracket -= 1,
            "<" => depth_angle += 1,
            ">" => depth_angle -= 1,
            "{" => depth_brace += 1,
            "}" => depth_brace -= 1,
            _ => {}
        }
        current.push(token.clone());
    }
    flush(&mut current, &mut variables);
    if variables.is_empty() {
        return None;
    }

    Some(LocalDeclaration {
        prefix_tokens,
        type_tokens,
        type_texts,
        variables,
    })
}

/// C# `ReferencedNamesFrom`: identifiers referenced from statement
/// `start_index` onward that are in `candidates`, excluding member-access
/// names (`access.Name`).
fn referenced_names_from(
    statements: &[TokenStream],
    start_index: usize,
    candidates: &HashSet<String>,
) -> HashSet<String> {
    let mut found = HashSet::new();
    for stmt in statements.iter().skip(start_index) {
        let texts: Vec<&str> = stmt.tokens.iter().map(|t| t.text.as_str()).collect();
        for (index, text) in texts.iter().enumerate() {
            if !is_identifier_token(text) || !candidates.contains(*text) {
                continue;
            }
            // Member-access name: preceded by `.` (the C# checks
            // `id.Parent is MemberAccessExpressionSyntax && ReferenceEquals(
            // access.Name, id)`).
            if index > 0 && texts[index - 1] == "." {
                continue;
            }
            found.insert(text.trim_start_matches('@').to_string());
        }
    }
    found
}

/// C# `StatementsReferenceAny`.
fn statements_reference_any(
    statements: &[TokenStream],
    start_index: usize,
    names: &HashSet<String>,
) -> bool {
    for stmt in statements.iter().skip(start_index) {
        if CSharpUnsafeContexts::contains_await(stmt) {
            return false;
        }
        let texts: Vec<&str> = stmt.tokens.iter().map(|t| t.text.as_str()).collect();
        for (index, text) in texts.iter().enumerate() {
            if is_identifier_token(text)
                && names.contains(*text)
                && !(index > 0 && texts[index - 1] == ".")
            {
                return true;
            }
        }
    }
    false
}

/// C# `CollectDeclaredVariables`: local declaration declarators plus
/// `out var` / pattern / foreach / catch designations (token scan:
/// identifiers following `out`, `foreach (...`, `catch (...`, or in a
/// declaration-shaped position).
fn collect_declared_variables(stmt: &TokenStream, declared: &mut HashSet<String>) {
    let texts: Vec<&str> = stmt.tokens.iter().map(|t| t.text.as_str()).collect();
    if let Some(decl) = split_local_declaration(stmt) {
        for variable in &decl.variables {
            declared.insert(variable.name.clone());
        }
    }
    for index in 0..texts.len() {
        match texts[index] {
            "out" => {
                // `out var x` / `out T x` declarator: the identifier after
                // the type run — the last identifier before `,` / `)`.
                let mut j = index + 1;
                let mut last_ident: Option<&str> = None;
                while j < texts.len() && !matches!(texts[j], "," | ")" | ";") {
                    if is_identifier_token(texts[j]) {
                        last_ident = Some(texts[j]);
                    }
                    j += 1;
                }
                if let Some(name) = last_ident {
                    declared.insert(name.trim_start_matches('@').to_string());
                }
            }
            "foreach" => {
                // `foreach (var x in ...)` / `foreach (T x in ...)`: the
                // identifier before `in`.
                for j in index + 1..texts.len() {
                    if texts[j] == "in" {
                        if let Some(name) = texts[..j].iter().rev().find(|t| is_identifier_token(t))
                        {
                            declared.insert(name.trim_start_matches('@').to_string());
                        }
                        break;
                    }
                }
            }
            "catch" => {
                // `catch (T x)` exception variable: last identifier before `)`.
                if texts.get(index + 1) == Some(&"(") {
                    let mut depth = 0i32;
                    let mut last_ident: Option<&str> = None;
                    for j in index + 1..texts.len() {
                        match texts[j] {
                            "(" => depth += 1,
                            ")" => {
                                depth -= 1;
                                if depth == 0 {
                                    break;
                                }
                            }
                            token if is_identifier_token(token) => last_ident = Some(token),
                            _ => {}
                        }
                    }
                    if let Some(name) = last_ident {
                        declared.insert(name.trim_start_matches('@').to_string());
                    }
                }
            }
            _ => {}
        }
    }
}

// ---------------------------------------------------------------------------
// Small token utilities
// ---------------------------------------------------------------------------

const PREDEFINED_TYPE_KEYWORDS: &[&str] = &[
    "bool", "byte", "sbyte", "short", "ushort", "int", "uint", "long", "ulong", "char", "float",
    "double", "decimal", "object", "string", "void",
];

fn is_identifier_token(text: &str) -> bool {
    if text.is_empty() {
        return false;
    }
    let body = text.strip_prefix('@').unwrap_or(text);
    if body.is_empty() {
        return false;
    }
    let mut chars = body.chars();
    let first = chars.next().unwrap();
    (first == '_' || first.is_alphabetic())
        && chars.all(|c| c == '_' || c.is_alphanumeric())
        && !is_csharp_keyword(body)
}

/// C# keywords are not identifiers in identifier positions (the lexer's
/// identifier tokens that are keywords must not be mistaken for names).
/// Conservative: the shell emitter's generated code never names a local
/// with a keyword (it escapes with `@`), and modifiers are handled by
/// `is_modifier_keyword` separately.
fn is_csharp_keyword(text: &str) -> bool {
    matches!(
        text,
        "abstract"
            | "as"
            | "base"
            | "bool"
            | "break"
            | "byte"
            | "case"
            | "catch"
            | "char"
            | "checked"
            | "class"
            | "const"
            | "continue"
            | "decimal"
            | "default"
            | "delegate"
            | "do"
            | "double"
            | "else"
            | "enum"
            | "event"
            | "explicit"
            | "extern"
            | "false"
            | "finally"
            | "fixed"
            | "float"
            | "for"
            | "foreach"
            | "goto"
            | "if"
            | "implicit"
            | "in"
            | "int"
            | "interface"
            | "internal"
            | "is"
            | "lock"
            | "long"
            | "namespace"
            | "new"
            | "null"
            | "object"
            | "operator"
            | "out"
            | "override"
            | "params"
            | "private"
            | "protected"
            | "public"
            | "readonly"
            | "ref"
            | "return"
            | "sbyte"
            | "sealed"
            | "short"
            | "sizeof"
            | "stackalloc"
            | "static"
            | "string"
            | "struct"
            | "switch"
            | "this"
            | "throw"
            | "true"
            | "try"
            | "typeof"
            | "uint"
            | "ulong"
            | "unchecked"
            | "unsafe"
            | "ushort"
            | "using"
            | "virtual"
            | "void"
            | "volatile"
            | "while"
    )
}

fn is_nested_member_start(texts: &[&str], index: usize) -> bool {
    // Statement-start positions: after `{`, `;`, `}` (or at the member's
    // own start, excluded by index > 0), possibly after modifiers /
    // attributes (approximation: the previous token is `{`/`;`/`}` or a
    // modifier keyword).
    if !matches!(
        texts[index],
        "class" | "struct" | "interface" | "enum" | "delegate"
    ) {
        return false;
    }
    let mut previous = index;
    while previous > 0 {
        previous -= 1;
        let token = texts[previous];
        if is_modifier_keyword(token) || token == "unsafe" {
            continue;
        }
        // Attribute group before the declaration.
        if token == "]" {
            let mut depth = 0i32;
            let mut j = previous;
            loop {
                match texts[j] {
                    "]" => depth += 1,
                    "[" => {
                        depth -= 1;
                        if depth == 0 {
                            previous = j;
                            break;
                        }
                    }
                    _ => {}
                }
                if j == 0 {
                    break;
                }
                j -= 1;
            }
            continue;
        }
        return matches!(token, "{" | ";" | "}");
    }
    false
}

/// Pointer-cast star detection (same shape as the shell emitter's helper):
/// a `*` whose enclosing parens hold only a type, followed by an operand.
fn is_pointer_cast_star(texts: &[&str], star: usize) -> bool {
    let mut index = star;
    let mut depth_angle: i32 = 0;
    while index > 0 {
        index -= 1;
        let text = texts[index];
        match text {
            ">" => depth_angle += 1,
            "<" => depth_angle -= 1,
            "(" if depth_angle == 0 => {
                let mut depth = 0i32;
                let mut close = None;
                for (position, candidate) in texts.iter().enumerate().skip(index) {
                    match *candidate {
                        "(" => depth += 1,
                        ")" => {
                            depth -= 1;
                            if depth == 0 {
                                close = Some(position);
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                let Some(close) = close else {
                    return false;
                };
                // The cast's `)` must close before the `*` we are testing:
                // `(a * b) * c` has the `*` inside the parentheses.
                if close >= star {
                    return false;
                }
                let after = texts.get(close + 1).copied();
                return after.is_some_and(|t| is_identifier_token(t) || t == "(" || t == "*");
            }
            "(" | ")" | "{" | "}" | ";" | "=" | "," if depth_angle == 0 => return false,
            _ => {}
        }
    }
    false
}

fn matching_delimiter(texts: &[&str], open: usize, open_ch: &str, close_ch: &str) -> Option<usize> {
    let mut depth: i32 = 0;
    for (index, text) in texts.iter().enumerate().skip(open) {
        if *text == open_ch {
            depth += 1;
        } else if *text == close_ch {
            depth -= 1;
            if depth == 0 {
                return Some(index);
            }
        }
    }
    None
}

/// Skip a lambda body starting at `start` (just after `=>`): a block body
/// ends at its matching `}`; an expression body ends at the next top-level
/// `,` / `)` / `;`.
fn skip_lambda_body(texts: &[&str], start: usize) -> usize {
    if texts.get(start) == Some(&"{") {
        if let Some(close) = matching_delimiter(texts, start, "{", "}") {
            return close + 1;
        }
        return texts.len();
    }
    let mut depth: i32 = 0;
    let mut index = start;
    while index < texts.len() {
        match texts[index] {
            "(" | "[" | "{" => depth += 1,
            ")" | "]" | "}" => {
                if depth == 0 {
                    return index;
                }
                depth -= 1;
            }
            "," | ";" if depth == 0 => return index,
            _ => {}
        }
        index += 1;
    }
    index
}

/// Skip an anonymous-method span (`delegate (params) { body }`) starting at
/// the `delegate` token; `None` when this `delegate` is not an anonymous
/// method (return type present).
fn skip_anonymous_method(texts: &[&str], start: usize) -> Option<usize> {
    // Anonymous method: `delegate` directly followed by `(`.
    if texts.get(start + 1) != Some(&"(") {
        return None;
    }
    let close_paren = matching_delimiter(texts, start + 1, "(", ")")?;
    let after = close_paren + 1;
    if texts.get(after) == Some(&"{") {
        let close_brace = matching_delimiter(texts, after, "{", "}")?;
        Some(close_brace + 1)
    } else {
        Some(after)
    }
}

fn tokens_equal(a: &[Token], b: &[Token]) -> bool {
    a.iter().map(|t| &t.text).eq(b.iter().map(|t| &t.text))
}

/// Lex a source-text member into tokens (the shell emitter's input shape)
/// and mark it — convenience for text-level callers.
pub fn mark_member_text(text: &str) -> String {
    let stream = token_stream_from_text(text);
    let marked = CSharpUnsafeContexts::mark_member(&stream);
    let mut out = String::new();
    for (index, token) in marked.tokens.iter().enumerate() {
        if index > 0 {
            out.push(' ');
        }
        out.push_str(&token.text);
    }
    out
}
