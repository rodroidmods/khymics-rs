//! Port of `Khymics.Decompiler/Emit/ExportStubReferences.cs` (1531 lines)
//! + `ExportStubReferences.SelectiveWidening.cs` (514 lines, same partial
//! class).
//!
//! **Not-mappable core (evidence):** most of the C# class is a driver over
//! a live Roslyn compilation: `CSharpCompilation.Create(...).Emit(...)`
//! to `Il2CppStubs.dll`, `GetSemanticModel` symbol queries, SDK
//! reference-pack loading from the host's dotnet root, and `SyntaxTree` /
//! `ReplaceNodes` rewrites. There is no Roslyn compilation in the Rust
//! workspace (the `.NET` sidecar re-parses the token stream and owns the
//! on-disk stub assembly), so — following the precedent of
//! `target_symbol_catalog.rs` / `export_access_widening.rs` — this port
//! has three halves:
//!
//! - The **metadata decision core**, ported 1:1 over
//!   `khymics_frontend::metadata::metadata_members` (which is ported):
//!   `IsFramework`, `IsSystemPolyfillName`, `TaskBuilders` ("async
//!   builder" convention), `BuildTypeToImageMap`, the per-image
//!   shared/companion/stub partition and skip rules of `BuildSessionCore`,
//!   `FriendAssemblies.Grants`, and the SDK reference-pack directory
//!   search (`TryLoadSdkReferencePack` path logic, with the actual
//!   `MetadataReference.CreateFromFile` step left to the sidecar).
//! - The **token/text transforms**, over the shell emitter's source text
//!   / token streams (the C# `SyntaxTree` role): `Completed`
//!   (`[AsyncMethodBuilder]` completion + `UnityEngine.Mathf` constants),
//!   `Befriended` (friend-assembly internal→public), `SanitizeStubTree`
//!   (`StubDeclarationSanitizer`: explicit-layout and paired-operator
//!   fixes, `[Obsolete(..., true)]` downgrade), the
//!   `SanitizeAndEmitStubAssembly` per-diagnostic decision tree
//!   (descriptor diagnostics in, stream edits out), and the selective
//!   visibility rewriter ([`SelectiveStubVisibilityRewriter`]).
//! - The **compile/emit loops** (`BuildCore`, `SanitizeAndEmit`,
//!   `ApplySelectiveVisibilityWidening` rounds, `StubAssemblySession`)
//!   ported over caller-supplied emit/diagnostic closures: the sidecar
//!   owns the actual Roslyn `Emit` and reports diagnostics back as plain
//!   descriptors ([`StubEmitDiagnostic`], [`StubSymbolDescriptor`]).
//!   `MetadataReference` has no Rust type; references stay as file paths
//!   ([`SdkReferencePack`]) and stub compilations as
//!   `HashMap<String, TokenStream>` keyed by stub full name (the C#
//!   `SyntaxTree.FilePath` role; companion trees use the
//!   [`COMPANION_PREFIX`] prefix).

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use khymics_cst::TokenStream;
use khymics_frontend::metadata::metadata_members::{MetadataMemberModel, MetadataTypeMembers};

use super::csharp_type_renderer::{concat_text, token_stream_from_text};
use super::target_symbol_catalog::StubVisibilityPlan;

/// C# `ExportStubReferences.CompanionPrefix`.
pub const COMPANION_PREFIX: &str = "<companion>/";

/// C# `IsCompanion(tree)`: the tree's file path starts with the prefix.
pub fn is_companion_path(file_path: &str) -> bool {
    file_path.starts_with(COMPANION_PREFIX)
}

/// C# `CompilerEmbeddedAttributeFullNames`.
pub const COMPILER_EMBEDDED_ATTRIBUTE_FULL_NAMES: &[&str] = &[
    "System.Runtime.CompilerServices.NullableAttribute",
    "System.Runtime.CompilerServices.NullableContextAttribute",
    "System.Runtime.CompilerServices.IsReadOnlyAttribute",
    "System.Runtime.CompilerServices.IsUnmanagedAttribute",
    "System.Runtime.CompilerServices.IsByRefLikeAttribute",
    "System.Runtime.CompilerServices.RefSafetyRulesAttribute",
    "System.Runtime.CompilerServices.NativeIntegerAttribute",
    "System.Runtime.CompilerServices.ScopedRefAttribute",
    "System.Runtime.CompilerServices.CompilerFeatureRequiredAttribute",
    "System.Runtime.CompilerServices.RequiredMemberAttribute",
    "Microsoft.CodeAnalysis.EmbeddedAttribute",
    "System.Diagnostics.CodeAnalysis.EmbeddedAttribute",
];

/// C# `IsFramework(image)`: 基础类库的程序集（mscorlib / netstandard /
/// `System*` / `Mono.*`），类型按运行时自带的算。
pub fn is_framework(image: &str) -> bool {
    image.eq_ignore_ascii_case("mscorlib.dll")
        || image.eq_ignore_ascii_case("netstandard.dll")
        || image.to_ascii_lowercase().starts_with("system")
        || image.to_ascii_lowercase().starts_with("mono.")
}

/// C# `IsSystemPolyfillName(fullName)`.
pub fn is_system_polyfill_name(full_name: &str) -> bool {
    full_name.starts_with("System.") || full_name.starts_with("Microsoft.CodeAnalysis.")
}

/// `Khymics.Decompiler.Metadata.FriendAssemblies.Grants`: 授权名单里有没有
/// 这个程序集（名单项可能带 `, PublicKey=…`，入参可能带 `.dll` 后缀）。
pub fn friend_assemblies_grants(friends: &HashSet<String>, assembly: &str) -> bool {
    let normalized = strip_dll_suffix(assembly);
    friends.iter().any(|friend| {
        let candidate = strip_dll_suffix(friend.split(',').next().unwrap_or(friend).trim());
        candidate.eq_ignore_ascii_case(normalized)
    })
}

fn strip_dll_suffix(name: &str) -> &str {
    if name.len() >= 4 && name[name.len() - 4..].eq_ignore_ascii_case(".dll") {
        &name[..name.len() - 4]
    } else {
        name
    }
}

/// C# `EscapeIdent(name)`: `SyntaxFacts.GetKeywordKind(name) != None`
/// 前缀 `@`. Uses `CSharpNames.is_keyword` (contextual keywords included,
/// as `GetKeywordKind` also reports them).
pub fn escape_ident(name: &str) -> String {
    if super::csharp_names::CSharpNames::is_keyword(name) {
        format!("@{name}")
    } else {
        name.to_string()
    }
}

/// Type definition index a type reference falls on (C# shell emitter's
/// `internal int? DefinitionOf(int typeIndex)`). The closure wraps the
/// caller's `MetadataTypeNaming::node(type_index)?.type_definition_index`
/// (the shell emitter keeps `definition_of` private, so the adapter is
/// spelled out here rather than calling into it).
pub type DefinitionOfFn<'a> = &'a dyn Fn(i32) -> Option<i32>;

/// Adapter: `definition_of` over a `MetadataTypeNaming` (C#:
/// `naming.Node(typeIndex)?.TypeDefinitionIndex`).
pub fn definition_of<'m, 'g>(
    naming: &khymics_frontend::metadata::metadata_type_naming::MetadataTypeNaming<'m, 'g>,
    type_index: i32,
) -> Option<i32> {
    naming.node(type_index)?.type_definition_index
}

/// C# `TaskBuilders(model, emitter)`: 任务类型 → 它的 async 方法构建器，
/// 按 C# 对构建器的约定认（构建器有静态 `Create()` 返回它自己，
/// `Task` 属性的类型就是要构建的任务类型）。
pub fn task_builders(
    model: &MetadataMemberModel,
    definition_of: DefinitionOfFn<'_>,
) -> HashMap<i32, MetadataTypeMembers> {
    const STATIC: u16 = 0x0010;
    let declaring_types = model.declaring_types();
    let mut builders: HashMap<i32, MetadataTypeMembers> = HashMap::new();
    for image in &model.images {
        for index in image.type_start..image.type_start + image.type_count {
            let Some(candidate) = model.type_at(index) else {
                continue;
            };
            if declaring_types.contains_key(&candidate.index) {
                continue;
            }
            let candidate = candidate.clone();
            let mut built: Option<i32> = None;
            let mut creates = false;
            let start = candidate.methods.start.max(0);
            let end = candidate.methods.end().unwrap_or(start);
            for method_index in start..end {
                let Some(member) = model.methods.get(method_index as usize) else {
                    continue;
                };
                if member.parameter_count != 0 {
                    continue;
                }
                if member.name == "get_Task" {
                    built = definition_of(member.return_type_index);
                } else if member.name == "Create" && (member.flags & STATIC) != 0 {
                    creates |= definition_of(member.return_type_index) == Some(candidate.index);
                }
            }
            if creates {
                if let Some(task) = built {
                    if task != candidate.index {
                        builders.entry(task).or_insert(candidate.clone());
                    }
                }
            }
        }
    }
    builders
}

/// C# `BuildTypeToImageMap(model)`.
pub fn build_type_to_image_map(model: &MetadataMemberModel) -> HashMap<i32, i32> {
    let mut map: HashMap<i32, i32> = HashMap::with_capacity(model.types.len());
    for image in &model.images {
        for index in image.type_start..image.type_start + image.type_count {
            map.insert(index, image.index);
        }
    }
    map
}

// ---------------------------------------------------------------------------
// Completed(): [AsyncMethodBuilder] completion + UnityEngine.Mathf consts.
// ---------------------------------------------------------------------------

/// C# `HasAsyncMethodBuilderAttribute(taskLike)`: any attribute whose
/// name text ends with `AsyncMethodBuilder` / `AsyncMethodBuilderAttribute`.
/// Token version: scans for `[` attribute lists at the declaration head
/// and checks each attribute name's last segment.
pub fn has_async_method_builder_attribute(source: &str) -> bool {
    for segment in attribute_name_segments(source) {
        if segment == "AsyncMethodBuilder" || segment == "AsyncMethodBuilderAttribute" {
            return true;
        }
    }
    false
}

/// Attribute simple names in the first attribute lists of a declaration
/// source (token scan: `[` ... name [`(` args `)`] (`,` name ...)* `]`).
fn attribute_name_segments(source: &str) -> Vec<String> {
    let stream = token_stream_from_text(source);
    let texts: Vec<&str> = stream.tokens.iter().map(|t| t.text.as_str()).collect();
    let mut names = Vec::new();
    let mut index = 0;
    while index < texts.len() {
        if texts[index] != "[" {
            break;
        }
        // attribute list
        index += 1;
        loop {
            // name: dotted identifiers / ::-qualified, possibly with
            // generic args; take the last identifier segment.
            let mut last: Option<String> = None;
            while index < texts.len()
                && (is_identifier_text(texts[index]) || texts[index] == "." || texts[index] == "::")
            {
                if is_identifier_text(texts[index]) {
                    last = Some(texts[index].to_string());
                }
                index += 1;
            }
            if let Some(name) = last {
                names.push(name);
            }
            // skip optional argument list
            if texts.get(index) == Some(&"(") {
                let mut depth = 0i32;
                while index < texts.len() {
                    match texts[index] {
                        "(" => depth += 1,
                        ")" => {
                            depth -= 1;
                            if depth == 0 {
                                index += 1;
                                break;
                            }
                        }
                        _ => {}
                    }
                    index += 1;
                }
            }
            if texts.get(index) == Some(&",") {
                index += 1;
                continue;
            }
            break;
        }
        if texts.get(index) == Some(&"]") {
            index += 1;
        } else {
            break;
        }
    }
    names
}

fn is_identifier_text(text: &str) -> bool {
    !text.is_empty()
        && (text.starts_with('@')
            || text
                .chars()
                .next()
                .is_some_and(|c| c.is_alphabetic() || c == '_'))
        && text.chars().all(|c| c.is_alphanumeric() || c == '_')
}

/// C# `Completed` 的第一半:为任务类型补
/// `[System.Runtime.CompilerServices.AsyncMethodBuilder(typeof(open))]`
/// （外壳已发过则绝不重复，避免 CS0579）。`builder` 是构建器类型的
/// `(name, namespace)`；返回补好之后的源码。找不到类型声明时原样返回。
pub fn complete_async_method_builder(
    source: &str,
    builder_name: &str,
    builder_namespace: &str,
) -> String {
    if has_async_method_builder_attribute(source) {
        return source.to_string();
    }
    let tick = builder_name.find('`');
    let arity = match tick {
        Some(position) => builder_name[position + 1..]
            .parse::<i32>()
            .ok()
            .filter(|parsed| *parsed > 0)
            .unwrap_or(0),
        None => 0,
    };
    let plain = match tick {
        Some(position) => &builder_name[..position],
        None => builder_name,
    };
    let qualified = if builder_namespace.is_empty() {
        plain.to_string()
    } else {
        format!("{builder_namespace}.{plain}")
    };
    let open = if arity == 0 {
        qualified.clone()
    } else {
        format!("{qualified}<{}>", ",".repeat((arity - 1) as usize))
    };
    let attribute =
        format!("[System.Runtime.CompilerServices.AsyncMethodBuilder(typeof({open}))] ");
    // Insert before the type declaration keyword (class/struct/interface/
    // enum/delegate/record), mirroring AddAttributeLists on the first
    // TypeDeclarationSyntax.
    let stream = token_stream_from_text(source);
    let texts: Vec<&str> = stream.tokens.iter().map(|t| t.text.as_str()).collect();
    for (index, text) in texts.iter().enumerate() {
        if matches!(
            *text,
            "class" | "struct" | "interface" | "enum" | "delegate" | "record"
        ) {
            // Skip attribute lists already handled above; insert before
            // the declaration's modifier run head (walk back over
            // modifiers), as AddAttributeLists does.
            let mut head = index;
            while head > 0 && is_modifier_keyword_text(texts[head - 1]) {
                head -= 1;
            }
            let mut tokens = stream.tokens.clone();
            tokens.insert(
                head,
                khymics_cst::Token::new(attribute.trim_end().to_string()),
            );
            return stream_to_source(&TokenStream { tokens });
        }
    }
    source.to_string()
}

fn is_modifier_keyword_text(text: &str) -> bool {
    matches!(
        text,
        "public"
            | "private"
            | "protected"
            | "internal"
            | "static"
            | "abstract"
            | "sealed"
            | "partial"
            | "readonly"
            | "unsafe"
            | "new"
            | "file"
    )
}

/// `Mathf` 常量补齐的五项（C# `Completed` 里写死的数组）。
pub const MATHF_CONSTANTS: &[&str] = &[
    "PI = 3.14159274f",
    "Infinity = float.PositiveInfinity",
    "NegativeInfinity = float.NegativeInfinity",
    "Deg2Rad = 0.0174532924f",
    "Rad2Deg = 57.29578f",
];

/// C# `Completed` 的第二半:`UnityEngine.Mathf` 缺的常量字段按名补上
/// （`public const float X = ...;`，已有同名前缀的字段跳过）。
pub fn complete_mathf_constants(source: &str) -> String {
    let stream = token_stream_from_text(source);
    let texts: Vec<&str> = stream.tokens.iter().map(|t| t.text.as_str()).collect();
    // Existing field names: `<ident> =` / `<ident> ;` after `const float`
    // (and plain field declarators) — C# checks against FieldDeclaration
    // variables of the first type declaration.
    let mut existing: HashSet<String> = HashSet::new();
    for window in texts.windows(2) {
        if (window[1] == "=" || window[1] == ";") && is_identifier_text(window[0]) {
            existing.insert(window[0].trim_start_matches('@').to_string());
        }
    }
    let missing: Vec<&str> = MATHF_CONSTANTS
        .iter()
        .filter(|item| {
            let name = item.split(' ').next().unwrap_or("");
            !existing.contains(name)
        })
        .copied()
        .collect();
    if missing.is_empty() {
        return source.to_string();
    }
    // Insert before the type's closing brace (AddMembers on the first
    // type declaration).
    let Some(open) = texts.iter().position(|t| *t == "{") else {
        return source.to_string();
    };
    let mut depth = 0i32;
    let mut close: Option<usize> = None;
    for (index, text) in texts.iter().enumerate().skip(open) {
        match *text {
            "{" => depth += 1,
            "}" => {
                depth -= 1;
                if depth == 0 {
                    close = Some(index);
                    break;
                }
            }
            _ => {}
        }
    }
    let Some(close) = close else {
        return source.to_string();
    };
    let mut tokens = stream.tokens.clone();
    let mut insert_at = close;
    for item in missing {
        let member = format!("public const float {item};");
        let member_stream = token_stream_from_text(&member);
        for token in member_stream.tokens {
            tokens.insert(insert_at, token);
            insert_at += 1;
        }
    }
    stream_to_source(&TokenStream { tokens })
}

/// C# `Completed(tree, type, builders)`: 补 `[AsyncMethodBuilder]`
/// （按 `builders[type.Index]`）与 `Mathf` 常量。`source` 是桩源码文本。
pub fn completed(
    source: &str,
    type_: &MetadataTypeMembers,
    builders: &HashMap<i32, MetadataTypeMembers>,
) -> String {
    let mut rewritten = source.to_string();
    if let Some(builder) = builders.get(&type_.index) {
        rewritten = complete_async_method_builder(&rewritten, &builder.name, &builder.namespace);
    }
    if type_.full_name() == "UnityEngine.Mathf" {
        rewritten = complete_mathf_constants(&rewritten);
    }
    rewritten
}

/// Token stream → source text (single-space separated, comments kept);
/// the text the sidecar re-parses. Mirrors the shell emitter's
/// `stream_to_source`.
pub fn stream_to_source(stream: &TokenStream) -> String {
    let mut out = String::new();
    for token in &stream.tokens {
        for trivia in &token.leading {
            push_trivia_source(&mut out, trivia);
        }
        if !token.text.is_empty() {
            if needs_separator(out.chars().last(), token.text.chars().next()) {
                out.push(' ');
            }
            out.push_str(&token.text);
        }
        for trivia in &token.trailing {
            push_trivia_source(&mut out, trivia);
        }
    }
    out.trim().to_string()
}

fn push_trivia_source(out: &mut String, trivia: &khymics_cst::Trivia) {
    use khymics_cst::TriviaKind;
    if matches!(
        trivia.kind,
        TriviaKind::SingleLineComment | TriviaKind::SingleLineDocumentationComment
    ) {
        if !out.is_empty() && !out.ends_with('\n') {
            out.push('\n');
        }
        out.push_str(&trivia.text);
        out.push('\n');
    } else if !trivia.text.trim().is_empty() {
        out.push_str(&trivia.text);
    }
}

fn needs_separator(previous: Option<char>, next: Option<char>) -> bool {
    let (Some(previous), Some(next)) = (previous, next) else {
        return false;
    };
    let word_char = |c: char| c.is_alphanumeric() || matches!(c, '_' | '@' | '$');
    if word_char(previous) && (word_char(next) || next == '"' || next == '\'') {
        return true;
    }
    if (previous == '"' || previous == '\'') && (word_char(next) || next == '"' || next == '\'') {
        return true;
    }
    // NOTE: no ('<','<') / ('>','>') pairs — `<<`/`>>` re-lex as the shift
    // operators (and as split generic closers), whereas `< <` / `> >` are
    // syntax errors; joining them glued is the parseable form.
    matches!(
        (previous, next),
        ('&', '&')
            | ('|', '|')
            | ('=', '=')
            | ('+', '+')
            | ('+', '=')
            | ('-', '-')
            | ('-', '>')
            | ('!', '=')
            | ('<', '=')
            | ('>', '=')
            | ('/', '/')
            | ('/', '*')
            | ('*', '/')
    )
}

/// The C# `SyntaxTree` role in this port: a stub source keyed by its
/// file-path analog (full name, or [`COMPANION_PREFIX`] + full name).
#[derive(Clone, Debug)]
pub struct StubTree {
    pub file_path: String,
    pub source: String,
}

impl StubTree {
    pub fn is_companion(&self) -> bool {
        is_companion_path(&self.file_path)
    }
    pub fn stream(&self) -> TokenStream {
        token_stream_from_text(&self.source)
    }
    pub fn from_stream(file_path: impl Into<String>, stream: &TokenStream) -> Self {
        Self {
            file_path: file_path.into(),
            source: stream_to_source(stream),
        }
    }
}

/// Concatenated token text (the `SyntaxNode.ToString()` analog used for
/// the C# `ToString().Contains(...)` checks).
pub fn tree_text(stream: &TokenStream) -> String {
    concat_text(stream)
}

// ---------------------------------------------------------------------------
// Befriended rewriter (C# nested `Befriended : CSharpSyntaxRewriter`).
// ---------------------------------------------------------------------------

/// C# `Befriended.OpenedMember(modifiers)`: internal → public unless
/// private present or `protected internal override` (CS0507 guard).
/// Returns the rewritten modifier list, or `None` when unchanged.
pub fn befriended_opened_member(modifiers: &[String]) -> Option<Vec<String>> {
    if !modifiers.iter().any(|m| m == "internal") || modifiers.iter().any(|m| m == "private") {
        return None;
    }
    // protected internal override 若基类在非友元程序集（如 UnityEngine.CoreModule），擅自改成 public 会引发 CS0507；
    // 保留原可见性，若基类同在友元程序集且已公开，则由下游 CS0507 对齐器自动与基类对齐。
    if modifiers.iter().any(|m| m == "override") && modifiers.iter().any(|m| m == "protected") {
        return None;
    }
    Some(
        modifiers
            .iter()
            .filter(|m| m.as_str() != "protected")
            .map(|m| {
                if m == "internal" {
                    "public".to_string()
                } else {
                    m.clone()
                }
            })
            .collect(),
    )
}

/// C# `Befriended.OpenedAccessor(accessor)`: strip internal/protected/
/// public from an accessor whose parent property will be public
/// (parent already public, or internal-without-private).
pub fn befriended_opened_accessor(
    modifiers: &[String],
    parent_modifiers: &[String],
) -> Option<Vec<String>> {
    if !modifiers.iter().any(|m| m == "internal") || modifiers.iter().any(|m| m == "private") {
        return None;
    }
    let parent_will_be_public = parent_modifiers.iter().any(|m| m == "public")
        || (parent_modifiers.iter().any(|m| m == "internal")
            && !parent_modifiers.iter().any(|m| m == "private"));
    if !parent_will_be_public {
        return None;
    }
    // 父成员已公开（或将被本改写器公开）：移除访问器上的 internal / protected 限制即可合法继承 public，绝不写出 public set;（CS0273）。
    Some(
        modifiers
            .iter()
            .filter(|m| !matches!(m.as_str(), "internal" | "protected" | "public"))
            .cloned()
            .collect(),
    )
}

/// Splits a declaration token span's leading modifier run (identifier
/// keywords) from the rest.
pub fn modifier_run(tokens: &[khymics_cst::Token]) -> usize {
    let mut index = 0;
    while index < tokens.len() {
        let text = tokens[index].text.trim_start_matches('@');
        if is_any_modifier_keyword(text) {
            index += 1;
        } else {
            break;
        }
    }
    index
}

fn is_any_modifier_keyword(text: &str) -> bool {
    matches!(
        text,
        "public"
            | "private"
            | "protected"
            | "internal"
            | "static"
            | "abstract"
            | "sealed"
            | "virtual"
            | "override"
            | "readonly"
            | "volatile"
            | "extern"
            | "partial"
            | "new"
            | "unsafe"
            | "async"
            | "const"
            | "fixed"
            | "ref"
            | "required"
            | "file"
    )
}

/// Applies `Befriended` over a stub source: every member's modifier run
/// at depth-1 of a type body (and accessor modifier runs inside property
/// accessor lists) is passed through
/// [`befriended_opened_member`]/[`befriended_opened_accessor`]. Token
/// approximation of the C# rewriter walk (see module docs).
pub fn befriend(source: &str) -> String {
    let stream = token_stream_from_text(source);
    let mut tokens = stream.tokens.clone();
    let mut index = 0;
    let mut depth = 0i32;
    while index < tokens.len() {
        match tokens[index].text.as_str() {
            "{" => {
                depth += 1;
                index += 1;
            }
            "}" => {
                depth -= 1;
                index += 1;
            }
            _ => {
                if depth == 1 {
                    // member head: modifier run starting here
                    let run_end = index + modifier_run(&tokens[index..]);
                    if run_end > index {
                        let modifiers: Vec<String> = tokens[index..run_end]
                            .iter()
                            .map(|t| t.text.clone())
                            .collect();
                        if let Some(opened) = befriended_opened_member(&modifiers) {
                            let replacement: Vec<khymics_cst::Token> = opened
                                .iter()
                                .map(|t| khymics_cst::Token::new(t.clone()))
                                .collect();
                            let tail: Vec<khymics_cst::Token> = tokens[run_end..].to_vec();
                            tokens.truncate(index);
                            tokens.extend(replacement);
                            tokens.extend(tail);
                            index += opened.len();
                            continue;
                        }
                    }
                }
                index += 1;
            }
        }
    }
    stream_to_source(&TokenStream { tokens })
}

// ---------------------------------------------------------------------------
// StubDeclarationSanitizer (C# nested rewriter).
// ---------------------------------------------------------------------------

/// C# `IsExplicitStructLayoutAttribute`.
pub fn is_explicit_struct_layout_attribute(name_text: &str, argument_texts: &[String]) -> bool {
    if !name_text.ends_with("StructLayout") && !name_text.ends_with("StructLayoutAttribute") {
        return false;
    }
    argument_texts.iter().any(|arg| arg.contains("Explicit"))
}

/// C# `IsFieldOffsetAttribute`.
pub fn is_field_offset_attribute(name_text: &str) -> bool {
    name_text.ends_with("FieldOffset") || name_text.ends_with("FieldOffsetAttribute")
}

/// C# `PairedOperatorKind`.
pub fn paired_operator_kind(kind: &str) -> Option<&'static str> {
    match kind {
        "==" => Some("!="),
        "!=" => Some("=="),
        "<" => Some(">"),
        ">" => Some("<"),
        "<=" => Some(">="),
        ">=" => Some("<="),
        "true" => Some("false"),
        "false" => Some("true"),
        _ => None,
    }
}

/// C# `OperatorKey(kind, parameters)`.
pub fn operator_key(kind: &str, parameter_type_texts: &[String]) -> String {
    format!("{}({})", kind, parameter_type_texts.join(","))
}

/// `[Obsolete(..., true)]` 降级 (C# `VisitAttribute`): when the second
/// argument is the literal `true`, drop it (external stub downgrade to
/// warning-only). Operates on the attribute's argument texts.
pub fn obsolete_argument_texts(argument_texts: &[String]) -> Option<Vec<String>> {
    if argument_texts.len() >= 2 && argument_texts[1] == "true" {
        Some(vec![argument_texts[0].clone()])
    } else {
        None
    }
}

/// One operator member of a stub type (for paired-operator completion).
#[derive(Clone, Debug)]
pub struct StubOperatorMember {
    /// Operator token text (`==`, `<`, `true`, …).
    pub kind: String,
    /// Parameter type texts (trimmed concatenation, as in `OperatorKey`).
    pub parameter_type_texts: Vec<String>,
    /// The whole member declaration text (the mate is cloned from it
    /// with the operator token swapped).
    pub declaration_text: String,
}

/// C# `SanitizeType` 的配对运算符补齐:
/// existing key set + for each present operator whose mate key is
/// absent, emit the mate declaration (operator token replaced).
pub fn paired_operator_additions(members: &[StubOperatorMember]) -> Vec<String> {
    let mut existing: HashSet<String> = HashSet::new();
    for op in members {
        existing.insert(operator_key(&op.kind, &op.parameter_type_texts));
    }
    let mut additions = Vec::new();
    for op in members {
        let Some(mate_kind) = paired_operator_kind(&op.kind) else {
            continue;
        };
        let mate_key = operator_key(mate_kind, &op.parameter_type_texts);
        if !existing.insert(mate_key) {
            continue;
        }
        additions.push(replace_operator_token(
            &op.declaration_text,
            &op.kind,
            mate_kind,
        ));
    }
    additions
}

fn replace_operator_token(declaration: &str, from: &str, to: &str) -> String {
    // The operator token is the first occurrence of `from` as a token
    // (after `operator` keyword); word-boundary replaced for keyword ops.
    if from == "true" || from == "false" {
        declaration.replacen(from, to, 1)
    } else {
        match declaration.find(from) {
            Some(position) => {
                let mut out = String::with_capacity(declaration.len() - from.len() + to.len());
                out.push_str(&declaration[..position]);
                out.push_str(to);
                out.push_str(&declaration[position + from.len()..]);
                out
            }
            None => declaration.to_string(),
        }
    }
}

/// C# `SanitizeType` 显式布局条:
/// `[StructLayout(... Explicit ...)]` present + some non-static
/// non-const instance field without `[FieldOffset]` → strip the
/// explicit-layout attribute lists.
pub fn has_missing_field_offset(fields: &[StubFieldFacts]) -> bool {
    fields
        .iter()
        .any(|field| !field.is_static && !field.is_const && !field.has_field_offset_attribute)
}

/// Field facts the sanitizer reads (C# `FieldDeclarationSyntax` scan).
#[derive(Clone, Copy, Debug)]
pub struct StubFieldFacts {
    pub is_static: bool,
    pub is_const: bool,
    pub has_field_offset_attribute: bool,
}

/// Applies `StubDeclarationSanitizer` over a stub source (token walks:
/// attribute lists for `[Obsolete(...)]` downgrade and explicit-layout
/// stripping, operator pairing after the type's member list).
/// Approximation of the C# `Visit` (see module docs): the sanitizer's
/// per-declaration decisions are ported in [`paired_operator_additions`],
/// [`has_missing_field_offset`], [`obsolete_argument_texts`].
pub fn sanitize_stub_source(source: &str) -> String {
    let mut out = downgrade_obsolete_attributes(source);
    out = strip_explicit_layout_without_field_offsets(&out);
    out = complete_paired_operators(&out);
    out
}

/// `[Obsolete(a, true)]` → `[Obsolete(a)]` over the source text.
fn downgrade_obsolete_attributes(source: &str) -> String {
    let stream = token_stream_from_text(source);
    let mut tokens = stream.tokens.clone();
    let index = 0;
    let texts: Vec<String> = tokens.iter().map(|t| t.text.clone()).collect();
    // find `Obsolete` attribute argument lists
    let mut edits: Vec<(usize, usize, Vec<khymics_cst::Token>)> = Vec::new();
    let mut i = 0;
    while i < texts.len() {
        if texts[i] == "Obsolete" || texts[i] == "ObsoleteAttribute" {
            if texts.get(i + 1) == Some(&"(".to_string()) {
                // collect paren span
                let mut depth = 0i32;
                let mut end: Option<usize> = None;
                let mut args: Vec<String> = Vec::new();
                let mut arg_start = i + 2;
                let mut j = i + 1;
                while j < texts.len() {
                    match texts[j].as_str() {
                        "(" => depth += 1,
                        ")" => {
                            depth -= 1;
                            if depth == 0 {
                                args.push(texts[arg_start..j].concat());
                                end = Some(j);
                                break;
                            }
                        }
                        "," if depth == 1 => {
                            args.push(texts[arg_start..j].concat());
                            arg_start = j + 1;
                        }
                        _ => {}
                    }
                    j += 1;
                }
                if let (Some(argument_texts), Some(end)) = (
                    if args.iter().all(|a| !a.is_empty()) {
                        Some(args.clone())
                    } else {
                        None
                    },
                    end,
                ) {
                    if let Some(kept) = obsolete_argument_texts(&argument_texts) {
                        let replacement = token_stream_from_text(&kept.concat());
                        edits.push((i + 1, end, replacement.tokens));
                    }
                }
            }
        }
        i += 1;
    }
    for (start, end, replacement) in edits.iter().rev() {
        let tail: Vec<khymics_cst::Token> = tokens[end + 1..].to_vec();
        tokens.truncate(*start);
        tokens.extend(replacement.iter().cloned());
        tokens.extend(tail);
        let _ = index;
    }
    stream_to_source(&TokenStream { tokens })
}

/// Explicit-layout stripping (token walk over the first type body).
fn strip_explicit_layout_without_field_offsets(source: &str) -> String {
    // Cheap structural scan: find `StructLayout` attribute with an
    // `Explicit` argument; if any instance field lacks `[FieldOffset]`,
    // remove that attribute list.
    let stream = token_stream_from_text(source);
    let texts: Vec<&str> = stream.tokens.iter().map(|t| t.text.as_str()).collect();
    let has_explicit_layout = texts.iter().enumerate().any(|(index, text)| {
        (*text == "StructLayout" || *text == "StructLayoutAttribute")
            && texts[index..]
                .iter()
                .take_while(|t| **t != "]")
                .any(|t| *t == "Explicit")
    });
    if !has_explicit_layout {
        return source.to_string();
    }
    // fields: `;`-terminated declarations inside the type body whose
    // declarator head lacks a preceding [FieldOffset] attribute...
    // Conservative token approximation: a field line (split by `;` at
    // body depth) with no `FieldOffset` token and no `static`/`const`.
    let mut fields: Vec<StubFieldFacts> = Vec::new();
    let mut depth = 0i32;
    let mut segment: Vec<&str> = Vec::new();
    let flush = |segment: &Vec<&str>, fields: &mut Vec<StubFieldFacts>| {
        if segment.is_empty() {
            return;
        }
        let has_field_offset = segment.iter().any(|t| is_field_offset_attribute(t));
        let is_static = segment.iter().any(|t| *t == "static");
        let is_const = segment.iter().any(|t| *t == "const");
        // A field segment has an `=` or ends the declarator before `;`
        // and is not a method (no `(` before the declarator name is
        // approximated by: contains `=` or a trailing declarator ident).
        let looks_like_field = segment.iter().any(|t| *t == "=")
            || segment.last().is_some_and(|t| is_identifier_text(t));
        if looks_like_field
            && !segment
                .iter()
                .any(|t| matches!(*t, "class" | "struct" | "enum" | "interface"))
        {
            let _ = has_field_offset;
            fields.push(StubFieldFacts {
                is_static,
                is_const,
                has_field_offset_attribute: has_field_offset,
            });
        }
    };
    for text in &texts {
        match *text {
            "{" => {
                depth += 1;
                segment.clear();
            }
            "}" => {
                depth -= 1;
                segment.clear();
            }
            ";" if depth == 2 => {
                flush(&segment, &mut fields);
                segment.clear();
            }
            _ => {
                if depth == 2 {
                    segment.push(text);
                }
            }
        }
    }
    if !has_missing_field_offset(&fields) {
        return source.to_string();
    }
    // Remove StructLayout attribute lists (whole `[ ... ]` spans whose
    // name is StructLayout*).
    let mut tokens = stream.tokens.clone();
    let mut removals: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i < texts.len() {
        if texts[i] == "[" {
            let mut j = i + 1;
            let mut depth = 1i32;
            let mut name: Option<String> = None;
            while j < texts.len() && depth > 0 {
                match texts[j] {
                    "[" => depth += 1,
                    "]" => depth -= 1,
                    "(" if depth == 1 && name.is_none() => {}
                    _ => {
                        if depth == 1 && is_identifier_text(texts[j]) {
                            name = Some(texts[j].to_string());
                        }
                    }
                }
                j += 1;
            }
            if let Some(name) = name {
                if name.ends_with("StructLayout") || name.ends_with("StructLayoutAttribute") {
                    removals.push((i, j - 1));
                }
            }
            i = j;
        } else {
            i += 1;
        }
    }
    for (start, end) in removals.iter().rev() {
        tokens.drain(*start..=*end);
    }
    stream_to_source(&TokenStream { tokens })
}

/// Paired-operator completion over the source text: find operator
/// declarations in the (first) type body and append missing mates.
fn complete_paired_operators(source: &str) -> String {
    let stream = token_stream_from_text(source);
    let texts: Vec<&str> = stream.tokens.iter().map(|t| t.text.as_str()).collect();
    // Member segments at body depth: split by `;` and balanced blocks.
    let mut members: Vec<StubOperatorMember> = Vec::new();
    let mut member_starts: Vec<usize> = Vec::new();
    let _ = &member_starts;
    let mut i = 0;
    let mut depth = 0i32;
    let mut segment_start: Option<usize> = None;
    while i < texts.len() {
        match texts[i] {
            "{" => {
                if depth == 1 && segment_start.is_none() {
                    segment_start = Some(i);
                }
                depth += 1;
            }
            "}" => {
                depth -= 1;
                if depth == 1 {
                    if let Some(start) = segment_start.take() {
                        member_starts.push(start);
                        let segment = &texts[start..=i];
                        if segment.iter().any(|t| *t == "operator") {
                            members.push(operator_member_of(segment));
                        }
                    }
                }
            }
            ";" if depth == 1 => {
                if let Some(start) = segment_start.take() {
                    member_starts.push(start);
                    let segment = &texts[start..=i];
                    if segment.iter().any(|t| *t == "operator") {
                        members.push(operator_member_of(segment));
                    }
                }
            }
            _ => {
                if depth == 1 && segment_start.is_none() {
                    segment_start = Some(i);
                }
            }
        }
        i += 1;
    }
    let additions = paired_operator_additions(&members);
    if additions.is_empty() {
        return source.to_string();
    }
    // Append before the type body's closing brace.
    let open = texts.iter().position(|t| *t == "{");
    let Some(open) = open else {
        return source.to_string();
    };
    let mut brace_depth = 0i32;
    let mut close: Option<usize> = None;
    for (index, text) in texts.iter().enumerate().skip(open) {
        match *text {
            "{" => brace_depth += 1,
            "}" => {
                brace_depth -= 1;
                if brace_depth == 0 {
                    close = Some(index);
                    break;
                }
            }
            _ => {}
        }
    }
    let Some(close) = close else {
        return source.to_string();
    };
    let mut tokens = stream.tokens.clone();
    let mut insert_at = close;
    for addition in additions {
        for token in token_stream_from_text(&addition).tokens {
            tokens.insert(insert_at, token);
            insert_at += 1;
        }
    }
    stream_to_source(&TokenStream { tokens })
}

fn operator_member_of(segment: &[&str]) -> StubOperatorMember {
    // kind: token after `operator` keyword (for true/false ops the
    // operator token IS the keyword).
    let op_index = segment.iter().position(|t| *t == "operator").unwrap_or(0);
    let kind = segment.get(op_index + 1).copied().unwrap_or("").to_string();
    // parameter type texts: inside the `(...)` after the operator token,
    // split at top-level commas, last identifier of each parameter is
    // the name; the rest is the type text (trimmed concatenation).
    let mut parameter_type_texts: Vec<String> = Vec::new();
    if let Some(paren) = segment.iter().position(|t| *t == "(") {
        let mut depth = 0i32;
        let mut current: Vec<&str> = Vec::new();
        for text in &segment[paren..] {
            match *text {
                "(" => depth += 1,
                ")" => {
                    depth -= 1;
                    if depth == 0 {
                        if !current.is_empty() {
                            parameter_type_texts.push(type_text_of_parameter(&current));
                        }
                        break;
                    }
                }
                "," if depth == 1 => {
                    parameter_type_texts.push(type_text_of_parameter(&current));
                    current.clear();
                }
                _ => {
                    if depth >= 1 {
                        current.push(text);
                    }
                }
            }
        }
    }
    StubOperatorMember {
        kind,
        parameter_type_texts,
        declaration_text: segment.concat(),
    }
}

fn type_text_of_parameter(tokens: &[&str]) -> String {
    // Drop ref/out/in/params modifiers and the trailing parameter name;
    // concatenate the rest (C# `p.Type?.ToString().Trim()`).
    let mut parts: Vec<&str> = tokens
        .iter()
        .copied()
        .filter(|t| !matches!(*t, "ref" | "out" | "in" | "params" | "readonly"))
        .collect();
    if parts.len() > 1 {
        parts.pop();
    }
    parts.concat()
}

/// C# `SanitizeStubTree(tree)`.
pub fn sanitize_stub_tree(tree: &StubTree) -> StubTree {
    StubTree {
        file_path: tree.file_path.clone(),
        source: sanitize_stub_source(&tree.source),
    }
}

// ---------------------------------------------------------------------------
// SDK reference-pack discovery (C# TryLoadSdkReferencePack /
// ParsePackVersion / GetTargetFrameworkReferences / DiskStubTargetFramework).
// ---------------------------------------------------------------------------

/// C# `ParsePackVersion(directoryPath)`: file name before `-`, parsed as
/// a version (fallback `(0, 0)`).
pub fn parse_pack_version(directory_path: &str) -> (u32, u32) {
    let name = Path::new(directory_path)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    if name.is_empty() {
        return (0, 0);
    }
    let core = match name.find('-') {
        Some(dash) => &name[..dash],
        None => &name,
    };
    parse_version(core).unwrap_or((0, 0))
}

fn parse_version(text: &str) -> Option<(u32, u32)> {
    let mut parts = text.split('.');
    let major: u32 = parts.next()?.parse().ok()?;
    let minor: u32 = parts.next().and_then(|p| p.parse().ok()).unwrap_or(0);
    Some((major, minor))
}

/// C# `TryLoadSdkReferencePack`: probe a dotnet root for a
/// `NETStandard.Library.Ref` (preferred) or `Microsoft.NETCore.App.Ref`
/// pack; return `(tfm, dll_paths)` of the first hit. Only the search
/// order and version ordering (descending semantic version, then path)
/// are ported; `MetadataReference.CreateFromFile` is the sidecar's job.
pub fn try_load_sdk_reference_pack(
    dotnet_root: &str,
    runtime_major: u32,
) -> Option<(String, Vec<PathBuf>)> {
    let packs_root = Path::new(dotnet_root).join("packs");
    if !packs_root.is_dir() {
        return None;
    }
    // 优先匹配 netstandard2.1 引用包（与 Unity 工程完全一致），按语义版本号降序而非字典序排序。
    let netstandard_pack = packs_root.join("NETStandard.Library.Ref");
    if netstandard_pack.is_dir() {
        if let Some(dir) = newest_ref_dir(&netstandard_pack, "netstandard2.1") {
            let dlls = dll_files(&dir);
            if !dlls.is_empty() {
                return Some(("netstandard2.1".to_string(), dlls));
            }
        }
    }
    let expected_tfm = format!("net{runtime_major}.0");
    let netcore_pack = packs_root.join("Microsoft.NETCore.App.Ref");
    if netcore_pack.is_dir() {
        if let Some(dir) = newest_ref_dir(&netcore_pack, &expected_tfm) {
            let dlls = dll_files(&dir);
            if !dlls.is_empty() {
                return Some((expected_tfm, dlls));
            }
        }
    }
    None
}

fn newest_ref_dir(pack_root: &Path, tfm: &str) -> Option<PathBuf> {
    let mut versions: Vec<PathBuf> = list_dirs(pack_root);
    versions.sort_by(|a, b| {
        parse_pack_version(&b.to_string_lossy())
            .cmp(&parse_pack_version(&a.to_string_lossy()))
            .then_with(|| {
                b.to_string_lossy()
                    .to_lowercase()
                    .cmp(&a.to_string_lossy().to_lowercase())
            })
    });
    versions
        .into_iter()
        .map(|version_dir| version_dir.join("ref").join(tfm))
        .find(|dir| dir.is_dir())
}

fn list_dirs(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(entries) = std::fs::read_dir(root) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                out.push(path);
            }
        }
    }
    out
}

fn dll_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().is_some_and(|ext| ext == "dll") {
                out.push(path);
            }
        }
    }
    out.sort();
    out
}

/// A resolved SDK reference pack (C# `List<MetadataReference>` +
/// target-framework string, kept as paths — see module docs).
#[derive(Clone, Debug)]
pub struct SdkReferencePack {
    pub target_framework: String,
    pub dll_paths: Vec<PathBuf>,
}

impl SdkReferencePack {
    /// C# `GetTargetFrameworkReferences` first half + fallback: the
    /// caller-supplied pack, or the `TRUSTED_PLATFORM_ASSEMBLIES`
    /// platform references (`ExportAccessWidening.PlatformReferences`).
    pub fn target_framework_references(
        sdk_pack: Option<SdkReferencePack>,
        platform_tpa_paths: &[String],
    ) -> SdkReferencePack {
        if let Some(pack) = sdk_pack {
            if !pack.dll_paths.is_empty() {
                return pack;
            }
        }
        SdkReferencePack {
            target_framework: "netstandard2.1".to_string(),
            dll_paths: platform_tpa_paths.iter().map(PathBuf::from).collect(),
        }
    }

    /// C# `DiskStubTargetFramework` (via `TryLoadSdkReferencePack` out
    /// `tfm`, defaulting `"netstandard2.1"`).
    pub fn disk_stub_target_framework(sdk_pack: &Option<SdkReferencePack>) -> String {
        match sdk_pack {
            Some(pack) => pack.target_framework.clone(),
            None => "netstandard2.1".to_string(),
        }
    }
}

// ---------------------------------------------------------------------------
// Member formatting for synthesized stub members (C#
// FormatOverrideMethod / FormatOverrideProperty /
// FormatExplicitInterfaceMethod / FormatExplicitInterfaceProperty /
// FormatStubParameter / OperatorSymbolForName / FormatAccessibility /
// FormatOverrideConstraints).
// ---------------------------------------------------------------------------

/// C# `FormatAccessibility`.
pub fn format_accessibility(
    accessibility: crate::export_access_widening::Accessibility,
) -> Option<&'static str> {
    use crate::export_access_widening::Accessibility;
    match accessibility {
        Accessibility::Public => Some("public"),
        Accessibility::Protected => Some("protected"),
        Accessibility::Internal => Some("internal"),
        Accessibility::ProtectedOrInternal => Some("protected internal"),
        Accessibility::ProtectedAndInternal => Some("private protected"),
        _ => None,
    }
}

/// Ref-kind prefix (`ref ` / `ref readonly ` / `out ` / `in ` / `params `).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StubRefKind {
    None,
    Ref,
    RefReadOnly,
    Out,
    In,
    RefReadOnlyParameter,
    Params,
}

/// A stub parameter fact (C# `IParameterSymbol` reader subset).
#[derive(Clone, Debug)]
pub struct StubParameter {
    pub ref_kind: StubRefKind,
    pub type_text: String,
    pub name: String,
}

/// C# `FormatStubParameter`.
pub fn format_stub_parameter(parameter: &StubParameter) -> String {
    let prefix = match parameter.ref_kind {
        StubRefKind::Ref => "ref ",
        StubRefKind::Out => "out ",
        StubRefKind::In => "in ",
        StubRefKind::RefReadOnlyParameter => "ref readonly ",
        StubRefKind::Params => "params ",
        StubRefKind::None | StubRefKind::RefReadOnly => "",
    };
    format!(
        "{}{} {}",
        prefix,
        parameter.type_text,
        escape_ident(&parameter.name)
    )
}

/// C# `OperatorSymbolForName(metadataName)`.
pub fn operator_symbol_for_name(metadata_name: &str) -> Option<&'static str> {
    match metadata_name {
        "op_Addition" => Some("+"),
        "op_CheckedAddition" => Some("checked +"),
        "op_Subtraction" => Some("-"),
        "op_CheckedSubtraction" => Some("checked -"),
        "op_Multiply" => Some("*"),
        "op_CheckedMultiply" => Some("checked *"),
        "op_Division" => Some("/"),
        "op_CheckedDivision" => Some("checked /"),
        "op_Modulus" => Some("%"),
        "op_UnaryNegation" => Some("-"),
        "op_CheckedUnaryNegation" => Some("checked -"),
        "op_UnaryPlus" => Some("+"),
        "op_Increment" => Some("++"),
        "op_CheckedIncrement" => Some("checked ++"),
        "op_Decrement" => Some("--"),
        "op_CheckedDecrement" => Some("checked --"),
        "op_LogicalNot" => Some("!"),
        "op_OnesComplement" => Some("~"),
        "op_BitwiseAnd" => Some("&"),
        "op_BitwiseOr" => Some("|"),
        "op_ExclusiveOr" => Some("^"),
        "op_LeftShift" => Some("<<"),
        "op_RightShift" => Some(">>"),
        "op_UnsignedRightShift" => Some(">>>"),
        "op_Equality" => Some("=="),
        "op_Inequality" => Some("!="),
        "op_LessThan" => Some("<"),
        "op_GreaterThan" => Some(">"),
        "op_LessThanOrEqual" => Some("<="),
        "op_GreaterThanOrEqual" => Some(">="),
        "op_True" => Some("true"),
        "op_False" => Some("false"),
        _ => None,
    }
}

/// A stub method fact (C# `IMethodSymbol` reader subset).
#[derive(Clone, Debug)]
pub struct StubMethod {
    pub name: String,
    pub is_static: bool,
    pub returns_void: bool,
    pub return_ref_prefix: &'static str,
    pub return_type_text: String,
    pub type_parameter_names: Vec<String>,
    pub parameters: Vec<StubParameter>,
    pub returns_by_ref: bool,
    /// `(name, has_value_constraint, has_reference_constraint)` —
    /// C# `FormatOverrideConstraints` only emits struct/class clauses.
    pub constraints: Vec<(String, bool, bool)>,
    pub is_conversion: bool,
    pub is_user_defined_operator: bool,
    pub is_checked_conversion: bool,
}

impl StubMethod {
    fn body(&self) -> &'static str {
        if self.returns_by_ref {
            "{ throw null; }"
        } else {
            "=> throw null;"
        }
    }
}

/// C# `FormatOverrideConstraints` (struct/class clauses only).
pub fn format_override_constraints(constraints: &[(String, bool, bool)]) -> String {
    let mut out = String::new();
    for (name, has_value, has_reference) in constraints {
        let escaped = escape_ident(name);
        if *has_value {
            out.push_str(&format!(" where {escaped} : struct"));
        } else if *has_reference {
            out.push_str(&format!(" where {escaped} : class"));
        }
    }
    out
}

fn format_type_params(names: &[String]) -> String {
    if names.is_empty() {
        String::new()
    } else {
        format!(
            "<{}>",
            names
                .iter()
                .map(|n| escape_ident(n))
                .collect::<Vec<_>>()
                .join(", ")
        )
    }
}

fn format_parameters(parameters: &[StubParameter]) -> String {
    parameters
        .iter()
        .map(format_stub_parameter)
        .collect::<Vec<_>>()
        .join(", ")
}

/// C# `FormatOverrideMethod(access, method)`.
pub fn format_override_method(access: &str, method: &StubMethod) -> String {
    let ret_text = if method.returns_void {
        "void".to_string()
    } else {
        format!("{}{}", method.return_ref_prefix, method.return_type_text)
    };
    let type_params = format_type_params(&method.type_parameter_names);
    let parms = format_parameters(&method.parameters);
    let constraints = format_override_constraints(&method.constraints);
    format!(
        "{access} override {ret} {name}{type_params}({parms}){constraints} {body}",
        ret = ret_text,
        name = escape_ident(&method.name),
        body = method.body(),
    )
}

/// A stub property fact (C# `IPropertySymbol` reader subset).
#[derive(Clone, Debug)]
pub struct StubProperty {
    pub name: String,
    pub is_static: bool,
    pub is_indexer: bool,
    pub return_ref_prefix: &'static str,
    pub type_text: String,
    pub has_getter: bool,
    pub has_setter: bool,
    pub setter_is_init_only: bool,
    pub getter_returns_by_ref: bool,
    pub property_returns_by_ref: bool,
    pub parameters: Vec<StubParameter>,
}

fn format_property_accessors(prop: &StubProperty) -> String {
    let mut accessors: Vec<&str> = Vec::new();
    if prop.has_getter {
        accessors.push(
            if prop.getter_returns_by_ref || prop.property_returns_by_ref {
                "get { throw null; }"
            } else {
                "get => throw null;"
            },
        );
    }
    if prop.has_setter {
        accessors.push(if prop.setter_is_init_only {
            "init { }"
        } else {
            "set { }"
        });
    }
    format!("{{ {} }}", accessors.join(" "))
}

/// C# `FormatOverrideProperty(access, prop)`.
pub fn format_override_property(access: &str, prop: &StubProperty) -> String {
    let type_text = format!("{}{}", prop.return_ref_prefix, prop.type_text);
    let accessor_body = format_property_accessors(prop);
    if prop.is_indexer {
        let parms = format_parameters(&prop.parameters);
        format!("{access} override {type_text} this[{parms}] {accessor_body}")
    } else {
        format!(
            "{access} override {type_text} {} {accessor_body}",
            escape_ident(&prop.name)
        )
    }
}

/// C# `FormatExplicitInterfaceMethod(ifaceText, method)`.
pub fn format_explicit_interface_method(iface_text: &str, method: &StubMethod) -> Option<String> {
    let static_prefix = if method.is_static { "static " } else { "" };
    let parms = format_parameters(&method.parameters);
    let body = method.body();
    if method.is_conversion {
        let kind = if method.name == "op_Implicit" {
            "implicit"
        } else {
            "explicit"
        };
        let checked_word = if method.is_checked_conversion {
            "checked "
        } else {
            ""
        };
        return Some(format!(
            "{static_prefix}{kind} operator {iface_text}.{checked_word}{}({parms}) {body}",
            method.return_type_text
        ));
    }
    if method.is_user_defined_operator {
        let op_token = operator_symbol_for_name(&method.name)?;
        return Some(format!(
            "{static_prefix}{} operator {iface_text}.{op_token}({parms}) {body}",
            method.return_type_text
        ));
    }
    let ret_text = if method.returns_void {
        "void".to_string()
    } else {
        format!("{}{}", method.return_ref_prefix, method.return_type_text)
    };
    let type_params = format_type_params(&method.type_parameter_names);
    let constraints = format_override_constraints(&method.constraints);
    Some(format!(
        "{static_prefix}{ret_text} {iface_text}.{}{type_params}({parms}){constraints} {body}",
        escape_ident(&method.name)
    ))
}

/// C# `FormatExplicitInterfaceProperty(ifaceText, prop)`.
pub fn format_explicit_interface_property(iface_text: &str, prop: &StubProperty) -> String {
    let static_prefix = if prop.is_static { "static " } else { "" };
    let type_text = format!("{}{}", prop.return_ref_prefix, prop.type_text);
    let accessor_body = format_property_accessors(prop);
    if prop.is_indexer {
        let parms = format_parameters(&prop.parameters);
        format!("{static_prefix}{type_text} {iface_text}.this[{parms}] {accessor_body}")
    } else {
        format!(
            "{static_prefix}{type_text} {iface_text}.{} {accessor_body}",
            escape_ident(&prop.name)
        )
    }
}

// ---------------------------------------------------------------------------
// SynthesizeMissingAbstractMembers / SynthesizeMissingInterfaceMembers /
// FindUnimplementedInterfaces over caller-supplied symbol facts.
// ---------------------------------------------------------------------------

/// A stub type symbol fact (C# `INamedTypeSymbol` reader subset).
#[derive(Clone, Debug)]
pub struct StubTypeSymbol {
    pub key: String,
    pub display_text: String,
    /// Base-type chain keys, innermost first.
    pub base_chain: Vec<String>,
}

/// A member fact for the synthesis scans (C# `ISymbol` reader subset).
#[derive(Clone, Debug)]
pub struct StubMemberSymbol {
    pub key: String,
    pub name: String,
    pub kind: StubMemberKind,
    /// `IMethodSymbol.MethodKind` names relevant to the required-member
    /// test (`Ordinary`/`UserDefinedOperator`/`Conversion`).
    pub method_kind_is_ordinary_or_operator_or_conversion: bool,
    pub declared_accessibility: crate::export_access_widening::Accessibility,
    pub is_abstract: bool,
    pub is_static: bool,
    pub is_override: bool,
    pub is_implicitly_declared: bool,
    /// Overridden member key (method/property/event override chains).
    pub overridden_key: Option<String>,
    pub method: Option<StubMethod>,
    pub property: Option<StubProperty>,
    /// Event type text + name (for synthesized event bodies).
    pub event_type_text: Option<String>,
    pub event_name: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StubMemberKind {
    Method,
    Property,
    Event,
    Other,
}

/// C# `IsRequiredInterfaceMember`.
pub fn is_required_interface_member(member: &StubMemberSymbol) -> bool {
    if member.is_implicitly_declared {
        return false;
    }
    match member.kind {
        StubMemberKind::Method => {
            member.is_abstract && member.method_kind_is_ordinary_or_operator_or_conversion
        }
        StubMemberKind::Property | StubMemberKind::Event => member.is_abstract,
        StubMemberKind::Other => false,
    }
}

/// Overridden chain closure (C# walks `o = o.OverriddenMethod`).
fn overridden_closure(all: &[StubMemberSymbol], start_key: &str) -> Vec<String> {
    let by_key: HashMap<&str, &StubMemberSymbol> =
        all.iter().map(|s| (s.key.as_str(), s)).collect();
    let mut out = Vec::new();
    let mut current = by_key.get(start_key).and_then(|s| s.overridden_key.clone());
    let mut guard = 0usize;
    while let Some(key) = current {
        guard += 1;
        if guard > all.len() + 1 {
            break;
        }
        out.push(key.clone());
        current = by_key
            .get(key.as_str())
            .and_then(|s| s.overridden_key.clone());
    }
    out
}

/// C# `SynthesizeMissingAbstractMembers(typeSymbol)` over fact tables:
/// `own_members` are the type's own members; `base_chain_members` are
/// `(base_type_key, members)` pairs walking `BaseType`.
pub fn synthesize_missing_abstract_members(
    own_members: &[StubMemberSymbol],
    base_chain_members: &[(String, Vec<StubMemberSymbol>)],
) -> Vec<String> {
    let mut all: Vec<StubMemberSymbol> = own_members.to_vec();
    for (_, members) in base_chain_members {
        all.extend(members.iter().cloned());
    }
    let mut overridden: HashSet<String> = HashSet::new();
    for member in own_members {
        if member.is_override {
            for key in overridden_closure(&all, &member.key) {
                overridden.insert(key);
            }
        }
    }
    let mut emitted: HashSet<String> = HashSet::new();
    let mut out: Vec<String> = Vec::new();
    for (_, base_members) in base_chain_members {
        for member in base_members {
            if !member.is_abstract || member.is_static || overridden.contains(&member.key) {
                continue;
            }
            let Some(access) = format_accessibility(member.declared_accessibility) else {
                continue;
            };
            let decl_text = match member.kind {
                StubMemberKind::Method => member
                    .method
                    .as_ref()
                    .map(|method| format_override_method(access, method)),
                StubMemberKind::Property => member
                    .property
                    .as_ref()
                    .map(|prop| format_override_property(access, prop)),
                StubMemberKind::Event => Some(format!(
                    "{access} override event {} {} {{ add {{ }} remove {{ }} }}",
                    member.event_type_text.as_deref().unwrap_or(""),
                    escape_ident(&member.event_name)
                )),
                StubMemberKind::Other => None,
            };
            let Some(decl_text) = decl_text else { continue };
            if !emitted.insert(decl_text.clone()) {
                continue;
            }
            if parse_member_declaration_ok(&decl_text) {
                out.push(decl_text);
            }
        }
    }
    out
}

/// One interface's member facts (C# `INamedTypeSymbol.AllInterfaces`).
#[derive(Clone, Debug)]
pub struct StubInterfaceFacts {
    pub key: String,
    pub display_text: String,
    pub is_interface: bool,
    pub members: Vec<StubInterfaceMemberFacts>,
}

/// C# `FindImplementationForInterfaceMember(...) is null` fact.
#[derive(Clone, Debug)]
pub struct StubInterfaceMemberFacts {
    pub symbol: StubMemberSymbol,
    pub has_implementation: bool,
}

/// C# `FindUnimplementedInterfaces(typeSymbol)`.
pub fn find_unimplemented_interfaces(interfaces: &[StubInterfaceFacts]) -> Vec<String> {
    let mut out = Vec::new();
    for iface in interfaces {
        if iface
            .members
            .iter()
            .any(|m| is_required_interface_member(&m.symbol) && !m.has_implementation)
        {
            out.push(iface.key.clone());
        }
    }
    out
}

/// C# `SynthesizeMissingInterfaceMembers(typeSymbol)`.
pub fn synthesize_missing_interface_members(interfaces: &[StubInterfaceFacts]) -> Vec<String> {
    let mut emitted: HashSet<String> = HashSet::new();
    let mut out: Vec<String> = Vec::new();
    for iface in interfaces {
        if !iface.is_interface {
            continue;
        }
        let iface_text = &iface.display_text;
        for member in &iface.members {
            if !is_required_interface_member(&member.symbol) || member.has_implementation {
                continue;
            }
            let decl_text = match member.symbol.kind {
                StubMemberKind::Method => member
                    .symbol
                    .method
                    .as_ref()
                    .and_then(|method| format_explicit_interface_method(iface_text, method)),
                StubMemberKind::Property => member
                    .symbol
                    .property
                    .as_ref()
                    .map(|prop| format_explicit_interface_property(iface_text, prop)),
                StubMemberKind::Event => Some(format!(
                    "{}event {} {}.{} {{ add {{ }} remove {{ }} }}",
                    if member.symbol.is_static {
                        "static "
                    } else {
                        ""
                    },
                    member.symbol.event_type_text.as_deref().unwrap_or(""),
                    iface_text,
                    escape_ident(&member.symbol.event_name)
                )),
                StubMemberKind::Other => None,
            };
            let Some(decl_text) = decl_text else { continue };
            if !emitted.insert(decl_text.clone()) {
                continue;
            }
            if parse_member_declaration_ok(&decl_text) {
                out.push(decl_text);
            }
        }
    }
    out
}

/// C# `SyntaxFactory.ParseMemberDeclaration(declText) is { } parsed
/// && !parsed.ContainsDiagnostics` — token approximation: the text
/// lexes to a non-empty token stream with balanced delimiters.
pub fn parse_member_declaration_ok(text: &str) -> bool {
    let stream = token_stream_from_text(text);
    let mut depth_paren = 0i32;
    let mut depth_brace = 0i32;
    let mut depth_bracket = 0i32;
    for token in &stream.tokens {
        match token.text.as_str() {
            "(" => depth_paren += 1,
            ")" => depth_paren -= 1,
            "{" => depth_brace += 1,
            "}" => depth_brace -= 1,
            "[" => depth_bracket += 1,
            "]" => depth_bracket -= 1,
            _ => {}
        }
        if depth_paren < 0 || depth_brace < 0 || depth_bracket < 0 {
            return false;
        }
    }
    depth_paren == 0 && depth_brace == 0 && depth_bracket == 0 && !stream.tokens.is_empty()
}

// ---------------------------------------------------------------------------
// SanitizeAndEmitStubAssembly decision tree over descriptors.
// ---------------------------------------------------------------------------

/// One emit diagnostic (C# `Diagnostic` subset: id + tree path + span).
#[derive(Clone, Debug)]
pub struct StubEmitDiagnostic {
    pub id: String,
    pub is_error: bool,
    pub tree_path: String,
    /// Diagnostic span as token indices in the tree's token stream.
    pub span_start: usize,
    pub span_end: usize,
}

/// One planned repair (C# `replacements[node]` / `toDrop`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StubRepair {
    /// CS0534: synthesize missing abstract overrides (first attempt),
    /// else mark the class abstract.
    SynthesizeAbstractOverrides,
    MarkClassAbstract,
    /// CS0273: strip accessor modifiers.
    StripAccessorModifiers,
    /// CS0535/CS0738: synthesize missing interface members; else remove
    /// the unimplemented interfaces from the base list.
    SynthesizeInterfaceMembers,
    RemoveUnimplementedInterfaces,
    /// CS0540: delete the explicit interface member.
    DeleteMember,
    /// CS0115/CS0506: strip `override` (and `sealed`).
    StripOverride,
    /// CS0507: align access modifiers to the overridden member.
    AlignAccessToOverridden,
    /// CS0579: delete the duplicate attribute (list or single).
    DeleteAttributeList,
    DeleteSingleAttribute,
    /// Legacy/non-public stub: drop the whole tree.
    DropTree,
    /// Public type's single bad member: delete that member.
    DeleteBadMember,
    /// Bad constraint clause: delete it.
    DeleteConstraint,
    /// attempt ≥ 8 with no other repair: drop the tree.
    DropTreeLate,
}

/// Facts about one emit diagnostic's location the C# reads off the
/// semantic model / tree before choosing a repair (sidecar-supplied).
#[derive(Clone, Debug, Default)]
pub struct StubDiagnosticFacts {
    /// CS0534: class at the span is not already abstract/static.
    pub class_is_repairable: bool,
    pub can_synthesize_abstract: bool,
    /// CS0273: accessor at the span has modifiers.
    pub accessor_has_modifiers: bool,
    /// CS0535/CS0738: type declaration at the span is class/struct.
    pub type_is_class_or_struct: bool,
    pub can_synthesize_interface: bool,
    pub has_unimplemented_interfaces: bool,
    /// CS0579: duplicate attribute list has exactly one attribute.
    pub attribute_list_single: bool,
    /// Legacy framework stub path (`System.`/`Mono.`/`Microsoft.Win32.`
    /// prefix) or top declaration lacks `public`.
    pub is_legacy_or_non_public: bool,
    /// A non-type member declaration contains the span.
    pub has_bad_member: bool,
    /// A type-parameter constraint clause contains the span.
    pub has_bad_constraint: bool,
    /// Current emit attempt (C# loop counter; drop at ≥ 8).
    pub attempt: u32,
}

/// C# `SanitizeAndEmitStubAssembly` per-error decision (the
/// `if (error.Id == ...)` cascade + trailing fallbacks, in C# order:
/// CS0534 → CS0273 → CS0535/CS0738 → CS0540 → CS0115/CS0506 → CS0507 →
/// CS0579 → legacy/non-public drop → bad-member delete → bad-constraint
/// delete → attempt≥8 drop).
pub fn classify_stub_repair(id: &str, facts: &StubDiagnosticFacts) -> Option<StubRepair> {
    match id {
        "CS0534" if facts.class_is_repairable => Some(if facts.can_synthesize_abstract {
            StubRepair::SynthesizeAbstractOverrides
        } else {
            StubRepair::MarkClassAbstract
        }),
        "CS0273" if facts.accessor_has_modifiers => Some(StubRepair::StripAccessorModifiers),
        "CS0535" | "CS0738" if facts.type_is_class_or_struct => {
            if facts.can_synthesize_interface {
                Some(StubRepair::SynthesizeInterfaceMembers)
            } else if facts.has_unimplemented_interfaces {
                Some(StubRepair::RemoveUnimplementedInterfaces)
            } else {
                None
            }
        }
        "CS0540" => Some(StubRepair::DeleteMember),
        "CS0115" | "CS0506" => Some(StubRepair::StripOverride),
        "CS0507" => Some(StubRepair::AlignAccessToOverridden),
        "CS0579" => Some(if facts.attribute_list_single {
            StubRepair::DeleteAttributeList
        } else {
            StubRepair::DeleteSingleAttribute
        }),
        _ => {
            if facts.is_legacy_or_non_public {
                Some(StubRepair::DropTree)
            } else if facts.has_bad_member {
                Some(StubRepair::DeleteBadMember)
            } else if facts.has_bad_constraint {
                Some(StubRepair::DeleteConstraint)
            } else if facts.attempt >= 8 {
                Some(StubRepair::DropTreeLate)
            } else {
                None
            }
        }
    }
}

/// C# `SanitizeAndEmitStubAssembly` loop bound (`attempt < 24`).
pub const MAX_EMIT_ATTEMPTS: u32 = 24;

/// C# legacy-framework stub path test (used by the trailing drop rule).
pub fn is_legacy_framework_stub_path(path: &str) -> bool {
    path.starts_with("System.") || path.starts_with("Mono.") || path.starts_with("Microsoft.Win32.")
}

// ---------------------------------------------------------------------------
// SelectiveStubVisibilityRewriter (SelectiveWidening partial file).
// ---------------------------------------------------------------------------

/// Member-shape facts the selective rewriter reads off the stub
/// declaration (C# `ISymbol` + syntax reads, sidecar-supplied).
#[derive(Clone, Debug, Default)]
pub struct SelectiveMemberFacts {
    /// Owning type metadata key (`TargetSymbolCatalog.MetadataKey`).
    pub owner_key: String,
    pub member_name: String,
    pub declared_public: bool,
    pub is_override: bool,
    pub is_explicit_interface: bool,
    pub is_static: bool,
    /// Field: `IsReadOnly`.
    pub is_readonly: bool,
    /// Property: has a `set` accessor.
    pub has_setter: bool,
    /// Struct: `readonly` modifier present.
    pub struct_is_readonly: bool,
}

/// The C# `SelectiveStubVisibilityRewriter` decision core: given a stub
/// declaration's facts and a [`StubVisibilityPlan`], whether (and how)
/// to widen it — the `Visit*` bodies as pure decisions. The token edits
/// themselves are [`make_public_stream`] and friends.
#[derive(Clone, Debug, Default)]
pub struct SelectiveStubVisibilityRewriter {
    pub modified_count: usize,
}

impl SelectiveStubVisibilityRewriter {
    pub fn new() -> Self {
        Self::default()
    }

    /// `VisitFieldDeclaration` decisions: `(should_public,
    /// should_drop_readonly)`.
    pub fn field_decisions(
        &mut self,
        plan: &StubVisibilityPlan,
        fields: &[SelectiveMemberFacts],
    ) -> (bool, bool) {
        let mut should_public = false;
        let mut should_drop_readonly = false;
        for field in fields {
            let key = (field.owner_key.clone(), field.member_name.clone());
            if !field.declared_public && plan.members_to_public.contains(&key) {
                should_public = true;
            }
            if field.is_readonly && plan.fields_to_remove_readonly.contains(&key) {
                should_drop_readonly = true;
            }
        }
        if should_public {
            self.modified_count += 1;
        }
        if should_drop_readonly {
            self.modified_count += 1;
        }
        (should_public, should_drop_readonly)
    }

    /// `VisitMethodDeclaration` decision (explicit-interface skipped).
    pub fn method_should_public(
        &mut self,
        plan: &StubVisibilityPlan,
        facts: &SelectiveMemberFacts,
    ) -> bool {
        if facts.is_explicit_interface {
            return false;
        }
        let key = (facts.owner_key.clone(), facts.member_name.clone());
        if !facts.is_override && !facts.declared_public && plan.members_to_public.contains(&key) {
            self.modified_count += 1;
            return true;
        }
        false
    }

    /// `VisitConstructorDeclaration` decision (static skipped; `.ctor` key).
    pub fn ctor_should_public(
        &mut self,
        plan: &StubVisibilityPlan,
        facts: &SelectiveMemberFacts,
    ) -> bool {
        if facts.is_static {
            return false;
        }
        let key = (facts.owner_key.clone(), ".ctor".to_string());
        if !facts.declared_public && plan.members_to_public.contains(&key) {
            self.modified_count += 1;
            return true;
        }
        false
    }

    /// `VisitPropertyDeclaration` widen parts:
    /// `(make_public, strip_get, strip_set, add_setter)`.
    pub fn property_decisions(
        &mut self,
        plan: &StubVisibilityPlan,
        facts: &SelectiveMemberFacts,
    ) -> (bool, bool, bool, bool) {
        let mut make_public = false;
        let key = (facts.owner_key.clone(), facts.member_name.clone());
        if !facts.is_explicit_interface
            && !facts.is_override
            && !facts.declared_public
            && plan.members_to_public.contains(&key)
        {
            make_public = true;
            self.modified_count += 1;
        }
        let widen_get =
            plan.accessors_to_widen
                .contains(&(key.0.clone(), key.1.clone(), true, false))
                || plan
                    .accessors_to_widen
                    .contains(&(key.0.clone(), key.1.clone(), true, true));
        let widen_set =
            plan.accessors_to_widen
                .contains(&(key.0.clone(), key.1.clone(), false, true))
                || plan
                    .accessors_to_widen
                    .contains(&(key.0.clone(), key.1.clone(), true, true));
        let add_setter = plan.properties_to_add_setter.contains(&key) && !facts.has_setter;
        if add_setter {
            self.modified_count += 1;
        }
        (make_public, widen_get, widen_set, add_setter)
    }

    /// `VisitEventFieldDeclaration` decision.
    pub fn event_should_public(
        &mut self,
        plan: &StubVisibilityPlan,
        facts: &SelectiveMemberFacts,
    ) -> bool {
        if facts.is_explicit_interface {
            return false;
        }
        let key = (facts.owner_key.clone(), facts.member_name.clone());
        if !facts.is_override && !facts.declared_public && plan.members_to_public.contains(&key) {
            self.modified_count += 1;
            return true;
        }
        false
    }

    /// `RewriteTypeDeclaration` decision.
    pub fn type_should_public(
        &mut self,
        plan: &StubVisibilityPlan,
        type_key: &str,
        declared_public: bool,
    ) -> bool {
        if !declared_public && plan.types_to_public.contains(type_key) {
            self.modified_count += 1;
            return true;
        }
        false
    }

    /// `VisitStructDeclaration` readonly-strip decision.
    pub fn struct_should_drop_readonly(
        &mut self,
        plan: &StubVisibilityPlan,
        type_key: &str,
        struct_is_readonly: bool,
    ) -> bool {
        if struct_is_readonly && plan.structs_to_remove_readonly.contains(type_key) {
            self.modified_count += 1;
            return true;
        }
        false
    }
}

/// C# `MakePublic(member)`: strip private/protected/internal/public
/// from the modifier run, prepend a single `public`, keep everything
/// else (leading trivia carried — unobservable after normalization).
pub fn make_public_stream(stream: &TokenStream) -> TokenStream {
    let run = modifier_run(&stream.tokens);
    let modifiers: Vec<String> = stream.tokens[..run]
        .iter()
        .map(|t| t.text.clone())
        .collect();
    let mut out: Vec<khymics_cst::Token> = vec![khymics_cst::Token::new("public")];
    for modifier in &modifiers {
        if !matches!(
            modifier.as_str(),
            "private" | "protected" | "internal" | "public"
        ) {
            out.push(khymics_cst::Token::new(modifier.clone()));
        }
    }
    out.extend(stream.tokens[run..].iter().cloned());
    TokenStream { tokens: out }
}

/// Strips `readonly` from the modifier run (C# struct/field readonly
/// removal).
pub fn strip_readonly_stream(stream: &TokenStream) -> TokenStream {
    let run = modifier_run(&stream.tokens);
    let mut out: Vec<khymics_cst::Token> = stream.tokens[..run]
        .iter()
        .filter(|t| t.text != "readonly")
        .cloned()
        .collect();
    out.extend(stream.tokens[run..].iter().cloned());
    TokenStream { tokens: out }
}

/// Strips all modifiers from an accessor token span (C# `acc.WithModifiers(default)`).
pub fn strip_accessor_modifiers_stream(stream: &TokenStream) -> TokenStream {
    let run = modifier_run(&stream.tokens);
    TokenStream {
        tokens: stream.tokens[run..].to_vec(),
    }
}

/// Relevant top-level names for the `RewriteStubsForPlan` fast filter
/// (C# file-path prefilter): top-level segment of every planned type
/// key (`key[..'+']`).
pub fn relevant_top_level_names(plan: &StubVisibilityPlan) -> HashSet<String> {
    let mut keys: HashSet<String> = HashSet::new();
    keys.extend(plan.types_to_public.iter().cloned());
    for (t, _) in &plan.members_to_public {
        keys.insert(t.clone());
    }
    for (t, _, _, _) in &plan.accessors_to_widen {
        keys.insert(t.clone());
    }
    for (t, _) in &plan.fields_to_remove_readonly {
        keys.insert(t.clone());
    }
    for (t, _) in &plan.properties_to_add_setter {
        keys.insert(t.clone());
    }
    for t in &plan.structs_to_remove_readonly {
        keys.insert(t.clone());
    }
    let mut names = HashSet::new();
    for key in &keys {
        match key.find('+') {
            Some(plus) => {
                names.insert(key[..plus].to_string());
            }
            None => {
                names.insert(key.clone());
            }
        }
    }
    names
}

// ---------------------------------------------------------------------------
// BuildSessionCore partition (pure decision half) + session object.
// ---------------------------------------------------------------------------

/// Why a type is skipped by `BuildSessionCore` (returns `Some` reason).
pub fn stub_skip_reason<'a>(
    type_: &MetadataTypeMembers,
    exported: bool,
    exclude_peer_exported: bool,
    framework: bool,
    is_friend_image: bool,
    platform_has_type: bool,
    declaring_types: &HashMap<i32, i32>,
) -> Option<&'static str> {
    if declaring_types.contains_key(&type_.index) {
        return Some("nested");
    }
    if exported {
        return Some("exported");
    }
    if exclude_peer_exported {
        return Some("peer-exported");
    }
    if type_.name.starts_with('<') {
        return Some("compiler-generated-name");
    }
    if COMPILER_EMBEDDED_ATTRIBUTE_FULL_NAMES.contains(&type_.full_name().as_str()) {
        return Some("compiler-embedded-attribute");
    }
    // 非友元的基础类库程序集（mscorlib / System.* / Mono.*）里的非 public 内部类型
    // 在用户代码里绝无可能被直接引用，且会因内部依赖类型引发 CS0122 阻断桩程序集发射。
    const TYPE_VISIBILITY_MASK: u32 = 0x07;
    const TYPE_PUBLIC: u32 = 0x01;
    if framework && !is_friend_image && (type_.flags & TYPE_VISIBILITY_MASK) != TYPE_PUBLIC {
        return Some("non-public-framework-type");
    }
    if (framework || is_system_polyfill_name(&type_.full_name())) && platform_has_type {
        return Some("platform-provided");
    }
    None
}

/// Friend image indices (C# `BuildSessionCore` caller side):
/// images whose `friendAssemblies` grant the exported assembly.
pub fn friend_image_indices(
    friend_assemblies: Option<&HashMap<i32, HashSet<String>>>,
    exported_assembly: Option<&str>,
) -> Option<HashSet<i32>> {
    let (friends, exported) = (friend_assemblies?, exported_assembly?);
    Some(
        friends
            .iter()
            .filter(|(_, set)| friend_assemblies_grants(set, exported))
            .map(|(index, _)| *index)
            .collect(),
    )
}

/// Image stem set for shared-stub friend matching (C#:
/// `exportedImageNames.Select(Path.GetFileNameWithoutExtension)`).
pub fn image_stems(image_names: &[String]) -> Vec<String> {
    image_names
        .iter()
        .filter_map(|name| {
            Path::new(name)
                .file_stem()
                .map(|stem| stem.to_string_lossy().into_owned())
                .filter(|stem| !stem.is_empty())
        })
        .collect()
}

/// The `StubAssemblySession` (SelectiveWidening partial): holds the
/// stub trees and target-framework references, owns the selective
/// widening rounds' bookkeeping. The Roslyn compilation fields stay
/// with the sidecar — see module docs.
#[derive(Clone, Debug)]
pub struct StubAssemblySession {
    /// Target-framework reference dll paths (C# `_targetFrameworkReferences`
    /// as `MetadataReference`s; here paths).
    pub target_framework_reference_paths: Vec<PathBuf>,
    /// Stub trees by file path (C# `_stubsCompilation.SyntaxTrees`).
    pub stub_trees: Vec<StubTree>,
    pub stub_dll_output_path: Option<String>,
    pub emitted_to_disk: bool,
    pub include_stub_reference: bool,
}

impl StubAssemblySession {
    pub fn new(
        target_framework_reference_paths: Vec<PathBuf>,
        stub_trees: Vec<StubTree>,
        stub_dll_output_path: Option<String>,
        emitted_to_disk: bool,
        include_stub_reference: bool,
    ) -> Self {
        Self {
            target_framework_reference_paths,
            stub_trees,
            stub_dll_output_path,
            emitted_to_disk,
            include_stub_reference,
        }
    }

    /// C# `References` count without the stub reference itself
    /// (the stub `MetadataReference` is the sidecar's emit product).
    pub fn reference_count(&self) -> usize {
        self.target_framework_reference_paths.len()
            + if self.include_stub_reference { 1 } else { 0 }
    }

    /// C# `ApplySelectiveVisibilityWidening`: three rounds of
    /// plan → rewrite → re-emit. The probe compilation and
    /// `SanitizeAndEmitStubAssembly` re-emit are sidecar steps,
    /// supplied here as two closures: `probe` returns the plan for the
    /// current stub trees (pre-resolved diagnostics), `rewrite` applies
    /// a plan to the trees and returns the modified-declaration count
    /// plus re-emit success.
    pub fn apply_selective_visibility_widening(
        &mut self,
        mut probe: impl FnMut(&[StubTree]) -> StubVisibilityPlan,
        mut rewrite: impl FnMut(&mut Vec<StubTree>, &StubVisibilityPlan) -> (usize, bool),
    ) -> usize {
        if !self.include_stub_reference || self.stub_trees.is_empty() {
            return 0;
        }
        let mut total_widened = 0usize;
        for _round in 0..3 {
            let plan = probe(&self.stub_trees);
            if plan.is_empty() {
                break;
            }
            let (modified, emitted) = rewrite(&mut self.stub_trees, &plan);
            if modified == 0 {
                break;
            }
            total_widened += modified;
            if self.stub_dll_output_path.is_some() {
                self.emitted_to_disk = emitted;
            }
        }
        total_widened
    }
}

/// The `ExportStubReferences` façade (C# `Build`/`BuildAndEmitStubAssembly`/
/// `BuildSharedStubAssembly`/`BuildCompanionsForImage`/`BuildStubSession`/
/// `BuildSharedStubSession`/`GetTargetFrameworkReferences`).
pub struct ExportStubReferences;

impl ExportStubReferences {
    /// C# `CompanionPrefix`.
    pub const COMPANION_PREFIX: &'static str = COMPANION_PREFIX;

    /// C# `IsCompanion(tree)`.
    pub fn is_companion(tree_path: &str) -> bool {
        is_companion_path(tree_path)
    }

    /// C# `GetTargetFrameworkReferences` (SelectiveWidening partial):
    /// SDK pack when present, else platform references.
    pub fn get_target_framework_references(
        sdk_pack: Option<SdkReferencePack>,
        platform_tpa_paths: &[String],
    ) -> SdkReferencePack {
        SdkReferencePack::target_framework_references(sdk_pack, platform_tpa_paths)
    }

    /// C# `DiskStubTargetFramework`.
    pub fn disk_stub_target_framework(sdk_pack: &Option<SdkReferencePack>) -> String {
        SdkReferencePack::disk_stub_target_framework(sdk_pack)
    }
}
