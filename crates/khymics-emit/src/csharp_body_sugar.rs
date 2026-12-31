//! Port of `Khymics.Decompiler/Emit/CSharpBodySugar.cs` — adapted to the
//! `khymics_cst::TokenStream` pipeline.
//!
//! Roslyn mapping: `BlockSyntax` -> `TokenStream`; `Elide(body, …)` and
//! `OmitRedundant(body, …)` become token transforms over the same stream.
//!
//! - `CSharpTypeArgumentElision::elide` is the ported phase 2
//!   (it takes the positional `concrete` slice and the call annotations the
//!   expression emitter recorded while emitting). `apply` takes
//!   `Option<&dyn IMethodSignatureLookup>`; the elision consumes that same
//!   lookup directly (`IMethodSignatureLookup` already carries
//!   `try_get_inference_slots` / `try_get_return_type`).
//! - `CSharpThisQualifier::OmitRedundant` has no standalone Rust port yet;
//!   its decision is reproduced here (the same shape
//!   `csharp_name_shortener` already uses for its closing pass): a
//!   whole-stream, scope-blind declaration scan (`collect_declared_names`,
//!   the name-shortener's token-pattern analogue of `DeclaredNames`),
//!   the outer blocked-name set from `parameters` / the signature lookup,
//!   and the invocation guard (`keep_this_for_invocation` ≙
//!   `HasInstanceMember == false`). Scoping is deliberately wider than
//!   C#'s (every declared name blocks everywhere), which only ever
//!   *keeps* a `this.` the C# would drop — never a wrong drop.

use std::collections::HashSet;

use khymics_core::ir::TypeConstraint;
use khymics_cst::TokenStream;
use khymics_passes::structuring::structured_ast::StructuredMethod;

use super::csharp_names::CSharpNames;
use super::csharp_type_argument_elision::CSharpTypeArgumentElision;
use super::csharp_type_renderer::CSharpTypeRenderer;
use super::method_signature_lookup::IMethodSignatureLookup;

pub struct CSharpBodySugar;

impl CSharpBodySugar {
    /// C# `Apply(BlockSyntax body, StructuredMethod method,
    /// IReadOnlyCollection<string> parameters, IMethodSignatureLookup? signatures)`.
    ///
    /// 顺序不能反：类型实参判定把体里的裸名字当局部看（发射端此时对成员一律写 `this.x` /
    /// `T.x`）；先省 `this.` 的话，裸名字就可能是字段了。
    pub fn apply(
        body: TokenStream,
        method: &StructuredMethod,
        parameters: &[String],
        defaults: Option<&dyn IMethodSignatureLookup>,
        annotations: &[super::csharp_type_argument_elision::CallAnnotation],
    ) -> TokenStream {
        let concrete = Self::concrete_parameter_types(method, parameters);
        let concrete_slice: &[TypeConstraint] = concrete.as_deref().unwrap_or(&[]);
        let body = CSharpTypeArgumentElision::elide(
            body,
            parameters,
            concrete_slice,
            defaults,
            annotations,
        );

        // 形参与泛型形参的声明都在外壳里。泛型形参会先于成员被简单名查找命中；拿不到
        // metadata 的名字表时，泛型上下文里就不知道会不会撞名，保持原样。
        let open_generic = CSharpNames::open_generic_arity_type(&method.method.declaring_type) > 0
            || CSharpNames::open_generic_arity_method(&method.method) > 0;
        if defaults.is_none() && open_generic {
            return body;
        }

        // 与类型同名的成员（`Color Color` 式的属性）收成裸名字后要靠 C# 的 Color Color 规则
        // 才指回成员；体里看不到的类型名也算，一律留 this.。
        let (blocked, keep_this_for_invocation): (HashSet<String>, Option<KeepThis>) =
            match defaults {
                None => (parameters.iter().cloned().collect(), None),
                Some(sig) => {
                    let mut blocked: HashSet<String> = parameters.iter().cloned().collect();
                    blocked.extend(sig.generic_parameter_names().iter().cloned());
                    blocked.extend(sig.type_names().iter().cloned());
                    let declaring = method.method.declaring_type.clone();
                    let keep = KeepThis(declaring);
                    (blocked, Some(keep))
                }
            };
        omit_redundant_this(body, &blocked, defaults, keep_this_for_invocation.as_ref())
    }

    /// C# `internal static Dictionary<string, string?>? ConcreteParameterTypes(…)`.
    ///
    /// The stub contract returns `Vec<TypeConstraint>` positionally
    /// aligned with `parameter_names` (the elision port's `local_types`
    /// consumes positional pairs); the C# map's skip decisions are
    /// applied here *positionally* — a skipped parameter contributes the
    /// `Unknown` marker the elision renders as "no concrete type"
    /// (`object`/`nint`/`nuint` filter). `None` (the whole result)
    /// corresponds to C# `null` (count mismatch) or an all-skipped map.
    /// Callers feeding `csharp_emitter.rs:2158`'s direct `elide` call
    /// must map `None` → `&[]` (rewire note in the port report).
    pub fn concrete_parameter_types(
        method: &StructuredMethod,
        parameter_names: &[String],
    ) -> Option<Vec<TypeConstraint>> {
        let parameters = &method.parameters;
        if parameters.is_empty() || parameter_names.len() != parameters.len() {
            return None;
        }

        let mut out: Vec<TypeConstraint> = Vec::with_capacity(parameters.len());
        let mut any = false;
        for param in parameters.iter() {
            let ty = param_type(param);
            if is_skippable(&ty) {
                out.push(erased_marker());
                continue;
            }
            let rendered = CSharpTypeRenderer::render_name(&ty);
            if rendered == "object" || rendered == "nint" || rendered == "nuint" {
                out.push(erased_marker());
                continue;
            }
            any = true;
            out.push(ty.clone());
        }
        if any { Some(out) } else { None }
    }
}

/// The C# `method.Parameters[index].Type` read: `StructuredMethod`
/// parameters are `SemanticExpression`s carrying their declared type on
/// the node (`ty`), the same field `csharp_emitter` reads.
fn param_type(param: &khymics_core::ir::SemanticExpression) -> TypeConstraint {
    param.ty.clone()
}

/// Positional "no concrete type" marker: renders to `None` in the
/// elision's `local_types` (an `Unknown`-typed parameter).
fn erased_marker() -> TypeConstraint {
    // C# `map[name] = null` slots never render a type; `Unknown` is the
    // elision's own spelling of "untyped" (`outerTypes?.Get(name) ?? null`).
    TypeConstraint::Unknown {
        evidence: khymics_core::evidence::EvidenceSet::new(std::iter::empty()),
    }
}

fn is_skippable(ty: &TypeConstraint) -> bool {
    // C#: `type is Unknown or Conflict or NativePointer or ManagedByRef`
    // then the managed-reference/value unbound-type-parameter arms.
    match ty {
        TypeConstraint::Unknown { .. }
        | TypeConstraint::Conflict { .. }
        | TypeConstraint::NativePointer { .. }
        | TypeConstraint::ManagedByRef { .. } => true,
        TypeConstraint::ManagedReference { ty: None, .. } => true,
        TypeConstraint::ManagedReference { ty: Some(key), .. } => {
            super::csharp_coercion::CSharpCoercion::is_unbound_type_parameter(key)
        }
        TypeConstraint::ManagedValue { ty: key, .. } => {
            super::csharp_coercion::CSharpCoercion::is_unbound_type_parameter(key)
        }
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// `CSharpThisQualifier.OmitRedundant` token analogue
// ---------------------------------------------------------------------------

struct KeepThis(khymics_core::model::TypeKey);

impl KeepThis {
    fn keep(&self, signatures: &dyn IMethodSignatureLookup, name: &str) -> bool {
        // C#: `signatures.HasInstanceMember(method.Method.DeclaringType, name) == false`
        signatures.has_instance_member(&self.0, name) == Some(false)
    }
}

const CONTEXTUAL_NAMES: &[&str] = &[
    "_",
    "value",
    "field",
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

const SYSTEM_OBJECT_METHODS: &[&str] = &[
    "ToString",
    "Equals",
    "GetHashCode",
    "GetType",
    "MemberwiseClone",
];

fn value_text(text: &str) -> &str {
    text.strip_prefix('@').unwrap_or(text)
}

fn is_identifier_text(text: &str) -> bool {
    let text = value_text(text);
    let mut chars = text.chars();
    match chars.next() {
        Some(first) => {
            (first == '_' || first.is_alphabetic())
                && chars.all(|c| c == '_' || c.is_alphanumeric())
        }
        None => false,
    }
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

/// The name-shortener's declaration scan, reduced to the name set this
/// pass blocks on (the token analogue of `CSharpThisQualifier.DeclaredNames`):
/// `Type name` pairs, `Type<…> name` / `Type[] name` / `Type? name`
/// declarations, and bare lambda parameters. Over-collection is the safe
/// direction (it only ever keeps a `this.`).
fn collect_declared_names(cells: &[khymics_cst::Token]) -> Vec<(String, usize)> {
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
    let mut names: Vec<(String, usize)> = Vec::new();
    for index in 0..cells.len() {
        // `Type name` adjacent pair.
        if is_ident(cells, index) && is_ident(cells, index + 1) {
            let first = name_at(cells, index);
            if !STATEMENT_KEYWORDS.contains(&first.as_str())
                && !MODIFIER_KEYWORDS.contains(&first.as_str())
            {
                let follow = text_at(cells, index + 2);
                let candidate_ok = match follow {
                    None => true,
                    Some(f) => f != "." && f != ">" && f != "::",
                };
                if candidate_ok {
                    names.push((name_at(cells, index + 1), index + 1));
                }
            }
        }
        // `Type<...> name` / `Type[] name` / `Type? name`.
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
                        if !(cells[index].text == "?" && follow == Some(":")) {
                            names.push((name_at(cells, name_index), name_index));
                        }
                    }
                }
            }
        }
        // Bare lambda parameters.
        if cells[index].text == "=>" {
            if index >= 1 && text_at(cells, index - 1) == Some(")") {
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
                            names.push((name_at(cells, inside), inside));
                        }
                    }
                }
            } else if index >= 1 && is_ident(cells, index - 1) {
                names.push((name_at(cells, index - 1), index - 1));
            }
        }
    }
    names
}

/// Matching `{`/`}` pairs as `(open, close)` token indices.
fn brace_scopes(cells: &[khymics_cst::Token]) -> Vec<(usize, usize)> {
    let mut scopes: Vec<(usize, usize)> = Vec::new();
    let mut stack: Vec<usize> = Vec::new();
    for (index, cell) in cells.iter().enumerate() {
        match cell.text.as_str() {
            "{" => stack.push(index),
            "}" => {
                if let Some(open) = stack.pop() {
                    scopes.push((open, index));
                }
            }
            _ => {}
        }
    }
    scopes
}

/// Innermost brace scope containing `index` (C# local scope is the enclosing block).
fn innermost_scope(scopes: &[(usize, usize)], index: usize) -> Option<(usize, usize)> {
    scopes
        .iter()
        .copied()
        .filter(|(open, close)| *open < index && index < *close)
        .min_by_key(|(open, close)| close - open)
}

/// Whether `name` is declared by a local whose scope covers `index`
/// (C# `CSharpThisQualifier.CanOmit`: `!access.Ancestors().Any(declared.Contains)`).
fn is_declared_at(
    declarations: &[(String, usize)],
    scopes: &[(usize, usize)],
    name: &str,
    index: usize,
) -> bool {
    declarations.iter().any(|(declared_name, decl_index)| {
        declared_name == name
            && match innermost_scope(scopes, *decl_index) {
                Some((open, close)) => open < index && index < close,
                None => true,
            }
    })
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

fn omit_redundant_this(
    body: TokenStream,
    blocked_outer: &HashSet<String>,
    signatures: Option<&dyn IMethodSignatureLookup>,
    keep_this: Option<&KeepThis>,
) -> TokenStream {
    let cells = &body.tokens;
    if !cells.iter().any(|t| t.text == "this") {
        return body;
    }
    let declared = collect_declared_names(cells);
    let scopes = brace_scopes(cells);
    // Type-name blocking set (C# `TypeNames`): heads of dotted chains that
    // are not declared locals in scope at that point.
    let mut type_heads: HashSet<String> = HashSet::new();
    let mut index = 0usize;
    while index < cells.len() {
        if is_ident(cells, index) {
            // Head of a dotted chain: ident '.' …, or a generic name.
            let head = name_at(cells, index);
            let next = text_at(cells, index + 1);
            if next == Some(".") || next == Some("<") {
                if !is_declared_at(&declared, &scopes, &head, index) {
                    type_heads.insert(head);
                }
            }
            // Skip the chain (ident ('.' ident | '<' … '>')*).
            let mut cursor = index + 1;
            loop {
                if text_at(cells, cursor) == Some("<") {
                    match find_matching(cells, cursor, "<", ">") {
                        Some(close) => cursor = close + 1,
                        None => break,
                    }
                    continue;
                }
                if text_at(cells, cursor) == Some(".") && is_ident(cells, cursor + 1) {
                    cursor += 2;
                    continue;
                }
                break;
            }
            index = cursor.max(index + 1);
            continue;
        }
        index += 1;
    }

    let mut out: Vec<khymics_cst::Token> = Vec::with_capacity(cells.len());
    let mut index = 0usize;
    while index < cells.len() {
        let is_this = is_ident(cells, index) && name_at(cells, index) == "this";
        if is_this && text_at(cells, index + 1) == Some(".") && is_ident(cells, index + 2) {
            let member = name_at(cells, index + 2);
            if can_omit(
                cells,
                index,
                &member,
                blocked_outer,
                &declared,
                &scopes,
                &type_heads,
                signatures,
                keep_this,
            ) {
                // Drop `this` + `.`; the member cell keeps the trivia
                // (C# replaces the access with `Name.WithTriviaFrom`).
                let mut cell = cells[index + 2].clone();
                let mut leading = cells[index].leading.clone();
                leading.extend(cells[index].trailing.iter().cloned());
                leading.extend(std::mem::take(&mut cell.leading));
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

#[allow(clippy::too_many_arguments)]
fn can_omit(
    cells: &[khymics_cst::Token],
    this_index: usize,
    member: &str,
    blocked_outer: &HashSet<String>,
    declared: &[(String, usize)],
    scopes: &[(usize, usize)],
    type_heads: &HashSet<String>,
    signatures: Option<&dyn IMethodSignatureLookup>,
    keep_this: Option<&KeepThis>,
) -> bool {
    if member.is_empty()
        || blocked_outer.contains(member)
        || is_declared_at(declared, scopes, member, this_index)
        || type_heads.contains(member)
        || CONTEXTUAL_NAMES.contains(&member)
        || member.ends_with("k__BackingField")
    {
        return false;
    }

    // Invocation guard (C# `CanOmit`): `this.M(...)` must keep its
    // receiver when the member is not an instance member of the host
    // (an extension method), or when the enclosing type (not in this
    // stream) cannot be shown to declare it.
    if text_at(cells, this_index + 3) == Some("(") {
        if let (Some(sig), Some(keep)) = (signatures, keep_this) {
            if keep.keep(sig, member) {
                return false;
            }
        }
        if !SYSTEM_OBJECT_METHODS.contains(&member) && signatures.is_none() {
            // C# with no lookup: `keepThisForInvocation` is null and the
            // enclosing-type inspection runs on a tree whose type is not
            // here (the body was emitted per-type) — the port keeps the
            // conservative `this.` for non-Object invocations, matching
            // the name-shortener's host guard.
            return false;
        }
    }
    true
}
