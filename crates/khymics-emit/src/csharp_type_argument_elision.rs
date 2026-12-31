//! Port of `Khymics.Decompiler/Emit/CSharpTypeArgumentElision.cs`.
//!
//! 泛型方法的类型实参能被 C# 推断出来时不写：源码里是 `.SetEase(Ease.Linear)`，发射端一律写
//! `SetEase<TweenerCore<Vector3, Vector3, VectorOptions>>Sync`(…)。
//!
//! Roslyn mapping: C# emits the call, hangs `SyntaxAnnotation`s on the
//! invocation node (the signature info exists only while emitting),
//! finishes the whole method body, then decides once — local declaration
//! types are all on the tree by then. The Rust pipeline has no Roslyn
//! tree and `TokenStream` has no annotation carrier (`khymics_cst`
//! tokens carry text/trivia only; `csharp_expression_emitter` notes
//! `Annotate` is the identity on a `TokenStream`). So the two phases are
//! resolved differently:
//! - `Annotate` (C# phase 1) is ported faithfully as a pure-data
//!   computation: `annotate_payload` returns the annotation payloads
//!   (`il2cpp.call-returns` / `il2cpp.call-infer`) the C# attaches, and
//!   the private `encode`/`try_decode` are the C# `Encode`/`TryDecode`
//!   pair. Callers that hold a token stream keep the payload alongside
//!   the stream (see the deviation list in the final report).
//! - `Elide` (C# phase 2) is a token transform: candidates are
//!   `Member<Args>(...)` invocation shapes in the stream, the payload is
//!   resolved per candidate (see below), local types are collected from
//!   the finished stream, and an elidable generic name is replaced by
//!   `IdentifierName` with the original's trivia (`WithTriviaFrom`).
//!
//! The C# `Elide` reads the payload from the annotation on the node.
//! Here the payload cannot ride the stream: the expression emitter records
//! each annotated static invocation into a [`CallAnnotationSink`] while it
//! emits (`emit_call` calls [`CSharpTypeArgumentElision::annotate_payload`],
//! the ported `Annotate` decision logic), and `elide`
//! consumes that list. The recorded annotation carries the member name,
//! the rendered declaring-type text, the visible argument count and both
//! payloads (`il2cpp.call-returns` / `il2cpp.call-infer`); a token-stream
//! candidate is matched by (member, owner text, argument count). When two
//! recorded annotations share that shape but disagree on a payload the
//! candidate is left alone (conservative: keeps the explicit type
//! arguments), because a token stream cannot distinguish the nodes the
//! way Roslyn's per-node annotations do. `elide` without annotations falls
//! back to the old shape-only recomputation (`resolve_candidate_payload`).
//!
//! Signatures: the E1 stub was
//! `elide(body: TokenStream, parameter_names: &[String], concrete: &[TypeConstraint])`.
//! The faithful C# surface is
//! `Elide<TNode>(root, outerNames, outerTypes)` where `outerTypes` is
//! `IReadOnlyDictionary<string, string?>` (parameter name → rendered
//! type text) — produced in C# by `CSharpBodySugar.ConcreteParameterTypes`.
//! The stub's `concrete: &[TypeConstraint]` is *positionally* aligned
//! with `parameter_names` in its sole caller (`csharp_emitter.rs`
//! passes `parameter_names` and `CSharpBodySugar::concrete_parameter_types`
//! side by side), so this port keeps that positional shape and renders
//! each non-skipped entry with `CSharpTypeRenderer::render_name` — the
//! same text `ConcreteParameterTypes` stores. The lookup parameter is
//! additive (`Option<&dyn …>`), matching C#'s nullable
//! `IMethodSignatureLookup?` on `Annotate`.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use khymics_core::ir::{SemanticExpression, SemanticExpressionKind, TypeConstraint};
use khymics_core::model::MethodKey;
use khymics_cst::TokenStream;

use super::csharp_type_renderer::{CSharpTypeRenderer, token_stream_from_text};
use super::method_signature_lookup::IMethodSignatureLookup;

/// C# `InferenceSlot(int TypeParameter, bool ByRef)` (`MethodSignatureLookup.cs:135`).
/// `Closed` is `(-1, false)`; `IsClosed` is `TypeParameter < 0`.
/// The single definition lives in `method_signature_lookup.rs` (the
/// trait that produces slots); this module re-exports it so callers
/// keep one spelling.
pub use super::method_signature_lookup::InferenceSlot;

/// The annotation kinds from C# (`ReturnsKind` / `InferKind`).
pub const RETURNS_KIND: &str = "il2cpp.call-returns";
pub const INFER_KIND: &str = "il2cpp.call-infer";

/// NOTE(port): adds `try_get_inference_slots` over the E1 stub trait
/// `IMethodSignatureLookup` in `parameter_default_lookup.rs` (which has
/// only `method_signature` + `try_get_return_type`). C#
/// `MethodSignatureLookup.cs:35` declares
/// `TryGetInferenceSlots(MethodKey, int parameterCount, int argumentCount,
/// out ImmutableArray<InferenceSlot> slots)`. A default impl returning
/// `None` keeps every existing implementor compiling; the faithful
/// metadata-backed implementation belongs to the `parameter_default_lookup`
/// port (lead-owned file). When it lands, this default is deleted.
pub trait InferenceSlotLookup: IMethodSignatureLookup {
    /// C# `TryGetInferenceSlots`: 按实参位给出每一位的形参形态；
    /// `TypeParameter` 为 -1 表示该位的形参类型不含方法类型形参。
    fn try_get_inference_slots(
        &self,
        _method: &MethodKey,
        _parameter_count: i32,
        _argument_count: i32,
    ) -> Option<Vec<InferenceSlot>> {
        None
    }
}

impl<T: IMethodSignatureLookup> InferenceSlotLookup for T {}

/// The two annotation payloads `Annotate` computes for one invocation.
/// `returns_data` is `"{member}\n{returnType}"` (C# `ReturnsKind`);
/// `infer_data` is `Encode(member, slots)` (C# `InferKind`).
#[derive(Clone, Debug, Default)]
pub struct AnnotationPayload {
    pub returns_data: Option<String>,
    pub infer_data: Option<String>,
}

/// 发射调用时记录的一条注解：C# `SyntaxAnnotation`（`il2cpp.call-returns` /
/// `il2cpp.call-infer`）在 Rust `TokenStream` 管线里的纯数据替身。
///
/// `member` / `owner_text` / `argument_count` 是 token 流上候选与注解的对应键：
/// `owner_text` 是声明类型渲染文本（`CSharpTypeRenderer::render_name_key`）去空白后的
/// 形式，对应静态调用 `Type.Member<…>(…)` 里 `.` 前面的那串类型 token。
#[derive(Clone, Debug, Default)]
pub struct CallAnnotation {
    pub member: String,
    pub owner_text: String,
    pub argument_count: usize,
    pub returns_data: Option<String>,
    pub infer_data: Option<String>,
}

/// 发射期间的注解收集器：表达式发射器按发射顺序写入，整块方法体发完后交给
/// [`CSharpTypeArgumentElision::elide`]。
pub type CallAnnotationSink = Arc<Mutex<Vec<CallAnnotation>>>;

pub fn new_call_annotation_sink() -> CallAnnotationSink {
    Arc::new(Mutex::new(Vec::new()))
}

/// `member<…>` 泛型名 token 流里的类型实参个数；不是泛型名给 `None`。
/// 对应 C# `GenericNameSyntax.TypeArgumentList.Arguments.Count`。
pub fn generic_name_arity(stream: &TokenStream) -> Option<usize> {
    let tokens = &stream.tokens;
    if tokens.len() < 3 || tokens[1].text != "<" {
        return None;
    }
    let mut depth = 0i32;
    let mut count = 1usize;
    for token in &tokens[1..] {
        match token.text.as_str() {
            "<" => depth += 1,
            ">" => {
                depth -= 1;
                if depth == 0 {
                    return Some(count);
                }
            }
            "," if depth == 1 => count += 1,
            _ => {}
        }
    }
    None
}

/// 渲染类型文本的归一化形式（去空白、去 `global::`），与候选侧 `.` 前类型 token 的
/// 拼接文本同口径。
pub fn normalize_type_text(text: &str) -> String {
    normalize(text)
}

pub struct CSharpTypeArgumentElision;

impl CSharpTypeArgumentElision {
    /// <summary>给发射出来的调用挂上它的静态返回类型与（静态泛型调用的）推断形态。</summary>
    ///
    /// C# returns the invocation node with `SyntaxAnnotation`s attached.
    /// A `TokenStream` has no annotation carrier, so this returns the
    /// annotation *payloads* instead (transport deviation, see module
    /// doc); the decision logic below is the C# body verbatim.
    /// `member` is the invoked member's name and `type_argument_count`
    /// the `GenericNameSyntax.TypeArgumentList.Arguments.Count` of the
    /// emitted invocation (`None` shape when it is not a `GenericName`).
    pub fn annotate_payload(
        call: &SemanticExpression,
        signatures: Option<&dyn IMethodSignatureLookup>,
        member: &str,
        argument_count: i32,
        type_argument_count: Option<usize>,
    ) -> AnnotationPayload {
        let mut payload = AnnotationPayload::default();
        // 只看静态调用：实例调用绑到哪个方法还取决于接收者的静态类型，这里不知道。
        let Some(signatures) = signatures else {
            return payload;
        };
        let Some(method) = call_method(call) else {
            return payload;
        };
        let call_argument_count = call_arguments(call).len() as i32;

        if let Some(return_type) = signatures.try_get_return_type(method, call_argument_count) {
            payload.returns_data = Some(format!("{member}\n{return_type}"));
        }
        if let Some(type_args) = type_argument_count {
            if type_args == method.arguments().len() {
                let slots = signatures.try_get_inference_slots(
                    method,
                    call_argument_count,
                    argument_count,
                );
                let shaped = slots
                    .as_ref()
                    .is_some_and(|s| s.len() as i32 == argument_count);
                if shaped {
                    payload.infer_data =
                        Some(encode(member, slots.as_ref().expect("checked above")));
                }

                if trace_typeargs() {
                    eprintln!(
                        "[typeargs] {method} args={argument_count} shape={}",
                                match &payload.infer_data {
                            Some(data) => data.replace('\n', " "),
                            None => "none".to_string(),
                        }
                    );
                }
            }
        }

        payload
    }

    /// <summary>
    /// 整块判定：能省的类型实参去掉。<paramref name="outerNames"/> 是体外声明、体内可见的名字
    /// （方法形参）；<paramref name="outerTypes"/> 可选提供已确定具体静态类型的外层形参（如值特化方法中的 <c>Color value</c>），
    /// 未提供的外层名按未知处理。
    /// </summary>
    ///
    /// C# `Elide`。`signatures` 是 C# `Annotate` 阶段取签名用的同一个
    /// `IMethodSignatureLookup`（没有注解时走旧的形状重算）；`annotations`
    /// 是发射期记录的调用注解（C# 挂在 Roslyn 节点上的
    /// `il2cpp.call-returns` / `il2cpp.call-infer`），为空时按旧形状重算。
    /// `concrete` 与 `parameter_names` 按下标对齐（见模块文档）。
    pub fn elide(
        body: TokenStream,
        parameter_names: &[String],
        concrete: &[TypeConstraint],
        signatures: Option<&dyn IMethodSignatureLookup>,
        annotations: &[CallAnnotation],
    ) -> TokenStream {
        let cells = expand_tokens(&body);
        if cells.is_empty() {
            return body;
        }
        let locals = local_types(&cells, parameter_names, concrete);
        let candidates = find_candidates(&cells);
        if candidates.is_empty() {
            return body;
        }

        let mut elided: Vec<(usize, usize)> = Vec::new(); // (ident, after_gt)
        for cand in &candidates {
            let payload = if annotations.is_empty() {
                resolve_candidate_payload(cand, signatures)
            } else {
                candidate_payload_from_annotations(&cells, cand, annotations)
            };
            match elidable(&cells, cand, payload.as_deref(), &locals, annotations) {
                Some((ident, end)) => elided.push((ident, end)),
                None => {
                    if trace_typeargs() {
                        eprintln!("[typeargs] kept {}", cand.member);
                    }
                }
            }
        }
        if elided.is_empty() {
            return body;
        }

        elided.sort_unstable();
        let mut out: Vec<khymics_cst::Token> = Vec::with_capacity(cells.len());
        let mut index = 0usize;
        let mut elided_iter = elided.iter().peekable();
        while index < cells.len() {
            if let Some((ident, end)) = elided_iter.peek().copied() {
                if index == *ident {
                    // C#: `SyntaxFactory.IdentifierName(original.Identifier)
                    //   .WithTriviaFrom(original)` — the identifier cell
                    //   keeps the whole generic name's trivia: its own
                    //   leading/trailing, then every dropped cell's.
                    let mut cell = cells[index].clone();
                    let mut leading = std::mem::take(&mut cell.leading);
                    let original_trailing = std::mem::take(&mut cell.trailing);
                    leading.extend(original_trailing);
                    for dropped in (index + 1)..*end {
                        leading.extend(cells[dropped].leading.iter().cloned());
                        leading.extend(cells[dropped].trailing.iter().cloned());
                    }
                    cell.leading = leading;
                    out.push(cell);
                    index = *end;
                    elided_iter.next();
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
}

/// The C# `IMethodSignatureLookup` of the *emitted* call: `call.Method`
/// (the stub trait in `parameter_default_lookup.rs` has no slot query;
/// [`InferenceSlotLookup`] adds it with a `None` default).
fn call_method(call: &SemanticExpression) -> Option<&MethodKey> {
    match &call.kind {
        SemanticExpressionKind::Call { method, .. } => method.as_ref(),
        _ => None,
    }
}

fn call_arguments(call: &SemanticExpression) -> &[SemanticExpression] {
    match &call.kind {
        SemanticExpressionKind::Call { arguments, .. } => arguments,
        _ => &[],
    }
}

/// 诊断（默认关）：IL2CPP_TRACE_TYPEARGS=1 时把每个泛型静态调用的判定写到 stderr。
fn trace_typeargs() -> bool {
    khymics_passes::cached_env!("IL2CPP_TRACE_TYPEARGS") == Some("1")
}

// ---------------------------------------------------------------------------
// Encode / TryDecode (C# private helpers, ported verbatim)
// ---------------------------------------------------------------------------

fn encode(member: &str, slots: &[InferenceSlot]) -> String {
    let mut out = String::from(member);
    out.push('\n');
    let parts: Vec<String> = slots
        .iter()
        .map(|slot| {
            if slot.is_closed() {
                "-".to_string()
            } else if slot.by_ref {
                format!("r{}", slot.type_parameter)
            } else {
                slot.type_parameter.to_string()
            }
        })
        .collect();
    out.push_str(&parts.join(","));
    out
}

fn try_decode(data: &str) -> Option<(String, Vec<InferenceSlot>)> {
    let split = data.find('\n')?;
    if split == 0 {
        return None;
    }
    let member = data[..split].to_string();
    let body = &data[split + 1..];
    if body.is_empty() {
        return Some((member, Vec::new()));
    }
    let mut slots = Vec::new();
    for part in body.split(',') {
        if part == "-" {
            slots.push(InferenceSlot::CLOSED);
            continue;
        }
        let by_ref = part.starts_with('r');
        let digits = if by_ref { &part[1..] } else { part };
        // C#: `NumberStyles.None` + InvariantCulture — digits only, no sign.
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let parameter: i32 = digits.parse().ok()?;
        slots.push(InferenceSlot::new(parameter, by_ref));
    }
    Some((member, slots))
}

// ---------------------------------------------------------------------------
// Token cells (same re-lexing as the other rewriters)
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

/// Text of the token range `[from, to)` joined with no separator —
/// the token-stream equivalent of `syntax.ToString()` (C# compares
/// `Normalize(type)` against `Normalize(typeArgument.ToString())`, and
/// `Normalize` strips whitespace anyway).
fn range_text(cells: &[khymics_cst::Token], from: usize, to: usize) -> String {
    let mut out = String::new();
    for cell in &cells[from..to.min(cells.len())] {
        out.push_str(&cell.text);
    }
    out
}

// ---------------------------------------------------------------------------
// Candidate invocations: `... . Member < Args > ( Args )`
// ---------------------------------------------------------------------------

struct Candidate {
    /// Index of the member identifier cell.
    ident: usize,
    member: String,
    /// Exclusive end of the generic name (past `>`).
    generic_end: usize,
    /// `(arg_start, arg_end)` cell ranges per top-level argument
    /// (`arg_end` exclusive, at `,` or `)`), plus the `name:`/`ref `
    /// prefix facts, computed in `Elidable`.
    args: Vec<(usize, usize)>,
}

/// Split a parenthesised argument list into top-level ranges.
fn split_arguments(cells: &[khymics_cst::Token], open: usize, close: usize) -> Vec<(usize, usize)> {
    let mut args = Vec::new();
    let mut angle = 0i32;
    let mut paren = 0i32;
    let mut brace = 0i32;
    let mut bracket = 0i32;
    let mut start = open + 1;
    let mut index = open + 1;
    while index <= close {
        let at_end = index == close;
        let text = if at_end {
            ","
        } else {
            cells[index].text.as_str()
        };
        if at_end || (text == "," && angle == 0 && paren == 0 && bracket == 0 && brace == 0) {
            if start < index || !args.is_empty() || index > open + 1 {
                args.push((start, index));
            }
            start = index + 1;
        } else {
            match text {
                "<" => angle += 1,
                ">" => angle -= 1,
                "(" => paren += 1,
                ")" => paren -= 1,
                "{" => brace += 1,
                "}" => brace -= 1,
                "[" => bracket += 1,
                "]" => bracket -= 1,
                _ => {}
            }
        }
        index += 1;
    }
    if args.len() == 1 && args[0].0 >= args[0].1 {
        args.clear(); // `M<>()` — no arguments at all
    }
    args
}

fn find_candidates(cells: &[khymics_cst::Token]) -> Vec<Candidate> {
    let mut candidates = Vec::new();
    let mut index = 0usize;
    while index < cells.len() {
        // Member access: `.` `name` `<` … `>` `(`
        if cells[index].text == "."
            && is_ident(cells, index + 1)
            && text_at(cells, index + 2) == Some("<")
        {
            let ident = index + 1;
            if let Some(gt) = find_matching(cells, index + 2, "<", ">") {
                if text_at(cells, gt + 1) == Some("(") {
                    if let Some(close) = find_matching(cells, gt + 1, "(", ")") {
                        let args = split_arguments(cells, gt + 1, close);
                        candidates.push(Candidate {
                            ident,
                            member: name_at(cells, ident),
                            generic_end: gt + 1,
                            args,
                        });
                        // 实参里还可能有嵌套的 `.Name<…>(…)` 调用（C# 按节点逐个判定，
                        // 内外层注解互不干扰）；继续扫描实参区间，不跳过。
                        index = gt + 2;
                        continue;
                    }
                }
            }
        }
        index += 1;
    }
    candidates
}

/// Recompute the `InferKind` payload for one candidate the way
/// `Annotate` would have recorded it. Returns `None` when the shape
/// does not qualify (no signature lookup, generic arity mismatch,
/// unshaped slots) — the C# `GetAnnotations(InferKind).FirstOrDefault()`
/// being absent.
fn resolve_candidate_payload(
    cand: &Candidate,
    signatures: Option<&dyn IMethodSignatureLookup>,
) -> Option<String> {
    let signatures = signatures?;
    // NOTE(port): the method key is recovered from the C# `Annotate`
    // inputs (call.Method); on a bare token stream the only key
    // available is the member name against an empty declaring type.
    // The faithful path is the recorded-annotation one
    // (`candidate_payload_from_annotations`, fed by `emit_call`); this
    // fallback resolves through `try_get_inference_slots` with a
    // name-only key, so a lookup that cannot match by name alone returns
    // None and the type arguments stay.
    let method = MethodKey::new(Default::default(), cand.member.as_str());
    let slots = signatures.try_get_inference_slots(
        &method,
        cand.args.len() as i32,
        cand.args.len() as i32,
    )?;
    if slots.len() != cand.args.len() {
        return None;
    }
    Some(encode(&cand.member, &slots))
}

/// `.` 前面那串类型 token 的归一化拼接文本（`global::Ns.Type<…>`）。
fn type_text_before(cells: &[khymics_cst::Token], dot: usize) -> String {
    fn is_type_token(cells: &[khymics_cst::Token], index: usize) -> bool {
        is_ident(cells, index)
            || matches!(
                cells[index].text.as_str(),
                "." | "::" | "<" | ">" | "," | "[" | "]" | "?" | "*"
            )
    }
    let mut from = dot;
    while from > 0 && is_type_token(cells, from - 1) {
        from -= 1;
    }
    normalize(&range_text(cells, from, dot))
}

/// 按（成员名、声明类型文本、可见实参个数）在发射期注解里找候选对应的 `InferKind`
/// 载荷。同形状注解载荷不一致时返回 `None`（保守：不省类型实参）。
fn candidate_payload_from_annotations(
    cells: &[khymics_cst::Token],
    cand: &Candidate,
    annotations: &[CallAnnotation],
) -> Option<String> {
    let owner_text = type_text_before(cells, cand.ident - 1);
    let mut found: Option<&str> = None;
    for annotation in annotations {
        if annotation.member != cand.member
            || annotation.argument_count != cand.args.len()
            || annotation.owner_text != owner_text
        {
            continue;
        }
        let Some(infer) = annotation.infer_data.as_deref() else {
            continue;
        };
        match found {
            Some(previous) if previous != infer => return None,
            Some(_) => {}
            None => found = Some(infer),
        }
    }
    found.map(str::to_string)
}

// ---------------------------------------------------------------------------
// `Elidable`
// ---------------------------------------------------------------------------

fn elidable(
    cells: &[khymics_cst::Token],
    cand: &Candidate,
    infer_data: Option<&str>,
    locals: &HashMap<String, Option<String>>,
    annotations: &[CallAnnotation],
) -> Option<(usize, usize)> {
    let data = infer_data?;
    let (member, slots) = try_decode(data)?;
    if cand.member != member || slots.len() != cand.args.len() {
        return None;
    }

    // Type arguments of the generic name.
    let type_args = split_arguments(cells, cand.ident + 1, cand.generic_end - 1);
    let mut covered = vec![false; type_args.len()];

    for (position, slot) in slots.iter().enumerate() {
        if slot.is_closed() {
            continue;
        }
        let (arg_start, arg_end) = cand.args[position];
        let tp = slot.type_parameter as usize;
        if slot.type_parameter < 0
            || tp >= type_args.len()
            || has_name_colon(cells, arg_start, arg_end)
        {
            return None;
        }
        let (ref_kind, expr_start) = ref_kind_of(cells, arg_start, arg_end);
        let by_ref_ok = slot.by_ref == (ref_kind != RefKind::None);
        if !by_ref_ok || ref_kind == RefKind::In {
            return None;
        }
        let ty = static_type(cells, expr_start, arg_end, locals, annotations)?;
        let expected = range_text(cells, type_args[tp].0, type_args[tp].1);
        if normalize(&ty) != normalize(&expected) {
            return None;
        }
        covered[tp] = true;
    }

    covered
        .iter()
        .all(|c| *c)
        .then_some((cand.ident, cand.generic_end))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RefKind {
    None,
    Ref,
    Out,
    In,
}

/// Argument prefix: `name:` (named) and `ref`/`out`/`in` keywords.
fn has_name_colon(cells: &[khymics_cst::Token], start: usize, end: usize) -> bool {
    // `name :` at relative depth zero (a ternary `? :` is at depth zero
    // too, but its `:` follows a `?`; the C# check is the Roslyn
    // `NameColon` property, which only a real named argument has).
    let mut depth = 0i32;
    let mut index = start;
    while index < end {
        match cells[index].text.as_str() {
            "(" | "[" | "{" | "<" => depth += 1,
            ")" | "]" | "}" | ">" => depth -= 1,
            ":" if depth == 0 => {
                return index > start
                    && is_ident(cells, index - 1)
                    && text_at(cells, index.wrapping_sub(2)) != Some("?");
            }
            _ => {}
        }
        index += 1;
    }
    false
}

fn ref_kind_of(cells: &[khymics_cst::Token], start: usize, end: usize) -> (RefKind, usize) {
    if start < end && is_ident(cells, start) {
        match name_at(cells, start).as_str() {
            "ref" => return (RefKind::Ref, start + 1),
            "out" => return (RefKind::Out, start + 1),
            "in" => return (RefKind::In, start + 1),
            _ => {}
        }
    }
    (RefKind::None, start)
}

// ---------------------------------------------------------------------------
// `StaticType` + return-type payload resolution for nested calls
// ---------------------------------------------------------------------------

/// 表达式在 C# 里的静态类型（只认语法上就能确定的几种）；确定不了给 null。
fn static_type(
    cells: &[khymics_cst::Token],
    start: usize,
    end: usize,
    locals: &HashMap<String, Option<String>>,
    annotations: &[CallAnnotation],
) -> Option<String> {
    if start >= end {
        return None;
    }
    // Parenthesised: `( expr )` spanning the whole range.
    if cells[start].text == "(" && find_matching(cells, start, "(", ")") == Some(end - 1) {
        return static_type(cells, start + 1, end - 1, locals, annotations);
    }
    // Cast: `( Type ) expr` — the C# pattern is a CastExpressionSyntax
    // node; token-wise, a parenthesised head followed by an operand.
    if cells[start].text == "(" {
        if let Some(close) = find_matching(cells, start, "(", ")") {
            if close + 1 < end && is_type_position(cells, start + 1, close) {
                return Some(range_text(cells, start + 1, close));
            }
        }
    }
    // Object creation: `new Type ...`
    if is_ident(cells, start) && name_at(cells, start) == "new" {
        return type_after_new(cells, start + 1, end);
    }
    // Declaration expression (pattern/out variable): `Type name` or
    // `Type name` in declaration position — only when the range is
    // exactly `Type identifier` (C# `DeclarationExpressionSyntax
    // { Designation: SingleVariableDesignation }` with non-var type).
    if end - start >= 2 && is_ident(cells, end - 1) && is_type_position(cells, start, end - 1) {
        let type_text = range_text(cells, start, end - 1);
        if !is_var(&type_text) {
            return Some(type_text);
        }
        return None;
    }
    // Identifier: the declared local type.
    if end - start == 1 && is_ident(cells, start) {
        return locals.get(&name_at(cells, start)).cloned().flatten();
    }
    // Invocation: `... . Member<...>(...)` — C# reads the
    // `il2cpp.call-returns` annotation (`"{member}\n{returnType}"`) of the
    // invocation node and requires the head member name to match.
    if cells[end - 1].text == ")" {
        if let Some(open) = (start..end - 1)
            .find(|open| cells[*open].text == "(" && find_matching(cells, *open, "(", ")") == Some(end - 1))
        {
            let mut head = open;
            if head > start && cells[head - 1].text == ">" {
                if let Some(lt) = open_angle_before(cells, head - 1) {
                    head = lt;
                }
            }
            if head >= start + 2 && is_ident(cells, head - 1) && cells[head - 2].text == "." {
                let member = name_at(cells, head - 1);
                if let Some(returned) = return_type_annotation(&member, annotations) {
                    return Some(returned);
                }
            }
        }
    }
    None
}

/// 成员名匹配的 `il2cpp.call-returns` 载荷里的返回类型文本；同成员注解不一致时给 null。
fn return_type_annotation(member: &str, annotations: &[CallAnnotation]) -> Option<String> {
    let mut found: Option<&str> = None;
    for annotation in annotations {
        let Some(data) = annotation.returns_data.as_deref() else {
            continue;
        };
        let Some(split) = data.find('\n') else {
            continue;
        };
        if split == 0 || &data[..split] != member {
            continue;
        }
        let returned = &data[split + 1..];
        match found {
            Some(previous) if previous != returned => return None,
            Some(_) => {}
            None => found = Some(returned),
        }
    }
    found.map(str::to_string)
}

fn is_var(type_text: &str) -> bool {
    type_text.trim() == "var"
}

/// Heuristic token test for "this range is a type name": a dotted /
/// generic / array / nullable / builtin identifier chain.
fn is_type_position(cells: &[khymics_cst::Token], start: usize, end: usize) -> bool {
    if start >= end || !is_ident(cells, start) {
        return false;
    }
    // `void`/`object` etc are types; so is any chain of
    // `ident ('.' ident | <...> | '[' ... ']' | '?')*`.
    let mut index = start;
    if !is_ident(cells, index) {
        return false;
    }
    index += 1;
    while index < end {
        match cells[index].text.as_str() {
            "." => {
                if index + 1 >= end || !is_ident(cells, index + 1) {
                    return false;
                }
                index += 2;
            }
            "<" => match find_matching(cells, index, "<", ">") {
                Some(close) if close < end => index = close + 1,
                _ => return false,
            },
            "[" => match find_matching(cells, index, "[", "]") {
                Some(close) if close < end => index = close + 1,
                _ => return false,
            },
            "?" => index += 1,
            "*" => index += 1,
            _ => return false,
        }
    }
    true
}

/// `new Type ...` → the type text (before `(` / `{` / ending).
fn type_after_new(cells: &[khymics_cst::Token], start: usize, end: usize) -> Option<String> {
    if start >= end {
        return None;
    }
    let mut index = start;
    // Skip a leading generic-less type chain up to `(`, `{` or `.` member
    // continuation; the type is the chain before the first `(` or `{`.
    while index < end {
        match cells[index].text.as_str() {
            "(" | "{" => break,
            "<" => match find_matching(cells, index, "<", ">") {
                Some(close) => index = close + 1,
                None => return None,
            },
            "[" => match find_matching(cells, index, "[", "]") {
                Some(close) => index = close + 1,
                None => return None,
            },
            _ => index += 1,
        }
    }
    if index == start {
        return None;
    }
    Some(range_text(cells, start, index))
}

// ---------------------------------------------------------------------------
// `LocalTypes`
// ---------------------------------------------------------------------------

/// 局部名 → 显式声明的类型文本。同名声明不止一种类型、或有一处是 <c>var</c> / 隐式类型
/// （lambda 形参、foreach var、递归模式里的变量）、或是方法形参时记 null。
fn local_types(
    cells: &[khymics_cst::Token],
    outer_names: &[String],
    concrete: &[TypeConstraint],
) -> HashMap<String, Option<String>> {
    let mut types: HashMap<String, Option<String>> = HashMap::new();

    fn record_text(types: &mut HashMap<String, Option<String>>, name: &str, text: Option<String>) {
        match types.get(name) {
            Some(existing) => {
                let merged = match (existing.as_deref(), text.as_deref()) {
                    (Some(a), Some(b)) if normalize(a) == normalize(b) => Some(a.to_string()),
                    _ => None,
                };
                types.insert(name.to_string(), merged);
            }
            None => {
                types.insert(name.to_string(), text);
            }
        }
    }

    // Outer (method) parameters: `RecordText(name, outerTypes?.Get(name) ?? null)`.
    // C#: a parameter seen again in the body with a concrete type still
    // records over the outer entry (here the paired pass below does the
    // `existing is null`-aware merge — the C# behaviour).
    for (position, name) in outer_names.iter().enumerate() {
        let known = concrete
            .get(position)
            .map(|ty| CSharpTypeRenderer::render_name(ty))
            .filter(|rendered| !matches!(rendered.as_str(), "object" | "nint" | "nuint"));
        record_text(&mut types, name, known);
    }

    // Paired `Type name` declarations (local declarators, parameters,
    // pattern variables, foreach/catch variables) — C# records by node
    // kind; token-wise the same `Type name` pairs, plus the
    // `Type<...>/Type[]/Type? name` forms.
    let declaration_pairs = declaration_pairs(cells);
    for (type_range, name_index) in declaration_pairs {
        let name = name_at(cells, name_index);
        let text = type_range.and_then(|(from, to)| {
            let ty = range_text(cells, from, to);
            (!is_var(&ty)).then_some(ty)
        });
        record_text(&mut types, &name, text);
    }

    // Lambda parameters / method parameters inside the stream and local
    // function names: C# records null (implicitly typed). The paired
    // pass records parameters with their explicit types — C# records
    // `ParameterSyntax` with null there too. To stay faithful (参数记
    // null), re-record names that are parameter-list positions with
    // null when they were recorded *as parameters*.
    for name_index in parameter_name_cells(cells) {
        let name = name_at(cells, name_index);
        record_text(&mut types, &name, None);
    }

    // Local function names: `Type Name(...)` at block level — the paired
    // pass records the return type as the "type"; C# records null.
    for name_index in local_function_name_cells(cells) {
        let name = name_at(cells, name_index);
        record_text(&mut types, &name, None);
    }

    types
}

/// All `(type_range, name_index)` declaration pairs: `Type name` and
/// `Type<...>/Type[]/Type? name`, outside member-access chains.
fn declaration_pairs(cells: &[khymics_cst::Token]) -> Vec<(Option<(usize, usize)>, usize)> {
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
    let mut pairs = Vec::new();
    for index in 0..cells.len() {
        // `Type name`
        if is_ident(cells, index) && is_ident(cells, index + 1) {
            let first = name_at(cells, index);
            if STATEMENT_KEYWORDS.contains(&first.as_str())
                || MODIFIER_KEYWORDS.contains(&first.as_str())
            {
                continue;
            }
            let follow = text_at(cells, index + 2);
            let candidate_ok = match follow {
                None => true,
                Some(f) => f != "." && f != ">" && f != "::",
            };
            if candidate_ok {
                pairs.push((Some((index, index + 1)), index + 1));
            }
            continue;
        }
        // `Type<...> name` / `Type[] name` / `Type? name`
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
                    if matches!(follow, Some("=" | ";" | "," | ")" | ":" | "{"))
                        && !(cells[index].text == "?" && follow == Some(":"))
                    {
                        // Type range: walk back over the chain head.
                        let mut from = index;
                        while from > 0
                            && (is_ident(cells, from - 1)
                                || cells[from - 1].text == "."
                                || cells[from - 1].text == ">")
                        {
                            from -= 1;
                            if cells[from].text == ">" {
                                // nested generic head: keep walking to its `<`
                                if let Some(open) = open_angle_before(cells, from) {
                                    from = open;
                                }
                            }
                        }
                        pairs.push((Some((from, close + 1)), name_index));
                    }
                }
            }
        }
    }
    pairs
}

fn open_angle_before(cells: &[khymics_cst::Token], close: usize) -> Option<usize> {
    let mut depth = 0i32;
    let mut index = close as i32;
    while index >= 0 {
        match cells[index as usize].text.as_str() {
            ">" => depth += 1,
            "<" => {
                depth -= 1;
                if depth == 0 {
                    return Some(index as usize);
                }
            }
            _ => {}
        }
        index -= 1;
    }
    None
}

/// Identifier cells that are parameter names: inside a `(...)` list in
/// `Type name` / `Type<...> name` / `Type[] name` shape.
fn parameter_name_cells(cells: &[khymics_cst::Token]) -> Vec<usize> {
    let mut names = Vec::new();
    for index in 0..cells.len() {
        if cells[index].text != "(" {
            continue;
        }
        let Some(close) = find_matching(cells, index, "(", ")") else {
            continue;
        };
        // A parameter list follows a method name or a lambda header;
        // a call's argument list does not declare `Type name` pairs at
        // its top level (locals declared in `out Type x` args are
        // declaration expressions, recorded by the paired pass).
        for inside in index + 1..close {
            if is_ident(cells, inside)
                && is_ident(cells, inside + 1)
                && matches!(text_at(cells, inside + 2), Some("," | ")" | "="))
                && text_at(cells, inside - 1) != Some(".")
            {
                // `Type name` inside parens: could be a parameter or an
                // `out Type name` declaration expression. C# records
                // declaration expressions with their type; parameters
                // with null. Distinguish by a preceding `out`/`is`:
                // those are declaration expressions.
                let is_decl_expr = inside >= 2
                    && is_ident(cells, inside - 1)
                    && matches!(name_at(cells, inside - 1).as_str(), "out" | "is");
                if !is_decl_expr {
                    names.push(inside + 1);
                }
            }
        }
    }
    names
}

/// Local function names: `Type Name(` ... `)` followed by `{`, at block
/// (non-type-body) level. Token approximation: a `Type name` pair whose
/// `(` is followed by a block, where the pair is not a call/member.
fn local_function_name_cells(cells: &[khymics_cst::Token]) -> Vec<usize> {
    let mut names = Vec::new();
    for index in 0..cells.len() {
        if !is_ident(cells, index) || !is_ident(cells, index + 1) {
            continue;
        }
        if text_at(cells, index + 2) != Some("(") {
            continue;
        }
        // Exclude member calls `obj.Name(` and control keywords.
        if index > 0 && cells[index - 1].text == "." {
            continue;
        }
        let Some(close) = find_matching(cells, index + 2, "(", ")") else {
            continue;
        };
        if text_at(cells, close + 1) == Some("{") {
            names.push(index + 1);
        }
    }
    names
}

fn normalize(ty: &str) -> String {
    ty.chars()
        .filter(|c| !c.is_whitespace())
        .collect::<String>()
        .replace("global::", "")
}
