//! Port of `Khymics.Decompiler/Emit/ExportCompileFixes.cs` (2020 lines).
//!
//! **Not-mappable core (evidence):** the C# class is a driver over a
//! live Roslyn `CSharpCompilation` over the exported `.cs` files on
//! disk: compile → read diagnostics → bind symbols with
//! `SemanticModel` → `ReplaceNodes` → rewrite files (`Apply`,
//! `Errors`, rounds of `Note`). There is no Roslyn compilation in the
//! Rust workspace (the `.NET` sidecar re-parses the token stream and
//! owns the on-disk export), so — following the precedent of
//! `target_symbol_catalog.rs` / `export_access_widening.rs` — this port
//! splits into:
//!
//! - The **decision core**, ported 1:1 over plain symbol/type facts the
//!   sidecar pre-resolves from the diagnostic (`FixSymbol`, `FixType`,
//!   `FixConversion`, and the per-diagnostic `Note*` decisions in
//!   [`ExportCompileFixes::note`]): conversion classification
//!   (`Cast`/`Written` guards), float→int and interface→interface
//!   SafeOnly rejections, `CanCastThroughObject`, `HasCustomEquality`,
//!   `IsUnityEngineObject`, `MentionsTypeParameter`,
//!   `FirstMember`, `HolderOf`, accessor-call rewrites
//!   (`CanRewriteAccessorCall`), quaternion-from-euler rewrite,
//!   `ConstantOverflowsTarget`/`TryEvaluateIntegralConstant`, `Quoted`/
//!   `Display` diagnostic-text parsing, `StartsWithDefaultAssignment`,
//!   `AllocateFreshCopyName`, `MayHaveSideEffects`.
//! - The **token transforms**: `Receiver`/`Written` parenthesization,
//!   cast wrapping, `WithAccess` modifier replacement,
//!   `AddAsyncModifier` (insert `async` before `partial`), accessor
//!   call → property/indexer/event rewrites, `SelectedCall`
//!   (switch-expression statement → switch statement), `ThroughCopy`
//!   statement splice — over `khymics_cst::TokenStream` spans (the
//!   sidecar re-parses and normalizes whitespace, so trivia placement
//!   differences are unobservable; see module docs of
//!   `export_access_widening.rs`).
//!
//! The disk/compilation loops have no Rust equivalents as compilation
//! entry points; [`ExportCompileFixes::apply`] is the per-round
//! `ReplaceNodes` decision driver over caller-supplied diagnostics,
//! and [`ExportCompileFixes::errors`] formats diagnostics as C#
//! `"{Id}\t{relative}:{line}\t{message}"`.

use std::collections::{HashMap, HashSet};

use khymics_cst::{Token, TokenStream};

use crate::csharp_names::CSharpNames;
use crate::csharp_type_renderer::token_stream_from_text;
use crate::csharp_unsafe_contexts::CSharpUnsafeContexts;
use crate::export_stub_references::stream_to_source;

/// C# `ExportCompileFixMode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExportCompileFixMode {
    /// 只做严格保语义的语法补全。
    SafeOnly = 0,
    /// 额外启用启发式兜底。
    AllowLossy = 1,
}

impl ExportCompileFixMode {
    pub fn allow_lossy(&self) -> bool {
        matches!(self, ExportCompileFixMode::AllowLossy)
    }
    /// C# enum numeric value (mode is serialized in sidecar requests).
    pub fn value(&self) -> i32 {
        match self {
            ExportCompileFixMode::SafeOnly => 0,
            ExportCompileFixMode::AllowLossy => 1,
        }
    }
}

/// Severity subset (`DiagnosticSeverity`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FixSeverity {
    Error,
    Warning,
    Info,
    Hidden,
}

/// One compilation diagnostic (C# `Diagnostic` reader subset).
#[derive(Clone, Debug)]
pub struct FixDiagnostic {
    pub id: String,
    pub severity: FixSeverity,
    pub is_companion_tree: bool,
    pub message: String,
    /// `Location.GetLineSpan().Path`.
    pub path: String,
    /// 0-based start line (`StartLinePosition.Line`).
    pub start_line: usize,
    /// Token span in the tree's token stream.
    pub span_start: usize,
    pub span_end: usize,
}

/// C# `Errors` line format: `"{Id}\t{relative}:{line+1}\t{message}"`
/// (`relative` is `?` when the path is empty).
pub fn format_error_line(diagnostic: &FixDiagnostic, relative_path: Option<&str>) -> String {
    let relative = match relative_path {
        Some(path) if !path.is_empty() => path,
        _ => "?",
    };
    format!(
        "{}\t{}:{}\t{}",
        diagnostic.id,
        relative,
        diagnostic.start_line + 1,
        diagnostic.message
    )
}

/// C# `Quoted(diagnostic, index)`: 诊断文本里第 n 个单引号里的东西。
pub fn quoted(message: &str, index: usize) -> Option<String> {
    let mut at = 0usize;
    for seen in 0.. {
        let start = message[at..].find('\'').map(|offset| at + offset);
        let Some(start) = start else { return None };
        let Some(end_offset) = message[start + 1..].find('\'') else {
            return None;
        };
        let end = start + 1 + end_offset;
        if seen == index {
            return Some(message[start + 1..end].to_string());
        }
        at = end + 1;
    }
    unreachable!()
}

/// C# `Display(type, quoted)`: strip `ref readonly `/`out `/`ref `/`in `
/// prefixes from the quoted name and compare against the type's
/// display forms (caller supplies all three display strings).
pub fn display_matches(
    quoted_name: &str,
    display_full: &str,
    display_error: &str,
    display_minimal: &str,
) -> bool {
    let mut wanted = quoted_name;
    if let Some(rest) = wanted.strip_prefix("ref readonly ") {
        wanted = rest;
    } else if let Some(rest) = wanted
        .strip_prefix("out ")
        .or_else(|| wanted.strip_prefix("ref "))
    {
        wanted = rest;
    } else if let Some(rest) = wanted.strip_prefix("in ") {
        wanted = rest;
    }
    wanted == display_full || wanted == display_error || wanted == display_minimal
}

// ---------------------------------------------------------------------------
// Plain Roslyn-symbol mirrors (sidecar-pre-resolved facts).
// ---------------------------------------------------------------------------

/// `SpecialType` subset the C# switches on (names are the C# enum names).
/// NOTE(port): variant names keep the C# Roslyn spelling (`System_Object`
/// etc.) for 1:1 traceability; the lint is allowed at the enum level.
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SpecialType {
    None,
    System_Object,
    System_Boolean,
    System_Char,
    System_SByte,
    System_Byte,
    System_Int16,
    System_UInt16,
    System_Int32,
    System_UInt32,
    System_Int64,
    System_UInt64,
    System_IntPtr,
    System_UIntPtr,
    System_Single,
    System_Double,
    System_Decimal,
    System_String,
    System_Delegate,
    System_MulticastDelegate,
}

impl SpecialType {
    /// C# `IsIntegral(SpecialType)`.
    pub fn is_integral(&self) -> bool {
        matches!(
            self,
            SpecialType::System_SByte
                | SpecialType::System_Byte
                | SpecialType::System_Int16
                | SpecialType::System_UInt16
                | SpecialType::System_Int32
                | SpecialType::System_UInt32
                | SpecialType::System_Int64
                | SpecialType::System_UInt64
        )
    }

    /// Numeric special types (for the float→int SafeOnly guard).
    pub fn is_float(self) -> bool {
        matches!(
            self,
            SpecialType::System_Single | SpecialType::System_Double | SpecialType::System_Decimal
        )
    }
}

/// `ITypeSymbol` facts the fix decisions read.
#[derive(Clone, Debug)]
pub struct FixType {
    /// Symbol identity (`SymbolEqualityComparer.Default` analog).
    pub key: String,
    pub special_type: SpecialType,
    pub is_error: bool,
    pub is_reference_type: bool,
    pub is_value_type: bool,
    pub is_readonly: bool,
    pub is_generic: bool,
    /// `OriginalDefinition` key (generic-definition identity).
    pub original_definition_key: String,
    /// `TypeKind` names: `Struct`/`Class`/`Interface`/`Enum`/`TypeParameter`/…
    pub type_kind: FixTypeKind,
    pub name: String,
    pub containing_namespace: Option<String>,
    /// Base-type key (`BaseType`), `None` at the chain top.
    pub base_type_key: Option<String>,
    /// All-interfaces keys (`AllInterfaces`).
    pub interface_keys: Vec<String>,
    /// Type arguments (`INamedTypeSymbol.TypeArguments`), element type
    /// for arrays rides in `element_key`.
    pub type_argument_keys: Vec<String>,
    pub element_key: Option<String>,
    /// Enum underlying special type (`EnumUnderlyingType`).
    pub enum_underlying: Option<SpecialType>,
}

impl FixType {
    pub fn new(key: impl Into<String>, name: impl Into<String>) -> Self {
        Self {
            key: key.into(),
            special_type: SpecialType::None,
            is_error: false,
            is_reference_type: false,
            is_value_type: false,
            is_readonly: false,
            is_generic: false,
            original_definition_key: String::new(),
            type_kind: FixTypeKind::Other,
            name: name.into(),
            containing_namespace: None,
            base_type_key: None,
            interface_keys: Vec::new(),
            type_argument_keys: Vec::new(),
            element_key: None,
            enum_underlying: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FixTypeKind {
    Struct,
    Class,
    Interface,
    Enum,
    TypeParameter,
    Array,
    Other,
}

/// `Conversion` subset (`CSharpCompilation.ClassifyConversion`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FixConversion {
    pub exists: bool,
    pub is_implicit: bool,
    pub is_explicit: bool,
    pub is_user_defined: bool,
    pub is_numeric: bool,
    pub is_reference: bool,
}

/// A member fact (`ISymbol` reader subset).
#[derive(Clone, Debug)]
pub struct FixMember {
    pub key: String,
    pub name: String,
    /// Containing type key.
    pub containing_type_key: Option<String>,
    /// Member type key (field/property type).
    pub type_key: Option<String>,
    pub field: Option<FieldFacts>,
    pub property: Option<PropertyFacts>,
    pub method: Option<MethodFactsMarker>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct FieldFacts {
    pub is_static: bool,
    pub is_readonly: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PropertyFacts {
    pub has_setter: bool,
    pub is_indexer: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MethodFactsMarker {
    pub is_readonly: bool,
    pub is_static: bool,
    pub parameter_count: usize,
}

/// The type/member fact tables the decisions walk (one round's
/// compilation analog; the sidecar fills them from its SemanticModel).
#[derive(Clone, Debug, Default)]
pub struct FixModel {
    pub types: HashMap<String, FixType>,
    /// members by key (`GetMembers()` results, in declaration order).
    pub members: Vec<FixMember>,
    /// `(from_key, to_key) -> conversion` (ClassifyConversion analog).
    pub conversions: HashMap<(String, String), FixConversion>,
    /// `(type_key, member_name) -> member keys` (`GetMembers(name)`).
    pub members_named: HashMap<(String, String), Vec<String>>,
    /// Accessible member keys (sidecar-resolved `IsAccessible` facts).
    pub accessible_members: HashSet<String>,
}

impl FixModel {
    pub fn type_of(&self, key: &str) -> Option<&FixType> {
        self.types.get(key)
    }

    pub fn classify(&self, from: &str, to: &str) -> FixConversion {
        if from == to {
            return FixConversion {
                exists: true,
                is_implicit: true,
                ..Default::default()
            };
        }
        self.conversions
            .get(&(from.to_string(), to.to_string()))
            .copied()
            .unwrap_or_default()
    }

    /// Base-type chain walk (`for (current = type; ...; current = current.BaseType)`).
    pub fn base_chain<'a>(&'a self, mut key: Option<&'a str>) -> Vec<String> {
        let mut out = Vec::new();
        let mut guard = 0usize;
        while let Some(current) = key {
            guard += 1;
            if guard > self.types.len() + 1 {
                break;
            }
            out.push(current.to_string());
            key = self
                .types
                .get(current)
                .and_then(|t| t.base_type_key.as_deref());
        }
        out
    }

    /// `model.IsAccessible(position, member)` analog (caller-resolved).
    pub fn is_accessible(&self, _position: usize, member_key: &str) -> bool {
        self.accessible_members.contains(member_key)
    }
}

impl FixModel {
    /// `MentionsTypeParameter(type)`.
    pub fn mentions_type_parameter(&self, key: &str) -> bool {
        let Some(ty) = self.types.get(key) else {
            return false;
        };
        match ty.type_kind {
            FixTypeKind::TypeParameter => true,
            FixTypeKind::Array => ty
                .element_key
                .as_deref()
                .is_some_and(|element| self.mentions_type_parameter(element)),
            _ => ty
                .type_argument_keys
                .iter()
                .any(|arg| self.mentions_type_parameter(arg)),
        }
    }

    /// `MentionsTypeParameterOnly(type)`: itself a type parameter, or
    /// an array of exactly one type parameter.
    pub fn mentions_type_parameter_only(&self, key: &str) -> bool {
        let Some(ty) = self.types.get(key) else {
            return false;
        };
        if ty.type_kind == FixTypeKind::TypeParameter {
            return true;
        }
        if ty.type_kind == FixTypeKind::Array {
            return ty
                .element_key
                .as_deref()
                .and_then(|element| self.types.get(element))
                .is_some_and(|element| element.type_kind == FixTypeKind::TypeParameter);
        }
        false
    }
}

/// C# `HasCustomEquality(type)`.
pub fn has_custom_equality(model: &FixModel, type_key: &str) -> bool {
    let Some(ty) = model.types.get(type_key) else {
        return false;
    };
    if matches!(
        ty.special_type,
        SpecialType::System_String
            | SpecialType::System_Delegate
            | SpecialType::System_MulticastDelegate
    ) {
        return true;
    }
    for current_key in model.base_chain(Some(type_key)) {
        let Some(current) = model.types.get(&current_key) else {
            continue;
        };
        if matches!(
            current.name.as_str(),
            "Type" | "Delegate" | "MulticastDelegate"
        ) && current.containing_namespace.as_deref() == Some("System")
        {
            return true;
        }
        for member_name in ["op_Equality", "op_Inequality"] {
            if let Some(keys) = model
                .members_named
                .get(&(current_key.clone(), member_name.to_string()))
            {
                let _ = keys;
                return true;
            }
        }
    }
    false
}

/// C# `IsUnityEngineObject(type)`.
pub fn is_unity_engine_object(model: &FixModel, type_key: &str) -> bool {
    for current_key in model.base_chain(Some(type_key)) {
        if let Some(current) = model.types.get(&current_key) {
            if current.name == "Object"
                && current.containing_namespace.as_deref() == Some("UnityEngine")
            {
                return true;
            }
        }
    }
    false
}

/// C# `CommonBase(left, right, compilation)`.
pub fn common_base(model: &FixModel, left: &str, right: &str) -> Option<String> {
    for current in model.base_chain(Some(left)) {
        if model.classify(right, &current).is_implicit {
            return Some(current);
        }
    }
    None
}

/// C# `CanCastThroughObject(from, to, allowLossy)`.
pub fn can_cast_through_object(model: &FixModel, from: &str, to: &str, allow_lossy: bool) -> bool {
    allow_lossy || model.mentions_type_parameter(from) || model.mentions_type_parameter(to)
}

/// C# `CanSafelyCastThroughInterface(targetType, member, allowLossy)`:
/// 对非 readonly 结构体强转成接口会装箱丢弃修改，SafeOnly 必须拒绝
/// （除非被调成员本身标记为 readonly 方法）。
pub fn can_safely_cast_through_interface(
    target: &FixType,
    member_is_readonly_method: bool,
    allow_lossy: bool,
) -> bool {
    if allow_lossy || !target.is_value_type || target.is_readonly {
        return true;
    }
    member_is_readonly_method
}

// ---------------------------------------------------------------------------
// Token-level expression shape helpers (C# SyntaxFactory helpers).
// ---------------------------------------------------------------------------

/// 判断表达式 token 跨度是否属于「简单名称/成员访问/调用/元素访问/
/// 括号/this/base」形（C# `Receiver` 与 `Written` 的操作数判据）。
pub fn is_simple_receiver_form(tokens: &[Token]) -> bool {
    if tokens.is_empty() {
        return false;
    }
    let texts: Vec<&str> = tokens.iter().map(|t| t.text.as_str()).collect();
    // this / base keywords
    if texts.len() == 1 && matches!(texts[0], "this" | "base") {
        return true;
    }
    // parenthesized: first `(` matches the last token `)`
    if texts[0] == "("
        && texts[texts.len() - 1] == ")"
        && matching_close(&texts, 0) == texts.len() - 1
    {
        return true;
    }
    // identifier chain / member accesses / calls / indexers:
    // no top-level binary-ish operators beyond `.`, `?.`, calls `()`,
    // indexers `[]`, and `::`.
    let mut depth_paren = 0i32;
    let mut depth_bracket = 0i32;
    for text in &texts {
        match *text {
            "(" => depth_paren += 1,
            ")" => depth_paren -= 1,
            "[" => depth_bracket += 1,
            "]" => depth_bracket -= 1,
            _ if depth_paren == 0 && depth_bracket == 0 => {
                if matches!(
                    *text,
                    "+" | "-"
                        | "*"
                        | "/"
                        | "%"
                        | "=="
                        | "!="
                        | "<"
                        | ">"
                        | "<="
                        | ">="
                        | "&&"
                        | "||"
                        | "&"
                        | "|"
                        | "^"
                        | "="
                        | "?"
                        | "??"
                        | "=>"
                ) {
                    return false;
                }
            }
            _ => {}
        }
    }
    true
}

/// `Written` 的操作数判据（更宽松：含字面量与 object creation、
/// default、typeof 形）。token 近似：见 `is_simple_receiver_form`
/// 或单字面量/`new`/`default`/`typeof` 头。
pub fn is_written_operand_form(tokens: &[Token]) -> bool {
    if tokens.is_empty() {
        return false;
    }
    if is_simple_receiver_form(tokens) {
        return true;
    }
    let first = tokens[0].text.as_str();
    matches!(first, "new" | "default" | "typeof" | "sizeof") || is_literal_token(first)
}

fn is_literal_token(text: &str) -> bool {
    if text.is_empty() {
        return false;
    }
    let first = text.chars().next().unwrap();
    first.is_ascii_digit()
        || text.starts_with('"')
        || text.starts_with('\'')
        || text.starts_with('@')
        || matches!(text, "true" | "false" | "null")
}

/// Index of the token matching the opener at `open` (balanced, same
/// opener kind), or `texts.len()` when unbalanced.
pub fn matching_close(texts: &[&str], open: usize) -> usize {
    let (opener, closer) = match texts.get(open) {
        Some(&"(") => ("(", ")"),
        Some(&"[") => ("[", "]"),
        Some(&"{") => ("{", "}"),
        _ => return texts.len(),
    };
    let mut depth = 0i32;
    for (index, text) in texts.iter().enumerate().skip(open) {
        if *text == opener {
            depth += 1;
        } else if *text == closer {
            depth -= 1;
            if depth == 0 {
                return index;
            }
        }
    }
    texts.len()
}

/// C# `Receiver(expression)`: 简单形直接用，否则加括号。
pub fn receiver(stream: &TokenStream) -> TokenStream {
    if is_simple_receiver_form(&stream.tokens) {
        stream.clone()
    } else {
        parenthesize(stream)
    }
}

/// `( ... )` 包裹。
pub fn parenthesize(stream: &TokenStream) -> TokenStream {
    let mut tokens = vec![Token::new("(")];
    tokens.extend(stream.tokens.iter().cloned());
    tokens.push(Token::new(")"));
    TokenStream { tokens }
}

/// `(type)operand` cast wrapping (`SyntaxFactory.CastExpression`).
pub fn cast_expression(type_text: &str, operand: &TokenStream) -> TokenStream {
    let mut tokens = vec![Token::new("(")];
    tokens.extend(token_stream_from_text(type_text).tokens);
    tokens.push(Token::new(")"));
    tokens.extend(operand.tokens.iter().cloned());
    TokenStream { tokens }
}

/// `unchecked(operand)`(`SyntaxFactory.CheckedExpression(Unchecked)`).
pub fn unchecked_expression(operand: &TokenStream) -> TokenStream {
    let mut tokens = vec![Token::new("unchecked"), Token::new("(")];
    tokens.extend(operand.tokens.iter().cloned());
    tokens.push(Token::new(")"));
    TokenStream { tokens }
}

/// C# `Written(expression, to, type)`: 字符上下文里的整数常量写成字符；
/// 否则按操作数形加括号后强转，常量溢出目标时包 `unchecked(...)`。
pub fn written(
    expression: &TokenStream,
    to: &FixType,
    type_text: &str,
    model: &FixModel,
) -> TokenStream {
    // 字符上下文里的整数常量写成字符（`string.Join(44, …)`、`case 104:`）。
    if to.special_type == SpecialType::System_Char {
        if let Some(code) = numeric_literal_value(expression) {
            if (0x20..0x7F).contains(&code) {
                if let Some(character) = char::from_u32(code as u32) {
                    return token_stream_from_text(&format!(
                        "'{}'",
                        escape_char_literal(character)
                    ));
                }
            }
        }
    }
    let operand = if is_written_operand_form(&expression.tokens) {
        expression.clone()
    } else {
        parenthesize(expression)
    };
    let cast = cast_expression(type_text, &operand);
    // 常量溢出目标整数范围时（如 `(uint)-1`、`(byte)256`）必须包 `unchecked(...)`，否则编译报 CS0221。
    if constant_overflows_target(expression, to, model) {
        unchecked_expression(&cast)
    } else {
        cast
    }
}

fn escape_char_literal(character: char) -> String {
    match character {
        '\'' => "\\'".to_string(),
        '\\' => "\\\\".to_string(),
        _ => character.to_string(),
    }
}

/// Numeric literal token value（`Token.Value: int code` analog):
/// the single integer literal token at the span head.
pub fn numeric_literal_value(stream: &TokenStream) -> Option<i64> {
    if stream.tokens.len() != 1 {
        return None;
    }
    let text = &stream.tokens[0].text;
    parse_integer_literal(text)
}

fn parse_integer_literal(text: &str) -> Option<i64> {
    let cleaned: String = text.chars().filter(|c| *c != '_').collect();
    let trimmed = cleaned.trim_end_matches(['u', 'U', 'l', 'L']);
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        return i64::from_str_radix(hex, 16).ok();
    }
    if let Some(octal) = trimmed
        .strip_prefix("0o")
        .or_else(|| trimmed.strip_prefix("0O"))
    {
        return i64::from_str_radix(octal, 8).ok();
    }
    if let Some(binary) = trimmed
        .strip_prefix("0b")
        .or_else(|| trimmed.strip_prefix("0B"))
    {
        return i64::from_str_radix(binary, 2).ok();
    }
    trimmed.parse::<i64>().ok()
}

/// C# `ConstantOverflowsTarget(expression, to)`.
pub fn constant_overflows_target(expression: &TokenStream, to: &FixType, model: &FixModel) -> bool {
    let target_type = if to.type_kind == FixTypeKind::Enum {
        match to.enum_underlying {
            Some(underlying) => underlying,
            None => to.special_type,
        }
    } else {
        to.special_type
    };
    let _ = model;
    if !target_type.is_integral() && target_type != SpecialType::System_Char {
        return false;
    }
    let Some((signed, unsigned, is_unsigned)) = try_evaluate_integral_constant(expression) else {
        return false;
    };
    integral_overflows(target_type, signed, unsigned, is_unsigned)
}

fn integral_overflows(target: SpecialType, signed: i64, unsigned: u64, is_unsigned: bool) -> bool {
    match target {
        SpecialType::System_SByte => {
            if is_unsigned {
                unsigned > i8::MAX as u64
            } else {
                signed < i8::MIN as i64 || signed > i8::MAX as i64
            }
        }
        SpecialType::System_Byte => {
            if is_unsigned {
                unsigned > u8::MAX as u64
            } else {
                signed < 0 || signed > u8::MAX as i64
            }
        }
        SpecialType::System_Int16 => {
            if is_unsigned {
                unsigned > i16::MAX as u64
            } else {
                signed < i16::MIN as i64 || signed > i16::MAX as i64
            }
        }
        SpecialType::System_UInt16 => {
            if is_unsigned {
                unsigned > u16::MAX as u64
            } else {
                signed < 0 || signed > u16::MAX as i64
            }
        }
        SpecialType::System_Char => {
            if is_unsigned {
                unsigned > u16::MAX as u64
            } else {
                signed < 0 || signed > u16::MAX as i64
            }
        }
        SpecialType::System_Int32 => {
            if is_unsigned {
                unsigned > i32::MAX as u64
            } else {
                signed < i32::MIN as i64 || signed > i32::MAX as i64
            }
        }
        SpecialType::System_UInt32 => {
            if is_unsigned {
                unsigned > u32::MAX as u64
            } else {
                signed < 0 || signed > u32::MAX as i64
            }
        }
        SpecialType::System_Int64 => is_unsigned && unsigned > i64::MAX as u64,
        SpecialType::System_UInt64 => !is_unsigned && signed < 0,
        _ => false,
    }
}

/// C# `TryEvaluateIntegralConstant(expr, out signed, out unsigned,
/// out isUnsigned)`: literals, unary minus, bitwise not, parentheses.
pub fn try_evaluate_integral_constant(stream: &TokenStream) -> Option<(i64, u64, bool)> {
    let mut tokens: Vec<&Token> = stream.tokens.iter().collect();
    // strip outer parens
    loop {
        if tokens.len() >= 2 && tokens[0].text == "(" && tokens[tokens.len() - 1].text == ")" {
            let texts: Vec<&str> = tokens.iter().map(|t| t.text.as_str()).collect();
            if matching_close(&texts, 0) == texts.len() - 1 {
                tokens = tokens[1..tokens.len() - 1].to_vec();
                continue;
            }
        }
        break;
    }
    if tokens.len() == 1 {
        let text = &tokens[0].text;
        // signed integer types
        if let Some(value) = parse_signed_literal(text) {
            return Some((value, 0, false));
        }
        if let Some(value) = parse_unsigned_literal(text) {
            return Some((0, value, true));
        }
        return None;
    }
    if tokens.len() == 2 && tokens[0].text == "-" {
        let inner = TokenStream {
            tokens: tokens[1..].iter().map(|t| (*t).clone()).collect(),
        };
        let (signed_value, unsigned_value, is_unsigned) = try_evaluate_integral_constant(&inner)?;
        if !is_unsigned {
            return Some((signed_value.wrapping_neg(), 0, false));
        }
        if unsigned_value <= i64::MAX as u64 + 1 {
            return Some((-(unsigned_value as i64), 0, false));
        }
        return None;
    }
    if tokens.len() == 2 && tokens[0].text == "~" {
        let inner = TokenStream {
            tokens: tokens[1..].iter().map(|t| (*t).clone()).collect(),
        };
        let (signed_value, unsigned_value, is_unsigned) = try_evaluate_integral_constant(&inner)?;
        if is_unsigned {
            return Some((0, !unsigned_value, true));
        }
        return Some((!signed_value, 0, false));
    }
    None
}

fn parse_signed_literal(text: &str) -> Option<i64> {
    let value = parse_integer_literal(text)?;
    // unsigned-suffixed literals that overflow i64 are handled by the
    // unsigned path; a plain decimal that fits is signed here.
    Some(value)
}

fn parse_unsigned_literal(text: &str) -> Option<u64> {
    let lowered = text.trim_end_matches(['u', 'U']);
    let has_unsigned_suffix = lowered.len() != text.len();
    let unsigned_text = if has_unsigned_suffix {
        lowered.trim_end_matches(['l', 'L'])
    } else {
        text.trim_end_matches(['l', 'L'])
    };
    let cleaned: String = unsigned_text.chars().filter(|c| *c != '_').collect();
    if let Some(hex) = cleaned
        .strip_prefix("0x")
        .or_else(|| cleaned.strip_prefix("0X"))
    {
        return u64::from_str_radix(hex, 16).ok();
    }
    if let Some(binary) = cleaned
        .strip_prefix("0b")
        .or_else(|| cleaned.strip_prefix("0B"))
    {
        return u64::from_str_radix(binary, 2).ok();
    }
    if let Some(octal) = cleaned
        .strip_prefix("0o")
        .or_else(|| cleaned.strip_prefix("0O"))
    {
        return u64::from_str_radix(octal, 8).ok();
    }
    cleaned.parse::<u64>().ok()
}

// ---------------------------------------------------------------------------
// Cast() decision core.
/// <summary>写一次显式转换：编译器确认转换存在，且不是用户定义的（用户定义的转换会算东西，机器码里要有调用）。</summary>
// ---------------------------------------------------------------------------

/// `Cast` after the conversion classification: which edit to emit.
/// `value_is_object_creation` / `value_parent_is_single_local_init`
/// are the C# syntax-shape predicates; `local_uses_compatible` is the
/// downstream-use check result (AllowLossy short-circuits it to true
/// at the call site, as in C#).
#[derive(Clone, Debug)]
pub struct CastFacts {
    pub value_is_object_creation: bool,
    pub value_parent_is_single_local_init: bool,
    pub local_uses_compatible: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CastEdit {
    /// Wrap in `(type)` (via `Written`).
    CastViaWritten,
    /// Rename the object-creation type to the declared type.
    RenameCreationType,
    /// Retype the local declaration to the actual type.
    RetypeLocalDeclaration,
    /// `(type)(object)value` double cast.
    CastThroughObject,
    /// `(value ? 1 : 0)` conditional for bool→user-defined-int targets.
    BoolToConditional,
    /// `(int)value` for enum→user-defined-int targets.
    EnumToIntCast,
    /// `value.FirstMember` (struct-at-scalar-position, AllowLossy).
    FirstMemberAccess,
    /// No edit (conversion missing / user-defined / SafeOnly-rejected).
    None,
}

/// C# `Cast(value, from, to, ...)`: the full decision, in C# order —
/// same-generic-definition rename → local retype (open type param) →
/// through-object → bool/enum user-defined-int fallbacks → missing/
/// user-defined (first-member heuristic) → SafeOnly float→int and
/// interface→interface rejections → `Written`.
pub fn cast_decision(
    model: &FixModel,
    from_key: Option<&str>,
    to_key: Option<&str>,
    allow_lossy: bool,
    facts: &CastFacts,
) -> CastEdit {
    let (Some(from_key), Some(to_key)) = (from_key, to_key) else {
        return CastEdit::None;
    };
    let (Some(from), Some(to)) = (model.types.get(from_key), model.types.get(to_key)) else {
        return CastEdit::None;
    };
    if from.is_error || to.is_error || from_key == to_key {
        return CastEdit::None;
    }

    // 同一个泛型定义的另一个实例：SafeOnly 仅在任一侧含开放类型形参（泛型共享擦除）时重命名构造。
    if from.is_generic
        && to.is_generic
        && !from.original_definition_key.is_empty()
        && from.original_definition_key == to.original_definition_key
    {
        if facts.value_is_object_creation
            && (allow_lossy
                || model.mentions_type_parameter(from_key)
                || model.mentions_type_parameter(to_key))
        {
            return CastEdit::RenameCreationType;
        }
        // 局部按共享实例定的类型，初值说得出它实际是哪个实例。
        if facts.value_parent_is_single_local_init
            && (allow_lossy
                || (model.mentions_type_parameter(to_key) && facts.local_uses_compatible))
        {
            return CastEdit::RetypeLocalDeclaration;
        }
    }

    let conversion = model.classify(from_key, to_key);
    // 局部按共享代码里没代换的类型形参定了型（`T[] a = list.ToArray()`）：初值说的才是它。
    if !conversion.exists
        && model.mentions_type_parameter(to_key)
        && !model.mentions_type_parameter_only(from_key)
        && facts.value_parent_is_single_local_init
        && (allow_lossy || facts.local_uses_compatible)
    {
        return CastEdit::RetypeLocalDeclaration;
    }

    if !conversion.exists
        && from.is_reference_type
        && to.is_reference_type
        && can_cast_through_object(model, from_key, to_key, allow_lossy)
    {
        // 引用之间写不出直接转换（`object[]` 到 `T[]`）：经 object 转。
        return CastEdit::CastThroughObject;
    }

    // 写进去的是布尔 / 枚举，值类型有从 int 来的用户定义隐式转换（仅 AllowLossy 启用）。
    if allow_lossy && !conversion.exists {
        let int_key = "System.Int32";
        let int_conversion = model.classify(int_key, to_key);
        if int_conversion.is_implicit && int_conversion.is_user_defined {
            if from.special_type == SpecialType::System_Boolean {
                return CastEdit::BoolToConditional;
            }
            if from.type_kind == FixTypeKind::Enum {
                return CastEdit::EnumToIntCast;
            }
        }
    }

    if !conversion.exists || conversion.is_user_defined {
        // 结构体放在标量的位置上：寄存器里是它偏移 0 处的成员（仅 AllowLossy 启用启发式猜字段）。
        if allow_lossy
            && from.is_value_type
            && from.type_kind == FixTypeKind::Struct
            && first_member(model, from_key, to_key, 0).is_some()
        {
            return CastEdit::FirstMemberAccess;
        }
        return CastEdit::None;
    }

    // SafeOnly 拦截会悄悄改变语义或运行期抛异常的显式强转：
    // 1) 浮点到整数的截断强转；2) 互不继承的两个具体接口之间的跨接口强转。
    if !allow_lossy {
        if conversion.is_explicit
            && conversion.is_numeric
            && from.special_type.is_float()
            && !to.special_type.is_float()
        {
            return CastEdit::None;
        }
        if conversion.is_explicit
            && conversion.is_reference
            && from.type_kind == FixTypeKind::Interface
            && to.type_kind == FixTypeKind::Interface
            && !from.interface_keys.iter().any(|key| key == to_key)
            && !to.interface_keys.iter().any(|key| key == from_key)
        {
            return CastEdit::None;
        }
    }

    CastEdit::CastViaWritten
}

/// C# `FirstMember(from, to, compilation, model, position)`: 值类型
/// 第一个实例字段，能隐式转成 `to`、从这里访问得到。
pub fn first_member(
    model: &FixModel,
    from_key: &str,
    to_key: &str,
    position: usize,
) -> Option<String> {
    let first = model
        .members
        .iter()
        .find(|member| {
            member.field.is_some_and(|field| !field.is_static)
                && member.containing_type_key.as_deref() == Some(from_key)
        })
        .map(|member| member.key.clone())?;
    // member's type key rides on `type_key`
    let member_type = model
        .members
        .iter()
        .find(|member| member.key == first)
        .and_then(|member| member.type_key.clone())?;
    if model.classify(&member_type, to_key).is_implicit && model.is_accessible(position, &first) {
        Some(first)
    } else {
        None
    }
}

/// C# `HolderOf(type, method, arguments, model, position)`: 类型上唯一
/// 一个成员（字段或属性），它的类型有名字和实参个数都对得上的方法。
pub fn holder_of(
    model: &FixModel,
    type_key: &str,
    method: &str,
    arguments: usize,
    position: usize,
) -> Option<String> {
    let mut holders: Vec<String> = Vec::new();
    for current_key in model.base_chain(Some(type_key)) {
        for member in model
            .members
            .iter()
            .filter(|m| m.containing_type_key.as_deref() == Some(current_key.as_str()))
        {
            let member_type = match (member.field, member.property) {
                (Some(field), _) if !field.is_static => member.type_key.clone(),
                (_, Some(prop)) if !prop.is_indexer => member.type_key.clone(),
                _ => None,
            };
            let Some(member_type_key) = member_type else {
                continue;
            };
            let Some(member_type) = model.types.get(&member_type_key) else {
                continue;
            };
            if member_type.type_kind != FixTypeKind::Struct
                && member_type.type_kind != FixTypeKind::Class
                && member_type.type_kind != FixTypeKind::Interface
            {
                continue;
            }
            if !model.is_accessible(position, &member.key) {
                continue;
            }
            let has_method = model.members.iter().any(|candidate| {
                candidate.containing_type_key.as_deref() == Some(member_type_key.as_str())
                    && candidate.name == method
                    && candidate
                        .method
                        .is_some_and(|m| !m.is_static && m.parameter_count == arguments)
            });
            if has_method {
                holders.push(member.key.clone());
            }
        }
    }
    if holders.len() == 1 {
        Some(holders.into_iter().next().unwrap())
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Accessor-call rewriting (CS0571) + through-interface (CS0103/CS1061).
// ---------------------------------------------------------------------------

/// C# `CanRewriteAccessorCall(call, isIndexer)`: name-shape gate over
/// the invoked simple name and the argument count.
pub fn can_rewrite_accessor_call(name: &str, argc: usize, is_indexer: bool) -> bool {
    if name.is_empty() {
        return false;
    }
    if name == "get_Item" || (is_indexer && name.starts_with("get_")) {
        return argc >= 1;
    }
    if name == "set_Item" || (is_indexer && name.starts_with("set_")) {
        return argc >= 2;
    }
    if name.starts_with("get_") && name.len() > 4 {
        return argc == 0;
    }
    if name.starts_with("set_") && name.len() > 4 {
        return argc == 1;
    }
    if name.starts_with("add_") && name.len() > 4 {
        return argc == 1;
    }
    if name.starts_with("remove_") && name.len() > 7 {
        return argc == 1;
    }
    false
}

/// `get_Item`/`set_Item`/indexer accessor rewrite decision (C# first
/// two arms of `RewriteAccessorCall`): returns the rewritten stream
/// (`target[args…]` / `target[args…] = last`), or `None` to fall
/// through to the property/event arms.
pub fn rewrite_indexer_accessor(
    receiver: Option<TokenStream>,
    name: &str,
    args: &[TokenStream],
    is_indexer: bool,
) -> Option<TokenStream> {
    let target = receiver.unwrap_or_else(|| token_stream_from_text("this"));
    let target = strip_trivia(&target);
    if (name == "get_Item" || (is_indexer && name.starts_with("get_"))) && !args.is_empty() {
        let mut tokens = target.tokens;
        tokens.push(Token::new("["));
        let mut first = true;
        for arg in args {
            if !first {
                tokens.push(Token::new(","));
            }
            first = false;
            tokens.extend(arg.tokens.iter().cloned());
        }
        tokens.push(Token::new("]"));
        return Some(TokenStream { tokens });
    }
    if (name == "set_Item" || (is_indexer && name.starts_with("set_"))) && args.len() >= 2 {
        // `split_last()` returns `(last, rest)` — the value goes last.
        let (last, index_args) = args.split_last().unwrap();
        let mut tokens = target.tokens;
        tokens.push(Token::new("["));
        let mut first = true;
        for arg in index_args.iter() {
            if !first {
                tokens.push(Token::new(","));
            }
            first = false;
            tokens.extend(arg.tokens.iter().cloned());
        }
        tokens.push(Token::new("]"));
        tokens.push(Token::new("="));
        tokens.extend(last.tokens.iter().cloned());
        return Some(TokenStream { tokens });
    }
    None
}

/// `get_X`/`set_X` property rewrite arms.
pub fn rewrite_property_accessor(
    receiver: Option<TokenStream>,
    name: &str,
    args: &[TokenStream],
) -> Option<TokenStream> {
    if name.starts_with("get_") && args.is_empty() {
        let prop = CSharpNames::identifier(Some(&name[4..]), "Property");
        return Some(match receiver {
            Some(recv) => member_access(&strip_trivia(&recv), &prop),
            None => token_stream_from_text(&prop),
        });
    }
    if name.starts_with("set_") && args.len() == 1 {
        let prop = CSharpNames::identifier(Some(&name[4..]), "Property");
        let lhs = match receiver {
            Some(recv) => member_access(&strip_trivia(&recv), &prop),
            None => token_stream_from_text(&prop),
        };
        let mut tokens = lhs.tokens;
        tokens.push(Token::new("="));
        tokens.extend(strip_trivia(&args[0]).tokens);
        return Some(TokenStream { tokens });
    }
    None
}

/// `add_X`/`remove_X` event rewrite arm (`+=`/`-=`).
pub fn rewrite_event_accessor(
    receiver: Option<TokenStream>,
    name: &str,
    args: &[TokenStream],
) -> Option<TokenStream> {
    let is_add = name.starts_with("add_");
    let is_remove = name.starts_with("remove_");
    if !(is_add || is_remove) || args.len() != 1 {
        return None;
    }
    let suffix = if is_add { &name[4..] } else { &name[7..] };
    let ev_name = CSharpNames::identifier(Some(suffix), "Event");
    let lhs = match receiver {
        Some(recv) => member_access(&strip_trivia(&recv), &ev_name),
        None => token_stream_from_text(&ev_name),
    };
    let mut tokens = lhs.tokens;
    tokens.push(Token::new(if is_add { "+=" } else { "-=" }));
    tokens.extend(strip_trivia(&args[0]).tokens);
    Some(TokenStream { tokens })
}

/// `receiver.name` member access.
pub fn member_access(receiver: &TokenStream, name: &str) -> TokenStream {
    let mut tokens = receiver.tokens.clone();
    tokens.push(Token::new("."));
    tokens.extend(token_stream_from_text(name).tokens);
    TokenStream { tokens }
}

/// WithoutTrivia analog (drop every token's trivia).
pub fn strip_trivia(stream: &TokenStream) -> TokenStream {
    TokenStream {
        tokens: stream
            .tokens
            .iter()
            .map(|token| Token {
                text: token.text.clone(),
                leading: Vec::new(),
                trailing: Vec::new(),
            })
            .collect(),
    }
}

/// C# `ThroughInterface(receiver, declaring, name, ...)`: `((IFace)recv).Name`.
pub fn through_interface(
    receiver: &TokenStream,
    interface_type_text: &str,
    name_stream: &TokenStream,
) -> TokenStream {
    let plain = strip_trivia(receiver);
    let inner = if is_simple_interface_receiver(&plain.tokens) {
        plain.clone()
    } else {
        parenthesize(&plain)
    };
    let cast = cast_expression(interface_type_text, &inner);
    member_access(
        &parenthesize(&cast),
        &stream_to_source(&strip_trivia(name_stream)),
    )
}

/// `ThroughInterface` operand-form test (C#:
/// IdentifierName/This/MemberAccess/Invocation/ElementAccess/Parenthesized).
fn is_simple_interface_receiver(tokens: &[Token]) -> bool {
    is_simple_receiver_form(tokens)
}

// ---------------------------------------------------------------------------
// WithAccess / AddAsyncModifier / StartsWithDefaultAssignment /
// AllocateFreshCopyName / MayHaveSideEffects / IsSafeDuplicableHolder.
// ---------------------------------------------------------------------------

/// C# access-modifier token names.
pub const ACCESS_MODIFIER_TEXTS: &[&str] = &["public", "protected", "internal", "private"];

/// C# `WithAccess(member, accessibility)`: strip access modifiers,
/// prepend the target access tokens, keep the rest.
pub fn with_access_tokens(
    modifiers: &[String],
    accessibility: crate::export_access_widening::Accessibility,
) -> Vec<String> {
    use crate::export_access_widening::Accessibility;
    let access: Vec<&str> = match accessibility {
        Accessibility::Public => vec!["public"],
        Accessibility::Internal => vec!["internal"],
        Accessibility::ProtectedOrInternal => vec!["protected", "internal"],
        Accessibility::ProtectedAndInternal => vec!["private", "protected"],
        _ => vec!["protected"],
    };
    let mut out: Vec<String> = access.iter().map(|t| t.to_string()).collect();
    for token in modifiers {
        if !ACCESS_MODIFIER_TEXTS.contains(&token.as_str()) {
            out.push(token.clone());
        }
    }
    out
}

/// Modifier-run split (leading keyword tokens).
pub fn modifier_run_of(tokens: &[Token]) -> usize {
    let mut index = 0;
    while index < tokens.len() {
        let text = tokens[index].text.trim_start_matches('@');
        if matches!(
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
        ) {
            index += 1;
        } else {
            break;
        }
    }
    index
}

/// `WithAccess` over a member declaration stream.
pub fn with_access_stream(
    stream: &TokenStream,
    accessibility: crate::export_access_widening::Accessibility,
) -> TokenStream {
    let run = modifier_run_of(&stream.tokens);
    let modifiers: Vec<String> = stream.tokens[..run]
        .iter()
        .map(|t| t.text.clone())
        .collect();
    let replaced = with_access_tokens(&modifiers, accessibility);
    let mut tokens: Vec<Token> = replaced.iter().map(|t| Token::new(t.clone())).collect();
    tokens.extend(stream.tokens[run..].iter().cloned());
    TokenStream { tokens }
}

/// C# `AddAsyncModifier` (method/local-function form): insert `async`
/// before `partial` when present, else append to the modifier run;
/// no-op when `async` already present. Lambda/anonymous forms are
/// handled by [`add_async_to_lambda_stream`] (the `async` keyword
/// slot before the parameter list / `=>`).
pub fn add_async_modifier_stream(stream: &TokenStream) -> TokenStream {
    let texts: Vec<&str> = stream.tokens.iter().map(|t| t.text.as_str()).collect();
    if texts.iter().any(|t| *t == "async") {
        // Lambda forms: `async` may sit in the async-keyword slot
        // (before `(` / identifier param); a member-level `async`
        // token anywhere already counts — mirror that.
        return stream.clone();
    }
    let run = modifier_run_of(&stream.tokens);
    let modifiers: Vec<String> = stream.tokens[..run]
        .iter()
        .map(|t| t.text.clone())
        .collect();
    let partial_index = modifiers.iter().position(|m| m == "partial");
    let mut out_modifiers: Vec<String> = modifiers.clone();
    match partial_index {
        Some(index) => out_modifiers.insert(index, "async".to_string()),
        None => out_modifiers.push("async".to_string()),
    }
    let mut tokens: Vec<Token> = out_modifiers
        .iter()
        .map(|t| Token::new(t.clone()))
        .collect();
    tokens.extend(stream.tokens[run..].iter().cloned());
    TokenStream { tokens }
}

/// Lambda/anonymous-method `async` slot (C# `WithAsyncKeyword`):
/// insert the `async` token at the head of the lambda token span.
pub fn add_async_to_lambda_stream(stream: &TokenStream) -> TokenStream {
    let texts: Vec<&str> = stream.tokens.iter().map(|t| t.text.as_str()).collect();
    if texts.first() == Some(&"async") {
        return stream.clone();
    }
    let mut tokens = vec![Token::new("async")];
    tokens.extend(stream.tokens.iter().cloned());
    TokenStream { tokens }
}

/// C# `StartsWithDefaultAssignment(block, escapedName)`: first
/// statement is `<name> = default;` (name compared `@`-stripped).
pub fn starts_with_default_assignment(block_tokens: &[Token], escaped_name: &str) -> bool {
    // first statement tokens up to the first top-level `;`
    let mut depth = 0i32;
    let mut end: Option<usize> = None;
    for (index, token) in block_tokens.iter().enumerate() {
        match token.text.as_str() {
            "{" => depth += 1,
            "}" => depth -= 1,
            ";" if depth == 0 => {
                end = Some(index);
                break;
            }
            _ => {}
        }
    }
    let Some(end) = end else { return false };
    let statement = &block_tokens[..end];
    if statement.len() != 3 {
        return false;
    }
    statement[0].text.trim_start_matches('@') == escaped_name.trim_start_matches('@')
        && statement[1].text == "="
        && statement[2].text == "default"
}

/// C# `AllocateFreshCopyName(statement, model)`: `copy`, `copy1`, …
/// first name not in the used set (lookup symbols + all declarator /
/// designation / parameter / local-function / catch names in the body).
pub fn allocate_fresh_copy_name(used_names: &HashSet<String>) -> String {
    if !used_names.contains("copy") {
        return "copy".to_string();
    }
    for i in 1.. {
        let candidate = format!("copy{i}");
        if !used_names.contains(&candidate) {
            return candidate;
        }
    }
    unreachable!()
}

/// Collects declared names from a body token span (C# declarator /
/// designation / foreach / catch / parameter / local-function scan):
/// identifiers immediately following `catch (`, `(`, or acting as
/// declarators (`<ident> =`, `<ident> ;`, `<ident> ,` at statement
/// level) — approximation stated in the module docs.
pub fn collect_declared_names(tokens: &[Token]) -> HashSet<String> {
    let mut used = HashSet::new();
    let texts: Vec<&str> = tokens.iter().map(|t| t.text.as_str()).collect();
    for (index, text) in texts.iter().enumerate() {
        let is_ident = !text.is_empty()
            && (text.starts_with('@')
                || text
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_alphabetic() || c == '_'))
            && text
                .chars()
                .all(|c| c.is_alphanumeric() || c == '_' || c == '@');
        if !is_ident {
            continue;
        }
        let next = texts.get(index + 1).copied();
        let prev = if index > 0 {
            Some(texts[index - 1])
        } else {
            None
        };
        let declarator_like = matches!(next, Some("=") | Some(";") | Some(",") | Some(")"))
            && matches!(prev, None | Some(";") | Some("{") | Some("(") | Some(","));
        if declarator_like {
            used.insert(text.trim_start_matches('@').to_string());
        }
    }
    used
}

/// C# `MayHaveSideEffects(expr)`: invocation / object creation /
/// assignment / await / pre-post inc-dec anywhere in the span.
pub fn may_have_side_effects(tokens: &[Token]) -> bool {
    let texts: Vec<&str> = tokens.iter().map(|t| t.text.as_str()).collect();
    let mut index = 0;
    while index < texts.len() {
        match texts[index] {
            "await" => return true,
            "++" | "--" => return true,
            "=" | "+=" | "-=" | "*=" | "/=" | "%=" | "??=" => return true,
            "(" => {
                // invocation: `(` immediately follows an identifier-ish token
                if index > 0 {
                    let prev = texts[index - 1];
                    if prev == ")" || prev == "]" || statements_identifierish(prev) {
                        // exclude `if (`/`while (`/`for (`/`catch (`/`switch (`
                        if !matches!(
                            prev,
                            "if" | "while"
                                | "for"
                                | "foreach"
                                | "catch"
                                | "switch"
                                | "using"
                                | "lock"
                                | "return"
                                | "sizeof"
                                | "typeof"
                        ) {
                            return true;
                        }
                    }
                }
            }
            "new" => {
                // object creation: `new` followed (after optional type) by `(` or `{`
                return true;
            }
            _ => {}
        }
        index += 1;
    }
    false
}

fn statements_identifierish(text: &str) -> bool {
    !text.is_empty()
        && (text.starts_with('@')
            || text
                .chars()
                .next()
                .is_some_and(|c| c.is_alphabetic() || c == '_'))
}

// ---------------------------------------------------------------------------
// Quaternion.FromEulerRad rewrite (CS0117/CS0122 helper).
// ---------------------------------------------------------------------------

/// C# `ScaleDeg(expr, rad2Deg)`: `0`-family texts collapse to `0f`;
/// simple forms get ` * Rad2Deg` unparenthesized, others parenthesized.
pub fn scale_deg(expr_text: &str, is_simple_form: bool, rad2deg: &str) -> String {
    let text = expr_text.trim();
    if matches!(text, "0" | "0f" | "0F" | "0.0f" | "0.0F" | "-0f" | "-0.0f") {
        return "0f".to_string();
    }
    if is_simple_form {
        format!("{text} * {rad2deg}")
    } else {
        format!("({text}) * {rad2deg}")
    }
}

/// C# `TryRewriteQuaternionFromEulerRad` replacement text:
/// `quat.Euler(scaled…)` — three-arg form when `hasEuler3` and the
/// argument is `new Vector3(ax, ay, az)`, else one-arg scaled form.
pub fn quaternion_euler_replacement(
    receiver_text: &str,
    single_arg_text: &str,
    vector3_args: Option<(&str, &str, &str)>,
    has_euler3: bool,
    has_euler1: bool,
) -> Option<String> {
    const RAD2DEG: &str = "global::UnityEngine.Mathf.Rad2Deg";
    if has_euler3 {
        if let Some((ax, ay, az)) = vector3_args {
            return Some(format!(
                "{}.Euler({}, {}, {})",
                receiver_text.trim(),
                scale_deg(ax, simple_form_of(ax), RAD2DEG),
                scale_deg(ay, simple_form_of(ay), RAD2DEG),
                scale_deg(az, simple_form_of(az), RAD2DEG),
            ));
        }
    }
    if has_euler1 {
        return Some(format!(
            "{}.Euler(({}) * {})",
            receiver_text.trim(),
            single_arg_text.trim(),
            RAD2DEG
        ));
    }
    None
}

fn simple_form_of(text: &str) -> bool {
    let stream = token_stream_from_text(text);
    is_simple_receiver_form(&stream.tokens)
}

/// CS0214 unsafe marking helpers (C# `CSharpUnsafeContexts.MarkMember` /
/// `WrapStatementUnsafe` / `ContainsAwait`):
/// member forms get the `unsafe` modifier (unless `async`);
/// statement form wraps in `unsafe { ... }` unless already unsafe or
/// containing `await`.
pub fn mark_member_unsafe_stream(stream: &TokenStream) -> TokenStream {
    CSharpUnsafeContexts::mark_member_declaration(stream)
}

/// `unsafe { stmt }` wrapping (statement already unsafe or awaiting
/// `await` → unchanged).
pub fn wrap_statement_unsafe_stream(stream: &TokenStream) -> TokenStream {
    CSharpUnsafeContexts::wrap_statement_unsafe(stream)
}

/// `ContainsAwait` analog: an `await` token not nested in a lambda
/// (brace-depth tracked lambda scopes are approximated by skipping
/// `=>` bodies at the same depth).
pub fn contains_await(texts: &[&str]) -> bool {
    let tokens: Vec<Token> = texts.iter().map(|text| Token::new(*text)).collect();
    CSharpUnsafeContexts::contains_await_tokens(&tokens)
}

// ---------------------------------------------------------------------------
// CS0149 SelectedCall, CS0019 Operands, CS0121 scoring,
// CS9342 expected-result-type (token/fact decisions).
// ---------------------------------------------------------------------------

/// C# `SelectedCall(statement)`: `(i switch { 0 => A, _ => B })(x);`
/// 写成 `switch (i) { case 0: A(x); break; … }`。Token version over the
/// statement stream; non-matching shapes return the stream unchanged.
pub fn selected_call_stream(statement: &TokenStream) -> TokenStream {
    let stream = strip_trivia(statement);
    let texts: Vec<&str> = stream.tokens.iter().map(|t| t.text.as_str()).collect();
    // find `switch`
    let Some(switch_index) = texts.iter().position(|t| *t == "switch") else {
        return stream.clone();
    };
    // governing expression: tokens between the `(` before `switch`
    // (the parenthesized switch expression head) and `switch`.
    let open_paren = (0..switch_index).rev().find(|i| texts[*i] == "(");
    let Some(open_paren) = open_paren else {
        return stream.clone();
    };
    let governing: Vec<Token> = stream.tokens[open_paren + 1..switch_index].to_vec();
    // switch arms braces
    let Some(arms_open) = texts.iter().position(|t| *t == "{") else {
        return stream.clone();
    };
    if arms_open < switch_index {
        return stream.clone();
    }
    let arms_close = matching_close(&texts, arms_open);
    if arms_close >= texts.len() {
        return stream.clone();
    }
    // invocation args after `)(`: the `(` following arms_close's `)`.
    let args_open = (arms_close + 1..texts.len()).find(|i| texts[*i] == "(");
    let Some(args_open) = args_open else {
        return stream.clone();
    };
    let args_close = matching_close(&texts, args_open);
    if args_close >= texts.len() {
        return stream.clone();
    }
    let args: Vec<Token> = stream.tokens[args_open + 1..args_close].to_vec();
    // split arms at top-level commas
    let mut sections: Vec<TokenStream> = Vec::new();
    let mut arm_start = arms_open + 1;
    let mut depth = 0i32;
    let mut arm_spans: Vec<(usize, usize)> = Vec::new();
    for index in arms_open + 1..arms_close {
        match texts[index] {
            "(" | "[" | "{" => depth += 1,
            ")" | "]" | "}" => depth -= 1,
            "," if depth == 0 => {
                arm_spans.push((arm_start, index));
                arm_start = index + 1;
            }
            _ => {}
        }
    }
    arm_spans.push((arm_start, arms_close));
    for (start, end) in arm_spans {
        if start >= end {
            continue;
        }
        let arm_texts = &texts[start..end];
        let Some(arrow) = arm_texts.iter().position(|t| *t == "=>") else {
            continue;
        };
        let pattern = &arm_texts[..arrow];
        let expr_tokens: Vec<Token> = stream.tokens[start + arrow + 1..end].to_vec();
        let mut section = Vec::new();
        if pattern.len() == 1 && is_constant_pattern_token(pattern[0]) {
            section.push(Token::new("case"));
            section.push(Token::new(pattern[0].to_string()));
            section.push(Token::new(":"));
        } else {
            section.push(Token::new("default"));
            section.push(Token::new(":"));
        }
        section.extend(expr_tokens);
        section.push(Token::new("("));
        section.extend(args.iter().cloned());
        section.push(Token::new(")"));
        section.push(Token::new(";"));
        section.push(Token::new("break"));
        section.push(Token::new(";"));
        sections.push(TokenStream { tokens: section });
    }
    let mut out = vec![Token::new("switch"), Token::new("(")];
    out.extend(governing);
    out.push(Token::new(")"));
    out.push(Token::new("{"));
    for section in sections {
        out.extend(section.tokens);
    }
    out.push(Token::new("}"));
    TokenStream { tokens: out }
}

fn is_constant_pattern_token(text: &str) -> bool {
    !text.is_empty()
        && (text
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_digit() || c == '"')
            || matches!(text, "true" | "false" | "null"))
}

/// CS0019 `Operands` decision (C# switch-arm order):
/// coalesce → enum-vs-int equality → reference-equality-via-object
/// (AllowLossy only, both non-UnityObject, no custom equality).
#[derive(Clone, Debug, PartialEq)]
pub enum OperandsEdit {
    /// `??`: cast left to the common base (or `object`).
    CoalesceLeftToCommonBase { common_base_key: Option<String> },
    /// Enum vs int equality: cast the enum side to the int type.
    EnumSideToInt { enum_on_left: bool },
    /// Reference equality via `(object)` on both sides.
    ReferenceEqualityViaObject,
}

pub fn operands_decision(
    model: &FixModel,
    operator_text: &str,
    left_key: &str,
    right_key: &str,
    allow_lossy: bool,
) -> Option<OperandsEdit> {
    let (Some(left), Some(right)) = (model.types.get(left_key), model.types.get(right_key)) else {
        return None;
    };
    if left.is_error || right.is_error {
        return None;
    }
    if operator_text == "??" && left.is_reference_type && right.is_reference_type {
        return Some(OperandsEdit::CoalesceLeftToCommonBase {
            common_base_key: common_base(model, left_key, right_key),
        });
    }
    let is_equality = matches!(operator_text, "==" | "!=");
    if is_equality
        && ((left.type_kind == FixTypeKind::Enum && right.special_type.is_integral())
            || (right.type_kind == FixTypeKind::Enum && left.special_type.is_integral()))
    {
        return Some(OperandsEdit::EnumSideToInt {
            enum_on_left: left.type_kind == FixTypeKind::Enum,
        });
    }
    if is_equality
        && allow_lossy
        && left.is_reference_type
        && right.is_reference_type
        && !is_unity_engine_object(model, left_key)
        && !is_unity_engine_object(model, right_key)
        && !has_custom_equality(model, left_key)
        && !has_custom_equality(model, right_key)
    {
        return Some(OperandsEdit::ReferenceEqualityViaObject);
    }
    None
}

/// CS0121 `Ambiguous` candidate scoring (C# `OrderByDescending` weight):
/// decimal 9, double 8, float 7, int64/uint64 6, int32/uint32 5, else 0.
pub fn ambiguous_parameter_weight(special: SpecialType) -> i32 {
    match special {
        SpecialType::System_Decimal => 9,
        SpecialType::System_Double => 8,
        SpecialType::System_Single => 7,
        SpecialType::System_Int64 | SpecialType::System_UInt64 => 6,
        SpecialType::System_Int32 | SpecialType::System_UInt32 => 5,
        _ => 0,
    }
}

/// Picks the highest-scoring candidate whose parameter count matches
/// `argc` (C# `FirstOrDefault` after `OrderByDescending` — stable, so
/// ties keep declaration order).
pub fn choose_ambiguous_candidate(candidates: &[Vec<SpecialType>], argc: usize) -> Option<usize> {
    let mut best: Option<(usize, i32)> = None;
    for (index, parameters) in candidates.iter().enumerate() {
        if parameters.len() != argc {
            continue;
        }
        let score: i32 = parameters
            .iter()
            .map(|p| ambiguous_parameter_weight(*p))
            .sum();
        match best {
            Some((_, best_score)) if score <= best_score => {}
            _ => best = Some((index, score)),
        }
    }
    best.map(|(index, _)| index)
}

/// CS9342 `ExpectedResultType` outcome: which operand side the
/// preferred result type equals (`None` → C# falls back to left).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreferredSide {
    Left,
    Right,
    None,
}

pub fn preferred_side(
    candidate_key: Option<&str>,
    left_key: &str,
    right_key: &str,
) -> PreferredSide {
    match candidate_key {
        Some(key) if key == left_key => PreferredSide::Left,
        Some(key) if key == right_key => PreferredSide::Right,
        _ => PreferredSide::None,
    }
}

/// C# `IsInteger(type)` (the CS0019 helper, distinct from `IsIntegral`
/// by including only the 8 integer special types — same set).
pub fn is_integer_type(ty: &FixType) -> bool {
    ty.special_type.is_integral()
}

// ---------------------------------------------------------------------------
// Note() cascade + Apply rounds driver.
// ---------------------------------------------------------------------------

/// One planned fix at a token span (C# `nodes[node] = edit`).
#[derive(Clone, Debug)]
pub struct FixEdit {
    pub span_start: usize,
    pub span_end: usize,
    pub replacement: TokenStream,
}

/// Everything `Note` reads off the diagnostic node / semantic model
/// before deciding (sidecar-pre-resolved; C# reads them inline).
#[derive(Clone, Debug, Default)]
pub struct NoteFacts {
    pub value_type_key: Option<String>,
    pub converted_type_key: Option<String>,
    pub parameter_type_key: Option<String>,
    pub argument_is_ref_or_out: bool,
    pub is_discarded_expression: bool,
    pub underscore_in_scope: bool,
    pub is_indexer_accessor: bool,
    pub explicit_interface_type_key: Option<String>,
    pub explicit_interface_member_is_readonly: bool,
    pub overridden_accessibility: Option<crate::export_access_widening::Accessibility>,
    pub overridden_foreign_without_access: bool,
    pub cs0030_scalar_first_member: Option<String>,
    pub enclosing_method_type_parameter: Option<String>,
    pub unsafe_type_available: bool,
    pub duplicate_in_same_section: bool,
    pub cs7036_missing_count: Option<usize>,
    pub cs1729_base_has_parameterless: bool,
    pub cs0165_local_declarator: bool,
}

/// The `ExportCompileFixes` facade.
pub struct ExportCompileFixes;

impl ExportCompileFixes {
    /// C# `MaxRounds = 5`.
    pub const MAX_ROUNDS: usize = 5;

    /// C# `s_trace` (env read by caller in C#): check the env var.
    pub fn trace_enabled() -> bool {
        khymics_passes::cached_env!("IL2CPP_TRACE_COMPILEFIX") == Some("1")
    }

    /// C# `Apply(trees, references, write, mode)`: rounds of
    /// Note-to-replacements. Sidecar supplies diagnostics per round.
    pub fn apply_rounds(
        trees: &mut [(String, TokenStream)],
        mode: ExportCompileFixMode,
        diagnostics_for_round: &dyn Fn(
            usize,
            &[(String, TokenStream)],
        ) -> Vec<(String, FixDiagnostic, NoteFacts)>,
        apply_edit: &dyn Fn(&TokenStream, &FixEdit) -> TokenStream,
    ) -> usize {
        let mut total = 0usize;
        for round in 0..Self::MAX_ROUNDS {
            let snapshot: Vec<(String, TokenStream)> =
                trees.iter().map(|(p, s)| (p.clone(), s.clone())).collect();
            let notes = diagnostics_for_round(round, &snapshot);
            if notes.is_empty() {
                break;
            }
            let index_of: HashMap<String, usize> = trees
                .iter()
                .enumerate()
                .map(|(i, (path, _))| (path.clone(), i))
                .collect();
            let mut planned: Vec<(usize, FixEdit)> = Vec::new();
            for (path, diagnostic, facts) in &notes {
                if diagnostic.severity != FixSeverity::Error || diagnostic.is_companion_tree {
                    continue;
                }
                let Some(tree_index) = index_of.get(path) else {
                    continue;
                };
                if let Some(edit) = Self::note(diagnostic, facts, mode.allow_lossy()) {
                    planned.push((*tree_index, edit));
                }
            }
            if planned.is_empty() {
                break;
            }
            total += planned.len();
            planned.sort_by_key(|(_, edit)| std::cmp::Reverse(edit.span_start));
            for (tree_index, edit) in planned {
                let stream = apply_edit(&trees[tree_index].1, &edit);
                trees[tree_index].1 = stream;
            }
        }
        total
    }

    /// C# `Errors(trees, baseDirectory, references, companions)`:
    /// format every error not on a companion tree.
    pub fn errors(
        diagnostics: &[FixDiagnostic],
        relative_path_of: &dyn Fn(&str) -> Option<String>,
    ) -> Vec<String> {
        diagnostics
            .iter()
            .filter(|d| d.severity == FixSeverity::Error && !d.is_companion_tree)
            .map(|d| {
                let relative = relative_path_of(&d.path);
                format_error_line(d, relative.as_deref())
            })
            .collect()
    }

    /// C# `Note(...)`: the per-diagnostic switch. `facts` pre-resolve
    /// every semantic read the C# arm performs; arms needing richer
    /// facts carry them in `NoteFacts` (see module docs). Arms whose
    /// C# body is a block splice (CS0177/CS0161) or a model-heavy walk
    /// (CS0221/CS0214/CS0103/CS1061/CS0507/CS403x/CS0023/CS0030/
    /// CS0019/CS0121/CS9342/CS0149/CS0571/CS1612/CS0233) return `None`
    /// here and are driven by `note_with_model` / the helpers above.
    pub fn note(
        diagnostic: &FixDiagnostic,
        facts: &NoteFacts,
        allow_lossy: bool,
    ) -> Option<FixEdit> {
        let span = (diagnostic.span_start, diagnostic.span_end);
        let edit = |replacement: TokenStream| FixEdit {
            span_start: span.0,
            span_end: span.1,
            replacement,
        };
        match diagnostic.id.as_str() {
            "CS0165" => {
                if facts.cs0165_local_declarator {
                    Some(edit(token_stream_from_text("= default")))
                } else {
                    None
                }
            }
            "CS0201" => {
                if facts.is_discarded_expression && !facts.underscore_in_scope {
                    Some(edit(token_stream_from_text("_ = default")))
                } else {
                    None
                }
            }
            "CS7036" => {
                if allow_lossy {
                    if let Some(missing) = facts.cs7036_missing_count {
                        let args = (0..missing)
                            .map(|_| "default")
                            .collect::<Vec<_>>()
                            .join(", ");
                        let mut tokens: Vec<Token> = Vec::new();
                        if missing > 0 {
                            tokens.push(Token::new(","));
                        }
                        tokens.extend(token_stream_from_text(&args).tokens);
                        Some(edit(TokenStream { tokens }))
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            "CS1729" => {
                if allow_lossy && facts.cs1729_base_has_parameterless {
                    Some(edit(TokenStream::new()))
                } else {
                    None
                }
            }
            "CS0311" => {
                if allow_lossy {
                    if let Some(own) = &facts.enclosing_method_type_parameter {
                        Some(edit(token_stream_from_text(&format!("<{own}>"))))
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            "CS8120" | "CS0152" => {
                if facts.duplicate_in_same_section || allow_lossy {
                    Some(edit(TokenStream::new()))
                } else {
                    None
                }
            }
            "CS0266" | "CS0029" | "CS0031" | "CS1503" | "CS0221" | "CS0177" | "CS0161"
            | "CS0214" | "CS0117" | "CS0122" | "CS0103" | "CS1061" | "CS0507" | "CS4032"
            | "CS4033" | "CS4034" | "CS4035" | "CS0023" | "CS0030" | "CS0019" | "CS0121"
            | "CS9342" | "CS0149" | "CS0571" | "CS1612" | "CS0233" | "CS0208" => None,
            _ => None,
        }
    }

    /// Model-aware cast stream builder (C# `Cast` to token stream):
    /// applies `cast_decision` and renders the chosen edit.
    pub fn cast_stream_for(
        value: &TokenStream,
        model: &FixModel,
        from_key: Option<&str>,
        to_key: Option<&str>,
        to_type_text: &str,
        allow_lossy: bool,
        facts: &CastFacts,
    ) -> Option<TokenStream> {
        match cast_decision(model, from_key, to_key, allow_lossy, facts) {
            CastEdit::CastViaWritten => {
                let to = model.types.get(to_key?).cloned()?;
                Some(written(value, &to, to_type_text, model))
            }
            CastEdit::CastThroughObject => Some(cast_expression(
                to_type_text,
                &cast_expression("object", &receiver(value)),
            )),
            CastEdit::BoolToConditional => {
                let inner = parenthesize(value);
                let mut tokens = inner.tokens;
                tokens.push(Token::new("?"));
                tokens.extend(token_stream_from_text("1").tokens);
                tokens.push(Token::new(":"));
                tokens.extend(token_stream_from_text("0").tokens);
                Some(parenthesize(&TokenStream { tokens }))
            }
            CastEdit::EnumToIntCast => Some(cast_expression("int", &receiver(value))),
            CastEdit::FirstMemberAccess => {
                let member = first_member(model, from_key.unwrap_or(""), to_key?, 0)?;
                let member_name = model
                    .members
                    .iter()
                    .find(|m| m.key == member)
                    .map(|m| m.name.clone())?;
                Some(member_access(
                    &receiver(value),
                    &CSharpNames::identifier(Some(&member_name), "member"),
                ))
            }
            CastEdit::RenameCreationType | CastEdit::RetypeLocalDeclaration | CastEdit::None => {
                None
            }
        }
    }
}
