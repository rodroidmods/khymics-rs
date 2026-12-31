//! Port of `Khymics.Decompiler/Emit/CSharpTypeRenderer.cs`.
//!
//! Roslyn mapping: C# builds a `TypeSyntax` via `SyntaxFactory.ParseTypeName` over the
//! rendered name string; Rust produces a `khymics_cst::TokenStream` from that same
//! rendered name (the sidecar re-parses and normalizes whitespace), so the rendered
//! name string itself — `render_name` — is ported 1:1 and the token stream is derived
//! from it by `token_stream_from_text`.
//!
//! ThreadStatic/AsyncLocal mapping: C# keeps the shared-type-parameter scope in two
//! `AsyncLocal` fields (`s_sharedTypeParameterName`, `s_noTypeParametersInScope`).
//! Rust has no async-local storage; they are mapped to `thread_local!` cells below.
//! Emission in the Rust pipeline is synchronous per thread, so the observable
//! behaviour matches; what is lost is flow across `await` points (the C# value would
//! travel with the `ExecutionContext`, the Rust value stays on the thread). The
//! restore guard mirrors `SharedTypeParameterRestore : IDisposable`: dropping it
//! (or calling `restore`) puts the previous values back.

use std::cell::RefCell;
use std::sync::Arc;

use super::csharp_coercion::CSharpCoercion;
use super::csharp_names::CSharpNames;
use khymics_core::ir::{ManagedArrayType, Signedness, TypeConstraint};
use khymics_core::model::TypeKey;
use khymics_passes::semantics::fully_shared_generic_abi::{ANY_TYPE_NAME, STRUCT_TYPE_NAME};
use khymics_passes::semantics::unmanaged_pointer_typing::UnmanagedPointerTyping;

use khymics_cst::{Token, TokenStream, Trivia};

thread_local! {
    /// C# `AsyncLocal<string?> s_sharedTypeParameterName`.
    static SHARED_TYPE_PARAMETER_NAME: RefCell<Option<String>> = RefCell::new(None);
    /// C# `AsyncLocal<bool> s_noTypeParametersInScope`.
    static NO_TYPE_PARAMETERS_IN_SCOPE: RefCell<bool> = RefCell::new(false);
}

fn shared_type_parameter_name() -> Option<String> {
    SHARED_TYPE_PARAMETER_NAME.with(|cell| cell.borrow().clone())
}

fn no_type_parameters_in_scope() -> bool {
    NO_TYPE_PARAMETERS_IN_SCOPE.with(|cell| *cell.borrow())
}

/// C# `SharedTypeParameterRestore : IDisposable`: disposing restores the previous
/// scope values. Rust RAII: drop (or `restore`) does the same.
pub struct SharedTypeParameterRestore {
    previous_name: Option<Option<String>>,
    previous_no_params: Option<bool>,
}

impl SharedTypeParameterRestore {
    pub fn restore(&mut self) {
        if let Some(name) = self.previous_name.take() {
            SHARED_TYPE_PARAMETER_NAME.with(|cell| *cell.borrow_mut() = name);
        }
        if let Some(no_params) = self.previous_no_params.take() {
            NO_TYPE_PARAMETERS_IN_SCOPE.with(|cell| *cell.borrow_mut() = no_params);
        }
    }
}

impl Drop for SharedTypeParameterRestore {
    fn drop(&mut self) {
        self.restore();
    }
}

/// Lexes C# source text into a token stream (one `Token` per C# token).
///
/// Used where the C# builds a node via `SyntaxFactory.ParseTypeName` /
/// `ParseExpression` / `ParseStatement`: the produced stream re-parses to the same
/// source text on the sidecar. Multi-character operators that are single Roslyn
/// tokens are kept whole (`::`, `=>`, `==`, …); `<`/`>` are deliberately kept
/// single so nested generic closers (`List<int>>`) stay two tokens.
pub(crate) fn token_stream_from_text(text: &str) -> TokenStream {
    let mut stream = TokenStream::new();
    let chars: Vec<char> = text.chars().collect();
    let mut index = 0usize;
    let mut pending_comments: Vec<Trivia> = Vec::new();

    let push_token = |stream: &mut TokenStream, token_text: String, pending: &mut Vec<Trivia>| {
        let mut token = Token::new(token_text);
        token.leading = std::mem::take(pending);
        stream.push(token);
    };

    while index < chars.len() {
        let character = chars[index];
        if character.is_whitespace() {
            index += 1;
            continue;
        }

        // Line / block comments become leading trivia of the next token, mirroring
        // how Roslyn attaches comment trivia.
        if character == '/' && chars.get(index + 1) == Some(&'/') {
            let start = index;
            while index < chars.len() && chars[index] != '\n' {
                index += 1;
            }
            let comment: String = chars[start..index].iter().collect();
            pending_comments.push(Trivia::comment(comment.trim_end()));
            continue;
        }
        if character == '/' && chars.get(index + 1) == Some(&'*') {
            let start = index;
            index += 2;
            while index + 1 < chars.len() && !(chars[index] == '*' && chars[index + 1] == '/') {
                index += 1;
            }
            index = (index + 2).min(chars.len());
            let comment: String = chars[start..index].iter().collect();
            pending_comments.push(Trivia::new(
                khymics_cst::TriviaKind::MultiLineComment,
                comment,
            ));
            continue;
        }

        // Verbatim / interpolated / raw string prefixes glued to the quote:
        // @"…", $"…", @$"…", $@"…", """…""", $"""…""".
        if (character == '@' || character == '$')
            && (chars.get(index + 1) == Some(&'"')
                || ((chars.get(index + 1) == Some(&'@') || chars.get(index + 1) == Some(&'$'))
                    && chars.get(index + 2) == Some(&'"')))
        {
            let start = index;
            let verbatim = chars[index..].iter().take(3).any(|c| *c == '@');
            let interpolated = chars[index..].iter().take(3).any(|c| *c == '$');
            while index < chars.len() && chars[index] != '"' {
                index += 1;
            }
            // Opening quote run (raw strings carry 3+).
            let mut quotes = 0usize;
            while index < chars.len() && chars[index] == '"' {
                quotes += 1;
                index += 1;
            }
            if quotes >= 3 {
                // Raw string: ends at a quote run of the opening length.
                // (`$$"""` multi-dollar holes are not brace-tracked; a quote
                // run inside such a hole would end the token early — the
                // emitter never produces raw strings, this is re-lex cover.)
                while index < chars.len() {
                    if chars[index] == '"' {
                        let mut run = 0usize;
                        while index < chars.len() && chars[index] == '"' {
                            run += 1;
                            index += 1;
                        }
                        if run >= quotes {
                            break;
                        }
                        continue;
                    }
                    index += 1;
                }
            } else {
                // Brace-aware scan for interpolated strings: a `"` inside a
                // `{ … }` hole (a nested string/char in the hole expression)
                // must not end the token. `{{`/`}}` are literal braces.
                let mut depth = 0usize;
                while index < chars.len() {
                    let c = chars[index];
                    if depth > 0 {
                        if c == '"' || c == '\'' {
                            // Nested literal inside the hole: consume whole.
                            let quote = c;
                            index += 1;
                            while index < chars.len() {
                                if chars[index] == '\\' {
                                    index += 2;
                                    continue;
                                }
                                if chars[index] == quote {
                                    index += 1;
                                    break;
                                }
                                index += 1;
                            }
                            continue;
                        }
                        if (c == '@' || c == '$') && chars.get(index + 1) == Some(&'"') {
                            index += 1; // prefix; the quote is consumed next round
                            continue;
                        }
                        match c {
                            '{' => depth += 1,
                            '}' => depth -= 1,
                            _ => {}
                        }
                        index += 1;
                        continue;
                    }
                    if verbatim && c == '"' && chars.get(index + 1) == Some(&'"') {
                        index += 2;
                        continue;
                    }
                    if !verbatim && c == '\\' {
                        index += 2;
                        continue;
                    }
                    if c == '"' {
                        index += 1;
                        break;
                    }
                    if interpolated && c == '{' {
                        if chars.get(index + 1) == Some(&'{') {
                            index += 2;
                            continue;
                        }
                        depth = 1;
                    } else if interpolated && c == '}' && chars.get(index + 1) == Some(&'}') {
                        index += 2;
                        continue;
                    }
                    index += 1;
                }
            }
            let token_text: String = chars[start..index.min(chars.len())].iter().collect();
            push_token(&mut stream, token_text, &mut pending_comments);
            continue;
        }

        if character == '"' || character == '\'' {
            let quote = character;
            let start = index;
            index += 1;
            while index < chars.len() {
                if chars[index] == '\\' {
                    index += 2;
                    continue;
                }
                if chars[index] == quote {
                    index += 1;
                    break;
                }
                index += 1;
            }
            let token_text: String = chars[start..index.min(chars.len())].iter().collect();
            push_token(&mut stream, token_text, &mut pending_comments);
            continue;
        }

        if character == '@' || character == '_' || character.is_alphabetic() {
            let start = index;
            index += 1;
            while index < chars.len() && (chars[index] == '_' || chars[index].is_alphanumeric()) {
                index += 1;
            }
            let token_text: String = chars[start..index].iter().collect();
            push_token(&mut stream, token_text, &mut pending_comments);
            continue;
        }

        if character.is_ascii_digit() {
            let start = index;
            index += 1;
            while index < chars.len() {
                let next = chars[index];
                // A '.' joins the number only as a fraction separator
                // (`1.5`); `1.ToString()` and `1..10` keep `.`/`..` as
                // separate tokens (member access / range), exactly as Roslyn
                // lexes them — swallowing them merged the access into the
                // literal token and broke token-level downstream checks.
                if next == '.'
                    && chars
                        .get(index + 1)
                        .is_some_and(|after| after.is_ascii_digit())
                {
                    index += 1;
                    continue;
                }
                if next == '_' || next.is_alphanumeric() {
                    index += 1;
                    continue;
                }
                // Exponent sign: 1e-5 / 1E+10 stay one numeric token.
                if (next == '+' || next == '-') && matches!(chars[index - 1], 'e' | 'E' | 'p' | 'P')
                {
                    index += 1;
                    continue;
                }
                break;
            }
            let token_text: String = chars[start..index].iter().collect();
            push_token(&mut stream, token_text, &mut pending_comments);
            continue;
        }

        // Punctuation, longest multi-char operators first.
        // `<<=`/`>>=`/`<<` are single Roslyn tokens and must lex whole (the
        // shell fragments join token texts and re-lex; splitting them made
        // `stream_to_source` write `<< =` / `> >`, which no longer parses).
        // `>>` deliberately stays split so nested generic closers
        // (`List<List<int>>`) remain two `>` tokens.
        const MULTI: &[&str] = &[
            "<<=", ">>=", "??=", "...", "<<", "=>", "==", "!=", "<=", ">=", "&&", "||", "++", "--",
            "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "->", "::", "??", "?.", "?[", "..",
        ];
        let rest: String = chars[index..].iter().take(3).collect();
        let mut matched: Option<&str> = None;
        for candidate in MULTI {
            if rest.starts_with(candidate) {
                matched = Some(candidate);
                break;
            }
        }
        let token_text = match matched {
            Some(candidate) => {
                index += candidate.chars().count();
                candidate.to_string()
            }
            None => {
                index += 1;
                character.to_string()
            }
        };
        push_token(&mut stream, token_text, &mut pending_comments);
    }

    if !pending_comments.is_empty() {
        // Trailing comments with no following token ride on an empty token.
        let mut token = Token::new(String::new());
        token.leading = pending_comments;
        stream.push(token);
    }

    stream
}

/// Token texts concatenated with no separator; the token-stream equivalent of
/// `syntax.ToString()` on an unformatted Roslyn tree (used for comparisons).
pub(crate) fn concat_text(stream: &TokenStream) -> String {
    let mut out = String::new();
    for token in &stream.tokens {
        out.push_str(&token.text);
    }
    out
}

/// Port of the internal static class `CSharpTypeRenderer`.
pub struct CSharpTypeRenderer;

impl CSharpTypeRenderer {
    /// C# `EnterSharedTypeParameterScope` returning `IDisposable`.
    pub fn enter_shared_type_parameter_scope(
        parameter_name: Option<&str>,
        no_params_flag: bool,
    ) -> SharedTypeParameterRestore {
        let previous_name = shared_type_parameter_name();
        let previous_no_params = no_type_parameters_in_scope();
        let name = match parameter_name {
            Some(value) if !value.trim().is_empty() => Some(value.to_string()),
            _ => None,
        };
        SHARED_TYPE_PARAMETER_NAME.with(|cell| *cell.borrow_mut() = name);
        NO_TYPE_PARAMETERS_IN_SCOPE.with(|cell| *cell.borrow_mut() = no_params_flag);
        SharedTypeParameterRestore {
            previous_name: Some(previous_name),
            previous_no_params: Some(previous_no_params),
        }
    }

    pub fn render(ty: &TypeConstraint) -> TokenStream {
        token_stream_from_text(&Self::render_name(ty))
    }

    /// 方法 / 属性声明的返回类型。按引用返回（签名的返回类型带 byref）写成 <c>ref T</c>；别处的 byref 值是一枚地址，照旧。
    ///
    /// Mapping note: in C# `ManagedByRef.Type` is itself a `TypeConstraint` and the
    /// referent is wrapped in `ManagedValue`; in Rust `ManagedByRef.ty` is the
    /// referent `TypeKey` directly, so the wrap is `ManagedValue { ty: key }`.
    pub fn render_by_ref_element_name(by_ref: &TypeConstraint) -> Option<String> {
        let TypeConstraint::ManagedByRef {
            ty: Some(referent),
            evidence,
            ..
        } = by_ref
        else {
            return None;
        };
        if referent.name.is_empty() {
            return None;
        }
        if referent.full_name() == "System.Void" {
            return Some("object".to_string());
        }
        Some(Self::render_name(&TypeConstraint::ManagedValue {
            ty: referent.clone(),
            evidence: evidence.clone(),
        }))
    }

    pub fn render_by_ref_element(by_ref: &TypeConstraint) -> TokenStream {
        match Self::render_by_ref_element_name(by_ref) {
            Some(name) => token_stream_from_text(&name),
            None => token_stream_from_text("nint"),
        }
    }

    pub fn render_return(ty: &TypeConstraint) -> TokenStream {
        if let TypeConstraint::ManagedByRef {
            ty: Some(referent),
            evidence,
            ..
        } = ty
        {
            let mut stream = TokenStream::new();
            stream.token("ref");
            stream.tokens.extend(
                Self::render(&TypeConstraint::ManagedValue {
                    ty: referent.clone(),
                    evidence: evidence.clone(),
                })
                .tokens,
            );
            stream
        } else {
            Self::render(ty)
        }
    }

    /// 泛型实参位置上的类型：指针不能作类型实参（CS0306），写成同宽的 nint。
    pub fn render_type_argument(ty: &TypeConstraint) -> TokenStream {
        if Self::is_pointer(ty) {
            return token_stream_from_text("nint");
        }
        let rendered = Self::render_name(ty);
        if !rendered.contains('*') {
            return Self::render(ty);
        }
        let rank = ManagedArrayType::rank_of_name(&rendered);
        if rank >= 1 {
            token_stream_from_text(&format!("nint{}", ManagedArrayType::rank_suffix(rank)))
        } else {
            token_stream_from_text("nint")
        }
    }

    /// 写出来是 C# 指针类型（<c>T*</c> / <c>delegate*<...></c>）。
    pub fn is_pointer(ty: &TypeConstraint) -> bool {
        matches!(ty, TypeConstraint::FunctionPointer { .. })
            || (matches!(ty, TypeConstraint::NativePointer { .. })
                && UnmanagedPointerTyping::is_typed_pointer(Some(ty), None, None))
            || matches!(
                ty,
                TypeConstraint::ManagedValue { ty: key, .. } if key.name.ends_with('*')
            )
            || matches!(
                ty,
                TypeConstraint::ManagedReference { ty: Some(key), .. } if key.name.ends_with('*')
            )
    }

    pub fn render_storage(ty: &TypeConstraint) -> TokenStream {
        if Self::render_name(ty) == "void" {
            token_stream_from_text("object")
        } else {
            Self::render(ty)
        }
    }

    /// 类型名，内置类型按 C# 别名写（<c>System.String</c> 是 <c>string</c>）。判定要拿类型名
    /// 互相比对时必须都走这里：一边写 <c>System.String</c>、另一边写 <c>string</c> 就永远
    /// 对不上，而内置类型上声明的运算符（string 的 <c>==</c>、decimal 的 <c>+</c>）全靠这个比对。
    /// C# `RenderName(TypeKey)` (internal).
    pub fn render_name_key(ty: &TypeKey) -> String {
        Self::managed(ty)
    }

    pub fn render_name(ty: &TypeConstraint) -> String {
        match ty {
            TypeConstraint::Integer {
                width,
                signedness,
                is_character,
                ..
            } => {
                if *is_character {
                    "char".to_string()
                } else {
                    match *width {
                        1 => "bool".to_string(),
                        8 if *signedness == Signedness::Unsigned => "byte".to_string(),
                        8 => "sbyte".to_string(),
                        16 if *signedness == Signedness::Unsigned => "ushort".to_string(),
                        16 => "short".to_string(),
                        32 if *signedness == Signedness::Unsigned => "uint".to_string(),
                        32 => "int".to_string(),
                        64 if *signedness == Signedness::Unsigned => "ulong".to_string(),
                        64 => "long".to_string(),
                        _ => "nint".to_string(),
                    }
                }
            }
            TypeConstraint::Float { width, .. } => {
                if *width == 32 {
                    "float".to_string()
                } else {
                    "double".to_string()
                }
            }
            // 元素能写成 C# 指针的指针（metadata 的 ELEMENT_TYPE_PTR、UnmanagedPointerTyping 定型的局部）写成 T*；元素说不清的仍是 nint。
            TypeConstraint::NativePointer { pointee, .. }
                if UnmanagedPointerTyping::is_element(pointee.as_deref(), None, None) =>
            {
                format!(
                    "{}*",
                    Self::render_name(pointee.as_ref().expect("is_element implies Some"))
                )
            }
            TypeConstraint::NativePointer { .. } => "nint".to_string(),
            TypeConstraint::FunctionPointer { .. } => Self::render_function_pointer(ty),
            TypeConstraint::ManagedReference { ty: reference, .. } => match reference {
                None => "object".to_string(),
                Some(key) => Self::managed(key),
            },
            TypeConstraint::ManagedByRef { .. } => "nint".to_string(),
            TypeConstraint::ManagedValue { ty: value, .. } => {
                if value.name.is_empty() {
                    "object".to_string()
                } else if value.full_name() == "System.Void" {
                    "void".to_string()
                } else {
                    Self::managed(value)
                }
            }
            TypeConstraint::Enum { ty: value, .. } => Self::managed(value),
            TypeConstraint::Conflict { .. } => "object".to_string(),
            TypeConstraint::Unknown { .. } => "object".to_string(),
        }
    }

    fn render_function_pointer(ty: &TypeConstraint) -> String {
        let TypeConstraint::FunctionPointer {
            return_type,
            parameter_types,
            calling_convention,
            is_unmanaged,
            ..
        } = ty
        else {
            return "nint".to_string();
        };
        let prefix = if *is_unmanaged {
            match calling_convention.as_deref() {
                None | Some("") => "delegate* unmanaged".to_string(),
                Some(convention) => format!("delegate* unmanaged[{convention}]"),
            }
        } else {
            "delegate*".to_string()
        };
        let mut type_args: Vec<String> = parameter_types.iter().map(Self::render_name).collect();
        type_args.push(Self::render_name(return_type));
        format!("{prefix}<{}>", type_args.join(", "))
    }

    /// ECMA <c>ELEMENT_TYPE_CHAR</c>（0x03）与 <c>System.Char</c>。il2cpp 2020–6000
    /// 字符串下标就是这个类型；不要跟 <c>ushort</c>（0x07）混。
    pub fn is_character(ty: &TypeConstraint) -> bool {
        Self::render_name(ty) == "char"
    }

    pub fn is_direct_type_name(ty: &TypeKey) -> bool {
        if ty.name.is_empty() {
            return false;
        }
        let mut stem: &str = &ty.name;
        let mut had_array = false;
        loop {
            let rank = ManagedArrayType::rank_of_name(stem);
            if rank >= 1 {
                had_array = true;
                let suffix = ManagedArrayType::rank_suffix(rank);
                stem = &stem[..stem.len() - suffix.len()];
                continue;
            }
            if stem.ends_with('*') && stem.len() > 1 {
                if had_array {
                    return false;
                }
                stem = &stem[..stem.len() - 1];
                continue;
            }
            break;
        }
        Self::is_simple_managed_name(stem)
    }

    /// 泛型定义名（<c>List`1</c>）可以写成 <c>List&lt;object&gt;</c>，不要整型退化成
    /// <c>object</c>。指针仍拒绝；数组先剥掉 <c>[]</c> / <c>[,]</c> 再看元素名，
    /// 否则 <c>T[][]</c> 只去一层会留下括号，Length 整句退化成 <c>field.get</c>。
    fn is_simple_managed_name(name: &str) -> bool {
        if name.is_empty() || name.contains(['[', ']', '*', '&']) {
            return false;
        }

        // 嵌套泛型每一段都可以带自己的 arity（`List`1.Enumerator`、`Outer`1+Inner`2`）：反引号后必须是数字，
        // 数字后只能是段结束。
        for segment in name.split(['.', '+']).filter(|segment| !segment.is_empty()) {
            let Some(tick) = segment.find('`') else {
                continue;
            };
            let arity = &segment[tick + 1..];
            if tick == 0 || arity.is_empty() || !arity.chars().all(|c| c.is_ascii_digit()) {
                return false;
            }
        }

        true
    }

    fn managed(ty: &TypeKey) -> String {
        // 完全共享的那份实例化里的占位类型：代码写的是类型形参（方法体取自这份实例化时，签名里的 T 打印成了占位类型，别处的 `default(__Il2CppFullySharedGenericType)` 编不过）。
        // `where T : struct` 的形参占位是另一个名字（__Il2CppFullySharedGenericStructType），同样是那个类型形参
        // （Newtonsoft EnumUtils.GetFlagsValues<T> 的 `T value2 = value`）。只有一个类型形参时就是它；多个时按位置认还没做。
        if ty.name.as_ref() == ANY_TYPE_NAME || ty.name.as_ref() == STRUCT_TYPE_NAME {
            return shared_type_parameter_name().unwrap_or_else(|| "T".to_string());
        }

        // 在真实元数据确认当前类型与方法均无泛型形参（arity == 0）时，从内联/未代换泛型成员泄漏出的裸类型参数名
        // （如 mscorlib.dll::List`1.ToArray() 的 `mscorlib.dll::T` -> `T[]`）在当前作用域未定义（CS0246），统一安全降级为 `object`。
        if no_type_parameters_in_scope() && Self::is_leaked_type_parameter_in_non_generic_scope(ty)
        {
            return "object".to_string();
        }

        let ty_owned;
        let ty: &TypeKey = match Self::try_rewrite_generic_name(ty) {
            Some(rewritten) => {
                ty_owned = rewritten;
                &ty_owned
            }
            None => ty,
        };

        let rank = ManagedArrayType::rank_of_name(&ty.name);
        if rank >= 1 {
            let suffix = ManagedArrayType::rank_suffix(rank);
            let element_name = &ty.name[..ty.name.len() - suffix.len()];
            let element = TypeKey {
                assembly: ty.assembly.clone(),
                namespace: ty.namespace.clone(),
                name: Arc::from(element_name),
                generic_arguments: ty.generic_arguments.clone(),
            };
            let inner = Self::managed(&element);
            // 元素写不出名字（退成 object）时整颗数组也只能是 object；元素本来就是 System.Object 时是 object[]
            // （`new object[] { move, rate, … }` 声明成 object 就没有下标可写）。
            return if inner == "object" && !Self::is_system_object(&element) {
                "object".to_string()
            } else {
                format!("{inner}{suffix}")
            };
        }

        if Self::is_nullable(ty) && ty.arguments().len() == 1 {
            let inner = Self::managed(&ty.arguments()[0]);
            return if inner == "object" {
                "object".to_string()
            } else {
                format!("{inner}?")
            };
        }

        let definition = ty.definition();
        if !Self::is_direct_type_name(&definition) {
            return "object".to_string();
        }

        if !ty.is_constructed() {
            return Self::managed_name(&definition.full_name());
        }

        Self::generic_type_name(
            &definition.namespace,
            &definition.name,
            Some(
                &ty.arguments()
                    .iter()
                    .map(Self::managed)
                    .collect::<Vec<String>>(),
            ),
        )
    }

    fn is_system_object(ty: &TypeKey) -> bool {
        !ty.is_constructed() && ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Object"
    }

    fn is_leaked_type_parameter_in_non_generic_scope(ty: &TypeKey) -> bool {
        if CSharpCoercion::is_unbound_type_parameter(ty) {
            return true;
        }

        // 来自外部程序集开放泛型的类型形参可能携带程序集名（如 `TypeKey("mscorlib.dll", "", "T")`）：
        // 无命名空间、无泛型实参、未命中元数据真实类型定义且符合经典泛型形参命名（`T` / `TKey` / `T1` 等）时按泄漏形参降级。
        // 最后两项是 `CSharpCoercion.IsValueType?.Invoke(type) is null`（及其空程序集版）。
        leaked_name_shape(ty)
            && CSharpCoercion::is_value_type(ty).is_none()
            && CSharpCoercion::is_value_type(&TypeKey {
                assembly: Arc::from(""),
                ..ty.clone()
            })
            .is_none()
    }

    /// <summary>
    /// metadata / dump 常把构造泛型写进 Name（<c>Nullable&lt;double&gt;</c>），
    /// 没有填 <see cref="TypeKey.GenericArguments"/>。再走 Identifier 会变成
    /// <c>Nullable_double_</c>。拆开后再按构造泛型渲染。
    /// </summary>
    fn try_rewrite_generic_name(ty: &TypeKey) -> Option<TypeKey> {
        if ty.is_constructed() {
            return None;
        }

        let from_name_split = Self::try_split_generic(&ty.name);
        let (definition, arguments, from_name) = match from_name_split {
            Some(pair) => (pair.0, pair.1, true),
            None => match Self::try_split_generic(&ty.full_name()) {
                Some(pair) => (pair.0, pair.1, false),
                None => return None,
            },
        };

        // 嵌套类型的 Name 本身带点（`List.Enumerator`）：点前面是外层类型，不是命名空间。
        // 只有 Name 里没有命名空间信息、又是从 FullName 拆出来的，才把前缀当命名空间。
        let mut ns = String::new();
        ns.push_str(&ty.namespace);
        let mut name = definition.clone();
        if !from_name {
            if !ty.namespace.is_empty() && definition.starts_with(&format!("{}.", ty.namespace)) {
                name = definition[ty.namespace.len() + 1..].to_string();
            } else if let Some(dot) = definition.rfind('.') {
                ns = definition[..dot].to_string();
                name = definition[dot + 1..].to_string();
            }
        } else if ty.namespace.is_empty() {
            if let Some(dot) = definition.rfind('.') {
                ns = definition[..dot].to_string();
                name = definition[dot + 1..].to_string();
            }
        }

        if name == "Nullable" {
            name = "Nullable`1".to_string();
        }

        Some(TypeKey {
            assembly: ty.assembly.clone(),
            namespace: Arc::from(ns),
            name: Arc::from(name),
            generic_arguments: Arc::from(
                arguments
                    .iter()
                    .map(|item| Self::from_printed_name(&ty.assembly, item))
                    .collect::<Vec<TypeKey>>(),
            ),
        })
    }

    /// 把写在 Name 里的实参（<c>double</c> / <c>System.Int32</c> / <c>int?</c> / <c>Foo&lt;A.B, C.D&gt;</c> / <c>int[]</c>）
    /// 收成 TypeKey。递归拆嵌套泛型并按深度 0 切命名空间点号，避免把泛型实参里的点号误切为外层命名空间，
    /// 同时正确识别可空后缀 <c>T?</c> 与数组后缀 <c>T[]</c>。
    pub fn from_printed_name(assembly: &str, printed_input: &str) -> TypeKey {
        let printed = printed_input.trim();
        if printed.is_empty() {
            return TypeKey::new(assembly, "", "Object");
        }

        // 数组后缀（如 `System.Int32[]`、`int[,]`）：剥掉最外层数组秩再递归元素类型。
        let array_rank = ManagedArrayType::rank_of_name(printed);
        if array_rank >= 1 {
            let suffix = ManagedArrayType::rank_suffix(array_rank);
            let elem = Self::from_printed_name(assembly, &printed[..printed.len() - suffix.len()]);
            return TypeKey {
                assembly: elem.assembly.clone(),
                namespace: elem.namespace.clone(),
                name: Arc::from(format!("{}{}", elem.name, suffix)),
                generic_arguments: elem.generic_arguments.clone(),
            };
        }

        // 可空后缀（如 `int?`、`System.DateTime?`）：收成 System.Nullable`1<inner>。
        if printed.ends_with('?') && printed.len() > 1 {
            let inner = Self::from_printed_name(assembly, &printed[..printed.len() - 1]);
            return TypeKey::with_generic_arguments(
                "mscorlib.dll",
                "System",
                "Nullable`1",
                Arc::from(vec![inner]),
            );
        }

        // 嵌套构造泛型（如 `System.Collections.Generic.List<A.B, C.D>`）：先按尖括号配平拆分。
        if let Some((generic_def, generic_args)) = Self::try_split_generic(printed) {
            let def_dot = generic_def.rfind('.');
            let mut def_ns = match def_dot {
                Some(position) => generic_def[..position].to_string(),
                None => String::new(),
            };
            let mut def_name = match def_dot {
                Some(position) => generic_def[position + 1..].to_string(),
                None => generic_def.clone(),
            };
            if def_name == "Nullable" && generic_args.len() == 1 {
                def_ns = "System".to_string();
                def_name = "Nullable`1".to_string();
            } else if !def_name.contains('`') {
                def_name = format!("{}`{}", def_name, generic_args.len());
            }

            return TypeKey::with_generic_arguments(
                assembly,
                def_ns,
                def_name,
                Arc::from(
                    generic_args
                        .iter()
                        .map(|arg| Self::from_printed_name(assembly, arg))
                        .collect::<Vec<TypeKey>>(),
                ),
            );
        }

        let mut ns = String::new();
        let mut name = printed.to_string();
        if let Some(dot) = printed.rfind('.') {
            ns = printed[..dot].to_string();
            name = printed[dot + 1..].to_string();
        }

        // 仅当命名空间是 System 或写成小写 C# 关键字时才映射为基元/System 类型；
        // 绝不可把 UnityEngine.Object 或全局命名空间下的自定义类 `Object`/`String`/`Single` 篡改成 System.Object！
        if ns == "System" {
            let mapped = match name.as_str() {
                "Void" | "Boolean" | "SByte" | "Byte" | "Char" | "Int16" | "UInt16" | "Int32"
                | "UInt32" | "Int64" | "UInt64" | "Single" | "Double" | "Decimal" | "String"
                | "Object" => name.as_str(),
                _ => return TypeKey::new(assembly, ns, name),
            };
            return TypeKey::new(assembly, "System", mapped);
        }

        if ns.is_empty() {
            let mapped = match name.as_str() {
                "void" => "Void",
                "bool" => "Boolean",
                "sbyte" => "SByte",
                "byte" => "Byte",
                "char" => "Char",
                "short" => "Int16",
                "ushort" => "UInt16",
                "int" => "Int32",
                "uint" => "UInt32",
                "long" => "Int64",
                "ulong" => "UInt64",
                "float" => "Single",
                "double" => "Double",
                "decimal" => "Decimal",
                "string" => "String",
                "object" => "Object",
                _ => return TypeKey::new(assembly, ns, name),
            };
            return TypeKey::new(assembly, "System", mapped);
        }

        TypeKey::new(assembly, ns, name)
    }

    /// script.json / 合成泛型方法记录把方法类型实参写在 <see cref="MethodKey.Name"/> 末尾
    /// （如 <c>GetStorageDataType&lt;Color&gt;</c>），没有填 <see cref="MethodKey.GenericArguments"/>。
    /// 按与 <see cref="TryRewriteGenericName"/> 相同的配平解析拆出各类型实参。
    pub fn parse_printed_method_arguments(method_name: &str, assembly: &str) -> Vec<TypeKey> {
        // 显式接口实现名（如 `System.Collections.Generic.ICollection<KeyValuePair<TKey, TValue>>.CopyTo`）
        // 在接口前缀里自带 `<...>`，绝不可把接口的类型实参当成方法自己的泛型实参（CS0308）。
        // 只解析末尾方法名段里的 `<...>`（最后一段 `.` 之后）。
        let mut tail = method_name;
        let mut depth: i32 = 0;
        let mut last_top_dot: Option<usize> = None;
        for (index, character) in method_name.char_indices() {
            match character {
                '<' => depth += 1,
                '>' => depth -= 1,
                '.' if depth == 0 => last_top_dot = Some(index),
                _ => {}
            }
        }

        if let Some(dot) = last_top_dot {
            if dot + 1 < method_name.len() {
                tail = &method_name[dot + 1..];
            }
        }

        match Self::try_split_generic(tail) {
            Some((_, arguments)) => arguments
                .iter()
                .map(|item| Self::from_printed_name(assembly, item))
                .collect(),
            None => Vec::new(),
        }
    }

    fn try_split_generic(name: &str) -> Option<(String, Vec<String>)> {
        let open = name.find('<')?;
        let close = name.rfind('>')?;
        if open == 0 || close != name.len() - 1 || close <= open {
            return None;
        }

        let definition = name[..open].to_string();
        let inner = &name[open + 1..close];
        let mut parts = Vec::new();
        let mut depth: i32 = 0;
        let mut start = 0usize;
        for (index, character) in inner.char_indices() {
            match character {
                '<' => depth += 1,
                '>' => depth -= 1,
                ',' if depth == 0 => {
                    parts.push(inner[start..index].trim().to_string());
                    start = index + 1;
                }
                _ => {}
            }
        }
        parts.push(inner[start..].trim().to_string());
        if parts.is_empty() || parts.iter().any(|part| part.is_empty()) {
            return None;
        }

        Some((definition, parts))
    }

    /// 泛型定义本身（<c>Nullable`1</c>、<c>List`1</c>、<c>List`1.Enumerator</c>，没有实参）：渲染出来的 <c>&lt;object&gt;</c> 是占位，不是哪个实例。
    /// 数组看元素。
    pub fn is_open_definition(ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                Self::is_open_definition_key(key)
            }
            TypeConstraint::ManagedValue { ty: key, .. } => Self::is_open_definition_key(key),
            TypeConstraint::Enum { ty: key, .. } => Self::is_open_definition_key(key),
            _ => false,
        }
    }

    pub fn is_open_definition_key(key: &TypeKey) -> bool {
        if key.name.is_empty()
            || key.is_constructed()
            || Self::try_rewrite_generic_name(key).is_some()
        {
            return false;
        }

        let rank = ManagedArrayType::rank_of_name(&key.name);
        if rank >= 1 {
            let suffix = ManagedArrayType::rank_suffix(rank);
            let element = TypeKey {
                assembly: key.assembly.clone(),
                namespace: key.namespace.clone(),
                name: Arc::from(&key.name[..key.name.len() - suffix.len()]),
                generic_arguments: key.generic_arguments.clone(),
            };
            return Self::is_open_definition_key(&element);
        }

        key.full_name()
            .split(['.', '+'])
            .any(|segment| match segment.find('`') {
                Some(tick) => {
                    tick > 0
                        && tick + 1 < segment.len()
                        && segment[tick + 1..].chars().all(|c| c.is_ascii_digit())
                }
                None => false,
            })
    }

    pub fn is_nullable(ty: &TypeKey) -> bool {
        let rewritten;
        let ty: &TypeKey = match Self::try_rewrite_generic_name(ty) {
            Some(value) => {
                rewritten = value;
                &rewritten
            }
            None => ty,
        };

        let definition = ty.definition();
        let name = &definition.name;
        let full = definition.full_name();
        name.as_ref() == "Nullable`1"
            || name.as_ref() == "Nullable"
            || full == "System.Nullable`1"
            || full == "System.Nullable"
    }

    pub fn managed_name(name: &str) -> String {
        match name {
            "System.Void" | "void" => "void".to_string(),
            "System.Boolean" | "bool" => "bool".to_string(),
            "System.SByte" | "sbyte" => "sbyte".to_string(),
            "System.Byte" | "byte" => "byte".to_string(),
            "System.Char" | "char" => "char".to_string(),
            "System.Int16" | "short" => "short".to_string(),
            "System.UInt16" | "ushort" => "ushort".to_string(),
            "System.Int32" | "int" => "int".to_string(),
            "System.UInt32" | "uint" => "uint".to_string(),
            "System.Int64" | "long" => "long".to_string(),
            "System.UInt64" | "ulong" => "ulong".to_string(),
            "System.Single" | "float" => "float".to_string(),
            "System.Double" | "double" => "double".to_string(),
            "System.String" | "string" => "string".to_string(),
            "System.Object" | "object" => "object".to_string(),
            "System.Decimal" | "decimal" => "decimal".to_string(),
            _ => Self::generic_type_name("", name, None),
        }
    }

    /// Delegates to `CSharpNames.GenericTypeName`, exactly as the C# renderer
    /// does (`CSharpTypeRenderer.cs` calls `CSharpNames.GenericTypeName`).
    /// The `OwnArityChain` / `OwnArities` session hooks are consulted inside
    /// `CSharpNames` (thread-local slots, unset = the C# null fallback where
    /// printed arguments land on the innermost segment).
    pub(crate) fn generic_type_name(ns: &str, name: &str, arguments: Option<&[String]>) -> String {
        CSharpNames::generic_type_name(ns, name, arguments)
    }
}

/// The leaked-parameter name shape from `IsLeakedTypeParameterInNonGenericScope`
/// (the last two C# clauses are the unset session `IsValueType` hook, i.e. null).
fn leaked_name_shape(ty: &TypeKey) -> bool {
    let name = &ty.name;
    ty.namespace.is_empty()
        && !name.is_empty()
        && ty.arguments().is_empty()
        && name.starts_with('T')
        && (name.len() == 1
            || name
                .chars()
                .nth(1)
                .is_some_and(|second| second.is_uppercase() || second.is_numeric()))
        && !name.contains(['.', '+', '/', '[', '*', '`', '<'])
}
