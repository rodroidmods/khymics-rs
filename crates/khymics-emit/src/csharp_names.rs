//! Port of `Khymics.Decompiler/Emit/CSharpNames.cs`.
//!
//! Roslyn mapping: `SyntaxFacts.IsIdentifierStartCharacter` /
//! `IsIdentifierPartCharacter` / `GetKeywordKind` have no direct Rust
//! equivalent; they are approximated with Unicode alphabetic/alphanumeric
//! classes plus Roslyn's keyword list (reserved + contextual, which is what
//! `GetKeywordKind` reports), mirroring the approximation already used by
//! `khymics-frontend`'s `csharp_identifier` (but with the contextual
//! keywords `GetKeywordKind` also returns).
//!
//! Session hooks (`OwnGenericArity`, `OwnArityChain`,
//! `AnonymousTypeProperties`) are C# `AsyncLocal<Func<...>>` statics that the
//! emission session installs. Rust has no async-local storage, so they are
//! `thread_local!` cells holding `Arc<dyn Fn>`; emission is synchronous per
//! thread, so scoping by thread matches the observable behaviour (what is
//! lost is flow across `await` points). A scope guard is provided for each
//! arity hook, mirroring the session's save/install/restore pattern.

use std::cell::RefCell;
use std::sync::Arc;

use khymics_core::model::{MethodKey, TypeKey, WellKnownBclMembers};

thread_local! {
    /// C# `AsyncLocal<Func<string, int?>?> s_ownGenericArity`.
    static OWN_GENERIC_ARITY: RefCell<Option<OwnGenericArityHook>> = RefCell::new(None);
    /// C# `AsyncLocal<Func<string, string, int, int[]?>?> s_ownArityChain`.
    static OWN_ARITY_CHAIN: RefCell<Option<OwnArityChainHook>> = RefCell::new(None);
    /// C# `AsyncLocal<Func<TypeKey, int, ImmutableArray<string>?>?> s_anonymousTypeProperties`.
    static ANONYMOUS_TYPE_PROPERTIES: RefCell<Option<AnonymousTypePropertiesHook>> =
        RefCell::new(None);
}

/// C# `Func<string, int?>`: the own generic arity of the unique definition
/// behind a dotted full name that carries no written arity.
pub type OwnGenericArityHook = Arc<dyn Fn(&str) -> Option<i32> + Send + Sync>;
/// C# `Func<string, string, int, int[]?>`: per-level own arity chain for a
/// printed name with no written arity.
pub type OwnArityChainHook = Arc<dyn Fn(&str, &str, i32) -> Option<Vec<i32>> + Send + Sync>;
/// C# `Func<TypeKey, int, ImmutableArray<string>?>`: property names of a
/// C# anonymous-type constructor, positionally.
pub type AnonymousTypePropertiesHook =
    Arc<dyn Fn(&TypeKey, i32) -> Option<Vec<String>> + Send + Sync>;

/// C# `CSharpNames.OwnGenericArity` (get).
pub fn own_generic_arity() -> Option<OwnGenericArityHook> {
    OWN_GENERIC_ARITY.with(|cell| cell.borrow().clone())
}

/// C# `CSharpNames.OwnGenericArity` (set).
pub fn set_own_generic_arity(hook: Option<OwnGenericArityHook>) {
    OWN_GENERIC_ARITY.with(|cell| *cell.borrow_mut() = hook);
}

/// C# `CSharpNames.OwnArityChain` (get).
pub fn own_arity_chain() -> Option<OwnArityChainHook> {
    OWN_ARITY_CHAIN.with(|cell| cell.borrow().clone())
}

/// C# `CSharpNames.OwnArityChain` (set).
pub fn set_own_arity_chain(hook: Option<OwnArityChainHook>) {
    OWN_ARITY_CHAIN.with(|cell| *cell.borrow_mut() = hook);
}

/// C# `CSharpNames.AnonymousTypeProperties` (get).
pub fn anonymous_type_properties() -> Option<AnonymousTypePropertiesHook> {
    ANONYMOUS_TYPE_PROPERTIES.with(|cell| cell.borrow().clone())
}

/// C# `CSharpNames.AnonymousTypeProperties` (set).
pub fn set_anonymous_type_properties(hook: Option<AnonymousTypePropertiesHook>) {
    ANONYMOUS_TYPE_PROPERTIES.with(|cell| *cell.borrow_mut() = hook);
}

/// RAII restore for `OwnGenericArity`: dropping puts back the previous hook,
/// mirroring the C# session's prev/install/restore sequence.
pub struct OwnGenericArityScope {
    previous: Option<OwnGenericArityHook>,
}

impl OwnGenericArityScope {
    pub fn new(hook: Option<OwnGenericArityHook>) -> Self {
        let previous = own_generic_arity();
        set_own_generic_arity(hook);
        Self { previous }
    }
}

impl Drop for OwnGenericArityScope {
    fn drop(&mut self) {
        set_own_generic_arity(self.previous.take());
    }
}

/// RAII restore for `OwnArityChain` (see `OwnGenericArityScope`).
pub struct OwnArityChainScope {
    previous: Option<OwnArityChainHook>,
}

impl OwnArityChainScope {
    pub fn new(hook: Option<OwnArityChainHook>) -> Self {
        let previous = own_arity_chain();
        set_own_arity_chain(hook);
        Self { previous }
    }
}

impl Drop for OwnArityChainScope {
    fn drop(&mut self) {
        set_own_arity_chain(self.previous.take());
    }
}

pub struct CSharpNames;

impl CSharpNames {
    pub fn identifier(value: Option<&str>, fallback: &str) -> String {
        let raw: String = match value {
            Some(v) if !v.trim().is_empty() => v.to_string(),
            _ => fallback.to_string(),
        };
        // 已转义的 C# 关键字标识符（如 `@default`）再次清洗时必须保持幂等，不能把前导 `@` 刷成 `_`（`_default`）。
        let value: &str = if raw.len() > 1 && raw.starts_with('@') && Self::is_keyword(&raw[1..]) {
            &raw[1..]
        } else {
            &raw
        };

        let mut builder = String::with_capacity(value.len() + 1);
        for character in value.chars() {
            if builder.is_empty() {
                if is_identifier_start_character(character) {
                    builder.push(character);
                } else if is_identifier_part_character(character) {
                    // 能当标识符的一部分、只是不能打头（数字）：前面垫一个下划线，字符留着（`2` 写成 `_2`）。
                    builder.push('_');
                    builder.push(character);
                } else {
                    builder.push('_');
                }
            } else if is_identifier_part_character(character) {
                builder.push(character);
            } else {
                builder.push('_');
            }
        }

        let starts_ok = builder
            .chars()
            .next()
            .map(is_identifier_start_character)
            .unwrap_or(false);
        if builder.is_empty() || !starts_ok {
            builder.insert(0, '_');
        }

        // 清洗不能造出 `_`：C# 里它是弃元，作用域里一旦有个叫 `_` 的声明（混淆器留下的类型 `2`），所有 `_ = x` 都绑到它头上（CS0122）。
        // 源码里本来就叫 `_` 的（lambda 形参）不动。
        if builder.len() == 1 && builder == "_" && value != "_" {
            builder.push('_');
        }

        if Self::is_keyword(&builder) {
            format!("@{builder}")
        } else {
            builder
        }
    }

    /// C# 保留字（写成标识符要加 @）。`SyntaxFacts.GetKeywordKind` reports
    /// both reserved and contextual keywords.
    pub fn is_keyword(name: &str) -> bool {
        KEYWORDS.contains(&name)
    }

    /// Il2CppDumper / script.json 把共享泛型实例写成 `Foo_object_`。
    /// 那是 `Foo<T>` 的共享方法名，不是源码标识符。
    pub fn strip_shared_generic_suffix(name: Option<&str>) -> Option<String> {
        let name = name?;
        if name.is_empty() {
            return Some(name.to_string());
        }

        // metadata usage / 语义 DisplayName：Foo<object>。Identifier 会把尖括号收成 Foo_object_，
        // 必须先剥掉共享实例后缀。
        if name.ends_with("<object>") && name.chars().count() > 8 {
            return Some(name[..name.len() - 8].to_string());
        }

        // script.json 里泛型方法实例写成 `Start<GameManager.<Load>d__13>`：末尾配平的一组尖括号是类型实参，
        // 发射层另按 MethodKey.GenericArguments 补，这里只留方法名。开头就是 `<` 的（`<Foo>b__0`）不是实例化。
        if name.ends_with('>') {
            if let Some(open) = trailing_instantiation_start(name) {
                if open > 0 {
                    return Some(name[..open].to_string());
                }
            }
        }

        if name.ends_with("_object_") && name.chars().count() > 8 {
            return Some(name[..name.len() - 8].to_string());
        }

        Some(name.to_string())
    }

    /// script / 共享实例把 `Foo<T>` 写成 `Foo<object>` / `Foo_object_`。
    /// 那是一参泛型，不是源码标识符上的 arity 0。
    pub fn open_generic_arity_method(method: &MethodKey) -> i32 {
        if method.generic_arity > 0 {
            return method.generic_arity;
        }

        if method.is_constructed() {
            return method.arguments().len() as i32;
        }

        if has_shared_object_suffix(Some(&method.name)) {
            1
        } else {
            printed_arity(&method.name)
        }
    }

    pub fn open_generic_arity_type(ty: &TypeKey) -> i32 {
        if ty.is_constructed() {
            return ty.arguments().len() as i32;
        }

        let name: &str = &ty.name;
        if has_shared_object_suffix(Some(name)) {
            return 1;
        }

        // 打印形的共享实例名（`DictionaryList<object, object>`）：尾部尖括号里顶层的实参个数。
        let printed = printed_arity(name);
        if printed > 0 {
            return printed;
        }

        match name.find('`') {
            Some(tick) => {
                let rest = &name[tick + 1..];
                if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
                    rest.parse::<i32>().map(|arity| arity.max(0)).unwrap_or(0)
                } else {
                    0
                }
            }
            None => 0,
        }
    }

    pub fn method_identifier(value: Option<&str>, fallback: &str) -> String {
        let stripped = Self::strip_shared_generic_suffix(value);
        Self::identifier(stripped.as_deref(), fallback)
    }

    /// 属性访问器对应的属性名，不是访问器时返回 null。取值器不带参数、赋值器带一个参数；
    /// `get_Item` 这类索引器带参数，不在此列。
    pub fn property_of(method: Option<&str>, argument_count: i32) -> Option<String> {
        let method = method?;
        if method.is_empty() || method.len() <= 4 {
            return None;
        }

        let is_getter = method.starts_with("get_");
        if !is_getter && !method.starts_with("set_") {
            return None;
        }

        if argument_count == if is_getter { 0 } else { 1 } {
            Some(Self::identifier(Some(&method[4..]), "Property"))
        } else {
            None
        }
    }

    /// 这个调用是不是索引器访问，是的话给出下标的个数。属性取值器不带参数，所以"取值器形状的
    /// 名字 + 至少一个参数"只能是索引器；赋值器多带一个值。索引器的默认名是 `Item`，
    /// 但可以改（`string` 的就叫 `Chars`），所以按形状认而不是按名字认。
    pub fn indexer_arity(method: Option<&str>, argument_count: i32) -> Option<i32> {
        let method = method?;
        if method.is_empty() || method.len() <= 4 {
            return None;
        }

        if method.starts_with("get_") {
            return if argument_count >= 1 {
                Some(argument_count)
            } else {
                None
            };
        }

        if method.starts_with("set_") && argument_count >= 2 {
            Some(argument_count - 1)
        } else {
            None
        }
    }

    pub fn is_setter(method: &str) -> bool {
        method.starts_with("set_")
    }

    /// 事件访问器：`add_Foo(h)` / `remove_Foo(h)` 在源码里是 `Foo += h` / `Foo -= h`。
    /// 只认单实参，自定义访问器带更多参数的不动。
    ///
    /// NOTE(contract): the E1 call-site contract fixes this face as
    /// `Option<String>` (the event name); the C# tuple's `IsAdd` side is
    /// available through `event_accessor_full`.
    pub fn event_accessor(method: &str, argument_count: usize) -> Option<String> {
        Self::event_accessor_full(Some(method), argument_count as i32).map(|(name, _)| name)
    }

    /// Faithful C# face of `EventAccessor`: `(Name, IsAdd)`.
    pub fn event_accessor_full(
        method: Option<&str>,
        argument_count: i32,
    ) -> Option<(String, bool)> {
        if argument_count != 1 {
            return None;
        }
        let method = method?;
        if method.is_empty() {
            return None;
        }

        if method.starts_with("add_") && method.len() > 4 {
            return Some((Self::identifier(Some(&method[4..]), "Event"), true));
        }

        if method.starts_with("remove_") && method.len() > 7 {
            return Some((Self::identifier(Some(&method[7..]), "Event"), false));
        }

        None
    }

    const BACKING_SUFFIX: &'static str = "k__BackingField";

    /// 自动属性后备字段的原始属性名，不是后备字段时返回 `null`。
    pub fn backing_property_name(field: Option<&str>) -> Option<String> {
        let field = field?;
        if field.len() <= Self::BACKING_SUFFIX.len() + 2 || !field.starts_with('<') {
            return None;
        }

        let close = field.find('>')?;
        if close > 1 && &field[close + 1..] == Self::BACKING_SUFFIX {
            Some(field[1..close].to_string())
        } else {
            None
        }
    }

    /// 自动属性的后备字段所对应的属性名，不是后备字段时返回 `null`。
    pub fn backing_property(field: Option<&str>) -> Option<String> {
        Self::backing_property_name(field)
            .map(|name| Self::identifier(Some(&name), "Property"))
    }

    /// 字段访问点该写的成员名。后备字段写成属性名，但正在发射的方法自己就是那个属性的访问器
    /// 时不能改写。`is_write`：赋值目标不走 `WellKnownBclMembers` 的属性映射。
    pub fn field_member(
        field: Option<&str>,
        owner_property: Option<&str>,
        declaring_type: Option<&TypeKey>,
        is_write: bool,
    ) -> String {
        if !is_write {
            if let Some(ty) = declaring_type {
                if let Some(well_known) = WellKnownBclMembers::property_name_of(ty, field) {
                    if owner_property != Some(well_known.as_str()) {
                        return well_known;
                    }
                }
            }
        }

        match Self::backing_property(field) {
            Some(property) if owner_property != Some(property.as_str()) => property,
            _ => Self::identifier(field, "field"),
        }
    }

    /// 正在发射的方法若是属性访问器，给出那个属性名——同名的属性桩会与它撞名。
    pub fn accessor_property(method: Option<&str>) -> Option<String> {
        let method = method?;
        if method.len() > 4 && (method.starts_with("get_") || method.starts_with("set_")) {
            Some(Self::identifier(Some(&method[4..]), "Property"))
        } else {
            None
        }
    }

    pub fn type_name(value: &str) -> String {
        Self::generic_type_name("", value, None)
    }

    /// 把带 arity 的名字与实参渲染成合法的 C# 类型名。嵌套泛型的实参属于声明它的那一层。
    /// (Full C# doc: reference `GenericTypeName`.)
    pub fn generic_type_name(ns: &str, name: &str, arguments: Option<&[String]>) -> String {
        let namespace_segments: Vec<(String, i32)> = ns
            .split(['.', '+'])
            .filter(|segment| !segment.is_empty())
            .map(split_arity)
            .collect();
        let mut segments: Vec<(String, i32)> = namespace_segments.clone();
        segments.extend(
            name.split(['.', '+'])
                .filter(|segment| !segment.is_empty())
                .map(split_arity),
        );
        if segments.is_empty() {
            return match arguments {
                Some(args) if !args.is_empty() => {
                    format!("UnknownType<{}>", args.join(", "))
                }
                _ => "UnknownType".to_string(),
            };
        }

        let explicit_arity: i32 = segments.iter().map(|segment| segment.1).sum();
        let mut assigned: Vec<Vec<String>> = vec![Vec::new(); segments.len()];

        match arguments {
            None => {
                for (index, segment) in segments.iter().enumerate() {
                    for _ in 0..segment.1 {
                        assigned[index].push("object".to_string());
                    }
                }
            }
            Some(args) => {
                // 名字不带 arity、又有同名而元数不同的兄弟：按实参个数认出是哪个定义，
                // 实参逐层分给外层和它自己（OwnArityChain session hook）。
                let chain = if explicit_arity == 0 && !args.is_empty() {
                    own_arity_chain()
                        .and_then(|hook| hook(ns, name, args.len() as i32))
                        .filter(|chain| chain.len() <= segments.len())
                } else {
                    None
                };
                if let Some(chain) = chain {
                    let mut cursor = 0usize;
                    for (level, count) in chain.iter().enumerate() {
                        let slot = segments.len() - chain.len() + level;
                        let take = (*count).max(0) as usize;
                        let end = (cursor + take).min(args.len());
                        if cursor < args.len() {
                            assigned[slot].extend(args[cursor..end].iter().cloned());
                        }
                        cursor = cursor.saturating_add(take);
                    }
                } else if explicit_arity == 0
                    && own_arities(&segments)
                        .is_some_and(|own| own.iter().sum::<i32>() == args.len() as i32)
                {
                    // dump 来的嵌套名不带 arity：按 metadata 认出哪一段是外层类型、每层自己有几个形参。
                    // (The hook is a pure metadata lookup; the C# pattern binds its single
                    // result, here it is consulted in the guard and again for the values.)
                    let own = own_arities(&segments).unwrap_or_default();
                    let mut cursor = 0usize;
                    for (index, count) in own.iter().enumerate() {
                        let take = (*count).max(0) as usize;
                        let end = (cursor + take).min(args.len());
                        if cursor < args.len() {
                            assigned[index].extend(args[cursor..end].iter().cloned());
                        }
                        cursor = cursor.saturating_add(take);
                    }
                } else if explicit_arity == 0 {
                    let slot = namespace_segments.len().min(segments.len() - 1);
                    assigned[slot].extend(args.iter().cloned());
                } else {
                    let mut cursor = 0usize;
                    for index in 0..segments.len() {
                        for _slot in 0..segments[index].1 {
                            if cursor < args.len() {
                                assigned[index].push(args[cursor].clone());
                            } else {
                                assigned[index].push("object".to_string());
                            }
                            cursor += 1;
                        }
                    }

                    if cursor < args.len() {
                        let last = segments.len() - 1;
                        assigned[last].extend(args[cursor..].iter().cloned());
                    }
                }
            }
        }

        let mut parts = Vec::with_capacity(segments.len());
        for (index, segment) in segments.iter().enumerate() {
            let stripped = Self::strip_shared_generic_suffix(Some(&segment.0));
            let mut part = Self::identifier(stripped.as_deref(), "UnknownType");
            if !assigned[index].is_empty() {
                part.push('<');
                part.push_str(&assigned[index].join(", "));
                part.push('>');
            }
            parts.push(part);
        }

        parts.join(".")
    }

    /// C# 匿名类型（`<>f__AnonymousTypeN`M`）名字判别。
    pub fn is_anonymous_type_name(name: Option<&str>) -> bool {
        match name {
            Some(name) if !name.is_empty() => {
                name.starts_with("<>f__AnonymousType")
                    || name.starts_with("__f__AnonymousType")
                    || name.contains("+<>f__AnonymousType")
                    || name.contains(".<>f__AnonymousType")
            }
            _ => false,
        }
    }
}

fn is_identifier_start_character(character: char) -> bool {
    // NOTE(port): Roslyn also admits letter categories Lm/Lo/Nl etc.;
    // `is_alphabetic` is the established local approximation.
    character == '_' || character.is_alphabetic()
}

fn is_identifier_part_character(character: char) -> bool {
    character == '_' || character.is_alphanumeric()
}

fn printed_arity(name: &str) -> i32 {
    if !name.ends_with('>') {
        return 0;
    }

    let bytes = name.as_bytes();
    let mut depth: i32 = 0;
    let mut count: i32 = 1;
    let mut index = bytes.len();
    while index > 1 {
        index -= 1;
        match bytes[index] {
            b'>' => depth += 1,
            b'<' => {
                depth -= 1;
                if depth == 0 {
                    return count;
                }
            }
            b',' if depth == 1 => count += 1,
            _ => {}
        }
    }

    0
}

fn has_shared_object_suffix(name: Option<&str>) -> bool {
    match name {
        Some(name) if !name.is_empty() => name.ends_with("<object>") || name.ends_with("_object_"),
        _ => false,
    }
}

/// 名字末尾那组配平尖括号的起点；不配平或不在末尾就返回 `None`。
fn trailing_instantiation_start(name: &str) -> Option<usize> {
    let bytes = name.as_bytes();
    let mut depth: i32 = 0;
    let mut index = bytes.len();
    while index > 0 {
        index -= 1;
        match bytes[index] {
            b'>' => depth += 1,
            b'<' => {
                depth -= 1;
                if depth == 0 {
                    return Some(index);
                }
            }
            _ => {}
        }
    }
    None
}

/// 每一段自己的泛型形参个数（命名空间段为 0）；最内层对不上类型定义时给 None（照旧分配）。
fn own_arities(segments: &[(String, i32)]) -> Option<Vec<i32>> {
    let lookup = own_generic_arity()?;

    let mut own = Vec::with_capacity(segments.len());
    let mut prefix = String::new();
    let mut last: Option<i32> = None;
    for segment in segments {
        if prefix.is_empty() {
            prefix = segment.0.clone();
        } else {
            prefix.push('.');
            prefix.push_str(&segment.0);
        }
        last = lookup(&prefix);
        own.push(last.unwrap_or(0));
    }

    if last.is_none() { None } else { Some(own) }
}

fn split_arity(segment: &str) -> (String, i32) {
    let Some(tick) = segment.find('`') else {
        return (segment.to_string(), 0);
    };

    let digits = &segment[tick + 1..];
    let count = digits.bytes().take_while(|b| b.is_ascii_digit()).count();
    let arity = if count > 0 {
        digits[..count].parse::<i32>().unwrap_or(0)
    } else {
        0
    };
    (segment[..tick].to_string(), arity)
}

/// Roslyn `SyntaxFacts.GetKeywordKind` spelling set: reserved keywords only
/// (contextual keywords are reported by `GetContextualKeywordKind`, and are
/// legal identifiers without `@`).
const KEYWORDS: &[&str] = &[
    "abstract",
    "as",
    "base",
    "bool",
    "break",
    "byte",
    "case",
    "catch",
    "char",
    "checked",
    "class",
    "const",
    "continue",
    "decimal",
    "default",
    "delegate",
    "do",
    "double",
    "else",
    "enum",
    "event",
    "explicit",
    "extern",
    "false",
    "finally",
    "fixed",
    "float",
    "for",
    "foreach",
    "goto",
    "if",
    "implicit",
    "in",
    "int",
    "interface",
    "internal",
    "is",
    "lock",
    "long",
    "namespace",
    "new",
    "null",
    "object",
    "operator",
    "out",
    "override",
    "params",
    "private",
    "protected",
    "public",
    "readonly",
    "ref",
    "return",
    "sbyte",
    "sealed",
    "short",
    "sizeof",
    "stackalloc",
    "static",
    "string",
    "struct",
    "switch",
    "this",
    "throw",
    "true",
    "try",
    "typeof",
    "uint",
    "ulong",
    "unchecked",
    "unsafe",
    "ushort",
    "using",
    "virtual",
    "void",
    "volatile",
    "while",
];
