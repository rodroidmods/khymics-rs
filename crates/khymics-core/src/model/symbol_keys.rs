//! Port of `Khymics.Decompiler/Model/SymbolKeys.cs`.

use std::collections::hash_map::DefaultHasher;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use super::safe_numerics;

/// Canonical type reference.
///
/// The C# `record struct` has hand-written content equality (the default
/// `ImmutableArray` equality compares the backing array by reference) and a
/// deliberately cheap hash that only covers assembly / namespace / name and the
/// number of generic arguments. Reproduce both: hashing the argument contents
/// made the full export go from roughly 25 minutes to 70 minutes.
#[derive(Clone, Debug)]
pub struct TypeKey {
    pub assembly: Arc<str>,
    pub namespace: Arc<str>,
    pub name: Arc<str>,
    pub generic_arguments: Arc<[TypeKey]>,
}

impl TypeKey {
    pub fn new(
        assembly: impl Into<Arc<str>>,
        namespace: impl Into<Arc<str>>,
        name: impl Into<Arc<str>>,
    ) -> Self {
        Self {
            assembly: assembly.into(),
            namespace: namespace.into(),
            name: name.into(),
            generic_arguments: Arc::from(Vec::<TypeKey>::new()),
        }
    }

    pub fn with_generic_arguments(
        assembly: impl Into<Arc<str>>,
        namespace: impl Into<Arc<str>>,
        name: impl Into<Arc<str>>,
        generic_arguments: impl Into<Arc<[TypeKey]>>,
    ) -> Self {
        Self {
            assembly: assembly.into(),
            namespace: namespace.into(),
            name: name.into(),
            generic_arguments: generic_arguments.into(),
        }
    }

    pub fn arguments(&self) -> &[TypeKey] {
        &self.generic_arguments
    }

    pub fn is_constructed(&self) -> bool {
        !self.generic_arguments.is_empty()
    }

    /// Key with the arguments removed, keeping the name spelling untouched.
    pub fn definition(&self) -> TypeKey {
        if self.is_constructed() {
            Self::new(
                self.assembly.clone(),
                self.namespace.clone(),
                self.name.clone(),
            )
        } else {
            self.clone()
        }
    }

    /// Number of type parameters, including those of enclosing types.
    pub fn arity(&self) -> i32 {
        if !self.generic_arguments.is_empty() {
            return self.generic_arguments.len() as i32;
        }

        let name: &str = &self.name;
        let ns: &str = &self.namespace;
        let head = trim_trailing_arguments(name);
        let name_arity = if head.len() != name.len() {
            count_top_level_type_arguments(&name.as_bytes()[head.len() + 1..name.len() - 1])
        } else {
            written_arity(name)
        };
        let ns_arity = written_arity(ns) + printed_generic_arity(ns);
        ns_arity + name_arity
    }

    pub fn full_name(&self) -> String {
        if self.namespace.is_empty() {
            self.name.to_string()
        } else {
            format!("{}.{}", self.namespace, self.name)
        }
    }

    /// Recognizes the BCL core-library assembly aliases.
    pub fn is_core_lib_assembly(assembly: &str) -> bool {
        if assembly.is_empty() {
            return false;
        }

        let stem = strip_dll_suffix(assembly);
        stem.eq_ignore_ascii_case("mscorlib")
            || stem.eq_ignore_ascii_case("System.Private.CoreLib")
            || stem.eq_ignore_ascii_case("netstandard")
            || stem.eq_ignore_ascii_case("System.Runtime")
    }

    /// Whether two assembly names are equivalent (ignoring `.dll`, and treating
    /// core-library aliases as equivalent).
    pub fn same_assembly_or_core_lib(left: &str, right: &str) -> bool {
        if left.eq_ignore_ascii_case(right) {
            return true;
        }

        if Self::is_core_lib_assembly(left) && Self::is_core_lib_assembly(right) {
            return true;
        }

        if left.is_empty() || right.is_empty() {
            return false;
        }

        let left_stem = strip_dll_suffix(left);
        let right_stem = strip_dll_suffix(right);
        left_stem.eq_ignore_ascii_case(right_stem)
    }

    /// Whether two keys denote the same type definition: same full name and
    /// same arity.
    pub fn same_definition(left: &TypeKey, right: &TypeKey) -> bool {
        if left.name == right.name && left.namespace == right.namespace {
            // Names are identical, so the arity can only differ through the
            // arguments: one side carries them, the other does not.
            return left.arguments().len() == right.arguments().len()
                || left.arity() == right.arity();
        }

        canonical_full_name(left) == canonical_full_name(right) && left.arity() == right.arity()
    }
}

impl Default for TypeKey {
    fn default() -> Self {
        Self {
            assembly: Arc::from(""),
            namespace: Arc::from(""),
            name: Arc::from(""),
            generic_arguments: Arc::from(Vec::<TypeKey>::new()),
        }
    }
}

impl PartialEq for TypeKey {
    fn eq(&self, other: &Self) -> bool {
        self.assembly == other.assembly
            && self.namespace == other.namespace
            && self.name == other.name
            && self.arguments() == other.arguments()
    }
}

impl Eq for TypeKey {}

impl Hash for TypeKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        // Cheap hash: never walk the arguments.
        self.assembly.hash(state);
        self.namespace.hash(state);
        self.name.hash(state);
        self.arguments().len().hash(state);
    }
}

impl fmt::Display for TypeKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.assembly, self.full_name())
    }
}

fn count_top_level_type_arguments(inner: &[u8]) -> i32 {
    if inner.is_empty() {
        return 0;
    }

    let mut angle_depth: i32 = 0;
    let mut bracket_depth: i32 = 0;
    let mut count: i32 = 1;
    for &character in inner {
        match character {
            b'<' => angle_depth += 1,
            b'>' => angle_depth -= 1,
            b'[' => bracket_depth += 1,
            b']' => bracket_depth -= 1,
            b',' if angle_depth == 0 && bracket_depth == 0 => count += 1,
            _ => {}
        }
    }

    count
}

fn printed_generic_arity(text: &str) -> i32 {
    if !text.contains('<') {
        return 0;
    }

    let bytes = text.as_bytes();
    let mut total: i32 = 0;
    let mut index = 0usize;
    while index < bytes.len() {
        if bytes[index] == b'<' && index > 0 && bytes[index - 1] != b'.' {
            let mut depth: i32 = 0;
            let mut end = index;
            while end < bytes.len() {
                if bytes[end] == b'<' {
                    depth += 1;
                } else if bytes[end] == b'>' {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                end += 1;
            }

            if end < bytes.len() && depth == 0 {
                total = total.wrapping_add(count_top_level_type_arguments(&bytes[index + 1..end]));
                index = end + 1;
                continue;
            }
        }

        index += 1;
    }

    total
}

fn written_arity(text: &str) -> i32 {
    let mut total: i32 = 0;
    let bytes = text.as_bytes();
    let mut tick = text.find('`');
    while let Some(position) = tick {
        let mut end = position + 1;
        while end < bytes.len() && bytes[end].is_ascii_digit() {
            end += 1;
        }

        if end > position + 1 {
            if let Some(parsed) = safe_numerics::try_parse_ascii_int32(&text[position + 1..end]) {
                total = total.wrapping_add(parsed);
            }
        }

        tick = text[position + 1..]
            .find('`')
            .map(|offset| position + 1 + offset);
    }

    total
}

fn canonical_full_name(key: &TypeKey) -> String {
    let name = trim_trailing_arguments(&key.name);
    let namespace = strip_printed_arguments(&key.namespace);
    let full = if namespace.is_empty() {
        name.to_string()
    } else {
        format!("{namespace}.{name}")
    };
    strip_arity(&full)
}

fn strip_printed_arguments(text: &str) -> String {
    if !text.contains('<') {
        return text.to_string();
    }

    let bytes = text.as_bytes();
    let mut builder = String::with_capacity(text.len());
    let mut index = 0usize;
    while index < bytes.len() {
        if bytes[index] == b'<' && index > 0 && bytes[index - 1] != b'.' {
            let mut depth: i32 = 0;
            let mut end = index;
            while end < bytes.len() {
                if bytes[end] == b'<' {
                    depth += 1;
                } else if bytes[end] == b'>' {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                end += 1;
            }

            if end < bytes.len() && depth == 0 {
                index = end + 1;
                continue;
            }
        }

        let character = text[index..]
            .chars()
            .next()
            .expect("index is always on a char boundary");
        builder.push(character);
        index += character.len_utf8();
    }

    builder
}

fn trim_trailing_arguments(name: &str) -> &str {
    if !name.ends_with('>') {
        return name;
    }

    let bytes = name.as_bytes();
    let mut depth: i32 = 0;
    for index in (1..bytes.len()).rev() {
        if bytes[index] == b'>' {
            depth += 1;
        } else if bytes[index] == b'<' {
            depth -= 1;
            if depth == 0 {
                return &name[..index];
            }
        }
    }

    name
}

fn strip_arity(text: &str) -> String {
    if !text.contains('`') {
        return text.to_string();
    }

    // C# `StripArity` skips a '`' plus following `char.IsDigit` chars (Unicode
    // category Nd). Rust std has no Nd-only predicate; `char::is_numeric`
    // (Nd + Nl + No) is the closest available approximation.
    let mut builder = String::with_capacity(text.len());
    let mut start = 0usize;
    let mut chars = text.char_indices().peekable();
    while let Some((index, character)) = chars.next() {
        if character == '`' {
            builder.push_str(&text[start..index]);
            while let Some(&(_, next)) = chars.peek() {
                if next.is_numeric() {
                    chars.next();
                } else {
                    break;
                }
            }
            start = chars
                .peek()
                .map(|(next_index, _)| *next_index)
                .unwrap_or(text.len());
        }
    }
    builder.push_str(&text[start..]);
    builder
}

fn strip_dll_suffix(assembly: &str) -> &str {
    if let Some(tail) = assembly.get(assembly.len().saturating_sub(4)..) {
        if tail.eq_ignore_ascii_case(".dll") {
            return &assembly[..assembly.len() - 4];
        }
    }
    assembly
}

/// Canonical method reference.
#[derive(Clone, Debug)]
pub struct MethodKey {
    pub declaring_type: TypeKey,
    pub name: Arc<str>,
    pub token: Option<u32>,
    pub generic_arity: i32,
    pub generic_arguments: Arc<[TypeKey]>,
}

impl MethodKey {
    pub fn new(declaring_type: TypeKey, name: impl Into<Arc<str>>) -> Self {
        Self {
            declaring_type,
            name: name.into(),
            token: None,
            generic_arity: 0,
            generic_arguments: Arc::from(Vec::<TypeKey>::new()),
        }
    }

    pub fn with_token(mut self, token: u32) -> Self {
        self.token = Some(token);
        self
    }

    pub fn with_generic_arity(mut self, generic_arity: i32) -> Self {
        self.generic_arity = generic_arity;
        self
    }

    pub fn with_generic_arguments(mut self, generic_arguments: impl Into<Arc<[TypeKey]>>) -> Self {
        self.generic_arguments = generic_arguments.into();
        self
    }

    pub fn arguments(&self) -> &[TypeKey] {
        &self.generic_arguments
    }

    pub fn is_constructed(&self) -> bool {
        !self.generic_arguments.is_empty()
    }
}

impl PartialEq for MethodKey {
    fn eq(&self, other: &Self) -> bool {
        self.declaring_type == other.declaring_type
            && self.name == other.name
            && self.token == other.token
            && self.generic_arity == other.generic_arity
            && self.arguments() == other.arguments()
    }
}

impl Eq for MethodKey {}

impl Hash for MethodKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.declaring_type.hash(state);
        self.name.hash(state);
        self.token.hash(state);
        self.generic_arity.hash(state);
        self.arguments().len().hash(state);
    }
}

impl fmt::Display for MethodKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.token {
            None => write!(
                f,
                "{}::{}`{}",
                self.declaring_type, self.name, self.generic_arity
            ),
            Some(token) => write!(
                f,
                "{}::{}`{}[0x{:08X}]",
                self.declaring_type, self.name, self.generic_arity, token
            ),
        }
    }
}

/// Canonical field reference.
///
/// Equality intentionally keeps the C# contract: same declaring type and name,
/// and tokens match when either is absent or both are equal. This relation is
/// not transitive (two distinct tokens both match a token-less key), exactly as
/// in C#. The hash only covers `(DeclaringType, Name)`.
#[derive(Clone, Debug)]
pub struct FieldKey {
    pub declaring_type: TypeKey,
    pub name: Arc<str>,
    pub token: Option<u32>,
}

impl FieldKey {
    pub fn new(declaring_type: TypeKey, name: impl Into<Arc<str>>) -> Self {
        Self {
            declaring_type,
            name: name.into(),
            token: None,
        }
    }

    pub fn with_token(mut self, token: u32) -> Self {
        self.token = Some(token);
        self
    }

    /// Comparator that ignores the token (`FieldKey.ByDeclaringAndName`).
    pub fn by_declaring_and_name() -> DeclaringAndNameComparer {
        DeclaringAndNameComparer
    }

    /// Whether two keys denote the same field definition.
    pub fn same_definition(left: &FieldKey, right: &FieldKey) -> bool {
        if left.name != right.name {
            return false;
        }

        let same = match (left.token, right.token) {
            (Some(a), Some(b))
                if TypeKey::same_assembly_or_core_lib(
                    &left.declaring_type.assembly,
                    &right.declaring_type.assembly,
                ) =>
            {
                a == b
            }
            _ => TypeKey::same_definition(&left.declaring_type, &right.declaring_type),
        };

        same
    }
}

impl PartialEq for FieldKey {
    fn eq(&self, other: &Self) -> bool {
        self.declaring_type == other.declaring_type
            && self.name == other.name
            && (self.token.is_none() || other.token.is_none() || self.token == other.token)
    }
}

impl Eq for FieldKey {}

impl Hash for FieldKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.declaring_type.hash(state);
        self.name.hash(state);
    }
}

impl fmt::Display for FieldKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.token {
            None => write!(f, "{}::{}", self.declaring_type, self.name),
            Some(token) => write!(f, "{}::{}[0x{:08X}]", self.declaring_type, self.name, token),
        }
    }
}

/// `(DeclaringType, Name)` equality comparer for [`FieldKey`], ignoring the
/// token. Mirrors `FieldKey.ByDeclaringAndName`.
#[derive(Clone, Copy, Debug, Default)]
pub struct DeclaringAndNameComparer;

impl DeclaringAndNameComparer {
    pub fn equals(&self, x: &FieldKey, y: &FieldKey) -> bool {
        x.declaring_type == y.declaring_type && x.name == y.name
    }

    pub fn hash(&self, obj: &FieldKey) -> u64 {
        let mut hasher = DefaultHasher::new();
        obj.declaring_type.hash(&mut hasher);
        obj.name.hash(&mut hasher);
        hasher.finish()
    }
}
