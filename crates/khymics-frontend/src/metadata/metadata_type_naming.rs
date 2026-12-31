//! Port of `Khymics.Decompiler/Metadata/MetadataTypeNaming.cs`.
//!
//! Writes decoded `Il2CppTypeNode`s as C# type names. The C# calls
//! `Emit.CSharpNames.Identifier`; that helper lives in the Emit layer, which is
//! not part of this crate, so a faithful private copy is provided here.

use khymics_core::model::safe_numerics;

use super::global_metadata_models::StringLiteralLayout;
use super::il2cpp_type_graph::{
    ARRAY, BY_REF_KIND, C_MOD_OPT, C_MOD_REQD, CLASS, GENERIC_INSTANCE, Il2CppTypeGraph,
    Il2CppTypeNode, M_VAR, PTR, SZ_ARRAY, VALUE_TYPE, VAR,
};
use super::metadata_blob_reader::{BlobValue, MetadataBlobReader};
use super::metadata_members::{
    MetadataDefaultValue, MetadataGenericParameter, MetadataMemberModel,
};

/// `MetadataTypeNaming`.
pub struct MetadataTypeNaming<'m, 'g> {
    model: &'m MetadataMemberModel,
    graph: Option<&'g Il2CppTypeGraph<'g>>,
}

const PRIMITIVES: &[(&str, &str)] = &[
    ("System.Void", "void"),
    ("System.Boolean", "bool"),
    ("System.Char", "char"),
    ("System.SByte", "sbyte"),
    ("System.Byte", "byte"),
    ("System.Int16", "short"),
    ("System.UInt16", "ushort"),
    ("System.Int32", "int"),
    ("System.UInt32", "uint"),
    ("System.Int64", "long"),
    ("System.UInt64", "ulong"),
    ("System.Single", "float"),
    ("System.Double", "double"),
    ("System.String", "string"),
    ("System.Object", "object"),
    ("System.IntPtr", "nint"),
    ("System.UIntPtr", "nuint"),
    ("System.Decimal", "decimal"),
];

const BY_KIND: &[(i32, &str)] = &[
    (0x01, "void"),
    (0x02, "bool"),
    (0x03, "char"),
    (0x04, "sbyte"),
    (0x05, "byte"),
    (0x06, "short"),
    (0x07, "ushort"),
    (0x08, "int"),
    (0x09, "uint"),
    (0x0A, "long"),
    (0x0B, "ulong"),
    (0x0C, "float"),
    (0x0D, "double"),
    (0x0E, "string"),
    (0x16, "System.TypedReference"),
    (0x18, "nint"),
    (0x19, "nuint"),
    (0x1B, "nint"),
    (0x1C, "object"),
];

impl<'m, 'g> MetadataTypeNaming<'m, 'g> {
    pub fn new(model: &'m MetadataMemberModel, graph: Option<&'g Il2CppTypeGraph<'g>>) -> Self {
        Self { model, graph }
    }

    pub fn definition_name(
        &self,
        type_definition_index: i32,
        with_namespace: bool,
        with_generics: bool,
    ) -> String {
        self.definition_name_core(
            type_definition_index,
            with_namespace,
            with_generics,
            None,
            0,
        )
    }

    fn definition_name_core(
        &self,
        type_definition_index: i32,
        with_namespace: bool,
        with_generics: bool,
        visited: Option<&mut std::collections::HashSet<i32>>,
        depth: i32,
    ) -> String {
        let Some(ty) = self.model.type_at(type_definition_index) else {
            return "object".to_string();
        };

        let declaring = self.model.declaring_types_cached();
        let mut owned = std::collections::HashSet::new();
        let mut visited = visited;
        let mut builder = String::new();
        if depth < 32 {
            if let Some(&outer) = declaring.get(&type_definition_index) {
                if outer != type_definition_index {
                    let set: &mut std::collections::HashSet<i32> = match visited.as_mut() {
                        Some(set) => set,
                        None => {
                            owned.insert(type_definition_index);
                            &mut owned
                        }
                    };
                    if set.insert(outer) {
                        builder.push_str(&self.definition_name_core(
                            outer,
                            with_namespace,
                            with_generics,
                            Some(set),
                            depth + 1,
                        ));
                        builder.push('.');
                    } else if with_namespace && !ty.namespace.is_empty() {
                        builder.push_str(&ty.namespace);
                        builder.push('.');
                    }
                    return self.finish_definition_name(
                        builder,
                        ty,
                        with_generics,
                        type_definition_index,
                    );
                }
            }
        }

        if with_namespace && !ty.namespace.is_empty() {
            builder.push_str(&ty.namespace);
            builder.push('.');
        }

        self.finish_definition_name(builder, ty, with_generics, type_definition_index)
    }

    fn finish_definition_name(
        &self,
        mut builder: String,
        ty: &super::metadata_members::MetadataTypeMembers,
        with_generics: bool,
        type_definition_index: i32,
    ) -> String {
        builder.push_str(&Self::simple(&ty.name));
        if with_generics {
            let names = self.own_parameters(type_definition_index);
            if !names.is_empty() {
                builder.push('<');
                builder.push_str(&names.join(", "));
                builder.push('>');
            }
        }
        builder
    }

    pub fn own_parameters(&self, type_definition_index: i32) -> Vec<String> {
        let Some(ty) = self.model.type_at(type_definition_index) else {
            return Vec::new();
        };
        let names = self.parameters(ty.generic_container_index);
        let inherited = self.inherited_arity(type_definition_index);
        if inherited > 0 && inherited as usize <= names.len() {
            names[inherited as usize..].to_vec()
        } else {
            names
        }
    }

    pub fn own_generic_parameters(
        &self,
        type_definition_index: i32,
    ) -> Vec<MetadataGenericParameter> {
        let Some(ty) = self.model.type_at(type_definition_index) else {
            return Vec::new();
        };
        let parameters = self.generic_parameters(ty.generic_container_index);
        let inherited = self.inherited_arity(type_definition_index);
        if inherited > 0 && inherited as usize <= parameters.len() {
            parameters[inherited as usize..].to_vec()
        } else {
            parameters
        }
    }

    fn inherited_arity(&self, type_definition_index: i32) -> i32 {
        let declaring = self.model.declaring_types_cached();
        match declaring.get(&type_definition_index) {
            Some(&outer) if outer != type_definition_index => match self.model.type_at(outer) {
                Some(declaring) => self.arity(declaring.generic_container_index),
                None => 0,
            },
            _ => 0,
        }
    }

    pub fn generic_parameters(&self, container_index: i32) -> Vec<MetadataGenericParameter> {
        if container_index < 0 || container_index as usize >= self.model.generic_containers.len() {
            return Vec::new();
        }
        let container = &self.model.generic_containers[container_index as usize];
        let mut builder = Vec::new();
        for slot in 0..container.type_argument_count {
            let index = container.generic_parameter_start + slot;
            if index >= 0 && (index as usize) < self.model.generic_parameters.len() {
                builder.push(self.model.generic_parameters[index as usize].clone());
            }
        }
        builder
    }

    fn arity(&self, container_index: i32) -> i32 {
        if container_index >= 0 && (container_index as usize) < self.model.generic_containers.len()
        {
            self.model.generic_containers[container_index as usize]
                .type_argument_count
                .max(0)
        } else {
            0
        }
    }

    pub fn render(&self, type_index: i32) -> String {
        match self.node(type_index) {
            Some(node) => self.render_node(&node),
            None => "object".to_string(),
        }
    }

    pub fn render_node(&self, node: &Il2CppTypeNode) -> String {
        match node.kind {
            SZ_ARRAY => format!("{}[]", self.element(node)),
            ARRAY => {
                let commas = ",".repeat((node.array_rank.max(1) - 1) as usize);
                format!("{}[{commas}]", self.element(node))
            }
            PTR => format!("{}*", self.element(node)),
            BY_REF_KIND | C_MOD_REQD | C_MOD_OPT => self.element(node),
            VAR | M_VAR => match node.generic_parameter_index {
                Some(parameter)
                    if parameter >= 0
                        && (parameter as usize) < self.model.generic_parameters.len() =>
                {
                    csharp_identifier(&self.model.generic_parameters[parameter as usize].name, "T")
                }
                _ => "object".to_string(),
            },
            CLASS | VALUE_TYPE => self.named(node.type_definition_index, true),
            GENERIC_INSTANCE => {
                let arguments = node.arguments();
                if !arguments.is_empty() {
                    if let Some(nested) =
                        self.nested_generic_name(node.type_definition_index, arguments)
                    {
                        return nested;
                    }
                }

                if arguments.len() == 1 {
                    if let Some(generic) = node.type_definition_index {
                        if let Some(ty) = self.model.type_at(generic) {
                            if ty.namespace == "System" && ty.name == "Nullable`1" {
                                return format!("{}?", self.render_node(&arguments[0]));
                            }
                        }
                    }
                }

                let name = self.named(node.type_definition_index, arguments.is_empty());
                if arguments.is_empty() {
                    name
                } else {
                    let rendered: Vec<String> =
                        arguments.iter().map(|arg| self.render_node(arg)).collect();
                    format!("{name}<{}>", rendered.join(", "))
                }
            }
            _ => BY_KIND
                .iter()
                .find(|(kind, _)| *kind == node.kind)
                .map(|(_, name)| (*name).to_string())
                .unwrap_or_else(|| "object".to_string()),
        }
    }

    fn nested_generic_name(
        &self,
        definition: Option<i32>,
        arguments: &[Il2CppTypeNode],
    ) -> Option<String> {
        let index = definition?;
        let declaring = self.model.declaring_types_cached();
        let parent = *declaring.get(&index)?;
        if parent == index {
            return None;
        }

        let mut chain = vec![index];
        let mut current = parent;
        while chain.len() < 32 {
            chain.insert(0, current);
            match declaring.get(&current) {
                Some(&next) if next != current => current = next,
                _ => break,
            }
        }

        let mut builder = String::new();
        if let Some(ty) = self.model.type_at(chain[0]) {
            if !ty.namespace.is_empty() {
                builder.push_str(&ty.namespace);
                builder.push('.');
            }
        }

        let mut used = 0usize;
        let mut inherited = 0i32;
        for (level, &type_index) in chain.iter().enumerate() {
            let Some(ty) = self.model.type_at(type_index) else {
                return None;
            };
            let total = self.arity(ty.generic_container_index);
            let own = total - inherited;
            if own < 0 || used + own as usize > arguments.len() {
                return None;
            }

            if level > 0 {
                builder.push('.');
            }
            builder.push_str(&Self::simple(&ty.name));
            if own > 0 {
                let rendered: Vec<String> = arguments[used..used + own as usize]
                    .iter()
                    .map(|arg| self.render_node(arg))
                    .collect();
                builder.push('<');
                builder.push_str(&rendered.join(", "));
                builder.push('>');
            }

            used += own as usize;
            inherited = total;
        }

        if used == arguments.len() {
            Some(builder)
        } else {
            None
        }
    }

    pub fn node(&self, type_index: i32) -> Option<Il2CppTypeNode> {
        self.graph?.decode(type_index)
    }

    pub fn field_constant(&self, field_index: i32) -> Option<BlobValue> {
        self.model
            .field_defaults
            .get(&field_index)
            .and_then(|value| self.constant(*value))
    }

    pub fn parameter_constant(&self, parameter_index: i32) -> Option<BlobValue> {
        self.try_parameter_default(parameter_index).flatten()
    }

    /// Returns `None` when there is no default; `Some(None)` for an explicit null
    /// (`dataIndex == -1`, il2cpp `kDefaultValueIndexNull`); `Some(Some(v))` otherwise.
    pub fn try_parameter_default(&self, parameter_index: i32) -> Option<Option<BlobValue>> {
        let stored = self.model.parameter_defaults.get(&parameter_index)?;
        if stored.data_index < 0 {
            return Some(None);
        }
        Some(self.constant(*stored))
    }

    fn constant(&self, value: MetadataDefaultValue) -> Option<BlobValue> {
        let blob = &self.model.default_value_data;
        let offset = value.data_index;
        if offset < 0 || offset as usize >= blob.len() {
            return None;
        }
        let kind = self.kind(value.type_index);
        MetadataBlobReader::read(&blob[offset as usize..], kind, self.model.version >= 29)
    }

    fn kind(&self, type_index: i32) -> i32 {
        let Some(node) = self.node(type_index) else {
            return 0;
        };

        if !matches!(node.kind, VALUE_TYPE | CLASS) {
            return node.kind;
        }
        let Some(definition) = node.type_definition_index else {
            return node.kind;
        };
        let Some(ty) = self.model.type_at(definition) else {
            return node.kind;
        };
        if !ty.is_enum() {
            return node.kind;
        }

        let end = ty.fields.end().unwrap_or(ty.fields.start);
        for index in ty.fields.start..end {
            if index < 0 || index as usize >= self.model.fields.len() {
                continue;
            }
            let field = &self.model.fields[index as usize];
            if field.name == "value__" {
                if let Some(underlying) = self.node(field.type_index) {
                    return underlying.kind;
                }
            }
        }

        0x08
    }

    pub fn parameters(&self, container_index: i32) -> Vec<String> {
        if container_index < 0 || container_index as usize >= self.model.generic_containers.len() {
            return Vec::new();
        }
        let container = &self.model.generic_containers[container_index as usize];
        let mut builder = Vec::new();
        for slot in 0..container.type_argument_count {
            let index = container.generic_parameter_start + slot;
            if index >= 0 && (index as usize) < self.model.generic_parameters.len() {
                builder.push(self.model.generic_parameters[index as usize].name.clone());
            }
        }
        builder
    }

    /// Backtick arity suffixes are il2cpp-only; compiler-generated `<`/`>` are
    /// replaced with `_` so the name parses as a C# identifier.
    pub fn simple(name: &str) -> String {
        let mark = name.find('`');
        let core = match mark {
            Some(position) => &name[..position],
            None => name,
        };

        const STATIC_ARRAY_PREFIX: &str = "__StaticArrayInitTypeSize";
        if let Some(rest) = core.strip_prefix(STATIC_ARRAY_PREFIX) {
            let suffix = rest.trim();
            if let Some(number) = suffix.strip_prefix('=') {
                if let Some(size) = safe_numerics::try_parse_ascii_int32(number.trim()) {
                    if size >= 0 {
                        return format!("{STATIC_ARRAY_PREFIX}_{size}");
                    }
                }
            }
        }

        if !core.contains('<') && !core.contains('>') {
            return core.to_string();
        }

        core.chars()
            .map(|character| {
                if character == '<' || character == '>' {
                    '_'
                } else {
                    character
                }
            })
            .collect()
    }

    fn element(&self, node: &Il2CppTypeNode) -> String {
        match &node.element {
            Some(element) => self.render_node(element),
            None => "object".to_string(),
        }
    }

    fn named(&self, type_definition_index: Option<i32>, with_generics: bool) -> String {
        let Some(index) = type_definition_index else {
            return "object".to_string();
        };
        let Some(ty) = self.model.type_at(index) else {
            return "object".to_string();
        };

        let full = ty.full_name();
        if let Some((_, keyword)) = PRIMITIVES.iter().find(|(name, _)| *name == full) {
            return (*keyword).to_string();
        }
        self.definition_name(index, true, with_generics)
    }
}

/// Faithful copy of `Emit.CSharpNames.Identifier` (Roslyn character classes are
/// approximated with `char::is_alphabetic` / `char::is_alphanumeric`).
pub fn csharp_identifier(value: &str, fallback: &str) -> String {
    let mut value = value;
    if value.trim().is_empty() {
        value = fallback;
    } else if value.len() > 1 && value.starts_with('@') && is_keyword(&value[1..]) {
        value = &value[1..];
    }

    let mut builder = String::with_capacity(value.len() + 1);
    for character in value.chars() {
        let allowed = if builder.is_empty() {
            is_identifier_start_character(character)
        } else {
            is_identifier_part_character(character)
        };
        if allowed {
            builder.push(character);
        } else if builder.is_empty() && is_identifier_part_character(character) {
            builder.push('_');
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

    if builder.len() == 1 && builder == "_" && value != "_" {
        builder.push('_');
    }

    if is_keyword(&builder) {
        format!("@{builder}")
    } else {
        builder
    }
}

fn is_identifier_start_character(character: char) -> bool {
    character == '_' || character.is_alphabetic()
}

fn is_identifier_part_character(character: char) -> bool {
    character == '_' || character.is_alphanumeric()
}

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

fn is_keyword(name: &str) -> bool {
    KEYWORDS.contains(&name)
}

/// Keeps the import of `StringLiteralLayout` meaningful for readers of the C#
/// mapping; the literal layout is consumed through `GlobalMetadata` accessors.
#[allow(dead_code)]
fn _layout_marker(_layout: StringLiteralLayout) {}
